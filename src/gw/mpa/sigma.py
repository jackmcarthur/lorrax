"""Execute an MPA Sigma plan with the established GN spatial kernel."""

from __future__ import annotations

import dataclasses

import gc
import math
from dataclasses import replace
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local, device_put_process_local_cached
from common.log import get_logger

log = get_logger(__name__)

from common import timing
from common.progress import LoopProgress
from common.units import RYD_TO_EV
from file_io.restart_bundle import (
    PoleReader,
    open_pole_reader,
    validate_fit_store,
)
from gw.efermi import occupation_floor_reach_ry
from gw.ppm_accumulators import DeviceOmegaAccumulator, _run_priced
from gw.ppm_sigma import (
    BandCountCube, SigmaOmegaResult, _residue_for_space, sigma_band_axis)
from gw.ppm_tau_kernel import (_get_sigma_kij_kernel,
                               get_shared_sigma_tau_kernel)
from gw.ppm_windows import branches_for_omega_grid
from gw import quadrature_log
from gw.sigma_box_plan import RUN_SCOPE, plan_sigma_windows, sigma_rule_scope
from gw.wavefunction_bundle import (
    parent_sigma_operands, sigma_face_kernel_kwargs)
from runtime.padding import combined_divisor, pad_to_axis, padded_axis

from .sigma_windows import (summarize_sigma_poles,
                            tangential_frequencies,
                            tangential_intervals,
                            summarize_tangential_poles)


def _unfenced(name, *, sync_ranks=True):
    """Do not fence this τ band.

    ``timing.fence`` drains every live array and enters a global barrier so
    that a host band can be ATTRIBUTED; it is a profiling boundary, never
    physics (``common/timing.py``).  Production must not pay for it: this
    executor also serves the incumbent elementwise-MPA route, whose cost is
    not this campaign's to spend.  A measurement harness rebinds the module
    attribute ``_band_fence`` to ``timing.fence``, exactly as it already
    rebinds ``timing.section`` and the store reader, so band-level
    measurement stays available without a dial, an env var or a fast path.
    The incumbent route is unfenced whatever a harness installs.
    """


_band_fence = _unfenced


@jax.jit
def _tangential_weights(poles2, intervals, E_ref_B, t_node):
    """Causal residue weights exp[-i(Ω-Eref)τ]/(2Ω), DESIGN §3.4.

    Replicated ``poles2[parent,column]`` is in Ry², ``intervals[parent,2]``
    selects half-open active columns, Eref is Ry and signed complex τ is
    Ry^-1. Padding is made harmless before exponentiation, including at
    complex Laplace nodes. Evaluation η belongs to the existing rule only.
    """
    columns = jnp.arange(poles2.shape[1])[None, :]
    selected = ((columns >= intervals[:, :1])
                & (columns < intervals[:, 1:]))
    omega = jnp.sqrt(jnp.where(selected, poles2, 1.0))
    phase = jnp.where(selected, omega - E_ref_B, 0.0)
    return jnp.where(
        selected, jnp.exp(-1j * phase * t_node) / (2.0 * omega), 0.0j)


@jax.jit
def _tangential_omega0_weights(poles2, intervals, E_ref_B, t_node):
    """The causal branch at omega = 0: 1/(2 Omega (0 - Omega)) = -1/(2 Lambda).

    The frequency-domain partner of :func:`_tangential_weights` (the
    one-sided transform of (SP 4) is ``1/(2 Omega (omega - Omega))``),
    evaluated at the one frequency the static restart W0 needs. Same
    signature, so the synthesis binds either; Eref and tau are unused.
    """
    del E_ref_B, t_node
    columns = jnp.arange(poles2.shape[1])[None, :]
    selected = ((columns >= intervals[:, :1])
                & (columns < intervals[:, 1:]))
    return jnp.where(selected, -0.5 / jnp.where(selected, poles2, 1.0),
                     0.0).astype(jnp.complex128)


# Kernel lessons: the W(tau) synthesis b d(tau) b^dagger and its transposes (numbers: sandbox
# claim ids).
# Over plain JAX: none; it runs on G's GEMM route.  What paid was placement and communication:
#   tau-invariant factors placed once, Sigma tau -30% scalar Fe 4^3 (2732), -40% bispinor sectors
#   (2726); only each window's live pole columns contracted, Fe 8^3 map-0 Sigma tau -5.0% (2955);
#   transposes formed on the rank that needs them, Fe 8^3 Sigma tau -9.3% at P4, -24.5% at P16 (2958);
#   where the replicated columns do not fit, whole parents per rank (only W moves, no per-node
#   factor re-gather): Ni 20^3 P64-local tile synthesis 0.427 -> 0.131 s per tau node at P4,
#   0.81 -> 0.18 s at P16 (3100).  Where the replicated columns fit (Fe 4^3, Na 8^3 P4) they win:
#   the same local GEMM with no W exchange (whole parents there: +10-13% Sigma tau, 3100).
#   The photon sectors (sector_sigma.sector_synthesis) synthesize here on the same rule: at the
#   Fe 20^3 P36-local class tile the synthesis per tau node is CC 0.147 -> 0.064 s, TT 0.263 ->
#   0.099 s (axis), the node 2-9% faster; Fe 4^3 bispinor Sigma tau -19% per SC map (3116).
# Did not pay: W^T by a second GEMM, +10% at P4, +2% at P16 (2958), +5.7% on Fe 8^3 (2955); the 2-D
#   face layout for the Sigma residues, Sigma tau +25% Na 8^3, +160% Fe 4^3 (2955); the local
#   projector transpose costs Na 8^3 (group order 14.8) +6.4%, accepted (2958); a sync-free tau
#   loop, null (2829).  The latency-hiding scheduler: distrib_la.panel_matmul's lessons.
# Decides it: rank imbalance, not bytes.  transpose_xy copies on diagonal ranks and moves the tile on
#   the others, so diagonal ranks waited ~16 ms per node at the next collective (2954).  Left: this
#   transpose, 5.1 vs 1.5 ms per node at P16, ~7% of a node (2958).
def synthesize_tangential_parents(
    b_X, b_Y, poles2, intervals, E_ref_B, t_node, *, mesh_xy, gemm, layout="face",
    weights_fn=_tangential_weights, active_range=False, same_factor=True,
    orientation="pair", raw_partner=False,
):
    """Synthesize both raw-parent orientations through the configured G service.

    The one W(τ) = b d(τ) b† owner: the scalar model and every photon sector
    (``gw.mpa.sector_sigma.sector_synthesis``) contract here.

    Parameters
    ----------
    b_X, b_Y : jax.Array
        Complex128 physical factors ``[parent,mu,spin,column]`` with
        face layouts, or replicated columns for the configured axis layout.
        The component axis is 1 for charge and 3 for current endpoints.
        ``layout='local'``: ``b_X`` is the one factor ``[Bp,mu,column]`` in
        ``distrib_la``'s batch layout (whole parents per rank, Bp the parents
        padded to the mesh) and ``b_Y`` is ``None`` (:func:`_tangential_contract_local`),
        or the right factor ``[Bp,nu,column]`` of a two-factor sector.
    same_factor : bool
        Both orientations hold the same physical b (the scalar model, a
        diagonal sector): the partner is the transpose of W.  ``False`` (a
        mixed CT/TC sector, ``b_X d b_Y†``): the partner ``conj(b_X) d b_Yᵀ``
        is contracted from the same operands (the face route's same panel
        exchange; the local route's same resident rows).
    poles2 : jax.Array
        Replicated float64 ``[parent,column]`` squared frequencies in Ry²
        (``layout='local'``: ``[Bp,column]`` in the batch layout).
    intervals : jax.Array
        Replicated integer ``[parent,2]`` active half-open column ranges,
        prepared from the sorted census for this window/panel.
    E_ref_B, t_node : scalar
        Window reference in Ry and signed complex time in Ry^-1.
    mesh_xy : jax.sharding.Mesh
        Existing mesh with named x/y axes.
    gemm : distrib_la.GemmPlan
        Eagerly planned N,N contraction for this parent and padded pole panel.
    active_range : bool
        ``gemm`` was planned with ``enable_active_range=True``: contract only
        each parent's ``intervals`` columns, each scaled by its weight.

    orientation : {"pair", "plus", "transpose"}
        ``"pair"`` returns both tiles (below).  A consumer that reads one orientation only
        (``same_factor``; its realization the identity pair) takes ``"plus"``, ``(b_X d) b_Y†``
        with no transpose exchange, or ``"transpose"``, ``(conj(b_X) d) b_Yᵀ`` contracted on
        this rank's own faces as ``conj((b_X conj(d)) b_Y†)``: the same GEMM at conjugate
        weights, no exchange and no second contraction.
    Returns
    -------
    Wplus, Wtranspose : jax.Array
        Parent ``P(None,'x','y')`` tiles ``(b_X d) b_Y†`` and
        ``(conj(b_X) d) b_Yᵀ`` at the SAME τ (DESIGN §3.4). Never conjugate
        Wplus to obtain its antiunitary partner: d must retain its phase.
    """
    if orientation not in ("pair", "plus", "transpose"):
        raise ValueError(f"tangential synthesis orientation {orientation!r}")
    if orientation != "pair" and not same_factor:
        raise ValueError("a single tangential orientation needs the same factor on both faces")
    if raw_partner and layout == "face" and int(mesh_xy.size) > 1:
        raise ValueError("raw_partner requires axis/local layout (face layout forms the transposed pair directly)")
    one = (lambda w: jnp.conj(w)) if orientation == "transpose" else (lambda w: w)
    if layout == "local":
        # The replicated intervals take the factor's padded batch rows (an
        # empty interval: zero weight) and its batch placement, a local slice.
        n_parent, rows = int(intervals.shape[0]), int(b_X.shape[0])
        intervals = jax.lax.with_sharding_constraint(
            jnp.pad(intervals, ((0, rows - n_parent), (0, 0))),
            NamedSharding(mesh_xy, P(("x", "y"), None)))
        weights = one(weights_fn(poles2, intervals, E_ref_B, t_node))
        plus = _tangential_contract_local(b_X, weights, intervals, mesh_xy=mesh_xy,
                                           n_parent=n_parent, right=b_Y,
                                           partner=not same_factor)
    else:
        if b_X.ndim != 4 or b_Y.ndim != 4:
            raise ValueError("tangential faces require [parent,mu,spin,column]")
        if b_X.shape[2] not in (1, 3) or b_Y.shape[2] not in (1, 3):
            raise ValueError("GATE tangential_components: expected charge=1 or current=3")
        weights = one(weights_fn(poles2, intervals, E_ref_B, t_node))
        # On distributed face layout (P > 1), form the pair directly from the
        # same SUMMA panel exchange.  On axis layout, run one local GEMM and
        # form the transpose via transpose_xy (overlapped by WINDOW_PAIRING;
        # a second active GEMM doubles GEMM work and regresses P4/P16).
        form_pair = (orientation == "pair" and same_factor and int(mesh_xy.size) > 1
                     and layout == "face")
        plus = _tangential_contract(b_X, b_Y, weights, gemm=gemm, layout=layout,
                                     intervals=intervals if active_range else None,
                                     partner=(not same_factor) or form_pair)
        if form_pair:
            return plus
    if orientation == "plus":
        return plus
    if orientation == "transpose":
        return jnp.conj(plus)
    if not same_factor:
        return plus
    # Both faces store the same physical b. Thus (b d b†)^T = b* d b^T
    # even for complex d: transpose the all-mesh operator, never conjugate
    # its causal phase or contract the same pole columns a second time.
    # When the downstream consumer is the fused lorrax_lg_project kernel
    # (raw_partner=True, square mesh), skip swapaxes and the diagonal select
    # so ppermute launches immediately after active_gemm with zero extra copies.
    if raw_partner:
        from jax import shard_map
        p = int(mesh_xy.shape["x"])
        if int(mesh_xy.shape["y"]) != p:
            raise ValueError(f"raw_partner requires a square mesh, got {dict(mesh_xy.shape)}")
        if p == 1:
            return plus, plus
        perm = [(i * p + j, j * p + i) for i in range(p) for j in range(p) if i != j]
        spec = P(None, "x", "y")

        def _move_raw_partner(t):
            return jax.lax.ppermute(t, ("x", "y"), perm)

        moved = shard_map(_move_raw_partner, mesh=mesh_xy, in_specs=spec, out_specs=spec,
                          check_vma=False)(plus)
        return plus, jax.lax.with_sharding_constraint(moved, NamedSharding(mesh_xy, spec))

    from common.collectives import transpose_xy
    transposed = jax.lax.with_sharding_constraint(
        transpose_xy(plus, mesh_xy), NamedSharding(mesh_xy, P(None, "x", "y")))
    return plus, transposed


def _tangential_factor_specs(layout):
    return ((P(None, "x", None, "y"), P(None, "y", None, "x"))
            if layout == "face" else
            (P(None, "x", None, None), P(None, "y", None, None)))


@lru_cache(maxsize=None)
def _face_factor_panel(mesh_xy, spec, width):
    """Slice a distributed W factor into its pole-major consumer format.

    The logical array remains ``[q,mu,component,K]`` at ``spec``. Keeping
    each pole's parent/endpoints contiguous lets the face GEMM use these
    resident values directly, rather than retaining another format copy
    inside every tau-window executable. Components remain adjacent to mu
    so their merge in :func:`_tangential_contract` is a local view. The start
    row is an operand: equal-width panels share one compiled placement.
    """
    from jax.experimental.layout import Format, Layout

    target = Format(Layout(major_to_minor=(3, 0, 1, 2)),
                    NamedSharding(mesh_xy, spec))
    def _slice_panel(a, start):
        return jax.lax.dynamic_slice_in_dim(a, start, width, axis=0)

    return jax.jit(_slice_panel, out_shardings=target)


def _tangential_contract(b_X, b_Y, weights, *, gemm, layout="face", intervals=None,
                          partner=False):
    """W(τ) = b d b† through G's configured face or axis contraction.

    Factors [q,mu,spin,K] use G's face placement under ``layout='face'``;
    the axis layout keeps K replicated and divides each centroid
    endpoint over its assigned mesh axis.  The result always uses both axes.
    The causal weight [q,K] is separate and replicated. The permutations
    below are local axis views, giving exactly psi_mun and psi_nmu layouts.

    ``intervals`` ``[q,2]`` (the half-open pole columns outside which
    ``weights`` is zero) contracts only those columns, each scaled by its
    weight, as G's build does with its band interval (the face route scales
    each gathered panel slice; the axis route a weighted copy of the factor,
    as before); ``gemm`` must then be planned with ``enable_active_range=True``.

    ``partner``: also ``conj(b_X) d b_Yᵀ`` (two factors, where it is not the
    transpose): on the face route from the same panel exchange
    (``face_green_product(partner=True)``), on the axis route by the same
    local GEMM on the conjugate factors.
    """
    from gw.greens_function_kernel import _build_G_face, build_G

    # Components are operator-port labels, not Green-function spinors.
    # Merge them with their own centroid axis before entering build_G;
    # CT then has different row extents but the same unit spin axis.
    b_X = b_X.reshape(b_X.shape[0], b_X.shape[1] * b_X.shape[2], 1, b_X.shape[3])
    b_Y = b_Y.reshape(b_Y.shape[0], b_Y.shape[1] * b_Y.shape[2], 1, b_Y.shape[3])
    band_range = None if intervals is None else (intervals[:, 0], intervals[:, 1])

    def operands(conj):
        x, y = (jnp.conj(b_X), jnp.conj(b_Y)) if conj else (b_X, b_Y)
        return jnp.transpose(x, (0, 2, 1, 3)), jnp.transpose(y, (0, 3, 2, 1))
    if partner and getattr(gemm, "backend", "local") != "local":
        value, pair = _build_G_face(*operands(False), gemm=gemm, phases=weights,
                                    band_range=band_range, pair=True)
        return value[:, :, 0, :, 0], pair[:, :, 0, :, 0]
    value = build_G(*operands(False), phases=weights, layout=layout, gemm=gemm,
                    band_range=band_range)
    # build_G is centroid-major (q, mu, s, nu, s'); the unit spin axes are 2, 4.
    if not partner:
        return value[:, :, 0, :, 0]
    pair = build_G(*operands(True), phases=weights, layout=layout, gemm=gemm,
                   band_range=band_range)
    return value[:, :, 0, :, 0], pair[:, :, 0, :, 0]


def _tangential_contract_local(b, weights, intervals, *, mesh_xy, n_parent, right=None,
                                partner=False):
    """W(τ) = b d b† with whole parents per rank: one local GEMM each, one exchange out.

    ``b`` ``[Bp,mu,K]``, ``weights`` ``[Bp,K]`` and ``intervals`` ``[Bp,2]`` are
    in ``distrib_la``'s batch layout (``Bp``: the ``n_parent`` parents padded
    to the mesh, empty intervals).  Each rank contracts its own parents over
    their live pole columns (``distrib_la.batch_gram``, the local active-range
    GEMM of G's face panels) and only W moves, batch to face: per τ node a
    rank sends its W rows, not the K-complete factor panels that a face SUMMA
    re-gathers at every node (2·(μ/p)·K per parent; at Ni 20³ P64, 18.6 GB per
    rank per node across nodes, against 0.85 GB).  The factor is held once,
    not as two faces.  ``right``: a two-factor sector's right factor ``[Bp,nu,K]``
    (``b d right†``); ``partner`` adds ``conj(b) d rightᵀ`` from the same rows.
    """
    from distrib_la import batch_gram
    return batch_gram(b, weights, intervals, mesh=mesh_xy, nbatch=n_parent, right=right,
                      partner=partner)


def _tangential_fixed_q_policy(header):
    """Resolve the policy from the store's authenticated TRS/grid metadata.

    Resolved once per panel, in `_tangential_panel_tables`, and carried in its
    `policy` entry: the unfold and the routed synthesis both need it and both
    take those tables, so neither resolves a second copy of the same header.
    """
    from gw.qgrid_symmetry import qgrid_trs_policy_from_tangential_store

    return qgrid_trs_policy_from_tangential_store(header, announce=False)


def _tangential_panel_tables(meta, header, q_span, *, mesh_xy):
    """Authenticate packed endpoint maps and one parent's child-row panel."""
    from gw.qgrid_symmetry import tangential_packed_action

    qt = header["qirr"]
    packed, wraps, certificates = tangential_packed_action(meta, header, mesh_xy=mesh_xy)
    lo, hi = map(int, q_span)
    parent_map = np.asarray(qt["irr_idx_q"], dtype=np.int32)
    rows = np.flatnonzero((parent_map >= lo) & (parent_map < hi)).astype(np.int32)
    # A finite tangential model need not preserve every spatial little-group
    # relation exactly. The common TRS policy makes q/-q use one spatial
    # realization, as for the ordinary W producer. This changes only small
    # row metadata; the endpoint routing and all-P operator tiles are intact.
    policy = _tangential_fixed_q_policy(header)
    return dict(parent_span=(lo, hi), rows=rows, parent_rows=parent_map[rows] - lo,
                sym_rows=policy.unfold_sym_idx[rows], policy=policy,
                q_frac=np.asarray(qt["q_irr_frac"], dtype=np.float64)[lo:hi],
                packed_perm=packed, wraps=wraps, certificates=certificates,
                n_sym_spatial=int(qt["n_sym_spatial"]))


def _tangential_panel_realizer(meta, header, q_span, *, mesh_xy, tables=None,
                               partner_is_untransposed=False):
    """The physical parent pair of one panel: ``(plus, transposed) -> (W, Wt)`` on its parent rows.

    Authenticates the store recipe and endpoint locality, then delegates the
    little-group + fixed-q TRS projection to the single service owner
    :func:`symmetry_maps.project_little_group_operator`.  Endpoint maps that
    cross a shard refuse.
    """
    from symmetry_maps import project_little_group_operator, self_negative_q_mask
    from gw.qgrid_symmetry import tangential_operator_realizer

    if tables is None:
        tables = _tangential_panel_tables(meta, header, q_span, mesh_xy=mesh_xy)
    _require_local_maps(tables["certificates"])
    policy = tables["policy"]
    qids = np.asarray(header["q_irr_full_idx"])[slice(*q_span)]
    # Authenticate store recipe, canonical operation typing and identity flag.
    realize = tangential_operator_realizer(
        meta, header, q_full_idx=qids, mesh_xy=mesh_xy)

    trs_measured = bool(getattr(policy, "trs_measured", True))
    fixed_mask = (np.asarray(self_negative_q_mask(qids, kgrid=policy.kgrid), dtype=bool)
                  if trs_measured else np.zeros(qids.size, dtype=bool))
    has_fixed = bool(np.any(fixed_mask))
    is_identity = bool(getattr(realize, "is_identity", False))

    if is_identity and not has_fixed:
        def realize_pair(plus, transposed):
            return plus, transposed
        realize_pair.is_identity = True
        realize_pair.accepts_raw_partner = False
        return realize_pair

    partner_is_untransposed = bool(partner_is_untransposed)
    grid = tuple(int(v) for v in header["grid"])
    qt, operations = header["qirr"], header["operations"]
    nsp = int(qt["n_sym_spatial"])
    # Freeze host metadata so project_little_group_operator hits its O(1) cache.
    meta_kw = dict(
        q_full_idx=np.array(qids, copy=True),
        q_irr_frac=np.array(
            np.stack(np.unravel_index(qids, grid), axis=1)
            / np.asarray(grid, dtype=np.float64)[None, :], copy=True),
        sym_mats_k=np.array(operations["rotation"], copy=True),
        sym_perm=np.array(tables["packed_perm"], dtype=np.int32, copy=True),
        L_table=np.array(tables["wraps"], dtype=np.int32, copy=True),
        active_symmetry_rows=np.array(operations["authorized_rows"], dtype=np.int32, copy=True),
        active_mask=np.array(meta.mu_basis.active_mask, dtype=bool, copy=True),
    )
    for arr in meta_kw.values():
        arr.flags.writeable = False

    def _realize(plus, transposed):
        return project_little_group_operator(
            plus, transposed_partner=transposed, kgrid=grid,
            n_sym_spatial=nsp, mesh=mesh_xy, fixed_q_trs=trs_measured,
            partner_is_untransposed=partner_is_untransposed, **meta_kw)

    realize_pair = jax.jit(_realize)
    realize_pair.is_identity = False
    realize_pair.accepts_raw_partner = partner_is_untransposed
    return realize_pair


def _require_local_maps(certificates):
    if not all(certificates[axis]["is_local"] for axis in ("x", "y")):
        raise ValueError(
            "GATE tangential_w_parent_local: a packed endpoint map crosses a mesh shard; "
            "W is built on the irreducible q and unfolded on the Sigma load, which reads "
            "only this rank's parent tile (TASTE 97: no full-q W route)")


_W_LOADS = {}
_W_LOAD_TRS = {}


def _tangential_q_wedge(meta, header, *, mesh_xy, with_trs=False):
    """The store's q wedge as the Σ kconv call reads W: ``(wedge, (particle, hole) device loads)``.

    ``wedge`` is a ``symmetry_maps.QirrOperator`` of tables (no values): the
    store's parent rows ``irr_idx_q`` with the TRS policy's unfold operations,
    the packed endpoint action (:func:`gw.qgrid_symmetry.tangential_packed_action`)
    and the pair-transpose rule, so an antiunitary q reads ``Wt``.  mathdx
    mode 9 (``_get_sigma_kij_kernel(q_wedge=)``) unfolds W on its load.  An
    ordered store's valence branch W_+(-q)^T reads the same parent pair
    through the q-negated tables (``sector_sigma.hole_tables``); a TRS store
    has none.  The device tables are placed once per mesh and wedge.
    """
    from symmetry_maps import QirrOperator, device_load_tables
    from gw.qgrid_symmetry import tangential_packed_action
    from .sector_sigma import hole_tables

    qt = header["qirr"]
    packed, wraps, certificates = tangential_packed_action(meta, header, mesh_xy=mesh_xy)
    _require_local_maps(certificates)
    wedge = QirrOperator(
        values=None, irr_idx=np.asarray(qt["irr_idx_q"], np.int32),
        sym_idx=np.asarray(_tangential_fixed_q_policy(header).unfold_sym_idx, np.int32),
        sym_perm=np.asarray(packed, np.int32), L_table=np.asarray(wraps),
        q_irr_frac=np.asarray(qt["q_irr_frac"], np.float64),
        n_sym_spatial=int(qt["n_sym_spatial"]),
        full_rows=np.asarray(header["q_irr_full_idx"], np.int32), trs_rule="pair_transpose")
    ordered = header.get("representation") == "scalar-ordered-ph"
    key = (tuple(d.id for d in np.asarray(mesh_xy.devices).flat), wedge.wedge_key(),
           tuple(int(v) for v in header["grid"]), ordered)
    loads = _W_LOADS.get(key)
    if loads is None:
        particle = wedge.load_tables(mesh_xy)
        loads = _W_LOADS[key] = (
            device_load_tables(particle, mesh_xy),
            device_load_tables(hole_tables(particle, header["grid"]), mesh_xy) if ordered else None)
        # Host copy of the particle rows' partner flag (1: the row reads Wt), for the plan.
        _W_LOAD_TRS[key] = np.array(particle.trs, dtype=np.int32, copy=True)
    if with_trs:
        return wedge, loads, _W_LOAD_TRS[key]
    return wedge, loads


def _tangential_at_rows(meta, header, rows, *, mesh_xy):
    """``(W, Wt) -> W_+`` at the full-q rows ``rows`` only, for the W0 restart member.

    The BSE restart stores ``W0 = V + Wc(0)`` on V's q parents
    (:func:`tangential_static_wc`); the unfold tables are cut to ``rows``,
    so no full-q W is formed.  The Σ route never calls this.
    """
    from jax import shard_map
    from symmetry_maps import unfold_operator_local

    nq = int(header["n_q_irr"])
    tables = _tangential_panel_tables(meta, header, (0, nq), mesh_xy=mesh_xy)
    _require_local_maps(tables["certificates"])
    cert = tables["certificates"]
    rows = np.asarray(rows, np.int64).reshape(-1)
    if not np.array_equal(tables["rows"], np.arange(tables["rows"].size)):
        raise ValueError("GATE tangential_static_w: the whole parent span must "
                         "cover every full q in order")

    def body(W, Wt):
        return unfold_operator_local(
            W, irr_idx=tables["parent_rows"][rows], sym_idx=tables["sym_rows"][rows],
            q_irr_frac=tables["q_frac"],
            left_local_perm=cert["x"]["local_perm"], left_L_table=tables["wraps"],
            right_local_perm=cert["y"]["local_perm"], right_L_table=tables["wraps"],
            n_sym_spatial=tables["n_sym_spatial"],
            trs_rule="pair_transpose", transposed_parent_local=Wt)

    spec = P(None, "x", "y")
    return jax.jit(shard_map(body, mesh=mesh_xy, in_specs=(spec, spec), out_specs=spec,
                             check_vma=False))


_SYNTHESIS_PROGRAMS = {}


def _synthesis_program(key, build):
    """One scalar tangential synthesis program per static configuration, per process.

    Every SC map rebuilds the tangential model, not the programs that consume
    it: a later map with the same shapes dispatches the first map's jit object
    and compiled executable instead of recompiling them (P2-A, claim 2735).
    ``key`` names everything a program closes over (mesh, layout, panel span
    and extents, the FFI dials, the symmetry tables by content); factors,
    poles, intervals and τ always enter as arguments, never as constants.
    """
    entry = _SYNTHESIS_PROGRAMS.get(key)
    if entry is None:
        entry = _SYNTHESIS_PROGRAMS[key] = build()
    return entry


def _tangential_static_key(meta, header, tables, *, mesh_xy, layout):
    """Content key of the store symmetry, packed basis and panel tables."""
    from ffi import ffi_dial_key

    basis = meta.mu_basis
    return _static_key((
        mesh_xy, layout, ffi_dial_key(),
        {name: header.get(name) for name in (
            "representation", "grid", "q_order", "q_shift", "q_irr_full_idx",
            "n_q_irr", "n_q_full", "n_mu_logical", "nspinor", "qirr", "operations")},
        (header.get("recipe") or {}).get("operator_realization"),
        (int(basis.n_packed), getattr(basis, "n_logical", None),
         getattr(basis, "mesh_xy", None), np.asarray(basis.active_mask)),
        {name: value for name, value in tables.items() if name != "policy"}))


def _w_orientation(all_identity, reads_w, reads_wt, *, weights_on_load=True):
    """The W orientation one Sigma branch forms: ``"pair"``, ``"plus"`` or ``"transpose"``.

    A single orientation only when every panel's realization is the identity pair (no
    stabilizer mixes W with its partner) AND the branch's load rows read that orientation
    alone; a branch whose rows read both (or, defensively, neither) forms the pair through
    the transpose exchange exactly as before.

    ``weights_on_load``: the synthesis GEMM's active route applies the per-column weights as
    it loads ``b_X`` (the device route, ``distrib_la._active_local.ACTIVE_LOCAL_ROUTE``).  On
    a route that forms the weighted copy ``b_X diag(d)`` itself (the CUDA native cuBLAS arm,
    the XLA routes), the single-orientation kernel holds that copy at the window executable's
    peak (A100 Fe V2 P=4: c128[64,156,2,36], 11.5 MB in jit(run), 'Sigma tau other' 1.11 GB
    per rank vs 1.08 on the pair), so such a branch keeps the pair.
    """
    if not all_identity or reads_w == reads_wt or not weights_on_load:
        return "pair"
    return "plus" if reads_w else "transpose"


#: Window-0 (and multi-branch) compile_ahead futures overlapping tau.factor_read / setup.
_WINDOW_AHEAD: dict = {}


@lru_cache(maxsize=32)
def _default_layout(ndim: int):
    """Backend-native default layout for an ``ndim``-dimensional JAX array."""
    return jnp.zeros((1,) * int(ndim), jnp.int32).format.layout


def _default_format(ndim: int, sharding):
    """Exact ``Format`` matching a live default-layout ``jax.Array`` on ``sharding``."""
    from jax.experimental.layout import Format
    return Format(_default_layout(int(ndim)), sharding)


def _face_factor_format(mesh_xy, spec):
    """Exact ``Format`` matching ``_face_factor_panel`` output (pole-major 4D)."""
    from jax.experimental.layout import Format, Layout
    dl = _default_layout(4)
    return Format(
        Layout(
            major_to_minor=(3, 0, 1, 2),
            tiling=dl.tiling,
            sub_byte_element_size_in_bits=dl.sub_byte_element_size_in_bits,
        ),
        NamedSharding(mesh_xy, spec),
    )


def _window_compiled_key(run, arguments):
    """Cache key identical to ``DeviceOmegaAccumulator.run_window``."""
    return (
        run,
        jax.tree.structure(arguments),
        tuple((tuple(x.shape), str(x.dtype), getattr(x, 'format', x.sharding))
              for x in jax.tree.leaves(arguments)),
    )


def _start_window_compile_ahead(run, arguments):
    """Lower synchronously and launch background XLA compilation into ``_WINDOW_AHEAD``."""
    from common.jax_compile_cache import compile_ahead
    from gw.ppm_accumulators import _WINDOW_COMPILED
    key = _window_compiled_key(run, arguments)
    if key in _WINDOW_COMPILED or key in _WINDOW_AHEAD:
        return key
    _WINDOW_AHEAD[key] = compile_ahead(run, *arguments)
    return key


def _drain_and_compile_windows(target, entries, *, antihermitian, overlap):
    """Resolve precompiled window futures and compile any remaining spaces concurrently."""
    from common.jax_compile_cache import compile_ahead
    from gw.ppm_accumulators import _WINDOW_COMPILED, _device_window_runner
    pending = []
    for k, tau_args, t_pad, pack, n_active, active_count in entries:
        run = _device_window_runner(
            k, target._sharding, bool(antihermitian), target._reduce,
            bool(overlap) and target._gpu, target._omega_axis,
            target._deferred_reduce)
        coeff = pack if target.is_grid else dict(pack, omega=target._omega)
        arguments = (target._total, tuple(tau_args), t_pad, coeff, n_active, active_count)
        key = _window_compiled_key(run, arguments)
        if key in _WINDOW_COMPILED:
            continue
        fut = _WINDOW_AHEAD.pop(key, None)
        if fut is not None:
            pending.append((key, fut))
        elif len(entries) > 1:
            pending.append((key, compile_ahead(run, *arguments)))
    for key, fut in pending:
        if key not in _WINDOW_COMPILED:
            _WINDOW_COMPILED[key] = fut.result()
    return [
        target.run_window(
            k, tau_args, t_pad, pack, n_active, active_count,
            antihermitian=antihermitian, overlap=overlap, compile_only=True)
        for k, tau_args, t_pad, pack, n_active, active_count in entries
    ]


def _tangential_w_synthesis(io, meta, header, frequencies, schedule, *, mesh_xy, layout="face",
                             weights_fn=_tangential_weights, stage="sigma", on_planned=None):
    """Read the factors once and bind W(τ) on the irreducible q for the window executable.

    Returns a :class:`WSynthesis` whose ``q_wedge`` is the store's q wedge
    (:func:`_tangential_q_wedge`).  The parent faces are read once per Σ
    call and held for the sweep; ``w_kernel`` runs inside every window
    executable and, per τ node, synthesizes each parent panel of
    ``schedule``'s admitted capacity — W_parent = b d(τ) b† and its transpose
    through G's builder, little-group realization, fixed-q projection
    (:func:`_tangential_panel_realizer`) — into the parent pair ``(W, Wt)``
    ``[n_q_irr, m, m]``.  It returns ``(W, Wt, load)``: the Σ kconv call unfolds
    the pair on its load through ``load`` (the particle tables, or on an
    ordered store's valence branch the q-negated ones), so no full-q W is
    formed (TASTE 97).  Parent panels are a static loop, sequenced so that
    one panel's temporaries live at a time; pole-column chunks of one static
    width are a device ``fori_loop`` over chunk-major slices, and a single
    chunk when the budget admits every column (TASTE 96).

    ``weights_fn`` is the per-column coefficient: the causal d(τ) for Σ, or
    :func:`_tangential_omega0_weights` for :func:`tangential_static_wc`.
    ``stage`` prefixes this call's capacity-ledger stage names, which are
    unique per map.
    """
    _band_fence('tau.synthesis_plan', sync_ranks=timing.stage_sync())
    with timing.section('tau.synthesis_plan'):
        from file_io.tangential_store import face_width, read_tangential_faces
        from .sector_sigma import _placer, _zeros

        nq = int(header["n_q_irr"])
        kmax = int(header["Kmax"])
        m = int(meta.mu_basis.n_packed)
        bcap, ccap = int(schedule["parent_capacity"]), int(schedule["column_capacity"])
        if bcap < 1 or ccap < 1:
            raise ValueError("tangential panel capacities must be positive")
        # Ordered stores: conduction windows use W_+(q), valence windows W_+(-q)^T.
        ordered = header.get("representation") == "scalar-ordered-ph"
        q_wedge, loads, particle_trs = _tangential_q_wedge(
            meta, header, mesh_xy=mesh_xy, with_trs=True)
        # The valence branch of an ordered store reads W_+(-q)^T through the
        # q-negated tables: the same parent pair, another load, chosen per
        # window so both branches run one window program.
        branch_load = lambda space: loads[1] if ordered and space == 'val' else loads[0]
        # Which orientations each branch's Sigma load reads (host tables): trs 0 reads W, 1
        # its partner; the ordered valence branch reads the q-negated rows with the flag
        # flipped (sector_sigma.hole_tables).
        if ordered:
            from symmetry_maps import q_negation_index
            qn = np.asarray(q_negation_index(tuple(int(v) for v in header["grid"])), np.int64)
            hole_trs = (1 - particle_trs[qn]).astype(np.int32)
        def branch_reads(space):
            trs = hole_trs if (ordered and space == 'val') else particle_trs
            return bool(np.any(trs == 0)), bool(np.any(trs == 1))
        if kmax == 0:
            zero = _zeros(mesh_xy, (nq, m, m))
            synthesis = WSynthesis(
                lambda _f, _p, _i, load, _ref, _time: (zero(), zero(), load),
                lambda space, _intervals: ((), (), None, branch_load(space)), lambda: (),
                lambda _result=None: None, 0, ("zero", mesh_xy, nq, m))
            synthesis.q_wedge = q_wedge
            return synthesis
        local = layout == "local"
        if local and (bcap < nq or ccap < kmax):
            raise ValueError("tangential synthesis: whole parents per rank take one panel")
        factor_specs = None if local else _tangential_factor_specs(layout)
        # One static column width: the whole laddered K when every column fits
        # (one chunk), else the admitted chunk carrier, stepped by that width.
        chunked = ccap < kmax
        width = face_width(mesh_xy, kmax, (0, ccap) if chunked else None)
        n_chunks = -(-kmax // width)
        # The face GEMM's workspace (distrib_la.panel_matmul, the provider of
        # every distributed GEMM), asked of the GEMM service directly: no eigh
        # is planned here, so no eigh backend is requested.
        from distrib_la import matmul_workspace_bytes_per_rank
        from ffi import lg_project as _lg_ffi
        px_m, py_m = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        can_fuse_raw_partner = (
            layout != "face" and px_m == py_m
            and _lg_ffi.is_lg_project_available(mesh_xy)
        )
        native_workspace = 0
        panels = []
        for lo in range(0, nq, bcap):
            hi = min(lo + bcap, nq)
            tables = _tangential_panel_tables(meta, header, (lo, hi), mesh_xy=mesh_xy)
            static = _tangential_static_key(meta, header, tables, mesh_xy=mesh_xy, layout=layout)
            count = hi - lo
            if not local:
                native_workspace = max(native_workspace, matmul_workspace_bytes_per_rank(
                    mesh_xy, ((count, m, width), (count, width, m)), np.complex128,
                    backend="distributed", batched_route="auto"))

            realize_pair = _tangential_panel_realizer(
                meta, header, (lo, hi), mesh_xy=mesh_xy, tables=tables,
                partner_is_untransposed=can_fuse_raw_partner)
            identity = bool(realize_pair.is_identity)
            raw_p = bool(getattr(realize_pair, "accepts_raw_partner", False))

            def program(span=(lo, hi), count=count, realize_pair=realize_pair,
                        raw_p=raw_p, orientation="pair"):
                from distrib_la import gemm_plan
                # As G's plan: pole columns outside a window's interval are
                # never contracted, and no warm-up (the plan runs inside the
                # window executable).  Whole parents per rank contract locally.
                gemm = None if local else gemm_plan(
                    mesh_xy, m=m, k=width, n=m, nq=count, dtype=np.complex128, layout=layout,
                    enable_active_range=True, warmup=False)

                def body(factors, poles2, ranges, e, t):
                    if orientation != "pair":
                        # One orientation read, the realization the identity pair: form
                        # that tile alone on this rank's faces (no transpose exchange).
                        tile = synthesize_tangential_parents(
                            *factors, poles2, ranges, e, t, mesh_xy=mesh_xy, gemm=gemm,
                            layout=layout, weights_fn=weights_fn, active_range=True,
                            orientation=orientation)
                        return tile, tile
                    plus, transposed = synthesize_tangential_parents(
                        *factors, poles2, ranges, e, t, mesh_xy=mesh_xy, gemm=gemm,
                        layout=layout, weights_fn=weights_fn, active_range=True,
                        raw_partner=raw_p)
                    return realize_pair(plus, transposed)
                return jax.jit(body)
            kind = ("synthesis" if weights_fn is _tangential_weights
                    else "synthesis." + weights_fn.__name__)
            panel_cache = {}

            def get_kernel(o, static=static, kind=kind, count=count, raw_p=raw_p,
                           program=program, panel_cache=panel_cache):
                if o not in panel_cache:
                    panel_cache[o] = _synthesis_program(
                        (static, kind, count, m, width, raw_p) + (() if o == "pair" else (o,)),
                        partial(program, orientation=o))
                return panel_cache[o]

            panels.append(dict(span=(lo, hi), get_kernel=get_kernel,
                               identity=identity, static=static, count=count))
        schedule["native_gemm_workspace_bytes_per_rank"] = native_workspace
        # Per branch: the pair, or (every panel's realization the identity) the one orientation
        # its load reads.  The unread tile slot carries the read one; the load never reads it.
        all_identity = all(p["identity"] for p in panels)
        from distrib_la import active_weights_on_load, mesh_platform
        weights_on_load = active_weights_on_load(mesh_platform(mesh_xy))
        def branch_orientation(space):
            return _w_orientation(all_identity, *branch_reads(space), weights_on_load=weights_on_load)
        def _w_kernel_for(orientation):
            spans = tuple((p["span"], p["get_kernel"](orientation)) for p in panels)
            def w_kernel(factors_by_panel, poles_by_panel, intervals, load, e_ref, t_node):
                pair = None
                for ((lo, hi), kernel), factors, poles2 in zip(spans, factors_by_panel, poles_by_panel):
                    ranges = intervals[lo:hi]
                    if pair is not None:
                        # One panel's temporaries at a time: the next panel's
                        # synthesis waits for the running pair.
                        pair, factors, poles2 = jax.lax.optimization_barrier((pair, factors, poles2))
                    if not chunked:
                        part = kernel(factors, poles2, jnp.clip(ranges, 0, width), e_ref, t_node)
                        if pair is None and (lo, hi) == (0, nq):
                            # The one all-parent panel IS the parent pair.
                            pair = part
                        else:
                            base = (_zeros(mesh_xy, (nq, m, m))(),) * 2 if pair is None else pair
                            pair = tuple(b.at[lo:hi].add(v) for b, v in zip(base, part))
                        continue

                    def chunk(j, acc, factors=factors, poles2=poles2, ranges=ranges, lo=lo, hi=hi,
                              kernel=kernel):
                        selected = jnp.clip(ranges - j*width, 0, width)

                        def add(acc):
                            # Chunk j is read from the counter once, behind a barrier
                            # (the R82 remat hazard, as the window runner's node reads).
                            faces, poles_j = jax.lax.optimization_barrier((
                                tuple(jax.lax.dynamic_index_in_dim(f, j, 0, keepdims=False)
                                      for f in factors),
                                jax.lax.dynamic_index_in_dim(poles2, j, 0, keepdims=False)))
                            part = kernel(faces, poles_j, selected, e_ref, t_node)
                            return tuple(a.at[lo:hi].add(v) for a, v in zip(acc, part))
                        # A chunk with no active column in this window adds nothing.
                        return jax.lax.cond(jnp.any(selected[:, 1] > selected[:, 0]),
                                            add, lambda acc: acc, acc)
                    pair = jax.lax.fori_loop(
                        0, n_chunks, chunk,
                        (_zeros(mesh_xy, (nq, m, m))(),) * 2 if pair is None else pair)
                return (*pair, load)
            return w_kernel
        # Build only the orientation plans actually needed by this store's branches.
        w_kernels = {}

        def _get_w_kernel(orientation):
            if orientation not in w_kernels:
                w_kernels[orientation] = _w_kernel_for(orientation)
            return w_kernels[orientation]

        active_orientations = {branch_orientation(sp) for sp in (("cond", "val") if ordered else ("cond",))}
        for o in sorted(active_orientations | {"pair"}):
            _get_w_kernel(o)
        w_kernel = w_kernels["pair"]

        def window_intervals(indices, bounds):
            # Host plan data: the Σ executor stacks every window's intervals into
            # its window table (placed once per Σ call, read on device per window).
            return tangential_intervals(frequencies, np.asarray(indices), np.asarray(bounds))

        key = ("scalar-parent", mesh_xy, nq, m, width, n_chunks, ordered, q_wedge.wedge_key(),
               tuple((p["span"], p["count"], p["static"]) for p in panels))
        if weights_fn is not _tangential_weights:
            key += (weights_fn.__name__,)
        if on_planned is not None:
            S = jax.ShapeDtypeStruct
            rep_sh = NamedSharding(mesh_xy, P())
            if local:
                ndev = int(mesh_xy.size)
                nq_pad = ((nq + ndev - 1) // ndev) * ndev
                abs_x = S((nq_pad, m, width), jnp.complex128,
                          sharding=_default_format(3, NamedSharding(mesh_xy, P(("x", "y"), None, None))))
                abs_p = S((nq_pad, width), jnp.float64,
                          sharding=_default_format(2, NamedSharding(mesh_xy, P(("x", "y"), None))))
                abs_pf, abs_pp = ((abs_x, None),), (abs_p,)
            else:
                abs_pf_list, abs_pp_list = [], []
                for panel in panels:
                    lo_p, hi_p = panel["span"]
                    cnt_p = hi_p - lo_p
                    if layout == "face" and not chunked:
                        fx_p = tuple(
                            S((cnt_p, m, 1, width), jnp.complex128,
                              sharding=_face_factor_format(mesh_xy, spec))
                            for spec in factor_specs)
                        pp_p = S((cnt_p, width), jnp.float64, sharding=_default_format(2, rep_sh))
                    elif not chunked:
                        fx_p = tuple(
                            S((cnt_p, m, 1, width), jnp.complex128,
                              sharding=_default_format(4, NamedSharding(mesh_xy, spec)))
                            for spec in factor_specs)
                        pp_p = S((cnt_p, width), jnp.float64, sharding=_default_format(2, rep_sh))
                    else:
                        fx_p = tuple(
                            S((n_chunks, cnt_p, m, 1, width), jnp.complex128,
                              sharding=_default_format(5, NamedSharding(mesh_xy, P(None, *spec))))
                            for spec in factor_specs)
                        pp_p = S((n_chunks, cnt_p, width), jnp.float64,
                                 sharding=_default_format(3, rep_sh))
                    abs_pf_list.append(fx_p)
                    abs_pp_list.append(pp_p)
                abs_pf, abs_pp = tuple(abs_pf_list), tuple(abs_pp_list)
            abs_syn = WSynthesis(
                w_kernel,
                lambda space, intervals, _pf=abs_pf, _pp=abs_pp: (_pf, _pp, intervals, branch_load(space)),
                lambda _pf=abs_pf, _pp=abs_pp: (_pf, _pp),
                lambda _result=None: None,
                native_workspace, key, tile_bytes=16 * nq * m * m // int(mesh_xy.size),
                window_intervals=window_intervals)
            abs_syn.q_wedge = q_wedge
            abs_syn.branch_orientation = branch_orientation
            abs_syn.w_kernel_for = lambda space: _get_w_kernel(branch_orientation(space))
            on_planned(abs_syn)
    _band_fence('tau.factor_read', sync_ranks=timing.stage_sync())
    with timing.section('tau.factor_read'):
        capacity = getattr(meta, "tangential_capacity", None)
        # The stages live beside this Σ call, as the admitted schedule named them.
        ambient = (tuple(schedule["capacity_receipt"]["concurrent_with"])
                   if "capacity_receipt" in schedule else None)
        x, y, poles, _counts = read_tangential_faces(
            io, (0, nq), meta=meta, header=header, column_span=(0, kmax) if chunked else None,
            orientations=("x",) if local else ("x", "y"))
        if local:
            # Both faces store the same physical b: one copy, whole parents
            # per rank (distrib_la.batch_layout), placed once per Σ call.
            from distrib_la import batch_layout
            x = _squeeze_component_zero(mesh_xy)(x)
            x, y, poles = batch_layout(x, mesh_xy), None, batch_layout(poles, mesh_xy)
        else:
            # The placed copies are made while the read faces are live.
            from lxkit import memory
            memory.book(memory.priced(sum(math.prod(NamedSharding(mesh_xy, spec).shard_shape(a.shape))
                                          * a.dtype.itemsize for spec, a in zip(factor_specs, (x, y))),
                                      "factor faces placed beside the read faces", increment=True))
            x, y = (_placer(mesh_xy, spec)(a) for spec, a in zip(factor_specs, (x, y)))
        panel_factors, panel_poles = [], []
        for panel in panels:
            lo, hi = panel["span"]
            whole = (lo, hi) == (0, nq)
            if layout == "face" and not chunked:
                fx = tuple(_face_factor_panel(mesh_xy, spec, hi-lo)(a, np.int32(lo))
                           for spec, a in zip(factor_specs, (x, y)))
            else:
                fx = (x, y) if whole else (x[lo:hi], y[lo:hi])
            pp = poles if whole else poles[lo:hi]
            if chunked:
                fx = tuple(_chunk_major(mesh_xy, factor_specs[i % 2], n_chunks, width)(f)
                           for i, f in enumerate(fx))
                pp = _chunk_major(mesh_xy, P(), n_chunks, width)(pp)
            panel_factors.append(tuple(fx))
            panel_poles.append(pp)
        del x, y, poles
        panel_factors, panel_poles = tuple(panel_factors), tuple(panel_poles)
        timing.stage_wait(panel_factors, panel_poles)
        if ambient is not None:
            resident = sum(int(a.addressable_shards[0].data.nbytes)
                           for a in jax.tree.leaves((panel_factors, panel_poles)))
            capacity.reserve(f"{stage}.synthesis.resident", resident_bytes_per_rank=resident,
                             workspace_bytes_per_rank=0, concurrent_with=ambient)
            capacity.live_stages = (*ambient, f"{stage}.synthesis.resident")
            capacity.at_phase()

    def window_operands(space, intervals):
        return (panel_factors, panel_poles, intervals, branch_load(space))

    closed = False

    def close(result=None):
        nonlocal panel_factors, panel_poles, closed
        if closed:
            return
        try:
            jax.block_until_ready(result if result is not None
                                  else (panel_factors, panel_poles))
        finally:
            panel_factors = panel_poles = None
            if ambient is not None:
                capacity.live_stages = ambient
            closed = True

    synthesis = WSynthesis(w_kernel, window_operands, lambda: (panel_factors, panel_poles),
                           close, native_workspace, key, tile_bytes=16 * nq * m * m // int(mesh_xy.size),
                           window_intervals=window_intervals)
    synthesis.q_wedge = q_wedge
    synthesis.branch_orientation = branch_orientation
    synthesis.w_kernel_for = lambda space: _get_w_kernel(branch_orientation(space))
    def _rows(space):
        trs = hole_trs if (ordered and space == 'val') else particle_trs
        return f"{int(np.sum(trs == 0))}/{int(np.sum(trs == 1))}"
    synthesis.path_note = (
        "route Sigma W synthesis: realization " + ("identity pair" if all_identity else "little-group")
        + f" ({sum(p['identity'] for p in panels)}/{len(panels)} panels), "
        + ("ordered" if ordered else "trs-even") + " store; "
        + "; ".join(f"{sp} rows W/Wt {_rows(sp)} -> {branch_orientation(sp)}"
                    for sp in (("cond", "val") if ordered else ("cond",))))
    return synthesis


def tangential_static_wc(handle, meta, *, mesh_xy, rows, layout="face"):
    """Wc(q, omega = 0) of the current scalar tangential model at the full-q rows ``rows``.

    The static screened correction the restart stores for BSE
    (``W0_qmunu = V + Wc(0)``). It is evaluated by the Σ synthesis above —
    the same factor read, little-group realization and fixed-q projection
    on the parents — with :func:`_tangential_omega0_weights` in place of
    d(τ), so the store keeps one evaluator; the parent pair is then unfolded
    at ``rows`` only (:func:`_tangential_at_rows`): the q parents of the
    run's V wedge, which the restart stores (BSE unfolds on load), so no
    full-q W is formed (TASTE 97). The two branches of the time-ordered W
    enter as the Σ consumer routes them: W_+(q) and, on an ordered store,
    W_+(-q)^T (SP 5), read at the rows -q; a TRS store's valence branch is
    W_+ itself, which gives ``-b Λ^-1 b†``
    (docs/architecture/tangential_model.md §7).

    Returns ``(len(rows), m, m)`` complex128 at ``P(None,'x','y')`` in the
    run's packed centroid order. Every array is an all-P tile. The synthesis
    admits its factors and panel workspace under ``w0.*`` ledger stages; the
    two outputs at ``rows`` (W_+ and the sum) are one more reservation of 2U.

    Validated (claim 2856, runs/CrI3/504_w0persist_20260926): on CrI3
    8x8x1 SOC (mu 1446, 10 IBZ q) ``V + Wc(0)`` matches the GN-PPM Dyson
    W(0) to 1.47e-5 max-relative and 1.99e-5 Frobenius in W0, 2.3e-5
    Frobenius in Wc (4e-6 at Gamma), with identical V and heads.  The BSE
    E_1..E_5 on the two restarts agree within 0.07 meV.
    """
    from file_io.tangential_store import (open_tangential_model,
                                           validate_tangential_model)
    from symmetry_maps import q_negation_index

    capacity = meta.tangential_capacity
    header = validate_tangential_model(
        handle["path"], expected_identity=handle["identity"], mesh_xy=mesh_xy,
        capacity=capacity)
    if header["digest"] != handle["digest"]:
        raise ValueError("GATE tangential_identity: W0 handle digest differs from model")
    if header.get("representation") not in ("scalar-trs-even-s", "scalar-ordered-ph"):
        raise ValueError("GATE tangential_static_w: a scalar charge store is required; "
                         f"got representation {header.get('representation')!r}")
    ordered = header["representation"] == "scalar-ordered-ph"
    Q, m = int(header["n_q_full"]), int(meta.mu_basis.n_packed)
    rows = np.asarray(rows, np.int64).reshape(-1)
    if rows.size == 0 or rows.min() < 0 or rows.max() >= Q:
        raise ValueError(f"GATE tangential_static_w: rows must be full-q rows in [0, {Q})")
    ambient = capacity.live_stages
    tile = -(-16 * rows.size * m * m // int(mesh_xy.size))
    capacity.reserve("w0.static_output", resident_bytes_per_rank=2 * tile,
                     workspace_bytes_per_rank=0, concurrent_with=ambient)
    capacity.live_stages = (*ambient, "w0.static_output")
    try:
        schedule = _tangential_memory_schedule(meta, header, mesh_xy=mesh_xy,
                                                layout=layout, stage="w0")
        counts = np.asarray(header["K"], np.int64)
        intervals = device_put_process_local(
            np.stack([np.zeros_like(counts), counts], axis=1),
            NamedSharding(mesh_xy, P()))
        minus_q = np.asarray(q_negation_index(tuple(int(v) for v in header["grid"])))
        with open_tangential_model(handle["path"], mesh_xy=mesh_xy) as reader:
            synthesis = _tangential_w_synthesis(
                reader, meta, header, None, schedule, mesh_xy=mesh_xy,
                layout=schedule.get("factor_layout", layout),
                weights_fn=_tangential_omega0_weights, stage="w0")
        from common.collectives import transpose_xy
        plus_at = _tangential_at_rows(meta, header, rows, mesh_xy=mesh_xy)
        # W_-(q) = W_+(-q)^T: W_+ at the rows -q, transposed in its endpoint faces.
        minus_at = (_tangential_at_rows(meta, header, minus_q[rows], mesh_xy=mesh_xy)
                    if ordered else None)
        face = NamedSharding(mesh_xy, P(None, "x", "y"))

        @partial(jax.jit, out_shardings=face)
        def static(factors, poles, intervals):
            W, Wt, _ = synthesis.w_kernel(factors, poles, intervals, (None, None), 0.0, 0.0)
            plus = plus_at(W, Wt)
            return plus + (transpose_xy(minus_at(W, Wt), mesh_xy) if ordered else plus)
        wc = None
        try:
            wc = static(*synthesis.resident_operands(), intervals)
        finally:
            synthesis.close(wc)
    finally:
        capacity.live_stages = ambient
    return wc


@lru_cache(maxsize=None)
def _chunk_major(mesh_xy, spec, n_chunks, width):
    """``[..., K] -> [n_chunks, ..., width]`` so a chunk is a local leading-axis index.

    Pads the pole columns to ``n_chunks*width`` (zero factors, unit poles:
    zero weight) and keeps the given face or replicated placement per chunk.
    """
    def split(a):
        pad = n_chunks*width - a.shape[-1]
        if pad > 0:
            a = jnp.pad(a, [(0, 0)]*(a.ndim-1) + [(0, pad)],
                        constant_values=1.0 if a.dtype == jnp.float64 else 0.0)
        a = a[..., :n_chunks*width].reshape(*a.shape[:-1], n_chunks, width)
        return jnp.moveaxis(a, -2, 0)
    return jax.jit(split, out_shardings=NamedSharding(mesh_xy, P(None, *spec)))


def _w_extents(meta, extents):
    """``(rows, cols)`` of one W(τ) parent tile, components merged with their centroids:
    the scalar store's ``(μ, μ)``, or a photon sector's ``(m·n_A, n·n_B)``."""
    if extents is None:
        m = int(meta.mu_basis.n_packed)
        return m, m
    return tuple(int(e) for e in extents)


#: Parent tiles the Σ window holds at its W(τ) realization peak, per parent of the panel:
#: the compiled window's temp on Al₂O₃ 4×4×4, N_μ 6000, P4 (13 parents, 5224 pole
#: columns; LORRAX_MEMORY_TRACE and its scheduled HLO), 21.10 GB on the face route and
#: 24.36 GB less the relaid axis factor (3.26) on the axis route, against 1.872 GB of
#: parent tiles: 11.27 on both.
_W_PAIR_TILES = 11.3


def _tangential_panel_cost(meta, header, b, c, *, mesh_xy, layout="face", extents=None):
    """Price the new buffers of one b-parent x c-column synthesis panel.

    Coordinator ruling12 separates unchanged spatial/ψ/Σ peak regression
    from this three-U admission.  W stays on the parent rows (the Σ kconv call
    unfolds it on its load), so no child W tile is priced.  ``extents``: a
    photon sector's ``(rows, cols)`` (:func:`_w_extents`).
    """
    # Factors and W tiles are mu x mu charge operators (factor spin axis 1)
    # on scalar and two-component decks; G alone carries the spinor axes.
    rows, cols = _w_extents(meta, extents)
    nq = int(header["n_q_irr"])
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile = 16 * rows*cols // (px*py)
    multiple = combined_divisor(px,py)
    c = padded_axis(c,multiple,name="tangential_K_chunk").carrier
    faces = 16 * b * c*(rows+cols) / (px*py)
    # (The square form is the scalar's own float expression.)
    axis_faces = (16*b*rows*c*(1/px+1/py) if rows == cols
                  else 16*b*c*(rows/px + cols/py))
    if extents is not None:
        # A photon sector (sector_sigma's own realization, not measured here):
        # parent, partner and fixed-size group accumulators coexist; on the axis
        # layout the retained axis factors, the reader's face carrier and the
        # weighted GEMM operands.
        peak = 6*b*tile + 8*b + 40*b*c*(rows+cols)/(px*py) + 64*b*c
        if layout == "axis":
            peak += 2*axis_faces
            faces = axis_faces
        return dict(resident_bytes_per_rank=int(np.ceil(faces)),
                    workspace_bytes_per_rank=int(np.ceil(peak-faces)))
    # The scalar window's peak is the W(τ) pair's realization (realize_pair:
    # the little-group realization and the fixed-q TRS projection), past the
    # GEMM: its two output tiles, their masked copies, the projected pair and
    # the per-group partials, _W_PAIR_TILES parent tiles in all.  The face
    # GEMM's own panels (distrib_la.panel_matmul, bounded by one tile) are
    # dead by then; the weights and poles scale with the columns.
    workspace = _W_PAIR_TILES*b*tile + 8*b + 64*b*c
    if layout == "axis":
        faces = axis_faces
        # The GEMM's relaid copy of one axis factor stays live across the
        # window's node loop, beside the pair.
        workspace += 16*b*c*rows/px
    return dict(resident_bytes_per_rank=int(np.ceil(faces)),
                workspace_bytes_per_rank=int(np.ceil(workspace)))


def _tangential_resident_bytes(meta, header, *, mesh_xy, layout, extents=None):
    """Per-rank bytes of the factors the synthesis holds for a whole Σ call.

    All n_q_irr parent faces at the store's whole-K carrier K̄, both
    orientations: 32·n·μ·K̄/P on the face layout, 16·n·μ·K̄·(1/Px+1/Py) with
    the pole columns replicated (axis layout), plus the replicated poles
    8·n·K̄ (a sector: μ·K̄ and ν·K̄ for its two endpoints, ``extents``).
    """
    from file_io.tangential_store import face_width

    rows, cols = _w_extents(meta, extents)
    nq = int(header["n_q_irr"])
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    k = face_width(mesh_xy, int(header["Kmax"]))
    pair = (16*(rows+cols)*k/(px*py) if layout == "face" else
            16*rows*k*(1/px + 1/py) if rows == cols else 16*k*(rows/px + cols/py))
    return int(np.ceil(nq*pair + 8*nq*k))


def _tangential_local_price(meta, header, *, mesh_xy, extents=None, factors=1):
    """Per-rank ``(resident, workspace)`` bytes of the synthesis with whole parents per rank.

    Resident: the one factor ``[ceil(nq/P), μ, K̄]`` (a two-factor sector,
    ``factors=2``: both, ``μ + ν``) and its poles.  Workspace: one parent's two
    GEMM operands, the rank's W rows (and a two-factor sector's partner rows)
    before the exchange, and the parent pair on the face with its realization
    temporaries (as :func:`_tangential_panel_cost`'s ``6·tile``).
    """
    from file_io.tangential_store import face_width

    m, n = _w_extents(meta, extents)
    nq = int(header["n_q_irr"])
    ranks = int(mesh_xy.size)
    k = face_width(mesh_xy, int(header["Kmax"]))
    rows = -(-nq // ranks)
    resident = 16 * rows * (m if factors == 1 else m + n) * k + 8 * rows * k
    workspace = (16 * (m + n) * k + 2 * factors * 16 * rows * m * n
                 + 6 * -(-16 * nq * m * n // ranks))
    return int(resident), int(workspace)


def tangential_panel_route(meta, header, *, mesh_xy, layout, budget, unit, extents=None,
                           prefer_axis=True):
    """``(layout, best)``: the factor placement and synthesis panel the budget admits.

    ``best`` is ``(cost, -b·c, b, c)`` (``cost``: panel passes per τ node) for
    ``b`` parents × ``c`` pole columns a panel, or None when none fits beside
    the resident factors.  ``budget``: the bytes per rank left beside the Σ
    call's ambient stages; ``unit``: the ledger's U, the bound on one NEW
    projector panel.  Pure in the shapes, so :func:`_tangential_memory_schedule`
    and the memory planner (``gw.stage_inventory``) take one route.  ``prefer_axis=False``
    keeps ``layout`` (the planner pricing a route the run was held to).
    """
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    nq, kmax = int(header["n_q_irr"]), int(header["Kmax"])
    sector = extents is not None
    multiple = combined_divisor(px,py)

    def workspace(b, c, layout):
        return _tangential_panel_cost(meta,header,b,c,mesh_xy=mesh_xy,
                                       layout=layout,extents=extents)["workspace_bytes_per_rank"]

    def search(layout):
        best = None
        if sector:
            left = budget - _tangential_resident_bytes(
                meta, header, mesh_xy=mesh_xy, layout=layout, extents=extents)
            return (1, -nq*kmax, nq, kmax) if workspace(nq, kmax, layout) <= left else None
        for b in range(1,nq+1):
            left = budget - _tangential_resident_bytes(
                meta, header, mesh_xy=mesh_xy, layout=layout)
            # The physical logical-U bound applies to every NEW projector
            # matrix, even when orbit packing pads the endpoint carrier. The
            # pre-existing full-q Sigma output is accounted separately above.
            if 16*b*meta.mu_basis.n_packed**2/(px*py) > unit:
                continue
            # workspace(j column multiples) = intercept + j*slope; both ends are
            # ceilinged byte counts, so a non-positive slope carries no width
            # information. Integer floor division keeps the sizing exact.
            p1, p2 = workspace(b, multiple, layout), workspace(b, 2*multiple, layout)
            slope, intercept = p2 - p1, 2*p1 - p2
            if slope <= 0:
                continue
            c = min(kmax, multiple*((left - intercept)//slope))
            if c < 1:
                continue
            cost = ((nq+b-1)//b)*((kmax+c-1)//c)
            candidate = (cost,-b*c,b,c)
            if best is None or candidate[:2] < best[:2]:
                best = candidate
        return best

    best = search(layout)
    # The factors do not depend on tau; only the causal weight does. Face
    # factors make every tau's GEMM a per-q distributed SUMMA that
    # re-broadcasts the same panels; pole columns replicated (axis
    # orientation) make it local. Take that placement whenever it needs no
    # more panel passes than the face schedule (the sector route measured
    # Fe 4^3 Sigma tau 69.4 -> 42.0 s).
    if layout == "face" and prefer_axis:
        replicated = search("axis")
        if replicated is not None and (best is None or replicated[0] <= best[0]):
            layout, best = "axis", replicated
    return layout, best


def _tangential_memory_schedule(meta, header, *, mesh_xy, layout="face", stage="sigma",
                                 linalg=None, extents=None, factors=1):
    """Price the resident factors, size the τ panels from what is left, admit.

    The factors are read once per Σ call and stay resident
    (:func:`_tangential_resident_bytes`); only the synthesis workspace of one
    parent panel × pole-column chunk depends on (b, c), and the chunk count
    degenerates to one when everything fits (TASTE 96).  Caller-bound
    live_stages charge other NEW tangential objects. Per coordinator
    ruling12, the unchanged spatial/ψ/Σ footprint and its one full-q W are
    reported separately against the incumbent (<=1.05x).

    Placement, in order: the replicated pole columns (``axis``) when the panel
    search admits them (no exchange per node); else, on a ``linalg = local``
    deck (the resolved ``linalg``) whose whole parents fit per rank
    (``tangential_execution.whole_parent_execution``, the bank's rule), whole
    parents (``factor_layout='local'``, :func:`_tangential_contract_local`:
    only W(τ) moves); else the face SUMMA panels.

    A photon sector (``gw.mpa.sector_sigma.sector_synthesis``) takes the same
    rule with its tile ``extents`` (rows, cols) and ``factors`` (2: a mixed
    CT/TC sector's two factors): its synthesis is one panel of every parent
    and pole column, so only that panel is admissible (the face route always
    is: its SUMMA panels are bounded by one W tile from the shapes).
    """
    capacity = getattr(meta, "tangential_capacity", None)
    if capacity is None:
        raise ValueError("GATE tangential_capacity: missing current-map CapacityLedger")
    concurrent = capacity.live_stages
    accepted = {row["stage"]: row for row in capacity.entries}
    caller_bytes = sum(accepted[name][key] for name in concurrent for key in
                       ("resident_bytes_per_rank", "workspace_bytes_per_rank"))
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    n, spin, Q = (int(header[key]) for key in
                  ("n_mu_logical", "nspinor", "n_q_full"))
    nq, kmax = int(header["n_q_irr"]), int(header["Kmax"])
    # Compare the geometry itself, in integers. The derived unit is
    # 16*Q*(spin*mu)^2 before the mesh divides it; that numerator passes 2**53
    # at the sizes LORRAX targets, where float equality stops being exact.
    sector = extents is not None
    if not sector and tuple(int(capacity.geometry[key]) for key in
             ("nq", "nspinor", "nmu", "px", "py")) != (Q, spin, n, px, py):
        raise ValueError("GATE tangential_capacity: store/current-map geometry mismatch")
    U = capacity.U_bytes_per_rank
    if kmax == 0:
        receipt = capacity.reserve(f"{stage}.synthesis", resident_bytes_per_rank=0,
                                   workspace_bytes_per_rank=0, concurrent_with=concurrent)
        return dict(status=receipt["status"],parent_capacity=nq,column_capacity=1,
                    capacity_receipt=receipt,route="empty")
    if not sector:
        tables = _tangential_panel_tables(meta, header, (0,nq), mesh_xy=mesh_xy)
        _require_local_maps(tables["certificates"])
    rows_w, cols_w = _w_extents(meta, extents)
    # The ledger owns the hardware limit (ruling24); 3U is a scaling
    # receipt. A zero-byte planning reservation prices the existing ambient set.
    admission = capacity.reserve(
        f"{stage}.panel_budget", resident_bytes_per_rank=0,
        workspace_bytes_per_rank=0, concurrent_with=concurrent)
    budget = math.floor(admission["available_device_bytes_per_rank"]
                        - admission["aggregate_bytes_per_rank"])
    multiple = combined_divisor(px,py)

    layout, best = tangential_panel_route(meta, header, mesh_xy=mesh_xy, layout=layout,
                                          budget=budget, unit=U, extents=extents)
    # Where the replicated columns do not fit, whole parents per rank keep
    # the contraction local and move only W (one tile per node), against the
    # face SUMMA's per-node re-gather of every factor panel.
    if layout != "axis" and linalg == "local" and (
            sector or int(header.get("factor_components", 1)) == 1):
        from gw.tangential_execution import whole_parent_execution
        execution, whole_resident, whole_workspace = whole_parent_execution(
            lambda e: (_tangential_local_price(meta, header, mesh_xy=mesh_xy, extents=extents,
                                                factors=factors) if e == "local"
                       else (_tangential_resident_bytes(meta, header, mesh_xy=mesh_xy,
                                                         layout=layout, extents=extents), 0)),
            ledger=capacity, whole=int(meta.n_rmu))
        if execution == "local":
            receipt = capacity.reserve(
                f"{stage}.synthesis", resident_bytes_per_rank=whole_resident,
                workspace_bytes_per_rank=whole_workspace, concurrent_with=concurrent)
            return dict(status=receipt["device_budget_status"], unit_bytes=U,
                        factor_layout="local",
                        peak_live_bytes_per_rank=receipt["aggregate_bytes_per_rank"],
                        peak_in_U=receipt["aggregate_bytes_per_rank"]/U,
                        parent_capacity=nq, column_capacity=kmax,
                        resident_factor_bytes_per_rank=whole_resident,
                        caller_live_bytes_per_rank=caller_bytes, capacity_receipt=receipt,
                        route="local_parent",
                        inherited_sigma_peak_status="NOT_MEASURED",
                        projection_matrix_bytes_per_rank=int(16*nq*rows_w*cols_w
                                                             / (px*py)))
    b,c = (nq,kmax) if sector else (1,multiple) if best is None else best[2:]
    footprint = _tangential_panel_cost(meta,header,b,c,mesh_xy=mesh_xy,layout=layout,
                                        extents=extents)
    resident = _tangential_resident_bytes(meta, header, mesh_xy=mesh_xy, layout=layout,
                                           extents=extents)
    projection_bytes = 16*b*rows_w*cols_w/(px*py)
    if not sector and projection_bytes > U:
        from lxkit import memory
        memory.admit(f"{stage} parent star (all-P logical bound)",
                     memory.priced(projection_bytes, "closed form"), U, device=False)
    receipt = capacity.reserve(
        f"{stage}.synthesis", resident_bytes_per_rank=resident,
        workspace_bytes_per_rank=footprint["workspace_bytes_per_rank"],
        concurrent_with=concurrent)
    return dict(status=receipt["device_budget_status"], unit_bytes=U,
                factor_layout=layout,
                peak_live_bytes_per_rank=receipt["aggregate_bytes_per_rank"],
                peak_in_U=receipt["aggregate_bytes_per_rank"]/U,
                parent_capacity=b,column_capacity=c,
                resident_factor_bytes_per_rank=resident,
                caller_live_bytes_per_rank=caller_bytes,capacity_receipt=receipt,
                route="local_parent",
                inherited_sigma_peak_status="NOT_MEASURED",
                projection_matrix_bytes_per_rank=int(projection_bytes))


def _geometry_residue(B, B_odd):
    """A nonzero witness for either ordered residue, or incumbent ``B``."""
    if B_odd is None:
        return B
    plus = B + B_odd
    minus = B - B_odd
    return jnp.where(jnp.abs(plus) > 0.0, plus, minus)


def _refuse_nonfinite_pole_slab(lo, Omega, B, B_odd=None):
    """Finite-reduce one streamed pole slab before it reaches any planner."""
    arrays = [("Omega_p", Omega), ("B_p", B)]
    if B_odd is not None:
        arrays.append(("B_odd_p", B_odd))
    finite = jnp.stack([jnp.all(jnp.isfinite(value))
                        for _, value in arrays])
    flags = np.asarray(jax.device_get(finite), dtype=bool)
    if np.all(flags):
        return
    bad = [name for (name, _), ok in zip(arrays, flags) if not ok]
    width = int(Omega.shape[0])
    raise ValueError(
        "MPA streamed pole slab contains non-finite payload before window "
        f"planning/execution: pole_range=[{int(lo)},{int(lo) + width}), "
        f"datasets={bad}")


def _bounded_pole_batch_size(value):
    size = int(value)
    if not 1 <= size <= 8:
        raise ValueError("MPA pole_batch_size must be in [1, 8]")
    return size


def _batch_rows(row, batch):
    """Relocalize one window's pole ranges into a fixed batch-width carrier.

    The tau kernel's executable signature must not depend on how many poles a
    particular pane/product window selects.  Inactive rows therefore occupy
    the remaining batch slots with an impossible ``a`` interval.  All windows
    over a resident batch then call the same jitted callable with identical
    shapes, dtypes, and shardings; only the selector values change. The
    returned int32 count bounds the occupied prefix so empty slots do not
    execute the pole-field arithmetic.
    """
    batch = tuple(int(p) for p in batch)
    local = {int(p): i for i, p in enumerate(batch)}
    keep = [i for i, p in enumerate(row.pole_indices) if int(p) in local]
    if not keep:
        return None
    capacity = len(batch)
    if len(keep) > capacity:
        raise ValueError(
            "one MPA window selects a resident pole more than once; "
            f"{len(keep)} selector rows exceed batch width {capacity}")
    count = len(keep)
    pole_indices = np.zeros(capacity, dtype=np.int32)
    pole_indices[:count] = [local[int(row.pole_indices[i])] for i in keep]
    # ``a > +inf`` is false for every finite pole.  Keeping all six values
    # finite-or-infinite (never NaN) also makes the inactive path harmless
    # under XLA predicate motion.
    bounds = np.broadcast_to(
        np.asarray((np.inf, -np.inf, np.inf, np.inf, -np.inf, -np.inf),
                   np.float64),
        (capacity, 6),
    ).copy()
    bounds[:count] = np.asarray(row.bounds[keep], np.float64)
    phase_real = np.zeros(capacity, dtype=bool)
    phase_real[:count] = np.asarray(row.phase_real[keep], bool)
    return (
        pole_indices,
        bounds,
        phase_real,
        np.int32(count),
    )


def _admit(compiled, meta, stage, *, native=0, resident=0, counted=0, peak=None):
    """Reserve a compiled executable's peak; ``counted`` argument bytes are charged elsewhere.
    ``peak`` passes an ``aot_kernel_peak_bytes`` breakdown the caller already read (its cuFFT
    term is the announced conservative figure when the query was unavailable). The
    reservation is the largest figure any rank read, so the ledger stays alike on every rank."""
    from runtime.aot_memory import aot_kernel_peak_bytes, agreed_chunk
    if peak is None:
        peak = aot_kernel_peak_bytes(compiled)
    meta.tangential_capacity.reserve(
        stage, resident_bytes_per_rank=resident,
        workspace_bytes_per_rank=-agreed_chunk(-(max(0, int(peak.total) - counted) + int(native))),
        concurrent_with=meta.tangential_capacity.live_stages)
    return compiled


def _numeric_table(value):
    """A nested list or tuple of Python numbers as one array, else ``None``.

    ``None`` too when the array would not keep every value exactly: a float or
    complex table with a magnitude at or above 2**53, where an integer
    promoted to float64 can merge with its neighbour (``[0.5, 2**53+1]`` and
    ``[0.5, 2**53]``), so the caller keys it element by element.
    """
    if not value or not all(isinstance(v, (bool, int, float, complex, np.number, list, tuple))
                            for v in value):
        return None
    try:
        table = np.asarray(value)
    except (ValueError, OverflowError):  # ragged, or an integer outside every dtype
        return None
    if table.dtype.kind not in "biufc":
        return None
    if table.dtype.kind in "fc" and table.size and not np.abs(table).max() < 2.0**53:
        return None
    return table


def _static_key(value):
    """Hashable content key of a small table tree (arrays by bytes digest).

    A store header carries its symmetry tables as nested lists (qirr's
    permutations, wraps and orbits); each is digested as one array, not
    element by element (0.35 s per SC map on Na 8^3, 48 operations).
    """
    import hashlib
    if isinstance(value, dict):
        return tuple(sorted((k, _static_key(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        table = _numeric_table(value)
        if table is None:
            return tuple(_static_key(v) for v in value)
        value = table
    if isinstance(value, (np.ndarray, jax.Array)):
        a = np.asarray(value)
        return ('array', a.shape, a.dtype.str,
                hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())
    return value


class WSynthesis:
    """A tangential model's bound W(τ) synthesis: kernel, per-window operands, lifetime.

    ``w_kernel(*window_operands(space, intervals), ref, time)`` is
    W(τ) in its consumer's operand layout and is traceable: it runs inside the
    window executable.  ``window_intervals(indices, bounds)`` is the host plan
    work (the pole intervals, ``None`` when the model has none); the Σ
    executor stacks it over windows into its window table and passes the
    window's device row to ``window_operands``, which adds the window's branch
    tables (the valence branch of an ordered model reads -q), so both
    branches share one program.
    ``resident_operands()`` are the device factors its
    stage already charged, ``native`` its GEMM's native workspace, ``close``
    releases them, ``key`` is the static configuration ``w_kernel`` closes
    over.  ``tile_bytes`` is one W(τ) parent tile's bytes per rank.
    """

    def __init__(self, w_kernel, window_operands, resident_operands, close, native, key,
                 *, tile_bytes=0, window_intervals=None):
        self.key = key
        self.window_intervals = window_intervals
        self.tile_bytes = int(tile_bytes)
        self.w_kernel = w_kernel
        self.window_operands = window_operands
        self.resident_operands = resident_operands
        self.close = close
        self.native = int(native)


_SYNTHESIS_TAU = {}


class SynthesisTau:
    """One τ body for the window executable: W(τ) synthesis and Σ(τ) in one program.

    Serves the scalar tangential route and every photon sector.
    ``window_kernel(space)`` is the traceable ``fn(*arguments, t, active_count)``
    of :meth:`DeviceOmegaAccumulator.integrate_window`: one for both W branches,
    unless the synthesis reads one W orientation per branch
    (``WSynthesis.branch_orientation``), then one per orientation; ``window_arguments`` swaps in the right endpoint's operands and
    the synthesis's per-window operands.  Neither closes over a device
    buffer, so the accumulator's runner cache retains no factors.
    ``kconv_tables`` (the Σ kconv call's placed load tables, ``ppm_tau_kernel.sigma_kconv_tables``,
    or a function of the window's ``space`` returning its branch's tables)
    rides the window arguments too and reaches ``spatial`` as its last
    argument, so no window program holds table constants.  ``overlap``: the
    window runs two nodes per loop trip (``gw.ppm_accumulators.WINDOW_OVERLAP``).
    """

    def __init__(self, spatial, synthesis, right_yr, right_proj, native, stage, meta, key, plans,
                 kconv_tables=None, overlap=False):
        self._spatial, self._synthesis = spatial, synthesis
        self.overlap = bool(overlap)
        self._right = (right_yr, right_proj)
        # Mode 7's run-time split-arm scratch (the pass plan's ``scratch``) is outside the
        # compiled figure, so it joins the native workspace of every check.
        from gw.ppm_tau_kernel import sigma_pass_price
        native += int((sigma_pass_price(spatial) or {}).get("scratch", 0))
        self._native, self._stage, self._meta = native, stage, meta
        self._key, self._plans = key, plans
        self._kconv_tables = kconv_tables
        self._admitted = False

    def window_kernel(self, space=None):
        """The τ body, one function object per static configuration.

        The window runner is cached on this object, so returning the first
        map's body for an equal configuration (same shapes, mesh, layout,
        parent plans and W synthesis) lets every later SC map dispatch the
        compiled window executable instead of recompiling it.
        """
        pick = getattr(self._synthesis, "branch_orientation", None)
        orientation = "pair" if space is None or pick is None else pick(space)
        key = (self._key, self._synthesis.key) + (() if orientation == "pair" else (orientation,))
        if key not in _SYNTHESIS_TAU:
            spatial = self._spatial
            w_kernel = (self._synthesis.w_kernel if orientation == "pair"
                        else self._synthesis.w_kernel_for(space))

            def tau(xn, yr, xr, yn, energies, weight, w_operands, e_ref_a, e_ref_b, kconv_tables, t,
                    _active):
                interactions = w_kernel(*w_operands, e_ref_b, t)
                if kconv_tables is None:
                    return spatial(xn, yr, xr, yn, energies, weight, e_ref_a, t, interactions)
                return spatial(xn, yr, xr, yn, energies, weight, e_ref_a, t, interactions, kconv_tables)
            # The plans ride along so the ids in the key cannot be reused.
            _SYNTHESIS_TAU[key] = (self._plans, tau)
        return _SYNTHESIS_TAU[key][1]

    def window_arguments(self, xn, xr, energies, weight, e_ref_a, e_ref_b, space, intervals):
        w_operands = self._synthesis.window_operands(space, intervals)
        tables = self._kconv_tables
        return (xn, self._right[0], xr, self._right[1], energies, weight, w_operands,
                e_ref_a, e_ref_b, tables(space) if callable(tables) else tables)

    def fits(self, compiled):
        """Whether ``compiled`` fits the budget beside the live stages.

        :meth:`admit`'s ledger row, priced by ``CapacityLedger.preview`` and
        not recorded, on the largest compiled figure any rank read
        (``runtime.aot_memory.agreed_chunk``), so every rank decides alike.
        """
        from runtime.aot_memory import aot_kernel_peak_bytes, agreed_chunk
        counted = sum(int(x.addressable_shards[0].data.nbytes)
                      for x in jax.tree.leaves(self._synthesis.resident_operands()))
        peak = aot_kernel_peak_bytes(compiled)
        workspace = -agreed_chunk(-(max(0, int(peak.total) - counted) + int(self._native)))
        ledger = self._meta.tangential_capacity
        row = ledger.preview(resident_bytes_per_rank=0, workspace_bytes_per_rank=workspace,
                             concurrent_with=ledger.live_stages)
        return row["device_budget_status"] == "PASS"

    def admit(self, compiled, arguments):
        """Reserve the first window executable; the resident factors are the synthesis's stage."""
        if self._admitted:
            return
        counted = sum(int(x.addressable_shards[0].data.nbytes)
                      for x in jax.tree.leaves(self._synthesis.resident_operands()))
        from runtime.aot_memory import aot_kernel_peak_bytes
        with timing.section('tau.memcheck'):
            peak = aot_kernel_peak_bytes(compiled)
        _admit(compiled, self._meta, self._stage, native=self._native, counted=counted,
               peak=peak)
        self._admitted = True
        from gw.ppm_tau_kernel import sigma_pass_price
        plan = sigma_pass_price(self._spatial)
        if plan is not None:
            # The priced row passes, from the window executable
            # (runtime.aot_memory): its new bytes beside the synthesis's resident
            # operands plus the synthesis GEMM's native workspace.
            from lxkit import memory
            got = int(peak.resident_increment) + int(self._native)
            shape = (f"{plan['passes']} row pass(es)" if "passes" in plan
                     else f"d={plan['d']}/{plan['ns']}")
            # Overlapped: the second node's W pair and its synthesis output
            # are live beside the first node's passes.
            second = 3 * self._synthesis.tile_bytes if self.overlap else 0
            if second:
                shape += ", two nodes per trip"
            memory.book(memory.Price(
                operands=memory.Term(float(counted), source="synthesis resident operands "
                                     "(shard bytes)"),
                xla=memory.Term(float(max(plan["new"] + second, got)),
                                source=f"Sigma tau, compiled window {shape}"),
                label="Sigma tau sweep"), stage="sigma.tau_sweep")


def _sigma_window_table(accumulator, synthesis, plan, capacity):
    """The Σ window table of a tangential sweep: every planned window's operands, placed once.

    Rows follow the plan (the sweep's one pass).  Fields: the coefficient
    inputs of :meth:`DeviceOmegaAccumulator.window_table` (nodes padded to
    ``capacity``, the states the window's frequencies own (on the grid, its
    frequencies on the full axis), sign, prefactor, reference sum) and the
    window operands -- the active pole count, the exact state interval,
    the two reference energies and
    the synthesis's pole intervals (``WSynthesis.window_intervals``).
    """
    extras = dict(
        active=[np.int32(len(row.pole_indices)) for row in plan],
        state_bounds=[np.asarray((row.window.E_min if row.window.E_min is not None else -np.inf,
                                  row.window.E_max if row.window.E_max is not None else np.inf))
                      for row in plan],
        e_ref_a=[np.float64(row.window.E_ref_A) for row in plan],
        e_ref_b=[np.float64(row.window.E_ref_B) for row in plan])
    if synthesis.window_intervals is not None:
        extras["intervals"] = [np.ascontiguousarray(synthesis.window_intervals(
            row.pole_indices, row.bounds)) for row in plan]
    windows = [dict(t=row.window.nodes.t, alpha=row.window.nodes.alpha,
                    omega_indices=row.omega_idx, omega_values=row.omega_abs,
                    omega_sign=row.window.omega_sign, prefactor=row.window.prefactor,
                    e_ref_sum=row.window.E_ref_A + row.window.E_ref_B) for row in plan]
    return accumulator.window_table(windows, capacity=capacity, extras=extras)


def _window_parent_inputs(row, plan, sharding):
    """One branch's parent energies, support and signed occupation weight.

    Host support is selected by the typed parent map before its device
    placement; no full-k mask is uploaded just to discard the child rows.
    """
    def place(value):
        value = plan.parent_rows(value)
        return value if isinstance(value, jax.Array) else device_put_process_local(value, sharding)
    return (place(row.E_A), place(row.window.mask_A),
            None if row.band_weight is None else place(row.band_weight))


@lru_cache(maxsize=None)
def _window_selector(weighted, interval):
    """Current parent-state selector: exact branch support and ``(lo, hi]``.

    Explicit one-window masks without an interval keep their original
    semantics. A fractional or signed MP weight is multiplied only after
    the same support/interval selection as the box planner.
    """
    def select(mask, energy, weight, bounds):
        selector = (mask & (energy > bounds[0]) & (energy <= bounds[1])
                    if interval else mask)
        if not weighted:
            return selector
        return selector.astype(jnp.float64) * jnp.reshape(weight, selector.shape)
    return jax.jit(select)


def _pack_pole_fields(basis, Omega, B, B_odd, *, consume=False):
    """Canonical pole fields to this run's packed centroid face.

    ``consume`` is a final-read handoff after the source census; store and
    borrowed/multi-read inputs keep their buffers. Scalar MPA poles stay
    scalar, while elementwise GN poles follow the residue permutation.
    """
    mu = int(basis.n_canonical)
    B = basis.pack_operator(B, consume=consume)
    if B_odd is not None:
        B_odd = basis.pack_operator(B_odd, consume=consume)
    if Omega.ndim >= 2 and tuple(Omega.shape[-2:]) == (mu, mu):
        Omega = basis.pack_operator(Omega, consume=consume)
    return Omega, B, B_odd


def _integrate_sigma_batches(
    wfns,
    batches,
    n_poles,
    plan,
    request,
    meta,
    mesh_xy,
    *,
    pole_batch_size,
    brackets=None,
    band_counts=None,
    odd_residue_off=False,
    w_synthesis=None,
    tau_kernel_factory=None,
    q_wedge=None,
    tau_capacity=None,
    omega_grid_ry=None,
    keep_branches=False,
    matrix_counts=None,
    print_fn,
    consume_poles=False,
):
    """One spatial executor for streamed fit slabs: one executable per window.

    Each planned window runs its τ nodes in one device ``fori_loop``
    (:meth:`DeviceOmegaAccumulator.integrate_window`).  A tangential model
    (``w_synthesis``, a :class:`WSynthesis`) synthesizes W(τ) inside that
    body through :class:`SynthesisTau`: the scalar route over the shared
    ``sigma_kij``, a photon sector over its own spatial kconv call
    (``tau_kernel_factory``).

    ``q_wedge``: the slabs are on the q wedge (GN-PPM, owner 2026-09-25);
    W(τ) is built on the wedge and read by the Sigma convolution through the
    wedge's unfold tables (mathdx mode 9), whose device tables ride the
    residue argument. A full-zone scalar source uses the identity table of
    the same row owner; this changes neither source storage nor its read.

    ``request`` (``gw.ppm_sigma.OnShellRequest``): the sweep folds the on-shell
    pair and diagonal slots (``gw.ppm_accumulators``) at its energies; its
    frequency list is the one the windows were planned on.  The result is an
    ``OnShellSigma`` (no brackets) or a ``BandCountCube``.  ``request`` None
    (``sigma_omega_grid_debug``) folds Sigma_c onto ``omega_grid_ry``: the
    result is the ``(n_omega, nk, nb, nb)`` cube or a grid ``BandCountCube``.

    ``keep_branches``: keep the causal branch axis.  Every planned window
    belongs to one branch (``row.space``: ``"cond"``, the particle branch of
    weight 1 - f, or ``"val"``, the hole branch of weight f); each branch folds
    into its own accumulator, so the sweep is the same one sweep (the same
    windows, nodes and compiled runner; one more output buffer per branch) and
    ``SigmaOmegaResult.branches`` maps each space to its Sigma, of the same
    type as ``sigma_c_kij``, which is then their sum
    (docs/theory/td_agw_dynamical.md §1.5: the out- and in-scattering rates
    are the branches' anti-Hermitian parts).  False is the incumbent single
    accumulator, bit for bit."""
    # Band fences are profiling boundaries (see ``_unfenced``).  This executor
    # is shared with the incumbent elementwise-MPA route (``w_synthesis is
    # None``), which is never fenced whatever a harness has installed.
    synthesis = w_synthesis is not None
    fence = _band_fence if synthesis else _unfenced
    fence('tau.setup', sync_ranks=timing.stage_sync())
    with timing.section('tau.setup'):
        s = wfns.slices
        sigma_axis = sigma_band_axis(
            int(s.nb_sigma), mesh_xy, ansatz="dynamic")
        bracketed = brackets is not None
        if bracketed:
            brackets = tuple(
                (int(lo), None if hi is None else int(hi))
                for lo, hi in brackets)
            if not brackets:
                raise ValueError("MPA Sigma band-bracket plan must be nonempty")
        face_kwargs = sigma_face_kernel_kwargs(wfns)
        k_unfold_plan = wfns.green_parent.plan
        (psi_coh_xn, psi_coh_yr,
         psi_proj_xr, psi_proj_yn, _, _) = parent_sigma_operands(wfns)
        psi_proj_xr = pad_to_axis(
            psi_proj_xr, sigma_axis, axis=1)
        psi_proj_yn = pad_to_axis(
            psi_proj_yn, sigma_axis, axis=3)
        if tau_kernel_factory is None and not synthesis and q_wedge is None:
            # Full-zone scalar residues use the same bounded row owner as
            # an irreducible wedge. This is metadata for an identity load,
            # not another W tensor; source reads and the canonical->packed
            # I/O seam remain with their existing owners.
            from symmetry_maps import QirrOperator
            n_mu = int(face_kwargs["face_shape"][2])
            n_q = int(np.prod((meta.nkx, meta.nky, meta.nkz)))
            q_wedge = dataclasses.replace(QirrOperator.whole_zone(
                jax.ShapeDtypeStruct((n_q, n_mu, n_mu), jnp.complex128)), values=None)
        scalar_subtile = tau_kernel_factory is None
        subtile_faces = ((psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn)
                         if scalar_subtile else None)
        if subtile_faces is not None:
            # Overlap Green operand placement XLA compile with sweep/window setup.
            from gw.subtile_stream import _compiled_green_placement
            _compiled_green_placement(mesh_xy, "axis", subtile_faces, ahead=True)
        if synthesis and tau_kernel_factory is not None:
            # Photon sectors retain their own existing axis-layout contract.
            from gw.subtile_stream import green_operand_program
            psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn = green_operand_program(mesh_xy, "axis")(
                psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn)
        spatial_shape = (
            int(k_unfold_plan.n_parent), sigma_axis.carrier, sigma_axis.carrier)
        face_kwargs["face_band_extent"] = sigma_axis.carrier
        output_sharding = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        if matrix_counts is not None and request is None:
            raise ValueError("MPA Sigma matrix_counts (band_extrapolation_checkpoints) "
                             "needs the on-shell sweep")
        defer_finish = False
        if request is None:
            omega = np.asarray(omega_grid_ry, np.float64)
            if omega.ndim != 1 or not omega.size:
                raise ValueError("omega_grid_ry must be a nonempty vector")

            def new_accumulator():
                return _grid_accumulator(omega, spatial_shape, output_sharding,
                                         brackets if bracketed else None,
                                         sigma_axis, mesh_xy)
        else:
            if request.parent_ry.shape[1] != int(k_unfold_plan.n_parent):
                raise ValueError(f"on-shell Sigma: the request holds {request.parent_ry.shape[1]} "
                                 f"parent k rows, the k plan {k_unfold_plan.n_parent}")
            n_counts = len(brackets) if bracketed else 1
            keep = None
            if matrix_counts is not None:
                # band_extrapolation_checkpoints: the kept matrices are the
                # main plan's N1 and N3 among the union's counts.
                keep = tuple(sorted({int(i) for i in matrix_counts}))
                if not bracketed or not keep or keep[0] < 0 or keep[-1] >= n_counts:
                    raise ValueError(
                        f"MPA Sigma matrix_counts {matrix_counts} must index the "
                        f"{n_counts} band counts of a bracketed on-shell sweep")
            n_matrix = len(keep) if keep is not None else (2 if n_counts > 1 else 1)
            # Defer reduce_scatter_to_band_block out of every tau node to once per
            # window whenever the rank-local window accumulator fits TILE_BYTES
            # (10k-band safe: huge nb_sigma automatically keeps per-tau finish).
            from runtime.tiles import TILE_BYTES
            px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
            local_win_bytes = 16 * spatial_shape[0] * (
                2 * n_matrix * sigma_axis.carrier * sigma_axis.carrier
                + n_counts * int(request.n_slot) * sigma_axis.carrier)
            defer_finish = (scalar_subtile and px == py and px * py > 1
                            and local_win_bytes <= TILE_BYTES)
            n_br_key = len(brackets) if bracketed else None
            deferred_reduce = (_on_shell_local_reduce(n_br_key, keep)
                               if defer_finish else None)

            def new_accumulator():
                return DeviceOmegaAccumulator(
                    request, carrier=sigma_axis.carrier, sharding=output_sharding,
                    reduce=_on_shell_reduce(mesh_xy, n_br_key, keep),
                    deferred_reduce=deferred_reduce,
                    shape=(((2, *spatial_shape),) * n_matrix,
                           ((request.n_slot, spatial_shape[0], sigma_axis.carrier,
                             int(mesh_xy.shape["y"])),) * n_counts))
        # keep_branches: one total per causal branch, both always present (a
        # branch with no window finalizes to zeros).  The window table, the
        # window counter and the parent tables read no total and are the same
        # for every accumulator of this call, so the first one serves them.
        accumulators = ({space: new_accumulator() for space in BRANCH_SPACES}
                        if keep_branches else None)
        accumulator = (new_accumulator() if accumulators is None
                       else accumulators[BRANCH_SPACES[0]])

        kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))

        def scalar_tau(sum_layout, prepared):
            if not synthesis:
                return get_shared_sigma_tau_kernel(
                    mesh_xy=mesh_xy, kgrid=kgrid, brackets=brackets,
                    q_wedge=q_wedge, sum_layout=sum_layout,
                    defer_finish=defer_finish, **face_kwargs)
            from gw.ppm_tau_kernel import sigma_kconv_tables, sigma_pass_price
            sigma_kij = _get_sigma_kij_kernel(
                mesh_xy=mesh_xy, kgrid=kgrid, brackets=brackets,
                q_wedge=w_synthesis.q_wedge, sum_layout=sum_layout,
                defer_finish=defer_finish, **face_kwargs)

            def scalar_spatial(xn, yr, xr, yn, energies, weight, e_ref, t, interactions,
                               g_load, sigma_kij=sigma_kij):
                return sigma_kij(xn, yr, xr, yn, energies, weight, e_ref, t, *interactions,
                                 g_load)
            scalar_spatial.price = sigma_pass_price(sigma_kij)
            spatial_key = ("scalar-parent", mesh_xy, kgrid, brackets, sum_layout,
                           bool(defer_finish),
                           w_synthesis.q_wedge.wedge_key(),
                           tuple(sorted(face_kwargs.items(), key=lambda kv: kv[0])))
            from gw.ppm_accumulators import window_pairing
            return SynthesisTau(
                scalar_spatial, w_synthesis, prepared[1], prepared[3], w_synthesis.native,
                "sigma.synthesis.window", meta, spatial_key, (k_unfold_plan,),
                kconv_tables=sigma_kconv_tables(mesh_xy, k_unfold_plan),
                overlap=window_pairing(mesh_xy))

        if tau_kernel_factory is not None:
            tau_kernel = tau_kernel_factory(w_synthesis, sigma_axis)
        else:
            # The first window prices its complete executable at abstract
            # placement outputs before any full summed-band axis bank exists.
            tau_kernel = None
        # The residues' carrier on the wedge: the pair-transpose tables with
        # their device load, placed once per run (see ppm_tau_kernel).
        q_pair = (None if q_wedge is None else dataclasses.replace(
            q_wedge, values=None, load=None, trs_rule="pair_transpose").with_load(mesh_xy))
        # The Green kconv call's tables on the wedge, placed once per run and plan
        # (ppm_tau_kernel.sigma_kconv_tables): a τ argument, never a constant.
        g_load = None
        if q_wedge is not None and tau_kernel_factory is None and not synthesis:
            from gw.ppm_tau_kernel import sigma_kconv_tables
            g_load = sigma_kconv_tables(mesh_xy, k_unfold_plan)
        small = NamedSharding(mesh_xy, P())
        # A held SC plan's executables keep one node capacity (the session's
        # largest, never lowered), so a refit recompiles them only if it
        # raises it; a one-shot sizes it from its own windows.
        tau_capacity = max(max((len(row.window.nodes.t) for row in plan), default=0),
                           int(tau_capacity or 0))
        window_table = counter = None
        window_index = 0
        if synthesis:
            # Every window's operands (nodes, coefficient inputs, intervals,
            # band masks, reference energies, active count) placed once per Σ
            # call; a window reads its row on device behind the counter.
            window_table = _sigma_window_table(accumulator, w_synthesis, plan, tau_capacity)
            counter = accumulator.window_counter()
            if request is not None:
                log.debug(f"  Sigma window table: {len(window_table.nodes)} windows, "
                         f"{window_table.nbytes / 2**20:.2f} MiB per device")

        n_sweeps = n_tau = 0
        batch_size = int(pole_batch_size)
        sweep_started = False
        max_b = max_d = 0.0
        # The same bar as the zeta fit and the W roles (common.progress); the
        # step count is exact because window/batch membership is a pure function
        # of the pole ranges the sweep will visit.  Owner request 2026-09-03.
        total_tau = 0
        if synthesis:
            # A synthesis finishes W inside each τ node: its q/K panels are
            # storage work, never additional state-pole product windows.
            total_tau = sum(len(np.asarray(row.window.nodes.t)) for row in plan)
        else:
            for _lo in range(0, int(n_poles), batch_size):
                _batch = tuple(range(_lo, min(_lo + batch_size, int(n_poles))))
                for _row in plan:
                    if _batch_rows(_row, _batch) is not None:
                        total_tau += len(np.asarray(_row.window.nodes.t))
        progress = LoopProgress(
            max(1, total_tau), title="Sigma tau sweep",
            item_name="tau node", max_updates=20)
        progress.start()
    for lo, Omega, B, B_odd in batches:
        if not synthesis and getattr(meta, 'mu_basis', None) is not None:
            # The pole store keeps the canonical centroid order; the run
            # computes in its packed order.  Pack every operator-shaped pole
            # field once per batch at this read seam.  GN-PPM's pole frequency
            # is per (q, mu, nu) and follows the residues; MPA's scalar poles
            # are left alone.
            Omega, B, B_odd = _pack_pole_fields(
                meta.mu_basis, Omega, B, B_odd, consume=consume_poles)
        if B_odd is not None:
            max_b = max(max_b, float(jax.device_get(jnp.max(jnp.abs(B)))))
            max_d = max(
                max_d, float(jax.device_get(jnp.max(jnp.abs(B_odd)))))
            if odd_residue_off:
                B_odd = jnp.zeros_like(B_odd)
        width = 0 if synthesis else int(Omega.shape[0])
        batch = tuple(range(int(lo), int(lo) + width))
        for row in plan:
            selected = (
                (row.pole_indices, row.bounds, row.phase_real,
                 np.int32(len(row.pole_indices)))
                if synthesis else _batch_rows(row, batch))
            if selected is None:
                continue
            fence('tau.window_arguments', sync_ranks=timing.stage_sync())
            with timing.section('tau.window_arguments'):
                win = row.window
                weight = getattr(row, "band_weight", None)
                if synthesis:
                    # The window's row of the Σ window table, on device behind
                    # the device window counter: no host transfer per window.
                    if window_index >= len(window_table.nodes):
                        raise ValueError("GATE sigma_window_table: a window outside the planned "
                                         "table was visited; want one pass over the plan")
                    t_pad, coeff, n_active, operands, counter = accumulator.window_pick(
                        window_table, counter)
                    n_nodes = window_table.nodes[window_index]
                    window_index += 1
                    active_count = operands["active"]
                    e_ref_a, e_ref_b = operands["e_ref_a"], operands["e_ref_b"]
                else:
                    pole_indices, bounds, phase_real, active_count = selected
                    # One of a few window widths: placed once per distinct value.
                    active_count = device_put_process_local_cached(active_count, small)
                    e_ref_a, e_ref_b = jnp.asarray(win.E_ref_A), jnp.asarray(win.E_ref_B)
                interval = win.E_min is not None or win.E_max is not None
                # Place only the current window's parent support. The host
                # plan shares branch support and retains no dense mask per
                # interval; no all-window device bank is constructed either.
                E_A_call, support, parent_weight = _window_parent_inputs(row, k_unfold_plan, small)
                state_bounds = (operands["state_bounds"] if synthesis else
                                device_put_process_local_cached(np.asarray((
                                    -np.inf if win.E_min is None else win.E_min,
                                    np.inf if win.E_max is None else win.E_max)), small))
                selector = _window_selector(weight is not None, interval)(
                    support, E_A_call, parent_weight, state_bounds)
                target = accumulator if accumulators is None else accumulators[row.space]
                if not synthesis:
                    pole_indices, bounds, phase_real = (
                        device_put_process_local(x, small)
                        for x in (pole_indices, bounds, phase_real))
                    B_branch = _residue_for_space(row.space, B, B_odd, mesh_xy=mesh_xy)
                    if q_wedge is not None:
                        B_branch = dataclasses.replace(q_pair, values=B_branch)

                def arguments(kernel, prepared, space=row.space):
                    xn, yr, xr, yn = prepared
                    if synthesis:
                        return kernel.window_arguments(
                            xn, xr, E_A_call, selector, e_ref_a, e_ref_b, space,
                            operands.get("intervals"))
                    return (xn, yr, xr, yn, E_A_call, selector, B_branch, Omega,
                            pole_indices, bounds, phase_real, e_ref_a, e_ref_b, g_load)

                if scalar_subtile and tau_kernel is None:
                    from gw.ppm_tau_kernel import sigma_pass_price
                    from gw.subtile_stream import prepare_green_operands

                    def build(sum_layout, prepared):
                        kernel = scalar_tau(sum_layout, prepared)
                        if synthesis:
                            # Dedupe branches that share one window_kernel so we never
                            # lower, compile, or collective-probe the same program twice.
                            unique_spaces, seen_k = [], []
                            for space in [row.space] + sorted({r.space for r in plan} - {row.space}):
                                k = kernel.window_kernel(space)
                                if not any(k is s for s in seen_k):
                                    seen_k.append(k)
                                    unique_spaces.append((space, k))

                            def compile_all():
                                entries = [
                                    (k, arguments(kernel, prepared, space),
                                     t_pad, coeff, n_active, active_count)
                                    for space, k in unique_spaces
                                ]
                                return _drain_and_compile_windows(
                                    target, entries,
                                    antihermitian=(win.project_code == 1),
                                    overlap=kernel.overlap)
                            compiled = compile_all()
                            if kernel.overlap and not all(kernel.fits(c) for c in compiled):
                                kernel.overlap = False
                                compiled = compile_all()
                            kernel._overlap_verified = True
                            native = kernel._native
                        else:
                            compiled = [target.integrate_window(
                                kernel, arguments(kernel, prepared), win.nodes.t, win.nodes.alpha,
                                active_count=active_count, capacity=tau_capacity,
                                omega_sign=win.omega_sign, prefactor=win.prefactor,
                                e_ref_sum=win.E_ref_A + win.E_ref_B,
                                antihermitian=(win.project_code == 1),
                                omega_indices=row.omega_idx, omega_values=row.omega_abs,
                                compile_only=True)]
                            native = int((sigma_pass_price(kernel) or {}).get("scratch", 0))
                        return kernel, compiled, native

                    _, prepared, tau_kernel = prepare_green_operands(
                        subtile_faces, mesh_xy, build, label="Sigma",
                        receipt_stage=None if synthesis else "sigma.tau_sweep")
                    psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn = prepared
                    if synthesis:
                        tau_kernel._right = (psi_coh_yr, psi_proj_yn)
                    subtile_faces = None
                prepared = (psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn)
                row_kernel = tau_kernel.window_kernel(row.space) if synthesis else tau_kernel
                tau_arguments = arguments(tau_kernel, prepared)
            window_options = dict(
                active_count=active_count, capacity=tau_capacity,
                omega_sign=win.omega_sign, prefactor=win.prefactor,
                e_ref_sum=win.E_ref_A + win.E_ref_B,
                antihermitian=(win.project_code == 1),
                omega_indices=row.omega_idx, omega_values=row.omega_abs,
                overlap=getattr(tau_kernel, "overlap", False))
            # The total this window folds into: its branch's (keep_branches) or the one.
            target = accumulator if accumulators is None else accumulators[row.space]

            def compile_window(row_kernel=row_kernel, tau_arguments=tau_arguments):
                if synthesis:
                    return target.run_window(
                        row_kernel, tau_arguments, t_pad, coeff, n_active, active_count,
                        antihermitian=window_options["antihermitian"],
                        overlap=window_options["overlap"], compile_only=True)
                return target.integrate_window(
                    row_kernel, tau_arguments, win.nodes.t,
                    win.nodes.alpha, compile_only=True, **window_options)
            if not sweep_started:
                fence('tau.initial_compile_and_probe', sync_ranks=timing.stage_sync())
                with timing.section('tau.initial_compile_and_probe'):
                    # Every window program this plan runs (one per W orientation its
                    # branches read, :meth:`WSynthesis.branch_orientation`), compiled
                    # here and priced together: the largest is admitted.
                    programs = [(row_kernel, tau_arguments)]
                    if synthesis:
                        for space in sorted({r.space for r in plan} - {row.space}):
                            other = tau_kernel.window_kernel(space)
                            if any(other is k for k, _ in programs):
                                continue
                            programs.append((other, tau_kernel.window_arguments(
                                psi_coh_xn, psi_proj_xr, E_A_call, selector,
                                e_ref_a, e_ref_b, space, operands.get("intervals"))))
                    compiled_all = [compile_window(k, a) for k, a in programs]
                    if (window_options["overlap"]
                            and not getattr(tau_kernel, "_overlap_verified", False)
                            and not all(tau_kernel.fits(c) for c in compiled_all)):
                        # Two nodes in flight do not fit beside the live
                        # stages: one node per trip, the default schedule (the
                        # stage table's window price then names no pairing).
                        tau_kernel.overlap = window_options["overlap"] = False
                        compiled_all = [compile_window(k, a) for k, a in programs]
                    compiled = compiled_all[0]
                    if synthesis:
                        from runtime.aot_memory import aot_kernel_peak_bytes
                        largest = max(range(len(compiled_all)), key=lambda i: int(
                            aot_kernel_peak_bytes(compiled_all[i]).total))
                        tau_kernel.admit(compiled_all[largest], programs[largest][1])
                    log.debug(
                        "  MPA Sigma sweep begin: one executable per window "
                        "prewarmed")
                    sweep_started = True
                    del programs
            if synthesis:
                # One executable per window: the node loop runs on device.
                total = target.run_window(
                    row_kernel, tau_arguments, t_pad, coeff, n_active, active_count,
                    antihermitian=window_options["antihermitian"],
                    overlap=window_options["overlap"])
            else:
                fence('tau.window_setup', sync_ranks=timing.stage_sync())
                with timing.section('tau.window_setup'):
                    t_nodes = np.asarray(
                        jax.device_get(win.nodes.t), np.complex128)
                    alpha_nodes = np.asarray(
                        jax.device_get(win.nodes.alpha), np.complex128)
                # One executable per window: the node loop runs on device.
                total = target.integrate_window(
                    row_kernel, tau_arguments, t_nodes, alpha_nodes, **window_options)
                n_nodes = len(t_nodes)
            progress.step(wait=total, count=n_nodes)
            n_tau += n_nodes
            n_sweeps += 1
            # Compile-only argument lists/defaults must not pin an old ordered
            # residue branch into the next window's allocation.
            del compile_window, tau_arguments
            if not synthesis:
                del B_branch
        del B, B_odd, Omega
        gc.collect()
    progress.finish()

    fence('tau.finalize', sync_ranks=timing.stage_sync())
    with timing.section('tau.finalize'):
        def finish(total):
            """One accumulator's fold -> the result's Sigma object."""
            if request is None:
                return _grid_finalize(total, k_unfold_plan.sym, bracketed,
                                      output_sharding, mesh_xy)
            # The counts stay on the wedge; each is unfolded when it is read.
            matrices, diagonals = total
            sym = k_unfold_plan.sym
            full = _wedge_is_full_bz(sym)
            sigma = BandCountCube(
                matrices=list(matrices), slot_diagonals=list(diagonals),
                unfold=((lambda value: value) if full else partial(
                    _run_priced, _on_shell_unfold_fn(sym, output_sharding), mesh=mesh_xy,
                    label="Sigma on-shell output unfold")),
                unfold_rows=((lambda slots: slots) if full else
                             _band_count_rows_fn(sym, mesh_xy)),
                nk=int(sym.nk_tot), fresh=not full, mesh_xy=mesh_xy, request=request,
                matrix_index=(() if matrix_counts is None else
                              tuple(sorted({int(i) for i in matrix_counts}))))
            # One count: the on-shell Sigma itself.
            return sigma if bracketed else sigma.point(0)

        branches = None
        if accumulators is None:
            sigma = finish(accumulator.finalize())
        else:
            branches = {space: finish(acc.finalize()) for space, acc in accumulators.items()}
            sigma = sum_sigma_branches(branches)

        if bracketed:
            if band_counts is None:
                band_counts = tuple(
                    int(s.nb_sigma_sum) if hi is None else int(hi)
                    for _lo, hi in brackets)
            else:
                band_counts = tuple(int(count) for count in band_counts)
            if len(band_counts) != len(brackets):
                raise ValueError(
                    "MPA Sigma band_counts must align with band brackets")
        # Synthesis dispatches q sectors; elementwise MPA dispatches poles.
        # Every node runs inside its window's executable, so none is left
        # undispatched.
        log.info(
            f"  MPA Sigma: {n_tau} tau dispatches in {n_sweeps} sweeps "
            f"({n_poles} {'q sectors' if synthesis else 'poles'}, batches of {batch_size}); "
            f"0 undispatched logical tau; "
            f"panes and product windows used one shared tau kernel")
        ratio = None
        if max_b or max_d:
            ratio = max_d / max_b if max_b else np.inf
            state = "D=0 twin" if odd_residue_off else "enabled"
            log.info(
                f"  MPA odd Sigma: measured-broken-TR ordered residues; {state}; "
                f"max|D|/max|B|={ratio:.12e}")
        return SigmaOmegaResult(
            sigma_c_kij=sigma,
            band_axis=sigma_axis,
            band_counts=(() if band_counts is None else tuple(band_counts)),
            odd_even_residue_ratio=ratio,
            omega_ry=None if request is not None else omega,
            omega_ev=(None if request is not None else
                      np.asarray(omega * RYD_TO_EV, np.float64)),
            branches=branches)


#: The causal branches of the Sigma sweep (``gw.ppm_windows._iter_branches``'s
#: ``space``): ``cond`` sums the particle propagator (weight 1 - f, residue
#: R_+), ``val`` the hole propagator (weight f, residue R_-).
BRANCH_SPACES = ("cond", "val")


def sum_sigma_branches(branches: dict):
    """The Sigma of a branch-resolved sweep: the sum of its branches (same type).

    ``branches`` maps each of :data:`BRANCH_SPACES` to an ``OnShellSigma``, a
    ``BandCountCube`` or a ``(n_omega, nk, nb, nb)`` cube, all of one request
    or grid; the sum is taken on device in that layout.
    """
    out = None
    for space in BRANCH_SPACES:
        value = branches[space]
        out = value if out is None else out + value
    return out


def _grid_accumulator(omega, spatial_shape, output_sharding, brackets, sigma_axis, mesh_xy):
    """The omega-grid accumulator (``sigma_omega_grid_debug``) of one Sigma sweep.

    Unbracketed it folds the ``(n_omega, n_parent, nb, nb)`` cube; bracketed,
    only what the band counts keep: the matrix of the first and the last
    count and the diagonals between (:func:`_band_count_reduce`).
    """
    shape = (omega.size, *spatial_shape)
    reduce = None
    if brackets is not None:
        reduce = _band_count_reduce(mesh_xy, len(brackets))
        n_between = max(len(brackets) - 2, 0)
        shape = ((shape,) * (len(brackets) - n_between),
                 ((omega.size, spatial_shape[0], sigma_axis.carrier,
                   int(mesh_xy.shape["y"])),) * n_between)
    return DeviceOmegaAccumulator.grid(
        omega, shape=shape, sharding=output_sharding, omega_axis=0, reduce=reduce)


def _grid_finalize(sigma, sym, bracketed, output_sharding, mesh_xy):
    """The grid sweep's result: the full-BZ cube, or the counts kept on the wedge."""
    if not bracketed:
        return _unfold_sigma_cube(sigma, sym, k_axis=1, sharding=output_sharding)
    # The counts stay on the wedge; each is unfolded when it is read.
    matrices, diagonals = sigma
    full = _wedge_is_full_bz(sym)
    return BandCountCube(
        matrices=list(matrices), slot_diagonals=[], diagonals=list(diagonals),
        unfold=((lambda value: value) if full else
                partial(_run_priced, _unfold_sigma_cube_fn(sym, 1, output_sharding),
                        mesh=mesh_xy, label="Sigma grid output unfold")),
        unfold_rows=((lambda slots: slots) if full else
                     _band_count_rows_fn(sym, mesh_xy)),
        nk=int(sym.nk_tot), fresh=not full, mesh_xy=mesh_xy, request=None)


def _unfold_sigma_cube(sigma, sym, *, k_axis, sharding):
    """FILE wedge -> full BZ on the k axis of the Sigma(omega) cube, band axes kept sharded.

    Transpose is complex-linear, so transport follows the complete omega fold
    without conjugating quadrature coefficients or storing tau tiles.  The
    output sharding is PINNED: unpinned, XLA replicated the full-BZ cube on
    every rank (CrI3 16x16, 3 x 65 x 256 x 184^2 c128 = 27 GB/rank plus a
    57 GB temp at P64 -- the map-0 OOM).
    """
    return _run_priced(_unfold_sigma_cube_fn(sym, int(k_axis), sharding), sigma,
                       mesh=sharding.mesh, label="Sigma grid output unfold")


@lru_cache(maxsize=8)
def _squeeze_component_zero(mesh_xy):
    def _squeeze(a):
        return a[:, :, 0, :]
    return jax.jit(_squeeze, out_shardings=NamedSharding(mesh_xy, P(None, "x", "y")))


# The two finalize executables are built once per (symmetry table, layout),
# not once per call: a fresh ``jax.jit(lambda ...)`` is a new cache entry, so
# every SC map re-traced and re-compiled both (QUALITY_PATTERNS §5,
# compiled-object lifetime).  Same jaxpr, so the values are bit-identical.
@lru_cache(maxsize=8)
def _unfold_sigma_cube_fn(sym, k_axis, sharding):
    from symmetry_maps import unfold_file_wedge_band_operator

    def _unfold(value):
        return jnp.moveaxis(
            unfold_file_wedge_band_operator(
                sym, jnp.moveaxis(value, k_axis, 0),
                trs_rule="transpose"), 0, k_axis)

    return jax.jit(_unfold, out_shardings=sharding)


def _wedge_is_full_bz(sym) -> bool:
    """The FILE wedge is the full BZ in its own order (a WFN without symmetry)."""
    from symmetry_maps import star_tables_of
    irr, sidx, n_spatial = star_tables_of(sym)
    return (int(sym.nk_red) == irr.size
            and np.array_equal(irr, np.arange(irr.size))
            and not np.any(np.asarray(sidx) >= int(n_spatial)))


@lru_cache(maxsize=8)
def _band_count_reduce(mesh_xy, n_brackets):
    """``sigma(t)`` on the disjoint brackets -> what the band counts keep.

    ``(matrices, diagonals)``: the cumulative matrix at the first and at the
    last count, and the band diagonal of each count between them.  A diagonal
    stays on the band tiles that own it, ``(k, nb, p_y)`` at
    ``P(None, 'x', 'y')`` with one nonzero slot per band, so the fold is
    rank-local.
    """
    from gw.ppm_sigma import band_diagonal_slots
    diag_slots = band_diagonal_slots(mesh_xy, 3) if n_brackets > 2 else None

    def reduce(sigma):
        running = sigma[0]
        matrices, diagonals = [running], []
        for b in range(1, n_brackets):
            running = running + sigma[b]
            if b < n_brackets - 1:
                diagonals.append(diag_slots(running))
        if n_brackets > 1:
            matrices.append(running)
        return tuple(matrices), tuple(diagonals)

    return reduce


@lru_cache(maxsize=8)
def _band_count_rows_fn(sym, mesh_xy):
    """Diagonal slots on the FILE wedge -> full BZ (a row gather; the
    antiunitary transpose leaves a diagonal unchanged)."""
    from symmetry_maps import star_tables_of
    rows = np.asarray(star_tables_of(sym)[0], dtype=np.int32)

    def _gather_rows(slots):
        return slots[:, jnp.asarray(rows)]

    return jax.jit(_gather_rows,
                   out_shardings=NamedSharding(mesh_xy, P(None, None, "x", "y")))


@lru_cache(maxsize=8)
def _on_shell_local_reduce(n_brackets, keep=None):
    """Rank-local twin of :func:`_on_shell_reduce` for deferred window-end reduce-scatter."""
    def reduce_local(sigma_loc):
        if n_brackets is None:
            return (sigma_loc,), (jnp.diagonal(sigma_loc, axis1=-2, axis2=-1),)
        running = sigma_loc[0]
        if keep is not None:
            matrices, diagonals = [], []
            for b in range(n_brackets):
                if b:
                    running = running + sigma_loc[b]
                if b in keep:
                    matrices.append(running)
                diagonals.append(jnp.diagonal(running, axis1=-2, axis2=-1))
            return tuple(matrices), tuple(diagonals)
        matrices, diagonals = [running], [jnp.diagonal(running, axis1=-2, axis2=-1)]
        for b in range(1, n_brackets):
            running = running + sigma_loc[b]
            diagonals.append(jnp.diagonal(running, axis1=-2, axis2=-1))
        if n_brackets > 1:
            matrices.append(running)
        return tuple(matrices), tuple(diagonals)

    return reduce_local


@lru_cache(maxsize=8)
def _on_shell_reduce(mesh_xy, n_brackets, keep=None):
    """``sigma(t)`` -> the on-shell fold's ``(matrices, diagonals)``.

    The matrices are the cumulative first and last counts (one with no
    brackets, ``n_brackets`` None), the diagonals those of EVERY cumulative
    count (``(k, nb, p_y)``, :func:`gw.ppm_sigma.band_diagonal_slots`), whose
    slots the extrapolation combines.  ``keep`` (ascending count indices,
    ``band_extrapolation_checkpoints``): the matrices of those counts instead
    of the first and last.
    """
    from gw.ppm_sigma import band_diagonal_slots
    # A square mesh is resolve_mesh's invariant (band_diagonal_slots checks it).
    diag_slots = band_diagonal_slots(mesh_xy, 3)

    def reduce(sigma):
        if n_brackets is None:
            return (sigma,), (diag_slots(sigma),)
        running = sigma[0]
        if keep is not None:
            matrices, diagonals = [], []
            for b in range(n_brackets):
                if b:
                    running = running + sigma[b]
                if b in keep:
                    matrices.append(running)
                diagonals.append(diag_slots(running))
            return tuple(matrices), tuple(diagonals)
        matrices, diagonals = [running], [diag_slots(running)]
        for b in range(1, n_brackets):
            running = running + sigma[b]
            diagonals.append(diag_slots(running))
        if n_brackets > 1:
            matrices.append(running)
        return tuple(matrices), tuple(diagonals)

    return reduce


@lru_cache(maxsize=8)
def _on_shell_unfold_fn(sym, sharding):
    """FILE wedge -> full BZ for the on-shell pair ``(2, k, nb, nb)``.

    The band operator's transport (:func:`_unfold_sigma_cube_fn`) transposes
    on an antiunitary row: ``Sigma(k') = Sigma(k)^T``.  The pair's slot 0
    carries the frequency of the ROW state and slot 1 that of the COLUMN
    state, and a transpose exchanges them, so there
    ``pair[0](k') = pair[1](k)^T``: an antiunitary row reads the slot-swapped
    pair.  The base transport acts on each slot alone, so the swapped pair's
    transport is the transported pair swapped: one unfold.  A diagonal is
    unchanged (``_band_count_rows_fn``).
    """
    from symmetry_maps import star_tables_of
    base = _unfold_sigma_cube_fn(sym, 1, sharding)
    _, sidx, n_spatial = star_tables_of(sym)
    anti = np.asarray(sidx) >= int(n_spatial)
    if not np.any(anti):
        return base
    anti = jnp.asarray(anti)

    def unfold(pair):
        out = base(pair)
        return jnp.where(anti[None, :, None, None], out[::-1], out)
    return jax.jit(unfold, out_shardings=sharding)


def _attach_ordered_odd_sigma(total, even):
    """Attach the exact ordered-residue MPA contribution to ``total``.

    Both inputs must be executions of the same fitted poles, planner and tau
    grid; only the second execution has ``D=0``.  Keeping the subtraction at
    this seam makes ``sigC_odd`` a diagnostic of the production contraction,
    not a separately approximated formula.
    """
    if not np.array_equal(total.omega_ry, even.omega_ry):
        raise ValueError(
            "GATE mpa_odd_sigma_reference: total and D=0 MPA Sigma used "
            "different omega grids")
    if tuple(total.sigma_c_kij.shape) != tuple(even.sigma_c_kij.shape):
        raise ValueError(
            "GATE mpa_odd_sigma_reference: total and D=0 MPA Sigma shapes "
            f"differ: {total.sigma_c_kij.shape} versus "
            f"{even.sigma_c_kij.shape}")
    return replace(
        total,
        sigma_c_odd_kij=total.sigma_c_kij - even.sigma_c_kij)


@lru_cache(maxsize=8)
def _logical_mu_fn(sharding, n_mu, consume=False):
    """Zero both trailing (mu, nu) axes past the logical extent, in place of layout."""
    def keep(x):
        live = jnp.arange(x.shape[-1]) < n_mu
        return jnp.where(live[:, None] & live[None, :], x, jnp.zeros((), x.dtype))
    return jax.jit(keep, out_shardings=sharding,
                   donate_argnums=(0,) if consume else ())


class MemoryPoleSource:
    """Fitted poles handed to the Sigma executor in memory: PoleReader's batch interface, no store.

    Fields are ``(n_p, n_q, n_mu_pad, n_mu_pad)`` in Ry on ``P(None, None,
    'x', 'y')``, with the full-BZ q axis.  Entries past ``n_mu_logical`` are
    zeroed once here; that is what the store round trip gave, since the
    store keeps only the logical extent and its reads zero-fill the padding.
    Batches are device slices of the resident fields.  Nothing is gathered,
    copied to host, or written. ``consume=True`` transfers the input buffers
    to the pad-safe fields; callers must not read them afterward.

    ``axis``: a ``runtime.padding.PaddedAxis`` naming the operator extent
    when it is not the centroid axis -- the plane-wave response sphere
    (``gw.plane_wave_screening.SphereScreening.axis``).
    ``q_wedge``: the carrier the executor wraps each residue batch in
    (``dataclasses.replace(q_wedge, values=None, load=None,
    trs_rule="pair_transpose").with_load(mesh)``, then ``values=B``): the ISDF
    ``QirrOperator``, or the plane-wave ``SphereResidues`` whose load is the
    pair convolution's tables (its τ body reads W on the q-IBZ through them).
    """

    def __init__(self, Omega_p, B_p, B_odd_p=None, *, n_mu_logical=None, mesh_xy,
                 provenance, q_wedge=None, axis=None, consume=False):
        from runtime.padding import padded_mu_extent
        shape = tuple(int(n) for n in Omega_p.shape)
        n_mu = int(axis.logical if n_mu_logical is None else n_mu_logical)
        if len(shape) != 4 or tuple(B_p.shape) != shape or (
                B_odd_p is not None and tuple(B_odd_p.shape) != shape):
            raise ValueError(
                "MemoryPoleSource: Omega/B/B_odd must share one "
                f"(n_p, n_q, mu, nu) shape; got {shape}, {tuple(B_p.shape)}, "
                f"{None if B_odd_p is None else tuple(B_odd_p.shape)}")
        n_pad = int(padded_mu_extent(n_mu, mesh_xy) if axis is None else axis.carrier)
        if shape[2:] != (n_pad, n_pad):
            raise ValueError(
                f"MemoryPoleSource: mu extent {shape[2:]} is not the store's "
                f"read extent ({n_pad}, {n_pad}) for n_mu = {n_mu}")
        keep = _logical_mu_fn(
            NamedSharding(mesh_xy, P(None, None, "x", "y")), n_mu, consume)
        def field(a):
            if a is None:
                return None
            out = _run_priced(keep, a, mesh=mesh_xy, label="Sigma logical pole mask")
            if consume:
                out.block_until_ready()
                if not a.is_deleted():
                    a.delete()
            return out
        self.Omega = field(Omega_p)
        self.B = field(B_p)
        self.B_odd = field(B_odd_p)
        from file_io.mpa_store import refuse_bad_pole_fields
        refuse_bad_pole_fields(
            self.Omega, self.B, self.B_odd, where="MemoryPoleSource")
        self.n_poles = shape[0]
        # The q wedge the fields live on (the GN fit's), or None: full zone.
        self.q_wedge = q_wedge
        self.ledger = {
            "n_p": shape[0], "n_q": shape[1], "n_mu": n_mu,
            "ordered_residues": B_odd_p is not None,
            "q_storage": "full" if q_wedge is None and axis is None else "ibz",
            "energy_unit": "Ry",
            "provenance": dict(provenance),
        }

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read(self, pole_slice=None, *, unfold=False, return_sharded=False,
             to_unit=None, include_odd=False):
        from file_io.mpa_store import _pole_range
        if not return_sharded or to_unit not in (None, "Ry"):
            raise ValueError(
                "MemoryPoleSource serves sharded Ry batches only; got "
                f"return_sharded={return_sharded}, to_unit={to_unit!r}")
        if unfold and self.q_wedge is not None:
            raise ValueError(
                "MemoryPoleSource: the fields are on the q wedge; the Sigma "
                "executor reads them there (unfold=False) and unfolds on load")
        lo, hi = _pole_range(self.ledger, pole_slice, "MemoryPoleSource.read")
        take = ((lambda x: x) if (lo, hi) == (0, self.n_poles)
                else (lambda x: x[lo:hi]))
        B_odd = (take(self.B_odd)
                 if include_odd and self.B_odd is not None else None)
        return take(self.Omega), take(self.B), B_odd


def integrate_sigma_store(
    wfns,
    fit_src,
    n_poles,
    plan,
    request,
    meta,
    mesh_xy,
    *,
    pole_batch_size=4,
    brackets=None,
    band_counts=None,
    odd_residue_off=False,
    tau_capacity=None,
    tau_kernel_factory=None,
    omega_grid_ry=None,
    keep_branches=False,
    matrix_counts=None,
    print_fn=print,
    consume_source=False,
):
    """Read, unfold, consume, and release one pole range at a time.

    ``fit_src`` is a store path, or a live
    :class:`~file_io.restart_bundle.PoleReader` whose collective handle the
    caller owns — which is what
    :func:`compute_sigma_c_mpa_omega_grid` passes, so the census walk and
    this executor walk share ONE open handle for the whole iteration
    instead of opening the store once per pole batch (audit A1).  Given a
    path, this function owns a reader for the length of its own walk.

    ``brackets`` optionally partitions the intermediate-state band sum into
    disjoint slices.  The spatial kernel then returns a leading bracket axis;
    this executor folds the cumulative first and last pairs and every count's
    diagonal slots (``_on_shell_reduce``) on the FILE wedge and returns a
    ``BandCountCube``, which unfolds one count at a time.  ``None`` returns
    the ``OnShellSigma`` itself.

    ``tau_kernel_factory`` replaces the resident pole route's τ body (the
    plane-wave path's ``get_shared_sigma_tau_kernel(_sigma_kij=...)``); see
    :func:`_integrate_sigma_batches`, which also owns ``keep_branches``.
    """
    if consume_source and (not isinstance(fit_src, MemoryPoleSource)
                           or int(n_poles) != 1 or fit_src.n_poles != 1):
        raise ValueError("GATE sigma_source_final_read: consumed source must be a "
                         "fresh single-pole MemoryPoleSource; keep consume_source=False "
                         "for stores or multiple reads")
    batch_size = _bounded_pole_batch_size(pole_batch_size)

    q_wedge = getattr(fit_src, "q_wedge", None)

    def batches(reader):
        for lo in range(0, int(n_poles), batch_size):
            hi = min(lo + batch_size, int(n_poles))
            Omega, B, B_odd = reader.read(
                slice(lo, hi), unfold=q_wedge is None, return_sharded=True,
                to_unit="Ry", include_odd=True)
            yield lo, Omega, B, B_odd
            del Omega, B, B_odd
            gc.collect()

    def run(reader):
        return _integrate_sigma_batches(
            wfns, batches(reader), int(n_poles), plan, request, meta,
            mesh_xy, pole_batch_size=batch_size, brackets=brackets,
            band_counts=band_counts, odd_residue_off=odd_residue_off,
            q_wedge=q_wedge, tau_capacity=tau_capacity,
            tau_kernel_factory=tau_kernel_factory, omega_grid_ry=omega_grid_ry,
            keep_branches=keep_branches, matrix_counts=matrix_counts,
            print_fn=print_fn, consume_poles=consume_source)

    if isinstance(fit_src, (PoleReader, MemoryPoleSource)):
        return run(fit_src)
    with open_pole_reader(fit_src, mesh_xy=mesh_xy) as reader:
        return run(reader)


@jax.jit
def _insulator_branch_arrays(enk_sum, occ_sum, efermi_ry):
    energy = enk_sum - efermi_ry
    occupied = occ_sum > 0.5
    return energy, -energy, ~occupied, occupied


@jax.jit
def _metal_branch_arrays(enk_sum, f_sum, mu_ry):
    energy = enk_sum - mu_ry
    return energy, -energy, (f_sum != 1.0), (f_sum != 0.0), 1.0 - f_sum, f_sum


def _branches(wfns, omega, efermi_ry, occupation_state=None):
    """The four causal branches, with occupation and energy kept separate.

    Band axis is ``slices.sigma_sum`` -- the Sigma band count, not the
    chi one -- for the same reason as the psi slices above: these index
    the SAME band axis the causal branches sum over.  That choice is
    orthogonal to the occupation one below: the slice says WHICH bands
    are summed, the weights say with what amplitude.

    ``occupation_state=None`` is the incumbent insulating semantics,
    bit-exact: bool occ>0.5 masks, distances signed against ``efermi_ry``.
    With a state (duck-typed: ``.f_kn``, ``.mu_ry``), the branches carry the
    fractional supports and weights: the val branch sums every band whose
    weight f is in its float64 support at weight f, the cond branch every
    band whose weight 1−f is at weight 1−f.  Nothing is clipped; the
    Fermi-Dirac weights metals use lie in [0, 1], and an MP overshoot
    (f<0 or f>1) would ride through unchanged
    (docs/theory/metallic-mpa-screening.md §5.1).

    ``branches_for_omega_grid`` applies the one support predicate
    (``gw.efermi.band_in_occupation_window``).  Applying it here rather
    than only in the planner keeps ONE support: ``sigma_windows._a_space``
    re-applies the same predicate to the same weights, so the two agree by
    construction instead of by review.
    """
    if occupation_state is None:
        # Do not clip these distances at zero.  In a small-gap or inverted
        # system an unoccupied state may sit below E_F (or an occupied state
        # above it); occupation still chooses the band sum.  A cell whose
        # rectangle then crosses zero is rerouted through the crossing core
        # by the planner's excursion-deepened edge (sigma_windows._geometry).
        E_cond, H_val, cond_mask, val_mask = _insulator_branch_arrays(
            wfns.enk[:, wfns.slices.sigma_sum],
            wfns.occ[:, wfns.slices.sigma_sum],
            float(efermi_ry))
        return branches_for_omega_grid(
            omega, E_cond=E_cond, H_val=H_val,
            cond_mask=cond_mask, val_mask=val_mask)
    mu = float(occupation_state.mu_ry)
    if abs(float(efermi_ry) - mu) > 1.0e-12:
        raise ValueError(
            "MPA Sigma got efermi_ry inconsistent with its occupation "
            f"state: efermi_ry={float(efermi_ry):.12g} Ry vs "
            f"occupation_state.mu_ry={mu:.12g} Ry.  One chemical potential "
            "per iteration — pass the state's own mu.")
    f = jnp.reshape(jnp.asarray(occupation_state.f_kn),
                    wfns.enk.shape)[:, wfns.slices.sigma_sum]
    E_cond, H_val, cond_mask, val_mask, cond_weight, val_weight = _metal_branch_arrays(
        wfns.enk[:, wfns.slices.sigma_sum], f, mu)
    return branches_for_omega_grid(
        omega, E_cond=E_cond, H_val=H_val,
        cond_mask=cond_mask, val_mask=val_mask,
        cond_weight=cond_weight, val_weight=val_weight)


def _note_sc_fixed_quadrature(geometry, reasons) -> None:
    """An SC map's held Sigma rules: the ``sc.quadrature`` record (JSON
    receipt) and, when some window was rebuilt, the map's ``changes`` row
    (``gw.sc_report``).  Values only; nothing here is computed."""
    from common.log import record
    from gw import sc_report
    windows = [dict(name=w["name"], n_tau=w["node_count"], rule=w["rule_source"])
               for branch in geometry["branches"] for w in branch["windows"]
               if w.get("sc_fixed_rule")]
    rebuilt = geometry["sc_fixed_rebuilds_this_iteration"]
    log.debug("SC fixed quadrature receipt", extra=record(
        "sc.quadrature", iteration=geometry["sc_fixed_iteration"],
        rules=geometry["sc_rule_mode"], plan=geometry["sc_plan_event"],
        escaped=geometry["sc_fixed_escaped_windows"],
        n_windows=geometry["n_windows"], rebuilds_this_iteration=rebuilt,
        rebuilds_total=geometry["sc_fixed_total_rebuild_count"],
        pair_cost=geometry["window_tau_pairs"],
        recompute=dict(sorted(reasons.items())), windows=windows))
    if rebuilt and geometry["sc_rule_mode"] == "frozen":
        run = sc_report.last_run()
        if run is not None:
            run.change(None, "rules", f"Sigma rules: {rebuilt} of "
                                      f"{geometry['n_windows']} windows rebuilt")


def compute_sigma_c_mpa_omega_grid(
    wfns,
    fit_src,
    meta,
    mesh_xy,
    *,
    request=None,
    omega_grid_ry=None,
    efermi_ry,
    regularization_width_ry,
    edge_factor=1.5,
    quadrature_eps,
    omega_grid_step_ry,
    pole_batch_size=4,
    fit_identity=None,
    fit_digest=None,
    expected_screening_diagrams=None,
    occupation_state=None,
    sigma_branches=None,
    band_brackets=None,
    band_counts=None,
    band_matrix_counts=None,
    fixed_quadrature_session=None,
    material_class=None,
    sigma_w_model="mpa",
    analytic_line=False,
    sector_context=None,
    odd_reference=True,
    tau_kernel_factory=None,
    omega_eta_ry=None,
    omega_group=None,
    group_fixed=None,
    linalg=None,
    keep_branches=False,
    print_fn=print,
    consume_source=False,
):
    """Read a fitted MPA store, derive its windows, and compute Sigma_c.

    ``omega_eta_ry``/``omega_group``/``group_fixed``: the SC coarse windows'
    per-frequency broadening and window labels (``sigma_box_plan.plan_sigma_windows``).
    ``linalg``: the deck's resolved dense layout, which places a tangential
    model's W(τ) synthesis (:func:`_tangential_memory_schedule`).
    ``consume_source=True`` permits the fresh one-pole in-memory source's
    FINAL read to transfer its canonical fields into the packed executor,
    after the census/plan. It requires ``odd_reference=False``; borrowed,
    stored and multi-read sources keep False.
    ``request`` (``gw.ppm_sigma.OnShellRequest``): where Sigma_c is evaluated;
    the windows are planned on its ``frequencies_ry`` (on which
    ``omega_eta_ry``/``omega_group`` are labelled).  ``omega_grid_ry`` in its
    place (``sigma_omega_grid_debug``) evaluates Sigma_c on that grid.

    ``occupation_state`` (duck-typed ``gw.efermi.OccupationState``): None is
    the incumbent insulating semantics, bit-exact.  With a state, the causal
    branches carry exact fractional supports and (f, 1−f) weights, and
    ``efermi_ry`` must equal ``occupation_state.mu_ry``.

    The branch build and both planner entry points read the one support
    predicate (``gw.efermi.band_in_occupation_window``), which keeps the
    branch supports, the pole census and the window build on one support.

    Pole tensors are read collectively in their native sharding.  The box
    planner retains only exact live extrema from each configured pole batch;
    the pane control consumes the same bounded census.  The spatial executor
    then rereads and releases the pole ranges through one shared tau kernel.
    ``sigma_branches`` is an optional already-resolved set of causal branches;
    it lets another pole model retain its established occupation/Fermi policy
    while sharing this planner and executor exactly.  ``band_brackets`` and
    ``band_counts`` similarly carry the optional disjoint band-convergence
    partition.  They change neither pole interpretation nor window planning.
    ``analytic_line`` is the PPM request for its real-pole crossing windows;
    the planner validates the pole and denominator geometry before using it.
    ``tau_kernel_factory`` (the pole route only): the τ body another spatial
    basis supplies, ``factory(w_synthesis, sigma_axis) -> tau_kernel`` with
    the resident route's signature -- the plane-wave path
    (``gw.plane_wave_pipeline``) passes ``get_shared_sigma_tau_kernel`` over
    its own ``_sigma_kij``.  The planner, the windows and the accumulator
    are unchanged.  ``keep_branches`` (:func:`_integrate_sigma_batches`): the
    result also carries the Sigma of each causal branch from the same sweep
    (``SigmaOmegaResult.branches``); the D = 0 observability twin, when it
    runs, is not branch-resolved.
    """
    if sigma_w_model not in ("mpa", "tangential"):
        raise ValueError(f"sigma_w_model must be mpa or tangential; got {sigma_w_model!r}")
    if consume_source and (not isinstance(fit_src, MemoryPoleSource)
                           or fit_src.n_poles != 1 or odd_reference):
        raise ValueError("GATE sigma_source_final_read: want a fresh single-pole "
                         "MemoryPoleSource and odd_reference=False; keep "
                         "consume_source=False for borrowed or repeated reads")
    if (request is None) == (omega_grid_ry is None):
        raise ValueError("compute_sigma_c_mpa_omega_grid: pass request (on shell) or "
                         "omega_grid_ry (the grid), not both")
    # The grid sweep folds onto omega_grid_ry; on shell the windows are
    # planned on the request's frequencies.
    grid_ry = omega_grid_ry if request is None else None
    if request is not None:
        omega_grid_ry = request.frequencies_ry
    tangential = sigma_w_model == "tangential"
    if tangential and tau_kernel_factory is not None:
        raise ValueError(
            "compute_sigma_c_mpa_omega_grid: tau_kernel_factory serves the pole "
            "route; a tangential model passes its sector kernel through sector_context")
    fixed_pole_support_ry = None
    support_window_ry = support_top_ev = None
    if tangential:
        from file_io.tangential_store import open_tangential_model, validate_tangential_model
        with timing.section("sigma.model_validate"):
            ledger = validate_tangential_model(
                fit_src, expected_identity=fit_identity, mesh_xy=mesh_xy,
                capacity=meta.tangential_capacity)
        if fit_digest is not None and ledger["digest"] != fit_digest:
            raise ValueError("GATE tangential_identity: screening handle digest differs from model")
        recipe = meta.tangential_recipe
        if not np.isclose(regularization_width_ry * RYD_TO_EV,
                          recipe["eta_ev"], rtol=0, atol=1e-12):
            raise ValueError("GATE tangential_eta: Sigma and current recipe eta differ")
        # W's line support as the model header records it (absolute eV reads).
        header_recipe = ledger.get("recipe") or {}
        if header_recipe.get("support_reads_ev") is not None:
            lo, hi = header_recipe["support_reads_ev"]
            support_window_ry = (lo / RYD_TO_EV - float(efermi_ry), hi / RYD_TO_EV - float(efermi_ry))
            support_top_ev = header_recipe.get("support_top_ev")
        if fixed_quadrature_session is not None:
            fixed_pole_support_ry = (
                recipe.get("sector_pole_treatment") or {}).get("ceiling_ry")
        n_poles = int(ledger["n_q_irr"])
        ordered_residues = False
        with timing.section("sigma.capacity"):
            schedule = (_tangential_memory_schedule(meta, ledger, mesh_xy=mesh_xy, layout=wfns.layout,
                                                     linalg=linalg)
                        if sector_context is None else sector_context["schedule"](ledger))
        log.debug(f"  tangential Sigma capacity: {schedule}")
    elif isinstance(fit_src, MemoryPoleSource):
        # In-memory GN/HL poles: no store, so no file identity to check.
        ledger = fit_src.ledger
        got = ledger["provenance"].get("screening_diagrams")
        want = (None if expected_screening_diagrams is None else str(getattr(
            expected_screening_diagrams, "value", expected_screening_diagrams)))
        if fit_identity is not None or (want is not None and got != want):
            raise ValueError(
                "GATE memory_pole_source_identity: in-memory poles carry "
                f"screening_diagrams={got!r} (want {want!r}) and no file "
                f"identity (fit_identity={fit_identity!r} requested)")
        n_poles = int(ledger["n_p"])
        ordered_residues = bool(ledger["ordered_residues"])
    else:
        ledger = validate_fit_store(
            fit_src, expected_identity=fit_identity,
            expected_screening_diagrams=expected_screening_diagrams)
        n_poles = int(ledger["n_p"])
        ordered_residues = bool(ledger["ordered_residues"])
    pole_batch_size = _bounded_pole_batch_size(pole_batch_size)
    with timing.section("sigma.branches"):
        branches = (_branches(
            wfns, omega_grid_ry, efermi_ry,
            occupation_state=occupation_state)
            if sigma_branches is None else tuple(sigma_branches))
    # ONE collective handle for the census walk, the planner, and the
    # executor walk — the whole Σ stage of this iteration.  The reader
    # does its h5py reads (ledger, unfold tables) before that handle
    # exists and none after, so no serial-h5py open on this store
    # overlaps or interleaves with the FFI one anywhere inside a Σ stage
    # (audit A1; hdf5_owner enforces it).  The context manager is the
    # release path: a refusal from the planner or the executor must still
    # close the handle on every rank.
    with (open_tangential_model(fit_src, mesh_xy=mesh_xy) if tangential else
          fit_src if isinstance(fit_src, MemoryPoleSource) else
          open_pole_reader(fit_src, mesh_xy=mesh_xy)) as reader:
        # One bounded extrema census serves both routes.  In particular, the
        # production route does not read residues into a host histogram and
        # never constructs a sampled state-pole lattice.
        summaries = []
        certificate = None
        # A route without a pole census reuses rules across the run's plans.
        rule_scope = RUN_SCOPE
        if tangential:
            from file_io.tangential_store import read_tangential_census
            with timing.section("sigma.census"):
                poles_device, counts_device = read_tangential_census(
                    reader, header=ledger, capacity=meta.tangential_capacity)
                poles2, counts = map(np.asarray, jax.device_get((poles_device, counts_device)))
                del poles_device, counts_device
                # A sector call scopes its rules by the map's union census
                # (compute_sector_sigma), so sectors reuse each other's fits.
                scope = (sector_context or {}).get("rule_census")
                rule_scope = sigma_rule_scope(
                    ledger["identity"],
                    *((poles2, counts) if scope is None else scope),
                    eta=regularization_width_ry, eps=quadrature_eps)
                frequencies = tangential_frequencies(poles2, counts)
                summaries = summarize_tangential_poles(
                    poles2, counts, branches,
                    regularization_width_ry=regularization_width_ry,
                    edge_factor=edge_factor)
                if scope is not None:
                    # The certificate boxes come from the same union, so the
                    # map's sector calls request one box set: the first fits
                    # it and the others hit (Fe 4^3: 3.3 s per later sector).
                    union_rows, union_counts = scope
                    union2 = np.ones((len(union_rows), max(1, max(map(len, union_rows)))))
                    for q, row in enumerate(union_rows):
                        union2[q, :len(row)] = np.sort(row)
                    certificate = summarize_tangential_poles(
                        union2, np.asarray(union_counts, np.int64), branches,
                        regularization_width_ry=regularization_width_ry,
                        edge_factor=edge_factor)
        for lo in (() if tangential else range(0, n_poles, int(pole_batch_size))):
            hi = min(lo + int(pole_batch_size), n_poles)
            Omega, B, B_odd = reader.read(
                slice(lo, hi), unfold=getattr(reader, "q_wedge", None) is None,
                return_sharded=True, to_unit="Ry", include_odd=True)
            _refuse_nonfinite_pole_slab(lo, Omega, B, B_odd)
            summaries.extend(summarize_sigma_poles(
                Omega, _geometry_residue(B, B_odd), branches,
                regularization_width_ry=regularization_width_ry,
                edge_factor=edge_factor, pole_offset=lo))
            del Omega, B, B_odd
            gc.collect()
        # Overlap Green operand placement compilation with CPU minimax rule planning.
        _pre_subtile_faces = None
        if (tau_kernel_factory is None and sector_context is None
                and getattr(wfns, "green_parent", None) is not None):
            from gw.subtile_stream import _compiled_green_placement
            _sigma_axis_pre = sigma_band_axis(
                int(wfns.slices.nb_sigma), mesh_xy, ansatz="dynamic")
            (_p_xn, _p_yr, _p_xr, _p_yn, _, _) = parent_sigma_operands(wfns)
            _p_xr = pad_to_axis(_p_xr, _sigma_axis_pre, axis=1)
            _p_yn = pad_to_axis(_p_yn, _sigma_axis_pre, axis=3)
            _pre_subtile_faces = (_p_xn, _p_yr, _p_xr, _p_yn)
            _compiled_green_placement(mesh_xy, "axis", _pre_subtile_faces, ahead=True)
        # Rule fitting is its own timing row: on the Si b80/c504 deck the
        # cold fits took ~180 s of a 194 s "Sigma" stage while the tau
        # sweep took 6 s (2026-09-03, runs/DEV/122), and the table
        # could not tell them apart.
        with timing.section("sigma.rule_plan"):
            plan, geometry = plan_sigma_windows(
                summaries, branches, omega_grid_ry,
                regularization_width_ry,
                eps=quadrature_eps,
                scope=rule_scope,
                print_fn=print_fn, edge_factor=edge_factor,
                fixed_rule_session=fixed_quadrature_session,
                analytic_line=bool(analytic_line),
                material_class=material_class,
                fixed_pole_support_ry=fixed_pole_support_ry,
                certificate_pole_summaries=certificate,
                occupation_reach_ry=occupation_floor_reach_ry(occupation_state),
                omega_eta_ry=omega_eta_ry, omega_group=omega_group,
                group_fixed=group_fixed,
                support_window_ry=support_window_ry, support_top_ev=support_top_ev)
        quadrature_log.record_sigma_plan(geometry)
        from gw.production_report import log_sigma_rules
        log_sigma_rules(geometry, omega_grid_ry=omega_grid_ry)
        log.debug(
            f"  MPA windows [box]: "
            f"eta={geometry['eta_ry'] * RYD_TO_EV:.4f} eV, "
            f"eps={geometry['eps']:.3g}, "
            f"certificate={geometry['rule_eps']:.3g}, "
            f"{geometry['n_windows']} logical windows, "
            f"{geometry['window_tau_pairs']} (window,tau) pairs, "
            f"{geometry['distinct_tau_count']} branch-distinct tau, "
            f"rule_scope={(geometry['rule_scope'] or 'none')[:24]}, "
            f"rules_built={geometry['rules_built']}")
        if geometry["sc_fixed_quadrature"]:
            reasons = geometry.get("sc_fixed_recompute_reasons") or {}
            log.debug(
                "  SC fixed quadrature: "
                f"iteration={geometry['sc_fixed_iteration']}, "
                f"rules={geometry['sc_rule_mode']}, "
                f"initialized={geometry['sc_fixed_initialized']}, "
                f"frozen={geometry['sc_rule_mode'] == 'frozen' and not reasons and geometry['sc_fixed_rebuilds_this_iteration'] == 0}, "
                f"escaped={geometry['sc_fixed_escaped_windows']}/"
                f"{geometry['n_windows']}, "
                f"rebuilds_this_iteration="
                f"{geometry['sc_fixed_rebuilds_this_iteration']}, "
                f"rebuilds_total="
                f"{geometry['sc_fixed_total_rebuild_count']}, "
                f"material_class={geometry.get('sc_fixed_material_class')}, "
                f"pair_cost={geometry['window_tau_pairs']}, "
                f"initial_pair_cost="
                f"{geometry['sc_fixed_initial_window_tau_pairs']}, "
                f"plan={geometry['sc_plan_event']}, "
                f"escape_maps_total={geometry['sc_fixed_escape_maps_total']}, "
                f"state_pad=outer max({geometry['sc_state_edge_padding_ev']:.2f} eV, "
                f"{100.0 * geometry['sc_state_edge_padding_fraction']:.0f}%|E-mu|), "
                f"crossing inner {geometry['sc_inner_state_padding_eta']:g} eta"
                + ("" if geometry['sc_occupation_reach_ry'] is None else
                   f" clipped at -{geometry['sc_occupation_reach_ry'] * RYD_TO_EV:.4f} eV")
                + ", "
                f"pole_pad="
                f"{100.0 * geometry['sc_pole_extent_padding_fraction']:.1f}% "
                f"(far x{geometry['sc_far_pole_factor']:g}), "
                f"tau_capacity={geometry['sc_tau_capacity']}")
            for name, reason in sorted(reasons.items()):
                log.debug(
                    f"    SC fixed quadrature recompute: {name!r} "
                    f"({reason})")
            _note_sc_fixed_quadrature(geometry, reasons)
        for branch in geometry["branches"]:
            for window in branch["windows"]:
                prefix = (
                    "    SC fixed window: "
                    if window["sc_fixed_rule"] else "    ")
                box = tuple(window["box_ry"])
                padded = (
                    "" if not window["sc_fixed_rule"] else
                    f"padded_box="
                    f"{tuple(value * RYD_TO_EV for value in window['sc_fixed_padded_box_ry'])} "
                    "eV, ")
                if window["sc_fixed_rule"]:
                    box = tuple(value * RYD_TO_EV for value in box)
                log.debug(
                    f"{prefix}{window['name']}: "
                    f"n_tau={window['node_count']}, "
                    f"nodes={window['node_digest']}, "
                    f"rule={window['rule_source']}, "
                    f"box={box} "
                    f"{'eV' if window['sc_fixed_rule'] else 'Ry'}, "
                    f"{padded}"
                    f"sup={window['sup_error']:.6g}/"
                    f"{window['eps']:.6g} ({window['criterion']}), "
                    f"kappa_max={window['kappa_max']:.6g}, "
                    f"noise={window['runtime_noise_bound']:.6g}/"
                    f"{window['runtime_noise_budget']:.6g}")
        with timing.section("sigma.tau_sweep"):
            if tangential:
                if (sector_context is None and tau_kernel_factory is None
                        and _pre_subtile_faces is not None and plan):
                    def _on_planned_window0(abs_syn):
                        from gw.subtile_stream import (
                            _compiled_green_placement, _with_borrowed_green_faces)
                        from gw.ppm_tau_kernel import sigma_kconv_tables, sigma_pass_price
                        from gw.ppm_accumulators import _device_window_runner, window_pairing
                        from lxkit import device_vendor, memory
                        from runtime.aot_memory import agreed_chunk, compiled_new_bytes
                        from runtime.tiles import TILE_BYTES

                        placement = _compiled_green_placement(mesh_xy, "axis", _pre_subtile_faces)
                        place_new = -agreed_chunk(-compiled_new_bytes(placement))
                        sum_layout = ("axis" if place_new <= memory.room(bucketed=False)
                                      else "face")
                        if sum_layout != "axis":
                            placement = _compiled_green_placement(
                                mesh_xy, sum_layout, _pre_subtile_faces)
                        out_formats = getattr(placement, "output_formats", None)
                        placed_abs = (
                            jax.tree.map(
                                lambda a, f: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=f),
                                placement.out_info, out_formats)
                            if out_formats is not None else
                            jax.tree.map(
                                lambda a: jax.ShapeDtypeStruct(
                                    a.shape, a.dtype, sharding=getattr(a, "format", a.sharding)),
                                placement.out_info))
                        source_abs = jax.tree.map(
                            lambda a: jax.ShapeDtypeStruct(
                                a.shape, a.dtype, sharding=getattr(a, "format", a.sharding)),
                            _pre_subtile_faces)
                        prepared_abs = _with_borrowed_green_faces(
                            sum_layout, source_abs, placed_abs)

                        s_axis = sigma_band_axis(
                            int(wfns.slices.nb_sigma), mesh_xy, ansatz="dynamic")
                        f_kwargs = sigma_face_kernel_kwargs(wfns)
                        f_kwargs["face_band_extent"] = s_axis.carrier
                        k_plan = wfns.green_parent.plan
                        n_par = int(k_plan.n_parent)
                        spatial_shape = (n_par, s_axis.carrier, s_axis.carrier)
                        out_sh = NamedSharding(mesh_xy, P(None, None, "x", "y"))
                        rep_sh = NamedSharding(mesh_xy, P())
                        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
                        is_gpu = device_vendor(mesh_xy.devices.flat[0]) in ("cuda", "rocm")
                        br_norm = (
                            tuple((int(lo), None if hi is None else int(hi))
                                  for lo, hi in band_brackets)
                            if band_brackets is not None else None)
                        bracketed = br_norm is not None
                        S = jax.ShapeDtypeStruct
                        tau_cap = max(
                            max((len(r.window.nodes.t) for r in plan), default=0),
                            int(geometry.get("sc_tau_capacity") or 0))
                        if tau_cap <= 0:
                            return
                        if request is None:
                            om_vec = np.asarray(grid_ry, np.float64)
                            if om_vec.ndim != 1 or not om_vec.size:
                                return
                            defer_finish = False
                            omega_axis = 0
                            if bracketed:
                                reduce_fn = _band_count_reduce(mesh_xy, len(br_norm))
                                n_between = max(len(br_norm) - 2, 0)
                                abs_total = (
                                    tuple(S((om_vec.size, *spatial_shape), jnp.complex128,
                                            sharding=_default_format(4, out_sh))
                                          for _ in range(len(br_norm) - n_between)),
                                    tuple(S((om_vec.size, n_par, s_axis.carrier, py),
                                            jnp.complex128, sharding=_default_format(4, out_sh))
                                          for _ in range(n_between)),
                                )
                            else:
                                reduce_fn = None
                                abs_total = S((om_vec.size, *spatial_shape), jnp.complex128,
                                              sharding=_default_format(4, out_sh))
                            deferred_reduce = None
                            abs_coeff = S((tau_cap, om_vec.size), jnp.complex128,
                                          sharding=_default_format(2, rep_sh))
                        else:
                            n_counts = len(br_norm) if bracketed else 1
                            keep = (tuple(sorted({int(i) for i in band_matrix_counts}))
                                    if band_matrix_counts is not None else None)
                            n_matrix = len(keep) if keep is not None else (2 if n_counts > 1 else 1)
                            local_win_bytes = 16 * n_par * (
                                2 * n_matrix * s_axis.carrier * s_axis.carrier
                                + n_counts * int(request.n_slot) * s_axis.carrier)
                            defer_finish = (px == py and px * py > 1
                                            and local_win_bytes <= TILE_BYTES)
                            n_br_key = len(br_norm) if bracketed else None
                            reduce_fn = _on_shell_reduce(mesh_xy, n_br_key, keep)
                            deferred_reduce = (_on_shell_local_reduce(n_br_key, keep)
                                               if defer_finish else None)
                            omega_axis = None
                            abs_total = (
                                tuple(S((2, *spatial_shape), jnp.complex128,
                                        sharding=_default_format(4, out_sh))
                                      for _ in range(n_matrix)),
                                tuple(S((int(request.n_slot), n_par, s_axis.carrier, py),
                                        jnp.complex128, sharding=_default_format(4, out_sh))
                                      for _ in range(n_counts)),
                            )
                            pad_c = int(s_axis.carrier) - int(request.parent_ry.shape[-1])
                            own_sh = request.parent_index.shape[:-1] + (
                                int(request.parent_index.shape[-1]) + pad_c,)
                            om_sh = request.parent_ry.shape[:-1] + (
                                int(request.parent_ry.shape[-1]) + pad_c,)
                            om_dt = np.asarray(request.parent_ry).dtype
                            abs_coeff = dict(
                                alpha=S((tau_cap,), jnp.complex128,
                                        sharding=_default_format(1, rep_sh)),
                                own=S(own_sh, jnp.bool_,
                                      sharding=_default_format(len(own_sh), rep_sh)),
                                scal=S((4,), jnp.complex128,
                                       sharding=_default_format(1, rep_sh)),
                                omega=S(om_sh, om_dt,
                                        sharding=_default_format(len(om_sh), rep_sh)),
                            )
                        kgrid_pre = (int(meta.nkx), int(meta.nky), int(meta.nkz))
                        sigma_kij = _get_sigma_kij_kernel(
                            mesh_xy=mesh_xy, kgrid=kgrid_pre, brackets=br_norm,
                            q_wedge=abs_syn.q_wedge, sum_layout=sum_layout,
                            defer_finish=defer_finish, **f_kwargs)

                        def scalar_spatial(xn, yr, xr, yn, energies, weight, e_ref, t,
                                           interactions, g_load, sigma_kij=sigma_kij):
                            return sigma_kij(xn, yr, xr, yn, energies, weight, e_ref, t,
                                             *interactions, g_load)
                        scalar_spatial.price = sigma_pass_price(sigma_kij)
                        spatial_key = (
                            "scalar-parent", mesh_xy, kgrid_pre, br_norm, sum_layout,
                            bool(defer_finish), abs_syn.q_wedge.wedge_key(),
                            tuple(sorted(f_kwargs.items(), key=lambda kv: kv[0])))
                        syn_tau = SynthesisTau(
                            scalar_spatial, abs_syn, prepared_abs[1], prepared_abs[3],
                            abs_syn.native, "sigma.synthesis.window", meta, spatial_key,
                            (k_plan,), kconv_tables=sigma_kconv_tables(mesh_xy, k_plan),
                            overlap=window_pairing(mesh_xy))
                        t_pad_abs = S((tau_cap,), jnp.complex128,
                                      sharding=_default_format(1, rep_sh))
                        n_act_abs = S((), jnp.int32, sharding=_default_format(0, rep_sh))
                        act_cnt_abs = S((), jnp.int32, sharding=_default_format(0, rep_sh))
                        e_ref_abs = S((), jnp.float64, sharding=_default_format(0, rep_sh))
                        seen = set()
                        for r in plan:
                            k_fn = syn_tau.window_kernel(r.space)
                            ah = bool(r.window.project_code == 1)
                            sig = (id(k_fn), ah, bool(r.band_weight is not None))
                            if sig in seen:
                                continue
                            seen.add(sig)
                            e_par = k_plan.parent_rows(r.E_A)
                            m_par = k_plan.parent_rows(r.window.mask_A)
                            e_abs = S(
                                tuple(e_par.shape), e_par.dtype,
                                sharding=(e_par.format if isinstance(e_par, jax.Array)
                                          else _default_format(e_par.ndim, rep_sh)))
                            sel_dt = (jnp.float64 if r.band_weight is not None else jnp.bool_)
                            sel_abs = S(tuple(m_par.shape), sel_dt,
                                        sharding=_default_format(m_par.ndim, rep_sh))
                            iv0 = np.ascontiguousarray(abs_syn.window_intervals(
                                r.pole_indices, r.bounds))
                            iv_abs = S(iv0.shape, iv0.dtype,
                                       sharding=_default_format(iv0.ndim, rep_sh))
                            tau_args = syn_tau.window_arguments(
                                prepared_abs[0], prepared_abs[2], e_abs, sel_abs,
                                e_ref_abs, e_ref_abs, r.space, iv_abs)
                            run = _device_window_runner(
                                k_fn, out_sh, ah, reduce_fn,
                                bool(syn_tau.overlap) and is_gpu, omega_axis,
                                deferred_reduce)
                            _start_window_compile_ahead(
                                run, (abs_total, tuple(tau_args), t_pad_abs,
                                      abs_coeff, n_act_abs, act_cnt_abs))
                else:
                    _on_planned_window0 = None

                _band_fence('tau.synthesis_setup', sync_ranks=timing.stage_sync())
                with timing.section('tau.synthesis_setup'):
                    synthesis = (_tangential_w_synthesis(
                        reader, meta, ledger, frequencies, schedule, mesh_xy=mesh_xy,
                        layout=schedule.get("factor_layout", wfns.layout),
                        on_planned=_on_planned_window0)
                        if sector_context is None else sector_context["synthesis"](
                            reader, ledger, frequencies, schedule))
                    _on_planned_window0 = _pre_subtile_faces = None
                    log.debug("  " + getattr(synthesis, "path_note",
                                            "route Sigma W synthesis: pair (no per-branch orientation)"))
                # A sector's caller owns its synthesis lifetime
                # (compute_sector_sigma); the scalar model's ends here.
                owned = sector_context is None
                try:
                    total = _integrate_sigma_batches(
                        wfns, ((0, None, None, None),), n_poles, plan,
                        request, meta, mesh_xy, pole_batch_size=n_poles,
                        brackets=band_brackets, band_counts=band_counts,
                        matrix_counts=band_matrix_counts,
                        w_synthesis=synthesis,
                        tau_kernel_factory=(None if owned else
                                            sector_context["tau_kernel"]),
                        tau_capacity=geometry.get("sc_tau_capacity"), omega_grid_ry=grid_ry,
                        keep_branches=keep_branches, print_fn=print_fn)
                except BaseException:
                    if owned:
                        synthesis.close()
                    raise
                if owned:
                    synthesis.close(total.sigma_c_kij)
                del synthesis
            else:
                total = integrate_sigma_store(
                    wfns, reader, n_poles, plan, request, meta, mesh_xy,
                    pole_batch_size=pole_batch_size, brackets=band_brackets,
                    band_counts=band_counts,
                    tau_capacity=geometry.get("sc_tau_capacity"),
                    tau_kernel_factory=tau_kernel_factory, omega_grid_ry=grid_ry,
                    keep_branches=keep_branches, matrix_counts=band_matrix_counts,
                    print_fn=print_fn, consume_source=consume_source)
        # odd_reference=False: the caller builds its own D=0 reference (the GN
        # arm does, in ppm_pipeline), so a second twin here would be a whole
        # extra sweep whose sigma_c_odd_kij nobody reads.
        if not ordered_residues or not odd_reference:
            return total
        # Exact observability twin, shared in algebra with the GN arm in
        # ppm_pipeline: Sigma is linear in the fitted residues, so the same
        # plan and compiled contraction with D=0 isolates the ordered term.
        # A debug-off arm deliberately emits a zero twin, letting the public
        # sigC_odd column check its own A/B.
        even = integrate_sigma_store(
            wfns, reader, n_poles, plan, request, meta, mesh_xy,
            pole_batch_size=pole_batch_size, brackets=band_brackets,
            band_counts=band_counts, odd_residue_off=True,
            tau_kernel_factory=tau_kernel_factory, omega_grid_ry=grid_ry,
            matrix_counts=band_matrix_counts,
            print_fn=lambda *args, **kwargs: None)
        return _attach_ordered_odd_sigma(total, even)


def assert_head_body_occupation_match(
        head_attrs, occupation_state, *, compatible_occ_hashes=()):
    """Refuse when the head fit and the body Sigma disagree about occupations.

    ``head_attrs`` is the stamp dict a head-fit reader returns.  One
    occupation state per iteration is the rule (ARCHITECTURE W2.d/W3); the
    head's stamped ``occ_hash``/``mu_ry`` must equal the body's.  A legacy
    hash may match only when the caller reproduced it from the live table by
    exact-zero padding and supplies it in ``compatible_occ_hashes``.  A metal
    run with an UNSTAMPED head fit refuses too — an unverifiable stamp is not
    a pass.  Insulating runs (state None) skip the check.
    """
    if occupation_state is None:
        return
    stamped_hash = head_attrs.get("occ_hash")
    stamped_mu = head_attrs.get("mu_ry")
    if stamped_hash is None or stamped_mu is None:
        raise ValueError(
            "metallic MPA Sigma requires an occupation-stamped head fit "
            "(occ_hash + mu_ry attrs); this store has "
            f"occ_hash={stamped_hash!r}, mu_ry={stamped_mu!r}.  Refit the "
            "head with the current iteration's occupation state.")
    hash_exact = str(stamped_hash) == str(occupation_state.occ_hash)
    hash_compatible = str(stamped_hash) in {
        str(value) for value in compatible_occ_hashes}
    if (not (hash_exact or hash_compatible)
            or abs(float(stamped_mu) - float(occupation_state.mu_ry))
            > 1.0e-12):
        raise ValueError(
            "head fit and Sigma body carry different occupation states: "
            f"head (occ_hash={stamped_hash}, mu={float(stamped_mu):.12g}) "
            f"vs body (occ_hash={occupation_state.occ_hash}, "
            f"mu={float(occupation_state.mu_ry):.12g}).  One state per "
            "iteration; rebuild the stale artifact.")
    return "exact" if hash_exact else "legacy_zero_pad"


__all__ = [
    "assert_head_body_occupation_match",
    "compute_sigma_c_mpa_omega_grid",
    "integrate_sigma_store",
    "_attach_ordered_odd_sigma",
]
