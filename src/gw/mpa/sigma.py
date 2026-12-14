"""Execute an MPA Sigma plan with the established GN spatial kernel."""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import math
import os
from concurrent.futures import ThreadPoolExecutor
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
from gw.sigma_box_plan import (
    RUN_SCOPE,
    augment_tangential_pole_summaries,
    crossing_pole_edges,
    plan_sigma_windows,
    pole_edge_selectors,
    sigma_rule_scope,
)
from gw.wavefunction_bundle import (
    parent_sigma_operands, sigma_face_kernel_kwargs)
from runtime.padding import combined_divisor, pad_to_axis, padded_axis

from .sigma_windows import (_stats_all_poles,
                            summarize_sigma_poles,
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
    # conj(b_X) diag(d) b_Y^T = conj(b_X diag(conj(d)) b_Y^H): avoids copying b_X, b_Y.
    pair = jnp.conj(build_G(*operands(False), phases=jnp.conj(weights), layout=layout,
                            gemm=gemm, band_range=band_range))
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


def _lg_project_csr_tables(stabilizers, qfrac_f64, *, nsp, identity_set,
                           local_x, local_y, wraps, fixed_mask):
    """Build host CSR tables for ``ffi.lg_project.lg_project_local`` (traced device operands)."""
    b = len(stabilizers)
    wraps_i64 = np.asarray(wraps, dtype=np.int64)
    op_offsets = np.zeros(b + 1, dtype=np.int32)
    parent_mode = np.zeros(b, dtype=np.int32)
    parent_scale = np.zeros(b, dtype=np.float64)
    q2_int = np.zeros((b, 3), dtype=np.int32)
    op_ids_list: list[int] = []
    op_anti_list: list[int] = []

    for p, rows in enumerate(stabilizers):
        is_fixed = bool(fixed_mask[p]) if fixed_mask is not None else False
        if rows.size == 1 and int(rows[0]) in identity_set:
            parent_mode[p] = 5 if is_fixed else 3
            parent_scale[p] = 1.0
            op_offsets[p + 1] = len(op_ids_list)
            continue

        u_rows = rows[rows < nsp].astype(np.int32)
        a_rows = rows[rows >= nsp].astype(np.int32)
        parent_scale[p] = 1.0 / float(rows.size)
        q2_f = 2.0 * qfrac_f64[p]
        is_trim = bool(np.allclose(q2_f, np.rint(q2_f), rtol=0.0, atol=1e-12))
        paired = False
        if is_trim and u_rows.size > 0 and u_rows.size == a_rows.size:
            q2 = np.rint(q2_f).astype(np.int64)

            def _sig(s):
                par = ((wraps_i64[s] @ q2) & 1).astype(np.uint8)
                return (local_x[s].tobytes(), local_y[s].tobytes(), par.tobytes())

            a_bag: dict = {}
            for s in a_rows:
                k = _sig(int(s))
                a_bag[k] = a_bag.get(k, 0) + 1
            paired = True
            for s in u_rows:
                k = _sig(int(s))
                c = a_bag.get(k, 0)
                if c == 0:
                    paired = False
                    break
                a_bag[k] = c - 1

        if paired:
            q2_i = np.rint(q2_f).astype(np.int32)
            triv = bool(np.all((q2_i & 1) == 0))
            parent_mode[p] = 2 if triv else 1
            q2_int[p] = q2_i
            for s in u_rows:
                op_ids_list.append(int(s))
                op_anti_list.append(0)
        else:
            parent_mode[p] = 4 if is_fixed else 0
            for s in u_rows:
                op_ids_list.append(int(s))
                op_anti_list.append(0)
            for s in a_rows:
                op_ids_list.append(int(s))
                op_anti_list.append(1)
        op_offsets[p + 1] = len(op_ids_list)

    if op_ids_list:
        used_rows = sorted(set(op_ids_list))
        remap = {orig: idx for idx, orig in enumerate(used_rows)}
        op_ids = np.asarray([remap[s] for s in op_ids_list], dtype=np.int32)
        op_anti = np.asarray(op_anti_list, dtype=np.int32)
        used_idx = np.asarray(used_rows, dtype=np.intp)
        local_x_c = np.ascontiguousarray(local_x[used_idx], dtype=np.int32)
        local_y_c = np.ascontiguousarray(local_y[used_idx], dtype=np.int32)
        wraps_c = np.ascontiguousarray(wraps[used_idx], dtype=np.int32)
    else:
        op_ids = np.zeros((1,), dtype=np.int32)
        op_anti = np.zeros((1,), dtype=np.int32)
        local_x_c = np.ascontiguousarray(local_x[:1], dtype=np.int32)
        local_y_c = np.ascontiguousarray(local_y[:1], dtype=np.int32)
        wraps_c = np.ascontiguousarray(wraps[:1], dtype=np.int32)

    return (
        local_x_c, local_y_c, wraps_c, op_offsets, op_ids, op_anti,
        parent_mode, parent_scale, np.ascontiguousarray(qfrac_f64, dtype=np.float64), q2_int,
    )


def _tangential_panel_realizer(meta, header, q_span, *, mesh_xy, tables=None,
                               partner_is_untransposed=False, traced_tables=False):
    """The physical parent pair of one panel: ``(plus, transposed) -> (W, Wt)`` on its parent rows.

    Authenticates the store recipe and endpoint locality, then applies the
    little-group + fixed-q TRS projection. When ``traced_tables=True``, the
    symmetry/wrap/CSR tables ride as traced device operands (0 MB of inline
    StableHLO constants) instead of being closed over inside the HLO module.
    """
    from jax import shard_map
    from symmetry_maps import project_little_group_operator, self_negative_q_mask
    from gw.qgrid_symmetry import tangential_operator_realizer
    from ffi import lg_project as _lg_ffi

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
        if traced_tables:
            def realize_pair(plus, transposed, _lg_tables=()):
                return plus, transposed
            realize_pair.lg_tables_host = ()
            realize_pair.lg_tables_specs = ()
        else:
            def realize_pair(plus, transposed):
                return plus, transposed
        realize_pair.is_identity = True
        realize_pair.accepts_raw_partner = False
        return realize_pair

    partner_is_untransposed = bool(partner_is_untransposed)
    grid = tuple(int(v) for v in header["grid"])
    qt, operations = header["qirr"], header["operations"]
    nsp = int(qt["n_sym_spatial"])

    if not traced_tables:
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

    rotations = np.asarray(operations["rotation"])
    active = np.asarray(operations["authorized_rows"], dtype=np.int32)
    perm = np.asarray(tables["packed_perm"], dtype=np.int32)
    wraps_raw = np.asarray(tables["wraps"])
    wraps_i32 = (np.ascontiguousarray(wraps_raw, dtype=np.int32)
                 if wraps_raw.dtype.kind in "iu"
                 else np.ascontiguousarray(wraps_raw, dtype=np.float64))
    m = int(perm.shape[1])
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    b = int(qids.size)
    qfrac_f64 = np.stack(np.unravel_index(qids, grid), axis=1) / np.asarray(grid, dtype=np.float64)[None, :]
    stabilizers = _lg_stabilizers(qids, grid=grid, rotations=rotations, active=active)
    identity = [int(s) for s in active if s < nsp
                and np.array_equal(rotations[s], np.eye(3, dtype=int))
                and np.array_equal(perm[s], np.arange(m))
                and np.all(wraps_raw[s] == 0)]
    counts = np.asarray([rows.size for rows in stabilizers], dtype=np.int32)
    steps = int(counts.max())
    identity_set = set(identity)
    local_x_np = np.ascontiguousarray(tables["certificates"]["x"]["local_perm"], dtype=np.int32)
    local_y_np = np.ascontiguousarray(tables["certificates"]["y"]["local_perm"], dtype=np.int32)
    wraps_fit_i32 = (
        wraps_raw.dtype.kind in "iu"
        and (wraps_raw.size == 0 or int(np.max(np.abs(wraps_raw))) < (1 << 30))
    )
    can_ffi = (
        _lg_ffi.is_lg_project_available(mesh_xy)
        and wraps_fit_i32
        and m % px == 0 and m % py == 0
        and b <= 65535 and ((m // px) + 31) // 32 <= 65535
        and (not partner_is_untransposed or px == py)
    )
    spec = P(None, "x", "y")

    if steps == 1 and all(int(rows[0]) in identity_set for rows in stabilizers):
        if not has_fixed and not partner_is_untransposed:
            def realize_pair(plus, transposed, _lg_tables=()):
                return plus, transposed
            realize_pair.lg_tables_host = ()
            realize_pair.lg_tables_specs = ()
            realize_pair.is_identity = True
            realize_pair.accepts_raw_partner = False
            return realize_pair
        if can_ffi and partner_is_untransposed:
            csr = _lg_project_csr_tables(
                stabilizers, qfrac_f64, nsp=nsp, identity_set=identity_set,
                local_x=local_x_np, local_y=local_y_np, wraps=wraps_raw,
                fixed_mask=fixed_mask if has_fixed else None)
            csr_specs = (P(),) * len(csr)

            def _id_ffi(plus, partner, lg_tables):
                return _lg_ffi.lg_project_local(
                    plus, partner,
                    jax.lax.axis_index("x"), jax.lax.axis_index("y"),
                    *lg_tables, partner_transposed=True)

            realize_pair = jax.jit(shard_map(
                _id_ffi, mesh=mesh_xy, in_specs=(spec, spec, csr_specs),
                out_specs=(spec, spec), check_vma=False))
            realize_pair.lg_tables_host = csr
            realize_pair.lg_tables_specs = csr_specs
            realize_pair.is_identity = False
            realize_pair.accepts_raw_partner = True
            return realize_pair

        fm_host = (fixed_mask.reshape((-1, 1, 1)),) if has_fixed else ()
        fm_specs = (P(),) if has_fixed else ()

        def _fixed_only(plus, partner, lg_tables):
            if partner_is_untransposed:
                on_diag = jax.lax.axis_index("x") == jax.lax.axis_index("y")
                partner = jnp.where(on_diag, plus, partner).swapaxes(-1, -2)
            if not has_fixed:
                return plus, partner
            rdtype = jnp.finfo(plus.dtype).dtype
            avg = jnp.asarray(0.5, rdtype) * (plus + partner)
            m_a = lg_tables[0]
            return jnp.where(m_a, avg, plus), jnp.where(m_a, avg, partner)

        realize_pair = jax.jit(shard_map(
            _fixed_only, mesh=mesh_xy, in_specs=(spec, spec, fm_specs),
            out_specs=(spec, spec), check_vma=False))
        realize_pair.lg_tables_host = fm_host
        realize_pair.lg_tables_specs = fm_specs
        realize_pair.is_identity = False
        realize_pair.accepts_raw_partner = partner_is_untransposed
        return realize_pair

    if can_ffi:
        csr = _lg_project_csr_tables(
            stabilizers, qfrac_f64, nsp=nsp, identity_set=identity_set,
            local_x=local_x_np, local_y=local_y_np, wraps=wraps_raw,
            fixed_mask=fixed_mask if has_fixed else None)
        csr_specs = (P(),) * len(csr)

        def _ffi_local(plus, partner, lg_tables):
            return _lg_ffi.lg_project_local(
                plus, partner,
                jax.lax.axis_index("x"), jax.lax.axis_index("y"),
                *lg_tables, partner_transposed=partner_is_untransposed)

        realize_pair = jax.jit(shard_map(
            _ffi_local, mesh=mesh_xy, in_specs=(spec, spec, csr_specs),
            out_specs=(spec, spec), check_vma=False))
        realize_pair.lg_tables_host = csr
        realize_pair.lg_tables_specs = csr_specs
        realize_pair.is_identity = False
        realize_pair.accepts_raw_partner = partner_is_untransposed
        return realize_pair

    ops = np.full((steps, b), identity[0] if identity else int(active[0]), dtype=np.int32)
    valid = np.zeros((steps, b), dtype=np.float64)
    for parent, rows in enumerate(stabilizers):
        ops[:rows.size, parent] = rows
        valid[:rows.size, parent] = 1.0 / rows.size
    segments = _lg_segments(counts, tile_bytes=max(16, 16 * m * m // (px * py)))
    xla_host = (
        wraps_i32, wraps_i32, local_x_np, local_y_np,
        ops, valid, np.ascontiguousarray(qfrac_f64, dtype=np.float64),
        fixed_mask.reshape((-1, 1, 1)),
    )
    xla_specs = (
        P(None, "x", None), P(None, "y", None),
        P(None, "x"), P(None, "y"),
        P(), P(), P(), P(),
    )

    def _xla_local(plus, partner, lg_tables):
        wx_all, wy_all, lx_shard, ly_shard, ops_d, valid_d, qfrac_d, fm_d = lg_tables
        if partner_is_untransposed:
            on_diag = jax.lax.axis_index("x") == jax.lax.axis_index("y")
            partner = jnp.where(on_diag, plus, partner).swapaxes(-1, -2)
        ml, nl = int(plus.shape[1]), int(plus.shape[2])
        cdtype, rdtype = plus.dtype, jnp.finfo(plus.dtype).dtype
        wx_f = wx_all.astype(jnp.float64)
        wy_f = wy_all.astype(jnp.float64)
        totals = (jnp.zeros_like(plus),) * 2
        for seg_lo, seg_hi, members in segments:
            whole = len(members) == b
            sel = None if whole else jnp.asarray(members, dtype=jnp.int32)
            sub_plus = plus if whole else plus[sel]
            sub_partner = partner if whole else partner[sel]
            seg_ops_a = ops_d[seg_lo:seg_hi] if whole else ops_d[seg_lo:seg_hi, sel]
            seg_valid_a = (valid_d[seg_lo:seg_hi] if whole else valid_d[seg_lo:seg_hi, sel]).astype(rdtype)
            seg_q_a = qfrac_d if whole else qfrac_d[sel]
            seg_phx = jnp.exp(2j * jnp.pi * jnp.einsum("qi,sqmi->sqm", seg_q_a, wx_f[seg_ops_a])).astype(cdtype)
            seg_phy = jnp.exp(2j * jnp.pi * jnp.einsum("qi,sqni->sqn", seg_q_a, wy_f[seg_ops_a])).astype(cdtype)
            seg_phx, seg_phy = jax.lax.optimization_barrier((seg_phx, seg_phy))
            q_seg = int(sub_plus.shape[0])

            def step(step_idx, accs, sub_plus=sub_plus, sub_partner=sub_partner,
                     seg_ops_a=seg_ops_a, seg_valid_a=seg_valid_a,
                     seg_phx=seg_phx, seg_phy=seg_phy, q_seg=q_seg):
                rows_op, weight = seg_ops_a[step_idx], seg_valid_a[step_idx]
                anti = rows_op >= nsp
                phase_x, phase_y = seg_phx[step_idx], seg_phy[step_idx]
                p_x = jnp.where(anti[:, None], jnp.conj(phase_x), phase_x)
                p_y = jnp.where(anti[:, None], phase_y, jnp.conj(phase_y))
                src_x = lx_shard[rows_op]
                src_y = ly_shard[rows_op]
                flat_src = (src_x[:, :, None] * nl + src_y[:, None, :]).reshape(q_seg, -1)
                out = []
                for transposed, acc in zip((False, True), accs):
                    source = (jnp.where(anti[:, None, None], sub_plus, sub_partner) if transposed
                              else jnp.where(anti[:, None, None], sub_partner, sub_plus))
                    transformed = jnp.take_along_axis(
                        source.reshape(q_seg, -1), flat_src, axis=1,
                        mode="promise_in_bounds").reshape(q_seg, ml, nl)
                    if transposed:
                        transformed = (jnp.conj(p_y)[:, None, :] * transformed) * jnp.conj(p_x)[:, :, None]
                    else:
                        transformed = (p_x[:, :, None] * transformed) * p_y[:, None, :]
                    out.append(acc + weight[:, None, None] * transformed)
                return tuple(out)

            if whole:
                totals = jax.lax.fori_loop(0, seg_hi - seg_lo, step, totals, unroll=1)
            else:
                parts = jax.lax.fori_loop(0, seg_hi - seg_lo, step, tuple(t[sel] for t in totals), unroll=1)
                totals = tuple(t.at[sel].set(v, indices_are_sorted=True, unique_indices=True)
                               for t, v in zip(totals, parts))
        if has_fixed:
            w_out, wt_out = totals
            avg = jnp.asarray(0.5, rdtype) * (w_out + wt_out)
            totals = (jnp.where(fm_d, avg, w_out), jnp.where(fm_d, avg, wt_out))
        return totals

    realize_pair = jax.jit(shard_map(
        _xla_local, mesh=mesh_xy, in_specs=(spec, spec, xla_specs),
        out_specs=(spec, spec), check_vma=False))
    realize_pair.lg_tables_host = xla_host
    realize_pair.lg_tables_specs = xla_specs
    realize_pair.is_identity = False
    realize_pair.accepts_raw_partner = partner_is_untransposed
    return realize_pair


def _lg_stabilizers(qids, *, grid, rotations, active):
    """Authorized little-group stabilizer rows per parent q on ``grid``."""
    g = np.asarray(grid, dtype=np.int64)
    denom = int(np.lcm.reduce(g))
    scaled = np.stack(np.unravel_index(np.asarray(qids, dtype=np.int64), tuple(g)), axis=1) * (denom // g)[None, :]
    rot = np.asarray(rotations, dtype=np.int64)[active]
    return [active[np.all((rot @ pt - pt) % denom == 0, axis=1)] for pt in scaled]


def _lg_segments(counts, *, tile_bytes):
    """Exact DP split of little-group step counts into ``(lo, hi, members)`` segments."""
    counts = np.asarray(counts, dtype=np.int64)
    b = int(counts.size)
    overhead = (64 * 2**20) / max(int(tile_bytes), 1)
    points = [0] + sorted({int(c) for c in counts})
    best = {0: (0.0, None)}
    for j in range(1, len(points)):
        hi = points[j]
        best[hi] = min(
            (best[lo][0] + 4.0 * (hi - lo) * (m := int(np.count_nonzero(counts > lo)))
             + (0.0 if m == b else 2.0 * m + overhead), lo)
            for lo in points[:j])
    cuts, pt = [], points[-1]
    while pt:
        cuts.append(pt)
        pt = best[pt][1]
    bounds = [0] + cuts[::-1]
    return tuple((lo, hi, tuple(int(p) for p in np.flatnonzero(counts > lo)))
                 for lo, hi in zip(bounds[:-1], bounds[1:]))


def _tangential_lg_cuts(meta, header, q_span, *, mesh_xy, tables=None, axis="x"):
    """Shard-local row (``axis='x'``) or col (``axis='y'``) cuts closed under little-group stabilizers."""
    from gw.subtile_stream import orbit_cuts

    if axis not in ("x", "y"):
        raise ValueError(f"_tangential_lg_cuts: axis must be 'x' or 'y', got {axis!r}")
    if tables is None:
        tables = _tangential_panel_tables(meta, header, q_span, mesh_xy=mesh_xy)
    _require_local_maps(tables["certificates"])
    side = int(mesh_xy.shape[axis])
    qids = np.asarray(header["q_irr_full_idx"])[slice(*q_span)]
    grid = tuple(int(v) for v in header["grid"])
    operations = header["operations"]
    stabilizers = _lg_stabilizers(
        qids, grid=grid,
        rotations=operations["rotation"],
        active=np.asarray(operations["authorized_rows"], dtype=np.int32))
    used_ops = sorted({int(s) for rows in stabilizers for s in rows})
    local_perm = np.asarray(tables["certificates"][axis]["local_perm"], dtype=np.int32)
    if not used_ops:
        return tuple(range(1, local_perm.shape[1] // side))
    return orbit_cuts(local_perm[used_ops], side, 1)


@lru_cache(maxsize=32)
def _slice_tangential_col_factor_program(mesh_xy, S_cols: int, spec, axis: int):
    """Cached rank-local Y-axis slicer for outer ``c``-slab tangential column factors ``b_Y``."""
    sc = int(S_cols)
    ax = int(axis)

    @jax.jit
    def _slice(arr, cs):
        def _local(a, c0):
            return jax.lax.dynamic_slice_in_dim(a, c0, sc, axis=ax)
        return jax.shard_map(
            _local, mesh=mesh_xy, in_specs=(spec, P()), out_specs=spec,
            check_vma=False,
        )(arr, cs)

    return _slice


def synthesize_tangential_row_window(
    b_X, b_Y, poles2, intervals, E_ref_B, t_node, *, mesh_xy, gemm, s, R,
    layout="face", weights_fn=_tangential_weights, active_range=True,
    orientation="pair",
):
    """Synthesize raw parent strip ``(W+, W^T)`` on X-local rows ``[s, s + R)``.

    Contracts only the ``R`` rows of ``b_X`` against the columns of ``b_Y``
    (all ``M`` columns on 1D row windows, or pre-sliced ``py * S_cols`` columns
    on 2D sub-tiles), avoiding full-face ``(Q, M, M)`` materialization and
    ``transpose_xy``.
    """
    from gw.subtile_stream import window_rows
    if orientation not in ("pair", "plus", "transpose"):
        raise ValueError(f"tangential row synthesis orientation {orientation!r}")
    b_x_spec = _tangential_factor_specs(layout)[0]
    b_x_win = window_rows(b_X, mesh_xy, s, int(R), axis=1, spec=b_x_spec)
    one = (lambda w: jnp.conj(w)) if orientation == "transpose" else (lambda w: w)
    weights = one(weights_fn(poles2, intervals, E_ref_B, t_node))
    iv = intervals if active_range else None
    if orientation == "plus":
        tile = _tangential_contract(b_x_win, b_Y, weights, gemm=gemm, layout=layout,
                                    intervals=iv, partner=False)
        return tile, tile
    if orientation == "transpose":
        tile = jnp.conj(_tangential_contract(b_x_win, b_Y, weights, gemm=gemm, layout=layout,
                                             intervals=iv, partner=False))
        return tile, tile
    return _tangential_contract(b_x_win, b_Y, weights, gemm=gemm, layout=layout,
                                intervals=iv, partner=True)


def _build_tangential_window_realizer(meta, header, q_span, *, mesh_xy, R, S_nu=None,
                                      col_args: bool = False, tables=None,
                                      traced_tables: bool = False):
    """Shared little-group + fixed-q TRS realizer for 1D ``R``-row and 2D ``(R, S_nu)`` sub-tiles."""
    from jax import shard_map
    from symmetry_maps import self_negative_q_mask
    from gw.qgrid_symmetry import tangential_operator_realizer

    if tables is None:
        tables = _tangential_panel_tables(meta, header, q_span, mesh_xy=mesh_xy)
    _require_local_maps(tables["certificates"])
    policy = tables["policy"]
    qids = np.asarray(header["q_irr_full_idx"])[slice(*q_span)]
    realize = tangential_operator_realizer(meta, header, q_full_idx=qids, mesh_xy=mesh_xy)
    trs_measured = bool(getattr(policy, "trs_measured", True))
    fixed_mask = (np.asarray(self_negative_q_mask(qids, kgrid=policy.kgrid), dtype=bool)
                  if trs_measured else np.zeros(qids.size, dtype=bool))
    has_fixed = bool(np.any(fixed_mask))
    is_identity = bool(getattr(realize, "is_identity", False))
    perm = np.asarray(tables["packed_perm"], dtype=np.int32)
    m = int(perm.shape[1])
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    local_rows, nl = m // px, m // py
    R_i = int(R)
    S_nu_i = nl if S_nu is None else int(S_nu)
    spec = P(None, "x", "y")
    base_in = (spec, spec, P(), P(), P(), P(), P(), P()) if col_args else (spec, spec, P(), P(), P())

    def _mask_live(arr, lo, hi, clo=None, chi=None):
        rlive = (jnp.arange(R_i) >= lo) & (jnp.arange(R_i) < hi)
        if col_args:
            clive = (jnp.arange(S_nu_i) >= clo) & (jnp.arange(S_nu_i) < chi)
            mask = rlive[None, :, None] & clive[None, None, :]
        else:
            mask = rlive[None, :, None]
        return jnp.where(mask, arr, jnp.zeros((), arr.dtype))

    if is_identity and not has_fixed:
        if traced_tables:
            if col_args:
                def _id_local(plus, partner, _s, lo, hi, _cs, clo, chi, _lg_tables):
                    return _mask_live(plus, lo, hi, clo, chi), _mask_live(partner, lo, hi, clo, chi)
            else:
                def _id_local(plus, partner, _s, lo, hi, _lg_tables):
                    return _mask_live(plus, lo, hi), _mask_live(partner, lo, hi)
            fn = jax.jit(shard_map(
                _id_local, mesh=mesh_xy, in_specs=(*base_in, ()),
                out_specs=(spec, spec), check_vma=False))
            fn.lg_tables_host = ()
            fn.lg_tables_specs = ()
        else:
            if col_args:
                def _id_local(plus, partner, _s, lo, hi, _cs, clo, chi):
                    return _mask_live(plus, lo, hi, clo, chi), _mask_live(partner, lo, hi, clo, chi)
            else:
                def _id_local(plus, partner, _s, lo, hi):
                    return _mask_live(plus, lo, hi), _mask_live(partner, lo, hi)
            fn = jax.jit(shard_map(
                _id_local, mesh=mesh_xy, in_specs=base_in,
                out_specs=(spec, spec), check_vma=False))
        fn.is_identity = True
        return fn

    grid = tuple(int(v) for v in header["grid"])
    qt, operations = header["qirr"], header["operations"]
    nsp = int(qt["n_sym_spatial"])
    rotations = np.asarray(operations["rotation"])
    active = np.asarray(operations["authorized_rows"], dtype=np.int32)
    wraps_raw = np.asarray(tables["wraps"])
    wraps_f64 = np.asarray(wraps_raw, dtype=np.float64)
    b = int(qids.size)
    qfrac_f64 = np.stack(np.unravel_index(qids, grid), axis=1) / np.asarray(grid, dtype=np.float64)[None, :]
    stabilizers = _lg_stabilizers(qids, grid=grid, rotations=rotations, active=active)
    identity = [int(s) for s in active if s < nsp
                and np.array_equal(rotations[s], np.eye(3, dtype=int))
                and np.array_equal(perm[s], np.arange(m))
                and np.all(wraps_raw[s] == 0)]
    counts = np.asarray([rows.size for rows in stabilizers], dtype=np.int32)
    steps = int(counts.max())
    identity_set = set(identity)

    if steps == 1 and all(int(rows[0]) in identity_set for rows in stabilizers):
        fm = fixed_mask.reshape((-1, 1, 1))
        if traced_tables:
            if col_args:
                def _fixed_local(plus, partner, _s, lo, hi, _cs, clo, chi, lg_tables):
                    rdtype = jnp.finfo(plus.dtype).dtype
                    avg = jnp.asarray(0.5, rdtype) * (plus + partner)
                    m_a = lg_tables[0]
                    w = jnp.where(m_a, avg, plus)
                    wt = jnp.where(m_a, avg, partner)
                    return _mask_live(w, lo, hi, clo, chi), _mask_live(wt, lo, hi, clo, chi)
            else:
                def _fixed_local(plus, partner, _s, lo, hi, lg_tables):
                    rdtype = jnp.finfo(plus.dtype).dtype
                    avg = jnp.asarray(0.5, rdtype) * (plus + partner)
                    m_a = lg_tables[0]
                    w = jnp.where(m_a, avg, plus)
                    wt = jnp.where(m_a, avg, partner)
                    return _mask_live(w, lo, hi), _mask_live(wt, lo, hi)
            fn = jax.jit(shard_map(
                _fixed_local, mesh=mesh_xy, in_specs=(*base_in, (P(),)),
                out_specs=(spec, spec), check_vma=False))
            fn.lg_tables_host = (fm,)
            fn.lg_tables_specs = (P(),)
        else:
            if col_args:
                def _fixed_local(plus, partner, _s, lo, hi, _cs, clo, chi):
                    rdtype = jnp.finfo(plus.dtype).dtype
                    avg = jnp.asarray(0.5, rdtype) * (plus + partner)
                    m_a = jnp.asarray(fm)
                    w = jnp.where(m_a, avg, plus)
                    wt = jnp.where(m_a, avg, partner)
                    return _mask_live(w, lo, hi, clo, chi), _mask_live(wt, lo, hi, clo, chi)
            else:
                def _fixed_local(plus, partner, _s, lo, hi):
                    rdtype = jnp.finfo(plus.dtype).dtype
                    avg = jnp.asarray(0.5, rdtype) * (plus + partner)
                    m_a = jnp.asarray(fm)
                    w = jnp.where(m_a, avg, plus)
                    wt = jnp.where(m_a, avg, partner)
                    return _mask_live(w, lo, hi), _mask_live(wt, lo, hi)
            fn = jax.jit(shard_map(
                _fixed_local, mesh=mesh_xy, in_specs=base_in,
                out_specs=(spec, spec), check_vma=False))
        fn.is_identity = False
        return fn

    ops = np.full((steps, b), identity[0] if identity else int(active[0]), dtype=np.int32)
    valid = np.zeros((steps, b), dtype=np.float64)
    for parent, rows in enumerate(stabilizers):
        ops[:rows.size, parent] = rows
        valid[:rows.size, parent] = 1.0 / rows.size
    segments = _lg_segments(counts, tile_bytes=max(16, 16 * R_i * S_nu_i))
    local_x_np = np.ascontiguousarray(tables["certificates"]["x"]["local_perm"], dtype=np.int32)
    local_y_np = np.ascontiguousarray(tables["certificates"]["y"]["local_perm"], dtype=np.int32)

    def _run_lg_body(plus, partner, wx_all, wy_all, lx_shifted, ly_shifted,
                     ops_src, valid_src, qfrac_src, fm_src, lo, hi, clo, chi, *,
                     arrays_are_device: bool):
        cdtype, rdtype = plus.dtype, jnp.finfo(plus.dtype).dtype
        totals = (jnp.zeros_like(plus),) * 2
        for seg_lo, seg_hi, members in segments:
            whole = len(members) == b
            sel = None if whole else jnp.asarray(members, dtype=jnp.int32)
            sub_plus = plus if whole else plus[sel]
            sub_partner = partner if whole else partner[sel]
            if arrays_are_device:
                seg_ops_a = ops_src[seg_lo:seg_hi] if whole else ops_src[seg_lo:seg_hi, sel]
                seg_valid_a = (valid_src[seg_lo:seg_hi] if whole else valid_src[seg_lo:seg_hi, sel]).astype(rdtype)
                seg_q_a = qfrac_src if whole else qfrac_src[sel]
            else:
                seg_ops_a = jnp.asarray(ops_src[seg_lo:seg_hi] if whole else ops_src[seg_lo:seg_hi, list(members)])
                seg_valid_a = jnp.asarray(
                    valid_src[seg_lo:seg_hi] if whole else valid_src[seg_lo:seg_hi, list(members)], dtype=rdtype)
                seg_q_a = jnp.asarray(qfrac_src if whole else qfrac_src[list(members)])
            seg_phx = jnp.exp(2j * jnp.pi * jnp.einsum("qi,sqmi->sqm", seg_q_a, wx_all[seg_ops_a])).astype(cdtype)
            seg_phy = jnp.exp(2j * jnp.pi * jnp.einsum("qi,sqni->sqn", seg_q_a, wy_all[seg_ops_a])).astype(cdtype)
            seg_phx, seg_phy = jax.lax.optimization_barrier((seg_phx, seg_phy))
            q_seg = int(sub_plus.shape[0])

            def step(step_idx, accs, sub_plus=sub_plus, sub_partner=sub_partner,
                     seg_ops_a=seg_ops_a, seg_valid_a=seg_valid_a,
                     seg_phx=seg_phx, seg_phy=seg_phy, q_seg=q_seg):
                rows_op, weight = seg_ops_a[step_idx], seg_valid_a[step_idx]
                anti = rows_op >= nsp
                phase_x, phase_y = seg_phx[step_idx], seg_phy[step_idx]
                p_x = jnp.where(anti[:, None], jnp.conj(phase_x), phase_x)
                p_y = jnp.where(anti[:, None], phase_y, jnp.conj(phase_y))
                src_x = lx_shifted[rows_op]
                src_y = ly_shifted[rows_op]
                flat_src = (src_x[:, :, None] * S_nu_i + src_y[:, None, :]).reshape(q_seg, -1)
                out = []
                for transposed, acc in zip((False, True), accs):
                    source = (jnp.where(anti[:, None, None], sub_plus, sub_partner) if transposed
                              else jnp.where(anti[:, None, None], sub_partner, sub_plus))
                    transformed = jnp.take_along_axis(
                        source.reshape(q_seg, -1), flat_src, axis=1,
                        mode="promise_in_bounds").reshape(q_seg, R_i, S_nu_i)
                    if transposed:
                        transformed = (jnp.conj(p_y)[:, None, :] * transformed) * jnp.conj(p_x)[:, :, None]
                    else:
                        transformed = (p_x[:, :, None] * transformed) * p_y[:, None, :]
                    out.append(acc + weight[:, None, None] * transformed)
                return tuple(out)

            if whole:
                totals = jax.lax.fori_loop(0, seg_hi - seg_lo, step, totals, unroll=1)
            else:
                parts = jax.lax.fori_loop(0, seg_hi - seg_lo, step, tuple(t[sel] for t in totals), unroll=1)
                totals = tuple(t.at[sel].set(v, indices_are_sorted=True, unique_indices=True)
                               for t, v in zip(totals, parts))
        if has_fixed:
            w_out, wt_out = totals
            avg = jnp.asarray(0.5, rdtype) * (w_out + wt_out)
            totals = (jnp.where(fm_src, avg, w_out), jnp.where(fm_src, avg, wt_out))
        return _mask_live(totals[0], lo, hi, clo, chi), _mask_live(totals[1], lo, hi, clo, chi)

    if traced_tables:
        wraps_dev_src = (np.ascontiguousarray(wraps_raw, dtype=np.int32)
                         if wraps_raw.dtype.kind in "iu"
                         else np.ascontiguousarray(wraps_raw, dtype=np.float64))
        row_host = (
            wraps_dev_src, wraps_dev_src, local_x_np, local_y_np,
            ops, valid, np.ascontiguousarray(qfrac_f64, dtype=np.float64),
            fixed_mask.reshape((-1, 1, 1)),
        )
        row_specs = (
            P(None, "x", None), P(None, "y", None),
            P(None, "x"), P(None, "y"),
            P(), P(), P(), P(),
        )

        if col_args:
            def _lg_local_traced(plus, partner, s, lo, hi, cs, clo, chi, lg_tables):
                wx_shard, wy_shard, lx_shard, ly_shard, ops_d, valid_d, qfrac_d, fm_d = lg_tables
                wx_all = jax.lax.dynamic_slice_in_dim(wx_shard.astype(jnp.float64), s, R_i, axis=1)
                wy_all = jax.lax.dynamic_slice_in_dim(wy_shard.astype(jnp.float64), cs, S_nu_i, axis=1)
                lx_win = jax.lax.dynamic_slice_in_dim(lx_shard, s, R_i, axis=1)
                ly_win = jax.lax.dynamic_slice_in_dim(ly_shard, cs, S_nu_i, axis=1)
                lx_shifted = jnp.clip(lx_win - s, 0, R_i - 1)
                ly_shifted = jnp.clip(ly_win - cs, 0, S_nu_i - 1)
                return _run_lg_body(
                    plus, partner, wx_all, wy_all, lx_shifted, ly_shifted,
                    ops_d, valid_d, qfrac_d, fm_d, lo, hi, clo, chi, arrays_are_device=True)
        else:
            def _lg_local_traced(plus, partner, s, lo, hi, lg_tables):
                wx_shard, wy_shard, lx_shard, ly_shard, ops_d, valid_d, qfrac_d, fm_d = lg_tables
                wx_all = jax.lax.dynamic_slice_in_dim(wx_shard.astype(jnp.float64), s, R_i, axis=1)
                wy_all = wy_shard.astype(jnp.float64)
                lx_win = jax.lax.dynamic_slice_in_dim(lx_shard, s, R_i, axis=1)
                lx_shifted = jnp.clip(lx_win - s, 0, R_i - 1)
                return _run_lg_body(
                    plus, partner, wx_all, wy_all, lx_shifted, ly_shard,
                    ops_d, valid_d, qfrac_d, fm_d, lo, hi, None, None, arrays_are_device=True)

        fn = jax.jit(shard_map(
            _lg_local_traced, mesh=mesh_xy, in_specs=(*base_in, row_specs),
            out_specs=(spec, spec), check_vma=False))
        fn.lg_tables_host = row_host
        fn.lg_tables_specs = row_specs
        fn.is_identity = False
        return fn

    if col_args:
        def _lg_local(plus, partner, s, lo, hi, cs, clo, chi):
            x, y = jax.lax.axis_index("x"), jax.lax.axis_index("y")
            wx_all = jax.lax.dynamic_slice_in_dim(jnp.asarray(wraps_f64), x * local_rows + s, R_i, axis=1)
            wy_all = jax.lax.dynamic_slice_in_dim(jnp.asarray(wraps_f64), y * nl + cs, S_nu_i, axis=1)
            lx_win = jax.lax.dynamic_slice_in_dim(jnp.asarray(local_x_np), x * local_rows + s, R_i, axis=1)
            ly_win = jax.lax.dynamic_slice_in_dim(jnp.asarray(local_y_np), y * nl + cs, S_nu_i, axis=1)
            lx_shifted = jnp.clip(lx_win - s, 0, R_i - 1)
            ly_shifted = jnp.clip(ly_win - cs, 0, S_nu_i - 1)
            fm_a = jnp.asarray(fixed_mask)[:, None, None]
            return _run_lg_body(
                plus, partner, wx_all, wy_all, lx_shifted, ly_shifted,
                ops, valid, qfrac_f64, fm_a, lo, hi, clo, chi, arrays_are_device=False)
    else:
        def _lg_local(plus, partner, s, lo, hi):
            x, y = jax.lax.axis_index("x"), jax.lax.axis_index("y")
            wx_all = jax.lax.dynamic_slice_in_dim(jnp.asarray(wraps_f64), x * local_rows + s, R_i, axis=1)
            wy_all = jax.lax.dynamic_slice_in_dim(jnp.asarray(wraps_f64), y * nl, nl, axis=1)
            lx_win = jax.lax.dynamic_slice_in_dim(jnp.asarray(local_x_np), x * local_rows + s, R_i, axis=1)
            lx_shifted = jnp.clip(lx_win - s, 0, R_i - 1)
            ly_shard = jax.lax.dynamic_slice_in_dim(jnp.asarray(local_y_np), y * nl, nl, axis=1)
            fm_a = jnp.asarray(fixed_mask)[:, None, None]
            return _run_lg_body(
                plus, partner, wx_all, wy_all, lx_shifted, ly_shard,
                ops, valid, qfrac_f64, fm_a, lo, hi, None, None, arrays_are_device=False)

    fn = jax.jit(shard_map(
        _lg_local, mesh=mesh_xy, in_specs=base_in,
        out_specs=(spec, spec), check_vma=False))
    fn.is_identity = False
    return fn


def _tangential_row_realizer(meta, header, q_span, *, mesh_xy, R, tables=None,
                             traced_tables=False):
    """Little-group + fixed-q TRS realization on an orbit-aligned ``R``-row window.

    ``realize_window(plus_win, partner_win, s, lo, hi[, lg_tables]) -> (W_win, Wt_win)``
    matches ``project_little_group_operator(plus, partner)`` on every live row
    ``[lo, hi)`` of window ``[s, s + R)`` to machine precision whenever
    ``s + lo`` and ``s + hi`` are cuts from :func:`_tangential_lg_cuts`.
    Dead rows outside ``[lo, hi)`` are zeroed.
    """
    return _build_tangential_window_realizer(
        meta, header, q_span, mesh_xy=mesh_xy, R=R, S_nu=None, col_args=False,
        tables=tables, traced_tables=traced_tables)


def _tangential_subtile_realizer(meta, header, q_span, *, mesh_xy, R, S_nu, tables=None,
                                 traced_tables=False):
    """Little-group + fixed-q TRS realization on an orbit-aligned 2D ``(R, S_nu)`` sub-tile.

    ``realize_subtile(plus_sub, partner_sub, s, lo, hi, cs, clo, chi[, lg_tables])``
    matches ``project_little_group_operator(plus, partner)`` on every live entry
    ``[lo, hi) x [clo, chi)`` of sub-tile ``[s, s + R) x [cs, cs + S_nu)`` to
    machine precision whenever row and column spans are cuts from
    :func:`_tangential_lg_cuts` (``axis='x'`` and ``axis='y'``).
    Dead rows/columns outside ``[lo, hi) x [clo, chi)`` are zeroed.
    """
    return _build_tangential_window_realizer(
        meta, header, q_span, mesh_xy=mesh_xy, R=R, S_nu=S_nu, col_args=True,
        tables=tables, traced_tables=traced_tables)


def _require_local_maps(certificates):
    if not all(certificates[axis]["is_local"] for axis in ("x", "y")):
        raise ValueError(
            "GATE tangential_w_parent_local: a packed endpoint map crosses a mesh shard; "
            "W is built on the irreducible q and unfolded on the Sigma load, which reads "
            "only this rank's parent tile (TASTE 97: no full-q W route)")


_W_LOADS = {}
_W_LOAD_TRS = {}


def _clear_window_ahead() -> None:
    """Cancel and drop any unconsumed speculative compile-ahead futures in ``_WINDOW_AHEAD``."""
    for fut in list(_WINDOW_AHEAD.values()):
        if hasattr(fut, "cancel"):
            try:
                fut.cancel()
            except BaseException as exc:
                log.debug("_clear_window_ahead cancel failed: %s", exc)
    _WINDOW_AHEAD.clear()


def clear_w_loads() -> None:
    """Release cached device W-unfold load tables after Sigma_c completes (Class 4 HBM cleanup)."""
    import sys
    _clear_window_ahead()
    for loads in _W_LOADS.values():
        for tbl in loads:
            if tbl is None:
                continue
            for leaf in jax.tree.leaves(tbl):
                if isinstance(leaf, jax.Array) and not leaf.is_deleted():
                    leaf.delete()
    _W_LOADS.clear()
    _W_LOAD_TRS.clear()
    w_isdf_mod = sys.modules.get("gw.w_isdf")
    if w_isdf_mod is not None and hasattr(w_isdf_mod, "clear_chi_precompile_cache"):
        w_isdf_mod.clear_chi_precompile_cache()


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

    key = ("tangential_at_rows",
           _tangential_static_key(meta, header, tables, mesh_xy=mesh_xy, layout="face"),
           _static_key(rows))

    def _build():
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

    return _synthesis_program(key, _build)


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
    """Backend-native default row-major layout for an ``ndim``-dimensional array (0 XLA compiles)."""
    from jax.experimental.layout import Layout
    return Layout(
        major_to_minor=tuple(range(int(ndim))),
        tiling=(),
        sub_byte_element_size_in_bits=0,
    )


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
    anti_d = device_put_process_local_cached(np.bool_(antihermitian), target._replicated)
    for k, tau_args, t_pad, pack, n_active, active_count in entries:
        run = _device_window_runner(
            k, target._sharding, None, target._reduce,
            bool(overlap) and target._is_cuda, target._omega_axis,
            target._deferred_reduce,
            lhs=bool(getattr(k, "_uses_face_summa", False)))
        coeff = pack if target.is_grid else dict(pack, omega=target._omega)
        arguments = (target._total, tuple(tau_args), t_pad, coeff, n_active,
                     active_count, anti_d)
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
                lambda _f, _p, _i, load, _lg, _ref, _time: (zero(), zero(), load),
                lambda space, _intervals: ((), (), None, branch_load(space), ()), lambda: (),
                lambda _result=None: None, 0, ("zero", mesh_xy, nq, m))
            synthesis.q_wedge = q_wedge
            synthesis.lg_tables = ()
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
        def _make_panel_program(count, realize_pair, raw_p, orientation="pair"):
            from distrib_la import gemm_plan
            # As G's plan: pole columns outside a window's interval are
            # never contracted, and no warm-up (the plan runs inside the
            # window executable).  Whole parents per rank contract locally.
            gemm = None if local else gemm_plan(
                mesh_xy, m=m, k=width, n=m, nq=count, dtype=np.complex128, layout=layout,
                enable_active_range=True, warmup=False)

            def body(factors, poles2, ranges, e, t, lg_tables):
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
                return realize_pair(plus, transposed, lg_tables)
            return jax.jit(body)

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
                partner_is_untransposed=can_fuse_raw_partner, traced_tables=True)
            identity = bool(realize_pair.is_identity)
            raw_p = bool(getattr(realize_pair, "accepts_raw_partner", False))
            kind = ("synthesis" if weights_fn is _tangential_weights
                    else "synthesis." + weights_fn.__name__)
            panel_cache = {}

            def get_kernel(o, static=static, kind=kind, count=count, raw_p=raw_p,
                           realize_pair=realize_pair, panel_cache=panel_cache):
                if o not in panel_cache:
                    panel_cache[o] = _synthesis_program(
                        (static, kind, count, m, width, raw_p) + (() if o == "pair" else (o,)),
                        partial(_make_panel_program, count, realize_pair, raw_p, orientation=o))
                return panel_cache[o]

            panels.append(dict(span=(lo, hi), get_kernel=get_kernel,
                               identity=identity, static=static, count=count,
                               tables=tables,
                               lg_tables_host=realize_pair.lg_tables_host,
                               lg_tables_specs=realize_pair.lg_tables_specs))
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
            def w_kernel(factors_by_panel, poles_by_panel, intervals, load, lg_tables_by_panel, e_ref, t_node):
                pair = None
                for ((lo, hi), kernel), factors, poles2, lg_t in zip(
                        spans, factors_by_panel, poles_by_panel, lg_tables_by_panel):
                    ranges = intervals[lo:hi]
                    if pair is not None:
                        # One panel's temporaries at a time: the next panel's
                        # synthesis waits for the running pair.
                        pair, factors, poles2 = jax.lax.optimization_barrier((pair, factors, poles2))
                    if not chunked:
                        part = kernel(factors, poles2, jnp.clip(ranges, 0, width), e_ref, t_node, lg_t)
                        if pair is None and (lo, hi) == (0, nq):
                            # The one all-parent panel IS the parent pair.
                            pair = part
                        else:
                            base = (_zeros(mesh_xy, (nq, m, m))(),) * 2 if pair is None else pair
                            pair = tuple(b.at[lo:hi].add(v) for b, v in zip(base, part))
                        continue

                    def chunk(j, acc, factors=factors, poles2=poles2, ranges=ranges, lo=lo, hi=hi,
                              kernel=kernel, lg_t=lg_t):
                        selected = jnp.clip(ranges - j*width, 0, width)

                        def add(acc):
                            # Chunk j is read from the counter once, behind a barrier
                            # (the R82 remat hazard, as the window runner's node reads).
                            faces, poles_j, sel_j = jax.lax.optimization_barrier((
                                tuple(jax.lax.dynamic_index_in_dim(f, j, 0, keepdims=False)
                                      for f in factors),
                                jax.lax.dynamic_index_in_dim(poles2, j, 0, keepdims=False),
                                selected))
                            part = kernel(faces, poles_j, sel_j, e_ref, t_node, lg_t)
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

        row_win_hint = schedule.get("row_window")
        subtile_synth_spec = (
            dict(
                header=header, layout=layout, width=int(width), n_chunks=int(n_chunks),
                chunked=bool(chunked), panels=tuple(panels), weights_fn=weights_fn,
                nq=int(nq), m=int(m), factor_specs=factor_specs,
            )
            if (weights_fn is _tangential_weights and not local and kmax > 0)
            else None
        )
        row_synth_spec = (
            dict(subtile_synth_spec, row_window=int(row_win_hint))
            if (subtile_synth_spec is not None and row_win_hint is not None)
            else None
        )
        key = ("scalar-parent", mesh_xy, nq, m, width, n_chunks, ordered, q_wedge.wedge_key(),
               tuple((p["span"], p["count"], p["static"]) for p in panels))
        if row_synth_spec is not None:
            key += ("row_window", int(row_win_hint))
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
                abs_pf, abs_pp = [], []
                lead = (n_chunks,) if chunked else ()
                for panel in panels:
                    cnt_p = panel["span"][1] - panel["span"][0]
                    fx_p = tuple(
                        S((*lead, cnt_p, m, 1, width), jnp.complex128,
                          sharding=(_face_factor_format(mesh_xy, spec)
                                    if layout == "face" and not chunked
                                    else _default_format(
                                        4 + len(lead),
                                        NamedSharding(mesh_xy, P(None, *spec) if chunked else spec))))
                        for spec in factor_specs)
                    abs_pf.append(fx_p)
                    abs_pp.append(S((*lead, cnt_p, width), jnp.float64,
                                    sharding=_default_format(2 + len(lead), rep_sh)))
                abs_pf, abs_pp = tuple(abs_pf), tuple(abs_pp)
            abs_lg_tables = tuple(
                tuple(S(a.shape, a.dtype, sharding=_default_format(a.ndim, NamedSharding(mesh_xy, sp)))
                      for a, sp in zip(panel["lg_tables_host"], panel["lg_tables_specs"]))
                for panel in panels
            )
            abs_syn = WSynthesis(
                w_kernel,
                lambda space, intervals, _pf=abs_pf, _pp=abs_pp, _lg=abs_lg_tables: (
                    _pf, _pp, intervals, branch_load(space), _lg),
                lambda _pf=abs_pf, _pp=abs_pp: (_pf, _pp),
                lambda _result=None: None,
                native_workspace, key, tile_bytes=16 * nq * m * m // int(mesh_xy.size),
                window_intervals=window_intervals)
            abs_syn.q_wedge = q_wedge
            abs_syn.lg_tables = abs_lg_tables
            abs_syn.branch_orientation = branch_orientation
            abs_syn.w_kernel_for = lambda space: _get_w_kernel(branch_orientation(space))
            abs_syn._row_synth = row_synth_spec
            abs_syn._subtile_synth = subtile_synth_spec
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

    panel_lg_tables = tuple(
        tuple(device_put_process_local_cached(a, NamedSharding(mesh_xy, sp))
              for a, sp in zip(panel["lg_tables_host"], panel["lg_tables_specs"]))
        for panel in panels
    )

    def window_operands(space, intervals):
        return (panel_factors, panel_poles, intervals, branch_load(space), panel_lg_tables)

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
    synthesis.lg_tables = panel_lg_tables
    synthesis.branch_orientation = branch_orientation
    synthesis.w_kernel_for = lambda space: _get_w_kernel(branch_orientation(space))
    synthesis._row_synth = row_synth_spec
    synthesis._subtile_synth = subtile_synth_spec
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
                                                layout=layout, stage="w0",
                                                allow_row_window=False)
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

        def _build_static():
            @partial(jax.jit, out_shardings=face)
            def _static(factors, poles, lg_tables, intervals):
                W, Wt, _ = synthesis.w_kernel(factors, poles, intervals, (None, None), lg_tables, 0.0, 0.0)
                plus = plus_at(W, Wt)
                return plus + (transpose_xy(minus_at(W, Wt), mesh_xy) if ordered else plus)
            return _static

        static = _synthesis_program(
            ("tangential_static_wc", synthesis.key, plus_at, minus_at, bool(ordered), mesh_xy),
            _build_static)
        wc = None
        try:
            wc = static(*synthesis.resident_operands(), synthesis.lg_tables, intervals)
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


def tangential_row_window(meta, header, *, mesh_xy, budget=None, cuts=None):
    """Automatic 1D μ-row window ``R < L`` for tangential W(τ) + ``realize_pair``, or ``None``.

    Returns ``None`` (keep the fast full-face 1-GEMM + ``lorrax_lg_project`` path)
    when full-face ``realize_pair`` (``_W_PAIR_TILES * Q * M``) fits within the safe
    envelope ``max(TILE_BYTES, 0.35 * budget)`` (or when no orbit cut splits ``L``);
    otherwise returns the orbit-aligned row window height ``R < L`` so W(τ) synthesis
    and ``realize_pair`` run inside the existing 1D μ-row Sigma scan.
    """
    from runtime.tiles import TILE_BYTES
    from gw.subtile_stream import plan_windows
    rows, cols = _w_extents(meta, None)
    nq = int(header["n_q_irr"])
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    L, nu = rows // px, cols // py
    if nq < 1 or L <= 1:
        return None
    full_pair = _W_PAIR_TILES * nq * (16 * L * nu)
    limit = float(TILE_BYTES) if budget is None else max(float(TILE_BYTES), 0.35 * max(0.0, float(budget)))
    if full_pair <= limit:
        return None
    row_w_bytes = int(math.ceil(_W_PAIR_TILES * 16 * nq * nu))
    cut_fn = cuts if callable(cuts) else (lambda: () if cuts is None else cuts)
    R, windows = plan_windows(L, row_w_bytes, cut_fn)
    return int(R) if len(windows) > 1 and int(R) < L else None


def _tangential_panel_cost(meta, header, b, c, *, mesh_xy, layout="face", extents=None,
                           row_window=None):
    """Price the new buffers of one b-parent x c-column synthesis panel.

    Coordinator ruling12 separates unchanged spatial/ψ/Σ peak regression
    from this three-U admission.  W stays on the parent rows (the Σ kconv call
    unfolds it on its load), so no child W tile is priced.  ``extents``: a
    photon sector's ``(rows, cols)`` (:func:`_w_extents`).  ``row_window``:
    when synthesizing inside the 1D μ-row pass, the window's local row count ``R``
    replaces full-shard height ``rows / px`` for the pair and relaid factor copy.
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
    # the per-group partials, _W_PAIR_TILES parent tiles in all.  Under 1D
    # row-window synthesis, both the pair and the relaid axis factor copy scale
    # with the window height ``row_window`` instead of the full local height.
    eff_rows = rows / px if row_window is None else float(min(int(row_window), rows // px))
    eff_tile = tile if row_window is None else 16 * eff_rows * (cols / py)
    workspace = _W_PAIR_TILES*b*eff_tile + 8*b + 64*b*c
    if layout == "axis":
        faces = axis_faces
        # The GEMM's relaid copy of one axis factor stays live across the
        # window's node loop, beside the pair.
        workspace += 16*b*c*eff_rows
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
                           prefer_axis=True, row_window=None):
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
                                       layout=layout,extents=extents,
                                       row_window=row_window)["workspace_bytes_per_rank"]

    def search(layout):
        best = None
        if sector:
            left = budget - _tangential_resident_bytes(
                meta, header, mesh_xy=mesh_xy, layout=layout, extents=extents)
            return (1, -nq*kmax, nq, kmax) if workspace(nq, kmax, layout) <= left else None
        rows_w = meta.mu_basis.n_packed
        eff_tile = (16 * rows_w * rows_w / (px * py) if row_window is None
                    else 16 * min(int(row_window), rows_w // px) * (rows_w / py))
        for b in range(1,nq+1):
            left = budget - _tangential_resident_bytes(
                meta, header, mesh_xy=mesh_xy, layout=layout)
            # The physical logical-U bound applies to multi-parent panels, even
            # when orbit packing pads the endpoint carrier. Keep b=1 eligible so
            # a padded Gamma-only (nq=1) supercell sizes c=Kmax (1 chunk) instead
            # of falling back to c=multiple.
            if b > 1 and b * eff_tile > unit:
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
                                 linalg=None, extents=None, factors=1,
                                 allow_row_window=True):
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
    row_win = (
        tangential_row_window(
            meta, header, mesh_xy=mesh_xy, budget=budget,
            cuts=lambda: _tangential_lg_cuts(meta, header, (0, nq), mesh_xy=mesh_xy, tables=tables))
        if (not sector and allow_row_window) else None
    )

    layout, best = tangential_panel_route(meta, header, mesh_xy=mesh_xy, layout=layout,
                                          budget=budget, unit=U, extents=extents,
                                          row_window=row_win)
    # Where the replicated columns do not fit, whole parents per rank keep
    # the contraction local and move only W (one tile per node), against the
    # face SUMMA's per-node re-gather of every factor panel. Require at least
    # half the ranks to hold a parent so sparse-q supercells (e.g. nq=1) stay
    # on distributed face GEMMs instead of idling P - 1 GPUs.
    if (layout != "axis" and linalg == "local" and nq >= (px * py) // 2
            and (sector or int(header.get("factor_components", 1)) == 1)):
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
                                        extents=extents,row_window=row_win)
    resident = _tangential_resident_bytes(meta, header, mesh_xy=mesh_xy, layout=layout,
                                           extents=extents)
    projection_bytes = (16*b*rows_w*cols_w/(px*py) if row_win is None
                        else 16*b*min(int(row_win), rows_w // px)*(cols_w / py))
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
                row_window=row_win,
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
                 kconv_tables=None, overlap=False, row_spatial_for=None, uses_face_summa=False,
                 has_slab_args=False):
        self._spatial, self._synthesis = spatial, synthesis
        self._row_spatial_for = row_spatial_for
        self._has_slab_args = bool(has_slab_args)
        self.overlap = bool(overlap)
        self._uses_face_summa = bool(uses_face_summa)
        self._right = (right_yr, right_proj)
        # Mode 7's run-time split-arm scratch (the pass plan's ``scratch``) is outside the
        # compiled figure, so it joins the native workspace of every check.
        from gw.ppm_tau_kernel import sigma_pass_price
        _sp_price = sigma_pass_price(spatial)
        self.price = _sp_price
        native += int((_sp_price or {}).get("scratch", 0))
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
            if self._row_spatial_for is not None and self._has_slab_args:
                subtile_spatial = self._row_spatial_for(orientation)

                def tau(xn, yr, xr, yn, energies, weight, w_operands, e_ref_a, e_ref_b, kconv_tables,
                        slab_windows, col_spec, t, _active):
                    return subtile_spatial(
                        xn, yr, xr, yn, energies, weight, e_ref_a, e_ref_b, t,
                        w_operands, kconv_tables, slab_windows, col_spec)
            elif self._row_spatial_for is not None:
                row_spatial = self._row_spatial_for(orientation)

                def tau(xn, yr, xr, yn, energies, weight, w_operands, e_ref_a, e_ref_b, kconv_tables, t,
                        _active):
                    return row_spatial(xn, yr, xr, yn, energies, weight, e_ref_a, e_ref_b, t,
                                       w_operands, kconv_tables)
            else:
                spatial = self._spatial
                w_kernel = (self._synthesis.w_kernel if orientation == "pair"
                            else self._synthesis.w_kernel_for(space))

                def tau(xn, yr, xr, yn, energies, weight, w_operands, e_ref_a, e_ref_b, kconv_tables, t,
                        _active):
                    interactions = w_kernel(*w_operands, e_ref_b, t)
                    if kconv_tables is None:
                        return spatial(xn, yr, xr, yn, energies, weight, e_ref_a, t, interactions)
                    return spatial(xn, yr, xr, yn, energies, weight, e_ref_a, t, interactions, kconv_tables)
            tau._uses_face_summa = self._uses_face_summa
            # The plans ride along so the ids in the key cannot be reused.
            _SYNTHESIS_TAU[key] = (self._plans, tau)
        return _SYNTHESIS_TAU[key][1]

    def window_arguments(self, xn, xr, energies, weight, e_ref_a, e_ref_b, space, intervals,
                         *, right=None, factors_override=None, slab_windows=None, col_spec=None):
        w_operands = self._synthesis.window_operands(space, intervals)
        if factors_override is not None:
            w_operands = (factors_override, *w_operands[1:])
        tables = self._kconv_tables
        r_yr, r_yn = self._right if right is None else right
        base = (xn, r_yr, xr, r_yn, energies, weight, w_operands,
                e_ref_a, e_ref_b, tables(space) if callable(tables) else tables)
        if self._has_slab_args:
            return (*base, slab_windows, col_spec)
        return base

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
        if getattr(self._meta, "tangential_capacity", None) is not None:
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
def _window_selector_cached(weighted: bool):
    """Unified parent-state selector sharing one executable across bounded and ``(-inf, +inf)`` windows."""
    def select(mask, energy, weight, bounds):
        unbounded = jnp.isneginf(bounds[0]) & jnp.isposinf(bounds[1])
        selector = mask & (unbounded | ((energy > bounds[0]) & (energy <= bounds[1])))
        if not weighted:
            return selector
        return selector.astype(jnp.float64) * jnp.reshape(weight, selector.shape)
    return jax.jit(select)


def _window_selector(weighted, interval=True):
    """Current parent-state selector: exact branch support and ``(lo, hi]``.

    Explicit one-window masks pass ``(-inf, +inf)`` bounds so both bounded and
    unbounded windows share one compiled executable while keeping original
    nonfinite-sentinel semantics. A fractional or signed MP weight is
    multiplied only after the same support/interval selection as the box planner.
    """
    del interval
    return _window_selector_cached(bool(weighted))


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


def _padded_sigma_faces(wfns, sigma_axis):
    """Return ``(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn)`` padded to ``sigma_axis``."""
    psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn, _, _ = parent_sigma_operands(wfns)
    return (psi_coh_xn, psi_coh_yr,
            pad_to_axis(psi_proj_xr, sigma_axis, axis=1),
            pad_to_axis(psi_proj_yn, sigma_axis, axis=3))


@dataclasses.dataclass(frozen=True)
class _SigmaWindowSpec:
    """Shared window geometry, accumulator spec, and defer-finish policy for Sigma sweeps."""
    sigma_axis: object
    brackets: tuple | None
    bracketed: bool
    face_kwargs: dict
    k_unfold_plan: object
    spatial_shape: tuple
    output_sharding: NamedSharding
    rep_sharding: NamedSharding
    defer_finish: bool
    reduce_fn: object
    deferred_reduce: object
    omega_axis: int | None
    omega: np.ndarray | None
    keep: tuple | None
    n_counts: int
    n_matrix: int
    acc_shape: tuple
    tau_capacity: int


def _sigma_window_spec(
    wfns, plan, request, omega_grid_ry, mesh_xy, *,
    brackets=None, matrix_counts=None, scalar_subtile: bool = True, tau_capacity=None,
    defer_ok: bool | None = None,
) -> _SigmaWindowSpec:
    """Single source of truth for Sigma window setup (shared by compile-ahead and sweep)."""
    sigma_axis = sigma_band_axis(int(wfns.slices.nb_sigma), mesh_xy, ansatz="dynamic")
    bracketed = brackets is not None
    if bracketed:
        brackets = tuple((int(lo), None if hi is None else int(hi)) for lo, hi in brackets)
        if not brackets:
            raise ValueError("MPA Sigma band-bracket plan must be nonempty")
    face_kwargs = sigma_face_kernel_kwargs(wfns)
    face_kwargs["face_band_extent"] = sigma_axis.carrier
    k_unfold_plan = wfns.green_parent.plan
    n_parent = int(k_unfold_plan.n_parent)
    spatial_shape = (n_parent, sigma_axis.carrier, sigma_axis.carrier)
    output_sharding = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    rep_sharding = NamedSharding(mesh_xy, P())
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tau_cap = max(max((len(row.window.nodes.t) for row in plan), default=0), int(tau_capacity or 0))
    if matrix_counts is not None and request is None:
        raise ValueError("MPA Sigma matrix_counts (band_extrapolation_checkpoints) "
                         "needs the on-shell sweep")
    if request is None:
        omega = np.asarray(omega_grid_ry, np.float64)
        if omega.ndim != 1 or not omega.size:
            raise ValueError("omega_grid_ry must be a nonempty vector")
        defer_finish = False
        omega_axis = 0
        keep = None
        n_counts = n_matrix = 0
        if bracketed:
            reduce_fn = _band_count_reduce(mesh_xy, len(brackets))
            n_between = max(len(brackets) - 2, 0)
            acc_shape = (
                ((omega.size, *spatial_shape),) * (len(brackets) - n_between),
                ((omega.size, n_parent, sigma_axis.carrier, py),) * n_between,
            )
        else:
            reduce_fn = None
            acc_shape = (omega.size, *spatial_shape)
        deferred_reduce = None
    else:
        if request.parent_ry.shape[1] != n_parent:
            raise ValueError(f"on-shell Sigma: the request holds {request.parent_ry.shape[1]} "
                             f"parent k rows, the k plan {n_parent}")
        omega = None
        omega_axis = None
        n_counts = len(brackets) if bracketed else 1
        keep = None
        if matrix_counts is not None:
            keep = tuple(sorted({int(i) for i in matrix_counts}))
            if not bracketed or not keep or keep[0] < 0 or keep[-1] >= n_counts:
                raise ValueError(
                    f"MPA Sigma matrix_counts {matrix_counts} must index the "
                    f"{n_counts} band counts of a bracketed on-shell sweep")
        n_matrix = len(keep) if keep is not None else (2 if n_counts > 1 else 1)
        from runtime.tiles import TILE_BYTES
        local_win_bytes = 16 * n_parent * (
            2 * n_matrix * sigma_axis.carrier * sigma_axis.carrier
            + n_counts * int(request.n_slot) * sigma_axis.carrier)
        can_defer = scalar_subtile if defer_ok is None else bool(defer_ok)
        defer_finish = (can_defer and px == py and px * py > 1
                        and local_win_bytes <= TILE_BYTES)
        n_br_key = len(brackets) if bracketed else None
        reduce_fn = _on_shell_reduce(mesh_xy, n_br_key, keep)
        deferred_reduce = (_on_shell_local_reduce(n_br_key, keep) if defer_finish else None)
        acc_shape = (
            ((2, *spatial_shape),) * n_matrix,
            ((int(request.n_slot), n_parent, sigma_axis.carrier, py),) * n_counts,
        )
    return _SigmaWindowSpec(
        sigma_axis=sigma_axis, brackets=brackets, bracketed=bracketed,
        face_kwargs=face_kwargs, k_unfold_plan=k_unfold_plan,
        spatial_shape=spatial_shape, output_sharding=output_sharding,
        rep_sharding=rep_sharding, defer_finish=defer_finish,
        reduce_fn=reduce_fn, deferred_reduce=deferred_reduce,
        omega_axis=omega_axis, omega=omega, keep=keep,
        n_counts=n_counts, n_matrix=n_matrix, acc_shape=acc_shape,
        tau_capacity=tau_cap,
    )


def _build_scalar_windowed_synthesis_tau(spec: _SigmaWindowSpec, w_synthesis, prepared, sum_layout,
                                         meta, mesh_xy, *, slab_plan=None):
    """Build fused 1D μ-row or 2D ``SubTile2DGrid`` ``"axis"`` tangential W(τ) + ``realize_pair`` Σ kernel.

    When ``slab_plan is None``, builds the 1D row-window synthesis kernel
    (returning ``None`` when no orbit cut splits the local rows).
    When ``slab_plan`` is a 2D ``SigmaSubTile2DPlan``, builds the unified 2D
    ``(μ_b, ν_c)`` sub-tile ``"axis"`` synthesis kernel sharing ``SubTile2DGrid``'s
    Col-Outer ``c`` / Row-Inner ``b`` loop and ``window_load_2d`` tables with GN-PPM.
    """
    from common.contract_bands import contract_bands_block_reshard
    from common.fft_helpers import (kconv_backend, klead_unfold_scratch_bytes,
                                    make_kconv_klead_unfold, make_kfft_klead_unfold, x_block_rows)
    from distrib_la import gemm_plan
    from gw.greens_function_kernel import (build_G_parents, has_antiunitary_rows,
                                           sigma_kconv_scratch, uses_device_conj_b)
    from gw.ppm_accumulators import window_pairing
    from gw.ppm_tau_kernel import (_compact_bracket_intervals, _finish_brackets,
                                   _sigma_row_bytes, _tau_bracket_phases,
                                   sigma_kconv_tables, sigma_pass_bytes)
    from gw.subtile_stream import (GREEN_ROWS_SPEC, _window_table, is_psi_nmu_sharding, orbit_cuts,
                                   plan_windows, projection_complete, scan_passes,
                                   window_green_rows, window_load, window_load_2d,
                                   window_mun_rows_from_nmu, window_rows, window_tables,
                                   window_tables_2d)
    from .sector_sigma import _zeros

    is_2d = slab_plan is not None
    rs = (getattr(w_synthesis, "_subtile_synth", None) if is_2d
          else getattr(w_synthesis, "_row_synth", None))
    if rs is None:
        return None
    if is_2d:
        sum_layout = "axis"
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    nk = int(np.prod(kgrid))
    _, nb, n_rmu, ns = (int(v) for v in spec.face_kwargs["face_shape"])
    nb_sig = nb if spec.face_kwargs.get("face_band_extent") is None else int(spec.face_kwargs["face_band_extent"])
    n_parent = int(spec.k_unfold_plan.n_parent)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    local_rows, nu = n_rmu // px, n_rmu // py
    g_tables = spec.k_unfold_plan.unfold_load_tables()
    pair = dataclasses.replace(w_synthesis.q_wedge, values=None, load=None, trs_rule="pair_transpose")
    w_tables = pair.load_tables(mesh_xy)
    n_w = int(w_tables.n_parent)
    partner = int(has_antiunitary_rows(spec.k_unfold_plan))
    backend = kconv_backend(mesh_xy, kgrid)
    use_fused_w_plan = (backend == "mathdx")
    b_max = max(p["count"] for p in rs["panels"])
    if is_2d:
        R = int(slab_plan.R)
        S_rows = int(slab_plan.S_rows)
        S_cols = int(slab_plan.S_cols)
        n_passes = int(slab_plan.W_max)
        windows = None
    else:
        S_rows = local_rows
        S_cols = nu
        row_sigma = _sigma_row_bytes(
            nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
            ns=ns, nu=nu, partner=partner, static=False, fused_w=use_fused_w_plan)
        row_w_extra = int(math.ceil(max(0.0, _W_PAIR_TILES - 2.0) * 16 * b_max * nu))
        if rs["layout"] == "axis":
            row_w_extra += 16 * b_max * int(rs["width"])

        def _combined_cuts():
            g_c = set(orbit_cuts(g_tables.lsrc, px, ns))
            w_c = set(orbit_cuts(w_tables.lsrc, px, 1))
            lg_c = set(_tangential_lg_cuts(meta, rs["header"], (0, n_w), mesh_xy=mesh_xy))
            return sorted(g_c & w_c & lg_c)

        R, windows = plan_windows(local_rows, row_sigma + row_w_extra, _combined_cuts,
                                  tile_bytes=rs.get("tile_bytes"))
        if len(windows) <= 1 or int(R) >= local_rows:
            return None
        R = int(R)
        n_passes = len(windows)

    row_w_extra_eff = int(math.ceil(max(0.0, _W_PAIR_TILES - 2.0) * 16 * b_max * S_cols))
    if rs["layout"] == "axis":
        row_w_extra_eff += 16 * b_max * int(rs["width"])
    has_col_subtile = bool(is_2d and S_cols < nu)
    n_right_global = py * S_cols
    w_synthesis.tile_bytes = 16 * n_w * R * S_cols

    selectors = (None,) if spec.brackets is None else tuple(
        (int(lo), None if hi is None else int(hi)) for lo, hi in spec.brackets)
    n_br = len(selectors)
    mult = -1.0 / np.sqrt(float(nk))
    if has_col_subtile:
        tables = window_tables_2d(g_tables, R, S_cols, px, py, ns)
        w_win_tables = window_tables_2d(w_tables, R, S_cols, px, py, 1)
    else:
        tables = window_tables(g_tables, R, px, ns)
        w_win_tables = window_tables(w_tables, R, px, 1)
    use_fused_w = (backend == "mathdx") or (n_br == 1)
    kconv9 = None if use_fused_w else make_kfft_klead_unfold(
        mesh_xy, kgrid, w_win_tables if has_col_subtile else w_tables, norm="ortho")
    g_gemm = gemm_plan(mesh_xy, m=px * R * ns, k=nb, n=n_right_global * ns, nq=n_parent,
                       dtype=jnp.complex128, layout=sum_layout, enable_active_range=True,
                       warmup=False)
    conv = make_kconv_klead_unfold(mesh_xy, kgrid, tables,
                                   store_rows=spec.k_unfold_plan.parent_full_rows,
                                   norm="ortho", mult=mult,
                                   w_tables=(w_win_tables if use_fused_w else None))
    use_conj_right = (sum_layout == "axis" and uses_device_conj_b(mesh_xy))
    in_layout = str(spec.face_kwargs.get("layout", "face") or "face")
    left_face_is_nmu = bool((not is_2d) and sum_layout == "face" and is_psi_nmu_sharding(prepared[0]))
    sizes = dict(nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig, n_rmu=n_rmu, ns=ns,
                 px=px, py=py, partner=partner, static=False)
    price = sigma_pass_bytes(
        **sizes, R=R, passes=n_passes, sum_layout=sum_layout,
        stores_rows_in_kernel=conv.stores_rows_in_kernel, fused_w=use_fused_w,
        conj_on_load=use_conj_right,
        local_rows_override=(S_rows if is_2d else None),
        nu_override=(S_cols if has_col_subtile else None),
        scratch=lambda rows: (
            klead_unfold_scratch_bytes(kgrid, ns, int(rows) * int(S_cols), fused_w=True)
            if (use_fused_w and backend == "mathdx")
            else sigma_kconv_scratch(kgrid=kgrid, ns=ns, rows=rows, n_right=S_cols, mesh=mesh_xy)))
    output_blocks, stored_rows = price.pop("blocks"), price["stored_rows"]
    price["new"] = float(price["new"]) + float(R * row_w_extra_eff)
    price["R"] = int(R)
    price["nu_eff"] = int(S_cols)
    project = contract_bands_block_reshard(
        mesh_xy, channels="none", layout="axis", face_shape=(n_parent, nb, px * R, ns),
        right_face_shape=(n_parent, nb, n_right_global, ns), face_band_extent=nb_sig,
        row_block=None if output_blocks == (None,) else stored_rows)
    finish = project.finish
    defer_finish = bool(spec.defer_finish)
    energy_windows = bool(spec.face_kwargs.get("energy_windows", False))
    partial_spec = NamedSharding(mesh_xy, P(None, ("x", "y")))

    panel_plans = []
    for p in rs["panels"]:
        lo_q, hi_q = p["span"]
        count = int(p["count"])
        w_gemm = gemm_plan(mesh_xy, m=px * R, k=rs["width"], n=n_right_global, nq=count,
                           dtype=np.complex128, layout=rs["layout"],
                           enable_active_range=True, warmup=False)
        if is_2d:
            win_realize = _tangential_subtile_realizer(
                meta, rs["header"], (lo_q, hi_q), mesh_xy=mesh_xy, R=R, S_nu=S_cols,
                tables=p["tables"], traced_tables=True)
        else:
            win_realize = _tangential_row_realizer(
                meta, rs["header"], (lo_q, hi_q), mesh_xy=mesh_xy, R=R,
                tables=p["tables"], traced_tables=True)
        panel_plans.append((lo_q, hi_q, count, w_gemm, win_realize))

    width_k, n_chunks_k, chunked_k = int(rs["width"]), int(rs["n_chunks"]), bool(rs["chunked"])
    w_layout, weights_fn = rs["layout"], rs["weights_fn"]

    def _make_windowed_spatial(orientation):
        def _synth_window(factors_by_panel, poles_by_panel, intervals, lg_tables_list,
                          e_ref_b, t_node, s_full, lo, hi, cs=None, clo=None, chi=None):
            pair_w = None
            for (lo_q, hi_q, count, w_gemm, win_realize), factors, poles2, rr_lg in zip(
                    panel_plans, factors_by_panel, poles_by_panel, lg_tables_list):
                ranges = intervals[lo_q:hi_q]
                if pair_w is not None:
                    pair_w, factors, poles2 = jax.lax.optimization_barrier((pair_w, factors, poles2))
                if not chunked_k:
                    raw_plus, raw_part = synthesize_tangential_row_window(
                        *factors, poles2, jnp.clip(ranges, 0, width_k), e_ref_b, t_node,
                        mesh_xy=mesh_xy, gemm=w_gemm, s=s_full, R=R, layout=w_layout,
                        weights_fn=weights_fn, active_range=True, orientation=orientation)
                else:
                    def _chunk(j, acc, factors=factors, poles2=poles2, ranges=ranges, w_gemm=w_gemm):
                        selected = jnp.clip(ranges - j * width_k, 0, width_k)

                        def _add(acc):
                            faces, poles_j = jax.lax.optimization_barrier((
                                tuple(jax.lax.dynamic_index_in_dim(f, j, 0, keepdims=False)
                                      for f in factors),
                                jax.lax.dynamic_index_in_dim(poles2, j, 0, keepdims=False)))
                            p_plus, p_part = synthesize_tangential_row_window(
                                *faces, poles_j, selected, e_ref_b, t_node,
                                mesh_xy=mesh_xy, gemm=w_gemm, s=s_full, R=R, layout=w_layout,
                                weights_fn=weights_fn, active_range=True, orientation=orientation)
                            return acc[0] + p_plus, acc[1] + p_part
                        return jax.lax.cond(jnp.any(selected[:, 1] > selected[:, 0]),
                                            _add, lambda a: a, acc)

                    raw_plus, raw_part = jax.lax.fori_loop(
                        0, n_chunks_k, _chunk,
                        (_zeros(mesh_xy, (count, px * R, n_right_global))(),) * 2)
                if orientation == "pair" or getattr(win_realize, "is_identity", False):
                    part = (win_realize(raw_plus, raw_part, s_full, lo, hi, cs, clo, chi, rr_lg)
                            if is_2d else win_realize(raw_plus, raw_part, s_full, lo, hi, rr_lg))
                else:
                    part = (raw_plus, raw_part)
                if pair_w is None and (lo_q, hi_q) == (0, n_w):
                    pair_w = part
                else:
                    base = (_zeros(mesh_xy, (n_w, px * R, n_right_global))(),) * 2 if pair_w is None else pair_w
                    pair_w = tuple(b.at[lo_q:hi_q].add(v) for b, v in zip(base, part))
            return pair_w

        def _body(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                  E_A, mask_A, E_ref_A, E_ref_B, t_node, w_operands, kconv_tables,
                  slab_windows=None, col_spec=None):
            factors_by_panel, poles_by_panel, intervals, w_load = w_operands[:4]
            g_load, lg_tables_list = kconv_tables
            if sum_layout == "axis":
                rows_spec = GREEN_ROWS_SPEC
            elif left_face_is_nmu:
                rows_spec = P(None, None, None, "y") if in_layout == "axis" else P(None, "x", None, "y")
            else:
                rows_spec = P(None, None, "x", None) if in_layout == "axis" else P(None, None, "x", "y")
            right_spec = (
                P(None, None, "y") if sum_layout == "axis"
                else (P(None, None, None, "y") if in_layout == "axis" else P(None, "x", None, "y"))
            )
            rows_all = jax.lax.with_sharding_constraint(psi_coh_xn, NamedSharding(mesh_xy, rows_spec))
            g_right = jax.lax.with_sharding_constraint(psi_coh_yr, NamedSharding(mesh_xy, right_spec))
            left_all, right_all = projection_complete(
                psi_proj_xr, psi_proj_yn, mesh_xy, input_layout=in_layout)
            n_live, live_idx, live_lo, live_hi = _compact_bracket_intervals(
                E_A, mask_A, selectors, energy_windows=energy_windows)
            phases_all = _tau_bracket_phases(E_A, mask_A, E_ref_A, t_node)
            accs = jax.lax.with_sharding_constraint(
                jnp.zeros((n_br, px * py * n_parent, nb_sig, nb_sig), jnp.complex128), partial_spec)
            output_bounds = (None if output_blocks == (None,) else _window_table(tuple(
                (b[0], b[0] + (b[3] - 1) * b[2] + b[1]) for b in output_blocks)))

            def _green_window(s_in):
                if sum_layout == "axis":
                    return window_green_rows(rows_all, mesh_xy, s_in, R)
                if left_face_is_nmu:
                    return window_mun_rows_from_nmu(rows_all, mesh_xy, s_in, R, input_layout=in_layout)
                return window_rows(rows_all, mesh_xy, s_in, R, axis=2, spec=rows_spec)

            def _one_pass(accs, Wp, Wtp, g_rows, left_w, w_pass, g_pass, rows_live):
                w_prep = None if use_fused_w else kconv9(Wp, Wtp, w_pass, live=rows_live)
                faces = (left_w, right_all)

                def _call_conv(G_in, Gt_in, *, conj_partner, block_rows=None, live_in=None):
                    if use_fused_w:
                        return conv(G_in, Gt_in, Wp, Wt=Wtp, conj_partner=conj_partner,
                                    rows=block_rows, load=g_pass, w_load=w_pass, live=live_in)
                    return conv(G_in, Gt_in, w_prep, conj_partner=conj_partner,
                                rows=block_rows, load=g_pass, live=live_in)

                def _eval_bracket(acc, bounds_b):
                    G = build_G_parents(
                        g_rows, g_right if sum_layout == "face" else None,
                        phases=phases_all, layout=sum_layout, gemm=g_gemm,
                        k_unfold_plan=spec.k_unfold_plan, real_weights=False,
                        band_range=bounds_b, right=g_right if sum_layout == "axis" else None,
                        conj_right=use_conj_right)
                    if output_blocks == (None,):
                        sigma = _call_conv(G.G, G.transpose, conj_partner=G.conj_partner,
                                           live_in=rows_live)
                        return project.accumulate(faces, sigma, acc=acc)

                    out_idx_tbl = jax.lax.optimization_barrier(
                        jnp.arange(len(output_blocks), dtype=jnp.int32))

                    def _obody(total, j):
                        total, j, bounds = jax.lax.optimization_barrier((
                            total, j, jax.lax.dynamic_index_in_dim(
                                output_bounds, j, 0, keepdims=False)))
                        lo_b = jnp.maximum(bounds[0], rows_live[0])
                        live_r = jnp.stack((lo_b, jnp.maximum(lo_b, jnp.minimum(bounds[1], rows_live[1]))))

                        def _blk(total, block_rows):
                            source_rows = jnp.asarray(x_block_rows(block_rows))
                            stored_live = jnp.stack((jnp.sum(source_rows < live_r[0]),
                                                     jnp.sum(source_rows < live_r[1]))).astype(jnp.int32)
                            sigma = _call_conv(G.G, G.transpose, conj_partner=G.conj_partner,
                                               block_rows=block_rows, live_in=stored_live)
                            return project.accumulate(faces, sigma, rows=block_rows, acc=total)
                        branches = tuple(partial(_blk, block_rows=blk) for blk in output_blocks)
                        return jax.lax.switch(j, branches, total), None
                    return jax.lax.scan(_obody, acc, out_idx_tbl, unroll=1)[0]

                if n_br == 1:
                    bounds_0 = (live_lo[0], live_hi[0])
                    if spec.brackets is None:
                        return _eval_bracket(accs, bounds_0)
                    return jax.lax.cond(
                        n_live > 0, lambda a: _eval_bracket(a, bounds_0), lambda a: a, accs)

                def _bracket_step(j, accs_cur):
                    b_id, lo_b, hi_b = jax.lax.optimization_barrier((
                        jax.lax.dynamic_index_in_dim(live_idx, j, axis=0, keepdims=False),
                        jax.lax.dynamic_index_in_dim(live_lo, j, axis=0, keepdims=False),
                        jax.lax.dynamic_index_in_dim(live_hi, j, axis=0, keepdims=False),
                    ))
                    acc_b = jax.lax.with_sharding_constraint(
                        jax.lax.dynamic_slice_in_dim(accs_cur, b_id, 1, axis=0), partial_spec)
                    acc_b = _eval_bracket(acc_b, (lo_b, hi_b))
                    return jax.lax.with_sharding_constraint(
                        jax.lax.dynamic_update_slice_in_dim(accs_cur, acc_b, b_id, axis=0),
                        partial_spec)

                return jax.lax.fori_loop(0, n_live, _bracket_step, accs)

            if is_2d:
                cs, clo, chi = col_spec[0], col_spec[1], col_spec[2]

                def _slab_step(accs_cur, row_spec):
                    s_full, s_rel, lo, hi = jax.lax.optimization_barrier(
                        (row_spec[0], row_spec[1], row_spec[2], row_spec[3]))

                    def _do_pass(a):
                        Wp, Wtp = _synth_window(
                            factors_by_panel, poles_by_panel, intervals, lg_tables_list,
                            E_ref_B, t_node, s_full, lo, hi, cs, clo, chi)
                        if has_col_subtile:
                            w_pass = window_load_2d(
                                w_load, mesh_xy, s_full, lo, hi, R, cs, clo, chi, S_cols, 1)
                            g_pass = window_load_2d(
                                g_load, mesh_xy, s_full, lo, hi, R, cs, clo, chi, S_cols, ns)
                        else:
                            w_pass = window_load(w_load, mesh_xy, s_full, lo, hi, R)
                            g_pass = window_load(g_load, mesh_xy, s_full, lo, hi, R, ns)
                        return _one_pass(
                            a, Wp, Wtp,
                            _green_window(s_rel),
                            jnp.conj(window_rows(left_all, mesh_xy, s_rel, R, axis=3, live=(lo, hi))),
                            w_pass,
                            g_pass,
                            jnp.stack([lo, hi]).astype(jnp.int32),
                        )

                    return jax.lax.cond(hi > lo, _do_pass, lambda a: a, accs_cur), None

                accs, _ = jax.lax.scan(_slab_step, accs, slab_windows, unroll=1)
            else:
                def _step(s, lo, hi, accs):
                    Wp, Wtp = _synth_window(
                        factors_by_panel, poles_by_panel, intervals, lg_tables_list,
                        E_ref_B, t_node, s, lo, hi)
                    return _one_pass(accs, Wp, Wtp, _green_window(s),
                                     jnp.conj(window_rows(left_all, mesh_xy, s, R, axis=3, live=(lo, hi))),
                                     window_load(w_load, mesh_xy, s, lo, hi, R),
                                     window_load(g_load, mesh_xy, s, lo, hi, R, ns),
                                     jnp.stack([lo, hi]).astype(jnp.int32))

                accs = scan_passes(windows, _step, accs)

            if defer_finish:
                if spec.brackets is None:
                    return jax.lax.with_sharding_constraint(
                        accs[0], NamedSharding(mesh_xy, P(("x", "y"), None, None)))
                return jax.lax.with_sharding_constraint(
                    accs, NamedSharding(mesh_xy, P(None, ("x", "y"), None, None)))
            if spec.brackets is None:
                return finish(accs)
            return _finish_brackets(finish, accs, n_live, live_idx, n_br, n_parent, nb_sig, mesh_xy)

        if is_2d:
            @jax.jit
            def _kernel(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                        E_A, mask_A, E_ref_A, E_ref_B, t_node, w_operands, kconv_tables,
                        slab_windows, col_spec):
                return _body(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                             E_A, mask_A, E_ref_A, E_ref_B, t_node, w_operands, kconv_tables,
                             slab_windows=slab_windows, col_spec=col_spec)
        else:
            @jax.jit
            def _kernel(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                        E_A, mask_A, E_ref_A, E_ref_B, t_node, w_operands, kconv_tables):
                return _body(psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn,
                             E_A, mask_A, E_ref_A, E_ref_B, t_node, w_operands, kconv_tables)

        _kernel.price = price
        return _kernel

    orient_cache: dict = {}

    def _windowed_spatial_for(orientation):
        if orientation not in orient_cache:
            orient_cache[orientation] = _make_windowed_spatial(orientation)
        return orient_cache[orientation]

    primary = _windowed_spatial_for("pair")
    if is_2d:
        spatial_key = (
            "scalar-parent-subtile-2d-synth", mesh_xy, kgrid, spec.brackets, "axis",
            bool(spec.defer_finish), w_synthesis.q_wedge.wedge_key(), slab_plan.spec,
            tuple(sorted(spec.face_kwargs.items(), key=lambda kv: kv[0])))
        log.debug(
            f"Sigma tangential 2D sub-tile axis synthesis: "
            f"{slab_plan.n_row_slabs}x{slab_plan.n_col_slabs} "
            f"(S={S_rows}x{S_cols}, R={R}, W_max={n_passes})")
    else:
        spatial_key = (
            "scalar-parent-row-synth", mesh_xy, kgrid, spec.brackets, sum_layout, in_layout,
            bool(left_face_is_nmu), bool(spec.defer_finish), w_synthesis.q_wedge.wedge_key(),
            R, n_passes, tuple(sorted(spec.face_kwargs.items(), key=lambda kv: kv[0])))
        log.debug(f"Sigma tangential 1D row synthesis: {n_passes} row pass(es) of {R}/{local_rows} rows")
    placed_lg_tables = tuple(
        tuple(device_put_process_local_cached(a, NamedSharding(mesh_xy, sp))
              for a, sp in zip(rr.lg_tables_host, rr.lg_tables_specs))
        for _, _, _, _, rr in panel_plans
    )
    return SynthesisTau(
        primary, w_synthesis, prepared[1], prepared[3], w_synthesis.native,
        "sigma.synthesis.window", meta, spatial_key, (spec.k_unfold_plan,),
        kconv_tables=(sigma_kconv_tables(mesh_xy, spec.k_unfold_plan), placed_lg_tables),
        overlap=(False if is_2d else window_pairing(mesh_xy)),
        row_spatial_for=_windowed_spatial_for,
        uses_face_summa=((w_layout == "face") if is_2d else (sum_layout == "face" or w_layout == "face")),
        has_slab_args=is_2d)


def _build_scalar_row_synthesis_tau(spec: _SigmaWindowSpec, w_synthesis, prepared, sum_layout, meta, mesh_xy):
    """Build fused 1D μ-row W(τ) synthesis + ``realize_pair`` inside the Σ row scan."""
    return _build_scalar_windowed_synthesis_tau(
        spec, w_synthesis, prepared, sum_layout, meta, mesh_xy, slab_plan=None)


def _build_scalar_subtile_2d_synthesis_tau(spec: _SigmaWindowSpec, w_synthesis, prepared, slab_plan, meta, mesh_xy):
    """Build unified 2D ``SubTile2DGrid`` ``"axis"`` tangential W(τ) + ``realize_pair`` Σ kernel."""
    return _build_scalar_windowed_synthesis_tau(
        spec, w_synthesis, prepared, "axis", meta, mesh_xy, slab_plan=slab_plan)


def _build_scalar_synthesis_tau(spec: _SigmaWindowSpec, w_synthesis, prepared, sum_layout, meta, mesh_xy):
    """Build the scalar parent-k :class:`SynthesisTau` (shared by compile-ahead and sweep)."""
    row_tau = _build_scalar_row_synthesis_tau(spec, w_synthesis, prepared, sum_layout, meta, mesh_xy)
    if row_tau is not None:
        return row_tau
    from gw.ppm_accumulators import window_pairing
    from gw.ppm_tau_kernel import sigma_kconv_tables, sigma_pass_price
    from gw.subtile_stream import is_psi_nmu_sharding
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    sigma_kij = _get_sigma_kij_kernel(
        mesh_xy=mesh_xy, kgrid=kgrid, brackets=spec.brackets,
        q_wedge=w_synthesis.q_wedge, sum_layout=sum_layout,
        defer_finish=spec.defer_finish, **spec.face_kwargs)
    left_face_is_nmu = bool(sum_layout == "face" and is_psi_nmu_sharding(prepared[0]))
    if sum_layout == "face" and hasattr(sigma_kij, "for_left_nmu"):
        sigma_kij_fn = sigma_kij.for_left_nmu(left_face_is_nmu)
    else:
        sigma_kij_fn = sigma_kij

    def scalar_spatial(xn, yr, xr, yn, energies, weight, e_ref, t, interactions,
                       g_load, sigma_kij=sigma_kij_fn):
        return sigma_kij(xn, yr, xr, yn, energies, weight, e_ref, t, *interactions, g_load)
    scalar_spatial.price = sigma_pass_price(sigma_kij)
    spatial_key = (
        "scalar-parent", mesh_xy, kgrid, spec.brackets, sum_layout,
        bool(left_face_is_nmu), bool(spec.defer_finish), w_synthesis.q_wedge.wedge_key(),
        tuple(sorted(spec.face_kwargs.items(), key=lambda kv: kv[0])))
    return SynthesisTau(
        scalar_spatial, w_synthesis, prepared[1], prepared[3], w_synthesis.native,
        "sigma.synthesis.window", meta, spatial_key, (spec.k_unfold_plan,),
        kconv_tables=sigma_kconv_tables(mesh_xy, spec.k_unfold_plan),
        overlap=window_pairing(mesh_xy),
        uses_face_summa=(sum_layout == "face" or getattr(w_synthesis, "layout", None) == "face"))


def _unique_synthesis_branches(kernel, plan, lead_space, args_for_space):
    """Return deduplicated ``(window_kernel, args)`` pairs across ``plan`` from ``lead_space``."""
    unique, seen = [], []
    for space in [lead_space] + sorted({r.space for r in plan} - {lead_space}):
        k = kernel.window_kernel(space)
        if not any(k is s for s in seen):
            seen.append(k)
            unique.append((k, args_for_space(space)))
    return unique


def _compile_synthesis_with_overlap(kernel, compile_all):
    """Compile all unique branch window programs, disabling overlap if memory does not fit."""
    compiled = compile_all(kernel.overlap)
    if (kernel.overlap and not getattr(kernel, "_overlap_verified", False)
            and not all(kernel.fits(c) for c in compiled)):
        kernel.overlap = False
        compiled = compile_all(False)
    kernel._overlap_verified = True
    return compiled


@lru_cache(maxsize=4)
def _slice_1pq_4d_program():
    """Cached single-device slicer extracting ``arr[p_idx, q_idx:q_idx+1]`` from 4D shard."""
    @jax.jit
    def _slice_1pq(a, p_idx, q_idx):
        p_sl = jax.lax.dynamic_slice_in_dim(a, p_idx, 1, axis=0)[0]
        return jax.lax.dynamic_slice_in_dim(p_sl, q_idx, 1, axis=0)
    return _slice_1pq


@lru_cache(maxsize=16)
def _concat_p_axis_4d_program(mesh_xy):
    """Cached multi-pole concat along axis 0 on ``P(None, None, 'x', 'y')``."""
    sh_4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))

    @partial(jax.jit, out_shardings=sh_4d)
    def _cat(parts):
        return jnp.concatenate(parts, axis=0)

    return _cat


class _SpilledPole4DSubtileSource:
    """Host-backed 2D sub-tile reader for resident 4D ``(n_p, n_q, mu, nu)`` poles.

    Spills each 4D pole field 1 ``(p, q)`` slice at a time into ``QHostSpill``
    and optionally deletes the resident GPU buffer immediately so ``pole_bytes``
    never overlaps ``poles_act`` + sub-tile ``psi`` banks on GPU HBM.
    Non-4D fields (e.g. scalar MPA ``Omega``) pass through unchanged.
    """

    def __init__(self, Omega, B, B_odd, mesh_xy, *, delete: bool = False):
        self.mesh_xy = mesh_xy
        self._om_spills, self._om_passthrough = self._spill_field(Omega, delete=delete)
        self._b_spills, self._b_passthrough = self._spill_field(B, delete=delete)
        self._d_spills, self._d_passthrough = self._spill_field(B_odd, delete=delete)

    @classmethod
    def from_host_pole_source_packed(cls, host_pole_source, mu_basis, mesh_xy, *, consume: bool = False):
        """Pack a 1-pole ``QHostSpill`` ``host_pole_source`` 1-q at a time into packed ``QHostSpill``s.

        Avoids materializing full ``(1, Q, mu, mu)`` on GPU during ``_pack_pole_fields`` (SF-A).
        """
        from common.collectives import (
            allocate_q_disk_spill,
            allocate_q_host_spill,
            is_disk_spill,
            is_q_spill,
            release_host_spill,
            release_q_slice,
            slice_host_spill,
            write_q_host_slice,
        )

        inst = cls.__new__(cls)
        inst.mesh_xy = mesh_xy
        sh_4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        sh_3d = NamedSharding(mesh_xy, P(None, "x", "y"))
        mu_can = int(mu_basis.n_canonical)
        n_pk = int(mu_basis.n_packed)

        if getattr(host_pole_source, "disk_backed", False):
            # P1-1: never materialize full host QHostSpills or drop poles p >= 1 on DiskPoleSource!
            return host_pole_source.pack_to_disk(mu_basis, consume=bool(consume))

        def _pack_1q_spill(spill, *, is_omega: bool):
            if spill is None:
                return None, None
            if not is_q_spill(spill):
                return None, spill
            nq = int(spill.shape[0])
            dt = np.dtype(spill.dtype)
            should_pack = (not is_omega) or (len(spill.shape) >= 3 and tuple(int(v) for v in spill.shape[-2:]) == (mu_can, mu_can))
            out_shape = (nq, n_pk, n_pk) if should_pack else tuple(int(v) for v in spill.shape)
            out_sh = sh_3d if should_pack else spill.sharding
            if is_disk_spill(spill):
                out_spill = allocate_q_disk_spill(
                    out_shape, dt, out_sh,
                    tag=("mpa_om_pack" if is_omega else "mpa_b_pack"),
                )
            else:
                out_spill = allocate_q_host_spill(out_shape, dt, out_sh)
            try:
                for q in range(nq):
                    sl = slice_host_spill(spill, q, q + 1)
                    packed_q = None
                    try:
                        packed_q = mu_basis.pack_operator(sl, consume=True) if should_pack else sl
                        write_q_host_slice(out_spill, q, packed_q, delete=True)
                    finally:
                        for _a in (packed_q, sl):
                            if isinstance(_a, jax.Array) and not _a.is_deleted():
                                _a.delete()
                    if consume:
                        release_q_slice(spill, q, q + 1)
                if is_disk_spill(out_spill):
                    out_spill.flush(agree=True)
                if consume and is_disk_spill(spill):
                    release_host_spill(spill)
            except BaseException:
                release_host_spill(out_spill)
                raise
            return (sh_4d, [out_spill]), None

        inst._om_spills, inst._om_passthrough = _pack_1q_spill(host_pole_source.Omega, is_omega=True)
        inst._b_spills, inst._b_passthrough = _pack_1q_spill(host_pole_source.B, is_omega=False)
        inst._d_spills, inst._d_passthrough = _pack_1q_spill(host_pole_source.B_odd, is_omega=False)
        return inst

    def _spill_field(self, arr, *, delete: bool):
        if arr is None or int(arr.ndim) != 4:
            return None, arr
        from common.collectives import (
            QHostSpill,
            allocate_q_host_spill,
            write_q_host_slice,
        )

        n_p, n_q, n_mu, n_nu = (int(s) for s in arr.shape)
        sh_4d = arr.sharding
        sh_3d = NamedSharding(self.mesh_xy, P(None, "x", "y"))
        dt = np.dtype(arr.dtype)
        shards = arr.addressable_shards
        slice_1pq = _slice_1pq_4d_program()
        spills: list[QHostSpill] = []
        for p in range(n_p):
            spill = allocate_q_host_spill((n_q, n_mu, n_nu), dt, sh_3d)
            p_i = np.int32(p)
            for q in range(n_q):
                q_i = np.int32(q)
                local_subs = []
                pq_arr = None
                try:
                    for sh in shards:
                        local_subs.append(slice_1pq(sh.data, p_i, q_i))
                    pq_arr = jax.make_array_from_single_device_arrays(
                        (1, n_mu, n_nu), sh_3d, local_subs,
                    )
                    write_q_host_slice(spill, q, pq_arr, delete=True)
                finally:
                    if isinstance(pq_arr, jax.Array) and not pq_arr.is_deleted():
                        pq_arr.delete()
                    for sub in local_subs:
                        if isinstance(sub, jax.Array) and not sub.is_deleted():
                            sub.delete()
            spills.append(spill)
        if delete and not arr.is_deleted():
            arr.delete()
        return (sh_4d, spills), None

    def _read_field(self, bundle, passthrough, rs: int, S_mu: int, cs: int, S_nu: int, *,
                    consume: bool):
        if bundle is None:
            return passthrough
        sh_4d, spills = bundle
        if len(spills) == 1:
            return _q_host_spill_subtile_2d(
                spills[0], rs, S_mu, cs, S_nu, sh_4d, consume=bool(consume))
        parts = []
        try:
            for sp in spills:
                parts.append(
                    _q_host_spill_subtile_2d(
                        sp, rs, S_mu, cs, S_nu, sh_4d, consume=bool(consume))
                )
            return _concat_p_axis_4d_program(self.mesh_xy)(tuple(parts))
        finally:
            for pt in parts:
                if isinstance(pt, jax.Array) and not pt.is_deleted():
                    pt.delete()

    def read_subtile_2d(self, rs: int, S_mu: int, cs: int, S_nu: int, *,
                        include_odd: bool = True, consume: bool = False):
        om_s = b_s = d_s = None
        try:
            om_s = self._read_field(
                self._om_spills, self._om_passthrough, rs, S_mu, cs, S_nu, consume=consume)
            b_s = self._read_field(
                self._b_spills, self._b_passthrough, rs, S_mu, cs, S_nu, consume=consume)
            d_s = (
                self._read_field(
                    self._d_spills, self._d_passthrough, rs, S_mu, cs, S_nu, consume=consume)
                if include_odd else None
            )
            return om_s, b_s, d_s
        except BaseException:
            for arr, pt in (
                (d_s, self._d_passthrough),
                (b_s, self._b_passthrough),
                (om_s, self._om_passthrough),
            ):
                if isinstance(arr, jax.Array) and arr is not pt and not arr.is_deleted():
                    arr.delete()
            raise

    def release(self) -> None:
        from common import collectives as _coll
        for attr in ("_om_spills", "_b_spills", "_d_spills"):
            bundle = getattr(self, attr, None)
            if bundle is not None:
                for sp in bundle[1]:
                    _coll.release_host_spill(sp)
            setattr(self, attr, None)


def _q_host_spill_row_slab(
    spill,
    slab_start: int,
    slab_rows: int,
    sharding_4d,
    *,
    consume: bool = False,
) -> jax.Array:
    """Stream local rows ``[slab_start, slab_start + slab_rows)`` from a 3D QHostSpill into 4D."""
    from common.collectives import stream_q_host_row_slab_4d

    return stream_q_host_row_slab_4d(
        spill, slab_start, slab_rows, sharding_4d, consume=bool(consume))


def _q_host_spill_subtile_2d(
    spill,
    rs: int,
    S_mu: int,
    cs: int,
    S_nu: int,
    sharding_4d,
    *,
    consume: bool = False,
) -> jax.Array:
    """Stream local 2D sub-tile ``[rs:rs+S_mu, cs:cs+S_nu]`` from a 3D QHostSpill into 4D."""
    from common.collectives import stream_q_host_subtile_4d

    return stream_q_host_subtile_4d(
        spill, rs, S_mu, cs, S_nu, sharding_4d, consume=bool(consume))


@lru_cache(maxsize=32)
def _slice_pole_4d_subtile_program(mesh_xy, S_mu: int, S_nu: int):
    """Cached ``shard_map`` 2D local slicer for resident 4D ``(n_p, n_q, mu, nu)`` pole tensors."""
    sm, sn = int(S_mu), int(S_nu)
    spec = P(None, None, "x", "y")

    @jax.jit
    def _slice(arr, rs, cs):
        def _local(a, r0, c0):
            r_sl = jax.lax.dynamic_slice_in_dim(a, r0, sm, axis=2)
            return jax.lax.dynamic_slice_in_dim(r_sl, c0, sn, axis=3)
        return jax.shard_map(
            _local, mesh=mesh_xy, in_specs=(spec, P(), P()), out_specs=spec,
            check_vma=False,
        )(arr, rs, cs)

    return _slice


def _slice_pole_4d_subtile(arr, rs: int, S_mu: int, cs: int, S_nu: int, mesh_xy):
    """Slice ``[rs:rs+S_mu, cs:cs+S_nu]`` locally on device for 4D pole arrays (pass through non-4D)."""
    if arr is None or int(arr.ndim) != 4:
        return arr
    small = NamedSharding(mesh_xy, P())
    rs_d = device_put_process_local_cached(np.int32(rs), small)
    cs_d = device_put_process_local_cached(np.int32(cs), small)
    return _slice_pole_4d_subtile_program(mesh_xy, int(S_mu), int(S_nu))(arr, rs_d, cs_d)


def _sigma_face_panel_count(*, n_parent: int, nb: int, n_rmu: int, ns: int, R: int, mesh_xy) -> int:
    """Compute the exact SUMMA panel count for a ``face``-layout Sigma Green build."""
    from gw.greens_function_kernel import green_panel_bytes
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    nu = max(1, int(n_rmu) // py)
    tile_b = green_panel_bytes(
        n_rows=int(n_parent), m=px * int(R) * int(ns), n=int(n_rmu) * int(ns), mesh=mesh_xy)
    per_col = max(1, 16 * int(n_parent) * (int(R) * int(ns) + nu * int(ns)))
    max_panel_k = max(1, int(nb) // max(1, px))
    panel_k = max(1, min(max_panel_k, int(tile_b) // per_col))
    return max(1, int(math.ceil(int(nb) / panel_k)))


def _prepare_batch_window_meta(plan, batch, k_unfold_plan, small):
    """Hoist per-window invariant host/device metadata ONCE outside the ``(c, b)`` slab loop."""
    prepared = []
    for row in plan:
        selected = _batch_rows(row, batch)
        if selected is None:
            continue
        win = row.window
        weight = getattr(row, "band_weight", None)
        pole_indices_np, bounds_np, phase_real_np, active_count_np = selected
        active_count = device_put_process_local_cached(active_count_np, small)
        e_ref_a = device_put_process_local_cached(np.float64(win.E_ref_A), small)
        e_ref_b = device_put_process_local_cached(np.float64(win.E_ref_B), small)
        interval = win.E_min is not None or win.E_max is not None
        if (not isinstance(row.E_A, jax.Array)
                and not isinstance(win.mask_A, jax.Array)
                and not isinstance(weight, jax.Array)):
            e_par = np.asarray(k_unfold_plan.parent_rows(row.E_A))
            m_par = np.asarray(k_unfold_plan.parent_rows(win.mask_A), dtype=bool)
            E_A_call = device_put_process_local_cached(e_par, small)
            if interval:
                lo_b = -np.inf if win.E_min is None else float(win.E_min)
                hi_b = np.inf if win.E_max is None else float(win.E_max)
                sel_np = m_par & (e_par > lo_b) & (e_par <= hi_b)
            else:
                sel_np = m_par
            if weight is not None:
                w_par = np.asarray(
                    k_unfold_plan.parent_rows(weight), dtype=np.float64
                ).reshape(sel_np.shape)
                sel_np = sel_np.astype(np.float64) * w_par
            selector = device_put_process_local(sel_np, small)
        else:
            E_A_call, support, parent_weight = _window_parent_inputs(row, k_unfold_plan, small)
            state_bounds = device_put_process_local_cached(np.asarray((
                -np.inf if win.E_min is None else win.E_min,
                np.inf if win.E_max is None else win.E_max)), small)
            selector = _window_selector(weight is not None, interval)(
                support, E_A_call, parent_weight, state_bounds)
        pole_indices, bounds, phase_real = (
            device_put_process_local(x, small)
            for x in (pole_indices_np, bounds_np, phase_real_np)
        )
        t_nodes = np.asarray(jax.device_get(win.nodes.t), np.complex128)
        alpha_nodes = np.asarray(jax.device_get(win.nodes.alpha), np.complex128)
        prepared.append((
            row, pole_indices, bounds, phase_real, active_count,
            e_ref_a, e_ref_b, E_A_call, selector, t_nodes, alpha_nodes,
        ))
    return prepared


def _prepare_synth_window_meta(plan, k_unfold_plan, small):
    """Hoist per-window ``(E_A_call, selector)`` once outside the 2D ``(c, b)`` slab loop."""
    prepared = []
    for row in plan:
        win = row.window
        weight = getattr(row, "band_weight", None)
        interval = win.E_min is not None or win.E_max is not None
        if (not isinstance(row.E_A, jax.Array)
                and not isinstance(win.mask_A, jax.Array)
                and not isinstance(weight, jax.Array)):
            e_par = np.asarray(k_unfold_plan.parent_rows(row.E_A))
            m_par = np.asarray(k_unfold_plan.parent_rows(win.mask_A), dtype=bool)
            E_A_call = device_put_process_local_cached(e_par, small)
            if interval:
                lo_b = -np.inf if win.E_min is None else float(win.E_min)
                hi_b = np.inf if win.E_max is None else float(win.E_max)
                sel_np = m_par & (e_par > lo_b) & (e_par <= hi_b)
            else:
                sel_np = m_par
            if weight is not None:
                w_par = np.asarray(
                    k_unfold_plan.parent_rows(weight), dtype=np.float64
                ).reshape(sel_np.shape)
                sel_np = sel_np.astype(np.float64) * w_par
            selector = device_put_process_local(sel_np, small)
        else:
            E_A_call, support, parent_weight = _window_parent_inputs(row, k_unfold_plan, small)
            state_bounds = device_put_process_local_cached(np.asarray((
                -np.inf if win.E_min is None else win.E_min,
                np.inf if win.E_max is None else win.E_max)), small)
            selector = _window_selector(weight is not None, interval)(
                support, E_A_call, parent_weight, state_bounds)
        prepared.append((row, E_A_call, selector))
    return prepared


def _merge_pole_summary(dst: dict, src: dict) -> dict:
    """Exact elementwise merge of per-q ``summarize_sigma_poles`` extrema dicts."""
    out = dict(dst)
    for key, val in src.items():
        if val is None:
            out.setdefault(key, None)
            continue
        prev = out.get(key)
        if prev is None:
            out[key] = val
        else:
            out[key] = (
                min(float(prev[0]), float(val[0])),
                max(float(prev[1]), float(val[1])),
                min(float(prev[2]), float(val[2])),
                max(float(prev[3]), float(val[3])),
            )
    return out


def choose_sigma_pole_slabs(
    *,
    mesh_xy,
    kgrid,
    k_unfold_plan,
    q_wedge,
    face_shape,
    face_band_extent,
    n_q_pole: int,
    n_p_batch: int,
    has_odd: bool,
    omega_is_complex: bool,
    F_bytes: float,
    budget_bytes: float | None = None,
    live_room_bytes: float | None = None,
    poles_on_host: bool = False,
    poles_can_spill: bool = True,
    is_tangential_synth: bool = False,
    tangential_has_row_window: bool = False,
    tangential_row_w_extra_col: float = 0.0,
    tangential_row_w_extra_const: float = 0.0,
    extra_row_cuts_fn=None,
    extra_col_cuts_fn=None,
    _force_pole_slabs: int | None = None,
    _force_subtile_2d: tuple[int, int] | None = None,
):
    """Choose an automatic 2D ``(μ_b, ν_c)`` sub-tile ``"axis"`` or 1D ``"face"`` pole-slab plan for Sigma.

    3-step zero-knob cascade on GPU (when both row and column orbit tables exist):
      1. If ``1×1`` resident ``"axis"`` (``conj_b=True``) + full poles (or
         tangential W-synthesis work) fits ``room_before_poles``, return
         ``None`` (``1×1`` resident ``"axis"``).
      2. Search ``(N_mu, N_nu)`` with ``1 <= N_nu <= N_mu`` minimizing
         ``(N_mu * N_nu, N_nu, N_mu)`` such that
         ``psi_left(S_mu) + psi_right(S_nu) + proj(S_mu, S_nu) + poles(S_mu, S_nu) + pass_tile(R(S_nu)) <= 0.90 * room_before_poles``,
         then verify the actual orbit-aligned partition against ``room_before_poles``.
      3. If even max orbit-aligned ``(N_mu, N_nu)`` cannot fit (e.g. indivisible
         cubic orbit floor or ``len(col_cuts) == 0`` with huge ``N_b``), fall
         back cleanly to ``"face"`` (with 1D ``K`` row-slabs for pole stores,
         or 1D ``row_window`` for tangential synthesis).

    Hard CPU guard: on CPU (``mesh_platform(mesh_xy) == 'cpu'``), ALWAYS returns
    ``None`` unless internal test-only ``_force_pole_slabs`` or ``_force_subtile_2d``
    is explicitly passed.
    """
    from distrib_la import mesh_platform
    from common.fft_helpers import kconv_backend, klead_unfold_scratch_bytes
    from gw.greens_function_kernel import has_antiunitary_rows, sigma_kconv_scratch
    from gw.ppm_tau_kernel import (
        SigmaSubTile2DPlan, _sigma_row_bytes,
        plan_sigma_pole_slabs, plan_sigma_subtile_2d, sigma_pass_bytes, sigma_row_plan,
    )
    from gw.subtile_stream import SubTile2DGrid, build_subtile_2d_grid, orbit_cuts, plan_windows
    from common.gpu_utils import device_budget_bytes

    platform = str(mesh_platform(mesh_xy)).upper()
    if _force_subtile_2d is None and _force_pole_slabs is None and platform == "CPU":
        return None

    kgrid_t = tuple(int(v) for v in kgrid)
    nk = int(np.prod(kgrid_t))
    _, nb, n_rmu, ns = (int(v) for v in face_shape)
    nb_sig = nb if face_band_extent is None else int(face_band_extent)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    local_rows = max(1, n_rmu // px)
    local_cols = max(1, n_rmu // py)

    if _force_pole_slabs is not None and _force_subtile_2d is None:
        target_k = min(local_rows, int(_force_pole_slabs))
        if is_tangential_synth or local_rows < 2 or target_k <= 1:
            return None
        return plan_sigma_pole_slabs(
            k_unfold_plan=k_unfold_plan,
            q_wedge=q_wedge,
            face_shape=face_shape,
            face_band_extent=face_band_extent,
            mesh_xy=mesh_xy,
            kgrid=kgrid,
            target_slabs=target_k,
        )

    n_parent = int(k_unfold_plan.n_parent)
    g_tables = k_unfold_plan.unfold_load_tables()
    pair = dataclasses.replace(q_wedge, values=None, load=None, trs_rule="pair_transpose")
    w_tables = pair.load_tables(mesh_xy)
    n_w = int(w_tables.n_parent)
    partner = int(has_antiunitary_rows(k_unfold_plan))
    backend = kconv_backend(mesh_xy, kgrid_t)
    use_fused_w = (backend == "mathdx")
    g_rsrc = getattr(g_tables, "rsrc", None)
    w_rsrc = getattr(w_tables, "rsrc", None)
    has_2d_tables = (g_rsrc is not None and w_rsrc is not None)

    row_cuts_cache: list[int] | None = None
    col_cuts_cache: list[int] | None = None

    def _get_row_cuts() -> list[int]:
        nonlocal row_cuts_cache
        if row_cuts_cache is None:
            rc = set(orbit_cuts(g_tables.lsrc, px, ns)) & set(orbit_cuts(w_tables.lsrc, px, 1))
            if extra_row_cuts_fn is not None:
                rc &= set(extra_row_cuts_fn())
            row_cuts_cache = sorted(rc)
        return row_cuts_cache

    def _get_col_cuts() -> list[int]:
        nonlocal col_cuts_cache
        if col_cuts_cache is None:
            if not has_2d_tables:
                col_cuts_cache = []
            else:
                cc = set(orbit_cuts(g_rsrc, py, ns)) & set(orbit_cuts(w_rsrc, py, 1))
                if extra_col_cuts_fn is not None:
                    cc &= set(extra_col_cuts_fn())
                col_cuts_cache = sorted(cc)
        return col_cuts_cache

    def _row_w_extra(s_cols: int) -> int:
        if not is_tangential_synth:
            return 0
        return int(math.ceil(
            float(tangential_row_w_extra_col) * float(s_cols) + float(tangential_row_w_extra_const)
        ))

    def _row_plan_for(s_cols: int, cuts_fn):
        if not is_tangential_synth:
            return sigma_row_plan(
                nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
                n_rmu=n_rmu, ns=ns, px=px, py=py, partner=partner, static=False,
                fused_w=use_fused_w, cuts=cuts_fn, nu_override=int(s_cols),
            )
        row_b = _sigma_row_bytes(
            nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
            ns=ns, nu=int(s_cols), partner=partner, static=False, fused_w=use_fused_w,
        ) + _row_w_extra(int(s_cols))
        return plan_windows(local_rows, row_b, cuts_fn)

    def _build_subtile_2d(req_r: int, req_c: int):
        if not is_tangential_synth and extra_row_cuts_fn is None and extra_col_cuts_fn is None:
            return plan_sigma_subtile_2d(
                k_unfold_plan=k_unfold_plan,
                q_wedge=q_wedge,
                face_shape=face_shape,
                face_band_extent=face_band_extent,
                mesh_xy=mesh_xy,
                kgrid=kgrid_t,
                target_row_slabs=int(req_r),
                target_col_slabs=int(req_c),
                sum_layout="axis",
                subtile_psi=True,
                row_cuts=_get_row_cuts(),
                col_cuts=_get_col_cuts() if has_2d_tables else None,
            )
        grid = build_subtile_2d_grid(
            local_rows,
            local_cols,
            target_row_slabs=int(req_r),
            target_col_slabs=int(req_c),
            row_cuts=_get_row_cuts,
            col_cuts=(_get_col_cuts if has_2d_tables else None),
            row_plan_fn=_row_plan_for,
        )
        if grid is None:
            return None
        return SigmaSubTile2DPlan(
            **{f.name: getattr(grid, f.name) for f in dataclasses.fields(SubTile2DGrid)},
            sum_layout="axis",
            subtile_psi=True,
        )

    if _force_subtile_2d is not None:
        req_r, req_c = int(_force_subtile_2d[0]), int(_force_subtile_2d[1])
        if (req_r <= 1 and req_c <= 1) or (req_r > 1 and local_rows < 2 and req_c <= 1):
            return None
        return _build_subtile_2d(min(local_rows, max(1, req_r)), min(local_cols, max(1, req_c)))

    budget = float(device_budget_bytes()) if budget_bytes is None else float(budget_bytes)
    ranks = max(1, int(mesh_xy.size))

    from ffi.fft import rocm_kbox_target
    _stores_in_kern = (
        backend == "mathdx"
        or rocm_kbox_target(mesh_xy, kgrid_t, "kconv_klead_unfold", ns) is not None
    )

    def _scratch_for(nu_val: int):
        return lambda rows: (
            klead_unfold_scratch_bytes(kgrid_t, ns, int(rows) * int(nu_val), fused_w=True)
            if use_fused_w
            else sigma_kconv_scratch(kgrid=kgrid_t, ns=ns, rows=rows, n_right=int(nu_val), mesh=mesh_xy)
        )

    # TRS GN/HL-PPM: Omega (8 B) + B (16 B) = 24 B/elem = 1.5*QM.
    # Non-TRS (ordered): Omega (8 B) + B (16 B) + B_odd (16 B) + B_branch (16 B) = 56 B/elem = 3.5*QM.
    # Tangential synthesis: low-rank factors already live in F_bytes -> pole_bytes = 0.
    if is_tangential_synth:
        pole_bytes = 0.0
    else:
        elem_bytes = (16.0 if omega_is_complex else 8.0) + (48.0 if has_odd else 16.0)
        pole_bytes = (
            elem_bytes * float(n_p_batch) * float(n_q_pole) * float(n_rmu) * float(n_rmu)
            / float(ranks)
        )
    if live_room_bytes is not None:
        live_room = max(0.0, float(live_room_bytes))
    elif (poles_on_host or is_tangential_synth) and budget_bytes is None:
        from lxkit import memory as _mem
        live_room = float(_mem.room(bucketed=False)) if _mem.run() else None
    else:
        live_room = None
    room_before_poles = (
        min(budget - float(F_bytes), live_room)
        if live_room is not None
        else (budget - float(F_bytes))
    )

    R_1x1, win_1x1 = _row_plan_for(local_cols, _get_row_cuts)

    effective_live = (
        max(float(F_bytes), float(budget) - live_room)
        if live_room is not None else float(F_bytes)
    )
    headroom_target = max(0.0, 0.84 * float(budget) - effective_live)
    gate_1x1 = min(0.90 * max(0.0, room_before_poles), headroom_target)

    if has_2d_tables:
        # Stage 1: check 1x1 resident "axis" (conj_b=True on CUDA/ROCm) + full poles
        # (or tangential synthesis W work) against the 84% headroom / 90% room pre-gate
        # so near-budget decks try 2D sub-tiles before settling for 1x1 axis.
        axis_1x1 = sigma_pass_bytes(
            nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
            n_rmu=n_rmu, ns=ns, px=px, py=py, partner=partner, static=False,
            R=R_1x1, passes=len(win_1x1), sum_layout="axis",
            stores_rows_in_kernel=_stores_in_kern, fused_w=use_fused_w,
            conj_on_load=True, scratch=_scratch_for(local_cols),
        )
        if is_tangential_synth:
            w_1x1_extra = (
                float(R_1x1) * float(_row_w_extra(local_cols))
                if tangential_has_row_window
                else float(_W_PAIR_TILES) * 16.0 * float(n_q_pole) * float(n_rmu) * float(n_rmu) / float(ranks)
            )
            need_axis_1x1 = w_1x1_extra + float(axis_1x1["new"])
        else:
            need_axis_1x1 = pole_bytes + float(axis_1x1["new"])
        if need_axis_1x1 <= gate_1x1:
            return None

        # Stage 2: 2D (N_mu, N_nu) sub-tile "axis" search with N_nu <= N_mu,
        # minimizing (N_mu * N_nu, N_nu, N_mu) via shared select_subtile_2d_grid.
        if room_before_poles > 0.0:
            from gw.subtile_stream import select_subtile_2d_grid

            row_cuts = _get_row_cuts()
            col_cuts = _get_col_cuts()
            row_plan_cache: dict[int, tuple[int, int]] = {}
            pinned_poles = 0.0 if (is_tangential_synth or poles_on_host or poles_can_spill) else pole_bytes

            def _need_est(est_sm: int, est_sn: int) -> float:
                rp = row_plan_cache.get(est_sn)
                if rp is None:
                    r_e, w_e = _row_plan_for(est_sn, lambda: row_cuts)
                    rp = row_plan_cache[est_sn] = (int(r_e), len(w_e))
                r_est, p_est = rp
                pass_est = sigma_pass_bytes(
                    nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
                    n_rmu=n_rmu, ns=ns, px=px, py=py, partner=partner, static=False,
                    R=r_est, passes=p_est, sum_layout="axis",
                    stores_rows_in_kernel=_stores_in_kern, fused_w=use_fused_w,
                    conj_on_load=True, local_rows_override=est_sm, nu_override=est_sn,
                    scratch=_scratch_for(est_sn),
                )
                extra_est = (
                    float(r_est) * float(_row_w_extra(est_sn))
                    if is_tangential_synth
                    else (
                        pinned_poles
                        + pole_bytes * (float(est_sm) / float(local_rows)) * (float(est_sn) / float(local_cols))
                    )
                )
                return extra_est + float(pass_est["new"])

            def _verify_act(cand) -> float:
                pass_act = sigma_pass_bytes(
                    nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
                    n_rmu=n_rmu, ns=ns, px=px, py=py, partner=partner, static=False,
                    R=cand.R, passes=cand.W_max, sum_layout="axis",
                    stores_rows_in_kernel=_stores_in_kern, fused_w=use_fused_w,
                    conj_on_load=True, local_rows_override=cand.S_rows, nu_override=cand.S_cols,
                    scratch=_scratch_for(cand.S_cols),
                )
                extra_act = (
                    float(cand.R) * float(_row_w_extra(cand.S_cols))
                    if is_tangential_synth
                    else (
                        pinned_poles
                        + pole_bytes
                        * (float(cand.S_rows) / float(local_rows))
                        * (float(cand.S_cols) / float(local_cols))
                    )
                )
                return extra_act + float(pass_act["new"])

            chosen = select_subtile_2d_grid(
                local_rows,
                local_cols,
                need_bytes_fn=_need_est,
                room_bytes=room_before_poles,
                safety=0.90,
                max_slabs=32,
                max_row_slabs=len(row_cuts) + 1,
                max_col_slabs=len(col_cuts) + 1,
                build_fn=_build_subtile_2d,
                verify_need_fn=_verify_act,
                headroom_target_bytes=headroom_target,
            )
            if chosen is not None:
                return chosen
        if need_axis_1x1 <= room_before_poles:
            return None

    if is_tangential_synth:
        # Stage 3 for tangential: no 1D host pole slabs; fall back cleanly to
        # existing "face" + 1D row_window synthesis.
        return None

    # Stage 3: Clean fallback to "face" (with 1D K row-slabs if full poles don't fit).
    price = sigma_pass_bytes(
        nk=nk, n_parent=n_parent, n_w=n_w, nb=nb, nb_sig=nb_sig,
        n_rmu=n_rmu, ns=ns, px=px, py=py, partner=partner, static=False,
        R=R_1x1, passes=len(win_1x1), sum_layout="face",
        stores_rows_in_kernel=_stores_in_kern,
        fused_w=use_fused_w,
        scratch=_scratch_for(local_cols),
    )
    pass_need = float(price["new"])
    if pole_bytes + pass_need <= gate_1x1:
        return None
    if local_rows < 2:
        return None
    avail = gate_1x1 - pass_need
    if avail <= 0.0:
        avail = 0.90 * max(0.0, room_before_poles) - pass_need
    if avail <= 0.0:
        avail = room_before_poles - pass_need
    target_k = (
        local_rows if avail <= 0.0
        else min(local_rows, max(2, int(math.ceil(pole_bytes / avail))))
    )
    return plan_sigma_pole_slabs(
        k_unfold_plan=k_unfold_plan,
        q_wedge=q_wedge,
        face_shape=face_shape,
        face_band_extent=face_band_extent,
        mesh_xy=mesh_xy,
        kgrid=kgrid,
        target_slabs=target_k,
    )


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
    owns_batches=False,
    already_packed=False,
    sector_label=None,
    host_pole_source=None,
    pole_meta=None,
    _force_pole_slabs: int | None = None,
    _force_subtile_2d: tuple[int, int] | None = None,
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
        scalar_subtile = tau_kernel_factory is None
        can_defer = scalar_subtile or bool(getattr(tau_kernel_factory, "_supports_defer_finish", False))
        spec = _sigma_window_spec(
            wfns, plan, request, omega_grid_ry, mesh_xy, brackets=brackets,
            matrix_counts=matrix_counts, scalar_subtile=scalar_subtile,
            tau_capacity=tau_capacity, defer_ok=can_defer)
        sigma_axis, brackets, bracketed = spec.sigma_axis, spec.brackets, spec.bracketed
        face_kwargs, k_unfold_plan = spec.face_kwargs, spec.k_unfold_plan
        spatial_shape, output_sharding = spec.spatial_shape, spec.output_sharding
        defer_finish = spec.defer_finish
        tau_capacity = spec.tau_capacity
        psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn = _padded_sigma_faces(wfns, sigma_axis)
        if scalar_subtile and not synthesis and q_wedge is None:
            # Full-zone scalar residues use the same bounded row owner as an irreducible wedge.
            from symmetry_maps import QirrOperator
            n_mu = int(face_kwargs["face_shape"][2])
            n_q = int(np.prod((meta.nkx, meta.nky, meta.nkz)))
            q_wedge = dataclasses.replace(QirrOperator.whole_zone(
                jax.ShapeDtypeStruct((n_q, n_mu, n_mu), jnp.complex128)), values=None)
        subtile_faces = ((psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn)
                         if scalar_subtile else None)
        if synthesis and not scalar_subtile:
            # Photon sectors retain their own existing axis-layout contract.
            from gw.subtile_stream import green_operand_program
            psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn = green_operand_program(mesh_xy, "axis")(
                psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn)

        def new_accumulator():
            if request is None:
                return _grid_accumulator(spec.omega, spatial_shape, output_sharding,
                                         brackets if bracketed else None,
                                         sigma_axis, mesh_xy)
            return DeviceOmegaAccumulator(
                request, carrier=sigma_axis.carrier, sharding=output_sharding,
                reduce=spec.reduce_fn, deferred_reduce=spec.deferred_reduce,
                shape=spec.acc_shape)
        # keep_branches: one total per causal branch, both always present.
        accumulators = ({space: new_accumulator() for space in BRANCH_SPACES}
                        if keep_branches else None)
        accumulator = (new_accumulator() if accumulators is None
                       else accumulators[BRANCH_SPACES[0]])

        kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
        slab_plan = None
        if scalar_subtile:
            _ranks = max(1, int(mesh_xy.size))
            _py_f = max(1, int(mesh_xy.shape["y"]))
            _wf_lay = str(getattr(wfns, "layout", "face") or "face")
            _seen_f: set[int] = set()
            _F_bytes = 0.0
            for _a in (psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn):
                if _a is not None and id(_a) not in _seen_f:
                    _seen_f.add(id(_a))
                    _sh_a = getattr(_a, "sharding", None)
                    if _sh_a is not None and hasattr(_sh_a, "shard_shape"):
                        _F_bytes += float(int(np.prod(_sh_a.shard_shape(_a.shape))) * int(_a.dtype.itemsize))
                    else:
                        _div_a = _py_f if _wf_lay == "axis" else _ranks
                        _F_bytes += float(int(_a.size) * int(_a.dtype.itemsize)) / float(_div_a)
            if not synthesis:
                _pm = pole_meta
                if _pm is None and host_pole_source is not None:
                    _pm = dict(
                        n_q=int(host_pole_source.ledger["n_q"]),
                        has_odd=(host_pole_source.B_odd is not None),
                        omega_is_complex=bool(
                            np.issubdtype(np.dtype(host_pole_source.Omega.dtype), np.complexfloating)
                        ),
                    )
                if _pm is not None or _force_pole_slabs is not None or _force_subtile_2d is not None:
                    _needs_pack = (
                        not already_packed
                        and getattr(meta, "mu_basis", None) is not None
                        and not getattr(meta.mu_basis, "is_identity", False)
                    )
                    slab_plan = choose_sigma_pole_slabs(
                        mesh_xy=mesh_xy,
                        kgrid=kgrid,
                        k_unfold_plan=k_unfold_plan,
                        q_wedge=q_wedge,
                        face_shape=face_kwargs["face_shape"],
                        face_band_extent=face_kwargs.get("face_band_extent"),
                        n_q_pole=int((_pm or {}).get("n_q", int(q_wedge.full_rows.size))),
                        n_p_batch=min(int(n_poles), int(pole_batch_size)),
                        has_odd=bool((_pm or {}).get("has_odd", False)),
                        omega_is_complex=bool((_pm or {}).get("omega_is_complex", False)),
                        F_bytes=_F_bytes,
                        poles_on_host=bool(
                            host_pole_source is not None
                            and (getattr(host_pole_source, "disk_backed", False) or not _needs_pack)
                        ),
                        poles_can_spill=bool(host_pole_source is not None or consume_poles or owns_batches),
                        _force_pole_slabs=_force_pole_slabs,
                        _force_subtile_2d=_force_subtile_2d,
                    )
            else:
                _tan_sub = getattr(w_synthesis, "_subtile_synth", None)
                _tan_qw = getattr(w_synthesis, "q_wedge", None)
                if _tan_sub is not None and _tan_qw is not None:
                    _tan_res_bytes = float(sum(
                        int(a.addressable_shards[0].data.nbytes)
                        for a in jax.tree.leaves(w_synthesis.resident_operands())
                    ))
                    _b_max = max(int(p["count"]) for p in _tan_sub["panels"])
                    _w_extra_col = max(0.0, _W_PAIR_TILES - 2.0) * 16.0 * float(_b_max)
                    _w_extra_const = (
                        16.0 * float(_b_max) * float(_tan_sub["width"])
                        if _tan_sub["layout"] == "axis" else 0.0
                    )
                    _tan_nq = int(_tan_sub["nq"])
                    _tan_hdr = _tan_sub["header"]
                    slab_plan = choose_sigma_pole_slabs(
                        mesh_xy=mesh_xy,
                        kgrid=kgrid,
                        k_unfold_plan=k_unfold_plan,
                        q_wedge=_tan_qw,
                        face_shape=face_kwargs["face_shape"],
                        face_band_extent=face_kwargs.get("face_band_extent"),
                        n_q_pole=_tan_nq,
                        n_p_batch=1,
                        has_odd=False,
                        omega_is_complex=False,
                        F_bytes=_F_bytes + _tan_res_bytes,
                        is_tangential_synth=True,
                        tangential_has_row_window=(getattr(w_synthesis, "_row_synth", None) is not None),
                        tangential_row_w_extra_col=_w_extra_col,
                        tangential_row_w_extra_const=_w_extra_const,
                        extra_row_cuts_fn=lambda: _tangential_lg_cuts(
                            meta, _tan_hdr, (0, _tan_nq), mesh_xy=mesh_xy, axis="x"),
                        extra_col_cuts_fn=lambda: _tangential_lg_cuts(
                            meta, _tan_hdr, (0, _tan_nq), mesh_xy=mesh_xy, axis="y"),
                        _force_subtile_2d=_force_subtile_2d,
                    )
            if slab_plan is not None:
                from gw.production_report import log_stage_row
                if slab_plan.is_2d_axis:
                    log_stage_row(
                        "layout",
                        f"axis ({slab_plan.n_row_slabs}x{slab_plan.n_col_slabs} sub-tiles, "
                        f"S={slab_plan.S_rows}x{slab_plan.S_cols}, R={slab_plan.R})",
                    )
                    log.debug(
                        f"  Sigma 2D sub-tile axis: {slab_plan.n_row_slabs}x{slab_plan.n_col_slabs} "
                        f"(S={slab_plan.S_rows}x{slab_plan.S_cols}, R={slab_plan.R}, W_max={slab_plan.W_max})"
                    )
                else:
                    log_stage_row(
                        "pole staging",
                        f"{slab_plan.n_slabs}-slab host poles "
                        f"(S_rows={slab_plan.S_rows}, R={slab_plan.R})",
                    )
                    log.debug(
                        f"  Sigma pole-store host staging: K={slab_plan.n_slabs} slabs "
                        f"(S_rows={slab_plan.S_rows}, R={slab_plan.R}, W_max={slab_plan.W_max})"
                    )
        is_subtile_2d_axis = (slab_plan is not None and slab_plan.is_2d_axis)
        if subtile_faces is not None and not is_subtile_2d_axis:
            # Overlap Green operand placement XLA compile with sweep/window setup.
            # Even with K-slab host poles, prepare_green_operands may still admit
            # "axis" layout when the smaller slab pole store frees enough HBM.
            from gw.subtile_stream import _compiled_green_placement
            _compiled_green_placement(mesh_xy, "axis", subtile_faces, ahead=True)

        def scalar_tau(sum_layout, prepared):
            if not synthesis:
                return get_shared_sigma_tau_kernel(
                    mesh_xy=mesh_xy, kgrid=kgrid, brackets=brackets,
                    q_wedge=q_wedge, sum_layout=sum_layout,
                    defer_finish=defer_finish,
                    pole_slab_spec=(None if slab_plan is None else slab_plan.spec),
                    **face_kwargs)
            if is_subtile_2d_axis:
                return _build_scalar_subtile_2d_synthesis_tau(
                    spec, w_synthesis, prepared, slab_plan, meta, mesh_xy)
            return _build_scalar_synthesis_tau(spec, w_synthesis, prepared, sum_layout, meta, mesh_xy)

        tau_kernel = (
            None if scalar_subtile else
            (tau_kernel_factory(w_synthesis, sigma_axis, defer_finish=defer_finish)
             if getattr(tau_kernel_factory, "_supports_defer_finish", False)
             else tau_kernel_factory(w_synthesis, sigma_axis)))
        q_pair = (None if q_wedge is None else dataclasses.replace(
            q_wedge, values=None, load=None, trs_rule="pair_transpose").with_load(mesh_xy))
        g_load = None
        if q_wedge is not None and scalar_subtile and not synthesis:
            from gw.ppm_tau_kernel import sigma_kconv_tables
            g_load = sigma_kconv_tables(mesh_xy, k_unfold_plan)
        small = spec.rep_sharding
        window_table = counter = None
        window_index = 0
        if synthesis:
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
            if slab_plan is not None:
                total_tau *= int(slab_plan.n_slabs)
        else:
            for _lo in range(0, int(n_poles), batch_size):
                _batch = tuple(range(_lo, min(_lo + batch_size, int(n_poles))))
                for _row in plan:
                    if _batch_rows(_row, _batch) is not None:
                        total_tau += len(np.asarray(_row.window.nodes.t))
            if slab_plan is not None:
                total_tau *= int(slab_plan.n_slabs)
        _sec_tag = f" [{sector_label}]" if sector_label else ""
        if slab_plan is not None:
            _sweep_title = (
                f"Sigma_c PPM ({slab_plan.n_slabs}-slab){_sec_tag}"
                if (not synthesis and int(n_poles) == 1)
                else f"Sigma_c full-freq ({slab_plan.n_slabs}-slab){_sec_tag}"
            )
        else:
            _sweep_title = (
                f"Sigma_c(omega) PPM frequency integration{_sec_tag}"
                if (not synthesis and int(n_poles) == 1)
                else f"Sigma_c(omega) full-frequency integration{_sec_tag}"
            )
        progress = LoopProgress(
            max(1, total_tau), title=_sweep_title,
            item_name="quadrature node", max_updates=10)
        progress.start()

    def _run_batch_windows(lo, width, Omega_cur, B_cur, B_odd_cur,
                           slab_win_dev=None, slab_idx: int | None = None,
                           col_spec_dev=None, prepared_override=None,
                           prepped_windows=None, factors_override=None):
        nonlocal psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn, subtile_faces
        nonlocal tau_kernel, window_index, sweep_started, n_sweeps, n_tau, max_b, max_d
        if B_odd_cur is not None:
            max_b = max(max_b, float(jax.device_get(jnp.max(jnp.abs(B_cur)))))
            max_d = max(max_d, float(jax.device_get(jnp.max(jnp.abs(B_odd_cur)))))
            if odd_residue_off:
                B_odd_cur = jnp.zeros_like(B_odd_cur)
        batch = tuple(range(int(lo), int(lo) + int(width)))
        if prepped_windows is not None and not synthesis:
            iter_items = prepped_windows
        elif prepped_windows is not None and synthesis:
            iter_items = [
                (r, None, None, None, None, None, None, ea_h, sel_h, None, None)
                for (r, ea_h, sel_h) in prepped_windows
            ]
        else:
            iter_items = [(r, None, None, None, None, None, None, None, None, None, None) for r in plan]
        for (row, p_idx_h, bnds_h, ph_r_h, act_h, er_a_h, er_b_h,
             ea_h, sel_h, t_nodes_h, alpha_nodes_h) in iter_items:
            if p_idx_h is None:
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
                if p_idx_h is not None:
                    pole_indices, bounds, phase_real = p_idx_h, bnds_h, ph_r_h
                    active_count, e_ref_a, e_ref_b = act_h, er_a_h, er_b_h
                    E_A_call, selector = ea_h, sel_h
                elif synthesis:
                    # The window's row of the Σ window table, on device behind
                    # the device window counter: no host transfer per window.
                    if window_index >= len(window_table.nodes):
                        raise ValueError("GATE sigma_window_table: a window outside the planned "
                                         "table was visited; want one pass over the plan")
                    t_pad, coeff, n_active, operands, counter_next = accumulator.window_pick(
                        window_table, _counter_box[0])
                    _counter_box[0] = counter_next
                    n_nodes = window_table.nodes[window_index]
                    window_index += 1
                    active_count = operands["active"]
                    e_ref_a, e_ref_b = operands["e_ref_a"], operands["e_ref_b"]
                else:
                    pole_indices, bounds, phase_real, active_count = selected
                    # One of a few window widths: placed once per distinct value.
                    active_count = device_put_process_local_cached(active_count, small)
                    e_ref_a = device_put_process_local_cached(np.float64(win.E_ref_A), small)
                    e_ref_b = device_put_process_local_cached(np.float64(win.E_ref_B), small)
                if ea_h is not None:
                    E_A_call, selector = ea_h, sel_h
                elif p_idx_h is None:
                    interval = win.E_min is not None or win.E_max is not None
                    # Place only the current window's parent support. The host
                    # plan shares branch support and retains no dense mask per
                    # interval; no all-window device bank is constructed either.
                    if (not isinstance(row.E_A, jax.Array)
                            and not isinstance(win.mask_A, jax.Array)
                            and not isinstance(weight, jax.Array)):
                        e_par = np.asarray(k_unfold_plan.parent_rows(row.E_A))
                        m_par = np.asarray(k_unfold_plan.parent_rows(win.mask_A), dtype=bool)
                        E_A_call = device_put_process_local_cached(e_par, small)
                        if interval:
                            lo_b = -np.inf if win.E_min is None else float(win.E_min)
                            hi_b = np.inf if win.E_max is None else float(win.E_max)
                            sel_np = m_par & (e_par > lo_b) & (e_par <= hi_b)
                        else:
                            sel_np = m_par
                        if weight is not None:
                            w_par = np.asarray(
                                k_unfold_plan.parent_rows(weight), dtype=np.float64
                            ).reshape(sel_np.shape)
                            sel_np = sel_np.astype(np.float64) * w_par
                        selector = device_put_process_local(sel_np, small)
                    else:
                        E_A_call, support, parent_weight = _window_parent_inputs(row, k_unfold_plan, small)
                        state_bounds = (operands["state_bounds"] if synthesis else
                                        device_put_process_local_cached(np.asarray((
                                            -np.inf if win.E_min is None else win.E_min,
                                            np.inf if win.E_max is None else win.E_max)), small))
                        selector = _window_selector(weight is not None, interval)(
                            support, E_A_call, parent_weight, state_bounds)
                target = accumulator if accumulators is None else accumulators[row.space]
                if not synthesis:
                    if p_idx_h is None:
                        pole_indices, bounds, phase_real = (
                            device_put_process_local(x, small)
                            for x in (pole_indices, bounds, phase_real))
                    B_branch = _residue_for_space(row.space, B_cur, B_odd_cur, mesh_xy=mesh_xy)
                    if q_wedge is not None:
                        B_branch = dataclasses.replace(q_pair, values=B_branch)

                def arguments(kernel, prepared, space=row.space, _Omega=Omega_cur):
                    xn, yr, xr, yn = prepared
                    if synthesis:
                        return kernel.window_arguments(
                            xn, xr, E_A_call, selector, e_ref_a, e_ref_b, space,
                            operands.get("intervals"),
                            right=((yr, yn) if scalar_subtile else None),
                            factors_override=factors_override,
                            slab_windows=slab_win_dev,
                            col_spec=col_spec_dev)
                    base_args = (xn, yr, xr, yn, E_A_call, selector, B_branch, _Omega,
                                 pole_indices, bounds, phase_real, e_ref_a, e_ref_b, g_load)
                    if slab_win_dev is None:
                        return base_args
                    if col_spec_dev is not None:
                        return (*base_args, slab_win_dev, col_spec_dev)
                    return (*base_args, slab_win_dev)

                if scalar_subtile and tau_kernel is None:
                    from gw.ppm_tau_kernel import sigma_pass_price
                    from gw.subtile_stream import prepare_green_operands

                    if prepared_override is not None:
                        tau_kernel = scalar_tau("axis", prepared_override)
                    else:
                        def build(sum_layout, prepared):
                            kernel = scalar_tau(sum_layout, prepared)
                            if synthesis:
                                programs = _unique_synthesis_branches(
                                    kernel, plan, row.space,
                                    lambda sp: arguments(kernel, prepared, sp))
                                compiled = _compile_synthesis_with_overlap(
                                    kernel,
                                    lambda ov: _drain_and_compile_windows(
                                        target,
                                        [(k, a, t_pad, coeff, n_active, active_count)
                                         for k, a in programs],
                                        antihermitian=(win.project_code == 1), overlap=ov))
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

                        chosen_layout, prepared, tau_kernel = prepare_green_operands(
                            subtile_faces, mesh_xy, build, label="Sigma",
                            receipt_stage=None if synthesis else "sigma.tau_sweep",
                            materialize_left_face=False)
                        psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn = prepared
                        if synthesis:
                            tau_kernel._right = (psi_coh_yr, psi_proj_yn)
                        subtile_faces = None
                        from gw.production_report import log_stage_row
                        _pr = sigma_pass_price(tau_kernel) or {}
                        _K_rep = 1 if slab_plan is None else int(slab_plan.n_row_slabs)
                        _, _nb_rep, _n_rmu_rep, _ns_rep = (int(v) for v in face_kwargs["face_shape"])
                        _R_rep = int(_pr.get("R", slab_plan.R if slab_plan is not None else _n_rmu_rep // int(mesh_xy.shape["x"])))
                        if chosen_layout == "axis":
                            log_stage_row("layout", f"axis (K={_K_rep}, R={_R_rep})")
                        else:
                            _n_pan = _sigma_face_panel_count(
                                n_parent=int(k_unfold_plan.n_parent), nb=_nb_rep,
                                n_rmu=_n_rmu_rep, ns=_ns_rep, R=_R_rep, mesh_xy=mesh_xy)
                            log_stage_row("layout", f"face (SUMMA, K={_K_rep}, R={_R_rep}, {_n_pan} panels)")
                prepared = (
                    prepared_override if prepared_override is not None
                    else (psi_coh_xn, psi_coh_yr, psi_proj_xr, psi_proj_yn)
                )
                row_kernel = tau_kernel.window_kernel(row.space) if synthesis else tau_kernel
                tau_arguments = arguments(tau_kernel, prepared)
            window_options = dict(
                active_count=active_count, capacity=tau_capacity,
                omega_sign=win.omega_sign, prefactor=win.prefactor,
                e_ref_sum=win.E_ref_A + win.E_ref_B,
                antihermitian=(win.project_code == 1),
                omega_indices=row.omega_idx, omega_values=row.omega_abs,
                overlap=getattr(tau_kernel, "overlap", False))
            target = accumulator if accumulators is None else accumulators[row.space]

            def compile_window(row_kernel=row_kernel, tau_arguments=tau_arguments, ov=None):
                if synthesis:
                    return target.run_window(
                        row_kernel, tau_arguments, t_pad, coeff, n_active, active_count,
                        antihermitian=window_options["antihermitian"],
                        overlap=window_options["overlap"] if ov is None else ov,
                        compile_only=True)
                return target.integrate_window(
                    row_kernel, tau_arguments,
                    win.nodes.t if t_nodes_h is None else t_nodes_h,
                    win.nodes.alpha if alpha_nodes_h is None else alpha_nodes_h,
                    compile_only=True, **window_options)
            if not sweep_started:
                fence('tau.initial_compile_and_probe', sync_ranks=timing.stage_sync())
                with timing.section('tau.initial_compile_and_probe'):
                    if synthesis:
                        programs = _unique_synthesis_branches(
                            tau_kernel, plan, row.space,
                            lambda sp: arguments(tau_kernel, prepared, sp))
                        compiled_all = _compile_synthesis_with_overlap(
                            tau_kernel,
                            lambda ov, _cw=compile_window: [_cw(k, a, ov) for k, a in programs])
                        window_options["overlap"] = tau_kernel.overlap
                        from runtime.aot_memory import aot_kernel_peak_bytes
                        largest = max(range(len(compiled_all)), key=lambda i: int(
                            aot_kernel_peak_bytes(compiled_all[i]).total))
                        tau_kernel.admit(compiled_all[largest], programs[largest][1])
                        del programs
                    else:
                        compile_window(row_kernel, tau_arguments)
                    log.debug(
                        "  MPA Sigma sweep begin: one executable per window "
                        "prewarmed")
                    sweep_started = True
            if synthesis:
                # One executable per window: the node loop runs on device.
                total = target.run_window(
                    row_kernel, tau_arguments, t_pad, coeff, n_active, active_count,
                    antihermitian=window_options["antihermitian"],
                    overlap=window_options["overlap"])
            else:
                if t_nodes_h is not None:
                    t_nodes, alpha_nodes = t_nodes_h, alpha_nodes_h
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
            _step_note = (
                f"slab {slab_idx + 1}/{slab_plan.n_slabs}, "
                f"node {min(total_tau, progress._current + n_nodes)}/{total_tau}"
                if (slab_plan is not None and slab_idx is not None) else None
            )
            progress.step(wait=total, count=n_nodes, note=_step_note)
            n_tau += n_nodes
            n_sweeps += 1
            # Compile-only argument lists/defaults must not pin an old ordered
            # residue branch into the next window's allocation.
            arguments = None
            del compile_window, tau_arguments
            if not synthesis:
                del B_branch

    def _run_subtile_2d_axis_batch(lo, width, *, pole_source=None,
                                   Omega_full=None, B_full=None, B_odd_full=None,
                                   consume_last: bool = False):
        """Execute Col-Outer ``c`` / Row-Inner ``b`` 2D ``(μ_b, ν_c)`` sub-tile ``"axis"``."""
        nonlocal window_index
        from gw.ppm_accumulators import amortized_slab_accumulation
        from gw.subtile_stream import prepare_subtile_2d_gather_programs

        _, _, _, _ns = (int(v) for v in face_kwargs["face_shape"])
        _shared_proj, col_gather, row_gather, proj_xr_src, proj_yn_src, _owned_proj = (
            prepare_subtile_2d_gather_programs(
                wfns, mesh_xy,
                S_rows=slab_plan.S_rows, S_cols=slab_plan.S_cols, ns=_ns,
                proj_nb=int(sigma_axis.carrier), proj_logical=int(sigma_axis.logical),
                shared_proj_ok=True,
                pad_single_face_fn=lambda nmu, _lay: (
                    pad_to_axis(nmu, sigma_axis, axis=1),
                    pad_to_axis(nmu, sigma_axis, axis=1).transpose(0, 2, 3, 1),
                ),
                pad_two_face_fn=lambda mun, nmu, _lay: (
                    pad_to_axis(mun, sigma_axis, axis=3).transpose(0, 3, 1, 2),
                    pad_to_axis(nmu, sigma_axis, axis=1).transpose(0, 2, 3, 1),
                ),
            )
        )
        try:
            if synthesis:
                prepped_wins = _prepare_synth_window_meta(plan, k_unfold_plan, small)
                _tan_sub = w_synthesis._subtile_synth
                _tan_chunked = bool(_tan_sub["chunked"])
                _tan_y_spec = (
                    P(None, *_tan_sub["factor_specs"][1])
                    if _tan_chunked else _tan_sub["factor_specs"][1]
                )
                _tan_y_axis = 2 if _tan_chunked else 1
                _full_factors = w_synthesis.resident_operands()[0]
                _col_factor_slicer = (
                    None if slab_plan.n_col_slabs == 1
                    else _slice_tangential_col_factor_program(
                        mesh_xy, slab_plan.S_cols, _tan_y_spec, _tan_y_axis)
                )
            else:
                batch = tuple(range(int(lo), int(lo) + int(width)))
                prepped_wins = _prepare_batch_window_meta(plan, batch, k_unfold_plan, small)
                _full_factors = None
                _col_factor_slicer = None
            if not prepped_wins:
                return

            _om_keep = getattr(pole_source, "_om_passthrough", None)
            _b_keep = getattr(pole_source, "_b_passthrough", None)
            _d_keep = getattr(pole_source, "_d_passthrough", None)
            _all_accs = (
                list(accumulators.values()) if accumulators is not None else [accumulator]
            )
            with amortized_slab_accumulation(_all_accs):
                for c_idx in range(slab_plan.n_col_slabs):
                    cs = int(slab_plan.col_starts[c_idx])
                    clo, chi = (int(v) for v in slab_plan.col_spans[c_idx])
                    cs_d = device_put_process_local_cached(np.int32(cs), small)
                    clo_d = device_put_process_local_cached(np.int32(clo), small)
                    chi_d = device_put_process_local_cached(np.int32(chi), small)
                    with timing.section("tau.subtile_col_gather"):
                        if _shared_proj:
                            psi_right_c, proj_right_c = col_gather(psi_coh_yr, cs_d, clo_d, chi_d)
                        else:
                            psi_right_c, proj_right_c = col_gather(psi_coh_yr, proj_yn_src, cs_d, clo_d, chi_d)
                    col_spec_dev = (
                        device_put_process_local(np.asarray([cs, clo, chi], dtype=np.int32), small)
                        if (synthesis or slab_plan.n_col_slabs > 1) else None
                    )
                    factors_c = None
                    try:
                        if synthesis:
                            if _col_factor_slicer is None:
                                factors_c = _full_factors
                            else:
                                with timing.section("tau.subtile_col_factor"):
                                    factors_c = tuple(
                                        (bx, _col_factor_slicer(by, cs_d))
                                        for bx, by in _full_factors
                                    )
                        for b_idx in range(slab_plan.n_row_slabs):
                            slab_idx = c_idx * slab_plan.n_row_slabs + b_idx
                            is_last_tile = bool(
                                consume_last
                                and c_idx == slab_plan.n_col_slabs - 1
                                and b_idx == slab_plan.n_row_slabs - 1
                            )
                            rs = int(slab_plan.row_starts[b_idx])
                            rs_d = device_put_process_local_cached(np.int32(rs), small)
                            with timing.section("tau.subtile_row_gather"):
                                if _shared_proj:
                                    psi_left_b, proj_left_b = row_gather(psi_coh_xn, rs_d)
                                else:
                                    psi_left_b, proj_left_b = row_gather(psi_coh_xn, proj_xr_src, rs_d)
                            Omega_bc = B_bc = B_odd_bc = slab_win_dev = None
                            try:
                                if synthesis:
                                    slab_win_dev = device_put_process_local(
                                        slab_plan.row_windows[b_idx], small)
                                    window_index = 0
                                    _counter_box[0] = accumulator.window_counter()
                                    _run_batch_windows(
                                        0, 0, None, None, None,
                                        slab_win_dev=slab_win_dev, slab_idx=slab_idx,
                                        col_spec_dev=col_spec_dev,
                                        prepared_override=(psi_left_b, psi_right_c, proj_left_b, proj_right_c),
                                        prepped_windows=prepped_wins,
                                        factors_override=factors_c)
                                else:
                                    with timing.section("tau.pole_slab_h2d"):
                                        if pole_source is not None:
                                            if getattr(pole_source, "disk_backed", False):
                                                Omega_bc, B_bc, B_odd_bc = pole_source.read_subtile_2d(
                                                    rs, slab_plan.S_rows, cs, slab_plan.S_cols,
                                                    include_odd=True, consume=is_last_tile,
                                                    pole_slice=slice(int(lo), int(lo) + int(width)))
                                            else:
                                                Omega_bc, B_bc, B_odd_bc = pole_source.read_subtile_2d(
                                                    rs, slab_plan.S_rows, cs, slab_plan.S_cols,
                                                    include_odd=True, consume=is_last_tile)
                                        else:
                                            Omega_bc = _slice_pole_4d_subtile(
                                                Omega_full, rs, slab_plan.S_rows, cs, slab_plan.S_cols, mesh_xy)
                                            B_bc = _slice_pole_4d_subtile(
                                                B_full, rs, slab_plan.S_rows, cs, slab_plan.S_cols, mesh_xy)
                                            B_odd_bc = _slice_pole_4d_subtile(
                                                B_odd_full, rs, slab_plan.S_rows, cs, slab_plan.S_cols, mesh_xy)
                                        slab_win_dev = device_put_process_local(
                                            slab_plan.row_windows[b_idx], small)
                                    _run_batch_windows(
                                        lo, width, Omega_bc, B_bc, B_odd_bc,
                                        slab_win_dev=slab_win_dev, slab_idx=slab_idx,
                                        col_spec_dev=col_spec_dev,
                                        prepared_override=(psi_left_b, psi_right_c, proj_left_b, proj_right_c),
                                        prepped_windows=prepped_wins)
                            finally:
                                for _arr in (psi_left_b, proj_left_b):
                                    if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                                        _arr.delete()
                                for _arr, _full, _keep in (
                                    (Omega_bc, Omega_full, _om_keep),
                                    (B_bc, B_full, _b_keep),
                                    (B_odd_bc, B_odd_full, _d_keep),
                                ):
                                    if (isinstance(_arr, jax.Array) and not _arr.is_deleted()
                                            and _arr is not _full and _arr is not _keep):
                                        _arr.delete()
                            del psi_left_b, proj_left_b, Omega_bc, B_bc, B_odd_bc, slab_win_dev
                    finally:
                        if synthesis and factors_c is not None and factors_c is not _full_factors:
                            for (_bx_c, _by_c), (_bx_o, _by_o) in zip(factors_c, _full_factors):
                                if (isinstance(_by_c, jax.Array) and _by_c is not _by_o
                                        and not _by_c.is_deleted()):
                                    _by_c.delete()
                        for _arr in (psi_right_c, proj_right_c):
                            if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                                _arr.delete()
                    del psi_right_c, proj_right_c, col_spec_dev, factors_c
                    gc.collect()
        finally:
            for _src in _owned_proj:
                if isinstance(_src, jax.Array) and not _src.is_deleted():
                    _src.delete()

    _counter_box = [counter]
    if host_pole_source is not None and not synthesis:
        needs_pack = (
            not already_packed
            and getattr(meta, "mu_basis", None) is not None
            and not getattr(meta.mu_basis, "is_identity", False)
        )
        _packed_disk_src = None
        if getattr(host_pole_source, "disk_backed", False) and needs_pack:
            # P1-1: stream-pack ALL poles p in range(n_poles) 1-q at a time into a fresh
            # packed DiskPoleSource (O(1) Host RAM, 1-q GPU RAM, clean unlink on exit).
            with timing.section("tau.pole_disk_pack"):
                _packed_disk_src = host_pole_source.pack_to_disk(
                    meta.mu_basis, consume=bool(consume_poles),
                )
            host_pole_source = _packed_disk_src
            needs_pack = False
            consume_poles = True
        _hps_batches = (
            [(lo_p, min(int(pole_batch_size), int(n_poles) - lo_p))
             for lo_p in range(0, int(n_poles), int(pole_batch_size))]
            if getattr(host_pole_source, "disk_backed", False) and int(n_poles) > 1
            else [(0, int(n_poles))]
        )
        try:
            _disk_ctx = (
                _packed_disk_src if _packed_disk_src is not None
                else contextlib.nullcontext()
            )
            with _disk_ctx:
                if slab_plan is not None and is_subtile_2d_axis and not needs_pack:
                    for _b_i, (_lo_p, _w_p) in enumerate(_hps_batches):
                        _is_last_b = (_b_i == len(_hps_batches) - 1)
                        _run_subtile_2d_axis_batch(
                            _lo_p, _w_p, pole_source=host_pole_source,
                            consume_last=bool(consume_poles and _is_last_b))
                    if consume_poles:
                        host_pole_source.release()
                elif slab_plan is not None and not needs_pack:
                    # Direct K-slab streaming from QHostSpill / DiskPoleSource: full pole_store NEVER materializes on GPU!
                    for _b_i, (_lo_p, _w_p) in enumerate(_hps_batches):
                        _is_last_b = (_b_i == len(_hps_batches) - 1)
                        _prepped_wins = _prepare_batch_window_meta(
                            plan, tuple(range(_lo_p, _lo_p + _w_p)), k_unfold_plan, small)
                        if not _prepped_wins:
                            continue
                        from gw.ppm_accumulators import amortized_slab_accumulation
                        _all_accs = list(accumulators.values()) if accumulators is not None else [accumulator]
                        with amortized_slab_accumulation(_all_accs):
                            for slab_idx in range(slab_plan.n_slabs):
                                _consume_last = bool(consume_poles and _is_last_b and slab_idx == slab_plan.n_slabs - 1)
                                with timing.section("tau.pole_slab_h2d"):
                                    if getattr(host_pole_source, "disk_backed", False):
                                        Omega_s, B_s, B_odd_s = host_pole_source.read_row_slab(
                                            slab_plan.slab_starts[slab_idx], slab_plan.S_rows,
                                            include_odd=True, consume=_consume_last,
                                            pole_slice=slice(_lo_p, _lo_p + _w_p))
                                    else:
                                        Omega_s, B_s, B_odd_s = host_pole_source.read_row_slab(
                                            slab_plan.slab_starts[slab_idx], slab_plan.S_rows,
                                            include_odd=True, consume=_consume_last)
                                    slab_win_dev = device_put_process_local(slab_plan.slab_windows[slab_idx], small)
                                try:
                                    _run_batch_windows(
                                        _lo_p, _w_p, Omega_s, B_s, B_odd_s,
                                        slab_win_dev=slab_win_dev, slab_idx=slab_idx,
                                        prepped_windows=_prepped_wins)
                                finally:
                                    for _arr in (Omega_s, B_s, B_odd_s):
                                        if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                                            _arr.delete()
                                del Omega_s, B_s, B_odd_s, slab_win_dev
                                gc.collect()
                    if consume_poles:
                        host_pole_source.release()
                elif slab_plan is not None and needs_pack:
                    # SF-A: pack 1-q at a time into PJRT-safe QHostSpills so full (Q, mu, mu)
                    # never spikes unpriced on GPU during packing.
                    with timing.section("tau.pole_slab_spill"):
                        spilled_src = _SpilledPole4DSubtileSource.from_host_pole_source_packed(
                            host_pole_source, meta.mu_basis, mesh_xy, consume=bool(consume_poles))
                    try:
                        if is_subtile_2d_axis:
                            _run_subtile_2d_axis_batch(
                                0, 1, pole_source=spilled_src, consume_last=True)
                        else:
                            from gw.ppm_accumulators import amortized_slab_accumulation
                            _prepped_wins = _prepare_batch_window_meta(plan, (0,), k_unfold_plan, small)
                            _all_accs = list(accumulators.values()) if accumulators is not None else [accumulator]
                            with amortized_slab_accumulation(_all_accs):
                                for slab_idx in range(slab_plan.n_slabs):
                                    _is_last = bool(slab_idx == slab_plan.n_slabs - 1)
                                    with timing.section("tau.pole_slab_h2d"):
                                        Omega_s, B_s, B_odd_s = spilled_src.read_subtile_2d(
                                            slab_plan.slab_starts[slab_idx], slab_plan.S_rows,
                                            0, slab_plan.S_cols, include_odd=True, consume=_is_last)
                                        slab_win_dev = device_put_process_local(slab_plan.slab_windows[slab_idx], small)
                                    try:
                                        _run_batch_windows(
                                            0, 1, Omega_s, B_s, B_odd_s,
                                            slab_win_dev=slab_win_dev, slab_idx=slab_idx,
                                            prepped_windows=_prepped_wins)
                                    finally:
                                        for _arr, _pt in (
                                            (Omega_s, spilled_src._om_passthrough),
                                            (B_s, spilled_src._b_passthrough),
                                            (B_odd_s, spilled_src._d_passthrough),
                                        ):
                                            if isinstance(_arr, jax.Array) and _arr is not _pt and not _arr.is_deleted():
                                                _arr.delete()
                                    del Omega_s, B_s, B_odd_s, slab_win_dev
                                    gc.collect()
                    finally:
                        spilled_src.release()
                        if consume_poles:
                            host_pole_source.release()
                    del spilled_src
                    gc.collect()
                else:
                    for _b_i, (_lo_p, _w_p) in enumerate(_hps_batches):
                        _is_last_b = (_b_i == len(_hps_batches) - 1)
                        Omega_full, B_full, B_odd_full = host_pole_source.read(
                            slice(_lo_p, _lo_p + _w_p), unfold=False, return_sharded=True, to_unit="Ry",
                            include_odd=True, consume=bool(consume_poles and _is_last_b))
                        if needs_pack:
                            Omega_full, B_full, B_odd_full = _pack_pole_fields(
                                meta.mu_basis, Omega_full, B_full, B_odd_full, consume=True)
                        try:
                            _run_batch_windows(_lo_p, _w_p, Omega_full, B_full, B_odd_full)
                        finally:
                            for _arr in (Omega_full, B_full, B_odd_full):
                                if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                                    _arr.delete()
                        del Omega_full, B_full, B_odd_full
                        gc.collect()
        finally:
            if _packed_disk_src is not None:
                _packed_disk_src.release()
    else:
        for lo, Omega, B, B_odd in batches:
            if not synthesis and not already_packed and getattr(meta, 'mu_basis', None) is not None:
                # The pole store keeps the canonical centroid order; the run
                # computes in its packed order.  Pack every operator-shaped pole
                # field once per batch at this read seam.  GN-PPM's pole frequency
                # is per (q, mu, nu) and follows the residues; MPA's scalar poles
                # are left alone.  In-memory PPM sources already arrive packed.
                Omega, B, B_odd = _pack_pole_fields(
                    meta.mu_basis, Omega, B, B_odd, consume=consume_poles)
            width = 0 if synthesis else int(Omega.shape[0])
            if synthesis and slab_plan is not None and is_subtile_2d_axis:
                _run_subtile_2d_axis_batch(0, 0)
            elif not synthesis and slab_plan is not None and is_subtile_2d_axis:
                _del_spilled = bool(consume_poles or owns_batches)
                if _del_spilled:
                    with timing.section("tau.pole_slab_spill"):
                        spilled_src = _SpilledPole4DSubtileSource(
                            Omega, B, B_odd, mesh_xy, delete=True)
                    try:
                        _run_subtile_2d_axis_batch(
                            lo, width, pole_source=spilled_src, consume_last=True)
                    finally:
                        spilled_src.release()
                    del spilled_src
                else:
                    _run_subtile_2d_axis_batch(
                        lo, width, Omega_full=Omega, B_full=B, B_odd_full=B_odd)
            elif not synthesis and slab_plan is not None:
                _del_spilled = bool(consume_poles or owns_batches)
                with timing.section("tau.pole_slab_spill"):
                    spilled_src = _SpilledPole4DSubtileSource(
                        Omega, B, B_odd, mesh_xy, delete=_del_spilled)
                from gw.ppm_accumulators import amortized_slab_accumulation
                _prepped_wins = _prepare_batch_window_meta(
                    plan, tuple(range(int(lo), int(lo) + int(width))), k_unfold_plan, small)
                _all_accs = list(accumulators.values()) if accumulators is not None else [accumulator]
                try:
                    with amortized_slab_accumulation(_all_accs):
                        for slab_idx in range(slab_plan.n_slabs):
                            _is_last = bool(slab_idx == slab_plan.n_slabs - 1)
                            with timing.section("tau.pole_slab_h2d"):
                                Omega_s, B_s, B_odd_s = spilled_src.read_subtile_2d(
                                    slab_plan.slab_starts[slab_idx], slab_plan.S_rows,
                                    0, slab_plan.S_cols, include_odd=True, consume=_is_last)
                                slab_win_dev = device_put_process_local(slab_plan.slab_windows[slab_idx], small)
                            try:
                                _run_batch_windows(
                                    lo, width, Omega_s, B_s, B_odd_s,
                                    slab_win_dev=slab_win_dev, slab_idx=slab_idx,
                                    prepped_windows=_prepped_wins)
                            finally:
                                for _arr, _pt in (
                                    (Omega_s, spilled_src._om_passthrough),
                                    (B_s, spilled_src._b_passthrough),
                                    (B_odd_s, spilled_src._d_passthrough),
                                ):
                                    if isinstance(_arr, jax.Array) and _arr is not _pt and not _arr.is_deleted():
                                        _arr.delete()
                            del Omega_s, B_s, B_odd_s, slab_win_dev
                finally:
                    spilled_src.release()
                del spilled_src
            else:
                _run_batch_windows(lo, width, Omega, B, B_odd)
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
                    int(wfns.slices.nb_sigma_sum) if hi is None else int(hi)
                    for _lo, hi in brackets)
            else:
                band_counts = tuple(int(count) for count in band_counts)
            if len(band_counts) != len(brackets):
                raise ValueError(
                    "MPA Sigma band_counts must align with band brackets")
        # Synthesis dispatches q sectors; elementwise MPA dispatches poles.
        # Every node runs inside its window's executable, so none is left
        # undispatched.
        log.debug(
            f"  MPA Sigma: {n_tau} tau dispatches in {n_sweeps} sweeps "
            f"({n_poles} {'q sectors' if synthesis else 'poles'}, batches of {batch_size}); "
            f"0 undispatched logical tau; "
            f"panes and product windows used one shared tau kernel")
        ratio = None
        if max_b or max_d:
            ratio = max_d / max_b if max_b else np.inf
            state = "D=0 twin" if odd_residue_off else "enabled"
            log.debug(
                f"  MPA odd Sigma: measured-broken-TR ordered residues; {state}; "
                f"max|D|/max|B|={ratio:.12e}")
        return SigmaOmegaResult(
            sigma_c_kij=sigma,
            band_axis=sigma_axis,
            band_counts=(() if band_counts is None else tuple(band_counts)),
            odd_even_residue_ratio=ratio,
            omega_ry=None if request is not None else spec.omega,
            omega_ev=(None if request is not None else
                      np.asarray(spec.omega * RYD_TO_EV, np.float64)),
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


def _build_on_shell_reduce(n_brackets, keep, diag_fn):
    """Build cumulative bracket ``(matrices, diagonals)`` reducer using ``diag_fn``."""
    def reduce(sigma):
        if n_brackets is None:
            return (sigma,), (diag_fn(sigma),)
        running = sigma[0]
        if keep is not None:
            matrices, diagonals = [], []
            for b in range(n_brackets):
                if b:
                    running = running + sigma[b]
                if b in keep:
                    matrices.append(running)
                diagonals.append(diag_fn(running))
            return tuple(matrices), tuple(diagonals)
        matrices, diagonals = [running], [diag_fn(running)]
        for b in range(1, n_brackets):
            running = running + sigma[b]
            diagonals.append(diag_fn(running))
        if n_brackets > 1:
            matrices.append(running)
        return tuple(matrices), tuple(diagonals)
    return reduce


@lru_cache(maxsize=8)
def _on_shell_local_reduce(n_brackets, keep=None):
    """Rank-local twin of :func:`_on_shell_reduce` for deferred window-end reduce-scatter."""
    return _build_on_shell_reduce(n_brackets, keep, lambda s: jnp.diagonal(s, axis1=-2, axis2=-1))


@lru_cache(maxsize=8)
def _on_shell_reduce(mesh_xy, n_brackets, keep=None):
    """``sigma(t)`` -> the on-shell fold's ``(matrices, diagonals)``."""
    from gw.ppm_sigma import band_diagonal_slots
    return _build_on_shell_reduce(n_brackets, keep, band_diagonal_slots(mesh_xy, 3))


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


@lru_cache(maxsize=8)
def _active_mu_fn(sharding, consume=False):
    """Zero inactive packed centroid slots on both trailing (mu, nu) axes."""
    def keep(x, active):
        return jnp.where(active[:, None] & active[None, :], x, jnp.zeros((), x.dtype))
    return jax.jit(keep, out_shardings=sharding,
                   donate_argnums=(0,) if consume else ())


def _cpu_pool_workers(n_tasks: int, total_bytes: int) -> int:
    """Affinity-respecting worker count for GIL-free NumPy pole scans."""
    if n_tasks <= 1 or total_bytes < 8 * 1024 * 1024:
        return 1
    try:
        avail = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        avail = os.cpu_count() or 1
    return min(8, max(1, int(avail)), int(n_tasks))


def _array_all_finite(arr: np.ndarray) -> bool:
    """Fast contiguous-view finiteness check (1 sequential SIMD pass on complex)."""
    if np.iscomplexobj(arr):
        if arr.ndim > 0 and arr.flags.c_contiguous and arr.dtype in (np.complex128, np.complex64):
            real_dt = np.float64 if arr.dtype == np.complex128 else np.float32
            return bool(np.isfinite(arr.view(real_dt)).all())
        return bool(np.isfinite(arr.real).all() and np.isfinite(arr.imag).all())
    return bool(np.isfinite(arr).all())


def _nonzero_mask_finite(arr: np.ndarray) -> np.ndarray:
    """Exact ``|arr| > 0`` mask for finite arrays without ``hypot()``."""
    if np.iscomplexobj(arr):
        return (arr.real != 0.0) | (arr.imag != 0.0)
    return arr != 0.0


def _pad_chunk_has_nonzero(
    arr_c: np.ndarray, rm_c: np.ndarray, cm: np.ndarray, all_r: bool, all_c: bool,
) -> bool:
    if (not all_r) and (not bool(np.all(rm_c))):
        if bool(np.any(arr_c[:, ~rm_c, :] != 0)):
            return True
    if not all_c:
        if bool(np.any(arr_c[:, :, ~cm] != 0)):
            return True
    return False


def _zero_and_validate_pole_chunk(
    om_c: np.ndarray,
    b_c: np.ndarray,
    d_c: np.ndarray | None,
    rm_c: np.ndarray,
    cm: np.ndarray,
    all_r: bool,
    all_c: bool,
) -> tuple[int, int]:
    """Zero any inactive padding lanes in a 16 MiB strip and validate finiteness/positivity."""
    if not all_r and not bool(np.all(rm_c)):
        bad_r = ~rm_c
        if om_c.flags.writeable:
            om_c[:, bad_r, :] = 0
        if b_c.flags.writeable:
            b_c[:, bad_r, :] = 0
        if d_c is not None and d_c.flags.writeable:
            d_c[:, bad_r, :] = 0
    if not all_c:
        bad_c = ~cm
        if om_c.flags.writeable:
            om_c[:, :, bad_c] = 0
        if b_c.flags.writeable:
            b_c[:, :, bad_c] = 0
        if d_c is not None and d_c.flags.writeable:
            d_c[:, :, bad_c] = 0
    return _validate_pole_chunk(om_c, b_c, d_c)


def _validate_pole_chunk(
    om_c: np.ndarray, b_c: np.ndarray, d_c: np.ndarray | None,
) -> tuple[int, int]:
    """Return ``(n_nonfinite, n_bad_live_omega)`` for one host pole chunk."""
    om_is_c = np.iscomplexobj(om_c)
    if (
        _array_all_finite(om_c)
        and _array_all_finite(b_c)
        and (d_c is None or _array_all_finite(d_c))
    ):
        bad_om = (
            ((om_c.real <= 0.0) | (om_c.imag > 0.0))
            if om_is_c else (om_c <= 0.0)
        )
        if not np.any(bad_om):
            return 0, 0
        b_bad = b_c[bad_om]
        if d_c is None:
            return 0, int(np.count_nonzero(_nonzero_mask_finite(b_bad)))
        d_bad = d_c[bad_om]
        live_bad = _nonzero_mask_finite(b_bad + d_bad) | _nonzero_mask_finite(b_bad - d_bad)
        return 0, int(np.count_nonzero(live_bad))

    # Rare non-finite error path: exact elementwise counts (NaN/Inf safe).
    b_is_c = np.iscomplexobj(b_c)
    finite = (
        (np.isfinite(om_c.real) & np.isfinite(om_c.imag))
        if om_is_c else np.isfinite(om_c)
    )
    finite = finite & (
        (np.isfinite(b_c.real) & np.isfinite(b_c.imag))
        if b_is_c else np.isfinite(b_c)
    )
    if d_c is None:
        live = np.abs(b_c) > 0.0
    else:
        d_is_c = np.iscomplexobj(d_c)
        finite = finite & (
            (np.isfinite(d_c.real) & np.isfinite(d_c.imag))
            if d_is_c else np.isfinite(d_c)
        )
        live = (np.abs(b_c + d_c) > 0.0) | (np.abs(b_c - d_c) > 0.0)
    bad_om = (
        ((om_c.real <= 0.0) | (om_c.imag > 0.0))
        if om_is_c else (om_c <= 0.0)
    )
    return int(np.count_nonzero(~finite)), int(np.count_nonzero(live & bad_om))


def _census_pole_chunk(
    om_c: np.ndarray,
    b_c: np.ndarray,
    d_c: np.ndarray | None,
    sel_bounds: tuple[np.ndarray, ...],
    real_g_ok: tuple[bool, ...],
):
    """Exact per-chunk pole census with clean-chunk & selector-range short-circuits."""
    n_sel = len(sel_bounds)
    has_sel = np.zeros(n_sel, dtype=bool)
    a_min = np.full(n_sel, np.inf, dtype=np.float64)
    a_max = np.full(n_sel, -np.inf, dtype=np.float64)
    g_min = np.full(n_sel, np.inf, dtype=np.float64)
    g_max = np.full(n_sel, -np.inf, dtype=np.float64)
    om_is_c = np.iscomplexobj(om_c)

    fast_ok = _array_all_finite(om_c) and _array_all_finite(b_c)
    if fast_ok and d_c is not None:
        fast_ok = _array_all_finite(d_c)
    cached_pm = None
    if fast_ok:
        nf_om = nf_b = nf_d = nf_bres = 0
        if d_c is None:
            live = _nonzero_mask_finite(b_c)
        else:
            plus = b_c + d_c
            minus = b_c - d_c
            if _array_all_finite(plus) and _array_all_finite(minus):
                live = _nonzero_mask_finite(plus) | _nonzero_mask_finite(minus)
            else:
                cached_pm = (plus, minus)
                fast_ok = False
    if fast_ok:
        a_c = om_c.real if om_is_c else om_c
        if bool(live.all()):
            a_live = a_c.ravel()
            g_live = (-om_c.imag).ravel() if om_is_c else None
        else:
            a_live = a_c[live]
            g_live = (-om_c.imag[live]) if om_is_c else None
        if a_live.size == 0:
            return 0, 0, 0, 0, 0, has_sel, a_min, a_max, g_min, g_max
        a_lo = float(a_live.min())
        a_hi = float(a_live.max())
        if om_is_c:
            g_lo = float(g_live.min())
            g_hi = float(g_live.max())
            n_bad = (
                0 if (a_lo > 0.0 and g_lo >= 0.0)
                else int(np.count_nonzero((a_live <= 0.0) | (g_live < 0.0)))
            )
            for s_idx, bnd in enumerate(sel_bounds):
                if (
                    a_hi <= bnd[0] or a_lo > bnd[1]
                    or g_hi < bnd[2] or g_hi <= bnd[3]
                    or g_lo >= bnd[4] or g_lo > bnd[5]
                ):
                    continue
                if (
                    a_lo > bnd[0] and a_hi <= bnd[1]
                    and g_lo >= bnd[2] and g_lo > bnd[3]
                    and g_hi < bnd[4] and g_hi <= bnd[5]
                ):
                    has_sel[s_idx] = True
                    a_min[s_idx], a_max[s_idx] = a_lo, a_hi
                    g_min[s_idx], g_max[s_idx] = g_lo, g_hi
                    continue
                m = (
                    (a_live > bnd[0]) & (a_live <= bnd[1])
                    & (g_live >= bnd[2]) & (g_live > bnd[3])
                    & (g_live < bnd[4]) & (g_live <= bnd[5])
                )
                if np.any(m):
                    has_sel[s_idx] = True
                    am = a_live[m]
                    gm = g_live[m]
                    a_min[s_idx], a_max[s_idx] = float(am.min()), float(am.max())
                    g_min[s_idx], g_max[s_idx] = float(gm.min()), float(gm.max())
        else:
            n_bad = 0 if a_lo > 0.0 else int(np.count_nonzero(a_live <= 0.0))
            for s_idx, bnd in enumerate(sel_bounds):
                if not real_g_ok[s_idx] or a_hi <= bnd[0] or a_lo > bnd[1]:
                    continue
                if a_lo > bnd[0] and a_hi <= bnd[1]:
                    has_sel[s_idx] = True
                    a_min[s_idx], a_max[s_idx] = a_lo, a_hi
                    g_min[s_idx], g_max[s_idx] = 0.0, 0.0
                    continue
                m = (a_live > bnd[0]) & (a_live <= bnd[1])
                if np.any(m):
                    has_sel[s_idx] = True
                    am = a_live[m]
                    a_min[s_idx], a_max[s_idx] = float(am.min()), float(am.max())
                    g_min[s_idx], g_max[s_idx] = 0.0, 0.0
        return nf_om, nf_b, nf_d, nf_bres, n_bad, has_sel, a_min, a_max, g_min, g_max

    # Rare non-finite error path: exact elementwise accounting.
    b_is_c = np.iscomplexobj(b_c)
    fin_om = (
        (np.isfinite(om_c.real) & np.isfinite(om_c.imag))
        if om_is_c else np.isfinite(om_c)
    )
    nf_om = int(np.count_nonzero(~fin_om))
    fin_b = (
        (np.isfinite(b_c.real) & np.isfinite(b_c.imag))
        if b_is_c else np.isfinite(b_c)
    )
    nf_b = int(np.count_nonzero(~fin_b))
    nf_d = 0
    if d_c is None:
        b_res_c = b_c
        fin_bres = fin_b
    else:
        d_is_c = np.iscomplexobj(d_c)
        fin_d = (
            (np.isfinite(d_c.real) & np.isfinite(d_c.imag))
            if d_is_c else np.isfinite(d_c)
        )
        nf_d = int(np.count_nonzero(~fin_d))
        if cached_pm is not None:
            plus, minus = cached_pm
        else:
            plus = b_c + d_c
            minus = b_c - d_c
        b_res_c = np.where(np.abs(plus) > 0.0, plus, minus)
        fin_bres = (
            (np.isfinite(b_res_c.real) & np.isfinite(b_res_c.imag))
            if np.iscomplexobj(b_res_c) else np.isfinite(b_res_c)
        )
    nf_bres = int(np.count_nonzero(~fin_bres))
    live = fin_bres & (np.abs(b_res_c) > 0.0)
    a_c = om_c.real if om_is_c else om_c
    if om_is_c:
        g_c = -om_c.imag
        n_bad = int(np.count_nonzero(live & ((a_c <= 0.0) | (g_c < 0.0))))
    else:
        n_bad = int(np.count_nonzero(live & (a_c <= 0.0)))
    a_live = a_c[live]
    if a_live.size > 0:
        if om_is_c:
            g_live = g_c[live]
            for s_idx, bnd in enumerate(sel_bounds):
                m = (
                    (a_live > bnd[0]) & (a_live <= bnd[1])
                    & (g_live >= bnd[2]) & (g_live > bnd[3])
                    & (g_live < bnd[4]) & (g_live <= bnd[5])
                )
                if np.any(m):
                    has_sel[s_idx] = True
                    am = a_live[m]
                    gm = g_live[m]
                    a_min[s_idx], a_max[s_idx] = float(am.min()), float(am.max())
                    g_min[s_idx], g_max[s_idx] = float(gm.min()), float(gm.max())
        else:
            for s_idx, bnd in enumerate(sel_bounds):
                if not real_g_ok[s_idx]:
                    continue
                m = (a_live > bnd[0]) & (a_live <= bnd[1])
                if np.any(m):
                    has_sel[s_idx] = True
                    am = a_live[m]
                    a_min[s_idx], a_max[s_idx] = float(am.min()), float(am.max())
                    g_min[s_idx], g_max[s_idx] = 0.0, 0.0
    return nf_om, nf_b, nf_d, nf_bres, n_bad, has_sel, a_min, a_max, g_min, g_max


class MemoryPoleSource:
    """Fitted poles handed to the Sigma executor in memory: PoleReader's batch interface, no store.

    Fields are ``(n_p, n_q, n_mu_pad, n_mu_pad)`` in Ry on ``P(None, None,
    'x', 'y')``, with the full-BZ q axis.  Entries past ``n_mu_logical`` (or
    inactive slots of ``active_mask`` when ``already_packed=True``) are zeroed
    once here; that is what the store round trip gave, since the store keeps
    only the logical extent and its reads zero-fill the padding.  Batches are
    device slices of the resident fields.  Nothing is gathered, copied to host,
    or written. ``consume=True`` transfers the input buffers to the pad-safe
    fields; callers must not read them afterward.  ``already_packed=True``
    declares that the fields already live in ``meta.mu_basis``'s packed
    centroid order so the executor skips redundant unpack/repack round trips.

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
                 provenance, q_wedge=None, axis=None, consume=False,
                 already_packed=False, active_mask=None, host_staged=False,
                 owns_disk_spills: bool | None = None):
        from common import collectives as _coll
        from file_io.mpa_store import refuse_bad_pole_fields
        from runtime.padding import padded_mu_extent

        self.host_staged = bool(host_staged)
        self.owns_disk_spills = False
        self.mesh_xy = mesh_xy
        self.already_packed = bool(already_packed)
        n_mu = int(axis.logical if n_mu_logical is None else n_mu_logical)
        sharding_4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        self._sharding_4d = sharding_4d

        if self.host_staged:
            if not (_coll.is_q_spill(Omega_p) and _coll.is_q_spill(B_p)):
                raise TypeError(
                    "MemoryPoleSource(host_staged=True) requires QSpillBase (QHostSpill/QDiskSpill) inputs for Omega/B"
                )
            if B_odd_p is not None and not _coll.is_q_spill(B_odd_p):
                raise TypeError(
                    "MemoryPoleSource(host_staged=True) requires QSpillBase or None for B_odd"
                )
            raw_shape = tuple(int(n) for n in Omega_p.shape)
            if len(raw_shape) != 3 or tuple(int(n) for n in B_p.shape) != raw_shape or (
                    B_odd_p is not None and tuple(int(n) for n in B_odd_p.shape) != raw_shape):
                raise ValueError(
                    "MemoryPoleSource(host_staged=True): Omega/B/B_odd QSpills must share "
                    f"one (n_q, mu, nu) shape; got {raw_shape}, {tuple(B_p.shape)}, "
                    f"{None if B_odd_p is None else tuple(B_odd_p.shape)}"
                )
            shape = (1, *raw_shape)
            sharding_3d = NamedSharding(mesh_xy, P(None, "x", "y"))
            if self.already_packed and active_mask is not None:
                mask_np = np.asarray(active_mask, dtype=bool)
                if mask_np.ndim != 1 or shape[2:] != (mask_np.size, mask_np.size):
                    raise ValueError(
                        f"MemoryPoleSource: packed mu extent {shape[2:]} does not match "
                        f"active_mask length {mask_np.size}"
                    )
                if int(np.count_nonzero(mask_np)) != n_mu:
                    raise ValueError(
                        f"MemoryPoleSource: active_mask has {int(np.count_nonzero(mask_np))} "
                        f"active slots; expected n_mu = {n_mu}"
                    )
                mask_1d = mask_np
            else:
                n_pad = int(padded_mu_extent(n_mu, mesh_xy) if axis is None else axis.carrier)
                if shape[2:] != (n_pad, n_pad):
                    raise ValueError(
                        f"MemoryPoleSource: mu extent {shape[2:]} is not the store's "
                        f"read extent ({n_pad}, {n_pad}) for n_mu = {n_mu}"
                    )
                mask_1d = np.arange(n_pad) < n_mu

            nq_tot = raw_shape[0]
            def _alloc_pole_dst(src, tag: str):
                if _coll.is_disk_spill(src):
                    return _coll.allocate_q_disk_spill(raw_shape, src.dtype, sharding_3d, tag=tag)
                return _coll.allocate_q_host_spill(raw_shape, src.dtype, sharding_3d)

            _owned_dsts: list = []
            om_dst = b_dst = d_dst = None
            try:
                if consume and not isinstance(Omega_p, _coll.QDiskSpillRowView) and not isinstance(B_p, _coll.QDiskSpillRowView) and (
                    B_odd_p is None or not isinstance(B_odd_p, _coll.QDiskSpillRowView)
                ):
                    om_dst, b_dst, d_dst = Omega_p, B_p, B_odd_p
                else:
                    om_dst = _alloc_pole_dst(Omega_p, "pole_om")
                    _owned_dsts.append(om_dst)
                    b_dst = _alloc_pole_dst(B_p, "pole_b")
                    _owned_dsts.append(b_dst)
                    if B_odd_p is not None:
                        d_dst = _alloc_pole_dst(B_odd_p, "pole_bodd")
                        _owned_dsts.append(d_dst)

                _can_cpu_mask = (
                    isinstance(Omega_p, _coll.QHostSpill)
                    and isinstance(B_p, _coll.QHostSpill)
                    and (B_odd_p is None or isinstance(B_odd_p, _coll.QHostSpill))
                    and Omega_p.sharding == sharding_3d
                    and B_p.sharding == sharding_3d
                    and (B_odd_p is None or B_odd_p.sharding == sharding_3d)
                    and set(mesh_xy.axis_names) == {"x", "y"}
                    and (int(mesh_xy.devices.size) == int(jax.device_count())
                         or _coll.process_count() <= 1)
                )
                if _can_cpu_mask:
                    idx_map = sharding_3d.addressable_devices_indices_map(raw_shape)
                    dev_masks = {}
                    for dev, slices in idx_map.items():
                        rm = mask_1d[slices[1]]
                        cm = mask_1d[slices[2]]
                        dev_masks[dev] = (rm, cm, bool(np.all(rm)), bool(np.all(cm)))

                    def _prepare_host_buf(buf, rm, cm, all_r, all_c, in_place: bool):
                        arr = np.asarray(buf)
                        if in_place:
                            if (all_r and all_c) or arr.flags.writeable:
                                return arr
                            # Read-only input with padding: check in threaded 16 MiB chunks so
                            # GPU-zeroed poles take 0 copies and 0 single-threaded host scans.
                            loc_r = int(arr.shape[1])
                            loc_c = int(arr.shape[2])
                            step_r = max(1, (16 << 20) // max(1, loc_c * int(arr.dtype.itemsize)))
                            chk_tasks = [
                                (arr[:, r0:min(loc_r, r0 + step_r), :],
                                 rm[r0:min(loc_r, r0 + step_r)], cm, all_r, all_c)
                                for r0 in range(0, loc_r, step_r)
                            ]
                            nw_chk = _cpu_pool_workers(len(chk_tasks), int(arr.nbytes))
                            if nw_chk > 1:
                                with ThreadPoolExecutor(max_workers=nw_chk) as pool:
                                    dirty = any(pool.map(lambda t: _pad_chunk_has_nonzero(*t), chk_tasks))
                            else:
                                dirty = any(_pad_chunk_has_nonzero(*t) for t in chk_tasks)
                            if not dirty:
                                return arr
                        out_arr = np.empty(arr.shape, dtype=arr.dtype, order="C")
                        _coll._parallel_copy_2d(out_arr, arr)
                        return out_arr

                    _CPU_CHUNK_BYTES = 16 * 1024 * 1024
                    local_counts = np.zeros((nq_tot, 2), dtype=np.int64)
                    val_tasks: list[tuple] = []
                    total_scan_bytes = 0
                    for q in range(nq_tot):
                        om_slot = Omega_p.q_shards[q]
                        b_slot = B_p.q_shards[q]
                        d_slot = None if B_odd_p is None else B_odd_p.q_shards[q]
                        if om_slot is None or b_slot is None or (B_odd_p is not None and d_slot is None):
                            raise RuntimeError(
                                f"QHostSpill slot q={q} is unallocated or was already released"
                            )
                        if not consume:
                            om_dst.q_shards[q] = {}
                            b_dst.q_shards[q] = {}
                            if d_dst is not None:
                                d_dst.q_shards[q] = {}
                        for dev, om_buf in om_slot.items():
                            rm, cm, all_r, all_c = dev_masks[dev]
                            om_arr = _prepare_host_buf(om_buf, rm, cm, all_r, all_c, bool(consume))
                            b_arr = _prepare_host_buf(b_slot[dev], rm, cm, all_r, all_c, bool(consume))
                            d_arr = (
                                None if d_slot is None else
                                _prepare_host_buf(d_slot[dev], rm, cm, all_r, all_c, bool(consume))
                            )
                            om_dst.q_shards[q][dev] = om_arr
                            b_dst.q_shards[q][dev] = b_arr
                            if d_dst is not None and d_arr is not None:
                                d_dst.q_shards[q][dev] = d_arr

                            local_rows = int(om_arr.shape[1])
                            local_cols = int(om_arr.shape[2])
                            chunk_rows = max(1, _CPU_CHUNK_BYTES // max(1, local_cols * 16))
                            total_scan_bytes += (
                                int(om_arr.nbytes) + int(b_arr.nbytes)
                                + (0 if d_arr is None else int(d_arr.nbytes))
                            )
                            need_zero = (
                                (not all_r or not all_c)
                                and (
                                    om_arr.flags.writeable
                                    or b_arr.flags.writeable
                                    or (d_arr is not None and d_arr.flags.writeable)
                                )
                            )
                            for r0 in range(0, local_rows, chunk_rows):
                                r1 = min(local_rows, r0 + chunk_rows)
                                val_tasks.append((
                                    q,
                                    om_arr[:, r0:r1, :],
                                    b_arr[:, r0:r1, :],
                                    None if d_arr is None else d_arr[:, r0:r1, :],
                                    rm[r0:r1],
                                    cm,
                                    True if not need_zero else all_r,
                                    True if not need_zero else all_c,
                                ))
                    n_workers = _cpu_pool_workers(len(val_tasks), total_scan_bytes)
                    if n_workers > 1:
                        with ThreadPoolExecutor(max_workers=n_workers) as pool:
                            val_results = list(
                                pool.map(
                                    lambda t: _zero_and_validate_pole_chunk(
                                        t[1], t[2], t[3], t[4], t[5], t[6], t[7]
                                    ),
                                    val_tasks,
                                )
                            )
                    else:
                        val_results = [
                            _zero_and_validate_pole_chunk(
                                t[1], t[2], t[3], t[4], t[5], t[6], t[7]
                            )
                            for t in val_tasks
                        ]
                    for (q, *_), (nf_c, bc_c) in zip(val_tasks, val_results):
                        local_counts[q, 0] += nf_c
                        local_counts[q, 1] += bc_c
                    local_totals = np.asarray(
                        [int(local_counts[:, 0].sum()), int(local_counts[:, 1].sum())],
                        dtype=np.int64,
                    )
                    global_totals = np.sum(
                        _coll.all_gather_processes(local_totals), axis=0, dtype=np.int64)
                    if int(global_totals[0]) or int(global_totals[1]):
                        global_counts = np.sum(
                            _coll.all_gather_processes(local_counts), axis=0, dtype=np.int64)
                        for q in range(nq_tot):
                            where = f"MemoryPoleSource[host_staged, q={q}]"
                            n_nf = int(global_counts[q, 0])
                            n_bc = int(global_counts[q, 1])
                            if n_nf:
                                raise ValueError(
                                    f"{where} refuses {n_nf} non-finite pole/residue elements")
                            if n_bc:
                                raise ValueError(
                                    f"{where} refuses {n_bc} live poles with Re Omega <= 0 "
                                    "or Im Omega > 0")
                else:
                    if self.already_packed and active_mask is not None:
                        mask_dev = device_put_process_local_cached(
                            mask_1d, NamedSharding(mesh_xy, P()))
                        keep_fn = _active_mu_fn(sharding_3d, True)
                        keep_extra = (mask_dev,)
                    else:
                        keep_fn = _logical_mu_fn(sharding_3d, n_mu, True)
                        keep_extra = ()
                    for q in range(nq_tot):
                        om_q = keep_fn(_coll.slice_host_spill(Omega_p, q, q + 1), *keep_extra)
                        b_q = keep_fn(_coll.slice_host_spill(B_p, q, q + 1), *keep_extra)
                        d_q = (
                            None if B_odd_p is None else
                            keep_fn(_coll.slice_host_spill(B_odd_p, q, q + 1), *keep_extra)
                        )
                        refuse_bad_pole_fields(
                            om_q[None], b_q[None], None if d_q is None else d_q[None],
                            where=f"MemoryPoleSource[host_staged, q={q}]",
                        )
                        _coll.write_q_host_slice(om_dst, q, om_q, delete=True)
                        _coll.write_q_host_slice(b_dst, q, b_q, delete=True)
                        if d_dst is not None and d_q is not None:
                            _coll.write_q_host_slice(d_dst, q, d_q, delete=True)
                    for _dst in (om_dst, b_dst, d_dst):
                        if _dst is not None and _coll.is_disk_spill(_dst):
                            _dst.flush(agree=True)
            except BaseException:
                for _od in _owned_dsts:
                    _coll.release_host_spill(_od)
                raise
            self.Omega = om_dst
            self.B = b_dst
            self.B_odd = d_dst
            _has_owned_disk = any(_coll.is_disk_spill(x) for x in _owned_dsts)
            self.owns_disk_spills = bool(owns_disk_spills) if owns_disk_spills is not None else _has_owned_disk
        else:
            shape = tuple(int(n) for n in Omega_p.shape)
            if len(shape) != 4 or tuple(B_p.shape) != shape or (
                    B_odd_p is not None and tuple(B_odd_p.shape) != shape):
                raise ValueError(
                    "MemoryPoleSource: Omega/B/B_odd must share one "
                    f"(n_p, n_q, mu, nu) shape; got {shape}, {tuple(B_p.shape)}, "
                    f"{None if B_odd_p is None else tuple(B_odd_p.shape)}")
            if self.already_packed and active_mask is not None:
                mask_np = np.asarray(active_mask, dtype=bool)
                if mask_np.ndim != 1 or shape[2:] != (mask_np.size, mask_np.size):
                    raise ValueError(
                        f"MemoryPoleSource: packed mu extent {shape[2:]} does not match "
                        f"active_mask length {mask_np.size}")
                if int(np.count_nonzero(mask_np)) != n_mu:
                    raise ValueError(
                        f"MemoryPoleSource: active_mask has {int(np.count_nonzero(mask_np))} "
                        f"active slots; expected n_mu = {n_mu}")
                mask_dev = device_put_process_local_cached(
                    mask_np, NamedSharding(mesh_xy, P()))
                keep_fn = _active_mu_fn(sharding_4d, consume)
                keep_extra = (mask_dev,)
            else:
                n_pad = int(padded_mu_extent(n_mu, mesh_xy) if axis is None else axis.carrier)
                if shape[2:] != (n_pad, n_pad):
                    raise ValueError(
                        f"MemoryPoleSource: mu extent {shape[2:]} is not the store's "
                        f"read extent ({n_pad}, {n_pad}) for n_mu = {n_mu}")
                keep_fn = _logical_mu_fn(sharding_4d, n_mu, consume)
                keep_extra = ()

            def field(a, *, consume=consume):
                if a is None:
                    return None
                out = _run_priced(keep_fn, a, *keep_extra, mesh=mesh_xy,
                                  label="Sigma logical pole mask")
                if consume:
                    out.block_until_ready()
                    if not a.is_deleted():
                        a.delete()
                return out
            self.Omega = field(Omega_p)
            self.B = field(B_p)
            self.B_odd = field(B_odd_p)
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

    def summarize_host_staged(self, branches, *, regularization_width_ry, edge_factor,
                              extra_edges=None):
        """Exact pole census over host-staged QHostSpill poles (0 B H2D on disjoint P(None,'x','y'))."""
        from common import collectives as _coll
        from .sigma_windows import _geometry

        if not self.host_staged:
            raise RuntimeError("summarize_host_staged called on resident MemoryPoleSource")
        nq = int(self.Omega.shape[0])
        _can_cpu_census = (
            isinstance(self.Omega, _coll.QHostSpill)
            and isinstance(self.B, _coll.QHostSpill)
            and (self.B_odd is None or isinstance(self.B_odd, _coll.QHostSpill))
            and getattr(self.Omega.sharding, "mesh", None) == self.mesh_xy
            and getattr(self.Omega.sharding, "spec", None) == P(None, "x", "y")
            and self.B.sharding == self.Omega.sharding
            and (self.B_odd is None or self.B_odd.sharding == self.Omega.sharding)
            and set(self.mesh_xy.axis_names) == {"x", "y"}
            and (int(self.mesh_xy.devices.size) == int(jax.device_count())
                 or _coll.process_count() <= 1)
        )
        if _can_cpu_census:
            if self.B.shape != self.Omega.shape:
                raise ValueError("Omega_poles and B_poles must have identical shapes")
            _omega_max, _eta, _edges, selectors = _geometry(
                branches, regularization_width_ry, edge_factor)
            if extra_edges:
                for edge in extra_edges:
                    for key, sel_b in pole_edge_selectors(edge):
                        selectors[key] = sel_b
            sel_names = tuple(selectors.keys())
            sel_bounds = tuple(np.asarray(selectors[k], dtype=np.float64) for k in sel_names)
            real_g_ok = tuple(
                bool(0.0 >= bnd[2] and 0.0 > bnd[3] and 0.0 < bnd[4] and 0.0 <= bnd[5])
                for bnd in sel_bounds
            )
            n_sel = len(sel_names)
            nf_om = nf_b = nf_d = nf_bres = n_bad = 0
            has_sel = np.zeros(n_sel, dtype=bool)
            a_min = np.full(n_sel, np.inf, dtype=np.float64)
            a_max = np.full(n_sel, -np.inf, dtype=np.float64)
            g_min = np.full(n_sel, np.inf, dtype=np.float64)
            g_max = np.full(n_sel, -np.inf, dtype=np.float64)
            _CPU_CHUNK_BYTES = 16 * 1024 * 1024

            census_tasks: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
            total_census_bytes = 0
            for q in range(nq):
                om_slot = self.Omega.q_shards[q]
                b_slot = self.B.q_shards[q]
                d_slot = None if self.B_odd is None else self.B_odd.q_shards[q]
                if om_slot is None or b_slot is None or (self.B_odd is not None and d_slot is None):
                    raise RuntimeError(
                        f"QHostSpill slot q={q} is unallocated or was already released"
                    )
                for dev, om_buf in om_slot.items():
                    om_arr = np.asarray(om_buf)
                    b_arr = np.asarray(b_slot[dev])
                    d_arr = None if d_slot is None else np.asarray(d_slot[dev])
                    local_rows = int(om_arr.shape[1])
                    local_cols = int(om_arr.shape[2])
                    chunk_rows = max(1, _CPU_CHUNK_BYTES // max(1, local_cols * 16))
                    total_census_bytes += (
                        int(om_arr.nbytes) + int(b_arr.nbytes)
                        + (0 if d_arr is None else int(d_arr.nbytes))
                    )
                    for r0 in range(0, local_rows, chunk_rows):
                        r1 = min(local_rows, r0 + chunk_rows)
                        census_tasks.append((
                            om_arr[:, r0:r1, :],
                            b_arr[:, r0:r1, :],
                            None if d_arr is None else d_arr[:, r0:r1, :],
                        ))
            n_workers = _cpu_pool_workers(len(census_tasks), total_census_bytes)
            if n_workers > 1:
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    census_results = list(pool.map(
                        lambda t: _census_pole_chunk(t[0], t[1], t[2], sel_bounds, real_g_ok),
                        census_tasks,
                    ))
            else:
                census_results = [
                    _census_pole_chunk(t[0], t[1], t[2], sel_bounds, real_g_ok)
                    for t in census_tasks
                ]
            for (c_nf_om, c_nf_b, c_nf_d, c_nf_bres, c_n_bad,
                 c_has, c_amin, c_amax, c_gmin, c_gmax) in census_results:
                nf_om += c_nf_om
                nf_b += c_nf_b
                nf_d += c_nf_d
                nf_bres += c_nf_bres
                n_bad += c_n_bad
                if n_sel and bool(np.any(c_has)):
                    has_sel |= c_has
                    np.minimum(a_min, c_amin, out=a_min)
                    np.maximum(a_max, c_amax, out=a_max)
                    np.minimum(g_min, c_gmin, out=g_min)
                    np.maximum(g_max, c_gmax, out=g_max)

            # Fuse error counts (row 0) and per-selector bounds (rows 1..n_sel)
            # into ONE process all-gather.
            payload_local = np.empty((n_sel + 1, 5), dtype=np.float64)
            payload_local[0] = (nf_om, nf_b, nf_d, nf_bres, n_bad)
            if n_sel:
                payload_local[1:, 0] = has_sel.astype(np.float64)
                payload_local[1:, 1] = a_min
                payload_local[1:, 2] = a_max
                payload_local[1:, 3] = g_min
                payload_local[1:, 4] = g_max
            all_payload = _coll.all_gather_processes(payload_local)
            counts_glob = np.sum(all_payload[:, 0, :], axis=0, dtype=np.float64)
            bad_ds = []
            if int(counts_glob[0]):
                bad_ds.append("Omega_p")
            if int(counts_glob[1]):
                bad_ds.append("B_p")
            if self.B_odd is not None and int(counts_glob[2]):
                bad_ds.append("B_odd_p")
            if bad_ds:
                raise ValueError(
                    "MPA streamed pole slab contains non-finite payload before window "
                    f"planning/execution: pole_range=[0,1), datasets={bad_ds}"
                )
            if int(counts_glob[3]):
                raise ValueError(f"MPA fit contains {int(counts_glob[3])} nonfinite residues")
            if int(counts_glob[4]):
                raise ValueError(
                    f"MPA fit contains {int(counts_glob[4])} unsupported live poles with "
                    "Re Omega <= 0 or Im Omega > 0"
                )
            all_stats = all_payload[:, 1:, :]
            merged: dict = {}
            for s_idx, name in enumerate(sel_names):
                if not bool(np.any(all_stats[:, s_idx, 0] > 0.5)):
                    merged[name] = None
                else:
                    merged[name] = (
                        float(np.min(all_stats[:, s_idx, 1])),
                        float(np.max(all_stats[:, s_idx, 2])),
                        float(np.min(all_stats[:, s_idx, 3])),
                        float(np.max(all_stats[:, s_idx, 4])),
                    )
            return ((0, merged),)

        merged = {}
        for q in range(nq):
            om_q = _coll.slice_host_spill(self.Omega, q, q + 1)[None, ...]
            b_q = _coll.slice_host_spill(self.B, q, q + 1)[None, ...]
            d_q = (
                None if self.B_odd is None else
                _coll.slice_host_spill(self.B_odd, q, q + 1)[None, ...]
            )
            _refuse_nonfinite_pole_slab(0, om_q, b_q, d_q)
            b_res_q = _geometry_residue(b_q, d_q)
            slab_q = summarize_sigma_poles(
                om_q, b_res_q, branches,
                regularization_width_ry=regularization_width_ry,
                edge_factor=edge_factor, pole_offset=0,
            )
            if extra_edges:
                slab_q = _augment_mpa_pole_summaries(slab_q, om_q, b_res_q, extra_edges)
            merged = _merge_pole_summary(merged, slab_q[0][1])
            for arr in (om_q, b_q, d_q, b_res_q):
                if isinstance(arr, jax.Array) and not arr.is_deleted():
                    arr.delete()
        return ((0, merged),)

    def read_row_slab(self, slab_start: int, slab_rows: int, *, include_odd: bool = True,
                      consume: bool = False):
        """Stage one local-row slab ``[slab_start, slab_start + slab_rows)`` to devices."""
        if not self.host_staged:
            raise RuntimeError("read_row_slab called on resident MemoryPoleSource")
        if self.Omega is None or self.B is None:
            raise RuntimeError("MemoryPoleSource: host-staged poles were already released")
        om_s = None
        b_s = None
        d_s = None
        try:
            om_s = _q_host_spill_row_slab(
                self.Omega, slab_start, slab_rows, self._sharding_4d, consume=consume)
            b_s = _q_host_spill_row_slab(
                self.B, slab_start, slab_rows, self._sharding_4d, consume=consume)
            d_s = (
                _q_host_spill_row_slab(
                    self.B_odd, slab_start, slab_rows, self._sharding_4d, consume=consume)
                if (include_odd and self.B_odd is not None) else None
            )
            return om_s, b_s, d_s
        except BaseException:
            for arr in (d_s, b_s, om_s):
                if isinstance(arr, jax.Array) and not arr.is_deleted():
                    arr.delete()
            raise

    def read_subtile_2d(self, rs: int, S_mu: int, cs: int, S_nu: int, *,
                        include_odd: bool = True, consume: bool = False):
        """Stage one 2D sub-tile ``[rs:rs+S_mu, cs:cs+S_nu]`` from QHostSpill in ``<= 512 MiB`` strips."""
        if not self.host_staged:
            raise RuntimeError("read_subtile_2d called on resident MemoryPoleSource")
        if self.Omega is None or self.B is None:
            raise RuntimeError("MemoryPoleSource: host-staged poles were already released")
        om_s = None
        b_s = None
        d_s = None
        try:
            om_s = _q_host_spill_subtile_2d(
                self.Omega, rs, S_mu, cs, S_nu, self._sharding_4d, consume=consume)
            b_s = _q_host_spill_subtile_2d(
                self.B, rs, S_mu, cs, S_nu, self._sharding_4d, consume=consume)
            d_s = (
                _q_host_spill_subtile_2d(
                    self.B_odd, rs, S_mu, cs, S_nu, self._sharding_4d, consume=consume)
                if (include_odd and self.B_odd is not None) else None
            )
            return om_s, b_s, d_s
        except BaseException:
            for arr in (d_s, b_s, om_s):
                if isinstance(arr, jax.Array) and not arr.is_deleted():
                    arr.delete()
            raise

    def release(self):
        """Delete resident device or host-staged pole buffers once their final consumer finishes."""
        from common import collectives as _coll
        for name in ("Omega", "B", "B_odd"):
            _coll.release_host_spill(getattr(self, name, None))
            setattr(self, name, None)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read(self, pole_slice=None, *, unfold=False, return_sharded=False,
             to_unit=None, include_odd=False, consume=False):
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
        if self.host_staged:
            if self.Omega is None or self.B is None:
                raise RuntimeError("MemoryPoleSource: host-staged poles were already released")
            px = int(self.mesh_xy.shape["x"])
            local_rows = int(self.Omega.shape[1]) // px
            do_consume = bool(consume and int(hi) >= int(self.n_poles))
            om_full, b_full, d_full = self.read_row_slab(
                0, local_rows, include_odd=include_odd, consume=do_consume)
            if do_consume:
                self.release()
            take = ((lambda x: x) if (lo, hi) == (0, self.n_poles)
                    else (lambda x: x[lo:hi]))
            return take(om_full), take(b_full), (None if d_full is None else take(d_full))
        take = ((lambda x: x) if (lo, hi) == (0, self.n_poles)
                else (lambda x: x[lo:hi]))
        B_odd = (take(self.B_odd)
                 if include_odd and self.B_odd is not None else None)
        return take(self.Omega), take(self.B), B_odd


from .poles import DiskPoleSource  # noqa: E402


_POLE_SOURCE_TYPES = (MemoryPoleSource, DiskPoleSource)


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
    _force_pole_slabs: int | None = None,
    _force_subtile_2d: tuple[int, int] | None = None,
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
    if consume_source and (not isinstance(fit_src, _POLE_SOURCE_TYPES)
                           or int(n_poles) != 1 or fit_src.n_poles != 1):
        raise ValueError("GATE sigma_source_final_read: consumed source must be a "
                         "fresh single-pole MemoryPoleSource/DiskPoleSource; keep consume_source=False "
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
        is_host_mem = isinstance(reader, _POLE_SOURCE_TYPES) and bool(reader.host_staged)
        ledger_r = getattr(reader, "ledger", {}) or {}
        if isinstance(reader, _POLE_SOURCE_TYPES):
            om_complex = bool(np.issubdtype(np.dtype(reader.Omega.dtype), np.complexfloating))
            has_odd_r = reader.B_odd is not None
            _nq_default = int(
                ledger_r.get(
                    "n_q",
                    reader.Omega.shape[0] if is_host_mem and len(reader.Omega.shape) == 3
                    else (reader.Omega.shape[1] if getattr(reader.Omega, "ndim", 0) >= 2 else 1),
                )
            )
        else:
            om_complex = True
            has_odd_r = bool(ledger_r.get("ordered_residues", False))
            _nq_default = (
                int(np.prod((meta.nkx, meta.nky, meta.nkz)))
                if all(hasattr(meta, a) for a in ("nkx", "nky", "nkz"))
                else int(getattr(meta, "nk_tot", 1))
            )
        p_meta = dict(
            n_q=int(ledger_r.get("n_q", _nq_default)),
            has_odd=has_odd_r,
            omega_is_complex=om_complex,
        )
        return _integrate_sigma_batches(
            wfns, () if is_host_mem else batches(reader), int(n_poles), plan, request, meta,
            mesh_xy, pole_batch_size=batch_size, brackets=brackets,
            band_counts=band_counts, odd_residue_off=odd_residue_off,
            q_wedge=q_wedge, tau_capacity=tau_capacity,
            tau_kernel_factory=tau_kernel_factory, omega_grid_ry=omega_grid_ry,
            keep_branches=keep_branches, matrix_counts=matrix_counts,
            print_fn=print_fn, consume_poles=consume_source,
            owns_batches=(not isinstance(reader, _POLE_SOURCE_TYPES)),
            already_packed=bool(getattr(reader, "already_packed", False)),
            host_pole_source=(reader if is_host_mem else None),
            pole_meta=p_meta,
            _force_pole_slabs=_force_pole_slabs,
            _force_subtile_2d=_force_subtile_2d)

    if isinstance(fit_src, (PoleReader, MemoryPoleSource, DiskPoleSource)):
        return run(fit_src)
    with open_pole_reader(fit_src, mesh_xy=mesh_xy) as reader:
        return run(reader)


def _insulator_branch_arrays(enk_sum, occ_sum, efermi_ry):
    enk_np = np.asarray(enk_sum, dtype=np.float64)
    occ_np = np.asarray(occ_sum, dtype=np.float64)
    energy = enk_np - float(efermi_ry)
    occupied = occ_np > 0.5
    return energy, -energy, ~occupied, occupied


def _metal_branch_arrays(enk_sum, f_sum, mu_ry):
    enk_np = np.asarray(enk_sum, dtype=np.float64)
    f_np = np.asarray(f_sum, dtype=np.float64)
    energy = enk_np - float(mu_ry)
    return energy, -energy, (f_np != 1.0), (f_np != 0.0), 1.0 - f_np, f_np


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
    f = np.asarray(occupation_state.f_kn, dtype=np.float64).reshape(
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


def _augment_mpa_pole_summaries(slab, Omega, B_res, extra_edges):
    """Attach exact shallow/deep extrema for extra per-piece pole edges (Ry)."""
    if not extra_edges:
        return slab
    augmented = [(int(pole), dict(ev)) for pole, ev in slab]
    keys, pending = [], []
    for edge in extra_edges:
        for key, sel_bounds in pole_edge_selectors(edge):
            keys.append(key)
            pending.append(_stats_all_poles(Omega, B_res, sel_bounds))
    for key, stats in zip(keys, jax.device_get(pending)):
        counts, a_lo, a_hi, g_lo, g_hi = (np.asarray(x) for x in stats)
        for local, (_pole, ev) in enumerate(augmented):
            ev[key] = (
                None if not int(counts[local]) else
                (float(a_lo[local]), float(a_hi[local]),
                 float(g_lo[local]), float(g_hi[local]))
            )
    return tuple(augmented)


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
    _force_pole_slabs: int | None = None,
    _force_subtile_2d: tuple[int, int] | None = None,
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
    if consume_source and (not isinstance(fit_src, _POLE_SOURCE_TYPES)
                           or fit_src.n_poles != 1 or odd_reference):
        raise ValueError("GATE sigma_source_final_read: want a fresh single-pole "
                         "MemoryPoleSource/DiskPoleSource and odd_reference=False; keep "
                         "consume_source=False for borrowed or repeated reads")
    if (request is None) == (omega_grid_ry is None):
        raise ValueError("compute_sigma_c_mpa_omega_grid: pass request (on shell) or "
                         "omega_grid_ry (the grid), not both")
    from gw.ppm_pipeline import _maybe_release_v_after_fit
    _maybe_release_v_after_fit()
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
    elif isinstance(fit_src, _POLE_SOURCE_TYPES):
        # In-memory / scratch-disk GN/HL/MPA poles: no store identity to check.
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
          fit_src if isinstance(fit_src, _POLE_SOURCE_TYPES) else
          open_pole_reader(fit_src, mesh_xy=mesh_xy)) as reader:
        # One bounded extrema census serves both routes.  In particular, the
        # production route does not read residues into a host histogram and
        # never constructs a sampled state-pole lattice.
        summaries = []
        certificate = None
        # A route without a pole census reuses rules across the run's plans.
        rule_scope = RUN_SCOPE
        extra_edges = crossing_pole_edges(
            branches, omega_grid_ry, regularization_width_ry,
            edge_factor=edge_factor, omega_group=omega_group)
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
                if extra_edges:
                    summaries = augment_tangential_pole_summaries(
                        summaries, frequencies, extra_edges)
                if scope is not None:
                    # The certificate boxes come from the same union, so the
                    # map's sector calls request one box set: the first fits
                    # it and the others hit (Fe 4^3: 3.3 s per later sector).
                    union_rows, union_counts = scope
                    union2 = np.ones((len(union_rows), max(1, max(map(len, union_rows)))))
                    for q, row in enumerate(union_rows):
                        union2[q, :len(row)] = np.sort(row)
                    union_counts_i64 = np.asarray(union_counts, np.int64)
                    union_freq = (
                        tangential_frequencies(union2, union_counts_i64)
                        if extra_edges else None
                    )
                    certificate = summarize_tangential_poles(
                        union2, union_counts_i64, branches,
                        regularization_width_ry=regularization_width_ry,
                        edge_factor=edge_factor)
                    if extra_edges:
                        certificate = augment_tangential_pole_summaries(
                            certificate, union_freq, extra_edges)
        if not tangential and isinstance(reader, _POLE_SOURCE_TYPES) and reader.host_staged:
            with timing.section("sigma.census"):
                summaries.extend(reader.summarize_host_staged(
                    branches,
                    regularization_width_ry=regularization_width_ry,
                    edge_factor=edge_factor,
                    extra_edges=extra_edges,
                ))
        elif not tangential:
            with timing.section("sigma.census"):
                for lo in range(0, n_poles, int(pole_batch_size)):
                    hi = min(lo + int(pole_batch_size), n_poles)
                    Omega, B, B_odd = reader.read(
                        slice(lo, hi), unfold=getattr(reader, "q_wedge", None) is None,
                        return_sharded=True, to_unit="Ry", include_odd=True)
                    _refuse_nonfinite_pole_slab(lo, Omega, B, B_odd)
                    B_res = _geometry_residue(B, B_odd)
                    slab = summarize_sigma_poles(
                        Omega, B_res, branches,
                        regularization_width_ry=regularization_width_ry,
                        edge_factor=edge_factor, pole_offset=lo)
                    if extra_edges:
                        slab = _augment_mpa_pole_summaries(slab, Omega, B_res, extra_edges)
                    summaries.extend(slab)
                    del Omega, B, B_odd, B_res
                    gc.collect()
        # Overlap Green operand placement compilation with CPU minimax rule planning.
        # Gate out host-staged pole sources: they take the 2D sub-tiled path so a
        # 1x1 "axis" compile is unused and _pre_subtile_faces would pin ~1 GB HBM.
        host_staged = (
            isinstance(reader, _POLE_SOURCE_TYPES) and bool(reader.host_staged)
        )
        _pre_subtile_faces = None
        if ((tangential or not host_staged)
                and _force_subtile_2d is None
                and tau_kernel_factory is None and sector_context is None
                and getattr(wfns, "green_parent", None) is not None):
            from gw.subtile_stream import _compiled_green_placement
            _pre_subtile_faces = _padded_sigma_faces(
                wfns, sigma_band_axis(int(wfns.slices.nb_sigma), mesh_xy, ansatz="dynamic"))
            _compiled_green_placement(mesh_xy, "axis", _pre_subtile_faces, ahead=True)
            if not tangential:
                _pre_subtile_faces = None
        # Rule fitting is its own timing row: on the Si b80/c504 deck the
        # cold fits took ~180 s of a 194 s "Sigma" stage while the tau
        # sweep took 6 s (2026-09-03, runs/DEV/122), and the table
        # could not tell them apart.
        with timing.section("sigma.rule_plan") as _sec_rp:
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
        log_sigma_rules(
            geometry,
            omega_grid_ry=omega_grid_ry,
            efermi_ev=float(efermi_ry) * RYD_TO_EV,
            elapsed_s=_sec_rp.elapsed,
        )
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
                            _compiled_green_placement,
                            _with_borrowed_green_faces,
                        )
                        from gw.ppm_accumulators import _device_window_runner
                        from lxkit import device_vendor, memory
                        from runtime.aot_memory import agreed_chunk, compiled_new_bytes

                        if request is None and (grid_ry is None or not np.asarray(grid_ry).size):
                            return
                        spec = _sigma_window_spec(
                            wfns, plan, request, grid_ry, mesh_xy,
                            brackets=band_brackets, matrix_counts=band_matrix_counts,
                            scalar_subtile=True, tau_capacity=geometry.get("sc_tau_capacity"))
                        if spec.tau_capacity <= 0:
                            return
                        vendor = device_vendor(mesh_xy.devices.flat[0])
                        is_gpu = vendor in ("cuda", "rocm")
                        is_cuda = vendor == "cuda"
                        placement = _compiled_green_placement(mesh_xy, "axis", _pre_subtile_faces)
                        placement_new = -agreed_chunk(-compiled_new_bytes(placement))
                        live_room_a = float(memory.room(bucketed=False)) if memory.run() else None
                        sum_layout = (
                            "axis"
                            if (live_room_a is None or placement_new <= live_room_a)
                            else "face"
                        )
                        if is_gpu and sum_layout != "axis":
                            # Tight GPU runs enter 2D sub-tile "axis" inside _integrate_sigma_batches;
                            # skip speculative 1D "face" compile-ahead.
                            return
                        if is_gpu:
                            # Gate speculative 1x1 "axis" compile-ahead on the real Stage-1
                            # 0.84*B - F headroom + w_1x1_extra check so tight GPU decks that
                            # will enter 2D sub-tiles do not wastefully compile unused 1x1 programs.
                            from common.gpu_utils import device_budget_bytes as _dev_budget_a
                            _budget_a = float(_dev_budget_a())
                            if _budget_a > 0.0:
                                _ranks_a = max(1, int(mesh_xy.size))
                                _py_a = max(1, int(mesh_xy.shape["y"]))
                                _wf_lay_a = str(getattr(wfns, "layout", "face") or "face")
                                _seen_fa: set[int] = set()
                                _f_a = 0.0
                                for _fa in _pre_subtile_faces:
                                    if _fa is not None and id(_fa) not in _seen_fa:
                                        _seen_fa.add(id(_fa))
                                        _sh_fa = getattr(_fa, "sharding", None)
                                        if _sh_fa is not None and hasattr(_sh_fa, "shard_shape"):
                                            _f_a += float(int(np.prod(_sh_fa.shard_shape(_fa.shape))) * int(_fa.dtype.itemsize))
                                        else:
                                            _f_a += float(int(_fa.size) * int(_fa.dtype.itemsize)) / float(_py_a if _wf_lay_a == "axis" else _ranks_a)
                                _res_syn_a = 0.0
                                for _ra in jax.tree.leaves(abs_syn.resident_operands()):
                                    _sh_ra = getattr(_ra, "sharding", None)
                                    if _sh_ra is not None and hasattr(_sh_ra, "shard_shape"):
                                        _res_syn_a += float(int(np.prod(_sh_ra.shard_shape(_ra.shape))) * int(_ra.dtype.itemsize))
                                    elif hasattr(_ra, "size") and hasattr(_ra, "dtype"):
                                        _res_syn_a += float(int(_ra.size) * int(_ra.dtype.itemsize)) / float(_ranks_a)
                                _f_tot_a = _f_a + _res_syn_a
                                _room_a = (
                                    min(_budget_a - _f_tot_a, live_room_a)
                                    if live_room_a is not None else (_budget_a - _f_tot_a)
                                )
                                _eff_live_a = (
                                    max(_f_tot_a, _budget_a - live_room_a)
                                    if live_room_a is not None else _f_tot_a
                                )
                                _gate_1x1_a = min(
                                    0.90 * max(0.0, _room_a),
                                    max(0.0, 0.84 * _budget_a - _eff_live_a),
                                )
                                _tan_sub_a = getattr(abs_syn, "_subtile_synth", None)
                                _tan_row_a = getattr(abs_syn, "_row_synth", None)
                                _n_rmu_a = int(spec.face_kwargs["face_shape"][2])
                                _nq_a = int(
                                    (_tan_sub_a or _tan_row_a or {}).get("nq", int(ledger["n_q_irr"]))
                                )
                                if _tan_row_a is not None:
                                    _b_max_a = max(int(p["count"]) for p in _tan_row_a["panels"])
                                    _col_a = max(0.0, _W_PAIR_TILES - 2.0) * 16.0 * float(_b_max_a)
                                    _const_a = (
                                        16.0 * float(_b_max_a) * float(_tan_row_a["width"])
                                        if _tan_row_a["layout"] == "axis" else 0.0
                                    )
                                    _px_a = max(1, int(mesh_xy.shape["x"]))
                                    _w_1x1_a = float(_n_rmu_a // _px_a) * (_col_a * float(_n_rmu_a // _py_a) + _const_a)
                                    _w_1x1_a = min(_w_1x1_a, float(_W_PAIR_TILES) * 16.0 * float(_nq_a) * float(_n_rmu_a) * float(_n_rmu_a) / float(_ranks_a))
                                else:
                                    _w_1x1_a = float(_W_PAIR_TILES) * 16.0 * float(_nq_a) * float(_n_rmu_a) * float(_n_rmu_a) / float(_ranks_a)
                                if (_w_1x1_a + float(placement_new)) > _gate_1x1_a:
                                    return
                        _mat_left = False
                        if sum_layout != "axis":
                            placement = _compiled_green_placement(
                                mesh_xy, sum_layout, _pre_subtile_faces,
                                materialize_left_face=_mat_left,
                            )
                        out_formats = getattr(placement, "output_formats", None)
                        placed_abs = (
                            jax.tree.map(lambda a, f: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=f),
                                         placement.out_info, out_formats)
                            if out_formats is not None else
                            jax.tree.map(lambda a: jax.ShapeDtypeStruct(
                                a.shape, a.dtype, sharding=getattr(a, "format", a.sharding)),
                                placement.out_info))
                        source_abs = jax.tree.map(
                            lambda a: jax.ShapeDtypeStruct(
                                a.shape, a.dtype, sharding=getattr(a, "format", a.sharding)),
                            _pre_subtile_faces)
                        prepared_abs = _with_borrowed_green_faces(
                            sum_layout, source_abs, placed_abs, materialized_left=_mat_left,
                        )

                        S = jax.ShapeDtypeStruct
                        out_sh, rep_sh = spec.output_sharding, spec.rep_sharding
                        abs_s = lambda sh, dt=jnp.complex128, s=rep_sh: S(
                            sh, dt, sharding=_default_format(len(sh), s))
                        if request is None and not spec.bracketed:
                            abs_total = abs_s(spec.acc_shape, s=out_sh)
                        else:
                            abs_total = tuple(
                                tuple(abs_s(sh, s=out_sh) for sh in grp) for grp in spec.acc_shape)
                        if request is None:
                            abs_coeff = abs_s((spec.tau_capacity, spec.omega.size))
                        else:
                            pad_c = int(spec.sigma_axis.carrier) - int(request.parent_ry.shape[-1])
                            own_sh = request.parent_index.shape[:-1] + (
                                int(request.parent_index.shape[-1]) + pad_c,)
                            om_sh = request.parent_ry.shape[:-1] + (
                                int(request.parent_ry.shape[-1]) + pad_c,)
                            abs_coeff = dict(
                                alpha=abs_s((spec.tau_capacity,)),
                                own=abs_s(own_sh, jnp.bool_),
                                scal=abs_s((4,)),
                                omega=abs_s(om_sh, np.asarray(request.parent_ry).dtype),
                            )
                        syn_tau = _build_scalar_synthesis_tau(
                            spec, abs_syn, prepared_abs, sum_layout, meta, mesh_xy)
                        t_pad_abs = abs_s((spec.tau_capacity,))
                        n_act_abs = abs_s((), jnp.int32)
                        e_ref_abs = abs_s((), jnp.float64)
                        anti_abs = abs_s((), jnp.bool_)
                        seen = set()
                        for r in plan:
                            k_fn = syn_tau.window_kernel(r.space)
                            sig = (id(k_fn), bool(r.band_weight is not None))
                            if sig in seen:
                                continue
                            seen.add(sig)
                            e_par = spec.k_unfold_plan.parent_rows(r.E_A)
                            m_par = spec.k_unfold_plan.parent_rows(r.window.mask_A)
                            e_abs = S(tuple(e_par.shape), e_par.dtype,
                                      sharding=(e_par.format if isinstance(e_par, jax.Array)
                                                else _default_format(e_par.ndim, rep_sh)))
                            sel_abs = abs_s(tuple(m_par.shape),
                                            jnp.float64 if r.band_weight is not None else jnp.bool_)
                            iv0 = np.ascontiguousarray(abs_syn.window_intervals(
                                r.pole_indices, r.bounds))
                            tau_args = syn_tau.window_arguments(
                                prepared_abs[0], prepared_abs[2], e_abs, sel_abs,
                                e_ref_abs, e_ref_abs, r.space, abs_s(iv0.shape, iv0.dtype))
                            run = _device_window_runner(
                                k_fn, out_sh, None, spec.reduce_fn,
                                bool(syn_tau.overlap) and is_cuda, spec.omega_axis,
                                spec.deferred_reduce,
                                lhs=bool(getattr(k_fn, "_uses_face_summa", False)))
                            _start_window_compile_ahead(
                                run, (abs_total, tuple(tau_args), t_pad_abs,
                                      abs_coeff, n_act_abs, n_act_abs, anti_abs))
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
                        keep_branches=keep_branches, print_fn=print_fn,
                        sector_label=(sector_context.get("sector_label")
                                      if isinstance(sector_context, dict) else None),
                        _force_pole_slabs=_force_pole_slabs,
                        _force_subtile_2d=_force_subtile_2d)
                except BaseException:
                    if owned:
                        synthesis.close()
                    raise
                if owned:
                    synthesis.close(total.sigma_c_kij)
                del synthesis
            else:
                _pre_subtile_faces = None
                total = integrate_sigma_store(
                    wfns, reader, n_poles, plan, request, meta, mesh_xy,
                    pole_batch_size=pole_batch_size, brackets=band_brackets,
                    band_counts=band_counts,
                    tau_capacity=geometry.get("sc_tau_capacity"),
                    tau_kernel_factory=tau_kernel_factory, omega_grid_ry=grid_ry,
                    keep_branches=keep_branches, matrix_counts=band_matrix_counts,
                    print_fn=print_fn,
                    consume_source=(consume_source and not (ordered_residues and odd_reference)),
                    _force_pole_slabs=_force_pole_slabs,
                    _force_subtile_2d=_force_subtile_2d)
            _pre_subtile_faces = None
        # odd_reference=False: the caller builds its own D=0 reference (the GN
        # arm does, in ppm_pipeline), so a second twin here would be a whole
        # extra sweep whose sigma_c_odd_kij nobody reads.
        try:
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
                print_fn=lambda *args, **kwargs: None,
                consume_source=consume_source,
                _force_pole_slabs=_force_pole_slabs,
                _force_subtile_2d=_force_subtile_2d)
            return _attach_ordered_odd_sigma(total, even)
        finally:
            clear_w_loads()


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
    "clear_w_loads",
    "compute_sigma_c_mpa_omega_grid",
    "integrate_sigma_store",
    "_attach_ordered_odd_sigma",
]
