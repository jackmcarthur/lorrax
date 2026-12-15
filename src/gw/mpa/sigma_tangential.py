"""Tangential W(tau) synthesis, little-group realization, and memory scheduling (L1 leaf)."""
from __future__ import annotations

import math
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common import timing
from common.collectives import device_put_process_local, device_put_process_local_cached
from common.log import get_logger
from runtime.padding import combined_divisor, padded_axis

from .sigma_windows import tangential_intervals

log = get_logger("gw")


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
@lru_cache(maxsize=16)
def _raw_partner_move_fn(mesh_xy):
    """Cached ``jit(shard_map(ppermute))`` moving raw partner tiles to transpose ranks."""
    from jax import shard_map
    p = int(mesh_xy.shape["x"])
    if int(mesh_xy.shape["y"]) != p:
        raise ValueError(f"raw_partner requires a square mesh, got {dict(mesh_xy.shape)}")
    perm = [(i * p + j, j * p + i) for i in range(p) for j in range(p) if i != j]
    spec = P(None, "x", "y")
    sharding = NamedSharding(mesh_xy, spec)

    def _move_raw_partner(t):
        return jax.lax.ppermute(t, ("x", "y"), perm)

    return jax.jit(
        shard_map(_move_raw_partner, mesh=mesh_xy, in_specs=spec, out_specs=spec,
                  check_vma=False),
        out_shardings=sharding,
    )


@lru_cache(maxsize=64)
def _slice_axis0_panel_program(sharding, width: int):
    """Cached ``dynamic_slice_in_dim(..., axis=0)`` preserving ``sharding`` across panels."""
    w = int(width)

    def _slice(a, start):
        return jax.lax.dynamic_slice_in_dim(a, start, w, axis=0)

    if sharding is None:
        return jax.jit(_slice)
    return jax.jit(_slice, out_shardings=sharding)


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
        p = int(mesh_xy.shape["x"])
        if int(mesh_xy.shape["y"]) != p:
            raise ValueError(f"raw_partner requires a square mesh, got {dict(mesh_xy.shape)}")
        if p == 1:
            return plus, plus
        spec = P(None, "x", "y")
        moved = _raw_partner_move_fn(mesh_xy)(plus)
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
        from common import collectives as _coll_st
        panel_factors, panel_poles = [], []
        _zero_i32 = np.int32(0)
        if local:
            # Both faces store the same physical b: read per panel (one panel on
            # local route) and free raw/intermediate arrays immediately before
            # batch_layout so VRAM never retains redundant full-Q copies.
            from distrib_la import batch_layout
            for panel in panels:
                lo, hi = panel["span"]
                x_raw, _, p_raw, _ = read_tangential_faces(
                    io, (lo, hi), meta=meta, header=header,
                    column_span=(0, kmax) if chunked else None,
                    orientations=("x",))
                x_sq = _squeeze_component_zero(mesh_xy)(x_raw)
                if x_sq is not x_raw:
                    _coll_st.release_host_spill(x_raw)
                del x_raw
                x_p = batch_layout(x_sq, mesh_xy)
                if x_p is not x_sq:
                    _coll_st.release_host_spill(x_sq)
                del x_sq
                pp = batch_layout(p_raw, mesh_xy)
                if pp is not p_raw:
                    _coll_st.release_host_spill(p_raw)
                del p_raw
                fx = (x_p, None)
                if chunked:
                    fx_c = (_chunk_major(mesh_xy, factor_specs[0], n_chunks, width)(x_p), None)
                    if fx_c[0] is not x_p:
                        _coll_st.release_host_spill(x_p)
                    pp_c = _chunk_major(mesh_xy, P(), n_chunks, width)(pp)
                    if pp_c is not pp:
                        _coll_st.release_host_spill(pp)
                    fx, pp = fx_c, pp_c
                panel_factors.append(fx)
                panel_poles.append(pp)
        else:
            from lxkit import memory
            # Read panel-by-panel and delete each raw face immediately after placement /
            # pole-major formatting so Stage-5 tangential Sigma never holds 3x full-Q
            # copies in VRAM simultaneously.
            for panel in panels:
                lo, hi = panel["span"]
                width_p = int(hi) - int(lo)
                x_raw, y_raw, pp, _ = read_tangential_faces(
                    io, (lo, hi), meta=meta, header=header,
                    column_span=(0, kmax) if chunked else None,
                    orientations=("x", "y"))
                if layout == "face" and not chunked:
                    memory.book(memory.priced(sum(
                        math.prod(NamedSharding(mesh_xy, spec).shard_shape(a.shape)) * a.dtype.itemsize
                        for spec, a in zip(factor_specs, (x_raw, y_raw))),
                        "factor faces placed beside the read faces", increment=True))
                    fx_x = _face_factor_panel(mesh_xy, factor_specs[0], width_p)(x_raw, _zero_i32)
                    if fx_x is not x_raw:
                        _coll_st.release_host_spill(x_raw)
                    del x_raw
                    fx_y = _face_factor_panel(mesh_xy, factor_specs[1], width_p)(y_raw, _zero_i32)
                    if fx_y is not y_raw:
                        _coll_st.release_host_spill(y_raw)
                    del y_raw
                    fx = (fx_x, fx_y)
                else:
                    memory.book(memory.priced(sum(
                        math.prod(NamedSharding(mesh_xy, spec).shard_shape(a.shape)) * a.dtype.itemsize
                        for spec, a in zip(factor_specs, (x_raw, y_raw))),
                        "factor faces placed beside the read faces", increment=True))
                    x_p = _placer(mesh_xy, factor_specs[0])(x_raw)
                    if x_p is not x_raw:
                        _coll_st.release_host_spill(x_raw)
                    del x_raw
                    y_p = _placer(mesh_xy, factor_specs[1])(y_raw)
                    if y_p is not y_raw:
                        _coll_st.release_host_spill(y_raw)
                    del y_raw
                    if chunked:
                        fx_x = _chunk_major(mesh_xy, factor_specs[0], n_chunks, width)(x_p)
                        if fx_x is not x_p:
                            _coll_st.release_host_spill(x_p)
                        del x_p
                        fx_y = _chunk_major(mesh_xy, factor_specs[1], n_chunks, width)(y_p)
                        if fx_y is not y_p:
                            _coll_st.release_host_spill(y_p)
                        del y_p
                        pp_c = _chunk_major(mesh_xy, P(), n_chunks, width)(pp)
                        if pp_c is not pp:
                            _coll_st.release_host_spill(pp)
                        fx, pp = (fx_x, fx_y), pp_c
                    else:
                        fx = (x_p, y_p)
                panel_factors.append(tuple(fx))
                panel_poles.append(pp)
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
    _ = int(header["n_q_irr"])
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


@lru_cache(maxsize=8)
def _squeeze_component_zero(mesh_xy):
    def _squeeze(a):
        return a[:, :, 0, :]
    return jax.jit(_squeeze, out_shardings=NamedSharding(mesh_xy, P(None, "x", "y")))
