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


@lru_cache(maxsize=1)
def _tangential_weights_jit():
    def _eval_tangential_weights(poles2, intervals, E_ref_B, t_node):
        columns = jnp.arange(poles2.shape[1])[None, :]
        selected = ((columns >= intervals[:, :1])
                    & (columns < intervals[:, 1:]))
        omega = jnp.sqrt(jnp.where(selected, poles2, 1.0))
        phase = jnp.where(selected, omega - E_ref_B, 0.0)
        return jnp.where(
            selected, jnp.exp(-1j * phase * t_node) / (2.0 * omega), 0.0j)
    return jax.jit(_eval_tangential_weights)


def _tangential_weights(poles2, intervals, E_ref_B, t_node):
    """Causal residue weights exp[-i(Ω-Eref)τ]/(2Ω), DESIGN §3.4.

    Replicated ``poles2[parent,column]`` is in Ry², ``intervals[parent,2]``
    selects half-open active columns, Eref is Ry and signed complex τ is
    Ry^-1. Padding is made harmless before exponentiation, including at
    complex Laplace nodes. Evaluation η belongs to the existing rule only.
    """
    return _tangential_weights_jit()(poles2, intervals, E_ref_B, t_node)


@lru_cache(maxsize=1)
def _tangential_omega0_weights_jit():
    def _eval_tangential_omega0_weights(poles2, intervals, E_ref_B, t_node):
        del E_ref_B, t_node
        columns = jnp.arange(poles2.shape[1])[None, :]
        selected = ((columns >= intervals[:, :1])
                    & (columns < intervals[:, 1:]))
        return jnp.where(selected, -0.5 / jnp.where(selected, poles2, 1.0),
                         0.0).astype(jnp.complex128)
    return jax.jit(_eval_tangential_omega0_weights)


def _tangential_omega0_weights(poles2, intervals, E_ref_B, t_node):
    """The causal branch at omega = 0: 1/(2 Omega (0 - Omega)) = -1/(2 Lambda).

    The frequency-domain partner of :func:`_tangential_weights` (the
    one-sided transform of (SP 4) is ``1/(2 Omega (omega - Omega))``),
    evaluated at the one frequency the static restart W0 needs. Same
    signature, so the synthesis binds either; Eref and tau are unused.
    """
    return _tangential_omega0_weights_jit()(poles2, intervals, E_ref_B, t_node)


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
    is_square_mesh = int(mesh_xy.shape["x"]) == int(mesh_xy.shape["y"])
    if raw_partner and not is_square_mesh:
        raise ValueError(f"raw_partner requires a square mesh, got {dict(mesh_xy.shape)}")
    if raw_partner and not same_factor:
        raise ValueError("raw_partner requires same_factor=True")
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
        # For whole-face square same_factor synthesis on a square mesh with
        # raw_partner=True (production GPU fused into lorrax_lg_project), Wplus
        # on P(None, 'x', 'y') feeds Wt = Wplus^T via a single ppermute with
        # zero swapaxes/transpose_xy temporary copy: run ONE SUMMA GEMM
        # (form_pair=False). When raw_partner=False (e.g. sector_sigma/fallback),
        # keep form_pair=True (partner=True) to avoid the +1-2x transpose_xy
        # temporary buffer copy.
        is_square_op = (int(b_X.shape[1]) * int(b_X.shape[2])
                        == int(b_Y.shape[1]) * int(b_Y.shape[2]))
        form_pair = (
            orientation == "pair" and same_factor and int(mesh_xy.size) > 1
            and layout == "face"
            and not (raw_partner and is_square_mesh and is_square_op)
        )
        if raw_partner and form_pair:
            raise ValueError("raw_partner requires a square operator on face layout")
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
    if int(b_X.shape[2]) != 1:
        b_X = b_X.reshape(b_X.shape[0], b_X.shape[1] * b_X.shape[2], 1, b_X.shape[3])
    if int(b_Y.shape[2]) != 1:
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
                                partner=False, row_slice=None, col_slice=None):
    """W(τ) = b d b† with whole parents per rank: one local GEMM each, one exchange out.

    ``b`` ``[Bp,mu,K]``, ``weights`` ``[Bp,K]`` and ``intervals`` ``[Bp,2]`` are
    in ``distrib_la``'s batch layout (``Bp``: the ``n_parent`` parents padded
    to the mesh, empty intervals).  Optional ``row_slice=(rs, S_mu)`` and
    ``col_slice=(cs, S_nu)`` contract only the outer slab ``[rs:rs+S_mu] x
    [cs:cs+S_nu]`` per rank and exchange ONLY the slab output via ONE
    ``all_to_all`` (ZERO SUMMA!).  ``right``: a two-factor sector's right
    factor ``[Bp,nu,K]`` (``b d right†``); ``partner`` adds ``conj(b) d rightᵀ``
    from the same rows.
    """
    from distrib_la import batch_gram
    return batch_gram(
        b, weights, intervals, mesh=mesh_xy, nbatch=n_parent, right=right,
        partner=partner, row_slice=row_slice, col_slice=col_slice,
    )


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


#: Bit 3 in ``parent_mode[p]`` instructing ``lorrax_lg_project`` to skip writing ``wt_out``.
_LG_SKIP_WT_BIT = 8


def _lg_project_csr_tables(stabilizers, qfrac_f64, *, nsp, identity_set,
                           local_x, local_y, wraps, fixed_mask,
                           pad_to: int | None = None,
                           used_ops_override: tuple[int, ...] | None = None,
                           pad_op_entries: int | None = None,
                           needs_wt: bool = True):
    """Build host CSR tables for ``ffi.lg_project.lg_project_local`` (traced device operands)."""
    b_real = len(stabilizers)
    b = max(b_real, int(pad_to)) if pad_to is not None else b_real
    wraps_i64 = np.asarray(wraps, dtype=np.int64)
    op_offsets = np.zeros(b + 1, dtype=np.int32)
    parent_mode = np.full(b, 3, dtype=np.int32)
    parent_scale = np.ones(b, dtype=np.float64)
    q2_int = np.zeros((b, 3), dtype=np.int32)
    qfrac_out = np.zeros((b, 3), dtype=np.float64)
    if b_real > 0:
        qfrac_out[:b_real] = qfrac_f64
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

    for p in range(b_real, b):
        op_offsets[p + 1] = len(op_ids_list)

    if not needs_wt:
        parent_mode = (parent_mode | np.int32(_LG_SKIP_WT_BIT)).astype(np.int32)

    if used_ops_override is not None and len(used_ops_override) > 0:
        used_rows = list(used_ops_override)
        remap = {orig: idx for idx, orig in enumerate(used_rows)}
        n_entries = max(1, len(op_ids_list), int(pad_op_entries or 0))
        op_ids = np.zeros((n_entries,), dtype=np.int32)
        op_anti = np.zeros((n_entries,), dtype=np.int32)
        if op_ids_list:
            op_ids[:len(op_ids_list)] = [remap[s] for s in op_ids_list]
            op_anti[:len(op_anti_list)] = op_anti_list
        used_idx = np.asarray(used_rows, dtype=np.intp)
        local_x_c = np.ascontiguousarray(local_x[used_idx], dtype=np.int32)
        local_y_c = np.ascontiguousarray(local_y[used_idx], dtype=np.int32)
        wraps_c = np.ascontiguousarray(wraps[used_idx], dtype=np.int32)
    elif op_ids_list:
        used_rows = sorted(set(op_ids_list))
        remap = {orig: idx for idx, orig in enumerate(used_rows)}
        n_entries = max(len(op_ids_list), int(pad_op_entries or 0))
        op_ids = np.zeros((n_entries,), dtype=np.int32)
        op_anti = np.zeros((n_entries,), dtype=np.int32)
        op_ids[:len(op_ids_list)] = [remap[s] for s in op_ids_list]
        op_anti[:len(op_anti_list)] = op_anti_list
        used_idx = np.asarray(used_rows, dtype=np.intp)
        local_x_c = np.ascontiguousarray(local_x[used_idx], dtype=np.int32)
        local_y_c = np.ascontiguousarray(local_y[used_idx], dtype=np.int32)
        wraps_c = np.ascontiguousarray(wraps[used_idx], dtype=np.int32)
    else:
        n_entries = max(1, int(pad_op_entries or 0))
        op_ids = np.zeros((n_entries,), dtype=np.int32)
        op_anti = np.zeros((n_entries,), dtype=np.int32)
        local_x_c = np.ascontiguousarray(local_x[:1], dtype=np.int32)
        local_y_c = np.ascontiguousarray(local_y[:1], dtype=np.int32)
        wraps_c = np.ascontiguousarray(wraps[:1], dtype=np.int32)

    return (
        local_x_c, local_y_c, wraps_c, op_offsets, op_ids, op_anti,
        parent_mode, parent_scale, np.ascontiguousarray(qfrac_out, dtype=np.float64), q2_int,
    )


def _pack_xla_segments(segments: tuple) -> tuple[tuple[tuple[int, int], ...], tuple]:
    """Group ``(seg_lo, seg_hi, members)`` segments by ``len(members)`` into traced tables.

    Returns ``(seg_shapes, seg_tables)`` where ``seg_shapes`` carries only
    structural ``(q_seg, n_grp)`` tuples (never concrete ``seg_lo``/``seg_hi``
    or member indices) so identical-shape segments fold into one ``lax.fori_loop``
    and distinct panels with matching segment widths share ONE compiled kernel.
    """
    groups: dict[int, list[tuple[int, int, tuple[int, ...]]]] = {}
    for seg_lo, seg_hi, members in segments:
        mems = tuple(int(p) for p in members)
        groups.setdefault(len(mems), []).append((int(seg_lo), int(seg_hi), mems))
    seg_shapes = tuple((int(q_seg), len(items)) for q_seg, items in groups.items())
    seg_tables: list[np.ndarray] = []
    for _q_seg, items in groups.items():
        bounds_np = np.ascontiguousarray(
            [(lo, hi) for lo, hi, _ in items], dtype=np.int32
        )
        sels_np = np.ascontiguousarray(
            [mems for _, _, mems in items], dtype=np.int32
        )
        seg_tables.extend((bounds_np, sels_np))
    return seg_shapes, tuple(seg_tables)


def _make_lg_local_fn(
    R_i: int,
    S_nu_i: int,
    is_window: bool,
    col_args: bool,
    mode: str,
    partner_is_untransposed: bool,
    has_fixed: bool,
    nsp: int,
    b_eff: int,
    seg_shapes: tuple,
    needs_wt: bool = True,
):
    """Build the shard-local LG projection body shared by traced and closed realizers."""
    from ffi import lg_project as _lg_ffi

    def _unpack(args):
        if not is_window:
            return args[0], args[1], None, None, None, None, None, None
        if col_args:
            return args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7]
        return args[0], args[1], args[2], args[3], args[4], None, None, None

    def _mask_live(arr, lo, hi, clo=None, chi=None):
        if not is_window:
            return arr
        rlive = (jnp.arange(R_i) >= lo) & (jnp.arange(R_i) < hi)
        if col_args:
            clive = (jnp.arange(S_nu_i) >= clo) & (jnp.arange(S_nu_i) < chi)
            mask = rlive[None, :, None] & clive[None, None, :]
        else:
            mask = rlive[None, :, None]
        return jnp.where(mask, arr, jnp.zeros((), arr.dtype))

    if mode == "identity":
        def _local(*args):
            plus, partner, _s, lo, hi, _cs, clo, chi = _unpack(args[:-1])
            w_m = _mask_live(plus, lo, hi, clo, chi)
            if not needs_wt:
                return w_m, w_m
            return w_m, _mask_live(partner, lo, hi, clo, chi)
        return _local

    if mode == "ffi_full":
        def _local(plus, partner, lg_tables):
            w_out, wt_out = _lg_ffi.lg_project_local(
                plus, partner,
                jax.lax.axis_index("x"), jax.lax.axis_index("y"),
                *lg_tables, partner_transposed=partner_is_untransposed)
            return (w_out, wt_out) if needs_wt else (w_out, w_out)
        return _local

    if mode == "ffi_win":
        # Verified lorrax_lg_project C++ contract (partner_transposed=False):
        # never checks x_rank == y_rank; only requires m_global >= max(ml, nl),
        # local_x[op, x_rank*ml + r] in [0, ml), local_y[op, y_rank*nl + c] in [0, nl).
        ml, nl_w = int(R_i), int(S_nu_i)
        y_rank_w = (ml + nl_w - 1) // nl_w
        m_glob_w = (y_rank_w + 1) * nl_w
        gap_w = y_rank_w * nl_w - ml

        def _local(*args):
            plus, partner, s, lo, hi, cs, clo, chi = _unpack(args[:-1])
            lx_sh, ly_sh, wx_sh, wy_sh, *tail = args[-1]
            n_ops = int(lx_sh.shape[0])
            lx_w = jnp.clip(jax.lax.dynamic_slice_in_dim(lx_sh, s, ml, axis=1) - s, 0, ml - 1)
            wx_w = jax.lax.dynamic_slice_in_dim(wx_sh, s, ml, axis=1)
            if col_args:
                ly_w = jnp.clip(jax.lax.dynamic_slice_in_dim(ly_sh, cs, nl_w, axis=1) - cs, 0, nl_w - 1)
                wy_w = jax.lax.dynamic_slice_in_dim(wy_sh, cs, nl_w, axis=1)
            else:
                ly_w = ly_sh
                wy_w = wy_sh
            lx_pack = jnp.pad(lx_w, ((0, 0), (0, m_glob_w - ml)))
            ly_pack = jnp.pad(ly_w, ((0, 0), (y_rank_w * nl_w, 0)))
            if gap_w > 0:
                w_pack = jnp.concatenate(
                    (wx_w, jnp.zeros((n_ops, gap_w, 3), dtype=wx_w.dtype), wy_w), axis=1)
            else:
                w_pack = jnp.concatenate((wx_w, wy_w), axis=1)
            w_out, wt_out = _lg_ffi.lg_project_local(
                plus, partner,
                jnp.int32(0), jnp.int32(y_rank_w),
                lx_pack, ly_pack, w_pack, *tail,
                partner_transposed=False,
            )
            w_m = _mask_live(w_out, lo, hi, clo, chi)
            if not needs_wt:
                return w_m, w_m
            return w_m, _mask_live(wt_out, lo, hi, clo, chi)
        return _local

    if mode == "fixed":
        def _local(*args):
            plus, partner, _s, lo, hi, _cs, clo, chi = _unpack(args[:-1])
            lg_tables = args[-1]
            if partner_is_untransposed:
                on_diag = jax.lax.axis_index("x") == jax.lax.axis_index("y")
                partner = jnp.where(on_diag, plus, partner).swapaxes(-1, -2)
            if has_fixed:
                rdtype = jnp.finfo(plus.dtype).dtype
                avg = jnp.asarray(0.5, rdtype) * (plus + partner)
                m_a = lg_tables[0]
                plus = jnp.where(m_a, avg, plus)
                if needs_wt:
                    partner = jnp.where(m_a, avg, partner)
            w_m = _mask_live(plus, lo, hi, clo, chi)
            if not needs_wt:
                return w_m, w_m
            return w_m, _mask_live(partner, lo, hi, clo, chi)
        return _local

    # "xla": test reference under ffi.lg_project.xla_reference() (or FFI-less CPU)
    def _local(*args):
        plus, partner, s, lo, hi, cs, clo, chi = _unpack(args[:-1])
        wx_shard, wy_shard, lx_shard, ly_shard, ops_d, valid_d, qfrac_d, fm_d, *seg_tbls = args[-1]
        if partner_is_untransposed:
            on_diag = jax.lax.axis_index("x") == jax.lax.axis_index("y")
            partner = jnp.where(on_diag, plus, partner).swapaxes(-1, -2)
        if is_window:
            wx_all = jax.lax.dynamic_slice_in_dim(wx_shard.astype(jnp.float64), s, R_i, axis=1)
            lx_use = jnp.clip(jax.lax.dynamic_slice_in_dim(lx_shard, s, R_i, axis=1) - s, 0, R_i - 1)
            if col_args:
                wy_all = jax.lax.dynamic_slice_in_dim(wy_shard.astype(jnp.float64), cs, S_nu_i, axis=1)
                ly_use = jnp.clip(jax.lax.dynamic_slice_in_dim(ly_shard, cs, S_nu_i, axis=1) - cs, 0, S_nu_i - 1)
            else:
                wy_all = wy_shard.astype(jnp.float64)
                ly_use = ly_shard
        else:
            wx_all, wy_all = wx_shard.astype(jnp.float64), wy_shard.astype(jnp.float64)
            lx_use, ly_use = lx_shard, ly_shard
        ml, nl_cur = int(plus.shape[1]), int(plus.shape[2])
        cdtype, rdtype = plus.dtype, jnp.finfo(plus.dtype).dtype
        totals = (jnp.zeros_like(plus),) * 2
        for g_idx, (q_seg, n_grp) in enumerate(seg_shapes):
            bounds_g = seg_tbls[2 * g_idx]
            sels_g = seg_tbls[2 * g_idx + 1]
            whole = (q_seg == b_eff)

            def _run_seg(s_i, cur_totals, bounds_g=bounds_g, sels_g=sels_g,
                         whole=whole, q_seg=q_seg):
                seg_lo, seg_hi = bounds_g[s_i, 0], bounds_g[s_i, 1]
                sel = None if whole else sels_g[s_i]
                sub_plus = plus if whole else plus[sel]
                sub_partner = partner if whole else partner[sel]
                seg_q_a = qfrac_d if whole else qfrac_d[sel]

                def step(step_idx, accs):
                    rows_op = ops_d[step_idx] if whole else ops_d[step_idx, sel]
                    weight = (valid_d[step_idx] if whole else valid_d[step_idx, sel]).astype(rdtype)
                    anti = rows_op >= nsp
                    phase_x = jnp.exp(
                        2j * jnp.pi * jnp.einsum("qi,qmi->qm", seg_q_a, wx_all[rows_op])
                    ).astype(cdtype)
                    phase_y = jnp.exp(
                        2j * jnp.pi * jnp.einsum("qi,qni->qn", seg_q_a, wy_all[rows_op])
                    ).astype(cdtype)
                    phase_x, phase_y = jax.lax.optimization_barrier((phase_x, phase_y))
                    p_x = jnp.where(anti[:, None], jnp.conj(phase_x), phase_x)
                    p_y = jnp.where(anti[:, None], phase_y, jnp.conj(phase_y))
                    src_x = lx_use[rows_op]
                    src_y = ly_use[rows_op]
                    flat_src = (src_x[:, :, None] * nl_cur + src_y[:, None, :]).reshape(q_seg, -1)
                    out = []
                    for transposed, acc in zip((False, True), accs):
                        source = (jnp.where(anti[:, None, None], sub_plus, sub_partner) if transposed
                                  else jnp.where(anti[:, None, None], sub_partner, sub_plus))
                        transformed = jnp.take_along_axis(
                            source.reshape(q_seg, -1), flat_src, axis=1,
                            mode="promise_in_bounds").reshape(q_seg, ml, nl_cur)
                        if transposed:
                            transformed = (jnp.conj(p_y)[:, None, :] * transformed) * jnp.conj(p_x)[:, :, None]
                        else:
                            transformed = (p_x[:, :, None] * transformed) * p_y[:, None, :]
                        out.append(acc + weight[:, None, None] * transformed)
                    return tuple(out)

                if whole:
                    return jax.lax.fori_loop(seg_lo, seg_hi, step, cur_totals, unroll=1)
                parts = jax.lax.fori_loop(
                    seg_lo, seg_hi, step, tuple(t[sel] for t in cur_totals), unroll=1
                )
                return tuple(
                    t.at[sel].set(v, indices_are_sorted=True, unique_indices=True)
                    for t, v in zip(cur_totals, parts)
                )

            if n_grp == 1:
                totals = _run_seg(jnp.int32(0), totals)
            else:
                totals = jax.lax.fori_loop(
                    jnp.int32(0), jnp.int32(n_grp), _run_seg, totals, unroll=1
                )
        if has_fixed:
            w_out, wt_out = totals
            avg = jnp.asarray(0.5, rdtype) * (w_out + wt_out)
            totals = (jnp.where(fm_d, avg, w_out), jnp.where(fm_d, avg, wt_out))
        w_m = _mask_live(totals[0], lo, hi, clo, chi)
        if not needs_wt:
            return w_m, w_m
        return w_m, _mask_live(totals[1], lo, hi, clo, chi)

    return _local


@lru_cache(maxsize=64)
def _compiled_traced_lg_kernel(
    mesh_xy,
    R_i: int,
    S_nu_i: int,
    is_window: bool,
    col_args: bool,
    mode: str,
    partner_is_untransposed: bool,
    has_fixed: bool,
    nsp: int,
    b_eff: int,
    seg_shapes: tuple,
    tbl_specs: tuple,
    needs_wt: bool = True,
):
    """Cached ``jax.jit(shard_map(...))`` LG realizer kernel for traced-table execution.

    Closes over structural shapes/modes ONLY (zero host table arrays, zero
    per-panel concrete segment bounds/indices), so all panels and SC maps
    sharing ``(mesh_xy, R_i, S_nu_i, mode, ...)`` reuse ONE compiled XLA
    executable with zero re-tracing.
    """
    from jax import shard_map

    spec = P(None, "x", "y")
    base_in = (
        (spec, spec) if not is_window
        else ((spec, spec, P(), P(), P(), P(), P(), P()) if col_args else (spec, spec, P(), P(), P()))
    )
    _local = _make_lg_local_fn(
        R_i, S_nu_i, is_window, col_args, mode,
        partner_is_untransposed, has_fixed, nsp, b_eff, seg_shapes,
        needs_wt=bool(needs_wt))
    return jax.jit(shard_map(
        _local, mesh=mesh_xy, in_specs=(*base_in, tbl_specs),
        out_specs=(spec, spec), check_vma=False))


_CLOSED_LG_REALIZER_CACHE: dict = {}


def _build_tangential_lg_realizer(
    meta, header, q_span, *, mesh_xy, R=None, S_nu=None,
    col_args: bool = False, tables=None,
    partner_is_untransposed: bool = False, traced_tables: bool = False,
    pad_to: int | None = None, used_ops_override: tuple[int, ...] | None = None,
    pad_op_entries: int | None = None, force_csr: bool = False,
    needs_wt: bool = True,
):
    """Unified little-group + fixed-q TRS realizer for full panels, 1D row windows, and 2D slabs.

    Invokes native ``lorrax_lg_project`` FFI on BOTH full panels AND arbitrary
    square/rectangular 1D/2D slabs/windows (zero production ``_xla_local``
    fallback; ``_xla_local`` is kept strictly for ``ffi.lg_project.xla_reference()``
    and FFI-less CPU tests).  Compiled traced kernels are ``@lru_cache``d by
    structural signature so panels and SC maps share ONE executable.
    """
    from jax import shard_map
    from symmetry_maps import self_negative_q_mask
    from gw.qgrid_symmetry import tangential_operator_realizer
    from ffi import lg_project as _lg_ffi

    if tables is None:
        tables = _tangential_panel_tables(meta, header, q_span, mesh_xy=mesh_xy)
    _require_local_maps(tables["certificates"])
    policy = tables["policy"]
    qids = np.asarray(header["q_irr_full_idx"])[slice(*q_span)]
    realize = tangential_operator_realizer(meta, header, q_full_idx=qids, mesh_xy=mesh_xy)

    is_window = R is not None
    partner_is_untransposed = (not is_window) and bool(partner_is_untransposed)
    trs_measured = bool(policy.trs_measured)
    fixed_mask = (
        np.asarray(self_negative_q_mask(qids, kgrid=policy.kgrid), dtype=bool)
        if trs_measured else np.zeros(qids.size, dtype=bool)
    )
    has_fixed = bool(np.any(fixed_mask))
    is_identity = bool(getattr(realize, "is_identity", False))
    perm = np.asarray(tables["packed_perm"], dtype=np.int32)
    m = int(perm.shape[1])
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    local_rows, nl = m // px, m // py
    R_i = local_rows if not is_window else int(R)
    S_nu_i = nl if (not is_window or S_nu is None) else int(S_nu)
    b = int(qids.size)
    b_eff = max(b, int(pad_to)) if pad_to is not None else b
    spec = P(None, "x", "y")
    base_in = (
        (spec, spec) if not is_window
        else ((spec, spec, P(), P(), P(), P(), P(), P()) if col_args else (spec, spec, P(), P(), P()))
    )

    needs_wt_b = bool(needs_wt)

    def _wrap(mode, tbl_host, tbl_specs, *, is_id: bool = False, raw_partner: bool = False,
              uses_ffi: bool = False, nsp: int = 0, seg_shapes: tuple = ()):
        has_fixed_k = False if mode in ("identity", "ffi_full", "ffi_win") else has_fixed
        if traced_tables:
            kfn = _compiled_traced_lg_kernel(
                mesh_xy, R_i, S_nu_i, is_window, col_args, mode,
                raw_partner, has_fixed_k, nsp, b_eff, seg_shapes, tbl_specs,
                needs_wt=needs_wt_b)
            kkey = (mode, R_i, S_nu_i, is_window, col_args, raw_partner, has_fixed_k, nsp, b_eff, seg_shapes, tbl_specs, needs_wt_b)

            def _bound(*args):
                return kfn(*args)

            _bound.lg_tables_host = tbl_host
            _bound.lg_tables_specs = tbl_specs
            _bound._kernel_fn = kfn
            _bound._kernel_key = kkey
            _bound.is_identity = is_id
            _bound.uses_ffi = uses_ffi
            if not is_window:
                _bound.accepts_raw_partner = raw_partner
            return _bound

        ckey = (mesh_xy, m, R_i, S_nu_i, is_window, col_args, mode, raw_partner,
                has_fixed_k, nsp, b_eff, seg_shapes, tbl_specs, needs_wt_b, _static_key(tbl_host))
        cached = _CLOSED_LG_REALIZER_CACHE.get(ckey)
        if cached is not None:
            return cached
        local_fn = _make_lg_local_fn(
            R_i, S_nu_i, is_window, col_args, mode,
            raw_partner, has_fixed_k, nsp, b_eff, seg_shapes,
            needs_wt=needs_wt_b)

        def _closed(*args):
            x_idx, y_idx = jax.lax.axis_index("x"), jax.lax.axis_index("y")
            local_tbls = tuple(
                jax.lax.dynamic_slice_in_dim(jnp.asarray(a), x_idx * local_rows, local_rows, axis=1)
                if (len(sp) > 1 and sp[1] == "x") else (
                    jax.lax.dynamic_slice_in_dim(jnp.asarray(a), y_idx * nl, nl, axis=1)
                    if (len(sp) > 1 and sp[1] == "y") else jnp.asarray(a)
                )
                for a, sp in zip(tbl_host, tbl_specs)
            )
            return local_fn(*args, local_tbls)

        fn = jax.jit(shard_map(
            _closed, mesh=mesh_xy, in_specs=base_in,
            out_specs=(spec, spec), check_vma=False))
        fn.is_identity = is_id
        fn.uses_ffi = uses_ffi
        if not is_window:
            fn.accepts_raw_partner = raw_partner
        if len(_CLOSED_LG_REALIZER_CACHE) >= 64:
            _CLOSED_LG_REALIZER_CACHE.pop(next(iter(_CLOSED_LG_REALIZER_CACHE)))
        _CLOSED_LG_REALIZER_CACHE[ckey] = fn
        return fn

    def _identity_realizer():
        if not is_window:
            if traced_tables:
                def realize_pair(plus, transposed, _lg_tables=()):
                    return (plus, transposed) if needs_wt_b else (plus, plus)
                realize_pair.lg_tables_host = ()
                realize_pair.lg_tables_specs = ()
                realize_pair._kernel_key = ("identity_full", needs_wt_b)
            else:
                def realize_pair(plus, transposed):
                    return (plus, transposed) if needs_wt_b else (plus, plus)
            realize_pair.is_identity = True
            realize_pair.accepts_raw_partner = False
            realize_pair.uses_ffi = False
            return realize_pair
        return _wrap("identity", (), (), is_id=True)

    if is_identity and not has_fixed and not force_csr:
        return _identity_realizer()

    grid = tuple(int(v) for v in header["grid"])
    qt, operations = header["qirr"], header["operations"]
    nsp = int(qt["n_sym_spatial"])
    rotations = np.asarray(operations["rotation"])
    active = np.asarray(operations["authorized_rows"], dtype=np.int32)
    wraps_raw = np.asarray(tables["wraps"])
    wraps_dev = (
        np.ascontiguousarray(wraps_raw, dtype=np.int32)
        if wraps_raw.dtype.kind in "iu"
        else np.ascontiguousarray(wraps_raw, dtype=np.float64)
    )
    qfrac_f64 = np.ascontiguousarray(
        np.stack(np.unravel_index(qids, grid), axis=1) / np.asarray(grid, dtype=np.float64)[None, :],
        dtype=np.float64,
    )
    stabilizers = _lg_stabilizers(qids, grid=grid, rotations=rotations, active=active)
    identity = [
        int(s) for s in active if s < nsp
        and np.array_equal(rotations[s], np.eye(3, dtype=int))
        and np.array_equal(perm[s], np.arange(m))
        and np.all(wraps_raw[s] == 0)
    ]
    counts = np.asarray([rows.size for rows in stabilizers], dtype=np.int32)
    steps = int(counts.max()) if counts.size else 1
    identity_set = set(identity)
    local_x_np = np.ascontiguousarray(tables["certificates"]["x"]["local_perm"], dtype=np.int32)
    local_y_np = np.ascontiguousarray(tables["certificates"]["y"]["local_perm"], dtype=np.int32)
    all_id = (steps == 1 and all(int(rows[0]) in identity_set for rows in stabilizers))

    if all_id and not has_fixed and not partner_is_untransposed and not force_csr:
        return _identity_realizer()

    wraps_fit_i32 = (
        wraps_raw.dtype.kind in "iu"
        and (wraps_raw.size == 0 or int(np.max(np.abs(wraps_raw))) < (1 << 30))
    )
    ffi_eligible = (
        wraps_fit_i32
        and m % px == 0 and m % py == 0
        and b_eff <= 65535 and ((R_i + 15) // 16) <= 65535
        and (not partner_is_untransposed or px == py)
    )
    can_ffi = bool(ffi_eligible and _lg_ffi.require_lg_project(mesh_xy))
    if can_ffi and (not all_id or partner_is_untransposed or force_csr):
        csr = _lg_project_csr_tables(
            stabilizers, qfrac_f64, nsp=nsp, identity_set=identity_set,
            local_x=local_x_np, local_y=local_y_np, wraps=wraps_raw,
            fixed_mask=fixed_mask if has_fixed else None,
            pad_to=b_eff, used_ops_override=used_ops_override,
            pad_op_entries=pad_op_entries,
            needs_wt=needs_wt_b)
        if not is_window:
            csr_specs = (P(),) * len(csr)
            return _wrap(
                "ffi_full", csr, csr_specs,
                raw_partner=partner_is_untransposed,
                uses_ffi=True,
                is_id=bool(all_id and not has_fixed),
            )
        local_x_c, local_y_c, wraps_c, *csr_tail = csr
        win_csr_host = (local_x_c, local_y_c, wraps_c, wraps_c, *csr_tail)
        win_csr_specs = (
            P(None, "x"), P(None, "y"), P(None, "x", None), P(None, "y", None),
            *((P(),) * len(csr_tail)),
        )
        return _wrap("ffi_win", win_csr_host, win_csr_specs, uses_ffi=True)

    fm_full = np.zeros(b_eff, dtype=bool)
    if b > 0:
        fm_full[:b] = fixed_mask
    fm_arr = fm_full.reshape((-1, 1, 1))
    if all_id:
        fm_host = (fm_arr,) if has_fixed else ()
        fm_specs = (P(),) if has_fixed else ()
        return _wrap("fixed", fm_host, fm_specs, raw_partner=partner_is_untransposed, is_id=(not has_fixed))

    # Guard: on GPU outside explicit ffi.lg_project.xla_reference(), never silently fall back to XLA.
    from lxkit import leg_for_platform as _lg_leg_for_plat
    if (not _lg_ffi._XLA_REFERENCE
            and _lg_leg_for_plat(_lg_ffi._mesh_platform(mesh_xy)).accelerator
            and wraps_fit_i32 and b_eff <= 65535 and ((R_i + 15) // 16) <= 65535):
        raise RuntimeError(
            "GATE lg_project_ffi_unavailable: lorrax_lg_project FFI is unavailable on GPU; "
            "production never falls back to _xla_local (use ffi.lg_project.xla_reference() "
            "for test reference only)."
        )

    id_op = identity[0] if identity else int(active[0])
    ops = np.full((steps, b_eff), id_op, dtype=np.int32)
    valid = np.zeros((steps, b_eff), dtype=np.float64)
    counts_eff = np.ones(b_eff, dtype=np.int32)
    for parent, rows in enumerate(stabilizers):
        ops[:rows.size, parent] = rows
        valid[:rows.size, parent] = 1.0 / rows.size
        counts_eff[parent] = rows.size
    for parent in range(b, b_eff):
        ops[0, parent] = id_op
        valid[0, parent] = 1.0
    qfrac_pad = np.zeros((b_eff, 3), dtype=np.float64)
    if b > 0:
        qfrac_pad[:b] = qfrac_f64
    segments = _lg_segments(counts_eff, tile_bytes=max(16, 16 * R_i * S_nu_i))
    seg_shapes, seg_tables = _pack_xla_segments(segments)
    xla_host = (wraps_dev, wraps_dev, local_x_np, local_y_np, ops, valid, qfrac_pad, fm_arr, *seg_tables)
    xla_specs = (
        P(None, "x", None), P(None, "y", None),
        P(None, "x"), P(None, "y"),
        P(), P(), P(), P(),
        *((P(),) * len(seg_tables)),
    )
    return _wrap("xla", xla_host, xla_specs, raw_partner=partner_is_untransposed,
                 nsp=nsp, seg_shapes=seg_shapes)


def _tangential_panel_realizer(meta, header, q_span, *, mesh_xy, tables=None,
                               partner_is_untransposed=False, traced_tables=False, **kwargs):
    """The physical parent pair of one panel: ``(plus, transposed) -> (W, Wt)`` on its parent rows."""
    return _build_tangential_lg_realizer(
        meta, header, q_span, mesh_xy=mesh_xy, tables=tables,
        partner_is_untransposed=partner_is_untransposed, traced_tables=traced_tables, **kwargs)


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
def _slice_tangential_col_factor_program(mesh_xy, S_cols: int, spec, axis: int,
                                         axis_y_layout: bool = False):
    """Cached rank-local Y-axis slicer for outer ``c``-slab tangential column factors ``b_Y``."""
    from jax import shard_map
    sc = int(S_cols)
    ax = int(axis)

    def _local_slice_col_factor(a, c0):
        return jax.lax.dynamic_slice_in_dim(a, c0, sc, axis=ax)

    out_sh = (
        _axis_y_factor_format(mesh_xy, spec, chunked=(ax == 2))
        if axis_y_layout else NamedSharding(mesh_xy, spec)
    )
    return jax.jit(
        shard_map(
            _local_slice_col_factor, mesh=mesh_xy,
            in_specs=(spec, P()), out_specs=spec, check_vma=False,
        ),
        out_shardings=out_sh,
    )


def synthesize_tangential_slab(
    b_X, b_Y, poles2, intervals, E_ref_B, t_node, *, mesh_xy, gemm,
    rs, S_mu, cs=None, S_nu=None,
    layout="face", weights_fn=_tangential_weights, active_range=True,
    orientation="pair",
):
    """Synthesize raw parent slab ``(W+, W^T)`` on local rows ``[rs, rs + S_mu)``
    and cols ``[cs, cs + S_nu)`` (or all cols when ``cs is None``).

    Supports all three tangential factor layouts:
      - ``"local"``: slab-sliced whole-parent :func:`distrib_la.batch_gram`
        with ONE slab ``all_to_all`` (ZERO SUMMA) and exact zero-copy
        off-diagonal partner ``conj(b_I diag(conj(d)) b_J^H)``.
      - ``"axis"`` / ``"face"``: slices ``b_X`` (and ``b_Y`` if unsliced) to the
        slab extents and contracts through ``gemm``.
    """
    from gw.subtile_stream import window_rows

    if orientation not in ("pair", "plus", "transpose"):
        raise ValueError(f"tangential slab synthesis orientation {orientation!r}")
    one = (lambda w: jnp.conj(w)) if orientation == "transpose" else (lambda w: w)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    if layout == "local":
        n_parent, rows = int(intervals.shape[0]), int(b_X.shape[0])
        iv_pad = jax.lax.with_sharding_constraint(
            jnp.pad(intervals, ((0, rows - n_parent), (0, 0))),
            NamedSharding(mesh_xy, P(("x", "y"), None)))
        weights = one(weights_fn(poles2, iv_pad, E_ref_B, t_node))
        row_sl = None if (rs is None or int(S_mu) >= int(b_X.shape[1]) // px) else (rs, int(S_mu))
        col_sl = (None if (cs is None or S_nu is None or int(S_nu) >= int(b_X.shape[1]) // py)
                  else (cs, int(S_nu)))
        if orientation == "plus":
            tile = _tangential_contract_local(
                b_X, weights, iv_pad, mesh_xy=mesh_xy, n_parent=n_parent,
                partner=False, row_slice=row_sl, col_slice=col_sl)
            return tile, tile
        if orientation == "transpose":
            tile = jnp.conj(_tangential_contract_local(
                b_X, weights, iv_pad, mesh_xy=mesh_xy, n_parent=n_parent,
                partner=False, row_slice=row_sl, col_slice=col_sl))
            return tile, tile
        return _tangential_contract_local(
            b_X, weights, iv_pad, mesh_xy=mesh_xy, n_parent=n_parent,
            partner=True, row_slice=row_sl, col_slice=col_sl)

    b_x_spec, b_y_spec = _tangential_factor_specs(layout)
    b_x_win = (
        window_rows(b_X, mesh_xy, rs, int(S_mu), axis=1, spec=b_x_spec)
        if (rs is not None and int(S_mu) < int(b_X.shape[1]) // px) else b_X
    )
    b_y_win = (
        _slice_tangential_col_factor_program(
            mesh_xy, int(S_nu), b_y_spec, 1, axis_y_layout=(layout == "axis")
        )(b_Y, cs)
        if (cs is not None and S_nu is not None and int(S_nu) < int(b_Y.shape[1]) // py) else b_Y
    )
    weights = one(weights_fn(poles2, intervals, E_ref_B, t_node))
    iv = intervals if active_range else None
    if orientation == "plus":
        tile = _tangential_contract(b_x_win, b_y_win, weights, gemm=gemm, layout=layout,
                                    intervals=iv, partner=False)
        return tile, tile
    if orientation == "transpose":
        tile = jnp.conj(_tangential_contract(b_x_win, b_y_win, weights, gemm=gemm, layout=layout,
                                             intervals=iv, partner=False))
        return tile, tile
    return _tangential_contract(b_x_win, b_y_win, weights, gemm=gemm, layout=layout,
                                intervals=iv, partner=True)


def _tangential_row_realizer(meta, header, q_span, *, mesh_xy, R, tables=None,
                             traced_tables=False, **kwargs):
    """Compat wrapper for 1D ``R``-row native FFI LG realizer (uses ``_build_tangential_lg_realizer``)."""
    return _build_tangential_lg_realizer(
        meta, header, q_span, mesh_xy=mesh_xy, R=R, S_nu=None, col_args=False,
        tables=tables, traced_tables=traced_tables, **kwargs)


def _tangential_subtile_realizer(meta, header, q_span, *, mesh_xy, R, S_nu, tables=None,
                                 traced_tables=False, **kwargs):
    """Little-group + fixed-q TRS realization on an orbit-aligned 2D ``(R, S_nu)`` slab via native FFI."""
    return _build_tangential_lg_realizer(
        meta, header, q_span, mesh_xy=mesh_xy, R=R, S_nu=S_nu, col_args=True,
        tables=tables, traced_tables=traced_tables, **kwargs)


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
    _CLOSED_LG_REALIZER_CACHE.clear()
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


def _axis_y_factor_format(mesh_xy, spec, *, chunked: bool = False):
    """Exact ``Format`` storing axis-layout ``b_Y`` pre-transposed for zero-copy ``active_gemm``.

    Logical shape stays ``[q, mu, 1, K]`` (or ``[n_chunks, q, mu, 1, width]`` when
    ``chunked=True``) while physical layout is ``(0, 3, 2, 1)`` (or ``(0, 1, 4, 3, 2)``),
    making ``jnp.transpose(b_Y, (0, 3, 2, 1))`` in :func:`_tangential_contract` a
    zero-byte bitcast directly into ``lorrax_active_gemm``'s row-major ``[q, K, mu]`` B input.
    """
    from jax.experimental.layout import Format, Layout
    if chunked:
        full_spec = P(None, *spec) if len(spec) == 4 else spec
        dl = _default_layout(5)
        m2m = (0, 1, 4, 3, 2)
    else:
        full_spec = spec
        dl = _default_layout(4)
        m2m = (0, 3, 2, 1)
    return Format(
        Layout(
            major_to_minor=m2m,
            tiling=dl.tiling,
            sub_byte_element_size_in_bits=dl.sub_byte_element_size_in_bits,
        ),
        NamedSharding(mesh_xy, full_spec),
    )


@lru_cache(maxsize=None)
def _axis_y_placer(mesh_xy, spec):
    """Place an axis-layout right factor ``b_Y`` in pre-transposed ``(0, 3, 2, 1)`` format."""
    target = _axis_y_factor_format(mesh_xy, spec, chunked=False)

    def _place_axis_y(a):
        return a

    return jax.jit(_place_axis_y, out_shardings=target)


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
    amortized = bool(getattr(target, "_slab_amortized", False))
    anti_flag = bool(antihermitian)
    anti_d = device_put_process_local_cached(
        np.bool_(False if amortized else anti_flag), target._replicated)
    acc_in = (
        (target._slab_anti_acc if anti_flag else target._slab_reg_acc)
        if amortized else target._total
    )
    for k, tau_args, t_pad, pack, n_active, active_count in entries:
        run = _device_window_runner(
            k, target._sharding, None, target._reduce,
            bool(overlap) and getattr(target, "_overlap_capable", getattr(target, "_is_cuda", False)), target._omega_axis,
            target._deferred_reduce,
            lhs=bool(getattr(k, "_uses_face_summa", False)),
            defer_slab_finish=amortized)
        coeff = pack if target.is_grid else dict(pack, omega=target._omega)
        arguments = (acc_in, tuple(tau_args), t_pad, coeff, n_active,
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


@lru_cache(maxsize=64)
def _pad_panel_axis0(mesh_xy, spec, target_len: int, fill_value: float,
                     axis_y_layout: bool = False):
    """Pad axis 0 of a panel factor/pole array to ``target_len`` with ``fill_value``."""
    t_len = int(target_len)
    f_val = float(fill_value)
    out_sh = (
        _axis_y_factor_format(mesh_xy, spec, chunked=False)
        if axis_y_layout else NamedSharding(mesh_xy, spec)
    )

    def _pad(a):
        pad = t_len - int(a.shape[0])
        if pad <= 0:
            return a
        pads = ((0, pad),) + ((0, 0),) * (a.ndim - 1)
        return jnp.pad(a, pads, constant_values=jnp.asarray(f_val, a.dtype))

    return jax.jit(_pad, out_shardings=out_sh)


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
        bcap = min(bcap, max(nq, 1))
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
            synthesis.layout = layout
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
        from ffi import ffi_dial_key, lg_project as _lg_ffi
        px_m, py_m = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        lg_ffi_ok = _lg_ffi.require_lg_project(mesh_xy)
        can_fuse_raw_partner = (
            px_m == py_m
            and lg_ffi_ok
        )
        _active_spaces = ("cond", "val") if ordered else ("cond",)
        _lg_ffi_supports_skip_wt = (
            getattr(_lg_ffi.lg_project_local, "__module__", "") == "ffi.lg_project"
            or bool(getattr(_lg_ffi.lg_project_local, "_supports_skip_wt", False))
        )
        needs_wt = (
            (weights_fn is not _tangential_weights)
            or (not _lg_ffi_supports_skip_wt)
            or any(branch_reads(sp)[1] for sp in _active_spaces)
        )
        def _make_panel_program(pad_count, realize_pair, raw_p, orientation="pair"):
            from distrib_la import gemm_plan
            # As G's plan: pole columns outside a window's interval are
            # never contracted, and no warm-up (the plan runs inside the
            # window executable).  Whole parents per rank contract locally.
            gemm = None if local else gemm_plan(
                mesh_xy, m=m, k=width, n=m, nq=pad_count, dtype=np.complex128, layout=layout,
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

        spans_list = [(lo, min(lo + bcap, nq)) for lo in range(0, nq, bcap)]
        multi_panel = (not local) and len(spans_list) > 1
        all_used_ops = None
        max_op_entries = None
        use_uniform_csr = False
        if multi_panel:
            qids_all = np.asarray(header["q_irr_full_idx"])[:nq]
            grid_h = tuple(int(v) for v in header["grid"])
            ops_h = header["operations"]
            stabs_all = _lg_stabilizers(
                qids_all, grid=grid_h, rotations=ops_h["rotation"],
                active=np.asarray(ops_h["authorized_rows"], dtype=np.int32))
            used_set = sorted({int(s) for rows in stabs_all for s in rows})
            all_used_ops = tuple(used_set) if used_set else (0,)
            max_op_entries = max(
                1, max(sum(int(rows.size) for rows in stabs_all[lo:hi]) for lo, hi in spans_list))
            use_uniform_csr = lg_ffi_ok

        native_workspace = 0
        panels = []
        dial_k = ffi_dial_key()
        for lo, hi in spans_list:
            tables = _tangential_panel_tables(meta, header, (lo, hi), mesh_xy=mesh_xy)
            static = _tangential_static_key(meta, header, tables, mesh_xy=mesh_xy, layout=layout)
            count = hi - lo
            pad_count = bcap if multi_panel else count
            if not local:
                native_workspace = max(native_workspace, matmul_workspace_bytes_per_rank(
                    mesh_xy, ((pad_count, m, width), (pad_count, width, m)), np.complex128,
                    backend="distributed", batched_route="auto"))

            realize_pair = _tangential_panel_realizer(
                meta, header, (lo, hi), mesh_xy=mesh_xy, tables=tables,
                partner_is_untransposed=can_fuse_raw_partner, traced_tables=True,
                pad_to=pad_count if multi_panel else None,
                used_ops_override=all_used_ops,
                pad_op_entries=max_op_entries,
                force_csr=use_uniform_csr,
                needs_wt=needs_wt)
            identity = bool(realize_pair.is_identity)
            raw_p = bool(getattr(realize_pair, "accepts_raw_partner", False))
            kind = ("synthesis" if weights_fn is _tangential_weights
                    else "synthesis." + weights_fn.__name__)
            panel_cache = {}
            r_kkey = getattr(realize_pair, "_kernel_key", None)

            def get_kernel(o, kind=kind, pad_count=pad_count, raw_p=raw_p,
                           realize_pair=realize_pair, panel_cache=panel_cache, r_kkey=r_kkey):
                if o not in panel_cache:
                    # Structural key (no per-span tables/q_frac): all panels, including
                    # a padded tail panel, share ONE (bcap, m, width) compiled executable.
                    prog_key = (
                        "panel_synth", mesh_xy, layout, dial_k, kind, pad_count, m, width,
                        raw_p, o, r_kkey if o == "pair" else None,
                    )
                    panel_cache[o] = _synthesis_program(
                        prog_key,
                        partial(_make_panel_program, pad_count, realize_pair, raw_p, orientation=o))
                return panel_cache[o]

            panels.append(dict(span=(lo, hi), get_kernel=get_kernel,
                               identity=identity, static=static, count=count,
                               pad_count=pad_count, tables=tables,
                               used_ops_override=all_used_ops,
                               pad_op_entries=max_op_entries,
                               force_csr=use_uniform_csr,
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
            spans = tuple((p["span"], p["count"], p["pad_count"], p["get_kernel"](orientation))
                          for p in panels)
            def w_kernel(factors_by_panel, poles_by_panel, intervals, load, lg_tables_by_panel, e_ref, t_node):
                pair = None
                for ((lo, hi), count, pad_count, kernel), factors, poles2, lg_t in zip(
                        spans, factors_by_panel, poles_by_panel, lg_tables_by_panel):
                    ranges = intervals[lo:hi]
                    if pad_count > count:
                        ranges = jnp.pad(ranges, ((0, pad_count - count), (0, 0)))
                    if pair is not None:
                        # One panel's temporaries at a time: the next panel's
                        # synthesis waits for the running pair.
                        pair, factors, poles2 = jax.lax.optimization_barrier((pair, factors, poles2))
                    if not chunked:
                        part = kernel(factors, poles2, jnp.clip(ranges, 0, width), e_ref, t_node, lg_t)
                        if pair is None and (lo, hi) == (0, nq) and pad_count == count:
                            # The one all-parent panel IS the parent pair.
                            pair = part
                        elif not needs_wt:
                            base0 = _zeros(mesh_xy, (nq, m, m))() if pair is None else pair[0]
                            w0 = base0.at[lo:hi].add(part[0][:count] if pad_count > count else part[0])
                            pair = (w0, w0)
                        else:
                            base = (_zeros(mesh_xy, (nq, m, m))(),) * 2 if pair is None else pair
                            pair = tuple(
                                b.at[lo:hi].add(v[:count] if pad_count > count else v)
                                for b, v in zip(base, part))
                        continue

                    # Compact active chunk indices and iterate via while_loop so XLA GPU
                    # never carries the full pair accumulator through lax.cond (2x copy hazard).
                    chunk_ids = jnp.arange(n_chunks, dtype=jnp.int32)
                    sel_all = jnp.clip(
                        ranges[None, :, :] - chunk_ids[:, None, None] * jnp.int32(width),
                        0, width,
                    )
                    chunk_active = jnp.any(sel_all[:, :, 1] > sel_all[:, :, 0], axis=1)
                    n_active = jnp.sum(chunk_active).astype(jnp.int32)
                    active_order = jnp.nonzero(
                        chunk_active, size=n_chunks, fill_value=0,
                    )[0].astype(jnp.int32)

                    if not needs_wt:
                        def _chunk_step_single(state, factors=factors, poles2=poles2, sel_all=sel_all,
                                               active_order=active_order, lo=lo, hi=hi, count=count,
                                               pad_count=pad_count, kernel=kernel, lg_t=lg_t):
                            idx, acc_w = state
                            j = jax.lax.dynamic_index_in_dim(active_order, idx, 0, keepdims=False)
                            selected = jax.lax.dynamic_index_in_dim(sel_all, j, 0, keepdims=False)
                            faces, poles_j, sel_j = jax.lax.optimization_barrier((
                                tuple(jax.lax.dynamic_index_in_dim(f, j, 0, keepdims=False)
                                      for f in factors),
                                jax.lax.dynamic_index_in_dim(poles2, j, 0, keepdims=False),
                                selected))
                            part = kernel(faces, poles_j, sel_j, e_ref, t_node, lg_t)
                            v = part[0][:count] if pad_count > count else part[0]
                            return idx + jnp.int32(1), acc_w.at[lo:hi].add(v)

                        _, w_acc = jax.lax.while_loop(
                            lambda st: st[0] < n_active,
                            _chunk_step_single,
                            (jnp.zeros((), jnp.int32),
                             _zeros(mesh_xy, (nq, m, m))() if pair is None else pair[0]),
                        )
                        pair = (w_acc, w_acc)
                    else:
                        def _chunk_step(state, factors=factors, poles2=poles2, sel_all=sel_all,
                                        active_order=active_order, lo=lo, hi=hi, count=count,
                                        pad_count=pad_count, kernel=kernel, lg_t=lg_t):
                            idx, acc = state
                            j = jax.lax.dynamic_index_in_dim(active_order, idx, 0, keepdims=False)
                            selected = jax.lax.dynamic_index_in_dim(sel_all, j, 0, keepdims=False)
                            # Chunk j is read from the counter once, behind a barrier
                            # (the R82 remat hazard, as the window runner's node reads).
                            faces, poles_j, sel_j = jax.lax.optimization_barrier((
                                tuple(jax.lax.dynamic_index_in_dim(f, j, 0, keepdims=False)
                                      for f in factors),
                                jax.lax.dynamic_index_in_dim(poles2, j, 0, keepdims=False),
                                selected))
                            part = kernel(faces, poles_j, sel_j, e_ref, t_node, lg_t)
                            new_acc = tuple(
                                a.at[lo:hi].add(v[:count] if pad_count > count else v)
                                for a, v in zip(acc, part))
                            return idx + jnp.int32(1), new_acc

                        _, pair = jax.lax.while_loop(
                            lambda st: st[0] < n_active,
                            _chunk_step,
                            (jnp.zeros((), jnp.int32),
                             (_zeros(mesh_xy, (nq, m, m))(),) * 2 if pair is None else pair),
                        )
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

        subtile_synth_spec = (
            dict(
                header=header, layout=layout, width=int(width), n_chunks=int(n_chunks),
                chunked=bool(chunked), panels=tuple(panels), weights_fn=weights_fn,
                nq=int(nq), m=int(m), factor_specs=factor_specs,
                local_slab_extents=schedule.get("local_slab_extents"),
            )
            if (weights_fn is _tangential_weights and kmax > 0)
            else None
        )
        key = ("scalar-parent", mesh_xy, layout, nq, m, width, n_chunks, ordered, bool(needs_wt),
               q_wedge.wedge_key(),
               tuple((p["span"], p["count"], p["pad_count"], p["static"]) for p in panels))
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
                    cnt_p = int(panel["pad_count"])
                    fx_p = tuple(
                        S((*lead, cnt_p, m, 1, width), jnp.complex128,
                          sharding=(
                              _face_factor_format(mesh_xy, spec)
                              if layout == "face" and not chunked
                              else (
                                  _axis_y_factor_format(mesh_xy, spec, chunked=chunked)
                                  if layout == "axis" and f_idx == 1
                                  else _default_format(
                                      4 + len(lead),
                                      NamedSharding(mesh_xy, P(None, *spec) if chunked else spec),
                                  )
                              )
                          ))
                        for f_idx, spec in enumerate(factor_specs))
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
            abs_syn.layout = layout
            abs_syn.branch_orientation = branch_orientation
            abs_syn.w_kernel_for = lambda space: _get_w_kernel(branch_orientation(space))
            abs_syn._subtile_synth = subtile_synth_spec
            on_planned(abs_syn)
    _band_fence('tau.factor_read', sync_ranks=timing.stage_sync())
    with timing.section('tau.factor_read'):
        capacity = getattr(meta, "tangential_capacity", None)
        # The stages live beside this Σ call, as the admitted schedule named them.
        ambient = (tuple(schedule["capacity_receipt"]["concurrent_with"])
                   if "capacity_receipt" in schedule else None)
        from contextlib import nullcontext
        from common import collectives as _coll_st
        from file_io.tangential_store import face_width as _face_width
        panel_factors, panel_poles = [], []
        _zero_i32 = np.int32(0)

        def _swap_rel(new_arr, old_arr):
            if new_arr is not old_arr:
                _coll_st.release_host_spill(old_arr)
            return new_arr

        class _PrefetchedFactorIO:
            """Depth-1 lookahead proxy feeding prefetched ``factor`` slabs into ``read_tangential_faces``."""

            def __init__(self, inner, pf):
                object.__setattr__(self, "_inner", inner)
                object.__setattr__(self, "_pf", pf)
                object.__setattr__(self, "_cur_token", None)

            def set_token(self, tok) -> None:
                object.__setattr__(self, "_cur_token", tok)

            def read_slab(self, dataset_name, *args, **kwargs):
                tok = object.__getattribute__(self, "_cur_token")
                if dataset_name == "factor" and tok is not None:
                    object.__setattr__(self, "_cur_token", None)
                    return object.__getattribute__(self, "_pf").get(tok)
                return object.__getattribute__(self, "_inner").read_slab(dataset_name, *args, **kwargs)

            def __getattr__(self, name):
                return getattr(object.__getattribute__(self, "_inner"), name)

            def __setattr__(self, name, value):
                setattr(object.__getattribute__(self, "_inner"), name, value)

        _hdr_kmax = int(header.get("Kmax", 0))
        _pf_col_span = (0, kmax) if ((not local) and chunked) else None
        _pf_can_open = (
            len(panels) > 1
            and _hdr_kmax > 0
            and hasattr(io, "open_prefetch")
            and getattr(meta, "mu_basis", None) is not None
        )
        _pf_cm = (
            io.open_prefetch("factor", partition_spec=P(None, "x", None, "y"), max_inflight=2)
            if _pf_can_open else nullcontext(None)
        )
        with _pf_cm as _factor_pf:
            _pf_active = bool(_factor_pf is not None and getattr(_factor_pf, "is_contig", False))
            _io_eff = _PrefetchedFactorIO(io, _factor_pf) if _pf_active else io
            _pf_components = int(header.get("factor_components", 1))
            _pf_c1 = int(_pf_col_span[1]) if _pf_col_span is not None else _hdr_kmax
            _pf_width = _face_width(io.mesh, _hdr_kmax, _pf_col_span) if _pf_active else 0

            def _submit_panel_pf(panel_obj):
                lo_p, hi_p = panel_obj["span"]
                n_q_p = int(hi_p) - int(lo_p)
                return _factor_pf.submit(
                    offset=(int(lo_p), 0, 0, 0),
                    shape=(n_q_p, int(meta.mu_basis.n_canonical), _pf_components, int(_pf_width)),
                    valid_shape=(n_q_p, int(meta.mu_basis.n_logical), _pf_components, int(_pf_c1)),
                )

            _next_pf_tok = _submit_panel_pf(panels[0]) if _pf_active else None
            if local:
                # Both faces store the same physical b: read per panel (one panel on
                # local route) and free raw/intermediate arrays immediately before
                # batch_layout so VRAM never retains redundant full-Q copies.
                from distrib_la import batch_layout
                for p_idx, panel in enumerate(panels):
                    if _pf_active:
                        _io_eff.set_token(_next_pf_tok)
                        _next_pf_tok = (
                            _submit_panel_pf(panels[p_idx + 1])
                            if p_idx + 1 < len(panels) else None
                        )
                    lo, hi = panel["span"]
                    x_raw, _, p_raw, _ = read_tangential_faces(
                        _io_eff, (lo, hi), meta=meta, header=header,
                        column_span=None,
                        orientations=("x",))
                    x_sq = _squeeze_component_zero(mesh_xy)(x_raw)
                    if x_sq is not x_raw:
                        _coll_st.release_host_spill(x_raw)
                    del x_raw
                    x_p = _swap_rel(batch_layout(x_sq, mesh_xy), x_sq)
                    del x_sq
                    pp = _swap_rel(batch_layout(p_raw, mesh_xy), p_raw)
                    del p_raw
                    panel_factors.append((x_p, None))
                    panel_poles.append(pp)
            else:
                from lxkit import memory
                # Read panel-by-panel and delete each raw face immediately after placement /
                # pole-major formatting so Stage-5 tangential Sigma never holds 3x full-Q
                # copies in VRAM simultaneously.
                for p_idx, panel in enumerate(panels):
                    if _pf_active:
                        _io_eff.set_token(_next_pf_tok)
                        _next_pf_tok = (
                            _submit_panel_pf(panels[p_idx + 1])
                            if p_idx + 1 < len(panels) else None
                        )
                    lo, hi = panel["span"]
                    width_p = int(panel["pad_count"])
                    needs_pad = width_p > (int(hi) - int(lo))
                    x_raw, y_raw, pp, _ = read_tangential_faces(
                        _io_eff, (lo, hi), meta=meta, header=header,
                        column_span=(0, kmax) if chunked else None,
                        orientations=("x", "y"))
                    memory.book(memory.priced(sum(
                        math.prod(NamedSharding(mesh_xy, spec).shard_shape(a.shape)) * a.dtype.itemsize
                        for spec, a in zip(factor_specs, (x_raw, y_raw))),
                        "factor faces placed beside the read faces", increment=True))
                    if layout == "face" and not chunked:
                        if needs_pad:
                            x_raw = _swap_rel(_pad_panel_axis0(mesh_xy, factor_specs[0], width_p, 0.0)(x_raw), x_raw)
                            y_raw = _swap_rel(_pad_panel_axis0(mesh_xy, factor_specs[1], width_p, 0.0)(y_raw), y_raw)
                            pp = _swap_rel(_pad_panel_axis0(mesh_xy, P(), width_p, 1.0)(pp), pp)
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
                        is_axis_y = (layout == "axis")
                        x_p = _placer(mesh_xy, factor_specs[0])(x_raw)
                        if x_p is not x_raw:
                            _coll_st.release_host_spill(x_raw)
                        del x_raw
                        y_placer = (
                            _axis_y_placer(mesh_xy, factor_specs[1])
                            if (is_axis_y and not needs_pad and not chunked)
                            else _placer(mesh_xy, factor_specs[1])
                        )
                        y_p = y_placer(y_raw)
                        if y_p is not y_raw:
                            _coll_st.release_host_spill(y_raw)
                        del y_raw
                        if needs_pad:
                            x_p = _swap_rel(_pad_panel_axis0(mesh_xy, factor_specs[0], width_p, 0.0)(x_p), x_p)
                            y_p = _swap_rel(
                                _pad_panel_axis0(
                                    mesh_xy, factor_specs[1], width_p, 0.0,
                                    axis_y_layout=(is_axis_y and not chunked),
                                )(y_p),
                                y_p,
                            )
                            pp = _swap_rel(_pad_panel_axis0(mesh_xy, P(), width_p, 1.0)(pp), pp)
                        if chunked:
                            x_p = _swap_rel(_chunk_major(mesh_xy, factor_specs[0], n_chunks, width)(x_p), x_p)
                            y_p = _swap_rel(
                                _chunk_major(
                                    mesh_xy, factor_specs[1], n_chunks, width,
                                    axis_y_layout=is_axis_y,
                                )(y_p),
                                y_p,
                            )
                            pp = _swap_rel(_chunk_major(mesh_xy, P(), n_chunks, width)(pp), pp)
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
    synthesis.layout = layout
    synthesis.branch_orientation = branch_orientation
    synthesis.w_kernel_for = lambda space: _get_w_kernel(branch_orientation(space))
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
def _chunk_major(mesh_xy, spec, n_chunks, width, axis_y_layout: bool = False):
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
    out_sh = (
        _axis_y_factor_format(mesh_xy, spec, chunked=True)
        if axis_y_layout else NamedSharding(mesh_xy, P(None, *spec))
    )
    return jax.jit(split, out_shardings=out_sh)


def _w_extents(meta, extents):
    """``(rows, cols)`` of one W(τ) parent tile, components merged with their centroids:
    the scalar store's ``(μ, μ)``, or a photon sector's ``(m·n_A, n·n_B)``."""
    if extents is None:
        m = int(meta.mu_basis.n_packed)
        return m, m
    return tuple(int(e) for e in extents)


def _tangential_layout_residents(
    nq: int,
    m: int,
    kmax: int,
    *,
    mesh_xy,
    extents: tuple[int, int] | None = None,
    factors: int = 1,
) -> tuple[int, int, int]:
    """Per-rank resident bytes ``(res_axis, res_local, res_face)`` for tangential W factors."""
    from file_io.tangential_store import face_width

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    ranks = px * py
    rows_w, cols_w = (int(m), int(m)) if extents is None else (int(extents[0]), int(extents[1]))
    nq_i = int(nq)
    k = face_width(mesh_xy, int(kmax))
    pair_axis = (16 * rows_w * k * (1.0 / px + 1.0 / py) if rows_w == cols_w
                 else 16 * k * (rows_w / px + cols_w / py))
    res_axis = int(math.ceil(nq_i * pair_axis + 8 * nq_i * k))
    q_rows = -(-nq_i // ranks)
    res_local = int(16 * q_rows * (rows_w if factors == 1 else rows_w + cols_w) * k + 8 * q_rows * k)
    res_face = int(math.ceil(nq_i * (16 * (rows_w + cols_w) * k / ranks) + 8 * nq_i * k))
    return res_axis, res_local, res_face


def choose_tangential_w_layout(
    nq: int,
    m: int,
    kmax: int,
    *,
    mesh_xy,
    budget_bytes: float,
    linalg: str | None = "local",
    factor_components: int = 1,
    prefer_axis: bool = True,
    extents: tuple[int, int] | None = None,
    factors: int = 1,
) -> tuple[str, int]:
    """Axis 1 of the unified 3-axis Sigma tiling law: deterministic W factor layout.

    Returns ``(layout, resident_bytes_per_rank)``:
      1. ``"axis"``  iff ``prefer_axis`` and ``res_axis <= 0.35 * budget_bytes``
      2. ``"local"`` iff ``prefer_axis`` and ``linalg != "distributed"`` and
         ``nq >= P`` and ``factor_components == 1`` and ``res_local <= res_face``
         (never rejects ``"local"`` onto ``"face"`` when ``"local"`` uses strictly
         less resident HBM, eliminating the 2x HBM inversion cliff)
      3. ``"face"``  otherwise.
    """
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    ranks = px * py
    nq_i = int(nq)
    budget = max(0.0, float(budget_bytes))

    res_axis, res_local, res_face = _tangential_layout_residents(
        nq_i, int(m), int(kmax), mesh_xy=mesh_xy, extents=extents, factors=factors,
    )
    if prefer_axis and res_axis <= 0.35 * budget:
        return "axis", res_axis

    if (prefer_axis and linalg != "distributed" and nq_i >= ranks
            and int(factor_components) == 1 and res_local <= res_face):
        return "local", res_local

    return "face", res_face


def _tangential_panel_cost(meta, header, b, c, *, mesh_xy, layout="face", extents=None,
                           row_window=None):
    """Price the new buffers of one b-parent x c-column synthesis panel.

    Native ``lorrax_lg_project`` FFI projects ``(W_slab, Wt_slab)`` in-place with
    zero intermediate copies (``2.0 * b * tile``, no legacy 11.3x XLA bloat).
    ``row_window`` is accepted only as a legacy keyword compatibility argument.
    """
    rows, cols = _w_extents(meta, extents)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile = 16 * rows * cols // (px * py)
    multiple = combined_divisor(px, py)
    c = padded_axis(c, multiple, name="tangential_K_chunk").carrier
    faces = 16 * b * c * (rows + cols) / (px * py)
    axis_faces = (16 * b * rows * c * (1 / px + 1 / py) if rows == cols
                  else 16 * b * c * (rows / px + cols / py))
    if extents is not None:
        peak = 6 * b * tile + 8 * b + 40 * b * c * (rows + cols) / (px * py) + 64 * b * c
        if layout == "axis":
            peak += 2 * axis_faces
            faces = axis_faces
        return dict(resident_bytes_per_rank=int(np.ceil(faces)),
                    workspace_bytes_per_rank=int(np.ceil(peak - faces)))
    eff_rows = rows / px if row_window is None else float(min(int(row_window), rows // px))
    eff_tile = tile if row_window is None else 16 * eff_rows * (cols / py)
    workspace = 2.0 * b * eff_tile + 8 * b + 64 * b * c
    if layout == "axis":
        faces = axis_faces
        workspace += 16 * b * c * eff_rows
    return dict(resident_bytes_per_rank=int(np.ceil(faces)),
                workspace_bytes_per_rank=int(np.ceil(workspace)))


def _tangential_resident_bytes(meta, header, *, mesh_xy, layout, extents=None):
    """Per-rank bytes of the factors the synthesis holds for a whole Σ call."""
    from file_io.tangential_store import face_width

    rows, cols = _w_extents(meta, extents)
    nq = int(header["n_q_irr"])
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    k = face_width(mesh_xy, int(header["Kmax"]))
    if layout == "local":
        q_rows = -(-nq // (px * py))
        return int(16 * q_rows * rows * k + 8 * q_rows * k)
    pair = (16 * (rows + cols) * k / (px * py) if layout == "face" else
            16 * rows * k * (1 / px + 1 / py) if rows == cols else 16 * k * (rows / px + cols / py))
    return int(np.ceil(nq * pair + 8 * nq * k))


def _tangential_local_price(meta, header, *, mesh_xy, extents=None, factors=1,
                            slab_extents: tuple[int, int] | None = None):
    """Per-rank ``(resident, workspace)`` bytes of slab-sliced whole-parent synthesis.

    Resident: the one whole-parent factor ``[ceil(nq/P), μ, K̄]`` (HALF of ``"face"``!)
    and its poles.  Workspace: per-slab ``batch_gram`` operands + slab output +
    native FFI ``(W_slab, Wt_slab)`` pair (``2 * tile`` for scalar FFI; ``6 * tile``
    for photon sectors).
    """
    from file_io.tangential_store import face_width

    m, n = _w_extents(meta, extents)
    nq = int(header["n_q_irr"])
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    ranks = px * py
    k = face_width(mesh_xy, int(header["Kmax"]))
    rows = -(-nq // ranks)
    resident = 16 * rows * (m if factors == 1 else m + n) * k + 8 * rows * k
    if extents is not None:
        workspace = (16 * (m + n) * k + 2 * factors * 16 * rows * m * n
                     + 6 * -(-16 * nq * m * n // ranks))
        return int(resident), int(workspace)
    s_mu, s_nu = ((m // px, n // py) if slab_extents is None
                  else (min(int(slab_extents[0]), m // px), min(int(slab_extents[1]), n // py)))
    s_m, s_n = px * s_mu, py * s_nu
    workspace = (16 * (s_m + s_n) * k + 2 * 16 * rows * s_m * s_n
                 + 2 * -(-16 * nq * s_m * s_n // ranks))
    return int(resident), int(workspace)


def tangential_panel_route(meta, header, *, mesh_xy, layout, budget, unit, extents=None,
                           prefer_axis=True, row_window=None):
    """``(layout, best)``: the factor placement and synthesis panel the budget admits."""
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    nq, kmax = int(header["n_q_irr"]), int(header["Kmax"])
    sector = extents is not None
    multiple = combined_divisor(px, py)

    def workspace(b, c, lay):
        return _tangential_panel_cost(meta, header, b, c, mesh_xy=mesh_xy,
                                      layout=lay, extents=extents,
                                      row_window=row_window)["workspace_bytes_per_rank"]

    def search(lay):
        best = None
        if sector:
            left = budget - _tangential_resident_bytes(
                meta, header, mesh_xy=mesh_xy, layout=lay, extents=extents)
            return (1, -nq * kmax, nq, kmax) if workspace(nq, kmax, lay) <= left else None
        rows_w = meta.mu_basis.n_packed
        eff_tile = (16 * rows_w * rows_w / (px * py) if row_window is None
                    else 16 * min(int(row_window), rows_w // px) * (rows_w / py))
        left = budget - _tangential_resident_bytes(
            meta, header, mesh_xy=mesh_xy, layout=lay)
        for b in range(1, nq + 1):
            if b > 1 and b * eff_tile > unit:
                continue
            p1, p2 = workspace(b, multiple, lay), workspace(b, 2 * multiple, lay)
            slope, intercept = p2 - p1, 2 * p1 - p2
            if slope <= 0:
                continue
            c = min(kmax, multiple * ((left - intercept) // slope))
            if c < 1:
                continue
            cost = ((nq + b - 1) // b) * ((kmax + c - 1) // c)
            candidate = (cost, -b * c, b, c)
            if best is None or candidate[:2] < best[:2]:
                best = candidate
        return best

    best = search(layout)
    if layout == "face" and prefer_axis:
        axis_ok = True
        if not sector:
            res_ax = _tangential_resident_bytes(meta, header, mesh_xy=mesh_xy, layout="axis")
            axis_ok = res_ax <= 0.35 * max(0.0, float(budget))
        if axis_ok:
            replicated = search("axis")
            if replicated is not None and (best is None or replicated[0] <= best[0]):
                layout, best = "axis", replicated
    return layout, best


def _tangential_memory_schedule(meta, header, *, mesh_xy, layout="face", stage="sigma",
                                 linalg=None, extents=None, factors=1,
                                 allow_row_window=True, prefer_axis=True):
    """Price the resident factors, size the τ panels from what is left, admit.

    Follows Axis 1 of the unified 3-axis Sigma tiling law for scalar stores:
    ``"axis"`` when resident factors <= 0.35 * budget (and panels fit);
    else ``"local"`` (slab-sliced ``batch_gram``) when ``nq >= P`` and
    ``local_res <= face_res`` (and not forced distributed);
    else ``"face"``.
    """
    del allow_row_window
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
    sector = extents is not None
    if not sector and tuple(int(capacity.geometry[key]) for key in
             ("nq", "nspinor", "nmu", "px", "py")) != (Q, spin, n, px, py):
        raise ValueError("GATE tangential_capacity: store/current-map geometry mismatch")
    U = capacity.U_bytes_per_rank
    if kmax == 0:
        receipt = capacity.reserve(f"{stage}.synthesis", resident_bytes_per_rank=0,
                                   workspace_bytes_per_rank=0, concurrent_with=concurrent)
        return dict(status=receipt["status"], parent_capacity=nq, column_capacity=1,
                    capacity_receipt=receipt, route="empty")
    if not sector:
        tables = _tangential_panel_tables(meta, header, (0, nq), mesh_xy=mesh_xy)
        _require_local_maps(tables["certificates"])
    rows_w, cols_w = _w_extents(meta, extents)
    admission = capacity.reserve(
        f"{stage}.panel_budget", resident_bytes_per_rank=0,
        workspace_bytes_per_rank=0, concurrent_with=concurrent)
    budget = math.floor(admission["available_device_bytes_per_rank"]
                        - admission["aggregate_bytes_per_rank"])
    multiple = combined_divisor(px, py)

    from lxkit import memory as _lx_mem
    linalg_eff = (
        "distributed"
        if (linalg is None and _lx_mem.force_distributed_la() and (px * py) > 1)
        else linalg
    )

    def _schedule_reply(receipt, layout_val, b_val, c_val, res_val, proj_bytes, slab_extents=None):
        out = dict(
            status=receipt["device_budget_status"], unit_bytes=U, factor_layout=layout_val,
            peak_live_bytes_per_rank=receipt["aggregate_bytes_per_rank"],
            peak_in_U=receipt["aggregate_bytes_per_rank"] / U,
            parent_capacity=b_val, column_capacity=c_val,
            resident_factor_bytes_per_rank=res_val,
            caller_live_bytes_per_rank=caller_bytes, capacity_receipt=receipt,
            route="local_parent", inherited_sigma_peak_status="NOT_MEASURED",
            projection_matrix_bytes_per_rank=int(proj_bytes),
        )
        if layout_val != "local":
            out["row_window"] = None
        elif slab_extents is not None:
            out["local_slab_extents"] = tuple(int(v) for v in slab_extents)
        return out

    if not sector:
        axis1_layout, _ = choose_tangential_w_layout(
            nq, rows_w, kmax, mesh_xy=mesh_xy, budget_bytes=budget,
            linalg=linalg_eff, factor_components=int(header.get("factor_components", 1)),
            prefer_axis=prefer_axis, factors=factors)
        if axis1_layout == "axis":
            layout, best = tangential_panel_route(
                meta, header, mesh_xy=mesh_xy, layout="axis",
                budget=budget, unit=U, extents=None, prefer_axis=False)
            if best is None:
                # Axis panels did not fit; fall back cleanly to local (when all ranks
                # stay busy, nq >= P) or face without re-requesting axis.
                can_local = (
                    prefer_axis
                    and linalg_eff != "distributed"
                    and nq >= (px * py)
                    and int(header.get("factor_components", 1)) == 1
                    and _tangential_resident_bytes(
                        meta, header, mesh_xy=mesh_xy, layout="local")
                    <= _tangential_resident_bytes(
                        meta, header, mesh_xy=mesh_xy, layout="face")
                )
                axis1_layout = "local" if can_local else "face"
        if axis1_layout == "local":
            # Price slab-sliced local workspace cleanly (starts at 1x1; shrinks by 2x
            # per axis for sigma if full-face W_slab exceeds remaining room).
            slab_est = None
            res_l, ws_l = _tangential_local_price(
                meta, header, mesh_xy=mesh_xy, factors=factors, slab_extents=None)
            if stage != "w0" and res_l + ws_l > budget:
                lr, lc = rows_w // px, cols_w // py
                d = 2
                while d <= min(lr, lc):
                    cand_s = (max(1, (lr + d - 1) // d), max(1, (lc + d - 1) // d))
                    res_l, ws_l = _tangential_local_price(
                        meta, header, mesh_xy=mesh_xy, factors=factors, slab_extents=cand_s)
                    slab_est = cand_s
                    if res_l + ws_l <= budget:
                        break
                    d *= 2
            from gw.tangential_execution import whole_parent_execution
            execution, whole_resident, whole_workspace = whole_parent_execution(
                lambda e: (_tangential_local_price(meta, header, mesh_xy=mesh_xy,
                                                   factors=factors, slab_extents=slab_est)
                           if e == "local"
                           else (_tangential_resident_bytes(meta, header, mesh_xy=mesh_xy,
                                                             layout="face"), 0)),
                ledger=capacity, whole=int(meta.n_rmu))
            if execution == "local":
                receipt = capacity.reserve(
                    f"{stage}.synthesis", resident_bytes_per_rank=whole_resident,
                    workspace_bytes_per_rank=whole_workspace, concurrent_with=concurrent)
                return _schedule_reply(
                    receipt, "local", nq, kmax, whole_resident,
                    16 * nq * rows_w * cols_w / (px * py), slab_extents=slab_est)
            axis1_layout = "face"
        if axis1_layout == "face":
            layout, best = tangential_panel_route(
                meta, header, mesh_xy=mesh_xy, layout="face",
                budget=budget, unit=U, extents=None, prefer_axis=False)
    else:
        layout, best = tangential_panel_route(
            meta, header, mesh_xy=mesh_xy, layout=layout,
            budget=budget, unit=U, extents=extents, prefer_axis=prefer_axis)
        if (prefer_axis and layout != "axis" and linalg_eff != "distributed" and nq >= (px * py)):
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
                return _schedule_reply(
                    receipt, "local", nq, kmax, whole_resident,
                    16 * nq * rows_w * cols_w / (px * py))

    if sector:
        b, c = nq, kmax
    elif best is None:
        # For "axis" layout (or "face" with explicit slab extents), c scales workspace
        # linearly in c; for full-face ("face", extents=None), c only adds 64 * b * c
        # bytes, so keep the full kmax pole width to avoid a ~200x pole-loop shatter.
        b, c = (1, kmax) if (layout == "face" and extents is None) else (1, multiple)
    else:
        b, c = best[2:]
    footprint = _tangential_panel_cost(meta, header, b, c, mesh_xy=mesh_xy, layout=layout,
                                       extents=extents)
    resident = _tangential_resident_bytes(meta, header, mesh_xy=mesh_xy, layout=layout,
                                          extents=extents)
    projection_bytes = 16 * b * rows_w * cols_w / (px * py)
    if not sector and projection_bytes > U:
        from lxkit import memory
        memory.admit(f"{stage} parent star (all-P logical bound)",
                     memory.priced(projection_bytes, "closed form"), U, device=False)
    receipt = capacity.reserve(
        f"{stage}.synthesis", resident_bytes_per_rank=resident,
        workspace_bytes_per_rank=footprint["workspace_bytes_per_rank"],
        concurrent_with=concurrent)
    return _schedule_reply(receipt, layout, b, c, resident, projection_bytes)


def _admit(compiled, meta, stage, *, native=0, resident=0, counted=0, peak=None):
    """Reserve a compiled executable's peak; ``counted`` argument bytes are charged elsewhere.
    ``peak`` passes an ``aot_kernel_peak_bytes`` breakdown the caller already read (its cuFFT
    term is the announced conservative figure when the query was unavailable). The
    reservation is the largest figure any rank read, so the ledger stays alike on every rank."""
    from runtime.aot_memory import aot_kernel_peak_bytes, agreed_chunk
    del counted
    if peak is None:
        peak = aot_kernel_peak_bytes(compiled)
    meta.tangential_capacity.reserve(
        stage, resident_bytes_per_rank=resident,
        workspace_bytes_per_rank=-agreed_chunk(-(int(peak.resident_increment) + int(native))),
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
