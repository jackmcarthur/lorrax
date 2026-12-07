# Note (fractional translations): the public wfn-unfold helpers
# ``get_gvecs_kfull`` / ``get_cnk_fullzone[_batch]`` lived here until
# P5; that whole pipeline now lives inside
# ``file_io.wfn_loader.WfnLoader`` (eager + phdf5 backends, both
# applying U_spinor + τ phase + TR conjugation in one place).  This
# module retains the sym-table construction (kpoint_map, R_grid,
# unfolded_kpts, …) and the kfull-symmap / q-IBZ helpers used by the
# GW driver.
from functools import cached_property, lru_cache, partial
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
from lxkit import device_put_process_local, device_put_process_local_cached
from lxkit import permute_rows_local as _permute_isdf_rows_local
from .directed_edges import apply_band_matrix_symmetry
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def kgrid_shift_map(nkx, nky, nkz, q_off):
    """C-order fold + umklapp G for the on-grid shift ``k -> k + q_off``; see docs/architecture/symmetry_register.md."""
    nkx, nky, nkz = int(nkx), int(nky), int(nkz)
    qx, qy, qz = (int(v) for v in q_off)
    ix, iy, iz = np.meshgrid(
        np.arange(nkx), np.arange(nky), np.arange(nkz), indexing="ij")
    jx = ix.reshape(-1) + qx
    jy = iy.reshape(-1) + qy
    jz = iz.reshape(-1) + qz
    kpx = np.mod(jx, nkx)
    kpy = np.mod(jy, nky)
    kpz = np.mod(jz, nkz)
    Gx = jx // nkx
    Gy = jy // nky
    Gz = jz // nkz
    kpq_index = (kpx * nky * nkz + kpy * nkz + kpz).astype(np.int32)
    G_umk = np.stack([Gx, Gy, Gz], axis=1).astype(np.int32)
    return kpq_index, G_umk


def _bgw_positive_half_wrap_fractional(q_fractional):
    """Apply BGW's signed-cell wrap while retaining the ``+1/2`` tie."""
    q = np.asarray(q_fractional, dtype=np.float64)
    return np.where(q > 0.5, q - 1.0, q)


def bgw_signed_q_representative(qvec):
    """Return BGW's signed representative for stored fractional q rows; see docs/architecture/symmetry_register.md."""
    q = np.asarray(qvec, dtype=np.float64)
    if q.ndim < 1 or q.shape[-1] != 3:
        raise ValueError(
            "bgw_signed_q_representative: qvec must have trailing shape "
            f"(...,3); got {q.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError(
            "bgw_signed_q_representative: qvec must be finite")
    tol = 32.0 * np.finfo(np.float64).eps
    if np.any(q < -0.5 - tol) or np.any(q >= 1.0 + tol):
        raise ValueError(
            "bgw_signed_q_representative: stored fractional q rows must "
            f"lie in [-1/2,1); got range [{float(np.min(q))},"
            f"{float(np.max(q))}]")
    canonical = np.mod(q, 1.0)
    return np.ascontiguousarray(
        _bgw_positive_half_wrap_fractional(canonical))


def bgw_integer_q_to_fractional(q_int_kgrid, kgrid):
    """Convert BGW integer-grid q labels to wrapped fractional vectors; see docs/architecture/symmetry_register.md."""
    q = np.asarray(q_int_kgrid, dtype=np.float64)
    grid = np.asarray(kgrid, dtype=np.float64)
    if q.ndim < 1 or q.shape[-1] != 3:
        raise ValueError(
            "bgw_integer_q_to_fractional: q_int_kgrid must have trailing "
            f"shape (...,3); got {q.shape}.")
    if grid.shape != (3,):
        raise ValueError(
            "bgw_integer_q_to_fractional: kgrid must have shape (3,); got "
            f"{grid.shape}.")
    if not np.all(np.isfinite(q)) or not np.array_equal(q, np.rint(q)):
        raise ValueError(
            "bgw_integer_q_to_fractional: q_int_kgrid must contain finite "
            "integer labels.")
    if (not np.all(np.isfinite(grid)) or np.any(grid <= 0.0)
            or not np.array_equal(grid, np.rint(grid))):
        raise ValueError(
            "bgw_integer_q_to_fractional: kgrid must contain three finite, "
            f"positive integers; got {grid.tolist()}.")
    return _bgw_positive_half_wrap_fractional(q / grid)


def q_negation_index(kgrid):
    """C-order full-grid permutation ``index(q) -> index(-q)``; see docs/architecture/symmetry_register.md."""
    raw = np.asarray(kgrid)
    if raw.shape != (3,) or not np.all(np.isfinite(raw)):
        raise ValueError(
            "q_negation_index: kgrid must contain three finite positive "
            f"integers; got shape={raw.shape}, values={raw.tolist()}.")
    grid = raw.astype(np.int64)
    if np.any(grid <= 0) or not np.array_equal(raw, grid):
        raise ValueError(
            "q_negation_index: kgrid must contain three finite positive "
            f"integers; got {raw.tolist()}.")
    coords = np.stack(
        np.unravel_index(np.arange(int(np.prod(grid))), tuple(grid)), axis=1)
    neg = (-coords) % grid[None, :]
    return np.ravel_multi_index(neg.T, tuple(grid)).astype(np.int32)


def common_uniform_grid_indices(grid_a, grid_b):
    """Aligned C-order rows shared by two unshifted uniform BZ grids; see docs/architecture/symmetry_register.md."""
    def _grid(name, value):
        raw = np.asarray(value)
        if raw.shape != (3,):
            raise ValueError(
                f"common_uniform_grid_indices: {name} must have shape (3,), "
                f"got {raw.shape}.")
        rounded = np.rint(raw)
        if not np.allclose(raw, rounded, rtol=0.0, atol=0.0):
            raise ValueError(
                f"common_uniform_grid_indices: {name} must contain exact "
                f"integer extents, got {raw.tolist()}.")
        out = rounded.astype(np.int64)
        if np.any(out <= 0):
            raise ValueError(
                f"common_uniform_grid_indices: {name} extents must be "
                f"positive, got {out.tolist()}.")
        return out

    a = _grid("grid_a", grid_a)
    b = _grid("grid_b", grid_b)
    common = np.gcd(a, b)

    axes_a = [np.arange(int(g), dtype=np.int64) * int(na // g)
              for na, g in zip(a, common)]
    axes_b = [np.arange(int(g), dtype=np.int64) * int(nb // g)
              for nb, g in zip(b, common)]
    rows_a_xyz = np.stack(
        np.meshgrid(*axes_a, indexing="ij"), axis=-1).reshape(-1, 3)
    rows_b_xyz = np.stack(
        np.meshgrid(*axes_b, indexing="ij"), axis=-1).reshape(-1, 3)

    def _flat(rows, grid):
        return ((rows[:, 0] * grid[1] + rows[:, 1]) * grid[2]
                + rows[:, 2]).astype(np.int32)

    return _flat(rows_a_xyz, a), _flat(rows_b_xyz, b)


def find_irreducible_bz_points(full_kgrid_int, sym_mats_k, *, irr_kgrid_int=None):
    """For each row of ``full_kgrid_int`` (a full-BZ point in integer kgrid coords), find which IBZ point + ``sym_mats_k`` row maps onto it; see docs/architecture/symmetry_register.md."""
    full = np.asarray(full_kgrid_int, dtype=np.int64)
    Smk = np.asarray(sym_mats_k, dtype=np.int64)
    n_full = int(full.shape[0])
    n_sym = int(Smk.shape[0])
    kg = (full.max(axis=0) + 1).astype(np.int64)

    def _key(qs):
        return ((qs[..., 0] * kg[1] + qs[..., 1]) * kg[2] + qs[..., 2])

    full_keys = _key(full)

    if irr_kgrid_int is None:
        # Derive IBZ as lex-min orbit representatives over full_kgrid_int.
        images = np.einsum('sij,qj->sqi', Smk, full) % kg[None, None, :]
        image_keys = _key(images)
        best_sym = np.argmin(image_keys, axis=0)
        canon_keys = image_keys[best_sym, np.arange(n_full)]
        _, first_idx = np.unique(canon_keys, return_index=True)
        first_idx = np.sort(first_idx)
        irr_keys = canon_keys[first_idx]
        irr_out = full[first_idx].astype(np.int32)
        irr_order = np.argsort(irr_keys)
        irr_keys_sorted = irr_keys[irr_order]
        irr_pos = np.searchsorted(irr_keys_sorted, canon_keys)
        irr_idx = irr_order[irr_pos].astype(np.int32)
    else:
        irr_int = np.asarray(irr_kgrid_int, dtype=np.int64) % kg[None, :]
        irr_out = irr_int.astype(np.int32)
        n_irr = int(irr_int.shape[0])
        # Match existing find_symmetry_ops_simple behavior: outer iter over
        # ikbar without break ⇒ HIGHEST ikbar with any match wins, then
        # lowest sym for that ikbar. Preserves bit-equality with prior code
        # in O(n_sym * n_irr log(n_sym * n_irr) + n_full log(n_sym * n_irr)).
        irr_idx = np.full(n_full, -1, dtype=np.int32)
        sym_idx_pre = np.full(n_full, -1, dtype=np.int32)
        if n_irr > 0 and n_sym > 0 and n_full > 0:
            irr_images = np.einsum('sij,qj->sqi', Smk, irr_int) % kg[None, None, :]
            irr_image_keys = _key(irr_images)  # (n_sym, n_irr)
            # Flatten in (ikbar DESC, s ASC) order; stable argsort + left
            # searchsorted then returns highest ikbar, then lowest s.
            keys_rev = irr_image_keys.T[::-1, :].reshape(-1)
            order = np.argsort(keys_rev, kind="stable")
            sorted_keys = keys_rev[order]
            pos = np.searchsorted(sorted_keys, full_keys, side="left")
            in_bounds = pos < sorted_keys.size
            safe_pos = np.where(in_bounds, pos, 0)
            matched = in_bounds & (sorted_keys[safe_pos] == full_keys)
            if np.any(matched):
                flat_hit = order[safe_pos[matched]]
                irr_idx[matched] = ((n_irr - 1) - (flat_hit // n_sym)).astype(np.int32)
                sym_idx_pre[matched] = (flat_hit % n_sym).astype(np.int32)
        if np.any(irr_idx < 0):
            bad = int(np.argmin(irr_idx))
            raise RuntimeError(
                f"find_irreducible_bz_points: full point at "
                f"full_kgrid_int[{bad}]={full[bad].tolist()} has no preimage "
                "under (sym_mats_k, irr_kgrid_int).")

    # Compute sym_idx for the q-side branch (k-side has it from the lookup above).
    if irr_kgrid_int is None:
        irr_images_self = np.einsum('sij,qj->sqi', Smk, full[first_idx]) % kg[None, None, :]
        irr_image_keys_self = _key(irr_images_self)  # (n_sym, n_irr)
        hit_mat = irr_image_keys_self[:, irr_idx] == full_keys[None, :]
        has_hit = np.any(hit_mat, axis=0)
        if not np.all(has_hit):
            bad = int(np.argmin(has_hit))
            ihit = int(irr_idx[bad])
            raise RuntimeError(
                f"find_irreducible_bz_points: no sym maps IBZ point "
                f"{irr_out[ihit].tolist()} to full point {full[bad].tolist()}.")
        sym_idx = np.argmax(hit_mat, axis=0).astype(np.int32)
    else:
        sym_idx = sym_idx_pre

    return irr_idx, sym_idx, irr_out


def map_full_kpoints_to_irreducible(
    kpoints,
    sym_mats_k,
    full_kpoints,
    *,
    tol=1.0e-6,
):
    """Map full-zone rows to stored k rows without inventing preimages; see docs/architecture/symmetry_register.md."""
    stored = np.asarray(kpoints, dtype=np.float64)
    sym = np.asarray(sym_mats_k, dtype=np.int64)
    full = np.asarray(full_kpoints, dtype=np.float64)
    if stored.ndim != 2 or stored.shape[1:] != (3,):
        raise ValueError(
            "map_full_kpoints_to_irreducible: kpoints must have shape "
            f"(nk,3), got {stored.shape}.")
    if sym.ndim != 3 or sym.shape[1:] != (3, 3) or sym.shape[0] < 1:
        raise ValueError(
            "map_full_kpoints_to_irreducible: sym_mats_k must have shape "
            f"(nsym,3,3) with nsym>0, got {sym.shape}.")
    if full.ndim != 2 or full.shape[1:] != (3,):
        raise ValueError(
            "map_full_kpoints_to_irreducible: full_kpoints must have shape "
            f"(nfull,3), got {full.shape}.")
    tol = float(tol)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError(
            "map_full_kpoints_to_irreducible: tol must be finite and "
            f"positive, got {tol!r}.")

    images = np.einsum("sij,kj->ksi", sym, stored, optimize=True)
    images = np.mod(images, 1.0)
    images[images > 0.99999] = 0.0
    full_wrapped = np.mod(full, 1.0)
    full_wrapped[full_wrapped > 0.99999] = 0.0

    # The same elementwise test |S k_bar - k| < tol on every (full row,
    # stored row, operation), evaluated over bounded blocks of full rows
    # (at most 2**24 compared coordinates per block) instead of one Python
    # iteration per (full row, stored row): 8.5M iterations and 61 s at
    # Fe 20^3 (8000 x 1062 x 16).  The registered tie break is kept: the
    # HIGHEST stored row with any hit wins, then its LOWEST operation.
    n_full, n_stored, n_sym = full.shape[0], stored.shape[0], sym.shape[0]
    parent = np.zeros(n_full, dtype=np.int32)
    op = np.zeros(n_full, dtype=np.int32)
    matched = np.zeros(n_full, dtype=bool)
    block = max(1, (1 << 24) // (n_stored * n_sym * 3))
    for f0 in range(0, n_full, block):
        target = full_wrapped[f0:f0 + block]
        hit = np.all(
            np.abs(images[None, :, :, :] - target[:, None, None, :]) < tol,
            axis=3)                                   # (block, stored, sym)
        row_hit = hit.any(axis=2)
        any_hit = row_hit.any(axis=1)
        last = (n_stored - 1
                - np.argmax(row_hit[:, ::-1], axis=1)).astype(np.int32)
        first_op = np.argmax(
            hit[np.arange(hit.shape[0]), last], axis=1).astype(np.int32)
        parent[f0:f0 + block] = np.where(any_hit, last, 0)
        op[f0:f0 + block] = np.where(any_hit, first_op, 0)
        matched[f0:f0 + block] = any_hit
    return parent, op, matched


@dataclass(frozen=True)
class SpatialOperatorTables:
    """Spatial WFN operations, independent of any k-mesh coverage map."""

    sym_matrices: np.ndarray
    sym_mats_k: np.ndarray
    translations: np.ndarray
    R_cart: np.ndarray
    U_spinor: np.ndarray


def build_spatial_operator_tables(wfn) -> SpatialOperatorTables:
    """Build canonical spatial/antiunitary action tables from a WFN header; see docs/architecture/symmetry_register.md."""
    ntran = int(getattr(wfn, "ntran", 0))
    if ntran < 1:
        raise ValueError(
            f"build_spatial_operator_tables: ntran must be positive, got "
            f"{ntran}.")
    spatial = np.asarray(wfn.sym_matrices[:ntran], dtype=np.int32)
    if spatial.shape != (ntran, 3, 3):
        raise ValueError(
            "build_spatial_operator_tables: active mtrx rows must have shape "
            f"({ntran},3,3), got {spatial.shape}.")
    translations = np.asarray(
        wfn.translations[:ntran], dtype=np.float64)
    if translations.shape != (ntran, 3):
        raise ValueError(
            "build_spatial_operator_tables: active tnp rows must have shape "
            f"({ntran},3), got {translations.shape}.")
    mats_spatial = spatial.transpose(0, 2, 1).copy()
    mats_augmented = np.concatenate(
        [mats_spatial, -mats_spatial], axis=0)
    R_cart = SymMaps.syms_crystal_to_cartesian(wfn)
    U_spinor = SymMaps.get_spinor_rotations(
        wfn, R_cart[:ntran])
    return SpatialOperatorTables(
        sym_matrices=spatial,
        sym_mats_k=mats_augmented,
        translations=translations,
        R_cart=R_cart,
        U_spinor=U_spinor,
    )


@partial(jax.jit, static_argnames=("out_sharding",), inline=True)
def _ibz_rows(arr_full, idx, out_sharding):
    out = arr_full[idx]
    return out if out_sharding is None else jax.lax.with_sharding_constraint(out, out_sharding)


def slice_q_full_to_ibz(arr_full, q_irr_full_idx, *, out_sharding=None):
    """Slice a ``(n_q_full, ...)`` array to its IBZ rows; see docs/architecture/symmetry_register.md.

    One program per shapes and shardings: the rows enter as a host argument."""
    return _ibz_rows(arr_full, np.asarray(q_irr_full_idx, dtype=np.int32), out_sharding)


@jax.jit
def _unfold_identity(value):
    return value


def unfold_isdf_operator(
    V_q_ibz,
    *,
    irr_idx,
    sym_idx,
    sym_perm,
    L_table,
    q_irr_frac,
    mesh_xy,
    n_sym_spatial,
    trs_rule="conj",
    right_sym_perm=None,
    right_L_table=None,
    left_logical_extent=None,
    right_logical_extent=None,
    trs_pair_q_ibz=None,
    axis_local_sym_perm=None,
    right_axis_local_sym_perm=None,
    q_rows=None,
    prepare=False,
):
    """Expand ``V_q_ibz`` over the IBZ to the full BZ, optionally only at ``q_rows``; see docs/architecture/symmetry_register.md.

    For full-grid row ``q`` with parent ``p = irr_idx[q]`` and operation
    ``s = sym_idx[q]``::

        V[q, μ, ν] = C_s[ exp(2πi q_p·(L[s,μ] − L[s,ν])) V_ibz[p, α_s(μ), α_s(ν)] ]

    with ``α_s = sym_perm[s]`` and ``C_s`` the identity on rows
    ``s < n_sym_spatial``.  On antiunitary rows ``C_s`` conjugates
    (``trs_rule='conj'``, a static Hermitian operator) or takes the
    transposed partner (``'pair_transpose'``, an operator at a fixed
    complex time or frequency; ``trs_pair_q_ibz`` supplies it for a
    rectangular operator).

    Parameters
    ----------
    V_q_ibz : (n_q_ibz, n_left, n_right) jax.Array at ``P(None, 'x', 'y')``.
    irr_idx, sym_idx : (n_q_full,) int, host.
    sym_perm : (n_rows, n_left) int source map; ``L_table`` :
        (n_rows, n_left, 3) lattice wraps, both from
        ``centroid_source_map_and_wrap(..., extend_trs=True)``.
    q_irr_frac : (n_q_ibz, 3) float, crystal coordinates.
    mesh_xy : the 2-D ``('x', 'y')`` mesh.
    n_sym_spatial : int, the spatial row count.
    right_sym_perm, right_L_table : the right endpoint's tables when it is a
        different centroid family (both or neither).
    left_logical_extent, right_logical_extent : physical extents inside a
        padded centroid axis; the source maps must preserve the split.
    axis_local_sym_perm, right_axis_local_sym_perm : shard-local source
        maps for orbit-packed endpoints (no ``all_to_all``).

    q_rows : optional replicated int vector of full-zone rows; only those rows are
        expanded.  Host queries refuse invalid rows; traced callers own their
        bounds, and an invalid device row produces NaN.  The same transport and
        q metadata serve full and bounded queries.
    prepare : bool, default False.

    Returns ``(n_q_full or len(q_rows), n_left, n_right)`` at ``P(None, 'x', 'y')``.  Every
    table or shape mismatch raises ``ValueError`` before tracing.
    """
    # Trivial-IBZ short-circuit. When ntran=1 (e.g. nosym runs) the IBZ is
    # already the full BZ — irr_idx is identity, sym_idx is all zeros,
    # sym_perm is identity. The take_along_axis path below is then a
    # no-op but its sharded codegen has been observed to trip an XLA HLO
    # verifier dtype mismatch (s64 broadcast vs s32 operand on a 2×2
    # mesh), so bypass it entirely.
    idx_np = np.asarray(irr_idx)
    sym_np = np.asarray(sym_idx)
    square_defaults = (
        right_sym_perm is None and right_L_table is None
        and left_logical_extent is None and right_logical_extent is None
        and trs_pair_q_ibz is None and axis_local_sym_perm is None
        and right_axis_local_sym_perm is None)

    same_basis_tables = right_sym_perm is None and right_L_table is None
    if (right_sym_perm is None) != (right_L_table is None):
        raise ValueError(
            "unfold_isdf_operator: right_sym_perm and right_L_table must "
            "be supplied together for a rectangular endpoint action")
    left_perm = np.asarray(sym_perm, dtype=np.int32)
    right_perm = (left_perm if right_sym_perm is None else
                  np.asarray(right_sym_perm, dtype=np.int32))
    left_L = np.asarray(L_table, dtype=np.float64)
    right_L = (left_L if right_L_table is None else
               np.asarray(right_L_table, dtype=np.float64))
    if right_axis_local_sym_perm is not None and axis_local_sym_perm is None:
        raise ValueError(
            "unfold_isdf_operator: right_axis_local_sym_perm requires "
            "axis_local_sym_perm")
    left_local_perm = (None if axis_local_sym_perm is None else
                       np.asarray(axis_local_sym_perm, dtype=np.int32))
    right_local_perm = (
        left_local_perm if right_axis_local_sym_perm is None
        else np.asarray(right_axis_local_sym_perm, dtype=np.int32))
    if (not same_basis_tables and left_local_perm is not None
            and right_axis_local_sym_perm is None):
        raise ValueError(
            "unfold_isdf_operator: a rectangular endpoint action must "
            "supply right_axis_local_sym_perm with axis_local_sym_perm")
    if left_perm.ndim != 2 or right_perm.ndim != 2:
        raise ValueError(
            "unfold_isdf_operator: left/right sym_perm tables must both be "
            "rank 2")
    if (left_L.ndim != 3 or left_L.shape[-1] != 3
            or right_L.ndim != 3 or right_L.shape[-1] != 3):
        raise ValueError(
            "unfold_isdf_operator: left/right L_table arrays must both have "
            "shape (n_sym_rows,n_endpoint,3)")
    if getattr(V_q_ibz, "ndim", None) != 3:
        raise ValueError(
            "unfold_isdf_operator: V_q_ibz must have rank 3 "
            "(n_q_ibz,n_left,n_right)")
    n_sym_perm = int(left_perm.shape[0])
    n_sym_perm_right = int(right_perm.shape[0])
    max_sym = int(sym_np.max()) if sym_np.size else -1
    if max_sym >= n_sym_perm or max_sym >= n_sym_perm_right:
        if same_basis_tables:
            raise ValueError(
                f"unfold_isdf_operator: sym_idx contains value {max_sym} "
                f"but sym_perm has only {n_sym_perm} rows.  Build it via "
                "``centroid_source_map_and_wrap(..., extend_trs=True)`` so "
                "it covers the TRS-augmented half of ``sym_mats_k``.")
        raise ValueError(
            f"unfold_isdf_operator: sym_idx contains value {max_sym} "
            "but the left/right sym_perm tables have only "
            f"{n_sym_perm}/{n_sym_perm_right} rows.  Build them via "
            "``centroid_source_map_and_wrap(..., extend_trs=True)`` so they "
            "cover the TRS-augmented half of ``sym_mats_k``.")
    if np.any(sym_np < 0):
        raise ValueError("unfold_isdf_operator: negative action row")
    for perm in (left_perm, right_perm):
        if np.any(np.sort(perm[sym_np], axis=1) != np.arange(perm.shape[1])):
            raise ValueError("unfold_isdf_operator: selected centroid action is unavailable or not bijective")
    requested_trs_rule = trs_rule
    if requested_trs_rule not in ("conj", "pair_transpose"):
        raise ValueError(
            "unfold_isdf_operator: trs_rule must be 'conj' for a Hermitian "
            "operator or 'pair_transpose' for a general operator")
    trs_used = max_sym >= int(n_sym_spatial)
    if not trs_used:
        # Keep centrosymmetric inputs on the historical compiled module.
        trs_rule = "conj"
    if (trs_used and (int(n_sym_spatial) * 2 != n_sym_perm
                     or int(n_sym_spatial) * 2 != n_sym_perm_right)):
        if same_basis_tables:
            raise ValueError(
                f"unfold_isdf_operator: sym_idx uses TRS-augmented rows "
                f"(max={max_sym} ≥ n_sym_spatial={n_sym_spatial}) but "
                f"sym_perm.shape[0]={n_sym_perm} ≠ 2·n_sym_spatial.  "
                "Build sym_perm via ``centroid_source_map_and_wrap(..., "
                "extend_trs=True)``.")
        raise ValueError(
            f"unfold_isdf_operator: sym_idx uses TRS-augmented rows "
            f"(max={max_sym} ≥ n_sym_spatial={n_sym_spatial}) but "
            "left/right sym_perm row counts are "
            f"{n_sym_perm}/{n_sym_perm_right}, not both 2·n_sym_spatial.  "
            "Build both via ``centroid_source_map_and_wrap(..., "
            "extend_trs=True)``.")

    # Forward permutation: gather V_ibz at indices sym_perm[s, μ'] — i.e.,
    # at the FORWARD image of each full-BZ centroid μ' under sym s.
    # Empirically (see ``reports/trs_sym_audit_2026-05-14/test_production_unfold_v_q.py``):
    # V_full[μ', ν'] = phase(μ', ν') · V_ibz[parent, sym_perm[s, μ'],
    # sym_perm[s, ν']] closes to ISDF noise floor on all 36 q's of the
    # CrI3 6×6 30 Ry dump including order-3 ops.  The prior code used
    # inv_perm = argsort(sym_perm) (= π⁻¹) which is a no-op for
    # involutive ops (MoS2 σ_h, Si cubic) but wrong for order-3 (CrI3
    # C3) — that was the silent 4 eV gap on hex systems.
    # The μ pad is baked into the tables at construction
    # (``_resolve_ibz_q_list``: identity tail on the permutation, zero
    # tail on L).  REQUIRE an exact extent match in BOTH directions — a
    # mismatch would otherwise feed ``promise_in_bounds`` gathers with
    # out-of-range indices and clip SILENTLY (the TRS-bug failure
    # shape).  Logical/logical callers (tests, unpadded runs) match
    # trivially.
    fwd_perm = left_perm
    fwd_perm_right = right_perm
    n_left = int(V_q_ibz.shape[-2])
    n_right = int(V_q_ibz.shape[-1])
    if n_left != int(fwd_perm.shape[-1]):
        if same_basis_tables:
            raise ValueError(
                f"unfold_isdf_operator: V_q_ibz μ-extent {n_left} != "
                f"sym_perm extent {int(fwd_perm.shape[-1])}.  Tables carry "
                "the μ pad from construction (_resolve_ibz_q_list); pass V "
                "at the same (padded) extent.")
        raise ValueError(
            f"unfold_isdf_operator: V_q_ibz left extent {n_left} != "
            "left sym_perm extent "
            f"{int(fwd_perm.shape[-1])}.  Tables carry "
            "the endpoint pad from construction (_resolve_ibz_q_list); pass V "
            f"at the same (padded) extent.")
    if n_right != int(fwd_perm_right.shape[-1]):
        raise ValueError(
            f"unfold_isdf_operator: V_q_ibz right extent {n_right} != "
            f"right sym_perm extent {int(fwd_perm_right.shape[-1])}.")
    # Per-(q_full, μ) umklapp phase factor exp(2π i q_irr · L_μ).
    # ``L_table`` is shape (2·ntran, n_rmu, 3) int (any width); promote
    # to float64 then gather to (n_q_full, n_rmu, 3).  ``q_irr_frac`` is
    # (n_q_ibz, 3); we gather to (n_q_full, 3) via ``irr_idx``.  The
    # product qL = q_irr · L is (n_q_full, n_rmu), then the bilinear
    # phase is qL[μ] − qL[ν] (per-q, outer-diff).
    L_arr = left_L
    L_arr_right = right_L
    if (int(L_arr.shape[0]) != n_sym_perm
            or int(L_arr_right.shape[0]) != n_sym_perm_right):
        raise ValueError(
            "unfold_isdf_operator: each L_table must have the same symmetry "
            "row count as its endpoint sym_perm table")
    if int(L_arr.shape[1]) != n_left:
        if same_basis_tables:
            raise ValueError(
                f"unfold_isdf_operator: L_table μ-extent "
                f"{int(L_arr.shape[1])} != V_q_ibz μ-extent {n_left}; "
                "tables and V must share one (padded) extent.")
        raise ValueError(
            "unfold_isdf_operator: left L_table extent "
            f"{int(L_arr.shape[1])} != V_q_ibz left extent {n_left}.")
    if int(L_arr_right.shape[1]) != n_right:
        raise ValueError(
            "unfold_isdf_operator: right L_table extent "
            f"{int(L_arr_right.shape[1])} != V_q_ibz right extent {n_right}.")

    Px = int(mesh_xy.shape['x'])
    Py = int(mesh_xy.shape['y'])
    if left_local_perm is not None:
        if left_local_perm.shape != fwd_perm.shape:
            raise ValueError(
                "unfold_isdf_operator: axis_local_sym_perm must match "
                f"sym_perm shape {fwd_perm.shape}; got "
                f"{left_local_perm.shape}.")
        if right_local_perm.shape != fwd_perm_right.shape:
            raise ValueError(
                "unfold_isdf_operator: right_axis_local_sym_perm must match "
                f"the right sym_perm shape {fwd_perm_right.shape}; got "
                f"{right_local_perm.shape}.")
        if n_left % Px or n_right % Py:
            raise ValueError(
                "unfold_isdf_operator: axis-local maps require endpoint "
                f"extents divisible by X/Y; got {n_left}/{Px} and "
                f"{n_right}/{Py}.")
        left_chunk, right_chunk = n_left // Px, n_right // Py
        for label, global_perm, local_perm, chunk in (
                ("left", fwd_perm, left_local_perm, left_chunk),
                ("right", fwd_perm_right, right_local_perm, right_chunk)):
            global_perm, local_perm = global_perm[sym_np], local_perm[sym_np]
            cert = certify_endpoint_locality(
                global_perm, mesh=mesh_xy, mesh_axis='x' if label == 'left' else 'y')
            if not cert['is_local']:
                raise ValueError(
                    "unfold_isdf_operator: axis-local certification failed: "
                    f"the {label} global source map crosses an axis shard.")
            if not np.array_equal(local_perm, cert['local_perm']):
                raise ValueError(
                    "unfold_isdf_operator: axis-local certification failed: "
                    f"the {label} local offsets disagree with the global "
                    "source map modulo its shard extent.")

    logical_left = n_left if left_logical_extent is None else int(
        left_logical_extent)
    logical_right = n_right if right_logical_extent is None else int(
        right_logical_extent)
    if not 0 < logical_left <= n_left or not 0 < logical_right <= n_right:
        raise ValueError(
            "unfold_isdf_operator: logical left/right extents must be positive "
            f"and within padded {(n_left, n_right)}; got "
            f"{(logical_left, logical_right)}")
    for label, perm, logical, padded in (
            ("left", fwd_perm, logical_left, n_left),
            ("right", fwd_perm_right, logical_right, n_right)):
        used = perm[sym_np] if sym_np.size else perm[:0]
        if (np.any(used[:, :logical] >= logical)
                or np.any(used[:, logical:] < logical)):
            raise ValueError(
                f"unfold_isdf_operator: {label} source maps do not preserve "
                f"the logical/padded split at {logical}/{padded}; regenerate "
                "the authenticated centroid tables with an identity tail")

    if (q_rows is None and square_defaults
            and idx_np.shape[0] == int(V_q_ibz.shape[0])
            and np.array_equal(idx_np, np.arange(idx_np.shape[0]))
            and np.all(sym_np == 0)):
        return (_unfold_identity, (V_q_ibz,)) if prepare else V_q_ibz

    pair_source = None
    if requested_trs_rule == "pair_transpose":
        if trs_pair_q_ibz is None:
            if trs_used and (n_left != n_right or not same_basis_tables):
                raise ValueError(
                    "unfold_isdf_operator: rectangular pair_transpose requires "
                    "trs_pair_q_ibz with reversed endpoint axes")
            if trs_used:
                pair_source = V_q_ibz
        else:
            expected_pair = (int(V_q_ibz.shape[0]), n_right, n_left)
            if tuple(int(v) for v in trs_pair_q_ibz.shape) != expected_pair:
                raise ValueError(
                    "unfold_isdf_operator: trs_pair_q_ibz must have reversed "
                    f"shape {expected_pair}; got {trs_pair_q_ibz.shape}")
            if trs_used:
                pair_source = trs_pair_q_ibz
    elif trs_pair_q_ibz is not None:
        raise ValueError(
            "unfold_isdf_operator: trs_pair_q_ibz is valid only with "
            "trs_rule='pair_transpose'")

    # Pass ALL q-selection and centroid permutation/wrap tables as traced
    # device operands (placed via device_put_process_local_cached) instead of
    # closing over NumPy arrays inside the cached JIT.  Closing over (n_sym,
    # n_mu) tables bakes multi-MB `dense<...>` constants into StableHLO on
    # every unfold and nested stats program; traced operands drop StableHLO
    # from >11 MB to ~10 KB while reusing one compiled executable across
    # distinct geometry tables of the same shape.
    idx_arr = np.asarray(irr_idx, dtype=np.int32)
    sym_arr = np.asarray(sym_idx, dtype=np.int32)
    q_irr_arr = np.asarray(q_irr_frac, dtype=np.float64)
    trs_mask_arr = (sym_arr >= int(n_sym_spatial))
    use_local_perm = left_local_perm is not None
    perm_l_src = _compact_perm_array(left_local_perm if use_local_perm else fwd_perm)
    perm_r_src = _compact_perm_array(right_local_perm if use_local_perm else fwd_perm_right)
    L_l_src = _compact_wrap_array(L_arr)
    L_r_src = _compact_wrap_array(L_arr_right)
    same_perm = (
        perm_l_src.shape == perm_r_src.shape
        and perm_l_src.dtype == perm_r_src.dtype
        and np.array_equal(perm_l_src, perm_r_src)
    )
    same_L = (
        L_l_src.shape == L_r_src.shape
        and L_l_src.dtype == L_r_src.dtype
        and np.array_equal(L_l_src, L_r_src)
    )
    query_size = None
    if q_rows is not None:
        if getattr(q_rows, 'ndim', np.ndim(q_rows)) != 1:
            raise ValueError("unfold_isdf_operator: q_rows must be an integer vector")
        if not np.issubdtype(q_rows.dtype, np.integer):
            raise ValueError("unfold_isdf_operator: q_rows must be an integer vector")
        query_size = int(q_rows.shape[0])
        if query_size == 0:
            raise ValueError("unfold_isdf_operator: q_rows must not be empty")
        if not isinstance(q_rows, (jax.Array, jax.core.Tracer)) and (
                np.any(np.asarray(q_rows) < 0) or np.any(np.asarray(q_rows) >= idx_arr.size)):
            raise ValueError("unfold_isdf_operator: q_rows is outside the full zone")
    fn = _get_unfold_isdf_operator_jit(
        V_q_shape=tuple(int(s) for s in V_q_ibz.shape),
        fwd_perm_arr=perm_l_src,
        fwd_perm_right_arr=perm_r_src,
        idx_arr=idx_arr,
        sym_arr=sym_arr,
        L_arr=L_l_src,
        L_right_arr=L_r_src,
        q_irr_arr=q_irr_arr,
        trs_mask_arr=trs_mask_arr,
        logical_left=logical_left,
        logical_right=logical_right,
        n_sym_spatial=int(n_sym_spatial),
        trs_rule=trs_rule,
        left_local_perm_arr=left_local_perm,
        right_local_perm_arr=right_local_perm,
        same_perm=same_perm,
        same_L=same_L,
        query_size=query_size,
        mesh_xy=mesh_xy)
    q_sh = NamedSharding(mesh_xy, P())
    geom_host = (
        (perm_l_src,)
        + (() if same_perm else (perm_r_src,))
        + (L_l_src,)
        + (() if same_L else (L_r_src,))
    )
    # This owner can also be entered while a larger program is traced. Place
    # host metadata inside ensure_compile_time_eval, never in the cached
    # factory, so tracers never leak into process-global caches.
    with jax.ensure_compile_time_eval():
        q_tables = tuple(
            _place_unfold_table(a, q_sh)
            for a in ((idx_arr, sym_arr, q_irr_arr, trs_mask_arr) + geom_host)
        )
    if q_rows is not None:
        q_tables += (jnp.asarray(q_rows),)
    if pair_source is not None:
        pair_source = jax.device_put(
            pair_source, NamedSharding(mesh_xy, P(None, 'y', 'x')))
        operands = (V_q_ibz, pair_source, q_tables)
    else:
        operands = (V_q_ibz, q_tables)
    return (fn, operands) if prepare else fn(*operands)


def _permute_isdf_operator_axes_local(
    operator_local,
    left_source_map,
    right_source_map,
    *,
    mesh_x: int,
    mesh_y: int,
    left_local_source_map=None,
    right_local_source_map=None,
    left_start=None,
    right_start=None,
):
    """Fuse owner-local maps and use volume-preserving all-to-all for distributed maps.

    ``left_start``/``right_start`` are the offsets of this rank's slice in
    the owner-local maps; ``None`` means the X (left) / Y (right) shard.
    """
    n_left_local = int(operator_local.shape[1])
    n_right_local = int(operator_local.shape[2])
    if left_start is None:
        left_start = jax.lax.axis_index('x') * n_left_local
    if right_start is None:
        right_start = jax.lax.axis_index('y') * n_right_local

    if left_local_source_map is not None:
        local_left = jax.lax.dynamic_slice_in_dim(
            left_local_source_map, left_start, n_left_local,
            axis=1)
        if right_local_source_map is not None:
            local_right = jax.lax.dynamic_slice_in_dim(
                right_local_source_map, right_start, n_right_local,
                axis=1)
            source = local_left[:, :, None] * n_right_local + local_right[:, None, :]
            rows = int(operator_local.shape[0])
            return jnp.take_along_axis(
                operator_local.reshape(rows, -1), source.reshape(rows, -1),
                axis=1, mode='promise_in_bounds').reshape(operator_local.shape)
        permuted_left = jnp.take_along_axis(
            operator_local, local_left[:, :, None], axis=1,
            mode='promise_in_bounds')
    elif mesh_x > 1:
        left_full = jax.lax.all_to_all(
            operator_local, 'x', split_axis=2, concat_axis=1, tiled=True)
        gathered_left = jnp.take_along_axis(
            left_full, left_source_map[:, :, None], axis=1,
            mode='promise_in_bounds')
        permuted_left = jax.lax.all_to_all(
            gathered_left, 'x', split_axis=1, concat_axis=2, tiled=True)
    else:
        permuted_left = jnp.take_along_axis(
            operator_local, left_source_map[:, :, None], axis=1,
            mode='promise_in_bounds')

    if right_local_source_map is not None:
        local_right = jax.lax.dynamic_slice_in_dim(
            right_local_source_map, right_start, n_right_local,
            axis=1)
        return jnp.take_along_axis(
            permuted_left, local_right[:, None, :], axis=2,
            mode='promise_in_bounds')
    if right_source_map is None:
        return permuted_left
    if mesh_y > 1:
        right_full = jax.lax.all_to_all(
            permuted_left, 'y', split_axis=1, concat_axis=2, tiled=True)
        gathered_right = jnp.take_along_axis(
            right_full, right_source_map[:, None, :], axis=2,
            mode='promise_in_bounds')
        return jax.lax.all_to_all(
            gathered_right, 'y', split_axis=2, concat_axis=1, tiled=True)
    return jnp.take_along_axis(
        permuted_left, right_source_map[:, None, :], axis=2,
        mode='promise_in_bounds')


_UNFOLD_ISDF_OPERATOR_JIT_CACHE: dict = {}


def certify_endpoint_locality(source_perm, *, mesh, mesh_axis, active_mask=None):
    """Authenticate packed endpoint maps and report shard locality.

    source_perm[operation,mu] contains global packed source indices. The
    optional active_mask[mu] marks physical rows (holes need not be suffixes).
    Returns a plain dict with is_local, crossing_count and local_perm (None
    when routing is required). This is an eager certificate of actual maps,
    not an assumption about how the centroids were generated.
    """
    perm = np.asarray(source_perm)
    if perm.ndim != 2 or perm.dtype.kind not in 'iu':
        raise ValueError("source_perm must be an integer [operation,mu] table")
    if mesh_axis not in ('x', 'y') or mesh_axis not in mesh.shape:
        raise ValueError("endpoint mesh_axis must be x or y")
    n = perm.shape[1]
    parts = int(mesh.shape[mesh_axis])
    if n < 1 or n % parts:
        raise ValueError("endpoint carrier must tile its mesh axis")
    if np.any(perm < 0) or np.any(perm >= n):
        raise ValueError("endpoint source index is outside its packed carrier")
    if not np.all(np.sort(perm, axis=1) == np.arange(n)):
        raise ValueError("each endpoint source row must be a permutation")
    if active_mask is not None:
        active = np.asarray(active_mask, dtype=bool)
        if active.shape != (n,) or not np.all(active[perm] == active[None, :]):
            raise ValueError("endpoint maps must preserve physical rows and packed holes")
    chunk = n // parts
    crossing = int(np.count_nonzero(perm // chunk != np.arange(n)[None, :] // chunk))
    return dict(is_local=crossing == 0, crossing_count=crossing,
                local_perm=(perm % chunk).astype(np.int32) if crossing == 0 else None,
                endpoint_extent=n, shard_extent=chunk, mesh_axis=mesh_axis)


def endpoint_panel_cost(shape, n_children, *, mesh, mesh_axis, dtype):
    """Conservative live-byte and ring-traffic bounds for one endpoint panel.

    shape is [parents,mu,spin,Kpanel]. Input, output, two rotating/selection
    buffers and elementwise scratch are included; the caller budgets both
    endpoints plus all other live stages against its aggregate limit.
    The reported bytes are analytical bounds, not a compiled peak receipt.
    """
    if len(shape) != 4 or mesh_axis not in ('x', 'y'):
        raise ValueError("endpoint panel requires [parents,mu,spin,K] and axis x|y")
    b, m, spin, k = map(int, shape)
    parts = int(mesh.shape[mesh_axis])
    column_parts = int(mesh.shape["y" if mesh_axis == "x" else "x"])
    if min(b, m, spin, k, int(n_children)) < 1 or m % parts or k % column_parts:
        raise ValueError("endpoint panel extents must be positive and tile its axis")
    item = np.dtype(dtype).itemsize
    parent_bytes = b * (m // parts) * spin * (k // column_parts) * item
    child_bytes = int(n_children) * (m // parts) * spin * (k // column_parts) * item
    # Replicated metadata: source offsets, wraps, phases, action and q rows.
    metadata = int(n_children) * (m * (4 + 24 + 16) + 24 + spin * spin * item)
    return dict(estimated_live_bytes_per_rank=2 * parent_bytes + 6 * child_bytes + metadata,
                ring_bytes_per_rank=(parts - 1) * child_bytes,
                ring_steps=parts - 1, parent_bytes_per_rank=parent_bytes,
                child_bytes_per_rank=child_bytes)


def unfold_endpoint_panel(factor_face, *, irr_idx, sym_idx, q_irr_frac,
                          source_perm, L_table, spin_action_full,
                          n_sym_spatial, active_mask, mesh, mesh_axis,
                          max_live_bytes):
    """Route and transform a bounded factor panel through the ψ action owner.

    factor_face[parents,mu,spin,Kpanel] tiles mu over mesh_axis and K over
    the other mesh axis, exactly like the two wavefunction faces.
    irr_idx/sym_idx[children] name only the requested bounded child-q panel;
    source_perm and L_table are complete packed operation tables. No all-star
    factor cache is constructed. A ring sends one local child panel at a
    time, using only local source-offset gathers. The same routine also
    handles shard-local maps. active_mask[mu] authenticates packed holes.

    Returns (child_face, cost), with child_face[children,mu,spin,Kpanel] in
    the same row-face layout and a plain analytical cost receipt. The caller
    supplies a byte budget already admitted against all other live stages.
    A non-local map costs P_axis-1 collective-permutes per panel per call;
    phase, antiunitary and spin actions delegate to unfold_wavefunction_local.

    For repeated time-node calls, bind immutable metadata in an outer jit::

        route = jax.jit(lambda factors: unfold_endpoint_panel(
            factors, **fixed_metadata)[0],
            in_shardings=face_sharding, out_shardings=face_sharding)

    An outer jit also avoids repeating host metadata authentication and
    budget admission. Eager calls reuse a service-owned kernel with tables
    as traced operands, so changed maps, phases and spin actions cannot
    reuse stale constants. Concrete eager inputs retain the sharding refusal.
    """
    cert = certify_endpoint_locality(source_perm, mesh=mesh,
                                     mesh_axis=mesh_axis, active_mask=active_mask)
    irr = np.asarray(irr_idx, dtype=np.int32)
    sym = np.asarray(sym_idx, dtype=np.int32)
    perm = np.asarray(source_perm, dtype=np.int32)
    wraps = np.asarray(L_table)
    q = np.asarray(q_irr_frac)
    spin = np.asarray(spin_action_full)
    active = np.asarray(active_mask, dtype=bool)
    if (irr.ndim != 1 or sym.shape != irr.shape or len(irr) == 0
            or np.any(irr < 0) or np.any(irr >= factor_face.shape[0])
            or np.any(sym < 0) or np.any(sym >= perm.shape[0])):
        raise ValueError("endpoint panel parent/operation rows are invalid")
    ns = factor_face.shape[2]
    if (factor_face.shape[1] != perm.shape[1]
            or wraps.shape != perm.shape + (3,)
            or q.shape != (factor_face.shape[0], 3)
            or spin.shape != (len(irr), ns, ns)):
        raise ValueError("endpoint panel factor, wrap, q or spin table shape mismatch")
    cost = endpoint_panel_cost(factor_face.shape, len(irr), mesh=mesh,
                               mesh_axis=mesh_axis, dtype=factor_face.dtype)
    if cert['is_local']:
        cost.update(ring_steps=0, ring_bytes_per_rank=0)
    if cost['estimated_live_bytes_per_rank'] > int(max_live_bytes):
        raise ValueError(f"endpoint panel exceeds max_live_bytes: {cost}")
    spec = P(None, mesh_axis, None, "y" if mesh_axis == "x" else "x")
    sh = NamedSharding(mesh, spec)
    # Under an outer jit the input is a tracer, without a concrete sharding.
    # shard_map's in_specs below own its traced layout. Concrete eager inputs
    # still refuse implicit redistribution of a large endpoint panel.
    if (not isinstance(factor_face, jax.core.Tracer)
            and not factor_face.sharding.is_equivalent_to(sh, 4)):
        raise ValueError("endpoint panel must already have its row-face sharding")
    route = _endpoint_panel_kernel(mesh, mesh_axis, cert['is_local'],
                                   int(n_sym_spatial))
    return route(factor_face, irr, sym, perm, wraps, q, spin, active), cost


@lru_cache(maxsize=None)
def _endpoint_panel_kernel(mesh, mesh_axis, is_local, n_sym_spatial):
    """Reuse the endpoint action; changing symmetry tables are traced data."""
    spec = P(None, mesh_axis, None, "y" if mesh_axis == "x" else "x")
    parts = int(mesh.shape[mesh_axis])
    # The permutation is already routed below. The common ψ owner applies
    # its phase/TR/spin rule with an identity local gather afterwards.
    @partial(shard_map, mesh=mesh, in_specs=(spec,) + (P(),) * 7,
             out_specs=spec, check_vma=False)
    def route(x, irr, sym, perm, wraps, q, spin, active):
        nlocal = x.shape[1]
        identity = jnp.broadcast_to(
            jnp.arange(perm.shape[1]) % nlocal, perm.shape)
        owner = jax.lax.axis_index(mesh_axis)
        output = _permute_isdf_rows_local(x[irr], perm[sym], mesh_axis=mesh_axis,
                                          parts=parts, is_local=is_local)
        result = unfold_wavefunction_local(
            output, irr_idx=np.arange(len(irr)), sym_idx=sym,
            k_irr_frac=q[irr], local_perm=identity, L_table=wraps,
            spin_action_full=spin, n_sym_spatial=n_sym_spatial,
            spin_axis=2, mu_axis=1, mesh_axis=mesh_axis)
        mask = jax.lax.dynamic_slice_in_dim(jnp.asarray(active), owner * nlocal,
                                            nlocal, axis=0)
        return jnp.where(mask[None, :, None, None], result, 0)
    return jax.jit(route)


def _apply_unfold_phase_and_trs_local(
    V_full_local, phase_mu, phase_nu, trs_mask, *, pair_transpose: bool,
    transposed: bool = False,
):
    """The umklapp phase and the time-reversal rule on one local tile; see docs/architecture/symmetry_register.md.

    ``transposed=True`` (pair-transpose rule only) returns this tile of the
    TRANSPOSE of the ordinary output, given ``V_full_local`` permuted from the
    swapped source pair (the operator where the ordinary output reads its
    transposed partner, and vice versa).  Element ``[a, b]`` is then
    ``(m_b V[a, b]) n_a`` with the ordinary row factor ``m`` taken at the
    column index and the column factor ``n`` at the row index, in the ordinary
    operand order, so it equals the ordinary ``(m_b V[b, a]) n_a`` bit for bit
    (complex products commute exactly; the operand order keeps any FMA
    contraction the same).  It requires identical row and column phase tables.
    """
    if pair_transpose:
        mu_phase = jnp.where(trs_mask[:, None],
                             jnp.conj(phase_mu), phase_mu)
        nu_phase = jnp.where(trs_mask[:, None],
                             phase_nu, jnp.conj(phase_nu))
        if transposed:
            row_rule_at_columns = jnp.where(trs_mask[:, None],
                                            jnp.conj(phase_nu), phase_nu)
            column_rule_at_rows = jnp.where(trs_mask[:, None],
                                            phase_mu, jnp.conj(phase_mu))
            return (row_rule_at_columns[:, None, :] * V_full_local
                    * column_rule_at_rows[:, :, None])
        return (mu_phase[:, :, None] * V_full_local
                * nu_phase[:, None, :])
    if transposed:
        raise ValueError("a transposed unfold output requires the pair-transpose rule")
    V_full_local = (phase_mu[:, :, None] * V_full_local
                    * jnp.conj(phase_nu)[:, None, :])
    return jnp.where(
        trs_mask[:, None, None], jnp.conj(V_full_local), V_full_local)


def unfold_operator_local(
    operator_parent_local,
    *,
    irr_idx,
    sym_idx,
    q_irr_frac,
    left_local_perm,
    left_L_table,
    right_local_perm,
    right_L_table,
    n_sym_spatial,
    trs_rule='conj',
    transposed_parent_local=None,
    left_mesh_axis='x',
    right_mesh_axis='y',
    transposed_output=False,
):
    """Transport one local rectangular tile from raw parents to full k; see docs/architecture/symmetry_register.md.

    ``transposed_output=True`` (pair-transpose rule, identical left and right
    tables) returns this rank's tile of each child's TRANSPOSE, formed
    locally with no exchange: pass the transposed parent as
    ``operator_parent_local`` and the parent as ``transposed_parent_local``.
    Bitwise the transpose of the ordinary output when the two parents are
    exact transposes (``_apply_unfold_phase_and_trs_local``).

    ``left_mesh_axis``/``right_mesh_axis`` name the mesh axis whose shard of
    the endpoint tables this rank holds (the tables span the whole endpoint
    and are sliced by that axis index).  ``None`` means the tables are
    already this rank's local slice, e.g. a μ batch replicated on every rank
    or an r block owned by one rank of the flat ``('x','y')`` index.
    """
    if trs_rule not in ('conj', 'pair_transpose'):
        raise ValueError("unfold_operator_local trs_rule must be conj|pair_transpose")
    pair_transpose = trs_rule == 'pair_transpose'
    if pair_transpose:
        if transposed_parent_local is None:
            raise ValueError("pair_transpose requires transposed_parent_local")
        if (transposed_parent_local.shape != operator_parent_local.shape
                or transposed_parent_local.dtype != operator_parent_local.dtype):
            raise ValueError("transposed_parent_local must match parent shape/dtype")
    elif transposed_parent_local is not None:
        raise ValueError("transposed_parent_local requires pair_transpose")
    if transposed_output and not (
            pair_transpose
            and np.array_equal(np.asarray(left_local_perm), np.asarray(right_local_perm))
            and np.array_equal(np.asarray(left_L_table), np.asarray(right_L_table))):
        # Element [a, b] of the transpose takes its row factor at the column
        # index: one table must serve both endpoints (host metadata).
        raise ValueError("unfold_operator_local transposed_output needs the pair_transpose "
                         "rule and identical left/right perm and L tables")
    irr = jnp.asarray(irr_idx, dtype=jnp.int32)
    sym = jnp.asarray(sym_idx, dtype=jnp.int32)
    trs_mask = sym >= int(n_sym_spatial)
    left_local_q = jnp.take(
        jnp.asarray(left_local_perm, dtype=jnp.int32), sym, axis=0)
    right_local_q = jnp.take(
        jnp.asarray(right_local_perm, dtype=jnp.int32), sym, axis=0)
    at_irr = jnp.take(operator_parent_local, irr, axis=0)
    if pair_transpose:
        at_irr = jnp.where(trs_mask[:, None, None],
                           jnp.take(transposed_parent_local, irr, axis=0),
                           at_irr)
    mu_local = int(operator_parent_local.shape[1])
    nu_local = int(operator_parent_local.shape[2])
    left_start = (0 if left_mesh_axis is None
                  else jax.lax.axis_index(left_mesh_axis) * mu_local)
    right_start = (0 if right_mesh_axis is None
                   else jax.lax.axis_index(right_mesh_axis) * nu_local)
    for name, table, width, axis in (
            ("left", left_local_perm, mu_local, left_mesh_axis),
            ("right", right_local_perm, nu_local, right_mesh_axis)):
        if axis is None and int(np.shape(table)[1]) != width:
            raise ValueError(
                f"unfold_operator_local: {name}_mesh_axis=None needs the "
                f"{name} tables at the local extent {width}; got "
                f"{int(np.shape(table)[1])}.")
    V_full_local = _permute_isdf_operator_axes_local(
        at_irr, None, None, mesh_x=1, mesh_y=1,
        left_local_source_map=left_local_q,
        right_local_source_map=right_local_q,
        left_start=left_start, right_start=right_start)

    q_per_q = jnp.take(
        jnp.asarray(q_irr_frac, dtype=jnp.float64), irr, axis=0)
    L_left = jnp.take(
        jnp.asarray(left_L_table, dtype=jnp.float64), sym, axis=0)
    L_right = jnp.take(
        jnp.asarray(right_L_table, dtype=jnp.float64), sym, axis=0)
    phase_left = jnp.exp(2j * jnp.pi * jnp.einsum(
        'qi,qmi->qm', q_per_q, L_left).astype(jnp.complex128))
    phase_right = jnp.exp(2j * jnp.pi * jnp.einsum(
        'qi,qmi->qm', q_per_q, L_right).astype(jnp.complex128))
    phase_mu = jax.lax.dynamic_slice_in_dim(
        phase_left, left_start, mu_local, axis=1)
    phase_nu = jax.lax.dynamic_slice_in_dim(
        phase_right, right_start, nu_local, axis=1)
    return _apply_unfold_phase_and_trs_local(
        V_full_local, phase_mu, phase_nu, trs_mask, pair_transpose=pair_transpose,
        transposed=transposed_output)


def unfold_wavefunction_local(
    psi_parent_local,
    *,
    irr_idx,
    sym_idx,
    k_irr_frac,
    local_perm,
    L_table,
    spin_action_full,
    n_sym_spatial,
    spin_axis: int,
    mu_axis: int,
    mesh_axis=None,
):
    """Children ψ_{gk̄} from raw parents on one μ-local slab, by the typed action; see docs/architecture/symmetry_register.md."""
    x = jnp.asarray(psi_parent_local)
    ndim = int(x.ndim)
    mu_axis = int(mu_axis) % ndim
    spin_axis = int(spin_axis) % ndim
    if mu_axis == 0 or spin_axis == 0 or mu_axis == spin_axis:
        raise ValueError(
            "unfold_wavefunction_local: axis 0 is the k axis; mu_axis and "
            f"spin_axis must be distinct non-zero axes, got {mu_axis}, "
            f"{spin_axis}.")
    irr = jnp.asarray(irr_idx, dtype=jnp.int32)
    sym = jnp.asarray(sym_idx, dtype=jnp.int32)
    n_full = int(irr.shape[0])
    mu_loc = int(x.shape[mu_axis])
    perm_rows = jnp.take(jnp.asarray(local_perm, dtype=jnp.int32), sym, axis=0)
    L_rows = jnp.take(jnp.asarray(L_table, dtype=jnp.float64), sym, axis=0)
    k_rows = jnp.take(jnp.asarray(k_irr_frac, dtype=jnp.float64), irr, axis=0)
    phase = jnp.exp(2j * jnp.pi * jnp.einsum(
        'qi,qmi->qm', k_rows, L_rows).astype(jnp.complex128))
    if mesh_axis is not None:
        start = jax.lax.axis_index(mesh_axis) * mu_loc
        perm_rows = jax.lax.dynamic_slice_in_dim(perm_rows, start, mu_loc, axis=1)
        phase = jax.lax.dynamic_slice_in_dim(phase, start, mu_loc, axis=1)
    rows = jnp.take(x, irr, axis=0)
    idx_shape = [1] * ndim
    idx_shape[0] = n_full
    idx_shape[mu_axis] = mu_loc
    rows = jnp.take_along_axis(rows, perm_rows.reshape(idx_shape), axis=mu_axis)
    rows = rows * phase.reshape(idx_shape)
    trs_shape = [1] * ndim
    trs_shape[0] = n_full
    rows = jnp.where((sym >= int(n_sym_spatial)).reshape(trs_shape),
                     jnp.conj(rows), rows)
    U_rows = jnp.asarray(spin_action_full, dtype=rows.dtype)   # (n_full, ns, ns)
    moved = jnp.moveaxis(rows, spin_axis, -1)
    moved = jnp.einsum('qac,q...c->q...a', U_rows, moved)
    return jnp.moveaxis(moved, -1, spin_axis)


def open_spin_block_coefficient(spin_action_full, a: int, b: int):
    """``coef[k, c, d] = U_k[a, c]·conj(U_k[b, d])``: one output spin block; see docs/architecture/symmetry_register.md."""
    U = jnp.asarray(spin_action_full)
    return U[:, int(a), :, None] * jnp.conj(U[:, int(b), None, :])


_UNFOLD_TABLE_CACHE: dict = {}
_UNFOLD_TABLE_CACHE_MAX_ENTRIES = 8
_UNFOLD_TABLE_CACHE_MAX_BYTES = 16 * 1024 * 1024
_UNFOLD_TABLE_CACHE_ENTRY_MAX = 8 * 1024 * 1024


def _place_unfold_table(host_array, sharding):
    """Place an unfold host table on device, reusing identical geometry buffers up to 8 MB.

    Small tables (<= 64 KB) delegate to ``device_put_process_local_cached``.
    Medium compact perm/wrap tables (64 KB..8 MB) use a bounded LRU keyed by
    blake2b digest so repeated streaming unfolds avoid H2D copies and outer
    ``@jax.jit`` callers that unfold twice (e.g. q / -q stats) deduplicate
    their StableHLO constants into a single table.
    """
    arr = np.ascontiguousarray(host_array)
    if arr.nbytes <= 64 * 1024:
        return device_put_process_local_cached(arr, sharding)
    if arr.nbytes > _UNFOLD_TABLE_CACHE_ENTRY_MAX:
        return device_put_process_local(arr, sharding)
    import hashlib
    mesh = sharding.mesh
    key = (
        tuple(mesh.axis_names),
        tuple(int(d.id) for d in mesh.devices.flat),
        tuple(int(s) for s in mesh.devices.shape),
        sharding.spec,
        arr.dtype.str,
        arr.shape,
        hashlib.blake2b(arr.view(np.uint8), digest_size=16).digest(),
    )
    hit = _UNFOLD_TABLE_CACHE.get(key)
    if hit is not None:
        # Touch LRU order
        _UNFOLD_TABLE_CACHE[key] = _UNFOLD_TABLE_CACHE.pop(key)
        return hit[0]
    out = device_put_process_local(arr, sharding)
    nbytes = int(arr.nbytes)
    _UNFOLD_TABLE_CACHE[key] = (out, nbytes)
    total = sum(v[1] for v in _UNFOLD_TABLE_CACHE.values())
    while (len(_UNFOLD_TABLE_CACHE) > _UNFOLD_TABLE_CACHE_MAX_ENTRIES
           or (total > _UNFOLD_TABLE_CACHE_MAX_BYTES and len(_UNFOLD_TABLE_CACHE) > 1)):
        _, (_, evicted) = _UNFOLD_TABLE_CACHE.pop(next(iter(_UNFOLD_TABLE_CACHE)))
        total -= evicted
    return out


def _compact_perm_array(arr) -> np.ndarray:
    """Pack non-negative centroid permutation tables into int16 when <= 32767, else int32."""
    a = np.asarray(arr, dtype=np.int32)
    if a.size == 0:
        return np.ascontiguousarray(a, dtype=np.int16)
    lo, hi = int(np.min(a)), int(np.max(a))
    if 0 <= lo and hi <= 32767:
        return np.ascontiguousarray(a, dtype=np.int16)
    return np.ascontiguousarray(a, dtype=np.int32)


def _compact_wrap_array(arr) -> np.ndarray:
    """Pack integer lattice-wrap tables into the narrowest signed int (int8/16/32), else float64."""
    a = np.asarray(arr)
    if np.issubdtype(a.dtype, np.integer):
        ia = a
    else:
        af = np.asarray(a, dtype=np.float64)
        rounded = np.rint(af)
        if not np.all(af == rounded) or not np.all(np.isfinite(af)):
            return np.ascontiguousarray(af, dtype=np.float64)
        if af.size and (float(np.min(rounded)) < -(1 << 31) or float(np.max(rounded)) >= (1 << 31)):
            return np.ascontiguousarray(af, dtype=np.float64)
        ia = rounded.astype(np.int64)
    if ia.size == 0:
        return np.ascontiguousarray(ia, dtype=np.int8)
    lo, hi = int(np.min(ia)), int(np.max(ia))
    if -128 <= lo and hi <= 127:
        return np.ascontiguousarray(ia, dtype=np.int8)
    if -32768 <= lo and hi <= 32767:
        return np.ascontiguousarray(ia, dtype=np.int16)
    if -(1 << 31) <= lo and hi < (1 << 31):
        return np.ascontiguousarray(ia, dtype=np.int32)
    return np.ascontiguousarray(ia, dtype=np.float64)


def _get_unfold_isdf_operator_jit(
    *, V_q_shape, fwd_perm_arr, fwd_perm_right_arr, idx_arr, sym_arr,
    L_arr, L_right_arr, q_irr_arr, trs_mask_arr, logical_left,
    logical_right, n_sym_spatial, mesh_xy, left_local_perm_arr=None,
    right_local_perm_arr=None, same_perm=None, same_L=None,
    trs_rule="conj", q_tile_bytes=256 << 20, query_size=None,
):
    """Cache transport by shapes, dtypes and layout; all perm/wrap/q tables are traced operands."""
    use_local_perm = left_local_perm_arr is not None
    if same_perm is None:
        same_perm = (
            fwd_perm_arr.shape == fwd_perm_right_arr.shape
            and fwd_perm_arr.dtype == fwd_perm_right_arr.dtype
            and np.array_equal(fwd_perm_arr, fwd_perm_right_arr)
        )
    else:
        same_perm = bool(same_perm)
    if same_L is None:
        same_L = (
            L_arr.shape == L_right_arr.shape
            and L_arr.dtype == L_right_arr.dtype
            and np.array_equal(L_arr, L_right_arr)
        )
    else:
        same_L = bool(same_L)

    key = (
        V_q_shape, int(q_tile_bytes),
        query_size,
        use_local_perm, same_perm, same_L,
        fwd_perm_arr.shape, fwd_perm_arr.dtype.str,
        None if same_perm else (fwd_perm_right_arr.shape, fwd_perm_right_arr.dtype.str),
        idx_arr.shape,
        sym_arr.shape,
        L_arr.shape, L_arr.dtype.str,
        None if same_L else (L_right_arr.shape, L_right_arr.dtype.str),
        q_irr_arr.shape,
        trs_mask_arr.shape,
        int(logical_left), int(logical_right),
        str(trs_rule),
        # Content key, not id(): the streaming sigma path hands a fresh
        # mesh handle per pole batch, and an identity key then retraces
        # and recompiles _do_unfold once per batch (observed: banner-only
        # gwjax.out with per-batch TRACING CACHE MISS for 30+ minutes on
        # a minutes-long deck). Meshes with identical axis names and
        # device ordering produce identical shardings and HLO.
        tuple(mesh_xy.axis_names),
        tuple(int(d.id) for d in mesh_xy.devices.flat),
        tuple(int(s) for s in mesh_xy.devices.shape),
    )
    hit = _UNFOLD_ISDF_OPERATOR_JIT_CACHE.get(key)
    if hit is not None:
        return hit

    del n_sym_spatial, right_local_perm_arr
    n_full = int(idx_arr.size) if query_size is None else int(query_size)
    # Memory contract: never exceed 1× single-tile per rank.  Canonical
    # ordering uses volume-preserving all_to_all redistributions.  An
    # authenticated orbit-packed order instead gathers each axis locally.
    n_left_padded = int(V_q_shape[-2])
    n_right_padded = int(V_q_shape[-1])
    Px = int(mesh_xy.shape['x'])
    Py = int(mesh_xy.shape['y'])
    if (not use_local_perm
            and (n_left_padded % (Px * Py) != 0
                 or n_right_padded % (Px * Py) != 0)):
        if n_left_padded == n_right_padded:
            raise ValueError(
                f"unfold_isdf_operator: n_rmu_padded={n_left_padded} must be "
                f"divisible by Px*Py={Px*Py} for the all_to_all "
                "redistribution.  The μ-padding in Meta should already "
                "enforce this — check that meta.n_rmu_padded is "
                "mesh-divisible.")
        raise ValueError(
            "unfold_isdf_operator: left/right padded extents "
            f"{n_left_padded}/{n_right_padded} must each be divisible by "
            f"Px*Py={Px*Py} for the all_to_all redistribution.  Endpoint "
            "padding should already enforce this; check both authenticated "
            "basis receipts.")
    V_sh = NamedSharding(mesh_xy, P(None, 'x', 'y'))
    pair_transpose = (trs_rule == "pair_transpose")
    operator_specs = ((P(None, 'x', 'y'), P(None, 'x', 'y')) if pair_transpose
                      else (P(None, 'x', 'y'),))
    n_geom = (1 if same_perm else 2) + (1 if same_L else 2)
    n_tables = 4 + n_geom + (0 if query_size is None else 1)
    table_specs = (P(),) * n_tables
    in_specs = operator_specs + (table_specs,)

    @partial(shard_map, mesh=mesh_xy,
             in_specs=in_specs,
             out_specs=P(None, 'x', 'y'),
             check_vma=False)
    def _kernel(*operands):
        # Complete-P output, with the unchanged transport executed on bounded
        # q tiles. Full-k parent gather + endpoint gather + phased output used
        # to coexist (Fe20³/P16:78.8GB), although one output is only 26.15GB.
        V_ibz_local = operands[0]
        q_tables = operands[-1]
        idx_j, sym_j, q_irr_j, trs_mask_j = q_tables[:4]
        off = 4
        perm_l_tbl = q_tables[off]
        off += 1
        if same_perm:
            perm_r_tbl = perm_l_tbl
        else:
            perm_r_tbl = q_tables[off]
            off += 1
        L_l_tbl = q_tables[off]
        off += 1
        L_r_tbl = L_l_tbl if same_L else q_tables[off]
        valid_rows = None
        if query_size is not None:
            rows_j = q_tables[-1]
            valid_rows = (rows_j >= 0) & (rows_j < idx_j.size)
            lookup = jnp.where(valid_rows, rows_j, 0).astype(jnp.int32)
            idx_j = jnp.take(idx_j, lookup, mode='fill', fill_value=0)
            sym_j = jnp.take(sym_j, lookup, mode='fill', fill_value=0)
            trs_mask_j = jnp.take(trs_mask_j, lookup, mode='fill', fill_value=False)
        mu_local, nu_local = n_left_padded // Px, n_right_padded // Py
        q_tile = min(n_full, max(1, int(q_tile_bytes) // (16 * mu_local * nu_local)))

        def transport(idx_q, sym_q, trs_q):
            # Gather q axis (replicated → local selection via idx_q).
            if pair_transpose:
                # ONE source row per full-k row: the partner rows follow the
                # forward rows, and an antiunitary k reads its parent's partner
                # row.  A ``where`` over two gathered candidates is emitted
                # elementwise and loads BOTH values for every output element;
                # one row gather loads one (same values, pure data movement).
                n_parent_rows = int(V_ibz_local.shape[0])
                source_rows = jnp.where(
                    trs_q, idx_q + n_parent_rows, idx_q).astype(jnp.int32)
                V_at_irr = jnp.concatenate(
                    (V_ibz_local, operands[1]), axis=0)[source_rows]
            else:
                V_at_irr = V_ibz_local[idx_q]

            x_idx = jax.lax.axis_index('x')
            y_idx = jax.lax.axis_index('y')
            p_left = jnp.take(perm_l_tbl, sym_q, axis=0).astype(jnp.int32)
            p_right = (p_left if same_perm
                       else jnp.take(perm_r_tbl, sym_q, axis=0).astype(jnp.int32))
            if use_local_perm:
                V_full_local = _permute_isdf_operator_axes_local(
                    V_at_irr, None, None,
                    mesh_x=Px, mesh_y=Py,
                    left_local_source_map=p_left,
                    right_local_source_map=p_right)
            else:
                V_full_local = _permute_isdf_operator_axes_local(
                    V_at_irr, p_left, p_right,
                    mesh_x=Px, mesh_y=Py,
                    left_local_source_map=None,
                    right_local_source_map=None)

            # Umklapp phase: exp(2π i q_irr · (L_μ − L_ν)).  L_μ here
            # is L_table[s(q), μ] — wrap of centroid μ under sym op
            # s(q) (NOT permuted).  See
            # ``reports/trs_sym_audit_2026-05-14/verify_umklapp_user_math.py``.
            # Phase tables are small (~n_q · n_rmu c128 bytes); compute
            # replicated and slice this rank's μ_local / ν_local extent.
            L_left_per_q = jnp.take(L_l_tbl, sym_q, axis=0).astype(jnp.float64)
            q_per_q = jnp.take(q_irr_j, idx_q, axis=0)                        # (n_q_full, 3)
            qL_left = jnp.einsum('qi,qmi->qm', q_per_q, L_left_per_q)
            phase_left = jnp.exp(2j * jnp.pi * qL_left.astype(jnp.complex128))
            if same_L:
                phase_right = phase_left
            else:
                L_right_per_q = jnp.take(L_r_tbl, sym_q, axis=0).astype(jnp.float64)
                qL_right = jnp.einsum('qi,qmi->qm', q_per_q, L_right_per_q)
                phase_right = jnp.exp(2j * jnp.pi * qL_right.astype(jnp.complex128))
            phase_mu = jax.lax.dynamic_slice_in_dim(
                phase_left, x_idx * mu_local, mu_local, axis=1)
            phase_nu = jax.lax.dynamic_slice_in_dim(
                phase_right, y_idx * nu_local, nu_local, axis=1)
            V_full_local = _apply_unfold_phase_and_trs_local(
                V_full_local, phase_mu, phase_nu, trs_q,
                pair_transpose=pair_transpose)
            if (int(logical_left) != n_left_padded
                    or int(logical_right) != n_right_padded):
                global_left = x_idx * mu_local + jnp.arange(mu_local)
                global_right = y_idx * nu_local + jnp.arange(nu_local)
                valid = ((global_left[:, None] < int(logical_left))
                         & (global_right[None, :] < int(logical_right)))
                V_full_local = jnp.where(valid[None], V_full_local, 0)
            return V_full_local

        if q_tile == n_full:
            out = transport(idx_j, sym_j, trs_mask_j)
            return out if valid_rows is None else jnp.where(valid_rows[:, None, None], out, jnp.nan)

        def chunk(out, i):
            # A uniform overlapping final tile avoids padding the large output.
            start = jax.lax.optimization_barrier(jnp.minimum(i * q_tile, n_full - q_tile))
            rows = jax.lax.optimization_barrier(jax.lax.dynamic_slice_in_dim(
                idx_j, start, q_tile, axis=0))
            syms = jax.lax.optimization_barrier(jax.lax.dynamic_slice_in_dim(
                sym_j, start, q_tile, axis=0))
            anti = jax.lax.optimization_barrier(jax.lax.dynamic_slice_in_dim(
                trs_mask_j, start, q_tile, axis=0))
            value = transport(rows, syms, anti)
            return jax.lax.dynamic_update_slice(out, value, (start, jnp.int32(0), jnp.int32(0))), None

        n_tiles = (n_full + q_tile - 1) // q_tile
        out, _ = jax.lax.scan(chunk,
            jnp.zeros((n_full, mu_local, nu_local), V_ibz_local.dtype),
            jnp.arange(n_tiles, dtype=jnp.int32), unroll=1)
        return out if valid_rows is None else jnp.where(valid_rows[:, None, None], out, jnp.nan)

    if pair_transpose:
        # Preserve a producer's reversed-axis placement; transposing an
        # already oriented partner must not first reshard it back to X/Y.
        partner_sh = NamedSharding(mesh_xy, P(None, "y", "x"))
        q_sh = tuple(NamedSharding(mesh_xy, P()) for _ in table_specs)

        @partial(jax.jit, in_shardings=(V_sh, partner_sh, q_sh), out_shardings=V_sh)
        def _do_unfold(V_ibz, pair_ibz, q_tables):
            transposed = jax.lax.with_sharding_constraint(
                jnp.swapaxes(pair_ibz, -2, -1), V_sh)
            return _kernel(V_ibz, transposed, q_tables)
    else:
        q_sh = tuple(NamedSharding(mesh_xy, P()) for _ in table_specs)

        @partial(jax.jit, in_shardings=(V_sh, q_sh), out_shardings=V_sh)
        def _do_unfold(V_ibz, q_tables):
            return _kernel(V_ibz, q_tables)

    _UNFOLD_ISDF_OPERATOR_JIT_CACHE[key] = _do_unfold
    return _do_unfold


def _rotate_open_spin_centroid_operator(spatial, spin):
    """Apply the typed spin action with two local contractions over resident spin axes.

    ``spatial`` is centroid-major ``(k, mu, s, nu, s')``: the spin axes are
    2 and 4, each minor to its centroid axis, exactly as the GEMM merges them.
    """
    from symmetry_maps.unfold_load import _rotate_endpoints
    ns = int(spatial.shape[2])
    if spatial.shape[4] != ns or tuple(np.shape(spin)[1:]) != (ns, ns):
        raise ValueError("Operator spin axes and typed spin action disagree.")
    return _rotate_endpoints(spatial, spin, spin, spin, spin)


def unfold_spin_centroid_operator(
    operator_ibz,
    *,
    irr_idx,
    sym_idx,
    sym_perm,
    L_table,
    k_irr_frac,
    spin_action_full,
    n_sym_spatial,
    mesh_xy,
    logical_centroid_extent=None,
    axis_local=False,
    operator_transpose=None,
    right_sym_perm=None,
    right_L_table=None,
    conjugate=False,
):
    r"""Unfold an open-spin centroid operator from k parents to full k.

    ``operator_ibz`` has shape ``(nk_parent,mu,s,nu,s)`` and sharding
    ``P(None,'x',None,'y',None)``: centroid-major, the order a GEMM over the
    merged endpoint ``mu*ns + s`` produces.  Each endpoint pair merges into
    :func:`unfold_isdf_operator`'s ``(nk, mu*ns, nu*ns)`` by a reshape, the
    transported operator splits back by a reshape, and the result is returned
    in the same order -- no layout copy on either side of the transport --
    then rotated by the canonical spin representation::

        O_k[mu,a,nu,b] = U_k[a,c]
            O_parent[alpha(mu),c,alpha(nu),d] U_k[b,d]^* .

    On an antiunitary row the parent operator is transposed in the complete
    ``(spin,centroid)`` endpoint space, not merely conjugated.  This matters
    for a real-time Green function whose band weights are complex:
    ``Theta G(t) Theta^-1`` uses ``G(t)^T``; ``conj(G(t))`` would silently
    reverse ``t``.  The underlying ``pair_transpose`` rule also owns the
    nonsymmorphic lattice-wrap phase.

    ``operator_transpose`` supplies the conjugated-face operator on the
    same X/Y shards. Its reverse-axis view supplies the lower owner's
    pair-transpose rule without a processor-axis exchange.

    ``axis_local=True`` is accepted only when the supplied packed global
    source maps prove that every endpoint gather stays within its X/Y shard.
    The lower-level owner authenticates that claim before compiling the
    collective-free local-gather kernel.

    ``conjugate=True`` returns ``conj(O_k)`` at no extra pass: the conjugate
    rides the gather's own fusion and the spin action takes ``conj(U)``,
    since ``conj(U X U^dagger) = conj(U) conj(X) conj(U)^dagger`` holds
    exactly in IEEE arithmetic (negation commutes with every product and
    sum).  A consumer that needs the conjugated Green (the chi0 pair) would
    otherwise materialise a second full-k copy after the opaque rotation.
    """
    shape = tuple(int(v) for v in operator_ibz.shape)
    if len(shape) != 5 or shape[2] != shape[4]:
        raise ValueError(
            "unfold_spin_centroid_operator: operator_ibz must have shape "
            f"(nk,mu,s,nu,s); got {shape}.")
    nk_parent, n_left, ns, n_right, _ = shape
    spin = np.asarray(spin_action_full, dtype=np.complex128)
    n_full = int(np.asarray(irr_idx).shape[0])
    if spin.shape != (n_full, ns, ns):
        raise ValueError(
            "unfold_spin_centroid_operator: spin_action_full must be "
            f"({n_full},{ns},{ns}); got {spin.shape}.")
    if int(np.asarray(k_irr_frac).shape[0]) != nk_parent:
        raise ValueError(
            "unfold_spin_centroid_operator: k_irr_frac and operator_ibz "
            f"must share nk_parent={nk_parent} rows.")

    perm = np.asarray(sym_perm, dtype=np.int32)
    wraps = np.asarray(L_table)
    if perm.shape[1:] != (n_left,) or wraps.shape != perm.shape + (3,):
        raise ValueError(
            "unfold_spin_centroid_operator: sym_perm/L_table must have "
            f"shapes (n_sym,{n_left})/(n_sym,{n_left},3); got "
            f"{perm.shape}/{wraps.shape}.")

    rows = np.asarray(sym_idx, dtype=np.int32)
    if (np.any(rows < 0) or np.any(rows >= perm.shape[0])
            or np.any(np.sort(perm[rows], axis=1) != np.arange(n_left))):
        raise ValueError("unfold_spin_centroid_operator: selected centroid action is unavailable or not bijective")

    # Merge order is (mu, spin), so a source centroid alpha(mu) expands to
    # the contiguous source rows alpha(mu)*ns + spin.  L is spin-independent.
    spin_slot = np.arange(ns, dtype=np.int32)
    perm_ms = (perm[:, :, None] * ns + spin_slot[None, None, :]).reshape(
        perm.shape[0], n_left * ns)
    perm_ms[np.all(perm == -1, axis=1)] = -1
    wraps_ms = np.repeat(wraps, ns, axis=1)
    logical_mu = (n_left if logical_centroid_extent is None else
                  int(logical_centroid_extent))
    if not 0 < logical_mu <= n_left:
        raise ValueError(
            "unfold_spin_centroid_operator: logical_centroid_extent must be "
            f"inside (0,{n_left}]; got {logical_mu}.")

    flat_sh = NamedSharding(mesh_xy, P(None, 'x', 'y'))
    out_sh = NamedSharding(mesh_xy, P(None, 'x', None, 'y', None))
    # Centroid-major storage makes the merged endpoint ``mu*ns + s`` a pure
    # reshape of the operator: no layout copy on either side of the transport.
    flat = jax.lax.with_sharding_constraint(
        operator_ibz.reshape(nk_parent, n_left * ns, n_right * ns), flat_sh)
    local_perm = None
    if bool(axis_local):
        px = int(mesh_xy.shape['x'])
        if (n_left * ns) % px:
            raise ValueError(
                "unfold_spin_centroid_operator: merged endpoint extent "
                f"{n_left * ns} is not divisible by X={px}.")
        local_perm = np.where(perm_ms < 0, -1, perm_ms % ((n_left * ns) // px))
    right_perm = perm if right_sym_perm is None else np.asarray(right_sym_perm)
    right_wraps = wraps if right_L_table is None else np.asarray(right_L_table)
    right_perm_ms = (right_perm[:, :, None] * ns + spin_slot).reshape(
        right_perm.shape[0], n_right * ns)
    right_wraps_ms = np.repeat(right_wraps, ns, axis=1)
    right_local_perm = (right_perm_ms % ((n_right * ns) // int(mesh_xy.shape['y']))
                        if axis_local else None)
    pair = None
    if operator_transpose is not None:
        if operator_transpose.shape != operator_ibz.shape:
            raise ValueError("operator_transpose must match the parent shape")
        pair = jnp.swapaxes(operator_transpose.reshape(flat.shape), -2, -1)
    flat_full = unfold_isdf_operator(
        flat,
        irr_idx=irr_idx,
        sym_idx=sym_idx,
        sym_perm=perm_ms,
        L_table=wraps_ms,
        q_irr_frac=k_irr_frac,
        mesh_xy=mesh_xy,
        n_sym_spatial=n_sym_spatial,
        trs_rule="pair_transpose",
        trs_pair_q_ibz=pair,
        left_logical_extent=logical_mu * ns,
        right_logical_extent=n_right * ns,
        axis_local_sym_perm=local_perm,
        right_sym_perm=None if right_sym_perm is None else right_perm_ms,
        right_L_table=None if right_L_table is None else right_wraps_ms,
        right_axis_local_sym_perm=right_local_perm,
    )
    spatial = flat_full.reshape(n_full, n_left, ns, n_right, ns)
    if conjugate:
        spatial = jnp.conj(spatial)
        spin = np.conj(spin)
    # Keep the irregular centroid gather and the small dense spin action as
    # two device kernels.  Fusing them makes each gathered value feed four
    # output blocks and was 1.58x slower on the real P4 Si operator, whereas
    # this barrier measures at the sum of the independent bandwidth kernels.
    spatial = jax.lax.optimization_barrier(spatial)
    rotated = _rotate_open_spin_centroid_operator(spatial, spin)
    return jax.lax.with_sharding_constraint(rotated, out_sh)


def _unimodular_inverse(S_full, s):
    """Integer inverse of one reciprocal symmetry row, refusing a non-unimodular row."""
    S_inv = np.rint(np.linalg.inv(S_full)).astype(np.int64)
    if not np.array_equal(S_full @ S_inv, np.eye(3, dtype=np.int64)):
        raise ValueError(
            f"unfold_isdf_one_leg: symmetry row {s} is not unimodular.")
    return S_inv


def _one_leg_star_rows(*, sym, sym_idx, q_irr_frac, kgrid, n_q_parent):
    """Validated full-q star rows shared by the one-leg relabel and action."""
    q_full_int = np.asarray(sym.kvecs_asints, dtype=np.int64)
    grid = np.asarray(kgrid, dtype=np.int64).reshape(3)
    q_parent_int = np.asarray(sym.q_irr_kgrid_int, dtype=np.int64)
    n_q_full = int(np.prod(grid))
    if q_full_int.shape != (n_q_full, 3):
        raise ValueError(
            "unfold_isdf_one_leg: SymMaps.kvecs_asints disagrees with its "
            f"kgrid {tuple(grid)}; got {q_full_int.shape}.")
    idx = np.asarray(sym.irr_idx_q, dtype=np.int32)
    rows = np.asarray(sym_idx, dtype=np.int32)
    if idx.shape != (n_q_full,) or rows.shape != (n_q_full,):
        raise ValueError(
            "unfold_isdf_one_leg: SymMaps.irr_idx_q and policy sym_idx must "
            f"both have shape ({n_q_full},); got {idx.shape}, {rows.shape}.")
    if int(q_parent_int.shape[0]) != int(n_q_parent):
        raise ValueError(
            "unfold_isdf_one_leg: zeta q extent does not match the SymMaps "
            f"q-IBZ ({int(n_q_parent)} != {int(q_parent_int.shape[0])}).")

    q_parent = np.asarray(q_irr_frac, dtype=np.float64)
    q_parent_expected = bgw_integer_q_to_fractional(q_parent_int, grid)
    if q_parent.shape != q_parent_expected.shape or not np.allclose(
            q_parent, q_parent_expected, rtol=0.0, atol=1e-12):
        raise ValueError(
            "unfold_isdf_one_leg: q_irr_frac is not the BGW-wrapped "
            "SymMaps.q_irr_kgrid_int table; the zeta G labels and the star "
            "map would describe different parent momenta.")
    q_full = bgw_integer_q_to_fractional(q_full_int, grid)

    S_all = np.asarray(sym.sym_mats_k, dtype=np.int64)
    n_spatial = int(np.asarray(sym.sym_matrices).shape[0])
    if S_all.shape[0] != 2 * n_spatial:
        raise ValueError(
            "unfold_isdf_one_leg: SymMaps.sym_mats_k must contain spatial "
            "and TRS-augmented halves.")
    if np.any(rows < 0) or np.any(rows >= S_all.shape[0]):
        raise ValueError(
            "unfold_isdf_one_leg: policy sym_idx contains a row outside "
            f"[0,{S_all.shape[0]}).")
    return q_full, q_parent, idx, rows, S_all, n_spatial


def isdf_one_leg_source_slots(gvec_components, *, sym, sym_idx, q_irr_frac,
                              kgrid):
    """Parent G-sphere slot of every full-q literal-G=0 one-leg coefficient; see docs/architecture/symmetry_register.md."""
    gvec = np.asarray(gvec_components, dtype=np.int32)
    if gvec.ndim != 3 or gvec.shape[1] != 3:
        raise ValueError(
            "isdf_one_leg_source_slots: gvec_components must have shape "
            f"(n_q_ibz, 3, n_G); got {gvec.shape}.")
    q_full, q_parent, idx, rows, S_all, _ = _one_leg_star_rows(
        sym=sym, sym_idx=sym_idx, q_irr_frac=q_irr_frac, kgrid=kgrid,
        n_q_parent=gvec.shape[0])
    source_slot = np.empty(int(idx.shape[0]), dtype=np.int32)
    for iq in range(int(idx.shape[0])):
        s = int(rows[iq])
        p = int(idx[iq])
        S_full = S_all[s]
        S_inv = _unimodular_inverse(S_full, s)
        K_parent = S_inv @ q_full[iq]
        G_parent_f = K_parent - q_parent[p]
        G_parent = np.rint(G_parent_f).astype(np.int32)
        if not np.allclose(G_parent_f, G_parent, rtol=0.0, atol=1e-12):
            raise ValueError(
                "unfold_isdf_one_leg: exact q/G relabel failed at full q "
                f"{iq}: parent={p}, sym={s}, "
                f"G_parent={G_parent_f.tolist()}.")
        if not np.allclose(S_full @ (q_parent[p] + G_parent), q_full[iq],
                           rtol=0.0, atol=1e-12):
            raise ValueError(
                "unfold_isdf_one_leg: reconstructed parent q+G does not "
                f"map to literal full-zone G=0 at q {iq}.")
        hits = np.flatnonzero(np.all(
            gvec[p].T == G_parent[None, :], axis=1))
        if hits.size != 1:
            raise ValueError(
                "GATE isdf_one_leg_parent_g: literal full-zone G=0 at "
                f"q={iq} requires parent q={p}, G={G_parent.tolist()}, "
                f"but the stored zeta sphere contains {int(hits.size)} "
                "exact matches.  Increase zeta_cutoff_ry if it is "
                "missing; a one-leg coefficient cannot be reconstructed "
                "from parent G=0 alone.")
        source_slot[iq] = int(hits[0])
    return source_slot


_UNSET_BASIS = object()

#: Rows of the circular current basis: j_± = (j_x ± i j_y)/√2 and j_z.
CIRCULAR_CURRENT_ROWS = np.array([[1.0, 1.0j, 0.0], [1.0, -1.0j, 0.0],
                                  [0.0, 0.0, np.sqrt(2.0)]], dtype=np.complex128) / np.sqrt(2.0)


def current_component_action(sym, rows, basis_rows):
    """Action of typed rows on the Dirac-current index in the basis ``basis_rows``.

    ``basis_rows`` is None (Cartesian, the polar time-odd ``R``) or a unitary
    ``B`` whose row c is component c's Cartesian coefficients.  A unitary row
    acts as ``B R Bᴴ``; an antiunitary row, applied after the conjugation of
    its operand, as ``B R Bᵀ`` (``R`` is real).
    """
    action = np.asarray(sym.cartesian_action(rows, axial=False, time_odd=True), dtype=np.float64)
    if basis_rows is None:
        return action
    B = np.asarray(basis_rows, dtype=np.complex128)
    _, _, anti = sym.operation_rows(np.asarray(rows))
    anti = np.asarray(anti, dtype=bool).reshape(-1)[:, None, None]
    return np.where(anti, B @ action @ B.T, B @ action @ B.conj().T)


#: Decimals ``R_cart`` is rounded to (:meth:`SymMaps.syms_crystal_to_cartesian`): no entry of
#: a Cartesian action is known below this quantum, so no test on it may be tighter.
R_CART_DECIMALS = 10
#: The monomial test's tolerance in units of the action's own noise
#: (:func:`cartesian_action_noise`).  Lattice rounding leaves off-pattern entries of 0.5 to
#: 0.6 of that noise (cells typed with six to nine digits); a unique axis tilted off z by
#: more than about six times the noise is a real violation and still refuses.
MONOMIAL_NOISE_MARGIN = 8.0
#: A Cartesian action farther than this from an isometry is refused before the basis test:
#: the tolerance at which this module accepts an operation as a symmetry of the atoms and
#: of the k grid (``validate_atomic_symmetries``, ``validate_kgrid_unfolding``).
CARTESIAN_ACTION_NOISE_MAX = 1.0e-6


def cartesian_action_noise(action):
    """How far a Cartesian action table is from exact isometries: ``max |R Rᵀ − 1|``.

    The integer operations are exact; their Cartesian form ``Aᵀ S A⁻ᵀ`` is orthogonal only as
    far as the lattice vectors themselves are symmetric (a cell typed with nine digits:
    2e-10) and is then rounded to ``R_CART_DECIMALS`` decimals, which floors the result.
    """
    R = np.asarray(action, dtype=np.float64)
    defect = float(np.max(np.abs(R @ np.swapaxes(R, -1, -2) - np.eye(R.shape[-1]))))
    return max(defect, 10.0 ** -R_CART_DECIMALS)


def _monomial(action, tol):
    nz = np.abs(action) > tol
    return bool(np.all(nz.sum(-1) == 1) and np.all(nz.sum(-2) == 1))


def _largest_off_pattern(action):
    """The largest entry that is not its row's leading one (zero for a monomial action)."""
    mag = np.sort(np.abs(np.asarray(action)), axis=-1)
    return float(np.max(mag[..., :-1]))


def select_current_basis(sym):
    """``(name, rows)``: the current-component basis in which every typed row is monomial.

    Separate per-component ISDF fits are covariant exactly when each
    operation maps components to phased (and, antiunitary, conjugated)
    components.  The circular basis about z is monomial for every group with
    a unique z axis (C3, C4, C6, magnetic groups with M ∥ z); Cartesian is
    for the cubic groups.  Circular is preferred when both qualify, so one
    rule serves hexagonal and tetragonal decks.  Refuses a group with
    neither.  Decide it from the PHYSICAL group (the WFN's), never from a
    reduced computational group.

    "Monomial" is decided at the accuracy of the Cartesian action itself,
    ``MONOMIAL_NOISE_MARGIN`` times :func:`cartesian_action_noise`: the action
    is ``R_cart``, rounded to ``R_CART_DECIMALS`` decimals from lattice
    vectors that carry the input file's digits.  A fixed 1e-10 refused bulk
    CrCl3 (R-3, cell typed with nine digits) by 8e-18.
    """
    rows = np.unique(np.concatenate([np.asarray(sym.sym_idx_k).ravel(),
                                     np.asarray(sym.sym_idx_q).ravel()]))
    noise = cartesian_action_noise(current_component_action(sym, rows, None))
    if noise > CARTESIAN_ACTION_NOISE_MAX:
        raise ValueError(
            "GATE current_fit_basis_isometry: got Cartesian operations "
            f"max|R R^T - 1| = {noise:.3e} from an isometry ({len(rows)} rows); want <= "
            f"{CARTESIAN_ACTION_NOISE_MAX:.0e}; why: the WFN's lattice vectors and its integer "
            "operations do not describe one crystal to that accuracy, so no component basis "
            "can be tested; fix: regenerate the WFN from a cell that has the symmetry")
    tol = MONOMIAL_NOISE_MARGIN * noise
    worst = {}
    for name, basis in (("circular", CIRCULAR_CURRENT_ROWS), ("cartesian", None)):
        action = current_component_action(sym, rows, basis)
        if _monomial(action, tol):
            return name, basis
        worst[name] = _largest_off_pattern(action)
    raise ValueError(
        "GATE current_fit_basis: got a group whose current action is monomial in neither the "
        f"circular nor the Cartesian basis ({len(rows)} rows; largest off-pattern entry "
        f"{worst['circular']:.3e} circular, {worst['cartesian']:.3e} Cartesian, against "
        f"{tol:.3e} = {MONOMIAL_NOISE_MARGIN:g} x the action's noise {noise:.3e}); want one "
        "of the two; why: separate current fits are covariant only in a monomial basis; "
        "fix: none in-tree (a unique axis must lie along Cartesian z)")


def unfold_isdf_one_leg(
    zeta_ibz,
    *,
    gvec_components=None,
    source_gvec_components=None,
    sym,
    sym_idx,
    sym_perm,
    L_table,
    q_irr_frac,
    kgrid,
    mesh_xy,
    component_action,
    source_component=None,
    component_basis=_UNSET_BASIS,
):
    """Transport one ISDF Fourier leg from the q-IBZ to the full q grid; see docs/architecture/symmetry_register.md.

    A polar leg names its current ``component_basis`` (None: Cartesian; else
    the rows of :func:`select_current_basis`): the source column of
    :func:`current_component_action` in that basis carries it to the targets.
    """
    action = str(component_action).strip().lower()
    if action not in ("scalar", "polar"):
        raise ValueError(
            "unfold_isdf_one_leg: component_action must be 'scalar' or "
            f"'polar'; got {component_action!r}.")
    if action == "scalar":
        if source_component is not None:
            raise ValueError(
                "unfold_isdf_one_leg: source_component is only meaningful "
                "for component_action='polar'.")
        source = -1
    else:
        if source_component is None or int(source_component) not in (0, 1, 2):
            raise ValueError(
                "unfold_isdf_one_leg: polar action requires "
                "source_component in {0,1,2}.")
        source = int(source_component)

    zshape = tuple(int(v) for v in zeta_ibz.shape)
    preselected = len(zshape) == 2
    if len(zshape) not in (2, 3):
        raise ValueError(
            "unfold_isdf_one_leg: zeta_ibz must be a rank-3 G-sphere or "
            f"rank-2 preselected carrier; got {zshape}.")
    if preselected:
        if gvec_components is not None:
            raise ValueError(
                "unfold_isdf_one_leg: rank-2 preselected input takes "
                "source_gvec_components, not a G-sphere table.")
        source_gvec = np.asarray(source_gvec_components, dtype=np.int32)
        if source_gvec.shape != (zshape[0], 3):
            raise ValueError(
                "unfold_isdf_one_leg: source_gvec_components must have "
                f"shape ({zshape[0]},3); got {source_gvec.shape}.")
        gvec = None
        n_mu = zshape[1]
    else:
        if source_gvec_components is not None:
            raise ValueError(
                "unfold_isdf_one_leg: rank-3 G-sphere input determines its "
                "exact source G internally; do not pass source_gvec_components.")
        gvec = np.asarray(gvec_components, dtype=np.int32)
        if gvec.shape != (zshape[0], 3, zshape[2]):
            raise ValueError(
                "unfold_isdf_one_leg: gvec_components must have shape "
                f"({zshape[0]}, 3, {zshape[2]}); got {gvec.shape}.")
        source_gvec = None
        n_mu = zshape[1]

    q_full, q_parent, idx, rows, S_all, n_spatial = _one_leg_star_rows(
        sym=sym, sym_idx=sym_idx, q_irr_frac=q_irr_frac, kgrid=kgrid,
        n_q_parent=zshape[0])
    n_q_full = int(idx.shape[0])

    perm = np.asarray(sym_perm, dtype=np.int32)
    wraps = np.asarray(L_table, dtype=np.float64)
    if perm.shape != (S_all.shape[0], n_mu):
        raise ValueError(
            "unfold_isdf_one_leg: sym_perm must cover every augmented row "
            f"and zeta centroid, expected {(S_all.shape[0], n_mu)}, "
            f"got {perm.shape}.")
    if wraps.shape != (S_all.shape[0], n_mu, 3):
        raise ValueError(
            "unfold_isdf_one_leg: L_table must have shape "
            f"{(S_all.shape[0], n_mu, 3)}; got {wraps.shape}.")

    if np.any(np.sort(perm[rows], axis=1) != np.arange(n_mu)):
        raise ValueError("unfold_isdf_one_leg: selected centroid action is unavailable or not bijective")

    # Literal target G=0 may be a nonzero parent G.  Build that exact
    # relabel once on the host from the service-owned star rows, then make
    # the device operation a pair of gathers plus phases.
    if preselected:
        source_slot = np.zeros(n_q_full, dtype=np.int32)
        G_parent_rows = source_gvec[idx]
        if n_q_full > 0:
            used_rows, first_pos = np.unique(rows, return_index=True)
            used_rows = used_rows[np.argsort(first_pos)]
            S_used = S_all[used_rows]
            S_inv = np.rint(np.linalg.inv(S_used.astype(np.float64))).astype(np.int64)
            eye3 = np.eye(3, dtype=np.int64)
            ok_uni = np.all(
                np.einsum('sij,sjk->sik', S_used, S_inv) == eye3[None, :, :],
                axis=(1, 2),
            )
            if not np.all(ok_uni):
                bad_s = int(used_rows[int(np.argmin(ok_uni))])
                raise ValueError(
                    f"unfold_isdf_one_leg: symmetry row {bad_s} is not unimodular.")
            # A preselected carrier need not land at literal target G=0
            # (the tied Coulomb-head columns are an unordered invariant
            # set), but it must still land on an integer reciprocal label
            # at this target q.  Refuse a carrier/table mismatch rather than
            # silently attaching the transformed column to the wrong q row.
            G_target_f = (
                np.einsum('qij,qj->qi', S_all[rows], q_parent[idx] + G_parent_rows)
                - q_full
            )
            G_target = np.rint(G_target_f).astype(np.int32)
            bad_g = np.any(np.abs(G_target_f - G_target) > 1e-12, axis=1)
            if np.any(bad_g):
                iq = int(np.argmax(bad_g))
                raise ValueError(
                    "unfold_isdf_one_leg: preselected parent q+G does not "
                    f"map to an integer target G at full q {iq}: "
                    f"parent={int(idx[iq])}, sym={int(rows[iq])}, "
                    f"G_target={G_target_f[iq].tolist()}.")
    else:
        source_slot = isdf_one_leg_source_slots(
            gvec, sym=sym, sym_idx=rows, q_irr_frac=q_parent, kgrid=kgrid)
        G_parent_rows = gvec[idx, :, source_slot]

    # Spatial tau phase first; the device conjugates this together with
    # zeta and the L phase on antiunitary rows.  This is the same ordering
    # as unfold_psi and makes exp[-i(S Kp).tnp] -> its conjugate there.
    s_spatial = rows % n_spatial
    translations = np.asarray(sym.translations, dtype=np.float64)
    tau_rows = translations[s_spatial]
    has_tau = np.any(np.abs(tau_rows) > 1e-12, axis=1)
    tau_spatial = np.ones(n_q_full, dtype=np.complex128)
    if np.any(has_tau):
        K_parent = q_parent[idx[has_tau]] + G_parent_rows[has_tau]
        S_sub = np.asarray(S_all[s_spatial[has_tau]], dtype=np.int32)
        rotated = np.einsum('qij,qj->qi', S_sub, K_parent).astype(np.float64)
        tau_spatial[has_tau] = np.exp(
            -1j * np.einsum('qi,qi->q', rotated, tau_rows[has_tau]))

    trs = rows >= n_spatial
    R_column = None
    if action == "polar":
        if component_basis is _UNSET_BASIS:
            raise ValueError("unfold_isdf_one_leg: a polar leg must name its component_basis")
        R_column = current_component_action(sym, rows, component_basis)[:, :, source]

    perm_rows_arr = _compact_perm_array(perm[rows])
    wraps_compact = _compact_wrap_array(wraps)
    fn = _get_unfold_isdf_one_leg_jit(
        zeta_shape=zshape, idx=idx, rows=rows, perm=perm,
        trs=trs, preselected=preselected, action=action, mesh_xy=mesh_xy,
        perm_rows_dtype=perm_rows_arr.dtype.str,
        wraps_dtype=wraps_compact.dtype.str)
    slot_sh = NamedSharding(mesh_xy, P(None))
    tau_sh = NamedSharding(mesh_xy, P(None))
    q_parent_sh = NamedSharding(mesh_xy, P(None, None))
    wraps_sh = NamedSharding(mesh_xy, P(None, 'x', None))
    rep_sh = NamedSharding(mesh_xy, P())
    R_sh = NamedSharding(mesh_xy, P(None, None))
    # Promote geometry in the caller's trace, then pass it as nested-kernel
    # arguments. Never close an outer jit over a non-addressable global array,
    # or assemble traced per-device shards in Python. Eager calls stage host
    # NumPy tables directly through device_put_process_local_cached (no extra
    # single-device copy); traced calls promote via jnp.asarray + reshard.
    in_trace = isinstance(zeta_ibz, jax.core.Tracer)

    def _stage(arr, sh):
        if in_trace:
            return device_put_process_local(jnp.asarray(arr), sh)
        return device_put_process_local_cached(arr, sh)

    source_slot_dev = _stage(source_slot, slot_sh)
    tau_spatial_dev = _stage(tau_spatial, tau_sh)
    q_parent_dev = _stage(q_parent, q_parent_sh)
    wraps_dev = _stage(wraps_compact, wraps_sh)
    idx_dev = _stage(idx, rep_sh)
    rows_dev = _stage(rows, rep_sh)
    perm_rows_dev = _stage(perm_rows_arr, rep_sh)
    trs_dev = _stage(trs, rep_sh)
    if action == 'polar':
        R_dev = _stage(R_column, R_sh)
    if action == "scalar":
        return fn(
            zeta_ibz, source_slot_dev, tau_spatial_dev,
            q_parent_dev, wraps_dev,
            idx_dev, rows_dev, perm_rows_dev, trs_dev)
    return fn(
        zeta_ibz, source_slot_dev, tau_spatial_dev,
        q_parent_dev, wraps_dev,
        idx_dev, rows_dev, perm_rows_dev, trs_dev,
        R_dev)


_UNFOLD_ISDF_ONE_LEG_JIT_CACHE: dict = {}


def _get_unfold_isdf_one_leg_jit(
    *, zeta_shape, idx, rows, perm, trs, preselected, action, mesh_xy,
    perm_rows_dtype="int32", wraps_dtype="float64",
):
    """Shape/locality-keyed one-leg action shared by all streamed source legs; all tables are traced operands."""
    parts = int(mesh_xy.shape['x'])
    is_local = bool(certify_endpoint_locality(
        perm[rows], mesh=mesh_xy, mesh_axis='x')['is_local'])
    key = (
        tuple(zeta_shape), idx.shape, rows.shape, perm.shape, trs.shape,
        str(perm_rows_dtype), str(wraps_dtype), is_local,
        bool(preselected), str(action),
        tuple(mesh_xy.axis_names),
        tuple(int(d.id) for d in mesh_xy.devices.flat),
        tuple(int(s) for s in mesh_xy.devices.shape),
    )
    hit = _UNFOLD_ISDF_ONE_LEG_JIT_CACHE.get(key)
    if hit is not None:
        return hit

    in_sh = NamedSharding(
        mesh_xy,
        P(None, 'x') if preselected else P(None, ('x', 'y'), None))
    scalar_sh = NamedSharding(mesh_xy, P(None, 'x'))
    polar_sh = NamedSharding(mesh_xy, P(None, None, 'x'))
    slot_sh = NamedSharding(mesh_xy, P(None))
    tau_sh = NamedSharding(mesh_xy, P(None))
    q_parent_sh = NamedSharding(mesh_xy, P(None, None))
    wraps_sh = NamedSharding(mesh_xy, P(None, 'x', None))
    rep_sh = NamedSharding(mesh_xy, P())

    @partial(shard_map, mesh=mesh_xy, in_specs=(P(None, 'x'), P()),
             out_specs=P(None, 'x'), check_vma=False)
    def permute_rows(leg, source_map):
        return _permute_isdf_rows_local(leg, source_map.astype(jnp.int32),
                                        mesh_axis='x', parts=parts,
                                        is_local=is_local)

    def _spatial(
            zeta, source_slot_runtime, tau_runtime,
            q_parent_runtime, wraps_runtime,
            idx_runtime, rows_runtime, perm_rows_runtime):
        parent = zeta[idx_runtime]
        selected = (parent if preselected else jnp.take_along_axis(
            parent, source_slot_runtime[:, None, None], axis=2,
            mode='promise_in_bounds')[:, :, 0])
        gathered = permute_rows(selected, perm_rows_runtime)
        q_per_full = q_parent_runtime[idx_runtime]
        L_per_full = wraps_runtime[rows_runtime].astype(jnp.float64)
        qL = jnp.einsum('qi,qmi->qm', q_per_full, L_per_full)
        phase = tau_runtime[:, None] * jnp.exp(-2j * jnp.pi * qL)
        phase = jax.lax.with_sharding_constraint(phase, scalar_sh)
        return phase * gathered

    if action == "scalar":
        @partial(
            jax.jit,
            in_shardings=(
                in_sh, slot_sh, tau_sh, q_parent_sh, wraps_sh,
                rep_sh, rep_sh, rep_sh, rep_sh),
            out_shardings=scalar_sh)
        def _do_unfold(
                zeta, source_slot_runtime, tau_runtime,
                q_parent_runtime, wraps_runtime,
                idx_runtime, rows_runtime, perm_rows_runtime, trs_runtime):
            spatial = _spatial(
                zeta, source_slot_runtime, tau_runtime,
                q_parent_runtime, wraps_runtime,
                idx_runtime, rows_runtime, perm_rows_runtime)
            return jnp.where(trs_runtime[:, None], jnp.conj(spatial), spatial)
    else:
        R_sh = NamedSharding(mesh_xy, P(None, None))

        @partial(jax.jit,
                 in_shardings=(
                     in_sh, slot_sh, tau_sh, q_parent_sh, wraps_sh,
                     rep_sh, rep_sh, rep_sh, rep_sh, R_sh),
                 out_shardings=polar_sh)
        def _do_unfold(
                zeta, source_slot_runtime, tau_runtime,
                q_parent_runtime, wraps_runtime,
                idx_runtime, rows_runtime, perm_rows_runtime, trs_runtime,
                R_column_runtime):
            spatial = _spatial(
                zeta, source_slot_runtime, tau_runtime,
                q_parent_runtime, wraps_runtime,
                idx_runtime, rows_runtime, perm_rows_runtime)
            scalar = jnp.where(
                trs_runtime[:, None], jnp.conj(spatial), spatial)
            return jnp.einsum('qi,qm->iqm', R_column_runtime, scalar)

    _UNFOLD_ISDF_ONE_LEG_JIT_CACHE[key] = _do_unfold
    return _do_unfold


@lru_cache(maxsize=8)
def _mix_lorentz_sector_fn(mesh_xy):
    spec = NamedSharding(mesh_xy, P(None, None, None, 'x', 'y'))

    def _mix(l, r, v):
        return jnp.einsum('qia,qjb,abqmn->ijqmn', l, r, v)

    return jax.jit(_mix, out_shardings=spec)


def mix_lorentz_blocks(blocks, *, sym, sym_idx, mesh_xy, keys=None):
    """Mix each rectangular charge/current sector by Λ⊗Λ, with absent source blocks zero."""
    if isinstance(sym_idx, (jax.Array, jax.core.Tracer)):
        raise TypeError("mix_lorentz_blocks: sym_idx is host metadata.")
    rows = np.asarray(sym_idx)
    if rows.ndim != 1:
        raise ValueError("mix_lorentz_blocks: sym_idx must be rank one.")
    action = np.asarray(sym.lorentz_action(rows), dtype=np.float64)
    if action.shape != (rows.size, 4, 4):
        raise ValueError("mix_lorentz_blocks: typed Lorentz actions must have shape (n_q,4,4).")
    keys_list = None if keys is None else list(keys)
    mix_fn = _mix_lorentz_sector_fn(mesh_xy)
    out = {}
    for left in ((0,), (1, 2, 3)):
        for right in ((0,), (1, 2, 3)):
            if keys_list is not None:
                sector_keys = [(a, b) for a, b in keys_list
                               if a in left and b in right]
                if not sector_keys:
                    continue
                dst_left = tuple(a for a in left
                                 if any(ka == a for ka, _ in sector_keys))
                dst_right = tuple(b for b in right
                                  if any(kb == b for _, kb in sector_keys))
            else:
                dst_left, dst_right = left, right
            present = [blocks[a, b] for a in left for b in right if (a, b) in blocks]
            if not present:
                continue
            sample = present[0]
            if any(v.shape != sample.shape for v in present):
                raise ValueError("mix_lorentz_blocks: inconsistent extents within a centroid family.")
            src_left = tuple(c for c in left
                             if any((c, d) in blocks for d in right))
            src_right = tuple(d for d in right
                              if any((c, d) in blocks for c in left))
            zero = (jnp.zeros_like(sample)
                    if len(src_left) * len(src_right) > len(present)
                    else None)
            values = jnp.stack([jnp.stack([blocks.get((c, d), zero)
                                for d in src_right]) for c in src_left])
            L = jnp.asarray(action[:, dst_left, :][:, :, src_left])
            R = jnp.asarray(action[:, dst_right, :][:, :, src_right])
            mixed = mix_fn(L, R, values)
            out.update({(a, b): mixed[i, j] for i, a in enumerate(dst_left)
                        for j, b in enumerate(dst_right)})
    if keys_list is not None:
        return {k: out[k] for k in keys_list if k in out}
    return out



# i·σ_y (time-reversal spinor factor in the SOC convention T = iσ_y K).
_I_SIGMA_Y = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.complex128)


def spinor_rotation_for_sym_row(U_spinor_spatial, sym_idx, n_sym_spatial, *,
                                nspinor=2, R_cart=None):
    """Return the scalar, Pauli or parity-graded Dirac action, with iσy K on TR rows.

    ``U_spinor_spatial`` is ``(n_sym_spatial, 2, 2)`` SU(2) (``SymMaps.U_spinor``);
    ``sym_idx`` is a scalar or ``(n,)`` row index into the TRS-augmented table
    (rows ``>= n_sym_spatial`` are antiunitary and return ``iσ_y·conj(U)``).
    Returns ``(nspinor, nspinor)`` complex128 for a scalar row, else
    ``(n, nspinor, nspinor)``: the 1×1 identity for ``nspinor = 1``, ``U`` for
    2, and ``diag(U, det(R)·U)`` for 4, which needs ``R_cart``.
    """
    nspinor = int(nspinor)
    if nspinor not in (1, 2, 4):
        raise ValueError(
            f"spinor_rotation_for_sym_row: nspinor must be 1, 2 or 4; got {nspinor}.")
    idx = np.asarray(sym_idx)
    scalar = idx.ndim == 0
    idx1 = np.atleast_1d(idx)
    if nspinor == 1:
        out = np.ones((idx1.size, 1, 1), dtype=np.complex128)
        return out[0] if scalar else out
    spatial = idx1 % (n_sym_spatial if n_sym_spatial else 1)
    U_sp = np.asarray(U_spinor_spatial)[spatial]
    U_trs = np.einsum('ij,kjl->kil', _I_SIGMA_Y, np.conj(U_sp))
    out = np.where((idx1 >= n_sym_spatial)[:, None, None], U_trs, U_sp)
    if nspinor == 4:
        if R_cart is None:
            raise ValueError("spinor_rotation_for_sym_row: nspinor=4 requires R_cart for spatial parity.")
        parity = np.linalg.det(np.asarray(R_cart)[spatial])
        four = np.zeros((idx1.size, 4, 4), dtype=out.dtype)
        four[:, :2, :2] = out
        four[:, 2:, 2:] = parity[:, None, None] * out
        out = four
    return out[0] if scalar else out


def apply_spinor_rotation(U, coeff_last):
    """Apply a scalar, Pauli (2c), or block-diagonal Dirac bispinor (4c) rotation without a general GEMM; see docs/architecture/symmetry_register.md."""
    u_shape = np.shape(U)
    coeff_shape = np.shape(coeff_last)
    if len(u_shape) < 2 or len(coeff_shape) < 1:
        raise ValueError(
            "apply_spinor_rotation: expected U(...,a,c) and "
            f"coeff_last(...,c); got shapes {u_shape} and {coeff_shape}")
    ns = int(coeff_shape[-1])
    if ns not in (1, 2, 4):
        raise ValueError(
            "apply_spinor_rotation: spinor extent must be 1 (scalar/non-SOC), "
            f"2 (SOC/Pauli), or 4 (Dirac bispinor); got {ns}")
    if tuple(int(x) for x in u_shape[-2:]) != (ns, ns):
        raise ValueError(
            "apply_spinor_rotation: U's final axes must match the "
            f"coefficient spinor extent; got U{u_shape[-2:]} vs ns={ns}")

    is_jax = isinstance(U, (jax.Array, jax.core.Tracer)) or isinstance(
        coeff_last, (jax.Array, jax.core.Tracer))
    xp = jnp if is_jax else np
    U_x = xp.asarray(U)
    coeff_x = xp.asarray(coeff_last)
    if ns == 1:
        return xp.expand_dims(U_x[..., 0, 0] * coeff_x[..., 0], axis=-1)
    if ns == 2:
        out0 = (U_x[..., 0, 0] * coeff_x[..., 0]
                + U_x[..., 0, 1] * coeff_x[..., 1])
        out1 = (U_x[..., 1, 0] * coeff_x[..., 0]
                + U_x[..., 1, 1] * coeff_x[..., 1])
        return xp.stack((out0, out1), axis=-1)
    # ns == 4: parity-graded Dirac bispinor block-diagonal 2x2 (+) 2x2 action
    # diag(D_spin(s), det(R_cart(s_bar)) * D_spin(s)) — two 2-component FMA blocks, zero GEMM.
    out0 = (U_x[..., 0, 0] * coeff_x[..., 0]
            + U_x[..., 0, 1] * coeff_x[..., 1])
    out1 = (U_x[..., 1, 0] * coeff_x[..., 0]
            + U_x[..., 1, 1] * coeff_x[..., 1])
    out2 = (U_x[..., 2, 2] * coeff_x[..., 2]
            + U_x[..., 2, 3] * coeff_x[..., 3])
    out3 = (U_x[..., 3, 2] * coeff_x[..., 2]
            + U_x[..., 3, 3] * coeff_x[..., 3])
    return xp.stack((out0, out1, out2, out3), axis=-1)


def tau_phase_row(sym_mat_k, tau, g_kbar):
    """τ-phase ``exp(-i (S·K_parent)·τ)`` for reciprocal carriers; see docs/architecture/symmetry_register.md."""
    tau = np.asarray(tau, dtype=np.float64)
    if not np.any(np.abs(tau) > 1e-12):
        return None
    S = np.asarray(sym_mat_k, dtype=np.int32)
    rotated = (S @ np.asarray(g_kbar).T).T.astype(np.float64)      # (ngk, 3)
    return np.exp(-1j * (rotated @ tau))                          # (ngk,)


def tau_phase_row_jax(sym_mat_k, tau, g_kbar):
    """Device form of :func:`tau_phase_row`, including the identity case; see docs/architecture/symmetry_register.md."""
    S = jnp.asarray(sym_mat_k, dtype=jnp.int32)
    tau_j = jnp.asarray(tau, dtype=jnp.float64)
    g = jnp.asarray(g_kbar)
    # Contract the three-vector first.  Forming ``S @ g.T`` explicitly
    # would create an avoidable ``(ngk, 3)`` temporary exactly where the
    # streamed loader must remain usable for very large G spheres.
    rotated_tau = jnp.einsum('ij,i->j', S, tau_j, optimize=True)
    return jnp.exp(-1j * jnp.einsum(
        'gj,j->g', g, rotated_tau, optimize=True))


def unfold_reciprocal_carriers(sym_mat_k, g_parent, umklapp):
    """Map parent reciprocal carriers to one full-zone child; see docs/architecture/symmetry_register.md."""
    is_jax = any(isinstance(value, (jax.Array, jax.core.Tracer)) for value in (
        sym_mat_k, g_parent, umklapp))
    xp = jnp if is_jax else np
    S = xp.asarray(sym_mat_k)
    g = xp.asarray(g_parent)
    shift = xp.asarray(umklapp)
    return xp.einsum('ij,gj->gi', S, g, optimize=True) - shift[None, :]


def unfold_psi(
    cnk_kbar,
    *,
    sym_idx,
    g_kbar,
    sym_mats_k,
    translations,
    U_spinor_spatial,
    R_cart=None,
):
    """ψ at one full-BZ k from ψ at its IBZ representative ``kbar``; see docs/architecture/symmetry_register.md."""
    sym_idx = int(sym_idx)
    # ``sym_mats_k`` always has length ``2 · n_sym_spatial`` — the spatial
    # half is followed by the TRS-augmented rows (-S).
    if int(np.shape(sym_mats_k)[0]) != 2 * int(np.shape(U_spinor_spatial)[0]):
        raise ValueError(
            "unfold_psi: sym_mats_k must be TRS-augmented to length "
            f"2*n_sym_spatial; got len(sym_mats_k)="
            f"{int(np.shape(sym_mats_k)[0])} vs len(U_spinor_spatial)="
            f"{int(np.shape(U_spinor_spatial)[0])}.  A non-augmented table "
            "silently reclassifies the identity row as time reversal "
            "(returns iσ_y·conj(ψ) on an un-negated G-list).")
    n_sym_spatial = int(sym_mats_k.shape[0]) // 2
    is_trs = sym_idx >= n_sym_spatial
    s_spatial = sym_idx - n_sym_spatial if is_trs else sym_idx

    S_full = np.asarray(sym_mats_k[sym_idx], dtype=np.int32)
    cnk = np.asarray(cnk_kbar)
    g_bar = np.asarray(g_kbar)

    # τ-phase: single-sourced in ``tau_phase_row``. ``S_full`` already has
    # the ±S sign baked in for TRS rows, so the same formula yields
    # ``conj(spatial-phase)`` there. Returns ``None`` when τ ≈ 0.
    phase = tau_phase_row(S_full, translations[s_spatial], g_bar)

    if is_trs:
        # TRS rule: ψ_full = iσ_y · conj(U_s · ψ_kbar · phase_spatial)
        #         = (iσ_y · conj(U_s)) · conj(ψ_kbar) · conj(phase_spatial)
        # ``phase`` is computed via sym_mats_k[TRS row]=-S so it equals
        # conj(phase_spatial) already. Apply conj on cnk first, THEN phase
        # (else the conj would re-invert the phase sign).
        cnk = np.conj(cnk)
        if phase is not None:
            cnk = cnk * phase[None, None, :]
    else:
        if phase is not None:
            cnk = cnk * phase[None, None, :]
    # Spinor rotation with the TRS augmentation single-sourced.  ``ns`` is
    # READ OFF THE DATA rather than taken from a parameter: it is the axis
    # the static service application below contracts, so the array itself is
    # the only source that cannot disagree with what is about to be applied.
    ns = int(np.shape(cnk)[1])
    # For ns=4 bispinors, det(R_cart[s_spatial]) == det(sym_mats_k[s_spatial]) by
    # similarity invariance of the determinant; use caller-supplied R_cart when given.
    R_for_parity = (R_cart if R_cart is not None
                    else (np.asarray(sym_mats_k[:n_sym_spatial], dtype=np.float64)
                          if ns == 4 else None))
    U_eff = spinor_rotation_for_sym_row(
        U_spinor_spatial, sym_idx, n_sym_spatial, nspinor=ns,
        R_cart=R_for_parity)

    # Spinor rotation.  For ns=1 (non-SOC) ``U_eff`` genuinely IS the 1x1
    # identity — the helper is told ``ns`` and returns it — so this
    # application is a true no-op and callers still need no special case.
    # Before
    # 2026-08-09 that sentence stood here and was FALSE: the helper
    # returned the 2x2 unconditionally, numpy broadcast the size-1 spinor
    # axis instead of raising, and a scalar WFN came back (nb, 2, ngk).
    #
    # The guard is the anti-regression, not decoration: the former einsum
    # silently broadcast this mismatch and only surfaced downstream as a
    # slab-write ValueError with no mention of spinors, which is exactly how
    # the original defect presented.
    if int(np.shape(U_eff)[-1]) != ns:
        raise ValueError(
            f"unfold_psi: spinor factor is {np.shape(U_eff)[-1]}x"
            f"{np.shape(U_eff)[-1]} but psi has ns={ns} spinor components. "
            f"einsum would BROADCAST the size-1 axis rather than raise, "
            f"returning sum_k U[j,k]*psi[n,0,l] on an ns-wrong output "
            f"shape.  See spinor_rotation_for_sym_row's nspinor argument.")
    cnk = np.moveaxis(
        apply_spinor_rotation(U_eff, np.moveaxis(cnk, 1, -1)), -1, 1)
    return cnk


def _integer_grid_lookup(coords, grid):
    """Complete Cartesian integer grid in an arbitrary scientific row order."""
    grid = np.asarray(grid, dtype=np.int64)
    coords = np.asarray(coords, dtype=np.int32)
    if (grid.shape != (3,) or np.any(grid <= 0)
            or coords.shape != (int(np.prod(grid)), 3)
            or int(np.prod(grid)) > np.iinfo(np.int32).max
            or np.any(coords < 0) or np.any(coords >= grid)):
        return None
    flat = (coords[:, 0].astype(np.int64) * grid[1] + coords[:, 1]) * grid[2] + coords[:, 2]
    if np.unique(flat).size != coords.shape[0]:
        return None
    lookup = np.empty(coords.shape[0], dtype=np.int32)
    lookup[flat] = np.arange(coords.shape[0], dtype=np.int32)
    return lookup


def _integer_kminusq_index_map(coords, qcoords, grid, lookup):
    """The identity-grid modular lookup, without an Nk×Nq×3 carrier."""
    grid = np.asarray(grid, dtype=np.int32)
    coords, qcoords = np.asarray(coords, np.int32), np.asarray(qcoords, np.int32)
    indices = (coords[:, None, 0] - qcoords[None, :, 0]) % grid[0]
    for axis in (1, 2):
        indices *= grid[axis]
        indices += (coords[:, None, axis] - qcoords[None, :, axis]) % grid[axis]
    return lookup[indices]


def _uniform_kminusq_index_map(full, qarr):
    """Exact-key uniform-grid arm; noisy/irregular coordinates keep the old route.

    A shifted k grid is allowed, but q must lie on the unshifted difference
    grid for k−q to remain on that k grid. Reconstruction is checked at the
    existing decimal-key precision, so this arm never widens acceptance.
    """
    if not np.all(np.isfinite(full)) or not np.all(np.isfinite(qarr)):
        return None
    scale = np.int64(100_000_000)
    def keys(points):
        return np.mod(np.rint(np.mod(points, 1.0) * scale).astype(np.int64), scale)
    full_keys = keys(full)
    axes = [np.unique(full_keys[:, i]) for i in range(3)]
    grid = np.array([len(a) for a in axes], dtype=np.int64)
    if int(np.prod(grid)) != len(full) or np.any(grid == 0):
        return None
    wrapped = np.mod(full, 1.0)
    offset = np.array([wrapped[np.argmin(full_keys[:, i]), i] for i in range(3)])
    coords = np.mod(np.rint((np.mod(full, 1.0) - offset) * grid).astype(np.int32), grid)
    if not np.array_equal(keys(offset + coords / grid), full_keys):
        return None
    lookup = _integer_grid_lookup(coords, grid)
    if lookup is None:
        return None
    qcoords = np.mod(np.rint(np.mod(qarr, 1.0) * grid).astype(np.int32), grid)
    if not np.array_equal(keys(qcoords / grid), keys(qarr)):
        return None
    return _integer_kminusq_index_map(coords, qcoords, grid, lookup)


def _unwrapped_grid_q_tables(coords, grid, *, include_ids=True):
    """Native lexicographic q labels without sorting the Nk² pair triples."""
    coords = np.asarray(coords, dtype=np.int32)
    grid = np.asarray(grid, dtype=np.int32)
    if _integer_grid_lookup(coords, grid) is None:
        pairs = coords[:, None, :] - coords[None, :, :]
        if not include_ids:
            return np.unique(pairs.reshape(-1, 3), axis=0), None
        vectors, inverse = np.unique(pairs.reshape(-1, 3), axis=0, return_inverse=True)
        return vectors, inverse.reshape(len(coords), len(coords)).astype(np.int32)
    extent = 2 * grid - 1
    if int(np.prod(extent.astype(np.int64))) > np.iinfo(np.int32).max:
        raise ValueError('unwrapped q-grid label exceeds the int32 carrier')
    vectors = np.indices(tuple(extent), dtype=np.int32).reshape(3, -1).T - (grid - 1)
    if not include_ids:
        return vectors, None
    labels = coords[:, None, 0] - coords[None, :, 0] + grid[0] - 1
    for axis in (1, 2):
        labels *= extent[axis]
        labels += coords[:, None, axis] - coords[None, :, axis] + grid[axis] - 1
    return vectors, labels


class SymMaps:
    """IBZ ⇄ full-BZ tables and typed symmetry operations of one WFN.

    ``SymMaps(wfn)`` takes a ``WfnLoader`` (or any object with the same
    ``mf_header`` attributes and an explicit boolean ``trs_holds``; a missing
    verdict raises ``GATE SymMaps_needs_measured_trs``).  ``wfn.symmetry()``
    returns the loader's cached instance.  All tables are host numpy.

    Operation rows.  Rows ``0 … n_t − 1`` are the WFN's spatial operations
    (``n_t = len(sym_matrices)``); rows ``n_t … 2n_t − 1`` are the same
    operations composed with time reversal.  ``n_sym_spatial = n_t`` in the
    free functions of this package.

    Attributes
    ----------
    trs_allowed : bool
        The measured time-reversal verdict (``wfn.trs_holds``).
    sym_matrices : (n_t, 3, 3) int
        BGW ``mtrx``, crystal coordinates, acting on real-space fractions.
    translations : (n_t, 3) float
        BGW ``tnp`` = 2π·τ (τ in lattice fractions).
    sym_mats_k : (2 n_t, 3, 3) int
        Reciprocal action ``mtrx.T`` followed by ``-mtrx.T`` (TR rows).
    R_cart : (2 n_t, 3, 3) float
        Cartesian rotations, same row convention.
    U_spinor : (n_t, 2, 2) complex
        SU(2) images of the proper rotations.
    unfolded_kpts : (nk_tot, 3) float
        Full-grid k in crystal coordinates.
    irr_idx_k, sym_idx_k : (nk_tot,) int
        Parent WFN row and operation row of every full-grid k.
    kirr_fullids : (nk_red,) int
        Full-grid row of every WFN row.
    nk_tot, nk_red : int
        Full-grid and WFN k counts.
    kvecs_asints : (nk_tot, 3) int
        Full-grid k as integers on ``kgrid``.
    irr_idx_q, sym_idx_q : (nq,) int
        Irreducible-q parent and operation row of every full-grid q.
    q_irr_full_idx : (nq_irr,) int
        Full-grid row of every irreducible q.
    q_irr_kgrid_int : (nq_irr, 3) int
        Irreducible q on ``kgrid`` (``bgw_integer_q_to_fractional`` gives
        the fractional form ``unfold_isdf_operator`` takes).
    active_symmetry_rows : (n,) int
        Rows this instance may select (antiunitary rows only when allowed).

    Methods ``operation_rows``, ``cartesian_action``, ``lorentz_action``,
    ``spinor_action``, ``reciprocal_phase``, ``fft_grid_pullback`` and
    ``unfold_wavefunction`` apply one or more rows through this table.
    """

    @cached_property
    def kq_map(self):
        """Full-k by reduced-q lookup, constructed at its first consumer.

        The cached public ndarray remains writable and assignable, as before.
        WFN unfolding and centroid placement do not need this quadratic table.
        """
        return self._build_kq_map(reduced=True)

    @cached_property
    def kqfull_map(self):
        """Full-k by full-q lookup, independent of the reduced-q cache."""
        return self._build_kq_map(reduced=False)

    @cached_property
    def all_unfolded_qpt_ids(self):
        """Unwrapped pair labels, constructed only when a consumer needs them."""
        return _unwrapped_grid_q_tables(self._q_map_integer_coords, self._q_map_grid)[1]

    def _build_kq_map(self, *, reduced):
        if self._q_map_identity:
            # Preserve the identity branch's integer-difference convention,
            # including shifted grids and arbitrary stored full-row order.
            lookup = _integer_grid_lookup(self._q_map_integer_coords, self._q_map_grid)
            return _integer_kminusq_index_map(
                self._q_map_integer_coords, self._q_map_integer_coords, self._q_map_grid, lookup)
        qpts = self._q_map_reduced_points if reduced else self._q_map_full_points
        return self._get_kminusq_index_map(
            self._q_map_full_points, qpts,
            name="reduced q grid" if reduced else "full q grid")

    def trivial_view(self):
        """Restrict the computational group to identity over loader-unfolded full-k parents."""
        from copy import copy
        identity = np.flatnonzero(
            np.all(self.sym_matrices == np.eye(3, dtype=int), axis=(1, 2))
            & np.all(np.isclose(self.translations, 0, atol=1e-12), axis=1))
        if identity.size != 1:
            raise ValueError("SymMaps trivial view requires one authenticated identity row")
        row = int(identity[0])
        spatial = len(self.sym_matrices)
        # A trivial view historically shallow-shares full-q/pair-label
        # arrays and deep-copies its reduced-q map. Materialize before the
        # shallow copy to preserve those writable-array semantics exactly.
        # WFN-only and centroid consumers never request this GW view.
        _ = self.kq_map, self.kqfull_map, self.all_unfolded_qpt_ids
        view = copy(self)
        for name in ("sym_matrices", "translations", "R_grid", "Rinv_grid", "U_spinor"):
            setattr(view, name, np.asarray(getattr(self, name))[[row]].copy())
        for name in ("sym_mats_k", "R_cart"):
            setattr(view, name, np.asarray(getattr(self, name))[[row, row + spatial]].copy())
        view.active_symmetry_rows = np.array([0], dtype=np.int32)
        view._sym_row_ids_search = view.active_symmetry_rows.copy()
        view._sym_mats_k_search = view.sym_mats_k[:1].copy()
        # The view selects no antiunitary action (below), but time reversal is a
        # property of the Hamiltonian, not of the computational group: the
        # measured verdict carries over, so TR consumers (unordered response
        # stores, the tangential head, W Hermiticity) keep their TR form.
        view.trs_allowed = self.trs_allowed
        view.qe_operation_antiunitary = np.array([False])
        view.qe_antiunitary_rows = np.empty(0, dtype=np.int32)
        rows = np.arange(self.nk_tot, dtype=np.int32)
        view.irr_idx_k = rows.copy()
        view.kirr_fullids = rows.copy()
        view.sym_idx_k = np.zeros_like(rows)
        view.nk_red = self.nk_tot
        view.irr_idx_q = rows.copy()
        view.q_irr_full_idx = rows.copy()
        view.sym_idx_q = np.zeros_like(rows)
        view.q_irr_kgrid_int = self.kvecs_asints.copy()
        view.kq_map = self.kqfull_map.copy()
        view.parent_k_domain = "full_bz"
        return view

    def __init__(self, wfn, *, allow_trs=None):
        """Initialize symmetry mappings for a given WFN file; see docs/architecture/symmetry_register.md."""
        self._initialize_symmetry_provenance(wfn, allow_trs)
        ntran = self._initialize_active_operations(wfn)
        if self._validate_identity_grid(wfn, ntran):
            self._initialize_identity_maps(wfn)
            return
        operator_tables = self._initialize_spatial_operators(wfn)
        self._initialize_k_maps(wfn, operator_tables)
        self._initialize_q_maps(wfn)

    def _initialize_symmetry_provenance(self, wfn, allow_trs):
        """Initialize the authenticated time-reversal policy and its provenance."""
        # Measured-TRS gate.  The old allow_trs override and the missing-field
        # permissive default could both assert a symmetry the DFT state had
        # not established.  Refuse those paths by name; every executable
        # consumer downstream reads this one boolean.
        if allow_trs is not None:
            raise ValueError(
                "GATE retired_SymMaps_allow_trs: allow_trs="
                f"{allow_trs!r} is retired because it overrides the DFT "
                "reference verdict. Construct SymMaps(WfnLoader(...)); "
                "SymMaps.trs_allowed now comes only from "
                "WfnLoader.trs_holds.")
        verdict = getattr(wfn, 'trs_holds', None)
        if not isinstance(verdict, (bool, np.bool_)):
            raise ValueError(
                "GATE SymMaps_needs_measured_trs: wfn.trs_holds must be an "
                "explicit boolean from WfnLoader; got "
                f"{verdict!r}. Missing verdicts no longer default to True.")
        self.trs_allowed = bool(verdict)
        self.parent_k_domain = "ibz"

        # WFN.h5 omits QE's per-operation antiunitary bit.  WfnLoader
        # attaches a receipt only after a nearby QE schema has matched the
        # WFN's active Seitz rows and stored k coordinates.  The legacy
        # fallback remains available, but its epistemic limit is announced
        # at the exact seam where symmetry becomes executable.
        self.qe_symmetry_binding = getattr(wfn, "qe_symmetry_binding", None)
        self.qe_symmetry_diagnostic = str(getattr(
            wfn, "qe_symmetry_diagnostic",
            "the WFN-shaped input carries no QE schema receipt"))
        self.operation_typing_source = (
            "qe-schema" if self.qe_symmetry_binding is not None
            else "wfn-fallback")
        if self.qe_symmetry_binding is None:
            import warnings as _warnings
            _warnings.warn(
                "SYMMETRY PROVENANCE WARNING: no authenticated QE "
                "data-file-schema.xml is available at SymMaps "
                f"initialization ({self.qe_symmetry_diagnostic}). WFN.h5 "
                "does not record which operations are composed with time "
                "reversal. LORRAX is using the legacy all-spatial header "
                "interpretation plus the global DFT-reference TRS verdict. "
                "RESULTS WILL BE WRONG if time reversal is broken and QE "
                "used an antiunitary magnetic-space-group operation. "
                "Co-stage the WFN-generating QE *.save directory beside "
                "WFN.h5.",
                RuntimeWarning)

    def _initialize_active_operations(self, wfn):
        """Produce the authorized operation rows and their spatial extent."""
        # get symmetry matrices from wfn file
        try:
            ntran = int(getattr(wfn, 'ntran', 1))
        except Exception:
            ntran = 1
        if ntran < 1:
            raise ValueError(
                f"SymMaps: WFN ntran must be positive, got {ntran}.")
        if self.qe_symmetry_binding is None:
            _qe_antiunitary = np.zeros(ntran, dtype=bool)
            _qe_base_rows = np.arange(ntran, dtype=np.int32)
            self.qe_permitted_pure_time_reversal = None
            self.qe_schema_path = None
            self.qe_schema_sha256 = None
        else:
            _qe_antiunitary = np.asarray(
                self.qe_symmetry_binding.antiunitary, dtype=bool)
            if _qe_antiunitary.shape != (ntran,):
                raise ValueError(
                    "SymMaps: authenticated QE operation typing has shape "
                    f"{_qe_antiunitary.shape}, expected ({ntran},).")
            _qe_base_rows = (
                np.arange(ntran, dtype=np.int32)
                + _qe_antiunitary.astype(np.int32) * ntran)
            self.qe_permitted_pure_time_reversal = bool(
                self.qe_symmetry_binding.qe_permitted_pure_time_reversal)
            self.qe_schema_path = str(self.qe_symmetry_binding.schema_path)
            self.qe_schema_sha256 = str(
                self.qe_symmetry_binding.schema_sha256)
        self.qe_operation_antiunitary = _qe_antiunitary.copy()
        self.qe_antiunitary_rows = _qe_base_rows[_qe_antiunitary].copy()
        # Candidate row layout remains [S, -S] everywhere.  This array is
        # the one authority for which candidates are physically permitted.
        self.active_symmetry_rows = (
            np.arange(2 * ntran, dtype=np.int32)
            if self.trs_allowed else _qe_base_rows.copy())
        return ntran

    def _validate_identity_grid(self, wfn, ntran):
        """Produce the identity-grid verdict after validating stored k coordinates."""
        _kgrid = np.asarray(wfn.kgrid, dtype=np.int64)
        if _kgrid.shape != (3,) or np.any(_kgrid <= 0):
            raise ValueError(
                "SymMaps: WFN kgrid must contain three positive extents; "
                f"got {_kgrid.tolist()}.")
        _nfull_declared = int(np.prod(_kgrid, dtype=np.int64))
        _nk_stored = int(getattr(wfn, "nkpts", len(wfn.kpoints)))
        if _nk_stored > _nfull_declared:
            raise ValueError(
                f"SymMaps: WFN stores {_nk_stored} k-points but its kgrid "
                f"declares only {_nfull_declared} full-BZ rows.")

        # ``ntran=1`` says only that identity is the sole stored Seitz
        # operation.  It does not say the file stores the full BZ: a
        # nonmagnetic WFN may
        # still contain a TR-reduced half mesh which needs the synthesized
        # ``-I`` row below.  Keep the fast identity path only when every
        # declared grid point is genuinely present and the active row is I.
        _identity_full_grid = (ntran == 1 and
                               _nk_stored == _nfull_declared)
        if _identity_full_grid:
            _stored_op = np.asarray(wfn.sym_matrices[0], dtype=np.int64)
            if not np.array_equal(_stored_op, np.eye(3, dtype=np.int64)):
                raise ValueError(
                    "SymMaps: a full-grid ntran=1 WFN must store identity as "
                    f"its active symmetry row; got {_stored_op.tolist()}.")
            _declared_grid = self._generate_uniform_full_kpoints(wfn)
            _, _, _full_present = map_full_kpoints_to_irreducible(
                wfn.kpoints, np.eye(3, dtype=np.int64)[None, :, :],
                _declared_grid)
            if not np.all(_full_present):
                _bad = np.where(~_full_present)[0]
                raise ValueError(
                    f"SymMaps: ntran=1 WFN has nrk=product(kgrid)="
                    f"{_nfull_declared}, but its stored k coordinates do not "
                    f"cover the declared uniform mesh; {_bad.size} rows are "
                    f"missing, first {_declared_grid[_bad[0]].tolist()}.")
        return _identity_full_grid

    def _initialize_identity_maps(self, wfn):
        """Initialize reciprocal, spinor and q maps for a full identity grid."""
        # Trivial identity-only symmetry path
        self.sym_matrices = np.eye(3, dtype=np.int32)[None, :, :]
        # ``sym_mats_k`` MUST be TRS-augmented to length ``2·ntran``
        # exactly like the general branch below: every consumer
        # (``unfold_psi``/``spinor_rotation_for_sym_row`` derive
        # ``n_sym_spatial = len(sym_mats_k)//2``, ``zeta_loader``'s q-IBZ
        # TR mapping, ``compute_vcoul``'s q lookup) assumes the spatial
        # half is followed by the ``-S`` time-reversal half.  Leaving it at
        # length 1 made ``n_sym_spatial = 1//2 = 0``, so ``unfold_psi``
        # classified the *identity* row (sym_idx=0) as a TRS row and
        # returned ``iσ_y·conj(ψ)`` on an un-negated G-list — i.e. it
        # silently replaced ψ(r) by ψ*(−r) for EVERY k of any
        # symmetry-free (``nosym``) WFN.  Norms, ⟨ψ_m|ψ_n⟩, T and
        # (because ρ is inverted too) V_H all survive that, so it only
        # shows up in the position-dependent ionic terms: V_NL
        # collapses and V_loc shifts by O(100 eV).  See scorecard §Q.
        _sym_mats_k = self.sym_matrices.transpose(0, 2, 1).copy()
        self.sym_mats_k = np.concatenate(
            [_sym_mats_k, -_sym_mats_k], axis=0)
        # Rows this instance is ALLOWED to select (see ``trs_allowed``).
        # In this branch ``sym_idx_k`` is identically zero anyway, so
        # the restriction is documentation of intent; it is still set
        # so every code path can read one attribute.
        self._sym_row_ids_search = self.active_symmetry_rows.copy()
        self._sym_mats_k_search = self.sym_mats_k[
            self._sym_row_ids_search]
        self.translations = np.zeros((1, 3), dtype=np.float64)

        # In no-symmetry case, unfolded grid equals irreducible grid
        self.unfolded_kpts = np.asarray(wfn.kpoints, dtype=float)

        # Maps: each full k maps to itself; only identity symmetry
        self.irr_idx_k = np.arange(self.unfolded_kpts.shape[0], dtype=np.int32)
        self.sym_idx_k = np.zeros(self.unfolded_kpts.shape[0], dtype=np.int32)

        self.nk_tot = int(self.unfolded_kpts.shape[0])
        self.nk_red = int(getattr(wfn, 'nkpts', self.nk_tot))

        # kirr_fullids: identity mapping
        self.kirr_fullids = np.arange(self.nk_red, dtype=np.int32)

        # Rotation matrices and spinor (identity)
        self.R_grid = np.eye(3, dtype=np.int32)[None, :, :]
        self.Rinv_grid = self.R_grid.copy()
        # Keep the same augmented-row invariant as ``sym_mats_k``:
        # the TRS row is the negative Cartesian row.  The old one-row
        # special case made ``cartesian_action(sym_idx, ...)`` fail on
        # an identity-only WFN if a measured policy selected its TRS
        # partner, despite the reciprocal table correctly having two
        # rows.
        _R_identity = self.R_grid.astype(float)
        self.R_cart = np.concatenate(
            [_R_identity, -_R_identity], axis=0)
        self.U_spinor = np.eye(2, dtype=complex)[None, :, :]
        # Build direct integer-grid lookup for the identity/no-symmetry case.
        kgrid = np.asarray(wfn.kgrid, dtype=np.int32)
        shift = np.asarray(getattr(wfn, "shift", (0.0, 0.0, 0.0)), dtype=np.float64)
        shift_frac = shift / kgrid.astype(np.float64)
        kpts_wrapped = np.mod(self.unfolded_kpts - shift_frac[None, :], 1.0)
        self.kvecs_asints = np.mod(
            np.rint(kpts_wrapped * kgrid[None, :]).astype(np.int32),
            kgrid[None, :],
        )

        lookup = _integer_grid_lookup(self.kvecs_asints, kgrid)
        if lookup is None:
            raise ValueError('identity k-grid is not a complete integer grid')
        self._q_map_grid = kgrid.copy()
        self._q_map_identity = True
        self._q_map_reduced_points = None
        self._q_map_full_points = self.unfolded_kpts.copy()
        self._q_map_integer_coords = self.kvecs_asints.copy()

        # Integer q enumerations for k' - k outside the first BZ.
        self.all_unfolded_qpts, _ = _unwrapped_grid_q_tables(
            self.kvecs_asints, kgrid, include_ids=False)

        # Trivial-sym q-IBZ: each full-BZ q is its own IBZ partner under identity.
        n_full = int(self.kvecs_asints.shape[0])
        self.irr_idx_q = np.arange(n_full, dtype=np.int32)
        self.sym_idx_q = np.zeros(n_full, dtype=np.int32)
        self.q_irr_full_idx = np.arange(n_full, dtype=np.int32)
        self.q_irr_kgrid_int = self.kvecs_asints.copy()

    def _initialize_spatial_operators(self, wfn):
        """Produce the spatial operator tables and authorized search rows."""
        # THE G-SPACE ACTION USES ``mtrx.T``, NOT ``mtrx``.  This comment
        # used to say `G' = mtrx @ G`, which contradicts both the line
        # directly below it (``sym_mats_k = mtrx.transpose(0,2,1)``) and
        # the only place G is actually rotated
        # (``wfn_loader/loader.py:604``, ``einsum('ij,kj->ki',
        # sym_mats_k[sym_idx], k_gvecs)``).  It also contradicted the
        # correct statement in ``syms_crystal_to_cartesian`` below
        # (``G_full = mtrx.T @ G_irr = sym_mats_k @ G_irr``).
        #
        # It is corrected rather than deleted because a reader of
        # ``SymMaps.__init__`` hits this before either of those.
        #
        # So: k and G both transform with ``sym_mats_k = mtrx.T``
        # (column form).  Real space uses `Rinv = inv(mtrx)`:
        # `r' = Rinv @ r + τ` (see orbit_syms.centroid_source_map_and_wrap,
        # and BerkeleyGW/Common/symmetries.f90:189 which stores mtrx as
        # invert(mtrx_inv) where mtrx_inv is the real-space rotation).
        _operator_tables = build_spatial_operator_tables(wfn)
        self.sym_matrices = _operator_tables.sym_matrices
        self.sym_mats_k = _operator_tables.sym_mats_k[:wfn.ntran].copy()
        # BGW non-symmorphic translations (``tnp``).  Carried so
        # downstream callers (orbit-aware centroid sym perm, q-IBZ
        # unfold) don't need to re-thread the WFNReader through every
        # API.  Slice to ``[:ntran]`` to match ``sym_matrices`` —
        # legacy WFN files pad ``tnp`` to length 48.
        self.translations = _operator_tables.translations

        # Add time-reversal symmetry (k → -k) combined with each spatial symmetry
        # This is needed because QE uses time-reversal to reduce k-points, but doesn't
        # store it as one of the ntran symmetries.
        #
        # AUDIT MAP — the four places TRS lives in LORRAX, and what each
        # one is responsible for.  Read them together; every historical
        # bug here came from changing one without the others.
        #   1. THIS LINE builds the table: rows [0, ntran) are the spatial
        #      ops S (acting on k as ``sym_mats_k[s] @ k``), rows
        #      [ntran, 2·ntran) are ``−S`` = "time reversal ∘ S".  The
        #      TRS half is a k-space sign flip ONLY; it carries no τ of
        #      its own and no separate spinor matrix.
        #   2. ``self._sym_mats_k_search`` (just below) decides which rows
        #      may be SELECTED.  This is the gate: with TRS disallowed the
        #      table keeps its 2·ntran length (``unfold_psi`` requires that
        #      shape) but ``sym_idx_k``/``sym_idx_q`` can never exceed
        #      ntran, so no ψ is ever conjugated.
        #   3. ``unfold_psi`` applies the antiunitary itself — spinor
        #      factor ``iσ_y·conj(U_spinor[s])`` and the conjugated τ
        #      phase.  Its docstring carries the (★) derivation showing
        #      that the OTHER half of Θ, the negation of the G list, is
        #      supplied by ``sym_mats_k[sym_idx] = −S`` flowing into
        #      ``WfnLoader.gvecs(k='full_bz')``.  Half of Θ without the
        #      other half = ψ(r) → ψ*(−r) = scorecard §Q.
        #   4. ``density_symmetry_check`` tests the occupied 2c reference
        #      with raw/spatial-only partners or TRIM closure.  It never
        #      uses an antiunitary row as evidence.  Its verdict arrives
        #      here as ``wfn.trs_holds`` and drives (2).
        # ``orbit_syms.centroid_source_map_and_wrap(extend_trs=True)``
        # is the real-space counterpart: TRS leaves r fixed, so its rows
        # duplicate the spatial rows rather than negating anything.
        time_reversal_syms = -self.sym_mats_k  # S @ k -> -S @ k
        self.sym_mats_k = np.concatenate([self.sym_mats_k, time_reversal_syms], axis=0)

        # ...but SELECT only the rows authorized above.  With global TRS the
        # complete pair is physical.  Without it, an authenticated receipt
        # selects each raw WFN operation from the unitary or antiunitary half;
        # the legacy fallback selects only the presumed-unitary half.  The
        # table itself always
        # keeps its ``2·ntran`` length — ``unfold_psi`` derives
        # ``n_sym_spatial = len(sym_mats_k)//2`` and hard-raises on any
        # other shape (§Q) — so the gate lives in the SEARCH set used by
        # ``create_kpoint_symmetry_map`` / ``find_symmetry_ops_simple`` /
        # ``find_irreducible_bz_points``.
        self._sym_row_ids_search = self.active_symmetry_rows.copy()
        self._sym_mats_k_search = self.sym_mats_k[
            self._sym_row_ids_search]
        if not self.trs_allowed:
            import warnings as _warnings
            if self.qe_symmetry_binding is None:
                _warnings.warn(
                    "SymMaps: global time reversal is OFF for this WFN (the "
                    "[2c-TRS] line gives QE's reason, or that no QE schema "
                    "or SCF was found beside WFN.h5). With no authenticated "
                    "QE operation typing, only the WFN header's "
                    "presumed-unitary rows may map the full BZ; an incomplete "
                    "map refuses.",
                    RuntimeWarning)
            else:
                _warnings.warn(
                    "SymMaps: the two-component DFT reference says GLOBAL "
                    "TIME-REVERSAL SYMMETRY IS BROKEN. The authenticated QE schema "
                    f"still authorizes {len(self.qe_antiunitary_rows)} "
                    "operation-specific antiunitary row(s); arbitrary "
                    "k<->-k partners remain disabled.",
                    RuntimeWarning)
        return _operator_tables

    def _initialize_k_maps(self, wfn, _operator_tables):
        """Initialize full-zone parent maps and their Cartesian and spinor actions."""
        self.unfolded_kpts = self._generate_uniform_full_kpoints(wfn)
        # Validate the WFN's own stored rows before a coverage failure can
        # hide a contradictory kgrid/shift behind a generic symmetry error.
        self.kirr_fullids = self._match_file_wedge_rows(wfn)

        # ``None`` for the retired parent map (kept in signature for callers).
        self.irr_idx_k, self.sym_idx_k = self.find_symmetry_ops_simple(
            wfn, None, self.unfolded_kpts)

        self.nk_tot = int(self.unfolded_kpts.shape[0])
        self.nk_red = int(wfn.nkpts)

        # ``kirr_fullids[i]`` is the exact full-BZ row matching ``wfn.kpoints[i]``
        # (matched directly by k, not via ``irr_idx_k`` star labels which may orphan
        # duplicate-orbit stored rows). Raises if any stored IBZ k is off-grid.
        self.R_grid = np.rint(self.sym_matrices).astype(np.int32)
        self.Rinv_grid = np.rint(np.linalg.inv(self.R_grid)).astype(np.int32)

        # ``R_cart`` covers all 2*ntran rows; ``U_spinor`` is spatial-only (ntran),
        # with TRS spinor rows formed as i*sigma_y * conj(U_spinor[s]).
        self.R_cart = _operator_tables.R_cart
        self.U_spinor = _operator_tables.U_spinor

    def _initialize_q_maps(self, wfn):
        """Initialize k-minus-q maps and irreducible q representatives."""
        self._q_map_grid = np.asarray(wfn.kgrid, dtype=np.int32).copy()
        self._q_map_reduced_points = np.asarray(wfn.kpoints, dtype=np.float64).copy()
        self._q_map_identity = False


        # the above kq maps are for inputting some k and some q and getting k-q in the 1BZ, but it is actually necessary to store W_q on q outside 1BZ
        # As such, the following functions are for inputting some k and some k' and getting the relevant q outside 1BZ
        kx, ky, kz = np.meshgrid(np.arange(wfn.kgrid[0]), 
                        np.arange(wfn.kgrid[1]), 
                        np.arange(wfn.kgrid[2]), 
                        indexing='ij')
        self.kvecs_asints = np.stack([kx.flatten(), ky.flatten(), kz.flatten()], axis=1) # kpoints * kgrid (kpoints as integers)
        # Match eager tables even if a caller later mutates public geometry.
        self._q_map_full_points = self.unfolded_kpts.copy()
        self._q_map_integer_coords = self.kvecs_asints.copy()

        self.all_unfolded_qpts, _ = _unwrapped_grid_q_tables(
            self.kvecs_asints, wfn.kgrid, include_ids=False)

        # Eager q-IBZ reduction (was lazy in `find_irreducible_qpoints`; that
        # method is gone — all consumers read these instance attrs directly).
        # q lives on the same kgrid as k (q = k - k'), so we reuse
        # ``sym_mats_k`` (which already includes time-reversal). Note that
        # `is_trs[i_full] = sym_idx_q[i_full] >= ntran` is implicit; not stored.
        irr_idx_q, sym_idx_q_search, q_irr_kgrid_int = find_irreducible_bz_points(
            self.kvecs_asints, self._sym_mats_k_search, irr_kgrid_int=None,
        )
        self.irr_idx_q = irr_idx_q
        self.sym_idx_q = self._sym_row_ids_search[
            np.asarray(sym_idx_q_search, dtype=np.int32)]
        self.q_irr_kgrid_int = q_irr_kgrid_int
        # q_irr_full_idx[i_irr] = full-BZ row index for IBZ q i_irr.
        # Derived as first-occurrence of i_irr in irr_idx_q (ordered to match
        # the q_irr_kgrid_int row ordering).
        _, first_occ = np.unique(irr_idx_q, return_index=True)
        self.q_irr_full_idx = np.sort(first_occ).astype(np.int32)

    @staticmethod
    def _wrap_to_bz(kpts):
        """Wrap crystal-coordinate vectors into the first Brillouin zone."""
        wrapped = np.mod(np.asarray(kpts, dtype=np.float64), 1.0)
        wrapped[wrapped > 0.99999] = 0.0
        return wrapped

    @staticmethod
    def _periodic_delta(points, target):
        """Return shortest-image fractional-coordinate differences."""
        delta = np.asarray(points, dtype=np.float64) - np.asarray(target, dtype=np.float64)[None, :]
        return delta - np.round(delta)

    def _match_file_wedge_rows(self, wfn):
        """Map stored WFN k rows to the generated uniform grid or refuse."""
        rows = np.empty(int(wfn.nkpts), dtype=np.int32)
        stored = np.asarray(wfn.kpoints, dtype=np.float64)
        for kirr, kpoint in enumerate(stored):
            metric = np.max(np.abs(self._periodic_delta(
                self.unfolded_kpts, kpoint)), axis=1)
            hit = int(np.argmin(metric))
            if metric[hit] > 1.0e-6:
                raise RuntimeError(
                    f"SymMaps: irreducible k-point {kirr} {kpoint.tolist()} "
                    f"is not on the uniform "
                    f"{tuple(int(x) for x in np.asarray(wfn.kgrid))} k-grid "
                    f"that this WFN's own kgrid/shift generate; closest row "
                    f"{hit} is {self.unfolded_kpts[hit].tolist()}, off by "
                    f"{metric[hit]:.3e}. Fix the file's k-list or kgrid/shift.")
            rows[kirr] = hit
        return rows

    def _generate_uniform_full_kpoints(self, wfn):
        """Return the full uniform crystal-coordinate k-grid implied by the WFN metadata."""
        kx = np.linspace(0, 1, wfn.kgrid[0], endpoint=False)
        ky = np.linspace(0, 1, wfn.kgrid[1], endpoint=False)
        kz = np.linspace(0, 1, wfn.kgrid[2], endpoint=False)

        kx += wfn.shift[0] / wfn.kgrid[0]
        ky += wfn.shift[1] / wfn.kgrid[1]
        kz += wfn.shift[2] / wfn.kgrid[2]

        kpts_mesh = np.meshgrid(kx, ky, kz, indexing='ij')
        return self._wrap_to_bz(np.stack([k.flatten() for k in kpts_mesh]).T)

    def find_symmetry_ops_simple(self, wfn, kpoint_map, full_kpts):
        del kpoint_map  # kept in signature for compatibility with older callers
        # Searches ``_sym_mats_k_search``: the full paired table when global
        # TRS holds, the schema-typed unitary/antiunitary rows when it does
        # not, or the presumed-unitary half in the receipt-free fallback.
        # The planner owns the registered highest-parent/lowest-operation
        # tie break and exposes coverage.
        irk_to_k_map, irk_sym_map_search, matched = (
            map_full_kpoints_to_irreducible(
                wfn.kpoints, self._sym_mats_k_search, full_kpts))
        irk_sym_map = self._sym_row_ids_search[
            np.asarray(irk_sym_map_search, dtype=np.int32)]

        if self.qe_symmetry_binding is not None and not np.all(matched):
            bad = np.where(~matched)[0]
            pure_tr_note = (
                " QE allowed pure k<->-k folding, but the measured global "
                "TRS verdict forbids using it."
                if (not self.trs_allowed
                    and bool(self.qe_permitted_pure_time_reversal)) else "")
            raise ValueError(
                f"SymMaps: authenticated QE symmetry operations are "
                f"incomplete for this WFN: {bad.size} of "
                f"{full_kpts.shape[0]} full-BZ k-points cannot be reached "
                f"using {len(self._sym_row_ids_search)} authorized typed "
                f"rows from {self.qe_schema_path}. First unmatched: "
                f"{full_kpts[bad[0]].tolist()}. Refusing rather than adding "
                f"an unrecorded spatial or antiunitary operation.{pure_tr_note}")

        if not self.trs_allowed and not np.all(matched):
            n_bad = int(np.count_nonzero(~matched))
            raise ValueError(
                f"SymMaps: {n_bad} of {full_kpts.shape[0]} full-BZ k-points "
                f"cannot be reached from the IBZ using the SPATIAL symmetry "
                f"operations alone, and global time reversal is OFF for this "
                f"WFN (the [2c-TRS] line gives QE's reason: a t_rev row, an "
                f"SCF moment of 1e-4 muB/cell or more, or no QE schema or "
                f"SCF found), so k <-> -k folding must not be used. Fix: "
                f"stage the WFN-generating NSCF's data-file-schema.xml (its "
                f"<prefix>.save) and the SCF's <prefix>.save beside WFN.h5 "
                f"(its directory or the two above it), so the k mesh unfolds "
                f"with the operations QE reduced it by. Doc: "
                f"docs/preprocessing.md#magnetic."
            )

        if self.trs_allowed and not np.all(matched):
            bad = np.where(~matched)[0]
            raise ValueError(
                f"SymMaps: WFN symmetry data are incomplete: {bad.size} of "
                f"{full_kpts.shape[0]} full-BZ k-points cannot be reached "
                f"from the stored k rows using the permitted spatial and "
                f"time-reversal-composed operations "
                f"(ntran_search={len(self._sym_mats_k_search)}). First "
                f"unmatched: {full_kpts[bad[0]].tolist()}. Refusing instead "
                f"of substituting stored k 0 with identity; that substitution "
                f"would fabricate Gamma wavefunctions. Regenerate the WFN "
                f"with a self-consistent symmetry header or an explicit full "
                f"k-grid.")

        # Note: TRS-augmented sym indices (irk_sym_map >= ntran) are now
        # handled correctly by ``unfold_psi`` (PR3, 2026-05-14). The
        # previous warning about "non-symmorphic phases are NOT applied
        # for these k-points" is obsolete.
        return irk_to_k_map, irk_sym_map

    def validate_atomic_symmetries(self, wfn, tol=1e-6):
        """Return a list of failures for spatial symmetries acting on atoms."""
        from scipy.spatial import cKDTree

        atom_crys = np.asarray(wfn.atom_crys, dtype=np.float64)
        atom_types = np.asarray(wfn.atom_types)
        n_atoms = int(len(atom_crys))
        ntran = int(wfn.ntran)
        failures = []
        if n_atoms == 0 or ntran == 0:
            return failures

        def _wrap01(pts):
            w = np.mod(np.asarray(pts, dtype=np.float64), 1.0)
            w[w >= 1.0] = 0.0
            return w

        atom_wrapped = _wrap01(atom_crys)
        species_trees = []
        for sp in np.unique(atom_types):
            idx_sp = np.flatnonzero(atom_types == sp)
            tree_sp = cKDTree(atom_wrapped[idx_sp], boxsize=1.0)
            species_trees.append((idx_sp, tree_sp))

        sym_mats = np.asarray(wfn.sym_matrices[:ntran], dtype=np.float64)
        rots = np.rint(np.linalg.inv(sym_mats)).astype(np.int64)
        taus = np.asarray(wfn.translations[:ntran], dtype=np.float64) / (2.0 * np.pi)

        for sym_idx in range(ntran):
            rot = rots[sym_idx]
            tau = taus[sym_idx]
            transformed = self._wrap_to_bz(atom_crys @ rot.T + tau)
            transformed_q = _wrap01(transformed)

            first_fail = None
            for idx_sp, tree_sp in species_trees:
                q_sp = transformed_q[idx_sp]
                dists, matches = tree_sp.query(q_sp, k=1, p=np.inf)
                if np.all(dists <= tol) and np.unique(matches).size == matches.size:
                    continue
                # Slow path only when a symmetry fails or two atoms of the same
                # species collide within tol: exact greedy matching in atom_idx
                # order preserves the first failing atom index and message.
                used = np.zeros(idx_sp.size, dtype=bool)
                coords_sp = atom_crys[idx_sp]
                for local_i, atom_idx in enumerate(idx_sp):
                    if first_fail is not None and int(atom_idx) >= first_fail:
                        break
                    nbrs = tree_sp.query_ball_point(
                        q_sp[local_i], r=float(tol) + 1e-12, p=np.inf)
                    free_nbrs = [j for j in nbrs if not used[j]]
                    if not free_nbrs:
                        first_fail = int(atom_idx)
                        break
                    free_arr = np.asarray(free_nbrs, dtype=np.int64)
                    metric = np.max(
                        np.abs(self._periodic_delta(coords_sp[free_arr], transformed[atom_idx])),
                        axis=1,
                    )
                    best_k = int(np.argmin(metric))
                    if metric[best_k] > tol:
                        first_fail = int(atom_idx)
                        break
                    used[int(free_arr[best_k])] = True

            if first_fail is not None:
                failures.append(
                    f"sym {sym_idx}: atom {first_fail} maps to {transformed[first_fail].tolist()} "
                    "with no unique same-species match"
                )

        return failures

    @staticmethod
    def syms_crystal_to_cartesian(wfn):
        """Cartesian rotation matrix used as input to ``get_spinor_rotations``; see docs/architecture/symmetry_register.md."""
        A_T = np.asarray(wfn.avec).T
        A_T_inv = np.linalg.inv(A_T)
        # Spatial-only mtrx (length ntran). TRS-augmented rows are -R_spatial
        # in cartesian (TRS doesn't change the spatial rotation).
        ntran = int(wfn.ntran)
        mtrx = np.asarray(wfn.sym_matrices[:ntran])
        R_spatial = np.einsum('ij,njk,kl->nil', A_T, mtrx, A_T_inv)
        R_spatial = np.around(R_spatial, decimals=R_CART_DECIMALS)
        # Match the existing 2·ntran-row convention for downstream consumers.
        R_full = np.concatenate([R_spatial, -R_spatial], axis=0)
        return R_full

    @property
    def q_irr_is_full_identity(self):
        """Whether the q-IBZ table is exactly the ordered full q table; see docs/architecture/symmetry_register.md."""
        q_full = np.asarray(self.kvecs_asints, dtype=np.int32)
        n_q = int(q_full.shape[0])
        identity = np.arange(n_q, dtype=np.int32)
        return bool(
            np.array_equal(
                np.asarray(self.q_irr_full_idx, dtype=np.int32), identity)
            and np.array_equal(
                np.asarray(self.irr_idx_q, dtype=np.int32), identity)
            and np.array_equal(
                np.asarray(self.q_irr_kgrid_int, dtype=np.int32), q_full))

    def operation_rows(self, rows):
        """Return reciprocal action, spatial translation and TR bit; see docs/architecture/symmetry_register.md."""
        raw = np.asarray(rows)
        if (not np.issubdtype(raw.dtype, np.integer)
                or np.any(raw < 0)):
            raise ValueError(
                f"SymMaps.operation_rows: rows must be nonnegative integers; "
                f"got {raw!r}.")
        idx = raw.astype(np.int32, copy=False)
        n = int(np.asarray(self.sym_matrices).shape[0])
        if np.any(idx >= 2 * n):
            raise ValueError(
                f"SymMaps.operation_rows: row outside [0,{2 * n}); "
                f"got {raw!r}.")
        spatial = idx % n
        return (np.asarray(self.sym_mats_k)[idx],
                np.asarray(self.translations)[spatial], idx >= n)

    def fft_grid_pullback(self, rows, fft_grid, *, validate=True, cache=True):
        """Return real-space FFT pullbacks for canonical operation rows.

        The table depends only on the operations and the grid, so it is
        built once per process (:func:`orbit_syms.fft_grid_pullback_cached`)
        and returned READ-ONLY; a self-consistent run asks for it every map.
        ``cache=False`` leaves one-pass rows local to the request while
        preserving the same read-only values and validation.
        """
        raw = np.asarray(rows)
        if raw.ndim != 1:
            raise ValueError(
                "SymMaps.fft_grid_pullback: rows must be rank one; "
                f"got {raw.shape}.")
        from .orbit_syms import fft_grid_pullback_cached
        _, translations, _ = self.operation_rows(raw)
        n = int(np.asarray(self.sym_matrices).shape[0])
        spatial = raw.astype(np.int32, copy=False) % n
        return fft_grid_pullback_cached(
            np.asarray(self.sym_matrices)[spatial], translations, fft_grid,
            validate=validate, cache=cache)

    def cartesian_action(self, rows, *, axial, time_odd):
        """Forward action for a typed Cartesian index; see docs/architecture/symmetry_register.md."""
        if not isinstance(axial, (bool, np.bool_)):
            raise TypeError("SymMaps.cartesian_action: axial must be bool.")
        if not isinstance(time_odd, (bool, np.bool_)):
            raise TypeError("SymMaps.cartesian_action: time_odd must be bool.")
        raw = np.asarray(rows)
        _, _, antiunitary = self.operation_rows(raw)
        n = int(np.asarray(self.sym_matrices).shape[0])
        spatial = raw.astype(np.int32, copy=False) % n
        forward = np.swapaxes(
            np.asarray(self.R_cart[:n], dtype=np.float64), -1, -2)[spatial]
        if axial:
            forward = (np.linalg.det(forward)[..., None, None] * forward)
        if time_odd:
            forward = np.where(
                np.asarray(antiunitary)[..., None, None], -forward, forward)
        return forward

    def lorentz_action(self, rows):
        """Return diag(1, polar time-odd R) for charge and Dirac-current indices."""
        current = self.cartesian_action(rows, axial=False, time_odd=True)
        out = np.zeros(current.shape[:-2] + (4, 4), dtype=np.float64)
        out[..., 0, 0] = 1.0
        out[..., 1:, 1:] = current
        return out

    def spinor_action(self, rows, *, nspinor):
        """Canonical unitary/antiunitary spinor factor for operation rows."""
        self.operation_rows(rows)  # validate against this instance
        n = int(np.asarray(self.sym_matrices).shape[0])
        return spinor_rotation_for_sym_row(
            self.U_spinor, rows, n, nspinor=nspinor, R_cart=self.R_cart)

    def reciprocal_phase(self, row, carriers):
        """Nonsymmorphic phase for reciprocal carriers under one typed row."""
        reciprocal, translation, _ = self.operation_rows(row)
        return tau_phase_row(reciprocal, translation, carriers)

    def unfold_wavefunction(self, coefficients, *, row, g_parent):
        """Apply one complete spatial/translation/TR wavefunction action."""
        self.operation_rows(row)  # validate against this instance
        return unfold_psi(
            coefficients, sym_idx=row, g_kbar=g_parent,
            sym_mats_k=self.sym_mats_k, translations=self.translations,
            U_spinor_spatial=self.U_spinor, R_cart=self.R_cart)

    @staticmethod
    def get_spinor_rotations(wfn, sym_matrices_cart):
        """Converts a list of rotation matrices to their spinor representations using Markley's modification of Shepperd's algorithm (aka quaternion representation, see Brad Barker's dissertation); see docs/architecture/symmetry_register.md."""
        nsym = len(sym_matrices_cart)
        spinor_matrices = np.zeros((nsym, 2, 2), dtype=complex)
        
        # Add Pauli matrices (moved outside the loop since they're constant)
        sigma_x = np.array([[0, 1], [1, 0]], dtype=complex)
        sigma_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        sigma_z = np.array([[1, 0], [0, -1]], dtype=complex)
        
        for isym, R in enumerate(sym_matrices_cart):
            # Improper rotations (det < 0) must be converted to proper before
            # computing the SU(2) spinor matrix. The inversion part maps to
            # identity in SU(2). Matches BGW Common/spinor_symmetries.f90.
            if np.linalg.det(R) < 0:
                R = -R

            # Construct the symmetric 4x4 matrix Q
            Q = np.zeros((4, 4))
            Q[0, 0] = R[0, 0] + R[1, 1] + R[2, 2]
            Q[0, 1] = Q[1, 0] = R[1, 2] - R[2, 1]
            Q[0, 2] = Q[2, 0] = R[2, 0] - R[0, 2]
            Q[0, 3] = Q[3, 0] = R[0, 1] - R[1, 0]
            
            Q[1, 1] = R[0, 0] - R[1, 1] - R[2, 2]
            Q[1, 2] = Q[2, 1] = R[0, 1] + R[1, 0]
            Q[1, 3] = Q[3, 1] = R[0, 2] + R[2, 0]
            
            Q[2, 2] = -R[0, 0] + R[1, 1] - R[2, 2]
            Q[2, 3] = Q[3, 2] = R[1, 2] + R[2, 1]
            
            Q[3, 3] = -R[0, 0] - R[1, 1] + R[2, 2]

            # Compute eigenvalues and eigenvectors
            eigenvalues, eigenvectors = np.linalg.eigh(Q)
            
            # The quaternion is the eigenvector corresponding to the largest eigenvalue
            q = eigenvectors[:, np.argmax(eigenvalues)]
            q = q / np.linalg.norm(q)  # Normalize
            
            # Quaternion components
            q0, q1, q2, q3 = q
            
            # Compute the angle
            theta = 2 * np.arccos(q0)
            
            # Handle axis calculation
            sin_theta_over_2 = np.sqrt(1 - q0**2)
            if sin_theta_over_2 < 1e-8 or np.isclose(theta, 0) or np.isclose(theta, 2 * np.pi):
                theta = 0.0
                n = np.array([1.0, 0.0, 0.0])
            elif np.isclose(theta, np.pi):
                axis = np.array([q1, q2, q3])
                n = axis / np.linalg.norm(axis)
            else:
                n = np.array([q1, q2, q3]) / sin_theta_over_2
                n = n / np.linalg.norm(n)
            
            # Calculate spinor matrix components
            cos_half_theta = np.cos(theta/2)
            sin_half_theta = np.sin(theta/2)
            
            # Construct spinor matrix
            spinor = cos_half_theta * np.eye(2, dtype=complex)
            spinor -= 1j * sin_half_theta * (
                n[0] * sigma_x +
                n[1] * sigma_y +
                n[2] * sigma_z
            )
            
            spinor_matrices[isym] = spinor
        
        return spinor_matrices

    @staticmethod
    def _get_kminusq_index_map(full_kpts, qpts, *, name):
        """Map ``k-q`` to the periodic full-grid row in O(Nk*Nq); see docs/architecture/symmetry_register.md."""
        full = np.asarray(full_kpts, dtype=np.float64)
        qarr = np.asarray(qpts, dtype=np.float64)
        if full.ndim != 2 or full.shape[1] != 3:
            raise ValueError(
                f"full_kpts must have shape (Nk, 3); got {full.shape}")
        if qarr.ndim != 2 or qarr.shape[1] != 3:
            raise ValueError(
                f"qpts must have shape (Nq, 3); got {qarr.shape}")

        uniform = _uniform_kminusq_index_map(full, qarr)
        if uniform is not None:
            return uniform

        key_scale = np.int64(100_000_000)

        def _keys(points):
            wrapped = np.mod(points, 1.0)
            return np.mod(
                np.rint(wrapped * key_scale).astype(np.int64), key_scale)

        full_keys = _keys(full)
        lookup = {tuple(row): i for i, row in enumerate(full_keys)}
        if len(lookup) != len(full):
            raise ValueError("full k-point grid contains periodic duplicates")

        target_keys = _keys(full[:, None, :] - qarr[None, :, :])
        flat_keys = target_keys.reshape(-1, 3)
        flat_map = np.fromiter(
            (lookup.get(tuple(row), -1) for row in flat_keys),
            dtype=np.int32,
            count=flat_keys.shape[0],
        )
        # Preserve the former 1e-4 acceptance for unusually noisy input
        # coordinates without charging every ordinary grid point for a dense
        # nearest-neighbour search.
        for bad in np.flatnonzero(flat_map < 0):
            ik, iq = np.unravel_index(int(bad), target_keys.shape[:2])
            kminusq = full[ik] - qarr[iq]
            delta = full - kminusq[None, :]
            delta -= np.round(delta)
            diffs = np.sum(np.abs(delta), axis=1)
            hit = int(np.argmin(diffs))
            min_diff = float(diffs[hit])
            if min_diff > 1e-4:
                raise ValueError(
                    f"k-q point {kminusq} from {name} not found in k-point "
                    f"grid (nearest periodic L1 distance {min_diff:.3e})")
            flat_map[bad] = hit
        return flat_map.reshape(target_keys.shape[:2])
    
    def get_umklapp_vector(self, wfn, nk, sym_idx, kbar_idx, sym_krep):
        """Return BGW's kg0 for the selected full-zone k-point; see docs/architecture/symmetry_register.md."""
        if sym_idx >= len(self.sym_matrices):
            q_full = np.asarray(sym_krep @ wfn.kpoints[kbar_idx], dtype=np.float64)
            q_inzone = q_full % 1.0
            q_inzone[q_inzone > 0.9999] = 0.0
            return (q_inzone - q_full).astype(np.int32)

        k_full = np.asarray(self.unfolded_kpts[nk], dtype=np.float64)
        skbar = np.asarray(sym_krep @ wfn.kpoints[kbar_idx], dtype=np.float64)
        kg0 = np.rint(k_full - skbar).astype(np.int32)

        if not np.allclose(skbar + kg0, k_full, atol=1e-6):
            raise ValueError(
                f"Failed to determine symmetry umklapp for nk={nk}: "
                f"k_full={k_full}, S*kbar={skbar}, kg0={kg0}"
            )
        return kg0

    def find_qpoint_index(self, q_ext, tol=1e-6):
        """Find a periodic q-point in the canonical full-grid row table; see docs/architecture/symmetry_register.md."""
        q = np.asarray(q_ext, dtype=np.float64)
        tolerance = float(tol)
        if q.shape != (3,) or not np.all(np.isfinite(q)):
            raise ValueError(
                "find_qpoint_index: q_ext must be a finite length-3 "
                f"crystal-coordinate vector, got shape={q.shape}, "
                f"values={q.tolist()}.")
        if not np.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError(
                f"find_qpoint_index: tol must be finite and nonnegative, "
                f"got {tol!r}.")

        # ``unfolded_kpts`` deliberately preserves the representative paired
        # with the unfolded G labels; it may therefore contain signed rows.
        # Compare on the reciprocal torus instead of wrapping only the query
        # and measuring an ordinary distance (where -4/9 and +5/9 differ by
        # one despite being the same physical point).
        metric = np.max(np.abs(self._periodic_delta(
            np.asarray(self.unfolded_kpts, dtype=np.float64), q)), axis=1)
        match = int(np.argmin(metric))
        if float(metric[match]) > tolerance:
            raise ValueError(
                "No matching q-point found within periodic tolerance "
                f"{tolerance}; nearest row {match} has max|Delta q|="
                f"{float(metric[match]):.6e}.")
        return match


# ---------------------------------------------------------------------------
# k-stars: selecting to the IBZ and broadcasting back
# ---------------------------------------------------------------------------
#
# AN INDEX MAP, NOT AN UNFOLD.  ``WfnLoader.load(k='full_bz')`` builds the
# full-BZ ψ by unfolding the IBZ ψ in G-space (rotated G-vectors, τ phase,
# spinor rotation, TRS conjugation), so band n at a star member ``Sk̄`` is
# the unfold of band n at ``k̄``:
#
#     ψ_{Sk̄,n} = 𝒰(S) ψ_{k̄,n}          at FIXED band index n
#
# An operator O commuting with S then has the same matrix at every member
# of the star, ⟨m,Sk̄|O|n,Sk̄⟩ = ⟨m,k̄|O|n,k̄⟩, and so does its eigenvector
# matrix.  Moving a BAND-INDEX object between the IBZ and the full BZ is
# therefore pure indexing: no umklapp phase, no ``sym_perm`` gather, no
# spinor rotation.  ``unfold_isdf_operator`` needs all three because
# ``V_q[μ,ν]`` is indexed by real-space centroids and a symmetry moves r; bands
# it does not move.  The two routines are not variants of each other.
#
# SPATIAL IS EQUALITY, TIME REVERSAL IS CONJUGATION.  Θ = iσ_y K is
# ANTIunitary, so for O commuting with it,
#
#     ⟨Θm,k|O|Θn,k⟩ = conj(⟨m,k|O|n,k⟩)   ⇒   O(−k) = conj(O(k))
#
# THE STAR PREDICATE IS AN XOR.  A star helper relates a member to
# another FULL-BZ ROW — the star's first member — which carries a
# ``sym_idx`` of its own, so the conjugation applies iff the two DIFFER
# in TRS-ness:
#
#     conj(member) ⟺ trs(member) XOR trs(first row of member's star)
#
# That is :func:`_star_conj_flags`, and it is the ONLY conjugation rule
# in this module's star surface: ``star_spread`` (via
# :func:`_spread_tables`), ``star_broadcast(trs_reference="star_row")``
# and both ``KStarMap`` paths all read it, and nothing re-derives it.
# Landed 3e002f2; comments elsewhere in the tree that describe the star
# helpers as using the member's own flag predate it.
#
# The member's own flag — ``sym_idx_k >= n_sym_spatial``, the convention
# ``unfold_psi`` and ``unfold_isdf_operator`` use — is the RIGHT predicate for
# exactly one flavour of operand: a raw IBZ slab, whose rows carry no
# symmetry operation and so are TRS-false by construction.  That is
# ``star_broadcast(trs_reference="ibz_slab")``, and the XOR reduces to it
# when every star's first row happens to be spatial.  The two flavours
# are named, never defaulted between; see :func:`star_broadcast`.
#
# Assuming plain equality
# instead is not a small error: on MoS₂ 4×4 (nk 16→10, 6 TRS pairs) the
# conjugation rule holds to 1.2e-16 while equality is off by 3.6e-01
# RELATIVE, on every non-singleton star, and hermiticity, the norm and the
# electron count all survive it.  Conjugation rather than transposition:
# the two agree for Hermitian O, only conjugation stays correct for a
# non-Hermitian channel.
#
# :func:`star_spread` checks the premise that full-BZ ψ really is the
# unfold.  A path that built it another way (an independent nscf, a
# re-phasing) would show a large residual, and nothing here would hold.
#
# WHICH OPERAND MOVES.  The index tables — ``irr_idx_k``, ``sym_idx_k``
# and the row tables built from them — are ``n_k`` integers and stay on
# the host.  The array operand is ``(n_k, nb, nb)`` complex128, 9.2 GB at
# nk=144/nb=2000 and four calls per SC iteration, so every helper below
# dispatches on it: a ``jax.Array`` is gathered where it already is and
# keeps its sharding, a numpy array takes the numpy path unchanged
# (``gw.scissor.k_star_weights`` and the star gate pass host arrays in).
# The index tables are baked into the jit closure as constants, as
# :func:`_get_unfold_isdf_operator_jit` bakes the centroid tables (runtime-arg
# form measured ~2× slower per call).


_STAR_JIT_CACHE: dict = {}


def _cached_star_jit(key, build):
    """One compiled module per (index table, operand aval, layout)."""
    fn = _STAR_JIT_CACHE.get(key)
    if fn is None:
        fn = build()
        _STAR_JIT_CACHE[key] = fn
    return fn


def _jit_with(fn, out_sh):
    """``jax.jit(fn)``, pinning the output sharding only when there is one; see docs/architecture/symmetry_register.md."""
    return jax.jit(fn) if out_sh is None else jax.jit(fn, out_shardings=out_sh)


def _row_out_sharding(A):
    """``A``'s own sharding, when a row gather cannot invalidate it; see docs/architecture/symmetry_register.md."""
    sh = getattr(A, "sharding", None)
    if isinstance(sh, NamedSharding) and (
            len(sh.spec) == 0 or sh.spec[0] is None):
        return sh
    return None


def _scalar_out_sharding(A):
    """Replicated ``P()`` on ``A``'s mesh — for the spread's 2-vector; see docs/architecture/symmetry_register.md."""
    sh = getattr(A, "sharding", None)
    if isinstance(sh, NamedSharding):
        return NamedSharding(sh.mesh, P())
    return None


def _star_row_order(irr_idx_k):
    """``(rows, labels)`` — the ONE IBZ row order both directions use; see docs/architecture/symmetry_register.md."""
    irr = np.asarray(irr_idx_k)
    _, first = np.unique(irr, return_index=True)
    rows = np.sort(first).astype(np.int32)
    labels = np.asarray(irr[rows])
    return rows, labels


def _take_rows(A, rows):
    """``A[rows]`` along axis 0, evaluated where ``A`` already is."""
    if not isinstance(A, jax.Array):
        return np.asarray(A)[rows]
    out_sh = _row_out_sharding(A)
    key = ("take", rows.tobytes(), tuple(int(s) for s in A.shape),
           A.dtype, repr(out_sh))

    def _build():
        # Host constants become device constants INSIDE the traced body.
        # Converting them at build scope would capture a tracer when the
        # first call happens under an outer jit (the Σ projection tail
        # broadcasts inside its own compiled kernel) and poison this
        # process-global cache for every later caller.
        def _f(x):
            return x[jnp.asarray(rows)]
        return _jit_with(_f, out_sh)

    return _cached_star_jit(key, _build)(A)


def _broadcast_rows(A_irr, take, trs, *, transpose=False):
    """``A_irr[take]`` with the antiunitary rule on the rows ``trs`` marks; see docs/architecture/symmetry_register.md."""
    trs_np = np.asarray(trs)
    if not isinstance(A_irr, jax.Array):
        out = np.asarray(A_irr)[take]
        if transpose:
            return apply_band_matrix_symmetry(
                out, antiunitary=trs_np, reverse=trs_np)
        return apply_band_matrix_symmetry(out, antiunitary=trs_np)
    out_sh = _row_out_sharding(A_irr)
    ndim = int(A_irr.ndim)
    any_trs = bool(np.any(trs_np))
    key = ("bcast", take.tobytes(), trs_np.tobytes(), bool(transpose),
           tuple(int(s) for s in A_irr.shape), A_irr.dtype, repr(out_sh))

    def _build():
        trs_shaped = trs_np.reshape((-1,) + (1,) * (ndim - 1))

        def _f(x):
            # Constants materialize inside the trace (see _take_rows).
            out = x[jnp.asarray(take)]
            if any_trs:
                flag = jnp.asarray(trs_shaped)
                if transpose:
                    out = apply_band_matrix_symmetry(
                        out, antiunitary=flag, reverse=flag)
                else:
                    out = apply_band_matrix_symmetry(out, antiunitary=flag)
            return out
        return _jit_with(_f, out_sh)

    return _cached_star_jit(key, _build)(A_irr)


def _star_conj_flags(irr_idx_k, sym_idx_k, n_sym_spatial):
    """``(ref_rows, conj)`` per full-BZ row: its star's reference row, and whether the value there must be CONJUGATED to give this row's value; see docs/architecture/symmetry_register.md."""
    irr = np.asarray(irr_idx_k)
    trs = np.asarray(sym_idx_k) >= int(n_sym_spatial)
    rows, labels = _star_row_order(irr)
    rep = {int(v): int(r) for v, r in zip(labels, rows)}
    ref_rows = np.array([rep[int(v)] for v in irr], dtype=np.int32)
    return ref_rows, np.asarray(trs ^ trs[ref_rows])


def _spread_tables(irr_idx_k, sym_idx_k, n_sym_spatial):
    """``(members, refs, conj)`` — :func:`star_spread`'s comparison set; see docs/architecture/symmetry_register.md."""
    ref_all, conj_all = _star_conj_flags(irr_idx_k, sym_idx_k, n_sym_spatial)
    members = np.where(ref_all != np.arange(ref_all.shape[0]))[0].astype(
        np.int32)
    return members, ref_all[members], conj_all[members]


def _star_stats(A_full, members, refs, conj):
    """``(worst, scale)``: the star residual and ``max|A|`` it is relative to; see docs/architecture/symmetry_register.md."""
    n_mem = int(members.shape[0])
    if not isinstance(A_full, jax.Array):
        A = np.asarray(A_full)
        scale = float(np.abs(A).max())
        if n_mem == 0:
            return 0.0, scale
        bshape = (-1,) + (1,) * (A.ndim - 1)
        gathered = A[refs]
        ref_v = apply_band_matrix_symmetry(
            gathered, antiunitary=conj.reshape(bshape))
        return float(np.abs(A[members] - ref_v).max()), scale

    out_sh = _scalar_out_sharding(A_full)
    ndim = int(A_full.ndim)
    key = ("spread", members.tobytes(), refs.tobytes(),
           np.asarray(conj).tobytes(), tuple(int(s) for s in A_full.shape),
           A_full.dtype, repr(out_sh))

    def _build():
        mem_j = jnp.asarray(members)
        ref_j = jnp.asarray(refs)
        conj_j = jnp.asarray(
            np.asarray(conj).reshape((-1,) + (1,) * (ndim - 1)))

        def _f(x):
            scale = jnp.max(jnp.abs(x))
            if n_mem == 0:
                return jnp.stack([jnp.zeros_like(scale), scale])
            gathered = x[ref_j]
            ref_v = apply_band_matrix_symmetry(
                gathered, antiunitary=conj_j)
            return jnp.stack([jnp.max(jnp.abs(x[mem_j] - ref_v)), scale])
        return _jit_with(_f, out_sh)

    vals = np.asarray(_cached_star_jit(key, _build)(A_full))
    return float(vals[0]), float(vals[1])


def star_select(A_full, irr_idx_k):
    """The IBZ rows of a band-index quantity: ``A[k̄]`` for each IBZ k̄; see docs/architecture/symmetry_register.md."""
    rows, labels = _star_row_order(irr_idx_k)
    return _take_rows(A_full, rows), labels


def star_broadcast(A_irr, irr_idx_k, sym_idx_k, n_sym_spatial,
                   irr_labels=None, *, trs_reference, trs_rule="conj",
                   rows=None):
    """Spread an IBZ band-index quantity over the full BZ; see docs/architecture/symmetry_register.md.

    ``rows`` (full-BZ indices) returns only those rows of the result, the
    same elements by the same operations: a caller can stream the unfold.
    """
    irr = np.asarray(irr_idx_k)
    sidx = np.asarray(sym_idx_k)
    # THE SAME ROW ORDER ``star_select`` USES, not ``np.unique``.  Deriving
    # it here rather than re-sorting is what makes the round trip exact for
    # ANY ordering: both directions address ``A_irr`` by position in one
    # array.  ``np.unique`` is ascending in the label, which coincides with
    # first-occurrence order on most k-maps and not on all of them --
    # ``tests/regression/gnppm_debug`` gives labels [0, 2, 6, 8, 7] against
    # a sorted [0, 2, 6, 7, 8], swapping the last two -- and where they
    # differ the broadcast returned another star's matrix.  (That table is
    # gnppm's own, re-derived from ``SymMaps(wfn)`` on 2026-08-07 and
    # committed as ``tests/data/star_tables_e9340d1.json``; it was
    # attributed to mos2_4x4 here until then, which is a deck this tree
    # carries no fixture for.)
    labels = (_star_row_order(irr)[1] if irr_labels is None
              else np.asarray(irr_labels))
    pos = {int(v): i for i, v in enumerate(labels)}
    take = np.array([pos[int(v)] for v in irr], dtype=np.int32)
    # The conjugation predicate follows ``trs_reference`` — see the
    # docstring.  Neither branch is a default the other can be folded
    # into: they disagree on real decks.
    if trs_reference == "star_row":
        _, conj = _star_conj_flags(irr, sidx, n_sym_spatial)
    elif trs_reference == "ibz_slab":
        conj = np.asarray(sidx) >= int(n_sym_spatial)
    else:
        raise ValueError(
            "star_broadcast: trs_reference must be 'star_row' (A_irr came "
            "from star_select, rows are full-BZ) or 'ibz_slab' (A_irr is "
            f"the untransformed IBZ slab); got {trs_reference!r}.")
    if trs_rule not in ("conj", "transpose"):
        raise ValueError(
            "star_broadcast: trs_rule must be 'conj' or 'transpose'; "
            f"got {trs_rule!r}.")
    if rows is not None:
        rows = np.asarray(rows, dtype=np.int64)
        take, conj = take[rows], np.asarray(conj)[rows]
    return _broadcast_rows(A_irr, take, conj,
                           transpose=(trs_rule == "transpose"))


# ─────────────────────────────────────────────────────────────────────────
# THE TWO NAMED UNFOLDS.  Two operations, ONE backend.
# ─────────────────────────────────────────────────────────────────────────
# There are two different IBZs in this tree and they are not the same size
# (docs/architecture/symmetry_register.md, "THERE ARE TWO DIFFERENT IBZs"):
#
#   file wedge  — ``wfn.kpoints``, length ``sym.nk_red``, addressed by
#                 ``kirr_fullids``.  What every .dat output is indexed by
#                 and what BerkeleyGW means by the IBZ.
#   star wedge  — what :func:`star_select` keeps, one row per orbit.
#
# MEASURED: they coincide on ``si_cohsex_debug`` (8 = 8) and diverge on
# ``cohsex_debug`` (4 vs 3) and ``gnppm_debug`` (9 vs 5).  A single
# ``unfold_ibz_to_full_bz`` would therefore be correct on the deck most
# gates run and silently wrong on the others — so there are two names, and
# the call site says which without the reader needing to know what
# ``trs_reference`` means.
#
# They are thin wrappers over ONE backend (:func:`star_broadcast`), which
# is what keeps a future spinor-rotation or bispinor upgrade a one-place
# change.  Resist making this four: a THIRD unfold means the
# parameterisation is wrong, not that another name is needed.

def star_tables_of(sym):
    """``(irr_idx_k, sym_idx_k, n_sym_spatial)`` off a live ``SymMaps``; see docs/architecture/symmetry_register.md."""
    return (np.asarray(sym.irr_idx_k, dtype=np.int32),
            np.asarray(sym.sym_idx_k, dtype=np.int32),
            int(np.asarray(sym.sym_mats_k).shape[0]) // 2)


#: The private spelling this function had while it was unfold-only.  Kept
#: as an alias so the in-module call sites below read unchanged.
_star_tables_of = star_tables_of


def star_wedge_rows(sym):
    """``(wfn_rows, irr_idx_wedge)`` for a slab computed on the star wedge; see docs/architecture/symmetry_register.md."""
    star = KStarMap(*star_tables_of(sym))
    return star.labels.astype(np.int32), star.take


def star_wedge_tables(sym):
    """``(irr_idx_wedge, sym_idx_k, n_sym_spatial)``: the unfold tables of a star-wedge slab; see docs/architecture/symmetry_register.md."""
    irr, sidx, nss = star_tables_of(sym)
    return KStarMap(irr, sidx, nss).take, sidx, nss


def unfold_file_wedge_to_full_bz(sym, data, *, rows=None):
    """FILE wedge → full BZ (``rows``: only those full-BZ rows); see docs/architecture/symmetry_register.md."""
    irr, sidx, nss = _star_tables_of(sym)
    n_rows = int(np.shape(data)[0])
    if n_rows != int(sym.nk_red):
        raise ValueError(
            f"unfold_file_wedge_to_full_bz: operand has {n_rows} rows but "
            f"the FILE wedge is sym.nk_red = {int(sym.nk_red)}.  A "
            f"{len(set(int(v) for v in irr))}-row operand is the STAR "
            f"wedge — call unfold_star_wedge_to_full_bz for that one; the "
            f"two are different functions wherever the two wedges differ.")
    return star_broadcast(data, irr, sidx, nss,
                          irr_labels=np.arange(n_rows, dtype=np.int32),
                          trs_reference="ibz_slab", rows=rows)


def unfold_file_wedge_band_operator(sym, data, *, trs_rule):
    """FILE wedge → full BZ for the band matrix of a k-diagonal OPERATOR; see docs/architecture/symmetry_register.md."""
    irr, sidx, nss = _star_tables_of(sym)
    n_rows = int(np.shape(data)[0])
    if n_rows != int(sym.nk_red):
        raise ValueError(
            f"unfold_file_wedge_band_operator: operand has {n_rows} rows "
            f"but the FILE wedge is sym.nk_red = {int(sym.nk_red)}.")
    return star_broadcast(data, irr, sidx, nss,
                          irr_labels=np.arange(n_rows, dtype=np.int32),
                          trs_reference="ibz_slab", trs_rule=trs_rule)


def unfold_file_wedge_polar_matrix(sym, data, *, component_axis=-3,
                                   time_odd=True, rows=None):
    """FILE-wedge polar band matrix → full BZ, on the input's backend; ``time_odd=False`` for a time-even vector (position); ``rows`` returns only those full-BZ rows; see docs/architecture/symmetry_register.md."""
    return unfold_vector(
        sym,
        data,
        wedge="file",
        axial=False,
        time_odd=bool(time_odd),
        component_axis=component_axis,
        rows=rows,
    )


def reduce_full_bz_to_file_wedge(sym, data):
    """full BZ → FILE wedge; see docs/architecture/symmetry_register.md."""
    rows = np.asarray(sym.kirr_fullids, dtype=np.int32)
    return _take_rows(data, rows)


def unfold_star_wedge_to_full_bz(sym, data, *, rows=None):
    """STAR wedge → full BZ (``rows``: only those full-BZ rows); see docs/architecture/symmetry_register.md."""
    irr, sidx, nss = _star_tables_of(sym)
    return star_broadcast(data, irr, sidx, nss, trs_reference="star_row",
                          rows=rows)


# ─────────────────────────────────────────────────────────────────────────
# Canonical flat-IBZ primitives: band gauge sewing, vector/tensor unfolds,
# and little-group k-orbit partitioning.
# ─────────────────────────────────────────────────────────────────────────

class BandGaugeSewing(NamedTuple):
    """Sparse multiplet-block band-gauge sewing table across full-BZ k-points.

    For canonical ``WfnLoader`` gauges (``is_identity=True``), ``diag_phases``
    and ``blocks_by_k`` are ``None`` and :func:`apply_band_gauge` is an O(1)
    identity fast-path.  For non-canonical gauges or stabilizer cosets,
    ``diag_phases`` carries 1x1 phase factors ``(n_k, n_bands)`` and
    ``blocks_by_k`` stores only degenerate multiplet blocks ``(lo, hi, U)``
    with ``hi - lo >= 2`` that differ from identity.
    """

    is_identity: bool
    n_k: int
    n_bands: int
    deg_tol: float
    multiplet_slices: tuple
    diag_phases: np.ndarray | None
    blocks_by_k: tuple | None

    def to_dense(self, rows=None) -> np.ndarray:
        """Materialize ``(n_sel, n_bands, n_bands)`` complex128 sewing matrices."""
        sel = (np.arange(self.n_k, dtype=np.int64) if rows is None
               else np.asarray(rows, dtype=np.int64).reshape(-1))
        n_sel = int(sel.size)
        nb = int(self.n_bands)
        eye = np.eye(nb, dtype=np.complex128)
        out = np.broadcast_to(eye, (n_sel, nb, nb)).copy()
        if self.is_identity:
            return out
        if self.diag_phases is not None:
            diag_idx = np.arange(nb)
            out[:, diag_idx, diag_idx] = self.diag_phases[sel]
        if self.blocks_by_k is not None:
            for pos, k in enumerate(sel):
                for lo, hi, blk in self.blocks_by_k[int(k)]:
                    out[pos, lo:hi, lo:hi] = blk
        return out


def _energy_multiplet_slices(energies_1d: np.ndarray, deg_tol: float) -> tuple[tuple[int, int], ...]:
    """Partition band indices ``0..nb-1`` into contiguous energy multiplets."""
    e = np.asarray(energies_1d, dtype=np.float64).reshape(-1)
    nb = int(e.size)
    if nb == 0:
        return ()
    slices: list[tuple[int, int]] = []
    lo = 0
    for b in range(1, nb):
        if abs(float(e[b]) - float(e[b - 1])) > deg_tol:
            slices.append((lo, b))
            lo = b
    slices.append((lo, nb))
    return tuple(slices)


def _polar_unitary(block: np.ndarray) -> np.ndarray:
    """Nearest unitary matrix to ``block`` via SVD polar factor."""
    u, _, vh = np.linalg.svd(np.asarray(block, dtype=np.complex128), full_matrices=False)
    return u @ vh


def band_gauge_sewing(
    energies_wedge,
    psi_ibz=None,
    *,
    sym,
    is_canonical_wfn: bool = True,
    deg_tol: float = 1.0e-5,
) -> BandGaugeSewing:
    """Build a sparse multiplet-block band-gauge sewing table.

    Parameters
    ----------
    energies_wedge : array-like, shape (n_k_wedge, n_bands) or (n_k_tot, n_bands)
        Band eigenvalues on the star wedge, file wedge, or full BZ (in Ry/eV
        consistent with ``deg_tol``).
    psi_ibz : array-like or callable, optional
        When ``is_canonical_wfn=False`` (or when explicitly supplied), either:
        - ``(nk_tot, nb, nb)`` (or ``(n_wedge, nb, nb)``) gauge matrices
          projected onto energy multiplets and polar-orthonormalized;
        - real-space FFT wavefunctions ``(nk_tot, nb, ns, nx, ny, nz)`` or
          ``(nk_tot, nb, nx, ny, nz)`` used to compute exact multiplet overlaps
          ``B_g(kbar)_{mn} = <psi_{m,k} | U_g | psi_{n,kbar}>``; or
        - a callable ``fn(k_full, k_parent_full, sym_row, (lo, hi)) -> (d, d)``
          returning the sewing block for one multiplet slice.
    sym : SymMaps
        Crystal symmetry table.
    is_canonical_wfn : bool, default=True
        When True and ``psi_ibz is None``, returns the O(1) identity sewing
        fast-path valid for ``WfnLoader``'s canonical unfolded gauge.
    deg_tol : float, default=1.0e-5
        Adjacent-band energy threshold defining degenerate multiplets.

    Returns
    -------
    BandGaugeSewing
        Sparse multiplet-block sewing table consumed by :func:`apply_band_gauge`
        and :func:`unfold_vector`.
    """
    e_arr = np.asarray(energies_wedge, dtype=np.float64)
    if e_arr.ndim != 2:
        raise ValueError(
            f"band_gauge_sewing: energies_wedge must be 2-D (n_k, n_bands); got {e_arr.shape}."
        )
    nk_tot = int(sym.nk_tot)
    nk_red = int(sym.nk_red)
    irr, sidx, nss = _star_tables_of(sym)
    star_rows, star_labels = _star_row_order(irr)
    n_stars = int(star_labels.size)
    n_ek, nb = int(e_arr.shape[0]), int(e_arr.shape[1])
    if n_ek == nk_tot:
        e_full = e_arr
    elif n_ek == n_stars and (n_stars != nk_red or n_ek == n_stars):
        pos = {int(v): i for i, v in enumerate(star_labels)}
        take = np.array([pos[int(v)] for v in irr], dtype=np.int32)
        e_full = e_arr[take]
    elif n_ek == nk_red:
        e_full = e_arr[irr]
    else:
        raise ValueError(
            f"band_gauge_sewing: energies_wedge leading axis {n_ek} does not match "
            f"nk_tot={nk_tot}, star wedge={n_stars}, or file wedge nk_red={nk_red}."
        )

    tol = float(deg_tol)
    if tol < 0.0 or not np.isfinite(tol):
        raise ValueError(f"band_gauge_sewing: deg_tol must be finite and >= 0; got {deg_tol!r}.")
    # Build per-k multiplet slices once per unique wedge row, then broadcast by index.
    mult_by_k = tuple(_energy_multiplet_slices(e_full[k], tol) for k in range(nk_tot))

    if is_canonical_wfn and psi_ibz is None:
        return BandGaugeSewing(
            is_identity=True,
            n_k=nk_tot,
            n_bands=nb,
            deg_tol=tol,
            multiplet_slices=mult_by_k,
            diag_phases=None,
            blocks_by_k=None,
        )

    if psi_ibz is None:
        raise ValueError(
            "band_gauge_sewing: is_canonical_wfn=False requires psi_ibz "
            "(gauge matrices, real-space wavefunctions, or overlap callable)."
        )

    kirr_full = np.asarray(sym.kirr_fullids, dtype=np.int32)
    diag_phases = np.ones((nk_tot, nb), dtype=np.complex128)
    blocks_by_k_list: list[tuple[tuple[int, int, np.ndarray], ...]] = []
    id_tol = 1.0e-13
    all_identity = True

    if callable(psi_ibz):
        for k in range(nk_tot):
            k_parent_full = int(kirr_full[int(irr[k])])
            g_row = int(sidx[k])
            k_blocks: list[tuple[int, int, np.ndarray]] = []
            for lo, hi in mult_by_k[k]:
                d = hi - lo
                raw_blk = np.asarray(psi_ibz(k, k_parent_full, g_row, (lo, hi)),
                                     dtype=np.complex128)
                if raw_blk.shape != (d, d):
                    raise ValueError(
                        f"band_gauge_sewing: callable returned shape {raw_blk.shape} "
                        f"for multiplet ({lo}, {hi}) at k={k}; expected ({d}, {d})."
                    )
                u_blk = _polar_unitary(raw_blk)
                if d == 1:
                    ph = u_blk[0, 0]
                    diag_phases[k, lo] = ph
                    if abs(ph - 1.0) > id_tol:
                        all_identity = False
                else:
                    if float(np.max(np.abs(u_blk - np.eye(d)))) > id_tol:
                        k_blocks.append((lo, hi, u_blk))
                        all_identity = False
            blocks_by_k_list.append(tuple(k_blocks))
    else:
        arr = np.asarray(psi_ibz)
        if arr.ndim == 3 and arr.shape[1:] == (nb, nb):
            if arr.shape[0] == nk_tot:
                G_full = arr.astype(np.complex128, copy=False)
            elif arr.shape[0] == n_stars:
                G_full = np.asarray(unfold_star_wedge_to_full_bz(sym, arr), dtype=np.complex128)
            elif arr.shape[0] == nk_red:
                G_full = np.asarray(unfold_file_wedge_to_full_bz(sym, arr), dtype=np.complex128)
            else:
                raise ValueError(
                    f"band_gauge_sewing: gauge array leading axis {arr.shape[0]} "
                    f"does not match nk_tot={nk_tot}, star wedge={n_stars}, or nk_red={nk_red}."
                )
            for k in range(nk_tot):
                k_blocks = []
                for lo, hi in mult_by_k[k]:
                    d = hi - lo
                    u_blk = _polar_unitary(G_full[k, lo:hi, lo:hi])
                    if d == 1:
                        ph = u_blk[0, 0]
                        diag_phases[k, lo] = ph
                        if abs(ph - 1.0) > id_tol:
                            all_identity = False
                    else:
                        if float(np.max(np.abs(u_blk - np.eye(d)))) > id_tol:
                            k_blocks.append((lo, hi, u_blk))
                            all_identity = False
                blocks_by_k_list.append(tuple(k_blocks))
        elif arr.ndim in (5, 6) and arr.shape[0] == nk_tot and arr.shape[1] == nb:
            # Real-space FFT wavefunctions: (nk_tot, nb, [ns,] nx, ny, nz).
            if arr.ndim == 5:
                psi_r = arr[:, :, None, :, :, :].astype(np.complex128, copy=False)
            else:
                psi_r = arr.astype(np.complex128, copy=False)
            ns = int(psi_r.shape[2])
            grid = tuple(int(v) for v in psi_r.shape[3:6])
            n_rtot = int(np.prod(grid))
            psi_flat = psi_r.reshape(nk_tot, nb, ns, n_rtot)
            used_rows = np.unique(sidx)
            pullbacks = sym.fft_grid_pullback(used_rows, grid)
            pb_map = {int(r): pullbacks[i] for i, r in enumerate(used_rows)}
            spin_mats = sym.spinor_action(used_rows, nspinor=ns)
            sp_map = {int(r): np.asarray(spin_mats[i], dtype=np.complex128)
                      for i, r in enumerate(used_rows)}
            # Precompute flat fractional coordinates only if any k has nonzero umklapp G0.
            kpts_full = np.asarray(sym.unfolded_kpts, dtype=np.float64)
            S_all = np.asarray(sym.sym_mats_k, dtype=np.int64)
            r_frac_flat = None
            for k in range(nk_tot):
                k_par = int(kirr_full[int(irr[k])])
                g_row = int(sidx[k])
                is_anti = g_row >= nss
                pb = pb_map[g_row]
                U_s = sp_map[g_row]
                g0 = np.rint(kpts_full[k] - S_all[g_row] @ kpts_full[k_par]).astype(np.int64)
                umk_ph = None
                if np.any(g0 != 0):
                    if r_frac_flat is None:
                        ix, iy, iz = np.meshgrid(
                            np.arange(grid[0]) / float(grid[0]),
                            np.arange(grid[1]) / float(grid[1]),
                            np.arange(grid[2]) / float(grid[2]),
                            indexing="ij",
                        )
                        r_frac_flat = np.stack(
                            [ix.ravel(), iy.ravel(), iz.ravel()], axis=1
                        )
                    umk_ph = np.exp(-2j * np.pi * (r_frac_flat @ g0.astype(np.float64)))
                k_blocks = []
                for lo, hi in mult_by_k[k]:
                    d = hi - lo
                    src = psi_flat[k_par, lo:hi][:, :, pb]  # (d, ns, n_rtot)
                    if is_anti:
                        src = np.conj(src)
                    if umk_ph is not None:
                        src = src * umk_ph[None, None, :]
                    # Spinor rotate on axis 1
                    src_rot = np.moveaxis(
                        apply_spinor_rotation(U_s, np.moveaxis(src, 1, -1)), -1, 1)
                    dst = psi_flat[k, lo:hi]  # (d, ns, n_rtot)
                    ov = np.einsum("msr,nsr->mn", np.conj(dst), src_rot)
                    u_blk = _polar_unitary(ov)
                    if d == 1:
                        ph = u_blk[0, 0]
                        diag_phases[k, lo] = ph
                        if abs(ph - 1.0) > id_tol:
                            all_identity = False
                    else:
                        if float(np.max(np.abs(u_blk - np.eye(d)))) > id_tol:
                            k_blocks.append((lo, hi, u_blk))
                            all_identity = False
                blocks_by_k_list.append(tuple(k_blocks))
        else:
            raise ValueError(
                "band_gauge_sewing: unsupported psi_ibz shape "
                f"{arr.shape}; expected (n_k, {nb}, {nb}), "
                f"({nk_tot}, {nb}, [ns,] nx, ny, nz), or a callable."
            )

    if all_identity:
        return BandGaugeSewing(
            is_identity=True,
            n_k=nk_tot,
            n_bands=nb,
            deg_tol=tol,
            multiplet_slices=mult_by_k,
            diag_phases=None,
            blocks_by_k=None,
        )
    return BandGaugeSewing(
        is_identity=False,
        n_k=nk_tot,
        n_bands=nb,
        deg_tol=tol,
        multiplet_slices=mult_by_k,
        diag_phases=diag_phases,
        blocks_by_k=tuple(blocks_by_k_list),
    )


def _is_identity_gauge(gauge) -> bool:
    return gauge is None or (isinstance(gauge, BandGaugeSewing) and gauge.is_identity)


def _apply_sparse_gauge_np(mat: np.ndarray, gauge: BandGaugeSewing, *,
                           side: str, sel: np.ndarray) -> np.ndarray:
    """Apply sparse ``BandGaugeSewing`` on left (``G @ M``) or right (``M @ G^H``) in NumPy."""
    out = np.array(mat, dtype=np.result_type(mat.dtype, np.complex128), copy=True)
    if gauge.diag_phases is not None:
        ph = gauge.diag_phases[sel]  # (n_sel, nb)
        if side == "left":
            bshape = (ph.shape[0],) + (1,) * (out.ndim - 3) + (ph.shape[1], 1)
            out *= ph.reshape(bshape)
        else:
            bshape = (ph.shape[0],) + (1,) * (out.ndim - 3) + (1, ph.shape[1])
            out *= np.conj(ph).reshape(bshape)
    if gauge.blocks_by_k is not None:
        for pos, k in enumerate(sel):
            blks = gauge.blocks_by_k[int(k)]
            if not blks:
                continue
            for lo, hi, u_blk in blks:
                if side == "left":
                    # Restore pre-phase slice when diag_phases was identity on this block
                    out[pos, ..., lo:hi, :] = np.einsum(
                        "ij,...jb->...ib", u_blk, mat[pos, ..., lo:hi, :])
                else:
                    out[pos, ..., :, lo:hi] = np.einsum(
                        "...aj,ij->...ai", out[pos, ..., :, lo:hi], np.conj(u_blk))
    return out


def apply_band_gauge(matrix, gauge_left, gauge_right=None, *, rows=None):
    """Apply band-gauge sewing ``G_left @ matrix @ G_right^dagger`` on trailing band axes.

    When both ``gauge_left`` and ``gauge_right`` are ``None`` or canonical
    identity :class:`BandGaugeSewing` tables, returns ``matrix`` directly in
    O(1) time with zero copies and zero FLOPs.
    """
    right = gauge_left if gauge_right is None else gauge_right
    if _is_identity_gauge(gauge_left) and _is_identity_gauge(right):
        return matrix

    is_jax = (isinstance(matrix, (jax.Array, jax.core.Tracer))
              or isinstance(gauge_left, (jax.Array, jax.core.Tracer))
              or isinstance(right, (jax.Array, jax.core.Tracer)))
    xp = jnp if is_jax else np
    out = xp.asarray(matrix)
    if out.ndim < 2:
        raise ValueError(
            f"apply_band_gauge: matrix must have >= 2 trailing band axes; got shape {out.shape}."
        )
    nk_out = int(out.shape[0]) if out.ndim >= 3 else 1
    sel = (np.arange(nk_out, dtype=np.int64) if rows is None
           else np.asarray(rows, dtype=np.int64).reshape(-1))

    if not is_jax and isinstance(gauge_left, BandGaugeSewing) and isinstance(right, BandGaugeSewing):
        squeeze_0 = out.ndim == 2
        cur = out[None, :, :] if squeeze_0 else out
        if not gauge_left.is_identity:
            cur = _apply_sparse_gauge_np(cur, gauge_left, side="left", sel=sel)
        if not right.is_identity:
            cur = _apply_sparse_gauge_np(cur, right, side="right", sel=sel)
        return cur[0] if squeeze_0 else cur

    def _resolve_dense(g):
        if _is_identity_gauge(g):
            return None
        if isinstance(g, BandGaugeSewing):
            g_arr = xp.asarray(g.to_dense(rows=sel))
        else:
            g_arr = xp.asarray(g)
            if rows is not None and g_arr.ndim >= 3 and g_arr.shape[0] != sel.size:
                g_arr = g_arr[sel]
        if g_arr.ndim == 2:
            return g_arr.reshape((1,) * (out.ndim - 2) + g_arr.shape)
        if g_arr.ndim == 3:
            return g_arr.reshape((g_arr.shape[0],) + (1,) * (out.ndim - 3) + g_arr.shape[1:])
        return g_arr

    gl = _resolve_dense(gauge_left)
    gr = _resolve_dense(right)
    if gl is not None:
        out = gl @ out
    if gr is not None:
        out = out @ xp.swapaxes(xp.conj(gr), -1, -2)
    return out


def _unfold_wedge_and_sym_actions(sym, data_wedge, *, wedge: str, rows=None):
    """Unfold the k-axis from ``'star'`` or ``'file'`` wedge and return full-BZ metadata.

    Returns ``(out, sym_rows, ref_rows, trs_rel)`` where ``ref_rows`` is ``None``
    for the file wedge and the per-k star reference full-BZ row for the star wedge.
    """
    if wedge not in ("star", "file"):
        raise ValueError(
            f"wedge must be 'star' or 'file'; got {wedge!r}."
        )
    irr, sidx, nss = _star_tables_of(sym)
    nk_tot = int(sym.nk_tot)
    if sidx.shape != (nk_tot,):
        raise ValueError(
            f"sym.sym_idx_k must have shape ({nk_tot},); got {sidx.shape}."
        )
    if wedge == "file":
        out = unfold_file_wedge_to_full_bz(sym, data_wedge, rows=rows)
        ref_rows = None
        trs_rel = (sidx >= nss)
    else:
        n_rows = int(np.shape(data_wedge)[0])
        star_rows, star_labels = _star_row_order(irr)
        if n_rows != int(star_labels.size):
            raise ValueError(
                f"unfold with wedge='star': operand has {n_rows} rows but "
                f"the STAR wedge has {int(star_labels.size)} orbits "
                f"(file wedge sym.nk_red={int(sym.nk_red)})."
            )
        out = unfold_star_wedge_to_full_bz(sym, data_wedge, rows=rows)
        ref_rows, trs_rel = _star_conj_flags(irr, sidx, nss)
    return out, sidx, ref_rows, np.asarray(trs_rel, dtype=bool)


def _relative_cartesian_rotations(sym, sym_rows, ref_rows, *, axial: bool,
                                  time_odd: bool, rows=None) -> np.ndarray:
    """Per-full-k forward 3x3 Cartesian rotation relative to the wedge reference."""
    rot = np.asarray(
        sym.cartesian_action(sym_rows, axial=bool(axial), time_odd=bool(time_odd)),
        dtype=np.float64,
    )
    if rot.ndim != 3 or rot.shape[1:] != (3, 3) or rot.shape[0] != sym_rows.shape[0]:
        raise ValueError(
            f"invalid Cartesian action table shape {rot.shape} for sym_rows {sym_rows.shape}."
        )
    if ref_rows is not None:
        # For a star wedge, V[ref] = R(s_ref) C_{s_ref}(V_ibz), so
        # V[k] = (R(s_k) R(s_ref)^T) C_{s_k XOR s_ref}(V[ref]).
        rot_ref = rot[ref_rows]
        rot = np.einsum("kij,klj->kil", rot, rot_ref)
    if rows is not None:
        rot = rot[np.asarray(rows, dtype=np.int64)]
    return rot


def _contract_cartesian_axis(arr, rot: np.ndarray, axis: int):
    """Apply ``rot[k, out, in]`` along ``axis`` (> 0) on NumPy or JAX backend."""
    is_jax = isinstance(arr, (jax.Array, jax.core.Tracer))
    xp = jnp if is_jax else np
    x = xp.asarray(arr)
    ax = int(axis)
    if ax < 0:
        ax += x.ndim
    if ax <= 0 or ax >= x.ndim:
        raise ValueError(
            f"component axis {axis} resolves to {ax}, which must be in [1, {x.ndim})."
        )
    if int(x.shape[ax]) != 3:
        raise ValueError(
            f"Cartesian component axis {axis} (resolved {ax}) must have extent 3; "
            f"got shape {x.shape}."
        )
    R = xp.asarray(rot, dtype=xp.result_type(x.dtype, xp.float64))
    moved = xp.moveaxis(x, ax, 1)
    # Leading axis 0 is k; axis 1 is the 3-component slot; remaining axes pass through untouched.
    contracted = xp.einsum("koi,ki...->ko...", R, moved)
    return xp.moveaxis(contracted, 1, ax)


def unfold_vector(
    sym,
    data_wedge,
    *,
    wedge: str = "star",
    axial: bool = False,
    time_odd: bool = True,
    component_axis: int = -3,
    rows=None,
    band_gauge=None,
):
    """Unfold a Cartesian vector (polar or axial, time-even or time-odd) from IBZ to full BZ.

    Works on both ``"star"`` (``n_orbits`` rows) and ``"file"`` (``sym.nk_red``
    rows) wedges, on NumPy or JAX (preserving sharding), and for any tensor
    shape with leading k-axis 0 and a 3-component Cartesian axis ``component_axis``
    (e.g. ``(nk, 3, nb, nb)`` band matrices with ``component_axis=-3``, or
    ``(nk, 3)`` / ``(nk, nb, 3)`` vectors with ``component_axis=-1``).

    For operation ``s`` with spatial rotation ``R_fwd(s)`` and antiunitary bit
    ``theta_s``:

    .. math::
        V(s k) = (-1)^{\\text{time\\_odd}\\,\\theta_s}
                 (\\det R_{\\text{fwd}})^{\\text{axial}}
                 R_{\\text{fwd}}(s)\\, \\mathcal{C}_s(V(k)),

    with relative rotations ``R(s_k) R(s_ref)^T`` and ``theta_k XOR theta_ref``
    automatically applied on the ``"star"`` wedge when a star's reference row
    is non-identity.  Optional ``band_gauge`` applies endpoint band sewing via
    :func:`apply_band_gauge`.
    """
    out, sidx, ref_rows, _ = _unfold_wedge_and_sym_actions(
        sym, data_wedge, wedge=wedge, rows=rows)
    rotations = _relative_cartesian_rotations(
        sym, sidx, ref_rows, axial=bool(axial), time_odd=bool(time_odd), rows=rows)
    if band_gauge is not None:
        out = apply_band_gauge(out, band_gauge, rows=rows)
    # Delegate to apply_band_matrix_symmetry when operating on band-matrix layouts
    # (ndim >= 3 and component_axis before the two trailing band axes) for exact
    # compatibility with unfold_file_wedge_polar_matrix; otherwise contract directly.
    ndim = int(np.ndim(out))
    ax = int(component_axis)
    if ax < 0:
        ax += ndim
    if ndim >= 3 and 0 < ax < ndim - 2:
        return apply_band_matrix_symmetry(
            out, component_mix=rotations, component_axis=ax)
    return _contract_cartesian_axis(out, rotations, ax)


def unfold_tensor(
    sym,
    data_wedge,
    *,
    rank: int = 2,
    axial=(False, False),
    time_odd: bool = False,
    component_axes=(-4, -3),
    wedge: str = "star",
    rows=None,
    band_gauge=None,
):
    """Unfold a rank-``r`` Cartesian tensor from ``"star"`` or ``"file"`` wedge to full BZ.

    Applies the exact rank-``r`` space-time tensor transformation:

    .. math::
        T_{a_1 \\dots a_r}(s k)
        = (-1)^{\\text{time\\_odd}\\,\\theta_s}
          \\prod_{m=1}^{r} (\\det R_{\\text{fwd}})^{\\text{axial}_m}
                           R_{\\text{fwd}, a_m b_m}(s)\\,
          \\mathcal{C}_s\\big(T_{b_1 \\dots b_r}(k)\\big),

    applying the global time-reversal parity ``(-1)^(time_odd * theta)`` once
    (never cancelling on even-rank tensors) and contracting each Cartesian axis
    sequentially via pairwise einsums (no high-arity einsums).
    """
    r = int(rank)
    if r < 1:
        raise ValueError(f"unfold_tensor: rank must be >= 1; got {rank!r}.")
    if isinstance(axial, (bool, np.bool_)):
        axial_flags = (bool(axial),) * r
    else:
        axial_flags = tuple(bool(v) for v in axial)
        if len(axial_flags) != r:
            raise ValueError(
                f"unfold_tensor: axial length {len(axial_flags)} must equal rank={r}."
            )
    if isinstance(component_axes, (int, np.integer)):
        axes_raw = (int(component_axes),)
    else:
        axes_raw = tuple(int(a) for a in component_axes)
    if len(axes_raw) != r:
        raise ValueError(
            f"unfold_tensor: component_axes length {len(axes_raw)} must equal rank={r}."
        )

    out, sidx, ref_rows, trs_rel = _unfold_wedge_and_sym_actions(
        sym, data_wedge, wedge=wedge, rows=rows)
    if band_gauge is not None:
        out = apply_band_gauge(out, band_gauge, rows=rows)

    ndim = int(np.ndim(out))
    norm_axes = tuple(a + ndim if a < 0 else a for a in axes_raw)
    if len(set(norm_axes)) != r:
        raise ValueError(
            f"unfold_tensor: component_axes {axes_raw} (resolved {norm_axes}) must be distinct."
        )
    for raw_a, ax in zip(axes_raw, norm_axes):
        if ax <= 0 or ax >= ndim:
            raise ValueError(
                f"unfold_tensor: component axis {raw_a} (resolved {ax}) must be in [1, {ndim})."
            )
        if int(np.shape(out)[ax]) != 3:
            raise ValueError(
                f"unfold_tensor: axis {raw_a} (resolved {ax}) must have extent 3; "
                f"got shape {np.shape(out)}."
            )

    R_polar = _relative_cartesian_rotations(
        sym, sidx, ref_rows, axial=False, time_odd=False, rows=rows)
    R_axial = (
        _relative_cartesian_rotations(
            sym, sidx, ref_rows, axial=True, time_odd=False, rows=rows)
        if any(axial_flags) else None
    )
    trs_sel = trs_rel[np.asarray(rows, dtype=np.int64)] if rows is not None else trs_rel
    t_sign = np.where(trs_sel, -1.0, 1.0)[:, None, None] if bool(time_odd) else None

    cur = out
    for slot, (ax, is_ax) in enumerate(zip(norm_axes, axial_flags)):
        R_slot = R_axial if is_ax else R_polar
        if slot == 0 and t_sign is not None:
            R_slot = R_slot * t_sign
        cur = _contract_cartesian_axis(cur, R_slot, ax)
    return cur


class LittleGroupKOrbits(NamedTuple):
    """Partition of the full-BZ k-grid into disjoint orbits under the little group ``G_q``.

    ``G_q = {g in active_rows : S_g q == q (mod Z^3)}`` (with ``S_g = sym.sym_mats_k[g]``
    already including ``-S`` for antiunitary rows).

    Fields
    ------
    q_full_idx : int
        Full-BZ index of ``q`` in ``sym.kvecs_asints``.
    lg_sym_idx : (lg_size,) int32
        Canonical symmetry row indices (indexing ``sym.sym_mats_k``) in ``G_q``.
    rep_k : (n_orbits,) int32
        Full-BZ k-index of each disjoint ``G_q``-orbit representative.
    k_to_orb : (nk_tot,) int32
        Orbit index in ``[0, n_orbits)`` for every full-BZ ``k``.
    k_to_lg_op : (nk_tot,) int32
        Canonical symmetry row ``g`` in ``lg_sym_idx`` such that
        ``S_g k_rep == k (mod Z^3)``, with the identity row at each representative.
    orb_weights : (n_orbits,) int32
        Multiplicity (number of full-BZ k-points) of each orbit; sums to ``nk_tot``.
    n_orbits : int
        Total number of disjoint ``G_q``-orbits.
    lg_size : int
        Order ``|G_q|`` of the little group.
    """

    q_full_idx: int
    lg_sym_idx: np.ndarray
    rep_k: np.ndarray
    k_to_orb: np.ndarray
    k_to_lg_op: np.ndarray
    orb_weights: np.ndarray
    n_orbits: int
    lg_size: int


def little_group_k_orbits(sym, q_full_idx: int, *, active_rows=None) -> LittleGroupKOrbits:
    """Partition full-BZ k-points into disjoint orbits under ``G_q = {g : S_g q == q (mod Z^3)}``.

    Supports both unshifted and shifted uniform k-grids, and both unitary and
    antiunitary little-group elements authorized by ``active_rows`` (defaulting
    to ``sym.active_symmetry_rows``).
    """
    q_idx = int(q_full_idx)
    kvecs_int = np.asarray(sym.kvecs_asints, dtype=np.int64)
    kpts = np.asarray(sym.unfolded_kpts, dtype=np.float64)
    nk_tot = int(kpts.shape[0])
    if kvecs_int.ndim != 2 or kvecs_int.shape != (nk_tot, 3):
        raise ValueError(
            f"little_group_k_orbits: kvecs_asints shape {kvecs_int.shape} "
            f"disagrees with unfolded_kpts shape {kpts.shape}."
        )
    if q_idx < 0 or q_idx >= nk_tot:
        raise ValueError(
            f"little_group_k_orbits: q_full_idx={q_idx} outside [0, {nk_tot})."
        )

    if hasattr(sym, "_q_map_grid") and sym._q_map_grid is not None:
        grid = np.asarray(sym._q_map_grid, dtype=np.int64).reshape(3)
    else:
        grid = np.max(kvecs_int, axis=0) + 1
    if grid.shape != (3,) or np.any(grid <= 0) or int(np.prod(grid)) != nk_tot:
        raise ValueError(
            f"little_group_k_orbits: invalid kgrid {grid.tolist()} for nk_tot={nk_tot}."
        )

    mats = np.asarray(sym.sym_mats_k, dtype=np.int64)
    if mats.ndim != 3 or mats.shape[1:] != (3, 3):
        raise ValueError(
            f"little_group_k_orbits: sym_mats_k must have shape (n_sym, 3, 3); got {mats.shape}."
        )
    n_sym = int(mats.shape[0])
    n_spatial = n_sym // 2 if n_sym % 2 == 0 else n_sym

    if active_rows is None:
        raw_active = getattr(sym, "active_symmetry_rows", np.arange(n_sym, dtype=np.int32))
    else:
        raw_active = active_rows
    act = np.asarray(raw_active, dtype=np.int64).reshape(-1)
    if (act.size == 0 or np.unique(act).size != act.size
            or np.any(act < 0) or np.any(act >= n_sym)):
        raise ValueError(
            f"little_group_k_orbits: active_rows must be a nonempty unique subset "
            f"of [0, {n_sym}); got {act.tolist()}."
        )

    # Exact integer common-denominator stabilizer test: S_g q == q (mod Z^3).
    denom = int(np.lcm.reduce(grid))
    q_scaled = kvecs_int[q_idx] * (denom // grid)
    fixes_q = np.all((mats[act] @ q_scaled - q_scaled) % denom == 0, axis=1)
    lg_candidates = act[fixes_q]

    # Map S_g k -> full-BZ k-index (handles arbitrary shifted/unshifted grids).
    lookup = _integer_grid_lookup(kvecs_int, grid)
    shift_frac = np.mod(kpts[0] - kvecs_int[0].astype(np.float64) / grid, 1.0)
    # Check uniform shifted grid coordinates; fall back to quantized periodic keys if irregular.
    is_uniform = (
        lookup is not None
        and np.allclose(
            np.mod(kpts - (shift_frac[None, :] + kvecs_int / grid[None, :]), 1.0),
            np.round(np.mod(kpts - (shift_frac[None, :] + kvecs_int / grid[None, :]), 1.0)),
            atol=1.0e-6,
        )
    )
    if not is_uniform:
        key_scale = np.int64(100_000_000)
        k_keys = np.mod(np.rint(np.mod(kpts, 1.0) * key_scale).astype(np.int64), key_scale)
        key_lookup = {tuple(int(v) for v in row): i for i, row in enumerate(k_keys)}

    valid_lg: list[int] = []
    lg_perms: list[np.ndarray] = []
    for g in lg_candidates:
        S = mats[int(g)]
        img = kpts @ S.T
        if is_uniform:
            raw_n = (img - shift_frac[None, :]) * grid[None, :]
            rnd_n = np.rint(raw_n)
            if float(np.max(np.abs(raw_n - rnd_n))) > 1.0e-6:
                continue
            n_mod = rnd_n.astype(np.int64) % grid[None, :]
            flat = (n_mod[:, 0] * grid[1] + n_mod[:, 1]) * grid[2] + n_mod[:, 2]
            perm = lookup[flat]
        else:
            img_keys = np.mod(np.rint(np.mod(img, 1.0) * key_scale).astype(np.int64), key_scale)
            perm = np.fromiter(
                (key_lookup.get(tuple(int(v) for v in row), -1) for row in img_keys),
                dtype=np.int32, count=nk_tot,
            )
            if np.any(perm < 0):
                continue
        if np.unique(perm).size != nk_tot:
            continue
        valid_lg.append(int(g))
        lg_perms.append(perm.astype(np.int32))

    # Order little-group ops: spatial identity first, then remaining spatial, then antiunitary.
    eye3 = np.eye(3, dtype=np.int64)
    order = sorted(
        range(len(valid_lg)),
        key=lambda i: (
            0 if (valid_lg[i] < n_spatial and np.array_equal(mats[valid_lg[i]], eye3)) else 1,
            0 if valid_lg[i] < n_spatial else 1,
            valid_lg[i],
        ),
    )
    lg_sym_idx = np.asarray([valid_lg[i] for i in order], dtype=np.int32)
    perms_ordered = [lg_perms[i] for i in order]
    if lg_sym_idx.size == 0:
        raise ValueError(
            f"little_group_k_orbits: no active symmetry row in {act.tolist()} "
            f"preserves both q_full_idx={q_idx} and the k-grid."
        )

    k_to_orb = np.full(nk_tot, -1, dtype=np.int32)
    k_to_lg_op = np.full(nk_tot, -1, dtype=np.int32)
    rep_k_list: list[int] = []

    for k in range(nk_tot):
        if k_to_orb[k] >= 0:
            continue
        orb = len(rep_k_list)
        rep_k_list.append(k)
        for g, perm in zip(lg_sym_idx, perms_ordered):
            img_k = int(perm[k])
            if k_to_orb[img_k] < 0:
                k_to_orb[img_k] = orb
                k_to_lg_op[img_k] = int(g)
        if k_to_orb[k] < 0:
            # Guard in case identity row was excluded from active_rows
            k_to_orb[k] = orb
            k_to_lg_op[k] = int(lg_sym_idx[0])

    rep_k = np.asarray(rep_k_list, dtype=np.int32)
    n_orbits = int(rep_k.size)
    orb_weights = np.bincount(k_to_orb, minlength=n_orbits).astype(np.int32)
    return LittleGroupKOrbits(
        q_full_idx=q_idx,
        lg_sym_idx=lg_sym_idx,
        rep_k=rep_k,
        k_to_orb=k_to_orb,
        k_to_lg_op=k_to_lg_op,
        orb_weights=orb_weights,
        n_orbits=n_orbits,
        lg_size=int(lg_sym_idx.size),
    )


def star_spread(A_full, irr_idx_k, sym_idx_k, n_sym_spatial):
    """max residual of ``A_full`` against its own star, by the right rule; see docs/architecture/symmetry_register.md."""
    return _star_stats(A_full, *_spread_tables(
        irr_idx_k, sym_idx_k, n_sym_spatial))[0]


class KStarMap:
    """IBZ ⇄ full BZ for BAND-INDEX quantities; see docs/architecture/symmetry_register.md."""

    __slots__ = ("irr_idx", "sym_idx", "n_sym_spatial", "labels",
                 "_rows", "_take", "_conj_bcast", "_members", "_refs",
                 "_conj")

    def __init__(self, irr_idx, sym_idx, n_sym_spatial, labels=None):
        self.irr_idx = np.asarray(irr_idx, dtype=np.int32)
        self.sym_idx = np.asarray(sym_idx, dtype=np.int32)
        self.n_sym_spatial = int(n_sym_spatial)
        if self.sym_idx.shape != self.irr_idx.shape:
            raise ValueError(
                f"KStarMap: irr_idx {self.irr_idx.shape} and sym_idx "
                f"{self.sym_idx.shape} must both be (n_k_full,)")
        self._rows, row_labels = _star_row_order(self.irr_idx)
        self.labels = (row_labels if labels is None
                       else np.asarray(labels, dtype=np.int32))
        pos = {int(v): i for i, v in enumerate(self.labels)}
        self._take = np.array([pos[int(v)] for v in self.irr_idx],
                              dtype=np.int32)
        # Broadcast conjugates RELATIVE to the star's kept row, so this
        # is not ``sym_idx >= n_sym_spatial`` — see ``_star_conj_flags``.
        _, self._conj_bcast = _star_conj_flags(
            self.irr_idx, self.sym_idx, self.n_sym_spatial)
        self._members, self._refs, self._conj = _spread_tables(
            self.irr_idx, self.sym_idx, self.n_sym_spatial)

    @classmethod
    def from_sym(cls, sym, n_sym_spatial) -> "KStarMap":
        """From a :class:`SymMaps` — ``irr_idx_k`` / ``sym_idx_k``."""
        return cls(sym.irr_idx_k, sym.sym_idx_k, n_sym_spatial)

    @classmethod
    def identity(cls, n_k) -> "KStarMap":
        """Every k its own star: ``select`` and ``broadcast`` are no-ops."""
        idx = np.arange(int(n_k), dtype=np.int32)
        return cls(idx, np.zeros(int(n_k), dtype=np.int32), 1, idx)

    @property
    def rows(self) -> np.ndarray:
        """``(n_k_irr,)`` int32: the first full-grid row of each star, in
        full-grid order (:func:`_star_row_order`) — what :meth:`select` keeps."""
        return self._rows

    @property
    def take(self) -> np.ndarray:
        """``(n_k_full,)`` int32: each full-grid k's position in :attr:`rows`,
        i.e. ``irr_idx`` renumbered onto the kept rows — what
        :meth:`broadcast` gathers with."""
        return self._take

    @property
    def nk_full(self) -> int:
        return int(self.irr_idx.shape[0])

    @property
    def nk_irr(self) -> int:
        return int(self.labels.shape[0])

    @property
    def reduction(self) -> float:
        return self.nk_full / max(self.nk_irr, 1)

    @property
    def is_identity(self) -> bool:
        return self.nk_irr == self.nk_full

    def select(self, A_full):
        """``(n_k_full, …)`` → ``(n_k_irr, …)``; see docs/architecture/symmetry_register.md."""
        return _take_rows(A_full, self._rows)

    def broadcast(self, A_irr):
        """``(n_k_irr, …)`` → ``(n_k_full, …)``, conjugating the members
        whose TRS-ness differs from their star's kept row."""
        return _broadcast_rows(A_irr, self._take, self._conj_bcast)

    def spread(self, A_full) -> float:
        """Residual of ``A_full`` against its own stars; see :func:`star_spread`; see docs/architecture/symmetry_register.md."""
        return _star_stats(A_full, self._members, self._refs,
                           self._conj)[0]

    def spread_rel(self, A_full) -> float:
        """:meth:`spread` divided by ``max|A_full|`` — what callers print; see docs/architecture/symmetry_register.md."""
        worst, scale = _star_stats(A_full, self._members, self._refs,
                                   self._conj)
        return worst / max(scale, 1e-300)

    def __repr__(self) -> str:
        return (f"KStarMap(nk_full={self.nk_full}, nk_irr={self.nk_irr}, "
                f"reduction={self.reduction:.2f}x, "
                f"n_sym_spatial={self.n_sym_spatial})")

