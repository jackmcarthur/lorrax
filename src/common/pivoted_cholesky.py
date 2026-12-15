"""Pure pivoted-Cholesky row selection and numerical certificates.

This L2 module owns the greedy recurrence of GW downfolding.  It knows only about a Hermitian PSD matrix, optional integer
group labels, an optional active-row mask, and a JAX mesh.  ``orbit_id`` is
retained as the compatibility spelling for arbitrary group labels; the
kernel assigns no physical interpretation to them.

The reference and row-sharded kernels return
``(piv, L, rank, d_final, d_taken, trR_over_trG, psd_info)``.  For an
``(M, M)`` Gram and ``k_keep`` requested rows, their shapes are ``(k_keep,)``,
``(M, k_keep)``, scalar, ``(M,)``, ``(k_keep,)``, ``(k_keep + 1,)``, and
three scalars.  The sharded kernel requires the Gram, optional labels, and
optional mask to be row-sharded across ``mesh_axis``; all outputs except
``L`` and ``d_final`` are replicated.

Selection semantics are deterministic: global ties choose the lowest row
index. The grouped selector returns one representative per label. The
reference implementation is the parity oracle for the distributed path.
"""

from __future__ import annotations

import math

import jax
from lxkit import ordered_psum
import jax.numpy as jnp
from jax import lax
from jax.sharding import Mesh, PartitionSpec

from jax import shard_map


__all__ = [
    "make_sharded_pivoted_cholesky_select",
]


def _prefix_factor_projection(L, L_p, j):
    """Project through completed factor columns with bounded local tiles.

    A clamped final slice may overlap the previous block, so its mask
    excludes columns before the nominal start as well as at or after ``j``.

    Parameters
    ----------
    L : jax.Array
        This shard's ``(rows, budget)`` Cholesky factor. The array is local
        inside the selector's shard_map; this function performs no collective.
    L_p : jax.Array
        Replicated ``(budget,)`` pivot row, already broadcast by the selector.
    j : scalar int
        Number of completed point columns, including zero dependent columns.
        Only columns in ``[0, j)`` contribute.

    Returns
    -------
    jax.Array
        Local ``(rows,)`` product ``L[:, :j] @ conj(L_p[:j])``. The factor
        remains unchanged and no padded factor or full-width copy is formed.
    """
    width = min(1024, int(L.shape[1]))
    if width == 0:
        return jnp.zeros((int(L.shape[0]),), dtype=L.dtype)
    col = jnp.arange(width, dtype=jnp.int32)
    n_blocks = (j + jnp.int32(width - 1)) // jnp.int32(width)

    def block(i, total):
        nominal_start = i * jnp.int32(width)
        start = jnp.minimum(nominal_start, jnp.int32(L.shape[1] - width))
        factor = lax.dynamic_slice(L, (jnp.int32(0), start),
                                   (int(L.shape[0]), width))
        pivot = lax.dynamic_slice(L_p, (start,), (width,))
        ids = start + col
        mask = ((ids >= nominal_start) & (ids < j)).astype(L.dtype)
        return total + factor @ (jnp.conj(pivot) * mask)

    return lax.fori_loop(
        0, n_blocks, block, jnp.zeros((int(L.shape[0]),), dtype=L.dtype))


def _mesh_axis_size(
    mesh: Mesh,
    mesh_axis: str | tuple[str, ...],
    who: str,
) -> int:
    """Validate ``mesh_axis`` and return its total shard count."""
    axes = (mesh_axis,) if isinstance(mesh_axis, str) else tuple(mesh_axis)
    if not axes:
        raise ValueError(f"{who}: mesh_axis must name at least one axis")
    missing = tuple(axis for axis in axes if axis not in mesh.axis_names)
    if missing:
        raise ValueError(
            f"{who}: mesh axes {missing} are absent from {mesh.axis_names}"
        )
    return math.prod(int(mesh.shape[axis]) for axis in axes)


def make_sharded_pivoted_cholesky_select(
    mesh: Mesh,
    M: int,
    k_keep: int,
    *,
    mesh_axis: str | tuple[str, ...] = 'x',
    tol_rel: float | None = None,
    tie_rel: float = 0.0,
):
    """Sharded pivoted-Cholesky select on a row-sharded Gram.  STOPS at the
    numerical-rank floor, exactly as ``pivoted_cholesky_select`` does, and
    returns the same 7-tuple: ``(piv, L, rank, d_final, d_taken,
    trR_over_trG, psd_info)`` with shardings (replicated, row-sharded,
    replicated, row-sharded-1d, replicated, replicated, replicated).

    The stopping predicate is ``global_pv > floor``, and BOTH sides of it
    are ``pmax`` results — so every shard computes the same bool and the
    two kernels agree on where to stop at any shard count.  That is the
    property ``tests/test_centroid_distribution.py`` gates at >1 shard on an
    emulated mesh; before 2026-08-07 that gate ran both sides at 1×1 and
    every collective in here was satisfied vacuously.

    ``tie_rel > 0`` makes the pivot choice independent of the shard count:
    every active row whose residual is within ``tie_rel`` (relative) of the
    largest counts as tied, and the lowest global row among them wins.
    Symmetry-equivalent candidates have equal residuals in exact arithmetic,
    so without the band the reduction order (i.e. P) picks among them.  The
    default 0 keeps the exact-tie rule."""
    n_dev = _mesh_axis_size(
        mesh, mesh_axis, "make_sharded_pivoted_cholesky_select"
    )
    from runtime.padding import authenticate_padded_axis
    authenticate_padded_axis(
        M, M, n_dev, name="pivoted-Cholesky row carrier")
    M_slab = M // n_dev

    row_shard = PartitionSpec(mesh_axis, None)
    row_shard_1d = PartitionSpec(mesh_axis)
    rep = PartitionSpec()

    # Input layouts: G alone, or with ``orbit_id`` and/or ``active_init``, each
    # row-sharded the same way as G's row dim. Rows marked False in
    # ``active_init`` are never eligible for selection.
    in_specs_no_orbit = (row_shard,)
    in_specs_orbit    = (row_shard, row_shard_1d)
    out_specs = (rep, row_shard, rep, row_shard_1d, rep, rep,
                 (rep, rep, rep))

    @jax.jit
    def step(G, orbit_id=None, active_init=None):
        def body_local(G_slab, orbit_id_slab=None, active_slab=None):
            real_dtype = G_slab.real.dtype
            eps = jnp.finfo(real_dtype).eps
            minus_inf = jnp.array(-jnp.inf, dtype=real_dtype)
            my_idx = lax.axis_index(mesh_axis)

            # Local diagonal of G: each device owns rows [my_idx*M_slab,
            # (my_idx+1)*M_slab); the diag entry sits at col == row.
            col_ids_local = my_idx * M_slab + jnp.arange(M_slab)
            local_diag_raw = jnp.real(
                G_slab[jnp.arange(M_slab), col_ids_local])
            local_diag = jnp.maximum(local_diag_raw, 0.0)
            trG = ordered_psum(jnp.sum(local_diag), axis_name=mesh_axis)
            # The floor moves ABOVE the loop, same as the reference kernel:
            # it is the stopping rule, and ``pmax`` makes it identical on
            # every shard so the two kernels stop at the same iteration.
            d0max_global = lax.pmax(jnp.max(local_diag_raw),
                                    axis_name=mesh_axis)
            tol = (jnp.sqrt(eps) if tol_rel is None
                   else jnp.asarray(tol_rel, real_dtype))
            floor = tol * d0max_global

            # A negative entry on the INITIAL diagonal is already a PSD
            # statement; step -1 names it.  Row indices are kept GLOBAL so
            # the refusal names a candidate, not a slab offset.
            at0_loc = jnp.argmin(local_diag_raw).astype(jnp.int32)
            at0_glob = (my_idx * M_slab + at0_loc).astype(jnp.int32)
            neg0 = local_diag_raw[at0_loc] < 0.0

            # Pad rows enter with d = 0 (their G row/col is exactly zero), so
            # they contribute nothing to trG, to d0max, or to the Schur update.
            # Starting them INACTIVE is what makes them unpickable: relying on
            # the tie-break (pads sit at the highest global indices and the
            # pivot rule takes the LOWEST index among ties) would work today but
            # is an accident, not a contract.
            active0 = (jnp.ones((M_slab,), dtype=bool) if active_slab is None
                       else active_slab.astype(bool))

            init = (
                local_diag,                                              # d_slab
                jnp.zeros((M_slab, k_keep), dtype=G_slab.dtype),         # L_slab
                -jnp.ones((k_keep,), dtype=jnp.int32),                   # piv
                active0,                                                 # active
                jnp.zeros((k_keep,), dtype=real_dtype),                  # d_taken
                # trR partials, LOCAL: slot 0 holds this shard's share of
                # trG so the post-loop psum makes trR_over_trG[0] exactly 1.
                jnp.zeros((k_keep + 1,), dtype=real_dtype).at[0].set(
                    jnp.sum(local_diag)),
                # d_min_raw / at_row / at_step — the pstrf INFO triple.
                jnp.minimum(local_diag_raw[at0_loc],
                            jnp.zeros((), dtype=real_dtype)),
                jnp.where(neg0, at0_glob, jnp.int32(-1)),
                jnp.int32(-1),
            )

            def body(j, carry):
                (d, L, piv, active, d_taken, trR_over_trG,
                 d_min_raw, d_min_at, d_min_j) = carry

                # Pick global pivot: per-device argmax then pmax + tie-break
                # to lowest global index.
                masked_d = jnp.where(active, d, minus_inf)
                local_p_idx = jnp.argmax(masked_d)
                local_pv = masked_d[local_p_idx]
                global_pv = lax.pmax(local_pv, mesh_axis)
                local_global_p = (my_idx * M_slab + local_p_idx).astype(jnp.int32)
                winner_p = jnp.where(
                    local_pv >= global_pv, local_global_p, jnp.int32(2**30),
                )
                global_p = -lax.pmax(-winner_p, mesh_axis)
                if tie_rel > 0.0:
                    # Lowest global row within tie_rel of the maximum; the
                    # exact-tie winner above stays the choice when no row is
                    # active (global_pv = -inf).
                    near = active & (
                        masked_d >= global_pv - tie_rel * jnp.abs(global_pv))
                    first = jnp.min(jnp.where(
                        near, col_ids_local.astype(jnp.int32),
                        jnp.int32(2**30)))
                    tied_p = -lax.pmax(-first, mesh_axis)
                    global_p = jnp.where(tied_p < 2**30, tied_p, global_p)
                    owns = global_p // M_slab == my_idx
                    global_pv = lax.pmax(jnp.where(
                        owns,
                        masked_d[jnp.clip(global_p - my_idx * M_slab,
                                          0, M_slab - 1)],
                        minus_inf), mesh_axis)
                # THE STOP.  Both operands are pmax results, so this bool is
                # identical on every shard — no shard can run an iteration
                # another one skipped, and no collective goes unmatched.
                take = global_pv > floor
                pivot_val = jnp.maximum(global_pv, floor)
                # THE CONTINUATION — see the reference kernel for the whole
                # argument.  ``global_pv`` is ``-inf`` exactly when no shard
                # holds an active candidate, so this bool is a pmax result
                # too and is identical on every shard.
                avail = global_pv > minus_inf

                # Row p of L: broadcast from owning shard via masked psum.
                my_has_p = (global_p // M_slab == my_idx)
                local_p_rel = global_p - my_idx * M_slab
                safe_idx = jnp.clip(local_p_rel, 0, M_slab - 1)

                def column_from_row(L_p):
                    gcol_slab = G_slab[:, global_p]
                    corr = _prefix_factor_projection(L, L_p, j)
                    denom = jnp.sqrt(pivot_val)
                    newcol = (gcol_slab - corr) / denom
                    fix_row_mask = my_has_p & (jnp.arange(M_slab) == local_p_rel)
                    return jnp.where(
                        fix_row_mask, denom.astype(G_slab.dtype), newcol)

                if orbit_id_slab is None:
                    def independent_column(_):
                        local_Lp = jnp.where(
                            my_has_p, L[safe_idx, :],
                            jnp.zeros_like(L[safe_idx, :]))
                        L_p = lax.psum(local_Lp, mesh_axis)  # exact-reduce: masked broadcast, one owner of row p
                        return column_from_row(L_p)

                    # The global pivot makes ``take`` identical on all
                    # ranks. Keep delivering distinct points below the rank
                    # floor without broadcasting or reading a zero column.
                    newcol = lax.cond(
                        take, independent_column,
                        lambda _: jnp.zeros((M_slab,), dtype=G_slab.dtype),
                        operand=None)
                else:
                    # ONE psum, not two.  The orbit id of the picked pivot
                    # rides the SAME masked broadcast as L[p, :] — it is the
                    # same idiom, from the same owner, at the same point in
                    # the iteration, and it was a second round trip purely
                    # because it was written a few lines further down.  Orbit
                    # ids are small integers and complex128 carries them
                    # exactly, so packing costs nothing in precision.
                    _oid_term = jnp.where(
                        my_has_p, orbit_id_slab[safe_idx], jnp.int32(0),
                    ).astype(G_slab.dtype)

                    def independent_group_column(_):
                        local_Lp = jnp.where(
                            my_has_p, L[safe_idx, :],
                            jnp.zeros_like(L[safe_idx, :]))
                        fused = lax.psum(  # exact-reduce: masked broadcast, one owner of row p
                            jnp.concatenate([local_Lp, _oid_term[None]]),
                            mesh_axis)
                        group = jnp.round(jnp.real(fused[k_keep])).astype(jnp.int32)
                        return column_from_row(fused[:k_keep]), group

                    def dependent_group_column(_):
                        group = lax.psum(_oid_term, mesh_axis)  # exact-reduce: one owner supplies the group, other ranks zero
                        group = jnp.round(jnp.real(group)).astype(jnp.int32)
                        return jnp.zeros((M_slab,), dtype=G_slab.dtype), group

                    # A dependent representative still kills its whole
                    # group. Broadcast that scalar identity without reading
                    # or communicating the unused factor row.
                    newcol, orbit_id_p = lax.cond(
                        take, independent_group_column, dependent_group_column,
                        operand=None)

                L = L.at[:, j].set(newcol)
                piv = piv.at[j].set(jnp.where(avail, global_p, jnp.int32(-1)))
                d_taken = d_taken.at[j].set(jnp.where(take, pivot_val, 0.0))

                # Schur update; the PSD detector reads the residual BEFORE
                # the clamp, over this shard's ACTIVE rows only.
                d_raw = d - jnp.abs(newcol) ** 2
                masked_raw = jnp.where(active, d_raw, jnp.inf)
                step_at = jnp.argmin(masked_raw).astype(jnp.int32)
                step_min = masked_raw[step_at]
                beats = take & (step_min < d_min_raw)
                d_min_at = jnp.where(
                    beats, (my_idx * M_slab + step_at).astype(jnp.int32),
                    d_min_at)
                d_min_j = jnp.where(beats, j.astype(jnp.int32), d_min_j)
                d_min_raw = jnp.where(beats, step_min, d_min_raw)
                d_new = jnp.maximum(jnp.where(take, d_raw, d), 0.0)
                # LOCAL partial only.  The psum that turns these into the
                # global trace ratio runs ONCE, after the loop, on the whole
                # (k_keep+1,) vector — it is a pure DIAGNOSTIC and paying a
                # collective round trip per iteration for a number nobody
                # reads until the end was the cheapest 25% on the hot path.
                trR_over_trG = trR_over_trG.at[j + 1].set(jnp.sum(d_new))
                if orbit_id_slab is None:
                    kill_mask = my_has_p & (jnp.arange(M_slab) == local_p_rel)
                else:
                    # ``orbit_id_p`` came back on the FUSED psum above.
                    kill_mask = orbit_id_slab == orbit_id_p
                kill_mask = kill_mask & avail
                active = active & ~kill_mask
                d = jnp.where(kill_mask, minus_inf,
                              jnp.where(take, d_new, d))

                return (d, L, piv, active, d_taken, trR_over_trG,
                        d_min_raw, d_min_at, d_min_j)

            (d_final, L_out, piv_out, _, d_taken, trR_over_trG,
             d_min_raw, d_min_at, d_min_j) = lax.fori_loop(
                0, k_keep, body, init)
            d_final = jnp.where(jnp.isfinite(d_final), d_final, 0.0)
            # The one psum the per-iteration diagnostic was costing.
            trR_over_trG = ordered_psum(trR_over_trG, axis_name=mesh_axis) / trG
            rank = jnp.sum(d_taken > floor).astype(jnp.int32)
            # THREE reductions, ONCE, after the loop — not per iteration:
            # the global minimum, then the row and step that attained it,
            # tie-broken to the lowest global row exactly as the pivot rule
            # is.  Putting these on the hot path would be a third collective
            # per iteration for a number only the refusal reads.
            g_min = -lax.pmax(-d_min_raw, axis_name=mesh_axis)
            mine = d_min_raw == g_min
            far = jnp.int32(2 ** 30)
            g_at = -lax.pmax(-jnp.where(mine, d_min_at, far),
                             axis_name=mesh_axis)
            g_j = -lax.pmax(-jnp.where(mine, d_min_j, far),
                            axis_name=mesh_axis)
            return (piv_out, L_out, rank, d_final, d_taken, trR_over_trG,
                    (g_min, g_at, g_j))

        specs = [row_shard]
        args = [G]
        if orbit_id is not None:
            specs.append(row_shard_1d); args.append(orbit_id)
        if active_init is not None:
            specs.append(row_shard_1d); args.append(active_init)
        has_orbit = orbit_id is not None
        has_active = active_init is not None

        def _entry(*a):
            g = a[0]
            i = 1
            oid = a[i] if has_orbit else None
            if has_orbit:
                i += 1
            act = a[i] if has_active else None
            return body_local(g, oid, act)

        return shard_map(
            _entry, mesh=mesh,
            in_specs=tuple(specs), out_specs=out_specs,
            check_vma=False,
        )(*args)

    return step
