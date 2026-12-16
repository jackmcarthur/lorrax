"""Map-0 QP identities from projector overlaps (host readout only)."""
from __future__ import annotations

import numpy as np


def _linear_sum_assignment_max(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact maximum-weight bipartite matching (pure-NumPy Hungarian, zero SciPy).

    Equivalent to ``scipy.optimize.linear_sum_assignment(weights, maximize=True)``.
    """
    w = np.asarray(weights, dtype=np.float64)
    n_rows, n_cols = w.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    transposed = n_rows > n_cols
    cost = (-w.T) if transposed else (-w)
    m, n = cost.shape  # m <= n
    u = np.zeros(m + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, m + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            cur = cost[i0 - 1] - u[i0] - v[1:]
            mask = ~used[1:]
            better = mask & (cur < minv[1:])
            if np.any(better):
                idx = np.flatnonzero(better) + 1
                minv[idx] = cur[better]
                way[idx] = j0
            # Choose unused column j1 minimizing minv[j1]
            rem = np.where(mask, minv[1:], np.inf)
            j1 = int(np.argmin(rem)) + 1
            delta = float(minv[j1])
            used_cols = np.flatnonzero(used)
            u[p[used_cols]] += delta
            v[used_cols] -= delta
            minv[1:][mask] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    col_for_row = np.empty(m, dtype=np.int64)
    for j in range(1, n + 1):
        if p[j] > 0:
            col_for_row[p[j] - 1] = j - 1
    rows = np.arange(m, dtype=np.int64)
    if transposed:
        order = np.argsort(col_for_row)
        return col_for_row[order], rows[order]
    return rows, col_for_row


def assign_qp_identity(reference_u, current_u, trusted_mask, *, priority_mask=None):
    """Match QP columns to fixed labels by projector overlap, not by sorting.

    Parameters
    ----------
    reference_u, current_u : (nk, nb, nb) complex host arrays
        Column rotations ``U[k,m,n] = <DFT_m|QP_n>`` on the same loop k set.
        ``reference_u=None`` is the DFT basis itself (``U = I``), whose
        overlaps are ``|current_u|^2`` without a product.
    trusted_mask : (nb,) or (nk, nb) bool
        Reference labels (columns of ``reference_u``) to match. Candidate
        columns span the whole active window because a trusted state can
        cross a scissored sorted level.
    priority_mask : optional bool mask
        Reserves the original trusted labels' optimal assignment before
        newly tracked labels take the remaining columns.

    Returns
    -------
    indices, weights : (nk, nb) host arrays
        Label to current sorted column (-1 outside the trusted set) and the
        assigned projector weight ``|<ref_label|cur_column>|^2``.  Inside an
        exactly degenerate multiplet the pairing of individual labels to
        columns is a gauge choice; the set of columns the multiplet takes is
        not, and every consumer reads energies, which are equal there.
    """
    u = np.asarray(current_u)
    u0 = None if reference_u is None else np.asarray(reference_u)
    nk, nb = u.shape[:2]
    mask = np.asarray(trusted_mask, dtype=bool)
    if (u.shape != (nk, nb, nb) or (u0 is not None and u0.shape != u.shape)
            or mask.shape not in ((nb,), (nk, nb))):
        raise ValueError('SC identity: inconsistent rotation/mask shapes')
    if not mask.any():
        raise ValueError('SC identity: empty trusted subspace')
    if not np.isfinite(u).all() or (u0 is not None and not np.isfinite(u0).all()):
        raise ValueError('SC identity: non-finite rotation')
    mask = np.broadcast_to(mask, (nk, nb))
    priority = (mask if priority_mask is None else
                np.broadcast_to(np.asarray(priority_mask, dtype=bool), (nk, nb)) & mask)
    indices = np.full((nk, nb), -1, dtype=int)
    weights = np.full((nk, nb), np.nan)
    for k in range(u.shape[0]):  # one Hungarian solve per k, as on main
        labels = np.flatnonzero(mask[k])
        overlap = (np.abs(u[k]) ** 2 if u0 is None
                   else np.abs(u0[k].conj().T @ u[k]) ** 2)[labels]
        # Established readout identities keep their own optimum; newly
        # tracked labels take the remaining columns.
        available = np.arange(nb)
        for chosen in (np.flatnonzero(priority[k, labels]),
                       np.flatnonzero(~priority[k, labels])):
            if not chosen.size:
                continue
            rows, columns = _linear_sum_assignment_max(
                overlap[np.ix_(chosen, available)])
            indices[k, labels[chosen[rows]]] = available[columns]
            weights[k, labels[chosen[rows]]] = overlap[chosen[rows], available[columns]]
            available = np.setdiff1d(available, available[columns])
    return indices, weights


from functools import lru_cache


@lru_cache(maxsize=32)
def _slice_tracked_columns_program(mesh, nb: int):
    """Module-level cached JIT factory for :func:`slice_tracked_columns_sharded`."""
    from functools import partial
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    nb = int(nb)
    px = int(mesh.shape["x"])
    can_x = (nb % px == 0)
    out_sh = NamedSharding(mesh, P(None, "x", None) if can_x else P(None, None, None))

    @partial(jax.jit, out_shardings=out_sh)
    def _slice(u, c):
        return jnp.take(u[:, :nb, :nb], c, axis=2)

    return _slice


@lru_cache(maxsize=32)
def _eye_overlap_program(mesh, nb: int, k_len: int | None = None):
    """Module-level cached JIT factory for DFT-identity overlaps ``|U[:, cols, :]|^2``."""
    from functools import partial
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    nb = int(nb)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    can_xy = (nb % px == 0 and nb % py == 0)
    out_sh = NamedSharding(mesh, P(None, None, "y") if can_xy else P(None, None, None))
    rep = NamedSharding(mesh, P())

    if k_len is None:
        @partial(jax.jit, out_shardings=(out_sh, rep))
        def _eye_ov(u, c):
            u_nb = u[:, :nb, :nb]
            fin = jnp.all(jnp.isfinite(u_nb))
            sub = jnp.take(u_nb, c, axis=1)
            ov = (sub.real * sub.real + sub.imag * sub.imag).astype(jnp.float64)
            return ov, fin

        return _eye_ov

    k_len_i = int(k_len)

    @partial(jax.jit, out_shardings=(out_sh, rep))
    def _eye_ov_k(u, c, k0):
        u_nb = jax.lax.dynamic_slice_in_dim(u, k0, k_len_i, axis=0)[:, :nb, :nb]
        fin = jnp.all(jnp.isfinite(u_nb))
        sub = jnp.take(u_nb, c, axis=1)
        ov = (sub.real * sub.real + sub.imag * sub.imag).astype(jnp.float64)
        return ov, fin

    return _eye_ov_k


@lru_cache(maxsize=32)
def _tracked_overlap_program(mesh, nb: int):
    """Module-level cached JIT factory for ``|U_ref[:, :, cols]^H @ U_cur|^2``."""
    from functools import partial
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import ordered_psum

    nb = int(nb)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    can_xy = (nb % px == 0 and nb % py == 0)
    rep = NamedSharding(mesh, P())

    if can_xy:
        tr_sh = NamedSharding(mesh, P(None, "x", None))
        cur_sh = NamedSharding(mesh, P(None, "x", "y"))
        out_sh = NamedSharding(mesh, P(None, None, "y"))

        @partial(jax.shard_map, mesh=mesh,
                 in_specs=(P(None, "x", None), P(None, "x", "y")),
                 out_specs=P(None, None, "y"), check_vma=False)
        def _ov_local(u_tr_loc, u_cur_loc):
            dot = jnp.einsum("kmi,kmj->kij", jnp.conj(u_tr_loc), u_cur_loc)
            re = ordered_psum(dot.real, "x")
            im = ordered_psum(dot.imag, "x")
            return (re * re + im * im).astype(jnp.float64)

        @partial(jax.jit, out_shardings=(out_sh, rep))
        def _run(u_tr, u_cur):
            u_nb = u_cur[:, :nb, :nb]
            fin = jnp.all(jnp.isfinite(u_tr)) & jnp.all(jnp.isfinite(u_nb))
            ov = _ov_local(
                jax.lax.with_sharding_constraint(u_tr, tr_sh),
                jax.lax.with_sharding_constraint(u_nb, cur_sh),
            )
            return ov, fin

        return _run

    @partial(jax.jit, out_shardings=(rep, rep))
    def _ov_rep(u_tr, u_cur):
        u_nb = u_cur[:, :nb, :nb]
        fin = jnp.all(jnp.isfinite(u_tr)) & jnp.all(jnp.isfinite(u_nb))
        dot = jnp.einsum("kmi,kmj->kij", jnp.conj(u_tr), u_nb)
        ov = (dot.real * dot.real + dot.imag * dot.imag).astype(jnp.float64)
        return ov, fin

    return _ov_rep


def slice_tracked_columns_sharded(u_sharded, cols_union: np.ndarray, *, mesh, nb: int):
    """Extract only the tracked columns ``cols_union`` from 2-D sharded ``U``.

    Keeps the leading band axis sharded on ``'x'`` (``P(None, 'x', None)``) so
    no rank ever materializes a full ``(nk, nb, nb)`` host or device copy.
    """
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local

    cols = np.asarray(cols_union, dtype=np.int32)
    cols_j = device_put_process_local(cols, NamedSharding(mesh, P()))
    return _slice_tracked_columns_program(mesh, int(nb))(u_sharded, cols_j)


def sharded_tracked_overlaps(
    ref_u_tracked,
    cur_u,
    cols_union: np.ndarray,
    *,
    mesh,
    nb: int,
    k_slice: tuple[int, int] | None = None,
) -> np.ndarray:
    """Compute ``(nk, N_tr, nb)`` float64 overlaps ``|U_ref[:, :, cols]^H @ U_cur|^2`` on device.

    ``ref_u_tracked`` is either ``None`` (the DFT identity basis ``I``, giving
    ``|U_cur[:, cols, :]|^2``) or a ``(nk, nb, N_tr)`` array produced by
    :func:`slice_tracked_columns_sharded`.  ``cur_u`` stays 2-D sharded
    ``P(None, 'x', 'y')``; only the compact ``(nk, N_tr, nb)`` float64 overlap
    table is gathered to host.

    Optional ``k_slice=(k0, k1)`` (with ``ref_u_tracked=None``) evaluates a
    contiguous k-chunk through a cached ``dynamic_slice_in_dim`` JIT program
    so host overlap gathers stay bounded even at ``(4k, 2k, 2k)``.
    """
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local, gather_to_host

    cols = np.asarray(cols_union, dtype=np.int32)
    nb = int(nb)

    if ref_u_tracked is None:
        cols_j = device_put_process_local(cols, NamedSharding(mesh, P()))
        if k_slice is not None:
            k0, k1 = int(k_slice[0]), int(k_slice[1])
            k_len = k1 - k0
            k0_j = device_put_process_local(np.int32(k0), NamedSharding(mesh, P()))
            ov, fin = _eye_overlap_program(mesh, nb, k_len)(cur_u, cols_j, k0_j)
        else:
            ov, fin = _eye_overlap_program(mesh, nb, None)(cur_u, cols_j)
        if not bool(jax.device_get(fin)):
            raise ValueError("SC identity: non-finite rotation")
        return np.asarray(gather_to_host(ov), dtype=np.float64)

    ov, fin = _tracked_overlap_program(mesh, nb)(ref_u_tracked, cur_u)
    if not bool(jax.device_get(fin)):
        raise ValueError("SC identity: non-finite rotation")
    return np.asarray(gather_to_host(ov), dtype=np.float64)


def assign_qp_identity_from_overlaps(
    overlaps_k_tr_nb: np.ndarray,
    cols_union: np.ndarray,
    trusted_mask: np.ndarray,
    *,
    priority_mask: np.ndarray | None = None,
):
    """Run Hungarian assignment from a precomputed ``(nk, N_tr, nb)`` overlap table.

    Produces bit-identical ``(indices, weights)`` to :func:`assign_qp_identity`
    on every label in ``trusted_mask``, without materializing full ``(nk, nb, nb)``
    eigenvectors on host.
    """
    ov = np.asarray(overlaps_k_tr_nb, dtype=np.float64)
    cols = np.asarray(cols_union, dtype=np.int64)
    if ov.ndim != 3 or ov.shape[1] != cols.size:
        raise ValueError("SC identity: inconsistent overlap/cols shapes")
    nk, _, nb = ov.shape
    mask = np.asarray(trusted_mask, dtype=bool)
    if mask.shape not in ((nb,), (nk, nb)):
        raise ValueError("SC identity: inconsistent overlap/mask shapes")
    if not mask.any():
        raise ValueError("SC identity: empty trusted subspace")
    if not np.isfinite(ov).all():
        raise ValueError("SC identity: non-finite overlap table")
    mask = np.broadcast_to(mask, (nk, nb))
    priority = (mask if priority_mask is None else
                np.broadcast_to(np.asarray(priority_mask, dtype=bool), (nk, nb)) & mask)
    indices = np.full((nk, nb), -1, dtype=int)
    weights = np.full((nk, nb), np.nan)
    for k in range(nk):
        labels = np.flatnonzero(mask[k])
        if not labels.size:
            continue
        pos = np.searchsorted(cols, labels)
        if not np.array_equal(cols[pos], labels):
            raise ValueError("SC identity: trusted label missing from tracked columns")
        ov_k = ov[k, pos]
        available = np.arange(nb)
        for chosen in (np.flatnonzero(priority[k, labels]),
                       np.flatnonzero(~priority[k, labels])):
            if not chosen.size:
                continue
            rows, columns = _linear_sum_assignment_max(
                ov_k[np.ix_(chosen, available)])
            indices[k, labels[chosen[rows]]] = available[columns]
            weights[k, labels[chosen[rows]]] = ov_k[chosen[rows], available[columns]]
            available = np.setdiff1d(available, available[columns])
    return indices, weights
