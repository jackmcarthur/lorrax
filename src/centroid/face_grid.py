"""Single-pass orbital sampling, pullback, and shared L2 FACE device primitives.

Holds the single compiled-program cache ``_PROGRAMS`` shared by ``face_grid``,
``face_gram``, ``face_split``, and ``refine_face`` (cleared by
``refine_face.clear_refine_face_caches()``) plus pure L2 layout, TRS expansion,
room accounting, and buffer-cleanup helpers.
"""
from __future__ import annotations

import math

import jax
from jax import lax, shard_map
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common.collectives import is_host_spill, release_host_spill
from . import es_nufft as es

# Single shared compiled-executable cache for FACE L2/L1 kernels (cleared by refine_face.clear_refine_face_caches).
_PROGRAMS: dict = {}

# Pure numerical 4x4 monomial vertex tables matching gamma_tilde^0 = I_4 and gamma_tilde^{1,2,3} = alpha^{1,2,3}
# (verified against common.gamma_matrices in unit tests; kept host-static here for L2 layering & zero import compile).
_VERTEX_PERM = np.array(
    [
        [0, 1, 2, 3],
        [3, 2, 1, 0],
        [3, 2, 1, 0],
        [2, 3, 0, 1],
    ],
    dtype=np.int32,
)
_VERTEX_PHASE = np.array(
    [
        [1.0 + 0.0j, 1.0 + 0.0j, 1.0 + 0.0j, 1.0 + 0.0j],
        [1.0 + 0.0j, 1.0 + 0.0j, 1.0 + 0.0j, 1.0 + 0.0j],
        [0.0 - 1.0j, 0.0 + 1.0j, 0.0 - 1.0j, 0.0 + 1.0j],
        [1.0 + 0.0j, -1.0 + 0.0j, 1.0 + 0.0j, -1.0 + 0.0j],
    ],
    dtype=np.complex128,
)
_VERTEX_PHASE_CONJ = np.conj(_VERTEX_PHASE)
# Flattened (s, t) -> s*4 + t index map & purely real (+/-1) sign for conj(A^{R,(v)}[s,t]):
#   conj(A^{R,(v)}[s, t]) = phase[v, s] * conj(phase[v, t]) * conj(A^R[perm[v, s], perm[v, t]]).
_VERTEX_ST_PERM = np.array(
    [[int(_VERTEX_PERM[v, s]) * 4 + int(_VERTEX_PERM[v, t]) for s in range(4) for t in range(4)]
     for v in range(4)],
    dtype=np.int32,
)
_VERTEX_ST_SIGN = np.array(
    [[float(np.real(_VERTEX_PHASE[v, s] * np.conj(_VERTEX_PHASE[v, t]))) for s in range(4) for t in range(4)]
     for v in range(4)],
    dtype=np.float64,
)
# Block-diagonal Kramers TRS E_4 = diag(i sigma_y, i sigma_y) on flattened 4x4 pair-projector indices.
_TRS_P4 = (1, 0, 3, 2)
_TRS_S4 = (1.0, -1.0, 1.0, -1.0)
_TRS_ST_PERM_4 = np.array([_TRS_P4[s] * 4 + _TRS_P4[t] for s in range(4) for t in range(4)], dtype=np.int32)
_TRS_ST_SIGN_4 = np.array([_TRS_S4[s] * _TRS_S4[t] for s in range(4) for t in range(4)], dtype=np.float64)


def _q_vertex_host(problem) -> np.ndarray:
    """Host ``int32[n_q]`` Lorentz vertex index per q-slot (all zeros when ``problem.q_vertex`` is ``None``)."""
    n_q = int(np.shape(problem.kq)[0])
    qv = getattr(problem, "q_vertex", None)
    if qv is None:
        return np.zeros(n_q, dtype=np.int32)
    arr = np.asarray(qv, dtype=np.int32).reshape(-1)
    if arr.shape != (n_q,) or np.any((arr < 0) | (arr > 3)):
        raise ValueError(f"q_vertex must have shape ({n_q},) with entries in 0..3; got {arr.shape}, {arr.tolist()[:8]}")
    return np.ascontiguousarray(arr, dtype=np.int32)


def _apply_vertex_right(xr, v, *, axis: int = -2, conjugate: bool = False):
    """Apply monomial vertex ``Gamma^v`` (or ``conj(Gamma^v) = (Gamma^v)^T`` if ``conjugate``) along ``axis``.

    Exact no-op for Python int ``v == 0``; raises ``ValueError`` if a non-zero (or traced) vertex is
    requested on a non-4-spinor axis (``xr.shape[axis] != 4``) or if a static ``v`` is outside ``0..3``.
    """
    if isinstance(v, (int, np.integer)):
        vi = int(v)
        if vi == 0:
            return xr
        if vi < 0 or vi > 3:
            raise ValueError(f"_apply_vertex_right: vertex index must lie in 0..3; got {vi}")
    if int(xr.shape[axis]) != 4:
        raise ValueError(
            f"_apply_vertex_right: vertex {v!r} requires 4-spinor axis (size 4) at axis={axis}; "
            f"got shape {tuple(xr.shape)}"
        )
    perm = jnp.asarray(_VERTEX_PERM, dtype=jnp.int32)[v]
    phase = jnp.asarray(_VERTEX_PHASE_CONJ if conjugate else _VERTEX_PHASE, dtype=xr.dtype)[v]
    sh = [1] * xr.ndim
    sh[axis] = 4
    return jnp.take(xr, perm, axis=axis) * phase.reshape(sh)


def _apply_vertex_pair_flat(ar_c, v, *, axis: int = 1):
    """Apply vertex ``v`` to flattened 16-channel ``conj(A^R)`` (or ``conj(D^R)``) along ``axis``."""
    if isinstance(v, (int, np.integer)):
        vi = int(v)
        if vi == 0:
            return ar_c
        if vi < 0 or vi > 3:
            raise ValueError(f"_apply_vertex_pair_flat: vertex index must lie in 0..3; got {vi}")
    if int(ar_c.shape[axis]) != 16:
        raise ValueError(
            f"_apply_vertex_pair_flat: vertex {v!r} requires flattened 4x4 spinor axis (size 16) at "
            f"axis={axis}; got shape {tuple(ar_c.shape)}"
        )
    perm = jnp.asarray(_VERTEX_ST_PERM, dtype=jnp.int32)[v]
    sign = jnp.asarray(_VERTEX_ST_SIGN, dtype=jnp.float64)[v]
    sh = [1] * ar_c.ndim
    sh[axis] = 16
    return jnp.take(ar_c, perm, axis=axis) * sign.reshape(sh)


def _safe_delete_arr(arr) -> None:
    """Idempotently delete a device array, Cholesky handle, host/disk spill, or ``lu_fallback`` tuple."""
    if arr is None:
        return
    if is_host_spill(arr):
        release_host_spill(arr)
        return
    if isinstance(arr, tuple) and arr and arr[0] == "lu_fallback":
        if len(arr) > 2:
            _safe_delete_arr(arr[2])
        return
    raw = arr.raw if hasattr(arr, "raw") else arr
    if isinstance(raw, jax.Array) and not raw.is_deleted():
        raw.delete()


def _agreed_sum_small(a, axes, n_dev: int):
    """Bitwise-identical rank-ordered sum via ``all_gather`` for tiny scalars/vectors driving control flow."""
    if n_dev <= 1:
        return a
    return jnp.sum(lax.all_gather(a, axes, axis=0, tiled=False), axis=0)


def _agreed_sum_2d(a, mesh):
    """Bitwise-identical 2-stage rank-ordered sum (``O(sqrt(P))`` gather scratch) for ``(N, 3)`` gradients."""
    out = a
    for ax in mesh.axis_names:
        if int(mesh.shape[ax]) > 1:
            out = jnp.sum(lax.all_gather(out, ax, axis=0, tiled=False), axis=0)
    return out


def _padded_extent(n: int, mesh, *, for_mesh: bool = False) -> int:
    """Pad point/probe extent to the mesh.

    When ``for_mesh=True``, uses :func:`distrib_la.potrf_padded_extent` so ``N_pad`` is divisible by
    ``P = Px * Py`` (exact point sharding) AND ``local = N_pad / Px`` has a ``>= 128`` relabel block on
    square meshes (preventing prime-tile ``mb = 1..7`` collapse in ``batched_potrf_ffi.cc``).
    """
    if for_mesh:
        from distrib_la import potrf_padded_extent
        return int(potrf_padded_extent(int(n), mesh, for_mesh=True))
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m = px * py // math.gcd(px, py)
    return -(-int(n) // m) * m


def _owners_matrix_bytes(n_pad: int, n_q: int, ranks: int, *, copies: int = 4) -> float:
    """Per-device peak HBM bytes for the ``'owners'`` route across ``n_q`` pair Grams of extent ``n_pad``.

    Accounts for all ``n_q`` distributed face tiles (``n_q * tile``), ``ceil(n_q / P)`` owned full matrices
    in ``g_b``, and Cholesky factor + triangular-solve working copies (at least ``copies * N_pad^2 * 16``).
    """
    p = max(1, int(ranks))
    nq = max(1, int(n_q))
    mat = 16.0 * float(int(n_pad) ** 2)
    tile = mat / float(p)
    nq_loc = int(-(-nq // p))
    gather_peak = (float(nq) * tile if p > 1 else 0.0) + float(nq_loc) * mat
    solve_peak = float(nq_loc + 2) * mat
    return max(float(copies) * mat, gather_peak, solve_peak)


def _allocator_room() -> int | None:
    """The allocator's present room per device, agreed over the processes, or ``None`` when no budget is on record."""
    from lxkit import memory
    if "budget" not in memory.run():
        return None
    return int(memory.room())


def _face_room_bytes(mesh, card: float, *, live_extra: float = 0.0) -> float:
    """Agreed available device bytes per rank for FACE kernel admission.

    Uses ``lxkit.memory.room()`` (already process-agreed and accounting for live
    resident device buffers such as ``u_grid``) whenever a runtime budget is on
    record, capped by an explicit finite ``card`` when smaller. Falls back to
    ``card`` only when no runtime memory ledger is active (e.g., unit tests).
    """
    del mesh
    alloc = _allocator_room()
    card_f = float(card)
    if alloc is not None:
        base = min(float(alloc), card_f) if (math.isfinite(card_f) and card_f > 0.0) else float(alloc)
    else:
        base = card_f if math.isfinite(card_f) else 0.0
    return max(0.0, base - float(live_extra))


def _kb_grid_layout(nk_stored: int, n_ch: int, n_dev: int) -> tuple[int, int, int, int]:
    """``(n_blk, ch_loc, n_ch_pad, n_slots)`` for balanced ``(k, channel_block)`` sharding over ``n_dev`` devices.

    Every device owns ``slots_per_dev = n_slots // n_dev`` grids of ``ch_loc`` channels with ZERO idle GPUs
    even when ``nk_stored < n_dev`` (e.g. ``nk=1`` or ``nk=5`` on ``P=16``).
    """
    nk_i = max(1, int(nk_stored))
    nd = max(1, int(n_dev))
    nc = max(1, int(n_ch))
    n_blk = nd // math.gcd(nk_i, nd)
    ch_loc = -(-nc // n_blk)
    n_ch_pad = ch_loc * n_blk
    n_slots = nk_i * n_blk
    return n_blk, ch_loc, n_ch_pad, n_slots


def _extract_trs_k_meta(reader, nk: int) -> tuple[list[int], np.ndarray | None, np.ndarray | None]:
    """Return ``(k_indices, trs_parent_pos, trs_is_conj)`` when ``reader`` certifies exact TRS k-partners.

    Checks explicit ``trs_k_*`` attributes first, then falls back to ``sharded_carrier``'s lockstep
    ``(slot_of_k, is_conj_of_k, k_par_of_k)`` metadata (which constructs ``-k`` by exact ``apply_trs_G``).
    Returns ``(list(range(nk)), None, None)`` when TRS k-reduction does not apply.
    """
    trs_k_idx = getattr(reader, "trs_k_indices", None)
    trs_parent = getattr(reader, "trs_k_parent_pos", None)
    trs_is_conj = getattr(reader, "trs_k_is_conj", None)
    if trs_k_idx is not None and trs_parent is not None and trs_is_conj is not None:
        return (
            [int(v) for v in trs_k_idx],
            np.asarray(trs_parent, dtype=np.int32),
            np.asarray(trs_is_conj, dtype=bool),
        )
    carrier = getattr(reader, "sharded_carrier", None)
    if carrier is not None and len(carrier) >= 6:
        _, _, _, slot_of_k, is_conj_of_k, k_par_of_k = carrier[:6]
        ic = np.asarray(is_conj_of_k, dtype=bool)
        kp = np.asarray(k_par_of_k, dtype=np.int64)
        sl = np.asarray(slot_of_k, dtype=np.int64)
        if len(ic) == int(nk) and bool(np.any(ic)):
            parents = [int(k) for k in range(int(nk)) if not ic[k]]
            par_pos = {k: i for i, k in enumerate(parents)}
            if (len(parents) < int(nk)
                    and all(int(kp[k]) in par_pos and int(sl[k]) == int(sl[int(kp[k])]) for k in range(int(nk)))):
                p_pos = np.asarray([par_pos[int(kp[k])] for k in range(int(nk))], dtype=np.int32)
                return parents, p_pos, ic
    return list(range(int(nk))), None, None


def _trs_expand_x(x_ibz, trs_parent, trs_is_conj):
    """Expand ``X_ibz (nk_ibz, nb, ns, N_loc)`` to full-BZ ``X (nk, nb, ns, N_loc)`` via exact pointwise ``T``."""
    x_raw = x_ibz[trs_parent]                                               # (nk, nb, ns, N_loc)
    ns = int(x_ibz.shape[2])
    if ns == 1:
        x_t = jnp.conj(x_raw)
    elif ns == 2:
        x_t = jnp.stack([jnp.conj(x_raw[:, :, 1, :]), -jnp.conj(x_raw[:, :, 0, :])], axis=2)
    elif ns == 4:
        x_t = jnp.stack(
            [
                jnp.conj(x_raw[:, :, 1, :]),
                -jnp.conj(x_raw[:, :, 0, :]),
                jnp.conj(x_raw[:, :, 3, :]),
                -jnp.conj(x_raw[:, :, 2, :]),
            ],
            axis=2,
        )
    else:
        raise ValueError(f"_trs_expand_x supports nspinor 1, 2, or 4; got {ns}")
    return jnp.where(trs_is_conj[:, None, None, None], x_t, x_raw)


def _trs_fold_gx(gx_full, trs_parent, trs_is_conj, nk_ibz: int):
    """Exact Wirtinger adjoint of :func:`_trs_expand_x`: fold ``gX (nk, nb, ns, N_loc)`` onto ``nk_ibz`` parents."""
    ns = int(gx_full.shape[2])
    if ns == 1:
        g_t = jnp.conj(gx_full)
    elif ns == 2:
        g_t = jnp.stack([-jnp.conj(gx_full[:, :, 1, :]), jnp.conj(gx_full[:, :, 0, :])], axis=2)
    elif ns == 4:
        g_t = jnp.stack(
            [
                -jnp.conj(gx_full[:, :, 1, :]),
                jnp.conj(gx_full[:, :, 0, :]),
                -jnp.conj(gx_full[:, :, 3, :]),
                jnp.conj(gx_full[:, :, 2, :]),
            ],
            axis=2,
        )
    else:
        raise ValueError(f"_trs_fold_gx supports nspinor 1, 2, or 4; got {ns}")
    g_mapped = jnp.where(trs_is_conj[:, None, None, None], g_t, gx_full)
    out = jnp.zeros((int(nk_ibz),) + gx_full.shape[1:], dtype=gx_full.dtype)
    return out.at[trs_parent].add(g_mapped)


def _forward(mesh, w: int, sigma: float, chunk_bytes: int):
    """Sample values and their three fractional-coordinate derivatives per local grid slot."""
    chunk = min(max(int(chunk_bytes), 1), es._MAX_CHUNK_BYTES)
    key = ("face_grid_forward", mesh, int(w), float(sigma), chunk)
    if key not in _PROGRAMS:
        beta = es.default_beta(int(w), float(sigma))
        slots = P(tuple(mesh.axis_names))

        def local(grids, kpts, u):
            weights = es.prepare_eval_weights(u, grids.shape[1:4], w=int(w), beta=beta, need_grad=True)

            def one(pair):
                grid, k = pair
                val, dv = es.eval_and_grad_nufft(
                    grid, u, w=int(w), sigma=float(sigma), beta=beta, chunk_bytes=chunk, weights=weights)
                phase = jnp.exp((2j * jnp.pi) * (u @ k))
                x = val * phase[None, :]
                dx = dv * phase[None, None, :] + ((2j * jnp.pi) * k)[:, None, None] * x[None]
                return x, dx

            return lax.map(one, (grids, kpts))

        _PROGRAMS[key] = jax.jit(shard_map(
            local, mesh=mesh, in_specs=(slots, slots, P()), out_specs=(slots, slots), check_vma=False))
    return _PROGRAMS[key]


def _layout(src: dict, mesh):
    """Replicate only values. Fold the orbital cotangent back onto the original grid slots."""
    nk, nb, ns = int(src["nk_stored"]), int(src["nb"]), int(src["ns"])
    key = ("face_grid_layout", mesh, nk, nb, ns)
    if key not in _PROGRAMS:
        nc = nb * ns
        _, width, padded, slots = _kb_grid_layout(nk, nc, int(mesh.devices.size))
        by_slot = P(tuple(mesh.axis_names))

        def expand(raw, parent, is_conj):
            x = raw.reshape(nk, padded, -1)[:, :nc].reshape(nk, nb, ns, -1)
            return _trs_expand_x(x, parent, is_conj) if parent is not None else x

        def fold(gx, parent, is_conj):
            g = _trs_fold_gx(gx, parent, is_conj, nk) if parent is not None else gx
            g = g.reshape(nk, nc, -1)
            if padded > nc:
                g = jnp.pad(g, ((0, 0), (0, padded - nc), (0, 0)))
            return g.reshape(slots, width, -1)

        def apply(g, dx):
            def one(acc, pair):
                gs, ds = pair
                # FACE uses delta J = Re sum gX * delta X in the complex orbital coordinates.
                dot = jnp.real(gs)[None] * jnp.real(ds) - jnp.imag(gs)[None] * jnp.imag(ds)
                return acc + jnp.sum(dot, axis=1).T, None

            grad, _ = lax.scan(one, jnp.zeros((g.shape[-1], 3), jnp.float64), (g, dx))
            return _agreed_sum_2d(grad, mesh)

        _PROGRAMS[key] = (
            jax.jit(expand, out_shardings=NamedSharding(mesh, P())),
            jax.jit(fold, out_shardings=NamedSharding(mesh, by_slot)),
            jax.jit(shard_map(apply, mesh=mesh, in_specs=(by_slot, by_slot), out_specs=P(), check_vma=False)),
        )
    return _PROGRAMS[key]


def sample(src: dict, u, n_q: int, mesh, orbitals, chunk_bytes: int, card: float):
    """Sample at fractional points ``u (N, 3)`` for an owner gradient, or return ``None`` to use two passes.

    Works for arbitrary ``(nk, nb, ns, n_q, P)`` on resident ``u_grid`` sources
    (scalar ``ns=1``, spinor ``ns=2``, and bispinor ``ns=4``, with or without TRS k-reduction).
    Admitted via agreed live room :func:`_face_room_bytes`.

    The replicated values have shape ``(nk, nb, ns, N)``. The derivative scratch
    has shape ``(slots, 3, channels_per_slot, N)`` sharded over slots. The caller
    frees both at the end of this evaluation, including after a rejected trial.
    """
    if orbitals == "direct" or "u_grid" not in src or "u_grid_spill" in src:
        return None
    if int(src["ns"]) not in (1, 2, 4):
        raise ValueError(f"face_grid.sample supports nspinor 1, 2, or 4; got {src['ns']}")
    grid = src["u_grid"]
    n = int(u.shape[0])
    ranks = int(mesh.devices.size)
    packed = int(grid.shape[0]) * int(grid.shape[-1]) * n * int(grid.dtype.itemsize)
    local = packed // max(1, ranks)
    expanded = int(src["nk"]) * int(src["nb"]) * int(src["ns"]) * n * int(grid.dtype.itemsize)
    reserve = 8 * local + packed + expanded
    owned = _owners_matrix_bytes(_padded_extent(n, mesh), int(n_q), ranks)
    # When no runtime ledger is active, account for resident u_grid explicitly.
    u_grid_dev = float(grid.nbytes) / float(max(1, ranks)) if _allocator_room() is None else 0.0
    room = _face_room_bytes(mesh, card, live_extra=u_grid_dev)
    if not (math.isfinite(room) and room > 0.0 and reserve <= 0.15 * room and owned + reserve <= 0.70 * room):
        return None
    w, sigma = orbitals
    expand, _, _ = _layout(src, mesh)
    raw, dx = _forward(mesh, int(w), float(sigma), int(chunk_bytes))(grid, src["slot_kpts"], u)
    try:
        x = expand(raw, src["trs_parent"], src["trs_is_conj"])
    except Exception:
        _safe_delete_arr(dx)
        _safe_delete_arr(raw)
        raise
    if x is not raw:
        _safe_delete_arr(raw)
    return x, dx


def pull(src: dict, gx, dx, mesh) -> np.ndarray:
    """Apply the slot-sharded derivatives to replicated ``gX`` and return host ``dJ/du (N, 3)``."""
    _, fold, apply = _layout(src, mesh)
    g = fold(gx, src["trs_parent"], src["trs_is_conj"])
    out = None
    try:
        out = apply(g, dx)
        return np.asarray(out.addressable_data(0), dtype=np.float64)
    finally:
        if out is not g:
            _safe_delete_arr(out)
        if g is not gx:
            _safe_delete_arr(g)
