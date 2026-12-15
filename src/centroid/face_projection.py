"""Band-parallel scalar FACE projection on replicated, time-reversal-reduced inputs.

For the four-card 9-k / 5-q owners route, distribute left bands instead of
padding k to twelve. Keep the canonical alias-free FFT box, all k/q pairs,
and the full judged-by-occupied validation matrix, including duplicate bands.
"""
from __future__ import annotations

import hashlib

import jax
from jax import lax, shard_map
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common.collectives import agree_io_error, all_gather_processes, device_put_process_local, device_put_process_tiles

from . import refine_face as rf, refine_probes as rp


def _metadata(problem, nk):
    reader = problem.read_psi_G
    shape = getattr(reader, "psi_shape", None)
    if (getattr(reader, "sharded_carrier", None) is not None or getattr(problem, "ibz_table", None) is not None
            or shape is None or len(shape) != 3 or shape[1] != 1 or shape[2] != problem.live.shape[1]
            or any(not 0 <= start < end <= shape[0] for start, end in (problem.left, problem.right))):
        return None
    parents, pos, flip = rf._extract_trs_k_meta(reader, nk)
    if (len(parents) != 5 or pos is None or flip is None or pos.shape != (nk,) or flip.shape != (nk,)
            or np.any(pos < 0) or np.any(pos >= len(parents))
            or not np.array_equal(np.asarray(parents)[pos[~flip]], np.flatnonzero(~flip))
            or not np.array_equal(np.sort(parents), np.flatnonzero(~flip))):
        return None
    return parents, pos, flip


def _geometry(problem, qpts, pm, fft_grid, parents, pos, flip):
    """Shared compact indices in left-k order. Require a bijective G map at every -k."""
    pm = np.asarray(pm, dtype=np.int64)
    miller = np.asarray(problem.miller)
    live = np.asarray(problem.live, dtype=bool)
    kq = np.asarray(problem.kq, dtype=np.int32)
    kpts = np.asarray(problem.kpts)
    kinv, g0 = rp._umklapp(kpts, qpts, kq)
    grid = rp._alias_free_box(miller, live, pm, kinv, g0, fft_grid)
    ir = miller[None] - g0[:, :, None, :]
    mask = np.broadcast_to(live[None], ir.shape[:-1])
    ws = rp._axis_supports(pm, None, grid)
    ls = rp._axis_supports(miller, live, grid)
    rs = rp._axis_supports(ir, mask, grid)
    iw = rp._flat_compact(pm, grid, ws)
    il = rp._flat_compact(miller, grid, ls, mask=live, dead_value=int(np.prod(list(map(len, ls)))))
    ir = rp._flat_compact(ir, grid, rs, mask=mask)
    ir = ir[np.arange(len(kq))[:, None], kq].transpose(1, 0, 2)
    nk, ng = live.shape
    idx = np.tile(np.arange(ng, dtype=np.int32), (nk, 1))
    valid = live.copy()
    for i in np.flatnonzero(flip):
        p = int(parents[pos[i]])
        # A bijective integer gather alone cannot certify a -k partner.
        shift = kpts[p] + kpts[i]
        if not np.all(np.abs(shift - np.rint(shift)) < 1e-9):
            return None
        idx[i], valid[i], ok = rp._trs_g_gather_map(miller[p], live[p], kpts[p], miller[i], live[i], kpts[i])
        if not ok:
            return None
    return grid, (ws, ls, rs), (iw, il, ir, kq.T, idx, valid, pos, flip)


def _program(mesh, grid, supports, plan):
    """Compile Eq. 6 per FFT support and band/probe blocking, independent of the reader."""
    nl_out, nr_out, _, _, pb = plan
    sup_key = tuple(tuple(a.tobytes() for a in group) for group in supports)
    key = ("face_band_projection", mesh, grid, sup_key, plan)
    cache = rp._SHARDED_PROBE_CACHE
    if key in cache:
        return cache[key]
    axes = tuple(mesh.axis_names)
    mr = int(np.prod(grid))
    sw, sl, pw, pl, pr = rp._probe_sphere_plans(grid, *supports, mesh)

    def local(left, right, xi, iw, il, ir, kp, idx, valid, pos, flip):
        # Both windows come in sharded by band, with one input per IBZ parent.
        # Only the right window is replicated, and only once per distinct parent.
        lc = jnp.stack(left)
        rc = lax.all_gather(jnp.stack(right, axis=1), axes, axis=0, tiled=True).swapaxes(0, 1)
        nq, npb, ngp = xi.shape
        nl, nr = lc.shape[1], rc.shape[1]

        def unfold(parent, t):
            p, conj, j, mask = t
            source = parent[p]
            block = lax.cond(conj, lambda a: jnp.conj(jnp.take(a, j, axis=1, mode="clip")),
                             lambda a: a, source)
            return jnp.where(mask[None], block, 0.0)

        # At a self-inverse k the reader's gauge is unchanged. Only certified
        # negative partners use the conjugating G gather.
        crc = lax.map(lambda t: jnp.conj(unfold(rc, t)), (pos, flip, idx, valid))
        batched = xi.reshape(nq * (npb // pb), pb, ngp)
        w_all = lax.map(lambda z: pw(sw.scatter_to_compact(z, iw, compact_index=True)), batched)
        w_all = w_all.reshape(nq, npb // pb, pb, *grid)

        def one_k(args):
            trans, map_l, map_r, pairs = args
            u = pl(sl.scatter_to_compact(unfold(lc, trans), map_l, compact_index=True))

            def one_q(data):
                w, gr, partner = data
                right_k = crc[partner]

                def one_batch(wb):
                    f = pr(wb[:, None] * u[None]).reshape(pb * nl, -1)
                    tg = jnp.take(f, gr, axis=1, mode="clip")
                    return (mr * (tg @ right_k.T)).reshape(pb, nl, nr)

                return lax.map(one_batch, w).reshape(npb, nl, nr)

            return lax.map(one_q, (w_all, map_r, pairs))

        c = lax.map(one_k, ((pos, flip, idx, valid), il, ir, kp))
        return c.transpose(1, 2, 0, 3, 4)

    kernel = jax.jit(shard_map(local, mesh=mesh, in_specs=(P(axes), P(axes)) + (P(),) * 9,
                               out_specs=P(None, None, None, axes), check_vma=False))
    trim = jax.jit(lambda c: c[..., :nl_out, :nr_out], out_shardings=NamedSharding(mesh, P(None, axes)))
    if len(cache) >= 64:
        cache.clear()
    cache[key] = kernel, trim
    return cache[key]


def _plan(problem, xi, nd, grid, budget, table_bytes, resident):
    """Choose a probe batch with bounded staging and per-card FFT workspace."""
    (l0, l1), (r0, r1) = problem.left, problem.right
    nl, nr = l1 - l0, r1 - r0
    ll, rr = -(-nl // nd), -(-nr // nd)
    nk, ng = problem.live.shape
    nq, npb, _ = xi.shape
    mr = int(np.prod(grid))
    if min(ll, rr) < 1 or max(ll, rr) * ng * 16 > rp._SHARDED_STAGE_BYTES:
        return None
    # Staged and stacked parent arrays, right all-gather and expanded k rows,
    # probe boxes, padded output/resharding and the other window's live output.
    base = (2 * 5 * (ll + rr) + (nk + 5) * rr * nd) * ng
    out = 16 * nq * npb * nk * ll * rr * nd
    fixed = 16 * (base + nq * npb * mr) + 3 * out + xi.nbytes + table_bytes + resident
    for pb in range(min(4, npb), 0, -1):
        fft = 16 * ll * mr
        if npb % pb == 0 and pb * fft <= 0.055 * budget and fixed + (2 + 5 * pb) * fft <= 0.64 * budget:
            return (nl, nr, ll * nd, rr * nd, pb), out
    return None


def _project(problem, xi, parents, mesh, grid, supports, tables, plan):
    _, _, pad_l, pad_r, _ = plan
    axes = tuple(mesh.axis_names)
    by_band = NamedSharding(mesh, P(axes))
    kernel, trim = _program(mesh, grid, supports, plan)

    def stage(a, rows):
        # Read and zero-pad only the band slice owned by each addressable device.
        # In particular, the last device can own a completely padded slice.
        def tile(index):
            start, stop, _ = index[0].indices(rows)
            block = np.asarray(a[index], dtype=np.complex128)
            tail = stop - start - len(block)
            return np.pad(block, ((0, tail), (0, 0))) if tail else block

        return device_put_process_tiles((rows, a.shape[1]), by_band, tile)

    left, right = [], []
    xi_d = padded = result = None
    try:
        # These readers index rank-local host arrays. Agree failures before
        # any rank enters the FFT program and its right-band all-gather.
        error = None
        try:
            for k in parents:
                psi = np.asarray(problem.read_psi_G(k))
                if psi.shape != tuple(problem.read_psi_G.psi_shape):
                    raise ValueError(f"inconsistent FACE parent k={k} shape {psi.shape}")
                # exact_dedup applies to orbital sampling only. Preserve both windows.
                left.append(stage(psi[slice(*problem.left), 0], pad_l))
                right.append(stage(psi[slice(*problem.right), 0], pad_r))
            xi_d = device_put_process_local(np.ascontiguousarray(xi), NamedSharding(mesh, P()))
        except Exception as exc:
            error = exc
        agree_io_error(error, path="FACE", stage="stage probe bands")
        padded = kernel(tuple(left), tuple(right), xi_d, *tables)
        result = trim(padded)
        return result
    finally:
        for a in (*left, *right, xi_d, padded):
            if a is not result:
                rf._safe_delete_arr(a)


def _prepare(problem, exact, qpts, probe_miller, xi_both, xi_val, fft_grid, nd, budget):
    """Admit both projections before staging either one."""
    nk, ng = problem.live.shape
    nq = len(qpts)
    if (nk != 9 or nq != 5 or nq * nk * ng * 3 * 8 > rp._SHARDED_STAGE_BYTES
            or any(getattr(problem, key) is not getattr(exact, key) for key in ("miller", "live", "kpts", "kq"))
            or any(x.ndim != 3 or x.shape[::2] != (nq, len(probe_miller)) or x.shape[1] % nd
                   or x.nbytes > rp._SHARDED_STAGE_BYTES for x in (xi_both, xi_val))):
        return None
    sk, ex = _metadata(problem, nk), _metadata(exact, nk)
    if sk is None or ex is None or not all(np.array_equal(a, b) for a, b in zip(sk, ex)):
        return None
    geometry = _geometry(problem, qpts, probe_miller, fft_grid, *sk)
    if geometry is None:
        return None
    grid, supports, maps = geometry
    table_bytes = sum(a.nbytes for a in maps)
    if table_bytes > rp._SHARDED_STAGE_BYTES:
        return None
    first = _plan(problem, xi_both, nd, grid, budget, table_bytes, 0)
    if first is None:
        return None
    second = _plan(exact, xi_val, nd, grid, budget, table_bytes, first[1])
    if second is None:
        return None
    return sk[0], grid, supports, maps, first[0], second[0]


def project_pair(problem, exact, qpts, probe_miller, xi_both, xi_val, *, fft_grid, mesh, card_bytes):
    """Eq. 6 couplings (q, probe, k, left, right) sharded by probe, or None for the usual k layout."""
    nd = int(mesh.devices.size)
    if nd != 4:
        return None
    budget = rf.card_bytes(mesh, card_bytes)
    prepared = error = None
    try:
        prepared = _prepare(problem, exact, qpts, probe_miller, xi_both, xi_val, fft_grid, nd, budget)
    except Exception as exc:
        error = exc
    agree_io_error(error, path="FACE", stage="plan probe bands")
    # Object identity and reader capabilities are local facts. All ranks
    # must choose the same route, batch sizes and FFT support.
    digest = np.zeros(32, np.uint8)
    if prepared is not None:
        parents, grid, supports, maps, first, second = prepared
        signature = hashlib.sha256(repr((parents, grid, first, second, xi_both.shape, xi_val.shape,
                                         tuple(a.shape for a in maps))).encode())
        for group in supports:
            for axis in group:
                signature.update(len(axis).to_bytes(8, "little"))
                signature.update(axis.tobytes())
        digest = np.frombuffer(signature.digest(), dtype=np.uint8)
    every = all_gather_processes(digest)
    if np.any(~np.any(every, axis=1)):
        return None
    if np.any(every != every[0]):
        raise ValueError("GATE refine_projection: got inconsistent band or FFT layouts across ranks, "
                         "want identical inputs before probe collectives. Check the WFN and probe settings.")

    # Lifetime is one cold setup. The stage caches only the resulting couplings.
    tables = []
    both = validation = None
    try:
        try:
            for a in maps:
                tables.append(device_put_process_local(np.ascontiguousarray(a), NamedSharding(mesh, P())))
        except Exception as exc:
            error = exc
        agree_io_error(error, path="FACE", stage="stage projection indices")
        both = _project(problem, xi_both, parents, mesh, grid, supports, tables, first)
        validation = _project(exact, xi_val, parents, mesh, grid, supports, tables, second)
        return both, validation
    finally:
        for a in tables:
            rf._safe_delete_arr(a)
        if validation is None:
            rf._safe_delete_arr(both)
