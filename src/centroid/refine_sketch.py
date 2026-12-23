"""Band sketch of the Coulomb refinement's face step and device programs of its wavefunction intake.

Host (NumPy, identical on every rank): sketch sizing & canonical QR mixing, G-space TRS (sharing
``face_projection._trs_g_gather_map``), exact-band deduplication, balanced carried-row layout, and
in-place narrowing.  Mesh: unified G-sharded :class:`ChunkMixer` / :func:`mix_band_chunks`,
row-sharded ``O(WFN / P)`` :class:`ShardedCarriedBands` with in-place :meth:`drop_sketch_rows`,
and :func:`spread_mixed` for unfolded per-process k mixing.
"""
from __future__ import annotations

import gc
import logging
import time
import numpy as np

_LOG = logging.getLogger(__name__)

SKETCH_STREAM, SKETCH_MIN, SKETCH_STEP = 4242, 32, 16
SKETCH_PAIRS_PER_POINT, SKETCH_FLOOR_PAIRS, SKETCH_KEPT = 4, 1.5, 64
MIX_CHUNK_BYTES, SPREAD_CHUNK_BYTES = 512 << 20, 512 << 20
_APPLY_CHUNK_BYTES, _HOST_STAGE_BYTES = 256 << 20, 256 << 20
_BLOCK_MIX_JAX_QR_MIN_ELEMS = 2_000_000
_DEFAULT_KEEP_HOST_BYTES, _DEFAULT_KEEP_DEVICE_BYTES = 16 << 30, 12 << 30
KEEP_HOST_BYTES, KEEP_DEVICE_BYTES = _DEFAULT_KEEP_HOST_BYTES, _DEFAULT_KEEP_DEVICE_BYTES
_PROGRAMS: dict = {}


def _jax():
    import jax
    import jax.numpy as jnp
    from jax import lax, shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P, SingleDeviceSharding
    from common.collectives import device_put_process_local, device_put_process_tiles, put_local_device_shards
    return jax, jnp, lax, shard_map, NamedSharding, P, SingleDeviceSharding, device_put_process_local, device_put_process_tiles, put_local_device_shards


def _free(*arrs) -> None:
    for a in arrs:
        if a is not None and not a.is_deleted():
            a.delete()


# ── dynamic budgets & host sketch planning ───────────────────────────────────────────────────────────────────────────
def keep_device_budget_bytes(card_bytes: float | None = None, *, fraction: float = 0.25) -> float:
    from runtime.tiles import static_cap_bytes
    scaled = float(static_cap_bytes(float(fraction), floor=1, ceil=1 << 50,
                                    budget_bytes=0 if card_bytes is None else card_bytes, snap=False, default=int(KEEP_DEVICE_BYTES)))
    return (min(float(KEEP_DEVICE_BYTES), scaled) if card_bytes else float(KEEP_DEVICE_BYTES)) if int(KEEP_DEVICE_BYTES) != _DEFAULT_KEEP_DEVICE_BYTES else scaled

def keep_host_budget_bytes(*, host_bytes: float | None = None, fraction: float = 0.25) -> float:
    if int(KEEP_HOST_BYTES) != _DEFAULT_KEEP_HOST_BYTES:
        return float(KEEP_HOST_BYTES)
    if host_bytes is None:
        try:
            from common.gpu_utils import host_bytes_per_process
            avail = float(host_bytes_per_process(1.0))
            if np.isfinite(avail) and 0.0 < avail < 1e20:
                host_bytes = avail
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            _LOG.debug("keep_host_budget_bytes: host probe unavailable (%s)", exc)
    return float(fraction) * float(host_bytes) if (host_bytes is not None and float(host_bytes) > 0.0) else float(KEEP_HOST_BYTES)

def parse_sketch(text):
    if text is None or str(text).strip() == "":
        return None
    try:
        parts = [int(x) for x in str(text).split(",")]
    except ValueError:
        parts = []
    if len(parts) != 3 or min(parts) < 0:
        raise ValueError(f"--refine-sketch takes three non-negative integers L,O,V; got {text!r}")
    return tuple(parts)

def _sketch_k(n_points: int, n_k: int, pairs_per_pt: float) -> int:
    n, nk, k = max(int(n_points), 1), max(int(n_k), 1), SKETCH_MIN
    while k * 3 * k * nk < pairs_per_pt * n:
        k += SKETCH_STEP
    return k

def default_sketch(n_points: int, n_k: int) -> tuple[int, int, int]:
    k = _sketch_k(n_points, n_k, SKETCH_PAIRS_PER_POINT)
    return k, k, 2 * k

def sketch_kept_for_problem(n_points: int | None, n_k: int) -> int:
    floor = int(SKETCH_KEPT)
    return floor if (n_points is None or int(n_points) <= 0) else max(floor, int(default_sketch(int(n_points), max(1, int(n_k)))[0]))

def floor_sketch(n_points: int, n_k: int) -> int:
    return _sketch_k(n_points, n_k, SKETCH_FLOOR_PAIRS)

def pairs_per_point(n_k: int, n_left: int, n_right: int, n_points: int) -> float:
    return float(int(n_k) * int(n_left) * int(n_right)) / float(max(int(n_points), 1))

def fitted_sketch(n_points: int, n_k: int, fits) -> tuple[tuple[int, int, int], int | None]:
    k_rule = default_sketch(n_points, n_k)[0]
    k_floor, k = min(k_rule, floor_sketch(n_points, n_k)), k_rule
    while k > k_floor and not fits((k, k, 2 * k)):
        k -= SKETCH_STEP
    return (k, k, 2 * k), (k_rule if k < k_rule else None)

def sketch_plan_counts(left, right, n_occ: int, sizes):
    (l0, l1), (r0, r1) = (int(v) for v in left), (int(v) for v in right)
    o1, (k_l, k_o, k_v) = min(max(int(n_occ), r0), r1), (int(k) for k in sizes)
    keep = max(l1, o1)
    if k_l == 0 and k_o == 0 and l0 == r0 and 0 < k_v < r1 - keep:
        return [(l0, keep, None), (keep, keep, None), (keep, r1, k_v)], (0, l1 - l0), (0, keep - l0 + k_v), o1 - l0
    specs = [(lo, hi, k if 0 < k < hi - lo else None) for (lo, hi), k in zip(((l0, l1), (r0, o1), (o1, r1)), (k_l, k_o, k_v))]
    n_l, n_o, n_v = (max(hi - lo, 0) if sk is None else sk for lo, hi, sk in specs)
    return specs, (0, n_l), (n_l, n_l + n_o + n_v), n_l + n_o

def sketch_plan(left, right, n_occ: int, sizes, *, seed: int, real: bool = False):
    specs, left_sk, right_sk, n_occ_sk = sketch_plan_counts(left, right, n_occ, sizes)
    return [(lo, hi, None if kb is None else block_mix(seed, i, hi - lo, kb, real=real)) for i, (lo, hi, kb) in enumerate(specs)], left_sk, right_sk, n_occ_sk

def _canon_qr_q(q, r, xp):
    d = xp.diag(r)
    ad = xp.abs(d)
    return q * xp.where(ad == 0.0, xp.ones_like(d), d / xp.where(ad == 0.0, 1.0, ad))[None, :]

def _qr_q_reduced(a: np.ndarray) -> np.ndarray:
    """Reduced QR Q-factor of ``a (n, k)`` with canonical ``diag(R) >= 0`` and cross-rank agreement."""
    arr = np.asarray(a)
    if int(arr.size) >= _BLOCK_MIX_JAX_QR_MIN_ELEMS:
        q_host, jax_ok, is_multi = None, False, False
        try:
            import jax
            import jax.numpy as jnp
            is_multi = int(jax.process_count()) > 1
            if bool(getattr(jax.config, "jax_enable_x64", False)):
                a_d, q_d, r_d, q_c = jnp.asarray(arr), None, None, None
                try:
                    q_d, r_d = jnp.linalg.qr(a_d, mode="reduced")
                    q_c = _canon_qr_q(q_d, r_d, jnp)
                    q_host, jax_ok = np.asarray(jax.device_get(q_c), dtype=arr.dtype), True
                finally:
                    _free(*(b for b in (q_c, q_d, r_d, a_d) if isinstance(b, jax.Array)))
        except (ImportError, RuntimeError, ValueError) as exc:
            _LOG.debug("_qr_q_reduced: JAX QR fallback to NumPy (%s: %s)", type(exc).__name__, exc)
            q_host, jax_ok = None, False
        if is_multi:
            from common.collectives import all_gather_processes
            if bool(np.all(np.asarray(all_gather_processes(np.asarray([int(jax_ok)], dtype=np.int32)), dtype=np.int32) == 1)) and q_host is not None:
                return q_host
        elif jax_ok and q_host is not None:
            return q_host
    q, r = np.linalg.qr(arr, mode="reduced")
    return np.asarray(_canon_qr_q(q, r, np), dtype=arr.dtype)

def block_mix(seed: int, block: int, n: int, k: int, *, real: bool = False) -> np.ndarray:
    rng, scale = np.random.default_rng([int(seed) + SKETCH_STREAM, int(block)]), np.sqrt(int(n) / float(k))
    if real:
        return (scale * _qr_q_reduced(rng.standard_normal((int(k), int(n))).T).T).astype(np.complex128)
    g = rng.standard_normal((int(k), int(n), 2))
    return scale * _qr_q_reduced((g[..., 0] + 1j * g[..., 1]).T).conj().T

def apply_trs_G(psi_k: np.ndarray, miller_src: np.ndarray, live_src: np.ndarray, k_src: np.ndarray,
                miller_dst: np.ndarray, live_dst: np.ndarray, k_dst: np.ndarray) -> np.ndarray:
    """Exact time-reversal ``T`` in G-space (``ns=1, 2, 4``), sharing ``face_projection._trs_g_gather_map``."""
    from .face_projection import _trs_g_gather_map
    psi_k = np.asarray(psi_k, dtype=np.complex128)
    src_idx, valid_dst, _ = _trs_g_gather_map(miller_src, live_src, k_src, miller_dst, live_dst, k_dst)
    c, ns = np.conj(psi_k[:, :, src_idx[valid_dst]]), int(psi_k.shape[1])
    if ns in (2, 4):
        c = c[:, [1, 0] if ns == 2 else [1, 0, 3, 2], :] * np.asarray([1.0, -1.0] * (ns // 2), dtype=np.float64)[None, :, None]
    out = np.zeros_like(psi_k)
    out[:, :, valid_dst] = c
    return out

def trs_pair_trim_blocks(psi_k: np.ndarray, blocks, miller_k: np.ndarray, live_k: np.ndarray, kvec: np.ndarray) -> np.ndarray:
    out, pos = np.array(psi_k, dtype=np.complex128, copy=True), 0
    for lo, hi, mix in blocks:
        if hi <= lo:
            continue
        k_blk = (hi - lo) if mix is None else int(mix.shape[0])
        if mix is not None and k_blk >= 2 and k_blk % 2 == 0:
            half = k_blk // 2
            out[pos + half:pos + k_blk] = apply_trs_G(out[pos:pos + half], miller_k, live_k, kvec, miller_k, live_k, kvec)
        pos += k_blk
    return out

def apply_sketch(psi_k, blocks, *, on_device: bool = False) -> np.ndarray:
    if not on_device:
        return np.concatenate([psi_k[lo:hi] if mix is None else np.tensordot(mix, psi_k[lo:hi], axes=(1, 0))
                               for lo, hi, mix in blocks if hi > lo], axis=0)
    nb, ns, ng = (int(v) for v in psi_k.shape)
    dst = np.zeros((sum((hi - lo) if m is None else int(m.shape[0]) for lo, hi, m in blocks if hi > lo), ns, ng), dtype=np.complex128)
    _mix_k_chunked_on_device(lambda _k, a, b: psi_k[a:b], 0, blocks, np.empty(0, dtype=np.int64), nb, ns, ng,
                             max(1, min(nb, int(_APPLY_CHUNK_BYTES // max(1, ns * ng * 16)))), dst)
    return dst

def mix_matrix(blocks, n_band: int) -> np.ndarray:
    rows = []
    for lo, hi, mix in blocks:
        if hi > lo:
            m = np.zeros(((hi - lo) if mix is None else int(mix.shape[0]), int(n_band)), dtype=np.complex128)
            if mix is None:
                m[np.arange(hi - lo), np.arange(lo, hi)] = 1.0
            else:
                m[:, lo:hi] = mix
            rows.append(m)
    return np.concatenate(rows, axis=0)

def exact_bands(left, right, n_occ: int, near=None) -> tuple[np.ndarray, np.ndarray]:
    (l0, l1), (r0, r1) = (int(v) for v in left), (int(v) for v in right)
    o1, mask = min(max(int(n_occ), r0), r1), (None if near is None else np.asarray(near, dtype=bool).reshape(-1))
    if mask is not None and mask.shape != (l1 - l0,):
        raise ValueError(f"the near-gap mask has {mask.shape} entries for a left window of {l1 - l0} bands")
    return (np.arange(l0, l1) if mask is None or not mask.any() else l0 + np.flatnonzero(mask)).astype(np.int64), np.arange(r0, o1, dtype=np.int64)

def unique_exact_bands(judged, occupied) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    j_l, o_l = np.asarray(judged, dtype=np.int64).reshape(-1).tolist(), np.asarray(occupied, dtype=np.int64).reshape(-1).tolist()
    uniq = list(dict.fromkeys(j_l + o_l))
    pos, j_first = {b: i for i, b in enumerate(uniq)}, {b: i for i, b in reversed(list(enumerate(j_l)))}
    oij = np.array([j_first[b] for b in o_l], dtype=np.int64) if all(b in j_first for b in o_l) else None
    return np.asarray(uniq, dtype=np.int64), np.array([pos[b] for b in j_l], dtype=np.int64), np.array([pos[b] for b in o_l], dtype=np.int64), oij

def carried_rows(blocks, n_band: int, bands) -> np.ndarray:
    bands = np.asarray(bands, dtype=np.int64).reshape(-1)
    keep = np.zeros((len(bands), int(n_band)), dtype=np.complex128)
    keep[np.arange(len(bands)), bands] = 1.0
    return np.concatenate([mix_matrix(blocks, n_band), keep], axis=0)

def balanced_carried_rows(blocks, n_band: int, unique_bands, n_dev: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-balanced ``(n_sk + n_u, n_band)`` placing each device's exact rows at front and sketch at tail."""
    m_sk, ub = mix_matrix(blocks, n_band), np.asarray(unique_bands, dtype=np.int64).reshape(-1)
    n_sk, n_u, nd = int(m_sk.shape[0]), int(ub.size), max(1, int(n_dev))
    m_ex = np.zeros((n_u, int(n_band)), dtype=np.complex128)
    if n_u > 0:
        m_ex[np.arange(n_u), ub] = 1.0
    if nd <= 1 or n_sk == 0 or n_u == 0:
        return np.concatenate([m_sk, m_ex], axis=0), np.arange(n_sk, dtype=np.int64), n_sk + np.arange(n_u, dtype=np.int64)
    raw_n = n_sk + n_u
    rpd = -(-raw_n // nd)
    caps = [max(0, min(raw_n, (d + 1) * rpd) - d * rpd) for d in range(nd)]
    ex_cnt, rem = [0] * nd, n_u
    while rem > 0:
        for d in range(nd):
            if rem > 0 and ex_cnt[d] < caps[d]:
                ex_cnt[d], rem = ex_cnt[d] + 1, rem - 1
    m_out, sk_p, ex_p, ex_c, sk_c = np.zeros((raw_n, int(n_band)), dtype=np.complex128), np.empty(n_sk, dtype=np.int64), np.empty(n_u, dtype=np.int64), 0, 0
    for d, (cap, ne) in enumerate(zip(caps, ex_cnt)):
        base, ns_d = d * rpd, cap - ne
        if ne > 0:
            m_out[base:base + ne], ex_p[ex_c:ex_c + ne], ex_c = m_ex[ex_c:ex_c + ne], np.arange(base, base + ne, dtype=np.int64), ex_c + ne
        if ns_d > 0:
            m_out[base + ne:base + cap], sk_p[sk_c:sk_c + ns_d], sk_c = m_sk[sk_c:sk_c + ns_d], np.arange(base + ne, base + cap, dtype=np.int64), sk_c + ns_d
    return m_out, sk_p, ex_p

def narrow_reason(blocks_kept, blocks, *, allow_exact_to_sketch: bool = True) -> str | None:
    for name, (lo_k, hi_k, mk), (lo, hi, m) in zip(("left", "occupied", "empty"), blocks_kept, blocks):
        if (lo_k, hi_k) != (lo, hi):
            return f"the {name} block spans bands [{lo}, {hi}), the kept one [{lo_k}, {hi_k})"
        if hi <= lo:
            continue
        if mk is None:
            if (not allow_exact_to_sketch) and m is not None:
                return f"the {name} block was kept exact ({hi - lo} bands) and wants {int(m.shape[0])} mixed combinations (row-sharded narrow_view is slice-only)"
            continue
        if m is None:
            return f"the {name} block is wanted exact and was kept as {int(mk.shape[0])} combinations"
        kk, k = int(mk.shape[0]), int(m.shape[0])
        if k > kk:
            return f"the {name} block wants {k} combinations, more than the {kk} kept"
        first = np.sqrt(kk / float(k)) * mk[:k]
        if not np.allclose(m, first, rtol=0.0, atol=1e-9 * float(np.abs(first).max())):
            return f"the {name} block's combinations are not the first {k} of the {kk} kept"
    return None

def narrow_kept(kept: np.ndarray, blocks_kept, blocks) -> int:
    src = dst = 0
    for (lo, hi, mk), (_, _, m) in zip(blocks_kept, blocks):
        n = hi - lo
        if n <= 0:
            continue
        rk, rt = (n if mk is None else int(mk.shape[0])), (n if m is None else int(m.shape[0]))
        for i in range(kept.shape[0]):
            if mk is not None:
                sc = np.sqrt(rk / float(rt))
                if sc != 1.0 or dst != src:
                    step = rt if dst == src else src - dst
                    for j in range(0, rt, step):
                        ln = min(step, rt - j)
                        np.multiply(kept[i, src + j:src + j + ln], sc, out=kept[i, dst + j:dst + j + ln])
            elif m is not None:
                kept[i, dst:dst + rt] = np.tensordot(m, kept[i, src:src + n], axes=(1, 0))
            elif dst != src:
                kept[i, dst:dst + n] = kept[i, src:src + n].copy()
        src, dst = src + rk, dst + rt
    return dst

def chunk_plan(n_k: int, n_band: int, n_rows: int, n_s: int, n_g: int, n_dev: int, chunk_bytes: int = MIX_CHUNK_BYTES) -> tuple[int, int]:
    cap = max(1, int(chunk_bytes) // max(1, int(n_rows) * int(n_s) * int(n_g) * 16))
    kc = max(d for d in range(1, int(n_k) + 1) if int(n_k) % d == 0 and d <= cap)
    return kc, min(int(n_band), max(1, int(chunk_bytes) // max(1, kc * int(n_s) * int(n_g) * 16)) * max(1, int(n_dev)))

def process_local_device_ordinals(mesh) -> list[int]:
    import jax
    ords = [i for i, d in enumerate(mesh.devices.flat) if d.process_index == jax.process_index()]
    return ords if ords else [0]


# ── compiled device programs (cached in _PROGRAMS; zero module-level jax.jit) ────────────────────────────────────────
def _smap_jit(mesh, fn, in_specs, out_specs, *, donate=()):
    jax, _, _, shard_map, *_ = _jax()
    sm = shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False)
    return jax.jit(sm, donate_argnums=donate) if donate else jax.jit(sm)

def _dense_tile_add(acc, mix, x, off, rb: int, ns_i: int, ng_i: int, row_axis: int):
    _, jnp, lax, *_ = _jax()
    part = jnp.einsum("sb,kbr->ksr", mix, x.reshape(x.shape[0], x.shape[1], ns_i * ng_i)).reshape(x.shape[0], rb, ns_i, ng_i)
    return lax.dynamic_update_slice_in_dim(acc, lax.dynamic_slice_in_dim(acc, off, rb, axis=row_axis) + (part[None] if row_axis == 2 else part), off, axis=row_axis)

def _mix_programs(mesh, k_chunk: int, n_rows: int, n_s: int, n_g: int, r_blk: int | None = None):
    rb = int(n_rows) if r_blk is None else int(r_blk)
    key = ("mix", mesh, int(k_chunk), int(n_rows), int(n_s), int(n_g), rb)
    if key not in _PROGRAMS:
        jax, jnp, _, _, NamedSharding, P, *_ = _jax()
        from common.collectives import ordered_psum
        axes, n_dev, ns_i, ng_i = tuple(mesh.axis_names), int(mesh.devices.size), int(n_s), int(n_g)
        by_dev = P(axes)
        _PROGRAMS[key] = (
            jax.jit(lambda: jnp.zeros((n_dev, int(k_chunk), int(n_rows), ns_i, ng_i), jnp.complex128), out_shardings=NamedSharding(mesh, by_dev)),
            _smap_jit(mesh, lambda a, m, x, o: _dense_tile_add(a, m, x, o, rb, ns_i, ng_i, 2), (by_dev, P(None, axes), P(None, axes, None, None), P()), by_dev, donate=(0,)),
            _smap_jit(mesh, lambda a, x, i, mk: a.at[:, :, i].add(jnp.where(mk[None, :, None, None], x, jnp.zeros_like(x))[None]), (by_dev, P(None, axes, None, None), P(axes), P(axes)), by_dev, donate=(0,)),
            _smap_jit(mesh, lambda a: ordered_psum(a[0], axes) if n_dev > 1 else a[0], (by_dev,), P()),
        )
    return _PROGRAMS[key]

def _mix_sharded_g_programs(mesh, k_chunk: int, n_rows_pad: int, n_s: int, n_g: int, r_blk: int, r_step: int | None = None):
    import lxkit
    n_dev = int(mesh.devices.size)
    rpd = int(n_rows_pad) // n_dev
    rs = rpd if r_step is None else max(1, min(rpd, int(r_step)))
    key = ("mix_sharded_g", mesh, int(k_chunk), int(n_rows_pad), int(n_s), int(n_g), int(r_blk), rs)
    if key not in _PROGRAMS:
        jax, jnp, lax, _, NamedSharding, P, *_ = _jax()
        axes, ng_i, ns_i, rb = tuple(mesh.axis_names), int(n_g), int(n_s), int(r_blk)
        ng_pad = -(-ng_i // n_dev) * n_dev
        ng_loc, g_sp, row_sp, rep_sp = ng_pad // n_dev, P(None, None, None, axes), P(None, axes, None, None), P()
        def _b2g(arr):
            x = jnp.pad(arr, ((0, 0), (0, 0), (0, 0), (0, ng_pad - ng_i))) if ng_pad > ng_i else arr
            return lxkit.all_to_all(x, axes, split_axis=3, concat_axis=1, tiled=True) if n_dev > 1 else x
        def _g2r(acc, r0):
            sl = lax.dynamic_slice_in_dim(acc.reshape(acc.shape[0], n_dev, rpd, ns_i, ng_loc), r0, rs, axis=2).reshape(acc.shape[0], n_dev * rs, ns_i, ng_loc)
            return (lxkit.all_to_all(sl, axes, split_axis=1, concat_axis=3, tiled=True) if n_dev > 1 else sl)[:, :, :, :ng_i]
        _PROGRAMS[key] = (
            jax.jit(lambda: jnp.zeros((int(k_chunk), int(n_rows_pad), ns_i, ng_pad), jnp.complex128), out_shardings=NamedSharding(mesh, g_sp)),
            _smap_jit(mesh, _b2g, (row_sp,), g_sp),
            _smap_jit(mesh, lambda a, m, x, o: _dense_tile_add(a, m, x, o, rb, ns_i, ng_loc, 1), (g_sp, rep_sp, g_sp, rep_sp), g_sp, donate=(0,)),
            _smap_jit(mesh, lambda a, x, i, mk: a.at[:, i].add(jnp.where(mk[None, :, None, None], x, jnp.zeros_like(x))), (g_sp, g_sp, rep_sp, rep_sp), g_sp, donate=(0,)),
            _smap_jit(mesh, _g2r, (g_sp, rep_sp), row_sp),
        )
    return _PROGRAMS[key]

def _psum_row_slab_program(mesh):
    key = ("psum_row_slab", mesh)
    if key not in _PROGRAMS:
        _, _, _, _, _, P, *_ = _jax()
        from common.collectives import ordered_psum
        axes, n_dev = tuple(mesh.axis_names), int(mesh.devices.size)
        _PROGRAMS[key] = _smap_jit(mesh, lambda s: ordered_psum(s[0], axes) if n_dev > 1 else s[0], P(axes), P())
    return _PROGRAMS[key]

def _grid_slot_update_program(dev=None):
    del dev
    key = ("grid_slot_upd",)
    if key not in _PROGRAMS:
        jax, _, lax, *_ = _jax()
        _PROGRAMS[key] = jax.jit(lambda dst, src, si, ci: lax.dynamic_update_slice(dst, src[None], (si, 0, 0, 0, ci)), donate_argnums=(0,))
    return _PROGRAMS[key]

def _spread_real_k_program(mesh, n_k: int, nk_loc: int, *, strided: bool = False):
    key = ("spread_real_k", mesh, int(n_k), int(nk_loc), bool(strided))
    if key not in _PROGRAMS:
        _, jnp, lax, _, _, P, *_ = _jax()
        axes, nk_i, nkl_i, n_dev, use_s = tuple(mesh.axis_names), int(n_k), int(nk_loc), int(mesh.devices.size), bool(strided)
        def _local(x_loc):
            if n_dev <= 1:
                return x_loc[:nk_i]
            rank = jnp.int32(0)
            for ax in axes:
                rank = rank * jnp.int32(int(mesh.shape[ax])) + lax.axis_index(ax)
            z = jnp.zeros_like(x_loc[0])
            def _one(_, ki):
                own, sl = (ki % n_dev, ki // n_dev) if use_s else (ki // nkl_i, ki % nkl_i)
                return None, lax.psum(jnp.where(rank == own, x_loc[sl], z), axes)  # exact-reduce: single owning rank per k, zeros elsewhere
            return lax.scan(_one, None, jnp.arange(nk_i, dtype=jnp.int32), unroll=1)[1]
        _PROGRAMS[key] = _smap_jit(mesh, _local, P(axes), P())
    return _PROGRAMS[key]

def _dev_axis_ranges(sharding, shape: tuple[int, ...], axis: int) -> list[tuple]:
    lim = int(shape[axis])
    return [(dev, 0 if idx[axis].start is None else int(idx[axis].start), lim if idx[axis].stop is None else int(idx[axis].stop))
            for dev, idx in sharding.addressable_devices_indices_map(shape).items()]

def _stack_dev_chunks(per_k: list[list]):
    import jax.numpy as jnp
    ks = []
    for s in per_k:
        if len(s) == 1:
            ks.append(s[0])
        else:
            ks.append(jnp.concatenate(s, axis=0))
            _free(*s)
    out = jnp.stack(ks, axis=0)
    _free(*ks)
    return out


# ── row-sharded host storage (O(WFN / P) host RAM) ───────────────────────────────────────────────────────────────────
class ShardedCarriedBands:
    """Host storage for carried bands sharded along the row axis across ``P`` ranks: ``O(WFN / P)`` RAM."""

    def __init__(self, local_data: np.ndarray, *, n_rows: int, rows_per_dev: int, mesh, local_ords: list[int],
                 row_map: np.ndarray | None = None, row_scale: np.ndarray | None = None, raw_n_rows: int | None = None,
                 unique_exact_bands: np.ndarray | None = None, judged_in_unique: np.ndarray | None = None,
                 occ_in_unique: np.ndarray | None = None, occ_in_judged: np.ndarray | None = None,
                 exact_unique_offset: int | None = None, exact_phys_rows: np.ndarray | None = None):
        _i64 = lambda v: None if v is None else np.asarray(v, dtype=np.int64)
        self.local_data, self.mesh, self.local_ords = local_data, mesh, list(local_ords)
        self.n_k, self.n_s, self.n_g = int(local_data.shape[0]), int(local_data.shape[2]), int(local_data.shape[3])
        self.n_rows, self.raw_n_rows, self.rows_per_dev = int(n_rows), int(n_rows if raw_n_rows is None else raw_n_rows), int(rows_per_dev)
        self.n_dev = int(mesh.devices.size)
        self.n_rows_pad = self.n_dev * self.rows_per_dev
        self.row_map, self.row_scale = _i64(row_map), (None if row_scale is None else np.asarray(row_scale, dtype=np.float64))
        self.unique_exact_bands, self.judged_in_unique = _i64(unique_exact_bands), _i64(judged_in_unique)
        self.occ_in_unique, self.occ_in_judged = _i64(occ_in_unique), _i64(occ_in_judged)
        self.exact_unique_offset = None if exact_unique_offset is None else int(exact_unique_offset)
        self.exact_phys_rows, self._sketch_dropped = _i64(exact_phys_rows), False

    @property
    def shape(self) -> tuple[int, int, int, int]: return (self.n_k, self.n_rows, self.n_s, self.n_g)
    @property
    def host_bytes(self) -> int: return int(self.local_data.nbytes)
    @property
    def n_exact_unique(self) -> int: return 0 if self.unique_exact_bands is None else int(len(self.unique_exact_bands))

    def _view(self, n_rows: int, row_map: np.ndarray, row_scale: np.ndarray, **overrides) -> "ShardedCarriedBands":
        meta = {"unique_exact_bands": self.unique_exact_bands, "judged_in_unique": self.judged_in_unique,
                "occ_in_unique": self.occ_in_unique, "occ_in_judged": self.occ_in_judged,
                "exact_unique_offset": self.exact_unique_offset, "exact_phys_rows": self.exact_phys_rows} | overrides
        return ShardedCarriedBands(self.local_data, n_rows=int(n_rows), rows_per_dev=self.rows_per_dev, mesh=self.mesh,
                                   local_ords=self.local_ords, row_map=row_map, row_scale=row_scale, raw_n_rows=self.raw_n_rows, **meta)

    def _local_row_hits(self, r0: int, r1: int):
        rm = np.arange(r0, r1, dtype=np.int64) if self.row_map is None else self.row_map[r0:r1]
        sc = None if self.row_scale is None else self.row_scale[r0:r1]
        for di, oi in enumerate(self.local_ords):
            g_lo, g_hi = oi * self.rows_per_dev, min(self.raw_n_rows, (oi + 1) * self.rows_per_dev)
            hit = np.flatnonzero((rm >= g_lo) & (rm < g_hi))
            yield di, oi, hit, di * self.rows_per_dev + (rm[hit] - g_lo), (None if sc is None else sc[hit])

    def _iter_k_chunks(self, k_slots, r0: int, r1: int, *, k_is_conj=None, k_src_full=None, k_dst_full=None,
                       miller=None, live=None, kpts=None, chunk_bytes: int | None = None, force_collective: bool = False, apply_trs_pred=None):
        r0, r1 = int(r0), int(r1)
        b_step = max(1, min(r1 - r0, int((_HOST_STAGE_BYTES if chunk_bytes is None else int(chunk_bytes)) // max(1, self.n_s * self.n_g * 16))))
        for pos, sl in enumerate(k_slots):
            do_trs = k_is_conj is not None and bool(k_is_conj[pos]) and miller is not None and live is not None and (apply_trs_pred is None or bool(apply_trs_pred(pos)))
            k_src, k_dst = (int(k_src_full[pos]), int(k_dst_full[pos])) if do_trs else (0, 0)
            for b0 in range(r0, r1, b_step):
                b1 = min(r1, b0 + b_step)
                ch = self.gather_rows_lockstep(int(sl), b0, b1, force_collective=force_collective)
                if do_trs:
                    ch = apply_trs_G(ch, miller[k_src], live[k_src], kpts[k_src], miller[k_dst], live[k_dst], kpts[k_dst])
                yield pos, b0, b1, ch

    def with_exact_dedup(self, n_sketch: int, unique_bands, judged_in_unique, occ_in_unique,
                         *, occ_in_judged=None, sketch_phys=None, exact_phys=None) -> "ShardedCarriedBands":
        n_sk, ub = int(n_sketch), np.asarray(unique_bands, dtype=np.int64).reshape(-1)
        jm, om = np.asarray(judged_in_unique, dtype=np.int64).reshape(-1), np.asarray(occ_in_unique, dtype=np.int64).reshape(-1)
        if occ_in_judged is None:
            jp = {int(u): i for i, u in enumerate(jm)}
            oij = np.array([jp[int(u)] for u in om], dtype=np.int64) if all(int(u) in jp for u in om) else None
        else:
            oij = np.asarray(occ_in_judged, dtype=np.int64).reshape(-1)
        if sketch_phys is not None and exact_phys is not None:
            sk_m, ex_p = np.asarray(sketch_phys, dtype=np.int64).reshape(-1), np.asarray(exact_phys, dtype=np.int64).reshape(-1)
            sk_s, ex_s, raw_off = np.ones(len(sk_m)), np.ones(len(ex_p)), (int(ex_p[0]) if len(ex_p) else 0)
        elif self.row_map is None:
            sk_m, ex_p, sk_s, ex_s, raw_off = np.arange(n_sk, dtype=np.int64), n_sk + np.arange(len(ub), dtype=np.int64), np.ones(n_sk), np.ones(len(ub)), n_sk
        else:
            sk_m, sk_s, ex_p, ex_s = self.row_map[:n_sk], self.row_scale[:n_sk], self.row_map[n_sk:n_sk + len(ub)], self.row_scale[n_sk:n_sk + len(ub)]
            raw_off = int(self.row_map[n_sk]) if len(ub) else n_sk
        rm, rs = np.concatenate([sk_m, ex_p[jm], ex_p[om]]), np.concatenate([sk_s, ex_s[jm], ex_s[om]])
        return self._view(len(rm), rm, rs, unique_exact_bands=ub, judged_in_unique=jm, occ_in_unique=om,
                          occ_in_judged=oij, exact_unique_offset=raw_off, exact_phys_rows=ex_p)

    def unique_exact_view(self) -> "ShardedCarriedBands":
        if self.unique_exact_bands is None or self.exact_unique_offset is None:
            raise ValueError("ShardedCarriedBands carries no deduplicated exact-band metadata")
        n_u, off = int(len(self.unique_exact_bands)), int(self.exact_unique_offset)
        rm = np.asarray(self.exact_phys_rows, dtype=np.int64) if self.exact_phys_rows is not None else np.arange(off, off + n_u, dtype=np.int64)
        return self._view(n_u, rm, np.ones(n_u, dtype=np.float64), exact_phys_rows=rm)

    def drop_sketch_rows(self, n_sketch: int) -> int:
        """Compact ``local_data`` in place to retain ONLY exact rows; tombstone evicted sketch rows with ``-1``."""
        n_sk = int(n_sketch)
        if self._sketch_dropped or n_sk <= 0 or n_sk >= self.n_rows:
            return 0
        old_rpd, old_bytes = int(self.rows_per_dev), int(self.local_data.nbytes)
        rm_cur = np.arange(self.n_rows, dtype=np.int64) if self.row_map is None else self.row_map.copy()
        rs_cur = np.ones(self.n_rows, dtype=np.float64) if self.row_scale is None else self.row_scale.copy()
        ex_phys = {int(p) for p in rm_cur[n_sk:] if int(p) >= 0} | ({int(p) for p in self.exact_phys_rows if int(p) >= 0} if self.exact_phys_rows is not None else set())
        kept_by_dev: list[list[int]] = [[] for _ in range(self.n_dev)]
        for p in sorted(ex_phys):
            if 0 <= p // old_rpd < self.n_dev:
                kept_by_dev[p // old_rpd].append(p % old_rpd)
        new_rpd = max((len(v) for v in kept_by_dev), default=0)
        if new_rpd <= 0 or new_rpd >= old_rpd:
            return 0
        remap = {d * old_rpd + ol: d * new_rpd + nl for d in range(self.n_dev) for nl, ol in enumerate(kept_by_dev[d])}
        n_loc, elem = len(self.local_ords), self.n_s * self.n_g
        new_shape = (self.n_k, n_loc * new_rpd, self.n_s, self.n_g)
        if isinstance(self.local_data, np.ndarray) and self.local_data.flags.owndata and self.local_data.flags.c_contiguous:
            gc.collect()
            flat = self.local_data.reshape(-1)
            for k in range(self.n_k):
                for di, oi in enumerate(self.local_ords):
                    sd, dd, kept = (k * n_loc + di) * old_rpd, (k * n_loc + di) * new_rpd, kept_by_dev[oi]
                    for j, ol in enumerate(kept):
                        if dd + j != sd + ol:
                            flat[(dd + j) * elem:(dd + j + 1) * elem] = flat[(sd + ol) * elem:(sd + ol + 1) * elem]
                    if len(kept) < new_rpd:
                        flat[(dd + len(kept)) * elem:(dd + new_rpd) * elem] = 0.0
            del flat
            try:
                self.local_data.resize(new_shape, refcheck=True)
            except ValueError:
                self.local_data = np.ascontiguousarray(self.local_data.reshape(-1)[:int(np.prod(new_shape))].reshape(new_shape))
        else:
            new_arr = np.zeros(new_shape, dtype=self.local_data.dtype)
            for di, oi in enumerate(self.local_ords):
                for j, ol in enumerate(kept_by_dev[oi]):
                    new_arr[:, di * new_rpd + j] = self.local_data[:, di * old_rpd + ol]
            self.local_data = new_arr
        new_rm = np.full(self.n_rows, -1, dtype=np.int64)
        new_rm[n_sk:] = [remap[int(p)] for p in rm_cur[n_sk:]]
        self.row_map, self.row_scale = new_rm, rs_cur
        ex_src = (self.exact_phys_rows if self.exact_phys_rows is not None
                  else (np.arange(self.exact_unique_offset, self.exact_unique_offset + len(self.unique_exact_bands), dtype=np.int64)
                        if self.unique_exact_bands is not None and self.exact_unique_offset is not None else None))
        if ex_src is not None:
            self.exact_phys_rows = np.array([remap[int(p)] for p in ex_src], dtype=np.int64)
            self.exact_unique_offset = int(self.exact_phys_rows[0]) if len(self.exact_phys_rows) else 0
        self.rows_per_dev, self.raw_n_rows, self.n_rows_pad, self._sketch_dropped = new_rpd, self.n_dev * new_rpd, self.n_dev * new_rpd, True
        freed = max(0, old_bytes - int(self.local_data.nbytes))
        if freed > 0:
            try:
                from common.collectives import _maybe_trim_host_heap
                _maybe_trim_host_heap(freed)
            except (ImportError, AttributeError) as exc:
                _LOG.debug("drop_sketch_rows: host heap trim unavailable (%s)", exc)
        return freed

    def narrow_view(self, kept_blocks, target_blocks, exact_at: int) -> tuple["ShardedCarriedBands", int, int]:
        why = narrow_reason(kept_blocks, target_blocks, allow_exact_to_sketch=False)
        if why is not None:
            raise ValueError(why)
        src_idx, scales, src = [], [], 0
        for (lo, hi, mk), (_, _, mt) in zip(kept_blocks, target_blocks):
            if hi <= lo:
                continue
            rk, rt = ((hi - lo) if mk is None else int(mk.shape[0])), ((hi - lo) if mt is None else int(mt.shape[0]))
            sc = 1.0 if (mk is None or rt == rk) else float(np.sqrt(rk / float(rt)))
            src_idx.extend(p if self.row_map is None else int(self.row_map[p]) for p in range(src, src + rt))
            scales.extend(sc if self.row_scale is None else sc * float(self.row_scale[p]) for p in range(src, src + rt))
            src += rk
        n_sk_new = len(src_idx)
        src_idx.extend(p if self.row_map is None else int(self.row_map[p]) for p in range(int(exact_at), self.n_rows))
        scales.extend(1.0 if self.row_scale is None else float(self.row_scale[p]) for p in range(int(exact_at), self.n_rows))
        return self._view(len(src_idx), np.asarray(src_idx, dtype=np.int64), np.asarray(scales, dtype=np.float64)), n_sk_new, n_sk_new

    def gather_rows_lockstep(self, k: int, r0: int, r1: int, *, force_collective: bool = False) -> np.ndarray:
        """Lockstep all-gather of ONLY global rows ``[r0, r1)`` of ``k`` in ``<= _HOST_STAGE_BYTES`` strips."""
        jax, _, _, _, NamedSharding, P, SingleDeviceSharding, put_local, _, put_shards = _jax()
        k, r0, r1 = int(k), int(r0), int(r1)
        count = max(0, r1 - r0)
        if count == 0:
            return np.zeros((0, self.n_s, self.n_g), dtype=np.complex128)
        if self.row_map is not None and np.any(self.row_map[r0:r1] < 0):
            raise RuntimeError(f"ShardedCarriedBands.gather_rows_lockstep: requested rows [{r0}, {r1}) include sketched rows already evicted after NUFFT grid construction")
        if (not force_collective) and jax.process_count() == 1 and len(self.local_ords) == self.n_dev:
            if self.row_map is None:
                return np.ascontiguousarray(self.local_data[k, r0:r1])
            out, sc = np.ascontiguousarray(self.local_data[k, self.row_map[r0:r1]]), self.row_scale[r0:r1]
            return out * sc[:, None, None] if np.any(sc != 1.0) else out
        by_dev, psum_fn, flat_devs = NamedSharding(self.mesh, P(tuple(self.mesh.axis_names))), _psum_row_slab_program(self.mesh), list(self.mesh.devices.flat)
        b_step = max(1, min(count, int(_HOST_STAGE_BYTES // max(1, self.n_s * self.n_g * 16))))
        out, k_data = np.empty((count, self.n_s, self.n_g), dtype=np.complex128), self.local_data[k]
        for b0 in range(r0, r1, b_step):
            b1 = min(r1, b0 + b_step)
            m, dev_shards = b1 - b0, []
            for _, oi, hit, loc_idx, sc_h in self._local_row_hits(b0, b1):
                buf = np.zeros((1, m, self.n_s, self.n_g), dtype=np.complex128)
                if hit.size:
                    vals = k_data[loc_idx]
                    buf[0, hit] = vals * sc_h[:, None, None] if (sc_h is not None and np.any(sc_h != 1.0)) else vals
                sh_d = put_local(buf, SingleDeviceSharding(flat_devs[oi]))
                jax.block_until_ready(sh_d)
                dev_shards.append((flat_devs[oi], sh_d))
            arr = put_shards((self.n_dev, m, self.n_s, self.n_g), by_dev, dev_shards)
            rep = psum_fn(arr)
            jax.block_until_ready(rep)
            arr.delete()
            out[b0 - r0:b1 - r0] = np.asarray(rep.addressable_data(0))
            rep.delete()
        return out

    def apply_trim_pairing_inplace(self, k_slot: int, blocks, miller_k: np.ndarray, live_k: np.ndarray,
                                   kvec: np.ndarray, *, force_collective: bool = False) -> None:
        k_slot, pos, k_buf = int(k_slot), 0, self.local_data[int(k_slot)]
        for lo, hi, mix in blocks:
            if hi <= lo:
                continue
            k_blk = (hi - lo) if mix is None else int(mix.shape[0])
            if mix is not None and k_blk >= 2 and k_blk % 2 == 0:
                half = k_blk // 2
                phi_half = self.gather_rows_lockstep(k_slot, pos, pos + half, force_collective=force_collective)
                for _, _, hit, loc_idx, sc_h in self._local_row_hits(pos + half, pos + k_blk):
                    if hit.size:
                        paired = apply_trs_G(phi_half[hit], miller_k, live_k, kvec, miller_k, live_k, kvec)
                        k_buf[loc_idx] = paired / sc_h[:, None, None] if (sc_h is not None and np.any(sc_h != 1.0)) else paired
            pos += k_blk

    def _stage_sharded_device(self, k_slots, r0: int, r1: int, shape: tuple[int, ...], sharding, axis: int,
                              slice_fn, *, k_is_conj=None, k_src_full=None, k_dst_full=None, miller=None, live=None,
                              kpts=None, force_collective: bool = False):
        jax, jnp, _, _, _, _, SingleDeviceSharding, put_local, _, put_shards = _jax()
        nb, nk, ranges = int(r1) - int(r0), len(k_slots), _dev_axis_ranges(sharding, shape, axis)
        parts = {dev: [[] for _ in range((s1 - s0) if axis == 0 else nk)] for dev, s0, s1 in ranges}
        for pos, b0, b1, chunk in self._iter_k_chunks(
            k_slots, r0, r1, k_is_conj=k_is_conj, k_src_full=k_src_full, k_dst_full=k_dst_full,
            miller=miller, live=live, kpts=kpts, force_collective=force_collective,
            apply_trs_pred=(lambda p: any(s0 <= p < s1 for _, s0, s1 in ranges)) if axis == 0 else None,
        ):
            for dev, s0, s1 in ranges:
                loc = slice_fn(chunk, pos, b1 - b0, s0, s1)
                if loc is not None:
                    d_arr = put_local(loc, SingleDeviceSharding(dev))
                    jax.block_until_ready(d_arr)
                    parts[dev][(pos - s0) if axis == 0 else pos].append(d_arr)
        shards = []
        for dev, s0, s1 in ranges:
            with jax.default_device(dev):
                per_k = [sub if sub else [jnp.zeros((nb, self.n_s, self.n_g), dtype=jnp.complex128)] for sub in parts.pop(dev)]
                shards.append((dev, put_local(_stack_dev_chunks(per_k), SingleDeviceSharding(dev))))
        return put_shards(shape, sharding, shards)

    def to_k_sharded_device(self, k_slots, k_is_conj, k_src_full, k_dst_full, miller, live, kpts, r0: int, r1: int, mesh, *, force_collective: bool = False):
        _, _, _, _, NamedSharding, P, *_ = _jax()
        n_dev = int(mesh.devices.size)
        shape = (-(-len(k_slots) // n_dev) * n_dev, int(r1) - int(r0), self.n_s, self.n_g)
        return self._stage_sharded_device(
            k_slots, r0, r1, shape, NamedSharding(mesh, P(tuple(mesh.axis_names))), 0,
            lambda ch, pos, _m, k0, k1: np.ascontiguousarray(ch, dtype=np.complex128) if k0 <= pos < k1 else None,
            k_is_conj=k_is_conj, k_src_full=k_src_full, k_dst_full=k_dst_full, miller=miller, live=live, kpts=kpts, force_collective=force_collective,
        )

    def to_replicated_device(self, k_slots, k_is_conj, k_src_full, k_dst_full, miller, live, kpts, r0: int, r1: int, mesh, *, force_collective: bool = False):
        jax, _, _, _, NamedSharding, P, _, put_local, _, _ = _jax()
        rep, per_k = NamedSharding(mesh, P()), [[] for _ in range(len(k_slots))]
        for pos, _, _, chunk in self._iter_k_chunks(k_slots, r0, r1, k_is_conj=k_is_conj, k_src_full=k_src_full,
                                                    k_dst_full=k_dst_full, miller=miller, live=live, kpts=kpts, force_collective=force_collective):
            d_chunk = put_local(np.ascontiguousarray(chunk, dtype=np.complex128), rep)
            jax.block_until_ready(d_chunk)
            per_k[pos].append(d_chunk)
        return _stack_dev_chunks(per_k)

    def to_ng_sharded_device(self, k_slots, r0: int, r1: int, mesh, *, force_collective: bool = False):
        _, _, _, _, NamedSharding, P, *_ = _jax()
        n_dev = int(mesh.devices.size)
        shape = (len(k_slots), int(r1) - int(r0), self.n_s, -(-self.n_g // n_dev) * n_dev)
        def _slice_g(ch, _pos, m, g0, g1):
            if g1 <= self.n_g:
                return np.ascontiguousarray(ch[:, :, g0:g1], dtype=np.complex128)
            loc = np.zeros((m, self.n_s, g1 - g0), dtype=np.complex128)
            if min(g1, self.n_g) > g0:
                loc[:, :, :min(g1, self.n_g) - g0] = ch[:, :, g0:min(g1, self.n_g)]
            return loc
        return self._stage_sharded_device(k_slots, r0, r1, shape, NamedSharding(mesh, P(None, None, None, tuple(mesh.axis_names))), 3, _slice_g, force_collective=force_collective)

    def build_kb_grids(self, k_slots, k_is_conj, k_src_full, k_dst_full, miller, live, kpts, r0: int, r1: int,
                       g_bounds, mesh, w: int, sigma: float, *, n_blk: int, ch_loc: int, n_slots: int,
                       grid: tuple[int, int, int], grid_build_bytes: int, chunk_bytes: int = 256 << 20, force_collective: bool = False):
        jax, jnp, _, _, NamedSharding, P, _, _, _, put_shards = _jax()
        from . import es_nufft as _en
        r0, r1, ch_loc_i, grid_t = int(r0), int(r1), int(ch_loc), tuple(int(v) for v in grid)
        n_ch, beta, by_slot = (r1 - r0) * self.n_s, _en.default_beta(int(w), float(sigma)), NamedSharding(mesh, P(tuple(mesh.axis_names)))
        shape_u, per_ch = (int(n_slots),) + grid_t + (ch_loc_i,), int(np.prod(grid_t)) * 16
        ch_step = ch_loc_i if ch_loc_i * per_ch <= grid_build_bytes else max(1, int(grid_build_bytes // max(1, per_ch)))
        if ch_step < ch_loc_i:
            cdiv = max(d for d in range(1, ch_step + 1) if ch_loc_i % d == 0)
            ch_step = cdiv if (cdiv > 1 and cdiv >= max(1, ch_step // 2)) else ch_step
        dev_slots, local_raw, local_gk, slots_for_k = _dev_axis_ranges(by_slot, shape_u, 0), {}, {}, {}
        for dev, s0, s1 in dev_slots:
            local_raw[dev], local_gk[dev] = np.zeros((s1 - s0, ch_loc_i, self.n_g), dtype=np.complex128), [None] * (s1 - s0)
            for slot in range(s0, s1):
                kp, blk = divmod(slot, int(n_blk))
                kd = int(k_dst_full[kp])
                local_gk[dev][slot - s0] = np.where(live[kd][:, None], miller[kd], 0).astype(np.int32)
                slots_for_k.setdefault(kp, []).append((dev, slot - s0, blk))
        for kp, b0, b1, chunk in self._iter_k_chunks(
            k_slots, r0, r1, k_is_conj=k_is_conj, k_src_full=k_src_full, k_dst_full=k_dst_full, miller=miller,
            live=live, kpts=kpts, chunk_bytes=chunk_bytes, force_collective=force_collective, apply_trs_pred=lambda p: bool(slots_for_k.get(p)),
        ):
            if slots_for_k.get(kp):
                cg0, cg1 = (b0 - r0) * self.n_s, (b1 - r0) * self.n_s
                fc = np.where(live[int(k_dst_full[kp])][None, :], chunk.reshape(cg1 - cg0, self.n_g), 0.0)
                for dev, ls, blk in slots_for_k[kp]:
                    c0, c1 = blk * ch_loc_i, min(n_ch, (blk + 1) * ch_loc_i)
                    ov0, ov1 = max(c0, cg0), min(c1, cg1)
                    if ov0 < ov1:
                        local_raw[dev][ls, ov0 - c0:ov1 - c0] = fc[ov0 - cg0:ov1 - cg0]
        shards = []
        for dev, s0, s1 in dev_slots:
            raw_d, gks_d, upd = local_raw.pop(dev), local_gk.pop(dev), _grid_slot_update_program(dev)
            with jax.default_device(dev):
                piece = jnp.zeros((s1 - s0,) + grid_t + (ch_loc_i,), dtype=jnp.complex128)
                for ls in range(s1 - s0):
                    for cs0 in range(0, ch_loc_i, ch_step):
                        part = _en.prepare_sparse(np.ascontiguousarray(raw_d[ls, cs0:min(ch_loc_i, cs0 + ch_step)]),
                                                  gks_d[ls], g_bounds, w=int(w), sigma=float(sigma), beta=beta)
                        piece = upd(piece, part, ls, cs0)
                        jax.block_until_ready(piece)
                        part.delete()
                shards.append((dev, piece))
        return put_shards(shape_u, by_slot, shards)

    def gather_k_ng_slice(self, k: int, r0: int, r1: int, g0: int, g1: int) -> np.ndarray:
        return np.ascontiguousarray(self.gather_rows_lockstep(int(k), int(r0), int(r1))[:, :, int(g0):int(g1)])

    def extract_rows_on_mesh(self, k: int, r0: int, r1: int):
        _, _, _, _, NamedSharding, P, _, put_local, put_tiles, _ = _jax()
        r0, r1, by_row = int(r0), int(r1), NamedSharding(self.mesh, P(tuple(self.mesh.axis_names), None, None))
        if self.row_map is None and r0 == 0 and r1 == self.n_rows:
            kd, o2d, rpd = self.local_data[int(k)], {oi: di for di, oi in enumerate(self.local_ords)}, self.rows_per_dev
            def _tile(idx):
                di = o2d[(0 if idx[0].start is None else int(idx[0].start)) // rpd]
                return kd[di * rpd:(di + 1) * rpd]
            return put_tiles((self.n_rows_pad, self.n_s, self.n_g), by_row, _tile)
        full, pad = self.gather_rows_lockstep(k, r0, r1), (-(r1 - r0)) % self.n_dev
        return put_local(np.ascontiguousarray(np.pad(full, ((0, pad), (0, 0), (0, 0))) if pad else full), by_row)


# ── unified G-sharded ChunkMixer & mix_band_chunks ───────────────────────────────────────────────────────────────────
class ChunkMixer:
    """Accumulate ``out[k] = m_rows @ psi[k, band0 : band0 + n_band]`` on one unified G-sharded core."""

    def __init__(self, m_rows, band0: int, n_k: int, n_s: int, n_g: int, mesh, *, strict: bool = False,
                 device_bytes: float | None = None, row_slots=None, sharded: bool = False):
        self.row_slots = None if row_slots is None else np.asarray(row_slots, dtype=np.int64)
        self.m_rows = np.asarray(m_rows, dtype=np.complex128)
        self.n_rows, self.n_band = (int(v) for v in self.m_rows.shape)
        self.band0, self.n_k, self.n_s, self.n_g = int(band0), int(n_k), int(n_s), int(n_g)
        self.mesh, self.strict, self.device_bytes, self.sharded = mesh, bool(strict), device_bytes, bool(sharded)
        self.n_dev = int(mesh.devices.size)
        self.n_rows_pad = -(-self.n_rows // self.n_dev) * self.n_dev
        self.rows_per_dev, self._local_ords = self.n_rows_pad // self.n_dev, process_local_device_ordinals(mesh)
        self.declined, self.out, self.seconds = None, None, 0.0
        self._done, self._open = np.zeros(self.n_k, dtype=bool), None
        self._r_blk, self._exact_mask, self._exact_layers, self._dense_tiles, self._exact_col_lo, self._exact_col_hi = 1, None, [], [], 0, 0
        if self.n_rows > 0:
            self._prepare_sparsity_plan()

    def _prepare_sparsity_plan(self) -> None:
        self._r_blk, self._exact_mask = max(1, min(128, self.n_rows)), np.zeros(self.n_rows, dtype=bool)
        ex_lo, ex_hi = self.n_band, 0
        for r0 in range(0, self.n_rows, self._r_blk):
            r1, ws, b_lo, b_hi = min(self.n_rows, r0 + self._r_blk), min(r0, self.n_rows_pad - self._r_blk), self.n_band, 0
            for r in range(r0, r1):
                row, nz = self.m_rows[r], np.flatnonzero(self.m_rows[r] != 0)
                if nz.size == 0:
                    self._exact_mask[r] = True
                elif nz.size == 1 and row[nz[0]] == 1.0:
                    col, self._exact_mask[r] = int(nz[0]), True
                    for layer in self._exact_layers:
                        if col not in layer:
                            layer[col] = r
                            break
                    else:
                        self._exact_layers.append({col: r})
                    ex_lo, ex_hi = min(ex_lo, col), max(ex_hi, col + 1)
                else:
                    b_lo, b_hi = min(b_lo, int(nz[0])), max(b_hi, int(nz[-1]) + 1)
            if b_lo < b_hi:
                self._dense_tiles.append((ws, r0, r1, b_lo, b_hi))
        self._exact_col_lo, self._exact_col_hi = (ex_lo, ex_hi) if ex_lo < ex_hi else (0, 0)

    @property
    def host_bytes(self) -> int:
        return self.n_k * (len(self._local_ords) * self.rows_per_dev if self.sharded else self.n_rows) * self.n_s * self.n_g * 16

    def _decline(self, why: str) -> None:
        if self.strict:
            raise ValueError(why)
        if self._open is not None:
            _free(self._open["acc"])
        self._open, self.out, self.declined = None, None, str(why)

    def begin(self, slots) -> None:
        if self.declined is not None:
            return
        t0, slots = time.perf_counter(), [int(s) for s in slots]
        if self._open is not None:
            return self._decline("a k chunk was started before the last one ended")
        if self.row_slots is not None:
            if not slots or min(slots) < 0 or max(slots) >= len(self.row_slots):
                return self._decline(f"file rows {slots} are outside the {len(self.row_slots)} rows of the file")
            slots = [int(self.row_slots[s]) for s in slots]
        if not slots or len(set(slots)) != len(slots) or min(slots) < 0 or max(slots) >= self.n_k or self._done[slots].any():
            return self._decline(f"k rows {slots} are outside the {self.n_k} k of the grid or were read twice")
        kc, ng_loc = len(slots), -(-self.n_g // self.n_dev)
        r_step = min(self.rows_per_dev, max(1, int(_HOST_STAGE_BYTES // max(1, kc * self.n_s * self.n_g * 16))))
        acc_b = kc * self.n_rows_pad * self.n_s * ng_loc * 16
        on_dev = acc_b + max(kc * self._r_blk * self.n_s * ng_loc * 16, 2 * min(acc_b, _HOST_STAGE_BYTES)) if self.sharded else 3 * kc * self.n_rows * self.n_s * self.n_g * 16
        if self.device_bytes is not None and on_dev > float(self.device_bytes):
            return self._decline(f"a k chunk of {kc} k needs {on_dev / 2.0 ** 30:.1f} GiB per device for the kept bands, above the {float(self.device_bytes) / 2.0 ** 30:.1f} allowed")
        z, b2g, ad, ae, g2r = _mix_sharded_g_programs(self.mesh, kc, self.n_rows_pad, self.n_s, self.n_g, self._r_blk, r_step)
        self._open = dict(slots=slots, acc=z(), band_to_g=b2g, add_dense=ad, add_exact=ae, g_to_row_slab=g2r, r_step=r_step, seen=np.zeros(self.n_band, dtype=bool))
        self.seconds += time.perf_counter() - t0

    def add(self, lo: int, hi: int, arr) -> None:
        if self.declined is not None:
            return
        _, _, _, _, NamedSharding, P, _, put_local, _, _ = _jax()
        t0, lo, hi = time.perf_counter(), int(lo), int(hi)
        a, b = max(lo, self.band0), min(hi, self.band0 + self.n_band)
        if a >= b:
            return
        cur = self._open
        if cur is None:
            return self._decline("a band chunk was shown outside a k chunk")
        sh = tuple(int(v) for v in arr.shape)
        if len(sh) != 4 or sh[0] != len(cur["slots"]) or sh[1] < hi - lo or sh[1] % self.n_dev or sh[2:] != (self.n_s, self.n_g):
            return self._decline(f"band-sharded load of bands [{lo}, {hi}) returned {sh}: want ({len(cur['slots'])}, at least {hi - lo} bands in a multiple of the {self.n_dev} devices, {self.n_s}, {self.n_g})")
        ar, br = a - self.band0, b - self.band0
        if cur["seen"][ar:br].any():
            return self._decline(f"bands [{a}, {b}) were shown twice for one k chunk")
        dense_work = []
        for ws, r0, r1, bl, bh in self._dense_tiles:
            if bl < br and bh > ar:
                mb = np.zeros((self._r_blk, sh[1]), dtype=np.complex128)
                sub = mb[r0 - ws:r1 - ws]
                sub[:, a - lo:b - lo] = self.m_rows[r0:r1, ar:br]
                if self._exact_mask[r0:r1].any():
                    sub[self._exact_mask[r0:r1]] = 0.0
                if np.any(mb):
                    dense_work.append((ws, mb))
        active_ex = [p for layer in (self._exact_layers if self._exact_col_lo < br and self._exact_col_hi > ar else ())
                     if (p := [(c + self.band0 - lo, layer[c]) for c in range(ar, br) if c in layer])]
        if dense_work or active_ex:
            rep, x_g = NamedSharding(self.mesh, P()), cur["band_to_g"](arr)
            try:
                for ws, mb in dense_work:
                    md, od = put_local(mb, rep), put_local(np.int32(ws), rep)
                    cur["acc"] = cur["add_dense"](cur["acc"], md, x_g, od)
                    _free(md, od)
                for pairs in active_ex:
                    idx, msk = np.zeros(sh[1], dtype=np.int32), np.zeros(sh[1], dtype=bool)
                    for jc, rd in pairs:
                        idx[jc], msk[jc] = rd, True
                    id_d, mk_d = put_local(idx, rep), put_local(msk, rep)
                    cur["acc"] = cur["add_exact"](cur["acc"], x_g, id_d, mk_d)
                    _free(id_d, mk_d)
            finally:
                _free(x_g)
        cur["seen"][ar:br] = True
        self.seconds += time.perf_counter() - t0

    def end(self) -> None:
        if self.declined is not None:
            return
        t0, cur = time.perf_counter(), self._open
        if cur is None:
            return self._decline("a k chunk was ended that was never started")
        if not cur["seen"].all():
            miss = np.flatnonzero(~cur["seen"]) + self.band0
            return self._decline(f"bands [{int(miss[0])}, {int(miss[-1]) + 1}) of the window were never shown for k rows {cur['slots']}")
        self._open = None
        jax, _, _, _, NamedSharding, P, _, put_local, _, _ = _jax()
        slots, loc_rows = cur["slots"], len(self._local_ords) * self.rows_per_dev
        if self.sharded:
            if self.out is None:
                self.out = ShardedCarriedBands(np.zeros((self.n_k, loc_rows, self.n_s, self.n_g), dtype=np.complex128),
                                               n_rows=self.n_rows, rows_per_dev=self.rows_per_dev, mesh=self.mesh, local_ords=self._local_ords)
            dst_arr, dst_k = self.out.local_data, slots
        else:
            if self.out is None:
                self.out = np.zeros((self.n_k, self.n_rows, self.n_s, self.n_g), dtype=np.complex128)
            dst_arr, dst_k = np.zeros((len(slots), loc_rows, self.n_s, self.n_g), dtype=np.complex128), slice(None)
        o2d, rs, rep = {oi: di for di, oi in enumerate(self._local_ords)}, int(cur["r_step"]), NamedSharding(self.mesh, P())
        try:
            for r0 in range(0, self.rows_per_dev, rs):
                r1, st = min(self.rows_per_dev, r0 + rs), min(r0, self.rows_per_dev - rs)
                st_d = put_local(np.int32(st), rep)
                sl = cur["g_to_row_slab"](cur["acc"], st_d)
                st_d.delete()
                try:
                    for sh in sl.addressable_shards:
                        doff = o2d[(0 if sh.index[1].start is None else int(sh.index[1].start)) // rs] * self.rows_per_dev
                        jax.block_until_ready(sh.data)
                        dst_arr[dst_k, doff + r0:doff + r1] = np.asarray(sh.data)[:, r0 - st:r1 - st]
                finally:
                    sl.delete()
        finally:
            cur["acc"].delete()
        if not self.sharded:
            tmp = ShardedCarriedBands(dst_arr, n_rows=self.n_rows, rows_per_dev=self.rows_per_dev, mesh=self.mesh, local_ords=self._local_ords)
            for i, ks in enumerate(slots):
                self.out[ks] = tmp.gather_rows_lockstep(i, 0, self.n_rows)
        self._done[slots] = True
        self.seconds += time.perf_counter() - t0

    def chunk_rows_band_sharded(self, slots, row_lo: int, row_hi: int, *, pad_to: int | None = None):
        if self.declined is not None or self.out is None:
            return None
        r0, r1 = int(row_lo), int(row_hi)
        n_sel = r1 - r0
        mapped = [int(self.row_slots[int(s)]) if self.row_slots is not None else int(s) for s in slots]
        if n_sel <= 0 or r0 < 0 or r1 > self.n_rows or not mapped or not self._done[mapped].all():
            return None
        _, _, _, _, NamedSharding, P, _, _, put_tiles, _ = _jax()
        from runtime.padding import padded_axis
        nb_pad = padded_axis(max(n_sel, int(pad_to)) if pad_to is not None else n_sel, self.n_dev, name="ChunkMixer.band_slice").carrier
        src = (np.stack([self.out.gather_rows_lockstep(k, r0, r1) for k in mapped], axis=0)
               if isinstance(self.out, ShardedCarriedBands) else np.asarray(self.out[mapped, r0:r1], dtype=np.complex128))
        def _tile(idx):
            b0 = 0 if idx[1].start is None else int(idx[1].start)
            b1 = nb_pad if idx[1].stop is None else int(idx[1].stop)
            buf = np.zeros((len(mapped), b1 - b0, self.n_s, self.n_g), dtype=np.complex128)
            hi = min(b1, n_sel)
            if hi > b0:
                buf[:, :hi - b0] = src[:, b0:hi]
            return buf
        return put_tiles((len(mapped), nb_pad, self.n_s, self.n_g), NamedSharding(self.mesh, P(None, tuple(self.mesh.axis_names), None, None)), _tile)

    def result(self) -> np.ndarray | ShardedCarriedBands | None:
        if self.declined is None and (self._open is not None or not self._done.all()):
            self._decline(f"{int((~self._done).sum())} of the {self.n_k} k were never read to the end")
        return None if self.declined is not None else self.out

    def drop(self) -> None:
        if self._open is not None:
            _free(self._open["acc"])
        self._open, self.out = None, None
        self.declined = "dropped" if self.declined is None else self.declined


def mix_band_chunks(load, m_rows, band0: int, k_rows, n_s: int, n_g: int, mesh, *, chunk_bytes: int = MIX_CHUNK_BYTES, sharded: bool = False):
    m_rows, k_rows, band0 = np.asarray(m_rows, dtype=np.complex128), [int(v) for v in k_rows], int(band0)
    n_rows, n_band, nk, n_dev = int(m_rows.shape[0]), int(m_rows.shape[1]), len(k_rows), int(mesh.devices.size)
    kc, bc = chunk_plan(nk, n_band, -(-n_rows // n_dev) if sharded else n_rows, n_s, n_g, n_dev, chunk_bytes)
    mixer = ChunkMixer(m_rows, band0, nk, n_s, n_g, mesh, strict=True, sharded=sharded)
    for c0 in range(0, nk, kc):
        mixer.begin(range(c0, c0 + kc))
        for lo in range(band0, band0 + n_band, bc):
            arr = load(lo, min(lo + bc, band0 + n_band), tuple(k_rows[c0:c0 + kc]))
            mixer.add(lo, min(lo + bc, band0 + n_band), arr)
            del arr
        mixer.end()
    return mixer.result()


# ── unfolded per-process k mixing & real-k cross-process spread ──────────────────────────────────────────────────────
def _spread_mixed_row_step(n_k: int, ns: int, ng: int, nk_loc: int = 1, *, card_bytes: float | None = None) -> int:
    from runtime.tiles import static_cap_bytes
    bud = static_cap_bytes(0.05, floor=int(SPREAD_CHUNK_BYTES), ceil=2 << 30, budget_bytes=0 if card_bytes is None else card_bytes, snap=False)
    per_row = max(1, int(n_k) * int(ns) * int(ng) * 16)
    by_h2d = max(1, int(_HOST_STAGE_BYTES // max(1, max(1, int(nk_loc)) * int(ns) * int(ng) * 16)))
    return max(1, min(max(1, int(bud // per_row)), by_h2d, max(1, int(_HOST_STAGE_BYTES // per_row))))


def _mix_k_chunked_on_device(load_k_chunk, ki: int, blocks, bands: np.ndarray, n_band: int, ns: int, ng: int, b_step: int, dst: np.ndarray | None) -> None:
    jax, _, _, _, _, _, SingleDeviceSharding, put_local, _, _ = _jax()
    blk_meta, pos = [], 0
    for lo, hi, mix in blocks:
        if hi > lo:
            blk_meta.append((pos, int(lo), int(hi), mix))
            pos += (hi - lo) if mix is None else int(mix.shape[0])
    ex_by_b: dict[int, list[int]] = {}
    for r_i, b_val in enumerate(bands):
        ex_by_b.setdefault(int(b_val), []).append(pos + r_i)
    sh = SingleDeviceSharding(jax.local_devices()[0])
    for b0 in range(0, n_band, b_step):
        b1 = min(n_band, b0 + b_step)
        dense = [(ps, blo, max(b0, blo), min(b1, bhi), m) for ps, blo, bhi, m in blk_meta if m is not None and max(b0, blo) < min(b1, bhi)]
        if load_k_chunk is None:
            if not dense:
                continue
            x_h = np.zeros((b1 - b0, ns * ng), dtype=np.complex128)
        else:
            chunk = np.asarray(load_k_chunk(ki, b0, b1), dtype=np.complex128)
            for bi in range(b0, b1):
                for rd in ex_by_b.get(bi, ()):
                    dst[rd] = chunk[bi - b0]
            for ps, blo, bhi, m in blk_meta:
                if m is None and max(b0, blo) < min(b1, bhi):
                    o0, o1 = max(b0, blo), min(b1, bhi)
                    dst[ps + o0 - blo:ps + o1 - blo] = chunk[o0 - b0:o1 - b0]
            x_h = np.ascontiguousarray(chunk.reshape(b1 - b0, ns * ng), dtype=np.complex128) if dense else None
        if dense:
            x_d = put_local(x_h, sh)
            try:
                for ps, blo, o0, o1, m in dense:
                    m_d = put_local(np.ascontiguousarray(m[:, o0 - blo:o1 - blo], dtype=np.complex128), sh)
                    x_s = x_d if (o0 == b0 and o1 == b1) else x_d[o0 - b0:o1 - b0]
                    p_d = m_d @ x_s
                    jax.block_until_ready(p_d)
                    if dst is not None:
                        dst[ps:ps + int(m.shape[0])] += np.asarray(p_d).reshape(int(m.shape[0]), ns, ng)
                    _free(p_d, m_d, None if x_s is x_d else x_s)
            finally:
                _free(x_d)


def spread_mixed(load_k, blocks, bands, n_k: int, shape, mesh, *, spread: bool | None = None,
                 load_k_chunk=None, card_bytes: float | None = None, sharded: bool = False):
    """Per-process unfolded k mixing on device followed by lockstep real-k cross-process spread."""
    jax, _, _, _, NamedSharding, P, _, _, put_tiles, _ = _jax()
    n_band, ns, ng = (int(v) for v in shape)
    nk, bands = int(n_k), np.asarray(bands, dtype=np.int64).reshape(-1)
    n_rows = sum((hi - lo) if m is None else int(m.shape[0]) for lo, hi, m in blocks if hi > lo) + len(bands)
    n_dev = int(mesh.devices.size)
    nk_pad = -(-nk // n_dev) * n_dev
    nk_loc, local_ords = nk_pad // n_dev, process_local_device_ordinals(mesh)
    strided = len(local_ords) < n_dev
    local = np.zeros((len(local_ords) * nk_loc, n_rows, ns, ng), dtype=np.complex128)
    b_step = max(1, min(n_band, int(_APPLY_CHUNK_BYTES // max(1, ns * ng * 16))))

    for i, oi in enumerate(local_ords):
        for j in range(nk_loc):
            ki = (j * n_dev + oi) if strided else (oi * nk_loc + j)
            if ki >= nk:
                _mix_k_chunked_on_device(None, 0, blocks, bands, n_band, ns, ng, b_step, None)
            elif load_k_chunk is not None:
                _mix_k_chunked_on_device(load_k_chunk, ki, blocks, bands, n_band, ns, ng, b_step, local[i * nk_loc + j])
            else:
                psi_k = np.asarray(load_k(ki), dtype=np.complex128)
                _mix_k_chunked_on_device(lambda _k, a, b, _p=psi_k: _p[a:b], ki, blocks, bands, n_band, ns, ng, b_step, local[i * nk_loc + j])

    spread = (jax.process_count() > 1) if spread is None else bool(spread)
    rpd = -(-n_rows // n_dev) if sharded else 0
    if not spread:
        if len(local_ords) != n_dev:
            raise ValueError("spread_mixed without the device spread needs every device on this process")
        if not sharded:
            return np.ascontiguousarray(local[:nk])
        loc_out = np.zeros((nk, len(local_ords) * rpd, ns, ng), dtype=np.complex128)
        for di, oi in enumerate(local_ords):
            g0, g1 = oi * rpd, min(n_rows, (oi + 1) * rpd)
            if g0 < g1:
                loc_out[:, di * rpd:di * rpd + (g1 - g0)] = local[:nk, g0:g1]
        return ShardedCarriedBands(loc_out, n_rows=n_rows, rows_per_dev=rpd, mesh=mesh, local_ords=local_ords)

    if card_bytes is None:
        from .refine_face import card_bytes as agreed_card_bytes
        card_bytes = float(agreed_card_bytes(mesh))
    by_k, gather_k = NamedSharding(mesh, P(tuple(mesh.axis_names))), _spread_real_k_program(mesh, nk, nk_loc, strided=strided)
    step, o2d = _spread_mixed_row_step(nk, ns, ng, nk_loc, card_bytes=card_bytes), {oi: di for di, oi in enumerate(local_ords)}
    loc_out = np.zeros((nk, len(local_ords) * rpd, ns, ng), dtype=np.complex128) if sharded else None
    owned = [(di, oi * rpd, min(n_rows, (oi + 1) * rpd)) for di, oi in enumerate(local_ords) if sharded and oi * rpd < n_rows]
    out = None if sharded else np.empty((nk, n_rows, ns, ng), dtype=np.complex128)

    for b0 in range(0, n_rows, step):
        b1 = min(n_rows, b0 + step)
        def _tile(idx, _b0=b0, _b1=b1):
            di = o2d[(0 if idx[0].start is None else int(idx[0].start)) // nk_loc]
            return local[di * nk_loc:(di + 1) * nk_loc, _b0:_b1]
        arr = put_tiles((nk_pad, b1 - b0, ns, ng), by_k, _tile)
        jax.block_until_ready(arr)
        rep = gather_k(arr)
        jax.block_until_ready(rep)
        if rep is not arr:
            _free(arr)
        try:
            hits = [(di, g0, max(b0, g0), min(b1, g1)) for di, g0, g1 in owned if max(b0, g0) < min(b1, g1)]
            need_copy, rep_loc = (not sharded) or bool(hits), rep.addressable_data(0)
            def _store(h: np.ndarray, ki_i: int | None = None) -> None:
                if not sharded:
                    out[slice(None) if ki_i is None else ki_i, b0:b1] = h
                else:
                    for di, g0, o0, o1 in hits:
                        d0, d1 = di * rpd + (o0 - g0), di * rpd + (o1 - g0)
                        if ki_i is None:
                            loc_out[:, d0:d1] = h[:, o0 - b0:o1 - b0]
                        else:
                            loc_out[ki_i, d0:d1] = h[o0 - b0:o1 - b0]
            if int(rep.nbytes) <= _HOST_STAGE_BYTES:
                if need_copy:
                    _store(np.asarray(rep_loc))
            else:
                for ki in range(nk):
                    sl_k = rep_loc[ki]
                    jax.block_until_ready(sl_k)
                    if need_copy:
                        _store(np.asarray(sl_k), ki)
                    if sl_k is not rep_loc:
                        _free(sl_k)
        finally:
            _free(rep)
    return ShardedCarriedBands(loc_out, n_rows=n_rows, rows_per_dev=rpd, mesh=mesh, local_ords=local_ords) if sharded else out


def release_sketch_caches() -> None:
    _PROGRAMS.clear()
