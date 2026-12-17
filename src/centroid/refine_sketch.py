"""The band sketch of the Coulomb refinement's face step and the device programs of its wavefunction intake.

The refinement's cost per evaluation grows with the band counts of its two windows.  The sketch replaces each of
three band blocks (the left window, the occupied right bands, the empty right bands) by a few random orthogonal
combinations, scaled so that the block's projector keeps its expectation (:func:`sketch_plan`); the pair Gram is
bilinear in the two projectors and the right-hand sides are linear in each, so with independent blocks both
keep their expectation and the descent sees the same objective up to sketch noise.  How many combinations:
:func:`default_sketch` (a rule in the point count), or the expert override of ``--refine-sketch``.

Host (numpy, the same on every rank): :func:`parse_sketch`, :func:`default_sketch`, :func:`floor_sketch`, :func:`fitted_sketch`,
:func:`sketch_plan`, :func:`block_mix`, :func:`apply_sketch`, :func:`mix_matrix`, :func:`exact_bands`,
:func:`carried_rows`, :func:`narrow_reason`, :func:`narrow_kept`.

Mesh (the only places that touch devices; ``refine_stage`` stays host side and hands these the loader calls):

* :func:`mix_band_chunks`: the file holds the full k grid.  Band chunks arrive band-sharded on the devices as
  the loader reads them; every device multiplies its bands by its columns of the mixing matrix into its own
  partial sum, and one rank-ordered sum per k chunk gives every process the mixed bands.  No process ever holds
  a band window.
* :class:`ChunkMixer`: the same sums fed chunk by chunk, by ``mix_band_chunks`` or by the weight sweep of the
  sampling stage, which reads the same band chunks before the point count is known.  Bands kept there are
  mixed with ``SKETCH_KEPT`` (64, 64, 128) combinations; any smaller sketch is their first columns
  (:func:`block_mix`, :func:`narrow_kept`), and the refinement does not read the file again.
* :func:`spread_mixed`: the file needs unfolding.  Each process reads the window of its own k (one k at a time),
  forms the combinations on its device, and the mixed bands cross between processes on the devices.

All return, on every process, a host array ``(n_k, n_rows, n_s, n_G)`` of the CARRIED bands: the sketched
band axis followed by the exact bands the exchange-error estimate needs (:func:`exact_bands`: the left bands
near the gap and the occupied right bands; :func:`carried_rows`).

Every process runs the same sequence of device programs with the same shapes (the runtime's cross-rank compile
agreement): chunk sizes depend on shapes alone, and a process that owns a padding k runs the same products on
zeros.
"""
from __future__ import annotations

import logging
import time

import numpy as np

_LOG = logging.getLogger(__name__)

SKETCH_STREAM = 4242            # offset of the generator seed of the band sketch
SKETCH_MIN = 32                 # smallest K of the rule
SKETCH_STEP = 16                # K is a multiple of this
SKETCH_PAIRS_PER_POINT = 4      # the rule: K x 3 K x n_k sketched pairs >= this many per point
SKETCH_FLOOR_PAIRS = 1.5        # the lowering for memory never goes below this many pairs per point
MIX_CHUNK_BYTES = 512 << 20     # mixed bands of one k chunk, and one device's share of one band chunk (<= 512 MiB PJRT)
SPREAD_CHUNK_BYTES = 512 << 20  # mixed bands crossing between processes at once (<= 512 MiB PJRT)
SKETCH_KEPT = 64                # floor K of the bands kept from the weight sweep (scales via sketch_kept_for_problem)
_BLOCK_MIX_JAX_QR_MIN_ELEMS = 2_000_000  # route huge (N_b, K_V) QR via JAX jnp.linalg.qr (on device when available)
_DEFAULT_KEEP_HOST_BYTES = 16 << 30
_DEFAULT_KEEP_DEVICE_BYTES = 12 << 30
KEEP_HOST_BYTES = _DEFAULT_KEEP_HOST_BYTES      # default/override host cap; scales dynamically via keep_host_budget_bytes()
KEEP_DEVICE_BYTES = _DEFAULT_KEEP_DEVICE_BYTES  # default/override device cap; scales dynamically via keep_device_budget_bytes()


def keep_device_budget_bytes(card_bytes: float | None = None, *, fraction: float = 0.25) -> float:
    """Dynamic per-device budget for ``ChunkMixer`` (honors explicit ``KEEP_DEVICE_BYTES`` overrides)."""
    from runtime.tiles import static_cap_bytes
    scaled = float(static_cap_bytes(
        float(fraction), floor=1, ceil=1 << 50,
        budget_bytes=0 if card_bytes is None else card_bytes,
        snap=False, default=int(KEEP_DEVICE_BYTES),
    ))
    if int(KEEP_DEVICE_BYTES) != _DEFAULT_KEEP_DEVICE_BYTES:
        return min(float(KEEP_DEVICE_BYTES), scaled) if card_bytes else float(KEEP_DEVICE_BYTES)
    return scaled


def keep_host_budget_bytes(*, host_bytes: float | None = None, fraction: float = 0.25) -> float:
    """Dynamic per-process host budget for kept bands (honors explicit ``KEEP_HOST_BYTES`` overrides)."""
    if int(KEEP_HOST_BYTES) != _DEFAULT_KEEP_HOST_BYTES:
        return float(KEEP_HOST_BYTES)
    if host_bytes is None:
        try:
            from common.gpu_utils import host_bytes_per_process
            avail = float(host_bytes_per_process(1.0))
            if np.isfinite(avail) and 0.0 < avail < 1e20:
                host_bytes = avail
        except Exception:
            host_bytes = None
    if host_bytes is not None and float(host_bytes) > 0.0:
        return float(fraction) * float(host_bytes)
    return float(KEEP_HOST_BYTES)
_ROW_TILE_BYTES = 256 << 20     # max row-tile partial buffer in sharded ChunkMixer (<= 256 MiB)
_APPLY_CHUNK_BYTES = 256 << 20  # max band-chunk pushed to device in apply_sketch (<= 256 MiB PJRT)
_HOST_STAGE_BYTES = 256 << 20   # max H2D/D2H strip transfer chunk (<= 512 MiB PJRT pinned ceiling)

_PROGRAMS: dict = {}


# ── host: the plan ───────────────────────────────────────────────────────────────────────────────────────────────────
def parse_sketch(text):
    """``--refine-sketch L,O,V`` -> ``(L, O, V)`` non-negative ints, or ``None`` when unset (the rule decides).
    A zero keeps its block exact; ``0,0,0`` is the unsketched problem."""
    if text is None or str(text).strip() == "":
        return None
    try:
        parts = [int(x) for x in str(text).split(",")]
    except ValueError:
        parts = []
    if len(parts) != 3 or min(parts) < 0:
        raise ValueError(f"--refine-sketch takes three non-negative integers L,O,V; got {text!r}")
    return tuple(parts)


def default_sketch(n_points: int, n_k: int) -> tuple[int, int, int]:
    """The sketch sizes by rule: ``K_L = K_O = K``, ``K_V = 2 K`` with ``K`` the smallest multiple of
    ``SKETCH_STEP`` (16), at least ``SKETCH_MIN`` (32), such that the sketched pairs ``K x 3 K x n_k`` are at
    least ``SKETCH_PAIRS_PER_POINT`` (4) per point: ``K >= sqrt(4 N / (3 n_k))``.  (CrI3 on 9 k: 32 up to 6912
    points, 48 from 8748 to 15309, 64 at 17496.)  A block with no more bands than its K stays exact
    (:func:`sketch_plan`).  The stage lowers this K when the step would not fit a card (:func:`fitted_sketch`)."""
    n, nk = max(int(n_points), 1), max(int(n_k), 1)
    k = SKETCH_MIN
    while k * 3 * k * nk < SKETCH_PAIRS_PER_POINT * n:
        k += SKETCH_STEP
    return k, k, 2 * k


def sketch_kept_for_problem(n_points: int | None, n_k: int) -> int:
    """Dynamic kept-band sketch width ``max(SKETCH_KEPT, K)`` with ``K = ceil_16(sqrt(4 N_mu / (3 n_k)))``.

    Retains ``SKETCH_KEPT`` (default 64) as the backward-compatible floor while scaling
    automatically with ``N_mu`` and ``n_k`` on large supercells (e.g. 1,000-atom Gamma-only).
    """
    floor = int(SKETCH_KEPT)
    if n_points is None or int(n_points) <= 0:
        return floor
    k = default_sketch(int(n_points), max(1, int(n_k)))[0]
    return max(floor, int(k))


def floor_sketch(n_points: int, n_k: int) -> int:
    """The smallest K the memory lowering may reach: the smallest multiple of ``SKETCH_STEP``, at least
    ``SKETCH_MIN``, with ``K x 3 K x n_k >= SKETCH_FLOOR_PAIRS x N`` (1.5 pairs per point).  Below it the
    sketched pair set is too small for the point count to be judged by it: the runs that hold are CrI3 on 9 k
    at 2.1, 1.8 and 1.6 pairs per point (13122, 15309, 17496 points at K = 32)."""
    n, nk = max(int(n_points), 1), max(int(n_k), 1)
    k = SKETCH_MIN
    while k * 3 * k * nk < SKETCH_FLOOR_PAIRS * n:
        k += SKETCH_STEP
    return k


def pairs_per_point(n_k: int, n_left: int, n_right: int, n_points: int) -> float:
    """Pairs of the descent per point: ``n_k x n_left x n_right / N`` (the bands of the sketched axis)."""
    return float(int(n_k) * int(n_left) * int(n_right)) / float(max(int(n_points), 1))


def fitted_sketch(n_points: int, n_k: int, fits) -> tuple[tuple[int, int, int], int | None]:
    """The rule's sizes, lowered for memory: ``(sizes, K of the rule when it was lowered else None)``.

    ``fits(sizes) -> bool``: whether the step fits a card with these sizes (the stage's memory estimate against
    its allowance).  From the K of :func:`default_sketch`, K goes down in steps of ``SKETCH_STEP`` while the
    sizes do not fit, never below :func:`floor_sketch` (1.5 pairs per point; at least ``SKETCH_MIN``): the
    pair values at the points, ``n_k K x 3 K x N`` numbers, are what a smaller K saves.  The sizes returned
    may still not fit (K at the floor): the caller then gives the refinement up."""
    k_rule = default_sketch(n_points, n_k)[0]
    k_floor = min(k_rule, floor_sketch(n_points, n_k))
    k = k_rule
    while k > k_floor and not fits((k, k, 2 * k)):
        k -= SKETCH_STEP
    return (k, k, 2 * k), (k_rule if k < k_rule else None)


def sketch_plan_counts(left, right, n_occ: int, sizes):
    """Pure-integer block layout of :func:`sketch_plan` without forming QR mixing matrices.

    Returns ``(block_specs, left', right', n_occ')`` where each entry of ``block_specs`` is
    ``(lo, hi, k_or_none)`` (an ``int`` sketch width when ``0 < K < hi - lo``, else ``None`` for an exact block).
    """
    (l0, l1), (r0, r1) = (int(v) for v in left), (int(v) for v in right)
    o1 = min(max(int(n_occ), r0), r1)
    k_l, k_o, k_v = (int(k) for k in sizes)
    keep = max(l1, o1)
    if k_l == 0 and k_o == 0 and l0 == r0 and 0 < k_v < r1 - keep:
        # only the empty bands above the left window are sketched: the exact bands are held once and serve the
        # left window and the bottom of the right window, as on the unsketched band axis
        specs = [(l0, keep, None), (keep, keep, None), (keep, r1, k_v)]
        return specs, (0, l1 - l0), (0, keep - l0 + k_v), o1 - l0
    specs, counts = [], []
    for (lo, hi), k in zip(((l0, l1), (r0, o1), (o1, r1)), (k_l, k_o, k_v)):
        n = hi - lo
        if 0 < k < n:
            specs.append((lo, hi, k))
            counts.append(k)
        else:
            specs.append((lo, hi, None))
            counts.append(max(n, 0))
    n_l, n_o, n_v = counts
    return specs, (0, n_l), (n_l, n_l + n_o + n_v), n_l + n_o


def sketch_plan(left, right, n_occ: int, sizes, *, seed: int, real: bool = False):
    """Band blocks and mixing matrices of the stochastic-orbital sketch.

    ``left``, ``right``: half-open band windows on one band axis; ``n_occ``: right bands below it are occupied;
    ``sizes = (K_L, K_O, K_V)``.  The three blocks are the left window, the occupied right bands and the empty right
    bands.  A block of ``n`` bands with ``0 < K < n`` is replaced by ``K`` combinations
    ``phi_s = sqrt(n / K) sum_b conj(Q[b, s]) psi_b`` with ``Q (n, K)`` the orthonormal columns of a Gaussian
    matrix (:func:`block_mix`, complex when ``real=False`` or real when ``real=True`` for TRS covariance), the
    same at every k: ``E[Q Q^dag] = (K / n) 1``, so ``sum_s |phi_s><phi_s|`` is an unbiased estimate of the
    block's projector.  The pair Gram ``G_q = sum_k A^L_k o A^R_k+q`` is bilinear in the two projectors and the
    right-hand sides are linear in each, so with independent blocks both keep their expectation.  ``K = 0`` or
    ``K >= n`` keeps the block as it is.

    Returns ``(blocks, left', right', n_occ')``: ``blocks`` a list of ``(lo, hi, mix or None)`` in the order left,
    occupied, empty (``mix (K, n) complex128``), and the windows of the new band axis, on which the left block comes
    first, then the occupied block, then the empty one.  With ``K_L = K_O = 0`` and both windows starting at one
    band, the exact bands up to the top of the left window and of the occupied bands are held once, as on the
    unsketched axis, and only the bands above them are replaced (the first block then spans them and the second is
    empty).  Host numpy; one seed gives one sketch on every rank.
    """
    specs, left_sk, right_sk, n_occ_sk = sketch_plan_counts(left, right, n_occ, sizes)
    blocks = [
        (lo, hi, None if k_blk is None else block_mix(seed, i, hi - lo, k_blk, real=real))
        for i, (lo, hi, k_blk) in enumerate(specs)
    ]
    return blocks, left_sk, right_sk, n_occ_sk


def _canonicalize_qr_q_np(q: np.ndarray, r: np.ndarray, dtype) -> np.ndarray:
    """Enforce real non-negative ``diag(R)`` so ``Q`` is unique across cuSOLVER and LAPACK."""
    d = np.diag(r)
    ad = np.abs(d)
    safe_ad = np.where(ad == 0.0, 1.0, ad)
    s = np.where(ad == 0.0, np.ones_like(d), d / safe_ad)
    return np.asarray(q * s[None, :], dtype=dtype)


def _qr_q_reduced(a: np.ndarray) -> np.ndarray:
    """Reduced QR Q-factor of ``a (n, k)`` with canonical ``diag(R) >= 0`` column signs.

    When ``a.size >= _BLOCK_MIX_JAX_QR_MIN_ELEMS`` (2M elements) and JAX x64 is enabled,
    runs ``jnp.linalg.qr(mode='reduced')`` on device (cutting 50,000 x 1,184 QR from ~60 s
    single-threaded CPU to <0.2 s).  Canonicalizing ``Q`` via ``d = diag(R); Q *= d / |d|``
    makes ``Q`` unique so GPU cuSOLVER and CPU LAPACK agree identically (preserving
    :func:`block_mix` prefix-nesting across backends).  In multi-rank runs
    (``jax.process_count() > 1``), all ranks agree on GPU-vs-CPU fallback so no rank can
    ever diverge.
    """
    arr = np.asarray(a)
    if int(arr.size) >= _BLOCK_MIX_JAX_QR_MIN_ELEMS:
        q_host: np.ndarray | None = None
        jax_ok = False
        is_multi = False
        try:
            import jax
            import jax.numpy as jnp
            is_multi = int(jax.process_count()) > 1
            if bool(getattr(jax.config, "jax_enable_x64", False)):
                a_dev = jnp.asarray(arr)
                try:
                    q_dev, r_dev = jnp.linalg.qr(a_dev, mode="reduced")
                    try:
                        d = jnp.diag(r_dev)
                        ad = jnp.abs(d)
                        safe_ad = jnp.where(ad == 0.0, 1.0, ad)
                        s = jnp.where(ad == 0.0, jnp.ones_like(d), d / safe_ad)
                        q_can = q_dev * s[None, :]
                        try:
                            q_host = np.asarray(jax.device_get(q_can), dtype=arr.dtype)
                            jax_ok = True
                        finally:
                            if isinstance(q_can, jax.Array) and not q_can.is_deleted():
                                q_can.delete()
                    finally:
                        if isinstance(q_dev, jax.Array) and not q_dev.is_deleted():
                            q_dev.delete()
                        if isinstance(r_dev, jax.Array) and not r_dev.is_deleted():
                            r_dev.delete()
                finally:
                    if isinstance(a_dev, jax.Array) and not a_dev.is_deleted():
                        a_dev.delete()
        except (ImportError, RuntimeError, ValueError) as exc:
            _LOG.debug("_qr_q_reduced: JAX QR fallback to NumPy (%s: %s)", type(exc).__name__, exc)
            q_host = None
            jax_ok = False
        if is_multi:
            from common.collectives import all_gather_processes
            ok_all = np.asarray(
                all_gather_processes(np.asarray([1 if jax_ok else 0], dtype=np.int32)),
                dtype=np.int32,
            ).reshape(-1)
            if bool(np.all(ok_all == 1)) and q_host is not None:
                return q_host
            q_host = None
        elif jax_ok and q_host is not None:
            return q_host
    q, r = np.linalg.qr(arr, mode="reduced")
    return _canonicalize_qr_q_np(q, r, arr.dtype)


def block_mix(seed: int, block: int, n: int, k: int, *, real: bool = False) -> np.ndarray:
    """The mixing rows ``(k, n) complex128`` of block ``block`` (0 left, 1 occupied, 2 empty) of ``n`` bands:
    ``sqrt(n / k) Q^dag`` with ``Q (n, k)`` the orthonormal columns of a Gaussian matrix (complex when
    ``real=False``, real when ``real=True`` for exact TRS covariance).

    Each block has its own generator (``[seed + SKETCH_STREAM, block]``) and the Gaussian matrix is drawn column
    by column, so the draw of one block does not depend on the sizes of the others, and the first ``k`` columns
    of a wider draw ARE the draw at ``k``.  Gram-Schmidt takes its columns in order, so ``Q`` at ``k`` is the
    first ``k`` columns of ``Q`` at any ``k' > k`` (to rounding: the two come from separate factorizations):
    ``block_mix(seed, b, n, k) = sqrt(k' / k) block_mix(seed, b, n, k')[:k]``.  That is what lets bands mixed
    once with ``k'`` combinations serve any smaller sketch (:func:`narrow_kept`); a subset of the columns of a
    random orthonormal basis is again one, so the smaller sketch is as unbiased as one drawn for itself.
    """
    rng = np.random.default_rng([int(seed) + SKETCH_STREAM, int(block)])
    if real:
        g = rng.standard_normal((int(k), int(n)))
        q = _qr_q_reduced(g.T)
        return (np.sqrt(int(n) / float(k)) * q.T).astype(np.complex128)
    g = rng.standard_normal((int(k), int(n), 2))
    q = _qr_q_reduced((g[..., 0] + 1j * g[..., 1]).T)
    return np.sqrt(int(n) / float(k)) * q.conj().T


def apply_trs_G(psi_k: np.ndarray, miller_src: np.ndarray, live_src: np.ndarray, k_src: np.ndarray,
                miller_dst: np.ndarray, live_dst: np.ndarray, k_dst: np.ndarray) -> np.ndarray:
    """Exact time-reversal operator ``T`` in plane-wave G-space: ``psi_src(k_src) -> T psi_src`` at ``k_dst ~ -k_src``.

    Maps ``G_src -> G_dst = -G_src - G_0`` where ``G_0 = round(k_src + k_dst)``, conjugates coefficients, and
    applies ``i sigma_y`` for ``n_s == 2`` spinors: ``(T psi)_0 = conj(psi_1), (T psi)_1 = -conj(psi_0)``.
    Works for both non-TRIM pairs ``(k, -k)`` and TRIM points ``(k, k)`` where ``2 k in Z^3``.
    """
    from .refine_probes import _G_PACK_OFF, _pack_g_int64

    psi_k = np.asarray(psi_k, dtype=np.complex128)
    nb, ns, ng = psi_k.shape
    lv0 = np.asarray(live_src, dtype=bool)
    lvc = np.asarray(live_dst, dtype=bool)
    g0 = np.asarray(miller_src, dtype=np.int64)[lv0]
    gc = np.asarray(miller_dst, dtype=np.int64)[lvc]
    g_shift = np.rint(np.asarray(k_src, dtype=np.float64) + np.asarray(k_dst, dtype=np.float64)).astype(np.int64)
    gp = -g0 - g_shift[None, :]
    if len(g0) > 0 and len(gc) > 0 and max(int(np.max(np.abs(gc))), int(np.max(np.abs(gp)))) < int(_G_PACK_OFF):
        c_keys = _pack_g_int64(gc)
        c_ord = np.argsort(c_keys)
        c_sorted = c_keys[c_ord]
        gp_keys = _pack_g_int64(gp)
        pos = np.searchsorted(c_sorted, gp_keys, side="right") - 1
        in_b = pos >= 0
        safe_pos = np.where(in_b, pos, 0)
        hit = in_b & (c_sorted[safe_pos] == gp_keys)
        dst = np.where(hit, c_ord[safe_pos], -1)
    else:
        gmap = {(int(r[0]), int(r[1]), int(r[2])): j for j, r in enumerate(gc)}
        dst = np.array([gmap.get((int(r[0]), int(r[1]), int(r[2])), -1) for r in gp], dtype=np.int64)
    c_src = np.conj(psi_k[:, :, lv0])
    if ns == 2:
        c_flip = np.empty_like(c_src)
        c_flip[:, 0, :] = c_src[:, 1, :]
        c_flip[:, 1, :] = -c_src[:, 0, :]
        c_src = c_flip
    elif ns == 4:
        c_flip = np.empty_like(c_src)
        c_flip[:, 0, :] = c_src[:, 1, :]
        c_flip[:, 1, :] = -c_src[:, 0, :]
        c_flip[:, 2, :] = c_src[:, 3, :]
        c_flip[:, 3, :] = -c_src[:, 2, :]
        c_src = c_flip
    out = np.zeros_like(psi_k)
    valid = dst >= 0
    lvc_pos = np.flatnonzero(lvc)
    out[:, :, lvc_pos[dst[valid]]] = c_src[:, :, valid]
    return out


def trs_pair_trim_blocks(psi_k: np.ndarray, blocks, miller_k: np.ndarray, live_k: np.ndarray,
                         kvec: np.ndarray) -> np.ndarray:
    """Apply TRS pairing to sketched blocks at a TRIM k-point (``2 k in Z^3``).

    For each sketched block of even size ``K`` (built from real orthonormal ``Q``), replaces the second half of
    the ``K`` rows by ``T(phi[:K//2])`` (the first half already carries scale ``sqrt(n / K)``, preserving
    ``E[P_tilde] = P`` and enforcing exact ``T P_tilde T^-1 = P_tilde`` to machine precision ``1e-16`` for
    arbitrary complex DFT phases and spinors).  Exact blocks (``mix is None``) and odd-size blocks are left unchanged.
    """
    out = np.array(psi_k, dtype=np.complex128, copy=True)
    pos = 0
    for lo, hi, mix in blocks:
        n = hi - lo
        if n <= 0:
            continue
        if mix is None:
            pos += n
            continue
        k_blk = int(mix.shape[0])
        if k_blk >= 2 and k_blk % 2 == 0:
            half = k_blk // 2
            # The first ``half`` rows of ``mix`` already carry scale sqrt(n / k_blk).
            # Pairing ``phi_half`` with ``T(phi_half)`` gives E[sum_{s<half} (|phi_s><phi_s| + |T phi_s><T phi_s|)]
            # = (n / k_blk) * (half / n) * (P + T P T^-1) = (1/2) * 2 P = P (already exact scale!).
            phi_half = out[pos:pos + half]
            out[pos + half:pos + k_blk] = apply_trs_G(
                phi_half, miller_k, live_k, kvec, miller_k, live_k, kvec)
        pos += k_blk
    return out


def apply_sketch(psi_k, blocks, *, on_device: bool = False) -> np.ndarray:
    """``psi_k (n_band, n_s, n_G)`` of one k -> the sketched band axis ``(sum of block sizes, n_s, n_G)``.

    ``on_device``: form the combinations on this process's device in ``<= _APPLY_CHUNK_BYTES`` band chunks
    (respects the 512 MiB PJRT host-pinned staging ceiling and avoids raw monolithic ``jnp.asarray`` transfers).
    """
    parts = []
    for lo, hi, mix in blocks:
        if hi <= lo:
            continue
        if mix is None:
            parts.append(psi_k[lo:hi])
        elif on_device:
            import jax
            import jax.numpy as jnp
            from jax.sharding import SingleDeviceSharding
            from common.collectives import device_put_process_local

            n, ns, ng = psi_k[lo:hi].shape
            k_out = int(mix.shape[0])
            dev = jax.local_devices()[0]
            sh = SingleDeviceSharding(dev)
            b_step = max(1, min(n, int(_APPLY_CHUNK_BYTES // max(1, ns * ng * 16))))
            acc = np.zeros((k_out, ns * ng), dtype=np.complex128)
            for b0 in range(0, n, b_step):
                b1 = min(n, b0 + b_step)
                m_d = device_put_process_local(np.ascontiguousarray(mix[:, b0:b1], dtype=np.complex128), sh)
                x_d = device_put_process_local(
                    np.ascontiguousarray(psi_k[lo + b0:lo + b1], dtype=np.complex128).reshape(b1 - b0, ns * ng), sh)
                part_d = m_d @ x_d
                jax.block_until_ready(part_d)
                acc += np.asarray(part_d)
                m_d.delete()
                x_d.delete()
                part_d.delete()
            parts.append(acc.reshape(k_out, ns, ng))
        else:
            parts.append(np.tensordot(mix, psi_k[lo:hi], axes=(1, 0)))
    return np.concatenate(parts, axis=0)


def mix_matrix(blocks, n_band: int) -> np.ndarray:
    """The sketch as one matrix ``(n_band', n_band)``: ``apply_sketch(psi, blocks) = M @ psi`` on the band axis
    (identity rows for a block kept exact, the block's mixing rows otherwise)."""
    rows = []
    for lo, hi, mix in blocks:
        if hi <= lo:
            continue
        if mix is None:
            m = np.zeros((hi - lo, int(n_band)), dtype=np.complex128)
            m[np.arange(hi - lo), np.arange(lo, hi)] = 1.0
        else:
            m = np.zeros((mix.shape[0], int(n_band)), dtype=np.complex128)
            m[:, lo:hi] = mix
        rows.append(m)
    return np.concatenate(rows, axis=0)


def exact_bands(left, right, n_occ: int, near=None) -> tuple[np.ndarray, np.ndarray]:
    """The bands the exchange-error estimate needs exactly, as indices on the band axis of ``left`` and ``right``:
    ``(judged, occupied)``.  ``judged``: the left bands the estimate speaks for, ``near (L,) bool`` over the left
    window (``refine_stage.near_gap_bands``: the bands the tolerance is stated for); every left band when
    ``near`` is ``None`` or marks none.  ``occupied``: the occupied right bands (empty when the right window
    holds none).  The estimate's pairs are ``judged x occupied``: its projection costs one FFT per judged band,
    probe, k and q, which is why the bands far below the gap are left out."""
    (l0, l1), (r0, r1) = (int(v) for v in left), (int(v) for v in right)
    o1 = min(max(int(n_occ), r0), r1)
    mask = None if near is None else np.asarray(near, dtype=bool).reshape(-1)
    if mask is not None and mask.shape != (l1 - l0,):
        raise ValueError(f"the near-gap mask has {mask.shape} entries for a left window of {l1 - l0} bands")
    judged = np.arange(l0, l1) if mask is None or not mask.any() else l0 + np.flatnonzero(mask)
    return judged.astype(np.int64), np.arange(r0, o1, dtype=np.int64)


def unique_exact_bands(judged, occupied) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Deduplicate ``judged`` and ``occupied`` into ``(unique_bands, judged_in_unique, occ_in_unique, occ_in_judged)``.

    Preserves ``judged`` first in order, followed by any ``occupied`` bands not already in ``judged``.
    ``occ_in_judged`` is an ``(len(occupied),) int64`` index map into ``0..len(judged)-1`` whenever every
    occupied band is present in ``judged`` (including when ``occupied`` is empty), else ``None``.
    """
    j_arr = np.asarray(judged, dtype=np.int64).reshape(-1)
    o_arr = np.asarray(occupied, dtype=np.int64).reshape(-1)
    pos_of: dict[int, int] = {}
    uniq: list[int] = []
    j_map = np.empty(len(j_arr), dtype=np.int64)
    j_first: dict[int, int] = {}
    for i, b in enumerate(j_arr):
        bi = int(b)
        j_first.setdefault(bi, i)
        p = pos_of.get(bi)
        if p is None:
            p = len(uniq)
            pos_of[bi] = p
            uniq.append(bi)
        j_map[i] = p
    o_map = np.empty(len(o_arr), dtype=np.int64)
    all_in_j = True
    occ_in_j = np.empty(len(o_arr), dtype=np.int64)
    for i, b in enumerate(o_arr):
        bi = int(b)
        p = pos_of.get(bi)
        if p is None:
            p = len(uniq)
            pos_of[bi] = p
            uniq.append(bi)
        o_map[i] = p
        jp = j_first.get(bi)
        if jp is None:
            all_in_j = False
        else:
            occ_in_j[i] = jp
    return np.asarray(uniq, dtype=np.int64), j_map, o_map, (occ_in_j if all_in_j else None)


def carried_rows(blocks, n_band: int, bands) -> np.ndarray:
    """The bands the refinement carries, as one matrix ``(n_band' + len(bands), n_band)`` on the band axis: the
    sketch (:func:`mix_matrix`) followed by one identity row per exact band of ``bands`` (indices, in order;
    a band may appear twice: judged left bands, then occupied right bands)."""
    bands = np.asarray(bands, dtype=np.int64).reshape(-1)
    keep = np.zeros((len(bands), int(n_band)), dtype=np.complex128)
    keep[np.arange(len(bands)), bands] = 1.0
    return np.concatenate([mix_matrix(blocks, n_band), keep], axis=0)


def balanced_carried_rows(
    blocks, n_band: int, unique_bands, n_dev: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a row-balanced mixing matrix ``(n_sk + n_u, n_band)`` with exact rows spread evenly across devices.

    Places each device's share of ``unique_bands`` at the front of its ``rows_per_dev`` slice and its share
    of sketched rows at the tail (zero extra padding rows: ``raw_n_rows == n_sk + n_u``).  When
    :meth:`ShardedCarriedBands.drop_sketch_rows` runs after NUFFT grid construction, EVERY rank shrinks
    uniformly to ``ceil(n_u / n_dev)`` rows in place instead of leaving trailing ranks stuck holding 100%
    exact rows.
    """
    m_sk = mix_matrix(blocks, n_band)
    ub = np.asarray(unique_bands, dtype=np.int64).reshape(-1)
    n_sk, n_u, nd = int(m_sk.shape[0]), int(ub.size), max(1, int(n_dev))
    m_ex = np.zeros((n_u, int(n_band)), dtype=np.complex128)
    if n_u > 0:
        m_ex[np.arange(n_u), ub] = 1.0
    if nd <= 1 or n_sk == 0 or n_u == 0:
        m_cat = np.concatenate([m_sk, m_ex], axis=0)
        return m_cat, np.arange(n_sk, dtype=np.int64), n_sk + np.arange(n_u, dtype=np.int64)

    raw_n = n_sk + n_u
    rpd = -(-raw_n // nd)
    caps = [max(0, min(raw_n, (d + 1) * rpd) - d * rpd) for d in range(nd)]
    ex_cnt = [0] * nd
    rem_ex = n_u
    # Round-robin fill keeps per-device exact counts balanced to within 1 row and <= cap[d].
    while rem_ex > 0:
        progressed = False
        for d in range(nd):
            if rem_ex > 0 and ex_cnt[d] < caps[d]:
                ex_cnt[d] += 1
                rem_ex -= 1
                progressed = True
        if not progressed:
            break

    m_out = np.zeros((raw_n, int(n_band)), dtype=np.complex128)
    sketch_phys = np.empty(n_sk, dtype=np.int64)
    exact_phys = np.empty(n_u, dtype=np.int64)
    ex_cur = 0
    sk_cur = 0
    for d in range(nd):
        base = d * rpd
        cap = caps[d]
        ne = ex_cnt[d]
        if ne > 0:
            m_out[base:base + ne] = m_ex[ex_cur:ex_cur + ne]
            exact_phys[ex_cur:ex_cur + ne] = np.arange(base, base + ne, dtype=np.int64)
            ex_cur += ne
        ns_d = cap - ne
        if ns_d > 0:
            m_out[base + ne:base + cap] = m_sk[sk_cur:sk_cur + ns_d]
            sketch_phys[sk_cur:sk_cur + ns_d] = np.arange(base + ne, base + cap, dtype=np.int64)
            sk_cur += ns_d
    return m_out, sketch_phys, exact_phys


def narrow_reason(blocks_kept, blocks, *, allow_exact_to_sketch: bool = True) -> str | None:
    """Why bands mixed with ``blocks_kept`` cannot give the band axis of ``blocks`` (``None``: they can).

    They can when, block by block (both from :func:`sketch_plan` of the same windows and seed): the spans are
    equal, and either the kept block is exact (any combinations of it can be formed when
    ``allow_exact_to_sketch=True``), or both are sketched, the wanted one with no more combinations, and its
    mixing rows are the first of the kept ones rescaled (:func:`block_mix`; checked on the numbers, not assumed)."""
    for name, (lo_k, hi_k, mix_k), (lo, hi, mix) in zip(("left", "occupied", "empty"), blocks_kept, blocks):
        if (lo_k, hi_k) != (lo, hi):
            return f"the {name} block spans bands [{lo}, {hi}), the kept one [{lo_k}, {hi_k})"
        if hi <= lo:
            continue
        if mix_k is None:
            if (not allow_exact_to_sketch) and mix is not None:
                return (f"the {name} block was kept exact ({hi - lo} bands) and wants {int(mix.shape[0])} "
                        "mixed combinations (row-sharded narrow_view is slice-only)")
            continue
        if mix is None:
            return f"the {name} block is wanted exact and was kept as {int(mix_k.shape[0])} combinations"
        k_kept, k = int(mix_k.shape[0]), int(mix.shape[0])
        if k > k_kept:
            return f"the {name} block wants {k} combinations, more than the {k_kept} kept"
        first = np.sqrt(k_kept / float(k)) * mix_k[:k]
        if not np.allclose(mix, first, rtol=0.0, atol=1e-9 * float(np.abs(first).max())):
            return f"the {name} block's combinations are not the first {k} of the {k_kept} kept"
    return None


def narrow_kept(kept: np.ndarray, blocks_kept, blocks) -> int:
    """IN PLACE: the rows of ``kept (n_k, rows, n_s, n_G)`` mixed with ``blocks_kept`` become, at the front,
    the band axis of ``blocks`` (:func:`apply_sketch` of it); returns its length.  Call only when
    :func:`narrow_reason` is ``None``.

    Per block: the first ``K`` of ``K'`` kept combinations times ``sqrt(K' / K)`` (the scale of
    :func:`sketch_plan`: a subset of the columns of a random orthonormal basis is again one); the block's
    combinations of exact bands that were kept (a host product, ``K n n_s n_G`` operations per k: only blocks
    with no more bands than their kept K); or the exact bands as they are.  Rows only move toward the front and
    the rows behind the kept sketch (the exact bands of the estimate) are not touched, so nothing is allocated
    beyond one block of one k."""
    src = dst = 0
    for (lo, hi, mix_k), (_, _, mix) in zip(blocks_kept, blocks):
        n = hi - lo
        if n <= 0:
            continue
        rows_k = n if mix_k is None else int(mix_k.shape[0])
        rows = n if mix is None else int(mix.shape[0])
        for i in range(kept.shape[0]):
            if mix_k is not None:
                scale = np.sqrt(rows_k / float(rows))
                if scale != 1.0 or dst != src:
                    # forward, in pieces no longer than the shift: a piece's target never overlaps its source
                    # nor any source row still to come
                    step = rows if dst == src else src - dst
                    for j in range(0, rows, step):
                        m = min(step, rows - j)
                        np.multiply(kept[i, src + j:src + j + m], scale, out=kept[i, dst + j:dst + j + m])
            elif mix is not None:
                kept[i, dst:dst + rows] = np.tensordot(mix, kept[i, src:src + n], axes=(1, 0))
            elif dst != src:
                kept[i, dst:dst + n] = kept[i, src:src + n].copy()
        src, dst = src + rows_k, dst + rows
    return dst


# ── mesh: the combinations formed on the devices ─────────────────────────────────────────────────────────────────────
def chunk_plan(n_k: int, n_band: int, n_rows: int, n_s: int, n_g: int, n_dev: int,
               chunk_bytes: int = MIX_CHUNK_BYTES) -> tuple[int, int]:
    """``(k_chunk, band_chunk)`` of :func:`mix_band_chunks`, from the shapes alone (the same on every process and
    card).  ``k_chunk``: the largest divisor of ``n_k`` whose mixed bands ``k_chunk n_rows n_s n_G`` fit
    ``chunk_bytes`` (1 when one k does not: it then runs alone), so one program serves every k chunk.
    ``band_chunk``: the bands of one load, ``n_dev`` times what fits ``chunk_bytes`` on one device for
    ``k_chunk`` k, at most ``n_band``."""
    per_k = max(1, int(n_rows) * int(n_s) * int(n_g) * 16)
    cap = max(1, int(chunk_bytes) // per_k)
    k_chunk = max(d for d in range(1, int(n_k) + 1) if int(n_k) % d == 0 and d <= cap)
    per_band = max(1, k_chunk * int(n_s) * int(n_g) * 16)
    band_chunk = min(int(n_band), max(1, int(chunk_bytes) // per_band) * max(1, int(n_dev)))
    return k_chunk, band_chunk


def _mix_programs(mesh, k_chunk: int, n_rows: int, n_s: int, n_g: int, r_blk: int | None = None):
    """``(zeros, add_dense, add_exact, total)`` for one k chunk (``sharded=False`` path).

    Per-device partial sums ``(n_dev, k_chunk, n_rows, n_s, n_G)`` are sharded over the devices and updated
    in place via ``donate_argnums=(0,)``: active dense row tiles of height ``r_blk`` run a local GEMM only over
    their non-zero support and 1-hot exact rows scatter-add with zero GEMM, followed by one rank-ordered sum
    per k chunk at :meth:`ChunkMixer.end`.
    """
    rb = int(n_rows) if r_blk is None else int(r_blk)
    key = ("mix", mesh, int(k_chunk), int(n_rows), int(n_s), int(n_g), rb)
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    import jax
    import jax.numpy as jnp
    from jax import lax, shard_map
    from jax.sharding import NamedSharding, PartitionSpec

    from common.collectives import ordered_psum

    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    by_dev = PartitionSpec(axes)
    ns_i = int(n_s)
    ng_i = int(n_g)

    def local_add_dense(acc_loc, mix_loc, x_loc, row_off):
        kc, bl = x_loc.shape[0], x_loc.shape[1]
        part = jnp.einsum("sb,kbr->ksr", mix_loc, x_loc.reshape(kc, bl, ns_i * ng_i)).reshape(
            kc, rb, ns_i, ng_i)
        cur = lax.dynamic_slice_in_dim(acc_loc, row_off, rb, axis=2)
        return lax.dynamic_update_slice_in_dim(acc_loc, cur + part[None], row_off, axis=2)

    def local_add_exact(acc_loc, x_loc, dst_idx_loc, dst_mask_loc):
        x_masked = jnp.where(dst_mask_loc[None, :, None, None], x_loc, jnp.zeros_like(x_loc))
        return acc_loc.at[:, :, dst_idx_loc].add(x_masked[None])

    def local_sum(acc_loc):                     # one ordered sum over the devices: the same array everywhere
        return ordered_psum(acc_loc[0], axes) if n_dev > 1 else acc_loc[0]

    zeros = jax.jit(lambda: jnp.zeros((n_dev, int(k_chunk), int(n_rows), ns_i, ng_i), jnp.complex128),
                    out_shardings=NamedSharding(mesh, by_dev))
    add_dense = jax.jit(
        shard_map(
            local_add_dense, mesh=mesh,
            in_specs=(by_dev, PartitionSpec(None, axes), PartitionSpec(None, axes, None, None), PartitionSpec()),
            out_specs=by_dev, check_vma=False,
        ),
        donate_argnums=(0,),
    )
    add_exact = jax.jit(
        shard_map(
            local_add_exact, mesh=mesh,
            in_specs=(by_dev, PartitionSpec(None, axes, None, None), PartitionSpec(axes), PartitionSpec(axes)),
            out_specs=by_dev, check_vma=False,
        ),
        donate_argnums=(0,),
    )
    total = jax.jit(shard_map(local_sum, mesh=mesh, in_specs=(by_dev,), out_specs=PartitionSpec(),
                              check_vma=False))
    _PROGRAMS[key] = (zeros, add_dense, add_exact, total)
    return _PROGRAMS[key]


def _mix_sharded_g_programs(mesh, k_chunk: int, n_rows_pad: int, n_s: int, n_g: int, r_blk: int,
                            r_step: int | None = None):
    """G-sharded ``ChunkMixer`` programs: ``acc`` stays sharded along G ``P(None, None, None, axes)`` during
    accumulation so each band chunk runs ONE ``lax.all_to_all`` (``band -> G``) followed by purely local GEMMs
    on active dense row tiles and local sparse scatters for 1-hot exact rows (zero per-chunk ``psum_scatter``
    and zero floating-point reduction across ranks!).  At :meth:`ChunkMixer.end`, slabbed ``g_to_row_slab``
    runs bounded ``<= 256 MiB/dev`` ``lax.all_to_all`` (``G -> row``) slabs directly into host staging, keeping
    peak HBM at ``~1x acc + <= 512 MiB`` instead of ``3x acc``."""
    n_dev = int(mesh.devices.size)
    rows_per_dev = int(n_rows_pad) // n_dev
    rs = rows_per_dev if r_step is None else max(1, min(rows_per_dev, int(r_step)))
    key = ("mix_sharded_g", mesh, int(k_chunk), int(n_rows_pad), int(n_s), int(n_g), int(r_blk), rs)
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    import jax
    import jax.numpy as jnp
    from jax import lax, shard_map
    from jax.sharding import NamedSharding, PartitionSpec

    axes = tuple(mesh.axis_names)
    ng_pad = -(-int(n_g) // n_dev) * n_dev
    ng_loc = ng_pad // n_dev
    g_spec = PartitionSpec(None, None, None, axes)
    row_spec = PartitionSpec(None, axes, None, None)
    rep_spec = PartitionSpec()
    rb = int(r_blk)
    ng_i = int(n_g)
    ns_i = int(n_s)

    def _band_to_g_local(arr_loc):
        x_pad = jnp.pad(arr_loc, ((0, 0), (0, 0), (0, 0), (0, ng_pad - ng_i))) if ng_pad > ng_i else arr_loc
        return lax.all_to_all(x_pad, axes, split_axis=3, concat_axis=1, tiled=True) if n_dev > 1 else x_pad

    def _add_dense_local(acc_loc, m_blk, x_g_loc, row_off):
        kc, nb_p = x_g_loc.shape[0], x_g_loc.shape[1]
        part = jnp.einsum("sb,kbr->ksr", m_blk, x_g_loc.reshape(kc, nb_p, ns_i * ng_loc)).reshape(
            kc, rb, ns_i, ng_loc)
        cur = lax.dynamic_slice_in_dim(acc_loc, row_off, rb, axis=1)
        return lax.dynamic_update_slice_in_dim(acc_loc, cur + part, row_off, axis=1)

    def _add_exact_local(acc_loc, x_g_loc, dst_idx, dst_mask):
        x_masked = jnp.where(dst_mask[None, :, None, None], x_g_loc, jnp.zeros_like(x_g_loc))
        return acc_loc.at[:, dst_idx].add(x_masked)

    def _g_to_row_slab_local(acc_loc, r0):
        kc = acc_loc.shape[0]
        acc_5d = acc_loc.reshape(kc, n_dev, rows_per_dev, ns_i, ng_loc)
        sl = lax.dynamic_slice_in_dim(acc_5d, r0, rs, axis=2).reshape(kc, n_dev * rs, ns_i, ng_loc)
        r_pad = lax.all_to_all(sl, axes, split_axis=1, concat_axis=3, tiled=True) if n_dev > 1 else sl
        return r_pad[:, :, :, :ng_i]

    zeros = jax.jit(
        lambda: jnp.zeros((int(k_chunk), int(n_rows_pad), ns_i, ng_pad), jnp.complex128),
        out_shardings=NamedSharding(mesh, g_spec),
    )
    band_to_g = jax.jit(shard_map(
        _band_to_g_local, mesh=mesh, in_specs=(row_spec,), out_specs=g_spec, check_vma=False))
    add_dense = jax.jit(
        shard_map(_add_dense_local, mesh=mesh, in_specs=(g_spec, rep_spec, g_spec, rep_spec),
                  out_specs=g_spec, check_vma=False),
        donate_argnums=(0,),
    )
    add_exact = jax.jit(
        shard_map(_add_exact_local, mesh=mesh, in_specs=(g_spec, g_spec, rep_spec, rep_spec),
                  out_specs=g_spec, check_vma=False),
        donate_argnums=(0,),
    )
    g_to_row_slab = jax.jit(shard_map(
        _g_to_row_slab_local, mesh=mesh, in_specs=(g_spec, rep_spec), out_specs=row_spec, check_vma=False))
    _PROGRAMS[key] = (zeros, band_to_g, add_dense, add_exact, g_to_row_slab)
    return _PROGRAMS[key]


def _psum_row_slab_program(mesh):
    """Lockstep all-reduce over ``mesh`` summing disjoint per-device row contributions ``(n_dev, m, ns, ng)`` -> ``(m, ns, ng)``."""
    key = ("psum_row_slab", mesh)
    if key not in _PROGRAMS:
        import jax
        from jax import shard_map
        from jax.sharding import PartitionSpec as P
        from common.collectives import ordered_psum

        axes = tuple(mesh.axis_names)
        n_dev = int(mesh.devices.size)

        def _sum_local(slab):
            # slab: (1, m, ns, ng) on each device -> sum across all devices -> (m, ns, ng) replicated
            return ordered_psum(slab[0], axes) if n_dev > 1 else slab[0]

        _PROGRAMS[key] = jax.jit(shard_map(
            _sum_local, mesh=mesh, in_specs=P(axes), out_specs=P(), check_vma=False))
    return _PROGRAMS[key]


def _grid_slot_update_program(dev=None):
    """In-place donated ``dynamic_update_slice`` for building ``(n_slots_dev, N1, N2, N3, ch_loc)`` without 2x HBM."""
    del dev
    key = ("grid_slot_upd",)
    if key not in _PROGRAMS:
        import jax
        from jax import lax

        def _refine_update_grid_slot(dst, src, si, ci):
            return lax.dynamic_update_slice(dst, src[None], (si, 0, 0, 0, ci))

        _PROGRAMS[key] = jax.jit(_refine_update_grid_slot, donate_argnums=(0,))
    return _PROGRAMS[key]


def _k_band_update_mesh(mesh):
    """Lockstep donated ``shard_map`` slice update into ``psi_d (nk_pad, nb, n_s, n_g)`` sharded ``P(axes)``."""
    key = ("k_band_upd_mesh", mesh)
    if key not in _PROGRAMS:
        import jax
        import jax.numpy as jnp
        from jax import lax, shard_map
        from jax.sharding import PartitionSpec as P

        axes = tuple(mesh.axis_names)
        by_k = P(axes)

        def _refine_update_k_band_mesh(dst_loc, ch_loc, pos_i, b0_i):
            nk_loc = dst_loc.shape[0]
            rank = jnp.int32(0)
            for ax in axes:
                rank = rank * jnp.int32(int(mesh.shape[ax])) + lax.axis_index(ax)
            k0 = rank * nk_loc
            is_owner = (pos_i >= k0) & (pos_i < k0 + nk_loc)
            z0 = jnp.int32(0)
            ki = jnp.where(is_owner, pos_i - k0, z0)
            cur = lax.dynamic_slice(dst_loc, (ki, b0_i, z0, z0), (1, ch_loc.shape[1], ch_loc.shape[2], ch_loc.shape[3]))
            upd = jnp.where(is_owner, ch_loc, cur)
            return lax.dynamic_update_slice(dst_loc, upd, (ki, b0_i, z0, z0))

        _PROGRAMS[key] = jax.jit(
            shard_map(
                _refine_update_k_band_mesh, mesh=mesh,
                in_specs=(by_k, by_k, P(), P()), out_specs=by_k, check_vma=False,
            ),
            donate_argnums=(0,),
        )
    return _PROGRAMS[key]


class ShardedCarriedBands:
    """Host storage for carried bands sharded along the row (band) axis across ``P`` ranks: ``O(WFN / P)`` RAM.

    Process ``p`` owns local devices ``local_ords`` and stores ``local_data`` of shape
    ``(n_k, len(local_ords) * rows_per_dev, n_s, n_g)`` representing global rows
    ``[ord * rows_per_dev : (ord + 1) * rows_per_dev)`` for each local device ordinal ``ord``.
    Optional ``row_map`` / ``row_scale`` enable zero-copy narrowing (:meth:`narrow_view`).

    All multi-process distribution methods (:meth:`gather_rows_lockstep`, :meth:`apply_trim_pairing_inplace`,
    :meth:`to_k_sharded_device`, :meth:`to_replicated_device`, :meth:`to_ng_sharded_device`, :meth:`build_kb_grids`)
    execute strictly identical lockstep collectives across every process in ``<= 256 MiB`` chunks (zero NCCL
    deadlocks, zero PJRT > 512 MiB pinned-pool spikes).
    """

    def __init__(self, local_data: np.ndarray, *, n_rows: int, rows_per_dev: int, mesh,
                 local_ords: list[int], row_map: np.ndarray | None = None,
                 row_scale: np.ndarray | None = None, raw_n_rows: int | None = None,
                 unique_exact_bands: np.ndarray | None = None,
                 judged_in_unique: np.ndarray | None = None,
                 occ_in_unique: np.ndarray | None = None,
                 occ_in_judged: np.ndarray | None = None,
                 exact_unique_offset: int | None = None,
                 exact_phys_rows: np.ndarray | None = None):
        self.local_data = local_data
        self.n_k = int(local_data.shape[0])
        self.n_rows = int(n_rows)
        self.raw_n_rows = int(n_rows if raw_n_rows is None else raw_n_rows)
        self.rows_per_dev = int(rows_per_dev)
        self.n_s = int(local_data.shape[2])
        self.n_g = int(local_data.shape[3])
        self.mesh = mesh
        self.local_ords = list(local_ords)
        self.n_dev = int(mesh.devices.size)
        self.n_rows_pad = self.n_dev * self.rows_per_dev
        self.row_map = None if row_map is None else np.asarray(row_map, dtype=np.int64)
        self.row_scale = None if row_scale is None else np.asarray(row_scale, dtype=np.float64)
        self.unique_exact_bands = None if unique_exact_bands is None else np.asarray(unique_exact_bands, dtype=np.int64)
        self.judged_in_unique = None if judged_in_unique is None else np.asarray(judged_in_unique, dtype=np.int64)
        self.occ_in_unique = None if occ_in_unique is None else np.asarray(occ_in_unique, dtype=np.int64)
        self.occ_in_judged = None if occ_in_judged is None else np.asarray(occ_in_judged, dtype=np.int64)
        self.exact_unique_offset = None if exact_unique_offset is None else int(exact_unique_offset)
        self.exact_phys_rows = None if exact_phys_rows is None else np.asarray(exact_phys_rows, dtype=np.int64)
        self._sketch_dropped = False

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (self.n_k, self.n_rows, self.n_s, self.n_g)

    @property
    def host_bytes(self) -> int:
        return int(self.local_data.nbytes)

    @property
    def n_exact_unique(self) -> int:
        return 0 if self.unique_exact_bands is None else int(len(self.unique_exact_bands))

    def with_exact_dedup(self, n_sketch: int, unique_bands, judged_in_unique, occ_in_unique,
                         *, occ_in_judged=None, sketch_phys=None, exact_phys=None) -> "ShardedCarriedBands":
        """Zero-copy view exposing logical ``[sketch, judged, occupied]`` rows over deduplicated physical exact rows.

        ``self`` holds ``n_sketch`` sketched rows and ``len(unique_bands)`` unique exact rows in
        ``local_data`` (either contiguous ``[sketch, exact]`` or balanced via ``sketch_phys``/``exact_phys``).
        The returned view shares ``self.local_data`` with zero host reallocation while exposing exact
        backward-compatible logical indices ``[0..n_sketch + len(judged) + len(occupied))`` plus explicit
        ``unique_exact_bands`` / ``judged_in_unique`` / ``occ_in_unique`` / ``occ_in_judged`` metadata for
        zero-duplication validation consumers.
        """
        n_sk = int(n_sketch)
        ub = np.asarray(unique_bands, dtype=np.int64).reshape(-1)
        jm = np.asarray(judged_in_unique, dtype=np.int64).reshape(-1)
        om = np.asarray(occ_in_unique, dtype=np.int64).reshape(-1)
        if occ_in_judged is None:
            j_pos = {int(u): i for i, u in enumerate(jm)}
            if all(int(u) in j_pos for u in om):
                o_in_j = np.array([j_pos[int(u)] for u in om], dtype=np.int64)
            else:
                o_in_j = None
        else:
            o_in_j = np.asarray(occ_in_judged, dtype=np.int64).reshape(-1)
        if sketch_phys is not None and exact_phys is not None:
            sk_map = np.asarray(sketch_phys, dtype=np.int64).reshape(-1)
            sk_sc = np.ones(len(sk_map), dtype=np.float64)
            ex_phys = np.asarray(exact_phys, dtype=np.int64).reshape(-1)
            ex_sc = np.ones(len(ex_phys), dtype=np.float64)
            raw_ex_off = int(ex_phys[0]) if len(ex_phys) else 0
        elif self.row_map is None:
            sk_map = np.arange(n_sk, dtype=np.int64)
            sk_sc = np.ones(n_sk, dtype=np.float64)
            ex_phys = n_sk + np.arange(len(ub), dtype=np.int64)
            ex_sc = np.ones(len(ub), dtype=np.float64)
            raw_ex_off = n_sk
        else:
            sk_map = self.row_map[:n_sk]
            sk_sc = self.row_scale[:n_sk]
            ex_phys = self.row_map[n_sk:n_sk + len(ub)]
            ex_sc = self.row_scale[n_sk:n_sk + len(ub)]
            raw_ex_off = int(self.row_map[n_sk]) if len(ub) else n_sk
        rm = np.concatenate([sk_map, ex_phys[jm], ex_phys[om]])
        rs = np.concatenate([sk_sc, ex_sc[jm], ex_sc[om]])
        return ShardedCarriedBands(
            self.local_data, n_rows=len(rm), rows_per_dev=self.rows_per_dev,
            mesh=self.mesh, local_ords=self.local_ords,
            row_map=rm, row_scale=rs, raw_n_rows=self.raw_n_rows,
            unique_exact_bands=ub, judged_in_unique=jm, occ_in_unique=om,
            occ_in_judged=o_in_j, exact_unique_offset=raw_ex_off,
            exact_phys_rows=ex_phys,
        )

    def unique_exact_view(self) -> "ShardedCarriedBands":
        """Zero-copy view whose logical rows ``0..n_exact_unique`` are the deduplicated physical exact bands."""
        if self.unique_exact_bands is None or self.exact_unique_offset is None:
            raise ValueError("ShardedCarriedBands carries no deduplicated exact-band metadata")
        n_u = int(len(self.unique_exact_bands))
        off = int(self.exact_unique_offset)
        rm = (np.asarray(self.exact_phys_rows, dtype=np.int64)
              if self.exact_phys_rows is not None else np.arange(off, off + n_u, dtype=np.int64))
        rs = np.ones(n_u, dtype=np.float64)
        return ShardedCarriedBands(
            self.local_data, n_rows=n_u, rows_per_dev=self.rows_per_dev,
            mesh=self.mesh, local_ords=self.local_ords,
            row_map=rm, row_scale=rs, raw_n_rows=self.raw_n_rows,
            unique_exact_bands=self.unique_exact_bands,
            judged_in_unique=self.judged_in_unique,
            occ_in_unique=self.occ_in_unique,
            occ_in_judged=self.occ_in_judged,
            exact_unique_offset=off,
            exact_phys_rows=rm,
        )

    def drop_sketch_rows(self, n_sketch: int) -> int:
        """Compact ``local_data`` in place to retain ONLY exact rows after NUFFT grids & probes are built.

        Frees ``O(n_sketch / P)`` host RAM per rank with zero transient host allocation when ``local_data``
        is uniquely owned (``ndarray.resize(refcheck=True)``) and trims the glibc heap.  Marks logical
        sketched rows ``[0, n_sketch)`` with sentinel ``-1`` so stale reads fail loudly.  Returns bytes freed
        on this process.
        """
        import gc
        if self._sketch_dropped:
            return 0
        n_sk = int(n_sketch)
        if n_sk <= 0 or n_sk >= self.n_rows:
            return 0
        old_rpd = int(self.rows_per_dev)
        old_bytes = int(self.local_data.nbytes)
        if self.row_map is None:
            rm_cur = np.arange(self.n_rows, dtype=np.int64)
            rs_cur = np.ones(self.n_rows, dtype=np.float64)
        else:
            rm_cur = self.row_map.copy()
            rs_cur = self.row_scale.copy()
        ex_phys_set = set(int(p) for p in rm_cur[n_sk:] if int(p) >= 0)
        if self.exact_phys_rows is not None:
            ex_phys_set.update(int(p) for p in self.exact_phys_rows if int(p) >= 0)
        if not ex_phys_set:
            return 0
        kept_by_dev: list[list[int]] = [[] for _ in range(self.n_dev)]
        for p in sorted(ex_phys_set):
            d = p // old_rpd
            if 0 <= d < self.n_dev:
                kept_by_dev[d].append(p - d * old_rpd)
        new_rpd = max((len(v) for v in kept_by_dev), default=0)
        if new_rpd <= 0 or new_rpd >= old_rpd:
            return 0
        phys_remap: dict[int, int] = {}
        for d in range(self.n_dev):
            for new_loc, old_loc in enumerate(kept_by_dev[d]):
                phys_remap[d * old_rpd + old_loc] = d * new_rpd + new_loc

        n_loc = len(self.local_ords)
        new_shape = (self.n_k, n_loc * new_rpd, self.n_s, self.n_g)
        elem_row = self.n_s * self.n_g
        can_inplace = bool(
            isinstance(self.local_data, np.ndarray)
            and self.local_data.flags.owndata
            and self.local_data.flags.c_contiguous
        )
        if can_inplace:
            gc.collect()
            flat = self.local_data.reshape(-1)
            # Strictly forward-safe: (k * n_loc + di) * new_rpd + j <= (k * n_loc + di) * old_rpd + old_loc
            # because new_rpd <= old_rpd and j <= old_loc (kept_by_dev[oi] is strictly ascending).
            for k in range(self.n_k):
                k_src_base = k * n_loc * old_rpd
                k_dst_base = k * n_loc * new_rpd
                for di, oi in enumerate(self.local_ords):
                    src_d = k_src_base + di * old_rpd
                    dst_d = k_dst_base + di * new_rpd
                    kept_locs = kept_by_dev[oi]
                    for j, old_loc in enumerate(kept_locs):
                        dst_off = (dst_d + j) * elem_row
                        src_off = (src_d + old_loc) * elem_row
                        if dst_off != src_off:
                            flat[dst_off:dst_off + elem_row] = flat[src_off:src_off + elem_row]
                    if len(kept_locs) < new_rpd:
                        z0 = (dst_d + len(kept_locs)) * elem_row
                        z1 = (dst_d + new_rpd) * elem_row
                        flat[z0:z1] = 0.0
            del flat
            try:
                self.local_data.resize(new_shape, refcheck=True)
            except ValueError:
                self.local_data = np.ascontiguousarray(
                    self.local_data.reshape(-1)[:int(np.prod(new_shape))].reshape(new_shape)
                )
        else:
            new_arr = np.zeros(new_shape, dtype=self.local_data.dtype)
            for di, oi in enumerate(self.local_ords):
                src_d = di * old_rpd
                dst_d = di * new_rpd
                for j, old_loc in enumerate(kept_by_dev[oi]):
                    new_arr[:, dst_d + j] = self.local_data[:, src_d + old_loc]
            self.local_data = new_arr

        new_rm = np.full(self.n_rows, -1, dtype=np.int64)
        for i in range(n_sk, self.n_rows):
            new_rm[i] = phys_remap[int(rm_cur[i])]
        self.row_map = new_rm
        self.row_scale = rs_cur
        if self.exact_phys_rows is not None:
            self.exact_phys_rows = np.array([phys_remap[int(p)] for p in self.exact_phys_rows], dtype=np.int64)
            self.exact_unique_offset = int(self.exact_phys_rows[0]) if len(self.exact_phys_rows) else 0
        elif self.unique_exact_bands is not None and self.exact_unique_offset is not None:
            n_u = int(len(self.unique_exact_bands))
            off = int(self.exact_unique_offset)
            self.exact_phys_rows = np.array([phys_remap[off + i] for i in range(n_u)], dtype=np.int64)
            self.exact_unique_offset = int(self.exact_phys_rows[0]) if n_u else 0
        self.rows_per_dev = new_rpd
        self.raw_n_rows = self.n_dev * new_rpd
        self.n_rows_pad = self.n_dev * new_rpd
        self._sketch_dropped = True
        freed = max(0, old_bytes - int(self.local_data.nbytes))
        if freed > 0:
            try:
                from common.collectives import _maybe_trim_host_heap
                _maybe_trim_host_heap(freed)
            except (ImportError, AttributeError):
                pass
        return freed

    def local_row_range(self, dev_idx: int) -> tuple[int, int]:
        oi = self.local_ords[dev_idx]
        return oi * self.rows_per_dev, min(self.raw_n_rows, (oi + 1) * self.rows_per_dev)

    def narrow_view(self, kept_blocks, target_blocks, exact_at: int) -> tuple["ShardedCarriedBands", int, int]:
        """Zero-copy narrowed view matching :func:`narrow_kept` for ``(kept_blocks -> target_blocks)`` plus exact rows.

        Rejects exact-to-sketched blocks (``mk is None and mt is not None``) rather than silently truncating
        raw bands.  Returns ``(view, n_sketch_new, exact_at_new)`` sharing ``self.local_data`` with zero host
        reallocation.
        """
        why = narrow_reason(kept_blocks, target_blocks, allow_exact_to_sketch=False)
        if why is not None:
            raise ValueError(why)
        src_idx, scales = [], []
        src = 0
        for (lo, hi, mk), (_, _, mt) in zip(kept_blocks, target_blocks):
            if hi <= lo:
                continue
            rows_k = (hi - lo) if mk is None else int(mk.shape[0])
            rows_t = (hi - lo) if mt is None else int(mt.shape[0])
            sc = 1.0 if (mk is None or rows_t == rows_k) else float(np.sqrt(rows_k / float(rows_t)))
            for j in range(rows_t):
                r_pos = src + j
                if self.row_map is None:
                    src_idx.append(r_pos)
                    scales.append(sc)
                else:
                    src_idx.append(int(self.row_map[r_pos]))
                    scales.append(sc * float(self.row_scale[r_pos]))
            src += rows_k
        n_sk_new = len(src_idx)
        n_ex = self.n_rows - int(exact_at)
        for j in range(n_ex):
            r_pos = int(exact_at) + j
            if self.row_map is None:
                src_idx.append(r_pos)
                scales.append(1.0)
            else:
                src_idx.append(int(self.row_map[r_pos]))
                scales.append(float(self.row_scale[r_pos]))
        view = ShardedCarriedBands(
            self.local_data, n_rows=len(src_idx), rows_per_dev=self.rows_per_dev,
            mesh=self.mesh, local_ords=self.local_ords,
            row_map=np.asarray(src_idx, dtype=np.int64),
            row_scale=np.asarray(scales, dtype=np.float64),
            raw_n_rows=self.raw_n_rows,
            unique_exact_bands=self.unique_exact_bands,
            judged_in_unique=self.judged_in_unique,
            occ_in_unique=self.occ_in_unique,
            occ_in_judged=self.occ_in_judged,
            exact_unique_offset=self.exact_unique_offset,
            exact_phys_rows=self.exact_phys_rows,
        )
        return view, n_sk_new, n_sk_new

    def gather_rows_lockstep(self, k: int, r0: int, r1: int, *, force_collective: bool = False) -> np.ndarray:
        """Lockstep all-gather of ONLY global rows ``[r0, r1)`` of a single ``k`` in ``<= 256 MiB`` band chunks.

        Must be called by ALL processes with identical ``(k, r0, r1)``.  Never transfers unrelated rows outside
        ``[r0, r1)`` and obeys the ``<= 512 MiB`` PJRT staging rule.
        """
        import jax
        from jax.sharding import NamedSharding, PartitionSpec as P, SingleDeviceSharding
        from common.collectives import device_put_process_local

        k = int(k)
        r0, r1 = int(r0), int(r1)
        count = max(0, r1 - r0)
        if count == 0:
            return np.zeros((0, self.n_s, self.n_g), dtype=np.complex128)
        if self.row_map is not None and np.any(self.row_map[r0:r1] < 0):
            raise RuntimeError(
                f"ShardedCarriedBands.gather_rows_lockstep: requested rows [{r0}, {r1}) "
                "include sketched rows already evicted after NUFFT grid construction"
            )
        if (not force_collective) and jax.process_count() == 1 and len(self.local_ords) == self.n_dev:
            if self.row_map is None:
                return np.ascontiguousarray(self.local_data[k, r0:r1])
            rm = self.row_map[r0:r1]
            sc = self.row_scale[r0:r1]
            out = np.ascontiguousarray(self.local_data[k, rm])
            if np.any(sc != 1.0):
                out = out * sc[:, None, None]
            return out

        by_dev = NamedSharding(self.mesh, P(tuple(self.mesh.axis_names)))
        psum_fn = _psum_row_slab_program(self.mesh)
        flat_devs = list(self.mesh.devices.flat)
        b_step = max(1, min(count, int(_HOST_STAGE_BYTES // max(1, self.n_s * self.n_g * 16))))
        out = np.empty((count, self.n_s, self.n_g), dtype=np.complex128)
        k_data = self.local_data[k]
        for b0 in range(r0, r1, b_step):
            b1 = min(r1, b0 + b_step)
            m = b1 - b0
            dev_shards = []
            rm_b = None if self.row_map is None else self.row_map[b0:b1]
            sc_b = None if self.row_scale is None else self.row_scale[b0:b1]
            for di, oi in enumerate(self.local_ords):
                dev = flat_devs[oi]
                g_lo = oi * self.rows_per_dev
                g_hi = min(self.raw_n_rows, (oi + 1) * self.rows_per_dev)
                buf = np.zeros((1, m, self.n_s, self.n_g), dtype=np.complex128)
                if rm_b is None:
                    ov_lo, ov_hi = max(b0, g_lo), min(b1, g_hi)
                    if ov_lo < ov_hi:
                        src_lo = di * self.rows_per_dev + (ov_lo - g_lo)
                        src_hi = di * self.rows_per_dev + (ov_hi - g_lo)
                        buf[0, ov_lo - b0:ov_hi - b0] = k_data[src_lo:src_hi]
                else:
                    hit = np.flatnonzero((rm_b >= g_lo) & (rm_b < g_hi))
                    if hit.size:
                        src_idx = di * self.rows_per_dev + (rm_b[hit] - g_lo)
                        vals = k_data[src_idx]
                        sc_h = sc_b[hit]
                        buf[0, hit] = vals * sc_h[:, None, None] if np.any(sc_h != 1.0) else vals
                sh_d = device_put_process_local(buf, SingleDeviceSharding(dev))
                jax.block_until_ready(sh_d)
                dev_shards.append(sh_d)
            arr = jax.make_array_from_single_device_arrays((self.n_dev, m, self.n_s, self.n_g), by_dev, dev_shards)
            del dev_shards
            rep = psum_fn(arr)
            jax.block_until_ready(rep)
            arr.delete()
            out[b0 - r0:b1 - r0] = np.asarray(rep.addressable_data(0))
            rep.delete()
        return out

    def gather_rows_for_k(self, k: int, r0: int, r1: int) -> np.ndarray:
        """All-gather global rows ``[r0, r1)`` of a single ``k`` across ranks in ``<= 256 MiB`` chunks."""
        return self.gather_rows_lockstep(k, r0, r1)

    def apply_trim_pairing_inplace(self, k_slot: int, blocks, miller_k: np.ndarray, live_k: np.ndarray,
                                   kvec: np.ndarray, *, force_collective: bool = False) -> None:
        """Lockstep in-place TRIM TRS pairing for sketched blocks at ``k_slot`` across all ranks."""
        k_slot = int(k_slot)
        pos = 0
        for lo, hi, mix in blocks:
            n = hi - lo
            if n <= 0:
                continue
            if mix is None:
                pos += n
                continue
            k_blk = int(mix.shape[0])
            if k_blk >= 2 and k_blk % 2 == 0:
                half = k_blk // 2
                # Lockstep gather of phi_half across all ranks (<= 256 MiB chunks, already scaled by row_scale)
                phi_half = self.gather_rows_lockstep(k_slot, pos, pos + half, force_collective=force_collective)
                dst_lo, dst_hi = pos + half, pos + k_blk
                rm_d = None if self.row_map is None else self.row_map[dst_lo:dst_hi]
                sc_d = None if self.row_scale is None else self.row_scale[dst_lo:dst_hi]
                for di, oi in enumerate(self.local_ords):
                    g_lo = oi * self.rows_per_dev
                    g_hi = min(self.raw_n_rows, (oi + 1) * self.rows_per_dev)
                    d_off = di * self.rows_per_dev
                    if rm_d is None:
                        ov_lo, ov_hi = max(dst_lo, g_lo), min(dst_hi, g_hi)
                        if ov_lo < ov_hi:
                            src_sub = phi_half[ov_lo - dst_lo:ov_hi - dst_lo]
                            paired = apply_trs_G(src_sub, miller_k, live_k, kvec, miller_k, live_k, kvec)
                            self.local_data[k_slot, d_off + (ov_lo - g_lo):d_off + (ov_hi - g_lo)] = paired
                    else:
                        hit = np.flatnonzero((rm_d >= g_lo) & (rm_d < g_hi))
                        if hit.size:
                            paired = apply_trs_G(phi_half[hit], miller_k, live_k, kvec, miller_k, live_k, kvec)
                            # Divide out row_scale[dst] so later gather_rows_lockstep recovers exact paired!
                            sc_h = sc_d[hit]
                            if np.any(sc_h != 1.0):
                                paired = paired / sc_h[:, None, None]
                            self.local_data[k_slot, d_off + (rm_d[hit] - g_lo)] = paired
                del phi_half
            pos += k_blk

    def to_k_sharded_device(self, k_slots, k_is_conj, k_src_full, k_dst_full, miller, live, kpts,
                            r0: int, r1: int, mesh, *, force_collective: bool = False):
        """Lockstep build of ``(nk_pad, r1 - r0, n_s, n_g)`` sharded ``P(axes)`` across ``mesh``."""
        import jax
        import jax.numpy as jnp
        from jax.sharding import NamedSharding, PartitionSpec as P, SingleDeviceSharding
        from common.collectives import device_put_process_local

        r0, r1 = int(r0), int(r1)
        nb = r1 - r0
        nk = len(k_slots)
        n_dev = int(mesh.devices.size)
        nk_pad = -(-nk // n_dev) * n_dev
        by_k = NamedSharding(mesh, P(tuple(mesh.axis_names)))
        rep = NamedSharding(mesh, P())
        shape_psi = (nk_pad, nb, self.n_s, self.n_g)

        # Allocate 1x HBM target buffer sharded P(axes) in lockstep across all ranks
        z_key = ("zeros_psi_k", mesh, shape_psi)
        if z_key not in _PROGRAMS:
            def _refine_alloc_psi_k():
                return jnp.zeros(shape_psi, dtype=jnp.complex128)
            _PROGRAMS[z_key] = jax.jit(_refine_alloc_psi_k, out_shardings=by_k)
        psi_d = _PROGRAMS[z_key]()

        # Map each local device -> its owned [k0, k1) range
        dev_ranges = []
        for dev, idx in by_k.addressable_devices_indices_map(shape_psi).items():
            k0 = 0 if idx[0].start is None else int(idx[0].start)
            k1 = nk_pad if idx[0].stop is None else int(idx[0].stop)
            dev_ranges.append((dev, k0, k1))

        upd_fn = _k_band_update_mesh(mesh)
        b_step = max(1, min(nb, int(_HOST_STAGE_BYTES // max(1, self.n_s * self.n_g * 16))))

        # Strict lockstep loop over ALL k and ALL band chunks across every process (1x HBM, compile-agreed)!
        for pos in range(nk):
            sl = int(k_slots[pos])
            is_c = bool(k_is_conj[pos])
            k_src = int(k_src_full[pos])
            k_dst = int(k_dst_full[pos])
            for b0 in range(r0, r1, b_step):
                b1 = min(r1, b0 + b_step)
                m = b1 - b0
                chunk = self.gather_rows_lockstep(sl, b0, b1, force_collective=force_collective)
                has_local_owner = any(k0 <= pos < k1 for _, k0, k1 in dev_ranges)
                if has_local_owner and is_c and miller is not None and live is not None:
                    chunk = apply_trs_G(chunk, miller[k_src], live[k_src], kpts[k_src],
                                        miller[k_dst], live[k_dst], kpts[k_dst])
                chunk_c = np.ascontiguousarray(chunk, dtype=np.complex128)[None] if has_local_owner else None
                zeros_c = None
                ch_shards = []
                for dev, k0, k1 in dev_ranges:
                    sd = SingleDeviceSharding(dev)
                    if k0 <= pos < k1:
                        sh_d = device_put_process_local(chunk_c, sd)
                    else:
                        if zeros_c is None:
                            zeros_c = np.zeros((1, m, self.n_s, self.n_g), dtype=np.complex128)
                        sh_d = device_put_process_local(zeros_c, sd)
                    jax.block_until_ready(sh_d)
                    ch_shards.append(sh_d)
                del chunk, chunk_c, zeros_c
                ch_arr = jax.make_array_from_single_device_arrays(
                    (n_dev, m, self.n_s, self.n_g), by_k, ch_shards)
                del ch_shards
                pos_d = device_put_process_local(np.int32(pos), rep)
                b0_d = device_put_process_local(np.int32(b0 - r0), rep)
                psi_d = upd_fn(psi_d, ch_arr, pos_d, b0_d)
                jax.block_until_ready(psi_d)
                ch_arr.delete()
                pos_d.delete()
                b0_d.delete()

        return psi_d

    def to_replicated_device(self, k_slots, k_is_conj, k_src_full, k_dst_full, miller, live, kpts,
                             r0: int, r1: int, mesh, *, force_collective: bool = False):
        """Lockstep build of ``(nk, r1 - r0, n_s, n_g)`` replicated ``P()`` across ``mesh``."""
        import jax
        import jax.numpy as jnp
        from jax.sharding import NamedSharding, PartitionSpec as P
        from common.collectives import device_put_process_local

        r0, r1 = int(r0), int(r1)
        nb = r1 - r0
        nk = len(k_slots)
        rep = NamedSharding(mesh, P())
        b_step = max(1, min(nb, int(_HOST_STAGE_BYTES // max(1, self.n_s * self.n_g * 16))))
        k_devs = []
        for pos in range(nk):
            sl = int(k_slots[pos])
            is_c = bool(k_is_conj[pos])
            k_src = int(k_src_full[pos])
            k_dst = int(k_dst_full[pos])
            sub = []
            for b0 in range(r0, r1, b_step):
                b1 = min(r1, b0 + b_step)
                chunk = self.gather_rows_lockstep(sl, b0, b1, force_collective=force_collective)
                if is_c and miller is not None and live is not None:
                    chunk = apply_trs_G(chunk, miller[k_src], live[k_src], kpts[k_src],
                                        miller[k_dst], live[k_dst], kpts[k_dst])
                d_chunk = device_put_process_local(np.ascontiguousarray(chunk, dtype=np.complex128), rep)
                jax.block_until_ready(d_chunk)
                sub.append(d_chunk)
                del chunk
            if len(sub) == 1:
                k_devs.append(sub[0])
            else:
                k_devs.append(jnp.concatenate(sub, axis=0))
                for _s in sub:
                    _s.delete()
        out = jnp.stack(k_devs, axis=0)
        for _k in k_devs:
            _k.delete()
        return out

    def to_ng_sharded_device(self, k_slots, r0: int, r1: int, mesh, *, force_collective: bool = False):
        """Lockstep build of ``(nk_slots, r1 - r0, n_s, ng_pad)`` sharded ``P(None, None, None, axes)``."""
        import jax
        import jax.numpy as jnp
        from jax.sharding import NamedSharding, PartitionSpec as P, SingleDeviceSharding
        from common.collectives import device_put_process_local

        r0, r1 = int(r0), int(r1)
        nb = r1 - r0
        nk = len(k_slots)
        n_dev = int(mesh.devices.size)
        ng_pad = -(-self.n_g // n_dev) * n_dev
        by_g = NamedSharding(mesh, P(None, None, None, tuple(mesh.axis_names)))
        shape_g = (nk, nb, self.n_s, ng_pad)

        dev_g_ranges = []
        for dev, idx in by_g.addressable_devices_indices_map(shape_g).items():
            g0 = 0 if idx[3].start is None else int(idx[3].start)
            g1 = ng_pad if idx[3].stop is None else int(idx[3].stop)
            dev_g_ranges.append((dev, g0, g1))

        dev_k_parts: dict = {(dev, pos): [] for dev, _, _ in dev_g_ranges for pos in range(nk)}
        b_step = max(1, min(nb, int(_HOST_STAGE_BYTES // max(1, self.n_s * self.n_g * 16))))

        for pos in range(nk):
            sl = int(k_slots[pos])
            for b0 in range(r0, r1, b_step):
                b1 = min(r1, b0 + b_step)
                chunk = self.gather_rows_lockstep(sl, b0, b1, force_collective=force_collective)
                for dev, g0, g1 in dev_g_ranges:
                    g_hi = min(g1, self.n_g)
                    if g_hi <= g0:
                        loc = np.zeros((b1 - b0, self.n_s, g1 - g0), dtype=np.complex128)
                    elif g1 <= self.n_g:
                        loc = np.ascontiguousarray(chunk[:, :, g0:g1], dtype=np.complex128)
                    else:
                        loc = np.zeros((b1 - b0, self.n_s, g1 - g0), dtype=np.complex128)
                        loc[:, :, :g_hi - g0] = chunk[:, :, g0:g_hi]
                    loc_d = device_put_process_local(loc, SingleDeviceSharding(dev))
                    jax.block_until_ready(loc_d)
                    dev_k_parts[(dev, pos)].append(loc_d)
                del chunk

        shards = []
        for dev, _, _ in dev_g_ranges:
            sd = SingleDeviceSharding(dev)
            with jax.default_device(dev):
                k_arrs = []
                for pos in range(nk):
                    sub = dev_k_parts.pop((dev, pos))
                    if len(sub) == 1:
                        k_arrs.append(sub[0])
                    else:
                        k_arrs.append(jnp.concatenate(sub, axis=0))
                        for _s in sub:
                            _s.delete()
                piece = jnp.stack(k_arrs, axis=0)
                for _k in k_arrs:
                    _k.delete()
                shards.append(device_put_process_local(piece, sd))
                del piece
        out = jax.make_array_from_single_device_arrays(shape_g, by_g, shards)
        del shards
        return out

    def build_kb_grids(self, k_slots, k_is_conj, k_src_full, k_dst_full, miller, live, kpts,
                       r0: int, r1: int, g_bounds, mesh, w: int, sigma: float,
                       *, n_blk: int, ch_loc: int, n_slots: int, grid: tuple[int, int, int],
                       grid_build_bytes: int, chunk_bytes: int = 256 << 20, force_collective: bool = False):
        """Lockstep build of ``(n_slots, N1, N2, N3, ch_loc)`` sharded ``P(axes)`` with zero collective deadlock."""
        import jax
        import jax.numpy as jnp
        from jax.sharding import NamedSharding, PartitionSpec as P, SingleDeviceSharding
        from common.collectives import device_put_process_local
        from . import es_nufft as _en

        r0, r1 = int(r0), int(r1)
        nb = r1 - r0
        nk_stored = len(k_slots)
        n_ch = nb * self.n_s
        beta = _en.default_beta(int(w), float(sigma))
        by_slot = NamedSharding(mesh, P(tuple(mesh.axis_names)))
        grid_t = tuple(int(v) for v in grid)
        shape_u = (int(n_slots),) + grid_t + (int(ch_loc),)
        per_ch = int(np.prod(grid_t)) * 16
        raw_ch_step = int(ch_loc) if int(ch_loc) * per_ch <= grid_build_bytes else max(
            1, int(grid_build_bytes // max(1, per_ch)))
        # Align ch_step to a divisor of ch_loc so every rank executes ONE uniform prepare_sparse + upd shape!
        ch_step = raw_ch_step
        if ch_step < int(ch_loc):
            cdiv = max(d for d in range(1, ch_step + 1) if int(ch_loc) % d == 0)
            if cdiv > 1 and cdiv >= max(1, ch_step // 2):
                ch_step = cdiv

        # Phase A: lockstep host staging of each local device's own (slots_per_dev, ch_loc, n_g) coefficients.
        # ZERO device compiles inside Phase A -> zero cross-rank compile-agreement deadlocks!
        dev_slot_ranges = []
        local_raw: dict = {}
        local_gk: dict = {}
        slots_for_k: dict[int, list] = {}
        for dev, idx in by_slot.addressable_devices_indices_map(shape_u).items():
            s0 = 0 if idx[0].start is None else int(idx[0].start)
            s1 = int(n_slots) if idx[0].stop is None else int(idx[0].stop)
            dev_slot_ranges.append((dev, s0, s1))
            local_raw[dev] = np.zeros((s1 - s0, int(ch_loc), self.n_g), dtype=np.complex128)
            local_gk[dev] = [None] * (s1 - s0)
            for slot in range(s0, s1):
                k_pos, blk = divmod(slot, int(n_blk))
                k_dst = int(k_dst_full[k_pos])
                local_gk[dev][slot - s0] = np.where(live[k_dst][:, None], miller[k_dst], 0).astype(np.int32)
                slots_for_k.setdefault(k_pos, []).append((dev, slot, slot - s0, blk))

        b_step = max(1, min(nb, int(int(chunk_bytes) // max(1, self.n_s * self.n_g * 16))))
        for k_pos in range(nk_stored):
            sl = int(k_slots[k_pos])
            is_c = bool(k_is_conj[k_pos])
            k_src = int(k_src_full[k_pos])
            k_dst = int(k_dst_full[k_pos])
            local_slots = slots_for_k.get(k_pos, ())
            lv_k = live[k_dst] if local_slots else None
            for b0 in range(r0, r1, b_step):
                b1 = min(r1, b0 + b_step)
                chunk = self.gather_rows_lockstep(sl, b0, b1, force_collective=force_collective)
                if local_slots:
                    if is_c and miller is not None and live is not None:
                        chunk = apply_trs_G(chunk, miller[k_src], live[k_src], kpts[k_src],
                                            miller[k_dst], live[k_dst], kpts[k_dst])
                    ch_g0 = (b0 - r0) * self.n_s
                    ch_g1 = (b1 - r0) * self.n_s
                    flat_c = np.where(lv_k[None, :], chunk.reshape(ch_g1 - ch_g0, self.n_g), 0.0)
                    for dev, _, loc_s, blk in local_slots:
                        c0 = blk * int(ch_loc)
                        c1 = min(n_ch, c0 + int(ch_loc))
                        ov0, ov1 = max(c0, ch_g0), min(c1, ch_g1)
                        if ov0 < ov1:
                            local_raw[dev][loc_s, ov0 - c0:ov1 - c0] = flat_c[ov0 - ch_g0:ov1 - ch_g0]
                del chunk

        # Phase B: 100% uniform parallel lockstep across ALL P devices — every rank compiles identical shapes
        # in identical order and runs all P cuFFT grid builds simultaneously!
        shards = []
        for dev, s0, s1 in dev_slot_ranges:
            raw_d = local_raw.pop(dev)
            gks_d = local_gk.pop(dev)
            upd = _grid_slot_update_program(dev)
            with jax.default_device(dev):
                piece = jnp.zeros((s1 - s0,) + grid_t + (int(ch_loc),), dtype=jnp.complex128)
                for loc_s in range(s1 - s0):
                    g_k = gks_d[loc_s]
                    for cs0 in range(0, int(ch_loc), ch_step):
                        cs1 = min(int(ch_loc), cs0 + ch_step)
                        part = _en.prepare_sparse(
                            np.ascontiguousarray(raw_d[loc_s, cs0:cs1]),
                            g_k, g_bounds, w=int(w), sigma=float(sigma), beta=beta)
                        piece = upd(piece, part, loc_s, cs0)
                        jax.block_until_ready(piece)
                        part.delete()
                shards.append(piece)
            del raw_d, gks_d

        out = jax.make_array_from_single_device_arrays(shape_u, by_slot, shards)
        del shards
        return out

    def gather_k_ng_slice(self, k: int, r0: int, r1: int, g0: int, g1: int) -> np.ndarray:
        """Gather global rows ``[r0, r1)`` on G-slice ``[g0, g1)`` across all ranks (single-process/lockstep)."""
        full = self.gather_rows_lockstep(int(k), int(r0), int(r1))
        return np.ascontiguousarray(full[:, :, int(g0):int(g1)])

    def extract_rows_on_mesh(self, k: int, r0: int, r1: int):
        """Return a device array ``(r_pad, n_s, n_g)`` sharded over rows without ever replicating."""
        import jax
        from jax.sharding import NamedSharding, PartitionSpec

        r0, r1 = int(r0), int(r1)
        n_sel = r1 - r0
        by_row = NamedSharding(self.mesh, PartitionSpec(tuple(self.mesh.axis_names), None, None))
        k_data = self.local_data[int(k)]
        if self.row_map is None and r0 == 0 and r1 == self.n_rows:
            return jax.make_array_from_process_local_data(by_row, np.ascontiguousarray(k_data))
        if self.row_map is None and jax.process_count() == 1 and len(self.local_ords) == self.n_dev:
            sub = np.ascontiguousarray(k_data[r0:r1])
            pad = (-n_sel) % self.n_dev
            if pad:
                sub = np.pad(sub, ((0, pad), (0, 0), (0, 0)))
            return jax.make_array_from_process_local_data(by_row, sub)
        full = self.gather_rows_lockstep(k, r0, r1)
        pad = (-n_sel) % self.n_dev
        if pad:
            full = np.pad(full, ((0, pad), (0, 0), (0, 0)))
        r_loc = len(full) // self.n_dev
        loc = np.concatenate([full[oi * r_loc:(oi + 1) * r_loc] for oi in self.local_ords], axis=0)
        return jax.make_array_from_process_local_data(by_row, np.ascontiguousarray(loc))


class ChunkMixer:
    """``out[k] = m_rows @ psi[k, band0 : band0 + n_band]`` on the band axis, accumulated on the devices from
    band-sharded chunks as a loop reads them: per k chunk :meth:`begin`, one :meth:`add` per band chunk,
    :meth:`end`.

    When ``sharded=False`` (default for small/medium runs), returns a replicated host ``np.ndarray`` of shape
    ``(n_k, n_rows, n_s, n_g)``.  When ``sharded=True`` (activated when replicated host or device storage would
    exceed limits), accumulates ``acc`` G-sharded across all ``P`` devices via ONE ``lax.all_to_all`` per active
    band chunk (zero per-chunk ``psum_scatter``, zero GEMMs on zero-support tiles or 1-hot exact rows), then
    transposes ``G -> row`` once at :meth:`end` and returns a :class:`ShardedCarriedBands` holding
    ``O(n_rows / P)`` per rank.
    """

    def __init__(self, m_rows, band0: int, n_k: int, n_s: int, n_g: int, mesh, *, strict: bool = False,
                 device_bytes: float | None = None, row_slots=None, sharded: bool = False):
        self.row_slots = None if row_slots is None else np.asarray(row_slots, dtype=np.int64)
        self.m_rows = np.asarray(m_rows, dtype=np.complex128)
        self.n_rows, self.n_band = (int(v) for v in self.m_rows.shape)
        self.band0, self.n_k, self.n_s, self.n_g = int(band0), int(n_k), int(n_s), int(n_g)
        self.mesh, self.strict, self.device_bytes = mesh, bool(strict), device_bytes
        self.sharded = bool(sharded)
        self.n_dev = int(mesh.devices.size)
        self.n_rows_pad = -(-self.n_rows // self.n_dev) * self.n_dev if self.sharded else self.n_rows
        self.rows_per_dev = self.n_rows_pad // self.n_dev if self.sharded else self.n_rows
        self.declined: str | None = None
        self.out: np.ndarray | ShardedCarriedBands | None = None
        self.seconds = 0.0                      # wall time of begin / add / end, device work and host copy included
        self._done = np.zeros(self.n_k, dtype=bool)
        self._open: dict | None = None
        self._local_ords = process_local_device_ordinals(mesh) if self.sharded else []
        self._r_blk = 1
        self._exact_mask: np.ndarray | None = None
        self._exact_layers: list[dict[int, int]] = []
        self._exact_col_lo = 0
        self._exact_col_hi = 0
        self._dense_tiles: list[tuple[int, int, int, int, int]] = []
        if self.n_rows_pad > 0:
            self._prepare_sparsity_plan()

    def _prepare_sparsity_plan(self) -> None:
        """Partition ``m_rows`` into exact 1-hot rows (zero GEMM) and active-support dense row tiles (zero copy)."""
        self._r_blk = max(1, min(128, self.n_rows_pad))
        self._exact_mask = np.zeros(self.n_rows, dtype=bool)
        self._exact_layers = []
        self._dense_tiles = []
        ex_lo = self.n_band
        ex_hi = 0
        for r0 in range(0, self.n_rows, self._r_blk):
            r1 = min(self.n_rows, r0 + self._r_blk)
            win_start = min(r0, self.n_rows_pad - self._r_blk)
            b_lo = self.n_band
            b_hi = 0
            for r in range(r0, r1):
                row = self.m_rows[r]
                nz = np.flatnonzero(row != 0)
                if nz.size == 0:
                    self._exact_mask[r] = True
                elif nz.size == 1 and row[nz[0]] == 1.0:
                    col = int(nz[0])
                    self._exact_mask[r] = True
                    placed = False
                    for layer in self._exact_layers:
                        if col not in layer:
                            layer[col] = r
                            placed = True
                            break
                    if not placed:
                        self._exact_layers.append({col: r})
                    if col < ex_lo:
                        ex_lo = col
                    if col + 1 > ex_hi:
                        ex_hi = col + 1
                else:
                    if int(nz[0]) < b_lo:
                        b_lo = int(nz[0])
                    if int(nz[-1]) + 1 > b_hi:
                        b_hi = int(nz[-1]) + 1
            if b_lo < b_hi:
                self._dense_tiles.append((win_start, r0, r1, b_lo, b_hi))
        self._exact_col_lo = ex_lo if ex_lo < ex_hi else 0
        self._exact_col_hi = ex_hi if ex_lo < ex_hi else 0

    @property
    def host_bytes(self) -> int:
        """Bytes of the result on the host of one process."""
        if self.sharded:
            return self.n_k * len(self._local_ords) * self.rows_per_dev * self.n_s * self.n_g * 16
        return self.n_k * self.n_rows * self.n_s * self.n_g * 16

    def _decline(self, why: str) -> None:
        if self.strict:
            raise ValueError(why)
        if self._open is not None:
            self._open["acc"].delete()
        self._open, self.out, self.declined = None, None, str(why)

    def begin(self, slots) -> None:
        """Start a k chunk; ``slots``: the output k of each of its rows, in the order the chunks will hold them
        (with ``row_slots``: the file rows of the chunk, filed under the k each one holds)."""
        if self.declined is not None:
            return
        t0 = time.perf_counter()
        slots = [int(s) for s in slots]
        if self._open is not None:
            return self._decline("a k chunk was started before the last one ended")
        if self.row_slots is not None:
            if not slots or min(slots) < 0 or max(slots) >= len(self.row_slots):
                return self._decline(f"file rows {slots} are outside the {len(self.row_slots)} rows of the file")
            slots = [int(self.row_slots[s]) for s in slots]
        if not slots or len(set(slots)) != len(slots) or min(slots) < 0 or max(slots) >= self.n_k \
                or self._done[slots].any():
            return self._decline(f"k rows {slots} are outside the {self.n_k} k of the grid or were read twice")
        if self.sharded:
            ng_pad = -(-self.n_g // self.n_dev) * self.n_dev
            ng_loc = ng_pad // self.n_dev
            acc_bytes = len(slots) * self.n_rows_pad * self.n_s * ng_loc * 16
            tile_bytes = len(slots) * self._r_blk * self.n_s * ng_loc * 16
            r_slice = max(1, int(_HOST_STAGE_BYTES // max(1, len(slots) * self.n_s * self.n_g * 16)))
            r_step = min(self.rows_per_dev, r_slice)
            on_device = acc_bytes + max(tile_bytes, 2 * min(acc_bytes, _HOST_STAGE_BYTES))
            if self.device_bytes is not None and on_device > float(self.device_bytes):
                return self._decline(f"a k chunk of {len(slots)} k needs {on_device / 2.0 ** 30:.1f} GiB per device "
                                     f"for the kept bands, above the {float(self.device_bytes) / 2.0 ** 30:.1f} allowed")
            zeros, band_to_g, add_dense, add_exact, g_to_row_slab = _mix_sharded_g_programs(
                self.mesh, len(slots), self.n_rows_pad, self.n_s, self.n_g, self._r_blk, r_step)
            self._open = dict(slots=slots, acc=zeros(), band_to_g=band_to_g,
                              add_dense=add_dense, add_exact=add_exact, g_to_row_slab=g_to_row_slab,
                              r_step=r_step, total=None, seen=np.zeros(self.n_band, dtype=bool))
        else:
            on_device = 3 * len(slots) * self.n_rows * self.n_s * self.n_g * 16
            if self.device_bytes is not None and on_device > float(self.device_bytes):
                return self._decline(f"a k chunk of {len(slots)} k needs {on_device / 2.0 ** 30:.1f} GiB per device "
                                     f"for the kept bands, above the {float(self.device_bytes) / 2.0 ** 30:.1f} allowed")
            zeros, add_dense, add_exact, total = _mix_programs(
                self.mesh, len(slots), self.n_rows, self.n_s, self.n_g, self._r_blk)
            self._open = dict(slots=slots, acc=zeros(), add_dense=add_dense, add_exact=add_exact,
                              total=total, seen=np.zeros(self.n_band, dtype=bool))
        self.seconds += time.perf_counter() - t0

    def add(self, lo: int, hi: int, arr) -> None:
        """Bands ``[lo, hi)`` (file bands) of the open k chunk: ``arr (k_chunk, nb_padded, n_s, n_G)`` at
        ``P(None, mesh axes, None, None)``, its first ``hi - lo`` bands real and the rest zero.  ``arr`` is
        only read."""
        from jax.sharding import NamedSharding, PartitionSpec

        from common.collectives import device_put_process_local

        if self.declined is not None:
            return
        t0 = time.perf_counter()
        lo, hi = int(lo), int(hi)
        a, b = max(lo, self.band0), min(hi, self.band0 + self.n_band)
        if a >= b:
            return                                  # no band of the window in this chunk
        cur = self._open
        if cur is None:
            return self._decline("a band chunk was shown outside a k chunk")
        shape = tuple(int(v) for v in arr.shape)
        n_dev = int(self.mesh.devices.size)
        if (len(shape) != 4 or shape[0] != len(cur["slots"]) or shape[1] < hi - lo or shape[1] % n_dev
                or shape[2:] != (self.n_s, self.n_g)):
            return self._decline(f"band-sharded load of bands [{lo}, {hi}) returned {shape}: want "
                                 f"({len(cur['slots'])}, at least {hi - lo} bands in a multiple of the {n_dev} "
                                 f"devices, {self.n_s}, {self.n_g})")
        a_rel, b_rel = a - self.band0, b - self.band0
        if cur["seen"][a_rel:b_rel].any():
            return self._decline(f"bands [{a}, {b}) were shown twice for one k chunk")
        dense_work: list[tuple[int, np.ndarray]] = []
        for win_start, r0, r1, b_lo, b_hi in self._dense_tiles:
            if b_lo >= b_rel or b_hi <= a_rel:
                continue
            m_blk = np.zeros((self._r_blk, shape[1]), dtype=np.complex128)
            dst_off = r0 - win_start
            sub = m_blk[dst_off:dst_off + (r1 - r0)]
            sub[:, a - lo:b - lo] = self.m_rows[r0:r1, a_rel:b_rel]
            ex_sub = self._exact_mask[r0:r1]
            if ex_sub.any():
                sub[ex_sub] = 0.0
            if np.any(m_blk):
                dense_work.append((win_start, m_blk))
        active_exact: list[list[tuple[int, int]]] = []
        if self._exact_layers and self._exact_col_lo < b_rel and self._exact_col_hi > a_rel:
            for layer in self._exact_layers:
                pairs = [(col + self.band0 - lo, layer[col]) for col in range(a_rel, b_rel) if col in layer]
                if pairs:
                    active_exact.append(pairs)
        if dense_work or active_exact:
            rep = NamedSharding(self.mesh, PartitionSpec())
            if self.sharded:
                x_g = cur["band_to_g"](arr)
                for win_start, m_blk in dense_work:
                    m_d = device_put_process_local(m_blk, rep)
                    off_d = device_put_process_local(np.int32(win_start), rep)
                    cur["acc"] = cur["add_dense"](cur["acc"], m_d, x_g, off_d)
                    m_d.delete()
                    off_d.delete()
                for pairs in active_exact:
                    dst_idx = np.zeros(shape[1], dtype=np.int32)
                    dst_mask = np.zeros(shape[1], dtype=bool)
                    for j_col, r_dst in pairs:
                        dst_idx[j_col] = r_dst
                        dst_mask[j_col] = True
                    idx_d = device_put_process_local(dst_idx, rep)
                    msk_d = device_put_process_local(dst_mask, rep)
                    cur["acc"] = cur["add_exact"](cur["acc"], x_g, idx_d, msk_d)
                    idx_d.delete()
                    msk_d.delete()
                x_g.delete()
            else:
                axes = tuple(self.mesh.axis_names)
                mix_sh = NamedSharding(self.mesh, PartitionSpec(None, axes))
                band_1d_sh = NamedSharding(self.mesh, PartitionSpec(axes))
                for win_start, m_blk in dense_work:
                    m_d = device_put_process_local(m_blk, mix_sh)
                    off_d = device_put_process_local(np.int32(win_start), rep)
                    cur["acc"] = cur["add_dense"](cur["acc"], m_d, arr, off_d)
                    m_d.delete()
                    off_d.delete()
                for pairs in active_exact:
                    dst_idx = np.zeros(shape[1], dtype=np.int32)
                    dst_mask = np.zeros(shape[1], dtype=bool)
                    for j_col, r_dst in pairs:
                        dst_idx[j_col] = r_dst
                        dst_mask[j_col] = True
                    idx_d = device_put_process_local(dst_idx, band_1d_sh)
                    msk_d = device_put_process_local(dst_mask, band_1d_sh)
                    cur["acc"] = cur["add_exact"](cur["acc"], arr, idx_d, msk_d)
                    idx_d.delete()
                    msk_d.delete()
        cur["seen"][a_rel:b_rel] = True
        self.seconds += time.perf_counter() - t0

    def end(self) -> None:
        """Close the k chunk: transfer mixed bands to host (row-sharded or replicated) and release device buffer."""
        if self.declined is not None:
            return
        t0 = time.perf_counter()
        cur = self._open
        if cur is None:
            return self._decline("a k chunk was ended that was never started")
        if not cur["seen"].all():
            missing = np.flatnonzero(~cur["seen"]) + self.band0
            return self._decline(f"bands [{int(missing[0])}, {int(missing[-1]) + 1}) of the window were never "
                                 f"shown for k rows {cur['slots']}")
        self._open = None
        if self.sharded:
            if self.out is None:
                loc_arr = np.zeros((self.n_k, len(self._local_ords) * self.rows_per_dev, self.n_s, self.n_g),
                                   dtype=np.complex128)
                self.out = ShardedCarriedBands(
                    loc_arr, n_rows=self.n_rows, rows_per_dev=self.rows_per_dev,
                    mesh=self.mesh, local_ords=self._local_ords)
            import jax
            from jax.sharding import NamedSharding, PartitionSpec
            from common.collectives import device_put_process_local

            # Slabbed G->row all_to_all + D2H in <= 256 MiB/dev fixed-shape row slabs (1x acc + <= 512 MiB peak HBM!)
            ord_to_di = {oi: di for di, oi in enumerate(self._local_ords)}
            r_step = int(cur["r_step"])
            rep = NamedSharding(self.mesh, PartitionSpec())
            try:
                for r0 in range(0, self.rows_per_dev, r_step):
                    r1 = min(self.rows_per_dev, r0 + r_step)
                    start = min(r0, self.rows_per_dev - r_step)
                    off = r0 - start
                    start_d = device_put_process_local(np.int32(start), rep)
                    sl_arr = cur["g_to_row_slab"](cur["acc"], start_d)
                    start_d.delete()
                    try:
                        for sh in sl_arr.addressable_shards:
                            s_start = 0 if sh.index[1].start is None else int(sh.index[1].start)
                            oi = s_start // r_step
                            di = ord_to_di[oi]
                            dst_off = di * self.rows_per_dev
                            jax.block_until_ready(sh.data)
                            host_sl = np.asarray(sh.data)
                            self.out.local_data[
                                cur["slots"], dst_off + r0:dst_off + r1
                            ] = host_sl[:, off:off + (r1 - r0)]
                    finally:
                        sl_arr.delete()
            finally:
                cur["acc"].delete()
        else:
            res = cur["total"](cur["acc"])
            if self.out is None:
                self.out = np.zeros((self.n_k, self.n_rows, self.n_s, self.n_g), dtype=np.complex128)
            self.out[cur["slots"]] = np.asarray(res.addressable_data(0))
            res.delete()
            cur["acc"].delete()
        self._done[cur["slots"]] = True
        self.seconds += time.perf_counter() - t0

    def chunk_rows_band_sharded(
        self,
        slots,
        row_lo: int,
        row_hi: int,
        *,
        pad_to: int | None = None,
    ):
        """Return completed rows ``[row_lo, row_hi)`` for ``slots`` as ``(len(slots), nb_pad, n_s, n_G)``
        band-sharded on ``P(None, mesh axes, None, None)``, or ``None`` if unavailable/declined.

        Must be called right after :meth:`end` for ``slots`` so every process calls it lockstep.
        """
        if self.declined is not None or self.out is None:
            return None
        row_lo_i, row_hi_i = int(row_lo), int(row_hi)
        n_sel = row_hi_i - row_lo_i
        if n_sel <= 0 or row_lo_i < 0 or row_hi_i > self.n_rows:
            return None
        mapped = [int(s) for s in slots]
        if self.row_slots is not None:
            mapped = [int(self.row_slots[s]) for s in mapped]
        if not mapped or not self._done[mapped].all():
            return None

        import jax
        from jax.sharding import NamedSharding, PartitionSpec, SingleDeviceSharding
        from common.collectives import device_put_process_local
        from runtime.padding import padded_axis

        axes = tuple(self.mesh.axis_names)
        raw_target = max(n_sel, int(pad_to)) if pad_to is not None else n_sel
        nb_pad = padded_axis(raw_target, self.n_dev, name="ChunkMixer.band_slice").carrier
        global_shape = (len(mapped), nb_pad, self.n_s, self.n_g)
        band_sh = NamedSharding(self.mesh, PartitionSpec(None, axes, None, None))

        if isinstance(self.out, ShardedCarriedBands):
            src = np.stack(
                [self.out.gather_rows_lockstep(k_i, row_lo_i, row_hi_i) for k_i in mapped],
                axis=0,
            )
        else:
            src = np.asarray(self.out[mapped, row_lo_i:row_hi_i], dtype=np.complex128)

        idx_map = band_sh.addressable_devices_indices_map(global_shape)
        shards = []
        for dev in self.mesh.local_devices:
            bs = idx_map[dev][1]
            b0 = 0 if bs.start is None else int(bs.start)
            b1 = nb_pad if bs.stop is None else int(bs.stop)
            buf = np.zeros((len(mapped), b1 - b0, self.n_s, self.n_g), dtype=np.complex128)
            real_hi = min(b1, n_sel)
            if real_hi > b0:
                buf[:, :real_hi - b0] = src[:, b0:real_hi]
            shards.append(device_put_process_local(buf, SingleDeviceSharding(dev)))
        return jax.make_array_from_single_device_arrays(global_shape, band_sh, shards)

    def result(self) -> np.ndarray | None:
        """The mixed bands, or ``None`` (then :attr:`declined` says why)."""
        if self.declined is None and (self._open is not None or not self._done.all()):
            self._decline(f"{int((~self._done).sum())} of the {self.n_k} k were never read to the end")
        return None if self.declined is not None else self.out

    def drop(self) -> None:
        """Forget the result (its host memory) and anything still on the devices."""
        if self._open is not None:
            self._open["acc"].delete()
        self._open, self.out = None, None
        if self.declined is None:
            self.declined = "dropped"


def mix_band_chunks(load, m_rows, band0: int, k_rows, n_s: int, n_g: int, mesh, *,
                    chunk_bytes: int = MIX_CHUNK_BYTES, sharded: bool = False):
    """``out[k] = m_rows @ psi[k_rows[k], band0 : band0 + n_band]`` on the band axis, formed on the devices from
    band-sharded chunks (replicated ``np.ndarray`` when ``sharded=False``, :class:`ShardedCarriedBands` when
    ``sharded=True``).
    """
    m_rows = np.asarray(m_rows, dtype=np.complex128)
    n_rows, n_band = (int(v) for v in m_rows.shape)
    k_rows = [int(v) for v in k_rows]
    nk = len(k_rows)
    n_dev = int(mesh.devices.size)
    eff_rows = -(-n_rows // n_dev) if sharded else n_rows
    k_chunk, band_chunk = chunk_plan(nk, n_band, eff_rows, n_s, n_g, n_dev, chunk_bytes)
    band0 = int(band0)
    mixer = ChunkMixer(m_rows, band0, nk, n_s, n_g, mesh, strict=True, sharded=sharded)
    for c0 in range(0, nk, k_chunk):
        mixer.begin(range(c0, c0 + k_chunk))
        for lo in range(band0, band0 + n_band, band_chunk):
            hi = min(lo + band_chunk, band0 + n_band)
            arr = load(lo, hi, tuple(k_rows[c0:c0 + k_chunk]))
            mixer.add(lo, hi, arr)
            del arr
        mixer.end()
    return mixer.result()


def process_local_device_ordinals(mesh) -> list[int]:
    """Flat mesh ordinals of the devices this process owns."""
    import jax
    proc = jax.process_index()
    ords = [i for i, d in enumerate(mesh.devices.flat) if d.process_index == proc]
    return ords if ords else [0]


def _spread_mixed_row_step(
    n_k: int, ns: int, ng: int, nk_loc: int = 1, *, card_bytes: float | None = None,
) -> int:
    """Row batch size for :func:`spread_mixed` sized by real ``n_k`` (never ``nk_pad >= P``)."""
    from runtime.tiles import static_cap_bytes
    spread_budget = static_cap_bytes(
        0.05, floor=int(SPREAD_CHUNK_BYTES), ceil=2 << 30,
        budget_bytes=0 if card_bytes is None else card_bytes, snap=False,
    )
    per_row_all_k = max(1, int(n_k) * int(ns) * int(ng) * 16)
    by_out = max(1, int(spread_budget // per_row_all_k))
    by_h2d = max(1, int(_HOST_STAGE_BYTES // max(1, max(1, int(nk_loc)) * int(ns) * int(ng) * 16)))
    # Keep replicated gather buffer <= _HOST_STAGE_BYTES whenever one row across all k fits,
    # avoiding per-k device slicing inside spread_mixed.
    by_d2h = max(1, int(_HOST_STAGE_BYTES // per_row_all_k))
    return max(1, min(by_out, by_h2d, by_d2h))


def _spread_real_k_program(mesh, n_k: int, nk_loc: int, *, strided: bool = False):
    """Gather ONLY the ``n_k`` real k-points from ``P(axes)`` without materializing ``nk_pad >= P`` zeros."""
    key = ("spread_real_k", mesh, int(n_k), int(nk_loc), bool(strided))
    if key not in _PROGRAMS:
        import jax
        import jax.numpy as jnp
        from jax import lax, shard_map
        from jax.sharding import PartitionSpec

        axes = tuple(mesh.axis_names)
        nk_i, nkl_i = int(n_k), int(nk_loc)
        n_dev = int(mesh.devices.size)
        use_stride = bool(strided)

        def _local(x_loc):
            if n_dev <= 1:
                return x_loc[:nk_i]
            rank = jnp.int32(0)
            for ax in axes:
                rank = rank * jnp.int32(int(mesh.shape[ax])) + lax.axis_index(ax)
            zero = jnp.zeros_like(x_loc[0])

            def _one_k(_, ki):
                if use_stride:
                    owner = ki % n_dev
                    slot = ki // n_dev
                else:
                    owner = ki // nkl_i
                    slot = ki % nkl_i
                piece = jnp.where(rank == owner, x_loc[slot], zero)
                gathered = lax.psum(piece, axes)  # exact-reduce: single owning rank per k, zeros elsewhere
                return None, gathered

            _, out_k = lax.scan(_one_k, None, jnp.arange(nk_i, dtype=jnp.int32), unroll=1)
            return out_k

        _PROGRAMS[key] = jax.jit(shard_map(
            _local, mesh=mesh, in_specs=PartitionSpec(axes), out_specs=PartitionSpec(), check_vma=False))
    return _PROGRAMS[key]


def _mix_k_chunked_on_device(load_k_chunk, ki: int, blocks, bands: np.ndarray,
                             n_band: int, ns: int, ng: int, b_step: int,
                             dst: np.ndarray) -> None:
    """Mix one full-BZ k-point into ``dst (n_rows, ns, ng)`` in ``<= _APPLY_CHUNK_BYTES`` band chunks.

    Exact 1-hot rows (``bands`` and exact ``mix is None`` blocks) are copied directly with zero GEMMs;
    dense random sketch blocks run on this process's device via cuBLAS instead of single-threaded CPU BLAS.
    """
    import jax
    from jax.sharding import SingleDeviceSharding
    from common.collectives import device_put_process_local

    # Precompute block offsets on the sketched band axis and exact band positions.
    blk_meta: list[tuple[int, int, int, np.ndarray | None]] = []
    pos = 0
    for lo, hi, mix in blocks:
        if hi <= lo:
            continue
        k_out = (hi - lo) if mix is None else int(mix.shape[0])
        blk_meta.append((pos, int(lo), int(hi), mix))
        pos += k_out
    n_sk = pos
    exact_by_band: dict[int, list[int]] = {}
    for r_i, b_val in enumerate(bands):
        exact_by_band.setdefault(int(b_val), []).append(n_sk + r_i)

    dev = jax.local_devices()[0]
    sh = SingleDeviceSharding(dev)
    for b0 in range(0, n_band, b_step):
        b1 = min(n_band, b0 + b_step)
        chunk = np.asarray(load_k_chunk(ki, b0, b1), dtype=np.complex128)
        # Direct copy for exact carried bands inside [b0, b1) (zero GEMM).
        for b_idx in range(b0, b1):
            targets = exact_by_band.get(b_idx)
            if targets:
                sl = chunk[b_idx - b0]
                for r_dst in targets:
                    dst[r_dst] = sl
        # Exact sketch blocks copied directly; dense sketch blocks contracted on device.
        dense_blks = []
        for pos_sk, blo, bhi, mix in blk_meta:
            ov0, ov1 = max(b0, blo), min(b1, bhi)
            if ov0 >= ov1:
                continue
            if mix is None:
                dst[pos_sk + (ov0 - blo):pos_sk + (ov1 - blo)] = chunk[ov0 - b0:ov1 - b0]
            else:
                dense_blks.append((pos_sk, blo, ov0, ov1, mix))
        if dense_blks:
            x_d = device_put_process_local(
                np.ascontiguousarray(chunk.reshape(b1 - b0, ns * ng), dtype=np.complex128), sh)
            try:
                for pos_sk, blo, ov0, ov1, mix in dense_blks:
                    k_out = int(mix.shape[0])
                    m_sub = np.ascontiguousarray(mix[:, ov0 - blo:ov1 - blo], dtype=np.complex128)
                    m_d = device_put_process_local(m_sub, sh)
                    x_sub = x_d if (ov0 == b0 and ov1 == b1) else x_d[ov0 - b0:ov1 - b0]
                    part_d = m_d @ x_sub
                    jax.block_until_ready(part_d)
                    dst[pos_sk:pos_sk + k_out] += np.asarray(part_d).reshape(k_out, ns, ng)
                    part_d.delete()
                    m_d.delete()
                    if x_sub is not x_d and not x_sub.is_deleted():
                        x_sub.delete()
            finally:
                if not x_d.is_deleted():
                    x_d.delete()
        del chunk


def _warmup_sketch_on_device(blocks, ns: int, ng: int) -> None:
    """Compile the exact same chunked device sketch products on padding k using ``<= _APPLY_CHUNK_BYTES``."""
    import jax
    from jax.sharding import SingleDeviceSharding
    from common.collectives import device_put_process_local

    dev = jax.local_devices()[0]
    sh = SingleDeviceSharding(dev)
    for lo, hi, mix in blocks:
        if hi <= lo or mix is None:
            continue
        n = int(hi - lo)
        b_step = max(1, min(n, int(_APPLY_CHUNK_BYTES // max(1, int(ns) * int(ng) * 16))))
        for b0 in range(0, n, b_step):
            b1 = min(n, b0 + b_step)
            m_d = device_put_process_local(np.ascontiguousarray(mix[:, b0:b1], dtype=np.complex128), sh)
            x_d = device_put_process_local(np.zeros((b1 - b0, int(ns) * int(ng)), dtype=np.complex128), sh)
            part_d = m_d @ x_d
            jax.block_until_ready(part_d)
            m_d.delete()
            x_d.delete()
            part_d.delete()


def spread_mixed(load_k, blocks, bands, n_k: int, shape, mesh, *, spread: bool | None = None,
                 load_k_chunk=None, card_bytes: float | None = None,
                 sharded: bool = False):
    """The carried bands of every k: replicated ``(n_k, n_rows, n_s, n_G)`` when ``sharded=False``,
    or row-sharded :class:`ShardedCarriedBands` (``O(n_rows / P)`` host RAM) when ``sharded=True``.

    Each process reads and mixes its own k on device (band-chunked when ``load_k_chunk(k, lo, hi)`` is
    supplied to keep per-chunk H2D/host staging ``<= 256 MiB``).  Multi-process runs distribute k via
    balanced strided ownership across all ``P`` ranks so trailing ranks never sit idle.
    """
    import jax
    from jax.sharding import NamedSharding, PartitionSpec

    n_band, ns, ng = (int(v) for v in shape)
    bands = np.asarray(bands, dtype=np.int64).reshape(-1)
    n_sk = sum((hi - lo) if mix is None else int(mix.shape[0]) for lo, hi, mix in blocks if hi > lo)
    n_rows = n_sk + len(bands)
    n_dev = int(mesh.devices.size)
    nk_pad = -(-int(n_k) // n_dev) * n_dev
    nk_loc = nk_pad // n_dev
    local_ords = process_local_device_ordinals(mesh)
    # Multi-process runs use strided k ownership (ki = j * n_dev + oi) so every rank gets floor/ceil(n_k/P)
    # k-points instead of leaving trailing ranks idle when n_k % nk_loc != 0; single-process runs preserve
    # contiguous oi * nk_loc + j order.
    strided = len(local_ords) < n_dev
    local = np.zeros((len(local_ords) * nk_loc, n_rows, ns, ng), dtype=np.complex128)
    b_step = max(1, min(n_band, int(_APPLY_CHUNK_BYTES // max(1, ns * ng * 16)))) if load_k_chunk is not None else n_band
    for i, oi in enumerate(local_ords):
        for j in range(nk_loc):
            ki = (j * n_dev + oi) if strided else (oi * nk_loc + j)
            if load_k_chunk is not None:
                if ki < int(n_k):
                    _mix_k_chunked_on_device(
                        load_k_chunk, ki, blocks, bands, n_band, ns, ng, b_step,
                        local[i * nk_loc + j])
                elif not all(m is None for _, _, m in blocks):
                    _warmup_sketch_on_device(blocks, ns, ng)
            elif ki < int(n_k):
                psi_k = np.asarray(load_k(ki), dtype=np.complex128)
                local[i * nk_loc + j, :n_sk] = apply_sketch(psi_k, blocks, on_device=True)
                local[i * nk_loc + j, n_sk:] = psi_k[bands]
                del psi_k
            elif not all(m is None for _, _, m in blocks):
                # a padding k: same chunked device products on <= _APPLY_CHUNK_BYTES zeros (never full n_band)
                _warmup_sketch_on_device(blocks, ns, ng)
    if spread is None:
        spread = jax.process_count() > 1
    if not spread:
        if len(local_ords) != n_dev:
            raise ValueError("spread_mixed without the device spread needs every device on this process")
        if sharded:
            n_rows_pad = -(-n_rows // n_dev) * n_dev
            rows_per_dev = n_rows_pad // n_dev
            loc_out = np.zeros((int(n_k), len(local_ords) * rows_per_dev, ns, ng), dtype=np.complex128)
            for di, oi in enumerate(local_ords):
                g0 = oi * rows_per_dev
                g1 = min(n_rows, g0 + rows_per_dev)
                if g0 < g1:
                    loc_out[:, di * rows_per_dev:di * rows_per_dev + (g1 - g0)] = local[:int(n_k), g0:g1]
            del local
            return ShardedCarriedBands(
                loc_out, n_rows=n_rows, rows_per_dev=rows_per_dev,
                mesh=mesh, local_ords=local_ords)
        return np.ascontiguousarray(local[:int(n_k)])
    if card_bytes is None:
        from .refine_face import card_bytes as agreed_card_bytes
        card_bytes = float(agreed_card_bytes(mesh))
    by_k = NamedSharding(mesh, PartitionSpec(tuple(mesh.axis_names)))
    gather_k = _spread_real_k_program(mesh, int(n_k), nk_loc, strided=strided)
    step = _spread_mixed_row_step(int(n_k), ns, ng, nk_loc, card_bytes=card_bytes)
    if sharded:
        n_rows_pad = -(-n_rows // n_dev) * n_dev
        rows_per_dev = n_rows_pad // n_dev
        loc_out = np.zeros((int(n_k), len(local_ords) * rows_per_dev, ns, ng), dtype=np.complex128)
        owned_ranges = [
            (di, oi * rows_per_dev, min(n_rows, (oi + 1) * rows_per_dev))
            for di, oi in enumerate(local_ords)
            if oi * rows_per_dev < n_rows
        ]
        out = None
    else:
        rows_per_dev = 0
        loc_out = None
        owned_ranges = []
        out = np.empty((int(n_k), n_rows, ns, ng), dtype=np.complex128)
    for b0 in range(0, n_rows, step):
        b1 = min(n_rows, b0 + step)
        arr = jax.make_array_from_process_local_data(by_k, np.ascontiguousarray(local[:, b0:b1]))
        jax.block_until_ready(arr)
        rep = gather_k(arr)
        jax.block_until_ready(rep)
        if rep is not arr and not arr.is_deleted():
            arr.delete()
        try:
            if sharded:
                hits = [
                    (di, g0, max(b0, g0), min(b1, g1))
                    for di, g0, g1 in owned_ranges
                    if max(b0, g0) < min(b1, g1)
                ]
                rep_loc = rep.addressable_data(0)
                if int(rep.nbytes) <= _HOST_STAGE_BYTES:
                    if hits:
                        host_blk = np.asarray(rep_loc)
                        for di, g0, ov0, ov1 in hits:
                            dst_off = di * rows_per_dev + (ov0 - g0)
                            loc_out[:, dst_off:dst_off + (ov1 - ov0)] = host_blk[:, ov0 - b0:ov1 - b0]
                        del host_blk
                else:
                    # Execute identical device slice sequence on every rank (never gate device ops on local hits).
                    for ki in range(int(n_k)):
                        sl_k = rep_loc[ki]
                        jax.block_until_ready(sl_k)
                        if hits:
                            host_k = np.asarray(sl_k)
                            for di, g0, ov0, ov1 in hits:
                                dst_off = di * rows_per_dev + (ov0 - g0)
                                loc_out[ki, dst_off:dst_off + (ov1 - ov0)] = host_k[ov0 - b0:ov1 - b0]
                            del host_k
                        if sl_k is not rep_loc and not sl_k.is_deleted():
                            sl_k.delete()
            elif int(rep.nbytes) <= _HOST_STAGE_BYTES:
                out[:, b0:b1] = np.asarray(rep.addressable_data(0))
            else:
                rep_loc = rep.addressable_data(0)
                for ki in range(int(n_k)):
                    sl_k = rep_loc[ki]
                    jax.block_until_ready(sl_k)
                    out[ki, b0:b1] = np.asarray(sl_k)
                    if sl_k is not rep_loc and not sl_k.is_deleted():
                        sl_k.delete()
        finally:
            if not rep.is_deleted():
                rep.delete()
    if sharded:
        del local
        return ShardedCarriedBands(
            loc_out, n_rows=n_rows, rows_per_dev=rows_per_dev,
            mesh=mesh, local_ords=local_ords)
    return out


def release_sketch_caches() -> None:
    """Release compiled mixing programs."""
    _PROGRAMS.clear()
