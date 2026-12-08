"""EXPERIMENT: the band sketch of the Coulomb refinement and the device programs of its wavefunction intake.

The refinement's cost per evaluation grows with the band counts of its two windows.  The sketch replaces each of
three band blocks (the left window, the occupied right bands, the empty right bands) by a few random orthogonal
combinations, scaled so that the block's projector keeps its expectation (:func:`sketch_plan`); the pair Gram is
bilinear in the two projectors and the right-hand sides are linear in each, so with independent blocks both
keep their expectation and the descent sees the same objective up to sketch noise.  How many combinations:
:func:`default_sketch` (a rule in the point count), or the expert override of ``--refine-sketch``.

Host (numpy, the same on every rank): :func:`parse_sketch`, :func:`default_sketch`, :func:`fitted_sketch`,
:func:`sketch_plan`, :func:`apply_sketch`, :func:`mix_matrix`, :func:`exact_bands`, :func:`carried_rows`.

Mesh (the only places that touch devices; ``refine_stage`` stays host side and hands these the loader calls):

* :func:`mix_band_chunks`: the file holds the full k grid.  Band chunks arrive band-sharded on the devices as
  the loader reads them; every device multiplies its bands by its columns of the mixing matrix into its own
  partial sum, and one rank-ordered sum per k chunk gives every process the mixed bands.  No process ever holds
  a band window.
* :func:`spread_mixed`: the file needs unfolding.  Each process reads the window of its own k (one k at a time),
  forms the combinations on its device, and the mixed bands cross between processes on the devices.

Both return, on every process, the host array ``(n_k, n_rows, n_s, n_G)`` of the CARRIED bands: the sketched
band axis followed by the exact bands the exchange-error estimate needs (:func:`exact_bands`: the left bands
near the gap and the occupied right bands; :func:`carried_rows`).

Every process runs the same sequence of device programs with the same shapes (the runtime's cross-rank compile
agreement): chunk sizes depend on shapes alone, and a process that owns a padding k runs the same products on
zeros.
"""
from __future__ import annotations

import numpy as np

SKETCH_STREAM = 4242            # offset of the generator seed of the band sketch
SKETCH_MIN = 32                 # smallest K of the rule
SKETCH_STEP = 16                # K is a multiple of this
SKETCH_PAIRS_PER_POINT = 4      # the rule: K x 3 K x n_k sketched pairs >= this many per point
MIX_CHUNK_BYTES = 1 << 30       # mixed bands of one k chunk, and one device's share of one band chunk
SPREAD_CHUNK_BYTES = 4 << 30    # mixed bands crossing between processes at once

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


def fitted_sketch(n_points: int, n_k: int, fits) -> tuple[tuple[int, int, int], int | None]:
    """The rule's sizes, lowered for memory: ``(sizes, K of the rule when it was lowered else None)``.

    ``fits(sizes) -> bool``: whether the step fits a card with these sizes (the stage's memory estimate against
    its allowance).  From the K of :func:`default_sketch`, K goes down in steps of ``SKETCH_STEP`` while the
    sizes do not fit, never below ``SKETCH_MIN``: the pair values at the points, ``n_k K x 3 K x N`` numbers,
    are what a smaller K saves.  The sizes returned may still not fit (K = ``SKETCH_MIN``): the caller decides."""
    k_rule = default_sketch(n_points, n_k)[0]
    k = k_rule
    while k > SKETCH_MIN and not fits((k, k, 2 * k)):
        k -= SKETCH_STEP
    return (k, k, 2 * k), (k_rule if k < k_rule else None)


def sketch_plan(left, right, n_occ: int, sizes, *, seed: int):
    """Band blocks and mixing matrices of the stochastic-orbital sketch.

    ``left``, ``right``: half-open band windows on one band axis; ``n_occ``: right bands below it are occupied;
    ``sizes = (K_L, K_O, K_V)``.  The three blocks are the left window, the occupied right bands and the empty right
    bands.  A block of ``n`` bands with ``0 < K < n`` is replaced by ``K`` combinations
    ``phi_s = sqrt(n / K) sum_b conj(Q[b, s]) psi_b`` with ``Q (n, K)`` the orthonormal columns of a complex
    Gaussian matrix (:func:`block_mix`), the same at every k: ``E[Q Q^dag] = (K / n) 1``, so
    ``sum_s |phi_s><phi_s|`` is an unbiased estimate of the block's projector.  The pair Gram
    ``G_q = sum_k A^L_k o A^R_k+q`` is bilinear in the two projectors and the right-hand sides are linear in
    each, so with independent blocks both keep their expectation.  ``K = 0`` or ``K >= n`` keeps the block as
    it is.

    Returns ``(blocks, left', right', n_occ')``: ``blocks`` a list of ``(lo, hi, mix or None)`` in the order left,
    occupied, empty (``mix (K, n) complex128``), and the windows of the new band axis, on which the left block comes
    first, then the occupied block, then the empty one.  With ``K_L = K_O = 0`` and both windows starting at one
    band, the exact bands up to the top of the left window and of the occupied bands are held once, as on the
    unsketched axis, and only the bands above them are replaced (the first block then spans them and the second is
    empty).  Host numpy; one seed gives one sketch on every rank.
    """
    (l0, l1), (r0, r1) = (int(v) for v in left), (int(v) for v in right)
    o1 = min(max(int(n_occ), r0), r1)
    k_l, k_o, k_v = (int(k) for k in sizes)
    keep = max(l1, o1)
    if k_l == 0 and k_o == 0 and l0 == r0 and 0 < k_v < r1 - keep:
        # only the empty bands above the left window are sketched: the exact bands are held once and serve the
        # left window and the bottom of the right window, as on the unsketched band axis
        blocks = [(l0, keep, None), (keep, keep, None), (keep, r1, block_mix(seed, 2, r1 - keep, k_v))]
        return blocks, (0, l1 - l0), (0, keep - l0 + k_v), o1 - l0
    blocks, counts = [], []
    for i, ((lo, hi), k) in enumerate(zip(((l0, l1), (r0, o1), (o1, r1)), sizes)):
        n = hi - lo
        if 0 < int(k) < n:
            blocks.append((lo, hi, block_mix(seed, i, n, int(k))))
            counts.append(int(k))
        else:
            blocks.append((lo, hi, None))
            counts.append(max(n, 0))
    n_l, n_o, n_v = counts
    return blocks, (0, n_l), (n_l, n_l + n_o + n_v), n_l + n_o


def block_mix(seed: int, block: int, n: int, k: int) -> np.ndarray:
    """The mixing rows ``(k, n) complex128`` of block ``block`` (0 left, 1 occupied, 2 empty) of ``n`` bands:
    ``sqrt(n / k) Q^dag`` with ``Q (n, k)`` the orthonormal columns of a complex Gaussian matrix.

    Each block has its own generator (``[seed + SKETCH_STREAM, block]``) and the Gaussian matrix is drawn column
    by column, so the draw of one block does not depend on the sizes of the others, and the first ``k`` columns
    of a wider draw ARE the draw at ``k``.  Gram-Schmidt takes its columns in order, so ``Q`` at ``k`` is the
    first ``k`` columns of ``Q`` at any ``k' > k`` (to rounding: the two come from separate factorizations):
    ``block_mix(seed, b, n, k) = sqrt(k' / k) block_mix(seed, b, n, k')[:k]``.  That is what lets bands mixed
    once with ``k'`` combinations serve any smaller sketch (:func:`narrow_kept`); a subset of the columns of a
    random orthonormal basis is again one, so the smaller sketch is as unbiased as one drawn for itself.
    """
    rng = np.random.default_rng([int(seed) + SKETCH_STREAM, int(block)])
    g = rng.standard_normal((int(k), int(n), 2))
    q, _ = np.linalg.qr((g[..., 0] + 1j * g[..., 1]).T)
    return np.sqrt(int(n) / float(k)) * q.conj().T


def apply_sketch(psi_k, blocks, *, on_device: bool = False) -> np.ndarray:
    """``psi_k (n_band, n_s, n_G)`` of one k -> the sketched band axis ``(sum of block sizes, n_s, n_G)``.

    ``on_device``: form the combinations on this process's device (the product is ``K n n_s n_G`` operations per
    block; on the host it took seconds per k on CrI3)."""
    parts = []
    for lo, hi, mix in blocks:
        if hi <= lo:
            continue
        if mix is None:
            parts.append(psi_k[lo:hi])
        elif on_device:
            import jax.numpy as jnp
            n, ns, ng = psi_k[lo:hi].shape
            out = jnp.asarray(mix) @ jnp.asarray(np.ascontiguousarray(psi_k[lo:hi]).reshape(n, ns * ng))
            parts.append(np.asarray(out).reshape(mix.shape[0], ns, ng))
            del out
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


def carried_rows(blocks, n_band: int, bands) -> np.ndarray:
    """The bands the refinement carries, as one matrix ``(n_band' + len(bands), n_band)`` on the band axis: the
    sketch (:func:`mix_matrix`) followed by one identity row per exact band of ``bands`` (indices, in order;
    a band may appear twice: judged left bands, then occupied right bands)."""
    bands = np.asarray(bands, dtype=np.int64).reshape(-1)
    keep = np.zeros((len(bands), int(n_band)), dtype=np.complex128)
    keep[np.arange(len(bands)), bands] = 1.0
    return np.concatenate([mix_matrix(blocks, n_band), keep], axis=0)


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


def _mix_programs(mesh, k_chunk: int, n_rows: int, n_s: int, n_g: int):
    """``(zeros, add, total)`` for one k chunk: per-device partial sums ``(n_dev, k_chunk, n_rows, n_s, n_G)``
    sharded over the devices, a device's bands of one chunk added into its own partial sum, and one rank-ordered
    sum over the devices that leaves the same array on every device."""
    key = ("mix", mesh, int(k_chunk), int(n_rows), int(n_s), int(n_g))
    if key in _PROGRAMS:
        return _PROGRAMS[key]
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec

    from common.collectives import ordered_psum

    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    by_dev = PartitionSpec(axes)

    def local_add(acc_loc, mix_loc, x_loc):     # this device's bands of one chunk into its own partial sum
        kc, bl = x_loc.shape[0], x_loc.shape[1]
        part = jnp.einsum("sb,kbr->ksr", mix_loc, x_loc.reshape(kc, bl, n_s * n_g)).reshape(kc, n_rows, n_s, n_g)
        return acc_loc + part[None]

    def local_sum(acc_loc):                     # one ordered sum over the devices: the same array everywhere
        return ordered_psum(acc_loc[0], axes) if n_dev > 1 else acc_loc[0]

    zeros = jax.jit(lambda: jnp.zeros((n_dev, int(k_chunk), int(n_rows), int(n_s), int(n_g)), jnp.complex128),
                    out_shardings=NamedSharding(mesh, by_dev))
    add = jax.jit(shard_map(
        local_add, mesh=mesh,
        in_specs=(by_dev, PartitionSpec(None, axes), PartitionSpec(None, axes, None, None)),
        out_specs=by_dev, check_vma=False))
    total = jax.jit(shard_map(local_sum, mesh=mesh, in_specs=(by_dev,), out_specs=PartitionSpec(),
                              check_vma=False))
    _PROGRAMS[key] = (zeros, add, total)
    return _PROGRAMS[key]


def mix_band_chunks(load, m_rows, band0: int, k_rows, n_s: int, n_g: int, mesh, *,
                    chunk_bytes: int = MIX_CHUNK_BYTES) -> np.ndarray:
    """``out[k] = m_rows @ psi[k_rows[k], band0 : band0 + n_band]`` on the band axis, ``(n_k, n_rows, n_s, n_G)``
    complex128 on the host of every process, formed on the devices from band-sharded chunks.

    ``load(lo, hi, rows)``: the loader's band-sharded read, bands ``[lo, hi)`` (absolute) of the file rows
    ``rows`` -> a device array ``(len(rows), nb_padded, n_s, n_G)`` at ``P(None, mesh axes, None, None)`` whose
    first ``hi - lo`` bands are real and the rest zero (``WfnLoader.load(..., sharding=band_sphere_spec())``).
    ``m_rows (n_rows, n_band)`` complex128 (:func:`carried_rows`); ``k_rows (n_k,)`` the file row of every k.

    Each chunk stays band-sharded as it was read: every device multiplies its bands by its columns of
    ``m_rows`` into its own partial sum, and one rank-ordered sum per k chunk brings the mixed bands to every
    process.  Chunks follow :func:`chunk_plan`.
    """
    from jax.sharding import NamedSharding, PartitionSpec

    from common.collectives import device_put_process_local

    m_rows = np.asarray(m_rows, dtype=np.complex128)
    n_rows, n_band = (int(v) for v in m_rows.shape)
    k_rows = [int(v) for v in k_rows]
    nk = len(k_rows)
    n_dev = int(mesh.devices.size)
    k_chunk, band_chunk = chunk_plan(nk, n_band, n_rows, n_s, n_g, n_dev, chunk_bytes)
    zeros, add, total = _mix_programs(mesh, k_chunk, n_rows, n_s, n_g)
    mix_sh = NamedSharding(mesh, PartitionSpec(None, tuple(mesh.axis_names)))
    band0 = int(band0)
    out = np.zeros((nk, n_rows, int(n_s), int(n_g)), dtype=np.complex128)
    for c0 in range(0, nk, k_chunk):
        rows = tuple(k_rows[c0:c0 + k_chunk])
        acc = zeros()
        for lo in range(band0, band0 + n_band, band_chunk):
            hi = min(lo + band_chunk, band0 + n_band)
            arr = load(lo, hi, rows)
            if int(arr.shape[1]) < hi - lo or int(arr.shape[1]) % n_dev:
                raise ValueError(f"band-sharded load of bands [{lo}, {hi}) returned {tuple(arr.shape)}: want at "
                                 f"least {hi - lo} bands in a multiple of the {n_dev} devices")
            mix_chunk = np.zeros((n_rows, int(arr.shape[1])), dtype=np.complex128)
            mix_chunk[:, :hi - lo] = m_rows[:, lo - band0:hi - band0]
            new = add(acc, device_put_process_local(mix_chunk, mix_sh), arr)
            del arr
            acc.delete()
            acc = new
        res = total(acc)
        out[c0:c0 + k_chunk] = np.asarray(res.addressable_data(0))
        res.delete()
        acc.delete()
    return out


def process_local_device_ordinals(mesh) -> list[int]:
    """Flat mesh ordinals of the devices this process owns."""
    import jax
    proc = jax.process_index()
    ords = [i for i, d in enumerate(mesh.devices.flat) if d.process_index == proc]
    return ords if ords else [0]


def _everywhere(mesh):
    key = ("everywhere", mesh)
    if key not in _PROGRAMS:
        import jax
        from jax.sharding import NamedSharding, PartitionSpec
        _PROGRAMS[key] = jax.jit(lambda x: x, out_shardings=NamedSharding(mesh, PartitionSpec()))
    return _PROGRAMS[key]


def spread_mixed(load_k, blocks, bands, n_k: int, shape, mesh, *, spread: bool | None = None) -> np.ndarray:
    """The carried bands of every k ``(n_k, n_rows, n_s, n_G)`` on every process, each process reading and mixing
    its own k.

    ``load_k(k) -> (n_band, n_s, n_G)`` host complex128: the window of one k (called on the process that owns the
    k, one k at a time); ``blocks`` of :func:`sketch_plan`, ``bands`` the exact bands carried after the sketch
    (indices on the same band axis, as :func:`carried_rows`); ``shape =
    (n_band, n_s, n_G)``.  The k are dealt to the devices in the k-sharded layout (device ``i`` owns
    ``[i n_loc, (i + 1) n_loc)``, ``n_loc = ceil(n_k / n_dev)``).  The combinations are formed on the device
    (:func:`apply_sketch`); a padding k takes the same device products on zeros, so every process compiles the
    same programs.  The carried bands then cross between processes on the devices, ``SPREAD_CHUNK_BYTES`` at a
    time (``spread``: default only with more than one process), so no process reads another's k from the file.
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
    local = np.zeros((len(local_ords) * nk_loc, n_rows, ns, ng), dtype=np.complex128)
    for i, oi in enumerate(local_ords):
        for j in range(nk_loc):
            ki = oi * nk_loc + j
            if ki < int(n_k):
                psi_k = np.asarray(load_k(ki), dtype=np.complex128)
                local[i * nk_loc + j, :n_sk] = apply_sketch(psi_k, blocks, on_device=True)
                local[i * nk_loc + j, n_sk:] = psi_k[bands]
                del psi_k
            else:
                # a padding k: the same device products on zeros, so every process compiles the same programs
                apply_sketch(np.zeros((n_band, ns, ng), dtype=np.complex128), blocks, on_device=True)
    if spread is None:
        spread = jax.process_count() > 1
    if not spread:
        if len(local_ords) != n_dev:
            raise ValueError("spread_mixed without the device spread needs every device on this process")
        return np.ascontiguousarray(local[:int(n_k)])
    by_k = NamedSharding(mesh, PartitionSpec(tuple(mesh.axis_names)))
    everywhere = _everywhere(mesh)
    out = np.empty((int(n_k), n_rows, ns, ng), dtype=np.complex128)
    step = max(1, int(SPREAD_CHUNK_BYTES // max(1, nk_pad * ns * ng * 16)))
    for b0 in range(0, n_rows, step):
        b1 = min(n_rows, b0 + step)
        arr = jax.make_array_from_process_local_data(by_k, np.ascontiguousarray(local[:, b0:b1]))
        rep = everywhere(arr)
        arr.delete()
        out[:, b0:b1] = np.asarray(rep.addressable_data(0))[:int(n_k)]
        rep.delete()
    return out
