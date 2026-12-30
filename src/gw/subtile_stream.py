"""A node rule evaluated sub-tile by sub-tile: the one loop of the direct χ₀ stream.

The stream integrates ``A[o, q, μ, ν] += Σ_n Σ_s w[s, o, n] P_n^s(q)[μ, ν]``:
``P_n`` is one rule node's correlation (two parent operands met by a
kconv call, its q rows kept), ``s`` its forward and reverse
orientation, ``o`` the outputs (value and slope of every sample).  The
loop is inverted against the tile: for each row pass of the rank's
``(μ_X, ν_Y)`` tile, every node is evaluated on that pass only, and its
rows go straight into the carry.  So

- the operands are built from band-complete factor rows (the ``axis``
  carrier: ψ rows for this rank's μ block and ν block), with one local GEMM
  per node and no exchange inside the node loop;
- an operand and a correlation exist only as one pass's sub-tile;
- a pass is a union of whole centroid orbits on every X shard
  (:func:`orbit_cuts`), so the kconv call's typed unfold reads only the pass's
  own rows;
- the node-to-output weights act in chunks of nodes through the in-place
  block accumulator (``gw.contour_accumulator.contour_block_accumulate_local``): one
  read-modify-write per node (its sets together) of the live outputs only (the
  prefix before the last nonzero weight row) and of the chunk's live nodes only;
  its terms add in order, so a chunk gives the bytes of one accumulate per node;
- a node may return several planes, each landing in its own block of the
  carry (:class:`Block`): the four-current stream's channel planes of one
  family pair go to their blocks of the packed photon layout.

Sizes come from :data:`runtime.tiles.TILE_BYTES` and the shapes alone
(:func:`plan_windows`, :func:`plan_passes`); the budget never enters, so no
result depends on it.  The χ₀ operands and kconv calls are ``gw.w_isdf``'s (the
response owner), for the charge stream and for the four-current stream
(Dirac-half quadrant Greens and the mode-11 vertex kconv call per family pair):
nodes in chunks into a carry (:func:`stream_passes`).  The Σ G⋆W convolution
(``gw.ppm_tau_kernel``, the Σ owner) runs the same passes inside each τ
node: G(τ) on the pass's ψ rows, W(τ) on the pass's rows of its q parents
through the mode-9 load and mode 7, and the band projection, which is
linear in the rows, summed over the passes.  Those passes are equal
orbit-aligned windows (:func:`plan_windows`) run as one ``lax.scan``
(:func:`scan_passes`): each pass slices its window by a traced offset
(:func:`window_rows`), and its tables are cut from the placed ones on the
device (:func:`window_load`), so the program does not grow with the pass count.  The static Σ (exchange G(0⁻)⋆V, static SX and COH)
is the same node at τ = 0 with the static interaction in place of W(τ).
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P


# The bank's programs, layout metadata and compiled futures share the placed
# response tables' lifetime. The table owner in w_isdf retires their entries;
# this lightweight loop owner lets both callers share the dictionaries without
# making response_bank import the numerical kernels before its first factory.
_STREAM_KERNELS: dict = {}
_STREAM_PROGRAMS: dict = {}
_COMPILED: dict = {}


def orbit_cuts(lsrc, side, ns):
    """The local centroid rows a row pass may start at: no row on one side reads the other.

    ``lsrc`` ``(nk, side * rows * ns)`` are a plan's X-shard-local merged sources
    (``symmetry_maps.unfold_load_tables``).  A cut ``b`` is admissible when, on
    every k and every X shard, rows below ``b`` read only rows below ``b`` and
    rows at or above it only rows at or above it: a union of whole centroid
    orbits.  Returns the sorted admissible cuts in ``(0, rows)``.
    """
    src = np.asarray(lsrc).reshape(np.asarray(lsrc).shape[0], int(side), -1, int(ns))
    rows = src.shape[2]
    row = np.where(src >= 0, src // int(ns), -1)
    hi = row.max(axis=(0, 1, 3))                                  # per local row
    lo = np.where(row >= 0, row, rows).min(axis=(0, 1, 3))
    below = np.maximum.accumulate(hi)                             # max source of rows < b+1
    above = np.minimum.accumulate(lo[::-1])[::-1]                 # min source of rows >= b
    return tuple(int(b) for b in range(1, rows) if below[b - 1] < b and above[b] >= b)


@dataclass(frozen=True)
class Block:
    """Where one plane of a node's pass rows lands in each rank's carry tile.

    ``m0``/``n0`` are the plane's local row and column offsets (a pass adds
    its ``x0`` to ``m0``).  ``extents`` ``(la, wa, lb, wb)`` are the block's
    logical row/column extents and per-shard widths, so its pad rows and
    columns are not touched; ``None``: every row of the pass and every column
    of the carry tile is live.
    """
    m0: int = 0
    n0: int = 0
    extents: tuple | None = None


@dataclass(frozen=True)
class PassPlan:
    """Row passes ``((x0, xr), ...)`` of every X shard's local rows, nodes per accumulate,
    the window rows, the windows and the carry blocks of a node's planes.

    Every pass is one window of ``rows`` rows (:func:`plan_windows`):
    ``windows`` ``((s, lo, hi), ...)``, ``passes`` their live spans, so one
    program serves every pass (:func:`stream_passes`).
    """
    passes: tuple
    chunk: int
    rows: int
    windows: tuple
    blocks: tuple = (Block(),)


#: The tangential stream adds the rows of this many time nodes to the outputs in one product: one node at a time,
#: reading and writing every output for it took twice as long as the node's products (34 outputs, 3,600 bands).
NODES_PER_ACCUMULATE = 8
#: Rows its windows keep although they take more than one tile (four at most): the products of 320 rows ran at
#: 10.9 Tflop/s on an A100, those of 2,100 rows at 17.
ROWS_PER_WINDOW = 1024


def plan_passes(tables, mesh, *, ns, row_bytes, chunk_bytes, n_nodes, blocks=(Block(),), least_nodes=1, least_rows=1):
    """Row-pass windows and the node chunk from :data:`runtime.tiles.TILE_BYTES` and shapes.

    ``chunk_bytes`` are one node's kept rows on the whole local tile, so a
    chunk of nodes fits one tile; ``row_bytes(chunk)`` is one local row's
    live set at that chunk (the two operands, the kconv call's R-space output and
    its transform, the chunk's kept rows), so a window fits one tile.  The
    passes are equal orbit-aligned windows (:func:`plan_windows`); a rank
    whose rows are one orbit keeps one pass.  ``blocks`` (:class:`Block`)
    place a node's planes in the carry.  ``least_nodes`` and ``least_rows``: a chunk
    holds at least so many nodes, a window at least so many rows while four tiles hold them.
    """
    from runtime.tiles import TILE_BYTES, tile_units
    side = int(mesh.shape["x"])
    local_rows = int(np.asarray(tables.lsrc).shape[1]) // (side * int(ns))
    chunk = tile_units(chunk_bytes, n_nodes, floor=least_nodes)
    cuts = lambda: orbit_cuts(tables.lsrc, side, ns)
    row = row_bytes(chunk)
    R, win = plan_windows(local_rows, row, cuts, tile_bytes=min(4 * TILE_BYTES, max(TILE_BYTES, least_rows * row)))
    return PassPlan(passes=tuple((s + lo, hi - lo) for s, lo, hi in win), chunk=int(chunk),
                    rows=int(R), windows=win, blocks=tuple(blocks))


def plan_windows(local_rows, row_bytes, cuts, *, tile_bytes=None):
    """Equal orbit-aligned windows of a scanned pass loop: ``(R, windows)``.

    ``g`` is the orbit block, the most common spacing of the admissible cuts
    (``cuts()``, :func:`orbit_cuts`; called only when one tile does not hold
    every row), and ``g·max(1, tile_rows // g)`` the orbit-aligned size
    at most the tile (``tile_bytes`` or :data:`runtime.tiles.TILE_BYTES` over
    ``row_bytes``).
    Spans of at most that size ending on cuts (a longer one where no cut
    allows less) fix the pass count; the window ``R`` is then the shortest
    longest span that keeps it, so every window is as full as the cuts allow
    (a stored segment carries ``R`` rows, its dead rows ``passes·R − L``).
    Pass ``p`` reads the window ``[s, s + R)`` of every X
    shard's local rows, ``s = min(x0, local_rows - R)``, and its live rows are
    ``[lo, hi)`` of the window: ``windows`` is ``((s, lo, hi), ...)``.  One
    window holding every row: ``(local_rows, ((0, 0, local_rows),))``.
    """
    from runtime.tiles import tile_units
    L = int(local_rows)
    if tile_bytes is None:
        rows = tile_units(row_bytes, L)
    else:
        fit = int(float(tile_bytes) // max(float(row_bytes), 1.0))
        rows = max(min(1, L), min(L, fit))
    whole = (L, ((0, 0, L),))
    if rows >= L:
        return whole
    ends = sorted({int(c) for c in cuts() if 0 < int(c) <= L} | {L})
    if len(ends) == 1:
        return whole
    g = int(np.bincount(np.diff([0, *ends])).argmax())

    def spans_within(target):
        spans, start, idx = [], 0, 0
        while start < L:
            j = bisect_right(ends, start + target, lo=idx)
            if j > idx:
                end = ends[j - 1]
                idx = j
            else:
                end = ends[idx]
                idx += 1
            spans.append((start, end - start))
            start = end
        return spans
    spans = spans_within(g * max(1, int(rows // g)))
    if len(spans) == 1:
        return whole
    # The shortest span bound that keeps the pass count (bisection: the count
    # only falls as the bound grows).
    lo, hi = -(-L // len(spans)), max(xr for _, xr in spans)
    while lo < hi:
        mid = (lo + hi) // 2
        trial = spans_within(mid)
        if len(trial) <= len(spans) and max(xr for _, xr in trial) <= mid:
            hi = mid
        else:
            lo = mid + 1
    spans = spans_within(hi)
    R = max(xr for _, xr in spans)
    return R, tuple((min(x0, L - R), x0 - min(x0, L - R), x0 - min(x0, L - R) + xr)
                    for x0, xr in spans)


def window_tables(tables, R, side, ns):
    """Host load tables of an ``R``-row window: the shapes a kernel factory reads.

    Every left source is -1 and the left phases are the first window's; the
    content each pass reads comes from the placed tables cut by
    :func:`window_load`.
    """
    lsrc = np.asarray(tables.lsrc)
    width = lsrc.shape[1] // int(side)
    cols = np.concatenate([s * width + np.arange(int(R) * int(ns)) for s in range(int(side))])
    return tables._replace(lsrc=np.full((lsrc.shape[0], cols.size), -1, np.int32),
                           mph=np.asarray(tables.mph)[:, cols])


def window_tables_2d(tables, R, S_nu, px, py, ns, nr=None):
    """Host load tables of an ``(R, S_nu)`` 2D sub-tile window: the shapes a kernel factory reads.

    Cuts both left (``lsrc``/``mph`` to ``(nk, px*R*ns)``) and right
    (``rsrc``/``nph`` to ``(nk, py*S_nu*nr)``) so k-convolution factories
    validate rectangular sub-tile Green and interaction shapes cleanly.
    The content each pass reads comes from the placed tables cut by
    :func:`window_load_2d`.
    """
    ns_i = int(ns)
    nr_i = ns_i if nr is None else int(nr)
    lsrc = np.asarray(tables.lsrc)
    rsrc = np.asarray(tables.rsrc)
    lwidth = lsrc.shape[1] // int(px)
    rwidth = rsrc.shape[1] // int(py)
    lcols = np.concatenate([s * lwidth + np.arange(int(R) * ns_i) for s in range(int(px))])
    rcols = np.concatenate([s * rwidth + np.arange(int(S_nu) * nr_i) for s in range(int(py))])
    return tables._replace(
        lsrc=np.full((lsrc.shape[0], lcols.size), -1, np.int32),
        mph=np.asarray(tables.mph)[:, lcols],
        rsrc=np.full((rsrc.shape[0], rcols.size), -1, np.int32),
        nph=np.asarray(tables.nph)[:, rcols],
    )


def window_load(load, mesh, s, lo, hi, R, ns=1):
    """Placed load tables (``symmetry_maps.DeviceLoadTables``) cut to every X shard's window ``[s, s + R)``.

    ``s``, ``lo`` and ``hi`` are traced.  The left sources move to the window
    and are -1 outside its live rows ``[lo, hi)`` (read as exact zeros; the
    k-convolution also takes ``live = [lo, hi)`` and skips those rows); a pass
    is a union of whole orbits, so no live source leaves the window.
    """
    width = int(R) * int(ns)

    def cut(lsrc, mph, s, lo, hi):
        rows = jax.lax.dynamic_slice_in_dim(lsrc, s * ns, width, axis=1)
        live = (jnp.arange(width) // ns >= lo) & (jnp.arange(width) // ns < hi)
        rows = jnp.where((rows >= 0) & live[None, :], rows - s * ns, -1).astype(lsrc.dtype)
        return rows, jax.lax.dynamic_slice_in_dim(mph, s * ns, width, axis=1)
    spec = P(None, "x")
    lsrc, mph = jax.shard_map(cut, mesh=mesh, in_specs=(spec, spec, P(), P(), P()),
                              out_specs=(spec, spec), check_vma=False)(load.lsrc, load.mph, s, lo, hi)
    return load._replace(lsrc=lsrc, mph=mph)


def window_load_2d(load, mesh, rs, rlo, rhi, R, cs, clo, chi, S_nu, ns=1, nr=None):
    """Placed load tables cut to every X shard's row window ``[rs, rs + R)``
    and every Y shard's column window ``[cs, cs + S_nu)``.

    ``rs, rlo, rhi, cs, clo, chi`` are traced. Left sources outside ``[rlo, rhi)``
    and right sources outside ``[clo, chi)`` are masked to ``-1`` (read as exact
    zeros across CUDA MathDx, ROCm kdft, and XLA unfold kernels); both windows
    are unions of whole centroid orbits so no live source leaves its window.
    """
    ns_i = int(ns)
    nr_i = ns_i if nr is None else int(nr)
    lwidth = int(R) * ns_i
    rwidth = int(S_nu) * nr_i

    def cut(lsrc, mph, rsrc, nph, rs_, rlo_, rhi_, cs_, clo_, chi_):
        rows = jax.lax.dynamic_slice_in_dim(lsrc, rs_ * ns_i, lwidth, axis=1)
        rlive = (jnp.arange(lwidth) // ns_i >= rlo_) & (jnp.arange(lwidth) // ns_i < rhi_)
        rows = jnp.where((rows >= 0) & rlive[None, :], rows - rs_ * ns_i, -1).astype(lsrc.dtype)
        mph_out = jax.lax.dynamic_slice_in_dim(mph, rs_ * ns_i, lwidth, axis=1)

        cols = jax.lax.dynamic_slice_in_dim(rsrc, cs_ * nr_i, rwidth, axis=1)
        clive = (jnp.arange(rwidth) // nr_i >= clo_) & (jnp.arange(rwidth) // nr_i < chi_)
        cols = jnp.where((cols >= 0) & clive[None, :], cols - cs_ * nr_i, -1).astype(rsrc.dtype)
        nph_out = jax.lax.dynamic_slice_in_dim(nph, cs_ * nr_i, rwidth, axis=1)
        return rows, mph_out, cols, nph_out

    lspec = P(None, "x")
    rspec = P(None, "y")
    lsrc, mph, rsrc, nph = jax.shard_map(
        cut, mesh=mesh,
        in_specs=(lspec, lspec, rspec, rspec, P(), P(), P(), P(), P(), P()),
        out_specs=(lspec, lspec, rspec, rspec),
        check_vma=False,
    )(load.lsrc, load.mph, load.rsrc, load.nph, rs, rlo, rhi, cs, clo, chi)
    return load._replace(lsrc=lsrc, mph=mph, rsrc=rsrc, nph=nph)


def window_rows(a, mesh, s, R, axis, spec=None, live=None):
    """Every X shard's local rows ``[s, s + R)`` of ``a`` on ``axis`` (its X-sharded axis), ``s`` traced.

    ``spec`` is ``a``'s placement (default: ``axis`` on X, the rest whole).
    ``live`` ``(lo, hi)``: rows of the window outside it are zeroed.
    """
    if spec is None:
        spec = [None] * a.ndim
        spec[axis] = "x"
        spec = P(*spec)

    def cut(t, s, lo, hi):
        # Pin the rank-local shard row-major INSIDE shard_map (never outside, where
        # bare Layout constraints drop sharding on JAX 0.9.1) so XLA slices R rows
        # directly instead of hoisting a full-operand transpose out of scan_passes.
        from jax.experimental.layout import Layout, with_layout_constraint
        t = with_layout_constraint(t, Layout(major_to_minor=tuple(range(t.ndim))))
        t = jax.lax.dynamic_slice_in_dim(t, s, int(R), axis=axis)
        if live is None:
            return t
        keep = (jnp.arange(int(R)) >= lo) & (jnp.arange(int(R)) < hi)
        shape = [1] * t.ndim
        shape[axis] = int(R)
        return jnp.where(keep.reshape(shape), t, jnp.zeros((), t.dtype))
    lo, hi = (jnp.int32(0), jnp.int32(R)) if live is None else live
    return jax.shard_map(cut, mesh=mesh, in_specs=(spec, P(), P(), P()), out_specs=spec,
                         check_vma=False)(a, s, lo, hi)


#: The placement of :func:`green_rows`: μ on X, every spin and band local.
GREEN_ROWS_SPEC = P(None, "x", None, None)


def is_psi_nmu_sharding(arr) -> bool:
    """True when ``arr`` carries ``psi_nmu`` sharding (``P(None, 'x'|None, None, 'y')``).

    Disjoint from ``psi_mun`` (``P(None, None, 'x', 'y'|None)``), ``GREEN_ROWS_SPEC``
    (``P(None, 'x', None, None)``), and ``psi_proj_xr`` (``P(None, 'y'|None, None, 'x')``)
    for every mesh size ``P >= 1`` (including ``P = 1``).
    """
    if arr is None:
        return False
    sh = getattr(arr, "sharding", None)
    if sh is None:
        sh = getattr(getattr(arr, "aval", None), "sharding", None)
    spec = getattr(sh, "spec", None)
    if spec is None or len(spec) != 4:
        return False
    return spec[2] is None and spec[3] == "y"


def _transpose_partner_perm(p: int) -> tuple[tuple[int, int], ...]:
    """Square ``p × p`` mesh diagonal-transpose permutation ``(x, y) <-> (y, x)``."""
    return tuple((x * p + y, y * p + x) for x in range(p) for y in range(p))


def _require_square_mesh(mesh, where: str) -> int:
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if px != py:
        raise ValueError(
            f"{where}: 1x psi_nmu transpose-partner exchange requires a square mesh, "
            f"got {dict(mesh.shape)!r}"
        )
    return px


@lru_cache(maxsize=None)
def _nmu_to_mun_face_program(mesh, input_layout: str):
    p = _require_square_mesh(mesh, "nmu_to_mun_face")
    in_spec = P(None, "x", None, "y") if input_layout == "face" else P(None, None, None, "y")
    out_spec = P(None, None, "x", "y") if input_layout == "face" else P(None, None, "x", None)
    across = _transpose_partner_perm(p)

    def _local(x):
        xt = jnp.transpose(x, (0, 2, 3, 1))
        return xt if p == 1 else jax.lax.ppermute(xt, ("x", "y"), perm=across)

    return jax.jit(jax.shard_map(
        _local, mesh=mesh, in_specs=in_spec, out_specs=out_spec, check_vma=False,
    ))


def nmu_to_mun_face(psi_nmu, mesh, *, input_layout: str | None = None):
    """Derive ``psi_mun`` ``(nk, s, μ, n)`` from ``psi_nmu`` ``(nk, n, s, μ)`` via ``ppermute``."""
    _require_square_mesh(mesh, "nmu_to_mun_face")
    if input_layout is None:
        sh = getattr(psi_nmu, "sharding", None) or getattr(getattr(psi_nmu, "aval", None), "sharding", None)
        spec = getattr(sh, "spec", None)
        input_layout = "face" if (spec is not None and len(spec) == 4 and spec[1] == "x") else "axis"
    return _nmu_to_mun_face_program(mesh, str(input_layout))(psi_nmu)


@lru_cache(maxsize=None)
def _window_mun_rows_from_nmu_program(mesh, R_i: int, input_layout: str):
    p = _require_square_mesh(mesh, "window_mun_rows_from_nmu")
    in_spec = P(None, "x", None, "y") if input_layout == "face" else P(None, None, None, "y")
    out_spec = P(None, None, "x", "y") if input_layout == "face" else P(None, None, "x", None)
    across = _transpose_partner_perm(p)

    def _cut(t, s_in):
        from jax.experimental.layout import Layout, with_layout_constraint
        t = with_layout_constraint(t, Layout(major_to_minor=(0, 1, 2, 3)))
        sl = jax.lax.dynamic_slice_in_dim(t, s_in, R_i, axis=3)
        xt = jnp.transpose(sl, (0, 2, 3, 1))
        return xt if p == 1 else jax.lax.ppermute(xt, ("x", "y"), perm=across)

    return jax.jit(jax.shard_map(
        _cut, mesh=mesh, in_specs=(in_spec, P()), out_specs=out_spec, check_vma=False,
    ))


def window_mun_rows_from_nmu(psi_nmu, mesh, s, R, *, input_layout: str = "face"):
    """Slice ``[s, s + R)`` along ``μ`` from ``psi_nmu`` and swap to transpose partner ``psi_mun``.

    Returns ``(nk, s, px*R, nb)`` at ``P(None, None, 'x', 'y')`` (face) or
    ``P(None, None, 'x', None)`` (axis) — bit-identical to
    ``window_rows(psi_mun, mesh, s, R, axis=2)`` while moving only ``R / mu_loc`` of ``psi_nmu``.
    """
    return _window_mun_rows_from_nmu_program(mesh, int(R), str(input_layout))(psi_nmu, s)


def green_rows(psi_mun, mesh):
    """A row-pass Green's band-complete ψ rows, μ-major ``(nk, μ, s, n)`` (placed once per call).

    A window of μ rows is then one contiguous block, sliced in place by a
    scanned pass (:func:`window_green_rows`).  Spin-major rows ``(nk, s, μ, n)``
    make XLA lay the scan's loop state out μ-major, a transpose of the whole
    operand per call (1.38 GB per rank at the Fe/Ni 20³ P64-local Σ tile).
    """
    return jax.lax.with_sharding_constraint(jnp.transpose(psi_mun, (0, 2, 1, 3)),
                                            NamedSharding(mesh, GREEN_ROWS_SPEC))


def window_green_rows(rows, mesh, s=None, R=None):
    """:func:`green_rows`' window ``[s, s + R)`` (every row when ``s`` is None) in the Green
    build's order ``(nk, s, μ, n)``: the transpose cancels against the build's
    centroid-major merge (``common.contract_bands.merge_spin_centroid``)."""
    if s is not None:
        rows = window_rows(rows, mesh, s, R, axis=1, spec=GREEN_ROWS_SPEC)
    return jnp.transpose(rows, (0, 2, 1, 3))


def _window_table(windows):
    """Keep the tiny pass schedule opaque before any counter-indexed read.

    Accepts either a traced ``jax.Array`` operand of shape ``(W, 3)`` int32
    (keeping the schedule out of HLO constants for warm-cache invariance) or
    a host sequence of ``(s, lo, hi)`` triples.  The outer barrier keeps the
    table a runtime value; the inner read barrier still protects R82 read
    ordering.
    """
    if isinstance(windows, (jax.Array, jax.core.Tracer)):
        arr = jnp.asarray(windows, dtype=jnp.int32)
    else:
        arr = jnp.asarray(np.asarray(windows, np.int32))
    return jax.lax.optimization_barrier(arr)


def scan_passes(windows, step, carry):
    """``carry = step(s, lo, hi, carry)`` over every window (:func:`plan_windows`) in one ``lax.scan``.

    ``windows`` may be a traced ``(W, 3)`` int32 device operand (preferred:
    zero HLO constant so warm caches hit across tile/orbit shifts with equal
    pass count ``W``) or a host sequence of ``(s, lo, hi)`` triples.
    """
    table = _window_table(windows)

    def body(c, w):
        # Read behind a barrier: a counter-indexed slice must not be
        # rematerialized after the counter's in-place increment (R82).
        s, lo, hi = jax.lax.optimization_barrier((w[0], w[1], w[2]))
        return step(s, lo, hi, c), None
    carry, _ = jax.lax.scan(body, carry, table, unroll=1)
    return carry


_SLAB_GATHER_TEMP_CAP_BYTES = 512 << 20


def _slab_gather_temp_cap_bytes(room_bytes: float | None = None) -> int:
    """Compile-safe budget-aware band-gather strip cap in ``{512 MiB, 1 GiB, 2 GiB}``."""
    from runtime.tiles import static_cap_bytes
    return static_cap_bytes(0.03, floor=_SLAB_GATHER_TEMP_CAP_BYTES, ceil=2 << 30, budget_bytes=room_bytes)


def _chunked_band_gather_to_ns_mu_b(
    x, start_idx, *, S_i: int, spatial_axis: int, band_axis: int,
    gather_axis_name: str, p_gather: int, across: tuple = (),
    do_ppermute: bool = False, temp_cap_bytes: int = _SLAB_GATHER_TEMP_CAP_BYTES,
):
    """Gather band axis into ``(nk, ns, S_i, nb_full)`` using leading ``axis=0`` ``all_gather``.

    Supports inputs ``(nk, nb_loc, ns, mu)`` (``band_axis=1, spatial_axis=3``)
    and ``(nk, ns, mu, nb_loc)`` (``band_axis=3, spatial_axis=2``).  Chunks over
    ``(k_chunk, mu_chunk)`` inside ``lax.scan`` whenever ``out_bytes > temp_cap_bytes``,
    batching multiple ``k_parent`` slices per ``all_gather`` so high-nk runs
    never launch one collective per k-parent.
    """
    n_par = int(x.shape[0])
    nb_loc = int(x.shape[band_axis])
    ns_axis = 2 if band_axis == 1 else 1
    ns_i = int(x.shape[ns_axis])
    nb_full = nb_loc * int(p_gather)
    itemsize = int(jnp.dtype(x.dtype).itemsize)
    out_bytes = n_par * ns_i * S_i * nb_full * itemsize

    if p_gather > 1 and out_bytes > temp_cap_bytes:
        col_bytes = max(1, ns_i * nb_full * itemsize)
        chunk = max(1, min(S_i, int(temp_cap_bytes // col_bytes)))
        k_chunk = max(1, min(n_par, int(temp_cap_bytes // max(1, chunk * col_bytes))))
        n_k = -(-n_par // k_chunk)
        n_s = -(-S_i // chunk)
        s0_i32 = jnp.asarray(start_idx, dtype=jnp.int32)
        z = jnp.int32(0)
        out = jnp.empty((n_par, ns_i, S_i, nb_full), dtype=x.dtype)
        n_s_i32 = jnp.int32(n_s)
        chunk_i32 = jnp.int32(chunk)
        k_chunk_i32 = jnp.int32(k_chunk)
        max_k0 = jnp.int32(n_par - k_chunk)
        max_s0 = jnp.int32(S_i - chunk)

        def _gather_strip(k0, off_s):
            if band_axis == 1:
                xk = jax.lax.dynamic_slice(
                    x, (k0, z, z, s0_i32 + off_s), (k_chunk, nb_loc, ns_i, chunk),
                )
                xt = jnp.transpose(xk, (1, 0, 2, 3))
            else:
                xk = jax.lax.dynamic_slice(
                    x, (k0, z, s0_i32 + off_s, z), (k_chunk, ns_i, chunk, nb_loc),
                )
                xt = jnp.transpose(xk, (3, 0, 1, 2))
            if do_ppermute:
                xt = jax.lax.ppermute(xt, ("x", "y"), perm=across)
            g = jax.lax.all_gather(xt, gather_axis_name, axis=0, tiled=True)
            return jnp.transpose(g, (1, 2, 3, 0))

        def _step(acc, idx):
            kb = idx // n_s_i32
            ci = idx % n_s_i32
            k0 = jnp.minimum(kb * k_chunk_i32, max_k0)
            off_s = jnp.minimum(ci * chunk_i32, max_s0)
            g = _gather_strip(k0, off_s)
            return jax.lax.dynamic_update_slice(acc, g, (k0, z, off_s, z)), None

        out, _ = jax.lax.scan(
            _step, out, jnp.arange(n_k * n_s, dtype=jnp.int32), unroll=1,
        )
        return out

    sl = (
        x if (int(x.shape[spatial_axis]) == S_i and isinstance(start_idx, int) and start_idx == 0)
        else jax.lax.dynamic_slice_in_dim(x, start_idx, S_i, axis=spatial_axis)
    )
    xt = jnp.transpose(sl, (1, 0, 2, 3)) if band_axis == 1 else jnp.transpose(sl, (3, 0, 1, 2))
    if do_ppermute:
        xt = jax.lax.ppermute(xt, ("x", "y"), perm=across)
    if p_gather > 1:
        xt = jax.lax.all_gather(xt, gather_axis_name, axis=0, tiled=True)
    return jnp.transpose(xt, (1, 2, 3, 0))


def _chunked_band_gather_to_b_ns_mu(
    x, start_idx, *, S_i: int, gather_axis_name: str, p_gather: int,
    across: tuple = (), do_ppermute: bool = False,
    temp_cap_bytes: int = _SLAB_GATHER_TEMP_CAP_BYTES,
):
    """Gather band axis of ``(nk, nb_loc, ns, mu)`` into ``(nk, nb_full, ns, S_i)`` via ``axis=0`` ``all_gather``."""
    n_par, nb_loc, ns_i, mu_tot = (int(v) for v in x.shape)
    nb_full = nb_loc * int(p_gather)
    itemsize = int(jnp.dtype(x.dtype).itemsize)
    out_bytes = n_par * nb_full * ns_i * S_i * itemsize

    if p_gather > 1 and out_bytes > temp_cap_bytes:
        row_bytes = max(1, nb_full * ns_i * itemsize)
        chunk = max(1, min(S_i, int(temp_cap_bytes // row_bytes)))
        k_chunk = max(1, min(n_par, int(temp_cap_bytes // max(1, chunk * row_bytes))))
        n_k = -(-n_par // k_chunk)
        n_s = -(-S_i // chunk)
        r0_i32 = jnp.asarray(start_idx, dtype=jnp.int32)
        z = jnp.int32(0)
        out = jnp.empty((n_par, nb_full, ns_i, S_i), dtype=x.dtype)
        n_s_i32 = jnp.int32(n_s)
        chunk_i32 = jnp.int32(chunk)
        k_chunk_i32 = jnp.int32(k_chunk)
        max_k0 = jnp.int32(n_par - k_chunk)
        max_r0 = jnp.int32(S_i - chunk)

        def _gather_strip(k0, off_r):
            xk = jax.lax.dynamic_slice(
                x, (k0, z, z, r0_i32 + off_r), (k_chunk, nb_loc, ns_i, chunk),
            )
            xt = jnp.transpose(xk, (1, 0, 2, 3))
            if do_ppermute:
                xt = jax.lax.ppermute(xt, ("x", "y"), perm=across)
            g = jax.lax.all_gather(xt, gather_axis_name, axis=0, tiled=True)
            return jnp.transpose(g, (1, 0, 2, 3))

        def _step(acc, idx):
            kb = idx // n_s_i32
            ci = idx % n_s_i32
            k0 = jnp.minimum(kb * k_chunk_i32, max_k0)
            off_r = jnp.minimum(ci * chunk_i32, max_r0)
            g = _gather_strip(k0, off_r)
            return jax.lax.dynamic_update_slice(acc, g, (k0, z, z, off_r)), None

        out, _ = jax.lax.scan(
            _step, out, jnp.arange(n_k * n_s, dtype=jnp.int32), unroll=1,
        )
        return out

    sl = (
        x if (mu_tot == S_i and isinstance(start_idx, int) and start_idx == 0)
        else jax.lax.dynamic_slice_in_dim(x, start_idx, S_i, axis=3)
    )
    xt = jnp.transpose(sl, (1, 0, 2, 3))
    if do_ppermute:
        xt = jax.lax.ppermute(xt, ("x", "y"), perm=across)
    if p_gather > 1:
        xt = jax.lax.all_gather(xt, gather_axis_name, axis=0, tiled=True)
    return jnp.transpose(xt, (1, 0, 2, 3))


@lru_cache(maxsize=None)
def _band_complete_left_nmu_program(mesh, is_face: bool, temp_cap_bytes: int | None = None):
    p = _require_square_mesh(mesh, "band_complete")
    across = _transpose_partner_perm(p)
    in_spec = P(None, "x", None, "y") if is_face else P(None, None, None, "y")
    cap_b = int(_slab_gather_temp_cap_bytes() if temp_cap_bytes is None else temp_cap_bytes)

    def _left_from_nmu(x):
        if is_face:
            return _chunked_band_gather_to_ns_mu_b(
                x, 0, S_i=int(x.shape[3]), spatial_axis=3, band_axis=1,
                gather_axis_name="y", p_gather=p, across=across,
                do_ppermute=(p > 1), temp_cap_bytes=cap_b,
            )
        xt = jnp.transpose(x, (0, 2, 3, 1))
        return xt if p == 1 else jax.lax.ppermute(xt, ("x", "y"), perm=across)

    return jax.jit(jax.shard_map(
        _left_from_nmu, mesh=mesh, in_specs=in_spec,
        out_specs=P(None, None, "x", None), check_vma=False,
    ))


def band_complete(psi_mun, psi_nmu, mesh, *, input_layout: str | None = None,
                  left_is_nmu: bool | None = None):
    """The ``axis`` carrier: ψ rows with every band for this rank's μ block and ν block.

    Face operands are gathered over their band axis once per dispatch, outside
    any node loop; axis operands pass through.  When ``psi_mun`` is ``None``,
    aliases ``psi_nmu``, or carries ``psi_nmu`` sharding (1× parent storage on
    a square mesh), derives the left rows via transpose-partner ``ppermute`` +
    band ``all_gather``.
    """
    use_nmu = (
        bool(left_is_nmu) if left_is_nmu is not None
        else (psi_mun is None or psi_mun is psi_nmu or is_psi_nmu_sharding(psi_mun))
    )
    if use_nmu:
        src = psi_nmu if psi_mun is None else psi_mun
        if input_layout is not None:
            is_face = (input_layout == "face")
        else:
            sh = getattr(src, "sharding", None) or getattr(getattr(src, "aval", None), "sharding", None)
            spec = getattr(sh, "spec", None)
            is_face = (spec is not None and len(spec) == 4 and spec[1] == "x")
        rows = _band_complete_left_nmu_program(
            mesh, bool(is_face), _slab_gather_temp_cap_bytes(),
        )(src)
    else:
        rows = jax.lax.with_sharding_constraint(psi_mun, NamedSharding(mesh, P(None, None, "x", None)))
    cols = jax.lax.with_sharding_constraint(psi_nmu, NamedSharding(mesh, P(None, None, None, "y")))
    return rows, cols


@lru_cache(maxsize=None)
def _projection_complete_1x_program(mesh, is_face: bool, temp_cap_bytes: int | None = None):
    p = _require_square_mesh(mesh, "projection_complete")
    across = _transpose_partner_perm(p)
    in_spec = P(None, "x", None, "y") if is_face else P(None, None, None, "y")
    cap_b = int(_slab_gather_temp_cap_bytes() if temp_cap_bytes is None else temp_cap_bytes)

    def _proj_from_nmu(x):
        if is_face:
            left_ax = _chunked_band_gather_to_b_ns_mu(
                x, 0, S_i=int(x.shape[3]), gather_axis_name="y", p_gather=p,
                across=across, do_ppermute=(p > 1),
                temp_cap_bytes=cap_b,
            )
            right_ax = _chunked_band_gather_to_ns_mu_b(
                x, 0, S_i=int(x.shape[3]), spatial_axis=3, band_axis=1,
                gather_axis_name="x", p_gather=p, do_ppermute=False,
                temp_cap_bytes=cap_b,
            )
            return left_ax, right_ax
        left_ax = x if p == 1 else jax.lax.ppermute(x, ("x", "y"), perm=across)
        right_ax = jnp.transpose(x, (0, 2, 3, 1))
        return left_ax, right_ax

    return jax.jit(jax.shard_map(
        _proj_from_nmu, mesh=mesh, in_specs=in_spec,
        out_specs=(P(None, None, None, "x"), P(None, None, "y", None)),
        check_vma=False,
    ))


def projection_complete(psi_left, psi_right, mesh, *, input_layout: str | None = None,
                        temp_cap_bytes: int | None = None):
    """The band projection's ``axis`` operands (``common.contract_bands``'s axis projector).

    ``psi_left`` ``(nk, m, s, μ)`` with every band and μ on X, ``psi_right``
    ``(nk, s', ν, n)`` with every band and ν on Y: a pass projects its own μ
    rows with no exchange, and one band-block reduce-scatter ends the sum.
    When ``psi_right is None`` (1× parent storage), derives both axis operands
    from ``psi_left`` (``psi_proj_nmu`` at ``P(None, 'x'|None, None, 'y')``).
    """
    if psi_right is None:
        if input_layout is not None:
            is_face = (input_layout == "face")
        else:
            sh = getattr(psi_left, "sharding", None) or getattr(getattr(psi_left, "aval", None), "sharding", None)
            spec = getattr(sh, "spec", None)
            is_face = (spec is not None and len(spec) == 4 and spec[1] == "x")
        cap_b = int(_slab_gather_temp_cap_bytes() if temp_cap_bytes is None else temp_cap_bytes)
        return _projection_complete_1x_program(mesh, bool(is_face), cap_b)(psi_left)
    left = jax.lax.with_sharding_constraint(psi_left, NamedSharding(mesh, P(None, None, None, "x")))
    right = jax.lax.with_sharding_constraint(psi_right, NamedSharding(mesh, P(None, None, "y", None)))
    return left, right


def _arr_sharding_spec(arr):
    """Extract the 4D PartitionSpec from an array or JAX tracer ``aval``."""
    sh = getattr(arr, "sharding", None)
    if sh is None:
        sh = getattr(getattr(arr, "aval", None), "sharding", None)
    return getattr(sh, "spec", None)


def _nmu_input_layout(arr) -> str | None:
    """Return ``'face'``/``'axis'`` when ``arr`` has ``psi_nmu`` sharding, else ``None``."""
    if not is_psi_nmu_sharding(arr):
        return None
    spec = _arr_sharding_spec(arr)
    return "face" if (spec is not None and len(spec) == 4 and spec[1] == "x") else "axis"


@lru_cache(maxsize=None)
def _green_operand_program_impl(
    mesh, sum_layout: str, conj_flag: bool, left_nmu_layout: str | None,
    proj_1x_layout: str | None, materialize_left_face: bool,
    left_face_sharded: bool = True, right_face_sharded: bool = True,
    temp_cap_bytes: int | None = None,
):
    from common.contract_bands import merge_spin_centroid
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    across = _transpose_partner_perm(px) if (px == py) else ()
    cap_b = int(_slab_gather_temp_cap_bytes() if temp_cap_bytes is None else temp_cap_bytes)

    @jax.jit
    def place(left, right, *projection):
        if len(projection) not in (0, 2):
            raise ValueError("Green placement needs zero or two projection faces")
        if projection:
            tail = (
                projection_complete(
                    projection[0], None, mesh,
                    input_layout=proj_1x_layout, temp_cap_bytes=cap_b,
                )
                if proj_1x_layout is not None else projection_complete(*projection, mesh)
            )
        else:
            tail = ()
        if sum_layout == "face":
            if materialize_left_face and left_nmu_layout is not None:
                left_mat = nmu_to_mun_face(left, mesh, input_layout=left_nmu_layout)
                return (left_mat, *tail)
            return tail
        # Transpose left (ns, mu) -> (mu, ns) and merge/(optional conj) right
        # (ns, nu) -> (nu*ns) on the 1/p local face slice BEFORE chunked
        # leading-axis all-gathering of bands over 'y' / 'x'.
        if left_nmu_layout is not None:
            p = _require_square_mesh(mesh, "green_operand_program")
            if left_nmu_layout == "face":
                def _gather_left_nmu(x):
                    return _row_slab_local(
                        x, jnp.int32(0), S_mu_i=int(x.shape[3]), px=px, py=py,
                        across=across, left_is_nmu=True, input_layout="face",
                        temp_cap_bytes=cap_b,
                    )
                left_out = jax.shard_map(
                    _gather_left_nmu, mesh=mesh,
                    in_specs=P(None, "x", None, "y"), out_specs=GREEN_ROWS_SPEC,
                    check_vma=False,
                )(left)
            else:
                def _gather_left_nmu_ax(x):
                    xt = jnp.transpose(x, (0, 3, 2, 1))
                    return xt if p == 1 else jax.lax.ppermute(xt, ("x", "y"), perm=across)
                left_out = jax.shard_map(
                    _gather_left_nmu_ax, mesh=mesh,
                    in_specs=P(None, None, None, "y"), out_specs=GREEN_ROWS_SPEC,
                    check_vma=False,
                )(left)
        elif left_face_sharded and int(left.shape[3]) % py == 0:
            def _gather_left(x):
                return _row_slab_local(
                    x, jnp.int32(0), S_mu_i=int(x.shape[2]), px=px, py=py,
                    across=across, left_is_nmu=False, input_layout="face",
                    temp_cap_bytes=cap_b,
                )
            left_out = jax.shard_map(
                _gather_left, mesh=mesh,
                in_specs=P(None, None, "x", "y"), out_specs=GREEN_ROWS_SPEC,
                check_vma=False,
            )(left)
        else:
            left_out = green_rows(
                jax.lax.with_sharding_constraint(left, NamedSharding(mesh, P(None, None, "x", None))),
                mesh,
            )

        if right_face_sharded and int(right.shape[1]) % px == 0:
            def _gather_right(x):
                return _col_slab_local(
                    x, jnp.int32(0), S_nu_i=int(x.shape[3]), ns_i=int(x.shape[2]),
                    px=px, conj_flag=conj_flag, input_layout="face",
                    temp_cap_bytes=cap_b,
                )
            right_out = jax.shard_map(
                _gather_right, mesh=mesh,
                in_specs=P(None, "x", None, "y"), out_specs=P(None, None, "y"),
                check_vma=False,
            )(right)
        else:
            xr = right if (conj_flag or not jnp.issubdtype(right.dtype, jnp.complexfloating)) else jnp.conj(right)
            right_out = jax.lax.with_sharding_constraint(
                merge_spin_centroid(xr, 2, 3), NamedSharding(mesh, P(None, None, "y")),
            )
        return left_out, right_out, *tail
    return place


class _GreenOperandProgram:
    """Hashable dispatch wrapper selecting 1× ``psi_nmu`` vs 2× ``psi_mun`` placement."""

    def __init__(self, mesh, sum_layout: str, conj_flag: bool, materialize_left_face: bool = False):
        self._mesh = mesh
        self._sum_layout = str(sum_layout)
        self._conj_flag = bool(conj_flag)
        self._materialize_left_face = bool(materialize_left_face)
        self._key = (id(mesh), self._sum_layout, self._conj_flag, self._materialize_left_face)
        self._impls: dict[tuple[str | None, str | None, bool, bool, int], Any] = {}

    def _select(self, left, right, *projection):
        left_nmu_layout = _nmu_input_layout(left)
        proj_1x_layout = (
            (_nmu_input_layout(projection[0]) or "face")
            if (len(projection) == 2 and projection[1] is None)
            else None
        )
        lspec = _arr_sharding_spec(left)
        rspec = _arr_sharding_spec(right)
        left_face_sharded = (
            False if left_nmu_layout is not None
            else (
                bool(len(lspec) == 4 and lspec[2] == "x" and lspec[3] == "y")
                if lspec is not None else False
            )
        )
        right_face_sharded = (
            bool(len(rspec) == 4 and rspec[1] == "x" and rspec[3] == "y")
            if rspec is not None else False
        )
        cap_b = _slab_gather_temp_cap_bytes()
        k = (left_nmu_layout, proj_1x_layout, left_face_sharded, right_face_sharded, cap_b)
        impl = self._impls.get(k)
        if impl is None:
            impl = _green_operand_program_impl(
                self._mesh, self._sum_layout, self._conj_flag,
                left_nmu_layout, proj_1x_layout, self._materialize_left_face,
                left_face_sharded=left_face_sharded,
                right_face_sharded=right_face_sharded,
                temp_cap_bytes=cap_b,
            )
            self._impls[k] = impl
        return impl

    def _cache_size(self) -> int:
        return sum(int(impl._cache_size()) for impl in self._impls.values())

    def __call__(self, left, right, *projection):
        return self._select(left, right, *projection)(left, right, *projection)

    def lower(self, left, right, *projection):
        return self._select(left, right, *projection).lower(left, right, *projection)

    def trace(self, left, right, *projection):
        return self._select(left, right, *projection).trace(left, right, *projection)

    def __hash__(self):
        return hash(self._key)

    def __eq__(self, other):
        return isinstance(other, _GreenOperandProgram) and self._key == other._key


@lru_cache(maxsize=None)
def green_operand_program(mesh, sum_layout, *, conj_on_load: bool | None = None,
                          materialize_left_face: bool = False):
    """Place the newly owned Green/projection operands once per dispatch.

    Input Green faces are ``(parent, spin, μ, band)`` (or 1× ``psi_nmu``
    ``(parent, band, spin, μ)`` on square meshes) and ``(parent, band, spin, ν)``.
    Axis outputs have every band local: left μ-major (:func:`green_rows`), right
    centroid-merged ``(parent, band, ν·s)`` (unconjugated on CUDA/ROCm where
    ``lorrax_active_gemm_device(..., conj_b=True)`` conjugates on load in registers;
    pre-conjugated on CPU). Local transpose and spin-centroid merge run on the ``1/p``
    face shard BEFORE the band all-gather so GPU placement peak == retained size
    (1.00x, zero ``+psi_1`` copy spike for all ``ns in {1, 2, 4}``). Face consumers
    borrow canonical Green faces directly; optional projection faces use
    :func:`projection_complete` in either layout (and support ``proj_right=None`` for
    1× parent bundles). The cache holds programs and geometry, never ψ values.
    """
    from .greens_function_kernel import uses_device_conj_b
    if sum_layout not in ("axis", "face"):
        raise ValueError(f"Green sum-band layout must be face or axis, got {sum_layout!r}")
    conj_flag = uses_device_conj_b(mesh) if conj_on_load is None else bool(conj_on_load)
    return _GreenOperandProgram(
        mesh, sum_layout, conj_flag, materialize_left_face=bool(materialize_left_face),
    )


# Cap per-chunk XLA all-gather layout-conversion temp inside 2D sub-tile slab
# gathers (eliminates the +1.0x..+1.25x full-slab HBM spike when gathering along
# non-major axes such as axis=1 / axis=3).
def _col_slab_local(
    x, c0, *, S_nu_i: int, ns_i: int, px: int, conj_flag: bool,
    input_layout: str, temp_cap_bytes: int,
):
    """Local shard_map body for column-slab gather with bounded XLA temp bytes."""
    is_cplx = jnp.issubdtype(x.dtype, jnp.complexfloating)
    if input_layout == "face" and px > 1:
        n_par = int(x.shape[0])
        nb_loc = int(x.shape[1])
        nb_full = nb_loc * px
        itemsize = int(jnp.dtype(x.dtype).itemsize)
        out_bytes = n_par * nb_full * ns_i * S_nu_i * itemsize
        if out_bytes > temp_cap_bytes:
            col_bytes = max(1, nb_full * ns_i * itemsize)
            chunk = max(1, min(S_nu_i, int(temp_cap_bytes // col_bytes)))
            k_chunk = max(1, min(n_par, int(temp_cap_bytes // max(1, chunk * col_bytes))))
            n_k = -(-n_par // k_chunk)
            n_s = -(-S_nu_i // chunk)
            c0_i32 = jnp.asarray(c0, dtype=jnp.int32)
            z = jnp.int32(0)
            out = jnp.empty((n_par, nb_full, S_nu_i * ns_i), dtype=x.dtype)
            n_s_i32 = jnp.int32(n_s)
            chunk_i32 = jnp.int32(chunk)
            k_chunk_i32 = jnp.int32(k_chunk)
            ns_i32 = jnp.int32(ns_i)
            max_k0 = jnp.int32(n_par - k_chunk)
            max_c0 = jnp.int32(S_nu_i - chunk)

            def _step(acc, idx):
                kb = idx // n_s_i32
                ci = idx % n_s_i32
                k0 = jnp.minimum(kb * k_chunk_i32, max_k0)
                off_c = jnp.minimum(ci * chunk_i32, max_c0)
                xk = jax.lax.dynamic_slice(
                    x, (k0, z, z, c0_i32 + off_c),
                    (k_chunk, nb_loc, ns_i, chunk),
                )
                if (not conj_flag) and is_cplx:
                    xk = jnp.conj(xk)
                xm = jnp.transpose(xk, (1, 0, 3, 2)).reshape(nb_loc, k_chunk, chunk * ns_i)
                g = jax.lax.all_gather(xm, "x", axis=0, tiled=True)
                g = jnp.swapaxes(g, 0, 1)
                acc = jax.lax.dynamic_update_slice(
                    acc, g, (k0, z, off_c * ns_i32),
                )
                return acc, None

            out, _ = jax.lax.scan(
                _step, out, jnp.arange(n_k * n_s, dtype=jnp.int32), unroll=1,
            )
            return out

    sl = jax.lax.dynamic_slice_in_dim(x, c0, S_nu_i, axis=3)
    if (not conj_flag) and is_cplx:
        sl = jnp.conj(sl)
    xm = jnp.swapaxes(sl, 2, 3).reshape(sl.shape[0], sl.shape[1], S_nu_i * ns_i)
    if input_layout == "face" and px > 1:
        gt = jax.lax.all_gather(jnp.swapaxes(xm, 0, 1), "x", axis=0, tiled=True)
        return jnp.swapaxes(gt, 0, 1)
    return xm


def _row_slab_local(
    x, r0, *, S_mu_i: int, px: int, py: int, across: tuple,
    left_is_nmu: bool, input_layout: str, temp_cap_bytes: int,
):
    """Local shard_map body for row-slab gather with bounded XLA temp bytes."""
    if input_layout == "face" and py > 1:
        n_par = int(x.shape[0])
        if left_is_nmu:
            nb_loc = int(x.shape[1])
            ns_i = int(x.shape[2])
        else:
            ns_i = int(x.shape[1])
            nb_loc = int(x.shape[3])
        nb_full = nb_loc * py
        itemsize = int(jnp.dtype(x.dtype).itemsize)
        out_bytes = n_par * S_mu_i * ns_i * nb_full * itemsize
        if out_bytes > temp_cap_bytes:
            row_bytes = max(1, ns_i * nb_full * itemsize)
            chunk = max(1, min(S_mu_i, int(temp_cap_bytes // row_bytes)))
            k_chunk = max(1, min(n_par, int(temp_cap_bytes // max(1, chunk * row_bytes))))
            n_k = -(-n_par // k_chunk)
            n_s = -(-S_mu_i // chunk)
            r0_i32 = jnp.asarray(r0, dtype=jnp.int32)
            z = jnp.int32(0)
            out = jnp.empty((n_par, S_mu_i, ns_i, nb_full), dtype=x.dtype)
            n_s_i32 = jnp.int32(n_s)
            chunk_i32 = jnp.int32(chunk)
            k_chunk_i32 = jnp.int32(k_chunk)
            max_k0 = jnp.int32(n_par - k_chunk)
            max_r0 = jnp.int32(S_mu_i - chunk)

            def _step(acc, idx):
                kb = idx // n_s_i32
                ci = idx % n_s_i32
                k0 = jnp.minimum(kb * k_chunk_i32, max_k0)
                off_r = jnp.minimum(ci * chunk_i32, max_r0)
                if left_is_nmu:
                    xk = jax.lax.dynamic_slice(
                        x, (k0, z, z, r0_i32 + off_r),
                        (k_chunk, nb_loc, ns_i, chunk),
                    )
                    xt = jnp.transpose(xk, (1, 0, 3, 2))
                    if px > 1:
                        xt = jax.lax.ppermute(xt, ("x", "y"), perm=across)
                    g = jax.lax.all_gather(xt, "y", axis=0, tiled=True)
                    g = jnp.transpose(g, (1, 2, 3, 0))
                else:
                    xk = jax.lax.dynamic_slice(
                        x, (k0, z, r0_i32 + off_r, z),
                        (k_chunk, ns_i, chunk, nb_loc),
                    )
                    xt = jnp.transpose(xk, (3, 0, 2, 1))
                    g = jax.lax.all_gather(xt, "y", axis=0, tiled=True)
                    g = jnp.transpose(g, (1, 2, 3, 0))
                acc = jax.lax.dynamic_update_slice(
                    acc, g, (k0, off_r, z, z),
                )
                return acc, None

            out, _ = jax.lax.scan(
                _step, out, jnp.arange(n_k * n_s, dtype=jnp.int32), unroll=1,
            )
            return out

    if left_is_nmu:
        sl = jax.lax.dynamic_slice_in_dim(x, r0, S_mu_i, axis=3)
        if input_layout == "face" and py > 1:
            xt = jnp.transpose(sl, (1, 0, 3, 2))
            if px > 1:
                xt = jax.lax.ppermute(xt, ("x", "y"), perm=across)
            g = jax.lax.all_gather(xt, "y", axis=0, tiled=True)
            return jnp.transpose(g, (1, 2, 3, 0))
        xt = jnp.transpose(sl, (0, 3, 2, 1))
        if px > 1:
            xt = jax.lax.ppermute(xt, ("x", "y"), perm=across)
        return xt

    sl = jax.lax.dynamic_slice_in_dim(x, r0, S_mu_i, axis=2)
    if input_layout == "face" and py > 1:
        xt = jnp.transpose(sl, (3, 0, 2, 1))
        g = jax.lax.all_gather(xt, "y", axis=0, tiled=True)
        return jnp.transpose(g, (1, 2, 3, 0))
    return jnp.transpose(sl, (0, 2, 1, 3))


@lru_cache(maxsize=None)
def gather_col_slab_program(mesh, S_nu: int, ns: int, has_proj: bool = True,
                            conj_on_load: bool | None = None, *,
                            proj_nb: int | None = None,
                            proj_logical: int | None = None,
                            input_layout: str = "face",
                            proj_sharding_kind: str = "yn",
                            temp_cap_bytes: int | None = None):
    """Cached ``@jax.jit`` column-slab gather for 2D ``(μ_b, ν_c)`` sub-tile ``"axis"``.

    Slices ``[cs : cs + S_nu]`` locally along every Y shard's ``ν`` axis from
    ``psi_nmu`` ``(n_par, nb, ns, py*nu_loc)``, merges ``(ns, S_nu) -> (S_nu*ns)``
    (conjugating only when ``not conj_on_load``) on the ``1/px`` local shard
    BEFORE ``all_gather`` over ``'x'``.  Large gathers (> ``temp_cap_bytes``)
    chunk along ``(k, ν)`` inside ``lax.scan`` so XLA's layout-conversion temp
    stays strictly bounded (``<= ~256 MiB`` instead of ``+1.0x`` full slab).

    When ``has_proj=True``:
      - If ``proj_nb`` is provided: derives ``proj_right_c`` ``(n_par, ns, py*S_nu, proj_nb)``
        at ``P(None, None, 'y', None)`` directly from the gathered column slab
        (zero second ``'x'`` all-gather) and masks columns outside ``[clo, chi)`` to ``0.0``.
      - If ``proj_nb is None``: accepts an explicit ``psi_proj_yn`` as the second
        argument, slices ``[cs : cs + S_nu]``, gathers bands over ``'x'``, and
        masks columns outside ``[clo, chi)`` to ``0.0``.

    Fixed padded ``S_nu`` with traced ``(cs, clo, chi)`` yields compile count == 1
    across all column slabs ``c``.
    """
    from .greens_function_kernel import uses_device_conj_b
    S_nu_i = int(S_nu)
    ns_i = int(ns)
    px = int(mesh.shape["x"])
    has_proj_b = bool(has_proj)
    conj_flag = uses_device_conj_b(mesh) if conj_on_load is None else bool(conj_on_load)
    proj_nb_i = None if proj_nb is None else int(proj_nb)
    proj_log_i = proj_nb_i if proj_logical is None else int(proj_logical)
    cap_b = int(_slab_gather_temp_cap_bytes() if temp_cap_bytes is None else temp_cap_bytes)
    if proj_nb_i is not None and proj_log_i is not None and (proj_log_i < 0 or proj_log_i > proj_nb_i):
        raise ValueError(
            f"gather_col_slab_program: require 0 <= proj_logical <= proj_nb, "
            f"got proj_logical={proj_log_i}, proj_nb={proj_nb_i}"
        )
    if input_layout not in ("face", "axis"):
        raise ValueError(f"gather_col_slab_program: input_layout must be 'face' or 'axis', got {input_layout!r}")
    if proj_sharding_kind not in ("yn", "face_mun", "axis"):
        raise ValueError(f"gather_col_slab_program: unknown proj_sharding_kind={proj_sharding_kind!r}")
    if proj_sharding_kind == "face_mun" and int(mesh.shape["x"]) != int(mesh.shape["y"]):
        raise ValueError(
            f"gather_col_slab_program: proj_sharding_kind='face_mun' requires a square mesh, "
            f"got {dict(mesh.shape)!r}"
        )

    def _gather_right_only(psi_nmu, cs):
        in_spec = P(None, "x", None, "y") if input_layout == "face" else P(None, None, None, "y")

        def _local(x, c0):
            return _col_slab_local(
                x, c0, S_nu_i=S_nu_i, ns_i=ns_i, px=px, conj_flag=conj_flag,
                input_layout=input_layout, temp_cap_bytes=cap_b,
            )

        return jax.shard_map(
            _local, mesh=mesh, in_specs=(in_spec, P()), out_specs=P(None, None, "y"),
            check_vma=False,
        )(psi_nmu, cs)

    def _mask_proj_cols(proj_r, clo, chi):
        def _mask_local(p, lo_, hi_):
            live = (jnp.arange(S_nu_i, dtype=jnp.int32) >= lo_) & (jnp.arange(S_nu_i, dtype=jnp.int32) < hi_)
            return jnp.where(live[None, None, :, None], p, jnp.zeros((), p.dtype))

        return jax.shard_map(
            _mask_local, mesh=mesh,
            in_specs=(P(None, None, "y", None), P(), P()),
            out_specs=P(None, None, "y", None),
            check_vma=False,
        )(proj_r, clo, chi)

    if not has_proj_b:
        @jax.jit
        def _run_no_proj(psi_nmu, cs, clo=0, chi=S_nu_i):
            del clo, chi
            return _gather_right_only(psi_nmu, cs)
        return _run_no_proj

    if proj_nb_i is not None:
        @jax.jit
        def _run_derived_proj(psi_nmu, cs, clo, chi):
            in_spec = P(None, "x", None, "y") if input_layout == "face" else P(None, None, None, "y")

            def _local(x, c0, lo_, hi_):
                is_cplx = jnp.issubdtype(x.dtype, jnp.complexfloating)
                psi_r = _col_slab_local(
                    x, c0, S_nu_i=S_nu_i, ns_i=ns_i, px=px, conj_flag=conj_flag,
                    input_layout=input_layout, temp_cap_bytes=cap_b,
                )
                nb_tot = int(psi_r.shape[1])
                take = min(nb_tot, proj_log_i)
                pr = psi_r[:, :take, :]
                if (not conj_flag) and is_cplx:
                    pr = jnp.conj(pr)
                if proj_nb_i > take:
                    pr = jnp.pad(pr, ((0, 0), (0, proj_nb_i - take), (0, 0)))
                pr = pr.reshape(pr.shape[0], proj_nb_i, S_nu_i, ns_i)
                pr = jnp.transpose(pr, (0, 3, 2, 1))
                live = (jnp.arange(S_nu_i, dtype=jnp.int32) >= lo_) & (jnp.arange(S_nu_i, dtype=jnp.int32) < hi_)
                pr = jnp.where(live[None, None, :, None], pr, jnp.zeros((), pr.dtype))
                return psi_r, pr

            return jax.shard_map(
                _local, mesh=mesh,
                in_specs=(in_spec, P(), P(), P()),
                out_specs=(P(None, None, "y"), P(None, None, "y", None)),
                check_vma=False,
            )(psi_nmu, cs, clo, chi)
        return _run_derived_proj

    @jax.jit
    def _run_explicit_proj(psi_nmu, psi_proj_yn, cs, clo, chi):
        psi_r = _gather_right_only(psi_nmu, cs)
        if proj_sharding_kind == "yn":
            def _proj_local(p, c0):
                return _chunked_band_gather_to_ns_mu_b(
                    p, c0, S_i=S_nu_i, spatial_axis=2, band_axis=3,
                    gather_axis_name="x", p_gather=px,
                    temp_cap_bytes=cap_b,
                )
            proj_r = jax.shard_map(
                _proj_local, mesh=mesh,
                in_specs=(P(None, None, "y", "x"), P()),
                out_specs=P(None, None, "y", None),
                check_vma=False,
            )(psi_proj_yn, cs)
        elif proj_sharding_kind == "axis":
            def _proj_local(p, c0):
                return jax.lax.dynamic_slice_in_dim(p, c0, S_nu_i, axis=2)
            proj_r = jax.shard_map(
                _proj_local, mesh=mesh,
                in_specs=(P(None, None, "y", None), P()),
                out_specs=P(None, None, "y", None),
                check_vma=False,
            )(psi_proj_yn, cs)
        else:  # "face_mun": P(None, None, 'x', 'y') on square mesh
            def _proj_local(p, c0):
                return jax.lax.dynamic_slice_in_dim(p, c0, S_nu_i, axis=2)
            proj_sl = jax.shard_map(
                _proj_local, mesh=mesh,
                in_specs=(P(None, None, "x", "y"), P()),
                out_specs=P(None, None, "x", "y"),
                check_vma=False,
            )(psi_proj_yn, cs)
            proj_r = jax.lax.with_sharding_constraint(
                proj_sl, NamedSharding(mesh, P(None, None, "y", None)),
            )
        proj_r = _mask_proj_cols(proj_r, clo, chi)
        return psi_r, proj_r
    return _run_explicit_proj


@lru_cache(maxsize=None)
def _gather_row_slab_program_impl(
    mesh, S_mu_i: int, ns_i: int, has_proj_b: bool, proj_nb_i: int | None, proj_log_i: int | None,
    input_layout: str, proj_sharding_kind: str, cap_b: int, left_is_nmu: bool,
):
    del ns_i
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if left_is_nmu and px != py:
        raise ValueError(
            f"gather_row_slab_program: 1x psi_nmu input requires a square mesh, got {dict(mesh.shape)!r}"
        )
    across = _transpose_partner_perm(px) if (px == py) else ()

    def _gather_left_only(psi_src, rs):
        if left_is_nmu:
            in_spec = P(None, "x", None, "y") if input_layout == "face" else P(None, None, None, "y")
        else:
            in_spec = P(None, None, "x", "y") if input_layout == "face" else P(None, None, "x", None)

        def _local(x, r0):
            return _row_slab_local(
                x, r0, S_mu_i=S_mu_i, px=px, py=py, across=across,
                left_is_nmu=left_is_nmu, input_layout=input_layout,
                temp_cap_bytes=cap_b,
            )

        return jax.shard_map(
            _local, mesh=mesh, in_specs=(in_spec, P()), out_specs=GREEN_ROWS_SPEC,
            check_vma=False,
        )(psi_src, rs)

    if not has_proj_b:
        @jax.jit
        def _run_no_proj(psi_src, rs):
            return _gather_left_only(psi_src, rs)
        return _run_no_proj

    if proj_nb_i is not None:
        @jax.jit
        def _run_derived_proj(psi_src, rs):
            if left_is_nmu:
                in_spec = P(None, "x", None, "y") if input_layout == "face" else P(None, None, None, "y")
            else:
                in_spec = P(None, None, "x", "y") if input_layout == "face" else P(None, None, "x", None)

            def _local(x, r0):
                psi_l = _row_slab_local(
                    x, r0, S_mu_i=S_mu_i, px=px, py=py, across=across,
                    left_is_nmu=left_is_nmu, input_layout=input_layout,
                    temp_cap_bytes=cap_b,
                )
                nb_tot = int(psi_l.shape[3])
                take = min(nb_tot, proj_log_i)
                pl = psi_l[:, :, :, :take]
                if proj_nb_i > take:
                    pl = jnp.pad(pl, ((0, 0), (0, 0), (0, 0), (0, proj_nb_i - take)))
                pl = jnp.transpose(pl, (0, 3, 2, 1))
                return psi_l, pl

            return jax.shard_map(
                _local, mesh=mesh, in_specs=(in_spec, P()),
                out_specs=(GREEN_ROWS_SPEC, P(None, None, None, "x")),
                check_vma=False,
            )(psi_src, rs)
        return _run_derived_proj

    @jax.jit
    def _run_explicit_proj(psi_src, psi_proj_xr, rs):
        psi_l = _gather_left_only(psi_src, rs)
        if proj_sharding_kind == "xr":
            def _proj_local(p, r0):
                return _chunked_band_gather_to_b_ns_mu(
                    p, r0, S_i=S_mu_i, gather_axis_name="y", p_gather=py,
                    temp_cap_bytes=cap_b,
                )
            proj_l = jax.shard_map(
                _proj_local, mesh=mesh,
                in_specs=(P(None, "y", None, "x"), P()),
                out_specs=P(None, None, None, "x"),
                check_vma=False,
            )(psi_proj_xr, rs)
        elif proj_sharding_kind == "axis":
            def _proj_local(p, r0):
                return jax.lax.dynamic_slice_in_dim(p, r0, S_mu_i, axis=3)
            proj_l = jax.shard_map(
                _proj_local, mesh=mesh,
                in_specs=(P(None, None, None, "x"), P()),
                out_specs=P(None, None, None, "x"),
                check_vma=False,
            )(psi_proj_xr, rs)
        else:  # "face_nmu": P(None, 'x', None, 'y') on square mesh
            def _proj_local(p, r0):
                return _chunked_band_gather_to_b_ns_mu(
                    p, r0, S_i=S_mu_i, gather_axis_name="y", p_gather=py,
                    across=across, do_ppermute=(px > 1), temp_cap_bytes=cap_b,
                )
            proj_l = jax.shard_map(
                _proj_local, mesh=mesh,
                in_specs=(P(None, "x", None, "y"), P()),
                out_specs=P(None, None, None, "x"),
                check_vma=False,
            )(psi_proj_xr, rs)
        return psi_l, proj_l
    return _run_explicit_proj


class _RowSlabGather:
    """Dispatch wrapper supporting both ``psi_mun`` and 1× ``psi_nmu`` row-slab gathers."""

    def __init__(self, mesh, S_mu_i: int, ns_i: int, has_proj_b: bool, proj_nb_i: int | None,
                 proj_log_i: int | None, input_layout: str, proj_sharding_kind: str,
                 cap_b: int):
        self._cfg = (mesh, S_mu_i, ns_i, has_proj_b, proj_nb_i, proj_log_i,
                     input_layout, proj_sharding_kind, cap_b)
        self._impls: dict[bool, Any] = {}

    def _select(self, psi_src):
        flag = is_psi_nmu_sharding(psi_src)
        impl = self._impls.get(flag)
        if impl is None:
            impl = _gather_row_slab_program_impl(*self._cfg, flag)
            self._impls[flag] = impl
        return impl

    def _cache_size(self) -> int:
        return sum(int(impl._cache_size()) for impl in self._impls.values())

    def __call__(self, *args):
        return self._select(args[0])(*args)

    def lower(self, *args):
        return self._select(args[0]).lower(*args)

    def trace(self, *args):
        return self._select(args[0]).trace(*args)


@lru_cache(maxsize=None)
def gather_row_slab_program(mesh, S_mu: int, ns: int, has_proj: bool = True, *,
                            proj_nb: int | None = None,
                            proj_logical: int | None = None,
                            input_layout: str = "face",
                            proj_sharding_kind: str = "xr",
                            temp_cap_bytes: int | None = None):
    """Cached ``@jax.jit`` row-slab gather for 2D ``(μ_b, ν_c)`` sub-tile ``"axis"``.

    Accepts either ``psi_mun`` ``(n_par, ns, px*mu_loc, nb)`` at
    ``P(None, None, 'x', 'y'|None)`` OR 1× ``psi_nmu`` ``(n_par, nb, ns, py*mu_loc)``
    at ``P(None, 'x'|None, None, 'y')`` (square mesh: slices ``[rs : rs + S_mu]``
    on ``axis=3``, transposes ``(0, 3, 2, 1)``, swaps to transpose partner via
    ``ppermute``, then gathers bands over ``'y'``), returning ``psi_left_b``
    ``(n_par, px*S_mu, ns, nb)`` at :data:`GREEN_ROWS_SPEC`.  Large gathers
    (> ``temp_cap_bytes``) chunk along ``(k, μ)`` inside ``lax.scan`` so XLA's
    layout-conversion temp stays strictly bounded (``<= ~320 MiB`` instead of
    ``+1.0x..+1.25x`` full slab).

    When ``has_proj=True``:
      - If ``proj_nb`` is provided: derives ``proj_left_b`` ``(n_par, proj_nb, ns, px*S_mu)``
        at ``P(None, None, None, 'x')`` directly from ``psi_left_b`` (zero second
        ``'y'`` all-gather).
      - If ``proj_nb is None``: accepts an explicit ``psi_proj_xr`` as the second
        argument, slices ``[rs : rs + S_mu]``, and gathers bands onto
        ``P(None, None, None, 'x')``.

    Fixed padded ``S_mu`` with traced ``rs`` yields compile count == 1 across
    all row slabs ``b``.
    """
    S_mu_i = int(S_mu)
    ns_i = int(ns)
    has_proj_b = bool(has_proj)
    proj_nb_i = None if proj_nb is None else int(proj_nb)
    proj_log_i = proj_nb_i if proj_logical is None else int(proj_logical)
    cap_b = int(_slab_gather_temp_cap_bytes() if temp_cap_bytes is None else temp_cap_bytes)
    if proj_nb_i is not None and proj_log_i is not None and (proj_log_i < 0 or proj_log_i > proj_nb_i):
        raise ValueError(
            f"gather_row_slab_program: require 0 <= proj_logical <= proj_nb, "
            f"got proj_logical={proj_log_i}, proj_nb={proj_nb_i}"
        )
    if input_layout not in ("face", "axis"):
        raise ValueError(f"gather_row_slab_program: input_layout must be 'face' or 'axis', got {input_layout!r}")
    if proj_sharding_kind not in ("xr", "face_nmu", "axis"):
        raise ValueError(f"gather_row_slab_program: unknown proj_sharding_kind={proj_sharding_kind!r}")
    if proj_sharding_kind == "face_nmu" and int(mesh.shape["x"]) != int(mesh.shape["y"]):
        raise ValueError(
            f"gather_row_slab_program: proj_sharding_kind='face_nmu' requires a square mesh, "
            f"got {dict(mesh.shape)!r}"
        )
    return _RowSlabGather(
        mesh, S_mu_i, ns_i, has_proj_b, proj_nb_i, proj_log_i, input_layout, proj_sharding_kind,
        cap_b,
    )


def _with_borrowed_green_faces(layout, operands, placed, *, materialized_left: bool = False):
    """Complete the consumer bundle without dispatching/copying borrowed faces."""
    if layout != "face":
        return placed
    if materialized_left:
        return (placed[0], operands[1], *placed[1:])
    return (*operands[:2], *placed)


_GREEN_PLACEMENT_COMPILED: dict = {}
_GREEN_PLACEMENT_FUTURES: dict = {}


def _compiled_green_placement(mesh, layout, operands, *, ahead=False,
                              materialize_left_face: bool = False):
    """Compile and cache ``green_operand_program(mesh, layout)`` for ``operands``.

    With ``ahead=True``, lowers on the calling thread in deterministic rank order
    and launches XLA compilation on a helper thread (``compile_ahead``), returning
    the future so upstream setup overlaps compilation.
    """
    from common.jax_compile_cache import compile_ahead
    program = (
        green_operand_program(mesh, layout, materialize_left_face=True)
        if materialize_left_face else green_operand_program(mesh, layout)
    )
    key = (program, jax.tree.structure(operands),
           tuple((tuple(a.shape), str(a.dtype), getattr(a, "format", a.sharding))
                 for a in jax.tree.leaves(operands)))
    compiled = _GREEN_PLACEMENT_COMPILED.get(key)
    if compiled is not None:
        return compiled
    future = _GREEN_PLACEMENT_FUTURES.get(key)
    if future is None:
        future = _GREEN_PLACEMENT_FUTURES[key] = compile_ahead(program, *operands)
    if ahead:
        return future
    compiled = _GREEN_PLACEMENT_COMPILED[key] = future.result()
    _GREEN_PLACEMENT_FUTURES.pop(key, None)
    return compiled


def _analytic_axis_green_bytes(operands, mesh) -> int:
    """Analytic per-rank retained bytes of ``axis`` Green + projection operands (0 compiles)."""
    if not operands or len(operands) < 2 or not hasattr(mesh, "shape"):
        return 0
    left, right = operands[0], operands[1]
    if getattr(left, "ndim", 0) != 4 or getattr(right, "ndim", 0) != 4:
        return 0
    px = max(1, int(mesh.shape["x"]))
    py = max(1, int(mesh.shape["y"]))
    total = (
        int(math.prod(int(d) for d in left.shape)) * int(jnp.dtype(left.dtype).itemsize) // px
        + int(math.prod(int(d) for d in right.shape)) * int(jnp.dtype(right.dtype).itemsize) // py
    )
    if len(operands) >= 4:
        pl, pr = operands[2], operands[3]
        if pr is None and pl is not None and getattr(pl, "ndim", 0) == 4:
            pl_b = int(math.prod(int(d) for d in pl.shape)) * int(jnp.dtype(pl.dtype).itemsize)
            total += pl_b // px + pl_b // py
        else:
            if pl is not None and getattr(pl, "ndim", 0) == 4:
                total += int(math.prod(int(d) for d in pl.shape)) * int(jnp.dtype(pl.dtype).itemsize) // px
            if pr is not None and getattr(pr, "ndim", 0) == 4:
                total += int(math.prod(int(d) for d in pr.shape)) * int(jnp.dtype(pr.dtype).itemsize) // py
    return int(total)


def _operand_resident_bytes(operands, mesh) -> float:
    """Per-rank bytes currently held by unique canonical Green/projection ``operands``."""
    ranks = max(1, int(mesh.size))
    seen: set[int] = set()
    total = 0.0
    for arr in operands or ():
        if arr is None or id(arr) in seen:
            continue
        seen.add(id(arr))
        sh = getattr(arr, "sharding", None)
        if sh is not None and hasattr(sh, "shard_shape"):
            total += float(
                int(math.prod(int(d) for d in sh.shard_shape(arr.shape)))
                * int(jnp.dtype(arr.dtype).itemsize)
            )
        elif hasattr(arr, "shape") and hasattr(arr, "dtype"):
            total += (
                float(int(math.prod(int(d) for d in arr.shape)) * int(jnp.dtype(arr.dtype).itemsize))
                / float(ranks)
            )
    return total


def axis_green_placement_fits(
    operands,
    mesh,
    *,
    resident_bytes: float | None = None,
    budget_bytes: float | None = None,
    safety_frac: float = 0.85,
) -> bool:
    """Single canonical analytic pre-gate for compiling ``"axis"`` Green placement.

    Subtracts ``resident_bytes`` (defaulting to the unique per-rank operand
    footprint) from ``budget_bytes`` consistently across all Sigma pre-warm and
    ``prepare_green_operands`` call sites.
    """
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory

    bud = float(device_budget_bytes()) if budget_bytes is None else float(budget_bytes)
    if bud <= 0.0:
        return True
    res = _operand_resident_bytes(operands, mesh) if resident_bytes is None else max(0.0, float(resident_bytes))
    avail = max(0.0, bud - res)
    cap_avail = float(memory.bucket(int(avail))) if avail >= float(1 << 30) else avail
    static_cap = float(safety_frac) * cap_avail
    axis_est = _analytic_axis_green_bytes(operands, mesh)
    return axis_est <= 0 or float(axis_est) <= static_cap


def prepare_green_operands(operands, mesh, build, *, label, compile_only=False,
                           receipt_stage=None, _force_layout=None,
                           materialize_left_face: bool = False,
                           room_bytes: int | None = None, stage_plan=None):
    """Choose and admit a shared Green layout from analytic pre-gating + consumer AOT.

    ``operands`` are two canonical Green faces, optionally followed by two
    projection faces. ``build(layout, abstract)`` returns the consumer context,
    compiled consumer programs and their native scratch bytes.  Analytic
    per-rank ``axis`` retained bytes gate out ``axis`` BEFORE compiling any
    ``axis`` placement or consumer executable when ``axis`` cannot fit the
    quantized budget; when ``stage_plan`` or ``room_bytes`` is supplied, reuses
    that stage-entry snapshot without re-probing live ``memory.room()`` inside
    window loops (falling back to a one-time snapshot only for standalone callers).
    """
    from common.gpu_utils import device_budget_bytes
    from common.log import get_logger
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes

    static_budget = float(device_budget_bytes())
    if stage_plan is not None:
        room = int(stage_plan.entry_room_bytes)
    elif room_bytes is not None:
        room = int(room_bytes)
    else:
        room = memory.room(bucketed=False)
    if _force_layout is not None:
        layouts = (_force_layout,)
    else:
        axis_est = _analytic_axis_green_bytes(operands, mesh)
        # Skip compiling "axis" altogether when analytic retained bytes already
        # exceed the static quantized budget ceiling (or live admission room).
        if (not axis_green_placement_fits(operands, mesh, budget_bytes=static_budget)) or (
            axis_est > 0 and axis_est > float(room)
        ):
            layouts = ("face",)
        else:
            layouts = ("axis", "face")
    _left_is_nmu = bool(operands) and is_psi_nmu_sharding(operands[0])
    _need_mat_left_face = bool(_left_is_nmu and materialize_left_face)
    candidates = []
    for layout in layouts:
        mat_left = bool(layout == "face" and _need_mat_left_face)
        if mat_left:
            placement = _compiled_green_placement(
                mesh, layout, operands, materialize_left_face=True,
            )
        else:
            placement = _compiled_green_placement(mesh, layout, operands)
        place_new = -agreed_chunk(-compiled_new_bytes(placement))
        if layout == "axis" and place_new > room and _force_layout is None:
            continue
        out_formats = getattr(placement, "output_formats", None)
        placed_abstract = (
            jax.tree.map(
                lambda a, f: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=f),
                placement.out_info, out_formats)
            if out_formats is not None else
            jax.tree.map(
                lambda a: jax.ShapeDtypeStruct(
                    a.shape, a.dtype, sharding=getattr(a, "format", a.sharding)),
                placement.out_info))
        source_abstract = jax.tree.map(
            lambda a: jax.ShapeDtypeStruct(
                a.shape, a.dtype, sharding=getattr(a, "format", a.sharding)),
            operands)
        if mat_left:
            abstract = _with_borrowed_green_faces(
                layout, source_abstract, placed_abstract, materialized_left=True,
            )
        else:
            abstract = _with_borrowed_green_faces(layout, source_abstract, placed_abstract)
        context, programs, native = build(layout, abstract)
        consumer_new = max(compiled_new_bytes(p, extra=native) for p in programs)
        stats = placement.memory_analysis()
        retained = max(0, int(stats.output_size_in_bytes) - int(stats.alias_size_in_bytes))
        needed = -agreed_chunk(-max(place_new, retained + consumer_new))
        price = memory.priced(0, f"{label} {layout} sum-band placement + compiled window",
                              spread=needed * mesh.size, ranks=mesh.size)
        candidates.append((layout, price, placement, context, mat_left))
        if needed <= room:
            break
    chosen = memory.admit(f"{label} sum-band operands", [(c[0], c[1]) for c in candidates],
                          room)
    layout, price, placement, context, mat_left = next(c for c in candidates if c[0] == chosen)
    if compile_only:
        return layout, None, context
    if receipt_stage is not None:
        from dataclasses import replace
        memory.book(replace(price, increment=True), stage=receipt_stage)
    get_logger(__name__).debug(f"{label} summed bands: {layout} layout")
    if mat_left:
        prepared = _with_borrowed_green_faces(
            layout, operands, placement(*operands), materialized_left=True,
        )
    else:
        prepared = _with_borrowed_green_faces(layout, operands, placement(*operands))
    # Placement scratch must be gone before the consumer's scratch is needed.
    jax.block_until_ready(prepared)
    return layout, prepared, context


def segment_blocks(plan, p, cols):
    """Pass ``p`` of ``plan`` as one compact segment of the carry tile (the streamed bank).

    The pass's planes keep their order: each distinct block row offset gets a
    band of the pass's ``xr`` rows, each distinct column offset a band of its
    block's width (``cols``, the tile's local columns, for a whole-tile block).
    Returns ``(blocks, rows, width, rects)``: the planes' :class:`Block`
    placements in the ``[rows, width]`` local segment, and the rectangles
    ``(r0, c0, R0, C0, nr, nc)`` that put segment ``[r0:r0+nr, c0:c0+nc]`` back
    at ``[R0:R0+nr, C0:C0+nc]`` of the local tile.
    """
    x0, xr = plan.passes[p]
    # Every segment has one shape: the window's R rows, its live rows
    # [lo, hi) the ones that go back to the tile.
    R, lo = int(plan.rows), int(plan.windows[p][1])
    width = {b.n0: int(cols) if b.extents is None else int(b.extents[3]) for b in plan.blocks}
    row = {m: i * R for i, m in enumerate(sorted({b.m0 for b in plan.blocks}))}
    col, c = {}, 0
    for n0 in sorted(width):
        col[n0], c = c, c + width[n0]
    blocks = tuple(Block(m0=row[b.m0], n0=col[b.n0], extents=b.extents) for b in plan.blocks)
    rects = tuple((row[b.m0] + lo, col[b.n0], b.m0 + x0, b.n0, xr, width[b.n0])
                  for b in plan.blocks)
    return blocks, len(row) * R, c, rects


def stream_passes(carry, *, mesh, plan, weights, count, node_rows, prepare, only=None,
                  windows_dev=None):
    """``carry[o, q, μ, ν] += Σ_n Σ_s weights[s, o, n] P_p(n)[s]`` over every pass ``p``.

    ``carry`` ``[n_out, q, μ, ν]`` at ``P(None, None, 'x', 'y')`` is updated in
    place; ``weights`` ``[n_sets, n_out, n_cap]`` (the direct stream's two
    orientations, or any fixed set of rows per node); ``count`` the live node
    prefix (traced).  Every pass runs through one body: ``prepare(window)``
    forms a window's operands once, outside the node loop (``window`` is
    ``(s, lo, hi)`` traced, or ``None`` for the one whole-tile window), and
    ``node_rows(operands, n)`` returns node ``n``'s ``[n_blocks, n_sets, q,
    px·R, ν_b]`` window rows at ``P(None, None, None, 'x', 'y')``, plane ``b``
    landing in ``plan.blocks[b]``.  Nodes run in chunks of ``plan.chunk``; a
    chunk's nodes past ``count`` are not evaluated and add exact zeros.

    ``only`` (a traced pass index): ``carry`` is that pass's segment
    (:func:`segment_blocks`) and the body runs once on its window; every
    element gets the same terms in the same order, so its bytes are the whole
    tile's (the streamed bank, ``file_io.slab_io.StreamedBank``).  Otherwise
    the carry is the whole tile: one window holding every row runs as is,
    more run as one ``lax.scan`` over the windows, each window's planes added
    at its traced row offset (the contour accumulate's runtime origin).  A
    window's rows outside its live rows carry exact zeros (their sources are
    -1; the k-convolution also skips them), so adding a whole window adds the
    pass.
    """
    from gw.contour_accumulator import contour_block_accumulate_local
    chunk, R = int(plan.chunk), int(plan.rows)
    n_sets, n_cap = int(weights.shape[0]), int(weights.shape[-1])
    n_chunks_cap = -(-n_cap // chunk)
    weights = jnp.pad(weights, ((0, 0), (0, 0), (0, n_chunks_cap * chunk - n_cap)))
    n_chunks = ((count + chunk - 1) // chunk).astype(jnp.int32)
    # The live output prefix: a bank group's padded member slots carry zero
    # weights on every node, so the accumulate touches only the outputs before
    # the last one with a weight (``contour_block_accumulate_local``'s ``outputs``).
    n_out = int(weights.shape[1])
    live_outputs = jnp.max(jnp.where(jnp.any(weights != 0, axis=(0, 2)),
                                     jnp.arange(1, n_out + 1, dtype=jnp.int32), 0)).astype(jnp.int32)
    spec_c = P(None, None, "x", "y")
    table = _window_table(plan.windows if windows_dev is None else windows_dev)

    def window_body(acc, window, segment):
        blocks = segment_blocks(plan, 0, 0)[0] if segment else plan.blocks
        ops = prepare(window)
        s = 0 if window is None or segment else window[0]
        shape = jax.eval_shape(lambda n: node_rows(ops, n), jnp.zeros((), jnp.int32))

        def skipped():
            return jax.lax.with_sharding_constraint(jnp.zeros(shape.shape, shape.dtype),
                                                    NamedSharding(mesh, P(None, None, None, "x", "y")))

        def block_add(acc, rows, projection, block, live_terms):
            def local(a, r, w, t, o):
                if block.extents is None:
                    valid = jnp.asarray([R, a.shape[3]], jnp.int32)
                else:
                    la, wa, lb, wb = block.extents
                    row0 = 0 if window is None else window[0]
                    valid = jnp.stack((
                        jnp.clip(la - jax.lax.axis_index("x") * wa - row0, 0, R),
                        jnp.clip(lb - jax.lax.axis_index("y") * wb, 0, wb))).astype(jnp.int32)
                return contour_block_accumulate_local(a, r, w, valid, m0=block.m0 + s,
                                                      n0=block.n0, sets=n_sets, terms=t,
                                                      outputs=o)
            return jax.shard_map(local, mesh=mesh, in_specs=(spec_c, spec_c, P(), P(), P()),
                                 out_specs=spec_c, check_vma=False)(
                acc, rows, projection, live_terms, live_outputs)

        def chunk_body(state):
            c, acc = state

            def one(_, j):
                n = c * chunk + j
                return None, jax.lax.cond(n < count, lambda: node_rows(ops, n), skipped)
            _, rows = jax.lax.scan(
                one,
                None,
                jax.lax.optimization_barrier(jnp.arange(chunk, dtype=jnp.int32)),
                unroll=1,
            )
            # Read behind a barrier: a counter-indexed slice must not be
            # rematerialized after the counter's in-place increment.
            w = jax.lax.optimization_barrier(
                jax.lax.dynamic_slice_in_dim(weights, c * chunk, chunk, axis=2))
            projection = jnp.transpose(w, (2, 0, 1)).reshape(n_sets * chunk, -1)
            # A node's sets in one read-modify-write; the chunk's nodes past
            # ``count`` add nothing (their rows are the skipped zeros).
            live_terms = (n_sets * jnp.clip(count - c * chunk, 0, chunk)).astype(jnp.int32)
            for b, block in enumerate(blocks):
                plane = rows[:, b].reshape((n_sets * chunk,) + rows.shape[3:])
                acc = block_add(acc, plane, projection, block, live_terms)
            return c + 1, acc

        _, acc = jax.lax.while_loop(lambda st: st[0] < n_chunks, chunk_body,
                                    (jnp.zeros((), jnp.int32), acc))
        return acc

    if only is not None:
        if len(plan.windows) == 1:
            return window_body(carry, None, True)
        w = jax.lax.optimization_barrier(jax.lax.dynamic_index_in_dim(table, only, keepdims=False))
        return window_body(carry, (w[0], w[1], w[2]), True)
    if len(plan.windows) == 1:
        return window_body(carry, None, False)

    def scan_body(acc, w):
        s, lo, hi = jax.lax.optimization_barrier((w[0], w[1], w[2]))
        return window_body(acc, (s, lo, hi), False), None
    carry, _ = jax.lax.scan(scan_body, carry, table, unroll=1)
    return carry


@dataclass(frozen=True)
class SubTile2DGrid:
    """Shared orbit-closed 2D ``(μ_b, ν_c)`` sub-tile grid across χ₀ and Σ.

    Every column slab ``c`` holds ``S_cols`` contiguous local ``ν`` columns
    with live span ``col_spans[c] = (clo, chi)`` inside ``[0, S_cols)``;
    every row slab ``b`` holds ``S_rows`` contiguous local ``μ`` rows
    (``R <= S_rows <= local_rows``) with live span ``row_spans[b] = (rlo, rhi)``
    and runs ``<= W_max`` passes of uniform height ``R(S_cols)`` via ONE
    shared XLA executable.  Each ``row_windows[b]`` has shape ``(W_max, 4)``
    int32 with columns ``(s_full, s_rel, lo, hi)``; padded trailing rows have
    ``lo == hi == 0``.
    """

    n_row_slabs: int
    n_col_slabs: int
    R: int
    S_rows: int
    S_cols: int
    W_max: int
    row_starts: tuple[int, ...]
    row_spans: tuple[tuple[int, int], ...]
    row_windows: tuple[np.ndarray, ...]
    col_starts: tuple[int, ...]
    col_spans: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        for b_idx, tbl in enumerate(self.row_windows):
            arr = np.asarray(tbl)
            live = arr[:, 3] > arr[:, 2]
            n_live = int(np.sum(live))
            if not (bool(np.all(live[:n_live])) and not bool(np.any(live[n_live:]))):
                raise ValueError(
                    f"SubTile2DGrid row_windows[{b_idx}] live rows (hi > lo) must form a "
                    f"contiguous prefix [0, {n_live}); got mask {live.tolist()}"
                )

    @property
    def n_slabs(self) -> int:
        return int(self.n_row_slabs) * int(self.n_col_slabs)


def partition_spans_balanced(
    spans: list[tuple[int, int]], k: int,
) -> list[list[tuple[int, int]]]:
    """Partition contiguous ``spans`` into ``k`` non-empty balanced groups minimizing max span."""
    m = len(spans)
    k = max(1, min(int(k), m))
    if k == 1:
        return [list(spans)]
    if k == m:
        return [[s] for s in spans]
    prefix = [spans[0][0]] + [x1 for _, x1 in spans]
    if m <= 256:
        inf = 1 << 60
        dp = [[inf] * (m + 1) for _ in range(k + 1)]
        split = [[0] * (m + 1) for _ in range(k + 1)]
        for j in range(1, m + 1):
            dp[1][j] = prefix[j] - prefix[0]
            split[1][j] = 0
        for g in range(2, k + 1):
            for j in range(g, m + 1):
                best_val = inf
                best_i = g - 1
                for i in range(g - 1, j):
                    val = max(dp[g - 1][i], prefix[j] - prefix[i])
                    if val < best_val:
                        best_val = val
                        best_i = i
                dp[g][j] = best_val
                split[g][j] = best_i
        bounds = []
        j = m
        for g in range(k, 0, -1):
            i = split[g][j]
            bounds.append((i, j))
            j = i
        bounds.reverse()
        return [spans[i:j] for i, j in bounds]
    lo_h = max(x1 - x0 for x0, x1 in spans)
    hi_h = prefix[-1] - prefix[0]

    def _greedy(limit):
        groups, cur = [], [spans[0]]
        g0 = spans[0][0]
        for s in spans[1:]:
            if s[1] - g0 <= limit:
                cur.append(s)
            else:
                groups.append(cur)
                cur = [s]
                g0 = s[0]
        groups.append(cur)
        return groups

    while lo_h < hi_h:
        mid = (lo_h + hi_h) // 2
        if len(_greedy(mid)) <= k:
            hi_h = mid
        else:
            lo_h = mid + 1
    groups = _greedy(hi_h)
    while len(groups) < k:
        idx = max(
            range(len(groups)),
            key=lambda i: (len(groups[i]) > 1, groups[i][-1][1] - groups[i][0][0]),
        )
        if len(groups[idx]) <= 1:
            break
        g = groups[idx]
        half = len(g) // 2
        groups[idx:idx + 1] = [g[:half], g[half:]]
    return groups


def build_subtile_2d_grid(
    local_rows: int,
    local_cols: int,
    *,
    target_row_slabs: int,
    target_col_slabs: int = 1,
    row_cuts,
    col_cuts,
    row_plan_fn,
) -> SubTile2DGrid | None:
    """Build an orbit-closed 2D ``(μ_b, ν_c)`` :class:`SubTile2DGrid`.

    ``row_cuts`` / ``col_cuts`` may be iterables of admissible interior cuts or
    zero-arg callables returning them.  ``row_plan_fn(S_cols, cuts_fn)`` returns
    ``(R, windows)`` (e.g. :func:`plan_windows` or ``sigma_row_plan``) at the
    narrowed column width ``S_cols``.  Returns ``None`` when
    ``(target_row_slabs, target_col_slabs) <= (1, 1)`` or the requested axis
    cannot be split along orbit cuts.
    """
    req_r = int(target_row_slabs)
    req_c = int(target_col_slabs)
    if req_r <= 1 and req_c <= 1:
        return None
    L_r = int(local_rows)
    L_c = int(local_cols)
    if L_r < 1 or L_c < 1:
        raise ValueError(f"build_subtile_2d_grid requires positive extents, got ({L_r}, {L_c})")

    if req_c <= 1:
        c_eff = 1
        S_cols = L_c
        col_starts: tuple[int, ...] = (0,)
        col_spans: tuple[tuple[int, int], ...] = ((0, L_c),)
    else:
        raw_ccuts = col_cuts() if callable(col_cuts) else col_cuts
        if raw_ccuts is None:
            return None
        all_ccuts = sorted(set(int(c) for c in raw_ccuts if 0 < int(c) < L_c))
        c_blocks = list(zip([0, *all_ccuts], [*all_ccuts, L_c]))
        if len(c_blocks) < 2:
            return None
        c_eff = min(req_c, len(c_blocks))
        c_groups = partition_spans_balanced(c_blocks, c_eff)
        c_raw = [(grp[0][0], grp[-1][1]) for grp in c_groups]
        S_cols = max(c1 - c0 for c0, c1 in c_raw)
        if S_cols >= L_c:
            return None
        c_starts_l: list[int] = []
        c_spans_l: list[tuple[int, int]] = []
        for c0, c1 in c_raw:
            cs = min(int(c0), L_c - S_cols)
            clo = int(c0) - cs
            chi = int(c1) - cs
            assert 0 <= cs <= L_c - S_cols
            assert 0 <= clo < chi <= S_cols
            c_starts_l.append(cs)
            c_spans_l.append((clo, chi))
        col_starts = tuple(c_starts_l)
        col_spans = tuple(c_spans_l)

    _rc_cache: list[tuple[int, ...] | None] = [None]

    def cuts_fn() -> tuple[int, ...]:
        if _rc_cache[0] is None:
            raw_rcuts = row_cuts() if callable(row_cuts) else row_cuts
            _rc_cache[0] = (
                () if raw_rcuts is None
                else tuple(sorted(set(int(c) for c in raw_rcuts if 0 < int(c) < L_r)))
            )
        return _rc_cache[0]

    R, windows = row_plan_fn(S_cols, cuts_fn)
    win_spans = [(int(s + lo), int(s + hi)) for s, lo, hi in windows]

    if req_r <= 1:
        R_eff = int(R)
        slab_pass_lists = [win_spans]
    else:
        all_rcuts = list(cuts_fn())
        if not all_rcuts:
            if c_eff < 2:
                return None
            R_eff = int(R)
            slab_pass_lists = [win_spans]
        elif len(win_spans) >= req_r:
            slab_pass_lists = partition_spans_balanced(win_spans, req_r)
            R_eff = int(R)
        else:
            r_blocks = list(zip([0, *all_rcuts], [*all_rcuts, L_r]))
            r_eff = min(req_r, len(r_blocks))
            r_groups = partition_spans_balanced(r_blocks, r_eff)
            h_max = max(grp[-1][1] - grp[0][0] for grp in r_groups)
            if h_max <= int(R):
                R_eff = int(h_max)
                slab_pass_lists = [[(grp[0][0], grp[-1][1])] for grp in r_groups]
            else:
                R_eff = int(R)
                slab_pass_lists = []
                for grp in r_groups:
                    passes = []
                    cur_lo, cur_hi = grp[0]
                    for b0, b1 in grp[1:]:
                        if b1 - cur_lo <= R_eff:
                            cur_hi = b1
                        else:
                            passes.append((cur_lo, cur_hi))
                            cur_lo, cur_hi = b0, b1
                    passes.append((cur_lo, cur_hi))
                    slab_pass_lists.append(passes)

    r_eff = len(slab_pass_lists)
    if r_eff < 2 and c_eff < 2:
        return None
    slab_row_spans = [(ps[0][0], ps[-1][1]) for ps in slab_pass_lists]
    S_rows = max(R_eff, max(r1 - r0 for r0, r1 in slab_row_spans))
    if r_eff >= 2 and S_rows >= L_r and c_eff < 2:
        return None
    W_max = max(len(ps) for ps in slab_pass_lists)
    row_starts_l: list[int] = []
    row_spans_l: list[tuple[int, int]] = []
    row_windows_l: list[np.ndarray] = []
    for (row_lo, row_hi), passes in zip(slab_row_spans, slab_pass_lists):
        rs = min(int(row_lo), L_r - S_rows)
        rlo = int(row_lo) - rs
        rhi = int(row_hi) - rs
        assert 0 <= rs <= L_r - S_rows
        assert 0 <= rlo < rhi <= S_rows
        tbl = np.zeros((W_max, 4), dtype=np.int32)
        for idx, (x0, x1) in enumerate(passes):
            xr = int(x1 - x0)
            rel_x0 = int(x0 - rs)
            s_rel = min(rel_x0, S_rows - R_eff)
            lo = rel_x0 - s_rel
            hi = lo + xr
            s_full = rs + s_rel
            assert 0 <= s_rel <= S_rows - R_eff
            assert 0 <= s_full <= L_r - R_eff
            assert 0 <= lo < hi <= R_eff
            tbl[idx] = (s_full, s_rel, lo, hi)
        row_starts_l.append(rs)
        row_spans_l.append((rlo, rhi))
        row_windows_l.append(tbl)
    return SubTile2DGrid(
        n_row_slabs=r_eff,
        n_col_slabs=c_eff,
        R=R_eff,
        S_rows=S_rows,
        S_cols=S_cols,
        W_max=W_max,
        row_starts=tuple(row_starts_l),
        row_spans=tuple(row_spans_l),
        row_windows=tuple(row_windows_l),
        col_starts=col_starts,
        col_spans=col_spans,
    )


def face_pole_k_slabs(
    local_rows: int,
    pole_bytes: float,
    pass_need: float,
    room_before_poles: float,
    *,
    gate_1x1: float | None = None,
    max_slabs: int | None = None,
) -> int | None:
    """Shared K-slab count for Stage-3 ``face`` 1D host-staged pole streaming.

    Used by both :func:`gw.mpa.sigma.choose_sigma_pole_slabs` and
    :mod:`common.memory_plan` so planner and runtime agree 100%.
    """
    max_k = max(1, int(local_rows))
    if max_slabs is not None:
        max_k = min(max_k, max(1, int(max_slabs)))
    if max_k < 2 or float(pole_bytes) <= 0.0:
        return None
    limit = float(room_before_poles) if gate_1x1 is None else float(gate_1x1)
    if float(pole_bytes) + float(pass_need) <= limit:
        return None
    avail = limit - float(pass_need)
    if avail <= 0.0 and gate_1x1 is not None:
        avail = 0.90 * max(0.0, float(room_before_poles)) - float(pass_need)
    if avail <= 0.0:
        avail = float(room_before_poles) - float(pass_need)
    if avail <= 0.0:
        return max_k
    return min(max_k, max(2, int(math.ceil(float(pole_bytes) / avail))))


def select_subtile_2d_grid(
    local_rows: int,
    local_cols: int,
    *,
    need_bytes_fn,
    room_bytes: float,
    safety: float = 0.90,
    max_slabs: int = 32,
    max_row_slabs: int | None = None,
    max_col_slabs: int | None = None,
    build_fn=None,
    verify_need_fn=None,
    headroom_target_bytes: float | None = None,
    ns: int = 1,
    min_subtile_width: int = 128,
    n_tau_eff: int | None = None,
    on_pass_target=None,
    cost_fn=None,
    cost_lb_per_area: float = 0.0,
):
    """Select the smallest-area 2D ``(n_row, n_col)`` sub-tile grid fitting ``room_bytes``.

    Enumerates all ``(n_row, n_col)`` in ``1..max_r x 1..max_c`` excluding
    ``(1, 1)``, sorted by ``(n_row * n_col, abs(n_row - n_col), n_col, n_row)``
    so total sub-tile count is minimized first, balanced grids are preferred,
    and ties break toward fewer outer column gathers (``n_col <= n_row``).

    Guards:
      - Minimum sub-tile width: require ``s_mu * ns >= min_subtile_width`` and
        ``s_nu * ns >= min_subtile_width`` whenever ``local_rows * ns >= min_subtile_width``
        / ``local_cols * ns >= min_subtile_width`` (default 128; inactive on tiny
        test tiles so unit fixtures keep exact behavior).
      - SUMMA crossover (when ``n_tau_eff`` is provided): require
        ``n_row * n_col <= max(16, 2 * n_tau_eff)`` and
        ``(1 + n_col) <= max(4, 2 * n_tau_eff)`` so huge-atom / low-tau runs
        fall back to ``"face"`` SUMMA instead of hundreds of tiny sub-tiles.

    For each candidate with uniform ceiling estimates
    ``(s_mu, s_nu) = (ceil(local_rows / n_row), ceil(local_cols / n_col))``:
      1. Require ``need_bytes_fn(s_mu, s_nu) <= target`` (trying optional tighter
         ``headroom_target_bytes`` first to stay well below near-budget cliffs,
         then falling back to ``safety * room_bytes`` if no grid fits the tighter cap).
      2. If ``build_fn`` is provided, build the orbit-aligned grid
         ``cand = build_fn(n_row, n_col)`` (skipping ``None``) and verify
         ``verify_need_fn(cand) <= verify_cap`` (if provided) before returning ``cand``.
      3. If ``build_fn`` is ``None`` (analytical route), return
         ``(n_row, n_col, s_mu, s_nu)``.

    Returns ``None`` if ``room_bytes <= 0`` or no candidate fits.
    """
    room = float(room_bytes)
    if room <= 0.0:
        return None
    L_r = max(1, int(local_rows))
    L_c = max(1, int(local_cols))
    ns_i = max(1, int(ns))
    min_w = max(0, int(min_subtile_width))
    enforce_min_r = (min_w > 0) and (L_r * ns_i >= min_w)
    enforce_min_c = (min_w > 0) and (L_c * ns_i >= min_w)
    nt_eff = None if n_tau_eff is None else max(1, int(n_tau_eff))
    max_area = None if nt_eff is None else max(16, 2 * nt_eff)
    max_c_summa = None if nt_eff is None else max(4, 2 * nt_eff)

    cap = max(1, int(max_slabs))
    max_r = min(cap, L_r if max_row_slabs is None else min(L_r, max(1, int(max_row_slabs))))
    max_c = min(cap, L_c if max_col_slabs is None else min(L_c, max(1, int(max_col_slabs))))
    base_target = float(safety) * room
    candidates = sorted(
        (n_row * n_col, abs(n_row - n_col), n_col, n_row)
        for n_row in range(1, max_r + 1)
        for n_col in range(1, max_c + 1)
        if not (n_row == 1 and n_col == 1)
    )
    passes: list[tuple[float, float, int | None]] = []
    if headroom_target_bytes is not None:
        ht = float(headroom_target_bytes)
        if 0.0 < ht < base_target:
            if ht >= 0.70 * base_target:
                # Comfortable regime (F <= 57% B): cap Pass 1 at 8 (or 16 for nt_eff >= 32)
                # slabs so comfortable runs never over-shatter.
                ht_max_area: int | None = 16 if (nt_eff is not None and nt_eff >= 32) else 8
                passes.append((ht, min(room, ht), ht_max_area))
            else:
                # High-resident regime (F > 57% B): probe Pass 2's minimal fitting area
                # base_min_area at base_target and bound Pass 1 to max(16, min(96, 4 * base_min_area)).
                # Keeps MoS2 8x8 86.9k (F=70% B) safely <= 84% B without exploding to 420-700 slabs
                # as F approaches 80-83% B.
                if on_pass_target is not None:
                    on_pass_target(base_target)
                base_min_area: int | None = None
                for area, _diff, n_col, n_row in candidates:
                    if max_area is not None and area > max_area:
                        break
                    if max_c_summa is not None and (1 + n_col) > max_c_summa:
                        continue
                    s_mu = max(1, int(math.ceil(L_r / n_row)))
                    s_nu = max(1, int(math.ceil(L_c / n_col)))
                    if (enforce_min_r and s_mu * ns_i < min_w) or (enforce_min_c and s_nu * ns_i < min_w):
                        continue
                    if float(need_bytes_fn(s_mu, s_nu)) <= base_target:
                        base_min_area = int(area)
                        break
                if base_min_area is not None:
                    ht_max_area = max(16, min(96, 4 * base_min_area))
                    passes.append((ht, min(room, ht), ht_max_area))
    passes.append((base_target, room, None))

    def _refine_balanced(cand, target: float, verify_cap: float, pass_max_area: int | None):
        c_nr = getattr(cand, "n_row_slabs", None)
        c_nc = getattr(cand, "n_col_slabs", None)
        if c_nr is None or c_nc is None or int(c_nr) <= int(c_nc):
            return cand
        area = int(c_nr) * int(c_nc)
        if pass_max_area is not None and area > pass_max_area:
            return cand
        bal_pairs = sorted(
            ((b_r - b_c, b_c, b_r)
             for b_c in range(int(c_nc) + 1, max_c + 1)
             if area % b_c == 0
             for b_r in (area // b_c,)
             if b_c <= b_r <= max_r and (b_r - b_c) < (int(c_nr) - int(c_nc))),
        )
        for _, b_c, b_r in bal_pairs:
            if max_area is not None and (b_r * b_c > max_area or (1 + b_c) > max_c_summa):
                continue
            est_sm = max(1, int(math.ceil(L_r / b_r)))
            est_sn = max(1, int(math.ceil(L_c / b_c)))
            if (enforce_min_r and est_sm * ns_i < min_w) or (enforce_min_c and est_sn * ns_i < min_w):
                continue
            if float(need_bytes_fn(est_sm, est_sn)) > target:
                continue
            alt = build_fn(b_r, b_c)
            if alt is None:
                continue
            a_sr = getattr(alt, "S_rows", None)
            a_sc = getattr(alt, "S_cols", None)
            if a_sr is not None and enforce_min_r and int(a_sr) * ns_i < min_w:
                continue
            if a_sc is not None and enforce_min_c and int(a_sc) * ns_i < min_w:
                continue
            if verify_need_fn is not None and float(verify_need_fn(alt)) > verify_cap:
                continue
            return alt
        return cand

    lb_per_area = max(0.0, float(cost_lb_per_area))
    unit_lb = lb_per_area if lb_per_area > 0.0 else 1.0
    for target, verify_cap, pass_max_area in passes:
        if on_pass_target is not None:
            on_pass_target(target)
        best_val = None
        best_key = None
        eff_max_area = pass_max_area
        ext_cap = None if pass_max_area is None else min(96, int(pass_max_area) + 4)
        for area, diff, n_col, n_row in candidates:
            if eff_max_area is not None and area > eff_max_area:
                # Avoid a tiny-R cliff trap right at pass_max_area: if the best Pass-1
                # candidate still has a high per-area penalty (> 3 * unit_lb, e.g. W_max >= 10),
                # allow stepping slightly further (capped at min(96, pass_max_area + 4)).
                if (
                    cost_fn is not None
                    and best_key is not None
                    and ext_cap is not None
                    and eff_max_area < ext_cap
                    and best_key[0] > 3.0 * float(best_key[1]) * unit_lb
                ):
                    eff_max_area = min(ext_cap, max(eff_max_area, int(best_key[1]) + 4))
                if area > eff_max_area:
                    break
            if max_area is not None and area > max_area:
                break
            if max_c_summa is not None and (1 + n_col) > max_c_summa:
                continue
            if (
                cost_fn is not None
                and best_key is not None
                and lb_per_area > 0.0
                and float(area) * lb_per_area >= best_key[0]
            ):
                break
            s_mu = max(1, int(math.ceil(L_r / n_row)))
            s_nu = max(1, int(math.ceil(L_c / n_col)))
            if (enforce_min_r and s_mu * ns_i < min_w) or (enforce_min_c and s_nu * ns_i < min_w):
                continue
            if float(need_bytes_fn(s_mu, s_nu)) > target:
                continue
            if build_fn is None:
                val = (n_row, n_col, s_mu, s_nu)
                if cost_fn is None:
                    return val
                c_val = float(cost_fn(n_row, n_col, s_mu, s_nu, None))
                cand_key = (c_val, area, diff, n_col, n_row)
                if best_key is None or cand_key < best_key:
                    best_key = cand_key
                    best_val = val
                continue
            cand = build_fn(n_row, n_col)
            if cand is None:
                continue
            c_sr = getattr(cand, "S_rows", None)
            c_sc = getattr(cand, "S_cols", None)
            if c_sr is not None and enforce_min_r and int(c_sr) * ns_i < min_w:
                continue
            if c_sc is not None and enforce_min_c and int(c_sc) * ns_i < min_w:
                continue
            if verify_need_fn is not None and float(verify_need_fn(cand)) > verify_cap:
                continue
            if cost_fn is None:
                return _refine_balanced(cand, target, verify_cap, pass_max_area)
            c_val = float(cost_fn(n_row, n_col, s_mu, s_nu, cand))
            cand_key = (c_val, area, diff, n_col, n_row)
            if best_key is None or cand_key < best_key:
                best_key = cand_key
                best_val = cand
        if best_val is not None:
            return best_val
    return None


def select_finest_subtile_grid(
    local_rows: int,
    local_cols: int,
    *,
    max_slabs: int = 32,
    max_row_slabs: int | None = None,
    max_col_slabs: int | None = None,
    row_cuts=None,
    col_cuts=None,
    ns: int = 1,
    min_subtile_width: int = 128,
    build_fn=None,
):
    """Select the finest valid 2D ``(n_row, n_col)`` sub-tile grid when room is exhausted.

    Shared fallback for :func:`gw.chi0_kernels.choose_chi_subtile_2d` and
    :func:`gw.ppm_tau_kernel.choose_sigma_subtile_plan` (both ``analytical=True``
    and ``analytical=False``) so ``room <= 0`` (or an unachievable budget on a
    mandatory sub-tile route) never disables 2D sub-tiling into a full ``1x1``
    face OOM.

    When ``build_fn`` is ``None`` (analytical route), returns
    ``(n_row, n_col, s_mu, s_nu)`` matching :func:`select_subtile_2d_grid`.
    When ``build_fn`` is provided, tries ``build_fn(n_row, n_col)`` in descending
    area order (breaking ties toward balanced grids) and returns the first
    non-``None`` orbit-aligned grid.  Returns ``None`` when neither axis can split.
    """
    L_r = max(1, int(local_rows))
    L_c = max(1, int(local_cols))
    cap = max(1, int(max_slabs))
    r_caps = [cap, L_r]
    c_caps = [cap, L_c]
    if max_row_slabs is not None:
        r_caps.append(max(1, int(max_row_slabs)))
    if max_col_slabs is not None:
        c_caps.append(max(1, int(max_col_slabs)))
    if row_cuts is not None:
        r_caps.append(len(row_cuts) + 1)
    if col_cuts is not None:
        c_caps.append(len(col_cuts) + 1)
    max_r = min(r_caps)
    max_c = min(c_caps)
    if max_r <= 1 and max_c <= 1:
        return None
    ns_i = max(1, int(ns))
    min_w = max(0, int(min_subtile_width))
    lim_r = min(max_r, max(1, (L_r * ns_i) // min_w)) if (min_w > 0 and L_r * ns_i >= min_w) else max_r
    lim_c = min(max_c, max(1, (L_c * ns_i) // min_w)) if (min_w > 0 and L_c * ns_i >= min_w) else max_c
    if lim_r <= 1 and lim_c <= 1:
        lim_r, lim_c = max_r, max_c
    finest_pairs = sorted(
        ((nr * nc, -abs(nr - nc), nr, nc)
         for nr in range(1, lim_r + 1)
         for nc in range(1, lim_c + 1)
         if not (nr == 1 and nc == 1)),
        reverse=True,
    )
    if not finest_pairs:
        return None
    if build_fn is None:
        _area, _neg_diff, nr, nc = finest_pairs[0]
        return (nr, nc, max(1, int(math.ceil(L_r / nr))), max(1, int(math.ceil(L_c / nc))))
    for _area, _neg_diff, nr, nc in finest_pairs:
        cand = build_fn(nr, nc)
        if cand is not None:
            return cand
    return None


def prepare_subtile_2d_gather_programs(
    wfns,
    mesh_xy,
    *,
    S_rows: int,
    S_cols: int,
    ns: int,
    proj_nb: int,
    proj_logical: int,
    shared_proj_ok: bool = True,
    pad_single_face_fn,
    pad_two_face_fn,
):
    """Build ``(shared_proj, col_gather, row_gather, proj_xr_src, proj_yn_src, owned_srcs)``.

    Single source of truth for 2D ``(μ_b, ν_c)`` sub-tile projection gather setup,
    shared by dynamic Sigma (``gw.mpa.sigma``) and static COHSEX/Sigma_x
    (``gw.cohsex_sigma``).  Safely handles ``wfns.green_parent is None`` (falling
    back to direct faces on ``wfns`` or raising a clear ``ValueError``) and
    tracks newly allocated projection sources without aliasing canonical faces.
    """
    from .sigma_dispatch import _shares_buffer

    carrier = getattr(wfns, "green_parent", None)
    src = carrier if carrier is not None else wfns
    in_layout = str(getattr(wfns, "layout", "face") or "face")
    shared_proj = bool(
        shared_proj_ok
        and carrier is not None
        and getattr(carrier, "green_left", None) is None
        and getattr(carrier, "green_right", None) is None
    )
    if shared_proj:
        col_gather = gather_col_slab_program(
            mesh_xy, int(S_cols), int(ns), has_proj=True,
            proj_nb=int(proj_nb), proj_logical=int(proj_logical),
            input_layout=in_layout,
        )
        row_gather = gather_row_slab_program(
            mesh_xy, int(S_rows), int(ns), has_proj=True,
            proj_nb=int(proj_nb), proj_logical=int(proj_logical),
            input_layout=in_layout,
        )
        return True, col_gather, row_gather, None, None, ()

    psi_nmu = getattr(src, "psi_nmu", None)
    psi_mun = getattr(src, "psi_mun", None)
    if psi_nmu is None:
        raise ValueError(
            "prepare_subtile_2d_gather_programs: wfns.green_parent (and wfns) carries no psi_nmu face"
        )
    proj_xr_src = proj_yn_src = None
    try:
        if psi_mun is None:
            proj_xr_src, proj_yn_src = pad_single_face_fn(psi_nmu, in_layout)
            p_kind_r = "face_nmu" if in_layout == "face" else "axis"
            p_kind_c = "axis" if in_layout == "axis" else "yn"
            if in_layout == "axis":
                prev_xr = proj_xr_src
                proj_xr_src = nmu_to_mun_face(
                    prev_xr, mesh_xy, input_layout="axis",
                ).transpose(0, 3, 1, 2)
                if (
                    isinstance(prev_xr, jax.Array)
                    and not prev_xr.is_deleted()
                    and not _shares_buffer(prev_xr, proj_xr_src, proj_yn_src, psi_mun, psi_nmu)
                ):
                    prev_xr.delete()
        else:
            proj_xr_src, proj_yn_src = pad_two_face_fn(psi_mun, psi_nmu, in_layout)
            p_kind_r = "axis" if in_layout == "axis" else "xr"
            p_kind_c = "axis" if in_layout == "axis" else "yn"
        col_gather = gather_col_slab_program(
            mesh_xy, int(S_cols), int(ns), has_proj=True,
            proj_nb=None, input_layout=in_layout, proj_sharding_kind=p_kind_c,
        )
        row_gather = gather_row_slab_program(
            mesh_xy, int(S_rows), int(ns), has_proj=True,
            proj_nb=None, input_layout=in_layout, proj_sharding_kind=p_kind_r,
        )
    except BaseException:
        for arr in (proj_xr_src, proj_yn_src):
            if (
                isinstance(arr, jax.Array)
                and not arr.is_deleted()
                and not _shares_buffer(arr, psi_mun, psi_nmu)
            ):
                arr.delete()
        raise
    owned = tuple(
        arr for arr in (proj_xr_src, proj_yn_src)
        if isinstance(arr, jax.Array) and not _shares_buffer(arr, psi_mun, psi_nmu)
    )
    return False, col_gather, row_gather, proj_xr_src, proj_yn_src, owned


def run_chi_subtile_2d_axis(
    psi_mun,
    psi_nmu,
    grid: SubTile2DGrid,
    *,
    mesh_xy,
    ns: int,
    on_tile_fn,
    input_layout: str = "face",
    compile_only: bool = False,
    on_compile_only_fn=None,
):
    """Shared Col-Outer ``c`` / Row-Inner ``b`` 2D ``(μ_b, ν_c)`` sub-tile ``"axis"`` χ₀ driver.

    Used by BOTH GN-PPM minimax χ₀ (``gw.w_isdf._run_minimax_chi``) AND
    Tangential direct-stream χ₀ (``gw.response_bank.integrate_response_group``).
    Gathers each column slab ``psi_right_c`` ONCE per outer column slab ``c``
    via :func:`gather_col_slab_program` (``1.00×`` inter-node traffic for
    ``psi_right``) and each row slab ``psi_left_b`` via
    :func:`gather_row_slab_program` (supporting both 2× ``(psi_mun, psi_nmu)``
    and 1× ``psi_nmu`` carriers natively), invoking ``on_tile_fn`` for every
    ``(c_idx, b_idx)`` tile and deterministically freeing every slab and
    schedule device buffer in ``finally`` blocks.
    """
    from common.collectives import device_put_process_local, device_put_process_local_cached

    col_gather = gather_col_slab_program(
        mesh_xy, grid.S_cols, int(ns), has_proj=False, input_layout=str(input_layout),
    )
    row_gather = gather_row_slab_program(
        mesh_xy, grid.S_rows, int(ns), has_proj=False, input_layout=str(input_layout),
    )
    rep0 = NamedSharding(mesh_xy, P())
    rep1 = NamedSharding(mesh_xy, P(None))
    rep2 = NamedSharding(mesh_xy, P(None, None))

    if compile_only:
        cs0 = device_put_process_local_cached(np.int32(grid.col_starts[0]), rep0)
        rs0 = device_put_process_local_cached(np.int32(grid.row_starts[0]), rep0)
        col_c = col_gather.lower(psi_nmu, cs0).compile()
        row_c = row_gather.lower(psi_mun, rs0).compile()
        out_c_abs = jax.ShapeDtypeStruct(
            col_c.out_info.shape, col_c.out_info.dtype,
            sharding=NamedSharding(mesh_xy, P(None, None, "y")),
        )
        out_r_abs = jax.ShapeDtypeStruct(
            row_c.out_info.shape, row_c.out_info.dtype,
            sharding=NamedSharding(mesh_xy, GREEN_ROWS_SPEC),
        )
        rw0 = device_put_process_local(grid.row_windows[0], rep2)
        clo0, chi0_c = grid.col_spans[0]
        cspec0 = device_put_process_local(
            np.asarray([grid.col_starts[0], clo0, chi0_c], dtype=np.int32), rep1,
        )
        try:
            if on_compile_only_fn is not None:
                on_compile_only_fn(out_r_abs, out_c_abs, rw0, cspec0)
        finally:
            for _tmp in (rw0, cspec0):
                if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                    _tmp.delete()
        return None

    for c_idx in range(grid.n_col_slabs):
        cs = int(grid.col_starts[c_idx])
        clo, chi_c = (int(v) for v in grid.col_spans[c_idx])
        cs_d = device_put_process_local_cached(np.int32(cs), rep0)
        clo_d = device_put_process_local_cached(np.int32(clo), rep0)
        chi_d = device_put_process_local_cached(np.int32(chi_c), rep0)
        cspec_d = None
        psi_right_c = None
        try:
            cspec_d = device_put_process_local(
                np.asarray([cs, clo, chi_c], dtype=np.int32), rep1,
            )
            psi_right_c = col_gather(psi_nmu, cs_d)
            for b_idx in range(grid.n_row_slabs):
                rs = int(grid.row_starts[b_idx])
                rlo, rhi = (int(v) for v in grid.row_spans[b_idx])
                rs_d = device_put_process_local_cached(np.int32(rs), rep0)
                rlo_d = device_put_process_local_cached(np.int32(rlo), rep0)
                rhi_d = device_put_process_local_cached(np.int32(rhi), rep0)
                rw_d = None
                psi_left_b = None
                try:
                    rw_d = device_put_process_local(grid.row_windows[b_idx], rep2)
                    psi_left_b = row_gather(psi_mun, rs_d)
                    on_tile_fn(
                        c_idx, b_idx, psi_left_b, psi_right_c, rw_d, cspec_d,
                        rs=rs, rlo=rlo, rhi=rhi, cs=cs, clo=clo, chi_c=chi_c,
                        rs_d=rs_d, rlo_d=rlo_d, rhi_d=rhi_d,
                        cs_d=cs_d, clo_d=clo_d, chi_d=chi_d,
                    )
                finally:
                    if isinstance(psi_left_b, jax.Array) and not psi_left_b.is_deleted():
                        psi_left_b.delete()
                    if isinstance(rw_d, jax.Array) and not rw_d.is_deleted():
                        rw_d.delete()
                del psi_left_b, rw_d
        finally:
            if isinstance(psi_right_c, jax.Array) and not psi_right_c.is_deleted():
                psi_right_c.delete()
            if isinstance(cspec_d, jax.Array) and not cspec_d.is_deleted():
                cspec_d.delete()
        del psi_right_c, cspec_d
    return None
