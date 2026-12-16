"""V_q orchestrator for the G-flat ζ on-disk format.

This is the post-G-flat rewrite of the V_q hot loop.  It replaced the
old r-space tile driver (``gw/v_q_tile.py``, deleted 2026-07-02) when
the on-disk ζ is in WFN.h5-style per-q sphere layout — most of the old
complexity (Case A/B chooser, ``μ × ν`` tiling, in-kernel FFT, shared
sphere conversion) goes away because:

* ``ζ̃`` already lives on the per-q sphere on disk (no FFT here).
* The contract chunks over **G** (a fixed-cost reduction axis), not μ
  / ν — one G-chunk is a small GEMM, and the V[μ,ν] output is the
  whole problem at once.
* One q-TILE per kernel launch: a ``lax.scan`` over the tile's q, and
  inside it a scan over G panels that gathers one ``(μ, g_chunk)`` panel
  per operand per step (SUMMA-style), so no rank ever holds a whole
  ``(μ, n_G)`` face on fewer than all P ranks.

I/O is synchronous q-tiles: every q whose ζ̃ fits the V_q budget is read
in one collective call (all of them whenever they fit — the whole-slab
read), contracted, and only then is the next tile read.  Overlapping a
PHDF5 read with the kernel's NCCL collectives deadlocked historically;
see the tile loop in :func:`_compute_V_q_g_flat_tiles`.

Math:

    V_q[μ, ν] = Σ_G  conj(ζ̃_{q,μ}(G)) · v(q+G) · ζ̃_{q,ν}(G)
    g0_μ(q)   = ζ̃_{q,μ}(G=0)               # = ζ̃[μ, 0] by sphere convention

The tile builder retains q parents; the scalar consumer unfolds ``V_q``.
The one-leg literal-``G=0`` coefficient unfolds after the tile loop.  The latter must inspect
the parent G table: a star operation can map a nonzero parent G onto the
full-zone literal G=0.  The V_q output sharding ``P(None, 'x', 'y')`` matches.
"""
from __future__ import annotations

from functools import lru_cache, partial
import math
from typing import TYPE_CHECKING

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from common.log import get_logger

log = get_logger(__name__)



if TYPE_CHECKING:                       # pragma: no cover — typing only
    # The PUBLIC API, top-level name only.  No ``ensure_on_path()`` bootstrap is
    # needed here and none is added: this import never executes (the
    # module has ``from __future__ import annotations``, so the annotation
    # it feeds is a string), and a runtime path edit smuggled into a
    # typing-only block is how a "type-checking import" stops being one.
    from file_io.restart_bundle import (open_zeta as ZetaLoader)


# ---------------------------------------------------------------------------
# Inner kernel: one q-tile of ζ (q, μ, G) + v (q, G) → V_q (μ, μ) at P('x','y')
# ---------------------------------------------------------------------------

_Q_TILE_KERNEL_CACHE: dict = {}


def _active_v_chunks(v_arr: np.ndarray, ngkmax: int, g_chunk: int) -> tuple[int, ...] | None:
    """Return active G-chunk indices where ``v_arr[:, g0:g1]`` has any nonzero weight, or ``None`` if all are active."""
    n_chunks = -(-int(ngkmax) // int(g_chunk))
    active = []
    for i in range(n_chunks):
        g0 = i * int(g_chunk)
        g1 = min(int(ngkmax), g0 + int(g_chunk))
        if np.any(v_arr[:, g0:g1]):
            active.append(i)
    if len(active) == n_chunks:
        return None
    return tuple(active)


def _make_q_tile_kernel(mesh_xy: Mesh, n_rmu_L: int, n_rmu_R: int,
                        ngkmax: int, g_chunk: int, q_tile: int,
                        *, write_g0: bool, same_zeta: bool,
                        active_chunks: tuple[int, ...] | None = None):
    """Compile-once kernel: contract one q-tile into the (V_acc, g0_acc) buffers.

    Single signature handles both:
      * Charge / diagonal bispinor tiles: ``same_zeta=True``; caller
        passes ``zeta_R_tile is zeta_L_tile`` and the kernel reshards one
        buffer for the two operands of the GEMM.
      * Bispinor off-diagonal tiles: ``same_zeta=False``; caller passes
        two separate slabs (potentially different ``n_rmu_*``).

    Returns ``fn(V_acc, g0_acc, zeta_L_tile, zeta_R_tile, v_tile, q0)
              -> (V_new, g0_new)`` where the tiles are the ``q_tile`` rows
    starting at global q index ``q0``.  Donates the two accumulators so the
    per-q update is in place.

    SUMMA-STYLE PANELS.  ζ_q arrives μ-sharded over every rank,
    ``P(('x','y'), None)``, and stays that way for the whole contraction.
    Each G-chunk step gathers ONE panel per operand — L onto 'x', R onto 'y'
    — multiplies it into the local ``(μ_L/p_x, μ_R/p_y)`` block and drops
    it.  Per rank that is ``ζ_q/P + (n_μL/p_x + n_μR/p_y)·g_chunk`` live
    instead of the ``ζ_q/p_x + ζ_q/p_y`` face gathers this replaced, which
    were O(1/√P) and one 16·μ·n_G/p_x payload per collective.  Total bytes
    moved are unchanged: every G column still reaches each rank once.  The
    G scan runs in ``shard_map`` with the two panel all-gathers written in
    its body; see ``_panel_contract`` for why that is structural.

    THE q LOOP IS A ``lax.scan`` INSIDE THE KERNEL.  The ζ slices are taken
    off the traced tile index, so the caller hands in whole tile slabs and
    no per-q eager slice, per-q dispatch or per-q host sync exists.  The
    donated (V_acc, g0_acc) chain is the scan carry; its dynamic-update-
    slice is in place.  The tile slabs, which every iteration reads, are
    deliberately NOT donated.

    A G tail that ``g_chunk`` does not divide is handled by clamping the last
    chunk's start to ``ngkmax - g_chunk`` and zeroing the weight of the
    columns an earlier chunk already counted, so any ``g_chunk <= ngkmax``
    is exact.  When it divides, the mask is all-true and every GEMM is the
    one the whole-face kernel ran, bit for bit.
    """
    key = (id(mesh_xy), int(n_rmu_L), int(n_rmu_R), int(ngkmax),
           int(g_chunk), int(q_tile), bool(write_g0), bool(same_zeta),
           active_chunks)
    hit = _Q_TILE_KERNEL_CACHE.get(key)
    if hit is not None:
        return hit

    from jax import shard_map
    from lxkit import mark_varying

    face_sh = NamedSharding(mesh_xy, P(('x', 'y'), None))
    # The R face in ('y','x') block order: then each 'y' block of μ_R is the
    # tiled all-gather over 'x' of one contiguous run of local blocks, just as
    # each 'x' block of μ_L is the all-gather over 'y' in ('x','y') order.
    # Reaching it is one collective-permute of the ζ_q/P face (the whole-face
    # kernel did the same permute).
    face_yx_sh = NamedSharding(mesh_xy, P(('y', 'x'), None))
    V_sh = NamedSharding(mesh_xy, P(None, 'x', 'y'))
    g0_sh = NamedSharding(mesh_xy, P(None, 'x'))
    g0_block_sh = NamedSharding(mesh_xy, P('x'))
    v_sh = NamedSharding(mesh_xy, P(None))
    # The two slabs arrive exactly as ``ZetaLoader.read_zeta_G_slab``
    # returns them — q replicated, μ over ('x','y') — and the v(q+G) rows
    # replicated by ``device_put_process_local``.  The entry sharding is
    # stated rather than inherited: it keeps the per-q slice on the one
    # (μ, G) face instead of on the whole (q_tile, μ, ngkmax) tensor.
    zeta_all_sh = NamedSharding(mesh_xy, P(None, ('x', 'y'), None))
    v_all_sh = NamedSharding(mesh_xy, P(None, None))

    n_chunks = -(-int(ngkmax) // int(g_chunk))
    last_start = int(ngkmax) - int(g_chunk)
    p_x, p_y = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])

    def _panel_contract(face_L, face_R, v_q):
        """Per rank: V_q[μ_L/p_x, μ_R/p_y] from one G panel per scan step.

        The panel all-gathers are written inside the scan body, in manual
        (``shard_map``) mode, so no partitioner can hoist them to a whole-face
        gather ahead of the loop — which is exactly what the same loop
        written with ``with_sharding_constraint`` compiled to (measured in the
        CPU 2x2 HLO and as 1.4 s/q on VI3 P16, 2026-09-23).
        """
        col = jnp.arange(g_chunk, dtype=jnp.int32)
        V0 = mark_varying(jnp.zeros((n_rmu_L // p_x, n_rmu_R // p_y),
                                    dtype=face_L.dtype), ('x', 'y'))

        # V[μ,ν] += conj(L_panel) · v · R_panelᵀ, one G panel per step.
        def _g_chunk_body(V_carry, i):
            done = i * g_chunk
            start = jnp.minimum(done, last_start)
            L_panel = jax.lax.all_gather(
                jax.lax.dynamic_slice_in_dim(face_L, start, g_chunk, axis=1),
                'y', axis=0, tiled=True)                # (n_rmu_L/p_x, g_chunk)
            R_panel = jax.lax.all_gather(
                jax.lax.dynamic_slice_in_dim(face_R, start, g_chunk, axis=1),
                'x', axis=0, tiled=True)                # (n_rmu_R/p_y, g_chunk)
            v_chunk = jax.lax.dynamic_slice_in_dim(
                v_q, start, g_chunk, axis=0)            # (g_chunk,)
            v_chunk = jnp.where(start + col >= done, v_chunk,
                                jnp.zeros_like(v_chunk))
            L_w = jnp.conj(L_panel) * v_chunk[None, :]
            return V_carry + L_w @ R_panel.T, None

        if active_chunks is not None and len(active_chunks) == 0:
            return V0
        chunk_sched = (
            jnp.arange(n_chunks, dtype=jnp.int32)
            if active_chunks is None
            else jnp.asarray(active_chunks, dtype=jnp.int32)
        )
        V_blk, _ = jax.lax.scan(
            _g_chunk_body, V0, chunk_sched,
            unroll=1)
        return V_blk

    panel_contract = shard_map(
        _panel_contract, mesh=mesh_xy,
        in_specs=(P(('x', 'y'), None), P(('y', 'x'), None), P(None)),
        out_specs=P('x', 'y'))

    @partial(jax.jit, donate_argnums=(0, 1))
    def fn(V_acc, g0_acc, zeta_L_tile, zeta_R_tile, v_tile, q0):
        q0_32 = q0.astype(jnp.int32)
        zero32 = jnp.int32(0)

        zeta_L_tile = jax.lax.with_sharding_constraint(zeta_L_tile, zeta_all_sh)
        zeta_R_src = zeta_L_tile if same_zeta else (
            jax.lax.with_sharding_constraint(zeta_R_tile, zeta_all_sh))
        v_tile = jax.lax.with_sharding_constraint(v_tile, v_all_sh)

        def _one_q(carry, j):
            V_acc, g0_acc = carry
            # Drop the size-1 q axis FIRST, then work on the real (μ, G)
            # tensor.  Staging through P(('x','y'), None) on the (1, μ, G)
            # slice — sharding the size-1 q axis — is what XLA cannot
            # reshard to a μ-sharded layout; it fell back to a full
            # replicate-then-repartition ("[SPMD] Involuntary full
            # rematerialization" on the V_q g-flat tensor).  THIS ORDER IS
            # THE POINT — do not fold the [0] into a sharding constraint.
            #
            # ONE ``[0]`` PER SLAB, BOUND TO A NAME (shared by both operands
            # when same_zeta), then an ``optimization_barrier`` on the
            # (μ, ngkmax) face.  The (1, μ, G) slice has a degenerate leading
            # axis, so XLA may prefer a ``{2,0,1}`` minor-to-major for it — a
            # different physical layout for the slab it is sliced from — and
            # answers by copying the WHOLE slab parameter into that layout
            # once per call (measured on the whole-slab kernel: two
            # ``c128[n_q,μ/p,ngkmax] copy`` ops distinct-ζ, one shared-ζ).
            # The barrier is a scheduling fence, not an op.
            face_L = jax.lax.optimization_barrier(
                jax.lax.dynamic_slice_in_dim(zeta_L_tile, j, 1, axis=0)[0])
            face_R = (face_L if same_zeta
                      else jax.lax.optimization_barrier(
                          jax.lax.dynamic_slice_in_dim(
                              zeta_R_src, j, 1, axis=0)[0]))
            face_L = jax.lax.with_sharding_constraint(face_L, face_sh)
            face_R = jax.lax.with_sharding_constraint(face_R, face_yx_sh)
            v_q = jax.lax.with_sharding_constraint(
                jax.lax.dynamic_slice_in_dim(v_tile, j, 1, axis=0)[0], v_sh)

            V_q = panel_contract(face_L, face_R, v_q)   # (μ_L, μ_R) P('x','y')

            q_32 = q0_32 + j
            V_acc = jax.lax.dynamic_update_slice(
                V_acc, V_q[None, :, :], (q_32, zero32, zero32))
            V_acc = jax.lax.with_sharding_constraint(V_acc, V_sh)
            if write_g0:
                g0_q = jax.lax.with_sharding_constraint(
                    face_L[:, 0], g0_block_sh)          # (n_rmu_L/p_x,)
                g0_acc = jax.lax.dynamic_update_slice(
                    g0_acc, g0_q[None, :], (q_32, zero32))
                g0_acc = jax.lax.with_sharding_constraint(g0_acc, g0_sh)
            return (V_acc, g0_acc), None

        q_sched = jax.lax.optimization_barrier(jnp.arange(q_tile, dtype=jnp.int32))
        (V_new, g0_new), _ = jax.lax.scan(
            _one_q, (V_acc, g0_acc), q_sched, unroll=1)
        return V_new, g0_new

    _Q_TILE_KERNEL_CACHE[key] = fn
    return fn


# ---------------------------------------------------------------------------
# Small shared helpers (used by both the charge wrapper and the bispinor
# tile loop in gw.v_q_bispinor)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _gflat_gram_program(mesh_xy, n_mu, n_g, n_logical, n_out, g_chunk):
    """The producer's one-q Coulomb Gram, including new carries and padding."""
    z_sh = NamedSharding(mesh_xy, P(None, ('x', 'y'), None))
    v_sh = NamedSharding(mesh_xy, P())
    face = NamedSharding(mesh_xy, P(None, 'x', 'y'))
    g0_sh = NamedSharding(mesh_xy, P(None, 'x'))
    out_sh = NamedSharding(mesh_xy, P('x', 'y'))
    kernel = _make_q_tile_kernel(mesh_xy, n_mu, n_mu, n_g, g_chunk, 1,
                                 write_g0=False, same_zeta=True)

    @partial(jax.jit, in_shardings=(z_sh, v_sh), out_shardings=out_sh)
    def gram(zeta, weights):
        # Mask at the padded input extent: slicing first to an odd logical
        # extent would destroy divisibility of the distributed mu axis.
        zeta = jnp.where(jnp.arange(n_mu)[None, :, None] < n_logical, zeta, 0)
        carry = jnp.zeros((1, n_mu, n_mu), jnp.complex128, device=face)
        g0 = jnp.zeros((1, n_mu), jnp.complex128, device=g0_sh)
        value, _ = kernel(carry, g0, zeta, zeta, weights[None, :], jnp.int32(0))
        value = value[0]
        # Both source and target are legal carriers. Never stage through
        # the potentially unshardable n_logical by n_logical matrix.
        if n_out < n_mu:
            value = value[:n_out, :n_out]
        elif n_out > n_mu:
            value = jnp.pad(value, ((0, n_out-n_mu), (0, n_out-n_mu)))
        return jax.lax.with_sharding_constraint(value, out_sh)
    return gram


def coulomb_gram_gflat(zeta_G, v, *, mesh_xy, n_mu_logical,
                       n_mu_out=None, g_chunk=None):
    """Contract the producer's Coulomb Gram directly to a distributed face.

    Parameters
    ----------
    zeta_G : jax.Array
        Complex128 ``(1, mu_pad, n_G)`` at ``P(None, ('x','y'), None)``.
        Padding rows are masked before contraction; the input is borrowed.
    v : array_like
        ``(n_G,)`` Coulomb weights in the producer's units. Every G column,
        including G=0, contributes; ``write_g0=False`` suppresses only the
        separate head-vector output, not its weighted Gram contribution.
    mesh_xy : jax.sharding.Mesh
        The existing two-axis process mesh.
    n_mu_logical : int
        Physical centroid count, no larger than either carrier.
    n_mu_out : int, optional
        Output carrier divisible by both mesh axes. Defaults to ``mu_pad``.
    g_chunk : int, optional
        The producer's existing G-panel width; by default its fixed-tile plan.

    Returns
    -------
    jax.Array
        Complex128 ``(n_mu_out, n_mu_out)`` at ``P('x','y')``. No zeta or
        Coulomb matrix is copied to a host. New carries, tail masking and
        carrier conversion are inside the executable priced before running.
    """
    from common.collectives import device_put_process_local
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes

    z_sh = NamedSharding(mesh_xy, P(None, ('x', 'y'), None))
    if (not isinstance(zeta_G, jax.Array) or zeta_G.ndim != 3
            or zeta_G.shape[0] != 1 or zeta_G.dtype != jnp.complex128
            or not zeta_G.sharding.is_equivalent_to(z_sh, 3)):
        raise ValueError('Coulomb Gram requires complex128 (1, mu_pad, n_G)')
    n_mu, n_g = map(int, zeta_G.shape[1:])
    logical = int(n_mu_logical)
    out = n_mu if n_mu_out is None else int(n_mu_out)
    px, py = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])
    if (n_g < 1 or n_mu % (px*py) or out % px or out % py
            or not 1 <= logical <= min(n_mu, out)):
        raise ValueError('Coulomb Gram logical/input/output extents do not fit the mesh')
    if np.shape(v) != (n_g,):
        raise ValueError('Coulomb weights must match the stored G sphere')
    device_budget_bytes()
    weights = device_put_process_local(
        np.asarray(v, dtype=np.complex128), NamedSharding(mesh_xy, P()))
    _, panel, _ = _plan_vq_tiles(n_q=1, n_rmu_L=n_mu, n_rmu_R=n_mu,
        ngkmax=n_g, same_zeta=True, n_sub=0, mesh_xy=mesh_xy,
        g_chunk=g_chunk, budget_bytes=None)
    program = _gflat_gram_program(mesh_xy, n_mu, n_g, logical, out, panel)
    executable = program.lower(zeta_G, weights).compile()
    # Carries are created inside gram, so the compiled figure includes them.
    # The panel GEMM is XLA-managed; there is no external native scratch here.
    needed = -agreed_chunk(-compiled_new_bytes(executable))
    memory.admit('Coulomb G-flat Gram', (('producer G panels', memory.priced(
        0, 'compiled producer G-flat Gram', spread=needed*int(mesh_xy.size),
        ranks=int(mesh_xy.size))),), memory.room(bucketed=False))
    return executable(zeta_G, weights)


def _resolve_ibz_q_list(*, sym, centroid_indices, kgrid, lattice,
                        context="V_q / W q-grid reduction",
                        return_resolution=False, mu_basis=None):
    """Pick IBZ q's via centroid orbit closure, fall back to full BZ.

    Returns ``(q_irr_kgrid_int, q_irr_frac, q_full_to_irr_idx,
    q_full_to_irr_sym, sym_perm, L_table, use_ibz)``.  With
    ``return_resolution=True``, the resolution carrying the closure verdict
    is appended.  When
    ``use_ibz`` is False the *_idx / *_sym / sym_perm / L_table fields
    are None; caller skips the post-loop unfold.

    ``L_table`` is the per-(sym, μ) integer real-space lattice wrap
    captured by ``centroid_source_map_and_wrap``; ``unfold_isdf_operator`` uses
    it
    to build the umklapp phase ``exp(2π i q · (L_μ − L_ν))``.

    THE CLOSURE DECISION IS NOT TAKEN HERE.  It is taken once, in
    ``symmetry_maps.resolve_qgrid_symmetry``, and announced once by
    ``gw.qgrid_symmetry.resolve_qgrid_symmetry_tables``; this function
    consumes the resolution and shapes it into the seven-tuple its three
    callers already read.

    THE ``verbose`` ARGUMENT IS GONE.  It gated exactly one thing — the
    line that said the fallback had happened — and ``gw/screening.py``
    passed ``verbose=False``, which is why the W Dyson solve could drop
    from ``n_q_ibz`` blocks to ``n_q_full`` without a word.  A knob whose
    only effect is to hide a degradation is not a verbosity knob.
    """
    nkx, nky, nkz = kgrid
    use_ibz = False
    q_irr_kgrid_int = None
    q_full_to_irr_idx = None
    q_full_to_irr_sym = None
    sym_perm = None
    L_table = None
    res = None
    if sym is not None and centroid_indices is not None:
        from .qgrid_symmetry import resolve_qgrid_symmetry_tables
        res = resolve_qgrid_symmetry_tables(
            sym=sym, centroid_indices=centroid_indices, lattice=lattice,
            context=context)
        if res.use_ibz:
            sym_perm, L_table = res.tables()
        if sym_perm is not None and mu_basis is not None:
            # In-memory consumers (W, χ) hold their operators in the run's
            # packed centroid order: conjugate the canonical tables into it.
            # The pad bake below is then a no-op (the packed extent is
            # already the complete-mesh carrier).  V is built from the
            # canonical ζ file and passes no basis.
            sym_perm, L_table = mu_basis.pack_tables(sym_perm, L_table)
        if sym_perm is not None:
            # Bake the μ pad into the tables ONCE at construction:
            # identity tail on the permutation (pad centroids map to
            # themselves), zero tail on the umklapp wrap (pad centroids
            # never wrap).  Consumers (``unfold_isdf_operator``,
            # ``unfold_isdf_one_leg``, gw_jax's W unfold) then
            # REQUIRE an exact extent match instead of each re-padding
            # per site — the too-small/too-large guards there replace a
            # silent ``promise_in_bounds`` OOB gather (the TRS-bug
            # failure shape) with a loud error.
            from runtime.padding import padded_mu_extent
            n_rmu_log = int(sym_perm.shape[-1])
            n_rmu_pad = (mu_basis.n_packed if mu_basis is not None else
                         padded_mu_extent(n_rmu_log, int(jax.device_count())))
            if n_rmu_pad > n_rmu_log:
                tail = np.broadcast_to(
                    np.arange(n_rmu_log, n_rmu_pad, dtype=sym_perm.dtype),
                    (sym_perm.shape[0], n_rmu_pad - n_rmu_log))
                tail = np.where(np.all(sym_perm == -1, axis=1)[:, None], -1, tail)
                sym_perm = np.concatenate([sym_perm, tail], axis=-1)
                L_table = np.concatenate(
                    [L_table,
                     np.zeros((L_table.shape[0], n_rmu_pad - n_rmu_log, 3),
                              dtype=L_table.dtype)], axis=1)
            q_irr_kgrid_int = sym.q_irr_kgrid_int
            q_full_to_irr_idx = sym.irr_idx_q
            q_full_to_irr_sym = sym.sym_idx_q
            use_ibz = True

    if not use_ibz:
        q_irr_kgrid_int = np.array(
            [(qx, qy, qz) for qx in range(nkx)
             for qy in range(nky) for qz in range(nkz)],
            dtype=np.int32)

    # The symmetry service owns BGW's strict half-grid tie convention.
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import bgw_integer_q_to_fractional
    q_irr_frac = bgw_integer_q_to_fractional(q_irr_kgrid_int, kgrid)
    result = (q_irr_kgrid_int, q_irr_frac,
              q_full_to_irr_idx, q_full_to_irr_sym,
              sym_perm, L_table, use_ibz)
    return (*result, res) if return_resolution else result


#: Upper bound on the automatic G panel width.  With the panel gathers inside
#: the G scan this is also the per-step collective width, so it is capped by
#: the collective payload bound as well (``_plan_vq_tiles``).
_VQ_G_CHUNK_TARGET = 4096


def vq_tile_bytes(*, n_q: int, n_rmu_L: int, n_rmu_R: int, ngkmax: int,
                  same_zeta: bool, n_sub: int, p_x: int, p_y: int,
                  g_chunk: int) -> dict:
    """Per-rank bytes of one V tile's contraction; the V_q memory model.

    complex128, ``P = p_x·p_y``, μ extents already mesh-padded::

        resident = V_acc 16·n_q·μ_L·μ_R/P + g0_acc 16·n_q·μ_L/p_x
                 + one-leg columns 16·n_q·μ_L·n_sub/P
        per_q    = ζ rows 16·(μ_L [+ μ_R])·n_G/P + v row 16·n_G (replicated)
        host_per_q = ζ rows 16·(μ_L [+ μ_R])·n_G/P  (phdf5 host read staging)
        work     = faces 16·(μ_L + μ_R [+ μ_R])·n_G/P  (the sliced face(s)
                   and the ('y','x') permute of the R face)
                 + V_q carry 2·16·μ_L·μ_R/P
                 + panels 16·g·(2·μ_L/p_x + μ_R/p_y)   (L, L·v, R)

    The single owner of these terms: ``_plan_vq_tiles`` sizes the run from
    them and ``gflat_memory_model`` prices its V_q stage E with them.
    """
    c = 16.0
    p_all = int(p_x) * int(p_y)
    rows = n_rmu_L + (0 if same_zeta else n_rmu_R)
    faces = n_rmu_L + n_rmu_R + (0 if same_zeta else n_rmu_R)
    panel_col = c * (2.0 * n_rmu_L / p_x + n_rmu_R / p_y)
    fixed = c * (faces * ngkmax / p_all + 2.0 * n_rmu_L * n_rmu_R / p_all)
    return dict(
        resident=c * (n_q * n_rmu_L * n_rmu_R / p_all + n_q * n_rmu_L / p_x
                      + n_q * n_rmu_L * n_sub / p_all),
        per_q=c * (rows * ngkmax / p_all + ngkmax),
        host_per_q=c * rows * ngkmax / p_all,
        fixed_work=fixed, panel_col=panel_col,
        work=fixed + panel_col * int(g_chunk))


def _plan_vq_tiles(*, n_q: int, n_rmu_L: int, n_rmu_R: int, ngkmax: int,
                   same_zeta: bool, n_sub: int, mesh_xy: Mesh,
                   g_chunk: int | None, budget_bytes: float,
                   host_budget_bytes: float = float('inf')):
    """Size the G panel and the ζ q-tile of one V tile from the V_q memory budget.

    One tile of :func:`_plan_vq_group`; returns ``(q_tile, g_chunk, priced)``.
    """
    rows = [n_rmu_L] if same_zeta else [n_rmu_L, n_rmu_R]
    return _plan_vq_group(
        [dict(n_rmu_L=n_rmu_L, n_rmu_R=n_rmu_R, same_zeta=same_zeta, n_sub=n_sub)],
        rows=rows, n_q=n_q, ngkmax=ngkmax, mesh_xy=mesh_xy, g_chunk=g_chunk,
        budget_bytes=budget_bytes, host_budget_bytes=host_budget_bytes)


def _plan_vq_group(tiles, *, rows, n_q: int, ngkmax: int, mesh_xy: Mesh,
                   g_chunk: int | None, budget_bytes: float | None,
                   host_budget_bytes: float = float('inf')):
    """Size the G panel and the ζ q-tile of V tiles contracted together.

    ``tiles`` holds each tile's ``n_rmu_L``/``n_rmu_R``/``same_zeta``/
    ``n_sub``; ``rows`` the padded μ of every DISTINCT ζ read per q-tile
    (each read once, whichever tiles use it).  Bytes are
    :func:`vq_tile_bytes`: the accumulators of every tile are resident, the
    ζ rows of every distinct loader and one v row per tile scale with the
    q-tile, and the faces/panels are those of the widest tile (the kernels
    run one after another).  ``g`` (0/None = auto) is the largest width
    ≤ ``_VQ_G_CHUNK_TARGET`` whose widest per-step panel all-gather fits
    ``LORRAX_COLLECTIVE_CHUNK_MB`` and whose panels take at most half of
    what one q leaves free; an explicit ``g_chunk`` (deck
    ``vq_g_chunk_size``) is used as given.  The q-tile is then every q that
    fits the device budget and whose read staging, ``host_per_q`` per q,
    fits ``host_budget_bytes`` (``host_bytes_per_process``) — all of them
    whenever they do, which is the whole-slab read — balanced so the last
    tile is not a sliver.  Every input is rank-invariant (the caller agrees
    the budget across processes), so every rank issues the same collective
    reads.

    ``budget_bytes = None`` (production) sizes from the fixed tile
    (``runtime.tiles``) instead of a budget: the panels take at most half a
    tile and the q-tile's scaling rows at most one tile; the accumulators are
    priced, not capped, and nothing refuses.

    Returns ``(q_tile, g_chunk, priced)``; with a budget, refuses when the
    accumulators plus one q do not fit, the only case no tile or panel choice
    can rescue.
    """
    from runtime.tiles import TILE_BYTES
    from common.collectives import _owner_gather_chunk_bytes

    p_x, p_y = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])
    c, p_all = 16.0, p_x * p_y
    shapes = [dict(n_q=n_q, ngkmax=ngkmax, p_x=p_x, p_y=p_y, **t) for t in tiles]
    b = [vq_tile_bytes(**sh, g_chunk=0) for sh in shapes]
    resident = sum(x['resident'] for x in b)
    host_per_q = c * sum(rows) * ngkmax / p_all
    per_q = host_per_q + c * len(tiles) * ngkmax
    if g_chunk:
        g = min(int(g_chunk), int(ngkmax))
        if g < 1:
            raise ValueError(f"vq_g_chunk_size must be positive; got {g_chunk}.")
    else:
        widest_row = c * max(max(t['n_rmu_L'] / p_x, t['n_rmu_R'] / p_y)
                             for t in tiles)
        g = min(int(ngkmax), _VQ_G_CHUNK_TARGET,
                max(1, int(_owner_gather_chunk_bytes() // widest_row)))
        free = (TILE_BYTES if budget_bytes is None else budget_bytes - resident - per_q
                - max(x['fixed_work'] for x in b))
        g = max(1, min(g, int(0.5 * free // max(x['panel_col'] for x in b))))
    work = max(vq_tile_bytes(**sh, g_chunk=g)['work'] for sh in shapes)
    q_fit = int(min(max(1, TILE_BYTES // per_q) if budget_bytes is None
                    else (budget_bytes - resident - work) // per_q,
                    host_budget_bytes // host_per_q, n_q))
    if q_fit < 1:
        # One q runs: the output accumulator beside one q's ζ face (device),
        # or one q's read staging (host), is over its budget.
        from lxkit import memory
        if host_per_q > host_budget_bytes:
            memory.admit("V_q host read staging (one q)",
                         memory.priced(host_per_q, "closed form"), host_budget_bytes,
                         device=False)
        else:
            memory.admit("V_q tile (one q)",
                         memory.priced(resident + work + per_q, "closed form"),
                         TILE_BYTES if budget_bytes is None else budget_bytes,
                         device=budget_bytes is not None)
        q_fit = 1
    q_max = min(int(n_q), q_fit)
    n_tiles = -(-int(n_q) // q_max)
    q_tile = -(-int(n_q) // n_tiles)
    priced = resident + work + q_tile * per_q
    return q_tile, g, dict(resident=resident, per_q=per_q, work=work,
                           priced=priced, n_tiles=n_tiles,
                           host_staged=q_tile * host_per_q)


def _vq_budget_bytes(budget_bytes: float | None) -> float | None:
    """An explicit per-rank V_q budget, agreed across processes (the minimum), or
    ``None``: the plan then tiles q and G by the fixed tile (``runtime.tiles``),
    from the shapes alone.  The q-tile count sets how many collective reads every
    rank issues, so the value must be the same on every rank.
    """
    from common.gpu_utils import minimum_process_budget_gb
    if budget_bytes is None:
        return None
    return minimum_process_budget_gb(float(budget_bytes) / 1e9) * 1e9


def _make_read_q_tile(zeta_loader, n_rmu_padded: int, mesh_xy: Mesh):
    """Return ``read_q_tile(q_offset, q_count) -> (q_count, n_rmu_padded, ngkmax)``.

    One read shape per tile: ``ZetaLoader.read_zeta_G_slab`` at
    ``n_rmu_padded`` rows.  SlabIO zero-fills past the dataset's own μ
    extent (decisions.md 2026-08-04), so the caller states the extent it
    wants to consume and nothing else.  One call per q-TILE, not per q:
    each ``read_slab`` call is a fresh ``_per_rank`` closure and a trace
    cache miss in the FFI dispatch (2026-05-12: 63 per-q reads on the MoS2
    3×3 bispinor deck became 7 whole-slab reads), and the tile count is 1
    whenever every q fits the budget.
    """
    def read_q_tile(q_offset: int, q_count: int) -> jax.Array:
        return zeta_loader.read_zeta_G_slab(
            q_offset=int(q_offset), q_count=int(q_count),
            mu_offset=0, mu_count=int(n_rmu_padded),
            mesh=mesh_xy,
        )

    return read_q_tile


def _one_leg_columns(gvec_components, *, sym, sym_idx, q_irr_frac, kgrid,
                     fft_grid):
    """``(cols, gvec)``: the parent-sphere slots the IBZ one-leg unfold reads.

    ``symmetry_maps.isdf_one_leg_source_slots`` names the slot of every full
    q's literal-G=0 coefficient; a parent keeps the distinct slots of its
    star, padded to a common ``n_sub`` by repeating its first slot.  A pad's
    ``gvec`` is the FFT-box pad sentinel, never a sphere G, so the service's
    exact-G search finds every needed G exactly once and never reads a pad.
    The columns named are therefore exactly the columns read, which is what
    route G's shell keeps (:func:`_head_shell`).  (``(n_q, n_sub)`` int32,
    ``(n_q, 3, n_sub)`` int32.)
    """
    from symmetry_maps import isdf_one_leg_source_slots
    from common.gvec_fft_box import fft_box_pad_sentinel
    slots = isdf_one_leg_source_slots(
        gvec_components, sym=sym, sym_idx=sym_idx,
        q_irr_frac=q_irr_frac, kgrid=kgrid)
    parent = np.asarray(sym.irr_idx_q, dtype=np.int32)
    gvec = np.asarray(gvec_components, dtype=np.int32)
    n_q = int(gvec.shape[0])
    need = [np.unique(slots[parent == p]) for p in range(n_q)]
    n_sub = max(1, max(len(cols) for cols in need))
    sentinel = np.asarray(fft_box_pad_sentinel(tuple(fft_grid))[0], np.int32)
    cols = np.zeros((n_q, n_sub), dtype=np.int32)
    g_sub = np.broadcast_to(sentinel[None, :, None], (n_q, 3, n_sub)).copy()
    for p, c in enumerate(need):
        cols[p] = c[0]
        cols[p, :len(c)] = c
        g_sub[p][:, :len(c)] = gvec[p][:, c]
    return cols, g_sub


def _head_shell(n_q, *slot_lists):
    """Route G's kept columns: per stored q, the slots its head consumers read.

    Slot 0 first (the full-zone g0 reads ``shell[..., 0]``), then every other
    non-negative slot named by ``slot_lists`` — negative sentinels (``-1`` for
    outside-sphere G vectors) are filtered out before ``np.unique`` so slot 0
    stays at index 0.  Nested tuple/list entries in ``slot_lists`` are unpacked;
    ``None`` entries are skipped.  Padded by repeating slot 0.  ``(n_q, n_shell)`` int32.
    """
    flat_lists = []
    for item in slot_lists:
        if item is None:
            continue
        if isinstance(item, (tuple, list)):
            flat_lists.extend(x for x in item if x is not None)
        else:
            flat_lists.append(item)
    need = []
    for q in range(int(n_q)):
        parts = [np.zeros(1, np.int32)]
        for l in flat_lists:
            arr = np.asarray(l[q], np.int32).ravel()
            arr = arr[arr >= 0]
            if arr.size:
                parts.append(arr)
        need.append(np.unique(np.concatenate(parts)))
    out = np.zeros((int(n_q), max(len(c) for c in need)), dtype=np.int32)
    for q, c in enumerate(need):
        out[q, :len(c)] = c                        # sorted: slot 0 first
    return out


_MINIBZ_DQ_HALF_CACHE: dict[tuple, np.ndarray] = {}
_V_HEAD_FN_CACHE: dict[tuple, object] = {}
_MINIBZ_K_BLOCK = 8


@jax.jit
def _minibz_bare_3d_block(K_block, dq_half):
    """Vectorized centrosymmetric mini-BZ bare 3D Coulomb average over a fixed K block.

    Evaluates ``0.5 * (mean_i v(K + dq_i) + mean_i v(K - dq_i))`` with the exact
    ``len2 < 1e-24`` guard of ``vcoul.minibz._minibz_kernel_bare(..., kind='bulk_3d')``:
    guarantees ``f(K) == f(-K)`` to 0 ULP and matches ``build_v_head_miniBZ_fn_3d``
    to ``<= 1e-14`` relative error at half the memory bandwidth.
    """
    def _one_k(k_vec):
        kp = k_vec[None, :] + dq_half
        km = k_vec[None, :] - dq_half
        lp2 = jnp.sum(kp * kp, axis=1)
        lm2 = jnp.sum(km * km, axis=1)
        vp = jnp.where(
            lp2 < 1e-24, 0.0,
            8.0 * jnp.pi / jnp.where(lp2 < 1e-24, 1.0, lp2))
        vm = jnp.where(
            lm2 < 1e-24, 0.0,
            8.0 * jnp.pi / jnp.where(lm2 < 1e-24, 1.0, lm2))
        return 0.5 * (jnp.mean(vp) + jnp.mean(vm))

    return jax.vmap(_one_k)(K_block)


def _cached_v_head_miniBZ_fn_3d(kgrid, bvec, cell_volume, *, sys_dim: int = 3):
    """Cached, JAX-vectorized ``build_v_head_miniBZ_fn_3d`` keyed by ``(kgrid, bvec, sys_dim)``."""
    kgrid_t = tuple(int(s) for s in kgrid)
    bvec_arr = np.ascontiguousarray(bvec, dtype=np.float64)
    vol = float(cell_volume)
    dim = int(sys_dim)
    fn_key = (kgrid_t, bvec_arr.shape, bvec_arr.tobytes(), vol, dim)
    hit = _V_HEAD_FN_CACHE.get(fn_key)
    if hit is not None:
        return hit

    dq_key = (kgrid_t, bvec_arr.shape, bvec_arr.tobytes(), dim)
    dq_half = _MINIBZ_DQ_HALF_CACHE.get(dq_key)
    if dq_half is None:
        # ORDER IS LOAD-BEARING: .compute_vcoul runs the service path bootstrap
        # at its module scope, so it must be imported BEFORE the public API.
        from .compute_vcoul import compute_v_q_per_G
        from vcoul import build_miniBZ_dq_cart
        del compute_v_q_per_G
        dq_cart = np.asarray(build_miniBZ_dq_cart(kgrid_t, bvec_arr), dtype=np.float64)
        dq_half = np.ascontiguousarray(dq_cart[: dq_cart.shape[0] // 2], dtype=np.float64)
        _MINIBZ_DQ_HALF_CACHE[dq_key] = dq_half

    fact = 1.0 / vol
    row_memo: dict[bytes, float] = {}

    def head_fn(K_cart) -> np.ndarray:
        K = np.ascontiguousarray(np.asarray(K_cart, dtype=np.float64).reshape(-1, 3))
        n = K.shape[0]
        if n == 0:
            return np.empty((0,), dtype=np.float64)
        out = np.empty(n, dtype=np.float64)
        miss_keys = []
        miss_rows = []
        miss_pos: dict[bytes, list[int]] = {}
        for i in range(n):
            rk = K[i].tobytes()
            val = row_memo.get(rk)
            if val is not None:
                out[i] = val
            else:
                if rk not in miss_pos:
                    miss_pos[rk] = []
                    miss_keys.append(rk)
                    miss_rows.append(K[i])
                miss_pos[rk].append(i)
        if miss_rows:
            M = np.asarray(miss_rows, dtype=np.float64)
            dq_dev = jnp.asarray(dq_half)
            vals_dev = []
            for lo in range(0, M.shape[0], _MINIBZ_K_BLOCK):
                blk = M[lo:lo + _MINIBZ_K_BLOCK]
                cnt = blk.shape[0]
                if cnt < _MINIBZ_K_BLOCK:
                    pad = np.zeros((_MINIBZ_K_BLOCK, 3), dtype=np.float64)
                    pad[:cnt] = blk
                    blk = pad
                vals_dev.append((_minibz_bare_3d_block(jnp.asarray(blk), dq_dev), cnt))
            vals_host = jax.device_get([v for v, _ in vals_dev])
            cursor = 0
            for arr_h, (_, cnt) in zip(vals_host, vals_dev):
                arr_np = np.asarray(arr_h, dtype=np.float64)[:cnt] * fact
                for offset in range(cnt):
                    rk = miss_keys[cursor + offset]
                    val = float(arr_np[offset])
                    row_memo[rk] = val
                    for idx_i in miss_pos[rk]:
                        out[idx_i] = val
                cursor += cnt
        return out

    _V_HEAD_FN_CACHE[fn_key] = head_fn
    return head_fn


def v_head_fn_in_V(*, mc_average_vcoul_body, sys_dim, kgrid, bvec,
                   cell_volume):
    """The head-slot value every production ``V`` tile carries at q != 0.

    The mini-BZ average ``<v(K+dq)>`` (``build_v_head_miniBZ_fn_3d``) on 3D
    bulk with ``mc_average_vcoul_body``; ``None`` (the point ``v(q+G)``)
    otherwise.  The 2D ``f2d -> 0`` regularisation already removes the
    G=0 divergence, so the flag is a 3D-only refinement.  One owner for
    the scalar V (:func:`compute_all_V_q_g_flat`) and the bispinor tiles
    (``gw.v_q_bispinor``), so the two routes cannot carry different V.
    """
    if not (mc_average_vcoul_body and int(sys_dim) == 3):
        return None
    return _cached_v_head_miniBZ_fn_3d(
        kgrid, bvec, cell_volume, sys_dim=int(sys_dim))


def _head_slot_table(q_irr_frac, gvec_components, *, sys_dim, bvec,
                     cell_volume, bdot, fft_grid, bare_coulomb_cutoff_ry,
                     v_head_fn=None):
    """The head channel's slot table (``sel`` = the ζ columns it reads)."""
    from vcoul import CoulombGeometry, get_kernel, head_slot_table
    return head_slot_table(
        get_kernel(sys_dim), q_irr_frac, gvec_components,
        geometry=CoulombGeometry(bvec=bvec, cell_volume=cell_volume,
                                 bdot=bdot, fft_grid=fft_grid),
        vcoul_cutoff_ry=bare_coulomb_cutoff_ry,
        v_head_fn=v_head_fn,
    )


_ONE_LEG_TAKE_CACHE: dict = {}


def _one_leg_take(mesh_xy: Mesh):
    """Cached ``(take, stack)`` jits for the per-tile one-leg column carrier."""
    hit = _ONE_LEG_TAKE_CACHE.get(id(mesh_xy))
    if hit is not None:
        return hit
    sh = NamedSharding(mesh_xy, P(None, ('x', 'y'), None))
    cols_sh = NamedSharding(mesh_xy, P(None, None))

    @partial(jax.jit, in_shardings=(sh, cols_sh), out_shardings=sh)
    def take(zeta_tile, cols):
        # G is unsharded, so this gather is local to every rank.
        return jnp.take_along_axis(zeta_tile, cols[:, None, :], axis=2)

    @partial(jax.jit, out_shardings=sh)
    def stack(parts):
        return jnp.concatenate(parts, axis=0)

    _ONE_LEG_TAKE_CACHE[id(mesh_xy)] = (take, stack)
    return take, stack


_Q0_ONE_LEG_CACHE: dict = {}


def _q0_one_leg_extract(mesh_xy: Mesh, polar: bool):
    """Cached jit extracting only the literal ``q = 0, G = 0`` one-leg row.

    Avoids unfolding all ``N_k`` q-points when only ``q = 0`` is consumed.
    """
    key = (id(mesh_xy), bool(polar))
    hit = _Q0_ONE_LEG_CACHE.get(key)
    if hit is not None:
        return hit
    in_z = NamedSharding(mesh_xy, P(None, ('x', 'y'), None))
    rep_sh = NamedSharding(mesh_xy, P())
    if not polar:
        out_sh = NamedSharding(mesh_xy, P(None, 'x'))

        @partial(jax.jit, in_shardings=(in_z, rep_sh, rep_sh), out_shardings=out_sh)
        def extract(zeta_cols, p0, slot0):
            row = jax.lax.dynamic_slice_in_dim(zeta_cols, p0, 1, axis=0)
            return jax.lax.dynamic_index_in_dim(row, slot0, axis=2, keepdims=False)
    else:
        r_sh = NamedSharding(mesh_xy, P(None))
        out_sh = NamedSharding(mesh_xy, P(None, None, 'x'))

        @partial(jax.jit, in_shardings=(in_z, rep_sh, rep_sh, r_sh), out_shardings=out_sh)
        def extract(zeta_cols, p0, slot0, r_col):
            row = jax.lax.dynamic_slice_in_dim(zeta_cols, p0, 1, axis=0)
            scalar = jax.lax.dynamic_index_in_dim(row, slot0, axis=2, keepdims=False)
            return r_col[:, None, None] * scalar[None, :, :]

    _Q0_ONE_LEG_CACHE[key] = extract
    return extract


def _try_q0_one_leg_direct(
    parts, *, s, mesh_xy, one_leg_gvec, sym, unfold_sym,
    sym_perm, q_irr_frac, full_to_irr_idx,
):
    """Extract only the ``q = 0, G = 0`` row from IBZ one-leg parts when identity-mapped.

    Returns ``None`` if ``q = 0`` is not identity-mapped or lacks a unique
    ``G = (0, 0, 0)`` parent slot, in which case the caller falls back to
    ``unfold_isdf_one_leg``.
    """
    if (one_leg_gvec is None or sym is None or full_to_irr_idx is None
            or unfold_sym is None or sym_perm is None or q_irr_frac is None):
        return None
    q_full_int = getattr(sym, 'kvecs_asints', None)
    sym_mats = getattr(sym, 'sym_matrices', None)
    if q_full_int is None or sym_mats is None:
        return None
    q_full_arr = np.asarray(q_full_int, dtype=np.int64)
    if q_full_arr.ndim != 2 or q_full_arr.shape[0] < 1 or not np.all(q_full_arr[0] == 0):
        return None
    p0 = int(np.asarray(full_to_irr_idx, dtype=np.int64)[0])
    s0 = int(np.asarray(unfold_sym, dtype=np.int64)[0])
    n_spatial = int(np.asarray(sym_mats).shape[0])
    q_irr_arr = np.asarray(q_irr_frac, dtype=np.float64)
    if not (0 <= p0 < q_irr_arr.shape[0] and np.allclose(q_irr_arr[p0], 0.0, atol=1e-12)):
        return None
    if not (0 <= s0 < n_spatial):
        return None
    perm0 = np.asarray(sym_perm[s0], dtype=np.int32)
    if perm0.ndim != 1 or not np.array_equal(perm0, np.arange(perm0.shape[0], dtype=np.int32)):
        return None
    g0_arr = np.asarray(one_leg_gvec[p0], dtype=np.int32)
    if g0_arr.ndim != 2 or g0_arr.shape[0] != 3:
        return None
    g0_hits = np.flatnonzero(np.all(g0_arr == 0, axis=0))
    if g0_hits.size != 1:
        return None
    slot0 = int(g0_hits[0])
    target_part = None
    local_p0 = 0
    offset = 0
    for part in parts:
        qn = int(part.shape[0])
        if p0 < offset + qn:
            target_part = part
            local_p0 = p0 - offset
            break
        offset += qn
    if target_part is None or int(target_part.shape[1]) != int(perm0.shape[0]):
        return None
    from common.collectives import device_put_process_local
    rep_sh = NamedSharding(mesh_xy, P())
    p0_dev = device_put_process_local(np.int32(local_p0), rep_sh)
    slot0_dev = device_put_process_local(np.int32(slot0), rep_sh)
    action = str(s['one_leg_action']).strip().lower()
    if action == 'scalar':
        return _q0_one_leg_extract(mesh_xy, False)(target_part, p0_dev, slot0_dev)
    if action == 'polar':
        from symmetry_maps import current_component_action
        r_col = np.asarray(
            current_component_action(
                sym, np.array([s0], dtype=np.int32), s['component_basis']
            )[0, :, int(s['source_component'])],
            dtype=np.complex128,
        )
        r_dev = device_put_process_local(r_col, NamedSharding(mesh_xy, P(None)))
        return _q0_one_leg_extract(mesh_xy, True)(target_part, p0_dev, slot0_dev, r_dev)
    return None


_HEAD_PREPARE_CACHE: dict = {}


def _head_cols_prepare(mesh_xy: Mesh):
    """Cached jit: multiply ``(n_q, mu, k)`` by ``mask (n_q, k)`` -> ``(n_q, k, mu)`` at ``P(None, None, 'x')``."""
    hit = _HEAD_PREPARE_CACHE.get(id(mesh_xy))
    if hit is not None:
        return hit
    in_z = NamedSharding(mesh_xy, P(None, ('x', 'y'), None))
    in_m = NamedSharding(mesh_xy, P(None, None))
    out_sh = NamedSharding(mesh_xy, P(None, None, 'x'))

    @partial(jax.jit, in_shardings=(in_z, in_m), out_shardings=out_sh)
    def prepare(gathered, mask):
        return jnp.transpose(gathered * mask[:, None, :], (0, 2, 1))

    _HEAD_PREPARE_CACHE[id(mesh_xy)] = prepare
    return prepare


class _BoundHeadUnfold:
    """Callable binding traced device symmetry/phase operands to a cached unfold JIT."""

    __slots__ = ("_fn", "_operands")

    def __init__(self, fn, operands: tuple):
        self._fn = fn
        self._operands = operands

    def __call__(self, masked):
        return self._fn(masked, *self._operands)

    def lower(self, masked):
        return self._fn.lower(masked, *self._operands)


@lru_cache(maxsize=32)
def _head_cols_unfold_program(
    mesh_xy: Mesh,
    kgrid_t: tuple[int, int, int],
    n_cols: int,
    is_local: bool,
):
    """Bounded cached head-column unfold JIT receiving all tables as traced device operands."""
    from jax import shard_map
    from lxkit import permute_rows_local

    sh = NamedSharding(mesh_xy, P(None, None, 'x'))
    scalar_sh = NamedSharding(mesh_xy, P(None, 'x'))
    tau_sh = NamedSharding(mesh_xy, P(None))
    q_parent_sh = NamedSharding(mesh_xy, P(None, None))
    wraps_sh = NamedSharding(mesh_xy, P(None, 'x', None))
    rep_sh = NamedSharding(mesh_xy, P())
    dp_sh = NamedSharding(mesh_xy, P(None, None))
    n_q_full = int(np.prod(kgrid_t))
    parts = int(mesh_xy.shape['x'])

    @partial(shard_map, mesh=mesh_xy, in_specs=(P(None, 'x'), P()),
             out_specs=P(None, 'x'), check_vma=False)
    def permute_rows(leg, source_map):
        return permute_rows_local(
            leg, source_map.astype(jnp.int32),
            mesh_axis='x', parts=parts, is_local=is_local)

    @partial(
        jax.jit,
        in_shardings=(sh, tau_sh, q_parent_sh, wraps_sh,
                      rep_sh, rep_sh, rep_sh, rep_sh, dp_sh),
        out_shardings=sh,
    )
    def _unfold_all(
        masked, tau_runtime, q_parent_runtime, wraps_runtime,
        idx_runtime, rows_runtime, perm_rows_runtime, trs_runtime,
        delta_phase_runtime,
    ):
        if n_cols == 0:
            return jnp.zeros((n_q_full, 0, int(masked.shape[2])), dtype=masked.dtype)
        # All head columns share one symmetry unfold body; only the non-symmorphic
        # fractional translation phase varies with G_j - G_0.  Roll across columns
        # with lax.scan so XLA traces the unfold body ONCE instead of n_cols times.
        q_per_full = q_parent_runtime[idx_runtime]
        L_per_full = wraps_runtime[rows_runtime].astype(jnp.float64)
        qL = jnp.einsum('qi,qmi->qm', q_per_full, L_per_full)
        phase = tau_runtime[:, None] * jnp.exp(-2j * jnp.pi * qL)
        phase = jax.lax.with_sharding_constraint(phase, scalar_sh)

        def _step(_, item):
            col, dp = item
            parent = col[idx_runtime]
            gathered = permute_rows(parent, perm_rows_runtime)
            spatial = phase * gathered
            out = jnp.where(trs_runtime[:, None], jnp.conj(spatial), spatial)
            return None, out * dp[:, None]

        _, cols = jax.lax.scan(
            _step, None, (jnp.swapaxes(masked, 0, 1), delta_phase_runtime), unroll=1)
        return jnp.swapaxes(cols, 0, 1)

    return _unfold_all


def _get_head_cols_unfold_jit(*, mesh_xy: Mesh, source_g_all: np.ndarray,
                              sym, sym_idx, sym_perm, L_table,
                              q_irr_frac, kgrid):
    """Fused jit unfolding all ``k`` head columns ``(n_q_ibz, k, mu) -> (n_q_full, k, mu)``."""
    from common.collectives import device_put_process_local_cached
    from symmetry_maps import bgw_integer_q_to_fractional, certify_endpoint_locality

    sg = np.ascontiguousarray(source_g_all, dtype=np.int32)
    sp = np.ascontiguousarray(sym_perm, dtype=np.int32)
    si = np.ascontiguousarray(sym_idx, dtype=np.int32)
    lt = np.ascontiguousarray(L_table, dtype=np.float64)
    qf = np.ascontiguousarray(q_irr_frac, dtype=np.float64)
    kgrid_t = tuple(int(v) for v in kgrid)
    grid = np.asarray(kgrid_t, dtype=np.int64).reshape(3)
    n_cols = int(sg.shape[2])
    n_q_ibz = int(sg.shape[0])
    n_q_full = int(np.prod(grid))
    n_mu = int(sp.shape[1])

    q_full_int = np.asarray(sym.kvecs_asints, dtype=np.int64)
    q_parent_int = np.asarray(sym.q_irr_kgrid_int, dtype=np.int64)
    if q_full_int.shape != (n_q_full, 3):
        raise ValueError(
            "unfold_isdf_one_leg: SymMaps.kvecs_asints disagrees with its "
            f"kgrid {tuple(grid)}; got {q_full_int.shape}.")
    idx = np.ascontiguousarray(sym.irr_idx_q, dtype=np.int32)
    if idx.shape != (n_q_full,) or si.shape != (n_q_full,):
        raise ValueError(
            "unfold_isdf_one_leg: SymMaps.irr_idx_q and policy sym_idx must "
            f"both have shape ({n_q_full},); got {idx.shape}, {si.shape}.")
    if int(q_parent_int.shape[0]) != n_q_ibz:
        raise ValueError(
            "unfold_isdf_one_leg: zeta q extent does not match the SymMaps "
            f"q-IBZ ({n_q_ibz} != {int(q_parent_int.shape[0])}).")
    q_parent_expected = bgw_integer_q_to_fractional(q_parent_int, grid)
    if qf.shape != q_parent_expected.shape or not np.allclose(
            qf, q_parent_expected, rtol=0.0, atol=1e-12):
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
    if np.any(si < 0) or np.any(si >= S_all.shape[0]):
        raise ValueError(
            "unfold_isdf_one_leg: policy sym_idx contains a row outside "
            f"[0,{S_all.shape[0]}).")
    if sp.shape != (S_all.shape[0], n_mu):
        raise ValueError(
            "unfold_isdf_one_leg: sym_perm must cover every augmented row "
            f"and zeta centroid, expected {(S_all.shape[0], n_mu)}, got {sp.shape}.")
    if lt.shape != (S_all.shape[0], n_mu, 3):
        raise ValueError(
            "unfold_isdf_one_leg: L_table must have shape "
            f"{(S_all.shape[0], n_mu, 3)}; got {lt.shape}.")
    perm_rows = np.ascontiguousarray(sp[si], dtype=np.int32)
    if np.any(np.sort(perm_rows, axis=1) != np.arange(n_mu)):
        raise ValueError(
            "unfold_isdf_one_leg: selected centroid action is unavailable or not bijective")

    if n_cols > 0 and n_q_full > 0:
        used_rows, first_pos = np.unique(si, return_index=True)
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
        G_target_f = (
            np.einsum('qij,qj->qi', S_all[si], qf[idx] + sg[idx, :, 0])
            - q_full
        )
        G_target = np.rint(G_target_f).astype(np.int32)
        bad_g = np.any(np.abs(G_target_f - G_target) > 1e-12, axis=1)
        if np.any(bad_g):
            iq = int(np.argmax(bad_g))
            raise ValueError(
                "unfold_isdf_one_leg: preselected parent q+G does not "
                f"map to an integer target G at full q {iq}: "
                f"parent={int(idx[iq])}, sym={int(si[iq])}, "
                f"G_target={G_target_f[iq].tolist()}.")

    tau_spatial = np.ones(n_q_full, dtype=np.complex128)
    delta_phase = np.ones((n_cols, n_q_full), dtype=np.complex128)
    if n_cols > 0:
        s_spatial = si % n_spatial
        tau_rows = np.asarray(sym.translations, dtype=np.float64)[s_spatial]
        has_tau = np.any(np.abs(tau_rows) > 1e-12, axis=1)
        if np.any(has_tau):
            S_sub = np.asarray(S_all[s_spatial[has_tau]], dtype=np.int32)
            tau_h = tau_rows[has_tau]
            K_parent = qf[idx[has_tau]] + sg[idx[has_tau], :, 0]
            rotated = np.einsum('qij,qj->qi', S_sub, K_parent).astype(np.float64)
            tau_spatial[has_tau] = np.exp(-1j * np.einsum('qi,qi->q', rotated, tau_h))
            if n_cols > 1:
                dG_rows = (sg - sg[:, :, 0:1])[idx[has_tau]]      # (n_h, 3, n_cols)
                rot = np.einsum('qij,qjc->qic', S_sub, dG_rows).astype(np.float64)
                dtau = np.exp(-1j * np.einsum('qic,qi->cq', rot, tau_h))
                trs_h = (si[has_tau] >= n_spatial)[None, :]
                delta_phase[:, has_tau] = np.where(trs_h, np.conj(dtau), dtau)

    trs = np.ascontiguousarray(si >= n_spatial, dtype=np.bool_)
    is_local = bool(certify_endpoint_locality(
        perm_rows, mesh=mesh_xy, mesh_axis='x')['is_local'])
    prog = _head_cols_unfold_program(mesh_xy, kgrid_t, n_cols, is_local)

    tau_sh = NamedSharding(mesh_xy, P(None))
    q_parent_sh = NamedSharding(mesh_xy, P(None, None))
    wraps_sh = NamedSharding(mesh_xy, P(None, 'x', None))
    rep_sh = NamedSharding(mesh_xy, P())
    dp_sh = NamedSharding(mesh_xy, P(None, None))
    operands = (
        device_put_process_local_cached(tau_spatial, tau_sh),
        device_put_process_local_cached(qf, q_parent_sh),
        device_put_process_local_cached(lt, wraps_sh),
        device_put_process_local_cached(idx, rep_sh),
        device_put_process_local_cached(si, rep_sh),
        device_put_process_local_cached(perm_rows, rep_sh),
        device_put_process_local_cached(trs, rep_sh),
        device_put_process_local_cached(delta_phase, dp_sh),
    )
    return _BoundHeadUnfold(prog, operands)


# ---------------------------------------------------------------------------
# Per-tile core (one (μ_L, ν_L) tile)
# ---------------------------------------------------------------------------

def _compute_V_q_g_flat_one_tile(
    zeta_L_loader,
    zeta_R_loader,                     # None ⇒ same_zeta=True
    *,
    v_per_G_builder,                   # callable(q_irr_frac, gvec_components) -> (n_q, ngkmax) c128
    kgrid, fft_grid, mesh_xy,
    g_chunk: int | None,
    sym, centroid_indices,             # IBZ closure check is on the L centroids
    centroid_lattice=None,             # the lattice of centroid_indices
    is_charge_cc: bool,
    write_g0: bool,
    one_leg_action: str,
    qgrid_policy=None,
    ibz_resolution=None,
    source_component: int | None = None,
    head_slots=None,                   # callable(q_irr_frac, gvec_components) -> (n_q, k) slots
    extra_shell_slots=None,            # optional (n_q, n_extra) int32 slots kept in ZetaG.shell
    timing_label: str,
    verbose: bool,
    budget_bytes: float | None = None,
    consume_fit_factor: bool = False,
    return_host_spill: bool = False,
    keep_packed_v: bool = False,
    pre_unfold_name: str = "V_qmunu",
) -> tuple[jax.Array, jax.Array | None]:
    """Contract one q-parent V tile and its separately transported full-q G=0 leg.

    One tile of :func:`_compute_V_q_g_flat_tiles`.  ``budget_bytes`` is the
    per-rank V_q memory allowance that sizes the ζ q-tile and the G panel
    (``_plan_vq_tiles``); ``None`` tiles by the fixed tile (``runtime.tiles``).
    Either way every rank plans the same tiles.  ``head_slots`` names the ζ
    columns the head channel reads; route G keeps them (:func:`_head_shell`).
    """
    return _compute_V_q_g_flat_tiles(
        [dict(L=zeta_L_loader, R=zeta_R_loader, v_per_G_builder=v_per_G_builder,
              is_charge_cc=is_charge_cc, write_g0=write_g0,
              one_leg_action=one_leg_action, source_component=source_component,
              head_slots=head_slots, extra_shell_slots=extra_shell_slots,
              timing_label=timing_label, pre_unfold_name=pre_unfold_name)],
        kgrid=kgrid, fft_grid=fft_grid, mesh_xy=mesh_xy, g_chunk=g_chunk,
        sym=sym, centroid_indices=centroid_indices,
        centroid_lattice=centroid_lattice, qgrid_policy=qgrid_policy,
        ibz_resolution=ibz_resolution,
        verbose=verbose, budget_bytes=budget_bytes,
        consume_fit_factor=consume_fit_factor,
        return_host_spill=return_host_spill,
        keep_packed_v=keep_packed_v)[0]


def _compute_V_q_g_flat_tiles(
    specs, *, kgrid, fft_grid, mesh_xy, g_chunk: int | None, sym,
    centroid_indices, centroid_lattice=None, qgrid_policy=None,
    ibz_resolution=None, verbose: bool,
    budget_bytes: float | None = None,
    consume_fit_factor: bool = False,
    return_host_spill: bool = False,
    keep_packed_v: bool = False,
) -> list:
    """Several V tiles over one set of ζ loaders, each loader read ONCE per q-tile.

    ``V^{LR}_q[μ, ν] = Σ_G conj(ζ^L_q(μ, G)) v_q(G) ζ^R_q(ν, G)`` for every
    tile in ``specs``: one dict per tile with the ``L``/``R`` loaders
    (``R`` None ⇒ same ζ), ``v_per_G_builder``, ``is_charge_cc``,
    ``write_g0``, ``one_leg_action``, ``source_component`` and
    ``timing_label``.  The tiles share one q list (same centroids, same
    ``sym``).  The q-tile is sized for all of them at once
    (:func:`_plan_vq_group`): each distinct loader's rows are read once per
    q-tile and contracted into every tile that uses them, so the bispinor TT
    block reads each ζ_T once instead of three times.  Returns
    ``[(V_q at P(None,'x','y'), g0 or None), ...]`` in ``specs`` order.
    """
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import unfold_isdf_one_leg

    label = "+".join(str(s['timing_label']) for s in specs)
    loaders = []                                   # distinct, first-use order
    for s in specs:
        s['same_zeta'] = (s['R'] is None) or (s['R'] is s['L'])
        for ld in ((s['L'],) if s['same_zeta'] else (s['L'], s['R'])):
            if not any(ld is x for x in loaders):
                loaders.append(ld)
    for ld in loaders:
        if str(getattr(ld, 'zeta_layout', '')) != 'G_flat':
            raise ValueError(
                f"_compute_V_q_g_flat_tiles[{label}]: ζ layout must be "
                f"'G_flat'; got {getattr(ld, 'zeta_layout', None)!r}")

    # ---- IBZ list (shared by every tile; reused when caller already resolved) ----
    if ibz_resolution is not None:
        (_q_int, q_irr_frac,
         full_to_irr_idx, full_to_irr_sym,
         sym_perm, L_table, use_ibz) = ibz_resolution
    else:
        (_q_int, q_irr_frac,
         full_to_irr_idx, full_to_irr_sym,
         sym_perm, L_table, use_ibz) = _resolve_ibz_q_list(
            sym=sym, centroid_indices=centroid_indices,
            kgrid=kgrid, lattice=centroid_lattice,
            context=f"V_q g-flat tile [{label}]")
    n_q_ibz = int(q_irr_frac.shape[0])

    policy = qgrid_policy
    unfold_sym = full_to_irr_sym
    if use_ibz:
        n_sym_spatial = int(np.asarray(sym_perm).shape[0]) // 2
        if policy is None:
            from .qgrid_symmetry import qgrid_trs_policy_for
            policy = qgrid_trs_policy_for(
                sym=sym, irr_idx_q=full_to_irr_idx,
                sym_idx_q=full_to_irr_sym, kgrid=tuple(kgrid),
                n_sym_spatial=n_sym_spatial,
                context=f"V_q / one-leg [{label}]")
        unfold_sym = np.asarray(policy.unfold_sym_idx, dtype=np.int32)
        if unfold_sym.shape != np.asarray(full_to_irr_sym).shape:
            raise ValueError(
                f"_compute_V_q_g_flat_tiles[{label}]: shared "
                "QgridTrsPolicy has the wrong q extent.")

    gvec_components = np.asarray(loaders[0].gvec_components, dtype=np.int32)
    if gvec_components.shape[0] != n_q_ibz:
        raise ValueError(
            f"_compute_V_q_g_flat_tiles[{label}]: ζ on "
            f"disk has {gvec_components.shape[0]} q's; resolved IBZ "
            f"has {n_q_ibz}.  Mismatch — was the file written with the "
            f"same write_ibz_only setting?")
    for ld in loaders[1:]:
        gvec_R = np.asarray(ld.gvec_components, dtype=np.int32)
        if gvec_R.shape != gvec_components.shape:
            raise ValueError(
                f"_compute_V_q_g_flat_tiles[{label}]: ζ_L vs "
                f"ζ_R gvec_components shape mismatch "
                f"({gvec_components.shape} vs {gvec_R.shape}).  Both "
                f"files must be written with matching zeta_cutoff_ry "
                f"and q-layout.")
    ngkmax = int(gvec_components.shape[-1])

    # ---- μ padding to mesh-product per loader ---------------------------
    # ``padded_mu_extent`` = the same round-up as ``Meta.n_rmu_padded`` — the V tiles
    # built here must match the ψ-side μ extent exactly.
    from runtime.padding import padded_mu_extent
    mu_pad = [padded_mu_extent(int(ld.n_rmu), mesh_xy) for ld in loaders]
    slot = lambda ld: next(i for i, x in enumerate(loaders) if x is ld)

    # ---- IBZ one-leg columns (literal full-zone G=0) -------------------
    # On an IBZ the literal full-zone G=0 may be a nonzero parent G, so the
    # kernel's slot-zero g0 is unsafe there.  The symmetry service names the
    # parent slots it will read; each q-tile contributes just those columns,
    # and the whole slab never has to outlive its tile for the unfold.
    for s in specs:
        s['one_leg'] = bool(s['write_g0'] and use_ibz)
    one_leg_any = any(s['one_leg'] for s in specs)
    one_leg_cols, one_leg_gvec = (_one_leg_columns(
        gvec_components, sym=sym, sym_idx=unfold_sym,
        q_irr_frac=q_irr_frac, kgrid=kgrid, fft_grid=fft_grid)
        if one_leg_any else (None, None))
    n_sub = int(one_leg_cols.shape[1]) if one_leg_any else 0

    for s in specs:
        s['nL'] = mu_pad[slot(s['L'])]
        s['nR'] = s['nL'] if s['same_zeta'] else mu_pad[slot(s['R'])]
        v = np.asarray(s['v_per_G_builder'](q_irr_frac, gvec_components),
                       dtype=np.complex128)            # (n_q_ibz, ngkmax)
        if v.shape != (n_q_ibz, ngkmax):
            raise ValueError(
                f"_compute_V_q_g_flat_tiles[{s['timing_label']}]: "
                f"v_per_G_builder returned shape {v.shape}; "
                f"expected ({n_q_ibz}, {ngkmax}).")
        s['v'] = v

    # ---- G panel and q-tile from the V_q budget ------------------------
    from lxkit import memory
    budget = _vq_budget_bytes(budget_bytes)
    # A ζ q-tile read stages each rank's slab in its phdf5 file context's host
    # buffer (``ctx->read_buf``); the context retires a buffer above 32 MiB
    # once its H2D completes (3175fbbb), so the staging is one live tile.
    from common.gpu_utils import host_bytes_per_process
    host_budget = host_bytes_per_process()
    q_tile, g_chunk, priced = _plan_vq_group(
        [dict(n_rmu_L=s['nL'], n_rmu_R=s['nR'], same_zeta=s['same_zeta'],
              n_sub=n_sub if s['one_leg'] else 0) for s in specs],
        rows=mu_pad, n_q=n_q_ibz, ngkmax=ngkmax, mesh_xy=mesh_xy,
        g_chunk=g_chunk, budget_bytes=budget, host_budget_bytes=host_budget)
    n_chunks = -(-ngkmax // g_chunk)
    n_tiles = int(priced['n_tiles'])
    if verbose and jax.process_index() == 0:
        log.debug(f"  V_q g-flat [{label}]: n_q_ibz={n_q_ibz}, "
              f"ngkmax={ngkmax}, g_chunk={g_chunk} ({n_chunks}/q), "
              f"n_rmu per ζ {[int(ld.n_rmu) for ld in loaders]}→{mu_pad}, "
              f"{len(specs)} V tile(s), "
              f"storage={'q-IBZ' if use_ibz else 'full-BZ'}")
        log.debug(f"  V_q plan [{label}]: q_tile={q_tile} "
              f"({n_tiles} tile(s)), priced {priced['priced'] / 1e9:.2f} GB/rank "
              f"= resident {priced['resident'] / 1e9:.2f} + "
              f"{q_tile}×{priced['per_q'] / 1e9:.3f} ζ/q + faces/panels "
              f"{priced['work'] / 1e9:.2f}, "
              + (f"budget {budget / 1e9:.2f} GB; " if budget is not None else
                 "q rows and panels within the fixed tile; ")
              + f"host read staging {priced['host_staged'] / 1e9:.2f} of "
              f"{host_budget / 1e9:.2f} GB/rank")

    # ---- Accumulators ---------------------------------------------------
    V_sh = NamedSharding(mesh_xy, P(None, 'x', 'y'))
    g0_sh = NamedSharding(mesh_xy, P(None, 'x'))
    for s in specs:
        s['g0'] = None
        s['parts'] = []
    # Process-local placement, NOT plain ``jax.device_put``: the latter
    # fires JAX's hidden ``assert_equal`` all-gather on a multi-process
    # mesh (scorecard AA.1).  The v(q+G) rows are a pure function of the
    # q-grid + cutoff, identical on every rank; ``LORRAX_CHECK_REPLICA=1``
    # re-arms the check.  Placed per tile, so the replicated v table is
    # bounded by the tile too.
    from common.collectives import device_put_process_local
    v_rows_sh = NamedSharding(mesh_xy, P(None, None))
    take_cols, stack_cols = _one_leg_take(mesh_xy) if one_leg_any else (None, None)

    packed_v_basis = None
    if all(hasattr(ld, 'contract_v') for ld in loaders):
        # The μ-batch fit's ζ (Z store + C⁺, isdf.zeta_mubatch.ZetaG): V is
        # accumulated tile by tile as ζ is formed, and the pass keeps ζ at
        # exactly the columns the head consumers name: the one-leg sources
        # and the head channel's slots.  Several ζ of one fit (the current
        # family's three channels) are formed together, each once per G tile,
        # and every tile of ``specs`` is contracted from them in the same pass.
        head_sel = [None if s.get('head_slots') is None
                    else s['head_slots'](q_irr_frac, gvec_components)
                    for s in specs]
        extra_sel = [s.get('extra_shell_slots') for s in specs
                     if s.get('extra_shell_slots') is not None]
        keep = _head_shell(n_q_ibz, one_leg_cols if one_leg_any else None,
                           *head_sel, *extra_sel)
        if len(loaders) == 1 and len(specs) == 1:
            cand_basis = getattr(loaders[0], 'mu_basis', None)
            if (keep_packed_v and cand_basis is not None
                    and not getattr(cand_basis, 'is_identity', False)):
                packed_v_basis = cand_basis
            kw_cv = dict(
                keep=keep,
                consume_fit_factor=consume_fit_factor,
                return_host_spill=bool(return_host_spill),
            )
            if packed_v_basis is not None:
                kw_cv['keep_packed_v'] = True
            specs[0]['V'] = loaders[0].contract_v(specs[0]['v'], **kw_cv)
        else:
            from isdf.zeta_mubatch import contract_v_group
            Vs = contract_v_group(
                loaders, [(slot(s['L']), slot(s['L'] if s['same_zeta'] else s['R']))
                          for s in specs],
                [s['v'] for s in specs], keep=keep)
            for s, V in zip(specs, Vs):
                s['V'] = V
            del Vs
        from common.collectives import is_host_spill
        for s in specs:
            exp_L = int(packed_v_basis.n_packed) if packed_v_basis is not None else s['nL']
            exp_R = int(packed_v_basis.n_packed) if packed_v_basis is not None else s['nR']
            if tuple(int(v) for v in s['V'].shape) != (n_q_ibz, exp_L, exp_R):
                raise ValueError(
                    f"_compute_V_q_g_flat_tiles[{label}]: in-memory V "
                    f"{tuple(s['V'].shape)} != {(n_q_ibz, exp_L, exp_R)}")
            if (not is_host_spill(s['V'])
                    and not s['V'].sharding.is_equivalent_to(V_sh, s['V'].ndim)):
                s['V'] = jax.lax.with_sharding_constraint(s['V'], V_sh)
            shell = s['L'].shell                      # (n_q_ibz, μ_pad, n_shell)
            if s['one_leg']:
                cols_idx = np.asarray(s['L'].head_columns(one_leg_cols), dtype=np.int32)
                if (cols_idx.shape == (n_q_ibz, shell.shape[2])
                        and np.array_equal(cols_idx, np.broadcast_to(
                            np.arange(shell.shape[2], dtype=np.int32), cols_idx.shape))):
                    s['parts'] = [shell]
                else:
                    s['parts'] = [take_cols(shell, device_put_process_local(
                        cols_idx, NamedSharding(mesh_xy, P(None, None))))]
            elif s['write_g0'] and not use_ibz:
                s['g0'] = jax.lax.with_sharding_constraint(shell[:, :, 0], g0_sh)
    else:
        for s in specs:
            s['V'] = jnp.zeros((n_q_ibz, s['nL'], s['nR']), jnp.complex128, device=V_sh)
            s['g0'] = jnp.zeros((n_q_ibz, s['nL']), jnp.complex128, device=g0_sh)
        reads = [_make_read_q_tile(ld, n, mesh_xy) for ld, n in zip(loaders, mu_pad)]

        # ---- q-tile loop: read (sync) → contract → next --------------------
        # THE READ IS SYNCHRONOUS BETWEEN KERNEL CALLS, and that is load-bearing.
        # The historical per-q PHDF5 read inside the kernel loop interleaved its
        # MPI collectives with the kernel's NCCL collectives and was the root
        # cause of the async-prefetch deadlock.  So each q-tile's reads (every
        # distinct ζ once) complete (``block_until_ready``) before its kernels
        # are dispatched, and the kernels complete before the next tile's read
        # is issued.  With every q in one tile — whenever they fit the budget —
        # this is the old single batched pre-read followed by the launches.
        # The planner's q-tile admitted at its kernels' compiled figure (the widest tile's),
        # every distinct ζ tile read beside it (runtime.aot_memory.check_chunk).
        from runtime.aot_memory import check_chunk
        z_sh = NamedSharding(mesh_xy, P(None, ('x', 'y'), None))
        zeta = lambda c, mu: jax.ShapeDtypeStruct((c, mu, ngkmax), jnp.complex128, sharding=z_sh)
        per_q = 16.0 * sum(mu_pad) * ngkmax / mesh_xy.devices.size

        compiled_q_tiles = {}
        for s in specs:
            s['active_chunks'] = _active_v_chunks(s['v'], ngkmax, g_chunk)

        def _q_tile_key(s, c):
            return (int(c), int(s['nL']), int(s['nR']),
                    bool(s['write_g0'] and not use_ibz), bool(s['same_zeta']),
                    s['active_chunks'])

        def build(c):
            from runtime.aot_memory import compiled_new_bytes
            built = []
            for s in specs:
                k = _q_tile_key(s, c)
                ex = compiled_q_tiles.get(k)
                if ex is None:
                    ex = _make_q_tile_kernel(
                        mesh_xy, s['nL'], s['nR'], ngkmax, g_chunk, c,
                        write_g0=bool(s['write_g0'] and not use_ibz),
                        same_zeta=s['same_zeta'],
                        active_chunks=s['active_chunks']).lower(
                            s['V'], s['g0'], zeta(c, mu_pad[slot(s['L'])]),
                            zeta(c, mu_pad[slot(s['L'] if s['same_zeta'] else s['R'])]),
                            jax.ShapeDtypeStruct((c, ngkmax), jnp.complex128, sharding=v_rows_sh),
                            jnp.int32(0)).compile()
                    compiled_q_tiles[k] = ex
                built.append(ex)
            return max(built, key=compiled_new_bytes)
        resident = priced['priced'] - priced['work'] - q_tile * priced['per_q']   # the accumulators
        room = (budget - resident if budget is not None
                else memory.room() if memory.run() else float("inf"))
        check = check_chunk(q_tile, build=build, stage="V(q) q tile", fixed=priced['work'],
                            per_unit=per_q, room=room, extra=lambda c, _: c * per_q)
        q_tile = check.chunk
        n_tiles = -(-n_q_ibz // q_tile)
        memory.book(memory.priced(check.price, f"V(q) q-tile kernel {q_tile} (compiled) + its ζ "
                                  "tiles", increment=True))
        import time as _t
        from common.progress import LoopProgress
        _read_total = 0.0
        _kernel_total = 0.0
        _vprog = LoopProgress(
            n_tiles, title="Coulomb matrix elements <zeta|V_q|zeta>", item_name="q-tile",
            max_updates=min(n_tiles, 10)).start()
        for t in range(n_tiles):
            q0 = t * q_tile
            qn = min(q_tile, n_q_ibz - q0)
            _t0 = _t.perf_counter()
            zt = [read(q0, qn) for read in reads]    # (qn, μ_pad, ngkmax) each
            jax.block_until_ready(zt)
            _t1 = _t.perf_counter()
            _read_total += _t1 - _t0
            for s in specs:
                z_L = zt[slot(s['L'])]
                z_R = z_L if s['same_zeta'] else zt[slot(s['R'])]
                v_tile = device_put_process_local(
                    np.ascontiguousarray(s['v'][q0:q0 + qn]), v_rows_sh)
                executable = compiled_q_tiles.get(_q_tile_key(s, qn))
                if executable is not None:
                    s['V'], s['g0'] = executable(
                        s['V'], s['g0'], z_L, z_R, v_tile, jnp.int32(q0))
                else:
                    kernel = _make_q_tile_kernel(
                        mesh_xy, s['nL'], s['nR'], ngkmax, g_chunk, qn,
                        write_g0=bool(s['write_g0'] and not use_ibz),
                        same_zeta=s['same_zeta'],
                        active_chunks=s['active_chunks'])
                    s['V'], s['g0'] = kernel(
                        s['V'], s['g0'], z_L, z_R, v_tile, jnp.int32(q0))
                if s['one_leg']:
                    s['parts'].append(take_cols(
                        z_L, device_put_process_local(
                            np.ascontiguousarray(one_leg_cols[q0:q0 + qn]),
                            NamedSharding(mesh_xy, P(None, None)))))
                # Every process rendezvouses here (the wait consumes a sharded
                # accumulator, so it cannot sit under the rank-0 print gate;
                # INVARIANTS row 21); this is also what orders the kernel's NCCL
                # before the next tile's collective read.
                jax.block_until_ready(s['V'])
                del z_L, z_R, v_tile
            _kernel_total += _t.perf_counter() - _t1
            del zt
            _vprog.step()
            if verbose and jax.process_index() == 0:
                log.debug(f"    [{label}] q-tile {t + 1}/{n_tiles} "
                      f"(q {q0}..{q0 + qn - 1}): read={_t1 - _t0:.2f}s "
                      f"kernel={_t.perf_counter() - _t1:.2f}s "
                      f"({(_t.perf_counter() - _t1) / qn:.3f}s/q)")
        _vprog.finish()
        del compiled_q_tiles
        if verbose and jax.process_index() == 0:
            log.debug(f"    [{label}] {n_q_ibz} IBZ q in {n_tiles} tile(s): "
                  f"read={_read_total:.2f}s kernel={_kernel_total:.2f}s "
                  f"({_kernel_total / max(1, n_q_ibz):.3f}s/q)")

    out = []
    for s in specs:
        out.append(_finish_vq_tile(
            s, V_sh=V_sh, mesh_xy=mesh_xy, stack_cols=stack_cols,
            unfold_isdf_one_leg=unfold_isdf_one_leg, one_leg_gvec=one_leg_gvec,
            sym=sym, unfold_sym=unfold_sym,
            sym_perm=sym_perm, L_table=L_table, q_irr_frac=q_irr_frac,
            kgrid=kgrid, use_ibz=use_ibz, policy=policy,
            full_to_irr_idx=full_to_irr_idx, g0_q0_only=True,
            packed_v_basis=packed_v_basis))
    return out


def _valid_vq_gpu_stats(v_host) -> dict | None:
    """Return validated precomputed GPU per-q stats attached to ``v_host``, or ``None``."""
    stats = getattr(v_host, "_vq_gpu_stats", None)
    if not isinstance(stats, dict):
        return None
    v_shape = tuple(int(s) for s in v_host.shape)
    if stats.get("shape") != v_shape:
        return None
    nq = v_shape[0]
    for key in ("n_bad", "n_nan", "max_abs_fin", "max_abs_raw", "max_2abs_imag", "max_abs_real_fin"):
        arr = stats.get(key)
        if not isinstance(arr, np.ndarray) or arr.shape != (nq,):
            return None
    return stats


def _zero_imag_inplace_parallel(buf: np.ndarray) -> None:
    """Zero imaginary component of complex128 ``buf`` in place (multi-threaded on large arrays)."""
    if not np.iscomplexobj(buf) or not buf.size:
        return
    from concurrent.futures import ThreadPoolExecutor
    from common.collectives import _host_copy_workers

    n_workers = _host_copy_workers()
    if n_workers <= 1 or buf.nbytes < (4 << 20):
        buf.imag = 0.0
        return
    view = buf.reshape(-1, buf.shape[-1]) if buf.ndim >= 2 else buf.reshape(1, -1)
    n_rows = int(view.shape[0])
    if n_rows <= 1:
        buf.imag = 0.0
        return
    n_chunks = min(n_workers, n_rows)
    step = (n_rows + n_chunks - 1) // n_chunks
    slices = [view[r0:min(n_rows, r0 + step)] for r0 in range(0, n_rows, step)]

    def _zero_chunk(ch: np.ndarray) -> None:
        ch.imag = 0.0

    with ThreadPoolExecutor(max_workers=len(slices)) as pool:
        list(pool.map(_zero_chunk, slices))


def _max_nan_prop(cur: float, val: float) -> float:
    """NaN-propagating scalar max (never swallows NaN like Python ``max`` or ``>``)."""
    if math.isnan(cur):
        return cur
    if math.isnan(val) or val > cur:
        return val
    return cur


def _scan_max_abs_and_2imag_parallel(
    buf: np.ndarray, *, want_imag: bool = False,
) -> tuple[float, float]:
    """Return ``(max|buf|, max(2*|Im(buf)|))`` with multi-threaded chunking on large slabs."""
    buf = np.asarray(buf)
    if not buf.size:
        return 0.0, 0.0
    from concurrent.futures import ThreadPoolExecutor
    from common.collectives import _host_copy_workers

    want_im = bool(want_imag and np.iscomplexobj(buf))

    def _scan_chunk(ch: np.ndarray) -> tuple[float, float]:
        s = float(np.max(np.abs(ch)))
        d = float(np.max(2.0 * np.abs(np.imag(ch)))) if want_im else 0.0
        return s, d

    n_workers = _host_copy_workers()
    if n_workers <= 1 or buf.nbytes < (4 << 20):
        return _scan_chunk(buf)
    view = buf.reshape(-1, buf.shape[-1]) if buf.ndim >= 2 else buf.reshape(1, -1)
    n_rows = int(view.shape[0])
    if n_rows <= 1:
        return _scan_chunk(buf)
    n_chunks = min(n_workers, n_rows)
    step = (n_rows + n_chunks - 1) // n_chunks
    slices = [view[r0:min(n_rows, r0 + step)] for r0 in range(0, n_rows, step)]
    with ThreadPoolExecutor(max_workers=len(slices)) as pool:
        parts = list(pool.map(_scan_chunk, slices))
    s_max = 0.0
    d_max = 0.0
    for s_p, d_p in parts:
        s_max = _max_nan_prop(s_max, s_p)
        d_max = _max_nan_prop(d_max, d_p)
    return s_max, d_max


def _measure_covariance_host_spill(
    policy, V_host, *, q_irr_frac, q_irr_full_idx, sym_mats_k, sym_perm, L_table,
    ops_budget: int = 64,
):
    """Exact little-group covariance residual on a ``QHostSpill`` at ``<= 1*M`` GPU peak."""
    from common.collectives import all_gather_processes, slice_host_spill

    grid = np.asarray(tuple(int(v) for v in policy.kgrid), dtype=np.int64)
    reps = np.asarray(q_irr_full_idx, dtype=np.int64).reshape(-1)
    q_frac = np.asarray(q_irr_frac, dtype=np.float64)
    coords = np.stack(np.unravel_index(reps, tuple(grid)), axis=1)
    keep = np.flatnonzero(np.all((2 * coords) % grid[None, :] == 0, axis=1))
    if keep.size == 0:
        return {
            "max_rel": float("nan"), "max_abs": float("nan"),
            "scale": float("nan"), "worst_parent": -1, "worst_sym": -1,
            "n_ops_sampled": 0, "n_ops_available": 0,
            "n_parents": 0,
        }

    # Global max|V_ibz| across all wedge parents: reuse GPU-computed per-q max
    # when attached (0 B host scan), falling back to threaded host scan otherwise.
    gpu_stats = _valid_vq_gpu_stats(V_host)
    if gpu_stats is not None:
        raw_max = gpu_stats["max_abs_raw"]
        global_scale = float(np.max(raw_max)) if raw_max.size else 0.0
    else:
        from common.collectives import QHostSpill, is_disk_spill

        local_scale = 0.0
        nq_v = int(V_host.shape[0])
        if is_disk_spill(V_host):
            V_host.flush(agree=True)
            for q in range(nq_v):
                if q + 1 < nq_v:
                    V_host.prefetch(q + 1)
                slot = V_host.get_slot_host(q, agree=True)
                for buf in slot.values():
                    if buf.size:
                        v_max, _ = _scan_max_abs_and_2imag_parallel(buf, want_imag=False)
                        local_scale = _max_nan_prop(local_scale, v_max)
                del slot
        elif isinstance(V_host, QHostSpill):
            for q in range(nq_v):
                slot = V_host.q_shards[q]
                if slot is None:
                    continue
                for buf in slot.values():
                    if buf.size:
                        v_max, _ = _scan_max_abs_and_2imag_parallel(buf, want_imag=False)
                        local_scale = _max_nan_prop(local_scale, v_max)
        else:
            for q in range(nq_v):
                v_q = slice_host_spill(V_host, q, q + 1)
                try:
                    for sh in getattr(v_q, "addressable_shards", ()):
                        arr_np = np.asarray(sh.data)
                        if arr_np.size:
                            v_max, _ = _scan_max_abs_and_2imag_parallel(arr_np, want_imag=False)
                            local_scale = _max_nan_prop(local_scale, v_max)
                finally:
                    if isinstance(v_q, jax.Array) and not v_q.is_deleted():
                        v_q.delete()
        global_scale = float(np.max(all_gather_processes(np.asarray([local_scale], dtype=np.float64))))

    per_p_budget = max(1, int(ops_budget) // int(keep.size))
    worst_abs = -1.0
    worst_parent = -1
    worst_sym = -1
    n_sampled = 0
    n_avail = 0
    for p in keep:
        p_i = int(p)
        v_p = slice_host_spill(V_host, p_i, p_i + 1)
        try:
            rep_p = policy.measure_covariance(
                v_p,
                q_irr_frac=q_frac[p_i:p_i + 1],
                q_irr_full_idx=reps[p_i:p_i + 1],
                sym_mats_k=sym_mats_k,
                sym_perm=sym_perm,
                L_table=L_table,
                ops_budget=per_p_budget,
            )
        finally:
            if isinstance(v_p, jax.Array) and not v_p.is_deleted():
                v_p.delete()
            del v_p
        n_avail += int(rep_p["n_ops_available"])
        n_sampled += int(rep_p["n_ops_sampled"])
        if int(rep_p["n_ops_sampled"]) > 0:
            rep_abs = float(rep_p["max_abs"])
            if (not math.isnan(worst_abs)) and (math.isnan(rep_abs) or rep_abs > worst_abs):
                worst_abs = rep_abs
                worst_parent = p_i
                worst_sym = int(rep_p["worst_sym"])
    if n_avail == 0:
        return {
            "max_rel": float("nan"), "max_abs": float("nan"),
            "scale": float("nan"), "worst_parent": -1, "worst_sym": -1,
            "n_ops_sampled": 0, "n_ops_available": 0,
            "n_parents": int(keep.size),
        }
    return {
        "max_rel": (
            (worst_abs / global_scale)
            if (math.isnan(global_scale) or global_scale > 0.0)
            else worst_abs
        ),
        "max_abs": worst_abs,
        "scale": global_scale,
        "worst_parent": int(worst_parent),
        "worst_sym": int(worst_sym),
        "n_ops_sampled": int(n_sampled),
        "n_ops_available": int(n_avail),
        "n_parents": int(keep.size),
    }


def _project_fixed_q_host_spill(policy, V_host, q_full_idx):
    """Exact bit-identical host fixed-q TRS projector on ``QHostSpill``, ``QDiskSpill``, or ``HostSpill`` (0 B GPU)."""
    if not policy.trs_measured:
        return V_host, None
    from common.collectives import HostSpill, QHostSpill, all_gather_processes, is_disk_spill
    from symmetry_maps import self_negative_q_mask

    fixed = np.asarray(self_negative_q_mask(q_full_idx, kgrid=policy.kgrid), dtype=bool)
    nq = int(V_host.shape[0])
    if nq != int(fixed.size):
        raise ValueError(
            "GATE trs_fixed_q_projector: operator_q_extent got: "
            f"{nq}; want: q_full_idx extent={int(fixed.size)}; "
            "why: the projector mask must address every operator q row."
        )
    if not np.any(fixed):
        return V_host, None

    def _host_spill_q_slice(dev, buf):
        shd = getattr(V_host, "sharding", None)
        if shd is not None and hasattr(shd, "addressable_devices_indices_map"):
            idx_map = shd.addressable_devices_indices_map(V_host.shape)
            if dev in idx_map:
                return idx_map[dev][0]
        return slice(0, int(buf.shape[0]))

    disk_backed = is_disk_spill(V_host)
    gpu_stats = _valid_vq_gpu_stats(V_host)
    if gpu_stats is not None:
        # Fast path: GPU already computed per-q max|V| and max(2*|Im(V)|);
        # skip all non-fixed rows (zero scan of ~90% of V_host) and zero imag
        # only on the self-negative TRIM rows.
        raw_max = gpu_stats["max_abs_raw"]
        global_scale = float(np.max(raw_max)) if raw_max.size else 0.0
        global_dev = float(np.max(gpu_stats["max_2abs_imag"][fixed]))
        invalidate_stats = False
        fixed_qs = [int(q) for q in np.flatnonzero(fixed)]
        if disk_backed:
            V_host.flush(agree=True)
            for idx_q, q_i in enumerate(fixed_qs):
                if idx_q + 1 < len(fixed_qs):
                    V_host.prefetch(fixed_qs[idx_q + 1])
                slot = V_host.get_slot_host(q_i, agree=True)
                modified = False
                for dev, buf in list(slot.items()):
                    if buf.size and np.iscomplexobj(buf):
                        if not buf.flags.writeable:
                            buf = np.array(buf, copy=True, order="C")
                            slot[dev] = buf
                        _zero_imag_inplace_parallel(buf)
                        modified = True
                if modified:
                    V_host.put_async(q_i, slot)
                del slot
                gpu_stats["max_2abs_imag"][q_i] = 0.0
                if gpu_stats["n_bad"][q_i] == 0.0:
                    gpu_stats["max_abs_fin"][q_i] = gpu_stats["max_abs_real_fin"][q_i]
                    gpu_stats["max_abs_raw"][q_i] = gpu_stats["max_abs_real_fin"][q_i]
                else:
                    invalidate_stats = True
            V_host.flush(agree=True)
        elif isinstance(V_host, QHostSpill):
            for q_i in fixed_qs:
                slot = V_host.q_shards[q_i]
                if slot is not None:
                    for dev, buf in list(slot.items()):
                        if buf.size and np.iscomplexobj(buf):
                            if not buf.flags.writeable:
                                buf = np.array(buf, copy=True, order="C")
                                slot[dev] = buf
                            _zero_imag_inplace_parallel(buf)
                gpu_stats["max_2abs_imag"][q_i] = 0.0
                if gpu_stats["n_bad"][q_i] == 0.0:
                    gpu_stats["max_abs_fin"][q_i] = gpu_stats["max_abs_real_fin"][q_i]
                    gpu_stats["max_abs_raw"][q_i] = gpu_stats["max_abs_real_fin"][q_i]
                else:
                    invalidate_stats = True
        elif isinstance(V_host, HostSpill):
            for sh_i, (dev, buf) in enumerate(list(V_host.shards)):
                if buf is None or not buf.size or not np.iscomplexobj(buf):
                    continue
                local_fixed = fixed[_host_spill_q_slice(dev, buf)]
                if not np.any(local_fixed):
                    continue
                if (not isinstance(buf, np.ndarray)) or (not buf.flags.writeable):
                    buf = np.array(buf, copy=True, order="C")
                    V_host.shards[sh_i] = (dev, buf)
                for loc_q in np.flatnonzero(local_fixed):
                    _zero_imag_inplace_parallel(buf[int(loc_q)])
            for q_i in fixed_qs:
                gpu_stats["max_2abs_imag"][q_i] = 0.0
                if gpu_stats["n_bad"][q_i] == 0.0:
                    gpu_stats["max_abs_fin"][q_i] = gpu_stats["max_abs_real_fin"][q_i]
                    gpu_stats["max_abs_raw"][q_i] = gpu_stats["max_abs_real_fin"][q_i]
                else:
                    invalidate_stats = True
        else:
            raise TypeError(
                f"_project_fixed_q_host_spill expects QHostSpill, QDiskSpill, or HostSpill; "
                f"got {type(V_host).__name__}"
            )
        if invalidate_stats:
            try:
                V_host._vq_gpu_stats = None
            except AttributeError:
                pass
        removed = (
            (global_dev / global_scale)
            if (math.isnan(global_scale) or global_scale > 0.0)
            else global_dev
        )
        return V_host, removed

    local_dev = 0.0
    local_scale = 0.0
    if disk_backed:
        V_host.flush(agree=True)
        for q in range(nq):
            if q + 1 < nq:
                V_host.prefetch(q + 1)
            slot = V_host.get_slot_host(q, agree=True)
            is_fixed = bool(fixed[q])
            modified = False
            for dev, buf in list(slot.items()):
                if buf.size:
                    want_im = bool(is_fixed and np.iscomplexobj(buf))
                    s_val, d_val = _scan_max_abs_and_2imag_parallel(buf, want_imag=want_im)
                    local_scale = _max_nan_prop(local_scale, s_val)
                    if want_im:
                        local_dev = _max_nan_prop(local_dev, d_val)
                        if not buf.flags.writeable:
                            buf = np.array(buf, copy=True, order="C")
                            slot[dev] = buf
                        _zero_imag_inplace_parallel(buf)
                        modified = True
            if modified:
                V_host.put_async(q, slot)
            del slot
        V_host.flush(agree=True)
    elif isinstance(V_host, QHostSpill):
        for q in range(nq):
            slot = V_host.q_shards[q]
            if slot is None:
                continue
            is_fixed = bool(fixed[q])
            for dev, buf in list(slot.items()):
                if buf.size:
                    want_im = bool(is_fixed and np.iscomplexobj(buf))
                    s_val, d_val = _scan_max_abs_and_2imag_parallel(buf, want_imag=want_im)
                    local_scale = _max_nan_prop(local_scale, s_val)
                    if want_im:
                        local_dev = _max_nan_prop(local_dev, d_val)
                        if not buf.flags.writeable:
                            buf = np.array(buf, copy=True, order="C")
                            slot[dev] = buf
                        _zero_imag_inplace_parallel(buf)
    elif isinstance(V_host, HostSpill):
        for sh_i, (dev, buf) in enumerate(list(V_host.shards)):
            if buf is None or not buf.size:
                continue
            buf_np = np.asarray(buf)
            s_val, _ = _scan_max_abs_and_2imag_parallel(buf_np, want_imag=False)
            local_scale = _max_nan_prop(local_scale, s_val)
            if not np.iscomplexobj(buf_np):
                continue
            local_fixed = fixed[_host_spill_q_slice(dev, buf_np)]
            if not np.any(local_fixed):
                continue
            if (not isinstance(buf, np.ndarray)) or (not buf.flags.writeable):
                buf_np = np.array(buf_np, copy=True, order="C")
                V_host.shards[sh_i] = (dev, buf_np)
            for loc_q in np.flatnonzero(local_fixed):
                row = buf_np[int(loc_q)]
                _, d_val = _scan_max_abs_and_2imag_parallel(row, want_imag=True)
                local_dev = _max_nan_prop(local_dev, d_val)
                _zero_imag_inplace_parallel(row)
    else:
        raise TypeError(
            f"_project_fixed_q_host_spill expects QHostSpill, QDiskSpill, or HostSpill; "
            f"got {type(V_host).__name__}"
        )
    gathered = np.asarray(
        all_gather_processes(np.asarray([local_dev, local_scale], dtype=np.float64)),
        dtype=np.float64,
    )
    global_dev = float(np.max(gathered[:, 0]))
    global_scale = float(np.max(gathered[:, 1]))
    removed = (
        (global_dev / global_scale)
        if (math.isnan(global_scale) or global_scale > 0.0)
        else global_dev
    )
    return V_host, removed


def _finish_vq_tile(s, *, V_sh, mesh_xy, stack_cols, unfold_isdf_one_leg,
                    one_leg_gvec, sym, unfold_sym, sym_perm,
                    L_table, q_irr_frac, kgrid, use_ibz, policy,
                    full_to_irr_idx, g0_q0_only: bool = False,
                    packed_v_basis=None):
    """One contracted tile → ``(V_q, g0 or None)``: the one-leg unfold of its
    literal G=0 columns and, on the charge tile, the IBZ covariance report and
    the restart capture."""
    from common.collectives import is_host_spill

    V_acc, g0_acc = s.pop('V'), s.pop('g0')
    v_is_spill = is_host_spill(V_acc)
    is_charge_cc = bool(s['is_charge_cc'])
    if s['one_leg']:
        parts = s.pop('parts')
        g0_direct = (
            _try_q0_one_leg_direct(
                parts, s=s, mesh_xy=mesh_xy, one_leg_gvec=one_leg_gvec,
                sym=sym, unfold_sym=unfold_sym, sym_perm=sym_perm,
                q_irr_frac=q_irr_frac, full_to_irr_idx=full_to_irr_idx)
            if g0_q0_only else None)
        if g0_direct is not None:
            g0_acc = g0_direct
            del parts
        else:
            zeta_cols = parts[0] if len(parts) == 1 else stack_cols(parts)
            del parts
            g0_acc = unfold_isdf_one_leg(
                zeta_cols,
                gvec_components=one_leg_gvec,
                sym=sym,
                sym_idx=unfold_sym,
                sym_perm=sym_perm,
                L_table=L_table,
                q_irr_frac=q_irr_frac,
                kgrid=kgrid,
                mesh_xy=mesh_xy,
                component_action=s['one_leg_action'],
                source_component=s['source_component'],
                **({} if s['one_leg_action'] == 'scalar'
                   else dict(component_basis=s['component_basis'])),
            )
            del zeta_cols

    # ---- IBZ → full-BZ unfold (centroid double-permute) -------------
    if use_ibz:
        # ``sym_perm`` came from ``centroid_source_map_and_wrap(...,
        # extend_trs=True)`` so its shape[0] is ``2·ntran``; the second half
        # encodes the TRS-augmented rows (centroid permutation unchanged under
        # TRS, but the unfold helper conjugates V_q at TRS-tagged q's).
        # ``L_table`` is the per-(sym, μ) integer lattice wrap; the
        # umklapp phase ``exp(2π i q_irr · (L_μ − L_ν))`` is essential
        # for non-cubic / non-symmorphic systems.
        n_sym_spatial = int(np.asarray(sym_perm).shape[0]) // 2
        if packed_v_basis is not None:
            n_log = int(packed_v_basis.n_logical)
            sym_perm_use, L_table_use = packed_v_basis.pack_tables(
                np.asarray(sym_perm)[:, :n_log],
                np.asarray(L_table)[:, :n_log, :],
            )
        else:
            sym_perm_use, L_table_use = sym_perm, L_table
        if is_charge_cc:
            # TIME REVERSAL IS EXPLICIT, NEVER ASSUMED HERE. This block used to
            # compose q with −q through Θ and project the self-negative
            # rows unconditionally; on a ferromagnet that fabricates a
            # symmetry the reference verdict says is absent. The policy reads
            # ``sym.trs_allowed`` and
            # this site no longer contains a TRS branch of its own.
            # The point-group covariance the unfold below ASSUMES of the
            # finite ζ basis, measured on the stored parents while they are
            # still the pre-unfold wedge.  The q↔−q gate downstream is
            # structurally blind to it at a self-negative q (there it
            # degenerates to "V_q is real"); this is not.
            if v_is_spill:
                cov = _measure_covariance_host_spill(
                    policy, V_acc,
                    q_irr_frac=q_irr_frac,
                    q_irr_full_idx=sym.q_irr_full_idx,
                    sym_mats_k=sym.sym_mats_k, sym_perm=sym_perm_use,
                    L_table=L_table_use,
                )
                V_acc, removed = _project_fixed_q_host_spill(
                    policy, V_acc, sym.q_irr_full_idx)
            else:
                cov = policy.measure_covariance(
                    V_acc, q_irr_frac=q_irr_frac,
                    q_irr_full_idx=sym.q_irr_full_idx,
                    sym_mats_k=sym.sym_mats_k, sym_perm=sym_perm_use,
                    L_table=L_table_use)
                V_acc, removed = policy.project_fixed_q(
                    V_acc, sym.q_irr_full_idx, donate=True)
            if jax.process_index() == 0:
                from common import sanity
                sanity.report_parent_covariance(
                    "V_q[CC] IBZ parents", cov, removed=removed)
        # THE PRE-UNFOLD BLOCK, OFFERED TO WHOEVER IS WRITING THE RESTART.
        # This is the array the q_irr format persists — the design's
        # load-bearing decision, because ``unfold(stored)`` is then the
        # SAME CALL on the SAME ARGUMENTS the line below makes, an identity
        # rather than a property that depends on the op-selection policy.
        # It exists for exactly one statement, which is why the offer is
        # here and not at the writer.
        #
        # A NO-OP unless a driver has opened a capture scope, so the
        # compute path takes no restart decision and this line costs a list
        # check on every other run.  Only the CC tile is offered: the
        # bispinor CT/TT tiles are not restart tensors.  Skipped when
        # ``packed_v_basis is not None`` (restart writes disabled).
        _pre_unfold_nm = s.get('pre_unfold_name', 'V_qmunu')
        if is_charge_cc and packed_v_basis is None and _pre_unfold_nm:
            from .restart_q_storage import deposit_pre_unfold
            deposit_pre_unfold(
                _pre_unfold_nm, V_acc,
                n_rmu_logical=int(s['L'].n_rmu),
                q_irr_frac=q_irr_frac, irr_idx_q=full_to_irr_idx,
                sym_idx_q=unfold_sym, sym_perm=sym_perm,
                L_table=L_table, n_sym_spatial=n_sym_spatial)

    from distrib_la import ensure_sharding
    if v_is_spill:
        V_qmunu = V_acc
    else:
        V_qmunu = V_acc if V_acc.sharding.is_equivalent_to(V_sh, V_acc.ndim) else ensure_sharding(V_acc, V_sh)
    if s['write_g0']:
        g0_sh = NamedSharding(mesh_xy, P(None, 'x') if int(g0_acc.ndim) == 2 else P(None, None, 'x'))
        g0_out = g0_acc if g0_acc.sharding.is_equivalent_to(g0_sh, g0_acc.ndim) else ensure_sharding(g0_acc, g0_sh)
        return V_qmunu, g0_out
    return V_qmunu, None


# ---------------------------------------------------------------------------
# Public charge entry point (CC tile only)
# ---------------------------------------------------------------------------

def q_wedge(*, sym, centroid_indices, meta, context: str, canonical=False):
    """The q wedge every interaction of the run is held on, or ``None`` (no reduction).

    ``(tables, policy)``: ``tables`` the keyword arguments of a
    ``symmetry_maps.QirrOperator`` in the run's packed centroid order (the
    unfold ``unfold_isdf_operator`` makes of them, with the measured-TRS
    policy's rows), ``policy`` the ``qgrid_trs_policy_for`` object that chose
    them.  One resolution: screening's W and the bare V are held on the SAME
    wedge, so ``W - V`` and every kconv call keyed by the tables are shared.
    """
    if getattr(sym, 'q_irr_full_idx', None) is None:
        return None
    (_, q_irr_frac, irr, rows, sym_perm, L_table, reduced) = _resolve_ibz_q_list(
        sym=sym, centroid_indices=centroid_indices, kgrid=tuple(meta.kgrid),
        lattice=meta.mu_basis.lattice, context=context,
        mu_basis=None if canonical else getattr(meta, 'mu_basis', None))
    if not reduced:
        return None
    from .qgrid_symmetry import qgrid_trs_policy_for
    n_sym_spatial = int(np.asarray(sym_perm).shape[0]) // 2
    policy = qgrid_trs_policy_for(
        sym=sym, irr_idx_q=irr, sym_idx_q=rows, kgrid=tuple(meta.kgrid),
        n_sym_spatial=n_sym_spatial, context=context)
    tables = dict(irr_idx=np.asarray(irr), sym_idx=np.asarray(policy.unfold_sym_idx),
                  sym_perm=np.asarray(sym_perm), L_table=np.asarray(L_table),
                  q_irr_frac=np.asarray(q_irr_frac), n_sym_spatial=n_sym_spatial,
                  full_rows=np.asarray(sym.q_irr_full_idx, np.int32))
    return tables, policy


def compute_all_V_q_g_flat(
    zeta_loader,                       # ZetaLoader (G-flat)
    *,
    kgrid: tuple[int, int, int],
    fft_grid: tuple[int, int, int],
    bvec: np.ndarray,
    cell_volume: float,
    mesh_xy: Mesh,
    sys_dim: int,
    bdot: np.ndarray | None = None,
    bare_coulomb_cutoff_ry: float | None = None,
    bgw_v_grid_fn=None,
    mc_average_vcoul_body: bool = True,
    g_chunk: int | None = None,
    verbose: bool = True,
    sym=None,
    centroid_indices: np.ndarray | None = None,
    centroid_lattice=None,
    budget_bytes: float | None = None,
    consume_fit_factor: bool = False,
    retain_wedge: bool = False,
    return_host_spill: bool = False,
    keep_packed_v: bool = False,
    centroid_md5: str | None = None,
    zeta_cutoff: float | None = None,
    wfn_id: str | None = None,
    write_g0: bool = True,
    capture_bare_lr_channels: bool = True,
    capture_head_channel: bool = True,
    capture_vq_lr: bool = True,
    pre_unfold_name: str = "V_qmunu",
    adot: np.ndarray | None = None,
) -> tuple[jax.Array, jax.Array]:
    """V_q^{0,0} (charge-channel CC tile) on a G-flat-on-disk ζ file.

    Thin wrapper that builds the bare-Coulomb ``v(q+G)`` per-q-sphere
    builder and dispatches to :func:`_compute_V_q_g_flat_one_tile`
    with ``zeta_R=None`` (same_zeta) and ``write_g0=True``.  The sync
    per-q loop is already ~6× faster than the legacy μ × ν tile driver
    on MoS2 3×3.

    ``consume_fit_factor`` is an explicit scalar-initialization lifecycle:
    release a live route-G fit factor after its last G contraction, before
    full-q unfolding; retained head columns remain available. The default
    preserves reusable readers and all generic contraction contracts.

    See :func:`_compute_V_q_g_flat_one_tile` for the math + I/O flow.
    """
    if sys_dim not in (2, 3):
        raise NotImplementedError(
            f"compute_all_V_q_g_flat: sys_dim must be 2 or 3 "
            f"(0-D box per-q v(G) not wired); got {sys_dim}.")
    # compute_v_q_per_G is gw's wfn-facing translation over the vcoul public API
    # (old bvec/cell_volume/sys_dim signature) and correctly stays a gw
    # import; the head function comes from ``v_head_fn_in_V``.
    from .compute_vcoul import compute_v_q_per_G

    # 3D bulk: build the mini-BZ-averaged head ⟨v(K+δq)⟩ ONCE, as a
    # function of the Cartesian K = q+G.  ``v_qG_table`` evaluates it at
    # every slot attaining argmin |q+G| — see its HEAD SLOT note; the old
    # per-q table keyed on the Miller-(0,0,0) label was not equivariant
    # under q → −q and cost V_q 6.0e−3 of reciprocity against a 1.16e−7
    # floor.
    # The IBZ → full-BZ V_q unfold is bilinear in ζ and inherits this
    # head value through ``unfold_isdf_operator``'s centroid-permute + L-phase,
    # so injecting at every IBZ q is sufficient — no separate full-BZ pass.
    # 2D ``f2d → 0`` regularizes v at G=0 already; the MC flag is a 3D-
    # only refinement and is silently no-op'd for sys_dim=2.
    _v_head_fn = v_head_fn_in_V(
        mc_average_vcoul_body=mc_average_vcoul_body, sys_dim=sys_dim,
        kgrid=kgrid, bvec=bvec, cell_volume=cell_volume)

    def _bare_v_per_G(q_irr_frac, gvec_components):
        v = compute_v_q_per_G(
            q_irr_frac, gvec_components,
            bvec=bvec, cell_volume=cell_volume,
            sys_dim=sys_dim, vcoul_cutoff_ry=bare_coulomb_cutoff_ry,
            bdot=bdot,
            v_head_fn=_v_head_fn,
        )                                                   # (n_q_ibz, ngkmax) f64
        # Optional BGW vcoul overlay — host-side scatter from BGW's
        # full-FFT-grid v into the per-q WFN.h5 sphere positions.
        if bgw_v_grid_fn is not None:
            nx, ny, nz = (int(s) for s in fft_grid)
            for qi in range(q_irr_frac.shape[0]):
                v_full = np.asarray(
                    bgw_v_grid_fn(tuple(q_irr_frac[qi]))).reshape(-1)
                miller = gvec_components[qi]                # (3, ngkmax)
                ix = miller[0] % nx
                iy = miller[1] % ny
                iz = miller[2] % nz
                v_at_sphere = v_full[ix * ny * nz + iy * nz + iz]
                v[qi] = np.where(v_at_sphere != 0.0, v_at_sphere, v[qi])
        return v.astype(np.complex128)

    def _head_sel(q_irr_frac, gvec_components):
        # The columns ``compute_head_channel_zeta`` reads (3D bulk only; it
        # refuses any other sys_dim).  ``sel`` does not depend on v_head_fn.
        return _head_slot_table(
            q_irr_frac, gvec_components, sys_dim=sys_dim, bvec=bvec,
            cell_volume=cell_volume, bdot=bdot, fft_grid=fft_grid,
            bare_coulomb_cutoff_ry=bare_coulomb_cutoff_ry).sel

    # Resolve IBZ q-list and TRS policy ONCE and share between tile contraction
    # and the scalar V consumer unfold below (avoids duplicate table resolution).
    ibz_res = _resolve_ibz_q_list(
        sym=sym, centroid_indices=centroid_indices,
        kgrid=kgrid, lattice=centroid_lattice,
        context="V_q g-flat tile [CC]")
    _, q_frac, irr, rows, perm, wraps, reduced = ibz_res
    policy = None
    if reduced:
        from .qgrid_symmetry import qgrid_trs_policy_for
        policy = qgrid_trs_policy_for(
            sym=sym, irr_idx_q=irr, sym_idx_q=rows, kgrid=tuple(kgrid),
            n_sym_spatial=len(perm) // 2, context="scalar V consumer")

    lr_slots = None
    lr_ch_bare = None
    lr_n_z = 0
    if capture_bare_lr_channels and hasattr(zeta_loader, "contract_v") and sys_dim in (2, 3):
        from .lr_channels import lr_channel_slots
        lr_slots, lr_ch_bare, lr_n_z = lr_channel_slots(
            q_frac, zeta_loader.gvec_components,
            bvec=bvec, sys_dim=sys_dim,
            ngk_per_q=getattr(zeta_loader, "ngk_per_q", None),
            strict=False,
        )

    vq_lr_slots = None
    vq_lr_gvec = None
    vq_lr_n_z = 0
    if capture_vq_lr and int(sys_dim) == 2:
        from .lr_channels import slab_vq_lr_gset, slab_vq_lr_slots
        _q_full_vq = None
        if reduced:
            from symmetry_maps import bgw_integer_q_to_fractional
            _nkx, _nky, _nkz = (int(x) for x in kgrid)
            _q_full_vq = bgw_integer_q_to_fractional(
                np.array(
                    [(qx, qy, qz) for qx in range(_nkx)
                     for qy in range(_nky) for qz in range(_nkz)],
                    dtype=np.int32,
                ),
                kgrid,
            )
        vq_lr_gvec, vq_lr_n_z = slab_vq_lr_gset(
            bvec,
            q_irr_frac=(q_frac if reduced else None),
            q_full_frac=_q_full_vq,
            irr_idx=(irr if reduced else None),
            sym_idx=(policy.unfold_sym_idx if (reduced and policy is not None) else None),
            sym_matrices=(getattr(sym, "sym_matrices", None) if reduced else None),
            n_sym_spatial=(policy.n_sym_spatial if (reduced and policy is not None) else None),
        )
        vq_lr_slots = slab_vq_lr_slots(
            zeta_loader.gvec_components,
            vq_lr_gvec,
            ngk_per_q=getattr(zeta_loader, "ngk_per_q", None),
        )

    extra_shell = tuple(x for x in (lr_slots, vq_lr_slots) if x is not None)
    if not extra_shell:
        extra_shell = None
    elif len(extra_shell) == 1:
        extra_shell = extra_shell[0]

    _packed_basis = getattr(zeta_loader, "mu_basis", None)
    _eff_keep_packed_v = bool(
        keep_packed_v
        and hasattr(zeta_loader, "contract_v")
        and _packed_basis is not None
        and not getattr(_packed_basis, "is_identity", False)
        and (retain_wedge or not reduced)
    )

    V_q, g0 = _compute_V_q_g_flat_one_tile(
        zeta_loader, None,
        v_per_G_builder=_bare_v_per_G,
        kgrid=kgrid, fft_grid=fft_grid,
        mesh_xy=mesh_xy,
        g_chunk=g_chunk,
        sym=sym, centroid_indices=centroid_indices,
        centroid_lattice=centroid_lattice,
        is_charge_cc=True,
        write_g0=bool(write_g0),
        one_leg_action="scalar",
        qgrid_policy=policy,
        ibz_resolution=ibz_res,
        head_slots=(_head_sel if (capture_head_channel and sys_dim == 3) else None),
        extra_shell_slots=extra_shell,
        timing_label=('CC_scr' if pre_unfold_name == 'V_qmunu_scr' else 'CC'),
        verbose=verbose,
        budget_bytes=budget_bytes,
        consume_fit_factor=consume_fit_factor,
        return_host_spill=return_host_spill,
        keep_packed_v=_eff_keep_packed_v,
        pre_unfold_name=pre_unfold_name,
    )

    if (capture_bare_lr_channels
            and hasattr(zeta_loader, "contract_v")
            and getattr(zeta_loader, "shell", None) is not None
            and lr_slots is not None and lr_ch_bare is not None):
        from .lr_channels import capture_bare_lr_channels as _capture_bare_lr_channels
        _eff_cent_md5 = centroid_md5
        if _eff_cent_md5 is None and centroid_indices is not None:
            from file_io.wfn_basis import centroid_table_md5 as _vq_cent_md5
            _lat = centroid_lattice if centroid_lattice is not None else fft_grid
            _eff_cent_md5 = _vq_cent_md5(centroid_indices, _lat, fft_grid)
        _capture_bare_lr_channels(
            zeta_loader,
            q_frac=q_frac,
            bvec=bvec,
            cell_volume=cell_volume,
            sys_dim=sys_dim,
            mesh_xy=mesh_xy,
            lr_slots=lr_slots,
            lr_ch=lr_ch_bare,
            n_z=lr_n_z,
            centroid_md5=_eff_cent_md5,
            zeta_cutoff=zeta_cutoff,
            wfn_id=wfn_id,
        )

    if capture_vq_lr and int(sys_dim) == 2 and vq_lr_slots is not None and vq_lr_gvec is not None:
        _zcut_vq = float(
            zeta_cutoff if zeta_cutoff is not None
            else (
                getattr(zeta_loader, "zeta_cutoff_ry", None)
                if getattr(zeta_loader, "zeta_cutoff_ry", None) is not None
                else (bare_coulomb_cutoff_ry or 0.0)
            )
        )
        if hasattr(zeta_loader, "contract_v") and getattr(zeta_loader, "shell", None) is not None:
            from .lr_channels import capture_zeta_vq_lr as _capture_zeta_vq_lr
            _capture_zeta_vq_lr(
                zeta_loader,
                vq_lr_slots=vq_lr_slots,
                gvec_lr=vq_lr_gvec,
                q_frac=q_frac,
                bvec=bvec,
                cell_volume=cell_volume,
                n_z=vq_lr_n_z,
                zeta_cutoff_ry=_zcut_vq,
                mesh_xy=mesh_xy,
                adot=adot,
                q_storage=("ibz" if reduced else "full"),
            )
        elif hasattr(zeta_loader, "read_zeta_G_local"):
            from .lr_channels import capture_zeta_vq_lr_from_loader as _capture_zeta_vq_lr_disk
            _capture_zeta_vq_lr_disk(
                zeta_loader,
                vq_lr_slots=vq_lr_slots,
                gvec_lr=vq_lr_gvec,
                q_frac=q_frac,
                bvec=bvec,
                cell_volume=cell_volume,
                n_z=vq_lr_n_z,
                zeta_cutoff_ry=_zcut_vq,
                mesh_xy=mesh_xy,
                adot=adot,
                q_storage=("ibz" if reduced else "full"),
            )

    # Scalar initialization owns the last contraction of a live route-G
    # source. Its kept shell serves the head below; the fit factor does not
    # participate in the full-q unfold. Generic callers preserve reuse.
    if consume_fit_factor and hasattr(zeta_loader, 'release_fit_factor'):
        zeta_loader.release_fit_factor()

    from common.collectives import is_host_spill, restore_any_host_spill
    from symmetry_maps import unfold_isdf_operator
    if reduced:
        if _eff_keep_packed_v:
            n_log_b = int(_packed_basis.n_logical)
            perm_out, wraps_out = _packed_basis.pack_tables(
                np.asarray(perm)[:, :n_log_b],
                np.asarray(wraps)[:, :n_log_b, :],
            )
        else:
            perm_out, wraps_out = perm, wraps
        if retain_wedge:
            import dataclasses as _dc
            from symmetry_maps import QirrOperator, QirrTables
            _tables = QirrTables(
                irr, policy.unfold_sym_idx, q_frac, perm_out, wraps_out, policy.n_sym_spatial)
            if is_host_spill(V_q):
                _v_meta = jax.ShapeDtypeStruct(V_q.shape, V_q.dtype, sharding=V_q.sharding)
                V_q = _dc.replace(QirrOperator.from_tables(_v_meta, _tables), values=V_q)
            else:
                V_q = QirrOperator.from_tables(V_q, _tables)
        else:
            V_dev = restore_any_host_spill(V_q, consume=True) if is_host_spill(V_q) else V_q
            V_q = unfold_isdf_operator(
                V_dev, irr_idx=irr, sym_idx=policy.unfold_sym_idx,
                sym_perm=perm_out, L_table=wraps_out, q_irr_frac=q_frac,
                mesh_xy=mesh_xy, n_sym_spatial=policy.n_sym_spatial)
    return V_q, g0


def compute_head_channel_zeta(
    zeta_loader,
    *,
    kgrid: tuple[int, int, int],
    fft_grid: tuple[int, int, int],
    bvec: np.ndarray,
    cell_volume: float,
    mesh_xy: Mesh,
    sys_dim: int,
    bdot: np.ndarray | None = None,
    bare_coulomb_cutoff_ry: float | None = None,
    mc_average_vcoul_body: bool = True,
    sym=None,
    centroid_indices: np.ndarray | None = None,
    centroid_lattice=None,
    verbose: bool = True,
    return_wedge: bool = False,
):
    """The q != 0 Coulomb head channel, in the centroid basis, on the full BZ or IBZ wedge.

    Returns ``(g_head, table, full_to_irr_idx)`` where ``g_head`` is
    ``(n_q, k, n_rmu_padded)`` complex128 at ``P(None, None, 'x')`` (with
    ``n_q = n_q_ibz`` when ``return_wedge=True``, else ``n_q_full``) and
    ``table`` is the :class:`vcoul.HeadSlotTable` on the IBZ q-list.
    ``g_head[q, j, :]`` is ``zeta(q, mu, G_j)`` for the j-th slot attaining
    ``argmin |q+G|``, already multiplied by the tie mask — so padding
    columns, Γ, and any q whose head slot the bare-Coulomb cutoff zeroes are
    EXACT zeros and the projector

        P_q = sum_j conj(g_head[q, j]) (x) g_head[q, j]

    is the head-slot part of ``V_q`` divided by the value ``v_qG_table`` put
    there.  Consumed by ``gw.head_channel``; built only when a deck turns
    ``mc_average_placement`` on, which is why this is a second short read of
    the same ζ slabs rather than a third output of the V_q hot loop — the
    default V_q path stays byte-for-byte and compile-for-compile unchanged.

    Each selected source column is unfolded by
    ``symmetry_maps.unfold_isdf_one_leg`` with its actual parent Miller
    vector, including the centroid source gather, L phase, nonsymmorphic tau
    phase and measured antiunitary convention.  A tied set maps onto a tied
    set under the little group (``|q+G|`` is invariant), so the sum over
    columns is independent of their image ordering.
    """
    from .compute_vcoul import compute_v_q_per_G  # bootstrap, see the CC path

    del compute_v_q_per_G  # imported for the service-path bootstrap only

    if str(getattr(zeta_loader, 'zeta_layout', '')) != 'G_flat':
        raise ValueError(
            "compute_head_channel_zeta: zeta layout must be 'G_flat'; got "
            f"{getattr(zeta_loader, 'zeta_layout', None)!r}")

    (_q_int, q_irr_frac,
     full_to_irr_idx, full_to_irr_sym,
     sym_perm, L_table, use_ibz) = _resolve_ibz_q_list(
        sym=sym, centroid_indices=centroid_indices,
        kgrid=kgrid, lattice=centroid_lattice,
        context="head-channel zeta")
    n_q_ibz = int(q_irr_frac.shape[0])
    gvec_components = np.asarray(zeta_loader.gvec_components, dtype=np.int32)

    # THE SAME estimator object the V_q path builds — same seed, same draw
    # count, same centrosymmetrisation.  Built here rather than shared
    # because the two calls are in different stages and a deterministic pure
    # function is cheaper to rebuild than to thread.
    #
    # NOT GATED ON ``mc_average_vcoul_body``.  That flag decides whether the
    # average is substituted into V — i.e. what Sigma_X receives — and the
    # placement mode decides where the average lands in W.  Gating the head
    # function on the flag made ``mc_average_placement = bgw`` with the flag
    # off a silent no-op (<v> == v_c => r == 1), which is precisely the
    # "knob that quietly does nothing" failure this feature is supposed to
    # be immune to.  The flag is honoured where it belongs: in ``v_in_V``,
    # the value the production tile actually carries.
    v_head_fn = None
    if int(sys_dim) == 3:
        v_head_fn = _cached_v_head_miniBZ_fn_3d(
            kgrid, bvec, cell_volume, sys_dim=int(sys_dim))
    del mc_average_vcoul_body

    table = _head_slot_table(
        q_irr_frac, gvec_components, sys_dim=sys_dim, bvec=bvec,
        cell_volume=cell_volume, bdot=bdot, fft_grid=fft_grid,
        bare_coulomb_cutoff_ry=bare_coulomb_cutoff_ry, v_head_fn=v_head_fn)

    from runtime.padding import padded_mu_extent
    n_rmu_padded = padded_mu_extent(
        int(zeta_loader.n_rmu),
        int(mesh_xy.shape['x']) * int(mesh_xy.shape['y']))

    if hasattr(zeta_loader, 'contract_v'):
        # μ-batch ζ: the V_q pass kept these head slots (argmin |q+G|,
        # ``compute_all_V_q_g_flat``'s ``head_slots``); read them there
        # instead of re-forming the sphere.
        if zeta_loader.shell is None:
            raise ValueError(
                "compute_head_channel_zeta: the in-memory ζ has not run its "
                "V_q pass, so its head columns are not formed yet.")
        zeta_all = zeta_loader.shell            # (n_q_ibz, mu_pad, n_shell)
        take_sel = zeta_loader.head_columns(np.asarray(table.sel))
    else:
        # ponytail: this second consumer still reads every q at once (ζ_all/P
        # per rank); q-tile it through ``_make_read_q_tile`` like the V_q loop
        # if a deck with ``mc_average_placement`` or the metal q0 shift needs it.
        read_all = _make_read_q_tile(zeta_loader, n_rmu_padded, mesh_xy)
        zeta_all = read_all(0, n_q_ibz)           # (n_q_ibz, mu_pad, ngkmax)
        take_sel = np.asarray(table.sel)

    policy = None
    if use_ibz and not return_wedge:
        from .qgrid_symmetry import qgrid_trs_policy_for
        policy = qgrid_trs_policy_for(
            sym=sym, irr_idx_q=full_to_irr_idx,
            sym_idx_q=full_to_irr_sym, kgrid=tuple(kgrid),
            n_sym_spatial=int(np.asarray(sym_perm).shape[0]) // 2,
            context="head-channel one-leg")

    from common.collectives import device_put_process_local
    rep_sh = NamedSharding(mesh_xy, P(None, None))
    sel_dev = device_put_process_local(np.asarray(take_sel, dtype=np.int32), rep_sh)
    mask_dev = device_put_process_local(np.asarray(table.mask, dtype=np.complex128), rep_sh)
    take_cols, _ = _one_leg_take(mesh_xy)
    gathered = take_cols(zeta_all, sel_dev)       # (n_q_ibz, mu, k) at P(None, ('x','y'), None)
    del zeta_all
    # Fuse mask scaling, axis transpose and P(None, None, 'x') reshard over all j at once.
    masked = _head_cols_prepare(mesh_xy)(gathered, mask_dev)   # (n_q_ibz, k, mu)
    del gathered

    if use_ibz and not return_wedge:
        sel_arr = np.asarray(table.sel, dtype=np.int32)        # (n_q_ibz, k)
        source_g_all = np.take_along_axis(
            gvec_components, sel_arr[:, None, :], axis=2)      # (n_q_ibz, 3, k)
        unfold_all = _get_head_cols_unfold_jit(
            mesh_xy=mesh_xy, source_g_all=source_g_all,
            sym=sym, sym_idx=policy.unfold_sym_idx,
            sym_perm=sym_perm, L_table=L_table,
            q_irr_frac=q_irr_frac, kgrid=kgrid)
        g_head = unfold_all(masked)
        del masked
    else:
        g_head = masked
    if verbose and jax.process_index() == 0:
        live = np.asarray(table.v_bare) > 0.0
        eta = np.zeros_like(np.asarray(table.v_bare))
        eta[live] = (np.asarray(table.v_avg)[live]
                     / np.asarray(table.v_bare)[live] - 1.0)
        log.debug(f"  head channel: {int((table.mult > 0).sum())}/{n_q_ibz} IBZ q "
              f"carry a head slot, k={int(table.sel.shape[1])}, "
              f"tie histogram="
              f"{dict(zip(*[c.tolist() for c in np.unique(table.mult, return_counts=True)]))}")
        # Per-shell eta, printed as data rather than summarised: it is the
        # ONE input the whole rescale is a function of, it is directly
        # comparable to BerkeleyGW's own vcoul dumps, and a run whose log
        # carries it can be audited without re-running anything.
        for qi in np.nonzero(live)[0]:
            log.debug(f"    head slot q[{qi}] |q+G|^2={float(table.len2[qi]):.6f} "
                  f"mult={int(table.mult[qi])} v_c={float(table.v_bare[qi]):.6f} "
                  f"<v>={float(table.v_avg[qi]):.6f} eta={eta[qi]:.6f}")
    return g_head, table, full_to_irr_idx


__all__ = ["compute_all_V_q_g_flat", "_compute_V_q_g_flat_one_tile",
            "vq_tile_bytes",
            "_resolve_ibz_q_list", "_plan_vq_tiles", "_make_read_q_tile",
            "compute_head_channel_zeta"]
