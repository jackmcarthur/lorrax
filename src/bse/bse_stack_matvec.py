"""Batched trial-stack BSE matvec — one T-tensor alive regardless of n_trials.

``build_bse_stack_matvec`` returns a jitted

    matvec(X[n_trials, c, v, k], psi_c_X, psi_v_Y, psi_c_Y_cX, psi_v_X_vY,
           eps_c, eps_v, W_R, V_q0, *extra)  ->  out[n_trials, c, v, k]

for the TDA BSE (or RPA) Hamiltonian ``H = D + V - W`` (``D + V`` for RPA).

The exchange term (V) is fully **factorized** through the single-particle
wavefunctions — the 4-D pair amplitude ``M[k,c,v,μ]`` is never materialized.
For TDA, two compact 2-D slices ``psi_c_Y_cX`` (``P(None,'x',None,'y')``) and
``psi_v_X_vY`` (``P(None,'y',None,'x')``) feed the tiled encode/decode (fused
into the W-term ``shard_map`` when ``kernel='bse'`` so ``X_full``, ``R_a``, and
the final ``reduce_scatter_to_band_block`` are shared).  For full (non-TDA) BSE,
the coupling legs ``psi_c_Y`` / ``psi_v_X`` are already resident and sliced
rank-locally with zero collectives and zero extra resident arrays.

Why a stack matvec.  A matvec that carries the trial axis ``b`` on the
direct-term tensor ``T[b, μ, ν, t, s, k]`` holds ``n_trials · μ_loc · ν_loc ·
ns² · nk`` complex128 per device, linear in ``n_trials``.  Here the W-term body
is a ``lax.scan`` over the trial axis, so XLA reuses the body's scratch across
iterations and exactly ONE ``T``-family is alive regardless of ``n_trials``.  A
Python-unrolled loop or a ``fori_loop`` over trials inside ``jit`` would keep
``n_trials`` live ``T`` slots; the scan does not.

Inside the trial scan the W term is a sum over (μ, ν) blocks of the rank's
``W_R`` tile (``_blocked_w_term``, planned from the shapes by
``plan_w_blocks``): what one trial stores is one block's U, never the tile's,
and every outer-load handler call stays below 2^31 elements.  One block is the
unblocked program.  The design is ``docs/architecture/bse.md#the-matvec``.

The ``lax.scan`` bounds ``T``, not the ``shard_map``: the GSPMD twin below runs
the same scan with no ``shard_map`` and holds 450.01 MiB at ``n_trials=1``
against 450.10 MiB at ``n_trials=8`` (measured 2026-08-08).  The manual
``shard_map`` is kept for two reasons:

  1. BACKEND PORTABILITY of the decode collectives.  On a CPU mesh the SPMD
     partitioner emits ``all-reduce`` where the manual body issues
     ``psum_scatter`` — 2x the wire bytes on BOTH decode legs, with no flag in
     this build that fixes it.
  2. A GUARANTEE RATHER THAN A COINCIDENCE.  On GPU the partitioner reproduces
     the manual plan exactly (same 6 collectives, same bytes), but that is a
     property of this XLA build, not a contract it owes us.  The manual
     spelling cannot silently regress.

Exchange (V) is the B1 dense form (VERDICT.md): DENSE in (k,k'), encode k-SUMMED
into a k-free ζ-space density, decode broadcast at every k.  ``S,U`` are k-free
(tiny, ``n_trials × ν``) so the V term stays outside the scan, batched.

Shardings come from ``make_bse_shardings``; ``n_trials`` occupies the leading
axis of ``sh.X = P(None,'x','y',None)``.

The W-tile seam is the single line ``U = fft_k(W_R * ifft_k(T))``: ``W_R`` is a
shape-stable ``(μ_pad, ν_pad, nkx, nky, nkz)`` argument built ONCE outside the
matvec, so W(ω) / ladder buildouts pass a different ``W_R`` with no change to
encode/decode/scan.

The W term alone is :func:`make_w_term`; the TD-aGW interaction model
(``tdagw.model``) applies it to a density matrix with both orbital legs the
whole TD band window.

Consumers: ``bse_solve.solve_bse_sharded`` (the Davidson) and the Haydock recursion.  The full (non-TDA)
BSE runs on the same kernels: :func:`build_bse_stack_pair_matvec` is the coupling
block's applier, and :func:`build_bse_stack_matvec_full` is ``H [X; Y]`` as two
of its applications in one call (``bse_nontda``'s dense build).  ``bse_ring_comm.build_bse_ring_matvec_full`` is the
screening operator only (``w_ladder``, ``bse_w_exact``).
``bse_preconditioner.exchange_spin_weight`` owns the exchange weight for all.

THE COUPLING BLOCK, AND THE FUSION THAT PAYS FOR IT
---------------------------------------------------
``build_bse_stack_pair_matvec`` returns the SDY real-linear pair applier

    pair(X, s, ...)  =  A·X  +  s·B·conj(X)

with ``s = +1`` giving Shao-da Jornada-Yang's ``F(x) = Ax + Bx̄`` and ``s = -1``
giving their ``G(v) = Av - Bv̄`` (Algorithm 4, arXiv:1611.02348; the derivation
this implements is ``NONTDA_MATRIXFREE_DERIVATION.md`` §4.1).  ONE traced
program serves both, because ``s`` is a traced scalar argument.

The reason this is a pair applier and not two calls is an exact algebraic
identity that is specific to LORRAX's ISDF chain.  ``encode_A`` and ``encode_B``
differ ONLY in which orbital leg carries μ and which carries ν -- Henneke Eq.
4-3's ``j_c <-> j_v`` swap sits on the encode side alone -- so they produce
tensors of IDENTICAL shape ``(μ_loc, ν_loc, ns, ns, nk)`` and IDENTICAL sharding
``P('x','y',None,None,None)``, and both then pass through the SAME convolution
and the SAME decode.  Convolution and decode are linear, so

    W_A x + s·W_B x̄  =  decode( conv( encode_A(x) + s·encode_B(x̄) ) )

-- ONE FFT pair and ONE decode for both blocks instead of two.  Against
``KERNEL_DEEPDIVE`` §3.3's byte table that turns 2 x 5.257 GB into 5.733 GB, a
predicted **1.83x**, and it is the whole reason a non-TDA step costs 2.18
TDA-matvec units rather than 4.  It is an exact identity, not an approximation
-- but it is a contraction REASSOCIATION of a sum, so it is gated at 1e-12
relative against the unfused ring appliers rather than bit-exactly (the tree's
standard for this class, cf. the ``contract_bands_block_reshard`` note in
``bse_ring_comm.py``).

The exchange term fuses the same way and for the same reason (one ``V_q0``
solve, one factorized decode, shared ``R_a``/``R_b`` encodes — and at Q = 0
``S_B = conj(S_A)`` with zero extra contractions), and shares the W term's
``reduce_scatter_to_band_block``.  The diagonal ``D`` is applied ONCE, not
twice: ``B`` has no ``D`` term.
"""
from __future__ import annotations

import math
import weakref
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from jax import shard_map as _shard_map_fn
from lxkit import mark_varying, varying_axes
from lxkit import ordered_psum, ordered_psum_scatter

from common.collectives import gather_to_host
from common.contract_bands import reduce_scatter_to_band_block
from common.fft_helpers import (kconv_backend, klead_outer_decode_refusal, klead_outer_refusal,
                                make_local_kconv_klead, make_local_kconv_klead_outer,
                                make_local_kconv_klead_outer_decode)
from common.gpu_utils import device_budget_bytes
from runtime import tiles
from .bse_preconditioner import MASKED_PAIR_RY, exchange_spin_weight
from .bse_ring_comm import make_bse_shardings


#: Relative imaginary threshold below which static retarded ``W_R`` is compressed
#: to real ``float64`` (physically exact for static retarded chi^R(r,r',w=0) even
#: with magnetic SOC and no TRS).
_REAL_W_R_TOL = 1.0e-12


@lru_cache(maxsize=8)
def _w_r_is_real_fn(mesh_xy: Mesh, tol: float):
    """Cached sharded reduction returning a single boolean ``max|Im(W_R)| < tol * max|W_R|``."""
    def _local(w):
        mi = jnp.max(jnp.abs(jnp.imag(w)))
        ma = jnp.max(jnp.abs(w))
        mi = lax.pmax(mi, ("x", "y"))
        ma = lax.pmax(ma, ("x", "y"))
        return (ma == 0.0) | (mi < tol * ma)
    return jax.jit(
        _shard_map_fn(_local, mesh=mesh_xy,
                      in_specs=(P("x", "y", None, None, None),),
                      out_specs=P(), check_vma=False))


@lru_cache(maxsize=8)
def _w_r_to_real_fn(mesh_xy: Mesh):
    """Cached sharded ``W_R.real`` extraction (complex128 -> float64) on ``P('x','y',None,None,None)``."""
    wsh = NamedSharding(mesh_xy, P("x", "y", None, None, None))
    def _real(w):
        return jnp.real(w)
    return jax.jit(_real, in_shardings=(wsh,), out_shardings=wsh)


def maybe_real_w_r(W_R, mesh_xy: Mesh, *, tol: float = _REAL_W_R_TOL):
    """Compress a ``complex128`` ``W_R`` to ``float64`` when ``max|Im(W_R)| < tol * max|W_R|``.

    Static retarded ``W_R(r, r', w=0)`` is physically real even with magnetic SOC
    and broken time-reversal symmetry; halving its storage cuts HBM bandwidth in
    half, halves ``mid_l2`` multiply FLOPs, and shrinks the 8x8 staged V tile
    from 64 to 32 KiB (unlocking ``LRX_VSTAGE=1`` on A100).  Complex ``W_R``
    (finite-frequency or synthetic) is returned untouched.
    """
    if jnp.dtype(W_R.dtype) != jnp.dtype(jnp.complex128):
        return W_R
    is_real = _w_r_is_real_fn(mesh_xy, float(tol))(W_R)
    if bool(gather_to_host(is_real)):
        return _w_r_to_real_fn(mesh_xy)(W_R)
    return W_R


def _agreed_w_room_limit(budget) -> int:
    """Process-agreed byte ceiling for real ``W_R`` compression: ``min(cap, int(0.5 * agreed_room))``."""
    from lxkit import memory as _lx_memory

    cap = max((int(budget) // 3) if budget else 0, 256 << 20)
    if "budget" not in _lx_memory.run():
        from common.gpu_utils import resolve_device_budget_gb
        resolve_device_budget_gb()
    agreed_room = int(_lx_memory.room(bucketed=False))
    return min(cap, max(0, int(0.5 * agreed_room)))


def _safe_delete_array(arr) -> None:
    if isinstance(arr, jax.Array):
        try:
            if not arr.is_deleted():
                arr.delete()
        except Exception as exc:
            import logging
            logging.getLogger(__name__).debug("buffer delete ignored: %s", exc)


class _BseApplier:
    """Thin callable wrapper around the jitted BSE applier that auto-detects real ``W_R``.

    Forwards ``.lower`` / ``.trace`` and all other attributes directly to the
    underlying jitted function so abstract AOT pricing and lowering work unchanged.
    On concrete calls with a ``complex128`` ``W_R``, checks once per unique ``W_R``
    object whether ``max|Im(W_R)| / max|W_R| < 1e-12`` and dispatches on the real
    ``float64`` fast-path when it fits comfortably in agreed device room.
    """

    def __init__(self, fn, mesh_xy: Mesh, w_arg_idx: int):
        self._fn = fn
        self._mesh_xy = mesh_xy
        self._w_arg_idx = int(w_arg_idx)
        self._cached_w_src_ref = None
        self._cached_w_eff = None

    def _clear_w_cache(self):
        eff = self._cached_w_eff
        self._cached_w_src_ref = None
        self._cached_w_eff = None
        _safe_delete_array(eff)

    def _resolve_w(self, w):
        if not isinstance(w, jax.Array) or isinstance(w, jax.core.Tracer):
            return w
        if jnp.dtype(w.dtype) != jnp.dtype(jnp.complex128):
            # Already float64 (or another dtype): release any stale cached pair.
            if self._cached_w_eff is not None and self._cached_w_eff is not w:
                self._clear_w_cache()
            return w
        src_ref = self._cached_w_src_ref
        if src_ref is not None and src_ref() is w:
            return w if self._cached_w_eff is None else self._cached_w_eff
        self._clear_w_cache()
        local_bytes = int(w.nbytes) // max(int(self._mesh_xy.size), 1)
        limit = _agreed_w_room_limit(device_budget_bytes())
        eff = maybe_real_w_r(w, self._mesh_xy) if (local_bytes // 2) <= limit else w
        if eff is not w:
            # Hold only a weak reference to ``w`` and drop the converted ``eff``
            # as soon as the caller frees ``w`` (prevents HBM retention across
            # stages such as Davidson -> Haydock when plan caches keep appliers).
            self_ref = weakref.ref(self)

            def _on_src_gone(_dead_ref, _sr=self_ref):
                owner = _sr()
                if owner is not None and owner._cached_w_src_ref is _dead_ref:
                    owner._clear_w_cache()

            self._cached_w_src_ref = weakref.ref(w, _on_src_gone)
            self._cached_w_eff = eff
        else:
            # No extra buffer allocated; still avoid re-checking the same object.
            self._cached_w_src_ref = weakref.ref(w)
            self._cached_w_eff = None
        return eff

    def __call__(self, *args, **kwargs):
        if self._w_arg_idx < len(args):
            w = args[self._w_arg_idx]
            w_eff = self._resolve_w(w)
            if w_eff is not w:
                args = args[:self._w_arg_idx] + (w_eff,) + args[self._w_arg_idx + 1:]
        return self._fn(*args, **kwargs)

    def lower(self, *args, **kwargs):
        return self._fn.lower(*args, **kwargs)

    def trace(self, *args, **kwargs):
        return self._fn.trace(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._fn, name)


@lru_cache(maxsize=16)
def _slice_2d_psi_jit(mesh_xy: Mesh):
    """Cached zero-comm local slice ``(psi_c_Y, psi_v_X) -> (psi_c_Y_cX, psi_v_X_vY)``."""
    sh_c = NamedSharding(mesh_xy, P(None, "x", None, "y"))
    sh_v = NamedSharding(mesh_xy, P(None, "y", None, "x"))

    def _slice(pc_y, pv_x):
        return (
            lax.with_sharding_constraint(pc_y, sh_c),
            lax.with_sharding_constraint(pv_x, sh_v),
        )

    return jax.jit(_slice, out_shardings=(sh_c, sh_v))


def factorized_v_slices(data: dict, mesh_xy: Mesh):
    """Return ``(psi_c_Y_cX, psi_v_X_vY)`` at ``P(None,'x',None,'y')`` / ``P(None,'y',None,'x')``.

    Uses pre-sliced ``data["psi_c_Y_cX"], data["psi_v_X_vY"]`` when present;
    otherwise locally slices ``data["psi_c_Y"], data["psi_v_X"]`` with zero
    communication (or falls back to ``psi_c_X, psi_v_Y`` if coupling legs are absent).
    """
    pc = data.get("psi_c_Y_cX")
    pv = data.get("psi_v_X_vY")
    if pc is not None and pv is not None:
        return pc, pv
    pc_src = data.get("psi_c_Y")
    if pc_src is None:
        pc_src = data["psi_c_X"]
    pv_src = data.get("psi_v_X")
    if pv_src is None:
        pv_src = data["psi_v_Y"]
    return _slice_2d_psi_jit(mesh_xy)(pc_src, pv_src)


def _gather_trial_block(X):
    """(b, c_loc, v_loc, nk) → the WHOLE (b, c, v, nk) trial block, once.

    The trial vector is the smallest tensor in the chain (T carries two ζ
    axes, R one) and carries no ζ axis at all, so gathering IT — once per
    block, never per trial — keeps both ζ legs stationary in every encode.
    Per rank this holds ``b·c·v·nk·16`` bytes (Si 836c at P4: 49 KB per
    trial), the one replicated operand of the W term.
    """
    return lax.all_gather(lax.all_gather(X, "y", axis=2, tiled=True),
                          "x", axis=1, tiled=True)


def _scatter_trial_block(WX, mesh_xy):
    """Σ over the mesh of the (b, c, v, nk) decode partial → (b, c_x, v_y, nk).

    The ONE reduction of the W term per block (the slab-contraction
    primitive, ``common.contract_bands``): each rank's partial holds its
    (μ_loc, ν_loc) share of both decode sums.
    """
    return reduce_scatter_to_band_block(
        WX, px=int(mesh_xy.shape["x"]), py=int(mesh_xy.shape["y"]),
        row_axis=1, col_axis=2)


def _outer_trial_chunk_width(
    n_trials: int, nc: int, nv: int, nk: int, itemsize: int, *, n_live_x: int = 2,
) -> tuple[int, int]:
    """Return ``(bt_chunk, n_chunks)`` capping each live ``X_full``/``WX`` block at ``<= TILE_BYTES``."""
    v_x = max(1, int(nc) * int(nv) * int(nk) * max(1, int(itemsize)))
    cap = max(v_x, int(tiles.TILE_BYTES) * 2 // max(2, int(n_live_x)))
    if int(n_trials) <= 1 or int(n_trials) * v_x <= cap:
        return int(n_trials), 1
    bt_outer = max(1, min(int(n_trials), cap // v_x))
    n_chunks = -(-int(n_trials) // bt_outer)
    bt_chunk = -(-int(n_trials) // n_chunks)
    return bt_chunk, n_chunks


def _chunked_trial_apply(
    X, Yc, sc, *, nc: int, nv: int, nk: int, mesh_xy: Mesh, body_fn,
    dual_out: bool = False,
):
    """Chunk ``X_full`` gather + ``body_fn`` + ``WX`` scatter over trials when ``B * V_X > TILE_BYTES``."""
    n_trials = int(X.shape[0])
    bt_chunk, n_chunks = _outer_trial_chunk_width(
        n_trials, nc, nv, nk, int(jnp.dtype(X.dtype).itemsize),
        n_live_x=(4 if dual_out else 2),
    )
    if n_chunks == 1:
        if dual_out:
            if Yc is None:
                X_full = _gather_trial_block(X)
                Xb_full = jnp.conj(X_full)
            else:
                # Stack [X, Yc] -> ONE 2-collective gather instead of two separate 2-collective gathers.
                XY_full = _gather_trial_block(jnp.concatenate([X, Yc], axis=0))
                X_full, Xb_full = XY_full[:n_trials], XY_full[n_trials:]
            wr, wa = body_fn(X_full, Xb_full, sc)
            # Stack [wr, wa] -> ONE 2-collective reduce-scatter instead of two separate 2-collective scatters.
            w_scat = _scatter_trial_block(jnp.concatenate([wr, wa], axis=0), mesh_xy)
            return w_scat[:n_trials], w_scat[n_trials:]
        X_full = _gather_trial_block(X)
        if sc is None:
            return _scatter_trial_block(body_fn(X_full, None, None), mesh_xy)
        Xb_full = jnp.conj(X_full) if Yc is None else _gather_trial_block(Yc)
        return _scatter_trial_block(body_fn(X_full, Xb_full, sc), mesh_xy)

    if dual_out:
        def _chunk_step_dual(acc, c_idx):
            out_r, out_a = acc
            b0 = jnp.minimum(c_idx * jnp.int32(bt_chunk), jnp.int32(n_trials - bt_chunk))
            X_c = lax.dynamic_slice_in_dim(X, b0, bt_chunk, axis=0)
            sc_c = None if sc is None else lax.dynamic_slice_in_dim(sc, b0, bt_chunk, axis=0)
            if Yc is None:
                X_full_c = _gather_trial_block(X_c)
                Xb_full_c = jnp.conj(X_full_c)
            else:
                Yc_c = lax.dynamic_slice_in_dim(Yc, b0, bt_chunk, axis=0)
                XY_c = _gather_trial_block(jnp.concatenate([X_c, Yc_c], axis=0))
                X_full_c, Xb_full_c = XY_c[:bt_chunk], XY_c[bt_chunk:]
            wr_c, wa_c = body_fn(X_full_c, Xb_full_c, sc_c)
            w_scat_c = _scatter_trial_block(jnp.concatenate([wr_c, wa_c], axis=0), mesh_xy)
            out_r = lax.dynamic_update_slice_in_dim(out_r, w_scat_c[:bt_chunk], b0, axis=0)
            out_a = lax.dynamic_update_slice_in_dim(out_a, w_scat_c[bt_chunk:], b0, axis=0)
            return (out_r, out_a), None

        z0 = _rank_partial(jnp.zeros_like(X))
        (out_r, out_a), _ = lax.scan(_chunk_step_dual, (z0, z0), jnp.arange(n_chunks, dtype=jnp.int32), unroll=1)
        return out_r, out_a

    def _chunk_step(out_acc, c_idx):
        b0 = jnp.minimum(c_idx * jnp.int32(bt_chunk), jnp.int32(n_trials - bt_chunk))
        X_c = lax.dynamic_slice_in_dim(X, b0, bt_chunk, axis=0)
        X_full_c = _gather_trial_block(X_c)
        if sc is None:
            WX_c = body_fn(X_full_c, None, None)
        else:
            sc_c = lax.dynamic_slice_in_dim(sc, b0, bt_chunk, axis=0)
            Xb_full_c = (
                jnp.conj(X_full_c) if Yc is None
                else _gather_trial_block(lax.dynamic_slice_in_dim(Yc, b0, bt_chunk, axis=0))
            )
            WX_c = body_fn(X_full_c, Xb_full_c, sc_c)
        out_c = _scatter_trial_block(WX_c, mesh_xy)
        return lax.dynamic_update_slice_in_dim(out_acc, out_c, b0, axis=0), None

    out_init = _rank_partial(jnp.zeros_like(X))
    out, _ = lax.scan(_chunk_step, out_init, jnp.arange(n_chunks, dtype=jnp.int32), unroll=1)
    return out


# ===========================================================================
# The W term's collective schedule
# ===========================================================================
#
# The W term runs NO collective per trial (survey_C §C1, 2026-09-24).  The
# trial block X (b, c, v, nk) -- the smallest tensor in the chain, with no ζ
# axis -- is all-gathered over both mesh axes ONCE per block, both encodes
# build their partials with the full c and v locally, the decode contracts
# through this rank's μ_loc and ν_loc into a (b, c, v, nk) partial, and ONE
# reduce-scatter after the scan completes both sums
# (``common.contract_bands.reduce_scatter_to_band_block``).  This retires the
# per-trial 'x' pair (an all-gather of R and a psum_scatter of A, 426 KB per
# trial at P=64) WITHOUT the (n_trials, c, nk, ns, nu_loc) staging buffer that
# made hoisting that pair a vetoed memory-for-comm trade: the block-sized
# operands here are X-class, b·c·v·nk.  The price is the two small
# ζ-free GEMMs running over c_full instead of c_loc, (p_x-1)·v/(ns·μ_loc) of
# the encode's flops.  (Was: the 'y' pair hoisted per block since
# 2026-08-08, the 'x' pair per trial.)
#
# The permanent hoist does not change the number of live
# (nk, mu_loc, nu_loc, ns^2)-class intermediates, which stays at the one
# ``T_b`` family documented below.


# ===========================================================================
# The three stages of the W term, factored so the A block and the coupling
# block share them.  The Tamm-Dancoff matvec and the pair applier are ONE
# assembly (``_build_applier``, ``_make_w``): the Tamm-Dancoff trace is the
# pair's with the coupling encodes absent.  ``tests/test_bse_w_blocks.py``
# gates every route and block plan of both against an independent NumPy
# contraction.
# ===========================================================================

def _encode_T_A(X_b, psi_c_X, psi_v_Y):
    """A-block ISDF encode.  ``X_b`` (c_full, v_full, nk) -> T (nk,ns,μ_loc,ns,ν_loc).

    ``T[k,t,μ,s,ν] = Σ_c ψ^X_c[k,c,t,μ] Σ_v conj(ψ^Y_v[k,v,s,ν]) X[c,v,k]``.
    T is K-LEADING: the batched ZGEMM over k writes it in this order, so no
    T-sized transpose follows (the k-minor T of 2026-09-24 cost two per trial,
    one after this GEMM and one before the decode's).
    μ rides 'x' (from ``psi_c_X``), ν rides 'y' (from ``psi_v_Y``).  The trial
    block arrives WHOLE (gathered once per block by the caller), so both ζ
    legs are produced in stationary accumulators and nothing crosses the
    mesh here (survey_C §C1, reports/gwjax_algorithmic_upgrades_2026-09-24).
    """
    R = jnp.einsum("kvsN,cvk->kcsN", jnp.conj(psi_v_Y), X_b)   # (nk,c_full,ns,ν_loc)
    return jnp.einsum("kctM,kcsN->ktMsN", psi_c_X, R)


def _encode_T_B(Xb_b, psi_c_Y, psi_v_X):
    """Coupling-block ISDF encode -- the c<->v leg swap (Henneke Eq. 4-3).

    ``T[k,t,μ,s,ν] = Σ_v ψ^X_v[k,v,t,μ] Σ_c conj(ψ^Y_c[k,c,s,ν]) X[c,v,k]``,
    ``Xb_b`` arrives WHOLE, (c_full, v_full, nk) — gathered once per block by
    the caller — so BOTH ζ legs stay stationary and nothing crosses the mesh
    here.  The legs
    swap but the SHARDING does not: μ still rides 'x' (now from
    ``psi_v_X``) and ν still rides 'y' (now from ``psi_c_Y``), so this T is
    add-compatible with ``_encode_T_A``'s with no collective and no
    resharding.  That is the fusion's precondition
    and it holds because LORRAX uses ONE ζ set for both legs (unlike Henneke's
    separate N_μ^vv / N_μ^cc / N_μ^vc).
    """
    # NEVER ring or gather a PARTIAL CONTRACTION along an axis its own ζ shard
    # lives on.  ``R`` carries ν on 'y' (it comes from ``psi_c_Y``) as well as
    # v on 'y', so ``all_gather(R, "y", axis=v)`` concatenates tiles whose ν
    # shards differ: every 'y' rank then files its neighbours' ζ tiles against
    # its own ν shard.  That was the 2026-08-08 K^d_B defect -- silent at P=1
    # (a one-rank gather is the identity) and worth two thirds of the coupling
    # correction at 2x2.  The communication goes on the TRIAL VECTOR instead,
    # which carries no ζ axis at all: gather ``Xb`` on 'y' as well as 'x', so
    # μ and ν are both produced into stationary accumulators and never travel.
    #
    # This mirrors ``bse_ring_comm._encode_T_B_gather`` / ``_ring_sum_B_encode``
    # from fix/kdb-zeta-sharding-2026-08-08 @ 443a23fe (FIX_kdb_sharding.md);
    # the port carried that file's defect here, so it takes that file's fix.
    # X is the smallest tensor in the chain -- T carries TWO ζ axes, R carries
    # one -- so this takes the T- and R-sized tensors off the wire entirely.
    R = jnp.einsum("kcsN,cvk->kvsN", jnp.conj(psi_c_Y), Xb_b)  # (nk,v_full,ns,ν_loc)
    return jnp.einsum("kvtM,kvsN->ktMsN", psi_v_X, R)


def _w_r_kminor(W_R):
    """The rank's ``W_R`` tile (μ_loc, ν_loc, kx, ky, kz) -> (μ_loc, ν_loc, nk): a reshape.

    The outer load reads the stored kernel k-minor, so its route makes no transpose
    (``_w_r_klead`` is the XLA route's, 0.88 ms and a 537 MB copy per call on CrI3 8x8).
    """
    return W_R.reshape(W_R.shape[0], W_R.shape[1], -1)


def _w_r_klead(W_R):
    """The rank's ``W_R`` tile (μ_loc, ν_loc, kx, ky, kz) -> k-leading (nk, μ_loc, ν_loc).

    Once per matvec call, outside the trial scan: callers keep building W_R
    k-minor (``make_kfft_kminor``), the conv's kernel is read k-leading.
    """
    mu_loc, nu_loc = W_R.shape[0], W_R.shape[1]
    return jnp.moveaxis(W_R.reshape(mu_loc, nu_loc, -1), -1, 0)


def _xla_conv(kconv, T_b, W_Rk, *, cast_real_w: bool = False):
    """``U_b = fftn_ortho(ifftn_ortho(T_b) · W_R)``: the k-convolution of an XLA-built T.

    ``(1/Nk) fft_k(W_R · ifft_k-unnormalised(T_b))`` as ONE in-place call of the
    k-convolution router's local k-LEADING factory, ``kconv``
    (``make_local_kconv_klead``: nvidia-mathdx mode 2 on CUDA, the pass Σ's τ
    kernel runs; the plan route on cpu).  Both norm factors are one folded
    constant inside it; ``W_Rk`` is ``W_R`` already in R space
    (``bse_gmres.ensure_W_R``), read k-leading (``_w_r_klead``).

    THIS IS AN FFT AND IT STAYS AN FFT.  A dense (nk x nk) DFT contraction gives
    the same numbers and measured 2.3x faster on this deck, and it was REMOVED
    on 2026-07-31 by owner directive: the dense form is O(nk^2) where the FFT is
    O(nk log nk), so it is a win only because nk = 16 here and it inverts at the
    thousand-k-point sizes LORRAX is being built for.  Do not reintroduce it,
    under any name, on any measurement.  If the k-transform is a bottleneck the
    answer is a better FFT library, never a denser algorithm.
    """
    if cast_real_w and not jnp.iscomplexobj(W_Rk):
        W_Rk = W_Rk.astype(T_b.dtype)
    return kconv(T_b, W_Rk)                                       # in place on T_b


def _decode_tm(U_b, psi_c_X):
    """The decode's (t, μ) contraction, ``A[k,c,s,ν] = Σ_{t,μ} conj(ψ^X_c[k,c,t,μ]) U_b[k,t,μ,s,ν]``.

    ``U_b`` (nk, ns, μ_b, ns, ν_b), k-leading, and ``psi_c_X`` (nk, c_full, ns, μ_b) give
    (nk, c_full, ns, ν_b): this rank's partial over its μ block, a batched ZGEMM over k.
    (t, μ) runs first on every route, including the fused load's store: contracting the
    smaller band set first saves flops only once the decode is compute-bound (it reads U
    at ~69% of HBM today, 1.96 against 1.98 ms either order on CrI3 8x8), and the
    (s, ν)-first order moved Haydock ε₂ by 1.0e-6 against 4e-7 for this one (BSEMAX,
    claims ledger).
    """
    return jnp.einsum("kctM,ktMsN->kcsN", jnp.conj(psi_c_X), U_b)


def _decode_v(A, psi_v_Y, sqrt_nk):
    """The decode's (s, ν) contraction, ``(WX)[c,v,k] = (1/√Nk) Σ_{s,ν} ψ^Y_v[k,v,s,ν] A[k,c,s,ν]``.

    ``A`` (nk, c_full, ns, ν_b) from :func:`_decode_tm` or the fused load's store and
    ``psi_v_Y`` (nk, v_full, ns, ν_b) give (c_full, v_full, nk): this rank's partial over
    its (μ, ν) tile.  The decode contracts through this rank's μ_loc and ν_loc only; the
    caller completes both sums with one reduce-scatter per trial block after the scan, so
    no collective runs per trial.
    """
    WXcv = jnp.einsum("kvsN,kcsN->cvk", psi_v_Y, A)             # (c_full, v_full, nk)
    return WXcv / sqrt_nk


def _decode_v_batch(A, psi_v_Y, sqrt_nk):
    """Batched decode's (s, ν) contraction: ``A`` (bt, nk, c_full, ns, ν_b) -> (bt, c_full, v_full, nk)."""
    return jnp.einsum("kvsN,bkcsN->bcvk", psi_v_Y, A) / sqrt_nk


# ===========================================================================
# The TDA W term on the outer-product load (BSEMAX, 2026-09-26)
# ===========================================================================
#
# T[k,t,μ,s,ν] = Σ_c ψ^X_c Σ_v conj(ψ^Y_v) X is a rank-K sum per k with K = min(n_c, n_v), and
# it is the largest object of the matvec (2.15 GB per rank per trial on CrI3 8x8 at P4) while
# its encode does ~7 flop per byte of T written.  The router's outer factory
# (``make_local_kconv_klead_outer``) forms T in shared memory on the convolution's load from
# its two legs, ``T = Σ_K L[k,t,μ,K] R[k,K,s,ν]``, so T is never written or read: the encode
# ZGEMM and one of the convolution's two T-sized HBM passes are gone.  The legs contract over
# K = min(n_c, n_v) (8.6 against 15.0 GFLOP per trial on CrI3; the load's fp64 tensor-core
# K-sum reproduces the batched ZGEMM of the same order bit for bit).  U is unchanged
# (k-leading), and ``_decode`` reads it exactly as the XLA route does.


def _outer_legs(X_b, psi_c_X, psi_v_Y):
    """``(L, R, conj_r)`` with ``T = Σ_K L[k,t,μ,K] R'[k,K,s,ν]``, K = min(n_c, n_v),
    ``R' = conj(R)`` when ``conj_r`` else ``R``.

    n_v <= n_c: ``L = Σ_c ψ^X_c X`` (nk, ns, μ_loc, n_v), ``R' = conj(ψ^Y_v)`` read from
    ``ψ^Y_v`` itself (``conj_r``: no conjugated copy).
    n_c <  n_v: ``L = ψ^X_c`` moved K-minor (nk, ns, μ_loc, n_c), ``R' = Σ_v conj(ψ^Y_v) X``.
    """
    if psi_v_Y.shape[1] <= psi_c_X.shape[1]:
        return jnp.einsum("kctM,cvk->ktMv", psi_c_X, X_b), psi_v_Y, True
    return (jnp.moveaxis(psi_c_X, 1, -1),
            jnp.einsum("kvsN,cvk->kcsN", jnp.conj(psi_v_Y), X_b), False)


def _outer_legs_B(Xb_b, psi_c_Y, psi_v_X):
    """The coupling block's ``(L, R)``: ``T_B = Σ_K L R`` with K = min(n_c, n_v).

    ``T_B[k,t,μ,s,ν] = Σ_v ψ^X_v[k,v,t,μ] Σ_c conj(ψ^Y_c[k,c,s,ν]) Xb[c,v,k]``
    (``_encode_T_B``'s leg swap).  n_v <= n_c: ``L = ψ^X_v`` K-minor, ``R = Σ_c
    conj(ψ^Y_c) Xb``; else ``L = Σ_v ψ^X_v Xb``, ``R = conj(ψ^Y_c)``.  Same μ-on-'x',
    ν-on-'y' layout as ``_outer_legs``, so the two concatenate along K.
    """
    if psi_v_X.shape[1] <= psi_c_Y.shape[1]:
        return (jnp.moveaxis(psi_v_X, 1, -1),
                jnp.einsum("kcsN,cvk->kvsN", jnp.conj(psi_c_Y), Xb_b))
    return (jnp.einsum("kvtM,cvk->ktMc", psi_v_X, Xb_b), jnp.conj(psi_c_Y))


def _make_outer_router(mesh_xy, kgrid):
    """``route(rank) -> conv | None``: the outer kconv call when it serves this mesh and grid, else None.

    Decided at trace time and announced once per (route, K); K is the leg rank the call
    will pass (min(n_c, n_v), doubled for the fused coupling pair).
    """
    from ffi.gate import announce_once, mesh_ffi_platform
    built = {}

    def route(rank):
        # The plan/XLA compositions materialize T and U; only native outer
        # handlers can use the no-T/no-U memory plan.  ROCm's handler has its
        # own capability check even though its router backend is named XLA.
        backend = kconv_backend(mesh_xy, kgrid)
        materialized = (backend == "plan" or
                        (backend == "xla" and mesh_ffi_platform(mesh_xy) != "ROCM"))
        why = (f"the {backend} backend materializes T and U" if materialized else
               klead_outer_refusal(mesh_xy, kgrid))
        announce_once(("bse", "w_term_route", rank, why is None),
                      "[bse] W term: " + ("outer-product load (T never stored)" if why is None
                                          else "XLA encode + k-conv: " + why)
                      + f", K = {rank}")
        if why is not None:
            return None
        if "conv" not in built:
            built["conv"] = make_local_kconv_klead_outer(mesh_xy, kgrid, norm="ortho")
        return built["conv"]
    return route


def _w_route_tag(mesh_xy: Mesh, kgrid) -> tuple:
    """Hashable cache tag capturing the active k-convolution backend and native-outer route."""
    from ffi.gate import mesh_ffi_platform
    kg = tuple(int(v) for v in kgrid)
    backend = kconv_backend(mesh_xy, kg)
    plat = mesh_ffi_platform(mesh_xy)
    return (backend, plat, klead_outer_refusal(mesh_xy, kg))


def _w_route(route, rank, mesh_xy, kgrid, n_c, *, operand_dtypes):
    """``(name, conv, fused)``: ``'fused'`` (no T/U stored) or ``'xla'`` fallback."""
    from ffi.gate import announce_once
    if (not operand_dtypes
            or any(jnp.dtype(d) != jnp.dtype(jnp.complex128) for d in operand_dtypes[:-1])
            or jnp.dtype(operand_dtypes[-1]) not in (jnp.dtype(jnp.complex128), jnp.dtype(jnp.float64))):
        announce_once(("bse", "w_term_dtype", tuple(map(str, operand_dtypes))),
                      "[bse] W term: XLA encode + k-conv (native outer operands require complex128)")
        return "xla", None, None
    conv = route(rank)
    if conv is None:
        return "xla", None, None
    why = klead_outer_decode_refusal(mesh_xy, kgrid, n_c)
    announce_once(("bse", "w_term_decode", why is None),
                  "[bse] W term decode: " + ("fused into the outer load's store (U never stored)"
                                             if why is None else "XLA fallback: " + why))
    if why is not None:
        return "xla", None, None
    return "fused", conv, make_local_kconv_klead_outer_decode(mesh_xy, kgrid, norm="ortho")


def _w_layout(name):
    """The route's view of a ``W_R`` block (μ_b, ν_b, kx, ky, kz): k-minor for fused, k-leading for XLA."""
    return _w_r_klead if name == "xla" else _w_r_kminor


def _fused_decode(fused, L, R, W, pc, pc_t, conj_r):
    """The fused load's A (nk, c_full, ns, ν_b): ``pc_t`` is ψ^X_c tiled once per call
    (the whole tile), else this block's ``pc`` is tiled here."""
    prep, apply = fused
    return _rank_partial(apply(L, R, W, prep(pc) if pc_t is None else pc_t, conj_r=conj_r))


def _batch_legs_pair(psi_l, psi_r, X_b, *, swap_cv: bool, conj_r_val: bool = True):
    """Build batched ``(L, R, r_is_inv)`` for T_A (``swap_cv=False``) or T_B (``swap_cv=True``)."""
    if int(psi_r.shape[1]) <= int(psi_l.shape[1]):
        L = jnp.einsum("kvtM,bcvk->bktMc" if swap_cv else "kctM,bcvk->bktMv", psi_l, X_b)
        return L, (jnp.conj(psi_r) if conj_r_val else psi_r), True
    R = jnp.einsum("kcsN,bcvk->bkvsN" if swap_cv else "kvsN,bcvk->bkcsN", jnp.conj(psi_r), X_b)
    return jnp.moveaxis(psi_l, 1, -1), R, False


def _fused_block_batch_A(fused, xs_batch, mu_i, nu_j, W_ij, pc_t, inv_leg=None):
    """Batched fused TDA decode over ``bt`` trials, reusing hoisted ``pc_t`` and trial-invariant leg."""
    prep, apply = fused
    pc_t = prep(mu_i[0]) if pc_t is None else pc_t
    L, R, r_inv = _batch_legs_pair(mu_i[0], nu_j[0], xs_batch[0], swap_cv=False, conj_r_val=False)
    if r_inv:
        return _rank_partial(apply(L, R if inv_leg is None else inv_leg, W_ij, pc_t,
                                   conj_r=True, r_tiled=(inv_leg is not None)))
    return _rank_partial(apply(L if inv_leg is None else inv_leg, R, W_ij, pc_t,
                               conj_r=False, l_tiled=(inv_leg is not None)))


def _fused_block_batch_AB(
    fused, xs_batch, mu_i, nu_j, W_ij, pc_t, inv_leg=None,
    *, dual_decode: bool = False, pv_t_a=None,
):
    """Batched fused coupling-pair decode over ``bt`` trials, reusing hoisted ``pc_t``, ``W_ij``, and ``inv_leg``.

    When ``dual_decode=True`` (physical R/A density screening), reuses the exact
    same concatenated ``(L_in, R_in)`` legs and ``W_ij`` to decode both the
    resonant bra ``pc_t`` and antiresonant bra ``pv_t_a``.
    """
    prep, apply = fused
    pc_t = prep(mu_i[0]) if pc_t is None else pc_t
    X_batch, Xb_batch, s_batch = xs_batch
    bt = int(X_batch.shape[0])
    Xb_s = Xb_batch if s_batch is None else (Xb_batch * s_batch[:, None, None, None])
    La, Ra, ra_inv = _batch_legs_pair(mu_i[0], nu_j[0], X_batch, swap_cv=False)
    Lb, Rb, rb_inv = _batch_legs_pair(mu_i[1], nu_j[1], Xb_s, swap_cv=True)
    if ra_inv and rb_inv:
        L_in = jnp.concatenate([La, Lb], axis=-1)
        R_in = jnp.concatenate([Ra, Rb], axis=1) if inv_leg is None else inv_leg
        kw = dict(conj_r=False, r_tiled=(inv_leg is not None))
    elif not ra_inv and not rb_inv:
        L_in = jnp.concatenate([La, Lb], axis=-1) if inv_leg is None else inv_leg
        R_in = jnp.concatenate([Ra, Rb], axis=2)
        kw = dict(conj_r=False, l_tiled=(inv_leg is not None))
    else:
        La = La if ra_inv else jnp.broadcast_to(La[None], (bt,) + La.shape)
        Ra = jnp.broadcast_to(Ra[None], (bt,) + Ra.shape) if ra_inv else Ra
        Lb = Lb if rb_inv else jnp.broadcast_to(Lb[None], (bt,) + Lb.shape)
        Rb = jnp.broadcast_to(Rb[None], (bt,) + Rb.shape) if rb_inv else Rb
        L_in = jnp.concatenate([La, Lb], axis=-1)
        R_in = jnp.concatenate([Ra, Rb], axis=2)
        kw = dict(conj_r=False)
    A_r = _rank_partial(apply(L_in, R_in, W_ij, pc_t, **kw))
    if not dual_decode:
        return A_r
    pv_t = prep(mu_i[1]) if pv_t_a is None else pv_t_a
    A_a = _rank_partial(apply(L_in, R_in, W_ij, pv_t, **kw))
    return A_r, A_a


# ===========================================================================
# The W term over (μ, ν) blocks
# ===========================================================================
#
# T, U and W_R are (μ, ν)-local: T is an outer product per k in its two ζ legs, the
# k-convolution acts on each (t, μ, s, ν) column with its own W_R[μ, ν, ·], and the decode
# sums over μ and ν.  So the W term is an exact sum over (μ, ν) blocks of the rank's tile
# (``_blocked_w_term``), and the block -- not the tile -- bounds what is stored per trial.
# That is what lifts the two size limits of the unblocked program: the stored U (T in place)
# of the routes that keep it is nk·ns²·μ_loc·ν_loc complex128 per trial (130 GB per rank at
# CrI3 30x30, N_μ 3000, P4), and every operand of the outer-load handlers must stay below 2^31
# elements (their 32-bit offsets; the unfused CrI3 8x8, 42v x 30c, N_μ 6000, P4 U is 2.30e9).

#: Every operand of an outer-load handler call holds fewer elements than this: the loads
#: index from per-tile 64-bit bases with 32-bit offsets (``kconv_outer_cuda_ffi.cc``,
#: "an operand holds >= 2^31 elements").  XLA and mathdx mode 2 index with 64 bits.
_HANDLER_ELEMENTS = 1 << 31


def _block_width(b, n):
    """``b`` floored to a multiple of 8 (at least 8), or the whole axis ``n`` when ``b >= n``."""
    return n if b >= n else min(n, max(8, b // 8 * 8))


def _balanced(b, n):
    """``(width, count)``: ``count = ceil(n / b)`` blocks of the narrowest multiple of 8 that
    still covers ``n``, so the clamped last block overlaps its neighbour least."""
    count = -(-n // b)
    if count == 1:
        return n, 1
    even = -(-n // count)                               # ceil(n / count)
    return min(b, -(-even // 8) * 8), count


def plan_w_blocks(route, *, nk, ns, mu_loc, nu_loc, n_c, rank):
    """The (μ, ν) blocks of one rank's W term, ``((bm, nm), (bn, nn))``, from shapes alone.

    Parameters
    ----------
    route : {'fused', 'xla'}
        The W term's route (:func:`_w_route`).
    nk : int
        Full-zone k points of the convolution's grid.
    ns : int
        Spinor components of ψ (1 or 2).
    mu_loc, nu_loc : int
        This rank's tile of ``W_R``, ``N_μ,pad / p_x`` by ``N_μ,pad / p_y``.
    n_c : int
        Bands of the decode's left leg ψ^X_c (the TD window on the TD-aGW model).
    rank : int
        The outer load's K: ``min(n_c, n_v)``, twice that for the fused coupling pair.

    Returns
    -------
    ((bm, nm), (bn, nn)) : tuple
        Block widths and counts on μ and ν; ``nm·nn = 1`` is the whole tile.

    Every rank derives the same plan without a collective, and no result depends on the
    device budget (TASTE 96, ``docs/architecture/decisions.md#fixed-tile``):

    * The routes that store U (``xla``, whose T is U in place) take the largest
      square-ish block whose U block and W_R block, ``16·nk·(ns² + 1)·bm·bn`` B, fit one fixed
      tile (``runtime.tiles.TILE_BYTES``, 1 GiB); a width is a multiple of 8 (the kernels'
      8 x 8 (μ, ν) tile) or the whole axis.  The ``fused`` route stores neither T nor U (its
      handler bounds its own scratch at U/16, ns²/16 of the resident W_R tile), so its tile
      stays whole.
    * Every operand of a block's handler call -- the U block, the legs and their fragment
      tiles, the W_R block, the decoded A -- holds fewer than 2^31 elements: the wider width
      halves until it does.  An 8 x 8 block that still breaks the rule refuses
      (``GATE bse_w_block_operand``).
    """
    if route not in ("fused", "xla"):
        raise ValueError(f"plan_w_blocks: route must be 'fused' or 'xla', got {route!r}")
    nk, ns, mu_loc, nu_loc, n_c, rank = (int(v) for v in (nk, ns, mu_loc, nu_loc, n_c, rank))
    h = -(-rank // 4)                                    # K in the load's m8n8k4 chunks

    def largest_operand(bm, bn):                         # elements of the call's largest operand
        if route == "xla":
            return 0
        xb, yb, mb = -(-bm // 8), -(-bn // 8), -(-n_c // 8)   # V, Pc, L, R fragments, A
        return max(bm * bn * nk, ns * xb * nk * mb * 64, ns * xb * nk * h * 32,
                   ns * yb * nk * h * 32, nk * n_c * ns * bn)

    if route == "fused":
        bm, bn = mu_loc, nu_loc
    else:
        cells = tiles.tile_units(16 * nk * (ns * ns + 1), mu_loc * nu_loc,
                                 floor=min(64, mu_loc * nu_loc))
        bn = _block_width(math.isqrt(cells), nu_loc)
        bm = _block_width(cells // bn, mu_loc)
        bn = _block_width(cells // bm, nu_loc)           # a narrow μ tile hands its room to ν
    while largest_operand(bm, bn) >= _HANDLER_ELEMENTS:
        if bm <= 8 and bn <= 8:
            raise ValueError(
                f"GATE bse_w_block_operand: got an {bm} x {bn} (mu x nu) W-term block whose "
                f"{route} handler call holds {largest_operand(bm, bn)} elements in one operand "
                f"(nk = {nk}, ns = {ns}, n_c = {n_c}, K = {rank}); want < 2^31 = {_HANDLER_ELEMENTS} "
                f"(the outer load's 32-bit offsets); why: no block of this k grid fits the handler; "
                f"fix: a coarser k grid, fewer bands in the window, or the XLA route "
                f"(docs/architecture/bse.md#the-matvec)")
        if bm >= bn:
            bm = _block_width((bm + 1) // 2, mu_loc)
        else:
            bn = _block_width((bn + 1) // 2, nu_loc)
    return _balanced(bm, mu_loc), _balanced(bn, nu_loc)


def _remaining_room_bytes(memory_mod=None) -> float:
    """Remaining device room (``memory.room(bucketed=False)``), falling back to
    ``device_budget_bytes()`` when a mocked memory module omits ``room`` or leaves
    ``memory.run()`` unpopulated."""
    from common import gpu_utils
    if memory_mod is None:
        from lxkit import memory as memory_mod
    budget = gpu_utils.device_budget_bytes()
    run_info = memory_mod.run() if hasattr(memory_mod, "run") else None
    if hasattr(memory_mod, "room") and (run_info is None or "budget" in run_info):
        return memory_mod.room(bucketed=False)
    return budget


def _w_plan(name, rank, W_R, mu, nu, *, room_bytes=None):
    """The trace's block plan (:func:`plan_w_blocks`), announced once and priced.

    The price is the W term's per-rank live set: the resident ``W_R`` tile and ψ legs, and per
    trial the route's block transients (the stored U, the laid-out ``W_R`` block, A and its
    accumulator, the outer load's legs, the fused handler's scratch at most U/16).  It is
    booked to the open section (``lxkit.memory.book``) and admitted against remaining device
    room (``memory.room(bucketed=False)``; ``lxkit.memory.admit``: over it, one warning); it
    never sizes the blocks.
    """
    from ffi.gate import announce_once
    mu_loc, nu_loc = int(W_R.shape[0]), int(W_R.shape[1])
    nk = int(np.prod(W_R.shape[2:]))
    n_c, ns = int(mu[0].shape[1]), int(mu[0].shape[2])
    plan = plan_w_blocks(
        name, nk=nk, ns=ns, mu_loc=mu_loc, nu_loc=nu_loc,
        n_c=n_c, rank=rank,
    )
    (bm, nm), (bn, nn) = plan
    whole = nm * nn == 1
    w_elem = int(W_R.dtype.itemsize)
    cells = 16 * nk * bm * bn                                      # one complex128 (μ, ν, k) block
    w_cells = w_elem * nk * bm * bn
    resident = w_elem * nk * mu_loc * nu_loc + 16 * sum(int(np.prod(a.shape)) for a in mu + nu)
    stored = 0 if name == "fused" else ns * ns * cells             # U (T in place on 'xla')
    layout = 0 if (whole and name != "xla") else w_cells           # the laid-out W_R block
    decoded = 16 * nk * n_c * ns * bn * (1 if whole else 2)        # A and its accumulator
    legs = 0 if name == "xla" else 16 * nk * ns * 4 * -(-rank // 4) * (bm + bn)
    scratch = ns * ns * cells // 16 if name == "fused" else 0
    price = resident + stored + layout + decoded + legs + scratch
    gb = lambda v: f"{v / 1e9:.3g} GB"
    announce_once(("bse", "w_term_blocks", name, plan),
                  "[bse] W term blocks: " + (f"whole tile {mu_loc} x {nu_loc} (mu_loc x nu_loc)"
                                             if whole else
                                             f"{nm} x {nn} blocks of {bm} x {bn} in the {mu_loc} x "
                                             f"{nu_loc} (mu_loc x nu_loc) tile")
                  + (f", U block {gb(stored)} (tile {gb(tiles.TILE_BYTES)})" if stored else "")
                  + f"; W term {gb(price)}/rank")
    from lxkit import memory
    priced = memory.priced(price, "bse W term blocks (closed form)")
    memory.book(priced)
    admit_room = _remaining_room_bytes(memory) if room_bytes is None else room_bytes
    memory.admit("bse.w_term", priced, admit_room)
    return plan


def _take_block(arrays, i, b, n):
    """Block ``i`` (traced) of width ``b`` along the LAST axis, of length ``n``, of each array; and its start.

    The block starts at ``min(i·b, n − b)``: the last block is clamped to end at ``n``, and the
    rows it shares with block ``i − 1`` (those below ``i·b``) are zeroed, so every row of the
    axis is live in exactly one block.  When ``n % b == 0`` (static trace-time check), no
    overlap exists and ``jnp.where(keep, ...)`` is omitted.
    """
    start = jnp.minimum(i * b, n - b)
    if int(n) % int(b) == 0:
        return tuple(lax.dynamic_slice_in_dim(a, start, b, axis=a.ndim - 1)
                     for a in arrays), start
    keep = jnp.arange(b) >= i * b - start
    return tuple(jnp.where(keep, lax.dynamic_slice_in_dim(a, start, b, axis=a.ndim - 1), 0)
                 for a in arrays), start


def _w_block(W_R, m0, n0, bm, bn):
    """The (μ, ν) block of the rank's ``W_R`` tile at ``(m0, n0)``, ``(bm, bn, kx, ky, kz)``.

    Sliced from the tile's 2-D ``(μ_loc, ν_loc·nk)`` view, so that no layout of the sliced array
    turns the block's k-leading relayout (:func:`_w_r_klead`) into a bitcast.  Sliced 5-D, XLA's
    GPU layout assignment meets the k-leading kernel operand by giving the loop-invariant tile a
    k-major layout ahead of the scans -- one transposed copy of the WHOLE tile, 32.4 GB per rank at
    CrI3 30x30, N_μ 3000, P4, the module the AOT gate refused at 98.5 GB (buffer assignment,
    2026-10-16).  From the 2-D view the transpose stays a block-sized copy inside the step.
    """
    mu_loc, nu_loc = int(W_R.shape[0]), int(W_R.shape[1])
    kshape = tuple(int(n) for n in W_R.shape[2:])
    nk = math.prod(kshape)
    flat = W_R.reshape(mu_loc, nu_loc * nk)
    return lax.dynamic_slice(flat, (m0, n0 * nk), (bm, bn * nk)).reshape((bm, bn) + kshape)


def _xla_trial_batch_plan(
    n_trials: int,
    *,
    nk: int,
    ns: int,
    bm: int,
    bn: int,
    n_c: int,
    n_v: int = 0,
    coupling: bool = False,
    dual_decode: bool = False,
    tile_bytes: int | None = None,
) -> tuple[int, bool]:
    """Choose ``(bt, use_ktmbs)`` for the XLA W-term keeping exact ``(bm, bn)`` blocks.

    * ``use_ktmbs=True``: right-axis batched ``T = (nk, ns, bm, bt*ns, bn)`` matches both
      cuBLAS ZGEMM ``(k, t*M, c) @ (k, c, b*s*N)`` and Mode-2 ``lrx_kconv`` ``(nk, a, mx, b, my)``
      in place with ZERO transposes, sharing ``W_ij`` in L2 and ``pc_i`` across ``bt`` trials.
      Picks the largest exact divisor of ``n_trials`` in ``[1..bt_cap]`` (up to 3) so XLA emits
      one scan body with no remainder-tail scratch duplication.
    * ``use_ktmbs=False``: single-trial ``T_b`` with in-place ``lax.fori_loop`` over ``bt``
      trials inside ``mu_step`` (e.g. ``ns=2`` Spinor where one ``T_b`` exceeds half a tile),
      sharing ``pv_j``, ``pc_i``, and ``W_ij`` across trials without holding an ``A_ij`` stack.
    """
    nt = max(1, int(n_trials))
    if nt == 1:
        return 1, False
    tb = max(1, int(tiles.TILE_BYTES if tile_bytes is None else tile_bytes))
    t_1 = 16 * int(nk) * (int(ns) * int(ns)) * int(bm) * int(bn)
    if coupling and dual_decode:
        ra_bands = 2 * (int(n_c) + int(n_v))
    elif coupling:
        ra_bands = 2 * int(n_c) + int(n_v)
    else:
        ra_bands = 2 * int(n_c)
    ra_1 = 16 * int(nk) * int(ns) * ra_bands * int(bn)
    if t_1 <= tb // 2 and (t_1 + ra_1) <= tb:
        bt_cap = min(
            nt,
            8 if dual_decode else 3,
            (5 * tb // 4) // max(1, t_1),
            (5 * tb // 2) // max(1, t_1 + ra_1),
        )
        if bt_cap >= 2:
            for d in range(bt_cap, 1, -1):
                if nt % d == 0:
                    return d, True
            return min(bt_cap, 2), True
    bt_fori = max(1, min(nt, tb // max(1, ra_1)))
    if bt_fori >= 2:
        for d in range(min(bt_fori, nt), 1, -1):
            if nt % d == 0:
                return d, False
    return bt_fori, False


def _blocked_w_term(plan, W_R, w_layout, *, route_name: str, rank: int,
                    fused=None, kconv=None, coupling: bool = False,
                    cast_real_w: bool = False, dual_decode: bool = False):
    """``wterm(xs_full, mu, nu, sqrt_nk, *, v_encode_ctx=None) -> WX`` (or ``(WX, S_part_y)`` / ``(WX_r, WX_a)``).

    This rank's ``(n_trials, c_full, v_full, nk)`` W-term partial summed over the
    ``(μ, ν)`` blocks of ``plan``.  On ``route_name == 'xla'``, keeps exact ``(bm, bn)``
    blocks with zero extra ``psi``/``W_R`` packing, uses right-axis batched
    ``T = (nk, ns, bm, bt*ns, bn)`` into Mode-2 ``lrx_kconv`` (zero transposes) when
    ``bt >= 2`` fits the tile budget, otherwise runs single-trial ``T_b`` inside an
    in-place ``lax.fori_loop`` over ``bt`` trials sharing ``pv_j``, ``pc_i``, and ``W_ij``,
    and optionally fuses factorized V-term encode directly from ``R_j``.

    When ``dual_decode=True`` (requires ``coupling=True`` and ``v_encode_ctx is None``),
    decodes BOTH the resonant bra ``mu[0], nu[0]`` and antiresonant bra ``mu[1], nu[1]``
    from the single shared convolution ``U`` and returns ``(WX_r, WX_a)``.
    """
    if dual_decode and not coupling:
        raise ValueError("_blocked_w_term: dual_decode=True requires coupling=True")
    (bm, nm), (bn, nn) = plan
    mu_loc, nu_loc = int(W_R.shape[0]), int(W_R.shape[1])
    nk = int(np.prod(W_R.shape[2:]))

    def wterm(xs_full, mu, nu, sqrt_nk, *, v_encode_ctx=None):
        if dual_decode and v_encode_ctx is not None:
            raise ValueError("_blocked_w_term: dual_decode=True does not accept v_encode_ctx")
        n_trials = int(xs_full[0].shape[0])
        _, n_c, ns = (int(n) for n in mu[0].shape[:3])
        n_v = int(nu[0].shape[1])
        out_dtype = jnp.result_type(xs_full[0].dtype, mu[0].dtype)
        r_inv_tda = (not coupling) and (n_v <= n_c)
        r_inv_ab = coupling and (n_v == n_c)

        def _slice_xs(xs_in, b0, width):
            return tuple(
                None if a is None else lax.dynamic_slice_in_dim(a, b0, width, axis=0)
                for a in xs_in
            )

        def _head_xs(xs_in, stop):
            return tuple(None if a is None else a[:stop] for a in xs_in)

        def _tail_xs(xs_in, start):
            return tuple(None if a is None else a[start:] for a in xs_in)

        def _decode_v_batch_a(A_a, pcA_j):
            return jnp.einsum("kcsN,bkvsN->bcvk", pcA_j, A_a) / sqrt_nk

        # ---- Route: native fused outer-decode (unchanged kernels) ----
        if route_name == "fused":
            leg_bytes = 4 * -(-rank // 4) * (bm + bn)
            a_bands = (n_c + n_v) if dual_decode else n_c
            per_trial = 16 * nk * ns * (a_bands * bn + leg_bytes)
            bt_fit = tiles.tile_units(2 * per_trial, n_trials, floor=1)
            n_tbatches = -(-n_trials // bt_fit)
            bt = -(-n_trials // n_tbatches)

            def _prep_r_inv(nu_b):
                if r_inv_tda:
                    return fused[1].prep_r(nu_b[0])
                if r_inv_ab:
                    return fused[1].prep_r(jnp.concatenate([jnp.conj(nu_b[0]), jnp.conj(nu_b[1])], axis=1))
                return None

            def _eval_fused(xs_batch, mu_i, nu_j, W_ij, rr_inv):
                pc_t = fused[0](mu_i[0])
                if coupling:
                    pv_t_a = fused[0](mu_i[1]) if dual_decode else None
                    return _fused_block_batch_AB(
                        fused, xs_batch, mu_i, nu_j, W_ij, pc_t, inv_leg=rr_inv,
                        dual_decode=dual_decode, pv_t_a=pv_t_a)
                inv = rr_inv if r_inv_tda else fused[1].prep_l(jnp.moveaxis(mu_i[0], 1, -1))
                return _fused_block_batch_A(fused, xs_batch, mu_i, nu_j, W_ij, pc_t, inv_leg=inv)

            def _run_fused_batch(xs_batch):
                if nm * nn == 1:
                    if dual_decode:
                        A_r, A_a = _eval_fused(xs_batch, mu, nu, w_layout(W_R), _prep_r_inv(nu))
                        return (_decode_v_batch(A_r, nu[0], sqrt_nk),
                                _decode_v_batch_a(A_a, nu[1]))
                    return _decode_v_batch(
                        _eval_fused(xs_batch, mu, nu, w_layout(W_R), _prep_r_inv(nu)),
                        nu[0], sqrt_nk)

                if dual_decode:
                    def nu_step_dual(acc, j):
                        WX_r, WX_a = acc
                        nu_j, n0 = _take_block(nu, j, bn, nu_loc)
                        rr_inv = _prep_r_inv(nu_j)

                        def mu_step_dual(a_pair, i):
                            A_r, A_a = a_pair
                            mu_i, m0 = _take_block(mu, i, bm, mu_loc)
                            W_ij = w_layout(_w_block(W_R, m0, n0, bm, bn))
                            dAr, dAa = _eval_fused(xs_batch, mu_i, nu_j, W_ij, rr_inv)
                            return (A_r + dAr, A_a + dAa), None

                        bt_cur = int(xs_batch[0].shape[0])
                        Ar0 = mark_varying(jnp.zeros((bt_cur, nk, n_c, ns, bn), out_dtype), ("x", "y"))
                        Aa0 = mark_varying(jnp.zeros((bt_cur, nk, n_v, ns, bn), out_dtype), ("x", "y"))
                        (A_r, A_a), _ = lax.scan(mu_step_dual, (Ar0, Aa0), jnp.arange(nm), unroll=1)
                        return (WX_r + _decode_v_batch(A_r, nu_j[0], sqrt_nk),
                                WX_a + _decode_v_batch_a(A_a, nu_j[1])), None

                    WX0 = mark_varying(jnp.zeros((int(xs_batch[0].shape[0]), n_c, n_v, nk), out_dtype),
                                       ("x", "y"))
                    (WX_r, WX_a), _ = lax.scan(nu_step_dual, (WX0, WX0), jnp.arange(nn), unroll=1)
                    return WX_r, WX_a

                def nu_step(WX, j):
                    nu_j, n0 = _take_block(nu, j, bn, nu_loc)
                    rr_inv = _prep_r_inv(nu_j)

                    def mu_step(A_j, i):
                        mu_i, m0 = _take_block(mu, i, bm, mu_loc)
                        W_ij = w_layout(_w_block(W_R, m0, n0, bm, bn))
                        return A_j + _eval_fused(xs_batch, mu_i, nu_j, W_ij, rr_inv), None

                    A0 = mark_varying(jnp.zeros((int(xs_batch[0].shape[0]), nk, n_c, ns, bn), out_dtype),
                                      ("x", "y"))
                    A_j, _ = lax.scan(mu_step, A0, jnp.arange(nm), unroll=1)
                    return WX + _decode_v_batch(A_j, nu_j[0], sqrt_nk), None

                WX0 = mark_varying(jnp.zeros((int(xs_batch[0].shape[0]), n_c, n_v, nk), out_dtype),
                                   ("x", "y"))
                WX, _ = lax.scan(nu_step, WX0, jnp.arange(nn), unroll=1)
                return WX

            if n_tbatches == 1:
                WX_out = _run_fused_batch(xs_full)
            elif dual_decode:
                def tb_step_dual(acc, tb):
                    WX_r_all, WX_a_all = acc
                    b0 = jnp.minimum(tb * bt, n_trials - bt)
                    xs_tb = _slice_xs(xs_full, b0, bt)
                    wr_tb, wa_tb = _run_fused_batch(xs_tb)
                    return (lax.dynamic_update_slice_in_dim(WX_r_all, wr_tb, b0, axis=0),
                            lax.dynamic_update_slice_in_dim(WX_a_all, wa_tb, b0, axis=0)), None

                WX_init = mark_varying(jnp.zeros((n_trials, n_c, n_v, nk), out_dtype), ("x", "y"))
                WX_out, _ = lax.scan(tb_step_dual, (WX_init, WX_init), jnp.arange(n_tbatches), unroll=1)
            else:
                def tb_step(WX_all, tb):
                    b0 = jnp.minimum(tb * bt, n_trials - bt)
                    xs_tb = _slice_xs(xs_full, b0, bt)
                    return lax.dynamic_update_slice_in_dim(WX_all, _run_fused_batch(xs_tb), b0, axis=0), None

                WX_init = mark_varying(jnp.zeros((n_trials, n_c, n_v, nk), out_dtype), ("x", "y"))
                WX_out, _ = lax.scan(tb_step, WX_init, jnp.arange(n_tbatches), unroll=1)
            if v_encode_ctx is None:
                return WX_out
            # Fused route does not materialize R_j when n_v <= n_c; reuse X_full directly for S_part_y.
            psi_c_A_Y_cX, ix_c0, c_loc, partner_v = v_encode_ctx
            X_cx = lax.dynamic_slice_in_dim(xs_full[0], ix_c0, c_loc, axis=1)
            S_part_a = _factorized_v_encode_local(X_cx, nu[0], psi_c_A_Y_cX, out_dtype)
            if not coupling:
                return WX_out, S_part_a
            s_vec = xs_full[2]
            if partner_v is None:
                S_part_b = jnp.conj(S_part_a)
            else:
                psi_v_B_Y, psi_c_B_Y_cX, _, _, _, _ = partner_v
                Yc_cx = lax.dynamic_slice_in_dim(xs_full[1], ix_c0, c_loc, axis=1)
                S_part_b = _factorized_v_encode_local(
                    Yc_cx, psi_v_B_Y, psi_c_B_Y_cX, out_dtype, conjugate_vertex=True,
                )
            S_part_y = S_part_a + (S_part_b if s_vec is None else s_vec[:, None] * S_part_b)
            return WX_out, S_part_y

        # ---- Route: XLA + Mode-2 kconv (exact (bm, bn), zero psi/W_R packing) ----
        bt, use_ktmbs = _xla_trial_batch_plan(
            n_trials, nk=nk, ns=ns, bm=bm, bn=bn, n_c=n_c, n_v=n_v,
            coupling=coupling, dual_decode=dual_decode,
        )
        exact_nu = (nu_loc % bn == 0)

        def _prep_w_ij(W_raw):
            W_ij = w_layout(W_raw)
            if cast_real_w and not jnp.iscomplexobj(W_ij):
                W_ij = W_ij.astype(out_dtype)
            return W_ij

        # Hoist whole-tile W_R transpose/upcast above the trial scan when nm*nn == 1.
        W_0_hoisted = _prep_w_ij(W_R) if (nm * nn == 1) else None

        def _kconv_ktmbs(T_batch, W_ij):
            # T_batch: (nk, ns, bm, bt_cur, ns, bn) -> Mode 2 (nk, ns, bm, bt_cur*ns, bn)
            bt_cur = int(T_batch.shape[3])
            U_flat = _xla_conv(
                kconv, T_batch.reshape(nk, ns, bm, bt_cur * ns, bn), W_ij, cast_real_w=False,
            )
            return U_flat.reshape(nk, ns, bm, bt_cur, ns, bn)

        def _run_xla_ktmbs(xs_batch):
            bt_cur = int(xs_batch[0].shape[0])
            X_kcbv = jnp.transpose(xs_batch[0], (3, 1, 0, 2))          # (nk, n_c, bt_cur, n_v)
            Xb_kvbc = jnp.transpose(xs_batch[1], (3, 2, 0, 1)) if coupling else None
            s_vec = xs_batch[2] if coupling else None

            def _add_coupling_t(T_b, mu_1, R_b):
                T_c = jnp.einsum("kvtM,kvbsN->ktMbsN", mu_1, R_b)
                if s_vec is not None:
                    T_c = s_vec[None, None, None, :, None, None] * T_c
                return T_b + T_c

            def _v_encode_ktmbs_a(R_a, n0):
                psi_c_A_Y_cX, ix_c0, c_loc, _ = v_encode_ctx
                pcA_j = psi_c_A_Y_cX if n0 is None else lax.dynamic_slice_in_dim(psi_c_A_Y_cX, n0, bn, axis=3)
                R_cx = lax.dynamic_slice_in_dim(R_a, ix_c0, c_loc, axis=1)
                return jnp.einsum("kcbsN,kcsN->bN", R_cx, pcA_j)

            def _v_encode_ktmbs_b(R_b, n0):
                _, _, _, partner_v = v_encode_ctx
                _, _, pvB_y_vx, ix_v0, v_xloc, px_v = partner_v
                pvB_j = pvB_y_vx if n0 is None else lax.dynamic_slice_in_dim(pvB_y_vx, n0, bn, axis=3)
                if v_xloc is not None:
                    R_b_vx = R_b if px_v == 1 else lax.dynamic_slice_in_dim(R_b, ix_v0, v_xloc, axis=1)
                    return jnp.einsum("kvbsN,kvsN->bN", R_b_vx, pvB_j)
                S_b_full = jnp.einsum("kvbsN,kvsN->bN", R_b, pvB_j)
                return jnp.where(lax.axis_index("x") == 0, S_b_full, jnp.zeros_like(S_b_full))

            if nm * nn == 1:
                pc0, pv0 = mu[0], nu[0]
                W_0 = W_0_hoisted
                R_a = jnp.einsum("kcbv,kvsN->kcbsN", X_kcbv, jnp.conj(pv0))
                S_part = None
                if v_encode_ctx is not None:
                    S_a = _v_encode_ktmbs_a(R_a, None)
                    if not coupling:
                        S_part = S_a
                    elif v_encode_ctx[3] is None:
                        S_b = jnp.conj(S_a)
                        S_part = S_a + (S_b if s_vec is None else s_vec[:, None] * S_b)
                    else:
                        S_part = S_a
                T_b = jnp.einsum("kctM,kcbsN->ktMbsN", pc0, R_a)
                if coupling:
                    R_b = jnp.einsum("kvbc,kcsN->kvbsN", Xb_kvbc, jnp.conj(nu[1]))
                    if v_encode_ctx is not None and v_encode_ctx[3] is not None:
                        S_b = _v_encode_ktmbs_b(R_b, None)
                        S_part = S_part + (S_b if s_vec is None else s_vec[:, None] * S_b)
                    T_b = _add_coupling_t(T_b, mu[1], R_b)
                U_b = _kconv_ktmbs(T_b, W_0)
                A_0 = _rank_partial(jnp.einsum("kctM,ktMbsN->kcbsN", jnp.conj(pc0), U_b))
                WX_0 = jnp.transpose(jnp.einsum("kcbsN,kvsN->kcbv", A_0, pv0) / sqrt_nk, (2, 1, 3, 0))
                if dual_decode:
                    A_a0 = _rank_partial(jnp.einsum("kvtM,ktMbsN->kvbsN", jnp.conj(mu[1]), U_b))
                    WXa_0 = jnp.transpose(jnp.einsum("kvbsN,kcsN->kcbv", A_a0, nu[1]) / sqrt_nk, (2, 1, 3, 0))
                    return WX_0, WXa_0
                return (WX_0, S_part) if v_encode_ctx is not None else WX_0

            if dual_decode:
                def nu_step_dual(carry, j):
                    WX_rk, WX_ak = carry
                    nu_j, n0 = _take_block(nu, j, bn, nu_loc)
                    pv_j, pcA_j = nu_j[0], nu_j[1]
                    R_a = jnp.einsum("kcbv,kvsN->kcbsN", X_kcbv, jnp.conj(pv_j))
                    R_b = jnp.einsum("kvbc,kcsN->kvbsN", Xb_kvbc, jnp.conj(pcA_j))

                    def mu_step_dual(a_pair, i):
                        A_r, A_a = a_pair
                        mu_i, m0 = _take_block(mu, i, bm, mu_loc)
                        pc_i, pvA_i = mu_i[0], mu_i[1]
                        W_ij = _prep_w_ij(_w_block(W_R, m0, n0, bm, bn))
                        T_b = _add_coupling_t(jnp.einsum("kctM,kcbsN->ktMbsN", pc_i, R_a), pvA_i, R_b)
                        U_b = _kconv_ktmbs(T_b, W_ij)
                        dAr = _rank_partial(jnp.einsum("kctM,ktMbsN->kcbsN", jnp.conj(pc_i), U_b))
                        dAa = _rank_partial(jnp.einsum("kvtM,ktMbsN->kvbsN", jnp.conj(pvA_i), U_b))
                        return (A_r + dAr, A_a + dAa), None

                    Ar0 = mark_varying(jnp.zeros((nk, n_c, bt_cur, ns, bn), out_dtype), ("x", "y"))
                    Aa0 = mark_varying(jnp.zeros((nk, n_v, bt_cur, ns, bn), out_dtype), ("x", "y"))
                    (A_r, A_a), _ = lax.scan(mu_step_dual, (Ar0, Aa0), jnp.arange(nm, dtype=jnp.int32), unroll=1)
                    WX_rk = WX_rk + jnp.einsum("kcbsN,kvsN->kcbv", A_r, pv_j) / sqrt_nk
                    WX_ak = WX_ak + jnp.einsum("kvbsN,kcsN->kcbv", A_a, pcA_j) / sqrt_nk
                    return (WX_rk, WX_ak), None

                WX0 = mark_varying(jnp.zeros((nk, n_c, bt_cur, n_v), out_dtype), ("x", "y"))
                (WX_rk, WX_ak), _ = lax.scan(nu_step_dual, (WX0, WX0), jnp.arange(nn, dtype=jnp.int32), unroll=1)
                return jnp.transpose(WX_rk, (2, 1, 3, 0)), jnp.transpose(WX_ak, (2, 1, 3, 0))

            def nu_step(carry, j):
                if v_encode_ctx is not None:
                    WX_k, S_acc = carry
                else:
                    WX_k = carry
                nu_j, n0 = _take_block(nu, j, bn, nu_loc)
                pv_j = nu_j[0]
                R_a = jnp.einsum("kcbv,kvsN->kcbsN", X_kcbv, jnp.conj(pv_j))
                R_b = (
                    jnp.einsum("kvbc,kcsN->kvbsN", Xb_kvbc, jnp.conj(nu_j[1]))
                    if coupling else None
                )
                if v_encode_ctx is not None:
                    S_a = _v_encode_ktmbs_a(R_a, n0)
                    if not coupling:
                        S_blk = S_a
                    else:
                        S_b = jnp.conj(S_a) if v_encode_ctx[3] is None else _v_encode_ktmbs_b(R_b, n0)
                        S_blk = S_a + (S_b if s_vec is None else s_vec[:, None] * S_b)
                    if exact_nu:
                        S_acc = lax.dynamic_update_slice_in_dim(S_acc, S_blk, n0, axis=1)
                    else:
                        cur_s = lax.dynamic_slice_in_dim(S_acc, n0, bn, axis=1)
                        S_acc = lax.dynamic_update_slice_in_dim(S_acc, cur_s + S_blk, n0, axis=1)

                def mu_step(A_j, i):
                    mu_i, m0 = _take_block(mu, i, bm, mu_loc)
                    pc_i = mu_i[0]
                    W_ij = _prep_w_ij(_w_block(W_R, m0, n0, bm, bn))
                    T_b = jnp.einsum("kctM,kcbsN->ktMbsN", pc_i, R_a)
                    if coupling:
                        T_b = _add_coupling_t(T_b, mu_i[1], R_b)
                    U_b = _kconv_ktmbs(T_b, W_ij)
                    A_ij = _rank_partial(jnp.einsum("kctM,ktMbsN->kcbsN", jnp.conj(pc_i), U_b))
                    return A_j + A_ij, None

                A0 = mark_varying(jnp.zeros((nk, n_c, bt_cur, ns, bn), out_dtype), ("x", "y"))
                A_j, _ = lax.scan(mu_step, A0, jnp.arange(nm, dtype=jnp.int32), unroll=1)
                WX_k = WX_k + jnp.einsum("kcbsN,kvsN->kcbv", A_j, pv_j) / sqrt_nk
                return ((WX_k, S_acc) if v_encode_ctx is not None else WX_k), None

            WX0 = mark_varying(jnp.zeros((nk, n_c, bt_cur, n_v), out_dtype), ("x", "y"))
            if v_encode_ctx is not None:
                S0 = mark_varying(jnp.zeros((bt_cur, nu_loc), out_dtype), ("x", "y"))
                (WX_k, S_part), _ = lax.scan(nu_step, (WX0, S0), jnp.arange(nn, dtype=jnp.int32), unroll=1)
                return jnp.transpose(WX_k, (2, 1, 3, 0)), S_part
            WX_k, _ = lax.scan(nu_step, WX0, jnp.arange(nn, dtype=jnp.int32), unroll=1)
            return jnp.transpose(WX_k, (2, 1, 3, 0))

        def _run_xla_bt1_fori(xs_batch):
            bt_cur = int(xs_batch[0].shape[0])
            s_vec = xs_batch[2] if coupling else None

            def _apply_one_block(A_j, mu_i, W_ij, R_a, R_b):
                pc_i = mu_i[0]

                def _one_trial(r_a_b, r_b_b, s_b):
                    T_b = jnp.einsum("kctM,kcsN->ktMsN", pc_i, r_a_b)
                    if coupling:
                        T_c = jnp.einsum("kvtM,kvsN->ktMsN", mu_i[1], r_b_b)
                        T_b = T_b + (T_c if s_b is None else s_b * T_c)
                    U_b = _xla_conv(kconv, T_b, W_ij, cast_real_w=False)
                    ar = _rank_partial(jnp.einsum("kctM,ktMsN->kcsN", jnp.conj(pc_i), U_b))
                    if not dual_decode:
                        return ar
                    aa = _rank_partial(jnp.einsum("kvtM,ktMsN->kvsN", jnp.conj(mu_i[1]), U_b))
                    return ar, aa

                if dual_decode:
                    Ar_j, Aa_j = A_j
                    if bt_cur == 1:
                        s_0 = None if s_vec is None else s_vec[0]
                        dar, daa = _one_trial(R_a[0], R_b[0], s_0)
                        return Ar_j + dar[None], Aa_j + daa[None]

                    def _b_body_dual(b, pair_acc):
                        ar_acc, aa_acc = pair_acc
                        r_a_b = lax.dynamic_index_in_dim(R_a, b, axis=0, keepdims=False)
                        r_b_b = lax.dynamic_index_in_dim(R_b, b, axis=0, keepdims=False)
                        s_b = None if s_vec is None else s_vec[b]
                        dar, daa = _one_trial(r_a_b, r_b_b, s_b)
                        ar_b = lax.dynamic_index_in_dim(ar_acc, b, axis=0, keepdims=False) + dar
                        aa_b = lax.dynamic_index_in_dim(aa_acc, b, axis=0, keepdims=False) + daa
                        return (lax.dynamic_update_slice_in_dim(ar_acc, ar_b[None], b, axis=0),
                                lax.dynamic_update_slice_in_dim(aa_acc, aa_b[None], b, axis=0))

                    return lax.fori_loop(0, bt_cur, _b_body_dual, (Ar_j, Aa_j))

                if bt_cur == 1:
                    r_b0 = R_b[0] if coupling else None
                    s_0 = None if s_vec is None else s_vec[0]
                    return A_j + _one_trial(R_a[0], r_b0, s_0)[None]

                def _b_body(b, A_acc):
                    r_a_b = lax.dynamic_index_in_dim(R_a, b, axis=0, keepdims=False)
                    r_b_b = lax.dynamic_index_in_dim(R_b, b, axis=0, keepdims=False) if coupling else None
                    s_b = None if s_vec is None else s_vec[b]
                    a_b = lax.dynamic_index_in_dim(A_acc, b, axis=0, keepdims=False)
                    a_new = a_b + _one_trial(r_a_b, r_b_b, s_b)
                    return lax.dynamic_update_slice_in_dim(A_acc, a_new[None], b, axis=0)

                return lax.fori_loop(0, bt_cur, _b_body, A_j)

            def _v_encode_bt1(R_a, R_b, n0):
                psi_c_A_Y_cX, ix_c0, c_loc, partner_v = v_encode_ctx
                pcA_j = psi_c_A_Y_cX if n0 is None else lax.dynamic_slice_in_dim(psi_c_A_Y_cX, n0, bn, axis=3)
                R_cx = lax.dynamic_slice_in_dim(R_a, ix_c0, c_loc, axis=2)
                S_a = jnp.einsum("bkcsN,kcsN->bN", R_cx, pcA_j)
                if not coupling:
                    return S_a
                if partner_v is None:
                    S_b = jnp.conj(S_a)
                else:
                    _, _, pvB_y_vx, ix_v0, v_xloc, px_v = partner_v
                    pvB_j = pvB_y_vx if n0 is None else lax.dynamic_slice_in_dim(pvB_y_vx, n0, bn, axis=3)
                    if v_xloc is not None:
                        R_b_vx = R_b if px_v == 1 else lax.dynamic_slice_in_dim(R_b, ix_v0, v_xloc, axis=2)
                        S_b = jnp.einsum("bkvsN,kvsN->bN", R_b_vx, pvB_j)
                    else:
                        S_b_full = jnp.einsum("bkvsN,kvsN->bN", R_b, pvB_j)
                        S_b = jnp.where(lax.axis_index("x") == 0, S_b_full, jnp.zeros_like(S_b_full))
                return S_a + (S_b if s_vec is None else s_vec[:, None] * S_b)

            if nm * nn == 1:
                pv0 = nu[0]
                W_0 = W_0_hoisted
                R_a = jnp.einsum("kvsN,bcvk->bkcsN", jnp.conj(pv0), xs_batch[0])
                R_b = jnp.einsum("kcsN,bcvk->bkvsN", jnp.conj(nu[1]), xs_batch[1]) if coupling else None
                S_part = _v_encode_bt1(R_a, R_b, None) if v_encode_ctx is not None else None
                A0 = mark_varying(jnp.zeros((bt_cur, nk, n_c, ns, bn), out_dtype), ("x", "y"))
                if dual_decode:
                    Aa0 = mark_varying(jnp.zeros((bt_cur, nk, n_v, ns, bn), out_dtype), ("x", "y"))
                    A_r0, A_a0 = _apply_one_block((A0, Aa0), mu, W_0, R_a, R_b)
                    return _decode_v_batch(A_r0, pv0, sqrt_nk), _decode_v_batch_a(A_a0, nu[1])
                A_0 = _apply_one_block(A0, mu, W_0, R_a, R_b)
                WX_0 = _decode_v_batch(A_0, pv0, sqrt_nk)
                return (WX_0, S_part) if v_encode_ctx is not None else WX_0

            if dual_decode:
                def nu_step_dual(acc, j):
                    WX_r, WX_a = acc
                    nu_j, n0 = _take_block(nu, j, bn, nu_loc)
                    pv_j, pcA_j = nu_j[0], nu_j[1]
                    R_a = jnp.einsum("kvsN,bcvk->bkcsN", jnp.conj(pv_j), xs_batch[0])
                    R_b = jnp.einsum("kcsN,bcvk->bkvsN", jnp.conj(pcA_j), xs_batch[1])

                    def mu_step_dual(a_pair, i):
                        mu_i, m0 = _take_block(mu, i, bm, mu_loc)
                        W_ij = _prep_w_ij(_w_block(W_R, m0, n0, bm, bn))
                        return _apply_one_block(a_pair, mu_i, W_ij, R_a, R_b), None

                    Ar0 = mark_varying(jnp.zeros((bt_cur, nk, n_c, ns, bn), out_dtype), ("x", "y"))
                    Aa0 = mark_varying(jnp.zeros((bt_cur, nk, n_v, ns, bn), out_dtype), ("x", "y"))
                    (A_r, A_a), _ = lax.scan(mu_step_dual, (Ar0, Aa0), jnp.arange(nm, dtype=jnp.int32), unroll=1)
                    return (WX_r + _decode_v_batch(A_r, pv_j, sqrt_nk),
                            WX_a + _decode_v_batch_a(A_a, pcA_j)), None

                WX0 = mark_varying(jnp.zeros((bt_cur, n_c, n_v, nk), out_dtype), ("x", "y"))
                (WX_r, WX_a), _ = lax.scan(nu_step_dual, (WX0, WX0), jnp.arange(nn, dtype=jnp.int32), unroll=1)
                return WX_r, WX_a

            def nu_step(carry, j):
                if v_encode_ctx is not None:
                    WX, S_acc = carry
                else:
                    WX = carry
                nu_j, n0 = _take_block(nu, j, bn, nu_loc)
                pv_j = nu_j[0]
                R_a = jnp.einsum("kvsN,bcvk->bkcsN", jnp.conj(pv_j), xs_batch[0])
                R_b = jnp.einsum("kcsN,bcvk->bkvsN", jnp.conj(nu_j[1]), xs_batch[1]) if coupling else None
                if v_encode_ctx is not None:
                    S_blk = _v_encode_bt1(R_a, R_b, n0)
                    if exact_nu:
                        S_acc = lax.dynamic_update_slice_in_dim(S_acc, S_blk, n0, axis=1)
                    else:
                        cur_s = lax.dynamic_slice_in_dim(S_acc, n0, bn, axis=1)
                        S_acc = lax.dynamic_update_slice_in_dim(S_acc, cur_s + S_blk, n0, axis=1)

                def mu_step(A_j, i):
                    mu_i, m0 = _take_block(mu, i, bm, mu_loc)
                    W_ij = _prep_w_ij(_w_block(W_R, m0, n0, bm, bn))
                    return _apply_one_block(A_j, mu_i, W_ij, R_a, R_b), None

                A0 = mark_varying(jnp.zeros((bt_cur, nk, n_c, ns, bn), out_dtype), ("x", "y"))
                A_j, _ = lax.scan(mu_step, A0, jnp.arange(nm, dtype=jnp.int32), unroll=1)
                WX = WX + _decode_v_batch(A_j, pv_j, sqrt_nk)
                return ((WX, S_acc) if v_encode_ctx is not None else WX), None

            WX0 = mark_varying(jnp.zeros((bt_cur, n_c, n_v, nk), out_dtype), ("x", "y"))
            if v_encode_ctx is not None:
                S0 = mark_varying(jnp.zeros((bt_cur, nu_loc), out_dtype), ("x", "y"))
                (WX, S_part), _ = lax.scan(nu_step, (WX0, S0), jnp.arange(nn, dtype=jnp.int32), unroll=1)
                return WX, S_part
            WX, _ = lax.scan(nu_step, WX0, jnp.arange(nn, dtype=jnp.int32), unroll=1)
            return WX

        run_xla = _run_xla_ktmbs if use_ktmbs else _run_xla_bt1_fori
        n_full = n_trials // bt
        rem = n_trials % bt
        if n_full == 1 and rem == 0:
            return run_xla(xs_full)

        WX_init = mark_varying(jnp.zeros((n_trials, n_c, n_v, nk), out_dtype), ("x", "y"))
        if dual_decode:
            if n_full == 1:
                wr_f, wa_f = run_xla(_head_xs(xs_full, bt))
                WX_r_all = lax.dynamic_update_slice_in_dim(WX_init, wr_f, 0, axis=0)
                WX_a_all = lax.dynamic_update_slice_in_dim(WX_init, wa_f, 0, axis=0)
            else:
                def tb_step_dual_xla(carry, tb):
                    WX_r_acc, WX_a_acc = carry
                    b0 = tb * jnp.int32(bt)
                    wr_tb, wa_tb = run_xla(_slice_xs(xs_full, b0, bt))
                    WX_r_acc = lax.dynamic_update_slice_in_dim(WX_r_acc, wr_tb, b0, axis=0)
                    WX_a_acc = lax.dynamic_update_slice_in_dim(WX_a_acc, wa_tb, b0, axis=0)
                    return (WX_r_acc, WX_a_acc), None
                (WX_r_all, WX_a_all), _ = lax.scan(
                    tb_step_dual_xla, (WX_init, WX_init), jnp.arange(n_full, dtype=jnp.int32), unroll=1,
                )
            if rem > 0:
                off = n_full * bt
                wr_r, wa_r = run_xla(_tail_xs(xs_full, off))
                WX_r_all = lax.dynamic_update_slice_in_dim(WX_r_all, wr_r, off, axis=0)
                WX_a_all = lax.dynamic_update_slice_in_dim(WX_a_all, wa_r, off, axis=0)
            return WX_r_all, WX_a_all

        if v_encode_ctx is not None:
            S_init = mark_varying(jnp.zeros((n_trials, nu_loc), out_dtype), ("x", "y"))
            if n_full == 1:
                wx_f, s_f = run_xla(_head_xs(xs_full, bt))
                WX_all = lax.dynamic_update_slice_in_dim(WX_init, wx_f, 0, axis=0)
                S_all = lax.dynamic_update_slice_in_dim(S_init, s_f, 0, axis=0)
            else:
                def tb_step_v(carry, tb):
                    WX_acc, S_acc = carry
                    b0 = tb * jnp.int32(bt)
                    xs_tb = _slice_xs(xs_full, b0, bt)
                    wx_tb, s_tb = run_xla(xs_tb)
                    WX_acc = lax.dynamic_update_slice_in_dim(WX_acc, wx_tb, b0, axis=0)
                    S_acc = lax.dynamic_update_slice_in_dim(S_acc, s_tb, b0, axis=0)
                    return (WX_acc, S_acc), None
                (WX_all, S_all), _ = lax.scan(
                    tb_step_v, (WX_init, S_init), jnp.arange(n_full, dtype=jnp.int32), unroll=1,
                )
            if rem > 0:
                off = n_full * bt
                wx_r, s_r = run_xla(_tail_xs(xs_full, off))
                WX_all = lax.dynamic_update_slice_in_dim(WX_all, wx_r, off, axis=0)
                S_all = lax.dynamic_update_slice_in_dim(S_all, s_r, off, axis=0)
            return WX_all, S_all

        if n_full == 1:
            WX_all = lax.dynamic_update_slice_in_dim(
                WX_init, run_xla(_head_xs(xs_full, bt)), 0, axis=0,
            )
        else:
            def tb_step_w(WX_acc, tb):
                b0 = tb * jnp.int32(bt)
                xs_tb = _slice_xs(xs_full, b0, bt)
                return lax.dynamic_update_slice_in_dim(WX_acc, run_xla(xs_tb), b0, axis=0), None
            WX_all, _ = lax.scan(
                tb_step_w, WX_init, jnp.arange(n_full, dtype=jnp.int32), unroll=1,
            )
        if rem > 0:
            off = n_full * bt
            WX_all = lax.dynamic_update_slice_in_dim(
                WX_all, run_xla(_tail_xs(xs_full, off)), off, axis=0,
            )
        return WX_all
    return wterm


def _rank_partial(A):
    """The fused kconv call's ``A`` is this rank's (μ_loc, ν_loc) partial: varying over 'x' and 'y'.

    The custom call's result carries only the varying axes jax infers for it (the XLA route
    gets 'x' from the einsum with ψ^X_c), so the missing ones are declared here.
    """
    have = varying_axes(A)
    miss = tuple(a for a in ("x", "y") if a not in have)
    return mark_varying(A, miss) if miss else A


_DEFAULT_FACTORIZED_V_TILE_BYTES = 128 << 20
_FACTORIZED_V_TILE_BYTES = _DEFAULT_FACTORIZED_V_TILE_BYTES


def _factorized_v_tile_bytes(room_bytes=None) -> int:
    """Scale factorized exchange tile cap to ``min(1 GiB, 0.05 * room_bytes)``.

    Honors explicit overrides of :data:`_FACTORIZED_V_TILE_BYTES`.
    """
    if int(_FACTORIZED_V_TILE_BYTES) != _DEFAULT_FACTORIZED_V_TILE_BYTES:
        return max(1, int(_FACTORIZED_V_TILE_BYTES))
    if room_bytes is None:
        from common.gpu_utils import device_budget_bytes
        room_f = float(device_budget_bytes())
    elif isinstance(room_bytes, (int, float, np.integer, np.floating)):
        room_f = float(room_bytes)
    else:
        return _DEFAULT_FACTORIZED_V_TILE_BYTES
    if not np.isfinite(room_f):
        return 1 << 30
    if room_f <= 0.0:
        return _DEFAULT_FACTORIZED_V_TILE_BYTES
    return max(1, min(1 << 30, int(0.05 * room_f)))


def _factorized_v_encode_local(
    X_cx, psi_v_Y, psi_c_Y_cX, out_dtype, *,
    tile_bytes: int | None = None,
    conjugate_vertex: bool = False,
):
    """Rank-local factorized exchange encode ``S_part_y[b, nu_loc]`` tiled to live room.

    ``conjugate_vertex=False`` computes ``sum_{k,c_loc,v,s} psi_c conj(psi_v) X`` (``sum M* X``).
    ``conjugate_vertex=True`` computes ``sum_{k,c_loc,v,s} conj(psi_c) psi_v X`` (``sum M X``).
    """
    b = int(X_cx.shape[0])
    c_loc = int(X_cx.shape[1])
    nk = int(X_cx.shape[3])
    ns = int(psi_v_Y.shape[2])
    nu_loc = int(psi_v_Y.shape[3])
    elem_bytes = int(jnp.dtype(out_dtype).itemsize)
    per_nu = max(1, elem_bytes * b * nk * ns * c_loc)
    cap_bytes = _factorized_v_tile_bytes() if tile_bytes is None else max(1, int(tile_bytes))
    bn = max(1, min(nu_loc, cap_bytes // per_nu))
    if bn < nu_loc and bn >= 8:
        bn = (bn // 8) * 8

    if bn >= nu_loc:
        if conjugate_vertex:
            T = jnp.einsum("bcvk,kvsN->bkscN", X_cx, psi_v_Y)
            return jnp.einsum("bkscN,kcsN->bN", T, jnp.conj(psi_c_Y_cX))
        T = jnp.einsum("bcvk,kvsN->bkscN", X_cx, jnp.conj(psi_v_Y))
        return jnp.einsum("bkscN,kcsN->bN", T, psi_c_Y_cX)

    n_nu_blk = (nu_loc + bn - 1) // bn

    def _enc_step(S_acc, blk_idx):
        n0 = jnp.minimum(blk_idx * jnp.int32(bn), jnp.int32(nu_loc - bn))
        pv_blk = lax.dynamic_slice_in_dim(psi_v_Y, n0, bn, axis=3)
        pc_blk = lax.dynamic_slice_in_dim(psi_c_Y_cX, n0, bn, axis=3)
        if conjugate_vertex:
            T_blk = jnp.einsum("bcvk,kvsN->bkscN", X_cx, pv_blk)
            S_blk = jnp.einsum("bkscN,kcsN->bN", T_blk, jnp.conj(pc_blk))
        else:
            T_blk = jnp.einsum("bcvk,kvsN->bkscN", X_cx, jnp.conj(pv_blk))
            S_blk = jnp.einsum("bkscN,kcsN->bN", T_blk, pc_blk)
        return lax.dynamic_update_slice_in_dim(S_acc, S_blk, n0, axis=1), None

    S_init = mark_varying(jnp.zeros((b, nu_loc), dtype=out_dtype), ("x", "y"))
    S_part_y, _ = lax.scan(_enc_step, S_init, jnp.arange(n_nu_blk, dtype=jnp.int32), unroll=1)
    return S_part_y


def _factorized_v_decode_local(
    U_x, psi_c_X, psi_v_X_vY, out_dtype, *,
    tile_bytes: int | None = None,
    conjugate_vertex: bool = False,
):
    """Rank-local factorized exchange decode ``V_part[b, nc, v_loc, nk]`` contracting ``u_blk`` onto ``pv_blk``.

    ``conjugate_vertex=False`` computes ``sum_{s,mu_x} conj(psi_c) psi_v U`` (``M U``).
    ``conjugate_vertex=True`` computes ``sum_{s,mu_x} psi_c conj(psi_v) U`` (``M* U``).
    """
    b = int(U_x.shape[0])
    nk = int(psi_c_X.shape[0])
    nc = int(psi_c_X.shape[1])
    ns = int(psi_c_X.shape[2])
    mu_loc = int(psi_c_X.shape[3])
    v_loc = int(psi_v_X_vY.shape[1])
    elem_bytes = int(jnp.dtype(out_dtype).itemsize)

    # Contract u_blk onto pv_blk first: v_loc = nv / py is py times smaller than nc,
    # cutting decode transient HBM and block count by py x.
    per_mu = max(1, elem_bytes * b * nk * v_loc * ns)
    cap_bytes = _factorized_v_tile_bytes() if tile_bytes is None else max(1, int(tile_bytes))
    bm = max(1, min(mu_loc, cap_bytes // per_mu))
    if bm < mu_loc and bm >= 8:
        bm = (bm // 8) * 8

    if bm >= mu_loc:
        if conjugate_vertex:
            W_v = jnp.einsum("bM,kvsM->bkvsM", U_x, jnp.conj(psi_v_X_vY))
            return jnp.einsum("kcsM,bkvsM->bcvk", psi_c_X, W_v)
        W_v = jnp.einsum("bM,kvsM->bkvsM", U_x, psi_v_X_vY)
        return jnp.einsum("kcsM,bkvsM->bcvk", jnp.conj(psi_c_X), W_v)

    n_mu_blk = (mu_loc + bm - 1) // bm
    exact_mu = (mu_loc % bm == 0)

    def _dec_step(out_acc, blk_idx):
        m0 = jnp.minimum(blk_idx * jnp.int32(bm), jnp.int32(mu_loc - bm))
        u_blk = lax.dynamic_slice_in_dim(U_x, m0, bm, axis=1)
        if not exact_mu:
            keep = jnp.arange(bm, dtype=jnp.int32) >= (blk_idx * jnp.int32(bm) - m0)
            u_blk = jnp.where(keep[None, :], u_blk, jnp.zeros((), dtype=u_blk.dtype))
        pc_blk = lax.dynamic_slice_in_dim(psi_c_X, m0, bm, axis=3)
        pv_blk = lax.dynamic_slice_in_dim(psi_v_X_vY, m0, bm, axis=3)
        if conjugate_vertex:
            W_v = jnp.einsum("bM,kvsM->bkvsM", u_blk, jnp.conj(pv_blk))
            return out_acc + jnp.einsum("kcsM,bkvsM->bcvk", pc_blk, W_v), None
        W_v = jnp.einsum("bM,kvsM->bkvsM", u_blk, pv_blk)
        return out_acc + jnp.einsum("kcsM,bkvsM->bcvk", jnp.conj(pc_blk), W_v), None

    out_init = mark_varying(jnp.zeros((b, nc, v_loc, nk), dtype=out_dtype), ("x", "y"))
    out_part, _ = lax.scan(_dec_step, out_init, jnp.arange(n_mu_blk, dtype=jnp.int32), unroll=1)
    return out_part


def _make_v_term_factorized(mesh_xy: Mesh):
    """Factorized TDA exchange term without materializing ``M(k,c,v,mu)``.

    Uses only ``psi_c_X``, ``psi_v_Y`` and two 2D slices ``psi_c_Y_cX``
    (``P(None,'x',None,'y')``) and ``psi_v_X_vY`` (``P(None,'y',None,'x')``).
    Tiles ``nu_loc`` / ``mu_loc`` so transients stay bounded and uses ordered
    collectives with leading-axis ``all_gather`` (Rule 5.2B).
    """
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    xspec = P(None, "x", "y", None)
    psi_x = P(None, None, None, "x")
    psi_y = P(None, None, None, "y")
    pc_yx = P(None, "x", None, "y")
    pv_xy = P(None, "y", None, "x")

    def _tda_factorized(X, psi_c_X, psi_v_Y, psi_c_Y_cX, psi_v_X_vY, V_q0, enc, dec):
        out_dtype = jnp.result_type(X.dtype, psi_c_X.dtype, psi_v_Y.dtype, V_q0.dtype)
        # ── Encode: S[b, nu_y] = enc * sum_{k,c,v,s} psi_c[k,c,s,nu_y] conj(psi_v[k,v,s,nu_y]) X[b,c,v,k]
        X_v = (jnp.moveaxis(lax.all_gather(jnp.moveaxis(X, 2, 0), "y", axis=0, tiled=True), 0, 2)
               if py > 1 else X)
        S_part_y = _factorized_v_encode_local(X_v, psi_v_Y, psi_c_Y_cX, out_dtype)
        S_y = (ordered_psum(S_part_y, "x") if px > 1 else S_part_y) * enc

        # ── Middle: U_x[b, mu_x] = sum_{nu} V_q0[mu_x, nu] S[b, nu]
        U_part = jnp.einsum("MN,bN->bM", V_q0, S_y)
        U_x = ordered_psum(U_part, "y") if py > 1 else U_part

        # ── Decode: out[b, c_loc, v_loc, k] = dec * sum_{s, mu} conj(psi_c) psi_v U[b, mu]
        out_part = _factorized_v_decode_local(U_x, psi_c_X, psi_v_X_vY, out_dtype)
        out = ordered_psum_scatter(out_part, "x", scatter_dimension=1, tiled=True) if px > 1 else out_part
        return out * dec

    return _shard_map_fn(
        _tda_factorized,
        mesh=mesh_xy,
        in_specs=(xspec, psi_x, psi_y, pc_yx, pv_xy, P("x", "y"), P(), P()),
        out_specs=xspec,
        check_vma=False,
    )


def _make_v_term_pair_factorized(mesh_xy: Mesh, *, partner: bool = False):
    """Factorized full-BSE (coupling) exchange term for standalone RPA (``kernel='rpa'``).

    ``partner=False`` (Q = 0): computes ``S_part_y = S_A + sc * conj(S_A)`` with
    zero extra contractions, slicing ``psi_c_Y`` / ``psi_v_X`` locally.
    ``partner=True`` (finite Q): encodes ``S_A`` from ``(psi_c_A_Y, psi_v_Y)`` and
    ``S_B`` from ``(psi_c_Y, psi_v_B_Y)`` with ``conjugate_vertex=True``, then
    decodes through ``(psi_c_X, psi_v_A_X)``.  Uses leading-axis gathers (Rule 5.2B).
    """
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    xspec = P(None, "x", "y", None)
    psi_x = P(None, None, None, "x")
    psi_y = P(None, None, None, "y")

    def _pair_q0(X, sc, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, V_q0, enc, dec):
        out_dtype = jnp.result_type(X.dtype, psi_c_X.dtype, psi_v_Y.dtype, V_q0.dtype)
        c_loc, v_loc = int(X.shape[1]), int(X.shape[2])
        ix_c0 = lax.axis_index("x") * jnp.int32(c_loc)
        iy_v0 = lax.axis_index("y") * jnp.int32(v_loc)
        pc_y_cx = psi_c_Y if px == 1 else lax.dynamic_slice_in_dim(psi_c_Y, ix_c0, c_loc, axis=1)
        pv_x_vy = psi_v_X if py == 1 else lax.dynamic_slice_in_dim(psi_v_X, iy_v0, v_loc, axis=1)
        X_v = (jnp.moveaxis(lax.all_gather(jnp.moveaxis(X, 2, 0), "y", axis=0, tiled=True), 0, 2)
               if py > 1 else X)
        S_part_a = _factorized_v_encode_local(X_v, psi_v_Y, pc_y_cx, out_dtype)
        S_part_y = S_part_a + sc[:, None] * jnp.conj(S_part_a)
        S_y = (ordered_psum(S_part_y, "x") if px > 1 else S_part_y) * enc
        U_part = jnp.einsum("MN,bN->bM", V_q0, S_y)
        U_x = ordered_psum(U_part, "y") if py > 1 else U_part
        out_part = _factorized_v_decode_local(U_x, psi_c_X, pv_x_vy, out_dtype)
        out = ordered_psum_scatter(out_part, "x", scatter_dimension=1, tiled=True) if px > 1 else out_part
        return out * dec

    def _pair_partner(X, Yc, sc, psi_c_X, psi_c_Y, psi_v_Y,
                      psi_c_A_Y, psi_v_A_X, psi_v_B_Y, V_q0, enc, dec):
        out_dtype = jnp.result_type(X.dtype, psi_c_X.dtype, psi_v_Y.dtype, V_q0.dtype)
        c_loc, v_loc = int(X.shape[1]), int(X.shape[2])
        ix_c0 = lax.axis_index("x") * jnp.int32(c_loc)
        iy_v0 = lax.axis_index("y") * jnp.int32(v_loc)
        pcA_y_cx = psi_c_A_Y if px == 1 else lax.dynamic_slice_in_dim(psi_c_A_Y, ix_c0, c_loc, axis=1)
        pcB_y_cx = psi_c_Y if px == 1 else lax.dynamic_slice_in_dim(psi_c_Y, ix_c0, c_loc, axis=1)
        pvA_x_vy = psi_v_A_X if py == 1 else lax.dynamic_slice_in_dim(psi_v_A_X, iy_v0, v_loc, axis=1)
        X_v = (jnp.moveaxis(lax.all_gather(jnp.moveaxis(X, 2, 0), "y", axis=0, tiled=True), 0, 2)
               if py > 1 else X)
        Yc_v = (jnp.moveaxis(lax.all_gather(jnp.moveaxis(Yc, 2, 0), "y", axis=0, tiled=True), 0, 2)
                if py > 1 else Yc)
        S_part_a = _factorized_v_encode_local(X_v, psi_v_Y, pcA_y_cx, out_dtype)
        S_part_b = _factorized_v_encode_local(
            Yc_v, psi_v_B_Y, pcB_y_cx, out_dtype, conjugate_vertex=True,
        )
        S_part_y = S_part_a + sc[:, None] * S_part_b
        S_y = (ordered_psum(S_part_y, "x") if px > 1 else S_part_y) * enc
        U_part = jnp.einsum("MN,bN->bM", V_q0, S_y)
        U_x = ordered_psum(U_part, "y") if py > 1 else U_part
        out_part = _factorized_v_decode_local(U_x, psi_c_X, pvA_x_vy, out_dtype)
        out = ordered_psum_scatter(out_part, "x", scatter_dimension=1, tiled=True) if px > 1 else out_part
        return out * dec

    if partner:
        return _shard_map_fn(
            _pair_partner,
            mesh=mesh_xy,
            in_specs=(xspec, xspec, P(), psi_x, psi_y, psi_y,
                      psi_y, psi_x, psi_y, P("x", "y"), P(), P()),
            out_specs=xspec,
            check_vma=False,
        )
    return _shard_map_fn(
        _pair_q0,
        mesh=mesh_xy,
        in_specs=(xspec, P(), psi_x, psi_y, psi_x, psi_y, P("x", "y"), P(), P()),
        out_specs=xspec,
        check_vma=False,
    )


def _make_v_term_physical_factorized(mesh_xy: Mesh, exchange_channel: str = "singlet"):
    """Factorized physical R/A Hartree-exchange term without materializing ``M`` or ``M_A``.

    Reuses :func:`_factorized_v_encode_local` and :func:`_factorized_v_decode_local`
    (tiled <= 128 MiB/rank) across both branches so ``W_BSE`` never constructs 4-D
    ``(k, c, v, mu)`` pair-amplitude tensors and fuses all four R/A blocks into ONE
    ``V_q0`` multiply and ONE pair of collectives.
    """
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    xspec = P(None, "x", "y", None)
    psi_x = P(None, None, None, "x")
    psi_y = P(None, None, None, "y")

    def _phys_factorized(X, Y, psi_c_X, psi_v_X, psi_c_Y, psi_v_Y,
                         psi_c_A_X, psi_v_A_X, psi_c_A_Y, psi_v_A_Y, V_q0):
        out_dtype = jnp.result_type(X.dtype, psi_c_X.dtype, psi_v_Y.dtype, V_q0.dtype)
        nk = int(X.shape[3])
        c_loc, v_loc = int(X.shape[1]), int(X.shape[2])
        ns = int(psi_c_X.shape[2])
        sqrt_nk = jnp.sqrt(jnp.asarray(nk, dtype=X.real.dtype))
        w_x = exchange_spin_weight(ns, exchange_channel)
        ix_c0 = lax.axis_index("x") * jnp.int32(c_loc)
        iy_v0 = lax.axis_index("y") * jnp.int32(v_loc)

        # Slice local c_loc from *_Y (for encode) and local v_loc from *_X (for decode).
        pc_y_cx = psi_c_Y if px == 1 else lax.dynamic_slice_in_dim(psi_c_Y, ix_c0, c_loc, axis=1)
        pcA_y_cx = psi_c_A_Y if px == 1 else lax.dynamic_slice_in_dim(psi_c_A_Y, ix_c0, c_loc, axis=1)
        pv_x_vy = psi_v_X if py == 1 else lax.dynamic_slice_in_dim(psi_v_X, iy_v0, v_loc, axis=1)
        pvA_x_vy = psi_v_A_X if py == 1 else lax.dynamic_slice_in_dim(psi_v_A_X, iy_v0, v_loc, axis=1)

        # Encode R + A -> S_y[b, nu_y] (gather on leading axis=0 for Rule 5.2B)
        X_v = (jnp.moveaxis(lax.all_gather(jnp.moveaxis(X, 2, 0), "y", axis=0, tiled=True), 0, 2)
               if py > 1 else X)
        Y_v = (jnp.moveaxis(lax.all_gather(jnp.moveaxis(Y, 2, 0), "y", axis=0, tiled=True), 0, 2)
               if py > 1 else Y)
        S_part_y = (
            _factorized_v_encode_local(X_v, psi_v_Y, pc_y_cx, out_dtype)
            + _factorized_v_encode_local(
                Y_v, psi_v_A_Y, pcA_y_cx, out_dtype, conjugate_vertex=True,
            )
        )
        S_y = (ordered_psum(S_part_y, "x") if px > 1 else S_part_y) * (w_x / sqrt_nk)

        # Middle: U_x[b, mu_x] = sum_nu V_q0[mu_x, nu] S[b, nu]
        U_part = jnp.einsum("MN,bN->bM", V_q0, S_y)
        U_x = ordered_psum(U_part, "y") if py > 1 else U_part

        # Decode onto both physical bras R and A.
        vr_part = _factorized_v_decode_local(U_x, psi_c_X, pv_x_vy, out_dtype)
        va_part = _factorized_v_decode_local(
            U_x, psi_c_A_X, pvA_x_vy, out_dtype, conjugate_vertex=True,
        )
        vr = (ordered_psum_scatter(vr_part, "x", scatter_dimension=1, tiled=True) if px > 1 else vr_part) / sqrt_nk
        va = (ordered_psum_scatter(va_part, "x", scatter_dimension=1, tiled=True) if px > 1 else va_part) / sqrt_nk
        return vr, va

    return _shard_map_fn(
        _phys_factorized,
        mesh=mesh_xy,
        in_specs=(xspec, xspec, psi_x, psi_x, psi_y, psi_y,
                  psi_x, psi_x, psi_y, psi_y, P("x", "y")),
        out_specs=(xspec, xspec),
        check_vma=False,
    )


def make_physical_w_term(mesh_xy: Mesh, nkx: int, nky: int, nkz: int):
    """Unified physical R/A direct-W operator on :func:`_blocked_w_term` (``dual_decode=True``).

    Single source of truth for the ``W_BSE`` screening direct rung: shares the exact
    multi-trial batched fused outer-decode and XLA ``ktMbsN``/``bt1_fori`` engines
    and ``_chunked_trial_apply`` with optical BSE, without duplicating any kernel code.
    """
    nk = int(nkx) * int(nky) * int(nkz)
    kgrid = (int(nkx), int(nky), int(nkz))
    kconv = make_local_kconv_klead(mesh_xy, kgrid, norm="ortho")
    cast_real_w = (kconv_backend(mesh_xy, kgrid) != "xla") or (getattr(kconv, "__name__", "") == "_native")
    outer_route = _make_outer_router(mesh_xy, kgrid)

    def _w_physical(X, Y, psi_c_X, psi_v_Y, psi_v_A_X, psi_c_A_Y, W_R):
        sqrt_nk = jnp.sqrt(jnp.asarray(nk, dtype=X.real.dtype))
        mu_loc, nu_loc = int(W_R.shape[0]), int(W_R.shape[1])
        n_c, ns = int(psi_c_X.shape[1]), int(psi_c_X.shape[2])
        n_v = int(psi_v_Y.shape[1])
        rank_total = 2 * min(n_c, n_v)
        name, _conv, fused = _w_route(
            outer_route, rank_total, mesh_xy, kgrid, n_c,
            operand_dtypes=(X.dtype, psi_c_X.dtype, psi_v_Y.dtype,
                            psi_v_A_X.dtype, psi_c_A_Y.dtype, W_R.dtype),
        )
        if name == "fused" and klead_outer_decode_refusal(mesh_xy, kgrid, n_v) is not None:
            name, fused = "xla", None
        plan = plan_w_blocks(
            name, nk=nk, ns=ns, mu_loc=mu_loc, nu_loc=nu_loc,
            n_c=max(n_c, n_v), rank=rank_total,
        )
        mu, nu = (psi_c_X, psi_v_A_X), (psi_v_Y, psi_c_A_Y)
        wterm = _blocked_w_term(
            plan, W_R, _w_layout(name), route_name=name, rank=rank_total,
            fused=fused, kconv=kconv, coupling=True,
            cast_real_w=cast_real_w, dual_decode=True,
        )
        return _chunked_trial_apply(
            X, Y, None, nc=n_c, nv=n_v, nk=nk, mesh_xy=mesh_xy,
            body_fn=lambda X_full, Y_full, _sc: wterm((X_full, Y_full, None), mu, nu, sqrt_nk),
            dual_out=True,
        )

    xspec = P(None, "x", "y", None)
    psi_x, psi_y = P(None, None, None, "x"), P(None, None, None, "y")
    wspec = P("x", "y", None, None, None)
    return _shard_map_fn(
        _w_physical,
        mesh=mesh_xy,
        in_specs=(xspec, xspec, psi_x, psi_y, psi_x, psi_y, wspec),
        out_specs=(xspec, xspec),
        check_vma=False,
    )


def _make_head_term(mesh_xy, pair: bool):
    """The cell-averaged exchange head on the transition layout ``P(None, 'x', 'y', None)``.

    ``D_head`` ``(nk, c, v, 3)`` is sharded across ``('x', 'y')`` exactly like ``M`` and ``X``,
    so both encode and decode are rank-local contractions and the only collective is one
    ``ordered_psum`` over ``('x', 'y')`` of the tiny ``(b, 3)`` Cartesian channel vector.
    """
    xspec = P(None, "x", "y", None)

    def _tda(X, D_head, M_head, enc, dec):
        Sh = ordered_psum(jnp.einsum("kcva,bcvk->ba", jnp.conj(D_head), X), ("x", "y")) * enc
        Uh = Sh @ M_head.astype(Sh.dtype).T
        return jnp.einsum("kcva,ba->bcvk", D_head, Uh) * dec

    def _pair(X, Xb, sc, D_head, M_head, enc, dec):
        Sh = (jnp.einsum("kcva,bcvk->ba", jnp.conj(D_head), X)
              + sc[:, None] * jnp.einsum("kcva,bcvk->ba", D_head, Xb))
        Sh = ordered_psum(Sh, ("x", "y")) * enc
        Uh = Sh @ M_head.astype(Sh.dtype).T
        return jnp.einsum("kcva,ba->bcvk", D_head, Uh) * dec

    if pair:
        return _shard_map_fn(_pair, mesh=mesh_xy,
                             in_specs=(xspec, xspec, P(), xspec, P(), P(), P()),
                             out_specs=xspec, check_vma=False)
    return _shard_map_fn(_tda, mesh=mesh_xy,
                         in_specs=(xspec, xspec, P(), P(), P()),
                         out_specs=xspec, check_vma=False)


def _make_w(mesh_xy: Mesh, nkx: int, nky: int, nkz: int, *, coupling: bool = False,
            partner: bool = False, fuse_factorized_v: bool = False):
    """The screened direct term (optionally fused with factorized exchange V) as ONE ``shard_map``.

    ``coupling=False, fuse_factorized_v=False``: ``w(X, psi_c_X, psi_v_Y, W_R) -> W X``.
    ``coupling=False, fuse_factorized_v=True``:  ``wv(X, psi_c_X, psi_v_Y, psi_c_Y_cX,
        psi_v_X_vY, W_R, V_q0, enc, dec) -> V X - W X`` reusing ``X_full``, ``R_a``, and
        a single ``reduce_scatter_to_band_block``.
    ``coupling=True`` (always fused with factorized exchange V):
        * ``partner=False``: ``(X, sc, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, W_R, V_q0, enc, dec) -> (V-W)_A X + sc (V-W)_B conj(X)``.
        * ``partner=True``:  ``(X, Yc, sc, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, W_R, V_q0, psi_c_A_Y, psi_v_A_X, psi_v_B_Y, enc, dec) -> (V-W)_A X + sc (V-W)_B Yc``.
    """
    nk = nkx * nky * nkz
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    kconv = make_local_kconv_klead(mesh_xy, (nkx, nky, nkz), norm="ortho")
    cast_real_w = (kconv_backend(mesh_xy, (nkx, nky, nkz)) != "xla") or (getattr(kconv, "__name__", "") == "_native")
    outer_route = _make_outer_router(mesh_xy, (nkx, nky, nkz))

    def _blocks(k_rank, mu, nu, W_R, operand_dtypes, *, is_coupling: bool):
        """Route, block plan and the block-outer / trial-batched callable."""
        psi_c_X = mu[0]
        name, _conv, fused = _w_route(outer_route, k_rank, mesh_xy, (nkx, nky, nkz), psi_c_X.shape[1],
            operand_dtypes=operand_dtypes)
        plan = _w_plan(name, k_rank, W_R, mu, nu, room_bytes=_remaining_room_bytes())
        return _blocked_w_term(
            plan, W_R, _w_layout(name), route_name=name, rank=k_rank,
            fused=fused, kconv=kconv, coupling=is_coupling,
            cast_real_w=cast_real_w)

    def _combine_wv_partial(WX_part, S_part_y, psi_c_X, psi_v_X_vY, V_q0, enc, dec):
        out_dtype = jnp.result_type(WX_part.dtype, psi_c_X.dtype, psi_v_X_vY.dtype, V_q0.dtype)
        S_y = (ordered_psum(S_part_y, "x") if px > 1 else S_part_y) * enc
        U_part = jnp.einsum("MN,bN->bM", V_q0, S_y)
        U_x = ordered_psum(U_part, "y") if py > 1 else U_part
        V_part = _factorized_v_decode_local(U_x, psi_c_X, psi_v_X_vY, out_dtype)
        v_loc = int(psi_v_X_vY.shape[1])
        combined = (-WX_part).astype(out_dtype)
        v_start = lax.axis_index("y") * jnp.int32(v_loc)
        cur_v = lax.dynamic_slice_in_dim(combined, v_start, v_loc, axis=2)
        return lax.dynamic_update_slice_in_dim(combined, cur_v + dec * V_part, v_start, axis=2)

    # ── TDA W term (standalone, used by make_w_term / tdagw.model) ──
    def _w_stack(X, psi_c_X, psi_v_Y, W_R):
        sqrt_nk = jnp.sqrt(jnp.asarray(nk, dtype=X.real.dtype))
        nc, nv = int(psi_c_X.shape[1]), int(psi_v_Y.shape[1])
        mu, nu = (psi_c_X,), (psi_v_Y,)
        wterm = _blocks(
            min(nc, nv), mu, nu, W_R,
            (X.dtype, psi_c_X.dtype, psi_v_Y.dtype, W_R.dtype),
            is_coupling=False,
        )
        return _chunked_trial_apply(
            X, None, None, nc=nc, nv=nv, nk=nk, mesh_xy=mesh_xy,
            body_fn=lambda X_full, _xb, _sc: wterm((X_full,), mu, nu, sqrt_nk),
        )

    # ── Fused TDA (V - W) term ──
    def _wv_stack(X, psi_c_X, psi_v_Y, psi_c_Y_cX, psi_v_X_vY, W_R, V_q0, enc, dec):
        sqrt_nk = jnp.sqrt(jnp.asarray(nk, dtype=X.real.dtype))
        nc, nv = int(psi_c_X.shape[1]), int(psi_v_Y.shape[1])
        c_loc = int(X.shape[1])
        mu, nu = (psi_c_X,), (psi_v_Y,)
        wterm = _blocks(
            min(nc, nv), mu, nu, W_R,
            (X.dtype, psi_c_X.dtype, psi_v_Y.dtype, W_R.dtype),
            is_coupling=False,
        )
        ix_c0 = lax.axis_index("x") * jnp.int32(c_loc)
        v_ctx = (psi_c_Y_cX, ix_c0, c_loc, None)

        def _body(X_full, _xb, _sc):
            WX_part, S_part_y = wterm((X_full,), mu, nu, sqrt_nk, v_encode_ctx=v_ctx)
            return _combine_wv_partial(WX_part, S_part_y, psi_c_X, psi_v_X_vY, V_q0, enc, dec)

        return _chunked_trial_apply(
            X, None, None, nc=nc, nv=nv, nk=nk, mesh_xy=mesh_xy, body_fn=_body,
        )

    # ── Fused non-TDA coupling pair (V - W) term ──
    def _wv_pair(X, Yc, sc, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, W_R, V_q0,
                 psi_c_A_Y, psi_v_A_X, psi_v_B_Y, enc, dec):
        sqrt_nk = jnp.sqrt(jnp.asarray(nk, dtype=X.real.dtype))
        nc, nv = int(psi_c_X.shape[1]), int(psi_v_Y.shape[1])
        c_loc, v_loc = int(X.shape[1]), int(X.shape[2])
        mu, nu = (psi_c_X, psi_v_X), (psi_v_Y, psi_c_Y)
        wterm = _blocks(
            2 * min(nc, nv), mu, nu, W_R,
            (X.dtype, psi_c_X.dtype, psi_c_Y.dtype, psi_v_X.dtype, psi_v_Y.dtype, W_R.dtype),
            is_coupling=True,
        )
        ix_c0 = lax.axis_index("x") * jnp.int32(c_loc)
        iy_v0 = lax.axis_index("y") * jnp.int32(v_loc)
        pcA_src = psi_c_Y if psi_c_A_Y is None else psi_c_A_Y
        pvA_src = psi_v_X if psi_v_A_X is None else psi_v_A_X
        pcA_y_cx = pcA_src if px == 1 else lax.dynamic_slice_in_dim(pcA_src, ix_c0, c_loc, axis=1)
        pvA_x_vy = pvA_src if py == 1 else lax.dynamic_slice_in_dim(pvA_src, iy_v0, v_loc, axis=1)
        if psi_v_B_Y is None:
            partner_v = None
        else:
            pcB_y_cx = psi_c_Y if px == 1 else lax.dynamic_slice_in_dim(psi_c_Y, ix_c0, c_loc, axis=1)
            if nv % px == 0:
                v_xloc = nv // px
                ix_v0 = lax.axis_index("x") * jnp.int32(v_xloc)
                pvB_y_vx = (psi_v_B_Y if px == 1
                            else lax.dynamic_slice_in_dim(psi_v_B_Y, ix_v0, v_xloc, axis=1))
            else:
                v_xloc = None
                ix_v0 = None
                pvB_y_vx = psi_v_B_Y
            partner_v = (psi_v_B_Y, pcB_y_cx, pvB_y_vx, ix_v0, v_xloc, px)
        v_ctx = (pcA_y_cx, ix_c0, c_loc, partner_v)

        def _body(X_full, Xb_full, sc_c):
            WX_part, S_part_y = wterm((X_full, Xb_full, sc_c), mu, nu, sqrt_nk, v_encode_ctx=v_ctx)
            return _combine_wv_partial(WX_part, S_part_y, psi_c_X, pvA_x_vy, V_q0, enc, dec)

        return _chunked_trial_apply(
            X, Yc, sc, nc=nc, nv=nv, nk=nk, mesh_xy=mesh_xy, body_fn=_body,
        )

    xspec = P(None, "x", "y", None)
    psi_x, psi_y = P(None, None, None, "x"), P(None, None, None, "y")
    wspec = P("x", "y", None, None, None)
    pc_yx, pv_xy = P(None, "x", None, "y"), P(None, "y", None, "x")

    if not coupling:
        if fuse_factorized_v:
            return _shard_map_fn(
                _wv_stack,
                mesh=mesh_xy,
                in_specs=(xspec, psi_x, psi_y, pc_yx, pv_xy, wspec, P("x", "y"), P(), P()),
                out_specs=xspec,
                check_vma=False,
            )
        return _shard_map_fn(
            _w_stack,
            mesh=mesh_xy, in_specs=(xspec, psi_x, psi_y, wspec), out_specs=xspec,
        )

    legs = (psi_x, psi_y, psi_x, psi_y, wspec, P("x", "y"))
    if partner:
        return _shard_map_fn(
            _wv_pair,
            mesh=mesh_xy,
            in_specs=(xspec, xspec, P()) + legs + (psi_y, psi_x, psi_y, P(), P()),
            out_specs=xspec,
            check_vma=False,
        )
    return _shard_map_fn(
        lambda X, sc, pc_X, pc_Y, pv_X, pv_Y, W_R, V_q0, enc, dec: _wv_pair(
            X, None, sc, pc_X, pc_Y, pv_X, pv_Y, W_R, V_q0, None, None, None, enc, dec),
        mesh=mesh_xy,
        in_specs=(xspec, P()) + legs + (P(), P()),
        out_specs=xspec,
        check_vma=False,
    )


def _build_applier(mesh_xy: Mesh, nkx: int, nky: int, nkz: int, *, kernel: str,
                   exchange_channel: str, head_tensor: bool, coupling: bool,
                   partner: bool = False, occupations: bool = False):
    """The ONE assembly of the BSE operator on a trial stack: ``D``, factorized
    exchange ``V``, the head tensor and the screened direct term ``W``, for

    * the Tamm-Dancoff matvec ``A X`` (``coupling=False``;
      :func:`build_bse_stack_matvec`),
    * the pair applier ``A X + s B conj(X)`` (``coupling=True``) and the coupled
      applier ``A X + s B Yc`` (``partner=True``;
      :func:`build_bse_stack_pair_matvec`).

    The Tamm-Dancoff operator is the pair applier without its coupling encodes:
    the same ``D`` term, the same factorized exchange decode, the same W chain
    (:func:`_make_w`), with the antiresonant terms absent from the trace (not
    multiplied by zero).  Returns the jitted callable of the public builder.

    ``occupations`` adds the occupation weights as trailing operands (after
    the head operands): ``w`` (n_c, n_v, nk) real at ``P('x', 'y', None)``,
    ``sqrt(f_v - f_c)`` of the transitions of ``X``
    (``bse_preconditioner.occupation_weight_cv_k``), and with ``partner`` a
    second one, ``wb``, for the transitions of ``Yc``.  The kernel is scaled on
    both sides and the diagonal is not:

        A X + s B Yc  ->  D X + w * ( K_A (w * X) + s K_B (wb * Yc) ),

    so ``A = dE + sqrt(df) K sqrt(df)`` and ``B`` likewise.  A pair with
    ``w = 0`` is masked: its row and column of the kernel vanish and its
    diagonal is ``MASKED_PAIR_RY``, so it is no root of the window.  Without
    the flag the trace has no weight in it.
    """
    if kernel not in ("rpa", "bse"):
        raise ValueError(f"kernel must be 'rpa' or 'bse', got {kernel!r}")
    include_W = kernel == "bse"

    sh = make_bse_shardings(mesh_xy)
    rep = NamedSharding(mesh_xy, P())
    nk = nkx * nky * nkz
    # Screened direct + factorized exchange fused in ONE shard_map for kernel='bse';
    # standalone factorized exchange for kernel='rpa'.
    w_term = (
        _make_w(mesh_xy, nkx, nky, nkz, coupling=coupling, partner=partner,
                fuse_factorized_v=True)
        if include_W else None
    )
    v_term = None if include_W else (
        _make_v_term_pair_factorized(mesh_xy, partner=partner)
        if coupling else _make_v_term_factorized(mesh_xy)
    )
    head_term = _make_head_term(mesh_xy, pair=coupling) if head_tensor else None

    def _apply(X, Yc, s, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y,
               psi_c_Y_cX, psi_v_X_vY, eps_c, eps_v, W_R, V_q0,
               psi_c_A_Y, psi_v_A_X, psi_v_B_Y,
               D_head, M_head, w=None, wb=None):
        sqrt_nk = jnp.sqrt(jnp.asarray(nk, dtype=X.real.dtype))
        X_in = X                                  # the diagonal acts on the unweighted trial
        if occupations:
            # sqrt(df) on the kernel's input side; the output side is below.
            w_scale = w[None].astype(X.real.dtype)
            X = lax.with_sharding_constraint(w_scale * X, sh.X)
            if Yc is not None:
                Yc = lax.with_sharding_constraint(wb[None].astype(Yc.real.dtype) * Yc, sh.X)
        if coupling:
            # One sign per trial: a scalar (SDY's F or G) broadcasts.
            sc = jnp.broadcast_to(jnp.asarray(s).astype(X.dtype), X.shape[:1])
            Xb = jnp.conj(X) if Yc is None else Yc

        # ── D term: (ε_c − ε_v) · X  (batched, local) — the A block ONLY.  B
        #    carries no diagonal, so an SDY step applies D twice per step (once in
        #    F, once in G), not four times.
        delta_E = eps_c.T[None, :, None, :] - eps_v.T[None, None, :, :]
        if occupations:
            delta_E = jnp.where(w[None] > 0, delta_E, MASKED_PAIR_RY)
        D_term = lax.with_sharding_constraint(delta_E * X_in, sh.X)

        w_x = exchange_spin_weight(psi_c_X.shape[2], exchange_channel)
        enc, dec = w_x / sqrt_nk, 1.0 / sqrt_nk

        if include_W:
            if not coupling:
                K_out = w_term(
                    X, psi_c_X, psi_v_Y, psi_c_Y_cX, psi_v_X_vY, W_R, V_q0, enc, dec,
                )
            elif not partner:
                K_out = w_term(
                    X, sc, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, W_R, V_q0, enc, dec,
                )
            else:
                K_out = w_term(
                    X, Yc, sc, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, W_R, V_q0,
                    psi_c_A_Y, psi_v_A_X, psi_v_B_Y, enc, dec,
                )
        else:
            if not coupling:
                K_out = v_term(X, psi_c_X, psi_v_Y, psi_c_Y_cX, psi_v_X_vY, V_q0, enc, dec)
            elif not partner:
                K_out = v_term(X, sc, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, V_q0, enc, dec)
            else:
                K_out = v_term(
                    X, Yc, sc, psi_c_X, psi_c_Y, psi_v_Y,
                    psi_c_A_Y, psi_v_A_X, psi_v_B_Y, V_q0, enc, dec,
                )

        if head_tensor:
            D_head = lax.with_sharding_constraint(D_head, sh.M)
            M_head = lax.with_sharding_constraint(M_head, rep)
            if coupling:
                K_out = K_out + head_term(X, Xb, sc, D_head, M_head, enc, dec)
            else:
                K_out = K_out + head_term(X, D_head, M_head, enc, dec)

        if occupations:
            # sqrt(df) on the kernel's output side.
            return D_term + w_scale * K_out
        return D_term + K_out

    # D_head is transition-sharded P(None, 'x', 'y', None) inside head_term (constrained
    # via sh.M); keeping in_shardings None accepts both pre-sharded sh.M operands (zero
    # communication, zero replication) and legacy replicated callers (local slice).
    head = (None, None) if head_tensor else ()
    n_head = len(head)
    # The occupation weights: transition-tiled like the diagonal.
    wsh = NamedSharding(mesh_xy, P("x", "y", None))
    occ = ((wsh, wsh) if partner else (wsh,)) if occupations else ()

    def _tail(extra):
        """``(D_head, M_head, w, wb)`` from the trailing operands."""
        if len(extra) != n_head + len(occ):
            raise TypeError(f"the applier takes {n_head} head and {len(occ)} occupation "
                            f"trailing operand(s), got {len(extra)}")
        weights = tuple(extra[n_head:]) + (None,) * (2 - len(occ))
        return (tuple(extra[:n_head]) if head_tensor else (None, None)) + weights

    def _wrap(jitted, w_idx):
        return _BseApplier(jitted, mesh_xy, w_idx) if include_W else jitted

    if not coupling:
        def _matvec(X, psi_c_X, psi_v_Y, psi_c_Y_cX, psi_v_X_vY, eps_c, eps_v, W_R, V_q0, *extra):
            return _apply(X, None, None, psi_c_X, None, None, psi_v_Y,
                          psi_c_Y_cX, psi_v_X_vY, eps_c, eps_v, W_R, V_q0,
                          None, None, None, *_tail(extra))

        sh_c_yx = NamedSharding(mesh_xy, P(None, "x", None, "y"))
        sh_v_xy = NamedSharding(mesh_xy, P(None, "y", None, "x"))
        in_sh = (sh.X, sh.psi_x, sh.psi_y, sh_c_yx, sh_v_xy,
                 sh.eps, sh.eps, sh.W, sh.V) + head + occ
        return _wrap(jax.jit(_matvec, in_shardings=in_sh, out_shardings=sh.X), 7)

    operands = (sh.psi_x, sh.psi_y, sh.psi_x, sh.psi_y, sh.eps, sh.eps, sh.W, sh.V)
    if partner:
        def _couple(X, Yc, s, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v, W_R,
                    V_q0, psi_c_A_Y, psi_v_A_X, psi_v_B_Y, *extra):
            return _apply(X, Yc, s, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y,
                          None, None, eps_c, eps_v, W_R, V_q0,
                          psi_c_A_Y, psi_v_A_X, psi_v_B_Y, *_tail(extra))

        in_sh = (sh.X, sh.X, rep) + operands + (sh.psi_y, sh.psi_x, sh.psi_y) + head + occ
        return _wrap(jax.jit(_couple, in_shardings=in_sh, out_shardings=sh.X), 9)

    def _pair(X, s, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v, W_R, V_q0, *extra):
        return _apply(X, None, s, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y,
                      None, None, eps_c, eps_v, W_R, V_q0,
                      None, None, None, *_tail(extra))

    in_sh = (sh.X, rep) + operands + head + occ
    return _wrap(jax.jit(_pair, in_shardings=in_sh, out_shardings=sh.X), 8)


def make_w_term(mesh_xy: Mesh, nkx: int, nky: int, nkz: int):
    """The screened direct term ``(W X)`` of the TDA matvec as one ``shard_map``.

    Returns ``w_term(X, psi_c_X, psi_v_Y, W_R) -> WX`` with

    ``(WX)[b,c,v,k] = (1/N_k) Σ_{μνts} ψ*_c[k,t,μ] ψ_v[k,s,ν] Σ_k' W_μν(k-k') T_b[k',t,μ,s,ν]``,
    ``T_b[k',t,μ,s,ν] = Σ_{c'v'} ψ_c'[k',t,μ] ψ*_v'[k',s,ν] X[b,c',v',k']``
    (``docs/architecture/bse.md#hamiltonian``), the k' sum a k-grid
    convolution through ``W_R`` (``bse_gmres.ensure_W_R``).

    Shapes and shardings: ``X`` (b, n_c, n_v, nk) at ``P(None,'x','y',None)``;
    ``psi_c_X`` (nk, n_c, ns, μ) at ``P(None,None,None,'x')``; ``psi_v_Y``
    (nk, n_v, ns, ν) at ``P(None,None,None,'y')``; ``W_R`` (μ, ν, nkx, nky,
    nkz) at ``P('x','y',None,None,None)``; the result is X-shaped and
    X-sharded.  Units are those of ``W_R`` (Ry).  The c and v legs are any
    two orbital sets: the BSE passes conduction and valence, the TD-aGW model
    (``tdagw.model``) passes the whole TD window on both.

    Per block of trials: one gather of the block, a ``lax.scan`` over trials
    with no collective in the body, one reduce-scatter (``_gather_trial_block``,
    ``_scatter_trial_block``); the route (outer-product load or XLA encode +
    k-leading convolution) is chosen at trace time and announced once.
    """
    return _make_w(mesh_xy, nkx, nky, nkz)


def build_bse_stack_matvec(
    mesh_xy: Mesh,
    nkx: int,
    nky: int,
    nkz: int,
    *,
    kernel: str = "bse",
    head_tensor: bool = False,
    exchange_channel: str = "singlet",
    occupations: bool = False,
):
    """Build the trial-stack BSE matvec.

    Signature: ``matvec(X, psi_c_X, psi_v_Y, psi_c_Y_cX, psi_v_X_vY, eps_c,
    eps_v, W_R, V_q0, *extra) -> out``.

    ``occupations`` adds one trailing operand, the occupation weights
    ``w = sqrt(f_v - f_c)`` of the transitions: ``A = dE + w K w`` with
    zero-weight pairs masked (:func:`_build_applier`).

    Parameters
    ----------
    kernel : {'bse', 'rpa'}
        ``'bse'`` returns ``D + V - W`` (screened direct term fused with
        factorized exchange); ``'rpa'`` returns ``D + V`` (the W-term
        ``shard_map`` is not built).
    head_tensor : bool
        Add the cell-averaged nonanalytic exchange head as a rank-three term
        over the TRANSITION index, and take two extra runtime arguments
        ``(D_head, M_head)`` to carry it.  Default False traces a program with
        no head contraction in it at all — not a zero-valued one — so the
        off path is bit-identical, exactly as ``W_q0=None`` does for the
        screened-direct term in ``bse_davidson_helpers``.

        THE HEAD CANNOT LIVE IN THE μ BASIS, WHICH IS WHY IT IS A SEPARATE
        TERM.  The exchange tile's head channel is rank one in μ with a
        SCALAR Coulomb coefficient, and the object the cell average actually
        needs is ``M_ab = <v(q) q_a q_b>_cell`` — a tensor, whose contraction
        through μ would need ``∂_a ζ̃_μ`` and would break ``eval_vq``'s
        ``A = zt·√v`` factorisation.  It does not have to: the head's
        q-linear coefficient is the transition dipole, so

            K^head_{t,t'} = (1/N_k) · conj(d_a(t)) · M_ab · d_b(t')

        is rank three over transitions (``LT_HEAD_PROBLEM.md`` §6).

        ``D_head`` is ``conj(d)`` in the transition layout ``(k, c, v, a)`` at
        ``sh.M`` (``P(None, 'x', 'y', None)``); ``M_head`` is the real symmetric
        ``(3, 3)`` cell moment.  Hermiticity of the added term is then
        automatic: ``M_head`` real symmetric ⇒ ``K^head`` Hermitian.
    """
    return _build_applier(mesh_xy, nkx, nky, nkz, kernel=kernel,
                          exchange_channel=exchange_channel, head_tensor=head_tensor,
                          coupling=False, occupations=occupations)


# ===========================================================================
#  The non-TDA pair applier — SDY Algorithm 4's F and G, fused
# ===========================================================================

def build_bse_stack_pair_matvec(
    mesh_xy: Mesh,
    nkx: int,
    nky: int,
    nkz: int,
    *,
    kernel: str = "bse",
    exchange_channel: str = "singlet",
    head_tensor: bool = False,
    partner: bool = False,
    occupations: bool = False,
):
    """Build the real-linear pair applier ``pair(X, s, …) = A·X + s·B·conj(X)``,
    or, with ``partner``, the coupled applier ``couple(X, Yc, s, …) = A·X + s·B·Yc``.

    ``s = +1`` is Shao-da Jornada-Yang's ``F(x) = Ax + Bx̄``; ``s = -1`` is their
    ``G(v) = Av − Bv̄`` (Algorithm 4, arXiv:1611.02348).  ``s`` is a TRACED
    scalar, so ONE compiled program serves both halves of an SDY step and the
    compile count does not depend on how many steps run.

    Note ``F`` and ``G`` are **real**-linear only: ``F(αx) = αAx + ᾱBx̄`` is not
    ``αF(x)`` for complex ``α``.  Every consumer of this callable must therefore
    keep its coefficients real where they multiply a single pair vector
    (``solvers.bse_sp_davidson``'s paired form does: its basis is real-form).

    Parameters
    ----------
    kernel : {'bse', 'rpa'}
        ``'bse'`` returns ``D + V − W`` on the A block and ``V − W`` on the
        coupling block; ``'rpa'`` drops the screened-direct term from both.
    head_tensor : bool
        Add the cell-averaged exchange head to both blocks, with two more
        runtime operands ``(D_head, M_head)`` (the Tamm-Dancoff matvec's,
        :func:`build_bse_stack_matvec`).  The head is the ``G = 0`` term of the
        exchange, so it follows the exchange term's conjugations: the
        resonant encode carries ``d = conj(D_head)`` and the antiresonant
        encode ``conj(d) = D_head`` (the pair density ``psi_v conj(psi_c)`` is
        the conjugate of ``psi_c conj(psi_v)`` to the order the head keeps),

            A^head = (w_x / N_k) conj(d) M d^T,     B^head = (w_x / N_k) conj(d) M conj(d)^T,

        Hermitian and complex symmetric for a real symmetric ``M_head``.  The
        screened head has no such term: its overlaps ``<c k|v' k>`` vanish
        (``bse_head``), so the diagonal shift stays on ``A`` alone.
    partner : bool
        The antiresonant amplitude is an INDEPENDENT input ``Yc`` (where the
        default takes ``conj(X)``) and three partner wavefunction legs
        ``(psi_c_A_Y, psi_v_A_X, psi_v_B_Y)`` follow ``V_q0``: the form a finite
        pair momentum ``Q`` needs.  There the resonant pair is ``(c at k+Q, v at k)``
        and the antiresonant pair ``(v at k+Q, c at k)``, both labelled by ``k``,
        and the psi operands are read as

            psi_c_X   = psi_c(k+Q) on x,   psi_c_Y   = psi_c(k)   on y,
            psi_v_X   = psi_v(k+Q) on x,   psi_v_Y   = psi_v(k)   on y,
            psi_c_A_Y = psi_c(k+Q) on y,   psi_v_A_X = psi_v(k)   on x,
            psi_v_B_Y = psi_v(k+Q) on y,

        with ``eps_c = eps_c(k+Q)``, ``eps_v = eps_v(k)``, ``V_q0 = V(Q)``.
        The call returns the upper row ``A(Q) X + s B(Q) Yc`` of
        ``K = [[A, B], [B^H, A']]``.  The lower row is the same program on the
        partner operands (``bse_nontda.operand_sets``):
        ``conj(B^H X + A' Y) = couple(conj(Y), conj(X), 1, ...partner...)``,
        which holds for ``W_{mu nu}(q) = conj(W_{nu mu}(q))``.  At ``Q = 0``
        the two orbital sets coincide and ``couple(X, conj(X), s) = pair(X, s)``.
    occupations : bool
        Trailing operands ``w`` (and ``wb`` with ``partner``): the occupation
        weights ``sqrt(f_v - f_c)`` of the transitions of ``X`` (of ``Yc``).
        ``A = dE + w K_A w``, ``B = w K_B wb``; zero-weight pairs are masked
        (:func:`_build_applier`).  The partner's row takes them exchanged.
    """
    return _build_applier(mesh_xy, nkx, nky, nkz, kernel=kernel,
                          exchange_channel=exchange_channel, head_tensor=head_tensor,
                          coupling=True, partner=partner, occupations=occupations)


# ===========================================================================
#  The full (non-TDA) BSE matvec — two pair applications in one call
# ===========================================================================

def build_bse_stack_matvec_full(
    mesh_xy: Mesh,
    nkx: int,
    nky: int,
    nkz: int,
    *,
    kernel: str = "bse",
    exchange_channel: str = "singlet",
):
    """Build the optical full-BSE matvec ``[X; Y] -> H [X; Y]`` on the pair applier.

    ``H = [[A, B], [-B*, -A*]]`` (``bse_nontda`` module docstring): ``A = D + w_x V - W``
    Hermitian, ``B = w_x V^B - W^B`` complex symmetric.  With ``pair(x, s) = A x +
    s B conj(x)`` (:func:`build_bse_stack_pair_matvec`), ``z = X + conj(Y)`` and
    ``w = X - conj(Y)``,

        F = pair(z, +1) = A X + B Y + (A conj(Y) + B conj(X))
        G = pair(w, -1) = A X + B Y - (A conj(Y) + B conj(X))

    so ``X_out = (F + G)/2`` and ``Y_out = -(B* X + A* Y) = conj(G - F)/2``: exact
    algebra, one pair call on the ``2b`` trials ``[z; w]`` with signs ``[+1; -1]``.
    The A/B blocks are therefore the TDA matvec's kernels (the same encode,
    k-convolution, decode, block plan and fused route), and the live set is
    one T-family per rank whatever the trial width (the trial scan), where the
    ring matvec this replaces held ``n_trials`` of them.

    Signature: ``matvec(X_full, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v,
    W_R, V_q0) -> H X_full`` with ``X_full`` ``(2, b, n_c, n_v, nk)`` at
    ``P(None, None, 'x', 'y', None)`` (``make_bse_shardings(...).X_full``).
    ``kernel='rpa'`` drops ``W`` and ``W^B`` (``A = D + V``, ``B = V^B``).
    """
    sh = make_bse_shardings(mesh_xy)
    pair = build_bse_stack_pair_matvec(mesh_xy, nkx, nky, nkz, kernel=kernel,
                                     exchange_channel=exchange_channel)

    def _full(X_full, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v, W_R, V_q0):
        X, Yc = X_full[0], jnp.conj(X_full[1])
        b = X.shape[0]
        s = jnp.concatenate([jnp.ones((b,), X.real.dtype), -jnp.ones((b,), X.real.dtype)])
        FG = pair(jnp.concatenate([X + Yc, X - Yc], axis=0), s,
                  psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v, W_R, V_q0)
        F, G = FG[:b], FG[b:]
        return jnp.stack([0.5 * (F + G), 0.5 * jnp.conj(G - F)], axis=0)

    return jax.jit(
        _full,
        in_shardings=(sh.X_full, sh.psi_x, sh.psi_y, sh.psi_x, sh.psi_y,
                      sh.eps, sh.eps, sh.W, sh.V),
        out_shardings=sh.X_full,
    )
