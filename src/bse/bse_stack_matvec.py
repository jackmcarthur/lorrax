"""Batched trial-stack BSE matvec — one T-tensor alive regardless of n_trials.

``build_bse_stack_matvec`` returns a jitted

    matvec(X[n_trials, c, v, k], psi_c_X, psi_c_Y, psi_v_X, psi_v_Y,
           eps_c, eps_v, W_R, V_q0, M)  ->  out[n_trials, c, v, k]

for the TDA BSE (or RPA) Hamiltonian ``H = D + V - W`` (``D + V`` for RPA).

The exchange pair amplitude ``M[k,c,v,μ] = Σ_s conj(ψ_c) ψ_v`` is a pure function
of ψ (``compute_pair_amplitude``), so it is HOISTED to a matvec input
(precomputed ONCE per solve at load time, ``bse_io``) rather than rebuilt inside
every iteration — the matvec is a per-iteration black-box jit whose ψ args XLA
cannot hoist across calls (audit P3, ``reports/bse_refactor_map_2026-07-15/archive/
matvec_efficiency_audit``).  ONE copy, in the TRANSITION layout ``sh.M``: (c, v)
tiled exactly like X (c on x, v on y) and μ whole, so it is 1/P per rank and the
exchange encode and decode are both local contractions against the rank's own X
tile; the only collectives are two psums of a (n_trials, μ) vector
(``_exchange_U``).  It replaced two copies sharded on μ alone (``M_X`` μ on x,
``M_Y`` ν on y), 2·M/√P per rank.  ``psi_c_Y``/``psi_v_X`` are retained in the
signature for a uniform calling convention with the ring matvecs (they feed
only the coupling block's encode here).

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
whole TD band window, and reuses :func:`exchange_encode` /
:func:`exchange_decode` for its G-space Hartree term.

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
solve, one ``M`` decode, two encodes), which is worth 0.15% of the traffic and
is done because it falls out, not because it pays.  The diagonal ``D`` is
applied ONCE, not twice: ``B`` has no ``D`` term.
"""
from __future__ import annotations

import math
import weakref
from functools import lru_cache, partial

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


class _BseApplier:
    """Thin callable wrapper around the jitted BSE applier that auto-detects real ``W_R``.

    Forwards ``.lower`` / ``.trace`` and all other attributes directly to the
    underlying jitted function so abstract AOT pricing and lowering work unchanged.
    On concrete calls with a ``complex128`` ``W_R``, checks once per unique ``W_R``
    object whether ``max|Im(W_R)| / max|W_R| < 1e-12`` and dispatches on the real
    ``float64`` fast-path when it fits comfortably in device budget.
    """

    def __init__(self, fn, mesh_xy: Mesh, w_arg_idx: int):
        self._fn = fn
        self._mesh_xy = mesh_xy
        self._w_arg_idx = int(w_arg_idx)
        self._cached_w_src_ref = None
        self._cached_w_eff = None

    def _clear_w_cache(self):
        self._cached_w_src_ref = None
        self._cached_w_eff = None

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
        budget = device_budget_bytes()
        cap = max((int(budget) // 3) if budget else 0, 256 << 20)
        eff = maybe_real_w_r(w, self._mesh_xy) if (local_bytes // 2) <= cap else w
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
    """``(name, conv, fused)``: the W term's route for this mesh, grid, leg rank K and band count.

    ``'fused'``: the outer-product load forms T and its store contracts U with conj(ψ^X_c)
    (``fused`` is ``make_local_kconv_klead_outer_decode``'s ``(prep, apply)``): neither T nor U
    reaches HBM.  ``'outer'``: the load forms T (``conv``) and writes U; XLA decodes it.
    ``'xla'``: XLA builds T and the k-leading convolution writes U.  Decided at trace time and
    announced once (``[bse] W term:``, ``[bse] W term decode:``).
    """
    from ffi.gate import announce_once
    # Both native outer providers accept complex128 legs and complex128 or float64 W_R.
    # Keep the existing materialized convolution for C64 and mixed leg operands; no hidden casts.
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
                                             if why is None else "XLA on the stored U: " + why))
    if why is not None:
        return "outer", conv, None
    return "fused", conv, make_local_kconv_klead_outer_decode(mesh_xy, kgrid, norm="ortho")


def _w_layout(name):
    """The route's view of a ``W_R`` block (μ_b, ν_b, kx, ky, kz): k-minor for the outer
    load (a reshape), k-leading for the XLA route's convolution (a copy)."""
    return _w_r_klead if name == "xla" else _w_r_kminor


def _fused_decode(fused, L, R, W, pc, pc_t, conj_r):
    """The fused load's A (nk, c_full, ns, ν_b): ``pc_t`` is ψ^X_c tiled once per call
    (the whole tile), else this block's ``pc`` is tiled here."""
    prep, apply = fused
    return _rank_partial(apply(L, R, W, prep(pc) if pc_t is None else pc_t, conj_r=conj_r))


def _pair_blocks(name, conv, fused, kconv, pc_t, *, cast_real_w: bool = False):
    """``(block_AB, block_A)``: the W term on one (μ, ν) block, decoded through (t, μ).

    ``xs = (X_b, Xb_b, s_b)``: the whole trial, the antiresonant block and its sign; ``mu = (ψ^X_c, ψ^X_v)`` and
    ``nu = (ψ^Y_v, ψ^Y_c)``: the block's slices of the legs (the B encode's leg swap reads ψ^X_v on μ and
    ψ^Y_c on ν, :func:`_encode_T_B` / :func:`_outer_legs_B`), ``W`` the block of ``W_R`` in the
    route's layout (:func:`_w_layout`).  ``block_A`` is the resonant block alone, the
    Tamm-Dancoff W term: it reads ``xs[0]``, ``mu[0]`` and ``nu[0]`` only, so the Tamm-Dancoff
    matvec calls it with ``xs = (X_b,)``, ``mu = (ψ^X_c,)``, ``nu = (ψ^Y_v,)``.  ``block_AB`` is the
    fused applier's ONE chain of ``T_A + s·T_B`` (legs concatenated along K on the outer load).
    Each returns A (nk, c_full, ns, ν_b) for :func:`_blocked_w_term`.  Route ``xla``: T by
    :func:`_encode_T_A` / :func:`_encode_T_B`, :func:`_xla_conv`; ``outer``: T on the load from
    :func:`_outer_legs`, U stored; ``fused``: :func:`_fused_decode`.
    """
    if name == "xla":
        def chain(T, mu, W):
            return _decode_tm(_xla_conv(kconv, T, W, cast_real_w=cast_real_w), mu[0])

        def T_A(xs, mu, nu):
            return _encode_T_A(xs[0], mu[0], nu[0])

        def T_B(xs, mu, nu):
            return _encode_T_B(xs[1], nu[1], mu[1])
        return (lambda xs, mu, nu, W: chain(T_A(xs, mu, nu) + xs[2] * T_B(xs, mu, nu), mu, W),
                lambda xs, mu, nu, W: chain(T_A(xs, mu, nu), mu, W))

    def decode(L, R, cj, mu, W):
        if name == "outer":
            return _decode_tm(conv(L, R, W, conj_r=cj), mu[0])
        return _fused_decode(fused, L, R, W, mu[0], pc_t, cj)

    def block_AB(xs, mu, nu, W):
        L_A, R_A, cA = _outer_legs(xs[0], mu[0], nu[0])
        L_B, R_B = _outer_legs_B(xs[1], nu[1], mu[1])
        R_A = jnp.conj(R_A) if cA else R_A      # one convention for the concatenation
        return decode(jnp.concatenate([L_A, xs[2] * L_B], axis=-1),
                      jnp.concatenate([R_A, R_B], axis=1), False, mu, W)

    def block_A(xs, mu, nu, W):
        L_A, R_A, cA = _outer_legs(xs[0], mu[0], nu[0])
        return decode(L_A, R_A, cA, mu, W)

    return block_AB, block_A


def _fused_block_batch_A(fused, xs_batch, mu_i, nu_j, W_ij, pc_t, inv_leg=None):
    """Batched fused TDA decode over ``bt`` trials, reusing hoisted ``pc_t`` and trial-invariant leg."""
    prep, apply = fused
    pc_t = prep(mu_i[0]) if pc_t is None else pc_t
    X_batch = xs_batch[0]                                        # (bt, c_full, v_full, nk)
    if nu_j[0].shape[1] <= mu_i[0].shape[1]:
        L_b = jnp.einsum("kctM,bcvk->bktMv", mu_i[0], X_batch)   # (bt, nk, ns, bm, n_v)
        if inv_leg is not None:
            return _rank_partial(apply(L_b, inv_leg, W_ij, pc_t, conj_r=True, r_tiled=True))
        return _rank_partial(apply(L_b, nu_j[0], W_ij, pc_t, conj_r=True))
    R_b = jnp.einsum("kvsN,bcvk->bkcsN", jnp.conj(nu_j[0]), X_batch)  # (bt, nk, n_c, ns, bn)
    if inv_leg is not None:
        return _rank_partial(apply(inv_leg, R_b, W_ij, pc_t, conj_r=False, l_tiled=True))
    return _rank_partial(apply(jnp.moveaxis(mu_i[0], 1, -1), R_b, W_ij, pc_t, conj_r=False))


def _fused_block_batch_AB(fused, xs_batch, mu_i, nu_j, W_ij, pc_t, inv_leg=None):
    """Batched fused coupling-pair decode over ``bt`` trials, reusing hoisted ``pc_t``, ``W_ij``,
    and (when both A and B share a trial-invariant leg at minimal rank) hoisted 4-D ``inv_leg``."""
    prep, apply = fused
    pc_t = prep(mu_i[0]) if pc_t is None else pc_t
    X_batch, Xb_batch, s_batch = xs_batch
    bt = int(X_batch.shape[0])
    psi_c_X, psi_v_X = mu_i[0], mu_i[1]
    psi_v_Y, psi_c_Y = nu_j[0], nu_j[1]
    # Scale the compact (bt, n_c, n_v, nk) excitation once before einsum instead of
    # materializing a full (bt, nk, ns, bm, K) scaled copy of L_B.
    Xb_s = Xb_batch * s_batch[:, None, None, None]
    r_inv_ab = (psi_v_Y.shape[1] <= psi_c_X.shape[1]) and (psi_v_X.shape[1] >= psi_c_Y.shape[1])
    l_inv_ab = (psi_v_Y.shape[1] > psi_c_X.shape[1]) and (psi_v_X.shape[1] < psi_c_Y.shape[1])
    if r_inv_ab:
        L_A = jnp.einsum("kctM,bcvk->bktMv", psi_c_X, X_batch)
        L_B = jnp.einsum("kvtM,bcvk->bktMc", psi_v_X, Xb_s)
        L_cat = jnp.concatenate([L_A, L_B], axis=-1)
        if inv_leg is not None:
            return _rank_partial(apply(L_cat, inv_leg, W_ij, pc_t, conj_r=False, r_tiled=True))
        R_cat = jnp.concatenate([jnp.conj(psi_v_Y), jnp.conj(psi_c_Y)], axis=1)
        return _rank_partial(apply(L_cat, R_cat, W_ij, pc_t, conj_r=False))
    if l_inv_ab:
        R_A = jnp.einsum("kvsN,bcvk->bkcsN", jnp.conj(psi_v_Y), X_batch)
        R_B = jnp.einsum("kcsN,bcvk->bkvsN", jnp.conj(psi_c_Y), Xb_s)
        R_cat = jnp.concatenate([R_A, R_B], axis=2)
        if inv_leg is not None:
            return _rank_partial(apply(inv_leg, R_cat, W_ij, pc_t, conj_r=False, l_tiled=True))
        L_cat = jnp.concatenate(
            [jnp.moveaxis(psi_c_X, 1, -1), jnp.moveaxis(psi_v_X, 1, -1)], axis=-1)
        return _rank_partial(apply(L_cat, R_cat, W_ij, pc_t, conj_r=False))
    if psi_v_Y.shape[1] <= psi_c_X.shape[1]:
        L_A = jnp.einsum("kctM,bcvk->bktMv", psi_c_X, X_batch)
        R_A = jnp.broadcast_to(jnp.conj(psi_v_Y)[None], (bt,) + psi_v_Y.shape)
    else:
        L_A = jnp.broadcast_to(jnp.moveaxis(psi_c_X, 1, -1)[None],
                               (bt, psi_c_X.shape[0], psi_c_X.shape[2], psi_c_X.shape[3], psi_c_X.shape[1]))
        R_A = jnp.einsum("kvsN,bcvk->bkcsN", jnp.conj(psi_v_Y), X_batch)
    if psi_v_X.shape[1] <= psi_c_Y.shape[1]:
        L_B = jnp.broadcast_to(jnp.moveaxis(psi_v_X, 1, -1)[None],
                               (bt, psi_v_X.shape[0], psi_v_X.shape[2], psi_v_X.shape[3], psi_v_X.shape[1]))
        R_B = jnp.einsum("kcsN,bcvk->bkvsN", jnp.conj(psi_c_Y), Xb_s)
    else:
        L_B = jnp.einsum("kvtM,bcvk->bktMc", psi_v_X, Xb_s)
        R_B = jnp.broadcast_to(jnp.conj(psi_c_Y)[None], (bt,) + psi_c_Y.shape)
    L_cat = jnp.concatenate([L_A, L_B], axis=-1)
    R_cat = jnp.concatenate([R_A, R_B], axis=2)
    return _rank_partial(apply(L_cat, R_cat, W_ij, pc_t, conj_r=False))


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
    route : {'fused', 'outer', 'xla'}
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

    * The routes that store U (``outer``; ``xla``, whose T is U in place) take the largest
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
    if route not in ("fused", "outer", "xla"):
        raise ValueError(f"plan_w_blocks: route must be 'fused', 'outer' or 'xla', got {route!r}")
    nk, ns, mu_loc, nu_loc, n_c, rank = (int(v) for v in (nk, ns, mu_loc, nu_loc, n_c, rank))
    h = -(-rank // 4)                                    # K in the load's m8n8k4 chunks

    def largest_operand(bm, bn):                         # elements of the call's largest operand
        if route == "xla":
            return 0
        if route == "outer":                             # U, L, R
            return max(nk * ns * ns * bm * bn, nk * ns * bm * 4 * h, nk * 4 * h * ns * bn)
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


def _w_plan(name, rank, W_R, mu, nu):
    """The trace's block plan (:func:`plan_w_blocks`), announced once and priced.

    The price is the W term's per-rank live set: the resident ``W_R`` tile and ψ legs, and per
    trial the route's block transients (the stored U, the laid-out ``W_R`` block, A and its
    accumulator, the outer load's legs, the fused handler's scratch at most U/16).  It is
    booked to the open section (``lxkit.memory.book``) and admitted against
    ``device_budget_bytes()`` (``lxkit.memory.admit``: over it, one warning); it never sizes the blocks.
    """
    from ffi.gate import announce_once
    mu_loc, nu_loc = int(W_R.shape[0]), int(W_R.shape[1])
    nk = int(np.prod(W_R.shape[2:]))
    n_c, ns = int(mu[0].shape[1]), int(mu[0].shape[2])
    plan = plan_w_blocks(name, nk=nk, ns=ns, mu_loc=mu_loc, nu_loc=nu_loc, n_c=n_c, rank=rank)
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
    memory.admit("bse.w_term", priced, device_budget_bytes())
    return plan


def _take_block(arrays, i, b, n):
    """Block ``i`` (traced) of width ``b`` along the LAST axis, of length ``n``, of each array; and its start.

    The block starts at ``min(i·b, n − b)``: the last block is clamped to end at ``n``, and the
    rows it shares with block ``i − 1`` (those below ``i·b``) are zeroed, so every row of the
    axis is live in exactly one block.
    """
    start = jnp.minimum(i * b, n - b)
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


def _blocked_w_term(plan, W_R, w_layout, *, route_name: str, rank: int,
                    conv=None, fused=None, kconv=None, coupling: bool = False,
                    cast_real_w: bool = False):
    """``wterm(xs_full, mu, nu, sqrt_nk) -> WX``: this rank's ``(n_trials, c_full, v_full, nk)``
    W-term partial summed over the ``(μ, ν)`` blocks of ``plan``.

    INVERTED LOOP ORDER: ``(ν_block, μ_block)`` OUTER, ``trial`` BATCH INNER.
    Hoisting the ``(ν, μ)`` block loop outside the trial loop lets every block:

    * slice and lay out ``W_ij`` ONCE for the whole trial batch (not ``n_trials`` times),
    * prepare ``Pcr = prep(ψ^X_c)`` ONCE per ``(ν_block, μ_block)`` (eliminating
      ``(n_trials - 1) · nm · nn`` redundant pads/transposes),
    * prepare the trial-invariant leg (``Rr`` per ``ν_block`` when ``n_v <= n_c``, or
      ``Lr`` per ``μ_block`` when ``n_c < n_v``) ONCE outside the trial loop, and
    * on the ``fused`` route, dispatch ONE batched ``lrx_kconv_outer_decode`` call that
      streams ``W_ij`` once across all ``bt`` trials in L2.

    On ``outer`` and ``xla`` (which materialize ``T``/``U``), the innermost ``lax.scan``
    over trials uses ``unroll=1`` so ONLY ONE ``T``/``U`` block is alive at a time.
    For very large ``n_trials``, trials are tiled into byte-driven batches ``bt`` via
    ``runtime.tiles.tile_units`` so ``A_j`` and legs never exceed half of ``TILE_BYTES``.
    """
    (bm, nm), (bn, nn) = plan
    mu_loc, nu_loc = int(W_R.shape[0]), int(W_R.shape[1])
    nk = int(np.prod(W_R.shape[2:]))

    def wterm(xs_full, mu, nu, sqrt_nk):
        n_trials = int(xs_full[0].shape[0])
        _, n_c, ns = (int(n) for n in mu[0].shape[:3])
        n_v = int(nu[0].shape[1])
        r_inv_tda = (not coupling) and (n_v <= n_c)
        r_inv_ab = coupling and (n_v == n_c)

        # Byte-driven trial batch cap (fits half of TILE_BYTES for A_j + fused legs).
        leg_bytes = 4 * -(-rank // 4) * (bm + bn) if route_name == "fused" else 0
        per_trial = 16 * nk * ns * (n_c * bn + leg_bytes)
        bt_fit = tiles.tile_units(2 * per_trial, n_trials, floor=1)
        n_tbatches = -(-n_trials // bt_fit)
        bt = -(-n_trials // n_tbatches)

        # Single-trial block callables for the outer / xla routes (keeps 1 T/U alive).
        if route_name != "fused":
            block_AB, block_A = _pair_blocks(
                route_name, conv, None, kconv, None, cast_real_w=cast_real_w)
            single_block = block_AB if coupling else block_A

        def _eval_block_outer_or_xla(xs_batch, mu_i, nu_j, W_ij):
            # Zero-lax.scan fast path for single-trial batches (cuts trace/compile bloat on small-tier tails).
            if int(xs_batch[0].shape[0]) == 1:
                if route_name == "outer" and not coupling:
                    X_0 = xs_batch[0][0]
                    if n_v <= n_c:
                        L_b = jnp.einsum("kctM,cvk->ktMv", mu_i[0], X_0)
                        return _rank_partial(_decode_tm(conv(L_b, nu_j[0], W_ij, conj_r=True), mu_i[0]))[None]
                    R_b = jnp.einsum("kvsN,cvk->kcsN", jnp.conj(nu_j[0]), X_0)
                    return _rank_partial(_decode_tm(conv(jnp.moveaxis(mu_i[0], 1, -1), R_b, W_ij, conj_r=False), mu_i[0]))[None]
                xs_0 = tuple(a[0] for a in xs_batch)
                return _rank_partial(single_block(xs_0, mu_i, nu_j, W_ij))[None]
            if route_name == "outer" and not coupling:
                # Hoist the trial-invariant leg out of the trial scan.
                if n_v <= n_c:
                    R_inv = nu_j[0]
                    def _t_step(_, X_b):
                        L_b = jnp.einsum("kctM,cvk->ktMv", mu_i[0], X_b)
                        return None, _rank_partial(_decode_tm(conv(L_b, R_inv, W_ij, conj_r=True), mu_i[0]))
                    _, A_ij = lax.scan(_t_step, None, xs_batch[0], unroll=1)
                    return A_ij
                L_inv = jnp.moveaxis(mu_i[0], 1, -1)
                def _t_step(_, X_b):
                    R_b = jnp.einsum("kvsN,cvk->kcsN", jnp.conj(nu_j[0]), X_b)
                    return None, _rank_partial(_decode_tm(conv(L_inv, R_b, W_ij, conj_r=False), mu_i[0]))
                _, A_ij = lax.scan(_t_step, None, xs_batch[0], unroll=1)
                return A_ij

            def _t_step(_, xs_b):
                return None, _rank_partial(single_block(xs_b, mu_i, nu_j, W_ij))
            _, A_ij = lax.scan(_t_step, None, xs_batch, unroll=1)
            return A_ij

        def _run_batch(xs_batch):
            if nm * nn == 1:
                W = w_layout(W_R)
                if route_name == "fused":
                    prep, apply = fused
                    pc_t = prep(mu[0])
                    if coupling:
                        inv = (apply.prep_r(jnp.concatenate([jnp.conj(nu[0]), jnp.conj(nu[1])], axis=1))
                               if r_inv_ab else None)
                        A_b = _fused_block_batch_AB(fused, xs_batch, mu, nu, W, pc_t, inv_leg=inv)
                    else:
                        inv = (apply.prep_r(nu[0]) if r_inv_tda
                               else apply.prep_l(jnp.moveaxis(mu[0], 1, -1)))
                        A_b = _fused_block_batch_A(fused, xs_batch, mu, nu, W, pc_t, inv_leg=inv)
                else:
                    A_b = _eval_block_outer_or_xla(xs_batch, mu, nu, W)
                return _decode_v_batch(A_b, nu[0], sqrt_nk)

            def nu_step(WX, j):
                nu_j, n0 = _take_block(nu, j, bn, nu_loc)
                rr_inv = (fused[1].prep_r(nu_j[0]) if (route_name == "fused" and r_inv_tda)
                          else (fused[1].prep_r(jnp.concatenate([jnp.conj(nu_j[0]), jnp.conj(nu_j[1])], axis=1))
                                if (route_name == "fused" and r_inv_ab) else None))

                def mu_step(A_j, i):
                    mu_i, m0 = _take_block(mu, i, bm, mu_loc)
                    W_ij = w_layout(_w_block(W_R, m0, n0, bm, bn))
                    if route_name == "fused":
                        pc_t = fused[0](mu_i[0])
                        if coupling:
                            A_ij = _fused_block_batch_AB(
                                fused, xs_batch, mu_i, nu_j, W_ij, pc_t, inv_leg=rr_inv)
                        elif r_inv_tda:
                            A_ij = _fused_block_batch_A(
                                fused, xs_batch, mu_i, nu_j, W_ij, pc_t, inv_leg=rr_inv)
                        else:
                            lr_inv = fused[1].prep_l(jnp.moveaxis(mu_i[0], 1, -1))
                            A_ij = _fused_block_batch_A(
                                fused, xs_batch, mu_i, nu_j, W_ij, pc_t, inv_leg=lr_inv)
                    else:
                        A_ij = _eval_block_outer_or_xla(xs_batch, mu_i, nu_j, W_ij)
                    return A_j + A_ij, None

                A0 = mark_varying(jnp.zeros((int(xs_batch[0].shape[0]), nk, n_c, ns, bn), mu[0].dtype),
                                  ("x", "y"))
                A_j, _ = lax.scan(mu_step, A0, jnp.arange(nm), unroll=1)
                return WX + _decode_v_batch(A_j, nu_j[0], sqrt_nk), None

            WX0 = mark_varying(jnp.zeros((int(xs_batch[0].shape[0]), n_c, n_v, nk), mu[0].dtype),
                               ("x", "y"))
            WX, _ = lax.scan(nu_step, WX0, jnp.arange(nn), unroll=1)
            return WX

        if n_tbatches == 1:
            return _run_batch(xs_full)

        def tb_step(WX_all, tb):
            b0 = jnp.minimum(tb * bt, n_trials - bt)
            xs_tb = tuple(lax.dynamic_slice_in_dim(a, b0, bt, axis=0) for a in xs_full)
            out_tb = _run_batch(xs_tb)
            return lax.dynamic_update_slice_in_dim(WX_all, out_tb, b0, axis=0), None

        WX_init = mark_varying(jnp.zeros((n_trials, n_c, n_v, nk), mu[0].dtype), ("x", "y"))
        WX_all, _ = lax.scan(tb_step, WX_init, jnp.arange(n_tbatches), unroll=1)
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


def exchange_encode(X, M):
    """This rank's partial of the k-summed exchange encode, ``S[b,μ] = Σ_{kcv} M*[k,c,v,μ] X[b,c,v,k]``.

    ``X`` (b, c_loc, v_loc, nk) and ``M`` (nk, c_loc, v_loc, μ) are the rank's
    tiles in the transition layout ``P(None,'x','y',None)``, so the result is
    the (b, μ) partial over this rank's (c, v) tile; a psum over ('x','y')
    completes it.  Conjugated vertex on the encode leg (``_tda`` below).
    """
    return jnp.einsum("kcvN,bcvk->bN", jnp.conj(M), X)


def exchange_decode(M, U):
    """The exchange decode ``out[b,c,v,k] = Σ_μ M[k,c,v,μ] U[b,μ]`` on the rank's (c, v) tile.

    ``U`` (b, μ) is replicated; the output is X-tiled, (b, c_loc, v_loc, nk).
    """
    return jnp.einsum("kcvM,bM->bcvk", M, U)


def _exchange_U(S_part, V_q0):
    """Inside the (x, y) shard_map: the exchange term's factored reductions.

    ``S_part`` (b, μ) is this rank's partial of the k-summed encode, contracted
    over its own (c, v) transition tile; ``V_q0`` its (μ_x, ν_y) tile.
    ``psum_scatter('y')`` followed by ``psum('x')`` delivers each rank's
    completed ``ν_y`` slice without materializing a full replicated ``(b, μ)``
    buffer; ``psum('y')`` followed by ``all_gather('x')`` completes and
    replicates ``U = V_q0 · S`` without zero-padding or reducing empty rows.
    """
    S_y = ordered_psum(
        ordered_psum_scatter(S_part, "y", scatter_dimension=1, tiled=True),
        "x",
    )
    U_x = jnp.einsum("MN,bN->bM", V_q0, S_y)                    # (b, μ_x) partial in ν
    return lax.all_gather(ordered_psum(U_x, "y"), "x", axis=1, tiled=True)


def _make_v_term(mesh_xy, pair: bool):
    """The exchange (V) term on the transition layout, one shard_map.

    ``pair=False``: ``f(X, M, V_q0, enc, dec) = dec · M (V_q0 (enc · M† X))``.
    ``pair=True``:  ``f(X, Yc, sc, M, Mb, V_q0, enc, dec)`` adds the coupling
    block's encode ``sc · Mb^T Yc`` before the ONE V_q0 solve.  ``Mb`` is the
    antiresonant pair density ``sum_s psi_v(k+Q) conj(psi_c(k))`` in M's
    layout; at Q = 0 it is ``M`` itself (the bare vertex) and ``Yc`` is
    ``conj(X)``.  X, Yc, M and Mb are all (c on x, v on y), so both encodes
    and the decode are rank-local; ``enc``/``dec`` are the scalar
    normalisations.
    """
    xspec = P(None, "x", "y", None)

    def _tda(X, M, V_q0, enc, dec):
        S = exchange_encode(X, M) * enc                            # (b, μ) partial
        return exchange_decode(M, _exchange_U(S, V_q0)) * dec

    def _pair(X, Yc, sc, M, Mb, V_q0, enc, dec):
        S = (exchange_encode(X, M)
             + sc[:, None] * jnp.einsum("kcvN,bcvk->bN", Mb, Yc)) * enc
        return exchange_decode(M, _exchange_U(S, V_q0)) * dec

    if pair:
        return _shard_map_fn(_pair, mesh=mesh_xy,
                             in_specs=(xspec, xspec, P(), xspec, xspec, P("x", "y"), P(), P()),
                             out_specs=xspec, check_vma=False)
    return _shard_map_fn(_tda, mesh=mesh_xy,
                         in_specs=(xspec, xspec, P("x", "y"), P(), P()),
                         out_specs=xspec, check_vma=False)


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
            partner: bool = False):
    """The screened direct term as ONE ``shard_map`` over ('x', 'y'): the body of
    the Tamm-Dancoff matvec's W term and of the pair applier's.

    ``coupling=False``: ``w(X, psi_c_X, psi_v_Y, W_R) -> W X``, the resonant
    block alone (:func:`make_w_term`).  ``coupling=True``: ``w(X, sc, psi_c_X,
    psi_c_Y, psi_v_X, psi_v_Y, W_R) -> W_A X + sc W_B conj(X)``, the fused pair;
    with ``partner`` the antiresonant block is an input, ``w(X, Yc, sc, ...)``.

    The two differ in ONE place, the block the trial scan calls
    (:func:`_pair_blocks`): ``block_A`` on ``(X_b,)`` or ``block_AB`` on
    ``(X_b, Xb_b, s_b)``.  Route, (μ, ν) block plan, the trial block's gather and
    the one reduce-scatter are the same lines.
    """
    nk = nkx * nky * nkz
    # The W-term k-convolution: the router's outer-product factory when it serves
    # the band rank K (decided at trace time, announced once), else the local
    # k-leading factory on an XLA-built T; one call per trial.
    kconv = make_local_kconv_klead(mesh_xy, (nkx, nky, nkz), norm="ortho")
    cast_real_w = kconv_backend(mesh_xy, (nkx, nky, nkz)) != "xla"
    outer_route = _make_outer_router(mesh_xy, (nkx, nky, nkz))

    def _blocks(k_rank, mu, nu, W_R, operand_dtypes, *, is_coupling: bool):
        """Route, block plan and the inverted block-outer / trial-inner callable."""
        psi_c_X = mu[0]
        name, conv, fused = _w_route(outer_route, k_rank, mesh_xy, (nkx, nky, nkz), psi_c_X.shape[1],
            operand_dtypes=operand_dtypes)
        plan = _w_plan(name, k_rank, W_R, mu, nu)
        return _blocked_w_term(
            plan, W_R, _w_layout(name), route_name=name, rank=k_rank,
            conv=conv, fused=fused, kconv=kconv, coupling=is_coupling,
            cast_real_w=cast_real_w)

    # ── W term: one shard_map over ('x','y'); (ν_block, μ_block) outer, trial batch inner ──
    def _w_stack(X, psi_c_X, psi_v_Y, W_R):
        sqrt_nk = jnp.sqrt(jnp.asarray(nk, dtype=X.real.dtype))
        rank = min(psi_c_X.shape[1], psi_v_Y.shape[1])
        mu, nu = (psi_c_X,), (psi_v_Y,)
        wterm = _blocks(
            rank, mu, nu, W_R, (X.dtype, psi_c_X.dtype, psi_v_Y.dtype, W_R.dtype),
            is_coupling=False)
        X_full = _gather_trial_block(X)
        WX = wterm((X_full,), mu, nu, sqrt_nk)
        return _scatter_trial_block(WX, mesh_xy)

    def _w_pair(X, Yc, sc, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, W_R):
        sqrt_nk = jnp.sqrt(jnp.asarray(nk, dtype=X.real.dtype))
        X_full = _gather_trial_block(X)                     # (b, c, v, nk)
        Xb_full = jnp.conj(X_full) if Yc is None else _gather_trial_block(Yc)
        rank = min(psi_c_X.shape[1], psi_v_Y.shape[1])
        mu, nu = (psi_c_X, psi_v_X), (psi_v_Y, psi_c_Y)
        wterm = _blocks(
            2 * rank, mu, nu, W_R,
            (X.dtype, psi_c_X.dtype, psi_c_Y.dtype, psi_v_X.dtype, psi_v_Y.dtype, W_R.dtype),
            is_coupling=True)
        WX = wterm((X_full, Xb_full, sc), mu, nu, sqrt_nk)
        return _scatter_trial_block(WX, mesh_xy)

    xspec = P(None, "x", "y", None)
    psi_x, psi_y, wspec = P(None, None, None, "x"), P(None, None, None, "y"), P("x", "y", None, None, None)
    if not coupling:
        return _shard_map_fn(_w_stack, mesh=mesh_xy, in_specs=(xspec, psi_x, psi_y, wspec),
                             out_specs=xspec)
    legs = (psi_x, psi_y, psi_x, psi_y, wspec)
    if partner:
        return _shard_map_fn(_w_pair, mesh=mesh_xy, in_specs=(xspec, xspec, P()) + legs,
                             out_specs=xspec)
    return _shard_map_fn(lambda X, sc, *rest: _w_pair(X, None, sc, *rest), mesh=mesh_xy,
                         in_specs=(xspec, P()) + legs, out_specs=xspec)


def _build_applier(mesh_xy: Mesh, nkx: int, nky: int, nkz: int, *, kernel: str,
                   exchange_channel: str, head_tensor: bool, coupling: bool,
                   partner: bool = False, occupations: bool = False):
    """The ONE assembly of the BSE operator on a trial stack: ``D``, the exchange
    ``V``, the head tensor and the screened direct term ``W``, for

    * the Tamm-Dancoff matvec ``A X`` (``coupling=False``;
      :func:`build_bse_stack_matvec`),
    * the pair applier ``A X + s B conj(X)`` (``coupling=True``) and the coupled
      applier ``A X + s B Yc`` (``partner=True``;
      :func:`build_bse_stack_pair_matvec`).

    The Tamm-Dancoff operator is the pair applier without its coupling encodes:
    the same ``D`` term, the same exchange decode, the same W chain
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
    # The screened direct term: one shard_map, (ν_block, μ_block) outer, trial batch inner.
    w_term = _make_w(mesh_xy, nkx, nky, nkz, coupling=coupling, partner=partner) if include_W else None
    v_term = _make_v_term(mesh_xy, pair=coupling)
    head_term = _make_head_term(mesh_xy, pair=coupling) if head_tensor else None

    def _apply(X, Yc, s, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v, W_R, V_q0, M, Mb,
               D_head, M_head, w=None, wb=None):
        # M (transition layout, sh.M): the hoisted exchange pair amplitude,
        # precomputed once per solve (audit P3).  Without a coupling, psi_c_Y /
        # psi_v_X are unread (the coupling block's legs).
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

        # ── V term: B1 dense exchange, k-summed encode + broadcast decode ──────
        # A: K^x = M V M†: conjugated vertex on the encode leg, bare vertex on the
        #    decode.  Fixed by the transition density <0|ρ̂|Ψ> = Σ A_cvk ψ_ck ψ*_vk;
        #    the reverse assignment builds conj(K^x), which cannot be covariant
        #    alongside the (correct, untouched) W term.
        # B: K^x_B = M V Mb^T — the antiresonant pair density on the encode leg
        #    (at Q = 0 Mb = M, the BARE vertex: Henneke Eq. 2-20's conjugated
        #    pairing ⟨M_t|v|conj(M_t')⟩).  DO NOT "improve" this conjugation: the
        #    exchange conjugation is settled and re-litigating it is a known failure.
        # The encode carries the scalar-singlet weight (2 scalar, 1 spinor).
        # Encode k-SUMMED S, U = V_q0 S, decode M U broadcast over k — all against
        # the rank's own (c, v) tile; ``_exchange_U`` holds the two (b, μ) psums.
        # One V_q0 solve serves both blocks.
        w_x = exchange_spin_weight(psi_c_X.shape[2], exchange_channel)
        if coupling:
            VX = v_term(X, Xb, sc, M, Mb, V_q0, w_x / sqrt_nk, 1.0 / sqrt_nk)
        else:
            VX = v_term(X, M, V_q0, w_x / sqrt_nk, 1.0 / sqrt_nk)

        if head_tensor:
            # ── Head term: transition-sharded D_head on P(None, 'x', 'y', None)
            #    with local contraction + ordered_psum(('x', 'y')) on (b, 3).
            #    D_head = conj(d), so conj(D_head) is the bare dipole on the
            #    resonant encode and D_head on the antiresonant encode.
            D_head = lax.with_sharding_constraint(D_head, sh.M)
            M_head = lax.with_sharding_constraint(M_head, rep)
            if coupling:
                VX = VX + head_term(X, Xb, sc, D_head, M_head, w_x / sqrt_nk, 1.0 / sqrt_nk)
            else:
                VX = VX + head_term(X, D_head, M_head, w_x / sqrt_nk, 1.0 / sqrt_nk)

        if not include_W:
            if occupations:
                return D_term + w_scale * VX
            return D_term + VX

        if not coupling:
            WX = w_term(X, psi_c_X, psi_v_Y, W_R)
        elif Yc is None:
            WX = w_term(X, sc, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, W_R)
        else:
            WX = w_term(X, Yc, sc, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, W_R)
        if occupations:
            # sqrt(df) on the kernel's output side.
            return D_term + w_scale * (VX - WX)
        return D_term + VX - WX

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
                            f"operand(s) after M, got {len(extra)}")
        weights = tuple(extra[n_head:]) + (None,) * (2 - len(occ))
        return (tuple(extra[:n_head]) if head_tensor else (None, None)) + weights

    def _wrap(jitted, w_idx):
        return _BseApplier(jitted, mesh_xy, w_idx) if include_W else jitted

    if not coupling:
        def _matvec(X, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v, W_R, V_q0, M, *extra):
            return _apply(X, None, None, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v, W_R,
                          V_q0, M, None, *_tail(extra))

        # psi_c_Y / psi_v_X are not read (the coupling block's legs): unconstrained,
        # so a TDA payload may pass None for them (the loader's coupling_legs=False).
        return _wrap(jax.jit(_matvec, in_shardings=(sh.X, sh.psi_x, None, None, sh.psi_y,
                                                    sh.eps, sh.eps, sh.W, sh.V, sh.M) + head + occ,
                             out_shardings=sh.X), 7)

    operands = (sh.psi_x, sh.psi_y, sh.psi_x, sh.psi_y, sh.eps, sh.eps, sh.W, sh.V, sh.M)
    if partner:
        def _couple(X, Yc, s, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v, W_R,
                    V_q0, M, Mb, *extra):
            return _apply(X, Yc, s, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v, W_R,
                          V_q0, M, Mb, *_tail(extra))

        return _wrap(jax.jit(_couple, in_shardings=(sh.X, sh.X, rep) + operands + (sh.M,) + head + occ,
                             out_shardings=sh.X), 9)

    def _pair(X, s, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v, W_R, V_q0, M, *extra):
        return _apply(X, None, s, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v, W_R,
                      V_q0, M, M, *_tail(extra))

    return _wrap(jax.jit(_pair, in_shardings=(sh.X, rep) + operands + head + occ,
                         out_shardings=sh.X), 8)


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

    ``occupations`` adds one trailing operand, the occupation weights
    ``w = sqrt(f_v - f_c)`` of the transitions: ``A = dE + w K w`` with
    zero-weight pairs masked (:func:`_build_applier`).

    Parameters
    ----------
    kernel : {'bse', 'rpa'}
        ``'bse'`` returns ``D + V - W`` (screened direct term); ``'rpa'`` returns
        ``D + V`` (the W-term ``shard_map`` is not built).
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

        is rank three over transitions and belongs beside ``M``,
        where this matvec already carries rank-three objects
        (``LT_HEAD_PROBLEM.md`` §6).

        Structurally it IS the exchange term with ``(M, M, V_q0)``
        replaced by ``(D_head, D_head, M_head)``, which is why it reuses the
        same encode/decode shape and the same ``1/N_k``.  ``D_head`` is
        ``conj(d)`` with the same ``(k, c, v, a)`` layout as ``M`` and a
        Cartesian axis of length 3 where μ was; ``M_head`` is the real
        symmetric ``(3, 3)`` cell moment.  Hermiticity of the added term is
        then automatic: ``M`` real symmetric ⇒ ``K^head`` Hermitian.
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
        default takes ``conj(X)``) and its exchange vertex a separate operand
        ``Mb`` after ``M``: the form a finite pair momentum ``Q`` needs.  There
        the resonant pair is ``(c at k+Q, v at k)`` and the antiresonant pair
        ``(v at k+Q, c at k)``, both labelled by ``k``, and the four psi operands
        are read as

            psi_c_X = psi_c(k+Q) on x,   psi_c_Y = psi_c(k)   on y,
            psi_v_X = psi_v(k+Q) on x,   psi_v_Y = psi_v(k)   on y,

        with ``eps_c = eps_c(k+Q)``, ``eps_v = eps_v(k)``, ``V_q0 = V(Q)``,
        ``M = sum_s conj(psi_c(k+Q)) psi_v(k)`` and
        ``Mb = sum_s conj(psi_c(k)) psi_v(k+Q)``.  The call returns the upper
        row ``A(Q) X + s B(Q) Yc`` of ``K = [[A, B], [B^H, A']]``.  The lower
        row is the same program on the partner operands
        (``bse_nontda.operand_sets``): ``conj(B^H X + A' Y) =
        couple(conj(Y), conj(X), 1, ...partner...)``, which holds for
        ``W_{mu nu}(q) = conj(W_{nu mu}(q))``.  At ``Q = 0`` the two orbital
        sets coincide, ``Mb = M``, and ``couple(X, conj(X), s) = pair(X, s)``.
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
    W_R, V_q0, M) -> H X_full`` with ``X_full`` ``(2, b, n_c, n_v, nk)`` at
    ``P(None, None, 'x', 'y', None)`` (``make_bse_shardings(...).X_full``).
    ``kernel='rpa'`` drops ``W`` and ``W^B`` (``A = D + V``, ``B = V^B``).
    """
    sh = make_bse_shardings(mesh_xy)
    pair = build_bse_stack_pair_matvec(mesh_xy, nkx, nky, nkz, kernel=kernel,
                                     exchange_channel=exchange_channel)

    def _full(X_full, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v, W_R, V_q0, M):
        X, Yc = X_full[0], jnp.conj(X_full[1])
        b = X.shape[0]
        s = jnp.concatenate([jnp.ones((b,), X.real.dtype), -jnp.ones((b,), X.real.dtype)])
        FG = pair(jnp.concatenate([X + Yc, X - Yc], axis=0), s,
                  psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v, W_R, V_q0, M)
        F, G = FG[:b], FG[b:]
        return jnp.stack([0.5 * (F + G), 0.5 * jnp.conj(G - F)], axis=0)

    return jax.jit(
        _full,
        in_shardings=(sh.X_full, sh.psi_x, sh.psi_y, sh.psi_x, sh.psi_y,
                      sh.eps, sh.eps, sh.W, sh.V, sh.M),
        out_shardings=sh.X_full,
    )
