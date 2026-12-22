"""Shared operands and the shifted GMRES resolvent solve of the sharded ISDF-BSE.

What the BSE drivers (``bse_w_exact``, ``w_ladder``,
``head_resolvent``, ``bse_davidson_helpers``, ``tdagw.model``) import from here:

* the operands of the ring/stack matvec: :func:`ensure_W_R` (reciprocal ``W_q`` to
  real-space ``W_R``), :func:`matvec_operands`, :func:`ladder_matvec_operands`,
  :func:`_apply_shifted_matvec` (``(z - H) x``);
* the GMRES resolvent solve ``(z - H)^{-1} b``: :func:`_gmres_solve_core`
  (diagonally right-preconditioned, while-loop exit), with the rank-k spectral
  deflation (:func:`harvest_spectral_deflation`, :func:`apply_spectral_deflation`)
  and the diagonal preconditioner :func:`build_preconditioner_diagonal_sharded`.

The module was ``bse_feast`` until 2026-11-27: the FEAST contour eigensolver
(``feast = true``: GMRES solves at quadrature nodes plus Rayleigh-Ritz) and
its ``python -m bse.bse_feast`` entry point were retired then; ``full_bse =
true`` with ``full_bse_solver = davidson`` solves the full BSE.
"""
from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache, partial
import math
import weakref
import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from distrib_la import eigh_local, lstsq_hessenberg_local, lstsq_local
from .bse_ring_comm import make_bse_shardings
from .bse_head import head_shifted_eps_c
from .bse_davidson_helpers import build_bse_exact_diagonal
from common.units import RYD_TO_EV
from .bse_io import make_w_densifier


#: Ry -> eV, from ``common.units``.  Name kept: ``bse_w_exact`` imports
#: ``RY_TO_EV_DEFAULT`` from here.
RY_TO_EV_DEFAULT = RYD_TO_EV


@lru_cache(maxsize=16)
def _compiled_donated_w_ifft(mesh_xy, kgrid, spec, shape, dtype, sharding):
    """AOT-compiled donated W_q -> W_R transform, cached per abstract geometry."""
    from common.fft_helpers import get_donated_kfft_kminor
    transform = get_donated_kfft_kminor(
        mesh_xy, kgrid, spec, kind="ifftn", norm="ortho")
    abstract = jax.ShapeDtypeStruct(shape, dtype, sharding=sharding)
    return transform.lower(abstract).compile()


def ensure_W_R(data: dict, include_W: bool, mesh_xy: Mesh, *, consume_W_q=False) -> dict:
    """Populate ``data['W_R']`` — the 8th (real-space W) argument the ring/stack
    matvecs and the shifted-matvec chain (``_apply_shifted_matvec``) expect.

    The screened-direct term convolves the ISDF W-tile in real space, so the
    reciprocal-space ``W_q`` (μ, ν, kx, ky, kz) is inverse-FFT'd on the k-axes
    through :func:`bse_io.make_w_densifier` — the ONE sharded densifier
    (degenerate ``fine_grid == coarse`` = plain sharded ifftn), so the (μ,ν)
    sharding survives and no rank gathers an N_μ²-class tile (the eager
    ``local_ifftn3`` form this replaces was audit-P0-4-class debt, gated by
    ``tools/lint/test_fft_shardmap_context.py``).
    For the RPA density-response / kernel (``include_W=False``) the W-term is
    never built, so ``W_R`` is only a shape/sharding-correct placeholder and
    ``W_q`` itself serves.  The restart loader emits ``W_q`` but not ``W_R``, so
    every solve entry point (spectral-bound Lanczos, ``bse_w_exact``)
    must call this before invoking a matvec. Mutates and returns ``data``.

    ``consume_W_q=True`` is for a caller that owns a freshly loaded payload:
    retain only its q=0 preconditioner slice and donate W_q to the shared
    optical-solver transform. W_q is then None and W_R is reusable. The
    default borrows W_q, preserving diagnostic callers and their snapshots.
    """
    if data.get("W_q") is None:
        if data.get("W_R") is None:
            raise ValueError("ensure_W_R needs W_q or an already prepared W_R")
        return data
    if include_W:
        W_q = data["W_q"]
        if consume_W_q:
            from common.gpu_utils import shared_device_room
            from runtime.aot_memory import compiled_new_bytes
            from lxkit import memory
            if data.get("_W_q0_for_precond") is None:
                data["_W_q0_for_precond"] = W_q[:, :, 0, 0, 0]
            jax.block_until_ready((W_q, data["_W_q0_for_precond"]))
            executable = _compiled_donated_w_ifft(
                mesh_xy, tuple(int(s) for s in W_q.shape[-3:]),
                make_bse_shardings(mesh_xy).W.spec,
                tuple(int(s) for s in W_q.shape), W_q.dtype,
                W_q.sharding if getattr(W_q, "committed", False) else None)
            stage = "BSE owned W_q to W_R"
            price = memory.priced(compiled_new_bytes(executable),
                                  "donated W transform: new buffers and provider scratch")
            room = shared_device_room(stage)
            memory.book(price, stage="bse.W_R")
            memory.admit(stage, price, int(room) if isinstance(room, (int, np.integer)) else 0)
            data["W_R"] = executable(W_q)
            data["W_q"] = None
            from .bse_stack_matvec import maybe_real_w_r, _agreed_w_room_limit
            from common.gpu_utils import device_budget_bytes
            w_r = data["W_R"]
            if (isinstance(w_r, jax.Array) and not isinstance(w_r, jax.core.Tracer)
                    and jnp.dtype(w_r.dtype) == jnp.dtype(jnp.complex128)):
                local_bytes = int(w_r.nbytes) // max(int(mesh_xy.size), 1)
                room_lim = _agreed_w_room_limit(device_budget_bytes())
                if (local_bytes // 2) <= max(room_lim, 16 << 20):
                    w_eff = maybe_real_w_r(w_r, mesh_xy)
                    if w_eff is not w_r:
                        data["W_R"] = w_eff
                        try:
                            if not w_r.is_deleted():
                                w_r.delete()
                        except Exception as exc:
                            from common.log import get_logger as _get_logger
                            _get_logger(__name__).debug("ensure_W_R: ignored W_R delete error: %s", exc)
            return data
        densify = make_w_densifier(
            mesh_xy, make_bse_shardings(mesh_xy).W.spec,
            tuple(int(s) for s in W_q.shape[-3:]), output="R")
        data["W_R"] = densify(W_q)
    else:
        data["W_R"] = data["W_q"]
    return data


def matvec_operands(data: dict, *, include_W: bool = True) -> tuple:
    """The 8 operand arrays the ring/full-BSE matvec consumes after ``x``, in the
    matvec's positional order ``(psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v,
    W_R, V_q0)``.

    Pulling these out of ``data`` and threading them as RUNTIME ARGUMENTS through
    the jitted solve (instead of closing over the ``data`` dict) is what lets ONE
    compiled shifted-solve engine serve every q / omega: the operator (``matvec``)
    fixes the compiled STRUCTURE, the operands are just values that change per q, so
    a finite-q loop reuses the same executable instead of recompiling once per q
    (see ``bse_w_exact`` compare-wq)."""
    return (
        data["psi_c_X"], data["psi_c_Y"], data["psi_v_X"], data["psi_v_Y"],
        (head_shifted_eps_c(data["eps_c"], data) if include_W else data["eps_c"]),
        data["eps_v"], data["W_R"],
        data["V_q0"],
    )


def ladder_matvec_operands(data: dict, *, include_W: bool = True) -> tuple:
    """Physical R/A array bundle, or the historical raw operand tuple.

    The physical bundle carries two vertices without expanding the call
    signature. Legacy rung slots are the ordinary 9 operands plus
    the rung's four PHYSICAL (rolled, un-flipped) psi arrays.  Falls back to
    the density arrays when the payload carries no rung slots — that is a raw
    payload, where the density arrays ARE physical (the q=0 identity cells)."""
    if data.get("physical_branches", False):
        keys = ("psi_c_X", "psi_c_Y", "psi_v_X", "psi_v_Y",
                "psi_c_A_X", "psi_c_A_Y", "psi_v_A_X", "psi_v_A_Y",
                "eps_c", "eps_v", "eps_c_A", "eps_v_A", "W_R", "V_q0")
        operands = {key: data[key] for key in keys}
        # The internal transfer Gamma head is the exact optical diagonal:
        # -h in RR and +h in AA, with no c/v-overlap coupling contribution.
        # Keep stored DFT energies unchanged for dipole normalization.
        for key in ("eps_c", "eps_c_A"):
            operands[key] = head_shifted_eps_c(data[key], data) if include_W else data[key]
        return (operands,)
    return matvec_operands(data, include_W=include_W) + (
        data.get("psi_c_W_X", data["psi_c_X"]),
        data.get("psi_c_W_Y", data["psi_c_Y"]),
        data.get("psi_v_W_X", data["psi_v_X"]),
        data.get("psi_v_W_Y", data["psi_v_Y"]),
    )


def _apply_shifted_matvec(
    matvec,
    x: jax.Array,
    z: complex,
    operands: tuple,
) -> jax.Array:
    """``(z I - H) x`` for the shifted linear solve.  ``operands`` is the
    :func:`matvec_operands` tuple (runtime args, NOT a closed-over dict)."""
    return z * x - matvec(x, *operands)


def build_preconditioner_diagonal_sharded(
    data: dict,
    mesh_xy: Mesh,
    include_W: bool = True,
    use_tda: bool = True,
    *, exchange_channel: str | None = None,
) -> jax.Array:
    """``diag(H_BSE)`` for the shifted GMRES preconditioner, from the payload.

    THIS IS AN ADAPTER, NOT A SECOND IMPLEMENTATION.  It used to be one: eight
    un-jitted einsums that assembled the same object as
    :func:`bse_davidson_helpers.build_bse_exact_diagonal`, arrived independently
    at the same ``+1/nk`` exchange / ``−1/nk`` direct normalisation, and paid
    eight separate program constructions to do it (PRECOND_BUILD_FREE.md §7.1).
    Measured against the canonical builder on the Si 4x4x4 record deck at P=4
    BEFORE the two were merged, the real parts agreed to
    ``max|Δ| = 1.11e-16 Ry = 1.5e-15 eV`` on a 0.62 Ry signal — floating-point
    associativity, the same 1.5e-15 eV the canonical builder already scores
    against the dense operator — so neither was wrong and there was nothing to
    choose between them (FIX_construction_defects.md §2).

    What the adapter keeps of the FEAST-era version, deliberately:

    * **the complex diagonal.**  The shifted GMRES solves divide by ``z − diag``
      at a complex shift, so they want the operator's antihermitian residue
      (``max|Im| = 1.13e-14 Ry`` here); Davidson takes ``real()``.  Carried by
      ``complex_out=True``, not decided here;
    * **the non-TDA stack** ``[diag, −diag]``, which is this route's shape and
      has no Davidson counterpart;
    * **``include_W=False``**, the RPA density-response route, which now drops
      the direct contraction at trace time instead of adding a zero tile.

    What it stops doing: rebuilding ``M`` from ``psi`` locally.
    When ``M`` is absent (``W_BSE`` factorized path), computes the exact diagonal
    via :func:`bse_davidson_helpers._exchange_diagonal_face_factorized` directly
    from 2-D slices of ``psi_c_Y`` and ``psi_v_X`` (<= 128 MiB/rank, zero 4-D ``M``).
    """
    if exchange_channel is None:
        exchange_channel = data.get("exchange_channel", "singlet")
    if data.get("physical_branches", False) and not use_tda:
        anti = dict(
            data, psi_c_Y_cX=None, psi_v_X_vY=None,
            eps_c=data["eps_c_A"], eps_v=data["eps_v_A"],
        )
        for band in ("c", "v"):
            for axis in ("X", "Y"):
                anti[f"psi_{band}_{axis}"] = jnp.conj(data[f"psi_{band}_A_{axis}"])
        dr = build_preconditioner_diagonal_sharded(data, mesh_xy, include_W, use_tda=True,
                                                  exchange_channel=exchange_channel)
        da = build_preconditioner_diagonal_sharded(anti, mesh_xy, include_W, use_tda=True,
                                                  exchange_channel=exchange_channel)
        # Swapping the physical m/n legs conjugates their Hermitian-W
        # diagonal; the ring self-contraction and excitation energy are real.
        return jax.lax.with_sharding_constraint(jnp.stack((dr, -jnp.conj(da)))[:, None],
            NamedSharding(mesh_xy, P(None, None, "x", "y", None)))
    nk = int(data["nkx"] * data["nky"] * data["nkz"])

    psi_c_Y_cX = data.get("psi_c_Y_cX")
    psi_v_X_vY = data.get("psi_v_X_vY")
    if psi_c_Y_cX is None:
        psi_c_Y_cX = data.get("psi_c_Y")
        if psi_c_Y_cX is None:
            psi_c_Y_cX = data["psi_c_X"]
    if psi_v_X_vY is None:
        psi_v_X_vY = data.get("psi_v_X")
        if psi_v_X_vY is None:
            psi_v_X_vY = data["psi_v_Y"]

    W_q0 = None
    if include_W:
        # Prefer the slice the driver stashes before its donated ifft consumes
        # W_q; fall back to slicing W_q here for payloads that never went
        # through that path.  Deriving it from W_R instead would make the answer
        # depend on the ifft's norm convention.
        W_q0 = data.get("_W_q0_for_precond")
        if W_q0 is None:
            W_q = data.get("W_q")
            if W_q is None:
                raise ValueError(
                    "build_preconditioner_diagonal_sharded(include_W=True) needs "
                    "the q=0 slice of W_q, but this payload has neither "
                    "'_W_q0_for_precond' nor 'W_q'.  Reload the payload.")
            W_q0 = W_q[:, :, 0, 0, 0]

    tda_sharding = NamedSharding(mesh_xy, P("x", "y", None))
    diag_h = build_bse_exact_diagonal(
        (head_shifted_eps_c(data["eps_c"], data) if include_W else data["eps_c"]), data["eps_v"],
        data["psi_c_X"], data["psi_v_Y"],
        W_q0, psi_c_Y_cX, psi_v_X_vY, data["V_q0"], nk,
        sharding=tda_sharding, complex_out=True, memo=False,
        exchange_channel=exchange_channel,
    )
    if use_tda:
        return diag_h

    # The ladder's antiresonant row carries the conjugate diagonal:
    # H_AA = -conj(H_RR).  This distinction is invisible when ``diag_h`` is
    # real, but finite-q / band-edge truncation can leave a small legitimate
    # anti-Hermitian residue in the exact diagonal.  Keep that residue paired
    # with the operator rather than preconditioning the bottom row with the
    # resonant convention.
    diag_full = jnp.stack([diag_h, -jnp.conj(diag_h)], axis=0)[:, None, ...]
    diag_sharding = NamedSharding(mesh_xy, P(None, None, "x", "y", None))
    return jax.lax.with_sharding_constraint(diag_full, diag_sharding)


_ARNOLDI_CACHE_MAXSIZE = 16
#: Weak-keyed ``matvec -> OrderedDict[(n_arnoldi, shape, dtype) -> (fn, prog_ref, mv_ref)]``.
_ARNOLDI_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_ARNOLDI_FALLBACK_CACHE: OrderedDict = OrderedDict()


class _BoundArnoldi:
    """Keep the exact ``matvec`` captured by ``_fn`` alive for this handle's lifetime."""

    __slots__ = ("_fn", "_matvec", "__weakref__")

    def __init__(self, fn, mv):
        self._fn = fn
        self._matvec = mv

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def lower(self, *args, **kwargs):
        return self._fn.lower(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._fn, name)


def _get_deflation_arnoldi(matvec, seed, *, n_arnoldi: int):
    """The shared cached harvest executable, exposed for compile-only pricing."""
    from collections import OrderedDict as _OrderedDict
    import weakref as _weakref

    m = int(n_arnoldi)
    sub_key = (m, tuple(seed.shape), str(seed.dtype))
    cache = globals().get("_ARNOLDI_CACHE")
    max_entries = max(1, int(globals().get("_ARNOLDI_CACHE_MAXSIZE", 16)))
    bound_cls = globals().get("_BoundArnoldi")
    if bound_cls is None:
        class _LocalBoundArnoldi:
            __slots__ = ("_fn", "_matvec", "__weakref__")

            def __init__(self, fn, mv):
                self._fn = fn
                self._matvec = mv

            def __call__(self, *args, **kwargs):
                return self._fn(*args, **kwargs)

            def lower(self, *args, **kwargs):
                return self._fn.lower(*args, **kwargs)

            def __getattr__(self, name: str):
                return getattr(self._fn, name)

        bound_cls = _LocalBoundArnoldi
    mv_ref = None
    bucket = None
    fb = None
    use_weak = isinstance(cache, _weakref.WeakKeyDictionary)
    if use_weak:
        try:
            mv_ref = _weakref.ref(matvec)
            bucket = cache.get(matvec)
        except TypeError:
            use_weak = False
            mv_ref = None

    if use_weak:
        if bucket is not None and sub_key in bucket:
            entry = bucket[sub_key]
            if isinstance(entry, tuple) and len(entry) == 3:
                fn, prog_ref, orig_mv_ref = entry
                orig_mv = orig_mv_ref() if orig_mv_ref is not None else None
                if orig_mv is not None:
                    bucket.move_to_end(sub_key)
                    prog = prog_ref() if prog_ref is not None else None
                    if prog is None:
                        prog = bound_cls(fn, orig_mv)
                        bucket[sub_key] = (fn, _weakref.ref(prog), orig_mv_ref)
                    return prog
                bucket.pop(sub_key, None)
            elif isinstance(entry, tuple) and len(entry) == 2:
                fn, prog_ref = entry
                bucket.move_to_end(sub_key)
                prog = prog_ref() if prog_ref is not None else None
                if prog is None:
                    prog = bound_cls(fn, matvec)
                    bucket[sub_key] = (fn, _weakref.ref(prog))
                return prog
            else:
                bucket.move_to_end(sub_key)
                return entry
    else:
        fb = (
            cache
            if (cache is not None and not isinstance(cache, _weakref.WeakKeyDictionary))
            else globals().get("_ARNOLDI_FALLBACK_CACHE")
        )
        if fb is not None:
            try:
                bucket = fb.get(matvec)
            except TypeError:
                fb = None
                bucket = None
            if bucket is not None and sub_key in bucket:
                if hasattr(fb, "move_to_end"):
                    fb.move_to_end(matvec)
                if hasattr(bucket, "move_to_end"):
                    bucket.move_to_end(sub_key)
                return bucket[sub_key]

    axes = tuple(range(1, 1 + seed.ndim))
    seed_axes = tuple(range(seed.ndim))
    cap = m + 1
    buckets, bw = [], min(8, cap)
    while bw < cap:
        buckets.append(bw)
        bw *= 2
    buckets.append(cap)
    buckets = tuple(buckets)

    if use_weak and mv_ref is not None:
        def _resolve_mv(_r=mv_ref):
            mv = _r()
            if mv is None:
                raise RuntimeError("matvec was garbage-collected before Arnoldi trace")
            return mv
    else:
        def _resolve_mv(_m=matvec):
            return _m

    @jax.jit
    def _arnoldi(seed_, diag_, z_, ops_):
        m_inv = 1.0 / (z_ - diag_)
        if m_inv.ndim == seed_.ndim - 1:
            m_inv = m_inv[None, ...]
        V = jnp.zeros((cap,) + seed_.shape, seed_.dtype)
        V = V.at[0].set(seed_ / jnp.linalg.norm(seed_))
        H = jnp.zeros((cap, m), seed_.dtype)

        def _cgs2_branch(bsize):
            def _run(args):
                w_in, V_in = args
                Vs = V_in[:bsize]
                h1 = jnp.tensordot(jnp.conj(Vs), w_in, axes=(axes, seed_axes))
                w1 = w_in - jnp.tensordot(h1, Vs, axes=(0, 0))
                h2 = jnp.tensordot(jnp.conj(Vs), w1, axes=(axes, seed_axes))
                w2 = w1 - jnp.tensordot(h2, Vs, axes=(0, 0))
                return w2, jnp.pad(h1 + h2, (0, cap - bsize))
            return _run

        cgs2_branches = tuple(_cgs2_branch(b) for b in buckets)

        def body(k, state):
            V, H = state
            w = _apply_shifted_matvec(_resolve_mv(), m_inv * V[k], z_, ops_)
            w = w.astype(seed_.dtype)
            if len(cgs2_branches) == 1:
                w, h = cgs2_branches[0]((w, V))
            else:
                active = k + 1
                bidx = sum((active > b).astype(jnp.int32) for b in buckets[:-1])
                w, h = jax.lax.switch(bidx, cgs2_branches, (w, V))
            hn = jnp.linalg.norm(w)
            H = H.at[:, k].set(h.at[k + 1].set(hn))
            V = V.at[k + 1].set(jnp.where(hn == 0, w, w / hn))
            return V, H

        return jax.lax.fori_loop(0, m, body, (V, H))

    if use_weak:
        prog = bound_cls(_arnoldi, matvec)
        if bucket is None:
            bucket = _OrderedDict()
            cache[matvec] = bucket
        bucket[sub_key] = (_arnoldi, _weakref.ref(prog), mv_ref)
        bucket.move_to_end(sub_key)
        while len(bucket) > max_entries:
            bucket.popitem(last=False)
        return prog
    elif fb is not None:
        try:
            if bucket is None:
                bucket = _OrderedDict()
                fb[matvec] = bucket
            elif hasattr(fb, "move_to_end"):
                fb.move_to_end(matvec)
            while len(fb) > max_entries:
                if isinstance(fb, _OrderedDict):
                    fb.popitem(last=False)
                else:
                    fb.pop(next(iter(fb)), None)
            bucket[sub_key] = _arnoldi
            if hasattr(bucket, "move_to_end"):
                bucket.move_to_end(sub_key)
            while len(bucket) > max_entries:
                bucket.popitem(last=False)
        except TypeError:
            pass
    return _arnoldi


@jax.jit
def _contract_arnoldi_basis(q_t, V):
    return jnp.tensordot(q_t, V[:q_t.shape[1]], axes=(1, 0))


def harvest_spectral_deflation(matvec, diag_h, z, operands, seed, *,
                               n_arnoldi: int, rank: int):
    """Recycled eigenvectors of the preconditioned resolvent, for every column.

    Every probe column of one ``(q, z)`` solves against the SAME operator
    ``A = (z - H) diag(z - D)^{-1}``, and on the ladder the columns all pay
    for the same few eigenvalues far from 1 (bound excitons below the
    free-pair continuum).  One ``n_arnoldi``-step Arnoldi from ``seed`` (a
    ``(2, 1, c, v, k)`` pair-basis vector) finds them once; the ``rank``
    Ritz vectors farthest from 1 become ``U`` of
    :func:`apply_spectral_deflation`, and ``T = Q^H H_m Q`` comes from the
    Arnoldi relation ``A V_m = V_{m+1} H`` with no further matvec.

    Returns ``((U, C), ritz)``: ``ritz`` are the Ritz values of ``H_m`` on the
    host (for the log).  Cost: ``n_arnoldi`` matvecs once per ``(q, z)``.
    """
    n_dim = int(seed.size)
    m = min(int(n_arnoldi), max(1, n_dim))
    program = _get_deflation_arnoldi(matvec, seed, n_arnoldi=m)
    V, H = program(seed, diag_h, jnp.asarray(z, dtype=jnp.complex128), operands)
    from common.collectives import gather_to_host
    H_full = np.asarray(gather_to_host(H))
    # Truncate at happy Arnoldi breakdown so zero tail columns never pollute Ritz vectors.
    sub = np.abs(np.diag(H_full[1:m + 1, :m]))
    scale_h = max(float(np.max(np.abs(H_full[:m, :m]))), 1e-30)
    bd = np.flatnonzero(sub <= 1e-13 * scale_h)
    m_eff = int(bd[0]) + 1 if bd.size else m
    Hm = H_full[:m_eff, :m_eff]
    r_eff = min(int(rank), max(1, m_eff))
    ritz, S = np.linalg.eig(Hm)
    order = np.argsort(np.abs(ritz - 1.0))[::-1][:r_eff]
    Qk, _ = np.linalg.qr(S[:, order])
    T = Qk.conj().T @ Hm @ Qk
    svals = np.linalg.svd(T, compute_uv=False)
    if svals.size == 0 or svals[-1] <= 1e-12 * max(float(svals[0]), 1e-30):
        return None, ritz
    C = np.linalg.inv(T) - np.eye(Qk.shape[1])
    # Host factors enter as numpy (replicated constants on every process),
    # never as a process-local jax.Array mixed into a global computation.
    qt = np.ascontiguousarray(Qk.T, dtype=np.complex128)
    if "_contract_arnoldi_basis" in globals():
        U = _contract_arnoldi_basis(qt, V)
    else:
        U = jnp.tensordot(qt, V[:qt.shape[1]], axes=(1, 0))
    return (U, np.ascontiguousarray(C, dtype=np.complex128)), ritz


def _broadcast_rank0_host(arr):
    """Return rank-0's exact host numpy array across all JAX processes (no-op at P=1)."""
    a = np.asarray(arr)
    if jax.process_count() <= 1:
        return a
    from common.collectives import all_gather_processes
    return np.asarray(all_gather_processes(a)[0])


def _put_replicated(arr, ref_array):
    """Place a replicated host array on ``ref_array``'s mesh (safe at P > 1)."""
    sh = getattr(ref_array, "sharding", None)
    mesh = getattr(sh, "mesh", None)
    if mesh is not None:
        from common.collectives import device_put_process_local
        return device_put_process_local(
            np.ascontiguousarray(arr), NamedSharding(mesh, P()))
    return jnp.asarray(arr)


#: Weak-keyed ``matvec -> OrderedDict[(m_steps, b_seed, shape, dtype) -> (fn, prog_ref, mv_ref)]``.
_BLOCK_ARNOLDI_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_BLOCK_ARNOLDI_FALLBACK_CACHE: OrderedDict = OrderedDict()


class _BoundBlockArnoldi:
    """Keep the exact ``matvec`` captured by ``_fn`` alive for this handle's lifetime."""

    __slots__ = ("_fn", "_matvec", "__weakref__")

    def __init__(self, fn, mv):
        self._fn = fn
        self._matvec = mv

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def lower(self, *args, **kwargs):
        return self._fn.lower(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._fn, name)


def _get_block_deflation_arnoldi(matvec, seeds, *, n_steps: int):
    """Cached ``z = 0`` preconditioned Block-Arnoldi ``H (D^{-1} V_M) = V_{M+b} H_arn``.

    ``seeds`` has shape ``(2, b_seed, c, v, k)``; runs ``n_steps`` batched
    matvecs of width ``b_seed`` (e.g. 16 steps x 8 seeds = 128 Arnoldi vectors
    in 8x fewer sequential GPU matvecs than single-vector Arnoldi).
    """
    from collections import OrderedDict as _OrderedDict
    import weakref as _weakref

    m_steps = max(1, int(n_steps))
    b_seed = int(seeds.shape[1])
    sub_key = (m_steps, b_seed, tuple(seeds.shape), str(seeds.dtype))
    cache = globals().get("_BLOCK_ARNOLDI_CACHE")
    max_entries = max(1, int(globals().get("_ARNOLDI_CACHE_MAXSIZE", 16)))
    bound_cls = globals().get("_BoundBlockArnoldi")
    if bound_cls is None:
        class _LocalBoundBlockArnoldi:
            __slots__ = ("_fn", "_matvec", "__weakref__")

            def __init__(self, fn, mv):
                self._fn = fn
                self._matvec = mv

            def __call__(self, *args, **kwargs):
                return self._fn(*args, **kwargs)

            def lower(self, *args, **kwargs):
                return self._fn.lower(*args, **kwargs)

            def __getattr__(self, name: str):
                return getattr(self._fn, name)

        bound_cls = _LocalBoundBlockArnoldi
    mv_ref = None
    bucket = None
    fb = None
    use_weak = isinstance(cache, _weakref.WeakKeyDictionary)
    if use_weak:
        try:
            mv_ref = _weakref.ref(matvec)
            bucket = cache.get(matvec)
        except TypeError:
            use_weak = False
            mv_ref = None

    if use_weak:
        if bucket is not None and sub_key in bucket:
            entry = bucket[sub_key]
            if isinstance(entry, tuple) and len(entry) == 3:
                fn, prog_ref, orig_mv_ref = entry
                orig_mv = orig_mv_ref() if orig_mv_ref is not None else None
                if orig_mv is not None:
                    bucket.move_to_end(sub_key)
                    prog = prog_ref() if prog_ref is not None else None
                    if prog is None:
                        prog = bound_cls(fn, orig_mv)
                        bucket[sub_key] = (fn, _weakref.ref(prog), orig_mv_ref)
                    return prog
                bucket.pop(sub_key, None)
            elif isinstance(entry, tuple) and len(entry) == 2:
                fn, prog_ref = entry
                bucket.move_to_end(sub_key)
                prog = prog_ref() if prog_ref is not None else None
                if prog is None:
                    prog = bound_cls(fn, matvec)
                    bucket[sub_key] = (fn, _weakref.ref(prog))
                return prog
            else:
                bucket.move_to_end(sub_key)
                return entry
    else:
        fb = (
            cache
            if (cache is not None and not isinstance(cache, _weakref.WeakKeyDictionary))
            else globals().get("_BLOCK_ARNOLDI_FALLBACK_CACHE")
        )
        if fb is not None:
            try:
                bucket = fb.get(matvec)
            except TypeError:
                fb = None
                bucket = None
            if bucket is not None and sub_key in bucket:
                if hasattr(fb, "move_to_end"):
                    fb.move_to_end(matvec)
                if hasattr(bucket, "move_to_end"):
                    bucket.move_to_end(sub_key)
                return bucket[sub_key]

    M = m_steps * b_seed
    cap = M + b_seed
    vec_shape = (int(seeds.shape[0]),) + tuple(int(s) for s in seeds.shape[2:])
    dims = "cdefghij"[:len(vec_shape)]
    es_dot = f"k{dims},b{dims}->kb"
    es_comb = f"kb,k{dims}->b{dims}"
    v_axes = tuple(range(len(vec_shape)))
    buckets, bw = [], min(max(8, b_seed), cap)
    while bw < cap:
        buckets.append(bw)
        bw *= 2
    buckets.append(cap)
    buckets = tuple(buckets)

    if use_weak and mv_ref is not None:
        def _resolve_mv(_r=mv_ref):
            mv = _r()
            if mv is None:
                raise RuntimeError("matvec was garbage-collected before Block-Arnoldi trace")
            return mv
    else:
        def _resolve_mv(_m=matvec):
            return _m

    @jax.jit
    def _block_arnoldi(seeds_, diag_, ops_):
        real_dtype = jnp.finfo(seeds_.dtype).dtype
        zero_r = jnp.asarray(0.0, dtype=real_dtype)
        one_r = jnp.asarray(1.0, dtype=real_dtype)
        d_safe = jnp.where(diag_ == 0.0, jnp.asarray(1.0, dtype=diag_.dtype), diag_)
        # m_inv at z=0: 1 / (0 - diag) = -1 / diag; so -H (m_inv v) = +H D^{-1} v.
        m_inv0 = jnp.where(diag_ == 0.0, jnp.asarray(0.0, dtype=diag_.dtype), -1.0 / d_safe)
        if m_inv0.ndim == seeds_.ndim - 1:
            m_inv0 = m_inv0[:, None, ...]
        m_inv0 = jnp.broadcast_to(m_inv0, seeds_.shape)

        def _vnorm(v):
            return jnp.sqrt(jnp.maximum(jnp.real(jnp.sum(jnp.conj(v) * v, axis=v_axes)), zero_r))

        def _intra_mgs2(W_blk):
            # Orthonormalize b_seed columns (b_seed, *vec_shape) via MGS2 -> (Q_blk, R_blk).
            Q_list = []
            R_rows = []
            for j in range(b_seed):
                wj = W_blk[j]
                r_col = [jnp.asarray(0.0, dtype=seeds_.dtype)] * b_seed
                for i in range(j):
                    qi = Q_list[i]
                    h1 = jnp.sum(jnp.conj(qi) * wj)
                    wj = wj - h1 * qi
                    h2 = jnp.sum(jnp.conj(qi) * wj)
                    wj = wj - h2 * qi
                    r_col[i] = h1 + h2
                hn = _vnorm(wj)
                live = hn > jnp.asarray(1e-13, dtype=real_dtype)
                qj = jnp.where(live, wj / jnp.where(live, hn, one_r), jnp.zeros_like(wj))
                r_col[j] = jnp.where(live, hn.astype(seeds_.dtype), jnp.asarray(0.0, dtype=seeds_.dtype))
                Q_list.append(qj)
                R_rows.append(jnp.stack(r_col, axis=0))
            Q_blk = jnp.stack(Q_list, axis=0)          # (b_seed, *vec_shape)
            R_blk = jnp.stack(R_rows, axis=1)          # (b_seed, b_seed) upper-tri
            return Q_blk, R_blk

        def _cgs2_branch(bsize):
            def _run(args):
                W_in, V_in = args
                Vs = V_in[:bsize]
                h1 = jnp.einsum(es_dot, jnp.conj(Vs), W_in)
                W1 = W_in - jnp.einsum(es_comb, h1, Vs)
                h2 = jnp.einsum(es_dot, jnp.conj(Vs), W1)
                W2 = W1 - jnp.einsum(es_comb, h2, Vs)
                return W2, jnp.pad(h1 + h2, ((0, cap - bsize), (0, 0)))
            return _run

        cgs2_branches = tuple(_cgs2_branch(b) for b in buckets)

        Q0, _ = _intra_mgs2(jnp.moveaxis(seeds_, 1, 0))
        V = jnp.zeros((cap,) + vec_shape, dtype=seeds_.dtype)
        V = jax.lax.dynamic_update_slice_in_dim(V, Q0, 0, axis=0)
        H = jnp.zeros((cap, M), dtype=seeds_.dtype)

        def body(step, state):
            V_, H_ = state
            col0 = step * b_seed
            V_cur = jax.lax.dynamic_slice_in_dim(V_, col0, b_seed, axis=0)
            V_orig = jnp.moveaxis(V_cur, 0, 1)  # (2, b_seed, c, v, k)
            W_orig = _apply_shifted_matvec(
                _resolve_mv(), m_inv0 * V_orig, jnp.asarray(0.0j, dtype=seeds_.dtype), ops_)
            W_blk = jnp.moveaxis(W_orig.astype(seeds_.dtype), 1, 0)
            active = (step + 1) * b_seed
            if len(cgs2_branches) == 1:
                W_blk, h_top = cgs2_branches[0]((W_blk, V_))
            else:
                bidx = sum((active > b).astype(jnp.int32) for b in buckets[:-1])
                W_blk, h_top = jax.lax.switch(bidx, cgs2_branches, (W_blk, V_))
            Q_next, R_blk = _intra_mgs2(W_blk)
            h_col = jax.lax.dynamic_update_slice_in_dim(h_top, R_blk, active, axis=0)
            H_ = jax.lax.dynamic_update_slice(H_, h_col, (0, col0))
            V_ = jax.lax.dynamic_update_slice_in_dim(V_, Q_next, active, axis=0)
            return V_, H_

        return jax.lax.fori_loop(0, m_steps, body, (V, H))

    if use_weak:
        prog = bound_cls(_block_arnoldi, matvec)
        if bucket is None:
            bucket = _OrderedDict()
            cache[matvec] = bucket
        bucket[sub_key] = (_block_arnoldi, _weakref.ref(prog), mv_ref)
        bucket.move_to_end(sub_key)
        while len(bucket) > max_entries:
            bucket.popitem(last=False)
        return prog
    elif fb is not None:
        try:
            if bucket is None:
                bucket = _OrderedDict()
                fb[matvec] = bucket
            elif hasattr(fb, "move_to_end"):
                fb.move_to_end(matvec)
            while len(fb) > max_entries:
                if isinstance(fb, _OrderedDict):
                    fb.popitem(last=False)
                else:
                    fb.pop(next(iter(fb)), None)
            bucket[sub_key] = _block_arnoldi
            if hasattr(bucket, "move_to_end"):
                bucket.move_to_end(sub_key)
            while len(bucket) > max_entries:
                bucket.popitem(last=False)
        except TypeError:
            pass
    return _block_arnoldi


@jax.jit
def _scaled_block_basis(q_t, V, d_inv):
    return d_inv[None, ...] * jnp.tensordot(q_t, V[:q_t.shape[1]], axes=(1, 0))


@jax.jit
def _compute_kq_and_grams(U, W, diag_vec):
    K = W - diag_vec[None, ...] * U
    axes = tuple(range(1, U.ndim))
    T = jnp.tensordot(jnp.conj(U), W, axes=(axes, axes))
    S = jnp.tensordot(jnp.conj(W), W, axes=(axes, axes))
    return K, T, S


@jax.jit
def _basis_gram_self(U):
    axes = tuple(range(1, U.ndim))
    return jnp.tensordot(jnp.conj(U), U, axes=(axes, axes))


@jax.jit
def _mix_ra_split_seeds_jit(r_in, w_in):
    dims = "cdefghij"[:r_in.ndim - 2]
    comb = jnp.einsum(f"pb,ab{dims}->ap{dims}", w_in.astype(r_in.dtype), r_in)
    z_half = jnp.zeros_like(comb[0])
    r_only = jnp.stack([comb[0], z_half], axis=0)
    a_only = jnp.stack([z_half, comb[1]], axis=0)
    return jnp.concatenate([r_only, a_only], axis=1)


def build_ra_split_block_seeds(rhs: jax.Array, *, n_pairs: int = 4,
                               n_live: int | None = None) -> jax.Array:
    """Build ``2 * n_pairs`` R/A-split deterministic block-Arnoldi seeds from ``rhs``.

    Splits resonant ``[f, 0]`` and antiresonant ``[0, f_A]`` into separate seeds
    so Block-Arnoldi breaks C-parity lock-in at Gamma/TRIM AND spans multiple
    point-group irreps (e.g. A1g, Eg, T2g, T1u) inside the exact live band window.
    """
    nu = int(rhs.shape[1])
    live = nu if n_live is None else max(1, min(nu, int(n_live)))
    n_p = max(1, int(n_pairs))
    weights = np.zeros((n_p, nu), dtype=np.float64)
    weights[0, :live] = 1.0
    if n_p > 1:
        rng = np.random.default_rng(20261214)
        weights[1:, :live] = rng.choice(
            np.array([-1.0, 1.0], dtype=np.float64), size=(n_p - 1, live))
    w_dev = _put_replicated(weights, rhs)
    out = _mix_ra_split_seeds_jit(rhs, w_dev)
    sh = getattr(rhs, "sharding", None)
    if isinstance(sh, NamedSharding):
        out = jax.lax.with_sharding_constraint(out, sh)
    return out


def harvest_z_independent_deflation(matvec, diag_h, operands, seed, *,
                                    n_arnoldi: int, rank: int,
                                    return_info: bool = False):
    """Harvest static-shape ``(U_q, K_q, T_q, S_q)`` ONCE per ``q`` for ALL shifts ``z``.

    Runs ONE ``z = 0`` preconditioned Block-Arnoldi sweep (``H D^{-1} V_M = V_{M+b} H_arn``)
    from ``seed`` (``(2, b_seed, c, v, k)``, e.g. 6 exact R/A dipoles for Gamma head
    or 8 R/A-split probe combinations for body), extracts converged outlier Ritz modes
    using the reciprocal-symmetric score ``max(|r - 1|, |1/r - 1|) >= 0.20`` and exact
    Arnoldi residual ``<= 0.20``, performs 2-pass orthonormalization of
    ``tilde_U = D^{-1} V Q_k`` (guaranteeing ``||U^H U - I|| < 1e-15``), forms
    ``K_q = W_q - D U_q`` (eliminating large-``|z|`` cancellation and halving in-loop
    reconstruction einsums), and zero-pads to static ``rank`` (zero per-``q`` recompiles).

    Returns ``((U_q, K_q, T_q, S_q), ritz)`` where ``U_q, K_q`` have shape
    ``(rank, 2, c, v, k)`` and ``T_q, S_q`` have shape ``(rank, rank)`` replicated
    on the operand mesh.
    """
    rank = max(1, int(rank))
    b_seed = int(seed.shape[1])
    n_pair = int(seed.size) // max(1, b_seed)
    m_target = min(max(int(n_arnoldi), b_seed), max(b_seed, n_pair))
    n_steps = max(1, (m_target + b_seed - 1) // b_seed)
    M = n_steps * b_seed
    program = _get_block_deflation_arnoldi(matvec, seed, n_steps=n_steps)
    V, H = program(seed, diag_h, operands)
    from common.collectives import gather_to_host
    H_full = _broadcast_rank0_host(np.asarray(gather_to_host(H), dtype=np.complex128))
    scale_h = max(float(np.max(np.abs(H_full))), 1e-30)
    col_norms = np.linalg.norm(H_full, axis=0)
    live_cols = np.flatnonzero(col_norms > 1e-13 * scale_h)

    vec_shape = (int(seed.shape[0]),) + tuple(int(s) for s in seed.shape[2:])
    sh_in = getattr(seed, "sharding", None)
    if isinstance(sh_in, NamedSharding):
        spec = tuple(sh_in.spec)
        sh_basis = NamedSharding(
            sh_in.mesh,
            P(None, spec[0], *spec[2:]) if len(spec) >= 2 else P(),
        )
    else:
        sh_basis = None

    def _zero_defl(ritz_arr, m_eff_val: int = 0):
        z_u = jnp.zeros((rank,) + vec_shape, dtype=seed.dtype)
        if sh_basis is not None:
            z_u = jax.lax.with_sharding_constraint(z_u, sh_basis)
        t_z = _put_replicated(np.zeros((rank, rank), dtype=np.complex128), seed)
        s_z = _put_replicated(np.eye(rank, dtype=np.complex128), seed)
        if return_info:
            return (z_u, z_u, t_z, s_z), ritz_arr, dict(
                r_keep=0, rank=rank, n_steps=n_steps, m_eff=m_eff_val)
        return (z_u, z_u, t_z, s_z), ritz_arr

    if live_cols.size == 0:
        return _zero_defl(np.zeros((0,), dtype=np.complex128), 0)

    Hm = H_full[np.ix_(live_cols, live_cols)]
    H_rect = H_full[:, live_cols]
    m_eff = int(live_cols.size)
    ritz, S_eig = np.linalg.eig(Hm)
    # Reciprocal-symmetric outlier score + exact Arnoldi Ritz residual filter.
    mag = np.maximum(np.abs(ritz), 1e-12)
    scores = np.maximum(np.abs(ritz - 1.0), np.abs((1.0 / mag) - 1.0))
    # Exact Arnoldi residual ||(H_rect - lambda_i * E_live) y_i|| / ||y_i||
    E_live = np.zeros((H_full.shape[0], m_eff), dtype=np.complex128)
    E_live[live_cols, np.arange(m_eff)] = 1.0
    resid_mat = H_rect @ S_eig - E_live @ (S_eig * ritz[None, :])
    y_norms = np.maximum(np.linalg.norm(S_eig, axis=0), 1e-30)
    rres = np.linalg.norm(resid_mat, axis=0) / y_norms

    sel = np.flatnonzero((scores >= 0.20) & (rres <= 0.20))
    if sel.size < min(4, m_eff):
        sel = np.flatnonzero((scores >= 0.15) & (rres <= 0.50))
    if sel.size == 0:
        return _zero_defl(ritz)
    sel = sel[np.argsort(scores[sel])[::-1][:min(rank, sel.size)]]
    Qk, _ = np.linalg.qr(S_eig[:, sel])

    # Squeeze diag_h to vec_shape = (2, c, v, k)
    diag_v = jnp.squeeze(diag_h, axis=1) if diag_h.ndim == seed.ndim else diag_h
    d_safe = jnp.where(diag_v == 0.0, jnp.asarray(1.0, dtype=diag_v.dtype), diag_v)
    d_inv = jnp.where(diag_v == 0.0, jnp.asarray(0.0, dtype=diag_v.dtype), 1.0 / d_safe)

    # Map Qk from live_cols back into V[:M] (padded with zeros on dead cols).
    Q_full = np.zeros((M, Qk.shape[1]), dtype=np.complex128)
    Q_full[live_cols, :] = Qk
    # Broadcast Q_full from rank 0 for strict multi-process determinism.
    Q_full = _broadcast_rank0_host(Q_full)
    qt_dev = _put_replicated(Q_full.T, seed)
    tilde_U = _scaled_block_basis(qt_dev, V, d_inv)

    # 2-pass orthonormalization guarantees ||U^H U - I|| < 1e-15 even at kappa(D) ~ 1e3.
    M1 = _broadcast_rank0_host(np.asarray(gather_to_host(_basis_gram_self(tilde_U)), dtype=np.complex128))
    M1 = 0.5 * (M1 + M1.conj().T)
    ev1, evec1 = np.linalg.eigh(M1)
    keep1 = ev1 > 1e-10 * max(float(ev1[-1]) if ev1.size else 0.0, 1e-30)
    if not np.any(keep1):
        return _zero_defl(ritz)
    R1 = evec1[:, keep1] / np.sqrt(ev1[keep1])[None, :]
    U1 = _contract_arnoldi_basis(_put_replicated(R1.T, seed), tilde_U)
    del tilde_U

    M2 = _broadcast_rank0_host(np.asarray(gather_to_host(_basis_gram_self(U1)), dtype=np.complex128))
    M2 = 0.5 * (M2 + M2.conj().T)
    ev2, evec2 = np.linalg.eigh(M2)
    keep2 = ev2 > 1e-10 * max(float(ev2[-1]) if ev2.size else 0.0, 1e-30)
    if not np.any(keep2):
        return _zero_defl(ritz)
    R2 = evec2[:, keep2] / np.sqrt(ev2[keep2])[None, :]
    R_tot = R1 @ R2  # (r_sel, r_keep)
    r_keep = int(R_tot.shape[1])

    U_live = _contract_arnoldi_basis(_put_replicated(R2.T, seed), U1)
    del U1
    B_k = H_rect @ Qk @ R_tot  # (M + b_seed, r_keep)
    W_live = _contract_arnoldi_basis(_put_replicated(B_k.T, seed), V)
    del V

    K_live, T_dev, S_dev = _compute_kq_and_grams(U_live, W_live, diag_v)
    del W_live
    T_live = _broadcast_rank0_host(np.asarray(gather_to_host(T_dev), dtype=np.complex128))
    S_live = _broadcast_rank0_host(np.asarray(gather_to_host(S_dev), dtype=np.complex128))
    S_live = 0.5 * (S_live + S_live.conj().T)

    # Zero-pad basis to static `rank` with decoupled identity block on S_q[r_keep:, r_keep:]
    # so alpha[r_keep:] == 0 identically and XLA NEVER recompiles across q!
    if r_keep < rank:
        pad_r = rank - r_keep
        pad_spec = ((0, pad_r),) + ((0, 0),) * len(vec_shape)
        U_q = jnp.pad(U_live, pad_spec)
        K_q = jnp.pad(K_live, pad_spec)
        T_pad = np.zeros((rank, rank), dtype=np.complex128)
        S_pad = np.eye(rank, dtype=np.complex128)
        T_pad[:r_keep, :r_keep] = T_live
        S_pad[:r_keep, :r_keep] = S_live
    else:
        U_q, K_q = U_live, K_live
        T_pad, S_pad = T_live, S_live
    if sh_basis is not None:
        U_q = jax.lax.with_sharding_constraint(U_q, sh_basis)
        K_q = jax.lax.with_sharding_constraint(K_q, sh_basis)
    T_q = _put_replicated(T_pad, seed)
    S_q = _put_replicated(S_pad, seed)
    if return_info:
        return (U_q, K_q, T_q, S_q), ritz, dict(
            r_keep=r_keep, rank=rank, n_steps=n_steps, m_eff=m_eff)
    return (U_q, K_q, T_q, S_q), ritz


_PRECOND_2LEVEL_CACHE: dict = {}


def apply_2level_deflated_precond(
    rhs: jax.Array,
    diag_h: jax.Array,
    z: complex,
    deflation,
) -> jax.Array:
    """Apply the zero-GMRES two-level deflated preconditioner ``P_z(rhs)``.

    Uses the exact identity from :func:`_gmres_solve_core`::

        C_z = (z - diag_h) U_q - K_q = (z - H) U_q
        G_z = |z|^2 I - conj(z) T_q - z T_q^H + S_q
        P_z v = (z - diag_h)^{-1} (v + K_q G_z^{-1} C_z^H v)

    Exact on ``span(U_q)`` (captured low-energy bound excitons) and exact
    diagonal resolvent on the orthogonal interband continuum, at zero
    BSE matvec cost.  ``rhs`` has shape ``(2, B, *rest)`` on ``sh.X_full``.
    """
    has_defl4 = deflation is not None and len(deflation) == 4
    key = (rhs.ndim, diag_h.ndim, str(rhs.dtype), has_defl4)
    fn = _PRECOND_2LEVEL_CACHE.get(key)
    if fn is None:
        dims = "cdefghij"[:rhs.ndim - 1]

        if has_defl4:
            @jax.jit
            def _apply_defl4(b, diag_, z_s, U_q, K_q, T_q, S_q):
                real_dtype = jnp.finfo(b.dtype).dtype
                one_r = jnp.asarray(1.0, dtype=real_dtype)
                diag0 = jnp.squeeze(diag_, axis=1) if diag_.ndim == b.ndim else diag_
                dz0 = z_s - diag0
                dz0_safe = jnp.where(jnp.abs(dz0) < 1e-14,
                                     jnp.asarray(1e-14, dtype=dz0.dtype), dz0)
                m_inv0 = (1.0 / dz0_safe).astype(b.dtype)
                r = int(T_q.shape[0])
                eye_r = jnp.eye(r, dtype=b.dtype)
                Gz = (jnp.abs(z_s) ** 2 * eye_r
                      - jnp.conj(z_s) * T_q - z_s * jnp.conj(T_q.T) + S_q)
                Gz = 0.5 * (Gz + jnp.conj(Gz.T))
                scale = jnp.maximum(jnp.max(jnp.abs(jnp.diag(Gz))), one_r)
                Gz = Gz + (jnp.asarray(1e-14, dtype=real_dtype) * scale) * eye_r
                G_inv = jnp.linalg.solve(Gz, eye_r)
                C_z_conj = jnp.conj(dz0[None, ...] * U_q - K_q)
                b_b0 = jnp.moveaxis(b, 1, 0)
                rhs_proj = jnp.einsum(f"r{dims},b{dims}->rb", C_z_conj, b_b0)
                alpha = G_inv @ rhs_proj
                k_alpha = jnp.einsum(f"rb,r{dims}->b{dims}", alpha, K_q).astype(b.dtype)
                out_b0 = m_inv0[None, ...] * (b_b0 + k_alpha)
                return jnp.moveaxis(out_b0, 0, 1)

            fn = _apply_defl4
        else:
            @jax.jit
            def _apply_diag(b, diag_, z_s):
                diag_b = jnp.expand_dims(diag_, axis=1) if diag_.ndim == b.ndim - 1 else diag_
                dz = z_s - diag_b
                dz_safe = jnp.where(jnp.abs(dz) < 1e-14,
                                    jnp.asarray(1e-14, dtype=dz.dtype), dz)
                return (1.0 / dz_safe).astype(b.dtype) * b

            fn = _apply_diag
        _PRECOND_2LEVEL_CACHE[key] = fn
    z_dev = _put_replicated(np.asarray(complex(z), dtype=np.complex128), rhs)
    if has_defl4:
        U_q, K_q, T_q, S_q = deflation
        return fn(rhs, diag_h, z_dev, U_q, K_q, T_q, S_q)
    return fn(rhs, diag_h, z_dev)


@jax.jit
def _col_inner_axis1(a, b):
    axes = (0,) + tuple(range(2, a.ndim))
    return jnp.sum(jnp.conj(a) * b, axis=axes)


@jax.jit
def _col_norm2_axis1(a):
    axes = (0,) + tuple(range(2, a.ndim))
    return jnp.real(jnp.sum(jnp.conj(a) * a, axis=axes))


@jax.jit(static_argnums=(1,))
def _rk_alloc_buf_jit(rhs, max_anchors: int):
    sh = getattr(rhs, "sharding", None)
    out = jnp.zeros((int(max_anchors),) + rhs.shape, dtype=rhs.dtype)
    if isinstance(sh, NamedSharding):
        out = jax.lax.with_sharding_constraint(
            out, NamedSharding(sh.mesh, P(None, *sh.spec)))
    return out


@jax.jit(donate_argnums=(0,))
def _rk_set_slot_jit(xs_buf, idx, x):
    return xs_buf.at[idx].set(x)


@jax.jit
def _rk_anchor_dots_buf_jit(x, rhs, xs_buf, L):
    axes = (0,) + tuple(range(2, x.ndim))
    p_new = jnp.sum(jnp.conj(rhs) * x, axis=axes)
    g_self = jnp.real(jnp.sum(jnp.conj(x) * x, axis=axes))
    cap = int(xs_buf.shape[0])
    cross0 = jnp.zeros((int(x.shape[1]), cap), dtype=x.dtype)

    def _body(i, acc):
        xo = jax.lax.dynamic_index_in_dim(xs_buf, i, axis=0, keepdims=False)
        dot_i = jnp.sum(jnp.conj(xo) * x, axis=axes)
        return acc.at[:, i].set(dot_i)

    cross = jax.lax.fori_loop(jnp.int32(0), jnp.int32(L), _body, cross0)
    return p_new, g_self, cross


@jax.jit
def _combine_anchors_buf_jit(c_pad, xs_buf, L):
    bc_shape = (1, int(c_pad.shape[0])) + (1,) * (xs_buf.ndim - 3)
    out0 = jnp.zeros(xs_buf.shape[1:], dtype=xs_buf.dtype)

    def _body(i, acc):
        xi = jax.lax.dynamic_index_in_dim(xs_buf, i, axis=0, keepdims=False)
        return acc + c_pad[:, i].reshape(bc_shape) * xi

    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(L), _body, out0)


@jax.jit
def _combine_x0_and_r0_buf_jit(c_x_pad, c_r_xs_pad, c_r_b, rhs, target_rhs, xs_buf, cur_sol, c_cur, L):
    bc_shape = (1, int(c_x_pad.shape[0])) + (1,) * (rhs.ndim - 2)
    z0 = jnp.zeros_like(rhs)

    def _body(i, carry):
        x0_acc, r_acc = carry
        xi = jax.lax.dynamic_index_in_dim(xs_buf, i, axis=0, keepdims=False)
        return (x0_acc + c_x_pad[:, i].reshape(bc_shape) * xi,
                r_acc + c_r_xs_pad[:, i].reshape(bc_shape) * xi)

    x0, r_xs = jax.lax.fori_loop(jnp.int32(0), jnp.int32(L), _body, (z0, z0))
    if cur_sol is not None:
        x0 = x0 + c_cur.reshape(bc_shape) * cur_sol
    base = rhs if target_rhs is None else target_rhs
    r0 = base + c_r_b.reshape(bc_shape) * rhs - r_xs
    return x0, r0


@jax.jit
def _combine_batch_x0_r0_buf_jit(c_x_pad, c_r_xs_pad, c_r_b, c_sq_pad, rhs, xs_buf, L):
    # c_x_pad, c_r_xs_pad, c_sq_pad: (nb, nu, cap); c_r_b: (nb, nu)
    nb, nu = int(c_x_pad.shape[0]), int(c_x_pad.shape[1])
    rest = rhs.shape[2:]
    bc = (1, nb, nu) + (1,) * len(rest)
    z0 = jnp.zeros((2, nb, nu) + rest, dtype=rhs.dtype)
    sh = getattr(rhs, "sharding", None)
    if isinstance(sh, NamedSharding):
        z0 = jax.lax.with_sharding_constraint(
            z0, NamedSharding(sh.mesh, P(sh.spec[0], None, *sh.spec[1:])))

    def _body(i, carry):
        x0_acc, r_acc, sq_acc = carry
        xi = jax.lax.dynamic_index_in_dim(xs_buf, i, axis=0, keepdims=False)[:, None, ...]
        return (x0_acc + c_x_pad[:, :, i].reshape(bc) * xi,
                r_acc + c_r_xs_pad[:, :, i].reshape(bc) * xi,
                sq_acc + c_sq_pad[:, :, i].reshape(bc) * xi)

    x0, r_xs, x0_sq = jax.lax.fori_loop(jnp.int32(0), jnp.int32(L), _body, (z0, z0, z0))
    r0 = rhs[:, None, ...] * (jnp.asarray(1.0, dtype=rhs.dtype) + c_r_b.reshape(bc)) - r_xs
    out_shape = (2, nb * nu) + rest
    x0_f = x0.reshape(out_shape)
    r0_f = r0.reshape(out_shape)
    sq_f = x0_sq.reshape(out_shape)
    if isinstance(sh, NamedSharding):
        x0_f = jax.lax.with_sharding_constraint(x0_f, sh)
        r0_f = jax.lax.with_sharding_constraint(r0_f, sh)
        sq_f = jax.lax.with_sharding_constraint(sq_f, sh)
    return x0_f, r0_f, sq_f


class RationalKrylovPredictor:
    """Zero-matvec Rational-Krylov initial-guess + analytic-residual predictor across shifts ``z``.

    Given converged anchor solutions ``X_l = (z_l I - H)^{-1} B`` (sharing one
    RHS ``B`` of shape ``(2, nu, ...)``), we know ``(z I - H) X_l = (z - z_l) X_l + B``
    with **zero extra matvecs**.  Stores anchors in a fixed-capacity buffer
    ``(max_anchors, 2, nu, ...)`` updated in-place so XLA compiles ONCE across
    all anchor counts ``L = 1..max_anchors`` (zero per-anchor recompiles), uses
    column equilibration (``1e-15`` ridge), vectorized batched solve, rank-0
    consensus broadcast, optional ``cur_sol`` border for Solve 2, residual-gated
    anchor admission, and guarded zero-matvec analytic ``r0``.
    """

    def __init__(self, rhs: jax.Array, *, max_anchors: int = 6):
        from common.collectives import gather_to_host
        self.rhs = rhs
        self.nu = int(rhs.shape[1])
        self.max_anchors = max(0, int(max_anchors))
        self.b_norm2 = _broadcast_rank0_host(
            np.asarray(gather_to_host(_col_norm2_axis1(rhs)), dtype=np.float64))
        self._zs: list[complex] = []
        self._xs_buf: jax.Array | None = None
        self._resids: list[float] = []
        self._G = np.zeros((self.nu, 0, 0), dtype=np.complex128)
        self._p = np.zeros((self.nu, 0), dtype=np.complex128)

    def __len__(self) -> int:
        return len(self._zs)

    def _pad_c(self, c_arr: np.ndarray) -> np.ndarray:
        L = int(c_arr.shape[-1])
        if L == self.max_anchors:
            return np.ascontiguousarray(c_arr, dtype=np.complex128)
        out = np.zeros(c_arr.shape[:-1] + (self.max_anchors,), dtype=np.complex128)
        out[..., :L] = c_arr
        return out

    def add(self, z: complex, x: jax.Array, *, r_pred_ratio: float | None = None,
            min_add_ratio: float = 1e-4, anchor_resid: float | None = None) -> bool:
        """Record a converged anchor ``X(z)`` if capacity allows, ``z`` is distinct,
        and (when ``len >= 2``) the prior prediction wasn't already ``< min_add_ratio``."""
        if self.max_anchors <= 0 or len(self._zs) >= self.max_anchors:
            return False
        if (len(self._zs) >= 2 and r_pred_ratio is not None
                and float(r_pred_ratio) < float(min_add_ratio)):
            return False
        zc = complex(z)
        if any(abs(zc - z0) <= 1e-13 * max(1.0, abs(zc)) for z0 in self._zs):
            return False
        from common.collectives import gather_to_host
        L = len(self._zs)
        if self._xs_buf is None:
            self._xs_buf = _rk_alloc_buf_jit(self.rhs, self.max_anchors)
        p_dev, g_dev, cross_dev = _rk_anchor_dots_buf_jit(
            x, self.rhs, self._xs_buf, np.int32(L))
        p_new = _broadcast_rank0_host(np.asarray(gather_to_host(p_dev), dtype=np.complex128))
        g_self = _broadcast_rank0_host(np.asarray(gather_to_host(g_dev), dtype=np.float64))
        cross = _broadcast_rank0_host(
            np.asarray(gather_to_host(cross_dev), dtype=np.complex128)[:, :L])
        G_new = np.zeros((self.nu, L + 1, L + 1), dtype=np.complex128)
        if L > 0:
            G_new[:, :L, :L] = self._G
            G_new[:, :L, L] = cross
            G_new[:, L, :L] = np.conj(cross)
        G_new[:, L, L] = g_self
        self._G = G_new
        self._p = np.concatenate([self._p, p_new[:, None]], axis=1)
        self._xs_buf = _rk_set_slot_jit(self._xs_buf, np.int32(L), x)
        self._zs.append(zc)
        r_val = float(anchor_resid) if anchor_resid is not None else float("nan")
        self._resids.append(float(_broadcast_rank0_host(np.asarray(r_val, dtype=np.float64))))
        return True

    def _solve_coeffs(self, z_new: complex, *, target_rhs: jax.Array | None = None,
                      cur_sol: jax.Array | None = None, min_gain: float = 0.5):
        L = len(self._zs)
        if L == 0 or self._xs_buf is None:
            return None, None, 1.0
        zc = complex(z_new)
        dz = zc - np.asarray(self._zs, dtype=np.complex128)  # (L,)
        A_base = (np.conj(dz)[None, :, None] * dz[None, None, :] * self._G
                  + np.conj(dz)[None, :, None] * np.conj(self._p)[:, :, None]
                  + dz[None, None, :] * self._p[:, None, :]
                  + self.b_norm2[:, None, None])
        use_border = bool(target_rhs is not None and cur_sol is not None)
        if target_rhs is None:
            f = np.conj(dz)[None, :] * np.conj(self._p) + self.b_norm2[:, None]
            t_norm2 = self.b_norm2
            A = A_base
        else:
            from common.collectives import gather_to_host
            db_dev, tn2_dev, dx_dev = _rk_anchor_dots_buf_jit(
                target_rhs, self.rhs, self._xs_buf, np.int32(L))
            db = _broadcast_rank0_host(np.asarray(gather_to_host(db_dev), dtype=np.complex128))
            t_norm2 = _broadcast_rank0_host(np.asarray(gather_to_host(tn2_dev), dtype=np.float64))
            dx = _broadcast_rank0_host(
                np.asarray(gather_to_host(dx_dev), dtype=np.complex128)[:, :L])
            f_base = np.conj(dz)[None, :] * dx + db[:, None]
            if use_border:
                # Extra (L+1)-th column = cur_sol with image (z_new I - H) cur_sol = B (dz = 0).
                # Reuses b_norm2, self._p, db with ZERO extra device inner products!
                yb = np.conj(dz)[None, :] * np.conj(self._p) + self.b_norm2[:, None]
                A = np.zeros((self.nu, L + 1, L + 1), dtype=np.complex128)
                A[:, :L, :L] = A_base
                A[:, :L, L] = yb
                A[:, L, :L] = np.conj(yb)
                A[:, L, L] = self.b_norm2
                f = np.concatenate([f_base, db[:, None]], axis=1)
            else:
                A, f = A_base, f_base

        A = 0.5 * (A + np.conj(np.swapaxes(A, -1, -2)))
        M_dim = A.shape[1]
        # Column equilibration eliminates high-frequency (|z| ~ 100) normal-equation blow-up.
        diag_r = np.real(np.diagonal(A, axis1=1, axis2=2))
        ds = np.sqrt(np.maximum(diag_r, 1e-300))  # (nu, M_dim)
        A_eq = A / (ds[:, :, None] * ds[:, None, :])
        A_eq[:, np.arange(M_dim), np.arange(M_dim)] += 1e-15
        f_eq = f / ds
        try:
            c_eq = np.linalg.solve(A_eq, f_eq[..., None])[..., 0]
            c_all = c_eq / ds
        except np.linalg.LinAlgError:
            c_all = np.zeros((self.nu, M_dim), dtype=np.complex128)
            for j in range(self.nu):
                try:
                    c_all[j] = np.linalg.solve(A_eq[j], f_eq[j]) / ds[j]
                except np.linalg.LinAlgError:
                    pass

        # Vectorized predicted residual check + strict monotonic guard.
        Ac = np.einsum("jlm,jm->jl", A, c_all)
        r2 = np.real(t_norm2 - 2.0 * np.real(np.sum(np.conj(c_all) * f, axis=1))
                     + np.real(np.sum(np.conj(c_all) * Ac, axis=1)))
        finite_ok = np.all(np.isfinite(c_all), axis=1) & np.isfinite(r2) & (t_norm2 > 0.0)
        safe_tn2 = np.where(t_norm2 > 0.0, t_norm2, 1.0)
        rel_pred = np.sqrt(np.maximum(r2, 0.0) / safe_tn2)
        keep_col = finite_ok & (rel_pred < float(min_gain))
        coeffs = np.where(keep_col[:, None], c_all, 0.0 + 0.0j)
        max_rel = float(np.max(np.where(t_norm2 > 0.0, rel_pred, 0.0))) if np.any(t_norm2 > 0.0) else 0.0
        # Broadcast consensus from rank 0 (100% identical across all ranks).
        coeffs = _broadcast_rank0_host(coeffs)
        keep_col = _broadcast_rank0_host(keep_col)
        if not np.any(keep_col):
            return None, None, max_rel
        c_l1 = float(np.max(np.sum(np.abs(coeffs), axis=1)))
        min_rel = float(np.min(rel_pred[keep_col]))
        meta = dict(dz=dz, use_border=use_border, c_l1=c_l1, min_rel=min_rel,
                    max_rel=max_rel, A=A, ds=ds, A_eq=A_eq)
        return coeffs, meta, max_rel

    def _slope_coeffs_host(self, c_x_host: np.ndarray, meta: dict, *, min_gain: float = 0.5):
        """Host-only Solve-2 warm-start coefficients using ``X_pred = sum_l c_l X_l``."""
        L = len(self._zs)
        if L < 2:
            return None
        dz = meta["dz"]
        Gc = np.einsum("jml,jl->jm", self._G, c_x_host)            # (nu, L)
        pc = np.sum(self._p * c_x_host, axis=1)                    # (nu,)
        f_sq = np.conj(dz)[None, :] * Gc + pc[:, None]             # (nu, L)
        t2_sq = np.real(np.sum(np.conj(c_x_host) * Gc, axis=1))    # (nu,)
        A, ds, A_eq = meta["A"], meta["ds"], meta["A_eq"]
        try:
            d_all = np.linalg.solve(A_eq, (f_sq / ds)[..., None])[..., 0] / ds
        except np.linalg.LinAlgError:
            d_all = np.zeros_like(c_x_host)
        Ad = np.einsum("jlm,jm->jl", A, d_all)
        r2_sq = np.real(t2_sq - 2.0 * np.real(np.sum(np.conj(d_all) * f_sq, axis=1))
                        + np.real(np.sum(np.conj(d_all) * Ad, axis=1)))
        ok_sq = np.all(np.isfinite(d_all), axis=1) & np.isfinite(r2_sq) & (t2_sq > 0.0)
        rel_sq = np.sqrt(np.maximum(r2_sq, 0.0) / np.where(t2_sq > 0.0, t2_sq, 1.0))
        keep_sq = ok_sq & (rel_sq < float(min_gain))
        if not np.any(keep_sq):
            return None
        return np.where(keep_sq[:, None], d_all, 0.0 + 0.0j)

    def _analytic_r0_err_bound(self, coeffs: np.ndarray, *,
                               solver_tol: float, use_border: bool,
                               cur_resid: float | None = None) -> float:
        L = len(self._zs)
        res_vec = np.array(
            [r if np.isfinite(r) else float(solver_tol) for r in self._resids],
            dtype=np.float64,
        )
        err = np.sum(np.abs(coeffs[:, :L]) * res_vec[None, :], axis=1)
        if use_border:
            cr = float(cur_resid) if (cur_resid is not None and np.isfinite(cur_resid)) else float(solver_tol)
            err = err + np.abs(coeffs[:, L]) * cr
        return float(np.max(err)) if err.size else 0.0

    def predict_x0(self, z_new: complex, *, target_rhs: jax.Array | None = None,
                   cur_sol: jax.Array | None = None, min_gain: float = 0.5) -> jax.Array | None:
        """Predict warm start ``x0`` for ``(z_new I - H) x = target_rhs`` (default ``B``)."""
        x0, _r0, _rel = self.predict_x0_and_r0(
            z_new, target_rhs=target_rhs, cur_sol=cur_sol,
            min_gain=min_gain, solver_tol=None)
        return x0

    def predict_x0_and_r0(self, z_new: complex, *, target_rhs: jax.Array | None = None,
                          cur_sol: jax.Array | None = None, min_gain: float = 0.5,
                          solver_tol: float | None = None, cur_resid: float | None = None):
        """Predict ``(x0, r0_analytic_or_None, max_rel_pred)`` with rigorous residual bound."""
        coeffs, meta, max_rel = self._solve_coeffs(
            z_new, target_rhs=target_rhs, cur_sol=cur_sol, min_gain=min_gain)
        if coeffs is None:
            return None, None, max_rel
        L = len(self._zs)
        c_x_host = coeffs[:, :L]
        c_cur_host = coeffs[:, L] if meta["use_border"] else None
        # Rigorous true-residual guarantee: ||(b - A x0) - r0_analytic|| / ||b|| <=
        # sum_l |c_l| * resid_l. Requiring < 0.20 * solver_tol ensures the final true
        # residual stays <= 0.20*tol + 0.25*tol = 0.45*tol < tol!
        if solver_tol is not None:
            r_err = self._analytic_r0_err_bound(
                coeffs, solver_tol=float(solver_tol),
                use_border=meta["use_border"], cur_resid=cur_resid)
            can_r0 = (r_err < 0.20 * float(solver_tol)
                      and r_err < 0.1 * max(meta["min_rel"], 1e-15))
        else:
            can_r0 = False
        if not can_r0:
            c_dev = _put_replicated(self._pad_c(c_x_host), self.rhs)
            x0 = _combine_anchors_buf_jit(c_dev, self._xs_buf, np.int32(L))
            if c_cur_host is not None:
                cc_dev = _put_replicated(c_cur_host, self.rhs)
                bc = (1, self.nu) + (1,) * (self.rhs.ndim - 2)
                x0 = x0 + cc_dev.reshape(bc) * cur_sol
            return x0, None, max_rel
        dz = meta["dz"]
        c_r_xs = c_x_host * dz[None, :]
        c_sum = np.sum(c_x_host, axis=1) + (c_cur_host if c_cur_host is not None else 0.0)
        c_r_b = -c_sum
        x0, r0 = _combine_x0_and_r0_buf_jit(
            _put_replicated(self._pad_c(c_x_host), self.rhs),
            _put_replicated(self._pad_c(c_r_xs), self.rhs),
            _put_replicated(c_r_b, self.rhs),
            self.rhs, target_rhs, self._xs_buf,
            cur_sol if meta["use_border"] else None,
            _put_replicated(c_cur_host, self.rhs) if c_cur_host is not None else None,
            np.int32(L),
        )
        return x0, r0, max_rel

    def predict_x0_and_slope_x0(self, z_new: complex, *, min_gain: float = 0.5,
                                solver_tol: float | None = None,
                                with_slope: bool = False):
        """Predict ``(x0, r0_or_None, max_rel, x0_sq_or_None)`` with ZERO extra device dots.

        Uses ``X_pred(z) = sum_l c_l X_l`` on host as a zero-sync proxy RHS for Solve 2
        ``(z I - H) X^(2) = X(z)``, reusing the already-equilibrated Gram matrix ``A_eq``.
        """
        coeffs, meta, max_rel = self._solve_coeffs(z_new, min_gain=min_gain)
        if coeffs is None:
            return None, None, max_rel, None
        L = len(self._zs)
        c_x_host = coeffs[:, :L]
        if solver_tol is not None:
            r_err = self._analytic_r0_err_bound(
                coeffs, solver_tol=float(solver_tol), use_border=False)
            can_r0 = (r_err < 0.20 * float(solver_tol)
                      and r_err < 0.1 * max(meta["min_rel"], 1e-15))
        else:
            can_r0 = False
        if can_r0:
            dz = meta["dz"]
            c_r_xs = c_x_host * dz[None, :]
            c_r_b = -np.sum(c_x_host, axis=1)
            x0, r0 = _combine_x0_and_r0_buf_jit(
                _put_replicated(self._pad_c(c_x_host), self.rhs),
                _put_replicated(self._pad_c(c_r_xs), self.rhs),
                _put_replicated(c_r_b, self.rhs),
                self.rhs, None, self._xs_buf, None, None, np.int32(L),
            )
        else:
            x0 = _combine_anchors_buf_jit(
                _put_replicated(self._pad_c(c_x_host), self.rhs),
                self._xs_buf, np.int32(L))
            r0 = None

        x0_sq = None
        if with_slope and L >= 2:
            d_use = self._slope_coeffs_host(c_x_host, meta, min_gain=min_gain)
            if d_use is not None:
                d_use = _broadcast_rank0_host(d_use)
                if np.any(d_use != 0.0):
                    x0_sq = _combine_anchors_buf_jit(
                        _put_replicated(self._pad_c(d_use), self.rhs),
                        self._xs_buf, np.int32(L))
        return x0, r0, max_rel, x0_sq

    def predict_batch_x0_and_slope_x0(self, z_list, *, pad_to: int,
                                      min_gain: float = 0.5,
                                      solver_tol: float | None = None,
                                      with_slope: bool = False):
        """Predict batched ``(x0_blk, r0_blk, r0_all_ok, x0_sq_blk, rels)`` in ONE GPU launch.

        Pads ``len(z_list)`` to ``pad_to`` so every frequency batch hits ONE
        compiled synthesis kernel with zero Python loops or ``jnp.concatenate``.
        """
        nb_live = len(z_list)
        bz = int(pad_to)
        L = len(self._zs)
        if L == 0 or self._xs_buf is None or nb_live == 0:
            return None, None, True, None, [1.0] * nb_live
        cap = self.max_anchors
        c_x_all = np.zeros((bz, self.nu, cap), dtype=np.complex128)
        c_r_xs_all = np.zeros((bz, self.nu, cap), dtype=np.complex128)
        # Default -1.0 on padded tail slots gives r0 = rhs * (1 - 1) - 0 = 0.
        c_r_b_all = np.zeros((bz, self.nu), dtype=np.complex128)
        if nb_live < bz:
            c_r_b_all[nb_live:, :] = -1.0
        c_sq_all = np.zeros((bz, self.nu, cap), dtype=np.complex128)
        rels = [1.0] * nb_live
        r0_all_ok = True
        any_x0 = False
        any_sq = False
        for j, z_j in enumerate(z_list):
            coeffs, meta, max_rel = self._solve_coeffs(complex(z_j), min_gain=min_gain)
            rels[j] = float(max_rel)
            if coeffs is None:
                continue
            any_x0 = True
            c_x_j = coeffs[:, :L]
            c_x_all[j, :, :L] = c_x_j
            if solver_tol is not None:
                r_err = self._analytic_r0_err_bound(
                    coeffs, solver_tol=float(solver_tol), use_border=False)
                can_r0 = (r_err < 0.20 * float(solver_tol)
                          and r_err < 0.1 * max(meta["min_rel"], 1e-15))
            else:
                can_r0 = False
            if can_r0:
                c_r_xs_all[j, :, :L] = c_x_j * meta["dz"][None, :]
                c_r_b_all[j, :] = -np.sum(c_x_j, axis=1)
            else:
                r0_all_ok = False
            if with_slope and L >= 2:
                d_j = self._slope_coeffs_host(c_x_j, meta, min_gain=min_gain)
                if d_j is not None:
                    c_sq_all[j, :, :L] = d_j
                    any_sq = True
        if not any_x0 and not any_sq:
            return None, None, True, None, rels
        # Single host consensus broadcast for the entire batch.
        c_x_all = _broadcast_rank0_host(c_x_all)
        c_r_xs_all = _broadcast_rank0_host(c_r_xs_all)
        c_r_b_all = _broadcast_rank0_host(c_r_b_all)
        c_sq_all = _broadcast_rank0_host(c_sq_all)
        r0_all_ok = bool(_broadcast_rank0_host(np.bool_(r0_all_ok)))
        x0_blk, r0_blk, x0_sq_blk = _combine_batch_x0_r0_buf_jit(
            _put_replicated(c_x_all, self.rhs),
            _put_replicated(c_r_xs_all, self.rhs),
            _put_replicated(c_r_b_all, self.rhs),
            _put_replicated(c_sq_all, self.rhs),
            self.rhs, self._xs_buf, np.int32(L),
        )
        return x0_blk, r0_blk, r0_all_ok, (x0_sq_blk if any_sq else None), rels

    def clear(self) -> None:
        self._zs.clear()
        if isinstance(self._xs_buf, jax.Array):
            try:
                if not self._xs_buf.is_deleted():
                    self._xs_buf.delete()
            except Exception as exc:
                from common.log import get_logger as _get_logger
                _get_logger(__name__).debug("RationalKrylovPredictor.clear: ignored delete error: %s", exc)
        self._xs_buf = None
        self._resids.clear()
        self._G = np.zeros((self.nu, 0, 0), dtype=np.complex128)
        self._p = np.zeros((self.nu, 0), dtype=np.complex128)


def farthest_first_z_order(z_list) -> list[int]:
    """Order frequency indices starting at 0, then greedy farthest-point anchors."""
    z_arr = np.asarray(z_list, dtype=np.complex128)
    nz = int(z_arr.size)
    if nz <= 2:
        return list(range(nz))
    # Log-radius-compressed embedding spreads anchors across both low-E and high-E scales.
    mag = np.abs(z_arr)
    emb = np.where(mag > 0.0, z_arr * (np.log1p(mag) / np.where(mag > 0.0, mag, 1.0)), 0.0 + 0.0j)
    order = [0]
    remaining = set(range(1, nz))
    min_d = np.abs(emb - emb[0])
    while remaining:
        nxt = max(remaining, key=lambda idx: (float(min_d[idx]), -idx))
        order.append(nxt)
        remaining.remove(nxt)
        min_d = np.minimum(min_d, np.abs(emb - emb[nxt]))
    return order


DEFAULT_GMRES_RESTART = 48


def _gmres_solve_core(matvec, b, diag_h, z, operands, max_iter, tol, *,
                      x0=None, r0=None, r0_valid=None, resid_relative_to: str = "b",
                      deflation=None,
                      rhs_axis: int | None = None,
                      m_restart: int | None = None,
                      independent_batch_axis: int | None = None,
                      mesh: Mesh | None = None):
    """Diagonally right-preconditioned restarted GMRES (single or batched independent).

    Pure function of its RUNTIME args ``(b, diag_h, z, operands, tol, x0)``;
    ``matvec`` / ``max_iter`` / ``resid_relative_to`` / ``m_restart`` /
    ``independent_batch_axis`` are the static structure.

    Key properties:
    * **No ``Z`` Krylov buffer**: the right preconditioner ``P_z`` (diagonal +
      optional deflation) is stationary and linear, so ``dx = P_z(V[:k] @ y)``
      is applied ONCE per restart cycle instead of storing ``Z[:m]``, cutting
      Krylov HBM by 50%.
    * **Bounded restart ``m_restart``** (default :data:`DEFAULT_GMRES_RESTART` = 48):
      caps Krylov storage independently of ``max_iter`` while refreshing the
      true residual only when a cycle finishes without full convergence.
    * **Zero default start** (``x0 is None`` -> ``x0 = 0``, ``r0 = b``): saves
      one matvec per solve and avoids the 8-11x Jacobi initial-residual blow-up
      on the ladder screening operator.
    * **Batched independent lockstep mode** (``independent_batch_axis`` set, e.g.
      ``1`` for ``(2, B, c, v, k)``): solves ``B`` independent columns (sharing
      scalar ``z`` OR with per-column shift vector ``z`` of shape ``(B,)``) in
      lockstep with ONE batched matvec per iteration and active masking so
      converged/pad columns cost zero work and never divide by zero. Returns
      ``(x, iters_per_col)`` with ``iters_per_col`` shaped ``(B,)`` int32
      (scalar int32 when ``independent_batch_axis is None``).
    * **Block-GMRES dispatch** (``rhs_axis`` set): delegates outside ``@jax.jit``
      to :func:`gmres_solve_block` so concrete ``Mesh`` sharding on ``b``/``diag_h``
      (or explicit ``mesh``) threads end-to-end into ``all_ranks_agree`` and
      rank-0 SVQB broadcast.
    """
    if rhs_axis is not None:
        return gmres_solve_block(
            matvec, b, diag_h, z, operands, max_iter, tol,
            rhs_axis=rhs_axis, x0=x0, resid_relative_to=resid_relative_to,
            deflation=deflation, mesh=mesh)
    _ns = globals()
    _jit_fn = _ns.get("_GMRES_SINGLE_JIT_CACHE")
    if _jit_fn is not None:
        return _jit_fn(
            matvec, b, diag_h, z, operands, max_iter, tol,
            x0=x0, r0=r0, r0_valid=r0_valid,
            resid_relative_to=resid_relative_to,
            deflation=deflation,
            m_restart=m_restart,
            independent_batch_axis=independent_batch_axis,
        )

    @jax.jit(static_argnames=("matvec", "max_iter", "resid_relative_to",
                              "m_restart", "independent_batch_axis"))
    def _single_gmres_jit(matvec, b, diag_h, z, operands, max_iter, tol, *,
                          x0=None, r0=None, r0_valid=None,
                          resid_relative_to: str = "b",
                          deflation=None,
                          m_restart: int | None = None,
                          independent_batch_axis: int | None = None):
        if resid_relative_to not in ("b", "r0"):
            raise ValueError(
                f"resid_relative_to must be 'b' or 'r0', got {resid_relative_to!r}")
        max_iter = int(max_iter)
        is_batched = independent_batch_axis is not None
        ba = (int(independent_batch_axis) % b.ndim) if is_batched else None
        B = int(b.shape[ba]) if is_batched else 1
        if is_batched and B < 1:
            raise ValueError(f"_gmres_solve_core: independent batch width must be >= 1, got {B}")

        real_dtype = jnp.finfo(b.dtype).dtype
        zero = jnp.asarray(0.0, dtype=real_dtype)
        one_r = jnp.asarray(1.0, dtype=real_dtype)
        one = jnp.asarray(1.0, dtype=b.dtype)

        z_is_scalar = True
        if is_batched:
            z_arr = jnp.asarray(z, dtype=b.dtype)
            z_is_scalar = (z_arr.ndim == 0)
            z_vec = jnp.broadcast_to(z_arr, (B,)) if z_is_scalar else z_arr
            z_bc_shape = tuple(B if ax == ba else 1 for ax in range(b.ndim))
            z_bc = z_vec.reshape(z_bc_shape)
            diag_b = jnp.expand_dims(diag_h, axis=ba) if diag_h.ndim == b.ndim - 1 else diag_h
            dz_orig = jnp.broadcast_to(z_bc - diag_b, b.shape)
            m_inv_orig = one / dz_orig
        else:
            z_arr = jnp.asarray(z, dtype=b.dtype)
            z_bc = z_arr
            diag_b = diag_h[None, ...] if diag_h.ndim == b.ndim - 1 else diag_h
            dz_orig = jnp.broadcast_to(z_bc - diag_b, b.shape)
            m_inv_orig = one / dz_orig

        def _to_b0(arr):
            return jnp.moveaxis(arr, ba, 0) if is_batched else arr[None]

        def _from_b0(arr):
            return jnp.moveaxis(arr, 0, ba) if is_batched else arr[0]

        def _shifted_apply_orig(x_orig):
            return (z_bc * x_orig - matvec(x_orig, *operands)).astype(b.dtype)

        b_b0 = _to_b0(b)
        dz_b0 = _to_b0(dz_orig)
        m_inv_b0 = _to_b0(m_inv_orig)
        vec_shape = b_b0.shape[1:]
        vec_axes = tuple(range(1, 1 + len(vec_shape)))
        dims = "cdefghij"[:len(vec_shape)]
        es_dot = f"kb{dims},b{dims}->bk"
        es_comb = f"bk,kb{dims}->b{dims}"
        b_bc_shape = (B,) + (1,) * len(vec_shape)

        def _col_norms(arr_b0):
            return jnp.sqrt(jnp.maximum(
                jnp.real(jnp.sum(jnp.conj(arr_b0) * arr_b0, axis=vec_axes)), zero
            )).astype(real_dtype)

        # Hoist G_z^{-1} ONCE outside the Krylov while_loop (zero in-loop LU solves!).
        _defl4_pre = None
        if deflation is not None and len(deflation) == 4:
            U_q, K_q, T_q, S_q = deflation
            U_p = (jnp.squeeze(U_q, axis=1 + ba)
                   if (is_batched and U_q.ndim == b.ndim + 1)
                   else (U_q[:, :, None, ...] if (not is_batched and U_q.ndim == b.ndim) else U_q))
            K_p = (jnp.squeeze(K_q, axis=1 + ba)
                   if (is_batched and K_q.ndim == b.ndim + 1)
                   else (K_q[:, :, None, ...] if (not is_batched and K_q.ndim == b.ndim) else K_q))
            r_dim = int(T_q.shape[0])
            eye_r = jnp.eye(r_dim, dtype=b.dtype)

            def _inv_gram_one(z_s):
                Gz = ((jnp.abs(z_s) ** 2) * eye_r
                      - jnp.conj(z_s) * T_q - z_s * jnp.conj(T_q.T) + S_q)
                Gz = 0.5 * (Gz + jnp.conj(Gz.T))
                scale = jnp.maximum(jnp.max(jnp.abs(jnp.diag(Gz))), one_r)
                Gz = Gz + (jnp.asarray(1e-14, dtype=real_dtype) * scale) * eye_r
                return jnp.linalg.solve(Gz, eye_r)

            if z_is_scalar:
                G_inv = _inv_gram_one(z_arr)                        # (r, r)
                # Hoist C_z^H = conj(dz * U_p - K_p) once outside the Krylov loop when
                # dz is shared across the batch: halves per-iter deflation NCCL collectives
                # (2 -> 1) and cuts HBM reads by 33%.
                shared_dz = (not is_batched) or (diag_h.ndim == b.ndim - 1) or (diag_h.shape[ba] == 1)
                C_z_conj = jnp.conj(dz_b0[0] * U_p - K_p) if shared_dz else None
            else:
                G_inv = jax.vmap(_inv_gram_one, in_axes=0)(z_vec)   # (B, r, r)
                C_z_conj = None
            _defl4_pre = (U_p, K_p, G_inv, C_z_conj)

        def _apply_precond_b0(v_b0):
            if deflation is None:
                return m_inv_b0 * v_b0
            if len(deflation) == 2:
                U_d, C_d = deflation
                U_p = (jnp.squeeze(U_d, axis=1 + ba)
                       if (is_batched and U_d.ndim == b.ndim + 1) else U_d)
                # U_p: (r, *vec_shape), v_b0: (B, *vec_shape)
                c_d = jnp.einsum(f"r{dims},b{dims}->rb", jnp.conj(U_p), v_b0)
                corr = jnp.einsum(f"rb,r{dims}->b{dims}", C_d @ c_d, U_p).astype(v_b0.dtype)
                return m_inv_b0 * (v_b0 + corr)
            # z-independent two-level deflation: (U_q, K_q = W_q - D U_q, T_q, S_q)
            # Exact identity: C_z = D_z U_q - K_q, P_z v = D_z^{-1}(v + K_q G_z^{-1} C_z^H v).
            # Zero in-loop LU solves, 1 reconstruction einsum, zero large-|z| cancellation.
            U_p, K_p, G_inv, C_z_conj = _defl4_pre
            if C_z_conj is not None:
                rhs_proj = jnp.einsum(f"r{dims},b{dims}->rb", C_z_conj, v_b0)
                alpha = G_inv @ rhs_proj
            else:
                dz_conj_v = jnp.conj(dz_b0) * v_b0
                u_dot = jnp.einsum(f"r{dims},b{dims}->rb", jnp.conj(U_p), dz_conj_v)
                k_dot = jnp.einsum(f"r{dims},b{dims}->rb", jnp.conj(K_p), v_b0)
                rhs_proj = u_dot - k_dot  # (r, B)
                alpha = (G_inv @ rhs_proj if z_is_scalar
                         else jnp.einsum("bij,jb->ib", G_inv, rhs_proj))
            k_alpha = jnp.einsum(f"rb,r{dims}->b{dims}", alpha, K_p).astype(v_b0.dtype)
            return m_inv_b0 * (v_b0 + k_alpha)

        if x0 is None:
            x_b0 = jnp.zeros_like(b_b0)
            r_b0 = b_b0
        elif r0 is not None:
            x_init_orig = x0.astype(b.dtype)
            x_b0 = _to_b0(x_init_orig)
            r_given = _to_b0(r0.astype(b.dtype))
            if r0_valid is None:
                r_b0 = r_given
            else:
                r_b0 = jax.lax.cond(
                    jnp.all(r0_valid),
                    lambda _: r_given,
                    lambda _: jax.lax.cond(
                        jnp.any(x_init_orig != 0),
                        lambda __: _to_b0(b - _shifted_apply_orig(x_init_orig)),
                        lambda __: b_b0,
                        None,
                    ),
                    None,
                )
        else:
            x_init_orig = x0.astype(b.dtype)
            x_b0 = _to_b0(x_init_orig)
            r_b0 = jax.lax.cond(
                jnp.any(x_init_orig != 0),
                lambda _: _to_b0(b - _shifted_apply_orig(x_init_orig)),
                lambda _: b_b0,
                None,
            )

        if max_iter == 0:
            out_x = _from_b0(x_b0)
            return (out_x, jnp.zeros((B,), dtype=jnp.int32)) if is_batched else (out_x, jnp.int32(0))

        beta0 = _col_norms(r_b0)
        den = _col_norms(b_b0) if resid_relative_to == "b" else beta0
        safe_den = jnp.where(den == zero, one_r, den)
        rel_init = jnp.where(den == zero, zero, beta0 / safe_den)
        outer_active0 = (den > zero) & (rel_init > tol)

        m = (min(max_iter, 48) if m_restart is None else max(1, min(max_iter, int(m_restart))))
        cap = m + 1

        def _prefix_buckets(limit):
            out, bw = [], min(8, limit)
            while bw < limit:
                out.append(bw)
                bw *= 2
            out.append(limit)
            return tuple(out)

        v_buckets = _prefix_buckets(cap)
        z_buckets = _prefix_buckets(m)

        def _cgs2_branch(bsize):
            def _run(args):
                w_in, V_in = args
                Vs = V_in[:bsize]
                h1 = jnp.einsum(es_dot, jnp.conj(Vs), w_in)
                w1 = w_in - jnp.einsum(es_comb, h1, Vs)
                h2 = jnp.einsum(es_dot, jnp.conj(Vs), w1)
                w2 = w1 - jnp.einsum(es_comb, h2, Vs)
                return w2, jnp.pad(h1 + h2, ((0, 0), (0, cap - bsize)))
            return _run

        def _givens_branch(bsize):
            def _run_one(k_in, hcol_in, Q_in):
                h_act = hcol_in[:bsize]
                Q_act = Q_in[:bsize, :bsize]
                hrot = Q_act @ h_act
                a, bb = hrot[k_in], hrot[k_in + 1]
                r = jnp.sqrt(jnp.abs(a) ** 2 + jnp.abs(bb) ** 2).astype(b.dtype)
                safe = jnp.where(r == 0, one, r)
                c_k = jnp.where(r == 0, one, jnp.conj(a) / safe)
                s_k = jnp.where(r == 0, jnp.asarray(0.0, dtype=b.dtype), jnp.conj(bb) / safe)
                hrot = hrot.at[k_in].set(r).at[k_in + 1].set(jnp.asarray(0.0, dtype=b.dtype))
                q_k, q_k1 = Q_act[k_in], Q_act[k_in + 1]
                Q_new = Q_in.at[k_in, :bsize].set(c_k * q_k + s_k * q_k1)
                Q_new = Q_new.at[k_in + 1, :bsize].set(
                    -jnp.conj(s_k) * q_k + jnp.conj(c_k) * q_k1)
                return jnp.pad(hrot, (0, cap - bsize)), Q_new, c_k, s_k

            def _run(args):
                k_in, hcol_b, Q_b = args
                return jax.vmap(_run_one, in_axes=(None, 0, 0))(k_in, hcol_b, Q_b)
            return _run

        def _tri_branch_batch(bsize):
            def _solve_one(r_m, g_v, k_i):
                act = jnp.arange(bsize) < k_i
                r_sub = jnp.where(act[:, None] & act[None, :],
                                  r_m[:bsize, :bsize], jnp.eye(bsize, dtype=b.dtype))
                rhs_sub = jnp.where(act, g_v[:bsize], jnp.asarray(0.0, dtype=b.dtype))
                y_sub = jax.scipy.linalg.solve_triangular(r_sub, rhs_sub, lower=False)
                return jnp.pad(y_sub, (0, m - bsize))

            def _solve(args):
                R_b, gr_b, kc_b = args
                return jax.vmap(_solve_one, in_axes=(0, 0, 0))(R_b, gr_b, kc_b)

            return _solve

        tri_branches_batch = tuple(_tri_branch_batch(bs) for bs in z_buckets)

        def _solve_hessenberg_batch(R_b, gr_b, H_b, g_b, kc_b):
            # Hoist BOTH the bucket switch AND the rare SVD fallback OUTSIDE vmap:
            # vmap(lax.cond) turns into eager select, which would run cuSOLVER zgesvd
            # on all B matrices even when 100% of columns are well-conditioned!
            diag_R = jnp.abs(jnp.diagonal(R_b[:, :m, :m], axis1=1, axis2=2)).astype(real_dtype)
            act_full = jnp.arange(m)[None, :] < kc_b[:, None]
            max_d = jnp.max(jnp.where(act_full, diag_R, zero), axis=1)
            min_d = jnp.min(jnp.where(act_full, diag_R, jnp.asarray(jnp.inf, dtype=real_dtype)), axis=1)
            is_zero = (kc_b == 0) | (max_d == zero)
            well_cond = (~is_zero) & (min_d > jnp.asarray(1e-13, dtype=real_dtype) * max_d)
            all_fast = jnp.all(well_cond | is_zero)
            k_max_b = jnp.max(kc_b)
            z_bidx_b = (jnp.int32(0) if len(z_buckets) == 1
                        else sum((k_max_b > bs).astype(jnp.int32) for bs in z_buckets[:-1]))

            def _fast_all(op):
                Rb, grb, _Hb, _gb, kcb, iz_b, _wc_b = op
                y_raw = (tri_branches_batch[0]((Rb, grb, kcb)) if len(tri_branches_batch) == 1
                         else jax.lax.switch(z_bidx_b, tri_branches_batch, (Rb, grb, kcb)))
                return jnp.where(iz_b[:, None], jnp.asarray(0.0, dtype=b.dtype), y_raw)

            def _fb_mixed(op):
                Rb, grb, Hb, gb, kcb, iz_b, wc_b = op
                y_tri = _fast_all(op)
                y_svd = jax.vmap(lstsq_hessenberg_local, in_axes=(0, 0, 0))(Hb, gb, kcb)
                return jnp.where(
                    iz_b[:, None],
                    jnp.asarray(0.0, dtype=b.dtype),
                    jnp.where(wc_b[:, None], y_tri, y_svd),
                )

            y_out = jax.lax.cond(
                all_fast, _fast_all, _fb_mixed,
                (R_b, gr_b, H_b, g_b, kc_b, is_zero, well_cond),
            )
            return jnp.where(act_full, y_out, jnp.asarray(0.0, dtype=b.dtype))

        cgs2_branches = tuple(_cgs2_branch(bs) for bs in v_buckets)
        givens_branches = tuple(_givens_branch(bs) for bs in v_buckets)

        def _comb_branch(bsize):
            def _comb(args):
                y_in, V_in = args
                return jnp.einsum(es_comb, y_in[:, :bsize], V_in[:bsize])
            return _comb

        comb_branches = tuple(_comb_branch(bs) for bs in z_buckets)

        def _outer_cond(ostate):
            total_k, outer_act, _x, _r, _iters = ostate
            return jnp.logical_and(total_k < max_iter, jnp.any(outer_act))

        def _outer_body(ostate):
            total_k, outer_act, x_cur, r_cur, iters_col = ostate
            step_limit = jnp.minimum(jnp.int32(m), jnp.int32(max_iter) - total_k)
            beta = _col_norms(r_cur)
            beta_act = jnp.where(outer_act, beta, zero)
            safe_beta = jnp.where(beta_act == zero, one_r, beta_act)
            v0 = jnp.where(
                (beta_act > zero).reshape(b_bc_shape),
                r_cur / safe_beta.reshape(b_bc_shape),
                jnp.zeros_like(r_cur),
            )
            inner_act0 = outer_act & (beta_act > zero)

            V = jnp.zeros((cap, B) + vec_shape, dtype=b.dtype).at[0].set(v0)
            H = jnp.zeros((B, cap, m), dtype=b.dtype)
            R = jnp.zeros((B, cap, m), dtype=b.dtype)
            g = jnp.zeros((B, cap), dtype=b.dtype).at[:, 0].set(beta_act.astype(b.dtype))
            g_rot = g
            Q = jnp.broadcast_to(jnp.eye(cap, dtype=b.dtype)[None], (B, cap, cap)).copy()
            k_col0 = jnp.zeros((B,), dtype=jnp.int32)

            def _inner_cond(istate):
                k, iact, *_ = istate
                return jnp.logical_and(k < step_limit, jnp.any(iact))

            def _inner_body(istate):
                k, iact, k_col, V_, H_, R_, g_rot_, Q_ = istate
                mask_bc = iact.reshape(b_bc_shape)
                v_k = jnp.where(mask_bc, V_[k], jnp.zeros_like(V_[k]))
                z_k = jnp.where(mask_bc, _apply_precond_b0(v_k), jnp.zeros_like(v_k))
                w_orig = _shifted_apply_orig(_from_b0(z_k))
                w = jnp.where(mask_bc, _to_b0(w_orig), jnp.zeros_like(v_k))

                if len(cgs2_branches) == 1:
                    w, h_col = cgs2_branches[0]((w, V_))
                else:
                    bidx_cgs = sum(((k + 1) > bs).astype(jnp.int32) for bs in v_buckets[:-1])
                    w, h_col = jax.lax.switch(bidx_cgs, cgs2_branches, (w, V_))

                h_next = _col_norms(w)
                h_col = h_col.at[:, k + 1].set(h_next.astype(b.dtype))
                h_col_m = jnp.where(iact[:, None], h_col, jnp.zeros_like(h_col))
                H_ = H_.at[:, :, k].set(h_col_m)
                safe_hn = jnp.where(h_next == zero, one_r, h_next)
                v_next = jnp.where(
                    (iact & (h_next > zero)).reshape(b_bc_shape),
                    w / safe_hn.reshape(b_bc_shape),
                    jnp.zeros_like(w),
                )
                V_ = V_.at[k + 1].set(v_next)

                if len(givens_branches) == 1:
                    r_col, Q_new, c_k, s_k = givens_branches[0]((k, h_col_m, Q_))
                else:
                    bidx_g = sum(((k + 2) > bs).astype(jnp.int32) for bs in v_buckets[:-1])
                    r_col, Q_new, c_k, s_k = jax.lax.switch(bidx_g, givens_branches, (k, h_col_m, Q_))

                Q_ = jnp.where(iact[:, None, None], Q_new, Q_)
                R_ = R_.at[:, :, k].set(jnp.where(iact[:, None], r_col, R_[:, :, k]))
                g_k, g_k1 = g_rot_[:, k], g_rot_[:, k + 1]
                g_new_k = jnp.where(iact, c_k * g_k + s_k * g_k1, g_k)
                g_new_k1 = jnp.where(iact, -jnp.conj(s_k) * g_k + jnp.conj(c_k) * g_k1, g_k1)
                g_rot_ = g_rot_.at[:, k].set(g_new_k).at[:, k + 1].set(g_new_k1)

                resid_est = jnp.abs(g_new_k1).astype(real_dtype)
                rel_est = jnp.where(den == zero, zero, resid_est / safe_den)
                k_col_new = jnp.where(iact, k_col + jnp.int32(1), k_col)
                # 0.25x inner Givens margin guards strict true-residual gates against
                # finite-precision drift between projected Givens and ||b - A x|| near poles.
                iact_new = iact & (rel_est > jnp.asarray(0.25, dtype=real_dtype) * tol) & (h_next > zero)
                return k + jnp.int32(1), iact_new, k_col_new, V_, H_, R_, g_rot_, Q_

            k_inner, iact_end, k_col, V, H, R, g_rot, Q = jax.lax.while_loop(
                _inner_cond, _inner_body,
                (jnp.int32(0), inner_act0, k_col0, V, H, R, g_rot, Q),
            )

            y_all = _solve_hessenberg_batch(R, g_rot, H, g, k_col)
            k_max = jnp.max(k_col)
            if len(comb_branches) == 1:
                v_comb = comb_branches[0]((y_all, V))
            else:
                z_bidx = sum((k_max > bs).astype(jnp.int32) for bs in z_buckets[:-1])
                v_comb = jax.lax.switch(z_bidx, comb_branches, (y_all, V))
            dx = _apply_precond_b0(v_comb)
            moved = (k_col > 0).reshape(b_bc_shape)
            x_new = jnp.where(moved, x_cur + dx, x_cur)
            iters_new = iters_col + k_col
            total_new = total_k + jnp.maximum(k_inner, jnp.int32(1))
            need_restart = iact_end & (total_new < max_iter) & (k_col > 0)

            def _refresh_residual(_):
                mask_r = need_restart.reshape(b_bc_shape)
                x_masked = jnp.where(mask_r, x_new, jnp.zeros_like(x_new))
                r_ref = b_b0 - _to_b0(_shifted_apply_orig(_from_b0(x_masked)))
                r_out = jnp.where(mask_r, r_ref, r_cur)
                rel_true = jnp.where(den == zero, zero, _col_norms(r_out) / safe_den)
                return r_out, need_restart & (rel_true > tol)

            def _keep_done(_):
                return r_cur, jnp.zeros((B,), dtype=jnp.bool_)

            r_next, outer_next = jax.lax.cond(
                jnp.any(need_restart), _refresh_residual, _keep_done, None)
            return total_new, outer_next, x_new, r_next, iters_new

        _, _, x_final_b0, _, iters_final = jax.lax.while_loop(
            _outer_cond, _outer_body,
            (jnp.int32(0), outer_active0, x_b0, r_b0, jnp.zeros((B,), dtype=jnp.int32)),
        )
        out_x = _from_b0(x_final_b0)
        return (out_x, iters_final) if is_batched else (out_x, iters_final[0])

    _ns["_GMRES_SINGLE_JIT_CACHE"] = _single_gmres_jit
    return _single_gmres_jit(
        matvec, b, diag_h, z, operands, max_iter, tol,
        x0=x0, r0=r0, r0_valid=r0_valid,
        resid_relative_to=resid_relative_to,
        deflation=deflation,
        m_restart=m_restart,
        independent_batch_axis=independent_batch_axis,
    )


@lru_cache(maxsize=8)
def _r0_broadcast_pair_fn(mesh: Mesh):
    """Broadcast replicated ``(lam, u)`` from rank 0 across all mesh axes."""
    from lxkit import ordered_psum
    axes = tuple(mesh.axis_names)

    def _bcast(lam_in, u_in):
        is_r0 = jnp.bool_(True)
        for ax in axes:
            is_r0 = is_r0 & (jax.lax.axis_index(ax) == 0)
        return ordered_psum(
            (
                jnp.where(is_r0, lam_in, jnp.zeros_like(lam_in)),
                jnp.where(is_r0, u_in, jnp.zeros_like(u_in)),
            ),
            axes,
        )

    return jax.shard_map(
        _bcast, mesh=mesh, in_specs=(P(), P()), out_specs=(P(), P()),
        check_vma=False,
    )


def _eigh_local_psd_deflated(g_in):
    """Deflate decoupled zero rows of a PSD Gram matrix with distinct negative sentinels before ``eigh_local``.

    Prevents zero-padded or rank-deficient SVQB Gram matrices from sending a degenerate
    zero-eigenvalue block into rocSOLVER ``zheevd`` (silent 4-30x Jacobi fallback on ROCm)
    without perturbing active eigenvalues or eigenvectors.  Non-finite matrices pass through
    untouched so NaN/Inf is never masked.
    """
    n_g = int(g_in.shape[-1])
    if n_g == 0:
        return eigh_local(g_in)
    real_dtype = jnp.finfo(g_in.dtype).dtype
    zero = jnp.asarray(0.0, dtype=real_dtype)
    eps = jnp.asarray(float(jnp.finfo(real_dtype).eps), dtype=real_dtype)
    abs_g = jnp.abs(g_in)
    row_max = jnp.max(abs_g, axis=-1)
    mat_max = jnp.max(row_max, axis=-1, keepdims=True)
    finite = jnp.all(jnp.isfinite(abs_g), axis=(-2, -1))[..., None]
    dead = finite & jnp.where(mat_max > zero, row_max <= eps * mat_max, row_max == zero)
    has_dead = jnp.any(dead, axis=-1, keepdims=True)
    row_sum = jnp.sum(abs_g, axis=-1)
    bound = jnp.max(jnp.where(dead, zero, row_sum), axis=-1, keepdims=True)
    bound = jnp.where(bound > zero, bound, jnp.asarray(1.0, dtype=real_dtype))
    idx = jnp.arange(n_g, dtype=real_dtype)
    sentinel = jnp.asarray(-2.0, dtype=real_dtype) * bound * (
        jnp.asarray(1.0, dtype=real_dtype) + idx / jnp.asarray(float(n_g), dtype=real_dtype)
    )
    dead_rc = dead[..., :, None] | dead[..., None, :]
    eye_mask = (
        jax.lax.broadcasted_iota(jnp.int32, (n_g, n_g), 0)
        == jax.lax.broadcasted_iota(jnp.int32, (n_g, n_g), 1)
    )
    dead_diag = dead[..., :, None] & eye_mask
    cleaned = jnp.where(dead_rc, jnp.zeros((), dtype=g_in.dtype), g_in)
    g_safe = jnp.where(dead_diag, sentinel[..., :, None].astype(g_in.dtype), cleaned)
    lam_s, u_s = eigh_local(g_safe)
    lam_s = jnp.where(
        has_dead & (lam_s < jnp.asarray(-1.5, dtype=real_dtype) * bound),
        jnp.zeros((), dtype=lam_s.dtype),
        lam_s,
    )
    return lam_s, u_s


def _block_qr_row_block(W_blk, mesh: Mesh | None = None):
    """2-pass CholQR2 for row-block ``W_blk (p, *vec_shape)`` with exact SVQB fallback.

    Computes ``(Q_blk, R)`` with ``Q_blk`` orthonormal on ``vec_axes`` and
    ``W_blk = R^T Q_blk`` (equivalently ``A = Q_col R`` for ``A = W_blk^T``).
    Column-equilibrates active columns so multi-RHS blocks whose residuals
    converge at different rates stay on the fast Cholesky-QR path with zero
    ``eigh_local`` calls and zero all-gather on sharded ``W_blk``.  Falls back
    cleanly inside ``lax.cond`` to null-safe 2-pass SVQB (``eigh_local``) on
    rank-deficient, zero, or ill-conditioned lucky breakdowns.  When ``mesh``
    is a concrete multi-device :class:`Mesh`, both the ``ok2`` branch guard and
    SVQB eigenpairs are rank-agreed across ``mesh.axis_names``.
    """
    _mesh = mesh if isinstance(mesh, Mesh) else None
    if _mesh is None:
        _sh = getattr(W_blk, "sharding", None)
        if _sh is None:
            _sh = getattr(getattr(W_blk, "aval", None), "sharding", None)
        _cand = getattr(_sh, "mesh", None)
        if isinstance(_cand, Mesh):
            _mesh = _cand
    _multi_rank = _mesh is not None and int(_mesh.size) > 1
    p = int(W_blk.shape[0])
    vec_axes = tuple(range(1, W_blk.ndim))
    real_dtype = jnp.finfo(W_blk.dtype).dtype
    zero = jnp.asarray(0.0, dtype=real_dtype)
    eps_f = float(jnp.finfo(real_dtype).eps)
    eps = jnp.asarray(eps_f, dtype=real_dtype)
    tol1_f = min(0.25, max(1.0e-6, 10.0 * math.sqrt(max(p, 1) * eps_f)))
    tol1 = jnp.asarray(tol1_f, dtype=real_dtype)
    tiny_norm = jnp.asarray(
        math.sqrt(float(jnp.finfo(real_dtype).tiny)) * 100.0,
        dtype=real_dtype,
    )
    eye_p = jnp.eye(p, dtype=W_blk.dtype)

    # Column equilibration for multi-RHS blocks spanning wide residual norms.
    d_sq = jnp.sum(
        W_blk.real * W_blk.real + W_blk.imag * W_blk.imag, axis=vec_axes,
    ).astype(real_dtype) if jnp.iscomplexobj(W_blk) else jnp.sum(
        W_blk * W_blk, axis=vec_axes,
    ).astype(real_dtype)
    d_col = jnp.sqrt(jnp.maximum(d_sq, zero))
    d_max = jnp.max(d_col)
    col_cut = jnp.maximum(jnp.asarray(100.0 * eps_f, dtype=real_dtype) * d_max, tiny_norm)
    col_active = d_col > col_cut
    all_cols_active = jnp.all(col_active)
    inv_d = jnp.where(
        col_active,
        jnp.asarray(1.0, dtype=real_dtype) / jnp.where(col_active, d_col, jnp.asarray(1.0, dtype=real_dtype)),
        zero,
    )

    if not _multi_rank:
        from distrib_la import batched_chol_qr2

        bcast_d = (slice(None),) + (None,) * len(vec_axes)
        y_col = (W_blk * inv_d[bcast_d]).reshape(p, -1).T
        q_col, r_y, ok_chol = batched_chol_qr2(
            y_col, rcond=tol1_f, return_r=True, return_ok=True, fallback_qr=False,
        )
        ok2 = all_cols_active & ok_chol
        q2 = q_col.T.reshape(W_blk.shape)
        r_fast = (r_y * d_col[None, :]).astype(W_blk.dtype)
    else:
        # Sharded multi-device path: keep all vector contractions in tensordot so
        # W_blk is never reshaped/gathered onto one rank before Gram reduction.
        g_raw = jnp.tensordot(jnp.conj(W_blk), W_blk, axes=(vec_axes, vec_axes))
        g_raw = 0.5 * (g_raw + jnp.conj(g_raw.T))
        g1 = (inv_d[:, None] * g_raw) * inv_d[None, :]
        g1 = 0.5 * (g1 + jnp.conj(g1.T))
        l1 = jnp.linalg.cholesky(g1)
        d1 = jnp.real(jnp.diag(l1)).astype(real_dtype)
        d1_max = jnp.max(d1)
        d1_min = jnp.min(d1)
        ok1 = (
            all_cols_active
            & jnp.all(jnp.isfinite(l1))
            & (d1_max > zero)
            & (d1_min > tol1 * d1_max)
        )
        from distrib_la import tri_solve_local

        l1_safe = jnp.where(ok1, l1, eye_p)
        inv_l1_conj = tri_solve_local(
            jnp.conj(l1_safe), eye_p, transpose=False, conjugate=False,
        )
        t1 = (inv_l1_conj * inv_d[None, :]).astype(W_blk.dtype)
        q1 = jnp.tensordot(t1, W_blk, axes=(1, 0))

        # Pass 2: G2 = Q1_col^H Q1_col = L2 L2^H, Q2 = (L2^*)^{-1} Q1, R = L2^H L1^H D.
        g2 = jnp.tensordot(jnp.conj(q1), q1, axes=(vec_axes, vec_axes))
        g2 = 0.5 * (g2 + jnp.conj(g2.T))
        l2 = jnp.linalg.cholesky(g2)
        d2 = jnp.real(jnp.diag(l2)).astype(real_dtype)
        d2_min = jnp.min(d2)
        ortho_defect = jnp.max(jnp.abs(g2 - eye_p)).astype(real_dtype)
        ok2 = (
            ok1
            & jnp.all(jnp.isfinite(l2))
            & (d2_min > jnp.asarray(0.5, dtype=real_dtype))
            & (ortho_defect < jnp.asarray(1.0e-2, dtype=real_dtype))
        )
        l2_safe = jnp.where(ok2, l2, eye_p)
        inv_l2_conj = tri_solve_local(
            jnp.conj(l2_safe), eye_p, transpose=False, conjugate=False,
        )
        q2 = jnp.tensordot(inv_l2_conj.astype(W_blk.dtype), q1, axes=(1, 0))
        r_fast = (
            jnp.matmul(jnp.conj(l2_safe.T), jnp.conj(l1_safe.T))
            * d_col[None, :]
        ).astype(W_blk.dtype)

    def _svqb_once(w_in):
        g = jnp.tensordot(jnp.conj(w_in), w_in, axes=(vec_axes, vec_axes))
        g = 0.5 * (g + jnp.conj(g.T))
        lam, u = _eigh_local_psd_deflated(g)
        if _multi_rank:
            lam, u = _r0_broadcast_pair_fn(_mesh)(lam, u)
        lam_r = jnp.real(lam).astype(real_dtype)
        lam_max = jnp.max(lam_r)
        tol_r = jnp.asarray(max(p, 1), dtype=real_dtype) * eps * jnp.maximum(lam_max, zero)
        keep = lam_r > tol_r
        safe_lam = jnp.where(keep, lam_r, jnp.asarray(1.0, dtype=real_dtype))
        inv_sqrt = jnp.where(keep, jnp.asarray(1.0, dtype=real_dtype) / jnp.sqrt(safe_lam), zero)
        sqrt_lam = jnp.where(keep, jnp.sqrt(jnp.where(keep, lam_r, zero)), zero)
        tr = (u * inv_sqrt[None, :]).astype(W_blk.dtype)
        r_f = (sqrt_lam[:, None] * jnp.conj(u.T)).astype(W_blk.dtype)
        q_blk = jnp.tensordot(tr, w_in, axes=(0, 0))
        return q_blk, r_f

    def _svqb_fallback(_):
        qa, ra = _svqb_once(W_blk)
        qb, rb = _svqb_once(qa)
        return qb, rb @ ra

    # Cross-rank consensus when W_blk lives on a concrete multi-device mesh
    # so 1-ULP potrf differences on ROCm/CUDA can never split ranks into _svqb_fallback.
    if _multi_rank:
        from distrib_la import all_ranks_agree
        ok2 = all_ranks_agree(ok2, _mesh)

    return jax.lax.cond(ok2, lambda _: (q2, r_fast), _svqb_fallback, None)


_GMRES_ORTHO_PLAN_CACHE: dict = {}


def _resolve_gmres_ortho_plan(
    m_rows: int, p: int, b, rhs_axis: int, mesh: Mesh | None,
):
    """Resolve and cache ``distrib_la.plan_orthogonalization`` for concrete complex128 GMRES."""
    if (
        isinstance(b, jax.core.Tracer)
        or b.ndim < 2
        or b.dtype != jnp.complex128
        or not jax.config.x64_enabled
        or int(m_rows) < 1
        or int(p) < 1
    ):
        return None, None
    vec_sh = None
    sh = getattr(b, "sharding", None)
    if isinstance(sh, NamedSharding):
        m_sh = sh.mesh
        if int(m_sh.size) > 1:
            spec_b = tuple(sh.spec) + (None,) * (b.ndim - len(sh.spec))
            rhs_ax = int(rhs_axis) % b.ndim
            p_spec = (spec_b[rhs_ax],) + spec_b[:rhs_ax] + spec_b[rhs_ax + 1:]
            if p_spec[0] is not None:
                return None, None
            used = {
                ax for item in p_spec[1:] if item is not None
                for ax in (item if isinstance(item, tuple) else (item,))
            }
            required = {ax for ax, sz in m_sh.shape.items() if sz > 1}
            if not required.issubset(used):
                return None, None
            vec_sh = NamedSharding(m_sh, P(*p_spec))
    elif isinstance(mesh, Mesh) and int(mesh.size) > 1:
        return None, None

    from distrib_la import mesh_key, plan_orthogonalization

    sh_key = (
        None if vec_sh is None
        else (mesh_key(vec_sh.mesh), tuple(vec_sh.spec))
    )
    cache_key = (int(m_rows), int(p), sh_key)
    ortho_fn = _GMRES_ORTHO_PLAN_CACHE.get(cache_key)
    if ortho_fn is None:
        try:
            ortho_fn = plan_orthogonalization(
                capacity=int(m_rows),
                max_block_size=int(p),
                vector_sharding=vec_sh,
            )
            _GMRES_ORTHO_PLAN_CACHE[cache_key] = ortho_fn
        except (ValueError, RuntimeError, TypeError) as exc:
            if "GATE " in str(exc):
                raise
            return None, None
    return ortho_fn, vec_sh


@partial(
    jax.jit,
    static_argnames=(
        "matvec", "max_iter", "rhs_axis", "resid_relative_to",
        "mesh", "ortho_fn", "ortho_sharding",
    ),
)
def _gmres_solve_block_jit(matvec, b, diag_h, z, operands, max_iter, tol, *,
                           rhs_axis: int = 0, x0=None,
                           resid_relative_to: str = "b", deflation=None,
                           mesh: Mesh | None = None,
                           ortho_fn=None, ortho_sharding=None):
    if resid_relative_to not in ("b", "r0"):
        raise ValueError(
            f"resid_relative_to must be 'b' or 'r0', got {resid_relative_to!r}")
    max_iter = int(max_iter)
    rhs_axis = int(rhs_axis) % b.ndim
    p = int(b.shape[rhs_axis])
    if p < 1:
        raise ValueError(f"gmres_solve_block requires rhs width >= 1, got {p}")

    one = jnp.asarray(1.0, dtype=b.dtype)
    m_inv = one / (z - diag_h)
    if m_inv.ndim == b.ndim - 1:
        m_inv = jnp.expand_dims(m_inv, axis=rhs_axis)

    x0_orig = m_inv * b if x0 is None else x0.astype(b.dtype)
    r0_orig = b - _apply_shifted_matvec(matvec, x0_orig, z, operands).astype(b.dtype)

    # Move the RHS axis to axis 0 internally: (p, *vec_shape)
    B_p = jnp.moveaxis(b, rhs_axis, 0)
    X0_p = jnp.moveaxis(x0_orig, rhs_axis, 0)
    R0_p = jnp.moveaxis(r0_orig, rhs_axis, 0)
    m_inv_p = jnp.moveaxis(m_inv, rhs_axis, 0)
    vec_shape = B_p.shape[1:]
    vec_axes = tuple(range(1, 1 + len(vec_shape)))
    k_vec_axes = tuple(range(2, 2 + len(vec_shape)))
    real_dtype = jnp.finfo(b.dtype).dtype
    zero = jnp.asarray(0.0, dtype=real_dtype)

    def _col_norms(arr):
        return jnp.sqrt(jnp.sum(jnp.abs(arr) ** 2, axis=vec_axes)).astype(real_dtype)

    def _block_qr(W_blk):
        return _block_qr_row_block(W_blk, mesh=mesh)

    def _apply_deflation_blk(V_blk):
        if deflation is None:
            return V_blk
        U_d, C_d = deflation
        # U_d has shape (r, *orig_shape) with a singleton on rhs_axis.
        U_p = jnp.moveaxis(U_d, 1 + rhs_axis, 1)[:, 0]  # (r, *vec_shape)
        u_axes = tuple(range(1, 1 + len(vec_shape)))
        c_d = jnp.tensordot(jnp.conj(U_p), V_blk, axes=(u_axes, vec_axes))  # (r, p)
        corr = jnp.tensordot((C_d @ c_d).T, U_p, axes=(1, 0)).astype(V_blk.dtype)
        return V_blk + corr

    den = _col_norms(B_p if resid_relative_to == "b" else R0_p)
    V0, R0_fac = _block_qr(R0_p)

    if max_iter == 0:
        return x0_orig, jnp.int32(0)

    cap = max_iter + 1
    m_rows = cap * p
    m_cols = max_iter * p
    V = jnp.zeros((cap, p) + vec_shape, dtype=b.dtype).at[0].set(V0)
    Z = jnp.zeros((max_iter, p) + vec_shape, dtype=b.dtype)
    H = jnp.zeros((m_rows, m_cols), dtype=b.dtype)
    R_mat = jnp.zeros((m_rows, m_cols), dtype=b.dtype)
    G_rhs = jnp.zeros((m_rows, p), dtype=b.dtype).at[:p, :].set(R0_fac)
    G_rot = G_rhs
    Q_mat = jnp.eye(m_rows, dtype=b.dtype)

    def _prefix_buckets(limit):
        out, bw = [], min(8, limit)
        while bw < limit:
            out.append(bw)
            bw *= 2
        out.append(limit)
        return tuple(out)

    v_buckets = _prefix_buckets(cap)
    z_buckets = _prefix_buckets(max_iter)

    def _cgs2_branch(bsize):
        def _run(args):
            W_in, V_in = args
            Vs = V_in[:bsize]  # (bsize, p, *vec_shape)
            h1 = jnp.tensordot(jnp.conj(Vs), W_in, axes=(k_vec_axes, vec_axes))  # (bsize, p, p)
            w1 = W_in - jnp.tensordot(h1, Vs, axes=((0, 1), (0, 1))).transpose(
                (0,) + tuple(range(1, 1 + len(vec_shape))))
            h2 = jnp.tensordot(jnp.conj(Vs), w1, axes=(k_vec_axes, vec_axes))
            w2 = w1 - jnp.tensordot(h2, Vs, axes=((0, 1), (0, 1))).transpose(
                (0,) + tuple(range(1, 1 + len(vec_shape))))
            h_tot = (h1 + h2).reshape(bsize * p, p)
            return w2, jnp.pad(h_tot, ((0, m_rows - bsize * p), (0, 0)))
        return _run

    def _proj_h_branch(bsize):
        def _run(args):
            delta_in, V_in = args
            Vs = V_in[:bsize]  # (bsize, p, *vec_shape)
            h_tot = jnp.tensordot(
                jnp.conj(Vs), delta_in, axes=(k_vec_axes, vec_axes),
            ).reshape(bsize * p, p)
            return jnp.pad(h_tot, ((0, m_rows - bsize * p), (0, 0)))
        return _run

    cgs2_branches = tuple(_cgs2_branch(bs) for bs in v_buckets)
    proj_h_branches = tuple(_proj_h_branch(bs) for bs in v_buckets)

    def cond(state):
        k, rel, *_ = state
        return jnp.logical_and(k < max_iter, rel > tol)

    def body(state):
        k, rel, V, Z, H, R_mat, G_rot, Q_mat = state
        V_k = V[k]
        Z_k = m_inv_p * _apply_deflation_blk(V_k)
        Z = Z.at[k].set(Z_k)

        Z_orig = jnp.moveaxis(Z_k, 0, rhs_axis)
        W_orig = _apply_shifted_matvec(matvec, Z_orig, z, operands).astype(b.dtype)
        W_blk = jnp.moveaxis(W_orig, rhs_axis, 0)

        # Active-subspace CGS2 via distrib_la.plan_orthogonalization when planned,
        # else bucketed block CGS2 over V[:bsize].
        if ortho_fn is not None:
            V_flat = V.reshape((m_rows,) + vec_shape)
            W_in_o = W_blk
            if ortho_sharding is not None:
                V_flat = jax.lax.with_sharding_constraint(V_flat, ortho_sharding)
                W_in_o = jax.lax.with_sharding_constraint(W_in_o, ortho_sharding)
            active_rows = (k + jnp.int32(1)) * jnp.int32(p)
            W_orth = ortho_fn(V_flat, W_in_o, active_rows)
            delta_w = W_blk - W_orth
            if len(proj_h_branches) == 1:
                h_panel = proj_h_branches[0]((delta_w, V))
            else:
                bidx = sum(((k + 1) > bs).astype(jnp.int32) for bs in v_buckets[:-1])
                h_panel = jax.lax.switch(bidx, proj_h_branches, (delta_w, V))
            W_blk = W_orth
        elif len(cgs2_branches) == 1:
            W_blk, h_panel = cgs2_branches[0]((W_blk, V))
        else:
            bidx = sum(((k + 1) > bs).astype(jnp.int32) for bs in v_buckets[:-1])
            W_blk, h_panel = jax.lax.switch(bidx, cgs2_branches, (W_blk, V))

        V_next, B_k = _block_qr(W_blk)
        V = V.at[k + 1].set(V_next)
        i0 = jnp.int32(0)
        kp = k * jnp.int32(p)
        kp1 = (k + jnp.int32(1)) * jnp.int32(p)
        h_panel = jax.lax.dynamic_update_slice(h_panel, B_k, (kp1, i0))
        H = jax.lax.dynamic_update_slice(H, h_panel, (i0, kp))

        # Incremental block-QR Givens update on active leading rows.
        hrot = Q_mat @ h_panel  # (m_rows, p)
        sub_2p = jax.lax.dynamic_slice(hrot, (kp, i0), (2 * p, p))
        q_loc, r_loc = jnp.linalg.qr(sub_2p, mode="complete")
        q_loc_h = jnp.conj(q_loc.T)  # (2p, 2p)
        r_upd = jnp.concatenate([r_loc[:p, :], jnp.zeros((p, p), dtype=b.dtype)], axis=0)
        hrot = jax.lax.dynamic_update_slice(hrot, r_upd, (kp, i0))
        R_mat = jax.lax.dynamic_update_slice(R_mat, hrot, (i0, kp))

        Q_slice = jax.lax.dynamic_slice(Q_mat, (kp, i0), (2 * p, m_rows))
        Q_mat = jax.lax.dynamic_update_slice(Q_mat, q_loc_h @ Q_slice, (kp, i0))
        G_slice = jax.lax.dynamic_slice(G_rot, (kp, i0), (2 * p, p))
        G_rot = jax.lax.dynamic_update_slice(G_rot, q_loc_h @ G_slice, (kp, i0))

        rem_slice = jax.lax.dynamic_slice(G_rot, (kp1, i0), (p, p))
        resids = jnp.linalg.norm(rem_slice, axis=0).astype(real_dtype)
        col_rel = jnp.where(den == zero, zero, resids / jnp.where(den == zero, jnp.asarray(1.0, dtype=real_dtype), den))
        rel = jnp.max(col_rel)
        return k + jnp.int32(1), rel, V, Z, H, R_mat, G_rot, Q_mat

    rel0 = jnp.asarray(jnp.inf, dtype=real_dtype)
    init = (jnp.int32(0), rel0, V, Z, H, R_mat, G_rot, Q_mat)
    k_final, _, V, Z, H, R_mat, G_rot, Q_mat = jax.lax.while_loop(cond, body, init)

    active_cols = k_final * jnp.int32(p)

    def _tri_branch(bsize):
        dim_b = bsize * p
        def _solve(args):
            R_in, Gr_in, ac = args
            act = jnp.arange(dim_b) < ac
            R_sub = jnp.where(act[:, None] & act[None, :],
                              R_in[:dim_b, :dim_b], jnp.eye(dim_b, dtype=b.dtype))
            rhs_sub = jnp.where(act[:, None], Gr_in[:dim_b, :], jnp.asarray(0.0, dtype=b.dtype))
            Y_sub = jax.scipy.linalg.solve_triangular(R_sub, rhs_sub, lower=False)
            return jnp.pad(Y_sub, ((0, m_cols - dim_b), (0, 0)))
        return _solve

    def _lstsq_branch(bsize):
        dim_r = (bsize + 1) * p
        dim_c = bsize * p
        def _solve(args):
            H_in, G_in = args
            Y_sub = lstsq_local(H_in[:dim_r, :dim_c], G_in[:dim_r, :], rcond=None)[0]
            return jnp.pad(Y_sub, ((0, m_cols - dim_c), (0, 0)))
        return _solve

    def _comb_branch(bsize):
        def _comb(args):
            Y_in, Z_in = args
            Y_b = Y_in[:bsize * p].reshape(bsize, p, p)
            return jnp.tensordot(Y_b, Z_in[:bsize], axes=((0, 1), (0, 1)))
        return _comb

    tri_branches = tuple(_tri_branch(bs) for bs in z_buckets)
    lstsq_branches = tuple(_lstsq_branch(bs) for bs in z_buckets)
    comb_branches = tuple(_comb_branch(bs) for bs in z_buckets)
    z_bidx = (jnp.int32(0) if len(z_buckets) == 1
              else sum((k_final > bs).astype(jnp.int32) for bs in z_buckets[:-1]))

    diag_R = jnp.abs(jnp.diag(R_mat[:m_cols, :m_cols]))
    act_c = jnp.arange(m_cols) < active_cols
    max_d = jnp.max(jnp.where(act_c, diag_R, zero))
    min_d = jnp.min(jnp.where(act_c, diag_R, jnp.asarray(jnp.inf, dtype=real_dtype)))
    is_zero = (active_cols == 0) | (max_d == zero)
    well_cond = (~is_zero) & (min_d > jnp.asarray(1e-13, dtype=real_dtype) * max_d)

    def _solve_tri_Y(args):
        R_in, Gr_in, _H_in, _G_in, ac = args
        if len(tri_branches) == 1:
            return tri_branches[0]((R_in, Gr_in, ac))
        return jax.lax.switch(z_bidx, tri_branches, (R_in, Gr_in, ac))

    def _solve_fb_Y(args):
        _R_in, _Gr_in, H_in, G_in, _ac = args
        def _run_ls(op):
            if len(lstsq_branches) == 1:
                return lstsq_branches[0](op)
            return jax.lax.switch(z_bidx, lstsq_branches, op)
        return jax.lax.cond(
            is_zero,
            lambda _: jnp.zeros((m_cols, p), dtype=b.dtype),
            _run_ls,
            (H_in, G_in),
        )

    Y = jax.lax.cond(well_cond, _solve_tri_Y, _solve_fb_Y,
                     (R_mat, G_rot, H, G_rhs, active_cols))

    if len(comb_branches) == 1:
        dX_p = comb_branches[0]((Y, Z))
    else:
        dX_p = jax.lax.switch(z_bidx, comb_branches, (Y, Z))
    X_p = X0_p + dX_p
    return jnp.moveaxis(X_p, 0, rhs_axis), k_final


def gmres_solve_block(matvec, b, diag_h, z, operands, max_iter, tol, *,
                      rhs_axis: int = 0, x0=None,
                      resid_relative_to: str = "b", deflation=None,
                      mesh: Mesh | None = None):
    """Right-preconditioned Block-GMRES solving ``p`` right-hand sides together.

    Parameters
    ----------
    matvec : callable
        Operator applying ``H x`` to an array with ``b.shape`` (width ``p`` on
        ``rhs_axis``), so one matvec amortizes ``W_R``/``psi`` reads across all
        ``p`` right-hand sides simultaneously.
    b : jax.Array
        Right-hand-side block with ``p = b.shape[rhs_axis]`` columns.
    diag_h : jax.Array
        Diagonal of ``H`` (broadcastable to ``b``).
    z : complex scalar
        Complex shift of ``(z I - H) X = B``.
    operands : tuple
        Runtime matvec operands.
    max_iter : int
        Maximum block-Arnoldi iterations (total Krylov dimension ``<= max_iter * p``).
    tol : float or traced scalar
        Exit once every nonzero column satisfies ``||r_j|| <= tol * den_j``.
    rhs_axis : int, default 0
        Axis of ``b`` indexing the ``p`` right-hand sides (e.g. ``0`` for TDA
        ``(p, c, v, k)``, ``1`` for full-BSE ``(2, p, c, v, k)``).
    x0 : jax.Array, optional
        Initial guess (same shape as ``b``); ``None`` uses ``(z - diag_h)^{-1} b``.
    resid_relative_to : {'b', 'r0'}
        Stopping-rule denominator per column.
    deflation : tuple, optional
        ``(U, C)`` spectral deflation applied per column inside the right
        preconditioner.
    mesh : jax.sharding.Mesh, optional
        Concrete process mesh for cross-rank block-QR consensus and SVQB
        eigenvector broadcast.  Extracted from ``b.sharding.mesh`` (or
        ``diag_h.sharding.mesh``) before entering the jitted kernel when omitted.

    Returns
    -------
    x : jax.Array
        Solution block with the same shape and dtype as ``b``.
    k_final : jax.Array (int32 scalar)
        Number of block-Arnoldi iterations taken.
    """
    if not isinstance(mesh, Mesh):
        _cand = getattr(getattr(b, "sharding", None), "mesh", None)
        if not isinstance(_cand, Mesh):
            _cand = getattr(getattr(diag_h, "sharding", None), "mesh", None)
        mesh = _cand if isinstance(_cand, Mesh) else None
    max_it_i = int(max_iter)
    p_blk = int(b.shape[int(rhs_axis) % b.ndim]) if b.ndim >= 1 else 0
    ortho_fn, ortho_sh = (
        _resolve_gmres_ortho_plan((max_it_i + 1) * p_blk, p_blk, b, rhs_axis, mesh)
        if max_it_i >= 1 else (None, None)
    )
    return _gmres_solve_block_jit(
        matvec, b, diag_h, z, operands, max_iter, tol,
        rhs_axis=rhs_axis, x0=x0, resid_relative_to=resid_relative_to,
        deflation=deflation, mesh=mesh,
        ortho_fn=ortho_fn, ortho_sharding=ortho_sh,
    )

