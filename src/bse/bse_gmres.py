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

from functools import lru_cache
import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from distrib_la import eigh_local, lstsq_hessenberg_local, lstsq_local
from .bse_ring_comm import make_bse_shardings
from .bse_head import head_shifted_eps_c
from .bse_preconditioner import compute_pair_amplitude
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
                        except Exception:
                            pass
            return data
        densify = make_w_densifier(
            mesh_xy, make_bse_shardings(mesh_xy).W.spec,
            tuple(int(s) for s in W_q.shape[-3:]), output="R")
        data["W_R"] = densify(W_q)
    else:
        data["W_R"] = data["W_q"]
    return data


def matvec_operands(data: dict, *, include_W: bool = True) -> tuple:
    """The 9 operand arrays the ring/stack matvec consumes after ``x``, in the
    matvec's positional order ``(psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, eps_c, eps_v,
    W_R, V_q0, M)``.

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
        data["M"],  # hoisted V-term pair amplitude (audit P3), transition layout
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
    :func:`matvec_operands` 10-tuple (runtime args, NOT a closed-over dict)."""
    return z * x - matvec(x, *operands)


@lru_cache(maxsize=16)
def _reshard_2d_psi_slice(mesh_xy: Mesh, spec: P):
    """Cached local relayout of ring ``psi`` to 2-D ``(band_axis, mu_axis)`` slice for factorized diag."""
    out_sh = NamedSharding(mesh_xy, spec)
    return jax.jit(lambda x: x, out_shardings=out_sh)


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
            data, M=data.get("M_A"), psi_c_Y_cX=None, psi_v_X_vY=None,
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

    # Prefer hoisted M when present; otherwise use factorized 2-D psi slices
    # so large W_BSE windows never materialize 4-D M(k, c, v, mu).
    M = data.get("M")
    psi_c_Y_cX = data.get("psi_c_Y_cX")
    psi_v_X_vY = data.get("psi_v_X_vY")
    if M is None and (psi_c_Y_cX is None or psi_v_X_vY is None):
        psi_c_Y = data.get("psi_c_Y")
        psi_v_X = data.get("psi_v_X")
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        v_q0 = data["V_q0"]
        if (psi_c_Y is not None and psi_v_X is not None
                and int(psi_c_Y.shape[1]) % px == 0 and int(psi_v_X.shape[1]) % py == 0
                and int(v_q0.shape[0]) % px == 0 and int(v_q0.shape[1]) % py == 0):
            psi_c_Y_cX = _reshard_2d_psi_slice(mesh_xy, P(None, "x", None, "y"))(psi_c_Y)
            psi_v_X_vY = _reshard_2d_psi_slice(mesh_xy, P(None, "y", None, "x"))(psi_v_X)
        else:
            M = compute_pair_amplitude(data["psi_c_X"], data["psi_v_X"])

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
        W_q0, M, data["V_q0"], nk,
        sharding=tda_sharding, complex_out=True, memo=False,
        exchange_channel=exchange_channel,
        psi_c_Y_cX=psi_c_Y_cX, psi_v_X_vY=psi_v_X_vY,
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


def apply_spectral_deflation(v: jax.Array, deflation) -> jax.Array:
    """``P v = v + U (T^{-1} - I) U^H v`` — the rank-k spectral preconditioner.

    ``deflation = (U, C)``: ``U`` is ``(k,) + v.shape``, orthonormal, spanning an
    approximate invariant subspace of the right-preconditioned operator
    ``A = (z - H) diag(z - D)^{-1}``, and ``C = T^{-1} - I`` with
    ``T = U^H A U``.  On an exact invariant subspace ``A P`` maps those
    eigenvalues to 1 and leaves the rest of the spectrum alone, so GMRES stops
    paying iterations for them.  ``P`` is a fixed preconditioner: any ``U``
    with ``T`` invertible gives the SAME solution to tolerance, and a poor
    ``U`` only costs iterations.  The coefficient ``U^H v`` is one
    ``(k,)`` all-reduce; the update is local.
    """
    U, C = deflation
    axes = tuple(range(v.ndim))
    c = jnp.tensordot(jnp.conj(U), v, axes=(tuple(a + 1 for a in axes), axes))
    return v + jnp.tensordot(C @ c, U, axes=(0, 0)).astype(v.dtype)


#: ``(id(matvec), n_arnoldi, shape, dtype) -> (matvec, jitted Arnoldi)``.
_ARNOLDI_CACHE: dict = {}


def _get_deflation_arnoldi(matvec, seed, *, n_arnoldi: int):
    """The shared cached harvest executable, exposed for compile-only pricing."""
    m = int(n_arnoldi)
    key = (id(matvec), m, tuple(seed.shape), str(seed.dtype))
    hit = _ARNOLDI_CACHE.get(key)
    if hit is None:
        axes = tuple(range(1, 1 + seed.ndim))
        seed_axes = tuple(range(seed.ndim))
        cap = m + 1
        buckets, bw = [], min(8, cap)
        while bw < cap:
            buckets.append(bw)
            bw *= 2
        buckets.append(cap)
        buckets = tuple(buckets)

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
                w = _apply_shifted_matvec(matvec, m_inv * V[k], z_, ops_)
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

        hit = (matvec, _arnoldi)
        _ARNOLDI_CACHE[key] = hit
    return hit[1]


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


DEFAULT_GMRES_RESTART = 48


@jax.jit(static_argnames=("matvec", "max_iter", "resid_relative_to", "rhs_axis",
                          "m_restart", "independent_batch_axis"))
def _gmres_solve_core(matvec, b, diag_h, z, operands, max_iter, tol, *,
                      x0=None, resid_relative_to: str = "b", deflation=None,
                      rhs_axis: int | None = None,
                      m_restart: int | None = None,
                      independent_batch_axis: int | None = None):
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
    """
    if rhs_axis is not None:
        return gmres_solve_block(
            matvec, b, diag_h, z, operands, max_iter, tol,
            rhs_axis=rhs_axis, x0=x0, resid_relative_to=resid_relative_to,
            deflation=deflation)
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

    if is_batched:
        z_arr = jnp.asarray(z, dtype=b.dtype)
        z_vec = jnp.broadcast_to(z_arr, (B,)) if z_arr.ndim == 0 else z_arr
        z_bc_shape = tuple(B if ax == ba else 1 for ax in range(b.ndim))
        z_bc = z_vec.reshape(z_bc_shape)
        diag_b = jnp.expand_dims(diag_h, axis=ba) if diag_h.ndim == b.ndim - 1 else diag_h
        m_inv_orig = jnp.broadcast_to(one / (z_bc - diag_b), b.shape)
    else:
        z_bc = jnp.asarray(z, dtype=b.dtype)
        m_inv_orig = one / (z_bc - diag_h)
        if m_inv_orig.ndim == b.ndim - 1:
            m_inv_orig = m_inv_orig[None, ...]

    def _to_b0(arr):
        return jnp.moveaxis(arr, ba, 0) if is_batched else arr[None]

    def _from_b0(arr):
        return jnp.moveaxis(arr, 0, ba) if is_batched else arr[0]

    def _shifted_apply_orig(x_orig):
        return (z_bc * x_orig - matvec(x_orig, *operands)).astype(b.dtype)

    b_b0 = _to_b0(b)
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
        # z-independent two-level deflation: (U_q, W_q, T_q, S_q)
        # A_z U_q = z U_q - W_q =: C_z; G_z = C_z^H C_z = |z|^2 I - z^* T_q - z T_q^H + S_q (HPD).
        U_q, W_q, T_q, S_q = deflation
        U_p = (jnp.squeeze(U_q, axis=1 + ba)
               if (is_batched and U_q.ndim == b.ndim + 1) else U_q)
        W_p = (jnp.squeeze(W_q, axis=1 + ba)
               if (is_batched and W_q.ndim == b.ndim + 1) else W_q)
        z_1d = z_vec if is_batched else z_bc.reshape((1,))
        u_dot = jnp.einsum(f"r{dims},b{dims}->rb", jnp.conj(U_p), v_b0)  # (r, B)
        w_dot = jnp.einsum(f"r{dims},b{dims}->rb", jnp.conj(W_p), v_b0)  # (r, B)
        # rhs_proj[r, b] = (z_b^* U_p^H - W_p^H) v_b
        rhs_proj = jnp.conj(z_1d)[None, :] * u_dot - w_dot               # (r, B)

        def _solve_gram_one(z_s, rhs_s):
            r_dim = int(T_q.shape[0])
            Gz = ((jnp.abs(z_s) ** 2) * jnp.eye(r_dim, dtype=b.dtype)
                  - jnp.conj(z_s) * T_q - z_s * jnp.conj(T_q.T) + S_q)
            Gz = 0.5 * (Gz + jnp.conj(Gz.T))
            # Tiny diagonal ridge guards against exact pole coincidence without altering solution.
            scale = jnp.maximum(jnp.max(jnp.abs(jnp.diag(Gz))), one_r)
            Gz = Gz + (jnp.asarray(1e-14, dtype=real_dtype) * scale) * jnp.eye(r_dim, dtype=b.dtype)
            return jnp.linalg.solve(Gz, rhs_s)

        alpha = jax.vmap(_solve_gram_one, in_axes=(0, 1), out_axes=1)(z_1d, rhs_proj)  # (r, B)
        u_alpha = jnp.einsum(f"rb,r{dims}->b{dims}", alpha, U_p).astype(v_b0.dtype)
        w_alpha = jnp.einsum(f"rb,r{dims}->b{dims}", alpha, W_p).astype(v_b0.dtype)
        # v_perp = v - (z U - W) alpha = v - z u_alpha + w_alpha
        v_perp = v_b0 - z_1d.reshape(b_bc_shape) * u_alpha + w_alpha
        return u_alpha + m_inv_b0 * v_perp

    if x0 is None:
        x_b0 = jnp.zeros_like(b_b0)
        r_b0 = b_b0
    else:
        x_init_orig = x0.astype(b.dtype)
        x_b0 = _to_b0(x_init_orig)
        r_b0 = _to_b0(b - _shifted_apply_orig(x_init_orig))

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

    def _tri_one(R_in, gr_in, H_in, g_in, kf):
        def _tri_branch(bsize):
            def _solve(args):
                r_m, g_v, k_i = args
                act = jnp.arange(bsize) < k_i
                r_sub = jnp.where(act[:, None] & act[None, :],
                                  r_m[:bsize, :bsize], jnp.eye(bsize, dtype=b.dtype))
                rhs_sub = jnp.where(act, g_v[:bsize], jnp.asarray(0.0, dtype=b.dtype))
                y_sub = jax.scipy.linalg.solve_triangular(r_sub, rhs_sub, lower=False)
                return jnp.pad(y_sub, (0, m - bsize))
            return _solve

        tri_branches = tuple(_tri_branch(bs) for bs in z_buckets)
        z_bidx = (jnp.int32(0) if len(z_buckets) == 1
                  else sum((kf > bs).astype(jnp.int32) for bs in z_buckets[:-1]))
        diag_R = jnp.abs(jnp.diag(R_in[:m, :m])).astype(real_dtype)
        act_full = jnp.arange(m) < kf
        max_d = jnp.max(jnp.where(act_full, diag_R, zero))
        min_d = jnp.min(jnp.where(act_full, diag_R, jnp.asarray(jnp.inf, dtype=real_dtype)))
        is_zero = (kf == 0) | (max_d == zero)
        well_cond = (~is_zero) & (min_d > jnp.asarray(1e-13, dtype=real_dtype) * max_d)

        def _fast(op):
            r_m, g_v, _h_m, _g0, k_i = op
            if len(tri_branches) == 1:
                return tri_branches[0]((r_m, g_v, k_i))
            return jax.lax.switch(z_bidx, tri_branches, (r_m, g_v, k_i))

        def _fb(op):
            _r_m, _g_v, h_m, g0, k_i = op
            return jax.lax.cond(
                is_zero,
                lambda _: jnp.zeros((m,), dtype=b.dtype),
                lambda arg: lstsq_hessenberg_local(arg[0], arg[1], arg[2]),
                (h_m, g0, k_i),
            )

        y_col = jax.lax.cond(well_cond, _fast, _fb, (R_in, gr_in, H_in, g_in, kf))
        return jnp.where(act_full, y_col, jnp.asarray(0.0, dtype=b.dtype))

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
            # 0.5x inner Givens margin guards true-residual gates against
            # finite-precision drift between projected Givens and ||b - A x||.
            iact_new = iact & (rel_est > jnp.asarray(0.5, dtype=real_dtype) * tol) & (h_next > zero)
            return k + jnp.int32(1), iact_new, k_col_new, V_, H_, R_, g_rot_, Q_

        k_inner, iact_end, k_col, V, H, R, g_rot, Q = jax.lax.while_loop(
            _inner_cond, _inner_body,
            (jnp.int32(0), inner_act0, k_col0, V, H, R, g_rot, Q),
        )

        y_all = jax.vmap(_tri_one, in_axes=(0, 0, 0, 0, 0))(R, g_rot, H, g, k_col)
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


@jax.jit(static_argnames=("matvec", "max_iter", "rhs_axis", "resid_relative_to"))
def gmres_solve_block(matvec, b, diag_h, z, operands, max_iter, tol, *,
                      rhs_axis: int = 0, x0=None,
                      resid_relative_to: str = "b", deflation=None):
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

    Returns
    -------
    x : jax.Array
        Solution block with the same shape and dtype as ``b``.
    k_final : jax.Array (int32 scalar)
        Number of block-Arnoldi iterations taken.
    """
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
    eps = jnp.asarray(jnp.finfo(real_dtype).eps, dtype=real_dtype)

    def _col_norms(arr):
        return jnp.sqrt(jnp.sum(jnp.abs(arr) ** 2, axis=vec_axes)).astype(real_dtype)

    def _block_qr_once(W_blk):
        G = jnp.tensordot(jnp.conj(W_blk), W_blk, axes=(vec_axes, vec_axes))
        G = 0.5 * (G + jnp.conj(G.T))
        lam, U = eigh_local(G)
        lam_r = jnp.real(lam).astype(real_dtype)
        lam_max = jnp.max(lam_r)
        tol_r = jnp.asarray(max(p, 1), dtype=real_dtype) * eps * jnp.maximum(lam_max, zero)
        keep = lam_r > tol_r
        safe_lam = jnp.where(keep, lam_r, jnp.asarray(1.0, dtype=real_dtype))
        inv_sqrt = jnp.where(keep, jnp.asarray(1.0, dtype=real_dtype) / jnp.sqrt(safe_lam), zero)
        sqrt_lam = jnp.where(keep, jnp.sqrt(jnp.where(keep, lam_r, zero)), zero)
        Tr = (U * inv_sqrt[None, :]).astype(b.dtype)
        R_f = (sqrt_lam[:, None] * jnp.conj(U.T)).astype(b.dtype)
        Q_blk = jnp.tensordot(Tr, W_blk, axes=(0, 0))
        return Q_blk, R_f

    def _block_qr(W_blk):
        Q1, R1 = _block_qr_once(W_blk)
        Q2, R2 = _block_qr_once(Q1)
        return Q2, R2 @ R1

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

    cgs2_branches = tuple(_cgs2_branch(bs) for bs in v_buckets)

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

        # Active-prefix block CGS2 over V[:bsize].
        if len(cgs2_branches) == 1:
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

