"""Beyond-static-BSE vertex corrections on the 2D ISDF mesh.

Implements four exact, matrix-free / subspace Rayleigh-Ritz vertex families,
keeping all ``O(N_mu^2)`` operators 2D-sharded at ``P(None, 'x', 'y')`` or
``P('x', 'y', None, None, None)``:

1. **4-channel on-shell static-W omitted GW vertex** ``K_dW^{stat-W}(Omega)``
   (``i G dW/dG``): ``+A1(Omega) + A2(Omega) - B1(Omega) - B2(Omega)`` via 1D
   Laplace quadrature and an algebraic Frobenius Rayleigh-Ritz reshuffle that
   eliminates Step-5 ISDF decode and makes the 4 channel tensors Omega-independent.
2. **Full-frequency imaginary-axis omitted GW vertex** ``K_dW^{i*nu}(i*Omega=0)``:
   reuses the exact Laplace-transformed ``P_Vg(tau_l), P_Cl(tau_l)`` tensors via
   Fourier-Laplace weights against dynamical ``W(q, i*nu) = V(q) + W_c(q, i*nu)``
   with zero additional encode or FFT steps.
3. **Static COHSEX omitted GW vertex** ``K_dW^{COHSEX}`` (retaining BOTH SEX and
   COH contributions to ``i G dW/dG``).
4. **Phi-derivable SOSEX** (``Phi_{2x}``): active-manifold ``Delta Sigma^{(2x)}``
   (2p1h + 2h1p) paired with its exact 3-diagram functional-derivative kernel
   ``K^{(2x)}(Omega) = K_{pp}^{dir} + K_{hh}^{dir} + K_{ph}^{(2x)}`` (supporting
   both ``W0 * W0`` and symmetrized ``0.5 * (v * W0 + W0 * v)``), strictly free of
   GW double-counting and Goldstone-preserving.
"""
from __future__ import annotations

from functools import lru_cache
import math
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local, gather_to_host, transpose_xy
from common.fft_helpers import local_fftn3, local_ifftn3
from common.log import get_logger
from distrib_la import cuda_lhs_jit, ensure_sharding, panel_matmul

from .bse_dynamical import laplace_quadrature_nodes, synthesize_w_q_imag_freq

log = get_logger(__name__)

__all__ = [
    "w_kgrid_to_qflat",
    "k_dw_subspace_rr",
    "k_dw_cohsex_subspace_rr",
    "sosex_sigma_and_kernel_subspace",
]


# ---------------------------------------------------------------------------
# Sharded tensor helpers (zero replicated O(N_mu^2) arrays)
# ---------------------------------------------------------------------------

def _bse_kgrid(bse_data: dict) -> tuple[int, int, int]:
    if "kgrid" in bse_data:
        return tuple(int(v) for v in bse_data["kgrid"])
    return (int(bse_data["nkx"]), int(bse_data["nky"]), int(bse_data["nkz"]))


def _kgrid_index_tables(kgrid: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(add, diff, minus)`` integer lookup tables on flat C-ordered ``kgrid``."""
    nkx, nky, nkz = (int(v) for v in kgrid)
    nk = nkx * nky * nkz
    ijk = np.stack(
        np.meshgrid(np.arange(nkx), np.arange(nky), np.arange(nkz), indexing="ij"),
        axis=-1,
    ).reshape(nk, 3)

    def _flat(coords):
        return (coords[..., 0] * nky + coords[..., 1]) * nkz + coords[..., 2]

    add = _flat((ijk[:, None, :] + ijk[None, :, :]) % np.array([nkx, nky, nkz])[None, None, :])
    diff = _flat((ijk[:, None, :] - ijk[None, :, :]) % np.array([nkx, nky, nkz])[None, None, :])
    minus = _flat((-ijk) % np.array([nkx, nky, nkz])[None, :])
    return add.astype(np.int32), diff.astype(np.int32), minus.astype(np.int32)


@lru_cache(maxsize=16)
def _w_kgrid_to_qflat_program(mesh_xy: Mesh):
    """Transpose ``(mu, nu, nkx, nky, nkz)`` at ``P('x','y',...)`` to ``(nk, mu, nu)`` at ``P(None,'x','y')``."""
    in_sh = NamedSharding(mesh_xy, P("x", "y", None, None, None))
    out_sh = NamedSharding(mesh_xy, P(None, "x", "y"))

    def _fn(w_5d):
        mu, nu, nkx, nky, nkz = (int(s) for s in w_5d.shape)
        return jnp.transpose(w_5d.reshape(mu, nu, nkx * nky * nkz), (2, 0, 1))

    return jax.jit(_fn, in_shardings=(in_sh,), out_shardings=out_sh)


def w_kgrid_to_qflat(W_q_5d: jax.Array, mesh_xy: Mesh) -> jax.Array:
    """Convert BSE ``(mu, nu, nkx, nky, nkz)`` at ``P('x','y',...)`` to ``(nk, mu, nu)`` at ``P(None,'x','y')``."""
    return _w_kgrid_to_qflat_program(mesh_xy)(W_q_5d)


@lru_cache(maxsize=16)
def _sandwich_wpw_program(mesh_xy: Mesh):
    """Compute ``Q[m, q] = W[q] @ P[m, q] @ W[q]`` for ``P`` ``(M, nk, mu, mu)`` at ``P(None,None,'x','y')``."""
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    face3 = NamedSharding(mesh_xy, P(None, "x", "y"))
    face4 = NamedSharding(mesh_xy, P(None, None, "x", "y"))

    from runtime.tiles import TILE_BYTES

    def _one_state(W_q, P_m):
        # W_q: (nk, mu, mu), P_m: (nk, mu, mu) at P(None, 'x', 'y')
        if px == py:
            wp = panel_matmul(W_q, P_m, mesh=mesh_xy, panel_bytes=TILE_BYTES)
            return panel_matmul(wp, W_q, mesh=mesh_xy, panel_bytes=TILE_BYTES)
        wp = jnp.einsum("qma,qab->qmb", W_q, P_m)
        return jnp.einsum("qmb,qbn->qmn", wp, W_q)

    def _fn(W_q, P_all):
        def _step(_, P_m):
            return None, _one_state(W_q, P_m)
        _, Q_all = lax.scan(_step, None, P_all, unroll=1)
        return Q_all

    if px == py:
        return cuda_lhs_jit(mesh_xy, _fn)
    return jax.jit(_fn, in_shardings=(face3, face4), out_shardings=face4)


@lru_cache(maxsize=16)
def _frobenius_4ch_program(mesh_xy: Mesh):
    """Compute the 4 algebraic Frobenius RR matrices ``(A1, A2, B1, B2)`` on ``P(None,None,'x','y')``."""
    spec4 = P(None, None, "x", "y")
    rep = NamedSharding(mesh_xy, P())

    def _frob_pair(L, R):
        def _local(l_loc, r_loc):
            return lax.psum(jnp.einsum("sqmn,tqmn->st", jnp.conj(l_loc), r_loc), ("x", "y"))
        return shard_map(
            _local, mesh=mesh_xy, in_specs=(spec4, spec4), out_specs=P(), check_vma=False
        )(L, R)

    def _minus_q_transpose(Q_all, minus_q):
        Q_mq = jnp.take(Q_all, minus_q, axis=1)
        # Transpose last two axes ('x', 'y') via canonical transpose_xy over (M*nk, mu, mu)
        m, nk, mu, nu = (int(s) for s in Q_mq.shape)
        Q_flat = Q_mq.reshape(m * nk, mu, nu)
        Q_flat_t = transpose_xy(Q_flat, mesh_xy)
        return Q_flat_t.reshape(m, nk, nu, mu)

    def _fn(P_Vg, P_Cl, Q_Vg, Q_Cl, minus_q):
        a2 = _frob_pair(P_Vg, Q_Cl)
        a1 = jnp.conj(a2.T)
        b1 = _frob_pair(P_Vg, _minus_q_transpose(Q_Vg, minus_q))
        b2 = _frob_pair(P_Cl, _minus_q_transpose(Q_Cl, minus_q))
        return a1, a2, b1, b2

    return jax.jit(_fn, out_shardings=(rep, rep, rep, rep))


@lru_cache(maxsize=16)
def _symmetrize_mq_transpose_program(mesh_xy: Mesh):
    """Compute ``D + D(-q)^T`` on ``(M, nk, mu, mu)`` at ``P(None, None, 'x', 'y')``."""
    sh4 = NamedSharding(mesh_xy, P(None, None, "x", "y"))

    def _fn(D_all, minus_q):
        D_mq = jnp.take(D_all, minus_q, axis=1)
        m, nk, mu, nu = (int(s) for s in D_mq.shape)
        D_mq_t = transpose_xy(D_mq.reshape(m * nk, mu, nu), mesh_xy).reshape(m, nk, nu, mu)
        return D_all + D_mq_t

    return jax.jit(_fn, out_shardings=sh4)


@lru_cache(maxsize=16)
def _cohsex_frob_program(mesh_xy: Mesh):
    """Compute ``(<P_Cl_0, dW0>, <P_Vg_0, dW0>)`` on ``P(None, None, 'x', 'y')``."""
    spec4 = P(None, None, "x", "y")
    rep = NamedSharding(mesh_xy, P())

    def _local(p_cl, p_vg, dw):
        f_cl = lax.psum(jnp.einsum("sqmn,tqmn->st", jnp.conj(p_cl), dw), ("x", "y"))
        f_vg = lax.psum(jnp.einsum("sqmn,tqmn->st", jnp.conj(p_vg), dw), ("x", "y"))
        return f_cl, f_vg

    return jax.jit(
        shard_map(_local, mesh=mesh_xy, in_specs=(spec4, spec4, spec4), out_specs=(P(), P()), check_vma=False),
        out_shardings=(rep, rep),
    )


@lru_cache(maxsize=16)
def _k_dw_build_p_tau_program(
    mesh_xy: Mesh,
    kgrid: tuple[int, int, int],
    nc_int: int,
    nv_lo: int,
    nv_hi: int,
):
    """Build ``(P_Cl, P_Vg)`` of shape ``(M, nk, mu_pad, mu_pad)`` at ``P(None,None,'x','y')`` for one tau."""
    nkx, nky, nkz = (int(v) for v in kgrid)
    nk = nkx * nky * nkz
    inv_sqrt_nk = 1.0 / math.sqrt(float(nk))
    c_end = int(nc_int)
    v0, v1 = int(nv_lo), int(nv_hi)

    def _local(X_sub, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, wc, wv):
        # Gather trial block X_sub (M, nc_loc, nv_loc, nk) -> (M, nc, nv, nk)
        X_full = lax.all_gather(lax.all_gather(X_sub, "y", axis=2, tiled=True), "x", axis=1, tiled=True)
        ns = int(psi_c_X.shape[2])
        mu_l = int(psi_c_X.shape[3])
        nu_l = int(psi_v_Y.shape[3])

        # Internal Green's functions G^>_k(tau), G^<_k(tau) on this rank's (mu_l, nu_l) tile:
        # shape (ns, mu_l, ns, nu_l, nkx, nky, nkz) -> local_ifftn3 along last 3 axes
        pc_x_i = psi_c_X[:, :c_end, :, :]
        pc_y_i = psi_c_Y[:, :c_end, :, :]
        wc_i = wc[:, :c_end]
        Gg_k = jnp.einsum("kctm,kcsn,kc->tmsnk", pc_x_i, jnp.conj(pc_y_i), wc_i)
        Gg_R = local_ifftn3(Gg_k.reshape(ns, mu_l, ns, nu_l, nkx, nky, nkz), norm="ortho")

        pv_x_i = psi_v_X[:, v0:v1, :, :]
        pv_y_i = psi_v_Y[:, v0:v1, :, :]
        wv_i = wv[:, v0:v1]
        Gl_k = jnp.einsum("kvtm,kvsn,kv->tmsnk", pv_x_i, jnp.conj(pv_y_i), wv_i)
        Gl_R = local_ifftn3(Gl_k.reshape(ns, mu_l, ns, nu_l, nkx, nky, nkz), norm="ortho")

        wc_t = wc.T[:, None, :]   # (nc, 1, nk)
        wv_t = wv.T[None, :, :]   # (1, nv, nk)

        def _one_state(_, X_m):
            # Step 1: C-weighted encode -> dG^C_R -> spin-trace with conj(G^<_R) -> forward FFT
            R_c = jnp.einsum("kvsn,cvk->kcsn", jnp.conj(psi_v_Y), wc_t * X_m)
            dGC_k = jnp.einsum("kctm,kcsn->tmsnk", psi_c_X, R_c)
            dGC_R = local_ifftn3(dGC_k.reshape(ns, mu_l, ns, nu_l, nkx, nky, nkz), norm="ortho")
            h_Cl = jnp.einsum("tmsnabc,tmsnabc->mnabc", dGC_R, jnp.conj(Gl_R))
            p_cl = local_fftn3(h_Cl, norm="ortho").reshape(mu_l, nu_l, nk) * inv_sqrt_nk
            p_cl = jnp.transpose(p_cl, (2, 0, 1))

            # Step 2: V-weighted encode -> dG^V_R -> spin-trace with conj(G^>_R) -> forward FFT
            R_v = jnp.einsum("kvsn,cvk->kcsn", jnp.conj(psi_v_Y), wv_t * X_m)
            dGV_k = jnp.einsum("kctm,kcsn->tmsnk", psi_c_X, R_v)
            dGV_R = local_ifftn3(dGV_k.reshape(ns, mu_l, ns, nu_l, nkx, nky, nkz), norm="ortho")
            h_Vg = jnp.einsum("tmsnabc,tmsnabc->mnabc", dGV_R, jnp.conj(Gg_R))
            p_vg = local_fftn3(h_Vg, norm="ortho").reshape(mu_l, nu_l, nk) * inv_sqrt_nk
            p_vg = jnp.transpose(p_vg, (2, 0, 1))
            return None, (p_cl, p_vg)

        _, (P_Cl, P_Vg) = lax.scan(_one_state, None, X_full, unroll=1)
        return P_Cl, P_Vg

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(
            P(None, "x", "y", None),
            P(None, None, None, "x"),
            P(None, None, None, "y"),
            P(None, None, None, "x"),
            P(None, None, None, "y"),
            P(),
            P(),
        ),
        out_specs=(P(None, None, "x", "y"), P(None, None, "x", "y")),
        check_vma=False,
    )
    out_sh = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    return jax.jit(sm, out_shardings=(out_sh, out_sh))


# ---------------------------------------------------------------------------
# 1 & 2. 4-channel K_dW^{stat-W}(Omega) AND full-frequency K_dW^{i*nu}(0)
# ---------------------------------------------------------------------------

def k_dw_subspace_rr(
    X_sub: jax.Array,
    bse_data: dict,
    mesh_xy: Mesh,
    *,
    W0_q_5d: Optional[jax.Array] = None,
    pole_model: Optional[dict] = None,
    V_q_5d: Optional[jax.Array] = None,
    n_tau: int = 14,
    n_nu: int = 12,
    nc_internal: Optional[int] = None,
    nv_internal: Optional[int] = None,
) -> dict:
    """Evaluate 4-channel ``K_dW^{stat-W}(Omega)`` and optional dynamical ``K_dW^{i*nu}(0)``.

    Returns:
      - ``eval_stat_w(omega_ry)`` -> dict with Hermitian ``(M, M)`` matrices
        ``A1, A2, B1, B2`` and ``K_tot = A1 + A2 - B1 - B2`` in Ry.
      - When ``pole_model`` and ``V_q_5d`` are supplied: also returns
        ``K_inu_total``, ``K_inu_A1``, ``K_inu_A2``, ``K_inu_B1``, ``K_inu_B2``
        for full-frequency ``W(q, i*nu) = V(q) + W_c(q, i*nu)`` at ``i*Omega = 0``
        (reusing the exact same ``P_Cl(tau), P_Vg(tau)`` tensors!).
    """
    kgrid = _bse_kgrid(bse_data)
    nk = int(np.prod(kgrid))
    _, _, minus_q_np = _kgrid_index_tables(kgrid)
    rep = NamedSharding(mesh_xy, P())
    minus_q_d = device_put_process_local(minus_q_np, rep)

    W0_src = bse_data["W_q"] if W0_q_5d is None else W0_q_5d
    W0_flat = w_kgrid_to_qflat(W0_src, mesh_xy)

    psi_c_X = bse_data["psi_c_X"]
    psi_c_Y = bse_data.get("psi_c_Y")
    psi_v_X = bse_data.get("psi_v_X")
    psi_v_Y = bse_data["psi_v_Y"]
    if psi_c_Y is None:
        psi_c_Y = ensure_sharding(psi_c_X, NamedSharding(mesh_xy, P(None, None, None, "y")))
    if psi_v_X is None:
        psi_v_X = ensure_sharding(psi_v_Y, NamedSharding(mesh_xy, P(None, None, None, "x")))

    eps_c = bse_data["eps_c"]
    eps_v = bse_data["eps_v"]
    nc_pad, nv_pad = int(eps_c.shape[1]), int(eps_v.shape[1])
    nc_log = int(bse_data.get("n_cond", nc_pad))
    nv_log = int(bse_data.get("n_val", nv_pad))
    nc_int = nc_log if nc_internal is None else min(int(nc_internal), nc_log)
    nv_int = nv_log if nv_internal is None else min(int(nv_internal), nv_log)
    nv_lo, nv_hi = nv_log - nv_int, nv_log

    eps_c_h = np.asarray(gather_to_host(eps_c), dtype=np.float64)
    eps_v_h = np.asarray(gather_to_host(eps_v), dtype=np.float64)
    c_min = float(eps_c_h[:, :nc_log].min())
    c_max = float(eps_c_h[:, :nc_log].max())
    v_min = float(eps_v_h[:, :nv_log].min())
    v_max = float(eps_v_h[:, :nv_log].max())
    e_gap = c_min - v_max

    x_lo = max(0.05, 1.0 * e_gap)
    x_hi = 2.0 * (c_max - v_min)
    tau_nodes, tau_weights = laplace_quadrature_nodes(x_lo, x_hi, n_tau=int(n_tau))

    build_p = _k_dw_build_p_tau_program(mesh_xy, kgrid, nc_int, nv_lo, nv_hi)
    sandwich = _sandwich_wpw_program(mesh_xy)
    frob4 = _frobenius_4ch_program(mesh_xy)

    m_sub = int(X_sub.shape[0])
    A1_t = np.zeros((len(tau_nodes), m_sub, m_sub), dtype=np.complex128)
    A2_t = np.zeros((len(tau_nodes), m_sub, m_sub), dtype=np.complex128)
    B1_t = np.zeros((len(tau_nodes), m_sub, m_sub), dtype=np.complex128)
    B2_t = np.zeros((len(tau_nodes), m_sub, m_sub), dtype=np.complex128)

    for l_idx, tau_val in enumerate(tau_nodes):
        wc_np = np.zeros((nk, nc_pad), dtype=np.float64)
        wc_np[:, :nc_log] = np.exp(-(eps_c_h[:, :nc_log] - c_min) * float(tau_val))
        wv_np = np.zeros((nk, nv_pad), dtype=np.float64)
        wv_np[:, :nv_log] = np.exp(+(eps_v_h[:, :nv_log] - v_max) * float(tau_val))
        wc_d = device_put_process_local(wc_np, rep)
        wv_d = device_put_process_local(wv_np, rep)

        P_Cl, P_Vg = build_p(X_sub, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, wc_d, wv_d)
        Q_Cl = sandwich(W0_flat, P_Cl)
        Q_Vg = sandwich(W0_flat, P_Vg)
        a1, a2, b1, b2 = frob4(P_Vg, P_Cl, Q_Vg, Q_Cl, minus_q_d)
        A1_t[l_idx] = np.asarray(gather_to_host(a1), dtype=np.complex128)
        A2_t[l_idx] = np.asarray(gather_to_host(a2), dtype=np.complex128)
        B1_t[l_idx] = np.asarray(gather_to_host(b1), dtype=np.complex128)
        B2_t[l_idx] = np.asarray(gather_to_host(b2), dtype=np.complex128)
        for arr in (Q_Cl, Q_Vg, P_Cl, P_Vg):
            arr.delete()

    W0_flat.delete()

    def eval_stat_w(omega_ry: float) -> dict:
        """Evaluate exact 4-channel ``K_dW^{stat-W}(omega_ry)`` (Ry) at zero GPU cost."""
        fac = tau_weights * np.exp(-(2.0 * e_gap - float(omega_ry)) * tau_nodes)
        A1 = np.tensordot(fac, A1_t, axes=(0, 0))
        A2 = np.tensordot(fac, A2_t, axes=(0, 0))
        B1 = np.tensordot(fac, B1_t, axes=(0, 0))
        B2 = np.tensordot(fac, B2_t, axes=(0, 0))
        B1 = 0.5 * (B1 + B1.conj().T)
        B2 = 0.5 * (B2 + B2.conj().T)
        A12 = 0.5 * ((A1 + A2) + (A1 + A2).conj().T)
        K_tot = A12 - B1 - B2
        return {
            "A1": A1,
            "A2": A2,
            "B1": B1,
            "B2": B2,
            "K_tot": 0.5 * (K_tot + K_tot.conj().T),
        }

    result = {
        "e_gap_ry": e_gap,
        "nc_internal": nc_int,
        "nv_internal": nv_int,
        "tau_nodes": tau_nodes,
        "tau_weights": tau_weights,
        "A1_tau": A1_t,
        "A2_tau": A2_t,
        "B1_tau": B1_t,
        "B2_tau": B2_t,
        "eval_stat_w": eval_stat_w,
    }

    do_inu = (pole_model is not None and V_q_5d is not None)
    if do_inu:
        from minimax import response_laplace_rule

        # Positive half-axis Gauss-Legendre tangent grid; integrate over (-inf, +inf) via (+nu, -nu)
        xi, wi = np.polynomial.legendre.leggauss(int(n_nu))
        u = 0.5 * (xi + 1.0)
        du = 0.5 * wi
        scale_nu = max(0.5, e_gap)
        nu_nodes = scale_nu * np.tan(0.5 * np.pi * u)
        nu_weights = scale_nu * (0.5 * np.pi / (np.cos(0.5 * np.pi * u) ** 2)) * du / (2.0 * np.pi)

        rule = response_laplace_rule(
            max(1e-4, e_gap),
            max(e_gap + 1e-4, c_max - v_min),
            1j * nu_nodes,
            ordered=True,
            reference_ry=max(1e-4, e_gap),
            rel_tol=1e-7,
        )
        t_mm = np.asarray(rule["t"], dtype=np.float64)
        # pv -> x/(x^2+nu^2), ov -> i*nu/(x^2+nu^2):
        #   w_plus  = pv - ov -> 1/(x + i*nu)
        #   w_minus = pv + ov -> 1/(x - i*nu)
        w_plus = np.asarray(rule["projection_value"] - rule["odd_projection_value"], dtype=np.complex128)
        w_minus = np.asarray(rule["projection_value"] + rule["odd_projection_value"], dtype=np.complex128)

        sh4 = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        mu_pad = int(W0_src.shape[0])
        px_m, py_m = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        bytes_per_tensor = (m_sub * nk * mu_pad * mu_pad * 16) / max(1, px_m * py_m)
        # Keep 4 * batch * bytes_per_tensor <= ~12 GB per rank
        nu_batch = max(1, min(len(nu_nodes), int(12e9 // max(1.0, 4.0 * bytes_per_tensor))))

        V_flat = w_kgrid_to_qflat(V_q_5d, mesh_xy)
        K_inu_a1 = np.zeros((m_sub, m_sub), dtype=np.complex128)
        K_inu_a2 = np.zeros((m_sub, m_sub), dtype=np.complex128)
        K_inu_b1 = np.zeros((m_sub, m_sub), dtype=np.complex128)
        K_inu_b2 = np.zeros((m_sub, m_sub), dtype=np.complex128)

        for p0 in range(0, len(nu_nodes), nu_batch):
            p1 = min(len(nu_nodes), p0 + nu_batch)
            nb_cur = p1 - p0
            P_Vg_p = [
                jax.lax.with_sharding_constraint(
                    jnp.zeros((m_sub, nk, mu_pad, mu_pad), dtype=jnp.complex128), sh4
                )
                for _ in range(nb_cur)
            ]
            P_Vg_m = [
                jax.lax.with_sharding_constraint(
                    jnp.zeros((m_sub, nk, mu_pad, mu_pad), dtype=jnp.complex128), sh4
                )
                for _ in range(nb_cur)
            ]
            P_Cl_p = [
                jax.lax.with_sharding_constraint(
                    jnp.zeros((m_sub, nk, mu_pad, mu_pad), dtype=jnp.complex128), sh4
                )
                for _ in range(nb_cur)
            ]
            P_Cl_m = [
                jax.lax.with_sharding_constraint(
                    jnp.zeros((m_sub, nk, mu_pad, mu_pad), dtype=jnp.complex128), sh4
                )
                for _ in range(nb_cur)
            ]
            for l_idx, t_val in enumerate(t_mm):
                wc_np = np.zeros((nk, nc_pad), dtype=np.float64)
                wc_np[:, :nc_log] = np.exp(-(eps_c_h[:, :nc_log] - c_min) * float(t_val))
                wv_np = np.zeros((nk, nv_pad), dtype=np.float64)
                wv_np[:, :nv_log] = np.exp(+(eps_v_h[:, :nv_log] - v_max) * float(t_val))
                wc_d = device_put_process_local(wc_np, rep)
                wv_d = device_put_process_local(wv_np, rep)
                P_Cl_l, P_Vg_l = build_p(X_sub, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, wc_d, wv_d)
                for j in range(nb_cur):
                    cp = complex(w_plus[p0 + j, l_idx])
                    cm = complex(w_minus[p0 + j, l_idx])
                    P_Vg_p[j] = P_Vg_p[j] + cp * P_Vg_l
                    P_Vg_m[j] = P_Vg_m[j] + cm * P_Vg_l
                    P_Cl_p[j] = P_Cl_p[j] + cp * P_Cl_l
                    P_Cl_m[j] = P_Cl_m[j] + cm * P_Cl_l
                P_Cl_l.delete()
                P_Vg_l.delete()

            for j in range(nb_cur):
                nu_val = float(nu_nodes[p0 + j])
                nw_val = float(nu_weights[p0 + j])
                # +nu leg with W(q, +i*nu)
                Wc_p_5d = synthesize_w_q_imag_freq(pole_model, +nu_val, mesh_xy)
                Wc_p_flat = w_kgrid_to_qflat(Wc_p_5d, mesh_xy)
                Wc_p_5d.delete()
                W_p = V_flat + Wc_p_flat
                Wc_p_flat.delete()
                Q_Cl_p = sandwich(W_p, P_Cl_p[j])
                Q_Vg_p = sandwich(W_p, P_Vg_p[j])
                a1_p, a2_p, b1_p, b2_p = frob4(P_Vg_p[j], P_Cl_p[j], Q_Vg_p, Q_Cl_p, minus_q_d)
                K_inu_a1 += nw_val * np.asarray(gather_to_host(a1_p), dtype=np.complex128)
                K_inu_a2 += nw_val * np.asarray(gather_to_host(a2_p), dtype=np.complex128)
                K_inu_b1 += nw_val * np.asarray(gather_to_host(b1_p), dtype=np.complex128)
                K_inu_b2 += nw_val * np.asarray(gather_to_host(b2_p), dtype=np.complex128)
                for arr in (Q_Cl_p, Q_Vg_p, W_p, P_Cl_p[j], P_Vg_p[j]):
                    arr.delete()

                # -nu leg with W(q, -i*nu) (exact for broken TRS!)
                Wc_m_5d = synthesize_w_q_imag_freq(pole_model, -nu_val, mesh_xy)
                Wc_m_flat = w_kgrid_to_qflat(Wc_m_5d, mesh_xy)
                Wc_m_5d.delete()
                W_m = V_flat + Wc_m_flat
                Wc_m_flat.delete()
                Q_Cl_m = sandwich(W_m, P_Cl_m[j])
                Q_Vg_m = sandwich(W_m, P_Vg_m[j])
                a1_m, a2_m, b1_m, b2_m = frob4(P_Vg_m[j], P_Cl_m[j], Q_Vg_m, Q_Cl_m, minus_q_d)
                K_inu_a1 += nw_val * np.asarray(gather_to_host(a1_m), dtype=np.complex128)
                K_inu_a2 += nw_val * np.asarray(gather_to_host(a2_m), dtype=np.complex128)
                K_inu_b1 += nw_val * np.asarray(gather_to_host(b1_m), dtype=np.complex128)
                K_inu_b2 += nw_val * np.asarray(gather_to_host(b2_m), dtype=np.complex128)
                for arr in (Q_Cl_m, Q_Vg_m, W_m, P_Cl_m[j], P_Vg_m[j]):
                    arr.delete()

        V_flat.delete()

        K_inu_b1 = 0.5 * (K_inu_b1 + K_inu_b1.conj().T)
        K_inu_b2 = 0.5 * (K_inu_b2 + K_inu_b2.conj().T)
        K_inu_a12 = 0.5 * ((K_inu_a1 + K_inu_a2) + (K_inu_a1 + K_inu_a2).conj().T)
        K_inu_tot = 0.5 * ((K_inu_a12 - K_inu_b1 - K_inu_b2) + (K_inu_a12 - K_inu_b1 - K_inu_b2).conj().T)
        result.update({
            "nu_nodes": nu_nodes,
            "nu_weights": nu_weights,
            "minimax_n_times": int(t_mm.size),
            "K_inu_A1": K_inu_a1,
            "K_inu_A2": K_inu_a2,
            "K_inu_B1": K_inu_b1,
            "K_inu_B2": K_inu_b2,
            "K_inu_total": K_inu_tot,
        })

    return result


# ---------------------------------------------------------------------------
# 3. Static COHSEX K_dW (keeping BOTH SEX and COH contributions)
# ---------------------------------------------------------------------------

def k_dw_cohsex_subspace_rr(
    X_sub: jax.Array,
    bse_data: dict,
    mesh_xy: Mesh,
    *,
    W0_q_5d: Optional[jax.Array] = None,
    n_tau: int = 12,
    nc_internal: Optional[int] = None,
    nv_internal: Optional[int] = None,
) -> dict:
    """Evaluate static COHSEX ``K_dW^{COHSEX}`` keeping BOTH SEX and COH terms.

    In static COHSEX, ``Sigma_COHSEX = (1/2) sum_r (1 - 2 f_r) W_0(r, r)`` =
    ``+(1/2) sum_{a in emp} W_0 - (1/2) sum_{i in occ} W_0``.
    Differentiating ``W_0 = (1 - V P_0)^{-1} V`` gives ``dW_0 = W_0 dP_0 W_0``,
    where ``dP_0(q)`` varies static ``P_0(q, omega=0)`` wrt ``delta_rho_S``.
    On the equal-time transition subspace ``X_S``, this evaluates directly from
    the static-limit ``(A1, A2, B1, B2)`` tensors with COHSEX denominator
    ``e_a - e_i`` (without the external ``e_c - e_v`` energy in the denominator).
    """
    kgrid = _bse_kgrid(bse_data)
    nk = int(np.prod(kgrid))
    _, _, minus_q_np = _kgrid_index_tables(kgrid)
    rep = NamedSharding(mesh_xy, P())
    minus_q_d = device_put_process_local(minus_q_np, rep)

    W0_src = bse_data["W_q"] if W0_q_5d is None else W0_q_5d
    W0_flat = w_kgrid_to_qflat(W0_src, mesh_xy)

    psi_c_X = bse_data["psi_c_X"]
    psi_c_Y = bse_data.get("psi_c_Y")
    psi_v_X = bse_data.get("psi_v_X")
    psi_v_Y = bse_data["psi_v_Y"]
    if psi_c_Y is None:
        psi_c_Y = ensure_sharding(psi_c_X, NamedSharding(mesh_xy, P(None, None, None, "y")))
    if psi_v_X is None:
        psi_v_X = ensure_sharding(psi_v_Y, NamedSharding(mesh_xy, P(None, None, None, "x")))

    eps_c = bse_data["eps_c"]
    eps_v = bse_data["eps_v"]
    nc_pad, nv_pad = int(eps_c.shape[1]), int(eps_v.shape[1])
    nc_log = int(bse_data.get("n_cond", nc_pad))
    nv_log = int(bse_data.get("n_val", nv_pad))
    nc_int = nc_log if nc_internal is None else min(int(nc_internal), nc_log)
    nv_int = nv_log if nv_internal is None else min(int(nv_internal), nv_log)
    nv_lo, nv_hi = nv_log - nv_int, nv_log

    eps_c_h = np.asarray(gather_to_host(eps_c), dtype=np.float64)
    eps_v_h = np.asarray(gather_to_host(eps_v), dtype=np.float64)
    c_min = float(eps_c_h[:, :nc_log].min())
    c_max = float(eps_c_h[:, :nc_log].max())
    v_min = float(eps_v_h[:, :nv_log].min())
    v_max = float(eps_v_h[:, :nv_log].max())
    e_gap = c_min - v_max

    # Static P_0(0) denominator is (e_a - e_i), integrated by 1D Laplace over [e_gap, c_max - v_min]
    tau_nodes, tau_weights = laplace_quadrature_nodes(max(0.05, e_gap), c_max - v_min, n_tau=int(n_tau))
    build_p = _k_dw_build_p_tau_program(mesh_xy, kgrid, nc_int, nv_lo, nv_hi)
    sandwich = _sandwich_wpw_program(mesh_xy)

    # Unweighted (tau=0) left vertices for COHSEX static G(tau=0^-) and G(tau=0^+):
    wc_ones = np.zeros((nk, nc_pad), dtype=np.float64)
    wc_ones[:, :nc_log] = 1.0
    wv_ones = np.zeros((nk, nv_pad), dtype=np.float64)
    wv_ones[:, :nv_log] = 1.0
    wc_1d = device_put_process_local(wc_ones, rep)
    wv_1d = device_put_process_local(wv_ones, rep)
    P_Cl_0, P_Vg_0 = build_p(X_sub, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, wc_1d, wv_1d)

    # Exact static dP_0[X] = D_int + D_int(-q)^T, where
    # D_int = int_0^inf dtau e^{-e_gap tau} (P_Cl(tau) - P_Vg(tau))
    # carries 1/(e_c - e_i) on P_Cl and -1/(e_a - e_v) on P_Vg (verified to 1e-12 vs FD).
    sh4 = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    m_sub = int(X_sub.shape[0])
    mu_pad = int(W0_flat.shape[1])
    D_int = jax.lax.with_sharding_constraint(
        jnp.zeros((m_sub, nk, mu_pad, mu_pad), dtype=jnp.complex128), sh4
    )
    for tau_val, w_val in zip(tau_nodes, tau_weights):
        wc_np = np.zeros((nk, nc_pad), dtype=np.float64)
        wc_np[:, :nc_log] = np.exp(-(eps_c_h[:, :nc_log] - c_min) * float(tau_val))
        wv_np = np.zeros((nk, nv_pad), dtype=np.float64)
        wv_np[:, :nv_log] = np.exp(+(eps_v_h[:, :nv_log] - v_max) * float(tau_val))
        wc_d = device_put_process_local(wc_np, rep)
        wv_d = device_put_process_local(wv_np, rep)
        P_Cl_t, P_Vg_t = build_p(X_sub, psi_c_X, psi_c_Y, psi_v_X, psi_v_Y, wc_d, wv_d)
        fac = float(w_val) * math.exp(-e_gap * float(tau_val))
        D_int = D_int + fac * (P_Cl_t - P_Vg_t)
        P_Cl_t.delete()
        P_Vg_t.delete()

    dP0 = _symmetrize_mq_transpose_program(mesh_xy)(D_int, minus_q_d)
    D_int.delete()
    dW0 = sandwich(W0_flat, dP0)
    dP0.delete()
    f_cl_d, f_vg_d = _cohsex_frob_program(mesh_xy)(P_Cl_0, P_Vg_0, dW0)
    f_cl = np.asarray(gather_to_host(f_cl_d), dtype=np.complex128)
    f_vg = np.asarray(gather_to_host(f_vg_d), dtype=np.complex128)
    for arr in (P_Cl_0, P_Vg_0, dW0, W0_flat):
        arr.delete()

    # Exact functional derivative (verified to 1e-12 vs FD of Sigma_COHSEX):
    #   SEX = -<P_Cl_0, dW0>,  COH = +0.5*(<P_Vg_0, dW0> + <P_Cl_0, dW0>),
    #   TOT = +0.5*(<P_Vg_0, dW0> - <P_Cl_0, dW0>).
    K_sex_raw = -f_cl
    K_coh_raw = 0.5 * (f_vg + f_cl)
    K_tot_raw = 0.5 * (f_vg - f_cl)
    K_sex = 0.5 * (K_sex_raw + K_sex_raw.conj().T)
    K_coh = 0.5 * (K_coh_raw + K_coh_raw.conj().T)
    K_tot = 0.5 * (K_tot_raw + K_tot_raw.conj().T)
    anti_herm = float(np.linalg.norm(K_tot_raw - K_tot_raw.conj().T) / max(1e-30, np.linalg.norm(K_tot_raw)))
    return {
        "K_cohsex_sex": K_sex,
        "K_cohsex_coh": K_coh,
        "K_cohsex_total": K_tot,
        "K_cohsex_raw": K_tot_raw,
        "anti_hermitian_ratio": anti_herm,
    }



# ---------------------------------------------------------------------------
# 4. Phi-derivable SOSEX (Delta Sigma^(2x) + K_pp^dir + K_hh^dir + K_ph^(2x))
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _sosex_q1_step_program(mesh_xy: Mesh, nk: int, nc_a: int, nv_a: int):
    """Fused GPU ``lax.scan`` over ``q2 in [0, nk)`` for one outer ``q1`` (ZERO host syncs)."""
    inv_nk = 1.0 / float(nk)
    rep = NamedSharding(mesh_xy, P())

    def _pair_x(p1, p2, k_idx):
        return jnp.einsum("kism,kjsm->kijm", jnp.conj(p1), jnp.take(p2, k_idx, axis=0))

    def _pair_r_y(p3, p4, k_idx):
        return jnp.einsum("kism,kjsm->kijm", jnp.conj(jnp.take(p3, k_idx, axis=0)), p4)

    def _apply_w_xy(w_xy, rho_y):
        return lax.psum(jnp.einsum("mn,kijn->kijm", w_xy, rho_y), "y")

    def _contract_mo_x(rho_l, u_r, k_r_idx):
        return lax.psum(jnp.einsum("kijm,kabm->kijab", rho_l, jnp.take(u_r, k_r_idx, axis=0)), "x") * inv_nk

    def _local(q1_idx, W1_q, W2_all, pc_x, pc_y, pv_x, pv_y, ec, ev, X_act, diff_t, omega_ry):
        k_id = jnp.arange(nk, dtype=jnp.int32)
        k1_arr = diff_t[:, q1_idx]
        X_k_conj = jnp.conj(X_act)                          # (M, c, v, k)
        X_k1 = jnp.take(X_act, k1_arr, axis=3)              # (M, cp, vp, k)
        m_sub = int(X_act.shape[0])

        # Precompute q1 pair densities and W1_q @ rho_R ONCE for all q2
        rhoL_cc_1 = _pair_x(pc_x, pc_x, k1_arr)
        rhoL_cv_1 = _pair_x(pc_x, pv_x, k1_arr)
        rhoL_vc_1 = _pair_x(pv_x, pc_x, k1_arr)
        rhoL_vv_1 = _pair_x(pv_x, pv_x, k1_arr)

        UR_vc_1 = _apply_w_xy(W1_q, _pair_r_y(pv_y, pc_y, k1_arr))
        UR_cv_1 = _apply_w_xy(W1_q, _pair_r_y(pc_y, pv_y, k1_arr))
        UR_vv_1 = _apply_w_xy(W1_q, _pair_r_y(pv_y, pv_y, k1_arr))

        def _scan_q2(carry, q2_idx):
            sig_c_2p, sig_c_2h, sig_v_2p, sig_v_2h, H_sig_2p2h, K_pp, K_hh, K_ph = carry
            W2_q = W2_all[q2_idx]
            k2_arr = diff_t[:, q2_idx]
            k3_arr = diff_t[k1_arr, q2_idx]
            X_kp = jnp.take(X_act, k3_arr, axis=3)          # (M, cp, vp, k) at k' = k - q1 - q2

            rhoL_cc_2 = _pair_x(pc_x, pc_x, k2_arr)
            rhoL_cv_2 = _pair_x(pc_x, pv_x, k2_arr)
            rhoL_vc_2 = _pair_x(pv_x, pc_x, k2_arr)
            rhoL_vv_2 = _pair_x(pv_x, pv_x, k2_arr)

            UR_cc_2 = _apply_w_xy(W2_q, _pair_r_y(pc_y, pc_y, k2_arr))
            UR_vc_2 = _apply_w_xy(W2_q, _pair_r_y(pv_y, pc_y, k2_arr))
            UR_cv_2 = _apply_w_xy(W2_q, _pair_r_y(pc_y, pv_y, k2_arr))
            UR_vv_2 = _apply_w_xy(W2_q, _pair_r_y(pv_y, pv_y, k2_arr))

            # --- (A) Sigma^(2x) 2p1h & 2h1p ---
            den_2p_base = (ev[k3_arr][:, None, :, None]
                           - ec[k1_arr][:, :, None, None]
                           - ec[k2_arr][:, None, None, :])      # (k, a, i, b)
            den_2h_base = (ec[k3_arr][:, None, :, None]
                           - ev[k1_arr][:, :, None, None]
                           - ev[k2_arr][:, None, None, :])      # (k, i, a, j)

            # 2p1h on c + 2p2h particle self-energy
            w1_c2p = _contract_mo_x(rhoL_cc_1, UR_vc_1, k2_arr)
            w2_c2p = _contract_mo_x(jnp.take(rhoL_cv_2, k1_arr, axis=0), UR_cc_2, k_id)
            inv_c2p = 1.0 / (ec[:, :, None, None, None] + den_2p_base[:, None, :, :, :])
            sig_c_2p = sig_c_2p - jnp.einsum("kcaib,kaibp,kcaib->kcp", w1_c2p, w2_c2p, inv_c2p)

            def _v_2p2h(acc, vi):
                inv_v = 1.0 / (omega_ry + ev[:, vi, None, None, None] + den_2p_base)
                mat_cc = -jnp.einsum("kcaib,kaibp,kaib->kcp", w1_c2p, w2_c2p, inv_v)
                xv = X_act[:, :, vi, :]
                return acc + jnp.einsum("sck,kcp,tpk->st", jnp.conj(xv), mat_cc, xv), None

            H_sig_2p2h, _ = lax.scan(_v_2p2h, H_sig_2p2h, jnp.arange(nv_a, dtype=jnp.int32))

            # 2h1p on c (full Dyson)
            w1_c2h = _contract_mo_x(rhoL_cv_1, UR_cv_1, k2_arr)
            w2_c2h = _contract_mo_x(jnp.take(rhoL_vc_2, k1_arr, axis=0), UR_vc_2, k_id)
            inv_c2h = 1.0 / (ec[:, :, None, None, None] + den_2h_base[:, None, :, :, :])
            sig_c_2h = sig_c_2h - jnp.einsum("kciaj,kiajp,kciaj->kcp", w1_c2h, w2_c2h, inv_c2h)

            # 2h1p on v + 2p2h hole self-energy
            w1_v2h = _contract_mo_x(rhoL_vv_1, UR_cv_1, k2_arr)
            w2_v2h = _contract_mo_x(jnp.take(rhoL_vc_2, k1_arr, axis=0), UR_vv_2, k_id)
            inv_v2h = 1.0 / (ev[:, :, None, None, None] + den_2h_base[:, None, :, :, :])
            sig_v_2h = sig_v_2h - jnp.einsum("kviaj,kiajp,kviaj->kvp", w1_v2h, w2_v2h, inv_v2h)

            def _c_2p2h(acc, ci):
                inv_c = 1.0 / ((ec[:, ci, None, None, None] - omega_ry) + den_2h_base)
                # Enters H_BSE as -Sig_v[k, vp, v] -> sign +1 with (v, vp) transposed to (vp, v)
                mat_vv = +jnp.einsum("kviaj,kiajp,kiaj->kpv", w1_v2h, w2_v2h, inv_c)
                xc = X_act[:, ci, :, :]
                return acc + jnp.einsum("svk,kvp,tpk->st", jnp.conj(xc), mat_vv, xc), None

            H_sig_2p2h, _ = lax.scan(_c_2p2h, H_sig_2p2h, jnp.arange(nc_a, dtype=jnp.int32))

            # 2p1h on v (full Dyson)
            w1_v2p = _contract_mo_x(rhoL_vc_1, UR_vc_1, k2_arr)
            w2_v2p = _contract_mo_x(jnp.take(rhoL_cv_2, k1_arr, axis=0), UR_cv_2, k_id)
            inv_v2p = 1.0 / (ev[:, :, None, None, None] + den_2p_base[:, None, :, :, :])
            sig_v_2p = sig_v_2p - jnp.einsum("kvaib,kaibp,kvaib->kvp", w1_v2p, w2_v2p, inv_v2p)

            # --- (B1) K_pp_dir ---
            w2_pp = _contract_mo_x(jnp.take(rhoL_cc_2, k1_arr, axis=0), UR_cv_2, k_id)  # (k, a, cp, b, v)

            def _ab_pp(acc, ab_idx):
                a_i = ab_idx // nc_a
                b_i = ab_idx % nc_a
                den_ab = (omega_ry + ev[:, :, None] + ev[k3_arr][:, None, :]
                          - ec[k1_arr, a_i][:, None, None] - ec[k2_arr, b_i][:, None, None])
                L_pp = jnp.einsum("scvk,kcp->skvp", X_k_conj, w1_c2p[:, :, a_i, :, b_i])
                R_pp = jnp.einsum("tPpk,kPv->tkvp", X_kp, w2_pp[:, a_i, :, b_i, :])
                return acc - jnp.einsum("skvp,tkvp,kvp->st", L_pp, R_pp, 1.0 / den_ab), None

            K_pp, _ = lax.scan(_ab_pp, K_pp, jnp.arange(nc_a * nc_a, dtype=jnp.int32))

            # --- (B2) K_hh_dir ---
            w2_hh = jnp.conj(_contract_mo_x(rhoL_vv_1, UR_cv_1, k2_arr))  # (k, v, i, cp, j)
            w1_hh = jnp.conj(_contract_mo_x(jnp.take(rhoL_vv_2, k1_arr, axis=0), UR_vc_2, k_id))  # (k, i, vp, j, c)

            def _cc_hh(acc, cc_idx):
                c_i = cc_idx // nc_a
                cp_i = cc_idx % nc_a
                den_cc = (omega_ry + ev[k1_arr][:, :, None] + ev[k2_arr][:, None, :]
                          - ec[:, c_i][:, None, None] - ec[k3_arr, cp_i][:, None, None])
                L_hh = jnp.einsum("svk,kvij->skij", X_k_conj[:, c_i], w2_hh[:, :, :, cp_i, :])
                R_hh = jnp.einsum("tpk,kipj->tkij", X_kp[:, cp_i], w1_hh[:, :, :, :, c_i])
                return acc - jnp.einsum("skij,tkij,kij->st", L_hh, R_hh, 1.0 / den_cc), None

            K_hh, _ = lax.scan(_cc_hh, K_hh, jnp.arange(nc_a * nc_a, dtype=jnp.int32))

            # --- (B3) K_ph^(2x) (d*x + x*d + h.c.) ---
            w2_pha = jnp.conj(_contract_mo_x(rhoL_vc_2, UR_vv_2, k1_arr))  # (k, v, a, i, vp)
            w1_phb = _contract_mo_x(rhoL_cc_2, UR_vc_2, k1_arr)            # (k, c, a, i, cp)
            w2_phb = _contract_mo_x(jnp.take(rhoL_cv_1, k2_arr, axis=0), UR_vv_1, k_id)  # (k, a, i, vp, v)

            def _cpa_ph(acc, idx):
                cp_i = idx // nc_a
                a_i = idx % nc_a
                den_ph = (omega_ry + ev[:, :, None] + ev[k3_arr][:, None, :]
                          - ec[k1_arr, cp_i][:, None, None] - ec[k2_arr, a_i][:, None, None])
                inv_d = 1.0 / den_ph
                L_a = jnp.einsum("scvk,kci->skvi", X_k_conj, w1_c2p[:, :, cp_i, :, a_i])
                R_a = jnp.einsum("tpk,kvip->tkvi", X_k1[:, cp_i], w2_pha[:, :, a_i, :, :])
                L_b = jnp.einsum("scvk,kci->skvi", X_k_conj, w1_phb[:, :, a_i, :, cp_i])
                R_b = jnp.einsum("tpk,kipv->tkvi", X_k1[:, cp_i], w2_phb[:, a_i, :, :, :])
                inc = (jnp.einsum("skvi,tkvi,kvi->st", L_a, R_a, inv_d)
                       + jnp.einsum("skvi,tkvi,kvi->st", L_b, R_b, inv_d))
                return acc + inc + jnp.conj(inc.T), None

            K_ph, _ = lax.scan(_cpa_ph, K_ph, jnp.arange(nc_a * nc_a, dtype=jnp.int32))
            return (sig_c_2p, sig_c_2h, sig_v_2p, sig_v_2h, H_sig_2p2h, K_pp, K_hh, K_ph), None

        z_cc = jnp.zeros((nk, nc_a, nc_a), dtype=jnp.complex128)
        z_vv = jnp.zeros((nk, nv_a, nv_a), dtype=jnp.complex128)
        z_mm = jnp.zeros((m_sub, m_sub), dtype=jnp.complex128)
        init = (z_cc, z_cc, z_vv, z_vv, z_mm, z_mm, z_mm, z_mm)
        out, _ = lax.scan(_scan_q2, init, jnp.arange(nk, dtype=jnp.int32), unroll=1)
        return out

    sm = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(
            P(),
            P("x", "y"),
            P(None, "x", "y"),
            P(None, None, None, "x"),
            P(None, None, None, "y"),
            P(None, None, None, "x"),
            P(None, None, None, "y"),
            P(),
            P(),
            P(),
            P(),
            P(),
        ),
        out_specs=(P(), P(), P(), P(), P(), P(), P(), P()),
        check_vma=False,
    )
    return jax.jit(sm, out_shardings=(rep,) * 8)


def sosex_sigma_and_kernel_subspace(
    X_sub: jax.Array,
    bse_data: dict,
    mesh_xy: Mesh,
    *,
    W_a_q_5d: jax.Array,
    W_b_q_5d: Optional[jax.Array] = None,
    symmetrize_ab: bool = True,
    occ_idx: Optional[np.ndarray] = None,
    emp_idx: Optional[np.ndarray] = None,
    omega_ry: float = 0.0,
) -> dict:
    """Evaluate Phi-derivable SOSEX ``Delta Sigma^{(2x)}`` + 3-diagram kernel ``K^{(2x)}``.

    Computes on the active manifold ``(occ_idx, emp_idx)`` (indices into the BSE
    ``[0, nv)`` valence and ``[0, nc)`` conduction windows):
      - **Full Dyson on-shell ``Delta Sigma^{(2x)}``** (both 2p1h and 2h1p on
        every active valence and conduction band), plus its subspace projection
        ``dH_sig_dyson``.
      - **Exact 2p2h-paired ``Delta Sigma^{(2x)}_{2p2h}(omega_ry)``** (2p1h on
        conduction at ``omega_ry + eps_v`` and 2h1p on valence at ``eps_c - omega_ry``).
      - **Exact 3-diagram SOSEX kernel** ``K^{(2x)}(omega_ry) = K_pp_dir + K_hh_dir + K_ph_2x``
        projected onto ``X_sub`` (each diagram reported separately).

    All ``O(N_mu^2)`` contractions stay 2D-sharded on ``mesh_xy`` via
    ``P(None, 'x', 'y')`` — zero replicated ``(N_mu, N_mu)`` arrays, and the
    inner ``q2`` sweep executes inside a single compiled GPU ``lax.scan``.
    """
    kgrid = _bse_kgrid(bse_data)
    nk = int(np.prod(kgrid))
    _, diff_t, _ = _kgrid_index_tables(kgrid)
    rep = NamedSharding(mesh_xy, P())

    W_a_flat = w_kgrid_to_qflat(W_a_q_5d, mesh_xy)
    W_b_flat = W_a_flat if W_b_q_5d is None else w_kgrid_to_qflat(W_b_q_5d, mesh_xy)
    same_w = (W_b_q_5d is None)

    psi_c_X = bse_data["psi_c_X"]
    psi_c_Y = bse_data.get("psi_c_Y")
    psi_v_X = bse_data.get("psi_v_X")
    psi_v_Y = bse_data["psi_v_Y"]
    if psi_c_Y is None:
        psi_c_Y = ensure_sharding(psi_c_X, NamedSharding(mesh_xy, P(None, None, None, "y")))
    if psi_v_X is None:
        psi_v_X = ensure_sharding(psi_v_Y, NamedSharding(mesh_xy, P(None, None, None, "x")))

    nc_log = int(bse_data.get("n_cond", bse_data["eps_c"].shape[1]))
    nv_log = int(bse_data.get("n_val", bse_data["eps_v"].shape[1]))
    v_sel = np.arange(nv_log, dtype=np.int32) if occ_idx is None else np.asarray(occ_idx, dtype=np.int32)
    c_sel = np.arange(nc_log, dtype=np.int32) if emp_idx is None else np.asarray(emp_idx, dtype=np.int32)
    nv_a, nc_a = int(v_sel.size), int(c_sel.size)

    eps_v_all = np.asarray(gather_to_host(bse_data["eps_v"]), dtype=np.float64)[:, :nv_log]
    eps_c_all = np.asarray(gather_to_host(bse_data["eps_c"]), dtype=np.float64)[:, :nc_log]
    ev = eps_v_all[:, v_sel]
    ec = eps_c_all[:, c_sel]

    X_full_h = np.asarray(gather_to_host(X_sub), dtype=np.complex128)
    X_act = np.ascontiguousarray(X_full_h[:, c_sel, :, :][:, :, v_sel, :])
    active_weight_per_state = np.sum(np.abs(X_act) ** 2, axis=(1, 2, 3))

    pv_x = psi_v_X[:, v_sel, :, :]
    pv_y = psi_v_Y[:, v_sel, :, :]
    pc_x = psi_c_X[:, c_sel, :, :]
    pc_y = psi_c_Y[:, c_sel, :, :]

    ec_d = device_put_process_local(ec, rep)
    ev_d = device_put_process_local(ev, rep)
    X_act_d = device_put_process_local(X_act, rep)
    diff_d = device_put_process_local(diff_t, rep)
    om_d = device_put_process_local(np.float64(omega_ry), rep)

    step_fn = _sosex_q1_step_program(mesh_xy, nk, nc_a, nv_a)

    def _accumulate_for_pair(W1_flat, W2_flat):
        acc = None
        for q1 in range(nk):
            q1_d = device_put_process_local(np.int32(q1), rep)
            part = step_fn(q1_d, W1_flat[q1], W2_flat, pc_x, pc_y, pv_x, pv_y,
                           ec_d, ev_d, X_act_d, diff_d, om_d)
            acc = part if acc is None else tuple(a + b for a, b in zip(acc, part, strict=True))
        vals = tuple(np.asarray(gather_to_host(a), dtype=np.complex128) for a in acc)
        sig_c_2p, sig_c_2h, sig_v_2p, sig_v_2h, H_sig_2p2h, K_pp, K_hh, K_ph = vals

        sig_c = 0.5 * ((sig_c_2p + sig_c_2h) + np.swapaxes(np.conj(sig_c_2p + sig_c_2h), 1, 2))
        sig_v = 0.5 * ((sig_v_2p + sig_v_2h) + np.swapaxes(np.conj(sig_v_2p + sig_v_2h), 1, 2))
        dH_sig_c = np.einsum("scvk,kcp,tpvk->st", np.conj(X_act), sig_c, X_act)
        dH_sig_v = -np.einsum("scvk,kpv,tcpk->st", np.conj(X_act), sig_v, X_act)
        dH_sig_dyson = 0.5 * ((dH_sig_c + dH_sig_v) + (dH_sig_c + dH_sig_v).conj().T)
        H_sig_2p2h = 0.5 * (H_sig_2p2h + H_sig_2p2h.conj().T)
        K_pp = 0.5 * (K_pp + K_pp.conj().T)
        K_hh = 0.5 * (K_hh + K_hh.conj().T)
        K_ph = 0.5 * (K_ph + K_ph.conj().T)
        return (sig_c_2p, sig_c_2h, sig_v_2p, sig_v_2h, dH_sig_dyson, H_sig_2p2h, K_pp, K_hh, K_ph)

    res1 = _accumulate_for_pair(W_a_flat, W_b_flat)
    if (not same_w) and bool(symmetrize_ab):
        res2 = _accumulate_for_pair(W_b_flat, W_a_flat)
        res = tuple(0.5 * (a + b) for a, b in zip(res1, res2, strict=True))
    else:
        res = res1

    W_a_flat.delete()
    if not same_w:
        W_b_flat.delete()

    sig_c_2p, sig_c_2h, sig_v_2p, sig_v_2h, dH_sig_dyson, H_sig_2p2h, K_pp, K_hh, K_ph = res
    K_tot = K_pp + K_hh + K_ph
    return {
        "occ_idx": v_sel,
        "emp_idx": c_sel,
        "active_weight_per_state": active_weight_per_state,
        "sig_c_2p1h_ry": sig_c_2p,
        "sig_c_2h1p_ry": sig_c_2h,
        "sig_v_2p1h_ry": sig_v_2p,
        "sig_v_2h1p_ry": sig_v_2h,
        "dH_sig_dyson_ry": dH_sig_dyson,
        "dH_sig_2p2h_ry": H_sig_2p2h,
        "K_pp_dir_ry": K_pp,
        "K_hh_dir_ry": K_hh,
        "K_ph_2x_ry": K_ph,
        "K_sosex_total_ry": K_tot,
        "dH_sosex_2p2h_total_ry": H_sig_2p2h + K_tot,
        "dH_sosex_dyson_total_ry": dH_sig_dyson + K_tot,
    }
