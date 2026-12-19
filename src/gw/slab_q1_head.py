"""2D slab first-shell q1-anchored Padé-turnover q -> 0 head helper.

Extracts the exact macroscopic G = G' = 0 reducible polarizability on the
first nonzero coarse in-plane q-shell q_1 directly from Stage 2's already-
computed screened interaction W^c(q_1, z = 0) and Stage 1's bare long-range
ISDF row F_0(q_1)_mu = zeta_{q_1}(mu, G = 0) / sqrt(Omega):

    u_0(q_1) = V(q_1)^+ F_0(q_1)^H
    chi_00^red(q_1, 0) = u_0(q_1)^H W^c(q_1, 0) u_0(q_1)
    eps_00^-1(q_1, 0)  = 1 + v_2D(q_1) * chi_00^red(q_1, 0)

with zero extra DFT runs, zero extra dipole matrix elements, and zero
dense N_mu x N_mu materialization (solving V(q_1) u_0 = F_0^H via a
face-sharded preconditioned CG on the single 2D P('x','y') matrix V(q_1)
and contracting u_0 directly against the tangential pole factor b(q_1)).

Two causal, Herglotz-passive 2D mini-BZ turnover models are supported:

* ``pade_chi`` — direct supercell G=G'=0 effective polarizability Padé:
      chi_00^eff(q, z) = (q^T S_eff(z) q) / (1 + lambda_0 * q_par^2)
  with lambda_0 >= 0 anchored to exact chi_00^eff(q_1, 0).
* ``sheet_2d`` — vacuum-independent 2D sheet polarizability + exact G_z != 0
  slab depolarization:
      chi_2D(q, z) = L_z * (q^T S_eff(z) q) / (1 + lambda_2D * q_par^2),
      W_00(q, z)   = v_2D(q) + (v_2D(q)^2 / L_z) * chi_2D(q, z)
                               / (1 - (4*pi / q_par) * chi_2D(q, z))
  with lambda_2D >= 0 anchored to exact chi_00^red(q_1, 0).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os

import jax
import jax.numpy as jnp
import numpy as np

from common.log import get_logger

log = get_logger(__name__)

SLAB_Q0_PADE_MODES = ("off", "pade_chi", "sheet_2d")


@dataclass(frozen=True)
class SlabQ1Anchor:
    """First-shell q_1 screening measurement and fitted 2D Padé turnover."""

    mode: str                 # "pade_chi" | "sheet_2d"
    q1_frac: tuple[float, float, float]
    q1_cart: tuple[float, float, float]
    q1_bohr: float
    v2d_q1: float
    L_z_bohr: float
    r_check: float            # v_2D(q_1) * Re(F_0 @ u_0), ideal == 1.0
    cg_rel_res: float
    chi00_red_q1_0: float
    eps_inv_q1_0: float
    eps_m_q1_0: float
    eps_m_lin_q1_0: float
    chi_eff_q1_0: float
    chi_lin_q1_0: float
    lambda_bohr2: float
    d_eff_bohr: float
    used_fallback: bool = False
    fallback_reason: str = ""


def resolve_slab_q0_pade_mode(config=None) -> str:
    """Resolve active 2D slab q -> 0 turnover mode (``off`` | ``pade_chi`` | ``sheet_2d``)."""
    env = str(os.environ.get("LORRAX_SLAB_Q0_PADE", "") or "").strip().lower()
    if env:
        if env not in SLAB_Q0_PADE_MODES:
            raise ValueError(
                f"GATE slab_q0_pade_mode: LORRAX_SLAB_Q0_PADE={env!r} invalid; "
                f"expected one of {SLAB_Q0_PADE_MODES}.")
        return env
    head = getattr(config, "head", None) if config is not None else None
    cfg_val = getattr(head, "slab_q0_pade", None)
    if cfg_val is not None:
        s = str(cfg_val).strip().lower()
        if s in SLAB_Q0_PADE_MODES:
            return s
        raise ValueError(
            f"GATE slab_q0_pade_mode: slab_q0_pade={cfg_val!r} invalid; "
            f"expected one of {SLAB_Q0_PADE_MODES}.")
    return "off"


def slab_v2d_bare(q_par: float, zc: float) -> float:
    """Bare 2D Ismail-Beigi G=0 Coulomb kernel ``8*pi/q^2 * (1 - exp(-q*zc))`` (Ry*bohr^3)."""
    q = float(q_par)
    if q <= 1.0e-14:
        return 0.0
    return float((8.0 * np.pi / (q * q)) * (1.0 - np.exp(-q * float(zc))))


def wrap_q_first_bz(q_frac: np.ndarray, bvec: np.ndarray) -> np.ndarray:
    """Return shortest-norm periodic image of fractional ``q_frac`` in Cartesian (1/bohr)."""
    qf = np.asarray(q_frac, dtype=np.float64).reshape(3)
    qf = qf - np.rint(qf)
    best = qf @ bvec
    best_n2 = float(np.dot(best, best))
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                cand = (qf + np.array([i, j, k], dtype=np.float64)) @ bvec
                n2 = float(np.dot(cand, cand))
                if n2 < best_n2 - 1.0e-14:
                    best = cand
                    best_n2 = n2
    return best


def find_first_shell_q1(q_irr_frac: np.ndarray, bvec: np.ndarray) -> tuple[int, np.ndarray, float] | None:
    """Find the smallest nonzero in-plane IBZ q-point ``(idx, q1_cart, |q1_par|)``."""
    qs = np.asarray(q_irr_frac, dtype=np.float64).reshape(-1, 3)
    b = np.asarray(bvec, dtype=np.float64).reshape(3, 3)
    best_idx = -1
    best_cart = None
    best_norm = np.inf
    for i in range(qs.shape[0]):
        qc = wrap_q_first_bz(qs[i], b)
        if abs(float(qc[2])) > 1.0e-8:
            continue
        qpar = float(np.hypot(qc[0], qc[1]))
        if qpar <= 1.0e-8:
            continue
        if qpar < best_norm - 1.0e-12:
            best_norm = qpar
            best_idx = i
            best_cart = qc
    if best_idx < 0 or best_cart is None:
        return None
    return int(best_idx), best_cart, float(best_norm)


def fit_slab_pade_turnover(
    q1_frac,
    q1_cart,
    *,
    v2d_q1: float,
    L_z_bohr: float,
    S_eff_0: np.ndarray,
    chi00_red_q1_0: float,
    r_check: float = 1.0,
    cg_rel_res: float = 0.0,
    mode: str = "pade_chi",
) -> SlabQ1Anchor:
    """Fit causal non-negative 2D Padé turnover ``lambda_bohr2`` from exact ``q_1`` screening."""
    mode_s = str(mode).strip().lower()
    if mode_s not in ("pade_chi", "sheet_2d"):
        raise ValueError(f"Unsupported 2D Padé mode {mode!r}; expected 'pade_chi' or 'sheet_2d'")
    qf = tuple(float(x) for x in np.asarray(q1_frac, dtype=np.float64).reshape(3))
    qc = np.asarray(q1_cart, dtype=np.float64).reshape(3)
    q1 = float(np.hypot(qc[0], qc[1]))
    q1_sq = q1 * q1
    S0 = np.real(np.asarray(S_eff_0, dtype=np.complex128).reshape(3, 3))
    chi_lin = float(qc @ S0 @ qc)
    chi_red = float(np.real(chi00_red_q1_0))
    eps_inv = 1.0 + float(v2d_q1) * chi_red
    eps_m_lin = 1.0 - float(v2d_q1) * chi_lin

    def _fallback(reason: str, *, eps_m: float = 1.0, chi_eff: float = 0.0) -> SlabQ1Anchor:
        return SlabQ1Anchor(
            mode=mode_s, q1_frac=qf, q1_cart=(float(qc[0]), float(qc[1]), float(qc[2])),
            q1_bohr=q1, v2d_q1=float(v2d_q1), L_z_bohr=float(L_z_bohr),
            r_check=float(r_check), cg_rel_res=float(cg_rel_res),
            chi00_red_q1_0=chi_red, eps_inv_q1_0=eps_inv, eps_m_q1_0=eps_m,
            eps_m_lin_q1_0=eps_m_lin, chi_eff_q1_0=chi_eff, chi_lin_q1_0=chi_lin,
            lambda_bohr2=0.0, d_eff_bohr=0.0, used_fallback=True, fallback_reason=reason,
        )

    if not (np.isfinite(eps_inv) and 0.0 < eps_inv < 1.0):
        return _fallback(f"non-insulating eps_inv(q1)={eps_inv:.4g}")
    if not (np.isfinite(chi_lin) and chi_lin < -1.0e-14):
        return _fallback(f"non-negative S_eff(0) quadratic form chi_lin={chi_lin:.4g}")
    if not (np.isfinite(r_check) and 0.85 <= r_check <= 1.15):
        return _fallback(f"bare G=0 projection check r_check={r_check:.4f} outside [0.85, 1.15]")

    eps_m = 1.0 / eps_inv
    chi_eff = chi_red / eps_inv  # < 0
    if mode_s == "pade_chi":
        ratio = chi_lin / chi_eff
        lam = max(0.0, (ratio - 1.0) / q1_sq)
        return SlabQ1Anchor(
            mode=mode_s, q1_frac=qf, q1_cart=(float(qc[0]), float(qc[1]), float(qc[2])),
            q1_bohr=q1, v2d_q1=float(v2d_q1), L_z_bohr=float(L_z_bohr),
            r_check=float(r_check), cg_rel_res=float(cg_rel_res),
            chi00_red_q1_0=chi_red, eps_inv_q1_0=eps_inv, eps_m_q1_0=eps_m,
            eps_m_lin_q1_0=eps_m_lin, chi_eff_q1_0=chi_eff, chi_lin_q1_0=chi_lin,
            lambda_bohr2=float(lam), d_eff_bohr=float(np.sqrt(lam)),
        )

    # mode_s == "sheet_2d":
    # L_z * chi_00^red = chi_2D / (1 - (4*pi/q1) * chi_2D)
    # => chi_2D = (L_z * chi_red) / (1 + (4*pi/q1) * L_z * chi_red)
    lz_chi_red = float(L_z_bohr) * chi_red
    sheet_denom = 1.0 + (4.0 * np.pi / q1) * lz_chi_red
    if not (np.isfinite(sheet_denom) and sheet_denom > 1.0e-6):
        return _fallback(
            f"finite-thickness sheet_denom={sheet_denom:.4g} <= 0 at q1={q1:.4f}",
            eps_m=eps_m, chi_eff=chi_eff,
        )
    chi_2d_q1 = lz_chi_red / sheet_denom
    chi_2d_lin = float(L_z_bohr) * chi_lin
    ratio_2d = chi_2d_lin / chi_2d_q1
    lam = max(0.0, (ratio_2d - 1.0) / q1_sq)
    return SlabQ1Anchor(
        mode=mode_s, q1_frac=qf, q1_cart=(float(qc[0]), float(qc[1]), float(qc[2])),
        q1_bohr=q1, v2d_q1=float(v2d_q1), L_z_bohr=float(L_z_bohr),
        r_check=float(r_check), cg_rel_res=float(cg_rel_res),
        chi00_red_q1_0=chi_red, eps_inv_q1_0=eps_inv, eps_m_q1_0=eps_m,
        eps_m_lin_q1_0=eps_m_lin, chi_eff_q1_0=chi_eff, chi_lin_q1_0=chi_lin,
        lambda_bohr2=float(lam), d_eff_bohr=float(np.sqrt(lam)),
    )


@lru_cache(maxsize=8)
def _face_pcg_solve_program(mesh_xy, n_mu: int):
    """Matrix-free face-sharded damped PCG solver for ``(V + reg*I) u = rhs`` on ``P('x','y')``."""
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import ordered_psum

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    rx, ry = int(n_mu) // px, int(n_mu) // py
    rep = NamedSharding(mesh_xy, P())

    def _diag_and_matvec(v_loc, rhs_full, active_full, reg_rel, max_iter, rtol):
        ix, iy = jax.lax.axis_index("x"), jax.lax.axis_index("y")
        r0, c0 = ix * rx, iy * ry
        rows = r0 + jnp.arange(rx)
        cols = c0 + jnp.arange(ry)
        # Diagonal of V (replicated via psum)
        d_mask = (rows[:, None] == cols[None, :])
        d_part = jnp.zeros((n_mu,), dtype=jnp.float64).at[rows].add(
            jnp.sum(jnp.where(d_mask, jnp.real(v_loc), 0.0), axis=1)
        )
        diag_v = ordered_psum(d_part, ("x", "y"))
        v_scale = jnp.maximum(jnp.max(jnp.abs(diag_v)), 1.0e-30)
        reg = reg_rel * v_scale
        inv_m = jnp.where(active_full, 1.0 / jnp.maximum(jnp.abs(diag_v) + reg, reg), 0.0)

        def matvec(x_full):
            x_y = jax.lax.dynamic_slice_in_dim(x_full, c0, ry, axis=0)
            y_loc = ordered_psum(v_loc @ x_y, "y")
            y_full = jnp.zeros((n_mu,), dtype=jnp.complex128).at[rows].set(y_loc)
            y_full = ordered_psum(y_full, "x")
            return jnp.where(active_full, y_full + reg * x_full, 0.0)

        b = jnp.where(active_full, rhs_full, 0.0)
        b_norm = jnp.sqrt(jnp.maximum(jnp.real(jnp.vdot(b, b)), 1.0e-300))
        x0 = jnp.zeros_like(b)
        r0_v = b
        z0 = inv_m * r0_v
        p0 = z0
        rz0 = jnp.real(jnp.vdot(r0_v, z0))

        def cond(state):
            k, _x, r, _z, _p, rz = state
            r_norm = jnp.sqrt(jnp.maximum(jnp.real(jnp.vdot(r, r)), 0.0))
            return (k < max_iter) & (r_norm > rtol * b_norm) & (rz > 1.0e-300)

        def body(state):
            k, x, r, z, p, rz = state
            Ap = matvec(p)
            pAp = jnp.real(jnp.vdot(p, Ap))
            alpha = jnp.where(pAp > 1.0e-300, rz / pAp, 0.0)
            x_new = x + alpha * p
            r_new = r - alpha * Ap
            z_new = inv_m * r_new
            rz_new = jnp.real(jnp.vdot(r_new, z_new))
            beta = jnp.where(rz > 1.0e-300, rz_new / rz, 0.0)
            p_new = z_new + beta * p
            return (k + 1, x_new, r_new, z_new, p_new, rz_new)

        _k, x_fin, r_fin, _z, _p, _rz = jax.lax.while_loop(
            cond, body, (jnp.int32(0), x0, r0_v, z0, p0, rz0))
        rel_res = jnp.sqrt(jnp.maximum(jnp.real(jnp.vdot(r_fin, r_fin)), 0.0)) / b_norm
        return x_fin, rel_res

    @jax.jit(out_shardings=(rep, rep))
    def solve(v_face, rhs_full, active_full):
        return shard_map(
            _diag_and_matvec,
            mesh=mesh_xy,
            in_specs=(P("x", "y"), P(), P(), P(), P(), P()),
            out_specs=(P(), P()),
            check_vma=False,
        )(v_face, rhs_full, active_full,
          jnp.float64(1.0e-8), jnp.int32(400), jnp.float64(1.0e-10))

    return solve


@lru_cache(maxsize=8)
def _tangential_q1_chi00_program(mesh_xy, ordered: bool):
    """Evaluate exact stabilizer-averaged ``u0^H W^c(q1, 0) u0`` without materializing W^c."""
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import ordered_psum

    rep = NamedSharding(mesh_xy, P())

    def _eval_local(b_loc, poles_all, counts_all, u_all, perms_all, phases_all, anti_all):
        b0 = b_loc[0]  # (m_loc, k_loc)
        m_loc, k_loc = b0.shape
        ix, iy = jax.lax.axis_index("x"), jax.lax.axis_index("y")
        m0, k0 = ix * m_loc, iy * k_loc
        p_loc = jax.lax.dynamic_slice_in_dim(poles_all[0], k0, k_loc, axis=0)
        active = (k0 + jnp.arange(k_loc)) < counts_all[0]
        # At z = 0:
        #   TRS-even: W^c(0) = -b diag(1/Lambda) b^H
        #   Ordered:  D+(0) = -1/(2 Lambda), D-(0) = +1/(2 Lambda)
        #             W^c(0) = -b diag(1/(2 Lambda)) b^H - [b diag(1/(2 Lambda)) b^H]^T
        w_even = jnp.where(active, -1.0 / jnp.maximum(p_loc, 1.0e-300), 0.0)
        n_ops = int(perms_all.shape[0])
        inv_n = 1.0 / float(n_ops)
        b0_conj = jnp.conj(b0)

        def step(g, acc):
            pg = perms_all[g]
            ph = phases_all[g]
            is_anti = anti_all[g]
            # Source map pg[dst] = src with Bloch phase exp(2*pi*i*q.(L_x - L_y)):
            #   unitary:     W_out[r,c] = ph[r] W_in[pg[r], pg[c]] conj(ph[c])
            #                => u^H W_out u = v^H W_in v, v[pg[r]] += conj(ph[r]) * u[r]
            #   antiunitary: W_out[r,c] = conj(ph[r]) W_in^T[pg[r], pg[c]] ph[c]
            #                => u^H W_out u = v^H W_in^T v, v[pg[r]] += ph[r] * u[r]
            u_weighted = jnp.where(is_anti, ph, jnp.conj(ph)) * u_all
            v_g = jnp.zeros_like(u_all).at[pg].add(u_weighted)
            vx = jax.lax.dynamic_slice_in_dim(v_g, m0, m_loc, axis=0)
            # direct: v^H b diag(w) b^H v = sum_k w_k |b^H v|_k^2
            c_dir = ordered_psum(jnp.conj(vx) @ b0, "x")
            # transpose: v^H (b diag(w) b^H)^T v = v^H (b^* diag(w) b^T) v
            c_tr = ordered_psum(jnp.conj(vx) @ b0_conj, "x")
            if not ordered:
                val_dir = jnp.sum(w_even * (jnp.real(c_dir) ** 2 + jnp.imag(c_dir) ** 2))
                val_tr = jnp.sum(w_even * (jnp.real(c_tr) ** 2 + jnp.imag(c_tr) ** 2))
                term = jnp.where(is_anti, val_tr, val_dir)
            else:
                val_dir = 0.5 * jnp.sum(w_even * (jnp.real(c_dir) ** 2 + jnp.imag(c_dir) ** 2))
                val_tr = 0.5 * jnp.sum(w_even * (jnp.real(c_tr) ** 2 + jnp.imag(c_tr) ** 2))
                term = val_dir + val_tr
            return acc + inv_n * term

        total = jax.lax.fori_loop(0, n_ops, step, jnp.float64(0.0))
        return ordered_psum(total, "y")

    @jax.jit(out_shardings=rep)
    def run(b, poles, counts, u_all, perms, phases, anti):
        return shard_map(
            _eval_local,
            mesh=mesh_xy,
            in_specs=(P(None, "x", "y"), P(), P(), P(), P(), P(), P()),
            out_specs=P(),
            check_vma=False,
        )(b, poles, counts, u_all, perms, phases, anti)

    return run


def _q1_stabilizer_tables(meta, header, q1_frac: np.ndarray):
    """Packed centroid permutations, umklapp phases, and antiunitary flags for ``G_{q1}``."""
    basis = meta.mu_basis
    qt, operations = header["qirr"], header["operations"]
    nsp = int(qt["n_sym_spatial"])
    rot = np.asarray(operations["rotation"], dtype=np.float64)
    active = np.unique(np.asarray(operations["authorized_rows"], dtype=np.int32))
    qf = np.asarray(q1_frac, dtype=np.float64).reshape(3)

    sym_perm_packed = basis.layout.axis.pack_permutations_host(
        np.asarray(qt["sym_perm"], dtype=np.int32), require_local=False)
    L_packed = basis.layout.axis.pack_host(
        np.asarray(qt["L_table"], dtype=np.int32), axis=1, fill_value=0)
    n_can = int(sym_perm_packed.shape[1])

    stab_rows = []
    for row in active:
        r = int(row)
        # Matching symmetry_maps.project_little_group_operator convention:
        # operation acts on q_frac via rot[r] @ q_frac (antiunitary rows already
        # carry the -R_s sign in operations["rotation"]).
        q_rot = rot[r] @ qf
        diff = q_rot - qf
        if np.all(np.abs(diff - np.rint(diff)) < 1.0e-6):
            stab_rows.append(r)
    if not stab_rows:
        return (
            np.arange(n_can, dtype=np.int32)[None, :],
            np.ones((1, n_can), dtype=np.complex128),
            np.asarray([False], dtype=bool),
        )
    stab = np.asarray(stab_rows, dtype=np.int32)
    perms = np.ascontiguousarray(sym_perm_packed[stab], dtype=np.int32)
    anti = np.ascontiguousarray(stab >= nsp, dtype=bool)
    # Umklapp phase per packed centroid: exp(i * 2*pi * q_frac . L_table[row, m])
    L_sel = np.asarray(L_packed[stab], dtype=np.float64)  # (n_ops, n_can, 3)
    dot = np.einsum("gmi,i->gm", L_sel, qf)
    phases = np.ascontiguousarray(np.exp(1j * 2.0 * np.pi * dot), dtype=np.complex128)
    return perms, phases, anti


def _extract_bare_f0_for_q(bare_payload: dict, q1_frac: np.ndarray, meta, mesh_xy) -> np.ndarray | None:
    """Extract packed 1D ``F_0(q1)_mu = zeta_{q1}(mu, G_ws) / sqrt(Omega)`` on host.

    Handles both canonical 3D ``vcoul.lr_channels`` ``gvec`` of shape
    ``(n_q, n_L, 3)`` (where the middle channel ``a0 = n_L // 2`` is the
    in-plane Wigner-Seitz head ``G_z = 0`` for each ``q``) and legacy 2D
    ``(n_L, 3)`` tables.
    """
    from common.collectives import gather_to_host, restore_from_host
    if bare_payload is None or bare_payload.get("F_spill") is None:
        return None
    q_cap = np.asarray(bare_payload["q_frac"], dtype=np.float64).reshape(-1, 3)
    gvec = np.asarray(bare_payload["gvec"], dtype=np.int64)

    # Match q1_frac mod integer reciprocal lattice vectors
    qf = np.asarray(q1_frac, dtype=np.float64).reshape(3)
    diff = q_cap - qf[None, :]
    q_hits = np.flatnonzero(np.all(np.abs(diff - np.rint(diff)) < 1.0e-6, axis=1))
    if q_hits.size == 0:
        return None
    iq_bare = int(q_hits[0])

    if gvec.ndim == 3 and gvec.shape[0] == q_cap.shape[0] and gvec.shape[2] == 3:
        # vcoul.lr_channels: gvec[q, a] = g0[q] + (a - n_z) * e_z; middle slot is G_z = 0.
        g_q = gvec[iq_bare]
        a0 = int(g_q.shape[0]) // 2
        if int(g_q[a0, 2]) != 0:
            z0_hits = np.flatnonzero(g_q[:, 2] == 0)
            if z0_hits.size != 1:
                return None
            a0 = int(z0_hits[0])
    elif gvec.ndim == 2:
        if gvec.shape[1] != 3 and gvec.shape[0] == 3:
            gvec = gvec.T
        if gvec.shape[1] != 3:
            return None
        g0_hits = np.flatnonzero(np.all(gvec == 0, axis=1))
        if g0_hits.size != 1:
            return None
        a0 = int(g0_hits[0])
    else:
        return None

    F_dev = restore_from_host(bare_payload["F_spill"])
    try:
        basis = getattr(meta, "mu_basis", None)
        F_run = basis.pack_axis(F_dev, 2) if basis is not None else F_dev
        f0_dev = F_run[iq_bare, a0, :]
        f0_host = np.asarray(gather_to_host(f0_dev), dtype=np.complex128).reshape(-1)
    finally:
        if isinstance(F_dev, jax.Array) and not F_dev.is_deleted():
            F_dev.delete()
        del F_dev
    return f0_host


def build_tangential_slab_q1_anchor(
    handle,
    header,
    V_q,
    meta,
    config,
    *,
    mesh_xy,
    wfn,
    S_eff_0: np.ndarray,
    mode: str,
) -> SlabQ1Anchor | None:
    """Measure exact static ``chi_00^red(q_1, 0)`` from tangential ``W`` and fit 2D Padé turnover."""
    from common.collectives import device_put_process_local
    from file_io.paths import resolve_interactions_path
    from file_io.tangential_store import open_tangential_model, read_tangential_matrix
    from jax.sharding import NamedSharding, PartitionSpec as P
    from symmetry_maps import QirrOperator
    from vcoul import CoulombGeometry, Slab2D
    from .restart_q_storage import deposit_bare_lr_channels, peek_bare_lr_channels
    from .v_source import VSource

    if int(getattr(meta, "sys_dim", 3) or 3) != 2:
        return None
    geom = CoulombGeometry.from_wfn(wfn)
    bvec = np.asarray(geom.bvec, dtype=np.float64)
    zc = Slab2D.truncation_half_height(geom)
    L_z = 2.0 * float(zc)

    q_full_ids = np.asarray(header["q_irr_full_idx"], dtype=np.int64)
    grid = tuple(int(x) for x in header["grid"])
    q_irr_frac = np.stack(np.unravel_index(q_full_ids, grid), axis=1) / np.asarray(grid, dtype=np.float64)[None, :]
    found = find_first_shell_q1(q_irr_frac, bvec)
    if found is None:
        return None
    iq1_store, q1_cart, q1_par = found
    q1_frac = q_irr_frac[iq1_store]
    q1_full = int(q_full_ids[iq1_store])
    v2d_q1 = slab_v2d_bare(q1_par, zc)

    bare = peek_bare_lr_channels()
    if bare is None:
        search_dirs: list[str] = []
        h_path = handle.get("path") if isinstance(handle, dict) else None
        if h_path:
            # Handle lives at <tmp_dir>/screening/<subdir>/model.h5; walk up to <tmp_dir>.
            cand_tmp = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(str(h_path)))))
            if cand_tmp:
                search_dirs.append(cand_tmp)
        default_tmp = os.path.join(getattr(config, "input_dir", "") or ".", "tmp")
        if os.path.abspath(default_tmp) not in [os.path.abspath(d) for d in search_dirs]:
            search_dirs.append(default_tmp)
        n_rmu_val = int(meta.n_rmu) if getattr(meta, "n_rmu", None) is not None else None
        for tmp_dir in search_dirs:
            cand = resolve_interactions_path(tmp_dir, n_rmu=n_rmu_val, for_write=False)
            if cand:
                from file_io.restart_bundle import read_bare_lr_channels
                bare = read_bare_lr_channels(cand, mesh=mesh_xy)
                if bare is not None:
                    deposit_bare_lr_channels(bare)
                    break
    if bare is None:
        log.debug("  slab q1 anchor: no bare LR channels available; skipping Padé turnover")
        return None

    f0_host = _extract_bare_f0_for_q(bare, q1_frac, meta, mesh_xy)
    if f0_host is None:
        log.debug("  slab q1 anchor: G=0 channel not found in bare LR payload; skipping")
        return None

    # Fetch single 2D face V(q1)
    v_op = QirrOperator.of(V_q)
    v_src = VSource.of(v_op.values)
    v_hits = np.flatnonzero(np.asarray(v_op.full_rows, dtype=np.int64) == q1_full)
    _owns_vq1 = False
    if v_hits.size == 1:
        iq1_v = int(v_hits[0])
        if v_src.is_resident:
            v_q1 = v_op.values[iq1_v]
        else:
            v_q1 = v_src.read_1q(iq1_v, mesh_xy)[0]
            _owns_vq1 = True
    elif v_src.is_resident:
        v_q1 = v_op.unfold(mesh_xy, rows=np.asarray([q1_full], dtype=np.int32))[0]
        _owns_vq1 = True
    else:
        log.debug(
            "  slab q1 anchor: q1_full=%d not in non-resident V_q wedge; falling back to pure_s",
            q1_full,
        )
        return None

    n_mu = int(v_q1.shape[-1])
    if f0_host.shape[0] != n_mu:
        if _owns_vq1 and isinstance(v_q1, jax.Array) and not v_q1.is_deleted():
            v_q1.delete()
        log.debug("  slab q1 anchor: F_0 length %d != V_q extent %d; skipping", f0_host.shape[0], n_mu)
        return None

    rep_sh = NamedSharding(mesh_xy, P())
    active_mask = np.asarray(meta.mu_basis.active_mask, dtype=bool)
    rhs_dev = device_put_process_local(np.ascontiguousarray(np.conj(f0_host), dtype=np.complex128), rep_sh)
    act_dev = device_put_process_local(np.ascontiguousarray(active_mask, dtype=bool), rep_sh)
    try:
        u0_dev, rel_res_dev = _face_pcg_solve_program(mesh_xy, n_mu)(v_q1, rhs_dev, act_dev)
        u0_host = np.asarray(jax.device_get(u0_dev), dtype=np.complex128)
        cg_rel_res = float(np.asarray(jax.device_get(rel_res_dev)))
    finally:
        if _owns_vq1 and isinstance(v_q1, jax.Array) and not v_q1.is_deleted():
            v_q1.delete()

    r_check = float(v2d_q1 * np.real(np.dot(f0_host, u0_host)))

    # Read ONLY the single q_1 row from the tangential store and contract u_0^H W^c(q_1, 0) u_0
    ordered = str(header.get("representation", "")) != "scalar-trs-even-s"
    with open_tangential_model(handle["path"], mesh_xy=mesh_xy) as io:
        b1, poles1, counts1 = read_tangential_matrix(io, (iq1_store, iq1_store + 1), meta=meta, header=header)
    perms, phases, anti = _q1_stabilizer_tables(meta, header, q1_frac)
    perms_dev = device_put_process_local(perms, rep_sh)
    phases_dev = device_put_process_local(phases, rep_sh)
    anti_dev = device_put_process_local(anti, rep_sh)
    try:
        chi_red_dev = _tangential_q1_chi00_program(mesh_xy, ordered)(
            b1, poles1, counts1, u0_dev, perms_dev, phases_dev, anti_dev)
        chi00_red_0 = float(np.asarray(jax.device_get(chi_red_dev)))
    finally:
        for arr in (b1, poles1, counts1, u0_dev, rhs_dev, act_dev, perms_dev, phases_dev, anti_dev):
            if isinstance(arr, jax.Array) and not arr.is_deleted():
                arr.delete()

    anchor = fit_slab_pade_turnover(
        q1_frac, q1_cart,
        v2d_q1=v2d_q1, L_z_bohr=L_z, S_eff_0=S_eff_0,
        chi00_red_q1_0=chi00_red_0, r_check=r_check, cg_rel_res=cg_rel_res,
        mode=mode,
    )
    if jax.process_index() == 0:
        log.debug(
            f"  slab q1 anchor ({anchor.mode}): q1={anchor.q1_bohr:.4f} bohr^-1, "
            f"r_check={anchor.r_check:.5f}, cg_res={anchor.cg_rel_res:.2e}, "
            f"eps_M(q1)={anchor.eps_m_q1_0:.3f} (linear={anchor.eps_m_lin_q1_0:.3f}), "
            f"lambda={anchor.lambda_bohr2:.3f} bohr^2 (d_eff={anchor.d_eff_bohr:.2f} bohr)"
            + (f" [FALLBACK: {anchor.fallback_reason}]" if anchor.used_fallback else "")
        )
    return anchor
