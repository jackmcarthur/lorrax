"""Dynamical direct BSE kernel, pole-window diagnostics, and real-PCG orbital response.

Every spatial contraction is 2D-mesh-native (``P(None, 'x', 'y')`` / ``P('x', 'y', None, None, None)``)
and reuses LORRAX's fused zero-HBM k-convolution W-term (:func:`bse.bse_stack_matvec.make_w_term`)
and distributed SUMMA (:func:`distrib_la.panel_matmul`).

Key algebraic identities exploited here:
1. **Broken-TRS R-space conjugation**: For ``scalar-ordered-ph`` tangential models,
   ``W_{c,+}(q, tau)`` is Hermitian for real ``tau >= 0``, so
   ``W_{c,-}(q, tau) = W_{c,+}(-q, tau)^T`` transforms to
   ``W_{c,-}(R, tau) = conj(W_{c,+}(R, tau))`` identically in R-space.
2. **Halved-MVM Omega-independent Rayleigh-Ritz**: Since ``K_-(tau)^H = K_+(tau)``,
   computing ``M_+(tau)_{ab} = <V_tau X_a | K_+(tau) | C_tau X_b>`` once per Laplace
   node yields the exact Hermitian dynamical correction
   ``dH_dyn(Omega)_{ab} = sum_l w_l exp((Omega - E_ref) tau_l) [M_+(tau_l)_{ab} + conj(M_+(tau_l)_{ba})] + M_0_{ab}``
   for any excitation energy ``Omega`` at zero extra GPU cost.
3. **Real-inner-product PCG**: Solves the R-linear SPD full-BSE static response
   ``F(X) = A X + B conj(X) = h_rhs`` directly using ``Re<u, v>``, with optional
   low-rank subspace vertex corrections ``F_corr = F_stat + U dH U^H``.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math
from typing import Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local, gather_to_host, rank0_read
from common.log import get_logger
from common.units import RYD_TO_EV
from distrib_la import eigh_local
from file_io.commit_state import assert_committed, open_h5_settled
from file_io.slab_io import SlabIO
from runtime.padding import padded_axis, padded_mu_extent
from symmetry_maps import QirrOperator, QirrTables

from .bse_io import make_w_densifier
from .bse_stack_matvec import make_w_term

log = get_logger(__name__)

DEFAULT_POLE_WINDOWS_EV: tuple[tuple[float, float], ...] = (
    (0.0, 4.0),
    (4.0, 8.0),
    (8.0, 15.0),
    (15.0, 30.0),
    (30.0, 80.0),
    (80.0, float("inf")),
)

__all__ = [
    "DEFAULT_POLE_WINDOWS_EV",
    "load_tangential_pole_model",
    "laplace_quadrature_nodes",
    "synthesize_w_q_plus",
    "synthesize_w_r_plus",
    "synthesize_w_q_imag_freq",
    "dynamical_direct_subspace_rr",
    "dynamical_direct_matvec",
    "solve_nonlinear_subspace",
    "screening_sensitivity_and_pole_windows",
    "solve_orbital_response_pcg",
    "solve_orbital_response_minres",
    "orbital_spectral_moments",
]


def _bse_kgrid(bse_data: dict) -> tuple[int, int, int]:
    if "kgrid" in bse_data:
        return tuple(int(v) for v in bse_data["kgrid"])
    return (int(bse_data["nkx"]), int(bse_data["nky"]), int(bse_data["nkz"]))


# ---------------------------------------------------------------------------
# Sharded inner-product & vector algebra helpers on P(None, 'x', 'y', None)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def _subspace_gram_program(mesh_xy: Mesh):
    """Compute ``G[a, b] = <U_a | V_b>`` for ``(m, nc, nv, nk)`` stacks at ``P(None,'x','y',None)``."""
    spec = P(None, "x", "y", None)

    def _local(u, v):
        part = jnp.einsum("acvk,bcvk->ab", jnp.conj(u), v)
        return lax.psum(part, ("x", "y"))

    return jax.jit(
        shard_map(_local, mesh=mesh_xy, in_specs=(spec, spec), out_specs=P(), check_vma=False),
        out_shardings=NamedSharding(mesh_xy, P()),
    )


@lru_cache(maxsize=16)
def _real_vdot_program(mesh_xy: Mesh):
    """Real inner product ``Re <u | v>`` on ``(1, nc, nv, nk)`` at ``P(None,'x','y',None)``."""
    spec = P(None, "x", "y", None)

    def _local(u, v):
        part = jnp.sum(jnp.real(jnp.conj(u) * v))
        return lax.psum(part, ("x", "y"))

    return jax.jit(
        shard_map(_local, mesh=mesh_xy, in_specs=(spec, spec), out_specs=P(), check_vma=False),
        out_shardings=NamedSharding(mesh_xy, P()),
    )


@lru_cache(maxsize=16)
def _scale_cv_exp_program(mesh_xy: Mesh):
    """Apply ``exp(alpha_c * (eps_c - ref_c) + alpha_v * (eps_v - ref_v))`` to ``X (b,c,v,k)``."""
    sh_x = NamedSharding(mesh_xy, P(None, "x", "y", None))
    sh_e = NamedSharding(mesh_xy, P(None, None))
    rep = NamedSharding(mesh_xy, P())

    def _fn(X, eps_c, eps_v, alpha_c, ref_c, alpha_v, ref_v):
        # eps_c: (nk, nc_pad), eps_v: (nk, nv_pad) -> X: (b, nc_pad, nv_pad, nk)
        fc = jnp.exp(alpha_c * (eps_c.T - ref_c))   # (nc_pad, nk)
        fv = jnp.exp(alpha_v * (eps_v.T - ref_v))   # (nv_pad, nk)
        return X * (fc[None, :, None, :] * fv[None, None, :, :])

    return jax.jit(
        _fn,
        in_shardings=(sh_x, sh_e, sh_e, rep, rep, rep, rep),
        out_shardings=sh_x,
    )


@lru_cache(maxsize=16)
def _apply_subspace_corr_program(mesh_xy: Mesh):
    """Apply ``U^H X`` -> ``dH @ (U^H X)`` -> ``U @ (...)`` on ``P(None,'x','y',None)``."""
    spec = P(None, "x", "y", None)

    def _local(x, u_sub, dh):
        # x: (1, nc_x, nv_y, nk), u_sub: (m, nc_x, nv_y, nk), dh: (m, m)
        proj = lax.psum(jnp.einsum("mcvk,bcvk->mb", jnp.conj(u_sub), x), ("x", "y"))
        coeff = dh @ proj
        return jnp.einsum("mb,mcvk->bcvk", coeff, u_sub)

    return jax.jit(
        shard_map(_local, mesh=mesh_xy, in_specs=(spec, spec, P()), out_specs=spec, check_vma=False),
        out_shardings=NamedSharding(mesh_xy, spec),
    )


# ---------------------------------------------------------------------------
# Tangential pole-model loading & distributed synthesis
# ---------------------------------------------------------------------------

def load_tangential_pole_model(
    model_path: str,
    mesh_xy: Mesh,
    *,
    mu_pad: Optional[int] = None,
) -> dict:
    """Load a finalized or downfolded scalar tangential ``model.h5`` onto ``mesh_xy``.

    Returns a plain dictionary holding ``b_irr (n_q_irr, mu_pad, K_pad)`` at
    ``P(None, 'x', 'y')``, host ``poles2`` and ``K``, ``qirr`` (:class:`QirrTables`),
    ``representation``, and ``kgrid``.
    """
    def _read_meta():
        with open_h5_settled(model_path, "r") as f:
            assert_committed(f, path=model_path)
            raw = f["header_json"][()]
            hdr = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
            pkey = "poles2_ry2" if "poles2_ry2" in f else "poles2"
            poles2 = np.asarray(f[pkey][:], dtype=np.float64)
            if "Kmax" not in hdr:
                hdr["Kmax"] = int(poles2.shape[1])
            return hdr, poles2.tolist()

    header, poles2_list = rank0_read(model_path, stage="bse_dyn.load_model_hdr", read=_read_meta)
    poles2_host = np.asarray(poles2_list, dtype=np.float64)
    rep_name = str(header["representation"])
    if rep_name not in ("scalar-trs-even-s", "scalar-ordered-ph"):
        raise ValueError(
            f"GATE bse_dyn_representation: got {rep_name!r} in {model_path}; "
            "want 'scalar-trs-even-s' or 'scalar-ordered-ph'."
        )
    mu_log = int(header["n_mu_logical"])
    mu_carrier = int(padded_mu_extent(mu_log, mesh_xy) if mu_pad is None else mu_pad)
    if mu_carrier < mu_log:
        raise ValueError(f"mu_pad={mu_carrier} < n_mu_logical={mu_log}")
    n_q_irr = int(header["n_q_irr"])
    k_counts = np.asarray(header["K"], dtype=np.int64)
    k_max = int(header["Kmax"])
    kgrid = tuple(int(v) for v in header["grid"])

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    k_div = int(np.lcm(px, py))
    k_pad = int(padded_axis(max(1, k_max), k_div, name="bse_dyn_K").carrier)

    with SlabIO(model_path, mode="r", mesh=mesh_xy) as io:
        b_4d = io.read_slab(
            "factor",
            shape=(n_q_irr, mu_carrier, 1, k_pad),
            valid_shape=(n_q_irr, mu_log, 1, k_max),
            offset=(0, 0, 0, 0),
            dtype=np.complex128,
            mesh=mesh_xy,
            partition_spec=P(None, "x", None, "y"),
        )
    b_irr = b_4d[:, :, 0, :] * 1.0
    if b_4d is not b_irr and not b_4d.is_deleted():
        b_4d.delete()

    poles2_pad = np.ones((n_q_irr, k_pad), dtype=np.float64)
    if k_max > 0:
        poles2_pad[:, :k_max] = poles2_host[:, :k_max]
    omega_pad = np.sqrt(np.maximum(poles2_pad, 1e-30))
    active_mask = np.arange(k_pad)[None, :] < k_counts[:, None]

    qt = header["qirr"]
    sym_perm = np.asarray(qt["sym_perm"], dtype=np.int32)
    l_table = np.asarray(qt["L_table"], dtype=np.int32)
    # Pad sym_perm and L_table to mu_carrier (identity on pad slots)
    if sym_perm.shape[1] < mu_carrier:
        n_sym = sym_perm.shape[0]
        sp_pad = np.tile(np.arange(mu_carrier, dtype=np.int32)[None, :], (n_sym, 1))
        sp_pad[:, :mu_log] = sym_perm[:, :mu_log]
        lt_pad = np.zeros((n_sym, mu_carrier, 3), dtype=np.int32)
        lt_pad[:, :mu_log, :] = l_table[:, :mu_log, :]
        sym_perm, l_table = sp_pad, lt_pad

    qirr = QirrTables(
        irr_idx_q=np.asarray(qt["irr_idx_q"], dtype=np.int32),
        sym_idx_q=np.asarray(qt["sym_idx_q"], dtype=np.int32),
        q_irr_frac=np.asarray(qt["q_irr_frac"], dtype=np.float64),
        sym_perm=sym_perm,
        L_table=l_table,
        n_sym_spatial=int(qt["n_sym_spatial"]),
    )

    return {
        "model_path": model_path,
        "representation": rep_name,
        "ordered": (rep_name == "scalar-ordered-ph"),
        "b_irr": b_irr,
        "poles2": poles2_pad,
        "omega": omega_pad,
        "active": active_mask,
        "K": k_counts,
        "Kmax": k_max,
        "K_pad": k_pad,
        "n_mu_logical": mu_log,
        "mu_pad": mu_carrier,
        "n_q_irr": n_q_irr,
        "kgrid": kgrid,
        "qirr": qirr,
        "q_irr_full_idx": np.asarray(header["q_irr_full_idx"], dtype=np.int64),
    }


@lru_cache(maxsize=16)
def _synth_gram_face_program(mesh_xy: Mesh):
    """Cached 2D-sharded ``W_irr[q, mu, nu] = sum_k b[q, mu, k] * w[q, k] * conj(b[q, nu, k])``."""
    from distrib_la import cuda_lhs_jit, panel_matmul
    from runtime.tiles import TILE_BYTES

    def _fn(b_irr, w_qk):
        return panel_matmul(
            b_irr * w_qk[:, None, :], b_irr, mesh=mesh_xy, panel_bytes=TILE_BYTES, transb="C"
        )

    return cuda_lhs_jit(mesh_xy, _fn)


@lru_cache(maxsize=16)
def _synth_gram_rep_program(mesh_xy: Mesh):
    """Small/non-divisible fallback for ``W_irr = b diag(w) b^H``."""
    rep = NamedSharding(mesh_xy, P(None, None, None))

    def _fn(b_irr, w_qk):
        return jnp.einsum("qmk,qk,qnk->qmn", b_irr, w_qk, jnp.conj(b_irr), optimize=True)

    return jax.jit(_fn, out_shardings=rep)


@lru_cache(maxsize=16)
def _q_to_kgrid_program(mesh_xy: Mesh, kgrid: tuple[int, int, int]):
    """Transpose ``(nk, mu_pad, mu_pad)`` at ``P(None,'x','y')`` to ``(mu_pad, mu_pad, nkx, nky, nkz)``."""
    nkx, nky, nkz = (int(v) for v in kgrid)
    in_sh = NamedSharding(mesh_xy, P(None, "x", "y"))
    out_sh = NamedSharding(mesh_xy, P("x", "y", None, None, None))

    def _fn(w_flat):
        mu = int(w_flat.shape[1])
        nu = int(w_flat.shape[2])
        return jnp.transpose(w_flat, (1, 2, 0)).reshape(mu, nu, nkx, nky, nkz)

    return jax.jit(_fn, in_shardings=(in_sh,), out_shardings=out_sh)


@lru_cache(maxsize=16)
def _add_minus_q_transpose_program(mesh_xy: Mesh):
    """Compute ``W_+(q) + W_+(-q)^T`` on ``(mu_pad, mu_pad, nkx, nky, nkz)`` at ``P('x','y',...)``."""
    from common.collectives import transpose_xy

    sh = NamedSharding(mesh_xy, P("x", "y", None, None, None))

    def _fn(w_plus_q, w_minus_q):
        # Flip + roll k-grid axes (2, 3, 4) -> q -> -q, then transpose (mu, nu) via transpose_xy.
        w_mq = jnp.roll(jnp.flip(w_minus_q, axis=(2, 3, 4)), shift=(1, 1, 1), axis=(2, 3, 4))
        nkx, nky, nkz = (int(s) for s in w_mq.shape[2:])
        mu, nu = int(w_mq.shape[0]), int(w_mq.shape[1])
        w_flat = jnp.transpose(w_mq.reshape(mu, nu, nkx * nky * nkz), (2, 0, 1))
        w_flat_t = transpose_xy(w_flat, mesh_xy)
        w_mq_t = jnp.transpose(w_flat_t, (1, 2, 0)).reshape(mu, nu, nkx, nky, nkz)
        return w_plus_q + w_mq_t

    return jax.jit(_fn, in_shardings=(sh, sh), out_shardings=sh)


def synthesize_w_q_plus(pole_model: dict, weights_qk: np.ndarray, mesh_xy: Mesh) -> jax.Array:
    """Synthesize full-BZ ``W_{c,+}(q)`` ``(mu_pad, mu_pad, nkx, nky, nkz)`` at ``P('x','y',...)``."""
    from distrib_la import ensure_sharding

    b_irr = pole_model["b_irr"]
    kgrid = tuple(int(v) for v in pole_model["kgrid"])
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    mu_pad = int(pole_model["mu_pad"])
    k_pad = int(pole_model["K_pad"])
    rep = NamedSharding(mesh_xy, P())
    face = NamedSharding(mesh_xy, P(None, "x", "y"))

    w_dev = device_put_process_local(np.asarray(weights_qk, dtype=np.complex128), rep)
    if px == py and mu_pad % px == 0 and k_pad % py == 0 and k_pad % px == 0:
        w_irr = _synth_gram_face_program(mesh_xy)(ensure_sharding(b_irr, face), w_dev)
    else:
        rep3 = NamedSharding(mesh_xy, P(None, None, None))
        w_irr = _synth_gram_rep_program(mesh_xy)(ensure_sharding(b_irr, rep3), w_dev)
        w_irr = ensure_sharding(w_irr, face)

    qirr: QirrTables = pole_model["qirr"]
    op = QirrOperator(
        values=w_irr,
        irr_idx=qirr.irr_idx_q,
        sym_idx=qirr.sym_idx_q,
        sym_perm=qirr.sym_perm,
        L_table=qirr.L_table,
        q_irr_frac=qirr.q_irr_frac,
        n_sym_spatial=qirr.n_sym_spatial,
        full_rows=pole_model["q_irr_full_idx"],
        trs_rule="pair_transpose",
    )
    w_full = op.unfold(mesh_xy)
    w_q = _q_to_kgrid_program(mesh_xy, kgrid)(w_full)
    if w_full is not w_irr and not w_full.is_deleted():
        w_full.delete()
    if not w_irr.is_deleted():
        w_irr.delete()
    return w_q


def synthesize_w_r_plus(
    pole_model: dict,
    weights_qk: np.ndarray,
    mesh_xy: Mesh,
    *,
    real_double: bool = False,
) -> jax.Array:
    """Synthesize real-space ``W_{c,+}(R)`` (or ``2 Re[W_{c,+}(R)]`` when ``real_double=True``)."""
    kgrid = tuple(int(v) for v in pole_model["kgrid"])
    w_q = synthesize_w_q_plus(pole_model, weights_qk, mesh_xy)
    densifier = make_w_densifier(
        mesh_xy, P("x", "y", None, None, None), kgrid, output="R")
    w_r = densifier(w_q)
    w_q.delete()
    if real_double:
        out = (2.0 * jnp.real(w_r)).astype(jnp.complex128)
        w_r.delete()
        return out
    return w_r


def synthesize_w_q_imag_freq(
    pole_model: dict,
    nu_ry: float,
    mesh_xy: Mesh,
) -> jax.Array:
    """Synthesize full-BZ ``W_c(q, i*nu) = W_{c,+}(q, i*nu) + W_{c,+}(-q, -i*nu)^T``."""
    omega = pole_model["omega"]
    active = pole_model["active"]
    z = 1j * float(nu_ry)
    w_plus = np.where(active, 1.0 / (2.0 * omega * (z - omega)), 0.0)
    w_q_plus = synthesize_w_q_plus(pole_model, w_plus, mesh_xy)
    if not pole_model["ordered"]:
        # TRS-even: W_c(q, i*nu) = sum_j b b^H / ((i*nu)^2 - Omega_j^2)
        w_q_plus.delete()
        w_even = np.where(active, -1.0 / (float(nu_ry) ** 2 + omega ** 2), 0.0)
        return synthesize_w_q_plus(pole_model, w_even, mesh_xy)
    w_minus = np.where(active, 1.0 / (2.0 * omega * (-z - omega)), 0.0)
    w_q_minus = synthesize_w_q_plus(pole_model, w_minus, mesh_xy)
    out = _add_minus_q_transpose_program(mesh_xy)(w_q_plus, w_q_minus)
    w_q_plus.delete()
    w_q_minus.delete()
    return out


# ---------------------------------------------------------------------------
# Laplace quadrature for 1/(x) = int_0^inf exp(-x tau) dtau
# ---------------------------------------------------------------------------

def laplace_quadrature_nodes(
    e_min_ry: float,
    e_max_ry: float,
    n_tau: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Minimax-optimal positive-weight Laplace quadrature for ``1/x`` on ``[e_min_ry, e_max_ry]``.

    Delegates directly to LORRAX's :func:`minimax.response_laplace_rule` at
    ``z = 1e-12j`` (even reciprocal kernel ``1/x`` on ``[e_lo, e_hi]``), yielding
    strictly positive time nodes ``tau`` and weights ``w`` accurate to
    ``~1e-11 .. 1e-14`` in ~14-26 nodes across 3+ decades of energy.
    """
    from minimax import response_laplace_rule

    e_lo = max(float(e_min_ry), 1e-4)
    e_hi = max(float(e_max_ry), e_lo * 1.5)
    rel_tol = 1e-8 if int(n_tau) <= 14 else 1e-10
    rule = response_laplace_rule(
        e_lo,
        e_hi,
        np.array([1.0e-12j], dtype=np.complex128),
        ordered=False,
        reference_ry=e_lo,
        rel_tol=rel_tol,
    )
    tau = np.asarray(rule["t"], dtype=np.float64)
    weights = np.real(np.asarray(rule["projection_value"][0], dtype=np.complex128)) * np.exp(e_lo * tau)
    return tau.astype(np.float64), weights.astype(np.float64)


# ---------------------------------------------------------------------------
# Dynamical direct BSE kernel (halved-MVM Omega-independent RR & full matvec)
# ---------------------------------------------------------------------------

def dynamical_direct_subspace_rr(
    X_sub: jax.Array,
    pole_model: dict,
    bse_data: dict,
    mesh_xy: Mesh,
    *,
    n_tau: int = 20,
    e_min_ry: Optional[float] = None,
    e_max_ry: Optional[float] = None,
) -> dict:
    """Compute Omega-independent halved-MVM Rayleigh-Ritz matrices for ``dH_dyn^W(Omega)``.

    Uses the exact identity ``K_-(tau)^H = K_+(tau)`` (valid even without TRS):
    for each Laplace node ``tau_l``, runs ONLY ONE ``make_w_term`` call on ``C_tau X_sub``
    and takes ``M_+(tau_l) = <V_tau X_sub | K_+(tau_l) | C_tau X_sub>``.
    Then for ANY excitation energy ``Omega`` (below the independent-particle gap +
    lowest screening pole):

        dH_dyn^W(Omega) = sum_l w_l * exp((Omega - E_ref) * tau_l) * [M_+(tau_l) + M_+(tau_l)^H]
                          + M_0^{W_c}

    where ``M_0^{W_c} = <X_sub | K^{W_c(0)} | X_sub>`` is the exact static subtraction.
    """
    nkx, nky, nkz = (int(v) for v in pole_model["kgrid"])
    w_term = make_w_term(mesh_xy, nkx, nky, nkz)
    gram_fn = _subspace_gram_program(mesh_xy)
    scale_fn = _scale_cv_exp_program(mesh_xy)

    psi_c_X = bse_data["psi_c_X"]
    psi_v_Y = bse_data["psi_v_Y"]
    eps_c = bse_data["eps_c"]
    eps_v = bse_data["eps_v"]
    nc_log = int(bse_data.get("n_cond", eps_c.shape[1]))
    nv_log = int(bse_data.get("n_val", eps_v.shape[1]))

    eps_c_h = np.asarray(gather_to_host(eps_c), dtype=np.float64)[:, :nc_log]
    eps_v_h = np.asarray(gather_to_host(eps_v), dtype=np.float64)[:, :nv_log]
    c_min = float(eps_c_h.min())
    c_max = float(eps_c_h.max())
    v_min = float(eps_v_h.min())
    v_max = float(eps_v_h.max())
    e_gap = c_min - v_max

    omega = pole_model["omega"]
    active = pole_model["active"]
    om_live = omega[active]
    om_min = float(om_live.min()) if om_live.size else 0.1
    om_max = float(om_live.max()) if om_live.size else 10.0

    # Safe energy span for denominator Omega_j + eps_c - eps_v - Omega_S
    lo_ry = float(e_min_ry) if e_min_ry is not None else max(0.05, 0.5 * om_min)
    hi_ry = float(e_max_ry) if e_max_ry is not None else (om_max + (c_max - v_min))
    tau_nodes, tau_weights = laplace_quadrature_nodes(lo_ry, hi_ry, n_tau=int(n_tau))

    rep = NamedSharding(mesh_xy, P())
    ref_c_d = device_put_process_local(np.float64(c_min), rep)
    ref_v_d = device_put_process_local(np.float64(v_max), rep)
    zero_d = device_put_process_local(np.float64(0.0), rep)

    # 1. Exact static W_c(0) subspace matrix: W_c(R, 0) = 2 Re[W_{c,+}(R, 0)]
    w0_plus = np.where(active, -1.0 / (2.0 * omega ** 2), 0.0)
    w_r_wc0 = synthesize_w_r_plus(pole_model, w0_plus, mesh_xy, real_double=True)
    kx_wc0 = w_term(X_sub, psi_c_X, psi_v_Y, w_r_wc0)
    M_wc0 = np.asarray(gather_to_host(gram_fn(X_sub, kx_wc0)), dtype=np.complex128)
    M_wc0 = 0.5 * (M_wc0 + M_wc0.conj().T)
    kx_wc0.delete()
    w_r_wc0.delete()

    # 2. Halved-MVM Laplace sweep: M_+(tau_l) = <V_tau X_sub | K_+(tau_l) | C_tau X_sub>
    m_sub = int(X_sub.shape[0])
    M_plus_list = np.zeros((len(tau_nodes), m_sub, m_sub), dtype=np.complex128)
    for l_idx, tau_val in enumerate(tau_nodes):
        # Numerically bounded weights: exp(-omega * tau) / (2 * omega)
        w_tau = np.where(active, np.exp(-omega * float(tau_val)) / (2.0 * omega), 0.0)
        w_r_plus = synthesize_w_r_plus(pole_model, w_tau, mesh_xy, real_double=False)
        t_pos = device_put_process_local(np.float64(tau_val), rep)
        t_neg = device_put_process_local(np.float64(-tau_val), rep)
        # C_tau: exp(-(eps_c - c_min) * tau) <= 1; V_tau: exp(+(eps_v - v_max) * tau) <= 1
        xc_tau = scale_fn(X_sub, eps_c, eps_v, t_neg, ref_c_d, zero_d, ref_v_d)
        xv_tau = scale_fn(X_sub, eps_c, eps_v, zero_d, ref_c_d, t_pos, ref_v_d)
        k_xc = w_term(xc_tau, psi_c_X, psi_v_Y, w_r_plus)
        M_plus_list[l_idx] = np.asarray(gather_to_host(gram_fn(xv_tau, k_xc)), dtype=np.complex128)
        k_xc.delete()
        xc_tau.delete()
        xv_tau.delete()
        w_r_plus.delete()

    def eval_delta_h(omega_ry: float) -> np.ndarray:
        """Evaluate exact Hermitian ``dH_dyn^W(omega_ry)`` (m_sub, m_sub) in Ry."""
        # Residual exponential factor: exp((Omega - E_gap) * tau_l)
        # Note: exp((Omega - (c_min - v_max)) * tau_l) combines with
        # exp(-(eps_c - c_min) tau) * exp(+(eps_v - v_max) tau) = exp(-(eps_c - eps_v - Omega) tau).
        factors = tau_weights * np.exp((float(omega_ry) - e_gap) * tau_nodes)
        M_sum = np.tensordot(factors, M_plus_list, axes=(0, 0))
        dH = (M_sum + M_sum.conj().T) + M_wc0
        return 0.5 * (dH + dH.conj().T)

    return {
        "tau_nodes": tau_nodes,
        "tau_weights": tau_weights,
        "e_gap_ry": e_gap,
        "M_wc0": M_wc0,
        "M_plus_tau": M_plus_list,
        "eval_delta_h": eval_delta_h,
    }


def solve_nonlinear_subspace(
    H_stat_sub: np.ndarray,
    eval_delta_h: Callable[[float], np.ndarray],
    *,
    n_iter: int = 12,
    tol_ry: float = 1e-8,
) -> dict:
    """Solve ``det(Omega_S I - H_stat_sub - dH(Omega_S)) = 0`` for every root ``S``."""
    H0 = 0.5 * (H_stat_sub + H_stat_sub.conj().T)
    e0, v0 = eigh_local(H0)
    e0 = np.asarray(e0, dtype=np.float64)
    v0 = np.asarray(v0, dtype=np.complex128)
    m = int(e0.size)

    e_pert = np.zeros(m, dtype=np.float64)
    e_sc = np.zeros(m, dtype=np.float64)
    z_fac = np.ones(m, dtype=np.float64)
    for s in range(m):
        dh_s = eval_delta_h(float(e0[s]))
        e_pert[s] = float(e0[s] + np.real(np.vdot(v0[:, s], dh_s @ v0[:, s])))
        # Estimate derivative d(dH)/dOmega for quasiparticle-like renormalization Z_S
        eps_fd = 1e-4
        dh_p = eval_delta_h(float(e0[s]) + eps_fd)
        dh_m = eval_delta_h(float(e0[s]) - eps_fd)
        slope = float(np.real(np.vdot(v0[:, s], (dh_p - dh_m) @ v0[:, s]))) / (2.0 * eps_fd)
        z_fac[s] = 1.0 / max(1e-6, 1.0 - slope)

        # Self-consistent fixed-point iteration tracking state s
        om = float(e0[s])
        v_track = v0[:, s].copy()
        for _ in range(int(n_iter)):
            H_eff = H0 + eval_delta_h(om)
            H_eff = 0.5 * (H_eff + H_eff.conj().T)
            ev, vec = eigh_local(H_eff)
            ev = np.asarray(ev, dtype=np.float64)
            vec = np.asarray(vec, dtype=np.complex128)
            overlaps = np.abs(vec.conj().T @ v_track) ** 2
            best = int(np.argmax(overlaps))
            om_new = float(ev[best])
            v_track = vec[:, best]
            if abs(om_new - om) < float(tol_ry):
                om = om_new
                break
            om = om_new
        e_sc[s] = om

    return {
        "evals_stat_ry": e0,
        "evals_pert_ry": e_pert,
        "evals_sc_ry": e_sc,
        "z_renorm": z_fac,
    }


def dynamical_direct_matvec(
    X: jax.Array,
    omega_ry: float,
    pole_model: dict,
    bse_data: dict,
    mesh_xy: Mesh,
    *,
    n_tau: int = 16,
) -> jax.Array:
    """Matrix-free action ``dH_dyn^W(omega_ry) @ X`` using exact R-space conjugation."""
    nkx, nky, nkz = (int(v) for v in pole_model["kgrid"])
    w_term = make_w_term(mesh_xy, nkx, nky, nkz)
    scale_fn = _scale_cv_exp_program(mesh_xy)

    psi_c_X = bse_data["psi_c_X"]
    psi_v_Y = bse_data["psi_v_Y"]
    eps_c = bse_data["eps_c"]
    eps_v = bse_data["eps_v"]
    nc_log = int(bse_data.get("n_cond", eps_c.shape[1]))
    nv_log = int(bse_data.get("n_val", eps_v.shape[1]))

    eps_c_h = np.asarray(gather_to_host(eps_c), dtype=np.float64)[:, :nc_log]
    eps_v_h = np.asarray(gather_to_host(eps_v), dtype=np.float64)[:, :nv_log]
    c_min, c_max = float(eps_c_h.min()), float(eps_c_h.max())
    v_min, v_max = float(eps_v_h.min()), float(eps_v_h.max())
    e_gap = c_min - v_max

    omega = pole_model["omega"]
    active = pole_model["active"]
    om_live = omega[active]
    om_min = float(om_live.min()) if om_live.size else 0.1
    om_max = float(om_live.max()) if om_live.size else 10.0
    tau_nodes, tau_weights = laplace_quadrature_nodes(
        max(0.05, 0.5 * om_min), om_max + (c_max - v_min), n_tau=int(n_tau))

    rep = NamedSharding(mesh_xy, P())
    ref_c_d = device_put_process_local(np.float64(c_min), rep)
    ref_v_d = device_put_process_local(np.float64(v_max), rep)
    zero_d = device_put_process_local(np.float64(0.0), rep)

    w0_plus = np.where(active, -1.0 / (2.0 * omega ** 2), 0.0)
    w_r_wc0 = synthesize_w_r_plus(pole_model, w0_plus, mesh_xy, real_double=True)
    out = w_term(X, psi_c_X, psi_v_Y, w_r_wc0)
    w_r_wc0.delete()

    for tau_val, w_val in zip(tau_nodes, tau_weights):
        fac = float(w_val) * math.exp((float(omega_ry) - e_gap) * float(tau_val))
        w_tau = np.where(active, np.exp(-omega * float(tau_val)) / (2.0 * omega), 0.0)
        w_r_plus = synthesize_w_r_plus(pole_model, w_tau, mesh_xy, real_double=False)
        w_r_minus = jnp.conj(w_r_plus)
        t_pos = device_put_process_local(np.float64(tau_val), rep)
        t_neg = device_put_process_local(np.float64(-tau_val), rep)

        xc = scale_fn(X, eps_c, eps_v, t_neg, ref_c_d, zero_d, ref_v_d)
        k1 = w_term(xc, psi_c_X, psi_v_Y, w_r_plus)
        t1 = scale_fn(k1, eps_c, eps_v, zero_d, ref_c_d, t_pos, ref_v_d)

        xv = scale_fn(X, eps_c, eps_v, zero_d, ref_c_d, t_pos, ref_v_d)
        k2 = w_term(xv, psi_c_X, psi_v_Y, w_r_minus)
        t2 = scale_fn(k2, eps_c, eps_v, t_neg, ref_c_d, zero_d, ref_v_d)

        out = out + fac * (t1 + t2)
        for arr in (xc, k1, t1, xv, k2, t2, w_r_minus, w_r_plus):
            arr.delete()
    return out


# ---------------------------------------------------------------------------
# Screening sensitivity W_lambda & pole-energy window decomposition
# ---------------------------------------------------------------------------

def screening_sensitivity_and_pole_windows(
    X_sub: jax.Array,
    pole_model: dict,
    bse_data: dict,
    mesh_xy: Mesh,
    *,
    windows_ev: tuple[tuple[float, float], ...] = DEFAULT_POLE_WINDOWS_EV,
) -> dict:
    """Compute ``dOmega_S / dlambda = <X_S | K^{W_c(0)} | X_S>`` and its pole-window breakdown.

    For ``W_lambda = W(0) + lambda * (v - W(0)) = W(0) - lambda * W_c(0)``, the
    first-order TDA slope is ``dOmega_S / dlambda = +<X_S | K^{W_c(0)} | X_S>``
    (negative: removing screening increases attraction and lowers ``Omega_S``).
    Verifies the exact sum rule ``sum_w window_diag[w] == total_wc0_diag``.
    """
    nkx, nky, nkz = (int(v) for v in pole_model["kgrid"])
    w_term = make_w_term(mesh_xy, nkx, nky, nkz)
    gram_fn = _subspace_gram_program(mesh_xy)
    psi_c_X = bse_data["psi_c_X"]
    psi_v_Y = bse_data["psi_v_Y"]

    omega = pole_model["omega"]
    omega_ev = omega * RYD_TO_EV
    active = pole_model["active"]
    w0_base = np.where(active, -1.0 / (2.0 * omega ** 2), 0.0)

    # Total W_c(0)
    w_r_tot = synthesize_w_r_plus(pole_model, w0_base, mesh_xy, real_double=True)
    kx_tot = w_term(X_sub, psi_c_X, psi_v_Y, w_r_tot)
    M_tot = np.asarray(gather_to_host(gram_fn(X_sub, kx_tot)), dtype=np.complex128)
    tot_diag = np.real(np.diag(M_tot))
    kx_tot.delete()
    w_r_tot.delete()

    window_rows = []
    sum_diag = np.zeros_like(tot_diag)
    for lo_ev, hi_ev in windows_ev:
        in_win = active & (omega_ev >= float(lo_ev)) & (omega_ev < float(hi_ev))
        n_poles_win = int(np.sum(in_win))
        if n_poles_win == 0:
            diag_w = np.zeros_like(tot_diag)
        else:
            w_win = np.where(in_win, w0_base, 0.0)
            w_r_w = synthesize_w_r_plus(pole_model, w_win, mesh_xy, real_double=True)
            kx_w = w_term(X_sub, psi_c_X, psi_v_Y, w_r_w)
            M_w = np.asarray(gather_to_host(gram_fn(X_sub, kx_w)), dtype=np.complex128)
            diag_w = np.real(np.diag(M_w))
            kx_w.delete()
            w_r_w.delete()
        sum_diag += diag_w
        window_rows.append({
            "lo_ev": float(lo_ev),
            "hi_ev": float(hi_ev),
            "n_poles": n_poles_win,
            "diag_ry": diag_w,
            "diag_ev": diag_w * RYD_TO_EV,
        })

    sum_rule_err_ry = float(np.max(np.abs(sum_diag - tot_diag))) if tot_diag.size else 0.0
    return {
        "total_wc0_diag_ry": tot_diag,
        "total_wc0_diag_ev": tot_diag * RYD_TO_EV,
        "windows": window_rows,
        "sum_rule_max_err_ry": sum_rule_err_ry,
    }


# ---------------------------------------------------------------------------
# Real-inner-product PCG for R-linear SPD F(X) = A X + B conj(X) = h_rhs
# ---------------------------------------------------------------------------

def solve_orbital_response_pcg(
    apply_F: Callable[[jax.Array], jax.Array],
    rhs: jax.Array,
    diag_precond: jax.Array,
    mesh_xy: Mesh,
    *,
    rtol: float = 1e-8,
    max_iter: int = 200,
    subspace_delta: Optional[tuple[jax.Array, np.ndarray]] = None,
) -> dict:
    """Real-inner-product PCG solving ``F(X) = rhs`` for R-linear SPD ``F``.

    Works directly on full non-TDA ``F(X) = A X + B conj(X)`` (which is R-linear,
    NOT C-linear, so complex GMRES/CG must never be used on it) as well as TDA
    ``F(X) = A X``.

    When ``subspace_delta = (U_sub, dH_sub)`` is supplied (with ``U_sub``
    ``(m, nc, nv, nk)`` orthonormal and ``dH_sub`` Hermitian ``(m, m)``), solves
    the exact full-Hilbert-space corrected system
    ``F_corr(X) = F(X) + U_sub @ (dH_sub @ <U_sub, X>) = rhs``.
    """
    vdot_r = _real_vdot_program(mesh_xy)
    corr_fn = _apply_subspace_corr_program(mesh_xy) if subspace_delta is not None else None
    rep = NamedSharding(mesh_xy, P())
    u_sub = dh_dev = None
    if subspace_delta is not None:
        u_sub, dh_np = subspace_delta
        dh_np = 0.5 * (np.asarray(dh_np, dtype=np.complex128)
                       + np.asarray(dh_np, dtype=np.complex128).conj().T)
        dh_dev = device_put_process_local(dh_np, rep)

    def _op(v):
        out = apply_F(v)
        if corr_fn is not None:
            out = out + corr_fn(v, u_sub, dh_dev)
        return out

    rhs_norm = math.sqrt(max(0.0, float(gather_to_host(vdot_r(rhs, rhs)))))
    if rhs_norm == 0.0:
        return {
            "x": jnp.zeros_like(rhs),
            "n_iter": 0,
            "rel_resid": 0.0,
            "converged": True,
            "chi_static_ry_inv": 0.0,
        }

    inv_d = jnp.where(jnp.abs(diag_precond) > 1e-12, 1.0 / diag_precond, 0.0)
    x = jnp.zeros_like(rhs)
    r = rhs
    z = inv_d * r
    p = z
    rz_old = float(gather_to_host(vdot_r(r, z)))
    rel_resid = 1.0
    converged = False
    n_iter = 0

    for it in range(1, int(max_iter) + 1):
        n_iter = it
        Ap = _op(p)
        pAp = float(gather_to_host(vdot_r(p, Ap)))
        if not np.isfinite(pAp) or pAp <= 0.0:
            log.warning(
                f"solve_orbital_response_pcg: non-positive curvature p^T F p = {pAp:.3e} "
                f"at iter {it}; stopping cleanly."
            )
            break
        alpha = rz_old / pAp
        x = x + alpha * p
        r = r - alpha * Ap
        r_norm = math.sqrt(max(0.0, float(gather_to_host(vdot_r(r, r)))))
        rel_resid = r_norm / rhs_norm
        if rel_resid <= float(rtol):
            converged = True
            break
        z = inv_d * r
        rz_new = float(gather_to_host(vdot_r(r, z)))
        beta = rz_new / max(rz_old, 1e-300)
        p = z + beta * p
        rz_old = rz_new

    chi_val = float(gather_to_host(vdot_r(rhs, x)))
    return {
        "x": x,
        "n_iter": n_iter,
        "rel_resid": rel_resid,
        "converged": converged,
        "chi_static_ry_inv": chi_val,
    }


def solve_orbital_response_minres(
    apply_F: Callable[[jax.Array], jax.Array],
    rhs: jax.Array,
    diag_precond: jax.Array,
    mesh_xy: Mesh,
    *,
    subspace_delta: Optional[tuple[jax.Array, np.ndarray]] = None,
    rtol: float = 5e-9,
    max_iter: int = 3000,
    check_every: int = 25,
) -> dict:
    """Preconditioned Paige-Saunders MINRES in the real inner product ``Re<u, v>``.

    Works on symmetric (possibly indefinite, e.g. near-zero magnon or shifted)
    R-linear full-BSE operators ``F(X) = A X + B conj(X)`` and supports exact
    low-rank Hermitian subspace corrections ``F_corr(X) = F(X) + U dH U^H X``.
    """
    vdot_r = _real_vdot_program(mesh_xy)
    corr_fn = _apply_subspace_corr_program(mesh_xy) if subspace_delta is not None else None
    rep = NamedSharding(mesh_xy, P())
    u_sub = dh_dev = None
    if subspace_delta is not None:
        u_sub, dh_np = subspace_delta
        dh_np = 0.5 * (np.asarray(dh_np, dtype=np.complex128)
                       + np.asarray(dh_np, dtype=np.complex128).conj().T)
        dh_dev = device_put_process_local(dh_np, rep)

    def _op(v):
        out = apply_F(v)
        if corr_fn is not None:
            out = out + corr_fn(v, u_sub, dh_dev)
        return out

    def _ip(a, b):
        return float(gather_to_host(vdot_r(a, b)))

    rhs_norm = math.sqrt(max(0.0, _ip(rhs, rhs)))
    if rhs_norm == 0.0:
        return {
            "x": jnp.zeros_like(rhs),
            "n_iter": 0,
            "rel_resid": 0.0,
            "converged": True,
            "chi_static_ry_inv": 0.0,
        }

    inv_d = jnp.where(jnp.abs(diag_precond) > 1e-12, 1.0 / jnp.abs(diag_precond), 0.0)
    x = jnp.zeros_like(rhs)
    r1 = rhs
    y = inv_d * r1
    beta1_sq = _ip(r1, y)
    if beta1_sq <= 0.0:
        raise RuntimeError(f"MINRES preconditioner not positive (beta1^2={beta1_sq:.3e})")
    beta1 = math.sqrt(beta1_sq)
    oldb = 0.0
    beta = beta1
    dbar = 0.0
    epsln = 0.0
    phibar = beta1
    cs = -1.0
    sn = 0.0
    w = jnp.zeros_like(rhs)
    w2 = jnp.zeros_like(rhs)
    r2 = r1
    rel_resid = 1.0
    converged = False
    n_iter = 0
    eps_mach = float(np.finfo(float).eps)

    for it in range(1, int(max_iter) + 1):
        n_iter = it
        v = y * (1.0 / beta)
        y = _op(v)
        if it >= 2:
            y = y - (beta / oldb) * r1
        alfa = _ip(v, y)
        y = y - (alfa / beta) * r2
        r1 = r2
        r2 = y
        y = inv_d * r2
        oldb = beta
        beta2 = _ip(r2, y)
        if beta2 < -1e-14 * beta1_sq:
            raise RuntimeError(f"MINRES indefinite preconditioner (beta^2={beta2:.3e})")
        beta = math.sqrt(max(0.0, beta2))
        oldeps = epsln
        delta = cs * dbar + sn * alfa
        gbar = sn * dbar - cs * alfa
        epsln = sn * beta
        dbar = -cs * beta
        gamma = max(math.hypot(gbar, beta), eps_mach)
        cs = gbar / gamma
        sn = beta / gamma
        phi = cs * phibar
        phibar = sn * phibar
        w1 = w2
        w2 = w
        w = (v - oldeps * w1 - delta * w2) * (1.0 / gamma)
        x = x + phi * w
        if it % int(check_every) == 0 or phibar / beta1 < float(rtol) or beta == 0.0:
            res = rhs - _op(x)
            rel_resid = math.sqrt(max(0.0, _ip(res, res))) / rhs_norm
            if rel_resid <= float(rtol):
                converged = True
                break
            if beta == 0.0:
                break

    if not converged:
        res = rhs - _op(x)
        rel_resid = math.sqrt(max(0.0, _ip(res, res))) / rhs_norm
        converged = rel_resid <= float(rtol)

    chi_val = _ip(rhs, x)
    return {
        "x": x,
        "n_iter": n_iter,
        "rel_resid": rel_resid,
        "converged": converged,
        "chi_static_ry_inv": chi_val,
    }


def orbital_spectral_moments(
    L_rhs: jax.Array,
    evals_ry: np.ndarray,
    X_sub: jax.Array,
    mesh_xy: Mesh,
    *,
    Y_sub: Optional[jax.Array] = None,
    apply_A_minus_B: Optional[Callable[[jax.Array], jax.Array]] = None,
    X_static_resp: Optional[jax.Array] = None,
) -> dict:
    """Compute orbital spectral moments ``m_0, m_1, m_{-1}, m_1/m_0`` (Ry units).

    For Hermitian ``L_alpha``, transition matrix elements are:
    - TDA: ``c_S = <X_S | L_rhs>``
    - Non-TDA: ``c_S = <X_S | L_rhs> - <Y_S | conj(L_rhs)>`` (for ``X^H X - Y^H Y = 1``).
    """
    gram_fn = _subspace_gram_program(mesh_xy)
    vdot_r = _real_vdot_program(mesh_xy)

    c_x = np.asarray(gather_to_host(gram_fn(X_sub, L_rhs)), dtype=np.complex128)[:, 0]
    if Y_sub is not None:
        c_y = np.asarray(gather_to_host(gram_fn(Y_sub, jnp.conj(L_rhs))), dtype=np.complex128)[:, 0]
        c_s = c_x - c_y
    else:
        c_s = c_x

    weights = np.abs(c_s) ** 2
    ev = np.asarray(evals_ry, dtype=np.float64)
    pos = ev > 1e-10
    m0_sub = float(np.sum(weights[pos]))
    m1_sub = float(np.sum(ev[pos] * weights[pos]))
    m_neg1_sub = float(np.sum(weights[pos] / ev[pos]))
    centroid_sub_ry = (m1_sub / m0_sub) if m0_sub > 0.0 else float("nan")

    out = {
        "weights_per_state": weights,
        "evals_ry": ev,
        "m0_sub": m0_sub,
        "m1_sub_ry": m1_sub,
        "m_neg1_sub_ry_inv": m_neg1_sub,
        "centroid_sub_ev": centroid_sub_ry * RYD_TO_EV,
    }
    m0_full = float(gather_to_host(vdot_r(L_rhs, L_rhs)))
    out["m0_full"] = m0_full
    out["m0_captured_frac"] = (m0_sub / m0_full) if m0_full > 0.0 else float("nan")
    if apply_A_minus_B is not None:
        amb_l = apply_A_minus_B(L_rhs)
        m1_full = float(gather_to_host(vdot_r(L_rhs, amb_l)))
        amb_l.delete()
        out["m1_full_ry"] = m1_full
        out["centroid_full_ev"] = (m1_full / m0_full * RYD_TO_EV) if m0_full > 0.0 else float("nan")
    if X_static_resp is not None:
        m_neg1_full = float(gather_to_host(vdot_r(L_rhs, X_static_resp)))
        out["m_neg1_full_ry_inv"] = m_neg1_full
        out["m_neg1_captured_frac"] = (
            (m_neg1_sub / m_neg1_full) if abs(m_neg1_full) > 0.0 else float("nan")
        )
    return out
