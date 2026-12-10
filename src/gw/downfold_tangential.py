"""Downfold tangential shared-pole ``W_c(q, z)`` factors from large to small ISDF centroids.

For any symmetric retained band window (``window.left == window.right``), the
pair-density transfer matrix satisfies ``T(-q) = conj(T(q))`` identically, even
when time-reversal symmetry is broken (collinear/noncollinear magnetic SOC).
Consequently, BOTH branches of a ``scalar-ordered-ph`` tangential model

    W_c(q, z) = W_{c,+}(q, z) + W_{c,+}(-q, -z)^T,
    W_{c,+}(q, z) = sum_j [b_j(q) b_j(q)^H] / [2 Omega_j (z - Omega_j)]

transform under the exact same single-sided congruence

    b_S(q) = T(q) @ b_L(q),

so ``T(q) W_{c,+/-}^L(q, z) T(q)^H = W_{c,+/-}^S(q, z)`` holds identically for
all complex frequencies ``z``, imaginary times ``tau``, and pole-energy windows.
"""
from __future__ import annotations

from functools import lru_cache
import json
import os

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common.collectives import (
    device_put_process_local,
    gather_to_host,
    rank0_read,
    rank0_transaction,
)
from common.log import get_logger
from common.units import RYD_TO_EV
from file_io.commit_state import assert_committed, open_h5_settled, set_commit_state

log = get_logger(__name__)

DOWNFOLD_TANGENTIAL_SCHEMA = "lorrax.tangential.downfold.v1"

__all__ = [
    "DOWNFOLD_TANGENTIAL_SCHEMA",
    "discover_tangential_model",
    "read_tangential_model_header",
    "project_tangential_factor_1q",
    "compress_tangential_poles_1q",
    "finalize_downfolded_tangential_model",
    "validate_downfolded_tangential_window",
]


def validate_downfolded_tangential_window(window) -> None:
    """Refuse asymmetric windows when downfolding a tangential pole model."""
    if not bool(window.symmetric):
        raise ValueError(
            "GATE downfold_tangential_asymmetric_window: got asymmetric band window "
            f"{window.describe()}; want a symmetric window (left == right); "
            "why: broken-TRS tangential downfolding relies on T(-q) = conj(T(q)), "
            "which holds identically for symmetric windows; "
            "fix: set band_range or bse_val_bands/bse_cond_bands symmetrically."
        )


def discover_tangential_model(source_restart: str, explicit_path: str = "") -> str:
    """Locate the parent tangential ``model.h5`` without recursive directory traversal."""
    if explicit_path and str(explicit_path).strip():
        cand = os.path.abspath(str(explicit_path).strip())
        if not os.path.isfile(cand):
            raise FileNotFoundError(
                f"GATE downfold_tangential_missing: got tangential_model_file={explicit_path!r} "
                "(not found); want an existing finalized tangential model.h5; "
                "fix: point tangential_model_file at the parent GW tangential model.h5."
            )
        return cand
    abs_src = os.path.abspath(source_restart)
    src_dir = os.path.dirname(abs_src) if os.path.isfile(abs_src) else abs_src
    parent_dir = os.path.dirname(src_dir) if os.path.basename(src_dir) == "tmp" else src_dir
    candidates = [
        os.path.join(parent_dir, "tmp", "tangential", "model.h5"),
        os.path.join(src_dir, "tangential", "model.h5"),
        os.path.join(parent_dir, "tangential", "model.h5"),
        os.path.join(src_dir, "model.h5"),
    ]
    # Canonical LORRAX tangential layout: tmp/mpa/<label>_tangential/model.h5
    mpa_dir = os.path.join(parent_dir, "tmp", "mpa")
    if os.path.isdir(mpa_dir):
        mpa_models = sorted(
            os.path.join(mpa_dir, dn, "model.h5")
            for dn in os.listdir(mpa_dir)
            if dn.endswith("_tangential")
            and os.path.isfile(os.path.join(mpa_dir, dn, "model.h5"))
        )
        candidates = list(reversed(mpa_models)) + candidates
    if os.path.isdir(parent_dir):
        pole_exports = sorted(
            os.path.join(parent_dir, fn)
            for fn in os.listdir(parent_dir)
            if fn.endswith("_poles.h5") and os.path.isfile(os.path.join(parent_dir, fn))
        )
        candidates = candidates + list(reversed(pole_exports))
    for cand in candidates:
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    raise FileNotFoundError(
        "GATE downfold_tangential_missing: could not locate parent tangential model.h5 "
        f"near {source_restart!r}; want a finalized scalar tangential model; "
        "fix: run parent GW with compute_mode = tangential and write_poles = true, "
        "or set tangential_model_file explicitly in [downfold]."
    )


def read_tangential_model_header(model_path: str) -> dict:
    """Collectively read and validate a finalized scalar tangential ``model.h5`` header."""
    def _read():
        with open_h5_settled(model_path, "r") as f:
            assert_committed(f, path=model_path)
            if "header_json" not in f:
                raise ValueError(
                    f"GATE downfold_tangential_header: {model_path} lacks header_json."
                )
            raw = f["header_json"][()]
            hdr = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
            pkey = "poles2_ry2" if "poles2_ry2" in f else "poles2"
            poles2 = np.asarray(f[pkey][:], dtype=np.float64)
            if "Kmax" not in hdr:
                hdr["Kmax"] = int(poles2.shape[1])
            return hdr, poles2.tolist()

    header, poles2_list = rank0_read(model_path, stage="downfold_tangential.header", read=_read)
    poles2 = np.asarray(poles2_list, dtype=np.float64)
    rep = header.get("representation")
    if rep not in ("scalar-trs-even-s", "scalar-ordered-ph"):
        raise ValueError(
            f"GATE downfold_tangential_representation: got representation={rep!r} "
            f"in {model_path}; want 'scalar-trs-even-s' or 'scalar-ordered-ph'."
        )
    if not bool(header.get("finalized", False)):
        raise ValueError(
            f"GATE downfold_tangential_unfinalized: {model_path} is not finalized."
        )
    out = dict(header)
    out["_poles2_host"] = poles2
    return out


@lru_cache(maxsize=16)
def _project_factor_face_program(mesh_xy, mu_L_logical: int):
    """Cached 2D-sharded ``b_S = T_q @ b_L`` on ``P(None, 'x', 'y')`` via ``panel_matmul``."""
    from distrib_la import cuda_lhs_jit, panel_matmul
    from runtime.tiles import TILE_BYTES

    mu_l_log = int(mu_L_logical)

    def _fn(T_q, b_L_q):
        # Mask any padded centroid columns on T_q and rows on b_L_q to exact zero.
        mu_l_pad = int(T_q.shape[2])
        if mu_l_pad > mu_l_log:
            live = jnp.arange(mu_l_pad) < mu_l_log
            T_q = jnp.where(live[None, None, :], T_q, 0.0)
            b_L_q = jnp.where(live[None, :, None], b_L_q, 0.0)
        return panel_matmul(T_q, b_L_q, mesh=mesh_xy, panel_bytes=TILE_BYTES)

    return cuda_lhs_jit(mesh_xy, _fn)


@lru_cache(maxsize=16)
def _project_factor_rep_program(mesh_xy, mu_L_logical: int):
    """Small/non-divisible replicated fallback for ``b_S = T_q @ b_L``."""
    rep = NamedSharding(mesh_xy, P(None, None, None))
    mu_l_log = int(mu_L_logical)

    def _fn(T_q, b_L_q):
        return jnp.einsum("qsm,qmk->qsk", T_q[:, :, :mu_l_log], b_L_q[:, :mu_l_log, :])

    return jax.jit(_fn, out_shardings=rep)


def project_tangential_factor_1q(T_q, b_L_q, mesh_xy, *, mu_L_logical: int):
    """Project one q-parent factor ``b_L_q (1, mu_L_pad, K_pad)`` -> ``b_S_q (1, mu_S_pad, K_pad)``.

    Both inputs and output are ``complex128`` face-sharded at ``P(None, 'x', 'y')``
    on square divisible meshes (using ``distrib_la.panel_matmul`` with zero full-matrix
    replication).
    """
    from distrib_la import ensure_sharding

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    mu_S_pad = int(T_q.shape[1])
    mu_L_pad = int(T_q.shape[2])
    k_pad = int(b_L_q.shape[2])
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    if (px == py and mu_S_pad % px == 0 and mu_L_pad % py == 0
            and mu_L_pad % px == 0 and k_pad % py == 0):
        T_f = ensure_sharding(T_q, face)
        b_f = ensure_sharding(b_L_q, face)
        return _project_factor_face_program(mesh_xy, int(mu_L_logical))(T_f, b_f)
    rep = NamedSharding(mesh_xy, P(None, None, None))
    out = _project_factor_rep_program(mesh_xy, int(mu_L_logical))(
        ensure_sharding(T_q, rep), ensure_sharding(b_L_q, rep))
    return ensure_sharding(out, face) if (mu_S_pad % px == 0 and k_pad % py == 0) else out


def compress_tangential_poles_1q(
    b_S_q,
    poles2_q: np.ndarray,
    count_q: int,
    *,
    target_k: int,
    mu_S_logical: int,
    mesh_xy,
    optical_cutoff_ev: float = 12.0,
    out_k_pad: int | None = None,
):
    """Optionally compress high-energy poles ``Omega > optical_cutoff_ev`` via weighted Ritz.

    Preserves every pole with ``Omega <= optical_cutoff_ev`` verbatim and replaces
    the high-energy tail by at most ``target_k - n_low`` Ritz poles chosen from the
    exact static/optical Gram ``G_ij = (a_i^H a_j) / (t_i + t_j)``, where
    ``a_j = b_j / sqrt(2 * Omega_j)``.  When ``target_k <= 0`` or ``count_q <= target_k``,
    returns the exact uncompressed factor unchanged.
    """
    from distrib_la import eigh_local

    count = int(count_q)
    if int(target_k) <= 0 or count <= int(target_k):
        return b_S_q, np.asarray(poles2_q, dtype=np.float64), count

    t2 = np.asarray(poles2_q[:count], dtype=np.float64)
    cutoff_ry = float(optical_cutoff_ev) / RYD_TO_EV
    n_low = int(np.searchsorted(t2, cutoff_ry ** 2, side="right"))
    n_keep_high = int(target_k) - n_low
    if n_keep_high <= 0 or (count - n_low) <= n_keep_high:
        return b_S_q, np.asarray(poles2_q, dtype=np.float64), count

    # Only invoked on downfolded small-mu factors (mu_S ~ 400-700).
    b_host = np.asarray(gather_to_host(b_S_q), dtype=np.complex128)[0, :int(mu_S_logical), :count]
    b_low = b_host[:, :n_low]
    b_hi = b_host[:, n_low:]
    t_hi = np.sqrt(np.maximum(t2[n_low:], 1e-30))
    # Exact static + first-slope preserving Ritz compression on the high-energy tail:
    # W_{c,+}(z) = sum_j b_j b_j^H / (2 t_j (z - t_j))
    #            = - w_hi (I - z diag(1/t_hi))^{-1} w_hi^H,   w_hi[:, j] = b_hi[:, j] / (sqrt(2) t_j).
    # Projecting diag(1/t_hi) onto the top right singular subspace of w_hi preserves
    # BOTH W_{c,+}(0) and dW_{c,+}/dz|_{z=0} to machine precision whenever r_eff >= rank(w_hi).
    w_hi = b_hi / (np.sqrt(2.0) * t_hi)[None, :]
    _u_sv, s_sv, vh_sv = np.linalg.svd(w_hi, full_matrices=False)
    r_eff = min(n_keep_high, int(s_sv.size))
    q_cols = vh_sv[:r_eff, :].conj().T  # (n_hi, r_eff), orthonormal columns in pole space
    inv_t_hi = 1.0 / t_hi
    m_inv = (q_cols.conj().T * inv_t_hi[None, :]) @ q_cols
    m_inv = 0.5 * (m_inv + m_inv.conj().T)
    lam_ritz, v_ritz = eigh_local(m_inv)
    lam_ritz = np.asarray(lam_ritz, dtype=np.float64)
    v_ritz = np.asarray(v_ritz, dtype=np.complex128)
    # Positive support guard: 1/max(t_hi) <= lam_ritz <= 1/min(t_hi)
    lam_ritz = np.clip(lam_ritz, 1.0 / float(t_hi.max()), 1.0 / float(t_hi.min()))
    e_ritz = 1.0 / lam_ritz
    # Sort ascending in frequency
    order = np.argsort(e_ritz)
    e_ritz = e_ritz[order]
    v_ritz = v_ritz[:, order]
    w_new = (w_hi @ q_cols) @ v_ritz
    b_new = w_new * (np.sqrt(2.0) * e_ritz)[None, :]

    new_count = n_low + r_eff
    k_width = int(out_k_pad) if out_k_pad is not None else int(b_S_q.shape[2])
    b_out_host = np.zeros((int(b_S_q.shape[0]), int(b_S_q.shape[1]), k_width), dtype=np.complex128)
    b_out_host[0, :int(mu_S_logical), :n_low] = b_low
    b_out_host[0, :int(mu_S_logical), n_low:new_count] = b_new
    poles2_out = np.ones((k_width,), dtype=np.float64)
    poles2_out[:n_low] = t2[:n_low]
    poles2_out[n_low:new_count] = e_ritz ** 2
    b_out = device_put_process_local(b_out_host, NamedSharding(mesh_xy, P(None, "x", "y")))
    return b_out, poles2_out, new_count


def finalize_downfolded_tangential_model(
    out_path: str,
    *,
    parent_model_path: str,
    parent_header: dict,
    child_qirr_tables,
    q_irr_full_idx: np.ndarray,
    kgrid: tuple[int, int, int],
    mu_S_logical: int,
    child_centroids_md5: str,
    poles2_out: np.ndarray,
    counts_out: np.ndarray,
    window,
    wc0_gamma_rel_err: float | None = None,
) -> None:
    """Stamp ``poles2``, ``header_json``, and commit flag on the downfolded model sidecar."""
    qirr_dict = {
        "irr_idx_q": np.asarray(child_qirr_tables.irr_idx_q, dtype=np.int64).tolist(),
        "sym_idx_q": np.asarray(child_qirr_tables.sym_idx_q, dtype=np.int64).tolist(),
        "q_irr_frac": np.asarray(child_qirr_tables.q_irr_frac, dtype=np.float64).tolist(),
        "sym_perm": np.asarray(child_qirr_tables.sym_perm, dtype=np.int64).tolist(),
        "L_table": np.asarray(child_qirr_tables.L_table, dtype=np.int64).tolist(),
        "n_sym_spatial": int(child_qirr_tables.n_sym_spatial),
    }
    counts_arr = np.asarray(counts_out, dtype=np.int64)
    header = {
        "schema": DOWNFOLD_TANGENTIAL_SCHEMA,
        "representation": str(parent_header["representation"]),
        "finalized": True,
        "parent_model_path": os.path.abspath(parent_model_path),
        "parent_digest": str(parent_header.get("digest", "")),
        "grid": [int(v) for v in kgrid],
        "n_q_full": int(np.prod(kgrid)),
        "n_q_irr": int(len(q_irr_full_idx)),
        "q_irr_full_idx": [int(v) for v in np.asarray(q_irr_full_idx, dtype=np.int64).ravel()],
        "n_mu_logical": int(mu_S_logical),
        "nspinor": int(parent_header.get("nspinor", 1)),
        "factor_components": 1,
        "K": counts_arr.tolist(),
        "Kmax": int(counts_arr.max(initial=0)),
        "centroids_charge_md5": str(child_centroids_md5),
        "qirr": qirr_dict,
        "window": [int(window.left[0]), int(window.left[1]),
                   int(window.right[0]), int(window.right[1])],
        "wc0_gamma_rel_err": (None if wc0_gamma_rel_err is None else float(wc0_gamma_rel_err)),
    }

    def _write():
        with open_h5_settled(out_path, "a") as f:
            set_commit_state(f, False)
            if "poles2_ry2" in f:
                del f["poles2_ry2"]
            f.create_dataset("poles2_ry2", data=np.asarray(poles2_out, dtype=np.float64))
            if "header_json" in f:
                del f["header_json"]
            f.create_dataset(
                "header_json",
                data=np.bytes_(json.dumps(header, sort_keys=True, separators=(",", ":"))),
            )
            set_commit_state(f, True)

    rank0_transaction(out_path, stage="downfold_tangential.finalize", write=_write)
