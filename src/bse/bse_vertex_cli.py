"""CLI driver for dynamical BSE, omitted GW vertex (K_dW), Phi-derivable SOSEX,
and vertex-corrected ground-state orbital magnetic moments on LORRAX's 2D mesh.

Usage (inside a Perlmutter GPU allocation, square P = px * py mesh):
  srun ... python -u -m bse.bse_vertex_cli --deck bse.in \\
      [--restart isdf_downfold.h5] [--poles tangential_model_downfold.h5] \\
      [--qp-rotations rot_Q.h5] [--rhs rhs_Q.npz] [--sigma-mnk sigma_mnk.h5] \\
      [--n-eig 24] [--subspace-k 8] [--nc-internal 32,64,96] \\
      [--sosex-windows 16x4,28x8] [--run-inu] [--run-cohsex] [--run-moments] \\
      --out vertex_results.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

from runtime import debug_print, initialize_communicator_stack, run_main_and_finalize

from common.log import get_logger
from common.units import RYD_TO_EV

log = get_logger(__name__)


def _parse_int_csv(text: str) -> list[int]:
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def _parse_window_csv(text: str) -> list[tuple[int, int]]:
    out = []
    for item in str(text).split(","):
        tok = item.strip().lower()
        if not tok:
            continue
        if "x" not in tok:
            raise ValueError(f"Expected '<nv>x<nc>' in --sosex-windows, got {item!r}")
        nv_s, nc_s = tok.split("x", 1)
        out.append((int(nv_s), int(nc_s)))
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Dynamical BSE, omitted GW vertex K_dW, SOSEX, and orbital-moment CLI.",
    )
    p.add_argument("--deck", "-i", required=True, help="BSE/GW input deck path")
    p.add_argument("--restart", default=None, help="Override restart HDF5 path (e.g. downfolded)")
    p.add_argument("--poles", default=None, help="Tangential shared-pole model.h5 (full or downfolded)")
    p.add_argument("--qp-rotations", default=None, help="Override qp_rotations_file")
    p.add_argument("--eqp", default=None, help="Override eqp_corrections file")
    p.add_argument("--rhs", default=None, help="dm_prep_X.py rhs_*.npz for character & orbital moments")
    p.add_argument("--sigma-mnk", default=None, help="Optional sigma_mnk.h5 for Mode-B vs Mode-A check")
    p.add_argument("--n-val", type=int, default=None, help="Override number_val_bands_fine")
    p.add_argument("--n-cond", type=int, default=None, help="Override number_cond_bands_fine")
    p.add_argument("--n-occ", type=int, default=None, help="Override highest_occupied_band")
    p.add_argument("--n-eig", type=int, default=20, help="Number of static BSE eigenstates to compute")
    p.add_argument("--subspace-k", type=int, default=8, help="Subspace size M for vertex Rayleigh-Ritz")
    p.add_argument("--full-bse", action="store_true", help="Also run full non-TDA Davidson eigensolve")
    p.add_argument("--davidson-tol-mev", type=float, default=0.05, help="Davidson residual tol (meV)")
    p.add_argument("--n-tau-dyn", type=int, default=16, help="Laplace nodes for dynamical direct W")
    p.add_argument("--n-tau-kdw", type=int, default=14, help="Laplace nodes for static-W K_dW")
    p.add_argument("--n-nu-kdw", type=int, default=12, help="Imaginary-frequency nodes for K_dW^{i*nu}(0)")
    p.add_argument("--nc-internal", default="32,64,96", help="CSV of nc_internal values for K_dW sweep")
    p.add_argument("--nv-internal", type=int, default=None, help="Optional nv_internal cap for K_dW")
    p.add_argument("--run-kdw", action="store_true", help="Run 4-channel K_dW^{stat-W} sweep")
    p.add_argument("--run-inu", action="store_true", help="Run full-frequency K_dW^{i*nu}(0)")
    p.add_argument("--run-cohsex", action="store_true", help="Run static COHSEX K_dW")
    p.add_argument("--run-sosex", action="store_true", help="Run Phi-derivable SOSEX")
    p.add_argument("--sosex-windows", default="16x4,28x8", help="CSV of '<nv>x<nc>' active SOSEX manifolds")
    p.add_argument("--run-moments", action="store_true", help="Run MINRES orbital moments & spectral moments")
    p.add_argument("--moment-sources", default="hso_orig,hso_full,dyn,dK",
                   help="CSV of rhs sources to solve when --run-moments is set")
    p.add_argument("--minres-tol", type=float, default=5e-9, help="Relative residual tolerance for MINRES")
    p.add_argument("--minres-maxiter", type=int, default=2500, help="Max iterations for MINRES")
    p.add_argument("--out", required=True, help="Output JSON summary path")
    return p


def _say(msg: str) -> None:
    import jax
    if jax.process_index() == 0:
        print(f"[bse_vertex_cli] {msg}", flush=True)


def _eig_ev(H_ry) -> list[float]:
    import numpy as np
    from distrib_la import eigh_local
    H_h = 0.5 * (np.asarray(H_ry, dtype=np.complex128) + np.asarray(H_ry, dtype=np.complex128).conj().T)
    ev, _ = eigh_local(H_h)
    return [float(x) * RYD_TO_EV for x in np.asarray(ev, dtype=np.float64)]


def _analyze_mode_b_sigma(sigma_mnk_path: str) -> dict:
    """Compare Mode-A (0.5*(Sig(Em)+Sig(En))) vs Mode-B (Sig(min(Em,En))) and extract Z_{nk}."""
    import h5py
    import numpy as np
    from distrib_la import eigh_local

    with h5py.File(sigma_mnk_path, "r") as f:
        keys = list(f.keys())
        out: dict = {"path": os.path.abspath(sigma_mnk_path), "keys": keys}
        if "sigma_c_onshell_dsigma_kn" in f:
            ds = np.asarray(f["sigma_c_onshell_dsigma_kn"][:])
            z_raw = 1.0 / (1.0 - np.real(ds))
            z_clip = np.clip(z_raw, 0.1, 1.0)
            out["z_summary"] = {
                "shape": list(z_raw.shape),
                "min": float(np.min(z_raw)),
                "max": float(np.max(z_raw)),
                "mean_all": float(np.mean(z_clip)),
            }
            if z_raw.shape[1] >= 52:
                out["z_summary"]["mean_o2p_20_32"] = float(np.mean(z_clip[:, 20:32]))
                out["z_summary"]["mean_ni3d_occ_32_48"] = float(np.mean(z_clip[:, 32:48]))
                out["z_summary"]["mean_ni_eg_emp_48_52"] = float(np.mean(z_clip[:, 48:52]))
                out["z_summary"]["z_prod_d_t2g_eg"] = float(
                    np.mean(z_clip[:, 32:48]) * np.mean(z_clip[:, 48:52])
                )

        # Path 1: LORRAX canonical on-shell pair cube sigma_c_kij_ev (2, nk, nb, nb)
        if "sigma_c_kij_ev" in f and "sigma_eval_rel_ev" in f:
            sc_pair = np.asarray(f["sigma_c_kij_ev"][:])
            e_ref = np.asarray(f["sigma_eval_rel_ev"][:], dtype=np.float64)
            if sc_pair.ndim == 4 and sc_pair.shape[0] == 2:
                nk, nb = int(e_ref.shape[0]), int(e_ref.shape[1])
                s0 = sc_pair[0]  # Sigma_c(E_m)
                s1 = sc_pair[1]  # Sigma_c(E_n)
                sig_a = 0.5 * (s0 + s1)
                sig_a = 0.5 * (sig_a + np.conj(np.swapaxes(sig_a, -1, -2)))
                em_le_en = e_ref[:, :, None] <= e_ref[:, None, :]
                sig_b = np.where(em_le_en, s0, s1)
                sig_b = 0.5 * (sig_b + np.conj(np.swapaxes(sig_b, -1, -2)))
                diff_ab = sig_b - sig_a
                out["status"] = "ok_onshell_pair"
                out["max_abs_diff_sig_b_minus_a_ev"] = float(np.max(np.abs(diff_ab)))
                out["rms_diff_sig_b_minus_a_ev"] = float(np.sqrt(np.mean(np.abs(diff_ab) ** 2)))
                if nb >= 52:
                    dd = diff_ab[:, 20:52, 20:52]
                    out["dd_pd_max_abs_diff_ev"] = float(np.max(np.abs(dd)))
                    out["dd_pd_rms_diff_ev"] = float(np.sqrt(np.mean(np.abs(dd) ** 2)))
                if "sigma_total_kij_ev" in f:
                    st_pair = np.asarray(f["sigma_total_kij_ev"][:])
                    if st_pair.shape == sc_pair.shape:
                        ha = 0.5 * (st_pair[0] + st_pair[1])
                        ha = 0.5 * (ha + np.conj(np.swapaxes(ha, -1, -2)))
                        hb = ha + diff_ab
                        hb = 0.5 * (hb + np.conj(np.swapaxes(hb, -1, -2)))
                        ev_a = np.zeros((nk, nb), dtype=np.float64)
                        ev_b = np.zeros((nk, nb), dtype=np.float64)
                        for k in range(nk):
                            ev_a[k], _ = eigh_local(ha[k])
                            ev_b[k], _ = eigh_local(hb[k])
                        out["max_abs_sigma_tot_eig_diff_ev"] = float(np.max(np.abs(ev_b - ev_a)))
                        if nb >= 52:
                            out["dd_pd_eig_rms_diff_ev"] = float(
                                np.sqrt(np.mean((ev_b[:, 20:52] - ev_a[:, 20:52]) ** 2))
                            )
                return out

        out["status"] = "no_pair_or_omega_cube"
        return out


def _load_qp_z_factors(
    sigma_mnk_path: str,
    qp_rot_path: str | None,
    nk_full: int,
    n_occ: int,
    nv_log: int,
    nc_log: int,
):
    """Load quasiparticle renormalization factors ``(Z_c, Z_v)`` on full BZ in BSE band order."""
    import h5py
    import numpy as np

    with h5py.File(sigma_mnk_path, "r") as f:
        if "sigma_c_onshell_dsigma_kn" not in f:
            return None, None
        ds = np.asarray(f["sigma_c_onshell_dsigma_kn"][:])
        z_stored = np.clip(1.0 / (1.0 - np.real(ds)), 0.15, 1.0).astype(np.float64)
        irr = np.asarray(f["irr_idx_k"][:], dtype=np.int64) if "irr_idx_k" in f else None
    if z_stored.shape[0] == nk_full:
        z_full = z_stored
    elif irr is not None and irr.size == nk_full:
        z_full = z_stored[irr]
    else:
        return None, None

    # Transform diagonal Z_dft into QP eigenbasis if qp_rotations is available: Z_n = sum_m |U_mn|^2 Z_m
    if qp_rot_path and os.path.isfile(qp_rot_path):
        with h5py.File(qp_rot_path, "r") as fr:
            U = np.asarray(fr["U_mnk"][:] if "U_mnk" in fr else fr["U"][:], dtype=np.complex128)
            irr_r = np.asarray(fr["irr_idx_k"][:], dtype=np.int64) if "irr_idx_k" in fr else None
            if U.shape[0] != nk_full and irr_r is not None and irr_r.size == nk_full:
                U = U[irr_r]
        if U.shape[0] == nk_full and U.shape[1] == z_full.shape[1]:
            z_full = np.einsum("kmn,km->kn", np.abs(U) ** 2, z_full, optimize=True)
            z_full = np.clip(z_full, 0.15, 1.0)

    v0 = n_occ - nv_log
    c1 = n_occ + nc_log
    if v0 < 0 or c1 > z_full.shape[1]:
        return None, None
    z_v = np.ascontiguousarray(z_full[:, v0:n_occ], dtype=np.float64)
    z_c = np.ascontiguousarray(z_full[:, n_occ:c1], dtype=np.float64)
    return z_c, z_v


def _compute_state_characters(X_sub_host, rhs_npz: dict) -> list[dict]:
    """Compute Ni-3d, O-2p, and spin-flip character of each TDA eigenstate."""
    import numpy as np

    # X_sub_host: (M, nc, nv_asc, nk); rhs_npz has (nk, nc) and (nk, nv_rev)
    m_sub, nc, nv, nk = X_sub_host.shape
    dv = np.asarray(rhs_npz["dv"], dtype=np.float64)[:, ::-1].T  # (nv_asc, nk)
    dc = np.asarray(rhs_npz["dc"], dtype=np.float64).T           # (nc, nk)
    pv = np.asarray(rhs_npz["pv"], dtype=np.float64)[:, ::-1].T
    pc = np.asarray(rhs_npz["pc"], dtype=np.float64).T
    sv = np.asarray(rhs_npz["sv"], dtype=np.float64)[:, ::-1].T
    sc = np.asarray(rhs_npz["sc"], dtype=np.float64).T

    chars = []
    for s in range(m_sub):
        w = np.abs(X_sub_host[s]) ** 2  # (nc, nv, nk)
        wt = float(np.sum(w))
        w_n = w / max(wt, 1e-30)
        dd_w = float(np.sum(w_n * (dc[:, None, :] * dv[None, :, :])))
        pd_w = float(np.sum(w_n * (dc[:, None, :] * pv[None, :, :])))
        dp_w = float(np.sum(w_n * (pc[:, None, :] * dv[None, :, :])))
        # Spin-flip proxy: (1 - s_c * s_v) / 2 (1 = pure spin-flip magnon, 0 = spin-conserving d-d)
        sf_w = float(np.sum(w_n * 0.5 * (1.0 - sc[:, None, :] * sv[None, :, :])))
        chars.append({
            "dd_weight": dd_w,
            "pd_ct_weight": pd_w,
            "dp_weight": dp_w,
            "spin_flip_frac": sf_w,
            "d_occ_mean": float(np.sum(w_n * dv[None, :, :])),
            "d_emp_mean": float(np.sum(w_n * dc[:, None, :])),
        })
    return chars


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    t_all = time.time()
    initialize_communicator_stack(print_fn=debug_print)

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import device_put_process_local, gather_to_host
    from file_io.restart_bundle import _find_restart_file
    from bse.bse_window import deck_raw_values
    from bse.bse_dynamical import (
        dynamical_direct_subspace_rr,
        load_tangential_pole_model,
        orbital_spectral_moments,
        screening_sensitivity_and_pole_windows,
        solve_nonlinear_subspace,
        solve_orbital_response_minres,
    )
    from bse.bse_loading import load_bse_data_from_restart_sharded
    from bse.bse_nontda import _full_matvec_and_args
    from bse.bse_ring_comm import create_mesh_xy_from_flags, make_bse_shardings
    from bse.bse_solve import solve_bse_sharded
    from bse.bse_stack_matvec import build_bse_stack_matvec
    from bse.bse_vertex import (
        k_dw_cohsex_subspace_rr,
        k_dw_subspace_rr,
        sosex_sigma_and_kernel_subspace,
    )

    mesh_xy = create_mesh_xy_from_flags(None, None)
    sh = make_bse_shardings(mesh_xy)
    deck_path = os.path.abspath(args.deck)
    params = deck_raw_values(deck_path)
    deck_dir = os.path.dirname(deck_path)

    def _resolve_path(val):
        if not val:
            return None
        return val if os.path.isabs(val) else os.path.join(deck_dir, val)

    n_val = int(args.n_val if args.n_val is not None else params.get("number_val_bands_fine", 48))
    n_cond = int(args.n_cond if args.n_cond is not None else params.get("number_cond_bands_fine", 192))
    n_occ = args.n_occ
    if n_occ is None and params.get("highest_occupied_band") is not None:
        n_occ = int(params["highest_occupied_band"])
    qp_rot = args.qp_rotations or _resolve_path(params.get("qp_rotations_file"))
    eqp_path = args.eqp or _resolve_path(params.get("eqp_corrections"))
    restart_file = args.restart or _find_restart_file(deck_path)
    if not restart_file or not os.path.isfile(restart_file):
        raise FileNotFoundError(f"Could not locate restart file (got {restart_file!r})")

    need_v_full = bool(args.run_inu or args.run_sosex)
    _say(f"Loading BSE payload from {restart_file} (nv={n_val}, nc={n_cond}, n_occ={n_occ}, "
         f"qp_rot={qp_rot}, load_v_full={need_v_full})")
    data = load_bse_data_from_restart_sharded(
        restart_file,
        n_val=n_val,
        n_cond=n_cond,
        mesh_xy=mesh_xy,
        input_file=deck_path,
        n_occ=n_occ,
        eqp_file=eqp_path,
        qp_rotations_file=qp_rot,
        load_v_full=need_v_full,
        coupling_legs=True,
        need_W=True,
        degeneracy_mode=str(params.get("band_degeneracy", "off")),
    )
    nkx, nky, nkz = int(data["nkx"]), int(data["nky"]), int(data["nkz"])
    nk = nkx * nky * nkz
    nc_log, nv_log = int(data["n_cond"]), int(data["n_val"])
    nc_pad, nv_pad = int(data["n_cond_pad"]), int(data["n_val_pad"])
    n_rmu = int(data["n_rmu"])
    n_rmu_pad = int(data["n_rmu_pad"])

    # Preserve W_q before solve_bse_sharded / _full_matvec_and_args consumes data["W_q"] -> W_R!
    W_q_saved = data["W_q"] * 1.0
    V_q_saved = data.get("V_q_full")

    results: dict = {
        "deck": deck_path,
        "restart": os.path.abspath(restart_file),
        "poles": os.path.abspath(args.poles) if args.poles else None,
        "qp_rotations": os.path.abspath(qp_rot) if qp_rot else None,
        "rhs": os.path.abspath(args.rhs) if args.rhs else None,
        "kgrid": [nkx, nky, nkz],
        "n_val": nv_log,
        "n_cond": nc_log,
        "n_rmu": n_rmu,
        "mesh_shape": [int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])],
    }

    # --- 1. Static TDA BSE eigensolve ---
    t0 = time.time()
    _say(f"Stage 1a: Static TDA Davidson (n_eig={args.n_eig}, tol={args.davidson_tol_mev} meV)")
    evals_tda_d, evecs_tda, _n_it_tda = solve_bse_sharded(
        data,
        mesh_xy,
        n_eig=int(args.n_eig),
        tda=True,
        keep_W_R=True,
        davidson_tol_Ry=float(args.davidson_tol_mev) / (RYD_TO_EV * 1e3),
    )
    # Restore W_q reference onto data for downstream vertex routines
    data["W_q"] = W_q_saved
    evals_tda_ry = np.asarray(gather_to_host(evals_tda_d), dtype=np.float64)
    evals_tda_ev = evals_tda_ry * RYD_TO_EV
    results["static_tda"] = {
        "evals_ev": [float(x) for x in evals_tda_ev],
        "wall_s": time.time() - t0,
    }
    _say(f"  TDA lowest 10 (eV): {[round(float(x), 4) for x in evals_tda_ev[:10]]}")

    # Optional character analysis from rhs_*.npz
    rhs_data = None
    if args.rhs and os.path.isfile(args.rhs):
        rhs_data = dict(np.load(args.rhs, allow_pickle=True))

    m_sub = min(int(args.subspace_k), int(evals_tda_ry.size))
    X_sub = evecs_tda[:m_sub, 0] if evecs_tda.ndim == 5 else evecs_tda[:m_sub]
    X_sub = jax.lax.with_sharding_constraint(X_sub, sh.X)
    X_sub_host = np.asarray(gather_to_host(X_sub), dtype=np.complex128)[:, :nc_log, :nv_log, :]
    if rhs_data is not None and "dv" in rhs_data:
        chars = _compute_state_characters(X_sub_host, rhs_data)
        results["static_tda"]["characters"] = chars
        for s_i, ch in enumerate(chars):
            _say(f"  state {s_i:2d}: E={evals_tda_ev[s_i]:7.4f} eV | dd={ch['dd_weight']:.3f} "
                 f"pd={ch['pd_ct_weight']:.3f} spin_flip={ch['spin_flip_frac']:.3f}")

    # --- 1b. Optional Full Non-TDA Davidson ---
    if args.full_bse:
        t0 = time.time()
        _say(f"Stage 1b: Static Full Non-TDA Davidson (n_eig={args.n_eig}, instability=continue)")
        try:
            data_nt = dict(data)
            data_nt["W_q"] = W_q_saved * 1.0
            evals_nt_d, _evecs_nt, _n_it_nt = solve_bse_sharded(
                data_nt,
                mesh_xy,
                n_eig=int(args.n_eig),
                tda=False,
                full_solver="davidson",
                full_on_indefinite="continue",
                davidson_tol_Ry=float(args.davidson_tol_mev) / (RYD_TO_EV * 1e3),
            )
            evals_nt_raw = np.asarray(gather_to_host(evals_nt_d)) * RYD_TO_EV
            evals_nt_ev = np.real(evals_nt_raw).astype(np.float64)
            results["static_full_bse"] = {
                "evals_ev": [float(x) for x in evals_nt_ev],
                "evals_imag_ev": [float(x) for x in np.imag(evals_nt_raw)],
                "wall_s": time.time() - t0,
            }
            _say(f"  Full-BSE lowest 10 (eV): {[round(float(x), 4) for x in evals_nt_ev[:10]]}")
        except Exception as exc:
            _say(f"  Full-BSE Davidson skipped/refused: {type(exc).__name__}: {exc}")
            results["static_full_bse"] = {"error": f"{type(exc).__name__}: {exc}"}

    H0_sub = np.diag(evals_tda_ry[:m_sub].astype(np.complex128))
    vertex_deltas_ry: dict[str, np.ndarray] = {}

    # --- 2 & 3. Pole-window sensitivity & Dynamical direct BSE ---
    pole_model = None
    dyn_res = None
    if args.poles and os.path.isfile(args.poles):
        t0 = time.time()
        _say(f"Loading tangential pole model from {args.poles} (mu_pad={n_rmu_pad})")
        pole_model = load_tangential_pole_model(args.poles, mesh_xy, mu_pad=n_rmu_pad)
        results["pole_model_info"] = {
            "representation": pole_model["representation"],
            "n_mu_logical": int(pole_model["n_mu_logical"]),
            "Kmax": int(pole_model["Kmax"]),
            "n_q_irr": int(pole_model["n_q_irr"]),
        }

        _say("Stage 2: Screening sensitivity & 6-window pole decomposition")
        pw = screening_sensitivity_and_pole_windows(X_sub, pole_model, data, mesh_xy)
        results["pole_windows"] = {
            "d_omega_d_lambda_ev": [float(x) for x in pw["total_wc0_diag_ev"]],
            "total_wc0_diag_ev": [float(x) for x in pw["total_wc0_diag_ev"]],
            "sum_rule_max_err_ev": float(pw["sum_rule_max_err_ry"]) * RYD_TO_EV,
            "windows": [
                {
                    "lo_ev": float(w["lo_ev"]),
                    "hi_ev": None if not np.isfinite(w["hi_ev"]) else float(w["hi_ev"]),
                    "diag_ev": [float(x) for x in w["diag_ev"]],
                    "n_poles": int(w["n_poles"]),
                }
                for w in pw["windows"]
            ],
            "wall_s": time.time() - t0,
        }
        _say(f"  Pole sum-rule max err: {pw['sum_rule_max_err_ry'] * RYD_TO_EV:.2e} eV; "
             f"dOmega/dlambda (eV)[:6]: {[round(float(x), 3) for x in pw['total_wc0_diag_ev'][:6]]}")

        t0 = time.time()
        _say(f"Stage 3: Dynamical direct BSE Delta H_dyn^W(Omega) (n_tau={args.n_tau_dyn})")
        dyn_res = dynamical_direct_subspace_rr(
            X_sub, pole_model, data, mesh_xy, n_tau=int(args.n_tau_dyn)
        )
        nl_dyn = solve_nonlinear_subspace(H0_sub, dyn_res["eval_delta_h"])
        # Representative Omega for vertex delta (median of lowest non-zero states, e.g. state 2 or 3)
        om_rep = float(evals_tda_ry[min(2, m_sub - 1)])
        dh_dyn_rep = dyn_res["eval_delta_h"](om_rep)
        vertex_deltas_ry["dyn_direct"] = dh_dyn_rep
        results["dynamical_direct"] = {
            "evals_stat_ev": [float(x) * RYD_TO_EV for x in nl_dyn["evals_stat_ry"]],
            "evals_pert_ev": [float(x) * RYD_TO_EV for x in nl_dyn["evals_pert_ry"]],
            "evals_sc_ev": [float(x) * RYD_TO_EV for x in nl_dyn["evals_sc_ry"]],
            "z_renorm": [float(x) for x in nl_dyn["z_renorm"]],
            "diag_shift_at_stat_ev": [
                float(np.real(dyn_res["eval_delta_h"](float(evals_tda_ry[s]))[s, s])) * RYD_TO_EV
                for s in range(m_sub)
            ],
            "wall_s": time.time() - t0,
        }
        _say(f"  Dyn direct pert (eV): {[round(float(x)*RYD_TO_EV, 4) for x in nl_dyn['evals_pert_ry'][:8]]}")
        _say(f"  Dyn direct SC   (eV): {[round(float(x)*RYD_TO_EV, 4) for x in nl_dyn['evals_sc_ry'][:8]]}")

        # --- 3b. Marini-Del Sole (2003) / Strinati Z-renormalized dynamical BSE ---
        if args.sigma_mnk and os.path.isfile(args.sigma_mnk):
            t0_z = time.time()
            z_c_h, z_v_h = _load_qp_z_factors(
                args.sigma_mnk, qp_rot, nk, int(n_occ or nv_log), nv_log, nc_log
            )
            if z_c_h is not None and z_v_h is not None:
                _say("Stage 3b: Marini-Del Sole Z-renormalized dynamical BSE (G+W cancellation)")
                from bse.bse_dynamical import _subspace_gram_program

                gram_fn = _subspace_gram_program(mesh_xy)
                z_pair_pad = np.ones((1, nc_pad, nv_pad, nk), dtype=np.float64)
                z_pair_pad[0, :nc_log, :nv_log, :] = np.sqrt(
                    z_c_h.T[:, None, :] * z_v_h.T[None, :, :]
                )
                z_sqrt_d = device_put_process_local(z_pair_pad, sh.X)
                X_Z = X_sub * z_sqrt_d

                # Exact full-space K_stat expectation on X_sub and X_Z via TDA matvec
                data_z = dict(data)
                data_z["W_q"] = W_q_saved * 1.0
                _pair_z, mv_args_z = _full_matvec_and_args(data_z, mesh_xy, sh, include_W=True)
                tda_mv_z = build_bse_stack_matvec(
                    mesh_xy, nkx, nky, nkz, kernel="bse",
                    exchange_channel=data.get("exchange_channel", "singlet"),
                )
                ec_z = np.asarray(gather_to_host(jnp.asarray(mv_args_z[4])), dtype=np.float64)
                ev_z = np.asarray(gather_to_host(jnp.asarray(mv_args_z[5])), dtype=np.float64)
                D_z_np = np.zeros((1, nc_pad, nv_pad, nk), dtype=np.float64)
                D_z_np[0, :nc_log, :nv_log, :] = (
                    ec_z.T[:nc_log, None, :] - ev_z.T[None, :nv_log, :]
                )
                D_z_d = device_put_process_local(D_z_np, sh.X)
                D_sub = np.asarray(gather_to_host(gram_fn(X_sub, D_z_d * X_sub)), dtype=np.complex128)
                D_sub = 0.5 * (D_sub + D_sub.conj().T)
                K_stat_0 = H0_sub - D_sub

                HX_Z = tda_mv_z(X_Z, *mv_args_z)
                DX_Z = D_z_d * X_Z
                K_stat_Z = np.asarray(gather_to_host(gram_fn(X_Z, HX_Z - DX_Z)), dtype=np.complex128)
                K_stat_Z = 0.5 * (K_stat_Z + K_stat_Z.conj().T)
                dH_Z = K_stat_Z - K_stat_0
                HX_Z.delete()
                DX_Z.delete()

                # Z-weighted dynamical W shift: <X_Z | dK_dyn^W(Omega) | X_Z>
                dyn_z = dynamical_direct_subspace_rr(
                    X_Z, pole_model, data, mesh_xy, n_tau=int(args.n_tau_dyn)
                )
                nl_mds_exact = solve_nonlinear_subspace(
                    H0_sub, lambda om, _dz=dH_Z, _dw=dyn_z["eval_delta_h"]: _dz + _dw(om)
                )
                nl_mds_1st = solve_nonlinear_subspace(
                    H0_sub, lambda om, _dz=dH_Z, _dw=dyn_res["eval_delta_h"]: _dz + _dw(om)
                )
                z_eff_diag = np.real(np.diag(np.asarray(gather_to_host(gram_fn(X_Z, X_Z)))))
                d_exp_ev = np.real(np.diag(D_sub)) * RYD_TO_EV
                eb_stat_ev = d_exp_ev - evals_tda_ev[:m_sub]
                dz_diag_ev = np.real(np.diag(dH_Z)) * RYD_TO_EV
                dw_z_diag_ev = [
                    float(np.real(dyn_z["eval_delta_h"](float(evals_tda_ry[s]))[s, s])) * RYD_TO_EV
                    for s in range(m_sub)
                ]
                vertex_deltas_ry["dyn_mds_exact"] = dH_Z + dyn_z["eval_delta_h"](om_rep)
                vertex_deltas_ry["dyn_mds_1st"] = dH_Z + dh_dyn_rep
                results["dynamical_mds_z"] = {
                    "z_c_z_v_mean_per_state": [float(x) for x in z_eff_diag],
                    "D_qp_expect_ev": [float(x) for x in d_exp_ev],
                    "E_bind_stat_ev": [float(x) for x in eb_stat_ev],
                    "dH_Z_stat_diag_ev": [float(x) for x in dz_diag_ev],
                    "dH_dyn_W_Z_diag_ev": dw_z_diag_ev,
                    "evals_mds_exact_pert_ev": [float(x) * RYD_TO_EV for x in nl_mds_exact["evals_pert_ry"]],
                    "evals_mds_exact_sc_ev": [float(x) * RYD_TO_EV for x in nl_mds_exact["evals_sc_ry"]],
                    "evals_mds_1st_pert_ev": [float(x) * RYD_TO_EV for x in nl_mds_1st["evals_pert_ry"]],
                    "evals_mds_1st_sc_ev": [float(x) * RYD_TO_EV for x in nl_mds_1st["evals_sc_ry"]],
                    "wall_s": time.time() - t0_z,
                }
                _say(f"  MDS <Z_c Z_v>[:8]:        {[round(float(x), 3) for x in z_eff_diag[:8]]}")
                _say(f"  MDS dH_Z (stat) (eV)[:8]: {[round(float(x), 3) for x in dz_diag_ev[:8]]}")
                _say(f"  MDS dH_W_Z (eV)[:8]:      {[round(float(x), 3) for x in dw_z_diag_ev[:8]]}")
                _say(f"  MDS exact pert (eV)[:8]:  {[round(float(x)*RYD_TO_EV, 4) for x in nl_mds_exact['evals_pert_ry'][:8]]}")
                _say(f"  MDS 1st   pert (eV)[:8]:  {[round(float(x)*RYD_TO_EV, 4) for x in nl_mds_1st['evals_pert_ry'][:8]]}")
                X_Z.delete()
                z_sqrt_d.delete()
                D_z_d.delete()

    # --- 4. Omitted GW vertex K_dW ---
    kdw_best_eval = None
    kdw_inu_mat = None
    if args.run_kdw:
        nc_list = _parse_int_csv(args.nc_internal)
        results["k_dw_sweep"] = {}
        for idx_nc, nc_i in enumerate(nc_list):
            t0 = time.time()
            run_inu_here = bool(args.run_inu and idx_nc == len(nc_list) - 1
                                and pole_model is not None and V_q_saved is not None)
            _say(f"Stage 4: K_dW (nc_internal={nc_i}, nv_internal={args.nv_internal}, run_inu={run_inu_here})")
            kdw = k_dw_subspace_rr(
                X_sub,
                data,
                mesh_xy,
                W0_q_5d=W_q_saved,
                pole_model=pole_model if run_inu_here else None,
                V_q_5d=V_q_saved if run_inu_here else None,
                n_tau=int(args.n_tau_kdw),
                n_nu=int(args.n_nu_kdw),
                nc_internal=int(nc_i),
                nv_internal=args.nv_internal,
            )
            kdw_best_eval = kdw["eval_stat_w"]
            k0 = kdw["eval_stat_w"](0.0)
            diag_stat = []
            ch_stat = {"A1": [], "A2": [], "B1": [], "B2": [], "K_tot": []}
            for s in range(m_sub):
                ks = kdw["eval_stat_w"](float(evals_tda_ry[s]))
                diag_stat.append(float(np.real(ks["K_tot"][s, s])) * RYD_TO_EV)
                for key in ch_stat:
                    ch_stat[key].append(float(np.real(ks[key][s, s])) * RYD_TO_EV)

            entry = {
                "nc_internal": int(kdw["nc_internal"]),
                "nv_internal": int(kdw["nv_internal"]),
                "diag_at_stat_ev": diag_stat,
                "channels_at_stat_ev": ch_stat,
                "diag_at_zero_ev": [float(np.real(k0["K_tot"][s, s])) * RYD_TO_EV for s in range(m_sub)],
                "evals_stat_plus_kdw0_ev": _eig_ev(H0_sub + k0["K_tot"]),
                "wall_s": time.time() - t0,
            }
            if dyn_res is not None:
                nl_both = solve_nonlinear_subspace(
                    H0_sub, lambda om, _d=dyn_res["eval_delta_h"], _k=kdw["eval_stat_w"]: _d(om) + _k(om)["K_tot"]
                )
                entry["evals_dyn_plus_kdw_pert_ev"] = [float(x) * RYD_TO_EV for x in nl_both["evals_pert_ry"]]
                entry["evals_dyn_plus_kdw_sc_ev"] = [float(x) * RYD_TO_EV for x in nl_both["evals_sc_ry"]]
            if run_inu_here and "K_inu_total" in kdw:
                kdw_inu_mat = kdw["K_inu_total"]
                entry["k_inu_minimax_n_times"] = int(kdw["minimax_n_times"])
                entry["k_inu_diag_ev"] = [float(np.real(kdw_inu_mat[s, s])) * RYD_TO_EV for s in range(m_sub)]
                entry["k_inu_channels_ev"] = {
                    k: [float(np.real(kdw[f"K_inu_{k}"][s, s])) * RYD_TO_EV for s in range(m_sub)]
                    for k in ("A1", "A2", "B1", "B2")
                }
                entry["evals_stat_plus_kinu_ev"] = _eig_ev(H0_sub + kdw_inu_mat)
                _say(f"  K_dW^{{i*nu}}(0) diag (eV): {[round(x, 4) for x in entry['k_inu_diag_ev'][:8]]}")
            results["k_dw_sweep"][str(nc_i)] = entry
            _say(f"  K_dW(nc={nc_i}) diag@stat (eV): {[round(x, 4) for x in diag_stat[:8]]}")

        if kdw_best_eval is not None:
            om_rep = float(evals_tda_ry[min(2, m_sub - 1)])
            k_rep = kdw_best_eval(om_rep)["K_tot"]
            vertex_deltas_ry["k_dw_statw"] = k_rep
            if dyn_res is not None:
                vertex_deltas_ry["dyn_plus_kdw"] = dyn_res["eval_delta_h"](om_rep) + k_rep
        if kdw_inu_mat is not None:
            vertex_deltas_ry["k_dw_inu"] = kdw_inu_mat

    if args.run_cohsex:
        t0 = time.time()
        nc_c = _parse_int_csv(args.nc_internal)[-1]
        _say(f"Stage 4b: Static COHSEX K_dW (nc_internal={nc_c})")
        csx = k_dw_cohsex_subspace_rr(
            X_sub, data, mesh_xy, W0_q_5d=W_q_saved, n_tau=int(args.n_tau_kdw),
            nc_internal=int(nc_c), nv_internal=args.nv_internal,
        )
        results["k_dw_cohsex"] = {
            "sex_diag_ev": [float(np.real(csx["K_cohsex_sex"][s, s])) * RYD_TO_EV for s in range(m_sub)],
            "coh_diag_ev": [float(np.real(csx["K_cohsex_coh"][s, s])) * RYD_TO_EV for s in range(m_sub)],
            "total_diag_ev": [float(np.real(csx["K_cohsex_total"][s, s])) * RYD_TO_EV for s in range(m_sub)],
            "anti_hermitian_ratio": float(csx["anti_hermitian_ratio"]),
            "evals_stat_plus_cohsex_ev": _eig_ev(H0_sub + csx["K_cohsex_total"]),
            "wall_s": time.time() - t0,
        }
        vertex_deltas_ry["k_dw_cohsex"] = csx["K_cohsex_total"]
        _say(f"  K_dW^COHSEX diag (eV): {[round(x, 4) for x in results['k_dw_cohsex']['total_diag_ev'][:8]]}")

    # --- 5. Phi-derivable SOSEX ---
    if args.run_sosex:
        sosex_wins = _parse_window_csv(args.sosex_windows)
        results["sosex"] = {}
        om_rep = float(evals_tda_ry[min(2, m_sub - 1)])
        for (nv_a, nc_a) in sosex_wins:
            for variant in ("W0_W0", "sym_v_W0"):
                if variant == "sym_v_W0" and V_q_saved is None:
                    continue
                t0 = time.time()
                label = f"{nv_a}x{nc_a}_{variant}"
                _say(f"Stage 5: Phi-derivable SOSEX ({label}, Omega={om_rep * RYD_TO_EV:.3f} eV)")
                occ_sel = np.arange(max(0, nv_log - int(nv_a)), nv_log, dtype=np.int32)
                emp_sel = np.arange(0, min(nc_log, int(nc_a)), dtype=np.int32)
                sx = sosex_sigma_and_kernel_subspace(
                    X_sub,
                    data,
                    mesh_xy,
                    W_a_q_5d=W_q_saved,
                    W_b_q_5d=V_q_saved if variant == "sym_v_W0" else None,
                    symmetrize_ab=(variant == "sym_v_W0"),
                    occ_idx=occ_sel,
                    emp_idx=emp_sel,
                    omega_ry=om_rep,
                )
                entry = {
                    "nv_active": int(len(sx["occ_idx"])),
                    "nc_active": int(len(sx["emp_idx"])),
                    "active_weight_per_state": [float(x) for x in sx["active_weight_per_state"]],
                    "omega_ry": float(om_rep),
                    "H_sig_2p2h_diag_ev": [float(np.real(sx["dH_sig_2p2h_ry"][s, s])) * RYD_TO_EV for s in range(m_sub)],
                    "H_sig_dyson_diag_ev": [float(np.real(sx["dH_sig_dyson_ry"][s, s])) * RYD_TO_EV for s in range(m_sub)],
                    "K_pp_diag_ev": [float(np.real(sx["K_pp_dir_ry"][s, s])) * RYD_TO_EV for s in range(m_sub)],
                    "K_hh_diag_ev": [float(np.real(sx["K_hh_dir_ry"][s, s])) * RYD_TO_EV for s in range(m_sub)],
                    "K_ph_diag_ev": [float(np.real(sx["K_ph_2x_ry"][s, s])) * RYD_TO_EV for s in range(m_sub)],
                    "H_sosex_2p2h_diag_ev": [float(np.real(sx["dH_sosex_2p2h_total_ry"][s, s])) * RYD_TO_EV for s in range(m_sub)],
                    "H_sosex_dyson_diag_ev": [float(np.real(sx["dH_sosex_dyson_total_ry"][s, s])) * RYD_TO_EV for s in range(m_sub)],
                    "evals_stat_plus_sosex_2p2h_ev": _eig_ev(H0_sub + sx["dH_sosex_2p2h_total_ry"]),
                    "evals_stat_plus_sosex_dyson_ev": _eig_ev(H0_sub + sx["dH_sosex_dyson_total_ry"]),
                    "wall_s": time.time() - t0,
                }
                if "dyn_plus_kdw" in vertex_deltas_ry:
                    entry["evals_full_2p2h_ev"] = _eig_ev(
                        H0_sub + vertex_deltas_ry["dyn_plus_kdw"] + sx["dH_sosex_2p2h_total_ry"]
                    )
                results["sosex"][label] = entry
                vertex_deltas_ry[f"sosex_{label}"] = sx["dH_sosex_2p2h_total_ry"]
                if "dyn_plus_kdw" in vertex_deltas_ry:
                    vertex_deltas_ry[f"full2p2h_{label}"] = (
                        vertex_deltas_ry["dyn_plus_kdw"] + sx["dH_sosex_2p2h_total_ry"]
                    )
                _say(f"  SOSEX {label} diag (eV): {[round(x, 4) for x in entry['H_sosex_2p2h_diag_ev'][:8]]}")
                _say(f"  E(stat+SOSEX) (eV):      {[round(x, 4) for x in entry['evals_stat_plus_sosex_2p2h_ev'][:8]]}")

    # --- 6. Ground-state orbital moment m_L & spectral moments ---
    if args.run_moments and rhs_data is not None:
        t0 = time.time()
        _say("Stage 6: Real-MINRES ground-state orbital moments m_L & spectral moments")
        data_mv = dict(data)
        data_mv["W_q"] = W_q_saved * 1.0
        pair, mv_args = _full_matvec_and_args(data_mv, mesh_xy, sh, include_W=True)
        tda_mv = build_bse_stack_matvec(
            mesh_xy, nkx, nky, nkz, kernel="bse",
            exchange_channel=data.get("exchange_channel", "singlet"),
        )
        eps_c_h = np.asarray(gather_to_host(jnp.asarray(mv_args[4])), dtype=np.float64)
        eps_v_h = np.asarray(gather_to_host(jnp.asarray(mv_args[5])), dtype=np.float64)
        D_int = eps_c_h.T[:, None, :] - eps_v_h.T[None, :, :]  # (nc_pad, nv_pad, nk)
        mask_np = np.zeros((nc_pad, nv_pad, nk), dtype=np.float64)
        mask_np[:nc_log, :nv_log, :] = 1.0
        mask_d = device_put_process_local(mask_np.reshape(1, nc_pad, nv_pad, nk), sh.X)
        D_d = device_put_process_local(
            np.where(mask_np > 0, D_int, 1.0).reshape(1, nc_pad, nv_pad, nk), sh.X
        )

        names = [str(x) for x in rhs_data["names"]]
        B_rhs = np.asarray(rhs_data["b"], dtype=np.complex128)
        Lw = np.asarray(rhs_data["Lw"], dtype=np.complex128)
        Dnpz = np.asarray(rhs_data["D"], dtype=np.float64)
        outside = np.asarray(rhs_data["outside"], dtype=np.float64)
        ko_prep = np.asarray(rhs_data["kernel_off_win"], dtype=np.float64)
        m_basis = float(rhs_data["m_basis"])

        def _to_int(Af):
            return np.ascontiguousarray(Af.transpose(1, 2, 0)[:, ::-1, :])

        def _to_file(Ai):
            return np.ascontiguousarray(Ai[:nc_log, :nv_log, :][:, ::-1, :].transpose(2, 0, 1))

        eps_c_raw_h = np.asarray(gather_to_host(jnp.asarray(data["eps_c"])), dtype=np.float64)
        D_raw = eps_c_raw_h.T[:, None, :] - eps_v_h.T[None, :, :]
        dD_op_ev = float(np.max(np.abs(_to_int(Dnpz) - D_int[:nc_log, :nv_log, :])) * RYD_TO_EV)
        dD_raw_ev = float(np.max(np.abs(_to_int(Dnpz) - D_raw[:nc_log, :nv_log, :])) * RYD_TO_EV)
        dD_ev = min(dD_op_ev, dD_raw_ev)
        _say(f"  rhs basis check: max |D_rhs - D_op| = {dD_op_ev:.3e} eV, "
             f"|D_rhs - D_raw| = {dD_raw_ev:.3e} eV (m_basis = {m_basis:+.6f} mu_B)")
        if dD_ev >= 2e-3:
            raise ValueError(
                f"GATE rhs_basis_mismatch: max |D_rhs - D_bse| = {dD_ev:.3e} eV >= 2e-3 eV"
            )

        def _dm_of_x(x_dev):
            xf = _to_file(np.asarray(gather_to_host(x_dev), dtype=np.complex128)[0])
            return float((2.0 / nk) * np.sum(Lw * xf).real)

        s1 = device_put_process_local(np.float64(1.0), NamedSharding(mesh_xy, P()))
        sm1 = device_put_process_local(np.float64(-1.0), NamedSharding(mesh_xy, P()))
        apply_tda = lambda x: tda_mv(x, *mv_args) * mask_d
        apply_full = lambda x: pair(x, s1, *mv_args) * mask_d
        apply_amb = lambda x: pair(x, sm1, *mv_args) * mask_d

        # Spectral moments of Loewdin L_alpha operator: L_cv = conj(Lw_vc)
        L_int = np.zeros((1, nc_pad, nv_pad, nk), dtype=np.complex128)
        L_int[0, :nc_log, :nv_log, :] = np.conj(_to_int(Lw))
        L_d = device_put_process_local(L_int, sh.X)
        L_resp = solve_orbital_response_minres(
            apply_full, L_d, D_d, mesh_xy, rtol=float(args.minres_tol), max_iter=int(args.minres_maxiter)
        )
        spec_mom = orbital_spectral_moments(
            L_d, evals_tda_ry[:m_sub], X_sub, mesh_xy,
            apply_A_minus_B=apply_amb, X_static_resp=L_resp["x"],
        )
        results["orbital_spectral_moments"] = {
            "m0_sub": float(spec_mom["m0_sub"]) / nk,
            "m0_full": float(spec_mom["m0_full"]) / nk,
            "m0_captured_frac": float(spec_mom["m0_captured_frac"]),
            "m1_sub_ev": float(spec_mom["m1_sub_ry"]) * RYD_TO_EV / nk,
            "m1_full_ev": float(spec_mom["m1_full_ry"]) * RYD_TO_EV / nk,
            "centroid_sub_ev": float(spec_mom["centroid_sub_ev"]),
            "centroid_full_ev": float(spec_mom["centroid_full_ev"]),
            "m_neg1_sub_inv_ev": float(spec_mom["m_neg1_sub_ry_inv"]) / (RYD_TO_EV * nk),
            "m_neg1_full_inv_ev": float(spec_mom["m_neg1_full_ry_inv"]) / (RYD_TO_EV * nk),
            "m_neg1_captured_frac": float(spec_mom["m_neg1_captured_frac"]),
            "weights_per_state": [float(x) / nk for x in spec_mom["weights_per_state"]],
        }
        _say(f"  Spectral moments: m0_cap={spec_mom['m0_captured_frac']:.3f}, "
             f"m_-1_cap={spec_mom['m_neg1_captured_frac']:.3f}, "
             f"m1/m0(sub)={spec_mom['centroid_sub_ev']:.3f} eV, "
             f"m1/m0(full)={spec_mom['centroid_full_ev']:.3f} eV")

        want_src = set(s.strip() for s in args.moment_sources.split(",") if s.strip())
        mom_out = {"m_basis": m_basis, "D_check_ev": dD_ev, "sources": {}}
        for idx_s, nm in enumerate(names):
            if want_src and nm not in want_src:
                continue
            b_int = np.zeros((1, nc_pad, nv_pad, nk), dtype=np.complex128)
            b_int[0, :nc_log, :nv_log, :] = _to_int(B_rhs[idx_s])
            rhs_d = device_put_process_local(-b_int, sh.X)
            ent = {
                "outside_window": float(outside[idx_s]),
                "kernel_off_window": float(ko_prep[idx_s]),
                "static": {},
                "vertex_corrected_full": {},
            }
            for mode_name, op_fn in (("tda", apply_tda), ("full", apply_full)):
                sol = solve_orbital_response_minres(
                    op_fn, rhs_d, D_d, mesh_xy,
                    rtol=float(args.minres_tol), max_iter=int(args.minres_maxiter),
                )
                dm_w = _dm_of_x(sol["x"])
                ent["static"][mode_name] = {
                    "dm_window": dm_w,
                    "dm_total": dm_w + float(outside[idx_s]),
                    "n_iter": int(sol["n_iter"]),
                    "rel_resid": float(sol["rel_resid"]),
                    "converged": bool(sol["converged"]),
                }
                _say(f"  m_L [{nm:10s} {mode_name:4s}]: dm_win={dm_w:+.6f}, "
                     f"dm_tot={dm_w + float(outside[idx_s]):+.6f} ({sol['n_iter']} it, res={sol['rel_resid']:.2e})")

            # Vertex-corrected Full BSE orbital moment for each vertex prescription!
            for v_name, dh_mat in vertex_deltas_ry.items():
                sol_v = solve_orbital_response_minres(
                    apply_full, rhs_d, D_d, mesh_xy,
                    subspace_delta=(X_sub, dh_mat),
                    rtol=float(args.minres_tol), max_iter=int(args.minres_maxiter),
                )
                dm_w = _dm_of_x(sol_v["x"])
                ent["vertex_corrected_full"][v_name] = {
                    "dm_window": dm_w,
                    "dm_total": dm_w + float(outside[idx_s]),
                    "n_iter": int(sol_v["n_iter"]),
                    "rel_resid": float(sol_v["rel_resid"]),
                    "converged": bool(sol_v["converged"]),
                }
                _say(f"  m_L [{nm:10s} full+{v_name}]: dm_tot={dm_w + float(outside[idx_s]):+.6f} "
                     f"({sol_v['n_iter']} it)")
            mom_out["sources"][nm] = ent
        mom_out["wall_s"] = time.time() - t0
        results["orbital_moments"] = mom_out

    # --- 7. Optional Mode-B vs Mode-A Sigma_c diagnostic ---
    if args.sigma_mnk and os.path.isfile(args.sigma_mnk) and jax.process_index() == 0:
        _say(f"Stage 7: Mode-B vs Mode-A Sigma_c diagnostic on {args.sigma_mnk}")
        results["sigma_mode_b"] = _analyze_mode_b_sigma(args.sigma_mnk)
        _say(f"  Mode-B check: {results['sigma_mode_b']}")

    results["wall_total_s"] = time.time() - t_all
    if jax.process_index() == 0:
        out_path = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as fh:
            json.dump(results, fh, indent=2)
        _say(f"Wrote {out_path} in {results['wall_total_s']:.1f} s")
    return 0


if __name__ == "__main__":
    run_main_and_finalize(main)
