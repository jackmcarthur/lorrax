"""Orbit-closed ISDF point-set descent in reduced site-symmetry coordinates.

Each orbit moves via one representative ``u_rep(t_o) = u_rep^0 + avec^-T B_o t_o`` with
orthonormal fixed-subspace basis ``B_o`` and exact integer image regeneration on the fine
invariant lattice: (1) orbit kinematics & validation, (2) pure-NumPy L-BFGS + 2-fold CV
diagonal metric + Strong/weak Wolfe line search, and (3) rank-0 collective RPC coordination.
"""
from __future__ import annotations

import sys
from typing import Callable, NamedTuple

import numpy as np

L_BFGS_MEMORY, _MAX_LS_EVALS, _MAX_LS_EVALS_FACE, _C1, _C2 = 20, 10, 16, 1e-4, 0.9
_CMD_DONE, _CMD_EVAL, _CMD_MET, _CMD_ITER, _CMD_ERR, _CMD_ITER_MET = 0, 1, 2, 3, 4, 5
_REASON_TABLE = ("rule", "tolerance", "zero projected gradient", "line search: no decrease", "no free coordinate", "cap")
_REASON_TO_CODE = {name: idx for idx, name in enumerate(_REASON_TABLE)}

def release_descent_caches() -> None:
    """No-op hook retained for ``centroid.refine_objective.release_refine_caches``."""

class TrialStepRejected(RuntimeError):
    """Recoverable conditioning/solve failure on a descent trial step (L-BFGS backs off)."""

class RefineResult(NamedTuple):
    rows: np.ndarray            # (N, 3) int64 on ``lattice``
    lattice: tuple[int, int, int]
    value_start: float
    value: float
    n_evals: int
    history: np.ndarray         # (n_iterates + 1,) J at start and every accepted iterate
    stop: str

def _refuse(name: str, got: str, want: str, why: str, fix: str):
    raise ValueError(f"GATE {name}: got: {got}; want: {want}; why: {why}; fix: {fix}")

def _rank_world(mesh) -> tuple[int, int]:
    if mesh is None and "jax" not in sys.modules and "common.collectives" not in sys.modules:
        return 0, 1
    from common.collectives import process_rank_world
    return process_rank_world()

def _hist_bucket(n: int) -> int:
    n_i = max(1, int(n))
    return 64 if n_i <= 64 else (1 << (n_i - 1).bit_length())


# ── 1. Orbit kinematics & lattice validation ────────────────────────────────────────────────────

def _has_duplicate_rows(rows: np.ndarray) -> bool:
    s = rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]
    return len(s) > 1 and not bool(np.all(np.any(s[1:] != s[:-1], axis=1)))

def reduced_basis(free_projector, avec) -> np.ndarray:
    """Orbit displacement bases ``E (n_orbit, 3, 3) float64``: ``du_rep = E[o] @ t_o`` (crystal from bohr)."""
    cell = np.asarray(avec, np.float64).T
    inv, projs = np.linalg.inv(cell), np.asarray(free_projector, np.float64)
    out = np.zeros((len(projs), 3, 3), np.float64)
    uniform = len(projs) > 1 and bool(np.all(projs == projs[0]))
    for o, p in enumerate(projs[:1] if uniform else projs):
        val, vec = np.linalg.eigh(0.5 * ((c := cell @ p @ inv) + c.T))
        keep = vec[:, val > 0.5]
        out[o, :, :keep.shape[1]] = inv @ keep
    if uniform:
        out[1:] = out[0]
    return out

def _orbit_setup(rows, lattice, Rinv, tau, avec, fine_lattice, multiplicity_precond: bool):
    """Precompute invariant-lattice orbit tables and reduced basis (18-tuple contract)."""
    from symmetry_maps import lattice_orbit_structure, require_invariant_lattice, rows_on_lattice

    fine = tuple(int(v) for v in fine_lattice)
    m, Rinv_arr, tau_arr = np.asarray(fine, np.int64), np.asarray(Rinv, np.int64), np.asarray(tau, np.float64)
    rows0 = rows_on_lattice(rows, lattice, fine)
    orbit_id, rep_index, stabilizer, projector = lattice_orbit_structure(rows0, fine, Rinv_arr, tau_arr)
    A, t = require_invariant_lattice(fine, Rinv_arr, tau_arr)
    u0 = rows0[rep_index] / m.astype(np.float64)
    imgs = (np.einsum("sab,ob->soa", A, rows0[rep_index]) + t[:, None, :]) % m
    op = np.argmax(np.all(imgs[:, orbit_id, :] == rows0[None], axis=-1), axis=0)
    A_op, t_op = np.ascontiguousarray(A[op], np.int64), np.ascontiguousarray(t[op], np.int64)
    Rinv_op, basis, sizes = np.ascontiguousarray(Rinv_arr[op], np.float64), reduced_basis(projector, avec), np.bincount(orbit_id)
    active = np.any(basis != 0.0, axis=1)
    if multiplicity_precond:
        basis = basis / np.sqrt(sizes.astype(np.float64))[:, None, None]
    basis_pinv = (np.zeros((0, 3, 3), np.float64) if len(basis) == 0
                  else np.broadcast_to(np.linalg.pinv(basis[0]), basis.shape).copy() if bool(np.all(basis == basis[0]))
                  else np.ascontiguousarray(np.linalg.pinv(basis), np.float64))
    return (fine, m, Rinv_arr, tau_arr, rows0, orbit_id, rep_index, stabilizer, A, t, u0,
            A_op, t_op, Rinv_op, basis, basis_pinv, active, sizes)

def _snap_and_check_orbit(x, active, u0, basis, fine, m, Rinv_arr, tau_arr, stabilizer, A_op, orbit_id, t_op):
    """Map reduced coordinates ``x`` to collision-free orbit-closed integer rows on ``fine``, or ``None``."""
    from symmetry_maps import snap_representatives_to_lattice

    t_full = np.zeros(active.shape, np.float64)
    t_full[active] = x
    try:
        reps = snap_representatives_to_lattice(u0 + np.einsum("oab,ob->oa", basis, t_full), fine, Rinv_arr, tau_arr, stabilizer=stabilizer)
    except ValueError:
        return None
    new = (np.einsum("iab,ib->ia", A_op, reps[orbit_id]) + t_op) % m
    return None if _has_duplicate_rows(new) else new

def _unwrapped_displacement(r_new, r_cur, x_prev, x_trial, active, basis, basis_pinv, rep_index, m_f64):
    dt = np.zeros(active.shape, np.float64)
    dt[active] = x_trial - x_prev
    du_cont, du_snap = np.einsum("oab,ob->oa", basis, dt), (r_new[rep_index] - r_cur[rep_index]) / m_f64[None, :]
    return np.einsum("oab,ob->oa", basis_pinv, du_snap + np.rint(du_cont - du_snap))[active]

def _finalize_result(out, fine, Rinv_arr, tau_arr, sizes, history: np.ndarray, n_evals: int,
                     reason: str, window: int, rel: float, max_iters: int, accept_cap: bool) -> RefineResult:
    from symmetry_maps import lattice_orbit_structure

    ended = ("rule", "tolerance", "zero projected gradient", "line search: no decrease", "no free coordinate")
    if reason == "cap" and accept_cap:
        reason, ended = "cap (kept: --refine auto)", ended + ("cap (kept: --refine auto)",)
    if reason not in ended:
        last = (history[-1 - window] - history[-1]) / history[-1 - window] if len(history) > window else float("nan")
        _refuse("refine_not_converged",
                f"{len(history) - 1} iterates, {int(n_evals)} evaluations ({reason}), "
                f"J {history[0]:.6e} -> {history[-1]:.6e}, relative decrease over the last {window} iterates {last:.3g}",
                f"a decrease below {rel:g} over {window} iterates within {max_iters} iterates",
                "the set was still moving downhill when the cap was reached",
                "raise --refine-iterations, or use --refine none (the selection is valid without the refinement)")
    if out is None:
        _refuse("refine_point_count", "an accepted iterate with coinciding rows", "distinct rows",
                "the set would lose points", "rerun the selection with another --seed, or use --refine none")
    if sorted(np.bincount(lattice_orbit_structure(out, fine, Rinv_arr, tau_arr)[0])) != sorted(sizes):
        _refuse("refine_point_count", "orbit sizes that differ from the selection's", f"{sorted(set(sizes))}",
                "an orbit changed its site symmetry under the move", "rerun with another --seed, or use --refine none")
    return RefineResult(out, fine, float(history[0]), float(history[-1]), int(n_evals), history, reason)

def _ops_in_descent_group(R_ops: np.ndarray, tau_ops: np.ndarray, Rinv_desc: np.ndarray, tau_desc: np.ndarray, *, tol: float = 1.0e-6) -> bool:
    """True iff every ``(R_ops[i], tau_ops[i])`` (``R = inv(Rinv)``) is in ``(Rinv_desc, tau_desc)``."""
    by_R: dict[bytes, list[np.ndarray]] = {}
    for Rm, tm in zip(np.rint(np.linalg.inv(np.asarray(Rinv_desc, np.float64))).astype(np.int64), np.mod(np.asarray(tau_desc, np.float64), 1.0)):
        by_R.setdefault(np.ascontiguousarray(Rm, np.int64).tobytes(), []).append(tm)
    R_q = np.asarray(R_ops, np.float64)
    R_q_int = np.rint(R_q).astype(np.int64)
    if np.any(np.abs(R_q - R_q_int) > 1.0e-6):
        return False
    return all((c := by_R.get(np.ascontiguousarray(Rm, np.int64).tobytes()))
               and any(float(np.max(np.abs((tm - td) - np.rint(tm - td)))) <= tol for td in c)
               for Rm, tm in zip(R_q_int, np.mod(np.asarray(tau_ops, np.float64), 1.0)))


# ── 2. Pure-NumPy L-BFGS, 2-fold CV diagonal metric & Wolfe line search ────────────────────────

def _fit_orbit_diagonal(S: np.ndarray, Y: np.ndarray, RHO: np.ndarray, m_hist: int, head: int, active: np.ndarray) -> np.ndarray | None:
    """Scale- and rotation-invariant 2-fold CV per-orbit diagonal inverse metric ``(nf,)`` or ``None``."""
    active_b = np.asarray(active, dtype=bool)
    movable = active_b[active_b.any(axis=1)]
    if int(m_hist) < 4 or len(movable) < 8:
        return None
    orbit, order = np.nonzero(movable)[0], np.arange(int(head) - int(m_hist), int(head)) % len(S)
    r = np.asarray(RHO, np.float64)[order]
    if not np.all(np.isfinite(r) & (r > 0.0)):
        return None
    mom = lambda X, s: np.bincount(orbit, weights=np.einsum("a,ai,ai->i", r[s::2], X[order[s::2]], X[order[s::2]]), minlength=len(movable))
    a, b, c, d = mom(S, 0), mom(Y, 0), mom(S, 1), mom(Y, 1)
    if not np.all(np.isfinite(tots := np.array([v.sum() for v in (a, b, c, d)], np.float64)) & (tots > np.finfo(float).tiny)):
        return None
    model = lambda u, v: 0.5 * (np.log(u + 0.05 * u.mean()) - np.log(v + 0.05 * v.mean()))
    def score(z, u, v):
        un, vn = u / u.sum(), v / v.sum()
        uz, vz = float(np.sum(un * z)), float(np.sum(vn * z))
        return np.array([uz - vz, float(np.sum(un * (z - uz) ** 2 + vn * (z - vz) ** 2))], np.float64)
    slope, curvature = 0.5 * (score(model(a, b), c, d) + score(model(c, d), a, b))
    if (not np.isfinite(slope)) or slope <= 0.2:
        return None
    z, power = model(a + c, b + d), min(1.0, (float(slope) - 0.2) / max(float(curvature), 1e-14))
    return np.ascontiguousarray(np.exp(np.clip(power * (z - z.mean()), -np.log(10.0), np.log(10.0)))[orbit], np.float64)

def _cubic_step_np(a: float, fa: float, ga: float, b: float, fb: float, gb: float, *, hermite: bool = False) -> float:
    lo, hi = (a, b) if a < b else (b, a)
    mid, span = 0.5 * (lo + hi), b - a
    if abs(span) <= 1e-30:
        return mid
    d1 = ga + gb - 3.0 * ((fb - fa) if hermite else (fa - fb)) / span
    d2 = (1.0 if span > 0.0 else -1.0) * float(np.sqrt(max(d1 * d1 - ga * gb, 0.0)))
    denom = (gb - ga) + 2.0 * d2
    if (not np.isfinite(denom)) or abs(denom) <= 1e-30:
        return mid
    step, margin = b - span * (gb + d2 - d1) / denom, (0.01 if hermite else 0.1) * (hi - lo)
    return mid if ((not np.isfinite(step)) or step < lo + margin or step > hi - margin) else float(step)

def _lbfgs_dir_np(g: np.ndarray, S: np.ndarray, Y: np.ndarray, RHO: np.ndarray, m_hist: int, head: int, diag: np.ndarray | None = None) -> np.ndarray:
    if m_hist == 0:
        return -g if diag is None else -(diag * g)
    mem, q, alphas = len(S), g.copy(), np.zeros(len(S), np.float64)
    for k in range(m_hist):
        idx = (head - 1 - k) % mem
        alphas[idx] = RHO[idx] * float(np.dot(S[idx], q))
        q -= alphas[idx] * Y[idx]
    last = (head - 1) % mem
    y_last = Y[last]
    yy, sy = float(np.dot(y_last, y_last if diag is None else diag * y_last)), float(np.dot(S[last], y_last))
    r = (sy / yy if (yy > 1e-30 and sy > 0.0) else 1.0) * (q if diag is None else diag * q)
    for k in range(m_hist):
        idx = (head - m_hist + k) % mem
        r += S[idx] * (alphas[idx] - RHO[idx] * float(np.dot(Y[idx], r)))
    return -r

def _wolfe_line_search(eval_raw, scale_fg, x: np.ndarray, d: np.ndarray, f_cur: float, j_cur: float,
                       dg0: float, rows_cur: np.ndarray, a0: float, *, max_ls: int, face: bool, warmup: bool):
    """Safeguarded Strong-Wolfe (FACE raw-J) or weak-Wolfe (legacy log-J) cubic line search."""
    a, prev, lo_pt, hi_pt, in_zoom, best = a0, (0.0, f_cur, dg0), None, None, False, None
    for ls in range(max_ls):
        x_t = x + a * d
        ok_t, j_t, gr_t, r_t = eval_raw(x_t)
        if ok_t:
            f_t, g_t = scale_fg(j_t, gr_t)
            dg_t, cand = float(np.dot(g_t, d)), (f_t, j_t, x_t, gr_t, g_t, r_t)
            if j_t < j_cur and (best is None or f_t < best[0]):
                best = cand
        else:
            f_t, dg_t, cand = f_cur + 10.0 * abs(f_cur) + 10.0, 0.0, None
        bad, curv_ok = (not ok_t) or (f_t > f_cur + _C1 * a * dg0), ((abs(dg_t) <= -_C2 * dg0) if face else (dg_t >= _C2 * dg0))
        if not in_zoom:
            if bad or (ls > 0 and f_t >= prev[1]):
                in_zoom, lo_pt, hi_pt = True, prev, (a, f_t, dg_t, ok_t)
            elif curv_ok:
                return cand
            elif face and dg_t >= 0.0:
                in_zoom, lo_pt, hi_pt = True, (a, f_t, dg_t), (*prev, True)
            else:
                prev, a = (a, f_t, dg_t), min(a + 4.0 * (a - prev[0]) if warmup else a * 4.0, 1e6)
                if a == prev[0]:
                    break
                continue
        elif bad or (f_t >= lo_pt[1]):
            hi_pt = (a, f_t, dg_t, ok_t)
        elif curv_ok:
            return cand
        else:
            if dg_t * (hi_pt[0] - lo_pt[0]) >= 0.0:
                hi_pt = (*lo_pt, True)
            lo_pt = (a, f_t, dg_t)
        lo, hi = lo_pt[0], hi_pt[0]
        if (ok_t and np.array_equal(r_t, rows_cur) and lo == 0.0) or abs(hi - lo) <= 1e-14 * max(1.0, abs(lo) + abs(hi)):
            break
        a = _cubic_step_np(*lo_pt, *hi_pt[:3], hermite=face) if hi_pt[3] else (0.5 * (lo + hi) if lo > 0.0 else 0.25 * hi)
    return best


# ── 3. Rank-0 collective RPC coordinator & public descent drivers ──────────────────────────────

def _dispatch_refine(method: str, kw: dict) -> RefineResult:
    obj = kw["objective"]
    obj_a = kw["phase_a_objective"] if kw["phase_a_objective"] is not None else getattr(obj, "phase_a", None)
    args = (kw["rows"], kw["lattice"], kw["Rinv"], kw["tau"], kw["avec"])
    base = {k: kw[k] for k in ("fine_lattice", "max_iters", "stop", "multiplicity_precond", "accept_cap", "met", "on_iter", "mesh")}
    if obj_a is not None and int(kw["max_iters"]) >= 8:
        return refine_points_two_phase(
            obj_a, obj, *args, phase_a_max_iters=kw["phase_a_max_iters"], phase_a_stop=kw["phase_a_stop"],
            method=method, on_phase_switch=kw["on_phase_switch"] or getattr(obj, "on_phase_switch", None), **base)
    is_face = (method == "balanced")
    return _refine_points_host_single(obj, *args, face=is_face, use_balanced_metric=is_face, warmup=False, **base)

def refine_points(objective: Callable, rows, lattice, Rinv, tau, avec, *, fine_lattice, max_iters: int,
                  stop: tuple[int, float], multiplicity_precond: bool = True, accept_cap: bool = False,
                  met: Callable | None = None, phase_a_objective: Callable | None = None,
                  phase_a_max_iters: int | None = None, phase_a_stop: tuple[int, float] | None = None,
                  on_phase_switch: Callable | None = None, on_iter: Callable | None = None, mesh=None) -> RefineResult:
    """Zero-SciPy two-loop L-BFGS on ``log(J)`` with weak-Wolfe line search and rank-0 coordination."""
    return _dispatch_refine("host", locals())

def refine_points_face(objective: Callable, rows, lattice, Rinv, tau, avec, *, fine_lattice, max_iters: int,
                       stop: tuple[int, float], multiplicity_precond: bool = True, accept_cap: bool = False,
                       met: Callable | None = None, phase_a_objective: Callable | None = None,
                       phase_a_max_iters: int | None = None, phase_a_stop: tuple[int, float] | None = None,
                       on_phase_switch: Callable | None = None, on_iter: Callable | None = None, mesh=None) -> RefineResult:
    """Zero-SciPy balanced Strong-Wolfe L-BFGS on raw ``J`` for FACE refinement with rank-0 coordination."""
    return _dispatch_refine("balanced", locals())

def refine_points_two_phase(
    objective_a: Callable, objective_b: Callable, rows, lattice, Rinv, tau, avec, *, fine_lattice,
    max_iters: int, stop: tuple[int, float], phase_a_max_iters: int | None = None,
    phase_a_stop: tuple[int, float] | None = None, method: str = "balanced", multiplicity_precond: bool = True,
    accept_cap: bool = False, met: Callable | None = None, on_phase_switch: Callable | None = None,
    on_iter: Callable | None = None, mesh=None,
) -> RefineResult:
    """Deterministic 2-phase continuation: Phase A warm-start -> fresh L-BFGS reset -> Phase B exact polish."""
    m_key = str(method).strip().lower()
    if m_key not in ("balanced", "face", "host"):
        _refuse("refine_options", f"method={method!r}", "'balanced', 'face', or 'host'",
                "unsupported descent method in refine_points_two_phase", "use method='balanced' (FACE) or method='host' (legacy log-J)")
    is_face, total_iters, window, rel = m_key != "host", int(max_iters), int(stop[0]), float(stop[1])
    run = lambda obj, r, lat, mi, st, ac, mt, oi, bm, wu: _refine_points_host_single(
        obj, r, lat, Rinv, tau, avec, fine_lattice=fine_lattice, max_iters=mi, stop=st,
        multiplicity_precond=multiplicity_precond, accept_cap=ac, met=mt, on_iter=oi,
        face=is_face, use_balanced_metric=bm, warmup=wu, mesh=mesh)
    if total_iters < 8:
        return run(objective_b, rows, lattice, total_iters, stop, accept_cap, met, on_iter, is_face, False)
    max_a = max(1, total_iters - (window + 2))
    a_iters = min(max(2, min(8, total_iters // 3)), max_a) if phase_a_max_iters is None else max(1, min(int(phase_a_max_iters), max_a))
    a_stop = (min(3, max(1, window)), max(0.08, 2.0 * rel)) if phase_a_stop is None else (int(phase_a_stop[0]), float(phase_a_stop[1]))
    res_a = run(objective_a, rows, lattice, a_iters, a_stop, True, None, None, False, is_face)
    if on_phase_switch is not None:
        on_phase_switch()
    b_iters = max(window + 2, total_iters - max(0, len(res_a.history) - 1))
    res_b = run(objective_b, res_a.rows, res_a.lattice, b_iters, stop, accept_cap, met, on_iter, is_face, False)
    return RefineResult(
        res_b.rows, res_b.lattice, res_b.value_start, res_b.value,
        int(res_a.n_evals) + int(res_b.n_evals), res_b.history, res_b.stop,
    )

def _refine_points_host_single(
    objective: Callable, rows, lattice, Rinv, tau, avec, *, fine_lattice, max_iters: int,
    stop: tuple[int, float], multiplicity_precond: bool = True, accept_cap: bool = False,
    met: Callable | None = None, on_iter: Callable | None = None, face: bool = False,
    use_balanced_metric: bool = False, warmup: bool = False, mesh=None,
) -> RefineResult:
    (fine, m, Rinv_arr, tau_arr, rows0, orbit_id, rep_index, stabilizer, _, _, u0,
     A_op, t_op, Rinv_op, basis, basis_pinv, active, sizes) = _orbit_setup(rows, lattice, Rinv, tau, avec, fine_lattice, multiplicity_precond)
    m_f64, window, rel, nf, n_pts = m.astype(np.float64), int(stop[0]), float(stop[1]), int(active.sum()), int(rows0.shape[0])
    max_ls, (rank, world) = (_MAX_LS_EVALS_FACE if face else _MAX_LS_EVALS), _rank_world(mesh)
    distributed, peers_aborted = int(world) > 1, [False]
    mpi_comm = None
    if distributed:
        from common.collectives import _host_mpi_comm, all_gather_processes, broadcast_from_process
        mpi_comm = _host_mpi_comm(int(world), int(rank))
        if _has_duplicate_rows(rows0):
            _refuse("refine_point_count", "an input set with coinciding rows", "distinct rows",
                    "the set would lose points", "rerun the selection with another --seed, or use --refine none")

    def _bcast(arr, dt=np.int64):
        arr_c = np.ascontiguousarray(arr, dtype=dt)
        if mpi_comm is not None:
            from mpi4py import MPI as _MPI
            buf = arr_c.copy()
            mpi_comm.Bcast([buf.view(np.uint8).reshape(-1), _MPI.BYTE], root=0)
            return buf
        return np.asarray(broadcast_from_process(arr_c, src_rank=0, mesh=mesh), dtype=dt)

    # Single fixed-shape (n_pts + 2, 3) int64 RPC packet coalescing header + float64
    # payload + integer point rows into ONE collective (and ONE compiled broadcast shape).
    _pkt_buf = np.zeros((n_pts + 2, 3), np.int64)

    def _send_pkt(op: int, ex: int = 0, aux0: int = 0, aux1: int = 0, rows_p: np.ndarray | None = None) -> np.ndarray:
        _pkt_buf[0, 0], _pkt_buf[0, 1], _pkt_buf[0, 2] = int(op), int(ex), int(aux0)
        _pkt_buf[1, 0], _pkt_buf[1, 1], _pkt_buf[1, 2] = int(aux1), 0, 0
        if rows_p is not None:
            _pkt_buf[2:] = rows_p
        return _bcast(_pkt_buf, np.int64)

    def _recv_pkt() -> np.ndarray:
        return _bcast(_pkt_buf, np.int64)

    def _f64_to_i64(val: float) -> int:
        return int(np.array([float(val)], dtype=np.float64).view(np.int64)[0])

    def _i64_to_f64(val: int) -> float:
        return float(np.array([int(val)], dtype=np.int64).view(np.float64)[0])

    def _gather(code: int) -> np.ndarray:
        if not distributed:
            return np.array([int(code)], np.int64)
        if mpi_comm is not None:
            from mpi4py import MPI as _MPI
            send_v = np.array([int(code)], dtype=np.int64)
            recv_v = np.empty(int(world), dtype=np.int64)
            mpi_comm.Allgather([send_v, _MPI.INT64_T], [recv_v, _MPI.INT64_T])
            return recv_v
        return np.asarray(all_gather_processes(np.array([int(code)], np.int64)), np.int64).reshape(-1)

    def _abort_bad(statuses: np.ndarray, code: int) -> int | None:
        if not np.any(statuses == code):
            return None
        peers_aborted[0] = True
        return int(np.flatnonzero(statuses == code)[0])

    def _raise_if_failed(statuses: np.ndarray, code: int, err_local: Exception | None, ctx: str) -> None:
        if (bad := _abort_bad(statuses, code)) is None:
            return
        if err_local is not None:
            raise err_local
        raise RuntimeError(f"refine_descent: rank {bad} {ctx}; see rank {bad} traceback")

    def _agree_cb(fn, *cb_args):
        err_local, out = None, None
        try:
            out = fn(*cb_args)
        except Exception as err:  # noqa: BLE001
            err_local = err
        _raise_if_failed(_gather(int(err_local is not None)), 1, err_local, "failed inside collective callback")
        return out

    def _agree_iter_and_met(it_idx: int, hist_copy: list[float], r_now: np.ndarray) -> bool:
        """Run ``on_iter`` and ``met`` with collective failure isolation.

        Invoked exclusively for ``_CMD_ITER_MET`` (emitted when rank 0 holds both
        callbacks): every rank MUST participate in both ``_agree_cb`` collectives
        using no-op fallbacks when a callback is rank-0-only so followers never
        skip ``on_iter`` and deadlock against rank 0.
        """
        _agree_cb(on_iter or (lambda *_a: None), it_idx, hist_copy, int(max_iters))
        return bool(_agree_cb(met or (lambda _r: None), r_now))

    def _eval_collective(trial_rows: np.ndarray, is_first: bool):
        status, val, g_red, err_local = 0, 0.0, np.zeros(nf), None
        try:
            value, grad = objective(trial_rows, fine)
        except TrialStepRejected as err:
            status, err_local = 1, err
        except Exception as err:  # noqa: BLE001
            status, err_local = 3, err
        else:
            g_rep = np.zeros(active.shape)
            np.add.at(g_rep, orbit_id, np.einsum("iba,ib->ia", Rinv_op, np.asarray(grad, np.float64)))
            val, g_red = float(value), np.einsum("oab,oa->ob", basis, g_rep)[active]
            if face and (not np.isfinite(val) or not np.isfinite(g_red).all()):
                status = 2
        statuses = _gather(status)
        _raise_if_failed(statuses, 3, err_local, "raised during collective objective evaluation")
        if (bad := _abort_bad(statuses, 2)) is not None:
            detail = (f"J {val}, finite gradient {bool(np.isfinite(g_red).all())}" if status == 2
                      else f"rank {bad} produced non-finite J or gradient")
            _refuse("refine_face_value", detail, "finite J and gradient",
                    "the line search cannot be evaluated", "check the face solve")
        if np.any(statuses == 1):
            if is_first:
                bad = _abort_bad(statuses, 1)
                raise ValueError(f"GATE refine_face_value: {err_local or f'rank {bad} rejected initial x0'}") from err_local
            return False, 0.0, np.zeros(nf)
        return True, val, g_red

    if distributed and int(rank) != 0:
        f_hist: list[float] = []
        while True:
            pkt = _recv_pkt()
            cmd, extra, aux0 = int(pkt[0, 0]), int(pkt[0, 1]), int(pkt[0, 2])
            if cmd == _CMD_EVAL:
                _eval_collective(pkt[2:].copy(), is_first=(extra != 0))
            elif cmd == _CMD_MET:
                _agree_cb(met or (lambda _r: None), pkt[2:].copy())
            elif cmd == _CMD_ITER:
                f_hist.append(_i64_to_f64(aux0))
                if extra != 0:
                    _agree_cb(on_iter or (lambda *_a: None), len(f_hist) - 1, f_hist.copy(), int(max_iters))
            elif cmd == _CMD_ITER_MET:
                f_hist.append(_i64_to_f64(aux0))
                _agree_iter_and_met(len(f_hist) - 1, f_hist.copy(), pkt[2:].copy())
            elif cmd == _CMD_DONE:
                n_ev_f, h_len = int(aux0), int(pkt[1, 0])
                r_fin = pkt[2:].copy()
                h_fin = _bcast(np.zeros(_hist_bucket(h_len), np.float64), np.float64)[:h_len].copy()
                return _finalize_result(r_fin, fine, Rinv_arr, tau_arr, sizes, h_fin, n_ev_f, _REASON_TABLE[extra], window, rel, max_iters, accept_cap)
            elif cmd == _CMD_ERR:
                raise RuntimeError("refine_descent: rank 0 aborted descent; see rank 0 traceback")
            else:
                raise RuntimeError(f"refine_descent follower received unknown command {cmd}")

    trial_cache: dict[bytes, tuple[float, np.ndarray]] = {}
    n_evals = 0

    def _emit_on_iter(j_val: float, hist_now: list[float], *, invoke: bool = True) -> None:
        if on_iter is not None:
            if distributed:
                _send_pkt(_CMD_ITER, int(invoke), _f64_to_i64(j_val))
            if invoke:
                _agree_cb(on_iter, len(hist_now) - 1, hist_now.copy(), int(max_iters))

    def _check_met(r_now: np.ndarray) -> bool:
        if met is None:
            return False
        if not distributed:
            return bool(met(r_now))
        r_sync = _send_pkt(_CMD_MET, rows_p=np.ascontiguousarray(r_now, np.int64))[2:].copy()
        return bool(_agree_cb(met, r_sync))

    def _emit_iter_and_check_met(j_val: float, hist_now: list[float], r_now: np.ndarray) -> bool:
        """Coalesce accepted-step ``on_iter`` + ``met`` into 1 broadcast + 1 status gather."""
        if on_iter is not None and met is not None:
            if distributed:
                r_sync = _send_pkt(
                    _CMD_ITER_MET, 1, _f64_to_i64(j_val),
                    rows_p=np.ascontiguousarray(r_now, np.int64),
                )[2:].copy()
                return _agree_iter_and_met(len(hist_now) - 1, hist_now.copy(), r_sync)
            on_iter(len(hist_now) - 1, hist_now.copy(), int(max_iters))
            return bool(met(r_now))
        _emit_on_iter(j_val, hist_now)
        return _check_met(r_now)

    def _eval_raw(x: np.ndarray):
        nonlocal n_evals
        trial = _snap_and_check_orbit(x, active, u0, basis, fine, m, Rinv_arr, tau_arr, stabilizer, A_op, orbit_id, t_op)
        if trial is None:
            return False, 0.0, np.zeros(nf), None
        trial_c = np.ascontiguousarray(trial, np.int64)
        if (key := trial_c.tobytes()) in trial_cache:
            return True, trial_cache[key][0], trial_cache[key][1].copy(), trial_c
        is_first = (n_evals == 0)
        if distributed:
            trial_sync = _send_pkt(_CMD_EVAL, int(is_first), rows_p=trial_c)[2:].copy()
        else:
            trial_sync = trial_c
        ok_ev, val, g_red = _eval_collective(trial_sync, is_first=is_first)
        if not ok_ev:
            n_evals += int(face)
            return False, 0.0, np.zeros(nf), None
        n_evals += 1
        if len(trial_cache) >= 8:
            trial_cache.pop(next(iter(trial_cache)))
        trial_cache[key] = (val, g_red)
        return True, val, g_red.copy(), trial_sync

    try:
        x = np.zeros(nf, np.float64)
        ok0, j_cur, g_raw, rows_cur = _eval_raw(x)
        if not ok0:
            _refuse("refine_point_count", "initial rows could not be snapped without collisions", "distinct orbit-closed rows on the fine lattice",
                    "the starting point set is invalid for descent", "rerun the selection with another --seed, or use --refine none")
        history_l = [j_cur]
        _emit_on_iter(j_cur, history_l, invoke=face)
        reason = "no free coordinate" if nf == 0 else "cap"
        if nf > 0:
            use_log = j_cur > 0.0 and not face
            def _scale_fg(jv: float, gv: np.ndarray) -> tuple[float, np.ndarray]:
                if not use_log:
                    return jv, gv
                return (float(np.log(jv)), gv / jv) if jv > 1e-300 else (-700.0, np.zeros_like(gv))
            f_cur, g_cur = _scale_fg(j_cur, g_raw)
            S = np.zeros((L_BFGS_MEMORY, nf), np.float64)
            Y = np.zeros((L_BFGS_MEMORY, nf), np.float64)
            RHO = np.zeros(L_BFGS_MEMORY, np.float64)
            m_hist, head, previous_step = 0, 0, None
            for _ in range(max_iters):
                if float(np.max(np.abs(g_raw))) <= 1e-14 * max(1.0, abs(j_cur)):
                    reason = "zero projected gradient"
                    break
                accepted = False
                for attempt in range(2):
                    diag = _fit_orbit_diagonal(S, Y, RHO, m_hist, head, active) if use_balanced_metric else None
                    d = _lbfgs_dir_np(g_cur, S, Y, RHO, m_hist, head, diag)
                    if not np.isfinite(dg0 := float(np.dot(g_cur, d))) or dg0 >= 0.0:
                        m_hist, d = 0, -g_cur
                        if not np.isfinite(dg0 := float(np.dot(g_cur, d))) or dg0 >= 0.0:
                            break
                    if face and m_hist == 0 and (d_norm := float(np.linalg.norm(d))) > 0.0:
                        prev_len = float(np.linalg.norm(previous_step)) if previous_step is not None else 1.0
                        d = d * ((1.0 if prev_len <= 0.0 else min(1.0, prev_len)) / d_norm)
                        dg0 = float(np.dot(g_cur, d))
                    a0 = min(1.0, 0.15 / max(float(np.max(np.abs(g_cur))), 1e-30)) if (m_hist == 0 and not face) else 1.0
                    best = _wolfe_line_search(_eval_raw, _scale_fg, x, d, f_cur, j_cur, dg0, rows_cur, a0, max_ls=max_ls, face=face, warmup=warmup)
                    if best is not None and best[1] < j_cur:
                        f_new, j_new, x_trial, gr_new, g_new, r_new = best
                        s_vec = x_trial - x if warmup else _unwrapped_displacement(r_new, rows_cur, x, x_trial, active, basis, basis_pinv, rep_index, m_f64)
                        x_new, previous_step, y_vec = (x_trial if warmup else x + s_vec), s_vec, g_new - g_cur
                        sy, ss, yy = float(np.dot(s_vec, y_vec)), float(np.dot(s_vec, s_vec)), float(np.dot(y_vec, y_vec))
                        if sy > 1e-12 * np.sqrt(max(ss * yy, 0.0)) and yy > 1e-30:
                            S[head], Y[head], RHO[head] = s_vec, y_vec, 1.0 / sy
                            head, m_hist = (head + 1) % L_BFGS_MEMORY, min(m_hist + 1, L_BFGS_MEMORY)
                        x, j_cur, f_cur, g_raw, g_cur, rows_cur = x_new, j_new, f_new, gr_new, g_new, r_new
                        history_l.append(j_cur)
                        accepted = True
                        break
                    if m_hist == 0 or attempt == 1:
                        break
                    m_hist = 0
                if not accepted:
                    reason = "line search: no decrease"
                    break
                if _emit_iter_and_check_met(j_cur, history_l, rows_cur):
                    reason = "tolerance"
                    break
                if len(history_l) > window and history_l[-1 - window] - history_l[-1] < rel * history_l[-1 - window]:
                    reason = "rule"
                    break
        if distributed:
            hist_pad = np.zeros(_hist_bucket(len(history_l)), np.float64)
            hist_pad[:len(history_l)] = history_l
            _send_pkt(
                _CMD_DONE, _REASON_TO_CODE[reason],
                aux0=int(n_evals), aux1=len(history_l),
                rows_p=np.ascontiguousarray(rows_cur, np.int64),
            )
            _bcast(hist_pad, np.float64)
            peers_aborted[0] = True
        return _finalize_result(rows_cur, fine, Rinv_arr, tau_arr, sizes, np.asarray(history_l), n_evals, reason, window, rel, max_iters, accept_cap)
    except BaseException:
        if distributed and not peers_aborted[0]:
            _send_pkt(_CMD_ERR)
        raise
