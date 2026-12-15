"""Host-only scalar pole fitting for the q -> 0 Coulomb head.

Pure NumPy/LAPACK (< 1 ms, 0 XLA compiles, zero JAX imports). Owns the
double-parallel complex sample grid, scalar Loewner/companion/Thiele pole
identification with causal guards, exact static + M_-1 residue pinning
(making on-shell Sigma_head and dSigma_head/domega match the 24-pt
Gauss-Legendre imaginary-axis quadrature to machine precision), and the
scalar-head provenance report.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

__all__ = [
    "DEFAULT_GUARDS",
    "PARTITION_SCHEDULES",
    "PUBLISHED_PARTITION_FRACTIONS",
    "SOLVE_MODES",
    "double_parallel_grid",
    "fit_head_samples",
    "fit_scalar_samples",
    "head_moment_report",
    "head_sample_grid",
    "leon_partition_fractions",
    "metal_origin_shift",
    "partition_fractions",
    "partition_omegas",
]

# ---------------------------------------------------------------------------
# Double-parallel complex sample grid
# ---------------------------------------------------------------------------

_VARPI_NEAR = {"Ha": 0.1, "Ry": 0.2}
_VARPI_FAR = {"Ha": 1.0, "Ry": 2.0}
_METAL_ORIGIN_SHIFT = {"Ha": 1.0e-5, "Ry": 2.0e-5}
_MATERIAL_CLASSES = ("insulator", "metal")
_ENERGY_UNITS = ("Ha", "Ry")
PARTITION_SCHEDULES = ("nested", "leon")

PUBLISHED_PARTITION_FRACTIONS = {
    1: (Fraction(0),),
    2: (Fraction(0), Fraction(1)),
    3: (Fraction(0), Fraction(1, 2), Fraction(1)),
    4: (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(1)),
    5: (Fraction(0), Fraction(1, 8), Fraction(1, 4), Fraction(1, 2),
        Fraction(1)),
    6: (Fraction(0), Fraction(1, 8), Fraction(1, 4), Fraction(1, 2),
        Fraction(3, 4), Fraction(1)),
    7: (Fraction(0), Fraction(1, 8), Fraction(1, 4), Fraction(3, 8),
        Fraction(1, 2), Fraction(3, 4), Fraction(1)),
}

_LADDER_FLOOR_OCTAVES = 3


def metal_origin_shift(origin_shift=None, energy_unit="Ha") -> float:
    """Metal near-line origin height ``z_1^1 = i * shift`` in ``energy_unit``."""
    return (_METAL_ORIGIN_SHIFT[energy_unit] if origin_shift is None
            else float(origin_shift))


def partition_fractions(n_p: int) -> tuple[Fraction, ...]:
    """Return the ``n_p`` nested real-axis partition fractions of ``omega_m``."""
    n = int(n_p)
    if n < 1:
        raise ValueError(
            f"GATE n_p_positive: n_p={n_p!r} is not a positive integer. "
            "FALSE case: int(n_p) >= 1.")
    if n == 1:
        return (Fraction(0),)

    pts = [Fraction(0), Fraction(1)]
    floor_width = Fraction(1, 2 ** _LADDER_FLOOR_OCTAVES)
    while len(pts) < n and (pts[1] - pts[0]) > floor_width:
        pts.insert(1, (pts[0] + pts[1]) / 2)
    while len(pts) < n:
        widths = [pts[i + 1] - pts[i] for i in range(1, len(pts) - 1)]
        if not widths:
            raise ValueError(
                f"GATE partition_exhausted: no interior interval left to "
                f"bisect at n_p={n} with a ladder floor of "
                f"2**-{_LADDER_FLOOR_OCTAVES}.")
        widest = max(widths)
        k = widths.index(widest) + 1
        pts.insert(k + 1, (pts[k] + pts[k + 1]) / 2)
    return tuple(pts)


def leon_partition_fractions(n_p: int) -> tuple[Fraction, ...]:
    """Return the Leon/Yambo qPPS partition fractions for one sampling line."""
    n = int(n_p)
    if n < 1:
        raise ValueError(
            f"GATE n_p_positive: n_p={n_p!r} is not a positive integer. "
            "FALSE case: int(n_p) >= 1.")
    if n == 1:
        return (Fraction(0),)
    if n == 2:
        return (Fraction(0), Fraction(1))
    if n == 3:
        return (Fraction(0), Fraction(1, 2), Fraction(1))

    level = (n - 1).bit_length() - 1
    base = 2 ** level
    remainder = (n - 1) % base
    pts = [Fraction(0)]
    if remainder > 0:
        pts.extend(Fraction(i - 1, 2 * base)
                   for i in range(2, 2 * remainder + 1))
        pts.extend(Fraction(i - 1 - remainder, base)
                   for i in range(2 * remainder + 1, n))
    else:
        pts.append(Fraction(1, 2 * base))
        pts.extend(Fraction(i - 2 - remainder, base)
                   for i in range(3, n))
    pts.append(Fraction(1))
    if len(pts) != n or tuple(pts) != tuple(sorted(set(pts))):
        raise AssertionError(
            "Leon qPPS construction did not produce n_p ordered, distinct "
            "fractions")
    return tuple(pts)


def partition_omegas(n_p, omega_m, *, alpha=1, schedule="nested") -> np.ndarray:
    """Return the ``n_p`` ascending real-axis sample energies ``(f**alpha)*omega_m``."""
    a = int(alpha)
    if a not in (1, 2):
        raise ValueError(
            f"GATE alpha_supported: alpha={alpha!r} is not a scheduled "
            "partition exponent. FALSE case: int(alpha) in (1, 2).")
    om = float(omega_m)
    if not (om > 0.0) or not np.isfinite(om):
        raise ValueError(
            f"GATE omega_m_positive: omega_m={omega_m!r} is not a finite "
            "positive energy.")
    mode = str(schedule).strip().lower()
    if mode not in PARTITION_SCHEDULES:
        raise ValueError(
            f"GATE partition_schedule_known: schedule={schedule!r} is not "
            f"one of {PARTITION_SCHEDULES}.")
    fracs = (partition_fractions(n_p) if mode == "nested"
             else leon_partition_fractions(n_p))
    return np.asarray([float(f) ** a * om for f in fracs], dtype=np.float64)


def double_parallel_grid(
    n_p,
    omega_m,
    *,
    material_class="insulator",
    alpha=1,
    schedule="nested",
    varpi_near=None,
    varpi_far=None,
    origin_shift=None,
    energy_unit="Ha",
) -> np.ndarray:
    """Return the ``(2*n_p,)`` complex128 double-parallel sample grid (near, then far)."""
    n = int(n_p)
    if n < 1:
        raise ValueError(
            f"GATE n_p_positive: n_p={n_p!r} is not a positive integer. "
            "FALSE case: int(n_p) >= 1.")
    if material_class not in _MATERIAL_CLASSES:
        raise ValueError(
            f"GATE material_class_known: material_class={material_class!r} "
            f"is not one of {_MATERIAL_CLASSES}.")
    if energy_unit not in _ENERGY_UNITS:
        raise ValueError(
            f"GATE energy_unit_known: energy_unit={energy_unit!r} is not "
            f"one of {_ENERGY_UNITS}.")

    vn = _VARPI_NEAR[energy_unit] if varpi_near is None else float(varpi_near)
    vf = _VARPI_FAR[energy_unit] if varpi_far is None else float(varpi_far)
    if not (0.0 < vn < vf):
        raise ValueError(
            f"GATE varpi_ordering: (varpi_near, varpi_far)=({vn!r}, {vf!r}) "
            "is not a strictly ordered pair of positive line heights.")

    shift = metal_origin_shift(origin_shift, energy_unit)
    if origin_shift is not None and material_class == "insulator":
        raise ValueError(
            f"GATE origin_shift_metal_only: origin_shift={origin_shift!r} "
            "was passed with material_class='insulator'.")
    if material_class == "metal" and not (0.0 < shift < vn):
        raise ValueError(
            f"GATE origin_shift_ordering: origin_shift={shift!r} is not "
            f"strictly inside (0, varpi_near={vn!r}) in {energy_unit}.")

    omegas = partition_omegas(n, omega_m, alpha=alpha, schedule=schedule)
    near = omegas + 1j * vn
    far = omegas + 1j * vf
    near[0] = 0.0 + 0.0j if material_class == "insulator" else 1j * shift
    grid = np.concatenate([near, far]).astype(np.complex128)

    x = grid * grid
    scale = float(np.max(np.abs(x))) if x.size else 1.0
    gaps = np.abs(x[:, None] - x[None, :]) + np.eye(x.size) * max(scale, 1.0)
    min_gap = float(np.min(gaps))
    if min_gap <= 1.0e-12 * max(scale, 1.0):
        raise ValueError(
            f"GATE distinct_squared_samples: the {x.size} sample points "
            f"collide in x = z**2 (min separation {min_gap:.3e} against "
            f"scale {scale:.3e}) for n_p={n}, omega_m={omega_m!r}, "
            f"alpha={alpha!r}, varpi=({vn!r}, {vf!r}).")
    return grid


def head_sample_grid(config, omega_m_ry: float, *, material_class: str) -> np.ndarray:
    """Build the configured scalar-head double-parallel frequency grid in Ry."""
    mpa = config.mpa
    if mpa.sampling_alpha is None:
        raise RuntimeError(
            "mpa_sampling_alpha is unresolved; infer the material class "
            "from WFN occupations before constructing a scalar head grid")
    return double_parallel_grid(
        int(mpa.n_poles),
        float(omega_m_ry),
        material_class=material_class,
        alpha=mpa.sampling_alpha,
        schedule=mpa.sampling_schedule,
        varpi_near=mpa.varpi_near_ry,
        varpi_far=mpa.varpi_far_ry,
        origin_shift=mpa.metal_origin_shift_ry,
        energy_unit="Ry",
    )


# ---------------------------------------------------------------------------
# Pure-NumPy host scalar pole fitter (Loewner / companion / Thiele) + guards
# ---------------------------------------------------------------------------

DEFAULT_GUARDS = {
    "reflection": True,
    "time_order": True,
    "prune_coincident": True,
    "prune_out_of_range": True,
    "prune_null": True,
    "coincident_tol": 1.0e-6,
    "range_factor_hi": 2.0,
    "range_factor_lo": 1.0e-10,
    "null_pole_floor": 1.0e-12,
    "width_ratio_max": 1.0,
}

_GUARD_KEYS = tuple(DEFAULT_GUARDS)
SOLVE_MODES = ("loewner", "companion", "thiele")


def _check_solve_mode(solve: str) -> None:
    if solve not in SOLVE_MODES:
        raise ValueError(
            f"GATE solve_mode_known: solve={solve!r} is not one of "
            f"{SOLVE_MODES}.")


def _resolve_guards(guards) -> dict:
    resolved = dict(DEFAULT_GUARDS)
    if guards is None:
        return resolved
    unknown = sorted(set(guards) - set(_GUARD_KEYS))
    if unknown:
        raise ValueError(
            f"GATE guard_keys_known: unknown guard key(s) {unknown}. "
            f"FALSE case: every key of ``guards`` is one of {_GUARD_KEYS}.")
    resolved.update(guards)
    return resolved


def _host_eigvals(M: np.ndarray) -> np.ndarray:
    n = M.shape[0]
    if not np.all(np.isfinite(M)):
        return np.full((n,), np.nan + 1j * np.nan, dtype=np.complex128)
    try:
        return np.linalg.eigvals(M).astype(np.complex128, copy=False)
    except np.linalg.LinAlgError:
        return np.full((n,), np.nan + 1j * np.nan, dtype=np.complex128)


def _host_svd(A: np.ndarray, *, compute_uv: bool = True):
    m, k = A.shape
    r = min(m, k)
    if not np.all(np.isfinite(A)):
        s_nan = np.full((r,), np.nan, dtype=np.float64)
        if not compute_uv:
            return s_nan
        return (
            np.full((m, r), np.nan + 1j * np.nan, dtype=np.complex128),
            s_nan,
            np.full((r, k), np.nan + 1j * np.nan, dtype=np.complex128),
        )
    try:
        return np.linalg.svd(A, full_matrices=False, compute_uv=compute_uv)
    except np.linalg.LinAlgError:
        s_nan = np.full((r,), np.nan, dtype=np.float64)
        if not compute_uv:
            return s_nan
        return (
            np.full((m, r), np.nan + 1j * np.nan, dtype=np.complex128),
            s_nan,
            np.full((r, k), np.nan + 1j * np.nan, dtype=np.complex128),
        )


def _host_solve(A: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(rhs))):
        return np.full(rhs.shape, np.nan + 1j * np.nan, dtype=np.complex128)
    try:
        return np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        return np.full(rhs.shape, np.nan + 1j * np.nan, dtype=np.complex128)


def _host_loewner_pencil(w: np.ndarray, x_hat: np.ndarray, n: int):
    lam, mu = x_hat[0:2 * n:2], x_hat[1:2 * n:2]
    f_l, f_r = w[0:2 * n:2], w[1:2 * n:2]
    gap = lam[:, None] - mu[None, :]
    gap = np.where(np.abs(gap) > 0.0, gap, 1.0)
    L = (f_l[:, None] - f_r[None, :]) / gap
    sL = (lam[:, None] * f_l[:, None] - mu[None, :] * f_r[None, :]) / gap
    return L, sL


def _host_companion_roots(c_coeffs: np.ndarray) -> np.ndarray:
    n = c_coeffs.shape[0]
    comp = np.zeros((n, n), dtype=np.complex128)
    if n > 1:
        comp[1:, :-1] = np.eye(n - 1, dtype=np.complex128)
    comp[:, -1] = -c_coeffs
    return _host_eigvals(comp)


def _host_cond2(A: np.ndarray):
    s = _host_svd(A, compute_uv=False)
    s_max, s_min = float(s[0]), float(s[-1])
    cond = (s_max / s_min) if s_min > 0.0 else (np.nan if np.isnan(s_min) else np.inf)
    return float(cond), s_max, s_min


def _host_backward_error(A: np.ndarray, rhs: np.ndarray, sol: np.ndarray) -> float:
    num = float(np.linalg.norm(A @ sol - rhs))
    den = float(np.linalg.norm(A) * np.linalg.norm(sol) + np.linalg.norm(rhs))
    return float(num / (den if den > 0.0 else 1.0))


def _host_residue_lstsq(x_hat, w, b_hat, valid, x_max, Omega, rcond):
    denom = x_hat[:, None] - b_hat[None, :]
    safe = np.where(np.abs(denom) > 0.0, denom, 1.0)
    M = np.where(valid[None, :], 1.0 / safe, 0.0 + 0.0j)
    u, s, vh = _host_svd(M, compute_uv=True)
    cutoff = float(rcond) * s[0]
    s_inv = np.where(s > cutoff, 1.0 / np.where(s > 0.0, s, 1.0), 0.0)
    a_hat = vh.conj().T @ (s_inv.astype(np.complex128) * (u.conj().T @ w))
    a_hat = np.where(valid, a_hat, 0.0 + 0.0j)
    a = a_hat * np.complex128(x_max)
    two_om = 2.0 * Omega
    two_om = np.where(np.abs(two_om) > 0.0, two_om, 1.0)
    return np.where(valid, a / two_om, 0.0 + 0.0j)


def _host_eval_pole_model(Omega, B, z, valid):
    b = np.where(valid, B, 0.0 + 0.0j)
    denom = z[:, None] ** 2 - Omega[None, :] ** 2
    safe = np.where(np.abs(denom) > 0.0, denom, 1.0)
    terms = np.where(
        np.abs(denom) > 0.0,
        (2.0 * Omega[None, :] * b[None, :]) / safe,
        0.0 + 0.0j,
    )
    return np.sum(terms, axis=-1)


def _loewner_roots(wc: np.ndarray, x_hat: np.ndarray, n: int, rcond: float):
    """Normalized Loewner pencil roots plus full/retained condition & backward error."""
    L, sL = _host_loewner_pencil(wc, x_hat, n)
    u, s, vh = _host_svd(L, compute_uv=True)
    s_max, s_min = float(s[0]), float(s[-1])
    retained = s > float(rcond) * s_max
    s_inv = np.where(retained, 1.0 / np.where(s > 0.0, s, 1.0), 0.0)
    L_pinv = vh.conj().T @ (s_inv.astype(np.complex128)[:, None] * u.conj().T)
    cond = (s_max / s_min) if s_min > 0.0 else (np.nan if np.isnan(s_min) else np.inf)
    rank_retained = int(np.sum(retained))
    retained_smin = float(np.min(np.where(retained, s, np.inf)))
    cond_retained = (s_max / retained_smin) if rank_retained > 0 else np.inf
    X = L_pinv @ sL
    b_hat = _host_eigvals(X)
    bwd = _host_backward_error(L, sL, X)
    return b_hat, cond, s_max, s_min, bwd, cond_retained, rank_retained


def _fit_scalar_host(wc, z, n, cfg, rcond, solve):
    """Pure host NumPy/LAPACK scalar pole fit — 0 XLA compiles, < 1 ms."""
    rcond = float(rcond)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        x = z * z
        x_max = float(np.max(np.abs(x)))
        if not (x_max > 0.0):
            x_max = 1.0
        x_hat = x / np.complex128(x_max)

        cond_retained = None
        rank_retained = None
        if solve == "loewner":
            (b_hat, cond, _, _, bwd, cond_retained, rank_retained) = _loewner_roots(
                wc, x_hat, n, rcond)
            cond_support = cond_denominator = cond
            bwd_support = bwd_denominator = bwd
        elif solve == "companion":
            wm = float(np.max(np.abs(x[:n])))
            if not (wm > 0.0):
                wm = 1.0
            y = x / np.complex128(wm)
            powers = np.arange(n)
            Y = y[:, None] ** powers[None, :]
            Y1, Y2 = Y[:n], Y[n:]
            w1, w2 = wc[:n], wc[n:]
            x1, x2 = x[:n], x[n:]
            M1 = -w1[:, None] * Y1
            M2 = -w2[:, None] * Y2
            v1 = w1 * (x1 ** n)
            v2 = w2 * (x2 ** n)
            eye = np.eye(n, dtype=np.complex128)
            Y1_inv = _host_solve(Y1, eye)
            transfer = Y2 @ Y1_inv
            denominator = transfer @ M1 - M2
            rhs = transfer @ v1 - v2
            b_vec = _host_solve(denominator, rhs)
            c_coeffs = b_vec / (np.complex128(wm) ** powers)
            b_hat = _host_companion_roots(c_coeffs) / np.complex128(x_max)
            cond_support, _, _ = _host_cond2(Y1)
            cond_denominator, _, _ = _host_cond2(denominator)
            bwd_support = _host_backward_error(Y1, eye, Y1_inv)
            bwd_denominator = _host_backward_error(denominator, rhs, b_vec)
            cond = float(np.maximum(cond_support, cond_denominator))
            bwd = float(np.maximum(bwd_support, bwd_denominator))
        else:
            c = wc.copy()
            d_m1 = np.zeros((n + 1,), dtype=np.complex128)
            d_m1[0] = 1.0
            d_m2 = d_m1.copy()
            d = d_m1.copy()
            for i in range(1, 2 * n):
                c_prev = c.copy()
                c[i:] = (c_prev[i - 1] - c_prev[i:]) / ((x[i:] - x[i - 1]) * c_prev[i:])
                ci = c[i]
                d = d_m1 - x[i - 1] * ci * d_m2
                d[1:] = d[1:] + ci * d_m2[:-1]
                d_m2, d_m1 = d_m1, d
            b_hat = _host_companion_roots(d[:n] / d[n]) / np.complex128(x_max)
            L, _ = _host_loewner_pencil(wc, x_hat, n)
            cond, _, _ = _host_cond2(L)
            cond_support = cond_denominator = cond
            bwd = bwd_support = bwd_denominator = 0.0

        b_hat_raw = b_hat.copy()
        scale = float(np.sqrt(x_max))
        Omega_raw = np.sqrt(b_hat * np.complex128(x_max))
        valid_all = np.ones((n,), dtype=bool)
        if solve == "thiele":
            B_raw = _host_residue_lstsq(
                x_hat, wc, b_hat, valid_all, x_max, Omega_raw, rcond)
            raw_model = _host_eval_pole_model(Omega_raw, B_raw, z, valid_all)
            raw_num = float(np.linalg.norm(raw_model - wc))
            raw_den = float(np.linalg.norm(raw_model) + np.linalg.norm(wc))
            bwd = float(raw_num / (raw_den if raw_den > 0.0 else 1.0))
            bwd_support = bwd_denominator = bwd

        fired_reflection = np.zeros((n,), dtype=bool)
        fired_time_order = np.zeros((n,), dtype=bool)
        if cfg["reflection"]:
            fired_reflection = np.real(b_hat) < 0.0
            b_hat = np.where(fired_reflection, -np.conj(b_hat), b_hat)
        if cfg["time_order"]:
            fired_time_order = np.imag(b_hat) > 0.0
            b_hat = np.where(fired_time_order, np.conj(b_hat), b_hat)

        Omega = np.sqrt(b_hat * np.complex128(x_max))
        order = np.lexsort((np.imag(Omega), np.real(Omega)))
        Omega = Omega[order]
        b_hat = b_hat[order]
        fired_reflection = fired_reflection[order]
        fired_time_order = fired_time_order[order]

        valid = np.ones((n,), dtype=bool)
        fired_null = np.zeros((n,), dtype=bool)
        fired_coincident = np.zeros((n,), dtype=bool)
        fired_range = np.zeros((n,), dtype=bool)
        if cfg["prune_null"]:
            fired_null = (np.abs(b_hat) < cfg["null_pole_floor"]) & valid
            valid = valid & ~fired_null
        if cfg["prune_coincident"]:
            dist = np.abs(Omega[:, None] - Omega[None, :])
            earlier = np.tri(n, n, k=-1, dtype=bool)
            close = (dist <= cfg["coincident_tol"] * scale) & earlier & valid[None, :]
            fired_coincident = np.any(close, axis=1) & valid
            valid = valid & ~fired_coincident
        if cfg["prune_out_of_range"]:
            lo = cfg["range_factor_lo"] * scale
            hi = cfg["range_factor_hi"] * scale
            bad = (
                (np.real(Omega) <= 0.0)
                | (np.abs(Omega) < lo)
                | (np.real(Omega) > hi)
                | (np.abs(np.imag(Omega)) > cfg["width_ratio_max"] * np.real(Omega))
                | ~np.isfinite(np.abs(Omega))
            )
            fired_range = bad & valid
            valid = valid & ~fired_range

        any_correction = bool(
            np.any(fired_reflection) or np.any(fired_time_order)
            or np.any(fired_coincident) or np.any(fired_range)
            or np.any(fired_null)
        )
        solve_b_hat = b_hat if any_correction else b_hat_raw
        solve_Omega = Omega if any_correction else Omega_raw
        solve_valid = valid if any_correction else valid_all
        B_solve = _host_residue_lstsq(
            x_hat, wc, solve_b_hat, solve_valid, x_max, solve_Omega, rcond)
        B = B_solve if any_correction else B_solve[order]
        B = np.where(valid, B, 0.0 + 0.0j)
        model = _host_eval_pole_model(Omega, B, z, valid)
        resid = np.abs(model - wc)

    if not np.any(valid):
        raise ValueError("scalar head fit rejected every pole")
    fitted = {
        "Omega_p": np.asarray(Omega, dtype=np.complex128)[valid],
        "B_p": np.asarray(B, dtype=np.complex128)[valid],
        "condition": float(cond),
        "condition_support": float(cond_support),
        "condition_denominator": float(cond_denominator),
        "backward_error": float(bwd),
        "backward_error_support": float(bwd_support),
        "backward_error_denominator": float(bwd_denominator),
        "max_abs_residual": float(np.max(resid)),
        "n_valid": int(np.sum(valid)),
        "solve": solve,
        "affine": solve == "loewner",
        "eig": "lapack",
        "rcond": float(rcond),
    }
    if solve == "loewner":
        fitted.update(
            condition_retained=float(cond_retained),
            rank_retained=int(rank_retained))
    return fitted


def fit_scalar_samples(
    Wc, z_samples, n_p, *, guards=None, rcond=1.0e-13, solve="loewner",
):
    """Fit one scalar ``Wc(z)`` sample vector on the host (NumPy/LAPACK)."""
    n = int(n_p)
    if n < 1:
        raise ValueError(
            f"GATE n_p_positive: n_p={n_p!r} is not a positive integer. "
            "FALSE case: int(n_p) >= 1.")
    z = np.asarray(z_samples, dtype=np.complex128)
    wc = np.asarray(Wc, dtype=np.complex128)
    if z.shape != (2 * n,) or wc.shape != z.shape:
        raise ValueError(
            "scalar head fit requires Wc and z with shape (2*n_p,); "
            f"got Wc={wc.shape}, z={z.shape}, n_p={n}")
    cfg = _resolve_guards(guards)
    _check_solve_mode(solve)
    return _fit_scalar_host(wc, z, n, cfg, rcond, solve)


# ---------------------------------------------------------------------------
# Static + M_-1 pinning & scalar-head record builder
# ---------------------------------------------------------------------------

def _pin_static_head_sample(wc, z, fitted, *, moment_m1=None, rcond=1.0e-13):
    """Refit scalar-head residues with the static sample and ``M_1`` exact.

    On shell, ``Sigma_nk(E_nk) = (1/2 - f_nk) W^c(0) / (Omega N_k)`` and
    ``dSigma_nk/domega = -M_1 / (Omega N_k)`` where ``M_1 = sum_p B_p / Omega_p^2``.
    Pinning both constraints keeps on-shell values and Z exact against the
    24-pt Gauss-Legendre imaginary-axis quadrature while preserving smooth
    off-shell and metallic Drude behavior.
    """
    wc = np.asarray(wc, dtype=np.complex128)
    z = np.asarray(z, dtype=np.complex128)
    omega = np.asarray(fitted["Omega_p"], dtype=np.complex128)
    residues = np.asarray(fitted["B_p"], dtype=np.complex128)
    matrix = 2.0 * omega[None, :] / (z[:, None] ** 2 - omega[None, :] ** 2)
    s = int(np.argmin(np.abs(z)))
    before = float(np.abs(matrix[s] @ residues - wc[s]))
    out = dict(fitted)
    out["moment_m1_unpinned"] = complex(np.sum(residues / omega ** 2))
    row = matrix[s]
    norm2 = float(np.real(np.vdot(row, row)))
    if omega.size == 0 or norm2 == 0.0:
        raise ValueError("scalar-head static pin: no fitted pole reaches the "
                         "static sample")
    if moment_m1 is not None and omega.size == 1:
        roots = np.roots([2.0 * moment_m1, wc[s], 0.0, -wc[s] * z[s] ** 2])
        roots = roots[roots.real > 0.0]
        if roots.size == 0:
            raise ValueError(
                "scalar-head moment pin: no positive pole carries "
                f"W^c(z_s)={complex(wc[s])!r} with M_1={complex(moment_m1)!r}")
        omega = roots[[int(np.argmin(np.abs(roots - omega[0])))]]
        matrix = 2.0 * omega[None, :] / (z[:, None] ** 2 - omega[None, :] ** 2)
        base, null = moment_m1 * omega ** 2, np.zeros((1, 0), np.complex128)
    elif moment_m1 is not None:
        constraints = np.stack([row, 1.0 / omega ** 2])
        target = np.asarray([wc[s], moment_m1], dtype=np.complex128)
        base = np.linalg.lstsq(constraints, target, rcond=None)[0]
        _, _, vh = np.linalg.svd(constraints)
        null = np.conj(vh[2:].T)
    else:
        base = np.conj(row) * wc[s] / norm2
        _, _, vh = np.linalg.svd(row[None, :])
        null = np.conj(vh[1:].T)
    rest = np.delete(np.arange(z.size), s)
    if null.shape[1]:
        y, *_ = np.linalg.lstsq(matrix[rest] @ null,
                                wc[rest] - matrix[rest] @ base, rcond=rcond)
        residues = base + null @ y
    else:
        residues = base
    out["Omega_p"] = omega
    out["B_p"] = residues
    out["max_abs_residual"] = float(np.max(np.abs(matrix @ residues - wc)))
    out["static_pin_z"] = complex(z[s])
    out["static_pin_residual_before"] = before
    return out


def fit_head_samples(
    head_samples, z, n_p, *, model, solve, occupation_state=None, moment_m1=None,
):
    """Fit scalar ``W^c_head`` in Ry on the host with static + ``M_1`` pinning."""
    wc = np.asarray([
        complex(sample.wcoul0) - complex(sample.vc0)
        for sample in head_samples
    ], dtype=np.complex128)
    fitted = fit_scalar_samples(wc, z, n_p, solve=solve)
    fitted = _pin_static_head_sample(wc, z, fitted, moment_m1=moment_m1)
    provenance = {
        "solve_mode": fitted["solve"],
        "solve_affine": fitted["affine"],
        "solve_rcond": fitted["rcond"],
        "eig_mode": fitted["eig"],
        "n_valid": fitted["n_valid"],
        "condition_max_allowed": 1.0 / fitted["rcond"],
        "backward_error_max_allowed": float(
            np.sqrt(np.finfo(np.float64).eps)),
        "static_pin_z": complex(fitted["static_pin_z"]),
        "static_pin_residual_before": float(
            fitted["static_pin_residual_before"]),
        "moment_m1_unpinned": complex(fitted["moment_m1_unpinned"]),
    }
    if moment_m1 is not None:
        from gw.qsgw_head import HEAD_QUADRATURE_ORDER, HEAD_QUADRATURE_SCALE_RY
        provenance.update(
            moment_m1=complex(moment_m1),
            moment_rule=(f"gauss_legendre_t order={HEAD_QUADRATURE_ORDER} "
                         f"xi0={HEAD_QUADRATURE_SCALE_RY!r} Ry"))
    if fitted["solve"] == "loewner":
        provenance.update(
            condition_scope="retained_loewner",
            condition_full=("inf" if np.isposinf(fitted["condition"])
                            else fitted["condition"]),
            condition_retained=fitted["condition_retained"],
            rank_retained=fitted["rank_retained"])
    condition = fitted.get("condition_retained", fitted["condition"])
    if not all(np.all(np.isfinite(value)) for value in
               (wc, z, fitted["Omega_p"], fitted["B_p"], condition,
                fitted["backward_error"], fitted["max_abs_residual"])):
        raise ValueError("scalar-head pole fit is nonfinite")
    if (condition > provenance.get("condition_max_allowed", np.inf)
            or fitted["backward_error"] > provenance.get("backward_error_max_allowed", np.inf)):
        raise ValueError("scalar-head pole fit exceeds its condition/backward-error gate")
    return dict(
        sample_z=np.asarray(z),
        sample_Wc=wc,
        Omega_p=fitted["Omega_p"],
        B_p=fitted["B_p"],
        model=model,
        diagnostics=dict(
            fit_condition=condition,
            fit_backward_error=fitted["backward_error"],
            fit_max_abs_residual=fitted["max_abs_residual"]),
        provenance=provenance,
        occupation_stamps=(None if occupation_state is None else dict(
            occ_hash=occupation_state.occ_hash, mu_ry=occupation_state.mu_ry)),
    )


def head_moment_report(head) -> str:
    """One line: the fit's own ``M_1`` and the pinned quadrature ``M_1`` (Ry^-1 bohr^3)."""
    prov = head["provenance"]
    if "moment_m1" not in prov:
        return ("  scalar head M_1: not pinned (no imaginary-axis rule on this head); "
                f"fit M_1 = {complex(prov.get('moment_m1_unpinned', 0.0)).real:.9g}")
    m1, fit = complex(prov["moment_m1"]), complex(prov["moment_m1_unpinned"])
    return (f"  scalar head M_1 = sum B/Omega^2: quadrature {m1.real:.9g}, unpinned fit "
            f"{fit.real:.9g} (rel {abs(fit - m1) / max(abs(m1), 1.0e-300):.3e}); "
            f"{prov['moment_rule']}")
