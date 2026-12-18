"""Consolidated LORRAX test suite: ``tests/unit/test_unit_bse_sp_davidson.py``.

Covers: test_bse_sp_davidson_cpu, test_bse_sp_davidson_unpaired_cpu, test_bse_full_oracle_cpu, test_davidson_capacity.
"""
# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401


# ==========================================================================
# Source: tests/test_bse_sp_davidson_cpu.py
# ==========================================================================
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

from lxkit import device_put_process_local  # noqa: E402
from solvers import bse_sp_davidson as spd  # noqa: E402
from tests import bse_full_oracle as orc  # noqa: E402

N = 240
WINDOW = (4, 4, N // 16)
RY_EV = 13.6056980659
ROOT_TOL_EV = 1e-10          # the brief's bar on every root against the oracle
N_EIG, MARGIN = 6, 4
TOL = 1e-9                   # residual stop, Ry: the eigenvalue error is second order in it


def _mesh(side):
    if jax.device_count() < side * side:
        pytest.skip("four host devices required (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(jax.devices()[:side * side]).reshape(side, side), ("x", "y"))


def _pair(data, X, s):
    """``A X + s B conj(X)`` per row on the solver's layout; ``data = (A, B, ...)`` replicated."""
    flat = X.reshape(X.shape[0], -1)
    return (flat @ data[0].T + s[:, None] * (jnp.conj(flat) @ data[1].T)).reshape(X.shape)


def _start(n_block, seed=0, diag=None):
    """Host start block (n_block, N): unit vectors at the lowest diagonal entries when ``diag`` is
    given (the BSE route's kind of start), complex Gaussians otherwise."""
    rng = np.random.default_rng(seed)
    X0 = rng.standard_normal((n_block, N)) + 1j * rng.standard_normal((n_block, N))
    if diag is not None:
        low = np.argsort(diag)[:n_block - 2]
        X0[:n_block - 2] = 0.0
        X0[np.arange(n_block - 2), low] = 1.0
    return X0


def _solve(A, B, mesh, *, n_eig=N_EIG, margin=MARGIN, precond=False, X0=None, pair=_pair, **kw):
    """One solve on ``mesh`` (None: an unsharded start block).  Returns ``omega``, host ``X``, ``Y``
    as (N, n_block) columns, and ``info``."""
    n_block = n_eig + margin
    diag = np.real(np.diag(A))
    X0 = _start(n_block, diag=diag if precond else None) if X0 is None else X0
    X0 = X0.reshape((n_block,) + WINDOW)
    if mesh is None:
        put = jnp.asarray
        Ad, Bd, Dd, X0d = put(A), put(B), put(diag.reshape(WINDOW)), put(X0)
    else:
        rep = NamedSharding(mesh, P())
        Ad, Bd = device_put_process_local(A, rep), device_put_process_local(B, rep)
        Dd = device_put_process_local(diag.reshape(WINDOW), NamedSharding(mesh, P("x", "y", None)))
        X0d = device_put_process_local(X0, NamedSharding(mesh, P(None, "x", "y", None)))
    divide = spd.sp_diagonal_precond(epsilon_shift=1e-3)
    kw.setdefault("tol", TOL)
    kw.setdefault("max_iter", 400)
    kw.setdefault("verbose", False)
    omega, X, Y, info = spd.sp_davidson(
        pair, X0d, data=(Ad, Bd, Dd), n_converge=n_eig,
        precondition=(lambda d, RX, RY, om: divide(d[2], RX, RY, om)) if precond else None, **kw)
    if mesh is not None:
        assert isinstance(X.sharding, NamedSharding) and tuple(X.sharding.spec) == (None, "x", "y", None)
        assert tuple(Y.sharding.spec) == (None, "x", "y", None)
    return omega, np.asarray(X).reshape(n_block, N).T, np.asarray(Y).reshape(n_block, N).T, info


@pytest.fixture(scope="module")
def pencils():
    """The oracle's five pencils at N = 240, with their reference roots."""
    made = [orc.dominant_pencil(n=N), orc.near_singular_pencil(n=N, eps=1e-4),
            orc.degenerate_pencil(n_groups=N // 4, mult=4), orc.clustered_pencil(n_clusters=N // 4, size=4),
            orc.indefinite_pencil(n=N)]
    out = {}
    for p in made:
        orc.assert_bse_structure(p["A"], p["B"], tol=1e-13)
        p["ref"] = orc.reference_roots(p["A"], p["B"])
        out[p["name"]] = p
    return out


def _check_pairs(p, omega, X, Y, info, *, n_eig=N_EIG, first=0):
    """Roots, normalisation, residuals and multiplet eigenspaces of roots ``[first, first + n_eig)``."""
    A, B, ref = p["A"], p["B"], p["ref"]
    sel = slice(first, first + n_eig)
    om = np.real(np.asarray(omega)[sel])
    err_ev = np.max(np.abs(om - ref["omega"][:n_eig])) * RY_EV
    assert err_ev <= ROOT_TOL_EV, (p["name"], err_ev)
    Xs, Ys = X[:, sel], Y[:, sel]
    gram = np.max(np.abs(orc.sigma_gram(Xs, Ys) - np.eye(n_eig)))
    assert gram <= 1e-10, (p["name"], gram)
    resid = np.max(orc.eigpair_residuals(A, B, om, Xs, Ys))
    assert resid <= 1e-7, (p["name"], resid)            # the stop is 1e-9 Ry on ||H z - omega z|| / ||z||
    for g in orc.degenerate_groups(om, rtol=1e-5):
        whole = [h for h in orc.degenerate_groups(ref["omega"], rtol=1e-5) if h[0] == g[0]][0]
        if len(whole) != len(g):
            continue                                     # a multiplet cut by n_eig: a partial eigenspace
        d = orc.sigma_projector_distance(Xs[:, g], Ys[:, g], ref["X"][:, g], ref["Y"][:, g])
        assert d <= 1e-5, (p["name"], g, d)
    return err_ev, gram, resid


# ---------------------------------------------------------------------------
# 1. definite pencils against the oracle, one device and the 2x2 mesh
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("side", (1, 2))
@pytest.mark.parametrize("name", ("dominant", "near_singular", "degenerate", "clustered"))
def test_definite_pencils_match_the_oracle(pencils, name, side):
    p = pencils[name]
    omega, X, Y, info = _solve(p["A"], p["B"], _mesh(side), precond=(name == "dominant"), capacity=N)
    assert info["status"] == spd.CONVERGED, info["status_name"]
    assert omega.dtype == np.float64 and np.all(np.diff(omega[:N_EIG]) >= 0)
    err_ev, gram, resid = _check_pairs(p, omega, X, Y, info)
    assert info["n_unstable"] == 0 and info["indefinite_at"] is None
    assert info["lam_min"] >= p["k_min"] * (1 - 1e-9) and info["sigma_err"] <= 1e-10
    assert info["metric_asym"] <= 1e-12 and info["orth_err"] <= 1e-10
    if name in ("degenerate", "clustered"):
        # the lowest multiplet (4 roots) is returned whole: the block holds a cut one in its margin
        assert np.max(np.abs(omega[:4] - omega[0])) <= (1e-10 if name == "degenerate" else 1e-6)
    print(f"MEASURED {name} {side}x{side}: max|omega - oracle| = {err_ev:.2e} eV, Sigma Gram {gram:.1e}, "
          f"residual {resid:.1e}, {info['iterations']} iterations, {info['pair_calls']} pair calls "
          f"({info['pair_calls_per_root']:.1f} per root), {info['restarts']} restarts, "
          f"lam_min {info['lam_min']:.6e} (K: {p['k_min']:.6e})", flush=True)


def test_unsharded_start_block_takes_the_one_device_plan(pencils):
    p = pencils["dominant"]
    om_plain, X, Y, info = _solve(p["A"], p["B"], None, precond=True)
    om_mesh, *_ = _solve(p["A"], p["B"], _mesh(1), precond=True)
    assert info["status"] == spd.CONVERGED
    _check_pairs(p, om_plain, X, Y, info)
    assert np.max(np.abs(om_plain - om_mesh)[:N_EIG]) <= 1e-10


# ---------------------------------------------------------------------------
# 2. soft modes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k_min", (1e-6, 1e-9, 1e-11))
def test_soft_mode_and_stability_margin(k_min):
    p = orc.near_singular_pencil(n=N, eps=k_min)
    omega, X, Y, info = _solve(p["A"], p["B"], _mesh(2), capacity=N)
    assert info["status"] == spd.CONVERGED
    # The reference is the oracle's Cholesky solve of the SAME matrices.  The generator's analytic
    # value is printed beside it: omega^2 is what the matrix entries determine, so the soft root of
    # the stored matrices sits within eps |A| / (2 omega_1) of it (5e-10 eV at lam_min = 1e-9 Ry),
    # for the dense oracle exactly as for this solver.
    ref = orc.reference_roots(p["A"], p["B"], pd_rtol=1e-14)
    err = np.abs(omega[:N_EIG] - ref["omega"][:N_EIG]) * RY_EV
    gen = np.abs(omega[0] - p["omega_exact"][0]) * RY_EV
    ora = np.abs(ref["omega"][0] - p["omega_exact"][0]) * RY_EV
    y2 = float(np.sum(np.abs(Y[:, 0]) ** 2))
    print(f"MEASURED soft mode lam_min(K) = {k_min:g} Ry: omega_1 = {omega[0]:.6e} Ry, |Y_1|^2 = {y2:.3e}; "
          f"against the dense oracle: soft root {err[0]:.2e} eV, roots above {err[1:].max():.2e} eV; against the "
          f"generator's analytic soft root: {gen:.2e} eV (the dense oracle: {ora:.2e} eV); reported lam_min "
          f"{info['lam_min']:.6e} Ry, Sigma error {info['sigma_err']:.1e}", flush=True)
    assert np.max(err) <= ROOT_TOL_EV, err
    assert gen <= 10 * ora + ROOT_TOL_EV                                # no worse than the oracle itself
    assert abs(info["lam_min"] - k_min) <= 1e-4 * k_min + 1e-15       # the margin, with no extra pair call
    assert info["lam_min"] > info["pd_floor"] and info["indefinite_at"] is None
    assert info["sigma_err"] <= 1e-9 and y2 > 10.0


# ---------------------------------------------------------------------------
# 3. K not positive definite
# ---------------------------------------------------------------------------

def test_indefinite_refuses_by_default_with_the_measured_margin(pencils):
    p = pencils["indefinite"]
    with pytest.raises(ValueError, match="GATE sp_davidson_definite") as exc:
        _solve(p["A"], p["B"], _mesh(2), capacity=N,
               refusal_notes={"definite": "CALLER NOTE: energies are in Ry."})
    msg = str(exc.value)
    import re
    lam = float(re.search(r"lam_min = (-?[0-9.]+e[+-]\d+)", msg).group(1))
    assert p["k_min"] * (1 + 1e-6) <= lam <= 0.0          # a certificate: lam_min(K) <= lam_min(M_r) <= 0
    assert "CALLER NOTE: energies are in Ry." in msg                  # the caller's note is appended
    # red twin: a positive definite K does not refuse under the same default (test 1 ran those)
    assert pencils["dominant"]["definite"] and pencils["indefinite"]["k_min"] < 0


@pytest.mark.parametrize("side", (1, 2))
def test_indefinite_continued_solve_returns_the_imaginary_root(pencils, side):
    p = pencils["indefinite"]
    omega, X, Y, info = _solve(p["A"], p["B"], _mesh(side), capacity=N, on_indefinite="continue")
    assert info["status"] == spd.CONVERGED and info["n_unstable"] == 1 and info["n_negative"] == 0
    assert info["indefinite_at"] is not None and info["general_solve"] == 0
    assert np.iscomplexobj(omega)
    gamma = p["imag_exact"][0]
    err_im = abs(omega[0].imag - gamma)
    print(f"MEASURED indefinite {side}x{side}: unstable root {omega[0]:.10f} Ry (exact i {gamma:.10f}), "
          f"error {err_im * RY_EV:.2e} eV, lam_min {info['lam_min']:.6e} (K: {p['k_min']:.6e}), found at "
          f"iteration {info['indefinite_at']}, {info['pair_calls']} pair calls", flush=True)
    assert err_im * RY_EV <= ROOT_TOL_EV and abs(omega[0].real) <= 1e-10
    assert p["k_min"] * (1 + 1e-6) <= info["lam_min"] < 0
    # the unstable pair: zero Sigma norm, unit length, an eigenvector of H at i gamma
    x, y = X[:, 0], Y[:, 0]
    assert abs(np.vdot(x, x) - np.vdot(y, y)) <= 1e-8 and abs(np.vdot(x, x) + np.vdot(y, y) - 1) <= 1e-10
    z = np.concatenate([x, y])
    assert np.linalg.norm(orc.bse_H(p["A"], p["B"]) @ z - omega[0] * z) <= 1e-7
    # the real roots above it, Sigma-orthonormal
    _check_pairs(p, omega, X, Y, info, first=1)


def _rotated_diag(a, b, seed=7):
    rng = np.random.default_rng(seed)
    return orc.rotate_unitary(np.diag(a).astype(complex), np.diag(b).astype(complex),
                              orc.random_unitary(a.size, rng))


def _unstable_cases():
    """Three pencils whose K has two negative eigenvalues; each with its special roots."""
    rng = np.random.default_rng(11)
    a = 0.4 + 0.02 * np.arange(N) + 0.003 * rng.random(N)
    b = 0.03 * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    # (a) one transition at negative energy: a real root of positive type at -sqrt(a^2 - |b|^2)
    a1, b1 = a.copy(), b.copy()
    a1[0], b1[0] = -0.05, 0.01
    neg = (*_rotated_diag(a1, b1), np.array([-np.sqrt(0.05 ** 2 - 0.01 ** 2)]), 0, 1)
    # (b) a complex quadruplet: (A - B)(A + B) = g^2 [[0, 1], [-1, 0]] on a 2x2 block
    g = 0.05
    A0, B0 = np.diag(a).astype(complex), np.diag(b).astype(complex)
    A0[:2, :2] = g * np.array([[0.5, 0.5], [0.5, -0.5]])
    B0[:2, :2] = g * np.array([[-0.5, 0.5], [0.5, 0.5]])
    quad = (*orc.rotate_unitary(A0, B0, orc.random_unitary(N, rng)),
            np.array([g * (1 + 1j) / np.sqrt(2)]), 1, 0)
    # (c) two imaginary pairs: real A + B positive definite, A - B with two negative eigenvalues
    q1, _ = np.linalg.qr(rng.standard_normal((N, N)))
    q2, _ = np.linalg.qr(rng.standard_normal((N, N)))
    lam = np.concatenate([[-1e-3, -2.5e-3], 0.3 + 0.7 * rng.random(N - 2)])
    mu = 0.5 + rng.random(N)
    Mm, Pp = (q1 * lam) @ q1.T, (q2 * mu) @ q2.T
    ph = (q2 * np.sqrt(mu)) @ q2.T
    w2 = np.sort(np.linalg.eigvalsh(ph @ Mm @ ph))
    two = (*orc.rotate_unitary(0.5 * (Pp + Mm), 0.5 * (Pp - Mm), orc.random_unitary(N, rng)),
           1j * np.sqrt(-w2[:2]), 2, 0)
    return {"negative_real": neg, "quadruplet": quad, "two_imaginary": two}


@pytest.mark.parametrize("case", ("negative_real", "quadruplet", "two_imaginary"))
def test_unstable_sectors_beyond_one_imaginary_pair(case):
    A, B, special, n_un, n_neg = _unstable_cases()[case]
    orc.assert_bse_structure(A, B, tol=1e-13)
    omega, X, Y, info = _solve(A, B, _mesh(2), capacity=N, on_indefinite="continue")
    assert info["status"] == spd.CONVERGED
    assert (info["n_unstable"], info["n_negative"]) == (n_un, n_neg), info
    n_sp = n_un + n_neg
    found = np.asarray(omega)[:n_sp]
    err = max(np.min(np.abs(found - s)) for s in special)
    lam = np.linalg.eigvals(orc.bse_H(A, B))
    stable = np.sort(lam[(np.abs(lam.imag) < 1e-9) & (lam.real > 0)].real)
    Z = np.concatenate([X, Y], axis=0)[:, :n_sp + N_EIG]
    R = np.linalg.norm(orc.bse_H(A, B) @ Z - Z * np.asarray(omega)[None, :n_sp + N_EIG], axis=0)
    # every stable root returned is a root of H (the negative-type partner of a negative root is not listed)
    got = np.real(np.asarray(omega)[n_sp:n_sp + N_EIG])
    err_stable = max(np.min(np.abs(stable - w)) for w in got)
    print(f"MEASURED {case}: special roots {np.array2string(found, precision=8)} within {err * RY_EV:.1e} eV "
          f"of the exact ones, stable roots within {err_stable * RY_EV:.1e} eV, residual {R.max():.1e}, "
          f"lam_min {info['lam_min']:.4e}", flush=True)
    assert err * RY_EV <= ROOT_TOL_EV and err_stable * RY_EV <= ROOT_TOL_EV and R.max() <= 1e-7
    assert np.all(np.diff(got) >= 0) and got[0] > 0
    Xs, Ys = X[:, n_un:n_sp + N_EIG], Y[:, n_un:n_sp + N_EIG]     # real roots, the negative one included
    assert np.max(np.abs(orc.sigma_gram(Xs, Ys) - np.eye(Xs.shape[1]))) <= 1e-10
    if case == "negative_real":
        # the partner at +0.049 has negative Sigma norm: it is a root of H but not an excitation
        assert np.min(np.abs(got - abs(special[0]))) > 1e-3


def _special_modes_pencil(lam, mu, seed=3):
    """Real ``M = A - B`` and ``P = A + B`` sharing ``k`` decoupled modes with eigenvalues
    ``(lam_i, mu_i)``, the rest dense and positive definite, rotated by a random unitary.  A mode
    has ``omega^2 = lam mu``: an imaginary root for ``lam mu < 0``, a real root of negative norm
    (listed at ``-sqrt(lam mu)``) when both are negative.  Returns ``A, B, imag, neg``."""
    lam, mu = np.asarray(lam, float), np.asarray(mu, float)
    k, n = lam.size, N - lam.size
    rng = np.random.default_rng(seed)
    q1, _ = np.linalg.qr(rng.standard_normal((n, n)))
    q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
    Mm, Pp = np.zeros((N, N)), np.zeros((N, N))
    Mm[:k, :k], Pp[:k, :k] = np.diag(lam), np.diag(mu)
    Mm[k:, k:] = (q1 * (0.3 + 0.7 * rng.random(n))) @ q1.T
    Pp[k:, k:] = (q2 * (0.5 + rng.random(n))) @ q2.T
    A, B = orc.rotate_unitary(0.5 * (Pp + Mm), 0.5 * (Pp - Mm), orc.random_unitary(N, rng))
    prod = lam * mu
    return A, B, np.sort(np.sqrt(-prod[prod < 0]))[::-1], np.sort(-np.sqrt(prod[(lam < 0) & (mu < 0)]))


@pytest.mark.parametrize("name, lam, mu", [
    ("barely_unstable", [-1e-9], [1.0]),
    ("degenerate_imaginary", [-1e-3, -1e-3], [1.0, 1.0]),
    ("degenerate_negative_real", [-0.2, -0.2], [-0.5, -0.5]),
    ("degenerate_imaginary_and_negative", [-1e-3, -1e-3, -0.2, -0.2], [1.0, 1.0, -0.5, -0.5]),
])
def test_special_roots_in_multiplets_and_at_the_margin(name, lam, mu):
    """Two defects of the first version (stress review, 2026-11-27).  An imaginary root whose
    computed real part was rounding-negative was dropped from the unstable sector and the solve
    reported a stable state.  Real roots of negative norm in a multiplet came back with
    ``X_i^H X_j - Y_i^H Y_j`` up to 0.7 off the identity (each column scaled alone)."""
    A, B, imag, neg = _special_modes_pencil(lam, mu)
    orc.assert_bse_structure(A, B, tol=1e-13)
    omega, X, Y, info = _solve(A, B, _mesh(2), margin=8, precond=True, capacity=N,
                               on_indefinite="continue")
    assert info["status"] == spd.CONVERGED, info["status_name"]
    n_un, n_neg = info["n_unstable"], info["n_negative"]
    assert (n_un, n_neg) == (imag.size, neg.size), (name, n_un, n_neg, np.asarray(omega)[:4])
    om = np.asarray(omega)
    err_imag = np.max(np.abs(np.sort(om[:n_un].imag)[::-1] - imag)) if n_un else 0.0
    err_real = np.max(np.abs(om[:n_un].real)) if n_un else 0.0
    err_neg = np.max(np.abs(np.sort(om[n_un:n_un + n_neg].real) - neg)) if n_neg else 0.0
    Xs, Ys = X[:, n_un:n_un + n_neg + N_EIG], Y[:, n_un:n_un + n_neg + N_EIG]
    gram = np.max(np.abs(orc.sigma_gram(Xs, Ys) - np.eye(Xs.shape[1])))
    print(f"MEASURED {name}: imaginary roots within {err_imag:.1e} Ry (real part {err_real:.1e}), "
          f"negative roots within {err_neg:.1e} Ry, |X^H X - Y^H Y - 1| {gram:.1e} "
          f"(solver: {info['sigma_err']:.1e}), lam_min {info['lam_min']:.4e}", flush=True)
    # a root near zero is fixed only to eps * scale^2 / |omega|: 7e-12 Ry at |omega| = 3.2e-5
    assert max(err_imag, err_real, err_neg) <= 1e-9
    assert gram <= 1e-10 and info["sigma_err"] <= 1e-10
    assert info["n_stable_tested"] == N_EIG


# ---------------------------------------------------------------------------
# 4. operator integrity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("broken", ("B_not_symmetric", "A_not_hermitian"))
def test_broken_operator_structure_refuses(pencils, broken):
    p = pencils["dominant"]
    rng = np.random.default_rng(1)
    R = rng.standard_normal((N, N))
    R = 1e-3 * (R - R.T) / np.sqrt(N)                                  # real antisymmetric
    A, B = (p["A"], p["B"] + R) if broken == "B_not_symmetric" else (p["A"] + R, p["B"])
    with pytest.raises(ValueError, match="GATE sp_davidson_operator") as exc:
        _solve(A, B, _mesh(2), precond=True, refusal_notes={"operator": "CALLER NOTE."})
    msg = str(exc.value)
    import re
    asym = float(re.search(r"got: ([0-9.]+e[+-]\d+) relative", msg).group(1))
    assert asym > 1e-6 and "CALLER NOTE." in msg
    # the same broken operator runs (and is measured on every block) when the gate is off; the correct
    # one is round-off
    omega, _, _, info = _solve(A, B, _mesh(2), precond=True, metric_tol=None, max_iter=3)
    assert info["metric_asym"] >= asym * (1 - 1e-3) and info["status"] != spd.CONVERGED
    _, _, _, good = _solve(p["A"], p["B"], _mesh(2), precond=True, max_iter=3)
    assert good["metric_asym"] <= 1e-12


# ---------------------------------------------------------------------------
# 5. the Tamm-Dancoff features
# ---------------------------------------------------------------------------

def test_locking_margin_and_restart(pencils):
    p = pencils["dominant"]
    mesh = _mesh(2)
    ref = p["ref"]["omega"][:N_EIG]
    runs = {
        "default": _solve(p["A"], p["B"], mesh, precond=True),                           # capacity 20 n_eig
        "no_locking": _solve(p["A"], p["B"], mesh, precond=True, lock_converged=False),
        "margin_lock": _solve(p["A"], p["B"], mesh, precond=True, margin_lock=1e4),
        "tight_memory": _solve(p["A"], p["B"], mesh, precond=True, capacity=1),          # raised to 6 blocks
        "no_margin": _solve(p["A"], p["B"], mesh, precond=True, margin=0),
    }
    for name, (omega, X, Y, info) in runs.items():
        assert info["status"] == spd.CONVERGED, name
        assert np.max(np.abs(omega[:N_EIG] - ref)) * RY_EV <= ROOT_TOL_EV, name
        print(f"MEASURED {name}: {info['iterations']} iterations, {info['pair_calls']} pair calls, "
              f"{info['restarts']} restarts, capacity {info['capacity']}, block {info['n_block']}", flush=True)
    calls = {name: run[3]["pair_calls"] for name, run in runs.items()}
    info = runs["default"][3]
    assert info["capacity"] == spd.DEFAULT_CAPACITY_FACTOR * N_EIG and info["n_block"] == N_EIG + MARGIN
    assert info["n_tested"] == N_EIG and np.all(info["converged"][:N_EIG])
    # soft locking and the margin lock save pair calls; they change no root
    assert calls["no_locking"] > calls["default"] > calls["margin_lock"]
    assert np.all(info["root_corrections"] <= info["iterations"])
    assert np.all(runs["no_locking"][3]["root_corrections"] == runs["no_locking"][3]["iterations"] - 1)
    # the memory cap: a third of the basis, more restarts, the same roots
    tight = runs["tight_memory"][3]
    assert tight["capacity"] == spd.MIN_CAPACITY_BLOCKS * (N_EIG + MARGIN) < info["capacity"]
    assert tight["restarts"] > info["restarts"] >= 1 and tight["active_size"] <= tight["capacity"]
    assert runs["no_margin"][3]["n_block"] == N_EIG


def test_unconverged_stops_are_returned_not_raised(pencils):
    p = pencils["clustered"]
    mesh = _mesh(2)
    omega, X, Y, info = _solve(p["A"], p["B"], mesh, capacity=N, max_iter=5)
    assert info["status"] == spd.ITERATION_LIMIT and info["iterations"] == 5
    assert not np.all(info["converged"][:N_EIG]) and np.max(info["residuals"][:N_EIG]) > TOL
    omega, X, Y, info = _solve(p["A"], p["B"], mesh, tol=1e-15, stall_patience=3, max_iter=400)
    assert info["status"] == spd.STALLED and info["status_name"] == "STALLED"
    assert info["iterations"] < 400                                     # the stall exit, not the cap


def test_whole_space_block_converges_or_reports_no_directions():
    """A block as large as the space: the first basis ``[X0, i X0]`` is the whole real form, so the
    Ritz values are the spectrum; a tolerance below rounding then ends ``NO_DIRECTIONS`` (no room,
    no independent correction), never ``CONVERGED``."""
    p = orc.dominant_pencil(n=16)
    ref = orc.reference_roots(p["A"], p["B"])
    rng = np.random.default_rng(2)
    X0 = jnp.asarray((rng.standard_normal((16, 16)) + 1j * rng.standard_normal((16, 16))).reshape(16, 4, 4, 1))
    data = (jnp.asarray(p["A"]), jnp.asarray(p["B"]))
    omega, X, Y, info = spd.sp_davidson(_pair, X0, data=data, tol=1e-10, verbose=False)
    assert info["status"] == spd.CONVERGED and info["iterations"] == 1
    assert info["capacity"] == 32 == info["active_size"] and info["pair_calls"] == 32
    assert np.max(np.abs(omega - ref["omega"])) * RY_EV <= ROOT_TOL_EV      # all 16 roots
    assert abs(info["lam_min"] - p["k_min"]) <= 1e-12                         # the whole K: lam_min exactly
    omega, X, Y, info = spd.sp_davidson(_pair, X0, data=data, tol=1e-19, verbose=False)
    assert info["status"] == spd.NO_DIRECTIONS and info["status_name"] == "NO_DIRECTIONS"
    assert np.max(np.abs(omega - ref["omega"])) * RY_EV <= ROOT_TOL_EV      # the roots are there all the same


def test_bad_inputs_refuse(pencils):
    p = pencils["dominant"]
    mesh = _mesh(1)
    X0 = _start(N_EIG + MARGIN)
    X0[1] = X0[0]                                                       # a dependent start block
    with pytest.raises(ValueError, match="GATE sp_davidson_start"):
        _solve(p["A"], p["B"], mesh, X0=X0)
    nan_pair = lambda data, X, s: _pair(data, X, s) * jnp.nan          # noqa: E731
    with pytest.raises(FloatingPointError, match="GATE sp_davidson_finite"):
        _solve(p["A"], p["B"], mesh, pair=nan_pair)
    for bad in (dict(tol=0.0), dict(tol=float("nan")), dict(max_iter=0), dict(margin_lock=0.5),
                dict(on_indefinite="ignore")):
        with pytest.raises(ValueError, match="GATE sp_davidson_argument"):
            _solve(p["A"], p["B"], mesh, **bad)
    with pytest.raises(ValueError, match="GATE sp_davidson_argument"):
        spd.sp_davidson(_pair, jnp.asarray(_start(4).reshape((4,) + WINDOW)), n_converge=5)
    with pytest.raises(TypeError, match="GATE sp_davidson_argument"):
        spd.sp_davidson(_pair, jnp.zeros((4,) + WINDOW))


# ---------------------------------------------------------------------------
# 6. accounting and kernel reuse
# ---------------------------------------------------------------------------

def test_pair_calls_are_counted_and_kernels_reused(pencils):
    from jax.experimental import io_callback
    p = pencils["dominant"]
    seen = {"rows": 0, "signs": set(), "traces": 0}

    def note(rows, lo, hi):
        seen["rows"] += int(rows)
        seen["signs"].update((float(lo), float(hi)))

    def counted(data, X, s):
        seen["traces"] += 1                                             # a trace, not a call
        io_callback(note, None, jnp.int32(X.shape[0]), jnp.min(s), jnp.max(s), ordered=True)
        return _pair(data, X, s)

    spd._KERNELS.clear()
    omega, X, Y, info = _solve(p["A"], p["B"], _mesh(1), precond=True, pair=counted, plan_key="accounting")
    assert info["status"] == spd.CONVERGED
    assert seen["signs"] == {1.0}                                       # s = +1 only: K(x) = -i M(i x)
    # Power-of-two width bucketing pads each active block to min(2*nb, 2^ceil(log2(rank)))
    # so at most O(log2(2*nb)) applier widths compile while keeping one operator pass/iter.
    assert info["pair_calls"] <= seen["rows"] < 2 * info["pair_calls"]
    assert info["pair_calls_start"] == 2 * (N_EIG + MARGIN)
    assert info["pair_calls_per_root"] == info["pair_calls"] / N_EIG
    assert info["pair_calls"] <= info["pair_calls_start"] + 2 * int(np.sum(info["root_corrections"]))
    traces, rows = seen["traces"], seen["rows"]
    assert 1 <= traces <= 6                                             # one per power-of-two width
    omega2, *_, info2 = _solve(p["A"], p["B"], _mesh(1), precond=True, pair=counted, plan_key="accounting")
    assert seen["traces"] == traces and len(spd._KERNELS) == 1          # the planned kernels were reused
    assert seen["rows"] == 2 * rows and info2["pair_calls"] == info["pair_calls"]
    assert np.array_equal(omega, omega2)
    spd._KERNELS.clear()


def test_kernels_keep_vectors_sharded_and_reduce_coefficients_only():
    """The optimized HLO of every kernel on the 2x2 mesh: its collectives, and no array larger than
    a rank's own tile of the basis.

    Geometry chosen so a replicated block would show: capacity 24, block 2 x 4, 512 transitions, so a
    rank's basis tile has 24 x 128 = 3072 elements, a whole block 8 x 512 = 4096 and a whole basis
    12288.  The reductions are ``lxkit.ordered_psum`` of coefficient matrices (native hardware
    ``all-reduce`` with 0 extra slab memory; ``extend``'s two independent panel Grams fuse into one
    tuple ``all-reduce``) and two all-reduces of row norms.
    """
    import collections
    import re
    mesh = _mesh(2)
    sh = NamedSharding(mesh, P(None, "x", "y", None))
    rep = NamedSharding(mesh, P())
    nb, vs, cap = 4, (4, 4, 32), 24
    n = int(np.prod(vs))
    alg = spd._algebra(nb, cap, vs, sh)
    ops = spd._operator_kernels(alg, lambda d, X, s: 2.0 * X, spd.sigma_gradient, nb, vs, sh)
    rng = np.random.default_rng(0)
    cplx = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)   # noqa: E731
    W, MW = (device_put_process_local(cplx(cap, *vs), sh) for _ in range(2))
    Pb, X0 = device_put_process_local(cplx(2 * nb, *vs), sh), device_put_process_local(cplx(nb, *vs), sh)
    Cc = device_put_process_local(cplx(cap, 2 * nb), rep)
    Cc_om = device_put_process_local(cplx(cap + 1, 2 * nb), rep)
    mask = device_put_process_local(np.ones(2 * nb, bool), rep)
    i32 = np.int32
    cases = {                                       # kernel: (callable, operands, collectives)
        "first": (alg.first, (X0, i32(8)), {"all-reduce": 2}),                       # two sequential block Grams
        "ortho": (alg.ortho, (W, Pb, mask, i32(12), i32(8)), {"all-reduce": 6}),     # 4 basis + 2 block Grams
        "extend": (alg.extend, (W, MW, Pb, Pb, i32(12), i32(8)), {"all-reduce": 1}),  # 2 panels fused into 1 tuple all-reduce
        "restart": (alg.restart, (W, MW, Cc, i32(12), i32(8), Pb), {}),
        "sigma_gram": (alg.sigma_gram, (X0, X0), {"all-reduce": 1}),
        "ritz": (ops.ritz, ((), W, MW, Cc_om, i32(12), Pb), {"all-reduce": 2}),      # row norms
        "apply": (ops.apply(4), ((), Pb, Pb, i32(2)), {}),                           # the applier's own only
    }
    tile = cap * n // 4
    for name, (fn, args, want) in cases.items():
        text = fn.lower(*args).compile().as_text()
        found = collections.Counter(re.findall(
            r"= [^\n]*?\b(all-gather|all-reduce|all-to-all|collective-permute|reduce-scatter)(?:-start)?\(", text))
        shapes = re.findall(r"^\s*(?:ROOT\s+)?%[^\n=]+ = (?:c128|f64)\[([0-9,]+)\]", text, re.MULTILINE)
        sizes = [int(np.prod(tuple(map(int, s.split(","))))) for s in shapes]
        print(f"MEASURED kernel {name}: collectives {dict(found)}, largest array {max(sizes)} elements "
              f"(a rank's basis tile {tile}, a whole block {2 * nb * n}, a whole basis {cap * n})", flush=True)
        assert dict(found) == want, (name, dict(found))
        assert sizes and max(sizes) <= tile, (name, max(sizes))       # nothing vector-sized is replicated


# ---------------------------------------------------------------------------
# 7. the projected solves and the rank-0 agreement
# ---------------------------------------------------------------------------

def _projected(seed, m=24, negative=0):
    """A projected pencil ``(M_r, S)`` from a real-orthonormal basis of a small BSE pencil."""
    rng = np.random.default_rng(seed)
    n = 40
    p = orc.indefinite_pencil(n=n, delta=1e-2) if negative else orc.dominant_pencil(n=n)
    W = rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
    G = np.real(W.conj() @ W.T)
    e, U = np.linalg.eigh(G)
    W = ((U / np.sqrt(e)).T @ W)                                        # Re(W W^H) = 1
    MW = W @ p["A"].T + W.conj() @ p["B"].T
    return np.real(W.conj() @ MW.T), np.imag(W.conj() @ W.T)


def test_projected_solves():
    import scipy.linalg as sla
    Mr, S = _projected(0)
    Mr, S = 0.5 * (Mr + Mr.T), 0.5 * (S - S.T)
    omega, C = spd.solve_projected_definite(Mr, S, 5)
    w = sla.eig(Mr, 1j * S, right=False)
    w = np.sort(w[np.isfinite(w) & (w.real > 0)].real)
    assert np.max(np.abs(omega - w[:5])) <= 1e-10 and np.all(np.diff(omega) >= 0)
    assert np.max(np.abs(C.conj().T @ (2j * S) @ C - np.eye(5))) <= 1e-12       # X^H X - Y^H Y = 1, Eq. (4)
    assert np.max(np.abs(Mr @ C - (1j * S) @ C * omega[None, :])) <= 1e-12
    with pytest.raises(np.linalg.LinAlgError):
        spd.solve_projected_definite(Mr - 10.0 * np.eye(Mr.shape[0]), S, 5)
    # an indefinite projected pencil (the whole 40-transition space): the unstable sector is separated,
    # the stable roots come from the Cholesky route on the complement, and the rotation keeps both
    pen = orc.indefinite_pencil(n=40, delta=1e-2)
    ref = orc.reference_roots(pen["A"], pen["B"])
    Wf = np.concatenate([np.eye(40), 1j * np.eye(40)]).astype(complex)       # the real form of C^40
    Mr = np.real(Wf.conj() @ (Wf @ pen["A"].T + Wf.conj() @ pen["B"].T).T)
    S = np.imag(Wf.conj() @ Wf.T)
    sol = spd._solve_projected(0.5 * (Mr + Mr.T), 0.5 * (S - S.T), 8, 1.0, definite=False)
    assert (sol["n_unstable"], sol["n_negative"], sol["general"]) == (1, 0, False)
    assert abs(sol["omega"][0] - 1j * ref["imag"][0]) <= 1e-10
    assert np.max(np.abs(sol["omega"][1:].real - ref["omega"][:7])) <= 1e-10
    assert sol["keep"].shape == (80, 2)                                   # c(+i gamma) and c(-i gamma)
    step = spd._projected_step(0.5 * (Mr + Mr.T), 0.5 * (S - S.T), 8, 100, solve_indefinite=True)
    om, C, present, Q, counts, reals = step
    assert C.shape == (100, 8) and Q.shape == (100, 16) and present.all()
    assert list(counts) == [0, 1, 1, 16, 0] and reals[0] < 0 < reals[1]
    Qm = Q[:80, :16]
    assert np.max(np.abs(Qm.T @ Qm - np.eye(16))) <= 1e-12
    assert np.max(np.abs(Qm @ (Qm.T @ C[:80]) - C[:80])) <= 1e-9          # Eq. (7): the Ritz block survives
    refused = spd._projected_step(0.5 * (Mr + Mr.T), 0.5 * (S - S.T), 8, 100, solve_indefinite=False)
    assert not refused[2].any() and refused[4][0] == 0 and refused[5][0] == reals[0]


def test_general_solve_is_the_fallback_when_the_complement_is_not_definite(monkeypatch):
    """If the Cholesky route fails on the complement of the unstable sector, the stable roots come
    from the general solve (flagged ``general``); they are the same roots."""
    pen = orc.indefinite_pencil(n=40, delta=1e-2)
    ref = orc.reference_roots(pen["A"], pen["B"])
    Wf = np.concatenate([np.eye(40), 1j * np.eye(40)]).astype(complex)
    Mr = np.real(Wf.conj() @ (Wf @ pen["A"].T + Wf.conj() @ pen["B"].T).T)
    S = np.imag(Wf.conj() @ Wf.T)
    Mr, S = 0.5 * (Mr + Mr.T), 0.5 * (S - S.T)

    def fails(*a, **k):
        raise np.linalg.LinAlgError("forced")

    monkeypatch.setattr(spd, "solve_projected_definite", fails)
    sol = spd._solve_projected(Mr, S, 8, 1.0, definite=False)
    assert sol["general"] is True and (sol["n_unstable"], sol["n_negative"]) == (1, 0)
    assert abs(sol["omega"][0] - 1j * ref["imag"][0]) <= 1e-10
    assert np.max(np.abs(sol["omega"][1:].real - ref["omega"][:7])) <= 1e-9
    C = sol["C"][:, 1:]
    assert np.max(np.abs(np.diag(C.conj().T @ (2j * S) @ C) - 1.0)) <= 1e-10    # each root normalised
    step = spd._projected_step(Mr, S, 8, 100, solve_indefinite=True)
    assert list(step[4]) == [0, 1, 1, 16, 1]                                     # ... and counted


def test_host_results_are_rank_zeros_on_every_rank(monkeypatch):
    """Two emulated ranks whose host solves differ: both end with rank 0's arrays, bit for bit."""
    rng = np.random.default_rng(3)
    mine = [rng.standard_normal(5) + 1j * rng.standard_normal(5), rng.standard_normal((4, 3)) + 0j,
            np.array([True, False, True]), rng.standard_normal((4, 6)),
            np.array([1, 7, 2, 12, 0], np.int64), np.array([-3.5e-4, 1e-13])]
    # a rank whose LAPACK rounded otherwise: other floats, other counts, other flags
    other = [~a if a.dtype == bool else a + 1 if a.dtype == np.int64 else a + 1e-9 for a in mine]
    sent = {}

    def fake_psum(local, mesh):
        sent[len(sent)] = np.array(local)
        return sent[0] + 0.0 * np.asarray(local)                         # rank 0's plus the others' zeros

    monkeypatch.setattr(spd, "process_count", lambda: 2)
    monkeypatch.setattr(spd, "psum_replicate", fake_psum)
    results = {}
    for rank, arrays in ((0, mine), (1, other)):
        monkeypatch.setattr(spd, "process_rank", lambda rank=rank: rank)
        results[rank] = spd._from_rank0(arrays, mesh=object())
    assert not np.any(sent[1])                                           # rank 1 contributed zeros only
    for a, r0, r1 in zip(mine, results[0], results[1]):
        assert r0.dtype == a.dtype and r1.dtype == a.dtype and r0.shape == a.shape
        assert np.array_equal(r0, a) and np.array_equal(r1, a)
    # one process, or no mesh: nothing is sent
    monkeypatch.setattr(spd, "process_count", lambda: 1)
    assert spd._from_rank0(mine, mesh=object()) is mine
    monkeypatch.setattr(spd, "process_count", lambda: 2)
    assert spd._from_rank0(mine, mesh=None) is mine


# ==========================================================================
# Source: tests/test_bse_sp_davidson_unpaired_cpu.py
# ==========================================================================
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

from lxkit import device_put_process_local  # noqa: E402
from solvers import bse_sp_davidson as spd  # noqa: E402
from tests import bse_full_oracle as orc  # noqa: E402

N__bse_sp_davidson_unpaired = 240
WINDOW__bse_sp_davidson_unpaired = (4, 4, N__bse_sp_davidson_unpaired // 16)
RY_EV__bse_sp_davidson_unpaired = 13.6056980659
ROOT_TOL_EV__bse_sp_davidson_unpaired = 1e-10
N_EIG__bse_sp_davidson_unpaired, MARGIN__bse_sp_davidson_unpaired = 6, 4
TOL__bse_sp_davidson_unpaired = 1e-9


def _mesh__bse_sp_davidson_unpaired(side):
    if jax.device_count() < side * side:
        pytest.skip("four host devices required (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(jax.devices()[:side * side]).reshape(side, side), ("x", "y"))


def _apply(data, Z):
    """``K Z`` on pair rows ``(b, 2, *WINDOW)``; ``data[0] = K`` replicated."""
    flat = Z.reshape(Z.shape[0], -1)
    return (flat @ data[0].T).reshape(Z.shape)


def _start__bse_sp_davidson_unpaired(n_block, seed=0, diag=None):
    rng = np.random.default_rng(seed)
    X0 = rng.standard_normal((n_block, N__bse_sp_davidson_unpaired)) + 1j * rng.standard_normal((n_block, N__bse_sp_davidson_unpaired))
    if diag is not None:
        low = np.argsort(diag)[:n_block - 2]
        X0[:n_block - 2] = 0.0
        X0[np.arange(n_block - 2), low] = 1.0
    return X0


def _solve__bse_sp_davidson_unpaired(K, mesh, *, n_eig=N_EIG__bse_sp_davidson_unpaired, margin=MARGIN__bse_sp_davidson_unpaired, precond=False, **kw):
    """One unpaired solve.  Returns ``omega``, host ``X``, ``Y`` as (N, n_block) columns, ``info``."""
    n_block = n_eig + margin
    d_up, d_low = np.real(np.diag(K))[:N__bse_sp_davidson_unpaired], np.real(np.diag(K))[N__bse_sp_davidson_unpaired:]
    X0 = _start__bse_sp_davidson_unpaired(n_block, diag=d_up if precond else None).reshape((n_block,) + WINDOW__bse_sp_davidson_unpaired)
    if mesh is None:
        Kd, Du, Dl, X0d = (jnp.asarray(a) for a in (K, d_up.reshape(WINDOW__bse_sp_davidson_unpaired), d_low.reshape(WINDOW__bse_sp_davidson_unpaired), X0))
    else:
        rep, dsh = NamedSharding(mesh, P()), NamedSharding(mesh, P("x", "y", None))
        Kd = device_put_process_local(K, rep)
        Du = device_put_process_local(d_up.reshape(WINDOW__bse_sp_davidson_unpaired), dsh)
        Dl = device_put_process_local(d_low.reshape(WINDOW__bse_sp_davidson_unpaired), dsh)
        X0d = device_put_process_local(X0, NamedSharding(mesh, P(None, "x", "y", None)))
    divide = spd.sp_diagonal_precond(epsilon_shift=1e-3)
    kw.setdefault("tol", TOL__bse_sp_davidson_unpaired)
    kw.setdefault("max_iter", 400)
    kw.setdefault("verbose", False)
    omega, X, Y, info = spd.sp_davidson(
        _apply, X0d, data=(Kd, Du, Dl), n_converge=n_eig, paired=False,
        precondition=(lambda d, RX, RY, om: divide((d[1], d[2]), RX, RY, om)) if precond else None, **kw)
    if mesh is not None:
        assert tuple(X.sharding.spec) == (None, "x", "y", None)
        assert tuple(Y.sharding.spec) == (None, "x", "y", None)
    return omega, np.asarray(X).reshape(n_block, N__bse_sp_davidson_unpaired).T, np.asarray(Y).reshape(n_block, N__bse_sp_davidson_unpaired).T, info


def _check(K, ref, omega, X, Y, *, n_eig=N_EIG__bse_sp_davidson_unpaired, first=0, label=""):
    sel = slice(first, first + n_eig)
    om = np.real(np.asarray(omega)[sel])
    err_ev = float(np.max(np.abs(om - ref["omega"][:n_eig])) * RY_EV__bse_sp_davidson_unpaired)
    assert err_ev <= ROOT_TOL_EV__bse_sp_davidson_unpaired, (label, err_ev)
    gram = float(np.max(np.abs(orc.sigma_gram(X[:, sel], Y[:, sel]) - np.eye(n_eig))))
    assert gram <= 1e-10, (label, gram)
    resid = float(np.max(orc.general_residuals(K, om, X[:, sel], Y[:, sel])))
    assert resid <= 1e-7, (label, resid)
    return err_ev, gram, resid


@pytest.fixture(scope="module")
def dominant():
    A, B, A_low = orc.dominant_general_pencil(n=N__bse_sp_davidson_unpaired, seed=5)
    K = orc.general_K(A, B, A_low)
    ref = orc.solve_general_pencil(K)
    assert ref["definite"] and len(ref["omega"]) == N__bse_sp_davidson_unpaired
    return K, ref


# ---------------------------------------------------------------------------
# 1. definite pencils
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("side", [None, 2])
def test_definite_general_pencil_matches_dense_eig(dominant, side):
    K, ref = dominant
    mesh = None if side is None else _mesh__bse_sp_davidson_unpaired(side)
    omega, X, Y, info = _solve__bse_sp_davidson_unpaired(K, mesh, precond=True)
    assert info["status_name"] == "CONVERGED" and info["paired"] is False
    err_ev, gram, resid = _check(K, ref, omega, X, Y, label="dominant")
    assert info["lam_min"] >= ref["k_min"] - 1e-12
    # No +- pairs: the negative roots are not the mirror of the positive ones.
    lam = np.linalg.eigvals(np.concatenate([np.ones(N__bse_sp_davidson_unpaired), -np.ones(N__bse_sp_davidson_unpaired)])[:, None] * K).real
    neg = np.sort(-lam[lam < 0])
    assert np.max(np.abs(neg[:N_EIG__bse_sp_davidson_unpaired] - ref["omega"][:N_EIG__bse_sp_davidson_unpaired])) > 1e-3
    print(f"\nMEASURED unpaired dominant ({'one device' if side is None else '2x2'}): root error "
          f"{err_ev:.2e} eV, Sigma-gram {gram:.1e}, residual {resid:.1e}; {info['iterations']} "
          f"iterations, {info['pair_calls']} pair calls ({info['pair_calls_per_root']:.1f} per root), "
          f"{info['restarts']} restarts")


def test_mode_pencil_closed_form_roots():
    rng = np.random.default_rng(11)
    a = 0.4 + 0.6 * np.sort(rng.random(N__bse_sp_davidson_unpaired))
    a_low = 0.5 + 0.6 * rng.random(N__bse_sp_davidson_unpaired)
    b = 0.05 * (rng.standard_normal(N__bse_sp_davidson_unpaired) + 1j * rng.standard_normal(N__bse_sp_davidson_unpaired))
    A, B, A_low = orc.general_mode_pencil(a, a_low, b, seed=12)
    K = orc.general_K(A, B, A_low)
    plus, _ = orc.mode_roots(a, a_low, b)
    exact = np.sort(plus.real)
    omega, X, Y, info = _solve__bse_sp_davidson_unpaired(K, None)
    assert info["status_name"] == "CONVERGED"
    err = float(np.max(np.abs(np.real(omega[:N_EIG__bse_sp_davidson_unpaired]) - exact[:N_EIG__bse_sp_davidson_unpaired])) * RY_EV__bse_sp_davidson_unpaired)
    assert err <= ROOT_TOL_EV__bse_sp_davidson_unpaired, err
    _check(K, orc.solve_general_pencil(K), omega, X, Y, label="modes")
    print(f"\nMEASURED unpaired rotated modes: {err:.2e} eV from the closed form, "
          f"{info['pair_calls']} pair calls")


# ---------------------------------------------------------------------------
# 2. degenerate roots, restart
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n_eig,margin", [(4, 4), (6, 6)])
def test_degenerate_multiplets(n_eig, margin):
    """Fourfold multiplets; ``n_eig = 6`` cuts the second one, the block holds whole multiplets
    (a block that cuts one stalls, flagged, in both forms of the solver)."""
    mult, groups = 4, N__bse_sp_davidson_unpaired // 4
    rng = np.random.default_rng(21)
    ag = 0.4 + 0.1 * np.arange(groups) + 0.02 * rng.random(groups)
    al = 0.45 + 0.1 * np.arange(groups) + 0.02 * rng.random(groups)
    bg = 0.03 * (rng.standard_normal(groups) + 1j * rng.standard_normal(groups))
    A, B, A_low = orc.general_mode_pencil(np.repeat(ag, mult), np.repeat(al, mult), np.repeat(bg, mult),
                                          seed=22)
    K = orc.general_K(A, B, A_low)
    exact = np.sort(orc.mode_roots(np.repeat(ag, mult), np.repeat(al, mult), np.repeat(bg, mult))[0].real)
    omega, X, Y, info = _solve__bse_sp_davidson_unpaired(K, None, n_eig=n_eig, margin=margin)
    assert info["status_name"] == "CONVERGED"
    assert np.max(np.abs(np.real(omega[:n_eig]) - exact[:n_eig])) * RY_EV__bse_sp_davidson_unpaired <= ROOT_TOL_EV__bse_sp_davidson_unpaired
    gram = np.max(np.abs(orc.sigma_gram(X[:, :n_eig], Y[:, :n_eig]) - np.eye(n_eig)))
    assert gram <= 1e-10, gram


def test_restart_under_small_capacity(dominant):
    """The default capacity (the six-block floor here, 60 pair vectors) restarts; a basis that
    holds the whole solve does not; the roots are the same."""
    K, ref = dominant
    full = _solve__bse_sp_davidson_unpaired(K, None, precond=True, capacity=800)
    small = _solve__bse_sp_davidson_unpaired(K, None, precond=True)
    assert full[3]["capacity"] == 400 and small[3]["capacity"] == 60
    assert small[3]["status_name"] == "CONVERGED" and small[3]["restarts"] > full[3]["restarts"] == 0
    _check(K, ref, small[0], small[1], small[2], label="restart")
    _check(K, ref, full[0], full[1], full[2], label="no restart")
    print(f"\nMEASURED unpaired restart: capacity {small[3]['capacity']} -> {small[3]['restarts']} "
          f"restarts, {small[3]['pair_calls']} pair calls (capacity {full[3]['capacity']}: "
          f"{full[3]['restarts']}, {full[3]['pair_calls']})")


# ---------------------------------------------------------------------------
# 3. a symmetric pencil: unpaired == paired
# ---------------------------------------------------------------------------

def test_symmetric_pencil_unpaired_equals_paired():
    p = orc.dominant_pencil(n=N__bse_sp_davidson_unpaired)
    A, B = p["A"], p["B"]
    K = orc.general_K(A, B, A.conj())
    ref = orc.reference_roots(A, B)
    omega, X, Y, info = _solve__bse_sp_davidson_unpaired(K, None, precond=True)
    assert info["status_name"] == "CONVERGED"
    assert np.max(np.abs(np.real(omega[:N_EIG__bse_sp_davidson_unpaired]) - ref["omega"][:N_EIG__bse_sp_davidson_unpaired])) * RY_EV__bse_sp_davidson_unpaired <= ROOT_TOL_EV__bse_sp_davidson_unpaired

    def pair(data, Xr, s):
        flat = Xr.reshape(Xr.shape[0], -1)
        return (flat @ data[0].T + s[:, None] * (jnp.conj(flat) @ data[1].T)).reshape(Xr.shape)

    n_block = N_EIG__bse_sp_davidson_unpaired + MARGIN__bse_sp_davidson_unpaired
    d = np.real(np.diag(A))
    X0 = jnp.asarray(_start__bse_sp_davidson_unpaired(n_block, diag=d).reshape((n_block,) + WINDOW__bse_sp_davidson_unpaired))
    divide = spd.sp_diagonal_precond(epsilon_shift=1e-3)
    om_p, _, _, info_p = spd.sp_davidson(
        pair, X0, data=(jnp.asarray(A), jnp.asarray(B), jnp.asarray(d.reshape(WINDOW__bse_sp_davidson_unpaired))),
        n_converge=N_EIG__bse_sp_davidson_unpaired, tol=TOL__bse_sp_davidson_unpaired, max_iter=400, verbose=False,
        precondition=lambda dd, RX, RY, om: divide(dd[2], RX, RY, om))
    assert np.max(np.abs(np.real(om_p[:N_EIG__bse_sp_davidson_unpaired]) - np.real(omega[:N_EIG__bse_sp_davidson_unpaired]))) * RY_EV__bse_sp_davidson_unpaired <= ROOT_TOL_EV__bse_sp_davidson_unpaired
    print(f"\nMEASURED symmetric pencil, 6 roots: unpaired {info['iterations']} iterations, "
          f"{info['pair_calls']} pair calls; paired {info_p['iterations']} iterations, "
          f"{info_p['pair_calls']} pair calls (ratio {info['pair_calls'] / info_p['pair_calls']:.2f})")


# ---------------------------------------------------------------------------
# 4. K not positive definite
# ---------------------------------------------------------------------------

def _indefinite():
    """Modes 0..2 are special: a complex pair, a positive-type root at omega < 0, a negative-type
    root at omega > 0; the rest are stable."""
    rng = np.random.default_rng(31)
    a = 0.4 + 0.6 * np.sort(rng.random(N__bse_sp_davidson_unpaired))
    a_low = 0.45 + 0.6 * rng.random(N__bse_sp_davidson_unpaired)
    b = 0.04 * (rng.standard_normal(N__bse_sp_davidson_unpaired) + 1j * rng.standard_normal(N__bse_sp_davidson_unpaired))
    a[0], a_low[0], b[0] = 0.05, 0.07, 0.10          # |b| > (a + a')/2: complex pair
    a[1], a_low[1], b[1] = 0.02, 0.12, 0.06          # a a' < |b|^2 < ((a+a')/2)^2, a < a'
    a[2], a_low[2], b[2] = 0.12, 0.02, 0.06          # the same with a > a': negative type, omega > 0
    A, B, A_low = orc.general_mode_pencil(a, a_low, b, seed=32)
    plus, minus = orc.mode_roots(a, a_low, b)
    return orc.general_K(A, B, A_low), plus, minus


def test_indefinite_refuses_by_default(dominant):
    K, _, _ = _indefinite()
    with pytest.raises(ValueError, match="GATE sp_davidson_definite"):
        _solve__bse_sp_davidson_unpaired(K, None)
    omega, *_rest, info = _solve__bse_sp_davidson_unpaired(dominant[0], None, precond=True)      # red twin
    assert info["status_name"] == "CONVERGED" and info["indefinite_at"] is None


def test_indefinite_continue_separates_special_roots():
    K, plus, minus = _indefinite()
    ref = orc.solve_general_pencil(K)
    assert not ref["definite"]
    assert len(ref["complex"]) == 1 and len(ref["negative"]) == 1 and len(ref["mirror"]) == 1
    assert abs(plus[1].real - ref["negative"][0]) < 1e-12 and plus[1].real < 0
    assert abs(minus[2].real - ref["mirror"][0]) < 1e-12 and minus[2].real > 0
    omega, X, Y, info = _solve__bse_sp_davidson_unpaired(K, None, on_indefinite="continue", margin=6)
    assert info["status_name"] == "CONVERGED"
    assert info["n_unstable"] == 1 and info["n_negative"] == 1
    assert abs(omega[0] - ref["complex"][0]) * RY_EV__bse_sp_davidson_unpaired <= 1e-9
    assert abs(omega[1] - ref["negative"][0]) * RY_EV__bse_sp_davidson_unpaired <= 1e-9
    stable = np.real(omega[2:2 + N_EIG__bse_sp_davidson_unpaired])
    assert np.max(np.abs(stable - ref["omega"][:N_EIG__bse_sp_davidson_unpaired])) * RY_EV__bse_sp_davidson_unpaired <= ROOT_TOL_EV__bse_sp_davidson_unpaired
    # The negative-type root at omega > 0 lies below the stable ones and is not returned.
    assert ref["mirror"][0] < ref["omega"][0]
    assert np.min(np.abs(np.real(omega) - ref["mirror"][0])) > 1e-6
    gram = np.max(np.abs(orc.sigma_gram(X[:, 2:2 + N_EIG__bse_sp_davidson_unpaired], Y[:, 2:2 + N_EIG__bse_sp_davidson_unpaired]) - np.eye(N_EIG__bse_sp_davidson_unpaired)))
    assert gram <= 1e-9, gram
    print(f"\nMEASURED unpaired continue: complex root {omega[0]:.6f}, negative {omega[1].real:.6f} Ry, "
          f"stable error {np.max(np.abs(stable - ref['omega'][:N_EIG__bse_sp_davidson_unpaired])) * RY_EV__bse_sp_davidson_unpaired:.1e} eV, "
          f"{info['pair_calls']} pair calls")


# ---------------------------------------------------------------------------
# 5. operator integrity
# ---------------------------------------------------------------------------

def test_non_hermitian_K_refuses(dominant):
    K = dominant[0].copy()
    rng = np.random.default_rng(41)
    K[:N__bse_sp_davidson_unpaired, N__bse_sp_davidson_unpaired:] += 1e-3 * (rng.standard_normal((N__bse_sp_davidson_unpaired, N__bse_sp_davidson_unpaired)) + 1j * rng.standard_normal((N__bse_sp_davidson_unpaired, N__bse_sp_davidson_unpaired)))   # B only
    with pytest.raises(ValueError, match="GATE sp_davidson_operator"):
        _solve__bse_sp_davidson_unpaired(K, None, precond=True)


# ==========================================================================
# Source: tests/test_bse_full_oracle_cpu.py
# ==========================================================================
import numpy as np
import pytest

from tests import bse_full_oracle as orc

DEFINITE = ("dominant", "near_singular", "degenerate", "clustered")
OMEGA_TOL = 1e-9          # Ry; routes agree to round-off times the condition number of K
RESID_TOL = 1e-10         # |H z - omega z| / (|z| |H|_2)
NORM_TOL = 1e-9           # X^H X - Y^H Y = 1 and the Sigma Gram matrix of the full set
SPAN_TOL = 1e-6           # Sigma-projector distance of a degenerate or clustered group


@pytest.fixture(scope="module")
def pencils__bse_full_oracle():
    return {p["name"]: p for p in orc.standard_pencils()}


def test_generators_have_bse_structure(pencils__bse_full_oracle):
    """Every generated pencil has ``A = A^H``, ``B = B^T`` (1e-14) and the recorded definiteness."""
    assert set(pencils__bse_full_oracle) == {*DEFINITE, "indefinite"}
    for name, p in pencils__bse_full_oracle.items():
        orc.assert_bse_structure(p["A"], p["B"], tol=1e-14)
        assert (p["k_min"] > 0) == p["definite"], (name, p["k_min"])
        assert np.iscomplexobj(p["A"]) and np.linalg.norm(p["A"].imag) > 1e-3 * np.linalg.norm(p["A"])
    assert pencils__bse_full_oracle["near_singular"]["k_min"] < 1e-3                 # K itself is nearly singular
    assert pencils__bse_full_oracle["indefinite"]["n_imag_pairs"] == 1


def test_assembly_from_a_real_linear_applier_and_structure_red_twins(pencils__bse_full_oracle):
    """Identity columns of ``pair(X, s)`` return dense ``A`` and ``B``; broken structure is flagged."""
    p = pencils__bse_full_oracle["dominant"]
    A, B = p["A"], p["B"]
    n = A.shape[0]
    window = (3, 4, n // 12)                                        # a (c, v, k)-like window
    pair = orc.pair_from_dense(A, B)
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2, n)) + 1j * rng.standard_normal((2, n))
    # the applier is real-linear in X: i X is not i times the output
    out = pair(X.reshape((2,) + window), 1.0).reshape(2, n)
    assert np.allclose(out, X @ A.T + X.conj() @ B.T, atol=1e-14)
    assert not np.allclose(pair((1j * X).reshape((2,) + window), 1.0).reshape(2, n), 1j * out, atol=1e-6)
    for chunk in (1, 7, 64):
        A2, B2 = orc.assemble_dense_ab(pair, window, chunk=chunk)
        assert np.max(np.abs(A2 - A)) <= 1e-14 * np.max(np.abs(A))
        assert np.max(np.abs(B2 - B)) <= 1e-14 * np.max(np.abs(B))
    # red twins: a non-Hermitian A and a non-symmetric B are measured, not hidden
    herm, sym = orc.structure_errors(A + 1e-3 * np.triu(np.ones((n, n))), B)
    assert herm > 1e-4 and sym <= 1e-14
    herm, sym = orc.structure_errors(A, B + 1e-3 * np.triu(np.ones((n, n)), 1))
    assert sym > 1e-4 and herm <= 1e-14
    with pytest.raises(AssertionError, match="not complex symmetric"):
        orc.assert_bse_structure(A, B + 1e-3 * np.triu(np.ones((n, n)), 1))
    with pytest.raises(ValueError, match="not BSE-structured"):
        orc.reference_roots(A, B + 1e-3 * np.triu(np.ones((n, n)), 1))
    # red twin: the assembly reads the applier, so an applier without its B term assembles B = 0
    no_b = lambda X, s: pair(X, 0.0)  # noqa: E731
    Aw, Bw = orc.assemble_dense_ab(no_b, window)
    assert np.linalg.norm(Bw) <= 1e-14 and np.linalg.norm(Aw - A) <= 1e-14 * np.linalg.norm(A)


@pytest.mark.parametrize("name", DEFINITE)
def test_structure_preserving_equals_brute_force_eig(pencils__bse_full_oracle, name):
    """Cholesky structure-preserving solve vs ``eig(H)``: roots, residuals, norms, eigenspaces."""
    p = pencils__bse_full_oracle[name]
    A, B, n = p["A"], p["B"], p["n"]
    sp = orc.solve_structure_preserving(A, B)
    bf = orc.solve_brute_force(A, B)
    assert bf["imag"].size == 0 and bf["omega"].size == n and bf["n_real_negative"] == n
    assert np.max(np.abs(sp["omega"] - bf["omega"])) <= OMEGA_TOL
    # eig returns non-Sigma-orthogonal vectors for roots 1e-7 apart: orthogonal to ~eps/gap = 2e-9
    # (measured), so its Gram matrix is held to 1e-8; the Cholesky route to round-off.
    for out, gram_tol in ((sp, NORM_TOL), (bf, 1e-8)):
        assert np.all(np.diff(out["omega"]) >= 0)
        assert np.max(orc.eigpair_residuals(A, B, out["omega"], out["X"], out["Y"])) <= RESID_TOL
        assert np.max(np.abs(orc.sigma_norms(out["X"], out["Y"]) - 1.0)) <= NORM_TOL
        gram = orc.sigma_gram(out["X"], out["Y"])
        assert np.max(np.abs(gram - np.eye(n))) <= gram_tol           # Sigma-orthonormal, degenerate sets too
    # eigenspace by group (the vectors of a degenerate or clustered group are basis dependent)
    for g in orc.degenerate_groups(sp["omega"], rtol=1e-5):
        d = orc.sigma_projector_distance(sp["X"][:, g], sp["Y"][:, g], bf["X"][:, g], bf["Y"][:, g])
        assert d <= SPAN_TOL, (name, g, d)
    # the partner root: [Y*; X*] solves H z = -omega z
    H = orc.bse_H(A, B)
    Zp = np.concatenate([sp["Y"].conj(), sp["X"].conj()], axis=0)
    assert np.max(np.linalg.norm(H @ Zp + Zp * sp["omega"][None, :], axis=0)) <= 1e-10 * np.linalg.norm(H, 2)
    # truncation
    ref = orc.reference_roots(A, B, n_eig=5)
    assert ref["definite"] and ref["route"] == "structure_preserving"
    assert ref["omega"].shape == (5,) and ref["X"].shape == (n, 5) and ref["Y"].shape == (n, 5)
    assert np.array_equal(ref["omega"], sp["omega"][:5])


@pytest.mark.parametrize("name", ("near_singular", "degenerate", "clustered"))
def test_roots_equal_the_generators_independent_values(pencils__bse_full_oracle, name):
    """The recorded analytic or symmetric-eigenproblem roots, not another BSE solver."""
    p = pencils__bse_full_oracle[name]
    ref = orc.reference_roots(p["A"], p["B"])
    assert np.max(np.abs(ref["omega"] - p["omega_exact"])) <= 1e-10, name
    if name == "degenerate":
        groups = orc.degenerate_groups(ref["omega"])
        assert sorted(len(g) for g in groups) == [3] * 6
    if name == "near_singular":
        assert ref["omega"][0] < 0.05 and p["k_min"] < 1e-3          # a genuinely soft mode


def test_dominant_pencil_is_a_perturbed_tamm_dancoff_spectrum(pencils__bse_full_oracle):
    """Small coupling: the full roots sit within ``|B|_2`` + ``|A - diag|_2`` of the diagonal energies."""
    p = pencils__bse_full_oracle["dominant"]
    A, B = p["A"], p["B"]
    ref = orc.reference_roots(A, B)
    e = np.sort(np.real(np.diag(A)))
    bound = np.linalg.norm(B, 2) + np.linalg.norm(A - np.diag(np.diag(A)), 2)
    assert np.max(np.abs(ref["omega"] - e)) <= bound
    tda = np.linalg.eigvalsh(A)
    assert np.max(np.abs(ref["omega"] - tda)) <= np.linalg.norm(B, 2) * 1.01   # Weyl: coupling shifts <= |B|


def test_indefinite_pencil_reports_its_imaginary_pair_and_real_roots(pencils__bse_full_oracle):
    """One imaginary pair (``K`` not positive definite): detected, not hidden; the rest is real."""
    p = pencils__bse_full_oracle["indefinite"]
    A, B, n = p["A"], p["B"], p["n"]
    with pytest.raises(ValueError, match="not positive definite"):
        orc.solve_structure_preserving(A, B)
    ref = orc.reference_roots(A, B)
    assert ref["definite"] is False and ref["route"] == "brute_force"
    assert ref["imag"].shape == (1,)
    assert abs(ref["imag"][0] - p["imag_exact"][0]) <= 1e-9 * max(1.0, p["imag_exact"][0])
    assert ref["omega"].shape == (n - 1,)
    assert np.max(np.abs(ref["omega"] - p["omega_exact"])) <= 1e-9
    assert np.max(orc.eigpair_residuals(A, B, ref["omega"], ref["X"], ref["Y"])) <= RESID_TOL
    assert np.max(np.abs(orc.sigma_norms(ref["X"], ref["Y"]) - 1.0)) <= NORM_TOL
    assert np.max(np.abs(orc.sigma_gram(ref["X"], ref["Y"]) - np.eye(n - 1))) <= NORM_TOL
    # its imaginary pair is a pair: lambda = +-i gamma with gamma ~ sqrt(delta * mean(P)) small
    assert 0 < ref["imag"][0] < 0.1


def test_projector_distance_red_twin(pencils__bse_full_oracle):
    """``sigma_projector_distance`` separates different eigenspaces (it is not vacuous)."""
    p = pencils__bse_full_oracle["degenerate"]
    ref = orc.reference_roots(p["A"], p["B"])
    g0, g1 = orc.degenerate_groups(ref["omega"])[:2]
    d_same = orc.sigma_projector_distance(ref["X"][:, g0], ref["Y"][:, g0], ref["X"][:, g0], ref["Y"][:, g0])
    d_other = orc.sigma_projector_distance(ref["X"][:, g0], ref["Y"][:, g0], ref["X"][:, g1], ref["Y"][:, g1])
    assert d_same <= 1e-12
    assert d_other >= np.sqrt(2 * len(g0)) * 0.99                    # orthogonal Sigma-spans of rank 3
    # a rotation inside the group does not change the span
    rng = np.random.default_rng(3)
    Q = orc.random_unitary(len(g0), rng)
    d_rot = orc.sigma_projector_distance(ref["X"][:, g0], ref["Y"][:, g0],
                                         ref["X"][:, g0] @ Q, ref["Y"][:, g0] @ Q)
    assert d_rot <= 1e-12


def test_production_dense_pencil_solve_agrees_with_the_oracle(pencils__bse_full_oracle):
    """``bse_nontda.solve_nontda_definite_pencil`` equals the oracle; it refuses the indefinite pencil."""
    pytest.importorskip("jax")
    from bse.bse_nontda import solve_nontda_definite_pencil
    for name in DEFINITE:
        p = pencils__bse_full_oracle[name]
        ref = orc.reference_roots(p["A"], p["B"])
        n_eig = 12
        omega, Z = solve_nontda_definite_pencil(p["A"], p["B"], n_eig)
        assert np.max(np.abs(omega - ref["omega"][:n_eig])) <= OMEGA_TOL, name
        X, Y = Z[:p["n"]], Z[p["n"]:]
        assert np.max(orc.eigpair_residuals(p["A"], p["B"], omega, X, Y)) <= 1e-9, name
        assert np.max(np.abs(orc.sigma_norms(X, Y) - 1.0)) <= NORM_TOL, name
        for g in orc.degenerate_groups(omega, rtol=1e-5):
            # a group cut by n_eig is a partial eigenspace: compare whole groups only
            full = [i for i in orc.degenerate_groups(ref["omega"], rtol=1e-5)
                    if i[0] == g[0]][0]
            if len(full) != len(g):
                continue
            d = orc.sigma_projector_distance(X[:, g], Y[:, g], ref["X"][:, g], ref["Y"][:, g])
            assert d <= SPAN_TOL, (name, d)
    p = pencils__bse_full_oracle["indefinite"]
    with pytest.raises(ValueError, match="NOT positive definite"):
        solve_nontda_definite_pencil(p["A"], p["B"], 5)


@pytest.mark.parametrize("k_min", (1e-8, 1e-9))
def test_production_dense_solve_keeps_its_digits_near_a_zero_mode(k_min):
    """A soft mode (``lambda_min(K) = k_min`` Ry) must not cost the other roots their digits.

    The roots are compared with the generator's independent values
    (``eigvalsh(P^(1/2) M P^(1/2))``).  The Cholesky form ``L^-1 Sigma L^-H`` holds every root to
    1e-10 Ry and the eigenpair residual to 1e-10; the ``K^(-1/2)`` form it replaced lost them on
    all 39 other roots (4.3e-10 Ry at ``k_min = 1e-8``, 5.0e-9 Ry at 1e-9; residual 1.4e-9 and
    1.3e-8), which is the red twin of this test.
    """
    pytest.importorskip("jax")
    from bse.bse_nontda import solve_nontda_definite_pencil
    p = orc.near_singular_pencil(eps=k_min)
    A, B, n = p["A"], p["B"], p["n"]
    assert abs(p["k_min"] - k_min) <= 1e-3 * k_min and p["omega_exact"][0] < 1e-3
    omega, Z = solve_nontda_definite_pencil(A, B, n)
    X, Y = Z[:n], Z[n:]
    err = np.abs(omega - p["omega_exact"])
    resid = orc.eigpair_residuals(A, B, omega, X, Y)
    print(f"MEASURED dense reference, k_min = {k_min:g} Ry: soft root error {err[0]:.2e} Ry, "
          f"other roots {err[1:].max():.2e} Ry, residual {resid.max():.2e}", flush=True)
    assert err.max() <= 1e-10, err.max()
    assert resid.max() <= 1e-10, resid.max()
    assert np.max(np.abs(orc.sigma_norms(X, Y) - 1.0)) <= 5e-12
    assert np.max(np.abs(orc.sigma_gram(X, Y) - np.eye(n))) <= NORM_TOL


# ==========================================================================
# Source: tests/test_davidson_capacity.py
# ==========================================================================
def initial_subspace():
    from bse.bse_davidson_helpers import init_bse_subspace
    return init_bse_subspace


def solve_case(mesh, *, padded=False, roots=None, tolerance=1e-10):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import device_put_process_local
    from common.collectives import gather_to_host
    from solvers.davidson_fixed import plan_davidson, CONVERGED, NO_DIRECTIONS
    jax.config.update("jax_enable_x64", True)
    side_x, side_y = int(mesh.shape["x"]), int(mesh.shape["y"])
    nc = ((3+side_x-1)//side_x)*side_x if padded else 2*side_x
    nv = ((3+side_y-1)//side_y)*side_y if padded else 2*side_y
    lc, lv, nk = (3, 3, 2) if padded else (nc, nv, 2)
    shape = (nc, nv, nk)
    indices = np.arange(nc*nv*nk).reshape(shape)[:lc, :lv].reshape(-1)
    physical, dimension = len(indices), nc*nv*nk
    roots = physical if roots is None else int(roots)
    rng = np.random.default_rng(34)
    a = rng.normal(size=(physical, physical)) + 1j*rng.normal(size=(physical, physical))
    h = (a+a.conj().T)*0.03 + np.diag(np.linspace(1., 2., physical))
    dense = np.eye(dimension, dtype=np.complex128)*1000
    dense[np.ix_(indices, indices)] = h
    sh = NamedSharding(mesh, P(None, "x", "y", None))
    matrix = device_put_process_local(dense, NamedSharding(mesh, P()))
    eps_c = np.full((nk, nc), 1000.)
    eps_v = np.full((nk, nv), -1000.)
    eps_c[:, :lc] = 0.4 + np.arange(lc)*0.04
    eps_v[:, :lv] = -0.1 - np.arange(lv)*0.03
    start = initial_subspace()(jnp.asarray(eps_c), jnp.asarray(eps_v), roots,
        n_cond=lc, n_val=lv, mesh=mesh, sharding=sh)

    def apply(data, rows):
        return (rows.reshape(rows.shape[0], -1) @ data.T).reshape(rows.shape)

    def precondition(data, residual, values, _vectors):
        diagonal = jnp.real(jnp.diag(data)).reshape(shape)
        denom = diagonal[None]-values[:, None, None, None]+1e-3
        return residual/jnp.where(jnp.abs(denom)<1e-12, 1e-12, denom)

    plan = plan_davidson(apply, precondition, n_eig=roots, capacity=10*roots,
                         vector_shape=shape, vector_sharding=sh)
    assert plan.capacity == min(10*roots, dimension)
    assert plan.workspace_specs["projected"].shape == (plan.capacity, plan.capacity)
    # Random starts are deterministic, but their iteration count is not a
    # solver contract. Keep the true-residual tolerance for either RNG stream.
    values, vectors, info = plan.solve(matrix, start, tolerance, 60, 0)
    values, vectors, info = jax.tree.map(gather_to_host, (values, vectors, info))
    status = int(info.status)
    expected_status = NO_DIRECTIONS if tolerance < 1e-25 else CONVERGED
    assert status == expected_status, (status, info)
    assert int(info.active_size) <= plan.capacity
    if expected_status == CONVERGED:
        np.testing.assert_allclose(values, np.linalg.eigvalsh(h)[:roots], atol=2e-11, rtol=2e-11)
        actual_residual = np.linalg.norm(dense @ vectors.reshape(roots, -1).T
                                       - vectors.reshape(roots, -1).T*values[None], axis=0)
        assert np.max(actual_residual) < 3e-9
        if roots == physical:
            assert int(info.iterations) == 1
    else:
        assert np.max(info.residuals) > 0
        assert int(info.matvecs) == roots  # no correction H/store past the full basis
    pad = np.ones(dimension, bool)
    pad[indices] = False
    assert np.max(np.abs(vectors.reshape(roots, -1)[:, pad]), initial=0.) < 1e-13
    return dict(roots=roots, physical=physical, dimension=dimension,
        capacity=plan.capacity, iterations=int(info.iterations), status=status,
        max_residual=float(np.max(info.residuals)))


def run_cases(mesh):
    from solvers.davidson_fixed import plan_davidson
    out = [solve_case(mesh), solve_case(mesh, roots=6),
           solve_case(mesh, tolerance=1e-30)]
    if int(mesh.shape["x"]) <= 3 and int(mesh.shape["y"]) <= 3:
        out.extend([solve_case(mesh, padded=True), solve_case(mesh, padded=True, roots=15)])
    try:
        plan_davidson(lambda data, x: x, lambda data, r, e, x: r,
                      n_eig=4, capacity=7, vector_shape=(10,))
    except ValueError:
        pass
    else:
        raise AssertionError("undersized partial-spectrum capacity was accepted")
    return out


def test_full_near_full_and_padded_davidson_capacity():
    import jax
    import numpy as np
    from jax.sharding import Mesh
    for side in (1, 2):
        if len(jax.devices("cpu")) >= side*side:
            run_cases(Mesh(np.asarray(jax.devices("cpu")[:side*side]).reshape(side, side), ("x", "y")))


def test_full_physical_seed_has_exact_identity_gram_and_partial_seed_keeps_support():
    import jax
    import numpy as np
    import pytest
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common.collectives import gather_to_host
    jax.config.update("jax_enable_x64", True)
    devices = jax.devices("cpu")
    side = 2 if len(devices) >= 4 else 1
    mesh = Mesh(np.asarray(devices[:side*side]).reshape(side, side), ("x", "y"))
    sh = NamedSharding(mesh, P(None, "x", "y", None))
    nc = nv = 4
    ec = np.tile([.3, .4, .5, 1000.], (2, 1))
    ev = np.tile([-.1, -.2, -.3, -1000.], (2, 1))
    init = initial_subspace()
    full = np.asarray(gather_to_host(init(ec, ev, 18, n_cond=3, n_val=3,
        n_random=5, seed=89, mesh=mesh, sharding=sh)))
    np.testing.assert_array_equal(full.reshape(18, -1) @ full.reshape(18, -1).conj().T, np.eye(18))
    assert np.count_nonzero(full) == 18
    assert np.all(full[:, 3:] == 0) and np.all(full[:, :, 3:] == 0)
    # Lowest-energy unit rows retain their physical meaning. Gaussian bits now
    # come from the distributed JAX owner, rather than a replicated NumPy bank.
    partial = gather_to_host(init(ec, ev, 7, n_cond=3, n_val=3,
        n_random=5, seed=89, mesh=mesh, sharding=sh))
    picks = np.lexsort((np.arange(18), (ec[:, :3, None]-ev[:, None, :3]).reshape(-1)))[:2]
    k, c, v = np.unravel_index(picks, (2, 3, 3))
    expected = np.zeros((2, nc, nv, 2), np.complex128)
    expected[np.arange(2), c, v, k] = 1
    np.testing.assert_array_equal(partial[:2], expected)
    np.testing.assert_allclose(np.linalg.norm(partial.reshape(7, -1), axis=1), 1., atol=3e-15)
    assert np.all(partial[:, 3:] == 0) and np.all(partial[:, :, 3:] == 0)
    with pytest.raises(ValueError, match="logical transition space"):
        init(ec, ev, 19, n_cond=3, n_val=3)


# ==========================================================================
# Subprocess / CLI entry points
# ==========================================================================

# From tests/test_davidson_capacity.py
if __name__ == "__main__":
    import json
    import runtime
    stack = runtime.initialize_communicator_stack()
    import jax
    out = run_cases(stack.mesh)
    print(f"r{jax.process_index()} DAVIDSON_CAPACITY PASS " + json.dumps(out), flush=True)
    runtime.finalize_process(0)
