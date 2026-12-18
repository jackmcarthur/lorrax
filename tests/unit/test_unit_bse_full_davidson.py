"""Consolidated LORRAX test suite: ``tests/unit/test_unit_bse_full_davidson.py``.

Covers: test_bse_full_dipoles_cpu, test_bse_full_davidson_cpu, test_bse_full_sharded_cpu.
"""

# ==========================================================================
# Source: tests/test_bse_full_dipoles_cpu.py
# ==========================================================================
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

from tests.conftest import host_ffi_available as _host_ffi_available  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _cpu_xla_reference_when_host_ffi_absent():
    if jax.default_backend() == "cpu" and not _host_ffi_available():
        from ffi.fft import xla_reference
        with xla_reference():
            yield
    else:
        yield

from tests._wave_fixtures import import_bse_jax  # noqa: E402
from bse.absorption_common import (build_dipole_vector_bse,  # noqa: E402
                                   eps2_from_exciton_dipoles,
                                   exciton_dipole_projections,
                                   exciton_dipoles_distributed)
from bse.bse_nontda import (_full_matvec_and_args, _h_is_real,  # noqa: E402
                            _materialize_A_B, solve_bse_nontda_sharded,
                            solve_nontda_definite_pencil, solve_nontda_product)
from bse.bse_ring_comm import make_bse_shardings  # noqa: E402

KGRID = (2, 2, 2)
NK = 8
NC = NV = 4
NS = 2
NMU = 24
N = NC * NV * NK
SIGMA = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def _mesh():
    if jax.device_count() < 4:
        pytest.skip("four host devices required (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _kramers(rng, nb):
    """(nk, nb, NS, NMU) spinors with psi[:, 2j+1] = i sigma_y conj(psi[:, 2j]): (a, b) -> (b*, -a*)."""
    half = (rng.standard_normal((NK, nb // 2, NS, NMU))
            + 1j * rng.standard_normal((NK, nb // 2, NS, NMU))) / np.sqrt(NS * NMU)
    psi = np.empty((NK, nb, NS, NMU), dtype=np.complex128)
    psi[:, 0::2] = half
    psi[:, 1::2, 0] = np.conj(half[:, :, 1])
    psi[:, 1::2, 1] = -np.conj(half[:, :, 0])
    return psi


def _operands(seed=7):
    rng = np.random.default_rng(seed)
    pc, pv = _kramers(rng, NC), _kramers(rng, NV)
    ec = np.repeat(np.sort(0.40 + 0.08 * rng.random((NK, NC // 2)), axis=1), 2, axis=1)  # Ry
    ev = np.repeat(-np.sort(0.06 * rng.random((NK, NV // 2)), axis=1), 2, axis=1)
    # W(r, r') = W(r', r), real: W_R[M, N, R] = W_R[N, M, -R], so A is Hermitian and B symmetric
    W0 = 0.3 * rng.standard_normal((NMU, NMU) + KGRID)
    W_minus = np.roll(np.flip(W0, axis=(2, 3, 4)), 1, axis=(2, 3, 4))
    W_R = 0.5 * (W0 + np.transpose(W_minus, (1, 0, 2, 3, 4)))
    W_q = np.fft.fftn(W_R, axes=(2, 3, 4), norm="ortho")
    Vh = rng.standard_normal((NMU, NMU)) / NMU
    V = 2.0 * (Vh @ Vh.T) + 0.05 / NMU * np.eye(NMU)                # real symmetric PD
    f = rng.standard_normal((3, 3, NMU))                            # O_alpha(mu) = sum_a f sigma_a
    O = np.einsum("pam,ast->pmst", f, SIGMA)
    v = np.einsum("kcsm,pmst,kvtm->pkcv", np.conj(pc), O, pv)      # <c|O|v>, Hermitian, time-odd
    d_kcv = v / (ec[:, :, None] - ev[:, None, :])[None]             # (3, nk, nc, nv)
    return dict(pc=pc, pv=pv, ec=ec, ev=ev, W_q=W_q, V=V, d_kcv=d_kcv,
                d=np.transpose(d_kcv, (0, 2, 3, 1)))                # (3, nc, nv, nk): solver axes


def _payload(mesh, ops):
    from lxkit import device_put_process_local
    put = lambda a, spec: device_put_process_local(np.asarray(a), NamedSharding(mesh, spec))  # noqa: E731
    return dict(
        psi_c_X=put(ops["pc"], P(None, None, None, "x")), psi_c_Y=put(ops["pc"], P(None, None, None, "y")),
        psi_v_X=put(ops["pv"], P(None, None, None, "x")), psi_v_Y=put(ops["pv"], P(None, None, None, "y")),
        eps_c=put(ops["ec"], P(None, None)), eps_v=put(ops["ev"], P(None, None)),
        W_q=put(ops["W_q"], P("x", "y", None, None, None)), V_q0=put(ops["V"], P("x", "y")),
        nkx=KGRID[0], nky=KGRID[1], nkz=KGRID[2], n_cond=NC, n_val=NV,
        n_cond_pad=NC, n_val_pad=NV, n_rmu=NMU, densified=False)


def _dense(mesh, ops, include_W):
    """The production A and B (N x N, flat (c, v, k)) from the fused pair applier."""
    sh = make_bse_shardings(mesh)
    pair, args = _full_matvec_and_args(_payload(mesh, ops), mesh, sh, include_W=include_W)
    A, B = _materialize_A_B(pair, args, sh, NC, NV, NK)
    assert np.linalg.norm(A - A.conj().T) <= 1e-12 * np.linalg.norm(A)      # the physical structure
    assert np.linalg.norm(B - B.T) <= 1e-12 * np.linalg.norm(B)
    return A, B


def _dipoles(Z, d, sign=-1.0):
    """(n, 3) contraction of Z = [X; Y] (2N, n) columns; ``sign = +1`` is the red twin."""
    X = Z[:N].T.reshape(-1, NC, NV, NK)
    Y = Z[N:].T.reshape(-1, NC, NV, NK)
    if sign < 0:
        return exciton_dipole_projections(X, d, Y=Y)
    return exciton_dipole_projections(X, d) + exciton_dipole_projections(Y, np.conj(d))


def _groups(omega, tol=1e-9):
    """Index groups of (numerically) degenerate roots, in ascending order of omega."""
    order = np.argsort(omega)
    groups, cur = [], [order[0]]
    for i in order[1:]:
        if abs(omega[i] - omega[cur[-1]]) < tol * max(1.0, abs(omega[i])):
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    return groups + [cur]


def _group_strength(Z, d, idx):
    """sum_alpha |o G^-1 o^H| of one eigenspace: o_i = contraction of z_i, G = Z^H Sigma Z.

    Basis-free, so it holds for a general eig's unnormalised, non-orthogonal vectors."""
    Zg = Z[:, idx]
    G = Zg[:N].conj().T @ Zg[:N] - Zg[N:].conj().T @ Zg[N:]
    o = _dipoles(Zg, d)                                              # (n_g, 3)
    return float(sum(abs(o[:, a] @ np.linalg.solve(G, o[:, a].conj())) for a in range(3)))


def _first_moment(omega, Z, d, sign=-1.0):
    return float(np.sum(omega * np.sum(np.abs(_dipoles(Z, d, sign)) ** 2, axis=1)))


def test_coupling_off_equals_tda():
    mesh = _mesh()
    ops = _operands()
    A, _ = _dense(mesh, ops, include_W=True)
    B0 = np.zeros_like(A)
    assert not _h_is_real(A, B0)                     # complex A, B = 0: the pencil
    omega, Z = solve_nontda_definite_pencil(A, B0, N)
    w, U = np.linalg.eigh(0.5 * (A + A.conj().T))
    assert np.max(np.abs(omega - w)) <= 1e-12 * np.max(np.abs(w))
    assert np.max(np.abs(Z[N:])) <= 1e-12
    Xt = U.T.reshape(N, NC, NV, NK)
    tda = exciton_dipole_projections(Xt, ops["d"])
    for g in _groups(w):
        s_full = _group_strength(Z, ops["d"], g)
        s_tda = float(np.sum(np.abs(tda[g]) ** 2))
        assert abs(s_full - s_tda) <= 1e-10 * max(1.0, s_tda)          # K^{-1/2} round-off
    # the same TDA states as a paired vector with Y = 0: the full path reproduces the TDA exactly
    full = exciton_dipole_projections(Xt, ops["d"], Y=np.zeros_like(Xt))
    assert np.array_equal(full, tda)
    om = np.linspace(0.3, 0.7, 41)
    args = (1e-3, 270.0, NK, 1, NS)
    assert np.array_equal(eps2_from_exciton_dipoles(om, w, full, *args),
                          eps2_from_exciton_dipoles(om, w, tda, *args))


def test_f_sum_rule_full_equation():
    mesh = _mesh()
    ops = _operands()
    d = ops["d"]
    dE = (ops["ec"].T[:, None, :] - ops["ev"].T[None, :, :]).reshape(-1)    # flat (c, v, k)
    window = float(np.sum(dE * np.sum(np.abs(d.reshape(3, -1)) ** 2, axis=0)))
    A, B = _dense(mesh, ops, include_W=False)                               # local fields only
    omega, Z = solve_nontda_definite_pencil(A, B, N)
    full = _first_moment(omega, Z, d)
    assert abs(full - window) <= 1e-10 * window, (full, window)
    # the TDA breaks the rule by d^H K^x d (K^x = A - D), the other sign by 2 Im-part terms
    w, U = np.linalg.eigh(0.5 * (A + A.conj().T))
    tda = float(np.sum(w * np.sum(np.abs(exciton_dipole_projections(
        U.T.reshape(N, NC, NV, NK), d)) ** 2, axis=1)))
    Kx = A - np.diag(dE)
    excess = sum(float(np.real(d[a].reshape(-1).conj() @ Kx @ d[a].reshape(-1))) for a in range(3))
    assert abs((tda - window) - excess) <= 1e-10 * window
    assert excess > 1e-3 * window
    twin = _first_moment(omega, Z, d, sign=+1.0)
    assert abs(twin - window) > 1e-3 * window
    # any kernel: the first moment of the paired spectrum is d^H A d + Re(d^H B conj(d))
    A, B = _dense(mesh, ops, include_W=True)
    omega, Z = solve_nontda_definite_pencil(A, B, N)
    moment = sum(float(np.real(d[a].reshape(-1).conj() @ A @ d[a].reshape(-1)
                               + d[a].reshape(-1).conj() @ B @ d[a].reshape(-1).conj()))
                 for a in range(3))
    assert abs(_first_moment(omega, Z, d) - moment) <= 1e-10 * abs(moment)


def test_time_reversal_partner_roots_carry_equal_strength():
    mesh = _mesh()
    ops = _operands()
    d = ops["d"]
    A, B = _dense(mesh, ops, include_W=True)
    H = np.block([[A, B], [-B.conj(), -A.conj()]])
    lam, Zg = np.linalg.eig(H)
    assert np.max(np.abs(lam.imag)) <= 1e-10 * np.max(np.abs(lam.real))
    lam = lam.real
    pos = [g for g in _groups(lam) if lam[g[0]] > 0]
    neg = [g for g in _groups(lam) if lam[g[0]] < 0]
    assert len(pos) == len(neg)
    neg_at = np.array([lam[g[0]] for g in neg])
    partner = [neg[int(np.argmin(np.abs(neg_at + lam[g[0]])))] for g in pos]
    assert max(abs(lam[g[0]] + lam[h[0]]) for g, h in zip(pos, partner)) <= 1e-10
    assert all(len(g) == len(h) for g, h in zip(pos, partner))
    s_pos = np.array([_group_strength(Zg, d, g) for g in pos])
    s_neg = np.array([_group_strength(Zg, d, h) for h in partner])
    assert np.max(np.abs(s_pos - s_neg)) <= 1e-9 * np.max(s_pos)
    omega, Z = solve_nontda_definite_pencil(A, B, N)
    s_pen = np.array([_group_strength(Z, d, g) for g in _groups(omega)])
    assert s_pen.shape == s_pos.shape and np.max(np.abs(s_pen - s_pos)) <= 1e-9 * np.max(s_pos)


def test_production_route_on_mesh():
    mesh = _mesh()
    ops = _operands()
    n_eig = 12
    omega, evecs, _ = solve_bse_nontda_sharded(_payload(mesh, ops), mesh, n_eig=n_eig)
    assert isinstance(evecs.sharding, NamedSharding)
    assert tuple(evecs.sharding.spec) == (None, None, "x", "y", None)     # Davidson's root layout
    host = np.asarray(evecs)
    X, Y = host[:, 0], host[:, 1]
    norm = (np.sum(np.abs(X.reshape(n_eig, -1)) ** 2, axis=1)
            - np.sum(np.abs(Y.reshape(n_eig, -1)) ** 2, axis=1))
    assert np.max(np.abs(norm - 1.0)) <= 1e-10
    want = exciton_dipole_projections(X, ops["d"], Y=Y)
    # the dipole block committed on the transition axes, as the driver's window dipoles are
    from lxkit import device_put_process_local
    d_block = device_put_process_local(build_dipole_vector_bse(ops["d_kcv"]),
                                       NamedSharding(mesh, P(None, "x", "y", None)))
    got = exciton_dipoles_distributed(evecs, d_block, n_eig)
    assert np.max(np.abs(got - want)) <= 1e-12 * np.max(np.abs(want))


def test_real_product_route_multiplets():
    rng = np.random.default_rng(3)
    n = 24
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    e = np.sort(0.4 + 0.2 * rng.random(n))
    b = 0.01 * rng.standard_normal(n)
    e[3], b[3] = e[2], b[2]                           # one exactly degenerate pair of H
    A = (Q * e) @ Q.T
    B = (Q * b) @ Q.T
    S = rng.standard_normal((n, n))
    assert _h_is_real(A, B) and not _h_is_real(A + 1e-3j * (S - S.T), B)
    omega, Z = solve_nontda_product(A, B, n)
    om_p, _ = solve_nontda_definite_pencil(A.astype(complex), B.astype(complex), n)
    assert np.max(np.abs(omega - om_p)) <= 1e-12
    G = Z[:n].conj().T @ Z[:n] - Z[n:].conj().T @ Z[n:]
    assert np.max(np.abs(G - np.eye(n))) <= 1e-10
    H = np.block([[A, B], [-B, -A]])
    assert np.max(np.abs(H @ Z - Z * omega[None, :])) <= 1e-10


def _deck(tmp_path, lines):
    path = tmp_path / "full.in"
    path.write_text("[cohsex]\nsys_dim = 3\nnval = 5\nncond = 5\nnumber_bands = 100\n"
                    "centroids_file = centroids_frac.txt\n"
                    "number_val_bands_fine = 4\nnumber_cond_bands_fine = 4\n"
                    + "".join(f"{line}\n" for line in lines))
    return str(path)


def test_parse_accepts_full_bse_with_dipoles(tmp_path):
    bse_jax = import_bse_jax()
    _, args = bse_jax.parse_args(["-i", _deck(tmp_path, [
        "full_bse = true", "dipole_file = dipole.h5", "write_eigenvectors = -1"])])
    assert args.tda is False and args.dipole is not None
    assert bse_jax._spectrum_settings(args) is not None
    with pytest.raises(SystemExit):
        bse_jax.parse_args(["-i", _deck(tmp_path, [
            "full_bse = true", "dipole_file = dipole.h5", "haydock", "number_iterations = 10"])])


def test_asymmetric_coupling_block_is_refused():
    """``GATE nontda_coupling_symmetric``: B != B^T is refused by both dense solves, not symmetrised."""
    rng = np.random.default_rng(7)
    n = 24
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = (Q * np.sort(0.4 + 0.2 * rng.random(n))) @ Q.T
    S = rng.standard_normal((n, n))
    B = 0.01 * (S + S.T) / np.sqrt(n)                         # real symmetric, H real
    R = rng.standard_normal((n, n))
    R = (R - R.T) / np.sqrt(n)                                # antisymmetric
    for solve in (solve_nontda_definite_pencil, solve_nontda_product):
        solve(A.astype(complex), B.astype(complex), 4)                      # symmetric: accepted
        solve(A.astype(complex), (B + 1e-9 * R).astype(complex), 4)         # below the gate: accepted
        with pytest.raises(ValueError, match="GATE nontda_coupling_symmetric") as exc:
            solve(A.astype(complex), (B + 1e-3 * R).astype(complex), 4)
        assert "got:" in str(exc.value) and "want:" in str(exc.value)


# ==========================================================================
# Source: tests/test_bse_full_davidson_cpu.py
# ==========================================================================
import logging
import os
import re

import numpy as np
import pytest

jax = pytest.importorskip("jax")
h5py = pytest.importorskip("h5py")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

from bse import bse_io, bse_solve, bse_nontda, bse_stack_matvec, bse_window  # noqa: E402
from tests._wave_fixtures import import_bse_jax  # noqa: E402
from bse.absorption_common import (build_dipole_vector_bse, exciton_dipole_projections,  # noqa: E402
                                   exciton_dipoles_distributed)
from bse.bse_nontda import (_full_matvec_and_args, _materialize_A_B, refuse_unconverged_davidson,  # noqa: E402
                            solve_bse_nontda_sharded)
from bse.bse_ring_comm import make_bse_shardings  # noqa: E402
from tests import bse_full_oracle as orc  # noqa: E402
from tests._wave_fixtures import toy_bse_deck as _toy_deck  # noqa: E402


N_EIG = 8
ROOT_TOL = 1e-8                    # Ry, against the dense route
RY_MEV = 13605.6980659

#: The Tamm-Dancoff default route on this payload (1x1 mesh, 8 roots + 8 margin, ``max_iter = 64``),
#: recorded at the base commit of this branch (b66181c, JAX 0.12 CPU, before any change here).
TDA_BASELINE = {
    "roots": [0.4012768911428358, 0.40657190506810853, 0.40805524399724896, 0.4086414601978401,
              0.4095790248183601, 0.4114727008394151, 0.4127210510168713, 0.41385265338381444],
    "iterations": 14, "matvecs": 207, "restarts": 3}


def _mesh__bse_full_davidson(side):
    if jax.device_count() < side * side:
        pytest.skip("four host devices required (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(jax.devices()[:side * side]).reshape(side, side), ("x", "y"))


@pytest.fixture(scope="module")
def ops():
    return _operands()


@pytest.fixture(scope="module")
def dense(ops):
    """Per mesh side: the dense route's roots and vectors, and the blocks it assembles."""
    out = {}
    for side in (1, 2):
        if jax.device_count() < side * side:
            continue
        mesh = _mesh__bse_full_davidson(side)
        omega, evecs, _ = solve_bse_nontda_sharded(_payload(mesh, ops), mesh, n_eig=N_EIG)
        sh = make_bse_shardings(mesh)
        pair, args = _full_matvec_and_args(_payload(mesh, ops), mesh, sh, include_W=True)
        A, B = _materialize_A_B(pair, args, sh, NC, NV, NK)
        out[side] = {"omega": np.asarray(omega), "evecs": np.asarray(evecs), "A": A, "B": B}
    return out


def _columns(evecs):
    """Host ``(n, 2, nc, nv, nk)`` pairs as ``X``, ``Y`` of shape (N, n)."""
    host = np.asarray(evecs)
    n = host.shape[0]
    return host[:, 0].reshape(n, N).T, host[:, 1].reshape(n, N).T


def _davidson(mesh, ops, **kw):
    omega, evecs, n_iter = solve_bse_nontda_sharded(_payload(mesh, ops), mesh, n_eig=N_EIG,
                                                    solver="davidson", **kw)
    return np.asarray(omega), evecs, int(n_iter), dict(bse_nontda.LAST_DAVIDSON)


# ---------------------------------------------------------------------------
# 1. the route against the dense solve, 1x1 and 2x2
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("side", (1, 2))
def test_davidson_route_matches_dense(ops, dense, side):
    mesh = _mesh__bse_full_davidson(side)
    ref = dense[side]
    omega, evecs, n_iter, run = _davidson(mesh, ops)
    info = run["info"]
    err = float(np.max(np.abs(omega - ref["omega"])))
    assert omega.shape == (N_EIG,) and np.all(np.diff(omega) >= 0)
    assert err <= ROOT_TOL, err
    assert isinstance(evecs.sharding, NamedSharding)
    assert tuple(evecs.sharding.spec) == (None, None, "x", "y", None)       # the dense route's layout
    assert evecs.shape == (N_EIG, 2, NC, NV, NK) and n_iter == info["iterations"]
    X, Y = _columns(evecs)
    gram = float(np.max(np.abs(orc.sigma_gram(X, Y) - np.eye(N_EIG))))
    resid = float(np.max(orc.eigpair_residuals(ref["A"], ref["B"], omega, X, Y)))
    assert gram <= 1e-10 and info["sigma_err"] <= 1e-10
    assert resid <= 1e-5                                                     # the 0.01 meV stop: 7.3e-7 Ry
    assert info["status_name"] == "CONVERGED" and info["n_unstable"] == 0 and run["n_special"] == 0
    k_min = float(np.linalg.eigvalsh(orc.bse_K(ref["A"], ref["B"]))[0])
    assert k_min * (1 - 1e-9) <= info["lam_min"] <= 2.0 * k_min             # an upper bound of lam_min(K)
    assert info["metric_asym"] <= 1e-12
    print(f"MEASURED davidson route {side}x{side}: max|omega - dense| = {err:.3e} Ry, Sigma Gram {gram:.1e}, "
          f"eigenpair residual {resid:.1e}, {info['iterations']} iterations, {info['pair_calls']} pair calls "
          f"({info['pair_calls'] / N_EIG:.1f} per root), {info['restarts']} restarts, lam_min "
          f"{info['lam_min']:.6f} Ry (lam_min(K) {k_min:.6f} Ry)", flush=True)

    # a tight stop: X and Y themselves against the dense route's (fix each state's phase)
    omega_t, evecs_t, _, run_t = _davidson(mesh, ops, davidson_tol_mev=1e-7)
    Xt, Yt = _columns(evecs_t)
    Xd, Yd = _columns(ref["evecs"])
    assert np.max(np.abs(np.diff(ref["omega"]))) > 0 and np.min(np.diff(ref["omega"])) > 1e-4   # no multiplet
    phase = np.sum(Xd.conj() * Xt, axis=0) - np.sum(Yd.conj() * Yt, axis=0)                     # <dense|Sigma|dav>
    assert np.max(np.abs(np.abs(phase) - 1.0)) <= 1e-10
    dX = float(np.max(np.abs(Xt - Xd * phase[None, :])))
    dY = float(np.max(np.abs(Yt - Yd * phase[None, :])))
    err_t = float(np.max(np.abs(omega_t - ref["omega"])))
    print(f"MEASURED davidson route {side}x{side}, 1e-7 meV stop: max|omega - dense| = {err_t:.3e} Ry, "
          f"max|X - X_dense| = {dX:.2e}, max|Y - Y_dense| = {dY:.2e} (largest |Y| {np.max(np.abs(Yd)):.2e}), "
          f"{run_t['info']['pair_calls']} pair calls", flush=True)
    assert err_t <= 1e-10 and dX <= 1e-8 and dY <= 1e-8
    # the per-state dipoles through the production contraction equal the host contraction
    from lxkit import device_put_process_local
    d_block = device_put_process_local(build_dipole_vector_bse(ops["d_kcv"]),
                                       NamedSharding(mesh, P(None, "x", "y", None)))
    got = exciton_dipoles_distributed(evecs_t, d_block, N_EIG)
    host = np.asarray(evecs_t)
    want = exciton_dipole_projections(host[:, 0], ops["d"], Y=host[:, 1])
    assert np.max(np.abs(got - want)) <= 1e-12 * np.max(np.abs(want))
    dense_d = exciton_dipole_projections(ref["evecs"][:, 0], ops["d"], Y=ref["evecs"][:, 1])
    assert np.max(np.abs(np.abs(got) - np.abs(dense_d))) <= 1e-7 * np.max(np.abs(dense_d))


def test_route_options_are_honoured(ops, dense):
    """Each option the route reads changes the run and not the answer; W off follows ``include_W``."""
    mesh = _mesh__bse_full_davidson(2)
    ref = dense[2]["omega"]
    base = _davidson(mesh, ops)[3]["info"]
    runs = {
        "bare diagonal": dict(davidson_precond="bare"),
        "capacity 96": dict(davidson_m_max=96),
        "margin 2": dict(davidson_margin=2),
        "margin locked at 1 meV": dict(davidson_margin_tol_mev=1.0),
        "eps shift 1e-5": dict(davidson_eps_shift_Ry=1e-5),
        "no random starts": dict(davidson_n_random_init=0),
    }
    for name, kw in runs.items():
        omega, _, _, run = _davidson(mesh, ops, **kw)
        info = run["info"]
        assert np.max(np.abs(omega - ref)) <= ROOT_TOL, name
        print(f"MEASURED option {name}: {info['iterations']} iterations, {info['pair_calls']} pair calls, "
              f"{info['restarts']} restarts, block {info['n_block']}, capacity {info['capacity']}", flush=True)
        runs[name] = info
    assert runs["capacity 96"]["capacity"] == 96 < base["capacity"] == 160
    assert runs["capacity 96"]["restarts"] > base["restarts"]
    assert runs["margin 2"]["n_block"] == N_EIG + 2 and base["n_block"] == N_EIG + 8
    assert runs["margin locked at 1 meV"]["pair_calls"] < base["pair_calls"]
    assert runs["bare diagonal"]["pair_calls"] != base["pair_calls"]
    # W off: the route applies the operator of include_W = False (the dense route's, not the W roots)
    omega_rpa, *_ = _davidson(mesh, ops, include_W=False)
    dense_rpa, _, _ = solve_bse_nontda_sharded(_payload(mesh, ops), mesh, n_eig=N_EIG, include_W=False)
    assert np.max(np.abs(omega_rpa - np.asarray(dense_rpa))) <= ROOT_TOL
    assert np.max(np.abs(np.asarray(dense_rpa) - ref)) > 1e-4


def test_padded_window_stays_on_the_physical_transitions(ops):
    """Three conduction bands padded to four on the 2x2 mesh (zero orbitals, the loader's 1e3 Ry
    sentinel energy): the start block has no weight on the pad, the solve never puts any there, and
    the roots are the dense route's."""
    mesh = _mesh__bse_full_davidson(2)

    def padded():
        data = _payload(mesh, dict(ops, pc=np.concatenate([ops["pc"][:, :3], np.zeros_like(ops["pc"][:, :1])], axis=1),
                                   ec=np.concatenate([ops["ec"][:, :3], np.full((NK, 1), 1.0e3)], axis=1)))
        return dict(data, n_cond=3)

    dense_omega, dense_evecs, _ = solve_bse_nontda_sharded(padded(), mesh, n_eig=N_EIG)
    omega, evecs, _ = solve_bse_nontda_sharded(padded(), mesh, n_eig=N_EIG, solver="davidson")
    info = bse_nontda.LAST_DAVIDSON["info"]
    err = float(np.max(np.abs(np.asarray(omega) - np.asarray(dense_omega))))
    host = np.asarray(evecs)
    print(f"MEASURED padded window (3 of 4 conduction bands physical): max|omega - dense| = {err:.3e} Ry, "
          f"largest pad amplitude {np.max(np.abs(host[:, :, 3])):.1e}, {info['pair_calls']} pair calls, "
          f"lam_min {info['lam_min']:.6f} Ry", flush=True)
    assert err <= ROOT_TOL
    assert np.max(np.abs(host[:, :, 3])) == 0.0                              # exactly zero on the pad
    assert np.max(np.abs(np.asarray(dense_evecs)[:, :, 3])) <= 1e-12
    X, Y = _columns(evecs)
    assert np.max(np.abs(orc.sigma_gram(X, Y) - np.eye(N_EIG))) <= 1e-10
    assert info["lam_min"] < 1.0                                             # the pad's 1e3 Ry never entered


# ---------------------------------------------------------------------------
# 2. the preconditioner's diagonal
# ---------------------------------------------------------------------------

def test_preconditioner_diagonal_is_the_diagonal_of_the_full_operator(ops, dense):
    from bse.bse_davidson_helpers import (bse_pair_diagonal_precond, build_bse_exact_diagonal,
                                          w_q0_for_precond)
    mesh = _mesh__bse_full_davidson(2)
    sh = make_bse_shardings(mesh)
    data = _payload(mesh, ops)
    w_q0 = w_q0_for_precond(data)
    assert w_q0 is w_q0_for_precond(data) and w_q0.shape == (24, 24)         # stashed once
    pair, args = _full_matvec_and_args(data, mesh, sh, include_W=True)
    diag_sh = NamedSharding(mesh, P("x", "y", None))
    D = build_bse_exact_diagonal(args[4], args[5], args[0], args[3], w_q0, args[1], args[2], args[7], NK,
                                 sharding=diag_sh, memo=False)
    A, B = dense[2]["A"], dense[2]["B"]
    D_host = np.asarray(D).reshape(-1)
    assert np.max(np.abs(D_host - np.real(np.diag(A)))) <= 1e-12 * np.max(np.abs(np.diag(A)))
    H = orc.bse_H(A, B)
    assert np.max(np.abs(np.diag(H) - np.concatenate([D_host, -D_host]))) <= 1e-12       # [D; -D]: B adds nothing
    with pytest.raises(ValueError, match="already been consumed"):
        w_q0_for_precond({"W_q": None})
    # the paired division, Eq. (6): t_X = R_X / (D - omega + eps), t_Y = -R_Y / (D + omega + eps)
    pre = bse_pair_diagonal_precond(args[4], args[5], epsilon_shift=1e-3, sharding=diag_sh, diag_H=D)
    rng = np.random.default_rng(0)
    RX, RY = (rng.standard_normal((2, NC, NV, NK)) + 1j * rng.standard_normal((2, NC, NV, NK)) for _ in range(2))
    om = np.array([0.40 + 0.0j, 0.05j])
    tX, tY = pre.apply(pre.data, jnp.asarray(RX), jnp.asarray(RY), jnp.asarray(om))
    Dh = np.asarray(D)[None]
    assert np.max(np.abs(np.asarray(tX) - RX / (Dh - om[:, None, None, None] + 1e-3))) <= 1e-13
    assert np.max(np.abs(np.asarray(tY) + RY / (Dh + om[:, None, None, None] + 1e-3))) <= 1e-13
    bare = bse_pair_diagonal_precond(args[4], args[5], epsilon_shift=0.0, sharding=diag_sh)
    dE = np.asarray(args[4]).T[:, None, :] - np.asarray(args[5]).T[None, :, :]
    tX, _ = bare.apply(bare.data, jnp.asarray(RX), jnp.asarray(RY), jnp.asarray(om))
    assert np.max(np.abs(np.asarray(tX) - RX / (dE[None] - om[:, None, None, None]))) <= 1e-13


# ---------------------------------------------------------------------------
# 3. call counts, and the Tamm-Dancoff default route
# ---------------------------------------------------------------------------

def _tda(ops):
    """The Tamm-Dancoff default route on a 1x1 mesh: roots and ``solvers.davidson.LAST_RUN`` counts."""
    from solvers.davidson import LAST_RUN
    mesh = _mesh__bse_full_davidson(1)
    ev, vec, n_iter = bse_solve.solve_bse_sharded(_payload(mesh, ops), mesh, n_eig=N_EIG, max_iter=64)
    return np.asarray(ev), {"iterations": int(n_iter), "matvecs": int(LAST_RUN["mv"][0]),
                            "restarts": int(LAST_RUN["restarts"])}, vec


def test_tamm_dancoff_default_route_is_untouched(ops):
    """Same roots as before this branch (``TDA_BASELINE``), at no more than 1.5x its recorded cost (the
    counts were recorded on one machine; the roots are what the route must reproduce)."""
    ev, counts, vec = _tda(ops)
    assert np.max(np.abs(ev - np.array(TDA_BASELINE["roots"]))) <= 1e-10
    for key in ("iterations", "matvecs", "restarts"):
        assert counts[key] <= 1.5 * TDA_BASELINE[key], (key, counts)
    assert vec.shape == (N_EIG, 1, NC, NV, NK)                                # X only, as before
    # the default arguments still dispatch the Tamm-Dancoff Davidson, and the library's full default
    # is dense (the drivers' input-key default is davidson)
    import inspect
    sig = inspect.signature(bse_solve.solve_bse_sharded).parameters
    assert sig["tda"].default is True and "solver_kind" not in sig
    assert sig["full_solver"].default == "dense" and sig["full_on_indefinite"].default == "refuse"


def test_pair_calls_per_root_table(ops, dense, caplog):
    """Pair calls per root: this route and the Tamm-Dancoff Davidson."""
    caplog.set_level(logging.INFO)
    rows = []
    for side in (1, 2):
        mesh = _mesh__bse_full_davidson(side)
        _, _, _, run = _davidson(mesh, ops)
        rows.append((f"SP Davidson {side}x{side}, defaults", run["info"]["pair_calls"],
                     f"{run['info']['iterations']} iterations, {run['info']['restarts']} restarts"))
    ev, counts, _ = _tda(ops)
    rows.append(("TD Davidson 1x1, defaults (A applications)", counts["matvecs"],
                 f"{counts['iterations']} iterations, {counts['restarts']} restarts"))
    for name, calls, note in rows:
        print(f"MEASURED calls | {name} | {calls} | {calls / N_EIG:.1f} per root | {note}", flush=True)
    by = {name: calls for name, calls, _ in rows}
    spd, td = by["SP Davidson 1x1, defaults"], by["TD Davidson 1x1, defaults (A applications)"]
    # cost bounds at 1.5x the counts recorded on one machine (436 pair calls here, 207 Tamm-Dancoff applications)
    assert spd <= 1.5 * 436 and td <= 1.5 * 207, (spd, td)
    assert by["SP Davidson 2x2, defaults"] <= 1.5 * 436


# ---------------------------------------------------------------------------
# 4. gates and their red twins
# ---------------------------------------------------------------------------

def test_iteration_cap_refuses(ops):
    mesh = _mesh__bse_full_davidson(2)
    bse_nontda.LAST_DAVIDSON.clear()
    with pytest.raises(RuntimeError, match="GATE nontda_davidson_converged") as exc:
        _davidson(mesh, ops, davidson_max_iter=3)
    assert not bse_nontda.LAST_DAVIDSON                                      # nothing recorded as a result
    # red twin: the same route without the cap returns (test_davidson_route_matches_dense)


def test_stop_line_gate_predicates():
    """``refuse_unconverged_davidson`` on the solver's ``info``: a pass and its two refusals."""
    from solvers.bse_sp_davidson import CONVERGED, STALLED
    info = dict(status=CONVERGED, status_name="CONVERGED", n_tested=4, iterations=9, pair_calls=120,
                restarts=1, residuals=np.full(6, 1e-9), converged=np.ones(6, bool), lam_min=0.3,
                sigma_err=2e-15)
    line = refuse_unconverged_davidson(info, n_eig=4, tol_mev=0.01, budget=50)
    assert isinstance(line, str) and "4/4" in line
    with pytest.raises(RuntimeError, match="GATE nontda_davidson_converged"):
        refuse_unconverged_davidson(dict(info, status=STALLED, status_name="STALLED",
                                         converged=np.array([1, 1, 0, 1, 1, 1], bool)),
                                    n_eig=4, tol_mev=0.01, budget=50)
    with pytest.raises(RuntimeError, match="GATE nontda_davidson_converged"):
        refuse_unconverged_davidson(dict(info, sigma_err=1e-3), n_eig=4, tol_mev=0.01, budget=50)
    with pytest.raises(RuntimeError, match="GATE nontda_davidson_converged"):
        refuse_unconverged_davidson(dict(info, sigma_err=float("nan")), n_eig=4, tol_mev=0.01, budget=50)


def _patched_applier(monkeypatch, change):
    """``build_bse_stack_pair_matvec`` whose applier adds ``change(X, s)`` to its output."""
    orig = bse_stack_matvec.build_bse_stack_pair_matvec

    def build(*a, **kw):
        pair = orig(*a, **kw)

        def changed(X, s, *args):
            out = pair(X, s, *args)
            return out + change(X, jnp.asarray(s)).astype(out.dtype)
        return changed

    monkeypatch.setattr(bse_stack_matvec, "build_bse_stack_pair_matvec", build)


def test_non_symmetric_coupling_block_refuses(ops, monkeypatch):
    mesh = _mesh__bse_full_davidson(2)
    rng = np.random.default_rng(1)
    S = rng.standard_normal((N, N))
    Rasym = jnp.asarray(0.05 * (S - S.T) / np.sqrt(N))                      # B -> B + R, R^T = -R
    _patched_applier(monkeypatch, lambda X, s: (
        s.reshape((-1,) + (1,) * 3) * (jnp.conj(X).reshape(X.shape[0], -1) @ Rasym.T).reshape(X.shape)))
    with pytest.raises(ValueError, match="GATE sp_davidson_operator") as exc:
        _davidson(mesh, ops)
    msg = str(exc.value)
    asym = float(re.search(r"got: ([0-9.]+e[+-]\d+) relative", msg).group(1))
    print(f"MEASURED broken-B refusal: Re(P^H M P) asymmetry {asym:.3e} (gate 1e-08)", flush=True)
    assert asym > 1e-4
    # red twin: the unpatched applier measures round-off (test_davidson_route_matches_dense)


@pytest.fixture(scope="module")
def unstable(dense):
    """The payload's blocks with ``A -> A - sigma``: ``K`` gets one negative eigenvalue, -2e-4 Ry."""
    A, B = dense[2]["A"], dense[2]["B"]
    k = np.linalg.eigvalsh(orc.bse_K(A, B))
    sigma = float(k[0]) + 2e-4
    assert k[1] - sigma > 1e-3                                              # exactly one negative eigenvalue
    ref = orc.reference_roots(A - sigma * np.eye(N), B)
    assert ref["definite"] is False and ref["imag"].shape == (1,)
    return {"sigma": sigma, "ref": ref, "k_min": -2e-4}


def test_unstable_reference_state_refuses_then_continues(ops, unstable, monkeypatch, caplog):
    bse_jax = import_bse_jax()
    mesh = _mesh__bse_full_davidson(2)
    sigma, ref = unstable["sigma"], unstable["ref"]
    _patched_applier(monkeypatch, lambda X, s: -sigma * X)                  # A -> A - sigma
    # default: refuse, with the measured margin and the key that continues
    with pytest.raises(ValueError, match="GATE sp_davidson_definite") as exc:
        _davidson(mesh, ops)
    msg = str(exc.value)
    lam = float(re.search(r"lam_min = (-?[0-9.]+e[+-]\d+)", msg).group(1))
    assert unstable["k_min"] * (1 + 1e-6) <= lam <= 0.0
    # continue: the positive roots, and the imaginary one kept aside
    caplog.set_level(logging.INFO)
    omega, evecs, _, run = _davidson(mesh, ops, on_indefinite="continue")
    info = run["info"]
    err = float(np.max(np.abs(omega - ref["omega"][:N_EIG])))
    gamma = complex(run["omega_ry"][0])
    err_im = abs(gamma.imag - ref["imag"][0])
    print(f"MEASURED unstable payload: lam_min(K) = {unstable['k_min']:.1e} Ry, refused at lam_min = {lam:.3e} Ry; "
          f"continued: unstable root {gamma.imag * RY_MEV:.6f} i meV (dense eig {ref['imag'][0] * RY_MEV:.6f} i, "
          f"error {err_im:.2e} Ry), positive roots within {err:.2e} Ry of the dense eig, "
          f"{info['pair_calls']} pair calls, lam_min {info['lam_min']:.3e} Ry", flush=True)
    assert err <= ROOT_TOL and err_im <= ROOT_TOL and abs(gamma.real) <= 1e-9
    assert run["n_special"] == 1 and info["n_unstable"] == 1 and info["n_negative"] == 0
    assert omega.dtype == np.float64 and np.all(omega > 0) and np.all(np.diff(omega) >= 0)
    X, Y = _columns(evecs)
    assert np.max(np.abs(orc.sigma_gram(X, Y) - np.eye(N_EIG))) <= 1e-9
    special = run["special_vectors"]
    assert special.shape == (1, 2, NC, NV, NK) and tuple(special.sharding.spec) == (None, None, "x", "y", None)
    xs, ys = _columns(special)
    assert abs(np.vdot(xs, xs) - np.vdot(ys, ys)) <= 1e-6                    # zero Sigma norm
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "unstable root 1" in text and "the reference state is not a minimum" in text
    line, rows = bse_jax._full_davidson_report()                            # the driver's RESULTS rows
    assert rows[0][0] == "stability" and "NOT positive definite" in rows[0][1] and len(rows) == 2
    assert rows[1][0] == "unstable root 1" and f"{gamma.imag * RY_MEV:+.6f} i meV" in rows[1][1]
    assert "not written" in rows[1][1] and line == run["line"]
    # a block with no room for the unstable root next to n_eig positive ones refuses
    with pytest.raises(RuntimeError, match="GATE nontda_davidson_block"):
        _davidson(mesh, ops, on_indefinite="continue", davidson_margin=0)
    # red twin of the refusal: the unshifted payload is positive definite and returns
    # (test_davidson_route_matches_dense, same default)


def test_options_the_route_cannot_honour_refuse(ops):
    mesh = _mesh__bse_full_davidson(1)
    cases = [("dense", dict(davidson_tol_mev=0.02), "davidson_tol_mev (read by solver='davidson')"),
             ("dense", dict(on_indefinite="continue"), "on_indefinite (read by solver='davidson')"),
             ("dense", dict(davidson_margin=2), "davidson_margin (read by solver='davidson')"),
             ("davidson", dict(mf_n_keep=24), "mf_n_keep (an option of the retired matrix-free route)")]
    for solver, kw, want in cases:
        with pytest.raises(ValueError, match="GATE nontda_route_option"):
            solve_bse_nontda_sharded(_payload(mesh, ops), mesh, n_eig=N_EIG, solver=solver, **kw)
    with pytest.raises(ValueError, match="GATE nontda_route_option"):
        solve_bse_nontda_sharded(_payload(mesh, ops), mesh, n_eig=N_EIG, solver="davidson", davidson_tolmev=1.0)
    with pytest.raises(ValueError, match="GATE nontda_route_option"):
        solve_bse_nontda_sharded(_payload(mesh, ops), mesh, n_eig=N_EIG, solver="lanczos")
    # The matrix-free Lanczos was retired (2026-11-27): its name is an unknown solver now.
    with pytest.raises(ValueError, match="GATE nontda_route_option: solver is not a full-BSE route"):
        solve_bse_nontda_sharded(_payload(mesh, ops), mesh, n_eig=N_EIG, solver="matrixfree")
    # through solve_bse_sharded: a solver name that is neither full route refuses.  (The Olsen
    # correction and a kept W_R, refused until 2026-11-27, are honoured: test_olsen_* below.)
    with pytest.raises(ValueError, match="GATE nontda_route_option"):
        bse_solve.solve_bse_sharded(_payload(mesh, ops), mesh, n_eig=N_EIG, tda=False,
                                      full_solver="lanczos")
    with pytest.raises(ValueError, match="GATE nontda_route_option"):
        bse_solve.solve_bse_sharded(_payload(mesh, ops), mesh, n_eig=N_EIG, tda=False,
                                      full_on_indefinite="continue")


def test_olsen_correction_gives_the_same_roots(ops, dense):
    """``davidson_olsen``: the correction ``t - eps u`` with ``z^H Sigma (t - eps u) = 0``.  The roots
    are the dense route's with it, at the default shift and at a shift a thousand times smaller
    (where the plain diagonal correction collapses onto the Ritz pair); a kept ``W_R`` is honoured."""
    mesh = _mesh__bse_full_davidson(2)
    want = dense[2]["omega"]
    base = _davidson(mesh, ops)
    rows = [("no Olsen, eps 1e-3", base)]
    for label, kw in (("Olsen, eps 1e-3", dict(davidson_olsen=True)),
                      ("Olsen, eps 1e-6", dict(davidson_olsen=True, davidson_eps_shift_Ry=1e-6)),
                      ("no Olsen, eps 1e-6", dict(davidson_eps_shift_Ry=1e-6))):
        rows.append((label, _davidson(mesh, ops, **kw)))
    for label, (omega, _, _, last) in rows:
        assert np.max(np.abs(omega - want)) <= 1e-8, label
        print(f"\nMEASURED {label}: {last['info']['iterations']} iterations, "
              f"{last['info']['pair_calls']} pair calls")
    # the Olsen direction has no Sigma-component along the Ritz pair (the kernel's own algebra)
    from solvers.bse_sp_davidson import sp_diagonal_precond
    rng = np.random.default_rng(3)
    shape = (3, 4, 5)
    cplx = lambda: jax.numpy.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))  # noqa: E731
    X, Y, RX, RY = cplx(), cplx(), cplx(), cplx()
    D = jax.numpy.asarray(0.5 + rng.random(shape[1:]))
    om = jax.numpy.asarray([0.1, 0.2, 0.3], dtype=complex)
    tX, tY = sp_diagonal_precond(epsilon_shift=1e-3, olsen=True)(D, RX, RY, om, X, Y)
    sigma = np.sum(np.conj(X) * tX, axis=(1, 2)) - np.sum(np.conj(Y) * tY, axis=(1, 2))
    assert np.max(np.abs(np.asarray(sigma))) <= 1e-12
    pX, pY = sp_diagonal_precond(epsilon_shift=1e-3)(D, RX, RY, om)
    plain = np.sum(np.conj(X) * pX, axis=(1, 2)) - np.sum(np.conj(Y) * pY, axis=(1, 2))
    assert np.min(np.abs(np.asarray(plain))) > 1e-3                         # red twin
    # keep_W_R: both full routes leave W_R on the payload
    payload = _payload(mesh, ops)
    bse_solve.solve_bse_sharded(payload, mesh, n_eig=N_EIG, tda=False, full_solver="davidson",
                                  keep_W_R=True, davidson_olsen=True)
    assert payload.get("W_R") is not None and payload.get("W_q") is None


# ---------------------------------------------------------------------------
# 5. the driver
# ---------------------------------------------------------------------------

def test_full_bse_driver_default_is_the_davidson_library_default_is_dense(ops, dense):
    bse_jax = import_bse_jax()
    mesh = _mesh__bse_full_davidson(2)
    bse_nontda.LAST_DAVIDSON.clear()
    ev, vec, n_iter = bse_solve.solve_bse_sharded(_payload(mesh, ops), mesh, n_eig=N_EIG, tda=False)
    assert np.array_equal(np.asarray(ev), dense[2]["omega"]) and int(n_iter) == 0
    assert np.array_equal(np.asarray(vec), dense[2]["evecs"])
    assert not bse_nontda.LAST_DAVIDSON                                      # no Davidson ran
    _, args = bse_jax.parse_args(["-i", _toy_deck(["full_bse = true"])])
    assert args.full_bse_solver == "davidson" and args.full_bse_instability == "refuse"
    assert _parse(["full_bse = true", "full_bse_solver = dense"]).full_bse_solver == "dense"
    # through solve_bse_sharded the new route gives the route's own result
    ev_d, vec_d, n_it = bse_solve.solve_bse_sharded(
        _payload(mesh, ops), mesh, n_eig=N_EIG, tda=False, full_solver="davidson", max_iter=64)
    assert np.max(np.abs(np.asarray(ev_d) - dense[2]["omega"])) <= ROOT_TOL and int(n_it) > 0
    assert bse_nontda.LAST_DAVIDSON["info"]["iterations"] == int(n_it)


def _parse(lines):
    bse_jax = import_bse_jax()
    return bse_jax.parse_args(["-i", _toy_deck(lines)])[1]


def test_input_keys_and_what_they_refuse(capsys):
    bse_jax = import_bse_jax()
    full = ["full_bse = true", "full_bse_solver = davidson"]
    dense = ["full_bse = true", "full_bse_solver = dense"]
    # the Davidson is the default: the keys it reads are accepted without naming it
    dflt = _parse(["full_bse = true", "davidson_olsen = true", "davidson_margin = 4",
                   "solver_max_iter = 50", "full_bse_instability = continue"])
    assert (dflt.full_bse_solver, dflt.davidson_margin, dflt.max_lanczos_iter) == ("davidson", 4, 50)
    args = _parse(full + ["full_bse_instability = continue", "davidson_margin = 4", "davidson_m_max = 200",
                          "davidson_precond = bare", "davidson_eps_shift = 1e-4", "davidson_olsen = true",
                          "davidson_margin_tol_mev = 1", "davidson_tol_mev = 0.005", "solver_max_iter = 50"])
    assert (args.tda, args.full_bse_solver, args.full_bse_instability) == (False, "davidson", "continue")
    assert (args.davidson_margin, args.davidson_m_max, args.davidson_precond) == (4, 200, "bare")
    assert args.davidson_olsen is True                  # read by the full Davidson since 2026-11-27
    refused = [
        (dense + ["davidson_olsen = true"], "set full_bse_solver = davidson for the full-BSE Davidson"),
        (dense + ["solver_max_iter = 50"], "the dense solve has no iteration"),
        (dense + ["full_bse_instability = continue"],
         "`full_bse_instability` is read by full_bse_solver = davidson only"),
        (dense + ["davidson_margin = 4"], "set full_bse_solver = davidson for the full-BSE Davidson"),
        (["full_bse_solver = davidson"], "`full_bse_solver` is read with full_bse = true only"),
        (["full_bse_instability = continue"], "`full_bse_instability` is read with full_bse = true only"),
        (["full_bse = true", "full_bse_solver = lanczos"], "takes one of dense, davidson"),
        (["feast = true", "full_bse = true", "full_bse_solver = davidson"],
         "GATE bse_retired_key: `feast` selected"),
        (full + ["haydock", "dipole_file = dipole.h5"], "it needs the TDA"),
    ]
    for lines, want in refused:
        with pytest.raises(SystemExit):
            _parse(lines)
        assert want in capsys.readouterr().err, lines
    # the keys are registered where the GW input reader looks
    from gw.gw_config import BSE_DECK_KEYS
    assert {"full_bse_solver", "full_bse_instability"} <= set(BSE_DECK_KEYS) & set(bse_jax.BSE_KEYS)


def test_settings_rows_and_size_refusal_name_the_solver_that_runs():
    bse_jax = import_bse_jax()
    def rows(lines):
        return {r.key: r for r in bse_jax.settings_rows(_parse(lines), source=lambda *keys: "deck")}
    dav = rows(["full_bse = true", "full_bse_solver = davidson"])
    assert dav["full_bse"].value == "on" and "solver" not in dav
    assert dav["full_bse_solver"].value == "davidson"
    assert "structure-preserving Davidson" in dav["full_bse_solver"].effect
    assert "paired as [D; -D]" in dav["full_bse_solver"].effect and "dense" not in dav["full_bse_solver"].value
    assert dav["davidson_tol_mev"].value == "0.01"
    assert dav["full_bse_instability"].value == "refuse" and "refuses" in dav["full_bse_instability"].effect
    cont = rows(["full_bse = true", "full_bse_solver = davidson", "full_bse_instability = continue"])
    assert "continues" in cont["full_bse_instability"].effect
    assert rows(["full_bse = true"])["full_bse_solver"].value == "davidson"  # the default
    dense_rows = rows(["full_bse = true", "full_bse_solver = dense"])        # unchanged
    assert dense_rows["solver"].value == "dense" and "full_bse_solver" not in dense_rows
    assert "davidson_tol_mev" not in dense_rows and "full_bse_instability" not in dense_rows
    tda = rows([])                                                           # unchanged
    assert tda["solver"].value == "davidson" and "exact diagonal preconditioner" in tda["solver"].effect
    assert "full_bse_solver" not in tda and "full_bse_instability" not in tda
    # the dense size refusal names the route that has no size limit
    with pytest.raises(ValueError, match="_DENSE_N_MAX"):
        bse_nontda.refuse_dense_window(8, 8, 512, _mesh__bse_full_davidson(1))
    # and the Davidson route is not stopped by it before the load
    loads = []

    def stub_loader(*a, **k):
        loads.append(1)
        raise KeyError("the stubbed loader was reached")

    real, real_find = bse_io.load_bse_data_from_restart_sharded, bse_jax._find_restart_file
    bse_io.load_bse_data_from_restart_sharded = stub_loader
    bse_jax._find_restart_file = lambda path: path
    try:
        with pytest.raises(ValueError, match="_DENSE_N_MAX"):
            bse_jax._preview_lanczos("toy.in", NV, NC, n_eig=N_EIG, tda=False, kgrid=(16, 16, 2),
                                     full_bse_solver="dense")
        assert loads == []                                                 # the dense gate fires before it
        with pytest.raises(KeyError, match="the stubbed loader was reached"):
            bse_jax._preview_lanczos("toy.in", NV, NC, n_eig=N_EIG, tda=False, kgrid=(16, 16, 2),
                                     full_bse_solver="davidson")
        assert loads == [1]                                                  # no size gate on the Davidson
    finally:
        bse_io.load_bse_data_from_restart_sharded, bse_jax._find_restart_file = real, real_find


def _fake_wfn(path):
    with h5py.File(path, "w") as f:
        f["mf_header/versionnumber"] = np.int32(1)
        f["mf_header/crystal/celvol"] = 270.1
        k = f.create_group("mf_header/kpoints")
        k["nrk"], k["rk"] = np.int32(NK), np.zeros((NK, 3))
        k["el"], k["kgrid"] = np.zeros((1, NK, 8)), np.array([2, 2, 2], np.int32)
        k["nspinor"], k["nspin"] = np.int32(2), np.int32(1)


def _drive(tmp, mesh, ops, monkeypatch, lines, **kw):
    """``bse_jax._preview_lanczos`` in ``tmp`` with the loader, the restart lookup, the WFN path and
    the BerkeleyGW root files stubbed; returns the files written."""
    bse_jax = import_bse_jax()
    args = _parse(["full_bse = true", "write_eigenvectors = -1"] + lines)
    _fake_wfn(os.path.join(tmp, "WFN.h5"))
    monkeypatch.setattr(bse_io, "load_bse_data_from_restart_sharded", lambda restart, **k: _payload(mesh, ops))
    monkeypatch.setattr(bse_jax, "_find_restart_file", lambda path: path)
    monkeypatch.setattr(bse_jax, "create_mesh_2d", lambda: mesh)
    monkeypatch.setattr(bse_jax, "_write_all_roots", lambda *a, **k: ["eigenvalues.dat"])
    monkeypatch.setattr(bse_window, "_parse_wfn_path", lambda path: os.path.join(tmp, "WFN.h5"))
    monkeypatch.chdir(tmp)
    bse_jax._preview_lanczos(
        args.input, NV, NC, n_eig=N_EIG, write_eigs=args.write_eigs, tda=args.tda,
        davidson_tol_mev=args.davidson_tol_mev, davidson_margin=args.davidson_margin,
        davidson_m_max=args.davidson_m_max, davidson_precond=args.davidson_precond,
        full_bse_solver=args.full_bse_solver, full_bse_instability=args.full_bse_instability, **kw)
    return sorted(os.listdir(tmp))


def _read_pairs(path):
    """Eigenvalues (eV) and the ``X``, ``Y`` datasets as complex (n, nk, nc, nv) arrays."""
    with h5py.File(path, "r") as f:
        ev = f["exciton_data/eigenvalues"][()]
        X = f["exciton_data/eigenvectors"][()]
        Y = f["exciton_data/eigenvectors_deexcitation"][()]
        use_tda = int(f["exciton_header/params/use_tda"][()])
    return ev, (X[0, ..., 0, 0] + 1j * X[0, ..., 0, 1]), (Y[0, ..., 0, 0] + 1j * Y[0, ..., 0, 1]), use_tda


def test_driver_writes_both_halves_and_says_what_runs(ops, monkeypatch, tmp_path, caplog):
    bse_jax = import_bse_jax()
    mesh = _mesh__bse_full_davidson(2)
    caplog.set_level(logging.INFO)
    out = {}
    for solver in ("davidson", "dense"):
        tmp = tmp_path / solver
        tmp.mkdir()
        caplog.clear()
        files = _drive(str(tmp), mesh, ops, monkeypatch, [f"full_bse_solver = {solver}"])
        assert "eigenvectors.h5" in files
        out[solver] = (*_read_pairs(str(tmp / "eigenvectors.h5")), " ".join(r.getMessage() for r in caplog.records))
    ev_dav, X, Y, use_tda, text = out["davidson"]
    ev_dense, Xd, Yd, _, text_dense = out["dense"]
    assert use_tda == 0 and X.shape == (N_EIG, NK, NC, NV) and Y.shape == X.shape
    assert np.max(np.abs(ev_dav - ev_dense)) <= ROOT_TOL * 13.6056980659
    flat = lambda a: a.reshape(N_EIG, -1)                                    # noqa: E731
    norm = np.sum(np.abs(flat(X)) ** 2, axis=1) - np.sum(np.abs(flat(Y)) ** 2, axis=1)
    assert np.max(np.abs(norm - 1.0)) <= 1e-10 and np.max(np.abs(Y)) > 1e-4   # Y is there, and normalised
    overlap = np.abs(np.sum(flat(Xd).conj() * flat(X), axis=1) - np.sum(flat(Yd).conj() * flat(Y), axis=1))
    assert np.max(np.abs(overlap - 1.0)) <= 1e-6                             # the same states as the dense file
    # the run header and the stop line name the solver that ran
    assert "Structure-preserving Davidson diagonalization" in text
    assert "structure-preserving Davidson: 8 roots (+8 margin)" in text
    assert "128 states (mesh 2x2)" in text
    assert "full-BSE Davidson converged: 8/8 roots with residual < 0.01 meV" in text
    assert "pair calls" in text and "dense full-BSE solve" not in text
    assert "Dense full-BSE diagonalization" in text_dense
    assert "dense full-BSE solve (128 states, K z = omega Sigma z)" in text_dense
    assert "Davidson" not in text_dense.replace("the Davidson settings are not read", "")
    line, rows = bse_jax._full_davidson_report()
    assert line.startswith("full-BSE Davidson converged") and rows[0][0] == "stability"
    assert "positive definite" in rows[0][1] and "NOT" not in rows[0][1] and len(rows) == 1


def test_eps_shift_zero_and_the_iteration_cap_reach_the_solver_as_written(ops, monkeypatch, tmp_path):
    """Two settings the driver used to change without a word: ``davidson_eps_shift = 0`` became
    1e-3 Ry, and ``block_size`` divided the iteration cap of solvers that have no Lanczos block
    (retired 2026-11-27 with the block Lanczos)."""
    bse_jax = import_bse_jax()
    mesh = _mesh__bse_full_davidson(1)
    seen = {}

    class Stop(Exception):
        pass

    def capture(data, mesh_xy, **kw):
        seen.clear()
        seen.update(kw)
        raise Stop()

    monkeypatch.setattr(bse_solve, "solve_bse_sharded", capture)
    with pytest.raises(Stop):
        _drive(str(tmp_path), mesh, ops, monkeypatch, ["full_bse_solver = davidson"],
               davidson_eps_shift=0.0)
    assert seen["davidson_eps_shift_Ry"] == 0.0
    with pytest.raises(Stop):
        _drive(str(tmp_path), mesh, ops, monkeypatch, ["full_bse_solver = davidson"])
    assert seen["davidson_eps_shift_Ry"] == 1e-3                       # the default, when not named
    # the Tamm-Dancoff Davidson gets its whole cap
    args = _parse([])
    with pytest.raises(Stop):
        bse_jax._preview_lanczos(args.input, NV, NC, n_eig=N_EIG, tda=True, max_lanczos_iter=40)
    assert seen["max_iter"] == 40


def test_capped_driver_run_refuses_before_writing(ops, monkeypatch, tmp_path):
    mesh = _mesh__bse_full_davidson(2)
    with pytest.raises(RuntimeError, match="GATE nontda_davidson_converged"):
        _drive(str(tmp_path), mesh, ops, monkeypatch, ["full_bse_solver = davidson"], max_lanczos_iter=2)
    assert sorted(os.listdir(tmp_path)) == ["WFN.h5"]                        # nothing was written


# ==========================================================================
# Source: tests/test_bse_full_sharded_cpu.py
# ==========================================================================
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.sharding import NamedSharding, PartitionSpec  # noqa: E402

from bse.bse_nontda import (_full_matvec_and_args, _materialize_A_B,  # noqa: E402
                            solve_bse_nontda_sharded)
from bse.bse_ring_comm import make_bse_shardings  # noqa: E402
from tests import bse_full_oracle as orc  # noqa: E402

N_EIG__bse_full_sharded = 8
ROOT_TOL__bse_full_sharded = 1e-8           # Ry, the Davidson's roots against the dense route's

def _solve(mesh, ops, solver, **kw):
    """Roots (Ry) and ``(n_eig, 2, nc, nv, nk)`` host vectors of one solve on a fresh payload.

    The payload is fresh because the solve donates ``W_q``.
    """
    omega, evecs, _ = solve_bse_nontda_sharded(_payload(mesh, ops), mesh, n_eig=N_EIG__bse_full_sharded,
                                               solver=solver, **kw)
    return np.asarray(omega), evecs


@pytest.fixture(scope="module")
def mesh():
    m = _mesh()
    assert tuple(m.devices.shape) == (2, 2)
    return m


@pytest.fixture(scope="module")
def ops__bse_full_sharded():
    return _operands()


@pytest.fixture(scope="module")
def dense_ref(mesh, ops__bse_full_sharded):
    """Dense route's roots, and the oracle's roots from independently assembled A and B."""
    omega, evecs = _solve(mesh, ops__bse_full_sharded, "dense")
    sh = make_bse_shardings(mesh)
    pair, args = _full_matvec_and_args(_payload(mesh, ops__bse_full_sharded), mesh, sh, include_W=True)
    A, B = _materialize_A_B(pair, args, sh, NC, NV, NK)
    return {"omega": omega, "A": A, "B": B, "ref": orc.reference_roots(A, B, n_eig=N_EIG__bse_full_sharded)}


def test_no_docstring_claims_a_mesh_refusal():
    """The routes are not refused on a sharded mesh, so no text of the module says they are."""
    import inspect
    from bse import bse_nontda
    src = inspect.getsource(bse_nontda)
    flat = " ".join(src.replace("#", " ").split())
    for stale in ("refuses on a sharded", "REFUSES on a sharded", "refuses on a sharded mesh today",
                  "has no bse_jax flag and refuses"):
        assert stale not in flat, f"stale mesh-refusal claim in bse_nontda: {stale!r}"


def test_davidson_follows_include_w_and_refuses_unknown_options(mesh, ops__bse_full_sharded, dense_ref):
    """``include_W = False`` reaches the pair applier on the 2x2 mesh (the Davidson's roots equal the
    dense route's, not the W ones); a misspelled option refuses instead of being swallowed."""
    omega_dv, _ = _solve(mesh, ops__bse_full_sharded, "davidson", include_W=False)
    omega_dn, _ = _solve(mesh, ops__bse_full_sharded, "dense", include_W=False)
    err = float(np.max(np.abs(omega_dv - omega_dn)))
    shift = float(np.max(np.abs(omega_dn - dense_ref["omega"])))
    print(f"MEASURED include_W=False 2x2: max|davidson - dense| = {err:.3e} Ry; W shifts the roots by "
          f"{shift:.3e} Ry", flush=True)
    assert shift > 1e-4, "the W term must matter here, or this test checks nothing"
    assert err <= ROOT_TOL__bse_full_sharded
    with pytest.raises(ValueError, match="unknown option") as exc:
        _solve(mesh, ops__bse_full_sharded, "davidson", davidson_m_maxx=56)
    assert "davidson_m_maxx" in str(exc.value)


def test_oracle_assembles_the_sharded_pair_applier(mesh, ops__bse_full_sharded, dense_ref):
    """Identity columns through the 2x2 fused pair applier give ``A = A^H``, ``B = B^T``, the dense roots."""
    sh = make_bse_shardings(mesh)
    pair, args = _full_matvec_and_args(_payload(mesh, ops__bse_full_sharded), mesh, sh, include_W=True)
    from lxkit import device_put_process_local

    def apply(X, s):
        """``pair(X, s)`` on the mesh: sign vector, X on the transition axes, result gathered."""
        b = X.shape[0]
        Xs = device_put_process_local(np.asarray(X, dtype=np.complex128), sh.X)
        out = pair(Xs, jnp.full((b,), float(s)), *args)
        to_host = jax.jit(lambda a: a, out_shardings=NamedSharding(mesh, PartitionSpec()))
        return np.asarray(to_host(out).addressable_data(0))

    A, B = orc.assemble_dense_ab(apply, (NC, NV, NK), chunk=32)
    orc.assert_bse_structure(A, B, tol=1e-12)
    assert np.max(np.abs(A - dense_ref["A"])) <= 1e-12 * np.max(np.abs(dense_ref["A"]))
    assert np.max(np.abs(B - dense_ref["B"])) <= 1e-12 * np.max(np.abs(dense_ref["B"]))
    # the kappa-metric symmetry Re(u^H F(x)) = Re(x^H F(u)) on the sharded applier, measured here
    rng = np.random.default_rng(5)
    u, x = (rng.standard_normal((1, NC, NV, NK)) + 1j * rng.standard_normal((1, NC, NV, NK))
            for _ in range(2))
    Fu, Fx = apply(u, 1.0).reshape(-1), apply(x, 1.0).reshape(-1)
    s_ab, s_ba = np.real(u.reshape(-1).conj() @ Fx), np.real(x.reshape(-1).conj() @ Fu)
    sym = abs(s_ab - s_ba) / max(abs(s_ab), abs(s_ba))
    print(f"MEASURED kappa-metric symmetry of the sharded pair applier (random probes): {sym:.3e}", flush=True)
    assert sym <= 1e-12
    ref = orc.reference_roots(A, B, n_eig=N_EIG__bse_full_sharded)
    assert ref["definite"]
    assert np.max(np.abs(ref["omega"] - dense_ref["omega"])) <= ROOT_TOL__bse_full_sharded
    assert np.max(orc.eigpair_residuals(A, B, ref["omega"], ref["X"], ref["Y"])) <= 1e-10
