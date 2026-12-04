"""Wave 4 Worker B regression tests: BSE Davidson/solvers & head/wing/dipole optimizations.

Runs on both CPU (1 or 4 emulated devices) and P=4 multi-GPU meshes.
Covers:
1. AST gate: zero ``jax.jit(lambda ...)`` across all 14 owned modules.
2. TDA Davidson (``davidson_fixed`` + ``davidson``): conditional ``project``
   skip on non-restart/exit steps, batched host gather, numerical parity.
3. Full-BSE structure-preserving Davidson (``bse_sp_davidson``): lazy restart
   rotation, donated ``ortho``/``apply``, Olsen fused reductions, unpaired
   ``basis.orthogonalize`` CGS2, parity against dense reference.
4. BSE helpers, GMRES, non-TDA, QP rotation, loading: real-arithmetic exact
   diagonal parity, AOT compile reuse (``ensure_W_R``, ``qp_window_dipoles``),
   BLAS ``tensordot`` GMRES/Arnoldi projection, fused ``w_q_reciprocity``,
   2-eigh ``solve_nontda_product``, 2x faster ``_source_band_matrices``,
   zero-compile ``no_w_operand``.
5. Head / wing / dipole systemic optimizations: zero-copy ``finite_q0_epsinv_head``,
   O(N_body) photon wing fold ``_fold_photon_q0_from_yw`` vs dense, factored
   3-pass vs 9-pass photon low-rank updates, JIT-fused & donated rank-1 head
   injection, ``HeadSigmaDiag.on_shell`` exact derivative reuse, sharded
   ``project_head_response`` and ``independent_particle_head`` parity.
"""
from __future__ import annotations

import ast
import os
import pathlib

import runtime  # noqa: F401  (must precede numpy/scipy/jax)

import numpy as np
import pytest

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local, gather_to_host, resolve_mesh


_REPO = pathlib.Path(__file__).resolve().parents[1]
_OWNED_MODULES = (
    "src/solvers/bse_sp_davidson.py",
    "src/solvers/davidson_fixed.py",
    "src/solvers/davidson.py",
    "src/solvers/subspace_numerics.py",
    "src/bse/bse_davidson_helpers.py",
    "src/bse/bse_solve.py",
    "src/bse/bse_gmres.py",
    "src/bse/bse_nontda.py",
    "src/bse/bse_qp_rotation.py",
    "src/bse/bse_loading.py",
    "src/bse/bse_head.py",
    "src/bse/head_resolvent.py",
    "src/bse/dump_window_dipoles.py",
    "src/gw/head_correction.py",
)


@pytest.fixture(scope="module")
def mesh() -> Mesh:
    """Use the live P=4 communicator mesh on GPU, or the square host mesh on CPU."""
    if os.environ.get("JAX_PLATFORMS", "").strip().lower() == "cpu":
        jax.config.update("jax_enable_x64", True)
        return resolve_mesh()
    stack = runtime.initialize_communicator_stack()
    jax.config.update("jax_enable_x64", True)
    return stack.mesh


def _is_jit_lambda(node: ast.Call) -> bool:
    fn = node.func
    is_jit = (
        (isinstance(fn, ast.Attribute) and fn.attr == "jit")
        or (isinstance(fn, ast.Name) and fn.id == "jit")
    )
    if not is_jit or not node.args:
        return False
    return isinstance(node.args[0], ast.Lambda)


def test_zero_jit_lambda_across_owned_modules():
    """No owned module may construct an uncacheable ``jax.jit(lambda ...)``."""
    offenders = []
    for rel in _OWNED_MODULES:
        tree = ast.parse((_REPO / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _is_jit_lambda(node):
                offenders.append(f"{rel}:{node.lineno}")
    assert not offenders, f"found jax.jit(lambda ...) in owned modules: {offenders}"


def test_davidson_fixed_restarts_and_batched_gather_parity(mesh):
    """Conditional ``subspace.project`` and batched host gather match dense eigh."""
    from solvers.davidson import davidson, LAST_RUN
    from solvers.davidson_fixed import CONVERGED

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nc, nv, nk = 2 * px, 2 * py, 4
    N = nc * nv * nk
    rng = np.random.default_rng(101)
    A = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    H = 0.02 * (A + A.conj().T) + np.diag(np.linspace(0.5, 4.0, N))
    ref_w = np.linalg.eigvalsh(H)

    sh_vec = NamedSharding(mesh, P(None, "x", "y", None))
    rep = NamedSharding(mesh, P())
    H_dev = device_put_process_local(H, rep)
    diag_dev = device_put_process_local(
        np.real(np.diag(H)).reshape(nc, nv, nk), NamedSharding(mesh, P("x", "y", None)))

    n_eig = 4
    n_solve = 6
    X0 = rng.standard_normal((n_solve, nc, nv, nk)) + 1j * rng.standard_normal((n_solve, nc, nv, nk))
    X0_dev = device_put_process_local(X0, sh_vec)

    def apply_H(data, V):
        return (V.reshape(V.shape[0], -1) @ data[0].T).reshape(V.shape)

    def precond(data, R, lam, _X):
        denom = data[1][None] - lam[:, None, None, None] + 1e-3
        return R / jnp.where(jnp.abs(denom) < 1e-12, 1e-12, denom)

    # Moderate capacity exercises both non-restart growth and multiple Ritz restarts.
    vals, vecs = davidson(
        apply_H, n_eig=n_solve, n_converge=n_eig, precond_fn=precond, X0=X0_dev,
        data=(H_dev, diag_dev), m_max=3 * n_solve, max_iter=150, tol=1e-10,
        lock_converged=True, verbose=False,
    )
    assert LAST_RUN["status"] == CONVERGED
    assert LAST_RUN["restarts"] >= 1
    np.testing.assert_allclose(vals[:n_eig], ref_w[:n_eig], rtol=1e-10, atol=1e-10)
    # Check residuals explicitly on device/host.
    V_host = np.asarray(gather_to_host(vecs))[:n_eig].reshape(n_eig, N)
    resid = np.linalg.norm(H @ V_host.T - V_host.T * vals[:n_eig][None, :], axis=0)
    assert np.max(resid) < 1e-8


def test_sp_davidson_paired_olsen_and_unpaired_parity(mesh):
    """Paired (with Olsen & lazy rotation) and unpaired (in-place CGS2) match dense pencil."""
    from solvers import bse_sp_davidson as spd
    from bse.bse_nontda import solve_nontda_definite_pencil

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nc, nv, nk = 2 * px, 2 * py, 3
    N = nc * nv * nk
    rng = np.random.default_rng(202)
    Ar = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    A = 0.02 * (Ar + Ar.conj().T) + np.diag(np.linspace(0.6, 3.0, N))
    Br = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    B = 0.01 * (Br + Br.T)  # complex symmetric

    n_eig, margin = 3, 2
    n_block = n_eig + margin
    ref_om, _ = solve_nontda_definite_pencil(A, B, n_eig)

    sh_vec = NamedSharding(mesh, P(None, "x", "y", None))
    sh_diag = NamedSharding(mesh, P("x", "y", None))
    rep = NamedSharding(mesh, P())
    A_dev = device_put_process_local(A, rep)
    B_dev = device_put_process_local(B, rep)
    D_dev = device_put_process_local(np.real(np.diag(A)).reshape(nc, nv, nk), sh_diag)
    X0 = rng.standard_normal((n_block, nc, nv, nk)) + 1j * rng.standard_normal((n_block, nc, nv, nk))
    X0_dev = device_put_process_local(X0, sh_vec)

    def apply_pair(data, X, s):
        flat = X.reshape(X.shape[0], -1)
        out = flat @ data[0].T + s[:, None] * (jnp.conj(flat) @ data[1].T)
        return out.reshape(X.shape)

    divide_olsen = spd.sp_diagonal_precond(epsilon_shift=1e-3, olsen=True)
    om_p, _, _, info_p = spd.sp_davidson(
        apply_pair, X0_dev,
        precondition=lambda d, RX, RY, om, X, Y: divide_olsen(d[2], RX, RY, om, X, Y),
        precondition_vectors=True,
        data=(A_dev, B_dev, D_dev),
        n_converge=n_eig, capacity=6 * n_block, max_iter=200, tol=1e-9,
        verbose=False,
    )
    assert info_p["status_name"] == "CONVERGED"
    assert info_p["sigma_err"] < 1e-10
    np.testing.assert_allclose(np.real(om_p[:n_eig]), ref_om, rtol=1e-9, atol=1e-9)

    # Unpaired mode: K = [[A, B], [B*, A*]]
    K = np.block([[A, B], [B.conj(), A.conj()]])
    K_dev = device_put_process_local(K, rep)
    divide_u = spd.sp_diagonal_precond(epsilon_shift=1e-3, olsen=False)

    def apply_K(data, Z):
        flat = Z.reshape(Z.shape[0], -1)
        return (flat @ data[0].T).reshape(Z.shape)

    om_u, _, _, info_u = spd.sp_davidson(
        apply_K, X0_dev, paired=False,
        precondition=lambda d, RX, RY, om: divide_u((d[1], d[1]), RX, RY, om),
        data=(K_dev, D_dev),
        n_converge=n_eig, capacity=12 * n_block, max_iter=200, tol=1e-9,
        verbose=False,
    )
    assert info_u["status_name"] == "CONVERGED"
    assert info_u["sigma_err"] < 1e-10
    np.testing.assert_allclose(np.real(om_u[:n_eig]), ref_om, rtol=1e-9, atol=1e-9)

    # Verify _projected_step(..., compute_rotation=False) skips rotation SVD identically.
    Mr = np.real(A[:12, :12])
    Mr = 0.5 * (Mr + Mr.T) + 2.0 * np.eye(12)
    S = rng.standard_normal((12, 12))
    S = 0.5 * (S - S.T)
    full = spd._projected_step(Mr, S, 4, 24, solve_indefinite=False, compute_rotation=True)
    norot = spd._projected_step(Mr, S, 4, 24, solve_indefinite=False, compute_rotation=False)
    np.testing.assert_array_equal(full[0], norot[0])
    np.testing.assert_array_equal(full[1], norot[1])
    np.testing.assert_array_equal(full[2], norot[2])
    assert np.all(norot[3] == 0.0) and int(norot[4][3]) == 0
    np.testing.assert_array_equal(full[5], norot[5])


def test_exact_diagonal_real_arithmetic_and_precond_reuse(mesh):
    """Real-arithmetic W_q0 contraction in exact diagonal matches complex path to 1e-14."""
    from bse.bse_davidson_helpers import (
        build_bse_exact_diagonal, bse_diagonal_precond,
        occupation_diagonal, occupation_start_block,
    )

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nk, nc, nv, ns, nmu = 4, 2 * px, 2 * py, 2, 4 * max(px, py)
    rng = np.random.default_rng(303)
    cplx = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)

    eps_c = device_put_process_local(
        0.5 + np.arange(nc)[None, :] * 0.1 + 0.01 * rng.random((nk, nc)),
        NamedSharding(mesh, P()))
    eps_v = device_put_process_local(
        -0.5 - np.arange(nv)[None, :] * 0.1 - 0.01 * rng.random((nk, nv)),
        NamedSharding(mesh, P()))
    psi_c = device_put_process_local(cplx(nk, nc, ns, nmu), NamedSharding(mesh, P(None, None, None, "x")))
    psi_v = device_put_process_local(cplx(nk, nv, ns, nmu), NamedSharding(mesh, P(None, None, None, "y")))
    W_raw = cplx(nmu, nmu)
    W_q0 = device_put_process_local(0.5 * (W_raw + W_raw.conj().T), NamedSharding(mesh, P("x", "y")))
    V_raw = cplx(nmu, nmu)
    V_q0 = device_put_process_local(0.5 * (V_raw + V_raw.conj().T), NamedSharding(mesh, P("x", "y")))
    M = device_put_process_local(cplx(nk, nc, nv, nmu), NamedSharding(mesh, P(None, "x", "y", None)))
    dsh = NamedSharding(mesh, P("x", "y", None))

    d_real = build_bse_exact_diagonal(
        eps_c, eps_v, psi_c, psi_v, W_q0, M, V_q0, nk, sharding=dsh, memo=False, complex_out=False)
    d_cplx = build_bse_exact_diagonal(
        eps_c, eps_v, psi_c, psi_v, W_q0, M, V_q0, nk, sharding=dsh, memo=False, complex_out=True)
    np.testing.assert_allclose(
        np.asarray(gather_to_host(d_real)),
        np.real(np.asarray(gather_to_host(d_cplx))),
        rtol=1e-13, atol=1e-13,
    )

    # Preconditioner apply function is a module-scope partial (same underlying jit).
    p1 = bse_diagonal_precond(eps_c, eps_v, sharding=dsh, diag_H=d_real, olsen=True)
    p2 = bse_diagonal_precond(eps_c, eps_v, sharding=dsh, diag_H=d_real, olsen=True)
    assert p1.apply.func is p2.apply.func

    # Occupation helpers work cleanly without jit(lambda).
    w_host = np.ones((nc, nv, nk), dtype=np.float64)
    w_host[0, 0, 0] = 0.0
    w_dev = device_put_process_local(w_host, dsh)
    od = occupation_diagonal(d_real, eps_c, eps_v, w_dev, sharding=dsh)
    assert float(np.asarray(gather_to_host(od))[0, 0, 0]) > 100.0
    X0 = occupation_start_block(
        eps_c, eps_v, w_dev, n_rows=2, n_cond=nc, n_val=nv,
        mesh=mesh, sharding=NamedSharding(mesh, P(None, "x", "y", None)))
    X0_h = np.asarray(gather_to_host(X0))
    assert np.all(X0_h[:, 0, 0, 0] == 0.0)


def test_gmres_tensordot_projection_and_w_ifft_cache(mesh):
    """GMRES BLAS tensordot projection solves to 1e-10 and ensure_W_R caches AOT compile."""
    from bse.bse_gmres import (
        _compiled_donated_w_ifft, _gmres_solve_core,
        ensure_W_R, harvest_spectral_deflation,
    )
    from bse.bse_loading import no_w_operand

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])

    # no_w_operand produces exact zero tile without compiling a jit.
    nw = no_w_operand(mesh)
    assert nw.shape == (px, py, 1, 1, 1)
    assert np.all(np.asarray(gather_to_host(nw)) == 0.0)

    # ensure_W_R(consume_W_q=True) caches compiled executable across repeated calls.
    nmu = 4 * max(px, py)
    rng = np.random.default_rng(404)
    W_host = rng.standard_normal((nmu, nmu, 2, 2, 2)) + 1j * rng.standard_normal((nmu, nmu, 2, 2, 2))
    sh_w = NamedSharding(mesh, P("x", "y", None, None, None))
    d_borrow = {"W_q": device_put_process_local(W_host, sh_w)}
    ensure_W_R(d_borrow, True, mesh, consume_W_q=False)

    _compiled_donated_w_ifft.cache_clear()
    d_own1 = {"W_q": device_put_process_local(W_host, sh_w)}
    ensure_W_R(d_own1, True, mesh, consume_W_q=True)
    assert _compiled_donated_w_ifft.cache_info().misses == 1
    d_own2 = {"W_q": device_put_process_local(W_host, sh_w)}
    ensure_W_R(d_own2, True, mesh, consume_W_q=True)
    assert _compiled_donated_w_ifft.cache_info().hits >= 1
    np.testing.assert_allclose(
        np.asarray(gather_to_host(d_own2["W_R"])),
        np.asarray(gather_to_host(d_borrow["W_R"])),
        rtol=1e-13, atol=1e-13,
    )

    # GMRES + Arnoldi spectral deflation on a small complex linear system.
    nc, nv, nk = 2 * px, 2 * py, 2
    N = nc * nv * nk
    H_mat = 0.05 * (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
    H_mat = 0.5 * (H_mat + H_mat.conj().T) + np.diag(np.linspace(1.0, 3.0, N))
    b_host = rng.standard_normal((1, nc, nv, nk)) + 1j * rng.standard_normal((1, nc, nv, nk))
    z = 0.3 + 0.2j
    x_exact = np.linalg.solve(z * np.eye(N) - H_mat, b_host.reshape(N)).reshape(b_host.shape)

    rep = NamedSharding(mesh, P())
    sh_x = NamedSharding(mesh, P(None, "x", "y", None))
    sh_d = NamedSharding(mesh, P("x", "y", None))
    H_dev = device_put_process_local(H_mat, rep)
    diag_dev = device_put_process_local(np.diag(H_mat).reshape(nc, nv, nk), sh_d)
    b_dev = device_put_process_local(b_host, sh_x)

    def matvec(x, H_op):
        return (x.reshape(1, -1) @ H_op.T).reshape(x.shape)

    deflation, _ = harvest_spectral_deflation(
        matvec, diag_dev, z, (H_dev,), b_dev, n_arnoldi=6, rank=2)

    @jax.jit
    def run_gmres(b_, d_, z_, ops_, defl_):
        return _gmres_solve_core(matvec, b_, d_, z_, ops_, 40, 1e-11, deflation=defl_)

    x_dev, iters = run_gmres(b_dev, diag_dev, np.complex128(z), (H_dev,), deflation)
    np.testing.assert_allclose(
        np.asarray(gather_to_host(x_dev)), x_exact, rtol=1e-10, atol=1e-10)
    assert int(gather_to_host(iters)) < 40


def test_nontda_reciprocity_product_and_qp_rotation_optimizations(mesh):
    """Fused w_q_reciprocity, 2-eigh solve_nontda_product, _source_band_matrices & AOT cache."""
    from bse.bse_nontda import (
        _eye_chunk, solve_nontda_definite_pencil, solve_nontda_product, w_q_reciprocity,
    )
    from bse.bse_qp_rotation import (
        _compiled_qp_dipole_program, _source_band_matrices, qp_window_dipoles,
    )

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    rng = np.random.default_rng(505)

    # w_q_reciprocity matches explicit NumPy formula.
    nmu = 2 * max(px, py)
    W_np = rng.standard_normal((nmu, nmu, 3, 2, 2)) + 1j * rng.standard_normal((nmu, nmu, 3, 2, 2))
    W_dev = device_put_process_local(W_np, NamedSharding(mesh, P("x", "y", None, None, None)))
    W_mq = np.roll(np.flip(W_np, axis=(2, 3, 4)), shift=(1, 1, 1), axis=(2, 3, 4))
    ref_rec = float(np.max(np.abs(W_np - np.conj(W_mq))) / np.max(np.abs(W_np)))
    assert abs(w_q_reciprocity(W_dev) - ref_rec) < 1e-14

    # _eye_chunk matches np.eye slice.
    full_eye = np.eye(24, dtype=np.complex128).reshape(24, 2, 3, 4)
    np.testing.assert_array_equal(_eye_chunk(5, 7, 24, 2, 3, 4), full_eye[5:12])

    # solve_nontda_product (2 eighs) matches definite pencil and refuses indefinite A-B & A+B.
    N = 16
    Ar = rng.standard_normal((N, N))
    A = 0.05 * (Ar + Ar.T) + np.diag(np.linspace(1.0, 3.0, N))
    Br = rng.standard_normal((N, N))
    B = 0.02 * (Br + Br.T)
    om_prod, Z_prod = solve_nontda_product(A, B, 5)
    om_pen, _ = solve_nontda_definite_pencil(A, B, 5)
    np.testing.assert_allclose(om_prod, om_pen, rtol=1e-12, atol=1e-12)
    gram = Z_prod[:N].conj().T @ Z_prod[:N] - Z_prod[N:].conj().T @ Z_prod[N:]
    np.testing.assert_allclose(gram, np.eye(5), atol=1e-12)
    with pytest.raises(ValueError, match=r"\(A-B\) not positive definite"):
        solve_nontda_product(A, A + 0.5 * np.eye(N), 3)
    with pytest.raises(ValueError, match=r"\(A\+B\) not positive definite"):
        solve_nontda_product(A, -A - 0.5 * np.eye(N), 3)

    # _source_band_matrices matches explicit einsum for ns=1 and ns=2.
    rep = NamedSharding(mesh, P())
    sh_psi = NamedSharding(mesh, P(None, None, None, "x"))
    for ns in (1, 2):
        pv = rng.standard_normal((2, 3, ns, nmu)) + 1j * rng.standard_normal((2, 3, ns, nmu))
        pc = rng.standard_normal((2, 4, ns, nmu)) + 1j * rng.standard_normal((2, 4, ns, nmu))
        S_dev, Sz_dev = _source_band_matrices(
            device_put_process_local(pv, sh_psi),
            device_put_process_local(pc, sh_psi),
            replicated=rep,
        )
        psi = np.concatenate([pv, pc], axis=1)
        sig = np.array([1.0, -1.0]) if ns == 2 else np.ones((ns,))
        S_ref = np.einsum("kmsu,knsu->kmn", psi.conj(), psi)
        Sz_ref = np.einsum("kmsu,s,knsu->kmn", psi.conj(), sig, psi)
        np.testing.assert_allclose(np.asarray(gather_to_host(S_dev)), S_ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(gather_to_host(Sz_dev)), Sz_ref, rtol=1e-13, atol=1e-13)

    # qp_window_dipoles caches its AOT compiled executable across calls.
    side = max(px, py)
    nb_blk = 2 * side
    nk_q = 2
    u_mats = np.stack([
        np.linalg.qr(rng.standard_normal((nb_blk, nb_blk))
                     + 1j * rng.standard_normal((nb_blk, nb_blk)))[0]
        for _ in range(nk_q)
    ])
    eqp = np.tile(np.linspace(-2.0, 2.5, nb_blk), (nk_q, 1))
    qp = dict(
        band_range=(0, nb_blk), n_occ=side, n_val=side, n_cond=side,
        U_val=u_mats[:, :, :side], U_cond=u_mats[:, :, side:2 * side],
        eps_v=eqp[:, :side], eps_c=eqp[:, side:2 * side],
    )
    v_host = rng.standard_normal((3, nk_q, nb_blk, nb_blk)) + 1j * rng.standard_normal((3, nk_q, nb_blk, nb_blk))
    de_host = eqp[:, :, None] - eqp[:, None, :]
    v_dev = device_put_process_local(v_host, NamedSharding(mesh, P(None, None, "x", "y")))
    de_dev = device_put_process_local(de_host, NamedSharding(mesh, P(None, "x", "y")))
    _compiled_qp_dipole_program.cache_clear()
    g1, d1 = qp_window_dipoles(v_dev, de_dev, qp, mesh_xy=mesh, output_shape=(side, side))
    assert _compiled_qp_dipole_program.cache_info().misses == 1
    g2, d2 = qp_window_dipoles(v_dev, de_dev, qp, mesh_xy=mesh, output_shape=(side, side))
    assert _compiled_qp_dipole_program.cache_info().hits >= 1
    np.testing.assert_allclose(
        np.asarray(gather_to_host(g1)), np.asarray(gather_to_host(g2)), rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(np.asarray(gather_to_host(d1)), np.asarray(gather_to_host(d2)))


def test_head_wing_photon_and_resolvent_systemic_optimizations(mesh):
    """Verify finite_q0_epsinv_head, photon fold/3-pass low-rank, rank-1 head, HeadSigmaDiag, and head_resolvent."""
    from gw.head_correction import (
        HeadSigmaDiag,
        _fold_photon_q0_from_yw,
        _fold_photon_q0_response,
        _photon_q0_factor_orbit,
        apply_q0_head_rank1,
        apply_q0_head_rank1_sharded,
        finite_q0_epsinv_head,
        small_head_wing_halves_sharded,
    )
    from bse.head_resolvent import (
        head_delta_mismatch, independent_particle_head, project_head_response,
    )

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    rng = np.random.default_rng(606)
    cplx = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)

    # 1. finite_q0_epsinv_head (zero-copy unscaled chi + shard_map ordered_psum).
    nmu = 4 * max(px, py)
    chi_np = cplx(2, nmu, nmu)
    W_np = cplx(2, nmu, nmu)
    g_np = cplx(2, nmu)
    pref = -0.37
    v_bare = 12.5
    chi_dev = device_put_process_local(chi_np, NamedSharding(mesh, P(None, "x", "y")))
    W_dev = device_put_process_local(W_np, NamedSharding(mesh, P(None, "x", "y")))
    g_dev = device_put_process_local(g_np, NamedSharding(mesh, P(None, "x")))
    got_eps = np.asarray(gather_to_host(
        finite_q0_epsinv_head(chi_dev, W_dev, g_dev, v_bare, pref, mesh_xy=mesh)))
    chi_s = chi_np * pref
    u = g_np.conj()
    chi_u = np.einsum("qmn,qn->qm", chi_s, u)
    l_ref = u + np.einsum("qmn,qn->qm", W_np, chi_u)
    resp_ref = np.einsum("qm,qmn,qn->q", g_np, chi_s, l_ref)
    want_eps = 1.0 + v_bare * resp_ref
    np.testing.assert_allclose(got_eps, want_eps, rtol=1e-13, atol=1e-13)

    # 2. Single-pass _fold_photon_q0_response and O(N_body) _fold_photon_q0_from_yw.
    nb = 4 * max(px, py)
    S_dir = cplx(2, 2, 4, 4)
    Y_np = cplx(2, 4, nb)
    Wg_np = cplx(nb, nb)
    Z_np = cplx(2, nb, 4)
    vol = 312.5
    S_dir_dev = device_put_process_local(S_dir, NamedSharding(mesh, P()))
    Y_dev = device_put_process_local(Y_np, NamedSharding(mesh, P(None, None, "x")))
    Wg_dev = device_put_process_local(Wg_np, NamedSharding(mesh, P("x", "y")))
    Z_dev = device_put_process_local(Z_np, NamedSharding(mesh, P(None, "y", None)))

    S_fold_1 = np.asarray(gather_to_host(
        _fold_photon_q0_response(S_dir_dev, Y_dev, Wg_dev, Z_dev, vol, mesh_xy=mesh)))
    YW_y, WZ_x = small_head_wing_halves_sharded(Y_dev, Wg_dev, Z_dev, mesh_xy=mesh)
    S_fold_2 = np.asarray(gather_to_host(
        _fold_photon_q0_from_yw(S_dir_dev, YW_y, Z_dev, vol, mesh_xy=mesh)))
    S_ref = S_dir + np.einsum("aAm,mn,bnB->abAB", Y_np, Wg_np, Z_np) / vol
    S_ref = 0.5 * (S_ref + np.swapaxes(S_ref, 0, 1))
    np.testing.assert_allclose(S_fold_1, S_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(S_fold_2, S_ref, rtol=1e-13, atol=1e-13)

    # 3. Factored 3-pass vs 9-pass photon low-rank update linearity (with no-plan orbit).
    if px == py:
        from gw.photon_layout import PhotonBasisLayout, add_photon_q0_low_rank
        layout = PhotonBasisLayout.from_centroid_extents(px, px, mesh)
        N_p = layout.packed_extent
        left_b = [device_put_process_local(cplx(4, N_p), NamedSharding(mesh, P(None, "x"))) for _ in range(3)]
        right_b = [device_put_process_local(cplx(4, N_p), NamedSharding(mesh, P(None, "y"))) for _ in range(3)]
        moms = cplx(3, 3, 4, 4)
        W0 = np.zeros((1, N_p, N_p), dtype=np.complex128)
        W9 = device_put_process_local(W0, NamedSharding(mesh, P(None, "x", "y")))
        W3 = device_put_process_local(W0, NamedSharding(mesh, P(None, "x", "y")))
        rep = NamedSharding(mesh, P())
        for u_i in range(3):
            rows_u = []
            for v_i in range(3):
                r_uv = jax.lax.with_sharding_constraint(
                    jnp.einsum("AB,Bj->Aj", device_put_process_local(moms[u_i, v_i], rep), right_b[v_i]) / vol,
                    NamedSharding(mesh, P(None, "y")))
                rows_u.append(r_uv)
                imgs = _photon_q0_factor_orbit(left_b[u_i], r_uv, layout=layout, plans=(), mesh_xy=mesh)
                W9 = add_photon_q0_low_rank(W9, layout, mesh, left_rows_X=imgs[0], right_rows_Y=imgs[1])
            imgs3 = _photon_q0_factor_orbit(
                left_b[u_i], rows_u[0] + rows_u[1] + rows_u[2], layout=layout, plans=(), mesh_xy=mesh)
            W3 = add_photon_q0_low_rank(W3, layout, mesh, left_rows_X=imgs3[0], right_rows_Y=imgs3[1])
        np.testing.assert_allclose(
            np.asarray(gather_to_host(W3)), np.asarray(gather_to_host(W9)), rtol=1e-13, atol=1e-13)

    # 4. JIT-fused & donated apply_q0_head_rank1_sharded + apply_q0_head_rank1.
    V_np = cplx(nmu, nmu)
    Wq_np = cplx(nmu, nmu, 2, 2, 1)
    g0_np = cplx(nmu)
    vhead, whead = 123.4 + 0.0j, np.array([56.7 + 0.0j])
    V_s = device_put_process_local(V_np, NamedSharding(mesh, P("x", "y")))
    W_s = device_put_process_local(Wq_np, NamedSharding(mesh, P("x", "y", None, None, None)))
    g0_x = device_put_process_local(g0_np, NamedSharding(mesh, P("x")))
    g0_y = device_put_process_local(g0_np, NamedSharding(mesh, P("y")))
    V_nd, W_nd = apply_q0_head_rank1_sharded(V_s, W_s, g0_x, g0_y, vhead, whead, vol, donate=False)
    V_d, W_d = apply_q0_head_rank1_sharded(
        device_put_process_local(V_np, NamedSharding(mesh, P("x", "y"))),
        device_put_process_local(Wq_np, NamedSharding(mesh, P("x", "y", None, None, None))),
        g0_x, g0_y, vhead, whead, vol, donate=True,
    )
    outer = np.outer(g0_np.conj(), g0_np)
    V_ref = V_np + (vhead / vol) * outer
    W_ref = Wq_np.copy()
    W_ref[:, :, 0, 0, 0] += (whead[0] / vol) * outer
    np.testing.assert_allclose(np.asarray(gather_to_host(V_nd)), V_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(gather_to_host(W_nd)), W_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(np.asarray(gather_to_host(V_d)), np.asarray(gather_to_host(V_nd)))
    np.testing.assert_array_equal(np.asarray(gather_to_host(W_d)), np.asarray(gather_to_host(W_nd)))

    V_k = cplx(1, 2, 2, 1, nmu, nmu)
    V_k_out, _ = apply_q0_head_rank1(jnp.asarray(V_k), None, jnp.asarray(g0_np), vhead, None, vol)
    V_k_ref = V_k.copy()
    V_k_ref[..., 0, 0, 0, :, :] += (vhead / vol) * outer
    np.testing.assert_allclose(np.asarray(V_k_out), V_k_ref, rtol=1e-14, atol=1e-14)

    # 5. HeadSigmaDiag.on_shell value & exact omega derivative.
    enk = rng.uniform(-1.0, 1.0, size=(3, 4))
    occ = (enk < 0.0).astype(np.float64)
    hsd = HeadSigmaDiag.build(
        omega_grid_ry=np.linspace(-2.0, 2.0, 5), enk_ry=enk, efermi_ry=0.0,
        occupations=occ, poles_ry=np.array([0.8 - 0.1j, 1.5 - 0.2j]),
        residues_ry=np.array([2.5, -1.2]), cell_volume=vol, nk_tot=3,
    )
    w_kn = enk + 0.15
    val, dval = hsd.on_shell(w_kn)
    eps_fd = 1e-6
    vp, _ = hsd.on_shell(w_kn + eps_fd)
    vm, _ = hsd.on_shell(w_kn - eps_fd)
    np.testing.assert_allclose(dval, (vp - vm) / (2 * eps_fd), rtol=1e-7, atol=1e-9)

    # 6. head_resolvent sharded project_head_response, head_delta_mismatch, independent_particle_head.
    nc, nv, nk = 2 * px, 2 * py, 3
    d_np = cplx(3, nc, nv, nk)
    b_np = cplx(2, 3, nc, nv, nk)
    d_dev = device_put_process_local(d_np, NamedSharding(mesh, P(None, "x", "y", None)))
    b_dev = device_put_process_local(b_np, NamedSharding(mesh, P(None, None, "x", "y", None)))
    p_phys = np.asarray(gather_to_host(
        project_head_response(d_dev, b_dev, pref=0.25, physical_branches=True)))
    p_phys_ref = 0.25 * (
        np.einsum("icvk,jcvk->ij", d_np.conj(), b_np[0])
        - np.einsum("icvk,jcvk->ij", d_np, b_np[1]))
    np.testing.assert_allclose(p_phys, p_phys_ref, rtol=1e-13, atol=1e-13)

    p_fold = np.asarray(gather_to_host(
        project_head_response(d_dev, b_dev[0], pref=0.25, physical_branches=False)))
    p_fold_ref = 0.25 * np.einsum("icvk,jcvk->ij", d_np.conj(), b_np[0])
    np.testing.assert_allclose(p_fold, p_fold_ref, rtol=1e-13, atol=1e-13)

    ec_np = np.ones((nk, nc)) * 1.2
    ev_np = np.ones((nk, nv)) * 0.2
    fake_data = {
        "eps_c": device_put_process_local(ec_np, NamedSharding(mesh, P())),
        "eps_v": device_put_process_local(ev_np, NamedSharding(mesh, P())),
    }
    dd_np = ec_np[:, :, None] - ev_np[:, None, :] + 0.01
    assert abs(head_delta_mismatch(dd_np, fake_data) - 0.01) < 1e-13

    D_pair = np.ones((nc, nv, nk)) * 1.0
    zs = np.array([0.3 + 0.1j, 0.8 + 0.2j])
    ip_got = independent_particle_head(d_np, D_pair, zs, 0.25)
    for iz, z in enumerate(zs):
        w = 1.0 / (z - D_pair) - 1.0 / (z + D_pair)
        ref_iz = 0.25 * np.einsum("icvk,cvk,jcvk->ij", d_np.conj(), w, d_np)
        np.testing.assert_allclose(ip_got[iz], ref_iz, rtol=1e-13, atol=1e-13)
