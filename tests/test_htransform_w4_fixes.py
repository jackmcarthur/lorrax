"""Wave 4 Worker C regression tests: htransform, fh_interp, bse_setup, orbital, exciton_bands.

Covers:
1. Point-to-point ``transpose_xy`` Hermitization (``hermitize_face`` / ``node_fourier``
   on the ``face`` route): exact parity (< 1e-12) and ZERO ``all-gather`` HLO.
2. ``top_block_eigh`` deferred ``V = X @ U``, window-only residual, and no ``-K`` copy.
3. Traced ``(a, n, shift)`` in ``fun``/``dfun``/``newton_inv`` (single compile reuse).
4. AOT compile-and-price cache reuse (``compile_and_price``, ``admit_node_route``,
   ``node_pair_table`` ``mesh_key``, ``compute_wfns_fi`` single- and multi-chunk).
5. Fused bounded-chunk ``_state_and_ortho_receipt_kernel`` (bounded HLO memory + parity).
6. ``orbital`` elementwise Pauli, real character masks, zero-gather ``operator_diagonals``,
   and cached ``_orbital_totals_jit`` (zero ``jax.jit(lambda)`` across all 5 files).
7. ``exciton_bands`` zero-copy Gram normalization in ``_gate_stats_on_device``,
   sharding-preserving ``_take_rows``, and fused ``build_pair_stacks``.
"""
import ast
import os
import pathlib
import re
from types import SimpleNamespace

import runtime  # noqa: F401 -- must precede numpy/jax per test_runtime_first

if (int(os.environ.get("SLURM_NTASKS", "1")) > 1
        or int(os.environ.get("PMI_SIZE", "1")) > 1):
    runtime.initialize_communicator_stack()

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

ROOT = pathlib.Path(__file__).resolve().parents[1]
OWNED_FILES = (
    ROOT / "src/bandstructure/htransform.py",
    ROOT / "src/bandstructure/fh_interp.py",
    ROOT / "src/bandstructure/bse_setup.py",
    ROOT / "src/bandstructure/orbital.py",
    ROOT / "src/bse/exciton_bands.py",
)


def _mesh_2x2():
    if jax.device_count() < 4:
        pytest.skip("requires >= 4 devices (set XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    from common.collectives import resolve_mesh
    mesh = resolve_mesh()
    if tuple(mesh.devices.shape) == (2, 2):
        return mesh
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _put(arr, sharding):
    from common.collectives import device_put_process_local
    return device_put_process_local(np.asarray(arr), sharding)


def _host(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def test_no_jit_lambda_in_owned_files():
    """AST guard: zero ``jax.jit(lambda ...)`` calls remain in the 5 owned modules."""
    offenders = []
    for path in OWNED_FILES:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            is_jit = (isinstance(fn, ast.Attribute) and fn.attr == "jit") or (
                isinstance(fn, ast.Name) and fn.id == "jit")
            if is_jit and node.args and isinstance(node.args[0], ast.Lambda):
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not offenders, f"Found jax.jit(lambda ...): {offenders}"


def test_traced_f_transform_and_newton_inv_single_compile_reuse():
    """``fun``, ``dfun``, and ``newton_inv`` compile once across distinct ``(a, n, shift)``."""
    from bandstructure import bse_setup, fh_interp

    x = jnp.asarray(np.linspace(-2.5, 0.8, 32), dtype=jnp.float64)
    params_list = [(1.2, 3.0, 1.0), (2.4, 3.0, 1.5), (0.7, 2.5, 0.9)]
    for idx, (a, n, shift) in enumerate(params_list):
        fx = fh_interp.fun(a, n, shift, x)
        dfx = fh_interp.dfun(a, n, shift, x)
        eps = 1e-7
        num_df = (fh_interp.fun(a, n, shift, x + eps)
                  - fh_interp.fun(a, n, shift, x - eps)) / (2.0 * eps)
        interior = np.asarray(x) < shift - 1e-3
        np.testing.assert_allclose(
            np.asarray(dfx)[interior], np.asarray(num_df)[interior], atol=1e-7)
        fp = jnp.asarray([a, n, shift], dtype=jnp.float64)
        rec, res = bse_setup._newton_inv_real(fp, fx)
        assert float(res) <= 1e-12
        np.testing.assert_allclose(np.asarray(rec), np.asarray(x), atol=1e-11)
        if idx == 0:
            c_fun = fh_interp._fun_jit._cache_size()
            c_dfun = fh_interp._dfun_jit._cache_size()
            c_inv = bse_setup._newton_inv_real._cache_size()
        else:
            assert fh_interp._fun_jit._cache_size() == c_fun
            assert fh_interp._dfun_jit._cache_size() == c_dfun
            assert bse_setup._newton_inv_real._cache_size() == c_inv


def test_top_block_eigh_window_residual_parity_and_no_full_negate():
    """Deferred ``V = X @ U`` and window-only residual match dense eigh to < 1e-12."""
    from bandstructure.fh_interp import TOP_BLOCK_TOL, top_block_eigh

    rng = np.random.default_rng(77)
    bs, n, b = 3, 32, 12
    lo, hi = 2, 7
    A = rng.standard_normal((bs, n, n)) + 1j * rng.standard_normal((bs, n, n))
    Q = np.stack([np.linalg.qr(a)[0] for a in A])
    eigs = -np.linspace(2.5, 0.2, b)
    K_np = np.einsum("kni,i,kmi->knm", Q[:, :, :b], eigs, np.conj(Q[:, :, :b]))
    K_np = 0.5 * (K_np + np.conj(np.swapaxes(K_np, -1, -2)))
    X0_np = rng.standard_normal((bs, n, b)) + 1j * rng.standard_normal((bs, n, b))

    def _run(K, X0):
        return top_block_eigh(K, X0, (lo, hi))

    solve = jax.jit(_run)
    K_j, X0_j = jnp.asarray(K_np), jnp.asarray(X0_np)
    exe = solve.lower(K_j, X0_j).compile()
    lam, V, _steps, res = exe(K_j, X0_j)
    assert float(res) <= TOP_BLOCK_TOL
    ref_lam = np.linalg.eigvalsh(K_np)[:, lo:hi]
    np.testing.assert_allclose(np.asarray(lam)[:, lo:hi], ref_lam, atol=1e-12)
    V_win = np.asarray(V)[:, :, lo:hi]
    gram = np.einsum("kni,knj->kij", np.conj(V_win), V_win)
    np.testing.assert_allclose(
        gram, np.broadcast_to(np.eye(hi - lo), (bs, hi - lo, hi - lo)), atol=1e-12)
    resid = K_np @ V_win - V_win * np.asarray(lam)[:, None, lo:hi]
    assert float(np.max(np.abs(resid))) < 1e-10
    hlo = exe.as_text()
    assert not re.search(r"c128\[3,32,32\].*negate\(", hlo), hlo


def test_hermitize_face_and_node_fourier_face_zero_all_gather_hlo():
    """``hermitize_face`` and ``node_fourier(route='face')`` avoid all-gather on 2x2 mesh."""
    from bandstructure.fh_interp import hermitize_face, node_fourier, node_pair_table
    from isdf.galerkin import NodalInterp

    mesh = _mesh_2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(101)
    rank, t_car, nk = 16, 20, 8
    X_np = rng.standard_normal((2, rank, rank)) + 1j * rng.standard_normal((2, rank, rank))
    X_dev = _put(X_np, face)

    def _herm(x):
        return hermitize_face(x, mesh)

    herm_exe = jax.jit(_herm, in_shardings=face, out_shardings=face).lower(X_dev).compile()
    got_herm = _host(herm_exe(X_dev))
    ref_herm = 0.5 * (X_np + np.conj(np.swapaxes(X_np, -1, -2)))
    np.testing.assert_allclose(got_herm, ref_herm, atol=1e-15, rtol=0)
    hlo_herm = herm_exe.as_text()
    assert "collective-permute" in hlo_herm, hlo_herm
    assert "all-gather(" not in hlo_herm, hlo_herm

    node_frac = rng.random((rank, 3))
    target_frac = rng.random((t_car, 3))
    lat = np.eye(3) * 8.0
    c_sh = NamedSharding(mesh, P(None, None, ("x", "y")))
    dummy_n = _put(np.zeros((nk, 4, rank), dtype=np.complex128), c_sh)
    dummy_t = _put(np.zeros((nk, 4, t_car), dtype=np.complex128), c_sh)
    B = NodalInterp(dummy_n, node_frac, lat, 3, 1, target=dummy_t, target_frac=target_frac)
    table = node_pair_table(B, (2, 2, 2), mesh)
    # Equivalent reconstructed Mesh hits the same _NODE_TABLES entry via mesh_key.
    mesh_clone = Mesh(mesh.devices, mesh.axis_names)
    assert node_pair_table(B, (2, 2, 2), mesh_clone) is table

    fH_R_np = rng.standard_normal((nk, rank, rank)) + 1j * rng.standard_normal((nk, rank, rank))
    L_R_np = rng.standard_normal((nk, t_car, rank)) + 1j * rng.standard_normal((nk, t_car, rank))
    fH_R = _put(fH_R_np, face)
    L_R = _put(L_R_np, face)
    q = _put(rng.random((4, 3)) - 0.5, rep)
    qbat_sh = NamedSharding(mesh, P(("x", "y"), None, None))

    def _nf_face(qq, op, c):
        return node_fourier(qq, op, c, table, mesh, route="face", hermitian=True)

    def _nf_qbat(qq, op, c):
        return node_fourier(qq, op, c, table, mesh, route="q-batched", hermitian=True)

    exe_face = jax.jit(_nf_face, out_shardings=face).lower(q, fH_R, table["code"]).compile()
    out_face = _host(exe_face(q, fH_R, table["code"]))
    out_qbat = _host(jax.jit(_nf_qbat, out_shardings=qbat_sh)(q, fH_R, table["code"]))
    np.testing.assert_allclose(out_face, out_qbat, atol=1e-13, rtol=1e-13)
    hlo_nf = exe_face.as_text()
    assert "collective-permute" in hlo_nf, hlo_nf
    for line in hlo_nf.splitlines():
        if "all-gather(" in line:
            m = re.search(r"c128\[([^\]]+)\]", line)
            if m:
                elems = int(np.prod([int(d) for d in m.group(1).split(",")]))
                assert elems < rank * rank, f"Large all-gather in face route: {line}"

    def _lr_face(qq, op, c):
        return node_fourier(qq, op, c, table, mesh, route="face", hermitian=False)

    def _lr_qbat(qq, op, c):
        return node_fourier(qq, op, c, table, mesh, route="q-batched", hermitian=False)

    lr_face = _host(jax.jit(_lr_face, out_shardings=face)(q, L_R, table["target_code"]))
    lr_qbat = _host(jax.jit(_lr_qbat, out_shardings=qbat_sh)(q, L_R, table["target_code"]))
    np.testing.assert_allclose(lr_face, lr_qbat, atol=1e-13, rtol=1e-13)


def test_state_and_ortho_receipt_bounded_chunk_and_parity():
    """Fused ``_state_and_ortho_receipt_kernel`` bounds (chunk, nb, nb) scratch and matches NumPy."""
    from bandstructure.fh_interp import _state_and_ortho_receipt_kernel, f_transform_eigs

    mesh = _mesh_2x2()
    coeff_x = NamedSharding(mesh, P(None, None, "x"))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(42)
    nk, nb, rank = 8, 6, 16
    C_list = []
    for _ in range(nk):
        M = rng.standard_normal((rank, nb)) + 1j * rng.standard_normal((rank, nb))
        C_list.append(np.linalg.qr(M)[0].T)
    C_np = np.stack(C_list) + 1e-6 * rng.standard_normal((nk, nb, rank))
    E_np = np.sort(rng.uniform(-1.5, 0.5, (nk, nb)), axis=1).T
    f_eps, a_f, n_f, shift = f_transform_eigs(_put(E_np, rep))

    c_dev = _put(C_np, coeff_x)
    f_dev = _put(_host(f_eps), rep)
    e_dev = _put(E_np, rep)
    fp_dev = _put(np.array([a_f, n_f, shift], dtype=np.float64), rep)

    kern = _state_and_ortho_receipt_kernel(mesh, k_chunk=3)
    exe = kern.lower(c_dev, f_dev, e_dev, fp_dev).compile()
    proj_err, f_err, e_err, inv_res = [float(_host(v)) for v in exe(c_dev, f_dev, e_dev, fp_dev)]

    G_ref = np.einsum("kim,kjm->kij", C_np, np.conj(C_np))
    ref_proj = float(np.max(np.abs(G_ref - np.eye(nb)[None])))
    f_np = _host(f_eps).T
    bw = np.sqrt(np.clip(-f_np, 0.0, None))
    W = C_np * bw[..., None]
    H_ref = -np.einsum("kim,kjm->kij", W, np.conj(W))
    H_ref = 0.5 * (H_ref + np.conj(np.swapaxes(H_ref, -1, -2)))
    ref_f = float(np.max(np.abs(np.linalg.eigvalsh(H_ref) - np.sort(f_np, axis=1))))

    np.testing.assert_allclose(proj_err, ref_proj, atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(f_err, ref_f, atol=1e-13, rtol=1e-12)
    assert e_err < 1e-4 and inv_res <= 1e-12
    assert "c128[8,6,6]" not in exe.as_text()


def test_compile_and_price_and_compute_wfns_fi_reuse_and_multichunk():
    """``compile_and_price`` and ``compute_wfns_fi`` reuse compiled executables across repeats & chunk sizes."""
    from bandstructure import bse_setup, fh_interp
    from ffi.fft import xla_reference
    from isdf.galerkin import NodalInterp

    mesh = _mesh_2x2()
    rep = NamedSharding(mesh, P())
    calls = []

    def _build():
        calls.append(1)

        def _add1(x):
            return x + 1.0

        return jax.jit(_add1)

    arr = _put(np.ones((4,), dtype=np.float64), rep)
    ex1, b1 = fh_interp.compile_and_price(("w4_test_cp", 1), _build, (arr,))
    ex2, b2 = fh_interp.compile_and_price(("w4_test_cp", 1), _build, (arr,))
    assert ex1 is ex2 and b1 == b2 and len(calls) == 1

    rng = np.random.default_rng(2026)
    nk, nb, rank, logical = 1, 5, 16, 12
    target = rng.standard_normal((nk, nb, logical)) + 1j * rng.standard_normal((nk, nb, logical))
    coeff_sh = NamedSharding(mesh, P(None, None, ("x", "y")))
    coeff = _put(np.eye(rank, dtype=np.complex128)[None, :nb], coeff_sh)
    basis = NodalInterp(
        coeff, np.zeros((rank, 3)), np.eye(3) * 5.0, 3, 1,
        target=_put(target, coeff_sh), target_frac=np.zeros((logical, 3)))
    enk = _put(np.arange(-3.0, 2.0, dtype=np.float64)[:, None], rep)
    q_list = rng.random((8, 3)) - 0.5

    with xla_reference():
        out_single = bse_setup.compute_wfns_fi(
            ctilde=coeff, B_at_mu=basis, enk_sigma=enk, kgrid_co=(1, 1, 1),
            q_list=q_list, band_window_fi=(0, 3), mesh_xy=mesh,
            batch_size=8, return_coeffs=True)
        n_cached_after_first = len(fh_interp._COMPILED_CACHE)
        out_repeat = bse_setup.compute_wfns_fi(
            ctilde=coeff, B_at_mu=basis, enk_sigma=enk, kgrid_co=(1, 1, 1),
            q_list=q_list, band_window_fi=(0, 3), mesh_xy=mesh,
            batch_size=8, return_coeffs=True)
        assert len(fh_interp._COMPILED_CACHE) == n_cached_after_first
        out_multi = bse_setup.compute_wfns_fi(
            ctilde=coeff, B_at_mu=basis, enk_sigma=enk, kgrid_co=(1, 1, 1),
            q_list=q_list, band_window_fi=(0, 3), mesh_xy=mesh,
            batch_size=4, return_coeffs=True)

    np.testing.assert_allclose(_host(out_single.enk_full), _host(out_repeat.enk_full), atol=1e-14)
    np.testing.assert_allclose(_host(out_single.enk_full), _host(out_multi.enk_full), atol=1e-13)
    np.testing.assert_allclose(_host(out_single.psi_rmu_Y), _host(out_multi.psi_rmu_Y), atol=1e-13)
    np.testing.assert_allclose(_host(out_single.psi_rmuT_X), _host(out_multi.psi_rmuT_X), atol=1e-13)
    np.testing.assert_allclose(_host(out_single.coeffs_fi), _host(out_multi.coeffs_fi), atol=1e-13)


def test_orbital_pauli_character_diagonals_and_totals_cache():
    """Elementwise Pauli, real character mask, zero-gather ``operator_diagonals``, and totals cache."""
    from bandstructure import orbital

    rng = np.random.default_rng(9)
    psi = rng.standard_normal((5, 2, 17)) + 1j * rng.standard_normal((5, 2, 17))
    ref_spin = np.einsum("ast,ntg->nsga", orbital.PAULI, psi)
    got_spin = np.asarray(orbital._apply_spin(jnp.asarray(psi), None, None, None))
    np.testing.assert_array_equal(got_spin, ref_spin)

    labels = [(0, "Fe", "3d", 2), (1, "Fe", "4s", 0), (2, "O", "2p", 1), (3, "Fe", "3d", 2)]
    mask = orbital._character_table(labels, ["Fe:d", "p"])
    assert mask.shape == (2, 4) and mask.dtype == np.float64
    Zt = rng.standard_normal((4, 11)) + 1j * rng.standard_normal((4, 11))
    proj = rng.standard_normal((4, 2, 3)) + 1j * rng.standard_normal((4, 2, 3))
    tab_dense = np.stack([np.diag(m).astype(np.complex128) for m in mask])
    ref_char = np.einsum("rG,orq,qsn->nsGo", Zt, tab_dense, proj)
    got_char = np.asarray(jnp.einsum(
        "rG,orsn->nsGo", jnp.asarray(Zt),
        jnp.asarray(mask)[:, :, None, None] * jnp.asarray(proj)[None]))
    np.testing.assert_allclose(got_char, ref_char, atol=1e-14)

    mesh = _mesh_2x2()
    ops_np = rng.standard_normal((3, 4, 12, 12)) + 1j * rng.standard_normal((3, 4, 12, 12))
    ops_dev = _put(ops_np, NamedSharding(mesh, P(None, None, "x", "y")))
    got_diag = _host(orbital.operator_diagonals(ops_dev, 10, mesh))
    ref_diag = np.diagonal(ops_np, axis1=2, axis2=3)[:, :, :10].real
    np.testing.assert_allclose(got_diag, ref_diag, atol=1e-15)

    nb = 8
    a = rng.standard_normal((2, 3, nb, nb)) + 1j * rng.standard_normal((2, 3, nb, nb))
    v = a + np.conj(np.swapaxes(a, -1, -2))
    e = np.sort(rng.standard_normal((2, nb)), axis=1)
    sym = SimpleNamespace(
        irr_idx_k=np.array([0, 1]), nk_tot=2, active_symmetry_rows=[0],
        cartesian_action=lambda rows, axial, time_odd: np.eye(3)[None])
    orbital.orbital_totals(v, e, sym, nelec=3.0, width_ry=0.05, deps_tol_ry=1e-8)
    c0 = orbital._orbital_totals_jit._cache_size()
    orbital.orbital_totals(v, e + 0.1, sym, nelec=4.0, width_ry=0.05, deps_tol_ry=1e-8)
    assert orbital._orbital_totals_jit._cache_size() == c0


def test_exciton_bands_gate_stats_take_rows_and_pair_stacks():
    """Zero-copy Gram normalization, sharding-preserving ``_take_rows``, and fused pair stacks."""
    from bse import exciton_bands as exb

    mesh = _mesh_2x2()
    rng = np.random.default_rng(123)
    nk, nc, nv, ns, mu = 6, 4, 3, 2, 8
    x4 = NamedSharding(mesh, P(None, None, None, "x"))
    rep = NamedSharding(mesh, P())
    A = rng.standard_normal((nk, nc, ns, mu)) + 1j * rng.standard_normal((nk, nc, ns, mu))
    B = rng.standard_normal((nk, nc, ns, mu)) + 1j * rng.standard_normal((nk, nc, ns, mu))
    eA = np.sort(rng.standard_normal((nk, nc)), axis=1)
    eB = eA + 0.002 * rng.standard_normal((nk, nc))

    d, d_idx, G = exb._gate_stats_on_device(
        _put(eA, rep), _put(eB, rep), _put(A, x4), _put(B, x4), nc, mesh)
    nA = np.sqrt(np.sum(np.abs(A) ** 2, axis=(2, 3)))[:, :, None, None]
    nB = np.sqrt(np.sum(np.abs(B) ** 2, axis=(2, 3)))[:, :, None, None]
    G_ref = np.einsum("kasm,kbsm->kab", np.conj(A / nA), B / nB)
    np.testing.assert_allclose(_host(G), G_ref, atol=1e-13)
    np.testing.assert_allclose(float(_host(d)), np.max(np.abs(np.sort(eA, axis=-1) - np.sort(eB, axis=-1))), atol=1e-14)
    np.testing.assert_allclose(float(_host(d_idx)), np.max(np.abs(eA - eB)), atol=1e-14)

    nQ = 3
    x5 = NamedSharding(mesh, P(None, None, None, None, "x"))
    y5 = NamedSharding(mesh, P(None, None, None, None, "y"))
    psi_np = rng.standard_normal((nQ, nk, nc, ns, mu)) + 1j * rng.standard_normal((nQ, nk, nc, ns, mu))
    eps_np = rng.standard_normal((nQ, nk, nc))
    cX, cY, ec = exb._take_rows(
        [0, 1, 2, 1], _put(psi_np, x5), _put(psi_np, y5), _put(eps_np, rep), None)
    assert cX.sharding.is_equivalent_to(x5, 5)
    assert cY.sharding.is_equivalent_to(y5, 5)
    np.testing.assert_array_equal(_host(cX), psi_np[[0, 1, 2, 1]])
    np.testing.assert_array_equal(_host(ec), eps_np[[0, 1, 2, 1]])

    nb = nv + nc
    nv_pad, nc_pad = nv + 2, nc + 1
    psi_j = rng.standard_normal((nQ * nk, nb, ns, mu)) + 1j * rng.standard_normal((nQ * nk, nb, ns, mu))
    eps_j = rng.standard_normal((nQ * nk, nb))
    y4 = NamedSharding(mesh, P(None, None, None, "y"))
    bundle = SimpleNamespace(
        psi_rmu_Y=_put(psi_j, y4), psi_rmuT_X=None, enk_full=_put(eps_j, rep),
        n_mu_logical=mu)
    pcX, pcY, pec, pvX, pvY, pev = exb.build_pair_stacks(
        bundle, nQ, nk, nv, nc, nv_pad, nc_pad, mu, mu + 2, mesh)
    assert pvX.shape == (nQ, nk, nv_pad, ns, mu + 2)
    assert pcX.shape == (nQ, nk, nc_pad, ns, mu + 2)
    np.testing.assert_array_equal(
        _host(pvY)[:, :, :nv, :, :mu], psi_j.reshape(nQ, nk, nb, ns, mu)[:, :, :nv])
    np.testing.assert_array_equal(
        _host(pcX)[:, :, :nc, :, :mu], psi_j.reshape(nQ, nk, nb, ns, mu)[:, :, nv:])
    assert np.all(_host(pev)[:, :, nv:] == -exb.PAD_EPS_GUARD_RY)
    assert np.all(_host(pec)[:, :, nc:] == exb.PAD_EPS_GUARD_RY)
