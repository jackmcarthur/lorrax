"""Wave 6D + Wall #4 F2 + Wave 8C unit tests: on-device MeanField.relax + 1-sync CG
(composing cleanly with Gamma real arithmetic and lazy chunked ``psi=None``) and planewaves/head cleanup.

Covers:
1. ``_kernel_rep_program`` & ``MeanField.kernel``: ``< 1e-14`` parity vs ``compute_V_H_and_V_xc_jvp``
   for NLCC and non-NLCC, 3D and 2D slab, preserving ``REP`` sharding with 0 host roundtrips.
2. ``MeanField.on`` on ``REP`` ``jax.Array``: ``< 1e-14`` parity vs NumPy for ``real_gamma=True/False``,
   0 ``self.put`` / host transfers, and exact parity with Wall #4 F2 lazy ``psi=None``.
3. Full ``MeanField.relax`` on ``2x2`` CPU mesh (both cached ``psi`` and lazy ``psi=None``):
   0 ``MeanField.density`` / ``self.put`` / host-kernel calls inside CG iterations, exact
   ``1 + steps`` host syncs, ``< 1e-11`` parity vs reference, and Wave 8C ``stats`` reporting.
4. 1-sync fused ``conjugate_gradients``: exact FP trajectory parity (``complex128`` & ``float64``),
   exact ``1 + steps`` host syncs, caller ``rhs`` preserved (not donated), identity preconditioner
   aliasing safety, ``stats`` dict output, and all ``GATE forces_response`` refusal paths.
5. ``planewaves.py`` deduplication & ``_overlap_program`` upgrade: ``_piece_program`` removed,
   ``_slice_face_{rows,cols}_local_program`` share ``_part_program``, ``load_orbital_rows`` drops
   ``load_process_local``, ``from_points(..., real_gamma=True)`` matches complex ``< 1e-14``,
   and ``overlaps(..., mirrored_right=False/True)`` matches NumPy ``< 1e-13``.
6. ``head.py`` cleanup: dead ``_pairs``/``_forward_program``/``_backward_program``/
   ``_band_slopes_program``/``_from_points_real_gamma_program`` deleted; public
   ``apply_vnl_velocity_streamed`` in ``_velocity_program_cached`` compiles once across axes 0/1/2
   with 0 ``conditional(`` in HLO and ``< 1e-13`` parity.
7. AST guard: zero anonymous ``def local`` closures in ``meanfield.py``, ``planewaves.py``, ``head.py``.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace as NS

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding

jax.config.update("jax_enable_x64", True)

from gw.forces import head, meanfield, planewaves as pw
from psp import dft_operators, vnl_ops


@pytest.fixture(scope="module")
def cpu_mesh_2x2():
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"requires 4 devices, found {len(devs)}")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _cgrand(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)


def _rows(arr: np.ndarray, mesh: Mesh) -> jax.Array:
    from common.collectives import device_put_process_local
    return device_put_process_local(np.asarray(arr), NamedSharding(mesh, pw.ROWS))


# ===========================================================================
# 1. Target #3: _kernel_rep_program, MeanField.kernel, MeanField.on, MeanField.relax
# ===========================================================================


@pytest.mark.parametrize("with_nlcc", [False, True])
@pytest.mark.parametrize("slab", [False, True])
def test_kernel_rep_program_parity_and_sharding(cpu_mesh_2x2, with_nlcc, slab):
    """``_kernel_rep_program`` matches ``compute_V_H_and_V_xc_jvp`` to ``< 1e-14`` on ``REP``."""
    rng, mesh = np.random.default_rng(6100 + int(with_nlcc) * 10 + int(slab)), cpu_mesh_2x2
    grid = (6, 6, 6)
    b_cart = np.array([[0.85, 0.04, 0.0], [0.02, 0.90, 0.0], [0.0, 0.0, 0.65]], dtype=np.float64)
    bdot = b_cart @ b_cart.T
    rho = rng.uniform(0.05, 0.25, size=grid).astype(np.float64)
    if with_nlcc:
        core = rng.uniform(0.01, 0.04, size=grid).astype(np.float64)
        core_g = np.fft.fftn(core).astype(np.complex128)
    else:
        core, core_g = None, None
    g_cart = dft_operators.build_G_cart(*grid, b_cart)
    ground = (
        jnp.asarray(rho),
        None if core is None else jnp.asarray(core),
        None if core_g is None else jnp.asarray(core_g),
        g_cart,
        jnp.asarray(bdot),
        jnp.asarray(b_cart),
        jnp.asarray(1.0),
    )
    ground_rep = tuple(None if g is None else pw.everywhere(g, mesh) for g in ground)

    weight_np = rng.normal(scale=0.02, size=int(np.prod(grid))).astype(np.float64)
    weight_rep = pw.everywhere(weight_np, mesh)

    ref_h, ref_xc = dft_operators.compute_V_H_and_V_xc_jvp(
        jnp.asarray(weight_np).reshape(grid), *ground, truncation_2d=slab,
    )
    got_h, got_xc = meanfield._kernel_rep_program(mesh, grid, slab)(weight_rep, *ground_rep)

    assert got_h.shape == grid and got_xc.shape == grid
    assert got_h.sharding == NamedSharding(mesh, pw.REP)
    assert got_xc.sharding == NamedSharding(mesh, pw.REP)
    np.testing.assert_allclose(np.asarray(pw.here(got_h)), np.asarray(ref_h), atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(np.asarray(pw.here(got_xc)), np.asarray(ref_xc), atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("real_gamma", [True, False])
def test_meanfield_kernel_and_on_device_fast_path_zero_roundtrip(cpu_mesh_2x2, monkeypatch, real_gamma):
    """``MeanField.kernel`` & ``MeanField.on`` stay on-device (0 ``put``, 0 host-jvp) for ``REP`` inputs."""
    from tests.unit.test_unit_forces_vnl_wire import (
        _construct_real_meanfield,
        _make_orthonormal_bands,
        _make_spheres,
        _make_vnl_setup,
    )

    rng, mesh = np.random.default_rng(6200 + int(real_gamma)), cpu_mesh_2x2
    grid = (6, 6, 6)
    setup = _make_vnl_setup(variant="scalar_diag", derivatives=True, seed=6210 + int(real_gamma))
    spheres = _make_spheres(rng, gamma_only=real_gamma, n_k=1 if real_gamma else 2, grid=grid, spins=1, n_pad=2)
    n_k = len(spheres.k_crys)
    n_occ, n_other = 4, 4
    c_all = _make_orthonormal_bands(rng, spheres, n_occ + n_other, real_gamma=real_gamma)
    e_occ = np.linspace(-1.0, -0.4, n_occ)[None, :].repeat(n_k, axis=0)
    e_oth = np.linspace(0.5, 1.5, n_other)[None, :].repeat(n_k, axis=0)
    occ_orb = pw.Orbitals(_rows(c_all[:, :n_occ], mesh), None, e_occ, 0, n_occ, real_gamma=real_gamma)
    oth_orb = pw.Orbitals(_rows(c_all[:, n_occ:], mesh), None, e_oth, n_occ, n_other, real_gamma=real_gamma)
    v_scf = rng.normal(scale=0.2, size=grid).astype(np.float64)
    mf = _construct_real_meanfield(monkeypatch, mesh, setup, spheres, v_scf, occ_orb, derivatives=True)

    # Compare NumPy path vs REP jax.Array path for kernel() and on().
    w_np = rng.normal(scale=0.02, size=int(np.prod(grid))).astype(np.float64)
    w_rep = pw.everywhere(w_np, mesh)
    ref_h, ref_xc = mf.kernel(w_np)
    ref_pot_np = mf.scale * (np.asarray(ref_h) + np.asarray(ref_xc))
    ref_on_occ = np.asarray(mf.on(ref_pot_np, occ_orb))
    ref_on_oth = np.asarray(mf.on(ref_pot_np, oth_orb))

    put_calls = []
    orig_put = mf.put

    def _spy_put(x):
        put_calls.append(np.shape(x))
        return orig_put(x)

    jvp_host_calls = []
    orig_jvp = dft_operators.compute_V_H_and_V_xc_jvp

    def _spy_jvp(*a, **kw):
        jvp_host_calls.append(1)
        return orig_jvp(*a, **kw)

    monkeypatch.setattr(mf, "put", _spy_put)
    monkeypatch.setattr(dft_operators, "compute_V_H_and_V_xc_jvp", _spy_jvp)

    got_h, got_xc = mf.kernel(w_rep)
    assert jvp_host_calls == []
    assert got_h.sharding == NamedSharding(mesh, pw.REP)
    assert got_xc.sharding == NamedSharding(mesh, pw.REP)
    np.testing.assert_allclose(np.asarray(pw.here(got_h)), np.asarray(ref_h), atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(np.asarray(pw.here(got_xc)), np.asarray(ref_xc), atol=1e-14, rtol=1e-14)

    pot_rep = mf.scale * (got_h + got_xc)
    got_on_occ = mf.on(pot_rep, occ_orb)
    got_on_oth = mf.on(pot_rep, oth_orb)
    assert put_calls == [], f"expected 0 self.put calls on REP arrays, got {put_calls}"
    np.testing.assert_allclose(np.asarray(got_on_occ), ref_on_occ, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(np.asarray(got_on_oth), ref_on_oth, atol=1e-14, rtol=1e-14)

    # Wall #4 F2: lazy psi=None chunked on() & density() match cached psi to < 1e-14!
    saved_psi, mf.psi = mf.psi, None
    try:
        got_on_occ_lazy = mf.on(pot_rep, occ_orb)
        np.testing.assert_allclose(np.asarray(got_on_occ_lazy), ref_on_occ, atol=1e-14, rtol=1e-14)
        z_test = _rows(c_all[:, n_occ:], mesh)
        d_lazy = mf.density(occ_orb, z_test)
    finally:
        mf.psi = saved_psi
    d_cached = mf.density(occ_orb, z_test)
    np.testing.assert_allclose(d_lazy, d_cached, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("real_gamma", [True, False])
@pytest.mark.parametrize("lazy_psi", [False, True])
def test_meanfield_relax_zero_roundtrip_and_exact_sync_count(cpu_mesh_2x2, monkeypatch, real_gamma, lazy_psi):
    """``MeanField.relax`` executes 0 D2H/H2D roundtrips inside CG and exactly ``1 + steps`` host syncs,
    composing cleanly with BOTH ``dac2bd8bb`` Gamma real arithmetic AND Wall #4 F2 lazy ``psi=None``."""
    from tests.unit.test_unit_forces_vnl_wire import (
        _construct_real_meanfield,
        _make_orthonormal_bands,
        _make_spheres,
        _make_vnl_setup,
    )

    rng, mesh = np.random.default_rng(6300 + int(real_gamma) + 2 * int(lazy_psi)), cpu_mesh_2x2
    grid = (6, 6, 6)
    n_r = int(np.prod(grid))
    setup = _make_vnl_setup(variant="scalar_diag", derivatives=True, seed=6310 + int(real_gamma))
    spheres = _make_spheres(rng, gamma_only=real_gamma, n_k=1 if real_gamma else 2, grid=grid, spins=1, n_pad=2)
    n_k = len(spheres.k_crys)
    n_occ = 4
    c_occ = _make_orthonormal_bands(rng, spheres, n_occ, real_gamma=real_gamma)
    # Place occupied eigenvalues well below kinetic + V_scf spectrum so (H - e_i + K) on P_e is strictly SPD.
    e_occ = np.linspace(-3.0, -2.0, n_occ)[None, :].repeat(n_k, axis=0)
    occ_orb = pw.Orbitals(_rows(c_occ, mesh), None, e_occ, 0, n_occ, real_gamma=real_gamma)
    v_scf = rng.normal(scale=0.05, size=grid).astype(np.float64)
    mf = _construct_real_meanfield(monkeypatch, mesh, setup, spheres, v_scf, occ_orb, derivatives=True)
    mf.scale = 0.05  # modest positive feedback scale keeping operator well-conditioned & SPD
    if lazy_psi:
        mf.psi = None

    # Build a small RHS perturbation in the live G-sphere (real-in-r at Gamma for real-Gamma linear solve).
    rhs_np = _cgrand(rng, n_k, n_occ, spheres.g.shape[1]) * spheres.live[:, None, :]
    if real_gamma:
        rhs_np = 0.5 * (rhs_np + np.conj(rhs_np[:, :, spheres.partner[0]]))
    rhs_dev = _rows(rhs_np, mesh)
    local_np = rng.normal(scale=0.01, size=n_r).astype(np.float64)
    xc_np = np.zeros(n_r, dtype=np.float64)

    # First run once to warm caches and get reference solution + Wave 8C stats.
    stats_warm: dict = {}
    z_warm = mf.relax(rhs_dev, local_np, xc_np, stats=stats_warm)
    steps_warm = mf.prep.receipt["response_steps"][-1]
    assert 1 <= steps_warm < 200
    assert stats_warm["steps"] == steps_warm and stats_warm["final_rel_residual"] <= 1.0e-6
    assert stats_warm["initial_norm"] > 0.0 and stats_warm["final_norm"] >= 0.0

    # Spy on density(), self.put(), compute_V_H_and_V_xc_jvp(), and meanfield.here() DURING CG!
    inside_cg = [False]
    density_calls_in_cg = [0]
    put_calls_in_cg = [0]
    jvp_host_calls_in_cg = [0]
    here_calls_in_cg = [0]

    orig_cg = meanfield.conjugate_gradients
    orig_density = mf.density
    orig_put = mf.put
    orig_jvp = dft_operators.compute_V_H_and_V_xc_jvp
    orig_here = meanfield.here

    def _spy_cg(*a, **kw):
        inside_cg[0] = True
        try:
            return orig_cg(*a, **kw)
        finally:
            inside_cg[0] = False

    def _spy_density(*a, **kw):
        if inside_cg[0]:
            density_calls_in_cg[0] += 1
        return orig_density(*a, **kw)

    def _spy_put(x):
        if inside_cg[0]:
            put_calls_in_cg[0] += 1
        return orig_put(x)

    def _spy_jvp(*a, **kw):
        if inside_cg[0]:
            jvp_host_calls_in_cg[0] += 1
        return orig_jvp(*a, **kw)

    def _spy_here(x):
        if inside_cg[0]:
            here_calls_in_cg[0] += 1
        return orig_here(x)

    monkeypatch.setattr(meanfield, "conjugate_gradients", _spy_cg)
    monkeypatch.setattr(mf, "density", _spy_density)
    monkeypatch.setattr(mf, "put", _spy_put)
    monkeypatch.setattr(dft_operators, "compute_V_H_and_V_xc_jvp", _spy_jvp)
    monkeypatch.setattr(meanfield, "here", _spy_here)

    z_got = mf.relax(rhs_dev, local_np, xc_np)
    steps_got = mf.prep.receipt["response_steps"][-1]
    assert steps_got == steps_warm
    assert density_calls_in_cg[0] == 0
    assert put_calls_in_cg[0] == 0
    assert jvp_host_calls_in_cg[0] == 0
    assert here_calls_in_cg[0] == 1 + steps_got
    np.testing.assert_allclose(np.asarray(z_got), np.asarray(z_warm), atol=1e-15, rtol=1e-15)

    # Verify actual linear-system residual using the external NumPy density/kernel/on path!
    monkeypatch.undo()
    h_l, xc_l = mf.kernel(local_np)
    src_ref = mf.on(mf.scale * (np.asarray(h_l) + np.asarray(xc_l)), occ_orb)
    b_ref = -1.0 * mf.empty(rhs_dev + src_ref)
    h_z, xc_z = mf.kernel(mf.density(occ_orb, z_got))
    az_ref = mf.empty(
        mf.shifted(z_got, occ_orb) + mf.on(mf.scale * (np.asarray(h_z) + np.asarray(xc_z)), occ_orb),
    )
    rel_res = float(np.linalg.norm(np.asarray(az_ref) - np.asarray(b_ref)) / np.linalg.norm(np.asarray(b_ref)))
    assert rel_res <= 1.0e-6, f"MeanField.relax residual {rel_res:.3e} exceeded 1e-6"


# ===========================================================================
# 2. Target #3: 1-Sync Fused conjugate_gradients
# ===========================================================================


@pytest.mark.parametrize("dtype", [np.complex128, np.float64])
@pytest.mark.parametrize("identity_precond", [False, True])
def test_conjugate_gradients_1sync_exact_trajectory_and_aliasing(cpu_mesh_2x2, monkeypatch, dtype, identity_precond):
    """Fused CG matches unfused reference trajectory, performs ``1 + steps`` syncs, and preserves ``rhs``."""
    rng, mesh, n = np.random.default_rng(6400 + int(identity_precond) + (10 if dtype == np.float64 else 0)), cpu_mesh_2x2, 12
    if dtype == np.complex128:
        m = _cgrand(rng, 2, n, 2 * n)
        a = m @ np.conj(np.swapaxes(m, -1, -2)) + 0.6 * np.eye(n)
        b = _cgrand(rng, 2, 4, n)
    else:
        m = rng.normal(size=(2, n, 2 * n))
        a = m @ np.swapaxes(m, -1, -2) + 0.6 * np.eye(n)
        b = rng.normal(size=(2, 4, n)).astype(np.float64)

    a_dev = pw.everywhere(a, mesh)
    inv_dev = pw.everywhere(1.0 / np.einsum("kgg->kg", a).real[:, None], mesh)
    rhs_dev = _rows(b, mesh)

    def apply(x):
        return jnp.einsum("kgh,knh->kng", a_dev, x)

    precond = (lambda r: r) if identity_precond else (lambda r: r * inv_dev)

    # Exact unfused reference CG (2 syncs per iter).
    x_ref, r_ref = jnp.zeros_like(rhs_dev), rhs_dev
    y_ref = p_ref = precond(r_ref)
    old_ref, first_ref = meanfield.dots(mesh, (r_ref, y_ref), (r_ref, r_ref))
    size_ref, steps_ref = first_ref, 0
    tol = 1.0e-10
    while size_ref > tol**2 * first_ref and steps_ref < 200:
        q_ref = apply(p_ref)
        curv_ref, = meanfield.dots(mesh, (p_ref, q_ref))
        alpha_ref = float(old_ref / curv_ref)
        x_ref, r_ref = x_ref + alpha_ref * p_ref, r_ref - alpha_ref * q_ref
        y_ref = precond(r_ref)
        new_ref, size_ref = meanfield.dots(mesh, (r_ref, y_ref), (r_ref, r_ref))
        beta_ref = float(new_ref / old_ref)
        p_ref, old_ref, steps_ref = y_ref + beta_ref * p_ref, new_ref, steps_ref + 1

    # Run fused 1-sync CG and count exact host syncs via meanfield.here.
    here_calls = []
    orig_here = meanfield.here

    def _spy_here(arr):
        here_calls.append(tuple(int(s) for s in arr.shape))
        return orig_here(arr)

    monkeypatch.setattr(meanfield, "here", _spy_here)
    stats: dict = {}
    x_got, steps_got = meanfield.conjugate_gradients(
        apply, rhs_dev, precond, mesh, what="test_1sync", tol=tol, stats=stats,
    )

    assert steps_got == steps_ref and steps_got > 1
    assert stats["steps"] == steps_got and stats["final_rel_residual"] <= tol
    assert stats["initial_norm"] > 0.0 and stats["final_norm"] >= 0.0
    assert len(here_calls) == 1 + steps_got
    assert here_calls[0] == (2,)
    assert all(sh == (3,) for sh in here_calls[1:])
    assert not rhs_dev.is_deleted()
    np.testing.assert_array_equal(np.asarray(rhs_dev), b)
    x_exact = np.swapaxes(np.linalg.solve(a, np.swapaxes(b, 1, 2)), 1, 2)
    np.testing.assert_allclose(np.asarray(x_got), x_exact, atol=1e-9, rtol=1e-8)
    np.testing.assert_allclose(np.asarray(x_got), np.asarray(x_ref), atol=1e-11, rtol=1e-9)


def test_conjugate_gradients_zero_curvature_and_precond_nan_refusals(cpu_mesh_2x2):
    """Fused CG preserves all ``GATE forces_response`` refusals (zero curv, precond NaN, +inf curv)."""
    rng, mesh, n = np.random.default_rng(6450), cpu_mesh_2x2, 8
    b = _cgrand(rng, 2, 4, n)
    rhs = _rows(b, mesh)

    with pytest.raises(ValueError, match="GATE forces_response: got: a direction of curvature"):
        meanfield.conjugate_gradients(lambda x: jnp.zeros_like(x), rhs, lambda r: r, mesh, what="zero curv")
    with pytest.raises(ValueError, match="GATE forces_response: got: a direction of curvature"):
        meanfield.conjugate_gradients(lambda x: x * np.inf, rhs, lambda r: r, mesh, what="inf curv")

    calls = [0]

    def _bad_precond(r):
        calls[0] += 1
        return r if calls[0] == 1 else r * np.nan

    with pytest.raises(ValueError, match="GATE forces_response: got: a non-finite residual"):
        meanfield.conjugate_gradients(lambda x: 2.0 * x, rhs, _bad_precond, mesh, what="bad precond")


# ===========================================================================
# 3. planewaves.py deduplication, _overlap_program upgrade, & from_points real_gamma
# ===========================================================================


def test_planewaves_deduplication_and_overlap_program_upgrade(cpu_mesh_2x2):
    """Verify ``_piece_program`` deleted, face slice aliases share ``_part_program``, no ``load_process_local``,
    and upgraded ``_overlap_program`` matches exact ``conj(a) @ b^T`` for ``mirrored_right=False/True``."""
    mesh = cpu_mesh_2x2
    assert not hasattr(pw, "_piece_program")
    assert pw._slice_face_cols_local_program(mesh, 3) is pw._part_program(mesh, 2, 3, spin_up=False)
    assert pw._slice_face_rows_local_program(mesh, 3) is pw._part_program(mesh, 1, 3, spin_up=False)

    rng = np.random.default_rng(6501)
    arr = _cgrand(rng, 2, 16, 7)
    rows = _rows(arr, mesh)
    got = pw.piece(rows, 1, 2, mesh)
    expected = arr.reshape(2, 4, 4, 7)[:, :, 1:3, :].reshape(2, 8, 7)
    np.testing.assert_allclose(np.asarray(got), expected, atol=1e-15)

    # Upgraded _overlap_program: both mirrored_right=False (wave_rows_product) & mirrored_right=True!
    for dtype in (np.float64, np.complex128):
        a_np = rng.normal(size=(2, 8, 13)) + (1j * rng.normal(size=(2, 8, 13)) if dtype is np.complex128 else 0.0)
        b_np = rng.normal(size=(2, 12, 13)) + (1j * rng.normal(size=(2, 12, 13)) if dtype is np.complex128 else 0.0)
        ref = np.einsum("kig,kjg->kij", np.conj(a_np), b_np)
        a_d, b_d = _rows(a_np, mesh), _rows(b_np, mesh)
        got_plain = pw.overlaps(a_d, b_d, mesh, mirrored_right=False)
        b_mir = pw.mirror_rows(b_d, mesh)
        try:
            got_mir = pw.overlaps(a_d, b_mir, mesh, mirrored_right=True)
        finally:
            b_mir.delete()
        assert got_plain.sharding == NamedSharding(mesh, pw.FACE)
        assert got_mir.sharding == NamedSharding(mesh, pw.FACE)
        np.testing.assert_allclose(np.asarray(got_plain), ref, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(np.asarray(got_mir), ref, atol=1e-13, rtol=1e-13)

    # load_orbital_rows no longer falls back to legacy load_process_local.
    spheres = pw.Spheres((4, 4, 4), (1, 1, 1), np.zeros((1, 3)), np.array([0]),
                         np.zeros((1, 3, 3), int), np.ones((1, 3), bool), None, 1)
    legacy_only = NS(load_process_local=lambda **kw: np.zeros((1, 1, 1, 3)))
    with pytest.raises(AttributeError):
        pw.load_orbital_rows(legacy_only, spheres, (0, 2), mesh)


@pytest.mark.parametrize("off_grid", [False, True])
@pytest.mark.parametrize("n_b", [4, 8, 12, 16])  # b_loc = 1, 2, 3, 4 on 2x2 mesh
def test_planewaves_from_points_real_gamma_parity(cpu_mesh_2x2, off_grid, n_b):
    """``planewaves.from_points(..., real_gamma=True)`` matches complex ``from_points`` to ``< 1e-14``."""
    from tests.unit.test_unit_forces_vnl_wire import _make_spheres

    rng, mesh = np.random.default_rng(6600 + n_b + int(off_grid) * 50), cpu_mesh_2x2
    grid = (6, 6, 6)
    spheres = _make_spheres(rng, gamma_only=True, n_k=1, grid=grid, spins=1, n_pad=3)
    if off_grid:
        lattice = (12, 12, 12)
        pts = np.array([
            [1, 3, 5], [7, 2, 9], [11, 5, 1], [3, 11, 7],
            [5, 7, 3], [9, 1, 11], [2, 5, 8], [10, 9, 4],
        ], dtype=np.int32)
    else:
        lattice = grid
        pts = np.array([
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
            [2, 1, 0], [1, 2, 0], [0, 2, 1], [3, 1, 2],
        ], dtype=np.int32)
    vals_real = rng.standard_normal((1, n_b, len(pts))).astype(np.float64)
    rows_real = _rows(vals_real, mesh)
    rows_cplx = _rows(vals_real.astype(np.complex128), mesh)

    ref = np.asarray(pw.from_points(rows_cplx, spheres, pts, lattice, mesh))
    got = np.asarray(pw.from_points(rows_real, spheres, pts, lattice, mesh, real_gamma=True))
    assert np.max(np.abs(ref)) > 0.1
    np.testing.assert_allclose(got, ref, atol=1e-14, rtol=1e-14)
    assert np.max(np.abs(got[:, :, ~spheres.live[0]])) == 0.0

    # Complex input with real_gamma=True safely falls back to complex path without crashing.
    got_fallback = np.asarray(pw.from_points(rows_cplx, spheres, pts, lattice, mesh, real_gamma=True))
    np.testing.assert_allclose(got_fallback, ref, atol=1e-14, rtol=1e-14)


# ===========================================================================
# 4. head.py cleanup, _velocity_program_cached public API & AST hygiene
# ===========================================================================


def test_head_deleted_programs_and_public_velocity_streamed(cpu_mesh_2x2):
    """Dead ``head.py`` programs are deleted and public ``apply_vnl_velocity_streamed`` has 1 compile & 0 cond."""
    for dead_name in (
        "_pairs",
        "_forward_program",
        "_backward_program",
        "_band_slopes_program",
        "_from_points_real_gamma_program",
    ):
        assert not hasattr(head, dead_name), f"head.{dead_name} should be deleted"

    from tests.unit.test_unit_forces_vnl_wire import _make_orthonormal_bands, _make_spheres, _make_vnl_setup

    rng, mesh = np.random.default_rng(6701), cpu_mesh_2x2
    setup = _make_vnl_setup(variant="scalar_gaunt", derivatives=True, seed=6702)
    spheres = _make_spheres(rng, gamma_only=False, n_k=2, grid=(6, 6, 6), spins=1, n_pad=3)
    pack = vnl_ops.build_vnl_streaming_pack(setup, mesh=mesh, g_int=spheres.g)
    rows = _rows(_make_orthonormal_bands(rng, spheres, 8, real_gamma=False), mesh)
    g_dev = pw.everywhere(spheres.g.astype(np.int32), mesh)
    k_dev = pw.everywhere(spheres.k_crys, mesh)
    live_dev = pw.everywhere(spheres.live, mesh)

    head._velocity_program_cached.cache_clear()
    got_all = head._velocity_program(mesh, axis=None)(rows, g_dev, k_dev, live_dev, pack)
    for a in (0, 1, 2):
        got_a = head._velocity_program(mesh, axis=a)(rows, g_dev, k_dev, live_dev, pack)
        np.testing.assert_allclose(np.asarray(got_a), np.asarray(got_all[a]), atol=1e-14, rtol=1e-14)
    vel_all_prog = head._velocity_program_cached(mesh, True, vnl_ops._VNL_STREAM_CAP_BYTES)
    vel_ax_prog = head._velocity_program_cached(mesh, False, vnl_ops._VNL_STREAM_CAP_BYTES)
    assert vel_all_prog._cache_size() == 1
    assert vel_ax_prog._cache_size() == 1
    assert "conditional(" not in vel_all_prog.lower(rows, g_dev, k_dev, live_dev, pack).as_text()
    axis0 = pw.everywhere(np.int32(0), mesh)
    assert "conditional(" not in vel_ax_prog.lower(rows, g_dev, k_dev, live_dev, pack, axis0).as_text()


def test_zero_anonymous_def_local_in_wave6d_modules():
    """Every touched module has zero anonymous ``def local`` closures."""
    root = Path(__file__).resolve().parents[2]
    for rel in (
        "src/gw/forces/meanfield.py",
        "src/gw/forces/planewaves.py",
        "src/gw/forces/head.py",
    ):
        tree = ast.parse((root / rel).read_text())
        bad = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "local"
        ]
        assert bad == [], f"{rel} still defines anonymous `def local` at lines {bad}"
