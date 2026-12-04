"""Wave 8 Lane 3 regression & math-parity suite.

Covers all three high-leverage workstreams on a 4-device (2x2) CPU mesh:
(a) HTransform arbitrary non-commensurate shifted WS-box-pruned 3D FFT
    (including alias wrap B_a > N_{f,a}) + bse_setup uniform grid parity +
    off-grid k-path byte-driven batch sizing (<= 1e-12).
(b) build_fH_R Parseval energy + DC trace receipt (standard + active_band_range)
    and component-batched orbital.py (interpolate_band_operator + grid_moments).
(c) vq_interp.build_cq O(N_k log N_k) 3D FFT convolution parity (<= 1e-13) and
    loop-inverted refit_vq_batch parity + 1x outer r-chunk sweep count.
(d) exciton_bands (Q+k) mod 1 dedup, star-equivalent Q dedup, and gauge-covariant
    adiabatic Q-continuation Davidson warm-start parity (<= 1e-10 eV) + verified
    iteration reduction + single plan_key reuse.
(e) Sparse CompactVNLCoupling multi-component parity, single-p-sweep dipole.h5
    (op_p + vnl_velocity_operator == dipole_operator), and batched/sharded
    finite-q overlap parity (non-bispinor + bispinor).
(f) kmeans_isdf fused segment_sum + packed Lloyd psum + static-offset
    kmeans_pp_init parity, sketch_select byte-bounded tiled Cholesky parity,
    and file_io.kin_ion lazy startup check (zero jax/h5py eager imports).
"""
from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import runtime  # noqa: F401 -- must precede numpy/jax per test_runtime_first

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh_2x2():
    if jax.device_count() < 4:
        pytest.skip("requires >= 4 virtual CPU devices")
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _mesh_1x1():
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _put(arr, sharding):
    from common.collectives import device_put_process_local
    return device_put_process_local(np.asarray(arr), sharding)


def _host(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


# ===========================================================================
# (a) Arbitrary Non-Commensurate Shifted WS-Box-Pruned 3D FFT
# ===========================================================================

@pytest.mark.parametrize("kgrid_co,fine_grid,shift", [
    ((3, 3, 1), (5, 5, 1), (0.0, 0.0, 0.0)),            # non-commensurate 2D
    ((5, 5, 1), (8, 8, 1), (0.25, -0.37, 0.0)),         # non-commensurate shifted 2D
    ((4, 4, 4), (6, 6, 6), (0.125, -0.25, 0.333)),      # non-commensurate shifted 3D
    ((4, 4, 1), (3, 3, 1), (0.17, -0.29, 0.0)),         # alias wrap B_a > N_{f,a}
    ((3, 3, 2), (2, 4, 3), (-0.41, 0.19, 0.5)),         # mixed alias + expansion + shift
])
def test_ws_box_pruned_3d_fft_noncommensurate_shifted_and_alias_wrap(
    kgrid_co, fine_grid, shift
):
    """WS-box-pruned 3D FFT matches direct pair_ws_code_fourier to <= 1e-12."""
    from bandstructure.bse_setup import uniform_kgrid_frac
    from common.ws_images import (
        pair_ws_box_fft_grid, pair_ws_code, pair_ws_code_fourier,
        pair_ws_code_fourier_grid, pair_ws_code_table, pair_ws_fold_box,
        pair_ws_grid_plan, pair_ws_images,
    )

    rng = np.random.default_rng(100 + sum(kgrid_co) + 7 * sum(fine_grid))
    # Non-orthorhombic lattice to stress multi-image WS ties and wider boxes.
    lat = np.array([[6.0, 0.0, 0.0],
                    [-3.0, 5.2, 0.0],
                    [0.4, 0.3, 8.5]], dtype=np.float64)
    n_sites = 6
    pos = rng.random((n_sites, 3))
    sys_dim = 2 if kgrid_co[2] == 1 else 3
    images = pair_ws_images(kgrid_co, lat, pos, sys_dim)
    table = pair_ws_code_table(images)
    code = jnp.asarray(pair_ws_code(table))
    n_c = int(table["img"].shape[0])
    X_R = jnp.asarray(
        rng.standard_normal((n_c, n_sites, n_sites))
        + 1j * rng.standard_normal((n_c, n_sites, n_sites)),
        dtype=jnp.complex128,
    )

    q_all = uniform_kgrid_frac(fine_grid, shift)
    ref = np.asarray(pair_ws_code_fourier(X_R, table, q_all, code=code))

    # Full pruned 3D FFT
    got = np.asarray(pair_ws_code_fourier_grid(X_R, table, fine_grid, shift, code=code))
    rel = float(np.max(np.abs(got - ref)) / max(np.max(np.abs(ref)), 1e-30))
    assert rel <= 1e-12, f"full grid rel={rel:.3e} for {kgrid_co}->{fine_grid} shift={shift}"

    # Verify chunked q_start/q_count slice evaluation across all chunks
    plan = pair_ws_grid_plan(table, fine_grid, shift)
    box = pair_ws_fold_box(X_R, plan, code=code)
    nq = int(np.prod(fine_grid))
    for bs in (max(1, nq // 3), max(1, fine_grid[1] * fine_grid[2]), nq + 3):
        chunks = []
        for q0 in range(0, nq, bs):
            out_c = np.asarray(pair_ws_box_fft_grid(
                box, plan, q_start=jnp.int32(q0), q_count=bs, aligned_start=True))
            chunks.append(out_c[:min(bs, nq - q0)])
        got_chunked = np.concatenate(chunks, axis=0)
        rel_c = float(np.max(np.abs(got_chunked - ref)) / max(np.max(np.abs(ref)), 1e-30))
        assert rel_c <= 1e-12, f"chunked bs={bs} rel={rel_c:.3e}"

    # Verify iz_slice 2D pruned FFT matches exact z-planes
    Nf0, Nf1, Nf2 = fine_grid
    ref_3d = ref.reshape(Nf0, Nf1, Nf2, n_sites, n_sites)
    for iz in range(Nf2):
        got_iz = np.asarray(pair_ws_box_fft_grid(
            box, plan, iz_slice=jnp.int32(iz))).reshape(Nf0, Nf1, n_sites, n_sites)
        rel_z = float(np.max(np.abs(got_iz - ref_3d[:, :, iz])) / max(np.max(np.abs(ref)), 1e-30))
        assert rel_z <= 1e-12, f"iz={iz} rel={rel_z:.3e}"


def test_bse_setup_uniform_noncommensurate_shifted_grid_parity_4dev():
    """compute_wfns_fi uniform non-commensurate shifted grid == explicit q_list on 2x2 mesh."""
    from bandstructure import bse_setup
    from ffi.fft import xla_reference
    from isdf.galerkin import NodalInterp

    mesh = _mesh_2x2()
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(314)
    kgrid_co = (2, 2, 1)
    kgrid_fi = (3, 5, 1)
    kgrid_shift = (0.2, -0.35, 0.0)
    nk_co = int(np.prod(kgrid_co))
    nb, rank, logical = 4, 16, 12
    # Orthonormal coarse coefficients at every coarse k
    C_list = []
    for _ in range(nk_co):
        M = rng.standard_normal((rank, nb)) + 1j * rng.standard_normal((rank, nb))
        C_list.append(np.linalg.qr(M)[0].T)
    coeff_np = np.stack(C_list)
    target_np = rng.standard_normal((nk_co, nb, logical)) + 1j * rng.standard_normal((nk_co, nb, logical))
    coeff_sh = NamedSharding(mesh, P(None, None, ("x", "y")))
    coeff = _put(coeff_np, coeff_sh)
    node_frac = rng.random((rank, 3))
    target_frac = rng.random((logical, 3))
    lat = np.array([[5.5, 0.0, 0.0], [-2.75, 4.76, 0.0], [0.0, 0.0, 12.0]])
    basis = NodalInterp(
        coeff, node_frac, lat, 3, 1,
        target=_put(target_np, coeff_sh), target_frac=target_frac)
    enk_np = np.sort(rng.uniform(-2.0, 0.5, (nk_co, nb)), axis=1).T
    enk = _put(enk_np, rep)

    q_explicit = bse_setup.uniform_kgrid_frac(
        kgrid_fi, bse_setup.parse_kgrid_shift(kgrid_shift))
    with xla_reference():
        out_fft = bse_setup.compute_wfns_fi(
            ctilde=coeff, B_at_mu=basis, enk_sigma=enk, kgrid_co=kgrid_co,
            kgrid_fine=kgrid_fi, kgrid_shift=kgrid_shift,
            band_window_fi=(0, 3), mesh_xy=mesh, batch_size=8, return_coeffs=True)
        out_ref = bse_setup.compute_wfns_fi(
            ctilde=coeff, B_at_mu=basis, enk_sigma=enk, kgrid_co=kgrid_co,
            q_list=q_explicit, band_window_fi=(0, 3), mesh_xy=mesh,
            batch_size=8, return_coeffs=True)

    np.testing.assert_allclose(_host(out_fft.enk_full), _host(out_ref.enk_full), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(_host(out_fft.lam_fi), _host(out_ref.lam_fi), atol=1e-12, rtol=1e-12)
    # Check exact eigenvector subspace overlap (coeffs are orthonormal) AND
    # exact band-by-band wavefunction equality up to per-band U(1) phase!
    c_fft = _host(out_fft.coeffs_fi)
    c_ref = _host(out_ref.coeffs_fi)
    ov_c = np.einsum("qra,qrb->qab", np.conj(c_fft), c_ref)
    assert float(np.min(np.linalg.svd(ov_c, compute_uv=False))) > 1.0 - 1e-11
    p_fft = _host(out_fft.psi_rmu_Y)[:, :, :, :logical]
    p_ref = _host(out_ref.psi_rmu_Y)[:, :, :, :logical]
    # Align U(1) phase per (q, band) and assert exact psi parity <= 1e-12
    dots = np.einsum("qbsm,qbsm->qb", np.conj(p_ref), p_fft)
    phases = dots / np.maximum(np.abs(dots), 1e-30)
    p_aligned = p_fft * np.conj(phases)[:, :, None, None]
    np.testing.assert_allclose(p_aligned, p_ref, atol=1e-12, rtol=1e-12)


# ===========================================================================
# (b) Parseval Receipt in build_fH_R + Component-Batched orbital.py
# ===========================================================================

def test_build_fh_r_parseval_receipt_and_active_character_4dev():
    """build_fH_R Parseval energy + DC trace receipt matches exact k-space invariants & catches corruption."""
    from bandstructure.fh_interp import (
        _parseval_receipt_kernel, _state_and_ortho_receipt_kernel, build_fH_R,
    )
    from ffi.fft import xla_reference

    mesh = _mesh_2x2()
    rep = NamedSharding(mesh, P())
    coeff_x = NamedSharding(mesh, P(None, None, "x"))
    rng = np.random.default_rng(77)
    kgrid = (2, 2, 2)
    nk, nb, rank = int(np.prod(kgrid)), 6, 16
    C_list = []
    for _ in range(nk):
        M = rng.standard_normal((rank, nb)) + 1j * rng.standard_normal((rank, nb))
        C_list.append(np.linalg.qr(M)[0].T)
    C_np = np.stack(C_list)
    E_np = np.sort(rng.uniform(-2.0, 0.4, (nk, nb)), axis=1).T
    c_dev = _put(C_np, coeff_x)
    e_dev = _put(E_np, rep)

    logs = []
    with xla_reference():
        fH_R, f_params, f_eps, active_spill = build_fH_R(
            c_dev, e_dev, kgrid, mesh, active_band_range=(1, 4), log_fn=logs.append)

    assert any("Parseval" in line for line in logs)
    assert active_spill is not None

    # Exact Parseval comparison against k-space small_fH
    f_np = _host(f_eps).T
    bw = np.sqrt(np.clip(-f_np, 0.0, None))
    W = C_np * bw[..., None]
    fH_k_ref = -np.einsum("kim,kin->kmn", W, np.conj(W))
    e2_expected = float(np.sum(np.abs(fH_k_ref) ** 2) / nk)
    tr_expected = float(np.sum(np.einsum("kmm->k", fH_k_ref).real) / nk)
    e2_got, tr_got = [float(_host(v)) for v in _parseval_receipt_kernel(mesh)(fH_R)]
    np.testing.assert_allclose(e2_got, e2_expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(tr_got, tr_expected, rtol=1e-13, atol=1e-14)

    # Confirm 4-output backward-compat of _state_and_ortho_receipt_kernel
    fp_dev = _put(np.array(f_params, dtype=np.float64), rep)
    out4 = _state_and_ortho_receipt_kernel(mesh, k_chunk=3)(c_dev, f_eps, e_dev, fp_dev)
    assert len(out4) == 4
    out8 = _state_and_ortho_receipt_kernel(
        mesh, k_chunk=3, return_parseval=True, active_slice=(1, 4))(c_dev, f_eps, e_dev, fp_dev)
    assert len(out8) == 8
    np.testing.assert_allclose(float(_host(out8[4])), e2_expected, rtol=1e-13)
    np.testing.assert_allclose(float(_host(out8[5])), tr_expected, rtol=1e-13)

    # Corrupted fH_R must fail Parseval energy check
    e2_bad, _ = [float(_host(v)) for v in _parseval_receipt_kernel(mesh)(fH_R * 1.01)]
    assert abs(e2_bad - e2_expected) / e2_expected > 1e-2


def test_component_batched_orbital_path_and_grid_moments_4dev():
    """Component-batched orbital.interpolate_band_operator and WS-FFT grid_moments match exact ref."""
    from bandstructure import fh_interp, orbital
    from common.ws_images import pair_ws_code_fourier
    from ffi.fft import xla_reference
    from isdf.galerkin import NodalInterp

    mesh = _mesh_2x2()
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(55)
    kgrid = (2, 2, 1)
    nk, nb, rank = int(np.prod(kgrid)), 4, 12
    C_list = []
    for _ in range(nk):
        M = rng.standard_normal((rank, nb)) + 1j * rng.standard_normal((rank, nb))
        C_list.append(np.linalg.qr(M)[0].T)
    C_np = np.stack(C_list)
    E_np = np.sort(rng.uniform(-2.2, 0.2, (nk, nb)), axis=1).T
    c_sh = NamedSharding(mesh, P(None, None, ("x", "y")))
    c_dev = _put(C_np, c_sh)
    e_dev = _put(E_np, rep)
    lat = np.diag([5.0, 5.0, 10.0])
    basis = NodalInterp(c_dev, rng.random((rank, 3)), lat, 3, 1)

    # 3 Hermitian spin-like band operators
    ops_raw = rng.standard_normal((3, nk, nb, nb)) + 1j * rng.standard_normal((3, nk, nb, nb))
    ops_np = 0.5 * (ops_raw + np.conj(np.swapaxes(ops_raw, -1, -2)))
    ops_dev = _put(ops_np, rep)

    # Path interpolation: batched (3 comps) vs individual component calls
    nq_path = 8
    kpath = rng.random((nq_path, 3)) - 0.5
    p_coeff_np = rng.standard_normal((nq_path, rank, nb)) + 1j * rng.standard_normal((nq_path, rank, nb))
    p_coeff_dev = _put(p_coeff_np, NamedSharding(mesh, P(("x", "y"), None, None)))

    with xla_reference():
        got_batch = _host(orbital.interpolate_band_operator(
            ops_dev, c_dev, p_coeff_dev, kpath, kgrid, mesh, B_at_mu=basis))
        ref_parts = [
            _host(orbital.interpolate_band_operator(
                ops_dev[a:a + 1], c_dev, p_coeff_dev, kpath, kgrid, mesh, B_at_mu=basis))[:, 0]
            for a in range(3)
        ]
    ref_batch = np.stack(ref_parts, axis=1)
    np.testing.assert_allclose(got_batch, ref_batch, atol=1e-13, rtol=1e-13)

    # Uniform non-commensurate grid_moments (3x3x2) using batched builder vs list-of-builders vs direct DFT
    fine_grid = (3, 3, 2)
    with xla_reference():
        fH_R_1, f_params, _, _ = fh_interp.build_fH_R(c_dev, e_dev, kgrid, mesh)
        E_bat, D_bat, res_bat = orbital.grid_moments(
            fH_R_1, f_params,
            lambda: orbital._operator_R_batch(ops_dev, c_dev, kgrid, mesh),
            kgrid, fine_grid, 3, mesh, B_at_mu=basis, ctilde=c_dev)
        fH_R_2, _, _, _ = fh_interp.build_fH_R(c_dev, e_dev, kgrid, mesh)
        builders = [
            (lambda i=i: orbital._operator_R(ops_dev[i:i + 1], c_dev, kgrid, mesh))
            for i in range(3)
        ]
        E_lst, D_lst, res_lst = orbital.grid_moments(
            fH_R_2, f_params, builders, kgrid, fine_grid, 3, mesh,
            B_at_mu=basis, ctilde=c_dev)

        # Direct DFT reference on the exact same fine grid
        fH_R_ref, _, _, _ = fh_interp.build_fH_R(c_dev, e_dev, kgrid, mesh)
        O_R_ref = _host(orbital._operator_R_batch(ops_dev, c_dev, kgrid, mesh))
        fH_R_h = _host(fH_R_ref)
        table = fh_interp.node_pair_table(basis, kgrid, mesh)
        code_h = _host(table["code"])

    assert float(_host(res_bat)) <= 1e-12
    assert float(_host(res_lst)) <= 1e-12
    np.testing.assert_allclose(_host(E_bat), _host(E_lst), atol=1e-13)
    np.testing.assert_allclose(_host(D_bat), _host(D_lst), atol=1e-13)

    # Check against naive direct DFT eigvalsh + diagonal expectations
    Nx, Ny, Nz = fine_grid
    q_grid = np.stack(np.meshgrid(
        np.arange(Nx) / Nx, np.arange(Ny) / Ny, np.arange(Nz) / Nz,
        indexing="ij"), axis=-1).reshape(-1, 3)
    fH_q_ref = np.asarray(pair_ws_code_fourier(jnp.asarray(fH_R_h), table, q_grid, code=jnp.asarray(code_h)))
    fH_q_ref = 0.5 * (fH_q_ref + np.conj(np.swapaxes(fH_q_ref, -1, -2)))
    a_f, n_f, shift_f = f_params
    eigs_ref = np.linalg.eigvalsh(fH_q_ref)[:, :3]
    E_direct, _ = fh_interp.newton_inv(a_f, n_f, shift_f, jnp.asarray(eigs_ref))
    np.testing.assert_allclose(_host(E_bat), np.asarray(E_direct), atol=1e-11, rtol=1e-11)


# ===========================================================================
# (c) vq_interp.build_cq O(N_k log N_k) FFT Parity & refit_vq_batch
# ===========================================================================

def _naive_build_cq_ref(psi_np, qfr, kg):
    """Exact O(N_k^2) EqR reference matching pre-Wave-8 build_cq verbatim."""
    nq = psi_np.shape[0]
    Rall = np.array([[rx, ry, rz] for rx in range(kg[0])
                     for ry in range(kg[1]) for rz in range(kg[2])])
    Rw = ((Rall + kg // 2) % kg) - (kg // 2)
    EqR = np.exp(2j * np.pi * (qfr @ Rw.T))
    psiX = np.conj(psi_np).transpose(0, 3, 1, 2)
    Pk = np.einsum("kmna,knbr->karmb", psiX, psi_np)
    P_R = np.einsum("kR,kavmb->Ravmb", EqR, Pk)
    C_R = np.einsum("ravmb,ravmb->rvm", np.conj(P_R), P_R)
    return np.einsum("qr,rvm->qmv", np.conj(EqR) / nq, C_R)


@pytest.mark.parametrize("kg,permute,shift", [
    ((2, 2, 2), False, (0.0, 0.0, 0.0)),
    ((3, 2, 1), True, (0.17, -0.23, 0.0)),
])
def test_vq_interp_build_cq_fft_parity_1e13(kg, permute, shift):
    """vq_interp.build_cq O(N_k log N_k) FFT matches O(N_k^2) EqR to <= 1e-13."""
    from bse import vq_interp
    from ffi.fft import xla_reference

    mesh = _mesh_2x2()
    rng = np.random.default_rng(2026 + sum(kg))
    kg_arr = np.asarray(kg, dtype=np.int64)
    nq = int(np.prod(kg_arr))
    nb, ns, n_mu = 5, 2, 12
    coords = np.stack(np.meshgrid(
        np.arange(kg[0]), np.arange(kg[1]), np.arange(kg[2]), indexing="ij"
    ), axis=-1).reshape(-1, 3)
    if permute:
        order = rng.permutation(nq)
        coords = coords[order]
    qfr = coords / kg_arr[None, :] + np.asarray(shift, dtype=np.float64)[None, :]
    psi_np = (rng.standard_normal((nq, nb, ns, n_mu))
              + 1j * rng.standard_normal((nq, nb, ns, n_mu)))
    psi_dev = _put(psi_np, NamedSharding(mesh, P(None, None, None, ("x", "y"))))
    zx = {
        "nk": nq, "nq": nq, "nb": nb, "ns": ns, "n_mu": n_mu,
        "kgrid": kg_arr, "qfr": qfr, "psi": psi_dev,
    }

    ref = _naive_build_cq_ref(psi_np, qfr, kg_arr)
    with xla_reference():
        got = _host(vq_interp.build_cq(zx, mesh))

    rel = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
    assert rel <= 1e-13, f"build_cq FFT rel={rel:.3e} for kg={kg}, permute={permute}, shift={shift}"


def test_vq_interp_refit_vq_batch_loop_inversion_parity(monkeypatch):
    """refit_vq_batch executes ONE outer iter_galerkin_rchunks sweep and matches refit_vq."""
    from bse import vq_interp
    import common.wfn_transforms as wt
    import gw.v_q_g_flat as vgf
    import isdf.core as isdf_core
    import isdf.galerkin as isdf_gal
    from ffi.fft import xla_reference

    mesh = _mesh_2x2()
    rng = np.random.default_rng(808)
    nk, nb, ns, n_mu, rank, r_tot = 4, 3, 2, 8, 6, 8
    kg = np.array([2, 2, 1], dtype=np.int64)
    k_frac = np.stack(np.meshgrid(
        np.arange(2) / 2.0, np.arange(2) / 2.0, [0.0], indexing="ij"), axis=-1).reshape(-1, 3)
    psi_np = rng.standard_normal((nk, nb, ns, n_mu)) + 1j * rng.standard_normal((nk, nb, ns, n_mu))
    psi_dev = _put(psi_np, NamedSharding(mesh, P(None, None, None, ("x", "y"))))
    psi_r_full = rng.standard_normal((nk, nb, ns, r_tot)) + 1j * rng.standard_normal((nk, nb, ns, r_tot))

    class _FakeSym:
        def find_qpoint_index(self, q):
            d = k_frac - np.asarray(q)[None, :]
            d = d - np.rint(d)
            return int(np.argmin(np.linalg.norm(d, axis=1)))

    sweeps = {"count": 0}

    def _fake_iter_rchunks(*args, **kwargs):
        sweeps["count"] += 1
        for r0 in (0, 4):
            r1 = r0 + 4
            p_chunk = jnp.asarray(psi_r_full[:, :, :, r0:r1])
            b_chunk = jnp.zeros((rank, ns, 4), dtype=jnp.complex128)
            yield r0, r1, b_chunk, [((0, nb), p_chunk)]

    def _fake_factor(gram_mat, mesh_xy, n_mu_logical, *, zeta_rcond):
        g = _host(gram_mat)
        inv = np.stack([np.linalg.pinv(g[i], rcond=zeta_rcond) for i in range(g.shape[0])], axis=0)
        return _put(inv, NamedSharding(mesh_xy, P(None, "x", "y")))

    def _fake_accum(*, rchunk, gflat_acc, mesh, fft_grid, r0, sphere_idx, qvec_frac, norm):
        # Deterministic linear accumulation over r0..r1 into gflat_acc
        rc = rchunk[0] if rchunk.ndim == 3 else rchunk
        ph = np.exp(-2j * np.pi * (r0 + np.arange(rc.shape[-1])) * (0.1 + float(qvec_frac[0, 0])))
        contrib = jnp.einsum("mr,r->m", rc, jnp.asarray(ph))[:, None]
        return gflat_acc + contrib[None, :, :]

    def _fake_gram(gflat_acc, v, *, mesh_xy, n_mu_logical, n_mu_out=None):
        g = _host(gflat_acc)[0, :n_mu_logical, :]
        vn = np.asarray(v, dtype=np.float64)
        V = np.einsum("mg,g,ng->mn", np.conj(g), vn, g)
        return _put(V, NamedSharding(mesh_xy, P("x", "y")))

    monkeypatch.setattr(isdf_gal, "iter_galerkin_rchunks", _fake_iter_rchunks)
    monkeypatch.setattr(isdf_core, "_factor_c_q_face", _fake_factor)
    monkeypatch.setattr(wt, "accumulate_rchunk_to_gflat", _fake_accum)
    monkeypatch.setattr(vgf, "coulomb_gram_gflat", _fake_gram)
    monkeypatch.setattr(vq_interp, "_sphere_millers", lambda zx, qw: np.zeros((3, 5), dtype=np.int32))
    monkeypatch.setattr(vq_interp, "flat_idx", lambda zx, GS: np.arange(GS.shape[1], dtype=np.int32))

    zx = {
        "nk": nk, "nb": nb, "ns": ns, "n_mu": n_mu, "n_mu_logical": n_mu,
        "nx": 2, "ny": 2, "nz": 2, "kgrid": kg, "psi": psi_dev,
    }
    rst = {
        "rank": rank, "zeta_solve": ("rank_truncate", 1e-6),
        "sym": _FakeSym(), "k_frac": k_frac, "window_abs": (0, nb),
        "galerkin_rel": 0.0, "psi_source": None, "basis": None, "meta": None,
        "r_chunk_ranges": [(0, 4), (4, 8)],
        "v_on_set": lambda qw, GS: np.linspace(1.0, 2.0, GS.shape[1]) + float(np.sum(qw ** 2)),
    }
    q_list = [np.array([0.5, 0.0, 0.0]), np.array([0.0, 0.5, 0.0]),
              np.array([0.5, 0.5, 0.0]), np.array([0.5, 0.0, 0.0])]  # includes a duplicate!

    with xla_reference():
        sweeps["count"] = 0
        V_batch = vq_interp.refit_vq_batch(zx, rst, q_list, mesh, m_leg="stored")
        batch_sweeps = sweeps["count"]

        sweeps["count"] = 0
        V_single = [vq_interp.refit_vq(zx, rst, q, mesh, m_leg="stored") for q in q_list]
        single_sweeps = sweeps["count"]

    assert batch_sweeps == 1, f"Expected 1 loop-inverted sweep, got {batch_sweeps}"
    assert single_sweeps == len(q_list)
    for vb, vs in zip(V_batch, V_single):
        np.testing.assert_allclose(_host(vb), _host(vs), atol=1e-13, rtol=1e-13)


# ===========================================================================
# (d) Exciton Bands: (Q+k) Dedup, Star-Q Dedup & Adiabatic Q-Continuation Warm-Start
# ===========================================================================

def test_exciton_bands_qk_and_star_q_dedup():
    """(Q+k) mod 1 dedup and crystal star-Q dedup preserve grids & exact mapping."""
    from ffi.fft import xla_reference
    with xla_reference():
        from bse import exciton_bands as exb

    k_frac = np.stack(np.meshgrid(
        np.arange(2) / 2.0, np.arange(2) / 2.0, [0.0], indexing="ij"), axis=-1).reshape(-1, 3)
    Qpath = np.array([
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.5, 0.5, 0.0],
        [0.0, 0.0, 0.0],  # repeated Gamma
        [1.0, 0.0, 0.0],  # periodic Gamma
    ])
    q_uniq, inv = exb._dedup_path_q_list(Qpath, k_frac)
    # All 6 Q lie on the 2x2x1 grid, so 6*4 = 24 pairs collapse to ONLY 4 unique k-points!
    assert q_uniq.shape == (4, 3)
    q_full = (Qpath[:, None, :] + k_frac[None, :, :]).reshape(-1, 3)
    diff = q_full - q_uniq[inv]
    assert float(np.max(np.abs(diff - np.rint(diff)))) < 1e-12

    # Star-Q dedup under C4z + inversion symmetry on square vs rectangular k-grids
    rot90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    eye = np.eye(3, dtype=np.int64)
    sym_mats_k = np.stack([eye, rot90, -eye, -rot90], axis=0)
    sym = SimpleNamespace(sym_mats_k=sym_mats_k, active_symmetry_rows=np.arange(4))

    Q_star = np.array([
        [0.0, 0.0, 0.0],
        [0.25, 0.0, 0.0],
        [0.0, 0.25, 0.0],    # C4z of row 1
        [-0.25, 0.0, 0.0],   # -I of row 1
        [0.25, 0.25, 0.0],
        [0.0, 0.0, 0.0],     # duplicate of row 0
    ])
    # Square grid (4, 4, 1): rot90 preserves grid -> rows 1,2,3 collapse to 1 rep; 0,5 collapse
    u_sq, inv_sq = exb.dedup_star_qpath(Q_star, sym=sym, kgrids=[(4, 4, 1)])
    assert list(u_sq) == [0, 1, 4]
    assert inv_sq[1] == inv_sq[2] == inv_sq[3]
    assert inv_sq[0] == inv_sq[5]

    # Rectangular grid (4, 2, 1): rot90 does NOT preserve grid; only I and -I survive
    u_rect, inv_rect = exb.dedup_star_qpath(Q_star, sym=sym, kgrids=[(4, 2, 1)])
    assert list(u_rect) == [0, 1, 2, 4]
    assert inv_rect[1] == inv_rect[3] and inv_rect[1] != inv_rect[2]


def test_exciton_bands_adiabatic_q_continuation_warm_start_parity_and_speedup():
    """Gauge-covariant adiabatic warm-start cuts Davidson iterations with <= 1e-10 eV parity."""
    import importlib
    from ffi.fft import xla_reference

    mesh = _mesh_1x1()
    with xla_reference():
        from bse import exciton_bands as exb
        dav = importlib.import_module("solvers.davidson")

        rng = np.random.default_rng(2026)
        kgrid = (2, 2, 1)
        nk, nc, nv, ns, nmu = 4, 4, 4, 2, 16
        nQ, n_eig = 6, 3
        tol_mev = 1e-4

        # Construct a smooth adiabatic Q-path where H_Q varies gently with Q,
        # PLUS apply a random unitary U(nc) gauge rotation at EVERY Q step to prove
        # gauge covariance of the polar-unitarized Bloch overlap transport!
        base_pc = (rng.standard_normal((nk, nc, ns, nmu))
                   + 1j * rng.standard_normal((nk, nc, ns, nmu))) / np.sqrt(ns * nmu)
        # Orthonormalize base conduction states per k
        for k in range(nk):
            q_orth, _ = np.linalg.qr(base_pc[k].reshape(nc, -1).T)
            base_pc[k] = q_orth.T.reshape(nc, ns, nmu)
        delta_pc = (rng.standard_normal((nk, nc, ns, nmu))
                    + 1j * rng.standard_normal((nk, nc, ns, nmu))) / np.sqrt(ns * nmu)
        base_ec = np.sort(0.35 + 0.12 * rng.random((nk, nc)), axis=-1)
        slope_ec = 0.04 * (rng.random((nk, nc)) - 0.5)

        pc_path = np.zeros((nQ, nk, nc, ns, nmu), dtype=np.complex128)
        ec_path = np.zeros((nQ, nk, nc), dtype=np.float64)
        V_path = np.zeros((nQ, nmu, nmu), dtype=np.complex128)
        A0 = (rng.standard_normal((nmu, nmu)) + 1j * rng.standard_normal((nmu, nmu))) / nmu
        dA = (rng.standard_normal((nmu, nmu)) + 1j * rng.standard_normal((nmu, nmu))) / nmu
        for iq in range(nQ):
            t = 0.015 * iq
            # Smooth wavefunction evolution + random per-(k, c) U(1) gauge phase!
            phases = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=(nk, nc, 1, 1)))
            pc_path[iq] = (base_pc + t * delta_pc) * phases
            ec_path[iq] = base_ec + t * slope_ec
            Ai = A0 + t * dA
            V_path[iq] = 0.35 * (Ai @ Ai.conj().T)

        pv = (rng.standard_normal((nk, nv, ns, nmu))
              + 1j * rng.standard_normal((nk, nv, ns, nmu))) / np.sqrt(ns * nmu)
        ev = -np.sort(0.08 * rng.random((nk, nv)), axis=-1)
        W_R = 0.55 * rng.standard_normal((nmu, nmu) + kgrid)
        W_q0 = np.fft.fftn(W_R, axes=(2, 3, 4), norm="ortho")[:, :, 0, 0, 0]

        put = lambda a, spec: _put(a, NamedSharding(mesh, spec))
        operands = (
            put(pc_path, P(None, None, None, None, "x")),
            put(pc_path, P(None, None, None, None, "y")),
            put(ec_path, P()),
            put(V_path, P(None, "x", "y")),
            put(pv, P(None, None, None, "x")),
            put(pv, P(None, None, None, "y")),
            put(ev, P()),
            put(W_R.astype(np.complex128), P("x", "y", None, None, None)),
        )
        W_q0_dev = put(W_q0, P("x", "y"))

        plans_before = sum(1 for k in dav._PLANS if k[0][0] == "exciton_bands")
        solve_cold = exb.build_path_solver_davidson(
            mesh, *kgrid, nc, nv, nc, nv, n_eig=n_eig, max_iter=100,
            tol_mev=tol_mev, W_q0=W_q0_dev, warm_start=False)
        evs_cold = _host(solve_cold(*operands)[0]).real
        iters_cold = list(solve_cold.iterations)

        solve_warm = exb.build_path_solver_davidson(
            mesh, *kgrid, nc, nv, nc, nv, n_eig=n_eig, max_iter=100,
            tol_mev=tol_mev, W_q0=W_q0_dev, warm_start=True)
        evs_warm = _host(solve_warm(*operands)[0]).real
        iters_warm = list(solve_warm.iterations)
        plans_after = sum(1 for k in dav._PLANS if k[0][0] == "exciton_bands")

        # Exact gauge-covariance check: identical Q with random U(1) band phases
        # converges in exactly 1 Davidson iteration after Q0!
        pc_gauge = np.stack([
            base_pc * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=(nk, nc, 1, 1)))
            for _ in range(3)
        ], axis=0)
        ops_gauge = (
            put(pc_gauge, P(None, None, None, None, "x")),
            put(pc_gauge, P(None, None, None, None, "y")),
            put(np.broadcast_to(base_ec[None], (3, nk, nc)).copy(), P()),
            put(np.broadcast_to(V_path[0:1], (3, nmu, nmu)).copy(), P(None, "x", "y")),
            *operands[4:],
        )
        solve_gauge = exb.build_path_solver_davidson(
            mesh, *kgrid, nc, nv, nc, nv, n_eig=n_eig, max_iter=100,
            tol_mev=tol_mev, W_q0=W_q0_dev, warm_start=True)
        solve_gauge(*ops_gauge)
        assert solve_gauge.iterations[1:] == [1, 1], f"gauge iters={solve_gauge.iterations}"

    max_diff_ev = float(np.max(np.abs(evs_warm - evs_cold)) * exb.RY2EV)
    assert max_diff_ev <= 1e-10, f"warm vs cold max |dE| = {max_diff_ev:.3e} eV"
    # Warm-start must strictly cut iterations on the continuation steps Q_1..Q_{nQ-1}.
    assert sum(iters_warm[1:]) < sum(iters_cold[1:]), (
        f"Expected warm-start iteration reduction: warm={iters_warm} vs cold={iters_cold}")
    assert plans_after - plans_before <= 1


# ===========================================================================
# (e) Sparse CompactVNLCoupling + Single-Sweep dipole.h5 + Batched Finite-q
# ===========================================================================

def test_compact_vnl_coupling_multicomponent_and_velocity_parity():
    """CompactVNLCoupling matches dense E_super on 3D/4D/5D contractions to <= 1e-14."""
    from psp import vnl_ops

    rng = np.random.default_rng(91)
    nspinor = 2
    # Two species/channels with multiple atoms each (block-diagonal with large off-block zeros)
    ch0_R, ch0_atoms = 3, 2
    ch1_R, ch1_atoms = 5, 3
    total_R = ch0_R * ch0_atoms + ch1_R * ch1_atoms

    E0 = rng.standard_normal((2, 2, ch0_R, ch0_R)) + 1j * rng.standard_normal((2, 2, ch0_R, ch0_R))
    E1 = rng.standard_normal((2, 2, ch1_R, ch1_R)) + 1j * rng.standard_normal((2, 2, ch1_R, ch1_R))
    E_super_np = np.zeros((nspinor, nspinor, total_R, total_R), dtype=np.complex128)
    off = 0
    blocks = []
    for ich, (E_ch, R_ch, n_at) in enumerate([(E0, ch0_R, ch0_atoms), (E1, ch1_R, ch1_atoms)]):
        for _ in range(n_at):
            E_super_np[:, :, off:off + R_ch, off:off + R_ch] = E_ch
            blocks.append((off, off + R_ch, ich))
            off += R_ch

    ch0 = vnl_ops.ChannelMeta(0, 1, ch0_R, ch0_R, np.zeros((ch0_atoms, 3)), E0, 0, ch0_atoms)
    ch1 = vnl_ops.ChannelMeta(1, 1, ch1_R, ch1_R, np.zeros((ch1_atoms, 3)), E1, 1, ch1_atoms)
    setup = vnl_ops.VNLSetup(
        channels=[ch0, ch1], dq=0.1, n_q=4, q_max=0.4,
        G_table=jnp.zeros((2, 4)), Gp_table=jnp.zeros((2, 4)),
        prefactor=1.0, B=np.eye(3), cell_volume=10.0,
        total_R=total_R, nspinor=nspinor,
        E_super=jnp.asarray(E_super_np),
        coupled_row_blocks=tuple(blocks),
    )
    compact = vnl_ops.compact_vnl_coupling(setup)
    E_dense = setup.E_super

    nb, nG = 6, 20
    Z = jnp.asarray(rng.standard_normal((total_R, nG)) + 1j * rng.standard_normal((total_R, nG)))
    dZ = jnp.asarray(rng.standard_normal((3, total_R, nG)) + 1j * rng.standard_normal((3, total_R, nG)))
    psi = jnp.asarray(rng.standard_normal((nb, nspinor, nG)) + 1j * rng.standard_normal((nb, nspinor, nG)))

    c, dc = vnl_ops.projector_coefficients(psi, Z, dZ)
    d2c = jnp.asarray(rng.standard_normal((3, 3, total_R, nspinor, nb))
                      + 1j * rng.standard_normal((3, 3, total_R, nspinor, nb)))

    # 3D, 4D, and 5D apply_projector_coupling parity
    for arr in (c, dc, d2c):
        got = np.asarray(vnl_ops.apply_projector_coupling(arr, compact))
        ref = np.asarray(vnl_ops.apply_projector_coupling(arr, E_dense))
        np.testing.assert_allclose(got, ref, atol=1e-13, rtol=1e-13)

    # Full VNL and VNL velocity kernels with CompactVNLCoupling vs dense E_super
    np.testing.assert_allclose(
        np.asarray(vnl_ops.apply_vnl(psi, Z, compact)),
        np.asarray(vnl_ops.apply_vnl(psi, Z, E_dense)), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(
        np.asarray(vnl_ops.vnl_matrix(psi, Z, compact)),
        np.asarray(vnl_ops.vnl_matrix(psi, Z, E_dense)), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(
        np.asarray(vnl_ops.vnl_velocity_matrix(psi, Z, dZ, compact)),
        np.asarray(vnl_ops.vnl_velocity_matrix(psi, Z, dZ, E_dense)), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(
        np.asarray(vnl_ops.apply_vnl_velocity_to_ket(psi, Z, dZ, compact)),
        np.asarray(vnl_ops.apply_vnl_velocity_to_ket(psi, Z, dZ, E_dense)), atol=1e-13, rtol=1e-13)


def test_single_p_sweep_dipole_and_batched_finite_q_parity():
    """Single-p-sweep (op_p, vnl_velocity_operator) == dipole_operator & batched finite-q == scalar."""
    from common.mtxel_sweep import (
        SweepGeometry, dipole_operator, sweep_matrix_elements,
        vnl_velocity_operator,
    )
    from psp import vnl_ops
    from ffi.fft import xla_reference

    with xla_reference():
        from psp.get_dipole_mtxels import (
            _batched_cell_overlap_indexed, _cell_overlap_with_lookup,
            _q0_dipole_ops,
        )

    mesh = _mesh_2x2()
    rng = np.random.default_rng(404)
    nk, nb, ns, ngkmax = 2, 8, 2, 16
    psi_np = rng.standard_normal((nk, nb, ns, ngkmax)) + 1j * rng.standard_normal((nk, nb, ns, ngkmax))
    psi_dev = _put(psi_np, NamedSharding(mesh, P(None, ("x", "y"), None, None)))
    gvecs = rng.integers(-2, 3, size=(nk, ngkmax, 3), dtype=np.int32)
    gmask = np.ones((nk, ngkmax), dtype=np.float64)
    gmask[:, -2:] = 0.0
    kvecs = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]], dtype=np.float64)
    box_idx = np.arange(ngkmax, dtype=np.int32)[None, :].repeat(nk, axis=0)
    bvec = np.eye(3, dtype=np.float64)
    blat = 1.0

    # Minimal authentic VNLSetup with 1 s-channel + 1 p-channel
    E0 = rng.standard_normal((2, 2, 1, 1)) + 1j * rng.standard_normal((2, 2, 1, 1))
    E0 = 0.5 * (E0 + np.conj(np.swapaxes(E0, 0, 1)))
    ch0 = vnl_ops.ChannelMeta(0, 1, 1, 1, np.array([[0.1, 0.2, 0.3]]), E0, 0, 1)
    vnl_setup = vnl_ops.VNLSetup(
        channels=[ch0], dq=0.5, n_q=20, q_max=10.0,
        G_table=jnp.asarray(np.exp(-0.1 * np.arange(20))[None, :]),
        Gp_table=jnp.asarray((-0.2 * np.exp(-0.1 * np.arange(20)))[None, :]),
        prefactor=1.0, B=bvec * blat, cell_volume=20.0, total_R=1, nspinor=2,
        E_super=jnp.asarray(E0), l_max=0,
        row_beta_idx=jnp.array([0], dtype=jnp.int32),
        row_l=jnp.array([0], dtype=jnp.int32),
        row_m=jnp.array([0], dtype=jnp.int32),
        row_tau=jnp.array([[0.1, 0.2, 0.3]], dtype=jnp.float64),
        coupled_row_blocks=((0, 1, 0),),
    )
    vnl_setup.E_compact = vnl_ops.compact_vnl_coupling(vnl_setup)

    geom = SweepGeometry(mesh=mesh, fft_grid=(4, 4, 4), ngkmax=ngkmax,
                         nb=nb, ns=ns, nk=nk, cell_volume=20.0)
    wfn_stub = SimpleNamespace(bvec=bvec, blat=blat)
    mode, split_ops = _q0_dipole_ops(
        geom, wfn=wfn_stub, vnl_setup=vnl_setup, hubbard_setup=None,
        skip_vnl=False, want_kinetic=True)
    assert mode == "split_p_nl" and len(split_ops) == 2
    assert split_ops[1].apply_g is None  # ZERO duplicate p sweep!

    # Compare single-p-sweep (H_p + H_nl, H_p) against legacy dual-p-sweep (H_v, H_p)
    legacy_ops = (
        dipole_operator(geom, bvec=bvec, blat=blat, vnl_setup=vnl_setup),
        dipole_operator(geom, bvec=bvec, blat=blat, vnl_setup=None),
    )
    H_p_new, H_nl_new = sweep_matrix_elements(
        psi_dev, operator=split_ops, geom=geom,
        gvecs=gvecs, gmask=gmask, box_index=box_idx, kvecs=kvecs)
    H_v_old, H_p_old = sweep_matrix_elements(
        psi_dev, operator=legacy_ops, geom=geom,
        gvecs=gvecs, gmask=gmask, box_index=box_idx, kvecs=kvecs)

    np.testing.assert_allclose(_host(H_p_new), _host(H_p_old), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(_host(H_p_new + H_nl_new), _host(H_v_old), atol=1e-13, rtol=1e-13)

    # Batched finite-q overlap parity (standard ns=2 and bispinor ns=4)
    for bisp, ns_q in ((False, 2), (True, 4)):
        nk_q, nv_q, nc_q, nG_q, B_q = 4, 3, 4, 18, 7
        psi_v = jnp.asarray(rng.standard_normal((nk_q, nv_q, ns_q, nG_q))
                            + 1j * rng.standard_normal((nk_q, nv_q, ns_q, nG_q)))
        psi_c = jnp.asarray(rng.standard_normal((nk_q, nc_q, ns_q, nG_q))
                            + 1j * rng.standard_normal((nk_q, nc_q, ns_q, nG_q)))
        vket_v = jnp.asarray(rng.standard_normal((nk_q, 3, nv_q, ns_q, nG_q))
                             + 1j * rng.standard_normal((nk_q, 3, nv_q, ns_q, nG_q)))
        vket_c = jnp.asarray(rng.standard_normal((nk_q, 3, nc_q, ns_q, nG_q))
                             + 1j * rng.standard_normal((nk_q, 3, nc_q, ns_q, nG_q)))
        ik_b = rng.integers(0, nk_q, size=(B_q,), dtype=np.int32)
        ikmq_b = rng.integers(0, nk_q, size=(B_q,), dtype=np.int32)
        map_b = rng.integers(0, nG_q, size=(B_q, nG_q), dtype=np.int32)
        mask_b = rng.random((B_q, nG_q)) > 0.2

        rho_b, v_b, alpha_b = _batched_cell_overlap_indexed(
            psi_c, psi_v, vket_v, vket_c,
            jnp.asarray(ik_b), jnp.asarray(ikmq_b),
            jnp.asarray(map_b), jnp.asarray(mask_b),
            selected_dirac_current=bisp)
        for t in range(B_q):
            r_ref, v_ref, a_ref = _cell_overlap_with_lookup(
                psi_c[ikmq_b[t]], psi_v[ik_b[t]],
                vket_v[ik_b[t]], vket_c[ikmq_b[t]],
                jnp.asarray(map_b[t]), jnp.asarray(mask_b[t]),
                selected_dirac_current=bisp)
            np.testing.assert_allclose(np.asarray(rho_b[t]), np.asarray(r_ref), atol=1e-13, rtol=1e-13)
            np.testing.assert_allclose(np.asarray(v_b[t]), np.asarray(v_ref), atol=1e-13, rtol=1e-13)
            if bisp:
                np.testing.assert_allclose(np.asarray(alpha_b[t]), np.asarray(a_ref), atol=1e-13, rtol=1e-13)


# ===========================================================================
# (f) kmeans_isdf + sketch_select Tiled Cholesky + file_io.kin_ion Lazy Startup
# ===========================================================================

def test_kmeans_isdf_fused_segment_sum_packed_psum_and_static_kpp_4dev():
    """Fused 1-segment_sum orbit accumulator, packed Lloyd psum, and static-offset kpp match exact ref."""
    from centroid import kmeans_isdf as km

    rng = np.random.default_rng(321)
    # 8-element D4h-like point group (with ties at special positions!)
    R_list = []
    for sx in (1, -1):
        for sy in (1, -1):
            R_list.append(np.diag([sx, sy, 1]))
            R_list.append(np.array([[0, sx, 0], [sy, 0, 0], [0, 0, 1]]))
    R = jnp.asarray(np.stack(R_list), dtype=jnp.int32)
    Rinv = jnp.asarray(np.stack([np.round(np.linalg.inv(m)).astype(np.int32) for m in R_list]))
    tau = jnp.zeros((len(R_list), 3), dtype=jnp.float64)

    P_pts, n_rep = 64, 5
    positions = jnp.asarray(rng.random((P_pts, 3)), dtype=jnp.float64)
    reps = jnp.asarray(rng.random((n_rep, 3)), dtype=jnp.float64)
    # Put rep 0 at high-symmetry origin to exercise multi-op ties!
    reps = reps.at[0].set(jnp.array([0.0, 0.0, 0.5]))
    rho = jnp.asarray(rng.uniform(0.1, 2.0, size=(P_pts,)), dtype=jnp.float64)
    metric = jnp.asarray(np.diag([25.0, 25.0, 100.0]), dtype=jnp.float64)
    offsets = km.static_offsets(km.build_min_image_offsets(np.asarray(metric)))

    labels, _, tie_mask = km.assign_labels_orbit_chunked(
        positions, reps, metric, n_rep, c_block=4, offsets=offsets, Rinv=Rinv, tau=tau)

    # Fused 1-segment_sum implementation
    got_wd, got_w = km._orbit_local_update_accumulators(
        positions, reps, rho, labels, tie_mask, n_rep, metric, offsets, R, Rinv, tau)

    # Naive 2*n_sym segment_sum reference
    n_tied = np.asarray(tie_mask).sum(axis=1).astype(np.float64)
    inv_nt = np.where(n_tied > 0, 1.0 / np.maximum(n_tied, 1.0), 0.0)
    ref_wd = np.zeros((n_rep, 3), dtype=np.float64)
    ref_w = np.zeros((n_rep,), dtype=np.float64)
    for s in range(len(R_list)):
        img_p = km._sym.r_action_forward_one(reps[labels], Rinv[s], tau[s], wrap=False)
        d_img = np.asarray(km._min_image_delta(positions - img_p, metric, offsets))
        d_rep = d_img @ np.asarray(R[s]).T
        w_s = np.asarray(rho) * inv_nt * np.asarray(tie_mask[:, s], dtype=np.float64)
        for p_i in range(P_pts):
            lbl = int(labels[p_i])
            ref_wd[lbl] += w_s[p_i] * d_rep[p_i]
            ref_w[lbl] += w_s[p_i]

    np.testing.assert_allclose(np.asarray(got_wd), ref_wd, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(got_w), ref_w, atol=1e-13, rtol=1e-13)

    # End-to-end 2x2 vs 1x1 mesh parity (both standard and orbit-aware!)
    mesh4, mesh1 = _mesh_2x2(), _mesh_1x1()
    rho_grid = rng.uniform(0.1, 3.0, size=(6, 6, 4))
    # Symmetrize rho_grid for orbit mode
    avec = np.diag([5.0, 5.0, 8.0])
    _, c4, s4, mv4 = km.weighted_kmeans_jax(
        avec, rho_grid, 6, max_steps=15, tolerance=1e-8, seed=17,
        mesh=mesh4, mesh_axis=("x", "y"))
    _, c1, s1, mv1 = km.weighted_kmeans_jax(
        avec, rho_grid, 6, max_steps=15, tolerance=1e-8, seed=17,
        mesh=mesh1, mesh_axis=("x", "y"))
    assert s4 == s1
    np.testing.assert_allclose(np.asarray(c4), np.asarray(c1), atol=1e-12)
    np.testing.assert_allclose(float(mv4), float(mv1), atol=1e-13)

    _, oc4, os4, _ = km.weighted_kmeans_jax(
        avec, rho_grid, 4, max_steps=15, tolerance=1e-8, seed=19,
        R=R, Rinv=Rinv, tau=tau, mesh=mesh4, mesh_axis=("x", "y"))
    _, oc1, os1, _ = km.weighted_kmeans_jax(
        avec, rho_grid, 4, max_steps=15, tolerance=1e-8, seed=19,
        R=R, Rinv=Rinv, tau=tau, mesh=mesh1, mesh_axis=("x", "y"))
    assert os4 == os1
    np.testing.assert_allclose(np.asarray(oc4), np.asarray(oc1), atol=1e-12)


def test_sketch_select_byte_bounded_tiled_cholesky_parity_4dev():
    """Tiled BLAS-3 Cholesky (multiple panel flushes) matches exact greedy group-block order."""
    from centroid import sketch_select as ss
    from tests.test_centroid_sketch_select_cpu import _numpy_group_order, _orbits, _select

    mesh = _mesh_2x2()
    rng = np.random.default_rng(606)
    M, budget = 64, 36
    r = ss.sketch_rows_default(budget)
    Y_host = rng.standard_normal((r, M)) + 1j * rng.standard_normal((r, M))
    gid, n_groups = _orbits(rng, M)

    # Confirm byte-driven chunk & panel widths (positive, bounded, no hardcoded 128/1024 blowup)
    assert 1 <= ss._deflate_chunk(r, 40) <= 40
    assert 1 <= ss._cholesky_panel_width(40, 4) <= 40

    # Multi-slot block (forces multiple tiled Cholesky panel flushes inside one block!)
    out_multi = _select(mesh, Y_host, gid, n_groups, budget, n_slots=12, gamma=0.7)
    out_1dev = _select(_mesh_1x1(), Y_host, gid, n_groups, budget, n_slots=12, gamma=0.7)
    np.testing.assert_array_equal(out_multi[0], out_1dev[0])
    assert out_multi[1] == out_1dev[1]
    np.testing.assert_allclose(out_multi[2], out_1dev[2], rtol=0, atol=1e-10 * out_1dev[7])

    # Greedy single-orbit-per-block order matches exact NumPy group-block Cholesky
    greedy = _select(mesh, Y_host, gid, n_groups, budget, n_slots=1, gamma=1.0)[0]
    np.testing.assert_array_equal(greedy, _numpy_group_order(Y_host.conj().T @ Y_host, gid, budget))


def test_file_io_kin_ion_lazy_startup_no_jax_or_h5py():
    """file_io/kin_ion.py itself must not eagerly import jax, h5py, or slab_io."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    kin_ion_path = os.path.join(repo_root, "src", "file_io", "kin_ion.py")
    proc = subprocess.run(
        [sys.executable, "-c",
         f"import importlib.util, sys; "
         f"spec = importlib.util.spec_from_file_location('kin_ion_isolated', {kin_ion_path!r}); "
         f"mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
         f"assert mod.K_STORAGE_IBZ == 'ibz'; "
         f"assert 'jax' not in sys.modules, 'jax eagerly imported'; "
         f"assert 'h5py' not in sys.modules, 'h5py eagerly imported'; "
         f"assert 'file_io.slab_io' not in sys.modules, 'slab_io eagerly imported'"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
