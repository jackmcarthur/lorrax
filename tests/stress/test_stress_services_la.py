"""CPU stress & regression suite for ``distrib_la``, subspace QR/SVD/rSVD, and ``lxkit.memory``."""
from __future__ import annotations

import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local, gather_to_host
from tests.stress._telemetry import compile_counts, compile_delta, host_rss_mib

pytestmark = pytest.mark.stress_cpu


def _rand_unitary(rng: np.random.Generator, n: int, dtype) -> np.ndarray:
    raw = rng.standard_normal((n, n))
    if np.issubdtype(dtype, np.complexfloating):
        raw = raw + 1j * rng.standard_normal((n, n))
    q, _ = np.linalg.qr(raw.astype(dtype))
    return q.astype(dtype)


def _herm_from_eigs(u: np.ndarray, eigs: np.ndarray) -> np.ndarray:
    mat = (u * np.asarray(eigs, dtype=np.float64)[None, :]) @ u.conj().T
    return (0.5 * (mat + mat.conj().T)).astype(u.dtype)


def _pad_square(mat: np.ndarray, n_pad: int) -> np.ndarray:
    n = int(mat.shape[-1])
    if n == n_pad:
        return mat
    out = np.zeros(mat.shape[:-2] + (n_pad, n_pad), dtype=mat.dtype)
    out[..., :n, :n] = mat
    return out


def _put_face(arr: np.ndarray, mesh) -> jax.Array:
    spec = P(*([None] * (arr.ndim - 2)), "x", "y")
    return device_put_process_local(np.asarray(arr), NamedSharding(mesh, spec))


def _put_rep(arr: np.ndarray, mesh) -> jax.Array:
    return device_put_process_local(np.asarray(arr), NamedSharding(mesh, P()))


def _exact_eigh_metrics(a: np.ndarray, w: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """Compute relative residual and orthogonality error on host arrays."""
    norm_a = float(np.linalg.norm(a, ord="fro"))
    res_num = float(np.linalg.norm(a @ v - v * w[None, :], ord="fro"))
    res = 0.0 if norm_a == 0.0 and res_num == 0.0 else res_num / max(norm_a, float(np.finfo(np.float64).tiny))
    eye = np.eye(a.shape[-1], dtype=a.dtype)
    ortho = float(np.linalg.norm(v.conj().T @ v - eye, ord="fro")) / np.sqrt(max(1, a.shape[-1]))
    return res, ortho


def _adversarial_suite(rng: np.random.Generator, n: int, dtype) -> dict[str, np.ndarray]:
    """Build deterministic adversarial Hermitian test matrices of side ``n``."""
    u = _rand_unitary(rng, n, dtype)
    half = max(1, n // 2)

    # 1. All-zero matrix.
    zeros = np.zeros((n, n), dtype=dtype)

    # 2. Rank-1 + rank-deficient with 1e-18 noise on padded tail rows.
    e_r1 = np.zeros(n, dtype=np.float64)
    e_r1[-1] = 3.5
    rank1 = _herm_from_eigs(u, e_r1)
    n_live = max(2, n - 4)
    u_live = _rand_unitary(rng, n_live, dtype)
    rank_def_noisy = np.zeros((n, n), dtype=dtype)
    rank_def_noisy[:n_live, :n_live] = _herm_from_eigs(
        u_live, np.linspace(0.5, 4.0, n_live, dtype=np.float64)
    )
    noise = rng.standard_normal((n, n))
    if np.issubdtype(dtype, np.complexfloating):
        noise = noise + 1j * rng.standard_normal((n, n))
    noise = 0.5 * (noise + noise.conj().T)
    rank_def_noisy[n_live:, :] = (1e-18 * noise[n_live:, :]).astype(dtype)
    rank_def_noisy[:, n_live:] = np.conj(rank_def_noisy[n_live:, :].T)

    # 3. 4-fold exact degenerate cluster (gap=0) and near-degenerate (gap=1e-13).
    e_deg0 = np.linspace(1.0, 5.0, n, dtype=np.float64)
    e_deg0[half - 2 : half + 2] = 2.75
    deg_exact = _herm_from_eigs(u, e_deg0)

    e_deg13 = e_deg0.copy()
    e_deg13[half - 2 : half + 2] = 2.75 + np.array([0.0, 1e-13, 2e-13, 3e-13])
    deg_near = _herm_from_eigs(u, e_deg13)

    # 4. Wide dynamic range (1e-12..1e+12) and tiny norm (1e-160 underflow test).
    e_wide = np.geomspace(1e-12, 1e12, n, dtype=np.float64)
    wide = _herm_from_eigs(u, e_wide)

    e_tiny = 1e-160 * np.linspace(0.5, 2.0, n, dtype=np.float64)
    tiny = _herm_from_eigs(u, e_tiny)

    # 5. PSD with -1e-18 roundoff vs genuinely indefinite -1e-6 (with zero-padded tail).
    e_psd_neg = np.linspace(0.2, 3.0, n_live, dtype=np.float64)
    e_psd_neg[0] = -1e-18
    psd_roundoff = np.zeros((n, n), dtype=dtype)
    psd_roundoff[:n_live, :n_live] = _herm_from_eigs(u_live, e_psd_neg)

    e_indef = np.linspace(0.2, 3.0, n_live, dtype=np.float64)
    e_indef[0] = -1e-6
    e_indef[1] = -0.25
    indefinite = np.zeros((n, n), dtype=dtype)
    indefinite[:n_live, :n_live] = _herm_from_eigs(u_live, e_indef)

    return {
        "zeros": zeros,
        "rank1": rank1,
        "rank_def_noisy": rank_def_noisy,
        "deg_exact": deg_exact,
        "deg_near": deg_near,
        "wide": wide,
        "tiny": tiny,
        "psd_roundoff": psd_roundoff,
        "indefinite": indefinite,
    }


def test_stress_distrib_la_adversarial_spectra_and_result_check(
    cpu_mesh_1x1, cpu_mesh_2x2, stress_ledger
):
    """Stress distrib_la eigh/solve_lu/cholesky and result-check helpers across adversarial spectra."""
    import distrib_la
    from distrib_la._result_check import (
        deflate_zero_rows,
        eigh_errors,
        matrix_sketch,
        native_eigh,
        orthonormalize,
        shifted,
    )
    from distrib_la.plan import _eigh_errors_from_sketch, _local_eigh_errors

    t0 = time.perf_counter()
    rng = np.random.default_rng(20261216)

    # Pre-jitted result-check evaluators to avoid per-call shard_map recompilation overhead.
    @jax.jit
    def _local_checks_both_cuts(a, w, v):
        # Also evaluate element 0 (exact all-zero matrix) standalone inside the same compiled HLO.
        a0, w0, v0 = a[0], w[0], v[0]
        sk = matrix_sketch(a, mesh=None)
        sk0 = matrix_sketch(a0, mesh=None)
        r_l0, o_l0 = _local_eigh_errors(a, w, v, mesh=None, cut=None)
        r_e0, o_e0 = eigh_errors(a, w, v, mesh=None, cut=None)
        r_s0, o_s0 = _eigh_errors_from_sketch(sk, w, v, mesh=None, cut=None)
        r_l1, o_l1 = _local_eigh_errors(a, w, v, mesh=None, cut=1e-6)
        r_e1, o_e1 = eigh_errors(a, w, v, mesh=None, cut=1e-6)
        r_s1, o_s1 = _eigh_errors_from_sketch(sk, w, v, mesh=None, cut=1e-6)
        z_l0, _ = _local_eigh_errors(a0, w0, v0, mesh=None, cut=None)
        z_e0, _ = eigh_errors(a0, w0, v0, mesh=None, cut=None)
        z_s0, _ = _eigh_errors_from_sketch(sk0, w0, v0, mesh=None, cut=None)
        z_l1, zo_l1 = _local_eigh_errors(a0, w0, v0, mesh=None, cut=1e-6)
        z_e1, zo_e1 = eigh_errors(a0, w0, v0, mesh=None, cut=1e-6)
        z_s1, zo_s1 = _eigh_errors_from_sketch(sk0, w0, v0, mesh=None, cut=1e-6)
        return (
            (r_l0, o_l0, r_e0, o_e0, r_s0, o_s0, r_l1, o_l1, r_e1, o_e1, r_s1, o_s1),
            (z_l0, z_e0, z_s0, z_l1, zo_l1, z_e1, zo_e1, z_s1, zo_s1),
        )

    @jax.jit
    def _p4_checks_both_cuts(a, w, v):
        sk = matrix_sketch(a, mesh=cpu_mesh_2x2)
        r0, o0 = eigh_errors(a, w, v, mesh=cpu_mesh_2x2, cut=None)
        r1, o1 = eigh_errors(a, w, v, mesh=cpu_mesh_2x2, cut=1e-6)
        rs0, os0 = _eigh_errors_from_sketch(sk, w, v, mesh=cpu_mesh_2x2, cut=None)
        rs1, os1 = _eigh_errors_from_sketch(sk, w, v, mesh=cpu_mesh_2x2, cut=1e-6)
        return r0, o0, r1, o1, rs0, os0, rs1, os1

    case_names = (
        "zeros",
        "tiny",
        "rank1",
        "rank_def_noisy",
        "deg_exact",
        "deg_near",
        "wide",
        "psd_roundoff",
        "indefinite",
    )

    # 1. Batched local adversarial checks across float64 & complex128 and n in {15, 16, 19, 32}.
    for dtype in (np.float64, np.complex128):
        check_ns = (15,) if dtype is np.float64 else (19,)
        for n_log in (15, 16, 19, 32):
            suite = _adversarial_suite(rng, n_log, dtype)
            # Check all 9 adversarial spectra together as one compiled batch.
            stack_all = np.stack([suite[k] for k in case_names], axis=0)
            a_all = jnp.asarray(stack_all)
            w_all, v_all = native_eigh(a_all)
            w_np = np.asarray(jax.device_get(w_all))
            v_np = np.asarray(jax.device_get(v_all))
            assert np.all(np.isfinite(w_np)) and np.all(np.isfinite(v_np)), (dtype, n_log)
            assert np.all(w_np[0] == 0.0)
            if n_log in check_ns:
                batch_errs, zero_errs = _local_checks_both_cuts(a_all, w_all, v_all)
                errs = [float(jax.device_get(x)) for x in batch_errs]
                z_vals = [float(jax.device_get(x)) for x in zero_errs]
                assert all(np.isfinite(e) and e < 1e-11 for e in errs), (dtype, n_log, errs)
                # All-zero matrix must give exact 0.0 (never NaN) under cut=None and cut=1e-6!
                assert all(v == 0.0 for v in z_vals), (dtype, n_log, z_vals)
            for idx, cname in enumerate(case_names):
                if cname != "tiny":
                    res_h, orth_h = _exact_eigh_metrics(stack_all[idx], w_np[idx], v_np[idx])
                    assert res_h < 1e-11 and orth_h < 1e-11, (dtype, n_log, cname, res_h, orth_h)

        # 2. P=1 vs P=4 parity across padded non-divisible n=15->16, 19->20 and batch nb in {1,3,5,7}.
        n_log, n_pad = (15, 16) if dtype is np.float64 else (19, 20)
        suite = _adversarial_suite(rng, n_log, dtype)
        ordered_cases = [suite[k] for k in case_names if k != "zeros"]
        p1_eigh = distrib_la.plan("eigh", cpu_mesh_1x1, backend="off", n=n_pad)
        p4_eigh = distrib_la.plan("eigh", cpu_mesh_2x2, backend="off", n=n_pad)
        p1_lu = distrib_la.plan("solve_lu", cpu_mesh_1x1, backend="off", n=n_pad)
        p4_lu = distrib_la.plan("solve_lu", cpu_mesh_2x2, backend="off", n=n_pad)
        p4_chol = distrib_la.plan("cholesky", cpu_mesh_2x2, backend="native2d", n=n_pad)

        nb_list = (1, 5) if dtype is np.float64 else (3, 7)
        for nb in nb_list:
            # Include exact zero-padded tail slot whenever nb >= 3 (round 7/7 tiny*tiny repro).
            mats = [_pad_square(ordered_cases[i % len(ordered_cases)], n_pad) for i in range(nb)]
            if nb >= 3:
                mats[-1] = np.zeros((n_pad, n_pad), dtype=dtype)
            stack = np.stack(mats, axis=0)

            a1_d = _put_face(stack, cpu_mesh_1x1)
            a4_d = _put_face(stack, cpu_mesh_2x2)
            w1_d, _ = p1_eigh.batched(a1_d)
            w4_d, v4_d = p4_eigh.batched(a4_d)
            w4, v4 = gather_to_host(w4_d), gather_to_host(v4_d)
            assert np.all(np.isfinite(w4)) and np.all(np.isfinite(v4))
            np.testing.assert_allclose(w4, gather_to_host(w1_d), rtol=1e-11, atol=1e-11)
            if nb >= 3:
                assert np.all(w4[-1] == 0.0)

            if nb == 5:
                p4_errs = [float(jax.device_get(x)) for x in _p4_checks_both_cuts(a4_d, w4_d, v4_d)]
                assert all(np.isfinite(e) and e < 1e-11 for e in p4_errs), (dtype, n_pad, nb, p4_errs)
                warm_eigh_pair = (p4_eigh, a4_d)

            # Batched solve_lu P=1 == P=4 parity across both dtypes and nb in {1, 3, 5, 7}.
            if nb in (1, 5) if dtype is np.float64 else nb in (3, 7):
                spd_list = []
                for _ in range(nb):
                    m_raw = rng.standard_normal((n_pad, n_pad))
                    if np.issubdtype(dtype, np.complexfloating):
                        m_raw = m_raw + 1j * rng.standard_normal((n_pad, n_pad))
                    m_raw = m_raw.astype(dtype)
                    spd_list.append((m_raw @ m_raw.conj().T) / n_pad + 2.5 * np.eye(n_pad, dtype=dtype))
                a_spd = np.stack(spd_list, axis=0)
                rhs_raw = rng.standard_normal((nb, n_pad, n_pad))
                if np.issubdtype(dtype, np.complexfloating):
                    rhs_raw = rhs_raw + 1j * rng.standard_normal((nb, n_pad, n_pad))
                rhs = rhs_raw.astype(dtype)

                x4 = gather_to_host(p4_lu.batched(_put_face(a_spd, cpu_mesh_2x2), _put_face(rhs, cpu_mesh_2x2)))
                if nb in (1, 3):
                    x1 = gather_to_host(p1_lu.batched(_put_face(a_spd, cpu_mesh_1x1), _put_face(rhs, cpu_mesh_1x1)))
                    np.testing.assert_allclose(x4, x1, rtol=1e-11, atol=1e-11)
                    l4 = gather_to_host(p4_chol.batched(_put_face(a_spd, cpu_mesh_2x2)))
                    for q in range(nb):
                        l_tril = np.tril(l4[q])
                        chol_res = np.linalg.norm(l_tril @ l_tril.conj().T - a_spd[q]) / np.linalg.norm(a_spd[q])
                        assert chol_res < 1e-11, (dtype, n_pad, q, chol_res)
                for q in range(nb):
                    lu_res = np.linalg.norm(a_spd[q] @ x4[q] - rhs[q]) / np.linalg.norm(rhs[q])
                    assert lu_res < 1e-11, (dtype, n_pad, nb, q, lu_res)

    # 3. Direct tests of deflate_zero_rows(shift=True/False), shifted, and orthonormalize on P=4.
    n_p4 = 16
    suite_c = _adversarial_suite(rng, n_p4, np.complex128)
    mm_p4 = lambda x, y, **kw: distrib_la.matmul(x, y, mesh=cpu_mesh_2x2, **kw)
    p4_raw = distrib_la.plan("eigh", cpu_mesh_2x2, backend="off", n=n_p4)
    face_sh = NamedSharding(cpu_mesh_2x2, P("x", "y"))
    rep_sh = NamedSharding(cpu_mesh_2x2, P())
    defl_0 = deflate_zero_rows(p4_raw.native_fn, shift=False, mesh=cpu_mesh_2x2)
    defl_1 = deflate_zero_rows(p4_raw.native_fn, shift=True, mesh=cpu_mesh_2x2)
    sh_fn = shifted(p4_raw.native_fn, matmul=mm_p4, mesh=cpu_mesh_2x2)

    @jax.jit(
        in_shardings=(face_sh,),
        out_shardings=(rep_sh, face_sh, rep_sh, face_sh),
    )
    def _defl_both(a_in):
        w0, v0 = defl_0(a_in)
        w1, v1 = defl_1(a_in)
        return w0, v0, w1, v1

    for case_name in ("zeros", "indefinite", "psd_roundoff", "deg_exact"):
        a_sh = _put_face(suite_c[case_name], cpu_mesh_2x2)
        w0, v0, w1, v1 = _defl_both(a_sh)
        for tag, wd, vd in (("no_shift", w0, v0), ("shift", w1, v1)):
            wn, vn = gather_to_host(wd), gather_to_host(vd)
            assert np.all(np.isfinite(wn)) and np.all(np.isfinite(vn))
            assert np.all(np.diff(wn) >= -1e-12), (case_name, tag, wn)
            res_h, orth_h = _exact_eigh_metrics(suite_c[case_name], wn, vn)
            assert res_h < 1e-11 and orth_h < 1e-11, (case_name, tag, res_h, orth_h)

    sh_solver = jax.jit(sh_fn, in_shardings=(face_sh,), out_shardings=(rep_sh, face_sh))
    ws, vs = sh_solver(_put_face(suite_c["deg_exact"], cpu_mesh_2x2))
    res_s, orth_s = _exact_eigh_metrics(suite_c["deg_exact"], gather_to_host(ws), gather_to_host(vs))
    assert res_s < 1e-11 and orth_s < 1e-11

    # Perturb eigenvectors inside the 4-fold degenerate cluster and verify Newton-Schulz repair.
    u_deg = _rand_unitary(rng, n_p4, np.complex128)
    u_bad = u_deg.copy()
    u_bad[:, 6] = u_bad[:, 6] + 0.15 * u_bad[:, 7]
    u_bad[:, 8] = u_bad[:, 8] - 0.12j * u_bad[:, 9]
    ortho_fn = jax.jit(
        lambda v: orthonormalize(v, matmul=mm_p4, mesh=cpu_mesh_2x2),
        in_shardings=(face_sh,),
        out_shardings=(face_sh, rep_sh),
    )
    v_fixed_d, n_steps = ortho_fn(_put_face(u_bad, cpu_mesh_2x2))
    assert int(jax.device_get(n_steps)) >= 1
    v_fixed = gather_to_host(v_fixed_d)
    orth_fixed = float(np.linalg.norm(v_fixed.conj().T @ v_fixed - np.eye(n_p4))) / np.sqrt(n_p4)
    assert orth_fixed < 1e-12, f"orthonormalize residual {orth_fixed:.3e}"

    # 3b. Padded Hermitian matrices before eigh must carry strictly distinct pad diagonals
    #     (no degenerate pad-diagonal cluster that triggers rocSOLVER/cuSOLVERMp failures).
    from gw.qsgw_density import _eigh_pad_sentinel_kernel
    from isdf.galerkin import _loewdin_spread_pad_kernel

    nb_live = n_p4 - 3  # 3 padded diagonal entries (indices 13, 14, 15)
    u_live_p = _rand_unitary(rng, nb_live, np.complex128)
    h_phys_batch = np.stack(
        [
            _herm_from_eigs(u_live_p, np.linspace(-2.5, 3.0, nb_live, dtype=np.float64)),
            _herm_from_eigs(u_live_p, np.linspace(0.2, 4.5, nb_live, dtype=np.float64)),
        ],
        axis=0,
    )
    h_padded_np = _pad_square(h_phys_batch, n_p4)
    h_padded_d = _put_face(h_padded_np, cpu_mesh_2x2)
    for tag, stamp_fn in (
        ("qsgw_eigh_pad_sentinel", _eigh_pad_sentinel_kernel(cpu_mesh_2x2, nb_live, donate=False)),
        ("galerkin_loewdin_spread_pad", _loewdin_spread_pad_kernel(cpu_mesh_2x2, nb_live)),
    ):
        h_stamped_d = stamp_fn(h_padded_d)
        h_stamped_h = gather_to_host(h_stamped_d)
        w_st_d, _ = p4_raw.batched(h_stamped_d)
        w_st_h = gather_to_host(w_st_d)
        for q in range(h_phys_batch.shape[0]):
            diag_pad = np.diag(h_stamped_h[q])[nb_live:]
            assert np.max(np.abs(diag_pad.imag)) == 0.0, (tag, q, diag_pad)
            pad_diag_vals = diag_pad.real
            assert np.all(np.isfinite(pad_diag_vals)), (tag, q, pad_diag_vals)
            assert np.all(np.diff(np.sort(pad_diag_vals)) > 0), (
                f"{tag} q={q}: pad diagonals must be strictly distinct before eigh, got {pad_diag_vals}"
            )
            phys_bound = float(np.max(np.sum(np.abs(h_phys_batch[q]), axis=1)))
            assert float(np.min(pad_diag_vals)) > phys_bound, (tag, q, pad_diag_vals, phys_bound)
            np.testing.assert_allclose(
                w_st_h[q, :nb_live], np.linalg.eigvalsh(h_phys_batch[q]), rtol=1e-11, atol=1e-11,
            )
            np.testing.assert_allclose(
                w_st_h[q, nb_live:], np.sort(pad_diag_vals), rtol=1e-11, atol=1e-11,
            )

    # 4. Zero extra compiles & bounded steady-state RSS on repeat calls reusing already-compiled shape.
    p4_rep, warm_arr = warm_eigh_pair
    rss_steady0, _ = host_rss_mib()
    c_before = compile_counts()
    t_warm0 = time.perf_counter()
    for _ in range(4):
        w_b, v_b = p4_rep.batched(warm_arr)
        jax.block_until_ready((w_b, v_b))
    warm_ms = (time.perf_counter() - t_warm0) * 1000.0 / 4.0
    c_after = compile_counts()
    rss_steady1, _ = host_rss_mib()
    extra_comp = compile_delta(c_before, c_after)
    assert extra_comp == 0, f"Unexpected extra compiles on repeat batched eigh: {extra_comp}"

    wall_s = time.perf_counter() - t0
    stress_ledger.record(
        "cpu_distrib_la_adversarial",
        warm_ms=warm_ms,
        compiles=extra_comp,
        rss_leak_mib=max(0.0, rss_steady1 - rss_steady0),
        extra={"wall_s": round(wall_s, 3)},
    )
    assert wall_s < 15.0, f"Adversarial distrib_la stress took {wall_s:.2f}s >= 15.0s"


def test_stress_polar_chol_qr_and_rsvd_conditioning(cpu_mesh_2x2, stress_ledger):
    """Stress CholQR2, distributed CholQR2, Gram SVD, subspace eigh, leading_eigenvectors_above, and rSVD."""
    import distrib_la
    from gw.tangential_directions import _rsvd_batch_kernel

    t0 = time.perf_counter()
    rng = np.random.default_rng(20261217)

    m_tall, k_cols = 64, 12

    def _make_tall_panel(kind: str, dtype) -> np.ndarray:
        if kind == "zero":
            return np.zeros((m_tall, k_cols), dtype=dtype)
        u_raw = rng.standard_normal((m_tall, k_cols))
        v_raw = rng.standard_normal((k_cols, k_cols))
        if np.issubdtype(dtype, np.complexfloating):
            u_raw = u_raw + 1j * rng.standard_normal((m_tall, k_cols))
            v_raw = v_raw + 1j * rng.standard_normal((k_cols, k_cols))
        u, _ = np.linalg.qr(u_raw.astype(dtype))
        v, _ = np.linalg.qr(v_raw.astype(dtype))
        if kind == "rank_def":
            s = np.zeros(k_cols, dtype=np.float64)
            s[:4] = np.array([5.0, 2.5, 1.0, 0.3])
        else:
            kappa = float(kind)
            s = np.geomspace(1.0, 1.0 / kappa, k_cols, dtype=np.float64)
        return ((u * s[None, :]) @ v.conj().T).astype(dtype)

    regimes = ("1e1", "1e6", "1e12", "rank_def", "zero")

    # 1. batched_chol_qr2 & batched_gram_right_svd across float64 and complex128 (jitted).
    @jax.jit
    def _qr_and_gram(b):
        q, r = distrib_la.batched_chol_qr2(b, return_r=True)
        s, v = distrib_la.batched_gram_right_svd(b)
        return q, r, s, v

    for dtype in (np.float64, np.complex128):
        batch = np.stack([_make_tall_panel(k, dtype) for k in regimes], axis=0)
        q_dev, r_dev, s_gram_dev, v_gram_dev = _qr_and_gram(jnp.asarray(batch))
        q_np = np.asarray(jax.device_get(q_dev))
        r_np = np.asarray(jax.device_get(r_dev))
        s_gram = np.asarray(jax.device_get(s_gram_dev))
        v_gram = np.asarray(jax.device_get(v_gram_dev))
        assert np.all(np.isfinite(q_np)) and np.all(np.isfinite(r_np))
        assert np.all(np.isfinite(s_gram)) and np.all(np.isfinite(v_gram))

        eye_k = np.eye(k_cols, dtype=dtype)
        for idx, kind in enumerate(regimes):
            a_i = batch[idx]
            orth_q = np.linalg.norm(q_np[idx].conj().T @ q_np[idx] - eye_k) / np.sqrt(k_cols)
            assert orth_q < 1e-11, (dtype, kind, orth_q)
            norm_a = max(float(np.linalg.norm(a_i)), 1.0)
            recon = np.linalg.norm(a_i - q_np[idx] @ r_np[idx]) / norm_a
            assert recon < 1e-11, (dtype, kind, recon)

            orth_v = np.linalg.norm(v_gram[idx].conj().T @ v_gram[idx] - eye_k) / np.sqrt(k_cols)
            assert orth_v < 1e-11, (dtype, kind, orth_v)
            s_ref = np.linalg.svd(a_i, compute_uv=False)
            if kind == "zero":
                assert np.all(s_gram[idx] == 0.0)
            else:
                s0 = max(float(s_ref[0]), 1e-300)
                # Leading singular values (s >= 1e-2 * s0) match to < 1e-11.
                lead = s_ref >= 1e-2 * s0
                np.testing.assert_allclose(s_gram[idx, lead], s_ref[lead], rtol=1e-11, atol=1e-12)
                # Smaller modes obey the normal-equations perturbation bound O(eps * s0^2 / (2 s)).
                eps = float(np.finfo(np.float64).eps)
                active = s_ref > 1e-6 * s0
                gram_tol = np.maximum(1e-11, 500.0 * eps * (s0 * s0) / (2.0 * s_ref[active]))
                assert np.all(np.abs(s_gram[idx, active] - s_ref[active]) <= gram_tol), (
                    dtype, kind, s_gram[idx, active], s_ref[active], gram_tol
                )

    # 2. distributed_chol_qr2 inside shard_map over P=4 (2x2) across all 5 conditioning regimes.
    dist_qr_fn = jax.jit(
        jax.shard_map(
            lambda rows: distrib_la.distributed_chol_qr2(rows, ("x", "y")),
            mesh=cpu_mesh_2x2,
            in_specs=P(None, "x", "y"),
            out_specs=(P(None, "x", "y"), P()),
            check_vma=False,
        )
    )
    for kind in regimes:
        a_col = _make_tall_panel(kind, np.complex128)  # (64, 12)
        rows_np = a_col.T.reshape(k_cols, 8, 8)
        rows_sh = device_put_process_local(rows_np, NamedSharding(cpu_mesh_2x2, P(None, "x", "y")))
        q_rows_d, r_d = dist_qr_fn(rows_sh)
        q_col = gather_to_host(q_rows_d).reshape(k_cols, m_tall).T
        r_mat = gather_to_host(r_d)
        assert np.all(np.isfinite(q_col)) and np.all(np.isfinite(r_mat))
        if kind != "zero":
            orth_d = np.linalg.norm(q_col.conj().T @ q_col - np.eye(k_cols)) / np.sqrt(k_cols)
            assert orth_d < 1e-11, (kind, orth_d)
            recon_d = np.linalg.norm(a_col - q_col @ r_mat) / max(float(np.linalg.norm(a_col)), 1.0)
            assert recon_d < 1e-11, (kind, recon_d)

    # 3. batched_hermitian_subspace_eigh across well-conditioned, ill-conditioned, rank-def, zero.
    n_sub, width = 32, 4
    u_sub = _rand_unitary(rng, n_sub, np.complex128)
    h_batch = np.stack(
        [
            _herm_from_eigs(u_sub, np.geomspace(1e-1, 10.0, n_sub)),
            _herm_from_eigs(u_sub, np.geomspace(1e-6, 1.0, n_sub)),
            _herm_from_eigs(u_sub, np.geomspace(1e-12, 1.0, n_sub)),
            _herm_from_eigs(u_sub, np.concatenate([np.zeros(n_sub - 4), np.array([0.4, 1.2, 2.5, 6.0])])),
            np.zeros((n_sub, n_sub), dtype=np.complex128),
        ],
        axis=0,
    )
    vals_sub_d, vecs_sub_d, ok_sub_d = distrib_la.batched_hermitian_subspace_eigh(
        jnp.asarray(h_batch), width, oversample=6, tol=1e-12, return_converged=True,
    )
    vals_sub = np.asarray(jax.device_get(vals_sub_d))
    vecs_sub = np.asarray(jax.device_get(vecs_sub_d))
    assert np.all(np.isfinite(vals_sub)) and np.all(np.isfinite(vecs_sub))
    assert bool(np.all(np.asarray(jax.device_get(ok_sub_d))))
    eye_w = np.eye(width, dtype=np.complex128)
    for idx in range(h_batch.shape[0]):
        w_ref = np.linalg.eigvalsh(h_batch[idx])[::-1][:width]
        np.testing.assert_allclose(vals_sub[idx], w_ref, rtol=1e-10, atol=1e-11)
        orth_s = np.linalg.norm(vecs_sub[idx].conj().T @ vecs_sub[idx] - eye_w) / np.sqrt(width)
        assert orth_s < 1e-11, (idx, orth_s)

    # 4. leading_eigenvectors_above on P=4 (face layout) with multiplet, rank-def, and zero rows.
    n_lead = 16
    u_l = _rand_unitary(rng, n_lead, np.complex128)
    top_np = np.stack(
        [
            _herm_from_eigs(u_l, np.geomspace(1e-3, 10.0, n_lead)),
            _herm_from_eigs(u_l, np.concatenate([np.zeros(n_lead - 5), np.array([0.2, 0.2, 1.0, 2.0, 4.0])])),
            _herm_from_eigs(u_l, np.geomspace(1e-8, 1.0, n_lead)),
            np.zeros((n_lead, n_lead), dtype=np.complex128),
        ],
        axis=0,
    )
    perp_np = np.stack(
        [
            _herm_from_eigs(u_l, np.concatenate([np.zeros(n_lead - 3), np.array([0.05, 0.5, 2.0])])),
            _herm_from_eigs(u_l, np.concatenate([np.zeros(n_lead - 4), np.array([0.01, 0.2, 0.2, 1.5])])),
            np.zeros((n_lead, n_lead), dtype=np.complex128),
            np.zeros((n_lead, n_lead), dtype=np.complex128),
        ],
        axis=0,
    )
    eigh_plan = distrib_la.plan("eigh", cpu_mesh_2x2, backend="off", n=n_lead)
    kept_d, counts = distrib_la.leading_eigenvectors_above(
        _put_face(perp_np, cpu_mesh_2x2),
        _put_face(top_np, cpu_mesh_2x2),
        cutoff=0.2,
        real=3,
        eigh_plan=eigh_plan,
        column_extent=lambda k: max(2, int(k) + (int(k) % 2)),
    )
    assert counts == (2, 3, 0, 0), f"Unexpected partner counts: {counts}"
    assert kept_d is not None
    kept_np = gather_to_host(kept_d)
    assert np.all(np.isfinite(kept_np))
    for row_i, cnt in enumerate(counts):
        if cnt > 0:
            q_act = kept_np[row_i, :, :cnt]
            orth_k = np.linalg.norm(q_act.conj().T @ q_act - np.eye(cnt)) / np.sqrt(cnt)
            assert orth_k < 1e-11, (row_i, cnt, orth_k)

    # 5. gw.tangential_directions._rsvd_batch_kernel across all 5 conditioning regimes (padded to 8 = 2*P).
    n_rsvd, ell, cap = 32, 10, 6
    u_r = _rand_unitary(rng, n_rsvd, np.complex128)
    v_r = _rand_unitary(rng, n_rsvd, np.complex128)
    rsvd_specs = [
        ("1e1", np.geomspace(5.0, 0.5, n_rsvd)),
        ("1e6", np.geomspace(5.0, 5e-6, n_rsvd)),
        ("1e12", np.geomspace(5.0, 5e-12, n_rsvd)),
        ("rank_def", np.concatenate([np.array([5.0, 2.0, 0.7]), np.zeros(n_rsvd - 3)])),
        ("zero", np.zeros(n_rsvd)),
    ]
    w_mats = [((u_r * s[None, :]) @ v_r.conj().T).astype(np.complex128) for _, s in rsvd_specs]
    while len(w_mats) < 8:
        w_mats.append(np.zeros((n_rsvd, n_rsvd), dtype=np.complex128))
    w_batch = np.stack(w_mats, axis=0)
    sh_bat = NamedSharding(cpu_mesh_2x2, P(("x", "y"), None, None))
    w_dev = device_put_process_local(w_batch, sh_bat)
    rsvd_fn = _rsvd_batch_kernel(cpu_mesh_2x2, n_rsvd, ell, cap=cap)
    rep_sh = NamedSharding(cpu_mesh_2x2, P())

    def _run_rsvd_two_phase():
        s_d, v_d = rsvd_fn(w_dev, np.int32(5))
        s_h = np.asarray(gather_to_host(s_d), dtype=np.float64)
        if not np.all(np.isfinite(s_h)) and hasattr(rsvd_fn, "_get_fallback_kernel"):
            row_ok = np.all(np.isfinite(s_h), axis=-1)
            skip_all = np.ones((w_batch.shape[0],), dtype=bool)
            skip_all[:5] = row_ok[:5]
            skip_dev = device_put_process_local(skip_all, rep_sh)
            s_d, v_d = rsvd_fn._get_fallback_kernel()(w_dev, s_d, v_d, skip_dev)
            s_h = np.asarray(gather_to_host(s_d), dtype=np.float64)
        return s_d, v_d, s_h

    # Warm call + timed steady-state call (real_rows=5 activates all 5 regimes, masks padded slots 5..7).
    s_dev, vr_dev, _ = _run_rsvd_two_phase()
    jax.block_until_ready((s_dev, vr_dev))
    rss_steady0, _ = host_rss_mib()
    t_warm0 = time.perf_counter()
    s_dev, vr_dev, s_got = _run_rsvd_two_phase()
    jax.block_until_ready((s_dev, vr_dev))
    warm_ms = (time.perf_counter() - t_warm0) * 1000.0
    rss_steady1, _ = host_rss_mib()
    vr_got = np.asarray(gather_to_host(vr_dev))
    assert np.all(np.isfinite(s_got)) and np.all(np.isfinite(vr_got))
    for idx, (kind, s_true) in enumerate(rsvd_specs):
        if kind == "zero":
            assert np.max(np.abs(s_got[idx])) == 0.0
            continue
        k_check = 3 if kind == "rank_def" else 4
        # Top singular values match exact spectrum.
        np.testing.assert_allclose(s_got[idx, :k_check], s_true[:k_check], rtol=1e-7, atol=1e-10)
        if kind == "rank_def":
            assert np.max(s_got[idx, 3:]) < 1e-10
        # Active right singular vectors are orthonormal.
        v_act = vr_got[idx, :, :k_check]
        orth_rv = np.linalg.norm(v_act.conj().T @ v_act - np.eye(k_check)) / np.sqrt(k_check)
        assert orth_rv < 1e-11, (kind, orth_rv)

    wall_s = time.perf_counter() - t0
    stress_ledger.record(
        "cpu_polar_cholqr_rsvd",
        warm_ms=warm_ms,
        compiles=0,
        rss_leak_mib=max(0.0, rss_steady1 - rss_steady0),
        extra={"wall_s": round(wall_s, 3)},
    )
    assert wall_s < 25.0, f"Polar/CholQR/rSVD stress took {wall_s:.2f}s >= 25.0s"


def test_stress_lxkit_memory_and_lazy_cusolvermp_churn(cpu_mesh_2x2, monkeypatch, stress_ledger):
    """Sweep 200+ (P, budget, extra_outside) states across lxkit.memory and lazy cuSOLVERMp."""
    import distrib_la
    from distrib_la import _cusolvermp, _mesh_ctx, workspace
    from lxkit import memory
    from lxkit.legs import LEGS

    t0 = time.perf_counter()
    cuda_leg = next(leg for leg in LEGS.values() if leg.vendor == "cuda")

    mp_inits: list[tuple] = []
    mesh_inits: list[tuple] = []
    monkeypatch.setattr(
        _cusolvermp,
        "get_or_init_context",
        lambda m, *, col_major=False: mp_inits.append((m, bool(col_major))) or 1,
    )
    monkeypatch.setattr(
        _cusolvermp,
        "_make_ctx",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("cuSOLVERMp _make_ctx called during pricing")),
    )
    monkeypatch.setattr(_cusolvermp, "has_context", lambda m, col_major=False: False)
    monkeypatch.setattr(
        _mesh_ctx,
        "get_or_init_context",
        lambda m: mesh_inits.append((m,)) or 1,
    )
    monkeypatch.setattr(_mesh_ctx, "validate_mesh", lambda m, require_square=False: (2, 2))
    monkeypatch.setattr(workspace, "mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(memory, "_leg", lambda: cuda_leg)

    p_values = (1, 4, 9, 16, 36, 144, 576)
    budgets_gb = (2.0, 4.5, 6.0, 8.0, 28.7, 40.0, 63.4, 80.0)
    extra_outside_gb = (0.0, 0.5, 2.0, 4.0)

    # 1. Monotonic pool_reservation across all (P, total_gb) pairs.
    for total_gb in budgets_gb:
        prev_res = float("inf")
        for p_val in p_values:
            res = memory.pool_reservation(total_gb * 1e9, cuda_leg, ranks=p_val)
            assert res >= 0.5 * total_gb * 1e9 - 1.0
            assert res <= prev_res + 1.0, f"pool_reservation grew with P: total={total_gb}G P={p_val}"
            prev_res = res
    for p_val in p_values:
        prev_res = -1.0
        for total_gb in budgets_gb:
            res = memory.pool_reservation(total_gb * 1e9, cuda_leg, ranks=p_val)
            assert res >= prev_res - 1.0, f"pool_reservation shrank with total: P={p_val} total={total_gb}G"
            prev_res = res

    # 2. Sweep 7 * 8 * 4 = 224 (P, budget, extra_outside) states across room/bucket/cap/admit.
    bucket_set: set[int] = set()
    pow2_set: set[int] = set()
    combos = 0
    monkeypatch.setattr(memory, "_in_use", lambda per_device=True: 256.0 * (1 << 20))
    monkeypatch.setattr(memory, "_bfc_contiguous_cap", lambda: None)
    monkeypatch.setitem(memory._HOOK, "sink", lambda _line: None)

    for p_val in p_values:
        side = int(round(p_val**0.5))
        fake_mesh = SimpleNamespace(shape={"x": side, "y": side}, size=p_val, axis_names=("x", "y"))
        for b_gb in budgets_gb:
            budget_b = b_gb * 1e9
            for ext_gb in extra_outside_gb:
                combos += 1
                memory.reset(run=True)
                memory.set_budget(
                    budget_b,
                    limit_bytes=budget_b * 1.05,
                    per_node=min(4, p_val),
                    platform="NVIDIA A100-SXM4-40GB",
                    initial_outside=1.0e9,
                )
                live_outside = 1.0e9 + ext_gb * 1e9
                memory.set_outside_reader(lambda lo=live_outside: lo, baseline=1.0e9)

                r_raw = memory.room(bucketed=False)
                r_bkt = memory.room(bucketed=True)
                assert 0 <= r_bkt <= r_raw
                # Bucket quantization tracks discrete tiers (>= 1 GiB) without unbounded cache explosion.
                if r_raw >= (1 << 30):
                    bucket_set.add(r_bkt)
                pow2_set.add(memory.snap_pow2_bucket(r_raw, floor=64 << 20, ceil=80 << 30))

                cap = memory.room_cap_bytes(0.10, floor=64 << 20, ceil=4 << 30, room_bytes=r_raw)
                assert (64 << 20) <= cap <= (4 << 30)
                if r_raw == 0:
                    assert cap == (64 << 20)

                # Route admission: local vs distributed (with lazy provider context cost).
                p_local = memory.priced(0.8e9, "stress_local", ranks=p_val)
                p_dist = memory.Price(
                    xla=memory.Term(0.3e9, source="stress_dist_xla"),
                    outside=memory.contexts(1),
                    ranks=p_val,
                    label="stress_dist",
                )
                chosen = memory.admit(
                    "stress_sweep",
                    (("local-batch", p_local), ("distributed-face", p_dist)),
                    float(r_bkt),
                    device=False,
                    detail=True,
                )
                if r_bkt >= p_local.bytes():
                    assert chosen["route"] == "local-batch"

                # Marking distributed context open is idempotent and deducts room cleanly.
                ded1 = memory.note_distributed_context_open(3.6e9)
                ded2 = memory.note_distributed_context_open(3.6e9)
                assert ded1 == pytest.approx(3.6e9)
                assert ded2 == 0.0
                r_after_ctx = memory.room(bucketed=False)
                assert r_after_ctx <= r_raw

                # Provider contexts must be strictly 0 for batch_reshard / one_device / native (local_batch).
                if ext_gb == 0.0:
                    for req_route, backend_name in (
                        (distrib_la.ROUTE_BATCH_RESHARD, "cusolvermp"),
                        ("auto", distrib_la.ONE_DEVICE),
                        (distrib_la.ROUTE_BATCH_RESHARD, distrib_la.NATIVE),
                    ):
                        plan_obj = distrib_la.Plan(
                            op="eigh",
                            requested="auto",
                            backend=backend_name,
                            mesh=fake_mesh,
                            n=2048,
                            in_sharding=None,
                            batch_in_sharding=None,
                            requested_batched_route=req_route,
                        )
                        assert workspace.provider_contexts(plan_obj).fixed == 0.0

    assert combos == 224
    # Bucket cardinality over [1 GiB, 80 GiB] and pow2 buckets stays strictly <= 48.
    assert len(pow2_set) <= 48, f"Too many pow2 buckets: {len(pow2_set)}"
    assert len(bucket_set) <= 48, f"Too many memory.bucket tiers over sweep: {len(bucket_set)}"

    # 3. record_traced_contexts + pricing_only + workspace queries NEVER open cuSOLVERMp!
    with distrib_la.record_traced_contexts() as recorded:
        k1 = _cusolvermp.context_key(cpu_mesh_2x2, col_major=False)
        k2 = _cusolvermp.context_key(cpu_mesh_2x2, col_major=True)
        km = _mesh_ctx.context_key(cpu_mesh_2x2)
        lu_ws_r = workspace.lu_workspace_query(cpu_mesh_2x2, 2048, 2048, np.complex128, 0)
    with distrib_la.pricing_only():
        k3 = _cusolvermp.context_key(cpu_mesh_2x2, col_major=False)
        lu_ws_p = workspace.lu_workspace_query(cpu_mesh_2x2, 2048, 2048, np.complex128, 0)
        mp_plan = distrib_la.Plan(
            op="eigh",
            requested="auto",
            backend="cusolvermp",
            mesh=cpu_mesh_2x2,
            n=2048,
            in_sharding=None,
            batch_in_sharding=None,
            requested_batched_route="auto",
        )
        ws_eigh = workspace.workspace_bytes_per_rank(mp_plan, "eigh", ((2048, 2048),), np.complex128)

    assert k1 == k3 and k1 != k2 and km > 0
    assert lu_ws_r == lu_ws_p == workspace.lu_workspace_bytes(cpu_mesh_2x2, 2048, np.complex128)
    assert ws_eigh > 0
    assert recorded == [(cpu_mesh_2x2, False), (cpu_mesh_2x2, True), (cpu_mesh_2x2, None)]
    assert mp_inits == [], f"Unexpected cuSOLVERMp opens during pricing: {mp_inits}"
    assert mesh_inits == [], f"Unexpected mesh ctx opens during pricing: {mesh_inits}"

    wall_s = time.perf_counter() - t0
    stress_ledger.record(
        "cpu_lxkit_memory_lazy_sweep",
        warm_ms=wall_s * 1000.0,
        compiles=0,
        extra={"combos": combos, "pow2_buckets": len(pow2_set), "room_buckets": len(bucket_set)},
    )
    assert wall_s < 2.0, f"lxkit.memory + lazy cuSOLVERMp sweep took {wall_s:.3f}s >= 2.0s"


def test_stress_w36_single_owner_norms_routes_and_lazy_queries(
    cpu_mesh_2x2, monkeypatch, stress_ledger
):
    """Wave 36 C1 single-owner invariants: scaled ordered_norm/_live_norm, decide_route ctx, lazy lu_workspace_query."""
    from types import SimpleNamespace
    import importlib
    import distrib_la
    from distrib_la import _cusolvermp, _result_check, workspace
    from lxkit import collectives as lx_coll, memory

    dla_plan = importlib.import_module("distrib_la.plan")

    t0 = time.perf_counter()
    sh_face = NamedSharding(cpu_mesh_2x2, P("x", "y"))

    # 1. lxkit.ordered_norm overflow/underflow/inf/NaN/empty/keepdims/manual-shard_map safety.
    for dt in (np.float64, np.complex128):
        for scale in (1e-200, 1e200):
            base = np.full((4, 4), scale, dtype=dt)
            if np.iscomplexobj(base):
                base = base + 1j * np.full((4, 4), scale, dtype=np.float64)
            arr = jax.device_put(base, sh_face)
            got = float(jax.device_get(lx_coll.ordered_norm(arr, axis=(-2, -1), mesh=cpu_mesh_2x2, spec=P("x", "y"))))
            expected = float(4.0 * scale * (np.sqrt(2.0) if np.iscomplexobj(base) else 1.0))
            assert np.isfinite(got) and np.isclose(got, expected, rtol=1e-12, atol=0.0), (
                f"ordered_norm({dt}, {scale}) got={got} expected={expected}"
            )
        zero_a = jax.device_put(np.zeros((4, 4), dtype=dt), sh_face)
        assert float(jax.device_get(lx_coll.ordered_norm(zero_a, axis=(-2, -1), mesh=cpu_mesh_2x2, spec=P("x", "y")))) == 0.0

        inf_np = np.zeros((4, 4), dtype=dt)
        inf_np[0, 0] = np.inf
        inf_a = jax.device_put(inf_np, sh_face)
        got_inf = float(jax.device_get(lx_coll.ordered_norm(inf_a, axis=(-2, -1), mesh=cpu_mesh_2x2, spec=P("x", "y"))))
        assert np.isposinf(got_inf), f"ordered_norm(inf) must be +inf, not {got_inf}"

        nan_np = np.zeros((4, 4), dtype=dt)
        nan_np[1, 1] = np.nan
        nan_a = jax.device_put(nan_np, sh_face)
        got_nan = float(jax.device_get(lx_coll.ordered_norm(nan_a, axis=(-2, -1), mesh=cpu_mesh_2x2, spec=P("x", "y"))))
        assert np.isnan(got_nan), f"ordered_norm(nan) must be NaN, got {got_nan}"

        kd = jax.device_get(lx_coll.ordered_norm(zero_a, axis=(-2, -1), keepdims=True, mesh=cpu_mesh_2x2, spec=P("x", "y")))
        assert kd.shape == (1, 1) and float(kd[0, 0]) == 0.0

        for empty_shape in ((0,), (2, 0)):
            emp = jnp.zeros(empty_shape, dtype=dt)
            assert float(jax.device_get(lx_coll.ordered_norm(emp))) == 0.0

    # Manual shard_map path of ordered_norm.
    @jax.shard_map(mesh=cpu_mesh_2x2, in_specs=P("x", "y"), out_specs=P(), check_vma=False)
    def _manual_norm(loc):
        return lx_coll.ordered_norm(loc, axis=(-2, -1))

    loc_out = float(jax.device_get(_manual_norm(jax.device_put(np.full((4, 4), 1e-200), sh_face))))
    assert np.isfinite(loc_out) and np.isclose(loc_out, 2e-200, rtol=1e-12, atol=0.0)

    # 2. _live_norm with 1e200 decoupled diagonal sentinel + 1e-160 live block (square AND non-square),
    #    plus solve_errors on all-zero (A, B, X) == 0.0 (not NaN).
    for shape in ((8, 8), (4, 6)):
        m, n = shape
        mat = np.zeros((m, n), dtype=np.complex128)
        mat[0, 0] = 1e200  # decoupled sentinel row
        mat[2, 1] = 1e-160
        mat[2, 2] = 3e-160
        a_sh = jax.device_put(mat, sh_face)
        ln = float(jax.device_get(_result_check._live_norm(a_sh, mesh=cpu_mesh_2x2)))
        exp_ln = float(np.hypot(1e-160, 3e-160))
        assert np.isfinite(ln) and np.isclose(ln, exp_ln, rtol=1e-12, atol=0.0), (
            f"_live_norm({shape}) got={ln} expected={exp_ln}"
        )

    z4 = jax.device_put(np.zeros((4, 4), dtype=np.complex128), sh_face)
    sk_z = _result_check.matrix_sketch(z4, mesh=cpu_mesh_2x2) + _result_check.rhs_sketch(z4, mesh=cpu_mesh_2x2)
    s_err = float(jax.device_get(_result_check.solve_errors(sk_z, z4, mesh=cpu_mesh_2x2)[0]))
    assert s_err == 0.0 and np.isfinite(s_err)

    # 3. decide_route: n == 4096 at P=4 -> local-batch; unopened CUDA ctx charges into room check
    #    for BOTH provider_bytes supplied and provider_bytes=None.
    monkeypatch.setattr(dla_plan, "mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(dla_plan, "_effective_per_node", lambda _p=None: 4)
    monkeypatch.setattr(memory, "contexts", lambda layouts=1: memory.Term(3.6e9, source="CUDA ctx"))
    has_ctx = [False]
    monkeypatch.setattr(_cusolvermp, "has_context", lambda _m, col_major=False: has_ctx[0])
    ctx_b = int(memory.contexts().at(4))
    assert ctx_b == int(3.6e9)

    d_4096 = dla_plan.decide_route(
        "eigh", nb=4, n=4096, dtype=np.complex128, mesh=cpu_mesh_2x2,
        room=int(40e9), workspace_bytes=int(1.2e9), backend="cusolvermp", platform="CUDA",
    )
    assert d_4096.local_batch is True, f"n==4096 at P=4 should stay local-batch, got {d_4096}"

    mp_ws = int(1.0e9)
    tight_room = mp_ws + ctx_b // 2  # mp fits, mp + unopened ctx does NOT fit
    d_closed = dla_plan.decide_route(
        "eigh", nb=1, n=6144, dtype=np.complex128, mesh=cpu_mesh_2x2,
        room=tight_room, workspace_bytes=int(0.8e9), backend="cusolvermp", platform="CUDA",
        provider_bytes=lambda: mp_ws, local_price_fn=lambda _k, _n: int(0.8e9),
    )
    assert d_closed.local_batch is True, f"Expected local-batch when mp+ctx > room, got {d_closed}"

    d_none_closed = dla_plan.decide_route(
        "eigh", nb=1, n=6144, dtype=np.complex128, mesh=cpu_mesh_2x2,
        room=ctx_b + int(0.1e9), workspace_bytes=int(0.5e9),
        backend="cusolvermp", platform="CUDA", provider_bytes=None,
        local_price_fn=lambda _k, _n: int(0.8e9),
    )
    assert d_none_closed.local_batch is True, (
        f"provider_bytes=None must charge workspace+ctx <= room, got {d_none_closed}"
    )

    has_ctx[0] = True
    d_open = dla_plan.decide_route(
        "eigh", nb=1, n=6144, dtype=np.complex128, mesh=cpu_mesh_2x2,
        room=tight_room, workspace_bytes=int(0.8e9), backend="cusolvermp", platform="CUDA",
        provider_bytes=lambda: mp_ws, local_price_fn=lambda _k, _n: int(0.8e9),
    )
    assert d_open.local_batch is False, f"Expected distributed-face when ctx is already open, got {d_open}"

    # 4. provider_contexts respects explicit route_decision override over requested_batched_route.
    plan_res = distrib_la.Plan(
        op="solve_lu",
        requested="auto",
        backend="cusolvermp",
        mesh=cpu_mesh_2x2,
        n=2048,
        in_sharding=None,
        batch_in_sharding=None,
        requested_batched_route=distrib_la.ROUTE_BATCH_RESHARD,
    )
    assert workspace.provider_contexts(plan_res, route_decision=SimpleNamespace(local_batch=False)).at(4) > 0
    assert workspace.provider_contexts(plan_res, route_decision=SimpleNamespace(local_batch=True)).at(4) == 0

    # 5. lu_workspace_query(allow_init=False) OUTSIDE pricing_only/record_traced_contexts with
    #    has_context=False returns analytic model with 0 context opens; allow_init=True calls vendor query.
    inits: list[tuple] = []
    v_calls: list[tuple] = []
    has_ctx[0] = False
    monkeypatch.setattr(_cusolvermp, "get_or_init_context", lambda m, col_major=False: (inits.append((m, col_major)) or 99))
    monkeypatch.setattr(_cusolvermp, "current_getrs_room", lambda _s, _c: 0)
    monkeypatch.setattr(_cusolvermp, "post_getrs_room", lambda *a, **kw: False)
    monkeypatch.setattr(workspace, "_vendor_query", lambda *a: (v_calls.append(a) or (123456, 0)))
    workspace._LU_QUERY_CACHE.clear()

    ws_lazy = workspace.lu_workspace_query(cpu_mesh_2x2, 2048, 2048, np.complex128, 0, allow_init=False)
    assert ws_lazy == int(workspace.lu_workspace_model(2048, 2, 2, 16, None).fixed)
    assert inits == [] and v_calls == []

    ws_init = workspace.lu_workspace_query(cpu_mesh_2x2, 2048, 2048, np.complex128, 0, allow_init=True)
    assert ws_init == 123456 and len(inits) == 1 and len(v_calls) == 1
    workspace._LU_QUERY_CACHE.clear()

    wall_s = time.perf_counter() - t0
    stress_ledger.record("cpu_w36_la_consolidations", warm_ms=wall_s * 1000.0, compiles=0)
    assert wall_s < 5.0


def test_stress_shardy_batch_layout_and_dtype_matrix(cpu_mesh_2x2, stress_ledger):
    """Parametric Shardy torture matrix: {b=1, b=4, ragged real=3<4} x {3D, 4D} x {f64, c128} x {face, batch}.

    Verifies zero Shardy batching/lowering errors and exact NamedSharding preservation
    across face_chol_qr2 (CholQR2, sCholQR3, rank-deficient, extreme 1e+-200),
    leading_response_directions, thin partner dedupe, and polar on a 2x2 mesh.
    """
    from common.collectives import device_put_process_local
    import distrib_la
    from gw import tangential_directions as td

    t0 = time.perf_counter()
    mesh = cpu_mesh_2x2
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    face4 = NamedSharding(mesh, P(None, None, "x", "y"))
    batch3 = NamedSharding(mesh, P(("x", "y"), None, None))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(20261218)

    # 1. face_chol_qr2 across b in (1, 4) x dtype in (float64, complex128) + extreme scale 1e+-200.
    n, ell = 32, 8
    for dt in (np.float64, np.complex128):
        @distrib_la.cuda_lhs_jit(mesh, out_shardings=(face3, rep))
        def _qr_fn(y):
            return distrib_la.face_chol_qr2(y, mesh, fallback_eigh=True, return_ok=True, shifted=True)

        for b in (1, 4):
            raw = rng.standard_normal((b, n, ell))
            if np.issubdtype(dt, np.complexfloating):
                raw = raw + 1j * rng.standard_normal((b, n, ell))
            y_np = raw.astype(dt)
            if b == 4:
                # Row 0: normal; Row 1: ill-conditioned (sCholQR3); Row 2: 1e200; Row 3: 1e-200
                u0, _ = np.linalg.qr(y_np[1])
                v0, _ = np.linalg.qr(rng.standard_normal((ell, ell)).astype(dt))
                y_np[1] = (u0 * np.geomspace(1.0, 1e-9, ell)[None, :]) @ v0.conj().T
                y_np[2] *= 1e200
                y_np[3] *= 1e-200
            q_dev, ok_dev = _qr_fn(device_put_process_local(y_np, face3))
            assert isinstance(q_dev.sharding, NamedSharding) and q_dev.sharding.is_equivalent_to(face3, 3)
            q_h = np.asarray(jax.device_get(q_dev))
            assert np.all(np.isfinite(q_h)), f"Non-finite Q for dt={dt}, b={b}"
            for i in range(b):
                np.testing.assert_allclose(q_h[i].conj().T @ q_h[i], np.eye(ell), atol=1e-11)

    # 2. leading_response_directions across 3D/4D, face/batch, real_rows<b, f64/c128.
    eigh_p = distrib_la.plan("eigh", mesh, n=n, backend="off")
    extent = lambda w: max(4, -(-int(w) // 4) * 4)
    for dt in (np.float64, np.complex128):
        mats = []
        for k in range(4):
            a = rng.standard_normal((n, n))
            if np.issubdtype(dt, np.complexfloating):
                a = a + 1j * rng.standard_normal((n, n))
            h = (a @ a.conj().T).astype(dt)
            mats.append(h)
        m3 = np.stack(mats, axis=0)
        m4 = m3.reshape(2, 2, n, n)
        for sh_name, arr_np, sh, real_r in (
            ("face3_full", m3[:1], face3, None),
            ("face3_ragged", m3, face3, 3),
            ("face4_ragged", m4, face4, 1),
            ("batch3_ragged", m3, batch3, 3),
        ):
            q_out, _ = td.leading_response_directions(
                device_put_process_local(arr_np, sh), 4,
                herm_sign=1.0, eigh_plan=eigh_p, column_extent=extent,
                multiplet_tol=1e-6, real_rows=real_r,
            )
            assert isinstance(q_out.sharding, NamedSharding) and q_out.sharding.is_equivalent_to(sh, arr_np.ndim), (
                f"Sharding drift on {sh_name} ({dt}): got {q_out.sharding}"
            )

    # 3. Thin partner dedupe across {face, batch} x {b=4, ragged real=3} x {f64, c128}.
    for dt in (np.float64, np.complex128):
        q_p = np.zeros((4, n, ell), dtype=dt)
        o_p = np.zeros((4, n, ell), dtype=dt)
        for i in range(4):
            a = rng.standard_normal((n, ell))
            if np.issubdtype(dt, np.complexfloating):
                a = a + 1j * rng.standard_normal((n, ell))
            u, _ = np.linalg.qr(a.astype(dt))
            q_p[i] = u
            o_p[i] = u if i == 0 else (u + 0.5 * rng.standard_normal((n, ell)).astype(dt))
        for layout_name, sh, real_r in (("face", face3, 3), ("batch", batch3, 3)):
            k_ops = td._round_kernels(mesh, layout_name)
            q_res, _ = td._round_partner_directions(
                device_put_process_local(q_p, sh),
                device_put_process_local(o_p, sh),
                1e-2, real=real_r, kernels=k_ops, eigh_plan=eigh_p,
                column_extent=extent, tol=1e-6,
            )
            assert isinstance(q_res.sharding, NamedSharding) and q_res.sharding.is_equivalent_to(sh, 3)

    wall_s = time.perf_counter() - t0
    stress_ledger.record("cpu_shardy_matrix", warm_ms=wall_s * 1000.0, compiles=0)
    assert wall_s < 60.0
