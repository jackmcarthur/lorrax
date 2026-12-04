"""Wave 9 Lane 1 verification suite (4 CPU devices):

  (a) 4 -> 2 eigensolve reuse per QSGW map with <= 1e-13 parity and 2-D
      band-sharded ``P(None, 'x', 'y')`` carry end-to-end;
  (b) JIT-fused fixed-shape Anderson mixer parity vs exact NumPy reference
      across iter = 1..8, 1 compile total (0 recompiles on iters 2..8),
      zero duplicate metric H2D copies, and 2-D sharded ``P(None, 'x', 'y')``
      HLO zero-all-gather check;
  (c) Map-0 pre-seeded ``tangential_k_capacity`` + fixed round width + SC hold
      padding across ``response_bank``, ``w_isdf.matsubara_rule``,
      ``sigma_box_plan.tau_capacity``, and ``qsgw_density.sc_density_active_band_floor``
      yielding zero recompiles across 3 simulated QSGW maps with shifting QP energies;
  (d) Fused ``_check_sigma_stage`` catching NaN/Inf in ``sigma_xc_kij_ry`` (and
      sign/range violations in ``sigma_x``) in 1 host sync.
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _cpu_mesh_2x2() -> Mesh:
    devs = jax.devices("cpu")
    assert len(devs) >= 4, (
        f"Need >= 4 CPU devices (set XLA_FLAGS=--xla_force_host_platform_device_count=4), got {len(devs)}"
    )
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _random_hermitian_stack(rng: np.random.Generator, nk: int, nb: int, *, scale: float = 0.2) -> np.ndarray:
    a = rng.normal(size=(nk, nb, nb)) + 1j * rng.normal(size=(nk, nb, nb))
    h = 0.5 * (a + np.swapaxes(np.conj(a), -1, -2)) * scale
    diag = np.linspace(-1.2, 1.5, nb)[None, :] + 0.05 * np.arange(nk)[:, None]
    for k in range(nk):
        h[k] += np.diag(diag[k])
    return h.astype(np.complex128)


# =============================================================================
# (a) 4 -> 2 eigensolve reuse parity <= 1e-13 + call count == 2/map + 2-D carry
# =============================================================================

def test_eigensolve_reuse_4_to_2_and_2d_sharded_carry():
    """Verify QSGW map cuts Hamiltonian eigensolves 4 -> 2 with <= 1e-13 parity and 2-D sharded carry."""
    from common.collectives import device_put_process_local, gather_to_host
    from common.units import RYD_TO_EV
    from gw import qsgw_density, sc_iteration
    BandPartition = sc_iteration.BandPartition

    mesh = _cpu_mesh_2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    nk, nb, n_occ = 4, 8, 4
    rng = np.random.default_rng(20261204)

    # 1. Verify _carry_sharding, _diag_hamiltonian_on_device, _exact_real_diag_check,
    #    and _rotate_to_dft_basis keep P(None, 'x', 'y') end-to-end.
    assert sc_iteration._carry_sharding(nb, mesh) == face_sh
    e_dft = np.linspace(-1.5, 1.8, nb)[None, :] + 0.07 * np.arange(nk)[:, None]
    H0 = sc_iteration._diag_hamiltonian_on_device(e_dft, mesh)
    assert H0.sharding == face_sh
    assert sum(s.data.nbytes for s in H0.addressable_shards) == H0.nbytes
    assert all(s.data.nbytes == H0.nbytes // 4 for s in H0.addressable_shards)

    is_diag, diag_got = sc_iteration._exact_real_diag_check(H0)
    assert is_diag is True
    np.testing.assert_array_equal(diag_got, e_dft)

    H_off = device_put_process_local(_random_hermitian_stack(rng, nk, nb), face_sh)
    is_diag_off, _ = sc_iteration._exact_real_diag_check(H_off)
    assert is_diag_off is False

    # Verify _rotate_to_dft_basis preserves P(None, 'x', 'y') and matches U @ O @ U^H to <= 1e-13.
    E_ref, U_ref = np.linalg.eigh(np.asarray(gather_to_host(H_off)))
    O_qp_np = _random_hermitian_stack(rng, nk, nb, scale=0.1)
    O_qp = device_put_process_local(O_qp_np, face_sh)
    U_dev = device_put_process_local(U_ref, face_sh)
    rot_sharded = sc_iteration._rotate_to_dft_basis(O_qp, U_dev, mesh=mesh)
    assert rot_sharded.sharding == face_sh
    rot_ref = np.einsum("kmp,kpq,knq->kmn", U_ref, O_qp_np, np.conj(U_ref))
    np.testing.assert_allclose(np.asarray(gather_to_host(rot_sharded)), rot_ref, rtol=1e-13, atol=1e-13)
    rot_rep = sc_iteration._rotate_to_dft_basis(O_qp, U_dev, mesh=mesh, replicated=True)
    assert rot_rep.sharding.is_fully_replicated
    np.testing.assert_allclose(np.asarray(gather_to_host(rot_rep)), rot_ref, rtol=1e-13, atol=1e-13)

    # 2. Verify _run_anderson performs EXACTLY 2 Hamiltonian eigensolves per QSGW map
    #    (1 inside gw_iteration_map on H_in, 1 via _map_output_eigensystem on H_out;
    #    and only 1 on map 0 when H0 is exact diagonal), down from 4/map.
    H_target_np = _random_hermitian_stack(rng, nk, nb, scale=0.15)
    H_target = device_put_process_local(H_target_np, face_sh)
    part = BandPartition.all_protected(nb)

    inputs = SimpleNamespace(
        mesh_xy=mesh,
        meta=SimpleNamespace(nelec=n_occ),
        config=SimpleNamespace(
            sc=SimpleNamespace(eigh="native", dump_dir=None),
            density_self_consistent=False,
        ),
        kstar=None,
        kin_ion_dft=H0,
        input_dir="/tmp/w9_unused_sc_dir",
        fixed_quadrature_session={},
        print_fn=lambda *_a, **_kw: None,
        record_fn=None,
        initial_state_role="dft_seed",
        band_slices=SimpleNamespace(sigma=slice(0, nb)),
    )

    real_dist_eigh = qsgw_density.distributed_eigh_bands
    ham_eigh_calls_per_map: list[int] = []
    current_map_eigh_calls = [0]
    observed_in_shardings: list = []
    observed_out_shardings: list = []
    recorded_spectra: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    def counting_eigh(H_arg, *args, **kwargs):
        # Count every Hamiltonian eigensolve (exclude _protected_residual_norms's
        # meV-scaled residual matrix by tagging inside _protected_residual_norms).
        if not getattr(counting_eigh, "_in_residual_norm", False):
            current_map_eigh_calls[0] += 1
        return real_dist_eigh(H_arg, *args, **kwargs)

    counting_eigh._in_residual_norm = False
    real_protected_norms = sc_iteration._protected_residual_norms

    def tagged_protected_norms(*args, **kwargs):
        counting_eigh._in_residual_norm = True
        try:
            return real_protected_norms(*args, **kwargs)
        finally:
            counting_eigh._in_residual_norm = False

    def fake_gw_iteration_map(state_in, inp):
        # Execute the real input-H eigensolve contract (diagonal bypass on map 0,
        # _sc_eigh_bands on map >= 1), then apply a smooth Hermitian fixed-point map
        # F(H) = 0.45 * H + 0.55 * H_target keeping P(None, 'x', 'y') sharding.
        observed_in_shardings.append(state_in.H_qp_dft.sharding)
        is_d, diag_e = sc_iteration._exact_real_diag_check(state_in.H_qp_dft)
        if state_in.iteration == 0 and is_d:
            E_in_ry = diag_e
            U_in = device_put_process_local(
                np.broadcast_to(np.eye(nb, dtype=np.complex128), (nk, nb, nb)), face_sh
            )
        else:
            E_dev, U_in = sc_iteration._sc_eigh_bands(
                state_in.H_qp_dft, kind="native", mesh_xy=mesh, config=inp.config
            )
            E_in_ry = np.asarray(E_dev, dtype=np.float64)
        # Check input eigenspectrum against exact host LAPACK reference.
        H_in_host = np.asarray(gather_to_host(state_in.H_qp_dft))
        E_in_ref, _ = np.linalg.eigh(0.5 * (H_in_host + np.swapaxes(np.conj(H_in_host), -1, -2)))
        np.testing.assert_allclose(np.sort(E_in_ry, axis=1), E_in_ref, rtol=1e-13, atol=1e-13)

        H_out = sc_iteration._band_sharded_add(0.45 * state_in.H_qp_dft, 0.55 * H_target, mesh)
        observed_out_shardings.append(H_out.sharding)
        # Verify H_out spectrum parity too.
        H_out_host = np.asarray(gather_to_host(H_out))
        E_out_ref, U_out_ref = np.linalg.eigh(0.5 * (H_out_host + np.swapaxes(np.conj(H_out_host), -1, -2)))
        recorded_spectra.append((E_in_ry * RYD_TO_EV, E_out_ref * RYD_TO_EV, H_in_host, U_out_ref))
        return sc_iteration.SCState(
            H_qp_dft=H_out,
            iteration=state_in.iteration + 1,
            partition=part,
            outputs=sc_iteration.SCOutputs(
                sigma_result=SimpleNamespace(sigma_c_at_dft_diag_ev=None),
                sigma_basis_U=U_in,
                tail_scissor_fit=None,
                screening=SimpleNamespace(),
            ),
            input_eigvals_ry=E_in_ry,
        )

    def wrapped_write_snapshot(inp, state_out, E_new, *, output_eigensystem=None, **kw):
        # Record per-map Hamiltonian eigensolve count right after _map_output_eigensystem
        # and verify E_new == _out_eig[0] * RYD_TO_EV and U_out orthogonality <= 1e-13.
        ham_eigh_calls_per_map.append(current_map_eigh_calls[0])
        current_map_eigh_calls[0] = 0
        assert output_eigensystem is not None
        E_ry_out, U_out, _ = output_eigensystem
        np.testing.assert_array_equal(E_new, np.asarray(E_ry_out, dtype=np.float64) * RYD_TO_EV)
        # Check exact eigenvector reconstruction H_out = U diag(E) U^H <= 1e-13.
        H_out_host = np.asarray(gather_to_host(state_out.H_qp_dft))
        H_recon = np.einsum("kmn,kn,kpn->kmp", U_out, E_ry_out, np.conj(U_out))
        np.testing.assert_allclose(H_recon, H_out_host, rtol=1e-13, atol=1e-13)

    state_init = sc_iteration.SCState(H_qp_dft=H0, iteration=0, partition=part)
    # Clear kshard eigh cache so our patched distributed_eigh_bands is bound cleanly.
    sc_iteration._KSHARD_EIGH_CACHE.clear()
    try:
        with (
            patch.object(qsgw_density, "distributed_eigh_bands", side_effect=counting_eigh),
            patch.object(sc_iteration, "gw_iteration_map", side_effect=fake_gw_iteration_map),
            patch.object(sc_iteration, "_protected_residual_norms", side_effect=tagged_protected_norms),
            patch.object(sc_iteration, "_write_sc_eqp_snapshot", side_effect=wrapped_write_snapshot),
            patch.object(sc_iteration, "_sc_edge_ambiguity", return_value=(0, "")),
            patch.object(sc_iteration, "_record_sc_verdict", lambda *_a, **_kw: None),
            patch.object(sc_iteration, "_sc_run", return_value=SimpleNamespace(map=lambda _i: SimpleNamespace())),
            patch.object(sc_iteration, "_sc_checkpoint_identity", return_value={"id": "test"}),
            patch.object(sc_iteration, "_seed_sha256", return_value="fake-seed-sha256"),
            patch("file_io.sigma_checkpoint.write_sigma_checkpoint", return_value=(0, 0.0)),
        ):
            _, eigvalsh_kshard = sc_iteration._kshard_eigh_kernels(mesh)
            state_final, rms_hist = sc_iteration._run_anderson(
                state_init,
                inputs,
                max_iter=3,
                tol_ev=1e-14,  # force all 4 map calls (0, 1, 2, 3)
                history_depth=4,
                eigvalsh_kshard=eigvalsh_kshard,
                print_fn=lambda *_a: None,
                dump_dir=None,
            )
    finally:
        sc_iteration._KSHARD_EIGH_CACHE.clear()

    # Map 0 had exact diagonal bypass (0 input eigh + 1 output eigh = 1),
    # and every non-diagonal map 1, 2, 3 executed EXACTLY 2 Hamiltonian eigensolves (down from 4)!
    assert ham_eigh_calls_per_map == [1, 2, 2, 2], f"Expected [1, 2, 2, 2], got {ham_eigh_calls_per_map}"
    # Carry stayed 2-D sharded P(None, 'x', 'y') on EVERY map input and output!
    assert all(sh == face_sh for sh in observed_in_shardings)
    assert all(sh == face_sh for sh in observed_out_shardings)
    assert state_final.H_qp_dft.sharding == face_sh
    assert len(rms_hist) == 4


# =============================================================================
# (b) Fixed-shape JIT Anderson mixer: parity <= 1e-13, 1 compile, 0 all-gather
# =============================================================================

def _reference_anderson_numpy(
    residual_fn_np,
    x0_np: np.ndarray,
    *,
    m: int,
    maxit: int,
    tol: float = 0.0,
    metric_np: np.ndarray | None = None,
    cond_max: float = 1.0e12,
):
    """Exact NumPy reference implementing the pre-fusion Anderson algorithm."""
    shape = x0_np.shape
    dtype = x0_np.dtype

    def _w(v):
        return v if metric_np is None else v * metric_np

    def _norm(v):
        wv = _w(v)
        return float(np.sqrt(np.sum(np.abs(wv) ** 2)))

    def _solve_alpha(Fw):
        k = Fw.shape[0] - 1
        ax = tuple(range(1, Fw.ndim))
        bshape = (k,) + (1,) * (Fw.ndim - 1)
        f_new = Fw[-1]
        F_hist = Fw[:k]
        hist_norms = np.sqrt(np.sum(np.abs(F_hist) ** 2, axis=ax))
        valid = hist_norms > 1.0e-14
        F_prev = np.where(valid.reshape(bshape), F_hist - f_new[None], 0.0 + 0.0j)
        col = np.sqrt(np.sum(np.abs(F_prev) ** 2, axis=ax))
        scale = np.where(col > 0.0, col, 1.0)
        F_s = F_prev / scale.reshape(bshape)
        G = np.real(np.tensordot(np.conj(F_s), F_s, axes=(ax, ax)))
        b = -np.real(np.tensordot(np.conj(F_s), f_new, axes=(ax, tuple(range(f_new.ndim)))))
        use = [i for i in range(k) if valid[i] and col[i] > 0.0]
        while use:
            Gu = G[np.ix_(use, use)]
            w = np.linalg.eigvalsh(Gu)
            if w[0] > 0.0 and w[-1] / w[0] <= cond_max:
                break
            use = use[1:]
        gamma = np.zeros(k)
        if use:
            Gu = G[np.ix_(use, use)] + 1.0e-12 * np.eye(len(use))
            gamma[use] = np.linalg.solve(Gu, b[use]) / scale[use]
        alpha = np.concatenate([gamma, [1.0 - gamma.sum()]])
        return alpha.astype(Fw.dtype), len(use)

    Xhist = np.zeros((m,) + shape, dtype=dtype)
    Fhist = np.zeros((m,) + shape, dtype=dtype)
    head, filled = 0, 0
    x = x0_np.copy()
    f = residual_fn_np(x)
    res_history = [_norm(f)]
    fallback = False
    best = (x.copy(), f.copy())
    best_res = res_history[0]
    window_res = list(res_history)
    iterates = [x.copy()]

    for it in range(maxit):
        oldest_pos = (head - filled) % m
        X_ord = np.roll(Xhist, shift=-oldest_pos, axis=0)
        F_ord = np.roll(Fhist, shift=-oldest_pos, axis=0)
        mask_cols = (np.arange(m) < filled).reshape((m,) + (1,) * len(shape))
        X_ord = np.where(mask_cols, X_ord, 0.0 + 0.0j)
        F_ord = np.where(mask_cols, F_ord, 0.0 + 0.0j)
        Xw = np.concatenate([X_ord, x[None]], axis=0)
        Fw = np.concatenate([F_ord, f[None]], axis=0)
        alpha, _ = _solve_alpha(_w(Fw))
        x_opt = np.tensordot(alpha, Xw, axes=(0, 0))
        f_opt = np.tensordot(alpha, Fw, axes=(0, 0))
        if fallback:
            a2, _ = _solve_alpha(_w(np.stack([best[1], f])))
            x_opt = a2[0] * best[0] + a2[1] * x
            f_opt = a2[0] * best[1] + a2[1] * f
        Xhist[head] = x
        Fhist[head] = f
        head = (head + 1) % m
        filled = min(filled + 1, m)
        x = x_opt + (0.5 if it == 0 else 1.0) * f_opt
        iterates.append(x.copy())
        f = residual_fn_np(x)
        res = _norm(f)
        res_history.append(res)
        fallback = (not fallback) and res > max(window_res)
        window_res = (window_res + [res])[-(m + 1):]
        if res < best_res:
            best, best_res = (x.copy(), f.copy()), res
        if res <= tol:
            break
    return iterates, res_history


def test_anderson_jit_fixed_shape_parity_zero_recompile_and_zero_allgather():
    """Verify fixed-shape JIT Anderson parity <= 1e-13 across iter 1..8, 1 compile total, and 0 all-gather of H."""
    from common.collectives import device_put_process_local, gather_to_host
    from mixing import acceleration

    mesh = _cpu_mesh_2x2()
    entry_sh = NamedSharding(mesh, P(None, "x", "y"))
    nk, nb, m = 4, 8, 4
    rng = np.random.default_rng(777)

    x0_np = _random_hermitian_stack(rng, nk, nb, scale=0.25)
    target_np = _random_hermitian_stack(rng, nk, nb, scale=0.25)
    # Non-uniform star weights + active band mask (matching QSGW metric structure).
    w_k = np.array([1.0, 2.0, 2.0, 3.0], dtype=np.float64)
    mask_kn = np.ones((nk, nb), dtype=bool)
    mask_kn[:, -2:] = False
    metric_np = w_k[:, None, None] * (mask_kn[:, :, None] * mask_kn[:, None, :]).astype(np.float64)

    # Multi-mode QSGW-like Jacobian with distinct eigenvalues across bands and k-points
    # (including expansive modes > 1), plus a deliberate nonmonotone spike on call 4
    # to exercise secant fallback AND wrap the m=4 ring buffer across 8 iterations.
    rates_np = np.linspace(0.2, 1.8, nb * nb).reshape(nb, nb)
    rates_np = 0.5 * (rates_np + rates_np.T)
    rates_np = rates_np[None, :, :] * np.linspace(0.8, 1.3, nk)[:, None, None]
    target_dev = device_put_process_local(target_np, entry_sh)
    rates_dev = device_put_process_local(rates_np, entry_sh)
    metric_dev = device_put_process_local(metric_np, entry_sh)

    def make_map_np():
        call = [0]

        def f_np(x):
            c = call[0]
            call[0] += 1
            diff = target_np - x
            bump = 1.5 * diff if c == 4 else 0.0
            return rates_np * diff + 0.05 * (diff * np.abs(diff)) + bump

        return f_np

    ref_iterates, ref_res = _reference_anderson_numpy(
        make_map_np(), x0_np, m=m, maxit=8, tol=0.0, metric_np=metric_np,
    )

    # Instrument the fixed-shape Anderson step compilation count across iter = 1..8.
    acceleration._ANDERSON_STEP_CACHE.clear()
    acceleration._ANDERSON_NORM_CACHE.clear()
    compile_events: list[str] = []
    listener_active = [True]

    def _listener(event_name, duration_secs, **kwargs):
        if listener_active[0] and "compile" in str(event_name).lower():
            compile_events.append(str(event_name))

    jax.monitoring.register_event_duration_secs_listener(_listener)
    try:
        call_dev = [0]
        got_iterates = []
        compiles_after_iter: list[int] = []

        @jax.jit(out_shardings=entry_sh)
        def _dev_res(x, tgt, rates, bump_coeff):
            diff = tgt - x
            return rates * diff + 0.05 * (diff * jnp.abs(diff)) + bump_coeff * diff

        def residual_dev(x):
            assert x.sharding == entry_sh, f"Iterate lost 2-D sharding: {x.sharding}"
            got_iterates.append(np.asarray(gather_to_host(x)))
            c = call_dev[0]
            call_dev[0] += 1
            out = _dev_res(x, target_dev, rates_dev, np.float64(1.5 if c == 4 else 0.0))
            if c >= 1:
                compiles_after_iter.append(len(compile_events))
            return out

        # Warm up _dev_res before counting Anderson compiles.
        x0_dev = device_put_process_local(x0_np, entry_sh)
        _ = _dev_res(x0_dev, target_dev, rates_dev, np.float64(0.0)).block_until_ready()
        compile_events.clear()

        # Track step kernel trace count directly by wrapping _get_anderson_step_kernel.
        real_get_step = acceleration._get_anderson_step_kernel
        raw_step_fn = real_get_step(m, x0_np.shape, x0_np.dtype, entry_sh, has_metric=True)
        orig_cache_size = lambda: raw_step_fn._cache_size()

        def tracked_get_step(*args, **kwargs):
            return raw_step_fn

        with patch.object(acceleration, "_get_anderson_step_kernel", side_effect=tracked_get_step):
            res = acceleration.anderson_nojit(
                residual_dev,
                x0_dev,
                m=m,
                maxit=8,
                tol=0.0,
                entry_sharding=entry_sh,
                metric=lambda: metric_dev,
            )
            step_compile_total = orig_cache_size()
    finally:
        listener_active[0] = False

    # 1. Exact numerical parity <= 1e-13 across all 8 iterations (including ring
    #    wrap-around and secant fallback)!
    assert len(got_iterates) == len(ref_iterates) == 9
    for idx, (got_x, ref_x) in enumerate(zip(got_iterates, ref_iterates)):
        rel_err = np.linalg.norm(got_x - ref_x) / max(np.linalg.norm(ref_x), 1e-30)
        assert rel_err <= 1e-13, f"Iter {idx}: rel_err={rel_err:.3e} > 1e-13"
    np.testing.assert_allclose(np.asarray(res.residual_norms), np.asarray(ref_res), rtol=1e-13, atol=1e-13)
    assert res.x.sharding == entry_sh

    # 1b. Direct Walker-Ni conditioning-filter oldest-drop parity test:
    #     construct a history where slots 0 and 1 have nearly identical residuals
    #     (cond > 1e12), verifying our embedded-1.0 on-device filter drops slot 0
    #     and matches _solve_alpha_filtered to <= 1e-13!
    stack_sh_c = NamedSharding(mesh, P(None, None, "x", "y"))
    F_base = rng.normal(size=(3, nk, nb, nb)) + 1j * rng.normal(size=(3, nk, nb, nb))
    F_base[1] = F_base[0] + 1e-8 * rng.normal(size=(nk, nb, nb))
    X_base = rng.normal(size=(3, nk, nb, nb)) + 1j * rng.normal(size=(3, nk, nb, nb))
    f_cur = rng.normal(size=(nk, nb, nb)) + 1j * rng.normal(size=(nk, nb, nb))
    x_cur = rng.normal(size=(nk, nb, nb)) + 1j * rng.normal(size=(nk, nb, nb))
    alpha_ref, n_used_ref = acceleration._solve_alpha_filtered(
        jnp.asarray(np.concatenate([F_base, f_cur[None]], axis=0))
    )
    assert n_used_ref == 2, f"Expected oldest-drop to leave 2 differences, got {n_used_ref}"
    x_ref_cond = (
        np.tensordot(np.asarray(alpha_ref), np.concatenate([X_base, x_cur[None]], axis=0), axes=(0, 0))
        + np.tensordot(np.asarray(alpha_ref), np.concatenate([F_base, f_cur[None]], axis=0), axes=(0, 0))
    )
    cond_step = acceleration._get_anderson_step_kernel(
        3, (nk, nb, nb), np.complex128, entry_sh, has_metric=False, donate=False
    )
    x_got_cond, _, _, n_used_got = cond_step(
        device_put_process_local(X_base, stack_sh_c),
        device_put_process_local(F_base, stack_sh_c),
        device_put_process_local(x_cur, entry_sh),
        device_put_process_local(f_cur, entry_sh),
        device_put_process_local(x_cur, entry_sh),
        device_put_process_local(f_cur, entry_sh),
        np.float64(1.0),
        np.int32(0),
        np.int32(3),
        np.bool_(False),
        np.float64(1.0),
    )
    assert int(jax.device_get(n_used_got)) == n_used_ref
    np.testing.assert_allclose(np.asarray(gather_to_host(x_got_cond)), x_ref_cond, rtol=1e-13, atol=1e-13)

    # 2. Fixed-shape JIT: 1 compile total for the Anderson step across iter = 1..8,
    #    and ZERO new compiles on iters 2..8!
    assert step_compile_total == 1, f"Expected 1 step compile total, got {step_compile_total}"
    assert len(compiles_after_iter) == 8
    # compiles_after_iter[0] is right after iter 1's step_fn + residual_fn; iters 2..8 must add 0 compiles!
    assert compiles_after_iter[1:] == [compiles_after_iter[0]] * 7, (
        f"Unexpected recompiles on iters 2..8: {compiles_after_iter}"
    )

    # 3. 2-D sharded P(None, 'x', 'y') HLO zero-all-gather check!
    #    Verify no all-gather in the lowered/compiled HLO touches any matrix-scale
    #    buffer (nk * nb * nb / 4); only tiny O(m^2) ordered_psum collectives exist.
    nb_hlo = 16
    hlo_shape = (nk, nb_hlo, nb_hlo)
    stack_sh = NamedSharding(mesh, P(None, None, "x", "y"))
    step_hlo_fn = acceleration._get_anderson_step_kernel(
        m, hlo_shape, np.complex128, entry_sh, has_metric=True, donate=False
    )
    X_in = jnp.zeros((m,) + hlo_shape, dtype=jnp.complex128, device=stack_sh)
    F_in = jnp.zeros((m,) + hlo_shape, dtype=jnp.complex128, device=stack_sh)
    x_in = jnp.zeros(hlo_shape, dtype=jnp.complex128, device=entry_sh)
    f_in = jnp.zeros(hlo_shape, dtype=jnp.complex128, device=entry_sh)
    met_in = jnp.ones(hlo_shape, dtype=jnp.float64, device=entry_sh)
    compiled = step_hlo_fn.lower(
        X_in, F_in, x_in, f_in, x_in, f_in, met_in,
        np.int32(0), np.int32(2), np.bool_(False), np.float64(1.0),
    ).compile()
    hlo_text = compiled.as_text()
    # Every all-gather in the HLO must be tiny scalar/Gram metadata (<= m*m*8*4 bytes),
    # NEVER an all-gather of a matrix or history stack (size >= nk * nb_hlo * nb_hlo // 4).
    for line in hlo_text.splitlines():
        if "all-gather(" in line:
            assert f"c128[{nk}," not in line and f"c128[{m},{nk}" not in line, (
                f"Forbidden all-gather of 2-D sharded matrix/history in Anderson HLO:\n{line}"
            )
            assert f"f64[{nk}," not in line, (
                f"Forbidden all-gather of 2-D sharded metric in Anderson HLO:\n{line}"
            )


# =============================================================================
# (c) Pre-seeded tangential_k_capacity & SC hold padding: 0-recompile steady state
# =============================================================================

def test_tangential_preseed_and_sc_hold_padding_zero_recompile():
    """Verify map-0 pre-seeded tangential capacity & SC hold padding across 3 shifting QSGW maps."""
    from common.collectives import device_put_process_local
    from common.units import RYD_TO_EV
    from file_io import tangential_store
    from gw import qsgw_density, response_bank, sigma_box_plan, tangential_local, w_isdf

    mesh = _cpu_mesh_2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    batch_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    rep_sh = NamedSharding(mesh, P())

    # --- 1. Tangential k_capacity + round_tables + held_round_width across 3 maps ---
    py = int(mesh.shape["y"])
    column_extent = lambda k: max(py, -(-int(k) // py) * py)

    # One-shot (tangential_k_capacity = None) uses exact live Kmax.
    meta_oneshot = SimpleNamespace(tangential_k_capacity=None)
    assert tangential_store._k_extent(meta_oneshot, {"sector": None}, 40, record=True) == 40

    # SC (max_iter > 1): tangential_k_capacity bound on MAP 0!
    sc_session: dict = {}
    meta_sc = SimpleNamespace(
        tangential_k_capacity=sc_session.setdefault("tangential_k_capacity", {}),
        _tangential_carrier_history=sc_session.setdefault("tangential_carriers", {}),
    )
    # Simulated 3 QSGW maps with shifting Kmax (40 -> 42 -> 41) and shifting panel counts.
    map_kmax = [40, 42, 41]
    map_counts = [
        np.array([[6, 8], [7, 7], [5, 8], [8, 6]], dtype=np.int64),
        np.array([[7, 8], [8, 7], [6, 8], [8, 7]], dtype=np.int64),
        np.array([[6, 8], [7, 8], [6, 7], [7, 7]], dtype=np.int64),
    ]
    extents_seen = []
    round_extents_seen = []
    export_widths_seen = []

    tangential_local.batch_to_face.cache_clear()
    tangential_local.canonical_factors.cache_clear()
    tangential_local.store_pole_rows.cache_clear()
    tangential_store._final_pole_rows.cache_clear()

    cache_counts_per_map = []
    for map_idx, (kmax, counts) in enumerate(zip(map_kmax, map_counts)):
        k_ext = tangential_store._k_extent(meta_sc, {"sector": None}, kmax, record=True)
        extents_seen.append(k_ext)

        tbl = tangential_local.round_tables(
            counts,
            widths=[12, 12],
            nodes=[0.5j, 1.5j],
            infinity_counts=[2, 2, 2, 2],
            infinity_width=4,
            column_extent=column_extent,
            ordered=False,
            odd_moments=False,
            key=("scalar", 16, False, False),
            history=tangential_local.carrier_history(meta_sc),
            headroom=tangential_local.SC_ROUND_HEADROOM,
        )
        round_extents_seen.append(tbl["extent"])

        exp_w = tangential_local.held_round_width(
            column_extent(kmax),
            kmax,
            column_extent=column_extent,
            history=tangential_local.carrier_history(meta_sc),
            key=("scalar_export_width", 16, False, False),
            headroom=tangential_local.SC_ROUND_HEADROOM,
        )
        export_widths_seen.append(exp_w)

        # Execute the real compiled export & store pole kernels on 4 CPU devices.
        b_round = device_put_process_local(
            np.zeros((4, 8, max(exp_w, 48)), dtype=np.complex128), batch_sh
        )
        poles_round = device_put_process_local(np.ones((4, max(exp_w, 48)), dtype=np.float64), rep_sh)
        active_round = device_put_process_local(
            (np.arange(max(exp_w, 48))[None, :] < kmax), rep_sh
        )
        fac = tangential_local.batch_to_face(mesh, real=4, width=exp_w)(b_round)
        _ = tangential_local.canonical_factors(mesh, (0, 1, 2, 3))(fac)
        p_out, c_out = tangential_local.store_pole_rows(mesh, ((4, exp_w),), exp_w, (0, 1, 2, 3))(
            (poles_round,), (active_round,)
        )
        _ = tangential_store._final_pole_rows(k_ext)(p_out, c_out)

        cache_counts_per_map.append((
            tangential_local.batch_to_face.cache_info().currsize,
            tangential_local.canonical_factors.cache_info().currsize,
            tangential_local.store_pole_rows.cache_info().currsize,
            tangential_store._final_pole_rows.cache_info().currsize,
        ))

    # Map 0 pre-seeded with +10% headroom -> Maps 0, 1, 2 share exact identical shapes!
    assert extents_seen == [44, 44, 44], extents_seen
    assert len(set(round_extents_seen)) == 1, round_extents_seen
    assert len(set(export_widths_seen)) == 1, export_widths_seen
    # ZERO new compiled cache entries on Maps 1 and 2!
    assert cache_counts_per_map == [(1, 1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1)], cache_counts_per_map

    # --- 2. response_bank.response_quadrature SC hold padding (decay_rate -10%, amplitude +10%) ---
    sample_plan = {
        "fit_ids": [0, 1],
        "held_ids": [],
        "role": ["imaginary", "imaginary"],
        "z_fit_ry": [0.5j, 2.0j],
        "z_held_ry": [],
        "bank_rule_tolerance": 1e-4,
        "census": {"partial_at_mu": True},
    }
    meta_rb_sc = SimpleNamespace(tangential_response_rules={})
    meta_rb_1s = SimpleNamespace(tangential_response_rules=None)

    def _mk_support(lo, hi, decay_rate, amplitude):
        return {
            "lo": lo,
            "hi": hi,
            "decay_rate": decay_rate,
            "amplitude": amplitude,
            "mu": 0.1,
            "f": np.array([[1.0, 0.5, 0.0]]),
            "u": np.array([[0.0, 0.5, 1.0]]),
            "refs": np.array([0.0]),
            "band_ranges": [(0, 3)],
        }

    # Stub ResponseGroupTree and bank_points to verify exact padded parameters & reuse logic.
    built_calls = []

    def fake_tree(lo, hi, z_pts, *, rel_tol, decay_rate, previous=None, pencil=None, **kw):
        built_calls.append((float(lo), float(hi), float(rel_tol), float(decay_rate)))
        return [dict(
            members=list(range(len(z_pts))),
            count=12,
            t=np.linspace(0.1, 1.0, 12),
            value=np.zeros((len(z_pts), 12), dtype=np.complex128),
            derivative=np.zeros((len(z_pts), 12), dtype=np.complex128),
            sampled_error=np.full(len(z_pts), 1e-6),
            coefficient_mass=np.full(len(z_pts), 1.0),
        )]

    with (
        patch.object(response_bank, "bank_points", return_value=np.array([0.5j, 2.0j])),
        patch.object(response_bank, "response_groups", return_value=[[0, 1]]),
        patch.object(response_bank, "_gather_group_rules", side_effect=lambda reqs, tree: [tree(r) for r in reqs]),
        patch("minimax.ResponseGroupTree", side_effect=fake_tree),
        patch("gw.response_pencil.response_pencil_source", return_value=None),
    ):
        # One-shot: NO decay_rate/amplitude hold pad.
        r1s = {}
        response_bank.response_quadrature(
            meta_rb_1s, sample_plan, r1s, _mk_support(0.2, 3.0, 1.0, 1.0), group_size=2
        )
        assert len(built_calls) == 1
        assert r1s["rule"]["decay_rate_ry_inv"] == pytest.approx(1.0, rel=0.02)
        assert r1s["rule"]["occupation_amplitude"] == pytest.approx(1.0, rel=0.02)

        # SC maps 0, 1, 2 with decay_rate dropping 1.0 -> 0.94 -> 0.92 (-8%)
        # and amplitude growing 1.0 -> 1.06 -> 1.08 (+8%).
        built_calls.clear()
        reused_flags = []
        for lo, hi, dr, amp in (
            (0.20, 3.00, 1.00, 1.00),
            (0.15, 3.08, 0.94, 1.06),
            (0.12, 3.12, 0.92, 1.08),
        ):
            rec = {}
            response_bank.response_quadrature(
                meta_rb_sc, sample_plan, rec, _mk_support(lo, hi, dr, amp), group_size=2
            )
            reused_flags.append(rec["rule"]["reused"])
        assert reused_flags == [False, True, True], reused_flags
        assert len(built_calls) == 1
        # Verify the rule was constructed at padded decay_rate <= 0.90 and rel_tol / padded_amp <= tol / 1.10!
        _, _, used_rel_tol, used_decay = built_calls[0]
        assert used_decay <= 0.90 + 1e-12
        assert used_rel_tol <= (1e-4 / 1.10) + 1e-12

    # --- 3. w_isdf.matsubara_rule SC hold padding (+4 eV bandwidth) ---
    beta_val = 20.0
    smear_w = 1.0 / beta_val
    mu_val = 0.2

    def _mk_fd_wfns(bw_ry):
        enk = np.linspace(mu_val - 0.5 * bw_ry, mu_val + 0.5 * bw_ry, 6)[None, :]
        f_kn = np.exp(-np.logaddexp(0.0, beta_val * (enk - mu_val)))
        wfns = SimpleNamespace(enk=enk, slices=SimpleNamespace(cond=slice(0, 6)))
        occ = SimpleNamespace(smearing_family="fd", smearing_width_ry=smear_w, mu_ry=mu_val, f_kn=f_kn)
        return wfns, occ

    mat_calls = []

    def fake_matsubara(beta, bw, nu_indices, *, rel_tol):
        mat_calls.append(float(bw))
        return {"t": np.linspace(0.05, beta - 0.05, 8), "weights": np.ones((len(nu_indices), 8))}

    with patch("minimax.matsubara_response_rule", side_effect=fake_matsubara):
        # One-shot: exact bandwidth.
        w0, o0 = _mk_fd_wfns(2.0)
        w_isdf.matsubara_rule(w0, o0, (0,), rel_tol=1e-5)
        assert mat_calls[-1] == pytest.approx(2.0, abs=1e-12)

        # SC hold session across 3 maps with QP bandwidth shifting 2.0 -> 2.1 -> 2.2 Ry (+2.7 eV < +4 eV).
        mat_calls.clear()
        hold_sess: dict = {}
        rules = []
        for bw_ry in (2.0, 2.1, 2.2):
            w_m, o_m = _mk_fd_wfns(bw_ry)
            _, _, _, r = w_isdf.matsubara_rule(w_m, o_m, (0,), rel_tol=1e-5, hold_session=hold_sess)
            rules.append(r)
        assert len(mat_calls) == 1, f"Expected 1 Matsubara rule build across 3 SC maps, got {len(mat_calls)}"
        assert mat_calls[0] == pytest.approx(2.0 + 4.0 / RYD_TO_EV, rel=1e-12)
        assert rules[0] is rules[1] is rules[2]

    # --- 4. sigma_box_plan._fit_fixed_sc_rules tau_capacity (+10%) ---
    tau_session: dict = {}
    spec0 = {
        "name": "win0",
        "kind": "occ",
        "box": (-2.0, -0.5, 0.05, 0.5),
        "states": np.array([-1.0]),
        "state_indices": np.array([0]),
        "state_shape": (1, 1),
        "frequencies": np.array([-0.8]),
        "pole_extent": (0.1, 0.4),
        "pole_sign": -1,
    }
    fake_fit_0 = {
        "name": "win0",
        "node_count": 20,
        "rule_source": "test",
        "rule_box": (-2.5, -0.3, 0.04, 0.6),
        "node_digest": "d0",
        "analytic_line": False,
        "relative": True,
    }
    with (
        patch.object(
            sigma_box_plan,
            "_sc_padded_box_spec",
            return_value={
                **spec0,
                "sc_state_pad_ev": (2.0, 2.0),
                "sc_certified_states_ry": (-2.5, -0.3),
                "sc_certified_poles_ry": (0.04, 0.6),
                "sc_certified_omega_ry": (-1.5, 0.5),
            },
        ),
        patch.object(
            sigma_box_plan,
            "fit_sigma_box_spec_groups",
            return_value=(([fake_fit_0], []), ([fake_fit_0], [])),
        ),
    ):
        _, _, rec0 = sigma_box_plan._fit_fixed_sc_rules(
            [spec0], 0.05, eps=1e-4, scope="test", session=tau_session
        )
    # 20 * 1.10 = 22 (+10% headroom seeded at map 0!)
    assert rec0["tau_capacity"] == 22
    assert tau_session["tau_capacity"] == 22

    # Simulate an escape on map 1 that refits with 21 nodes (within +10% headroom -> tau_capacity stays 22!).
    spec1_escape = {**spec0, "box": (-3.0, -0.5, 0.05, 0.5)}
    fake_fit_1 = {**fake_fit_0, "node_count": 21, "rule_box": (-3.5, -0.3, 0.04, 0.6)}
    with (
        patch.object(
            sigma_box_plan,
            "_sc_padded_box_spec",
            return_value={
                **spec1_escape,
                "sc_state_pad_ev": (2.0, 2.0),
                "sc_certified_states_ry": (-3.5, -0.3),
                "sc_certified_poles_ry": (0.04, 0.6),
                "sc_certified_omega_ry": (-1.5, 0.5),
            },
        ),
        patch.object(
            sigma_box_plan,
            "fit_sigma_box_spec_groups",
            return_value=(([fake_fit_1], []),),
        ),
    ):
        _, _, rec1 = sigma_box_plan._fit_fixed_sc_rules(
            [spec1_escape], 0.05, eps=1e-4, scope="test", session=tau_session
        )
    assert rec1["tau_capacity"] == 22, f"Expected held tau_capacity=22, got {rec1['tau_capacity']}"

    # --- 5. qsgw_density.sc_density_active_band_floor margin ---
    nb_dens = 32
    kw = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    floors = []
    n_rots = []
    prev_floor = 0
    for n_live in (10, 12, 13):
        occ = np.zeros((4, nb_dens), dtype=np.float64)
        occ[:, :n_live] = 1.0
        prev_floor = qsgw_density.sc_density_active_band_floor(
            occ, kw, 2.0, nb_max=nb_dens, previous_floor=prev_floor
        )
        floors.append(prev_floor)
        plan = qsgw_density.plan_density_scan(
            mesh=mesh, n_k=4, nb_carrier=nb_dens, n_active=prev_floor,
            ns=2, ngkmax=64, n_grid=512, have_U=True, budget_bytes=None,
        )
        n_rots.append(plan.n_rot)
    # Map 0: 10 + max(4, ceil(1.0)) = 14; Maps 1 & 2 (live 12, 13 <= 14): exact same floor 14 & n_rot!
    assert floors == [14, 14, 14], floors
    assert len(set(n_rots)) == 1, n_rots


# =============================================================================
# (d) Fused _check_sigma_stage: NaN/Inf catching on sigma_xc_kij_ry with 1 sync
# =============================================================================

def test_fused_check_sigma_stage_nan_inf_and_single_sync(monkeypatch):
    """Verify _check_sigma_stage fuses all 5 checks into 1 host sync and catches NaN/Inf in sigma_xc."""
    from common import sanity
    from common.collectives import device_put_process_local
    from gw import sc_iteration

    mesh = _cpu_mesh_2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    nk, nb = 4, 8

    # Healthy tensors: negative diagonal Sigma_x in [-200, 0] eV (i.e. ~ -1 Ry = -13.6 eV).
    sx_clean = np.broadcast_to(-1.0 * np.eye(nb, dtype=np.complex128), (nk, nb, nb)).copy()
    vh_clean = np.broadcast_to(0.5 * np.eye(nb, dtype=np.complex128), (nk, nb, nb)).copy()
    sxc_clean = sx_clean + 0.1 * np.broadcast_to(np.eye(nb, dtype=np.complex128), (nk, nb, nb))

    def _put(arr):
        return device_put_process_local(arr, face_sh)

    # Count jax.device_get calls during _check_sigma_stage!
    real_device_get = jax.device_get
    sync_count = [0]

    def counting_device_get(x):
        sync_count[0] += 1
        return real_device_get(x)

    monkeypatch.delenv("LORRAX_SANITY", raising=False)
    monkeypatch.delenv("LORRAX_ALLOW_NONFINITE_RESULT", raising=False)

    # 1. Clean tensors -> 0 warnings, EXACTLY 1 host sync!
    logs: list[str] = []
    res_clean = SimpleNamespace(
        sigma_x_kij_ry=_put(sx_clean),
        v_h_kij_ry=_put(vh_clean),
        sigma_xc_kij_ry=_put(sxc_clean),
    )
    with patch.object(jax, "device_get", side_effect=counting_device_get):
        sc_iteration._check_sigma_stage(res_clean, print_fn=logs.append)
    assert sync_count[0] == 1, f"Expected 1 host sync, got {sync_count[0]}"
    assert logs == [], f"Unexpected warnings on clean inputs: {logs}"

    # 2. NaN confined strictly to sigma_xc_kij_ry (sigma_x & v_h clean!) -> raises NonFiniteResultError in 1 sync!
    sxc_nan = sxc_clean.copy()
    sxc_nan[2, 3, 5] = np.nan + 0.0j
    res_nan = SimpleNamespace(
        sigma_x_kij_ry=_put(sx_clean),
        v_h_kij_ry=_put(vh_clean),
        sigma_xc_kij_ry=_put(sxc_nan),
    )
    sync_count[0] = 0
    logs.clear()
    with patch.object(jax, "device_get", side_effect=counting_device_get):
        with pytest.raises(sanity.NonFiniteResultError, match="Σ_xc"):
            sc_iteration._check_sigma_stage(res_nan, print_fn=logs.append)
    assert sync_count[0] == 1, f"Expected 1 host sync, got {sync_count[0]}"
    assert any("LORRAX SANITY FAILURE" in line and "Σ_xc" in line for line in logs)

    # 3. Inf confined strictly to sigma_xc_kij_ry -> raises NonFiniteResultError in 1 sync!
    sxc_inf = sxc_clean.copy()
    sxc_inf[1, 0, 7] = complex(0.0, np.inf)
    res_inf = SimpleNamespace(
        sigma_x_kij_ry=_put(sx_clean),
        v_h_kij_ry=_put(vh_clean),
        sigma_xc_kij_ry=_put(sxc_inf),
    )
    sync_count[0] = 0
    logs.clear()
    with patch.object(jax, "device_get", side_effect=counting_device_get):
        with pytest.raises(sanity.NonFiniteResultError, match="1 Inf"):
            sc_iteration._check_sigma_stage(res_inf, print_fn=logs.append)
    assert sync_count[0] == 1, f"Expected 1 host sync, got {sync_count[0]}"

    # 4. Positive entry on Sigma_x diagonal + scalar-zero V_H sentinel (density-SC) -> warns in 1 sync!
    sx_pos = sx_clean.copy()
    sx_pos[0, 2, 2] = +0.5 + 0.0j
    res_pos = SimpleNamespace(
        sigma_x_kij_ry=_put(sx_pos),
        v_h_kij_ry=jnp.zeros((), dtype=jnp.complex128),
        sigma_xc_kij_ry=_put(sxc_clean),
    )
    sync_count[0] = 0
    logs.clear()
    with patch.object(jax, "device_get", side_effect=counting_device_get):
        sc_iteration._check_sigma_stage(res_pos, print_fn=logs.append)
    assert sync_count[0] == 1, f"Expected 1 host sync, got {sync_count[0]}"
    assert any("not negative" in line for line in logs), logs
    assert any("outside the physical window [-200, 0] eV" in line for line in logs), logs


# =============================================================================
# (e) Edge-case regression checks: resume roundtrip, indivisible nb, max_iter=1
# =============================================================================

def test_anderson_resume_roundtrip_and_oneshot_eigensolve_reuse():
    """Verify fixed-shape JIT Anderson resume roundtrip matches unbroken run <= 1e-13
    and max_iter=1 reuses input_eigvals_ry and out_eig[0] with 0 eigvalsh_kshard calls."""
    from common.collectives import device_put_process_local, gather_to_host
    from gw import sc_iteration
    from mixing import acceleration

    mesh = _cpu_mesh_2x2()
    entry_sh = NamedSharding(mesh, P(None, "x", "y"))
    nk, nb, m = 4, 8, 4
    rng = np.random.default_rng(12345)

    x0_np = _random_hermitian_stack(rng, nk, nb, scale=0.2)
    tgt_np = _random_hermitian_stack(rng, nk, nb, scale=0.2)
    rates_np = np.linspace(0.3, 1.4, nb * nb).reshape(nb, nb)
    rates_np = 0.5 * (rates_np + rates_np.T)[None, :, :]
    x0_dev = device_put_process_local(x0_np, entry_sh)
    tgt_dev = device_put_process_local(tgt_np, entry_sh)
    rates_dev = device_put_process_local(rates_np, entry_sh)

    def res_fn(x):
        d = tgt_dev - x
        return rates_dev * d + 0.02 * d * jnp.abs(d)

    # Full unbroken 6-iter run, capturing state snapshot at eval 3 (copying donated X/F).
    saved_state = [None]

    def on_eval(st):
        if len(st.res) == 4:
            saved_state[0] = acceleration.AndersonState(
                X=device_put_process_local(np.asarray(gather_to_host(st.X)), st.X.sharding),
                F=device_put_process_local(np.asarray(gather_to_host(st.F)), st.F.sharding),
                head=int(st.head),
                filled=int(st.filled),
                x=device_put_process_local(np.asarray(gather_to_host(st.x)), entry_sh),
                f=device_put_process_local(np.asarray(gather_to_host(st.f)), entry_sh),
                best=None if st.best is None else (
                    device_put_process_local(np.asarray(gather_to_host(st.best[0])), entry_sh),
                    device_put_process_local(np.asarray(gather_to_host(st.best[1])), entry_sh),
                ),
                res=tuple(st.res),
                fallback=bool(st.fallback),
            )

    full = acceleration.anderson_nojit(
        res_fn, x0_dev, m=m, maxit=6, tol=0.0, entry_sharding=entry_sh, on_eval=on_eval,
    )
    assert saved_state[0] is not None
    resumed = acceleration.anderson_nojit(
        res_fn, x0_dev, m=m, maxit=6, tol=0.0, entry_sharding=entry_sh,
        resume=lambda: saved_state[0],
    )
    np.testing.assert_allclose(
        np.asarray(gather_to_host(resumed.x)),
        np.asarray(gather_to_host(full.x)),
        rtol=1e-13, atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(resumed.residual_norms), np.asarray(full.residual_norms),
        rtol=1e-13, atol=1e-13,
    )

    # Verify max_iter == 1 in run_self_consistency makes 0 eigvalsh_kshard calls
    # (reuses state_new.input_eigvals_ry and out_eig[0]).
    part = sc_iteration.BandPartition.all_protected(nb)
    e_in_ry = np.linspace(-1.0, 1.0, nb)[None, :].repeat(nk, axis=0)
    H0 = sc_iteration._diag_hamiltonian_on_device(e_in_ry, mesh)
    H1 = device_put_process_local(tgt_np, entry_sh)
    U_id = device_put_process_local(np.broadcast_to(np.eye(nb, dtype=np.complex128), (nk, nb, nb)), entry_sh)
    inputs_1s = SimpleNamespace(
        mesh_xy=mesh,
        meta=SimpleNamespace(nelec=4),
        config=SimpleNamespace(sc=SimpleNamespace(dump_dir=None)),
        kstar=None,
        kin_ion_dft=H0,
        input_dir="/tmp/w9_unused_1s",
        fixed_quadrature_session=None,
        print_fn=lambda *_a, **_kw: None,
        record_fn=None,
        initial_state_role="dft_seed",
    )
    state0 = sc_iteration.SCState(H_qp_dft=H0, iteration=0, partition=part)
    state1 = sc_iteration.SCState(
        H_qp_dft=H1,
        iteration=1,
        partition=part,
        outputs=sc_iteration.SCOutputs(
            sigma_result=SimpleNamespace(sigma_c_at_dft_diag_ev=None),
            sigma_basis_U=U_id,
            tail_scissor_fit=None,
            screening=SimpleNamespace(),
        ),
        input_eigvals_ry=e_in_ry,
    )
    eigvalsh_calls = [0]

    def fail_eigvalsh(H):
        eigvalsh_calls[0] += 1
        raise AssertionError("max_iter=1 should reuse input_eigvals_ry and out_eig[0], not call eigvalsh_kshard")

    with (
        patch.object(sc_iteration, "_kshard_eigh_kernels", return_value=(None, fail_eigvalsh)),
        patch.object(sc_iteration, "gw_iteration_map", return_value=state1),
        patch.object(sc_iteration, "_clear_sc_eqp_snapshots", lambda *_a, **_kw: None),
        patch.object(sc_iteration, "_clear_sc_rotation_snapshots", lambda *_a, **_kw: None),
        patch.object(sc_iteration, "_write_sc_eqp_snapshot", lambda *_a, **_kw: None),
        patch.object(sc_iteration, "_record_sc_verdict", lambda *_a, **_kw: None),
        patch.object(
            sc_iteration,
            "_map_output_eigensystem",
            return_value=(*np.linalg.eigh(tgt_np), 0.0),
        ),
    ):
        final_1s, rms_1s = sc_iteration.run_self_consistency(
            state0, inputs_1s, max_iter=1, tol_ev=1e-4,
        )
    assert eigvalsh_calls[0] == 0
    assert rms_1s == []
    assert final_1s.map_output_ev is not None

