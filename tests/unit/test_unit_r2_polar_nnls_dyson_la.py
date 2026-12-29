"""Round-2 Tier-1 dense-LA unit tests: polar Gram path, NNLS Cholesky, and HPD Dyson.

Verifies exact ``< 1e-12`` parity, fast-path dispatch (confirming the cheaper
factorization actually runs), automatic exact fallbacks on ill-conditioned /
indefinite / non-Hermitian / adversarial inputs, and HBM-neutral buffer reuse:

1. ``distrib_la.polar``: ``n x n`` scaled Gram path with Rayleigh singular-value
   refit, conditioning/cut-gap/isometry certification, and automatic fallback to
   ``2n x 2n`` Hermitian dilation (local, ``batch_reshard``, and checked plans).
2. ``distrib_la.nonnegative``: Cholesky-first active-set solve in ``_local_fused``
   and ``native2d`` ``_dist_fused`` with automatic ``lax.cond`` LU fallback.
3. ``gw.w_dyson``: ``solve_local_hpd_or_lu`` HPD Cholesky fast path on static /
   imaginary-axis symmetric Dyson operators (skipping Cholesky in ``O(n^2)`` on
   non-Hermitian complex frequencies and falling back to LU on indefinite inputs),
   plus optional precomputed ``V = H @ H`` reuse in ``dyson_sym_pair``,
   ``dyson_sym_slope_1q``, and ``dyson_sym_1q_donated``.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def mesh2x2() -> Mesh:
    devs = jax.devices("cpu")
    if len(devs) < 4:
        pytest.skip(
            f"requires 4 virtual CPU devices (got {len(devs)}; "
            "set XLA_FLAGS=--xla_force_host_platform_device_count=4)"
        )
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


@pytest.fixture(autouse=True)
def _clean_memory_budget(monkeypatch):
    from lxkit import memory

    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(4 << 30)


def _rand_unitary(rng: np.random.Generator, n: int, dtype) -> np.ndarray:
    a = rng.standard_normal((n, n))
    if np.issubdtype(dtype, np.complexfloating):
        a = a + 1j * rng.standard_normal((n, n))
    q, _ = np.linalg.qr(a.astype(dtype))
    return q.astype(dtype)


def _make_matrix_with_sv(
    rng: np.random.Generator, sv: np.ndarray, dtype,
) -> np.ndarray:
    n = int(sv.size)
    u = _rand_unitary(rng, n, dtype)
    v = _rand_unitary(rng, n, dtype)
    return ((u * sv[None, :]) @ v.conj().T).astype(dtype)


def _make_planted_kkt(
    n: int, seed: int, *, active_frac: float = 0.5, cond: float = 20.0, scale: float = 1.0,
):
    rng = np.random.default_rng(seed)
    q = _rand_unitary(rng, n, np.float64)
    eigs = np.geomspace(1.0, 1.0 / cond, n)
    a = (q * eigs[None, :]) @ q.T
    a = 0.5 * (a + a.T)
    x_true = rng.uniform(0.1, 2.0, size=n)
    active = rng.random(n) < active_frac
    if active_frac > 0 and not np.any(active):
        active[0] = True
    if active_frac < 1 and np.all(active):
        active[-1] = False
    x_true[active] = 0.0
    dual = np.where(active, rng.uniform(0.1, 1.5, size=n), 0.0)
    b = a @ x_true - dual
    return a * scale, b * scale, x_true


def _kkt_residual(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
    g = a @ x - b
    scale = max(float(np.linalg.norm(b, ord=np.inf)),
                float(np.linalg.norm(a @ x, ord=np.inf)),
                1.0)
    min_x = float(np.min(x))
    dual_viol = float(max(0.0, -np.min(g)) / scale)
    comp = float(np.max(np.abs(x * g)) / (scale * max(float(np.max(np.abs(x))), 1.0)))
    return min_x, dual_viol, comp


# ===========================================================================
# 1. Polar factor: n x n Gram fast path & automatic 2n x 2n dilation fallback
# ===========================================================================


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_polar_gram_fast_path_parity_and_skips_dilation(dtype):
    """Well-conditioned, padded, zero, and extreme-scale matrices take the n x n Gram path."""
    from distrib_la import polar

    rng = np.random.default_rng(202601)
    n = 12
    cases: list[tuple[str, np.ndarray, float]] = [
        ("bloch_link", _make_matrix_with_sv(rng, np.linspace(0.99, 0.52, n), dtype), 1e-10),
        ("cond_50", _make_matrix_with_sv(rng, np.geomspace(1.0, 1.0 / 50.0, n), dtype), 1e-10),
        ("cond_95", _make_matrix_with_sv(rng, np.geomspace(1.0, 1.0 / 95.0, n), dtype), 1e-10),
        ("degenerate", _make_matrix_with_sv(rng, np.repeat([2.0, 1.0, 0.5], n // 3), dtype), 1e-10),
        ("unitary", _rand_unitary(rng, n, dtype), 1e-10),
        ("zero_matrix", np.zeros((n, n), dtype=dtype), 1e-10),
        ("scale_1e-200", 1e-200 * _make_matrix_with_sv(rng, np.linspace(1.0, 0.2, n), dtype), 1e-10),
        ("scale_1e+200", 1e+200 * _make_matrix_with_sv(rng, np.linspace(1.0, 0.2, n), dtype), 1e-10),
    ]
    # Zero-padded trailing rows/columns (as in parallel_transport / bsemat_export)
    a_blk = _make_matrix_with_sv(rng, np.linspace(0.98, 0.45, 7), dtype)
    a_pad = np.zeros((n, n), dtype=dtype)
    a_pad[:7, :7] = a_blk
    cases.append(("zero_padded_rcond1e-10", a_pad, 1e-10))
    cases.append(("zero_padded_rcond_default", a_pad, n * float(np.finfo(np.float64).eps)))
    cases.append(("zero_padded_rcond0", a_pad, 0.0))
    # Dense rank-deficient with active kappa <= 10 and explicit rcond=1e-10
    sv_rd = np.concatenate([np.linspace(1.0, 0.2, 8), np.zeros(n - 8)])
    cases.append(("dense_rank_def", _make_matrix_with_sv(rng, sv_rd, dtype), 1e-10))

    for label, a_np, rcond in cases:
        seen_sizes: list[int] = []

        def _spy_eigh(m):
            sz = int(m.shape[-1])
            jax.debug.callback(lambda _sz=sz: seen_sizes.append(_sz))
            return jnp.linalg.eigh(m)

        a_j = jnp.asarray(a_np)
        link_got, s_got = jax.jit(lambda x: polar._polar_from_matrix(x, _spy_eigh, rcond))(a_j)
        jax.effects_barrier()
        assert seen_sizes == [n], f"{label} ({dtype}): expected single runtime n={n} Gram eigh, got {seen_sizes}"

        # Independent exact reference via NumPy SVD (handles extreme scales without underflow)
        link_ref, s_ref = polar._polar_from_dilation(a_j, jnp.linalg.eigh, rcond)
        if label in ("scale_1e-200", "scale_1e+200"):
            sc = float(np.max(np.abs(a_np)))
            u_np, s_np, vh_np = np.linalg.svd(a_np / sc)
            l_ref_np = u_np @ vh_np
            s_ref_np = s_np * sc
        else:
            l_ref_np = np.asarray(link_ref)
            s_ref_np = np.asarray(s_ref)

        np.testing.assert_allclose(np.asarray(link_got), l_ref_np, rtol=1e-12, atol=1e-12, err_msg=label)
        s_atol = 1e-12 * max(float(np.max(s_ref_np)), 1.0)
        np.testing.assert_allclose(np.asarray(s_got), s_ref_np, rtol=1e-12, atol=s_atol, err_msg=label)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_polar_gram_automatic_fallback_on_ill_conditioned_and_adversarial(dtype):
    """Ill-conditioned, tiny-active-mode, knife-edge, corrupted-eigh, and non-finite inputs fall back."""
    from distrib_la import polar

    rng = np.random.default_rng(202602)
    n = 10
    fallback_cases: list[tuple[str, np.ndarray, float]] = [
        ("cond_1e3", _make_matrix_with_sv(rng, np.geomspace(1.0, 1e-3, n), dtype), 1e-12),
        ("cond_1e6", _make_matrix_with_sv(rng, np.geomspace(1.0, 1e-6, n), dtype), 1e-12),
        ("cond_1e10", _make_matrix_with_sv(rng, np.geomspace(1.0, 1e-10, n), dtype), 1e-14),
        # Adversarial: tiny active mode sigma_min=1e-9 > rcond=1e-10 whose square 1e-18 < eps
        (
            "tiny_active_1e-9",
            _make_matrix_with_sv(rng, np.concatenate([np.linspace(1.0, 0.5, n - 1), [1e-9]]), dtype),
            1e-10,
        ),
        # Knife-edge singular value sitting within 1e-12 of rcond=0.2
        (
            "knife_edge_rcond",
            _make_matrix_with_sv(rng, np.concatenate([np.linspace(1.0, 0.5, n - 1), [0.2 * (1.0 + 1e-12)]]), dtype),
            0.2,
        ),
        # Extreme tiny normal scale below _GRAM_MIN_SCALE (1e-290), above subnormal FTZ
        (
            "tiny_scale_below_guard",
            1e-300 * _make_matrix_with_sv(rng, np.linspace(1.0, 0.5, n), dtype),
            1e-10,
        ),
    ]

    for label, a_np, rcond in fallback_cases:
        seen_sizes: list[int] = []

        def _spy_eigh(m):
            sz = int(m.shape[-1])
            jax.debug.callback(lambda _sz=sz: seen_sizes.append(_sz))
            return jnp.linalg.eigh(m)

        a_j = jnp.asarray(a_np)
        link_got, s_got = jax.jit(lambda x: polar._polar_from_matrix(x, _spy_eigh, rcond))(a_j)
        jax.effects_barrier()
        assert seen_sizes == [n, 2 * n], (
            f"{label} ({dtype}): expected runtime Gram attempt [n] + dilation fallback [2n], got {seen_sizes}"
        )
        link_ref, s_ref = polar._polar_from_dilation(a_j, jnp.linalg.eigh, rcond)
        np.testing.assert_allclose(np.asarray(link_got), np.asarray(link_ref), rtol=1e-12, atol=1e-12, err_msg=label)
        np.testing.assert_allclose(np.asarray(s_got), np.asarray(s_ref), rtol=1e-12, atol=1e-12, err_msg=label)

    # Corrupted n x n eigh eigenvectors must fail certification and trigger 2n x 2n fallback.
    a_good = _make_matrix_with_sv(rng, np.linspace(1.0, 0.5, n), dtype)
    corrupt_calls: list[int] = []

    def _corrupt_small_eigh(m):
        sz = int(m.shape[-1])
        jax.debug.callback(lambda _sz=sz: corrupt_calls.append(_sz))
        w, v = jnp.linalg.eigh(m)
        if sz == n:
            v = v.at[:, 0].set(v[:, 0] + 1e-3 * v[:, 1])
        return w, v

    link_c, s_c = jax.jit(lambda x: polar._polar_from_matrix(x, _corrupt_small_eigh, 1e-10))(jnp.asarray(a_good))
    jax.effects_barrier()
    assert corrupt_calls == [n, 2 * n]
    link_ref, s_ref = polar._polar_from_dilation(jnp.asarray(a_good), jnp.linalg.eigh, 1e-10)
    np.testing.assert_allclose(np.asarray(link_c), np.asarray(link_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(s_c), np.asarray(s_ref), rtol=1e-12, atol=1e-12)

    # Non-finite input must fail Gram check and propagate dilation fallback cleanly.
    a_nan = a_good.copy()
    a_nan[0, 0] = np.nan
    nan_calls: list[int] = []

    def _spy_nan_eigh(m):
        sz = int(m.shape[-1])
        jax.debug.callback(lambda _sz=sz: nan_calls.append(_sz))
        return jnp.linalg.eigh(m)

    link_n, s_n = jax.jit(lambda x: polar._polar_from_matrix(x, _spy_nan_eigh, 1e-10))(jnp.asarray(a_nan))
    jax.effects_barrier()
    assert nan_calls == [n, 2 * n]
    assert not np.all(np.isfinite(np.asarray(link_n))) or not np.all(np.isfinite(np.asarray(s_n)))


def test_polar_plan_single_batched_batch_reshard_and_checked_eager_dispatch(mesh2x2):
    """PolarPlan single, batched, batch_reshard (incl. ragged), JIT, and checked eager Gram->dilation."""
    import distrib_la
    from common.collectives import device_put_process_local, gather_to_host
    from distrib_la import polar

    rng = np.random.default_rng(202603)
    n = 8
    face2 = NamedSharding(mesh2x2, P("x", "y"))
    face3 = NamedSharding(mesh2x2, P(None, "x", "y"))

    # 1. Single-matrix PolarPlan (eager and inside jax.jit) on both well- and ill-conditioned A.
    p_native = distrib_la.plan_polar_factor(mesh2x2, n=n, backend="native", rcond=1e-10)
    for sv in (np.linspace(1.0, 0.4, n), np.geomspace(1.0, 1e-7, n)):
        a_np = _make_matrix_with_sv(rng, sv, np.complex128)
        a_sh = device_put_process_local(a_np, face2)
        l_eag, s_eag = p_native(a_sh)
        l_jit, s_jit = jax.jit(p_native)(a_sh)
        l_dil, s_dil = polar._polar_from_dilation(jnp.asarray(a_np), jnp.linalg.eigh, 1e-10)
        u_ref, s_ref, vh_ref = np.linalg.svd(a_np)
        l_svd = u_ref @ vh_ref
        kappa = float(sv[0] / sv[-1])
        svd_tol = max(1e-12, 100.0 * kappa * float(np.finfo(np.float64).eps))
        for l_out, s_out in ((l_eag, s_eag), (l_jit, s_jit)):
            # Exact < 1e-12 parity against dilation polar reference (and O(eps*kappa) vs SVD)
            np.testing.assert_allclose(np.asarray(gather_to_host(l_out)), np.asarray(l_dil), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(np.asarray(s_out), np.asarray(s_dil), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(np.asarray(gather_to_host(l_out)), l_svd, rtol=svd_tol, atol=svd_tol)
            np.testing.assert_allclose(np.asarray(s_out), s_ref, rtol=1e-12, atol=1e-12)

    # 2. Batched PolarPlan: ROUTE_BATCH_RESHARD (ragged B=5 with synthetic zero slots!) and auto.
    p_br = distrib_la.plan_polar_factor(
        mesh2x2, n=n, backend="native", rcond=1e-10, batched_route=distrib_la.ROUTE_BATCH_RESHARD,
    )
    p_auto = distrib_la.plan_polar_factor(
        mesh2x2, n=n, backend="native", rcond=1e-10, batched_route="auto",
    )
    # Mix well-conditioned, zero-padded, and ill-conditioned matrices in a ragged B=5 stack.
    stack_np = np.stack([
        _make_matrix_with_sv(rng, np.linspace(1.0, 0.5, n), np.complex128),
        _make_matrix_with_sv(rng, np.linspace(0.95, 0.6, n), np.complex128),
        np.pad(_make_matrix_with_sv(rng, np.linspace(1.0, 0.7, 5), np.complex128), ((0, 3), (0, 3))),
        _make_matrix_with_sv(rng, np.geomspace(1.0, 1e-6, n), np.complex128),
        _make_matrix_with_sv(rng, np.linspace(1.0, 0.3, n), np.complex128),
    ], axis=0)
    stack_sh = device_put_process_local(stack_np, face3)
    for p_use in (p_br, p_auto):
        l_b, s_b = p_use.batched(stack_sh)
        l_h = np.asarray(gather_to_host(l_b))
        s_h = np.asarray(s_b)
        for q in range(stack_np.shape[0]):
            l_dil_q, s_dil_q = polar._polar_from_dilation(jnp.asarray(stack_np[q]), jnp.linalg.eigh, 1e-10)
            np.testing.assert_allclose(l_h[q], np.asarray(l_dil_q), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(s_h[q], np.asarray(s_dil_q), rtol=1e-12, atol=1e-12)

    # 3. Checked-plan eager 2-phase dispatch (PolarPlan.__call__ & PolarPlan.batched):
    #    well-conditioned runs ONLY n x n; ill-conditioned runs n x n then falls back to 2n x 2n.
    called_sizes: list[int] = []

    class _FakeCheckedEigh:
        backend = "fake_checked"
        batched_route = "scan"
        is_native = False
        budget_bytes = None

        def _is_checked(self):
            return True

        def __call__(self, m):
            called_sizes.append(int(m.shape[-1]))
            return jnp.linalg.eigh(m)

        def batched(self, m):
            called_sizes.append(int(m.shape[-1]))
            return jnp.linalg.eigh(m)

    fake_plan = polar.PolarPlan(
        mesh=mesh2x2,
        n=n,
        requested="distributed",
        rcond=1e-10,
        eigh_plan=_FakeCheckedEigh(),
        in_sharding=face2,
        singular_value_sharding=NamedSharding(mesh2x2, P()),
    )
    a_well = _make_matrix_with_sv(rng, np.linspace(1.0, 0.5, n), np.complex128)
    a_ill = _make_matrix_with_sv(rng, np.geomspace(1.0, 1e-6, n), np.complex128)

    called_sizes.clear()
    l_w, s_w = fake_plan(device_put_process_local(a_well, face2))
    assert called_sizes == [n], f"checked single well-conditioned should only trace/run n={n}, got {called_sizes}"
    u_w, sv_w, vh_w = np.linalg.svd(a_well)
    np.testing.assert_allclose(np.asarray(gather_to_host(l_w)), u_w @ vh_w, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(s_w), sv_w, rtol=1e-12, atol=1e-12)

    called_sizes.clear()
    l_i, s_i = fake_plan(device_put_process_local(a_ill, face2))
    assert called_sizes == [2 * n], (
        f"checked single ill-conditioned should reuse cached n={n} exec and compile 2n={2 * n} fallback, "
        f"got {called_sizes}"
    )
    l_i_dil, s_i_dil = polar._polar_from_dilation(jnp.asarray(a_ill), jnp.linalg.eigh, 1e-10)
    np.testing.assert_allclose(np.asarray(gather_to_host(l_i)), np.asarray(l_i_dil), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(s_i), np.asarray(s_i_dil), rtol=1e-12, atol=1e-12)

    # Same check on PolarPlan.batched
    b_well = np.stack([a_well, _rand_unitary(rng, n, np.complex128)], axis=0)
    b_ill = np.stack([a_well, a_ill], axis=0)
    called_sizes.clear()
    lb_w, sb_w = fake_plan.batched(device_put_process_local(b_well, face3))
    assert called_sizes == [n]
    np.testing.assert_allclose(np.asarray(gather_to_host(lb_w))[0], u_w @ vh_w, rtol=1e-12, atol=1e-12)
    called_sizes.clear()
    lb_i, sb_i = fake_plan.batched(device_put_process_local(b_ill, face3))
    assert called_sizes == [2 * n]
    np.testing.assert_allclose(np.asarray(gather_to_host(lb_i))[1], np.asarray(l_i_dil), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(sb_i)[1], np.asarray(s_i_dil), rtol=1e-12, atol=1e-12)


# ===========================================================================
# 2. Non-negative quadratic: Cholesky-first active-set solve + LU fallback
# ===========================================================================


def test_nonnegative_solve_spd_local_cholesky_and_lu_fallback(monkeypatch):
    """_solve_spd_local skips LU on SPD systems and falls back seamlessly on non-PD inputs."""
    import distrib_la.nonnegative as nonnegative

    rng = np.random.default_rng(202604)
    lu_calls: list[int] = []
    orig_solve = nonnegative.solve_local

    def _spy_solve(a, b):
        jax.debug.callback(lambda: lu_calls.append(1))
        return orig_solve(a, b)

    monkeypatch.setattr(nonnegative, "solve_local", _spy_solve)
    run_spd = jax.jit(nonnegative._solve_spd_local)

    # 1. Well-conditioned & ill-conditioned unit-diagonal SPD systems -> Cholesky only (0 LU calls).
    for cond in (5.0, 1e3, 1e8):
        n = 16
        q = _rand_unitary(rng, n, np.float64)
        a = (q * np.geomspace(1.0, 1.0 / cond, n)[None, :]) @ q.T
        a = 0.5 * (a + a.T)
        d = np.sqrt(np.diag(a))
        h = a / d[:, None] / d[None, :]
        rhs = rng.standard_normal(n)
        lu_calls.clear()
        got = np.asarray(run_spd(jnp.asarray(h), jnp.asarray(rhs)))
        jax.effects_barrier()
        assert len(lu_calls) == 0, f"cond={cond}: expected Cholesky path with 0 runtime LU calls, got {len(lu_calls)}"
        ref = np.linalg.solve(h, rhs)
        rel_err = np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1.0)
        bwd_res = np.linalg.norm(h @ got - rhs) / (np.linalg.norm(h) * np.linalg.norm(got) + np.linalg.norm(rhs))
        assert bwd_res < 1e-13, (cond, bwd_res)
        fwd_tol = 1e-12 if cond <= 1e3 else 100.0 * float(np.finfo(np.float64).eps) * cond
        assert rel_err < fwd_tol, (cond, rel_err, fwd_tol)

    # 2. Invertible symmetric indefinite system -> Cholesky returns NaN -> automatic LU fallback.
    n = 8
    q = _rand_unitary(rng, n, np.float64)
    a_indef = (q * np.array([2.0, 1.5, 1.0, 0.8, -0.5, -1.0, -1.5, -2.0])[None, :]) @ q.T
    a_indef = 0.5 * (a_indef + a_indef.T)
    rhs_indef = rng.standard_normal(n)
    lu_calls.clear()
    got_indef = np.asarray(run_spd(jnp.asarray(a_indef), jnp.asarray(rhs_indef)))
    jax.effects_barrier()
    assert len(lu_calls) == 1, f"indefinite system must fall back to solve_local once, got {len(lu_calls)}"
    np.testing.assert_allclose(got_indef, np.linalg.solve(a_indef, rhs_indef), rtol=1e-12, atol=1e-12)

    # 3. Rank-deficient / singular system -> Cholesky fails -> LU fallback -> non-finite.
    a_sing = np.ones((4, 4), dtype=np.float64)
    lu_calls.clear()
    got_sing = np.asarray(run_spd(jnp.asarray(a_sing), jnp.ones(4)))
    jax.effects_barrier()
    assert len(lu_calls) == 1
    assert not np.all(np.isfinite(got_sing))


def test_nonnegative_quadratic_local_and_native2d_cholesky_parity_and_hlo(mesh2x2, monkeypatch):
    """Both _local_fused and native2d _dist_fused match LU < 1e-12 and lower Cholesky inside while."""
    import distrib_la
    import distrib_la.nonnegative as nonnegative
    from common.collectives import device_put_process_local, gather_to_host

    orig_plan = distrib_la.plan

    def _pick_native2d(op, mesh, **kw):
        ck = dict(kw)
        if ck.get("backend") == "distributed":
            ck["backend"] = "native2d"
        return orig_plan(op, mesh, **ck)

    monkeypatch.setattr(distrib_la, "plan", _pick_native2d)
    monkeypatch.setattr(nonnegative, "plan", _pick_native2d)

    face = NamedSharding(mesh2x2, P("x", "y"))
    rows = NamedSharding(mesh2x2, P("x"))
    rep = NamedSharding(mesh2x2, P())

    # Test both small (n=13 -> _local_fused) and large (n=68 > _LOCAL_FUSED_MAX_N -> native2d _dist_fused).
    for n_log, force_dist in ((13, False), (13, True), (68, True)):
        if force_dist:
            monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
        else:
            monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
        p_lcm = math.lcm(int(mesh2x2.shape["x"]), int(mesh2x2.shape["y"]))
        n_pad = math.ceil(n_log / p_lcm) * p_lcm
        a_np, b_np, x_true = _make_planted_kkt(n_log, seed=800 + n_log, active_frac=0.55, cond=1e3)
        ap = np.pad(a_np, ((0, n_pad - n_log), (0, n_pad - n_log)))
        bp = np.pad(b_np, (0, n_pad - n_log))
        x_dev = nonnegative.solve_nonnegative_quadratic(
            device_put_process_local(ap, face),
            device_put_process_local(bp, rows),
            mesh=mesh2x2,
            n_logical=n_log,
        )
        x_h = np.asarray(gather_to_host(x_dev))
        assert np.all(x_h[n_log:] == 0.0)
        np.testing.assert_allclose(x_h[:n_log], x_true, rtol=1e-11, atol=1e-12)
        min_x, dual_v, comp = _kkt_residual(a_np, b_np, x_h[:n_log])
        assert min_x >= 0.0 and dual_v < 1e-12 and comp < 1e-12

    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)

    # Confirm singular refusal still triggers cleanly on native2d after Cholesky->LU fallback.
    monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
    with pytest.raises(RuntimeError, match="KKT residual check"):
        nonnegative.solve_nonnegative_quadratic(
            device_put_process_local(np.ones((4, 4), dtype=np.float64), face),
            device_put_process_local(np.ones(4, dtype=np.float64), rows),
            mesh=mesh2x2,
            n_logical=4,
        )
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)

    # Inspect lowered HLO on both local_fused and native2d: must contain cholesky + while, 0 callbacks.
    n_hlo = 12
    a_id = device_put_process_local(np.eye(n_hlo, dtype=np.float64), face)
    b_one = device_put_process_local(np.ones(n_hlo, dtype=np.float64), rows)
    maxit = device_put_process_local(np.int32(40), rep)
    lin_n2d = orig_plan("solve_lu", mesh2x2, backend="native2d", n=n_hlo, batched_route="auto")
    for fn in (
        nonnegative._fused_program(mesh2x2, n_hlo, n_hlo, None, False, use_local=True),
        nonnegative._fused_program(mesh2x2, n_hlo, n_hlo, lin_n2d, False, use_local=False),
    ):
        hlo = fn.lower(a_id, b_one, maxit).as_text().lower()
        assert ("cholesky" in hlo) or ("potrf" in hlo)
        assert "while" in hlo
        assert "debug_callback" not in hlo and "python_cpu_callback" not in hlo


# ===========================================================================
# 3. w_dyson: HPD Cholesky fast path + LU fallback & HBM-neutral V reuse
# ===========================================================================


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_w_dyson_solve_local_hpd_or_lu_exact_parity_and_branches(dtype, monkeypatch):
    """solve_local_hpd_or_lu uses Cholesky on HPD A, skips Cholesky on non-Hermitian, falls back on indef."""
    import distrib_la
    from gw import w_dyson

    rng = np.random.default_rng(202605)
    n = 12
    chol_calls: list[int] = []
    lu_calls: list[int] = []
    orig_chol = jax.lax.linalg.cholesky
    orig_solve = distrib_la.solve_local

    def _spy_chol(x, **kwargs):
        jax.debug.callback(lambda: chol_calls.append(1))
        return orig_chol(x, **kwargs)

    def _spy_lu(a, b):
        jax.debug.callback(lambda: lu_calls.append(1))
        return orig_solve(a, b)

    monkeypatch.setattr(jax.lax.linalg, "cholesky", _spy_chol)
    monkeypatch.setattr(distrib_la, "solve_local", _spy_lu)
    run_hpd_or_lu = jax.jit(w_dyson.solve_local_hpd_or_lu)

    # 1. Static / imaginary-axis symmetric Dyson operator: A = I - pref * H @ chi0(iw) @ H >= I (HPD).
    #    pref > 0, H >= 0 (ill-conditioned cond(V) = 1e8), chi0(iw) <= 0 Hermitian NSD.
    u_v = _rand_unitary(rng, n, dtype)
    v_eigs = np.geomspace(1e4, 1e-4, n)
    h_mat = (u_v * np.sqrt(v_eigs)[None, :]) @ u_v.conj().T
    h_mat = 0.5 * (h_mat + h_mat.conj().T)
    m_c = rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if dtype is np.complex128 else 0.0)
    chi_iw = -0.2 * (m_c @ m_c.conj().T) / float(n)
    chi_iw = 0.5 * (chi_iw + chi_iw.conj().T)
    pref = 0.5  # strictly positive, matching _w_solve_pref_scalar(meta)
    x_hpd = pref * (h_mat @ chi_iw @ h_mat)
    a_hpd = np.eye(n, dtype=dtype) - x_hpd

    chol_calls.clear()
    lu_calls.clear()
    y_got = np.asarray(run_hpd_or_lu(jnp.asarray(a_hpd), jnp.asarray(x_hpd)))
    jax.effects_barrier()
    assert len(chol_calls) == 1 and len(lu_calls) == 0, (
        f"HPD must execute Cholesky only: chol={len(chol_calls)}, lu={len(lu_calls)}"
    )
    y_ref = np.linalg.solve(a_hpd, x_hpd)
    np.testing.assert_allclose(y_got, y_ref, rtol=1e-12, atol=1e-12)

    # Also test batched 3D HPD inside jax.jit
    a_batch = np.stack([a_hpd, np.eye(n, dtype=dtype)], axis=0)
    x_batch = np.stack([x_hpd, np.zeros((n, n), dtype=dtype)], axis=0)
    chol_calls.clear()
    lu_calls.clear()
    y_b = np.asarray(run_hpd_or_lu(jnp.asarray(a_batch), jnp.asarray(x_batch)))
    jax.effects_barrier()
    assert len(chol_calls) == 1 and len(lu_calls) == 0
    np.testing.assert_allclose(y_b[0], y_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y_b[1], np.zeros((n, n), dtype=dtype), atol=1e-14)

    # 2. Non-Hermitian real-axis / complex-frequency operator -> skips Cholesky completely!
    chi_real_axis = 0.1 * (rng.standard_normal((n, n)) + (1j * rng.standard_normal((n, n)) if dtype is np.complex128 else 0.0))
    # Force strong non-Hermiticity for both real and complex dtypes
    chi_real_axis = chi_real_axis + 0.3 * np.triu(np.ones((n, n), dtype=dtype), 1)
    x_nh = pref * (h_mat @ chi_real_axis @ h_mat)
    a_nh = np.eye(n, dtype=dtype) - x_nh
    chol_calls.clear()
    lu_calls.clear()
    y_nh = np.asarray(run_hpd_or_lu(jnp.asarray(a_nh), jnp.asarray(x_nh)))
    jax.effects_barrier()
    assert len(chol_calls) == 0 and len(lu_calls) == 1, (
        f"non-Hermitian must skip Cholesky: chol={len(chol_calls)}, lu={len(lu_calls)}"
    )
    np.testing.assert_allclose(y_nh, np.linalg.solve(a_nh, x_nh), rtol=1e-12, atol=1e-12)

    # 3. Subtle anti-Hermitian perturbation (1e-12 * ||A||) must NOT be silently symmetrized away!
    anti = rng.standard_normal((n, n))
    anti = 0.5 * (anti - anti.T)
    a_near_h = a_hpd + 1e-12 * np.max(np.abs(a_hpd)) * anti.astype(dtype)
    chol_calls.clear()
    lu_calls.clear()
    y_near = np.asarray(run_hpd_or_lu(jnp.asarray(a_near_h), jnp.asarray(x_hpd)))
    jax.effects_barrier()
    assert len(chol_calls) == 0 and len(lu_calls) == 1
    np.testing.assert_allclose(y_near, np.linalg.solve(a_near_h, x_hpd), rtol=1e-12, atol=1e-12)

    # 4. Hermitian INDEFINITE operator (e.g. above plasma pole at eta=0) -> Cholesky fails -> LU fallback!
    q_i = _rand_unitary(rng, n, dtype)
    a_indef = (q_i * np.linspace(-2.0, 3.0, n)[None, :]) @ q_i.conj().T
    a_indef = 0.5 * (a_indef + a_indef.conj().T)
    rhs_i = rng.standard_normal((n, n)).astype(dtype)
    chol_calls.clear()
    lu_calls.clear()
    y_indef = np.asarray(run_hpd_or_lu(jnp.asarray(a_indef), jnp.asarray(rhs_i)))
    jax.effects_barrier()
    assert len(chol_calls) == 1 and len(lu_calls) == 1, (
        f"indefinite Hermitian must try Cholesky then LU: chol={len(chol_calls)}, lu={len(lu_calls)}"
    )
    np.testing.assert_allclose(y_indef, np.linalg.solve(a_indef, rhs_i), rtol=1e-12, atol=1e-12)


def test_w_dyson_v_reuse_and_batched_hpd_vs_nonherm_sweep_parity(mesh2x2, monkeypatch):
    """Precomputed V reuse skips H @ H at <= 3M HBM, and batched sweep matches 1-q on HPD & non-Hermitian."""
    from common import collectives
    from gw import w_dyson
    from gw.v_source import VSource

    rng = np.random.default_rng(202606)
    nq, n = 5, 8  # ragged nq=5 on P=4 tests zero-padded tail slots too
    face = NamedSharding(mesh2x2, P(None, "x", "y"))

    v_np = np.empty((nq, n, n), dtype=np.complex128)
    h_np = np.empty((nq, n, n), dtype=np.complex128)
    chi_hpd_np = np.empty((nq, n, n), dtype=np.complex128)
    chi_nh_np = np.empty((nq, n, n), dtype=np.complex128)
    dchi_np = np.empty((nq, n, n), dtype=np.complex128)
    for q in range(nq):
        u = _rand_unitary(rng, n, np.complex128)
        ev = np.geomspace(4.0, 0.05, n)
        v_np[q] = (u * ev[None, :]) @ u.conj().T
        v_np[q] = 0.5 * (v_np[q] + v_np[q].conj().T)
        h_np[q] = (u * np.sqrt(ev)[None, :]) @ u.conj().T
        h_np[q] = 0.5 * (h_np[q] + h_np[q].conj().T)
        m = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        c_h = -0.15 * (m @ m.conj().T) / float(n)
        chi_hpd_np[q] = 0.5 * (c_h + c_h.conj().T)
        chi_nh_np[q] = 0.08 * (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        dchi_np[q] = 0.05 * (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
    pref = 0.75

    # 1. dyson_sym_pair(..., v=V) reduces matmul count from 7 to 6 with exact parity.
    mm_count = 0

    def _count_mm(a, b):
        nonlocal mm_count
        mm_count += 1
        return a @ b

    mm_count = 0
    wc0, dwc0 = w_dyson.dyson_sym_pair(
        jnp.asarray(h_np[0]), jnp.asarray(chi_hpd_np[0]), jnp.asarray(dchi_np[0]),
        n=n, pref=pref, mm=_count_mm, solve=w_dyson.solve_local_hpd_or_lu,
    )
    assert mm_count == 7
    mm_count = 0
    wc1, dwc1 = w_dyson.dyson_sym_pair(
        jnp.asarray(h_np[0]), jnp.asarray(chi_hpd_np[0]), jnp.asarray(dchi_np[0]),
        n=n, pref=pref, mm=_count_mm, solve=w_dyson.solve_local_hpd_or_lu,
        v=jnp.asarray(v_np[0]),
    )
    assert mm_count == 6
    np.testing.assert_allclose(np.asarray(wc1), np.asarray(wc0), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(dwc1), np.asarray(dwc0), rtol=1e-13, atol=1e-13)

    # 2. dyson_sym_1q_donated(..., v_1q_fn=..., consume_h=True) & dyson_sym_slope_1q(..., v_1q=...):
    #    skips _sym_dyson_add_hh_1q_program, deletes h_1q BEFORE loading v_1q_fn (HBM-neutral <= 3M),
    #    and matches default H @ H path to < 1e-12.
    h_q0_ref = collectives.device_put_process_local(h_np[0:1], face)
    chi_q0_ref = collectives.device_put_process_local(chi_nh_np[0:1], face)
    dchi_q0_ref = collectives.device_put_process_local(dchi_np[0:1], face)
    wc_def, dwc_def = w_dyson.dyson_sym_1q_donated(
        h_q0_ref, chi_q0_ref, n=n, pref=pref, mesh_xy=mesh2x2,
        dchi_1q=dchi_q0_ref, backend="off", consume_h=False,
    )

    h_q0 = collectives.device_put_process_local(h_np[0:1], face)
    chi_q0 = collectives.device_put_process_local(chi_nh_np[0:1], face)
    dchi_q0 = collectives.device_put_process_local(dchi_np[0:1], face)
    h_deleted_before_v = []

    def _forbid_add_hh(*args, **kwargs):
        raise AssertionError("_sym_dyson_add_hh_1q_program should not be called when v_1q / v_1q_fn is supplied")

    def _load_v_lazy():
        h_deleted_before_v.append(bool(h_q0.is_deleted()))
        return collectives.device_put_process_local(v_np[0:1], face)

    with monkeypatch.context() as mp:
        mp.setattr(w_dyson, "_sym_dyson_add_hh_1q_program", _forbid_add_hh)
        wc_v, dwc_v = w_dyson.dyson_sym_1q_donated(
            h_q0, chi_q0, n=n, pref=pref, mesh_xy=mesh2x2,
            dchi_1q=dchi_q0, v_1q_fn=_load_v_lazy, backend="off", consume_h=True,
        )
        assert h_deleted_before_v == [True], "h_1q must be released BEFORE lazy v_1q_fn loads V (HBM <= 3M)"
        np.testing.assert_allclose(np.asarray(wc_v), np.asarray(wc_def), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(dwc_v), np.asarray(dwc_def), rtol=1e-12, atol=1e-12)

        # dyson_sym_slope_1q with precomputed v_1q (even with h_1q=None)
        v_q0 = collectives.device_put_process_local(v_np[0:1], face)
        dchi_q0_s = collectives.device_put_process_local(dchi_np[0:1], face)
        dwc_sl = w_dyson.dyson_sym_slope_1q(
            None, wc_v, dchi_q0_s, n=n, pref=pref, mesh_xy=mesh2x2,
            v_1q=v_q0, donate_v=True,
        )
        np.testing.assert_allclose(np.asarray(dwc_sl), np.asarray(dwc_def), rtol=1e-12, atol=1e-12)

    # 3. dyson_sym_sweep_1q batched (_fused_batch_sym_dyson_program with solve_local_hpd_or_lu)
    #    matches 1-q reference to < 1e-12 on BOTH HPD (imaginary-axis) and non-Hermitian (real-axis)!
    h_spill = collectives.spill_to_q_host(collectives.device_put_process_local(h_np, face), delete=True)
    try:
        for kind, chi_arr in (("hpd_imag", chi_hpd_np), ("nonherm_real", chi_nh_np)):
            wc_bat, dwc_bat = w_dyson.dyson_sym_sweep_1q(
                VSource.of(h_spill),
                chi_1q_fn=lambda pos, _q, c=chi_arr: collectives.device_put_process_local(c[pos:pos + 1], face),
                dchi_1q_fn=lambda pos, _q: collectives.device_put_process_local(dchi_np[pos:pos + 1], face),
                q_indices=range(nq), n=n, pref=pref, mesh_xy=mesh2x2, backend="off", room=1 << 30,
            )
            wc_1q, dwc_1q = w_dyson.dyson_sym_sweep_1q(
                VSource.of(h_spill),
                chi_1q_fn=lambda pos, _q, c=chi_arr: collectives.device_put_process_local(c[pos:pos + 1], face),
                dchi_1q_fn=lambda pos, _q: collectives.device_put_process_local(dchi_np[pos:pos + 1], face),
                q_indices=range(nq), n=n, pref=pref, mesh_xy=mesh2x2, backend="off", room=1,
            )
            np.testing.assert_allclose(np.asarray(wc_bat), np.asarray(wc_1q), rtol=1e-12, atol=1e-12, err_msg=kind)
            np.testing.assert_allclose(np.asarray(dwc_bat), np.asarray(dwc_1q), rtol=1e-12, atol=1e-12, err_msg=kind)
            collectives.release_host_spill(wc_bat)
            collectives.release_host_spill(dwc_bat)
            collectives.release_host_spill(wc_1q)
            collectives.release_host_spill(dwc_1q)
    finally:
        collectives.release_host_spill(h_spill)


def test_audit_p0_p1_polar_and_dyson_regressions(mesh2x2):
    """Regression tests for Wave 2 adversarial audit P0/P1 fixes (polar s_col/mode_zero, Dyson scale & donate_v=False)."""
    from common import collectives
    from distrib_la import polar
    from gw import w_dyson

    rng = np.random.default_rng(20261218)

    # 1. Polar P0-4a: active mode < sqrt(tiny) (~1e-170) must NOT underflow s_col to 0 and drop rank.
    a_tiny = np.diag([1.0, 1e-170, 1.0, 1.0]).astype(np.complex128)
    l_t, s_t = polar._polar_from_matrix(jnp.asarray(a_tiny), jnp.linalg.eigh, 0.0)
    np.testing.assert_allclose(np.asarray(l_t), np.eye(4, dtype=np.complex128), atol=1e-12)
    np.testing.assert_allclose(np.asarray(s_t), np.array([1.0, 1.0, 1.0, 1e-170]), rtol=1e-12, atol=0.0)

    # 2. Polar P0-4b: nonzero deflated mode near sqrt(eps) with moderate rcond=0.1 must fall back to dilation (<1e-12).
    a_def = _make_matrix_with_sv(rng, np.array([1.0, 1e-7, 0.0, 0.0]), np.complex128)
    l_d, s_d = polar._polar_from_matrix(jnp.asarray(a_def), jnp.linalg.eigh, 0.1)
    l_ref, s_ref = polar._polar_from_dilation(jnp.asarray(a_def), jnp.linalg.eigh, 0.1)
    np.testing.assert_allclose(np.asarray(l_d), np.asarray(l_ref), atol=1e-12)
    np.testing.assert_allclose(np.asarray(s_d), np.asarray(s_ref), rtol=1e-12, atol=1e-13)

    # 3. Dyson P1-1: tiny non-Hermitian matrix (1e-14) must NOT silently symmetrize; tiny HPD (1e-22) solves cleanly.
    n = 8
    skew = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    skew = skew - skew.conj().T
    a_nh = (1e-14 * (np.eye(n) + 0.5 * skew)).astype(np.complex128)
    rhs = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(np.complex128)
    x_nh = np.asarray(w_dyson.solve_local_hpd_or_lu(jnp.asarray(a_nh), jnp.asarray(rhs)))
    np.testing.assert_allclose(x_nh, np.linalg.solve(a_nh, rhs), rtol=1e-11, atol=1e-11)

    m_spd = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    a_small_hpd = (1e-22 * (m_spd.conj().T @ m_spd + np.eye(n))).astype(np.complex128)
    x_hpd = np.asarray(w_dyson.solve_local_hpd_or_lu(jnp.asarray(a_small_hpd), jnp.asarray(rhs)))
    np.testing.assert_allclose(x_hpd, np.linalg.solve(a_small_hpd, rhs), rtol=1e-11, atol=1e-11)

    # 4. Dyson P1-3: dyson_sym_1q_donated(v_1q_fn=..., donate_v=False) must NOT delete caller's cached V buffer.
    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    m_h = rng.standard_normal((1, n, n)) + 1j * rng.standard_normal((1, n, n))
    h_np = np.matmul(m_h, np.conj(np.swapaxes(m_h, -1, -2))) + 2.0 * np.eye(n, dtype=np.complex128)[None]
    v_np = np.matmul(h_np, h_np)
    m_c = rng.standard_normal((1, n, n)) + 1j * rng.standard_normal((1, n, n))
    chi_np = -0.05 * (np.matmul(m_c, np.conj(np.swapaxes(m_c, -1, -2))) + np.eye(n, dtype=np.complex128)[None])
    m_d = rng.standard_normal((1, n, n)) + 1j * rng.standard_normal((1, n, n))
    dchi_np = 0.02 * (np.matmul(m_d, np.conj(np.swapaxes(m_d, -1, -2))) + np.eye(n, dtype=np.complex128)[None])
    v_cached = collectives.device_put_process_local(v_np, face)
    wc, dwc = w_dyson.dyson_sym_1q_donated(
        collectives.device_put_process_local(h_np, face),
        collectives.device_put_process_local(chi_np, face),
        n=n, pref=1.0, mesh_xy=mesh2x2,
        dchi_1q=collectives.device_put_process_local(dchi_np, face),
        v_1q_fn=lambda: v_cached, donate_v=False, backend="off",
    )
    assert not v_cached.is_deleted(), "donate_v=False with v_1q_fn must preserve caller's cached V buffer"
    assert np.all(np.isfinite(np.asarray(wc))) and np.all(np.isfinite(np.asarray(dwc)))
