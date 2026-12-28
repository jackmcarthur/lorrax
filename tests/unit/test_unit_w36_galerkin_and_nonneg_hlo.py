"""Wave 36 unit tests: Galerkin local Loewdin fast path & fused nonnegative NNLS HLO.

Covers:
1. ``isdf.galerkin._loewdin`` local replicated ``eigh_local`` fast path
   (``nb <= _LOEWDIN_LOCAL_MAX_N = 64``): parity ``< 1e-12`` against the
   distributed reference (``nb = 8, 22, 64``, padded ``nb < n_pad``, and
   degenerate spectra), exact ``P(None, 'x', 'y')`` output sharding, rank-0
   Hermitian consensus, rank-deficient / non-finite refusals, and compact
   lowered HLO for ``nb = 8`` with zero distributed solver custom calls.
2. ``distrib_la.nonnegative.solve_nonnegative_quadratic`` fused
   ``lax.while_loop`` active-set solver: parity ``< 1e-12`` KKT residual &
   ``x >= 0`` across SPD, ill-conditioned, zero-RHS, active-constraint, and
   multi-column cases on both ``one_device`` and ``native2d`` routes, exact
   error refusals, zero host-callback syncs inside ``while_loop``, and
   compiled program count ``<= 2`` across multiple pivots and RHS columns.
3. Fused / cached Galerkin helpers (``_quadrature_normal``, ``_weighted_gram``,
   ``_coeff_matmul_kernel``, ``_norm2_band_prefix_kernel``,
   ``_take_axis0_kernel``, ``_psi_matrix_shard_map``) parity and cache reuse.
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


def _pin_in_process_solves(monkeypatch, *, lu_backend: str = "native2d"):
    """Pin ``distributed`` solves on a single-process virtual CPU 2x2 mesh."""
    import distrib_la
    import distrib_la.nonnegative as nonnegative

    orig_plan = distrib_la.plan
    recorded: list[dict] = []

    def _pick(op, mesh, **kw):
        recorded.append({"op": op, **kw})
        call_kw = dict(kw)
        if call_kw.get("backend") == "distributed":
            call_kw["backend"] = lu_backend if op == "solve_lu" else "auto"
        return orig_plan(op, mesh, **call_kw)

    monkeypatch.setattr(distrib_la, "plan", _pick)
    monkeypatch.setattr(nonnegative, "plan", _pick)
    return recorded


def _make_spd_gram_stack(nk: int, nb: int, n_pad: int, seed: int, *, include_degenerate: bool = True) -> np.ndarray:
    """Build a complex128 Hermitian SPD stack ``(nk, n_pad, n_pad)`` with unit pad."""
    rng = np.random.default_rng(seed)
    out = np.broadcast_to(np.eye(n_pad, dtype=np.complex128), (nk, n_pad, n_pad)).copy()
    for ik in range(nk):
        if include_degenerate and ik == 0:
            # Degenerate spectrum (repeated eigenvalues) to test rank-0 consensus.
            q_mat, _ = np.linalg.qr(
                rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb))
            )
            eigs = np.repeat(np.linspace(0.4, 2.2, max(1, nb // 2)), 2)[:nb]
            if eigs.size < nb:
                eigs = np.pad(eigs, (0, nb - eigs.size), constant_values=1.0)
            g = (q_mat * eigs[None, :]) @ q_mat.conj().T
        else:
            m = rng.standard_normal((nb + 4, nb)) + 1j * rng.standard_normal((nb + 4, nb))
            g = (m.conj().T @ m) / float(nb + 4) + 0.15 * np.eye(nb, dtype=np.complex128)
        g = 0.5 * (g + g.conj().T)
        out[ik, :nb, :nb] = g
    return out


def _put_face(arr: np.ndarray, mesh: Mesh) -> jax.Array:
    from common.collectives import device_put_process_local

    spec = P(None, "x", "y") if arr.ndim == 3 else P("x", "y")
    return device_put_process_local(arr, NamedSharding(mesh, spec))


def _kkt_residual(a: np.ndarray, b: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
    """Return ``(min_x, max_dual_violation, max_comp_rel)`` for ``min 0.5 x^T A x - b^T x``."""
    g = a @ x - b
    scale = max(float(np.linalg.norm(b, ord=np.inf)),
                float(np.linalg.norm(a @ x, ord=np.inf)),
                1.0)
    min_x = float(np.min(x))
    dual_viol = float(max(0.0, -np.min(g)) / scale)
    comp = float(np.max(np.abs(x * g)) / (scale * max(float(np.max(np.abs(x))), 1.0)))
    return min_x, dual_viol, comp


# ===========================================================================
# 1. Galerkin _loewdin local fast path: parity, refusals, and HLO hygiene
# ===========================================================================


@pytest.mark.parametrize("nb,n_pad", [(8, 8), (22, 22), (64, 64), (21, 22)])
def test_loewdin_local_fast_path_parity_and_sharding(mesh2x2, monkeypatch, nb, n_pad):
    """Local ``_loewdin`` fast path matches distributed reference & numpy oracle to < 1e-12."""
    from common.collectives import gather_to_host
    from isdf import galerkin

    assert galerkin._LOEWDIN_LOCAL_MAX_N == 64
    recorded = _pin_in_process_solves(monkeypatch)
    gram_np = _make_spd_gram_stack(nk=3, nb=nb, n_pad=n_pad, seed=360 + nb)
    gram_sh = _put_face(gram_np, mesh2x2)

    # Local fast path (nb <= 64, LORRAX_FORCE_DISTRIBUTED_LA unset): must NOT call distrib_la.plan('eigh').
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
    inv_local, eps_local = galerkin._loewdin(gram_sh, mesh_xy=mesh2x2, n_bands=nb)
    assert not any(r["op"] == "eigh" for r in recorded), (
        f"small nb={nb} unexpectedly invoked distrib_la.plan('eigh'): {recorded}"
    )

    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    assert inv_local.sharding.is_equivalent_to(face, 3)
    assert inv_local.shape == gram_np.shape
    assert inv_local.dtype == gram_np.dtype

    # Distributed reference path via LORRAX_FORCE_DISTRIBUTED_LA=1.
    monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
    inv_dist, eps_dist = galerkin._loewdin(gram_sh, mesh_xy=mesh2x2, n_bands=nb)
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
    assert any(r["op"] == "eigh" and r["backend"] == "distributed" for r in recorded)

    loc_h = np.asarray(gather_to_host(inv_local))
    dist_h = np.asarray(gather_to_host(inv_dist))

    # Parity vs distributed reference and vs independent NumPy eigh oracle.
    np.testing.assert_allclose(loc_h, dist_h, rtol=1e-12, atol=1e-12)
    assert abs(eps_local - eps_dist) < 1e-12

    vals_ref, vecs_ref = np.linalg.eigh(gram_np)
    inv_ref = np.einsum("kmi,ki,kni->kmn", vecs_ref, vals_ref ** -0.5, vecs_ref.conj())
    np.testing.assert_allclose(loc_h, inv_ref, rtol=1e-12, atol=1e-12)

    # Exact orthonormalization G^{-1/2} G G^{-1/2} == I and Hermitian consensus across tiles.
    ident = np.matmul(np.matmul(loc_h, gram_np), loc_h)
    eye_ref = np.broadcast_to(np.eye(n_pad, dtype=np.complex128), gram_np.shape)
    np.testing.assert_allclose(ident, eye_ref, atol=1e-12)
    herm_err = float(np.max(np.abs(loc_h - np.conj(np.swapaxes(loc_h, 1, 2)))))
    assert herm_err < 1e-12, f"Loewdin inverse root lost Hermiticity across tiles: {herm_err:.3e}"


def test_loewdin_routes_above_threshold_to_distributed(mesh2x2, monkeypatch):
    """Matrices with ``n_pad > _LOEWDIN_LOCAL_MAX_N`` leave the cached local kernel for ``distrib_la.plan``,
    on the whole mesh exactly when ``decide_route`` finds no room for a local batch."""
    import distrib_la
    from isdf import galerkin

    recorded = _pin_in_process_solves(monkeypatch)
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
    n_big = galerkin._LOEWDIN_LOCAL_MAX_N + 4  # 68, divisible by 2
    gram_np = np.broadcast_to(np.eye(n_big, dtype=np.complex128), (1, n_big, n_big)).copy()
    decide = distrib_la.decide_route
    for local_batch, backend in ((True, "auto"), (False, "distributed")):
        monkeypatch.setattr(distrib_la, "decide_route", lambda *a, _l=local_batch, **k: (
            decide(*a, **k)._replace(local_batch=_l)))
        recorded.clear()
        inv_big, eps_big = galerkin._loewdin(_put_face(gram_np, mesh2x2), mesh_xy=mesh2x2, n_bands=n_big)
        assert inv_big.shape == (1, n_big, n_big)
        assert eps_big < 1e-12
        assert [r["backend"] for r in recorded if r["op"] == "eigh"] == [backend]


@pytest.mark.parametrize("nb", [8, 22, 64])
def test_loewdin_local_rank_deficient_and_nonfinite_refusal(mesh2x2, monkeypatch, nb):
    """Both local fast path and distributed reference refuse rank-deficient / NaN overlaps."""
    from isdf import galerkin

    _pin_in_process_solves(monkeypatch)
    rng = np.random.default_rng(700 + nb)
    # Rank-(nb-1) Hermitian overlap: smallest eigenvalue is 0 to roundoff.
    tall = rng.standard_normal((nb - 1, nb)) + 1j * rng.standard_normal((nb - 1, nb))
    g_sing = (tall.conj().T @ tall) / float(nb)
    g_sing = 0.5 * (g_sing + g_sing.conj().T)
    gram_sing = np.stack([np.eye(nb, dtype=np.complex128), g_sing], axis=0)
    gram_sing_sh = _put_face(gram_sing, mesh2x2)

    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
    with pytest.raises(ValueError, match="not positive definite"):
        galerkin._loewdin(gram_sing_sh, mesh_xy=mesh2x2, n_bands=nb)

    monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
    with pytest.raises(ValueError, match="not positive definite"):
        galerkin._loewdin(gram_sing_sh, mesh_xy=mesh2x2, n_bands=nb)
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)

    # Exact-zero row/column (decoupled null mode) and NaN entry must also refuse.
    g_zero = np.eye(nb, dtype=np.complex128)[None].copy()
    g_zero[0, -1, -1] = 0.0
    with pytest.raises(ValueError, match="not positive definite"):
        galerkin._loewdin(_put_face(g_zero, mesh2x2), mesh_xy=mesh2x2, n_bands=nb)

    g_nan = np.eye(nb, dtype=np.complex128)[None].copy()
    g_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="not positive definite"):
        galerkin._loewdin(_put_face(g_nan, mesh2x2), mesh_xy=mesh2x2, n_bands=nb)


def test_loewdin_local_hlo_is_tiny_and_has_no_distributed_custom_calls(mesh2x2):
    """Lowered HLO for ``nb = 8`` is tiny and free of distributed solver custom calls."""
    from common.collectives import single_device_mesh
    from isdf import galerkin

    gram_np = _make_spd_gram_stack(nk=4, nb=8, n_pad=8, seed=42)
    gram_2x2 = _put_face(gram_np, mesh2x2)

    fn_2x2 = galerkin._loewdin_local_kernel(mesh2x2)
    assert fn_2x2 is galerkin._loewdin_local_kernel(mesh2x2)
    hlo_2x2 = fn_2x2.lower(gram_2x2).as_text()
    hlo_low = hlo_2x2.lower()

    for banned in (
        "cusolvermp", "scalapack", "elpa", "lorrax_",
        "all-to-all", "all_to_all", "collective-permute", "collective_permute",
    ):
        assert banned not in hlo_low, f"unexpected distributed primitive {banned!r} in small _loewdin HLO"
    lines_2x2 = hlo_2x2.splitlines()
    assert len(lines_2x2) < 250, f"expected tiny HLO for nb=8, got {len(lines_2x2)} lines"
    assert len(hlo_2x2) < 25_000, f"expected compact HLO for nb=8, got {len(hlo_2x2)} bytes"

    # On a 1x1 mesh there are ZERO collectives of any kind.
    m1 = single_device_mesh()
    gram_1x1 = _put_face(gram_np, m1)
    hlo_1x1 = galerkin._loewdin_local_kernel(m1).lower(gram_1x1).as_text()
    for coll in (
        "all-gather", "all_gather", "all-reduce", "all_reduce",
        "all-to-all", "all_to_all", "collective-permute", "collective_permute",
    ):
        assert coll not in hlo_1x1.lower(), f"unexpected collective {coll!r} on 1x1 mesh"
    assert len(hlo_1x1.splitlines()) < 120


# ===========================================================================
# 2. Fused nonnegative.py NNLS solver: parity, edge cases, and compile count
# ===========================================================================


def _make_planted_kkt(n: int, seed: int, *, active_frac: float = 0.5, cond: float = 10.0, scale: float = 1.0):
    """Construct SPD ``A`` and RHS ``b = A x* - dual*`` with exact planted KKT solution ``x*``."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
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


def _solve_sharded(a: np.ndarray, b: np.ndarray, mesh: Mesh, n_logical: int, **kw) -> np.ndarray:
    from common.collectives import device_put_process_local, gather_to_host
    from distrib_la import solve_nonnegative_quadratic

    p = math.lcm(int(mesh.shape["x"]), int(mesh.shape["y"]))
    n_pad = math.ceil(n_logical / p) * p
    ap = np.pad(a, ((0, n_pad - n_logical), (0, n_pad - n_logical)))
    bp = np.pad(b, (0, n_pad - n_logical))
    face = NamedSharding(mesh, P("x", "y"))
    rows = NamedSharding(mesh, P("x"))
    aa = device_put_process_local(ap, face)
    bb = device_put_process_local(bp, rows)
    x = solve_nonnegative_quadratic(aa, bb, mesh=mesh, n_logical=n_logical, **kw)
    assert x.sharding.is_equivalent_to(rows, 1)
    x_h = np.asarray(gather_to_host(x))
    assert np.all(x_h[n_logical:] == 0.0), "padded tail must be exact zero"
    return x_h[:n_logical]


@pytest.mark.parametrize("route_mode", ["one_device", "native2d"])
def test_nonnegative_fused_parity_all_regimes(mesh2x2, monkeypatch, route_mode):
    """Fused NNLS satisfies KKT < 1e-12 & x >= 0 on SPD, ill-cond, zero-RHS, active & multi-col."""
    import distrib_la.nonnegative as nonnegative
    import distrib_la.resolve as resolver
    import distrib_la._one_device as one_dev

    if route_mode == "one_device":
        # Emulate ROCm one_device size-routing on the virtual CPU 2x2 mesh.
        monkeypatch.setattr(resolver, "mesh_platform", lambda _m: "ROCM")
        monkeypatch.setattr(one_dev, "mesh_platform", lambda _m: "ROCM")
    else:
        _pin_in_process_solves(monkeypatch, lu_backend="native2d")

    # 1. Interior SPD optimum (no active constraints).
    a_spd, b_spd, x_spd = _make_planted_kkt(10, seed=11, active_frac=0.0, cond=20.0)
    got_spd = _solve_sharded(a_spd, b_spd, mesh2x2, 10)
    np.testing.assert_allclose(got_spd, x_spd, rtol=1e-12, atol=1e-12)
    min_x, dual_v, comp = _kkt_residual(a_spd, b_spd, got_spd)
    assert min_x >= 0.0 and dual_v < 1e-12 and comp < 1e-12

    # 2. Multi-pivot active-constraint problem with non-mesh-divisible n_logical=13 (n_pad=14).
    a_act, b_act, x_act = _make_planted_kkt(13, seed=29, active_frac=0.6, cond=1e3)
    got_act = _solve_sharded(a_act, b_act, mesh2x2, 13)
    np.testing.assert_allclose(got_act, x_act, rtol=1e-11, atol=1e-12)
    assert np.all(got_act[x_act == 0.0] == 0.0)
    min_x, dual_v, comp = _kkt_residual(a_act, b_act, got_act)
    assert min_x >= 0.0 and dual_v < 1e-12 and comp < 1e-12

    # 3. Ill-conditioned SPD with active constraints and extreme scaling (1e-6 and 1e6).
    for scale in (1e-6, 1e6):
        a_ill, b_ill, x_ill = _make_planted_kkt(
            12, seed=47, active_frac=0.5, cond=1e7, scale=scale
        )
        got_ill = _solve_sharded(a_ill, b_ill, mesh2x2, 12)
        np.testing.assert_allclose(got_ill, x_ill, rtol=1e-8, atol=1e-9)
        min_x, dual_v, comp = _kkt_residual(a_ill, b_ill, got_ill)
        assert min_x >= 0.0 and dual_v < 1e-12 and comp < 1e-12

    # 4. Zero-RHS and strictly negative RHS -> exact zero solution.
    a_z = np.eye(8, dtype=np.float64) * 3.0 + 0.1 * np.ones((8, 8), dtype=np.float64)
    for b_z in (np.zeros(8, dtype=np.float64), -np.arange(1, 9, dtype=np.float64)):
        got_z = _solve_sharded(a_z, b_z, mesh2x2, 8)
        np.testing.assert_array_equal(got_z, np.zeros(8, dtype=np.float64))

    # 5. Multi-column RHS sweep against a shared SPD matrix (6 distinct active sets).
    n_mc = 14
    rng = np.random.default_rng(101)
    q, _ = np.linalg.qr(rng.standard_normal((n_mc, n_mc)))
    a_mc = (q * np.geomspace(1.0, 1e-3, n_mc)[None, :]) @ q.T
    a_mc = 0.5 * (a_mc + a_mc.T)
    for col in range(6):
        x_col = rng.uniform(0.05, 1.5, size=n_mc)
        mask = rng.random(n_mc) < (0.15 * (col + 1))
        x_col[mask] = 0.0
        dual_col = np.where(mask, rng.uniform(0.2, 1.0, size=n_mc), 0.0)
        b_col = a_mc @ x_col - dual_col
        got_col = _solve_sharded(a_mc, b_col, mesh2x2, n_mc)
        np.testing.assert_allclose(got_col, x_col, rtol=1e-11, atol=1e-12)
        assert np.all(got_col[x_col == 0.0] == 0.0)
        min_x, dual_v, comp = _kkt_residual(a_mc, b_col, got_col)
        assert min_x >= 0.0 and dual_v < 1e-12 and comp < 1e-12

    # 6. Refusal checks: non-positive diagonal, NaN input, singular principal block, maxiter=1.
    a_bad_diag = np.eye(4, dtype=np.float64)
    a_bad_diag[1, 1] = 0.0
    with pytest.raises(ValueError, match="positive diagonal"):
        _solve_sharded(a_bad_diag, np.ones(4, dtype=np.float64), mesh2x2, 4)

    a_nan = np.eye(4, dtype=np.float64)
    a_nan[0, 1] = np.nan
    with pytest.raises(ValueError, match="finite data"):
        _solve_sharded(a_nan, np.ones(4, dtype=np.float64), mesh2x2, 4)

    a_sing = np.ones((4, 4), dtype=np.float64)
    with pytest.raises(RuntimeError, match="KKT residual check"):
        _solve_sharded(a_sing, np.ones(4, dtype=np.float64), mesh2x2, 4)

    # Active-set pivot required: unconstrained [1, 2; 2, 5]^{-1}[1, 1] = [3, -1].
    with pytest.raises(RuntimeError, match="did not converge"):
        _solve_sharded(
            np.array([[1.0, 2.0], [2.0, 5.0]]),
            np.ones(2, dtype=np.float64),
            mesh2x2,
            2,
            maxiter=1,
        )

    # Confirm cache exists and was populated.
    assert nonnegative._fused_program.cache_info().currsize >= 1


@pytest.mark.parametrize("route_mode", ["one_device", "native2d"])
def test_nonnegative_fused_compile_count_le_2_and_while_loop_hlo(mesh2x2, monkeypatch, route_mode):
    """Fused NNLS compiles <= 2 executables across multiple pivots & columns with zero host callbacks."""
    import distrib_la.nonnegative as nonnegative
    import distrib_la.resolve as resolver
    import distrib_la._one_device as one_dev

    if route_mode == "one_device":
        monkeypatch.setattr(resolver, "mesh_platform", lambda _m: "ROCM")
        monkeypatch.setattr(one_dev, "mesh_platform", lambda _m: "ROCM")
    else:
        _pin_in_process_solves(monkeypatch, lu_backend="native2d")

    nonnegative._fused_program.cache_clear()
    nonnegative._LOWER_CACHE.clear()

    compile_misses = []
    orig_cached_exec = nonnegative._cached_executable

    def _spy_cached_exec(fn, operands, label):
        sig = nonnegative._operand_sig(operands)
        bucket = nonnegative._LOWER_CACHE.get(fn)
        hit = bucket is not None and sig in bucket
        res = orig_cached_exec(fn, operands, label)
        if not hit:
            compile_misses.append((label, sig))
        return res

    monkeypatch.setattr(nonnegative, "_cached_executable", _spy_cached_exec)

    # Run 5 distinct multi-pivot problems (including different maxiter values) at same (n_logical=14, n_pad=14).
    n = 14
    for col, maxit in enumerate((None, 80, 120, 200, 280)):
        a, b, x_true = _make_planted_kkt(n, seed=500 + col, active_frac=0.55, cond=200.0)
        got = _solve_sharded(a, b, mesh2x2, n, maxiter=maxit)
        np.testing.assert_allclose(got, x_true, rtol=1e-11, atol=1e-12)

    assert len(compile_misses) <= 2, (
        f"{route_mode}: expected <= 2 compiled executables across 5 multi-pivot solves, "
        f"got {len(compile_misses)}: {compile_misses}"
    )
    assert len(compile_misses) == 1, (
        f"{route_mode}: expected exactly 1 compiled fused executable, got {len(compile_misses)}"
    )

    # Inspect lowered HLO of the fused program: must use while loop and contain zero host callbacks.
    from common.collectives import device_put_process_local
    from distrib_la import plan as dla_plan

    face = NamedSharding(mesh2x2, P("x", "y"))
    rows = NamedSharding(mesh2x2, P("x"))
    rep = NamedSharding(mesh2x2, P())
    linear = dla_plan(
        "solve_lu",
        mesh2x2,
        backend=("distributed" if route_mode == "one_device" else route_mode),
        n=n,
        batched_route="auto",
        budget_bytes=1 << 28,
    )
    assert linear.backend == route_mode
    fn = nonnegative._fused_program(mesh2x2, n, n, linear, False)
    hlo_text = fn.lower(
        device_put_process_local(np.eye(n, dtype=np.float64), face),
        device_put_process_local(np.ones(n, dtype=np.float64), rows),
        device_put_process_local(np.int32(40), rep),
    ).as_text()
    assert "while" in hlo_text, f"{route_mode}: expected fused lax.while_loop in lowered HLO"
    assert "debug_callback" not in hlo_text.lower()
    assert "python_cpu_callback" not in hlo_text.lower()


# ===========================================================================
# 3. Fused & cached Galerkin fit helpers
# ===========================================================================


def test_galerkin_fused_helpers_parity_and_caching(mesh2x2, monkeypatch):
    """Fused Galerkin fit helpers match independent NumPy formulas and reuse cached JITs."""
    from common.collectives import device_put_process_local, gather_to_host
    from isdf import galerkin

    _pin_in_process_solves(monkeypatch, lu_backend="native2d")
    rng = np.random.default_rng(2026)
    nk, nb, ns, nnode = 3, 6, 1, 10
    p = int(mesh2x2.shape["x"])
    nmu_pad = -(-nnode // p) * p
    labels = np.repeat(np.arange(5), 2)
    phi_np = (rng.standard_normal((nk, nb, ns, nnode))
              + 1j * rng.standard_normal((nk, nb, ns, nnode))) / np.sqrt(nnode)
    phi_pad = np.pad(phi_np, ((0, 0), (0, 0), (0, 0), (0, nmu_pad - nnode)))
    phi_sh = device_put_process_local(phi_pad, NamedSharding(mesh2x2, P(None, None, None, "y")))

    # 1. Fused _quadrature_normal (mask+transpose & regularize fused) vs explicit design matrix.
    a_sh, b_sh, order = galerkin._quadrature_normal(phi_sh, labels, mesh2x2, 4096)
    rows_m = np.einsum("kmsv,knsv->kmnv", phi_np.conj(), phi_np).reshape(-1, nnode)
    design = np.concatenate([rows_m.real, rows_m.imag]) @ np.eye(5)[labels]
    rhs = np.concatenate([
        np.broadcast_to(np.eye(nb), (nk, nb, nb)).ravel(),
        np.zeros(rows_m.shape[0]),
    ])
    ao, bo = design.T @ design, design.T @ rhs
    ridge = 1e-14 * np.trace(ao) / 5.0
    np.testing.assert_allclose(
        np.asarray(gather_to_host(a_sh))[:5, :5],
        ao[np.ix_(order[:5], order[:5])] + ridge * np.eye(5),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(gather_to_host(b_sh))[:5], bo[order[:5]], rtol=1e-12, atol=1e-12
    )

    # 2. Fused _weighted_gram matches explicit Phi^H W Phi.
    w = rng.uniform(0.2, 1.5, size=nnode)
    g_sh = galerkin._weighted_gram(phi_sh, w, mesh2x2)
    g_ref = np.einsum("kmsv,v,knsv->kmn", phi_np.conj(), w, phi_np)
    np.testing.assert_allclose(np.asarray(gather_to_host(g_sh))[:, :nb, :nb], g_ref, atol=1e-12)

    # 3. Cached _norm2_band_prefix_kernel, _take_axis0_kernel, _psi_matrix_shard_map.
    rep = NamedSharding(mesh2x2, P())
    n2_fn = galerkin._norm2_band_prefix_kernel(mesh2x2)
    assert n2_fn is galerkin._norm2_band_prefix_kernel(mesh2x2)
    nmu_pad_r = -(-nnode // int(mesh2x2.size)) * int(mesh2x2.size)
    phi_pad_r = np.pad(phi_np, ((0, 0), (0, 0), (0, 0), (0, nmu_pad_r - nnode)))
    psi_r = device_put_process_local(
        phi_pad_r, NamedSharding(mesh2x2, P(None, None, None, ("y", "x")))
    )
    for n_val in (2, 4, nb):
        got_n2 = float(np.asarray(n2_fn(psi_r, device_put_process_local(np.int32(n_val), rep)).addressable_data(0)))
        want_n2 = float(np.sum(np.abs(phi_pad_r[:, :n_val]) ** 2))
        np.testing.assert_allclose(got_n2, want_n2, rtol=1e-13, atol=1e-13)

    take_fn = galerkin._take_axis0_kernel(mesh2x2, P(None, "x", "y"))
    assert take_fn is galerkin._take_axis0_kernel(mesh2x2, P(None, "x", "y"))
    idx_dev = device_put_process_local(np.array([2, 0], dtype=np.int32), rep)
    taken = take_fn(g_sh, idx_dev)
    assert taken.sharding.is_equivalent_to(NamedSharding(mesh2x2, P(None, "x", "y")), 3)
    np.testing.assert_array_equal(
        np.asarray(gather_to_host(taken)),
        np.asarray(gather_to_host(g_sh))[[2, 0]],
    )

    assert galerkin._psi_matrix_shard_map(mesh2x2) is galerkin._psi_matrix_shard_map(mesh2x2)
