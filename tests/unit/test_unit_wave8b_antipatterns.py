"""Wave 8B unit tests: origin fixes, zero-compile device_copy, underfilled-rank routing,
v_q_g_flat 1-step prefetch & 1x1 tail pad, leading-axis all_gather, and CUDA LHS wiring."""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh(px: int, py: int) -> Mesh:
    devs = jax.devices()
    assert len(devs) >= px * py
    return Mesh(np.array(devs[: px * py]).reshape(px, py), ("x", "y"))


class _FakeMesh:
    def __init__(self, px: int, py: int, *, platform: str = "gpu"):
        kind = "NVIDIA A100-SXM4-80GB" if platform == "cuda" else (
            "AMD Instinct MI250X" if platform == "rocm" else "cpu"
        )
        plat = "cpu" if platform == "cpu" else "gpu"
        devs = [SimpleNamespace(id=i, platform=plat, device_kind=kind, client=None) for i in range(px * py)]
        self.shape = {"x": int(px), "y": int(py)}
        self.size = int(px * py)
        self.axis_names = ("x", "y")
        self.devices = np.array(devs, dtype=object).reshape(px, py)
        self.local_devices = devs[:1]
        self._key = (int(px), int(py), str(platform))

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other) -> bool:
        return isinstance(other, _FakeMesh) and self._key == other._key


# ---------------------------------------------------------------------------
# 1. lxkit.device_copy & q_store.copy_q_array
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape_mesh", [(1, 1), (2, 2)])
def test_device_copy_eager_survives_delete_zero_compile_and_tracer(shape_mesh, monkeypatch):
    """lxkit.device_copy copies placed shards with zero XLA compiles, survives .delete(), and handles tracers."""
    import lxkit
    from common import collectives, q_store

    mesh = _mesh(*shape_mesh)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(801 + shape_mesh[0])

    # Guard against any hidden jax.jit compilation during eager device_copy calls.
    jit_calls: list[object] = []
    orig_jit = jax.jit

    def _spy_jit(fn, *a, **k):
        jit_calls.append(fn)
        return orig_jit(fn, *a, **k)

    monkeypatch.setattr(jax, "jit", _spy_jit)

    for arr_shape, sh in [((2, 4, 6), face), ((3, 6, 4), face), ((5,), rep)]:
        host = rng.standard_normal(arr_shape) + 1j * rng.standard_normal(arr_shape)
        src = collectives.device_put_process_local(host, sh)
        cp = lxkit.device_copy(src)
        assert cp is not src
        assert cp.sharding.is_equivalent_to(src.sharding, src.ndim)
        assert cp.dtype == src.dtype and cp.shape == src.shape
        # Source may be deleted immediately without invalidating the copy.
        src.delete()
        assert src.is_deleted() and not cp.is_deleted()
        np.testing.assert_array_equal(np.asarray(jax.device_get(cp)), host)

        # q_store.copy_q_array routes through zero-compile device_copy.
        cp2 = q_store.copy_q_array(cp, mesh)
        cp.delete()
        assert cp.is_deleted() and not cp2.is_deleted()
        np.testing.assert_array_equal(np.asarray(jax.device_get(cp2)), host)
        cp2.delete()

    assert jit_calls == [], f"eager device_copy/copy_q_array triggered XLA jit: {jit_calls}"

    # Optional sharding relabeling on 1x1 preserves data and survives source delete.
    if shape_mesh == (1, 1):
        arr4 = rng.standard_normal((2, 4, 1, 6)) + 1j * rng.standard_normal((2, 4, 1, 6))
        fx = collectives.device_put_process_local(arr4, NamedSharding(mesh, P(None, "x", None, "y")))
        out_sh = NamedSharding(mesh, P(None, "y", None, "x"))
        fy = lxkit.device_copy(fx, sharding=out_sh)
        assert tuple(fy.sharding.spec) == (None, "y", None, "x")
        fx.delete()
        np.testing.assert_array_equal(np.asarray(jax.device_get(fy)), arr4)
        fy.delete()
        assert jit_calls == []

    # Tracer fallback works cleanly inside an outer jax.jit.
    monkeypatch.undo()
    host_t = rng.standard_normal((2, 4, 4)) + 1j * rng.standard_normal((2, 4, 4))
    src_t = collectives.device_put_process_local(host_t, face)
    traced_fn = jax.jit(lambda x: lxkit.device_copy(x), out_shardings=face)
    out_t = traced_fn(src_t)
    np.testing.assert_array_equal(np.asarray(jax.device_get(out_t)), host_t)
    traced_q = jax.jit(lambda x: q_store.copy_q_array(x, mesh), out_shardings=face)
    np.testing.assert_array_equal(np.asarray(jax.device_get(traced_q(src_t))), host_t)


# ---------------------------------------------------------------------------
# 2. w_dyson underfilled-rank routing (_dyson_route_plan, _get_w_solve_fn, solve_w)
# ---------------------------------------------------------------------------


def test_w_dyson_route_plan_underfilled_rank_prefers_distributed_on_large_n(monkeypatch):
    """_dyson_route_plan routes large-n underfilled (nb < P) solves to distributed when available."""
    import distrib_la
    from gw import w_dyson
    from lxkit import memory

    cuda_mesh = _FakeMesh(2, 2, platform="cuda")
    budget_80g = 80 << 30
    monkeypatch.setattr("common.gpu_utils.device_budget_bytes", lambda: budget_80g)
    monkeypatch.setattr(memory, "room", lambda **_kw: budget_80g)
    monkeypatch.setattr(memory, "run", lambda: {"per_node": 4, "platform": "CUDA"})
    monkeypatch.setattr(w_dyson, "dyson_lu_workspace", lambda *a, **k: memory.Term(256 << 20, source="test"))

    # Mock distributed provider probe succeeding with nb forwarded.
    seen_probe_nb: list[int | None] = []

    def _fake_resolve(op, req, mesh, *, n=None, room=None, nb=None, **_kw):
        seen_probe_nb.append(nb)
        return "cusolvermp"

    monkeypatch.setattr(distrib_la, "resolve_backend", _fake_resolve)

    # Large n=8192, stack=1 on P=4 CUDA -> u_local=0.25 < eta_mp -> distributed!
    route_large, room_large, qc_large = w_dyson._dyson_route_plan("local", 8192, 1, cuda_mesh)
    assert route_large == "distributed"
    assert room_large is not None and qc_large == 1
    assert seen_probe_nb[-1] == 1

    # Small n=64, stack=1 on P=4 CUDA -> below crossover -> stays local!
    route_small, room_small, _ = w_dyson._dyson_route_plan("local", 64, 1, cuda_mesh)
    assert route_small == "local" and room_small is None

    # Full batch stack=4 on P=4 CUDA at n=8192 -> u_local=1.0 -> stays local when it fits!
    route_full, _, _ = w_dyson._dyson_route_plan("local", 8192, 4, cuda_mesh)
    assert route_full == "local"

    # When distributed probe fails, safely falls back to local!
    def _fail_resolve(*_a, **_kw):
        raise RuntimeError("cusolvermp unavailable")

    monkeypatch.setattr(distrib_la, "resolve_backend", _fail_resolve)
    route_fb, _, _ = w_dyson._dyson_route_plan("local", 8192, 1, cuda_mesh)
    assert route_fb == "local"


def test_w_dyson_solve_w_spilled_1q_reroutes_to_distributed_when_decide_route_prefers(monkeypatch):
    """solve_w upgrades spilled b_q_loc==1 solves on P>1 to distributed when decide_route says so."""
    import distrib_la
    from common import collectives
    from gw import w_dyson
    from runtime.padding import padded_mu_axis

    mesh = _mesh(2, 2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    n = 8
    rng = np.random.default_rng(802)
    v_np = (rng.standard_normal((2, n, n)) + 1j * rng.standard_normal((2, n, n))) * 0.1
    chi_np = (rng.standard_normal((2, n, n)) + 1j * rng.standard_normal((2, n, n))) * 0.1
    v_spill = collectives.ensure_q_host_spill(collectives.device_put_process_local(v_np, face), consume=True)
    chi_spill = collectives.ensure_q_host_spill(collectives.device_put_process_local(chi_np, face), consume=True)

    calls: list[str] = []

    class _FakeLocalJit:
        def lower(self, *a, **k):
            return None

        def __call__(self, *a, **k):
            calls.append("local_1q")
            raise AssertionError("should have rerouted to distributed solve_fn")

    def _fake_dist_solve(*a, **k):
        calls.append("distributed")
        return "DISTRIBUTED_RESULT"

    _fake_dist_solve._accepts_room_bytes = False
    rep_pref = collectives.device_put_process_local(np.asarray(1.0 + 0.0j, dtype=np.complex128), NamedSharding(mesh, P()))

    def _fake_resolve(meta, mesh_xy, *, dyson_solver=None, **_kw):
        if dyson_solver == "distributed":
            return _fake_dist_solve, rep_pref
        return _FakeLocalJit(), rep_pref

    monkeypatch.setattr(w_dyson, "_resolve_w_solve_fn", _fake_resolve)
    monkeypatch.setattr(
        distrib_la,
        "decide_route",
        lambda op, **kw: SimpleNamespace(local_batch=False, route="distributed-face"),
    )

    out = w_dyson.solve_w(
        v_spill, chi_spill, None, mesh,
        pref=1.0, axis=padded_mu_axis(n, mesh),
        room_bytes=1 << 30,
    )
    assert out == "DISTRIBUTED_RESULT"
    assert calls == ["distributed"]


# ---------------------------------------------------------------------------
# 3. w_ladder & nonnegative explicit nb=1
# ---------------------------------------------------------------------------


def test_w_ladder_and_nonnegative_pass_explicit_nb_1(monkeypatch):
    """w_ladder.dyson_close_tile and distrib_la.nonnegative pass nb=1 to solve_lu routing."""
    import distrib_la
    from bse import w_ladder as wl
    from distrib_la import nonnegative as nn_mod
    from lxkit import memory

    real_mesh = _mesh(2, 2)
    seen_wl: list[tuple[str, int | None]] = []

    monkeypatch.setattr(wl, "_DYSON_CACHE", {})
    monkeypatch.setattr("common.gpu_utils.device_budget_bytes", lambda: 64 << 30)
    monkeypatch.setattr(distrib_la, "room_or_exhausted", lambda r, **kw: r)
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(distrib_la, "provider_contexts", lambda _lin: memory.Term())
    monkeypatch.setattr(memory, "book", lambda *a, **kw: None)

    class _FakePlan:
        def __init__(self, backend):
            self.backend = backend

        def decision(self, *_a):
            return self.backend

        def external_lu_workspace(self, *a, **kw):
            return 0

    def _spy_wl_plan(op, m, *, backend="distributed", nb=None, **kw):
        seen_wl.append(("plan", nb))
        return _FakePlan("cusolvermp")

    monkeypatch.setattr(distrib_la, "plan", _spy_wl_plan)
    monkeypatch.setattr(
        wl,
        "_dyson_close_program",
        lambda _m, lin, _n, *, slope_mode: SimpleNamespace(
            lower=lambda *a: SimpleNamespace(compile=lambda: (lambda *x: "OK")),
            finish=lambda _ops, r: r,
        ),
    )
    monkeypatch.setattr(
        "runtime.aot_memory.compiled_price",
        lambda **kw: memory.priced(1024, "test"),
    )
    fake_arr = SimpleNamespace(ndim=2, shape=(8, 8), dtype=np.dtype(np.complex128), sharding=SimpleNamespace(mesh=real_mesh))
    assert wl.dyson_close_tile(fake_arr, fake_arr, room_bytes=64 << 30) == "OK"
    assert seen_wl == [("plan", 1)]

    # nonnegative_quadratic on mocked CUDA passes nb=1 to resolve_backend (and plan when supported).
    seen_nn_rb: list[int | None] = []
    seen_nn_plan: list[int | None] = []
    monkeypatch.setattr(nn_mod, "resolve_backend", lambda *a, nb=None, **kw: (seen_nn_rb.append(nb), "cusolvermp")[1])
    monkeypatch.setattr(nn_mod, "plan", lambda *a, nb=None, **kw: (seen_nn_plan.append(nb), _FakePlan("cusolvermp"))[1])
    monkeypatch.setattr(nn_mod, "_admit_fused", lambda *a, **kw: (lambda *_x: ("X_OK", SimpleNamespace(addressable_data=lambda _i: np.array([1, 1, 0, 0, 0.0])))))
    monkeypatch.setattr(distrib_la.resolve, "mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(memory, "room", lambda **_kw: 64 << 30)
    monkeypatch.setattr(nn_mod, "device_put_process_local_cached", lambda v, _sh: v)
    monkeypatch.setattr(nn_mod, "device_put_process_local", lambda v, _sh: v)
    a_mat = jax.device_put(np.eye(4, dtype=np.float64), NamedSharding(real_mesh, P("x", "y")))
    b_vec = jax.device_put(np.ones(4, dtype=np.float64), NamedSharding(real_mesh, P("x")))
    assert nn_mod.solve_nonnegative_quadratic(a_mat, b_vec, n_logical=4, mesh=real_mesh) == "X_OK"
    assert seen_nn_rb == [1]
    assert seen_nn_plan == [1]


# ---------------------------------------------------------------------------
# 4. stage_plan.choose_q_batch_width underfilled (n_q < P) routing
# ---------------------------------------------------------------------------


def test_stage_plan_choose_q_batch_width_underfilled_gates_with_decide_route():
    """choose_q_batch_width gates n_q < P with decide_route while keeping n <= crossover local."""
    from common import stage_plan

    mesh16 = _FakeMesh(4, 4, platform="cuda")

    # Below crossover (ZnO n=7200, n_q=8, P=16, 12.8 GB): stays local batch B_q = 16.
    assert stage_plan.choose_q_batch_width(8, 7200, mesh16, 12.8e9) == 16

    # Above crossover (n=40000, n_q=8, P=16, op='solve_lu'): u_local=0.50 < eta_mp -> returns 1!
    assert stage_plan.choose_q_batch_width(8, 40000, mesh16, 600e9, op="solve_lu") == 1

    # Above crossover for matmul (n=16000, n_q=8, P=16, op='matmul'): returns 1!
    assert stage_plan.choose_q_batch_width(8, 16000, mesh16, 600e9, op="matmul") == 1

    # Full batch (n_q=16 >= P=16) at the same large n=40000: all GPUs busy -> keeps B_q = 16!
    assert stage_plan.choose_q_batch_width(16, 40000, mesh16, 600e9, op="solve_lu") == 16


# ---------------------------------------------------------------------------
# 5. v_q_g_flat 1-step prefetch parity + _pad_zeta_tail on 1x1 & 2x2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape_mesh", [(1, 1), (2, 2)])
@pytest.mark.parametrize("ngkmax,g_chunk,same_zeta,active_chunks", [
    (4, 4, True, None),          # n_steps == 1
    (8, 4, True, None),          # n_steps == 2
    (11, 4, True, None),         # n_steps == 3, non-divisible tail
    (15, 4, False, None),        # n_steps == 4, distinct L/R, non-divisible tail
    (16, 4, True, (0, 2, 3)),    # active_chunks subset
])
def test_v_q_g_flat_prefetch_parity_and_tail_pad(shape_mesh, ngkmax, g_chunk, same_zeta, active_chunks):
    """_make_q_tile_kernel 1-step prefetch matches dense reference to <1e-13 and works with q_store.pad_q_array."""
    from common import collectives, q_store
    from gw.v_q_g_flat import _make_q_tile_kernel

    mesh = _mesh(*shape_mesh)
    nL = 8
    nR = 8 if same_zeta else 12
    q_tile = 3
    qn = 2
    n_q_tot = 4
    rng = np.random.default_rng(805 + ngkmax + (0 if same_zeta else 100))

    zL_np = rng.standard_normal((qn, nL, ngkmax)) + 1j * rng.standard_normal((qn, nL, ngkmax))
    zR_np = zL_np if same_zeta else (rng.standard_normal((qn, nR, ngkmax)) + 1j * rng.standard_normal((qn, nR, ngkmax)))
    v_np = rng.standard_normal((qn, ngkmax)) + 1j * rng.standard_normal((qn, ngkmax))

    z_sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    v_sh = NamedSharding(mesh, P(None, None))
    V_sh = NamedSharding(mesh, P(None, "x", "y"))
    g0_sh = NamedSharding(mesh, P(None, "x"))

    zL_raw = collectives.device_put_process_local(zL_np, z_sh)
    zR_raw = zL_raw if same_zeta else collectives.device_put_process_local(zR_np, z_sh)

    # Pad tail qn=2 -> q_tile=3 via q_store.pad_q_array (the exact replacement for _pad_zeta_tail).
    zL_pad = q_store.pad_q_array(zL_raw, q_tile, mesh)
    zR_pad = zL_pad if same_zeta else q_store.pad_q_array(zR_raw, q_tile, mesh)
    assert zL_pad.shape == (q_tile, nL, ngkmax)
    np.testing.assert_array_equal(np.asarray(jax.device_get(zL_pad))[:qn], zL_np)
    np.testing.assert_array_equal(np.asarray(jax.device_get(zL_pad))[qn:], 0.0)

    v_pad = np.zeros((q_tile, ngkmax), dtype=np.complex128)
    v_pad[:qn] = v_np
    v_dev = collectives.device_put_process_local(v_pad, v_sh)

    V_acc = collectives.device_put_process_local(np.zeros((n_q_tot, nL, nR), dtype=np.complex128), V_sh)
    g0_acc = collectives.device_put_process_local(np.zeros((n_q_tot, nL), dtype=np.complex128), g0_sh)

    kern = _make_q_tile_kernel(
        mesh, nL, nR, ngkmax, g_chunk, q_tile,
        write_g0=True, same_zeta=same_zeta, active_chunks=active_chunks,
    )
    # Test AOT compiled path too (verifies 1x1 P() from pad_q_array is accepted by lowered executable!).
    exe = kern.lower(
        V_acc, g0_acc,
        jax.ShapeDtypeStruct((q_tile, nL, ngkmax), jnp.complex128, sharding=z_sh),
        jax.ShapeDtypeStruct((q_tile, nR, ngkmax), jnp.complex128, sharding=z_sh),
        jax.ShapeDtypeStruct((q_tile, ngkmax), jnp.complex128, sharding=v_sh),
        jnp.int32(0),
    ).compile()
    V_out, g0_out = exe(V_acc, g0_acc, zL_pad, zR_pad, v_dev, jnp.int32(1))

    # Build exact reference over active chunks (or all G).
    g_mask = np.zeros(ngkmax, dtype=bool)
    if active_chunks is None:
        g_mask[:] = True
    else:
        for c in active_chunks:
            lo = c * g_chunk
            hi = min(ngkmax, lo + g_chunk)
            g_mask[lo:hi] = True
    v_eff = np.where(g_mask[None, :], v_np, 0.0)
    ref = np.einsum("qmg,qg,qng->qmn", np.conj(zL_np), v_eff, zR_np)

    V_got = np.asarray(jax.device_get(V_out))
    g0_got = np.asarray(jax.device_get(g0_out))
    np.testing.assert_allclose(V_got[1 : 1 + qn], ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(V_got[0], 0.0)
    np.testing.assert_array_equal(V_got[3], 0.0)
    np.testing.assert_allclose(g0_got[1 : 1 + qn], zL_np[:, :, 0], rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 6. isdf/zeta_mubatch leading-axis all_gather parity (< 1e-13)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape_mesh", [(1, 1), (2, 2)])
def test_zeta_mubatch_leading_axis_gather_parity(shape_mesh):
    """_b_bh, _f_apply, and _face_step_2gemm_kernel match dense references to < 1e-13."""
    from common import collectives
    from isdf import zeta_mubatch as zmb

    mesh = _mesh(*shape_mesh)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    ws_sh = NamedSharding(mesh, P(None, "y", None))
    rng = np.random.default_rng(806 + shape_mesh[0])

    Q, mu, g = 3, 8, 6
    B_np = rng.standard_normal((Q, mu, mu)) + 1j * rng.standard_normal((Q, mu, mu))
    Z_np = rng.standard_normal((Q, mu, g)) + 1j * rng.standard_normal((Q, mu, g))
    B_d = collectives.device_put_process_local(B_np, face)
    Z_d = collectives.device_put_process_local(Z_np, face)

    # _b_bh: B (B^H Z)
    ref_bbh = np.einsum("qmn,qkn,qkg->qmg", B_np, np.conj(B_np), Z_np)
    got_bbh = np.asarray(jax.device_get(zmb._b_bh(mesh, B_d, Z_d)))
    np.testing.assert_allclose(got_bbh, ref_bbh, rtol=1e-13, atol=1e-13)

    # _f_apply: F Z
    ref_f = np.einsum("qmk,qkg->qmg", B_np, Z_np)
    got_f = np.asarray(jax.device_get(zmb._f_apply(mesh, B_d, Z_d)))
    np.testing.assert_allclose(got_f, ref_f, rtol=1e-13, atol=1e-13)

    # _face_step_2gemm_kernel: M += conj(Y * v) @ Y and W_shell capture
    v_np = rng.standard_normal((Q, g)) + 1j * rng.standard_normal((Q, g))
    ngk_np = np.array([g, g - 1, g - 2], dtype=np.int32)
    sl_np = np.array([[0, 2], [1, 4], [0, 3]], dtype=np.int32)
    M0 = collectives.device_put_process_local(np.zeros((Q, mu, mu), dtype=np.complex128), face)
    W0 = collectives.device_put_process_local(np.zeros((Q, mu, 2), dtype=np.complex128), ws_sh)
    step = zmb._face_step_2gemm_kernel(mesh, Q=Q, g_tile=g, direct_face=True)
    M_out, W_out = step(
        B_d, Z_d,
        collectives.device_put_process_local(v_np, rep),
        collectives.device_put_process_local(ngk_np, rep),
        collectives.device_put_process_local(sl_np, rep),
        collectives.device_put_process_local(np.int32(0), rep),
        M0, W0,
    )
    Y_ref = np.einsum("qkg,qkn->qgn", np.conj(Z_np), B_np)
    mask = np.arange(g)[None, :] < ngk_np[:, None]
    Y_ref = np.where(mask[:, :, None], Y_ref, 0.0)
    v_eff = np.where(mask, v_np, 0.0)
    M_ref = np.einsum("qgn,qgm->qnm", np.conj(Y_ref * v_eff[:, :, None]), Y_ref)
    W_ref = np.zeros((Q, mu, 2), dtype=np.complex128)
    for qi in range(Q):
        for ci in range(2):
            W_ref[qi, :, ci] = np.conj(Y_ref[qi, sl_np[qi, ci], :])
    np.testing.assert_allclose(np.asarray(jax.device_get(M_out)), M_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(jax.device_get(W_out)), W_ref, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 7. Group 4 wiring: WINDOW_OVERLAP, _gather_trial_block, cuda_lhs_jit
# ---------------------------------------------------------------------------


def test_group4_window_overlap_gather_trial_block_and_cuda_lhs_wiring(monkeypatch):
    """Verify WINDOW_OVERLAP limit=2 (CUDA-only), leading-axis _gather_trial_block parity, and cuda_lhs_jit."""
    from bse import bse_stack_matvec as bsm
    from common import collectives
    from distrib_la import _native2d, _panel_matmul
    from gw import ppm_accumulators as pa
    from gw.v_q_g_flat import _make_q_tile_kernel, _Q_TILE_KERNEL_CACHE
    from isdf import zeta_mubatch as zmb

    # (a) WINDOW_OVERLAP carries overlap limit = 2 on CUDA, never on ROCm/CPU.
    assert pa.WINDOW_OVERLAP["xla_gpu_enable_latency_hiding_scheduler"] is True
    assert pa.WINDOW_OVERLAP["xla_gpu_experimental_parallel_collective_overlap_limit"] == 2
    mesh = _mesh(2, 2)
    assert pa.window_overlap_options(mesh) is None
    with patch("distrib_la.mesh_platform", return_value="ROCM"):
        assert pa.window_overlap_options(mesh) is None
    with patch("distrib_la.mesh_platform", return_value="CUDA"):
        opts = pa.window_overlap_options(mesh)
        assert opts == pa.WINDOW_OVERLAP

    # (b) Leading-axis _gather_trial_block bit-exact parity on 2x2.
    rng = np.random.default_rng(807)
    x_np = rng.standard_normal((3, 4, 6, 5)) + 1j * rng.standard_normal((3, 4, 6, 5))
    x_sh = NamedSharding(mesh, P(None, "x", "y", None))
    x_d = collectives.device_put_process_local(x_np, x_sh)
    gather_fn = jax.jit(
        jax.shard_map(
            bsm._gather_trial_block,
            mesh=mesh,
            in_specs=P(None, "x", "y", None),
            out_specs=P(),
            check_vma=False,
        )
    )
    np.testing.assert_array_equal(np.asarray(jax.device_get(gather_fn(x_d))), x_np)

    # (c) Mocked CUDA: _make_q_tile_kernel, _b_bh, _f_apply, _native2d._batched_kernel wrap via _CudaLhsJit.
    _Q_TILE_KERNEL_CACHE.clear()
    _native2d._KERNEL_CACHE.clear()
    zmb._kernel_cache.pop(("b_bh_jit", zmb._mesh_id(mesh)), None)
    zmb._kernel_cache.pop(("f_apply_jit", zmb._mesh_id(mesh)), None)
    try:
        with patch("distrib_la._panel_matmul.mesh_platform", return_value="CUDA"):
            vq_k = _make_q_tile_kernel(mesh, 8, 8, 8, 4, 2, write_g0=False, same_zeta=True)
            assert isinstance(vq_k, _panel_matmul._CudaLhsJit)
            n2d_k = _native2d._batched_kernel(mesh, 2, 4)
            assert isinstance(n2d_k, _panel_matmul._CudaLhsJit)
    finally:
        _Q_TILE_KERNEL_CACHE.clear()
        _native2d._KERNEL_CACHE.clear()
