"""Wave 26 ROCm calibration & compile-cache fixes (P0 + P1) unit tests:
- P0 (gw.gflat_memory_model): coupled nb_cap + TILE_BYTES // 8 (128 MiB) host
  streaming stage-0 pricing matching isdf.zeta_mubatch.route_g_band_chunk_widths
  and route_g_host_stage0_peak_bytes to 0.0 B; unpins CrI3 b1120 @ 2.0 GB from
  b=4 / 547 mu-batches while preserving MoS2 4x4, MoS2 8x8, and 80 Ry 73k plans.
- P1 (distrib_la.plan._measured_rounds): throwaway size-probing AOT compiles run
  inside _result_check._in_phase(..., 'first') with ZERO HOST CALLBACK warnings,
  ZERO jax.debug.callback HLO ops (JAX 0.9.1 persistent compile-cache safe),
  accurate round pricing, no eigh in_checked_retry recursion, and clean nesting
  inside an enclosing distrib_la.checked_program.
"""
from __future__ import annotations

import importlib
import math
from types import SimpleNamespace

import runtime  # noqa: F401
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh2x2() -> Mesh:
    devs = np.asarray(jax.devices("cpu"))
    if devs.size < 4:
        pytest.skip(f"needs 4 CPU devices (2x2 mesh), got {devs.size}")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


# ---------------------------------------------------------------------------
# P0: gflat_memory_model coupled nb_cap + TILE_BYTES // 8 parity
# ---------------------------------------------------------------------------


def test_w26_p0_cri3_b1120_2gb_unpinned_and_within_budget():
    """CrI3 b1120 @ 2.0 GB (P=4, N_mu=2188, nb=1018, ns=2, Gp~10k) no longer
    collapses to b_val=4 / 547 mu-batches from a stale 256 MiB / uncoupled floor,
    and stays strictly within the 2.0 GB per-device budget."""
    from gw.gflat_memory_model import plan_zeta_route_g
    from runtime.tiles import TILE_BYTES

    mesh4 = SimpleNamespace(shape={"x": 2, "y": 2}, size=4)

    # 1. CrI3 3x3 magnetic SOC (linalg=local -> factor_on_face=False):
    #    Previously pinned at b=4 / 547 mu-batches; now jumps 4x to b=16 / 137 batches.
    meta_3x3 = SimpleNamespace(
        nk_tot=9, nspinor=2, n_rmu=2188, n_rmu_padded=2188, fft_grid=(80, 80, 80),
    )
    pf_9 = 2.0 * 16.0 * 9 * 1018 * 2 * 2188 / 4.0
    p_local = plan_zeta_route_g(
        meta=meta_3x3, mesh_xy=mesh4, n_q_selected=9, ngkmax=20_000,
        psi_ngkmax=40_000, fit_nb=1018, fit_nb_left=144, n_col=1200, n_s=60,
        budget_gb=2.0, psi_face_bytes=pf_9, n_parent=9, orbit_width=1,
        factor_on_face=False, host_budget_bytes=51.2e9, backend="ROCM",
    )
    assert p_local.source == "host"
    assert p_local.b >= 16
    assert p_local.n_batch <= 137
    assert p_local.hwm_bytes <= 2.0e9

    # 2. CrI3 3x3 IBZ (n_parent=5, factor_on_face=True):
    #    Previously b=32 / 69 batches; now b>=44 / <=50 batches within 2.0 GB.
    pf_5 = 2.0 * 16.0 * 5 * 1018 * 2 * 2188 / 4.0
    p_ibz = plan_zeta_route_g(
        meta=meta_3x3, mesh_xy=mesh4, n_q_selected=5, ngkmax=20_000,
        psi_ngkmax=40_000, fit_nb=1018, fit_nb_left=144, n_col=1200, n_s=60,
        budget_gb=2.0, psi_face_bytes=pf_5, n_parent=5, orbit_width=1,
        factor_on_face=True, host_budget_bytes=51.2e9, backend="ROCM",
    )
    assert p_ibz.source == "host"
    assert p_ibz.b >= 44
    assert p_ibz.n_batch <= 50
    assert p_ibz.hwm_bytes <= 2.0e9

    # 3. CrI3 4x4 broken-TRS (nk=16, n_parent=16, factor_on_face=True):
    #    Previously pinned at b=4 / 547 mu-batches; now >= 2x wider batch.
    meta_4x4 = SimpleNamespace(
        nk_tot=16, nspinor=2, n_rmu=2188, n_rmu_padded=2188, fft_grid=(80, 80, 80),
    )
    pf_16 = 2.0 * 16.0 * 16 * 1018 * 2 * 2188 / 4.0
    p_4x4 = plan_zeta_route_g(
        meta=meta_4x4, mesh_xy=mesh4, n_q_selected=16, ngkmax=20_000,
        psi_ngkmax=40_000, fit_nb=1018, fit_nb_left=144, n_col=1200, n_s=60,
        budget_gb=2.0, psi_face_bytes=pf_16, n_parent=16, orbit_width=1,
        factor_on_face=True, host_budget_bytes=51.2e9, backend="ROCM",
    )
    assert p_4x4.source == "host"
    assert p_4x4.b >= 8
    assert p_4x4.n_batch <= 274
    assert p_4x4.hwm_bytes <= 2.0e9

    # 4. Zero phantom 896 MiB floor: at b_val = 4 on host streaming, Stage-0
    #    working set above base stays strictly below 512 MiB (3*psi_c <= 384 MiB).
    base_ibz = p_ibz.breakdown["centroid faces"] + p_ibz.breakdown["sphere tables"]
    st0_b4 = p_ibz.working_set(4, 1, 0, 1) - base_ibz
    assert st0_b4 < 0.5 * TILE_BYTES


@pytest.mark.parametrize(
    "case",
    [
        # Small b << Gp (psi_cap = 128 MiB bottlenecks nb_cap; xb_bytes is tiny)
        dict(P_side=2, n_p=5, nq=5, ns=2, nb=1020, Gp=10_000, b_probe=16, eq=False),
        # Large b ~ Gp (coupled cap prevents phantom 3*128 + 2*256 = 896 MiB)
        dict(P_side=4, n_p=5, nq=5, ns=1, nb=20_032, Gp=12_500, b_probe=1024, eq=False),
        # Huge b > Gp (xb_cap = 128 MiB bottlenecks nb_cap; psi_c shrinks by Gp/b)
        dict(P_side=4, n_p=5, nq=5, ns=1, nb=4_096, Gp=2_048, b_probe=4096, eq=True),
        # Single-chunk n_pc == n_p with tiny nb < nb_cap
        dict(P_side=2, n_p=2, nq=2, ns=1, nb=16, Gp=512, b_probe=8, eq=False),
    ],
)
def test_w26_p0_coupled_nb_cap_exact_parity_with_route_g_host_stage0_peak_bytes(case):
    """Verify exact 0.0 B parity between plan_zeta_route_g Stage-0 working set
    and isdf.zeta_mubatch.route_g_host_stage0_peak_bytes + route_g_band_chunk_widths."""
    from gw.gflat_memory_model import plan_zeta_route_g
    from isdf.zeta_mubatch import (
        route_g_band_chunk_widths,
        route_g_host_stage0_peak_bytes,
    )

    P_side = case["P_side"]
    P_ = P_side * P_side
    n_p = case["n_p"]
    nq = case["nq"]
    ns = case["ns"]
    nb = case["nb"]
    Gp = case["Gp"]
    b_probe = case["b_probe"]
    eq = case["eq"]
    mu = max(b_probe, 4096)
    ngk = min(Gp * P_, 40_000)

    mesh = SimpleNamespace(shape={"x": P_side, "y": P_side}, size=P_)
    meta = SimpleNamespace(
        nk_tot=max(n_p, nq), nspinor=ns, n_rmu=mu, n_rmu_padded=mu,
        fft_grid=(64, 64, 64),
    )
    plan = plan_zeta_route_g(
        meta=meta, mesh_xy=mesh, n_q_selected=nq, ngkmax=ngk,
        psi_ngkmax=Gp * P_, fit_nb=nb, fit_nb_left=nb if eq else max(1, nb // 4),
        equal_windows=eq, n_col=500, n_s=40, budget_gb=60.0,
        psi_face_bytes=0.5e9, n_parent=n_p, orbit_width=1,
        factor_on_face=True, host_budget_bytes=200.0e9,
        backend="ROCM", force_source="host",
    )
    assert plan.source == "host"

    # At c_out=0, n_blk=1, Stages 1 & 2 have zero plane/cylinder terms, so
    # working_set(b_probe, 1, 0, 1) - base_sel isolates Stage 0 exactly.
    base_sel = (
        plan.breakdown["centroid faces"]
        + plan.breakdown["sphere tables"]
        + plan.breakdown.get("C factor", 0.0)
    )
    planner_s0 = plan.working_set(b_probe, 1, 0, 1) - base_sel

    n_pc = int(plan.p_chunk(b_probe))
    c_val = b_probe // P_
    nb_pad = math.ceil(nb / P_) * P_
    nb_c_1, nb_c_2 = route_g_band_chunk_widths(
        n_pc=n_pc, ns=ns, b=b_probe, ngk_l=Gp, nb_tot=nb_pad,
        equal_windows=True, psi_source="host",
    )
    rows_bytes = 2 * 16 * nq * c_val * ngk
    runtime_s0 = route_g_host_stage0_peak_bytes(
        n_src=n_p, n_pc=n_pc, ns=ns, b=b_probe, c=c_val, ngk_l=Gp, P=P_,
        nb_c_max=max(nb_c_1, nb_c_2), equal_windows=eq, rows_bytes=rows_bytes,
    )
    # route_g_host_stage0_peak_bytes includes the +1 G-pad column in d_own
    # (P * ngk_l + 1) whenever n_pc < n_src; subtract that exact pad column.
    n_lr = 1 if eq else 2
    d_own_pad = (
        16 * n_p * ns * (n_lr * c_val) * ns * 1 if n_pc < n_p else 0
    )
    assert planner_s0 == pytest.approx(float(runtime_s0 - d_own_pad), abs=1e-6)


def test_w26_p0_no_regression_on_mos2_4x4_8x8_and_80ry_73k():
    """MoS2 4x4 @ 5.5 GB, MoS2 8x8 @ 22.0 GB, and 80 Ry 73k @ 63.4 GB retain
    their exact resident + b_host_staged tiers, batch widths, and g_tile."""
    from gw.gflat_memory_model import plan_zeta_route_g

    mesh4 = SimpleNamespace(shape={"x": 2, "y": 2}, size=4)
    mesh16 = SimpleNamespace(shape={"x": 4, "y": 4}, size=16)

    # 1. MoS2 4x4 @ 5.5 GB (P=4)
    meta_4x4 = SimpleNamespace(
        nk_tot=9, nspinor=1, n_rmu=11280, n_rmu_padded=11280, fft_grid=(64, 64, 128),
    )
    p_4x4 = plan_zeta_route_g(
        meta=meta_4x4, mesh_xy=mesh4, n_q_selected=5, ngkmax=40_000,
        psi_ngkmax=80_000, fit_nb=2000, fit_nb_left=320, n_col=1200, n_s=80,
        budget_gb=5.5, psi_face_bytes=2.0 * 16.0 * 5 * 2000 * 1 * 11280 / 4.0,
        n_parent=5, orbit_width=4, factor_on_face=True,
        host_budget_bytes=51.2e9, backend="CUDA",
    )
    assert p_4x4.source == "resident"
    assert p_4x4.b_host_staged is True
    assert p_4x4.b == 76
    assert p_4x4.hwm_bytes <= 5.5e9

    # 2. MoS2 8x8 45k @ 22.0 GB (P=16)
    meta_45k = SimpleNamespace(
        nk_tot=9, nspinor=1, n_rmu=45120, n_rmu_padded=45120, fft_grid=(128, 128, 128),
    )
    p_8x8 = plan_zeta_route_g(
        meta=meta_45k, mesh_xy=mesh16, n_q_selected=5, ngkmax=151_000,
        psi_ngkmax=151_000, fit_nb=5057, fit_nb_left=1216, n_col=2000, n_s=90,
        budget_gb=22.0, psi_face_bytes=2.0 * 16.0 * 5 * 5072 * 1 * 45120 / 16.0,
        n_parent=5, orbit_width=4, factor_on_face=True,
        host_budget_bytes=51.2e9, backend="CUDA",
    )
    assert p_8x8.source == "resident"
    assert p_8x8.b_host_staged is True
    assert p_8x8.b == 1568
    assert p_8x8.g_tile > 1968
    assert p_8x8.hwm_bytes <= 22.0e9

    # 3. 80 Ry 20k-band / 73k @ 63.4 GB (P=16)
    meta_73k = SimpleNamespace(
        nk_tot=9, nspinor=1, n_rmu=73216, n_rmu_padded=73216, fft_grid=(160, 160, 128),
    )
    p_73k = plan_zeta_route_g(
        meta=meta_73k, mesh_xy=mesh16, n_q_selected=5, ngkmax=200_000,
        psi_ngkmax=200_000, fit_nb=20032, fit_nb_left=1216, n_col=2500, n_s=110,
        budget_gb=63.4, psi_face_bytes=2.0 * 16.0 * 5 * 20032 * 1 * 73216 / 16.0,
        n_parent=5, orbit_width=4, factor_on_face=True,
        host_budget_bytes=51.2e9, backend="CUDA",
    )
    assert p_73k.source == "resident"
    assert p_73k.b_host_staged is True
    assert p_73k.b == 2624
    assert p_73k.n_batch == 28
    # Wave 27G: disk-ZStore g_tile is capped by 256 MiB kReadRetainBudget (3648 <= 4096).
    assert 3000 <= p_73k.g_tile <= 4096
    assert max(73216, p_73k.n_batch * p_73k.b) * p_73k.g_tile * 16 / 16 <= (256 << 20)
    assert p_73k.hwm_bytes < 50e9


# ---------------------------------------------------------------------------
# P1: distrib_la._measured_rounds zero HOST CALLBACK & cache-clean HLO
# ---------------------------------------------------------------------------


def test_w26_p1_measured_rounds_solve_lu_no_host_callback_and_cacheable_hlo(
    monkeypatch, capsys
):
    """Boundary-band _measured_rounds on ROCm one_device solve_lu emits ZERO
    HOST CALLBACK warnings and ZERO jax.debug.callback HLO ops while accurately
    pricing every candidate round count."""
    import distrib_la

    plan_mod = importlib.import_module("distrib_la.plan")
    resolve = importlib.import_module("distrib_la.resolve")
    rc = importlib.import_module("distrib_la._result_check")
    od = importlib.import_module("distrib_la._one_device")

    mesh = _mesh2x2()
    monkeypatch.setattr(resolve, "mesh_platform", lambda _m: "ROCM")

    n, nb = 32, 8
    # Room inside the boundary band: single matrix fits one_device, while
    # analytic full-stack + face exceeds room so _measured_rounds MUST probe.
    room = int(od.one_device_bytes("solve_lu", n))
    p = distrib_la.plan(
        "solve_lu", mesh, backend="distributed", n=n,
        batched_route="auto", budget_bytes=room,
    )
    assert p.backend == "one_device"

    face = NamedSharding(mesh, P(None, "x", "y"))
    abstract = (
        jax.ShapeDtypeStruct((nb, n, n), np.complex128, sharding=face),
        jax.ShapeDtypeStruct((nb, n, n), np.complex128, sharding=face),
    )

    probed_hlos: list[str] = []
    probed_bytes: list[int] = []
    callback_calls: list = []
    orig_program_bytes = plan_mod._program_bytes

    def _spy_program_bytes(fn, abs_args):
        ex = jax.jit(fn).lower(*abs_args).compile()
        probed_hlos.append(ex.as_text())
        val = orig_program_bytes(fn, abs_args)
        probed_bytes.append(int(val))
        return val

    monkeypatch.setattr(
        jax.debug, "callback",
        lambda *a, **kw: callback_calls.append((a, kw)),
    )
    monkeypatch.setattr(plan_mod, "_program_bytes", _spy_program_bytes)
    monkeypatch.setattr(plan_mod, "_MEASURED", {})
    monkeypatch.setattr(rc, "_HOST_CALLBACK_SITES", set())
    capsys.readouterr()

    rounds = plan_mod._measured_rounds(p, abstract[0], (abstract[1],))
    err = capsys.readouterr().err

    # Confirmed we genuinely entered the boundary-band AOT compile probe loop.
    assert len(probed_hlos) >= 2
    assert rounds in (0, 1, 2)
    # Zero HOST CALLBACK warnings, zero registered fallback sites, zero debug callbacks!
    assert "HOST CALLBACK" not in err
    assert rc._HOST_CALLBACK_SITES == set()
    assert callback_calls == []
    for hlo in probed_hlos:
        for line in hlo.splitlines():
            if "custom_call_target=" in line:
                assert "callback" not in line.lower(), line
    # More rounds never requires more memory than 1 round (monotone non-increasing).
    assert probed_bytes[0] > 0
    assert probed_bytes[-1] <= probed_bytes[0]

    # Eager solve through the same plan remains numerically exact with zero warnings.
    rng = np.random.default_rng(2601)
    a_np = (
        rng.standard_normal((nb, n, n)) + 1j * rng.standard_normal((nb, n, n))
        + 10.0 * np.eye(n, dtype=np.complex128)[None]
    )
    b_np = rng.standard_normal((nb, n, n)) + 1j * rng.standard_normal((nb, n, n))
    a_sh = jax.make_array_from_callback(a_np.shape, face, lambda idx: a_np[idx])
    b_sh = jax.make_array_from_callback(b_np.shape, face, lambda idx: b_np[idx])
    x = p.batched(a_sh, b_sh)
    ref = np.stack([np.linalg.solve(a_np[q], b_np[q]) for q in range(nb)])
    np.testing.assert_allclose(np.asarray(x), ref, atol=1e-11, rtol=1e-11)
    assert "HOST CALLBACK" not in capsys.readouterr().err


def test_w26_p1_measured_rounds_eigh_single_batched_and_nested_checked_program(
    monkeypatch, capsys
):
    """_measured_rounds on one_device eigh (single & batched) emits zero HOST
    CALLBACK warnings, avoids in_checked_retry recursion, and preserves any
    enclosing distrib_la.checked_program context."""
    import distrib_la

    plan_mod = importlib.import_module("distrib_la.plan")
    resolve = importlib.import_module("distrib_la.resolve")
    rc = importlib.import_module("distrib_la._result_check")
    od = importlib.import_module("distrib_la._one_device")

    mesh = _mesh2x2()
    monkeypatch.setattr(resolve, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(plan_mod, "_MEASURED", {})
    monkeypatch.setattr(rc, "_HOST_CALLBACK_SITES", set())

    n, nb = 16, 8
    tile = NamedSharding(mesh, P("x", "y"))
    face = NamedSharding(mesh, P(None, "x", "y"))

    # 1. Single & batched one_device eigh probes run cleanly with phase='first'
    #    (no HOST CALLBACK, no infinite recursion through in_checked_retry).
    #    Use room strictly below analytic_op_bytes('eigh', n) so decide_route
    #    leaves dec.local_batch=False and forces _measured_rounds to probe via
    #    _program_bytes for BOTH single=True and single=False.
    e_room = int(od.one_device_bytes("eigh", n)) - 1
    p_eigh = plan_mod.Plan(
        op="eigh", requested="distributed", backend=plan_mod.ONE_DEVICE,
        mesh=mesh, n=n, in_sharding=tile, batch_in_sharding=face,
        requested_batched_route="auto", budget_bytes=e_room,
    )
    orig_lib_plan = plan_mod.Plan._library_plan
    monkeypatch.setattr(
        plan_mod.Plan, "_library_plan",
        lambda self: p_eigh if self is p_eigh else orig_lib_plan(self),
    )
    eigh_probe_calls: list[int] = []
    orig_pb = plan_mod._program_bytes

    def _spy_eigh_pb(fn, abs_args):
        val = orig_pb(fn, abs_args)
        eigh_probe_calls.append(int(val))
        return val

    monkeypatch.setattr(plan_mod, "_program_bytes", _spy_eigh_pb)
    callback_calls: list = []
    monkeypatch.setattr(
        jax.debug, "callback",
        lambda *a, **kw: callback_calls.append((a, kw)),
    )

    a1 = jax.ShapeDtypeStruct((n, n), np.complex128, sharding=tile)
    ab = jax.ShapeDtypeStruct((nb, n, n), np.complex128, sharding=face)

    capsys.readouterr()
    r_single = plan_mod._measured_rounds(p_eigh, a1, (), single=True)
    n_after_single = len(eigh_probe_calls)
    r_batch = plan_mod._measured_rounds(p_eigh, ab, (), single=False)
    err = capsys.readouterr().err
    assert n_after_single >= 1
    assert len(eigh_probe_calls) > n_after_single
    assert r_single in (0, 1)
    assert r_batch in (0, 1, 2)
    assert "HOST CALLBACK" not in err
    assert rc._HOST_CALLBACK_SITES == set()
    assert callback_calls == []
    monkeypatch.setattr(plan_mod, "_program_bytes", orig_pb)

    # 2. Nesting: calling boundary-band solve_lu inside an outer checked_program
    #    must preserve the outer _TRACED context and produce exact answers.
    lu_room = int(od.one_device_bytes("solve_lu", n))
    p_lu = distrib_la.plan(
        "solve_lu", mesh, backend="distributed", n=n,
        batched_route="auto", budget_bytes=lu_room,
    )
    assert p_lu.backend == "one_device"
    monkeypatch.setattr(plan_mod, "_MEASURED", {})
    outer = distrib_la.checked_program(
        lambda a, b: p_lu.batched(a, b), mesh, face, in_shardings=(face, face),
    )
    rng = np.random.default_rng(2602)
    a_np = (
        rng.standard_normal((nb, n, n)) + 1j * rng.standard_normal((nb, n, n))
        + 8.0 * np.eye(n, dtype=np.complex128)[None]
    )
    b_np = rng.standard_normal((nb, n, n)) + 1j * rng.standard_normal((nb, n, n))
    a_sh = jax.make_array_from_callback(a_np.shape, face, lambda idx: a_np[idx])
    b_sh = jax.make_array_from_callback(b_np.shape, face, lambda idx: b_np[idx])

    capsys.readouterr()
    out = outer(a_sh, b_sh)
    err2 = capsys.readouterr().err
    ref = np.stack([np.linalg.solve(a_np[q], b_np[q]) for q in range(nb)])
    np.testing.assert_allclose(np.asarray(out), ref, atol=1e-11, rtol=1e-11)
    assert "HOST CALLBACK" not in err2
    assert rc._HOST_CALLBACK_SITES == set()
