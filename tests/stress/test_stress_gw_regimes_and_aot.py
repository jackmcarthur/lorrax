"""GWJAX Glue Digital-Twin Regime Matrix, Strict AOT HBM Ceilings,
Tier-Switching Parity, and Planner Timing Regression Stress Suite.

Opt-in CPU stress suite (``@pytest.mark.stress_cpu``, ``@pytest.mark.stress``,
target total CPU runtime <= 60 s on an emulated ``2x2`` host mesh) covering:

1. ``test_stress_seven_production_regimes_planners_workspace_and_timing``:
   Declarative 7-regime digital twin (``tiny_h2_si``, ``nio_4x4x4_afm2``,
   ``fe_20x20x20_soc_fm``, ``mos2_4x4_zg``, ``mos2_8x8_60k``, ``mos2_8x8_86k``,
   ``prime_ragged_1000atom``) exercising ``build_gw_memory_plan``,
   ``plan_zeta_route_g``, ``choose_sigma_3axis_plan``, ``choose_tangential_w_layout``,
   ``resolve_tangential_recipe``, ``parent_span``, ``ConstructorCapacity``,
   ``stage_peaks_measured.json`` calibration, lazy zero-context ``cuSOLVERMp``,
   and planner timing regression gates.
2. ``test_stress_cct_fixed_floor_and_room_zero_matrix``:
   Parametric ``c_fixed / room`` and ``room = 0`` stress matrix across
   ``isdf.core._cct_column_sizing`` / CCT ``decide()``,
   ``runtime.aot_memory.check_chunk`` / ``step_up``,
   ``common.q_sweep.choose_q_batch_width``, and ``gw.ppm_tau_kernel``
   confirming zero collapse to ``width=1``, zero ``room<=0 -> None`` inversions,
   and zero silent ``TypeError``s.
3. ``test_stress_aot_hbm_ceilings_and_zero_replication``:
   Strict non-xfail JAX AOT ``.lower().compile().memory_analysis()`` ceilings,
   zero ``"donated"`` warnings, zero full-matrix HLO replication, and bounded
   compile wall-time across all 5 GWJAX/BSE hot kernels.
4. ``test_stress_tier_switching_parity_and_compile_stability``:
   Real ``P=4 (2x2)`` numerical parity across ``b_q=P=4`` vs ``1-q (room=0)``
   vs ``QHostSpill`` vs ``QDiskSpill`` in ``dyson_sym_sweep_1q`` on non-divisible
   ``N_mu=19 -> pad 20, Q=5``, resident ``C_q`` tight-room ``_factor_c_q_face``
   batched host-spill ordering, and ``memory.room`` bucket-jitter compile
   stability (``15.2 -> 15.8 GiB`` triggers 0 new compiles).
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import logging
import math
import os
import pathlib
import re
import time
import warnings
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

# Import runtime BEFORE numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

assert runtime is not None
jax.config.update("jax_enable_x64", True)

pytestmark = [pytest.mark.stress, pytest.mark.stress_cpu]

GIB = 1 << 30
MIB = 1 << 20
GB = 1e9
MONOTONICITY_BUDGETS_GB = (2.0, 6.0, 12.0, 28.7, 63.4)


@dataclasses.dataclass(frozen=True)
class RegimeSpec:
    """One canonical LORRAX production workload in the 7-regime digital twin."""

    name: str
    nk: int
    n_parent: int
    nq_irr: int
    nb_sigma: int
    nb_chi: int
    n_mu: int
    nspinor: int
    ngkmax: int
    fft_grid: tuple[int, int, int]
    kgrid: tuple[int, int, int]
    sys_dim: int
    trs_allowed: bool
    p_values: tuple[int, ...]
    budgets_gb: tuple[float, ...]
    modes: tuple[str, ...]


REGIME_MATRIX: tuple[RegimeSpec, ...] = (
    RegimeSpec(
        name="tiny_h2_si",
        nk=8,
        n_parent=4,
        nq_irr=4,
        nb_sigma=16,
        nb_chi=64,
        n_mu=128,
        nspinor=1,
        ngkmax=2048,
        fft_grid=(16, 16, 16),
        kgrid=(2, 2, 2),
        sys_dim=3,
        trs_allowed=True,
        p_values=(4,),
        budgets_gb=(28.7,),
        modes=("gn_ppm", "tangential"),
    ),
    RegimeSpec(
        name="nio_4x4x4_afm2",
        nk=64,
        n_parent=64,
        nq_irr=64,
        nb_sigma=64,
        nb_chi=800,
        n_mu=2116,
        nspinor=2,
        ngkmax=4000,
        fft_grid=(32, 32, 32),
        kgrid=(4, 4, 4),
        sys_dim=3,
        trs_allowed=False,
        p_values=(4, 16),
        budgets_gb=(4.5, 6.0, 8.0, 31.6),
        modes=("gn_ppm", "tangential"),
    ),
    RegimeSpec(
        name="fe_20x20x20_soc_fm",
        nk=8000,
        n_parent=641,
        nq_irr=641,
        nb_sigma=20,
        nb_chi=120,
        n_mu=1198,
        nspinor=2,
        ngkmax=4000,
        fft_grid=(24, 24, 24),
        kgrid=(20, 20, 20),
        sys_dim=3,
        trs_allowed=False,
        p_values=(16, 36),
        budgets_gb=(6.0, 28.7, 63.4),
        modes=("gn_ppm", "tangential"),
    ),
    RegimeSpec(
        name="mos2_4x4_zg",
        nk=9,
        n_parent=5,
        nq_irr=5,
        nb_sigma=200,
        nb_chi=1264,
        n_mu=11280,
        nspinor=1,
        ngkmax=40000,
        fft_grid=(64, 64, 64),
        kgrid=(3, 3, 1),
        sys_dim=2,
        trs_allowed=True,
        p_values=(4, 16, 36),
        budgets_gb=(28.7, 63.4),
        modes=("gn_ppm", "tangential"),
    ),
    RegimeSpec(
        name="mos2_8x8_60k",
        nk=9,
        n_parent=5,
        nq_irr=5,
        nb_sigma=960,
        nb_chi=20032,
        n_mu=60000,
        nspinor=1,
        ngkmax=200000,
        fft_grid=(160, 160, 128),
        kgrid=(3, 3, 1),
        sys_dim=2,
        trs_allowed=True,
        p_values=(16, 36),
        budgets_gb=(28.7, 63.4),
        modes=("gn_ppm",),
    ),
    RegimeSpec(
        name="mos2_8x8_86k",
        nk=9,
        n_parent=5,
        nq_irr=5,
        nb_sigma=1216,
        nb_chi=20032,
        n_mu=86910,
        nspinor=1,
        ngkmax=200000,
        fft_grid=(160, 160, 128),
        kgrid=(3, 3, 1),
        sys_dim=2,
        trs_allowed=True,
        p_values=(16, 36, 64),
        budgets_gb=(28.7, 63.4),
        modes=("gn_ppm",),
    ),
    RegimeSpec(
        name="prime_ragged_1000atom",
        nk=17,
        n_parent=17,
        nq_irr=17,
        nb_sigma=32,
        nb_chi=137,
        n_mu=1021,
        nspinor=2,
        ngkmax=8191,
        fft_grid=(36, 36, 36),
        kgrid=(17, 1, 1),
        sys_dim=3,
        trs_allowed=False,
        p_values=(4, 16),
        budgets_gb=MONOTONICITY_BUDGETS_GB,
        modes=("gn_ppm", "tangential"),
    ),
)

_GIANT_1000ATOM_SPEC = RegimeSpec(
    name="prime_ragged_1000atom_200k",
    nk=1,
    n_parent=1,
    nq_irr=1,
    nb_sigma=2000,
    nb_chi=60000,
    n_mu=200000,
    nspinor=1,
    ngkmax=200000,
    fft_grid=(160, 160, 160),
    kgrid=(1, 1, 1),
    sys_dim=3,
    trs_allowed=True,
    p_values=(144, 576),
    budgets_gb=(28.7, 63.4),
    modes=("gn_ppm",),
)


# ---------------------------------------------------------------------------
# Shared lightweight helpers (100% self-contained)
# ---------------------------------------------------------------------------


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(
            f"requires >= 4 host devices for 2x2 mesh, got {len(devs)}; "
            "set XLA_FLAGS='--xla_force_host_platform_device_count=4'"
        )
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _fake_mesh(p: int) -> SimpleNamespace:
    side = math.isqrt(int(p))
    assert side * side == int(p), f"expected square P, got {p}"
    return SimpleNamespace(
        shape={"x": side, "y": side},
        size=int(p),
        axis_names=("x", "y"),
        devices=np.empty((side, side), dtype=object),
        local_devices=tuple(range(min(int(p), 4))),
    )


def _sds(mesh: Mesh, shape, spec, dtype=jnp.complex128):
    return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, spec))


def _donated_warnings(caught) -> list[str]:
    return [str(w.message) for w in caught if "donated" in str(w.message).lower()]


def _kconv_context(mesh: Mesh):
    """Use native GPU/host kconv when available; fall back to ``xla_reference`` on FFI-less CPU."""
    from ffi import fft as ffi_fft

    if mesh.devices.flat[0].platform != "cpu":
        return contextlib.nullcontext()
    try:
        from ffi.gate import probe_target

        if probe_target("lorrax_mklfft_gw_conv", "cpu").usable:
            return contextlib.nullcontext()
    except Exception:  # noqa: BLE001
        pass
    return ffi_fft.xla_reference()


def _make_hermitian_psd(rng: np.random.Generator, n: int) -> np.ndarray:
    u, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    evals = np.linspace(5.0, 0.5, n, dtype=np.float64)
    mat = (u * evals[None, :]) @ u.conj().T
    return (0.5 * (mat + mat.conj().T)).astype(np.complex128)


def _pad_square_np(arr: np.ndarray, n_pad: int) -> np.ndarray:
    pad = int(n_pad) - int(arr.shape[-1])
    if pad <= 0:
        return np.array(arr, copy=True)
    widths = [(0, 0)] * (arr.ndim - 2) + [(0, pad), (0, pad)]
    return np.pad(arr, widths, mode="constant", constant_values=0.0)


def _build_cct_fixture(mesh: Mesh, *, n_centroids: int = 64, seed: int = 3505):
    """Build a minimal valid 2x2 ``CentroidKUnfoldPlan`` + wavefunctions for CCT sizing tests."""
    from common.collectives import device_put_process_local
    from common.grouped_layout import build_square_grouped_shard_layout
    from distrib_la import gemm_plan
    from gw.centroid_k_unfold import CentroidKUnfoldPlan

    kgrid = (2, 2, 1)
    nk, np_, nb, ns = 4, 2, 6, 1
    rng = np.random.default_rng(seed)
    labels = np.arange(n_centroids)
    layout = build_square_grouped_shard_layout(labels, (2, 2))
    mu = layout.axis.n_padded
    sym_perm = layout.axis.pack_permutations_host(np.tile(np.arange(n_centroids), (2, 1)))
    wraps = np.zeros((2, mu, 3), dtype=np.float64)
    irr = np.array([0, 1, 0, 1], dtype=np.int32)
    sym = np.array([0, 0, 1, 1], dtype=np.int32)
    kp = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    u = np.ones((nk, 1, 1), dtype=np.complex128)
    plan = CentroidKUnfoldPlan(mesh, layout, irr, sym, sym_perm, wraps, kp, u, 2, ns)

    psi_np = rng.standard_normal((np_, ns, mu, nb)) + 1j * rng.standard_normal((np_, ns, mu, nb))
    psi_np[:, :, ~layout.axis.active_mask, :] = 0.0
    pm = device_put_process_local(psi_np, NamedSharding(mesh, P(None, None, "x", "y")))
    pn = device_put_process_local(
        psi_np.transpose(0, 3, 1, 2), NamedSharding(mesh, P(None, "x", None, "y"))
    )
    wt = np.ones((nb,), dtype=np.float64)
    gemm = gemm_plan(
        mesh, m=ns * mu, n=ns * mu, k=nb, nq=np_, dtype=np.complex128, layout="face", warmup=False
    )
    rows = np.arange(nk, dtype=np.int32)
    return dict(
        kgrid=kgrid, nk=nk, np_=np_, nb=nb, ns=ns, mu=mu,
        plan=plan, pm=pm, pn=pn, wt=wt, gemm=gemm, rows=rows,
    )


def _run_cct_decide_probe(
    fx: dict,
    mesh: Mesh,
    *,
    room_bytes: int,
    c_fixed_bytes: int,
    c_col_bytes: int,
    monkeypatch,
) -> tuple[int, int, list[int]]:
    """Run real ``isdf.core.c_q_from_psi_sm`` CCT ``decide()`` against a simulated XLA curve."""
    from ffi import fft as ffi_fft
    from isdf import core as isdf_core
    from lxkit import memory
    from runtime import aot_memory as _aot_mem

    probed_widths: list[int] = []
    plan = fx["plan"]

    class _FakeCompiled:
        def __init__(self, w: int):
            self.w = int(w)

        def __call__(self, *_a, **_kw):
            return self.w

    class _FakeLowered:
        def __init__(self, w: int):
            self.w = int(w)

        def compile(self):
            return _FakeCompiled(self.w)

    class _FakeRun:
        def __init__(self, w: int):
            self.w = int(w)

        def lower(self, *_a, **_kw):
            return _FakeLowered(self.w)

    def _fake_program(_plan, _kg, _gemm, _ms, _dt, _nq, _hp, w, **_kw):
        probed_widths.append(int(w))
        nt, eff_w = plan.cct_column_shape(int(w))
        meta = {
            "tiles": int(nt),
            "width": int(eff_w),
            "requested_width": int(w),
            "sharding": NamedSharding(mesh, P(None, "x", "y")),
        }
        return _FakeRun(int(eff_w)), None, meta

    saved_cache = dict(isdf_core._isdf_pipeline_cache)
    saved_futs = dict(isdf_core._isdf_ahead_futures)
    try:
        isdf_core._isdf_pipeline_cache.clear()
        isdf_core._isdf_ahead_futures.clear()
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(memory, "room", lambda **_kw: int(room_bytes))
            mp_ctx.setattr(memory, "admit", lambda *_a, **_kw: None)
            mp_ctx.setattr(isdf_core, "_c_q_parent_program", _fake_program)
            mp_ctx.setattr(
                _aot_mem,
                "compiled_new_bytes",
                lambda exe: int(c_fixed_bytes + c_col_bytes * int(exe.w)),
            )
            with ffi_fft.xla_reference():
                chosen_w = int(
                    isdf_core.c_q_from_psi_sm(
                        fx["pm"],
                        fx["pn"],
                        fx["wt"],
                        fx["wt"],
                        k_unfold_plan=plan,
                        kgrid=fx["kgrid"],
                        mesh_xy=mesh,
                        gemm=fx["gemm"],
                        q_rows=fx["rows"],
                        return_q_host_spill=False,
                    )
                )
        nt_chosen, _ = plan.cct_column_shape(chosen_w)
        return chosen_w, int(nt_chosen), probed_widths
    finally:
        isdf_core._isdf_pipeline_cache.clear()
        isdf_core._isdf_pipeline_cache.update(saved_cache)
        isdf_core._isdf_ahead_futures.clear()
        isdf_core._isdf_ahead_futures.update(saved_futs)


# ---------------------------------------------------------------------------
# 1. Seven Production Regimes: Planners, Workspace, Calibration & Timing
# ---------------------------------------------------------------------------


@pytest.mark.stress
@pytest.mark.stress_cpu
def test_stress_seven_production_regimes_planners_workspace_and_timing(monkeypatch):
    """7 canonical LORRAX workloads across real P and budgets + calibration + timing gate."""
    from common import gpu_utils, memory_plan as mp
    from common.fft_helpers import klead_unfold_scratch_bytes
    from common.mtxel_sweep import SweepGeometry, kinetic_operator, plan_sweep
    from distrib_la import _cusolvermp
    from gw import (
        stage_inventory as inv,
        tangential_capacity as tcap,
        tangential_constructor as tcon,
        tangential_execution as texec,
        tangential_recipe as trec,
    )
    from gw.cd.sigma import knot_chunk
    from gw.gflat_memory_model import loader_band_chunk, plan_zeta_route_g
    from gw.mpa.sigma_tangential import choose_tangential_w_layout
    from gw.ppm_tau_kernel import (
        _tangential_micro_row_bytes,
        choose_sigma_3axis_plan,
        sigma_pass_bytes,
    )
    from gw.qsgw_density import plan_density_scan
    from gw.response_bank import parent_span
    from gw.screening import tangential_coulomb_roots_resident_peak
    from gw.subtile_stream import plan_windows, select_subtile_2d_grid
    from isdf.route_g import route_g_band_chunk_widths
    from lxkit import memory as lx_mem
    from runtime.padding import padded_axis
    from runtime.tiles import tile_units

    mesh4 = _mesh2x2()
    assert len(REGIME_MATRIX) == 7
    assert _cusolvermp.has_context(mesh4, col_major=False) is False
    assert _cusolvermp.has_context(mesh4, col_major=True) is False

    # Warm lazy planner imports once before measuring steady-state planner latency.
    _ = mp.build_gw_memory_plan(
        nk=4, n_parent=2, nq_irr=2, nb_sigma=8, nb_chi=16, n_mu=32, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=28.7 * GB, limit_bytes=32.0 * GB, total_bytes=40.0 * GB,
        backend="CUDA", ngkmax=256, compute_mode="gn_ppm", sys_dim=3,
        fft_grid=(8, 8, 8), kgrid=(2, 2, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )

    # ---- Sweep all 7 canonical regimes (+ 1000-atom 200k companion) and record timings ----
    plans: dict[tuple[str, int, float, str], mp.MemoryPlan] = {}
    plan_latencies_ms: list[tuple[str, float]] = []
    sweep_t0 = time.perf_counter()
    for spec in (*REGIME_MATRIX, _GIANT_1000ATOM_SPEC):
        for p in spec.p_values:
            side = math.isqrt(p)
            for bg in spec.budgets_gb:
                for mode in spec.modes:
                    tp0 = time.perf_counter()
                    pl = mp.build_gw_memory_plan(
                        nk=spec.nk,
                        n_parent=spec.n_parent,
                        nq_irr=spec.nq_irr,
                        nb_sigma=spec.nb_sigma,
                        nb_chi=spec.nb_chi,
                        n_mu=spec.n_mu,
                        nspinor=spec.nspinor,
                        mesh_shape=(side, side),
                        budget_bytes=bg * GB,
                        limit_bytes=bg * 1.12 * GB,
                        total_bytes=bg * 1.25 * GB,
                        backend="CUDA",
                        ngkmax=spec.ngkmax,
                        compute_mode=mode,
                        sys_dim=spec.sys_dim,
                        fft_grid=spec.fft_grid,
                        kgrid=spec.kgrid,
                        trs_allowed=spec.trs_allowed,
                        persist_w0=True,
                        write_zeta_file=False,
                    )
                    dt_ms = (time.perf_counter() - tp0) * 1e3
                    plans[(spec.name, p, bg, mode)] = pl
                    plan_latencies_ms.append((f"{spec.name}/P{p}/{bg}G/{mode}", dt_ms))
    total_sweep_s = time.perf_counter() - sweep_t0
    mean_plan_ms = sum(ms for _, ms in plan_latencies_ms) / max(1, len(plan_latencies_ms))
    slowest_label, slowest_ms = max(plan_latencies_ms, key=lambda item: item[1])

    assert total_sweep_s < 8.0, f"7-regime planner sweep took {total_sweep_s:.2f}s >= 8.0s"
    assert mean_plan_ms < 100.0, (
        f"mean planner latency {mean_plan_ms:.1f} ms >= 100 ms (slowest={slowest_label}: {slowest_ms:.1f} ms)"
    )
    assert slowest_ms < 500.0, f"single plan stall: {slowest_label} took {slowest_ms:.1f} ms"
    assert _cusolvermp.has_context(mesh4, col_major=False) is False
    assert _cusolvermp.has_context(mesh4, col_major=True) is False

    def _routes(plan: mp.MemoryPlan) -> dict[str, mp.RouteEstimate]:
        return {r.op.split(" ", 1)[0]: r for r in plan.routes}

    def _a100_scratch(kgrid, ns, fused_w=True):
        return lambda pairs: klead_unfold_scratch_bytes(
            kgrid, ns, int(pairs), optin=163840, fused_w=fused_w
        )

    # ---- Regime 1: tiny_h2_si (protects small systems from I/O regression) ----
    for mode in ("gn_ppm", "tangential"):
        pl_tiny = plans[("tiny_h2_si", 4, 28.7, mode)]
        rt_tiny = _routes(pl_tiny)
        assert pl_tiny.peak_bytes < 2.0 * GB, (mode, pl_tiny.peak_bytes / GB)
        assert rt_tiny["coulomb_sqrt"].route == "local-batch", (mode, rt_tiny)
        assert rt_tiny["sample_dyson"].route == "local-batch", (mode, rt_tiny)
        if mode == "tangential":
            assert rt_tiny["gram_reduction"].route == "local-batch", rt_tiny
        for forbidden_policy in ("host-staged", "QDiskSpill", "DiskPoleSource", "disk-ZStore", "disk-V"):
            assert forbidden_policy not in pl_tiny.host_policies, (mode, pl_tiny.host_policies)
    meta_tiny = SimpleNamespace(nk_tot=8, nspinor=1, n_rmu=128, n_rmu_padded=128, fft_grid=(16, 16, 16))
    zp_tiny = plan_zeta_route_g(
        meta=meta_tiny, mesh_xy=_fake_mesh(4), n_q_selected=4, ngkmax=2048, psi_ngkmax=2048,
        fit_nb=64, fit_nb_left=16, n_col=64, n_s=16, budget_gb=28.7,
        psi_face_bytes=16.0 * 4 * 64 * 128 / 4.0, n_parent=4, orbit_width=1,
        factor_on_face=True, host_budget_bytes=51.2 * GB, backend="CUDA",
    )
    assert zp_tiny.source == "resident"
    assert zp_tiny.b_host_staged is False
    assert zp_tiny.placement == "host"

    # ---- Regime 2: nio_4x4x4_afm2 ----
    for bg in (4.5, 6.0):
        for mode in ("gn_ppm", "tangential"):
            pl_nio = plans[("nio_4x4x4_afm2", 4, bg, mode)]
            rt_nio = _routes(pl_nio)
            assert rt_nio["coulomb_sqrt"].route == "local-batch", (bg, mode, rt_nio)
            assert rt_nio["sample_dyson"].route == "local-batch", (bg, mode, rt_nio)
    for p_nio in (4, 16):
        for bg_nio in (4.5, 6.0, 8.0, 31.6):
            for mode in ("gn_ppm", "tangential"):
                pl_n = plans[("nio_4x4x4_afm2", p_nio, bg_nio, mode)]
                assert pl_n.peak_bytes <= bg_nio * GB, (
                    f"NiO P={p_nio} B={bg_nio}G {mode}: peak={pl_n.peak_bytes / GB:.2f}G > {bg_nio}G "
                    f"[{pl_n.peak_stage.name}: {pl_n.peak_stage.bottleneck}]"
                )
    # Guard against the cct_psi + fac_core_loc non-monotonicity across nb_chi=(256, 800, 1024) at 4.5 GB.
    for nb_chk in (256, 800, 1024):
        pl_nb = mp.build_gw_memory_plan(
            nk=64, n_parent=64, nq_irr=64, nb_sigma=64, nb_chi=nb_chk, n_mu=2116, nspinor=2,
            mesh_shape=(2, 2), budget_bytes=4.5 * GB, limit_bytes=5.0 * GB, total_bytes=6.0 * GB,
            backend="CUDA", ngkmax=4000, compute_mode="gn_ppm", sys_dim=3,
            fft_grid=(32, 32, 32), kgrid=(4, 4, 4), trs_allowed=False,
            persist_w0=True, write_zeta_file=False,
        )
        assert pl_nb.peak_bytes <= 4.5 * GB, (nb_chk, pl_nb.peak_bytes / GB, pl_nb.peak_stage)

    # Zero-context local-batch resident peak bounds at 4.5 GB T2.
    m_nio = 16.0 * 2116.0 * 2116.0 / 4.0
    eff_nio = inv.effective_linalg_resident_peak(
        psi_dev_bytes=0.0, faces_bytes=0.87 * GB, m_bytes=m_nio,
        n_q=64, ranks=4, is_cuda=True, ctx_bytes=3.6 * GB,
        linalg="auto", tiles_mesh=True, budget_bytes=4.5 * GB,
    )
    assert eff_nio < 4.5 * GB, f"NiO T2 effective_linalg_resident_peak={eff_nio / GB:.2f} GB"
    _, _, root_peak_nio = tangential_coulomb_roots_resident_peak(
        n_mu=2116, n_q=64, ranks=4, F_bytes=0.87 * GB, lu_ws_bytes=2.15 * GB,
        contexts_bytes=3.6 * GB, linalg="auto", budget_bytes=4.5 * GB,
    )
    assert root_peak_nio < 4.5 * GB, f"NiO T2 tangential_coulomb_roots={root_peak_nio / GB:.2f} GB"

    # NiO CCT under c_fixed=2.83 GB > room=2.42 GB: NEVER collapses to width=1 (tiles <= 60, NOT 1058!).
    # Exact NiO column geometry: mu=2116 -> 1058 local cols/rank, per_column_min ~ 9.75 MB/col.
    nio_fx = _build_cct_fixture(mesh4, n_centroids=2116, seed=3502)
    nio_w, nio_tiles, nio_probed = _run_cct_decide_probe(
        nio_fx, mesh4,
        room_bytes=2_420_000_000,
        c_fixed_bytes=2_830_000_000,
        c_col_bytes=10_000_000,
        monkeypatch=monkeypatch,
    )
    assert 1 not in nio_probed, f"NiO CCT probed width=1: {nio_probed}"
    assert nio_w >= 20, f"NiO CCT collapsed to width={nio_w} (probed={nio_probed})"
    assert nio_tiles <= 60, f"NiO CCT tile explosion: tiles={nio_tiles} (expected <= 60, not 1058!)"

    # NiO sigma_pass_bytes positive & bounded; _tangential_micro_row_bytes exact.
    nio_sig = sigma_pass_bytes(
        nk=64, n_parent=64, n_w=64, nb=800, nb_sig=64, n_rmu=2116, ns=2, px=2, py=2,
        partner=1, static=False, R=1058, passes=1, sum_layout="axis",
        stores_rows_in_kernel=False, fused_w=True, conj_on_load=True, scratch=lambda _r: 0,
    )
    assert nio_sig["new"] > 0.0 and nio_sig["stored_rows"] <= 1058
    nio_micro = _tangential_micro_row_bytes(
        nk=64, n_w=64, ns=2, nu=1058, n_parent=64, partner=1, fused_w=True, static=False
    )
    assert nio_micro == pytest.approx(16.0 * 1058.0 * (3 * 64 * 4 + 2 * 64))

    # ---- Regime 3: fe_20x20x20_soc_fm ----
    for p_fe_chk in (16, 36):
        for bg_fe_chk in (6.0, 28.7, 63.4):
            for mode_fe_chk in ("gn_ppm", "tangential"):
                pl_fe = plans[("fe_20x20x20_soc_fm", p_fe_chk, bg_fe_chk, mode_fe_chk)]
                assert pl_fe.peak_bytes <= bg_fe_chk * GB, (
                    f"Fe P={p_fe_chk} B={bg_fe_chk}G {mode_fe_chk}: peak={pl_fe.peak_bytes / GB:.2f}G "
                    f"[{pl_fe.peak_stage.name}: {pl_fe.peak_stage.bottleneck}]"
                )
    # 3a. resolve_tangential_recipe bit-identical across budgets 6..63.4 GB and P=4..64.
    enk_fe = np.array([[-1.0, 0.0, 0.02, 1.5]], dtype=np.float64)
    occ_fe = np.array([[1.0, 0.5, 0.5, 0.0]], dtype=np.float64)
    recipe_keys = ("imaginary_width", "infinity_width", "line_direction_cap", "pole_budget", "recipe_hash")
    fe_baseline = None
    for mem_gb in (6.0, 28.7, 63.4):
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(gpu_utils, "device_budget_bytes", lambda gb=mem_gb: gb * GB)
            mp_ctx.setattr(lx_mem, "room", lambda bucketed=False, gb=mem_gb: int(0.85 * gb * GB))
            for p_fe in (4, 16, 36, 64):
                wfns_fe = SimpleNamespace(
                    enk=enk_fe, occ=occ_fe,
                    slices=SimpleNamespace(b0=0, b4_logical=4, sigma_sum=slice(0, 4), sigma=slice(1, 3)),
                )
                meta_fe = SimpleNamespace(nspinor=1, n_rmu=1198, nk_tot=8000)
                meta_fe.tangential_census = dict(
                    energy_sha256=hashlib.sha256(enk_fe.tobytes()).hexdigest(),
                    occupation_sha256=hashlib.sha256(occ_fe.tobytes()).hexdigest(),
                    occupation_source="metallic",
                    trs_allowed=False,
                    active_electrons=8.0,
                    cell_volume_bohr3=1000.0,
                    gap_ev=0.0,
                    mu_ry=0.01,
                    logical_band_count=4,
                    partial_at_mu=True,
                    response_transition_span_ry=2.0,
                )
                cfg_fe = SimpleNamespace(
                    sys_dim=3,
                    bispinor=False,
                    sigma=SimpleNamespace(
                        w_model="tangential",
                        w_accuracy="compact",
                        regularization_ev=0.5,
                        w_support_sites_ev="",
                    ),
                )
                rec_fe = trec.resolve_tangential_recipe(
                    cfg_fe, wfns_fe, meta_fe, mesh_xy=_fake_mesh(p_fe),
                    occupation_state=SimpleNamespace(f_kn=occ_fe),
                    print_fn=lambda *_a, **_kw: None,
                    support_reads_ev=[-10.0, 10.0],
                    required_reads_ev=[-8.0, 8.0],
                )
                sig_fe = tuple(rec_fe[k] for k in recipe_keys)
                if fe_baseline is None:
                    fe_baseline = sig_fe
                else:
                    assert sig_fe == fe_baseline, (mem_gb, p_fe, fe_baseline, sig_fe)

    # 3b. choose_sigma_3axis_plan avoids O(N_k) cliffs across 6.0 / 28.7 / 63.4 GB.
    fe_cuts = list(range(16, 145, 16)) + [156] + list(range(172, 300, 16))
    for bg_fe, expected_layout in ((6.0, "local"), (28.7, "axis"), (63.4, "axis")):
        fe_3a = choose_sigma_3axis_plan(
            nk=8000, n_parent=641, n_w=641, n_mu=1200, nb=120, nb_sig=20, ns=2, kmax=1200,
            mesh_xy=_fake_mesh(16), kgrid=(20, 20, 20), budget_bytes=bg_fe * GB,
            row_cuts=fe_cuts, col_cuts=fe_cuts,
            scratch_fn=_a100_scratch((20, 20, 20), 2),
        )
        assert fe_3a["w_layout"] == expected_layout, (bg_fe, fe_3a)
        assert fe_3a["peak_bytes"] <= 0.85 * bg_fe * GB, (bg_fe, fe_3a)
        if bg_fe >= 28.7:
            assert fe_3a["slab_grid"] == (1, 1), (bg_fe, fe_3a)

    # 3c. _tangential_micro_row_bytes uses n_parent=641, NOT nk=8000.
    fe_micro = _tangential_micro_row_bytes(
        nk=8000, n_w=641, ns=2, nu=300, n_parent=641, partner=1, fused_w=True, static=False
    )
    assert fe_micro == pytest.approx(16.0 * 300.0 * (3 * 641 * 4 + 2 * 641))
    assert fe_micro < 0.25 * (16.0 * 4.0 * (2 * 641 + 8000) * 300.0)

    # 3d. choose_tangential_w_layout: allows local when nq >= P and forbids when nq < P.
    mesh16 = _fake_mesh(16)
    w_fe_ge, _ = choose_tangential_w_layout(
        641, 1200, 1200, mesh_xy=mesh16, budget_bytes=6.0 * GB, linalg="auto", factor_components=1, prefer_axis=True
    )
    assert w_fe_ge == "local"
    w_fe_lt, _ = choose_tangential_w_layout(
        12, 4096, 256, mesh_xy=mesh16, budget_bytes=120e6, linalg="auto", factor_components=1, prefer_axis=True
    )
    assert w_fe_lt == "face", f"nq=12 < P=16 must never pick 'local', got {w_fe_lt!r}"

    # 3e. parent_span scales cleanly on prime Q=641 across P=4..64 and budgets.
    for p_ps in (4, 16, 36, 64):
        sp_seq = [
            parent_span(641, layer=p_ps, parent_bytes=16 * MIB, fixed_bytes=0, room_bytes=gb * GIB)
            for gb in (6.0, 28.7, 63.4)
        ]
        assert all(p_ps <= s <= 641 for s in sp_seq), (p_ps, sp_seq)
        assert sp_seq == sorted(sp_seq), (p_ps, sp_seq)

    # ---- Regime 4: mos2_4x4_zg ----
    # 1N/4N/9N-40G (P=4, 16, 36 at 28.7 GB) strictly <= budget; 4N-40G < 28.7 GB; smooth drop P=4 -> 16 -> 36.
    for mode in ("gn_ppm", "tangential"):
        for p_m4 in (4, 16, 36):
            for bg_m4 in (28.7, 63.4):
                pl_m4 = plans[("mos2_4x4_zg", p_m4, bg_m4, mode)]
                assert pl_m4.peak_bytes <= bg_m4 * GB, (
                    f"MoS2 4x4 P={p_m4} B={bg_m4}G {mode}: peak={pl_m4.peak_bytes / GB:.2f}G "
                    f"[{pl_m4.peak_stage.name}: {pl_m4.peak_stage.bottleneck}]"
                )
        assert plans[("mos2_4x4_zg", 16, 28.7, mode)].peak_bytes < 28.7 * GB
        for bg_m4 in (28.7, 63.4):
            seq_m4 = [plans[("mos2_4x4_zg", p_m4, bg_m4, mode)].peak_bytes for p_m4 in (4, 16, 36)]
            assert seq_m4[0] >= seq_m4[1] >= seq_m4[2], (mode, bg_m4, [v / GB for v in seq_m4])
            assert seq_m4[2] < seq_m4[0], (mode, bg_m4, [v / GB for v in seq_m4])

    # nq=5 < P=16 must NOT pick 'local'.
    w_m4, _ = choose_tangential_w_layout(
        5, 11280, 1200, mesh_xy=mesh16, budget_bytes=1.0 * GB, linalg="auto", factor_components=1, prefer_axis=True
    )
    assert w_m4 != "local" and w_m4 == "face", f"MoS2 4x4 (nq=5, P=16) picked {w_m4!r}"

    # constructor.plan + _restored_ledger_room does NOT double-charge live Q_work / constructor panels.
    meta_m4 = SimpleNamespace(nk_tot=5, nspinor=1, n_rmu=11280, n_rmu_padded=11280)
    bud_m4, base_m4 = int(28.7 * GB), int(3.0 * GB)
    ledger_m4 = trec.CapacityLedger(meta_m4, mesh_xy=mesh16, device_budget_bytes=bud_m4, baseline_bytes=base_m4)
    ledger_m4.live_stages = ()
    q_work_bytes = int(5 * 16 * 11280 * 512 // 16)
    ledger_m4.room_bytes = bud_m4 - base_m4 - q_work_bytes
    ctor_cap = tcap.ConstructorCapacity(meta_m4, None, mesh_xy=mesh16, ledger=ledger_m4, upstream=(), execution="local")
    ctor_cap.batch_width = 5
    with tcon._restored_ledger_room(ledger_m4, q_work_bytes):
        assert ledger_m4.room_bytes == bud_m4 - base_m4
        row_m4 = ctor_cap.plan(512, phase="reduction", runs_in="spole.gram_reduction")
    assert ledger_m4.room_bytes == bud_m4 - base_m4 - q_work_bytes
    assert row_m4["available_device_bytes_per_rank"] == bud_m4 - base_m4, (
        "constructor.plan double-charged live Q_work panels against available device bytes"
    )
    assert row_m4["device_budget_status"] == "PASS"
    # Exhausted room_bytes=0 must stay 0 (never artificially inflated).
    ledger_m4.room_bytes = 0
    with tcon._restored_ledger_room(ledger_m4, q_work_bytes):
        assert ledger_m4.room_bytes == 0
    assert texec.staged_face_batch_width is not None

    # ---- Regimes 5 & 6: mos2_8x8_60k & mos2_8x8_86k ----
    # 4M eigh boundary: 60k fits 16x40GB; 86.9k exceeds 16x40GB and fits 36x40GB & 16x80GB.
    pl_60k_16_40 = plans[("mos2_8x8_60k", 16, 28.7, "gn_ppm")]
    pl_60k_16_80 = plans[("mos2_8x8_60k", 16, 63.4, "gn_ppm")]
    pl_60k_36_40 = plans[("mos2_8x8_60k", 36, 28.7, "gn_ppm")]
    pl_86k_16_40 = plans[("mos2_8x8_86k", 16, 28.7, "gn_ppm")]
    pl_86k_36_40 = plans[("mos2_8x8_86k", 36, 28.7, "gn_ppm")]
    pl_86k_16_80 = plans[("mos2_8x8_86k", 16, 63.4, "gn_ppm")]
    pl_86k_64_80 = plans[("mos2_8x8_86k", 64, 63.4, "gn_ppm")]

    assert pl_60k_16_40.peak_bytes <= 28.7 * GB and (pl_60k_16_40.min_square_p or 0) <= 16
    assert pl_86k_16_40.peak_bytes > 28.7 * GB and (pl_86k_16_40.min_square_p or 0) > 16
    assert pl_86k_36_40.peak_bytes <= 28.7 * GB and (pl_86k_36_40.min_square_p or 0) <= 36
    assert pl_86k_16_80.peak_bytes <= 63.4 * GB and (pl_86k_16_80.min_square_p or 0) <= 16

    # plan_zeta_route_g respects <= 256 MiB face cap and hwm <= budget.
    for nmu_8 in (60000, 86910):
        for p_8, bg_8 in ((16, 28.7), (16, 63.4), (36, 28.7), (36, 63.4)):
            mu_pad = -(-nmu_8 // p_8) * p_8
            meta_8 = SimpleNamespace(nk_tot=9, nspinor=1, n_rmu=nmu_8, n_rmu_padded=mu_pad, fft_grid=(160, 160, 128))
            zp_8 = plan_zeta_route_g(
                meta=meta_8, mesh_xy=_fake_mesh(p_8), n_q_selected=5, ngkmax=200000, psi_ngkmax=200000,
                fit_nb=20032, fit_nb_left=1216, n_col=2500, n_s=110, budget_gb=bg_8,
                psi_face_bytes=16.0 * 5 * 20032 * mu_pad / p_8, n_parent=5, orbit_width=4,
                factor_on_face=True, host_budget_bytes=51.2 * GB, backend="CUDA",
            )
            face_tile_b = max(mu_pad, zp_8.n_batch * zp_8.b) * zp_8.g_tile * 16 / p_8
            assert face_tile_b <= (256 * MIB) + 1.0, (nmu_8, p_8, bg_8, face_tile_b / MIB)
            assert zp_8.hwm_bytes <= bg_8 * GB, (nmu_8, p_8, bg_8, zp_8.hwm_bytes / GB)

    # SubTile2D headroom <= 0.84 * B where headroom-satisfiable, and direct select_subtile_2d_grid cap.
    for pl_sub, bg_sub in ((pl_60k_16_80, 63.4), (pl_60k_36_40, 28.7), (pl_86k_16_80, 63.4), (pl_86k_64_80, 63.4)):
        sig_st = next(s for s in pl_sub.stages if "Self-energy" in s.name)
        assert "sub-tiles" in sig_st.bottleneck, (pl_sub.mesh_shape, bg_sub, sig_st)
        assert sig_st.peak_bytes <= 0.84 * bg_sub * GB, (pl_sub.mesh_shape, bg_sub, sig_st.peak_bytes / GB)
    sel_84 = select_subtile_2d_grid(
        local_rows=86910 // 4,
        local_cols=86910 // 4,
        need_bytes_fn=lambda sr, sc: 60.0 * GB * (sr / (86910 // 4)) * (sc / (86910 // 4)),
        room_bytes=55.0 * GB,
        safety=0.90,
        headroom_target_bytes=0.84 * 55.0 * GB,
        max_slabs=16,
        ns=1,
    )
    assert sel_84 is not None
    assert 60.0 * GB * (sel_84[2] / (86910 // 4)) * (sel_84[3] / (86910 // 4)) <= 0.84 * 55.0 * GB

    # Zero O(P) scaling explosion up to P=576.
    peaks_86k_p = []
    for p_hi in (64, 144, 576):
        s_hi = math.isqrt(p_hi)
        pl_hi = mp.build_gw_memory_plan(
            nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=86910, nspinor=1,
            mesh_shape=(s_hi, s_hi), budget_bytes=63.4 * GB, limit_bytes=75.0 * GB, total_bytes=85.0 * GB,
            backend="CUDA", ngkmax=200000, compute_mode="gn_ppm", sys_dim=2,
            fft_grid=(160, 160, 128), kgrid=(3, 3, 1), trs_allowed=True,
            persist_w0=True, write_zeta_file=False,
        )
        peaks_86k_p.append(pl_hi.peak_bytes)
    assert peaks_86k_p[2] <= peaks_86k_p[1] <= peaks_86k_p[0], [v / GB for v in peaks_86k_p]
    assert peaks_86k_p[2] < 20.0 * GB, f"O(P) explosion at P=576: {peaks_86k_p[2] / GB:.2f} GB"

    # ---- Regime 7: prime_ragged_1000atom (divisibility, non-starvation, monotonicity) ----
    # 7a. Divisibility & exact disjoint coverage on prime/non-divisible dimensions.
    for p_pr in (4, 16, 144, 576):
        side_pr = math.isqrt(p_pr)
        mesh_pr = _fake_mesh(p_pr)
        for p_band in (side_pr, p_pr):
            ch = loader_band_chunk(
                nb=137, nk=17, ns=2, ngkmax=8191, n_rmu=1021, mesh_xy=mesh_pr, p_band=p_band, floor=64
            )
            nb_pad = padded_axis(137, p_band, name="stress_prime").carrier
            assert ch % p_band == 0 and p_band <= ch <= nb_pad
        zq_mult = p_pr // math.gcd(17, p_pr)
        units = tile_units(70 * MIB, 200, cap_bytes=28 * GIB)
        kc = knot_chunk(units, 200, ndev=p_pr, nq_irr=17)
        assert 1 <= kc <= min(units, 200)
        if min(units, 200) >= zq_mult:
            assert kc % zq_mult == 0
        L_pr = max(19, side_pr * 5 + 1)
        cuts_pr = tuple(range(16, L_pr, 16))
        r_pr, wins_pr = plan_windows(L_pr, 1024, lambda c=cuts_pr: c, tile_bytes=19 * 1024)
        covered = [i for s_w, lo_w, hi_w in wins_pr for i in range(s_w + lo_w, s_w + hi_w)]
        assert covered == list(range(L_pr)) and 1 <= r_pr <= L_pr

    # 7b. Non-starvation on prime nk=17 / 641 and budget-responsive route_g band chunking.
    geom_p = SweepGeometry(
        mesh=mesh16, fft_grid=(16, 16, 16), ngkmax=512, nb=137, ns=1, nk=641, cell_volume=100.0
    )
    assert plan_sweep(geom_p, kinetic_operator(geom_p, np.eye(3)), room_bytes=28 * GIB).k_tile >= 16
    assert (
        plan_density_scan(
            mesh=mesh16, n_k=641, nb_carrier=137, n_active=64, ns=1, ngkmax=2048,
            n_grid=16 ** 3, have_U=True, budget_bytes=28 * GIB, room_bytes=28 * GIB,
        ).k_tile
        >= 16
    )
    rg_widths = [
        route_g_band_chunk_widths(
            n_pc=16, ns=2, b=1024, ngk_l=100000, nb_tot=512, psi_source="resident", room_bytes=int(gb * GB)
        )[0]
        for gb in MONOTONICITY_BUDGETS_GB
    ]
    assert rg_widths == sorted(rg_widths) and rg_widths[-1] > rg_widths[0]

    # 7c. Budget monotonicity across (2, 6, 12, 28.7, 63.4) GB:
    #     - raising budget NEVER explodes tile count by > 1.5x;
    #     - raising budget NEVER flips zero-context local-batch into 3.6 GB cuSOLVERMp.
    tile_sweep_cases = (
        ("prime_1021_P4", dict(nk=17, n_parent=17, n_w=17, n_mu=1024, nb=137, nb_sig=32, ns=2, kmax=800, kgrid=(17, 1, 1)), _fake_mesh(4)),
        ("nio_2116_P4", dict(nk=64, n_parent=64, n_w=64, n_mu=2116, nb=800, nb_sig=64, ns=2, kmax=1200, kgrid=(4, 4, 4)), _fake_mesh(4)),
        ("fe_1200_P16", dict(nk=8000, n_parent=641, n_w=641, n_mu=1200, nb=120, nb_sig=20, ns=2, kmax=1200, kgrid=(20, 20, 20)), _fake_mesh(16)),
        ("1000atom_200k_P144", dict(nk=1, n_parent=1, n_w=1, n_mu=200016, nb=60000, nb_sig=2000, ns=1, kmax=4000, kgrid=(1, 1, 1)), _fake_mesh(144)),
        ("1000atom_200k_P576", dict(nk=1, n_parent=1, n_w=1, n_mu=200016, nb=60000, nb_sig=2000, ns=1, kmax=4000, kgrid=(1, 1, 1)), _fake_mesh(576)),
    )
    for label_t, kw_t, mesh_t in tile_sweep_cases:
        tot_tiles = []
        for bg_t in MONOTONICITY_BUDGETS_GB:
            res_t = choose_sigma_3axis_plan(mesh_xy=mesh_t, budget_bytes=bg_t * GB, **kw_t)
            nr, nc = res_t["slab_grid"]
            tot_tiles.append(int(nr * nc * res_t["n_r_windows"]))
        for idx in range(len(tot_tiles) - 1):
            assert tot_tiles[idx + 1] <= 1.5 * tot_tiles[idx] + 1e-9, (
                f"{label_t}: raising budget {MONOTONICITY_BUDGETS_GB[idx]}->{MONOTONICITY_BUDGETS_GB[idx + 1]} GB "
                f"exploded tile count {tot_tiles[idx]} -> {tot_tiles[idx + 1]} (> 1.5x)"
            )

    for p_m in (4, 16):
        for mode_m in ("gn_ppm", "tangential"):
            saw_local_coul = False
            saw_local_dyson = False
            for bg_m in MONOTONICITY_BUDGETS_GB:
                rt_m = _routes(plans[("prime_ragged_1000atom", p_m, bg_m, mode_m)])
                if saw_local_coul:
                    assert rt_m["coulomb_sqrt"].route == "local-batch", (p_m, mode_m, bg_m, rt_m)
                if saw_local_dyson:
                    assert rt_m["sample_dyson"].route == "local-batch", (p_m, mode_m, bg_m, rt_m)
                saw_local_coul = saw_local_coul or (rt_m["coulomb_sqrt"].route == "local-batch")
                saw_local_dyson = saw_local_dyson or (rt_m["sample_dyson"].route == "local-batch")

    # Giant 1000-atom 200k plans at P=144, 576 fit cleanly with monotonic peak drop P=144 -> 576.
    pl_200k_144_40 = plans[("prime_ragged_1000atom_200k", 144, 28.7, "gn_ppm")]
    pl_200k_576_40 = plans[("prime_ragged_1000atom_200k", 576, 28.7, "gn_ppm")]
    pl_200k_144_80 = plans[("prime_ragged_1000atom_200k", 144, 63.4, "gn_ppm")]
    pl_200k_576_80 = plans[("prime_ragged_1000atom_200k", 576, 63.4, "gn_ppm")]
    assert pl_200k_144_40.peak_bytes <= 28.7 * GB and pl_200k_576_40.peak_bytes <= pl_200k_144_40.peak_bytes
    assert pl_200k_144_80.peak_bytes <= 63.4 * GB and pl_200k_576_80.peak_bytes <= pl_200k_144_80.peak_bytes

    # ---- Calibration lock against tests/data/stage_peaks_measured.json ----
    cal_path = pathlib.Path(__file__).resolve().parents[1] / "data" / "stage_peaks_measured.json"
    if cal_path.is_file():
        w22_reduced = frozenset({
            "ISDF load", "ISDF setup + I/O", "Coulomb all-q validation",
            "zeta C = (psi psi)(psi psi)^H", "zeta factor B", "V(q)",
            "chi0", "W slice to IBZ", "GN-PPM fit", "Sigma exchange",
            "Sigma Hartree", "Sigma tau sweep", "Sigma other",
        })
        runs = json.loads(cal_path.read_text(encoding="utf-8"))["runs"]
        for run in runs:
            dk = dict(run["deck"], fft=tuple(run["deck"]["fft"]), kgrid=tuple(run["deck"]["kgrid"]))
            p_run = int(run["P"])
            side_run = math.isqrt(p_run)
            prices = inv.stage_prices(inv.Deck(**dk), p_run)
            for st_name, measured_gb in run["measured"].items():
                r_map = dict(prices[st_name])
                priced_gb = r_map.get(run["linalg"], next(iter(r_map.values()))).bytes() / GB
                ratio = float(measured_gb) / priced_gb
                if st_name == "Sigma tau sweep (tangential)":
                    # Wave 34 native lorrax_lg_project FFI cut panel workspace from 11.3x XLA
                    # bloat to 2.0x (measured Nov-2026 35.07/28.55 GB -> priced 17.32/11.89 GB);
                    # guard that this >= 1.8x memory reduction never regresses.
                    assert 0.0 < priced_gb < measured_gb and 1.8 <= ratio <= 2.75, (
                        run["name"], st_name, measured_gb, priced_gb, ratio
                    )
                elif st_name in w22_reduced:
                    assert priced_gb > 0.0 and (ratio >= 0.75 or abs(measured_gb - priced_gb) <= 0.5), (
                        run["name"], st_name, measured_gb, priced_gb, ratio
                    )
                else:
                    assert (0.75 <= ratio <= 1.30) or abs(measured_gb - priced_gb) <= 0.5, (
                        run["name"], st_name, measured_gb, priced_gb, ratio
                    )
            pl_cal = mp.build_gw_memory_plan(
                nk=dk["nk"], n_parent=dk["n_parent"], nq_irr=dk["nq"],
                nb_sigma=dk["nb_qp"], nb_chi=dk["nb"], n_mu=dk["nmu"], nspinor=dk["ns"],
                mesh_shape=(side_run, side_run), budget_bytes=66.35 * GB, limit_bytes=75.0 * GB,
                total_bytes=85.0 * GB, linalg=run["linalg"], backend="CUDA", ngkmax=dk["ng"],
                compute_mode=("tangential" if dk.get("n_pole", 0) > 0 else "gn_ppm"),
                sys_dim=dk["sys_dim"], fft_grid=dk["fft"], kgrid=dk["kgrid"],
                trs_allowed=dk["trs"], n_pole=dk.get("n_pole", 0),
                persist_w0=True, write_zeta_file=False, include_hartree=True,
            )
            assert math.isfinite(pl_cal.peak_bytes) and pl_cal.peak_bytes > 0.0
            assert pl_cal.peak_bytes <= 66.35 * GB, (run["name"], pl_cal.peak_bytes / GB)

    # Final lazy-context guarantee: zero cuSOLVERMp contexts opened anywhere in the sweep!
    assert _cusolvermp.has_context(mesh4, col_major=False) is False
    assert _cusolvermp.has_context(mesh4, col_major=True) is False


# ---------------------------------------------------------------------------
# 2. CCT Fixed-Floor & Room=0 Matrix
# ---------------------------------------------------------------------------


@pytest.mark.stress
@pytest.mark.stress_cpu
def test_stress_cct_fixed_floor_and_room_zero_matrix(monkeypatch, caplog):
    """Parametric c_fixed/room and room=0 guard matrix across CCT, aot_memory, q_sweep & ppm."""
    import distrib_la
    from common import fft_helpers as fh, q_sweep
    from ffi import fft as ffi_fft
    from gw import ppm_tau_kernel as ptk
    from isdf import core as isdf_core
    from lxkit import memory
    from runtime import aot_memory as aot
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()

    # 2a. isdf.core._cct_column_sizing across tight/zero/negative rooms & NiO-scale column plans.
    fx_small = _build_cct_fixture(mesh, n_centroids=64, seed=3601)
    fx_nio = _build_cct_fixture(mesh, n_centroids=2116, seed=3602)
    for tag, fx, np_c, nq_c, ns_c, nk_c in (
        ("small64", fx_small, 2, 4, 1, 4),
        ("nio2116", fx_nio, 64, 64, 2, 64),
    ):
        for stream_tile in (False, True):
            for room_val in (-1, 0, 1024, 128 * MIB, 2_420_000_000, 16 * GIB):
                with monkeypatch.context() as mp_ctx:
                    mp_ctx.setattr(memory, "room", lambda r=room_val, **_kw: int(r))
                    rm, world, out_b, per_col, cplan, w0 = isdf_core._cct_column_sizing(
                        fx["plan"], mesh, np_=np_c, ns=ns_c, mu=fx["mu"], nk=nk_c, nq=nq_c,
                        itemsize=16, has_partners=False, fft_close=False, eq_win=False,
                        stream_tile=stream_tile,
                    )
                nt0, eff_w0 = cplan.cct_column_shape(w0)
                assert world == 4 and out_b > 0 and per_col > 0 and rm == int(room_val)
                assert w0 >= 1 and eff_w0 >= 1 and nt0 >= 1, (tag, stream_tile, room_val, w0, nt0)
                if tag == "nio2116" and room_val <= 0:
                    assert w0 > 1 and nt0 <= 60, (
                        f"NiO _cct_column_sizing collapsed at room={room_val}: w={w0}, tiles={nt0}"
                    )

    # 2b. CCT decide() across c_fixed / room in {0.5, 0.9, 1.0, 1.2, 2.0} and room = 0.
    room_base = 2_420_000_000
    c_col_sim = 30_000_000
    for ratio in (0.5, 0.9, 1.0, 1.2, 2.0):
        cw, nt, probed = _run_cct_decide_probe(
            fx_small, mesh,
            room_bytes=room_base,
            c_fixed_bytes=int(ratio * room_base),
            c_col_bytes=c_col_sim,
            monkeypatch=monkeypatch,
        )
        assert cw >= 7, f"c_fixed/room={ratio}: collapsed to width={cw} (probed={probed})"
        assert 1 not in probed, f"c_fixed/room={ratio}: must never probe width=1 (probed={probed})"
        assert nt <= 8, (ratio, cw, nt)

    # Exact NiO-like c_fixed > room matrix across ratios {1.0, 1.2, 2.0} and room=0 -> tiles <= 64!
    for ratio in (1.0, 1.2, 2.0):
        cw_n, nt_n, probed_n = _run_cct_decide_probe(
            fx_nio, mesh,
            room_bytes=room_base,
            c_fixed_bytes=int(ratio * room_base),
            c_col_bytes=10_000_000,
            monkeypatch=monkeypatch,
        )
        assert 1 not in probed_n, f"NiO ratio={ratio} probed width=1: {probed_n}"
        assert cw_n >= 20 and nt_n <= 64, f"NiO ratio={ratio}: w={cw_n}, tiles={nt_n}"

    cw0, nt0, probed0 = _run_cct_decide_probe(
        fx_nio, mesh,
        room_bytes=0,
        c_fixed_bytes=2_830_000_000,
        c_col_bytes=10_000_000,
        monkeypatch=monkeypatch,
    )
    assert 1 not in probed0 and cw0 >= 20 and nt0 <= 64, (cw0, nt0, probed0)

    # 2c. runtime.aot_memory.check_chunk(room=0) & step_up(room=0).
    saved_run = dict(memory._RUN)
    saved_announced = set(aot._announced)
    saved_q_warned = set(q_sweep._ZERO_ROOM_WARNED)
    try:
        memory.reset(run=True)
        memory.set_budget(4.5 * GB)
        memory._RUN["distributed_context_open"] = True
        aot._announced.clear()

        class _FakeExe:
            def __init__(self, c: int):
                self.chunk = int(c)

            def memory_analysis(self):
                return SimpleNamespace(
                    temp_size_in_bytes=64 * MIB,
                    output_size_in_bytes=32 * MIB,
                    argument_size_in_bytes=0,
                    alias_size_in_bytes=0,
                )

            def as_text(self):
                return ""

        for proposal in (2, 8, 16, 32):
            builds: list[int] = []
            chk = aot.check_chunk(
                chunk=proposal,
                build=lambda c, b=builds: b.append(int(c)) or _FakeExe(c),
                fixed=1e6,
                per_unit=8e6,
                room=0.0,
                minimum=1,
                stage=f"stress_k2_chk_{proposal}",
                platform="cpu",
            )
            assert chk.chunk == proposal and chk.recompiled is False and builds == [proposal]

            step_builds: list[int] = []
            val, exe_out = aot.step_up(
                proposal,
                128,
                build=lambda v, b=step_builds: b.append(int(v)) or _FakeExe(v),
                compiled=f"init_{proposal}",
                figure=lambda _e: 256 * MIB,
                room=0.0,
                stage=f"stress_k2_step_{proposal}",
            )
            assert val == proposal and exe_out == f"init_{proposal}" and step_builds == []

        # 2d. common.q_sweep.choose_q_batch_width(room<=0) across n_q and op variants.
        q_sweep._ZERO_ROOM_WARNED.clear()
        with caplog.at_level(logging.WARNING, logger="lorrax.common.q_sweep"):
            for n_q_v in (1, 5, 17, 64):
                for op_v in (None, "eigh", "solve_lu"):
                    for r_v in (0.0, -100.0):
                        w_q = q_sweep.choose_q_batch_width(
                            n_q_v, 16, mesh, r_v, op=op_v, stage="stress_k2_qsweep"
                        )
                        assert w_q == 1, (n_q_v, op_v, r_v, w_q)
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)
        aot._announced.clear()
        aot._announced.update(saved_announced)
        q_sweep._ZERO_ROOM_WARNED.clear()
        q_sweep._ZERO_ROOM_WARNED.update(saved_q_warned)

    # 2e. gw.ppm_tau_kernel.choose_sigma_subtile_plan under room=0 & tight budgets:
    #     ZERO room<=0 -> None full-face spikes!
    kgrid_s = (2, 2, 1)
    mu_s, nb_s, ns_s, nb_sig = 32, 64, 2, 16
    perm_id = np.arange(mu_s, dtype=np.int32)[None, :]
    wraps_0 = np.zeros((1, mu_s, 3), dtype=np.int32)
    qf = np.stack(np.unravel_index(np.arange(4), kgrid_s), axis=1) / np.asarray(kgrid_s)
    w_op = QirrOperator(
        values=None, irr_idx=np.arange(4, dtype=np.int32), sym_idx=np.zeros(4, dtype=np.int32),
        sym_perm=perm_id, L_table=wraps_0, q_irr_frac=qf, n_sym_spatial=1,
        full_rows=np.arange(4, dtype=np.int32), trs_rule="pair_transpose",
    )
    g_tbl = w_op.load_tables(mesh)
    kplan_s = SimpleNamespace(
        n_parent=4, n_full=4, mesh_xy=mesh, sym_idx=np.zeros(4, dtype=np.int32),
        n_sym_spatial=1, unfold_load_tables=lambda: g_tbl,
    )
    with patch.object(distrib_la, "mesh_platform", return_value="CUDA"), \
         patch.object(ffi_fft, "kconv_backend", return_value="mathdx"), \
         patch.object(fh, "kconv_backend", return_value="mathdx"):
        ppm_cases = (
            ("live_room=0 ppm", 4.0 * GB, 0.5 * GB, 0.0, False, False),
            ("budget<=F ppm", 0.5 * GB, 0.6 * GB, None, False, False),
            ("budget<=F tangential", 0.5 * GB, 0.6 * GB, None, True, False),
            ("budget<=F static", 0.5 * GB, 0.6 * GB, None, False, True),
            ("tight 1MiB tangential", 1.0 * MIB, 0.5 * MIB, None, True, False),
            ("tight 1MiB ppm", 1.0 * MIB, 0.5 * MIB, None, False, False),
        )
        for lbl, bud, fb, lroom, is_tan, is_st in ppm_cases:
            sub = ptk.choose_sigma_subtile_plan(
                mesh_xy=mesh, kgrid=kgrid_s, k_unfold_plan=kplan_s, q_wedge=w_op,
                face_shape=(4, nb_s, mu_s, ns_s), face_band_extent=nb_sig,
                n_q_pole=4, F_bytes=fb, budget_bytes=bud, live_room_bytes=lroom,
                is_tangential_synth=is_tan, static=is_st,
            )
            assert sub is not None, f"ppm_tau_kernel returned None (full-face spike!) on {lbl}"
            assert sub.n_row_slabs * sub.n_col_slabs > 1, (lbl, sub)
            assert sub.R >= 1 and sub.S_rows >= 1 and sub.S_cols >= 1, (lbl, sub)


# ---------------------------------------------------------------------------
# 3. Strict Non-Xfail AOT HBM Ceilings & Zero Replication
# ---------------------------------------------------------------------------


def _coulomb_operator_stub(mesh2x2: Mesh, n_mu: int):
    from symmetry_maps import QirrOperator

    n_q_ibz, n_q_full, n_sym = 2, 4, 2
    vals = _sds(mesh2x2, (n_q_ibz, n_mu, n_mu), P(None, "x", "y"))
    sym_perm = np.stack([np.arange(n_mu, dtype=np.int32)] * n_sym, axis=0)
    op = QirrOperator(
        values=vals,
        full_rows=np.arange(n_q_ibz, dtype=np.int32),
        irr_idx=np.arange(n_q_full, dtype=np.int32) % n_q_ibz,
        sym_idx=np.zeros(n_q_full, dtype=np.int32),
        sym_perm=sym_perm,
        L_table=np.zeros((n_sym, n_mu, 3), dtype=np.int32),
        q_irr_frac=np.zeros((n_q_ibz, 3), dtype=np.float64),
        n_sym_spatial=n_sym,
    )
    return op, vals


def _sigma_aot_fixture(mesh2x2: Mesh, *, mu: int = 32, nb: int = 128, ns: int = 2, nb_sig: int = 8):
    from common.wfn_layout import PSI_MUN_SPEC, PSI_NMU_SPEC
    from gw import ppm_tau_kernel
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from symmetry_maps import QirrOperator, SymMaps

    kgrid = (2, 2, 1)
    nk = int(np.prod(kgrid))
    fft_grid = (8, 8, 4)
    kf = np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1) / np.asarray(kgrid)
    wfn_stub = SimpleNamespace(
        kgrid=kgrid, kpoints=kf, nrk=nk, nspinor=ns,
        sym_matrices=np.eye(3, dtype=np.int32)[None],
        sym_translations=np.zeros((1, 3)),
        bvec=np.eye(3) * 2.0 * np.pi,
        avec=np.eye(3),
        trs_holds=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sym = SymMaps(wfn_stub)
    cidx = np.stack(np.unravel_index(np.arange(mu), fft_grid), axis=1).astype(np.int32)
    kplan = build_centroid_k_unfold_plan(sym, cidx, fft_grid, mesh2x2, nspinor=ns, parent_k_frac=kf)
    faces = (
        _sds(mesh2x2, (nk, ns, mu, nb), PSI_MUN_SPEC),
        _sds(mesh2x2, (nk, nb, ns, mu), PSI_NMU_SPEC),
        _sds(mesh2x2, (nk, nb_sig, ns, mu), PSI_NMU_SPEC),
        _sds(mesh2x2, (nk, ns, mu, nb_sig), PSI_MUN_SPEC),
    )
    w_op = QirrOperator.of(
        jax.device_put(np.zeros((nk, mu, mu), np.complex128), NamedSharding(mesh2x2, P(None, "x", "y")))
    ).with_load(mesh2x2)
    g_load = ppm_tau_kernel.sigma_kconv_tables(mesh2x2, kplan)
    return dict(
        kgrid=kgrid, nk=nk, nb=nb, ns=ns, mu=mu, nb_sig=nb_sig,
        kplan=kplan, faces=faces, w_op=w_op, g_load=g_load,
    )


def _compile_sigma_brackets(mesh2x2: Mesh, fx: dict, n_br: int, layout: str = "face"):
    from gw import ppm_tau_kernel, subtile_stream

    place = subtile_stream.green_operand_program(mesh2x2, layout).lower(*fx["faces"]).compile()
    out_fmts = getattr(place, "output_formats", None)
    placed_abs = (
        jax.tree.map(lambda a, f: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=f), place.out_info, out_fmts)
        if out_fmts is not None
        else jax.tree.map(
            lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=getattr(a, "format", a.sharding)),
            place.out_info,
        )
    )
    abs_in = subtile_stream._with_borrowed_green_faces(layout, fx["faces"], placed_abs)
    brs = tuple((i * 16, min(fx["nb"], (i + 1) * 32)) for i in range(n_br))
    kern, price = ppm_tau_kernel._sigma_subtile_kernel(
        mesh_xy=mesh2x2, kgrid=fx["kgrid"], brackets=brs,
        face_shape=(fx["nk"], fx["nb"], fx["mu"], fx["ns"]),
        face_band_extent=fx["nb_sig"], energy_windows=None,
        k_unfold_plan=fx["kplan"], q_wedge=fx["w_op"], sum_layout=layout,
    )
    e_s = _sds(mesh2x2, (fx["nk"], fx["nb"]), P(), jnp.float64)
    m_s = _sds(mesh2x2, (fx["nk"], fx["nb"]), P(), jnp.float64)
    compiled = jax.jit(
        lambda prep, e, m, wv, wl, gl: kern(*prep, e, m, 0.0, 0.3 + 0.1j, wv, None, wl, gl)
    ).lower(abs_in, e_s, m_s, fx["w_op"].values, fx["w_op"].load, fx["g_load"]).compile()
    return compiled, price


@pytest.mark.stress
@pytest.mark.stress_cpu
def test_stress_aot_hbm_ceilings_and_zero_replication():
    """Strict non-xfail AOT HBM ceilings, 0 donated warnings, 0 full-matrix replication, < 25s."""
    import distrib_la
    from bse import bse_stack_matvec as B
    from common import q_sweep
    from gw import gw_init, ppm_tau_kernel, subtile_stream, w_isdf
    from isdf import zeta_mubatch
    from lxkit import memory
    from runtime import tiles
    from runtime.aot_memory import compiled_peak_summary

    mesh2x2 = _mesh2x2()
    t0 = time.perf_counter()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        # 1. zeta_mubatch._face_step_kernel: 100% V+S donation + Q=4/16 1-q scan scaling.
        mu_z, g_tile, n_keep = 512, 32, 4
        temp_over_qm: dict[int, float] = {}
        for Q in (4, 16):
            step = zeta_mubatch._face_step_kernel(
                mesh2x2, Q=Q, g_tile=g_tile, with_v=True,
                inverse=False, direct_face=True, need_zt=False, room_hint=1 << 36,
            )
            args = (
                _sds(mesh2x2, (Q, mu_z, mu_z), P(None, "x", "y")),
                _sds(mesh2x2, (Q, mu_z, g_tile), P(None, "x", "y")),
                _sds(mesh2x2, (Q, g_tile), P()),
                _sds(mesh2x2, (Q,), P(), jnp.int32),
                _sds(mesh2x2, (Q, n_keep), P(), jnp.int32),
                _sds(mesh2x2, (), P(), jnp.int32),
                _sds(mesh2x2, (Q, mu_z, mu_z), P(None, "x", "y")),
                _sds(mesh2x2, (Q, mu_z, n_keep), P(None, ("x", "y"), None)),
            )
            comp = step.lower(*args).compile()
            summary = compiled_peak_summary(comp, name=f"stress_face_step_Q{Q}")
            qm_bytes = 16 * Q * mu_z * mu_z // 4
            s_bytes = 16 * Q * mu_z * n_keep // 4
            assert summary["alias_bytes"] == qm_bytes + s_bytes, (Q, summary)
            ratio = summary["temp_bytes"] / float(qm_bytes)
            assert ratio <= 1.25, (Q, ratio, summary)
            temp_over_qm[Q] = ratio
        assert temp_over_qm[16] <= 0.35, temp_over_qm
        assert temp_over_qm[16] < 0.55 * temp_over_qm[4], temp_over_qm

        # 2. gw_init._canonical_coulomb_stats_program: STRICT zero c128[n_mu, n_mu] replication
        #    for BOTH finite_check=False and finite_check=True (no xfail!).
        r0 = _sds(mesh2x2, (1,), P(), jnp.int32)
        v0 = _sds(mesh2x2, (1,), P(), jnp.bool_)
        for n_mu_c, finite_chk, max_mult in ((64, False, 3.0), (128, False, 3.0), (128, True, 5.0)):
            op, vals = _coulomb_operator_stub(mesh2x2, n_mu_c)
            prog = gw_init._canonical_coulomb_stats_program(
                op.wedge_key(), mesh2x2, 1, "complex128", finite_chk, finite_chk
            )
            comp_c = prog.lower(vals, r0, r0, v0).compile()
            sum_c = compiled_peak_summary(comp_c, name=f"stress_coulomb_stats_{n_mu_c}_{finite_chk}")
            m_bytes = 16 * n_mu_c * n_mu_c // 4
            assert sum_c["temp_bytes"] <= max_mult * m_bytes + 4096, (n_mu_c, finite_chk, sum_c)
            full_mat = re.findall(rf"c128\[(?:1,)?{n_mu_c},{n_mu_c}\]", comp_c.as_text())
            assert not full_mat, f"Full-matrix HLO replication ({n_mu_c}, finite={finite_chk}): {full_mat[:4]}"

        # 3. w_isdf._get_w_solve_fn: distributed 100% donation + q_chunk=1 vs 4 scaling.
        orig_plan = distrib_la.plan

        def _plan_cpu_fb(op_name, m, **kw):
            if op_name == "solve_lu" and kw.get("backend") == "distributed":
                try:
                    return orig_plan(op_name, m, **kw)
                except RuntimeError:
                    if m.devices.flat[0].platform == "cpu":
                        return orig_plan(op_name, m, **{**kw, "backend": "native2d"})
                    raise
            return orig_plan(op_name, m, **kw)

        n_d, q_d = 64, 4
        m_d = 16 * n_d * n_d // 4
        qm_d = q_d * m_d
        V_s = _sds(mesh2x2, (q_d, n_d, n_d), P(None, "x", "y"))
        C_s = _sds(mesh2x2, (q_d, n_d, n_d), P(None, "x", "y"))
        V1_s = _sds(mesh2x2, (1, n_d, n_d), P(None, "x", "y"))
        C1_s = _sds(mesh2x2, (1, n_d, n_d), P(None, "x", "y"))
        p_s = _sds(mesh2x2, (), P(), jnp.complex128)
        q0_s = _sds(mesh2x2, (), P(), jnp.int32)

        with patch.object(distrib_la, "plan", side_effect=_plan_cpu_fb):
            w_isdf._w_solve_cache.clear()
            solve_dist = w_isdf._get_w_solve_fn(
                mesh2x2, q_d, n_d, n_d, mode="distributed", room=1 << 28, q_chunk=2
            )
            closure = {
                name: cell.cell_contents
                for name, cell in zip(solve_dist.__code__.co_freevars, solve_dist.__closure__)
            }
            s_prep = compiled_peak_summary(
                closure["_prepare_ab"].lower(V_s, C_s, p_s).compile(), name="stress_dyson_prepare_ab"
            )
            assert s_prep["alias_bytes"] == qm_d, s_prep

            s_upd = compiled_peak_summary(
                q_sweep._update_face_q_program(mesh2x2, False)
                .lower(C_s, _sds(mesh2x2, (2, n_d, n_d), P(None, "x", "y")), q0_s)
                .compile(),
                name="stress_dyson_update_face_q",
            )
            assert s_upd["alias_bytes"] == qm_d and s_upd["temp_bytes"] == 0, s_upd

            s_ab1 = compiled_peak_summary(
                closure["_ab_1q_donate"].lower(V1_s, C1_s, p_s).compile(), name="stress_dyson_ab_1q"
            )
            assert s_ab1["alias_bytes"] == 2 * m_d, s_ab1

            s_c1 = compiled_peak_summary(
                closure["_chunk_prep"](1).lower(V1_s, C1_s, p_s).compile(), name="stress_dyson_cp1"
            )
            s_c4 = compiled_peak_summary(
                closure["_chunk_prep"](4).lower(V_s, C_s, p_s).compile(), name="stress_dyson_cp4"
            )
            assert s_c1["alias_bytes"] == 2 * m_d and s_c4["alias_bytes"] == 2 * qm_d
            assert abs(s_c1["output_bytes"] - 2 * m_d) <= 64, (s_c1, m_d)
            assert abs(s_c4["output_bytes"] - 2 * qm_d) <= 64, (s_c4, qm_d)
            assert s_c1["temp_bytes"] < s_c4["temp_bytes"], (s_c1, s_c4)

        # 4. ppm_tau_kernel._sigma_subtile_kernel: face < axis, multi-bracket O(1), row-streamed W(tau).
        fx_sig = _sigma_aot_fixture(mesh2x2)
        with _kconv_context(mesh2x2):
            p_axis = compiled_peak_summary(
                subtile_stream.green_operand_program(mesh2x2, "axis").lower(*fx_sig["faces"]).compile(),
                name="stress_green_axis",
            )
            p_face = compiled_peak_summary(
                subtile_stream.green_operand_program(mesh2x2, "face").lower(*fx_sig["faces"]).compile(),
                name="stress_green_face",
            )
            assert p_face["new_bytes"] < p_axis["new_bytes"]
            assert p_face["output_bytes"] < p_axis["output_bytes"]

            def _build_sig(layout, _abstract):
                ex, pr = _compile_sigma_brackets(mesh2x2, fx_sig, n_br=2, layout=layout)
                return ex, [ex], int(pr["scratch"])

            mid_room = (p_face["new_bytes"] + p_axis["new_bytes"]) // 2
            with patch.object(memory, "room", lambda **_: mid_room):
                chosen_lay, prep_out, _ = subtile_stream.prepare_green_operands(
                    fx_sig["faces"], mesh2x2, _build_sig, label="stress_sig", compile_only=True
                )
            assert chosen_lay == "face" and prep_out is None

            s2 = compiled_peak_summary(_compile_sigma_brackets(mesh2x2, fx_sig, n_br=2)[0], name="stress_sig_b2")
            s3 = compiled_peak_summary(_compile_sigma_brackets(mesh2x2, fx_sig, n_br=3)[0], name="stress_sig_b3")
            assert s3["temp_bytes"] <= 1.05 * s2["temp_bytes"], (s2, s3)

            # Row-streamed W(tau) subtile ceiling.
            fx_tau = _sigma_aot_fixture(mesh2x2, mu=128, nb=32, ns=1, nb_sig=8)
            qm_tau = 16 * fx_tau["nk"] * fx_tau["mu"] * fx_tau["mu"] // 4
            old_tile = tiles.TILE_BYTES
            tiles.TILE_BYTES = 32 * 1024
            try:
                place_t = subtile_stream.green_operand_program(mesh2x2, "face").lower(*fx_tau["faces"]).compile()
                placed_abs = jax.tree.map(
                    lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=getattr(a, "format", a.sharding)),
                    place_t.out_info,
                )
                abs_in = subtile_stream._with_borrowed_green_faces("face", fx_tau["faces"], placed_abs)
                tau_fn = ppm_tau_kernel.get_shared_sigma_tau_kernel(
                    mesh_xy=mesh2x2, kgrid=fx_tau["kgrid"], brackets=None,
                    face_shape=(fx_tau["nk"], fx_tau["nb"], fx_tau["mu"], fx_tau["ns"]),
                    face_band_extent=fx_tau["nb_sig"],
                    k_unfold_plan=fx_tau["kplan"], q_wedge=fx_tau["w_op"], sum_layout="face",
                )
                B_op = dataclasses.replace(
                    fx_tau["w_op"],
                    values=_sds(mesh2x2, (1, fx_tau["nk"], fx_tau["mu"], fx_tau["mu"]), P(None, None, "x", "y")),
                )
                comp_tau = tau_fn.lower(
                    *abs_in,
                    _sds(mesh2x2, (fx_tau["nk"], fx_tau["nb"]), P(), jnp.float64),
                    _sds(mesh2x2, (fx_tau["nk"], fx_tau["nb"]), P(), jnp.float64),
                    B_op,
                    _sds(mesh2x2, (1, fx_tau["nk"], fx_tau["mu"], fx_tau["mu"]), P(None, None, "x", "y"), jnp.float64),
                    _sds(mesh2x2, (1,), P(), jnp.int32),
                    _sds(mesh2x2, (1, 6), P(), jnp.float64),
                    _sds(mesh2x2, (1,), P(), jnp.bool_),
                    _sds(mesh2x2, (), P(), jnp.float64),
                    _sds(mesh2x2, (), P(), jnp.float64),
                    fx_tau["g_load"],
                    _sds(mesh2x2, (), P(), jnp.complex128),
                ).compile()
                s_tau = compiled_peak_summary(comp_tau, name="stress_sigma_row_streamed_w_tau")
                assert s_tau["temp_bytes"] <= 1.8 * qm_tau, (s_tau, qm_tau)
            finally:
                tiles.TILE_BYTES = old_tile

        # 5. bse_stack_matvec._blocked_w_term: 50% float64 W_R savings & sub-quadratic temp.
        kg_b = (3, 3, 1)
        nk_b, n_c, n_v, ns_b, n_tr = 9, 48, 12, 1, 2
        old_tile = tiles.TILE_BYTES
        tiles.TILE_BYTES = 2 * MIB
        try:
            with _kconv_context(mesh2x2):
                def _compile_bse(n_mu_b: int, w_dtype):
                    b_args = (
                        _sds(mesh2x2, (n_tr, n_c, n_v, nk_b), P(None, "x", "y", None)),
                        _sds(mesh2x2, (nk_b, n_c, ns_b, n_mu_b), P(None, None, None, "x")),
                        _sds(mesh2x2, (nk_b, n_c, ns_b, n_mu_b), P(None, None, None, "y")),
                        _sds(mesh2x2, (nk_b, n_v, ns_b, n_mu_b), P(None, None, None, "x")),
                        _sds(mesh2x2, (nk_b, n_v, ns_b, n_mu_b), P(None, None, None, "y")),
                        _sds(mesh2x2, (nk_b, n_c), P(None, None), jnp.float64),
                        _sds(mesh2x2, (nk_b, n_v), P(None, None), jnp.float64),
                        _sds(mesh2x2, (n_mu_b, n_mu_b) + kg_b, P("x", "y", None, None, None), w_dtype),
                        _sds(mesh2x2, (n_mu_b, n_mu_b), P("x", "y")),
                        _sds(mesh2x2, (nk_b, n_c, n_v, n_mu_b), P(None, "x", "y", None)),
                    )
                    mv = B.build_bse_stack_matvec(mesh2x2, *kg_b, kernel="bse")
                    return compiled_peak_summary(mv.lower(*b_args).compile(), name=f"stress_bse_{n_mu_b}_{w_dtype}")

                s_f64_128 = _compile_bse(128, jnp.float64)
                s_f64_256 = _compile_bse(256, jnp.float64)
                s_c128_256 = _compile_bse(256, jnp.complex128)
                s_f64_384 = _compile_bse(384, jnp.float64)
        finally:
            tiles.TILE_BYTES = old_tile

        half_wr_256 = 8 * nk_b * (256 // 2) * (256 // 2)
        assert s_c128_256["argument_bytes"] - s_f64_256["argument_bytes"] == half_wr_256
        assert s_f64_256["temp_bytes"] <= 1.05 * s_c128_256["temp_bytes"]
        assert s_f64_256["temp_bytes"] < 2.0 * s_f64_128["temp_bytes"]
        assert s_f64_384["temp_bytes"] < 3.0 * s_f64_128["temp_bytes"]

    compile_wall_s = time.perf_counter() - t0
    assert _donated_warnings(caught) == [], f"Unexpected donated warnings: {_donated_warnings(caught)}"
    assert compile_wall_s < 25.0, f"AOT compile wall-time {compile_wall_s:.2f}s exceeded 25.0s ceiling"


# ---------------------------------------------------------------------------
# 4. Tier-Switching Numerical Parity & Compile Stability
# ---------------------------------------------------------------------------


@pytest.mark.stress
@pytest.mark.stress_cpu
def test_stress_tier_switching_parity_and_compile_stability(tmp_path, monkeypatch):
    """P=4 (2x2) tier-switching parity (b_q=4 vs 1-q vs HostSpill vs DiskSpill),
    resident C_q batched host-spill ordering, and 0-recompile room-bucket stability."""
    from common import collectives
    from ffi import fft as ffi_fft
    from gw import w_dyson, w_isdf
    from isdf import core as isdf_core
    from lxkit import memory
    from runtime import aot_memory as _aot_mem

    mesh4 = _mesh2x2()
    face4 = NamedSharding(mesh4, P(None, "x", "y"))

    # ---- 4a. dyson_sym_sweep_1q: b_q=P=4 vs 1-q (room=0) vs QHostSpill vs QDiskSpill ----
    rng = np.random.default_rng(3604)
    nq, n_log, n_p4 = 5, 19, 20
    pref = -0.12

    h_log = np.stack([0.25 * _make_hermitian_psd(rng, n_log) + 0.1 * np.eye(n_log) for _ in range(nq)])
    chi_log = np.stack([0.15 * _make_hermitian_psd(rng, n_log) for _ in range(nq)])
    dchi_log = np.stack([0.10 * _make_hermitian_psd(rng, n_log) for _ in range(nq)])
    h_p4 = _pad_square_np(h_log, n_p4)
    chi_p4 = _pad_square_np(chi_log, n_p4)
    dchi_p4 = _pad_square_np(dchi_log, n_p4)

    # Exact NumPy reference on logical 19x19 block.
    eye_log = np.eye(n_log, dtype=np.complex128)
    wc_ref = np.zeros((nq, n_log, n_log), dtype=np.complex128)
    dwc_ref = np.zeros((nq, n_log, n_log), dtype=np.complex128)
    for q in range(nq):
        hq, cq, dcq = h_log[q], chi_log[q], dchi_log[q]
        xq = pref * (hq @ cq @ hq)
        wc_q = hq @ np.linalg.solve(eye_log - xq, xq) @ hq
        w_q = wc_q + hq @ hq
        wc_ref[q] = wc_q
        dwc_ref[q] = w_q @ (pref * dcq) @ w_q

    h_dev = collectives.device_put_process_local(h_p4, face4)
    wc_bq, dwc_bq = w_dyson.dyson_sym_sweep_1q(
        h_dev,
        lambda _p, q: collectives.device_put_process_local(chi_p4[q : q + 1], face4),
        q_indices=range(nq), n=n_p4, pref=pref, mesh_xy=mesh4,
        dchi_1q_fn=lambda _p, q: collectives.device_put_process_local(dchi_p4[q : q + 1], face4),
        backend="off", batched_route="auto", room=4 * GIB, donate_chi=False, donate_dchi=False,
    )
    wc_1q, dwc_1q = w_dyson.dyson_sym_sweep_1q(
        h_dev,
        lambda _p, q: collectives.device_put_process_local(chi_p4[q : q + 1], face4),
        q_indices=range(nq), n=n_p4, pref=pref, mesh_xy=mesh4,
        dchi_1q_fn=lambda _p, q: collectives.device_put_process_local(dchi_p4[q : q + 1], face4),
        backend="off", batched_route="auto", room=0, donate_chi=False, donate_dchi=False,
    )

    h_host = collectives.spill_to_q_host(h_dev, delete=False)
    chi_host = collectives.spill_to_q_host(collectives.device_put_process_local(chi_p4, face4), delete=True)
    dchi_host = collectives.spill_to_q_host(collectives.device_put_process_local(dchi_p4, face4), delete=True)
    try:
        wc_hs, dwc_hs = w_dyson.dyson_sym_sweep_1q(
            h_host,
            lambda _p, q: collectives.slice_host_spill(chi_host, q, q + 1),
            q_indices=range(nq), n=n_p4, pref=pref, mesh_xy=mesh4,
            dchi_1q_fn=lambda _p, q: collectives.slice_host_spill(dchi_host, q, q + 1),
            backend="off", batched_route="auto", room=4 * GIB, donate_chi=True, donate_dchi=True,
        )
    finally:
        collectives.release_host_spill(h_host)
        collectives.release_host_spill(chi_host)
        collectives.release_host_spill(dchi_host)

    with collectives.allocate_q_disk_spill(
        (nq, n_p4, n_p4), np.complex128, face4, scratch_dir=str(tmp_path),
        tag="k2_h", max_stage_bytes=1024,
    ) as h_disk, collectives.allocate_q_disk_spill(
        (nq, n_p4, n_p4), np.complex128, face4, scratch_dir=str(tmp_path),
        tag="k2_chi", max_stage_bytes=1024,
    ) as chi_disk, collectives.allocate_q_disk_spill(
        (nq, n_p4, n_p4), np.complex128, face4, scratch_dir=str(tmp_path),
        tag="k2_dchi", max_stage_bytes=1024,
    ) as dchi_disk:
        for q in range(nq):
            collectives.write_q_host_slice(
                h_disk, q, collectives.device_put_process_local(h_p4[q : q + 1], face4), delete=True
            )
            collectives.write_q_host_slice(
                chi_disk, q, collectives.device_put_process_local(chi_p4[q : q + 1], face4), delete=True
            )
            collectives.write_q_host_slice(
                dchi_disk, q, collectives.device_put_process_local(dchi_p4[q : q + 1], face4), delete=True
            )
        h_disk.flush(agree=True)
        chi_disk.flush(agree=True)
        dchi_disk.flush(agree=True)
        wc_ds, dwc_ds = w_dyson.dyson_sym_sweep_1q(
            h_disk,
            lambda _p, q: collectives.slice_host_spill(chi_disk, q, q + 1),
            q_indices=range(nq), n=n_p4, pref=pref, mesh_xy=mesh4,
            dchi_1q_fn=lambda _p, q: collectives.slice_host_spill(dchi_disk, q, q + 1),
            backend="off", batched_route="auto", room=4 * GIB, donate_chi=True, donate_dchi=True,
        )
    assert list(tmp_path.glob("*.bin")) == [], "QDiskSpill leaked scratch files after exit"

    wc_bq_h = np.asarray(jax.device_get(wc_bq))
    dwc_bq_h = np.asarray(jax.device_get(dwc_bq))
    for tag, wc_cur, dwc_cur in (
        ("b_q=4", wc_bq, dwc_bq),
        ("1-q", wc_1q, dwc_1q),
        ("QHostSpill", wc_hs, dwc_hs),
        ("QDiskSpill", wc_ds, dwc_ds),
    ):
        assert wc_cur.shape == (nq, n_p4, n_p4) and wc_cur.sharding.is_equivalent_to(face4, 3), tag
        assert dwc_cur.shape == (nq, n_p4, n_p4) and dwc_cur.sharding.is_equivalent_to(face4, 3), tag
        w_np = np.asarray(jax.device_get(wc_cur))
        dw_np = np.asarray(jax.device_get(dwc_cur))
        np.testing.assert_allclose(w_np, wc_bq_h, rtol=1e-11, atol=1e-12, err_msg=f"{tag} Wc drift")
        np.testing.assert_allclose(dw_np, dwc_bq_h, rtol=1e-11, atol=1e-12, err_msg=f"{tag} dWc drift")
        np.testing.assert_allclose(w_np[:, :n_log, :n_log], wc_ref, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(dw_np[:, :n_log, :n_log], dwc_ref, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(w_np[:, n_log:, :], 0.0, atol=1e-12)
        np.testing.assert_allclose(w_np[:, :, n_log:], 0.0, atol=1e-12)

    # ---- 4b. isdf.core._factor_c_q_face: resident C_q tight room picks batched host spill BEFORE whole ----
    nq_f, n_f = 8, 16
    mats = rng.standard_normal((nq_f, n_f, n_f)) + 1j * rng.standard_normal((nq_f, n_f, n_f))
    mats = np.einsum("qik,qjk->qij", mats, mats.conj()) + 2.0 * np.eye(n_f)[None, :, :]
    C_q = collectives.device_put_process_local(mats, face4)

    seen_routes: list[str] = []
    whole_priced: list[bool] = []
    orig_admit = memory.admit

    def _spy_admit(where, candidates, room_arg, *a, **kw):
        if where == "charge Cplus factor":
            seen_routes[:] = [name for name, _ in candidates]
        return orig_admit(where, candidates, room_arg, *a, **kw)

    def _fake_price(*, compiled, extra, ranks, face, contexts, source):
        if "whole" in source:
            whole_priced.append(True)
        if "host-staged" in source:
            return memory.priced(4_000, source)
        return memory.priced(500_000, source)

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(memory, "admit", _spy_admit)
        mp_ctx.setattr(_aot_mem, "compiled_price", _fake_price)
        mp_ctx.setattr(isdf_core, "_charge_factor_room_plan", lambda _m, _sh, _dt: (50_000, 50_000, True))
        mp_ctx.setattr(isdf_core, "_is_accel_mesh", lambda _m: True)
        mp_ctx.setattr(isdf_core, "_choose_host_spill_eigh_batch", lambda *a, **kw: 4)
        B_dev = isdf_core._factor_c_q_face(C_q, mesh4, n_f, consume=True)

    assert "batched host spill" in seen_routes and "whole" in seen_routes
    assert seen_routes.index("batched host spill") < seen_routes.index("whole")
    assert whole_priced == [], "must never price whole-mesh cuSOLVERMp when batched host spill fits"
    B_np = np.asarray(jax.device_get(B_dev))
    for q in range(nq_f):
        recon = B_np[q] @ B_np[q].conj().T
        np.testing.assert_allclose(recon @ mats[q], np.eye(n_f), rtol=1e-10, atol=1e-10)

    # ---- 4c. Compile-stability under memory.room bucket jitter (15.2 -> 15.8 GiB => 0 new compiles) ----
    saved_run = dict(memory._RUN)
    saved_hook = dict(memory._HOOK)
    saved_cct_cache = dict(isdf_core._isdf_pipeline_cache)
    saved_cct_futs = dict(isdf_core._isdf_ahead_futures)
    saved_w_cache = dict(w_isdf._w_solve_cache)
    try:
        memory.reset(run=True)
        memory.set_budget(20 * GIB)
        live_avail = [int(15.2 * GIB)]
        memory._HOOK["available"] = lambda: live_avail[0]

        jitter_gibs = (15.2, 15.35, 15.5, 15.65, 15.8)
        bucketed_rooms = []
        for g in jitter_gibs:
            live_avail[0] = int(g * GIB)
            bucketed_rooms.append(memory.room(bucketed=True))
        assert set(bucketed_rooms) == {15 * GIB}, f"15.2..15.8 GiB drifted out of 15 GiB bucket: {bucketed_rooms}"

        # Real CCT c_q_from_psi_sm compiles ONCE at 15.2 GiB and triggers 0 new compiles across 15.35..15.8 GiB.
        fx_jit = _build_cct_fixture(mesh4, n_centroids=16, seed=3609)
        isdf_core._isdf_pipeline_cache.clear()
        isdf_core._isdf_ahead_futures.clear()
        cct_prog_calls = [0]
        orig_cct_prog = isdf_core._c_q_parent_program

        def _spy_cct_prog(*a, **kw):
            cct_prog_calls[0] += 1
            return orig_cct_prog(*a, **kw)

        with patch.object(isdf_core, "_c_q_parent_program", side_effect=_spy_cct_prog), ffi_fft.xla_reference():
            live_avail[0] = int(15.2 * GIB)
            c_ref = np.asarray(
                jax.device_get(
                    isdf_core.c_q_from_psi_sm(
                        fx_jit["pm"], fx_jit["pn"], fx_jit["wt"], fx_jit["wt"],
                        k_unfold_plan=fx_jit["plan"], kgrid=fx_jit["kgrid"],
                        mesh_xy=mesh4, gemm=fx_jit["gemm"], q_rows=np.array([0, 1], dtype=np.int32),
                    )
                )
            )
            compiles_after_first = cct_prog_calls[0]
            assert compiles_after_first >= 1
            for g in jitter_gibs[1:]:
                live_avail[0] = int(g * GIB)
                c_cur = np.asarray(
                    jax.device_get(
                        isdf_core.c_q_from_psi_sm(
                            fx_jit["pm"], fx_jit["pn"], fx_jit["wt"], fx_jit["wt"],
                            k_unfold_plan=fx_jit["plan"], kgrid=fx_jit["kgrid"],
                            mesh_xy=mesh4, gemm=fx_jit["gemm"], q_rows=np.array([0, 1], dtype=np.int32),
                        )
                    )
                )
                np.testing.assert_array_equal(c_cur, c_ref)
            assert cct_prog_calls[0] == compiles_after_first, (
                f"memory.room jitter 15.2->15.8 GiB triggered {cct_prog_calls[0] - compiles_after_first} new CCT compiles"
            )

        # Dyson sweep & panel/q-block sizing also trigger 0 new compiles across 15.2 -> 15.8 GiB.
        w_isdf._w_solve_cache.clear()
        live_avail[0] = int(15.2 * GIB)
        rm0 = memory.room(bucketed=True)
        _ = w_dyson.dyson_sym_sweep_1q(
            h_dev,
            lambda _p, q: collectives.device_put_process_local(chi_p4[q : q + 1], face4),
            q_indices=range(nq), n=n_p4, pref=pref, mesh_xy=mesh4,
            backend="off", batched_route="auto", room=rm0, donate_chi=False,
        )
        misses_0 = w_dyson._fused_batch_sym_dyson_program.cache_info().misses
        _ = w_isdf._get_w_solve_fn(mesh4, 4, 16, 16, mode="local", room=rm0)
        w_cache_0 = len(w_isdf._w_solve_cache)
        caps = set()
        qbs = set()
        for g in jitter_gibs:
            live_avail[0] = int(g * GIB)
            rm_g = memory.room(bucketed=True)
            caps.add(w_dyson.dyson_panel_cap_bytes(64 * MIB, room_bytes=rm_g, width=64))
            qbs.add(w_dyson.dyson_a_build_q_block(64, 64 * MIB, room_bytes=rm_g))
            _ = w_dyson.dyson_sym_sweep_1q(
                h_dev,
                lambda _p, q: collectives.device_put_process_local(chi_p4[q : q + 1], face4),
                q_indices=range(nq), n=n_p4, pref=pref, mesh_xy=mesh4,
                backend="off", batched_route="auto", room=rm_g, donate_chi=False,
            )
            _ = w_isdf._get_w_solve_fn(mesh4, 4, 16, 16, mode="local", room=rm_g)
        assert w_dyson._fused_batch_sym_dyson_program.cache_info().misses == misses_0
        assert len(w_isdf._w_solve_cache) == w_cache_0
        assert len(caps) == 1 and len(qbs) == 1
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)
        memory._HOOK.clear()
        memory._HOOK.update(saved_hook)
        isdf_core._isdf_pipeline_cache.clear()
        isdf_core._isdf_pipeline_cache.update(saved_cct_cache)
        isdf_core._isdf_ahead_futures.clear()
        isdf_core._isdf_ahead_futures.update(saved_cct_futs)
        w_isdf._w_solve_cache.clear()
        w_isdf._w_solve_cache.update(saved_w_cache)


def test_stress_w36_gw_glue_consolidations_and_cliffs(cpu_mesh_2x2, monkeypatch, stress_ledger):
    """Wave 36 C2 single-owner GWJAX glue invariants: solve_bounded_chunk, sub-tile cliffs, tangential, response_bank, BSE."""
    from types import SimpleNamespace
    from bse import bse_stack_matvec
    from gw import chi0_kernels, ppm_tau_kernel, response_bank, subtile_stream, tangential_ordered_delivery
    from gw.mpa import sigma_tangential
    from isdf import core as isdf_core
    from lxkit import memory
    from runtime import aot_memory, tiles

    t0 = time.perf_counter()

    # 1. aot_memory.solve_bounded_chunk & check_chunk edge cases (no collapse to 1, no div-by-zero).
    assert aot_memory.solve_bounded_chunk(0.0, 100.0, 10.0, 8, 1) is None
    assert aot_memory.solve_bounded_chunk(-5.0, 100.0, 10.0, 8, 1) is None
    assert aot_memory.solve_bounded_chunk(100.0, 100.0, 10.0, 8, 1) is None
    assert aot_memory.solve_bounded_chunk(50.0, 100.0, 10.0, 8, 1) is None
    assert aot_memory.solve_bounded_chunk(500.0, 100.0, 0.0, 8, 1) is None
    assert aot_memory.solve_bounded_chunk(500.0, 100.0, -5.0, 8, 1) is None
    assert aot_memory.solve_bounded_chunk(500.0, 100.0, float("inf"), 8, 1) is None
    assert aot_memory.solve_bounded_chunk(500.0, 100.0, float("nan"), 8, 1) is None
    assert aot_memory.solve_bounded_chunk(500.0, 100.0, 10.0, 1, 1) is None
    assert aot_memory.solve_bounded_chunk(250.0, 100.0, 50.0, 8, 1) == 3

    # check_chunk with 0 < room <= fixed must keep proposal (never collapse to minimum=1).
    dummy_ex = SimpleNamespace(
        memory_analysis=lambda: SimpleNamespace(
            output_size_in_bytes=300,
            temp_size_in_bytes=100,
            argument_size_in_bytes=0,
            alias_size_in_bytes=0,
            generated_code_size_in_bytes=0,
        ),
        as_text=lambda: "",
    )
    chk = aot_memory.check_chunk(
        8, build=lambda _c: dummy_ex, fixed=200.0, per_unit=25.0, room=150.0,
        minimum=1, compiled=dummy_ex, stage="w36_check",
    )
    assert chk.chunk == 8 and chk.compiled is dummy_ex, f"fixed>=room collapsed chunk: {chk}"

    # 2. select_finest_subtile_grid + choose_sigma_subtile_plan(analytical=True) cliffs.
    assert subtile_stream.select_finest_subtile_grid(1, 1) is None
    nr_f, nc_f, sm_f, sn_f = subtile_stream.select_finest_subtile_grid(1024, 1024, max_slabs=8, ns=1)
    assert (nr_f, nc_f) == (8, 8) and sm_f == 128 and sn_f == 128

    sizes_big = dict(
        nk=16, n_parent=9, n_w=16, n_rmu=2048, nb=512, nb_sig=128, ns=1,
        px=2, py=2, partner=False, static=False,
    )
    # Mandatory sub-tile caller (tangential synth) at room <= 0 returns finest grid, never None.
    sub_tan_zero = ppm_tau_kernel.choose_sigma_subtile_plan(
        analytical=True, sizes=sizes_big, budget_bytes=1.0e9, base_no_poles=2.0e9,
        pole_store=0.0, n_br=1, is_tangential_synth=True, platform="CUDA",
        scratch_for=lambda _nu: (lambda _r: 0), cuts_fn=lambda: [],
    )
    assert sub_tan_zero is not None and sub_tan_zero["subtile_2d"][0] > 1

    # Small local_rows*ns=160 that fits 1x1 under ample budget MUST NOT explode to 32x32!
    sizes_160 = dict(sizes_big, n_rmu=320, nb=64, nb_sig=16)
    sub_160_ok = ppm_tau_kernel.choose_sigma_subtile_plan(
        analytical=True, sizes=sizes_160, budget_bytes=30.0e9, base_no_poles=0.5e9,
        pole_store=0.0, n_br=1, is_tangential_synth=True, platform="CUDA",
        scratch_for=lambda _nu: (lambda _r: 0), cuts_fn=lambda: [],
    )
    assert sub_160_ok is None, f"160-row tangential fitting 1x1 exploded to sub-tiles: {sub_160_ok}"

    # Pole-batch (GN-PPM) at room <= 0 returns None so callers use lower-memory face_pole_k_slabs.
    sub_ppm_zero = ppm_tau_kernel.choose_sigma_subtile_plan(
        analytical=True, sizes=sizes_big, budget_bytes=1.0e9, base_no_poles=2.0e9,
        pole_store=4.0e9, n_br=1, is_tangential_synth=False, static=False, platform="CUDA",
        scratch_for=lambda _nu: (lambda _r: 0), cuts_fn=lambda: [],
    )
    assert sub_ppm_zero is None

    # 3. chi0_kernels.choose_chi_subtile_2d monotonic across room=0.0 and tiny room=1 MiB (never 1x1 OOM).
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from symmetry_maps import SymMaps

    kg_chi = (2, 2, 1)
    fft_chi = (8, 8, 4)
    kf_chi = np.stack(np.unravel_index(np.arange(4), kg_chi), axis=1) / np.asarray(kg_chi)
    wfn_chi = SimpleNamespace(
        kgrid=kg_chi, kpoints=kf_chi, nrk=4, nspinor=1,
        sym_matrices=np.eye(3, dtype=np.int32)[None],
        sym_translations=np.zeros((1, 3), dtype=np.float64),
        bvec=np.eye(3) * 2.0 * np.pi, avec=np.eye(3), trs_holds=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sm_chi = SymMaps(wfn_chi)
    cidx_chi = np.stack(np.unravel_index(np.arange(32), fft_chi), axis=1).astype(np.int32)
    kup_chi = build_centroid_k_unfold_plan(
        sm_chi, cidx_chi, fft_chi, cpu_mesh_2x2, nspinor=1, parent_k_frac=kf_chi,
    )
    import distrib_la
    with monkeypatch.context() as mp:
        mp.setattr(distrib_la, "mesh_platform", lambda _m: "CUDA")
        for tiny_room in (0.0, 1024.0):
            chi_plan = chi0_kernels.choose_chi_subtile_2d(
                mesh_xy=cpu_mesh_2x2, kgrid=kg_chi, k_unfold_plan=kup_chi,
                face_shape=(4, 128, 32, 1), n_out=4, n_q_out=4,
                complex_contour=False, real_times=False,
                live_room_bytes=tiny_room, budget_bytes=4096.0,
            )
            assert chi_plan is not None and (chi_plan.n_row_slabs > 1 or chi_plan.n_col_slabs > 1), (
                f"choose_chi_subtile_2d(room={tiny_room}) fell back to 1x1 OOM: {chi_plan}"
            )

    # 4. sigma_tangential._tangential_memory_schedule best=None: (1, kmax) for face/extents=None vs (1, multiple) otherwise.
    class _TinyCap:
        live_stages = ()
        entries = []
        geometry = dict(nq=4, nspinor=1, nmu=64, px=2, py=2)
        U_bytes_per_rank = 16 * 4 * 64 * 64 // 4

        def preview(self, *, resident_bytes_per_rank, workspace_bytes_per_rank, concurrent_with=()):
            agg = int(resident_bytes_per_rank) + int(workspace_bytes_per_rank)
            return dict(
                aggregate_bytes_per_rank=agg,
                available_device_bytes_per_rank=16,  # force best is None
                device_budget_status="OVER",
                resident_bytes_per_rank=int(resident_bytes_per_rank),
                workspace_bytes_per_rank=int(workspace_bytes_per_rank),
            )

        def reserve(self, stage, *, resident_bytes_per_rank, workspace_bytes_per_rank, concurrent_with=()):
            row = self.preview(
                resident_bytes_per_rank=resident_bytes_per_rank,
                workspace_bytes_per_rank=workspace_bytes_per_rank,
                concurrent_with=concurrent_with,
            )
            row["status"] = row["device_budget_status"]
            return row

    hdr_t = dict(n_mu_logical=64, nspinor=1, n_q_full=4, n_q_irr=4, Kmax=256, factor_components=1)
    meta_t = SimpleNamespace(n_rmu=64, mu_basis=SimpleNamespace(n_packed=64), tangential_capacity=_TinyCap())
    with monkeypatch.context() as mp:
        mp.setattr(sigma_tangential, "_tangential_panel_tables", lambda *a, **kw: {"certificates": ()})
        mp.setattr(sigma_tangential, "_require_local_maps", lambda _c: None)
        s_face_full = sigma_tangential._tangential_memory_schedule(
            meta_t, hdr_t, mesh_xy=cpu_mesh_2x2, layout="face", extents=None, factors=1,
            prefer_axis=False,
        )
        assert s_face_full["factor_layout"] == "face" and s_face_full["column_capacity"] == 256
        mp.setattr(sigma_tangential, "tangential_panel_route", lambda *a, **kw: ("axis", None))
        s_axis = sigma_tangential._tangential_memory_schedule(
            meta_t, hdr_t, mesh_xy=cpu_mesh_2x2, layout="face", extents=None, factors=1,
            prefer_axis=False,
        )
        assert s_axis["factor_layout"] == "axis" and s_axis["column_capacity"] < 256

    # 5. response_bank._coulomb_algebra("distributed") resolves room outside @lru_cache + handles room=0,
    #    and tangential_ordered_delivery._ordered_eigh_room(room=0) wraps RoomExhausted cleanly.
    with monkeypatch.context() as mp:
        mp.setattr(memory, "room", lambda **kw: 0.0)
        exh = tangential_ordered_delivery._ordered_eigh_room("w36_eigh")
        assert isinstance(exh, distrib_la.RoomExhausted)
        alg_dist = response_bank._coulomb_algebra(
            cpu_mesh_2x2, 16, 16, layout="distributed", nb=2,
        )
        assert callable(alg_dist)

    # 6. isdf.core._transverse_inverse_kernels figures() on zero matrix yields finite eta == 0.0.
    _ridged, _copy_f, figures_fn = isdf_core._transverse_inverse_kernels(cpu_mesh_2x2, 4, 4)
    z_m = jax.device_put(np.zeros((1, 4, 4), dtype=np.complex128), NamedSharding(cpu_mesh_2x2, P(None, "x", "y")))
    _x_z, stats_z = figures_fn(z_m, z_m)
    eta_z = float(np.asarray(jax.device_get(stats_z))[0, 0])
    assert np.isfinite(eta_z) and eta_z == 0.0

    # 7. bse_stack_matvec.plan_w_blocks honors explicit TILE_BYTES overrides and scales smoothly with room_bytes.
    with monkeypatch.context() as mp:
        mp.setattr(tiles, "TILE_BYTES", 1 << 30)
        p_a = bse_stack_matvec.plan_w_blocks("xla", nk=512, ns=1, mu_loc=128, nu_loc=128, n_c=4, rank=4, room_bytes=15.2 * GIB)
        p_b = bse_stack_matvec.plan_w_blocks("xla", nk=512, ns=1, mu_loc=128, nu_loc=128, n_c=4, rank=4, room_bytes=15.8 * GIB)
        assert p_a == p_b
        mp.setattr(tiles, "TILE_BYTES", 1 << 16)
        p_small = bse_stack_matvec.plan_w_blocks("xla", nk=512, ns=1, mu_loc=128, nu_loc=128, n_c=4, rank=4, room_bytes=15.2 * GIB)
        assert p_small[0][0] * p_small[1][0] < p_a[0][0] * p_a[1][0]

    wall_s = time.perf_counter() - t0
    stress_ledger.record("cpu_w36_gw_glue_consolidations", warm_ms=wall_s * 1000.0, compiles=0)
    assert wall_s < 10.0
