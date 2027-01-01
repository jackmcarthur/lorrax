"""Real-GPU micro-stress & memory-workspace regression suite (CUDA 4xA100 & ROCm 4-GCD MI250X).

Imports ``runtime`` before ``numpy``/``jax``/``h5py`` to satisfy
``tools/lint/test_runtime_first.py`` and OpenBLAS spin policy.
"""
from __future__ import annotations

import contextlib
import gc
import time
import warnings
from types import SimpleNamespace

import runtime  # noqa: F401

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.sharding import NamedSharding, PartitionSpec as P  # noqa: E402

from common import collectives  # noqa: E402
from tests.stress._telemetry import (  # noqa: E402
    _cross_rank_max,
    compile_counts,
    compile_delta,
    gpu_hbm_stats,
    host_rss_mib,
    is_rank0,
    open_fd_snapshot,
    reset_gpu_peak_marker,
    sample_gpu_interval_peak_mib,
    trim_host_heap,
)

pytestmark = pytest.mark.stress_gpu


def _cross_rank_max_scalars(*vals: float) -> tuple[float, ...]:
    """Agree worst-case scalar telemetry across all MPI ranks before asserting/recording."""
    arr = _cross_rank_max(np.asarray(vals, dtype=np.float64))
    return tuple(float(v) for v in arr)


def _mesh_leg(mesh):
    """Return the canonical ``lxkit.PlatformLeg`` for ``mesh`` (CUDA, ROCM, or cpu)."""
    import distrib_la
    from lxkit import LEGS

    plat = distrib_la.mesh_platform(mesh)
    return LEGS.get(plat, LEGS["cpu"])


def _distributed_eigh_backend(leg) -> str:
    """Return the explicit distributed ``eigh`` FFI backend for ``leg``."""
    if leg.key == "CUDA":
        return "cusolvermp"
    if leg.key == "ROCM":
        return "elpa"
    return "auto"


def _put_face(arr: np.ndarray, mesh) -> jax.Array:
    spec = P(*([None] * (arr.ndim - 2)), "x", "y")
    return collectives.device_put_process_local(np.asarray(arr), NamedSharding(mesh, spec))


def _put_rep(arr: np.ndarray, mesh) -> jax.Array:
    return collectives.device_put_process_local(np.asarray(arr), NamedSharding(mesh, P()))


def _make_spd_stack_np(
    rng: np.random.Generator, nq: int, n: int, *, rank_k: int = 32, diag_lo: float = 0.5
) -> np.ndarray:
    """Fast deterministic full-rank Hermitian SPD stack ``(nq, n, n)`` identical on all ranks."""
    diag = np.linspace(diag_lo, diag_lo + 1.5, n, dtype=np.float64)
    out = np.zeros((nq, n, n), dtype=np.complex128)
    for q in range(nq):
        u = (
            rng.standard_normal((n, rank_k)) + 1j * rng.standard_normal((n, rank_k))
        ).astype(np.complex128)
        mat = (u @ u.conj().T) / float(rank_k)
        mat[np.diag_indices(n)] += diag + 0.05 * float(q)
        out[q] = 0.5 * (mat + mat.conj().T)
    return out


def _max_rel_err_sharded(a: jax.Array, b: jax.Array, mesh) -> float:
    """Device-side max relative error ``||a - b||_inf / max(||b||_inf, 1e-300)`` without host gather."""
    rep = NamedSharding(mesh, P())
    fn = jax.jit(
        lambda x, y: jnp.max(jnp.abs(x - y)) / jnp.maximum(jnp.max(jnp.abs(y)), 1e-300),
        out_shardings=rep,
    )
    return float(jax.device_get(fn(a, b)))


def _check_b_bh_c_identity(b_face: jax.Array, c_face: jax.Array, mesh) -> float:
    """Compute max_q ||(B_q B_q^H) C_q - I||_F / sqrt(n) on device across sampled q rows."""
    import distrib_la

    nq, n, _ = tuple(int(s) for s in c_face.shape)
    eye = _put_face(np.eye(n, dtype=np.complex128), mesh)
    rep = NamedSharding(mesh, P())
    norm_fn = jax.jit(
        lambda diff: jnp.linalg.norm(diff) / np.sqrt(float(n)),
        out_shardings=rep,
    )
    worst = 0.0
    sample_qs = sorted({0, nq // 2, nq - 1})
    for q in sample_qs:
        bq = b_face[q]
        cq = c_face[q]
        cinv = distrib_la.matmul(bq, bq, transb="C", mesh=mesh)
        prod = distrib_la.matmul(cinv, cq, mesh=mesh)
        err = float(jax.device_get(norm_fn(prod - eye)))
        worst = max(worst, err)
        cinv.delete()
        prod.delete()
    eye.delete()
    return worst


# ---------------------------------------------------------------------------
# Test 0: Tight-budget 4.5 GB lazy cuSOLVERMp + _factor_c_q_face (MUST RUN FIRST!)
# ---------------------------------------------------------------------------


def test_gpu_0_lazy_cusolvermp_and_tight_budget_factor(
    stress_gpu_mesh, stress_shared_dir, stress_ledger
):
    """Run FIRST: verify 4.5 GB _factor_c_q_face (resident/QHostSpill/QDiskSpill) opens ZERO cuSOLVERMp."""
    import distrib_la
    from distrib_la import _cusolvermp, workspace
    from common import gpu_utils
    from isdf import core as isdf_core

    leg = _mesh_leg(stress_gpu_mesh)
    is_cuda = leg.key == "CUDA"
    if is_cuda:
        assert not _cusolvermp.has_context(stress_gpu_mesh, col_major=False), (
            "cuSOLVERMp context was already open before test_gpu_0!"
        )
        assert not _cusolvermp.has_context(stress_gpu_mesh, col_major=True)

    # Wire multi-rank agreed 4.5 GB tight budget via canonical gpu_utils.resolve_device_budget_gb.
    gpu_utils.resolve_device_budget_gb(4.5)
    try:
        # Verify pricing / workspace queries never open cuSOLVERMp.
        mp_plan = distrib_la.plan("eigh", stress_gpu_mesh, backend="auto", n=2048, budget_bytes=int(4.5e9))
        ws_est = workspace.workspace_bytes_per_rank(mp_plan, "eigh", ((2048, 2048),), np.complex128)
        assert ws_est >= 0
        if is_cuda:
            assert not _cusolvermp.has_context(stress_gpu_mesh, col_major=False)

        nq, n = 16, 1024
        rng = np.random.default_rng(35001)
        c_np = _make_spd_stack_np(rng, nq, n, rank_k=32, diag_lo=0.6)
        c_ref_dev = _put_face(c_np, stress_gpu_mesh)

        gc.collect()
        live0 = reset_gpu_peak_marker(stress_gpu_mesh)

        # 1. Resident C_q (consume=True) under 4.5 GB tight budget.
        c_res = _put_face(c_np, stress_gpu_mesh)
        b_res = isdf_core._factor_c_q_face(
            c_res, stress_gpu_mesh, n_rmu_logical=n, zeta_rcond=1e-10, consume=True,
        )
        jax.block_until_ready(b_res)
        err_res = _check_b_bh_c_identity(b_res, c_ref_dev, stress_gpu_mesh)
        assert err_res < 1e-10, f"Resident _factor_c_q_face B B^H C != I: {err_res:.3e}"
        b_res.delete()
        if is_cuda:
            assert not _cusolvermp.has_context(stress_gpu_mesh, col_major=False), (
                "Tight-budget resident _factor_c_q_face unexpectedly opened cuSOLVERMp!"
            )

        # 2. QHostSpill C_q (consume=True, timed warm run).
        c_for_host = _put_face(c_np, stress_gpu_mesh)
        c_host = collectives.spill_to_q_host(c_for_host, delete=True)
        t_warm0 = time.perf_counter()
        b_host = isdf_core._factor_c_q_face(
            c_host, stress_gpu_mesh, n_rmu_logical=n, zeta_rcond=1e-10, consume=True,
        )
        jax.block_until_ready(b_host)
        warm_ms = (time.perf_counter() - t_warm0) * 1000.0
        err_host = _check_b_bh_c_identity(b_host, c_ref_dev, stress_gpu_mesh)
        assert err_host < 1e-10, f"QHostSpill _factor_c_q_face B B^H C != I: {err_host:.3e}"
        b_host.delete()
        if is_cuda:
            assert not _cusolvermp.has_context(stress_gpu_mesh, col_major=False), (
                "Tight-budget QHostSpill _factor_c_q_face unexpectedly opened cuSOLVERMp!"
            )

        # 3. QDiskSpill C_q (consume=True).
        disk_dir = stress_shared_dir / "gpu0_qdisk"
        if is_rank0():
            disk_dir.mkdir(parents=True, exist_ok=True)
        collectives.barrier("stress_gpu0_disk_dir")
        c_for_disk = _put_face(c_np, stress_gpu_mesh)
        c_disk = collectives.spill_to_q_disk(
            c_for_disk, delete=True, scratch_dir=str(disk_dir), tag="gpu0_cq",
        )
        try:
            b_disk = isdf_core._factor_c_q_face(
                c_disk,
                stress_gpu_mesh,
                n_rmu_logical=n,
                zeta_rcond=1e-10,
                consume=True,
                disk_spill_dir=str(disk_dir),
            )
            jax.block_until_ready(b_disk)
            err_disk = _check_b_bh_c_identity(b_disk, c_ref_dev, stress_gpu_mesh)
            assert err_disk < 1e-10, f"QDiskSpill _factor_c_q_face B B^H C != I: {err_disk:.3e}"
            b_disk.delete()
        finally:
            collectives.release_host_spill(c_disk)
        c_ref_dev.delete()
        if is_cuda:
            assert not _cusolvermp.has_context(stress_gpu_mesh, col_major=False), (
                "Tight-budget QDiskSpill _factor_c_q_face unexpectedly opened cuSOLVERMp!"
            )

        # Steady-state leak check across 2 repeat QHostSpill calls (warm RSS baseline).
        gc.collect()
        trim_host_heap()
        live_s0, _ = gpu_hbm_stats(stress_gpu_mesh)
        rss_s0, _ = host_rss_mib()
        for _ in range(2):
            ch = collectives.spill_to_q_host(_put_face(c_np, stress_gpu_mesh), delete=True)
            bh = isdf_core._factor_c_q_face(
                ch, stress_gpu_mesh, n_rmu_logical=n, zeta_rcond=1e-10, consume=True,
            )
            jax.block_until_ready(bh)
            bh.delete()
        gc.collect()
        trim_host_heap()
        live_end, peak_mib = sample_gpu_interval_peak_mib(stress_gpu_mesh)
        rss1, _ = host_rss_mib()
        hbm_leak = max(0.0, live_end - live_s0)
        warm_ms, rss_leak = _cross_rank_max_scalars(warm_ms, max(0.0, rss1 - rss_s0))
    finally:
        gpu_utils.resolve_device_budget_gb()

    # 4.5 GB decimal budget = 4291.53 MiB.
    assert peak_mib < 4500.0 / (1.048576), f"Peak HBM {peak_mib:.1f} MiB exceeded 4.5 GB budget!"
    assert hbm_leak <= 16.0, f"HBM leak {hbm_leak:.2f} MiB > 16.0 MiB"
    collectives.barrier("stress_gpu0_leftover_check")
    leftover_n = float(len(list(disk_dir.iterdir()))) if is_rank0() else 0.0
    (leftover_max,) = _cross_rank_max_scalars(leftover_n)
    assert leftover_max == 0.0, f"Leftover scratch files ({int(leftover_max)}) in {disk_dir}"

    stress_ledger.record(
        "gpu_0_lazy_cusolvermp_tight_budget_factor",
        hbm_peak_mib=peak_mib,
        warm_ms=warm_ms,
        compiles=0,
        hbm_leak_mib=hbm_leak,
        rss_leak_mib=rss_leak,
        extra={"live0_mib": round(live0, 2), "err_res": err_res, "err_host": err_host, "err_disk": err_disk},
    )
    stress_ledger.assert_within_baseline("gpu_0_lazy_cusolvermp_tight_budget_factor")


# ---------------------------------------------------------------------------
# Test 1: distrib_la local-batch lazy + round-7/7 tail + real cuSOLVERMp roofline
# ---------------------------------------------------------------------------


def test_gpu_1_distrib_la_lazy_and_adversarial_roofline(stress_gpu_mesh, stress_ledger):
    """Verify local-batch (incl nb=5 zero-padded tail cut=1e-6) stays lazy, then roofline distributed eigh/LU."""
    import distrib_la
    from distrib_la import _cusolvermp, workspace
    from distrib_la._result_check import eigh_errors
    from common import gpu_utils
    from runtime.aot_memory import compiled_price

    gpu_utils.resolve_device_budget_gb()
    leg = _mesh_leg(stress_gpu_mesh)
    platform = leg.key
    is_cuda = platform == "CUDA"
    is_rocm = platform == "ROCM"
    eigh_backend = _distributed_eigh_backend(leg)
    lu_backend = "cusolvermp" if is_cuda else "auto"

    # Part A: local-batch eigh/solve_lu + compiled_price/workspace MUST NOT open cuSOLVERMp.
    if is_cuda:
        assert not _cusolvermp.has_context(stress_gpu_mesh, col_major=False)

    rng = np.random.default_rng(35002)
    n_loc = 1024
    c16 = _make_spd_stack_np(rng, 16, n_loc, rank_k=32, diag_lo=0.5)
    p_eigh_loc = distrib_la.plan(
        "eigh", stress_gpu_mesh, backend="off", batched_route=distrib_la.ROUTE_BATCH_RESHARD, n=n_loc,
    )
    p_lu_loc = distrib_la.plan(
        "solve_lu", stress_gpu_mesh, backend="off", batched_route=distrib_la.ROUTE_BATCH_RESHARD, n=n_loc,
    )

    a16 = _put_face(c16, stress_gpu_mesh)
    w16, v16 = p_eigh_loc.batched(a16)
    jax.block_until_ready((w16, v16))
    r16, o16 = eigh_errors(a16, w16, v16, mesh=stress_gpu_mesh, cut=1e-6)
    assert float(jax.device_get(r16)) < 1e-11 and float(jax.device_get(o16)) < 1e-11
    w16.delete()
    v16.delete()

    # Exact round 7/7 repro: nb=5 with zero-padded tail slot checked at cut=1e-6 (never NaN!).
    c5 = c16[:5].copy()
    c5[-1] = 0.0
    a5 = _put_face(c5, stress_gpu_mesh)
    w5, v5 = p_eigh_loc.batched(a5)
    jax.block_until_ready((w5, v5))
    r5, o5 = eigh_errors(a5, w5, v5, mesh=stress_gpu_mesh, cut=1e-6)
    r5_f, o5_f = float(jax.device_get(r5)), float(jax.device_get(o5))
    assert np.isfinite(r5_f) and np.isfinite(o5_f) and r5_f < 1e-11 and o5_f < 1e-11
    w5_h = np.asarray(collectives.gather_to_host(w5))
    assert np.all(w5_h[-1] == 0.0), "Zero-padded tail slot eigenvalues must be exact 0.0"
    a5.delete()
    w5.delete()
    v5.delete()

    # local-batch solve_lu (n=1024, nb=16).
    rhs16 = _put_face(
        (rng.standard_normal((16, n_loc, 16)) + 1j * rng.standard_normal((16, n_loc, 16))).astype(np.complex128),
        stress_gpu_mesh,
    )
    x16 = p_lu_loc.batched(a16, rhs16)
    jax.block_until_ready(x16)
    ax16 = distrib_la.matmul(a16, x16, mesh=stress_gpu_mesh)
    assert _max_rel_err_sharded(ax16, rhs16, stress_gpu_mesh) < 1e-11
    a16.delete()
    rhs16.delete()
    x16.delete()
    ax16.delete()

    # compiled_price & workspace_bytes_per_rank on distributed eigh plan before opening context.
    face_2d = NamedSharding(stress_gpu_mesh, P("x", "y"))
    n_big = 2048
    p_eigh_dist = distrib_la.plan("eigh", stress_gpu_mesh, backend=eigh_backend, n=n_big)
    if is_cuda or is_rocm:
        assert p_eigh_dist.backend == eigh_backend, (
            f"Expected distributed eigh backend={eigh_backend!r} on {platform}, got {p_eigh_dist.backend!r}"
        )
    p_lu_dist = distrib_la.plan("solve_lu", stress_gpu_mesh, backend=lu_backend, n=n_big)
    ws_big = workspace.workspace_bytes_per_rank(p_eigh_dist, "eigh", ((n_big, n_big),), np.complex128)
    if is_cuda:
        assert ws_big > 0
    else:
        # On ROCm (BFC allocator), ELPA's pool lives inside the XLA BFC arena and
        # rocsolver batched eigh returns 0 external workspace outside compiled buffers.
        assert ws_big >= 0
    price_probe = compiled_price(
        jax.jit(lambda x: x * 2.0, in_shardings=(face_2d,), out_shardings=face_2d),
        jax.ShapeDtypeStruct((n_big, n_big), jnp.complex128, sharding=face_2d),
        ranks=int(stress_gpu_mesh.size),
        face=True,
        source="gpu1_price_probe",
    )
    assert price_probe.bytes() > 0
    if is_cuda:
        assert not _cusolvermp.has_context(stress_gpu_mesh, col_major=False), (
            "local-batch / pricing opened cuSOLVERMp prematurely!"
        )

    # Part B: real distributed eigh (cuSOLVERMp on CUDA, ELPA on ROCm; n=2048 + padded n=2064) & solve_lu (n=2048).
    gc.collect()
    reset_gpu_peak_marker(stress_gpu_mesh)

    mat_2048 = _make_spd_stack_np(rng, 1, n_big, rank_k=48, diag_lo=0.5)[0]
    a_big = _put_face(mat_2048, stress_gpu_mesh)
    w_big, v_big = p_eigh_dist(a_big)
    jax.block_until_ready((w_big, v_big))
    r_big, o_big = eigh_errors(a_big, w_big, v_big, mesh=stress_gpu_mesh, cut=None)
    assert float(jax.device_get(r_big)) < 1e-11 and float(jax.device_get(o_big)) < 1e-11
    w_big.delete()
    v_big.delete()

    # Padded degenerate n=2064 (+16 exact zero rows/cols and 4-fold degenerate diagonal cluster).
    n_pad = 2064
    mat_pad = np.zeros((n_pad, n_pad), dtype=np.complex128)
    mat_pad[:n_big, :n_big] = mat_2048
    p_eigh_pad = distrib_la.plan("eigh", stress_gpu_mesh, backend=eigh_backend, n=n_pad)
    if is_cuda or is_rocm:
        assert p_eigh_pad.backend == eigh_backend
    a_pad = _put_face(mat_pad, stress_gpu_mesh)
    w_pad, v_pad = p_eigh_pad(a_pad)
    jax.block_until_ready((w_pad, v_pad))
    r_pad, o_pad = eigh_errors(a_pad, w_pad, v_pad, mesh=stress_gpu_mesh, cut=1e-6)
    assert float(jax.device_get(r_pad)) < 1e-11 and float(jax.device_get(o_pad)) < 1e-11
    a_pad.delete()
    w_pad.delete()
    v_pad.delete()

    # Distributed solve_lu (n=2048, batch=1).
    rhs_big = _put_face(
        (rng.standard_normal((1, n_big, 64)) + 1j * rng.standard_normal((1, n_big, 64))).astype(np.complex128),
        stress_gpu_mesh,
    )
    a_big_3d = _put_face(mat_2048[None], stress_gpu_mesh)
    x_big = p_lu_dist.batched(a_big_3d, rhs_big)
    jax.block_until_ready(x_big)
    ax_big = distrib_la.matmul(a_big_3d, x_big, mesh=stress_gpu_mesh)
    assert _max_rel_err_sharded(ax_big, rhs_big, stress_gpu_mesh) < 1e-11
    a_big_3d.delete()
    rhs_big.delete()
    x_big.delete()
    ax_big.delete()

    # Steady-state timing, leak, and 0-extra-compile check across 4 warm iterations of n=2048 eigh.
    # Sample warm RSS after permanent cuSOLVERMp/NCCL init & cold compiles so only steady-state drift is checked.
    gc.collect()
    live_s0, _ = gpu_hbm_stats(stress_gpu_mesh)
    rss_s0, _ = host_rss_mib()
    c_before = compile_counts()
    t_warm0 = time.perf_counter()
    for _ in range(4):
        ww, vv = p_eigh_dist(a_big)
        jax.block_until_ready((ww, vv))
        ww.delete()
        vv.delete()
    warm_ms_loc = (time.perf_counter() - t_warm0) * 1000.0 / 4.0
    c_after = compile_counts()
    extra_comp = compile_delta(c_before, c_after)
    gc.collect()
    live_end, peak_mib = sample_gpu_interval_peak_mib(stress_gpu_mesh)
    a_big.delete()
    rss1, _ = host_rss_mib()
    hbm_leak = max(0.0, live_end - live_s0)
    warm_ms, rss_leak, extra_comp_f = _cross_rank_max_scalars(
        warm_ms_loc, max(0.0, rss1 - rss_s0), float(extra_comp)
    )
    extra_comp = int(extra_comp_f)

    assert extra_comp == 0, f"Extra compiles during steady-state {p_eigh_dist.backend} eigh: {extra_comp}"
    assert hbm_leak <= 16.0, f"HBM leak {hbm_leak:.2f} MiB > 16.0 MiB"

    stress_ledger.record(
        "gpu_1_distrib_la_local_batch_and_cusolvermp",
        hbm_peak_mib=peak_mib,
        warm_ms=warm_ms,
        compiles=extra_comp,
        hbm_leak_mib=hbm_leak,
        rss_leak_mib=rss_leak,
        extra={
            "platform": platform,
            "eigh_backend": p_eigh_dist.backend,
            "cusolvermp_open": bool(_cusolvermp.has_context(stress_gpu_mesh)) if is_cuda else False,
        },
    )
    stress_ledger.assert_within_baseline("gpu_1_distrib_la_local_batch_and_cusolvermp")


# ---------------------------------------------------------------------------
# Test 2: a SUMMA panel's transfers run behind the product of the panel before
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nq", (1, 4))
def test_gpu_2_panel_transfers_hide_behind_the_product(stress_gpu_mesh, nq):
    """The compiled panel loop starts both all-gathers, multiplies, and only then waits for them.

    Read from the schedule itself: with the scheduler's option set the loop still waited for the
    larger transfer before every product (2026-12-30), and a test of the option could not see it.
    """
    import re

    import distrib_la

    if distrib_la.cuda_lhs_compiler_options(stress_gpu_mesh) is None:
        pytest.skip("no asynchronous collectives on this leg")
    face = NamedSharding(stress_gpu_mesh, P(None, "x", "y"))
    product = distrib_la.cuda_lhs_jit(
        stress_gpu_mesh,
        lambda a, b: distrib_la.matmul(
            a, b, mesh=stress_gpu_mesh, backend="distributed", batched_route="auto"),
        out_shardings=face)
    operand = jax.ShapeDtypeStruct((nq, 4096, 4096), jnp.complex128, sharding=face)
    text = product.lower(operand, operand).compile().as_text()
    name = r"all-gather-start|all-gather-done|lorrax_cublas_local_prepared_active_range_gemm"
    loops = [re.findall(rf"(?:= [^\n]*? |custom_call_target=\")({name})", body)
             for body in re.findall(r"\{\n(.*?)^\}", text, re.S | re.M)
             if "all-gather-start" in body and "custom_call_target=\"lorrax_cublas" in body
             and "/while/body" in body]
    assert loops, "no panel loop found in the compiled product"
    for ops in loops:
        assert [o.rsplit("-", 1)[-1] if "gather" in o else "gemm" for o in ops] == [
            "start", "start", "gemm", "done", "done"], ops


# ---------------------------------------------------------------------------
# Test 3: Live CUDA kconv (modes 0/1) + _sigma_subtile_kernel parity & throughput
# ---------------------------------------------------------------------------


def test_gpu_3_kconv_and_sigma_subtile_throughput(stress_gpu_mesh, stress_ledger):
    """Benchmark CUDA kconv modes 0/1 (4x4x4 ns=2) and _sigma_subtile_kernel vs xla_reference()."""
    from common import gpu_utils
    from common.wfn_layout import PSI_MUN_SPEC, PSI_NMU_SPEC
    from ffi import fft as ffi_fft
    from gw import ppm_tau_kernel, subtile_stream
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from runtime.aot_memory import compiled_peak_summary
    from symmetry_maps import QirrOperator, SymMaps

    gpu_utils.resolve_device_budget_gb()
    px, py = int(stress_gpu_mesh.shape["x"]), int(stress_gpu_mesh.shape["y"])
    rng = np.random.default_rng(35003)

    gc.collect()
    reset_gpu_peak_marker(stress_gpu_mesh)

    # 1. kconv mode 0 (make_fused_conv_kpair) on (4, 4, 4), ns=2.
    kg = (4, 4, 4)
    nk = int(np.prod(kg))
    ns = 2
    col_g, mu_g = 16 * px, 16 * py
    spec_pair = P(None, None, None, None, "x", "y", None)
    a_pair_np = (
        rng.standard_normal(kg + (ns, col_g, mu_g, ns))
        + 1j * rng.standard_normal(kg + (ns, col_g, mu_g, ns))
    ).astype(np.complex128)
    b_pair_np = (
        rng.standard_normal(kg + (ns, col_g, mu_g, ns))
        + 1j * rng.standard_normal(kg + (ns, col_g, mu_g, ns))
    ).astype(np.complex128)
    a_pair = collectives.device_put_process_local(a_pair_np, NamedSharding(stress_gpu_mesh, spec_pair))
    b_pair = collectives.device_put_process_local(b_pair_np, NamedSharding(stress_gpu_mesh, spec_pair))
    v_kw = dict(
        perm_l=np.array([0, 1], dtype=np.int32),
        phase_l=np.array([1.0 + 0j, 1.0j], dtype=np.complex128),
        perm_r=np.array([1, 0], dtype=np.int32),
        phase_r=np.array([1.0 + 0j, -1.0 + 0j], dtype=np.complex128),
    )

    def _build_pair(ref: bool):
        ctx = ffi_fft.xla_reference() if ref else contextlib.nullcontext()
        with ctx:
            fn = ffi_fft.make_fused_conv_kpair(stress_gpu_mesh, kg, **v_kw)
        return jax.jit(
            jax.shard_map(
                fn,
                mesh=stress_gpu_mesh,
                in_specs=(spec_pair, spec_pair),
                out_specs=P(None, None, None, "x", "y"),
                check_vma=False,
            )
        )

    pair_nat = _build_pair(False)
    pair_ref = _build_pair(True)
    y_pair_nat = pair_nat(a_pair, b_pair)
    y_pair_ref = pair_ref(a_pair, b_pair)
    jax.block_until_ready((y_pair_nat, y_pair_ref))
    err_m0 = _max_rel_err_sharded(y_pair_nat, y_pair_ref, stress_gpu_mesh)
    assert err_m0 < 1e-11, f"kconv mode 0 parity vs xla_reference failed: {err_m0:.3e}"
    y_pair_nat.delete()
    y_pair_ref.delete()

    # 2. kconv mode 1 (make_fused_conv_kparent) on (4, 4, 4), ns=2.
    n_parent, ops = 10, 3
    ml, nl = 16, 16
    spec_par = P(None, None, "x", None, "y")
    d_l_np = (
        rng.standard_normal((n_parent, ns, ml * px, ns, nl * py))
        + 1j * rng.standard_normal((n_parent, ns, ml * px, ns, nl * py))
    ).astype(np.complex128)
    d_r_np = (
        rng.standard_normal((n_parent, ns, ml * px, ns, nl * py))
        + 1j * rng.standard_normal((n_parent, ns, ml * px, ns, nl * py))
    ).astype(np.complex128)
    irr = rng.integers(0, n_parent, nk).astype(np.int32)
    irr[:n_parent] = np.arange(n_parent, dtype=np.int32)
    sym_idx = rng.integers(0, ops, nk).astype(np.int32)
    left_map = np.stack([rng.permutation(ml) for _ in range(ops)]).astype(np.int32)
    right_map = np.stack([rng.permutation(nl) for _ in range(ops)]).astype(np.int32)
    left_map[0], right_map[0] = np.arange(ml, dtype=np.int32), np.arange(nl, dtype=np.int32)
    l_wrap = rng.integers(-1, 2, (ops, ml, 3)).astype(np.float64)
    r_wrap = rng.integers(-1, 2, (ops, nl, 3)).astype(np.float64)
    q_par = rng.random((n_parent, 3)).astype(np.float64)
    trs_arr = (rng.random(nk) < 0.4).astype(np.int32)
    coef_l = (
        rng.standard_normal((nk, ns * ns, ns * ns)) + 1j * rng.standard_normal((nk, ns * ns, ns * ns))
    ).astype(np.complex128)
    coef_r = (
        rng.standard_normal((nk, ns * ns, ns * ns)) + 1j * rng.standard_normal((nk, ns * ns, ns * ns))
    ).astype(np.complex128)
    tables_rep = tuple(_put_rep(t, stress_gpu_mesh) for t in (
        irr, sym_idx, left_map, right_map, l_wrap, r_wrap, q_par, trs_arr, coef_l, coef_r
    ))
    d_l = collectives.device_put_process_local(d_l_np, NamedSharding(stress_gpu_mesh, spec_par))
    d_r = collectives.device_put_process_local(d_r_np, NamedSharding(stress_gpu_mesh, spec_par))

    def _build_parent(ref: bool):
        ctx = ffi_fft.xla_reference() if ref else contextlib.nullcontext()
        with ctx:
            fn = ffi_fft.make_fused_conv_kparent(
                stress_gpu_mesh, kg, ns, (ml, nl), centroid_major=True, **v_kw,
            )
        return jax.jit(
            jax.shard_map(
                lambda a, b, *tabs: fn(a, b, tabs),
                mesh=stress_gpu_mesh,
                in_specs=(spec_par, spec_par) + (P(),) * len(tables_rep),
                out_specs=P(None, "x", "y"),
                check_vma=False,
            )
        )

    par_nat = _build_parent(False)
    par_ref = _build_parent(True)
    y_par_nat = par_nat(d_l, d_r, *tables_rep)
    y_par_ref = par_ref(d_l, d_r, *tables_rep)
    jax.block_until_ready((y_par_nat, y_par_ref))
    err_m1 = _max_rel_err_sharded(y_par_nat, y_par_ref, stress_gpu_mesh)
    assert err_m1 < 1e-11, f"kconv mode 1 parity vs xla_reference failed: {err_m1:.3e}"
    y_par_nat.delete()
    y_par_ref.delete()

    # 3. _sigma_subtile_kernel parity vs xla_reference() + AOT compiled_peak_summary + 5 warm iters.
    sig_kg = (2, 2, 2)
    sig_nk = int(np.prod(sig_kg))
    fft_grid = (8, 8, 8)
    mu_s, nb_s, nb_sig_s = 32 * px, 32, 8
    kf = np.stack(np.unravel_index(np.arange(sig_nk), sig_kg), axis=1) / np.asarray(sig_kg, dtype=np.float64)
    wfn_stub = SimpleNamespace(
        kgrid=sig_kg,
        kpoints=kf,
        nrk=sig_nk,
        nspinor=ns,
        sym_matrices=np.eye(3, dtype=np.int32)[None],
        sym_translations=np.zeros((1, 3), dtype=np.float64),
        bvec=np.eye(3, dtype=np.float64) * 2.0 * np.pi,
        avec=np.eye(3, dtype=np.float64),
        trs_holds=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sym = SymMaps(wfn_stub)
    cidx = np.stack(np.unravel_index(np.arange(mu_s), fft_grid), axis=1).astype(np.int32)
    kplan = build_centroid_k_unfold_plan(sym, cidx, fft_grid, stress_gpu_mesh, nspinor=ns, parent_k_frac=kf)
    mun = collectives.device_put_process_local(
        (rng.standard_normal((sig_nk, ns, mu_s, nb_s)) + 1j * rng.standard_normal((sig_nk, ns, mu_s, nb_s))).astype(np.complex128),
        NamedSharding(stress_gpu_mesh, PSI_MUN_SPEC),
    )
    nmu = collectives.device_put_process_local(
        (rng.standard_normal((sig_nk, nb_s, ns, mu_s)) + 1j * rng.standard_normal((sig_nk, nb_s, ns, mu_s))).astype(np.complex128),
        NamedSharding(stress_gpu_mesh, PSI_NMU_SPEC),
    )
    proj_nmu = collectives.device_put_process_local(
        (rng.standard_normal((sig_nk, nb_sig_s, ns, mu_s)) + 1j * rng.standard_normal((sig_nk, nb_sig_s, ns, mu_s))).astype(np.complex128),
        NamedSharding(stress_gpu_mesh, PSI_NMU_SPEC),
    )
    proj_mun = collectives.device_put_process_local(
        (rng.standard_normal((sig_nk, ns, mu_s, nb_sig_s)) + 1j * rng.standard_normal((sig_nk, ns, mu_s, nb_sig_s))).astype(np.complex128),
        NamedSharding(stress_gpu_mesh, PSI_MUN_SPEC),
    )
    faces = (mun, nmu, proj_nmu, proj_mun)
    place_ex = subtile_stream.green_operand_program(stress_gpu_mesh, "face").lower(*faces).compile()
    placed = place_ex(*faces)
    prep_in = subtile_stream._with_borrowed_green_faces("face", faces, placed)

    w_vals = _put_face(
        (rng.standard_normal((sig_nk, mu_s, mu_s)) + 1j * rng.standard_normal((sig_nk, mu_s, mu_s))).astype(np.complex128),
        stress_gpu_mesh,
    )
    w_op = QirrOperator.of(w_vals).with_load(stress_gpu_mesh)
    g_load = ppm_tau_kernel.sigma_kconv_tables(stress_gpu_mesh, kplan)
    e_k = _put_rep(np.linspace(-2.0, 2.0, sig_nk * nb_s).reshape(sig_nk, nb_s), stress_gpu_mesh)
    m_k = _put_rep(np.ones((sig_nk, nb_s), dtype=np.float64), stress_gpu_mesh)
    brs = ((0, 16), (16, nb_s))

    def _compile_sig(ref: bool):
        ctx = ffi_fft.xla_reference() if ref else contextlib.nullcontext()
        with ctx:
            kern, _price = ppm_tau_kernel._sigma_subtile_kernel(
                mesh_xy=stress_gpu_mesh,
                kgrid=sig_kg,
                brackets=brs,
                face_shape=(sig_nk, nb_s, mu_s, ns),
                face_band_extent=nb_sig_s,
                energy_windows=None,
                k_unfold_plan=kplan,
                q_wedge=w_op,
                sum_layout="face",
            )
            ex = jax.jit(
                lambda pr, e, m, wv, wl, gl: kern(*pr, e, m, 0.0, 0.3 + 0.1j, wv, None, wl, gl)
            ).lower(prep_in, e_k, m_k, w_op.values, w_op.load, g_load).compile()
        return ex

    sig_nat = _compile_sig(False)
    sig_ref = _compile_sig(True)
    aot_sum = compiled_peak_summary(sig_nat, name="gpu3_sigma_subtile")
    out_nat = sig_nat(prep_in, e_k, m_k, w_op.values, w_op.load, g_load)
    out_ref = sig_ref(prep_in, e_k, m_k, w_op.values, w_op.load, g_load)
    jax.block_until_ready((out_nat, out_ref))
    leaves_nat = [a for a in jax.tree.leaves(out_nat) if isinstance(a, jax.Array)]
    leaves_ref = [a for a in jax.tree.leaves(out_ref) if isinstance(a, jax.Array)]
    err_sig = max(_max_rel_err_sharded(x, y, stress_gpu_mesh) for x, y in zip(leaves_nat, leaves_ref))
    assert err_sig < 1e-11, f"_sigma_subtile_kernel parity vs xla_reference failed: {err_sig:.3e}"
    for arr in leaves_nat + leaves_ref:
        arr.delete()

    # 5 warm iterations measuring combined throughput, 0 extra compiles, and HBM/RSS stationarity.
    gc.collect()
    live_s0, _ = gpu_hbm_stats(stress_gpu_mesh)
    rss_s0, _ = host_rss_mib()
    c_before = compile_counts()
    t_warm0 = time.perf_counter()
    for _ in range(5):
        p0 = pair_nat(a_pair, b_pair)
        p1 = par_nat(d_l, d_r, *tables_rep)
        ps = sig_nat(prep_in, e_k, m_k, w_op.values, w_op.load, g_load)
        jax.block_until_ready((p0, p1, ps))
        p0.delete()
        p1.delete()
        for a in jax.tree.leaves(ps):
            if isinstance(a, jax.Array) and not a.is_deleted():
                a.delete()
    warm_ms_loc = (time.perf_counter() - t_warm0) * 1000.0 / 5.0
    c_after = compile_counts()
    extra_comp = compile_delta(c_before, c_after)
    gc.collect()
    live_end, peak_mib = sample_gpu_interval_peak_mib(stress_gpu_mesh)
    for arr in (a_pair, b_pair, d_l, d_r, mun, nmu, proj_nmu, proj_mun, w_vals, e_k, m_k):
        if not arr.is_deleted():
            arr.delete()
    for arr in jax.tree.leaves((placed, tables_rep, w_op.load, g_load)):
        if isinstance(arr, jax.Array) and not arr.is_deleted():
            arr.delete()
    rss1, _ = host_rss_mib()
    hbm_leak = max(0.0, live_end - live_s0)
    warm_ms, rss_leak, extra_comp_f = _cross_rank_max_scalars(
        warm_ms_loc, max(0.0, rss1 - rss_s0), float(extra_comp)
    )
    extra_comp = int(extra_comp_f)

    assert extra_comp == 0, f"Extra compiles in kconv/sigma warm loop: {extra_comp}"
    assert hbm_leak <= 16.0, f"HBM leak {hbm_leak:.2f} MiB > 16.0 MiB"

    stress_ledger.record(
        "gpu_3_kconv_and_sigma_subtile_throughput",
        hbm_peak_mib=peak_mib,
        warm_ms=warm_ms,
        compiles=extra_comp,
        hbm_leak_mib=hbm_leak,
        rss_leak_mib=rss_leak,
        extra={
            "err_m0": err_m0,
            "err_m1": err_m1,
            "err_sig": err_sig,
            "aot_sigma_total_mib": round(float(aot_sum["total_bytes"]) / (1 << 20), 2),
        },
    )
    stress_ledger.assert_within_baseline("gpu_3_kconv_and_sigma_subtile_throughput")


# ---------------------------------------------------------------------------
# Test 4: Real P=4 MPI PHDF5 _finalize_model suspend/resume + read_multi(20)
# ---------------------------------------------------------------------------


def test_gpu_4_slabio_real_phdf5_contig_suspend_resume_and_read_multi(
    stress_gpu_mesh, stress_shared_dir, stress_ledger
):
    """Real P=4 MPI PHDF5 _finalize_model torture sequence + 20-panel read_multi + 0 pending controls."""
    from ffi.common import ffi_loader
    from file_io.slab_io import SlabIO

    rng = np.random.default_rng(35004)
    sh3 = NamedSharding(stress_gpu_mesh, P(None, "x", "y"))

    n_q, n_side = 4, 128
    factor_ref = (
        rng.standard_normal((n_q, n_side, n_side)) + 1j * rng.standard_normal((n_q, n_side, n_side))
    ).astype(np.complex128)
    poles_ref = rng.uniform(0.1, 12.0, size=(n_q, 32)).astype(np.float64)
    n_panels = 20
    panel_shape = (2, 64, 64)
    panels_ref = [
        (rng.standard_normal(panel_shape) + 1j * rng.standard_normal(panel_shape)).astype(np.complex128)
        for _ in range(n_panels)
    ]
    reqs = [
        dict(name=f"panel_{i:02d}", shape=panel_shape, dtype=np.complex128, offset=(0, 0, 0))
        for i in range(n_panels)
    ]

    def _run_phdf5_cycle(tag: str) -> float:
        # 1. Exact _finalize_model torture sequence:
        #    create_dataset("factor", early_alloc=True) + create_dataset("poles2_ry2")
        #    -> batch 0 deferred write_slab("poles2_ry2", offset=(2, 0)) + write_slab("factor", async_contig=True)
        #    -> read_slab resume
        #    -> batch 1 write_slab("poles2_ry2", offset=(0, 0)) WITHOUT global_shape= + write_slab("factor", async_contig=True)
        #    -> close() -> reopen mode='r' byte-exact readback.
        torture_path = stress_shared_dir / f"gpu4_{tag}_finalize_torture.h5"
        multi_path = stress_shared_dir / f"gpu4_{tag}_read_multi_20.h5"

        with SlabIO(
            str(torture_path), mode="w", mesh=stress_gpu_mesh, expected_bytes=factor_ref.nbytes + poles_ref.nbytes
        ) as io:
            io.create_dataset("factor", shape=factor_ref.shape, dtype=np.complex128, early_alloc=True)
            io.create_dataset("poles2_ry2", shape=poles_ref.shape, dtype=np.float64)

            # Batch 0: deferred small write + async_contig writes for q=0, 1.
            io.write_slab("poles2_ry2", poles_ref[2:4], offset=(2, 0), require_finite=True)
            for q in (0, 1):
                fq = collectives.device_put_process_local(factor_ref[q : q + 1], sh3)
                io.write_slab(
                    "factor",
                    fq,
                    offset=(q, 0, 0),
                    async_contig=True,
                    overlap=True,
                    delete=True,
                    require_finite=True,
                )

            # Mid-stream read_slab forces suspend -> resume back to PHDF5 backend!
            mid_read = io.read_slab(
                "factor",
                shape=(1, n_side, n_side),
                dtype=np.complex128,
                offset=(0, 0, 0),
                partition_spec=P(None, "x", "y"),
            )
            np.testing.assert_array_equal(collectives.gather_to_host(mid_read), factor_ref[0:1])
            mid_read.delete()

            # Batch 1: partial write WITHOUT global_shape= + async_contig writes for q=2, 3.
            io.write_slab("poles2_ry2", poles_ref[0:2], offset=(0, 0), require_finite=True)
            for q in (2, 3):
                fq = collectives.device_put_process_local(factor_ref[q : q + 1], sh3)
                io.write_slab(
                    "factor",
                    fq,
                    offset=(q, 0, 0),
                    async_contig=True,
                    overlap=True,
                    delete=True,
                    require_finite=True,
                )

        with SlabIO(str(torture_path), mode="r", mesh=stress_gpu_mesh) as rio:
            got_factor = rio.read_slab(
                "factor", shape=factor_ref.shape, dtype=np.complex128, partition_spec=P(None, "x", "y"),
            )
            got_poles = rio.read_small("poles2_ry2")
            np.testing.assert_array_equal(collectives.gather_to_host(got_factor), factor_ref)
            np.testing.assert_array_equal(got_poles, poles_ref)
            got_factor.delete()

        # 2. read_multi on 20 sharded panels in ONE collective batch.
        with SlabIO(str(multi_path), mode="w", mesh=stress_gpu_mesh) as mio_w:
            for i in range(n_panels):
                nm = f"panel_{i:02d}"
                mio_w.create_dataset(nm, shape=panel_shape, dtype=np.complex128)
                arr_i = collectives.device_put_process_local(panels_ref[i], sh3)
                mio_w.write_slab(nm, arr_i, offset=(0, 0, 0), delete=True, require_finite=True)

        with SlabIO(str(multi_path), mode="r", mesh=stress_gpu_mesh) as mio_r:
            t_rm0 = time.perf_counter()
            got_panels = mio_r.read_multi(reqs, partition_spec=P(None, "x", "y"))
            jax.block_until_ready(got_panels)
            read_multi_ms = (time.perf_counter() - t_rm0) * 1000.0
            assert len(got_panels) == n_panels
            for i, arr_g in enumerate(got_panels):
                np.testing.assert_array_equal(collectives.gather_to_host(arr_g), panels_ref[i])
                arr_g.delete()

        collectives.barrier(f"stress_gpu4_{tag}_pre_unlink")
        if is_rank0():
            for p_clean in (torture_path, multi_path):
                if p_clean.exists():
                    p_clean.unlink()
        collectives.barrier(f"stress_gpu4_{tag}_post_unlink")
        return read_multi_ms

    # Round 0 warmup: initialize all one-time lazy PHDF5/h5py/contig/read_multi runtime state,
    # drain any background NVRTC/hipRTC prewarm threads (e.g. from test_gpu_3), then verify ZERO
    # file descriptors remain open against stress_shared_dir.
    plat = _mesh_leg(stress_gpu_mesh).key
    from ffi import fft as _ffi_fft
    if hasattr(_ffi_fft, "_drain_rtc_prewarm"):
        _ffi_fft._drain_rtc_prewarm(platform=plat)
    _run_phdf5_cycle("warm")
    gc.collect()
    trim_host_heap()

    _rtc_fd_tokens = ("nvrtc-include", "nvidia/cu13/include/", "nvidia/mathdx/", ".cubin", ".hsaco")

    def _non_rtc_fds() -> dict[int, str]:
        return {
            fd: tgt
            for fd, tgt in open_fd_snapshot().items()
            if not any(tok in tgt for tok in _rtc_fd_tokens)
        }

    fds_warm = _non_rtc_fds()
    dangling_warm = {fd: tgt for fd, tgt in fds_warm.items() if str(stress_shared_dir) in tgt}
    (n_dangling_warm,) = _cross_rank_max_scalars(float(len(dangling_warm)))
    assert n_dangling_warm == 0.0, f"Dangling SlabIO scratch FD after warm cycle: {dangling_warm}"

    # Round 1 steady-state measurement: exact 0 FD delta, 0 pending controls, steady warm_ms & RSS.
    fd_before = len(fds_warm)
    trim_host_heap()
    rss0, _ = host_rss_mib()
    reset_gpu_peak_marker(stress_gpu_mesh)
    t0 = time.perf_counter()
    warm_ms = _run_phdf5_cycle("steady")

    # Verify zero pending PHDF5 async controls and zero open fd leaks.
    assert ffi_loader.phdf5_pending_controls(platform=plat) == 0, (
        "PHDF5 pending async controls leaked after SlabIO close!"
    )

    gc.collect()
    trim_host_heap()
    fds_after = _non_rtc_fds()
    dangling_steady = {fd: tgt for fd, tgt in fds_after.items() if str(stress_shared_dir) in tgt}
    new_fds = {fd: tgt for fd, tgt in fds_after.items() if fd not in fds_warm}
    fd_after = len(fds_after)
    _, peak_mib = sample_gpu_interval_peak_mib(stress_gpu_mesh)
    rss1, _ = host_rss_mib()
    wall_s = time.perf_counter() - t0
    warm_ms, rss_leak, fd_delta_f, wall_s, n_dangling_f = _cross_rank_max_scalars(
        warm_ms, max(0.0, rss1 - rss0), float(fd_after - fd_before), wall_s, float(len(dangling_steady))
    )
    fd_delta = int(fd_delta_f)
    assert n_dangling_f == 0.0, f"Dangling SlabIO scratch FD after steady cycle: {dangling_steady}"
    assert fd_delta <= 0, (
        f"Open FD leak after steady PHDF5 stress: max delta={fd_delta} across ranks; "
        f"local new FDs={new_fds}"
    )

    stress_ledger.record(
        "gpu_4_slabio_phdf5_contig_suspend_resume",
        hbm_peak_mib=peak_mib,
        warm_ms=warm_ms,
        compiles=0,
        hbm_leak_mib=0.0,
        rss_leak_mib=rss_leak,
        extra={"wall_s": round(wall_s, 3), "fd_delta": fd_delta},
    )
    stress_ledger.assert_within_baseline("gpu_4_slabio_phdf5_contig_suspend_resume")


# ---------------------------------------------------------------------------
# Test 5: 10-round multi-tier QSpill Dyson + DiskPoleStore stationarity
# ---------------------------------------------------------------------------


def test_gpu_5_multitier_qspill_dyson_and_disk_poles_stationarity(
    stress_gpu_mesh, stress_shared_dir, stress_ledger
):
    """10-round dyson_sym_sweep_1q (nq=16, n=1024): Device == QHostSpill == QDiskSpill + stationarity."""
    from common import gpu_utils
    from gw.mpa.poles import DiskPoleStore, make_disk_pole_scratch_path
    from gw.w_dyson import dyson_sym_sweep_1q

    gpu_utils.resolve_device_budget_gb()
    rng = np.random.default_rng(35005)
    nq, n = 16, 1024
    pref = -0.10
    sh3 = NamedSharding(stress_gpu_mesh, P(None, "x", "y"))

    h_np = 0.25 * _make_spd_stack_np(rng, nq, n, rank_k=24, diag_lo=0.4)
    chi_np = 0.12 * _make_spd_stack_np(rng, nq, n, rank_k=24, diag_lo=0.2)

    scratch_dir = stress_shared_dir / "gpu5_multitier"
    if is_rank0():
        scratch_dir.mkdir(parents=True, exist_ok=True)
    collectives.barrier("stress_gpu5_scratch_dir")

    # Build Tier-1 (Device), Tier-2 (QHostSpill), and Tier-3 (QDiskSpill) sources for H_q & chi_q.
    h_dev = _put_face(h_np, stress_gpu_mesh)
    chi_dev = _put_face(chi_np, stress_gpu_mesh)
    h_host = collectives.spill_to_q_host(h_dev, delete=False)
    chi_host = collectives.spill_to_q_host(chi_dev, delete=False)

    gc.collect()
    reset_gpu_peak_marker(stress_gpu_mesh)

    with collectives.allocate_q_disk_spill(
        (nq, n, n), np.complex128, sh3, scratch_dir=str(scratch_dir), tag="gpu5_h", unlink_on_open=True,
    ) as h_disk, collectives.allocate_q_disk_spill(
        (nq, n, n), np.complex128, sh3, scratch_dir=str(scratch_dir), tag="gpu5_chi", unlink_on_open=True,
    ) as chi_disk:
        with collectives.AsyncQHostWriter() as wr:
            for q in range(nq):
                wr.submit(h_disk, q, _put_face(h_np[q : q + 1], stress_gpu_mesh), delete=True)
                wr.submit(chi_disk, q, _put_face(chi_np[q : q + 1], stress_gpu_mesh), delete=True)

        def _run_sweep(h_src, chi_src):
            wc = dyson_sym_sweep_1q(
                h_src,
                lambda _pos, q: (
                    chi_src[q : q + 1]
                    if isinstance(chi_src, jax.Array)
                    else collectives.slice_host_spill(chi_src, q, q + 1)
                ),
                q_indices=range(nq),
                n=n,
                pref=pref,
                mesh_xy=stress_gpu_mesh,
                backend="off",
                batched_route="auto",
                donate_chi=not isinstance(chi_src, jax.Array),
            )
            jax.block_until_ready(wc)
            return wc

        # 1. Exact 3-tier parity: Tier-1 Device == Tier-2 QHostSpill == Tier-3 QDiskSpill (< 1e-11).
        wc_dev = _run_sweep(h_dev, chi_dev)
        wc_host = _run_sweep(h_host, chi_host)
        wc_disk = _run_sweep(h_disk, chi_disk)
        err_t12 = _max_rel_err_sharded(wc_host, wc_dev, stress_gpu_mesh)
        err_t13 = _max_rel_err_sharded(wc_disk, wc_dev, stress_gpu_mesh)
        assert err_t12 < 1e-11, f"Tier-1 vs Tier-2 Dyson drift: {err_t12:.3e}"
        assert err_t13 < 1e-11, f"Tier-1 vs Tier-3 Dyson drift: {err_t13:.3e}"
        wc_dev.delete()
        wc_host.delete()
        wc_disk.delete()

        # 2. DiskPoleStore roundtrip parity on GPU P=4.
        pole_path = make_disk_pole_scratch_path(str(scratch_dir), tag="gpu5_poles")
        n_pole = 256
        om_np = rng.uniform(0.2, 6.0, size=(4, n_pole, n_pole)).astype(np.float64)
        b_np = (
            rng.standard_normal((4, n_pole, n_pole)) + 1j * rng.standard_normal((4, n_pole, n_pole))
        ).astype(np.complex128)
        v_np = np.ones((4, n_pole, n_pole), dtype=bool)
        pstore = DiskPoleStore(
            pole_path,
            n_p=1,
            n_q=4,
            n_mu_pad=n_pole,
            mesh_xy=stress_gpu_mesh,
            omega_dtype=np.float64,
            ordered=False,
            has_valid=True,
            owned=True,
        )
        pstore.open_write()
        try:
            for q in range(4):
                pstore.write_1q(
                    q,
                    _put_face(om_np[q : q + 1], stress_gpu_mesh),
                    _put_face(b_np[q : q + 1], stress_gpu_mesh),
                    _put_face(v_np[q : q + 1], stress_gpu_mesh),
                    delete=True,
                    overlap=True,
                )
            pstore.finish_writes()
            got_b = pstore.read_subtile_field(None, "B", 0, pstore.ml, 0, pstore.nl, p_lo=0, p_hi=1, q_indices=(0, 1, 2, 3))
            b_ref_d = _put_face(b_np[None], stress_gpu_mesh)
            assert _max_rel_err_sharded(got_b, b_ref_d, stress_gpu_mesh) == 0.0
            got_b.delete()
            b_ref_d.delete()
        finally:
            pstore.release(unlink=True)

        # 3. 10-round stationarity sweep (rounds 1..2 warm, rounds 3..10 measured for 0 leak & 0 compiles).
        tier_sources = (
            (h_dev, chi_dev),
            (h_host, chi_host),
            (h_disk, chi_disk),
        )
        live_r2 = 0.0
        rss_r2 = 0.0
        c_r2: dict[str, int] = {}
        t_steady_ms = 0.0
        steady_rounds = 0
        for rnd in range(1, 11):
            h_s, chi_s = tier_sources[(rnd - 1) % 3]
            t_r0 = time.perf_counter()
            wc_r = _run_sweep(h_s, chi_s)
            dt_ms = (time.perf_counter() - t_r0) * 1000.0
            wc_r.delete()
            if rnd == 2:
                gc.collect()
                trim_host_heap()
                live_r2, _ = gpu_hbm_stats(stress_gpu_mesh)
                rss_r2, _ = host_rss_mib()
                c_r2 = compile_counts()
            elif rnd >= 3:
                t_steady_ms += dt_ms
                steady_rounds += 1

        gc.collect()
        trim_host_heap()
        live_r10, peak_mib = sample_gpu_interval_peak_mib(stress_gpu_mesh)
        rss_r10, _ = host_rss_mib()
        c_r10 = compile_counts()

    collectives.release_host_spill(h_host)
    collectives.release_host_spill(chi_host)
    h_dev.delete()
    chi_dev.delete()

    hbm_leak = max(0.0, live_r10 - live_r2)
    extra_comp_loc = compile_delta(c_r2, c_r10)
    warm_ms, rss_leak, extra_comp_f = _cross_rank_max_scalars(
        t_steady_ms / max(1, steady_rounds), max(0.0, rss_r10 - rss_r2), float(extra_comp_loc)
    )
    extra_comp = int(extra_comp_f)

    collectives.barrier("stress_gpu5_leftover_check")
    leftover_n = float(len(list(scratch_dir.iterdir()))) if is_rank0() else 0.0
    (leftover_max,) = _cross_rank_max_scalars(leftover_n)
    assert leftover_max == 0.0, f"Leftover scratch files ({int(leftover_max)}) in {scratch_dir}"

    assert extra_comp == 0, f"Extra compiles during steady rounds 3..10: {extra_comp}"
    assert hbm_leak <= 16.0, f"Stationarity HBM leak {hbm_leak:.2f} MiB > 16.0 MiB"
    assert rss_leak <= 64.0, f"Stationarity RSS leak {rss_leak:.2f} MiB > 64.0 MiB"

    stress_ledger.record(
        "gpu_5_multitier_qspill_dyson_stationarity",
        hbm_peak_mib=peak_mib,
        warm_ms=warm_ms,
        compiles=extra_comp,
        hbm_leak_mib=hbm_leak,
        rss_leak_mib=rss_leak,
        extra={"err_t12": err_t12, "err_t13": err_t13},
    )
    stress_ledger.assert_within_baseline("gpu_5_multitier_qspill_dyson_stationarity")


# ---------------------------------------------------------------------------
# Test 6: Scorecard validation & total <= 300 s wall-time budget
# ---------------------------------------------------------------------------


def test_gpu_6_scorecard_and_total_time_budget(stress_gpu_mesh, stress_ledger):
    """Assert total GPU stress wall-time <= 300 s and validate baseline tolerances."""
    del stress_gpu_mesh
    assert hasattr(runtime, "initialize_communicator_stack")
    (elapsed_s,) = _cross_rank_max_scalars(stress_ledger.elapsed_s)
    stress_ledger.assert_within_baseline()
    assert elapsed_s <= 300.0, (
        f"GPU stress suite ({stress_ledger.platform}) exceeded 300 s budget: {elapsed_s:.2f} s"
    )
