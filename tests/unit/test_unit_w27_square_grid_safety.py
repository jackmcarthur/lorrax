"""Wave 27A unit tests — Group-Release Correctness & Square-Grid Robustness Fixes.

Covers all 6 audit fixes from Square-Grid Audit ``859f58f3``:
1. Dyson A-build ``build_over`` parity in ``screening_host_staging_plan`` (and
   ``_resolve_direct_w0_spec`` ``overlap_dyson`` HBM ceiling) including
   MoS2 8x8 80Ry at P=36 and MoS2 16x16 at P=64.
2. ``common.memory_plan`` padded ``tiles_mesh`` across P in {1..256} square
   meshes (zero phantom +3.60 GB cuSOLVERMp context) and padded
   ``build_bse_memory_plan`` / ``build_exciton_bands_memory_plan``.
3. ``distrib_la._cusolvermp`` relabeled Cholesky handle handling
   (``potrf_relabel_block``, ``potrf_effective_block``, refusal in
   ``cholesky_handle_to_natural_L``, exact ``allow_pivoted=True`` factor
   ``F F^H = A``, strictly lower-triangular ``cholesky_handle_to_relabeled_L``,
   and ``centroid.refine_face._q_program`` exact ``Pi``/``Pi^T`` parity).
4. ``common.collectives.gather_contiguous_processes`` &
   ``psp.get_dipole_mtxels.compute_finite_q_mtxels`` non-``O(P)`` memory and
   bit-exact parity when ``P > n_wedge`` / ``P > n_eval``.
5. Deterministic ``_ordered_local_devices`` in
   ``common.collectives.stream_q_host_row_slab_4d`` and
   ``common.psi_G_store.PsiGStore.gather_state_rows``.
6. Documentation coverage for P=1 / odd-square Perlmutter ``srun`` flags and
   P=1..256 sync-contract scope.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape(shape), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. Dyson A-build build_over in screening_host_staging_plan
# ---------------------------------------------------------------------------


def test_w27_screening_host_staging_plan_build_over_exact_parity():
    """resident_dyson and dyson_t2 match dyson_route_prices(tier=0/2) identically."""
    from gw.gw_config import ComputeMode
    from gw.screening import screening_host_staging_plan
    from gw.w_isdf import dyson_route_prices
    from lxkit import memory

    cases = [
        # (n_mu, n_q, ranks, qc, lu_res, lu_t2)
        (1024, 8, 4, 4, 0.0, 0.0),          # M = 4.19 MB < 128 MiB -> qb = qc = 4 > 1
        (1024, 8, 4, 4, 2.0e7, 1.0e7),      # partial lu offset
        (73000, 3, 36, 1, 0.5e9, 0.5e9),    # M = 2.37 GB -> qb = 1, build_over > 0
        (73000, 3, 36, 1, 12.0e9, 12.0e9),  # lu > 3*M -> build_over == 0
        (180000, 1, 64, 1, 1.0e9, 1.0e9),   # M = 8.10 GB -> huge build_over
    ]
    ctx = 3.6e9
    F = 2.5e9
    for n_mu, n_q, ranks, qc, lu_res, lu_t2 in cases:
        plan = screening_host_staging_plan(
            n_mu=n_mu, n_q=n_q, ranks=ranks, F_bytes=F,
            budget_bytes=1.0,  # force host_staged to inspect both peaks cleanly
            platform="CUDA", mode=ComputeMode.COHSEX,
            persist_w0=False, contexts_bytes=ctx,
            lu_ws_res_bytes=lu_res, lu_ws_t2_bytes=lu_t2, qc_res=qc,
        )
        _, p_res = dyson_route_prices(
            n_mu, n_q, ranks,
            memory.Term(ctx, source="ctx"),
            memory.Term(lu_res, source="lu_res"),
            q_chunk=qc, host_staged_tier=0,
        )
        _, p_t2_cuda = dyson_route_prices(
            n_mu, n_q, ranks,
            memory.Term(ctx, source="ctx"),
            memory.Term(lu_t2, source="lu_t2"),
            q_chunk=1, host_staged_tier=2, keep_v_live=True, donate_cuda=True,
        )
        # In COHSEX with persist_w0=False, resident_peak == resident_dyson, and
        # CUDA Tier 2 uses in-place donated solve_lu (3*M + max(lu_t2, panel_cap)).
        assert plan.resident_peak_bytes == pytest.approx(float(p_res.bytes()) + F)
        assert plan.dyson_t2_bytes == pytest.approx(float(p_t2_cuda.bytes()) + F)

        # In GN_PPM on CUDA, Tier 2 matches the same donated CUDA price to 0.0 B.
        plan_ppm = screening_host_staging_plan(
            n_mu=n_mu, n_q=n_q, ranks=ranks, F_bytes=F,
            budget_bytes=1.0,
            platform="CUDA", mode=ComputeMode.GN_PPM,
            persist_w0=False, contexts_bytes=ctx,
            lu_ws_res_bytes=lu_res, lu_ws_t2_bytes=lu_t2, qc_res=qc,
        )
        assert plan_ppm.dyson_t2_bytes == pytest.approx(float(p_t2_cuda.bytes()) + F)

        # On non-donated ROCM, Tier 2 matches dyson_route_prices(donate_cuda=False)
        # for both COHSEX (keep_v_live=False) and GN_PPM (keep_v_live=True) to 0.0 B.
        plan_rocm = screening_host_staging_plan(
            n_mu=n_mu, n_q=n_q, ranks=ranks, F_bytes=F,
            budget_bytes=1.0,
            platform="ROCM", mode=ComputeMode.COHSEX,
            persist_w0=False, contexts_bytes=ctx,
            lu_ws_res_bytes=lu_res, lu_ws_t2_bytes=lu_t2, qc_res=qc,
        )
        _, p_t2_rocm = dyson_route_prices(
            n_mu, n_q, ranks,
            memory.Term(ctx, source="ctx"),
            memory.Term(lu_t2, source="lu_t2"),
            q_chunk=1, host_staged_tier=2, keep_v_live=False, donate_cuda=False,
        )
        assert plan_rocm.dyson_t2_bytes == pytest.approx(float(p_t2_rocm.bytes()) + F)

        plan_rocm_ppm = screening_host_staging_plan(
            n_mu=n_mu, n_q=n_q, ranks=ranks, F_bytes=F,
            budget_bytes=1.0,
            platform="ROCM", mode=ComputeMode.GN_PPM,
            persist_w0=False, contexts_bytes=ctx,
            lu_ws_res_bytes=lu_res, lu_ws_t2_bytes=lu_t2, qc_res=qc,
        )
        _, p_t2_rocm_probe = dyson_route_prices(
            n_mu, n_q, ranks,
            memory.Term(ctx, source="ctx"),
            memory.Term(lu_t2, source="lu_t2"),
            q_chunk=1, host_staged_tier=2, keep_v_live=True, donate_cuda=False,
        )
        assert plan_rocm_ppm.dyson_t2_bytes == pytest.approx(float(p_t2_rocm_probe.bytes()) + F)


def test_w27_mos2_8x8_80ry_p36_and_16x16_p64_stay_host_staged():
    """MoS2 8x8 80Ry (P=36, 32 GB) and MoS2 16x16 (P=64, 64 GB) stay cleanly in host_staged."""
    from gw.gw_config import ComputeMode
    from gw.screening import screening_host_staging_plan

    # Case A: MoS2 8x8 80Ry (mu=73000, nq=3, P=36, 32 GB A100-40GB budget)
    # Without build_over_res, 2*QM + 4*M + F + lu + ctx = 10*M + F + lu + ctx = 23.68 + 2.0 + 0.5 + 3.6 = 29.78 GB < 32 GB!
    # With build_over_res = 3*M - lu = 6.60 GB, resident_dyson = 36.38 GB > 32 GB -> host_staged!
    plan_8x8 = screening_host_staging_plan(
        n_mu=73000, n_q=3, ranks=36, F_bytes=2.0e9,
        budget_bytes=32.0e9, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=False, contexts_bytes=3.6e9,
        lu_ws_res_bytes=0.5e9, lu_ws_t2_bytes=0.5e9, qc_res=1,
    )
    assert plan_8x8.mode == "host_staged"
    assert plan_8x8.dyson_tier == 2
    assert plan_8x8.resident_peak_bytes > 32.0e9

    # Case B: MoS2 16x16 (mu=180000, nq=1, P=64, 64 GB A100-80GB budget)
    # M = 8.10 GB, QM = 8.10 GB.
    # Without build_over_res: 2*QM + 4*M + F + lu + ctx = 48.6 + 6.0 + 1.0 + 3.6 = 59.2 GB < 64 GB (OOM cliff!).
    # With build_over_res = 3*M - lu = 23.3 GB: resident_dyson = 82.5 GB > 64 GB -> host_staged!
    plan_16x16 = screening_host_staging_plan(
        n_mu=180000, n_q=1, ranks=64, F_bytes=6.0e9,
        budget_bytes=64.0e9, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=False, contexts_bytes=3.6e9,
        lu_ws_res_bytes=1.0e9, lu_ws_t2_bytes=1.0e9, qc_res=1,
    )
    assert plan_16x16.mode == "host_staged"
    assert plan_16x16.dyson_tier == 2
    assert plan_16x16.resident_peak_bytes > 64.0e9


def test_w27_direct_w0_overlap_dyson_respects_build_over_peak(tmp_path):
    """_resolve_direct_w0_spec disables overlap_dyson when dyson_t2 + M > budget."""
    from gw.gw_config import ComputeMode
    from gw.screening import _resolve_direct_w0_spec, screening_host_staging_plan

    mesh = _mesh4((2, 2))
    h5_path = tmp_path / "tensors.h5"
    h5_path.write_bytes(b"")

    # n_mu=4096, P=4 -> M = 16 * 4096^2 / 4 = 64 MiB (2*M = 128 MiB <= 256 MiB panel_cap).
    # lu_t2 = 0, F = 0, ctx = 0:
    #   Wave 28F CUDA donated dyson_t2 = max(3*M + 0, 3*M + min(2*M, 256 MiB)) = 5*M
    #   -> dyson_t2 + M = 6*M.
    # Set budget = 5.5 * M: 5*M + M = 6*M > 5.5*M -> SlabIO overlap_dyson MUST be False!
    # (POSIX pwrite frees GPU W0_q immediately after <=256 MiB host staging, so pass
    # _force_posix_io=False to exercise the SlabIO HBM overlap guard.)
    n_mu = 4096
    m_bytes = 16.0 * n_mu * n_mu / 4.0
    plan = screening_host_staging_plan(
        n_mu=n_mu, n_q=4, ranks=4, F_bytes=0.0,
        budget_bytes=5.5 * m_bytes, platform="CUDA", mode=ComputeMode.GN_PPM,
        persist_w0=True, contexts_bytes=0.0, lu_ws_res_bytes=0.0, lu_ws_t2_bytes=0.0,
    )
    assert plan.dyson_t2_bytes == pytest.approx(5.0 * m_bytes)

    cfg = NS(write_restart_tensors=True, restart_q_storage="full")
    meta = NS(n_rmu=n_mu, mu_basis=None)
    spec_tight = _resolve_direct_w0_spec(
        str(h5_path), chi0_shape=(4, n_mu, n_mu), use_ibz_w=False, tables=None,
        config=cfg, sym=None, centroid_indices=None, meta=meta, mesh_xy=mesh,
        disk_v=None, host_plan=plan, _force_posix_io=False,
    )
    assert spec_tight is not None
    assert spec_tight.overlap_dyson is False

    # With budget = 6.5 * M (>= 5*M + M): SlabIO overlap_dyson is safely enabled.
    plan_room = screening_host_staging_plan(
        n_mu=n_mu, n_q=4, ranks=4, F_bytes=0.0,
        budget_bytes=6.5 * m_bytes, platform="CUDA", mode=ComputeMode.GN_PPM,
        persist_w0=True, contexts_bytes=0.0, lu_ws_res_bytes=0.0, lu_ws_t2_bytes=0.0,
        _force_host_staged=True,
    )
    spec_room = _resolve_direct_w0_spec(
        str(h5_path), chi0_shape=(4, n_mu, n_mu), use_ibz_w=False, tables=None,
        config=cfg, sym=None, centroid_indices=None, meta=meta, mesh_xy=mesh,
        disk_v=None, host_plan=plan_room, _force_posix_io=False,
    )
    assert spec_room is not None
    assert spec_room.overlap_dyson is True


# ---------------------------------------------------------------------------
# 2. memory_plan.py padded tiles_mesh & padded BSE / exciton_bands plans
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("p", [1, 4, 9, 16, 25, 36, 49, 64, 100, 144, 196, 256])
def test_w27_gw_memory_plan_prime_mu_zero_phantom_context(p):
    """Si 2-atom / prime mu=257: padding makes mu tile the mesh, so no route is forced by divisibility.

    Three q rows stay a local batch with ZERO phantom +3.60 GB cuSOLVERMp context.  Only the Coulomb
    root leaves it where they would fill less than a quarter of 64 or more ranks: the whole mesh then
    solves it, and its context is real.  The W Dyson takes its local route wherever that fits."""
    import math
    from common.memory_plan import build_gw_memory_plan
    from distrib_la._batch_reshard import batch_reshard_underfilled
    from gw.stage_inventory import CONTEXT

    side = math.isqrt(p)
    underfilled = p >= 64       # 3 q rows < p // 4
    assert batch_reshard_underfilled(3, p) is underfilled
    plan = build_gw_memory_plan(
        nk=8, n_parent=3, nq_irr=3, nb_sigma=16, nb_chi=32, n_mu=257, nspinor=1,
        ngkmax=2000, fft_grid=(18, 18, 18), kgrid=(2, 2, 2),
        compute_mode="gn_ppm", persist_w0=True,
        mesh_shape=(side, side),
        budget_bytes=63.4e9, limit_bytes=75.0e9, total_bytes=80.0e9,
        backend="CUDA",
    )
    # Prime mu=257 is padded to a multiple of P by _units(); tiles_mesh MUST be True,
    # so neither coulomb_sqrt nor sample_dyson gets forced to distributed-face with +3.6 GB!
    assert all(r.reason != "mu not divisible by mesh" for r in plan.routes), f"P={p}: {plan.routes}"
    by_op = {r.op: r for r in plan.routes}
    root, dyson = by_op["coulomb_sqrt (eigh)"], by_op["sample_dyson (LU)"]
    assert root.route == ("distributed-face" if underfilled else "local-batch"), f"P={p}: unexpected route {root}"
    assert ("underfilled" in root.reason) is underfilled, f"P={p}: {root}"
    assert dyson.route == "local-batch", f"P={p}: unexpected route {dyson}"
    # The context is priced exactly when a distributed solve opens it.
    assert (plan.peak_bytes >= CONTEXT) is underfilled, (
        f"P={p}: tiny Si prime-mu deck peak {plan.peak_bytes / 1e9:.2f} GB "
        f"against the cuSOLVERMp context {CONTEXT / 1e9:.2f} GB"
    )


def test_w27_bse_and_exciton_bands_memory_plan_use_padded_extents():
    """build_bse_memory_plan & build_exciton_bands_memory_plan pad nv->py, nc->px, mu->P."""
    from common.memory_plan import build_bse_memory_plan, build_exciton_bands_memory_plan

    # On 8x8 (P=64): nv=4 -> 8, nc=3 -> 8, mu=257 -> 320.
    for tda in (True, False):
        p_unpadded = build_bse_memory_plan(
            nk_bse=16, n_val=4, n_cond=3, n_mu=257, nspinor=1, tda=tda,
            n_roots=10, max_subspace=60, mesh_shape=(8, 8),
            budget_bytes=63.4e9, backend="CUDA",
        )
        p_padded = build_bse_memory_plan(
            nk_bse=16, n_val=8, n_cond=8, n_mu=320, nspinor=1, tda=tda,
            n_roots=10, max_subspace=60, mesh_shape=(8, 8),
            budget_bytes=63.4e9, backend="CUDA",
        )
        assert [s.peak_bytes for s in p_unpadded.stages] == pytest.approx(
            [s.peak_bytes for s in p_padded.stages]
        )

    # Odd square 5x5 (P=25): nv=2 -> 5, nc=4 -> 5, mu=101 -> 125.
    p_bse_25 = build_bse_memory_plan(
        nk_bse=9, n_val=2, n_cond=4, n_mu=101, nspinor=2, tda=True,
        mesh_shape=(5, 5), budget_bytes=63.4e9, backend="CUDA",
    )
    p_bse_25_ref = build_bse_memory_plan(
        nk_bse=9, n_val=5, n_cond=5, n_mu=125, nspinor=2, tda=True,
        mesh_shape=(5, 5), budget_bytes=63.4e9, backend="CUDA",
    )
    assert [s.peak_bytes for s in p_bse_25.stages] == pytest.approx(
        [s.peak_bytes for s in p_bse_25_ref.stages]
    )

    # exciton_bands: on 8x8 (P=64, lcm(8,8)=8), nv=4 -> 8, nc=3 -> 8, mu=257 -> mu_pad=320
    # while Stage 2 Path htransform pads target carrier t_carrier = round_up(mu*ns, lcm(8,8)) = 264.
    for tda in (True, False):
        e_unpadded = build_exciton_bands_memory_plan(
            nk_bse=16, nk_coarse=4, n_val=4, n_cond=3, n_mu=257, nspinor=1,
            n_q_path=5, tda=tda, mesh_shape=(8, 8), budget_bytes=63.4e9, backend="CUDA",
        )
        e_padded = build_exciton_bands_memory_plan(
            nk_bse=16, nk_coarse=4, n_val=8, n_cond=8, n_mu=320, nspinor=1,
            n_q_path=5, tda=tda, mesh_shape=(8, 8), budget_bytes=63.4e9, backend="CUDA",
        )
        e_padded_tcar = build_exciton_bands_memory_plan(
            nk_bse=16, nk_coarse=4, n_val=8, n_cond=8, n_mu=264, nspinor=1,
            n_q_path=5, tda=tda, mesh_shape=(8, 8), budget_bytes=63.4e9, backend="CUDA",
        )
        # W_R/V_q/psi/V_stack/Davidson stages (0, 2, 3) pad mu -> P (257 -> 320).
        assert [e_unpadded.stages[i].peak_bytes for i in (0, 2, 3)] == pytest.approx(
            [e_padded.stages[i].peak_bytes for i in (0, 2, 3)]
        )
        # All 4 stages match mu=264 (same mu_pad=320 and same lcm(8,8) t_carrier=264).
        assert [s.peak_bytes for s in e_unpadded.stages] == pytest.approx(
            [s.peak_bytes for s in e_padded_tcar.stages]
        )


# ---------------------------------------------------------------------------
# 3. cholesky_handle_to_natural_L / cholesky_handle_to_relabeled_L / refine_face
# ---------------------------------------------------------------------------


def test_w27_potrf_relabel_block_matches_cpp_contract():
    """potrf_relabel_block & potrf_effective_block match mp_plan_cache.h exactly."""
    from distrib_la._cusolvermp import potrf_effective_block, potrf_relabel_block

    assert potrf_relabel_block(32) == 32
    assert potrf_relabel_block(256) == 256
    assert potrf_relabel_block(320) == 160
    assert potrf_relabel_block(512) == 256
    # CrI3 n=2188 on 2x2: local=1094 = 2*547 -> best=2 < 32 and 1094 <= 2048 -> NOT relabeled!
    assert potrf_relabel_block(1094) == 1094
    # CrI3 n=8748 (local=4374) & n=13122 (local=6561) on 2x2 -> relabeled to 243!
    assert potrf_relabel_block(4374) == 243
    assert potrf_relabel_block(6561) == 243
    # Prime > 2048 -> forced relabel to 1!
    assert potrf_relabel_block(2053) == 1

    # Non-square or P=1 never relabels.
    assert potrf_effective_block(640, 320, 320, 2, 2) == 160
    assert potrf_effective_block(640, 640, 640, 1, 1) == 640
    assert potrf_effective_block(640, 160, 640, 4, 1) == 160
    assert potrf_effective_block(2188, 1094, 1094, 2, 2) == 1094


def _make_simulated_potrf_handle(A_np: np.ndarray, mesh: Mesh):
    """Build the EXACT CusolverMpBatchedLowerL that batched_potrf_ffi.cc produces,
    with poisoned garbage in the strict upper triangle (in relabeled index space)."""
    from common.collectives import device_put_process_local
    from distrib_la._cusolvermp import CusolverMpBatchedLowerL, potrf_effective_block

    nq, n, _ = A_np.shape
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    local = n // px
    b = potrf_effective_block(n, local, local, px, py)

    # Forward permutation Pi: natural index (rx*C + c)*b + t -> relabeled (c*px + rx)*b + t
    if b != local:
        c_blk = local // b
        perm = np.arange(n).reshape(px, c_blk, b).swapaxes(0, 1).reshape(n)
        inv_perm = np.argsort(perm)
    else:
        perm = np.arange(n)
        inv_perm = np.arange(n)

    # Simulate cuSOLVERMp writing L_rel into lower triangle of relabeled buffer and
    # leaving upper triangle poisoned with large garbage.
    raw_nat_rm = np.empty_like(A_np)
    L_rel_ref = np.empty_like(A_np)
    for q in range(nq):
        A_rel = A_np[q][np.ix_(perm, perm)]
        L_rel = np.linalg.cholesky(A_rel)
        L_rel_ref[q] = L_rel
        # Poison strict upper triangle in relabeled coordinates (simulating untouched A_upper).
        poisoned_rel = L_rel.copy()
        iu = np.triu_indices(n, k=1)
        poisoned_rel[iu] = 1.0e6 - 2.0e6j
        # Map relabeled buffer back to the physical natural-slot buffer (Pi^T poisoned_rel Pi).
        raw_nat_rm[q] = poisoned_rel[np.ix_(inv_perm, inv_perm)]

    # cuSOLVERMp handle stores col-major tiles = inner-transposed row-major on P(None, 'y', 'x').
    raw_T = np.empty_like(raw_nat_rm)
    for rx in range(px):
        for ry in range(py):
            tile = raw_nat_rm[:, rx * local:(rx + 1) * local, ry * local:(ry + 1) * local]
            raw_T[:, ry * local:(ry + 1) * local, rx * local:(rx + 1) * local] = np.swapaxes(tile, 1, 2)

    raw_dev = device_put_process_local(raw_T, NamedSharding(mesh, P(None, "y", "x")))
    handle = CusolverMpBatchedLowerL(raw=raw_dev, mesh=mesh, n=n, mb=local, nb=local, nbatch=nq)
    return handle, L_rel_ref, perm, inv_perm, b


def test_w27_cholesky_handle_relabeled_and_unrelabeled_parity():
    """Relabeled handle: refuses natural L, exact pivoted F F^H = A, exact lower L_rel + solve."""
    from distrib_la._cusolvermp import (
        cholesky_handle_to_natural_L,
        cholesky_handle_to_relabeled_L,
    )

    mesh = _mesh4((2, 2))
    rng = np.random.default_rng(27003)

    # 1. Relabeled case: n=640 on 2x2 (local=320 > 256 -> mb_eff=160)
    nq, n = 2, 640
    M = rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n))
    A = np.einsum("qik,qjk->qij", M, M.conj()) + (n * 0.5) * np.eye(n)[None]
    handle, L_rel_ref, perm, inv_perm, b = _make_simulated_potrf_handle(A, mesh)
    assert b == 160

    # Default cholesky_handle_to_natural_L MUST refuse relabeled handles loudly!
    with pytest.raises(ValueError, match="block-cyclically relabeled"):
        cholesky_handle_to_natural_L(handle)

    # allow_pivoted=True yields exact pivoted factor F = Pi^T L_rel Pi with F F^H == A (zero poison!).
    F = np.asarray(cholesky_handle_to_natural_L(handle, allow_pivoted=True))
    FFH = np.einsum("qik,qjk->qij", F, F.conj())
    rel_err_piv = float(np.linalg.norm(FFH - A) / np.linalg.norm(A))
    assert rel_err_piv < 1e-13

    # cholesky_handle_to_relabeled_L yields strictly lower-triangular L_rel matching L_rel_ref!
    L_rel_got_dev, mb_eff = cholesky_handle_to_relabeled_L(handle)
    assert mb_eff == 160
    L_rel_got = np.asarray(L_rel_got_dev)
    iu = np.triu_indices(n, k=1)
    assert float(np.max(np.abs(L_rel_got[:, iu[0], iu[1]]))) == 0.0
    assert float(np.linalg.norm(L_rel_got - L_rel_ref) / np.linalg.norm(L_rel_ref)) < 1e-14

    # Verify triangular solve A x = r via Pi^T L_rel^{-H} L_rel^{-1} Pi r matches np.linalg.solve!
    rhs = rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4))
    px = 2
    c_blk = (n // px) // mb_eff
    r_in = rhs.reshape(px, c_blk, mb_eff, -1).swapaxes(0, 1).reshape(n, -1)
    y = jax.scipy.linalg.solve_triangular(jnp.asarray(L_rel_got[0]), jnp.asarray(r_in), lower=True)
    x_rel = jax.scipy.linalg.solve_triangular(jnp.asarray(L_rel_got[0]), y, lower=True, trans="C")
    x_got = np.asarray(x_rel).reshape(c_blk, px, mb_eff, -1).swapaxes(0, 1).reshape(n, -1)
    x_ref = np.linalg.solve(A[0], rhs)
    assert float(np.linalg.norm(x_got - x_ref) / np.linalg.norm(x_ref)) < 1e-13

    # 2. Unrelabeled case: n=64 on 2x2 (local=32 <= 256 -> mb_eff=32)
    M64 = rng.standard_normal((2, 64, 64)) + 1j * rng.standard_normal((2, 64, 64))
    A64 = np.einsum("qik,qjk->qij", M64, M64.conj()) + 20.0 * np.eye(64)[None]
    h64, L64_ref, _, _, b64 = _make_simulated_potrf_handle(A64, mesh)
    assert b64 == 32
    L64_nat = np.asarray(cholesky_handle_to_natural_L(h64))
    L64_rel, mb64 = cholesky_handle_to_relabeled_L(h64)
    assert mb64 == 32
    iu64 = np.triu_indices(64, k=1)
    assert float(np.max(np.abs(L64_nat[:, iu64[0], iu64[1]]))) == 0.0
    assert float(np.linalg.norm(L64_nat - L64_ref) / np.linalg.norm(L64_ref)) < 1e-14
    assert np.allclose(np.asarray(L64_rel), L64_nat, atol=0.0, rtol=0.0)


def test_w27_refine_face_q_program_relabeled_cholesky_parity():
    """refine_face._q_program matches relabeled Cholesky solve P^T L_rel^{-H} L_rel^{-1} P b."""
    from scipy.linalg import solve_triangular as sp_solve_triangular
    from centroid.refine_face import _q_program, _rhs
    from common.collectives import device_put_process_local
    from distrib_la import batch_layout

    mesh = _mesh4((2, 2))
    rng = np.random.default_rng(27004)
    # n_pad=16 on 2x2 -> local=8, test relabel_block=4 (C=2) with n_log=14 (padded!)
    nk, nb, ns, n_log, n_pad, n_q, n_pr = 2, 4, 1, 14, 16, 4, 3
    rb = 4
    px = 2
    c_blk = (n_pad // px) // rb
    perm = np.arange(n_pad).reshape(px, c_blk, rb).swapaxes(0, 1).reshape(n_pad)

    x_np = rng.standard_normal((nk, nb, ns, n_log)) + 1j * rng.standard_normal((nk, nb, ns, n_log))
    M = rng.standard_normal((n_q, n_pad, n_pad)) + 1j * rng.standard_normal((n_q, n_pad, n_pad))
    G = np.einsum("qik,qjk->qij", M, M.conj()) + 10.0 * np.eye(n_pad)[None]
    # Decouple pad block to match refine_face's padded Gram structure; slot 3 is a padded q (zeroed).
    G[:, n_log:, :] = 0.0
    G[:, :, n_log:] = 0.0
    G[:, n_log:, n_log:] = np.eye(n_pad - n_log)[None]
    G[3] = 0.0

    L_rel = np.zeros_like(G)
    for q in range(3):
        L_rel[q] = np.linalg.cholesky(G[q][np.ix_(perm, perm)])

    kq_np = np.array([[0, 1], [1, 0], [0, 1], [0, 0]], dtype=np.int32)
    c_np = rng.standard_normal((n_q, n_pr, nk, 2, 2)) + 1j * rng.standard_normal((n_q, n_pr, nk, 2, 2))
    c_np[3] = 0.0
    wv_np = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0], dtype=np.float64)
    wx_np = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0], dtype=np.float64)
    real_np = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float64)

    rep = NamedSharding(mesh, P())
    put = lambda a: device_put_process_local(np.ascontiguousarray(a), rep)
    x_d = put(x_np)
    kq_b = batch_layout(put(kq_np), mesh)
    c_b = batch_layout(put(c_np), mesh)
    wv_b = batch_layout(put(wv_np), mesh)
    wx_b = batch_layout(put(wx_np), mesh)
    real_b = batch_layout(put(real_np), mesh)

    g_b = batch_layout(put(G), mesh)

    caps_ref, gx_ref = _q_program(mesh, (0, 2), (0, 2), 1, n_log, 1e-4, grad=True)(
        x_d, g_b, kq_b, c_b, wv_b, wx_b, real_b)
    caps_val, a_b = _q_program(mesh, (0, 2), (0, 2), 1, n_log, 1e-4, grad=False)(
        x_d, g_b, kq_b, c_b, wv_b, wx_b, real_b)

    assert np.allclose(np.asarray(caps_val), np.asarray(caps_ref), rtol=1e-12, atol=1e-12)
    assert np.all(np.isfinite(np.asarray(gx_ref)))
    a_got = np.asarray(jax.device_get(a_b))
    xl = x_np[:, 0:2]
    for q in range(3):
        xr = x_np[kq_np[q]][:, 0:2]
        rhs_q = np.asarray(_rhs(jnp.asarray(xl), jnp.asarray(xr), jnp.asarray(c_np[q])))
        rhs_pad = np.pad(rhs_q, ((0, n_pad - n_log), (0, 0)))
        y = sp_solve_triangular(L_rel[q], rhs_pad[perm], lower=True)
        sol_rel = sp_solve_triangular(L_rel[q], y, lower=True, trans="C")
        sol_nat = np.empty_like(sol_rel)
        sol_nat[perm] = sol_rel
        assert np.allclose(a_got[q], sol_nat[:n_log], rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. get_dipole_mtxels --with-finite-q P > n_wedge non-O(P) memory & parity
# ---------------------------------------------------------------------------


def test_w27_gather_contiguous_processes_no_op_blowup_and_exact_parity(monkeypatch):
    """When P > n_total, gather_contiguous_processes uses O(1)-per-slot broadcast, never all_gather."""
    from common import collectives

    rng = np.random.default_rng(27005)

    # Simulate P=256, n_total=4 (the exact MoS2/Si O(P) blowup case!).
    world, n_total = 256, 4
    full = rng.standard_normal((n_total, 3, 5, 7)) + 1j * rng.standard_normal((n_total, 3, 5, 7))
    per_rank = (n_total + world - 1) // world
    assert per_rank == 1

    # Verify BOTH active ranks (0..3) and sample idle ranks (4, 127, 255).
    for test_rank in (0, 1, 3, 4, 127, 255):
        lo = min(test_rank * per_rank, n_total)
        hi = min(lo + per_rank, n_total)
        local = full[lo:hi].copy()  # shape (1, 3, 5, 7) for active, (0, 3, 5, 7) for idle!

        bcast_calls: list[tuple[int, tuple[int, ...]]] = []

        def _forbid_all_gather(*_a, **_kw):
            raise AssertionError("all_gather_processes MUST NOT be called when P > n_total!")

        def _fake_broadcast(x, *, src_rank=0, mesh=None):
            arr = np.asarray(x)
            bcast_calls.append((int(src_rank), tuple(arr.shape)))
            # Verify non-source ranks pass zero-sized-independent single-item shape (NOT P*item!).
            assert arr.shape == full.shape[1:]
            if test_rank == src_rank:
                assert np.array_equal(arr, full[src_rank])
            else:
                assert np.all(arr == 0)
            return full[src_rank].copy()

        monkeypatch.setattr(collectives, "process_rank_world", lambda r=test_rank, w=world: (r, w))
        monkeypatch.setattr(collectives, "all_gather_processes", _forbid_all_gather)
        monkeypatch.setattr(collectives, "broadcast_from_process", _fake_broadcast)

        got = collectives.gather_contiguous_processes(local, n_total)
        assert got.shape == full.shape
        assert np.array_equal(got, full)
        assert len(bcast_calls) == n_total
        assert [src for src, _ in bcast_calls] == list(range(n_total))

    # Also test 1 < P <= n_total with ragged trailing empty rank (P=4, n_total=5 -> 2,2,1,0).
    world2, n_total2 = 4, 5
    full2 = rng.standard_normal((n_total2, 2, 3)) + 1j * rng.standard_normal((n_total2, 2, 3))
    per2 = (n_total2 + world2 - 1) // world2
    rank_chunks = [full2[min(r * per2, n_total2):min((r + 1) * per2, n_total2)] for r in range(world2)]
    padded_chunks = [
        np.pad(c, ((0, per2 - c.shape[0]), (0, 0), (0, 0))) if c.shape[0] < per2 else c
        for c in rank_chunks
    ]
    gathered_ref = np.concatenate(padded_chunks, axis=0)

    for test_rank in range(world2):
        monkeypatch.setattr(collectives, "process_rank_world", lambda r=test_rank, w=world2: (r, w))
        monkeypatch.setattr(
            collectives, "all_gather_processes",
            lambda x, tiled=False, _r=test_rank: (
                assert_same_shape(x, padded_chunks[_r]), gathered_ref
            )[1],
        )
        got2 = collectives.gather_contiguous_processes(rank_chunks[test_rank], n_total2)
        assert np.array_equal(got2, full2)


def assert_same_shape(got, ref):
    assert np.asarray(got).shape == ref.shape
    assert np.array_equal(np.asarray(got), ref)


def test_w27_compute_finite_q_mtxels_p_gt_nwedge_parity(monkeypatch):
    """compute_finite_q_mtxels at simulated P=8 > n_wedge=2 matches P=1 bit-for-bit with zero all_gather."""
    from common import collectives
    from psp import get_dipole_mtxels as gd

    rng = np.random.default_rng(27006)
    nk = 2
    nb, n_occ, ns, ng = 4, 2, 1, 8
    kpts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    gvecs = np.array([[ix, iy, iz] for ix in (0, 1) for iy in (0, 1) for iz in (0, 1)], dtype=np.int32)
    psi_all = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
    psi_all /= np.linalg.norm(psi_all, axis=-1, keepdims=True)
    bvec_mat = np.eye(3, dtype=np.float64) * 0.5

    class _FakeWfn:
        kpoints = kpts
        bvec = bvec_mat
        blat = 1.0
        nelec = n_occ
        ntran = 1
        energies = np.zeros((1, nk, nb), dtype=np.float64)

        def load_process_local(self, *, bands, k, bispinor=False, bispinor_lift=None):
            b0, b1 = bands
            idx = [int(i) for i in k]
            return jnp.asarray(psi_all[idx, b0:b1], dtype=jnp.complex128)

    wfn = _FakeWfn()
    sym = NS(
        nk_tot=nk, nk_red=nk, unfolded_kpts=kpts,
        irr_idx_k=np.arange(nk, dtype=np.int32),
        sym_idx_k=np.zeros(nk, dtype=np.int32),
        sym_mats_k=np.eye(3, dtype=np.int64)[None],
        translations=np.zeros((1, 3), dtype=np.float64),
        kq_map=np.array([[0, 1], [1, 0]], dtype=np.int32),
    )
    meta = NS(nspinor=ns)
    gtab = NS(
        kvecs=kpts,
        gvecs=[gvecs, gvecs],
        ngk=[ng, ng],
        at=lambda i: (gvecs, np.ones(ng, dtype=np.float64)),
    )

    gd._load_deps()
    monkeypatch.setattr(gd, "_load_deps", lambda: None)
    monkeypatch.setattr(gd, "_dipole_wedge_spec", lambda _w, _s: (None, None, None))
    monkeypatch.setattr(gd, "padded_gvectors", lambda _w, k=None: gtab)
    monkeypatch.setattr(gd, "finite_q_k_tile", lambda *_a, **_kw: 2)

    # 1. Serial P=1 reference
    rho_ref, v_ref, _, _, kminq_ref, *_ = gd.compute_finite_q_mtxels(
        wfn, sym, meta, None, gtab,
        nb=nb, bispinor=False, iq_list=[0, 1], nv_block=2, nc_block=2,
    )

    # 2. Multi-process P=8 > n_wedge=2 (and P=8 > n_eval=4) across EVERY rank 0..7!
    # Run each rank sequentially with an in-memory slot store mirroring exact broadcast semantics.
    world = 8
    stored_slots: dict[tuple[int, int], np.ndarray] = {}

    # Pass 1: collect active ranks' slots; Pass 2: verify every rank (active & idle) matches P=1!
    for pass_idx in (0, 1):
        for rank in range(world):
            call_seq = [0]

            def _forbid_all_gather(*_a, **_kw):
                raise AssertionError("all_gather_processes MUST NOT run when P=8 > n_wedge=2 / n_eval=4")

            def _sim_bcast(x, *, src_rank=0, mesh=None, _r=rank, _pass=pass_idx, _seq=call_seq):
                cid = _seq[0]
                _seq[0] += 1
                key = (cid, int(src_rank))
                arr = np.asarray(x)
                if _r == int(src_rank):
                    stored_slots[key] = arr.copy()
                if _pass == 1:
                    assert key in stored_slots
                    return stored_slots[key].copy()
                return stored_slots.get(key, np.zeros_like(arr)).copy()

            monkeypatch.setattr(jax, "process_count", lambda w=world: w)
            monkeypatch.setattr(jax, "process_index", lambda r=rank: r)
            monkeypatch.setattr(collectives, "process_rank_world", lambda r=rank, w=world: (r, w))
            monkeypatch.setattr(collectives, "all_gather_processes", _forbid_all_gather)
            monkeypatch.setattr(collectives, "broadcast_from_process", _sim_bcast)

            rho_r, v_r, _, _, kminq_r, *_ = gd.compute_finite_q_mtxels(
                wfn, sym, meta, None, gtab,
                nb=nb, bispinor=False, iq_list=[0, 1], nv_block=2, nc_block=2,
            )
            if pass_idx == 1:
                assert np.array_equal(kminq_r, kminq_ref)
                assert np.array_equal(rho_r, rho_ref), f"rank {rank} rho mismatch"
                assert np.array_equal(v_r, v_ref), f"rank {rank} v mismatch"


# ---------------------------------------------------------------------------
# 5. Deterministic _ordered_local_devices in collectives & PsiGStore
# ---------------------------------------------------------------------------


def test_w27_deterministic_ordered_local_devices_collectives_and_psi_g_store(monkeypatch):
    """stream_q_host_row_slab_4d and PsiGStore.gather_state_rows ignore unordered addressable_devices."""
    from common import collectives
    from common.collectives import QHostSpill, stream_q_host_row_slab_4d
    from common.psi_G_store import PsiGStore

    mesh = _mesh4((2, 2))
    devs = list(mesh.local_devices)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))

    # 1. Verify stream_q_host_row_slab_4d orders shards deterministically via _ordered_local_devices
    #    even if a custom sharding exposes a reversed addressable_devices set/list.
    rng = np.random.default_rng(27007)
    arr3 = rng.standard_normal((2, 4, 4)) + 1j * rng.standard_normal((2, 4, 4))
    q_shards = []
    for q in range(2):
        slot = {}
        for idx_d, dev in enumerate(devs):
            rx, ry = divmod(idx_d, 2)
            slot[dev] = arr3[q:q + 1, rx * 2:(rx + 1) * 2, ry * 2:(ry + 1) * 2].copy()
        q_shards.append(slot)
    spill = QHostSpill(shape=(2, 4, 4), dtype=np.dtype(np.complex128), sharding=sh3, q_shards=q_shards)

    captured_order: list = []
    orig_restore = collectives.restore_from_host

    def _spy_restore(host_spill, *, consume=False):
        captured_order.append([d for d, _ in host_spill.shards])
        return orig_restore(host_spill, consume=consume)

    monkeypatch.setattr(collectives, "restore_from_host", _spy_restore)
    out4 = stream_q_host_row_slab_4d(spill, 0, 2, sh4)
    assert captured_order == [collectives._ordered_local_devices(sh4, devs)]
    assert np.array_equal(np.asarray(out4)[0], arr3)

    # 2. Verify PsiGStore.gather_state_rows uses _ordered_local_devices (not frozenset iteration).
    store = PsiGStore.__new__(PsiGStore)
    store.mesh = mesh
    store._closed = False
    store._per_rank_shape = (2, 1, 1, 3)  # (nk=2, b_loc=1, ns=1, ngkmax=3)
    store.band_chunk_ranges = [(0, 4)]
    store._bpd_per_bc = [1]
    store._bc_band_offsets = [0]
    store._coords = {}
    store._host_tiles = {}
    for idx_d, dev in enumerate(devs):
        coord = (idx_d // 2, idx_d % 2)
        store._coords[id(dev)] = coord
        tile = np.full((2, 1, 1, 3), float(idx_d + 1), dtype=np.complex128)
        tile[1] *= 10.0
        store._host_tiles[coord] = tile

    captured_order.clear()
    rows, row_k, row_state = store.gather_state_rows(
        np.array([0, 1, 2, 3, 4, 5, 6, 7]), band_start=0, band_count=4,
    )
    row_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    assert captured_order == [collectives._ordered_local_devices(row_sh, devs)]
    assert np.asarray(rows).shape == (8, 1, 3)
    assert np.array_equal(row_state, np.array([0, 4, 1, 5, 2, 6, 3, 7]))
    assert np.array_equal(np.asarray(row_k), np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32))


# ---------------------------------------------------------------------------
# 6. Doc polish checks
# ---------------------------------------------------------------------------


def test_w27_docs_cover_p1_odd_square_and_full_square_mesh_range():
    """Perlmutter & memory-model docs reflect P=1, odd-square (P=9, 25), and P=1..256 square meshes."""
    pm_text = (REPO_ROOT / "docs/environment/machines/perlmutter.md").read_text(encoding="utf-8")
    assert "--gpus-per-node=1" in pm_text
    assert "P = 9" in pm_text and "P = 25" in pm_text

    mem_txt = (REPO_ROOT / "docs/architecture/memory-model.md").read_text(encoding="utf-8")
    assert "P = 1..256" in mem_txt
