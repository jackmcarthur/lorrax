"""Wave 31.8 Builder C2: P = 1..576 ISDF, I/O, Centroid, and V_q scaling-cliff unit tests.

Covers all 9 surgical P0/P1/P2 scaling-cliff fixes across P = 1..576 and all 6 regimes:
  1. P0-1 (`gw.gflat_memory_model`): unified face `per_g` (3/P + 4/px), `py` alignment
     when `factor_on_face=True`, balanced `n_Gt` tiles, elimination of inverted-scaling OOM
     at 1,000-atom Q=1 P=576.
  2. P0-3 (`gflat_memory_model`, `_slab_io_contig.ZDiskSpill`, `_rank_local_scratch`):
     decoupled `k_gt` coalescer scaling up to `min(1 GiB, max(256 MiB, 0.10 * host_avail))`
     when `atom_bytes < 8 MiB`, plus `stripe_workers <= max(1, min(4, stripe_count))`.
  3. P0-5 (`centroid.refine_stage`, `centroid.refine_sketch`): dynamic `VIRTUAL_SKETCH_TARGET`
     and `SKETCH_KEPT` scaling with `K = ceil_16(sqrt(4 N_mu / (3 n_k)))` (floors preserved),
     plus JAX `jnp.linalg.qr` offload in `block_mix` with exact sign/dtype/prefix parity.
  4. P1-3 (`isdf.zeta_mubatch`, `isdf.core`): `_face_room` coarse quantization (>= 87.5% HBM
     retained vs 50% power-of-2 loss), P-aware `_use_2gemm_face`, `4.5 * one_q_m` gate in
     `_allow_2gemm_for_branch`, and `linalg="local"` unified with `"auto"` in `_charge_factor_room_plan`.
  5. P1-4 (`centroid.sketch_select`): `sketch_block_columns(R, room_bytes=...)` scaling
     `clamp(0.15 * room_bytes, 1 GiB, 4 GiB) // (16 * R)` and `_star_row_tile_plan` `px`
     alignment when `raw < P` with bit-exact `_sketch_star_kernel` all-to-all padding.
  6. P1-5 & P2-6 (`centroid.refine_face`, `centroid.es_nufft`): `_subtile_count_allq`
     room-scaled scratch (preventing 44x44 GEMM starvation on Fe 20^3), `_padded_extent`
     bounded padding at P=400..576, and `es_nufft` 6 MiB ROCm vs 16 MiB CUDA L2 chunk cap.
  7. P1-7 (`_slab_io_contig._ContigMultiDatasetWriter`, `_slab_io_ffi._sharded_strip_plan`):
     single shared host buffer reuse across datasets (eliminating 83 GB/node 3-dataset leak)
     and intact `ml < P` strip-scatter contract guard.
  8. P1-8 (`wfn_loader.loader`): 64 MiB `_CONTIG_BAND_SUBBLOCK_BYTES` and world-throttled
     per-rank `io_threads = max(1, min(4, 256 // world))` across P = 1..576.
  9. P1-9 (`vcoul.base`, `vcoul.sphere`, `gw.v_q_g_flat`): single batched `v_head_fn` call
     and per-q float64 cast in `v_qG_table`/`head_slot_table`, 256 MiB bounded `q_chunk_size`
     in `vcoul.sphere`, and `g_chunk` scaling up to 16,384 in `v_q_g_flat._plan_vq_group`.
"""
from __future__ import annotations

import math
import os
from types import SimpleNamespace

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import h5py
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)


def _cpu_mesh(shape=(2, 2)) -> Mesh:
    devs = jax.devices("cpu")
    need = int(shape[0]) * int(shape[1])
    assert len(devs) >= need, f"Need {need} CPU devices, got {len(devs)}"
    return Mesh(np.array(devs[:need]).reshape(shape), ("x", "y"))


def _fake_mesh(px: int, py: int | None = None):
    py = px if py is None else py
    return SimpleNamespace(shape={"x": int(px), "y": int(py)}, size=int(px) * int(py))


# Six canonical scaling regimes across P = 1..576
REGIMES = (
    # 1. Small bulk (Si 4x4x4)
    dict(name="small_bulk", nk=64, n_parent=10, nq=10, ns=1, mu=2048, ng=8000, nb=256,
         nb_l=32, fft=(32, 32, 32), p_sides=(1, 2)),
    # 2. Medium 2D slab (MoS2 8x8)
    dict(name="medium_2d_slab", nk=9, n_parent=5, nq=5, ns=1, mu=45120, ng=151000, nb=5057,
         nb_l=1216, fft=(128, 128, 128), p_sides=(2, 4, 8)),
    # 3. Dense 3D metal (Fe 20^3)
    dict(name="dense_3d_metal_fe20", nk=8000, n_parent=640, nq=640, ns=2, mu=8192, ng=32000,
         nb=512, nb_l=64, fft=(64, 64, 64), p_sides=(4, 8, 16)),
    # 4. Large 2D high cutoff (80 Ry MoS2 8x8)
    dict(name="large_2d_80ry", nk=9, n_parent=5, nq=5, ns=1, mu=86912, ng=725000, nb=20032,
         nb_l=1216, fft=(160, 160, 160), p_sides=(4, 8, 12)),
    # 5. Large SOC supercell (148-atom SOC)
    dict(name="large_soc_supercell", nk=12, n_parent=7, nq=7, ns=2, mu=60160, ng=200000,
         nb=4096, nb_l=512, fft=(128, 128, 144), p_sides=(8, 16, 20)),
    # 6. Extreme 1,000-atom Gamma-only
    dict(name="extreme_1000atom_gamma", nk=1, n_parent=1, nq=1, ns=1, mu=150000, ng=500000,
         nb=50000, nb_l=4000, fft=(288, 288, 288), p_sides=(8, 16, 20, 24)),
)


# ===========================================================================
# 1. P0-1: gflat_memory_model unified face per_g, py-align, balanced G-tiles
# ===========================================================================


def test_p0_1_inverted_scaling_oom_cliff_fixed_1000atom_gamma_p1_to_p576():
    """1,000-atom Q=1 at P=1..576 must include the 4*16*(mu/px) panel term so scaling UP P never OOMs."""
    from gw.gflat_memory_model import plan_zeta_route_g
    from runtime.tiles import TILE_BYTES

    mu = 150_000
    n_g = 500_000
    budget_gb = 63.4
    g_cap = min(0.20 * budget_gb * 1e9, 8.0 * float(TILE_BYTES))
    prev_gt = 0

    for side in (1, 2, 4, 8, 16, 20, 24):
        P_ = side * side
        mesh = _fake_mesh(side, side)
        meta = SimpleNamespace(
            nk_tot=1, nspinor=1, n_rmu=mu, n_rmu_padded=mu, fft_grid=(288, 288, 288),
        )
        plan = plan_zeta_route_g(
            meta=meta, mesh_xy=mesh, n_q_selected=1, ngkmax=n_g, psi_ngkmax=n_g,
            fit_nb=5000, fit_nb_left=1000, n_col=4000, n_s=128,
            budget_gb=budget_gb, psi_face_bytes=2.0 * 16.0 * 5000 * mu / P_,
            n_parent=1, orbit_width=1, factor_on_face=True,
            host_budget_bytes=200.0e9, backend="CUDA",
        )
        # Actual _b_bh face tile + panel HBM MUST stay <= g_cap (never 115-141 GB OOM!)
        actual_per_g = 3.0 * 16.0 * mu / P_ + 4.0 * 16.0 * mu / side
        peak_panel_bytes = actual_per_g * plan.g_tile
        assert peak_panel_bytes <= g_cap * 1.001, (
            f"P={P_}: panel peak {peak_panel_bytes / 1e9:.2f} GB > g_cap {g_cap / 1e9:.2f} GB "
            f"(g_tile={plan.g_tile})"
        )
        assert plan.g_tile % side == 0, f"P={P_}: g_tile={plan.g_tile} not divisible by py={side}"
        # Balanced G-tiles: exact minimal tile count and balanced tail when n_gt is modest
        n_gt = math.ceil(n_g / plan.g_tile)
        assert (n_gt - 1) * plan.g_tile < n_g <= n_gt * plan.g_tile
        if 1 < n_gt <= 64:
            last_tile_live = n_g - (n_gt - 1) * plan.g_tile
            assert last_tile_live >= 0.5 * plan.g_tile, (
                f"P={P_}: unbalanced tail {last_tile_live} vs g_tile={plan.g_tile}"
            )
        # Monotonic scaling up with sqrt(P)
        assert plan.g_tile >= prev_gt, f"P={P_}: g_tile={plan.g_tile} shrank vs prev={prev_gt}"
        prev_gt = plan.g_tile


@pytest.mark.parametrize("reg", REGIMES, ids=lambda r: r["name"])
def test_p0_1_all_six_regimes_face_vs_qlocal_alignment_and_cap(reg):
    """All 6 regimes across P=1..576 respect face (py-aligned, 3/P+4/px) & q-local (P-aligned, 6*Q_pad/P)."""
    from gw.gflat_memory_model import plan_zeta_route_g
    from runtime.tiles import TILE_BYTES

    budget_gb = 63.4
    g_cap = min(0.20 * budget_gb * 1e9, 8.0 * float(TILE_BYTES))
    for side in reg["p_sides"]:
        P_ = side * side
        mesh = _fake_mesh(side, side)
        meta = SimpleNamespace(
            nk_tot=reg["nk"], nspinor=reg["ns"], n_rmu=reg["mu"], n_rmu_padded=reg["mu"],
            fft_grid=reg["fft"],
        )
        p_face = plan_zeta_route_g(
            meta=meta, mesh_xy=mesh, n_q_selected=reg["nq"], ngkmax=reg["ng"],
            psi_ngkmax=reg["ng"], fit_nb=min(reg["nb"], 4096), fit_nb_left=min(reg["nb_l"], 512),
            n_col=1200, n_s=64, budget_gb=budget_gb,
            psi_face_bytes=16.0 * reg["nq"] * 256 * reg["mu"] / P_,
            n_parent=reg["n_parent"], orbit_width=1, factor_on_face=True,
            host_budget_bytes=200.0e9, backend="CUDA",
        )
        assert p_face.g_tile % side == 0
        # Panel HBM at 1-q (minimum active face panel) must never blow past g_cap
        panel_1q = (3.0 / P_ + 4.0 / side) * 16.0 * reg["mu"] * p_face.g_tile
        assert panel_1q <= g_cap * 1.01 + 16.0 * 7.0 * reg["mu"] * side
        # Non-face q-local path keeps P-alignment
        if P_ >= 4 and reg["nq"] <= 16:
            p_ql = plan_zeta_route_g(
                meta=meta, mesh_xy=mesh, n_q_selected=reg["nq"], ngkmax=reg["ng"],
                psi_ngkmax=reg["ng"], fit_nb=min(reg["nb"], 1024), fit_nb_left=min(reg["nb_l"], 256),
                n_col=1200, n_s=64, budget_gb=budget_gb,
                psi_face_bytes=16.0 * reg["nq"] * 256 * reg["mu"] / P_,
                n_parent=reg["n_parent"], orbit_width=1, factor_on_face=False,
                host_budget_bytes=200.0e9, backend="CUDA",
            )
            assert p_ql.g_tile % P_ == 0


# ===========================================================================
# 2. P0-3: ZDiskSpill k_gt coalescer decoupling + RankLocalScratchFile stripe_workers cap
# ===========================================================================


def test_p0_3_zdiskspill_coalescer_decouples_from_256mib_and_bit_exact_readback(tmp_path, monkeypatch):
    """ZDiskSpill scales coalesce_cap up to min(1 GiB, max(256 MiB, 0.10*host_avail)) for atom_bytes < 8 MiB."""
    from file_io import _slab_io_contig as contig

    MiB = 1 << 20
    GiB = 1 << 30

    # Unit checks of _resolve_zspill_coalesce_bytes
    # 1. Explicit small override (< 256 MiB) honored verbatim
    assert contig._resolve_zspill_coalesce_bytes(1, atom_bytes=1024, host_avail_bytes=64 * GiB) == 1
    assert contig._resolve_zspill_coalesce_bytes(16384, atom_bytes=1024, host_avail_bytes=64 * GiB) == 16384
    # 2. atom_bytes >= 8 MiB stays at 256 MiB
    assert contig._resolve_zspill_coalesce_bytes(256 * MiB, atom_bytes=8 * MiB, host_avail_bytes=64 * GiB) == 256 * MiB
    # 3. atom_bytes < 8 MiB scales with 0.10 * host_avail clamped to [256 MiB, 1 GiB]
    assert contig._resolve_zspill_coalesce_bytes(256 * MiB, atom_bytes=512 * 1024, host_avail_bytes=64 * GiB) == 1 * GiB
    assert contig._resolve_zspill_coalesce_bytes(256 * MiB, atom_bytes=512 * 1024, host_avail_bytes=5 * GiB) == int(0.10 * 5 * GiB)
    assert contig._resolve_zspill_coalesce_bytes(256 * MiB, atom_bytes=512 * 1024, host_avail_bytes=1 * GiB) == 256 * MiB

    # End-to-end ZDiskSpill: verify k_gt > 1 coalescing when one_tile_bytes == base_cap and atom_bytes < 8 MiB
    rng = np.random.default_rng(31803)
    dev0 = jax.devices("cpu")[0]
    n_batch, n_Gt, Q, c, g_tile = 4, 8, 2, 16, 32
    # one_tile_bytes = 1 * 4 * (16 * 32 * 16) = 32768 B; atom_bytes = 8192 B (< 8 MiB)
    one_tile_b = n_batch * c * g_tile * 16
    monkeypatch.setattr(contig, "_DEFAULT_ZSPILL_COALESCE_BYTES", one_tile_b)
    monkeypatch.setattr(contig, "_MAX_ZSPILL_COALESCE_BYTES", 4 * one_tile_b)

    zs = contig.ZDiskSpill(
        n_batch=n_batch, n_Gt=n_Gt, Q=Q, c=c, g_tile=g_tile,
        local_devices=[dev0], scratch_dir=str(tmp_path), tag="w318_p03",
        async_write=False,
    )
    try:
        ref = rng.standard_normal((n_batch, Q, n_Gt, c, g_tile)) + 1j * rng.standard_normal((n_batch, Q, n_Gt, c, g_tile))
        for beta in range(n_batch):
            zs.put_batch_strip_async(beta, dev0, 0, ref[beta])
        zs.flush(agree=False)
        # Passing base_cap (= one_tile_b, which previously forced k_gt=1!) with ample host_avail scales to 4x!
        with zs.open_tile_prefetcher(
            max_inflight=2, io_threads=2,
            coalesce_bytes=one_tile_b,
            host_avail_bytes=float(64 * GiB),
            agree=False,
        ) as pf:
            tok0 = pf.submit_tile(0, q_idx=0)
            assert pf.last_k_gt == 4, f"Expected decoupled k_gt=4 (not 1), got {pf.last_k_gt}"
            got0 = pf.get_tile(tok0, agree=False)[dev0]
            np.testing.assert_array_equal(got0, ref[:, 0:1, 0, :, :].transpose(1, 0, 2, 3))
            # Verify all remaining tiles across both q's read back bit-exact
            for q_i in range(Q):
                t_start = 1 if q_i == 0 else 0
                for t_i in range(t_start, n_Gt):
                    tok = pf.submit_tile(t_i, q_idx=q_i)
                    got = pf.get_tile(tok, agree=False)[dev0]
                    np.testing.assert_array_equal(got, ref[:, q_i:q_i + 1, t_i, :, :].transpose(1, 0, 2, 3))
    finally:
        zs.close(agree=False)


def test_p0_3_rank_local_scratch_caps_stripe_workers_by_stripe_count(tmp_path, monkeypatch):
    """Single-OST (sc=1 at P>=256) files must cap stripe_workers to 1 (never 4 threads fighting 1 LDLM lock).

    The stripe count binds on a shared filesystem; node-local scratch caps by ranks per node instead."""
    from file_io import _rank_local_scratch as rls
    from file_io import _slab_io_contig as contig

    lustre, ext4 = ((("/", fs),) for fs in ("lustre", "ext4"))
    for nranks, exp_sc in ((1, 4), (16, 4), (64, 4), (128, 2), (256, 1), (400, 1), (576, 1)):
        monkeypatch.setattr(rls, "rank_local_stripe_policy", lambda n=nranks: (max(1, min(4, 256 // n)), 4 << 20))
        sf = rls.RankLocalScratchFile(
            scratch_dir=str(tmp_path), tag=f"sc_{nranks}", total_bytes=4096, stripe_workers=4, mounts=lustre,
        )
        try:
            assert sf._stripe_count == exp_sc
            assert sf._stripe_workers == exp_sc
            if exp_sc == 1:
                assert sf.stripe_pool(128 << 20) is None
        finally:
            sf.close(agree=False)

        # Explicit stripe_count override also caps stripe_workers cleanly
        sf_exp = rls.RankLocalScratchFile(
            scratch_dir=str(tmp_path), tag=f"sc_exp_{nranks}", total_bytes=4096,
            stripe_workers=8, stripe_count=exp_sc, mounts=lustre,
        )
        try:
            assert sf_exp._stripe_workers == max(1, min(4, exp_sc))
        finally:
            sf_exp.close(agree=False)

    # Node-local NVMe has no OST lock: 12 workers per node shared by its ranks, whatever the stripe count.
    monkeypatch.setattr(rls, "rank_local_stripe_policy", lambda: (1, 4 << 20))
    for per_node, want in ((1, 4), (4, 3), (8, 1)):
        monkeypatch.setattr(rls, "_local_ranks_per_node", lambda n=per_node: n)
        sf_nvme = rls.RankLocalScratchFile(
            scratch_dir=str(tmp_path), tag=f"nvme_{per_node}", total_bytes=4096, stripe_workers=4, mounts=ext4,
        )
        try:
            assert sf_nvme._stripe_workers == want
        finally:
            sf_nvme.close(agree=False)

    # ZDiskSpill prefetcher respects capped _stripe_workers=1 at P=576 (it takes no mount table)
    monkeypatch.setattr(rls, "fstype_of_path", lambda _p, *, mounts=None: "lustre")
    dev0 = jax.devices("cpu")[0]
    zs = contig.ZDiskSpill(
        n_batch=2, n_Gt=2, Q=1, c=4, g_tile=4, local_devices=[dev0], scratch_dir=str(tmp_path),
    )
    try:
        assert zs._stripe_workers == 1
        with zs.open_tile_prefetcher(max_inflight=2, io_threads=4, agree=False):
            assert zs._tile_pf_io_threads == 1
    finally:
        zs.close(agree=False)


# ===========================================================================
# 3. P0-5: Dynamic VIRTUAL_SKETCH_TARGET / SKETCH_KEPT + block_mix JAX QR offload
# ===========================================================================


def test_p0_5_dynamic_sketch_targets_and_jax_qr_block_mix_parity(monkeypatch):
    """VIRTUAL_SKETCH_TARGET & SKETCH_KEPT scale with K = ceil_16(sqrt(4*N_mu/(3*n_k))); block_mix JAX QR matches np."""
    from centroid import refine_sketch as rsk
    from centroid import refine_stage as rst

    # Backward-compatible constant floors preserved
    assert rst.VIRTUAL_SKETCH_TARGET == 256
    assert rsk.SKETCH_KEPT == 64
    assert rst.virtual_sketch_target(None, 1) == 256
    assert rsk.sketch_kept_for_problem(None, 1) == 64

    # Scaling across regimes
    for n_mu, n_k, exp_k in (
        (500, 64, 32),        # floor dominates -> kept=64, virtual=256
        (45120, 9, 80),       # sqrt(4*45120/27)=81.8 -> K=96 -> kept=96, virtual=256
        (150000, 1, 448),     # 1,000-atom Gamma: sqrt(200000)=447.2 -> K=448 -> kept=448, virtual=896
        (250000, 1, 592),     # huge Gamma: sqrt(333333)=577.3 -> K=592 -> kept=592, virtual=1184
    ):
        k_rule = rsk.default_sketch(n_mu, n_k)[0]
        assert k_rule >= exp_k
        assert rsk.sketch_kept_for_problem(n_mu, n_k) == max(64, k_rule)
        assert rst.virtual_sketch_target(n_mu, n_k) == max(256, 2 * k_rule)

    # block_mix JAX QR offload parity (both real=True and real=False) + prefix narrowing
    for real_flag in (False, True):
        # Reference via pure numpy path (huge threshold forces np.linalg.qr)
        monkeypatch.setattr(rsk, "_BLOCK_MIX_JAX_QR_MIN_ELEMS", 10 ** 12)
        ref_wide = rsk.block_mix(seed=17, block=2, n=120, k=40, real=real_flag)
        ref_k = rsk.block_mix(seed=17, block=2, n=120, k=24, real=real_flag)

        # JAX QR path (low threshold triggers jnp.linalg.qr)
        monkeypatch.setattr(rsk, "_BLOCK_MIX_JAX_QR_MIN_ELEMS", 100)
        jx_wide = rsk.block_mix(seed=17, block=2, n=120, k=40, real=real_flag)
        jx_k = rsk.block_mix(seed=17, block=2, n=120, k=24, real=real_flag)

        assert jx_wide.dtype == np.complex128 and jx_k.dtype == np.complex128
        np.testing.assert_allclose(jx_wide, ref_wide, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(jx_k, ref_k, rtol=1e-12, atol=1e-12)
        # Prefix property across np (small k) vs jax (wide k) boundary!
        np.testing.assert_allclose(ref_k, np.sqrt(40.0 / 24.0) * jx_wide[:24], rtol=0.0, atol=1e-12)
        # Exact orthonormality
        np.testing.assert_allclose(
            jx_wide @ jx_wide.conj().T, (120.0 / 40.0) * np.eye(40), rtol=1e-12, atol=1e-12,
        )

    # Also verify real large-element threshold >= 2,000,000 triggers JAX QR cleanly
    monkeypatch.undo()
    assert rsk._BLOCK_MIX_JAX_QR_MIN_ELEMS == 2_000_000
    called_jax_qr = []
    orig_jnp_qr = jnp.linalg.qr

    def _spy_qr(a, *args, **kwargs):
        called_jax_qr.append(tuple(a.shape))
        return orig_jnp_qr(a, *args, **kwargs)

    monkeypatch.setattr(jnp.linalg, "qr", _spy_qr)
    m_big = rsk.block_mix(seed=5, block=2, n=20_000, k=100, real=True)
    assert called_jax_qr == [(20_000, 100)]
    assert m_big.shape == (100, 20_000) and m_big.dtype == np.complex128
    np.testing.assert_allclose(m_big @ m_big.conj().T, (20_000.0 / 100.0) * np.eye(100), atol=1e-10)


# ===========================================================================
# 4. P1-3: _face_room quantization, P-aware _use_2gemm_face, 4.5*M gate, isdf.core local==auto
# ===========================================================================


def test_p1_3_face_room_2gemm_p_aware_headroom_and_local_linalg(monkeypatch):
    """_face_room retains >=87.5% HBM, _use_2gemm_face scales with isqrt(P), 4.5*M enforced, local==auto."""
    from isdf import core as isdf_core
    from isdf.zeta_mubatch import ZetaG, _allow_2gemm_for_branch, _face_room
    from common import gpu_utils
    from lxkit import memory

    GiB = 1 << 30
    # 1. _face_room: never discards ~50% HBM (63.4 GiB -> 60 GiB, not 32 GiB!)
    for raw_gib in (2.5, 7.9, 15.8, 31.9, 63.4, 79.9):
        raw = int(raw_gib * GiB)
        q = _face_room(raw)
        assert q <= raw
        assert q >= int(0.875 * raw), f"_face_room({raw_gib} GiB)={q / GiB:.2f} GiB lost >12.5% HBM"
    # Monotonicity & low bucket cardinality across [1 GiB, 80 GiB]
    vals = [_face_room(int(g * 0.5 * GiB)) for g in range(2, 161)]
    assert vals == sorted(vals)
    assert len(set(vals)) <= 48
    # Small transient drift near 63 GiB lands in the exact same compile-cache bucket
    assert _face_room(int(63.4 * GiB)) == _face_room(int(61.2 * GiB)) == (60 * GiB)

    # 2. _use_2gemm_face P-aware crossover: 4.0 + 0.25 * isqrt(P)
    for side, exp_ratio in ((1, 4.25), (2, 4.5), (4, 5.0), (8, 6.0), (16, 8.0), (24, 10.0)):
        zg = ZetaG.__new__(ZetaG)
        zg.mesh = _fake_mesh(side, side)
        zg.solver_kind = "rank_truncate"
        mu_p = 1000
        zg.store = SimpleNamespace(mu_pad=mu_p, g_axis=SimpleNamespace(logical=int(exp_ratio * mu_p)), Q=4, n_Gt=4)
        assert zg._use_2gemm_face(with_v=True, need_zt=False) is False
        zg.store = SimpleNamespace(mu_pad=mu_p, g_axis=SimpleNamespace(logical=int(exp_ratio * mu_p) + 1), Q=4, n_Gt=4)
        assert zg._use_2gemm_face(with_v=True, need_zt=False) is True

    # 3. _allow_2gemm_for_branch enforces 4.5 * one_q_m (rejects [4.12*M, 4.5*M) danger band!)
    one_q_m = 1.0e9
    assert _allow_2gemm_for_branch(
        Q=1, one_q_m=one_q_m, qm_bytes=one_q_m, agreed_room=4.3e9,
        use_1q_host_v=False, b_is_host_spill=False, consume_fit_factor=False,
    ) is False
    assert _allow_2gemm_for_branch(
        Q=1, one_q_m=one_q_m, qm_bytes=one_q_m, agreed_room=4.5e9,
        use_1q_host_v=False, b_is_host_spill=False, consume_fit_factor=False,
    ) is True
    assert _allow_2gemm_for_branch(
        Q=4, one_q_m=one_q_m, qm_bytes=4.0e9, agreed_room=8.4e9,
        use_1q_host_v=False, b_is_host_spill=False, consume_fit_factor=False,
    ) is False
    assert _allow_2gemm_for_branch(
        Q=4, one_q_m=one_q_m, qm_bytes=4.0e9, agreed_room=8.5e9,
        use_1q_host_v=False, b_is_host_spill=False, consume_fit_factor=False,
    ) is True

    # 4. isdf.core._charge_factor_room_plan routes linalg="local" identically to linalg="auto"
    mesh576 = _fake_mesh(24, 24)
    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda *a, **k: 60 * GiB)
    run_state = {"linalg": "local"}
    monkeypatch.setattr(memory, "run", lambda: run_state)
    r_loc, pr_loc, pref_loc = isdf_core._charge_factor_room_plan(mesh576, (1, 15000, 15000), np.complex128)
    run_state["linalg"] = "auto"
    r_aut, pr_aut, pref_aut = isdf_core._charge_factor_room_plan(mesh576, (1, 15000, 15000), np.complex128)
    assert (r_loc, pr_loc, pref_loc) == (r_aut, pr_aut, pref_aut)
    assert pref_loc is False


# ===========================================================================
# 5. P1-4: sketch_block_columns room scaling + _star_row_tile_plan px align
# ===========================================================================


def test_p1_4_sketch_block_columns_and_star_row_tile_plan_p576_and_kernel_parity():
    """sketch_block_columns scales up to 4 GiB with room_bytes; _star_row_tile_plan avoids O(P) blowup."""
    from centroid import sketch_select as ss

    GiB = 1 << 30
    R_1k = 165_000
    # Backward-compatible 1 GiB default when room_bytes is None
    c_default = ss.sketch_block_columns(R_1k)
    assert c_default == (1 * GiB) // (16 * R_1k)
    # 60 GiB room -> clamp(0.15*60 GiB, 1 GiB, 4 GiB) = 4 GiB -> 4x wider block columns
    c_60g = ss.sketch_block_columns(R_1k, room_bytes=60 * GiB)
    assert c_60g == (4 * GiB) // (16 * R_1k)
    assert c_60g >= 4 * c_default
    # Tight 4 GiB room scales down to 0.15 * 4 GiB (600 MiB) instead of clamping up to 1 GiB
    c_4g = ss.sketch_block_columns(R_1k, room_bytes=4 * GiB)
    assert c_4g == int(0.15 * 4 * GiB) // (16 * R_1k)
    assert 0 < c_4g < c_default
    # sketch_block_default forwards room_bytes
    assert ss.sketch_block_default(8, R_1k, room_bytes=60 * GiB) == c_60g // 8

    # _star_row_tile_plan at P=576 (24x24): when raw < 576, align to px=24 (NOT P=576!)
    mesh576 = _fake_mesh(24, 24)
    # per_row = 4 MiB -> raw = 1 GiB // 4 MiB = 256 < 576
    per_row = float(4 << 20)
    n_rows = 2000
    n_rows_pad = -(-n_rows // 576) * 576
    w, starts, vf = ss._star_row_tile_plan(per_row, n_rows, n_rows_pad, mesh576, is_identity_perm=False)
    assert w < 576, f"Expected width < P=576 when raw=256 < P, got {w}"
    assert w % 24 == 0 and w == 240  # (256 // 24) * 24
    assert int(starts[0]) == 0 and int(starts[-1]) + w <= n_rows_pad
    assert int(vf[-1]) + w >= n_rows

    # When raw >= P, still aligns to P=576 with zero padding overhead
    w_big, _, _ = ss._star_row_tile_plan(float(1 << 20), 4000, -(-4000 // 576) * 576, mesh576, is_identity_perm=False)
    assert w_big == 576

    # Functional bit-exact parity of _sketch_star_kernel with width=px=2 < P=4 vs width=P=4
    mesh4 = _cpu_mesh((2, 2))
    rng = np.random.default_rng(31805)
    nb_r, nb_l, ns, m_pad, n_rows_t, n_rows_pad_t = 6, 4, 1, 8, 8, 8
    cand_sh = NamedSharding(mesh4, P(None, None, ss.CAND))
    face_sh = NamedSharding(mesh4, P(None, None, None, ss.CAND))
    rep_sh = NamedSharding(mesh4, P())
    from common.collectives import device_put_process_local

    psi_r_np = rng.standard_normal((1, nb_r, ns, m_pad)) + 1j * rng.standard_normal((1, nb_r, ns, m_pad))
    psi_l_np = rng.standard_normal((1, nb_l, ns, m_pad)) + 1j * rng.standard_normal((1, nb_l, ns, m_pad))
    # Non-identity candidate permutation
    sym_perm_np = np.array([[1, 2, 3, 4, 5, 6, 7, 0], [7, 6, 5, 4, 3, 2, 1, 0]], dtype=np.int32)
    key_data = np.asarray(jax.random.key_data(jax.random.PRNGKey(99)), dtype=np.uint32)

    def _run_width(w_run: int) -> np.ndarray:
        Y0 = device_put_process_local(np.zeros((1, n_rows_pad_t, m_pad), dtype=np.complex128), cand_sh)
        psi_r = device_put_process_local(psi_r_np, face_sh)
        psi_l = device_put_process_local(psi_l_np, face_sh)
        n_t = -(-n_rows_t // w_run)
        st = np.asarray([min(j * w_run, n_rows_pad_t - w_run) for j in range(n_t)], dtype=np.int32)
        vf_r = np.asarray([j * w_run for j in range(n_t)], dtype=np.int32)
        kern = ss._sketch_star_kernel(
            mesh4, nb_r, ns, m_pad, n_rows_pad_t, n_rows_t, w_run, None, nb_l,
            "gaussian", ((None, None),), False, 2,
        )
        put = lambda a, dt: device_put_process_local(np.asarray(a, dtype=dt), rep_sh)
        out = kern(
            Y0, psi_r, psi_l,
            put(sym_perm_np, np.int32),
            put([0], np.int32),
            put([2], np.int32),
            put([[0, 1]], np.int32),
            put([[False, True]], bool),
            put([[0.5, 0.5]], np.float64),
            put([[0, 1]], np.int32),
            put([[0, 1]], np.int32),
            put(key_data, np.uint32),
            put(st, np.int32),
            put(vf_r, np.int32),
        )
        return np.asarray(jax.device_get(out))

    y_p = _run_width(4)
    y_px = _run_width(2)
    np.testing.assert_allclose(y_px, y_p, rtol=1e-12, atol=1e-12)


# ===========================================================================
# 6. P1-5 & P2-6: refine_face _subtile_count_allq + potrf padding + es_nufft ROCm L2 cap
# ===========================================================================


def test_p1_5_and_p2_6_refine_face_subtile_potrf_and_es_nufft_rocm():
    """_subtile_count_allq scales with room on Fe 20^3; _padded_extent stays <1% pad at P=400..576; es_nufft 6 MiB ROCm."""
    from centroid import es_nufft as en
    from centroid import refine_face as rf
    from distrib_la import potrf_relabel_block

    GiB = 1 << 30
    MiB = 1 << 20

    # Fe 20^3 regime: nk_trs=4000, ns=2, n_q_grp=1000, local_dim=500
    n_sub_default = rf._subtile_count_allq(500, ns=2, nk_trs=4000, n_q_grp=1000)
    n_sub_60g = rf._subtile_count_allq(500, ns=2, nk_trs=4000, n_q_grp=1000, room_bytes=60 * GiB)
    # Default 512 MiB target gives 44x44 subtiles (n_sub=12); 60 GiB scales scratch to 4 GiB -> 125x125 (n_sub=4)!
    assert n_sub_default >= 10
    assert n_sub_60g <= 5 and n_sub_60g < n_sub_default
    # Tight room stays >= 512 MiB floor
    assert rf._subtile_count_allq(500, ns=2, nk_trs=4000, n_q_grp=1000, room_bytes=2 * GiB) == n_sub_default

    # _padded_extent at P=400 (20x20) and P=576 (24x24): bounded padding (<1%, never 12,800!) & mb_eff >= 128
    for side in (4, 8, 16, 20, 24):
        P_ = side * side
        mesh = _fake_mesh(side, side)
        for n_raw in (10_000, 45_120, 86_912, 102_800, 150_000):
            base = -(-n_raw // P_) * P_
            n_pad = rf._padded_extent(n_raw, mesh, for_mesh=True)
            assert n_pad >= base and n_pad % P_ == 0
            assert (n_pad - base) <= 2 * P_ and (n_pad - base) / max(base, 1) < 0.01, (
                f"P={P_}, n={n_raw}: excessive pad {n_pad - base}"
            )
            local = n_pad // side
            if local > 256:
                assert potrf_relabel_block(local) >= 128

    # es_nufft ROCm 6 MiB vs CUDA 16 MiB L2 chunk cap
    assert en._DEFAULT_CHUNK_BYTES == 16 * MiB
    assert en._ROCM_CHUNK_BYTES == 6 * MiB
    assert en._l2_chunk_cap_bytes(vendor="rocm") == 6 * MiB
    assert en._l2_chunk_cap_bytes(vendor="cuda") == 16 * MiB
    assert en._l2_chunk_cap_bytes(vendor="cpu") == 16 * MiB

    # _point_chunk_size on ROCm caps strictly at 6 MiB even when 16 MiB or 24 MiB requested
    m_rocm_16 = en._point_chunk_size(100_000, 12, 32, 16, 16 * MiB, vendor="rocm")
    m_rocm_24 = en._point_chunk_size(100_000, 12, 32, 16, 24 * MiB, vendor="rocm")
    m_rocm_6 = en._point_chunk_size(100_000, 12, 32, 16, 6 * MiB, vendor="rocm")
    m_cuda_16 = en._point_chunk_size(100_000, 12, 32, 16, 16 * MiB, vendor="cuda")
    assert m_rocm_16 == m_rocm_24 == m_rocm_6
    assert m_cuda_16 > 2 * m_rocm_16


# ===========================================================================
# 7. P1-7: _ContigMultiDatasetWriter shared host buffer + _sharded_strip_plan contract
# ===========================================================================


def test_p1_7_contig_writer_reuses_single_host_buffer_and_sharded_strip_guard(tmp_path):
    """_ContigMultiDatasetWriter reuses ONE host buffer across 3 same-shape datasets and clears on shape switch."""
    from common.collectives import device_put_process_local
    from file_io._slab_io_contig import (
        _ContigMultiDatasetWriter,
        create_contiguous_datasets_early_alloc,
    )
    from file_io._slab_io_ffi import _sharded_strip_plan

    mesh4 = _cpu_mesh((2, 2))
    rng = np.random.default_rng(31807)
    h5_path = tmp_path / "w318_multi_ds.h5"

    Q, mu_l, mu_p = 2, 12, 16
    mu_alt = 8
    K4, nb4, ns4 = 2, 8, 1
    specs = {
        "V_qmunu": ((Q, mu_l, mu_l), np.complex128),
        "W0_qmunu": ((Q, mu_l, mu_l), np.complex128),
        "S_qmunu": ((Q, mu_l, mu_l), np.complex128),
        "small_3d": ((Q, mu_alt, mu_alt), np.complex128),
        "psi_a": ((K4, nb4, ns4, mu_l), np.complex128),
        "psi_b": ((K4, nb4, ns4, mu_l), np.complex128),
    }
    offs = create_contiguous_datasets_early_alloc(str(h5_path), specs)
    infos = {name: (int(offs[name]), sh, np.dtype(dt)) for name, (sh, dt) in specs.items()}
    face_sh = NamedSharding(mesh4, P(None, "x", "y"))
    face4_sh = NamedSharding(mesh4, P(None, "x", None, "y"))

    refs = {}
    with _ContigMultiDatasetWriter(str(h5_path), mesh=mesh4, dataset_infos=infos, io_threads=1) as writer:
        first_buf_ids = None
        for name in ("V_qmunu", "W0_qmunu", "S_qmunu"):
            arr_full = rng.standard_normal((Q, mu_p, mu_p)) + 1j * rng.standard_normal((Q, mu_p, mu_p))
            refs[name] = arr_full[:, :mu_l, :mu_l]
            for q in range(Q):
                slab = device_put_process_local(arr_full[q:q + 1], face_sh)
                writer.write_3d_face_1q(name, slab, q_row=q, delete=True, overlap=True)
            # Single shared host buffer across all 3 datasets (ZERO 3x host leak!)
            assert len(writer._face3d_bufs) == 1
            cur_ids = [id(b[3]) for b in next(iter(writer._face3d_bufs.values()))[1]]
            if first_buf_ids is None:
                first_buf_ids = cur_ids
            else:
                assert cur_ids == first_buf_ids, f"Dataset {name} allocated duplicate host buffer!"

        # Switching to a different-shaped dataset clears the previous buffer so len stays 1
        arr_alt = rng.standard_normal((Q, mu_alt, mu_alt)) + 1j * rng.standard_normal((Q, mu_alt, mu_alt))
        refs["small_3d"] = arr_alt
        for q in range(Q):
            slab = device_put_process_local(arr_alt[q:q + 1], face_sh)
            writer.write_3d_face_1q("small_3d", slab, q_row=q, delete=True, overlap=True)
        assert len(writer._face3d_bufs) == 1

        # Switching to 4D face writes clears 3D cache and reuses ONE shared 4D buffer across datasets & band offsets
        first_4d_ids = None
        for name in ("psi_a", "psi_b"):
            arr4 = rng.standard_normal((K4, nb4, ns4, mu_p)) + 1j * rng.standard_normal((K4, nb4, ns4, mu_p))
            refs[name] = arr4[:, :, :, :mu_l]
            for b0 in (0, 4):
                slab4 = device_put_process_local(arr4[:, b0:b0 + 4], face4_sh)
                writer.write_4d_face(
                    name, slab4, offset=(0, b0, 0, 0), valid_shape=(K4, 4, ns4, mu_l),
                    delete=True, overlap=True,
                )
                assert len(writer._face3d_bufs) == 0
                assert len(writer._face4d_bufs) == 1
                cur4_ids = [id(b[3]) for b in next(iter(writer._face4d_bufs.values()))[2]]
                if first_4d_ids is None:
                    first_4d_ids = cur4_ids
                else:
                    assert cur4_ids == first_4d_ids, f"4D write ({name}, b0={b0}) allocated duplicate host buffer!"
        writer.sync_writes()

    # Verify bit-exact HDF5 data on disk for all 4 datasets
    with h5py.File(str(h5_path), "r") as f:
        for name, ref in refs.items():
            np.testing.assert_array_equal(f[name][:], ref)

    # _sharded_strip_plan contract: ml < P returns None (preserving C++ all_to_all divisibility)
    source_xy = (None, ("x",), ("y",))
    for side in (2, 4, 16, 24):
        P_ = side * side
        m_fake = _fake_mesh(side, side)
        m_fake.axis_names = ("x", "y")
        # ml = (P_ - 1) < P_ -> must return None
        shape_small = (1, side * (P_ - 1), 1024)
        assert _sharded_strip_plan(
            shape_small, shape_small, source_xy, 16, m_fake, shape_small,
            budget=256 << 20, min_run=1, op="write",
        ) is None
        # ml = P_ >= P_ -> valid ("sharded_strip", ...) plan
        shape_ok = (1, side * P_, 1024)
        plan_ok = _sharded_strip_plan(
            shape_ok, shape_ok, source_xy, 16, m_fake, shape_ok,
            budget=256 << 20, min_run=1, op="write",
        )
        assert plan_ok is not None and plan_ok[0] == "sharded_strip" and plan_ok[2] % P_ == 0


# ===========================================================================
# 8. P1-8: wfn_loader 64 MiB subblock + world-throttled io_threads
# ===========================================================================


def test_p1_8_wfn_loader_64mib_subblock_and_world_throttled_io_threads(monkeypatch):
    """wfn_loader uses 64 MiB subblocks and throttles per-rank io_threads so P=576 issues 576 streams, not 2,304."""
    from wfn_loader import loader as wl

    assert wl._CONTIG_BAND_SUBBLOCK_BYTES == (64 << 20)
    assert wl._contig_io_threads(1) == 4
    assert wl._contig_io_threads(16) == 4
    assert wl._contig_io_threads(64) == 4
    assert wl._contig_io_threads(128) == 2
    assert wl._contig_io_threads(256) == 1
    assert wl._contig_io_threads(400) == 1
    assert wl._contig_io_threads(576) == 1
    # Aggregate streams at P=576 stay 576 (1 per rank), never 2,304
    assert 576 * wl._contig_io_threads(576) == 576

    # At world=576, WfnLoader._ensure_contig_io_pool returns None (no extra threads spawned)
    monkeypatch.setattr(jax, "process_count", lambda: 576)
    dummy_loader = wl.WfnLoader.__new__(wl.WfnLoader)
    dummy_loader._closed = False
    assert dummy_loader._ensure_contig_io_pool() is None


# ===========================================================================
# 9. P1-9: vcoul batched v_head_fn + sphere 256 MiB chunk + v_q_g_flat 16k g_chunk
# ===========================================================================


def test_p1_9_vcoul_batched_v_head_fn_and_per_q_cast():
    """v_qG_table & head_slot_table invoke v_head_fn ONCE across 640 q's with bit-exact parity."""
    from vcoul import Bulk3D, CoulombGeometry, head_slot_table, v_qG_table

    bvec = np.diag([0.5, 0.5, 0.5])
    vol = (2.0 * np.pi) ** 3 / abs(np.linalg.det(bvec))
    geom = CoulombGeometry(bvec=bvec, cell_volume=vol, fft_grid=(8, 8, 8))

    # Build 640 q-points (Fe 20^3 scale count) including Gamma (q=0) and tied zone-boundary q's
    rng = np.random.default_rng(31809)
    n_q = 640
    q_frac = np.zeros((n_q, 3), dtype=np.float64)
    q_frac[1] = np.array([0.5, 0.0, 0.0])  # exact 2-way tie: G=(0,0,0) and G=(-1,0,0)
    q_frac[2:] = rng.uniform(-0.45, 0.45, size=(n_q - 2, 3))
    # Ensure no accidental Gamma for qi >= 2
    q_frac[2:, 0] = np.where(np.abs(q_frac[2:, 0]) < 0.05, 0.12, q_frac[2:, 0])

    # Small G-sphere in int32 (verify no giant float64 copy is needed upfront)
    g_list = np.array(
        [[gx, gy, gz] for gx in (-1, 0, 1) for gy in (-1, 0, 1) for gz in (-1, 0, 1)],
        dtype=np.int32,
    ).T  # (3, 27)
    gvecs = np.broadcast_to(g_list[None, :, :], (n_q, 3, 27)).copy()

    def _pure_head(K_cart):
        K = np.asarray(K_cart, dtype=np.float64).reshape(-1, 3)
        # Centrosymmetric f(K) = f(-K) depending on anisotropic K components
        return 100.0 + 3.0 * K[:, 0] ** 2 + 5.0 * K[:, 1] ** 2 + 7.0 * K[:, 2] ** 2

    calls: list[tuple[int, int]] = []

    def _spy_head(K_cart):
        K = np.asarray(K_cart, dtype=np.float64)
        calls.append(K.shape)
        return _pure_head(K)

    # Batched call
    got = v_qG_table(Bulk3D(), q_frac, gvecs, geometry=geom, vcoul_cutoff_ry=10.0, v_head_fn=_spy_head)
    assert len(calls) == 1, f"Expected 1 batched v_head_fn call across 640 q's, got {len(calls)}"
    assert calls[0][0] >= n_q  # 639 non-Gamma q's, qi=1 has tie mult >= 2 -> >= 640 rows

    # Reference via 1-q-at-a-time calls
    ref = np.zeros_like(got)
    for qi in range(n_q):
        ref[qi] = v_qG_table(
            Bulk3D(), q_frac[qi:qi + 1], gvecs[qi:qi + 1],
            geometry=geom, vcoul_cutoff_ry=10.0, v_head_fn=_pure_head,
        )[0]
    np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-14)

    # Same single-call check for head_slot_table
    calls.clear()
    ht = head_slot_table(Bulk3D(), q_frac, gvecs, geometry=geom, vcoul_cutoff_ry=10.0, v_head_fn=_spy_head)
    assert len(calls) == 1, f"Expected 1 batched v_head_fn call in head_slot_table, got {len(calls)}"
    assert ht.mult[0] == 0 and ht.mult[1] == 2
    assert ht.v_avg[1] == pytest.approx(float(got[1, ht.sel[1, 0]]), rel=1e-14)


def test_p1_9_vcoul_sphere_256mib_chunk_cap_and_vq_g_flat_16k_scaling(monkeypatch):
    """vcoul.sphere bounds q_chunk_size to 1 on 1,000-atom 24M FFT grid; v_q_g_flat scales g_chunk to 16,384."""
    from vcoul import sphere as vsph
    from gw.v_q_g_flat import _VQ_G_CHUNK_MAX, _plan_vq_group

    # 1. vcoul.sphere q_chunk_size bounded by 256 MiB / (32 * n_rtot)
    assert vsph._resolve_q_chunk_size(24_000_000) == 1     # 1,000-atom grid: 1 (not 16 = 13.7 GB!)
    assert vsph._resolve_q_chunk_size(4_000_000) == 2      # 160^3 grid
    assert vsph._resolve_q_chunk_size(64 ** 3) == 16       # small grid keeps full 16
    assert vsph._resolve_q_chunk_size(64 ** 3, 3) == 3     # explicit smaller chunk respected

    # Functional parity of bare_coulomb_sphere_mask/indices under tight _SPHERE_CHUNK_BYTES
    bvec = np.diag([0.4, 0.4, 0.4])
    q_frac = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.25, 0.25, 0.25], [-0.25, 0.25, 0.0]])
    m_ref, g_ref = vsph.bare_coulomb_sphere_mask((8, 8, 8), bvec, q_frac, 4.0, q_chunk_size=16)
    i_ref = vsph.bare_coulomb_sphere_indices((8, 8, 8), bvec, q_frac, 4.0, q_chunk_size=16)
    monkeypatch.setattr(vsph, "_SPHERE_CHUNK_BYTES", 32 * 512)  # forces chunk=1
    m_got, g_got = vsph.bare_coulomb_sphere_mask((8, 8, 8), bvec, q_frac, 4.0)
    i_got = vsph.bare_coulomb_sphere_indices((8, 8, 8), bvec, q_frac, 4.0)
    np.testing.assert_array_equal(m_got, m_ref)
    np.testing.assert_array_equal(g_got, g_ref)
    np.testing.assert_array_equal(i_got["ngk_per_q"], i_ref["ngk_per_q"])
    for a, b in zip(i_got["idx_per_q"], i_ref["idx_per_q"]):
        np.testing.assert_array_equal(a, b)

    # 2. v_q_g_flat._plan_vq_group scales g_chunk up to 16,384 when room & collective cap permit
    assert _VQ_G_CHUNK_MAX == 16384
    monkeypatch.setenv("LORRAX_COLLECTIVE_CHUNK_MB", "0")  # unbounded collective chunk to test room cap
    mesh576 = _fake_mesh(24, 24)
    tiles_1k = [dict(n_rmu_L=150_000, n_rmu_R=150_000, same_zeta=True, n_sub=1)]
    _, g_big, _ = _plan_vq_group(
        tiles_1k, rows=[150_000], n_q=1, ngkmax=500_000, mesh_xy=mesh576,
        g_chunk=None, budget_bytes=60e9,
    )
    assert g_big == 16384, f"Expected g_chunk=16384 on 1,000-atom 60 GB room, got {g_big}"

    # Also scales up above 4,096 with budget_bytes=None + live room_bytes=60 GiB
    _, g_room, _ = _plan_vq_group(
        tiles_1k, rows=[150_000], n_q=1, ngkmax=500_000, mesh_xy=mesh576,
        g_chunk=None, budget_bytes=None, room_bytes=60.0 * (1 << 30),
    )
    assert g_room > 4096, f"Expected live room_bytes to widen g_chunk above 4096, got {g_room}"

    # Tight budget still clamps g_chunk cleanly below 4096
    _, g_tight, _ = _plan_vq_group(
        tiles_1k, rows=[150_000], n_q=1, ngkmax=500_000, mesh_xy=mesh576,
        g_chunk=None, budget_bytes=3.0e9,
    )
    assert 1 <= g_tight < 4096
