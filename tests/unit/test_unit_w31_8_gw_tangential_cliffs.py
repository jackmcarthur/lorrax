"""Wave 31.8 Builder C3 unit & parity tests: P = 1..576 GW / tangential scaling-cliff fixes.

Covers all 7 surgical P0/P1 fixes:
1. P0-C4: Decoupled tangential resident peak (``screening.tangential_resident_peak_bytes``
   and ``tangential_coulomb_roots_resident_peak``) across ``screening.py``,
   ``response_bank._should_stage_coulomb_roots``, and ``common.memory_plan``.
2. P0-C5: Room-aware ``response_bank.parent_span`` (restoring ``qwidth == Q`` on 9N-40G)
   and ``streamed_moment_totals`` ``can_reuse`` for both ``n_batch == 1`` and ``n_batch > 1``.
3. P0-C6: ``tangential_store`` ``early_alloc=True`` + ``async_contig=True``,
   direct-extent one-shot/map-0 write via ``pole_budget`` / ``column_bound``,
   and chunked ``<= 256 MiB`` threaded ``uint8`` SHA-256 ``_hash_factor_batch`` parity.
4. P0-C1: Zero-replication per-tile ``fold_in`` rSVD probe in ``_rsvd_face_kernel``
   and distributed face ``eigh_plan.batched`` dilation routing ``_rsvd_face_distributed``.
5. P0-C2 & C8: Shared Stage-4 ``20*M`` floor (``tangential_stage4_ritz_1q_ws``),
   sequential-stage max ``face_reduction_bytes``, and huge-``N_mu`` room-aware
   direction/pole cap (``tangential_room_pencil_cap``).
6. P0-C3, C7, C10: ``select_subtile_2d_grid`` min-width (128) & SUMMA crossover guards,
   k-batched ``all_gather`` in ``subtile_stream`` chunked band gathers, ``r_est``
   clamping to ``est_sm``, ``w_isdf`` resident ``QM + F`` parity, and shared
   ``face_pole_k_slabs`` planner/runtime alignment.
7. P1-C9 & C12: ``qsgw_head._head_wing_kernel_face`` outer ``k_block`` scan parity
   and ``w_dyson`` room-aware ``qb`` / ``panel_cap`` / donated-LU ``dyson_q_chunk``.
"""
from __future__ import annotations

import hashlib
from types import SimpleNamespace as NS
from unittest.mock import patch

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires >= 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape(shape), ("x", "y"))


# ===========================================================================
# 1. P0-C4: Tangential resident peak & Coulomb-root staging parity
# ===========================================================================


def test_w31_8_c4_tangential_resident_peak_and_coulomb_roots(monkeypatch):
    from common.memory_plan import build_gw_memory_plan
    from gw.response_bank import _should_stage_coulomb_roots
    from gw.screening import (
        _estimate_resident_peak,
        screening_host_staging_plan,
        tangential_coulomb_roots_resident_peak,
        tangential_resident_peak_bytes,
    )

    monkeypatch.delenv("LORRAX_TIER_PIN", raising=False)
    monkeypatch.delenv("LORRAX_DISK_Q_SPILL", raising=False)
    monkeypatch.delenv("LORRAX_DISK_POLES", raising=False)

    # (a) Tangential is decoupled from GN-PPM's 2*QM + W0 + Wci + persist/fit formulas:
    #     MoS2 4x4 ZG on 4N-40G (P=16, mu=11280, nq=5, F=0.14 GB, QM=0.64 GB, budget=28.67 GB).
    m_tan, qm_tan, peak_tan = _estimate_resident_peak(
        n_mu=11280, n_q=5, ranks=16, F_bytes=0.14e9, qc_res=5,
        lu_ws_res_bytes=0.8e9, lu_ws_1q_bytes=0.2e9, contexts_bytes=0.5e9,
        mode_s="tangential", trs_allowed=True, persist_w0=True,
    )
    _, _, peak_gn = _estimate_resident_peak(
        n_mu=11280, n_q=5, ranks=16, F_bytes=0.14e9, qc_res=5,
        lu_ws_res_bytes=0.8e9, contexts_bytes=0.5e9,
        mode_s="gn_ppm", trs_allowed=True, persist_w0=True,
    )
    _, _, peak_direct = tangential_resident_peak_bytes(
        n_mu=11280, n_q=5, ranks=16, F_bytes=0.14e9,
        lu_ws_bytes=0.2e9, contexts_bytes=0.5e9,
    )
    assert peak_tan == pytest.approx(peak_direct)
    assert peak_tan < peak_gn
    assert abs(qm_tan - 0.636e9) < 0.01e9
    assert peak_tan < 4.0e9

    # (b) Mid-pressure case where GN-PPM spills (4*QM+F > 28.67 GB) while tangential stays resident!
    #     mu=20000, nq=6, P=16 -> M=0.40 GB, QM=2.40 GB (or mu=32000, nq=7 -> M=1.024 GB, QM=7.17 GB).
    p_gn_mid = screening_host_staging_plan(
        n_mu=32000, n_q=7, ranks=16, F_bytes=1.0e9, budget_bytes=28.67e9,
        platform="CUDA", mode="gn_ppm", trs_allowed=True, persist_w0=True,
        qc_res=7, lu_ws_res_bytes=1.0e9, lu_ws_t2_bytes=0.4e9, contexts_bytes=0.5e9,
        host_budget_bytes=256e9,
    )
    p_tan_mid = screening_host_staging_plan(
        n_mu=32000, n_q=7, ranks=16, F_bytes=1.0e9, budget_bytes=28.67e9,
        platform="CUDA", mode="tangential", trs_allowed=True, persist_w0=True,
        qc_res=7, lu_ws_res_bytes=1.0e9, lu_ws_t2_bytes=0.4e9, contexts_bytes=0.5e9,
        host_budget_bytes=256e9,
    )
    assert p_gn_mid.mode == "host_staged"
    assert p_tan_mid.mode == "resident"
    assert p_tan_mid.resident_peak_bytes < 28.67e9

    # (c) _should_stage_coulomb_roots uses shared tangential_coulomb_roots_resident_peak
    #     (F + QM + 4*M + lu_ws + ctx > 0.90 * budget) instead of F + 2*QM > 0.85 * budget.
    #     Test a case where F + 2*QM = 28.14 GB > 0.85*28.67 = 24.37 GB (old cliff spilled!),
    #     while F + QM + 4*M + lu + ctx ~ 17.5 GB <= 0.90*28.67 = 25.80 GB (stays resident!).
    fake_mesh = NS(size=16, shape={"x": 4, "y": 4})
    # n_packed=25600, P=16 -> M = 16*25600^2/16 = 0.655 GB; nq=21 -> QM = 13.76 GB.
    meta_mid = NS(mu_basis=NS(n_packed=25600))
    v_res = NS(is_resident=True)
    with patch("distrib_la.mesh_platform", return_value="CUDA"), \
         patch("common.gpu_utils.device_budget_bytes", return_value=28.67e9), \
         patch("gw.screening.psi_face_bytes_per_rank", return_value=0.14e9), \
         patch("gw.w_dyson.dyson_lu_workspace", return_value=NS(at=lambda _r: 0.5e9)):
        use_staged_mid, _ = _should_stage_coulomb_roots(
            meta_mid, NS(), {}, fake_mesh, (0, 21), v_res,
        )
        assert use_staged_mid is False

        # Verify tight 3.2 GB budget STILL stages 1-q roots!
        with patch("common.gpu_utils.device_budget_bytes", return_value=3.2e9):
            use_staged_tight, _ = _should_stage_coulomb_roots(
                NS(mu_basis=NS(n_packed=11280)), NS(), {},
                NS(size=4, shape={"x": 2, "y": 2}), (0, 5), v_res,
            )
            assert use_staged_tight is True

    _, _, roots_peak = tangential_coulomb_roots_resident_peak(
        n_mu=25600, n_q=21, ranks=16, F_bytes=0.14e9, lu_ws_bytes=0.5e9, contexts_bytes=0.5e9,
    )
    assert roots_peak < 0.90 * 28.67e9

    # (d) memory_plan synced on 4N-40G MoS2 4x4 tangential stays resident!
    plan_4n40 = build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=304, nb_chi=1264, n_mu=11280, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=28.67e9, limit_bytes=36.0e9, total_bytes=40.0e9,
        linalg="distributed", backend="CUDA", ngkmax=25000, ng_zeta=25000,
        fft_grid=(64, 64, 128), kgrid=(3, 3, 1), trs_allowed=True, sys_dim=2,
        compute_mode="tangential", n_pole=8, persist_w0=True, write_zeta_file=True,
        restart=False, ranks_per_node=4, host_node_total_bytes=251 << 30,
    )
    st = {s.name: s for s in plan_4n40.stages}
    assert "host-staged" not in st["1. Resident psi & V(q)"].bottleneck
    assert st["3. Screening chi0 & W"].peak_bytes < 10.0e9


# ===========================================================================
# 2. P0-C5: Room-aware parent_span & device_reuse for n_batch >= 1
# ===========================================================================


def test_w31_8_c5_moment_parent_span_and_device_reuse_parity():
    from common.collectives import device_put_process_local
    from gw.response_bank import _DirectMomentCarrier, parent_span, streamed_moment_totals
    from gw.tangential_recipe import CapacityLedger

    # (a) MoS2 4x4 on 9N-40G (P=36): face_bytes=56.5 MB, fixed=16*M=904 MB, per_q=10*M=565 MB.
    #     Old fixed TILE_BYTES=1 GiB collapsed to qwidth=1; room=25 GB restores qwidth == Q == 5!
    face_9n = 16 * 11280 * 11280 // 36
    assert parent_span(5, layer=1, parent_bytes=10 * face_9n, fixed_bytes=16 * face_9n) == 1
    assert parent_span(
        5, layer=1, parent_bytes=10 * face_9n, fixed_bytes=16 * face_9n, room_bytes=25 << 30,
    ) == 5

    # (b) MoS2 4x4 on 4N-40G (P=16): restores qwidth == 5!
    face_4n = 16 * 11280 * 11280 // 16
    assert parent_span(
        5, layer=1, parent_bytes=10 * face_4n, fixed_bytes=16 * face_4n, room_bytes=24 << 30,
    ) == 5

    # (c) Tight room < TILE_BYTES respects room cap (never exceeds min(room, ...)).
    assert parent_span(
        10, layer=1, parent_bytes=100 << 20, fixed_bytes=0, room_bytes=256 << 20,
    ) <= 3

    # (d) _DirectMomentCarrier multi-batch slicing (n_batch > 1) + streamed_moment_totals can_reuse!
    mesh = _mesh4((2, 2))
    nq, n_dim = 5, 8
    rng = np.random.default_rng(31802)
    carry_np = rng.normal(size=(4, nq, n_dim, n_dim)) + 1j * rng.normal(size=(4, nq, n_dim, n_dim))
    carry_d = device_put_process_local(carry_np, NamedSharding(mesh, P(None, None, "x", "y")))

    carrier = _DirectMomentCarrier(carry_d, n_total=2, nq=nq)
    b0 = carrier.take_batch(0, 2)
    assert carrier.carry is not None  # still live for remaining batches
    b1 = carrier.take_batch(2, 4)
    assert carrier.carry is not None
    b2 = carrier.take_batch(4, 5)
    assert carrier.carry is None  # released on final batch
    for o in range(2):
        got = np.concatenate([np.asarray(b0[o]), np.asarray(b1[o]), np.asarray(b2[o])], axis=0)
        np.testing.assert_allclose(got, carry_np[o], rtol=1e-14, atol=1e-14)

    # Verify streamed_moment_totals enters device_reuse even when width < nq (n_batch > 1)
    # whenever carry + 1 Dyson batch fits in ledger room!
    meta = NS(
        nk_tot=nq, n_rmu=n_dim, nspinor=1, nspin=1, nspinor_wfnfile=1, cell_volume=100.0,
        mu_basis=NS(n_packed=n_dim, n_logical=n_dim),
        _last_direct_stream=dict(
            n_outputs=4, q_ids=tuple(range(nq)), band_ranges=None,
            ordered=False, vertex=None, streamed=False,
        ),
    )
    meta.tangential_capacity = CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=1 << 30)
    meta.tangential_capacity.live_stages = ()
    enk = np.array([[-0.5, -0.2, 0.4, 0.9]], dtype=np.float64)
    occ = np.array([[1.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    wfns = NS(
        enk=enk, occ=occ, green_parent=None,
        slices=NS(b0=0, b4_logical=4, b4_padded=4, cond=slice(0, 4)),
    )
    receipt = dict(correlation_count=0)
    carry_d2 = device_put_process_local(carry_np, NamedSharding(mesh, P(None, None, "x", "y")))

    with patch("gw.response_bank.response_weights", return_value=(enk, occ, 1.0 - occ, 0.1, {})), \
         patch("gw.response_bank._stream_scratch", return_value=0), \
         patch("gw.response_bank.stream_weights", return_value=jnp.zeros((1, 4))), \
         patch("gw.response_bank.response_stream", return_value=(lambda *a: carry_d2, ())), \
         patch("gw.response_bank._direct_placed", return_value=(jnp.zeros(1), jnp.zeros(1), jnp.zeros(2), jnp.zeros(1))):
        res = streamed_moment_totals(
            wfns, meta, mesh_xy=mesh, qids=list(range(nq)), width=2,
            execute=lambda fn, args, _lbl, **_kw: fn(*args),
            ordered=False, receipt=receipt, root="/tmp", vertex=None,
        )
    assert res is not None
    direct_obj, finish = res
    assert isinstance(direct_obj, _DirectMomentCarrier)
    assert finish is None
    assert receipt["moment_stream"]["residence"] == "device_reuse"
    assert receipt["moment_stream"]["q_batches"] == 3
    assert receipt["moment_stream"]["width"] == 2


# ===========================================================================
# 3. P0-C6: tangential_store async_contig, direct_extent & chunked uint8 hash
# ===========================================================================


def test_hash_padded_shards_share_slice_schedule(monkeypatch):
    """A partial or empty owner must issue the same device slices as a full one."""
    from file_io import tangential_store as ts

    class TracedShard(np.ndarray):
        def __getitem__(self, key):
            self.calls.append(key)
            return np.asarray(self)[key]

    # Three physical rows per owner, with 3, 3, 2, 0 live rows respectively.
    factor = np.arange(2 * 12 * 4, dtype="<c16").reshape(2, 12, 1, 4)
    shards = []
    for start in range(0, 12, 3):
        index = np.s_[:, start:start + 3, :, :]
        data = factor[index].view(TracedShard)
        data.calls = []
        shards.append(NS(index=index, data=data, replica_id=0))
    monkeypatch.setattr(ts, "_gather_k_rows_for_hash", lambda mesh: lambda a: NS(addressable_shards=shards))
    monkeypatch.setattr(ts, "_HASH_STRIP_BYTES", 2 * 3 * 16)  # two live-width rows at most
    hashes, _ = ts._hash_factor_batch(
        factor, np.ones((2, 3)), nmu=8, components=1, kmax=3, mesh=NS(shape={"x": 2, "y": 2}))
    calls = shards[0].data.calls
    assert len(calls) > 1 and all(shard.data.calls == calls for shard in shards)
    for q in range(2):
        for row in range(8):
            assert hashes[q, row].tobytes() == hashlib.sha256(factor[q, row, 0, :3].tobytes()).digest()


@pytest.mark.parametrize("components", [1, 3])
def test_w31_8_c6_tangential_store_hash_and_direct_extent_p4(tmp_path, monkeypatch, components):
    from common.collectives import device_put_process_local
    from file_io import tangential_store as ts
    from gw.tangential_recipe import CapacityLedger

    mesh = _mesh4((2, 2))
    n_q, nmu, kmax = 5, 10, 8
    active_k = [4, 7, 8, 2, 5]
    rng = np.random.default_rng(31803 + components)
    factor = rng.normal(size=(n_q, nmu, components, kmax)) + 1j * rng.normal(size=(n_q, nmu, components, kmax))
    poles = np.ones((n_q, kmax), dtype=np.float64)
    for q, kc in enumerate(active_k):
        factor[q, :, :, kc:] = 0.0
        poles[q, :kc] = np.sort(rng.uniform(0.5, 5.0, kc))

    # Reference triple-loop SHA-256 digest
    hdr = {
        "n_q_irr": n_q, "n_mu_logical": nmu, "nspinor": 4 if components == 3 else 2,
        "qirr": {"irr_idx_q": np.zeros(n_q, np.int32)}, "Kmax": kmax, "K": active_k,
        "factor_components": components, "identity": {"test": f"w318_c{components}"},
    }
    dig_ref = hashlib.sha256(
        ts._json({k: v for k, v in hdr.items() if k not in ("digest", "finalized", "batches", "direct_extent")}).encode()
    )
    for q in range(n_q):
        rh = np.zeros((nmu * components, 32), np.uint8)
        for i in range(nmu):
            for c in range(components):
                rh[i * components + c] = np.frombuffer(
                    hashlib.sha256(np.asarray(factor[q, i, c], "<c16").tobytes()).digest(),
                    np.uint8,
                )
        dig_ref.update(rh.tobytes())
        dig_ref.update(np.asarray(poles[q:q + 1], "<f8").tobytes())

    # (a) Chunked _hash_factor_batch returns uint8 (4x smaller than uint32!) and matches
    #     reference bit-exactly even when forced into multi-strip q_step & r_step!
    fac_pad = np.pad(factor, ((0, 0), (0, 2), (0, 0), (0, 2)))  # n_can=12, k_cap=10
    fac_sh = device_put_process_local(fac_pad, NamedSharding(mesh, P(None, "x", None, "y")))
    monkeypatch.setattr(ts, "_HASH_STRIP_BYTES", 512)  # force tiny multi-strip chunking
    rh0, ph0 = ts._hash_factor_batch(fac_sh[:2], poles[:2], nmu=nmu, components=components, kmax=kmax, mesh=mesh)
    rh1, ph1 = ts._hash_factor_batch(fac_sh[2:], poles[2:], nmu=nmu, components=components, kmax=kmax, mesh=mesh)
    assert rh0.dtype == np.uint8 and rh1.dtype == np.uint8
    assert ts._finish_inflight_digest(hdr, {0: (2, rh0, ph0), 2: (5, rh1, ph1)}, mesh) == dig_ref.hexdigest()

    # Also test zero-tail padding (written < kmax) and written == 0!
    fac_short = device_put_process_local(
        np.pad(factor[:, :, :, :4], ((0, 0), (0, 2), (0, 0), (0, 0))),
        NamedSharding(mesh, P(None, "x", None, "y")),
    )
    fac_z = factor.copy()
    fac_z[:, :, :, 4:] = 0.0
    dig_z = hashlib.sha256(
        ts._json({k: v for k, v in hdr.items() if k not in ("digest", "finalized", "batches", "direct_extent")}).encode()
    )
    for q in range(n_q):
        rh = np.zeros((nmu * components, 32), np.uint8)
        for i in range(nmu):
            for c in range(components):
                rh[i * components + c] = np.frombuffer(
                    hashlib.sha256(np.asarray(fac_z[q, i, c], "<c16").tobytes()).digest(),
                    np.uint8,
                )
        dig_z.update(rh.tobytes())
        dig_z.update(np.asarray(poles[q:q + 1], "<f8").tobytes())
    rh_zt, ph_zt = ts._hash_factor_batch(fac_short, poles, nmu=nmu, components=components, kmax=kmax, mesh=mesh)
    assert rh_zt.dtype == np.uint8
    assert ts._finish_inflight_digest(hdr, {0: (n_q, rh_zt, ph_zt)}, mesh) == dig_z.hexdigest()

    # (b) _direct_extent uses pole_budget / column_bound on map 0 / one-shot without bloat!
    meta_oneshot = NS()
    assert ts._direct_extent(meta_oneshot, {"recipe": {"pole_budget": 100}}, live=80, whole=False) == 100
    assert ts._direct_extent(meta_oneshot, {"column_bound": 64}, live=48, whole=False) == 64
    # Bloat guard: refuses 10000-column direct extent when batch 0 only has 10 live poles!
    assert ts._direct_extent(meta_oneshot, {"recipe": {"pole_budget": 10000}}, live=10, whole=False) is None
    # SC adds headroom to a known partial-batch bound and to a complete live census.
    meta_sc = NS(tangential_k_capacity={})
    ext_sc = ts._direct_extent(meta_sc, {"sector": None, "recipe": {"pole_budget": 100}}, live=80, whole=False)
    want_sc = int(np.ceil(100 * (1.0 + ts._K_HEADROOM)))
    assert ext_sc == meta_sc.tangential_k_capacity["None"] == want_sc
    # A complete census sets the capacity from the live count with headroom.
    meta_sc = NS(tangential_k_capacity={})
    ext_sc = ts._direct_extent(meta_sc, {"sector": None}, live=100, whole=True)
    assert ext_sc == want_sc and meta_sc.tangential_k_capacity["None"] == want_sc

    # (c) Check early_alloc=True & async_contig=True are enabled in tangential_store write paths
    import inspect
    src_ts = inspect.getsource(ts.write_tangential_model) + inspect.getsource(ts._write_final_batch) + inspect.getsource(ts._finalize_model)
    assert "early_alloc=True" in src_ts
    assert "async_contig=True" in src_ts

    # (d) Real multi-batch file write with direct_extent + async_contig + _model_digest parity!
    if components == 1:
        from symmetry_maps import QirrTables
        nmu_d = 12  # divisible by px=2, py=2
        fac_d_np = (
            rng.normal(size=(n_q, nmu_d, 1, kmax))
            + 1j * rng.normal(size=(n_q, nmu_d, 1, kmax))
        )
        for q, kc in enumerate(active_k):
            fac_d_np[q, :, :, kc:] = 0.0
        basis = NS(
            n_logical=nmu_d, n_canonical=nmu_d, n_packed=nmu_d, mesh_xy=mesh,
            is_identity=True,
            canonical_indices=np.arange(nmu_d, dtype=np.int32),
            lattice=(4, 4, 4),
            unpack_axis=lambda a, _ax: a,
        )
        meta_f = NS(
            nk_tot=n_q, n_rmu=nmu_d, n_rmu_padded=nmu_d, nspinor=1, nspinor_wfnfile=1,
            nkx=n_q, nky=1, nkz=1, fft_grid=(4, 4, 4), mu_basis=basis,
        )
        meta_f.tangential_capacity = CapacityLedger(meta_f, mesh_xy=mesh, device_budget_bytes=1 << 32)
        meta_f.tangential_capacity.live_stages = ()
        qirr_t = QirrTables(
            irr_idx_q=np.arange(n_q, dtype=np.int32),
            sym_idx_q=np.zeros(n_q, dtype=np.int32),
            q_irr_frac=np.zeros((n_q, 3), dtype=np.float64),
            sym_perm=np.arange(nmu_d, dtype=np.int32)[None, :],
            L_table=np.zeros((1, nmu_d, 3), dtype=np.int32),
            n_sym_spatial=1,
        )
        sym_t = NS(
            trs_allowed=True,
            active_symmetry_rows=np.array([0], dtype=np.int32),
            operation_typing_source="test",
            operation_rows=lambda rows: (
                np.eye(3, dtype=np.int32)[None, ...],
                np.zeros((1, 3), dtype=np.float64),
                np.zeros((1,), dtype=np.int8),
            ),
            spinor_action=lambda rows, nspinor=1: np.ones((1, 1, 1), dtype=np.complex128),
        )
        tables = dict(qirr=qirr_t, q_irr_full_idx=np.arange(n_q, dtype=np.int64), sym=sym_t)
        recipe = dict(
            recipe_version="v1", recipe_hash="rhash", gate_version="g1", gate_hash="ghash",
            accuracy="production", pole_budget=kmax,
            census=dict(trs_allowed=True),
            operator_realization="little-group-reynolds-v1",
        )
        ident = {k: f"id_{k}" for k in ts._IDENTITY_KEYS}
        model_path = tmp_path / "direct_oneshot.h5"
        fac_exact = device_put_process_local(fac_d_np, NamedSharding(mesh, P(None, "x", None, "y")))
        poles_d = device_put_process_local(poles, NamedSharding(mesh, P()))
        # Batch 0 (q=[0,2]) + Batch 1 (q=[2,5]): both write directly (0 staging group!)
        ts.write_tangential_model(
            model_path, fac_exact[:2], poles_d[:2], active_k[:2],
            q_span=(0, 2), meta=meta_f, tables=tables, recipe=recipe,
            receipts={"identity": ident, "batch": 0},
        )
        final_hdr = ts.write_tangential_model(
            model_path, fac_exact[2:], poles_d[2:], active_k[2:],
            q_span=(2, 5), meta=meta_f, tables=tables, recipe=recipe,
            receipts={"identity": ident, "batch": 1},
        )
        assert final_hdr["finalized"] is True
        assert final_hdr["Kmax"] == kmax
        assert all(b["name"] is None for b in final_hdr["batches"])  # zero staging!
        # Verify on-disk digest matches in-flight digest bit-for-bit!
        recomputed = ts._model_digest(model_path, final_hdr, mesh, capacity=meta_f.tangential_capacity)
        assert final_hdr["digest"] == recomputed
        with h5py.File(model_path, "r") as h5:
            assert "staging" not in h5
            np.testing.assert_allclose(h5["factor"][:], fac_d_np, rtol=1e-14, atol=1e-14)
            np.testing.assert_allclose(h5["poles2_ry2"][:], poles, rtol=1e-14, atol=1e-14)


# ===========================================================================
# 4. P0-C1: Zero-replication rSVD probe & distributed dilation eigh
# ===========================================================================


def test_w31_8_c1_rsvd_zero_rep_probe_and_distributed_dilation_p4():
    import distrib_la
    from common.collectives import device_put_process_local
    from gw.tangential_directions import (
        _rsvd_face_dist_helpers,
        _rsvd_face_distributed,
        _rsvd_face_kernel,
        _should_use_distributed_rsvd_dilation,
    )

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    b, n, ell = 2, 32, 8

    # (a) Threshold check: routes to distributed whenever 2*ell > 2048 OR 16*nb*(2*ell)^2 > max(64M, 5% room).
    assert _should_use_distributed_rsvd_dilation(1, 1025, room_bytes=64e9) is True
    assert _should_use_distributed_rsvd_dilation(1, 1024, room_bytes=64e9) is False
    # 16 * 8 * (2*512)^2 = 134 MB > max(64 MiB, 0.05 * 1 GB = 50 MB) -> True!
    assert _should_use_distributed_rsvd_dilation(8, 512, room_bytes=1e9) is True
    assert _should_use_distributed_rsvd_dilation(2, 8, room_bytes=10e9) is False

    # (b) HLO of _rsvd_face_kernel has ZERO replicated (n, ell) probe tensor!
    rng = np.random.default_rng(31804)
    # Construct rank-4 + decaying tail matrices (one full-rank, one strictly rank-3 with zero tail)
    W_np = np.zeros((b, n, n), dtype=np.complex128)
    for idx, rank in enumerate((6, 3)):
        u, _ = np.linalg.qr(rng.normal(size=(n, rank)) + 1j * rng.normal(size=(n, rank)))
        v, _ = np.linalg.qr(rng.normal(size=(n, rank)) + 1j * rng.normal(size=(n, rank)))
        s_vals = np.linspace(5.0, 0.5, rank)
        W_np[idx] = (u * s_vals[None, :]) @ v.conj().T
    W_dev = device_put_process_local(W_np, face)

    kern_fast = _rsvd_face_kernel(mesh, n, ell)
    hlo_fast = kern_fast.lower(W_dev).compile().as_text()
    assert f"f64[{n},{ell}]" not in hlo_fast
    assert f"c128[{n},{ell}]" not in hlo_fast

    # (c) HLO of distributed dilation builder has ZERO replicated (b, 2*ell, 2*ell) tensor!
    helpers = _rsvd_face_dist_helpers(mesh, n, ell)
    probe_fn, _, _, _, _, build_dil_fn, _, _, _ = helpers
    omega_dev = probe_fn(W_dev)
    # Distinct per-(ix, iy) tiles across all 4 ranks!
    tile_vals = [np.asarray(sh.data)[0] for sh in omega_dev.addressable_shards]
    assert len(tile_vals) == 4
    for i in range(4):
        for j in range(i + 1, 4):
            assert not np.allclose(tile_vals[i], tile_vals[j])

    r_dummy = device_put_process_local(
        np.zeros((b, ell, ell), dtype=np.complex128), face,
    )
    hlo_dil = build_dil_fn.lower(r_dummy).compile().as_text()
    assert f"c128[{b},{2 * ell},{2 * ell}]" not in hlo_dil

    # (d) Exact numerical parity (< 1e-12) between _rsvd_face_distributed,
    #     _rsvd_face_kernel, and NumPy SVD for BOTH full-rank and rank-deficient rows!
    eigh_plan = distrib_la.plan("eigh", mesh, n=n, backend="auto")
    s_fast, v_fast = kern_fast(W_dev)
    s_dist, v_dist = _rsvd_face_distributed(W_dev, mesh, n, ell, eigh_plan=eigh_plan)
    s_fast_h = np.asarray(jax.device_get(s_fast))
    s_dist_h = np.asarray(jax.device_get(s_dist))
    v_dist_h = np.asarray(jax.device_get(v_dist))
    assert np.all(np.isfinite(s_dist_h))
    np.testing.assert_allclose(s_dist_h, s_fast_h, rtol=1e-11, atol=1e-12)
    for idx, rank in enumerate((6, 3)):
        s_ref = np.linalg.svd(W_np[idx], compute_uv=False)
        np.testing.assert_allclose(s_dist_h[idx, :rank], s_ref[:rank], rtol=1e-11, atol=1e-12)
        # Verify W @ v_j has exact norm s_j and right singular vectors are orthonormal
        vr = v_dist_h[idx, :, :rank]
        np.testing.assert_allclose(vr.conj().T @ vr, np.eye(rank), atol=1e-11)
        wv = W_np[idx] @ vr
        np.testing.assert_allclose(np.linalg.norm(wv, axis=0), s_ref[:rank], rtol=1e-11, atol=1e-12)


# ===========================================================================
# 5. P0-C2 & C8: Stage-4 20*M floor, decoupled face_reduction_bytes, room cap
# ===========================================================================


def test_w31_8_c2_c8_stage4_floor_face_reduction_and_room_cap():
    from common.memory_plan import build_gw_memory_plan
    from gw.screening import tangential_stage4_ritz_1q_ws
    from gw.tangential_execution import face_reduction_bytes
    from gw.tangential_recipe import tangential_room_pencil_cap
    from gw.tangential_screening import _tangential_stage4_peak_with_f

    # (a) Runtime _tangential_stage4_peak_with_f includes the 20*M floor for mu > 256,
    #     matching common.memory_plan identically!
    mu, px, py = 11280, 2, 2
    m_bytes = 16.0 * mu * mu / (px * py)
    r_est, ritz_1q = tangential_stage4_ritz_1q_ws(mu, px, py)
    assert ritz_1q >= 20.0 * m_bytes
    fake_mesh = NS(shape={"x": px, "y": py}, size=px * py)
    fake_meta = NS(mu_basis=NS(n_packed=mu))
    with patch("gw.screening.psi_face_bytes_per_rank", return_value=0.29e9):
        rt_peak = _tangential_stage4_peak_with_f(None, fake_meta, fake_mesh)
    assert rt_peak == pytest.approx(0.29e9 + m_bytes + ritz_1q)
    assert rt_peak > 10.0e9  # previously underestimated at ~1.5 GB!

    plan_s4 = build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=304, nb_chi=1264, n_mu=mu, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=63.43e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=25000, ng_zeta=25000,
        fft_grid=(64, 64, 128), kgrid=(3, 3, 1), trs_allowed=True, sys_dim=2,
        compute_mode="tangential", n_pole=8, persist_w0=True, write_zeta_file=True,
        restart=False, ranks_per_node=4, host_node_total_bytes=251 << 30,
    )
    s4_stage = next(s for s in plan_s4.stages if s.name == "4. Pole fit W(q,omega)")
    assert s4_stage.peak_bytes >= ritz_1q

    # (b) face_reduction_bytes prices sequential max instead of monolithic 2*(14*r^2 + 12*n*r)*16/P!
    mesh_16 = NS(shape={"x": 4, "y": 4})
    n_test, r_test = 11280, 22560
    old_monolithic_even = 2 * (14 * r_test * r_test + 12 * n_test * r_test) * 16 // 16
    new_even = face_reduction_bytes(mesh_16, 1, rows=n_test, side=r_test, carrier=None, ordered=False)
    assert 0 < new_even < 0.35 * old_monolithic_even

    old_monolithic_ord = 2 * (5 * r_test * r_test + 3 * r_test * r_test + 12 * n_test * r_test) * 16 // 16
    new_ord = face_reduction_bytes(mesh_16, 1, rows=n_test, side=r_test, carrier=r_test // 2, ordered=True)
    assert 0 < new_ord < 0.50 * old_monolithic_ord

    # (c) Room-aware pencil cap is None for Si/Al2O3/Fe/MoS2 4x4 (<= 16384),
    #     and strictly prevents 500-1000-atom r=687,500 (482 GB/rank) OOM!
    for small_n in (256, 1024, 4096, 11280, 16384):
        assert tangential_room_pencil_cap(n_mu=small_n, ranks=4, budget_bytes=28.67e9) is None
    r_cap_1000 = tangential_room_pencil_cap(n_mu=250000, ranks=144, budget_bytes=63.43e9)
    assert r_cap_1000 is not None
    assert 10000 < r_cap_1000 < 200000  # kills r=687,500 OOM!
    # Check Stage-4 staged peak at r_cap_1000 stays well inside 63.43 GB/rank!
    assert (12 * 16 * r_cap_1000 * r_cap_1000 / 144.0) <= 0.45 * 63.43e9


# ===========================================================================
# 6. P0-C3, C7, C10: subtile guards, k-batched gathers, r_est clamp, K-slabs
# ===========================================================================


def test_w31_8_c3_c7_c10_subtile_guards_kchunk_gather_r_clamp_and_kslabs():
    from common.collectives import device_put_process_local
    from gw.subtile_stream import (
        _chunked_band_gather_to_b_ns_mu,
        _chunked_band_gather_to_ns_mu_b,
        _col_slab_local,
        _row_slab_local,
        _slab_gather_temp_cap_bytes,
        _transpose_partner_perm,
        face_pole_k_slabs,
        select_subtile_2d_grid,
    )

    # (a) select_subtile_2d_grid min-width (128) & SUMMA crossover guards:
    #     1,000-atom P=144 with n_tau_eff=1 NEVER selects 27x23=621 sub-tiles!
    #     Require tiny need only when s_mu < 1000 & s_nu < 1000 -> needs 25x25=625 slabs -> refused!
    sel_1000 = select_subtile_2d_grid(
        local_rows=20000, local_cols=20000,
        need_bytes_fn=lambda sr, sc: 1e12 * (sr / 20000.0) * (sc / 20000.0),
        room_bytes=1e9, safety=0.90, max_slabs=32, ns=1, n_tau_eff=1,
    )
    assert sel_1000 is None  # cleanly falls back to "face" SUMMA instead of 27x23!

    # Minimum width guard: local_rows=256, ns=1 refuses n_row=3 (s_mu=86 < 128), allows n_row=2 (s_mu=128)!
    sel_minw = select_subtile_2d_grid(
        local_rows=256, local_cols=256,
        need_bytes_fn=lambda sr, sc: 100.0 if sr > 128 else 50.0,
        room_bytes=80.0, safety=0.90, max_slabs=32, ns=1,
    )
    assert sel_minw == (2, 1, 128, 256)
    # If only sr <= 86 fits (below min_subtile_width=128), refuses rather than launching tiny tiles!
    sel_tiny_refused = select_subtile_2d_grid(
        local_rows=256, local_cols=256,
        need_bytes_fn=lambda sr, sc: 100.0 if sr >= 128 else 10.0,
        room_bytes=80.0, safety=0.90, max_slabs=32, ns=1,
    )
    assert sel_tiny_refused is None

    # Tiny synthetic tiles (< 128) keep full backward compatibility!
    assert select_subtile_2d_grid(
        local_rows=12, local_cols=12,
        need_bytes_fn=lambda sr, sc: 50.0 if sr <= 6 else 200.0,
        room_bytes=100.0, safety=0.90,
    ) == (2, 1, 6, 12)

    # (b) Room-aware gather cap scales between 512 MiB and TILE_BYTES (1 GiB).
    assert _slab_gather_temp_cap_bytes(1e9) == (512 << 20)
    assert _slab_gather_temp_cap_bytes(64e9) == (1024 << 20)

    # (c) K-batched chunked band gathers match unchunked gathers bit-exactly (< 1e-14)
    #     across non-divisible n_par=11, S=7, AND batch multiple k_parents per scan step!
    mesh = _mesh4((2, 2))
    px, py = 2, 2
    across = _transpose_partner_perm(2)
    n_par, nb_full, ns, mu_tot = 11, 8, 2, 14
    rng = np.random.default_rng(31806)
    x_nmu_np = rng.normal(size=(n_par, nb_full, ns, mu_tot)) + 1j * rng.normal(size=(n_par, nb_full, ns, mu_tot))
    x_mun_np = np.transpose(x_nmu_np, (0, 2, 3, 1)).copy()
    x_nmu = device_put_process_local(x_nmu_np, NamedSharding(mesh, P(None, "x", None, "y")))
    x_mun = device_put_process_local(x_mun_np, NamedSharding(mesh, P(None, None, "x", "y")))

    S_sub = 5
    # Cap sized so chunk=S_sub and k_chunk=3 (non-divisible 11 -> 4 scan steps, NOT 11!)
    cap_k3 = 3 * nb_full * ns * S_sub * 16 + 16

    from functools import partial

    @partial(jax.jit, static_argnums=(1,))
    def _run_ns_mu_b(arr, cap):
        return jax.shard_map(
            lambda a: _chunked_band_gather_to_ns_mu_b(
                a, jnp.int32(1), S_i=S_sub, spatial_axis=3, band_axis=1,
                gather_axis_name="y", p_gather=py, across=across,
                do_ppermute=True, temp_cap_bytes=cap,
            ),
            mesh=mesh, in_specs=P(None, "x", None, "y"),
            out_specs=P(None, None, "x", None), check_vma=False,
        )(arr)

    @partial(jax.jit, static_argnums=(1,))
    def _run_b_ns_mu(arr, cap):
        return jax.shard_map(
            lambda a: _chunked_band_gather_to_b_ns_mu(
                a, jnp.int32(1), S_i=S_sub, gather_axis_name="y", p_gather=py,
                across=across, do_ppermute=True, temp_cap_bytes=cap,
            ),
            mesh=mesh, in_specs=P(None, "x", None, "y"),
            out_specs=P(None, None, None, "x"), check_vma=False,
        )(arr)

    @partial(jax.jit, static_argnums=(1,))
    def _run_col(arr, cap):
        return jax.shard_map(
            lambda a: _col_slab_local(
                a, jnp.int32(1), S_nu_i=S_sub, ns_i=ns, px=px, conj_flag=False,
                input_layout="face", temp_cap_bytes=cap,
            ),
            mesh=mesh, in_specs=P(None, "x", None, "y"),
            out_specs=P(None, None, "y"), check_vma=False,
        )(arr)

    @partial(jax.jit, static_argnums=(1, 2))
    def _run_row(arr, cap, left_is_nmu):
        in_sp = P(None, "x", None, "y") if left_is_nmu else P(None, None, "x", "y")
        return jax.shard_map(
            lambda a: _row_slab_local(
                a, jnp.int32(1), S_mu_i=S_sub, px=px, py=py, across=across,
                left_is_nmu=left_is_nmu, input_layout="face", temp_cap_bytes=cap,
            ),
            mesh=mesh, in_specs=in_sp,
            out_specs=P(None, "x", None, None), check_vma=False,
        )(arr)

    big_cap = 1 << 30
    tiny_cap = 64  # forces k_chunk=1, chunk=1 too!
    for test_cap in (cap_k3, tiny_cap):
        np.testing.assert_allclose(np.asarray(_run_ns_mu_b(x_nmu, test_cap)), np.asarray(_run_ns_mu_b(x_nmu, big_cap)), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(np.asarray(_run_b_ns_mu(x_nmu, test_cap)), np.asarray(_run_b_ns_mu(x_nmu, big_cap)), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(np.asarray(_run_col(x_nmu, test_cap)), np.asarray(_run_col(x_nmu, big_cap)), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(np.asarray(_run_row(x_nmu, test_cap, True)), np.asarray(_run_row(x_nmu, big_cap, True)), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(np.asarray(_run_row(x_mun, test_cap, False)), np.asarray(_run_row(x_mun, big_cap, False)), rtol=1e-14, atol=1e-14)

    # Verify k-batching reduces scan trip count: n_par=32, k_chunk=8 -> 4 iterations (NOT 32)!
    x32 = device_put_process_local(
        np.zeros((32, nb_full, ns, mu_tot), dtype=np.complex128),
        NamedSharding(mesh, P(None, "x", None, "y")),
    )
    cap_k8 = 8 * nb_full * ns * S_sub * 16 + 16
    hlo_k8 = _run_col.lower(x32, cap_k8).compile().as_text()
    assert "s32[4]" in hlo_k8 or "c128[4,8," in hlo_k8 or "c128[8,8," in hlo_k8
    assert "s32[32]" not in hlo_k8

    # (d) Verify w_isdf passes residents = f_est if return_host_spill else (qm_est + f_est)
    #     to choose_chi_subtile_2d (matching stage_inventory.chi0_route!).
    import inspect
    from gw import chi0_kernels, cohsex_sigma, stage_inventory, w_isdf
    from gw.mpa import sigma as mpa_sigma

    src_wisdf = inspect.getsource(w_isdf._run_minimax_chi)
    assert "residents_est = f_est if bool(return_host_spill) else (qm_est + f_est)" in src_wisdf
    # Verify r_est clamping in canonical chi0 + unified sigma SubTile2D planners
    from gw import ppm_tau_kernel
    assert "min(int(r_est), int(est_sm))" in inspect.getsource(chi0_kernels.choose_chi_subtile_2d)
    assert "r_est = min(int(r_est), int(est_sm))" in inspect.getsource(ppm_tau_kernel.choose_sigma_subtile_plan)
    assert "choose_sigma_subtile_plan(" in inspect.getsource(cohsex_sigma)
    assert "r_est = min(int(r_est), int(s_mu))" in inspect.getsource(stage_inventory.sigma_subtile_2d_route)

    # (e) Shared face_pole_k_slabs planner/runtime exact agreement!
    assert face_pole_k_slabs(470, 10e9, 0.3e9, 0.25e9, gate_1x1=0.2e9) == 470
    assert face_pole_k_slabs(1, 10e9, 0.3e9, 0.25e9, gate_1x1=0.2e9) is None
    assert face_pole_k_slabs(100, 20e9, 5e9, 15e9, gate_1x1=12e9) == 3  # ceil(20 / (12-5)) = 3
    assert face_pole_k_slabs(100, 4e9, 5e9, 15e9, gate_1x1=12e9) is None


# ===========================================================================
# 7. P1-C9 & C12: qsgw_head k_block scan parity & w_dyson room-aware scaling
# ===========================================================================


def test_w31_8_c9_c12_head_wing_kblock_parity_and_dyson_room_scaling(monkeypatch):
    from common.collectives import device_put_process_local
    from gw import qsgw_head, w_dyson
    from lxkit import memory

    # (a) head_wing_k_block caps (tc, tb, tc2, tb2) <= TILE_BYTES on Fe 20^3 & MoS2 8x8!
    kb_fe = qsgw_head.head_wing_k_block(nk=8000, nbx=200, nby=200, freq_block=2, n_vertex=3)
    assert 1 <= kb_fe < 100
    assert 4 * 2 * 3 * 16 * kb_fe * 200 * 200 <= (1 << 30)
    kb_mos2 = qsgw_head.head_wing_k_block(nk=9, nbx=5000, nby=5000, freq_block=2, n_vertex=3)
    assert kb_mos2 == 1

    # (b) Real P=4 _head_wing_kernel_face parity (< 1e-13) between unchunked (k_block=nk=7)
    #     and chunked (k_block=3 non-divisible AND k_block=1) across BOTH dual_rect+classes+anti
    #     AND non-shared Y/Z!
    mesh = _mesh4((2, 2))
    nk, nb_log, ns, mu_tot, n_omega = 7, 4, 1, 8, 3
    n_class = 3
    rng = np.random.default_rng(31807)
    v_np = (rng.normal(size=(3, nk, nb_log, nb_log)) + 1j * rng.normal(size=(3, nk, nb_log, nb_log))) * 0.2
    v_rev_np = (rng.normal(size=(3, nk, nb_log, nb_log)) + 1j * rng.normal(size=(3, nk, nb_log, nb_log))) * 0.2
    bra_nmu_np = rng.normal(size=(nk, nb_log, ns, mu_tot)) + 1j * rng.normal(size=(nk, nb_log, ns, mu_tot))
    ket_nmu_np = rng.normal(size=(nk, nb_log, ns, mu_tot)) + 1j * rng.normal(size=(nk, nb_log, ns, mu_tot))
    bra_mun_np = np.transpose(bra_nmu_np, (0, 2, 3, 1)).copy()
    ket_mun_np = np.transpose(ket_nmu_np, (0, 2, 3, 1)).copy()
    en_np = np.linspace(-0.8, 1.2, nb_log)[None, :] + 0.05 * rng.normal(size=(nk, nb_log))
    occ_np = np.zeros((nk, nb_log), dtype=np.float64)
    occ_np[:, :2] = 1.0
    sw_np = np.zeros((nk, nb_log), dtype=np.float64)
    om_np = np.array([0.05, 0.35, 0.80], dtype=np.float64)
    cu_np = rng.normal(size=(n_class, nk))
    ca_np = rng.normal(size=(n_class, nk))

    sh_v = NamedSharding(mesh, P(None, None, "x", "y"))
    sh_mun = NamedSharding(mesh, P(None, None, "x", "y"))
    sh_nmu = NamedSharding(mesh, P(None, "x", None, "y"))
    rep = NamedSharding(mesh, P())
    v_d = device_put_process_local(v_np, sh_v)
    v_rev_d = device_put_process_local(v_rev_np, sh_v)
    bra_mun_d = device_put_process_local(bra_mun_np, sh_mun)
    ket_mun_d = device_put_process_local(ket_mun_np, sh_mun)
    bra_nmu_d = device_put_process_local(bra_nmu_np, sh_nmu)
    ket_nmu_d = device_put_process_local(ket_nmu_np, sh_nmu)
    en_d = device_put_process_local(en_np, rep)
    occ_d = device_put_process_local(occ_np, rep)
    sw_d = device_put_process_local(sw_np, rep)
    om_d = device_put_process_local(om_np, rep)
    cu_d = device_put_process_local(cu_np, rep)
    ca_d = device_put_process_local(ca_np, rep)
    p_i = device_put_process_local(np.float64(1.0), rep)
    p_s = device_put_process_local(np.float64(0.0), rep)
    eta = device_put_process_local(np.float64(0.05), rep)

    def _run_face_hw(kb_override: int, *, share_yz: bool, dual: bool, classes: int, anti: bool):
        qsgw_head._KERNEL_CACHE.clear()
        with patch.object(qsgw_head, "head_wing_k_block", return_value=kb_override):
            kern = qsgw_head._head_wing_kernel_face(
                mesh, nb_logical=nb_log, include_surface=False, mu_block=2,
                layout="face", classes=classes, anti=anti,
                share_yz_ring=share_yz, same_endpoints=False, dual_rect=dual,
            )
            extra = ()
            if dual:
                extra += (v_rev_d,)
            if classes:
                extra += (cu_d, ca_d)
            out = kern(
                v_d, bra_mun_d, ket_mun_d, bra_nmu_d, ket_nmu_d,
                en_d, occ_d, sw_d, om_d, p_i, p_s, eta, *extra,
            )
            return tuple(np.asarray(jax.device_get(a)) for a in out)

    try:
        for cfg in (
            dict(share_yz=True, dual=True, classes=n_class, anti=True),
            dict(share_yz=False, dual=False, classes=0, anti=False),
        ):
            ref = _run_face_hw(nk, **cfg)
            for kb_t in (3, 1):
                got = _run_face_hw(kb_t, **cfg)
                for a_got, a_ref in zip(got, ref):
                    np.testing.assert_allclose(a_got, a_ref, rtol=1e-13, atol=1e-13)
    finally:
        qsgw_head._KERNEL_CACHE.clear()

    # (c) w_dyson room-aware qb, panel_cap, and donated-LU dyson_q_chunk!
    m_256 = 256 << 20
    # Default room=None preserves exact 128 MiB / 256 MiB floor!
    assert w_dyson.dyson_a_build_q_block(8, m_256, None) == 1
    assert w_dyson.dyson_panel_cap_bytes(2 << 30, None, width=1) == (256 << 20)
    # With 40 GB room: 0.15 * 40 GB = 6 GB -> qb = 8 (full qc!), panel_cap = min(4 GB, 4 GB) = 4 GB!
    assert w_dyson.dyson_a_build_q_block(8, m_256, 40e9) == 8
    assert w_dyson.dyson_panel_cap_bytes(2 << 30, 40e9, width=1) == int(4.0e9)

    # dyson_q_chunk with donate_lu=True gives larger qc on MoS2 8x8 (budget=66.23 GB, alloc_room=33.4 GB)
    # while donate_lu=False preserves exact existing qc=1!
    qc_std = w_dyson.dyson_q_chunk(45120, 5, 16, budget=66.23e9, contexts=0.0, allocator_room=33.4e9, donate_lu=False)
    qc_don = w_dyson.dyson_q_chunk(45120, 5, 16, budget=66.23e9, contexts=0.0, allocator_room=33.4e9, donate_lu=True)
    assert qc_std == 1
    assert qc_don >= 3

    # dyson_route_prices accepts room_bytes and preserves exact default when omitted!
    _, p_def = w_dyson.dyson_route_prices(16384, 8, 16, memory.Term(), q_chunk=8, host_staged_tier=0)
    _, p_rm = w_dyson.dyson_route_prices(16384, 8, 16, memory.Term(), q_chunk=8, host_staged_tier=0, room_bytes=40e9)
    assert p_def.bytes() > 0 and p_rm.bytes() >= p_def.bytes()
