"""Wave 46-C unit tests: NVMe/Lustre spill, arm2_host HBM overshoot, quadrature gather,
q_batch width, tangential/memory-plan accuracy, and PHDF5 4096-rank hints."""
from __future__ import annotations

import os
import pickle
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


class _FakeMesh:
    def __init__(self, px: int, py: int, *, platform: str = "cpu"):
        devs = [SimpleNamespace(id=i, platform=platform) for i in range(px * py)]
        self.shape = {"x": int(px), "y": int(py)}
        self.size = int(px * py)
        self.devices = np.empty((px, py), dtype=object)
        self.local_devices = devs[:1]
        self._key = (int(px), int(py), str(platform))

    def __hash__(self) -> int:
        return hash(self._key)

    def __eq__(self, other) -> bool:
        return isinstance(other, _FakeMesh) and self._key == other._key


def _fake_mesh(px: int, py: int, *, platform: str = "cpu"):
    return _FakeMesh(px, py, platform=platform)


# ---------------------------------------------------------------------------
# 1. NVMe/Lustre spill defaults, thread cap, chunk size, coalescing, sharding
# ---------------------------------------------------------------------------


def test_w46_nvme_thread_cap_chunk_size_and_pool(tmp_path, monkeypatch):
    from file_io import _rank_local_scratch as rls
    from file_io import _slab_io_rank as sir

    assert rls._NVME_MAX_NODE_THREADS <= 16
    assert rls._NVME_MAX_NODE_THREADS == 12
    assert rls._POSIX_IO_CHUNK_BYTES >= (64 << 20)
    assert sir.PIECES_IN_FLIGHT >= 8

    # On 8-GCD Frontier node (ranks_per_node=8), NVMe stripe workers cap at 1-2/rank (8-16/node).
    nvme_path = str(tmp_path / "nvme")
    mounts = ((os.path.realpath(str(tmp_path)), "xfs"),)
    monkeypatch.setattr(rls, "_local_ranks_per_node", lambda: 8)
    w_nvme = rls.capped_stripe_workers(4, path=nvme_path, mounts=mounts)
    assert 1 <= w_nvme <= 2

    # Shared NVMe stripe pool honors capped_stripe_workers(2, path=...) instead of hardcoding 4.
    want_nvme = rls._nvme_stripe_pool_workers(path=nvme_path, mounts=mounts)
    assert want_nvme == rls.capped_stripe_workers(2, path=nvme_path, mounts=mounts)
    assert 1 <= want_nvme <= 2

    # Reset pool safely for isolated check, then restore.
    with rls._POOL_LOCK:
        old_pool = rls._SHARED_NVME_STRIPE_POOL
        old_workers = rls._SHARED_NVME_STRIPE_POOL_WORKERS
        rls._SHARED_NVME_STRIPE_POOL = None
        rls._SHARED_NVME_STRIPE_POOL_WORKERS = 0
    try:
        pool = rls._get_shared_nvme_stripe_pool(path=nvme_path, mounts=mounts)
        assert pool._max_workers == want_nvme
    finally:
        with rls._POOL_LOCK:
            created = rls._SHARED_NVME_STRIPE_POOL
            rls._SHARED_NVME_STRIPE_POOL = old_pool
            rls._SHARED_NVME_STRIPE_POOL_WORKERS = old_workers
        if created is not None and created is not old_pool:
            created.shutdown(wait=True)


def test_w46_local_nvme_store_buffered_and_no_fallocate(tmp_path, monkeypatch):
    from file_io import _rank_local_scratch as rls
    from file_io import _slab_io_rank as sir

    falloc_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(
        rls, "fallocate_fd", lambda fd, size: (falloc_calls.append((fd, size)) or True),
    )

    # (a) Local NVMe without page-cache pressure -> buffered (direct=False) AND use_fallocate=False.
    monkeypatch.setattr(rls, "_should_evict_page_cache", lambda: False)
    monkeypatch.setattr(sir, "_should_evict_page_cache", lambda: False)
    st_buf = sir._Store(tmp_path / "nvme_buf.bin", 65536, "file", shared_fs=False)
    try:
        assert st_buf.direct is False
        assert falloc_calls == []
    finally:
        st_buf.close()

    # (b) Local NVMe under pressure (direct=True) STILL skips fallocate(2) to avoid XFS/ext4 stalls.
    monkeypatch.setattr(rls, "_should_evict_page_cache", lambda: True)
    monkeypatch.setattr(sir, "_should_evict_page_cache", lambda: True)
    st_dir = sir._Store(tmp_path / "nvme_dir.bin", 65536, "file", shared_fs=False)
    try:
        assert falloc_calls == []
    finally:
        st_dir.close()

    # (c) Shared FS keeps use_fallocate=True.
    st_sh = sir._Store(tmp_path / "lustre_sh.bin", 65536, "file", shared_fs=True)
    try:
        assert len(falloc_calls) == 1
    finally:
        st_sh.close()


def test_w46_streamed_bank_record_run_coalescing_51mb(monkeypatch):
    import mmap
    from file_io import _slab_io_rank as sir

    # 8 contiguous 51.84 MB records (zno_b3 Wc/dWc_ds 8-q record size) coalesce into
    # balanced runs up to 256 MiB instead of 8 shattered 51.84 MB bursts.
    bank = object.__new__(sir.StreamedBank)
    bank.mesh = _fake_mesh(4, 4)
    bank.piece = sir.PIECE  # 64 MiB
    bank.align = mmap.PAGESIZE
    bank.shapes = ((1800, 1800),)
    bank.q = 1
    bank.n_out = 8
    rec_bytes = 1800 * 1800 * 16  # 51,840,000 B (~49.44 MiB)
    bank.records = (sir.padded(rec_bytes, mmap.PAGESIZE),)

    compiled_calls: list[tuple] = []
    monkeypatch.setattr(
        sir,
        "_compiled_program",
        lambda fn, mesh, shape, sharding, *args: (compiled_calls.append((fn.__name__, args)) or (fn.__name__, args)),
    )
    fake_carry = SimpleNamespace(shape=(8, 1, 1800, 1800), sharding=SimpleNamespace())
    outputs = [(i, i) for i in range(8)]
    pieces = bank._pieces(0, fake_carry, outputs)
    assert len(pieces) == 2, f"Expected 2 coalesced 4-record runs, got {len(pieces)}: {pieces}"
    assert [name for name, _ in compiled_calls] == ["_record_run", "_record_run"]
    assert [args[1] for _, args in compiled_calls] == [4, 4]
    assert [(row, o, a) for _, row, o, a in pieces] == [(0, 0, None), (4, 4, None)]


def test_w46_choose_scratch_dir_sharding_and_lustre_contig_write_gate(tmp_path, monkeypatch):
    from common import collectives as coll
    from common import host_spill
    from file_io import _rank_local_scratch as rls
    from file_io import _slab_io_contig as sic

    nvme_dir = tmp_path / "nvme"
    lustre_dir = tmp_path / "lustre"
    nvme_dir.mkdir()
    lustre_dir.mkdir()
    mounts = (
        (os.path.realpath(str(lustre_dir)), "lustre"),
        (os.path.realpath(str(nvme_dir)), "xfs"),
    )

    # Stable host id is 62-bit non-negative (replaces 32-bit zlib.crc32).
    hid = rls.stable_host_id("frontier0001")
    assert 0 <= hid < (1 << 62)
    assert hid == rls.stable_host_id("frontier0001")
    assert hid != rls.stable_host_id("frontier0002")

    # 2-level Lustre sharding at P >= 64 only on shared FS.
    monkeypatch.setattr(rls, "_current_rank", lambda: 130)
    sharded = rls.sharded_scratch_subdir(str(lustre_dir), world=128, mounts=mounts)
    assert sharded == os.path.join(os.path.abspath(str(lustre_dir)), "b02")
    assert rls.sharded_scratch_subdir(str(lustre_dir), world=32, mounts=mounts) == os.path.abspath(str(lustre_dir))
    assert rls.sharded_scratch_subdir(str(nvme_dir), world=4096, mounts=mounts) == os.path.abspath(str(nvme_dir))

    # choose_rank_local_scratch_dir: falls back to sharded Lustre when peer NVMe is too small.
    monkeypatch.setattr(host_spill, "_prefer_verified_local_nvme", lambda _p: str(nvme_dir))
    monkeypatch.setattr(rls, "_world_size", lambda: 128)
    monkeypatch.setattr(rls, "_current_rank", lambda: 130)

    def _gather_full(arr, **_kw):
        row0 = np.asarray(arr, dtype=np.int64)
        row1 = row0.copy()
        row1[1] = 16  # Peer node NVMe full
        row1[3] = row0[3] + 1
        return np.stack([row0, row1], axis=0)

    monkeypatch.setattr(coll, "all_gather_processes", _gather_full)
    chosen = rls.choose_rank_local_scratch_dir(
        str(lustre_dir), 1 << 20, mounts=mounts, free_bytes_fn=lambda _p: 10 << 30,
    )
    assert chosen == os.path.join(os.path.abspath(str(lustre_dir)), "b02")

    # Direct-POSIX contiguous writes disabled on shared Lustre at P >= 256, allowed < 256 & on NVMe.
    assert sic.direct_posix_contig_write_allowed(str(lustre_dir), world_size=128, mounts=mounts) is True
    assert sic.direct_posix_contig_write_allowed(str(lustre_dir), world_size=256, mounts=mounts) is False
    assert sic.direct_posix_contig_write_allowed(str(lustre_dir), world_size=4096, mounts=mounts) is False
    assert sic.direct_posix_contig_write_allowed(str(nvme_dir), world_size=4096, mounts=mounts) is True


# ---------------------------------------------------------------------------
# 2. arm2_host HBM overshoot prevention: ledger, distributed eigh, tier_pin, room
# ---------------------------------------------------------------------------


def test_w46_capacity_ledger_does_not_cancel_post_snapshot_allocations():
    from gw.tangential_recipe import CapacityLedger

    mesh = _fake_mesh(4, 4)
    meta = SimpleNamespace(nk_tot=8, nspinor=1, n_rmu=7200)
    gib = 1 << 30
    ledger = CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=14 * gib, baseline_bytes=0)
    ledger.live_stages = ()

    # Snapshot room BEFORE bank_outputs is reserved: 12 GiB free, _room_snapshot_stages = {}.
    ledger.at_phase(room_bytes=12 * gib)
    ledger.reserve("wfns", resident_bytes_per_rank=1 * gib, workspace_bytes_per_rank=0, book=False)
    # Refresh while wfns IS already live on GPU: 11 GiB free, _room_snapshot_stages = {"wfns"}.
    ledger.live_stages = ("wfns",)
    ledger.at_phase(room_bytes=11 * gib)

    # Now reserve bank_outputs (9 GiB) AFTER the snapshot!
    ledger.reserve("bank_outputs", resident_bytes_per_rank=9 * gib, workspace_bytes_per_rank=0,
                   concurrent_with=("wfns",), book=False)
    ledger.live_stages = ("wfns", "bank_outputs")

    # Remaining room beside ("wfns", "bank_outputs") MUST be 11 - 9 = 2 GiB (NOT 11 GiB!).
    assert ledger.room_bytes_per_rank(("wfns", "bank_outputs")) == 2 * gib
    # An 8 GiB Coulomb workspace MUST FAIL (total = 1 + 9 + 8 = 18 > available = 11 + 1 = 12).
    row = ledger.preview(
        resident_bytes_per_rank=0, workspace_bytes_per_rank=8 * gib,
        concurrent_with=("wfns", "bank_outputs"),
    )
    assert row["device_budget_status"] == "FAIL"
    assert row["available_device_bytes_per_rank"] == 12 * gib

    # Once refreshed after bank_outputs is live (room=2 GiB), room_bytes_per_rank is still 2 GiB.
    ledger.at_phase(room_bytes=2 * gib)
    assert ledger.room_bytes_per_rank(("wfns", "bank_outputs")) == 2 * gib


def test_w46_distributed_coulomb_never_flips_to_local_batch(monkeypatch):
    import distrib_la
    from gw import _bank_coulomb as bc
    from gw import response_bank as rb

    mesh = _fake_mesh(2, 2, platform="rocm")
    plan_calls: list[dict] = []

    def _fake_plan(op, mesh_xy, **kw):
        plan_calls.append(dict(op=op, **kw))
        be = kw.get("backend", "auto")
        if kw.get("price_only"):
            # Simulate _whole_mesh_eigh returning None (forces fallback branch!)
            return SimpleNamespace(
                backend=distrib_la.ONE_DEVICE, is_native=False,
                capacity_refusal=None, batched_route="auto",
            )
        if be == "auto" and not isinstance(kw.get("budget_bytes"), distrib_la.RoomExhausted):
            # Old buggy fallback would have flipped to local-batch here!
            return SimpleNamespace(
                backend="off", is_native=False, capacity_refusal=None,
                batched_route=distrib_la.ROUTE_BATCH_RESHARD,
            )
        return SimpleNamespace(
            backend="elpa", is_native=False, capacity_refusal=None,
            batched_route="auto",
        )

    monkeypatch.setattr(distrib_la, "plan", _fake_plan)
    monkeypatch.setattr(distrib_la, "checked_program", lambda fn, **_kw: fn)
    monkeypatch.setattr(distrib_la, "eigh_stack_proposal", lambda *_a, **_kw: 8 << 30)
    monkeypatch.setattr(distrib_la, "analytic_op_bytes", lambda *_a, **_kw: 2 << 30)
    monkeypatch.setattr(distrib_la.Plan, "record_routing_decision", staticmethod(lambda **_kw: None))
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "rocm")
    # _bank_coulomb looks the name up on gw.response_bank once that module is loaded.
    monkeypatch.setattr(rb, "NamedSharding", lambda m, p: SimpleNamespace(mesh=m, spec=p))

    bc._coulomb_algebra_cached.cache_clear()
    try:
        kern = bc._coulomb_algebra_cached(mesh, 7200, 7200, "distributed", 12 << 30, 8)
        assert kern.dense_layout == "distributed"
        assert getattr(kern.eigh_plan, "batched_route", None) != distrib_la.ROUTE_BATCH_RESHARD
        assert kern.eigh_plan.backend == "elpa"
    finally:
        bc._coulomb_algebra_cached.cache_clear()


def test_w46_local_coulomb_program_charges_local_eigh_workspace(monkeypatch):
    import distrib_la
    from gw import _bank_coulomb as bc

    mesh = _fake_mesh(2, 2, platform="gpu")
    prog = bc._LocalCoulombProgram(SimpleNamespace(lower=lambda *_a, **_kw: None), None, "local")
    monkeypatch.setattr(distrib_la, "local_eigh_workspace", lambda _m, share, n, dt, batched=False: int(share) * 123_456_789)

    floor_b = bc._coulomb_local_floor_bytes(prog, batch=8, n=1024, dtype=np.complex128, mesh_xy=mesh)
    mat_b = 1024 * 1024 * 16
    face_b = mat_b // 4
    expected_without_ws = 2 * 8 * face_b + 2 * 2 * mat_b
    assert floor_b == expected_without_ws + 2 * 123_456_789


def test_w46_tier_pin_host_forces_host_residence_and_root_holder_refreshes_room(monkeypatch):
    from common import gpu_utils
    from common.stage_plan import StagePlan
    from gw import _bank_coulomb as bc
    from gw import _bank_quadrature as bq

    monkeypatch.delenv("LORRAX_DISK_Q_SPILL", raising=False)
    monkeypatch.setenv("LORRAX_TIER_PIN", "host")
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda: 64 << 30)

    segs = ((2, 2, ((0, 0, 0, 0, 2, 2),)),)
    # Even when group_size == n_samples (fits GPU), LORRAX_TIER_PIN=host MUST route to "host"!
    res, rec = bq.response_bank_residence(
        SimpleNamespace(), segments=segs, n_samples=4, carry_per_sample=1 << 20, group_size=4,
    )
    assert res == "host"
    assert "LORRAX_TIER_PIN=host" in rec["reason"]

    # Explicit LORRAX_DISK_Q_SPILL=1 takes priority over LORRAX_TIER_PIN=host.
    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "1")
    res_d, _ = bq.response_bank_residence(
        SimpleNamespace(), segments=segs, n_samples=4, carry_per_sample=1 << 20, group_size=4,
    )
    assert res_d == "file"

    # _CoulombRootHolder.ensure_for_dyson propagates refreshed post-chi0 room_bytes into StagePlan.
    seen_plans: list[StagePlan] = []

    def _capture_batch(*_a, **kw):
        seen_plans.append(kw["stage_plan"])
        fake_staged = SimpleNamespace(is_resident=False, is_deleted=lambda: False)
        return fake_staged, None, [4]

    monkeypatch.setattr("gw.v_source.is_v_source", lambda _x: True)
    pre_chi0_plan = StagePlan(
        stage="response_bank.sample_bank",
        budget_bytes=14 << 30,
        entry_room_bytes=12 << 30,
        bucketed_room_bytes=12 << 30,
        host_budget_bytes=0,
    )
    holder = bc._CoulombRootHolder(
        meta=SimpleNamespace(mu_basis=SimpleNamespace(n_packed=4, n_logical=4)),
        config=None,
        bank_io={"coulomb": {"operator": None, "path": None}},
        mesh_xy=_fake_mesh(2, 2),
        n_q=4,
        n=4,
        dyson=SimpleNamespace(pair=lambda _k: None),
        dyson_is_local=False,
        stage_plan=pre_chi0_plan,
        coulomb_batch_fn=_capture_batch,
        spill_cache_fn=lambda *, keep_sqrt=False: None,
        predict_staged_fn=lambda *_a, **_kw: False,
    )
    holder.ensure_for_dyson(room_bytes=4_420_000_000)
    assert len(seen_plans) == 1
    assert seen_plans[0].entry_room_bytes == 4_420_000_000
    assert seen_plans[0].entry_room_bytes < pre_chi0_plan.entry_room_bytes


# ---------------------------------------------------------------------------
# 3. _bank_quadrature gather at world=4096 (bounded RPC count + exact parity)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world", [1, 4, 16, 4096])
def test_w46_bank_quadrature_gather_bounded_rpcs_and_parity(world):
    from gw import _bank_quadrature as bq

    chunk = bq._rule_gather_chunk_bytes(world)
    assert chunk >= 4096, f"world={world} collapsed chunk_bytes to {chunk} B!"

    # Build sparse active payloads (typical n_trees=4 << world=4096) with 64 KiB payload each.
    n_active = min(world, 4)
    active_ranks = list(range(n_active))
    local_tables = {}
    for r in range(world):
        if r in active_ranks:
            local_tables[r] = {(r, 0): {"data": bytes([r % 251]) * 16384}}
        else:
            local_tables[r] = {}

    rpc_count = 0

    def _sim_all_gather(arr):
        nonlocal rpc_count
        rpc_count += 1
        arr_np = np.asarray(arr)
        # Replicate synthetic multi-rank view: rank 0's payload + empty peers, plus all active ranks
        if arr_np.ndim == 0 or (arr_np.ndim == 1 and arr_np.size == 1 and arr_np.dtype in (np.int32, np.int64)):
            return np.asarray([len(pickle.dumps(local_tables[r], protocol=pickle.HIGHEST_PROTOCOL)) if local_tables[r] else 0
                               for r in range(world)], dtype=np.int32)
        # Chunked gather simulation: extract offsets by tracking chunk length
        c_len = int(arr_np.size)
        out = np.zeros((world, c_len), dtype=np.uint8)
        for r in active_ranks:
            raw = pickle.dumps(local_tables[r], protocol=pickle.HIGHEST_PROTOCOL)
            pos = (rpc_count - 2) * c_len
            seg = raw[pos : pos + c_len]
            out[r, : len(seg)] = np.frombuffer(seg, dtype=np.uint8)
        return out

    bcast_count = 0

    def _sim_broadcast(arr, src_rank=0, **_kw):
        nonlocal bcast_count
        bcast_count += 1
        raw = pickle.dumps(local_tables[int(src_rank)], protocol=pickle.HIGHEST_PROTOCOL)
        return np.frombuffer(raw, dtype=np.uint8).copy()

    shards = bq._gather_rule_shards(
        local_tables[0],
        rank=0,
        world=world,
        all_gather_fn=_sim_all_gather,
        broadcast_fn=_sim_broadcast,
    )
    merged = {}
    for sh in shards:
        if isinstance(sh, dict):
            merged.update(sh)
    expected = {}
    for r in active_ranks:
        expected.update(local_tables[r])
    assert merged == expected
    if world == 4096:
        # 1 length all-gather + 4 targeted broadcasts = 5 total RPCs (NOT 33.5M!).
        assert rpc_count == 1
        assert bcast_count == n_active
    elif world > 1:
        assert rpc_count <= 8


# ---------------------------------------------------------------------------
# 4. choose_q_batch_width: zno_b3 b_q > 1 while P=4096 stays safe
# ---------------------------------------------------------------------------


def test_w46_choose_q_batch_width_zno_b3_and_p4096_guard():
    from common import stage_plan

    mesh16 = _fake_mesh(4, 4)
    mesh4096 = _fake_mesh(64, 64)

    # zno_b3: n_q=8, P=16, n=7200, room=12.8 GB -> b_q == 16 (> 1, no serial 1-GCD collapse!).
    bq_zno = stage_plan.choose_q_batch_width(8, 7200, mesh16, 12.8e9)
    assert bq_zno == 16

    # P=4096, n_q=8: must NOT inflate n_q << P!
    bq_4096 = stage_plan.choose_q_batch_width(8, 7200, mesh4096, 60e9)
    assert bq_4096 == 1

    # Monotonicity in room_bytes holds cleanly across wide sweep.
    rooms = [0.0, 2e9, 6e9, 12.8e9, 25e9, 60e9]
    widths = [stage_plan.choose_q_batch_width(32, 7200, mesh16, r) for r in rooms]
    assert widths == sorted(widths)
    assert widths[0] == 1 and widths[-1] >= 16


# ---------------------------------------------------------------------------
# 5. Memory-model accuracy: tangential_capacity + memory_plan
# ---------------------------------------------------------------------------


def test_w46_tangential_capacity_rsvd_selection_lean_model_and_gram():
    from gw import tangential_capacity as tcap

    mesh16 = _fake_mesh(4, 4)
    meta_zno = SimpleNamespace(
        n_rmu=7200, n_rmu_padded=7200, nk_tot=8, nspinor=1,
        tangential_recipe={"line_direction_cap": 450},
    )

    # Selection at packed=7200 uses rSVD subspace pricing (<< 14 GB, no false 26.91 GB face demotion!).
    sel = tcap.tangential_byte_terms(
        meta_zno, mesh_xy=mesh16, execution="local", pencil_side=880,
        parent_batch=16, sample_batch=1, phase="selection",
    )
    assert sel["resident_bytes_per_rank"] < 4.0e9, (
        f"rSVD selection overpriced at {sel['resident_bytes_per_rank'] / 1e9:.2f} GB"
    )

    # ConstructorCapacity.quote for selection queries eigh_bytes(2*ell), NOT eigh_bytes(7200).
    seen_extents: list[int] = []
    cap = tcap.ConstructorCapacity(
        meta_zno, None, mesh_xy=mesh16, ledger=None, upstream=(), execution="local",
    )
    cap.batch_width = 16
    cap.eigh_bytes = lambda ext: (seen_extents.append(int(ext)) or int(ext) * int(ext) * 16)
    _, nat_sel = cap.quote(880, phase="selection", sample_batch=1)
    assert seen_extents == [1800]  # 2 * ell where ell = max(450+32, 2*450) = 900
    assert nat_sel["eigh"] < 0.1e9

    # phase="model" with lean_checks=True & coulomb_cached=True drops 8*n^2 and skips eigh(n).
    seen_extents.clear()
    pr_lean, nat_lean = cap.quote(
        640, phase="model", sample_batch=1, lean_checks=True, coulomb_cached=True,
    )
    assert seen_extents == []
    assert nat_lean["eigh"] == 0
    assert pr_lean["terms_bytes_per_rank"]["phase_dense_temporaries"] == 16 * 4 * 7200 * 640

    pr_legacy = tcap.tangential_byte_terms(
        meta_zno, mesh_xy=mesh16, execution="local", pencil_side=640,
        parent_batch=16, sample_batch=1, phase="model",
    )
    assert pr_lean["resident_bytes_per_rank"] < 0.25 * pr_legacy["resident_bytes_per_rank"]

    # Critic-2 P1: lean_checks=False with coulomb_cached=True MUST still retain eigh(n) (AND, not OR!).
    seen_extents.clear()
    _, nat_nolean = cap.quote(
        640, phase="model", sample_batch=1, lean_checks=False, coulomb_cached=True,
    )
    assert seen_extents == [7200]
    assert nat_nolean["eigh"] > 0

    # Critic-2 P1: execution="face" rounds _selection_subspace_ell up to lcm(px, py) divisibility.
    meta_odd = SimpleNamespace(
        n_rmu=7200, n_rmu_padded=7200, nk_tot=8, nspinor=1,
        tangential_recipe={"line_direction_cap": 103},
    )
    ell_face = tcap._selection_subspace_ell(meta_odd, 7200, mesh_xy=mesh16, face_mode=True)
    assert ell_face % 4 == 0 and (2 * ell_face) % 4 == 0
    assert ell_face >= 206

    # gram_reduction calibrated to 12.5 * r^2 (down from 14 * r^2, safely above 11.7 * r^2).
    red = tcap.tangential_byte_terms(
        meta_zno, mesh_xy=mesh16, execution="local", pencil_side=1000,
        parent_batch=16, sample_batch=1, phase="reduction",
    )
    expected_dense = 16 * (int(np.ceil(12.5 * 1000 * 1000)) + 12 * 7200 * 1000)
    assert red["terms_bytes_per_rank"]["phase_dense_temporaries"] == expected_dense


def test_w46_memory_plan_coulomb_route_aligned_with_decide_route():
    from common import memory_plan as mp

    # NiO T2 (CUDA, 2x2, budget=4.5 GB, n_mu=2116, nq=64) -> local-batch.
    plan_nio = mp.build_gw_memory_plan(
        nk=64, n_parent=64, nq_irr=64, nb_sigma=64, nb_chi=256, n_mu=2116, nspinor=2,
        mesh_shape=(2, 2), budget_bytes=4.5e9, limit_bytes=5.0e9, total_bytes=6.0e9,
        backend="CUDA", ngkmax=4000, compute_mode="gn_ppm",
        sys_dim=3, fft_grid=(32, 32, 32), kgrid=(4, 4, 4), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    rt_nio = {r.op: r for r in plan_nio.routes}
    assert rt_nio["coulomb_sqrt (eigh)"].route == "local-batch"
    assert plan_nio.peak_bytes < 4.5e9

    # Large 45k CUDA deck -> distributed-face.
    plan_big = mp.build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=512, nb_chi=1920, n_mu=45120, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=66.36e9, limit_bytes=75.0e9, total_bytes=85.0e9,
        backend="CUDA", ngkmax=151000, compute_mode="gn_ppm", sys_dim=2,
        fft_grid=(128, 128, 128), kgrid=(3, 3, 1), trs_allowed=True,
        persist_w0=True, write_zeta_file=False,
    )
    rt_big = {r.op: r for r in plan_big.routes}
    assert rt_big["coulomb_sqrt (eigh)"].route == "distributed-face"


# ---------------------------------------------------------------------------
# 6. PHDF5 context.cc: ro_coll_metadata & cb_config_list="*:1" at P >= 64
# ---------------------------------------------------------------------------


def test_w46_phdf5_context_cc_p64_collective_metadata_and_cb_config_list():
    ctx_path = Path(__file__).resolve().parents[2] / "src" / "ffi" / "cpp" / "phdf5" / "context.cc"
    src = ctx_path.read_text(encoding="utf-8")

    # Source contract checks (preserving W45 literal for < 64 as well).
    assert 'if (world_size >= 64)' in src
    assert 'info_set("cb_config_list", "*:1")' in src
    assert 'env_flag("LORRAX_PHDF5_RO_COLL_METADATA", true)' in src
    assert 'env_flag("LORRAX_PHDF5_RO_COLL_METADATA", false)' in src

    gpp = shutil.which("g++")
    if gpp is None:
        return

    # Extract populate_stripe_hints + helpers and run behavioral check across (ws, nnodes).
    start = src.index("static long stripe_policy_count")
    end = src.index("//  Staging buffers")
    snippet = src[start:end]
    harness = r'''
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>

struct FakeInfo { std::map<std::string, std::string> kv; };
using MPI_Info = FakeInfo*;
static int MPI_Info_set(MPI_Info info, char* k, char* v) {
    info->kv[k] = v;
    return 0;
}
''' + "\n" + snippet + "\n" + r'''
int main() {
    // P=16, 2 nodes -> no cb_config_list
    { FakeInfo info; populate_stripe_hints(16, 0, &info, 2); if (info.kv.count("cb_config_list")) return 11; }
    // P=64, 1 node (CPU MPI) -> never collapse to 1 aggregator!
    { FakeInfo info; populate_stripe_hints(64, 0, &info, 1); if (info.kv.count("cb_config_list")) return 12; }
    // P=64, 8 nodes (Frontier, cb_nodes=64) -> "*:8" (preserves all 64 aggregators)
    { FakeInfo info; populate_stripe_hints(64, 0, &info, 8); if (info.kv["cb_config_list"] != "*:8") return 13; }
    // P=256, 32 nodes (cb_nodes=128) -> "*:4" (spreads 128 aggregators evenly)
    { FakeInfo info; populate_stripe_hints(256, 0, &info, 32); if (info.kv["cb_config_list"] != "*:4") return 14; }
    // P=4096, 512 nodes (cb_nodes=128) -> "*:1" (1 aggregator/node across 128 nodes)
    { FakeInfo info; populate_stripe_hints(4096, 0, &info, 512); if (info.kv["cb_config_list"] != "*:1") return 15; }
    // Fallback without nnodes at P=4096 -> "*:1"
    { FakeInfo info; populate_stripe_hints(4096, 0, &info); if (info.kv["cb_config_list"] != "*:1") return 16; }
    return 0;
}
'''
    with tempfile.TemporaryDirectory() as td:
        cpp_f = os.path.join(td, "probe_hints.cc")
        bin_f = os.path.join(td, "probe_hints")
        Path(cpp_f).write_text(harness, encoding="utf-8")
        res_c = subprocess.run(
            [gpp, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", cpp_f, "-o", bin_f],
            capture_output=True, text=True, check=False,
        )
        assert res_c.returncode == 0, f"g++ compile failed:\n{res_c.stderr}"
        res_r = subprocess.run([bin_f], capture_output=True, text=True, check=False)
        assert res_r.returncode == 0, f"probe_hints failed rc={res_r.returncode}"


def test_w46_slab_io_deferred_replicated_write_survives_caller_delete(tmp_path):
    """P0 regression (caught live on Frontier P=1 gw_jax): deferred replicated
    ``write_slab`` and ``write_attr`` must snapshot an owned copy of ``jax.Array``
    inputs so caller ``arr.delete()`` before ``io.close()`` never crashes
    ``SlabIO.metadata_commit`` with ``Array has been deleted``.
    """
    import h5py
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from file_io._slab_io_ffi import _FfiBackend, _publish_metadata

    devs = jax.devices()[:1]
    mesh = Mesh(np.array(devs).reshape(1, 1), ("x", "y"))
    sh = NamedSharding(mesh, P(None, None, None))
    sh1 = NamedSharding(mesh, P(None))

    arr_val = (np.arange(9 * 6 * 6, dtype=np.float64) + 1j * 0.5).reshape(9, 6, 6)
    attr_val = np.array([1.0 + 2.0j, -3.5 + 0.25j], dtype=np.complex128)
    A = jax.device_put(jnp.asarray(arr_val), sh)
    B = jax.device_put(jnp.asarray(attr_val), sh1)

    # Exercise exact _FfiBackend deferred-write & write_attr snapshotting without requiring PHDF5 C++.
    backend = object.__new__(_FfiBackend)
    backend.mode = "a"
    backend.mesh = mesh
    backend.fh = 0
    backend._geom_init()
    backend._remember_geom("W0_qmunu", (9, 6, 6), np.complex128)
    backend._phdf5_written_names = set()
    backend._deferred_slab_writes = []
    backend._deferred_slab_bytes = 0
    backend._deferred_slab_names = set()
    backend._deferred_attrs = []
    backend._deferred_ds_attrs = []

    backend.write_slab("W0_qmunu", A, offset=(0, 0, 0), valid_shape=(9, 6, 6), require_finite=True)
    backend.write_attr("whead", B)
    assert len(backend._deferred_slab_writes) == 1
    assert len(backend._deferred_attrs) == 1

    # Caller frees original JAX arrays BEFORE close/metadata commit (exact gw_output.py:1905 pattern).
    A.delete()
    B.delete()
    assert A.is_deleted() and B.is_deleted()

    h5_path = str(tmp_path / "interactions_p1.h5")
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("W0_qmunu", shape=(9, 6, 6), dtype=np.complex128)

    _publish_metadata(h5_path, backend._deferred_attrs, backend._deferred_ds_attrs, backend._deferred_slab_writes)
    with h5py.File(h5_path, "r") as f:
        np.testing.assert_allclose(f["W0_qmunu"][:], arr_val, rtol=0, atol=0)
        np.testing.assert_allclose(f["whead"][:], attr_val, rtol=0, atol=0)
