"""Wave 45 Builder W45-C unit tests: 256-1024 GPU Frontier scale, spill hardening & NVMe routing.

Covers:
1. ``_SHARED_IO_POOL`` fixed-4 decoupling + NVMe-aware ``capped_stripe_workers`` +
   separate ``_SHARED_NVME_STRIPE_POOL`` selection and teardown.
2. Rank-0-only ``lfs quota`` (zero peer fork storm) + ``_LFS_QUOTA_CACHE`` seeding from
   ``preflight_storage_dir``.
3. ``preflight_storage_dir`` multi-node NVMe verification (1 probe rank/node +
   unconditional ``agree_io_error(..., stage=f"{stage}.node_local")``).
4. ``LORRAX_DISABLE_NVME=1`` + symmetric NVMe routing in ``StreamedBank`` and ``ZStore``.
5. ``StreamedBank.read_runs`` single-agreement deadlock guard (zero ``read_start`` KV
   round, exact-shape dummy zeros into ``_unpack``, preserves retry recovery).
6. ``DiskPoleStore`` hoisted ``_agree_error`` + 1-strip async prefetch parity on
   ``read_subtile_field`` (full and partial cols) and ``read_strip_3d_for_invalid_static``.
7. ``gather_indexed_blocks`` / ``gather_indexed_blocks_to_owner`` sparse ``world > n_total``,
   huge-item chunking, ``bool`` dtype, and duplicate-``ik`` zero double-sum.
8. ``runtime.vendor_kernels`` Rank-0-only rocFFT snapshot/fold (peer node-local writer
   with exit unlink, zero Lustre mkdir) + ``RTLD_NOLOAD`` fallback on ``librocblas.so.{5,4}``.
9. ``runtime`` soft ``RLIMIT_NOFILE`` raise + ``GATE rlimit_nofile``, scaled
   ``initialization_timeout``, and site-aware ``lorrax-postinstall`` warning.
10. ``common.jax_compile_cache`` watermark KV GC, 4-guard peer warm-hit KV skip,
    order-independent rolling ``_warm_digest`` divergence detection, and Node-0
    ``sharded_ahead_writers`` + ``P >= 256`` 2-worker cap.
"""
from __future__ import annotations

import errno
import json
import os
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import runtime  # noqa: F401


def _mesh_1x1() -> Mesh:
    jax.config.update("jax_enable_x64", True)
    dev = jax.devices("cpu")[0]
    return Mesh(np.array([[dev]]), ("x", "y"))


def _mesh_2x2() -> Mesh:
    jax.config.update("jax_enable_x64", True)
    devs = jax.devices("cpu")
    if len(devs) >= 4:
        return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    return Mesh(np.array([[devs[0]]]), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. _SHARED_IO_POOL fixed-4 + NVMe capped_stripe_workers & _SHARED_NVME_STRIPE_POOL
# ---------------------------------------------------------------------------


def test_w45_shared_io_pool_fixed4_and_nvme_stripe_pool(tmp_path, monkeypatch):
    from file_io import _rank_local_scratch as rls

    lustre_dir = tmp_path / "lustre"
    nvme_dir = tmp_path / "nvme"
    lustre_dir.mkdir()
    nvme_dir.mkdir()
    mounts = (
        (os.path.realpath(str(lustre_dir)), "lustre"),
        (os.path.realpath(str(nvme_dir)), "xfs"),
    )

    with monkeypatch.context() as mp:
        mp.setattr(rls, "_world_size", lambda: 1024)
        mp.setattr(rls, "_local_ranks_per_node", lambda: 8)

        # _SHARED_IO_POOL stays fixed at 4 threads at P=1024 (no read/write lane deadlock).
        io_pool = rls._get_shared_io_pool()
        assert io_pool._max_workers == 4

        # Lustre remains strictly capped (256 // 1024 -> 1); NVMe caps to 12 // local_ranks (1 at rpn=8).
        assert rls.capped_stripe_workers(4) == 1
        assert rls.capped_stripe_workers(4, path=str(lustre_dir), mounts=mounts) == 1
        assert rls.capped_stripe_workers(4, path=str(nvme_dir), mounts=mounts) == 1
        assert rls._get_shared_stripe_pool()._max_workers == 1

        # On a 4-GPU node (rpn=4), NVMe allows 12 // 4 == 3 workers/rank and selects _SHARED_NVME_STRIPE_POOL (capped <= 2).
        mp.setattr(rls, "_local_ranks_per_node", lambda: 4)
        assert rls.capped_stripe_workers(4, path=str(nvme_dir), mounts=mounts) == 3

        base_refs = int(rls._STRIPE_POOL_REFS)
        sc_nvme = rls.RankLocalScratchFile(
            scratch_dir=str(nvme_dir), tag="w45_nvme", total_bytes=1 << 20,
            stripe_workers=4, mounts=mounts, collective_close=False, agree=False,
        )
        try:
            assert sc_nvme._stripe_workers == 3
            pool_nvme = sc_nvme.stripe_pool(op_bytes=0)
            assert pool_nvme is not None
            assert pool_nvme is rls._SHARED_NVME_STRIPE_POOL
            assert pool_nvme is not rls._SHARED_STRIPE_POOL
            assert pool_nvme._max_workers == 2
            assert int(rls._STRIPE_POOL_REFS) == base_refs + 1
        finally:
            sc_nvme.close(agree=False)
        assert int(rls._STRIPE_POOL_REFS) == base_refs

        # RankLocalScratchFile on Lustre stays capped at 1 worker (no stripe pool fan-out).
        sc_lus = rls.RankLocalScratchFile(
            scratch_dir=str(lustre_dir), tag="w45_lus", total_bytes=1 << 20,
            stripe_workers=4, mounts=mounts, collective_close=False, agree=False,
        )
        try:
            assert sc_lus._stripe_workers == 1
            assert sc_lus.stripe_pool(op_bytes=0) is None
        finally:
            sc_lus.close(agree=False)

    # Idle teardown cleans up _SHARED_NVME_STRIPE_POOL as well.
    if rls._ACTIVE_SCRATCH_COUNT == 0 and rls._STRIPE_POOL_REFS == 0 and rls._IO_POOL_REFS == 0:
        rls._release_idle_shared_executors()
        assert rls._SHARED_NVME_STRIPE_POOL is None


# ---------------------------------------------------------------------------
# 2. Rank-0-only lfs quota & _LFS_QUOTA_CACHE seeding from preflight_storage_dir
# ---------------------------------------------------------------------------


def test_w45_rank0_only_lfs_quota_and_preflight_cache_seeding(tmp_path, monkeypatch):
    from file_io import _rank_local_scratch as rls

    real_tmp = os.path.realpath(str(tmp_path))
    mounts = ((real_tmp, "lustre"),)
    mib = 1 << 20

    with rls._LFS_QUOTA_LOCK:
        saved_cache = dict(rls._LFS_QUOTA_CACHE)
        rls._LFS_QUOTA_CACHE.clear()
    try:
        fork_calls: list = []

        def _forbid_lfs(*args, **kwargs):
            fork_calls.append(args)
            raise AssertionError("peer rank must NEVER fork `lfs quota`")

        monkeypatch.setattr(rls.shutil, "which", lambda cmd: "/usr/bin/lfs" if cmd == "lfs" else None)
        monkeypatch.setattr(rls.subprocess, "run", _forbid_lfs)
        monkeypatch.setattr(rls, "_world_size", lambda: 1024)
        monkeypatch.setattr(rls, "_current_rank", lambda: 7)

        # Peer rank with empty cache: returns None without forking `lfs quota`.
        assert rls._lustre_quota_room_for_dir(str(tmp_path), mounts=mounts) is None
        assert fork_calls == []

        # preflight_storage_dir seeds _LFS_QUOTA_CACHE on peer rank from Rank 0's broadcast.
        r0_payload = [
            None,
            [],
            {
                "path": str(tmp_path),
                "free_bytes": 500 * mib,
                "quota_room": 500 * mib,
                "quota_used": 100 * mib,
                "quota_soft": 550 * mib,
                "quota_hard": 600 * mib,
                "is_shared": True,
                "warnings": [],
            },
        ]
        monkeypatch.setattr(rls, "_rank0_fs_read", lambda _anchor, *, stage, read: r0_payload)
        res = rls.preflight_storage_dir(str(tmp_path), mounts=mounts)
        assert res["free_bytes"] == 500 * mib

        # Peer rank now serves quota room straight from _LFS_QUOTA_CACHE with zero forks!
        assert rls._lustre_quota_room_for_dir(str(tmp_path), mounts=mounts) == 500 * mib
        assert fork_calls == []
    finally:
        with rls._LFS_QUOTA_LOCK:
            rls._LFS_QUOTA_CACHE.clear()
            rls._LFS_QUOTA_CACHE.update(saved_cache)


# ---------------------------------------------------------------------------
# 3. preflight_storage_dir multi-node NVMe verification
# ---------------------------------------------------------------------------


def test_w45_preflight_storage_dir_multinode_nvme_probe(tmp_path, monkeypatch):
    from common import collectives as coll
    from file_io import _rank_local_scratch as rls

    real_tmp = os.path.realpath(str(tmp_path))
    mounts = ((real_tmp, "xfs"),)

    r0_ok = [
        None,
        [],
        {
            "path": str(tmp_path),
            "free_bytes": 100 << 30,
            "quota_room": None,
            "quota_used": None,
            "quota_soft": None,
            "quota_hard": None,
            "is_shared": False,
            "warnings": [],
        },
    ]
    monkeypatch.setattr(rls, "_rank0_fs_read", lambda _anchor, *, stage, read: r0_ok)
    monkeypatch.setattr(rls, "_world_size", lambda: 16)
    for k in ("SLURM_LOCALID", "OMPI_COMM_WORLD_LOCAL_RANK", "PMI_LOCAL_RANK"):
        monkeypatch.delenv(k, raising=False)

    agreed: list[tuple[BaseException | None, str]] = []
    monkeypatch.setattr(
        coll, "agree_io_error",
        lambda err, *, path="", stage="": agreed.append((err, stage)),
    )

    # (a) Non-zero local rank skips local disk probe but STILL enters agree_io_error unconditionally.
    local_probes: list[float] = []
    orig_local = rls._preflight_storage_dir_local

    def _spy_local(*args, **kwargs):
        local_probes.append(float(kwargs.get("lfs_timeout_s", -1.0)))
        return orig_local(*args, **kwargs)

    monkeypatch.setattr(rls, "_preflight_storage_dir_local", _spy_local)
    monkeypatch.setattr(rls, "_current_rank", lambda: 9)
    monkeypatch.setenv("SLURM_LOCALID", "1")
    rls.preflight_storage_dir(str(tmp_path), stage="w45.nvme", mounts=mounts)
    assert local_probes == []
    assert agreed == [(None, "w45.nvme.node_local")]

    # (b) Local rank 0 on a remote node probes with lfs_timeout_s=0.0 and agrees error when space == 0.
    agreed.clear()
    local_probes.clear()
    monkeypatch.setattr(rls, "_current_rank", lambda: 8)
    monkeypatch.setenv("SLURM_LOCALID", "0")
    monkeypatch.setattr(rls, "statvfs_free_bytes", lambda _d: 0)
    rls.preflight_storage_dir(str(tmp_path), stage="w45.nvme", mounts=mounts)
    assert local_probes == [0.0]
    assert len(agreed) == 1
    assert agreed[0][1] == "w45.nvme.node_local"
    assert isinstance(agreed[0][0], RuntimeError) and "GATE storage_quota_full" in str(agreed[0][0])


# ---------------------------------------------------------------------------
# 4. LORRAX_DISABLE_NVME + Symmetric NVMe routing in StreamedBank and ZStore
# ---------------------------------------------------------------------------


def test_w45_disable_nvme_and_symmetric_routing_streamed_bank_and_zstore(tmp_path, monkeypatch):
    from common import collectives as coll
    from common import gpu_utils
    from common import host_spill
    from file_io import _slab_io_rank as sir
    from isdf.zstore import ZStore
    from runtime.padding import padded_axis

    nvme_dir = tmp_path / "nvme_bb"
    lustre_dir = tmp_path / "lustre_scratch"
    nvme_dir.mkdir()
    lustre_dir.mkdir()

    # 1) LORRAX_DISABLE_NVME=1 disables node_local_nvme_dir() cleanly.
    assert gpu_utils.node_local_nvme_dir(
        environ={"BBPATH": str(nvme_dir)}, fstype_fn=lambda _p: "xfs",
    ) == os.path.abspath(str(nvme_dir))
    assert gpu_utils.node_local_nvme_dir(
        environ={"BBPATH": str(nvme_dir), "LORRAX_DISABLE_NVME": "1"},
        fstype_fn=lambda _p: "xfs",
    ) is None

    mesh = _mesh_1x1()
    segs = ((2, 2, ((0, 0, 0, 0, 2, 2),)),)

    # 2) StreamedBank symmetric NVMe routing: all nodes OK -> NVMe; 1 node missing/full -> Lustre fallback.
    monkeypatch.setattr(host_spill, "_prefer_verified_local_nvme", lambda _p: str(nvme_dir))
    monkeypatch.setattr(sir, "fstype_of_path", lambda p, **_kw: "lustre" if str(lustre_dir) in str(p) else "xfs")
    monkeypatch.setattr(sir, "_free_bytes", lambda _p: 10 << 30)

    def _run_bank(peer_has_nvme: int, peer_nvme_free: int, peer_nvme_promised: int = 0):
        def _fake_gather(arr, **_kw):
            row0 = np.asarray(arr, dtype=np.int64)
            row1 = row0.copy()
            row1[4] = row0[4] + 1  # distinct node host_id
            row1[6] = peer_has_nvme
            row1[7] = peer_nvme_free
            row1[8] = peer_nvme_promised
            return np.stack([row0, row1], axis=0)

        with monkeypatch.context() as mp:
            mp.setattr(sir, "all_gather_processes", _fake_gather)
            bank = sir.StreamedBank(
                mesh, root=str(lustre_dir), label="w45_nvme", kind="file",
                n_out=2, q=2, segments=segs, tile=(2, 2),
            )
            try:
                assert bank.fits is True
                return bank.dir
            finally:
                bank.release(suppress_error=True)

    assert _run_bank(1, 10 << 30) == nvme_dir / "streamed_bank"
    assert _run_bank(0, -1) == lustre_dir / "streamed_bank"
    assert _run_bank(1, 64) == lustre_dir / "streamed_bank"  # Node 2 NVMe too small -> symmetric fallback

    # 3) ZStore(placement="disk") symmetric NVMe routing.
    def _run_zstore(peer_has_nvme: int, peer_nvme_free: int):
        def _fake_gather(arr, **_kw):
            row0 = np.asarray(arr, dtype=np.int64)
            row1 = row0.copy()
            row1[0] = peer_has_nvme
            row1[1] = peer_nvme_free
            row1[3] = row0[3] + 1  # distinct node host_id
            return np.stack([row0, row1], axis=0)

        with monkeypatch.context() as mp:
            mp.setattr(coll, "all_gather_processes", _fake_gather)
            st = ZStore(
                mesh=mesh,
                q_axis=padded_axis(1, 1, name="q"),
                mu_pad=4,
                g_axis=padded_axis(4, 4, name="g"),
                b=4,
                placement="disk",
                scratch_path=str(lustre_dir / "zstore_w45"),
                n_batch=1,
                async_write=False,
            )
            try:
                return os.path.abspath(st._zspill.scratch_dir)
            finally:
                st.close(suppress_error=True, agree=False)

    assert _run_zstore(1, 10 << 30) == os.path.abspath(str(nvme_dir))
    assert _run_zstore(0, -1) == os.path.abspath(str(lustre_dir))
    assert _run_zstore(1, 64) == os.path.abspath(str(lustre_dir))


# ---------------------------------------------------------------------------
# 5. StreamedBank.read_runs single-agreement deadlock guard & retry recovery
# ---------------------------------------------------------------------------


def test_w45_streamed_bank_read_runs_start_error_zero_deadlock_and_retry(tmp_path, monkeypatch):
    from file_io import _slab_io_rank as sir

    mesh = _mesh_1x1()
    n_out, nq = 2, 2
    segs = ((2, 2, ((0, 0, 0, 0, 2, 2),)),)
    sh = NamedSharding(mesh, P(None, None, "x", "y"))
    carry = jax.device_put(
        (np.arange(n_out * nq * 4, dtype=np.float64) + 0.5j).reshape(n_out, nq, 2, 2),
        sh,
    )

    bank = sir.StreamedBank(
        mesh, root=str(tmp_path), label="w45_read_guard", kind="file",
        n_out=n_out, q=nq, segments=segs, tile=(2, 2),
    )
    try:
        bank.put(0, carry, [(i, i) for i in range(n_out)])
        bank.commit()

        stages: list[tuple[str, str | None]] = []
        unpack_calls = 0
        orig_agree = sir.agree_io_error
        orig_unpack = sir._unpack
        orig_start = bank._start
        start_attempt = 0

        def _spy_agree(err, *, path="", stage=""):
            stages.append((stage, None if err is None else type(err).__name__))
            return orig_agree(err, path=path, stage=stage)

        def _spy_unpack(*args, **kwargs):
            nonlocal unpack_calls
            unpack_calls += 1
            return orig_unpack(*args, **kwargs)

        def _flaky_start(*args, **kwargs):
            nonlocal start_attempt
            start_attempt += 1
            if start_attempt == 1:
                raise OSError(errno.EIO, "injected-transient-start-eio")
            return orig_start(*args, **kwargs)

        monkeypatch.setattr(sir, "agree_io_error", _spy_agree)
        monkeypatch.setattr(sir, "_unpack", _spy_unpack)
        monkeypatch.setattr(bank, "_start", _flaky_start)

        out = list(bank.reader([(0, n_out)]))
        assert len(out) == 1
        np.testing.assert_array_equal(np.asarray(jax.device_get(out[0])), np.asarray(jax.device_get(carry)))
        assert bank.rereads == 1
        # _unpack executed in lockstep on BOTH the failing attempt and the retry!
        assert unpack_calls == 2
        # ZERO redundant streamed_bank.read_start KV collectives!
        assert all(st != "streamed_bank.read_start" for st, _ in stages), stages
        assert stages == [
            ("streamed_bank.read", "OSError"),
            ("streamed_bank.reread", None),
        ]
    finally:
        bank.release(suppress_error=True)


# ---------------------------------------------------------------------------
# 6. DiskPoleStore hoisted error + 1-strip async prefetch parity
# ---------------------------------------------------------------------------


def test_w45_disk_pole_store_hoisted_agree_and_1strip_prefetch_parity(tmp_path, monkeypatch):
    from common import collectives as coll
    from gw.mpa import poles as poles_mod
    from gw.mpa.poles import DiskPoleStore, make_disk_pole_scratch_path

    mesh = _mesh_2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    n_q, n_mu = 2, 16
    rng = np.random.default_rng(45006)
    om = rng.uniform(0.2, 5.0, size=(n_q, n_mu, n_mu)).astype(np.float64)
    b = (rng.standard_normal((n_q, n_mu, n_mu)) + 1j * rng.standard_normal((n_q, n_mu, n_mu))).astype(np.complex128)
    valid = (rng.uniform(0.0, 1.0, size=(n_q, n_mu, n_mu)) > 0.2)

    path = make_disk_pole_scratch_path(str(tmp_path), tag="w45_poles")
    store = DiskPoleStore(
        path, n_p=1, n_q=n_q, n_mu_pad=n_mu, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=False, has_valid=True, owned=True,
        write_strip_cap_bytes=4096, read_strip_cap_bytes=4096,
    )
    store.open_write()
    try:
        for q in range(n_q):
            store.write_1q(
                q,
                coll.device_put_process_local(om[q : q + 1], sh3),
                coll.device_put_process_local(b[q : q + 1], sh3),
                coll.device_put_process_local(valid[q : q + 1], sh3),
                delete=True,
                overlap=True,
            )
        store.finish_writes()

        # (a) Full-column multi-strip prefetch parity + verify _read_lane submission.
        lane_submits = 0
        orig_submit = store._scratch._read_lane.submit

        def _spy_submit(*args, **kwargs):
            nonlocal lane_submits
            lane_submits += 1
            return orig_submit(*args, **kwargs)

        monkeypatch.setattr(store._scratch._read_lane, "submit", _spy_submit)
        got_full = store.read_subtile_field(None, "B", 0, store.ml, 0, store.nl, p_lo=0, p_hi=1, q_indices=(0, 1))
        np.testing.assert_array_equal(np.asarray(jax.device_get(got_full)), b[None, ...])
        assert lane_submits >= 1

        # (b) Partial-column (!full_cols) multi-strip prefetch parity (dual non-aliasing row_scratch).
        # Force streaming path by bypassing row_slab_cache (read_strip_cap_bytes=4096).
        half_c = max(1, store.nl // 2)
        monkeypatch.setattr(store, "read_strip_cap_bytes", 128)
        got_part = store.read_subtile_field(None, "B", 0, store.ml, 0, half_c, p_lo=0, p_hi=1, q_indices=(0, 1))
        got_part_np = np.asarray(jax.device_get(got_part))
        # Build expected sharded partial-column subtile across (px, py).
        px, py = store.px, store.py
        expected_part = np.empty((1, n_q, px * store.ml, py * half_c), dtype=np.complex128)
        for ix in range(px):
            for iy in range(py):
                expected_part[0, :, ix * store.ml : (ix + 1) * store.ml, iy * half_c : (iy + 1) * half_c] = (
                    b[:, ix * store.ml : (ix + 1) * store.ml, iy * store.nl : iy * store.nl + half_c]
                )
        np.testing.assert_array_equal(got_part_np, expected_part)

        # (c) Hoisted single agree_io_error after strip loop on read_subtile_field error injection!
        monkeypatch.setattr(store, "read_strip_cap_bytes", 4096)
        events: list[str] = []
        orig_agree = coll.agree_io_error
        orig_read_box = store._read_dev_box
        orig_insert_4d = poles_mod._insert_4d_strip_program
        box_calls = 0

        def _spy_agree(err, *, path="", stage=""):
            events.append(f"agree:{type(err).__name__ if err is not None else 'None'}:{stage}")
            return orig_agree(err, path=path, stage=stage)

        def _spy_insert_4d(m):
            fn = orig_insert_4d(m)

            def _wrapped(*args, **kwargs):
                events.append("insert")
                return fn(*args, **kwargs)

            return _wrapped

        def _fail_strip2(*args, **kwargs):
            nonlocal box_calls
            box_calls += 1
            if box_calls > len(store._local_devs):
                raise OSError(errno.EIO, "injected-w45-strip2")
            return orig_read_box(*args, **kwargs)

        monkeypatch.setattr(coll, "agree_io_error", _spy_agree)
        monkeypatch.setattr(poles_mod, "_insert_4d_strip_program", _spy_insert_4d)
        monkeypatch.setattr(store, "_read_dev_box", _fail_strip2)

        with pytest.raises(RuntimeError, match="injected-w45-strip2"):
            store.read_subtile_field(None, "B", 0, store.ml, 0, store.nl, p_lo=0, p_hi=1, q_indices=(0, 1))
        agree_events = [e for e in events if e.startswith("agree:")]
        assert len(agree_events) == 1, f"expected single hoisted agree_io_error, got {events}"
        assert agree_events[0].startswith("agree:OSError:disk_poles.read_subtile.B")
        assert events[-1] == agree_events[0]
        assert events.count("insert") >= 2

        # (d) Hoisted single agree_io_error on read_strip_3d_for_invalid_static!
        monkeypatch.setattr(store, "_read_dev_box", orig_read_box)
        monkeypatch.setattr(store, "read_strip_cap_bytes", 128)
        events.clear()
        om_s, b_s, v_s = store.read_strip_3d_for_invalid_static(None, 0, 0, store.ml, 0, store.nl)
        np.testing.assert_array_equal(np.asarray(jax.device_get(om_s))[0], om[0])
        np.testing.assert_array_equal(np.asarray(jax.device_get(b_s))[0], b[0])
        np.testing.assert_array_equal(np.asarray(jax.device_get(v_s))[0], valid[0])
        assert len([e for e in events if e.startswith("agree:")]) == 1

        events.clear()
        box_calls = 0
        monkeypatch.setattr(store, "_read_dev_box", _fail_strip2)
        with pytest.raises(RuntimeError, match="injected-w45-strip2"):
            store.read_strip_3d_for_invalid_static(None, 0, 0, store.ml, 0, store.nl)
        agree_3d = [e for e in events if e.startswith("agree:")]
        assert len(agree_3d) == 1
        assert agree_3d[0] == "agree:OSError:disk_poles.read_strip_invalid_static"

        monkeypatch.setattr(store, "_read_dev_box", orig_read_box)
        store.release(unlink=True)
    finally:
        store.release(unlink=True, suppress_error=True)


# ---------------------------------------------------------------------------
# 7. gather_indexed_blocks: world > n_items, huge-item chunking, bool, duplicate ik
# ---------------------------------------------------------------------------


def test_w45_gather_indexed_blocks_sparse_huge_bool_and_duplicate_ik(monkeypatch):
    from common import collectives as coll

    def _sim_multi_rank(per_rank_vals, per_rank_idx, n_total: int, *, to_owner: bool, chunk_cap: int):
        world = len(per_rank_vals)
        idx_all = np.stack([np.asarray(ix, dtype=np.int32) for ix in per_rank_idx], axis=0)
        psum_shapes: list[tuple[int, ...]] = []
        allgather_val_calls = 0

        # Collect each rank's psum contributions chunk-by-chunk by running a 2-pass mock:
        # pass 1 records each rank's contributions, pass 2 feeds the cross-rank sum back.
        contribs_by_call: list[list[np.ndarray]] = []

        def _run_all_ranks(sums_by_call: list[np.ndarray] | None):
            outputs = []
            nonlocal allgather_val_calls
            for r in range(world):
                call_i = [0]

                def _fake_ag(x, *, tiled=False, site=None):
                    nonlocal allgather_val_calls
                    arr = np.asarray(x)
                    if arr.dtype == np.int32 and arr.shape == per_rank_idx[r].shape:
                        return idx_all
                    allgather_val_calls += 1
                    raise AssertionError("sparse/huge path must NOT all_gather vals")

                def _fake_psum(contrib, _mesh):
                    ci = call_i[0]
                    call_i[0] += 1
                    c_arr = np.asarray(contrib)
                    if sums_by_call is None:
                        if ci >= len(contribs_by_call):
                            contribs_by_call.append([])
                        contribs_by_call[ci].append(c_arr.copy())
                        if r == 0:
                            psum_shapes.append(c_arr.shape)
                        return np.zeros_like(c_arr)
                    return sums_by_call[ci].copy()

                with monkeypatch.context() as mp:
                    mp.setattr(coll, "process_rank_world", lambda r=r: (r, world))
                    mp.setattr(coll, "all_gather_processes", _fake_ag)
                    mp.setattr(coll, "psum_replicate", _fake_psum)
                    mp.setattr(coll, "_process_broadcast_mesh", lambda _w: "fake_mesh")
                    mp.setattr(coll, "_owner_gather_chunk_bytes", lambda: chunk_cap)
                    mp.setattr(jax, "local_device_count", lambda: 1)
                    fn = coll.gather_indexed_blocks_to_owner if to_owner else coll.gather_indexed_blocks
                    outputs.append(fn(per_rank_vals[r], per_rank_idx[r], n_total))
            return outputs

        _run_all_ranks(None)
        summed = [np.sum(np.stack(cs, axis=0), axis=0) for cs in contribs_by_call]
        return _run_all_ranks(summed), psum_shapes, allgather_val_calls

    # (a) world=8 > n_total=3 + duplicate ik=2 on ranks 1 and 5 -> last (rank 5) wins, ZERO double-sum!
    vals_8 = [np.full((1, 2, 2), float(r + 1), dtype=np.float64) for r in range(8)]
    idx_8 = [np.array([-1], dtype=np.int32) for _ in range(8)]
    idx_8[0] = np.array([0], dtype=np.int32)
    idx_8[1] = np.array([2], dtype=np.int32)   # overwritten by rank 5
    idx_8[3] = np.array([1], dtype=np.int32)
    idx_8[5] = np.array([2], dtype=np.int32)   # last owner for ik=2

    outs, shapes, ag_vals = _sim_multi_rank(vals_8, idx_8, n_total=3, to_owner=False, chunk_cap=128 << 20)
    assert ag_vals == 0
    assert len(set(shapes)) == 1  # 1 XLA compile shape!
    expected = np.stack([vals_8[0][0], vals_8[3][0], vals_8[5][0]], axis=0)
    for out_r in outs:
        np.testing.assert_array_equal(out_r, expected)

    # (b) to_owner=True + tight chunk_cap forces 2 fixed-shape chunks (c_k=2, padded last chunk); peers get None.
    outs_o, shapes_o, ag_o = _sim_multi_rank(vals_8, idx_8, n_total=3, to_owner=True, chunk_cap=64)
    assert ag_o == 0
    assert shapes_o == [(2, 2, 2), (2, 2, 2)]  # fixed chunk width => 1 XLA compile!
    np.testing.assert_array_equal(outs_o[0], expected)
    assert all(o is None for o in outs_o[1:])

    # (c) bool dtype round-trips accurately via uint8 -> bool.
    bvals = [np.array([[[True, False]]], dtype=np.bool_) if r == 2 else np.zeros((1, 1, 2), dtype=np.bool_) for r in range(4)]
    bidx = [np.array([0] if r == 2 else [-1], dtype=np.int32) for r in range(4)]
    bouts, _, _ = _sim_multi_rank(bvals, bidx, n_total=2, to_owner=False, chunk_cap=128 << 20)
    assert bouts[0].dtype == np.bool_
    np.testing.assert_array_equal(bouts[0][0], np.array([[True, False]]))
    np.testing.assert_array_equal(bouts[0][1], np.array([[False, False]]))


# ---------------------------------------------------------------------------
# 8. vendor_kernels: peer node-local rocFFT writer (no Lustre mkdir/fold) & RTLD_NOLOAD
# ---------------------------------------------------------------------------


def test_w45_vendor_kernels_peer_local_writer_no_fold_and_rtld_noload(tmp_path, monkeypatch):
    import ctypes
    from common import gpu_utils, jax_compile_cache as jcc
    from runtime import vendor_kernels as vk
    import lxkit

    shared_root = tmp_path / "lustre_cache"
    nvme_dir = tmp_path / "nvme_local"
    nvme_dir.mkdir()
    snap_dir = shared_root / "ffi-test1234"
    snap_file = snap_dir / "rocfft_kernel_cache.db"

    fake_leg = SimpleNamespace(
        key="ROCM",
        runtime_kernel_stores=(("ROCFFT_RTC_CACHE_PATH", "ROCFFT_RTC_SYS_CACHE_PATH", "rocfft"),),
    )
    monkeypatch.setattr(vk, "_STORES", [])
    monkeypatch.setattr(vk, "_process_leg", lambda: fake_leg)
    monkeypatch.setattr(lxkit, "user_cache_dir", lambda _name: shared_root)
    monkeypatch.setattr(jcc, "native_cache_tag", lambda: "ffi-test1234")
    monkeypatch.setattr(gpu_utils, "node_local_nvme_dir", lambda **_kw: str(nvme_dir))
    monkeypatch.delenv("ROCFFT_RTC_CACHE_PATH", raising=False)
    monkeypatch.delenv("ROCFFT_RTC_SYS_CACHE_PATH", raising=False)

    # Peer rank (proc_idx=3) with NO shared_root yet: must NOT mkdir shared_root, must set node-local writer!
    armed = vk.arm_runtime_kernel_stores(proc_idx=3, say=lambda _s: None)
    assert len(armed) == 1
    assert not shared_root.exists(), "peer rank must NEVER mkdir on shared Lustre cache root"
    assert "ROCFFT_RTC_SYS_CACHE_PATH" not in os.environ
    writer_path = Path(os.environ["ROCFFT_RTC_CACHE_PATH"])
    assert str(nvme_dir) in str(writer_path)

    # Peer exit unlinks writer + sidecars and NEVER calls fold_into_snapshot!
    writer_path.write_bytes(b"SQLITE_PEER")
    Path(f"{writer_path}-wal").write_bytes(b"WAL")
    monkeypatch.setattr(vk, "fold_into_snapshot", lambda *_a, **_kw: pytest.fail("peer must NEVER fold"))
    vk._fold_at_exit(lambda _s: None)
    assert not writer_path.exists()
    assert not Path(f"{writer_path}-wal").exists()
    assert armed[0]["folded"] == 0

    # When snapshot exists, peer sets reader_env=snapshot too.
    snap_dir.mkdir(parents=True)
    snap_file.write_bytes(b"SNAP")
    monkeypatch.setattr(vk, "_STORES", [])
    monkeypatch.delenv("ROCFFT_RTC_CACHE_PATH", raising=False)
    monkeypatch.delenv("ROCFFT_RTC_SYS_CACHE_PATH", raising=False)
    vk.arm_runtime_kernel_stores(proc_idx=5, say=lambda _s: None)
    assert os.environ["ROCFFT_RTC_SYS_CACHE_PATH"] == str(snap_file)

    # _resolve_rocblas_lib falls back to RTLD_NOLOAD on librocblas.so.{5,4} only when missing from ffi lib.
    if hasattr(os, "RTLD_NOLOAD"):
        seen_calls: list[tuple[str, int]] = []
        fake_rb = SimpleNamespace(rocblas_create_handle=object())

        def _fake_cdll(name, mode=0):
            seen_calls.append((name, mode))
            if name == "librocblas.so.4":
                return fake_rb
            raise OSError("not mapped")

        monkeypatch.setattr(ctypes, "CDLL", _fake_cdll)
        got = vk._resolve_rocblas_lib(SimpleNamespace())
        assert got is fake_rb
        assert [c[0] for c in seen_calls] == ["librocblas.so.5", "librocblas.so.4"]
        assert all((c[1] & os.RTLD_NOLOAD) != 0 for c in seen_calls)


# ---------------------------------------------------------------------------
# 9. runtime: RLIMIT_NOFILE gate, dist init timeout, site-aware postinstall warning
# ---------------------------------------------------------------------------


def test_w45_runtime_rlimit_nofile_dist_timeout_and_site_aware_postinstall(monkeypatch):
    import resource
    import shutil

    # 1) _ensure_rlimit_nofile: raises soft up to min(hard, max(soft, 65536)), refuses at P >= 256 if < P + 512.
    set_calls: list[tuple[int, int]] = []
    monkeypatch.setattr(resource, "getrlimit", lambda _k: (1024, 131072))
    monkeypatch.setattr(resource, "setrlimit", lambda _k, pair: set_calls.append(pair))
    res = runtime._ensure_rlimit_nofile(proc_count=1024, proc_id=0)
    assert res == (65536, 131072)
    assert set_calls == [(65536, 131072)]

    # Hard cap 1024 at P=1024 (< 1536) -> fail closed with GATE rlimit_nofile!
    monkeypatch.setattr(resource, "getrlimit", lambda _k: (1024, 1024))
    with pytest.raises(RuntimeError, match="GATE rlimit_nofile"):
        runtime._ensure_rlimit_nofile(proc_count=1024, proc_id=0)

    # Hard cap 256 at P=4 (< 516) -> warns on rank 0, silent on peer, does NOT raise!
    warns: list[str] = []
    monkeypatch.setattr(resource, "getrlimit", lambda _k: (256, 256))
    runtime._ensure_rlimit_nofile(proc_count=4, proc_id=0, warn_fn=warns.append)
    assert len(warns) == 1 and "GATE rlimit_nofile" in warns[0]
    warns.clear()
    runtime._ensure_rlimit_nofile(proc_count=4, proc_id=1, warn_fn=warns.append)
    assert warns == []

    # 2) Scaled initialization_timeout + LORRAX_DIST_INIT_TIMEOUT_S override.
    monkeypatch.delenv("LORRAX_DIST_INIT_TIMEOUT_S", raising=False)
    assert runtime._resolve_dist_init_timeout_s(64) == 300
    assert runtime._resolve_dist_init_timeout_s(128) == 600
    assert runtime._resolve_dist_init_timeout_s(256) == 600
    assert runtime._resolve_dist_init_timeout_s(512) == 900
    assert runtime._resolve_dist_init_timeout_s(1024) == 900
    monkeypatch.setenv("LORRAX_DIST_INIT_TIMEOUT_S", "1200")
    assert runtime._resolve_dist_init_timeout_s(4) == 1200

    # Verify init_jax_distributed passes initialization_timeout ONLY when P > 64 or env set.
    init_calls: list[dict] = []

    def _fake_init(coordinator_address=None, num_processes=None, process_id=None,
                   local_device_ids=None, initialization_timeout=300):
        init_calls.append(dict(
            coordinator_address=coordinator_address,
            num_processes=num_processes,
            process_id=process_id,
            local_device_ids=local_device_ids,
            initialization_timeout=initialization_timeout,
        ))

    fake_jax = SimpleNamespace(
        distributed=SimpleNamespace(is_initialized=lambda: False, initialize=_fake_init),
    )
    monkeypatch.setattr(runtime, "_import_jax", lambda: fake_jax)
    monkeypatch.setattr(runtime, "_refuse_split_launch", lambda: None)
    monkeypatch.setattr(runtime, "_visible_device_count", lambda: 1)
    monkeypatch.setattr(runtime, "_resolve_coordinator_address", lambda: "node0:1234")
    monkeypatch.setattr(runtime, "_resolve_proc_id", lambda: 0)

    monkeypatch.delenv("LORRAX_DIST_INIT_TIMEOUT_S", raising=False)
    monkeypatch.setattr(runtime, "_resolve_proc_count", lambda: 512)
    runtime.init_jax_distributed()
    assert init_calls[-1]["initialization_timeout"] == 900

    # 3) Site-aware lorrax-postinstall warning.
    facts = {
        "device_kind": "AMD Instinct MI250X",
        "install_verification": {"applicable": True, "verified": False, "stamp": "/tmp/s.json"},
    }
    monkeypatch.delenv("NERSC_HOST", raising=False)
    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    lines_portable = runtime._install_verification_lines(facts, "WARNING | ")
    assert len(lines_portable) == 1
    assert "lorrax-postinstall" not in lines_portable[0]
    assert "python -m runtime.perfcheck" in lines_portable[0]

    monkeypatch.setenv("NERSC_HOST", "perlmutter")
    lines_nersc = runtime._install_verification_lines(facts, "WARNING | ")
    assert "lorrax-postinstall" in lines_nersc[0]


# ---------------------------------------------------------------------------
# 10. jax_compile_cache: watermark KV GC, 4-guard warm skip, warm_digest, Node-0 cap
# ---------------------------------------------------------------------------


def test_w45_compile_cache_watermark_gc_warm_skip_digest_and_node0_cap(monkeypatch):
    from common import jax_compile_cache as jcc
    from ffi.common.broadcast import publish_rank_record

    class _MiniKV:
        def __init__(self):
            self.data: dict[str, bytes] = {}
            self.counts: dict[str, int] = {}
            self.deleted: list[str] = []

        def key_value_set_bytes(self, k, v):
            self.data[k] = bytes(v)

        def key_value_increment(self, k, delta):
            self.counts[k] = self.counts.get(k, 0) + int(delta)
            return self.counts[k]

        def key_value_dir_get_bytes(self, pfx):
            p = pfx.rstrip("/") + "/"
            return [(k, v) for k, v in self.data.items() if k.startswith(p)]

        def blocking_key_value_get_bytes(self, k, _timeout_ms):
            if k not in self.data:
                raise TimeoutError(f"missing {k}")
            return self.data[k]

        def key_value_try_get_bytes(self, k):
            if k not in self.data:
                raise KeyError(k)
            return self.data[k]

        def key_value_delete(self, prefix):
            self.deleted.append(prefix)
            p = prefix.rstrip("/") + "/"
            for k in [k for k in self.data if k == prefix or k.startswith(p)]:
                del self.data[k]

    # 1) 4-guard peer warm-hit KV skip policy.
    monkeypatch.delenv("LORRAX_COMPILE_AGREEMENT_WARM_PUBLISH", raising=False)
    assert jcc._should_skip_peer_warm_publish(
        SimpleNamespace(proc_idx=1, n_proc=16, node_local=False, compile_agreement_timeout_s=600.0)
    ) is True
    # Node-0 sharded compile_ahead writers NEVER skip warm publish (prevents follower timeout).
    assert jcc._should_skip_peer_warm_publish(
        SimpleNamespace(
            proc_idx=2, n_proc=64, node_local=False, compile_agreement_timeout_s=600.0,
            node0_ranks=(0, 1, 2, 3, 4, 5, 6, 7),
        )
    ) is False
    assert jcc._should_skip_peer_warm_publish(
        SimpleNamespace(
            proc_idx=4, n_proc=64, node_local=False, compile_agreement_timeout_s=600.0,
            node0_ranks=(0, 1, 2, 3, 4, 5, 6, 7),
        )
    ) is True
    # Cross-node anchor (n_proc - 1) ALWAYS publishes so correlated Node-0 misses never hang.
    assert jcc._should_skip_peer_warm_publish(
        SimpleNamespace(
            proc_idx=63, n_proc=64, node_local=False, compile_agreement_timeout_s=600.0,
            node0_ranks=(0, 1, 2, 3, 4, 5, 6, 7),
        )
    ) is False
    # Out-of-order compile_ahead: occ=1 done while occ=0 still inflight (watermark=-1) -> "" (matches empty).
    st_ooo = jcc._CacheState()
    jcc._record_warm_hit_digest(st_ooo, 1, "m1", "ck:k1")
    assert jcc._warm_digest_up_to(st_ooo, -1) == ""
    assert jcc._warm_digest_up_to(jcc._CacheState(), -1) == ""
    assert jcc._should_skip_peer_warm_publish(
        SimpleNamespace(proc_idx=0, n_proc=1024, node_local=False, compile_agreement_timeout_s=600.0)
    ) is False  # Rank 0 ALWAYS publishes!
    assert jcc._should_skip_peer_warm_publish(
        SimpleNamespace(proc_idx=1, n_proc=8, node_local=False, compile_agreement_timeout_s=600.0)
    ) is False  # < 16 ranks
    assert jcc._should_skip_peer_warm_publish(
        SimpleNamespace(proc_idx=1, n_proc=64, node_local=True, compile_agreement_timeout_s=600.0)
    ) is False  # node_local
    assert jcc._should_skip_peer_warm_publish(
        SimpleNamespace(proc_idx=1, n_proc=64, node_local=False, compile_agreement_timeout_s=0.0)
    ) is False  # unbounded timeout

    monkeypatch.setenv("LORRAX_COMPILE_AGREEMENT_WARM_PUBLISH", "1")
    assert jcc._should_skip_peer_warm_publish(
        SimpleNamespace(proc_idx=1, n_proc=1024, node_local=False, compile_agreement_timeout_s=600.0)
    ) is False
    monkeypatch.setenv("LORRAX_COMPILE_AGREEMENT_WARM_PUBLISH", "0")
    assert jcc._should_skip_peer_warm_publish(
        SimpleNamespace(proc_idx=1, n_proc=4, node_local=False, compile_agreement_timeout_s=600.0)
    ) is True
    monkeypatch.delenv("LORRAX_COMPILE_AGREEMENT_WARM_PUBLISH", raising=False)

    # 2) Rolling _warm_digest is order-independent across compile_ahead threads and catches divergence.
    st_a = jcc._CacheState()
    st_b = jcc._CacheState()
    st_bad = jcc._CacheState()
    jcc._record_warm_hit_digest(st_a, 0, "m0", "ck:k0")
    jcc._record_warm_hit_digest(st_a, 1, "m1", "ck:k1")
    jcc._record_warm_hit_digest(st_b, 1, "m1", "ck:k1")
    jcc._record_warm_hit_digest(st_b, 0, "m0", "ck:k0")
    jcc._record_warm_hit_digest(st_bad, 0, "m0", "ck:k0")
    jcc._record_warm_hit_digest(st_bad, 1, "m1", "ck:DIFFERENT")
    assert st_a._warm_digest == st_b._warm_digest
    assert st_a._warm_digest != st_bad._warm_digest

    # 3) Watermark KV GC + rolling digest divergence check inside _check_cross_rank_hit_divergence.
    kv = _MiniKV()
    for occ in range(4):
        kv.key_value_set_bytes(f"lorrax/compile_agreement/v2/{occ}/rank/0", b"{}")
        kv.key_value_set_bytes(f"lorrax/compile_cache/written/v1/{occ}", b"1")

    s = jcc._STATE
    saved = (
        s.n_proc, s.proc_idx, s.enabled, s._compile_client, s.is_cache_writer,
        s.node_local, s.compile_agreement_enabled, s.sharded_ahead_writers, s.node0_ranks,
        s._receipt_seq, s._compile_sequence, set(s._inflight_occs), set(s._pending_pub_occs),
        s._last_gc_occ, dict(s._warm_digest_entries), s._warm_digest_acc, s._warm_digest,
        list(s.hit_divergence_events),
    )
    warns: list[str] = []
    try:
        s.n_proc = 2
        s.proc_idx = 0
        s.enabled = True
        s._compile_client = kv
        s.is_cache_writer = True
        s.node_local = False
        s.compile_agreement_enabled = True
        s._receipt_seq = 0
        s._compile_sequence = 4
        s._inflight_occs.clear()
        s._pending_pub_occs.clear()
        s._last_gc_occ = -1
        s._warm_digest_entries.clear()
        s._warm_digest = st_a._warm_digest
        s.hit_divergence_events.clear()

        # Peer rank 1 reports watermark=1 (occ=2 still inflight) and matching warm_digest.
        publish_rank_record(
            kv, "lorrax/compile_receipt/v1/1", 1, 2,
            json.dumps({
                "rank": 1, "compiles": 0, "hits": 2, "writer": 0, "sharded_writes": 0,
                "watermark": 1, "warm_digest": st_b._warm_digest,
            }).encode("utf-8"),
        )
        ev = jcc._check_cross_rank_hit_divergence("w45_gc1", delta_compiles=0, delta_hits=2, emit=warns.append)
        assert ev is None and warns == []
        # Receipt deleted + occ 0..1 deleted, while occ 2..3 are PRESERVED!
        assert "lorrax/compile_receipt/v1/1" in kv.deleted
        assert "lorrax/compile_agreement/v2/0/rank/0" not in kv.data
        assert "lorrax/compile_agreement/v2/1/rank/0" not in kv.data
        assert "lorrax/compile_cache/written/v1/1" not in kv.data
        assert "lorrax/compile_agreement/v2/2/rank/0" in kv.data
        assert "lorrax/compile_cache/written/v1/2" in kv.data
        assert "lorrax/compile_agreement/v2/3/rank/0" in kv.data

        # Now peer rank 1 reports watermark=3 and DIVERGENT warm_digest (with identical hit counts!).
        publish_rank_record(
            kv, "lorrax/compile_receipt/v1/2", 1, 2,
            json.dumps({
                "rank": 1, "compiles": 0, "hits": 2, "writer": 0, "sharded_writes": 0,
                "watermark": 3, "warm_digest": st_bad._warm_digest,
            }).encode("utf-8"),
        )
        ev2 = jcc._check_cross_rank_hit_divergence("w45_gc2", delta_compiles=0, delta_hits=2, emit=warns.append)
        assert ev2 is not None and ev2["warm_digest_mismatch"] is True
        assert any("warm_digest_mismatch=True" in w for w in warns)
        assert "lorrax/compile_agreement/v2/2/rank/0" not in kv.data
        assert "lorrax/compile_agreement/v2/3/rank/0" not in kv.data
        assert "lorrax/compile_cache/written/v1/3" not in kv.data

        # 4) _check_compile_record anchor fast-path: correlated Node-0 miss while cross-node anchor hit.
        kv_anc = _MiniKV()
        s.n_proc = 16
        s.proc_idx = 0
        s.node0_ranks = (0, 1, 2, 3)
        s.compile_agreement_timeout_s = 10.0
        s._compile_client = kv_anc
        for r_miss in (1, 2, 3):
            publish_rank_record(
                kv_anc, "lorrax/compile_agreement/v2/77", r_miss, 16,
                json.dumps({"rank": r_miss, "module": "m_anc", "occurrence": 77, "key": "ck:k_ok"}).encode("utf-8"),
            )
        publish_rank_record(
            kv_anc, "lorrax/compile_agreement/v2/77", 15, 16,
            json.dumps({"rank": 15, "module": "m_anc", "occurrence": 77, "key": "ck:k_ok", "hit": 1}).encode("utf-8"),
        )
        jcc._check_compile_record("m_anc", "ck:k_ok", 77)

        for r_miss in (1, 2, 3):
            publish_rank_record(
                kv_anc, "lorrax/compile_agreement/v2/78", r_miss, 16,
                json.dumps({"rank": r_miss, "module": "m_anc", "occurrence": 78, "key": "ck:k_ok"}).encode("utf-8"),
            )
        publish_rank_record(
            kv_anc, "lorrax/compile_agreement/v2/78", 15, 16,
            json.dumps({"rank": 15, "module": "m_anc", "occurrence": 78, "key": "ck:k_BAD", "hit": 1}).encode("utf-8"),
        )
        with pytest.raises(jcc.CompileAgreementError, match="rank 15: key=ck:k_BAD"):
            jcc._check_compile_record("m_anc", "ck:k_ok", 78)

        # 5) Node-0 sharded_ahead_writers cap + P >= 256 2-worker cap (4 * 2 = 8 compiles max on Node 0).
        s.n_proc = 256
        s.proc_idx = 2
        s.is_cache_writer = False
        s.sharded_ahead_writers = True
        s.node0_ranks = tuple(range(8))
        monkeypatch.setattr(runtime, "_physical_cores_in_affinity", lambda: 7)
        monkeypatch.delenv("LORRAX_SHARDED_AHEAD_WRITERS_MAX", raising=False)
        assert jcc._compile_pool_workers() == 2
        monkeypatch.setenv("LORRAX_SHARDED_AHEAD_WRITERS_MAX", "2")
        owners_2 = [
            jcc._shared_kv_writer_rank(jcc._CompileRequest(object(), "m", occ, is_ahead=True), s)
            for occ in range(4)
        ]
        assert owners_2 == [0, 1, 0, 1]
    finally:
        (
            s.n_proc, s.proc_idx, s.enabled, s._compile_client, s.is_cache_writer,
            s.node_local, s.compile_agreement_enabled, s.sharded_ahead_writers, s.node0_ranks,
            s._receipt_seq, s._compile_sequence, old_inf, old_pub,
            s._last_gc_occ, old_wd_entries, s._warm_digest_acc, s._warm_digest, old_ev,
        ) = saved
        s._inflight_occs.clear()
        s._inflight_occs.update(old_inf)
        s._pending_pub_occs.clear()
        s._pending_pub_occs.update(old_pub)
        s._warm_digest_entries.clear()
        s._warm_digest_entries.update(old_wd_entries)
        s.hit_divergence_events[:] = old_ev
