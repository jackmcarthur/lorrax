"""Round-2 Wave-4 (Lane R3) unit tests: consolidated ``model.h5`` writer & ``StreamedBank(kind='host')`` opt.

Verifies:
1. Consolidated ``model.h5`` writer (``file_io.tangential_store`` + ``file_io._slab_io_contig``):
   - Direct whole-model and multi-batch writes use ``SlabIO.open_contig_writer`` directly
     (zero PHDF5 open/close/delete-recreate cycles, zero ``SlabIO(mode='a')`` in
     ``_finalize_model`` when ``staged`` is empty, zero redundant ``_read_header_once``
     read-back, and preserves ``prestripe_new_file`` on ``mode='w'``).
   - Hash-in-flight inside ``write_4d_face(..., on_host_buffer=...)`` produces bit-for-bit
     identical SHA-256 digests to ``_hash_factor_batch`` and ``_model_digest`` with ZERO
     calls to ``_gather_k_rows_for_hash`` or ``_hash_factor_batch``.
   - Inline trailing zero-padding inside ``write_4d_face(..., zero_pad_axis3=True)`` handles
     ``extent > written`` (including ``written == 0``) with ZERO ``write_nd_sharded`` fallback
     calls and bit-exact on-disk arrays and SHA-256 digests.
   - ``_ContigMultiDatasetWriter._trailing_evict_range`` always kicks non-blocking
     ``sync_file_range_kick``, gates blocking ``evict_written_range`` behind
     ``_should_evict_page_cache()``, and flushes dirty spans via ``sync_file_range_flush``
     before multi-node ``close()``/``sync_writes()`` barriers.
2. ``StreamedBank(kind='host')`` & ``ResidentBankPayload`` packed carrier
   (``file_io._slab_io_rank`` + ``gw.tangential_screening`` + ``file_io.tangential_store``):
   - ``_Store(kind='host')`` calls ``madvise(MADV_HUGEPAGE)`` best-effort and handles narrow
     ``OSError`` cleanly.
   - ``StreamedBank(kind='host').put`` uses direct D2H (zero ``_pieces``/``_piece`` calls),
     matches exact bit-for-bit read-back and GPU digests across both single-transfer and
     bounded-strip modes, single/multi-segment, and contiguous/non-contiguous outputs.
   - ``gw.tangential_screening._bank_residence`` sets ``carrier = meta.mu_basis.n_packed``
     so symmetric crystals with ``n_packed > n_canonical`` keep ``keep_packed=True`` through
     write and read (both dense fields and line panels) with ZERO unpack/pack calls.
"""
from __future__ import annotations

import hashlib
import mmap
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import jax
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


def _make_model_env(mesh: Mesh, *, n_q: int, nmu: int, n_can: int, components: int, pole_budget: int | None = None):
    """Build minimal valid ``(meta, tables, recipe, ident)`` for ``write_tangential_model``."""
    from file_io import tangential_store as ts
    from gw.tangential_recipe import CapacityLedger
    from symmetry_maps import QirrTables

    nspinor = 4 if components == 3 else 1
    basis = SimpleNamespace(
        n_logical=nmu,
        n_canonical=n_can,
        n_packed=n_can,
        mesh_xy=mesh,
        is_identity=True,
        canonical_indices=np.arange(nmu, dtype=np.int32),
        lattice=(4, 4, 4),
        unpack_axis=lambda a, _ax: a,
    )
    meta = SimpleNamespace(
        nk_tot=n_q,
        n_rmu=nmu,
        n_rmu_padded=n_can,
        nspinor=nspinor,
        nspinor_wfnfile=2 if nspinor == 4 else 1,
        nkx=n_q,
        nky=1,
        nkz=1,
        fft_grid=(4, 4, 4),
        mu_basis=basis,
    )
    meta.tangential_capacity = CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=1 << 32)
    meta.tangential_capacity.live_stages = ()
    qirr = QirrTables(
        irr_idx_q=np.arange(n_q, dtype=np.int32),
        sym_idx_q=np.zeros(n_q, dtype=np.int32),
        q_irr_frac=np.zeros((n_q, 3), dtype=np.float64),
        sym_perm=np.arange(nmu, dtype=np.int32)[None, :],
        L_table=np.zeros((1, nmu, 3), dtype=np.int32),
        n_sym_spatial=1,
    )
    sym = SimpleNamespace(
        trs_allowed=(components == 1),
        active_symmetry_rows=np.array([0], dtype=np.int32),
        operation_typing_source="test",
        operation_rows=lambda rows: (
            np.eye(3, dtype=np.int32)[None, ...],
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1,), dtype=np.int8),
        ),
        spinor_action=lambda rows, nspinor=1: np.ones((1, 1, 1), dtype=np.complex128),
    )
    tables = dict(qirr=qirr, q_irr_full_idx=np.arange(n_q, dtype=np.int64), sym=sym)
    recipe = dict(
        recipe_version="v1",
        recipe_hash="rhash",
        gate_version="g1",
        gate_hash="ghash",
        accuracy="production",
        census=dict(trs_allowed=(components == 1)),
        operator_realization="little-group-reynolds-v1",
    )
    if pole_budget is not None:
        recipe["pole_budget"] = int(pole_budget)
    ident = {k: f"r3_{k}" for k in ts._IDENTITY_KEYS}
    return meta, tables, recipe, ident


def _reference_sha256(header: dict, factor_full: np.ndarray, poles_full: np.ndarray) -> str:
    """Compute exact ground-truth canonical row SHA-256 directly in NumPy."""
    from file_io import tangential_store as ts

    identity = {
        k: v for k, v in header.items()
        if k not in ("digest", "finalized", "batches", "direct_extent")
    }
    dig = hashlib.sha256(ts._json(identity).encode())
    nq, nmu, comp, _kmax = factor_full.shape
    for q in range(nq):
        rh = np.zeros((nmu * comp, 32), dtype=np.uint8)
        for i in range(nmu):
            for c in range(comp):
                rh[i * comp + c] = np.frombuffer(
                    hashlib.sha256(np.asarray(factor_full[q, i, c], dtype="<c16").tobytes()).digest(),
                    dtype=np.uint8,
                )
        dig.update(rh.tobytes())
        dig.update(np.asarray(poles_full[q : q + 1], dtype="<f8").tobytes())
    return dig.hexdigest()


# ---------------------------------------------------------------------------
# 1. Consolidated model.h5 writer: TX count, hash-in-flight, extent > written
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,nmu,n_can,components,k_written,extent,multi_batch",
    [
        ("whole_exact_nondiv", 19, 24, 1, 8, 8, False),
        ("whole_sc_headroom_gt", 19, 24, 1, 6, 10, False),
        ("whole_zero_written_gt", 12, 12, 1, 0, 6, False),
        ("multi_batch_gt_comp3", 10, 12, 3, 6, 10, True),
    ],
)
def test_consolidated_model_h5_writer_exact_parity_and_tx_count(
    mesh2x2, tmp_path, monkeypatch, case_name, nmu, n_can, components, k_written, extent, multi_batch,
):
    """Consolidated direct writer matches exact HDF5/SHA-256 with 0 PHDF5 opens, 0 2nd all_to_all, 0 write_nd_sharded."""
    from common.collectives import device_put_process_local
    from file_io import _slab_io_contig as contig, commit_state, slab_io, tangential_store as ts

    rng = np.random.default_rng(40301 + nmu + components * 17 + k_written * 3)
    n_q = 5
    active_k = np.asarray([min(k_written, v) for v in (4, 8, 0, 5, 3)], dtype=np.int64)
    fac_full = np.zeros((n_q, nmu, components, extent), dtype=np.complex128)
    poles_full = np.ones((n_q, extent), dtype=np.float64)
    for q, kc in enumerate(active_k):
        if kc > 0:
            fac_full[q, :, :, :kc] = (
                rng.standard_normal((nmu, components, int(kc)))
                + 1j * rng.standard_normal((nmu, components, int(kc)))
            )
            poles_full[q, :kc] = np.sort(rng.uniform(0.1, 3.0, size=int(kc)))

    # Constructor hands over width k_written (<= extent, divisible by py=2)
    fac_in_np = np.zeros((n_q, n_can, components, k_written), dtype=np.complex128)
    if k_written > 0:
        fac_in_np[:, :nmu, :, :k_written] = fac_full[:, :, :, :k_written]
    poles_in_np = poles_full[:, :k_written].copy()

    meta, tables, recipe, ident = _make_model_env(
        mesh2x2,
        n_q=n_q,
        nmu=nmu,
        n_can=n_can,
        components=components,
        pole_budget=extent if multi_batch else None,
    )
    sector = "TT" if components == 3 else None
    ordered = (components == 3)
    if extent > k_written and not multi_batch:
        # Simulate SC run holding a larger K capacity than this map's live Kmax
        meta.tangential_k_capacity = {ts._held_key({"sector": sector}): int(extent)}

    fac_dev = device_put_process_local(fac_in_np, NamedSharding(mesh2x2, P(None, "x", None, "y")))
    poles_dev = device_put_process_local(poles_in_np, NamedSharding(mesh2x2, P()))

    slab_opens: list[str] = []
    h5_opens: list[str] = []
    read_hdr_calls: list[str] = []
    prestripe_calls: list[tuple[str, dict]] = []
    gather_calls: list[int] = []
    hash_batch_calls: list[int] = []
    nd_sharded_calls: list[str] = []
    recorded_hashes: list = []

    orig_slab_init = slab_io.SlabIO.__init__
    orig_open_settled = ts.open_h5_settled
    orig_read_hdr_once = ts._read_header_once
    orig_prestripe = contig.prestripe_new_file
    orig_gather = ts._gather_k_rows_for_hash
    orig_hash_batch = ts._hash_factor_batch
    orig_nd_sharded = contig._ContigMultiDatasetWriter.write_nd_sharded
    orig_record_inflight = ts._record_inflight_batch

    def _spy_slab_init(self, path, *, mode, **kw):
        slab_opens.append(str(mode))
        return orig_slab_init(self, path, mode=mode, **kw)

    def _spy_open_settled(path, mode="r", **kw):
        h5_opens.append(str(mode))
        return orig_open_settled(path, mode, **kw)

    def _spy_read_hdr_once(path, *, stage):
        read_hdr_calls.append(stage)
        return orig_read_hdr_once(path, stage=stage)

    def _spy_prestripe(path, **kw):
        prestripe_calls.append((str(path), dict(kw)))
        return orig_prestripe(path, **kw)

    def _spy_gather(mesh):
        gather_calls.append(1)
        return orig_gather(mesh)

    def _spy_hash_batch(*a, **kw):
        hash_batch_calls.append(1)
        return orig_hash_batch(*a, **kw)

    def _spy_nd_sharded(self, name, *a, **kw):
        nd_sharded_calls.append(str(name))
        return orig_nd_sharded(self, name, *a, **kw)

    def _spy_record_inflight(*a, **kw):
        if kw.get("precomputed_row_hash") is not None:
            recorded_hashes.append(kw["precomputed_row_hash"])
        return orig_record_inflight(*a, **kw)

    monkeypatch.setattr(slab_io.SlabIO, "__init__", _spy_slab_init)
    monkeypatch.setattr(ts, "open_h5_settled", _spy_open_settled)
    monkeypatch.setattr(ts, "_read_header_once", _spy_read_hdr_once)
    monkeypatch.setattr(contig, "prestripe_new_file", _spy_prestripe)
    monkeypatch.setattr(ts, "_gather_k_rows_for_hash", _spy_gather)
    monkeypatch.setattr(ts, "_hash_factor_batch", _spy_hash_batch)
    monkeypatch.setattr(contig._ContigMultiDatasetWriter, "write_nd_sharded", _spy_nd_sharded)
    monkeypatch.setattr(ts, "_record_inflight_batch", _spy_record_inflight)

    model_path = tmp_path / f"model_{case_name}.h5"
    if multi_batch:
        ts.write_tangential_model(
            model_path, fac_dev[:2], poles_dev[:2], active_k[:2],
            q_span=(0, 2), meta=meta, tables=tables, recipe=recipe,
            receipts={"identity": ident, "batch": 0},
            ordered=ordered, sector=sector,
        )
        final_hdr = ts.write_tangential_model(
            model_path, fac_dev[2:], poles_dev[2:], active_k[2:],
            q_span=(2, n_q), meta=meta, tables=tables, recipe=recipe,
            receipts={"identity": ident, "batch": 1},
            ordered=ordered, sector=sector,
        )
    else:
        final_hdr = ts.write_tangential_model(
            model_path, fac_dev, poles_dev, active_k,
            q_span=(0, n_q), meta=meta, tables=tables, recipe=recipe,
            receipts={"identity": ident, "batch": 0},
            ordered=ordered, sector=sector,
        )

    # Transaction & fast-path invariants
    assert slab_opens == [], f"direct model.h5 writer must not open PHDF5 SlabIO; got {slab_opens}"
    assert read_hdr_calls == [], f"_finalize_model must not call _read_header_once; got {read_hdr_calls}"
    assert gather_calls == [], f"hash-in-flight must not call _gather_k_rows_for_hash; got {gather_calls}"
    assert hash_batch_calls == [], f"hash-in-flight must not call _hash_factor_batch; got {hash_batch_calls}"
    assert nd_sharded_calls == [], f"extent >= written must stay in write_4d_face, not write_nd_sharded; got {nd_sharded_calls}"
    # F2: in-flight row hashes MUST be strictly O(1) rank-local shards (< nmu * components)
    assert recorded_hashes, "expected precomputed sharded in-flight row hashes"
    px, py = int(mesh2x2.shape["x"]), int(mesh2x2.shape["y"])
    want_r_loc = ((n_can // px) + py - 1) // py
    for rh in recorded_hashes:
        assert isinstance(rh, ts._ShardedRowHash)
        assert rh.shape[1] == want_r_loc * components
        assert rh.shape[1] < nmu * components
    assert any(
        os.path.abspath(p) == os.path.abspath(str(model_path)) and int(kw.get("expected_bytes", 0)) > 0
        for p, kw in prestripe_calls
    ), f"prestripe_new_file with positive expected_bytes missing: {prestripe_calls}"
    if not multi_batch:
        # Whole-model direct write: only ONE rank-0 h5py open in tangential_store (finish())!
        assert h5_opens == ["a"], f"expected single rank-0 finish h5py open, got {h5_opens}"

    # Finalized header, on-disk datasets, commit_state, and exact SHA-256 parity
    assert final_hdr["finalized"] is True
    assert final_hdr["Kmax"] == extent
    assert all(b["name"] is None for b in final_hdr["batches"])
    expected_sha = _reference_sha256(final_hdr, fac_full, poles_full)
    assert final_hdr["digest"] == expected_sha

    # Also cross-check against _hash_factor_batch and full on-disk _model_digest
    monkeypatch.setattr(ts, "_gather_k_rows_for_hash", orig_gather)
    monkeypatch.setattr(ts, "_hash_factor_batch", orig_hash_batch)
    monkeypatch.setattr(slab_io.SlabIO, "__init__", orig_slab_init)
    rh_ref, ph_ref = ts._hash_factor_batch(
        fac_dev, poles_full, nmu=nmu, components=components, kmax=extent, mesh=mesh2x2,
    )
    assert ts._finish_inflight_digest(final_hdr, {0: (n_q, rh_ref, ph_ref)}, mesh2x2) == expected_sha
    assert ts._model_digest(model_path, final_hdr, mesh2x2, capacity=meta.tangential_capacity) == expected_sha

    validated = ts.validate_tangential_model(
        model_path, expected_identity=ident, mesh_xy=mesh2x2, capacity=meta.tangential_capacity,
    )
    assert validated["digest"] == expected_sha

    with h5py.File(model_path, "r") as f:
        assert "staging" not in f
        assert int(f[commit_state.COMMIT_STATE][0]) == 1
        assert f["factor"].chunks is None
        assert f["poles2_ry2"].chunks is None
        assert f["K"].chunks is None
        np.testing.assert_array_equal(f["factor"][:], fac_full)
        np.testing.assert_array_equal(f["poles2_ry2"][:], poles_full)
        np.testing.assert_array_equal(f["K"][:], active_k)
        assert f["final_commit"][()].decode() == expected_sha


# ---------------------------------------------------------------------------
# 2. Gate blocking sync_file_range in _ContigMultiDatasetWriter._trailing_evict_range
# ---------------------------------------------------------------------------


def test_contig_trailing_evict_gated_by_page_cache_pressure(mesh2x2, tmp_path, monkeypatch):
    """_trailing_evict_range always kicks non-blocking writeback, gates blocking evict on pressure, and flushes dirty spans on multi-node close."""
    from common import collectives
    from common.collectives import device_put_process_local
    from file_io import _slab_io_contig as contig
    from file_io.slab_io import SlabIO

    rng = np.random.default_rng(40302)
    arr_np = (rng.standard_normal((3, 8, 1, 4)) + 1j * rng.standard_normal((3, 8, 1, 4))).astype(np.complex128)
    arr_dev = device_put_process_local(arr_np, NamedSharding(mesh2x2, P(None, "x", None, "y")))

    kicks: list[tuple[int, int]] = []
    evicts: list[tuple[int, int]] = []
    flushes: list[tuple[int, int]] = []
    fsyncs: list[int] = []

    monkeypatch.setattr(contig, "sync_file_range_kick", lambda fd, off, nb: (kicks.append((off, nb)) or True))
    monkeypatch.setattr(contig, "evict_written_range", lambda fd, off, nb: evicts.append((off, nb)))
    monkeypatch.setattr(contig, "sync_file_range_flush", lambda fd, off, nb: (flushes.append((off, nb)) or True))
    orig_fsync = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (fsyncs.append(int(fd)), orig_fsync(fd))[1])

    # Pressure OFF (single-process): non-blocking kicks run, zero blocking evicts, still fsyncs on close()!
    monkeypatch.setattr(contig, "_should_evict_page_cache", lambda **kw: False)
    p_no_evict = tmp_path / "no_evict.h5"
    with SlabIO.open_contig_writer(
        p_no_evict, {"factor": (arr_np.shape, np.complex128)},
        mesh=mesh2x2, mode="w", expected_bytes=arr_np.nbytes, commit_on_close=True,
    ) as cw:
        cw.write_4d_face("factor", arr_dev, offset=(0, 0, 0, 0))
    assert len(kicks) == 3, f"expected 3 non-blocking sync_file_range_kick calls; got {kicks}"
    assert evicts == [], f"expected zero evict_written_range when pressure=False; got {evicts}"
    assert flushes == [], f"single-process close uses os.fsync directly; got {flushes}"
    assert len(fsyncs) >= 1, "close() must still fsync for durability"
    with h5py.File(p_no_evict, "r") as f:
        np.testing.assert_array_equal(f["factor"][:], arr_np)

    # Pressure OFF + simulated multi-process (process_count=2): dirty span MUST flush via
    # sync_file_range_flush BEFORE barrier/rank-0 fsync so non-rank-0 OST extents are visible!
    kicks.clear()
    evicts.clear()
    flushes.clear()
    p_multi = tmp_path / "multi_flush.h5"
    cw_m = SlabIO.open_contig_writer(
        p_multi, {"factor": (arr_np.shape, np.complex128)},
        mesh=mesh2x2, mode="w", expected_bytes=arr_np.nbytes, commit_on_close=False,
    )
    cw_m.write_4d_face("factor", arr_dev, offset=(0, 0, 0, 0))
    with monkeypatch.context() as mp:
        mp.setattr(collectives, "process_count", lambda: 2)
        cw_m.close(fsync=True, agree_errors=False, commit=False)
    assert len(kicks) == 3 and evicts == []
    assert len(flushes) == 1 and flushes[0][1] >= arr_np.nbytes, (
        f"multi-process close must sync_file_range_flush full dirty span; got {flushes}"
    )

    # Pressure ON: trailing kick + blocking eviction runs across slices and flushes at close!
    kicks.clear()
    evicts.clear()
    flushes.clear()
    monkeypatch.setattr(contig, "_should_evict_page_cache", lambda **kw: True)
    p_evict = tmp_path / "with_evict.h5"
    with SlabIO.open_contig_writer(
        p_evict, {"factor": (arr_np.shape, np.complex128)},
        mesh=mesh2x2, mode="w", expected_bytes=arr_np.nbytes, commit_on_close=True,
    ) as cw:
        cw.write_4d_face("factor", arr_dev, offset=(0, 0, 0, 0))
    assert len(kicks) == 3 and len(evicts) == 3, f"expected 3 kicks/evicts under pressure; got {len(kicks)}/{len(evicts)}"


def test_f1_bounded_page_cache_eviction_and_direct_io_floor(mesh2x2, tmp_path, monkeypatch):
    """F1: TTL=0.1s, unconditional kicks, 256 MiB dirty cap, disjoint extent flush, O_DIRECT >= 256 MiB."""
    from common import collectives
    from common.collectives import device_put_process_local
    from file_io import _rank_local_scratch as rls, _slab_io_contig as contig, _slab_io_rank as srank
    from file_io.slab_io import SlabIO

    assert rls._PAGE_CACHE_PRESSURE_TTL_S == 0.1

    # (a) RankLocalScratchFile: unconditional kick even with pressure=False, cap-triggered
    #     full-span eviction + reset, and zero orphans on False -> True transition.
    kicks: list[tuple[int, int]] = []
    evicts: list[tuple[int, int]] = []
    monkeypatch.setattr(rls, "sync_file_range_kick", lambda fd, off, nb: (kicks.append((int(off), int(nb))) or True))
    monkeypatch.setattr(rls, "evict_written_range", lambda fd, off, nb: evicts.append((int(off), int(nb))))

    with monkeypatch.context() as mp:
        mp.setattr(rls, "_should_evict_page_cache", lambda **kw: False)
        mp.setattr(rls, "_UNEVICTED_DIRTY_CAP_BYTES", 8192)
        sc = rls.RankLocalScratchFile(
            scratch_dir=str(tmp_path), tag="f1_cap", total_bytes=16384, max_stage_bytes=16384,
        )
        try:
            blk = np.ones(512, dtype=np.float64)  # 4096 B
            sc.write_sync(blk, 0)
            assert kicks == [(0, 4096)]
            assert evicts == []
            assert sc._dirty_span == (0, 4096) and sc._unevicted_bytes == 4096

            sc.write_sync(blk, 4096)
            assert kicks == [(0, 4096), (4096, 4096)]
            assert evicts == [(0, 8192)]
            assert sc._dirty_span is None and sc._unevicted_bytes == 0

            # False -> True transition must evict accumulated prior span (zero orphans)
            sc.write_sync(blk, 0)
            assert evicts == [(0, 8192)]
            mp.setattr(rls, "_should_evict_page_cache", lambda **kw: True)
            sc.write_sync(blk, 4096)
            assert evicts == [(0, 8192), (0, 4096)]
            sc.flush()
            assert evicts == [(0, 8192), (0, 4096), (4096, 4096)]
        finally:
            sc.close()

    # (b) _ContigMultiDatasetWriter: cap-triggered eviction when pressure=False +
    #     disjoint extent flushing (never spanning foreign-rank gaps) + DONTNEED >= cap.
    rng = np.random.default_rng(40310)
    arr_np = (rng.standard_normal((3, 8, 1, 4)) + 1j * rng.standard_normal((3, 8, 1, 4))).astype(np.complex128)
    arr_dev = device_put_process_local(arr_np, NamedSharding(mesh2x2, P(None, "x", None, "y")))
    c_kicks: list[tuple[int, int]] = []
    c_evicts: list[tuple[int, int]] = []
    c_flushes: list[tuple[int, int]] = []
    c_dontneeds: list[tuple[int, int]] = []

    with monkeypatch.context() as mp:
        mp.setattr(contig, "_should_evict_page_cache", lambda **kw: False)
        mp.setattr(contig, "_UNEVICTED_DIRTY_CAP_BYTES", 1024)
        mp.setattr(contig, "sync_file_range_kick", lambda fd, off, nb: (c_kicks.append((int(off), int(nb))) or True))
        mp.setattr(contig, "evict_written_range", lambda fd, off, nb: c_evicts.append((int(off), int(nb))))
        mp.setattr(contig, "sync_file_range_flush", lambda fd, off, nb: c_flushes.append((int(off), int(nb))))
        mp.setattr(contig, "_dispatch_fadvise_dontneed", lambda fd, off, nb: c_dontneeds.append((int(off), int(nb))))
        p_cap = tmp_path / "f1_contig_cap.h5"
        cw = SlabIO.open_contig_writer(
            p_cap, {"factor": (arr_np.shape, np.complex128)},
            mesh=mesh2x2, mode="w", expected_bytes=arr_np.nbytes, commit_on_close=False,
        )
        cw.write_4d_face("factor", arr_dev, offset=(0, 0, 0, 0))
        # Slices 0+1 (1024 B >= cap) already evicted mid-write; slice 2 remains until multi-node close
        mp.setattr(collectives, "process_count", lambda: 2)
        cw.close(fsync=True, agree_errors=False, commit=False)
        assert len(c_kicks) == 3
        assert len(c_evicts) == 1 and c_evicts[0][1] == 1024
        assert len(c_flushes) == 1 and c_flushes[0][1] == 512
        assert len(c_dontneeds) == 1 and c_dontneeds[0][1] == 512

    # Disjoint written extents flush individually (no whole-file [0, 50 GB) span flush!)
    c_flushes.clear()
    with monkeypatch.context() as mp:
        mp.setattr(contig, "_should_evict_page_cache", lambda **kw: False)
        mp.setattr(contig, "_UNEVICTED_DIRTY_CAP_BYTES", 256 << 20)
        mp.setattr(contig, "sync_file_range_kick", lambda fd, off, nb: True)
        mp.setattr(contig, "sync_file_range_flush", lambda fd, off, nb: c_flushes.append((int(off), int(nb))))
        p_ext = tmp_path / "f1_disjoint_ext.h5"
        cw_e = SlabIO.open_contig_writer(
            p_ext, {"factor": (arr_np.shape, np.complex128)},
            mesh=mesh2x2, mode="w", expected_bytes=arr_np.nbytes, commit_on_close=False,
        )
        try:
            cw_e._trailing_evict_range(cw_e._fd, 0, 128)
            cw_e._trailing_evict_range(cw_e._fd, 1 << 20, 128)
            cw_e._flush_trailing_eviction(flush_dirty_for_commit=True)
            assert c_flushes == [(0, 128), (1 << 20, 128)]
        finally:
            cw_e.close(fsync=False, agree_errors=False, commit=False)

    # (c) StreamedBank(kind="file") / _Store keeps direct=True for total_bytes >= 256 MiB
    #     even when _should_evict_page_cache() is False.
    seen_direct: list[tuple[int, bool]] = []
    orig_rls_init = rls.RankLocalScratchFile.__init__

    def _spy_rls_init(self, *a, **kw):
        seen_direct.append((int(kw.get("total_bytes", 0)), bool(kw.get("direct", False))))
        return orig_rls_init(self, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(srank, "_should_evict_page_cache", lambda **kw: False)
        mp.setattr(srank, "_UNEVICTED_DIRTY_CAP_BYTES", 4096)
        mp.setattr(rls.RankLocalScratchFile, "__init__", _spy_rls_init)
        st_small = srank._Store(tmp_path / "f1_small_file", 2048, "file")
        st_large = srank._Store(tmp_path / "f1_large_file", 4096, "file")
        try:
            assert seen_direct == [(2048, False), (4096, True)]
        finally:
            st_small.close()
            st_large.close()


def test_f2_sharded_inflight_hash_nondiv_bloc_and_cache_hook_cleanup(mesh2x2, monkeypatch):
    """F2: O(1) sharded hash handles b_loc % py != 0 + chunked gather, and stage hook clears _INFLIGHT_DIGEST_BATCHES."""
    from file_io import _slab_io_contig as contig, tangential_store as ts

    rng = np.random.default_rng(40311)
    n_q, nmu, n_can, comp, extent = 5, 9, 10, 3, 4  # b_loc=5, r_loc=3 (py*r_loc=6 > b_loc=5!)
    fac = (rng.standard_normal((n_q, nmu, comp, extent)) + 1j * rng.standard_normal((n_q, nmu, comp, extent))).astype(np.complex128)
    poles = np.sort(rng.uniform(0.2, 2.5, size=(n_q, extent)), axis=-1).astype(np.float64)
    hdr = {
        "n_q_irr": n_q, "n_mu_logical": nmu, "Kmax": extent, "K": [extent] * n_q,
        "factor_components": comp, "identity": {"test": "f2_nondiv_bloc"},
    }
    expected_sha = _reference_sha256(hdr, fac, poles)

    layout = contig._device_4d_band_blocks(mesh2x2, n_can)
    assert layout is not None
    b_loc, r_loc, dev_blocks = layout
    assert b_loc == 5 and r_loc == 3

    batches = {}
    for lo, hi in ((0, 2), (2, n_q)):
        rh, on_buf = ts._make_inflight_row_hasher(hi - lo, nmu, comp, extent, mesh=mesh2x2, n_can=n_can)
        assert isinstance(rh, ts._ShardedRowHash)
        assert rh.shape == (hi - lo, r_loc * comp, 32)
        assert rh.shape[1] < nmu * comp
        for ik in range(hi - lo):
            dev_bufs = []
            for _dev, _ix, _iy, _loc_b0, glob_b0, loc_take in dev_blocks:
                n_valid = max(0, min(glob_b0 + loc_take, nmu) - glob_b0)
                buf = np.ascontiguousarray(fac[lo + ik, glob_b0 : glob_b0 + n_valid], dtype=np.complex128)
                dev_bufs.append((glob_b0, n_valid, buf))
            on_buf(ik, dev_bufs)
        batches[lo] = (hi, rh, np.ascontiguousarray(poles[lo:hi], dtype="<f8"))

    # Force small multi-chunk all_gather (< 64 MiB path)
    with monkeypatch.context() as mp:
        mp.setattr(ts, "_GATHER_HASH_STRIP_BYTES", 1024)
        got_sha = ts._finish_inflight_digest(hdr, batches, mesh2x2)
    assert got_sha == expected_sha

    # Stage-boundary cache hook MUST clear _INFLIGHT_DIGEST_BATCHES while preserving
    # bounded generation-keyed _FINALIZED_DIGESTS across screening -> Sigma;
    # explicit include_finalized=True clears both.
    hooks: dict[str, object] = {}
    fake_rt = SimpleNamespace(register_stage_cache_hook=lambda name, fn: hooks.__setitem__(name, fn))
    ts._FINALIZED_DIGESTS[("f2_fake", 1, 2, 3)] = "deadbeef"
    ts._INFLIGHT_DIGEST_BATCHES["/f2/leaked_model.h5"] = {"extent": 4, "batches": {}}
    try:
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "runtime", fake_rt)
            mp.setattr(ts, "_TANGENTIAL_CACHE_HOOK_REGISTERED", False)
            ts._maybe_register_tangential_cache_hook()
        assert "file_io.tangential_store_digests_cache" in hooks
        hooks["file_io.tangential_store_digests_cache"]()
        assert ("f2_fake", 1, 2, 3) in ts._FINALIZED_DIGESTS
        assert "/f2/leaked_model.h5" not in ts._INFLIGHT_DIGEST_BATCHES
        ts._clear_tangential_digests_cache(include_finalized=True)
        assert ("f2_fake", 1, 2, 3) not in ts._FINALIZED_DIGESTS
    finally:
        ts._FINALIZED_DIGESTS.pop(("f2_fake", 1, 2, 3), None)
        ts._INFLIGHT_DIGEST_BATCHES.pop("/f2/leaked_model.h5", None)


# ---------------------------------------------------------------------------
# 3. StreamedBank(kind="host"): MADV_HUGEPAGE safety & direct D2H put parity
# ---------------------------------------------------------------------------


def test_streamed_bank_host_hugepage_and_direct_put_parity(mesh2x2, tmp_path, monkeypatch):
    """StreamedBank(kind='host') gates THP cleanly (F5), caps D2H at 128 MiB & skips unselected rows (F3)."""
    from common.collectives import device_put_process_local
    from file_io import _slab_io_contig as contig, _slab_io_rank as srank

    assert srank._HOST_DIRECT_CAP_BYTES == (128 << 20)
    assert srank._HUGEPAGE_MIN_BYTES == (64 << 20)
    assert srank._HUGEPAGE_MIN_RECORD_BYTES == (2 << 20)

    # (a) F5: _Store(kind="host") gates MADV_HUGEPAGE on >= 64 MiB total, >= 2 MiB record,
    #     and LORRAX_HOST_HUGEPAGE != 0/off/false/no, while handling narrow OSError cleanly.
    st_small = srank._Store(tmp_path / "hp_small", 1 << 20, "host")
    try:
        assert st_small.hugepage_advised is False
    finally:
        st_small.close()

    if hasattr(mmap, "MADV_HUGEPAGE"):
        with monkeypatch.context() as mp:
            mp.setattr(srank, "_HUGEPAGE_MIN_BYTES", 16384)
            mp.setattr(srank, "_HUGEPAGE_MIN_RECORD_BYTES", 4096)
            mp.delenv("LORRAX_HOST_HUGEPAGE", raising=False)

            # Small record_bytes (< record floor) must NOT advise THP even when total >= min_bytes
            st_tiny_rec = srank._Store(tmp_path / "hp_tiny_rec", 16384, "host", record_bytes=2048)
            try:
                assert st_tiny_rec.hugepage_advised is False
            finally:
                st_tiny_rec.close()

            # Qualifying total + record_bytes advises THP on Linux
            st_ok = srank._Store(tmp_path / "hp_ok", 16384, "host", record_bytes=4096)
            try:
                if sys.platform == "linux" and hasattr(st_ok.host, "madvise"):
                    assert st_ok.hugepage_advised is True
            finally:
                st_ok.close()

            # LORRAX_HOST_HUGEPAGE=0 disables THP even for qualifying sizes
            mp.setenv("LORRAX_HOST_HUGEPAGE", "0")
            st_off = srank._Store(tmp_path / "hp_off", 16384, "host", record_bytes=4096)
            try:
                assert st_off.hugepage_advised is False
            finally:
                st_off.close()
            mp.delenv("LORRAX_HOST_HUGEPAGE", raising=False)

            # Narrow OSError on madvise falls back cleanly
            calls: list[int] = []

            class _FakeMmap:
                def __init__(self, n: int):
                    self._buf = bytearray(n)
                    self.closed = False

                def __buffer__(self, flags):
                    return memoryview(self._buf)

                def madvise(self, opt: int, *_a):
                    calls.append(int(opt))
                    raise OSError("EAGAIN simulated THP failure")

                def close(self):
                    self.closed = True

            mp.setattr(srank, "_aligned", lambda n, *, populate=True: _FakeMmap(max(int(n), 4096)))
            st_err = srank._Store(tmp_path / "hp_err", 16384, "host", record_bytes=4096)
            try:
                if sys.platform == "linux":
                    assert calls == [int(mmap.MADV_HUGEPAGE)]
                assert st_err.hugepage_advised is False
                assert st_err.view is not None and len(st_err.view) == 16384
            finally:
                st_err.close()

    # (b) Direct D2H put for kind="host": never invokes _pieces(), matches exact read-back
    #     across single-segment contiguous, multi-segment non-contiguous, AND strip-chunked paths!
    rng = np.random.default_rng(40303)
    n_out, nq = 5, 3
    sh = NamedSharding(mesh2x2, P(None, None, "x", "y"))

    for label, force_small_cap in (("direct_single_d2h", None), ("direct_bounded_strips", 256)):
        # 2 segments (rectangular tiles!) + non-contiguous output order
        segs = (
            (2, 3, ((0, 0, 0, 0, 2, 3),)),
            (2, 1, ((0, 0, 0, 3, 2, 1),)),
        )
        tile = (2, 4)
        seg0_np = (rng.standard_normal((n_out, nq, 4, 6)) + 1j * rng.standard_normal((n_out, nq, 4, 6))).astype(np.complex128)
        seg1_np = (rng.standard_normal((n_out, nq, 4, 2)) + 1j * rng.standard_normal((n_out, nq, 4, 2))).astype(np.complex128)
        expected = np.zeros((n_out, nq, 4, 8), dtype=np.complex128)
        for ix in range(2):
            for iy in range(2):
                expected[:, :, ix * 2 : (ix + 1) * 2, iy * 4 : iy * 4 + 3] = seg0_np[:, :, ix * 2 : (ix + 1) * 2, iy * 3 : (iy + 1) * 3]
                expected[:, :, ix * 2 : (ix + 1) * 2, iy * 4 + 3 : iy * 4 + 4] = seg1_np[:, :, ix * 2 : (ix + 1) * 2, iy : iy + 1]

        c0 = device_put_process_local(seg0_np, sh)
        c1 = device_put_process_local(seg1_np, sh)
        order = [(2, 0), (0, 2), (4, 1), (1, 4), (3, 3)]
        expected_reordered = np.empty_like(expected)
        for r, o in order:
            expected_reordered[o] = expected[r]

        with monkeypatch.context() as mp:
            mp.setattr(
                srank.StreamedBank,
                "_pieces",
                lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("kind='host' must not call _pieces()")),
            )
            if force_small_cap is not None:
                mp.setattr(srank, "_HOST_DIRECT_CAP_BYTES", force_small_cap)
            with srank.StreamedBank(
                mesh2x2, root=tmp_path, label=label, kind="host",
                n_out=n_out, q=nq, segments=segs, tile=tile,
            ) as bank:
                assert bank.fits is True
                bank.put(0, c0, order)
                bank.put(1, c1, order)
                bank.commit()
                got_all = list(bank.reader([(0, n_out)]))[0]
                np.testing.assert_array_equal(np.asarray(jax.device_get(got_all)), expected_reordered)
                got_q = list(bank.reader([(1, 4, (1, 3))]))[0]
                np.testing.assert_array_equal(np.asarray(jax.device_get(got_q)), expected_reordered[1:4, 1:3])
                # MADV_DONTNEED slab release works cleanly on host stores
                bank.release_slab(runs=[(0, n_out)])

    # (c) F3: In the > cap strip path, unselected carry rows are skipped BEFORE device slice & D2H.
    segs_skip = ((2, 2, ((0, 0, 0, 0, 2, 2),)),)
    carry_np = (rng.standard_normal((5, nq, 4, 4)) + 1j * rng.standard_normal((5, nq, 4, 4))).astype(np.complex128)
    carry_dev = device_put_process_local(carry_np, sh)
    raw_row_bytes = 16 * nq * 2 * 2  # 1 row per local shard
    detach_calls: list[tuple[int, ...]] = []
    orig_detach = contig.detach_host_array

    def _spy_detach(arr, *a, **kw):
        detach_calls.append(tuple(int(s) for s in arr.shape))
        return orig_detach(arr, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(srank, "_HOST_DIRECT_CAP_BYTES", raw_row_bytes)
        mp.setattr(contig, "detach_host_array", _spy_detach)
        with srank.StreamedBank(
            mesh2x2, root=tmp_path, label="skip_unselected", kind="host",
            n_out=2, q=nq, segments=segs_skip, tile=(2, 2),
        ) as bank_s:
            bank_s.put(0, carry_dev, [(0, 0), (4, 1)])
            bank_s.commit()
            got_skip = list(bank_s.reader([(0, 2)]))[0]
            np.testing.assert_array_equal(np.asarray(jax.device_get(got_skip)), carry_np[[0, 4]])
    # Only 2 active carry rows x 4 local devices = 8 strip D2H calls (NOT 5 x 4 = 20!)
    assert len(detach_calls) == 2 * len(mesh2x2.local_devices), (
        f"expected unselected rows skipped before D2H; got {len(detach_calls)} detach calls"
    )


# ---------------------------------------------------------------------------
# 4. ResidentBankPayload packed carrier (n_packed > n_canonical) skips pack/unpack
# ---------------------------------------------------------------------------


def test_bank_residence_packed_carrier_and_zero_conversion_when_n_packed_gt_n_canonical(
    mesh2x2, tmp_path, monkeypatch,
):
    """_bank_residence uses n_packed carrier; n_packed > n_canonical keeps keep_packed=True with 0 unpack/pack."""
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from common.grouped_layout import build_square_grouped_shard_layout
    from file_io import tangential_store as ts
    from gw import tangential_screening as tscr
    from gw.tangential_recipe import CapacityLedger
    from gw.tangential_recipe import ROLE_CODES
    from runtime.padding import padded_mu_extent
    from symmetry_maps import QirrTables

    # Construct an orbit-packed basis where n_packed > n_canonical!
    # 11 logical centroids split into orbits of size (9, 2): on 2x2 (2 shards per axis),
    # shard 0 holds 9 centroids and shard 1 holds 2 -> n_packed = 20 while n_canonical = 12!
    groups = np.asarray([0] * 9 + [1] * 2, dtype=np.int32)
    n_logical = len(groups)
    idx_c = np.zeros((n_logical, 3), dtype=np.int32)
    idx_c[:, 0] = np.arange(n_logical)
    n_can = int(padded_mu_extent(n_logical, mesh2x2))
    layout = build_square_grouped_shard_layout(groups, (2, 2))
    basis = PackedCentroidBasis(mesh2x2, layout, idx_c, n_can, (16, 4, 4))
    assert basis.n_packed > basis.n_canonical, (basis.n_packed, basis.n_canonical)
    assert not basis.is_identity

    nq = 4
    recipe = dict(
        version="w5",
        role_codes=dict(ROLE_CODES),
        z_ry=np.asarray([0.5j, 1.0j, 0.2 + 0.3j, 1.5j], dtype=np.complex128),
        role=np.asarray(
            [ROLE_CODES["imaginary"], ROLE_CODES["imaginary"], ROLE_CODES["line"], ROLE_CODES["held_imaginary"]],
            dtype=np.int8,
        ),
        distinct_id=np.arange(4, dtype=np.int64),
        held=np.asarray([False, False, False, True], dtype=np.bool_),
        support_pair=np.zeros((4, 2), dtype=np.int64),
        fit_ids=np.arange(3, dtype=np.int64),
        held_ids=np.asarray([3], dtype=np.int64),
        imaginary_width=4,
        infinity_width=4,
        line_direction_cap=4,
        pole_budget=8,
        multiplet_relative_tolerance=1e-6,
    )
    meta = SimpleNamespace(
        nkx=nq, nky=1, nkz=1, nk_tot=nq, nspinor=1, nspinor_wfnfile=1, nspin=1,
        n_rmu=n_logical, n_rmu_padded=basis.n_packed, mu_basis=basis,
        fft_grid=(16, 4, 4), cell_volume=64.0, tangential_recipe=recipe,
    )
    ledger = CapacityLedger(meta, mesh_xy=mesh2x2, device_budget_bytes=8 << 30)
    ledger.live_stages = ()
    meta.tangential_capacity = ledger
    qirr = QirrTables(
        irr_idx_q=np.arange(nq, dtype=np.int32),
        sym_idx_q=np.zeros(nq, dtype=np.int32),
        q_irr_frac=np.zeros((nq, 3), dtype=np.float64),
        sym_perm=np.arange(n_logical, dtype=np.int32)[None, :],
        L_table=np.zeros((1, n_logical, 3), dtype=np.int32),
        n_sym_spatial=1,
    )
    sym = SimpleNamespace(
        trs_allowed=True,
        q_irr_full_idx=np.arange(nq, dtype=np.int64),
        active_symmetry_rows=np.array([0], dtype=np.int32),
        operation_typing_source="test",
        operation_rows=lambda rows: (
            np.eye(3, dtype=np.int32)[None, ...],
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1,), dtype=np.int8),
        ),
        spinor_action=lambda rows, nspinor=1: np.ones((1, 1, 1), dtype=np.complex128),
    )
    tables = dict(qirr=qirr, q_irr_full_idx=sym.q_irr_full_idx, sym=sym)
    cfg = SimpleNamespace(backend=SimpleNamespace(), debug=SimpleNamespace(write_w=False))

    # (a) _bank_residence sets carrier == basis.n_packed, and tangential_bank_payload_bytes
    #     prices the packed carrier accurately when n_packed > n_canonical.
    bytes_packed = ts.tangential_bank_payload_bytes(
        meta, recipe=recipe, ordered=False, nq=nq, mesh_xy=mesh2x2,
        line_widths={"charge": 4}, carrier=basis.n_packed,
    )
    bytes_canon = ts.tangential_bank_payload_bytes(
        meta, recipe=recipe, ordered=False, nq=nq, mesh_xy=mesh2x2,
        line_widths={"charge": 4}, carrier=basis.n_canonical,
    )
    assert bytes_packed > bytes_canon, (
        f"packed carrier ({basis.n_packed}) payload estimate must exceed canonical ({basis.n_canonical})"
    )
    with patch("gw.tangential_constructor.constructor_route", return_value=("local", {}, None, 0, ())):
        payload_dev, rec_dev = tscr._bank_residence(
            meta, cfg, mesh_xy=mesh2x2, sym=sym, root=tmp_path, label="packed_dev", photon=None,
        )
        assert payload_dev is not None and rec_dev["residence"] == "device"
        assert payload_dev.carrier == basis.n_packed
        payload_dev.release()
    with patch("gw.tangential_constructor.constructor_route", return_value=("face", {}, None, 0, ())):
        payload_face, rec_face = tscr._bank_residence(
            meta, cfg, mesh_xy=mesh2x2, sym=sym, root=tmp_path, label="packed_face", photon=None,
        )
        assert payload_face is not None and rec_face["residence"] in ("host", "rank_file")
        assert payload_face.carrier == basis.n_packed
        payload_face.release()

    # Minimal stub without n_packed falls back cleanly to n_canonical
    meta_stub = SimpleNamespace(
        tangential_capacity=SimpleNamespace(
            preview=lambda **_kw: {"available_device_bytes_per_rank": 12 << 30, "aggregate_bytes_per_rank": 1 << 20},
            reserve=lambda *_a, **_kw: None,
        ),
        tangential_recipe={},
        mu_basis=SimpleNamespace(n_canonical=64),
    )
    with patch("gw.tangential_directions.line_width_bounds", return_value=()), \
         patch("gw.tangential_constructor.constructor_route", return_value=("local", {})), \
         patch("file_io.tangential_store.tangential_bank_payload_bytes", return_value=16 << 20):
        payload_stub, _ = tscr._bank_residence(
            meta_stub, cfg, mesh_xy=mesh2x2, sym=sym, root=tmp_path, label="stub", photon=None,
        )
        assert payload_stub is not None and payload_stub.carrier == 64
        payload_stub.release()

    # (b) Full host-tier ResidentBankPayload write + read (dense Wc/dWc_ds/M1/M3 + line panels)
    #     with n_packed > n_canonical and ZERO unpack_operator/pack_operator/unpack_axis/pack_axis calls!
    ident = {k: f"packed_{k}" for k in ts._IDENTITY_KEYS}
    bank = ts.ResidentBankPayload(
        mesh2x2, carrier=basis.n_packed, label="packed_host", memory_kind="host", root=tmp_path,
    )
    try:
        header = ts.initialize_tangential_bank(
            bank, meta=meta, tables=tables, recipe=recipe, identity=ident, mesh_xy=mesh2x2,
        )
        # F4: initialize_tangential_bank passes path.carrier to line_panel_geometry
        assert header["line_panels"]["rows"]["charge"] == basis.n_packed
        rng = np.random.default_rng(40304)
        npk = basis.n_packed
        mask_2d = basis.active_mask[:, None] & basis.active_mask[None, :]
        mask_1d = basis.active_mask[:, None]

        # Seed inactive pad slots with non-zero sentinels to verify per-slice masking zeros them!
        wc_clean = ((rng.standard_normal((nq, 2, npk, npk)) + 1j * rng.standard_normal((nq, 2, npk, npk))) * mask_2d).astype(np.complex128)
        wc_dirty = np.where(mask_2d, wc_clean, 999.0 + 1j)
        dwc_np = ((rng.standard_normal((nq, 2, npk, npk)) + 1j * rng.standard_normal((nq, 2, npk, npk))) * mask_2d).astype(np.complex128)
        m1_np = ((rng.standard_normal((nq, npk, npk)) + 1j * rng.standard_normal((nq, npk, npk))) * mask_2d).astype(np.complex128)
        m3_np = ((rng.standard_normal((nq, npk, npk)) + 1j * rng.standard_normal((nq, npk, npk))) * mask_2d).astype(np.complex128)
        n_line_fields = len(header["line_panels"]["fields"])
        line_w = 4
        line_clean = (
            (rng.standard_normal((nq, n_line_fields, npk, line_w)) + 1j * rng.standard_normal((nq, n_line_fields, npk, line_w)))
            * mask_1d
        ).astype(np.complex128)
        line_dirty = np.where(mask_1d, line_clean, -777.0)

        sh4 = NamedSharding(mesh2x2, P(None, None, "x", "y"))
        sh3 = NamedSharding(mesh2x2, P(None, "x", "y"))

        def _forbid(name):
            def _boom(*_a, **_kw):
                raise AssertionError(f"unexpected {name}() when carrier == basis.n_packed")
            return _boom

        for meth in ("unpack_operator", "pack_operator", "unpack_axis", "pack_axis"):
            monkeypatch.setattr(PackedCentroidBasis, meth, _forbid(meth))
        # F4: host-tier 4D masking must fuse per k-slice inside _tier_tiles (0 full-4D _resident_mask_2d clones!)
        monkeypatch.setattr(ts, "_resident_mask_2d", _forbid("_resident_mask_2d"))

        with ts.tangential_bank_writer(
            bank, meta=meta, expected_identity=ident, mesh_xy=mesh2x2, omit_held=True,
        ) as (_, hdr_w, write):
            write(
                q_span=(0, nq),
                sample_span=(0, 2),
                Wc=device_put_process_local(wc_dirty, sh4),
                dWc_ds=device_put_process_local(dwc_np, sh4),
                M1=device_put_process_local(m1_np, sh3),
                M3=device_put_process_local(m3_np, sh3),
                line=dict(
                    sample=2,
                    panels={"charge": device_put_process_local(line_dirty, sh4)},
                    counts={"charge": np.full((nq,), line_w, dtype=np.int64)},
                ),
            )
            header = hdr_w

        assert {"Wc", "dWc_ds", "M1", "M3", ts.line_panel_name("charge", 2)} <= bank._packed_fields

        # F4: _dense_plan & _line_panel_plan price 1x local temporary for already_packed + layout="batch"
        _, dense_batch_entries = ts._dense_plan(
            bank, (0, nq), meta=meta, header=header, sample_span=None, sample_ids=None,
            fields=("M1",), q_ids=None, partition_spec=P(("x", "y"), None, None), sector=None,
        )
        arg_b, out_b, tmp_b = dense_batch_entries[0][2][0][1]
        assert tmp_b == arg_b and tmp_b > 0
        _, dense_face_entries = ts._dense_plan(
            bank, (0, nq), meta=meta, header=header, sample_span=None, sample_ids=None,
            fields=("M1",), q_ids=None, partition_spec=None, sector=None,
        )
        assert dense_face_entries[0][2][0][1][2] == 0

        _, line_batch_entry = ts._line_panel_plan(
            bank, (0, nq), meta=meta, header=header, family="charge", sample=2, cross=False,
            q_ids=None, partition_spec=P(("x", "y"), None, None, None),
        )
        l_arg, _l_out, l_tmp = line_batch_entry[2][0][1]
        assert l_tmp == l_arg and l_tmp > 0
        _, line_face_entry = ts._line_panel_plan(
            bank, (0, nq), meta=meta, header=header, family="charge", sample=2, cross=False,
            q_ids=None, partition_spec=None,
        )
        assert line_face_entry[2][0][1][2] == 0

        with ts.RoundReader(bank, mesh_xy=mesh2x2) as rr:
            with rr.phase() as bio:
                got_face = ts.read_tangential_bank(
                    bio, (0, nq), meta=meta, header=header, sample_span=(0, 2), fields=("Wc", "dWc_ds"),
                )
                np.testing.assert_array_equal(np.asarray(jax.device_get(got_face["Wc"])), wc_clean)
                np.testing.assert_array_equal(np.asarray(jax.device_get(got_face["dWc_ds"])), dwc_np)

                got_batch = ts.read_tangential_bank(
                    bio, (0, nq), meta=meta, header=header, fields=("M1", "M3"),
                    partition_spec=P(("x", "y"), None, None),
                )
                np.testing.assert_array_equal(np.asarray(jax.device_get(got_batch["M1"])), m1_np)
                np.testing.assert_array_equal(np.asarray(jax.device_get(got_batch["M3"])), m3_np)

                got_line, got_counts = ts.read_line_panels(
                    bio, (0, nq), meta=meta, header=header, family="charge", sample=2,
                    partition_spec=P(("x", "y"), None, None, None),
                )
                np.testing.assert_array_equal(np.asarray(jax.device_get(got_line)), line_clean)
                np.testing.assert_array_equal(got_counts, np.full((nq,), line_w, dtype=np.int64))
    finally:
        bank.release()


def test_f4_bank_residence_no_ledger_leak_honest_hr_and_f6_early_delete(
    mesh2x2, tmp_path, monkeypatch,
):
    """F4: _bank_residence never leaks ledger/memory.book on fallback; honest hr in response_bank_residence; F6 early canonical.delete()."""
    from common import gpu_utils
    from common.collectives import device_put_process_local
    from file_io import _slab_io_contig as contig, tangential_store as ts
    from gw import _bank_quadrature as bq, tangential_screening as tscr
    from gw.tangential_recipe import CapacityLedger
    from lxkit import memory

    # (a) F4: _bank_residence fallback when execution != without leaves ledger & memory.book clean
    n_q, nmu, n_can = 4, 8, 8
    meta, tables, recipe, ident = _make_model_env(
        mesh2x2, n_q=n_q, nmu=nmu, n_can=n_can, components=1,
    )
    ledger = CapacityLedger(meta, mesh_xy=mesh2x2, device_budget_bytes=8 << 30)
    ledger.live_stages = ()
    meta.tangential_capacity = ledger
    meta.tangential_recipe = recipe
    sym = SimpleNamespace(trs_allowed=True, q_irr_full_idx=np.arange(n_q, dtype=np.int64))
    cfg = SimpleNamespace(backend=SimpleNamespace(), debug=SimpleNamespace(write_w=False))

    book_calls: list[object] = []
    orig_book = memory.book
    monkeypatch.setattr(memory, "book", lambda *a, **kw: (book_calls.append(a), orig_book(*a, **kw))[1])

    def _route_flips(*_a, upstream=(), **_kw):
        if upstream:
            probed = ledger.preview(
                resident_bytes_per_rank=0, workspace_bytes_per_rank=0, concurrent_with=upstream,
            )
            assert probed["aggregate_bytes_per_rank"] == (16 << 20)
        return ("face" if upstream else "local", {}, None, 0, ())

    with patch("gw.tangential_directions.line_width_bounds", return_value={}), \
         patch("gw.tangential_constructor.constructor_route", side_effect=_route_flips), \
         patch("file_io.tangential_store.tangential_bank_payload_bytes", return_value=16 << 20):
        payload_fb, rec_fb = tscr._bank_residence(
            meta, cfg, mesh_xy=mesh2x2, sym=sym, root=tmp_path, label="no_leak", photon=None,
        )
        try:
            assert rec_fb["residence"] in ("host", "rank_file")
            assert rec_fb["residence_bytes_per_rank"] == (16 << 20)
            assert ledger.entries == [], f"fallback leaked ledger entries: {ledger.entries}"
            assert "bank_resident.no_leak" not in ledger._accepted
            assert book_calls == [], f"fallback leaked memory.book calls: {book_calls}"
        finally:
            if payload_fb is not None:
                payload_fb.release()

    # (b) F4: response_bank_residence subtracts hr honestly (no obsolete +0.9*hr add-back)
    gib = 1 << 30
    with monkeypatch.context() as mp:
        mp.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: 100 * gib)
        mp.setattr(memory, "room", lambda *, bucketed=True: 100 * gib)
        res_h, rec_h = bq.response_bank_residence(
            SimpleNamespace(), segments=((), (2, 2), None),
            n_samples=10, carry_per_sample=gib, group_size=2, host_reserved=40 * gib,
        )
        assert res_h == "host"
        assert rec_h["half_host_budget_bytes_per_rank"] == 30 * gib
        res_f, rec_f = bq.response_bank_residence(
            SimpleNamespace(), segments=((), (2, 2), None),
            n_samples=1, carry_per_sample=gib, group_size=0, host_reserved=120 * gib,
        )
        assert res_f == "file"
        assert rec_f["half_host_budget_bytes_per_rank"] == 0

    # (c) F6: direct write_tangential_model deletes unpacked canonical temp BEFORE cw.__exit__
    rng = np.random.default_rng(40312)
    extent = 4
    fac_np = (rng.standard_normal((n_q, n_can, 1, extent)) + 1j * rng.standard_normal((n_q, n_can, 1, extent))).astype(np.complex128)
    poles_np = np.sort(rng.uniform(0.2, 2.0, size=(n_q, extent)), axis=-1).astype(np.float64)
    active_k = np.full((n_q,), extent, dtype=np.int64)
    fac_dev = device_put_process_local(fac_np, NamedSharding(mesh2x2, P(None, "x", None, "y")))
    poles_dev = device_put_process_local(poles_np, NamedSharding(mesh2x2, P()))

    unpacked_refs: list = []
    deleted_before_close: list[bool] = []
    meta.mu_basis.unpack_axis = lambda arr, _ax: (
        unpacked_refs.append(arr + np.complex128(0.0)), unpacked_refs[-1],
    )[1]
    orig_close = contig._ContigMultiDatasetWriter.close

    def _spy_close(self, *a, **kw):
        if unpacked_refs:
            deleted_before_close.append(bool(unpacked_refs[-1].is_deleted()))
        return orig_close(self, *a, **kw)

    monkeypatch.setattr(contig._ContigMultiDatasetWriter, "close", _spy_close)
    ts.write_tangential_model(
        tmp_path / "f6_early_del.h5", fac_dev, poles_dev, active_k,
        q_span=(0, n_q), meta=meta, tables=tables, recipe=recipe,
        receipts={"identity": ident, "batch": 0},
    )
    assert deleted_before_close == [True], f"canonical temp must be deleted before cw.close(); got {deleted_before_close}"
    assert not fac_dev.is_deleted(), "caller-owned input factor b must NOT be deleted"


def test_response_bank_group_size_invariants_no_2pass_host_split_or_throwaway_compile():
    """Chunking Law (Exemption A): 1-pass chi0(tau), honest sequential max + coulomb_sqrt pricing,
    zero throwaway check_chunk(size < plan_cap) compile, and accurate bank_residence.group_size."""
    import inspect
    from gw import response_bank as rb

    src = inspect.getsource(rb._produce_sample_bank_impl)
    # 1. No 2-pass host-group split (would double chi0 Green-pair compute) or dead _min_subtile_width halving.
    assert "host groups of" not in src
    assert "_min_subtile_width" not in src
    assert "widened SubTile2D" not in src
    # 2. Honest coulomb_sqrt pricing combined via sequential max (never summing sequential workspaces).
    assert "coulomb_phase" in src
    assert "analytic_op_bytes" in src
    assert "tuple(a + b for a, b in zip(chosen_d, d_phase))" not in src
    # 3. Streamable path skips throwaway check_chunk when size < plan_cap.
    assert "require_all" in src
    assert "if require_all and int(size) < int(plan_cap):" in src
    # 4. Receipt records the actual executed group_size (not stale device probe).
    assert "group_size=int(group_size)" in src

