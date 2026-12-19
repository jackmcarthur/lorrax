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

    orig_slab_init = slab_io.SlabIO.__init__
    orig_open_settled = ts.open_h5_settled
    orig_read_hdr_once = ts._read_header_once
    orig_prestripe = contig.prestripe_new_file
    orig_gather = ts._gather_k_rows_for_hash
    orig_hash_batch = ts._hash_factor_batch
    orig_nd_sharded = contig._ContigMultiDatasetWriter.write_nd_sharded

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

    monkeypatch.setattr(slab_io.SlabIO, "__init__", _spy_slab_init)
    monkeypatch.setattr(ts, "open_h5_settled", _spy_open_settled)
    monkeypatch.setattr(ts, "_read_header_once", _spy_read_hdr_once)
    monkeypatch.setattr(contig, "prestripe_new_file", _spy_prestripe)
    monkeypatch.setattr(ts, "_gather_k_rows_for_hash", _spy_gather)
    monkeypatch.setattr(ts, "_hash_factor_batch", _spy_hash_batch)
    monkeypatch.setattr(contig._ContigMultiDatasetWriter, "write_nd_sharded", _spy_nd_sharded)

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


# ---------------------------------------------------------------------------
# 3. StreamedBank(kind="host"): MADV_HUGEPAGE safety & direct D2H put parity
# ---------------------------------------------------------------------------


def test_streamed_bank_host_hugepage_and_direct_put_parity(mesh2x2, tmp_path, monkeypatch):
    """StreamedBank(kind='host') sets MADV_HUGEPAGE safely, skips 64 MiB _piece storms, and keeps bit-exact parity."""
    from common.collectives import device_put_process_local
    from file_io import _slab_io_rank as srank

    # (a) _Store(kind="host") calls madvise(MADV_HUGEPAGE) on Linux & handles narrow OSError cleanly
    st = srank._Store(tmp_path / "hp_ok", 1 << 20, "host")
    try:
        if hasattr(mmap, "MADV_HUGEPAGE") and hasattr(st.host, "madvise"):
            assert st.hugepage_advised is True
    finally:
        st.close()

    if hasattr(mmap, "MADV_HUGEPAGE"):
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

        with monkeypatch.context() as mp:
            mp.setattr(srank, "_aligned", lambda n, *, populate=True: _FakeMmap(max(int(n), 4096)))
            st_err = srank._Store(tmp_path / "hp_err", 8192, "host")
            try:
                assert calls == [int(mmap.MADV_HUGEPAGE)]
                assert st_err.hugepage_advised is False
                assert st_err.view is not None and len(st_err.view) == 8192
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
                # MADV_DONTNEED slab release works cleanly on THP-advised host stores
                bank.release_slab(runs=[(0, n_out)])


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
    with patch("gw.tangential_constructor.constructor_route", return_value=("face", {}, None, 0, ())):
        payload_dev, rec_dev = tscr._bank_residence(
            meta, cfg, mesh_xy=mesh2x2, sym=sym, root=tmp_path, label="packed_dev", photon=None,
        )
        assert payload_dev is not None and rec_dev["residence"] == "device"
        assert payload_dev.carrier == basis.n_packed
        payload_dev.release()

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
        rng = np.random.default_rng(40304)
        npk = basis.n_packed
        mask_2d = basis.active_mask[:, None] & basis.active_mask[None, :]
        mask_1d = basis.active_mask[:, None]

        wc_np = ((rng.standard_normal((nq, 2, npk, npk)) + 1j * rng.standard_normal((nq, 2, npk, npk))) * mask_2d).astype(np.complex128)
        dwc_np = ((rng.standard_normal((nq, 2, npk, npk)) + 1j * rng.standard_normal((nq, 2, npk, npk))) * mask_2d).astype(np.complex128)
        m1_np = ((rng.standard_normal((nq, npk, npk)) + 1j * rng.standard_normal((nq, npk, npk))) * mask_2d).astype(np.complex128)
        m3_np = ((rng.standard_normal((nq, npk, npk)) + 1j * rng.standard_normal((nq, npk, npk))) * mask_2d).astype(np.complex128)
        n_line_fields = len(header["line_panels"]["fields"])
        line_w = 4
        line_np = (
            (rng.standard_normal((nq, n_line_fields, npk, line_w)) + 1j * rng.standard_normal((nq, n_line_fields, npk, line_w)))
            * mask_1d
        ).astype(np.complex128)

        sh4 = NamedSharding(mesh2x2, P(None, None, "x", "y"))
        sh3 = NamedSharding(mesh2x2, P(None, "x", "y"))

        def _forbid(name):
            def _boom(*_a, **_kw):
                raise AssertionError(f"unexpected {name}() when carrier == basis.n_packed")
            return _boom

        for meth in ("unpack_operator", "pack_operator", "unpack_axis", "pack_axis"):
            monkeypatch.setattr(PackedCentroidBasis, meth, _forbid(meth))

        with ts.tangential_bank_writer(
            bank, meta=meta, expected_identity=ident, mesh_xy=mesh2x2, omit_held=True,
        ) as (_, hdr_w, write):
            write(
                q_span=(0, nq),
                sample_span=(0, 2),
                Wc=device_put_process_local(wc_np, sh4),
                dWc_ds=device_put_process_local(dwc_np, sh4),
                M1=device_put_process_local(m1_np, sh3),
                M3=device_put_process_local(m3_np, sh3),
                line=dict(
                    sample=2,
                    panels={"charge": device_put_process_local(line_np, sh4)},
                    counts={"charge": np.full((nq,), line_w, dtype=np.int64)},
                ),
            )
            header = hdr_w

        assert {"Wc", "dWc_ds", "M1", "M3", ts.line_panel_name("charge", 2)} <= bank._packed_fields

        with ts.RoundReader(bank, mesh_xy=mesh2x2) as rr:
            with rr.phase() as bio:
                got_face = ts.read_tangential_bank(
                    bio, (0, nq), meta=meta, header=header, sample_span=(0, 2), fields=("Wc", "dWc_ds"),
                )
                np.testing.assert_array_equal(np.asarray(jax.device_get(got_face["Wc"])), wc_np)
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
                np.testing.assert_array_equal(np.asarray(jax.device_get(got_line)), line_np)
                np.testing.assert_array_equal(got_counts, np.full((nq,), line_w, dtype=np.int64))
    finally:
        bank.release()
