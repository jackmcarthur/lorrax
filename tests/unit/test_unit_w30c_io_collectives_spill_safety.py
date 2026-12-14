"""Wave 30 Builder W30-C: Collectives, Spill Engines, SlabIO, RestartBundle, mpa_store & Downfold/Refine safety tests.

Covers every P0/P1/P2 fix in Wave 30-C:
1.  downfold_run.stage_bse_deck: rank-symmetric agreed_path_exists + rank0_transaction (P0-1)
2.  DiskVStaticSource.open_session keeps POSIX prefetcher alive + SlabIO._ensure_backend_open refuses closed (P0-2)
3.  downfold_run dst_zeta_io / ext_lr_io / zl_src ExitStack abort-commit & leak guard + P0-9/P1-3/P1-9/P2-7
4.  mpa_store.FitWriter abort-commit guard (no COMMIT_STATE=1 on abort, no barrier divergence, init cleanup) (P0 Iceberg)
5.  _ContigMultiDatasetWriter drains fut0 before overwrite + multi-axis splitting + sub-slice delete (P0-4)
6.  file_chunk_sha256_rows refuses premature EOF with OSError (P0-5)
7.  RankLocalScratchFile fallocate False -> ftruncate fallback, reset re-reserve, seq-free agree_key, reset validate agree (P0-6, P0-8)
8.  QDiskSpill direct-aware RMW fallback + synchronous put_subtile_async/put_cols_async bounds validation (P0-6, P1-1)
9.  _open_fd_agreed in contig prefetchers/writers + agree_io_error in DiskVStaticSource.read_subtile_3d (P0-9)
10. _SHARED_STRIPE_POOL refcounting protects active SlabPrefetcher / _ContigMultiDatasetWriter (P0-10)
11. create_early_alloc_dataset_on_h5 None/negative offset guard + _inspect_contiguous_dataset_on_h5 layout/filters/external checks (P0-14)
12. _slab_io_ffi: read_slabs disjoint ascending validation + read_multi inter-wave drain (Iceberg)
13. collectives: AsyncQHostWriter pre-registered disk_spills & BaseException catch (P0-7),
    all_gather_processes rank-uniform byte routing (P0-11),
    6-D QDiskSpill streaming with local_shape[1]==1 (P1-2),
    _restore_q_host_spill_direct ordered local devices (P1-4),
    _parallel_copy_2d negative col indices & broadcastable shapes (P1-7),
    QDiskSpillRowView read-only / is_deleted, view_q_spill_rows negative index refusal,
    stream_q_host_subtile_4d mesh=None streaming, to_transpose_partner px==py guard (P2-2/3/4)
14. restart_bundle: shared _face_zeros_1q_program, read_vq_payload closes zl on failure + rank0_read_payload,
    nq_w==1 async_contig with delete=False (P1-9, P2-6)
15. refine_face: live g_spills accounted in _cache_L_host 0.55*host_ram cap + eviction/exchange_sums_face cleanup (P0-12, P1-9)
"""
from __future__ import annotations

import errno
import hashlib
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import runtime
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P, SingleDeviceSharding

assert runtime is not None  # ensures x64 / runtime bootstrap before jax import


def _mesh4() -> Mesh:
    devs = jax.devices("cpu")
    assert len(devs) >= 4, f"Need >= 4 CPU devices, got {len(devs)}"
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _mesh2x1() -> Mesh:
    devs = jax.devices("cpu")
    assert len(devs) >= 2
    return Mesh(np.array(devs[:2]).reshape(2, 1), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. P0-1: stage_bse_deck rank symmetry & rank0_transaction
# ---------------------------------------------------------------------------

def test_p0_1_stage_bse_deck_rank_symmetry_and_rank0_transaction(tmp_path, monkeypatch):
    """stage_bse_deck resolves agreed_path_exists symmetrically on ALL ranks before rank0_transaction."""
    from gw import downfold_run as dr
    from gw.downfold import BandWindow
    import file_io.commit_state as cs

    dr._load_deps()
    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    (parent_dir / "WFN.h5").write_bytes(b"wfn")
    (parent_dir / "dipole.h5").write_bytes(b"dip")
    parent_in = parent_dir / "gw.in"
    parent_in.write_text("[cohsex]\nkgrid = 2 2 1\n", encoding="utf-8")
    out_dir = tmp_path / "child"
    child_cent = tmp_path / "centroids_small.txt"
    child_cent.write_text("# centroids\n", encoding="utf-8")

    # Simulate rank 0 and rank 1 separately: BOTH must call agreed_path_exists for the
    # exact same 3 default files BEFORE rank0_transaction runs (zero asymmetric deadlock).
    calls_by_rank: dict[int, list[tuple[str, str]]] = {0: [], 1: []}

    for rank in (0, 1):
        calls = calls_by_rank[rank]

        def _fake_agreed_exists(path, *, is_file=False, lexists=False, mesh=None):
            calls.append(("agreed_path_exists", os.path.basename(str(path))))
            return os.path.isfile(path)

        def _fake_rank0_tx(path, *, stage, write, validate=None, return_value=False):
            calls.append(("rank0_transaction", stage))
            if rank == 0:
                if validate is not None:
                    validate()
                return write()
            return None

        monkeypatch.setattr(cs, "agreed_path_exists", _fake_agreed_exists)
        monkeypatch.setattr(dr, "rank0_transaction", _fake_rank0_tx)
        monkeypatch.setattr(dr, "process_rank", lambda r=rank: r)
        monkeypatch.setattr(
            dr, "barrier",
            lambda tag: pytest.fail(f"stage_bse_deck must not use bare barrier({tag!r})"),
        )

        out_deck = dr.stage_bse_deck(
            str(parent_in),
            str(out_dir),
            str(child_cent),
            window=BandWindow(left=(2, 8), right=(2, 8)),
            n_occ=4,
        )
        assert out_deck == str(out_dir / "bse.in")

    assert calls_by_rank[0] == calls_by_rank[1]
    assert [op for op, _ in calls_by_rank[0]] == [
        "agreed_path_exists",
        "agreed_path_exists",
        "agreed_path_exists",
        "rank0_transaction",
    ]
    text = (out_dir / "bse.in").read_text(encoding="utf-8")
    assert "wfn_file =" in text and "WFN.h5" in text
    assert "dipole_file =" in text and "dipole.h5" in text
    assert "kin_ion_file" not in text
    assert "number_val_bands_fine = 2" in text
    assert "number_cond_bands_fine = 4" in text


# ---------------------------------------------------------------------------
# 2. P0-2: DiskVStaticSource.open_session keeps POSIX prefetcher alive + SlabIO closed guard
# ---------------------------------------------------------------------------

def test_p0_2_disk_v_static_source_keeps_posix_prefetcher_alive_and_slabio_refuses_closed(tmp_path, monkeypatch):
    """open_session detaches & runs POSIX prefetcher alive without reopening closed SlabIO."""
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import DiskVStaticSource
    from file_io.slab_io import SlabIO

    mesh = _mesh4()
    h5_path = tmp_path / "v_static.h5"
    nq, mu = 3, 8
    rng = np.random.default_rng(301)
    ref = (rng.standard_normal((nq, mu, mu)) + 1j * rng.standard_normal((nq, mu, mu))).astype(np.complex128)

    with h5py.File(h5_path, "w") as f:
        f.create_dataset("V_qmunu", data=ref)
        set_commit_state(f, True)

    src = DiskVStaticSource(
        path=str(h5_path),
        dataset_name="V_qmunu",
        shape=(nq, mu, mu),
        dtype=np.complex128,
        mesh_xy=mesh,
        mu_logical=mu,
        n_can=mu,
        disk_rows=np.arange(nq, dtype=np.int64),
    )

    fallback_reads = []
    orig_read_slab = SlabIO.read_slab

    def _forbid_read_slab(self, *a, **k):
        fallback_reads.append(a)
        return orig_read_slab(self, *a, **k)

    monkeypatch.setattr(SlabIO, "read_slab", _forbid_read_slab)
    with src.open_session(q_order=[0, 1, 2], host_avail_bytes=1e9):
        pf = src._session_pf
        assert pf is not None, "Expected contiguous POSIX prefetcher to be active"
        assert pf.is_contig is True
        assert pf._closed is False, "SlabIO.close() must NOT have prematurely closed detached pf!"
        assert pf._row3d_pf is not None, "POSIX row3d prefetcher must remain intact!"
        assert pf._fd_live is not None
        for q in range(nq):
            got = src.read_1q_3d(q)
            np.testing.assert_allclose(np.asarray(got), ref[q : q + 1], atol=0.0)
            got.delete()
        assert pf.prefetched_count >= nq
        assert fallback_reads == [], "POSIX prefetch must NOT fall back to SlabIO.read_slab!"
    assert pf._closed is True

    # Closing SlabIO while an UN-detached prefetcher is registered MUST close pf and
    # entering the closed prefetcher MUST raise RuntimeError (no zombie fallback!).
    sio_un = SlabIO(str(h5_path), mode="r", mesh=mesh)
    pf_un = sio_un.open_prefetch(
        "V_qmunu",
        partition_spec=P(None, "x", "y"),
        shard_shape=(1, mu, mu),
        dtype=np.complex128,
        host_avail_bytes=1e9,
    )
    assert pf_un.is_contig is True
    sio_un.close()
    assert pf_un._closed is True
    with pytest.raises(RuntimeError, match="cannot enter closed prefetcher"):
        with pf_un:
            pass

    # SlabIO._ensure_backend_open, open_prefetch, and prepare_contig_write MUST refuse after close()
    sio = SlabIO(str(h5_path), mode="r", mesh=mesh)
    sio.close()
    assert sio._closed is True
    with pytest.raises(RuntimeError, match="cannot reopen closed SlabIO handle"):
        sio._ensure_backend_open(op="read_slab")
    with pytest.raises(RuntimeError, match="cannot open_prefetch on closed SlabIO handle"):
        sio.open_prefetch("V_qmunu")
    with pytest.raises(RuntimeError, match="cannot prepare_contig_write on closed SlabIO handle"):
        sio.prepare_contig_write(("V_qmunu",))


# ---------------------------------------------------------------------------
# 3. P0-3 / P0-9 / P1-3 / P1-9 / P2-7: downfold_run safety & chunking
# ---------------------------------------------------------------------------

def test_p0_3_and_p1_3_downfold_exitstack_commit_guard_and_k_chunking(tmp_path, monkeypatch):
    """ExitStack propagates errors to SlabIO (no COMMIT_STATE=1), and _cached_wfn_window chunks k."""
    import contextlib
    import common.collectives as coll
    from file_io.commit_state import assert_committed, set_commit_state
    from file_io.slab_io import SlabIO
    from gw import downfold_run as dr
    from wfn_loader import IBZRows

    # A) _ZETA_G_CHUNK_BYTES <= 512 MiB
    assert dr._ZETA_G_CHUNK_BYTES <= 512 * 1024 * 1024

    # B) ExitStack abort-commit guard: exception inside ExitStack(SlabIO(mode='a')) must NEVER stamp COMMIT_STATE=1
    mesh = _mesh4()
    zpath = tmp_path / "zeta_abort.h5"
    with h5py.File(zpath, "w") as f:
        set_commit_state(f, True)
    lr_path = tmp_path / "lr_src.h5"
    with h5py.File(lr_path, "w") as f:
        set_commit_state(f, True)

    with pytest.raises(RuntimeError, match="simulated_downfold_abort"):
        with contextlib.ExitStack() as stack:
            ext_lr_io = stack.enter_context(SlabIO(str(lr_path), mode="r", mesh=mesh))
            dst_zeta_io = stack.enter_context(SlabIO(str(zpath), mode="a", mesh=mesh))
            dst_zeta_io.create_dataset("zeta_q_G", shape=(2, 4, 4), dtype=np.complex128)
            raise RuntimeError("simulated_downfold_abort")
    assert ext_lr_io._closed is True
    assert dst_zeta_io._closed is True
    with h5py.File(zpath, "r") as f:
        with pytest.raises(ValueError, match="GATE io_global_commit"):
            assert_committed(f, path=str(zpath))

    # C) _cached_wfn_window chunks over k via IBZRows when nk_raw * chunk_b * ns * ngk_pad * 16 > PINNED_BURST_FLUSH_BYTES
    rng = np.random.default_rng(303)
    nk, nb, ns, ng = 6, 8, 1, 8
    data_np = (rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))).astype(np.complex128)
    load_k_calls: list = []

    class _ChunkWfn:
        nbands = nb
        nkpts = nk
        nspinor = ns
        ngkmax = ng

        def adopt_mesh(self, m):
            self._mesh = m

        def load(self, *, bands, k, sharding, bispinor=False, bispinor_lift=None):
            lo, hi = int(bands[0]), int(bands[1])
            load_k_calls.append(k)
            if isinstance(k, IBZRows):
                arr = data_np[np.asarray(k.rows, dtype=np.int64), lo:hi]
            elif k == "ibz":
                arr = data_np[:, lo:hi]
            else:
                raise AssertionError(f"Unexpected k={k!r}")
            return jax.make_array_from_callback(
                arr.shape, NamedSharding(mesh, sharding), lambda idx: arr[idx]
            )

    # Set PINNED_BURST_FLUSH_BYTES = 1024 bytes:
    # p_size=4, ngk_pad=8 -> 1 k * 4 bands * 1 * 8 * 16 = 512 B <= 1024 B -> k_step = 2 (< nk=6)!
    monkeypatch.setattr(coll, "PINNED_BURST_FLUSH_BYTES", 1024)
    wfn = _ChunkWfn()
    band_spec = P(None, ("x", "y"), None, None)
    with dr._cached_wfn_window(wfn, mesh, (0, nb)) as active:
        assert active is True
        assert len(load_k_calls) >= 6  # 2 band chunks x 3 k chunks of size 2
        assert all(isinstance(k, IBZRows) and len(k.rows) <= 2 for k in load_k_calls)
        got = wfn.load(bands=(0, nb), k="ibz", sharding=band_spec)
        np.testing.assert_allclose(np.asarray(got), data_np, atol=0.0)
        got.delete()

    # D) Source hygiene check: downfold_run uses ExitStack, prestripe_new_file, and no premature set_commit_state(f, True)
    src_text = Path(inspect.getsourcefile(dr)).read_text(encoding="utf-8")
    assert "with contextlib.ExitStack() as _io_stack:" in src_text
    assert "prestripe_new_file(" in src_text
    assert 'with h5py.File(out_abs, "w") as f:\n                    set_commit_state(f, True)' not in src_text


# ---------------------------------------------------------------------------
# 4. P0 Iceberg: mpa_store.FitWriter abort-commit & init cleanup guard
# ---------------------------------------------------------------------------

def test_p0_iceberg_fit_writer_abort_commit_guard_and_init_cleanup(tmp_path, monkeypatch):
    """FitWriter never stamps COMMIT_STATE=1 on abort, cleans up on init error, and avoids barrier hang."""
    from file_io import mpa_store
    from file_io.commit_state import assert_committed
    from file_io.hdf5_owner import live_verdict
    from file_io.slab_io import SlabIO
    from symmetry_maps import QirrTables, verify_centroid_orbit_closure
    import common.collectives as coll

    mesh = _mesh4()
    n_p, n_q, n_mu = 2, 2, 4
    frac = (np.arange(3 * n_mu).reshape(n_mu, 3) % 4) / 4.0
    verdict = verify_centroid_orbit_closure(frac, np.eye(3)[None], tnp=np.zeros((1, 3)))
    tables = QirrTables(
        irr_idx_q=np.array([0, 1, 1, 0], dtype=np.int32),
        sym_idx_q=np.zeros(4, dtype=np.int32),
        q_irr_frac=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64),
        sym_perm=np.arange(n_mu, dtype=np.int32)[None, :],
        L_table=np.zeros((1, n_mu, 3), dtype=np.int32),
        n_sym_spatial=1,
    )

    def _alloc(name: str) -> Path:
        p = tmp_path / name
        mpa_store.allocate_fit_store_collective(
            str(p),
            mesh_xy=mesh,
            n_q=n_q,
            n_mu=n_mu,
            n_p=n_p,
            energy_unit="Ry",
            grid_hash="sha256:w30c_testgrid",
            table_hash=tables.digest(),
            centroid_hash=verdict.centroid_hash,
            unfold_tables=tables,
            provenance={"screening_diagrams": "rpa"},
        )
        return p

    # (a) Exception during FitWriter.__init__ create_dataset closes SlabIO and does NOT stamp COMMIT_STATE=1
    p_init = _alloc("fit_init_fail.h5")
    orig_create = SlabIO.create_dataset

    def _fail_on_bp(self, name, *a, **k):
        if name == "B_p":
            raise OSError("disk full during create_dataset")
        return orig_create(self, name, *a, **k)

    monkeypatch.setattr(SlabIO, "create_dataset", _fail_on_bp)
    with pytest.raises(OSError, match="disk full during create_dataset"):
        mpa_store.FitWriter(str(p_init), mesh_xy=mesh)
    monkeypatch.setattr(SlabIO, "create_dataset", orig_create)
    assert live_verdict(str(p_init)) == "free"
    with h5py.File(p_init, "r") as f:
        with pytest.raises(ValueError, match="GATE io_global_commit"):
            assert_committed(f, path=str(p_init))

    # (b) Exception inside `with FitWriter(...) as fw:` sets _context_error, never stamps COMMIT_STATE=1,
    #     and NEVER enters barrier("mpa_fit_payload_session_closed").
    p_abort = _alloc("fit_ctx_abort.h5")
    barriers_seen: list[str] = []
    orig_barrier = coll.barrier
    monkeypatch.setattr(coll, "barrier", lambda tag: (barriers_seen.append(str(tag)), orig_barrier(tag))[1])

    with pytest.raises(RuntimeError, match="fit_kernel_failed"):
        with mpa_store.FitWriter(str(p_abort), mesh_xy=mesh) as fw:
            assert fw._io is not None
            raise RuntimeError("fit_kernel_failed")
    assert "mpa_fit_payload_session_closed" not in barriers_seen
    assert live_verdict(str(p_abort)) == "free"
    with h5py.File(p_abort, "r") as f:
        with pytest.raises(ValueError, match="GATE io_global_commit"):
            assert_committed(f, path=str(p_abort))

    # (c) fit_driver.py pattern: `except BaseException: fw.close(commit=False); raise`
    p_drv = _alloc("fit_drv_abort.h5")
    barriers_seen.clear()
    with pytest.raises(ValueError, match="driver_block_error"):
        fw = mpa_store.FitWriter(str(p_drv), mesh_xy=mesh)
        try:
            raise ValueError("driver_block_error")
        except BaseException:
            fw.close(commit=False)
            raise
    assert "mpa_fit_payload_session_closed" not in barriers_seen
    assert live_verdict(str(p_drv)) == "free"
    with h5py.File(p_drv, "r") as f:
        with pytest.raises(ValueError, match="GATE io_global_commit"):
            assert_committed(f, path=str(p_drv))


# ---------------------------------------------------------------------------
# 5. P0-4: _ContigMultiDatasetWriter drains fut0 + multi-axis splitting
# ---------------------------------------------------------------------------

def test_p0_4_contig_writer_drains_fut0_and_multi_axis_splits(tmp_path, monkeypatch):
    """_ContigMultiDatasetWriter never drops fut0 errors across shards and splits multi-axis cleanly."""
    import file_io._slab_io_contig as contig_mod
    from file_io.slab_io import SlabIO

    mesh = _mesh4()
    shape = (4, 8, 8)
    rng = np.random.default_rng(304)
    arr_np = rng.standard_normal(shape).astype(np.float64)
    arr_jax = jax.make_array_from_callback(
        shape, NamedSharding(mesh, P(None, "x", "y")), lambda idx: arr_np[idx]
    )

    # A) Multi-axis splitting: strip_cap=64 bytes (8 float64s) while each shard is (4, 4, 4) = 512 bytes.
    #    1 slice along axis 0 is (1, 4, 4) = 128 bytes > 64 bytes -> MUST split axis 1 too!
    p_split = tmp_path / "multi_axis.h5"
    seen_chunk_bytes: list[int] = []
    orig_write_box = contig_mod._write_nd_local_box

    def _spy_write_box(fd, host_arr, *a, **k):
        seen_chunk_bytes.append(int(host_arr.nbytes))
        return orig_write_box(fd, host_arr, *a, **k)

    monkeypatch.setattr(contig_mod, "_write_nd_local_box", _spy_write_box)
    with SlabIO.open_contig_writer(
        str(p_split), {"ds": (shape, np.float64)}, mesh=mesh, mode="w", strip_bytes=64
    ) as writer:
        assert writer.write_nd_sharded("ds", arr_jax, overlap=True) is True
    assert seen_chunk_bytes and all(nb <= 64 for nb in seen_chunk_bytes), f"Exceeded 64B cap: {seen_chunk_bytes}"
    with h5py.File(p_split, "r") as f:
        np.testing.assert_allclose(f["ds"][:], arr_np, atol=0.0)

    # B) Multi-shard fut0 error propagation: fail on the VERY FIRST chunk write, succeed on later ones;
    #    _submit_items MUST drain fut0 before overwriting self._pending_fut so the error is NEVER dropped!
    p_err = tmp_path / "fut0_err.h5"
    call_n = {"n": 0}

    def _fail_first_box(fd, host_arr, *a, **k):
        call_n["n"] += 1
        if call_n["n"] == 1:
            raise OSError(errno.EIO, "injected_fut0_io_error")
        return orig_write_box(fd, host_arr, *a, **k)

    monkeypatch.setattr(contig_mod, "_write_nd_local_box", _fail_first_box)
    with pytest.raises((OSError, RuntimeError), match="injected_fut0_io_error"):
        with SlabIO.open_contig_writer(
            str(p_err), {"ds": (shape, np.float64)}, mesh=mesh, mode="w", strip_bytes=128
        ) as writer:
            writer.write_nd_sharded("ds", arr_jax, overlap=True)


# ---------------------------------------------------------------------------
# 6. P0-5: file_chunk_sha256_rows refuses premature EOF
# ---------------------------------------------------------------------------

def test_p0_5_file_chunk_sha256_rows_raises_on_premature_eof(tmp_path):
    """file_chunk_sha256_rows must raise OSError on premature EOF instead of returning truncated hash."""
    from file_io._slab_io_contig import file_chunk_sha256_rows

    p = tmp_path / "short.bin"
    payload = b"lorrax_test_payload" * 64
    p.write_bytes(payload)

    rows_ok = file_chunk_sha256_rows(str(p), len(payload), rank=0, world=1, chunk_bytes=256)
    assert rows_ok.shape[1] == 32
    assert bytes(rows_ok[0]) == hashlib.sha256(payload[:256]).digest()

    with pytest.raises(OSError, match="premature EOF"):
        file_chunk_sha256_rows(str(p), len(payload) + 1024, rank=0, world=1, chunk_bytes=512)


# ---------------------------------------------------------------------------
# 7. P0-6 & P0-8: RankLocalScratchFile fallocate fallback, reset, and seq-free agree_key
# ---------------------------------------------------------------------------

def test_p0_6_and_p0_8_rank_local_scratch_fallocate_fallback_reset_and_agree_key(tmp_path, monkeypatch):
    """fallocate_fd False falls back to ftruncate; reset re-reserves & agrees on validate errors; agree_key has no seq."""
    import common.collectives as coll
    import file_io._rank_local_scratch as rls

    # (a) agree_key is deterministic and independent of _SCRATCH_SEQ
    sc1 = rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path), tag="chi0_tag", agree_prefix="q_disk_spill", total_bytes=4096,
    )
    next(rls._SCRATCH_SEQ)
    next(rls._SCRATCH_SEQ)
    sc2 = rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path), tag="chi0_tag", agree_prefix="q_disk_spill", total_bytes=4096,
    )
    assert sc1.agree_key == sc2.agree_key
    assert sc1.agree_key.startswith("q_disk_spill:chi0_tag:")
    assert str(os.getpid()) not in sc1.agree_key
    sc1.close()
    sc2.close()

    # (b) fallocate_fd returning False falls back to os.ftruncate in ensure_open AND reset
    monkeypatch.setattr(rls, "fallocate_fd", lambda fd, nb: False)
    with rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path), tag="falloc", total_bytes=8192, use_fallocate=True,
    ) as sc:
        fd = sc.ensure_open()
        assert fd is not None
        assert os.fstat(fd).st_size == 8192
        assert sc.reserved is False

        sc.reset(16384, agree=False)
        assert os.fstat(sc.fd).st_size == 16384
        assert sc.reserved is False

        def _fake_falloc_ok(fd_in, nb_in):
            os.ftruncate(fd_in, nb_in)
            return True

        monkeypatch.setattr(rls, "fallocate_fd", _fake_falloc_ok)
        sc.reset(4096, agree=False)
        assert os.fstat(sc.fd).st_size == 4096
        assert sc.reserved is True

    # (c) reset() routes validate_scratch_dir errors through agree_io_error BEFORE raising
    agreed_calls: list[tuple[BaseException | None, str, str]] = []
    orig_agree = coll.agree_io_error

    def _spy_agree(err, *, path, stage):
        agreed_calls.append((err, str(path), str(stage)))
        return orig_agree(err, path=path, stage=stage)

    monkeypatch.setattr(coll, "agree_io_error", _spy_agree)
    with rls.RankLocalScratchFile(
        scratch_dir=str(tmp_path), tag="rst_val", total_bytes=4096,
    ) as sc:
        sc.ensure_open()
        monkeypatch.setattr(
            rls, "validate_scratch_dir",
            lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("GATE tmpfs_too_large")),
        )
        with pytest.raises(RuntimeError, match="GATE tmpfs_too_large"):
            sc.reset(1 << 30, agree=True, stage="test.reset")
    assert any(
        err is not None and "GATE tmpfs_too_large" in str(err) and st == "test.reset"
        for err, _p, st in agreed_calls
    )


# ---------------------------------------------------------------------------
# 8. P0-6 & P1-1: QDiskSpill direct-aware RMW & synchronous bounds validation
# ---------------------------------------------------------------------------

def test_p0_6_and_p1_1_qdiskspill_direct_aware_and_bounds_validation(tmp_path, monkeypatch):
    """QDiskSpill validates bounds synchronously and handles O_DIRECT EINVAL in box/cols RMW."""
    import file_io._rank_local_scratch as rls
    from file_io.slab_io import QDiskSpill

    mesh = _mesh4()
    sh = NamedSharding(mesh, P(None, "x", "y"))

    with QDiskSpill((2, 40, 40), np.float64, sh, scratch_dir=str(tmp_path), tag="qbounds") as sp:
        dev = sp.local_devices[0]
        # Synchronous bounds validation BEFORE worker thread
        with pytest.raises(IndexError):
            sp.put_subtile_async(2, dev, 0, 0, np.zeros((2, 2)))
        with pytest.raises(IndexError):
            sp.put_subtile_async(-1, dev, 0, 0, np.zeros((2, 2)))
        with pytest.raises(ValueError, match="2D"):
            sp.put_subtile_async(0, dev, 0, 0, np.zeros((1, 2, 2)))
        with pytest.raises(IndexError):
            sp.put_subtile_async(0, dev, 19, 0, np.zeros((2, 2)))  # local_shape=(1,20,20)
        with pytest.raises(IndexError):
            sp.put_subtile_async(0, dev, 0, 19, np.zeros((2, 2)))
        with pytest.raises(IndexError):
            sp.put_cols_async(2, dev, 0, np.zeros((2, 2)), np.array([0, 1]), np.array([0, 1]))
        with pytest.raises(ValueError, match="2D"):
            sp.put_cols_async(0, dev, 0, np.zeros((1, 2, 2)), np.array([0, 1]), np.array([0, 1]))
        with pytest.raises(IndexError):
            sp.put_cols_async(0, dev, 0, np.zeros((2, 2)), np.array([0, 1]), np.array([0, 20]))
        with pytest.raises(IndexError):
            sp.put_cols_async(0, dev, 0, np.zeros((2, 2)), np.array([-1, 0]), np.array([0, 1]))

        # Direct-aware RMW fallback on EINVAL (both box and cols workers)
        for d in sp.local_devices:
            sp.put_subtile_async(0, d, 0, 0, np.zeros((20, 20), dtype=np.float64))
        sp.flush(agree=False)

        # Force _direct=True and inject one EINVAL on _dispatch_pread_parallel -> must switch to buffered
        sp._scratch.direct = True
        orig_pread = rls._dispatch_pread_parallel
        injected = {"n": 0}

        def _einval_once(fd, dst_arr, off, nb, **kw):
            if injected["n"] == 0:
                injected["n"] += 1
                raise OSError(errno.EINVAL, "unaligned O_DIRECT pread")
            return orig_pread(fd, dst_arr, off, nb, **kw)

        monkeypatch.setattr(rls, "_dispatch_pread_parallel", _einval_once)
        box = np.arange(18 * 6, dtype=np.float64).reshape(18, 6) + 1.0
        sp.put_subtile_async(0, dev, 1, 3, box)
        sp.flush(agree=False)
        assert injected["n"] == 1
        assert sp._scratch.direct is False
        got = sp.get_slot_host(0, agree=False)[dev][0]
        np.testing.assert_allclose(got[1:19, 3:9], box, atol=0.0)

        # Same check for put_cols_async RMW
        sp._scratch.direct = True
        injected["n"] = 0
        cols_arr = np.arange(18 * 4, dtype=np.float64).reshape(18, 4) + 100.0
        sp.put_cols_async(
            0, dev, 0, cols_arr,
            np.array([0, 1, 2, 3], dtype=np.int64),
            np.array([0, 2, 10, 12], dtype=np.int64),
        )
        sp.flush(agree=False)
        assert injected["n"] == 1
        assert sp._scratch.direct is False
        got2 = sp.get_slot_host(0, agree=False)[dev][0]
        np.testing.assert_allclose(got2[:18, [0, 2, 10, 12]], cols_arr, atol=0.0)


# ---------------------------------------------------------------------------
# 9. P0-9: _open_fd_agreed + DiskVStaticSource.read_subtile_3d agree_io_error
# ---------------------------------------------------------------------------

def test_p0_9_open_fd_agreed_and_read_subtile_3d_agree(tmp_path, monkeypatch):
    """_open_fd_agreed closes fd on peer error, and read_subtile_3d wraps open+read in agree_io_error."""
    import common.collectives as coll
    from file_io._slab_io_contig import _open_fd_agreed
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import DiskVStaticSource

    # (a) _open_fd_agreed closes opened fd if agree_io_error raises (peer failed)
    f_ok = tmp_path / "peer_ok.bin"
    f_ok.write_bytes(b"abc")
    closed_fds: list[int] = []
    orig_close = os.close
    monkeypatch.setattr(os, "close", lambda fd: (closed_fds.append(fd), orig_close(fd))[1])
    monkeypatch.setattr(
        coll, "agree_io_error",
        lambda err, *, path, stage: (_ for _ in ()).throw(RuntimeError("peer rank failed open")),
    )
    with pytest.raises(RuntimeError, match="peer rank failed open"):
        _open_fd_agreed(str(f_ok), os.O_RDONLY, stage="test.open")
    assert len(closed_fds) == 1

    # (b) DiskVStaticSource.read_subtile_3d routes open/read failures through agree_io_error
    mesh = _mesh4()
    h5_path = tmp_path / "v_subtile.h5"
    ref = np.arange(2 * 8 * 8, dtype=np.complex128).reshape(2, 8, 8)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("V_qmunu", data=ref)
        set_commit_state(f, True)

    seen_stages: list[tuple[BaseException | None, str]] = []
    monkeypatch.setattr(
        coll, "agree_io_error",
        lambda err, *, path, stage: (
            seen_stages.append((err, str(stage))),
            (_ for _ in ()).throw(err) if err is not None else None,
        )[1],
    )
    src = DiskVStaticSource(
        path=str(h5_path), dataset_name="V_qmunu", shape=(2, 8, 8), dtype=np.complex128,
        mesh_xy=mesh, mu_logical=8, n_can=8,
        disk_rows=np.arange(2, dtype=np.int64),
    )
    sh = NamedSharding(mesh, P(None, "x", "y"))
    sub = src.read_subtile_3d(0, 2, 0, 2, sh)
    sub.delete()
    assert any("restart.read_subtile_3d.open" in st for _, st in seen_stages)
    assert any("restart.read_subtile_3d.read" in st for _, st in seen_stages)


# ---------------------------------------------------------------------------
# 10. P0-10: _SHARED_STRIPE_POOL refcounting under active SlabPrefetcher / Writer
# ---------------------------------------------------------------------------

def test_p0_10_shared_stripe_pool_refcount_protects_active_handles(tmp_path):
    """_release_idle_shared_executors MUST NOT shut down pools while SlabPrefetcher or writer is open."""
    import file_io._rank_local_scratch as rls
    from file_io.commit_state import set_commit_state
    from file_io.slab_io import SlabIO

    mesh = _mesh4()
    h5_path = tmp_path / "pool_ref.h5"
    ref = np.arange(2 * 8 * 8, dtype=np.complex128).reshape(2, 8, 8)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("V_qmunu", data=ref)
        set_commit_state(f, True)

    base_refs = rls._STRIPE_POOL_REFS
    with SlabIO(str(h5_path), mode="r", mesh=mesh) as sio:
        pf = sio.open_prefetch(
            "V_qmunu", partition_spec=P(None, "x", "y"), shard_shape=(1, 8, 8),
            dtype=np.complex128, host_avail_bytes=1e9,
        )
        assert pf.is_contig is True
        with pf:
            assert rls._STRIPE_POOL_REFS == base_refs + 1
            pool_before = rls._SHARED_STRIPE_POOL
            assert pool_before is not None
            # Trigger stage-boundary pool recycling while prefetcher is active!
            rls._release_idle_shared_executors()
            assert rls._SHARED_STRIPE_POOL is pool_before
            tok = pf.submit((0, 0, 0), (1, 8, 8))
            got = pf.get(tok)
            np.testing.assert_allclose(np.asarray(got), ref[:1], atol=0.0)
            got.delete()
    assert rls._STRIPE_POOL_REFS == base_refs

    # Same check for _ContigMultiDatasetWriter
    w_path = tmp_path / "pool_ref_w.h5"
    with SlabIO.open_contig_writer(
        str(w_path), {"ds": ((2, 8, 8), np.float64)}, mesh=mesh, mode="w"
    ) as writer:
        assert writer._pool_ref_held is True
        assert rls._STRIPE_POOL_REFS == base_refs + 1
        pool_before = rls._SHARED_STRIPE_POOL
        rls._release_idle_shared_executors()
        assert rls._SHARED_STRIPE_POOL is pool_before
    assert rls._STRIPE_POOL_REFS == base_refs
    # Now idle -> recycling succeeds cleanly
    if rls._ACTIVE_SCRATCH_COUNT == 0 and rls._STRIPE_POOL_REFS == 0:
        rls._release_idle_shared_executors()
        assert rls._SHARED_STRIPE_POOL is None


# ---------------------------------------------------------------------------
# 11. P0-14: early-alloc None offset guard + _inspect_contiguous_dataset_on_h5 checks
# ---------------------------------------------------------------------------

def test_p0_14_early_alloc_none_offset_and_inspect_contiguous_checks(tmp_path, monkeypatch):
    """_inspect_contiguous_dataset_on_h5 rejects chunked/filtered/external; early_alloc guards None offset."""
    from file_io._slab_io_contig import (
        _inspect_contiguous_dataset_on_h5,
        create_early_alloc_dataset_on_h5,
    )

    p = tmp_path / "inspect.h5"
    ext_bin = tmp_path / "ext_raw.bin"
    ext_bin.write_bytes(np.zeros((4, 4), dtype=np.float64).tobytes())
    with h5py.File(p, "w") as f:
        f.create_dataset("contig", data=np.zeros((4, 4), dtype=np.float64))
        f.create_dataset("chunked", data=np.zeros((4, 4), dtype=np.float64), chunks=(2, 2))
        f.create_dataset("gzip", data=np.zeros((4, 4), dtype=np.float64), compression="gzip")
        f.create_dataset("ext", shape=(4, 4), dtype=np.float64, external=[(str(ext_bin), 0, 128)])
        # Compact layout (H5D_COMPACT): not CONTIGUOUS!
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        dcpl.set_layout(h5py.h5d.COMPACT)
        sid = h5py.h5s.create_simple((2, 2))
        tid = h5py.h5t.py_create(np.dtype(np.float64))
        did = h5py.h5d.create(f.id, b"compact", tid, sid, dcpl=dcpl)
        did.close()

    fsize = os.stat(p).st_size
    with h5py.File(p, "r") as f:
        assert _inspect_contiguous_dataset_on_h5(f, fsize, "contig") is not None
        assert _inspect_contiguous_dataset_on_h5(f, fsize, "chunked") is None
        assert _inspect_contiguous_dataset_on_h5(f, fsize, "gzip") is None
        assert _inspect_contiguous_dataset_on_h5(f, fsize, "ext") is None
        assert _inspect_contiguous_dataset_on_h5(f, fsize, "compact") is None

    # Guard None offset from dset_id.get_offset() -> RuntimeError (never TypeError)
    class _FakeDsetId:
        def get_offset(self):
            return None

        def close(self):
            pass

    monkeypatch.setattr(h5py.h5d, "create", lambda *a, **k: _FakeDsetId())
    p2 = tmp_path / "none_off.h5"
    with h5py.File(p2, "w") as f:
        with pytest.raises(RuntimeError, match="dataset offset is undefined"):
            create_early_alloc_dataset_on_h5(f, "bad_ds", shape=(4, 4), dtype=np.float64)


# ---------------------------------------------------------------------------
# 12. Iceberg: _slab_io_ffi read_slabs disjoint ascending + read_multi inter-wave drain
# ---------------------------------------------------------------------------

def test_slab_io_ffi_read_slabs_disjoint_ascending_and_read_multi_drain(tmp_path):
    """read_slabs refuses overlapping/unsorted windows; _FfiBackend.read_multi drains between waves."""
    from file_io.commit_state import set_commit_state
    from file_io.slab_io import SlabIO
    from file_io import _slab_io_ffi as sff

    mesh = _mesh4()
    p = tmp_path / "union.h5"
    arr = np.arange(8 * 8, dtype=np.float64).reshape(8, 8)
    with h5py.File(p, "w") as f:
        f.create_dataset("a", data=arr)
        set_commit_state(f, True)

    with SlabIO(str(p), mode="r", mesh=mesh) as sio:
        # Valid disjoint ascending windows along axis 0
        got = sio.read_slabs(
            "a", shape=(2, 8),
            offsets=[[0, 0], [4, 0]],
            valid_shapes=[[2, 8], [2, 8]],
            partition_spec=P(None, ("x", "y")),
            window_axis=0,
        )
        np.testing.assert_allclose(np.asarray(got)[0], arr[0:2])
        np.testing.assert_allclose(np.asarray(got)[1], arr[4:6])
        got.delete()

        # Overlapping windows refused
        with pytest.raises(ValueError, match="overlapping or not strictly ascending"):
            sio.read_slabs(
                "a", shape=(2, 8),
                offsets=[[0, 0], [1, 0]],
                valid_shapes=[[2, 8], [2, 8]],
                partition_spec=P(None, ("x", "y")),
                window_axis=0,
            )

        # Unsorted windows refused
        with pytest.raises(ValueError, match="overlapping or not strictly ascending"):
            sio.read_slabs(
                "a", shape=(2, 8),
                offsets=[[4, 0], [0, 0]],
                valid_shapes=[[2, 8], [2, 8]],
                partition_spec=P(None, ("x", "y")),
                window_axis=0,
            )

    # Verify _FfiBackend.read_multi calls _drain_for_read() inside both `for ... in rows:` and `for wave in waves:`
    src_rm = inspect.getsource(sff._FfiBackend.read_multi)
    assert "for i, name, read_shape, dtype, off, vshape, plan in rows:" in src_rm
    assert "for wave in waves:" in src_rm
    assert src_rm.count("self._drain_for_read()") >= 3


# ---------------------------------------------------------------------------
# 13. Collectives: P0-7, P0-11, P1-2, P1-4, P1-7, P2-2/3/4
# ---------------------------------------------------------------------------

def test_p0_7_and_p0_11_and_p1_p2_collectives_safety(tmp_path, monkeypatch):
    """Comprehensive verification of all collectives.py P0/P1/P2 fixes."""
    import common.collectives as coll
    from file_io.slab_io import QDiskSpill, ZDiskSpill

    mesh = _mesh4()
    sh_3d = NamedSharding(mesh, P(None, "x", "y"))

    # P0-7: AsyncQHostWriter pre-registered disk_spills + BaseException catch on ds.flush(agree=False)
    agreed: list[tuple[BaseException | None, str, str]] = []
    monkeypatch.setattr(
        coll, "agree_io_error",
        lambda err, *, path, stage: agreed.append((err, str(path), str(stage))),
    )
    with QDiskSpill((2, 4, 4), np.float64, sh_3d, scratch_dir=str(tmp_path), tag="p07") as ds:
        # 1) Outer exception BEFORE any submit() still agrees on pre-registered disk_spills
        with pytest.raises(ValueError, match="early_before_submit"):
            with coll.AsyncQHostWriter(disk_spills=[ds]):
                raise ValueError("early_before_submit")
        assert len(agreed) == 1
        assert isinstance(agreed[0][0], ValueError)
        assert agreed[0][1] == ds._agree_path
        assert agreed[0][2] == "q_disk_spill.flush"

        # 2) Non-OSError from ds.flush(agree=False) STILL reaches agree_io_error!
        agreed.clear()
        orig_flush = ds.flush
        monkeypatch.setattr(
            ds, "flush",
            lambda *, agree=False: (_ for _ in ()).throw(RuntimeError("non_oserror_worker_fail")),
        )
        with pytest.raises(ValueError, match="outer_exc"):
            with coll.AsyncQHostWriter(disk_spills=[ds]):
                raise ValueError("outer_exc")
        monkeypatch.setattr(ds, "flush", orig_flush)
        assert len(agreed) == 1
        assert isinstance(agreed[0][0], RuntimeError) and "non_oserror_worker_fail" in str(agreed[0][0])

    # P0-11: all_gather_processes uses rank-uniform byte-size rule (small jax.Array AND small np.ndarray
    #        BOTH take _host_gather; large arrays take process_allgather).
    routes: list[str] = []
    monkeypatch.setattr(coll, "process_count", lambda: 2)
    monkeypatch.setattr(coll, "_host_gather", lambda arr, tiled: (routes.append("host"), arr[None])[1])
    import jax.experimental.multihost_utils as _mh
    monkeypatch.setattr(_mh, "process_allgather", lambda x, tiled=False: (routes.append("device"), np.asarray(x)[None])[1])

    coll.all_gather_processes(np.int32(7))
    coll.all_gather_processes(jnp.int32(7))
    big_np = np.zeros((coll._HOST_GATHER_BYTES // 4,), dtype=np.float64)
    coll.all_gather_processes(big_np)
    big_jax = jnp.zeros((coll._HOST_GATHER_BYTES // 4,), dtype=jnp.float64)
    coll.all_gather_processes(big_jax)
    assert routes == ["host", "host", "device", "device"]
    monkeypatch.setattr(coll, "process_count", lambda: 1)

    # P1-2: 6-D QDiskSpill with local_shape[1] == 1 streams along axis >= 2 under tight cap!
    sh_6d = NamedSharding(mesh, P(None, None, None, "x", "y", None))
    shape_6d = (2, 1, 1, 8, 4, 4)
    rng = np.random.default_rng(312)
    ref_6d = rng.standard_normal(shape_6d).astype(np.float64)
    arr_6d = jax.make_array_from_callback(shape_6d, sh_6d, lambda idx: ref_6d[idx])
    with QDiskSpill(shape_6d, np.float64, sh_6d, scratch_dir=str(tmp_path), tag="d6", max_stage_bytes=4096) as sp6:
        for q in range(2):
            host_map = {s.device: np.asarray(s.data)[q : q + 1] for s in arr_6d.addressable_shards}
            sp6.put_async(q, host_map)
        sp6.flush(agree=False)
        # Force strip streaming by capping _pinned_burst_cap below dev_slot_bytes * n_loc_devs
        # dev_slot_bytes = 1*1*1*4*2*4*8 = 256 B; * 4 devs = 1024 B -> cap=512 B forces split along axis 3!
        monkeypatch.setattr(coll, "_pinned_burst_cap", lambda: 512)
        orig_submit_strip = sp6.submit_read_strip
        strip_shapes_seen: list[tuple[int, ...]] = []

        def _spy_strip(qi, off, st_sh):
            strip_shapes_seen.append(tuple(st_sh))
            return orig_submit_strip(qi, off, st_sh)

        monkeypatch.setattr(sp6, "submit_read_strip", _spy_strip)
        out_6d = coll._stream_q_disk_slice_to_device(sp6, 0, 2, consume=False)
        assert strip_shapes_seen, "Expected 6-D spill with local_shape[1]==1 to stream strips along axis 3"
        assert all(s[3] < 4 for s in strip_shapes_seen)
        np.testing.assert_allclose(np.asarray(out_6d), ref_6d, atol=0.0)
        out_6d.delete()
    monkeypatch.undo()

    # P1-4: _restore_q_host_spill_direct uses _ordered_local_devices regardless of dict insertion order
    devs_fwd = list(mesh.local_devices)
    devs_rev = list(reversed(devs_fwd))
    arr_3d = jax.make_array_from_callback(
        (2, 4, 4), sh_3d, lambda idx: np.arange(32, dtype=np.float64).reshape(2, 4, 4)[idx]
    )
    shard_by_dev = {s.device: np.asarray(s.data) for s in arr_3d.addressable_shards}
    q_shards_rev = [{d: shard_by_dev[d][q : q + 1].copy() for d in devs_rev} for q in range(2)]
    qh = coll.QHostSpill(shape=(2, 4, 4), dtype=np.dtype(np.float64), sharding=sh_3d, q_shards=q_shards_rev)
    restored = coll._restore_q_host_spill_direct(qh, consume=False)
    np.testing.assert_allclose(np.asarray(restored), np.asarray(arr_3d), atol=0.0)
    restored.delete()
    arr_3d.delete()

    # P1-7: _parallel_copy_2d negative col indices & broadcastable shapes
    src_2d = np.arange(16, dtype=np.float64).reshape(4, 4)
    dst_2d = np.zeros((4, 4), dtype=np.float64)
    coll._parallel_copy_2d(dst_2d, src_2d, src_cols=np.array([-1, -2]), dst_cols=np.array([0, -1]), min_bytes=0)
    np.testing.assert_allclose(dst_2d[:, 0], src_2d[:, 3])
    np.testing.assert_allclose(dst_2d[:, 3], src_2d[:, 2])

    dst_bc = np.zeros((8, 4), dtype=np.float64)
    src_bc = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64)
    coll._parallel_copy_2d(dst_bc, src_bc, min_bytes=0)
    np.testing.assert_allclose(dst_bc, np.broadcast_to(src_bc, (8, 4)))

    # P2-2: QDiskSpillRowView read-only guard + is_deleted + view_q_spill_rows negative index refusal
    with QDiskSpill((3, 4, 4), np.float64, sh_3d, scratch_dir=str(tmp_path), tag="p22") as sp:
        for q in (0, 1):
            sp.put_async(q, {d: np.ones((1, 2, 2), dtype=np.float64) for d in sp.local_devices})
        sp.flush(agree=False)
        rv = coll.view_q_spill_rows(sp, [0, 2])
        assert rv.is_deleted() is False
        # Releasing row 0 makes view [0, 2] deleted even while unrelated backing row 1 stays live!
        sp.release_slot(0)
        assert sp.is_deleted() is False
        assert rv.is_deleted() is True
        sp.put_async(2, {d: np.ones((1, 2, 2), dtype=np.float64) for d in sp.local_devices})
        sp.flush(agree=False)
        assert rv.is_deleted() is False
        for meth in ("put_async", "put_strip_async", "put_subtile_async", "put_cols_async", "add_diag_elements", "reset_for_reuse"):
            with pytest.raises(TypeError, match="read-only"):
                getattr(rv, meth)()
        with pytest.raises(IndexError):
            coll.view_q_spill_rows(sp, [-1])
        with pytest.raises(IndexError):
            coll.view_q_spill_rows(qh, [-1])
        hs = coll.HostSpill(shape=(2, 4, 4), sharding=sh_3d, shards=[(d, shard_by_dev[d]) for d in devs_fwd])
        with pytest.raises(IndexError):
            coll.view_q_spill_rows(hs, [-1])
    assert rv.is_deleted() is True

    # P2-3: stream_q_host_subtile_4d streams even when mesh is None (SingleDeviceSharding) if > chunk_cap
    dev0 = jax.devices("cpu")[0]
    sh_single = SingleDeviceSharding(dev0)
    q_single_shards = [{dev0: np.arange(16, dtype=np.float64).reshape(1, 4, 4) + 100 * q} for q in range(2)]
    qh_single = coll.QHostSpill(shape=(2, 4, 4), dtype=np.dtype(np.float64), sharding=sh_single, q_shards=q_single_shards)
    monkeypatch.setattr(coll, "_pinned_burst_cap", lambda: 64)  # 2*4*4*8=256 B > 64 B -> forces streaming!
    out_4d = coll.stream_q_host_subtile_4d(qh_single, 0, 4, 0, 4, sh_single, consume=False)
    assert out_4d.shape == (1, 2, 4, 4)
    np.testing.assert_allclose(np.asarray(out_4d)[0, 0], q_single_shards[0][dev0][0])
    np.testing.assert_allclose(np.asarray(out_4d)[0, 1], q_single_shards[1][dev0][0])
    out_4d.delete()
    monkeypatch.undo()

    # P2-4: to_transpose_partner rejects non-square mesh (px != py)
    rect_mesh = _mesh2x1()
    x_rect = jax.make_array_from_callback(
        (2, 2), NamedSharding(rect_mesh, P("x", "y")), lambda idx: np.zeros((2, 2))[idx]
    )
    with pytest.raises(ValueError, match="square"):
        jax.shard_map(
            lambda t: coll.to_transpose_partner(t, 2),
            mesh=rect_mesh, in_specs=P("x", "y"), out_specs=P("x", "y"),
        )(x_rect)
    x_rect.delete()

    # P2-5: ZDiskSpill.open_tile_prefetcher defaults to agree=True
    sig = inspect.signature(ZDiskSpill.open_tile_prefetcher)
    assert "agree" in sig.parameters and sig.parameters["agree"].default is True


# ---------------------------------------------------------------------------
# 14. restart_bundle: shared _face_zeros_1q_program, read_vq_payload cleanup, P2-6 nq_w==1 contig
# ---------------------------------------------------------------------------

def test_p1_9_and_p2_6_restart_bundle_safety_and_dedup(tmp_path, monkeypatch):
    """Deduplicated _face_zeros_1q_program, read_vq_payload closes zl on failure, and nq_w==1 stays async_contig."""
    from file_io import _slab_io_contig as contig_mod
    from file_io import restart_bundle as rb

    # Deduplication check
    assert rb._face_zeros_1q_program is contig_mod._face_zeros_1q_program
    assert not hasattr(contig_mod, "_face_1q_zeros_fn")

    # read_vq_payload closes zl when validation fails
    closed_zl = {"n": 0}

    class _FakeZL:
        fft_grid = np.array([2, 2, 2])
        gvec_components = np.zeros((3, 1), dtype=np.int64)
        ngk_per_q = np.array([1], dtype=np.int64)
        kpoints = np.zeros((1, 3), dtype=np.float64)
        adot = np.eye(3)
        blat = 1.0
        bvec = np.eye(3)
        cell_volume = 1.0
        n_rmu = 4
        n_rmu_disk = 4
        zeta_layout = "G_flat"
        n_q_on_disk = 1
        n_G_sph_disk = 1
        r_mu_fft_idx = np.zeros((99, 3), dtype=np.int64)  # mismatch vs n_mu_logical=4!

        def close(self):
            closed_zl["n"] += 1

    mesh = _mesh4()
    monkeypatch.setattr(
        rb, "read_coarse_interactions",
        lambda *a, **k: {"psi": np.zeros((1, 1, 1, 4)), "kgrid": np.array([1, 1, 1]), "n_mu_logical": 4},
    )
    import zeta_loader
    monkeypatch.setattr(rb, "open_zeta", lambda *a, **k: _FakeZL())
    monkeypatch.setattr(
        zeta_loader, "probe_zeta_file",
        lambda *a, **k: SimpleNamespace(centroid_lattice=(2, 2, 2)),
    )
    with pytest.raises(ValueError, match="disagree on logical centroids"):
        rb.read_vq_payload(str(tmp_path / "r.h5"), str(tmp_path / "z.h5"), mesh=mesh)
    assert closed_zl["n"] == 1

    # P2-6 source verification: nq_w==1 path calls _write_1q_maybe_contig(slab, q0, delete=(slab is not arr))
    src_rb = Path(inspect.getsourcefile(rb)).read_text(encoding="utf-8")
    assert "_write_1q_maybe_contig(slab, q0, delete=(slab is not arr))" in src_rb


# ---------------------------------------------------------------------------
# 15. P0-12 & P1-9: refine_face live g_spills host cap & eviction/exchange_sums_face cleanup
# ---------------------------------------------------------------------------

def test_p0_12_and_p1_9_refine_face_host_cap_and_cleanup(monkeypatch):
    """refine_face accounts for live g_spills in _cache_L_host and frees evicted/aborted arrays."""
    from centroid import refine_face as rf
    import common.collectives as coll

    mesh = _mesh4()
    sh = NamedSharding(mesh, P("x", "y"))

    # A) P1-9: _release_orbital_source_entry deletes u_grid_cur, u_grid_pinned, and u_grid_spill
    u_cur = jax.make_array_from_callback((4, 4), sh, lambda idx: np.ones((4, 4))[idx])
    u_pin = jax.make_array_from_callback((4, 4), sh, lambda idx: np.ones((4, 4))[idx])
    u_sp = coll.allocate_q_host_spill((2, 4, 4), np.float64, NamedSharding(mesh, P(None, "x", "y")), preallocate=True)
    assert coll.q_host_spill_nbytes(u_sp) > 0
    src_entry = {"u_grid_cur": (0, u_cur), "u_grid_pinned": {0: u_pin}, "u_grid_spill": u_sp}
    rf._release_orbital_source_entry(src_entry)
    assert u_cur.is_deleted() is True
    assert u_pin.is_deleted() is True
    assert coll.q_host_spill_nbytes(u_sp) == 0

    # B) P1-9: _release_q_table_entry & _release_q_table_groups delete device arrays (never caller couplings)
    caller_c = jax.make_array_from_callback((4, 4), sh, lambda idx: np.ones((4, 4))[idx])
    owned_arr = jax.make_array_from_callback((4, 4), sh, lambda idx: np.ones((4, 4))[idx])
    grp_arr = jax.make_array_from_callback((4, 4), sh, lambda idx: np.ones((4, 4))[idx])
    tbl_entry = (caller_c, 4, {"kq": owned_arr, "groups": {1: [{"c_b": grp_arr}]}})
    rf._release_q_table_entry(tbl_entry)
    assert caller_c.is_deleted() is False
    assert owned_arr.is_deleted() is True
    assert grp_arr.is_deleted() is True
    caller_c.delete()

    # C) P1-9: exchange_sums_face deletes a_out and u when _band_caps raises
    a0 = jax.make_array_from_callback((4, 4), sh, lambda idx: np.ones((4, 4))[idx])
    a1 = jax.make_array_from_callback((4, 4), sh, lambda idx: np.ones((4, 4))[idx])
    u_dev = jax.make_array_from_callback((4, 3), NamedSharding(mesh, P()), lambda idx: np.zeros((4, 3))[idx])
    fake_prob = SimpleNamespace(kq=np.zeros((2, 2), dtype=np.int32), couplings=np.zeros((2, 1, 1, 1, 1)))
    monkeypatch.setattr(rf, "_evaluate", lambda *a, **k: (0.1, 0.1, None, [a0, a1], u_dev, 4, True, 4))
    monkeypatch.setattr(rf, "_band_caps", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("band_caps_boom")))
    with pytest.raises(RuntimeError, match="band_caps_boom"):
        rf.exchange_sums_face(fake_prob, fake_prob, np.zeros((4, 3), dtype=np.int32), (2, 2, 2), mesh=mesh)
    assert a0.is_deleted() is True
    assert a1.is_deleted() is True
    assert u_dev.is_deleted() is True
    monkeypatch.undo()

    # D) P0-12: End-to-end live g_spills + L_host host_cap enforcement on real RefineProblem!
    from tests.unit.test_unit_w28a_refine_face_gen2 import _build_trs_3x3x1_fixture
    prob, _, _, rows, lattice, _ = _build_trs_3x3x1_fixture(ns=1, seed=307, trim_paired=True)
    n_pad = rf._padded_extent(len(rows), mesh, for_mesh=True)
    # Complex128 1-q Gram tile per process (4 local devices == all 4 mesh devices here):
    g_tile_proc = 16.0 * n_pad * n_pad
    # Set host_cap = 0.55 * host_ram_proc = 2.05 * g_tile_proc, with FACE_GRAM_GPU_RESIDENT=False
    # and FACE_L_HOST_FP32=False (so each L_host entry is 1.0 * g_tile_proc for complex q).
    # While 2 g_spills are live (~2.0 * g_tile_proc), live_g_spills + L_host MUST NEVER exceed host_cap!
    host_cap_target = 2.05 * g_tile_proc
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_GRAM_ALL_Q", True)
    monkeypatch.setattr(rf, "FACE_GRAM_GPU_RESIDENT", False)
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", True)
    monkeypatch.setattr(rf, "_pcg_recycle_enabled", lambda *a, **k: True)
    monkeypatch.setattr(rf, "FACE_L_HOST_FP32", False)
    monkeypatch.setattr(rf, "FACE_REAL_TRIM_Q", False)
    monkeypatch.setattr(rf, "FACE_U_GRID_STREAM", False)
    monkeypatch.setattr(
        rf, "_host_ram_per_process_bytes",
        lambda _m: host_cap_target / rf._UNIFIED_HOST_FRACTION,
    )
    active_g_spills: list[list] = [[]]
    peak_combined = {"bytes": 0.0, "saw_live_g_spills": False}
    orig_assemble = rf._assemble_gram_group_allq
    orig_stage_l = rf._stage_L_to_host

    def _spy_assemble(*a, **kw):
        res_l, g_sp = orig_assemble(*a, **kw)
        active_g_spills[0] = g_sp
        if any(sp is not None and coll.q_host_spill_nbytes(sp) > 0 for sp in g_sp):
            peak_combined["saw_live_g_spills"] = True
        return res_l, g_sp

    def _spy_stage_l(L_handle, m, **kw):
        res = orig_stage_l(L_handle, m, **kw)
        pcg = rf._STATE.get("pcg_cache") or {}
        l_live = sum(
            float(coll.q_host_spill_nbytes(e[0] if isinstance(e, tuple) else e))
            for e in pcg.get("L_host", {}).values()
        )
        g_live = sum(
            float(coll.q_host_spill_nbytes(sp))
            for sp in active_g_spills[0]
            if sp is not None
        )
        new_b = float(coll.q_host_spill_nbytes(res[0] if isinstance(res, tuple) else res))
        peak_combined["bytes"] = max(peak_combined["bytes"], g_live + l_live + new_b)
        return res

    monkeypatch.setattr(rf, "_assemble_gram_group_allq", _spy_assemble)
    monkeypatch.setattr(rf, "_stage_L_to_host", _spy_stage_l)
    rf.release()
    try:
        val = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals="direct", route="mesh")
        assert np.isfinite(val.value)
        assert peak_combined["saw_live_g_spills"] is True
        pcg_end = rf._STATE["pcg_cache"]
        l_final = sum(
            float(coll.q_host_spill_nbytes(e[0] if isinstance(e, tuple) else e))
            for e in pcg_end["L_host"].values()
        )
        assert l_final <= host_cap_target + 1.0
        assert peak_combined["bytes"] <= host_cap_target + 1.0
    finally:
        rf.release()

    src_eval = inspect.getsource(rf._evaluate_on_mesh_cholesky)
    assert "live_g_spills_ref" in src_eval
    assert "_live_g_spills_bytes()" in src_eval
    assert "(u_grid_proc + live_g_bytes + _live_L_host_bytes() + _q_L_host_bytes(q)) > host_cap" in src_eval
