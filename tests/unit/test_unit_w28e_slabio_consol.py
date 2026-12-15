"""Wave 28E Builder 1 unit tests: SlabIO consolidation & I/O / thread / FS safety hardening."""
from __future__ import annotations

import ast
import hashlib
import os
import pathlib

import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _allow_serial_slab_io_on_p1_cpu(monkeypatch):
    """Allow (1, 1) SlabIO unit tests on CPU hosts without liblorrax_ffi_host.so."""
    from file_io import _slab_io_serial, slab_io

    if not slab_io.probe_availability()[0]:
        orig_slab = slab_io.mesh_is_emulated
        orig_ser = _slab_io_serial.mesh_is_emulated
        monkeypatch.setattr(
            slab_io, "mesh_is_emulated",
            lambda m: True if int(m.size) == 1 else orig_slab(m),
        )
        monkeypatch.setattr(
            _slab_io_serial, "mesh_is_emulated",
            lambda m: True if int(m.size) == 1 else orig_ser(m),
        )


def _make_mesh(shape=(2, 2)) -> Mesh:
    n = int(shape[0]) * int(shape[1])
    devs = jax.devices()
    if len(devs) < n:
        pytest.skip(f"need {n} devices, found {len(devs)}")
    return Mesh(np.asarray(devs[:n]).reshape(shape), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. Static AST audit: zero raw POSIX/H5 or private _slab_io imports outside owners
# ---------------------------------------------------------------------------


def test_w28e_ast_zero_raw_posix_and_private_slabio_outside_owners():
    """Verify SlabIO consolidation: zero raw POSIX/H5 calls or private _slab_io imports."""
    migrated_no_raw_posix = [
        "src/file_io/restart_bundle.py",
        "src/file_io/commit_state.py",
        "src/file_io/slab_io.py",
        "src/isdf/zeta_mubatch.py",
        "src/isdf/zstore.py",
        "src/isdf/route_g.py",
        "src/gw/mpa/poles.py",
        "src/gw/screening.py",
        "src/gw/gw_output.py",
        "src/gw/downfold_run.py",
        "src/gw/response_bank.py",
        "src/gw/lr_channels.py",
        "src/psp/orbital_magnetization.py",
    ]
    banned_attrs = {
        "pread", "pwrite", "preadv", "pwritev",
        "get_offset", "set_alloc_time",
        "ALLOC_TIME_EARLY", "H5P_ALLOC_TIME_EARLY",
    }
    violations: list[str] = []
    for rel in migrated_no_raw_posix:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in banned_attrs:
                violations.append(f"{rel}:{node.lineno}: forbidden .{node.attr}")
            elif isinstance(node, ast.Name) and node.id in ("ALLOC_TIME_EARLY", "H5P_ALLOC_TIME_EARLY"):
                violations.append(f"{rel}:{node.lineno}: forbidden {node.id}")
    assert not violations, "Raw POSIX/H5 calls leaked outside _slab_io_contig:\n" + "\n".join(violations)

    # Zero private _slab_io_* imports outside src/file_io/ across our owned modules.
    non_file_io_owned = [
        "src/isdf/zeta_mubatch.py",
        "src/isdf/zstore.py",
        "src/isdf/route_g.py",
        "src/gw/mpa/poles.py",
        "src/gw/screening.py",
        "src/gw/gw_output.py",
        "src/gw/downfold_run.py",
        "src/gw/response_bank.py",
        "src/gw/lr_channels.py",
        "src/psp/orbital_magnetization.py",
    ]
    priv_violations: list[str] = []
    for rel in non_file_io_owned:
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "_slab_io_" in node.module:
                priv_violations.append(f"{rel}:{node.lineno}: from {node.module} import ...")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if "_slab_io_" in alias.name:
                        priv_violations.append(f"{rel}:{node.lineno}: import {alias.name}")
    assert not priv_violations, "Private _slab_io_* imports outside src/file_io/:\n" + "\n".join(priv_violations)

    # qe2wfn.py must NOT read /proc/meminfo directly and must delegate to gpu_utils.
    qe_src = (REPO_ROOT / "src/file_io/qe2wfn.py").read_text(encoding="utf-8")
    assert "/proc/meminfo" not in qe_src
    from file_io import qe2wfn
    from common import gpu_utils

    avail_gb = gpu_utils.get_host_memory_available_gb()
    mb = qe2wfn._read_mem_available_mb()
    if avail_gb is None:
        assert mb is None
    else:
        assert mb is not None and abs(mb - avail_gb * 1024.0) < 512.0

    # Public re-export check on file_io.slab_io.
    from file_io.slab_io import SlabContigHandle, SlabIO, SlabPrefetcher, prechecked_ro_open

    assert callable(prechecked_ro_open)
    assert SlabIO is not None and SlabPrefetcher is not None and SlabContigHandle is not None


# ---------------------------------------------------------------------------
# 2. SlabIO.open_prefetch & async_contig=True parity on 3D/4D/5D + P2-1 + fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("mu_logical,mu_pad", [(8, 8), (6, 8)])
def test_w28e_slabio_3d_async_contig_and_prefetch_parity(tmp_path, mesh_shape, mu_logical, mu_pad):
    """Bit-exact 0.0 parity for 3D SlabIO async_contig write + open_prefetch (unpadded & padded),
    P2-1 early-alloc in-place reuse, and transparent PHDF5 fallback on chunked/tight-RAM."""
    from common.collectives import device_put_process_local
    from file_io.commit_state import COMMIT_STATE, set_commit_state
    from file_io.restart_bundle import read_1q_face_sharded
    from file_io.slab_io import SlabIO

    mesh = _make_mesh(mesh_shape)
    rng = np.random.default_rng(28501 + mu_logical * 7 + mesh.size)
    nq = 3
    ref = (
        rng.normal(size=(nq, mu_logical, mu_logical))
        + 1j * rng.normal(size=(nq, mu_logical, mu_logical))
    ).astype(np.complex128)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))

    path = str(tmp_path / f"slab3d_{mesh.size}_{mu_logical}_{mu_pad}.h5")
    with SlabIO(path, mode="w", mesh=mesh, expected_bytes=ref.nbytes) as io:
        io.create_dataset("V_qmunu", shape=(nq, mu_logical, mu_logical), dtype=np.complex128, early_alloc=True)
        assert io.prepare_contig_write(("V_qmunu",)) is True
        assert io.d2h_done_on_submit is True
        off_first = io.contig_offsets["V_qmunu"]
        for q in range(nq):
            padded = np.zeros((1, mu_pad, mu_pad), dtype=np.complex128)
            padded[0, :mu_logical, :mu_logical] = ref[q]
            arr_q = device_put_process_local(padded, sh3)
            io.write_slab(
                "V_qmunu",
                arr_q,
                offset=(q, 0, 0),
                valid_shape=(1, mu_logical, mu_logical),
                async_contig=True,
                overlap=True,
                delete=True,
            )
            assert arr_q.is_deleted()

    # Committed and exact disk contents
    with h5py.File(path, "r") as hf:
        assert int(hf[COMMIT_STATE][0]) == 1
        np.testing.assert_array_equal(hf["V_qmunu"][:], ref)
    size_after_first = os.path.getsize(path)

    # P2-1 anti-bloat: re-opening early_alloc=True with matching shape reuses exact offset!
    with SlabIO(path, mode="a", mesh=mesh) as io_reuse:
        io_reuse.create_dataset(
            "V_qmunu", shape=(nq, mu_logical, mu_logical), dtype=np.complex128, early_alloc=True
        )
        assert io_reuse.prepare_contig_write(("V_qmunu",)) is True
        assert io_reuse.contig_offsets["V_qmunu"] == off_first
    assert os.path.getsize(path) <= size_after_first + 8192

    # Double-buffered SlabIO.open_prefetch readback -> 0.0 parity (and zero-padded tail!)
    with SlabIO(path, mode="r", mesh=mesh) as rio:
        with rio.open_prefetch(
            "V_qmunu",
            partition_spec=P(None, "x", "y"),
            shard_shape=(1, mu_pad, mu_pad),
            dtype=np.complex128,
            max_inflight=2,
            io_threads=2,
        ) as pf:
            assert pf.is_contig is True
            toks = [pf.submit(offset=(q, 0, 0), valid_shape=(1, mu_logical, mu_logical)) for q in range(nq)]
            for q, tok in enumerate(toks):
                got = np.asarray(jax.device_get(pf.get(tok)))
                exp = np.zeros((1, mu_pad, mu_pad), dtype=np.complex128)
                exp[0, :mu_logical, :mu_logical] = ref[q]
                np.testing.assert_array_equal(got, exp)
                # Also matches read_1q_face_sharded bit-for-bit!
                got_ref = np.asarray(jax.device_get(
                    read_1q_face_sharded(rio, "V_qmunu", q, mu_logical, mu_pad, mesh)
                ))
                np.testing.assert_array_equal(got, got_ref)

        # Tight host RAM forces transparent PHDF5 fallback with 0.0 parity
        with rio.open_prefetch(
            "V_qmunu",
            partition_spec=P(None, "x", "y"),
            shard_shape=(1, mu_pad, mu_pad),
            dtype=np.complex128,
            host_avail_bytes=1.0,
        ) as pf_tight:
            assert pf_tight.is_contig is False
            tok = pf_tight.submit(offset=(0, 0, 0), valid_shape=(1, mu_logical, mu_logical))
            got = np.asarray(jax.device_get(pf_tight.get(tok)))
            np.testing.assert_array_equal(got[0, :mu_logical, :mu_logical], ref[0])
            if mu_pad > mu_logical:
                assert np.all(got[0, mu_logical:, :] == 0)
                assert np.all(got[0, :, mu_logical:] == 0)

    # Chunked/compressed file forces transparent PHDF5 fallback with 0.0 parity
    ch_path = str(tmp_path / f"slab3d_chunked_{mesh.size}_{mu_logical}.h5")
    with h5py.File(ch_path, "w") as hf:
        hf.create_dataset("V_qmunu", data=ref, chunks=(1, 2, 2), compression="gzip")
        set_commit_state(hf, True)
    with SlabIO(ch_path, mode="r", mesh=mesh) as rio_ch:
        with rio_ch.open_prefetch(
            "V_qmunu",
            partition_spec=P(None, "x", "y"),
            shard_shape=(1, mu_pad, mu_pad),
            dtype=np.complex128,
        ) as pf_ch:
            assert pf_ch.is_contig is False
            tok = pf_ch.submit(offset=(1, 0, 0), valid_shape=(1, mu_logical, mu_logical))
            got = np.asarray(jax.device_get(pf_ch.get(tok)))
            np.testing.assert_array_equal(got[0, :mu_logical, :mu_logical], ref[1])


def test_w28e_slabio_4d_and_5d_async_contig_and_prefetch_parity(tmp_path):
    """Bit-exact 0.0 parity on 4D (ZStore-shaped) and 5D (DiskPoleStore-shaped) SlabIO paths."""
    from common.collectives import device_put_process_local
    from file_io.slab_io import SlabIO

    mesh = _make_mesh((2, 2))
    rng = np.random.default_rng(28509)

    # 4D ZStore-shaped (n_Gt, Q, slots, g_tile) sharded P(None, None, ('x', 'y'), None)
    n_Gt, Q, slots, g_tile = 3, 2, 8, 5
    z_ref = (
        rng.normal(size=(n_Gt, Q, slots, g_tile)) + 1j * rng.normal(size=(n_Gt, Q, slots, g_tile))
    ).astype(np.complex128)
    z_path = str(tmp_path / "z4d.h5")
    spec4 = P(None, None, ("x", "y"), None)
    sh4 = NamedSharding(mesh, spec4)
    with SlabIO(z_path, mode="w", mesh=mesh, expected_bytes=z_ref.nbytes) as io4:
        io4.create_dataset("Z", shape=z_ref.shape, dtype=np.complex128, early_alloc=True)
        assert io4.prepare_contig_write(("Z",)) is True
        z_dev = device_put_process_local(z_ref, sh4)
        io4.write_slab("Z", z_dev, offset=(0, 0, 0, 0), async_contig=True, overlap=True, delete=True)
        assert z_dev.is_deleted()

    with SlabIO(z_path, mode="r", mesh=mesh) as rio4:
        with rio4.open_prefetch(
            "Z", partition_spec=spec4, shard_shape=(1, Q, slots, g_tile),
            dtype=np.complex128, max_inflight=2,
        ) as pf4:
            assert pf4.is_contig is True
            toks = [pf4.submit(offset=(t, 0, 0, 0)) for t in range(n_Gt)]
            for t, tok in enumerate(toks):
                got = np.asarray(jax.device_get(pf4.get(tok)))
                np.testing.assert_array_equal(got, z_ref[t : t + 1])

    # 5D DiskPoleStore-shaped (n_p, n_q, P, ml, nl) with write_contig_batch + open_contig_local
    n_p, n_q, P_, ml, nl = 1, 2, 4, 4, 6
    om_ref = np.abs(rng.normal(size=(n_p, n_q, P_, ml, nl))).astype(np.float64) + 0.1
    b_ref = (rng.normal(size=(n_p, n_q, P_, ml, nl)) + 1j * rng.normal(size=(n_p, n_q, P_, ml, nl))).astype(
        np.complex128
    )
    p5_path = str(tmp_path / "poles5d.h5")
    specs5 = {"Omega": (om_ref.shape, np.dtype(np.float64)), "B": (b_ref.shape, np.dtype(np.complex128))}
    with SlabIO(p5_path, mode="w", mesh=mesh, expected_bytes=om_ref.nbytes + b_ref.nbytes) as io5:
        for nm, (sh, dt) in specs5.items():
            io5.create_dataset(nm, shape=sh, dtype=dt, early_alloc=True)
        assert io5.prepare_contig_write(tuple(specs5.keys())) is True
        for q in range(n_q):
            blocks = []
            for r in range(P_):
                blocks.append(("Omega", (0, q, r, 0, 0), om_ref[0, q, r]))
                blocks.append(("B", (0, q, r, 0, 0), b_ref[0, q, r]))
            io5.write_contig_batch(blocks, overlap=True)
            io5.flush_contig()

    with SlabIO.open_contig_local(p5_path, specs5, mode="r", mesh=mesh) as h5loc:
        assert h5loc is not None
        for q in range(n_q):
            for r in range(P_):
                np.testing.assert_array_equal(h5loc.read_block("Omega", (0, q, r, 0, 0), (ml, nl)), om_ref[0, q, r])
                np.testing.assert_array_equal(h5loc.read_block("B", (0, q, r, 0, 0), (ml, nl)), b_ref[0, q, r])


# ---------------------------------------------------------------------------
# 3. P0 Deadlock prevention: agree_io_error BEFORE collectives on single-rank OSError
# ---------------------------------------------------------------------------


def test_w28e_agree_io_error_before_collectives_writer_and_prefetcher(tmp_path, monkeypatch):
    """Single-rank OSError in POSIX writer or prefetcher MUST invoke agree_io_error BEFORE any
    barrier / rank0_transaction / 'y'-axis scatter so peers never deadlock."""
    from common import collectives as coll
    from file_io import _slab_io_contig as contig
    from file_io import restart_bundle
    from file_io.slab_io import SlabIO

    mesh = _make_mesh((2, 2))
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    nq, mu = 2, 8
    path = str(tmp_path / "deadlock_guard.h5")

    # A) Writer: q=0 pwrite fails on one rank -> submit(q=1) MUST NOT raise before gather,
    #    and sync_writes() / close() MUST call agree_io_error BEFORE barrier!
    events: list[str] = []
    orig_agree = coll.agree_io_error
    orig_barrier = coll.barrier

    def _spy_agree(err, *, path=None, stage=""):
        events.append(f"agree:{type(err).__name__ if err is not None else 'None'}:{stage}")
        return orig_agree(err, path=path, stage=stage)

    def _spy_barrier(name=""):
        events.append(f"barrier:{name}")
        return orig_barrier(name)

    def _boom_pwrite(fd, src_arr, file_offset, nbytes):
        raise OSError("injected ENOSPC on rank k")

    monkeypatch.setattr(coll, "agree_io_error", _spy_agree)
    monkeypatch.setattr(coll, "barrier", _spy_barrier)

    file_off = contig.create_contiguous_3d_dataset_early_alloc(
        path, "W0_qmunu", shape=(nq, mu, mu), dtype=np.complex128, mesh=mesh,
    )
    wr = contig._ContigMultiDatasetWriter(
        path,
        mesh=mesh,
        dataset_infos={"W0_qmunu": (file_off, (nq, mu, mu), np.complex128)},
    )
    monkeypatch.setattr(restart_bundle, "_pwrite_exact", _boom_pwrite)
    try:
        wr.write_3d_face_1q(
            "W0_qmunu",
            coll.device_put_process_local(np.zeros((1, mu, mu), np.complex128), sh3),
            q_row=0,
            overlap=True,
        )
        # Must NOT raise on submit(1): sticky _worker_err lets collective gather finish!
        wr.write_3d_face_1q(
            "W0_qmunu",
            coll.device_put_process_local(np.zeros((1, mu, mu), np.complex128), sh3),
            q_row=1,
            overlap=True,
        )
        events.clear()
        with pytest.raises(RuntimeError, match="injected ENOSPC"):
            wr.sync_writes(stage="posix_pwrite_sync.W0_qmunu")
        assert events and events[0].startswith("agree:OSError:posix_pwrite_sync"), events
        assert not any(ev.startswith("barrier:") for ev in events), (
            f"barrier must NOT run after agree_io_error raises: {events}"
        )
    finally:
        wr.close(fsync=False, agree_errors=False, commit=False, suppress_error=True)

    # B) Prefetcher (row3d + nd): single-rank pread failure MUST invoke agree_io_error BEFORE scatter!
    good_path = str(tmp_path / "deadlock_guard_read.h5")
    with SlabIO(good_path, mode="w", mesh=mesh) as io_w:
        io_w.create_dataset("V_qmunu", shape=(nq, mu, mu), dtype=np.complex128, early_alloc=True)
        io_w.write_slab("V_qmunu", np.zeros((nq, mu, mu), dtype=np.complex128))
        io_w.sync_writes()

    def _boom_pread(fd, dst_arr, file_offset, nbytes):
        raise OSError("injected EIO on pread")

    monkeypatch.setattr(contig, "_pread_exact", _boom_pread)
    events.clear()
    with SlabIO(good_path, mode="r", mesh=mesh) as rio:
        with rio.open_prefetch(
            "V_qmunu", partition_spec=P(None, "x", "y"), shard_shape=(1, mu, mu), dtype=np.complex128
        ) as pf:
            assert pf.is_contig is True
            tok = pf.submit(offset=(0, 0, 0), valid_shape=(1, mu, mu))
            with pytest.raises(RuntimeError, match="injected EIO on pread"):
                pf.get(tok)
    assert any(ev.startswith("agree:OSError:") for ev in events), events


# ---------------------------------------------------------------------------
# 4. StreamedBank: context manager, zero off-thread JAX, exception drain
# ---------------------------------------------------------------------------


def test_w28e_streamed_bank_context_manager_and_main_thread_jax(tmp_path):
    """StreamedBank has zero off-thread JAX (_drain is None), supports 'with', and drains on error."""
    from common.collectives import device_put_process_local
    from file_io._slab_io_rank import StreamedBank

    mesh = _make_mesh((2, 2))
    segs = ((2, 2, ((0, 0, 0, 0, 2, 2),)),)
    rng = np.random.default_rng(28521)
    n_out, nq = 3, 2
    ref = (rng.normal(size=(n_out, nq, 4, 4)) + 1j * rng.normal(size=(n_out, nq, 4, 4))).astype(np.complex128)
    carry = device_put_process_local(ref, NamedSharding(mesh, P(None, None, "x", "y")))

    for kind in ("host", "file"):
        with StreamedBank(
            mesh, root=tmp_path, label=f"w28e_{kind}", kind=kind,
            n_out=n_out, q=nq, segments=segs, tile=(2, 2),
        ) as bank:
            assert bank.fits is True
            assert bank._drain is None, "StreamedBank must NOT spawn off-thread JAX drain executor"
            bank.put(0, carry, [(i, i) for i in range(n_out)])
            bank.commit()
            got = list(bank.reader([(0, n_out)]))[0]
            np.testing.assert_array_equal(np.asarray(jax.device_get(got)), ref)
        # Context exit released pool and stores idempotently
        assert bank._pool is None
        assert bank.stores == {}
        bank.release()  # idempotent

    # Exception inside 'with' releases resources cleanly without masking error
    with pytest.raises(RuntimeError, match="mid-bank-boom"):
        with StreamedBank(
            mesh, root=tmp_path, label="w28e_err", kind="host",
            n_out=n_out, q=nq, segments=segs, tile=(2, 2),
        ) as bank_err:
            hosts = [s.host for s in bank_err.stores.values() if s.host is not None]
            assert hosts and all(not m.closed for m in hosts)
            raise RuntimeError("mid-bank-boom")
    assert bank_err._pool is None
    assert all(m.closed for m in hosts)


# ---------------------------------------------------------------------------
# 5. response_bank: MemAvailable non-double-subtraction, @lru_cache room, _chunk_digests
# ---------------------------------------------------------------------------


def test_w28e_response_bank_memavailable_lru_cache_and_chunk_digests(tmp_path, monkeypatch):
    """Verify response_bank MemAvailable non-double-subtraction, uncached shared_device_room,
    and commit_state.file_chunk_digests parity."""
    from types import SimpleNamespace
    from common import gpu_utils
    from gw import response_bank as rb
    from lxkit import memory as lx_memory

    gib = 1 << 30
    # A) MemAvailable double-subtraction regression (Perlmutter: M_0=125 GiB, H=40 GiB)
    #    MAP_POPULATE already subtracted H=40 GiB from MemAvailable -> live = 85 GiB,
    #    host_bytes_per_process() = 0.9 * 85 GiB = 76.5 GiB.
    #    Correct half_host_budget = (76.5 + 0.9*40)/2 - 40 = 16.25 GiB (NOT -1.75 GiB!).
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: 0.9 * 85.0 * gib)
    monkeypatch.setattr(lx_memory, "room", lambda *, bucketed=True: int(85.0 * gib))
    res_host, rec_host = rb.response_bank_residence(
        SimpleNamespace(), segments=((), (2, 2), None),
        n_samples=10, carry_per_sample=gib, group_size=2,
        host_reserved=40 * gib,
    )
    assert res_host == "host", f"Expected host residence, got {res_host}: {rec_host}"
    assert rec_host["half_host_budget_bytes_per_rank"] > 15 * gib

    res_file, _ = rb.response_bank_residence(
        SimpleNamespace(), segments=((), (2, 2), None),
        n_samples=20, carry_per_sample=gib, group_size=2,
        host_reserved=40 * gib,
    )
    assert res_file == "file"

    # B) @lru_cache collective room fix: _coulomb_algebra resolves room BEFORE cache lookup,
    #    and _coulomb_algebra_cached refuses room=None when layout=="local".
    mesh = _make_mesh((2, 2))
    rb._coulomb_algebra_cached.cache_clear()
    with pytest.raises(ValueError, match="GATE coulomb_algebra_room_unresolved"):
        rb._coulomb_algebra_cached(mesh, 8, 8, "local", None, 4)

    room_calls: list[str] = []
    monkeypatch.setattr(
        gpu_utils, "shared_device_room",
        lambda label="": (room_calls.append(label), 8 * gib)[1],
    )
    prog1 = rb._coulomb_algebra(mesh, 8, 8, "local", room=None, nb=4)
    prog2 = rb._coulomb_algebra(mesh, 8, 8, "local", room=None, nb=4)
    assert prog1 is prog2
    # Must be called on BOTH invocations (outside @lru_cache!) so ranks never diverge on hit/miss.
    assert len(room_calls) == 2

    # C) _chunk_digests parity via commit_state.file_chunk_digests across multi-rank chunks
    p = tmp_path / "digest_payload.bin"
    payload = np.random.default_rng(28533).bytes(3000)
    p.write_bytes(payload)
    monkeypatch.setattr(rb, "DIGEST_CHUNK_BYTES", 1024)
    r0 = rb._chunk_digests(str(p), len(payload), 0, 2)
    r1 = rb._chunk_digests(str(p), len(payload), 1, 2)
    combined = r0 + r1
    assert combined.shape == (3, 32)
    for c in range(3):
        expected = np.frombuffer(hashlib.sha256(payload[c * 1024 : (c + 1) * 1024]).digest(), dtype=np.uint8)
        np.testing.assert_array_equal(combined[c], expected)


# ---------------------------------------------------------------------------
# 6. agreed_path_exists, restart_bundle non-silent OSError & W0_lr_bare corrupt gate
# ---------------------------------------------------------------------------


def test_w28e_agreed_path_exists_and_restart_bundle_non_silent_errors(tmp_path):
    """Verify agreed_path_exists/size, non-silent OSError on corrupt HDF5 readers,
    and GATE restart_w0_lr_bare_corrupt on malformed W0_lr_bare group."""
    from file_io.commit_state import agreed_path_exists, agreed_path_size
    from file_io.restart_bundle import (
        _read_bare_lr_meta_from_open_h5,
        read_coulomb_policy_from_h5,
        read_downfold_provenance,
        read_qp_state_source_provenance,
        read_qp_wfn_stamp,
    )

    mesh = _make_mesh((2, 2))
    f_ok = tmp_path / "valid_empty.h5"
    with h5py.File(f_ok, "w") as hf:
        hf.attrs["dummy"] = 1
    assert agreed_path_exists(f_ok, mesh=mesh) is True
    assert agreed_path_exists(f_ok, is_file=True, mesh=mesh) is True
    assert agreed_path_exists(tmp_path, is_file=True, mesh=mesh) is False
    assert agreed_path_exists(tmp_path / "missing.h5", mesh=mesh) is False
    assert agreed_path_size(f_ok, mesh=mesh) == os.path.getsize(f_ok)
    assert agreed_path_size(tmp_path / "missing.h5", mesh=mesh) == -1

    # Valid HDF5 lacking optional metadata still returns None cleanly.
    assert read_coulomb_policy_from_h5(str(f_ok)) is None
    assert read_downfold_provenance(str(f_ok)) is None
    assert read_qp_wfn_stamp(str(f_ok)) is None
    assert read_qp_state_source_provenance(str(f_ok)) is None

    # Corrupt/non-HDF5 file MUST raise OSError (never silently return None!).
    f_bad = tmp_path / "corrupt.h5"
    f_bad.write_bytes(b"NOT_AN_HDF5_FILE_CORRUPTED_BYTES")
    for fn in (
        read_coulomb_policy_from_h5,
        read_downfold_provenance,
        read_qp_wfn_stamp,
        read_qp_state_source_provenance,
    ):
        with pytest.raises(OSError):
            fn(str(f_bad))

    # Absent W0_lr_bare -> None; malformed W0_lr_bare -> GATE restart_w0_lr_bare_corrupt!
    with h5py.File(f_ok, "r") as hf:
        assert _read_bare_lr_meta_from_open_h5(hf) is None

    f_corrupt_lr = tmp_path / "bad_bare_lr.h5"
    with h5py.File(f_corrupt_lr, "w") as hf:
        g = hf.create_group("W0_lr_bare")
        g.attrs["n_z"] = 2  # missing gvec / v / q_frac / sys_dim
    with h5py.File(f_corrupt_lr, "r") as hf:
        with pytest.raises(ValueError, match="GATE restart_w0_lr_bare_corrupt"):
            _read_bare_lr_meta_from_open_h5(hf)


# ---------------------------------------------------------------------------
# 7. downfold_run chunk constant, lr_channels warning, ZStore Bomb #8 & RouteGHostPipeline
# ---------------------------------------------------------------------------


def test_w28e_downfold_chunk_lr_warning_zstore_bomb8_and_route_g_no_worker_jax(tmp_path, caplog, monkeypatch):
    """Verify downfold <= 512 MiB chunk constant, lr_channels reduced/no-wedge warning,
    ZStore host GPU transpose parity, and RouteGHostPipeline zero-JAX off-thread packing."""
    import logging
    from types import SimpleNamespace
    from common.collectives import device_put_process_local
    from gw import downfold_run, lr_channels, v_q_g_flat
    from isdf import zeta_mubatch as zmb
    from runtime.padding import padded_axis

    assert 0 < downfold_run._ZETA_G_CHUNK_BYTES <= 512 << 20

    # lr_channels.begin warns when reduced=True without wedge
    zeta_stub = tmp_path / "tmp" / "zeta_q.h5"
    zeta_stub.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(zeta_stub, "w") as hf:
        hf.attrs["stub"] = 1
    cfg_stub = SimpleNamespace(input_dir=str(tmp_path), restart=False, write_restart_tensors=True)
    meta_stub = SimpleNamespace(sys_dim=3, n_rmu=4, kgrid=(2, 2, 1), mu_basis=SimpleNamespace(lattice=(4, 4, 4)))
    monkeypatch.setattr(
        v_q_g_flat,
        "_resolve_ibz_q_list",
        lambda **_kw: (np.zeros(1, dtype=np.int32), np.zeros((1, 3)), True),
    )
    with caplog.at_level(logging.WARNING, logger="lorrax.gw.lr_channels"):
        out_lr = lr_channels.begin(
            None,
            config=cfg_stub,
            meta=meta_stub,
            sym=None,
            centroid_indices=None,
            wedge=None,
            mesh_xy=_make_mesh((1, 1)),
            tensors_filename=None,
        )
    assert out_lr is None
    assert any("without a q-wedge bundle while IBZ q-reduction is active" in rec.message for rec in caplog.records)

    # ZStore host Bomb #8 GPU transpose parity vs disk ZStore (sync + async + accumulate)
    mesh = _make_mesh((2, 2))
    rng = np.random.default_rng(28577)
    Q, mu_pad, n_G, g_tile, b = 3, 8, 12, 4, 4
    q_axis = padded_axis(Q, mesh.size, name="q")
    g_axis = padded_axis(n_G, g_tile, name="g")
    sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    batches = [
        (rng.normal(size=(Q, b, g_axis.carrier)) + 1j * rng.normal(size=(Q, b, g_axis.carrier))).astype(np.complex128)
        for _ in range(mu_pad // b)
    ]
    st_host = zmb.ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=mu_pad, g_axis=g_axis, b=b,
        placement="host", async_write=True,
    )
    st_disk = zmb.ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=mu_pad, g_axis=g_axis, b=b,
        placement="disk", scratch_path=str(tmp_path / "z_ref_b8.h5"), async_write=False,
    )
    try:
        for beta, arr in enumerate(batches):
            st_host.write_batch(beta, device_put_process_local(arr, sh), consume_rows=True)
            st_disk.write_batch(beta, device_put_process_local(arr, sh), consume_rows=True)
        for beta, arr in enumerate(batches):
            st_host.write_batch(beta, device_put_process_local(0.25 * arr, sh), accumulate=True, consume_rows=True)
            st_disk.write_batch(beta, device_put_process_local(0.25 * arr, sh), accumulate=True, consume_rows=True)
        st_host.sync()
        st_disk.sync()
        for t in range(st_host.n_Gt):
            np.testing.assert_array_equal(
                np.asarray(jax.device_get(st_host.read_tile(t))),
                np.asarray(jax.device_get(st_disk.read_tile(t))),
            )
    finally:
        st_host.close()
        st_disk.close()

    # RouteGHostPipeline._put_chunk must perform ZERO JAX/PJRT calls (pure NumPy host packing only).
    tree = ast.parse((REPO_ROOT / "src/isdf/route_g.py").read_text(encoding="utf-8"))
    put_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "RouteGHostPipeline":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_put_chunk":
                    put_fn = item
                    break
    assert put_fn is not None
    called_names = set()
    for sub in ast.walk(put_fn):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                called_names.add(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                called_names.add(sub.func.attr)
    assert "put_local_device_shards" not in called_names
    assert "device_put" not in called_names
    assert "device_put_process_local" not in called_names
