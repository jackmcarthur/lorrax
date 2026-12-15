"""Wave 29F unit tests: Rank-local contiguous POSIX ``ZDiskSpill`` (Layout C),
async Pass-2 host RMW, ``k_gt``-coalesced 1-q prefetch, Lustre stripe policy,
unlink-on-open crash safety, and Stage 1 companion fixes.

Covers:
1. Layout C ``(n_batch, Q, n_Gt, c, g_tile)`` bit-exact ``0.0`` parity:
   ``ZStore(disk, rank_local)`` vs ``ZStore(host)`` AND vs ``ZStore(disk, phdf5)``
   across ``mesh = (1, 1)`` & ``(2, 2)``, ``read_layout = "face"`` & ``"q"``,
   ``single_q = False`` & ``True``, ragged ``n_G % g_tile != 0``, non-identity
   ``packed_from_slot`` with ``-1`` pad, pre-split ``prepare_rows`` strips (both
   Q-split and (Q, n_Gt)-split) AND un-split 4D, and multi-pass Pass 1 + Pass 2
   + Pass 3 ``accumulate=True``.
2. Syscall coalescing & ``k_gt``-tile coalesced 1-q prefetch:
   - ``os.pwrite`` coalescing (O(n_strips) contiguous writes per batch).
   - 1-q ``k_gt > 1`` coalesced prefetch (fewer ``os.pread`` syscalls,
     ``coalesced_windows_read < n_Gt``, ``last_k_gt > 1``, bit-exact ``0.0``)
     AND ``k_gt == 1`` non-coalesced prefetch AND multi-q prefetch AND tight
     host-RAM fallback (``active is False``).
3. ``batch_prefetch_session`` + ``prefetch_batch`` (bounded ``<= 512 MiB``
   ``WILLNEED``, zero HDF5 close/reopen) + ``POSIX_FADV_DONTNEED`` eviction.
4. Rank-local Lustre stripe count policy (Must-Fix #1):
   ``P=1,4,16,64 -> 4``, ``P=128 -> 2``, ``P=256,512 -> 1`` (all ``4 MiB``),
   verified in both ``ZDiskSpill`` and ``QDiskSpill`` without ``expected_bytes``.
5. Unlink-on-open crash safety (Must-Fix #2), zero scratch orphans, and
   rank/PID-independent ``_agree_path`` in ``agree_io_error``.
6. ``_parallel_add_2d`` bit-exact multi-threaded & small-array parity.
7. ``gflat_memory_model`` (Must-Fix #5.1: ``Q`` vs ``Q_pad`` at ``P=256, Q=5``
   and ``QDiskSpill`` at ``60k Q=33``) & ``memory_plan`` ``ZStore(disk)`` host
   staging reserves (Must-Fix #5.3).
8. ``ZetaG._contract_v_face_1q_host`` allocating ``V_host`` as ``QDiskSpill``
   when ``B_host`` is a ``QDiskSpill`` (Must-Fix #5.2) with exact parity.
9. ``QDiskSpill`` coalesced diagonal ``read_diag_sum`` & ``add_diag_elements``
   bit-exact parity (unsorted & duplicate entries) and coalesced syscall count.
"""
from __future__ import annotations

import os
from types import SimpleNamespace as NS

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def _allow_serial_phdf5_on_p1_cpu(monkeypatch):
    """Allow (1, 1) PHDF5 reference stores when ``liblorrax_ffi_host.so`` is absent."""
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


def _mesh(shape: tuple[int, int]) -> Mesh:
    n = int(shape[0]) * int(shape[1])
    devs = jax.devices()
    if len(devs) < n:
        pytest.skip(f"Need {n} JAX devices for mesh {shape}, got {len(devs)}")
    return Mesh(np.asarray(devs[:n]).reshape(shape), ("x", "y"))


def _make_non_identity_pfs(mu_pad: int, slots: int, rng: np.random.Generator) -> np.ndarray:
    """Valid non-identity ``packed_from_slot`` mapping with ``-1`` pad slots."""
    assert slots >= mu_pad
    perm = rng.permutation(slots).astype(np.int32)
    pfs = np.full((mu_pad,), -1, dtype=np.int32)
    # Leave 2 pad slots (-1) at non-trivial positions
    n_valid = max(1, mu_pad - 2)
    pfs[:n_valid] = perm[:n_valid]
    return pfs


# ===========================================================================
# 1. Layout C Bit-Exact Parity (Pass 1 + Pass 2 + Pass 3, strips, face/q, 1-q)
# ===========================================================================


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("read_layout", ["face", "q"])
@pytest.mark.parametrize("single_q", [False, True])
@pytest.mark.parametrize("non_identity_pfs", [False, True])
def test_w29f_zstore_rank_local_layout_c_bit_exact_multipass(
    tmp_path, mesh_shape, read_layout, single_q, non_identity_pfs,
):
    """Exact 0.0 bit-parity: ZStore(disk, rank_local) vs ZStore(host) AND ZStore(disk, phdf5)
    across Pass 1 + Pass 2 + Pass 3 accumulate=True, ragged tail tiles, and -1 pad slots."""
    from common.collectives import device_put_process_local
    from isdf.zeta_mubatch import ZStore
    from runtime.padding import padded_axis

    mesh = _mesh(mesh_shape)
    P_ = int(mesh.size)
    Q = 5
    b = 2 * P_
    n_batch = 3
    slots = n_batch * b
    mu_pad = slots if non_identity_pfs else (slots - P_)
    n_G_logical = 29  # ragged: 29 % 8 == 5 != 0 -> 4 tiles
    g_tile = 8
    q_axis = padded_axis(Q, P_, name="q")
    g_axis = padded_axis(n_G_logical, g_tile, name="g")
    rng = np.random.default_rng(29601 + 17 * P_ + (3 if non_identity_pfs else 0))
    pfs = _make_non_identity_pfs(mu_pad, slots, rng) if non_identity_pfs else None

    # Force strip splitting (tiny async_stage_bytes) on rank_local so both
    # Q-split and (Q, n_Gt)-split prepare_rows paths are exercised!
    one_q_bytes = g_axis.carrier // g_tile * (b // P_) * g_tile * 16
    stage_cap = max(4096, one_q_bytes + 16)

    st_rl = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=mu_pad, g_axis=g_axis, b=b,
        placement="disk", scratch_path=str(tmp_path / "rl_ref"),
        n_batch=n_batch, packed_from_slot=pfs,
        async_write=True, async_stage_bytes=stage_cap,
    )
    st_rl._read_layout = read_layout
    assert st_rl._is_rank_local_disk is True
    assert st_rl._disk_backend == "rank_local"

    st_host = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=mu_pad, g_axis=g_axis, b=b,
        placement="host", n_batch=n_batch, packed_from_slot=pfs,
        async_write=True, async_stage_bytes=stage_cap,
    )
    st_host._read_layout = read_layout
    st_h5 = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=mu_pad, g_axis=g_axis, b=b,
        placement="disk", disk_backend="phdf5",
        scratch_path=str(tmp_path / "ref.h5"), n_batch=n_batch,
        packed_from_slot=pfs, async_write=False,
    )
    st_h5._read_layout = read_layout

    sh_row = NamedSharding(mesh, P(None, ("x", "y"), None))
    # 3 full passes (Pass 1 write, Pass 2 & Pass 3 accumulate=True)
    passes = [
        [
            (rng.normal(size=(Q, b, g_axis.carrier)) + 1j * rng.normal(size=(Q, b, g_axis.carrier)))
            for _ in range(n_batch)
        ]
        for _ in range(3)
    ]

    try:
        # Pass 1: use prepare_rows(..., consume=True) on rank_local & host
        for beta in range(n_batch):
            arr = passes[0][beta]
            prep_rl = st_rl.prepare_rows(device_put_process_local(arr, sh_row), consume=True)
            assert isinstance(prep_rl, tuple) and len(prep_rl) > 1
            st_rl.write_batch(beta, prep_rl, accumulate=False, consume_rows=True)
            prep_h = st_host.prepare_rows(device_put_process_local(arr, sh_row), consume=True)
            st_host.write_batch(beta, prep_h, accumulate=False, consume_rows=True)
            st_h5.write_batch(beta, device_put_process_local(arr, sh_row), accumulate=False, consume_rows=True)
        st_rl.sync()
        st_host.sync()
        st_h5.sync()

        # Pass 2 & Pass 3: accumulate=True via batch_prefetch_session
        for p_idx in (1, 2):
            with st_rl.batch_prefetch_session() as active:
                assert active is True
                assert st_rl._io is None
                st_rl.prefetch_batch(0)
                for beta in range(n_batch):
                    arr = passes[p_idx][beta]
                    if p_idx == 1:
                        prep_rl = st_rl.prepare_rows(device_put_process_local(arr, sh_row), consume=True)
                        st_rl.write_batch(beta, prep_rl, accumulate=True, consume_rows=True)
                    else:
                        # Pass 3 exercises direct 3D write_batch (internal prepare_rows)
                        st_rl.write_batch(beta, device_put_process_local(arr, sh_row), accumulate=True, consume_rows=True)
                    if beta + 1 < n_batch:
                        st_rl.prefetch_batch(beta + 1)
                    st_host.write_batch(beta, device_put_process_local(arr, sh_row), accumulate=True, consume_rows=True)
                    st_h5.write_batch(beta, device_put_process_local(arr, sh_row), accumulate=True, consume_rows=True)
            st_rl.sync()
            st_host.sync()
            st_h5.sync()

        # Verify bit-exact 0.0 parity across every tile (and every q for single_q)
        q_list = list(range(Q)) if single_q else [None]
        with st_rl.read_prefetch_session(single_q=single_q) as pf_active:
            assert pf_active is True
            for q_i in q_list:
                st_rl.prefetch_tile(0, q_idx=q_i)
                for t in range(st_rl.n_Gt):
                    if t + 1 < st_rl.n_Gt:
                        st_rl.prefetch_tile(t + 1, q_idx=q_i)
                    got_rl = np.asarray(jax.device_get(st_rl.read_tile(t, q_idx=q_i)))
                    got_h = np.asarray(jax.device_get(st_host.read_tile(t, q_idx=q_i)))
                    got_h5 = np.asarray(jax.device_get(st_h5.read_tile(t, q_idx=q_i)))
                    assert float(np.max(np.abs(got_rl - got_h))) == 0.0
                    assert float(np.max(np.abs(got_rl - got_h5))) == 0.0
            assert st_rl._tile_prefetcher.tiles_served_from_prefetch == len(q_list) * st_rl.n_Gt
        assert st_rl._posix_tiles_read == len(q_list) * st_rl.n_Gt
    finally:
        st_rl.close()
        st_host.close()
        st_h5.close()


def test_w29f_zstore_rank_local_gt_split_and_unsplit_4d_fallback(tmp_path):
    """Exercises both (Q, n_Gt)-split strips AND _write_rank_local_disk_stream_4d fallback."""
    from common.collectives import device_put_process_local
    from isdf.zeta_mubatch import ZStore, _tile_rows_qmajor
    from runtime.padding import padded_axis

    mesh = _mesh((2, 2))
    P_ = int(mesh.size)
    Q, b, n_batch, g_tile = 3, 2 * P_, 2, 8
    n_Gt = 4
    q_axis = padded_axis(Q, P_, name="q")
    g_axis = padded_axis(n_Gt * g_tile - 3, g_tile, name="g")
    # Tiny stage cap (< 1 q_slab) forces (Q, n_Gt)-split strips in prepare_rows
    # AND forces _write_rank_local_disk_stream_4d when handed an unsplit 4D array!
    atom_bytes = (b // P_) * g_tile * 16
    tiny_cap = max(4096, atom_bytes)

    st_gt = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=n_batch * b, g_axis=g_axis, b=b,
        placement="disk", scratch_path=str(tmp_path / "gt"),
        n_batch=n_batch, async_write=True, async_stage_bytes=tiny_cap,
    )
    st_4d = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=n_batch * b, g_axis=g_axis, b=b,
        placement="disk", scratch_path=str(tmp_path / "s4d"),
        n_batch=n_batch, async_write=True, async_stage_bytes=128,  # < atom_bytes -> 4D c/g stream
    )
    st_ref = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=n_batch * b, g_axis=g_axis, b=b,
        placement="host", n_batch=n_batch,
    )
    rng = np.random.default_rng(29611)
    sh_row = NamedSharding(mesh, P(None, ("x", "y"), None))
    t4d_fn = _tile_rows_qmajor(mesh, Q, b, n_Gt, g_tile, donate=False)
    try:
        for acc in (False, True):
            for beta in range(n_batch):
                arr = rng.normal(size=(Q, b, g_axis.carrier)) + 1j * rng.normal(size=(Q, b, g_axis.carrier))
                d_arr = device_put_process_local(arr, sh_row)
                prep = st_gt.prepare_rows(d_arr, consume=False)
                st_gt.write_batch(beta, prep, accumulate=acc, consume_rows=True)
                # Unsplit 4D Layout-C array into tiny-cap store -> exercises _write_rank_local_disk_stream_4d
                st_4d.write_batch(beta, t4d_fn(d_arr), accumulate=acc, consume_rows=True)
                st_ref.write_batch(beta, d_arr, accumulate=acc, consume_rows=True)
            st_gt.sync()
            st_4d.sync()
            st_ref.sync()

        for t in range(n_Gt):
            ref = np.asarray(jax.device_get(st_ref.read_tile(t)))
            got_gt = np.asarray(jax.device_get(st_gt.read_tile(t)))
            got_4d = np.asarray(jax.device_get(st_4d.read_tile(t)))
            assert float(np.max(np.abs(got_gt - ref))) == 0.0
            assert float(np.max(np.abs(got_4d - ref))) == 0.0
    finally:
        st_gt.close()
        st_4d.close()
        st_ref.close()


# ===========================================================================
# 2. Syscall Coalescing, k_gt-Coalesced 1-q Prefetch, Tight-RAM Fallback & fadvise
# ===========================================================================


def test_w29f_pwrite_coalescing_kgt_prefetch_and_fadvise(tmp_path, monkeypatch):
    """Verify O(n_strips) contiguous pwrite, k_gt > 1 vs k_gt == 1 1-q prefetch
    syscall reduction, tight-RAM fallback, bounded WILLNEED, and DONTNEED."""
    from common.collectives import device_put_process_local
    from file_io import _slab_io_contig as contig
    from isdf.zeta_mubatch import ZStore
    from runtime.padding import padded_axis

    mesh = _mesh((1, 1))
    Q, b, n_batch, n_Gt, g_tile = 4, 4, 3, 6, 8
    q_axis = padded_axis(Q, 1, name="q")
    g_axis = padded_axis(n_Gt * g_tile, g_tile, name="g")
    rng = np.random.default_rng(29621)
    sh_row = NamedSharding(mesh, P(None, ("x", "y"), None))

    pwrite_calls: list[int] = []
    pread_calls: list[int] = []
    willneed_calls: list[tuple[int, int]] = []
    dontneed_calls: list[tuple[int, int]] = []

    orig_pwrite = contig._dispatch_pwrite_exact
    orig_pread = contig._dispatch_pread_exact
    orig_willneed = contig._qspill_fadvise_willneed
    orig_dontneed = contig._qspill_fadvise_dontneed

    def spy_pwrite(fd, arr, offset, nbytes):
        pwrite_calls.append(int(nbytes))
        return orig_pwrite(fd, arr, offset, nbytes)

    def spy_pread(fd, arr, offset, nbytes):
        pread_calls.append(int(nbytes))
        return orig_pread(fd, arr, offset, nbytes)

    def spy_willneed(fd, offset, nbytes):
        willneed_calls.append((int(offset), int(nbytes)))
        return orig_willneed(fd, offset, nbytes)

    def spy_dontneed(fd, offset, nbytes):
        dontneed_calls.append((int(offset), int(nbytes)))
        return orig_dontneed(fd, offset, nbytes)

    monkeypatch.setattr(contig, "_dispatch_pwrite_exact", spy_pwrite)
    monkeypatch.setattr(contig, "_dispatch_pread_exact", spy_pread)
    monkeypatch.setattr(contig, "_qspill_fadvise_willneed", spy_willneed)
    monkeypatch.setattr(contig, "_qspill_fadvise_dontneed", spy_dontneed)

    st = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=n_batch * b, g_axis=g_axis, b=b,
        placement="disk", scratch_path=str(tmp_path / "coal"),
        n_batch=n_batch, async_write=True,
    )
    st_ref = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=n_batch * b, g_axis=g_axis, b=b,
        placement="host", n_batch=n_batch,
    )
    try:
        # Pass 1: each batch fits in 1 strip -> 1 contiguous pwrite per batch (NOT Q*n_Gt = 24!)
        for beta in range(n_batch):
            arr = rng.normal(size=(Q, b, g_axis.carrier)) + 1j * rng.normal(size=(Q, b, g_axis.carrier))
            st.write_batch(beta, device_put_process_local(arr, sh_row), consume_rows=True)
            st_ref.write_batch(beta, device_put_process_local(arr, sh_row), consume_rows=True)
        st.sync()
        st_ref.sync()
        assert len(pwrite_calls) == n_batch, (
            f"Expected {n_batch} contiguous pwrite calls, got {len(pwrite_calls)}"
        )
        assert len(dontneed_calls) >= n_batch, "Expected POSIX_FADV_DONTNEED after written strips"

        # Pass 2 batch_prefetch_session: bounded WILLNEED <= 512 MiB
        willneed_calls.clear()
        with st.batch_prefetch_session() as active:
            assert active is True
            st.prefetch_batch(0)
            for beta in range(n_batch):
                arr = rng.normal(size=(Q, b, g_axis.carrier)) + 1j * rng.normal(size=(Q, b, g_axis.carrier))
                st.write_batch(beta, device_put_process_local(arr, sh_row), accumulate=True, consume_rows=True)
                st_ref.write_batch(beta, device_put_process_local(arr, sh_row), accumulate=True, consume_rows=True)
                if beta + 1 < n_batch:
                    st.prefetch_batch(beta + 1)
        st.sync()
        st_ref.sync()
        assert len(willneed_calls) >= n_batch
        assert all(nb <= contig._DEFAULT_QSPILL_STAGE_BYTES for _, nb in willneed_calls)

        # 1-q k_gt > 1 coalesced prefetch: all 6 tiles for each q coalesce into 1 window!
        pread_calls.clear()
        dontneed_calls.clear()
        with st.read_prefetch_session(single_q=True) as active:
            assert active is True
            pf = st._tile_prefetcher
            for q_i in range(Q):
                st.prefetch_tile(0, q_idx=q_i)
                for t in range(n_Gt):
                    if t + 1 < n_Gt:
                        st.prefetch_tile(t + 1, q_idx=q_i)
                    got = np.asarray(jax.device_get(st.read_tile(t, q_idx=q_i)))
                    ref = np.asarray(jax.device_get(st_ref.read_tile(t, q_idx=q_i)))
                    assert float(np.max(np.abs(got - ref))) == 0.0
            assert pf.last_k_gt == n_Gt
            assert pf.coalesced_windows_read == Q
            assert pf.tiles_served_from_prefetch == Q * n_Gt
        # Coalesced preads: Q * n_batch (12) instead of Q * n_Gt * n_batch (72)!
        assert len(pread_calls) == Q * n_batch
        assert len(dontneed_calls) >= Q * n_batch

        # Direct ZDiskSpill k_gt == 1 non-coalesced prefetch (coalesce_bytes=1)
        pread_calls.clear()
        with st._zspill.open_tile_prefetcher(max_inflight=2, io_threads=2, coalesce_bytes=1) as pf1:
            for t in range(n_Gt):
                tok = pf1.submit_tile(t, q_idx=2)
                raw = pf1.get_tile(tok, agree=True)
                assert pf1.last_k_gt == 1
                expected = st._zspill.read_tile_host(t, q_idx=2, agree=True)
                for dev in mesh.local_devices:
                    assert float(np.max(np.abs(raw[dev] - expected[dev]))) == 0.0
            assert pf1.tiles_served_from_prefetch == n_Gt
            assert pf1.coalesced_windows_read == n_Gt
        assert len(pread_calls) == 2 * n_Gt * n_batch  # pf1 + direct read_tile_host check

        # Tight host-RAM fallback: open_read_prefetcher returns False and read_tile still succeeds
        st._slabio_tiles_read = 0
        with st.read_prefetch_session(single_q=True, host_avail_bytes=1.0) as active:
            assert active is False
            for t in range(n_Gt):
                got = np.asarray(jax.device_get(st.read_tile(t, q_idx=0)))
                ref = np.asarray(jax.device_get(st_ref.read_tile(t, q_idx=0)))
                assert float(np.max(np.abs(got - ref))) == 0.0
        assert st._slabio_tiles_read == n_Gt
    finally:
        st.close()
        st_ref.close()


# ===========================================================================
# 3. Rank-Local Stripe Count Policy (Must-Fix #1)
# ===========================================================================


def test_w29f_rank_local_stripe_policy_zdiskspill_and_qdiskspill(tmp_path, monkeypatch):
    """Verify <= 256 aggregate OST objects across ranks for BOTH ZDiskSpill and QDiskSpill."""
    from file_io import _slab_io_contig as contig
    from file_io.slab_io import QDiskSpill, ZDiskSpill

    expected_table = {
        1: (4, 4 << 20),
        4: (4, 4 << 20),
        16: (4, 4 << 20),
        64: (4, 4 << 20),
        128: (2, 4 << 20),
        256: (1, 4 << 20),
        512: (1, 4 << 20),
    }
    for nranks, want in expected_table.items():
        assert contig._rank_local_stripe_policy(nranks) == want

    recorded: list[tuple[str, object, object, object]] = []

    def spy_prestripe(path, *, stripe_count=None, stripe_size=None, expected_bytes=None):
        recorded.append((str(path), stripe_count, stripe_size, expected_bytes))
        return False

    monkeypatch.setattr(contig, "prestripe_new_file", spy_prestripe)
    mesh1 = _mesh((1, 1))
    devs = list(mesh1.local_devices)
    sh1 = NamedSharding(mesh1, P(None, "x", "y"))

    for nranks, (want_sc, want_ss) in ((16, (4, 4 << 20)), (128, (2, 4 << 20)), (256, (1, 4 << 20))):
        monkeypatch.setattr(jax, "process_count", lambda _n=nranks: _n)
        recorded.clear()

        zs = ZDiskSpill(
            n_batch=2, n_Gt=2, Q=2, c=2, g_tile=4, local_devices=devs,
            scratch_dir=str(tmp_path), tag=f"zp{nranks}",
        )
        try:
            zs._ensure_open()
        finally:
            zs.close(agree=False)
        assert len(recorded) == 1
        assert recorded[0][1:] == (want_sc, want_ss, None)

        recorded.clear()
        qs = QDiskSpill(
            (2, 4, 4), np.complex128, sh1,
            scratch_dir=str(tmp_path), tag=f"qp{nranks}",
        )
        try:
            qs._ensure_open()
        finally:
            qs.close(agree=False)
        assert len(recorded) == 1
        assert recorded[0][1:] == (want_sc, want_ss, None)


# ===========================================================================
# 4. Unlink-on-Open Crash Safety, Zero Orphans & Rank/PID-Independent Agree Path
# ===========================================================================


def test_w29f_unlink_on_open_zero_orphans_and_error_agreement(tmp_path, monkeypatch):
    """Verify unlink_on_open=True hides scratch immediately on open while full I/O works,
    and unlink_on_open=False cleans up with 0 orphans on close() and worker error."""
    from common import collectives as coll
    from common.collectives import device_put_process_local
    from file_io import _slab_io_contig as contig
    from isdf.zeta_mubatch import ZStore
    from runtime.padding import padded_axis

    mesh = _mesh((1, 1))
    Q, b, n_batch, g_tile = 2, 4, 2, 4
    q_axis = padded_axis(Q, 1, name="q")
    g_axis = padded_axis(8, g_tile, name="g")
    sh_row = NamedSharding(mesh, P(None, ("x", "y"), None))
    rng = np.random.default_rng(29641)

    # A) unlink_on_open=True (default): directory stays empty even while open & active!
    dir_u = tmp_path / "unlinked"
    dir_u.mkdir()
    st_u = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=n_batch * b, g_axis=g_axis, b=b,
        placement="disk", scratch_path=str(dir_u / "z"), n_batch=n_batch,
    )
    st_ref = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=n_batch * b, g_axis=g_axis, b=b,
        placement="host", n_batch=n_batch,
    )
    try:
        for acc in (False, True):
            for beta in range(n_batch):
                arr = rng.normal(size=(Q, b, g_axis.carrier)) + 1j * rng.normal(size=(Q, b, g_axis.carrier))
                st_u.write_batch(beta, device_put_process_local(arr, sh_row), accumulate=acc, consume_rows=True)
                st_ref.write_batch(beta, device_put_process_local(arr, sh_row), accumulate=acc, consume_rows=True)
            st_u.sync()
            st_ref.sync()
            # Unlinked on open -> zero visible files in scratch dir while fd is open!
            assert not os.path.exists(st_u._zspill.path)
            assert list(dir_u.iterdir()) == []
        for t in range(st_u.n_Gt):
            assert float(np.max(np.abs(
                np.asarray(jax.device_get(st_u.read_tile(t)))
                - np.asarray(jax.device_get(st_ref.read_tile(t)))
            ))) == 0.0
    finally:
        st_u.close()
        st_ref.close()
    assert list(dir_u.iterdir()) == []

    # B) unlink_on_open=False + injected worker error -> agree_io_error uses rank/PID-independent _agree_path
    dir_k = tmp_path / "kept"
    dir_k.mkdir()
    agree_paths: list[str] = []
    orig_agree = coll.agree_io_error

    def spy_agree(exc, *, path="", stage=""):
        agree_paths.append(str(path))
        return orig_agree(exc, path=path, stage=stage)

    monkeypatch.setattr(coll, "agree_io_error", spy_agree)

    st_k = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=n_batch * b, g_axis=g_axis, b=b,
        placement="disk", scratch_path=str(dir_k / "z"), n_batch=n_batch,
        unlink_on_open=False,
    )
    pid_str = str(os.getpid())
    try:
        arr0 = rng.normal(size=(Q, b, g_axis.carrier)) + 1j * rng.normal(size=(Q, b, g_axis.carrier))
        st_k.write_batch(0, device_put_process_local(arr0, sh_row), consume_rows=True)
        st_k.sync()
        assert os.path.exists(st_k._zspill.path)
        assert st_k._zspill._agree_path.startswith("z_disk_spill:")
        assert pid_str not in st_k._zspill._agree_path
        assert f"_r{jax.process_index()}_" not in st_k._zspill._agree_path

        # Inject POSIX write worker error
        def _boom_pwrite(*_a, **_kw):
            raise OSError("injected zspill pwrite failure")

        monkeypatch.setattr(contig, "_pwrite_parallel", _boom_pwrite)
        arr1 = rng.normal(size=(Q, b, g_axis.carrier)) + 1j * rng.normal(size=(Q, b, g_axis.carrier))
        with pytest.raises(RuntimeError, match="injected zspill pwrite failure"):
            st_k.write_batch(1, device_put_process_local(arr1, sh_row), consume_rows=True)
            st_k.sync()
        assert st_k._zspill._agree_path in agree_paths
    finally:
        # Must NOT double-raise or leak scratch file on close()
        st_k.close()
    assert list(dir_k.iterdir()) == []


# ===========================================================================
# 5. _parallel_add_2d Multi-Threaded & Small-Array Bit-Exact Parity
# ===========================================================================


def test_w29f_parallel_add_2d_exact_parity():
    from common.collectives import _parallel_add_2d

    rng = np.random.default_rng(29651)
    # Multi-threaded path (nrows >= 4, min_bytes=1)
    dst_mt = rng.normal(size=(37, 64)) + 1j * rng.normal(size=(37, 64))
    src_mt = rng.normal(size=(37, 64)) + 1j * rng.normal(size=(37, 64))
    ref_mt = dst_mt + src_mt
    _parallel_add_2d(dst_mt, src_mt, min_bytes=1, max_workers=4)
    assert np.array_equal(dst_mt, ref_mt)

    # Small single-threaded fallback (nrows < 4)
    dst_sm = rng.normal(size=(3, 16)) + 1j * rng.normal(size=(3, 16))
    src_sm = rng.normal(size=(3, 16)) + 1j * rng.normal(size=(3, 16))
    ref_sm = dst_sm + src_sm
    _parallel_add_2d(dst_sm, src_sm, min_bytes=1)
    assert np.array_equal(dst_sm, ref_sm)


# ===========================================================================
# 6. gflat_memory_model (Must-Fix #5.1) & memory_plan ZStore(disk) Reserves (#5.3)
# ===========================================================================


def test_w29f_gflat_memory_model_q_vs_qpad_and_qdiskspill_and_zstore_reserves(monkeypatch):
    """Verify Q vs Q_pad fix at P=256 Q=5, QDiskSpill at 60k Q=33, and ZStore(disk) host reserves."""
    from common.memory_plan import build_gw_memory_plan
    from gw.gflat_memory_model import plan_zeta_route_g

    monkeypatch.delenv("LORRAX_DISK_Q_SPILL", raising=False)
    monkeypatch.delenv("LORRAX_TIER_PIN", raising=False)

    # A) P=256, Q=5: factor_on_face=True must price Q=5 (NOT Q_pad=256 -> no 51x g_tile collapse!)
    mesh256 = NS(shape={"x": 16, "y": 16}, size=256)
    meta_256 = NS(nk_tot=9, nspinor=1, n_rmu=60000, n_rmu_padded=60160, fft_grid=(120, 120, 120))
    f_256 = 16.0 * 5 * 20032 * 60160 / 256.0
    p_face = plan_zeta_route_g(
        meta=meta_256, mesh_xy=mesh256, n_q_selected=5, ngkmax=200000,
        psi_ngkmax=200000, fit_nb=20032, fit_nb_left=1216, n_col=2500, n_s=110,
        budget_gb=63.4, psi_face_bytes=f_256, n_parent=5, orbit_width=4,
        factor_on_face=True, host_budget_bytes=50.0e9, backend="CUDA",
        force_source="resident",
    )
    p_qloc = plan_zeta_route_g(
        meta=meta_256, mesh_xy=mesh256, n_q_selected=5, ngkmax=200000,
        psi_ngkmax=200000, fit_nb=20032, fit_nb_left=1216, n_col=2500, n_s=110,
        budget_gb=63.4, psi_face_bytes=f_256, n_parent=5, orbit_width=4,
        factor_on_face=False, host_budget_bytes=50.0e9, backend="CUDA",
        force_source="resident",
    )
    assert p_face.g_tile >= 20 * p_qloc.g_tile, (
        f"Expected face g_tile ({p_face.g_tile}) >> q-local ({p_qloc.g_tile}) at P=256, Q=5"
    )

    # B) 60k Q=33, P=16, host_budget=50 GB: QDiskSpill recognized so b_host_staged stays True
    #    with bounded b_host_bytes (~4.1 GB, NOT 118.8 GB) and wide 1-q g_tile!
    mesh16 = NS(shape={"x": 4, "y": 4}, size=16)
    meta_60k = NS(nk_tot=64, nspinor=1, n_rmu=60000, n_rmu_padded=60000, fft_grid=(120, 120, 120))
    f_60k = 16.0 * 10 * 5000 * 60000 / 16.0
    p_q33 = plan_zeta_route_g(
        meta=meta_60k, mesh_xy=mesh16, n_q_selected=33, ngkmax=150000,
        psi_ngkmax=150000, fit_nb=5000, fit_nb_left=512, n_col=2000, n_s=90,
        budget_gb=63.4, psi_face_bytes=f_60k, n_parent=10, orbit_width=4,
        factor_on_face=True, host_budget_bytes=50.0e9, backend="CUDA",
    )
    assert p_q33.b_host_staged is True
    assert p_q33.b_host_bytes <= 5.0e9  # 1*M (3.6 GB) + 0.5 GB stage, NOT 33*M (118.8 GB)
    assert p_q33.g_tile >= 4000

    # C) memory_plan includes explicit ZStore(disk) host staging reserve (0.80 GB fit / 0.54 GB V_q)
    ram_251 = 251 * (1024 ** 3)
    pm = build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=60000,
        nspinor=1, mesh_shape=(4, 4), budget_bytes=63.43e9, limit_bytes=75.0e9,
        total_bytes=85.0e9, linalg="distributed", backend="CUDA",
        ngkmax=200000, ng_zeta=200000, fft_grid=(120, 120, 120), kgrid=(3, 3, 1),
        compute_mode="gn_ppm", trs_allowed=True, sys_dim=2, persist_w0=True,
        write_zeta_file=False, restart=False,
        ranks_per_node=4, host_node_total_bytes=ram_251,
    )
    from gw.stage_inventory import HOST_BASE as _HB
    assert "disk-ZStore" in pm.host_policies
    s2 = {s.name: s for s in pm.stages}["2. ISDF zeta & V(q)"]
    assert s2.host_peak_bytes >= _HB + 0.80e9 - 1e6


# ===========================================================================
# 7. ZetaG._contract_v_face_1q_host with V_host as QDiskSpill (Must-Fix #5.2)
# ===========================================================================


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
def test_w29f_contract_v_face_1q_v_host_qdiskspill_parity(tmp_path, monkeypatch, mesh_shape):
    """When B_host is a QDiskSpill, V_host is allocated as QDiskSpill (NOT QHostSpill)
    and matches QHostSpill V_q and shell to < 1e-13."""
    from common.collectives import (
        allocate_q_disk_spill,
        device_put_process_local,
        is_disk_spill,
        release_host_spill,
        restore_q_host_spill,
        spill_to_q_host,
    )
    from isdf.zeta_mubatch import ZetaG, ZStore
    from runtime.padding import padded_axis

    mesh = _mesh(mesh_shape)
    P_ = int(mesh.size)
    Q = 3
    mu_pad = 4 * P_
    b = 2 * P_
    n_batch = mu_pad // b
    n_G = 22
    g_tile = 8
    q_axis = padded_axis(Q, P_, name="q")
    g_axis = padded_axis(n_G, g_tile, name="g")
    rng = np.random.default_rng(29671 + P_)
    sh_row = NamedSharding(mesh, P(None, ("x", "y"), None))
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    Z_full = (rng.normal(size=(Q, mu_pad, g_axis.carrier)) + 1j * rng.normal(size=(Q, mu_pad, g_axis.carrier))) * 0.2
    B_np = (rng.normal(size=(Q, mu_pad, mu_pad)) + 1j * rng.normal(size=(Q, mu_pad, mu_pad))) * 0.25
    v_table = np.abs(rng.normal(size=(Q, n_G))) + 0.5
    ngk = np.full((Q,), n_G, dtype=np.int32)
    gvec = np.zeros((Q, 3, n_G), dtype=np.int32)
    keep = np.stack([np.array([0, 3, n_G - 1], dtype=np.int32) for _ in range(Q)], axis=0)

    def _run_case(use_disk_q: bool):
        monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "1" if use_disk_q else "0")
        st = ZStore(
            mesh=mesh, q_axis=q_axis, mu_pad=mu_pad, g_axis=g_axis, b=b,
            placement="disk", scratch_path=str(tmp_path / f"z_{use_disk_q}_{P_}"),
            n_batch=n_batch,
        )
        for beta in range(n_batch):
            lo, hi = beta * b, (beta + 1) * b
            st.write_batch(beta, device_put_process_local(Z_full[:, lo:hi, :], sh_row), consume_rows=True)
        st.sync()

        B_dev = device_put_process_local(B_np, face_sh)
        if use_disk_q:
            B_spill = allocate_q_disk_spill(
                shape=(Q, mu_pad, mu_pad), dtype=np.complex128, sharding=face_sh,
                tag=f"b_{P_}", scratch_dir=str(tmp_path),
            )
            for iq in range(Q):
                sl = B_dev[iq : iq + 1]
                B_spill.put_async(
                    iq,
                    {sh.device: np.array(sh.data, copy=True) for sh in sl.addressable_shards},
                )
            B_spill.flush(agree=True)
        else:
            B_spill = spill_to_q_host(B_dev, delete=True)

        zg = ZetaG(
            st, mesh=mesh, L_q=B_spill, lu_piv=None,
            solver_kind="rank_truncate", batched_route="auto",
            n_rmu_solve=mu_pad, n_rmu=mu_pad, mu_basis=None,
            ngk_per_q=ngk, gvec_components=gvec,
            path=str(tmp_path / f"out_{use_disk_q}_{P_}.h5"),
        )
        V_out = zg.contract_v(
            v_table, keep=keep, return_host_spill=True, consume_fit_factor=True,
        )
        is_disk_v = is_disk_spill(V_out)
        V_arr = np.asarray(jax.device_get(restore_q_host_spill(V_out)))
        shell_arr = np.asarray(jax.device_get(zg.shell))
        release_host_spill(V_out)
        st.close()
        return is_disk_v, V_arr, shell_arr

    is_disk_ref, V_ref, S_ref = _run_case(False)
    is_disk_got, V_got, S_got = _run_case(True)
    assert is_disk_ref is False
    assert is_disk_got is True, "Expected V_host to be allocated as QDiskSpill when B_host is QDiskSpill"
    assert float(np.max(np.abs(V_got - V_ref))) < 1e-12
    assert float(np.max(np.abs(S_got - S_ref))) < 1e-12


# ===========================================================================
# 8. QDiskSpill Coalesced Diagonal read_diag_sum & add_diag_elements (Fix #6)
# ===========================================================================


def test_w29f_qdiskspill_coalesced_diag_read_and_add_exact(tmp_path, monkeypatch):
    """Coalesced row-strip read_diag_sum & add_diag_elements match exact NumPy reference
    (including unsorted & duplicate entries) with O(1) syscalls instead of O(n_el)."""
    from file_io import _slab_io_contig as contig
    from file_io.slab_io import QDiskSpill

    mesh1 = _mesh((1, 1))
    devs = list(mesh1.local_devices)
    sh1 = NamedSharding(mesh1, P(None, "x", "y"))
    nr, nc = 128, 96
    rng = np.random.default_rng(29681)
    mat = rng.normal(size=(1, nr, nc)) + 1j * rng.normal(size=(1, nr, nc))

    qs = QDiskSpill(
        (1, nr, nc), np.complex128, sh1,
        scratch_dir=str(tmp_path), tag="diag",
    )
    try:
        qs.put_async(0, {devs[0]: mat.copy()})
        qs.flush(agree=False)

        # Unsorted rows + duplicate (r, c) pairs with n_el=64 (> 16 coalesced threshold)
        base_r = np.arange(0, 60, dtype=np.int64)
        base_c = (base_r * 7 + 3) % nc
        r_idx = np.concatenate([base_r[::-1], np.array([5, 5, 19, 42], dtype=np.int64)])
        c_idx = np.concatenate([base_c[::-1], np.array([base_c[5], base_c[5], base_c[19], base_c[42]], dtype=np.int64)])

        pread_cnt = [0]
        pwrite_cnt = [0]
        orig_pread = contig._dispatch_pread_exact
        orig_pwrite = contig._dispatch_pwrite_exact

        def spy_pread(fd, arr, offset, nbytes):
            pread_cnt[0] += 1
            return orig_pread(fd, arr, offset, nbytes)

        def spy_pwrite(fd, arr, offset, nbytes):
            pwrite_cnt[0] += 1
            return orig_pwrite(fd, arr, offset, nbytes)

        monkeypatch.setattr(contig, "_dispatch_pread_exact", spy_pread)
        monkeypatch.setattr(contig, "_dispatch_pwrite_exact", spy_pwrite)

        # 1. Coalesced read_diag_sum
        got_sum = qs.read_diag_sum(0, devs[0], r_idx, c_idx)
        want_sum = float(np.sum(np.real(mat[0, r_idx, c_idx])))
        assert got_sum == pytest.approx(want_sum, abs=1e-13, rel=1e-13)
        assert pread_cnt[0] <= 4, f"Expected coalesced pread (<=4), got {pread_cnt[0]}"

        # 2. Coalesced add_diag_elements (including duplicates!)
        pread_cnt[0] = 0
        pwrite_cnt[0] = 0
        delta = 1.25 - 0.5j
        qs.add_diag_elements(0, devs[0], r_idx, c_idx, delta)
        assert pread_cnt[0] <= 4, f"Expected coalesced pread (<=4), got {pread_cnt[0]}"
        assert pwrite_cnt[0] <= 4, f"Expected coalesced pwrite (<=4), got {pwrite_cnt[0]}"

        ref_mat = mat.copy()
        np.add.at(ref_mat[0], (r_idx, c_idx), delta)
        got_mat = qs.get_slot_host(0, agree=False)[devs[0]]
        assert float(np.max(np.abs(got_mat - ref_mat))) == 0.0

        # 3. Small n_el <= 16 path also remains exact
        r_sm = np.array([1, 7, 13], dtype=np.int64)
        c_sm = np.array([2, 8, 14], dtype=np.int64)
        qs.add_diag_elements(0, devs[0], r_sm, c_sm, -0.75 + 0.25j)
        np.add.at(ref_mat[0], (r_sm, c_sm), -0.75 + 0.25j)
        assert float(np.max(np.abs(qs.get_slot_host(0, agree=False)[devs[0]] - ref_mat))) == 0.0
        assert qs.read_diag_sum(0, devs[0], r_sm, c_sm) == pytest.approx(
            float(np.sum(np.real(ref_mat[0, r_sm, c_sm]))), abs=1e-13, rel=1e-13,
        )
    finally:
        qs.close()
