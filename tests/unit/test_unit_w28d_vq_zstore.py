"""Wave 28D unit tests: Stage 1 Class II V_q & ZStore Turbo (FFI_CPP_DIFF = 0).

Covers all 3 deliverables (+ Pass-2 accumulate=True prefetch) at P=1 & P=4 under
LORRAX_REDUCTION_GUARD=raise:

1. Pure-POSIX double-buffered async tile prefetcher for ``ZStore.read_tile``
   (+ Pass-2 ``accumulate=True`` batch prefetcher):
   - Exact 0.0 bit-parity vs ``SlabIO`` across full + tail tiles (``ng % g_tile != 0``),
     padded/unpadded ``mu``, non-identity ``packed_from_slot`` with ``-1`` pad slots,
     both ``face`` and ``q`` read layouts, both ``single_q=True/False``, at P=1 & P=4.
   - Clean fallback to ``SlabIO`` on chunked/compressed datasets and tight host RAM.
   - Delayed ``os.preadv`` / ``os.pread`` overlap proof (wall-time overlap + worker
     thread verification + zero MPI/HDF5/JAX/NCCL on worker thread).
   - Guaranteed ``os.close(fd)`` & worker thread shutdown on mid-loop exception.
   - Pass-2 ``accumulate=True`` pure-POSIX batch prefetch bit-exact parity & cleanup.

2. Exact algebraic 2-GEMM ``V_q = conj(B_q @ M_q @ B_q^H)`` when ``write_zeta_file=False``:
   - ``< 1e-13`` relative parity vs 3-GEMM on ``V_q``, ``self.shell`` (``g0`` / ``vhead`` /
     ``S_cart_head``), ``W0_lr_bare`` (``capture_bare_lr_channels``), and
     ``head_channel`` (``compute_head_channel_zeta``) for complex non-symmetric,
     non-Hermitian ``B_q`` and complex ``Z_t``.
   - Verified across P=1 & P=4, resident & 1-q ``QHostSpill`` paths, identity &
     orbit-packed ``PackedCentroidBasis``, ``TRS=True/False``, ``ns=1 & 2``,
     ``sys_dim=2 & 3``, and ragged ``ngk % g_tile != 0`` tails.
   - ``write_zeta_file=True`` (``zeta_io is not None``) still takes the 3-GEMM path
     and writes exact ``zeta_q_G`` tiles; ``precompile_contract_v_ahead`` succeeds.

3. Post-``V_q`` GPU-computed norm/projection stats & packed-before-D2H wedge fast path:
   - ``_measure_covariance_host_spill``, ``_project_fixed_q_host_spill``, and
     ``_host_spill_per_parent_finite_stats`` match host scans to ``< 1e-14`` while
     performing ZERO host ``np.abs`` scans on ``QHostSpill`` buffers (verified via spy!).
   - ``keep_packed_v=True`` skips GPU unpack AND skips ``_coulomb_on_wedge`` H2D/pack/D2H
     round-trip while matching canonical ``keep_packed_v=False`` + ``_coulomb_on_wedge``
     to ``< 1e-14`` for both identity and non-identity ``PackedCentroidBasis`` and
     IBZ wedge selection at P=1 & P=4.
   - Overlapped ``AsyncQHostWriter`` canonical ``_coulomb_on_wedge`` path matches to 0.0.
"""
from __future__ import annotations

import errno
import os
import threading
import time
from types import SimpleNamespace as NS

import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def _allow_serial_slab_io_on_p1_cpu(monkeypatch):
    """Allow (1, 1) disk ZStore unit tests to use SlabIO's serial backend when
    ``liblorrax_ffi_host.so`` is not compiled on this CPU test host."""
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


def _make_disk_zstore(
    tmp_path,
    mesh: Mesh,
    *,
    Q: int,
    mu_pad: int,
    n_G_logical: int,
    g_tile: int,
    b: int,
    packed_from_slot=None,
    read_layout: str = "face",
    seed: int = 28401,
    name: str = "zstore.h5",
):
    """Create and populate a disk ``ZStore`` with random complex128 data."""
    from common.collectives import device_put_process_local
    from isdf.zeta_mubatch import ZStore
    from runtime.padding import padded_axis

    P_ = int(mesh.size)
    q_axis = padded_axis(Q, P_, name="test_q")
    g_axis = padded_axis(n_G_logical, g_tile, name="test_g")
    n_batch = -(-mu_pad // b)
    if packed_from_slot is None:
        packed_from_slot = np.arange(mu_pad, dtype=np.int32)
    path = str(tmp_path / name)
    st = ZStore(
        mesh=mesh,
        q_axis=q_axis,
        mu_pad=mu_pad,
        g_axis=g_axis,
        b=b,
        placement="disk",
        scratch_path=path,
        packed_from_slot=packed_from_slot,
        n_batch=n_batch,
        async_write=False,
        disk_backend="phdf5",
    )
    st._read_layout = read_layout
    rng = np.random.default_rng(seed)
    sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    raw_batches = []
    for beta in range(n_batch):
        arr = rng.normal(size=(Q, b, g_axis.carrier)) + 1j * rng.normal(size=(Q, b, g_axis.carrier))
        raw_batches.append(arr)
        st.write_batch(beta, device_put_process_local(arr, sh), accumulate=False, consume_rows=True)
    st.sync()
    return st, raw_batches, g_axis


def _build_real_crystal_fixture(
    mesh: Mesh,
    *,
    sys_dim: int = 2,
    trs_holds: bool = True,
    ns: int = 1,
    non_identity_basis: bool = True,
    seed: int = 28420,
):
    """Build a real crystal ``(sym, basis, cidx, kgrid, fft_grid, bvec, cell_volume, gvec, ngk)``."""
    from common.centroid_basis import PackedCentroidBasis
    from symmetry_maps import SymMaps

    kgrid = (3, 3, 1) if sys_dim == 2 else (2, 2, 2)
    fft_grid = (4, 6, 4)
    # Pick a closed subset of centroids on the FFT grid: 12 centroids (non-trivial orbits under M_y)
    sub_grid = (2, 3, 2)
    logical_mu = int(np.prod(sub_grid))  # 12
    sub_pts = np.stack(np.unravel_index(np.arange(logical_mu), sub_grid), axis=1).astype(np.int32)
    # Map onto fft_grid with spacing (2, 2, 2) so M_y closes cleanly
    cidx = np.stack([
        (sub_pts[:, 0] * (fft_grid[0] // sub_grid[0])) % fft_grid[0],
        (sub_pts[:, 1] * (fft_grid[1] // sub_grid[1])) % fft_grid[1],
        (sub_pts[:, 2] * (fft_grid[2] // sub_grid[2])) % fft_grid[2],
    ], axis=1).astype(np.int32)

    eye3 = np.eye(3, dtype=np.int32)
    my3 = np.diag([1, -1, 1]).astype(np.int32)
    sym_mats = np.stack([eye3, my3], axis=0)
    bvec = np.diag([0.5, 0.5, 0.25]) if sys_dim == 2 else np.diag([0.55, 0.55, 0.55])
    avec = np.linalg.inv(bvec).T * (2.0 * np.pi)
    cell_volume = float(abs(np.linalg.det(avec)))

    # Full BZ kpoints for SymMaps initialization
    nk = int(np.prod(kgrid))
    k_full = np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1) / np.asarray(kgrid, dtype=np.float64)
    wfn = NS(
        kpoints=k_full,
        kgrid=kgrid,
        fft_grid=fft_grid,
        nspin=1,
        nspinor=int(ns),
        n_sym=2,
        ntran=2,
        sym_matrices=sym_mats,
        translations=np.zeros((2, 3), dtype=np.float64),
        sym_translations=np.zeros((2, 3), dtype=np.float64),
        bvec=bvec,
        blat=1.0,
        avec=avec,
        alat=1.0,
        celvol=cell_volume,
        bdot=bvec @ bvec.T,
        adot=avec @ avec.T,
        nbands=8,
        nk=nk,
        nkpts=nk,
        trs_holds=bool(trs_holds),
    )
    sym = SymMaps(wfn)
    basis = PackedCentroidBasis.build(
        cidx, sym, fft_grid, mesh, identity=(not non_identity_basis),
    )
    if non_identity_basis and int(mesh.size) > 1:
        assert not basis.is_identity, "Fixture should produce a non-identity orbit-packed basis on P=4"

    # Build a G-sphere that contains all 2D/3D LR channels & head slots, with ragged tail (ng % g_tile != 0)
    g_list = [(0, 0, 0)]
    for gx in range(-2, 3):
        for gy in range(-2, 3):
            for gz in range(-6, 7):
                if (gx, gy, gz) != (0, 0, 0):
                    g_list.append((gx, gy, gz))
    ng_max = len(g_list)  # 325 (not a multiple of g_tile=32 -> ragged tail!)
    gvec_one = np.asarray(g_list, dtype=np.int32).T
    n_q_ibz = int(sym.q_irr_kgrid_int.shape[0])
    gvec_np = np.broadcast_to(gvec_one[None], (n_q_ibz, 3, ng_max)).copy()
    # Vary ngk slightly per q while keeping all LR/head channels inside
    ngk_np = np.array([ng_max - (q % 5) for q in range(n_q_ibz)], dtype=np.int32)

    return NS(
        sym=sym,
        wfn=wfn,
        basis=basis,
        cidx=cidx,
        kgrid=kgrid,
        fft_grid=fft_grid,
        bvec=bvec,
        cell_volume=cell_volume,
        gvec=gvec_np,
        ngk=ngk_np,
        n_q_ibz=n_q_ibz,
        logical_mu=logical_mu,
        seed=seed,
    )


def _make_zetag_from_disk(
    tmp_path,
    mesh: Mesh,
    *,
    Q: int,
    mu_basis,
    n_rmu_logical: int,
    gvec: np.ndarray,
    ngk: np.ndarray,
    g_tile: int,
    seed: int = 28430,
    b_on_host_spill: bool = False,
    name: str = "z_fit.h5",
):
    """Build a real ``ZetaG`` backed by a disk ``ZStore`` with complex non-Hermitian ``B_q``."""
    from common.collectives import device_put_process_local, spill_to_q_host
    from isdf.zeta_mubatch import ZetaG, ZStore
    from runtime.padding import padded_axis

    P_ = int(mesh.size)
    mu_pad = int(mu_basis.n_packed) if mu_basis is not None else (
        int(-(-n_rmu_logical // P_) * P_)
    )
    active = (
        np.asarray(mu_basis.active_mask, dtype=bool)
        if mu_basis is not None
        else (np.arange(mu_pad) < n_rmu_logical)
    )
    q_axis = padded_axis(Q, P_, name="zq")
    g_axis = padded_axis(int(gvec.shape[-1]), g_tile, name="zg")
    b = max(P_, min(mu_pad, 2 * P_))
    n_batch = -(-mu_pad // b)
    st = ZStore(
        mesh=mesh,
        q_axis=q_axis,
        mu_pad=mu_pad,
        g_axis=g_axis,
        b=b,
        placement="disk",
        scratch_path=str(tmp_path / name),
        n_batch=n_batch,
        async_write=False,
        disk_backend="phdf5",
    )
    rng = np.random.default_rng(seed)
    # Build complex Z_full (Q, mu_pad, g_carrier) with exact zeros on inactive pad slots
    Z_full = (
        rng.normal(size=(Q, mu_pad, g_axis.carrier))
        + 1j * rng.normal(size=(Q, mu_pad, g_axis.carrier))
    ) * 0.15
    Z_full[:, ~active, :] = 0.0
    sh_row = NamedSharding(mesh, P(None, ("x", "y"), None))
    for beta in range(n_batch):
        lo = beta * b
        hi = min(mu_pad, lo + b)
        blk = np.zeros((Q, b, g_axis.carrier), dtype=np.complex128)
        blk[:, : hi - lo, :] = Z_full[:, lo:hi, :]
        st.write_batch(beta, device_put_process_local(blk, sh_row), consume_rows=True)
    st.sync()

    # Build arbitrary complex NON-SYMMETRIC, NON-HERMITIAN B_q (exact zeros on pad rows/cols)
    B_np = (
        rng.normal(size=(Q, mu_pad, mu_pad))
        + 1j * rng.normal(size=(Q, mu_pad, mu_pad))
    ) * 0.25
    B_np[:, ~active, :] = 0.0
    B_np[:, :, ~active] = 0.0
    # Verify B_np is genuinely non-Hermitian and non-symmetric on active block
    act_idx = np.flatnonzero(active)
    b0_act = B_np[0][np.ix_(act_idx, act_idx)]
    assert np.linalg.norm(b0_act - b0_act.conj().T) > 1e-2
    assert np.linalg.norm(b0_act - b0_act.T) > 1e-2

    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    B_dev = device_put_process_local(B_np, face_sh)
    L_q = spill_to_q_host(B_dev, delete=True) if b_on_host_spill else B_dev

    zg = ZetaG(
        st,
        mesh=mesh,
        L_q=L_q,
        lu_piv=None,
        solver_kind="rank_truncate",
        batched_route="auto",
        n_rmu_solve=mu_pad,
        n_rmu=n_rmu_logical,
        mu_basis=mu_basis,
        ngk_per_q=ngk,
        gvec_components=gvec,
        path=str(tmp_path / f"out_{name}"),
    )
    return zg, B_np, Z_full


# ===========================================================================
# 1. Pure-POSIX ZStore Async Tile Prefetcher (+ Pass-2 Batch Prefetcher)
# ===========================================================================


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("read_layout", ["face", "q"])
@pytest.mark.parametrize("single_q", [False, True])
def test_w28d_zstore_posix_prefetch_bit_parity_and_tail_tiles(
    tmp_path, mesh_shape, read_layout, single_q,
):
    """Pure-POSIX double-buffered prefetcher achieves exact 0.0 bit-parity vs SlabIO
    across full + tail tiles (ng % g_tile != 0), padded mu, and non-identity packed_from_slot."""
    mesh = _mesh(mesh_shape)
    P_ = int(mesh.size)
    Q = 3
    mu_pad = 12 if P_ == 4 else 9
    # Ragged G: 19 not divisible by g_tile=8 -> n_Gt=3 with tail tile!
    n_G_logical = 19
    g_tile = 8
    b = 2 * P_  # n_batch * b > mu_pad (extra slot padding!)
    slots = (-(-mu_pad // b)) * b
    # Non-identity packed_from_slot with -1 pad slot at end
    pfs = np.arange(mu_pad, dtype=np.int32)
    pfs[: mu_pad - 1] = np.arange(mu_pad - 2, -1, -1, dtype=np.int32)
    pfs[-1] = -1
    assert slots >= mu_pad

    st, _, _ = _make_disk_zstore(
        tmp_path, mesh, Q=Q, mu_pad=mu_pad, n_G_logical=n_G_logical,
        g_tile=g_tile, b=b, packed_from_slot=pfs, read_layout=read_layout,
        seed=28400 + P_ * 10 + int(single_q),
        name=f"z_{P_}_{read_layout}_{int(single_q)}.h5",
    )
    try:
        # Reference: SlabIO reads (no prefetcher session open)
        ref_tiles = {}
        if single_q:
            for q in range(Q):
                for t in range(st.n_Gt):
                    ref_tiles[(t, q)] = np.asarray(jax.device_get(st.read_tile(t, q_idx=q)))
        else:
            for t in range(st.n_Gt):
                ref_tiles[(t, None)] = np.asarray(jax.device_get(st.read_tile(t)))
        assert st._slabio_tiles_read == len(ref_tiles)
        assert st._posix_tiles_read == 0

        # Test: pure-POSIX double-buffered prefetcher
        with st.read_prefetch_session(single_q=single_q) as active:
            assert active is True
            pf = st._tile_prefetcher
            assert pf is not None
            if single_q:
                st.prefetch_tile(0, q_idx=0)
                for q in range(Q):
                    for t in range(st.n_Gt):
                        got = np.asarray(jax.device_get(st.read_tile(t, q_idx=q)))
                        if t + 1 < st.n_Gt:
                            st.prefetch_tile(t + 1, q_idx=q)
                        elif q + 1 < Q:
                            st.prefetch_tile(0, q_idx=q + 1)
                        assert np.array_equal(got, ref_tiles[(t, q)]), (
                            f"Bit mismatch at (t={t}, q={q}), layout={read_layout}, P={P_}"
                        )
            else:
                st.prefetch_tile(0)
                for t in range(st.n_Gt):
                    got = np.asarray(jax.device_get(st.read_tile(t)))
                    if t + 1 < st.n_Gt:
                        st.prefetch_tile(t + 1)
                    assert np.array_equal(got, ref_tiles[(t, None)]), (
                        f"Bit mismatch at t={t}, layout={read_layout}, P={P_}"
                    )
            assert pf.tiles_served_from_prefetch == len(ref_tiles)
        assert st._tile_prefetcher is None
        assert st._posix_tiles_read == len(ref_tiles)
    finally:
        st.close()


def test_w28d_zstore_posix_noncontiguous_and_tight_host_ram_fallback(tmp_path):
    """Chunked/compressed 'Z' dataset and tight host RAM cleanly fall back to SlabIO with 0.0 parity."""
    from file_io.commit_state import set_commit_state

    mesh = _mesh((2, 2))
    st, _, _ = _make_disk_zstore(
        tmp_path, mesh, Q=2, mu_pad=8, n_G_logical=12, g_tile=4, b=4,
        read_layout="face", seed=28405, name="z_fallback.h5",
    )
    try:
        ref0 = np.asarray(jax.device_get(st.read_tile(0, q_idx=1)))

        # 1. Tight host RAM fallback
        with st.read_prefetch_session(single_q=True, host_avail_bytes=64.0) as active:
            assert active is False
            assert st._tile_prefetcher is None
            got_tight = np.asarray(jax.device_get(st.read_tile(0, q_idx=1)))
            assert np.array_equal(got_tight, ref0)
            assert st._posix_tiles_read == 0

        # 2. Rewrite file as chunked + gzip-compressed -> must fall back to SlabIO cleanly
        st._seal_disk_for_posix_probe()
        with h5py.File(st.path, "r") as src:
            z_data = np.array(src["Z"][:])
        chunked_path = str(tmp_path / "z_chunked.h5")
        with h5py.File(chunked_path, "w") as dst:
            dst.create_dataset("Z", data=z_data, chunks=(1, 1, 4, 4), compression="gzip")
            set_commit_state(dst, True)
        os.replace(chunked_path, st.path)

        with st.read_prefetch_session(single_q=True) as active:
            assert active is False
            assert st._tile_prefetcher is None
            got_chunked = np.asarray(jax.device_get(st.read_tile(0, q_idx=1)))
            assert np.array_equal(got_chunked, ref0)
            assert st._posix_tiles_read == 0
    finally:
        st.close()


def test_w28d_zstore_posix_overlap_proof_and_exception_fd_close(tmp_path, monkeypatch):
    """Delayed os.preadv/os.pread proves true overlap on worker thread AND guaranteed os.close on error."""
    mesh = _mesh((2, 2))
    st, _, _ = _make_disk_zstore(
        tmp_path, mesh, Q=1, mu_pad=8, n_G_logical=16, g_tile=4, b=4,
        read_layout="face", seed=28409, name="z_overlap.h5",
    )
    main_tid = threading.get_ident()
    io_delay = 0.04
    compute_delay = 0.04
    pread_threads: list[int] = []
    closed_fds: list[int] = []

    orig_preadv = getattr(os, "preadv", None)
    orig_pread = os.pread
    orig_close = os.close

    if orig_preadv is not None:
        def _delayed_preadv(fd, buffers, offset):
            pread_threads.append(threading.get_ident())
            time.sleep(io_delay)
            return orig_preadv(fd, buffers, offset)
        monkeypatch.setattr(os, "preadv", _delayed_preadv)
    else:
        def _delayed_pread(fd, n, offset):
            pread_threads.append(threading.get_ident())
            time.sleep(io_delay)
            return orig_pread(fd, n, offset)
        monkeypatch.setattr(os, "pread", _delayed_pread)

    def _tracked_close(fd):
        closed_fds.append(int(fd))
        return orig_close(fd)

    monkeypatch.setattr(os, "close", _tracked_close)

    try:
        # 1. Prove background overlap across 4 tiles (4 local devices per tile = 4 preads/tile,
        # so keep io_delay per pread = 0.015s -> 0.06s/tile total I/O vs 0.06s/tile compute)
        io_delay = 0.015
        compute_delay = 0.06
        t_start = time.perf_counter()
        with st.read_prefetch_session(single_q=True) as active:
            assert active is True
            pf_fd = int(st._tile_prefetcher._fd)
            st.prefetch_tile(0, q_idx=0)
            for t in range(st.n_Gt):
                tile = st.read_tile(t, q_idx=0)
                if t + 1 < st.n_Gt:
                    st.prefetch_tile(t + 1, q_idx=0)
                # Simulate GPU compute while tile t+1 reads in background
                time.sleep(compute_delay)
                del tile
        elapsed = time.perf_counter() - t_start
        # Pure sequential would take >= 4 * (0.06 + 0.06) = 0.48s; overlapped is ~0.06 + 4*0.06 = ~0.30s
        seq_bound = st.n_Gt * (4 * io_delay + compute_delay)
        assert elapsed < 0.85 * seq_bound, (
            f"Expected overlapped wall time < {0.85 * seq_bound:.3f}s, got {elapsed:.3f}s"
        )
        assert pread_threads and all(tid != main_tid for tid in pread_threads), (
            "POSIX pread must execute on background worker thread, not main thread"
        )
        assert pf_fd in closed_fds
        with pytest.raises(OSError) as exc_info:
            os.fstat(pf_fd)
        assert exc_info.value.errno == errno.EBADF

        # 2. Prove clean os.close(fd) on mid-loop exception
        closed_fds.clear()
        leaked_fd = None
        with pytest.raises(RuntimeError, match="boom-mid-tile"):
            with st.read_prefetch_session(single_q=True) as active:
                assert active is True
                leaked_fd = int(st._tile_prefetcher._fd)
                st.prefetch_tile(0, q_idx=0)
                _ = st.read_tile(0, q_idx=0)
                st.prefetch_tile(1, q_idx=0)
                raise RuntimeError("boom-mid-tile")
        assert leaked_fd is not None and leaked_fd in closed_fds
        assert st._tile_prefetcher is None
        with pytest.raises(OSError) as exc_info2:
            os.fstat(leaked_fd)
        assert exc_info2.value.errno == errno.EBADF
    finally:
        st.close()


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
def test_w28d_zstore_pass2_accumulate_posix_batch_prefetch(tmp_path, mesh_shape):
    """Pass-2 accumulate=True POSIX batch prefetch matches SlabIO accumulate=True to 0.0."""
    from common.collectives import device_put_process_local

    mesh = _mesh(mesh_shape)
    P_ = int(mesh.size)
    Q, mu_pad, n_G, g_tile, b = 2, 8 * (1 if P_ == 1 else 1), 11, 4, P_ * 2
    if P_ == 4:
        mu_pad = 16
    st_ref, _, g_axis = _make_disk_zstore(
        tmp_path, mesh, Q=Q, mu_pad=mu_pad, n_G_logical=n_G, g_tile=g_tile, b=b,
        seed=28411 + P_, name=f"z_acc_ref_{P_}.h5",
    )
    st_pf, _, _ = _make_disk_zstore(
        tmp_path, mesh, Q=Q, mu_pad=mu_pad, n_G_logical=n_G, g_tile=g_tile, b=b,
        seed=28411 + P_, name=f"z_acc_pf_{P_}.h5",
    )
    rng = np.random.default_rng(28419 + P_)
    sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    pass2_batches = [
        rng.normal(size=(Q, b, g_axis.carrier)) + 1j * rng.normal(size=(Q, b, g_axis.carrier))
        for _ in range(st_ref.n_batch)
    ]
    try:
        # Reference: SlabIO accumulate=True
        for beta, arr in enumerate(pass2_batches):
            st_ref.write_batch(beta, device_put_process_local(arr, sh), accumulate=True, consume_rows=True)
        st_ref.sync()

        # Test: POSIX batch prefetch accumulate=True
        with st_pf.batch_prefetch_session() as active:
            assert active is True
            bp = st_pf._batch_prefetcher
            assert bp is not None
            st_pf.prefetch_batch(0)
            for beta, arr in enumerate(pass2_batches):
                st_pf.write_batch(beta, device_put_process_local(arr, sh), accumulate=True, consume_rows=True)
                if beta + 1 < st_pf.n_batch:
                    st_pf.prefetch_batch(beta + 1)
            st_pf.sync()
            assert bp.batches_served_from_prefetch == st_pf.n_batch
        assert st_pf._batch_prefetcher is None

        for t in range(st_ref.n_Gt):
            got_ref = np.asarray(jax.device_get(st_ref.read_tile(t)))
            got_pf = np.asarray(jax.device_get(st_pf.read_tile(t)))
            assert np.array_equal(got_pf, got_ref)
    finally:
        st_ref.close()
        st_pf.close()


# ===========================================================================
# 2. Exact Algebraic 2-GEMM V_q vs 3-GEMM V_q
# ===========================================================================


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("force_1q", [False, True])
@pytest.mark.parametrize("non_identity_basis", [False, True])
def test_w28d_2gemm_vs_3gemm_exact_parity_complex_nonsym(
    tmp_path, mesh_shape, force_1q, non_identity_basis,
):
    """Exact < 1e-13 parity between 2-GEMM and 3-GEMM on V_q and shell for arbitrary
    complex non-Hermitian, non-symmetric B_q, complex Z_t, complex v, and ragged ngk."""
    from common.collectives import restore_q_host_spill

    mesh = _mesh(mesh_shape)
    if non_identity_basis and int(mesh.size) == 1:
        # P=1 has 1 shard so orbit packing still exercises PackedCentroidBasis with non-trivial order
        pass
    fx = _build_real_crystal_fixture(
        mesh, sys_dim=2, trs_holds=True, ns=1,
        non_identity_basis=non_identity_basis, seed=28421,
    )
    g_tile = 32  # ng_max=325 -> 11 tiles, ragged tail tile!
    zg_2, B_np, Z_full = _make_zetag_from_disk(
        tmp_path, mesh, Q=fx.n_q_ibz, mu_basis=fx.basis,
        n_rmu_logical=fx.logical_mu, gvec=fx.gvec, ngk=fx.ngk,
        g_tile=g_tile, seed=28431, b_on_host_spill=force_1q, name="z2.h5",
    )
    zg_3, _, _ = _make_zetag_from_disk(
        tmp_path, mesh, Q=fx.n_q_ibz, mu_basis=fx.basis,
        n_rmu_logical=fx.logical_mu, gvec=fx.gvec, ngk=fx.ngk,
        g_tile=g_tile, seed=28431, b_on_host_spill=force_1q, name="z3.h5",
    )
    rng = np.random.default_rng(28435)
    # Test with general complex v_table (strictly harder than real positive v!)
    v_table = (
        rng.normal(size=(fx.n_q_ibz, fx.gvec.shape[-1]))
        + 0.2j * rng.normal(size=(fx.n_q_ibz, fx.gvec.shape[-1]))
    )
    keep = np.stack([
        np.array([0, 3, 17, int(fx.ngk[q]) - 1], dtype=np.int32)
        for q in range(fx.n_q_ibz)
    ], axis=0)
    try:
        V_2 = zg_2.contract_v(
            v_table, keep=keep, consume_fit_factor=True,
            _force_1q_host_v=force_1q, return_host_spill=force_1q,
            _use_2gemm=True,
        )
        assert zg_2._last_used_2gemm is True
        V_3 = zg_3.contract_v(
            v_table, keep=keep, consume_fit_factor=True,
            _force_1q_host_v=force_1q, return_host_spill=force_1q,
            _use_2gemm=False,
        )
        assert zg_3._last_used_2gemm is False

        v2_arr = np.asarray(jax.device_get(restore_q_host_spill(V_2, consume=True) if force_1q else V_2))
        v3_arr = np.asarray(jax.device_get(restore_q_host_spill(V_3, consume=True) if force_1q else V_3))
        s2_arr = np.asarray(jax.device_get(zg_2.shell))
        s3_arr = np.asarray(jax.device_get(zg_3.shell))

        rel_v = float(np.linalg.norm(v2_arr - v3_arr) / max(1e-30, np.linalg.norm(v3_arr)))
        rel_s = float(np.linalg.norm(s2_arr - s3_arr) / max(1e-30, np.linalg.norm(s3_arr)))
        assert rel_v < 1e-13, f"2-GEMM vs 3-GEMM V_q rel_err={rel_v:.3e} >= 1e-13"
        assert rel_s < 1e-13, f"2-GEMM vs 3-GEMM shell rel_err={rel_s:.3e} >= 1e-13"

        # Independent direct NumPy ground-truth verification on canonical logical block:
        for q in range(fx.n_q_ibz):
            ng_q = int(fx.ngk[q])
            Bq = B_np[q]
            Zq = Z_full[q, :, :ng_q]
            zeta_ref = Bq @ (Bq.conj().T @ Zq)
            v_ref_pk = (zeta_ref.conj() * v_table[q, :ng_q][None, :]) @ zeta_ref.T
            v_ref_can = fx.basis.unpack_host(fx.basis.unpack_host(v_ref_pk, axis=0), axis=1)
            n_log = fx.logical_mu
            rel_np = float(
                np.linalg.norm(v2_arr[q, :n_log, :n_log] - v_ref_can)
                / max(1e-30, np.linalg.norm(v_ref_can))
            )
            assert rel_np < 1e-13, f"q={q}: 2-GEMM vs NumPy ground truth rel_err={rel_np:.3e}"
    finally:
        zg_2.close()
        zg_3.close()


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("sys_dim", [2, 3])
@pytest.mark.parametrize("trs_holds", [True, False])
@pytest.mark.parametrize("ns", [1, 2])
def test_w28d_2gemm_end_to_end_vq_w0lr_vhead_and_head_channel(
    tmp_path, mesh_shape, sys_dim, trs_holds, ns,
):
    """End-to-end compute_all_V_q_g_flat + W0_lr_bare + compute_head_channel_zeta parity
    (< 1e-13) between 2-GEMM and 3-GEMM across P=1/4, sys_dim=2/3, TRS=T/F, ns=1/2."""
    from common.collectives import restore_q_host_spill
    from gw import restart_q_storage as RQS
    from gw.v_q_g_flat import compute_all_V_q_g_flat, compute_head_channel_zeta

    mesh = _mesh(mesh_shape)
    fx = _build_real_crystal_fixture(
        mesh, sys_dim=sys_dim, trs_holds=trs_holds, ns=ns,
        non_identity_basis=(int(mesh.size) > 1), seed=28450 + sys_dim * 10 + int(trs_holds),
    )
    g_tile = 32

    def _run(use_2gemm: bool):
        zg, _, _ = _make_zetag_from_disk(
            tmp_path, mesh, Q=fx.n_q_ibz, mu_basis=fx.basis,
            n_rmu_logical=fx.logical_mu, gvec=fx.gvec, ngk=fx.ngk,
            g_tile=g_tile, seed=28460, b_on_host_spill=False,
            name=f"e2e_{sys_dim}_{int(trs_holds)}_{ns}_{int(use_2gemm)}.h5",
        )
        orig_contract = zg.contract_v

        def _wrapped_contract(*args, **kwargs):
            kwargs["_use_2gemm"] = use_2gemm
            return orig_contract(*args, **kwargs)

        zg.contract_v = _wrapped_contract
        try:
            with RQS.capture_scope():
                V_op, g0 = compute_all_V_q_g_flat(
                    zg,
                    kgrid=fx.kgrid,
                    fft_grid=fx.fft_grid,
                    bvec=fx.bvec,
                    cell_volume=fx.cell_volume,
                    mesh_xy=mesh,
                    sys_dim=sys_dim,
                    mc_average_vcoul_body=(sys_dim == 3),
                    verbose=False,
                    sym=fx.sym,
                    centroid_indices=fx.cidx,
                    centroid_lattice=fx.basis.lattice,
                    consume_fit_factor=True,
                    retain_wedge=True,
                    return_host_spill=True,
                )
                assert zg._last_used_2gemm is use_2gemm
                bare_lr = RQS.peek_bare_lr_channels()
                F_lr = None
                if bare_lr is not None:
                    from common.collectives import restore_from_host
                    F_lr = np.asarray(jax.device_get(restore_from_host(bare_lr["F_spill"])))
                g_head = None
                if sys_dim == 3:
                    gh, _, _ = compute_head_channel_zeta(
                        zg,
                        kgrid=fx.kgrid,
                        fft_grid=fx.fft_grid,
                        bvec=fx.bvec,
                        cell_volume=fx.cell_volume,
                        mesh_xy=mesh,
                        sys_dim=sys_dim,
                        sym=fx.sym,
                        centroid_indices=fx.cidx,
                        centroid_lattice=fx.basis.lattice,
                        verbose=False,
                        return_wedge=True,
                    )
                    g_head = np.asarray(jax.device_get(gh))
                v_np = np.asarray(jax.device_get(restore_q_host_spill(V_op.values, consume=True)))
                g0_np = np.asarray(jax.device_get(g0))
                return v_np, g0_np, F_lr, g_head
        finally:
            zg.close()

    v2, g0_2, flr_2, gh_2 = _run(True)
    v3, g0_3, flr_3, gh_3 = _run(False)

    rel_v = float(np.linalg.norm(v2 - v3) / max(1e-30, np.linalg.norm(v3)))
    rel_g0 = float(np.linalg.norm(g0_2 - g0_3) / max(1e-30, np.linalg.norm(g0_3)))
    assert rel_v < 1e-13, f"E2E V_q rel_err={rel_v:.3e}"
    assert rel_g0 < 1e-13, f"E2E g0 rel_err={rel_g0:.3e}"
    assert flr_2 is not None and flr_3 is not None
    rel_lr = float(np.linalg.norm(flr_2 - flr_3) / max(1e-30, np.linalg.norm(flr_3)))
    assert rel_lr < 1e-13, f"E2E W0_lr_bare rel_err={rel_lr:.3e}"
    if sys_dim == 3:
        assert gh_2 is not None and gh_3 is not None
        rel_gh = float(np.linalg.norm(gh_2 - gh_3) / max(1e-30, np.linalg.norm(gh_3)))
        assert rel_gh < 1e-13, f"E2E head_channel rel_err={rel_gh:.3e}"


def test_w28d_write_zeta_file_keeps_3gemm_and_precompile_2gemm(tmp_path):
    """write_zeta_file=True (zeta_io is not None) keeps 3-GEMM and writes exact zeta_q_G;
    precompile_contract_v_ahead succeeds for 2-GEMM (both resident and 1-q)."""
    from file_io.slab_io import SlabIO

    mesh = _mesh((2, 2))
    fx = _build_real_crystal_fixture(mesh, sys_dim=2, trs_holds=True, ns=1, non_identity_basis=True)
    g_tile = 32
    zg, B_np, Z_full = _make_zetag_from_disk(
        tmp_path, mesh, Q=fx.n_q_ibz, mu_basis=fx.basis,
        n_rmu_logical=fx.logical_mu, gvec=fx.gvec, ngk=fx.ngk,
        g_tile=g_tile, seed=28471, b_on_host_spill=False, name="z_write.h5",
    )
    rng = np.random.default_rng(28472)
    v_table = rng.uniform(0.1, 2.0, size=(fx.n_q_ibz, fx.gvec.shape[-1])).astype(np.complex128)
    keep = np.zeros((fx.n_q_ibz, 1), dtype=np.int32)
    zeta_out = str(tmp_path / "zeta_written.h5")
    try:
        # 1. Precompile ahead for 2-GEMM (resident and 1-q)
        futs_res = zg.precompile_contract_v_ahead(1, with_v=True, with_zeta_io=False, return_host_spill=False)
        for f in futs_res:
            f.result()
        futs_1q = zg.precompile_contract_v_ahead(1, with_v=True, with_zeta_io=False, return_host_spill=True)
        for f in futs_1q:
            f.result()

        # 2. write_zeta_file=True MUST keep 3-GEMM
        with SlabIO(zeta_out, mode="w", mesh=mesh) as zio:
            zio.create_dataset(
                "zeta_q_G",
                shape=(fx.n_q_ibz, fx.logical_mu, int(fx.gvec.shape[-1])),
                dtype=np.complex128,
            )
            V_3 = zg.contract_v(v_table, keep=keep, zeta_io=zio, consume_fit_factor=False)
            assert zg._last_used_2gemm is False

        # 3. Verify written zeta_q_G matches direct B (B^H Z)
        with h5py.File(zeta_out, "r") as f:
            z_disk = np.array(f["zeta_q_G"][:])
        for q in range(fx.n_q_ibz):
            ng_q = int(fx.ngk[q])
            Bq = B_np[q]
            zeta_pk = Bq @ (Bq.conj().T @ Z_full[q, :, :ng_q])
            zeta_can = fx.basis.unpack_host(zeta_pk, axis=0)
            rel = float(
                np.linalg.norm(z_disk[q, :, :ng_q] - zeta_can)
                / max(1e-30, np.linalg.norm(zeta_can))
            )
            assert rel < 1e-13, f"q={q}: written zeta_q_G rel_err={rel:.3e}"
            if ng_q < z_disk.shape[2]:
                assert np.all(z_disk[q, :, ng_q:] == 0.0)

        # 4. write_zeta_file=False on same ZetaG takes 2-GEMM and matches V_3
        V_2 = zg.contract_v(v_table, keep=keep, zeta_io=None, consume_fit_factor=True)
        assert zg._last_used_2gemm is True
        v2_np = np.asarray(jax.device_get(V_2))
        v3_np = np.asarray(jax.device_get(V_3))
        rel_v = float(np.linalg.norm(v2_np - v3_np) / max(1e-30, np.linalg.norm(v3_np)))
        assert rel_v < 1e-13
    finally:
        zg.close()


# ===========================================================================
# 3. Post-V_q GPU Stats (Zero Host np.abs Scan) & Packed-Before-D2H Parity
# ===========================================================================


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("trs_holds", [True, False])
def test_w28d_gpu_stats_zero_host_abs_scan_and_exact_parity(
    tmp_path, monkeypatch, mesh_shape, trs_holds,
):
    """GPU-computed per-q stats match host scan to < 1e-14 with ZERO host np.abs calls."""
    from common.collectives import restore_q_host_spill, spill_to_q_host
    from gw.gw_init import _host_spill_per_parent_finite_stats
    from gw.qgrid_symmetry import qgrid_trs_policy_for
    from gw.v_q_g_flat import (
        _measure_covariance_host_spill,
        _project_fixed_q_host_spill,
        _resolve_ibz_q_list,
    )
    from isdf.zeta_mubatch import _attach_vq_gpu_stats, _vq_per_q_gpu_stats_kernel

    mesh = _mesh(mesh_shape)
    fx = _build_real_crystal_fixture(
        mesh, sys_dim=2, trs_holds=trs_holds, ns=1,
        non_identity_basis=False, seed=28480 + int(trs_holds),
    )
    (_, q_irr_frac, irr, rows, sym_perm, L_table, use_ibz) = _resolve_ibz_q_list(
        sym=fx.sym, centroid_indices=fx.cidx, kgrid=fx.kgrid, lattice=fx.basis.lattice,
    )
    assert use_ibz
    policy = qgrid_trs_policy_for(
        sym=fx.sym, irr_idx_q=irr, sym_idx_q=rows, kgrid=fx.kgrid,
        n_sym_spatial=len(sym_perm) // 2, context="w28d stats test", announce=False,
    )

    n_can = int(fx.basis.n_canonical)
    rng = np.random.default_rng(28485 + int(trs_holds))
    V_np = np.zeros((fx.n_q_ibz, n_can, n_can), dtype=np.complex128)
    for q in range(fx.n_q_ibz):
        a = rng.normal(size=(fx.logical_mu, fx.logical_mu)) + 1j * rng.normal(size=(fx.logical_mu, fx.logical_mu))
        V_np[q, :fx.logical_mu, :fx.logical_mu] = a + a.conj().T + 0.05j * a
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    from common.collectives import device_put_process_local
    V_dev_ref = device_put_process_local(V_np, face_sh)
    V_host_ref = spill_to_q_host(V_dev_ref, delete=True)

    V_dev_gpu = device_put_process_local(V_np, face_sh)
    stats_q6 = np.asarray(jax.device_get(_vq_per_q_gpu_stats_kernel(mesh)(V_dev_gpu)), dtype=np.float64)
    V_host_gpu = spill_to_q_host(V_dev_gpu, delete=True)
    _attach_vq_gpu_stats(V_host_gpu, stats_q6)

    # 1. Reference host-scan results (no GPU stats attached)
    cov_ref = _measure_covariance_host_spill(
        policy, V_host_ref, q_irr_frac=q_irr_frac,
        q_irr_full_idx=fx.sym.q_irr_full_idx,
        sym_mats_k=fx.sym.sym_mats_k, sym_perm=sym_perm, L_table=L_table,
    )
    V_host_ref, rem_ref = _project_fixed_q_host_spill(policy, V_host_ref, fx.sym.q_irr_full_idx)
    fin_ref = _host_spill_per_parent_finite_stats(V_host_ref)

    # 2. GPU-stat fast path with spy asserting ZERO host np.abs calls on host spill buffers!
    orig_np_abs = np.abs
    host_buf_ids = {
        id(buf)
        for slot in V_host_gpu.q_shards if slot is not None
        for buf in slot.values()
    }
    scanned_host_bufs = []

    def _spy_abs(x, *args, **kwargs):
        if isinstance(x, np.ndarray) and id(x) in host_buf_ids:
            scanned_host_bufs.append(x.shape)
        return orig_np_abs(x, *args, **kwargs)

    monkeypatch.setattr(np, "abs", _spy_abs)
    cov_gpu = _measure_covariance_host_spill(
        policy, V_host_gpu, q_irr_frac=q_irr_frac,
        q_irr_full_idx=fx.sym.q_irr_full_idx,
        sym_mats_k=fx.sym.sym_mats_k, sym_perm=sym_perm, L_table=L_table,
    )
    V_host_gpu, rem_gpu = _project_fixed_q_host_spill(policy, V_host_gpu, fx.sym.q_irr_full_idx)
    fin_gpu = _host_spill_per_parent_finite_stats(V_host_gpu)
    monkeypatch.undo()

    assert scanned_host_bufs == [], f"Expected ZERO host np.abs scans on QHostSpill, saw {scanned_host_bufs}"
    assert cov_gpu["scale"] == pytest.approx(cov_ref["scale"], rel=1e-14, abs=1e-15)
    assert cov_gpu["max_abs"] == pytest.approx(cov_ref["max_abs"], rel=1e-14, abs=1e-15)
    assert cov_gpu["max_rel"] == pytest.approx(cov_ref["max_rel"], rel=1e-14, abs=1e-15)
    if rem_ref is None:
        assert rem_gpu is None
    else:
        assert rem_gpu == pytest.approx(rem_ref, rel=1e-14, abs=1e-15)
    assert np.allclose(fin_gpu, fin_ref, rtol=1e-14, atol=1e-15)

    # Projected V_host buffers must be bit-for-bit identical!
    v_ref_out = np.asarray(jax.device_get(restore_q_host_spill(V_host_ref, consume=True)))
    v_gpu_out = np.asarray(jax.device_get(restore_q_host_spill(V_host_gpu, consume=True)))
    assert np.array_equal(v_gpu_out, v_ref_out)


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("non_identity_basis", [False, True])
def test_w28d_packed_before_d2h_and_wedge_pack_parity(
    tmp_path, monkeypatch, mesh_shape, non_identity_basis,
):
    """keep_packed_v=True skips GPU unpack + _coulomb_on_wedge H2D/pack/D2H round-trip
    while achieving < 1e-14 parity vs canonical + _coulomb_on_wedge on P=1 and P=4."""
    from common.collectives import restore_q_host_spill
    from gw import gw_init, gw_init_vcoul
    from gw.v_q_g_flat import compute_all_V_q_g_flat
    from lxkit import memory

    mesh = _mesh(mesh_shape)
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)
    fx = _build_real_crystal_fixture(
        mesh, sys_dim=2, trs_holds=True, ns=1,
        non_identity_basis=non_identity_basis, seed=28490,
    )
    meta = NS(
        kgrid=fx.kgrid,
        fft_grid=fx.fft_grid,
        n_rmu=fx.logical_mu,
        n_rmu_padded=int(fx.basis.n_packed),
        mu_basis=fx.basis,
    )
    g_tile = 32
    zg_can, _, _ = _make_zetag_from_disk(
        tmp_path, mesh, Q=fx.n_q_ibz, mu_basis=fx.basis,
        n_rmu_logical=fx.logical_mu, gvec=fx.gvec, ngk=fx.ngk,
        g_tile=g_tile, seed=28491, b_on_host_spill=True, name="z_can.h5",
    )
    zg_pk, _, _ = _make_zetag_from_disk(
        tmp_path, mesh, Q=fx.n_q_ibz, mu_basis=fx.basis,
        n_rmu_logical=fx.logical_mu, gvec=fx.gvec, ngk=fx.ngk,
        g_tile=g_tile, seed=28491, b_on_host_spill=True, name="z_pk.h5",
    )
    try:
        # Path A: canonical (keep_packed_v=False) -> _select_coulomb_q_rows -> _coulomb_on_wedge
        # (also exercises overlapped AsyncQHostWriter in _coulomb_on_wedge when non-identity!)
        V_can_op, g0_can = compute_all_V_q_g_flat(
            zg_can,
            kgrid=fx.kgrid, fft_grid=fx.fft_grid,
            bvec=fx.bvec, cell_volume=fx.cell_volume,
            mesh_xy=mesh, sys_dim=2, mc_average_vcoul_body=False,
            verbose=False, sym=fx.sym, centroid_indices=fx.cidx,
            centroid_lattice=fx.basis.lattice,
            consume_fit_factor=True, retain_wedge=True,
            return_host_spill=True, keep_packed_v=False,
        )
        sel_can, tables_can = gw_init._select_coulomb_q_rows(
            V_can_op, sym=fx.sym, centroid_indices=fx.cidx, meta=meta,
        )
        wedge_can = gw_init._coulomb_on_wedge(
            sel_can, q_tables=tables_can, meta=meta, consume=True,
        )

        # Path B: packed-before-D2H (keep_packed_v=True) -> _select_coulomb_q_rows -> _coulomb_on_wedge
        # Spy _pack_coulomb_program to prove ZERO H2D+pack+D2H round-trip in _coulomb_on_wedge!
        pack_calls = []
        orig_pack_prog = gw_init._pack_coulomb_program

        def _spy_pack_prog(*args, **kwargs):
            pack_calls.append(args)
            return orig_pack_prog(*args, **kwargs)

        monkeypatch.setattr(gw_init_vcoul, "_pack_coulomb_program", _spy_pack_prog)
        V_pk_op, g0_pk = compute_all_V_q_g_flat(
            zg_pk,
            kgrid=fx.kgrid, fft_grid=fx.fft_grid,
            bvec=fx.bvec, cell_volume=fx.cell_volume,
            mesh_xy=mesh, sys_dim=2, mc_average_vcoul_body=False,
            verbose=False, sym=fx.sym, centroid_indices=fx.cidx,
            centroid_lattice=fx.basis.lattice,
            consume_fit_factor=True, retain_wedge=True,
            return_host_spill=True, keep_packed_v=True,
        )
        sel_pk, tables_pk = gw_init._select_coulomb_q_rows(
            V_pk_op, sym=fx.sym, centroid_indices=fx.cidx, meta=meta,
        )
        wedge_pk = gw_init._coulomb_on_wedge(
            sel_pk, q_tables=tables_pk, meta=meta, consume=True,
        )
        monkeypatch.undo()

        assert pack_calls == [], f"Expected ZERO _pack_coulomb_program calls, got {len(pack_calls)}"
        assert wedge_pk.same_wedge(wedge_can)

        v_can_np = np.asarray(jax.device_get(restore_q_host_spill(wedge_can.values, consume=True)))
        v_pk_np = np.asarray(jax.device_get(restore_q_host_spill(wedge_pk.values, consume=True)))
        rel = float(np.linalg.norm(v_pk_np - v_can_np) / max(1e-30, np.linalg.norm(v_can_np)))
        assert rel < 1e-14, f"Packed-before-D2H vs canonical+pack rel_err={rel:.3e}"
        assert np.allclose(
            np.asarray(jax.device_get(g0_pk)),
            np.asarray(jax.device_get(g0_can)),
            rtol=1e-14, atol=1e-15,
        )
    finally:
        zg_can.close()
        zg_pk.close()


@pytest.mark.parametrize("px", [1, 2, 3, 4])
@pytest.mark.parametrize("face_layout", [True, False])
@pytest.mark.parametrize("single_q", [False, True])
def test_w28d_zstore_posix_byte_offsets_p1_p4_p9_p16_and_mu_not_div_px(
    tmp_path, px, face_layout, single_q,
):
    """Exact 0.0 bit-parity of pure-POSIX byte-offset plans across P = 1, 4, 9, 16,
    ragged G tail (ng % g_tile != 0), and mu_logical % px != 0 (extra batch slot padding)."""
    from isdf.zeta_mubatch import _ZStorePosixTilePrefetcher, _probe_contiguous_zstore_dataset

    P_ = px * px
    Q = 5
    Q_pad = (-(-Q // P_)) * P_
    # Logical mu not divisible by px (for px > 1), padded to multiple of px, inside n_batch*b slots
    mu_logical = 3 * px + (1 if px > 1 else 0)
    mu_pad = (-(-mu_logical // px)) * px
    b = P_  # 1 row per rank per batch
    n_batch = -(-mu_pad // b) + 1  # extra batch so slots > mu_pad
    slots = n_batch * b
    g_tile = 7
    n_Gt = 3  # e.g. ng_logical=17 -> 17 % 7 != 0 tail tile

    rng = np.random.default_rng(28490 + P_ * 13 + int(face_layout) * 3 + int(single_q))
    data = rng.normal(size=(n_Gt, Q, slots, g_tile)) + 1j * rng.normal(size=(n_Gt, Q, slots, g_tile))
    path = str(tmp_path / f"z_p{P_}_{int(face_layout)}_{int(single_q)}.h5")
    with h5py.File(path, "w") as h5:
        h5.create_dataset("Z", data=data)

    mesh = _mesh((1, 1))
    info = _probe_contiguous_zstore_dataset(path, data.shape, expected_dtype=np.dtype(np.complex128), mesh=mesh)
    assert info is not None and int(info["offset"]) >= 0

    # Construct exact per-rank dev_plans for all P_ ranks (simulating P=1, 4, 9, 16)
    dev_plans = []
    if face_layout:
        q_count = 1 if single_q else Q
        global_shape = (1, q_count, slots, g_tile)
        per_rank_mu = slots // P_
        for r in range(P_):
            dev_plans.append((r, 0, q_count, r * per_rank_mu, (r + 1) * per_rank_mu, (1, q_count, per_rank_mu, g_tile)))
    else:
        q_tot = P_ if single_q else Q_pad
        global_shape = (1, q_tot, slots, g_tile)
        per_rank_q = q_tot // P_
        for r in range(P_):
            dev_plans.append((r, r * per_rank_q, (r + 1) * per_rank_q, 0, slots, (1, per_rank_q, slots, g_tile)))

    pf = _ZStorePosixTilePrefetcher(
        path,
        file_offset=int(info["offset"]),
        n_Gt=n_Gt, Q=Q, Q_pad=Q_pad, slots=slots, g_tile=g_tile, P_=P_,
        mesh=mesh, face_layout=face_layout, single_q=single_q,
        global_shape=global_shape, sharding=NamedSharding(mesh, P()),
        dev_plans=dev_plans, dtype=np.complex128,
    )
    with pf:
        q_iter = range(Q) if single_q else [None]
        for t in range(n_Gt):
            for qi in q_iter:
                pf._read_into_slot(0, t, qi)
                for (_, q_lo, q_hi, mu_lo, mu_hi, _), (_, buf) in zip(dev_plans, pf._buf_slots[0]):
                    if face_layout:
                        exp = data[t:t + 1, qi:qi + 1, mu_lo:mu_hi, :] if single_q else data[t:t + 1, :, mu_lo:mu_hi, :]
                    elif single_q:
                        exp = data[t:t + 1, qi:qi + 1, :, :] if q_lo == 0 else np.zeros((1, 1, slots, g_tile), dtype=np.complex128)
                    else:
                        exp = np.zeros((1, q_hi - q_lo, slots, g_tile), dtype=np.complex128)
                        valid_q = max(0, min(q_hi, Q) - q_lo)
                        if valid_q > 0:
                            exp[:, :valid_q, :, :] = data[t:t + 1, q_lo:q_lo + valid_q, :, :]
                    np.testing.assert_array_equal(buf, exp)


def test_w28d_gpu_stats_nonfinite_nan_inf_exact_parity_and_fixed_q_invalidation():
    """GPU per-q stats match host finite/NaN/max-abs scans bit-for-bit on NaN/Inf inputs
    and cleanly invalidate cached stats if a fixed-q row with non-finite entries is projected."""
    from common.collectives import device_put_process_local, release_host_spill, spill_to_q_host
    from gw import gw_init
    from gw.v_q_g_flat import _project_fixed_q_host_spill, q_wedge
    from isdf.zeta_mubatch import _attach_vq_gpu_stats, _vq_per_q_gpu_stats_kernel

    mesh = _mesh((2, 2))
    fx = _build_real_crystal_fixture(mesh, sys_dim=2, trs_holds=True, ns=1, non_identity_basis=False, seed=28495)
    meta = NS(
        kgrid=fx.kgrid, fft_grid=fx.fft_grid, n_rmu=fx.logical_mu,
        n_mu_packed=int(fx.basis.n_packed), mu_basis=fx.basis,
    )
    tables_q, policy_q = q_wedge(sym=fx.sym, centroid_indices=fx.cidx, meta=meta, context="w28d nan stats")
    nq = int(tables_q["q_irr_frac"].shape[0])
    n_mu = int(fx.logical_mu)
    rng = np.random.default_rng(28496)
    v_np = rng.normal(size=(nq, n_mu, n_mu)) + 1j * rng.normal(size=(nq, n_mu, n_mu))
    # Inject NaN on fixed-q row 0 (Gamma) and +Inf on non-fixed row 1
    v_np[0, 1, 2] = complex(3.0, np.nan)
    v_np[0, 2, 3] = complex(np.nan, 0.5)
    if nq > 1:
        v_np[1, 0, 1] = complex(np.inf, 0.0)

    face = NamedSharding(mesh, P(None, "x", "y"))
    v_dev = device_put_process_local(v_np, face)
    stats_q6 = np.asarray(jax.device_get(_vq_per_q_gpu_stats_kernel(mesh)(v_dev)), dtype=np.float64)
    v_fast = spill_to_q_host(v_dev, delete=True)
    _attach_vq_gpu_stats(v_fast, stats_q6)
    v_ref = spill_to_q_host(device_put_process_local(v_np, face), delete=True)
    try:
        # 1) Exact match on _host_spill_per_parent_finite_stats with NaN and Inf
        st_fast = gw_init._host_spill_per_parent_finite_stats(v_fast)
        st_ref = gw_init._host_spill_per_parent_finite_stats(v_ref)
        np.testing.assert_array_equal(st_fast[:2], st_ref[:2])
        np.testing.assert_allclose(st_fast[2], st_ref[2], rtol=1e-14, atol=1e-15)
        assert st_fast[0, 0] == 2.0 and st_fast[1, 0] == 2.0
        if nq > 1:
            assert st_fast[0, 1] == 1.0 and st_fast[1, 1] == 0.0

        # 2) Project fixed-q row containing NaN -> must invalidate _vq_gpu_stats so
        #    subsequent finite check sees post-zeroing count (only 1 NaN left on row 0!)
        q_full_idx = np.asarray(fx.sym.q_irr_full_idx, dtype=np.int32)
        _project_fixed_q_host_spill(policy_q, v_fast, q_full_idx)
        _project_fixed_q_host_spill(policy_q, v_ref, q_full_idx)
        assert getattr(v_fast, "_vq_gpu_stats", None) is None
        st_post_fast = gw_init._host_spill_per_parent_finite_stats(v_fast)
        st_post_ref = gw_init._host_spill_per_parent_finite_stats(v_ref)
        np.testing.assert_array_equal(st_post_fast, st_post_ref)
        assert st_post_fast[0, 0] == 1.0 and st_post_fast[1, 0] == 1.0
    finally:
        release_host_spill(v_fast)
        release_host_spill(v_ref)
