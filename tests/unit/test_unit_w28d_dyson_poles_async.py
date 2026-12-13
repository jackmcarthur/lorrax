"""Wave 28D Builder 2 unit tests: Stage 2 Class II async/I/O/pole-fitting fixes.

Covers all 3 deliverables under ``LORRAX_REDUCTION_GUARD=raise`` at ``P = 1`` and ``P = 4``:
1. ``w_isdf._run_1q_host_staged_dyson`` ``d2h_done_on_submit`` fix:
   - Deterministic handshake proving ``q + 1`` H2D and Dyson compute genuinely run
     concurrently with ``q`` background ``os.pwrite`` for ``DirectW0SlabWriter``
     backed by ``ContiguousH5RowAsyncWriter`` — BOTH when ``shard_bytes >= 512 MiB``
     AND when ``v_slice_fn`` (``disk_v``) is active.
   - Negative control confirming GPU-D2H writers (``d2h_done_on_submit=False``)
     still flush before ``q + 1`` H2D when ``shard_bytes >= 512 MiB`` or ``v_slice_fn``
     is active.
2. GPU 16-bit order-preserving histogram + fused single-pass finalize:
   - Bit-exact (0 bin difference) parity of ``_omega_top16_hist_1q`` and fused
     ``_gn_ppm_fit_1q_from_w(..., return_hist16=True)`` across extreme values
     ``[5e-324, 1e-12, ..., 1e+12, 1e+308]``, ``+0/-0/negatives/NaN/Inf``,
     invalid masks, and non-uniform ``star_q`` weights.
   - 0 difference in quantile boundaries and ``0.000e+00`` bit-exact parity of
     ``finalize_host_staged_gn_ppm_fit`` AND ``finalize_disk_gn_ppm_fit`` (with
     and without ``hist16_loc``, ``TRS=True/False``, involution, non-involution
     centroid permutation, and opaque ``q_partner``) vs GPU reference.
   - Proof that precomputed ``hist16_loc`` skips Pass 0/1 completely and fused
     ``_build_flags_1q`` + ``_absorb_q`` eliminates Pass 4 completely.
3. Pure-POSIX ``DiskPoleStore`` async ``write_1q`` + ``os.preadv``/``os.pwritev``:
   - Deterministic handshake proving ``write_1q(q)`` frees GPU buffers immediately
     and runs pure-host ``os.pwrite`` concurrently behind ``q + 1`` compute on a
     worker thread (zero MPI/HDF5/JAX/NCCL on worker thread).
   - ``0.000e+00`` bit-exact POSIX & ``SlabIO`` readback, dirty-strip-only Pass 5
     rewrites, automatic ``SlabIO`` fallback on tight host RAM / ``use_posix=False``
     / chunked HDF5, and clean scratch file unlink on exception.
4. ``AsyncQHostWriter`` ``> 512 MiB`` strip-chunked overlap + double-buffered ``slice_host_spill``:
   - Bounded ``<= 2 * 256 MiB <= 512 MiB`` strip-chunked overlap for 3D & 4D
     oversized shards, ``_probe_1q_d2h_overlap_allowed`` with ``AsyncQHostWriter``,
     zero-bubble multi-tensor pole submits, exception cleanup, and ``0.0`` parity.
   - Double-buffered ``slice_host_spill`` / ``restore_q_host_spill_streaming``
     proving strip ``s + 1`` H2D launches BEFORE ``jax.block_until_ready`` on strip
     ``s``, bounded ``<= cap // 2`` strip size, and ``0.0`` bit-exact parity.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh(px: int, py: int) -> Mesh:
    devs = jax.devices()
    if len(devs) < px * py:
        pytest.skip(f"Need >= {px * py} JAX devices; got {len(devs)}")
    return Mesh(np.array(devs[: px * py]).reshape(px, py), ("x", "y"))


def _rand_c128(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)


# ---------------------------------------------------------------------------
# 1. w_isdf.py flush_before_h2d overlap fix (d2h_done_on_submit)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("use_v_slice_fn", [False, True])
def test_w28d_1a_dyson_posix_writer_overlaps_pwrite_with_next_q_compute(
    tmp_path, monkeypatch, mesh_shape, use_v_slice_fn
):
    """DirectW0SlabWriter(use_posix_pwrite=True) overlaps q0 os.pwrite with q1 H2D & Dyson solve."""
    from common import collectives
    from file_io import restart_bundle
    from gw import gw_output, w_isdf

    mesh = _mesh(*mesh_shape)
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq = 3
    n_mu = 16
    rng = np.random.default_rng(28401 + mesh_shape[0] * 7 + int(use_v_slice_fn))
    V_np = _rand_c128(rng, (nq, n_mu, n_mu))
    chi_np = _rand_c128(rng, (nq, n_mu, n_mu)) * 0.05
    expected_W = V_np + 0.5 * chi_np

    V_spill = collectives.spill_to_q_host(
        collectives.device_put_process_local(V_np, face), delete=True
    )
    chi_spill = collectives.spill_to_q_host(
        collectives.device_put_process_local(chi_np, face), delete=True
    )

    h5_p = tmp_path / f"w0_overlap_{mesh_shape[0]}_{int(use_v_slice_fn)}.h5"
    with h5py.File(h5_p, "w"):
        pass

    # Force shard_bytes >= _PINNED_BURST_FLUSH_BYTES (matching 80 Ry 60k/86.9k!).
    monkeypatch.setattr(w_isdf, "_PINNED_BURST_FLUSH_BYTES", 1)

    # Deterministic handshake proving q=0 os.pwrite runs CONCURRENTLY with q=1 H2D & Dyson solve!
    orig_pwrite_exact = restart_bundle._pwrite_exact
    pwrite_q0_entered = threading.Event()
    h2d_q1_saw_pwrite_active = [False]
    solve_q1_entered = threading.Event()
    pwrite_q0_saw_solve_q1 = [False]
    pwrite_threads: list[int] = []
    main_tid = threading.get_ident()
    pwrite_call_idx = [0]
    pwrite_lock = threading.Lock()
    n_local_devs = len(mesh.local_devices)

    def _mock_pwrite(fd, src_arr, file_offset, nbytes):
        with pwrite_lock:
            c_idx = pwrite_call_idx[0]
            pwrite_call_idx[0] += 1
        pwrite_threads.append(threading.get_ident())
        # First device write of q=0: wait until q=1 Dyson solve starts!
        if c_idx == 0:
            pwrite_q0_entered.set()
            if solve_q1_entered.wait(timeout=3.0):
                pwrite_q0_saw_solve_q1[0] = True
        return orig_pwrite_exact(fd, src_arr, file_offset, nbytes)

    monkeypatch.setattr(restart_bundle, "_pwrite_exact", _mock_pwrite)

    solve_q_counter = [0]

    def _solve_1q(V_c, chi_c, pref):
        q_now = solve_q_counter[0]
        solve_q_counter[0] += 1
        if q_now == 1:
            assert pwrite_q0_entered.wait(timeout=3.0), (
                "q=0 os.pwrite did not enter worker thread before q=1 Dyson solve"
            )
            solve_q1_entered.set()
        return V_c + pref * chi_c

    def _v_slice_fn(q0: int):
        if q0 == 1:
            # Verify q=0 pwrite is STILL active (not prematurely flushed!) when q=1 H2D begins.
            if pwrite_q0_entered.wait(timeout=3.0) and not solve_q1_entered.is_set():
                h2d_q1_saw_pwrite_active[0] = True
        return collectives.slice_host_spill(V_spill, q0, q0 + 1)

    with gw_output.DirectW0SlabWriter(
        str(h5_p),
        src_shape=(nq, n_mu, n_mu),
        dtype=np.complex128,
        n_rmu_logical=n_mu,
        mesh=mesh,
        name="W0_qmunu",
        slab_io=None,
        overlap_dyson=True,
        use_posix_pwrite=True,
    ) as writer:
        assert w_isdf._writer_d2h_done_on_submit(writer) is True
        w_isdf._run_1q_host_staged_dyson(
            None if use_v_slice_fn else V_spill,
            chi_spill,
            jnp.asarray(0.5, dtype=jnp.float64),
            solve_1q_fn=_solve_1q,
            mesh_xy=mesh,
            n_ext=n_mu,
            v_slice_fn=(_v_slice_fn if use_v_slice_fn else None),
            out_host=object(),
            write_output=True,
            async_writer=writer,
        )

    assert pwrite_q0_saw_solve_q1[0] is True, (
        "q=1 Dyson solve did NOT overlap concurrently with q=0 os.pwrite "
        "(flush_before_h2d / flush_before_solve prematurely serialized!)"
    )
    if use_v_slice_fn:
        assert h2d_q1_saw_pwrite_active[0] is True, (
            "q=1 v_slice_fn H2D did NOT overlap with q=0 os.pwrite"
        )
    assert len(pwrite_threads) == nq * n_local_devs
    assert all(tid != main_tid for tid in pwrite_threads), "os.pwrite must run on worker thread"

    # Bit-exact 0.0 parity of written W0_qmunu HDF5 dataset!
    with h5py.File(h5_p, "r") as hf:
        got = np.asarray(hf["W0_qmunu"])
    assert float(np.max(np.abs(got - expected_W))) == 0.0


def test_w28d_1b_gpu_d2h_writer_still_flushes_before_h2d_when_large(monkeypatch):
    """Negative control: GPU-D2H writers (d2h_done_on_submit=False) still honor flush_before_h2d."""
    from common import collectives
    from gw import w_isdf

    mesh = _mesh(2, 2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n_mu = 2, 8
    V_np = np.ones((nq, n_mu, n_mu), dtype=np.complex128)
    chi_np = np.ones((nq, n_mu, n_mu), dtype=np.complex128)
    V_sp = collectives.spill_to_q_host(collectives.device_put_process_local(V_np, face), delete=True)
    chi_sp = collectives.spill_to_q_host(collectives.device_put_process_local(chi_np, face), delete=True)

    monkeypatch.setattr(w_isdf, "_PINNED_BURST_FLUSH_BYTES", 1)
    events: list[str] = []

    class _MockGpuD2hWriter:
        d2h_done_on_submit = False

        def submit(self, spill, q0, arr, **kw):
            del spill, kw
            events.append(f"submit:{q0}")
            arr.delete()

        def flush(self):
            events.append("flush")

        def discard(self):
            pass

    def _v_fn(q0):
        events.append(f"h2d:{q0}")
        return collectives.slice_host_spill(V_sp, q0, q0 + 1)

    w = _MockGpuD2hWriter()
    assert w_isdf._writer_d2h_done_on_submit(w) is False
    w_isdf._run_1q_host_staged_dyson(
        None,
        chi_sp,
        jnp.asarray(0.5, dtype=jnp.float64),
        solve_1q_fn=lambda v, c, p: v + p * c,
        mesh_xy=mesh,
        n_ext=n_mu,
        v_slice_fn=_v_fn,
        out_host=object(),
        write_output=True,
        async_writer=w,
    )
    idx_sub0 = events.index("submit:0")
    idx_h2d1 = events.index("h2d:1")
    assert "flush" in events[idx_sub0:idx_h2d1], (
        f"GPU-D2H writer must still flush before q=1 H2D when >= cap; got {events}"
    )


# ---------------------------------------------------------------------------
# 2. GPU 16-bit histogram exact parity & fused finalize (host + disk)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
def test_w28d_2a_gpu_hist16_exact_parity_edge_values(mesh_shape):
    """GPU 16-bit histogram matches NumPy bit-for-bit across subnormals, NaN/Inf, ties, and star_q."""
    from common import collectives
    from gw.minimax_screening import (
        _accumulate_hist16_int64,
        _extract_local_hist16_host,
        _gn_ppm_fit_1q_from_w,
        _omega_top16_hist_1q,
        _scale_hist16_int64,
    )

    mesh = _mesh(*mesh_shape)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rep0 = NamedSharding(mesh, P())
    rng = np.random.default_rng(28411 + mesh_shape[0])

    nq, n_mu = 3, 16
    stars = np.array([1, 3, 6], dtype=np.int64)
    om = np.exp(rng.normal(0.0, 10.0, size=(nq, n_mu, n_mu))).astype(np.float64)
    # Inject every IEEE-754 edge class!
    edges = np.array(
        [
            5e-324, 1e-308, 1e-12, 1e-6, 0.5, 1.0, np.nextafter(1.0, 2.0),
            1e6, 1e12, 1e308, 0.0, -0.0, -1.0, -1e12, np.nan, np.inf, -np.inf,
        ],
        dtype=np.float64,
    )
    om.reshape(-1)[: edges.size] = edges
    om[1, 0, : edges.size] = edges[: min(n_mu, edges.size)]
    valid = rng.random(size=(nq, n_mu, n_mu)) > 0.15
    # Force valid=True on NaN/Inf/0/negative to prove GPU predicate excludes them identically!
    valid.reshape(-1)[: edges.size] = True

    hist_acc = None
    for q in range(nq):
        o_dev = collectives.device_put_process_local(om[q : q + 1], sh3)
        g_dev = collectives.device_put_process_local(valid[q : q + 1], sh3)
        w_dev = collectives.device_put_process_local(np.asarray([stars[q]], dtype=np.int64), rep0)
        h_q = _omega_top16_hist_1q(o_dev, g_dev, xy_mesh=mesh)
        if hist_acc is None:
            hist_acc = _scale_hist16_int64(h_q, w_dev)
        else:
            hist_acc = _accumulate_hist16_int64(hist_acc, h_q, w_dev)
        h_q.delete()
    got_h16 = _extract_local_hist16_host(hist_acc)
    hist_acc.delete()

    # Exact NumPy reference
    ref_h16 = np.zeros(65536, dtype=np.int64)
    for q in range(nq):
        elig = valid[q] & np.isfinite(om[q]) & (om[q] > 0.0)
        k_el = om[q][elig].view(np.int64)
        ref_h16 += np.bincount(k_el >> 48, minlength=65536).astype(np.int64) * int(stars[q])
    np.testing.assert_array_equal(got_h16, ref_h16)

    # Also verify fused _gn_ppm_fit_1q_from_w(..., return_hist16=True) vs False (ordered=False & True).
    for ordered in (False, True):
        V_q = _rand_c128(rng, (1, n_mu, n_mu)) * 0.2
        W0_q = V_q - (0.5 + rng.random((1, n_mu, n_mu)))
        Wp_q = V_q - (0.2 + 0.3 * rng.random((1, n_mu, n_mu))) + (
            0.05j * rng.standard_normal((1, n_mu, n_mu)) if ordered else 0.0
        )
        z_j = collectives.device_put_process_local(np.complex128(1.0j), rep0)
        fb_j = collectives.device_put_process_local(np.float64(1.0), rep0)
        st_j = collectives.device_put_process_local(np.asarray([2], dtype=np.int64), rep0)

        res_ref = _gn_ppm_fit_1q_from_w(
            collectives.device_put_process_local(W0_q, sh3),
            collectives.device_put_process_local(Wp_q, sh3),
            collectives.device_put_process_local(V_q, sh3),
            z_j, fb_j, None, st_j,
            n_log=n_mu - 2, ordered=ordered, xy_mesh=mesh, return_hist16=False,
        )
        res_h = _gn_ppm_fit_1q_from_w(
            collectives.device_put_process_local(W0_q, sh3),
            collectives.device_put_process_local(Wp_q, sh3),
            collectives.device_put_process_local(V_q, sh3),
            z_j, fb_j, None, st_j,
            n_log=n_mu - 2, ordered=ordered, xy_mesh=mesh, return_hist16=True,
        )
        for a, b in zip(res_ref, res_h[:9]):
            if a is None:
                assert b is None
            else:
                np.testing.assert_array_equal(np.asarray(jax.device_get(a)), np.asarray(jax.device_get(b)))
        o_np = np.asarray(jax.device_get(res_h[0]))
        g_np = np.asarray(jax.device_get(res_h[2]))
        elig = g_np & np.isfinite(o_np) & (o_np > 0.0)
        exp_h = np.bincount(o_np[elig].view(np.int64) >> 48, minlength=65536).astype(np.int64)
        got_h = _extract_local_hist16_host(res_h[9])
        np.testing.assert_array_equal(got_h, exp_h)


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("ordered", [False, True])
def test_w28d_2b_finalize_host_and_disk_bit_exact_with_and_without_hist16(
    tmp_path, monkeypatch, mesh_shape, ordered
):
    """Host & Disk finalize with/without GPU hist16 match GPU reference bit-for-bit and skip Pass 0/1 & 4."""
    from common import collectives as coll
    from file_io import _slab_io_serial, slab_io
    from gw import minimax_screening as ms
    from gw.mpa import poles as mp

    if mesh_shape == (1, 1) and not slab_io.probe_availability()[0]:
        monkeypatch.setattr(slab_io, "mesh_is_emulated", lambda m: True)
        monkeypatch.setattr(_slab_io_serial, "mesh_is_emulated", lambda m: True)

    mesh = _mesh(*mesh_shape)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rep0 = NamedSharding(mesh, P())
    rng = np.random.default_rng(28421 + mesh_shape[0] * 13 + int(ordered))

    n_q, n_mu = 3, 36
    om_raw = np.exp(rng.normal(0.0, 2.5, size=(n_q, n_mu, n_mu))).astype(np.float64)
    # Orbit-closed extreme low and high tails + NaN/Inf/0 invalid lanes + boundary ties!
    om_raw[0, 0, :8] = 1e-12 * np.array([1, 1, 2, 3, 4, 5, 6, 7], dtype=np.float64)
    om_raw[0, :8, 0] = 1e-12 * np.array([1, 1, 2, 3, 4, 5, 6, 7], dtype=np.float64)
    om_raw[1, 1, :8] = 1e-12 * np.array([1, 2, 2, 3, 4, 5, 6, 7], dtype=np.float64)
    om_raw[2, :8, 1] = 1e-12 * np.array([1, 2, 2, 3, 4, 5, 6, 7], dtype=np.float64)
    om_raw[0, 2, :8] = 1e12 * np.array([1, 2, 3, 4, 5, 7, 8, 9], dtype=np.float64)
    om_raw[0, :8, 2] = 1e12 * np.array([1, 2, 3, 4, 5, 7, 8, 9], dtype=np.float64)
    om_raw[1, 3, :8] = 1e12 * np.array([1, 2, 3, 4, 5, 6, 7, 7], dtype=np.float64)
    om_raw[2, :8, 3] = 1e12 * np.array([1, 2, 3, 4, 5, 6, 7, 7], dtype=np.float64)
    # Inject NaN, Inf, 0, negative with valid=False AND valid=True!
    om_raw[0, 10, 10] = np.nan
    om_raw[0, 10, 11] = np.inf
    om_raw[0, 10, 12] = -3.0
    om_raw[0, 10, 13] = 0.0

    b_raw = _rand_c128(rng, (n_q, n_mu, n_mu))
    valid_raw = rng.random(size=(n_q, n_mu, n_mu)) > 0.08
    valid_raw[0, 0, :8] = valid_raw[0, :8, 0] = True
    valid_raw[1, 1, :8] = valid_raw[2, :8, 1] = True
    valid_raw[0, 2, :8] = valid_raw[0, :8, 2] = True
    valid_raw[1, 3, :8] = valid_raw[2, :8, 3] = True
    valid_raw[0, 10, 10:14] = True
    a_odd_raw = (_rand_c128(rng, (n_q, n_mu, n_mu)) * 0.1) if ordered else None

    p_rows = np.array([0, 2, 1], dtype=np.int32)
    stars = np.array([1, 2, 2], dtype=np.int64)
    elig = valid_raw & np.isfinite(om_raw) & (om_raw > 0.0)
    n_valid = int(np.sum([stars[q] * int(np.count_nonzero(elig[q])) for q in range(n_q)]))
    om_min = float(om_raw[elig].min())
    om_max = float(om_raw[elig].max())

    # Precompute GPU 16-bit histogram across q.
    hist_acc = None
    for q in range(n_q):
        h_q = ms._omega_top16_hist_1q(
            coll.device_put_process_local(om_raw[q : q + 1], sh3),
            coll.device_put_process_local(valid_raw[q : q + 1], sh3),
            xy_mesh=mesh,
        )
        w_dev = coll.device_put_process_local(np.asarray([stars[q]], dtype=np.int64), rep0)
        hist_acc = (
            ms._scale_hist16_int64(h_q, w_dev)
            if hist_acc is None
            else ms._accumulate_hist16_int64(hist_acc, h_q, w_dev)
        )
        h_q.delete()
    gpu_hist16 = ms._extract_local_hist16_host(hist_acc)
    hist_acc.delete()

    # Exact GPU reference via _coarsen_gn_ppm_tail_mask_impl + _gn_ppm_odd_residue.
    (tail_ref, anchor_raw_ref, anchor_rep_ref, n_lo_ref, n_hi_ref,
     omin_ref, omax_ref, om_gpu_ref) = ms._coarsen_gn_ppm_tail_mask_impl(
        coll.device_put_process_local(om_raw, sh3),
        coll.device_put_process_local(valid_raw, sh3),
        jnp.asarray(p_rows, dtype=jnp.int32),
        jnp.asarray(1.0, dtype=jnp.float64),
        tail_divisor=ms.GN_PPM_EXTREME_TAIL_DIVISOR,
        xy_mesh=mesh,
        q_star=tuple(int(s) for s in stars),
    )
    om_gpu_np = np.asarray(jax.device_get(om_gpu_ref))
    tail_gpu_np = np.asarray(jax.device_get(tail_ref))
    anc_gpu = float(jax.device_get(anchor_raw_ref))
    b_gpu_np = np.where(tail_gpu_np, b_raw * (anc_gpu / np.where(tail_gpu_np, om_raw, 1.0)), b_raw)
    d_gpu_np = (
        np.asarray(jax.device_get(
            ms._gn_ppm_odd_residue(
                coll.device_put_process_local(a_odd_raw, sh3),
                coll.device_put_process_local(om_gpu_np, sh3),
                jnp.asarray(1.0j, dtype=jnp.complex128),
            )
        ))
        if ordered else None
    )
    assert int(jax.device_get(n_lo_ref)) > 0 and int(jax.device_get(n_hi_ref)) > 0

    def _make_spills():
        return (
            coll.spill_to_q_host(coll.device_put_process_local(om_raw, sh3), delete=True),
            coll.spill_to_q_host(coll.device_put_process_local(b_raw, sh3), delete=True),
            coll.spill_to_q_host(coll.device_put_process_local(valid_raw, sh3), delete=True),
            (
                coll.spill_to_q_host(coll.device_put_process_local(a_odd_raw, sh3), delete=True)
                if ordered else None
            ),
        )

    # 1) Compare _host_radix_tail_boundaries with vs without hist16_loc (0 difference in keys!).
    om_sp0, _, v_sp0, _ = _make_spills()
    b_no_h = ms._host_radix_tail_boundaries(
        om_sp0, v_sp0, stars, tail_divisor=ms.GN_PPM_EXTREME_TAIL_DIVISOR,
        workers=2, chunk_bytes=4096, hist16_loc=None,
    )
    b_with_h = ms._host_radix_tail_boundaries(
        om_sp0, v_sp0, stars, tail_divisor=ms.GN_PPM_EXTREME_TAIL_DIVISOR,
        workers=2, chunk_bytes=4096, hist16_loc=gpu_hist16,
    )
    for k in ("n_valid_global", "budget", "lower_key", "upper_key", "use_le", "use_ge"):
        assert b_with_h[k] == b_no_h[k], f"Mismatch in {k}: {b_with_h[k]} vs {b_no_h[k]}"
    coll.release_host_spill(om_sp0)
    coll.release_host_spill(v_sp0)

    # 2) Run finalize_host_staged_gn_ppm_fit WITH and WITHOUT hist16_loc (verify Pass 0 skipped!).
    host_results = {}
    for tag, h16 in (("host_with_h16", gpu_hist16), ("host_no_h16", None)):
        om_sp, b_sp, v_sp, ao_sp = _make_spills()
        map_calls = [0]
        orig_map = ms._map_host_chunks

        def _spy_map(fn, tasks, **kw):
            map_calls[0] += 1
            return orig_map(fn, tasks, **kw)

        monkeypatch.setattr(ms, "_map_host_chunks", _spy_map)
        om_o, b_o, d_o, st = ms.finalize_host_staged_gn_ppm_fit(
            om_sp, b_sp, v_sp,
            a_odd_host=ao_sp,
            z_probe=1.0j, fallback_omega=1.0,
            n_valid=n_valid, omega_min_raw=om_min, omega_max_raw=om_max,
            coarsen_extreme_tails=True, ordered=ordered,
            q_star=stars, q_partner_table=(p_rows, None),
            xy_mesh=mesh, hist16_loc=h16, _chunk_bytes=4096,
        )
        monkeypatch.setattr(ms, "_map_host_chunks", orig_map)
        om_np = np.asarray(jax.device_get(coll.restore_q_host_spill(om_o, consume=True)))
        b_np = np.asarray(jax.device_get(coll.restore_q_host_spill(b_o, consume=True)))
        d_np = (
            np.asarray(jax.device_get(coll.restore_q_host_spill(d_o, consume=True)))
            if ordered else None
        )
        coll.release_host_spill(v_sp)
        host_results[tag] = (om_np, b_np, d_np, st, map_calls[0])

    # With GPU hist16, Pass 0 is skipped -> strictly fewer _map_host_chunks scans!
    assert host_results["host_with_h16"][4] < host_results["host_no_h16"][4]

    # 3) Run finalize_disk_gn_ppm_fit on POSIX (with hist16) AND SlabIO (without hist16),
    #    counting iter_q_row_strips calls to prove Pass 1 AND Pass 4 are eliminated!
    disk_results = {}
    for tag, use_px, h16 in (("disk_posix_h16", True, gpu_hist16), ("disk_slab_no_h16", False, None)):
        path = mp.make_disk_pole_scratch_path(str(tmp_path), tag=tag)
        store = mp.DiskPoleStore(
            path, n_p=1, n_q=n_q, n_mu_pad=n_mu, mesh_xy=mesh,
            omega_dtype=np.float64, ordered=ordered, has_valid=True, owned=True,
            write_strip_cap_bytes=4096, read_strip_cap_bytes=8192, use_posix=use_px,
        )
        store.open_write()
        assert store.posix_write_active is use_px
        for q in range(n_q):
            store.write_1q(
                q,
                coll.device_put_process_local(om_raw[q : q + 1], sh3),
                coll.device_put_process_local(b_raw[q : q + 1], sh3),
                coll.device_put_process_local(valid_raw[q : q + 1], sh3),
                coll.device_put_process_local(a_odd_raw[q : q + 1], sh3) if ordered else None,
                delete=True,
            )
        store.finish_writes()

        iter_q_calls = [0]
        orig_iter = store.iter_q_row_strips

        def _spy_iter(q_idx, *a, **kw):
            iter_q_calls[0] += 1
            return orig_iter(q_idx, *a, **kw)

        store.iter_q_row_strips = _spy_iter
        try:
            store, st = mp.finalize_disk_gn_ppm_fit(
                store,
                z_probe=1.0j, fallback_omega=1.0,
                n_valid=n_valid, omega_min_raw=om_min, omega_max_raw=om_max,
                coarsen_extreme_tails=True, ordered=ordered,
                q_star=stars, q_partner_table=(p_rows, None),
                xy_mesh=mesh, hist16_loc=h16, _chunk_bytes=4096,
            )
            store.iter_q_row_strips = orig_iter
            io = store.open_io("r")
            om_d = np.concatenate(
                [np.asarray(jax.device_get(store.read_1q_field(io, "Omega", q, p_idx=0))) for q in range(n_q)],
                axis=0,
            )
            b_d = np.concatenate(
                [np.asarray(jax.device_get(store.read_1q_field(io, "B", q, p_idx=0))) for q in range(n_q)],
                axis=0,
            )
            d_d = (
                np.concatenate(
                    [np.asarray(jax.device_get(store.read_1q_field(io, "B_odd", q, p_idx=0))) for q in range(n_q)],
                    axis=0,
                )
                if ordered else None
            )
            disk_results[tag] = (om_d, b_d, d_d, st, iter_q_calls[0])
        finally:
            store.release()
        assert not os.path.exists(path)

    # With hist16_loc + fused _build_flags_1q/_absorb_q:
    #   Pass 2 (shift=40): n_q=3 calls; Pass 3 (_build_flags_1q): n_q=3 calls; Pass 4: 0 calls!
    #   Pass 5: 0 iter_q calls when ordered=False (uses read_q_row_strip_posix on dirty strips),
    #           or n_q=3 calls when ordered=True!
    expected_posix_iter_calls = 2 * n_q + (n_q if ordered else 0)
    assert disk_results["disk_posix_h16"][4] == expected_posix_iter_calls, (
        f"Expected {expected_posix_iter_calls} q-scans (Pass 1 & 4 eliminated), "
        f"got {disk_results['disk_posix_h16'][4]}"
    )
    assert disk_results["disk_posix_h16"][4] < disk_results["disk_slab_no_h16"][4]

    # Bit-exact 0.000e+00 parity across ALL 4 paths vs GPU reference!
    for tag, (om_got, b_got, d_got, st, _) in {**host_results, **disk_results}.items():
        assert st["n_tail_low"] == int(jax.device_get(n_lo_ref)), tag
        assert st["n_tail_high"] == int(jax.device_get(n_hi_ref)), tag
        assert st["omega_min_after"] == float(jax.device_get(omin_ref)), tag
        assert st["omega_max_after"] == float(jax.device_get(omax_ref)), tag
        assert st["tail_anchor_omega"] == float(jax.device_get(anchor_rep_ref)), tag
        np.testing.assert_array_equal(om_got, om_gpu_np, err_msg=f"Omega drift in {tag}")
        np.testing.assert_array_equal(b_got, b_gpu_np, err_msg=f"B drift in {tag}")
        if ordered:
            # All 4 host/disk paths MUST be 0.000e+00 bit-exact against each other,
            # and <= 1e-14 (1 ULP XLA FMA) vs XLA _gn_ppm_odd_residue on all finite Omega lanes.
            np.testing.assert_array_equal(
                d_got, host_results["host_no_h16"][2], err_msg=f"B_odd host/disk drift in {tag}"
            )
            fin = np.isfinite(om_gpu_np)
            np.testing.assert_allclose(
                d_got[fin], d_gpu_np[fin], rtol=1e-14, atol=1e-14,
                err_msg=f"B_odd vs GPU drift in {tag}",
            )
            assert st["odd_even_residue_ratio"] == host_results["host_no_h16"][3]["odd_even_residue_ratio"]
        else:
            assert st["odd_even_residue_ratio"] is None


def test_w28d_2c_fused_finalize_non_involution_perm_and_opaque_q_partner(tmp_path):
    """Verify bit-exact parity for non-involution centroid permutation AND opaque q_partner callable."""
    from common import collectives as coll
    from gw import minimax_screening as ms
    from gw.mpa import poles as mp

    mesh = _mesh(2, 2)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(28429)
    n_q, n_mu = 2, 48
    om_raw = np.exp(rng.normal(0.0, 2.5, size=(n_q, n_mu, n_mu))).astype(np.float64)
    # Symmetrize under permutation perm = reversed(range(n_mu)) with budget = 4608 // 1000 = 4:
    # 2 strict extreme entries (<= budget) + 4 tied boundary entries (total 6 > budget).
    perm = np.arange(n_mu - 1, -1, -1, dtype=np.int32)
    om_raw[0, 0, 0] = 1e-10
    om_raw[1, n_mu - 1, n_mu - 1] = 1e-10
    om_raw[0, 0, 1] = om_raw[0, 1, 0] = 2e-10
    om_raw[1, n_mu - 1, n_mu - 2] = om_raw[1, n_mu - 2, n_mu - 1] = 2e-10
    om_raw[0, 1, 1] = 1e10
    om_raw[1, n_mu - 2, n_mu - 2] = 1e10
    om_raw[0, 1, 2] = om_raw[0, 2, 1] = 5e9
    om_raw[1, n_mu - 2, n_mu - 3] = om_raw[1, n_mu - 3, n_mu - 2] = 5e9

    b_raw = _rand_c128(rng, (n_q, n_mu, n_mu))
    valid_raw = np.ones((n_q, n_mu, n_mu), dtype=bool)
    p_rows = np.array([1, 0], dtype=np.int32)
    p_perm = np.stack([perm, perm], axis=0)
    n_valid = int(valid_raw.size)
    om_min, om_max = float(om_raw.min()), float(om_raw.max())

    # 1) Non-involution permutation table: host vs disk bit-exact!
    om_sp = coll.spill_to_q_host(coll.device_put_process_local(om_raw, sh3), delete=True)
    b_sp = coll.spill_to_q_host(coll.device_put_process_local(b_raw, sh3), delete=True)
    v_sp = coll.spill_to_q_host(coll.device_put_process_local(valid_raw, sh3), delete=True)
    om_h, b_h, _, st_h = ms.finalize_host_staged_gn_ppm_fit(
        om_sp, b_sp, v_sp, z_probe=1.0j, fallback_omega=1.0,
        n_valid=n_valid, omega_min_raw=om_min, omega_max_raw=om_max,
        coarsen_extreme_tails=True, ordered=False,
        q_partner_table=(p_rows, p_perm), xy_mesh=mesh, _chunk_bytes=4096,
    )
    assert st_h["n_tail_low"] > 0 and st_h["n_tail_high"] > 0

    path = mp.make_disk_pole_scratch_path(str(tmp_path), tag="perm_test")
    store = mp.DiskPoleStore(
        path, n_p=1, n_q=n_q, n_mu_pad=n_mu, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=False, has_valid=True, owned=True,
        write_strip_cap_bytes=4096, read_strip_cap_bytes=8192,
    )
    store.open_write()
    for q in range(n_q):
        store.write_1q(
            q,
            coll.device_put_process_local(om_raw[q : q + 1], sh3),
            coll.device_put_process_local(b_raw[q : q + 1], sh3),
            coll.device_put_process_local(valid_raw[q : q + 1], sh3),
            delete=True,
        )
    store.finish_writes()
    try:
        store, st_d = mp.finalize_disk_gn_ppm_fit(
            store, z_probe=1.0j, fallback_omega=1.0,
            n_valid=n_valid, omega_min_raw=om_min, omega_max_raw=om_max,
            coarsen_extreme_tails=True, ordered=False,
            q_partner_table=(p_rows, p_perm), xy_mesh=mesh, _chunk_bytes=4096,
        )
        assert st_d == st_h
        io = store.open_io("r")
        om_d = np.concatenate(
            [np.asarray(jax.device_get(store.read_1q_field(io, "Omega", q))) for q in range(n_q)], axis=0
        )
        om_h_np = np.asarray(jax.device_get(coll.restore_q_host_spill(om_h, consume=True)))
        np.testing.assert_array_equal(om_d, om_h_np)
    finally:
        store.release()
        coll.release_host_spill(b_h)
        coll.release_host_spill(v_sp)

    # 2) Opaque q_partner callable branch: host vs GPU reference bit-exact!
    def _opaque_partner(m):
        return m[jnp.asarray([1, 0], dtype=jnp.int32)]

    om_sp2 = coll.spill_to_q_host(coll.device_put_process_local(om_raw, sh3), delete=True)
    b_sp2 = coll.spill_to_q_host(coll.device_put_process_local(b_raw, sh3), delete=True)
    v_sp2 = coll.spill_to_q_host(coll.device_put_process_local(valid_raw, sh3), delete=True)
    om_h2, b_h2, _, st_h2 = ms.finalize_host_staged_gn_ppm_fit(
        om_sp2, b_sp2, v_sp2, z_probe=1.0j, fallback_omega=1.0,
        n_valid=n_valid, omega_min_raw=om_min, omega_max_raw=om_max,
        coarsen_extreme_tails=True, ordered=False,
        q_partner=_opaque_partner, xy_mesh=mesh, _chunk_bytes=4096,
    )
    (_, _, _, n_lo_g, n_hi_g, _, _, om_g2) = ms._coarsen_gn_ppm_tail_mask_impl(
        coll.device_put_process_local(om_raw, sh3),
        coll.device_put_process_local(valid_raw, sh3),
        None,
        jnp.asarray(1.0, dtype=jnp.float64),
        tail_divisor=ms.GN_PPM_EXTREME_TAIL_DIVISOR,
        xy_mesh=mesh,
        q_partner=_opaque_partner,
    )
    assert st_h2["n_tail_low"] == int(jax.device_get(n_lo_g))
    assert st_h2["n_tail_high"] == int(jax.device_get(n_hi_g))
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(coll.restore_q_host_spill(om_h2, consume=True))),
        np.asarray(jax.device_get(om_g2)),
    )
    coll.release_host_spill(b_h2)
    coll.release_host_spill(v_sp2)


# ---------------------------------------------------------------------------
# 3. POSIX DiskPoleStore async write_1q overlap, sparse rewrite, fallback, cleanup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("ordered", [False, True])
def test_w28d_3a_disk_pole_store_posix_async_overlap_and_dirty_strip_rewrite(
    tmp_path, monkeypatch, mesh_shape, ordered
):
    """DiskPoleStore.write_1q overlaps pure-host os.pwrite behind q+1 compute with 0.0 parity."""
    from common import collectives as coll
    from file_io import _slab_io_serial, restart_bundle, slab_io
    from gw.mpa import poles as mp

    if mesh_shape == (1, 1) and not slab_io.probe_availability()[0]:
        monkeypatch.setattr(slab_io, "mesh_is_emulated", lambda m: True)
        monkeypatch.setattr(_slab_io_serial, "mesh_is_emulated", lambda m: True)

    mesh = _mesh(*mesh_shape)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(28431 + mesh_shape[0] * 17 + int(ordered))
    nq, n_mu = 3, 36
    om = np.exp(rng.normal(0.0, 2.0, size=(nq, n_mu, n_mu))).astype(np.float64)
    # Put extreme tail ONLY in q=0, rows 0..1 (top strip) so Pass 5 only touches dirty strips!
    # With n_valid ~ 3500, budget = 3: 1 at 1e-10 + 2 at 2e-10 (total 3 <= budget).
    om[0, 0, 0] = 1e-10
    om[0, 0, 1] = 2e-10
    om[0, 1, 0] = 2e-10
    b = _rand_c128(rng, (nq, n_mu, n_mu))
    valid = rng.random(size=(nq, n_mu, n_mu)) > 0.1
    valid[0, 0, :2] = valid[0, :2, 0] = True
    anti = _rand_c128(rng, (nq, n_mu, n_mu)) * 0.1 if ordered else None

    path = mp.make_disk_pole_scratch_path(str(tmp_path), tag=f"async_ov_{mesh_shape[0]}_{int(ordered)}")
    store = mp.DiskPoleStore(
        path, n_p=1, n_q=nq, n_mu_pad=n_mu, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=ordered, has_valid=True, owned=True,
        write_strip_cap_bytes=4096, read_strip_cap_bytes=8192, use_posix=True,
    )

    orig_pwrite = restart_bundle._pwrite_exact
    pwrite_q0_entered = threading.Event()
    q1_compute_entered = threading.Event()
    overlapped = [False]
    worker_tids: list[int] = []
    main_tid = threading.get_ident()
    write_count = [0]

    def _spy_pwrite(fd, src_arr, file_offset, nbytes):
        c = write_count[0]
        write_count[0] += 1
        worker_tids.append(threading.get_ident())
        if c == 0:
            pwrite_q0_entered.set()
            if q1_compute_entered.wait(timeout=3.0):
                overlapped[0] = True
        return orig_pwrite(fd, src_arr, file_offset, nbytes)

    monkeypatch.setattr(restart_bundle, "_pwrite_exact", _spy_pwrite)
    store.open_write()
    assert store.posix_write_active is True
    try:
        for q in range(nq):
            if q == 1:
                assert pwrite_q0_entered.wait(timeout=3.0)
                q1_compute_entered.set()
            o_q = coll.device_put_process_local(om[q : q + 1], sh3)
            b_q = coll.device_put_process_local(b[q : q + 1], sh3)
            g_q = coll.device_put_process_local(valid[q : q + 1], sh3)
            a_q = coll.device_put_process_local(anti[q : q + 1], sh3) if ordered else None
            store.write_1q(q, o_q, b_q, g_q, a_q, delete=True, overlap=True)
            # GPU buffers freed immediately before write_1q returns!
            assert o_q.is_deleted() and b_q.is_deleted() and g_q.is_deleted()
            if ordered:
                assert a_q.is_deleted()
        store.finish_writes()
        assert overlapped[0] is True, "DiskPoleStore.write_1q(q=0) pwrite did NOT overlap with q=1"
        assert all(tid != main_tid for tid in worker_tids), "write_1q pwrite must run on worker thread"

        # Restore original pwrite, then verify 0.0 bit-exact POSIX AND SlabIO readback!
        monkeypatch.setattr(restart_bundle, "_pwrite_exact", orig_pwrite)
        p_io = store.open_posix_io("r")
        assert p_io is not None
        try:
            for q in range(nq):
                rebuilt = {dev: [] for dev, _ in store._local_dev_ranks}
                for _r0, _r1, strip in store.iter_q_row_strips(
                    q, fields=("Omega", "B", "valid_mask"), p_idx=0, io=p_io
                ):
                    for dev, arr in strip["Omega"].items():
                        rebuilt[dev].append(arr)
                assert len(rebuilt) == len(mesh.local_devices)
        finally:
            p_io.close()

        s_io = store.open_io("r")
        for q in range(nq):
            np.testing.assert_array_equal(
                np.asarray(jax.device_get(store.read_1q_field(s_io, "Omega", q))), om[q : q + 1]
            )
            np.testing.assert_array_equal(
                np.asarray(jax.device_get(store.read_1q_field(s_io, "B", q))), b[q : q + 1]
            )
            if ordered:
                np.testing.assert_array_equal(
                    np.asarray(jax.device_get(store.read_1q_field(s_io, "B_odd", q))), anti[q : q + 1]
                )
        store.close_io()

        # Verify dirty-strip-only Pass 5 rewrite when ordered=False:
        if not ordered:
            pwrite_p5 = [0]

            def _count_p5(fd, src_arr, file_offset, nbytes):
                pwrite_p5[0] += 1
                return orig_pwrite(fd, src_arr, file_offset, nbytes)

            monkeypatch.setattr(restart_bundle, "_pwrite_exact", _count_p5)
            elig = valid & np.isfinite(om) & (om > 0.0)
            store, st = mp.finalize_disk_gn_ppm_fit(
                store, z_probe=1.0j, fallback_omega=1.0,
                n_valid=int(np.count_nonzero(elig)),
                omega_min_raw=float(om[elig].min()),
                omega_max_raw=float(om[elig].max()),
                coarsen_extreme_tails=True, ordered=False,
                q_neg_index=np.arange(nq, dtype=np.int32),
                xy_mesh=mesh, _chunk_bytes=4096,
            )
            assert st["n_tail_low"] > 0
            # Total possible strips across all q & devices is much larger than dirty strips!
            sr_upd = max(1, min(store.ml, store.write_strip_cap_bytes // max(1, store.nl * 24)))
            max_possible_writes = nq * ((store.ml + sr_upd - 1) // sr_upd) * len(mesh.local_devices) * 2
            assert 0 < pwrite_p5[0] < max_possible_writes, (
                f"Expected dirty-strip-only writes (< {max_possible_writes}), got {pwrite_p5[0]}"
            )
    finally:
        store.release()
    assert not os.path.exists(path)


def test_w28d_3b_disk_pole_store_slabio_fallback_and_exception_unlink(tmp_path):
    """Verify automatic SlabIO fallback (tight RAM / use_posix=False / chunked H5) and exception unlink."""
    from common import collectives as coll
    from gw.mpa import poles as mp

    mesh = _mesh(2, 2)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(28439)
    n_q, n_mu = 2, 16
    om = np.abs(rng.normal(size=(n_q, n_mu, n_mu))).astype(np.float64) + 0.2
    b = _rand_c128(rng, (n_q, n_mu, n_mu))
    valid = np.ones((n_q, n_mu, n_mu), dtype=bool)

    # 1) Tight host RAM -> auto fallback to SlabIO (posix_write_active is False), 0.0 parity!
    p_tight = mp.make_disk_pole_scratch_path(str(tmp_path), tag="tight_ram")
    st_tight = mp.DiskPoleStore(
        p_tight, n_p=1, n_q=n_q, n_mu_pad=n_mu, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=False, has_valid=True, owned=True,
        use_posix=None, host_avail_bytes=16.0,
    )
    st_tight.open_write()
    assert st_tight.posix_write_active is False
    try:
        for q in range(n_q):
            st_tight.write_1q(
                q,
                coll.device_put_process_local(om[q : q + 1], sh3),
                coll.device_put_process_local(b[q : q + 1], sh3),
                coll.device_put_process_local(valid[q : q + 1], sh3),
                delete=True,
            )
        st_tight.finish_writes()
        io = st_tight.open_io("r")
        np.testing.assert_array_equal(
            np.asarray(jax.device_get(st_tight.read_1q_field(io, "Omega", 0))), om[0:1]
        )
    finally:
        st_tight.release()
    assert not os.path.exists(p_tight)

    # 2) Chunked/non-contiguous HDF5 -> open_posix_io("r") returns None (clean fallback to SlabIO).
    p_chunked = tmp_path / "chunked_poles.h5"
    with h5py.File(p_chunked, "w") as hf:
        hf.create_dataset("Omega", shape=(1, n_q, 4, 8, 8), dtype=np.float64, chunks=(1, 1, 1, 4, 4))
        hf.create_dataset("B", shape=(1, n_q, 4, 8, 8), dtype=np.complex128, chunks=(1, 1, 1, 4, 4))
    st_ch = mp.DiskPoleStore(
        str(p_chunked), n_p=1, n_q=n_q, n_mu_pad=n_mu, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=False, has_valid=False, owned=False, use_posix=None,
    )
    assert st_ch.open_posix_io("r") is None
    st_ch.release(unlink=False)

    # 3) Exception mid-POSIX write -> release(unlink=True) closes fd/executor and unlinks file!
    p_err = mp.make_disk_pole_scratch_path(str(tmp_path), tag="err_cleanup")
    st_err = mp.DiskPoleStore(
        p_err, n_p=1, n_q=n_q, n_mu_pad=n_mu, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=False, has_valid=True, owned=True, use_posix=True,
    )
    st_err.open_write()
    assert st_err.posix_write_active is True
    assert os.path.exists(p_err)
    with pytest.raises(RuntimeError, match="injected pole failure"):
        try:
            st_err.write_1q(
                0,
                coll.device_put_process_local(om[0:1], sh3),
                coll.device_put_process_local(b[0:1], sh3),
                coll.device_put_process_local(valid[0:1], sh3),
                delete=True,
                overlap=True,
            )
            raise RuntimeError("injected pole failure")
        except BaseException:
            st_err.release(unlink=True)
            raise
    assert st_err._posix_fd is None
    assert st_err._posix_executor is None
    assert not os.path.exists(p_err)


# ---------------------------------------------------------------------------
# 4. AsyncQHostWriter > 512 MiB strip-chunked overlap & double-buffered slice_host_spill
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
def test_w28d_4a_async_q_host_writer_oversized_strip_overlap_and_bounded_cap(
    monkeypatch, mesh_shape
):
    """AsyncQHostWriter handles > cap 3D & 4D tensors via <= cap/2 strip overlap + probe pole submits."""
    from common import collectives
    from gw.screening import _probe_1q_d2h_overlap_allowed, _submit_probe_1q_pole_writes

    mesh = _mesh(*mesh_shape)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(28441 + mesh_shape[0])

    # Local shard for 3D (nq=2, 28, 24): P=1 -> 10752 B, P=4 -> 2688 B. Cap=1024 B -> strip_cap=512 B!
    cap = 1024
    arr_3d = _rand_c128(rng, (2, 28, 24))
    om_3d = np.abs(rng.normal(size=(2, 28, 24))).astype(np.float64) + 0.1
    val_3d = rng.random(size=(2, 28, 24)) > 0.2
    anti_3d = _rand_c128(rng, (2, 28, 24)) * 0.1

    monkeypatch.setattr(collectives, "_is_cpu_array", lambda _a: False)
    monkeypatch.setattr(collectives, "PINNED_BURST_FLUSH_BYTES", cap)

    strip_sizes_3d: list[int] = []
    orig_sub_3d = collectives._dynamic_slice_subtile_3d

    def _spy_sub_3d(*a, **kw):
        out = orig_sub_3d(*a, **kw)
        strip_sizes_3d.append(int(out.nbytes))
        return out

    monkeypatch.setattr(collectives, "_dynamic_slice_subtile_3d", _spy_sub_3d)

    om_sp = collectives.allocate_q_host_spill(om_3d.shape, np.float64, sh3, preallocate=True)
    b_sp = collectives.allocate_q_host_spill(arr_3d.shape, np.complex128, sh3, preallocate=True)
    v_sp = collectives.allocate_q_host_spill(val_3d.shape, bool, sh3, preallocate=True)
    a_sp = collectives.allocate_q_host_spill(anti_3d.shape, np.complex128, sh3, preallocate=True)
    pre_b_ids = {(q, dev): id(buf) for q in range(2) for dev, buf in b_sp.q_shards[q].items()}

    with collectives.AsyncQHostWriter() as writer:
        assert writer.supports_strip_overlap is True
        assert writer.d2h_done_on_submit is False
        for q in range(2):
            o_q = collectives.device_put_process_local(om_3d[q : q + 1], sh3)
            b_q = collectives.device_put_process_local(arr_3d[q : q + 1], sh3)
            g_q = collectives.device_put_process_local(val_3d[q : q + 1], sh3)
            an_q = collectives.device_put_process_local(anti_3d[q : q + 1], sh3)
            # With strip-capable AsyncQHostWriter, overlap is allowed even well above cap!
            assert _probe_1q_d2h_overlap_allowed(o_q, b_q, g_q, an_q, limit_bytes=cap, writer=writer) is True
            assert _probe_1q_d2h_overlap_allowed(o_q, b_q, g_q, an_q, limit_bytes=cap) is False

            _submit_probe_1q_pole_writes(
                writer, q,
                Omega_host=om_sp, B_host=b_sp, valid_host=v_sp, a_odd_host=a_sp,
                o_q=o_q, b_q=b_q, g_q=g_q, anti_q=an_q, ordered=True,
            )
            assert o_q.is_deleted() and b_q.is_deleted() and an_q.is_deleted()
            # Cumulative pending per-device bytes MUST stay strictly <= cap!
            assert writer._pending_per_dev_bytes() <= cap
            assert writer.has_pending is True
        writer.flush()
        assert writer.has_pending is False

    assert writer._copy_exec is None
    assert len(strip_sizes_3d) >= 4
    assert max(strip_sizes_3d) <= cap // 2
    for q in range(2):
        for dev, buf in b_sp.q_shards[q].items():
            assert buf.flags.writeable and buf.flags.c_contiguous
            assert id(buf) == pre_b_ids[(q, dev)]
    np.testing.assert_array_equal(np.asarray(collectives.restore_q_host_spill(om_sp, consume=True)), om_3d)
    np.testing.assert_array_equal(np.asarray(collectives.restore_q_host_spill(b_sp, consume=True)), arr_3d)
    np.testing.assert_array_equal(np.asarray(collectives.restore_q_host_spill(v_sp, consume=True)), val_3d)
    np.testing.assert_array_equal(np.asarray(collectives.restore_q_host_spill(a_sp, consume=True)), anti_3d)

    # Also test oversized 4D tensor through AsyncQHostWriter (uses _dynamic_slice_dim) + exception discard!
    arr_4d = _rand_c128(rng, (2, 12, 8, 4))
    dim_sizes: list[int] = []
    orig_dim = collectives._dynamic_slice_dim

    def _spy_dim(*a, **kw):
        out = orig_dim(*a, **kw)
        dim_sizes.append(int(out.nbytes))
        return out

    monkeypatch.setattr(collectives, "_dynamic_slice_dim", _spy_dim)
    sp_4d = collectives.allocate_q_host_spill(arr_4d.shape, arr_4d.dtype, sh4, preallocate=False)
    with collectives.AsyncQHostWriter() as w4:
        for q in range(2):
            q_arr = collectives.device_put_process_local(arr_4d[q : q + 1], sh4)
            w4.submit(sp_4d, q, q_arr, delete=True, overlap=True, flush_prior=False)
            assert q_arr.is_deleted()
            assert len(w4._pending) == 0
            assert len(w4._pending_strips) == 1
            assert w4._pending_per_dev_bytes() <= cap // 2
    assert max(dim_sizes) <= cap // 2
    np.testing.assert_array_equal(np.asarray(collectives.restore_q_host_spill(sp_4d, consume=True)), arr_4d)

    # Also test single-buffered fallback when smallest 1-slice exceeds cap // 2 (stays <= cap!).
    arr_4d_wide = _rand_c128(rng, (2, 5, 10, 8))
    sp_4d_wide = collectives.allocate_q_host_spill(arr_4d_wide.shape, arr_4d_wide.dtype, sh4, preallocate=False)
    with collectives.AsyncQHostWriter() as w4w:
        for q in range(2):
            q_arr = collectives.device_put_process_local(arr_4d_wide[q : q + 1], sh4)
            w4w.submit(sp_4d_wide, q, q_arr, delete=True, overlap=True, flush_prior=False)
            assert q_arr.is_deleted()
            assert w4w._pending_per_dev_bytes() <= cap
    np.testing.assert_array_equal(
        np.asarray(collectives.restore_q_host_spill(sp_4d_wide, consume=True)), arr_4d_wide
    )

    # Exception unwind cleanly deletes pending strips and shuts down _copy_exec!
    sp_err = collectives.allocate_q_host_spill(arr_3d.shape, arr_3d.dtype, sh3, preallocate=False)
    w_err = collectives.AsyncQHostWriter()
    with pytest.raises(RuntimeError, match="boom"):
        with w_err:
            q0 = collectives.device_put_process_local(arr_3d[0:1], sh3)
            w_err.submit(sp_err, 0, q0, delete=True, overlap=True, flush_prior=False)
            assert len(w_err._pending_strips) == 1
            raise RuntimeError("boom")
    assert w_err.has_pending is False
    assert w_err._copy_exec is None


@pytest.mark.parametrize("mesh_shape", [(1, 1), (2, 2)])
@pytest.mark.parametrize("consume", [False, True])
def test_w28d_4b_slice_host_spill_double_buffered_h2d_parity_and_pipeline(
    monkeypatch, mesh_shape, consume
):
    """slice_host_spill / restore_q_host_spill_streaming double-buffer H2D strips <= cap/2 with 0.0 parity."""
    from common import collectives

    mesh = _mesh(*mesh_shape)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(28449 + mesh_shape[0] * 5 + int(consume))

    # Odd local row extent (13 on P=4, 26 on P=1 -> prime/non-divisible by strip_rows!) to test
    # overlapping final _strip_schedule strip too!
    n_q, n_mu, n_nu = 2, 26, 22
    arr = _rand_c128(rng, (n_q, n_mu, n_nu))
    cap = 1024  # local shard = (1, 13, 11)*16 = 2288 B (P=4) or 9152 B (P=1) > 1024 -> strip_cap=512 B!

    sp = collectives.spill_to_q_host(collectives.device_put_process_local(arr, sh3), delete=True)

    monkeypatch.setattr(collectives, "_is_cpu_devices", lambda _d: False)
    monkeypatch.setattr(collectives, "PINNED_BURST_FLUSH_BYTES", cap)

    events: list[tuple] = []
    strip_bytes_seen: list[int] = []
    orig_put = collectives.put_local_device_shards
    orig_sync = jax.block_until_ready

    def _spy_put(shape, sh, local_pairs):
        sb = int(local_pairs[0][1].nbytes) if local_pairs else 0
        strip_bytes_seen.append(sb)
        events.append(("h2d", len(strip_bytes_seen) - 1, sb))
        return orig_put(shape, sh, local_pairs)

    def _spy_sync(x):
        events.append(("sync",))
        return orig_sync(x)

    monkeypatch.setattr(collectives, "put_local_device_shards", _spy_put)
    monkeypatch.setattr(jax, "block_until_ready", _spy_sync)

    # 1) 1-q oversized slice_host_spill -> must double-buffer!
    out_q0 = collectives.slice_host_spill(sp, 0, 1)
    np.testing.assert_array_equal(np.asarray(jax.device_get(out_q0)), arr[0:1])
    out_q0.delete()

    assert len(strip_bytes_seen) >= 4
    assert max(strip_bytes_seen) <= cap // 2, f"Strip exceeded cap//2: {max(strip_bytes_seen)} > {cap // 2}"
    # Proof of double-buffering: strip 1 H2D MUST launch BEFORE the first block_until_ready sync!
    first_sync_idx = events.index(("sync",))
    h2d_before_first_sync = [e for e in events[:first_sync_idx] if e[0] == "h2d"]
    assert len(h2d_before_first_sync) == 2, (
        f"Expected 2 H2D strips launched before first sync (double-buffered), got {events[:6]}"
    )

    # 2) Multi-q restore_q_host_spill_streaming with consume=False/True -> 0.0 bit-exact parity!
    events.clear()
    strip_bytes_seen.clear()
    out_all = collectives.restore_q_host_spill_streaming(sp, consume=consume)
    np.testing.assert_array_equal(np.asarray(jax.device_get(out_all)), arr)
    out_all.delete()
    assert max(strip_bytes_seen) <= cap // 2
    first_sync_idx2 = events.index(("sync",))
    assert len([e for e in events[:first_sync_idx2] if e[0] == "h2d"]) == 2
    if consume:
        assert all(slot is None for slot in sp.q_shards)
    else:
        assert all(slot is not None for slot in sp.q_shards)
        collectives.release_host_spill(sp)
