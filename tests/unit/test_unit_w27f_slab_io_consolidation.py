"""Wave 27F Phase A unit tests: SlabIO consolidation & adaptive chunk sizing (4-device CPU).

Covers:
1. Adaptive chunk-sizing policy (``adaptive_chunk_bytes`` & ``descend_inner_axis_plan``):
   read scaling 64 -> 256 MiB/rank, write 64 MiB/rank cap, 1D shard non-division by
   ``p_pres`` at P=16/64, and inner-axis descent for > 512 MiB single atomic objects.
2. Generalized ``sharded_strip`` (normal, transposed ``P(None,'y','x')``, 4D
   ``P(None,'x',None,'y')``, partially replicated ``P(None,'y',None)``) and
   ``lead_as_is`` exact round-trips on a 4-device 2x2 CPU mesh.
3. ``SlabIO(mode="w", expected_bytes=...)`` Lustre prestriping and
   ``_announce_read_layout`` DVS large-read (>= 512 MiB) warning.
4. ``bse_io._can_use_slab_io`` fix for ``probe_availability()[0]`` (no ``.ok`` crash).
5. ``absorption_common.load_eigenvectors_h5`` chunked, inner-axis-descended
   (``nk`` / ``nc`` / ``nv``), and ``SlabIO`` exact parity with zero monolithic reads.
6. All-rank serial ``h5py.File`` MDS-storm and handle-churn elimination in
   ``wfn_loader.WfnLoader``, ``file_io.mpa_store.PoleReader``, and
   ``gw.v_q_bispinor.compute_V_q_bispinor_g_flat_to_h5`` (counting real opens).
7. ``file_io.qe2wfn`` adaptive ``O_DIRECT`` chunk scaling up to 1 GiB and
   per-k ``O_DIRECT`` fallback bit-exact parity.
"""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

# Import runtime BEFORE numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh2x2() -> Mesh:
    devs = np.asarray(jax.devices("cpu"))
    if devs.size < 4:
        pytest.skip(f"needs 4 CPU devices (2x2 mesh), got {devs.size}")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


def _rand_c128(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)


# ---------------------------------------------------------------------------
# 1. Adaptive chunk sizing, 1D non-division by p_pres, & >512 MiB descent
# ---------------------------------------------------------------------------


def test_adaptive_chunk_sizing_regimes_1d_non_division_and_inner_axis_descent():
    from file_io.slab_io import adaptive_chunk_bytes, descend_inner_axis_plan

    MiB = 1 << 20
    GiB = 1 << 30

    # Small Si 4x4x4 (P=4, 160 MiB/r, 16x4M): ~40 MiB/rank.
    d_small = adaptive_chunk_bytes(
        op="read", local_bytes=160 * MiB, row_bytes=64 << 10,
        nranks=4, stripe_count=16, stripe_unit=4 * MiB,
    )
    assert not d_small.descend_inner_axis
    assert d_small.chunk_bytes == 40 * MiB

    # Medium 8x8 40 Ry (P=16, 1.94 GiB/r, 64x4M): 128 MiB/rank.
    d_med = adaptive_chunk_bytes(
        op="read", local_bytes=int(1.94 * GiB), row_bytes=1 * MiB,
        nranks=16, stripe_count=64, stripe_unit=4 * MiB,
    )
    assert not d_med.descend_inner_axis
    assert d_med.chunk_bytes == 128 * MiB

    # Large 8x8 80 Ry (P=16, 7.03 GiB/r, 64x4M): read scales to 256 MiB/rank,
    # write stays at safe Phase A 64 MiB/rank staging cap.
    d_read = adaptive_chunk_bytes(
        op="read", local_bytes=int(7.03 * GiB), row_bytes=2 * MiB,
        nranks=16, stripe_count=64, stripe_unit=4 * MiB,
    )
    d_write = adaptive_chunk_bytes(
        op="write", local_bytes=int(7.03 * GiB), row_bytes=2 * MiB,
        nranks=16, stripe_count=64, stripe_unit=4 * MiB,
    )
    assert not d_read.descend_inner_axis and d_read.chunk_bytes == 256 * MiB
    assert not d_write.descend_inner_axis and d_write.chunk_bytes == 64 * MiB

    # Low-P wide stripe (P=4, 271 GiB/r, 128x4M): full 256 MiB/rank (1 GiB wave).
    d_lowp = adaptive_chunk_bytes(
        op="read", local_bytes=271 * GiB, row_bytes=55 * MiB,
        nranks=4, stripe_count=128, stripe_unit=4 * MiB,
    )
    assert not d_lowp.descend_inner_axis and d_lowp.chunk_bytes == 256 * MiB

    # 1D shard at P=16 and P=64: NEVER divide chunk budget by p_pres!
    for p_world in (16, 64):
        d_1d_r = adaptive_chunk_bytes(
            op="read", local_bytes=4 * GiB, row_bytes=800 << 10,
            nranks=p_world, stripe_count=128, stripe_unit=4 * MiB,
            is_1d_sharded=True,
        )
        d_1d_w = adaptive_chunk_bytes(
            op="write", local_bytes=4 * GiB, row_bytes=800 << 10,
            nranks=p_world, stripe_count=128, stripe_unit=4 * MiB,
            is_1d_sharded=True,
        )
        assert d_1d_r.chunk_bytes == 256 * MiB
        assert d_1d_w.chunk_bytes == 64 * MiB

    # Tight memory headroom clamps deterministically on stripe_unit boundary.
    d_tight = adaptive_chunk_bytes(
        op="read", local_bytes=4 * GiB, row_bytes=1 * MiB,
        nranks=16, stripe_count=64, stripe_unit=4 * MiB,
        min_rank_room=96 * MiB,
    )
    assert d_tight.chunk_bytes == 96 * MiB

    # Extreme single atomic object (> 512 MiB): 797 MiB SOC WFN band & 1.36 GB BSE eig.
    d_soc = adaptive_chunk_bytes(
        op="read", local_bytes=16 * GiB, row_bytes=797 * MiB,
        nranks=16, stripe_count=128, stripe_unit=4 * MiB,
    )
    assert d_soc.descend_inner_axis is True
    ax_k, k_len, k_bytes = descend_inner_axis_plan(
        (100, 16, 2, 1_630_000), 16, d_soc.chunk_bytes, outer_axis=0, min_inner_axis=1,
    )
    assert ax_k == 1 and 1 <= k_len < 16 and k_bytes <= d_soc.chunk_bytes

    d_bse = adaptive_chunk_bytes(
        op="read", local_bytes=200 * (1360 * MiB), row_bytes=1360 * MiB,
        nranks=1, stripe_count=64, stripe_unit=4 * MiB,
    )
    assert d_bse.descend_inner_axis is True
    ax_nk, nk_len, nk_bytes = descend_inner_axis_plan(
        (200, 1296, 256, 256), 16, d_bse.chunk_bytes, outer_axis=0, min_inner_axis=1,
    )
    assert ax_nk == 1 and 1 <= nk_len < 1296 and nk_bytes <= d_bse.chunk_bytes


# ---------------------------------------------------------------------------
# 2. Generalized sharded_strip & lead_as_is route planning + 2x2 round-trips
# ---------------------------------------------------------------------------


def test_sharded_strip_and_lead_as_is_routes_and_exact_roundtrip():
    from common.collectives import device_put_process_local, gather_to_host
    from file_io import _slab_io_ffi as sff

    mesh = _mesh2x2()

    # Large 2D faces (both normal and transposed) route to sharded_strip, NOT None.
    for spec, want_axes in (
        (P(None, "x", "y"), ("x", "y")),
        (P(None, "y", "x"), ("y", "x")),
    ):
        w_plan = sff._write_route(
            (1, 16384, 16384), (1, 16380, 16380), spec, 16, mesh, (1, 16380, 16380),
        )
        r_plan = sff._file_order_read_plan(
            (1, 16384, 16384), (1, 16380, 16380), spec, 16, mesh, (1, 16380, 16380),
        )
        assert isinstance(w_plan, tuple) and w_plan[0] == "sharded_strip" and w_plan[4] == want_axes
        assert isinstance(r_plan, tuple) and r_plan[0] == "sharded_strip" and r_plan[4] == want_axes
        # Adaptive read strip must be strictly larger than Phase A 64 MiB write strip.
        assert r_plan[2] > w_plan[2]

    # Large 1D shard P(None, ('x','y'), None) with leading Q axis routes to lead_as_is
    # (zero collectives, never divided by p_pres).
    w_1d = sff._write_route(
        (5, 16384, 8192), (5, 16380, 8192), P(None, ("x", "y"), None), 16, mesh, (5, 16380, 8192),
    )
    r_1d = sff._file_order_read_plan(
        (5, 16384, 8192), (5, 16380, 8192), P(None, ("x", "y"), None), 16, mesh, (5, 16380, 8192),
    )
    assert isinstance(w_1d, tuple) and w_1d[0] == "lead_as_is" and w_1d[1] == 1
    assert isinstance(r_1d, tuple) and r_1d[0] == "lead_as_is" and r_1d[1] == 1

    # End-to-end exact numerical roundtrip of _sharded_strip_take <-> _sharded_strip_insert
    # across 2D normal, 2D transposed, 4D psi_parent_y, and partially replicated layouts
    # (including ragged valid_shape and ml % strip_rows != 0!).
    rng = np.random.default_rng(27001)
    cases = [
        ("2d_xy_ragged", (2, 20, 16), (2, 17, 13), P(None, "x", "y"), 1, 4, 1, ("x", "y")),
        ("2d_yx_transposed", (2, 20, 16), (2, 18, 15), P(None, "y", "x"), 1, 4, 1, ("y", "x")),
        ("4d_psi_xy", (2, 20, 2, 12), (2, 19, 2, 11), P(None, "x", None, "y"), 1, 4, 2, ("x", "y")),
        ("2d_y_replicated_x", (2, 20, 10), (2, 17, 9), P(None, "y", None), 1, 4, 1, ("y", "x")),
    ]
    for label, shape, vshape, spec, k, strip_rows, lead, file_axes in cases:
        full_ref = np.zeros(shape, dtype=np.complex128)
        v_slices = tuple(slice(0, v) for v in vshape)
        full_ref[v_slices] = _rand_c128(rng, vshape)
        # Poison pad region to confirm valid_shape clips strictly and read zero-fills.
        poison = full_ref.copy()
        mask = np.ones(shape, dtype=bool)
        mask[v_slices] = False
        poison[mask] = 777.0 - 333.0j

        A_dev = device_put_process_local(poison, NamedSharding(mesh, spec))
        plan = ("sharded_strip", k, strip_rows, lead, file_axes)
        disk = np.zeros(vshape, dtype=np.complex128)
        off = (0,) * len(shape)

        for piece, p_off, p_valid in sff._sharded_strip_pieces(A_dev, off, vshape, plan, mesh):
            p_host = np.asarray(gather_to_host(piece))
            dst_sl = tuple(slice(o, o + v) for o, v in zip(p_off, p_valid))
            src_sl = tuple(slice(0, v) for v in p_valid)
            disk[dst_sl] = p_host[src_sl]

        np.testing.assert_array_equal(disk, full_ref[v_slices], err_msg=f"write mismatch: {label}")

        # Now run exact inverse _sharded_strip_insert from the simulated disk file.
        source = sff._spec_axes(spec, len(shape))
        p_pres = int(np.prod([mesh.shape[a] for a in source[k]]))
        ml = shape[k] // p_pres
        lead_axis = max((a for a in range(k) if vshape[a] > 1), default=None)
        steps = tuple(lead if a == lead_axis else 1 for a in range(k))
        schedule = sff._sharded_strip_schedule(k, vshape, steps, ml, strip_rows)
        compact_tail = tuple(vshape[k + 1:])
        compact = steps + (strip_rows,) + compact_tail
        file_sh = NamedSharding(mesh, P(*([None] * k), file_axes, *([None] * (len(shape) - k - 1))))
        insert = sff._sharded_strip_insert(
            mesh, shape, jnp.complex128, spec, k, steps, strip_rows,
            compact_tail, file_axes, schedule,
        )
        dst = device_put_process_local(np.zeros(shape, dtype=np.complex128), NamedSharding(mesh, spec))
        counter = sff._piece_counter(mesh)
        import itertools
        for idx in itertools.product(*(range(0, vshape[a], steps[a]) for a in range(k))):
            idx_eff = tuple(min(i, vshape[a] - steps[a]) for a, i in enumerate(idx))
            for l0 in range(0, ml, strip_rows):
                l0_eff = min(l0, ml - strip_rows)
                pieces = []
                for src_p in range(p_pres):
                    g0 = src_p * ml + l0_eff
                    valid_k = max(0, min(strip_rows, vshape[k] - g0))
                    buf = np.zeros(compact, dtype=np.complex128)
                    if valid_k > 0:
                        f_sl = (
                            tuple(slice(idx_eff[a], idx_eff[a] + steps[a]) for a in range(k))
                            + (slice(g0, g0 + valid_k),)
                            + tuple(slice(0, v) for v in compact_tail)
                        )
                        buf[(slice(None),) * k + (slice(0, valid_k),) + (slice(None),) * len(compact_tail)] = disk[f_sl]
                    pieces.append(device_put_process_local(buf, file_sh))
                dst, counter = insert(dst, tuple(pieces), counter)

        got = np.asarray(gather_to_host(dst))
        np.testing.assert_array_equal(got, full_ref, err_msg=f"read mismatch: {label}")

    # End-to-end roundtrip of _lead_as_is_take <-> _lead_as_is_insert on 1D shard.
    shape_1d, vshape_1d = (5, 16, 10), (5, 13, 9)
    spec_1d = P(None, ("x", "y"), None)
    ref_1d = np.zeros(shape_1d, dtype=np.complex128)
    ref_1d[:5, :13, :9] = _rand_c128(rng, vshape_1d)
    A_1d = device_put_process_local(ref_1d, NamedSharding(mesh, spec_1d))
    disk_1d = np.zeros(vshape_1d, dtype=np.complex128)
    for piece, p_off, p_valid in sff._lead_as_is_pieces(
        A_1d, (0, 0, 0), vshape_1d, ("lead_as_is", 1, 2), mesh
    ):
        p_h = np.asarray(gather_to_host(piece))
        disk_1d[p_off[0]:p_off[0] + p_valid[0], :p_valid[1], :p_valid[2]] = p_h[:, :p_valid[1], :p_valid[2]]
    np.testing.assert_array_equal(disk_1d, ref_1d[:5, :13, :9])

    sched_1d = sff._piece_schedule(1, vshape_1d, (2,), shape_1d[1], clamp_k=False)
    ins_1d = sff._lead_as_is_insert(mesh, shape_1d, jnp.complex128, 1, spec_1d, sched_1d)
    dst_1d = device_put_process_local(np.zeros(shape_1d, dtype=np.complex128), NamedSharding(mesh, spec_1d))
    c_1d = sff._piece_counter(mesh)
    for i0 in range(0, vshape_1d[0], 2):
        i0_eff = min(i0, vshape_1d[0] - 2)
        p_buf = np.zeros((2, shape_1d[1], shape_1d[2]), dtype=np.complex128)
        p_buf[:, :13, :9] = disk_1d[i0_eff:i0_eff + 2]
        dst_1d, c_1d = ins_1d(dst_1d, device_put_process_local(p_buf, NamedSharding(mesh, spec_1d)), c_1d)
    np.testing.assert_array_equal(np.asarray(gather_to_host(dst_1d)), ref_1d)


# ---------------------------------------------------------------------------
# 3. SlabIO expected_bytes prestriping & _announce_read_layout DVS warning
# ---------------------------------------------------------------------------


def test_slab_io_expected_bytes_prestriping_and_dvs_large_read_warning(
    tmp_path, monkeypatch, caplog,
):
    from file_io import _slab_io_ffi as sff
    from file_io import commit_state, paths
    from file_io.slab_io import SlabIO

    mesh = _mesh2x2()
    target = tmp_path / "prestriped.h5"
    target.write_bytes(b"stale-inode")

    calls: list[tuple[str, int | None, int | None, bool]] = []

    def _spy_prestripe(path, *, expected_bytes=None, stripe_count=None, stripe_size=None, nranks=None):
        # Must be invoked AFTER stale inode unlink!
        calls.append((str(path), expected_bytes, nranks, Path(path).exists()))
        return None

    monkeypatch.setattr(commit_state, "prestripe_new_file", _spy_prestripe)
    want_bytes = 512 << 20
    with SlabIO(str(target), mode="w", mesh=mesh, expected_bytes=want_bytes) as io:
        assert io.expected_bytes == want_bytes
        io.write_attr("ok", np.int32(1))

    assert len(calls) == 1
    assert calls[0][0] == str(target)
    assert calls[0][1] == want_bytes
    assert calls[0][3] is False  # unlinked before prestripe!

    # DVS large-read warning triggers at >= 512 MiB and stays silent below 512 MiB.
    small_f = tmp_path / "small_dvs.h5"
    large_f = tmp_path / "large_dvs.h5"
    small_f.write_bytes(b"x")
    large_f.write_bytes(b"x")

    monkeypatch.setattr(sff, "_READ_LAYOUT_ANNOUNCED", set())
    monkeypatch.setattr(sff, "debug_print_enabled", lambda: False)
    monkeypatch.setattr(sff, "file_stripe_layout", lambda _p: None)
    monkeypatch.setattr(
        sff.os.path, "getsize",
        lambda p: (600 << 20) if str(p).endswith("large_dvs.h5") else (128 << 20),
    )
    monkeypatch.setattr(paths, "dvs_reason", lambda p: f"{p} is on DVS mount /global/cfs")

    with caplog.at_level(logging.WARNING):
        sff._announce_read_layout(str(small_f))
        assert not any("CFS/DVS" in r.getMessage() for r in caplog.records)
        sff._announce_read_layout(str(large_f))
        assert any("CFS/DVS" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# 4. bse_io.py:415 probe_availability()[0] crash fix
# ---------------------------------------------------------------------------


def test_bse_io_can_use_slab_io_handles_tuple_probe_availability(monkeypatch):
    from bse import bse_io
    from common import collectives
    from common.collectives import device_put_process_local
    from file_io import slab_io

    mesh = _mesh2x2()
    ev = device_put_process_local(
        np.zeros((2, 4, 4, 2), dtype=np.complex128),
        NamedSharding(mesh, P(None, "x", "y", None)),
    )
    # Force the non-emulated GPU branch that previously crashed on probe_availability().ok!
    monkeypatch.setattr(collectives, "mesh_is_emulated", lambda _m: False)

    monkeypatch.setattr(slab_io, "probe_availability", lambda: (True, "probe", "ok"))
    use_par, resolved = bse_io._can_use_slab_io(ev, mesh)
    assert use_par is True and resolved is mesh

    monkeypatch.setattr(slab_io, "probe_availability", lambda: (False, "probe", "unavailable"))
    use_par2, resolved2 = bse_io._can_use_slab_io(ev, mesh)
    assert use_par2 is False and resolved2 is None


# ---------------------------------------------------------------------------
# 5. absorption_common.load_eigenvectors_h5 chunked, inner-descent & SlabIO
# ---------------------------------------------------------------------------


def _write_bgw_eigenvectors_fixture(path: Path, A_internal: np.ndarray, *, use_tda: bool = True):
    """Write a BGW-format eigenvectors.h5 whose internal convention array is ``A_internal``."""
    N, nk, nc, nv = A_internal.shape
    evals_Ry = np.linspace(0.1, 0.5, N, dtype=np.float64)
    evals_eV = evals_Ry * 13.6056980659
    # BGW reverses valence order (v=0 is VBM) and stores (nQ=1, N, nk, nc, nv, ns=1, 2).
    bgw_c = np.ascontiguousarray(A_internal[:, :, :, ::-1], dtype=np.complex128)
    bgw_reim = bgw_c.view(np.float64).reshape(1, N, nk, nc, nv, 1, 2)
    with h5py.File(path, "w") as f:
        hdr = f.create_group("exciton_header")
        params = hdr.create_group("params")
        params.create_dataset("use_tda", data=np.int32(1 if use_tda else 0))
        params.create_dataset("spin_kernel", data=np.int32(1))
        params.create_dataset("nc", data=np.int32(nc))
        params.create_dataset("nv", data=np.int32(nv))
        params.create_dataset("ns", data=np.int32(1))
        kpts = hdr.create_group("kpoints")
        kpts.create_dataset("nk", data=np.int32(nk))
        kpts.create_dataset("kpts", data=np.zeros((nk, 3), dtype=np.float64))
        data = f.create_group("exciton_data")
        data.create_dataset("eigenvalues", data=evals_eV)
        data.create_dataset("eigenvectors", data=bgw_reim)
    return evals_Ry


def test_absorption_common_load_eigenvectors_chunked_inner_descent_and_slabio_parity(
    tmp_path, monkeypatch,
):
    from bse.absorption_common import load_eigenvectors_h5
    from common.collectives import gather_to_host

    mesh = _mesh2x2()
    rng = np.random.default_rng(27005)
    N, nk, nc, nv = 5, 6, 4, 4
    A_ref = _rand_c128(rng, (N, nk, nc, nv))
    h5_path = tmp_path / "eigenvectors.h5"
    evals_ref = _write_bgw_eigenvectors_fixture(h5_path, A_ref, use_tda=True)

    state_bytes = nk * nc * nv * 16          # 1536 B
    k_bytes = nc * nv * 16                   # 256 B
    c_bytes = nv * 16                        # 64 B

    # Spy on h5py.Dataset.__getitem__ to prove bounded reads & zero monolithic [:].
    orig_getitem = h5py.Dataset.__getitem__
    read_sizes: list[int] = []

    def _spy_getitem(ds, key):
        out = orig_getitem(ds, key)
        if ds.name.endswith("/eigenvectors"):
            assert key != slice(None) and key != () and key is not Ellipsis, (
                f"monolithic eigenvector read detected: key={key!r}"
            )
            read_sizes.append(int(np.asarray(out).nbytes))
        return out

    monkeypatch.setattr(h5py.Dataset, "__getitem__", _spy_getitem)

    # 1. Default, 2-state chunking, nk-descent, nc-descent, nv-descent.
    for label, cap in (
        ("default", None),
        ("state_chunk_2", 2 * state_bytes),
        ("nk_descent", 2 * k_bytes),
        ("nc_descent", 2 * c_bytes),
        ("nv_descent", 32),  # 2 valence bands at a time -> tests exact valence flip!
    ):
        read_sizes.clear()
        ev, A_got, params = load_eigenvectors_h5(h5_path, chunk_bytes=cap)
        np.testing.assert_allclose(ev, evals_ref, rtol=1e-14, atol=1e-14)
        np.testing.assert_array_equal(A_got, A_ref, err_msg=label)
        assert params["nk"] == nk and params["nc"] == nc and params["nv"] == nv
        assert len(read_sizes) >= 1
        if cap is not None:
            assert max(read_sizes) <= cap, (label, max(read_sizes), cap)

    # 2. state_slice support.
    ev_s, A_s, _ = load_eigenvectors_h5(h5_path, state_slice=(1, 4), chunk_bytes=2 * k_bytes)
    np.testing.assert_allclose(ev_s, evals_ref[1:4], rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(A_s, A_ref[1:4])

    # 3. SlabIO path (mesh=mesh2x2, both host and sharded + inner descent).
    ev_m, A_m, _ = load_eigenvectors_h5(h5_path, mesh=mesh, chunk_bytes=2 * k_bytes)
    np.testing.assert_array_equal(A_m, A_ref)
    ev_sh, A_sh, _ = load_eigenvectors_h5(
        h5_path, mesh=mesh, partition_spec=P(None, None, "x", "y"), chunk_bytes=32,
    )
    np.testing.assert_array_equal(np.asarray(gather_to_host(A_sh)), A_ref)

    # 4. Non-TDA file refuses BEFORE reading a single byte of eigenvectors.
    nontda_path = tmp_path / "eigenvectors_nontda.h5"
    _write_bgw_eigenvectors_fixture(nontda_path, A_ref, use_tda=False)
    read_sizes.clear()
    with pytest.raises(NotImplementedError, match="NON-TDA"):
        load_eigenvectors_h5(nontda_path)
    assert read_sizes == []


def test_absorption_common_load_eigenvectors_sharded_zero_a_host_and_rank0_host_bcast(
    tmp_path, monkeypatch,
):
    """Audit #2 P1: sharded load_eigenvectors_h5 streams directly into sharded device
    chunks via SlabIO (ZERO full-global A_host), and host mesh reads use rank-0 chunked
    open_h5_settled + broadcast_from_process (ZERO replicated SlabIO GPU roundtrip)."""
    from bse.absorption_common import load_eigenvectors_h5
    from common import collectives as coll
    from file_io import commit_state, slab_io

    mesh = _mesh2x2()
    rng = np.random.default_rng(27015)
    N, nk, nc, nv = 4, 6, 4, 4
    A_ref = _rand_c128(rng, (N, nk, nc, nv))
    h5_path = tmp_path / "eigenvectors_sharded.h5"
    evals_ref = _write_bgw_eigenvectors_fixture(h5_path, A_ref, use_tda=True)

    # 1. Sharded SlabIO path across single-chunk, nk/nc/nv descent, state-axis sharding, & n_sel=0.
    slab_calls: list[tuple[object, bool]] = []
    orig_read_slab = slab_io.SlabIO.read_slab

    def _spy_read_slab(self, name, **kw):
        slab_calls.append((kw.get("partition_spec"), bool(kw.get("as_numpy", False))))
        return orig_read_slab(self, name, **kw)

    orig_np_empty = np.empty
    full_host_allocs: list[tuple[int, ...]] = []

    def _spy_np_empty(shape, *a, **kw):
        tshape = (shape,) if isinstance(shape, int) else tuple(shape)
        if tshape == (N, nk, nc, nv):
            full_host_allocs.append(tshape)
        return orig_np_empty(shape, *a, **kw)

    monkeypatch.setattr(slab_io.SlabIO, "read_slab", _spy_read_slab)
    monkeypatch.setattr(np, "empty", _spy_np_empty)

    for label, spec, cap, sslice in (
        ("single_chunk_xy", P(None, None, "x", "y"), None, None),
        ("nk_descent_xy", P(None, None, "x", "y"), 2 * nc * nv * 16 // 4, None),
        ("nc_descent_xy", P(None, None, "x", "y"), 32, None),
        ("nv_descent_xy", P(None, None, "x", "y"), 16, None),
        ("state_sharded_xy", P("x", None, "y", None), 64, None),
        ("sliced_xy", P(None, None, "x", "y"), 16, (1, 3)),
        ("empty_slice_xy", P(None, None, "x", "y"), 32, (2, 2)),
    ):
        slab_calls.clear()
        full_host_allocs.clear()
        ev, A_sh, _ = load_eigenvectors_h5(
            h5_path, mesh=mesh, partition_spec=spec, chunk_bytes=cap, state_slice=sslice,
        )
        assert full_host_allocs == [], f"{label}: allocated full-global A_host: {full_host_allocs}"
        assert isinstance(A_sh, jax.Array)
        assert A_sh.sharding == NamedSharding(mesh, spec)
        s0, s1 = (0, N) if sslice is None else sslice
        np.testing.assert_allclose(ev, evals_ref[s0:s1], rtol=1e-14, atol=1e-14)
        np.testing.assert_array_equal(np.asarray(coll.gather_to_host(A_sh)), A_ref[s0:s1], err_msg=label)
        if s1 > s0:
            assert len(slab_calls) >= 1
            assert all(ps is not None and not as_np for ps, as_np in slab_calls), (label, slab_calls)

    # 2. Host mesh read (partition_spec=None) on simulated multi-process run:
    #    ZERO SlabIO opens, ZERO peer h5py opens, bounded broadcast_from_process chunks!
    monkeypatch.setattr(np, "empty", orig_np_empty)

    def _forbid_slab_io(*a, **kw):
        raise AssertionError("partition_spec=None must NOT open SlabIO for replicated GPU roundtrip!")

    monkeypatch.setattr(slab_io, "SlabIO", _forbid_slab_io)
    monkeypatch.setattr(coll, "process_count", lambda: 4)
    monkeypatch.setattr(coll, "mesh_is_emulated", lambda _m: False)

    # Simulate rank 0 reading & recording broadcast chunks, then replay on peer rank 1 with h5py poisoned!
    recorded_chunks: list[np.ndarray] = []
    monkeypatch.setattr(coll, "process_rank", lambda: 0)
    monkeypatch.setattr(
        commit_state, "rank0_read_payload",
        lambda path, *, stage, read, mesh=None: commit_state._decode_payload(commit_state._encode_payload(read())),
    )

    def _rec_bcast(arr, *, src_rank=0, mesh=None):
        c = np.asarray(arr, dtype=np.complex128).copy()
        recorded_chunks.append(c)
        return c

    monkeypatch.setattr(coll, "broadcast_from_process", _rec_bcast)
    ev0, A0, _ = load_eigenvectors_h5(h5_path, mesh=mesh, chunk_bytes=32)
    np.testing.assert_allclose(ev0, evals_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(A0, A_ref)
    assert len(recorded_chunks) > 1
    assert max(c.nbytes for c in recorded_chunks) <= 32

    # Replay on peer rank 1: open_h5_settled must NOT be called at all!
    meta_payload = None
    with commit_state.open_h5_settled(str(h5_path), "r") as fh:
        from bse.absorption_common import _read_eigenvectors_meta_from_handle
        meta_payload = _read_eigenvectors_meta_from_handle(fh, h5_path)
    monkeypatch.setattr(commit_state, "rank0_read_payload", lambda *a, **kw: meta_payload)
    monkeypatch.setattr(
        commit_state, "open_h5_settled",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("peer rank opened HDF5!")),
    )
    monkeypatch.setattr(coll, "process_rank", lambda: 1)
    chunk_iter = iter(recorded_chunks)
    monkeypatch.setattr(coll, "broadcast_from_process", lambda arr, *, src_rank=0, mesh=None: next(chunk_iter))
    ev1, A1, _ = load_eigenvectors_h5(h5_path, mesh=mesh, chunk_bytes=32)
    np.testing.assert_allclose(ev1, evals_ref, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(A1, A_ref)


# ---------------------------------------------------------------------------
# 6A. WfnLoader MDS-storm elimination (mesh=None & get_gvec_nk)
# ---------------------------------------------------------------------------


def test_wfn_loader_mds_storm_elimination_header_and_gvecs(monkeypatch):
    from file_io import commit_state
    from wfn_loader import WfnLoader

    wfn_path = Path(__file__).parents[1] / "hsuite" / "fixture_na" / "WFN.h5"
    if not wfn_path.is_file():
        pytest.skip(f"missing fixture {wfn_path}")
    mesh = _mesh2x2()

    # Read reference G-vectors once cleanly.
    with h5py.File(wfn_path, "r") as f:
        ngk_ref = np.asarray(f["mf_header/kpoints/ngk"][:], dtype=np.int64)
        g0_ref = np.asarray(f["wfns/gvecs"][:int(ngk_ref[0])])

    # Simulate multi-process (P=4) peer rank: rank0_read_payload delivers rank 0's
    # decoded payload without running read() on the peer, while h5py.File is
    # poisoned so ANY direct open on a non-0 rank immediately fails the test!
    orig_h5_file = h5py.File
    rank0_opens = 0
    stages_seen: list[str] = []

    def _sim_rank0_payload(path, *, stage, read, mesh=None):
        nonlocal rank0_opens
        stages_seen.append(stage)
        # Execute read() ONLY with real h5py (simulating rank 0), counting opens.
        saved = h5py.File

        def _counting_open(*a, **kw):
            nonlocal rank0_opens
            rank0_opens += 1
            return orig_h5_file(*a, **kw)

        h5py.File = _counting_open
        try:
            payload = read()
        finally:
            h5py.File = saved
        # Round-trip through the real codec to prove payload serializability!
        return commit_state._decode_payload(commit_state._encode_payload(payload))

    def _forbid_peer_open(*a, **kw):
        raise AssertionError("MDS storm: non-rank-0 process opened WFN.h5 directly via h5py.File!")

    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(commit_state, "rank0_read_payload", _sim_rank0_payload)
    monkeypatch.setattr(h5py, "File", _forbid_peer_open)

    # Collective multi-process path (mesh is not None, incl. kmeans_cli.py:838):
    # rank 0 reads metadata and G-vectors alone and broadcasts to all ranks.
    stages_seen.clear()
    rank0_opens = 0
    with WfnLoader(wfn_path, mesh=mesh, backend="eager") as loader:
        assert loader._file_handle is None
        assert "wfn_loader.init/header" in stages_seen
        assert rank0_opens == 1
        g0 = loader.get_gvec_nk(0)
        np.testing.assert_array_equal(g0, g0_ref)
        assert loader._file_handle is None  # zero leaked handle!
        assert any(s.startswith("wfn_loader.gvecs/") for s in stages_seen)
        assert rank0_opens == 2  # 1 header + 1 gvec slice on rank 0 ONLY!

    # Rank-0-only local caller inside a live MPI world (mesh=None, e.g.
    # tests/hsuite/chain.py:1191): must NEVER enter collective rank0_read_payload
    # (which would deadlock waiting for non-participating peer ranks).
    def _forbid_collective(*a, **kw):
        raise AssertionError("Deadlock hazard: mesh=None WfnLoader entered collective rank0_read_payload!")

    monkeypatch.setattr(h5py, "File", orig_h5_file)
    monkeypatch.setattr(commit_state, "rank0_read_payload", _forbid_collective)
    with WfnLoader(wfn_path, mesh=None, backend="eager") as local_loader:
        g0_loc = local_loader.get_gvec_nk(0)
        np.testing.assert_array_equal(g0_loc, g0_ref)


# ---------------------------------------------------------------------------
# 6B. mpa_store PoleReader & read_w_slab_collective MDS-storm elimination
# ---------------------------------------------------------------------------


def test_mpa_store_pole_reader_single_rank0_metadata_open(tmp_path, monkeypatch):
    from common.collectives import device_put_process_local, gather_to_host
    from file_io import commit_state, mpa_store
    from symmetry_maps import QirrTables, verify_centroid_orbit_closure

    mesh = _mesh2x2()
    rng = np.random.default_rng(27006)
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
    fit_path = tmp_path / "mpa_fit.h5"
    mpa_store.allocate_fit_store_collective(
        str(fit_path),
        mesh_xy=mesh,
        n_q=n_q,
        n_mu=n_mu,
        n_p=n_p,
        energy_unit="Ry",
        grid_hash="sha256:testgrid",
        table_hash=tables.digest(),
        centroid_hash=verdict.centroid_hash,
        unfold_tables=tables,
        provenance={"screening_diagrams": "rpa"},
    )
    omega_ref = _rand_c128(rng, (n_p, n_q, n_mu, n_mu))
    bp_ref = _rand_c128(rng, (n_p, n_q, n_mu, n_mu))
    with mpa_store.FitWriter(str(fit_path), mesh_xy=mesh) as writer:
        for iq in range(n_q):
            cols = np.arange(n_mu, dtype=np.int64)
            om_dev = device_put_process_local(
                omega_ref[:, iq:iq + 1, :, :],
                NamedSharding(mesh, P(None, None, ("x", "y"), None)),
            )
            bp_dev = device_put_process_local(
                bp_ref[:, iq:iq + 1, :, :],
                NamedSharding(mesh, P(None, None, ("x", "y"), None)),
            )
            diags = {
                k: device_put_process_local(
                    np.zeros((1, n_mu, n_mu), dtype=np.float64),
                    NamedSharding(mesh, P(None, ("x", "y"), None)),
                )
                for k in mpa_store.PERSISTED_DIAGNOSTICS
            }
            writer.write_block(
                iq, cols, om_dev, bp_dev, diags,
                block_condition_max=1.0,
                block_backward_error_max=1e-12,
                diagnostics_finite=True,
            )
    mpa_store.finalize_fit_store(
        str(fit_path),
        certification={
            "condition_max_allowed": 1e6,
            "backward_error_max_allowed": 1e-4,
        },
        require_head=False,
    )

    # Count h5py.File opens during PoleReader.__init__ AND verify rank0_read_payload usage.
    orig_h5_init = h5py.File.__init__
    meta_opens = 0
    stages: list[str] = []

    def _spy_rank0(path, *, stage, read, mesh=None):
        nonlocal meta_opens
        stages.append(stage)
        # Round-trip through codec AND count opens inside read() (keeping h5py.File a type).
        def _count_init(self, name, mode="r", *a, **kw):
            nonlocal meta_opens
            if isinstance(name, (str, bytes, Path)):
                meta_opens += 1
            return orig_h5_init(self, name, mode=mode, *a, **kw)

        h5py.File.__init__ = _count_init
        try:
            res = read()
        finally:
            h5py.File.__init__ = orig_h5_init
        return commit_state._decode_payload(commit_state._encode_payload(res))

    monkeypatch.setattr(commit_state, "rank0_read_payload", _spy_rank0)
    with mpa_store.PoleReader(str(fit_path), mesh_xy=mesh) as reader:
        assert stages == ["mpa_store.PoleReader/meta"]
        # Exactly 1 h5py.File open for BOTH ledger + unfold tables + commit check!
        assert meta_opens == 1
        assert reader.tables is not None and reader.tables.digest() == tables.digest()
        om_got, bp_got = reader.read(return_sharded=True)
        np.testing.assert_allclose(np.asarray(gather_to_host(om_got)), omega_ref, rtol=1e-13)
        np.testing.assert_allclose(np.asarray(gather_to_host(bp_got)), bp_ref, rtol=1e-13)


# ---------------------------------------------------------------------------
# 6C. v_q_bispinor.py handle-churn elimination (1 SlabIO + 1 rank-0 h5py)
# ---------------------------------------------------------------------------


def test_v_q_bispinor_single_slabio_and_single_rank0_h5_open(tmp_path, monkeypatch):
    from file_io import commit_state, slab_io
    from file_io.restart_bundle import BispinorVqReader
    from gw import v_q_bispinor as vqb, v_q_g_flat
    from symmetry_maps import verify_centroid_orbit_closure

    mesh = _mesh2x2()
    rng = np.random.default_rng(27007)
    n_q, n_c, n_t, c_c, c_t = 2, 3, 5, 4, 6
    sh = NamedSharding(mesh, P(None, "x", "y"))

    class _Parked:
        def __init__(self, pairs):
            self.pairs = pairs

        def restore(self):
            return [
                (jax.device_put(v, sh), None if g is None else jax.device_put(g, NamedSharding(mesh, P())))
                for v, g in self.pairs
            ]

    cc = [(_rand_c128(rng, (n_q, c_c, c_c)), _rand_c128(rng, (1, c_c)))]
    tt = [
        (_rand_c128(rng, (n_q, c_t, c_t)), _rand_c128(rng, (3, 1, c_t)) if mu == nu else None)
        for mu, nu in vqb.UNIQUE_TILES[1:]
    ]
    verdict = {}
    for n in (n_c, n_t):
        frac = (np.arange(3 * n).reshape(n, 3) % 4) / 4.0
        verdict[n] = verify_centroid_orbit_closure(frac, np.eye(3)[None], tnp=np.zeros((1, 3)))

    def _resolve(*, centroid_indices, **_kw):
        n = len(centroid_indices)
        pad = c_c if n == n_c else c_t
        q_irr_frac = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        return (
            None, q_irr_frac, np.arange(n_q), None,
            np.arange(pad)[None, :], np.zeros((1, pad, 3), np.int32), True,
            SimpleNamespace(verdict=verdict[n]),
        )

    monkeypatch.setattr(v_q_g_flat, "_resolve_ibz_q_list", _resolve)
    monkeypatch.setattr(v_q_g_flat, "v_head_fn_in_V", lambda **_kw: None)
    monkeypatch.setattr(
        vqb, "_bispinor_qgrid_policy",
        lambda **_kw: SimpleNamespace(unfold_sym_idx=np.zeros(n_q, np.int64), n_sym_spatial=1),
    )
    monkeypatch.setattr(
        vqb, "_bispinor_tile_spec",
        lambda mu, nu, **_kw: {"use_ibz": True, "is_charge_cc": mu == nu == 0},
    )

    out_path = tmp_path / "v_q_bispinor.h5"
    slab_opens: list[tuple[str, int | None]] = []
    h5_opens: list[str] = []

    orig_slab_init = slab_io.SlabIO.__init__

    def _spy_slab_init(self, path, *, mode, mesh=None, expected_bytes=None):
        if Path(str(path)) == out_path:
            slab_opens.append((mode, expected_bytes))
        return orig_slab_init(self, path, mode=mode, mesh=mesh, expected_bytes=expected_bytes)

    orig_h5_init = h5py.File.__init__

    def _spy_h5_init(self, name, mode="r", *a, **kw):
        if isinstance(name, (str, Path)) and Path(str(name)) == out_path:
            h5_opens.append(mode)
        return orig_h5_init(self, name, mode=mode, *a, **kw)

    monkeypatch.setattr(slab_io.SlabIO, "__init__", _spy_slab_init)
    monkeypatch.setattr(h5py.File, "__init__", _spy_h5_init)

    written, g0 = vqb.compute_V_q_bispinor_g_flat_to_h5(
        zeta_C_loader=None, zeta_T_loaders=(None, None, None),
        output_h5_path=out_path, mesh_xy=mesh, kgrid=(2, 1, 1), fft_grid=(4, 4, 4),
        bvec=np.eye(3), cell_volume=1.0, sys_dim=3, n_rmu_C=n_c, n_rmu_T=n_t,
        sym=object(), centroid_C_idx=np.arange(n_c), centroid_T_idx=np.arange(n_t),
        use_ibz=True, cc_tile=_Parked(cc), tt_tiles=_Parked(tt),
        mc_average_vcoul_body=False, policy={"coulomb": "fixture"}, resident=False,
    )

    # Collapsed from 9 SlabIO opens + 8 rank-0 h5py opens down to:
    #   - 1 SlabIO(mode="w", expected_bytes > 0)
    #   - 1 serial SlabIO handle ("w") + 1 metadata commit ("a") + 1 post-close stamp/inventory ("a") = 3 total!
    assert len(slab_opens) == 1
    assert slab_opens[0][0] == "w" and (slab_opens[0][1] or 0) > 0
    assert h5_opens.count("a") == 2  # 1 SlabIO._publish_metadata + 1 shared stamp/inventory handle!
    assert len(h5_opens) <= 3, h5_opens

    # Verify full BispinorVqReader certification and bit-exact data integrity.
    monkeypatch.setattr(h5py.File, "__init__", orig_h5_init)
    with BispinorVqReader(written, mesh) as reader:
        assert (reader.n_q_total, reader.n_rmu_C, reader.n_rmu_T) == (n_q, n_c, n_t)
        tile00 = np.asarray(reader.get_tile(0, 0))
        np.testing.assert_array_equal(tile00[:, :n_c, :n_c], cc[0][0][:, :n_c, :n_c])


# ---------------------------------------------------------------------------
# 7. qe2wfn adaptive O_DIRECT chunk sizing up to 1 GiB + per-k parity
# ---------------------------------------------------------------------------


def test_qe2wfn_adaptive_odirect_chunk_sizing_and_per_k_fallback_parity(
    tmp_path, monkeypatch,
):
    from file_io import qe2wfn as qmod

    MiB = 1 << 20

    # Abundant host RAM (512 GiB CPU node, 32 workers -> safe_mb ~ 2730 MiB):
    # huge 354 MiB and 797 MiB SOC bands auto-scale up to 1 GiB so they stay in O_DIRECT!
    monkeypatch.setattr(qmod, "_read_mem_available_mb", lambda: 512.0 * 1024.0)
    monkeypatch.setattr(qmod, "_estimate_local_ranks", lambda n: n)

    assert qmod._local_auto_chunk_mb(
        None, 32, band_bytes=55 * MiB, max_chunk_mb=qmod._MAX_DIRECT_AUTO_CHUNK_MB,
    ) == 256.0
    assert qmod._local_auto_chunk_mb(
        None, 32, band_bytes=354 * MiB, max_chunk_mb=qmod._MAX_DIRECT_AUTO_CHUNK_MB,
    ) == 354.0
    assert qmod._local_auto_chunk_mb(
        None, 32, band_bytes=797 * MiB, max_chunk_mb=qmod._MAX_DIRECT_AUTO_CHUNK_MB,
    ) == 797.0
    # Capped at 1 GiB (1024 MiB) even if single band > 1 GiB.
    assert qmod._local_auto_chunk_mb(
        None, 32, band_bytes=1500 * MiB, max_chunk_mb=qmod._MAX_DIRECT_AUTO_CHUNK_MB,
    ) == 1024.0

    # Tight host RAM (16 GiB, 32 workers -> safe_mb = 85.3 MiB): safely clamped!
    monkeypatch.setattr(qmod, "_read_mem_available_mb", lambda: 16.0 * 1024.0)
    tight_mb = qmod._local_auto_chunk_mb(
        None, 32, band_bytes=797 * MiB, max_chunk_mb=qmod._MAX_DIRECT_AUTO_CHUNK_MB,
    )
    assert tight_mb == pytest.approx((16.0 * 1024.0) / (6.0 * 32.0), rel=1e-6)

    # Bit-exact parity between band-slab O_DIRECT path and per-k fallback O_DIRECT path
    # inside _posix_direct_worker_run!
    rng = np.random.default_rng(27008)
    mnband, nrk, nspin, nspinor, flavor = 4, 3, 1, 2, 2
    ngk = np.array([300, 275, 310], dtype=np.int64)
    ngktot = int(np.sum(ngk))
    kpt_offsets = np.zeros(nrk + 1, dtype=np.int64)
    np.cumsum(ngk, out=kpt_offsets[1:])
    nst = nspin * nspinor
    # Create synthetic normalized wfc blocks per k.
    wfc_data: dict[int, np.ndarray] = {}
    ref_coeffs = np.zeros((mnband, nst, ngktot, 2), dtype=np.float64)
    for ik in range(nrk):
        raw = _rand_c128(rng, (mnband, nspinor, int(ngk[ik])))
        norms = np.linalg.norm(raw.reshape(mnband, -1), axis=1, keepdims=True)
        raw = raw / norms.reshape(mnband, 1, 1)
        wfc_data[ik] = raw
        g0, g1 = int(kpt_offsets[ik]), int(kpt_offsets[ik + 1])
        ref_coeffs[:, :, g0:g1, 0] = raw.real
        ref_coeffs[:, :, g0:g1, 1] = raw.imag

    class _FakeReader:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read_block(self, spec, b0, b1, *, nspinor, unfold_plan=None):
            arr = wfc_data[spec][b0:b1]
            return np.stack([arr.real, arr.imag], axis=-1)

        def read_into_slab(
            self, spec, b0, b1, *, buf, g_off, ng_out, nspin, ispin, nspinor, unfold_plan=None,
        ):
            blk = self.read_block(spec, b0, b1, nspinor=nspinor, unfold_plan=unfold_plan)
            buf[:, :, g_off:g_off + ng_out, :] = blk
            return buf[:, :, g_off:g_off + ng_out, :]

    monkeypatch.setattr(qmod, "_WfcStreamReader", _FakeReader)
    band_bytes = nst * ngktot * flavor * 8

    for tag, forced_chunk in (("band_slab", band_bytes * 4), ("per_k_fallback", max(1, band_bytes // 2))):
        out_h5 = tmp_path / f"wfn_{tag}.h5"
        with qmod._create_aligned_h5(str(out_h5), align_bytes=qmod._DIRECT_ALIGN_BYTES) as f:
            f.create_group("wfns")
            ds = qmod._create_coeffs_dataset_nofill(f, (mnband, nst, ngktot, 2))
            ds_offset = int(ds.id.get_offset())
        total_sz = ds_offset + mnband * band_bytes
        with open(out_h5, "r+b") as fh:
            fh.truncate(total_sz)

        _rec, edges, _used_od = qmod._posix_direct_worker_run(
            worker_rank=0, n_workers=1, tmp_path=str(out_h5), ds_offset=ds_offset,
            mnband=mnband, nrk=nrk, nspin=nspin, nspinor=nspinor, flavor=flavor,
            ngk=ngk, kpt_offsets=kpt_offsets, el_flavor1=None,
            unfold_plans=[None] * nrk,
            wfc_specs={(ik, 0): ik for ik in range(nrk)},
            chunk_bytes=forced_chunk, verify_norm=True,
        )
        if tag == "band_slab":
            # Contiguous all-k band slab keeps edge_writes strictly bounded (<= 2 per round).
            assert len(edges) <= 2, f"band_slab produced {len(edges)} edge_writes"
        else:
            # Per-k fallback uses buffered pwrite directly: ZERO edge_writes fragmentation!
            assert _used_od is False
            assert len(edges) == 0, f"per_k_fallback produced {len(edges)} edge_writes"
        if edges:
            fd = qmod.os.open(str(out_h5), qmod.os.O_RDWR)
            try:
                for off_e, payload in edges:
                    qmod._pwrite_all(fd, memoryview(payload), off_e)
            finally:
                qmod.os.close(fd)
        with h5py.File(out_h5, "r") as f:
            got = np.asarray(f["wfns/coeffs"][:])
        np.testing.assert_array_equal(got, ref_coeffs, err_msg=tag)
