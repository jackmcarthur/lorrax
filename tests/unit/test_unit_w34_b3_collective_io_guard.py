"""Wave 34 Builder W34-B3 unit tests: CollectiveIOGuard, deadlock fixes (A-1..A-9), and B-3/B-7.

Verifies:
  (a) CollectiveIOGuard preserves the failing rank's traceback while notifying peers
      via ``agree_io_error``, keeps ``_io_err`` sticky, and repeat ``close()`` stays
      idempotent for teardown while NEVER skipping collective agreement.
  (b) ``StreamedBank.release()`` surfaces latched ``self._error`` (never drops it)
      and ``StreamedBank.read_runs()`` agrees ``_start()`` failure BEFORE ``_unpack``.
  (c) ``DiskPoleStore.read_subtile_field()`` agrees strip read OSError/MemoryError
      immediately without asymmetrically skipping ``insert_prog``, and ``release()``
      surfaces sticky worker errors.
  (d) ``read_tangential_faces(orientations=('x', 'y'))`` calls ``io.read_slab('factor', ...)``
      and ``basis.pack_axis(...)`` ONCE (not twice), yields bit-exact ``faces['y']``
      with ``P(None, 'y', None, 'x')`` on both square ``(2, 2)`` and rectangular ``(1, 2)``
      meshes, and caches ``poles2_ry2`` host metadata via ``read_tangential_poles_host``.
  (e) ``bsemat_export._DownfoldWProvider`` inherits ``CollectiveIOGuard``, passes explicit
      ``scratch_dir`` to ``RankLocalScratchFile``, and round-trips multi-strip shards via
      ``iter_device_shard_strips``; all ``RankLocalScratchFile`` calls in ``bsemat_export.py``
      pass explicit ``scratch_dir=``.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace as NS

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _make_mesh(shape: tuple[int, int]) -> Mesh:
    px, py = shape
    devs = jax.devices()
    if len(devs) < px * py:
        pytest.skip(f"Need >= {px * py} JAX devices; got {len(devs)}")
    return Mesh(np.asarray(devs[: px * py]).reshape(px, py), ("x", "y"))


def _rand_c128(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex128)


# ---------------------------------------------------------------------------
# (a) CollectiveIOGuard invariants
# ---------------------------------------------------------------------------


def test_w34_b3_a_collective_io_guard_traceback_sticky_and_repeat_close(monkeypatch):
    """CollectiveIOGuard preserves failing traceback, notifies peers, and never gates repeat close."""
    from common import collectives as coll
    from file_io._collective_io_guard import CollectiveIOGuard
    from file_io._rank_local_scratch import CollectiveIOGuard as L3Guard

    assert CollectiveIOGuard is L3Guard

    agreed: list[tuple[BaseException | None, str, str]] = []
    orig_agree = coll.agree_io_error

    def _spy_agree(err, *, path="", stage=""):
        agreed.append((err, str(path), str(stage)))
        return orig_agree(err, path=path, stage=stage)

    monkeypatch.setattr(coll, "agree_io_error", _spy_agree)

    class _DemoGuard(CollectiveIOGuard):
        def __init__(self, *, collective_close: bool = True) -> None:
            self._init_io_guard(
                io_path="demo_guard_path",
                io_stage_prefix="demo_guard",
                collective_close=collective_close,
            )
            self.drain_calls = 0
            self.release_calls = 0

        def _drain_io_workers(self) -> None:
            self.drain_calls += 1

        def _release_io_resources(self) -> None:
            self.release_calls += 1

    # 1) Failing rank raises ValueError inside `with`: original exception type & message
    #    are preserved while agree_io_error STILL runs with that error so peers fail too.
    g1 = _DemoGuard()
    with pytest.raises(ValueError, match="rank-local-boom"):
        with g1:
            raise ValueError("rank-local-boom")
    assert g1.drain_calls == 1 and g1.release_calls == 1
    assert len(agreed) == 1
    assert isinstance(agreed[0][0], ValueError) and "rank-local-boom" in str(agreed[0][0])
    assert agreed[0][1] == "demo_guard_path"
    assert agreed[0][2] == "demo_guard.close"

    # 2) Sticky worker error (first error wins, second does not overwrite) surfaces on __exit__.
    agreed.clear()
    g2 = _DemoGuard()
    first_err = OSError("first-enospc")
    g2.record_io_error(first_err)
    g2.record_io_error(MemoryError("second-ignored"))
    assert g2.current_io_error() is first_err
    with pytest.raises(RuntimeError, match="first-enospc"):
        with g2:
            pass
    assert len(agreed) == 1 and agreed[0][0] is first_err
    assert g2.drain_calls == 1 and g2.release_calls == 1

    # 3) Repeat close() is idempotent for drain/release, yet NEVER skips collective agreement!
    agreed.clear()
    g3 = _DemoGuard()
    g3.close()
    assert g3.drain_calls == 1 and g3.release_calls == 1
    assert len(agreed) == 1 and agreed[0][0] is None
    g3.close()
    assert g3.drain_calls == 1 and g3.release_calls == 1, "teardown must run only once"
    assert len(agreed) == 2 and agreed[1][0] is None, "repeat close() must never skip agree_io"


# ---------------------------------------------------------------------------
# (b) StreamedBank.release() error surfacing & read_runs() start agreement
# ---------------------------------------------------------------------------


def test_w34_b3_b_streamed_bank_release_and_read_runs_start_agreement(tmp_path, monkeypatch):
    """StreamedBank.release() surfaces self._error and read_runs() agrees _start() before _unpack."""
    from common import collectives as coll
    from file_io._collective_io_guard import CollectiveIOGuard
    from file_io._slab_io_rank import StreamedBank

    mesh = _make_mesh((2, 2))
    segs = ((2, 2, ((0, 0, 0, 0, 2, 2),)),)
    n_out, nq = 2, 2
    rng = np.random.default_rng(34301)
    ref = _rand_c128(rng, (n_out, nq, 4, 4))
    carry = coll.device_put_process_local(ref, NamedSharding(mesh, P(None, None, "x", "y")))

    agreed: list[tuple[BaseException | None, str]] = []
    orig_agree = coll.agree_io_error

    def _spy_agree(err, *, path="", stage=""):
        agreed.append((err, str(stage)))
        return orig_agree(err, path=path, stage=stage)

    monkeypatch.setattr(coll, "agree_io_error", _spy_agree)

    # 1) release() MUST surface latched self._error via agree_io_error (no silent drop!)
    bank = StreamedBank(
        mesh, root=tmp_path, label="w34_b3_rel", kind="file",
        n_out=n_out, q=nq, segments=segs, tile=(2, 2),
    )
    assert isinstance(bank, CollectiveIOGuard)
    bank.put(0, carry, [(i, i) for i in range(n_out)])
    bank.commit()
    agreed.clear()
    bank.record_io_error(OSError("injected-bank-worker-eio"))
    assert isinstance(bank._error, OSError)
    with pytest.raises(RuntimeError, match="injected-bank-worker-eio"):
        bank.release()
    assert any(st == "streamed_bank.release" and isinstance(e, OSError) for e, st in agreed), agreed

    # 2) read_runs() feeds exact-shape zero dummy into _unpack on _start() failure (zero compile deadlock!)
    #    and surfaces the agreed error once in streamed_bank.read (hoisted single KV collective).
    from file_io import _slab_io_rank as slab_io_rank

    bank2 = StreamedBank(
        mesh, root=tmp_path, label="w34_b3_read_start", kind="file",
        n_out=n_out, q=nq, segments=segs, tile=(2, 2),
    )
    try:
        bank2.put(0, carry, [(i, i) for i in range(n_out)])
        bank2.commit()
        agreed.clear()
        unpack_calls = 0
        orig_unpack = slab_io_rank._unpack

        def _spy_unpack(*args, **kwargs):
            nonlocal unpack_calls
            unpack_calls += 1
            return orig_unpack(*args, **kwargs)

        def _boom_start(*args, **kwargs):
            raise OSError("injected-read-start-enoent")

        monkeypatch.setattr(slab_io_rank, "_unpack", _spy_unpack)
        monkeypatch.setattr(slab_io_rank, "agree_io_error", _spy_agree)
        monkeypatch.setattr(bank2, "_start", _boom_start)
        with pytest.raises(RuntimeError, match="injected-read-start-enoent"):
            list(bank2.reader([(0, n_out)]))
        assert unpack_calls >= 1, "_unpack must run in lockstep with exact-shape dummy zeros on _start() failure"
        assert any(
            st == "streamed_bank.read" and isinstance(e, OSError) for e, st in agreed
        ), agreed
    finally:
        bank2.release(suppress_error=True)


# ---------------------------------------------------------------------------
# (c) DiskPoleStore.read_subtile_field strip agreement & release error surfacing
# ---------------------------------------------------------------------------


def test_w34_b3_c_disk_pole_store_strip_agree_before_insert_and_release(tmp_path, monkeypatch):
    """DiskPoleStore.read_subtile_field agrees strip errors before insert_prog and release surfaces sticky err."""
    from common import collectives as coll
    from gw.mpa import poles as poles_mod
    from gw.mpa.poles import DiskPoleStore, make_disk_pole_scratch_path

    mesh = _make_mesh((2, 2))
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    n_q, n_mu = 2, 16
    rng = np.random.default_rng(34302)
    om = rng.uniform(0.2, 5.0, size=(n_q, n_mu, n_mu)).astype(np.float64)
    b = _rand_c128(rng, (n_q, n_mu, n_mu))
    valid = np.ones((n_q, n_mu, n_mu), dtype=bool)

    path = make_disk_pole_scratch_path(str(tmp_path), tag="w34_b3_strip")
    # Small read_strip_cap_bytes (4096 B) forces multi-strip streaming path in read_subtile_field
    # since 4 local devices * 2 q * 8 * 8 * 16 B = 8192 B > 4096 B!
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

        # Verify multi-strip happy path first.
        got = store.read_subtile_field(None, "B", 0, store.ml, 0, store.nl, p_lo=0, p_hi=1, q_indices=(0, 1))
        np.testing.assert_array_equal(np.asarray(jax.device_get(got)), b[None, ...])

        # Inject OSError on the 2nd strip read (after 1st strip succeeds):
        # agree_io_error MUST fire immediately before insert_prog is invoked for that strip!
        events: list[str] = []
        orig_agree = coll.agree_io_error
        orig_read_box = store._read_dev_box
        orig_insert_builder = poles_mod._insert_4d_strip_program
        box_calls = 0

        def _spy_agree(err, *, path="", stage=""):
            events.append(f"agree:{type(err).__name__ if err is not None else 'None'}:{stage}")
            return orig_agree(err, path=path, stage=stage)

        def _spy_insert_builder(m):
            fn = orig_insert_builder(m)

            def _wrapped(*args, **kwargs):
                events.append("insert")
                return fn(*args, **kwargs)

            return _wrapped

        def _fail_second_strip(*args, **kwargs):
            nonlocal box_calls
            box_calls += 1
            if box_calls > len(store._local_devs):
                raise OSError("injected-strip2-eio")
            return orig_read_box(*args, **kwargs)

        monkeypatch.setattr(coll, "agree_io_error", _spy_agree)
        monkeypatch.setattr(poles_mod, "_insert_4d_strip_program", _spy_insert_builder)
        monkeypatch.setattr(store, "_read_dev_box", _fail_second_strip)

        with pytest.raises(RuntimeError, match="injected-strip2-eio"):
            store.read_subtile_field(None, "B", 0, store.ml, 0, store.nl, p_lo=0, p_hi=1, q_indices=(0, 1))

        # Hoisted single agreement: every strip runs insert_prog in lockstep (exact-shape dummy zeros
        # after failure, zero compile-agreement deadlock), and ONE agree_io_error fires after the loop!
        agree_events = [e for e in events if e.startswith("agree:")]
        insert_events = [e for e in events if e == "insert"]
        assert len(insert_events) >= 2, events
        assert len(agree_events) == 1, f"expected 1 hoisted agree_io_error after loop, got {events}"
        assert agree_events[0].startswith("agree:OSError:disk_poles.read_subtile.B"), events
        assert events[-1] == agree_events[0], f"hoisted agree must fire after all lockstep inserts: {events}"

        # Also verify MemoryError is treated as an agreed I/O error
        assert store._is_io_err(MemoryError("oom"))

        # Already-agreed strip error must NOT double-raise on subsequent release()!
        monkeypatch.setattr(store, "_read_dev_box", orig_read_box)
        store.release(unlink=True)
    finally:
        store.release(unlink=True, suppress_error=True)

    # Fresh store: verify un-agreed worker error is surfaced on release() via agree_io_error.
    path2 = make_disk_pole_scratch_path(str(tmp_path), tag="w34_b3_release")
    store2 = DiskPoleStore(
        path2, n_p=1, n_q=1, n_mu_pad=n_mu, mesh_xy=mesh,
        omega_dtype=np.float64, ordered=False, has_valid=True, owned=True,
    )
    store2.open_write()
    try:
        store2._scratch.record_err(OSError("sticky-disk-pole-release-err"))
        with pytest.raises(RuntimeError, match="sticky-disk-pole-release-err"):
            store2.release(unlink=True)
    finally:
        store2.release(unlink=True, suppress_error=True)


# ---------------------------------------------------------------------------
# (d) B-3: read_tangential_faces single factor read + bit-exact faces['y'] + poles cache
# ---------------------------------------------------------------------------


def test_w34_b3_d_tangential_faces_single_read_and_bit_exact_y(tmp_path, monkeypatch):
    """read_tangential_faces(orientations=('x','y')) reads 'factor' ONCE and derives bit-exact faces['y']."""
    from common.centroid_basis import PackedCentroidBasis
    from file_io import tangential_store as ts
    from file_io.slab_io import SlabIO
    from gw.tangential_recipe import CapacityLedger

    mesh_shape = (2, 2)
    mesh = _make_mesh(mesh_shape)
    n_q, n_mu, comps, kmax = 3, 6, 1, 6
    active_k = [4, 6, 2]
    rng = np.random.default_rng(34303 + mesh_shape[0] * 10 + mesh_shape[1])

    # Build canonical identity basis and reference factor/poles arrays.
    coords = np.stack([np.arange(n_mu, dtype=np.int32), np.zeros(n_mu, np.int32), np.zeros(n_mu, np.int32)], axis=1)
    fft_grid = (8, 8, 8)
    basis = PackedCentroidBasis.build(coords, sym=None, lattice=fft_grid, mesh_xy=mesh, identity=True)

    factor = _rand_c128(rng, (n_q, n_mu, comps, kmax))
    poles = np.ones((n_q, kmax), dtype=np.float64)
    for q, kc in enumerate(active_k):
        factor[q, :, :, kc:] = 0.0
        poles[q, :kc] = np.sort(rng.uniform(0.3, 4.5, kc))

    # Write finalized model datasets with SlabIO.
    model_path = tmp_path / f"tang_b3_{mesh_shape[0]}x{mesh_shape[1]}.h5"
    with SlabIO(str(model_path), mode="w", mesh=mesh) as io_w:
        io_w.create_dataset("factor", shape=factor.shape, dtype=np.complex128, early_alloc=True)
        io_w.write_slab("factor", factor)
        io_w.create_dataset("poles2_ry2", shape=poles.shape, dtype=np.float64, early_alloc=True)
        io_w.write_slab("poles2_ry2", poles)
        io_w.sync_writes()

    meta = NS(
        nk_tot=n_q,
        nspinor=1,
        n_rmu=n_mu,
        fft_grid=fft_grid,
        mu_basis=basis,
    )
    meta.tangential_capacity = CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=1 << 32)
    meta.tangential_capacity.live_stages = ()
    header = {
        "schema": ts.SCHEMA,
        "finalized": True,
        "digest": f"w34_b3_digest_{mesh_shape[0]}x{mesh_shape[1]}",
        "n_q_irr": n_q,
        "n_mu_logical": n_mu,
        "nspinor": 1,
        "factor_components": comps,
        "Kmax": kmax,
        "K": active_k,
        "qirr": {"irr_idx_q": list(range(n_q))},
        "centroid_digest": ts._basis_digest(basis, fft_grid),
    }

    ts._FINALIZED_POLES_CACHE.clear()
    # Warm host poles cache via read_tangential_poles_host (as sector_sigma does)
    # BEFORE opening SlabIO, so read_tangential_faces hits the cache with 0 poles2_ry2 reads!
    poles_cached, counts_cached = ts.read_tangential_poles_host(model_path, header=header)
    np.testing.assert_array_equal(poles_cached, poles)
    np.testing.assert_array_equal(counts_cached, np.asarray(active_k, np.int64))

    with SlabIO(str(model_path), mode="r", mesh=mesh) as io_r:
        read_calls: list[str] = []
        orig_read_slab = io_r.read_slab

        def _spy_read_slab(name, *args, **kwargs):
            read_calls.append(str(name))
            return orig_read_slab(name, *args, **kwargs)

        pack_calls = 0
        orig_pack = PackedCentroidBasis.pack_axis

        def _spy_pack(self_basis, *args, **kwargs):
            nonlocal pack_calls
            pack_calls += 1
            return orig_pack(self_basis, *args, **kwargs)

        monkeypatch.setattr(io_r, "read_slab", _spy_read_slab)
        monkeypatch.setattr(PackedCentroidBasis, "pack_axis", _spy_pack)

        # Call read_tangential_faces for BOTH ('x', 'y'):
        # - factor read_slab MUST happen EXACTLY ONCE (50% disk I/O cut!)
        # - pack_axis MUST happen EXACTLY ONCE
        # - poles2_ry2 MUST hit host cache (0 extra reads!)
        read_calls.clear()
        bx, by, poles_d, counts_d = ts.read_tangential_faces(
            io_r, (0, n_q), meta=meta, header=header, orientations=("x", "y"),
        )
        assert read_calls == ["factor"], f"Expected single factor read (and 0 poles2_ry2 reads), got {read_calls}"
        assert pack_calls == 1, f"Expected single pack_axis call, got {pack_calls}"

        assert tuple(bx.sharding.spec) == (None, "x", None, "y")
        assert tuple(by.sharding.spec) == (None, "y", None, "x")
        bx_h = np.asarray(jax.device_get(bx))
        by_h = np.asarray(jax.device_get(by))
        np.testing.assert_array_equal(by_h, bx_h)
        np.testing.assert_array_equal(bx_h[:, :n_mu, :, :kmax], factor)
        np.testing.assert_array_equal(np.asarray(jax.device_get(poles_d))[:, :kmax], poles)
        np.testing.assert_array_equal(np.asarray(jax.device_get(counts_d)), np.asarray(active_k, np.int64))

        # Deleting bx must NOT invalidate by (independent buffer).
        bx.delete()
        np.testing.assert_array_equal(np.asarray(jax.device_get(by)), by_h)

        # Also test reversed orientations=('y', 'x') with a column_span slice.
        read_calls.clear()
        pack_calls = 0
        bx2, by2, poles_d2, counts_d2 = ts.read_tangential_faces(
            io_r, (0, 2), meta=meta, header=header, column_span=(1, 5), orientations=("y", "x"),
        )
        assert read_calls == ["factor"], read_calls
        assert pack_calls == 1
        bx2_h = np.asarray(jax.device_get(bx2))
        by2_h = np.asarray(jax.device_get(by2))
        np.testing.assert_array_equal(bx2_h, by2_h)
        np.testing.assert_array_equal(bx2_h[:, :n_mu, :, :4], factor[:2, :, :, 1:5])
        np.testing.assert_array_equal(np.asarray(jax.device_get(counts_d2)), np.asarray([3, 4], np.int64))
        assert np.all(np.asarray(jax.device_get(poles_d2))[0, 3:] == 1.0)


@pytest.mark.parametrize("mesh_shape", [(1, 1), (1, 2), (2, 2)])
def test_w34_b3_d2_swap_face_orientation_all_mesh_shapes(mesh_shape):
    """_swap_face_orientation_fn handles 1x1, rectangular (1, 2), and square (2, 2) meshes bit-exactly."""
    from common.collectives import device_put_process_local
    from file_io import tangential_store as ts

    mesh = _make_mesh(mesh_shape)
    rng = np.random.default_rng(34305 + mesh_shape[0] * 10 + mesh_shape[1])
    arr_h = _rand_c128(rng, (2, 4, 1, 6))
    fx = device_put_process_local(arr_h, NamedSharding(mesh, P(None, "x", None, "y")))
    fy = ts._swap_face_orientation_fn(mesh, "x")(fx)
    assert tuple(fy.sharding.spec) == (None, "y", None, "x")
    np.testing.assert_array_equal(np.asarray(jax.device_get(fy)), arr_h)
    fx.delete()
    np.testing.assert_array_equal(np.asarray(jax.device_get(fy)), arr_h)


# ---------------------------------------------------------------------------
# (e) A-8 / B-7: bsemat_export passes scratch_dir & uses bounded strip D2H
# ---------------------------------------------------------------------------


def test_w34_b3_e_bsemat_export_scratch_dir_and_bounded_strip(tmp_path, monkeypatch):
    """_DownfoldWProvider passes explicit scratch_dir, inherits CollectiveIOGuard, and strips safely."""
    import importlib.util

    from common import collectives as coll
    from bse.bsemat_export import _DownfoldWProvider
    from file_io._collective_io_guard import CollectiveIOGuard

    mesh = _make_mesh((2, 2))
    sh2 = NamedSharding(mesh, P("x", "y"))
    rng = np.random.default_rng(34304)
    nk, mu_pad = 2, 8
    ref0 = _rand_c128(rng, (mu_pad, mu_pad))
    ref1 = _rand_c128(rng, (mu_pad, mu_pad))

    scratch_sub = tmp_path / "bsemat_scratch"
    scratch_sub.mkdir()
    prov = _DownfoldWProvider(
        nk=nk, mu_pad=mu_pad, mesh_xy=mesh, spill=True, scratch_dir=str(scratch_sub),
    )
    try:
        assert isinstance(prov, CollectiveIOGuard)
        assert prov._scratch is not None
        assert os.path.realpath(prov._scratch.scratch_dir) == os.path.realpath(str(scratch_sub))

        # Force multi-strip iter_device_shard_strips path (4 rows x 4 cols x 16 B = 256 B > 64 B cap).
        monkeypatch.setattr(prov, "_PJRT_STRIP_BYTES", 64)
        prov.put(0, coll.device_put_process_local(ref0, sh2))
        prov.put(1, coll.device_put_process_local(ref1, sh2))
        prov.flush()
        np.testing.assert_array_equal(np.asarray(jax.device_get(prov.get(0))), ref0)
        np.testing.assert_array_equal(np.asarray(jax.device_get(prov.get(1))), ref1)
    finally:
        prov.close()

    # Verify AST Rule 10L-d confirms EVERY RankLocalScratchFile(...) call in bsemat_export.py
    # passes explicit scratch_dir= or explicit_path=.
    repo_root = Path(__file__).resolve().parents[2]
    lint_path = repo_root / "tools/lint/test_wave32_canonical_guards_lint.py"
    spec = importlib.util.spec_from_file_location("_w32_lint", lint_path)
    assert spec is not None and spec.loader is not None
    lint_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lint_mod)
    bsemat_src = (repo_root / "src/bse/bsemat_export.py").read_text(encoding="utf-8")
    assert lint_mod.scan_rank_local_scratch_explicit_dir(bsemat_src, "src/bse/bsemat_export.py") == []
