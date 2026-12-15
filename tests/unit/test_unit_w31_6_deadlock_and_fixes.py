"""Wave 31.6 regression tests: rank-0 JAX-compile deadlock guard, efermi pure-NumPy cache,
multi-word memory warning classification, and GPU k-means cell-list threshold."""
from __future__ import annotations

import numpy as np
import pytest


def test_efermi_cached_local_is_pure_host_numpy_zero_jax_calls(monkeypatch):
    """_solve_smearing_cached_local must never invoke jax/jnp inside rank0_read."""
    import jax.numpy as jnp
    from common.collectives import _rank_local_io, in_rank_local_io
    from gw import efermi

    efermi.clear_smearing_cache()

    def _forbid_jax(*_a, **_kw):
        raise AssertionError("JAX call forbidden inside _solve_smearing_cached_local!")

    monkeypatch.setattr(jnp, "asarray", _forbid_jax)
    monkeypatch.setattr(jnp, "array", _forbid_jax)

    E = np.array([[-0.5, -0.1, 0.02, 0.4], [-0.4, -0.05, 0.08, 0.5]], dtype=np.float64)
    w = np.array([0.5, 0.5], dtype=np.float64)

    assert not in_rank_local_io()
    with _rank_local_io():
        assert in_rank_local_io()
        mu_ry, f_phys, mu_hex, f_b64, _key = efermi._solve_smearing_cached_local(
            E, w, 2.0, 0.01, 1.0, 0.0, "fd",
        )
    assert not in_rank_local_io()
    assert isinstance(mu_ry, float) and np.isfinite(mu_ry)
    assert isinstance(f_phys, np.ndarray) and f_phys.shape == E.shape
    assert isinstance(mu_hex, str) and isinstance(f_b64, str)
    # Exact fixed-N constraint satisfied
    assert abs(float(np.sum(w[:, None] * f_phys)) - 2.0) < 1e-10


def test_compile_agreement_refuses_jax_compile_inside_rank_local_io(monkeypatch):
    """GATE rank_local_io_jax_compile refuses any JAX compile inside rank0_read/rank0_transaction."""
    import jax
    import jax.numpy as jnp
    from common import jax_compile_cache as jcc
    from common.collectives import _rank_local_io

    jcc._install_compile_counter()
    s = jcc._STATE
    monkeypatch.setattr(s, "compile_agreement_enabled", True)
    monkeypatch.setattr(s, "proc_idx", 0)
    monkeypatch.setattr(s, "n_proc", 4)
    seq_before = int(s._compile_sequence)

    @jax.jit
    def _fresh_fn(x):
        return x * 3.14159265 + 2.71828182

    with _rank_local_io():
        with pytest.raises(jcc.CompileAgreementError, match="GATE rank_local_io_jax_compile"):
            _fresh_fn(jnp.zeros((13,), dtype=jnp.float64))

    # Must NOT have shifted _compile_sequence on the refused attempt!
    assert int(s._compile_sequence) == seq_before


def test_production_report_classifies_multiword_memory_over_budget_warnings():
    """Multi-word stage names in memory-over-budget warnings must not fall back to [unclassified]."""
    from common.production_report import _legacy_message

    samples = [
        ("WARNING: memory over budget at charge Cplus factor: 1-q host spill needs 4.1 GB/rank",
         "memory_over_budget"),
        ("WARNING: memory over budget at tangential ledger store.read_round_Wc_dWc_ds.254: chosen needs 9.06 GB/rank",
         "memory_over_budget"),
        ("WARNING: memory over budget at tangential scalar passivity eigh stack 1 x 11280^2: whole mesh needs 19.90 GB/rank",
         "memory_over_budget"),
        ("WARNING: memory over budget at Sigma sum-band operands: face needs 1.56 GB/rank",
         "memory_over_budget"),
        ("WARNING: memory: htransform fine-q fH(q) 1-R streamed top block priced over the limit (face 24.3 GB over 20.0 GB); continuing",
         "memory_over_allocator_limit"),
    ]
    for raw, want_code in samples:
        msg, _keep = _legacy_message(raw)
        assert msg is not None, f"failed to parse: {raw}"
        assert msg.id == want_code, f"got {msg.id!r} != {want_code!r} for {raw}"


def test_kmeans_cell_list_default_disabled_for_production_slab_counts():
    """Auto cell-list threshold must stay above production centroid counts (~1e5) to avoid 2D slab slowdown."""
    from centroid import kmeans_isdf as km

    assert km._CELL_LIST_MIN_C >= 1_000_000
    assert km._cell_list_dims(None, 6144) is None
    assert km._cell_list_dims(None, 21743) is None
    assert km._cell_list_dims(None, 86910) is None
    # Explicit min_c override still works for tests and specialized callers.
    assert km._cell_list_dims(None, 160, min_c=64) is not None


def test_sweep_local_k_uneven_and_idle_ranks_zero_compile(monkeypatch):
    """sweep_local_k must do 0 JAX compiles on uneven n_k % P != 0 and warm per_k(0) on idle ranks."""
    import jax
    import jax.numpy as jnp
    from common import collectives as coll
    from common import jax_compile_cache as jcc

    jcc._install_compile_counter()

    # Forbid jnp.stack inside sweep_local_k (must use host np.stack(jax.device_get(blocks)))
    monkeypatch.setattr(
        jnp, "stack",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("jnp.stack forbidden in sweep_local_k")),
    )

    # Pre-warm a tiny per_k device kernel once, then verify sweep_local_k adds 0 compiles
    # across distinct local counts (3, 2, 1) and idle rank (0).
    @jax.jit
    def _block_fn(val):
        return jnp.full((2, 2), val, dtype=jnp.complex128)

    _block_fn(np.complex128(0.0)).block_until_ready()
    compiles_before = int(jcc._STATE.compiles)

    calls_uneven: list[int] = []

    def _per_k(ik: int):
        calls_uneven.append(ik)
        return _block_fn(np.complex128(ik + 1.0))

    vals3, idx3 = coll.sweep_local_k([0, 4, 8], blk=3, item_shape=(2, 2), per_k=_per_k, print_fn=lambda *_: None, n_k=10)
    vals2, idx2 = coll.sweep_local_k([1, 5], blk=3, item_shape=(2, 2), per_k=_per_k, print_fn=lambda *_: None, n_k=10)
    assert int(jcc._STATE.compiles) == compiles_before
    assert idx3.tolist() == [0, 4, 8]
    assert idx2.tolist() == [1, 5, -1]
    np.testing.assert_allclose(vals3[2], 9.0)
    np.testing.assert_allclose(vals2[1], 6.0)
    np.testing.assert_allclose(vals2[2], 0.0)

    # P > n_k: idle rank (ks_local=[]) must evaluate and discard per_k(0) so lazy compiles run on all ranks
    idle_calls: list[int] = []

    def _per_k_idle(ik: int):
        idle_calls.append(ik)
        return _block_fn(np.complex128(ik + 10.0))

    vals_idle, idx_idle = coll.sweep_local_k(
        [], blk=1, item_shape=(2, 2), per_k=_per_k_idle, print_fn=lambda *_: None, n_k=2,
    )
    assert idle_calls == [0]
    assert idx_idle.tolist() == [-1]
    np.testing.assert_allclose(vals_idle, 0.0)
    assert int(jcc._STATE.compiles) == compiles_before

    # n_k == 0: must NOT invoke per_k(0)
    empty_calls: list[int] = []
    vals_empty, idx_empty = coll.sweep_local_k(
        [], blk=1, item_shape=(2, 2), per_k=lambda ik: empty_calls.append(ik), print_fn=lambda *_: None, n_k=0,
    )
    assert empty_calls == []
    assert idx_empty.tolist() == [-1]
    np.testing.assert_allclose(vals_empty, 0.0)


def test_gather_contiguous_processes_jax_array_uneven_pad_zero_compile(monkeypatch):
    """gather_contiguous_processes must convert jax.Array to host before padding (0 JAX compiles)."""
    import jax.numpy as jnp
    from common import collectives as coll
    from common import jax_compile_cache as jcc

    jcc._install_compile_counter()
    monkeypatch.setattr(
        jnp, "pad",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("jnp.pad forbidden in gather_contiguous_processes")),
    )
    monkeypatch.setattr(coll, "process_rank_world", lambda: (3, 4))

    captured: list[np.ndarray] = []

    def _fake_all_gather(arr, *, tiled=False):
        assert isinstance(arr, np.ndarray), f"expected host ndarray, got {type(arr)}"
        assert tiled is True
        captured.append(arr.copy())
        # Simulate 4 ranks each contributing (3, 2) -> (12, 2)
        return np.concatenate([arr, arr, arr, arr], axis=0)

    monkeypatch.setattr(coll, "all_gather_processes", _fake_all_gather)

    local_dev = jnp.asarray([[7.0, 8.0]], dtype=jnp.float64)  # trailing rank: n_loc=1 < per_rank=3 for n_total=10
    compiles_before = int(jcc._STATE.compiles)
    out = coll.gather_contiguous_processes(local_dev, n_total=10)
    assert int(jcc._STATE.compiles) == compiles_before
    assert len(captured) == 1
    assert captured[0].shape == (3, 2)
    np.testing.assert_array_equal(captured[0][0], [7.0, 8.0])
    np.testing.assert_array_equal(captured[0][1:], 0.0)
    assert out.shape == (10, 2)


def test_compile_ahead_refused_inside_rank_local_io_and_rank0_read_error_decode(monkeypatch):
    """compile_ahead fails fast inside _rank_local_io before lowering/slot/pool; rank0_read decodes it."""
    import jax
    from common import collectives as coll
    from common import jax_compile_cache as jcc
    from file_io import commit_state as cs

    s = jcc._STATE
    seq_before = int(s._compile_sequence)
    lower_called = False

    class _FakeProg:
        def lower(self, *_a):
            nonlocal lower_called
            lower_called = True
            raise AssertionError("program.lower must not run inside _rank_local_io")

    monkeypatch.setattr(
        jcc, "_pool",
        lambda: (_ for _ in ()).throw(AssertionError("_pool must not be created inside _rank_local_io")),
    )
    with coll._rank_local_io():
        with pytest.raises(jcc.CompileAgreementError, match="GATE rank_local_io_jax_compile"):
            jcc.compile_ahead(_FakeProg(), jax.ShapeDtypeStruct((4,), np.float64))
    assert not lower_called
    assert int(s._compile_sequence) == seq_before

    # rank0_read_payload at P=1 sets _rank_local_io nesting identically to P>1
    seen_inside = []
    assert not coll.in_rank_local_io()
    got = cs.rank0_read_payload("dummy.h5", stage="test", read=lambda: seen_inside.append(coll.in_rank_local_io()) or 42)
    assert got == 42
    assert seen_inside == [True]
    assert not coll.in_rank_local_io()
    assert "in_rank_local_io" in coll.__all__

    # Peer error resolver maps CompileAgreementError back to CompileAgreementError (not RuntimeError)
    assert coll._resolve_rank0_read_error("CompileAgreementError") is jcc.CompileAgreementError

    # rank0_read at P > 1 refuses missing coordination client clearly
    from jax._src.distributed import global_state
    monkeypatch.setattr(coll, "process_count", lambda: 4)
    monkeypatch.setattr(global_state, "client", None)
    with pytest.raises(RuntimeError, match="distributed coordination client"):
        coll.rank0_read("dummy.h5", stage="test_no_client", read=lambda: 1)


def test_kminusq_index_map_fast_rational_and_periodic_cell_hash_fallback():
    """_get_kminusq_index_map handles 7-digit rounded uniform grids and noisy non-uniform grids fast & bit-exact."""
    import time
    from symmetry_maps.maps import SymMaps, _uniform_kminusq_index_map

    # 1. 7-digit rounded 12x12x12 grid (nk=1728) where exact 1e-8 _uniform_kminusq_index_map misses!
    grid = (12, 12, 12)
    coords = np.stack(np.unravel_index(np.arange(int(np.prod(grid))), grid), axis=1)
    shift = np.array([1.0 / 24.0, 0.0, 1.0 / 36.0])
    full_exact = (coords / np.array(grid, dtype=np.float64)) + shift[None, :]
    full_7d = np.round(full_exact, 7)
    q_sub_coords = coords[::9]  # 192 q-points
    q_7d = np.round(q_sub_coords / np.array(grid, dtype=np.float64), 7)

    assert _uniform_kminusq_index_map(full_7d, q_7d) is None
    t0 = time.perf_counter()
    got = SymMaps._get_kminusq_index_map(full_7d, q_7d, name="q_7d")
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"rational uniform fallback took too long: {elapsed:.2f}s"

    # Compare bit-exact against integer modulo reference
    ref_coords = (coords[:, None, :] - q_sub_coords[None, :, :]) % np.array(grid)[None, None, :]
    ref = (ref_coords[..., 0] * grid[1] * grid[2] + ref_coords[..., 1] * grid[2] + ref_coords[..., 2]).astype(np.int32)
    np.testing.assert_array_equal(got, ref)

    # 2. Non-uniform noisy subset grid (bypasses both uniform arms -> vectorized searchsorted + cKDTree)
    # Build a small periodic subgroup with slight 1e-5 perturbation (well inside 1e-4 L1 tolerance)
    rng = np.random.default_rng(316)
    sub_grid = (4, 4, 2)
    c_sub = np.stack(np.unravel_index(np.arange(32), sub_grid), axis=1)
    # Drop half the points so it is NOT a full uniform grid, keep a subgroup: even x -> 16 points
    keep = (c_sub[:, 0] % 2 == 0)
    full_irr = (c_sub[keep] / np.array(sub_grid, dtype=np.float64))
    q_irr = full_irr.copy()
    # Add 1e-5 noise to force cKDTree fallback (misses 1e-8 exact hash)
    full_noisy = full_irr + rng.uniform(-1e-5, 1e-5, size=full_irr.shape)
    q_noisy = q_irr + rng.uniform(-1e-5, 1e-5, size=q_irr.shape)
    got_irr = SymMaps._get_kminusq_index_map(full_noisy, q_noisy, name="q_irr")

    # Brute-force reference
    ref_irr = np.empty((len(full_noisy), len(q_noisy)), dtype=np.int32)
    for ik in range(len(full_noisy)):
        for iq in range(len(q_noisy)):
            delta = full_noisy - (full_noisy[ik] - q_noisy[iq])[None, :]
            delta -= np.round(delta)
            ref_irr[ik, iq] = int(np.argmin(np.sum(np.abs(delta), axis=1)))
    np.testing.assert_array_equal(got_irr, ref_irr)

    # 3. Off-grid q point (> 1e-4 L1) raises ValueError; duplicate k-points raise ValueError
    with pytest.raises(ValueError, match="not found in k-point grid"):
        SymMaps._get_kminusq_index_map(full_noisy, np.array([[0.1234, 0.5678, 0.9101]]), name="bad_q")
    with pytest.raises(ValueError, match="periodic duplicates"):
        SymMaps._get_kminusq_index_map(np.vstack([full_irr, full_irr[:1] + 1.0]), q_irr[:1], name="dup")


def test_density_symmetry_gvecs_materialized_and_gate_prefix_preserved(monkeypatch):
    """P>=16 idle ranks materialize _gvecs_raw unconditionally, and GATE prefix propagates to peers."""
    from symmetry_maps import density_symmetry_check as dsc

    touches = []

    class _FakeLoader:
        path = "/nonexistent/wfn_for_test.h5"
        nspin = 1
        nspinor = 2
        nbands = 2
        ntran = 1
        nkpts = 2
        num_electrons = 2.0
        fft_grid = (2, 2, 2)
        kpoints = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
        kweights = np.array([0.5, 0.5], dtype=np.float64)
        sym_matrices = np.eye(3, dtype=np.int64)[None, :, :]
        physical_density_band_stop = 1
        kpt_starts = np.array([0, 1], dtype=np.int64)
        ngk = np.array([1, 1], dtype=np.int64)

        @property
        def _gvecs_raw(self):
            touches.append("gvecs")
            return np.zeros((2, 3), dtype=np.int64)

        def physical_density_occupations(self, **_kw):
            return np.ones((2, 2), dtype=np.float64)

    loader = _FakeLoader()
    # 1. _stamp_identity touches _gvecs_raw BEFORE os.stat fails on nonexistent path
    assert dsc._stamp_identity(loader, 1, 1e-4, 12) is None
    assert touches == ["gvecs"]

    # 2. _check_two_component_trs on idle rank (rank=15, world=16 > len(evidence)) still touches _gvecs_raw
    #    AND if a peer reported GATE error (code 2.0), raises RuntimeError starting with "GATE "
    touches.clear()
    monkeypatch.setattr(dsc, "_evidence_partition", lambda _l: (15, 16))
    monkeypatch.setattr(dsc, "_warm_theta_gemm", lambda _n: None)
    monkeypatch.setattr(dsc, "_merge_process_evidence", lambda row, _w: np.concatenate([row[:-1], [2.0]]))
    with pytest.raises(RuntimeError, match=r"^GATE "):
        dsc._check_two_component_trs(loader, tol_trs=1e-4, max_k=12, nocc=1)
    assert touches == ["gvecs"]


def test_fft_probe_guards_atexit_guards_and_elpa_threads_agreement(monkeypatch, tmp_path):
    """Verify _probe_kdft agreement, _probe_kconv_compile legacy P>1 guard, atexit guards, and elpa_threads min."""
    import importlib
    import jax
    from types import SimpleNamespace
    from ffi import fft as F
    from ffi import io as fio
    from ffi.common import broadcast as bc
    from ffi.common import ffi_loader
    from distrib_la import _cusolvermp, _elpa, _mesh_ctx
    dla_plan = importlib.import_module("distrib_la.plan")

    # 1. _probe_kdft agrees need_probe via reduce_bytes_to_all (cold peer forces warm rank to probe too)
    fake_dev = SimpleNamespace(process_index=0, device_kind="AMD Instinct MI250X")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev]]))
    probe_calls = []
    stamp_writes = []
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(jax, "process_index", lambda: 1)
    monkeypatch.setattr(F, "_local_mesh_dev", lambda _m: fake_dev)
    monkeypatch.setattr(F, "cubin_cache_dir", lambda: str(tmp_path))
    monkeypatch.setattr(F, "_kdft_ready_stamp_payload", lambda _d: {"schema": 1})
    monkeypatch.setattr(F, "_has_valid_kconv_ready_stamp", lambda _d, _p: True)  # local warm!
    monkeypatch.setattr(
        bc, "reduce_bytes_to_all",
        lambda buf, *, key, reduce, **_k: reduce([buf, np.asarray([1], dtype=np.uint8)]),  # peer cold!
    )
    monkeypatch.setattr(F, "_probe_kdft_jit", lambda x, _d: (probe_calls.append(1) or np.array([[1.0], [1.0]])))
    monkeypatch.setattr(F, "_write_kconv_ready_stamp", lambda *_a: stamp_writes.append(1))
    monkeypatch.setattr(jax, "default_device", lambda _d: __import__("contextlib").nullcontext())
    F._probe_kdft(fake_mesh)
    assert probe_calls == [1], "warm rank must still run _probe_kdft_jit when any peer is cold"
    assert stamp_writes == [], "only rank 0 may write ready stamp at P > 1"

    # 2. _probe_kconv_compile refuses legacy .so at P > 1 BEFORE invoking _probe_kconv_jit_legacy
    monkeypatch.setattr(ffi_loader, "loaded_lib", lambda _p: SimpleNamespace())  # lacks lrx_kconv_probe_toolchain
    monkeypatch.setattr(
        F, "_probe_kconv_jit_legacy",
        lambda *_a: (_ for _ in ()).throw(AssertionError("_probe_kconv_jit_legacy must not run at P > 1")),
    )
    with pytest.raises(RuntimeError, match="lrx_kconv_probe_toolchain"):
        F._probe_kconv_compile(fake_mesh)

    # 3. Abnormal-exit atexit guards skip collective teardown when _ABNORMAL_EXIT is True
    monkeypatch.setattr(fio, "_ABNORMAL_EXIT", True)
    monkeypatch.setattr(fio, "_FILE_CTXS", {"x": SimpleNamespace(ctx=99, platform="cpu")})
    monkeypatch.setattr(ffi_loader, "phdf5_close", lambda *_a, **_k: pytest.fail("must skip phdf5_close on abnormal exit"))
    fio._atexit_close_all()

    monkeypatch.setattr(_mesh_ctx, "_ABNORMAL_EXIT", True)
    monkeypatch.setattr(_mesh_ctx, "_CACHE", {("cpu", 1, 1): (99, "cpu")})
    monkeypatch.setattr(_mesh_ctx.loader, "destroy_mesh_context", lambda *_a, **_k: pytest.fail("must skip destroy_mesh_context"))
    _mesh_ctx._atexit_teardown()

    monkeypatch.setattr(_cusolvermp, "_ABNORMAL_EXIT", True)
    monkeypatch.setattr(_cusolvermp, "_CTX_CACHE", {(2, 2, True): 99})
    monkeypatch.setattr(_cusolvermp.loader, "get_lib", lambda *_a: pytest.fail("must skip cusolvermp teardown"))
    _cusolvermp._atexit_teardown()

    # 4. elpa_threads() agrees min across ranks via _exchange at P > 1 and caches result
    monkeypatch.setattr(_elpa, "_AGREED_ELPA_THREADS", None)
    monkeypatch.setattr(_elpa, "_local_elpa_threads", lambda: 16)
    ex_calls = []
    monkeypatch.setattr(dla_plan, "_exchange", lambda tag, payload: (ex_calls.append((tag, payload)) or [{"v": 16}, {"v": 6}, {"v": 8}, {"v": 16}]))
    assert _elpa.elpa_threads() == 6
    assert _elpa.elpa_threads() == 6  # cached!
    assert len(ex_calls) == 1
    monkeypatch.setattr(_elpa, "_AGREED_ELPA_THREADS", None)
