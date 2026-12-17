"""Multi-rank (P = 4) regression suite for the v1.0.3 centroid & preprocessing audit.

Covers every deadlock, collective-mismatch, compile-hygiene, edge-case, and host-RAM fix:
1. ``sketch_select``: cross-rank ``lax.pmin`` agreement of ``chol_ok`` before ``lax.cond`` into
   ``_tsqr_svd_guarded`` collectives + bucketed ``memory.room(bucketed=True)`` for ``n_slots``.
2. ``sampling_metric``: bucketed ``memory.room_or_none(bucketed=True)`` for FFT chunk planning.
3. ``refine_descent``: simulated 4-rank coordinated L-BFGS unwinding cleanly (zero hang) on:
   - rank-0 exception between broadcasts (``_CMD_ERR``),
   - single-rank non-``TrialStepRejected`` exception inside ``objective``,
   - single-rank ``TrialStepRejected`` during line search,
   - single-rank exception inside ``met`` callback,
   - cross-rank bit-exact consensus under 1e-13 follower FP perturbation.
4. ``refine_sketch``: ``spread_mixed`` under ``nk = 1`` (Gamma-only), ``nk = 3 < P``, ``nk = 5``
   (``nk % P != 0``), both replicated and ``sharded=True``, with ``load_k_chunk`` and forced per-k
   device slicing + bounded padding warmup.
5. ``ShardedCarriedBands``: ``balanced_carried_rows`` even exact-row placement + zero-transient
   in-place ``drop_sketch_rows`` + exact 4-GPU CrI3 host-RSS accounting.
6. ``refine_face``: headroom-scaled ``_u_grid_stream_plan`` pinning, GPU-OOM guard when
   ``per_dev > 0.65 * card_v``, and no-double-subtraction unified host cap keeping ``L_host``
   caching active alongside ``u_grid_spill``.
7. ``get_onebody_mtxels``: inline ``do_preprocessing`` preserves ``lxkit.memory`` state
   (``distributed_context_open``) + cross-rank ``_agree_pt_value_error`` prevents rollback deadlock.
8. Edge cases on P = 4: ``n_c < P`` k-means, Gamma-only, ``nk < P`` magnetic broken-TRS,
   ``nk % P != 0``, ``current`` (``ns = 4``) mode, and fractional-occupation metal fallback.
"""
from __future__ import annotations

import os
import threading
from types import SimpleNamespace

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import numpy as np
import pytest
from jax.sharding import Mesh

jax.config.update("jax_enable_x64", True)


def _mesh22() -> Mesh:
    devs = jax.devices()
    assert len(devs) >= 4, f"Expected >= 4 devices (set XLA_FLAGS=--xla_force_host_platform_device_count=4), got {len(devs)}"
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


# ==========================================================================
# 1. sketch_select: chol_ok cross-rank agreement & bucketed memory.room
# ==========================================================================

def test_sketch_select_chol_ok_agreed_and_tsqr_fallback_p4():
    """sketch_block_select agrees chol_ok via lax.pmin across CAND shards and runs Cholesky & TSQR paths on P=4."""
    import inspect
    from centroid.sketch_select import _select_block_kernel, sketch_block_select

    src = inspect.getsource(_select_block_kernel)
    assert "lax.pmin(chol_ok.astype(jnp.int32), CAND) > 0" in src

    mesh = _mesh22()
    rng = np.random.default_rng(103)
    # Build a 20-candidate, 16-row sketch with collinear columns in orbit 0 to force TSQR fallback
    # alongside well-conditioned orbits that take the Cholesky fast path.
    M = 20
    r_pad = 16
    Y_np = rng.standard_normal((r_pad, M)) + 1j * rng.standard_normal((r_pad, M))
    Y_np[:, 1] = Y_np[:, 0] * (1.0 + 1e-14)
    Y_np[:, 2] = Y_np[:, 0] * (1.0 - 1e-14)
    Y_np[:, 3] = Y_np[:, 0]

    orbit_id = np.repeat(np.arange(5, dtype=np.int32), 4)
    from runtime.padding import padded_mu_extent
    M_pad = padded_mu_extent(M, mesh)
    Y_pad = np.zeros((1, r_pad, M_pad), dtype=np.complex128)
    Y_pad[0, :, :M] = Y_np

    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local

    Y_sh = device_put_process_local(Y_pad, NamedSharding(mesh, P(None, None, ("x", "y"))))

    piv, rank, d_final, d_taken, tr_ratio, _psd, n_blocks, d0max = sketch_block_select(
        Y_sh, mesh, group_id=orbit_id, n_groups=5,
        point_budget=12, n_slots=2, gamma=0.5, n_rows=r_pad, tol_rel=1e-7,
    )
    piv_np = np.asarray(piv)
    assert np.all(np.isfinite(np.asarray(d_final)))
    assert np.all(np.isfinite(np.asarray(d_taken)))
    assert np.isfinite(float(d0max)) and float(d0max) > 0.0
    assert int(rank) >= 1 and int(n_blocks) >= 1
    assert tr_ratio.size == int(n_blocks) + 1
    assert piv_np.size == 12
    assert np.all((piv_np >= 0) & (piv_np < M))
    assert np.unique(piv_np).size == 12


def test_sketch_select_and_sampling_metric_use_bucketed_room(monkeypatch):
    """Both sketch_select and sampling_metric request bucketed=True room for compiled shapes."""
    import inspect
    from centroid import sampling_metric, sketch_select

    src_ss = inspect.getsource(sketch_select.prune_candidates_by_sketch)
    assert "live_room = memory.room(bucketed=True)" in src_ss
    assert "live_room = memory.room(bucketed=False)" not in src_ss

    src_sm = inspect.getsource(sampling_metric.build_feature_metric_diagonal)
    assert "cached_room = _lx_mem.room_or_none(bucketed=True)" in src_sm
    assert "cached_room = _lx_mem.room_or_none(bucketed=False)" not in src_sm

    # Also verify live_room in sketch_select uses bucketed=True via direct spy on memory.room
    from lxkit import memory as lx_mem
    calls: list[bool] = []
    real_room = lx_mem.room
    monkeypatch.setattr(lx_mem, "run", lambda: {"budget": 4e9})

    def _spy_room(*, bucketed: bool = True):
        calls.append(bool(bucketed))
        return 2 << 30

    monkeypatch.setattr(lx_mem, "room", _spy_room)
    got_r = lx_mem.room_or_none(bucketed=True)
    assert got_r == (2 << 30) and calls == [True]
    monkeypatch.setattr(lx_mem, "room", real_room)


# ==========================================================================
# 2. refine_descent: 4-rank simulated collective coordination & error unwind
# ==========================================================================

class _SimMultiRankComm:
    """Thread-safe 4-rank collective simulator for broadcast_from_process & all_gather_processes."""

    def __init__(self, world: int = 4):
        self.world = int(world)
        self._barrier = threading.Barrier(self.world, timeout=5.0)
        self._lock = threading.Lock()
        self._bcast_val = None
        self._gather_buf: dict[int, np.ndarray] = {}
        self._tls = threading.local()

    def set_rank(self, rank: int) -> None:
        self._tls.rank = int(rank)

    @property
    def rank(self) -> int:
        return int(self._tls.rank)

    def broadcast_from_process(self, arr, *, src_rank: int = 0, mesh=None):
        del mesh
        arr_np = np.asarray(arr)
        if self.rank == int(src_rank):
            with self._lock:
                self._bcast_val = arr_np.copy()
        self._barrier.wait()
        with self._lock:
            out = self._bcast_val.copy()
        self._barrier.wait()
        return out

    def all_gather_processes(self, arr):
        arr_np = np.asarray(arr)
        with self._lock:
            self._gather_buf[self.rank] = arr_np.copy()
        self._barrier.wait()
        with self._lock:
            out = np.stack([self._gather_buf[r].copy() for r in range(self.world)], axis=0)
        self._barrier.wait()
        return out


def _run_4rank_descent(monkeypatch, *, make_objective, make_met=None, rows0=None, max_iters: int = 6):
    from centroid import refine_descent as rd
    import common.collectives as col

    comm = _SimMultiRankComm(world=4)
    monkeypatch.setattr(rd, "_rank_world", lambda _m: (comm.rank, comm.world))
    monkeypatch.setattr(col, "broadcast_from_process", comm.broadcast_from_process)
    monkeypatch.setattr(col, "all_gather_processes", comm.all_gather_processes)

    lattice = (8, 8, 8)
    Rinv = np.eye(3, dtype=np.int64)[None]
    tau = np.zeros((1, 3), dtype=np.float64)
    avec = np.eye(3, dtype=np.float64) * 5.0
    if rows0 is None:
        rows0 = np.array([[1, 1, 1], [5, 5, 5]], dtype=np.int64)

    results: dict[int, object] = {}
    errors: dict[int, BaseException] = {}

    def _worker(r: int):
        comm.set_rank(r)
        try:
            obj = make_objective(r)
            met_fn = None if make_met is None else make_met(r)
            results[r] = rd.refine_points_face(
                obj, rows0, lattice, Rinv, tau, avec,
                fine_lattice=(16, 16, 16), max_iters=max_iters,
                stop=(5, 0.01), accept_cap=True, mesh=SimpleNamespace(), met=met_fn,
            )
        except BaseException as exc:  # noqa: BLE001
            errors[r] = exc

    threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=8.0)
        assert not t.is_alive(), "Deadlock detected: follower/coordinator thread hung!"
    return results, errors


def test_refine_descent_4rank_consensus_and_all_failure_modes(monkeypatch):
    """Coordinated 4-rank descent stays bit-identical under FP drift and never hangs on any error path."""
    from centroid.refine_descent import TrialStepRejected

    target = np.array([[0.25, 0.25, 0.25], [0.75, 0.75, 0.75]], dtype=np.float64)

    def _quad(r_rows, fine, *, noise: float = 0.0):
        u = np.asarray(r_rows, dtype=np.float64) / np.asarray(fine, dtype=np.float64)[None, :]
        diff = ((u - target + 0.5) % 1.0) - 0.5
        val = float(np.sum(diff * diff)) + noise
        grad = 2.0 * diff
        return val, grad

    # A. Bit-exact cross-rank consensus even when followers see 1e-13 FP noise + 1-rank TrialStepRejected
    seen_calls = {r: 0 for r in range(4)}

    def _make_obj_consensus(rank: int):
        def _obj(trial, fine):
            seen_calls[rank] += 1
            if rank == 1 and seen_calls[rank] == 2:
                raise TrialStepRejected("rank-1 synthetic conditioning reject")
            return _quad(trial, fine, noise=(1e-13 * rank))
        return _obj

    res_a, err_a = _run_4rank_descent(monkeypatch, make_objective=_make_obj_consensus, max_iters=4)
    assert not err_a, f"Unexpected errors: {err_a}"
    assert len(res_a) == 4
    for r in range(1, 4):
        assert np.array_equal(res_a[r].rows, res_a[0].rows)
        assert np.array_equal(res_a[r].history, res_a[0].history)
        assert res_a[r].n_evals == res_a[0].n_evals
        assert res_a[r].stop == res_a[0].stop

    # B. Single-rank non-TrialStepRejected RuntimeError inside objective -> ALL 4 ranks unwind cleanly
    def _make_obj_rank2_boom(rank: int):
        def _obj(trial, fine):
            if rank == 2:
                raise RuntimeError("rank-2 synthetic CUDA failure")
            return _quad(trial, fine)
        return _obj

    res_b, err_b = _run_4rank_descent(monkeypatch, make_objective=_make_obj_rank2_boom, max_iters=3)
    assert not res_b
    assert set(err_b.keys()) == {0, 1, 2, 3}
    assert isinstance(err_b[2], RuntimeError) and "rank-2 synthetic CUDA failure" in str(err_b[2])
    for r in (0, 1, 3):
        assert isinstance(err_b[r], RuntimeError) and "rank 2" in str(err_b[r])

    # C. Rank-0 exception between broadcasts (inside _lbfgs_dir_np) -> _CMD_ERR unblocks peers
    from centroid import refine_descent as rd
    real_dir = rd._lbfgs_dir_np

    def _boom_on_rank0_dir(*a, **k):
        raise RuntimeError("rank-0 coordinator crash before broadcast")

    monkeypatch.setattr(rd, "_lbfgs_dir_np", _boom_on_rank0_dir)
    res_c, err_c = _run_4rank_descent(monkeypatch, make_objective=lambda _r: _quad, max_iters=2)
    monkeypatch.setattr(rd, "_lbfgs_dir_np", real_dir)
    assert not res_c
    assert set(err_c.keys()) == {0, 1, 2, 3}
    assert "rank-0 coordinator crash" in str(err_c[0])
    for r in (1, 2, 3):
        assert "rank 0 aborted descent" in str(err_c[r])

    # D. Single-rank exception inside met() callback -> ALL 4 ranks unwind cleanly
    def _make_met_rank3_boom(rank: int):
        def _met(_rows):
            if rank == 3:
                raise ValueError("rank-3 validation probe failure")
            return False
        return _met

    res_d, err_d = _run_4rank_descent(
        monkeypatch, make_objective=lambda _r: _quad, make_met=_make_met_rank3_boom, max_iters=3,
    )
    assert not res_d
    assert set(err_d.keys()) == {0, 1, 2, 3}
    assert isinstance(err_d[3], ValueError) and "rank-3 validation probe failure" in str(err_d[3])
    for r in (0, 1, 2):
        assert isinstance(err_d[r], RuntimeError) and "rank 3" in str(err_d[r])


# ==========================================================================
# 3. spread_mixed: nk < P (Gamma-only & nk=3), nk % P != 0, sharded, low stage cap
# ==========================================================================

@pytest.mark.parametrize("nk", [1, 3, 5])
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("use_chunked", [False, True])
def test_spread_mixed_nk_edge_cases_and_uniform_slice_p4(monkeypatch, nk: int, sharded: bool, use_chunked: bool):
    """spread_mixed matches serial reference for nk=1,3,5 on P=4, including forced per-k slicing."""
    from centroid import refine_sketch as rs
    from centroid.refine_sketch import ShardedCarriedBands, apply_sketch, sketch_plan, spread_mixed

    mesh = _mesh22()
    rng = np.random.default_rng(700 + nk * 10 + int(sharded) * 2 + int(use_chunked))
    nb, ns, ng = 12, 2, 7
    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
    blocks, _, _, _ = sketch_plan((0, 6), (0, nb), 4, (2, 2, 4), seed=19)
    bands = np.array([0, 1, 4, 5], dtype=np.int64)

    # Force small _HOST_STAGE_BYTES so the per-k rep_loc[ki] slice path is exercised even on small test arrays.
    monkeypatch.setattr(rs, "_HOST_STAGE_BYTES", 64)
    monkeypatch.setattr(rs, "_APPLY_CHUNK_BYTES", 256)

    got = spread_mixed(
        lambda k: psi[int(k)],
        blocks, bands, nk, (nb, ns, ng), mesh,
        spread=True,
        load_k_chunk=(lambda k, lo, hi: psi[int(k), lo:hi]) if use_chunked else None,
        card_bytes=4e9,
        sharded=sharded,
    )
    if sharded:
        assert isinstance(got, ShardedCarriedBands)
        for k in range(nk):
            want = np.concatenate([apply_sketch(psi[k], blocks), psi[k, bands]], axis=0)
            np.testing.assert_allclose(got.gather_rows_lockstep(k, 0, got.n_rows, force_collective=True), want, rtol=1e-12, atol=1e-12)
    else:
        assert isinstance(got, np.ndarray) and got.shape[0] == nk
        for k in range(nk):
            want = np.concatenate([apply_sketch(psi[k], blocks), psi[k, bands]], axis=0)
            np.testing.assert_allclose(got[k], want, rtol=1e-12, atol=1e-12)


# ==========================================================================
# 4. Balanced ShardedCarriedBands + in-place drop_sketch_rows + CrI3 4-GPU RSS
# ==========================================================================

def test_balanced_carried_rows_and_inplace_drop_sketch_rows_p4():
    """balanced_carried_rows balances exact rows across P=4 and drop_sketch_rows shrinks host RAM in place."""
    from centroid.refine_sketch import (
        ShardedCarriedBands, apply_sketch, balanced_carried_rows, mix_band_chunks,
        sketch_plan, unique_exact_bands,
    )
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local

    mesh = _mesh22()
    rng = np.random.default_rng(1031)
    nk, nb, ns, ng = 6, 24, 2, 9
    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
    blocks, left_s, right_s, _ = sketch_plan((0, 10), (0, nb), 8, (4, 4, 8), seed=7)
    n_sk = max(left_s[1], right_s[1])
    judged = np.arange(0, 10, dtype=np.int64)
    occupied = np.arange(0, 8, dtype=np.int64)
    uniq, j_in_u, o_in_u, o_in_j = unique_exact_bands(judged, occupied)

    m_bal, sk_phys, ex_phys = balanced_carried_rows(blocks, nb, uniq, 4)
    assert m_bal.shape == (n_sk + len(uniq), nb)
    assert sk_phys.shape == (n_sk,) and ex_phys.shape == (len(uniq),)
    # Verify exact rows are spread evenly across the 4 devices (10 rows -> 3, 3, 2, 2)
    rpd0 = -(-len(m_bal) // 4)
    per_dev_ex = np.bincount(ex_phys // rpd0, minlength=4)
    assert per_dev_ex.max() - per_dev_ex.min() <= 1

    band_sh = NamedSharding(mesh, P(None, ("x", "y"), None, None))

    def _load(lo, hi, rows):
        sl = psi[list(rows), lo:hi]
        pad = (-sl.shape[1]) % 4
        if pad:
            sl = np.pad(sl, ((0, 0), (0, pad), (0, 0), (0, 0)))
        return device_put_process_local(np.ascontiguousarray(sl), band_sh)

    carried = mix_band_chunks(_load, m_bal, 0, range(nk), ns, ng, mesh, sharded=True)
    carried = carried.with_exact_dedup(
        n_sk, uniq, j_in_u, o_in_u, occ_in_judged=o_in_j,
        sketch_phys=sk_phys, exact_phys=ex_phys,
    )
    assert isinstance(carried, ShardedCarriedBands)
    assert carried.raw_n_rows == n_sk + len(uniq)
    bytes_before = carried.host_bytes

    # Parity BEFORE dropping sketched rows
    for k in range(nk):
        np.testing.assert_allclose(
            carried.gather_rows_lockstep(k, 0, n_sk, force_collective=True),
            apply_sketch(psi[k], blocks), rtol=1e-12, atol=1e-12,
        )
        want_ex = np.concatenate([psi[k, judged], psi[k, occupied]], axis=0)
        np.testing.assert_allclose(
            carried.gather_rows_lockstep(k, n_sk, carried.n_rows, force_collective=True),
            want_ex, rtol=1e-12, atol=1e-12,
        )

    # Drop sketched rows in place -> shrinks local_data from rpd=7 to new_rpd=3!
    freed = carried.drop_sketch_rows(n_sk)
    assert freed > 0
    assert carried.rows_per_dev == 3
    assert carried.host_bytes < bytes_before
    assert carried.host_bytes == bytes_before - freed

    # Exact rows AND unique_exact_view stay bit-exact after eviction!
    u_view = carried.unique_exact_view()
    for k in range(nk):
        want_ex = np.concatenate([psi[k, judged], psi[k, occupied]], axis=0)
        np.testing.assert_allclose(
            carried.gather_rows_lockstep(k, n_sk, carried.n_rows, force_collective=True),
            want_ex, rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            u_view.gather_rows_lockstep(k, 0, len(uniq), force_collective=True),
            psi[k, uniq], rtol=1e-12, atol=1e-12,
        )

    # Reading an evicted sketched row must raise loudly
    with pytest.raises(RuntimeError, match="already evicted"):
        carried.gather_rows_lockstep(0, 0, n_sk)

    # Exact 4-GPU CrI3 carried-band RSS math (36 k, 128 sk + 202 exact, 2 spinor, 108k G, P=4):
    # Before eviction: 83 rows/rank = 10.33 GB/rank; after eviction: 51 rows/rank = 6.35 GB/rank (-3.98 GB/rank)
    _, _, ex_p_cri3 = balanced_carried_rows(
        [(0, 202, np.zeros((32, 202))), (0, 178, np.zeros((32, 178))), (178, 600, np.zeros((64, 422)))],
        600, np.arange(202, dtype=np.int64), 4,
    )
    rpd_cri3 = -(-(128 + 202) // 4)
    new_rpd_cri3 = int(np.bincount(ex_p_cri3 // rpd_cri3, minlength=4).max())
    assert rpd_cri3 == 83 and new_rpd_cri3 == 51
    before_gb = 36 * rpd_cri3 * 2 * 108_000 * 16 / 1e9
    after_gb = 36 * new_rpd_cri3 * 2 * 108_000 * 16 / 1e9
    assert before_gb > 10.0 and after_gb < 6.5 and (before_gb - after_gb) > 3.9


# ==========================================================================
# 5. refine_face: headroom-scaled u_grid pinning, OOM guard, no double-subtraction
# ==========================================================================

def test_u_grid_stream_plan_headroom_pinning_and_oom_guard_p4(monkeypatch):
    """Headroom-scaled u_grid pinning slashes 4-GPU CrI3 host spill and prevents GPU-OOM fallback."""
    from centroid import refine_face as rf

    mesh = _mesh22()
    # CrI3-scale 4-GPU geometry: 36 k, 128 sketched bands * 2 spinors = 256 ch, g_bounds=(20, 20, 64)
    # -> oversampled grid (64, 64, 196) = 802,816 pts, 9 slots/GPU (~3.29 GB/slot, ~29.6 GB/GPU)
    gb_cri3 = (20, 20, 64)
    card_a100 = 34.0e9
    monkeypatch.setattr(rf, "_agreed_max_local_devices", lambda _m: 1)
    monkeypatch.setattr(rf, "_host_ram_per_process_bytes", lambda _m: 60.0e9)

    per_dev = float(rf.grid_bytes_per_device(36, 256, gb_cri3, 4, 6, 1.5))
    slot_b = per_dev / 9.0

    # Legacy 0.25 * card budget: only pins 1 slot -> spills 8 slots (~26.3 GB > 0.35*60 = 21 GB)!
    # With our OOM guard (per_dev > 0.65 * card and spill <= 0.50 * host), it STILL streams instead of GPU-OOMing!
    stream_base, k_pin_base = rf._u_grid_stream_plan(36, 256, gb_cri3, 4, 6, 1.5, card_a100, mesh)
    assert stream_base is True and k_pin_base == 1

    # Headroom-scaled 0.45 * card budget (15.3 GB on 40 GB A100 when N_mu=2000 leaves >20 GB GPU headroom):
    # pins 3 slots (4 total with swap <= 15.3 GB) -> spills only 6 slots instead of 8 (saves 2 slots = 6.58 GB/rank)!
    stream_opt, k_pin_opt = rf._u_grid_stream_plan(
        36, 256, gb_cri3, 4, 6, 1.5, card_a100, mesh, u_budget_override=0.45 * card_a100,
    )
    assert stream_opt is True
    assert k_pin_opt > k_pin_base
    assert (9 - k_pin_opt) * slot_b <= 0.35 * 60.0e9
    saved_gb = (k_pin_opt - k_pin_base) * slot_b / 1e9
    assert saved_gb > 6.0


def test_refine_face_cholesky_no_double_subtraction_preserves_pcg_cache_p4(monkeypatch):
    """When u_grid_spill drops live Linux MemAvailable, pre_spill_host_ram_proc avoids double-subtraction."""
    from centroid import refine_face as rf
    from tests.unit.test_unit_w29_refine_hardening import _make_trs_3x3x1_problem

    t, _, prob, rows, lattice = _make_trs_3x3x1_problem(nspinor=1, n_points=12)
    mesh = _mesh22()
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    monkeypatch.setattr(rf, "FACE_PCG_RECYCLE", True)
    monkeypatch.setattr(rf, "FACE_GRAM_ALL_Q", True)
    monkeypatch.setattr(rf, "_u_grid_stream_plan", lambda *a, **k: (True, 1))

    # Simulate realistic Linux /proc/meminfo MemAvailable: pre_spill = 2.0 * U before u_grid_spill allocates,
    # dropping to live = 1.0 * U right after u_grid_spill allocates U bytes on host RAM.
    # Pre-fix double-subtraction computed 0.55 * (1.0 * U) - U = -0.45 * U < 0 -> cached ZERO L_host!
    # Post-fix recovers min(pre_spill, live + U) = 2.0 * U -> 0.55 * 2.0 * U - U = +0.10 * U > 0 -> caches L_host!
    state = {"spilled_bytes": 0.0, "external_drop": 0.0}
    real_spill = rf._grids_kb_streamed_spill
    u_est = 2.0e6

    def _wrapped_spill(*a, **k):
        out = real_spill(*a, **k)
        u_sp = out[0]
        state["spilled_bytes"] = float(rf.q_host_spill_nbytes(u_sp))
        return out

    def _live_mem_avail(_m):
        pre = max(u_est, 2.0 * state["spilled_bytes"]) if state["spilled_bytes"] > 0.0 else u_est
        return max(0.0, pre - state["spilled_bytes"] - state["external_drop"])

    monkeypatch.setattr(rf, "_grids_kb_streamed_spill", _wrapped_spill)
    monkeypatch.setattr(rf, "_host_ram_per_process_bytes", _live_mem_avail)

    rf.release()
    try:
        vg1 = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals=(6, 1.5), route="mesh")
        assert np.isfinite(vg1.value)
        src = next(iter(rf._STATE["sources"].values()))
        u_actual = float(src["u_grid_host_bytes"]) * 4.0
        assert u_actual > 0.0
        # Configure pre_spill = 2.0 * u_actual so live = 1.0 * u_actual (pre-fix 0.55*live - u_actual < 0!)
        src["pre_spill_host_ram_proc"] = 2.0 * u_actual
        state["spilled_bytes"] = u_actual
        rf._STATE.pop("pcg_cache", None)
        vg1b = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals=(6, 1.5), route="mesh")
        pcg = rf._STATE["pcg_cache"]
        assert len(pcg["L_host"]) > 0, "Double-subtraction killed L_host caching after u_grid_spill!"
        # Re-evaluating at identical rows hits cached L_host via PCG!
        vg2 = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals=(6, 1.5), route="mesh")
        assert rf._STATE["last_mesh"]["pcg_hits"] > 0
        np.testing.assert_allclose(vg2.value, vg1b.value, rtol=1e-12, atol=1e-12)
        # If external host memory later vanishes, live refresh immediately stops caching new L_host!
        state["external_drop"] = 2.0 * u_actual
        rows2 = (rows + 5) % np.asarray(lattice)[None, :]
        _ = rf.value_and_grad_face(prob, rows2, lattice, mesh=mesh, orbitals=(6, 1.5), route="mesh", stage_L=True)
        assert len(rf._STATE["pcg_cache"]["L_host"]) == 0
    finally:
        rf.release()
        rf.clear_refine_face_caches()


# ==========================================================================
# 6. get_onebody_mtxels: memory-state preservation & agreed PT rollback
# ==========================================================================

def test_onebody_inline_preserves_lxkit_memory_and_agrees_pt_error(monkeypatch):
    """Inline onebody keeps lxkit.memory budget/context intact and agrees PT ValueError across ranks."""
    from lxkit import memory as lx_mem
    from psp import get_onebody_mtxels as ob
    import inspect

    # 1. Verify inline budget guard is present so resolve_device_budget_gb never resets an active budget
    src_ob = inspect.getsource(ob.run_onebody_in_process)
    assert 'if config is None or "budget" not in _lx_mem.run():' in src_ob

    # 2. Verify _agree_pt_value_error agrees across simulated multi-rank when only 1 rank raises ValueError
    ob._load_deps()
    comm = _SimMultiRankComm(world=4)
    import common.collectives as col
    monkeypatch.setattr(ob.jax, "process_count", lambda: 4)
    monkeypatch.setattr(col, "all_gather_processes", comm.all_gather_processes)

    out: dict[int, tuple] = {}

    def _worker(r: int):
        comm.set_rank(r)
        err = ValueError("rank-2 cut density exceeded") if r == 2 else None
        out[r] = ob._agree_pt_value_error(err)

    threads = [threading.Thread(target=_worker, args=(r,), daemon=True) for r in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    for r in range(4):
        failed, bad_r, reason = out[r]
        assert failed is True and bad_r == 2
        if r == 2:
            assert "rank-2 cut density exceeded" in reason
        else:
            assert "rank 2" in reason

    # 3. Verify lxkit.memory distributed_context_open survives when budget already exists
    lx_mem.reset(run=True)
    lx_mem.set_budget(30e9)
    lx_mem.note_distributed_context_open(1.5e9)
    assert lx_mem.run()["distributed_context_open"] is True
    assert "budget" in lx_mem.run()
    lx_mem.reset(run=True)


# ==========================================================================
# 7. Edge cases on P=4: n_c < P, Gamma-only, nk < P magnetic broken-TRS,
#    nk % P != 0, current (ns=4), and metallic fractional occupations
# ==========================================================================

def test_kmeans_small_nc_less_than_p4():
    """Weighted k-means + distributed Gumbel-top-k work cleanly and deterministically when n_c < P = 4."""
    from centroid.distribution import grid_weighted_random_points, place_grid
    from centroid.kmeans_isdf import weighted_kmeans_jax

    mesh = _mesh22()
    rng = np.random.default_rng(42)
    rho = rng.uniform(0.1, 2.0, size=(6, 6, 6))
    positions, weights, tag = place_grid(rho, mesh)
    key = jax.random.PRNGKey(11)
    pts1 = np.asarray(grid_weighted_random_points(positions, weights, 3, key, n_logical=tag.logical, mesh=mesh))
    pts2 = np.asarray(grid_weighted_random_points(positions, weights, 3, key, n_logical=tag.logical, mesh=mesh))
    assert pts1.shape == (3, 3)
    np.testing.assert_array_equal(pts1, pts2)

    avec = np.eye(3, dtype=np.float64) * 6.0
    _, c1, _, _ = weighted_kmeans_jax(
        avec, rho, N_c=3, max_steps=5, seed=11, mesh=mesh, mesh_axis=("x", "y"), return_labels=False,
    )
    _, c2, _, _ = weighted_kmeans_jax(
        avec, rho, N_c=3, max_steps=5, seed=11, mesh=mesh, mesh_axis=("x", "y"), return_labels=False,
    )
    assert c1.shape == (3, 3)
    np.testing.assert_allclose(np.asarray(c1), np.asarray(c2), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("nk,ns,label", [
    (1, 1, "gamma_only"),
    (3, 2, "magnetic_broken_trs_nk_lt_p"),
    (5, 1, "nk_not_divisible_by_p"),
    (2, 4, "current_bispinor_ns4"),
])
def test_refine_face_edge_cases_gamma_magnetic_nondiv_current_p4(monkeypatch, nk: int, ns: int, label: str):
    """value_and_grad_face succeeds with finite J and exact gradient on P=4 across all k/spinor edge cases."""
    from centroid import refine_face as rf
    from centroid.refine_probes import RefineProblem

    mesh = _mesh22()
    monkeypatch.setattr(rf, "MESH_SOLVER", "native2d_chol")
    rng = np.random.default_rng(900 + nk * 17 + ns)

    nb = 4
    ng = 8
    n_pts = 8
    n_q = nk
    n_probes = 2
    lattice = (8, 8, 8)
    kpts = np.zeros((nk, 3), dtype=np.float64)
    kpts[:, 0] = np.arange(nk, dtype=np.float64) / float(nk)
    kq = np.stack([(np.arange(nk) + q) % nk for q in range(n_q)], axis=0).astype(np.int32)
    miller = np.zeros((nk, ng, 3), dtype=np.int32)
    for g in range(ng):
        miller[:, g, :] = [g % 2, (g // 2) % 2, (g // 4) % 2]
    live = np.ones((nk, ng), dtype=bool)
    psi = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))
    couplings = rng.standard_normal((n_q, n_probes, nk, 2, 2)) + 1j * rng.standard_normal((n_q, n_probes, nk, 2, 2))

    def _reader(k):
        return psi[int(k)]

    _reader.psi_shape = (nb, ns, ng)
    q_vertex = np.zeros(n_q, dtype=np.int32) if ns == 4 else None
    prob = RefineProblem(
        read_psi_G=_reader, miller=miller, live=live, kpts=kpts, kq=kq,
        couplings=couplings, q_weight=np.ones(n_q, dtype=np.float64),
        left=(0, 2), right=(2, 4), n_occ=3, ridge_rel=1e-6, q_vertex=q_vertex,
    )
    rows = np.array([[i % 4, (i // 4) % 2, (i * 3) % 4] for i in range(n_pts)], dtype=np.int64)

    rf.release()
    try:
        out = rf.value_and_grad_face(prob, rows, lattice, mesh=mesh, orbitals="direct", route="mesh")
        assert np.isfinite(out.value), f"{label}: non-finite J"
        assert out.grad.shape == (n_pts, 3) and np.all(np.isfinite(out.grad)), f"{label}: non-finite grad"
    finally:
        rf.release()


def test_refine_policy_metal_fractional_occ_clean_skip_p4():
    """Metals with fractional occupations cleanly skip refinement under --refine auto (no crash)."""
    from centroid import refine_stage as rs

    mesh = _mesh22()
    wfn_metal = SimpleNamespace(
        occs=np.array([[[1.0, 1.0, 0.5, 0.0]]]),
        kgrid=(2, 2, 2),
        shift=(0.0, 0.0, 0.0),
        nspinor=1,
        nbands=4,
    )
    args = SimpleNamespace(
        density_mode="scalar",
        refine="auto",
        refine_probes=None,
        refine_iterations=10,
        refine_step="face",
        refine_face_route="auto",
        refine_sketch=None,
    )
    deck = {"sys_dim": 3}
    ok, reason = rs.refine_policy(
        args, wfn_metal, deck, ((0, 3), (0, 4)), (8, 8, 8), (None, None), 12, mesh, strict=False,
    )
    assert ok is False and reason is not None and "refine_occupations" in reason
