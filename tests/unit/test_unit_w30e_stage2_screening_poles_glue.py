"""Wave 30E unit tests: Stage-2 Screening, Dyson, VSource, DiskPoleStore & sc_iteration JAX glue.

Covers every P0, P1, P2, and slop-consolidation fix in Wave 30E:
1. VSource Iceberg #1: dynamic traced int32 q0 in ``_slice_q_span_program`` (zero per-q XLA compile storm).
2. response_bank P0-4: canonical spill detection (incl. ``QDiskSpillRowView`` & ``DiskVStaticSource``)
   and subsetted resident ``VSource._row_indices`` slicing in ``operator_digest``.
3. response_bank P0-1: broken-TRS (``ordered=True``) ``_MemberPair`` live-buffer preservation across
   orientation 0 -> orientation 1 ``mirror(...)``.
4. response_bank P0-7 / P1-8 / P0-2: ``_coulomb_roots_staged_1q`` donated-eigh retry with ``donate=False``,
   transient resident slice deletion, and non-swallowed collective ``host_bytes_per_process``.
5. response_bank P1-7: ``StreamedBank.fits=False`` fallback to device residency reconciles ``subtile_2d``.
6. screening P0-2 / P1-5 / Iceberg #3: no un-agreed ``QDiskSpill.nbytes_host`` in ``host_budget``,
   collective ``agreed_chunk`` on ``_v_live_host``, non-swallowed ``host_bytes_per_process``,
   COHSEX ``release_v=False``, ``LORRAX_TIER_PIN=gpu|host``, shared ``_estimate_resident_peak``.
7. screening P0-3: ``vacate_psi_faces_for_class2`` avoids collective ``_psi_nmu_to_mun_program`` during
   exception teardown on ``P > 1`` (prevents asymmetric OOM unwind deadlock).
8. screening / static_screening / sc_iteration P0-4 / P0-6 / P1-4 / P1-6 / P2-2:
   unified COHSEX/static_only host-staged routing, ``allow_direct_w0`` & ``restart_tensor_writes_enabled``
   guard against mutating ``tensors_filename`` or returning empty W0 shells, lazy ``DiskVStaticSource``
   handling (screening, ``read_imported_screening``, ``compute_static_w``, ``sc_iteration``),
   ``_tangential_static_body`` disk-backed output & slice cleanup, exception cleanup of ``W0_host``/
   ``fchiw_slices``/``(o_q, b_q, g_q, anti_q)``, and ``tensors_filename`` plumbing into ``lr_channels.begin``.
9. w_isdf P1-4 / P1-9 / P2-3 & minimax_screening P1-2 / P1-3:
   ``p.chunk_room(None)`` guaranteed in ``finally:``, deleted ``W_c`` sync safety, guarded
   ``block_until_ready(prepared)`` in ``except BaseException:``, cached empty-occ zeros JIT,
   aligned ``precompile_solve_w`` room/tier keys, rank-0 broadcast of ``augment_odd_laplace`` &
   ``response_laplace_rule``, and ``sharding_3d`` device-ordered ``_orbit_interior_1q_host_or_stream``.
10. mpa/poles P0-5 / P1-1 / P2-1:
    ``DiskPoleSource.read(pole_slice=..., consume=True)`` keeps unread poles alive on partial front slice,
    ``DiskPoleStore.release(unlink=False)`` & borrowed store preservation on validation failure,
    clamped ``read_strip_cap_bytes`` & bounded ``read_subtile_field`` / ``read_strip_3d_for_invalid_static``,
    and narrow per-segment async writes in ``finalize_disk_gn_ppm_fit``.
"""
from __future__ import annotations

import dataclasses
import os
from types import SimpleNamespace as NS

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    assert len(devs) >= 4, f"Need >=4 emulated CPU devices; got {len(devs)}"
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _rand_c128(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)


def _make_psd_v(nq: int, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = _rand_c128(rng, (nq, n, n))
    v = np.einsum("qik,qjk->qij", a, np.conj(a)) / float(n)
    v += 0.25 * np.eye(n, dtype=np.complex128)[None, :, :]
    return 0.5 * (v + np.conj(np.swapaxes(v, -1, -2)))


# ---------------------------------------------------------------------------
# 1. VSource Iceberg #1 — Dynamic q0 kills per-q XLA compile storm
# ---------------------------------------------------------------------------


def test_w30e_1_vsource_dynamic_q0_zero_compile_storm():
    """_slice_q_span_program caches strictly on (mesh_xy, width), never q0 (nq=24 -> 1 compile/width)."""
    from common import collectives
    from gw import v_source
    from gw.v_source import VSource

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(3001)
    nq, n = 24, 8
    v_np = _rand_c128(rng, (nq, n, n))
    v_dev = collectives.device_put_process_local(v_np, face)
    v_src = VSource.of(v_dev)

    v_source._slice_q_span_program.cache_clear()
    for q in range(nq):
        sl = v_src.read_1q(q, mesh)
        np.testing.assert_allclose(np.asarray(sl), v_np[q : q + 1], rtol=0, atol=0)
        sl.delete()
    info_1 = v_source._slice_q_span_program.cache_info()
    assert info_1.currsize == 1, f"Expected 1 cached entry for width=1 across nq={nq}, got {info_1}"
    assert info_1.hits >= nq - 1

    for q0 in range(0, nq - 2, 2):
        sp = v_src.read_q_span(q0, q0 + 3, mesh)
        np.testing.assert_allclose(np.asarray(sp), v_np[q0 : q0 + 3], rtol=0, atol=0)
        sp.delete()
    info_2 = v_source._slice_q_span_program.cache_info()
    assert info_2.currsize == 2, f"Expected 2 cached entries (width=1 and width=3), got {info_2}"

    # Sub-selected VSource digest over 20 rows also reuses width=1 program (0 extra entries).
    sub = v_src.select_rows(tuple(range(20)))
    dig_sub = sub.digest(mesh)
    assert v_source._slice_q_span_program.cache_info().currsize == 2
    from gw.response_bank import operator_digest
    v_sub_dev = collectives.device_put_process_local(v_np[:20], face)
    assert dig_sub == operator_digest(v_sub_dev, mesh, cache=False)


# ---------------------------------------------------------------------------
# 2. response_bank P0-4 — operator_digest on QDiskSpillRowView, DiskVStaticSource & subsetted VSource
# ---------------------------------------------------------------------------


def test_w30e_2_operator_digest_qdiskspill_row_view_disk_v_and_subsetted_resident(monkeypatch, tmp_path):
    """operator_digest hashes QDiskSpillRowView, DiskVStaticSource, and subsetted resident VSource accurately."""
    from common import collectives
    import file_io.restart_bundle as rb
    from gw.response_bank import operator_digest
    from gw.v_source import VSource

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 4, 8
    v_np = _make_psd_v(nq, n, seed=3002)
    rows = [3, 1]
    v_dev = collectives.device_put_process_local(v_np, face)
    v_sub_dev = collectives.device_put_process_local(v_np[rows], face)
    full_dig = operator_digest(v_dev, mesh, cache=False)
    sub_dig = operator_digest(v_sub_dev, mesh, cache=False)
    assert full_dig != sub_dig

    # 1) Resident VSource with _row_indices MUST hash ONLY the subsetted rows!
    v_src_sub = VSource.of(v_dev).select_rows(rows)
    assert operator_digest(v_src_sub, mesh, cache=False) == sub_dig
    assert v_src_sub.digest(mesh) == sub_dig

    # 2) Ragged replicated resident VSource with _row_indices
    v_rag_np = _make_psd_v(nq, 5, seed=30021)
    rep = NamedSharding(mesh, P())
    v_rag_dev = collectives.device_put_process_local(v_rag_np, rep)
    v_rag_sub_dev = collectives.device_put_process_local(v_rag_np[rows], rep)
    v_rag_src_sub = VSource.of(v_rag_dev).select_rows(rows)
    assert operator_digest(v_rag_src_sub, mesh, cache=False) == operator_digest(v_rag_sub_dev, mesh, cache=False)

    # 3) QDiskSpillRowView (previously missed by fragile class-name/attr allowlist!)
    v_disk = collectives.allocate_q_disk_spill(
        (nq, n, n), np.complex128, face, scratch_dir=str(tmp_path), tag="w30e_dig", max_stage_bytes=4096,
    )
    try:
        for q in range(nq):
            sl = collectives.device_put_process_local(v_np[q : q + 1], face)
            collectives.write_q_host_slice(v_disk, q, sl, delete=True)
        v_disk.flush(agree=True)
        row_view = collectives.view_q_spill_rows(v_disk, rows)
        assert type(row_view).__name__ == "QDiskSpillRowView"
        assert operator_digest(row_view, mesh, cache=False) == sub_dig
    finally:
        collectives.release_host_spill(v_disk)

    # 4) Custom DiskVStaticSource detected strictly via file_io.restart_bundle.is_disk_v_source
    class _FakeDiskV:
        def __init__(self, arr):
            self._arr = arr
            self.shape = tuple(arr.shape)
            self.dtype = np.dtype(arr.dtype)
            self.sharding = face
            self.mesh_xy = mesh

        def open_session(self, q_order=None):
            import contextlib
            return contextlib.nullcontext(self)

        def read_1q_3d(self, q: int):
            return collectives.device_put_process_local(self._arr[int(q) : int(q) + 1], face)

    fake_dv = _FakeDiskV(v_np[rows])
    orig_is_dv = rb.is_disk_v_source
    monkeypatch.setattr(rb, "is_disk_v_source", lambda obj: isinstance(obj, _FakeDiskV) or orig_is_dv(obj))
    assert operator_digest(fake_dv, mesh, cache=False) == sub_dig


# ---------------------------------------------------------------------------
# 3. response_bank P0-1 — _MemberPair broken-TRS orientation 0 -> 1 live buffers
# ---------------------------------------------------------------------------


def test_w30e_3_member_pair_copy_and_broken_trs_mirror_no_use_after_donation():
    """P0-1: _MemberPair.take(..., copy=True) preserves _pair; broken-TRS mirror reads live buffers."""
    from common import collectives
    from gw.response_bank import _MemberPair

    mesh = _mesh2x2()
    face4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(3003)
    carry_np = _rand_c128(rng, (2, 3, 4, 4))
    carry = collectives.device_put_process_local(carry_np, face4)
    q_sel = np.asarray([0, 1, 2], dtype=np.int64)
    mp = _MemberPair(carry, 0, q_sel)

    # copy=False aliases self._pair[i]; copy=True yields an independent live copy.
    ref0 = mp.take(0, q_sel, copy=False)
    assert ref0 is mp._pair[0]
    cp0 = mp.take(0, q_sel, copy=True)
    assert cp0 is not mp._pair[0]
    np.testing.assert_allclose(np.asarray(cp0), carry_np[0], rtol=0, atol=0)
    # Deleting/donating orientation-0's copy MUST keep mp._pair[0] alive for orientation-1 mirror!
    cp0.delete()
    assert not mp._pair[0].is_deleted()
    np.testing.assert_allclose(np.asarray(mp.take(0, q_sel)), carry_np[0], rtol=0, atol=0)

    # Also verify _produce_sample_bank_impl preserves raw buffers whenever ordered=True and guards staged donation.
    import inspect
    from gw import response_bank
    src = inspect.getsource(response_bank._produce_sample_bank_impl)
    assert "preserve_raw=bool(ordered" in src
    assert "_preserved_ids" in src
    assert "copy_pair_for_donate" in src


def test_w30e_3b_ordered_mirror_line_sample_end_to_end_last_member(monkeypatch, tmp_path):
    """P0-1 end-to-end: ordered=True + mirror != None + stream_bank=None + row==last succeeds
    for BOTH resident roots and staged 1-q roots without use-after-donation."""
    from common import collectives
    from gw.response_bank import _MemberPair
    from gw.w_isdf import dyson_sym_sweep_1q

    mesh = _mesh2x2()
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    face4 = NamedSharding(mesh, P(None, None, "x", "y"))
    n = 4
    v_np = _make_psd_v(2, n, seed=30031)
    # Construct H = V^(1/2)
    h_np = np.empty_like(v_np)
    for q in range(2):
        w, u = np.linalg.eigh(v_np[q])
        h_np[q] = (u * np.sqrt(np.maximum(w, 0.0))[None, :]) @ u.conj().T
    h_spill = collectives.spill_to_q_host(collectives.device_put_process_local(h_np, face3), delete=True)

    rng = np.random.default_rng(30032)
    carry_np = 0.05 * _rand_c128(rng, (2, 1, n, n))
    carry = collectives.device_put_process_local(carry_np, face4)
    q_sel = np.asarray([0], dtype=np.int64)
    mp = _MemberPair(carry, 0, q_sel)

    # Orientation 0 on nb_span=1 with donate_chi=False, donate_dchi=False (preserve_raw=True)
    chi0 = mp.take(0, q_sel)
    dchi0 = mp.take(1, q_sel)
    val0, slp0 = dyson_sym_sweep_1q(
        h_spill,
        chi_1q_fn=lambda _p, _q: chi0,
        dchi_1q_fn=lambda _p, _q: dchi0,
        q_indices=[0],
        n=n,
        pref=1.0,
        mesh_xy=mesh,
        backend="off",
        donate_chi=False,
        donate_dchi=False,
    )
    assert not mp._pair[0].is_deleted() and not mp._pair[1].is_deleted()
    # Orientation 1 mirrors mp._pair[0], mp._pair[1] (must still be live!).
    mir_chi = jnp.conj(mp.take(0, q_sel))
    mir_dchi = jnp.conj(mp.take(1, q_sel))
    val1, slp1 = dyson_sym_sweep_1q(
        h_spill,
        chi_1q_fn=lambda _p, _q: mir_chi,
        dchi_1q_fn=lambda _p, _q: mir_dchi,
        q_indices=[0],
        n=n,
        pref=1.0,
        mesh_xy=mesh,
        backend="off",
        donate_chi=True,
        donate_dchi=True,
    )
    assert np.all(np.isfinite(np.asarray(val0))) and np.all(np.isfinite(np.asarray(slp0)))
    assert np.all(np.isfinite(np.asarray(val1))) and np.all(np.isfinite(np.asarray(slp1)))
    collectives.release_host_spill(h_spill)


# ---------------------------------------------------------------------------
# 4. response_bank P0-7 / P1-8 / P0-2 — _coulomb_roots_staged_1q
# ---------------------------------------------------------------------------


def test_w30e_4_coulomb_roots_staged_1q_retry_slice_cleanup_and_no_hbp_swallow(monkeypatch):
    """P0-7 retry donate=False on check fail; P1-8 delete transient resident slice; P0-2 propagate hbp error."""
    from common import collectives, gpu_utils
    import distrib_la
    from gw import response_bank
    from gw.v_source import VSource

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 3, 4
    v_np = _make_psd_v(nq, n, seed=3004)
    v_dev = collectives.device_put_process_local(v_np, face)

    op_key = "w30e_test_v_op"
    response_bank._COULOMB_OPERATORS[op_key] = v_dev
    basis = NS(n_packed=n, n_logical=n, n_canonical=n)
    resource = {"operator": op_key}

    try:
        # 1) P0-7 + P1-8: First donated eigh fails on q=0 with GATE distrib_la_result_check ->
        #    re-reads v_1q and succeeds with donate=False; transient read_1q slices are deleted!
        calls: list[tuple[int, bool]] = []
        transient_slices: list[jax.Array] = []
        orig_read_1q = VSource.read_1q

        def _spy_read_1q(self, q, mesh_xy=None):
            arr = orig_read_1q(self, q, mesh_xy)
            if arr is not self.source:
                transient_slices.append(arr)
            return arr

        class _FakeEighPlan:
            is_native = False

            def batched(self, a, *, cut=None, donate=False):
                calls.append((int(a.shape[0]), bool(donate)))
                if len(calls) == 1 and donate:
                    # Simulate donated operand consumption + backward-error failure
                    if isinstance(a, jax.Array) and not a.is_deleted():
                        a.delete()
                    raise ValueError("GATE distrib_la_result_check: eigh n=4 near-zero cluster")
                arr_np = np.asarray(a)
                lam_np = np.empty((1, n), dtype=np.float64)
                vec_np = np.empty((1, n, n), dtype=np.complex128)
                w, u = np.linalg.eigh(arr_np[0])
                lam_np[0], vec_np[0] = w, u
                return (
                    collectives.device_put_process_local(lam_np, NamedSharding(mesh, P())),
                    collectives.device_put_process_local(vec_np, face),
                )

        with monkeypatch.context() as mp:
            mp.setattr(VSource, "read_1q", _spy_read_1q)
            mp.setattr(distrib_la, "plan", lambda op, *a, **k: _FakeEighPlan())
            mp.setattr(distrib_la, "workspace_bytes_per_rank", lambda *a, **k: 0)
            h_src, hi_src, ranks_out = response_bank._coulomb_roots_staged_1q(
                None, basis, resource, "local", mesh, (0, nq), bank_io={}, force_disk=False,
            )
        try:
            # q=0 tried donate=True (failed), retried donate=False (succeeded); q=1,2 succeeded on donate=True.
            assert calls == [(1, True), (1, False), (1, True), (1, True)]
            assert ranks_out == [n] * nq
            assert not v_dev.is_deleted(), "Resident caller V_q must remain intact!"
            assert len(transient_slices) >= nq + 1
            assert all(sl.is_deleted() for sl in transient_slices), "P1-8: transient slices must be deleted!"
            for q in range(nq):
                h_q = np.asarray(h_src.read_1q(q, mesh))[0]
                hi_q = np.asarray(hi_src.read_1q(q, mesh))[0]
                np.testing.assert_allclose(h_q @ h_q, v_np[q], rtol=1e-11, atol=1e-11)
                np.testing.assert_allclose(h_q @ hi_q, np.eye(n), rtol=1e-11, atol=1e-11)
        finally:
            h_src.release()
            hi_src.release()

        # 2) P0-2: Do NOT swallow host_bytes_per_process exceptions on non-CPU platform!
        with monkeypatch.context() as mp:
            mp.setattr(distrib_la, "mesh_platform", lambda _m: "CUDA")
            mp.setattr(
                gpu_utils, "host_bytes_per_process",
                lambda fraction=0.9: (_ for _ in ()).throw(RuntimeError("hbp collective fail")),
            )
            with pytest.raises(RuntimeError, match="hbp collective fail"):
                response_bank._coulomb_roots_staged_1q(
                    None, basis, resource, "local", mesh, (0, nq), bank_io={}, force_disk=None,
                )
    finally:
        response_bank._COULOMB_OPERATORS.pop(op_key, None)


# ---------------------------------------------------------------------------
# 5. response_bank P1-7 — StreamedBank.fits=False fallback reconciles subtile_2d
# ---------------------------------------------------------------------------


def test_w30e_5_response_bank_streamed_fallback_reconciles_subtile_2d():
    """P1-7: Falling back to residence='device' re-plans subtile_2d with out_host_spill=False."""
    import inspect
    from gw import response_bank

    src = inspect.getsource(response_bank._produce_sample_bank_impl)
    idx_dev = src.index('if residence == "device":')
    snippet = src[idx_dev : idx_dev + 900]
    assert 'getattr(subtile_2d, "out_host_spill", False)' in snippet
    assert "out_host_spill=False" in snippet
    assert "n_out=2 * int(group_size)" in snippet


# ---------------------------------------------------------------------------
# 6. screening P0-2 / P1-5 / Iceberg #3 — Planner, QDiskSpill budget, Tier pin, COHSEX
# ---------------------------------------------------------------------------


def test_w30e_6_screening_planner_p02_p15_and_iceberg3(monkeypatch, tmp_path):
    """P0-2 QDiskSpill nbytes_host excluded & agreed_chunk used; P1-5 COHSEX release_v=False & TIER_PIN; Iceberg #3."""
    from common import collectives, gpu_utils
    from gw import screening
    from gw.gw_config import ComputeMode
    import runtime.aot_memory as aot_mem

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))

    # 1) P0-2: _resident_host_spill_bytes_per_rank returns 0.0 for QDiskSpill even with non-zero nbytes_host!
    v_disk = collectives.allocate_q_disk_spill(
        (2, 4, 4), np.complex128, face, scratch_dir=str(tmp_path), tag="w30e_p02",
    )
    try:
        # Simulate async in-flight staging bytes on one rank
        monkeypatch.setattr(type(v_disk), "nbytes_host", property(lambda self: 128 << 20))
        assert v_disk.nbytes_host == (128 << 20)
        assert screening._resident_host_spill_bytes_per_rank(v_disk, 4) == 0.0
    finally:
        collectives.release_host_spill(v_disk)

    # 2) Iceberg #3: shared _estimate_resident_peak matches screening_host_staging_plan bit-exactly
    monkeypatch.delenv("LORRAX_TIER_PIN", raising=False)
    monkeypatch.delenv("LORRAX_DISK_Q_SPILL", raising=False)
    monkeypatch.delenv("LORRAX_DISK_POLES", raising=False)
    plan_big = screening.screening_host_staging_plan(
        n_mu=8192, n_q=16, ranks=4, F_bytes=2.0e9, budget_bytes=40.0e9,
        platform="CUDA", mode="gn_ppm", trs_allowed=True, persist_w0=True,
        qc_res=4, lu_ws_res_bytes=1.0e9, contexts_bytes=0.5e9,
    )
    _, _, peak_direct = screening._estimate_resident_peak(
        n_mu=8192, n_q=16, ranks=4, F_bytes=2.0e9, qc_res=4,
        lu_ws_res_bytes=1.0e9, contexts_bytes=0.5e9,
        mode_s="gn_ppm", trs_allowed=True, persist_w0=True,
    )
    assert plan_big.resident_peak_bytes == peak_direct

    # 3) P1-5: LORRAX_TIER_PIN=gpu pins Tier-1 resident even when resident_peak > budget
    monkeypatch.setenv("LORRAX_TIER_PIN", "gpu")
    plan_gpu = screening.screening_host_staging_plan(
        n_mu=8192, n_q=16, ranks=4, F_bytes=2.0e9, budget_bytes=40.0e9,
        platform="CUDA", mode="gn_ppm", trs_allowed=True, persist_w0=True,
        host_budget_bytes=20.0e9,
    )
    assert plan_gpu.mode == "resident"
    assert plan_gpu.reason == "tier_pin_gpu"

    # 4) P1-5: LORRAX_TIER_PIN=host pins Tier-2 host_staged even when resident_peak <= budget (0 auto-disk!)
    monkeypatch.setenv("LORRAX_TIER_PIN", "host")
    plan_host = screening.screening_host_staging_plan(
        n_mu=256, n_q=2, ranks=4, F_bytes=1.0e6, budget_bytes=40.0e9,
        platform="CUDA", mode="gn_ppm", trs_allowed=True, persist_w0=True,
        persist_v=True, release_v=True, host_budget_bytes=1.0e3,
    )
    assert plan_host.mode == "host_staged"
    assert "tier_pin_host" in plan_host.reason
    assert plan_host.disk_backed_w0 is False
    assert plan_host.disk_backed_v is False
    assert plan_host.disk_backed_poles is False
    assert plan_host.disk_backed_chi0 is False
    monkeypatch.delenv("LORRAX_TIER_PIN", raising=False)

    # 5) P1-5 COHSEX release_v=False + P0-2 agreed_chunk & non-swallowed host_bytes_per_process
    cfg_cohsex = NS(
        qp_solver=NS(value="oneshot"),
        write_restart_tensors=True,
        bispinor=False,
        screening=NS(diagrams="w_rpa", source="compute"),
        sigma=NS(frequency_integration="pole_model"),
        head=NS(correction="off"),
    )
    meta_big = NS(nk_tot=16, n_rmu=8192, n_rmu_padded=8192, nspinor=1, b_id_0=0, b_id_4=64)
    v_host_stub = collectives.allocate_q_host_spill((16, 8192, 8192), np.complex128, face, preallocate=False)
    v_host_stub.q_shards[0] = {}  # 1 populated slot to exercise agreed_chunk path
    agreed_calls: list[int] = []

    def _spy_agreed(x: int) -> int:
        agreed_calls.append(int(x))
        return int(x)

    with monkeypatch.context() as mp:
        mp.setattr("distrib_la.mesh_platform", lambda _m: "CUDA")
        # COHSEX resident_peak = 2*Q*M = 2 * 16 * 16 * 8192^2 / 4 ~ 8.59 GB -> use 4 GB budget so it host-stages!
        mp.setattr(gpu_utils, "device_budget_bytes", lambda: 4.0e9)
        mp.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: 10.0e9)
        mp.setattr(aot_mem, "agreed_chunk", _spy_agreed)
        mp.setattr(screening, "_disk_v_restart_allowed", lambda *a, **k: True)
        mp.setattr("file_io.commit_state.agreed_path_exists", lambda *a, **k: True)
        p_coh = screening.screening_host_staging_plan_for_run(
            ComputeMode.COHSEX, cfg_cohsex, meta_big, mesh,
            V_q=v_host_stub, tensors_filename="/tmp/fake.h5",
        )
    assert p_coh.mode == "host_staged"
    assert p_coh.disk_backed_v is False, "P1-5: one-shot COHSEX must NOT enable phantom release_v/disk_backed_v!"
    assert len(agreed_calls) == 1 and agreed_calls[0] < 0, "P0-2: must agree _v_live_host via -agreed_chunk(-...)"

    # Non-swallowed host_bytes_per_process exception in screening_host_staging_plan_for_run
    with monkeypatch.context() as mp:
        mp.setattr("distrib_la.mesh_platform", lambda _m: "CUDA")
        mp.setattr(gpu_utils, "device_budget_bytes", lambda: 4.0e9)
        mp.setattr(
            gpu_utils, "host_bytes_per_process",
            lambda fraction=0.9: (_ for _ in ()).throw(RuntimeError("hbp split guard")),
        )
        mp.setattr("file_io.commit_state.agreed_path_exists", lambda *a, **k: True)
        with pytest.raises(RuntimeError, match="hbp split guard"):
            screening.screening_host_staging_plan_for_run(
                ComputeMode.GN_PPM, cfg_cohsex, meta_big, mesh,
                V_q=v_host_stub, tensors_filename="/tmp/fake.h5",
            )


# ---------------------------------------------------------------------------
# 7. screening P0-3 — vacate_psi_faces_for_class2 avoids collective deadlock on P > 1
# ---------------------------------------------------------------------------


def test_w30e_7_vacate_psi_faces_p03_no_collective_on_p_gt_1_exc_and_no_hbp_swallow(monkeypatch):
    """P0-3: On P > 1 exception unwind, never invoke collective _psi_nmu_to_mun_program; P0-2 hbp propagates."""
    from common import collectives, gpu_utils
    import file_io.restart_bundle as rb
    from gw.screening import vacate_psi_faces_for_class2

    mesh = _mesh2x2()
    rng = np.random.default_rng(3007)
    nk, nb, ns, mu = 2, 4, 1, 4
    nmu_np = _rand_c128(rng, (nk, nb, ns, mu))
    mun_np = np.transpose(nmu_np, (0, 2, 3, 1))
    carrier = NS(
        psi_nmu=collectives.device_put_process_local(nmu_np, NamedSharding(mesh, P(None, "x", None, "y"))),
        psi_mun=collectives.device_put_process_local(mun_np, NamedSharding(mesh, P(None, None, "x", "y"))),
        layout="face",
    )

    ppermute_called: list[bool] = []
    released_spills: list[object] = []
    orig_release = collectives.release_host_spill

    def _spy_release(obj):
        released_spills.append(obj)
        return orig_release(obj)

    with monkeypatch.context() as mp:
        mp.setattr(jax, "process_count", lambda: 4)
        mp.setattr(
            rb, "_psi_nmu_to_mun_program",
            lambda *a, **k: ppermute_called.append(True) or (_ for _ in ()).throw(AssertionError("deadlock!")),
        )
        mp.setattr(collectives, "release_host_spill", _spy_release)
        with pytest.raises(ValueError, match="non-oom rank error"):
            with vacate_psi_faces_for_class2(carrier, mesh, estimated_peak_with_f=1e12, _force=True):
                raise ValueError("non-oom rank error")
    assert ppermute_called == [], "P0-3: collective _psi_nmu_to_mun_program must NOT run on P > 1 unwind!"
    assert len(released_spills) >= 1

    # P0-2: host_bytes_per_process failure on GPU must propagate, not silently fall back to None.
    carrier2 = NS(
        psi_nmu=collectives.device_put_process_local(nmu_np, NamedSharding(mesh, P(None, "x", None, "y"))),
        psi_mun=None,
        layout="face",
    )
    with monkeypatch.context() as mp:
        mp.setattr("distrib_la.mesh_platform", lambda _m: "CUDA")
        mp.setattr(gpu_utils, "device_budget_bytes", lambda: 100.0)
        mp.setattr(
            gpu_utils, "host_bytes_per_process",
            lambda fraction=0.85: (_ for _ in ()).throw(RuntimeError("vacate hbp boom")),
        )
        with pytest.raises(RuntimeError, match="vacate hbp boom"):
            with vacate_psi_faces_for_class2(carrier2, mesh, estimated_peak_with_f=1e12, _force=None):
                pass


# ---------------------------------------------------------------------------
# 8. screening / static_screening / sc_iteration — P0-4, P0-6, P1-4, P1-6, P2-2
# ---------------------------------------------------------------------------


def test_w30e_8a_cohsex_unified_route_direct_w0_guard_and_lr_tensors_filename(monkeypatch, tmp_path):
    """P0-4/P0-6/P1-4/P1-6/P2-2: COHSEX unified host-staged route, direct W0 guard, DiskV lazy, lr tensors_filename."""
    from common import collectives, sanity
    from ffi import fft as F
    from gw import lr_channels, screening, static_screening
    from gw.gw_config import ComputeMode
    from gw.minimax_screening import build_static_quadrature
    from tests.unit.test_unit_w24_host_staged_screening import (
        _build_symmetric_crystal_pair,
        _make_gn_ppm_config,
    )

    mesh = _mesh2x2()
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=30080)["ibz"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]

    dummy_h5 = tmp_path / "restart.h5"
    dummy_h5.write_bytes(b"original-untouched-bytes")
    orig_bytes = dummy_h5.read_bytes()

    # 1) P0-4 + P0-6 + P2-2: compute_screening_model(COHSEX) routes into compute_screening_host_staged,
    #    populates BOTH _host_staging_plan & _host_staged_plan, never enables direct W0, and passes
    #    tensors_filename to lr_channels.begin!
    cfg_coh = _make_gn_ppm_config(write_restart_tensors=False)
    lr_paths_seen: list[object] = []
    orig_lr_begin = lr_channels.begin

    def _spy_lr_begin(*args, **kwargs):
        lr_paths_seen.append(kwargs.get("tensors_filename"))
        return orig_lr_begin(*args, **kwargs)

    plan_dw0 = screening.ScreeningHostStagingPlan(
        mode="host_staged", dyson_tier=2, disk_backed_w0=True,
        reason="test_p06", resident_peak_bytes=1e10, staged_peak_bytes=1e9,
        dyson_t2_bytes=1e9, budget_bytes=2e9, host_bytes=1e9,
    )
    with F.xla_reference(), monkeypatch.context() as mp:
        mp.setattr(lr_channels, "begin", _spy_lr_begin)
        quad, e_ref = build_static_quadrature(
            wfns, cfg_coh.minimax_config, print_fn=lambda *a, **k: None,
        )
        res_coh = screening.compute_screening_model(
            ComputeMode.COHSEX, wfns, V_q,
            quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            config=cfg_coh, meta=meta, mesh_xy=mesh,
            run_dir=str(tmp_path), label="w30e", material_class="insulator",
            tensors_filename=str(dummy_h5),
            host_staging_plan=plan_dw0,
            print_fn=lambda *a, **k: None,
        )
    assert res_coh["_host_staging_plan"] is plan_dw0
    assert res_coh["_host_staged_plan"] is plan_dw0
    assert not res_coh.get("_w0_flushed_to_disk", False)
    assert dummy_h5.read_bytes() == orig_bytes, "P0-6: write_restart_tensors=False must NEVER mutate tensors_filename!"
    w0_coh = res_coh["static"]
    assert collectives.is_host_spill(w0_coh.values)
    # Must be populated (NOT an empty QHostSpill(q_shards=[None]*nq) shell!)
    w0_restored = collectives.restore_q_host_spill(w0_coh.values, consume=True)
    assert np.all(np.isfinite(np.asarray(w0_restored)))
    assert str(dummy_h5) in lr_paths_seen, f"P2-2: tensors_filename not passed to lr_channels.begin: {lr_paths_seen}"

    # 2) P0-6: static_screening.build_static_screened_w(allow_direct_w0=False) clears disk_backed_w0=True!
    cfg_wr = _make_gn_ppm_config(write_restart_tensors=True)
    head_resolver_stub = NS(at=lambda _z: NS(omega=0.0j, vc0=1.0, wcoul0=0.5), wfn=None)
    with F.xla_reference():
        W_st, _ = static_screening.build_static_screened_w(
            wfns, V_q, config=cfg_wr, meta=meta, mesh_xy=mesh,
            sym=sym, centroid_indices=cidx, head_resolver=head_resolver_stub,
            quadrature=(quad, e_ref), host_staging_plan=plan_dw0,
            tensors_filename=str(dummy_h5), allow_direct_w0=False,
            print_fn=lambda *a, **k: None,
        )
    assert dummy_h5.read_bytes() == orig_bytes, "P0-6: allow_direct_w0=False must NEVER mutate tensors_filename!"
    w_st_arr = collectives.restore_q_host_spill(W_st.values, consume=True)
    np.testing.assert_allclose(np.asarray(w_st_arr), np.asarray(w0_restored), rtol=1e-13, atol=1e-13)

    # 3) P1-6: compute_screening_host_staged streams lazy DiskVStaticSource via VSource without materializing Q*M!
    import file_io.restart_bundle as rb
    v_ref_np = np.asarray(V_q.values)
    face = NamedSharding(mesh, P(None, "x", "y"))

    class _LazyDiskVNoMaterialize:
        def __init__(self, arr):
            self._arr = arr
            self.shape = tuple(arr.shape)
            self.dtype = np.dtype(arr.dtype)
            self.sharding = face
            self.mesh_xy = mesh
            self.path = str(dummy_h5)

        def open_session(self, q_order=None):
            import contextlib
            return contextlib.nullcontext(self)

        def read_1q_3d(self, q: int):
            return collectives.device_put_process_local(self._arr[int(q) : int(q) + 1], face)

        def materialize_q_host_spill(self):
            raise AssertionError("P1-6: must NOT silently materialize DiskVStaticSource into Q*M RAM!")

    lazy_v_op = dataclasses.replace(V_q, values=_LazyDiskVNoMaterialize(v_ref_np))
    orig_is_dv = rb.is_disk_v_source
    with F.xla_reference(), monkeypatch.context() as mp:
        mp.setattr(rb, "is_disk_v_source", lambda obj: isinstance(obj, _LazyDiskVNoMaterialize) or orig_is_dv(obj))
        mp.setattr(screening, "_probe_disk_v", lambda *a, **k: None)
        res_lazy = screening.compute_screening_host_staged(
            wfns, lazy_v_op, [screening.ScreeningRequest(0.0j, "static")],
            quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            config=cfg_coh, meta=meta, mesh_xy=mesh, host_plan=plan_dw0,
            allow_direct_w0=False, print_fn=lambda *a, **k: None,
        )
    w_lazy_arr = collectives.restore_q_host_spill(res_lazy["static"].values, consume=True)
    np.testing.assert_allclose(np.asarray(w_lazy_arr), np.asarray(w0_restored), rtol=1e-13, atol=1e-13)

    # 4) P1-4: sanity failure inside _compute_static_w_host_staged cleans up W0_host!
    allocated_w0: list[object] = []
    orig_alloc_q = collectives.allocate_q_host_spill

    def _spy_alloc_q(*a, **k):
        sp = orig_alloc_q(*a, **k)
        allocated_w0.append(sp)
        return sp

    with F.xla_reference(), monkeypatch.context() as mp:
        mp.setattr(collectives, "allocate_q_host_spill", _spy_alloc_q)
        mp.setattr(sanity, "sanity_enabled", lambda: True)
        mp.setattr(
            sanity, "report_finite_stats",
            lambda *a, **k: (_ for _ in ()).throw(ValueError("injected sanity NaN")),
        )
        with pytest.raises(ValueError, match="injected sanity NaN"):
            screening.compute_screening_host_staged(
                wfns, V_q, [screening.ScreeningRequest(0.0j, "static")],
                quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
                config=cfg_coh, meta=meta, mesh_xy=mesh, host_plan=plan_dw0,
                allow_direct_w0=False, print_fn=lambda *a, **k: None,
            )
    assert allocated_w0 and all(sp.is_deleted() for sp in allocated_w0), "P1-4: W0_host leaked on sanity error!"

    # 5) P2-2 + P0-4: resident compute_static_w passes tensors_filename into lr_channels.begin AND handles QHostSpill/DiskV
    lr_res_seen: list[object] = []
    with F.xla_reference(), monkeypatch.context() as mp:
        mp.setattr(lr_channels, "begin", lambda *a, **k: lr_res_seen.append(k.get("tensors_filename")) or None)
        _w_res = screening.compute_static_w(
            wfns, V_q, quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            config=cfg_coh, meta=meta, mesh_xy=mesh, tensors_filename=str(dummy_h5),
        )
        assert np.all(np.isfinite(np.asarray(_w_res.values)))
    assert lr_res_seen == [str(dummy_h5)]

    created_mat_spills: list[object] = []

    class _DiskVWithMaterialize(_LazyDiskVNoMaterialize):
        def materialize_q_host_spill(self):
            sp = collectives.spill_to_q_host(
                collectives.device_put_process_local(self._arr, face), delete=True,
            )
            created_mat_spills.append(sp)
            return sp

    mat_dv_op = dataclasses.replace(V_q, values=_DiskVWithMaterialize(v_ref_np))
    with F.xla_reference(), monkeypatch.context() as mp:
        mp.setattr(rb, "is_disk_v_source", lambda obj: isinstance(obj, _LazyDiskVNoMaterialize) or orig_is_dv(obj))
        _w_res_dv = screening.compute_static_w(
            wfns, mat_dv_op, quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            config=cfg_coh, meta=meta, mesh_xy=mesh,
        )
        np.testing.assert_allclose(np.asarray(_w_res_dv.values), np.asarray(_w_res.values), rtol=1e-13, atol=1e-13)
    assert created_mat_spills and all(sp.is_deleted() for sp in created_mat_spills), (
        "P0-4: temporary materialized DiskV spill in compute_static_w must be released!"
    )

    # 6) P0-4: read_imported_screening accepts QHostSpill & lazy DiskVStaticSource
    v_sp = dataclasses.replace(V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
    v_unpacked = (
        V_q.values if getattr(meta, "mu_basis", None) is None
        else meta.mu_basis.unpack_operator(V_q.values)
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            "file_io.restart_bundle.read_projected_screening",
            lambda path, roles, mesh_xy, wedge, with_bare: (
                {"bare": v_unpacked, "static": v_unpacked},
                {"static": 0.5},
                {"static": {"dataset": "W0_qmunu", "omega_ry": 0.0, "bgw_reference": "test"}},
            ),
        )
        mp.setattr("file_io.restart_bundle.read_w0_provenance", lambda _p: {})
        mp.setattr("file_io.restart_bundle.describe_w0_provenance", lambda *a, **k: "ok")
        mp.setattr(screening, "_gate_w", lambda *a, **k: None)
        mp.setattr(rb, "is_disk_v_source", lambda obj: isinstance(obj, _LazyDiskVNoMaterialize) or orig_is_dv(obj))
        imp_sp = screening.read_imported_screening(
            [screening.ScreeningRequest(0.0j, "static")], v_sp,
            config=cfg_coh, sym=sym, meta=meta, mesh_xy=mesh,
            tensors_filename=str(dummy_h5), head_resolver=None,
            print_fn=lambda *a, **k: None,
        )
        assert "static" in imp_sp
        imp_dv = screening.read_imported_screening(
            [screening.ScreeningRequest(0.0j, "static")], lazy_v_op,
            config=cfg_coh, sym=sym, meta=meta, mesh_xy=mesh,
            tensors_filename=str(dummy_h5), head_resolver=None,
            print_fn=lambda *a, **k: None,
        )
        assert "static" in imp_dv
    collectives.release_host_spill(v_sp.values)


def test_w30e_8b_tangential_static_body_disk_spill_and_sc_iteration_disk_v(monkeypatch, tmp_path):
    """P1-6: _tangential_static_body produces QDiskSpill when V_q is disk-backed & cleans up on error;
    P0-4: sc_iteration recognizes DiskVStaticSource."""
    from common import collectives
    from gw.static_screening import _tangential_static_body
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 3, 8
    v_np = _make_psd_v(nq, n, seed=30081)
    rng = np.random.default_rng(30082)
    wc_np = 0.05 * _rand_c128(rng, (nq, n, n))
    wc_dev = collectives.device_put_process_local(wc_np, face)

    v_disk = collectives.allocate_q_disk_spill(
        (nq, n, n), np.complex128, face, scratch_dir=str(tmp_path), tag="w30e_tan_w0", max_stage_bytes=4096,
    )
    try:
        for q in range(nq):
            sl = collectives.device_put_process_local(v_np[q : q + 1], face)
            collectives.write_q_host_slice(v_disk, q, sl, delete=True)
        v_disk.flush(agree=True)

        monkeypatch.delenv("LORRAX_DISK_Q_SPILL", raising=False)
        monkeypatch.delenv("LORRAX_TIER_PIN", raising=False)
        monkeypatch.setattr("gw.mpa.sigma.tangential_static_wc", lambda handle, meta, mesh_xy, rows=None: wc_dev)
        meta_stub = NS(nk_tot=nq, mu_basis=NS(n_packed=n, n_logical=n))
        op_out = _tangential_static_body(
            {"path": str(tmp_path / "bank.h5")}, QirrOperator.whole_zone(v_disk),
            meta=meta_stub, mesh_xy=mesh, print_fn=lambda *a, **k: None,
        )
        assert collectives.is_disk_spill(op_out.values), "P1-6: disk-backed V_q must produce QDiskSpill W0!"
        got = np.asarray(collectives.restore_q_host_spill(op_out.values, consume=True))
        np.testing.assert_allclose(got, v_np + wc_np, rtol=0, atol=1e-14)
    finally:
        collectives.release_host_spill(v_disk)

    # Verify sc_iteration.py recognizes is_disk_v_source and materializes via materialize_q_host_spill
    import inspect
    from gw import sc_iteration
    src = inspect.getsource(sc_iteration)
    assert "is_disk_v_source as _is_disk_v_src" in src
    assert "_v_op_in.values.materialize_q_host_spill()" in src


def test_w30e_8c_build_static_w_from_restart_restores_qhost_and_qdisk_spill(monkeypatch, tmp_path):
    """P0-4: build_static_w_from_restart restores QHostSpill/QDiskSpill before unfold & unpack_axis."""
    import contextlib
    from common import collectives
    from gw import static_screening
    from tests.unit.test_unit_w24_host_staged_screening import (
        _build_symmetric_crystal_pair,
    )

    mesh = _mesh2x2()
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=30083)["ibz"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    @dataclasses.dataclass
    class _CfgStub:
        paths: object
        input_dir: str
        bispinor: bool = False
        qp_solver: object = None
        restart: bool = False
        do_screened: bool = False

        def with_band_request(self, _wfn, _print_fn):
            return self

    cfg = _CfgStub(
        paths=NS(wfn_file=str(tmp_path / "WFN.h5"), centroids_file=str(tmp_path / "c.h5")),
        input_dir=str(tmp_path),
    )

    # Expected unfolded + unpacked result from resident V_q used as W
    w_expected = V_q.unfold(mesh)
    w_expected = meta.mu_basis.unpack_axis(w_expected, -2)
    w_expected = meta.mu_basis.unpack_axis(w_expected, -1)
    w_expected_np = np.asarray(w_expected)

    face = NamedSharding(mesh, P(None, "x", "y"))
    v_np = np.asarray(V_q.values)
    w_disk = collectives.allocate_q_disk_spill(
        v_np.shape, v_np.dtype, face, scratch_dir=str(tmp_path), tag="w30e_bse_w0", max_stage_bytes=4096,
    )
    for q in range(v_np.shape[0]):
        collectives.write_q_host_slice(
            w_disk, q, collectives.device_put_process_local(v_np[q : q + 1], face), delete=True,
        )
    w_disk.flush(agree=True)
    w_disk_op = dataclasses.replace(V_q, values=w_disk)

    seen_allow_dw0: list[object] = []

    class _DummyWfn:
        occs = np.ones((1, 2))
        fft_grid = (4, 4, 4)

        def symmetry(self):
            return sym

    with monkeypatch.context() as mp:
        mp.setattr(static_screening.LorraxConfig, "from_input_file", lambda _f, print_fn=print: cfg)
        mp.setattr("wfn_loader.WfnLoader", lambda *a, **k: contextlib.nullcontext(_DummyWfn()))
        mp.setattr(static_screening, "infer_material_class", lambda _o: "insulator")
        mp.setattr("gw.efermi.solve_oneshot_occupations", lambda *a, **k: None)
        mp.setattr(
            "file_io.load_centroid_basis",
            lambda *a, **k: NS(orbit_closed=True, centroid_indices=cidx, n_rmu=meta.n_rmu, lattice=meta.mu_basis.lattice),
        )
        mp.setattr("gw.gw_init.prepare_band_metadata", lambda *a, **k: (meta, None, None))
        mp.setattr(
            "gw.gw_init.prepare_isdf_and_wavefunctions",
            lambda **k: NS(wf_binding_charge={"ok": True}, wf_bundle=wfns, V_qmunu=V_q),
        )
        mp.setattr("gw.head_correction.HeadResolver", lambda *a, **k: NS())

        def _fake_build(*a, **kw):
            seen_allow_dw0.append(kw.get("allow_direct_w0"))
            return w_disk_op, NS(wcoul0=0.5)

        mp.setattr(static_screening, "build_static_screened_w", _fake_build)
        w_out, head_out, vol_out = static_screening.build_static_w_from_restart(
            str(tmp_path / "isdf.h5"), str(tmp_path / "gw.inp"), mesh, print_fn=lambda *a, **k: None,
        )
    assert seen_allow_dw0 == [False], "P0-6: build_static_w_from_restart must pass allow_direct_w0=False!"
    assert w_disk.is_deleted(), "P0-4: QDiskSpill must be consumed/released during restore!"
    assert head_out.wcoul0 == 0.5 and vol_out == float(meta.cell_volume)
    np.testing.assert_allclose(np.asarray(w_out), w_expected_np, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 9. w_isdf P1-4 / P1-9 / P2-3 & minimax_screening P1-2 / P1-3
# ---------------------------------------------------------------------------


def test_w30e_9a_w_isdf_chunk_room_finally_deleted_wc_zeros_cache_and_precompile_align(monkeypatch):
    """w_isdf: chunk_room(None) runs even if block_until_ready raises; deleted W_c safe; zeros JIT cached; precompile aligned."""
    from common import collectives
    from gw import w_isdf

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    n = 4
    rng = np.random.default_rng(30090)
    v_np = _make_psd_v(2, n, seed=30091)
    chi_np = 0.02 * _rand_c128(rng, (2, n, n))
    v_dev = collectives.device_put_process_local(v_np, face)
    chi_dev = collectives.device_put_process_local(chi_np, face)

    # 1) _solve_dist finally restores p.chunk_room(None) even when block_until_ready raises AND never masks active error
    events: list[str] = []

    class _FakeDistPlan:
        backend = "cusolvermp"
        budget_bytes = 1 << 30
        is_native = False

        def chunk_room(self, n0, n1, room):
            events.append(f"chunk_room:{room}")

        def batched(self, A, B, **kw):
            return jnp.linalg.solve(A, B)

    import gw.w_dyson as w_dyson
    w_dyson._w_solve_cache.clear()
    with monkeypatch.context() as mp:
        mp.setattr("distrib_la.plan", lambda *a, **k: _FakeDistPlan())
        mp.setattr(w_dyson, "_post_cusolvermp_lu_chunk_room", lambda *a, **k: True)
        solve_fn = w_isdf._get_w_solve_fn(mesh, 2, n, n, mode="distributed", room=1 << 30, q_chunk=2)
        pref_d = collectives.device_put_process_local(np.complex128(1.0), NamedSharding(mesh, P()))
        mp.setattr(jax, "block_until_ready", lambda _x: (_ for _ in ()).throw(RuntimeError("bur fail")))
        with pytest.raises(RuntimeError, match="bur fail"):
            solve_fn(v_dev, chi_dev, pref_d)
    assert events == ["chunk_room:None"], f"p.chunk_room(None) must run even if block_until_ready raises: {events}"

    # 2) _run_1q_host_staged_dyson with on_q_solved deleting W_c on last q does not crash on sync
    chi_sp = collectives.spill_to_q_host(collectives.device_put_process_local(chi_np, face), delete=True)
    seen_q: list[int] = []

    def _consume_wc(q, W_c):
        seen_q.append(int(q))
        W_c.delete()
        return None

    out_none = w_isdf._run_1q_host_staged_dyson(
        v_dev, chi_sp, collectives.device_put_process_local(np.complex128(1.0), NamedSharding(mesh, P())),
        solve_1q_fn=lambda V_c, c_c, pr: V_c + pr * c_c,
        mesh_xy=mesh, n_ext=n, on_q_solved=_consume_wc,
        write_output=False, release_chi_on_consume=True, sync_last_when_no_output=True,
    )
    assert out_none is None and seen_q == [0, 1]

    # 3) _cached_sharded_c128_zeros_program caches across repeated calls (0 recompiles)
    w_isdf._cached_sharded_c128_zeros_program.cache_clear()
    z1 = w_isdf._cached_sharded_c128_zeros_program(mesh, (2, n, n), False)()
    z2 = w_isdf._cached_sharded_c128_zeros_program(mesh, (2, n, n), False)()
    cinfo = w_isdf._cached_sharded_c128_zeros_program.cache_info()
    assert cinfo.currsize == 1 and cinfo.hits == 1
    assert np.all(np.asarray(z1) == 0.0) and np.all(np.asarray(z2) == 0.0)

    # 4) precompile_solve_w aligns host_staged_tier, stack, and keep_v_live with solve_w (even with V_q=None)
    from runtime.padding import padded_mu_axis
    resolved_calls: list[dict] = []

    def _spy_resolve(meta, mesh_xy, **kw):
        resolved_calls.append(kw)
        return (lambda *a, **k: None), np.complex128(1.0)

    chi_sp2 = collectives.spill_to_q_host(collectives.device_put_process_local(chi_np, face), delete=True)
    with monkeypatch.context() as mp:
        mp.setattr("gw.w_dyson._resolve_w_solve_fn", _spy_resolve)
        w_isdf.precompile_solve_w(
            None, chi_sp2, None, mesh, pref=1.0,
            axis=padded_mu_axis(n, mesh),
            v_slice_fn=lambda q: v_dev[q : q + 1], pass_v_to_callback=True,
        )
    collectives.release_host_spill(chi_sp2)
    assert len(resolved_calls) == 1
    assert resolved_calls[0]["host_staged_tier"] == 2
    assert resolved_calls[0]["stack"] == 2
    assert resolved_calls[0]["keep_v_live"] is True


def test_w30e_9c_compute_chi0_axis_exception_does_not_mask_original(monkeypatch):
    """P1-9: compute_chi0 sum_layout='axis' guards block_until_ready(prepared) in except BaseException:
    so a failing sync NEVER masks the original exception AND axis banks are still released."""
    from common import collectives
    from ffi import fft as F
    from gw import w_isdf
    from gw.minimax_screening import build_static_quadrature
    from tests.unit.test_unit_w24_host_staged_screening import (
        _build_symmetric_crystal_pair,
        _make_gn_ppm_config,
    )

    mesh = _mesh2x2()
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=30093)["ibz"]
    wfns, meta = fx["wfns"], fx["meta"]
    cfg = _make_gn_ppm_config(write_restart_tensors=False)
    quad, e_ref = build_static_quadrature(wfns, cfg.minimax_config, print_fn=lambda *a, **k: None)

    created_axis_arrays: list[jax.Array] = []
    face2 = NamedSharding(mesh, P(None, None, "x", "y"))

    def _fake_prepare(operands, mesh_xy, build, *, label, compile_only=False):
        fresh = collectives.device_put_process_local(np.ones((1, 1, 4, 4), dtype=np.complex128), face2)
        created_axis_arrays.append(fresh)

        def _boom(*a, **k):
            raise RuntimeError("original kernel boom")

        return "axis", (fresh,), _boom

    with F.xla_reference(), monkeypatch.context() as mp:
        mp.setattr("gw.subtile_stream.prepare_green_operands", _fake_prepare)
        mp.setattr(
            jax, "block_until_ready",
            lambda _x: (_ for _ in ()).throw(RuntimeError("secondary sync boom")),
        )
        with pytest.raises(RuntimeError, match="original kernel boom"):
            w_isdf.compute_chi0(
                wfns, quad, meta, mesh, energy_reference=e_ref,
            )
    assert created_axis_arrays and created_axis_arrays[0].is_deleted(), (
        "P1-9: freshly placed axis bank must be deleted even when block_until_ready raises!"
    )


def test_w30e_9b_minimax_rank0_broadcast_and_orbit_interior_device_order(monkeypatch):
    """P1-2: augment_odd_laplace & response_laplace_rule broadcast via rank0_read on P > 1;
    P1-3: _orbit_interior_1q_host_or_stream orders shards strictly in sharding_3d device order."""
    from common import collectives
    from gw import minimax_screening as ms

    # 1) P1-2: rank0_read broadcast for augment_odd_laplace & response_laplace_rule when process_count > 1
    r0_stages: list[str] = []

    def _spy_r0(path, *, stage, read):
        r0_stages.append(stage)
        # Execute read() directly and JSON round-trip just like rank0_read does
        import json
        return json.loads(json.dumps(read()))

    tau_base = np.asarray([0.2, 1.0, 4.0], dtype=np.float64)
    ref_aug = ms._mm.augment_odd_laplace(tau_base, 0.2, 5.0, 1.0, tolerance=1e-4)
    ref_rule = ms._mm.response_laplace_rule(
        0.2, 5.0, np.asarray([1j * 1.0]), rel_tol=1e-4, ordered=True, reference_ry=0.2,
    )
    with monkeypatch.context() as mp:
        mp.setattr(jax, "process_count", lambda: 4)
        mp.setattr(collectives, "rank0_read", _spy_r0)
        got_aug = ms._augment_odd_laplace_rank0(tau_base, 0.2, 5.0, 1.0, tolerance=1e-4)
        got_rule = ms._response_laplace_rule_rank0(0.2, 5.0, 1.0, rel_tol=1e-4, ordered=True)
    assert "minimax.augment_odd_laplace" in r0_stages
    assert "minimax.response_laplace_rule" in r0_stages
    np.testing.assert_array_equal(got_aug[0], ref_aug[0])
    np.testing.assert_array_equal(got_aug[1], ref_aug[1])
    assert got_aug[2] == ref_aug[2] and got_aug[3] == ref_aug[3]
    np.testing.assert_array_equal(got_rule["t"], ref_rule["t"])
    np.testing.assert_array_equal(got_rule["projection_value"], ref_rule["projection_value"])
    np.testing.assert_array_equal(got_rule["odd_projection_value"], ref_rule["odd_projection_value"])
    assert got_rule["node_digest"] == ref_rule["node_digest"]

    # 2) P1-3: _orbit_interior_1q_host_or_stream orders shards in sharding_3d device order
    mesh = _mesh2x2()
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    n_mu = 4
    rng = np.random.default_rng(30092)
    full_fq = (rng.random((1, n_mu, n_mu)) > 0.4).astype(np.uint8)
    full_fmq = (rng.random((1, n_mu, n_mu)) > 0.4).astype(np.uint8)
    expected_full = (full_fq[0] & full_fq[0].T & full_fmq[0] & full_fmq[0].T)[None, :, :]

    ordered_devs = collectives._ordered_local_devices(sh3, list(mesh.local_devices))
    idx_map = sh3.addressable_devices_indices_map((1, n_mu, n_mu))
    # Intentionally insert keys in REVERSED order to expose arbitrary dict order bugs!
    flags_q = {d: full_fq[idx_map[d]].copy() for d in reversed(ordered_devs)}
    flags_mq = {d: full_fmq[idx_map[d]].copy() for d in reversed(ordered_devs)}

    seen_shard_orders: list[list] = []
    orig_restore = collectives.restore_from_host

    def _spy_restore(sp, *, consume=False):
        seen_shard_orders.append([d for d, _ in sp.shards])
        return orig_restore(sp, consume=consume)

    with monkeypatch.context() as mp:
        mp.setattr(collectives, "process_count", lambda: 4)
        mp.setattr(collectives, "restore_from_host", _spy_restore)
        out_map = ms._orbit_interior_1q_host_or_stream(
            flags_q, flags_mq, is_self=False, perm=None,
            xy_mesh=mesh, sharding_3d=sh3, n_mu=n_mu,
        )
    assert len(seen_shard_orders) == 2
    for order in seen_shard_orders:
        assert order == ordered_devs, f"P1-3: shards must follow sharding_3d device order, got {order}"
    for d in ordered_devs:
        np.testing.assert_array_equal(out_map[d], expected_full[idx_map[d]])


# ---------------------------------------------------------------------------
# 10. mpa/poles P0-5 / P1-1 / P2-1 — Partial slice consume, borrowed store, caps, per-field writes
# ---------------------------------------------------------------------------


def test_w30e_10_disk_pole_store_and_source_p05_p11_p21(monkeypatch, tmp_path):
    """P0-5 partial-slice consume; P1-1 borrowed store & strip caps & 3D chunking; P2-1 per-field async writes."""
    from common import collectives
    from gw.mpa.poles import (
        DiskPoleSource,
        DiskPoleStore,
        _MAX_STAGE_CAP_BYTES,
        finalize_disk_gn_ppm_fit,
        make_disk_pole_scratch_path,
    )

    mesh = _mesh2x2()
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    face4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(30100)
    n_p, n_q, n_mu = 4, 2, 8

    om_np = (0.5 + rng.random((n_p, n_q, n_mu, n_mu))).astype(np.float64)
    b_np = _rand_c128(rng, (n_p, n_q, n_mu, n_mu))
    d_np = 0.1 * _rand_c128(rng, (n_p, n_q, n_mu, n_mu))
    om_dev = collectives.device_put_process_local(om_np, face4)
    b_dev = collectives.device_put_process_local(b_np, face4)
    d_dev = collectives.device_put_process_local(d_np, face4)

    # 1) P0-5: DiskPoleSource.read(pole_slice=slice(0, 2), consume=True) MUST NOT release unread poles [2, 4)!
    p_src = DiskPoleSource.from_arrays(
        om_dev, b_dev, d_dev,
        scratch_path=make_disk_pole_scratch_path(str(tmp_path), tag="p05"),
        n_mu_logical=n_mu, mesh_xy=mesh, provenance={"test": "w30e"},
    )
    om0, b0, d0 = p_src.read(
        pole_slice=slice(0, 2), return_sharded=True, include_odd=True, consume=True,
    )
    assert not p_src._released, "P0-5: partial front slice must NOT release DiskPoleSource!"
    np.testing.assert_allclose(np.asarray(om0), om_np[:2], rtol=0, atol=0)
    np.testing.assert_allclose(np.asarray(b0), b_np[:2], rtol=0, atol=0)
    np.testing.assert_allclose(np.asarray(d0), d_np[:2], rtol=0, atol=0)
    om1, b1, d1 = p_src.read(
        pole_slice=slice(2, 4), return_sharded=True, include_odd=True, consume=True,
    )
    assert p_src._released, "P0-5: reaching stop >= n_poles with consume=True should release!"
    np.testing.assert_allclose(np.asarray(om1), om_np[2:], rtol=0, atol=0)
    np.testing.assert_allclose(np.asarray(b1), b_np[2:], rtol=0, atol=0)
    np.testing.assert_allclose(np.asarray(d1), d_np[2:], rtol=0, atol=0)

    # 2) P1-1: read_strip_cap_bytes clamped to _max_stage_bytes <= 256 MiB; release(unlink=False) preserves store;
    #          borrowed store with NaN is NOT destroyed on from_ppm_disk_store validation error!
    st_big_cap = DiskPoleStore(
        make_disk_pole_scratch_path(str(tmp_path), tag="cap_clamp"),
        n_p=1, n_q=n_q, n_mu_pad=n_mu, mesh_xy=mesh,
        read_strip_cap_bytes=(1 << 30), write_strip_cap_bytes=(1 << 30),
        owned=False,
    )
    try:
        assert st_big_cap._max_stage_bytes <= _MAX_STAGE_CAP_BYTES
        assert st_big_cap.read_strip_cap_bytes <= st_big_cap._max_stage_bytes
        st_big_cap.open_write()
        om_bad = om_np[0].copy()
        om_bad[0, 0, 0] = np.nan
        for q in range(n_q):
            st_big_cap.write_1q(
                q,
                collectives.device_put_process_local(om_bad[q : q + 1], face3),
                collectives.device_put_process_local(b_np[0, q : q + 1], face3),
                collectives.device_put_process_local(np.ones((1, n_mu, n_mu), dtype=bool), face3),
                delete=True,
            )
        st_big_cap.finish_writes()

        # release(unlink=False) MUST keep store live and readable
        st_big_cap.release(unlink=False)
        assert not st_big_cap._released and not st_big_cap._scratch.closed

        # from_ppm_disk_store(consume=True) on borrowed store (owned=False) fails validation
        # WITHOUT closing/destroying the borrowed store!
        with pytest.raises(ValueError, match="non-finite"):
            DiskPoleSource.from_ppm_disk_store(
                st_big_cap, keep_invalid=True, consume=True, n_mu_logical=n_mu,
                mesh_xy=mesh, provenance={"test": "borrowed"}, apply_live_mask=False,
            )
        assert not st_big_cap._released and not st_big_cap._scratch.closed
        # Still readable by owner!
        arr_check = st_big_cap.read_1q_field(None, "Omega", 1)
        np.testing.assert_allclose(np.asarray(arr_check), om_bad[1:2], rtol=0, atol=0)
    finally:
        st_big_cap.release(unlink=True)

    # 3) P1-1: read_subtile_field (full_cols=False) & read_strip_3d_for_invalid_static chunking under tiny cap
    n_mu_chunk = 16
    ml, nl = n_mu_chunk // 2, n_mu_chunk // 2
    om_c = (1.0 + rng.random((1, n_q, n_mu_chunk, n_mu_chunk))).astype(np.float64)
    b_c = _rand_c128(rng, (1, n_q, n_mu_chunk, n_mu_chunk))
    d_c = 0.05 * _rand_c128(rng, (1, n_q, n_mu_chunk, n_mu_chunk))
    v_c = (rng.random((n_q, n_mu_chunk, n_mu_chunk)) > 0.25)

    st_tiny = DiskPoleStore(
        make_disk_pole_scratch_path(str(tmp_path), tag="tiny_cap"),
        n_p=1, n_q=n_q, n_mu_pad=n_mu_chunk, mesh_xy=mesh,
        ordered=True, has_valid=True,
        write_strip_cap_bytes=4096, read_strip_cap_bytes=4096,
        host_avail_bytes=4096 / 0.15,  # forces _max_stage_bytes == 4096
    )
    try:
        assert st_tiny._max_stage_bytes == 4096
        assert st_tiny.read_strip_cap_bytes == 4096
        st_tiny.open_write()
        for q in range(n_q):
            st_tiny.write_1q(
                q,
                collectives.device_put_process_local(om_c[0, q : q + 1], face3),
                collectives.device_put_process_local(b_c[0, q : q + 1], face3),
                collectives.device_put_process_local(v_c[q : q + 1], face3),
                collectives.device_put_process_local(d_c[0, q : q + 1], face3),
                delete=True,
            )
        st_tiny.finish_writes()

        # Partial column sub-tile read under 4096 B cap (exercises chunked path + bounded row_scratch + buf)
        sub_b = st_tiny.read_subtile_field(None, "B", 1, ml - 2, 1, nl - 2, p_lo=0, p_hi=1)
        idx_map_chunk = st_tiny.sharding_4d.addressable_devices_indices_map((1, n_q, n_mu_chunk, n_mu_chunk))
        sub_idx_map = st_tiny.sharding_4d.addressable_devices_indices_map((1, n_q, 2 * (ml - 2), 2 * (nl - 2)))
        sub_b_np = np.asarray(sub_b)
        for dev in st_tiny._local_devs:
            sl_full = idx_map_chunk[dev]
            sl_sub = sub_idx_map[dev]
            ref_local = b_c[sl_full][:, :, 1 : 1 + (ml - 2), 1 : 1 + (nl - 2)]
            np.testing.assert_allclose(sub_b_np[sl_sub], ref_local, rtol=0, atol=0)

        # read_strip_3d_for_invalid_static chunked along rows (force tiny cap -> chunked path!)
        om_s, b_s, val_s = st_tiny.read_strip_3d_for_invalid_static(None, 0, 0, ml, 1, nl - 2)
        idx3_full = st_tiny.sharding_3d.addressable_devices_indices_map((1, n_mu_chunk, n_mu_chunk))
        idx3_sub = st_tiny.sharding_3d.addressable_devices_indices_map((1, 2 * ml, 2 * (nl - 2)))
        om_s_np, b_s_np, val_s_np = np.asarray(om_s), np.asarray(b_s), np.asarray(val_s)
        for dev in st_tiny._local_devs:
            sf = idx3_full[dev]
            ss = idx3_sub[dev]
            np.testing.assert_allclose(om_s_np[ss], om_c[0, 0:1][sf][:, :, 1 : 1 + (nl - 2)], rtol=0, atol=0)
            np.testing.assert_allclose(b_s_np[ss], b_c[0, 0:1][sf][:, :, 1 : 1 + (nl - 2)], rtol=0, atol=0)
            np.testing.assert_array_equal(val_s_np[ss], v_c[0:1][sf][:, :, 1 : 1 + (nl - 2)])

        # 4) P2-1: finalize_disk_gn_ppm_fit submits narrow per-segment writes (len(segs) == 1, never cross-field!)
        submitted_segs: list[list[tuple[int, int]]] = []
        orig_submit = st_tiny._scratch.submit_write_segments

        def _spy_submit(segments, **kw):
            submitted_segs.append([(int(o), int(nb)) for o, _, nb in segments])
            return orig_submit(segments, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(st_tiny._scratch, "submit_write_segments", _spy_submit)
            _, stats = finalize_disk_gn_ppm_fit(
                st_tiny,
                z_probe=1.0j,
                fallback_omega=1.0,
                n_valid=int(np.count_nonzero(v_c)),
                omega_min_raw=float(np.min(om_c)),
                omega_max_raw=float(np.max(om_c)),
                coarsen_extreme_tails=False,
                ordered=True,
                xy_mesh=mesh,
            )
        assert submitted_segs, "Expected async write segments in ordered finalize_disk_gn_ppm_fit"
        assert all(len(s) == 1 for s in submitted_segs), (
            f"P2-1: each submit_write_segments call must cover one narrow field segment, got {submitted_segs[:5]}"
        )
        assert stats["odd_even_residue_ratio"] is not None
    finally:
        st_tiny.release(unlink=True)
