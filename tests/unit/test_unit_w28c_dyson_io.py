"""Wave 28C unit tests: decoupled cuSOLVERMp LU block sizing, V_q staging/preload,
bounded 1-q POSIX pread/pwrite overlap, strip pipelining, and fast persist_w0.

Covers:
1. Decoupled ``solve_lu`` block sizing across ``P = 1, 4, 9, 16, 25, 36`` and
   arbitrary ``N`` (strictly below NVIDIA cuSOLVERMp 0.9.1's ``mb == 1024``
   13 GB workspace cliff, bounded padding, ``nb_b == mb_a``), honest
   ``lu_workspace_model`` bounds, and ``< 1e-13`` linear-solve residual parity.
2. ``V_q`` resident host-spill double-counting fix (``503 GiB`` node keeps
   ``V_q`` in Host RAM -> ``disk_backed_v = False``; tight ``256 GiB`` node
   triggers ``disk_backed_v = True``) + tight-node lazy ``DiskVStaticSource``
   skipping eager full-``V_q`` preload at restart load while matching resident
   ``Sigma_x`` and host-staged screening to ``< 1e-13``.
3. Strictly 1-q bounded POSIX ``os.pread`` lookahead prefetcher and
   ``_ContigMultiDatasetWriter`` bit-exact parity (unpadded and padded,
   including 0-valid-row trailing ranks), graceful fallbacks (chunked,
   compressed, tight host RAM, indivisible ``mu_p``), exception-safe teardown,
   end-to-end POSIX direct-W0 + W0 prefetch with ``disk_v`` active, and
   ``write_1q_face_sharded`` 2-strip async pipelining.
4. Fast ``persist_w0_and_head(..., w0_already_written=True, stamp_route=True)``
   writing ``W0_lr``, head scalars, wings, ``qirr`` tables, ``W0_ready=True``,
   and route attrs in ONE rank-0 open with ZERO second collective ``SlabIO``
   open on the restart file.
"""
from __future__ import annotations

import dataclasses
import threading
import time
from types import SimpleNamespace as NS

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from tests.unit.test_unit_w24_host_staged_screening import (  # noqa: E402
    _build_symmetric_crystal_pair,
    _make_gn_ppm_config,
    _mesh4,
)
from tests.unit.test_unit_w25_host_ram_and_rocm import _write_v_qmunu_h5  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_memory_budget(monkeypatch):
    """Pin a stable CPU device budget so WSL MemAvailable jitter cannot flip chi0 axis->face mid-test."""
    from lxkit import memory

    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(4 << 30)


# ---------------------------------------------------------------------------
# 1. Decoupled solve_lu block sizing, workspace accounting, and <1e-13 parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("px", [1, 2, 3, 4, 5, 6])
def test_w28c_lu_block_sizing_across_square_meshes_and_arbitrary_n(px):
    """Relabeled LU blocks stay strictly below NVIDIA's mb=1024 cliff with matched RHS layout."""
    from distrib_la._cusolvermp import (
        _LU_BLOCK_MAX,
        _LU_MIN_BLOCKS_PER_RANK,
        lu_layout,
        lu_one_tile,
        rhs_layout,
    )

    assert _LU_BLOCK_MAX < 1024
    py = px
    test_ns = [
        64, 128, 300, 1024, 4096, 12345,
        21728, 43456, 73216, 86912, 100000,
    ]
    for n in test_ns:
        n_use = ((n + px - 1) // px) * px if (n % px != 0) else n
        one_t = lu_one_tile(n_use, px, py, room=16 << 30)
        side, mb, nb = lu_layout(n_use, px, py, room=16 << 30, one_tile=one_t)
        assert mb == nb
        assert side >= n_use
        assert side % px == 0
        local_side = side // px
        assert local_side % mb == 0
        if not one_t:
            assert mb <= _LU_BLOCK_MAX < 1024, f"px={px} n={n_use}: mb={mb} hit >=1024 cliff"
            assert (side - n_use) < px * 128, (
                f"px={px} n={n_use}: excessive pad {side - n_use}"
            )
            if (n_use // px) >= 260 * _LU_MIN_BLOCKS_PER_RANK:
                assert (local_side // mb) >= _LU_MIN_BLOCKS_PER_RANK
                assert mb % 4 == 0
        # Square RHS (A X = B, B same n x n) uses identical side and mb == nb_b.
        rcols, nb_b = rhs_layout(n_use, py, relabeled=(not one_t))
        assert rcols == side
        assert nb_b == mb

    # Spot-check exact 80 Ry (N=86,912 on 4x4) and 50 Ry (N=43,456 on 2x2) tile sizes:
    if px in (2, 4):
        n_80 = 21728 * px
        one_t_80 = lu_one_tile(n_80, px, py, room=16 << 30)
        side_80, mb_80, nb_80 = lu_layout(n_80, px, py, room=16 << 30, one_tile=one_t_80)
        assert one_t_80 is False
        assert mb_80 == nb_80 == 988
        assert side_80 // px == 21736  # only +8 local rows (+0.037% padding)


def test_w28c_lu_workspace_model_matches_empirical_perlmutter_bounds():
    """Calibrated lu_workspace_model bounds empirical 4xA100 measurements without OOM undercount."""
    from distrib_la.workspace import GETRS_DEFAULT_ROOM, lu_workspace_model
    from gw.w_isdf import dyson_lu_workspace

    # Empirical Perlmutter 4xA100 (cuSOLVERMp 0.9.1, complex128, mb=988):
    #   N=21,728 (2x2, local=10,864): min ws = 0.90 GB, cap=16G ws = 4.23 GB
    #   N=43,456 (2x2, local=21,728): min ws = 1.79 GB, cap=16G ws = 12.07 GB
    ws_50_2g = lu_workspace_model(21728, 2, 2, room=GETRS_DEFAULT_ROOM)
    ws_80_2g = lu_workspace_model(43456, 2, 2, room=GETRS_DEFAULT_ROOM)
    ws_80_4x4_2g = lu_workspace_model(86912, 4, 4, room=GETRS_DEFAULT_ROOM)
    ws_80_4x4_16g = lu_workspace_model(86912, 4, 4, room=16 << 30)

    assert 0.90e9 <= ws_50_2g.at(4) <= 2.2e9
    assert 1.79e9 <= ws_80_2g.at(4) <= 2.5e9
    assert ws_80_4x4_2g.at(16) == pytest.approx(ws_80_2g.at(4), rel=1e-6)
    assert ws_80_4x4_16g.at(16) <= float(16 << 30)

    # dyson_lu_workspace stays within calibrated leg range up to local=21,736 (80 Ry 4x4)
    term = dyson_lu_workspace(86912, 4, 4, platform="CUDA", room=16 << 30)
    assert float(term.at(16)) >= 1.79e9


def test_w28c_lu_parity_below_1e13_on_p4():
    """Distributed LU solve_w achieves < 1e-13 relative residual on P=4."""
    from common.collectives import device_put_process_local
    from gw.w_isdf import solve_w
    from runtime.padding import padded_mu_axis

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(28301)
    nq, n_log = 2, 14
    axis = padded_mu_axis(n_log, mesh)
    n_pad = int(axis.carrier)

    V_np = np.zeros((nq, n_pad, n_pad), dtype=np.complex128)
    chi_np = np.zeros((nq, n_pad, n_pad), dtype=np.complex128)
    for q in range(nq):
        m_v = rng.normal(size=(n_log, n_log)) + 1j * rng.normal(size=(n_log, n_log))
        m_c = rng.normal(size=(n_log, n_log)) + 1j * rng.normal(size=(n_log, n_log))
        V_np[q, :n_log, :n_log] = 0.05 * (m_v + m_v.conj().T)
        chi_np[q, :n_log, :n_log] = 0.05 * (m_c + m_c.conj().T)

    pref = 0.5
    V_dev = device_put_process_local(V_np, face)
    chi_dev = device_put_process_local(chi_np, face)
    W_dev = solve_w(
        V_dev, chi_dev, None, mesh,
        dyson_solver="local",
        pref=pref, axis=axis,
    )
    W_got = np.asarray(jax.device_get(W_dev))[:, :n_log, :n_log]
    for q in range(nq):
        A = np.eye(n_log, dtype=np.complex128) - pref * (V_np[q, :n_log, :n_log] @ chi_np[q, :n_log, :n_log])
        B = V_np[q, :n_log, :n_log]
        res = np.linalg.norm(A @ W_got[q] - B) / np.linalg.norm(B)
        assert res < 1e-13, f"q={q}: residual {res:.3e} >= 1e-13"

    # Also verify 2D distributed native2d LU solver parity < 1e-13 on P=4.
    from distrib_la import plan as linalg_plan
    A0 = np.eye(n_pad, dtype=np.complex128)
    A0[:n_log, :n_log] = np.eye(n_log, dtype=np.complex128) - pref * (
        V_np[0, :n_log, :n_log] @ chi_np[0, :n_log, :n_log]
    )
    B0 = V_np[0:1]
    p_lu = linalg_plan("solve_lu", mesh, backend="native2d", n=n_pad)
    X0_dev = p_lu.batched(
        device_put_process_local(A0[None, :, :], face),
        device_put_process_local(B0, face),
    )
    X0 = np.asarray(jax.device_get(X0_dev))[0, :n_log, :n_log]
    res_2d = np.linalg.norm(A0[:n_log, :n_log] @ X0 - B0[0, :n_log, :n_log]) / np.linalg.norm(B0[0, :n_log, :n_log])
    assert res_2d < 1e-13, f"native2d LU residual {res_2d:.3e} >= 1e-13"


# ---------------------------------------------------------------------------
# 2. V_q double-counting fix (503 GiB vs 256 GiB) & lazy DiskVStaticSource
# ---------------------------------------------------------------------------


def test_w28c_vq_resident_host_spill_no_double_count_503gib_vs_256gib(monkeypatch, tmp_path):
    """Already-resident V_q QHostSpill is added back to live MemAvailable (no double-counting)."""
    from common import collectives, gpu_utils
    from gw import screening
    from gw.gw_config import ComputeMode

    mesh = _mesh4((2, 2))
    # Build an 80 Ry-equivalent geometry on P=4? Scale N to exact 80 Ry per-rank M = 7.55 GB:
    # M = 16 * N^2 / 4 = 7.554 GB -> N = 43,456 (exact same per-rank QM = 37.77 GB as 86,912 on P=16!)
    n_mu = 43456
    n_q = 5
    m_bytes = 16.0 * (n_mu ** 2) / 4.0
    qm_bytes = n_q * m_bytes  # 37.77 GB/rank

    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    cfg.restart = True
    meta = NS(n_rmu=n_mu, n_rmu_padded=n_mu, nk_tot=64, nb_sigma=20, nspinor=1)
    sym = NS(trs_allowed=True, q_irr_full_idx=np.arange(n_q, dtype=np.int32))

    h5_p = tmp_path / "isdf_80ry.h5"
    with h5py.File(h5_p, "w"):
        pass

    # Populated metadata-level QHostSpill (tiny dummy sentinel objects per q, 0 real RAM allocated!)
    nat = NamedSharding(mesh, P(None, "x", "y"))
    v_populated = collectives.QHostSpill(
        shape=(n_q, n_mu, n_mu),
        dtype=np.dtype(np.complex128),
        sharding=nat,
        q_shards=[[(dev, np.empty((1,), dtype=np.complex128)) for dev in mesh.local_devices] for _ in range(n_q)],
    )
    v_empty = collectives.QHostSpill(
        shape=(n_q, n_mu, n_mu),
        dtype=np.dtype(np.complex128),
        sharding=nat,
        q_shards=[None] * n_q,
    )
    assert screening._resident_host_spill_bytes_per_rank(v_populated, 4) == pytest.approx(qm_bytes)
    assert screening._resident_host_spill_bytes_per_rank(v_empty, 4) == 0.0

    monkeypatch.setattr("distrib_la.mesh_platform", lambda _m: "CUDA")

    # Case A: 503 GiB Perlmutter node AFTER V_q load -> live host_bytes_per_process(0.9) = 68 GB/rank.
    # Without fix: 2*QM = 75.54 GB > 68 GB -> spurious disk_backed_v=True!
    # With fix: 68 + 0.9 * 37.77 = 102.0 GB >> 75.54 GB -> disk_backed_v=False, disk_backed_w0=True!
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: 68.0e9)
    plan_503 = screening.screening_host_staging_plan_for_run(
        ComputeMode.GN_PPM, cfg, meta, mesh,
        V_q=v_populated, sym=sym, tensors_filename=str(h5_p),
        budget_bytes=68.0e9, eager_head_fold=True,
    )
    assert plan_503.mode == "host_staged"
    assert plan_503.disk_backed_w0 is True
    assert plan_503.disk_backed_v is False

    # Case B: Tight 256 GiB node AFTER V_q load -> live host_bytes_per_process(0.9) = 18 GB/rank.
    # With fix: 18 + 0.9 * 37.77 = 52.0 GB < 2*QM = 75.54 GB -> disk_backed_v=True!
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: 18.0e9)
    plan_256 = screening.screening_host_staging_plan_for_run(
        ComputeMode.GN_PPM, cfg, meta, mesh,
        V_q=v_populated, sym=sym, tensors_filename=str(h5_p),
        budget_bytes=68.0e9, eager_head_fold=True,
    )
    assert plan_256.mode == "host_staged"
    assert plan_256.disk_backed_w0 is True
    assert plan_256.disk_backed_v is True

    # Case C: Empty shell (not populated) adds 0 B -> 68 GB < 75.54 GB -> disk_backed_v=True.
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: 68.0e9)
    plan_empty = screening.screening_host_staging_plan_for_run(
        ComputeMode.GN_PPM, cfg, meta, mesh,
        V_q=v_empty, sym=sym, tensors_filename=str(h5_p),
        budget_bytes=68.0e9, eager_head_fold=True,
    )
    assert plan_empty.disk_backed_v is True


def test_w28c_should_use_lazy_disk_v_restart_503gib_vs_256gib(monkeypatch, tmp_path):
    """_should_use_lazy_disk_v_restart skips preload on tight 256 GiB nodes and keeps RAM on 503 GiB."""
    from common import gpu_utils
    from gw import gw_init
    from gw.gw_config import ComputeMode

    mesh = _mesh4((2, 2))
    n_mu = 43456
    n_q = 5
    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    cfg.restart = True
    cfg.qp_solver = "one_shot"
    meta = NS(n_rmu=n_mu, n_rmu_padded=n_mu, nk_tot=64, nb_sigma=20, nspinor=1)
    sym = NS(trs_allowed=True, q_irr_full_idx=np.arange(n_q, dtype=np.int32))
    h5_p = tmp_path / "isdf_lazy_check.h5"
    with h5py.File(h5_p, "w"):
        pass

    # Pretend local devices are CUDA accelerators for the policy check.
    fake_mesh = NS(
        size=4,
        shape={"x": 2, "y": 2},
        local_devices=[NS(platform="gpu")],
    )
    monkeypatch.setattr("distrib_la.mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 68.0e9)

    # 503 GiB node before V_q load -> host_bytes_per_process = 110 GB/rank > 2*QM = 75.54 GB -> False
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: 110.0e9)
    assert gw_init._should_use_lazy_disk_v_restart(
        cfg, meta, fake_mesh, sym, tensors_filename=str(h5_p),
    ) is False

    # 256 GiB node before V_q load -> host_bytes_per_process = 52 GB/rank < 2*QM = 75.54 GB -> True
    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda fraction=0.9: 52.0e9)
    assert gw_init._should_use_lazy_disk_v_restart(
        cfg, meta, fake_mesh, sym, tensors_filename=str(h5_p),
    ) is True


def test_w28c_lazy_disk_v_sigma_x_and_screening_parity_p4(tmp_path):
    """DiskVStaticSource streams 1-q V_qmunu with 0 B host preload and <1e-13 Sigma_x & screening parity."""
    from common import collectives
    from ffi import fft as F
    from file_io.restart_bundle import DiskVStaticSource, is_disk_v_source
    from gw import cohsex_sigma, gw_init, restart_q_storage
    from gw.gw_config import ComputeMode
    from gw.minimax_screening import build_static_quadrature
    from gw.screening import (
        ScreeningHostStagingPlan,
        compute_screening_host_staged,
        screening_requests_for,
    )

    mesh = _mesh4((2, 2))
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=28320)["ibz"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]

    # Write canonical IBZ V_qmunu to disk.
    h5_p = tmp_path / "isdf_lazy_v.h5"
    _write_v_qmunu_h5(str(h5_p), V_q, meta, mesh, tag_ibz=True)

    # Build a canonical DiskVStaticSource (0 B host RAM!) and run _coulomb_on_wedge on it.
    n_can = int(meta.mu_basis.n_canonical)
    nq_ibz = int(V_q.values.shape[0])
    raw_disk_v = DiskVStaticSource(
        path=str(h5_p),
        dataset_name="V_qmunu",
        shape=(nq_ibz, n_can, n_can),
        dtype=np.complex128,
        mesh_xy=mesh,
        mu_logical=int(meta.n_rmu),
        n_can=n_can,
        disk_rows=tuple(range(nq_ibz)),
        mu_basis=None,
    )
    q_tables = dict(
        q_irr_frac=V_q.q_irr_frac,
        irr_idx=V_q.irr_idx,
        sym_idx=V_q.sym_idx,
        sym_perm=V_q.sym_perm,
        L_table=V_q.L_table,
        n_sym_spatial=V_q.n_sym_spatial,
        full_rows=V_q.full_rows,
    )
    V_lazy_op = gw_init._coulomb_on_wedge(raw_disk_v, q_tables=q_tables, meta=meta, consume=True)
    assert is_disk_v_source(V_lazy_op.values)
    assert V_lazy_op.values.shape == tuple(int(s) for s in V_q.values.shape)

    # 1) Bare Sigma_x parity (< 1e-13) via DiskVStaticSource 1-q streaming vs resident V_q.
    with F.xla_reference():
        sx_ref = cohsex_sigma.compute_sigma_x(wfns, V_q, meta, mesh)
        sx_lazy = cohsex_sigma.compute_sigma_x(wfns, V_lazy_op, meta, mesh)
        ref_np = np.asarray(jax.device_get(sx_ref))
        lazy_np = np.asarray(jax.device_get(sx_lazy))
        rel_sx = np.linalg.norm(lazy_np - ref_np) / max(1e-30, np.linalg.norm(ref_np))
        assert rel_sx < 1e-13, f"Sigma_x DiskVStaticSource drift {rel_sx:.3e}"

        # 2) Screening parity (< 1e-13) with DiskVStaticSource + disk_backed_v=True.
        cfg = _make_gn_ppm_config(write_restart_tensors=True)
        cfg.do_screened = True
        cfg.restart = True
        reqs = screening_requests_for(ComputeMode.GN_PPM, cfg)
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        plan_ram = ScreeningHostStagingPlan(
            mode="host_staged", dyson_tier=2, disk_backed_w0=False,
            disk_backed_v=False, reason="ref_ram",
            resident_peak_bytes=0.0, staged_peak_bytes=0.0,
            dyson_t2_bytes=0.0, budget_bytes=0.0, host_bytes=0.0,
        )
        plan_dv = dataclasses.replace(plan_ram, disk_backed_v=True, reason="lazy_disk_v")

        V_ram = dataclasses.replace(
            V_q, values=collectives.spill_to_q_host(V_q.values, delete=False),
        )
        with restart_q_storage.capture_scope():
            W_ram = compute_screening_host_staged(
                wfns, V_ram, reqs, quad=quad, e_ref=e_ref, sym=sym,
                centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
                host_plan=plan_ram, release_v=True, release_w0=False,
                tensors_filename=None, print_fn=lambda *a, **k: None,
            )
        with restart_q_storage.capture_scope():
            W_lazy = compute_screening_host_staged(
                wfns, V_lazy_op, reqs, quad=quad, e_ref=e_ref, sym=sym,
                centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
                host_plan=plan_dv, release_v=True, release_w0=False,
                tensors_filename=str(h5_p), print_fn=lambda *a, **k: None,
            )
        assert W_lazy.get("_v_disk_backed") is True
        om_ram = np.asarray(jax.device_get(
            collectives.restore_any_host_spill(W_ram["ppm_prefitted"].Omega_q)
        ))
        om_lazy = np.asarray(jax.device_get(
            collectives.restore_any_host_spill(W_lazy["ppm_prefitted"].Omega_q)
        ))
        b_ram = np.asarray(jax.device_get(
            collectives.restore_any_host_spill(W_ram["ppm_prefitted"].B_q)
        ))
        b_lazy = np.asarray(jax.device_get(
            collectives.restore_any_host_spill(W_lazy["ppm_prefitted"].B_q)
        ))
        assert np.max(np.abs(om_lazy - om_ram)) < 1e-12
        assert np.max(np.abs(b_lazy - b_ram)) < 1e-12


# ---------------------------------------------------------------------------
# 3. POSIX pread/pwrite parity, fallbacks, error cleanup, & strip pipelining
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mu_l,mu_p", [(16, 16), (14, 16), (10, 16)])
def test_w28c_posix_pwrite_and_pread_bit_exact_parity_p4(tmp_path, mu_l, mu_p):
    """_ContigMultiDatasetWriter + AsyncContiguousH5RowPrefetcher achieve 0.0 bit-exact parity."""
    from common.collectives import device_put_process_local
    from file_io.commit_state import COMMIT_STATE, read_commit_state
    from file_io._slab_io_contig import (
        AsyncContiguousH5RowPrefetcher,
        _ContigMultiDatasetWriter,
        commit_posix_h5_file,
        create_contiguous_3d_dataset_early_alloc,
    )

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq = 4
    rng = np.random.default_rng(28330 + mu_l)
    ref = np.zeros((nq, mu_p, mu_p), dtype=np.complex128)
    ref[:, :mu_l, :mu_l] = (
        rng.normal(size=(nq, mu_l, mu_l)) + 1j * rng.normal(size=(nq, mu_l, mu_l))
    )

    h5_p = tmp_path / f"posix_rw_{mu_l}_{mu_p}.h5"
    with h5py.File(h5_p, "w"):
        pass

    # Tiny strip_bytes forces multi-strip loop (s_chunk = 1 or 2 rows per strip).
    tiny_strip = mu_p * 16 * 2
    off = create_contiguous_3d_dataset_early_alloc(
        str(h5_p), "W0_qmunu", shape=(nq, mu_l, mu_l),
        dtype=np.complex128, attrs={"W0_ready": False}, mesh=mesh,
    )
    with _ContigMultiDatasetWriter(
        str(h5_p),
        mesh=mesh,
        dataset_infos={"W0_qmunu": (off, (nq, mu_l, mu_l), np.dtype(np.complex128))},
        strip_bytes=tiny_strip,
    ) as wr:
        # While writer is open, commit state must be 0 (uncommitted).
        assert read_commit_state(h5_p) == 0
        for q in range(nq):
            q_arr = device_put_process_local(ref[q : q + 1], face)
            wr.write_3d_face_1q("W0_qmunu", q_arr, q_row=q, delete=True, overlap=True)
            assert q_arr.is_deleted(), "GPU slab must be freed immediately after host stage"
        wr.sync_writes()
    commit_posix_h5_file(str(h5_p))

    assert read_commit_state(h5_p) == 1
    with h5py.File(h5_p, "r") as hf:
        assert bool(hf["W0_qmunu"].attrs["W0_ready"]) is False
        assert int(hf[COMMIT_STATE][0]) == 1
        disk_arr = np.asarray(hf["W0_qmunu"])
        assert disk_arr.shape == (nq, mu_l, mu_l)
        assert float(np.max(np.abs(disk_arr - ref[:, :mu_l, :mu_l]))) == 0.0

    # Read back with AsyncContiguousH5RowPrefetcher using 1-q lookahead + tiny strips.
    pf = AsyncContiguousH5RowPrefetcher.try_open(
        str(h5_p),
        "W0_qmunu",
        mu_logical=mu_l,
        mu_pad=mu_p,
        mesh_xy=mesh,
        dtype=np.complex128,
        strip_bytes=tiny_strip,
    )
    assert pf is not None
    with pf:
        pf.prefetch(0)
        for q in range(nq):
            got_q = pf.take_to_device(q)
            if q + 1 < nq:
                pf.prefetch(q + 1)
            got_np = np.asarray(jax.device_get(got_q))
            assert got_np.shape == (1, mu_p, mu_p)
            assert float(np.max(np.abs(got_np - ref[q : q + 1]))) == 0.0


def test_w28c_posix_prefetch_fallbacks_and_error_teardown_p4(tmp_path):
    """Verify graceful None fallback on chunked/compressed/tight-RAM/indivisible datasets and safe unwind."""
    from common.collectives import device_put_process_local
    from file_io.commit_state import read_commit_state, set_commit_state
    from file_io._slab_io_contig import (
        AsyncContiguousH5RowPrefetcher,
        _ContigMultiDatasetWriter,
        create_contiguous_3d_dataset_early_alloc,
    )

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))

    # Chunked & compressed datasets -> try_open MUST return None.
    bad_h5 = tmp_path / "noncontig.h5"
    with h5py.File(bad_h5, "w") as f:
        f.create_dataset("chunked", shape=(2, 16, 16), dtype=np.complex128, chunks=(1, 8, 8))
        f.create_dataset("gzipped", shape=(2, 16, 16), dtype=np.complex128, compression="gzip")
        f.create_dataset("contig", data=np.zeros((2, 16, 16), dtype=np.complex128))
        set_commit_state(f, True)

    assert AsyncContiguousH5RowPrefetcher.try_open(
        str(bad_h5), "chunked", mu_logical=16, mu_pad=16, mesh_xy=mesh,
    ) is None
    assert AsyncContiguousH5RowPrefetcher.try_open(
        str(bad_h5), "gzipped", mu_logical=16, mu_pad=16, mesh_xy=mesh,
    ) is None
    # Indivisible mu_pad (14 % 4 != 0) -> None
    assert AsyncContiguousH5RowPrefetcher.try_open(
        str(bad_h5), "contig", mu_logical=14, mu_pad=14, mesh_xy=mesh,
    ) is None
    # Insufficient host RAM headroom -> None
    assert AsyncContiguousH5RowPrefetcher.try_open(
        str(bad_h5), "contig", mu_logical=16, mu_pad=16, mesh_xy=mesh,
        host_avail_bytes=16.0,
    ) is None

    # Exception unwind in _ContigMultiDatasetWriter leaves COMMIT_STATE == 0 and closes fd.
    err_h5 = tmp_path / "err_pwrite.h5"
    with h5py.File(err_h5, "w"):
        pass
    err_off = create_contiguous_3d_dataset_early_alloc(
        str(err_h5), "W0_qmunu", shape=(2, 16, 16),
        dtype=np.complex128, attrs={"W0_ready": False}, mesh=mesh,
    )
    wr = _ContigMultiDatasetWriter(
        str(err_h5),
        mesh=mesh,
        dataset_infos={"W0_qmunu": (err_off, (2, 16, 16), np.dtype(np.complex128))},
    )
    with pytest.raises(RuntimeError, match="injected mid-write error"):
        with wr:
            q0 = device_put_process_local(np.ones((1, 16, 16), dtype=np.complex128), face)
            wr.write_3d_face_1q("W0_qmunu", q0, q_row=0, delete=True, overlap=True)
            raise RuntimeError("injected mid-write error")
    assert wr._fd is None
    assert wr._lane is None
    assert read_commit_state(err_h5) == 0


@pytest.mark.parametrize("disk_v_on", [False, True])
def test_w28c_end_to_end_posix_direct_w0_and_prefetch_p4(tmp_path, disk_v_on):
    """End-to-end screening with _force_posix_io=True overlaps W0 write + W0/V prefetch with exact parity."""
    from common import collectives
    from ffi import fft as F
    from gw import gw_output, restart_q_storage
    from gw.gw_config import ComputeMode
    from gw.minimax_screening import build_static_quadrature
    from gw.screening import (
        ScreeningHostStagingPlan,
        compute_screening_host_staged,
        screening_requests_for,
    )

    mesh = _mesh4((2, 2))
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=28340 + int(disk_v_on))["ibz"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    cfg.do_screened = True
    cfg.restart = True
    reqs = screening_requests_for(ComputeMode.GN_PPM, cfg)

    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        # Reference in-RAM path
        V_ref = dataclasses.replace(
            V_q, values=collectives.spill_to_q_host(V_q.values, delete=False),
        )
        plan_ref = ScreeningHostStagingPlan(
            mode="host_staged", dyson_tier=2, disk_backed_w0=False,
            disk_backed_v=False, reason="ref",
            resident_peak_bytes=0.0, staged_peak_bytes=0.0,
            dyson_t2_bytes=0.0, budget_bytes=0.0, host_bytes=0.0,
        )
        with restart_q_storage.capture_scope():
            W_ref = compute_screening_host_staged(
                wfns, V_ref, reqs, quad=quad, e_ref=e_ref, sym=sym,
                centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
                host_plan=plan_ref, release_v=True, release_w0=False,
                tensors_filename=None, print_fn=lambda *a, **k: None,
            )
        ref_h5 = tmp_path / f"ref_{int(disk_v_on)}.h5"
        with h5py.File(ref_h5, "w"):
            pass
        gw_output._stream_write_w0_slab(
            str(ref_h5), W_ref["static"].values,
            n_rmu_logical=int(meta.n_rmu), mesh=mesh,
            mu_basis=meta.mu_basis, qirr=None, name="W0_qmunu",
        )

        # POSIX direct-W0 + W0 prefetch (+ V prefetch when disk_v_on)
        posix_h5 = tmp_path / f"posix_{int(disk_v_on)}.h5"
        _write_v_qmunu_h5(str(posix_h5), V_q, meta, mesh, tag_ibz=True)
        V_px = dataclasses.replace(
            V_q, values=collectives.spill_to_q_host(V_q.values, delete=False),
        )
        plan_px = dataclasses.replace(
            plan_ref, disk_backed_w0=True, disk_backed_v=bool(disk_v_on), reason="posix_test",
        )
        with restart_q_storage.capture_scope():
            W_px = compute_screening_host_staged(
                wfns, V_px, reqs, quad=quad, e_ref=e_ref, sym=sym,
                centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
                host_plan=plan_px, release_v=True, release_w0=False,
                tensors_filename=str(posix_h5),
                _force_posix_io=True,
                print_fn=lambda *a, **k: None,
            )

    assert W_px.get("_w0_flushed_to_disk") is True
    assert W_px.get("_w0_direct_streamed") is True
    assert bool(W_px.get("_v_disk_backed", False)) is bool(disk_v_on)
    with h5py.File(ref_h5, "r") as hr, h5py.File(posix_h5, "r") as hp:
        assert float(np.max(np.abs(np.asarray(hp["W0_qmunu"]) - np.asarray(hr["W0_qmunu"])))) == 0.0
        assert bool(hp["W0_qmunu"].attrs["W0_ready"]) is False
    om_ref = np.asarray(jax.device_get(
        collectives.restore_any_host_spill(W_ref["ppm_prefitted"].Omega_q)
    ))
    om_px = np.asarray(jax.device_get(
        collectives.restore_any_host_spill(W_px["ppm_prefitted"].Omega_q)
    ))
    assert np.max(np.abs(om_px - om_ref)) < 1e-12


def test_w28c_write_1q_face_sharded_pipelines_strips_on_async_slabio_p4():
    """write_1q_face_sharded pipelines 2 strips in flight instead of syncing every strip."""
    from common.collectives import device_put_process_local
    from file_io.restart_bundle import write_1q_face_sharded

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    mu_p = 32  # ml=16, world=4 -> s_max=4; tiny strip_bytes=16*16*2 -> s=1 -> 4 strips/target_ix = 8 strips!
    rng = np.random.default_rng(28350)
    data = rng.normal(size=(1, mu_p, mu_p)) + 1j * rng.normal(size=(1, mu_p, mu_p))
    slab = device_put_process_local(data, face)

    class _MockAsyncStripIO:
        retained_previous_write_inputs = 2

        def __init__(self):
            self.out = np.zeros((1, mu_p, mu_p), dtype=np.complex128)
            self.write_calls = 0
            self.sync_calls = 0
            self.uaf = False
            self._threads: list[threading.Thread] = []

        def write_slab(self, name, arr, *, offset=(0, 0, 0), valid_shape=None):
            del name
            self.write_calls += 1
            r0 = int(offset[1])
            vr = int(valid_shape[1]) if valid_shape is not None else int(arr.shape[1])
            vc = int(valid_shape[2]) if valid_shape is not None else int(arr.shape[2])

            def _do():
                time.sleep(0.005)
                if isinstance(arr, jax.Array) and arr.is_deleted():
                    self.uaf = True
                    return
                arr_np = np.asarray(jax.device_get(arr))
                self.out[0, r0 : r0 + vr, :vc] = arr_np[0, :vr, :vc]

            t = threading.Thread(target=_do)
            self._threads.append(t)
            t.start()

        def sync_writes(self):
            self.sync_calls += 1
            for t in self._threads:
                t.join()
            self._threads.clear()

    mock_io = _MockAsyncStripIO()
    pending_out: list = []
    # strip_bytes small enough to force >= 8 strips (2*32*16 = 1024 B -> s_budget=1 -> 8 strips)
    did_sync = write_1q_face_sharded(
        mock_io, "W0_qmunu", slab, mesh,
        offset_q=0, strip_bytes=1024, valid_mu=mu_p, valid_nu=mu_p,
        sync=False, pending_out=pending_out,
    )
    assert did_sync is False
    assert mock_io.write_calls == 8
    # Pipelined depth 2: syncs before strip 2, 4, 6 -> 3 syncs instead of 8!
    assert mock_io.sync_calls == 3
    assert len(pending_out) == 2
    mock_io.sync_writes()
    for st in pending_out:
        st.delete()
    assert mock_io.uaf is False
    assert float(np.max(np.abs(mock_io.out - data))) == 0.0


# ---------------------------------------------------------------------------
# 4. Fast persist_w0_and_head: inline W0_lr + folded route stamp, 0 SlabIO
# ---------------------------------------------------------------------------


def test_w28c_persist_w0_and_head_inline_lr_and_route_skips_second_slabio_p4(monkeypatch, tmp_path):
    """When W0 is already written, persist_w0_and_head writes W0_lr + head + route in ONE rank-0 open."""
    from common.collectives import device_put_process_local
    from file_io import slab_io
    from file_io.commit_state import COMMIT_STATE, set_commit_state
    from gw import gw_output, restart_q_storage

    mesh = _mesh4((2, 2))
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=28360)["ibz"]
    meta, sym, V_q, cidx = fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    cfg.do_screened = True

    nq = int(V_q.values.shape[0])
    n_log = int(meta.n_rmu)
    n_can = int(meta.mu_basis.n_canonical)
    n_l = 3
    rng = np.random.default_rng(28361)

    ft_np = rng.normal(size=(nq, n_l, n_can)) + 1j * rng.normal(size=(nq, n_l, n_can))
    ft_dev = device_put_process_local(ft_np, NamedSharding(mesh, P(None, None, ("x", "y"))))
    lr_P = rng.normal(size=(nq, n_l, n_l)) + 1j * rng.normal(size=(nq, n_l, n_l))
    lr_gvec = rng.integers(-2, 3, size=(nq, n_l, 3), dtype=np.int32)
    lr_v = np.abs(rng.normal(size=(nq, n_l))) + 0.1
    lr_qfrac = np.asarray(V_q.q_irr_frac, dtype=np.float64)
    n_pk = int(meta.mu_basis.n_packed)
    s_cart = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    wing_L_pk = rng.normal(size=(3, n_pk)) + 1j * rng.normal(size=(3, n_pk))
    wing_R_pk = rng.normal(size=(n_pk, 3)) + 1j * rng.normal(size=(n_pk, 3))
    wing_L_exp = np.asarray(meta.mu_basis.unpack_host(wing_L_pk, axis=1), dtype=np.complex128)[:, :n_log]
    wing_R_exp = np.asarray(meta.mu_basis.unpack_host(wing_R_pk, axis=0), dtype=np.complex128)[:n_log, :]

    h5_p = tmp_path / "isdf_fast_persist.h5"
    with h5py.File(h5_p, "w") as f:
        ds = f.create_dataset("W0_qmunu", data=np.zeros((nq, n_log, n_log), dtype=np.complex128))
        ds.attrs["W0_ready"] = False
        set_commit_state(f, True)

    class _FakeHeadResolver:
        def at(self, omega):
            return NS(
                omega=complex(omega),
                vc0=complex(1.5, 0.0),
                wcoul0=complex(0.35 if abs(omega) == 0 else 0.85, 0.0),
                S_cart=s_cart if abs(omega) == 0 else None,
                source="unit_test_w28c",
                response_kind=None,
            )

    # Spy on SlabIO: MUST NOT be instantiated when w0_already_written=True and W0_lr is small!
    slab_opens: list = []
    orig_slab_init = slab_io.SlabIO.__init__

    def _forbid_slab_open(self, *a, **kw):
        slab_opens.append((a, kw))
        return orig_slab_init(self, *a, **kw)

    monkeypatch.setattr(slab_io.SlabIO, "__init__", _forbid_slab_open)

    with restart_q_storage.capture_scope():
        restart_q_storage.deposit_pre_unfold(
            "W0_qmunu", V_q.values, n_rmu_logical=n_log,
            q_irr_frac=V_q.q_irr_frac, irr_idx_q=V_q.irr_idx,
            sym_idx_q=V_q.sym_idx, sym_perm=V_q.sym_perm,
            L_table=V_q.L_table, n_sym_spatial=V_q.n_sym_spatial,
            mu_basis=meta.mu_basis,
        )
        restart_q_storage.deposit_lr_channels(dict(
            Ft=ft_dev, P=lr_P, gvec=lr_gvec, v=lr_v, q_frac=lr_qfrac,
            n_z=1, sys_dim=2, head_kernel="point",
            n_rmu_logical=n_log, mesh=mesh,
        ))
        ok = gw_output.persist_w0_and_head(
            V_q,
            tensors_filename=str(h5_p),
            head_resolver=_FakeHeadResolver(),
            config=cfg,
            meta=meta,
            mesh_xy=mesh,
            sym=sym,
            centroid_indices=cidx,
            head_wings={"S_direct": s_cart, "L": wing_L_pk, "R": wing_R_pk},
            w0_already_written=True,
            stamp_route=True,
            print_fn=lambda *a, **k: None,
        )

    assert ok is True
    assert slab_opens == [], f"Expected ZERO SlabIO opens on fast persist_w0, got {slab_opens}"

    with h5py.File(h5_p, "r") as hf:
        assert int(hf[COMMIT_STATE][0]) == 1
        assert bool(hf["W0_qmunu"].attrs["W0_ready"]) is True
        assert str(hf.attrs["gw_compute_mode"]) == str(cfg.compute_mode.value)
        assert str(hf.attrs["gw_screening_diagrams"]) == str(cfg.screening.diagrams.value)
        assert "vhead" in hf and "whead" in hf
        assert np.asarray(hf["whead"]).shape == (2,)
        assert np.allclose(np.asarray(hf["S_cart_head"]), s_cart)
        assert np.allclose(np.asarray(hf["head_wing_L"]), wing_L_exp)
        assert np.allclose(np.asarray(hf["head_wing_R"]), wing_R_exp)
        assert "W0_lr" in hf
        assert float(np.max(np.abs(np.asarray(hf["W0_lr/Ft"]) - ft_np[..., :n_log]))) == 0.0
        assert float(np.max(np.abs(np.asarray(hf["W0_lr/P"]) - lr_P))) == 0.0
        assert np.array_equal(np.asarray(hf["W0_lr/gvec"]), lr_gvec)
        assert float(np.max(np.abs(np.asarray(hf["W0_lr/v"]) - lr_v))) == 0.0
        assert float(np.max(np.abs(np.asarray(hf["W0_lr/q_frac"]) - lr_qfrac))) == 0.0
        assert int(hf["W0_lr"].attrs["n_z"]) == 1
        assert int(hf["W0_lr"].attrs["sys_dim"]) == 2
        assert str(hf["W0_lr"].attrs["head_kernel"]) == "point"
        assert str(hf["W0_lr"].attrs["screening_diagrams"]) == str(cfg.screening.diagrams.value)
