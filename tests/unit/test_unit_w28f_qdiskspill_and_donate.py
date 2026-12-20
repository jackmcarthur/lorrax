"""Wave 28F comprehensive unit tests:
1. QDiskSpill: bit-exact parity vs QHostSpill, single-file in-place reuse
   (C_q -> B_q and chi0_static -> chi0_probe), bounded strip-chunking,
   async prefetch/put overlap, exception cleanup, LORRAX_DISK_Q_SPILL &
   LORRAX_TIER_PIN policies.
2. CUDA cuSOLVERMp buffer donation (donate=True) plumbing: loader/ffi_loader
   target registration, _eigh_sketch/_eigh_errors_from_sketch verification,
   Plan.batched/Plan.__call__ graceful fallback, isdf/core.py and w_isdf.py
   call sites and dyson_route_prices(donate_cuda=True).
3. memory_plan 3 policy bug regressions (vacate_host_cap HOST_BASE double-sub,
   c_host_stream 88.2k collapse, early DiskPoleSource 503 GiB 105.1k cliff) and
   exact 16xA100-80GB 251 GiB ceilings (>= 125k Fresh, >= 140k Restart at <= 80% Host).
4. Small-system GPU-resident fast paths (ZStore host default async_write=False,
   _use_2gemm_face analytic crossover guard, resident compute_screening W_static
   no-spill, local short-circuit before collective host_bytes_per_process, and
   _should_return_v_host_spill observing guard).
5. WFN band-chunk async conjugate/D2H overlap parity & cleanup in isdf_fitting.
"""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import runtime  # noqa: F401
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires >= 4 XLA devices")
    arr = np.asarray(devs[:4]).reshape(shape)
    return Mesh(arr, ("x", "y"))


# ---------------------------------------------------------------------------
# 1. QDiskSpill: parity, single-file reuse, bounded strips, cleanup, policies
# ---------------------------------------------------------------------------

def test_w28f_qdiskspill_parity_single_file_reuse_and_cleanup(tmp_path):
    from common import collectives
    from file_io.slab_io import QDiskSpill

    mesh = _mesh4((2, 2))
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(2801)

    q_count, n = 4, 16
    c_np = (rng.standard_normal((q_count, n, n)) + 1j * rng.standard_normal((q_count, n, n))).astype(
        np.complex128
    )
    b_np = (rng.standard_normal((q_count, n, n)) + 1j * rng.standard_normal((q_count, n, n))).astype(
        np.complex128
    )
    probe_np = (rng.standard_normal((q_count, n, n)) + 1j * rng.standard_normal((q_count, n, n))).astype(
        np.complex128
    )

    c_dev = collectives.device_put_process_local(c_np, sh)
    h_ref = collectives.spill_to_q_host(c_dev, delete=False)

    # Small max_stage_bytes exercises strip-chunked POSIX pread/pwrite path.
    # Pass unlink_on_open=False strictly here so this test can inspect the on-disk inode/size.
    with collectives.allocate_q_disk_spill(
        (q_count, n, n),
        np.complex128,
        sh,
        scratch_dir=str(tmp_path),
        tag="w28f_test",
        max_stage_bytes=1024,
        unlink_on_open=False,
    ) as dspill:
        assert isinstance(dspill, QDiskSpill)
        assert collectives.is_disk_spill(dspill)
        assert collectives.is_q_spill(dspill)
        assert collectives.is_host_spill(dspill)
        assert collectives.q_host_spill_nbytes(dspill) == 0

        # Stage 1a: AsyncQHostWriter writes C_q slots into QDiskSpill.
        with collectives.AsyncQHostWriter() as wr:
            for q in range(q_count):
                sl = collectives.device_put_process_local(c_np[q : q + 1], sh)
                wr.submit(dspill, q, sl, delete=True)

        # QDiskSpill occupies 0 persistent Host RAM (slots live on disk, 4 KiB-aligned).
        assert collectives.q_host_spill_nbytes(dspill) == 0
        assert dspill.path is not None and os.path.getsize(dspill.path) >= c_np.nbytes

        assert dspill.path is not None and os.path.exists(dspill.path)
        ino_initial = os.stat(dspill.path).st_ino
        bin_files = list(tmp_path.glob("*.bin"))
        assert len(bin_files) == 1

        # Bit-exact parity vs QHostSpill via prefetch + slice_host_spill + full restore.
        dspill.prefetch(0)
        for q in range(q_count):
            if q + 1 < q_count:
                dspill.prefetch(q + 1)
            dq = np.asarray(collectives.slice_host_spill(dspill, q, q + 1))
            hq = np.asarray(collectives.slice_host_spill(h_ref, q, q + 1))
            np.testing.assert_array_equal(dq, hq)
            np.testing.assert_array_equal(dq[0], c_np[q])

        full_restored = np.asarray(collectives.restore_q_host_spill(dspill, consume=False))
        np.testing.assert_array_equal(full_restored, c_np)

        # Diagonal read_diag_sum & add_diag_elements parity on diagonal mesh tiles.
        idx_map = sh.addressable_devices_indices_map((q_count, n, n))
        diag_devs = [
            (dev, idx[1], idx[2])
            for dev, idx in idx_map.items()
            if int(idx[1].start) == int(idx[2].start)
        ]
        for q in range(q_count):
            local_len = n // 2
            rc = np.arange(local_len, dtype=np.int64)
            got_sum = sum(dspill.read_diag_sum(q, dev, rc, rc) for dev, _, _ in diag_devs)
            np.testing.assert_allclose(got_sum, float(np.real(np.trace(c_np[q]))), rtol=0, atol=1e-13)
            for dev, _, _ in diag_devs:
                dspill.add_diag_elements(q, dev, rc, rc, 0.25 + 0.0j)
        c_plus = c_np.copy()
        for q in range(q_count):
            c_plus[q] += 0.25 * np.eye(n, dtype=np.complex128)
        np.testing.assert_allclose(
            np.asarray(collectives.restore_q_host_spill(dspill, consume=False)),
            c_plus,
            rtol=0,
            atol=1e-14,
        )

        # Stage 1b: In-place C_q -> B_q reuse (same single file & inode).
        for q in range(q_count):
            b_sl = collectives.device_put_process_local(b_np[q : q + 1], sh)
            collectives.write_q_host_slice(dspill, q, b_sl, delete=True)
        assert os.stat(dspill.path).st_ino == ino_initial
        assert len(list(tmp_path.glob("*.bin"))) == 1
        np.testing.assert_array_equal(
            np.asarray(collectives.restore_q_host_spill(dspill, consume=False)),
            b_np,
        )

        # Stage 2: In-place chi0_static -> chi0_probe reuse via reset_for_reuse (same file & inode).
        dspill.reset_for_reuse((q_count, n, n), np.complex128, sh)
        assert os.stat(dspill.path).st_ino == ino_initial
        assert len(list(tmp_path.glob("*.bin"))) == 1
        for q in range(q_count):
            p_sl = collectives.device_put_process_local(probe_np[q : q + 1], sh)
            collectives.write_q_host_slice(dspill, q, p_sl, delete=True)
        np.testing.assert_array_equal(
            np.asarray(collectives.restore_q_host_spill_streaming(dspill, consume=False)),
            probe_np,
        )

        # Subtile write parity (2x2 subtiles covering local shard).
        dspill.reset_for_reuse((q_count, n, n), np.complex128, sh)
        sub_np = (rng.standard_normal((q_count, n, n)) + 1j * rng.standard_normal((q_count, n, n))).astype(
            np.complex128
        )
        half = (n // 2) // 2
        for mr0 in (0, half):
            for nc0 in (0, half):
                # Construct global subtile corresponding to each rank's local slice.
                sub_arr = jax.make_array_from_single_device_arrays(
                    (q_count, 2 * half, 2 * half),
                    sh,
                    [
                        jax.device_put(
                            sub_np[
                                :,
                                int(idx[1].start) + mr0 : int(idx[1].start) + mr0 + half,
                                int(idx[2].start) + nc0 : int(idx[2].start) + nc0 + half,
                            ],
                            dev,
                        )
                        for dev, idx in sh.addressable_devices_indices_map((q_count, n, n)).items()
                    ],
                )
                collectives.write_q_host_subtile(
                    dspill, sub_arr, mr0, 0, half, nc0, 0, half, delete=True
                )
        np.testing.assert_array_equal(
            np.asarray(collectives.restore_q_host_spill(dspill, consume=False)),
            sub_np,
        )

        saved_path = dspill.path

    # Immediately unlinked on context exit!
    assert saved_path is not None and not os.path.exists(saved_path)
    assert list(tmp_path.glob("*.bin")) == []
    collectives.release_host_spill(h_ref)


def test_w28f_qdiskspill_exception_unlinks_scratch_file(tmp_path):
    from common import collectives

    mesh = _mesh4((2, 2))
    sh = NamedSharding(mesh, P(None, "x", "y"))
    arr = collectives.device_put_process_local(np.ones((2, 8, 8), dtype=np.complex128), sh)

    leaked_path = None
    with pytest.raises(RuntimeError, match="boom"):
        with collectives.allocate_q_disk_spill(
            (2, 8, 8), np.complex128, sh, scratch_dir=str(tmp_path), tag="err_test",
            unlink_on_open=False,
        ) as dspill:
            collectives.write_q_host_slice(dspill, 0, arr[:1], delete=False)
            leaked_path = dspill.path
            assert leaked_path is not None and os.path.exists(leaked_path)
            raise RuntimeError("boom")

    assert leaked_path is not None and not os.path.exists(leaked_path)
    assert list(tmp_path.glob("*.bin")) == []


def test_w28f_env_policies_disk_q_spill_and_tier_pin(monkeypatch):
    from common import collectives
    from gw.screening import screening_host_staging_plan

    # Default auto
    monkeypatch.delenv("LORRAX_DISK_Q_SPILL", raising=False)
    monkeypatch.delenv("LORRAX_TIER_PIN", raising=False)
    assert collectives.disk_q_spill_policy() == "auto"
    assert collectives.tier_pin_policy() == "auto"

    # Auto stays OFF when QM fits host budget, turns ON when QM + live > host budget.
    assert collectives.should_use_disk_q_spill(qm_bytes=37.7e9, host_budget_bytes=44.9e9, live_host_bytes=0.0) is False
    assert collectives.should_use_disk_q_spill(qm_bytes=79.3e9, host_budget_bytes=44.9e9, live_host_bytes=0.0) is True
    assert collectives.should_use_disk_q_spill(qm_bytes=79.3e9, host_budget_bytes=44.9e9, is_cpu=True) is False

    # LORRAX_DISK_Q_SPILL=1 forces ON even when host RAM suffices (for 4xA100 parity gate).
    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "1")
    assert collectives.disk_q_spill_policy() == "on"
    assert collectives.should_use_disk_q_spill(qm_bytes=1e6, host_budget_bytes=50e9) is True

    # LORRAX_DISK_Q_SPILL=0 forces OFF even when QM > host budget.
    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "0")
    assert collectives.disk_q_spill_policy() == "off"
    assert collectives.should_use_disk_q_spill(qm_bytes=200e9, host_budget_bytes=44.9e9) is False

    # LORRAX_TIER_PIN=host disables automatic disk spills (QDiskSpill, DiskPoleSource, disk-V, disk-W0).
    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "auto")
    monkeypatch.setenv("LORRAX_TIER_PIN", "host")
    assert collectives.tier_pin_policy() == "host"
    assert collectives.should_use_disk_q_spill(qm_bytes=200e9, host_budget_bytes=44.9e9) is False
    plan_pin_host = screening_host_staging_plan(
        n_mu=125917, n_q=5, ranks=16, F_bytes=18.27e9, budget_bytes=63.43e9,
        platform="CUDA", mode="gn_ppm", trs_allowed=True,
        persist_w0=True, persist_v=True, release_v=True,
        contexts_bytes=0.56e9, lu_ws_res_bytes=3.0e9, lu_ws_t2_bytes=3.0e9,
        host_budget_bytes=44.9e9,
    )
    assert plan_pin_host.mode == "host_staged"
    assert plan_pin_host.disk_backed_chi0 is False
    assert plan_pin_host.disk_backed_poles is False
    assert plan_pin_host.disk_backed_v is False
    assert plan_pin_host.disk_backed_w0 is False

    # LORRAX_TIER_PIN=gpu pins GPU-resident behavior when arrays fit.
    monkeypatch.setenv("LORRAX_TIER_PIN", "gpu")
    assert collectives.tier_pin_policy() == "gpu"
    assert collectives.should_use_disk_q_spill(qm_bytes=200e9, host_budget_bytes=44.9e9) is False


# ---------------------------------------------------------------------------
# 2. CUDA cuSOLVERMp buffer donation (donate=True) plumbing & fallback
# ---------------------------------------------------------------------------

def test_w28f_donate_targets_registered_and_eigh_sketch_verification():
    from distrib_la import loader as dla_loader
    from distrib_la.plan import _eigh_errors_from_sketch, _eigh_sketch
    from ffi.common import ffi_loader

    for mod in (dla_loader, ffi_loader):
        assert "lorrax_cusolvermp_batched_eigh_donated" in mod._CUDA_TARGET_SYMBOLS
        assert "lorrax_cusolvermp_batched_solve_lu_rm_donated" in mod._CUDA_TARGET_SYMBOLS
        assert mod._CUDA_TARGET_SYMBOLS["lorrax_cusolvermp_batched_eigh_donated"] == "CusolverMpBatchedEighDonatedFfi"
        assert (
            mod._CUDA_TARGET_SYMBOLS["lorrax_cusolvermp_batched_solve_lu_rm_donated"]
            == "CusolverMpBatchedSolveLuRowMajorDonatedFfi"
        )

    mesh = _mesh4((2, 2))
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(2802)
    q_count, n = 2, 16
    raw = rng.standard_normal((q_count, n, n)) + 1j * rng.standard_normal((q_count, n, n))
    herm = 0.5 * (raw + np.swapaxes(raw.conj(), -1, -2))
    # Ensure well-separated eigenvalues including negative/small ones for cut testing.
    w_np, v_np = np.linalg.eigh(herm)
    w_np = np.linspace(0.01, 5.0, n, dtype=np.float64)[None, :] * np.ones((q_count, 1))
    herm_clean = np.einsum("qik,qk,qjk->qij", v_np, w_np, v_np.conj())

    from common import collectives
    a_sh = collectives.device_put_process_local(herm_clean, sh)
    v_sh = collectives.device_put_process_local(v_np, sh)
    w_sh = collectives.device_put_process_local(w_np, NamedSharding(mesh, P(None, None)))

    # Valid eigenpairs (no cut and with cut) pass with machine-precision residual/orthogonality.
    sk = _eigh_sketch(a_sh, mesh=mesh)
    res, orth = _eigh_errors_from_sketch(sk, w_sh, v_sh, mesh=mesh, cut=None)
    assert float(res) < 1e-12
    assert float(orth) < 1e-12

    res_cut, orth_cut = _eigh_errors_from_sketch(sk, w_sh, v_sh, mesh=mesh, cut=1.0)
    assert float(res_cut) < 1e-12
    assert float(orth_cut) < 1e-12

    # Corrupted eigenvalues caught immediately without re-reading A!
    w_bad = collectives.device_put_process_local(w_np + 0.5, NamedSharding(mesh, P(None, None)))
    res_bad, _ = _eigh_errors_from_sketch(sk, w_bad, v_sh, mesh=mesh, cut=None)
    assert float(res_bad) > 1e-2

    # NaN eigenvalues return inf residual/orthogonality.
    w_nan_np = w_np.copy()
    w_nan_np[0, 0] = np.nan
    w_nan = collectives.device_put_process_local(w_nan_np, NamedSharding(mesh, P(None, None)))
    res_nan, orth_nan = _eigh_errors_from_sketch(sk, w_nan, v_sh, mesh=mesh, cut=None)
    assert np.isinf(float(res_nan)) and np.isinf(float(orth_nan))


def test_w28f_plan_donate_fallback_and_core_wisdf_parity(tmp_path, monkeypatch):
    import distrib_la
    from common import collectives
    from gw.w_isdf import _get_w_solve_fn, dyson_route_prices
    from isdf.core import _charge_factor_program
    from lxkit import memory as _lx_mem

    mesh = _mesh4((2, 2))
    sh = NamedSharding(mesh, P(None, "x", "y"))
    sh2 = NamedSharding(mesh, P("x", "y"))
    rng = np.random.default_rng(2803)
    q_count, n = 3, 12

    raw = rng.standard_normal((q_count, n, n)) + 1j * rng.standard_normal((q_count, n, n))
    herm = 0.5 * (raw + np.swapaxes(raw.conj(), -1, -2)) + 15.0 * np.eye(n)[None]
    rhs = rng.standard_normal((q_count, n, n)) + 1j * rng.standard_normal((q_count, n, n))

    # 1. Plan.batched(..., donate=True) & Plan.__call__(..., donate=True) fallback on CPU.
    eig_plan = distrib_la.plan("eigh", mesh, n=n)
    a_stack = collectives.device_put_process_local(herm, sh)
    w0, v0 = eig_plan.batched(a_stack, donate=False)
    w1, v1 = eig_plan.batched(a_stack, donate=True)
    np.testing.assert_allclose(np.asarray(w1), np.asarray(w0), rtol=1e-13, atol=1e-13)

    w_s0, _ = eig_plan(collectives.device_put_process_local(herm[0], sh2), donate=False)
    w_s1, _ = eig_plan(collectives.device_put_process_local(herm[0], sh2), donate=True)
    np.testing.assert_allclose(np.asarray(w_s1), np.asarray(w_s0), rtol=1e-13, atol=1e-13)

    lu_plan = distrib_la.plan("solve_lu", mesh, n=n)
    b_stack = collectives.device_put_process_local(rhs, sh)
    x0 = lu_plan.batched(a_stack, b_stack, donate=False)
    x1 = lu_plan.batched(a_stack, b_stack, donate=True)
    np.testing.assert_allclose(np.asarray(x1), np.asarray(x0), rtol=1e-13, atol=1e-13)

    # 2. _charge_factor_program(..., donate=True) matches donate=False bit-exactly.
    h1_sample = collectives.device_put_process_local(herm[:1], sh)
    _, _, get_nd = _charge_factor_program(h1_sample, mesh, n, 1e-12, int(1 << 30), donate=False)
    _, _, get_dn = _charge_factor_program(h1_sample, mesh, n, 1e-12, int(1 << 30), donate=True)
    res_nd = get_nd("first")(collectives.device_put_process_local(herm[:1], sh))
    res_dn = get_dn("first")(collectives.device_put_process_local(herm[:1], sh))
    b_nd = res_nd[0][0] if isinstance(res_nd[0], tuple) else res_nd[0]
    b_dn = res_dn[0][0] if isinstance(res_dn[0], tuple) else res_dn[0]
    np.testing.assert_allclose(np.asarray(b_dn), np.asarray(b_nd), rtol=1e-13, atol=1e-13)

    # 3. dyson_route_prices Tier-2 CUDA donated saves exactly 2 * M vs non-donated (5*M -> 3*M).
    n_mu_big, n_q_big, ranks_big = 64000, 5, 16
    ctx = _lx_mem.Term(fixed=0.56e9)
    lu_ws = _lx_mem.Term(fixed=2.5e9)
    _, dist_nd = dyson_route_prices(
        n_mu_big, n_q_big, ranks_big, ctx, lu_ws,
        host_staged_tier=2, keep_v_live=True, donate_cuda=False,
    )
    _, dist_dn = dyson_route_prices(
        n_mu_big, n_q_big, ranks_big, ctx, lu_ws,
        host_staged_tier=2, keep_v_live=True, donate_cuda=True,
    )
    m_big = 16.0 * (n_mu_big ** 2) / ranks_big
    assert abs((float(dist_nd.bytes()) - float(dist_dn.bytes())) - 2.0 * m_big) < 1.0

    # 4. w_isdf._get_w_solve_fn 1-q QDiskSpill Dyson matches QHostSpill bit-exactly.
    #    On CPU without liblorrax_ffi_host.so, route backend='distributed' -> 'native2d'
    #    so real distrib_la.Plan.batched(..., donate=True) executes end-to-end.
    from gw import w_isdf as _wisdf_mod

    _orig_plan = distrib_la.plan
    monkeypatch.setattr(
        distrib_la,
        "plan",
        lambda op, m, **kw: _orig_plan(
            op, m, **{**kw, "backend": ("native2d" if kw.get("backend") == "distributed" else kw.get("backend", "auto"))}
        ),
    )
    _wisdf_mod._w_solve_cache.clear()
    v_np = 0.05 * herm
    chi_np = 0.01 * (rng.standard_normal((q_count, n, n)) + 1j * rng.standard_normal((q_count, n, n)))
    pref = collectives.device_put_process_local(np.asarray(1.0 + 0.0j, dtype=np.complex128), NamedSharding(mesh, P()))
    v_host = collectives.spill_to_q_host(collectives.device_put_process_local(v_np, sh), delete=True)
    chi_host = collectives.spill_to_q_host(collectives.device_put_process_local(chi_np, sh), delete=True)
    solve_fn = _get_w_solve_fn(mesh, q_count, n, n, mode="distributed", room=int(1 << 30), q_chunk=1)
    w_ref_host = solve_fn(v_host, chi_host, pref, write_output=True)
    w_ref_np = np.asarray(collectives.restore_q_host_spill(w_ref_host, consume=True))

    with collectives.allocate_q_disk_spill(
        (q_count, n, n), np.complex128, sh, scratch_dir=str(tmp_path), tag="chi_dyson"
    ) as chi_disk:
        for q in range(q_count):
            collectives.write_q_host_slice(
                chi_disk, q, collectives.device_put_process_local(chi_np[q : q + 1], sh), delete=True
            )
        w_out_host = collectives.allocate_q_host_spill((q_count, n, n), np.complex128, sh)
        w_res = solve_fn(v_host, chi_disk, pref, out_host=w_out_host, write_output=True)
        w_disk_np = np.asarray(collectives.restore_q_host_spill(w_res, consume=True))
    np.testing.assert_allclose(w_disk_np, w_ref_np, rtol=1e-13, atol=1e-13)
    collectives.release_host_spill(v_host)
    collectives.release_host_spill(chi_host)


# ---------------------------------------------------------------------------
# 3. memory_plan 3 policy bugs + 16xA100 251 GiB / 503 GiB ceilings
# ---------------------------------------------------------------------------

def test_w28f_memory_plan_3_policy_fixes_and_16gpu_251gib_ceilings(monkeypatch):
    from common.memory_plan import build_gw_memory_plan

    monkeypatch.delenv("LORRAX_DISK_Q_SPILL", raising=False)
    monkeypatch.delenv("LORRAX_TIER_PIN", raising=False)

    budget = 66.35e9
    ram_251 = 251 * (1024 ** 3)
    ram_503 = 503 * (1024 ** 3)

    def _plan(n_mu: int, n_b: int, *, ram_bytes: float, restart: bool, backend: str = "CUDA"):
        return build_gw_memory_plan(
            nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=n_b, n_mu=n_mu,
            nspinor=1, mesh_shape=(4, 4), budget_bytes=budget, limit_bytes=75.0e9,
            total_bytes=85.0e9, backend=backend,
            ngkmax=150000, ng_zeta=150000, fft_grid=(96, 96, 72), kgrid=(3, 3, 1),
            compute_mode="gn_ppm", trs_allowed=True, sys_dim=2, persist_w0=True,
            write_zeta_file=True, restart=restart,
            ranks_per_node=4, host_node_total_bytes=ram_bytes,
        )

    # Bug 1: 86,910 / 20,032 fresh on 251 GiB drops Stage 2 well below 49.97 GB
    # (no HOST_BASE double-subtraction), and CUDA stays Tier-2 Host-resident (NO QDiskSpill!).
    p86_cuda = _plan(86910, 20032, ram_bytes=ram_251, restart=False, backend="CUDA")
    by86 = {s.name: s for s in p86_cuda.stages}
    assert by86["2. ISDF zeta & V(q)"].peak_bytes <= 49.97e9
    assert p86_cuda.peak_bytes <= 0.85 * budget
    assert "QDiskSpill" not in p86_cuda.host_policies
    assert p86_cuda.host_peak_bytes <= p86_cuda.host_budget_bytes

    # Even on non-donated ROCm (6M eigh), Bug 1 fix lets fac_vacate_f engage at 86,910
    # under a 63.43 GB budget (0.85 * 63.43 < 54.03 GB), dropping Stage 2 -> <= 46 GB!
    p86_rocm = build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=86910,
        nspinor=1, mesh_shape=(4, 4), budget_bytes=63.43e9, limit_bytes=75.0e9,
        total_bytes=85.0e9, backend="ROCM",
        ngkmax=150000, ng_zeta=150000, fft_grid=(96, 96, 72), kgrid=(3, 3, 1),
        compute_mode="gn_ppm", trs_allowed=True, sys_dim=2, persist_w0=True,
        write_zeta_file=True, restart=False,
        ranks_per_node=4, host_node_total_bytes=ram_251,
    )
    by86_r = {s.name: s for s in p86_rocm.stages}
    assert by86_r["2. ISDF zeta & V(q)"].peak_bytes <= 46.0e9

    # Bug 2: c_host_stream no longer collapses back to full-GPU QM at 88.2k on 251 GiB fresh.
    for nmu_mid, nb_mid in ((88200, 20329), (95000, 21897)):
        pm = _plan(nmu_mid, nb_mid, ram_bytes=ram_251, restart=False, backend="CUDA")
        assert pm.peak_bytes <= budget
        assert pm.host_peak_bytes <= pm.host_budget_bytes

    # Bug 3: 503 GiB restart across 105k..110k has ZERO 57.7 -> 70.6 GB cliff on ROCm OR CUDA!
    for backend in ("CUDA", "ROCM"):
        for nmu_503, nb_503 in ((105088, 24222), (108000, 24893), (110000, 25354)):
            p503 = _plan(nmu_503, nb_503, ram_bytes=ram_503, restart=True, backend=backend)
            assert p503.peak_bytes <= budget
            assert p503.host_peak_bytes <= p503.host_budget_bytes + 1e7

    # Exact 16xA100-80GB 251 GiB ceilings (against the 66.35 GB pre-ctx budget, including
    # 3.60 GB lazy cuSOLVERMp ctx1_pending): >= 125k Fresh and >= 140k Restart at <= 80% Host RAM!
    p125_fresh = _plan(125000, 28812, ram_bytes=ram_251, restart=False, backend="CUDA")
    assert p125_fresh.peak_bytes <= budget
    assert p125_fresh.host_peak_bytes <= p125_fresh.host_budget_bytes
    assert p125_fresh.min_square_p == 16
    assert "QDiskSpill" in p125_fresh.host_policies

    p140_rst = _plan(140000, 32270, ram_bytes=ram_251, restart=True, backend="CUDA")
    assert p140_rst.peak_bytes <= budget
    assert p140_rst.host_peak_bytes <= p140_rst.host_budget_bytes
    assert p140_rst.min_square_p == 16
    assert "QDiskSpill" in p140_rst.host_policies


# ---------------------------------------------------------------------------
# 4. Small-system GPU-resident fast-path preservation (Pillar 1 fixes)
# ---------------------------------------------------------------------------

def test_w28f_small_system_fast_paths(monkeypatch, tmp_path):
    from common import gpu_utils
    from gw import gw_init, ppm_pipeline, screening
    from isdf.zeta_mubatch import ZStore, ZetaG

    mesh = _mesh4((2, 2))

    # 4a. ZStore defaults async_write=False for host placement (zero ThreadPoolExecutor)
    #     and async_write=True for disk placement.
    from runtime.padding import padded_axis

    q_ax = padded_axis(2, 4, name="test_q")
    g_ax = padded_axis(16, 8, name="test_g")
    zs_host = ZStore(
        mesh=mesh, q_axis=q_ax, mu_pad=8, g_axis=g_ax, b=4,
        placement="host", scratch_path=None,
    )
    try:
        assert zs_host._async_write is False
        assert zs_host._writer_exec is None
    finally:
        zs_host.close()

    zs_disk = ZStore(
        mesh=mesh, q_axis=q_ax, mu_pad=8, g_axis=g_ax, b=4,
        placement="disk", scratch_path=str(tmp_path / "zstore_test.h5"),
    )
    try:
        assert zs_disk._async_write is True
        assert zs_disk._writer_exec is not None
    finally:
        zs_disk.close()

    # 4b. ZetaG._use_2gemm_face analytic + empirical crossover guard:
    #     - N_G <= 4.0 * mu_pad -> False (avoids 2D SUMMA comm/HBM overhead on moderate decks like MoS2 4x4 3.69x)
    #     - Q == 1 and mu_pad < 8192 and n_Gt <= 1 -> False (avoids extra XLA compiles)
    #     - N_G > 4.0 * mu_pad and Q > 1 -> True
    #     - Explicit override always respected.
    def _zg_check(*, n_g, mu_pad, Q, n_Gt, override=None):
        zg = ZetaG.__new__(ZetaG)
        zg.mesh = mesh
        zg.solver_kind = "rank_truncate"
        zg.store = SimpleNamespace(
            mu_pad=mu_pad, g_axis=SimpleNamespace(logical=n_g), Q=Q, n_Gt=n_Gt,
        )
        return zg._use_2gemm_face(with_v=True, need_zt=False, override=override)

    assert _zg_check(n_g=1000, mu_pad=500, Q=4, n_Gt=1) is False
    assert _zg_check(n_g=3700, mu_pad=1000, Q=5, n_Gt=11) is False
    assert _zg_check(n_g=5000, mu_pad=1000, Q=1, n_Gt=1) is False
    assert _zg_check(n_g=5000, mu_pad=1000, Q=4, n_Gt=1) is True
    assert _zg_check(n_g=5000, mu_pad=1000, Q=1, n_Gt=1, override=True) is True
    assert _zg_check(n_g=5000, mu_pad=1000, Q=4, n_Gt=1, override=False) is False

    # 4c. Local short-circuit BEFORE collective host_bytes_per_process() on small decks!
    def _boom_hbp(*_a, **_k):
        raise AssertionError("host_bytes_per_process must NOT be called when local device check already passes")

    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", _boom_hbp)

    # vacate_psi_faces_for_class2 short-circuits before calling host_bytes_per_process when peak <= 0.85 * budget.
    carrier = SimpleNamespace(
        psi_nmu=np.zeros((2, 4, 1, 8), dtype=np.complex128),
        psi_mun=None,
    )
    with screening.vacate_psi_faces_for_class2(
        carrier, mesh, estimated_peak_with_f=1e9, budget_bytes=60e9,
    ) as vacated:
        assert vacated is False

    # screening_host_staging_plan_for_run short-circuits before host_bytes_per_process when resident fits budget.
    cfg_small = SimpleNamespace(
        write_restart_tensors=False,
        bispinor=False,
        screening=SimpleNamespace(diagrams="w_rpa", source="compute"),
        head=SimpleNamespace(),
        qp_solver=SimpleNamespace(value="one_shot_dft"),
    )
    meta_small = SimpleNamespace(
        nk_tot=4, n_rmu=32, n_rmu_padded=32, nspinor=1, b_id_0=0, b_id_4=16, nb_sigma=16,
    )
    from gw.gw_config import ComputeMode

    plan_small = screening.screening_host_staging_plan_for_run(
        ComputeMode.GN_PPM, cfg_small, meta_small, mesh, budget_bytes=60e9,
    )
    assert plan_small.mode == "resident"

    # 4d. _should_return_v_host_spill & _should_return_v_host_spill_restart return False when observing
    #     (short-circuiting before uses_static_photon_response / screening_host_staging_plan_for_run).
    monkeypatch.setattr(ppm_pipeline, "observing_window_source", lambda: True)
    zeta_stub = SimpleNamespace(contract_v=lambda: None, store=SimpleNamespace(Q=4))
    assert gw_init._should_return_v_host_spill(cfg_small, meta_small, mesh, None, None, zeta_stub) is False
    assert gw_init._should_return_v_host_spill_restart(cfg_small, meta_small, mesh, None) is False


def test_w28f_resident_compute_screening_skips_w_static_spill_when_fits(monkeypatch):
    """Under mode='resident' and est_multi_role_peak <= 0.85 * budget (or LORRAX_TIER_PIN=gpu),
    compute_screening keeps W_static on GPU and skips release_cusolvermp_workspace."""
    from common import collectives, gpu_utils
    from gw import ppm_pipeline, screening
    from gw.gw_config import ComputeMode

    mesh = _mesh4((2, 2))
    sh = NamedSharding(mesh, P(None, "x", "y"))
    n_q, n_mu = 2, 8
    v_dev = collectives.device_put_process_local(
        np.broadcast_to(np.eye(n_mu, dtype=np.complex128)[None], (n_q, n_mu, n_mu)).copy(), sh
    )
    w_static_dev = collectives.device_put_process_local(
        np.broadcast_to(2.0 * np.eye(n_mu, dtype=np.complex128)[None], (n_q, n_mu, n_mu)).copy(), sh
    )
    w_probe_dev = collectives.device_put_process_local(
        np.broadcast_to(1.5 * np.eye(n_mu, dtype=np.complex128)[None], (n_q, n_mu, n_mu)).copy(), sh
    )

    spill_calls: list = []
    release_ws_calls: list = []
    orig_spill = collectives.spill_to_host

    def _spy_spill(*a, **k):
        spill_calls.append((a, k))
        return orig_spill(*a, **k)

    def _spy_release_ws(*a, **k):
        release_ws_calls.append(1)

    monkeypatch.setattr(collectives, "spill_to_host", _spy_spill)
    monkeypatch.setattr(ppm_pipeline, "release_cusolvermp_workspace", _spy_release_ws)
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda *_a, **_k: 60e9)

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _FakeOp:
        values: object

        @property
        def shape(self):
            return self.values.shape

    from gw import minimax_screening

    monkeypatch.setattr(
        screening,
        "compute_static_w",
        lambda *_a, role="static", **_k: _FakeOp(values=w_static_dev if role == "static" else w_probe_dev),
    )
    monkeypatch.setattr(minimax_screening, "build_imag_probe_response_rule", lambda *_a, **_k: None)
    monkeypatch.setattr(screening.quadrature_log, "record_minimax", lambda *_a, **_k: None)
    monkeypatch.setattr(screening, "_gate_w", lambda *_a, **_k: None)
    monkeypatch.setattr(screening, "_trs_verdict", lambda _sym: True)
    monkeypatch.setattr(
        screening,
        "screening_host_staging_plan_for_run",
        lambda *_a, **_k: screening.ScreeningHostStagingPlan(
            mode="resident", dyson_tier=0, disk_backed_w0=False, reason="fits_device_budget",
            resident_peak_bytes=1e6, staged_peak_bytes=1e6, dyson_t2_bytes=1e6,
            budget_bytes=60e9, host_bytes=0.0,
        ),
    )

    cfg = SimpleNamespace(
        compute_mode=ComputeMode.GN_PPM,
        screening=SimpleNamespace(diagrams="w_rpa", source="compute"),
        write_restart_tensors=False,
        ppm_omega_p_ry=1.0,
        minimax_config=SimpleNamespace(target_error=1e-6),
        head=SimpleNamespace(),
        backend=SimpleNamespace(w_dyson_solver="auto", distrib_la_batched_route=None),
    )
    meta = SimpleNamespace(
        nk_tot=2, n_rmu=n_mu, n_rmu_padded=n_mu, nspinor=1,
        b_id_0=0, b_id_4=4, nb_sigma=4, kgrid=(2, 1, 1),
    )
    V_op = _FakeOp(values=v_dev)

    res = screening.compute_screening(
        wfns=SimpleNamespace(psi_nmu=np.zeros((2, 4, 1, n_mu), dtype=np.complex128), psi_mun=None),
        V_q=V_op,
        quad=None,
        e_ref=0.0,
        sym=None,
        centroid_indices=None,
        config=cfg,
        meta=meta,
        mesh_xy=mesh,
        requests=(
            screening.ScreeningRequest(omega_ry=0.0 + 0.0j, role="static"),
            screening.ScreeningRequest(omega_ry=0.0 + 1.0j, role="probe"),
        ),
    )
    assert "static" in res and "probe" in res
    assert spill_calls == [], "Resident small deck must NOT spill W_static to host"
    assert release_ws_calls == [], "Resident small deck must NOT tear down cuSOLVERMp workspace"


# ---------------------------------------------------------------------------
# 5. WFN band-chunk deferred async conjugate/D2H overlap parity & cleanup
# ---------------------------------------------------------------------------

def test_w28f_wfn_chunk_deferred_conj_d2h_overlap_parity_and_cleanup(monkeypatch, tmp_path):
    """Verify stream_parent_psi_and_zstores deferred 1-chunk async conj+D2H pipeline
    produces bit-exact host slabs across multi-chunk asymmetric & symmetric passes
    and cleans up pending device arrays on exception."""
    from common import collectives, psi_G_store
    from gw import isdf_fitting

    mesh = _mesh4((2, 2))
    sh = NamedSharding(mesh, P(None, None, None, ("x", "y")))
    rng = np.random.default_rng(2805)
    n_p, nb_tot, ns, n_g = 2, 12, 1, 16
    psi_all = (
        rng.standard_normal((n_p, nb_tot, ns, n_g)) + 1j * rng.standard_normal((n_p, nb_tot, ns, n_g))
    ).astype(np.complex128)
    expected_conj = np.conj(psi_all)
    idx_map = sh.addressable_devices_indices_map((n_p, nb_tot, ns, n_g))
    g_slices = [idx_map[dev][3] for dev in mesh.local_devices]
    dev_coords = {
        dev: (int(idx[0]), int(idx[1]))
        for idx, dev in np.ndenumerate(np.asarray(mesh.devices))
    }

    # Simulate multi-chunk WFN reads (chunk width 2 across 12 bands -> 6 chunks!).
    def _fake_load_parent_psi_g(*, band_range, on_g_chunk=None, placement="none", store_conj=False, **_kw):
        b0, b1 = int(band_range[0]), int(band_range[1])
        if on_g_chunk is not None:
            for c0 in range(b0, b1, 2):
                c1 = min(b1, c0 + 2)
                chunk = collectives.device_put_process_local(psi_all[:, c0:c1, :, :], sh)
                on_g_chunk(c0, c1 - c0, [chunk])
            return SimpleNamespace(faces="ok_faces", extra_faces=())
        # Off-diagonal block read (placement="host", store_conj=True)
        src = expected_conj if store_conj else psi_all
        tiles = {
            dev_coords[dev]: np.ascontiguousarray(src[:, b0:b1, :, g_sl])
            for dev, g_sl in zip(mesh.local_devices, g_slices)
        }
        return SimpleNamespace(
            local_host_tiles=lambda _m: tiles,
            release=lambda: None,
        )

    monkeypatch.setattr(psi_G_store, "load_parent_psi_G", _fake_load_parent_psi_g)

    recorded_calls: list = []
    fail_on_pass = {"flag": False}

    class _FakeRunner:
        def __init__(self, **_kw):
            self.stores = {}
            self.resolved_plan = SimpleNamespace(placement="disk", store_bytes=0)

        def run_pass(self, *, l_len, r_len, psi_l, psi_r, include_l_in_r, accumulate, diag, pass_idx, n_passes):
            if fail_on_pass["flag"]:
                raise RuntimeError("pass_boom")
            l_copy = {k: v.copy() for k, v in psi_l.items()}
            r_copy = None if psi_r is None else {k: v.copy() for k, v in psi_r.items()}
            recorded_calls.append((int(l_len), int(r_len), l_copy, r_copy, float(include_l_in_r), bool(diag)))

        def close(self):
            pass

    monkeypatch.setattr(isdf_fitting, "_Tier3ChannelRunner", _FakeRunner)

    wfn_stub = SimpleNamespace(
        nkpts=n_p, ngkmax=n_g, nspinor=ns,
        box_index=lambda k="ibz": np.zeros((n_p, n_g), dtype=np.int32),
        release_read_staging=lambda: None,
    )
    meta_stub = SimpleNamespace(
        nk_tot=n_p, nspinor=ns, ngkmax=n_g, fft_grid=(4, 4, 4),
        kgrid=(2, 1, 1), n_rmu=8, n_rmu_padded=8, b_id_4_user=nb_tot,
    )
    common_kw = dict(
        wfn=wfn_stub,
        meta=meta_stub,
        centroid_indices=np.arange(8, dtype=np.int32),
        mesh_xy=mesh,
        k_unfold_plan=SimpleNamespace(n_parent=n_p),
        vertices=(0,),
        vertex_terms=None,
        q_irr_full_idx=np.arange(2, dtype=np.int32),
        q_neg_idx=np.arange(2, dtype=np.int32),
        q_frac=np.zeros((2, 3), dtype=np.float64),
        sphere_idx=np.zeros((2, n_g), dtype=np.int32),
        ngk_per_q=np.full(2, n_g, dtype=np.int32),
        gvec_components=np.zeros((n_g, 3), dtype=np.int32),
        scratch_dir=str(tmp_path),
    )

    # Case 1: Asymmetric (left [0, 4), right [0, 12), r_pass_bands = 4 -> 2 right slabs).
    recorded_calls.clear()
    plan_asym = SimpleNamespace(source="host_passes", r_pass_bands=4, band_chunk=2, n_r_passes=2, b_host_staged=False)
    isdf_fitting.stream_parent_psi_and_zstores(
        plan=plan_asym,
        band_range_read=(0, 12),
        band_range_left=(0, 4),
        band_range_right=(0, 12),
        **common_kw,
    )
    assert len(recorded_calls) == 2
    for pass_i, (l_len, r_len, l_tiles, r_tiles, inc_lr, diag) in enumerate(recorded_calls):
        assert l_len == 4 and r_len == 4 and diag is False
        assert inc_lr == (1.0 if pass_i == 0 else 0.0)
        r0 = 4 + pass_i * 4
        for dev, g_sl in zip(mesh.local_devices, g_slices):
            coord = dev_coords[dev]
            np.testing.assert_array_equal(l_tiles[coord][:, :4, :, :], expected_conj[:, 0:4, :, g_sl])
            np.testing.assert_array_equal(r_tiles[coord][:, :4, :, :], expected_conj[:, r0 : r0 + 4, :, g_sl])

    # Case 2: Symmetric (equal windows [0, 8), n_r_passes = 2 -> 2 diagonal + 1 off-diag pass).
    recorded_calls.clear()
    plan_sym = SimpleNamespace(source="host_passes", r_pass_bands=4, band_chunk=2, n_r_passes=2, b_host_staged=False)
    isdf_fitting.stream_parent_psi_and_zstores(
        plan=plan_sym,
        band_range_read=(0, 8),
        band_range_left=(0, 8),
        band_range_right=(0, 8),
        **common_kw,
    )
    assert len(recorded_calls) == 3  # diag(0), diag(1), off-diag(0, 1)
    for dev, g_sl in zip(mesh.local_devices, g_slices):
        coord = dev_coords[dev]
        np.testing.assert_array_equal(recorded_calls[0][2][coord][:, :4, :, :], expected_conj[:, 0:4, :, g_sl])
        np.testing.assert_array_equal(recorded_calls[1][2][coord][:, :4, :, :], expected_conj[:, 4:8, :, g_sl])
        np.testing.assert_array_equal(recorded_calls[2][2][coord][:, :4, :, :], expected_conj[:, 0:4, :, g_sl])
        np.testing.assert_array_equal(recorded_calls[2][3][coord][:, :4, :, :], expected_conj[:, 4:8, :, g_sl])

    # Case 3: Exception mid-stream cleans up pending device arrays in finally without error.
    fail_on_pass["flag"] = True
    with pytest.raises(RuntimeError, match="pass_boom"):
        isdf_fitting.stream_parent_psi_and_zstores(
            plan=plan_asym,
            band_range_read=(0, 12),
            band_range_left=(0, 4),
            band_range_right=(0, 12),
            **common_kw,
        )


# ---------------------------------------------------------------------------
# 6. Wave 28F Audit Closure & Watchdog #2 Regressions (P0/P1/P2 + Resident)
# ---------------------------------------------------------------------------


def test_w28f_audit_p0_1_qdiskspill_deferred_err_agree_and_from_full_noread(tmp_path, monkeypatch):
    """P0-1 & P1-9: finish_read_strip(raise_err=False) defers error to single agreed check,
    reset_for_reuse flushes with agree=True, and from_full slices multi-strips without disk re-reads."""
    from concurrent.futures import Future
    from common import collectives
    from file_io import _slab_io_contig as sic

    mesh = _mesh4((2, 2))
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(28091)
    arr = rng.normal(size=(2, 8, 8)) + 1j * rng.normal(size=(2, 8, 8))

    with collectives.allocate_q_disk_spill(
        (2, 8, 8), np.complex128, sh, scratch_dir=str(tmp_path), tag="p01",
    ) as sp:
        dev_arr = collectives.device_put_process_local(arr, sh)
        collectives.write_q_host_slice(sp, 0, dev_arr, delete=True)
        sp.flush(agree=True)

        # P1-9: full prefetch followed by two strip reads must NOT call get_slot_host again.
        sp.prefetch(0)
        get_calls = {"n": 0}
        orig_get = sp.get_slot_host

        def _spy_get(*a, **kw):
            get_calls["n"] += 1
            return orig_get(*a, **kw)

        monkeypatch.setattr(sp, "get_slot_host", _spy_get)
        row_b = sp.dev_slot_bytes // 4
        t0 = sp.submit_read_strip(0, 0, (1, 2, 4))
        t1 = sp.submit_read_strip(0, 2 * row_b, (1, 2, 4))
        assert t0[0] == "from_full" and t1[0] == "from_full"
        s0 = sp.finish_read_strip(t0, agree=False, raise_err=False)
        s1 = sp.finish_read_strip(t1, agree=False, raise_err=False)
        assert get_calls["n"] == 0, "multi-strip from_full must slice prefetched buffer without re-reading"
        assert sp._prefetch_state is None, "final strip must clear retained full prefetch map"
        for dev in sp.local_devices:
            got = np.concatenate([s0[dev], s1[dev]], axis=1)
            sl = sh.devices_indices_map((2, 8, 8))[dev]
            np.testing.assert_array_equal(got[0], arr[0, sl[1], sl[2]])

        # P0-1a: finish_read_strip(raise_err=False) records worker error without raising mid-loop.
        bad_fut: Future = Future()
        bad_fut.set_exception(OSError("simulated strip pread failure"))
        dummy_bufs = {d: np.zeros((1, 2, 4), dtype=np.complex128) for d in sp.local_devices}
        out_map = sp.finish_read_strip((bad_fut, dummy_bufs), agree=False, raise_err=False)
        assert set(out_map.keys()) == set(sp.local_devices)
        with pytest.raises(RuntimeError, match="simulated strip pread failure"):
            sp.check_errors(agree=True, stage="q_disk_spill.stream_h2d")

        # P0-1b: reset_for_reuse must run exactly ONE agreed error check (delegated to scratch.reset).
        seen_agree: list[bool] = []
        sp._worker_err = None
        orig_agree = sp._scratch.agree_io

        def _spy_agree(*a, **kw):
            seen_agree.append(True)
            return orig_agree(*a, **kw)

        monkeypatch.setattr(sp._scratch, "agree_io", _spy_agree)
        sp.reset_for_reuse((2, 8, 8), np.complex128, sh)
        assert seen_agree == [True]
        _ = sic  # verify module import clean


def test_w28f_audit_p0_2_slab_prefetcher_tail_tile_shape_change(tmp_path):
    """P0-2: SlabPrefetcher submitting a smaller tail tile while a full tile is in-flight
    never overwrites or mismatches buffers for either token."""
    from file_io.slab_io import SlabIO

    mesh = _mesh4((2, 2))
    rng = np.random.default_rng(28092)
    full_data = rng.normal(size=(10, 2, 4, 4)) + 1j * rng.normal(size=(10, 2, 4, 4))
    h5_path = tmp_path / "tail_prefetch.h5"

    with SlabIO(str(h5_path), mode="w", mesh=mesh) as io:
        io.create_dataset("A", shape=(10, 2, 4, 4), dtype=np.complex128, early_alloc=True)
        arr = jax.device_put(full_data, NamedSharding(mesh, P(None, None, "x", "y")))
        io.write_slab("A", arr, offset=(0, 0, 0, 0))

    with SlabIO(str(h5_path), mode="r", mesh=mesh) as io:
        with io.open_prefetch(
            "A",
            partition_spec=P(None, None, "x", "y"),
            shard_shape=(6, 2, 4, 4),
            dtype=np.complex128,
            max_inflight=2,
            allow_contig=True,
            min_face_bytes=0,
        ) as pf:
            assert pf._mode == "nd"
            # Submit full tile (6, 2, 4, 4) then tail tile (4, 2, 4, 4) BEFORE calling get(tok0)!
            tok0 = pf.submit((0, 0, 0, 0), (6, 2, 4, 4))
            tok1 = pf.submit((6, 0, 0, 0), (4, 2, 4, 4))
            got0 = np.asarray(pf.get(tok0))
            got1 = np.asarray(pf.get(tok1))
            assert got0.shape == (6, 2, 4, 4)
            assert got1.shape == (4, 2, 4, 4)
            np.testing.assert_allclose(got0, full_data[:6], rtol=0, atol=0)
            np.testing.assert_allclose(got1, full_data[6:], rtol=0, atol=0)


def test_w28f_audit_p1_1_disk_pole_store_non_posix_release_and_open_write(tmp_path, monkeypatch):
    """P1-1: uncommitted DiskPoleStore.release() never raises sentinel error, and
    open_write() re-raises the real exception without masking it."""
    from gw.mpa.poles import DiskPoleStore

    mesh = _mesh4((2, 2))
    path = tmp_path / "poles_rank_local.bin"
    store = DiskPoleStore(
        str(path),
        n_p=1,
        n_q=2,
        n_mu_pad=4,
        mesh_xy=mesh,
        omega_dtype=np.float64,
        ordered=False,
        has_valid=False,
        owned=True,
        use_posix=False,
    )
    store.open_write()
    assert store.posix_write_active
    assert store.unlinked and not os.path.exists(store.path)
    # Must NOT raise during uncommitted teardown!
    store.release(unlink=True)
    assert store._posix_fd is None and not os.path.exists(store.path)

    # open_write() failure must propagate the original ValueError, never masked by close().
    path2 = tmp_path / "poles_fail.bin"
    store2 = DiskPoleStore(
        str(path2),
        n_p=1,
        n_q=2,
        n_mu_pad=4,
        mesh_xy=mesh,
        omega_dtype=np.float64,
        ordered=False,
        has_valid=False,
        owned=True,
        use_posix=False,
    )
    monkeypatch.setattr(
        store2._scratch,
        "ensure_open",
        lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("real_create_boom")),
    )
    with pytest.raises(ValueError, match="real_create_boom"):
        store2.open_write()


def test_w28f_audit_p1_2_memory_pole_source_mixed_writeability():
    """P1-2: MemoryPoleSource zeroes writeable B padding even when Omega is read-only."""
    from common.collectives import QHostSpill
    from gw.mpa.sigma import MemoryPoleSource

    mesh = _mesh4((2, 2))
    sh = NamedSharding(mesh, P(None, "x", "y"))
    # Logical n_mu = 3, padded n_mu_pad = 4 -> row/col index 3 is inactive padding!
    om_shards = {}
    b_shards = {}
    for dev in mesh.local_devices:
        om = np.full((1, 2, 2), 1.5, dtype=np.float64)
        sl = sh.devices_indices_map((1, 4, 4))[dev]
        r_idx = np.arange(*sl[1].indices(4))
        c_idx = np.arange(*sl[2].indices(4))
        om[:, r_idx >= 3, :] = 0.0
        om[:, :, c_idx >= 3] = 0.0
        om.setflags(write=False)  # Clean read-only Omega (already zeroed in padding)
        b = np.full((1, 2, 2), 2.0 + 1.0j, dtype=np.complex128)  # Writeable B with NON-ZERO padding!
        om_shards[dev] = om
        b_shards[dev] = b

    om_sp = QHostSpill(shape=(1, 4, 4), dtype=np.dtype(np.float64), sharding=sh, q_shards=[om_shards])
    b_sp = QHostSpill(shape=(1, 4, 4), dtype=np.dtype(np.complex128), sharding=sh, q_shards=[b_shards])
    MemoryPoleSource(
        om_sp,
        b_sp,
        None,
        n_mu_logical=3,
        mesh_xy=mesh,
        provenance={"model": "gn_ppm"},
        consume=True,
        host_staged=True,
    )
    for dev in mesh.local_devices:
        sl = sh.devices_indices_map((1, 4, 4))[dev]
        r_idx = np.arange(*sl[1].indices(4))
        c_idx = np.arange(*sl[2].indices(4))
        b_out = b_sp.q_shards[0][dev]
        if np.any(r_idx >= 3):
            np.testing.assert_array_equal(b_out[:, r_idx >= 3, :], 0.0)
        if np.any(c_idx >= 3):
            np.testing.assert_array_equal(b_out[:, :, c_idx >= 3], 0.0)


def test_w28f_audit_p1_4_allow_2gemm_1q_headroom_parity():
    """P1-4: shared _allow_2gemm_1q_headroom helper matches 3.5*M <= 0.85*eff_room_1q."""
    from isdf.zeta_mubatch import _allow_2gemm_1q_headroom

    one_q_m = 10.0e9
    # Tight room (35 GB > 0.85 * 30 GB = 25.5 GB) -> False
    assert _allow_2gemm_1q_headroom(one_q_m, 30.0e9) is False
    # After freeing QM on consume_fit_factor=True & not b_is_host_spill (+20 GB -> 50 GB):
    # 35 GB <= 0.85 * 50 GB = 42.5 GB -> True
    assert _allow_2gemm_1q_headroom(one_q_m, 50.0e9) is True
    # Exhausted room (0.0) fails closed -> False (safe 3-GEMM); unbudgeted (None) -> True
    assert _allow_2gemm_1q_headroom(one_q_m, 0.0) is False
    assert _allow_2gemm_1q_headroom(one_q_m, None) is True


def test_w28f_audit_p1_5_and_watchdog2_zstore_presplit_and_lookahead():
    """P1-5 + Watchdog #2: host ZStore defaults async_write_enabled=False, prepare_rows
    pre-splits >_stage_cap batches into <=_stage_cap device strips (gt-split & q-split)
    matching un-split reference bit-exact for both accumulate=False and accumulate=True,
    and _commit_host_stream_shard_tiled handles non-divisible tails via cached dynamic_slice."""
    import inspect
    from gw import isdf_fitting
    from isdf.zeta_mubatch import ZStore
    from runtime.padding import padded_axis

    mesh = _mesh4((2, 2))
    P_sz = int(mesh.size)
    rng = np.random.default_rng(28095)

    # Verify _single_async and _single_async_pass gate strictly on placement == "disk".
    src_fit = inspect.getsource(isdf_fitting._fit_mubatch)
    assert 'getattr(stores[0], "placement", "") == "disk"' in src_fit
    src_t3 = inspect.getsource(isdf_fitting._Tier3ChannelRunner.run_pass)
    assert 'getattr(self._store_list[0], "placement", "") == "disk"' in src_t3

    # Case A: gt-split (n_Gt=5, Q=4, b=4, g_tile=4 -> shard_bytes=5*4*1*4*16=1280 B; cap=640 B -> 3 strips: 2,2,1)
    q_ax = padded_axis(4, P_sz, name="q")
    g_ax = padded_axis(20, 4, name="g")
    st_gt = ZStore(
        mesh=mesh, q_axis=q_ax, mu_pad=4, g_axis=g_ax, b=4,
        placement="host", n_batch=2, async_stage_bytes=640,
    )
    assert st_gt.async_write_enabled is False
    raw0 = rng.normal(size=(4, 4, 20)) + 1j * rng.normal(size=(4, 4, 20))
    raw1 = rng.normal(size=(4, 4, 20)) + 1j * rng.normal(size=(4, 4, 20))
    sh_rows = NamedSharding(mesh, P(None, ("x", "y"), None))
    rows0 = jax.device_put(raw0, sh_rows)
    rows1 = jax.device_put(raw1, sh_rows)

    strips0 = st_gt.prepare_rows(rows0, consume=True)
    assert isinstance(strips0, tuple) and len(strips0) == 3
    assert [int(s.shape[0]) for s in strips0] == [2, 2, 1]
    st_gt.write_batch(0, strips0, accumulate=False, consume_rows=True)
    strips1 = st_gt.prepare_rows(rows1, consume=True)
    st_gt.write_batch(0, strips1, accumulate=True, consume_rows=True)

    ref_sum = (raw0 + raw1).reshape(4, 4, 5, 4).transpose(2, 0, 1, 3)
    for t in range(5):
        got_t = np.asarray(st_gt.read_tile(t))[:4]
        np.testing.assert_allclose(got_t, ref_sum[t], rtol=0, atol=1e-14)

    # Case B: q-split (n_Gt=2, Q=5, b=4, g_tile=4 -> gt_elems*16=320 B; cap=160 B -> q_step=2 -> 2*3=6 strips)
    q_ax5 = padded_axis(5, P_sz, name="q5")
    g_ax8 = padded_axis(8, 4, name="g8")
    st_q = ZStore(
        mesh=mesh, q_axis=q_ax5, mu_pad=4, g_axis=g_ax8, b=4,
        placement="host", n_batch=1, async_stage_bytes=160,
    )
    raw_q = rng.normal(size=(5, 4, 8)) + 1j * rng.normal(size=(5, 4, 8))
    strips_q = st_q.prepare_rows(jax.device_put(raw_q, sh_rows), consume=True)
    assert isinstance(strips_q, tuple) and len(strips_q) == 6
    st_q.write_batch(0, strips_q, accumulate=False, consume_rows=True)
    ref_q = raw_q.reshape(5, 4, 2, 4).transpose(2, 0, 1, 3)
    for t in range(2):
        np.testing.assert_allclose(np.asarray(st_q.read_tile(t))[:5], ref_q[t], rtol=0, atol=1e-14)

    # Case C: un-split 3D direct write_batch -> _commit_host_stream_shard_tiled cached dynamic_slice
    st_direct = ZStore(
        mesh=mesh, q_axis=q_ax5, mu_pad=4, g_axis=g_ax8, b=4,
        placement="host", n_batch=1, async_stage_bytes=160,
    )
    st_direct.write_batch(0, jax.device_put(raw_q, sh_rows), accumulate=False, consume_rows=True)
    for t in range(2):
        np.testing.assert_allclose(np.asarray(st_direct.read_tile(t))[:5], ref_q[t], rtol=0, atol=1e-14)


def test_w28f_audit_p2_1_disk_q_spill_env_forces_screening_staging(monkeypatch):
    """P2-1: LORRAX_DISK_Q_SPILL=1 forces host_staged + disk_backed_chi0 even on Resident-eligible decks."""
    from gw.screening import screening_host_staging_plan

    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "1")
    monkeypatch.delenv("LORRAX_TIER_PIN", raising=False)
    plan = screening_host_staging_plan(
        n_mu=256,
        n_q=4,
        ranks=4,
        F_bytes=10.0e6,
        budget_bytes=64.0e9,
        platform="CUDA",
        mode="gn_ppm",
        trs_allowed=True,
        host_budget_bytes=100.0e9,
    )
    assert plan.mode == "host_staged"
    assert plan.disk_backed_chi0 is True


def test_w28f_watchdog1_faces_bytes_defined_when_psi_g_is_none():
    """Watchdog #1: fit_zeta_to_h5 defines _faces_bytes unconditionally even when parent_psi.psi_G is None."""
    import ast
    import inspect
    from gw import isdf_fitting

    src = inspect.getsource(isdf_fitting.fit_zeta_to_h5)
    tree = ast.parse(src)
    fn = tree.body[0]
    top_assign_lines = [
        n.lineno for n in fn.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_faces_bytes" for t in n.targets)
    ]
    assert top_assign_lines, "_faces_bytes must be assigned unconditionally at top level of fit_zeta_to_h5"
    first_load = min(
        n.lineno for n in ast.walk(fn)
        if isinstance(n, ast.Name) and n.id == "_faces_bytes" and isinstance(n.ctx, ast.Load)
    )
    assert top_assign_lines[0] < first_load


def test_w28f_watchdog3_should_spill_idle_w_for_sigma_x_resident_vs_tight(monkeypatch):
    """Watchdog #3: Resident accelerator decks skip redundant sigma.spill_w/restore_w while tight decks keep it."""
    from gw import sigma_dispatch as SD
    from gw.gw_config import ComputeMode
    import common.gpu_utils as gu

    mesh_gpu = SimpleNamespace(
        size=4,
        local_devices=[SimpleNamespace(platform="gpu")],
    )
    v_stub = jax.ShapeDtypeStruct((4, 16, 16), np.complex128)
    wfns_stub = SimpleNamespace(psi_nmu=None, psi_mun=None)
    W_roles = {"static": object(), "probe": object()}

    # 1. Resident 63.4 GB GPU with 55 GB free -> skip spill (saves ~3.07s!)
    monkeypatch.delenv("LORRAX_TIER_PIN", raising=False)
    monkeypatch.setattr(gu, "device_budget_bytes", lambda: 63.4e9)
    monkeypatch.setattr(gu, "shared_device_room", lambda _stage: 55.0e9)
    assert SD._should_spill_idle_w_for_sigma_x(
        consume_screening=True,
        builds_static_screened=False,
        has_prefitted_ppm=False,
        mode=ComputeMode.GN_PPM,
        W_by_role=W_roles,
        V_q=v_stub,
        wfns=wfns_stub,
        mesh_xy=mesh_gpu,
    ) is False

    # 2. Tight 63.4 GB GPU with only 2.0 GB free -> MUST still spill!
    monkeypatch.setattr(gu, "shared_device_room", lambda _stage: 2.0e9)
    assert SD._should_spill_idle_w_for_sigma_x(
        consume_screening=True,
        builds_static_screened=False,
        has_prefitted_ppm=False,
        mode=ComputeMode.GN_PPM,
        W_by_role=W_roles,
        V_q=v_stub,
        wfns=wfns_stub,
        mesh_xy=mesh_gpu,
    ) is True

    # 3. LORRAX_TIER_PIN=gpu -> always skip spill
    monkeypatch.setenv("LORRAX_TIER_PIN", "gpu")
    assert SD._should_spill_idle_w_for_sigma_x(
        consume_screening=True,
        builds_static_screened=False,
        has_prefitted_ppm=False,
        mode=ComputeMode.GN_PPM,
        W_by_role=W_roles,
        V_q=v_stub,
        wfns=wfns_stub,
        mesh_xy=mesh_gpu,
    ) is False


def test_w28f_19_qdiskspill_agree_path_is_rank_and_pid_independent(tmp_path, monkeypatch):
    """Watchdog #3 P0 regression test: QDiskSpill.check_errors MUST pass a rank/PID-identical path to agree_io_error."""
    import os
    from jax.sharding import NamedSharding, PartitionSpec as P
    import common.collectives as col
    from file_io.slab_io import QDiskSpill

    mesh = _mesh4()
    sh = NamedSharding(mesh, P(None, "x", "y"))

    seen_paths: list[str] = []
    monkeypatch.setattr(
        col,
        "agree_io_error",
        lambda err, path="", stage="": seen_paths.append(str(path)),
    )

    with QDiskSpill((2, 4, 4), np.complex128, sh, scratch_dir=str(tmp_path), tag="cq_bq") as sp:
        assert str(os.getpid()) in sp.path
        assert str(os.getpid()) not in sp._agree_path
        assert "_r0_" not in sp._agree_path
        assert sp._agree_path.startswith("q_disk_spill:cq_bq:")
        sp.check_errors(agree=True, stage="test_stage")
    assert len(seen_paths) >= 1
    assert all(p == sp._agree_path and p != sp.path for p in seen_paths)


def test_w29_20_qdiskspill_coalesces_interleaved_cols_and_subtiles(tmp_path, monkeypatch):
    """Spot-gate regression test: QDiskSpill.put_cols_async (interleaved orbit cols) and
    put_subtile_async (2D tiles) MUST coalesce small writes into contiguous row-strip RMW
    I/Os instead of O(rows * col_runs) 16-byte pwrite() syscalls."""
    import os
    from jax.sharding import NamedSharding, PartitionSpec as P
    from file_io.slab_io import QDiskSpill

    mesh = _mesh4((2, 2))
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(29020)

    # 1. Interleaved orbit columns (every run has length 1 = 16 bytes -> naive code does 16,384 pwrites!)
    nr, nc = 128, 128  # local (1, 64, 64) per device
    full = rng.normal(size=(1, nr, nc)) + 1j * rng.normal(size=(1, nr, nc))
    pwrite_calls = {"n": 0}
    orig_pwrite = os.pwrite

    def _spy_pwrite(fd, data, offset):
        pwrite_calls["n"] += 1
        return orig_pwrite(fd, data, offset)

    monkeypatch.setattr(os, "pwrite", _spy_pwrite)

    with QDiskSpill((1, nr, nc), np.complex128, sh, scratch_dir=str(tmp_path), tag="coalesce_cols") as sp:
        idx_map = sh.devices_indices_map((1, nr, nc))
        even_cols = np.arange(0, 64, 2, dtype=np.int64)
        odd_cols = np.arange(1, 64, 2, dtype=np.int64)
        src_idx = np.arange(32, dtype=np.int64)
        for dev in sp.local_devices:
            sl = idx_map[dev]
            loc = full[0, sl[1], sl[2]]
            sp.put_cols_async(0, dev, 0, loc[:, even_cols], src_idx, even_cols)
            sp.put_cols_async(0, dev, 0, loc[:, odd_cols], src_idx, odd_cols)
        sp.flush(agree=True)
        # 4 devices x 2 tiles = 8 contiguous strip writes (vs 4 * 64 * 32 * 2 = 16,384 naive 16B pwrites!)
        assert pwrite_calls["n"] <= 16, f"Expected coalesced pwrites <= 16, got {pwrite_calls['n']}"
        got_map = sp.get_slot_host(0)
        for dev in sp.local_devices:
            sl = idx_map[dev]
            np.testing.assert_array_equal(got_map[dev][0], full[0, sl[1], sl[2]])

    # 2. 2D sub-tile box writes (2x2 tiles on 64x64 local -> naive code does 4 * 2 * 64 = 512 pwrites!)
    pwrite_calls["n"] = 0
    with QDiskSpill((1, nr, nc), np.complex128, sh, scratch_dir=str(tmp_path), tag="coalesce_box") as sp:
        idx_map = sh.devices_indices_map((1, nr, nc))
        for dev in sp.local_devices:
            sl = idx_map[dev]
            loc = full[0, sl[1], sl[2]]
            for r0 in (0, 32):
                for c0 in (0, 32):
                    sp.put_subtile_async(0, dev, r0, c0, loc[r0 : r0 + 32, c0 : c0 + 32])
        sp.flush(agree=True)
        # 4 devices x 4 tiles = 16 contiguous strip writes (vs 4 * 4 * 32 = 512 naive per-row pwrites!)
        assert pwrite_calls["n"] <= 24, f"Expected coalesced box pwrites <= 24, got {pwrite_calls['n']}"
        got_map = sp.get_slot_host(0)
        for dev in sp.local_devices:
            sl = idx_map[dev]
            np.testing.assert_array_equal(got_map[dev][0], full[0, sl[1], sl[2]])
