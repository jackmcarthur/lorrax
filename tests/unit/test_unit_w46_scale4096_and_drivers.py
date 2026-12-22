"""Wave 46-D unit tests: 4,096-GPU memory/collectives/WFN scaling & cross-driver hot paths."""
from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. P0-1: Sublinear 4,096-GPU memory reservation & _peer_outside_bytes
# ---------------------------------------------------------------------------


def _fake_leg(
    *,
    outside_allowance: float = 4.92e9,
    distributed_context: tuple[float, str] = (0.0, "ELPA ROCm arena"),
    second_context: tuple[float, str] = (0.0, ""),
    xla_peer_bytes: float = 3.0 * (1 << 20),
    provider_peer_bytes: float = 5.0 * (1 << 20),
) -> SimpleNamespace:
    return SimpleNamespace(
        accelerator=True,
        outside_allowance=outside_allowance,
        distributed_context=distributed_context,
        second_context=second_context,
        xla_peer_bytes=xla_peer_bytes,
        provider_peer_bytes=provider_peer_bytes,
    )


def test_memory_peer_outside_bytes_sublinear_4096():
    from lxkit import memory as lx_mem

    rocm_leg = _fake_leg(
        outside_allowance=4.92e9,
        distributed_context=(0.0, "ELPA ROCm arena"),
    )
    a100_40_leg = _fake_leg(
        outside_allowance=5.0e9,
        distributed_context=(2.2e9, "cuSOLVERMp context"),
    )

    # P=4 baseline is strictly unchanged (0 incremental peer bytes).
    assert lx_mem._peer_outside_bytes(rocm_leg, "local", ranks=4) == 0.0
    assert lx_mem._peer_outside_bytes(rocm_leg, "distributed", ranks=4) == 0.0
    assert lx_mem._peer_outside_bytes(a100_40_leg, "distributed", ranks=4) == 0.0

    # Monotonic sublinear growth across P = 4, 16, 256, 1024, 4096.
    vals = [
        lx_mem._peer_outside_bytes(rocm_leg, "distributed", ranks=p)
        for p in (4, 16, 256, 1024, 4096)
    ]
    for a, b in zip(vals, vals[1:]):
        assert b > a

    # P=16 has a realistic small increment (< 100 MB total).
    assert 30e6 <= vals[1] <= 100e6
    # P=1024 and P=4096 stay far below the old O(P) 35.4 GB blow-up.
    assert vals[3] < 1.0e9
    assert vals[4] < 1.5e9

    # MI250X 68.7 GB GCD at P=4096: pool_reservation recovers > 60 GB and
    # effective budget (0.814 * pool_reservation) is >= 48 GB (vs old 27.98 GB!).
    mi250x_total = 68.7e9
    pool_4096 = lx_mem.pool_reservation(mi250x_total, rocm_leg, ranks=4096)
    assert pool_4096 > 60.0e9
    assert 0.814 * pool_4096 >= 48.0e9
    assert lx_mem._outside(rocm_leg, "distributed", ranks=4096) < 7.0e9

    # 40 GB A100 at P=4096 stays strictly positive with healthy headroom.
    a100_total = 40.0e9
    out_a100 = lx_mem._outside(a100_40_leg, "distributed", ranks=4096)
    assert out_a100 < 9.0e9
    assert (a100_total - out_a100) > 25.0e9
    pool_a100 = lx_mem.pool_reservation(a100_total, a100_40_leg, ranks=4096)
    assert pool_a100 > 30.0e9


def test_memory_contexts_rocm_zero_distributed_context(monkeypatch):
    from lxkit import memory as lx_mem

    rocm_leg = _fake_leg(
        outside_allowance=4.92e9,
        distributed_context=(0.0, ""),
    )
    monkeypatch.setattr(lx_mem, "_leg", lambda: rocm_leg)
    monkeypatch.setattr(lx_mem, "_detect_process_count", lambda *a, **kw: 4096)
    monkeypatch.setitem(lx_mem._RUN, "first_withheld", False)
    monkeypatch.setitem(lx_mem._RUN, "distributed_context_open", False)
    monkeypatch.setitem(lx_mem._RUN, "second_context", 0.0)

    term = lx_mem.contexts(layouts=1)
    # Only the 2*sqrt(4096)-4 = 124 row/col subcomm peers (~650 MB), NEVER 22 GB!
    assert 500e6 < term.fixed < 800e6
    assert term.source


# ---------------------------------------------------------------------------
# 2. P0-3: Compact agree_io_error, host MPI fast paths, KV cleanup, WFN scale
# ---------------------------------------------------------------------------


def test_agree_io_error_compact_healthy_receipt_and_mpi_fast_path(monkeypatch):
    from common import collectives as col

    ok_receipt = col._io_error_receipt(None)
    assert ok_receipt.dtype == np.uint8
    assert ok_receipt.nbytes == 1
    assert bytes(ok_receipt) == b"1"

    err_receipt = col._io_error_receipt(OSError("disk full"))
    assert err_receipt.dtype == np.uint8
    assert err_receipt.nbytes < 256

    # Without MPI initialized, _host_mpi_comm returns None safely.
    monkeypatch.setattr(col, "_host_mpi_comm", lambda world, rank=None: None)
    kv_calls = []

    def _fake_reduce(data, *, path, stage, reduce, allow_variable_sizes=False):
        kv_calls.append((bytes(data), allow_variable_sizes))
        return reduce([data, data])

    monkeypatch.setattr(col, "process_count", lambda: 4)
    monkeypatch.setattr(col, "_reduce_io_control", _fake_reduce)
    col.agree_io_error(None, path="/tmp/x.h5", stage="write")
    assert kv_calls == [(b"1", True)]

    # With live host MPI: healthy call takes 1-int MPI_Allreduce(LAND) with ZERO KV calls.
    kv_calls.clear()
    mpi_ops = []

    class _FakeComm:
        def Allreduce(self, sendbuf, recvbuf, op=None):
            mpi_ops.append(int(sendbuf[0]))
            recvbuf[0] = sendbuf[0]

    fake_mpi = ModuleType("mpi4py.MPI")
    fake_mpi.LAND = "LAND"
    fake_mpi4py = ModuleType("mpi4py")
    fake_mpi4py.MPI = fake_mpi
    monkeypatch.setitem(sys.modules, "mpi4py", fake_mpi4py)
    monkeypatch.setitem(sys.modules, "mpi4py.MPI", fake_mpi)
    monkeypatch.setattr(col, "_host_mpi_comm", lambda world, rank=None: _FakeComm())
    col.agree_io_error(None, path="/tmp/x.h5", stage="write")
    assert mpi_ops == [1]
    assert kv_calls == []

    # With live host MPI and an error: Allreduce returns 0 and falls through to KV exchange.
    mpi_ops.clear()
    with pytest.raises(RuntimeError, match="GATE io_global_commit"):
        col.agree_io_error(OSError("boom"), path="/tmp/x.h5", stage="write")
    assert mpi_ops == [0]
    assert len(kv_calls) == 1


def test_host_gather_mpi_fast_path_preserves_site_gate(monkeypatch):
    from common import collectives as col

    world = 64
    monkeypatch.setattr(col, "process_count", lambda: world)
    monkeypatch.setattr(col, "process_rank", lambda: 0)

    class _FakeComm:
        def __init__(self, mismatch: bool = False):
            self.mismatch = mismatch

        def Allreduce(self, sendbuf, recvbuf, op=None):
            recvbuf[:] = sendbuf

        def Allgather(self, sendbuf, recvbuf):
            s = sendbuf[0] if isinstance(sendbuf, (list, tuple)) else sendbuf
            r = recvbuf[0] if isinstance(recvbuf, (list, tuple)) else recvbuf
            for idx in range(world):
                r[idx] = s
            if self.mismatch:
                # Corrupt rank 1's site header so GATE host-gather-site-mismatch fires.
                bad = s.copy()
                bad[8:12] = np.frombuffer(np.uint32(0xDEADBEEF).tobytes(), dtype=np.uint8)
                r[1] = bad

    fake_mpi = ModuleType("mpi4py.MPI")
    fake_mpi.MAX = "MAX"
    fake_mpi.BYTE = "BYTE"
    fake_mpi4py = ModuleType("mpi4py")
    fake_mpi4py.MPI = fake_mpi
    monkeypatch.setitem(sys.modules, "mpi4py", fake_mpi4py)
    monkeypatch.setitem(sys.modules, "mpi4py.MPI", fake_mpi)

    monkeypatch.setattr(col, "_host_mpi_comm", lambda w, rank=None: _FakeComm(False))
    res = col._host_gather(np.array([7], dtype=np.int64), tiled=False, site="test.py:1")
    assert res.shape == (world, 1)
    assert np.all(res == 7)

    monkeypatch.setattr(col, "_host_mpi_comm", lambda w, rank=None: _FakeComm(True))
    with pytest.raises(RuntimeError, match="GATE host-gather-site-mismatch"):
        col._host_gather(np.array([7], dtype=np.int64), tiled=False, site="test.py:1")


def test_jax_compile_cache_hit_divergence_timeout_and_finally_cleanup(monkeypatch):
    from common import jax_compile_cache as jcc
    from ffi.common import broadcast as bcast

    deleted_prefixes = []
    seen_timeouts = []

    class _FakeClient:
        def key_value_delete(self, key):
            deleted_prefixes.append(key)

    monkeypatch.setattr(bcast, "publish_rank_record", lambda *a, **kw: None)

    def _boom_collect(client, prefix, n_proc, timeout_ms, what=""):
        seen_timeouts.append(timeout_ms)
        raise TimeoutError("simulated rank-0 timeout")

    monkeypatch.setattr(bcast, "collect_rank_records", _boom_collect)

    st = jcc._STATE
    saved = (st.n_proc, st.proc_idx, st.enabled, st._compile_client)
    try:
        st.n_proc = 4096
        st.proc_idx = 0
        st.enabled = True
        st._compile_client = _FakeClient()
        out = jcc._check_cross_rank_hit_divergence("test_stage", 1, 2)
        assert out is None
        # Timeout scales with P (clamped at 60_000 ms for P=4096).
        assert seen_timeouts == [60_000]
        # KV prefix is deleted in finally even when collect raises TimeoutError.
        assert len(deleted_prefixes) == 1
        assert deleted_prefixes[0].startswith("lorrax/compile_receipt/v1/")
    finally:
        st.n_proc, st.proc_idx, st.enabled, st._compile_client = saved


def test_jax_compile_cache_detect_writer_rank0_only_and_nvme_comgr(monkeypatch, tmp_path):
    from common import jax_compile_cache as jcc
    from common import gpu_utils
    from ffi.common import broadcast as bcast

    # Verify AMD_COMGR_CACHE_DIR routes to user-namespaced node-local NVMe on ROCm leg.
    import os
    from lxkit import LEGS
    nvme = tmp_path / "nvme_local"
    nvme.mkdir()
    monkeypatch.setattr(gpu_utils, "node_local_nvme_dir", lambda: str(nvme))
    monkeypatch.setattr(jcc, "_active_leg", lambda: LEGS["ROCM"], raising=False)
    monkeypatch.setattr("lxkit.leg_for_vendor", lambda *_a, **_kw: LEGS["ROCM"])
    monkeypatch.delenv("AMD_COMGR_CACHE_DIR", raising=False)
    monkeypatch.delenv("CUDA_CACHE_PATH", raising=False)
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.delenv("MIOPEN_USER_DB_PATH", raising=False)
    armed = jcc._arm_runtime_kernel_caches(tmp_path / "shared_cache", 0)
    assert "AMD_COMGR_CACHE_DIR" in armed
    assert os.environ.get("AMD_COMGR_CACHE_DIR") == str(nvme / "lorrax" / f"u{os.getuid()}" / "comgr")

    # Verify _detect_cache_writer_info on non-zero rank NEVER calls collect_rank_records.
    import json
    import socket
    from common import collectives as col
    collect_calls = []
    monkeypatch.setattr(bcast, "collect_rank_records", lambda *a, **kw: collect_calls.append(1))
    monkeypatch.setattr(bcast, "publish_rank_record", lambda *a, **kw: None)
    monkeypatch.setattr(col, "_host_mpi_comm", lambda *a, **kw: None)

    this_host = socket.gethostname()
    shared_summary = json.dumps({"nl": 0, "r0h": this_host, "n0": [0, 1]}).encode("utf-8")
    inc_keys: list[str] = []

    class _FakePeerClient:
        def blocking_key_value_get_bytes(self, key, timeout_ms):
            if key.endswith("/nonce"):
                return b"deadbeef01234567"
            return shared_summary

        def key_value_set_bytes(self, key, val):
            pass

        def key_value_increment(self, key, delta):
            inc_keys.append(key)
            return delta

    w_info = jcc._detect_cache_writer_info(tmp_path / "shared_cache", 1, 4096, _FakePeerClient())
    assert collect_calls == []
    assert w_info == (False, False, 0)
    assert len(inc_keys) == 1


def test_host_mpi_comm_unanimous_allreduce_agreement(monkeypatch):
    import types
    import sys
    from common import collectives as col

    # Case 1: local rank matches, peer rank mismatches -> Allreduce(LAND) returns 0 -> ALL ranks return None!
    class _FakeComm:
        def __init__(self, all_match: bool):
            self.all_match = all_match
            self.allreduce_calls = 0

        def Get_size(self):
            return 4

        def Get_rank(self):
            return 1

        def Allreduce(self, sendbuf, recvbuf, op=None):
            self.allreduce_calls += 1
            recvbuf[0] = int(sendbuf[0]) if self.all_match else 0

    def _run_case(all_match: bool):
        fake_comm = _FakeComm(all_match=all_match)
        fake_mpi = types.ModuleType("mpi4py.MPI")
        fake_mpi.Is_initialized = lambda: True
        fake_mpi.Is_finalized = lambda: False
        fake_mpi.COMM_WORLD = fake_comm
        fake_mpi.LAND = "LAND"
        fake_pkg = types.ModuleType("mpi4py")
        fake_pkg.MPI = fake_mpi
        fake_pkg.rc = SimpleNamespace(initialize=True, finalize=True)
        monkeypatch.setitem(sys.modules, "mpi4py", fake_pkg)
        monkeypatch.setitem(sys.modules, "mpi4py.MPI", fake_mpi)
        monkeypatch.setattr(col, "_mpi_is_already_initialized_without_dlopen", lambda: True)
        col._HOST_MPI_AGREED_WORLD.clear()
        return col._host_mpi_comm(4, 1), fake_comm

    res_mismatch, comm_mismatch = _run_case(all_match=False)
    assert res_mismatch is None
    assert comm_mismatch.allreduce_calls == 1

    res_match, comm_match = _run_case(all_match=True)
    assert res_match is comm_match
    assert comm_match.allreduce_calls == 1
    # Cached on second call (zero redundant Allreduce).
    assert col._host_mpi_comm(4, 1) is comm_match
    assert comm_match.allreduce_calls == 1
    col._HOST_MPI_AGREED_WORLD.clear()


def test_wfn_loader_skip_contig_at_scale_and_mpi_gvec_bcast(monkeypatch):
    from file_io import _rank_local_scratch as rls
    from wfn_loader import loader as wl

    fake_self = SimpleNamespace(_path="/lustre/orion/proj/WFN.h5")
    monkeypatch.setattr(rls, "fstype_of_path", lambda p, **_kw: "lustre")
    assert wl.WfnLoader._skip_contig_for_shared_scale(fake_self, 64) is False
    assert wl.WfnLoader._skip_contig_for_shared_scale(fake_self, 255) is False
    assert wl.WfnLoader._skip_contig_for_shared_scale(fake_self, 256) is True
    assert wl.WfnLoader._skip_contig_for_shared_scale(fake_self, 4096) is True

    monkeypatch.setattr(rls, "fstype_of_path", lambda p, **_kw: "xfs")
    assert wl.WfnLoader._skip_contig_for_shared_scale(fake_self, 4096) is False

    # Verify _broadcast_gvecs_all_rank0 uses chunked MPI.Bcast at world >= 16.
    src = (ROOT / "services/wfn_loader/src/wfn_loader/loader.py").read_text(encoding="utf-8")
    assert "_GVEC_MPI_BCAST_MIN_WORLD" in src
    assert "_GVEC_MPI_BCAST_CHUNK_BYTES" in src
    assert "mpi_comm.Bcast" in src


def test_gpu_utils_64bit_blake2b_host_hash():
    src = (ROOT / "src/common/gpu_utils.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_processes_on_this_node"
    )
    fn_src = ast.get_source_segment(src, fn) or ""
    assert "blake2b" in fn_src
    assert "digest_size=8" in fn_src
    assert "crc32" not in fn_src


# ---------------------------------------------------------------------------
# 3. P1: bse_nontda 2N <= 512 CPU SciPy parity & hygiene gates
# ---------------------------------------------------------------------------


def _make_pd_bse_blocks(n: int, *, seed: int = 7, coupling: float = 0.08):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    A = 0.5 * (X + X.conj().T) + (n + 5.0) * np.eye(n)
    Y = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    B = coupling * 0.5 * (Y + Y.T)
    return A.astype(np.complex128), B.astype(np.complex128)


def _reference_bse_eigenvalues(A: np.ndarray, B: np.ndarray, n_eig: int, lower=None) -> np.ndarray:
    import scipy.linalg as sla

    n = A.shape[0]
    if lower is None:
        H = np.block([[A, B], [-B.conj(), -A.conj()]])
    else:
        B_low, A_low = lower
        H = np.block([[A, B], [-B_low, -A_low]])
    evals, evecs = sla.eig(H)
    sig = np.concatenate([np.ones(n), -np.ones(n)])
    norms = np.real(np.sum(evecs.conj() * (sig[:, None] * evecs), axis=0))
    pos = np.real(evals[norms > 0])
    return np.sort(pos)[:n_eig]


def test_bse_nontda_cpu_scipy_parity_pencil_and_product():
    from bse import bse_nontda

    assert bse_nontda._DENSE_CPU_N2_MAX == 512
    n, n_eig = 16, 8
    A, B = _make_pd_bse_blocks(n, seed=11, coupling=0.06)
    ref_om = _reference_bse_eigenvalues(A, B, n_eig)

    om_p, Z_p = bse_nontda.solve_nontda_definite_pencil(A, B, n_eig)
    assert np.allclose(om_p, ref_om, rtol=1e-12, atol=1e-12)
    # Check Sigma-orthonormality: X^H X - Y^H Y = I
    X_p, Y_p = Z_p[:n], Z_p[n:]
    gram = X_p.conj().T @ X_p - Y_p.conj().T @ Y_p
    assert np.allclose(gram, np.eye(n_eig), atol=1e-12)
    # Check residual K Z = Sigma Z diag(omega)
    K = np.block([[A, B], [B.conj(), A.conj()]])
    sig = np.concatenate([np.ones(n), -np.ones(n)])[:, None]
    assert np.max(np.abs(K @ Z_p - (sig * Z_p) * om_p[None, :])) < 1e-11

    # Batched pencil solve parity
    A2, B2 = _make_pd_bse_blocks(n, seed=19, coupling=0.05)
    om_b, Z_b = bse_nontda.solve_nontda_definite_pencil(
        np.stack([A, A2]), np.stack([B, B2]), n_eig,
    )
    assert om_b.shape == (2, n_eig)
    assert Z_b.shape == (2, 2 * n, n_eig)
    assert np.allclose(om_b[0], ref_om, rtol=1e-12, atol=1e-12)
    assert np.allclose(om_b[1], _reference_bse_eigenvalues(A2, B2, n_eig), rtol=1e-12, atol=1e-12)

    # Real symmetric blocks -> solve_nontda_product parity
    A_r = np.real(A).astype(np.complex128)
    B_r = np.real(B).astype(np.complex128)
    om_prod, Z_prod = bse_nontda.solve_nontda_product(A_r, B_r, n_eig)
    om_pen_r, _ = bse_nontda.solve_nontda_definite_pencil(A_r, B_r, n_eig)
    assert np.allclose(om_prod, om_pen_r, rtol=1e-12, atol=1e-12)
    Xp, Yp = Z_prod[:n], Z_prod[n:]
    assert np.allclose(Xp.conj().T @ Xp - Yp.conj().T @ Yp, np.eye(n_eig), atol=1e-12)

    # Finite-Q lower=(B_low, A_low) Hermitian pencil parity
    A_low, _ = _make_pd_bse_blocks(n, seed=29, coupling=0.0)
    rng = np.random.default_rng(31)
    B_fq = 0.05 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    B_low = B_fq.conj().T
    ref_fq = _reference_bse_eigenvalues(A, B_fq, n_eig, lower=(B_low, A_low))
    om_fq, _ = bse_nontda.solve_nontda_definite_pencil(A, B_fq, n_eig, lower=(B_low, A_low))
    assert np.allclose(om_fq, ref_fq, rtol=1e-12, atol=1e-12)

    # Refusal gates remain enforced on CPU fast path
    B_bad = B.copy()
    B_bad[0, 1] += 0.5
    with pytest.raises(ValueError, match="GATE nontda_coupling_symmetric"):
        bse_nontda.solve_nontda_definite_pencil(A, B_bad, n_eig)


def test_bse_nontda_tri_solve_and_progress_bar_ast():
    src = (ROOT / "src/bse/bse_nontda.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_nontda_pencil_core"
    )
    fn_src = ast.get_source_segment(src, fn) or ""
    assert "solve_triangular" not in fn_src
    assert "tri_solve_local" in fn_src
    assert '"exciton_bands_full"' in src


# ---------------------------------------------------------------------------
# 4. P0-6 & P1: centroid scaling gates, cached JITs, parallel_transport, tdagw
# ---------------------------------------------------------------------------


def test_face_split_schedule_b_gate_at_4096():
    from centroid import face_split as fs

    fake_face = SimpleNamespace(shape=(8, 256, 256), dtype=np.complex128, nbytes=8 * 256 * 256 * 16)
    fake_x = SimpleNamespace(shape=(256, 32), dtype=np.complex128, nbytes=256 * 32 * 16)
    fake_cb = SimpleNamespace(shape=(32, 32), dtype=np.complex128, nbytes=32 * 32 * 16)
    # At P=4096 with n_q=8, max(64, 4*8)=64 < 4096 -> Schedule B must be gated off!
    assert fs._schedule_b_fits(fake_face, fake_x, fake_cb, n_ranks=4096, room=50e9, n_q=8) is False
    assert fs._schedule_b_fits(fake_face, fake_x, fake_cb, n_ranks=1024, room=50e9, n_q=8) is False
    # At P=16 with n_q=8 (16 <= 64) and modest buffers -> Schedule B fits.
    assert fs._schedule_b_fits(fake_face, fake_x, fake_cb, n_ranks=16, room=50e9, n_q=8) is True

    src = (ROOT / "src/centroid/face_split.py").read_text(encoding="utf-8")
    assert "max(64, 4 * n_q)" in src


def test_refine_probes_zero_replicated_lb_tot_and_nq_pad_cap_ast():
    src = (ROOT / "src/centroid/refine_probes.py").read_text(encoding="utf-8")
    assert "ordered_psum_scatter" in src
    assert "_window_slice_update_sharded" in src
    assert "fori_loop" in src


def test_parallel_transport_cached_jits_and_lax_scan_ast():
    src = (ROOT / "src/file_io/parallel_transport.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    # No uncached inline jax.jit(lambda ...) anywhere in parallel_transport.py.
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "jit":
            assert not (node.args and isinstance(node.args[0], ast.Lambda)), (
                f"Uncached jax.jit(lambda ...) at line {node.lineno}"
            )
    assert "_link_connection_scan_fn" in src
    assert "_covariant_velocity_cart_scan_fn" in src
    assert "_velocity_error_metrics_jit" in src
    assert "jax.lax.scan" in src


def test_parallel_transport_cached_jits_execute_parity():
    """Live JAX execution regression test for _to_cart_hermitian_fn,
    _link_connection_scan_fn, and _covariant_velocity_cart_scan_fn.

    Catches TracerArrayConversionError if NumPy is accidentally called on
    traced reciprocal-basis inputs inside a JIT, and verifies <1e-13 parity
    against the reference common.parallel_transport + reduced_covector_to_cartesian.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common.parallel_transport import (
        link_connection,
        link_covariant_derivative_diagonal,
        link_stencil,
    )
    from file_io.parallel_transport import (
        _covariant_velocity_cart_scan_fn,
        _invert_reciprocal_basis,
        _link_connection_scan_fn,
        _prepare_stencil_scan_tables,
        _to_cart_hermitian_fn,
    )
    from gw.qsgw_head import reduced_covector_to_cartesian

    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    rep = NamedSharding(mesh, P())
    blk = NamedSharding(mesh, P(None, None, "x", "y"))

    # Test BOTH mixed order-4 + order-2 3D grid (5, 4, 3) AND collapsed 2D grid (4, 3, 1) with position.
    bvec = np.array([[0.9, 0.1, 0.0], [0.0, 1.1, 0.05], [0.0, 0.0, 1.3]], dtype=np.float64)
    # Singularity guard must still refuse rank-deficient basis matrices on host.
    with pytest.raises(ValueError, match="nonsingular"):
        _invert_reciprocal_basis(np.zeros((3, 3), dtype=np.float64))

    rng = np.random.default_rng(4601)
    nb = 4
    recip_inv_d = jax.device_put(jnp.asarray(_invert_reciprocal_basis(bvec)), rep)

    for kgrid, with_pos in [((5, 4, 3), False), ((4, 3, 1), True)]:
        nk = int(np.prod(kgrid))
        stencil = link_stencil(kgrid, bvec)
        nd = int(stencil.ndir)
        nx, ny, nz = kgrid
        ks = np.array(
            [[ix, iy, iz] for ix in range(nx) for iy in range(ny) for iz in range(nz)],
            dtype=np.int64,
        )
        fwd = np.zeros((nk, nd), dtype=np.int64)
        for d in range(nd):
            step = np.asarray(stencil.steps[d], dtype=np.int64)
            nxt = (ks + step[None, :]) % np.array(kgrid, dtype=np.int64)[None, :]
            fwd[:, d] = nxt[:, 0] * (ny * nz) + nxt[:, 1] * nz + nxt[:, 2]

        links_np = np.empty((nd, nk, nb, nb), dtype=np.complex128)
        for d in range(nd):
            for k in range(nk):
                m = rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb))
                q, _ = np.linalg.qr(m)
                links_np[d, k] = q
        energies_np = rng.standard_normal((nk, nb)).astype(np.float64)

        links_d = jax.device_put(jnp.asarray(links_np), blk)
        energies_d = jax.device_put(jnp.asarray(energies_np), rep)
        pos_d = None
        if with_pos:
            p_raw = rng.standard_normal((3, nk, nb, nb)) + 1j * rng.standard_normal((3, nk, nb, nb))
            p_herm = 0.5 * (p_raw + np.swapaxes(p_raw.conj(), -2, -1))
            pos_d = jax.device_put(jnp.asarray(p_herm), blk)

        plus_t_d, minus_t_d, kp2_t_d, km2_t_d, coeff_t_d = _prepare_stencil_scan_tables(
            fwd, stencil, mesh,
        )

        # 1. _link_connection_scan_fn + _to_cart_hermitian_fn parity
        conn_fn = _link_connection_scan_fn(
            mesh, nb,
            tuple(int(o) for o in stencil.orders),
            tuple(int(r) for r in stencil.axis_rules),
            with_pos,
        )
        if with_pos:
            conn_red = conn_fn(links_d, plus_t_d, minus_t_d, km2_t_d, coeff_t_d, pos_d)
            ref_red = link_connection(links_d, fwd, stencil, band_matmul=jnp.matmul, collapsed_position=pos_d)
        else:
            conn_red = conn_fn(links_d, plus_t_d, minus_t_d, km2_t_d, coeff_t_d)
            ref_red = link_connection(links_d, fwd, stencil, band_matmul=jnp.matmul)
        np.testing.assert_allclose(np.asarray(conn_red), np.asarray(ref_red), rtol=1e-13, atol=1e-13)

        conn_cart = _to_cart_hermitian_fn(mesh)(conn_red, recip_inv_d)
        ref_cart_raw = reduced_covector_to_cartesian(ref_red, bvec)
        ref_cart = 0.5 * (np.asarray(ref_cart_raw) + np.swapaxes(np.asarray(ref_cart_raw).conj(), -2, -1))
        np.testing.assert_allclose(np.asarray(conn_cart), ref_cart, rtol=1e-13, atol=1e-13)

        # 2. _covariant_velocity_cart_scan_fn parity
        cov_fn = _covariant_velocity_cart_scan_fn(
            mesh, nb,
            tuple(int(o) for o in stencil.orders),
            tuple(int(r) for r in stencil.axis_rules),
            with_pos,
        )
        if with_pos:
            vel_cart = cov_fn(energies_d, links_d, plus_t_d, minus_t_d, kp2_t_d, km2_t_d, coeff_t_d, recip_inv_d, pos_d)
            ref_vel_red = link_covariant_derivative_diagonal(
                energies_d, links_d, fwd, stencil, mesh=mesh, band_matmul=jnp.matmul, collapsed_position=pos_d,
            )
        else:
            vel_cart = cov_fn(energies_d, links_d, plus_t_d, minus_t_d, kp2_t_d, km2_t_d, coeff_t_d, recip_inv_d)
            ref_vel_red = link_covariant_derivative_diagonal(
                energies_d, links_d, fwd, stencil, mesh=mesh, band_matmul=jnp.matmul,
            )
        ref_vel_cart = reduced_covector_to_cartesian(ref_vel_red, bvec)
        np.testing.assert_allclose(np.asarray(vel_cart), np.asarray(ref_vel_cart), rtol=1e-13, atol=1e-13)


def test_tdagw_zero_uncached_inline_jit_lambda_ast():
    tdagw_dir = ROOT / "src/tdagw"
    offenders = []
    for path in sorted(tdagw_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "jit":
                if node.args and isinstance(node.args[0], ast.Lambda):
                    offenders.append(f"{path.name}:{node.lineno}")
    assert offenders == [], f"Uncached inline jax.jit(lambda ...) in src/tdagw: {offenders}"


def test_centroid_distribution_cached_jit_and_ffi_prewarms_ast():
    dist_src = (ROOT / "src/centroid/distribution.py").read_text(encoding="utf-8")
    assert "_cached_grid_parallel_loop" in dist_src

    fft_src = (ROOT / "src/ffi/fft.py").read_text(encoding="utf-8")
    assert "def prewarm_active_subspace(" in fft_src
    assert '"prewarm_active_subspace"' in fft_src
    assert "include_active_gemm" in fft_src
    assert "include_lg_project" in fft_src
    assert "include_active_subspace" in fft_src

    # Verify WFN-open include_outer_decode=True in exciton_bands & bse_jax
    exb_src = (ROOT / "src/bse/exciton_bands.py").read_text(encoding="utf-8")
    bse_src = (ROOT / "src/bse/bse_jax.py").read_text(encoding="utf-8")
    assert "include_outer_decode=True" in exb_src
    assert "include_outer_decode=True" in bse_src

    # Verify refine_descent coalesced single-packet RPC & bse_sp_davidson fused ritz_ortho
    rd_src = (ROOT / "src/centroid/refine_descent.py").read_text(encoding="utf-8")
    assert "_CMD_ITER_MET" in rd_src
    assert "_send_pkt" in rd_src
    dav_src = (ROOT / "src/solvers/bse_sp_davidson.py").read_text(encoding="utf-8")
    assert "ritz_ortho" in dav_src


def test_refine_probes_window_slice_update_sharded_x64_parity(monkeypatch):
    """Live JAX execution regression test for _window_slice_update_sharded under x64.

    Verifies BOTH the _p_tile branch and the _pr_tile/_r_tile branch execute with
    int32 dynamic_slice indices (no int32/int64 TypeError under jax_enable_x64=True)
    and match unsharded _window_slice_update bit-for-bit on non-divisible tile shapes.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from centroid import refine_probes as rp

    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    axes = ("x", "y")
    rng = np.random.default_rng(4602)

    nq_loc, n_p, n_k, nl, nr = 2, 5, 3, 6, 7
    lb_tot = 4
    c_init = (rng.standard_normal((nq_loc, n_p, n_k, nl, nr))
              + 1j * rng.standard_normal((nq_loc, n_p, n_k, nl, nr)))
    c_v = (rng.standard_normal((n_p, lb_tot, nr))
           + 1j * rng.standard_normal((n_p, lb_tot, nr)))

    q_idx = jnp.int32(1)
    k_idx = jnp.int32(2)
    q0 = jnp.int32(0)
    m0 = jnp.int32(1)
    m_real = jnp.int32(lb_tot)
    w, start, src_idx, valid = rp._window_clamp(nl, lb_tot, m0, m_real)

    ref = rp._window_slice_update(
        jnp.asarray(c_init), jnp.asarray(c_v),
        q_idx, k_idx, q0, nq_loc, start, src_idx, valid, w,
    )

    # Simulate n_dev=2 all_gather on a 1-device CPU mesh by monkeypatching lax.all_gather
    # to split-concatenate, exercising BOTH _p_tile (large cap) and _pr_tile/_r_tile (tiny cap).
    c_v_half = c_v[:, :2, :]
    monkeypatch.setattr(
        rp.lax,
        "all_gather",
        lambda x, _axes, axis=0, tiled=True: jnp.concatenate(
            [x, jnp.broadcast_to(jnp.asarray(c_v[:, 2:, :])[..., :x.shape[2]][:x.shape[1]].swapaxes(0, 1), x.shape)],
            axis=axis,
        ) if False else jnp.concatenate([x, x], axis=axis),
    )
    # Use c_v with duplicated halves so mock all_gather([x, x]) reproduces exact full c_v.
    c_v_dup = np.concatenate([c_v_half, c_v_half], axis=1)
    ref_dup = rp._window_slice_update(
        jnp.asarray(c_init), jnp.asarray(c_v_dup),
        q_idx, k_idx, q0, nq_loc, start, src_idx, valid, w,
    )

    # Branch 1: _p_tile with non-divisible p_step (one_p_bytes = 4 * 7 * 16 = 448; cap=900 -> p_step=2, n_p=5)
    monkeypatch.setattr(rp, "_SHARDED_UPDATE_GATHER_BYTES", 900)
    got_p = jax.jit(
        lambda cl, cv: rp._window_slice_update_sharded(
            cl, cv, q_idx, k_idx, q0, nq_loc, start, src_idx, valid, w, axes, 2,
        )
    )(jnp.asarray(c_init), jnp.asarray(c_v_half))
    np.testing.assert_allclose(np.asarray(got_p), np.asarray(ref_dup), rtol=0.0, atol=0.0)

    # Branch 2: _pr_tile/_r_tile with non-divisible r_step (lb_tot*16 = 64; cap=192 -> r_step=3, nr=7)
    monkeypatch.setattr(rp, "_SHARDED_UPDATE_GATHER_BYTES", 192)
    got_pr = jax.jit(
        lambda cl, cv: rp._window_slice_update_sharded(
            cl, cv, q_idx, k_idx, q0, nq_loc, start, src_idx, valid, w, axes, 2,
        )
    )(jnp.asarray(c_init), jnp.asarray(c_v_half))
    np.testing.assert_allclose(np.asarray(got_pr), np.asarray(ref_dup), rtol=0.0, atol=0.0)
    assert ref.shape == c_init.shape


def test_plan_batched_honors_batch_reshard_underfilled_at_4096(monkeypatch):
    """Plan.batched and mesh_bytes must NOT revert underfilled P=4096 stacks back to ROUTE_BATCH_RESHARD."""
    import importlib
    pm = importlib.import_module("distrib_la.plan")

    fake_mesh = SimpleNamespace(shape={"x": 64, "y": 64}, devices=np.empty((64, 64), dtype=object))
    fake_sh = SimpleNamespace(mesh=fake_mesh, spec=(None, "x", "y"))

    for op, backend in (("eigh", "elpa"), ("solve_lu", "native2d"), ("cholesky", "native2d")):
        p = pm.Plan(
            op=op,
            requested="auto",
            backend=backend,
            mesh=fake_mesh,
            n=4096,
            in_sharding=fake_sh,
            batch_in_sharding=fake_sh,
            requested_batched_route=pm.ROUTE_BATCH_RESHARD,
            budget_bytes=int(50 * 1024**3),
        )
        assert p.batched_route == pm.ROUTE_BATCH_RESHARD

        # Underfilled: nb=16 << P//4 = 1024 at P=4096 -> must route away from ROUTE_BATCH_RESHARD.
        route = p.route_for((16, 4096, 4096), np.complex128, traced=False)
        assert route == pm.ROUTE_BACKEND_BATCHED
        if op == "eigh":
            eff = p._whole_mesh_eigh_route(16, 4096, np.complex128, _static=route)
            assert eff in (pm.ROUTE_BACKEND_BATCHED, pm.ROUTE_SCAN)
            assert eff != pm.ROUTE_BATCH_RESHARD

        # Verify mesh_bytes uses the effective underfilled route (NEVER ROUTE_BATCH_RESHARD).
        seen_routes = []
        monkeypatch.setattr(
            pm.Plan, "_mesh_bytes_for_route",
            lambda self, _op, _nb, _n, _dt, r: (seen_routes.append(r) or 12345),
        )
        assert p.mesh_bytes(op, 16, 4096, np.complex128) == 12345
        assert pm.ROUTE_BATCH_RESHARD not in seen_routes
        assert seen_routes[-1] == pm.ROUTE_BACKEND_BATCHED
        if op == "eigh":
            seen_routes.clear()
            assert p.mesh_bytes(op, 16, 65536, np.complex128) == 12345
            assert seen_routes[-1] == pm.ROUTE_SCAN

        # Verify Plan.batched dispatches away from _checked_reshard / _batch_reshard!
        dispatched = []
        monkeypatch.setattr(pm.Plan, "_checked_reshard", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not reshard")))
        monkeypatch.setattr(pm.Plan, "_batch_reshard", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not reshard")))
        monkeypatch.setattr(pm.Plan, "_scan_over_single", lambda *a, **k: (dispatched.append("scan") or ("w", "q")))
        monkeypatch.setattr(pm.Plan, "_program", lambda *a, **k: (dispatched.append("program") or ("w", "q")))
        monkeypatch.setattr(pm.Plan, "_entry", lambda *a, **k: ((lambda *aa, **kk: (dispatched.append("entry") or ("w", "q"))), None))
        monkeypatch.setattr(pm.Plan, "_finish", lambda self, out, *a, **k: out)
        monkeypatch.setattr(pm, "_flag", lambda *_a, **_k: False)
        monkeypatch.setattr(pm, "_is_batch_layout", lambda *_a, **_k: False)
        monkeypatch.setattr(pm, "in_checked_retry", lambda: False)
        fake_A = SimpleNamespace(shape=(16, 4096, 4096), ndim=3, dtype=np.dtype(np.complex128), sharding=fake_sh)
        if op in ("eigh", "cholesky"):
            p.batched(fake_A)
        else:
            p.batched(fake_A, fake_A)
        assert dispatched, f"Plan.batched({op}) did not dispatch"
