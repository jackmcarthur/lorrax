"""Wave 30 W30-A unit tests: Native C++ FFI safety hardening source invariants.

Verifies all P0/P1 guardrails landed across the 6 native C++ FFI families
(cuSOLVERMp, active_subspace/cuBLAS/active_gemm, common/rtc_build, phdf5,
cuFFT/hipFFT/kdft, and ScaLAPACK/FFTW/ELPA/rocSOLVER) while keeping ABI
version 15 and all handler symbol contracts 100% intact.
"""
from __future__ import annotations

import pathlib
import re
import shutil
import subprocess

import jax
import pytest

_REPO = pathlib.Path(__file__).resolve().parents[2]
_CPP = _REPO / "src" / "ffi" / "cpp"
_CXX = shutil.which("g++")


def _read(rel: str) -> str:
    return (_CPP / rel).read_text(encoding="utf-8")


def _function_body(src: str, signature_substr: str) -> str:
    start = 0
    while True:
        idx = src.find(signature_substr, start)
        assert idx != -1, f"Could not find definition for {signature_substr!r}"
        # Skip forward declarations (where ';' appears before '{').
        semi = src.find(";", idx)
        brace = src.find("{", idx)
        assert brace != -1, f"Could not find opening brace after {signature_substr!r}"
        if semi != -1 and semi < brace:
            start = semi + 1
            continue
        depth = 0
        for pos in range(brace, len(src)):
            ch = src[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return src[brace : pos + 1]
        raise AssertionError(f"Unclosed brace for {signature_substr!r}")


def _strip_line_comments(src: str) -> str:
    return re.sub(r"//.*", "", src)


def test_abi_version_15_and_handler_symbols_preserved():
    abi_src = _read("common/lorrax_ffi_abi.h")
    assert "#define LORRAX_FFI_ABI_VERSION 15" in abi_src

    expected_symbols = {
        "cusolvermp/eigh_ffi.cc": [
            "EighMpFfi",
            "CusolverMpBatchedEighFfi",
            "CusolverMpBatchedEighDonatedFfi",
        ],
        "cusolvermp/batched_solve_lu_ffi.cc": [
            "CusolverMpBatchedGetrfFfi",
            "CusolverMpBatchedGetrsFfi",
            "CusolverMpBatchedSolveLuFactorsFfi",
            "CusolverMpBatchedSolveLuFfi",
            "CusolverMpBatchedSolveLuRowMajorFfi",
            "CusolverMpBatchedSolveLuRowMajorDonatedFfi",
        ],
        "cusolvermp/batched_potrf_ffi.cc": ["CusolverMpBatchedPotrfFfi"],
        "cusolvermp/batched_potrs_ffi.cc": ["CusolverMpBatchedPotrsFfi"],
        "active_subspace/active_ops.cc": ["ActiveSubspaceDistributedOrthoFfi"],
        "active_subspace/active_devsize.cc": [
            "ActiveSubspaceProjectFfi",
            "ActiveSubspaceReconstructFfi",
            "ActiveSubspaceOrthoFfi",
            "ActiveSubspaceSubtractFfi",
            "ActiveSubspaceSubtractGramFfi",
            "ActiveSubspaceGramFfi",
            "ActiveSubspaceStoreFfi",
        ],
        "cublas/local_active_gemm_ffi.cc": [
            "CublasLocalActiveRangeGemmFfi",
            "CublasLocalActiveRangeGemmOutFfi",
            "CublasLocalPreparedActiveRangeGemmFfi",
        ],
        "active_gemm/active_gemm_device_ffi.cc": [
            "ActiveGemmDeviceFfi",
            "ActiveGemmDeviceOutFfi",
        ],
        "phdf5/read_ffi.cc": [
            "LRX_PHDF_HANDLER(PhdfRead)",
            "LRX_PHDF_HANDLER(PhdfReadMulti)",
            "LRX_PHDF_HANDLER(PhdfReadKchunkUnion)",
        ],
        "phdf5/write_ffi.cc": [
            "LRX_PHDF_HANDLER(PhdfWrite)",
            "LRX_PHDF_HANDLER(PhdfWriteIndependent)",
        ],
        "cufft/fourier_plan_cuda_ffi.cc": [
            "LorraxFourierPlanCudaFfi",
            "LorraxFourierPlanMathdxCudaFfi",
        ],
        "hipfft/fourier_plan_rocm_ffi.cc": ["LorraxFourierPlanRocmFfi"],
        "cufft/kconv_outer_cuda_ffi.cc": [
            "KConvMathdxKleadOuterCudaFfi",
            "KConvMathdxKleadOuterKsumCudaFfi",
            "KConvMathdxKleadOuterDecodeCudaFfi",
        ],
        "kdft/kconv_outer_rocm_ffi.cc": [
            "KDftKconvKleadOuterFfi",
            "KDftKconvKleadOuterDecodeFfi",
        ],
        "kdft/plane_gather_ffi.cc": ["KDftPlaneFftGatherFfi"],
        "scalapack/eigh_ffi.cc": ["ScalapackEighHostFfi"],
        "scalapack/solve_lu_ffi.cc": [
            "ScalapackBatchedSolveLuFactorsHostFfi",
        ],
        "fftw/fft_flat_k_ffi.cc": [
            "MklFftFlatKHostFfi",
            "MklFftGwConvHostFfi",
            "MklFftKminorConvHostFfi",
            "MklFftKleadStoredHostFfi",
        ],
        "elpa/eigh_ffi.cc": ["ElpaEighFfi", "ElpaBatchedEighFfi"],
        "rocsolver/lu_solve_ffi.cc": ["RocsolverLuSolveFfi", "RocsolverTriSolveFfi"],
        "rocsolver/batched_eigh_ffi.cc": ["RocsolverBatchedEighFfi"],
    }
    for rel, syms in expected_symbols.items():
        src = _read(rel)
        for sym in syms:
            assert sym in src, f"Expected FFI handler symbol {sym} missing from {rel}"


def test_cusolvermp_raii_guards_and_validation():
    ctx_h = _read("cusolvermp/ctx.h")
    assert "class ContextStreamJoin" in ctx_h or "struct ContextStreamJoin" in ctx_h
    assert "class AsyncHostWsGuard" in ctx_h or "struct AsyncHostWsGuard" in ctx_h
    assert "checked_align_up" in ctx_h
    assert "checked_mul" in ctx_h
    assert "n < 0" in ctx_h
    assert "mark_host_workspace_async_locked" in ctx_h

    # Every cuSOLVERMp solve/factor/eigh handler must guard stream handoff & host-ws async.
    for rel, fns in [
        ("cusolvermp/eigh_ffi.cc", ["EighImpl(", "BatchedEighImpl("]),
        (
            "cusolvermp/batched_solve_lu_ffi.cc",
            ["BatchedSolveLuImpl(", "BatchedGetrfImpl(", "BatchedGetrsImpl("],
        ),
        ("cusolvermp/batched_potrf_ffi.cc", ["BatchedPotrfImpl("]),
        ("cusolvermp/batched_potrs_ffi.cc", ["BatchedPotrsImpl("]),
    ]:
        src = _read(rel)
        for fn in fns:
            body = _function_body(src, fn)
            assert "ContextStreamJoin" in body, f"{rel}:{fn} missing ContextStreamJoin"
            assert "AsyncHostWsGuard" in body, f"{rel}:{fn} missing AsyncHostWsGuard"

    # context.cc RAII cleanup on exception in create_context.
    context_cc = _read("cusolvermp/context.cc")
    create_body = _function_body(context_cc, "create_context(")
    assert "CreateGuard" in create_body
    assert "ncclCommDestroy" in create_body
    assert "cusolverMpDestroy" in create_body
    assert "cudaStreamDestroy" in create_body

    # nq == 0 short-circuit & geometry validation in Potrf/Potrs.
    for rel in ("cusolvermp/batched_potrf_ffi.cc", "cusolvermp/batched_potrs_ffi.cc"):
        src = _read(rel)
        assert "nq == 0" in src
        assert "element_count()" in src
        assert "n % Px" in src or "n % ctx->p" in src

    # Non-row-major LU aliasing guard + eigh workspace mutex & ctx->p <= 0 guard.
    lu_src = _read("cusolvermp/batched_solve_lu_ffi.cc")
    assert "static_cast<const void*>(d_A_factored_out) == static_cast<const void*>(d_X_out)" in lu_src
    assert "static_cast<const void*>(d_A_factored_out) == static_cast<const void*>(d_B_in)" in lu_src
    assert "element_count()" in lu_src

    eigh_src = _read("cusolvermp/eigh_ffi.cc")
    ws_body = _function_body(eigh_src, "lrx_eigh_workspace_bytes_block(")
    assert "std::mutex" in ws_body
    assert "ctx->p <= 0" in ws_body

    # transpose_inplace.cu n < 0 guard.
    ti_src = _read("cusolvermp/transpose_inplace.cu")
    assert "if (n < 0) return cudaErrorInvalidValue;" in ti_src

    # mp_plan_cache.h rank-symmetric failure agreement in select_rhs_chunk.
    cache_h = _read("cusolvermp/mp_plan_cache.h")
    sel_body = _function_body(cache_h, "select_rhs_chunk(")
    assert "ncclMin" in sel_body
    assert "peer rank" in sel_body.lower()


def test_active_subspace_cublas_and_active_gemm_guards():
    active_ops = _read("active_subspace/active_ops.cc")
    assert "ctx->ws_mu" in active_ops
    assert "std::scoped_lock" in active_ops
    assert "cublasSetWorkspace(" in active_ops and "nullptr, 0)" in active_ops
    assert "cudaMemcpyAsync(" in active_ops
    # Must NOT destroy cuBLAS handle inside TLS destructor at process exit.
    blas_struct = _strip_line_comments(_function_body(active_ops, "struct BlasHandle"))
    assert "cublasDestroy" not in blas_struct

    devsize = _read("active_subspace/active_devsize.cc")
    assert devsize.count("lrx::gpu::memcpy_async(") >= 2
    store_body = _function_body(devsize, "store(")
    assert "dimensions()" in store_body
    assert "d < 1" in store_body or "< 1" in store_body

    local_gemm = _read("cublas/local_active_gemm_ffi.cc")
    assert "blas::set_workspace(" in local_gemm and "nullptr, 0)" in local_gemm
    assert "lrx::gpu::memcpy_async(" in local_gemm
    local_handle = _strip_line_comments(_function_body(local_gemm, "struct LocalHandle"))
    assert "blas::destroy" not in local_handle

    active_gemm = _read("active_gemm/active_gemm_device_ffi.cc")
    assert "INT32_MAX - 64" in active_gemm or "max() - 64" in active_gemm
    assert "ModuleUnload" in active_gemm


def test_rtc_build_static_init_and_lock_safety():
    rtc_h = _read("common/rtc_build.h")
    assert "ModuleUnload" in rtc_h

    rtc_cc = _read("common/rtc_build.cc")
    assert "cuModuleUnload" in rtc_cc
    assert "hipModuleUnload" in rtc_cc

    # Eager static initialization in PrewarmPool constructor before any worker can spawn.
    pool_class = _function_body(rtc_cc, "class PrewarmPool")
    pool_ctor = _function_body(pool_class, "PrewarmPool()")
    for sym in ("host_name()", "rtc_api()", "node_meta_dir()", "read_version_file_cached"):
        assert sym in pool_ctor, f"PrewarmPool() must eagerly initialize {sym}"
    assert pool_class.find("PrewarmPool()") < pool_class.find("workers_.emplace_back")

    # Lock stale checks: trailing '\n', >= 2s age, inode-verified unlink.
    stale_body = _function_body(rtc_cc, "lock_is_stale(")
    assert "'\\n'" in stale_body
    assert ">= 2" in stale_body or "< 2" in stale_body
    assert "unlink_if_inode_matches" in rtc_cc
    lock_dtor = _function_body(rtc_cc, "~LockFile()")
    assert "unlink_if_inode_matches" in lock_dtor

    # make_dirs stat-before-mkdir & transient GPU ModuleLoadData guard.
    mkdirs_body = _function_body(rtc_cc, "static bool make_dirs(const std::string& dir) {")
    assert "stat(" in mkdirs_body
    assert mkdirs_body.find("stat(") < mkdirs_body.find("mkdir(")
    assert "is_transient_module_load_error" in rtc_cc
    assert "CUDA_ERROR_OUT_OF_MEMORY" in rtc_cc
    assert "CUDA_ERROR_INVALID_CONTEXT" in rtc_cc


def test_phdf5_dma_and_collective_deadlock_guards():
    ctx_cc = _read("phdf5/context.cc")
    close_body = _function_body(ctx_cc, "close_ctx(")
    sync_pos = close_body.find("lrx::gpu::stream_synchronize(ctx->stream)")
    rel_pos = close_body.find("release_plists_and_gpu(ctx)")
    free_pos = close_body.find("staging_free(ctx->read_buf)")
    assert sync_pos != -1 and rel_pos != -1 and free_pos != -1
    assert sync_pos < rel_pos < free_pos

    shard_h = _read("phdf5/shard_index.h")
    assert "kMaxMpioTransferBytes" in shard_h
    assert "run_chunked_hyperslab_xfer" in shard_h

    read_cc = _read("phdf5/read_ffi.cc")
    slabs_body = _function_body(read_cc, "ReadSlabsImpl(")
    assert "wait_writer_idle(ctx)" in slabs_body
    assert "H5Sselect_none" in slabs_body
    assert "kEmptySelectionDummy" in slabs_body
    assert "kMaxMpioTransferBytes" in slabs_body

    # async_read_kchunk_union_worker must NOT derive `independent` from per-rank file_counts.
    union_worker = _function_body(read_cc, "async_read_kchunk_union_worker(")
    indep_match = re.search(
        r"bool\s+independent\s*=.*?ctx->dxpl_indep", union_worker, re.S
    )
    assert indep_match is not None
    assert "file_counts" not in indep_match.group(0), (
        "independent transfer mode must be rank-invariant (never depend on per-rank file_counts)"
    )

    # Strictly monotonic non-overlapping file_offsets validation.
    union_dispatch = _function_body(read_cc, "ReadKchunkUnionDispatch(")
    assert "monotonic" in union_dispatch.lower() or "non-overlapping" in union_dispatch.lower()

    # No ignored event_record / event_synchronize return codes in read_ffi.cc or write_ffi.cc.
    write_cc = _read("phdf5/write_ffi.cc")
    for rel, src in [("phdf5/read_ffi.cc", read_cc), ("phdf5/write_ffi.cc", write_cc)]:
        assert "(void)lrx::gpu::event_record" not in src, f"{rel} still ignores event_record"
        assert "(void)lrx::gpu::event_synchronize" not in src, f"{rel} still ignores event_synchronize"
    assert "kEmptySelectionDummy" in write_cc
    assert "run_chunked_hyperslab_xfer" in write_cc


def test_cufft_hipfft_kdft_race_and_validation_guards():
    common_h = _read("common/fourier_plan_common.h")
    assert "validate_plan_attrs(" in common_h
    assert "fits_int_mul(" in common_h
    sched_body = _function_body(common_h, "build_schedule(")
    assert "validate_plan_attrs(" in sched_body
    assert "fits_int_mul(" in sched_body

    # Cross-stream race fix: lock p->exec_mu and stream_wait_event BEFORE execute() in both CUDA & ROCm.
    cuda_fp = _read("cufft/fourier_plan_cuda_ffi.cc")
    cuda_run = _function_body(cuda_fp, "run_impl(")
    assert "p->exec_mu" in cuda_run
    wait_pos = cuda_run.find("cudaStreamWaitEvent(stream, p->last_use_ev")
    exec_pos = cuda_run.find("execute(")
    rec_pos = cuda_run.find("cudaEventRecord(p->last_use_ev")
    assert wait_pos != -1 and exec_pos != -1 and rec_pos != -1
    assert wait_pos < exec_pos < rec_pos
    assert "y->dimensions()" in cuda_run

    rocm_fp = _read("hipfft/fourier_plan_rocm_ffi.cc")
    rocm_run = _function_body(rocm_fp, "run(lrx::gpu::Stream stream")
    assert "p->exec_mu" in rocm_run
    rwait_pos = rocm_run.find("stream_wait_event(stream, p->last_use_ev")
    rexec_pos = rocm_run.find("execute(")
    rrec_pos = rocm_run.find("event_record(p->last_use_ev")
    assert rwait_pos != -1 and rexec_pos != -1 and rrec_pos != -1
    assert rwait_pos < rexec_pos < rrec_pos
    assert "y->dimensions()" in rocm_run
    assert "g.box > 1" in rocm_fp

    # kconv_outer empty-pairs zeroing, static shared memory query, unlocked rtc::build.
    outer_cuda = _read("cufft/kconv_outer_cuda_ffi.cc")
    assert "CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES" in outer_cuda
    assert "is_transient_build_error" in outer_cuda
    # Both build() and build_decode() release g_mu (scoped lock) before compile_outer_prog().
    for fn_sig in ("static ffi::Error build(int nkx", "static ffi::Error build_decode(int nkx"):
        fn_body = _function_body(outer_cuda, fn_sig)
        comp_pos = fn_body.find("compile_outer_prog(")
        assert comp_pos != -1
        # Lock before compile must be inside a closed block `{ std::lock_guard<std::mutex> lock(g_mu); ... }`
        # and re-acquired AFTER compile_outer_prog().
        assert fn_body.find("g_mu") < comp_pos < fn_body.rfind("g_mu")
    decode_cuda = _function_body(outer_cuda, "KleadOuterDecode(")
    assert "cudaMemsetAsync" in decode_cuda

    mathdx_cuda = _read("cufft/kconv_mathdx_cuda_ffi.cc")
    assert "is_transient_build_error" in mathdx_cuda
    mdx_build = _function_body(mathdx_cuda, "static ffi::Error build(int mode")
    rtc_pos = mdx_build.find("rtc::build(")
    assert rtc_pos != -1
    assert mdx_build.find("g_mu") < rtc_pos < mdx_build.rfind("g_mu")

    outer_rocm = _read("kdft/kconv_outer_rocm_ffi.cc")
    decode_rocm = _function_body(outer_rocm, "KleadOuterDecode(")
    assert "memset_async" in decode_rocm

    plane_gather = _read("kdft/plane_gather_ffi.cc")
    assert "+ 32" in plane_gather
    assert "+ 16" not in plane_gather


def test_scalapack_fftw_elpa_rocsolver_and_gpu_blas_guards():
    # ScaLAPACK BLACS cleanup hook + collective error agreement.
    blacs_h = _read("scalapack/blacs_grid.h")
    assert "Cblacs_gridexit" in blacs_h
    assert "register_mesh_cleanup_hook" in blacs_h
    assert "MPI_Allreduce" in blacs_h
    assert "agree_mpi_error" in blacs_h

    for rel in (
        "scalapack/eigh_ffi.cc",
        "scalapack/solve_lu_ffi.cc",
    ):
        src = _read(rel)
        assert "agree_mpi_error" in src, f"{rel} missing MPI_Allreduce error agreement"
        assert "element_count()" in src, f"{rel} missing element_count validation"
        assert "std::max(" in src, f"{rel} missing std::max(loc_rows/np, 1) lld guard"
        assert "nq == 0" in src, f"{rel} missing nq == 0 short-circuit"

    # FFTW explicit INT_MAX bounds check returning kInvalidArgument.
    fftw_cc = _read("fftw/fft_flat_k_ffi.cc")
    assert "fits_fftw_int" in fftw_cc
    assert "INT_MAX" in fftw_cc
    assert "kInvalidArgument" in fftw_cc

    # ELPA SIGFPE guard (nb < 1 before % nb), call mutex, MPI_Allreduce, live_pooled before err.
    elpa_cc = _read("elpa/eigh_ffi.cc")
    elpa_impl = _function_body(elpa_cc, "EighImpl(")
    nb_check_pos = elpa_impl.find("nb < 1")
    nb_mod_pos = elpa_impl.find("% nb")
    assert nb_check_pos != -1 and nb_mod_pos != -1 and nb_check_pos < nb_mod_pos
    assert "g_call_mu" in elpa_cc
    assert "agree_any_error" in elpa_impl
    assert "MPI_Allreduce" in elpa_cc
    assert "d_Aio) == static_cast<const void*>(d_Q)" in elpa_impl
    assert "INT_MAX" in elpa_impl
    assert "detach_failed" in elpa_impl
    live_pos = elpa_impl.find("if (live_pooled)")
    err_pos = elpa_impl.find("if (err != ELPA_OK)")
    assert live_pos != -1 and err_pos != -1 and live_pos < err_pos

    # rocSOLVER LU & batched EIGH + gpu_blas.h.
    roc_lu = _read("rocsolver/lu_solve_ffi.cc")
    tri_body = _function_body(roc_lu, "tri_solve(")
    assert "da.size() < 2" in tri_body
    assert "a.dimensions().back()" not in tri_body
    assert "lu_out == x_out" in roc_lu
    assert "memset_async" in roc_lu
    assert "destroy_handle" in roc_lu

    roc_eigh = _read("rocsolver/batched_eigh_ffi.cc")
    assert "memset_async" in roc_eigh
    assert "destroy_handle" in roc_eigh
    assert "GATE rocsolver-eigh-alias" in roc_eigh

    gpu_blas = _read("common/gpu_blas.h")
    assert "a.destroy(*h)" in gpu_blas
    assert "a.set_atomics == nullptr" in gpu_blas
    assert "a.set_stream == nullptr" in gpu_blas
    assert "a.set_workspace == nullptr" in gpu_blas


def test_cpp_runtime_guards_compile_and_execute(tmp_path: pathlib.Path):
    """Compile and execute key C++ safety guards under -Wall -Wextra -Werror."""
    if _CXX is None:
        pytest.skip("g++ not available")
    jax_inc = jax.ffi.include_dir()

    # 1. fourier_plan_common.h validate_plan_attrs + build_schedule + fftw INT_MAX guard.
    driver_host = tmp_path / "test_w30a_host_guards.cc"
    driver_host.write_text(
        r"""
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "src/ffi/cpp/common/fourier_plan_common.h"
#include "src/ffi/cpp/fftw/fft_flat_k_ffi.cc"

int main() {
    using namespace lorrax_ffi::fourier_plan_common;
    // --- fourier_plan_common::validate_plan_attrs ---
    {
        int64_t n[1] = {0}, kin[1] = {1}, kout[1] = {1}, idx[1] = {0};
        int64_t sup[1] = {0}, gemm[1] = {0}, order[1] = {0};
        double scale[1] = {1.0};
        std::string err;
        // n[0] == 0 must fail validation
        PlanAttrs a{{n, 1}, {kin, 1}, {kout, 1}, {idx, 1}, {idx, 1},
                    {sup, 1}, {sup, 1}, {gemm, 1}, {order, 1}, {scale, 1}};
        bool ok = validate_plan_attrs(a, 4, &err);
        assert(!ok && !err.empty());

        // negative in_idx must fail validation
        n[0] = 4;
        idx[0] = -1;
        err.clear();
        ok = validate_plan_attrs(a, 4, &err);
        assert(!ok && !err.empty());

        // mismatched span length (scale len 0 != d=1) must fail
        idx[0] = 0;
        a.scale = {scale, 0};
        err.clear();
        ok = validate_plan_attrs(a, 4, &err);
        assert(!ok && !err.empty());

        // valid 1-D plan succeeds
        a.scale = {scale, 1};
        err.clear();
        ok = validate_plan_attrs(a, 4, &err);
        assert(ok && err.empty());
    }

    // --- fourier_plan_common::fits_int_mul & build_schedule transpose path ---
    {
        assert(fits_int_mul(0, 0));
        assert(fits_int_mul(0, kIntMax));
        assert(fits_int_mul(kIntMax, 0));
        assert(fits_int_mul(kIntMax, 1));
        assert(fits_int_mul(1, kIntMax));
        assert(!fits_int_mul(kIntMax, 2));
        assert(fits_int_mul(46340, 46340));
        assert(!fits_int_mul(46341, 46341));
        assert(!fits_int_mul(-1, 0));
        assert(!fits_int_mul(0, kIntMax + 1));

        auto seq_idx = [](const std::vector<int64_t>& ks) {
            std::vector<int64_t> out;
            for (int64_t k : ks) {
                for (int64_t j = 0; j < k; ++j) out.push_back(j);
            }
            return out;
        };
        auto step_matches_t2d = [](const SchedStep& st, int d, int64_t batch) {
            RemapShape sh{};
            sh.d = d;
            sh.batch = batch;
            sh.in_vol = st.in_vol;
            for (int p = 0; p < d; ++p) {
                sh.out_ext[p] = st.out_ext[p];
                sh.in_stride[p] = st.in_stride[p];
                sh.k_ax[p] = st.k_ax[p];
                sh.map[p] = st.maps[p].empty() ? nullptr : st.maps[p].data();
            }
            RemapT2D t2d{};
            return match_remap_t2d(sh, &t2d);
        };
        auto run_sched = [&](const std::vector<int64_t>& n,
                             const std::vector<int64_t>& kin,
                             const std::vector<int64_t>& kout,
                             const std::vector<int64_t>& sup_in,
                             const std::vector<int64_t>& sup_out,
                             const std::vector<int64_t>& gemm,
                             const std::vector<int64_t>& order,
                             const std::vector<double>& scale,
                             int64_t batch,
                             PlanSchedule* sched,
                             std::string* err_out) {
            std::vector<int64_t> in_idx = seq_idx(kin);
            std::vector<int64_t> out_idx = seq_idx(kout);
            PlanAttrs a{
                {n.data(), n.size()}, {kin.data(), kin.size()}, {kout.data(), kout.size()},
                {in_idx.data(), in_idx.size()}, {out_idx.data(), out_idx.size()},
                {sup_in.data(), sup_in.size()}, {sup_out.data(), sup_out.size()},
                {gemm.data(), gemm.size()}, {order.data(), order.size()},
                {scale.data(), scale.size()}
            };
            return build_schedule(a, batch, /*pair_optin_smem=*/0, "cuFFT", sched, err_out);
        };

        // 1) Si32 (96, 48, 48) gemm=[0,1,1], batch=238, compact_to_rbox (order=[-1,2,1], sup_in=[1,1,1])
        {
            PlanSchedule s;
            std::string err;
            const int64_t B = 238, k0 = 49, k1 = 25, k2 = 25;
            bool ok = run_sched({96, 48, 48}, {k0, k1, k2}, {96, 48, 48},
                                {1, 1, 1}, {0, 0, 0}, {0, 1, 1}, {-1, 2, 1},
                                {1.0 / 96.0, 1.0 / 48.0, 1.0 / 48.0}, B, &s, &err);
            assert(ok && err.empty());
            assert(s.steps.size() == 5);
            // Step 0: pre_st (embed axis 0 + cyclic left-shift [1,2,0])
            const SchedStep& pre = s.steps[0];
            assert(pre.kind == SchedStep::kRemap);
            assert(pre.out_ext[0] == k1 && pre.out_ext[1] == k2 && pre.out_ext[2] == 96);
            assert(pre.k_ax[0] == 1 && pre.k_ax[1] == 2 && pre.k_ax[2] == 0);
            assert(pre.maps[0].empty() && pre.maps[1].empty() && pre.maps[2].size() == 96);
            assert(pre.dst_slot == 0 && step_matches_t2d(pre, 3, B));
            // Step 1: single-launch in-place trailing 1-D FFT
            const SchedStep& fft = s.steps[1];
            assert(fft.kind == SchedStep::kFft && fft.in_place && fft.dst_slot == 0);
            assert(fft.fft.f0 == 2 && fft.fft.f1 == 2 && fft.fft.rank == 1 && fft.fft.nn[0] == 96);
            assert(fft.fft.stride == 1 && fft.fft.dist == 96 && fft.fft.loops == 1 && fft.fft.loop_stride == 0);
            assert(fft.fft.howmany == int(B * k1 * k2));
            // Step 2: post_st (cyclic right-shift back to [0,1,2])
            const SchedStep& post = s.steps[2];
            assert(post.kind == SchedStep::kRemap);
            assert(post.out_ext[0] == 96 && post.out_ext[1] == k1 && post.out_ext[2] == k2);
            assert(post.k_ax[0] == 0 && post.k_ax[1] == 1 && post.k_ax[2] == 2);
            assert(post.maps[0].empty() && post.maps[1].empty() && post.maps[2].empty());
            assert(post.dst_slot == 1 && step_matches_t2d(post, 3, B));
            // Steps 3-4: GEMMs (axis 2 then axis 1) + zero buf_elems increase
            assert(s.steps[3].kind == SchedStep::kGemm && s.steps[3].axis == 2 && s.steps[3].dst_slot == 0);
            assert(s.steps[4].kind == SchedStep::kGemm && s.steps[4].axis == 1 && s.steps[4].dst_slot == -1);
            assert(s.buf_elems[0] == B * 96 * k1 * 48);
            assert(s.buf_elems[1] == B * 96 * k1 * k2);
        }

        // 2) Si32 (96, 48, 48) gemm=[0,1,1], batch=238, rbox_to_compact (order=[2,1,-1], sup_out=[1,1,1])
        {
            PlanSchedule s;
            std::string err;
            const int64_t B = 238, k0 = 49, k1 = 25, k2 = 25;
            bool ok = run_sched({96, 48, 48}, {96, 48, 48}, {k0, k1, k2},
                                {0, 0, 0}, {1, 1, 1}, {0, 1, 1}, {2, 1, -1},
                                {1.0, 1.0, 1.0}, B, &s, &err);
            assert(ok && err.empty());
            assert(s.steps.size() == 5);
            assert(s.steps[0].kind == SchedStep::kGemm && s.steps[0].axis == 2 && s.steps[0].dst_slot == 0);
            assert(s.steps[1].kind == SchedStep::kGemm && s.steps[1].axis == 1 && s.steps[1].dst_slot == 1);
            const SchedStep& pre = s.steps[2];
            assert(pre.kind == SchedStep::kRemap && pre.dst_slot == 0);
            assert(pre.out_ext[0] == k1 && pre.out_ext[1] == k2 && pre.out_ext[2] == 96);
            assert(pre.k_ax[0] == 1 && pre.k_ax[1] == 2 && pre.k_ax[2] == 0);
            assert(step_matches_t2d(pre, 3, B));
            const SchedStep& fft = s.steps[3];
            assert(fft.kind == SchedStep::kFft && fft.in_place && fft.dst_slot == 0);
            assert(fft.fft.stride == 1 && fft.fft.dist == 96 && fft.fft.loops == 1);
            assert(fft.fft.howmany == int(B * k1 * k2));
            const SchedStep& post = s.steps[4];
            assert(post.kind == SchedStep::kRemap && post.dst_slot == -1);
            assert(post.out_ext[0] == k0 && post.out_ext[1] == k1 && post.out_ext[2] == k2);
            assert(post.k_ax[0] == 0 && post.k_ax[1] == 1 && post.k_ax[2] == 2);
            assert(post.maps[0].size() == size_t(k0) && post.maps[1].empty() && post.maps[2].empty());
            assert(step_matches_t2d(post, 3, B));
            // Zero buf_elems increase over strided schedule
            assert(s.buf_elems[0] == B * 96 * 48 * k2);
            assert(s.buf_elems[1] == B * 96 * k1 * k2);
        }

        // 3) d=3 [1,0,1] with in+out supports and left > right > 1
        {
            PlanSchedule s;
            std::string err;
            const int64_t B = 8;
            bool ok = run_sched({32, 72, 25}, {17, 37, 13}, {32, 31, 25},
                                {1, 1, 1}, {0, 1, 0}, {1, 0, 1}, {-1, 2, 0},
                                {1.0, 1.0, 1.0}, B, &s, &err);
            assert(ok && err.empty());
            assert(s.steps.size() == 5);
            assert(s.steps[0].kind == SchedStep::kRemap && step_matches_t2d(s.steps[0], 3, B));
            assert(s.steps[0].k_ax[0] == 0 && s.steps[0].k_ax[1] == 2 && s.steps[0].k_ax[2] == 1);
            assert(s.steps[0].out_ext[0] == 17 && s.steps[0].out_ext[1] == 13 && s.steps[0].out_ext[2] == 72);
            assert(s.steps[0].maps[2].size() == 72);
            assert(s.steps[1].kind == SchedStep::kFft && s.steps[1].in_place);
            assert(s.steps[1].fft.loops == 1 && s.steps[1].fft.stride == 1 && s.steps[1].fft.howmany == int(B * 17 * 13));
            assert(s.steps[2].kind == SchedStep::kRemap && step_matches_t2d(s.steps[2], 3, B));
            assert(s.steps[2].k_ax[0] == 0 && s.steps[2].k_ax[1] == 1 && s.steps[2].k_ax[2] == 2);
            assert(s.steps[2].out_ext[0] == 17 && s.steps[2].out_ext[1] == 31 && s.steps[2].out_ext[2] == 13);
            assert(s.steps[2].maps[1].size() == 31);
        }

        // 4) d=3 [0,0,1] unpruned rank=2 FFT run
        {
            PlanSchedule s;
            std::string err;
            const int64_t B = 8;
            bool ok = run_sched({24, 20, 32}, {24, 20, 17}, {24, 20, 32},
                                {0, 0, 1}, {0, 0, 0}, {0, 0, 1}, {-1, 2},
                                {1.0, 1.0, 1.0}, B, &s, &err);
            assert(ok && err.empty());
            assert(s.steps.size() == 4);
            assert(s.steps[0].kind == SchedStep::kRemap && step_matches_t2d(s.steps[0], 3, B));
            assert(s.steps[0].k_ax[0] == 2 && s.steps[0].k_ax[1] == 0 && s.steps[0].k_ax[2] == 1);
            assert(s.steps[0].out_ext[0] == 17 && s.steps[0].out_ext[1] == 24 && s.steps[0].out_ext[2] == 20);
            assert(s.steps[1].kind == SchedStep::kFft && s.steps[1].in_place);
            assert(s.steps[1].fft.rank == 2 && s.steps[1].fft.f0 == 1 && s.steps[1].fft.f1 == 2);
            assert(s.steps[1].fft.nn[0] == 24 && s.steps[1].fft.nn[1] == 20);
            assert(s.steps[1].fft.loops == 1 && s.steps[1].fft.stride == 1 && s.steps[1].fft.dist == 480);
            assert(s.steps[1].fft.howmany == int(B * 17));
            assert(s.steps[2].kind == SchedStep::kRemap && step_matches_t2d(s.steps[2], 3, B));
            assert(s.steps[2].k_ax[0] == 0 && s.steps[2].k_ax[1] == 1 && s.steps[2].k_ax[2] == 2);
            assert(s.steps[3].kind == SchedStep::kGemm && s.steps[3].axis == 2 && s.steps[3].dst_slot == -1);
        }

        // 5) d=3 [0,1,0] 2-run (a) unpruned and (b) with full-extent supports on both runs
        {
            PlanSchedule s;
            std::string err;
            const int64_t B = 8;
            bool ok = run_sched({24, 20, 18}, {24, 20, 18}, {24, 20, 18},
                                {0, 0, 0}, {0, 0, 0}, {0, 1, 0}, {-1, 1},
                                {1.0, 1.0, 1.0}, B, &s, &err);
            assert(ok && err.empty());
            assert(s.steps.size() == 5);
            assert(s.steps[0].kind == SchedStep::kRemap && step_matches_t2d(s.steps[0], 3, B));
            assert(s.steps[1].kind == SchedStep::kFft && s.steps[1].in_place && s.steps[1].fft.loops == 1 && s.steps[1].fft.nn[0] == 24);
            assert(s.steps[2].kind == SchedStep::kRemap && step_matches_t2d(s.steps[2], 3, B));
            assert(s.steps[3].kind == SchedStep::kFft && s.steps[3].in_place && s.steps[3].fft.loops == 1 && s.steps[3].fft.nn[0] == 18);
            assert(s.steps[4].kind == SchedStep::kGemm && s.steps[4].axis == 1 && s.steps[4].dst_slot == -1);

            // (b) Full-length supports on both FFT runs (has_in_prune=false -> monolithic !used_staged)
            PlanSchedule s2;
            err.clear();
            ok = run_sched({24, 20, 18}, {24, 20, 18}, {24, 20, 18},
                           {1, 0, 1}, {1, 0, 1}, {0, 1, 0}, {-1, 1},
                           {1.0, 1.0, 1.0}, B, &s2, &err);
            assert(ok && err.empty());
            assert(s2.steps.size() == 7);
            assert(s2.steps[0].kind == SchedStep::kRemap && s2.steps[0].maps[2].size() == 24 && step_matches_t2d(s2.steps[0], 3, B));
            assert(s2.steps[1].kind == SchedStep::kFft && s2.steps[1].in_place && s2.steps[1].fft.loops == 1);
            assert(s2.steps[2].kind == SchedStep::kRemap && s2.steps[2].maps[0].size() == 24 && step_matches_t2d(s2.steps[2], 3, B));
            assert(s2.steps[3].kind == SchedStep::kRemap && s2.steps[3].maps[2].size() == 18);
            assert(s2.steps[4].kind == SchedStep::kFft && s2.steps[4].in_place && s2.steps[4].fft.loops == 1);
            assert(s2.steps[5].kind == SchedStep::kRemap && s2.steps[5].maps[2].size() == 18);
            assert(s2.steps[6].kind == SchedStep::kGemm && s2.steps[6].axis == 1 && s2.steps[6].dst_slot == -1);
        }

        // 6) d=2 [0,1] with left > right > 1
        {
            PlanSchedule s;
            std::string err;
            const int64_t B = 64;
            bool ok = run_sched({72, 48}, {37, 25}, {72, 48},
                                {1, 1}, {0, 0}, {0, 1}, {-1, 1},
                                {1.0, 1.0}, B, &s, &err);
            assert(ok && err.empty());
            assert(s.steps.size() == 4);
            assert(s.steps[0].kind == SchedStep::kRemap && step_matches_t2d(s.steps[0], 2, B));
            assert(s.steps[0].k_ax[0] == 1 && s.steps[0].k_ax[1] == 0);
            assert(s.steps[0].out_ext[0] == 25 && s.steps[0].out_ext[1] == 72 && s.steps[0].maps[1].size() == 72);
            assert(s.steps[1].kind == SchedStep::kFft && s.steps[1].in_place);
            assert(s.steps[1].fft.loops == 1 && s.steps[1].fft.stride == 1 && s.steps[1].fft.howmany == int(B * 25));
            assert(s.steps[2].kind == SchedStep::kRemap && step_matches_t2d(s.steps[2], 2, B));
            assert(s.steps[2].k_ax[0] == 0 && s.steps[2].k_ax[1] == 1);
            assert(s.steps[3].kind == SchedStep::kGemm && s.steps[3].axis == 1 && s.steps[3].dst_slot == -1);
        }

        // 7) Edge / negative controls: batch=1, box=1, left*right > kIntMax, GATE fourier-plan-int32
        {
            // batch=1 stays non-transposed (loops == 1, no post_st)
            PlanSchedule s;
            std::string err;
            bool ok = run_sched({96, 48, 48}, {49, 25, 25}, {96, 48, 48},
                                {1, 1, 1}, {0, 0, 0}, {0, 1, 1}, {-1, 2, 1},
                                {1.0, 1.0, 1.0}, /*batch=*/1, &s, &err);
            assert(ok && err.empty());
            assert(s.steps.size() == 4);
            assert(s.steps[0].kind == SchedStep::kRemap && s.steps[0].k_ax[0] == 0 && s.steps[0].k_ax[1] == 1 && s.steps[0].k_ax[2] == 2);
            assert(s.steps[1].kind == SchedStep::kFft && s.steps[1].fft.f0 == 0 && s.steps[1].fft.loops == 1 && s.steps[1].fft.stride == 25 * 25);

            // box=1 stays non-transposed
            err.clear();
            ok = run_sched({1, 32, 32}, {1, 32, 32}, {1, 32, 32},
                           {0, 0, 0}, {0, 0, 0}, {0, 1, 1}, {-1, 2, 1},
                           {1.0, 1.0, 1.0}, /*batch=*/16, &s, &err);
            assert(ok && err.empty());
            assert(s.steps.size() == 3 && s.steps[0].kind == SchedStep::kFft && s.steps[0].fft.box == 1);

            // left*right > kIntMax avoids int32 overflow by falling back to strided path
            err.clear();
            ok = run_sched({96, 48, 48}, {96, 48, 48}, {96, 48, 48},
                           {0, 0, 0}, {0, 0, 0}, {0, 1, 1}, {-1, 2, 1},
                           {1.0, 1.0, 1.0}, /*batch=*/1000000LL, &s, &err);
            assert(ok && err.empty());
            assert(s.steps.size() == 3 && s.steps[0].kind == SchedStep::kFft);
            assert(s.steps[0].fft.f0 == 0 && s.steps[0].fft.stride == 48 * 48);
            assert(s.steps[0].fft.howmany == 1000000 && s.steps[0].fft.loops == 48 * 48);

            // GATE fourier-plan-int32 fires when left > kIntMax
            err.clear();
            ok = run_sched({96, 48, 48}, {96, 48, 48}, {96, 48, 48},
                           {0, 0, 0}, {0, 0, 0}, {0, 1, 1}, {-1, 2, 1},
                           {1.0, 1.0, 1.0}, kIntMax + 1, &s, &err);
            assert(!ok && err.find("GATE fourier-plan-int32") != std::string::npos);

            // GATE fourier-plan-int32 fires when box*right > kIntMax on non-transposed run (batch=1)
            err.clear();
            ok = run_sched({65536, 40000, 1}, {1, 1, 1}, {65536, 40000, 1},
                           {0, 0, 0}, {0, 0, 0}, {0, 1, 1}, {2, 1, -1},
                           {1.0, 1.0, 1.0}, /*batch=*/1, &s, &err);
            assert(!ok && err.find("GATE fourier-plan-int32") != std::string::npos);
        }
    }

    // --- fftw/fft_flat_k_ffi.cc INT_MAX guard ---
    {
        using namespace lorrax_ffi::mklfft;
        assert(!fits_fftw_int(0));
        assert(!fits_fftw_int(-5));
        assert(fits_fftw_int(1));
        assert(fits_fftw_int(INT_MAX));
        assert(!fits_fftw_int(static_cast<int64_t>(INT_MAX) + 1));

        // FlatKDispatch with T = INT_MAX + 1 must return kInvalidArgument (not int32 wrap)
        int64_t dims[2] = {1, static_cast<int64_t>(INT_MAX) + 1};
        XLA_FFI_Buffer xb{};
        xb.struct_size = XLA_FFI_Buffer_STRUCT_SIZE;
        xb.data = reinterpret_cast<void*>(0x1000);
        xb.dtype = XLA_FFI_DataType_C128;
        xb.rank = 2;
        xb.dims = dims;
        xla::ffi::AnyBuffer x(&xb);
        xla::ffi::AnyBuffer yv(&xb);
        xla::ffi::Result<xla::ffi::AnyBuffer> y(yv);
        auto e = FlatKDispatch(x, y, 1, 1, 1, 1, 1.0);
        assert(e.failure());
        assert(e.errc() == xla::ffi::ErrorCode::kInvalidArgument);

        // FlatKDispatch with empty trail T == 0 succeeds cleanly
        dims[1] = 0;
        auto e0 = FlatKDispatch(x, y, 1, 1, 1, 1, 1.0);
        assert(e0.success());
    }

    std::printf("W30A_HOST_GUARDS_OK\n");
    return 0;
}
""",
        encoding="utf-8",
    )
    exe_host = tmp_path / "test_w30a_host_guards"
    subprocess.run(
        [
            _CXX,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-parameter",
            "-fopenmp",
            "-DLORRAX_FFI_NO_CUDA=1",
            f"-isystem{jax_inc}",
            f"-I{_REPO}",
            f"-I{_CPP}",
            f"-I{_CPP / 'common'}",
            str(driver_host),
            "-o",
            str(exe_host),
        ],
        check=True,
    )
    res_host = subprocess.run([str(exe_host)], check=True, capture_output=True, text=True)
    assert "W30A_HOST_GUARDS_OK" in res_host.stdout

    # 2. cusolvermp/ctx.h RAII ContextStreamJoin + AsyncHostWsGuard + overflow helpers.
    stubs = tmp_path / "stubs"
    stubs.mkdir()
    (stubs / "cuda_runtime.h").write_text(
        r"""
#pragma once
#include <cstddef>
#include <cstdint>
enum cudaError_t { cudaSuccess = 0, cudaErrorInvalidValue = 1 };
using cudaError = cudaError_t;
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
enum cudaMemcpyKind { cudaMemcpyDeviceToDevice = 3 };
struct cuDoubleComplex { double x, y; };
struct MockCounters { int record_calls = 0; int wait_calls = 0; int mark_async_calls = 0; };
extern MockCounters g_cnt;
inline const char* cudaGetErrorString(cudaError_t) { return "err"; }
inline const char* cudaGetErrorName(cudaError_t) { return "cudaError"; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { ++g_cnt.record_calls; return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) { ++g_cnt.wait_calls; return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaMalloc(void**, size_t) { return cudaSuccess; }
inline cudaError_t cudaFree(void*) { return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
""",
        encoding="utf-8",
    )
    (stubs / "cublas_v2.h").write_text(
        r"""
#pragma once
#include <cuda_runtime.h>
typedef void* cublasHandle_t;
enum cublasStatus_t { CUBLAS_STATUS_SUCCESS = 0 };
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cublasPointerMode_t { CUBLAS_POINTER_MODE_HOST = 0 };
enum cudaDataType_t { CUDA_R_64F = 1, CUDA_C_64F = 5 };
using cudaDataType = cudaDataType_t;
inline cublasStatus_t cublasCreate(cublasHandle_t*) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasSetPointerMode(cublasHandle_t, cublasPointerMode_t) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasDgeam(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, const double*, const double*, int, const double*, const double*, int, double*, int) { return CUBLAS_STATUS_SUCCESS; }
inline cublasStatus_t cublasZgeam(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, const cuDoubleComplex*, int, cuDoubleComplex*, int) { return CUBLAS_STATUS_SUCCESS; }
""",
        encoding="utf-8",
    )
    (stubs / "cusolverMp.h").write_text(
        r"""
#pragma once
#include <cublas_v2.h>
typedef void* cusolverMpHandle_t;
typedef void* cusolverMpGrid_t;
typedef void* cusolverMpMatrixDescriptor_t;
enum cusolverStatus_t { CUSOLVER_STATUS_SUCCESS = 0 };
""",
        encoding="utf-8",
    )
    (stubs / "cublasmp.h").write_text(
        r"""
#pragma once
typedef void* cublasMpHandle_t;
typedef void* cublasMpGrid_t;
""",
        encoding="utf-8",
    )
    (stubs / "nccl.h").write_text(
        r"""
#pragma once
typedef void* ncclComm_t;
""",
        encoding="utf-8",
    )
    (stubs / "nvtx3").mkdir()
    (stubs / "nvtx3" / "nvToolsExt.h").write_text(
        r"""
#pragma once
inline void nvtxRangePushA(const char*) {}
inline void nvtxRangePop() {}
""",
        encoding="utf-8",
    )
    driver_mp = tmp_path / "test_w30a_mp_raii.cc"
    driver_mp.write_text(
        r"""
#include <cassert>
#include <cstdio>
#include <limits>
#include "src/ffi/cpp/cusolvermp/ctx.h"

MockCounters g_cnt;

namespace lorrax_ffi::cusolvermp {
cudaError_t mark_host_workspace_async_locked(LorraxCusolverMpCtx* ctx) {
    (void)ctx;
    ++g_cnt.mark_async_calls;
    return cudaSuccess;
}
cudaError_t transpose_inplace_square_f64(int64_t, double*, cudaStream_t) { return cudaSuccess; }
cudaError_t transpose_inplace_square_c128(int64_t, std::complex<double>*, cudaStream_t) { return cudaSuccess; }
}

int main() {
    using namespace lorrax_ffi::cusolvermp;
    // Overflow checks
    size_t out = 0;
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    assert(!checked_add(kMax, size_t(1), &out));
    assert(checked_add(size_t(10), size_t(20), &out) && out == 30);
    assert(!checked_mul(kMax / 2 + 1, size_t(2), &out));
    assert(checked_mul(size_t(7), size_t(6), &out) && out == 42);
    assert(!checked_align_up(kMax, size_t(256), &out));
    assert(checked_align_up(size_t(257), size_t(256), &out) && out == 512);
    assert(align256(kMax) == kMax);

    // ContextStreamJoin + AsyncHostWsGuard fire automatically on early error return
    LorraxCusolverMpCtx ctx{};
    ctx.stream = reinterpret_cast<cudaStream_t>(0x1);
    ctx.ev_xla_in = reinterpret_cast<cudaEvent_t>(0x2);
    ctx.ev_ctx_out = reinterpret_cast<cudaEvent_t>(0x3);
    auto simulated_early_error = [&]() -> xla::ffi::Error {
        ContextStreamJoin join(reinterpret_cast<cudaStream_t>(0x4), &ctx, "test_op");
        auto e = join.start();
        assert(e.success());
        AsyncHostWsGuard ws_guard(&ctx);
        ws_guard.mark_active();
        // Simulate mid-loop failure returning early without calling join.finish():
        return xla::ffi::Error(xla::ffi::ErrorCode::kInternal, "boom");
    };
    auto err = simulated_early_error();
    assert(err.failure());
    // start(): 1 record + 1 wait; ~ContextStreamJoin(): 1 record + 1 wait => 2 each!
    assert(g_cnt.record_calls == 2);
    assert(g_cnt.wait_calls == 2);
    assert(g_cnt.mark_async_calls == 1);

    // transpose_tile_inplace rejects n < 0
    auto te = transpose_tile_inplace<double>(&ctx, -1, nullptr);
    assert(te.failure() && te.errc() == xla::ffi::ErrorCode::kInvalidArgument);

    std::printf("W30A_MP_RAII_OK\n");
    return 0;
}
""",
        encoding="utf-8",
    )
    exe_mp = tmp_path / "test_w30a_mp_raii"
    subprocess.run(
        [
            _CXX,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-parameter",
            f"-isystem{jax_inc}",
            f"-isystem{stubs}",
            f"-I{_REPO}",
            f"-I{_CPP}",
            f"-I{_CPP / 'common'}",
            str(driver_mp),
            "-o",
            str(exe_mp),
        ],
        check=True,
    )
    res_mp = subprocess.run([str(exe_mp)], check=True, capture_output=True, text=True)
    assert "W30A_MP_RAII_OK" in res_mp.stdout

