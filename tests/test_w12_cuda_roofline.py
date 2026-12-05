"""Wave 12 Lane 2 tests: CUDA roofline optimizations, dead-handler pruning, and zero-export shared FFI headers."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

REPO = Path(__file__).resolve().parents[1]
CPP_DIR = REPO / "src" / "ffi" / "cpp"
COMMON_DIR = CPP_DIR / "common"
CUFFT_DIR = CPP_DIR / "cufft"
HIPFFT_DIR = CPP_DIR / "hipfft"
KDFT_DIR = CPP_DIR / "kdft"
LG_DIR = CPP_DIR / "lg_project"


# ---------------------------------------------------------------------------
# 1. Shared Zero-Export FFI Common Headers (kconv_abi.h & fourier_plan_common.h)
# ---------------------------------------------------------------------------

def test_kconv_abi_header_pure_pod_and_zero_exports():
    abi = (COMMON_DIR / "kconv_abi.h").read_text()
    # Zero vendor or STL #include directives allowed in pure-POD RTC-shared header.
    assert not any(line.lstrip().startswith("#include") for line in abi.splitlines())
    for struct_name in (
        "struct ParentTables", "struct PlaneTab", "struct UnfoldTab", "struct M7Extra",
        "struct LorentzTab", "struct RowGeo", "struct ChiArgs", "struct PlaneGather",
        "struct OuterGeo", "struct DecodeGeo",
    ):
        assert struct_name in abi
    assert "static_assert(sizeof(" in abi

    if shutil.which("g++") is None or shutil.which("nm") is None:
        pytest.skip("g++/nm not available")
    with tempfile.TemporaryDirectory() as td:
        cc = Path(td) / "abi_check.cc"
        obj = Path(td) / "abi_check.o"
        cc.write_text(f'#include "{COMMON_DIR / "kconv_abi.h"}"\n'
                      "using namespace lorrax_ffi::kconv_abi;\n"
                      "static_assert(sizeof(ParentTables) == 96);\n"
                      "static_assert(sizeof(ChiArgs) == 208);\n"
                      "static_assert(sizeof(OuterGeo) == 88);\n"
                      "static_assert(sizeof(DecodeGeo) == 160);\n")
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-c", str(cc), "-o", str(obj)], check=True)
        nm_out = subprocess.check_output(["nm", "-g", "--defined-only", str(obj)], text=True).strip()
        assert nm_out == "", f"kconv_abi.h must export 0 symbols, got:\n{nm_out}"


def test_kconv_abi_wired_in_cmake_and_host_device_sources():
    cmake = (CPP_DIR / "CMakeLists.txt").read_text()
    assert cmake.count("generated/kconv_abi_src.h") == 2, "must generate kconv_abi_src.h on both CUDA and ROCm"
    assert (COMMON_DIR / "kconv_abi_src.h.in").exists()

    for path in (CUFFT_DIR / "kconv_outer_cuda_ffi.cc", CUFFT_DIR / "kconv_mathdx_cuda_ffi.cc"):
        txt = path.read_text()
        assert '#include "../common/kconv_abi.h"' in txt
        assert '#include "kconv_abi_src.h"' in txt
        assert '#include "kconv_abi.h"' in txt
        assert "kconv_abi_src::kHeaderName" in txt

    pg = (KDFT_DIR / "plane_gather_ffi.cc").read_text()
    assert '#include "../common/kconv_abi.h"' in pg
    assert "using lorrax_ffi::kconv_abi::PlaneGather;" in pg
    assert "struct PlaneGather {" not in pg


def test_fourier_plan_common_math_and_zero_exports():
    hdr = (COMMON_DIR / "fourier_plan_common.h").read_text()
    inc_lines = [line for line in hdr.splitlines() if line.lstrip().startswith("#include")]
    for line in inc_lines:
        for forbidden in ("cuda", "cuComplex", "cufft", "hip", "rocblas", "hipfft"):
            assert forbidden not in line.lower(), f"vendor header leak in fourier_plan_common.h: {line}"

    rocm = (HIPFFT_DIR / "fourier_plan_rocm_ffi.cc").read_text()
    assert '#include "../common/fourier_plan_common.h"' in rocm
    assert "RTLD_NOLOAD" in rocm, "ROCm RTLD_NOLOAD closure must be preserved"
    assert "static bool fits_int(" not in rocm
    assert "static inline void fill_fast_div32(" not in rocm

    cuda_ffi = (CUFFT_DIR / "fourier_plan_cuda_ffi.cc").read_text()
    assert "static bool fits_int(" not in cuda_ffi
    assert "fourier_plan_common::fourier_matrix<cuDoubleComplex>" in cuda_ffi

    if shutil.which("g++") is None or shutil.which("nm") is None:
        pytest.skip("g++/nm not available")
    with tempfile.TemporaryDirectory() as td:
        cc = Path(td) / "fp_test.cc"
        obj = Path(td) / "fp_obj.o"
        exe = Path(td) / "fp_test"
        cc.write_text(f"""
#include "{COMMON_DIR / "fourier_plan_common.h"}"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace lorrax_ffi::fourier_plan_common;
struct Z {{ double x, y; }};
static uint32_t umulhi(uint32_t a, uint32_t b) {{
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}}
int main() {{
    assert(fits_int({{0, 1, kIntMax}}));
    assert(!fits_int({{0, kIntMax + 1}}));
    assert(!fits_int({{-1, 5}}));
    const int64_t e[3] = {{3, 5, 7}};
    assert(prod(e, 3) == 105);
    // Exact Granlund-Montgomery fast-divmod test across primes, powers of 2, and large dividends.
    for (uint32_t d : {{1u, 2u, 3u, 5u, 7u, 16u, 37u, 1000u, 65537u}}) {{
        FastDiv32 fd = make_fast_div32(d);
        for (uint32_t x : {{0u, 1u, d - 1u, d, d + 1u, 1234567u, 0xfffffffeU, 0xffffffffU}}) {{
            uint32_t t = umulhi(fd.mul, x);
            uint32_t q = (t + ((x - t) >> fd.sh1)) >> fd.sh2;
            uint32_t r = x - q * fd.d;
            assert(q == x / d && r == x % d);
        }}
    }}
    RemapShape sh{{}}; sh.d = 3; sh.out_ext[0] = 4; sh.out_ext[1] = 6; sh.out_ext[2] = 9;
    fill_fast_div32(sh, 4LL * 6 * 9);
    assert(sh.fd_d[0] == 4u && sh.fd_d[1] == 6u && sh.fd_d[2] == 9u);
    fill_fast_div32(sh, 0x100000000LL);
    assert(sh.fd_d[0] == 0u);  // > 2^32 triggers 64-bit fallback sentinel
    // Exact Fourier matrix parity.
    const int64_t o[3] = {{0, 2, 5}}, in[2] = {{1, 4}};
    auto M = fourier_matrix<Z>(7, o, 3, in, 2, -1, 0.5);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 2; ++c) {{
            double ang = -2.0 * kPi * double((o[r] * in[c]) % 7) / 7.0;
            assert(std::abs(M[r * 2 + c].x - 0.5 * std::cos(ang)) < 1e-14);
            assert(std::abs(M[r * 2 + c].y - 0.5 * std::sin(ang)) < 1e-14);
        }}
    return 0;
}}
""")
        # Verify zero exported symbols in a TU that only includes the header.
        hdr_cc = Path(td) / "hdr_only.cc"
        hdr_cc.write_text(f'#include "{COMMON_DIR / "fourier_plan_common.h"}"\n')
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-c", str(hdr_cc), "-o", str(obj)], check=True)
        nm_out = subprocess.check_output(["nm", "-g", "--defined-only", str(obj)], text=True).strip()
        assert nm_out == "", f"fourier_plan_common.h must export 0 symbols, got:\n{nm_out}"

        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                        str(cc), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


# ---------------------------------------------------------------------------
# 2. Task 1: kconv_outer_cuda_ffi.cc Roofline & bse_stack_matvec.py _AB Hoist
# ---------------------------------------------------------------------------

def test_kconv_outer_roofline_invariants():
    src = (CUFFT_DIR / "kconv_outer_cuda_ffi.cc").read_text()
    # Non-volatile lrx_dmma (preserves "+d" operand dependency without pinning loads).
    assert 'asm volatile("mma.sync.aligned.m8n8k4' not in src
    assert src.count('asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64') == 2
    # Streaming evict-first Pcr loads + software-pipelined prefetching + 8x8x1 0-spill guards.
    assert "__ldcs(p)" in src
    assert "FULL_2K" in src
    assert "pc_nxt" in src
    assert "lrx_tid_fresh()" in src
    assert "struct WaitVBoth" in src
    assert "const double2* const pb_k0 =" in src
    # BT_REG=2 unlocked for 8x8x1 MB=1 (kw*mb == 4 <= 4).
    assert "max_axis == 8 && kw * mb > 4" in src
    # 3-level vstage with dual V slots for na == 1 and smem_1v for na >= 2.
    assert "LRX_VSTAGE >= 2" in src
    assert "const int launch_smem = (na == 1) ? k->smem : k->smem_1v;" in src

    # Verify SMEM budget math on A100 (166,912 B) and H100 (232,448 B):
    for nk, vreal, optin, expect_vs in [
        (64, 1, 166912, 1),   # 4^3 / 8x8x1 f64 on A100: 133,120 + 32,768 = 165,888 <= 166,912
        (64, 1, 232448, 2),   # 4^3 / 8x8x1 f64 on H100: 133,120 + 65,536 = 198,656 <= 232,448
        (32, 1, 166912, 2),   # 4x4x2 f64 on A100: 67,584 + 32,768 = 100,352 <= 166,912
        (8,  0, 166912, 2),   # 2^3 c128 on A100: fits 2 V slots
    ]:
        rs = nk | 1
        vrs = nk if nk > 8 else (nk | 1)
        ve = 8 if vreal else 16
        smem2 = 2 * 64 * rs * 16
        slot = 64 * vrs * ve
        vs = 2 if smem2 + 2 * slot + 16 <= optin else (1 if smem2 + slot + 16 <= optin else 0)
        assert vs == expect_vs


@pytest.mark.parametrize("n_v,n_c", [(4, 8), (4, 4), (6, 4), (3, 5)])
def test_fused_block_batch_AB_parity_and_hoist(n_v, n_c):
    from bse.bse_stack_matvec import _fused_block_batch_AB

    rng = np.random.default_rng(123 + n_v * 17 + n_c)
    bt, nk, ns, bm, bn = 3, 6, 2, 5, 4

    def rnd(shape):
        return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))

    psi_c_X = rnd((nk, n_c, ns, bm))
    psi_v_X = rnd((nk, n_v, ns, bm))
    psi_v_Y = rnd((nk, n_v, ns, bn))
    psi_c_Y = rnd((nk, n_c, ns, bn))
    X_b = rnd((bt, n_c, n_v, nk))
    Xb_b = rnd((bt, n_c, n_v, nk))
    s_b = jnp.asarray(rng.choice([-1.0, 1.0], size=(bt,)))
    W_ij = rnd((nk, bm, bn))

    # Minimal mock of fused=(prep, apply) executing the exact outer-product k-conv + decode math.
    seen_calls = []

    class MockApply:
        def prep_r(self, R):
            return ("TILED_R", R)

        def prep_l(self, L):
            return ("TILED_L", L)

        def __call__(self, L, R, W, pc_t, *, conj_r=False, r_tiled=False, l_tiled=False):
            seen_calls.append(dict(r_tiled=r_tiled, l_tiled=l_tiled,
                                   L_ndim=(L[1].ndim if l_tiled else L.ndim),
                                   R_ndim=(R[1].ndim if r_tiled else R.ndim)))
            L_arr = L[1] if l_tiled else L
            R_arr = R[1] if r_tiled else R
            if r_tiled:
                R_arr = jnp.broadcast_to(R_arr[None], (bt,) + R_arr.shape)
            elif R_arr.ndim == 4:
                R_arr = jnp.broadcast_to(R_arr[None], (bt,) + R_arr.shape)
            if l_tiled:
                L_arr = jnp.broadcast_to(L_arr[None], (bt,) + L_arr.shape)
            elif L_arr.ndim == 4:
                L_arr = jnp.broadcast_to(L_arr[None], (bt,) + L_arr.shape)
            if conj_r:
                R_arr = jnp.conj(R_arr)
            # T[b, k, t, M, s, N] = sum_K L[b, k, t, M, K] * R[b, k, K, s, N]
            T = jnp.einsum("bktMK,bkKsN->bktMsN", L_arr, R_arr)
            # Apply W[k, M, N] directly in k-space (linear mock for exact algebra check)
            U = T * W[None, :, None, :, None, :]
            # Decode with conj(pc_t) where pc_t = psi_c_X (nk, n_c, ns, bm)
            return jnp.einsum("bktMsN,kctM->bkcsN", U, jnp.conj(pc_t))

    apply = MockApply()
    fused = (lambda x: x, apply)

    # Direct reference: A term + s * B term separately.
    L_A_ref = jnp.einsum("kctM,bcvk->bktMv", psi_c_X, X_b)
    R_A_ref = jnp.conj(psi_v_Y)
    T_A = jnp.einsum("bktMv,kvsN->bktMsN", L_A_ref, R_A_ref)
    L_B_ref = jnp.einsum("kvtM,bcvk->bktMc", psi_v_X, Xb_b) * s_b[:, None, None, None, None]
    R_B_ref = jnp.conj(psi_c_Y)
    T_B = jnp.einsum("bktMc,kcsN->bktMsN", L_B_ref, R_B_ref)
    ref = jnp.einsum("bktMsN,kctM->bkcsN", (T_A + T_B) * W_ij[None, :, None, :, None, :], jnp.conj(psi_c_X))

    from jax.sharding import Mesh, PartitionSpec as P
    mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    in_specs = (P(), P(), P(), P(), P(), P(), P(), P())

    # Unhoisted call (inside shard_map because _rank_partial calls lax.pvary):
    def _run_plain(x_b, xb_b, sb, pcx, pvx, pvy, pcy, wij):
        return _fused_block_batch_AB(
            fused, (x_b, xb_b, sb), (pcx, pvx), (pvy, pcy), wij, pcx)

    out_plain = jax.shard_map(_run_plain, mesh=mesh, in_specs=in_specs, out_specs=P(), check_vma=False)(
        X_b, Xb_b, s_b, psi_c_X, psi_v_X, psi_v_Y, psi_c_Y, W_ij)
    np.testing.assert_allclose(np.asarray(out_plain), np.asarray(ref), rtol=1e-13, atol=1e-13)

    # Hoisted call when n_v == n_c (r_inv_ab): verifies 4-D inv_leg passed with r_tiled=True!
    if n_v == n_c:
        seen_calls.clear()

        def _run_hoist(x_b, xb_b, sb, pcx, pvx, pvy, pcy, wij):
            inv_r = apply.prep_r(jnp.concatenate([jnp.conj(pvy), jnp.conj(pcy)], axis=1))
            return _fused_block_batch_AB(
                fused, (x_b, xb_b, sb), (pcx, pvx), (pvy, pcy), wij, pcx, inv_leg=inv_r)

        out_hoist = jax.shard_map(_run_hoist, mesh=mesh, in_specs=in_specs, out_specs=P(), check_vma=False)(
            X_b, Xb_b, s_b, psi_c_X, psi_v_X, psi_v_Y, psi_c_Y, W_ij)
        np.testing.assert_allclose(np.asarray(out_hoist), np.asarray(ref), rtol=1e-13, atol=1e-13)
        assert seen_calls == [dict(r_tiled=True, l_tiled=False, L_ndim=5, R_ndim=4)]


# ---------------------------------------------------------------------------
# 3. Task 2: kconv_mathdx_cuda_ffi.cc (Mode 1/6/10, m7f, m11f/m11q, Dead Handler Pruning)
# ---------------------------------------------------------------------------

def test_dead_kconv_mathdx_handlers_deleted():
    src = (CUFFT_DIR / "kconv_mathdx_cuda_ffi.cc").read_text()
    fft_py = (REPO / "src" / "ffi" / "fft.py").read_text()
    dead_symbols = (
        "KConvMathdxKleadUnfoldCudaFfi",
        "KConvMathdxKleadLorentzCudaFfi",
        "KConvMathdxKleadUnfoldRowsCudaFfi",
        "KConvMathdxKleadUnfoldBlockCudaFfi",
        "KConvMathdxKleadLorentzRowsCudaFfi",
        "KConvMathdxKleadLorentzConjCudaFfi",
    )
    for sym in dead_symbols:
        assert sym not in src, f"dead FFI symbol {sym} still present in kconv_mathdx_cuda_ffi.cc"
        assert sym not in fft_py, f"dead FFI symbol {sym} still referenced in src/ffi/fft.py"

    # Mode 8 non-wparent arms pruned: only wparent remains.
    assert '#error "Mode 8 requires LRX_WA > 0 (wparent)"' in src
    assert "static ffi::Error KleadLorentzImpl(" not in src


def test_kconv_mathdx_roofline_upgrades_present():
    src = (CUFFT_DIR / "kconv_mathdx_cuda_ffi.cc").read_text()
    # Mode 1 & Mode 6 spill killer + fused dual-bank transform + carveout:
    assert "__launch_bounds__(256, LRX_PAIR_MINB)" in src
    assert "transform3_pair<fft_direction::inverse>(abank)" in src
    assert "if (diff == 0.0) return lrx_c2{1.0, 0.0};" in src
    assert "((mode == 1 || mode == 6) && prep.m1_carve > 0)" in src
    assert "lrx_ldcs_c2(" in src
    # Mode 10 barrier reduction:
    assert "if (STAGE && gn < groups) prep_foff(gn);" in src
    assert "if constexpr (!STAGE)" in src
    # m11f/m11q upgrades: NS in {1,2}, wait_prior<1>, 3-tier spin cache, optional lkf/rkf:
    assert "(NS == 1 || NS == 2)" in src
    assert "LRX_M11F_SMEM_SPIN" in src
    assert "static ffi::Error parse_chi_rest(" in src
    assert "if (chi_tt || chi_m11f) b.grid_cap = static_cast<long long>(dp.sms) * chi_minb;" in src
    # m7f mid_x multi-lane W_R hoist & DB unlock:
    assert "W_PER_LANE" in src
    assert "m7_threads == kThreads && m7_gitems <= 2 * kThreads" in src
    # fft.py passes klead_unfold_kf to chi_unfold when single-arm ns <= 2:
    fft_py = (REPO / "src" / "ffi" / "fft.py").read_text()
    assert "_chi_kf_args(t)" in fft_py


# ---------------------------------------------------------------------------
# 4. Task 2B: lg_project_kernel.h (ROCm mock + NVRTC headerless + exact math)
# ---------------------------------------------------------------------------

def test_lg_project_kernel_portability_and_nvrtc():
    lg = (LG_DIR / "lg_project_kernel.h").read_text()
    # Zero #include directives (compiled headerless by NVRTC and hipRTC).
    assert "#include" not in lg
    assert "LRX_LG_BOUNDS" in lg
    assert "__launch_bounds__(LRX_LG_NT, 3)" in lg
    assert "LRX_LG_NOINLINE" in lg
    assert "lrx_lg_prep_general(" in lg
    assert "if (mode == 4)" in lg
    assert "cp.async.ca.shared.global" in lg
    assert "lrx_ldg(" in lg
    assert "if ((w0 | w1 | w2) != 0)" in lg

    # Verify ROCm path compiles cleanly under g++ -Wall -Wextra -Werror (host mock).
    if shutil.which("g++") is not None:
        with tempfile.TemporaryDirectory() as td:
            cc = Path(td) / "lg_rocm.cc"
            obj = Path(td) / "lg_rocm.o"
            cc.write_text(
                "#include <cmath>\n#include <cstdint>\n"
                "struct dim3_ { unsigned x, y, z; };\n"
                "static dim3_ blockIdx{0,0,0}, threadIdx{0,0,0};\n"
                "#define __global__\n#define __device__\n#define __forceinline__ inline\n"
                "#define __shared__ static\n#define __launch_bounds__(...)\n"
                "static inline void __syncthreads() {}\n"
                "static inline void sincospi(double x, double* s, double* c) {"
                " *s = std::sin(3.14159265358979323846*x); *c = std::cos(3.14159265358979323846*x); }\n"
                "using std::fma;\n" + lg
            )
            subprocess.run(
                ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-Wno-unknown-pragmas", "-Wno-unused-function", "-c", str(cc), "-o", str(obj)],
                check=True,
            )

    # Verify exact headerless NVRTC compilation (and 0-spill ptxas sm_80) when CUDA is available.
    nvrtc_path = Path("/usr/local/cuda/lib64/libnvrtc.so")
    if nvrtc_path.exists():
        nvrtc = ctypes.CDLL(str(nvrtc_path))
        prog = ctypes.c_void_p()
        assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), lg.encode(), b"lrx_lg_project", 0, None, None) == 0
        opts = (ctypes.c_char_p * 2)(b"-std=c++17", b"--gpu-architecture=sm_80")
        rc = nvrtc.nvrtcCompileProgram(prog, 2, opts)
        if rc != 0:
            sz = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(sz))
            buf = ctypes.create_string_buffer(sz.value)
            nvrtc.nvrtcGetProgramLog(prog, buf)
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            pytest.fail(f"NVRTC failed on lg_project_kernel.h:\n{buf.value.decode()}")
        if shutil.which("ptxas") is not None:
            ptx_sz = ctypes.c_size_t()
            nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
            ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
            nvrtc.nvrtcGetPTX(prog, ptx_buf)
            with tempfile.TemporaryDirectory() as td:
                ptx_file = Path(td) / "lg.ptx"
                cubin_file = Path(td) / "lg.cubin"
                ptx_file.write_bytes(ptx_buf.raw[:-1])
                res = subprocess.run(
                    ["ptxas", "-arch=sm_80", "-v", str(ptx_file), "-o", str(cubin_file)],
                    capture_output=True, text=True, check=True,
                )
                spill_lines = [l for l in res.stderr.splitlines() if "spill stores" in l]
                assert spill_lines, res.stderr
                for line in spill_lines:
                    assert "0 bytes spill stores, 0 bytes spill loads" in line, line
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
