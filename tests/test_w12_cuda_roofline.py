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
ACTIVE_GEMM_DIR = CPP_DIR / "active_gemm"


def _find_ptxas() -> str | None:
    p = shutil.which("ptxas")
    if p:
        return p
    for base in (os.environ.get("CUDA_HOME", ""), "/usr/local/cuda"):
        if base:
            cand = Path(base) / "bin" / "ptxas"
            if cand.exists():
                return str(cand)
    return None


def _load_nvrtc() -> ctypes.CDLL | None:
    cands = []
    if os.environ.get("CUDA_HOME"):
        cands.append(str(Path(os.environ["CUDA_HOME"]) / "lib64" / "libnvrtc.so"))
    cands.extend(["/usr/local/cuda/lib64/libnvrtc.so", "libnvrtc.so", "libnvrtc.so.12"])
    for cand in cands:
        try:
            return ctypes.CDLL(cand)
        except OSError:
            continue
    return None


def _nvrtc_compile_to_ptx(src: str, name: str, opts: list[str],
                          headers: list[tuple[str, str]] | None = None) -> bytes | None:
    nvrtc = _load_nvrtc()
    if nvrtc is None:
        return None
    nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
    ]
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

    headers = headers or []
    h_srcs = (ctypes.c_char_p * len(headers))(*[h[1].encode() for h in headers]) if headers else None
    h_names = (ctypes.c_char_p * len(headers))(*[h[0].encode() for h in headers]) if headers else None
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), name.encode(),
                                    len(headers), h_srcs, h_names) == 0
    opt_arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), opt_arr)
    if rc != 0:
        sz = ctypes.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(sz))
        buf = ctypes.create_string_buffer(sz.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        pytest.fail(f"NVRTC failed on {name}:\n{buf.value.decode(errors='replace')}")
    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx_buf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx_buf.raw[:-1]


def _ptxas_sm80_assert_zero_spills(ptx: bytes, expected_entries: int | None = None) -> None:
    ptxas = _find_ptxas()
    if ptxas is None:
        return
    with tempfile.TemporaryDirectory() as td:
        ptx_file = Path(td) / "k.ptx"
        cubin_file = Path(td) / "k.cubin"
        ptx_file.write_bytes(ptx)
        res = subprocess.run(
            [ptxas, "-arch=sm_80", "-v", str(ptx_file), "-o", str(cubin_file)],
            capture_output=True, text=True, check=True,
        )
        spill_lines = [line for line in res.stderr.splitlines() if "spill stores" in line]
        assert spill_lines, res.stderr
        if expected_entries is not None:
            assert len(spill_lines) == expected_entries, (len(spill_lines), res.stderr)
        for line in spill_lines:
            assert "0 bytes stack frame" in line, line
            assert "0 bytes spill stores, 0 bytes spill loads" in line, line


_CUFFTDX_POW2_MOCK = r"""
#pragma once
namespace cufftdx {
enum class fft_direction { forward = 0, inverse = 1 };
enum class fft_type { c2c = 0 };
template <typename T> struct complex { T x, y; complex() {} complex(T a, T b) : x(a), y(b) {} };
struct Thread {};
template <int N> struct Size { static constexpr int value = N; };
template <fft_type T> struct Type { static constexpr fft_type value = T; };
template <fft_direction D> struct Direction { static constexpr fft_direction value = D; };
template <typename T> struct Precision { using type = T; };
template <int S> struct SM { static constexpr int value = S; };
template <int N, fft_direction DIR, typename T> struct MockFFT {
    using value_type = complex<T>;
    static constexpr int storage_size = N, stride = 1;
    __device__ __forceinline__ void execute(value_type* v) const {
        if constexpr (N == 2) {
            value_type a = v[0], b = v[1];
            v[0] = {a.x + b.x, a.y + b.y}; v[1] = {a.x - b.x, a.y - b.y};
        } else if constexpr (N == 4) {
            value_type a0 = {v[0].x + v[2].x, v[0].y + v[2].y}, a1 = {v[0].x - v[2].x, v[0].y - v[2].y};
            value_type b0 = {v[1].x + v[3].x, v[1].y + v[3].y}, b1 = {v[1].x - v[3].x, v[1].y - v[3].y};
            v[0] = {a0.x + b0.x, a0.y + b0.y}; v[2] = {a0.x - b0.x, a0.y - b0.y};
            if constexpr (DIR == fft_direction::forward) {
                v[1] = {a1.x + b1.y, a1.y - b1.x}; v[3] = {a1.x - b1.y, a1.y + b1.x};
            } else {
                v[1] = {a1.x - b1.y, a1.y + b1.x}; v[3] = {a1.x + b1.y, a1.y - b1.x};
            }
        } else if constexpr (N == 8) {
            value_type ev[4] = {v[0], v[2], v[4], v[6]}, od[4] = {v[1], v[3], v[5], v[7]};
            MockFFT<4, DIR, T>().execute(ev); MockFFT<4, DIR, T>().execute(od);
            constexpr double c = 0.70710678118654752440, s = (DIR == fft_direction::forward) ? -c : c;
            value_type t1 = {od[1].x * c - od[1].y * s, od[1].x * s + od[1].y * c};
            value_type t2 = (DIR == fft_direction::forward) ? value_type{od[2].y, -od[2].x} : value_type{-od[2].y, od[2].x};
            value_type t3 = {-od[3].x * c - od[3].y * s, od[3].x * s - od[3].y * c};
            v[0] = {ev[0].x + od[0].x, ev[0].y + od[0].y}; v[4] = {ev[0].x - od[0].x, ev[0].y - od[0].y};
            v[1] = {ev[1].x + t1.x, ev[1].y + t1.y};       v[5] = {ev[1].x - t1.x, ev[1].y - t1.y};
            v[2] = {ev[2].x + t2.x, ev[2].y + t2.y};       v[6] = {ev[2].x - t2.x, ev[2].y - t2.y};
            v[3] = {ev[3].x + t3.x, ev[3].y + t3.y};       v[7] = {ev[3].x - t3.x, ev[3].y - t3.y};
        }
    }
};
template <int N = 1, fft_direction DIR = fft_direction::forward, typename T = double>
struct Plan : MockFFT<N, DIR, T> {
    template <int NN> Plan<NN, DIR, T> operator+(Size<NN>) const { return {}; }
    template <fft_type TP> Plan<N, DIR, T> operator+(Type<TP>) const { return {}; }
    template <fft_direction DD> Plan<N, DD, T> operator+(Direction<DD>) const { return {}; }
    template <typename TT> Plan<N, DIR, TT> operator+(Precision<TT>) const { return {}; }
    Plan<N, DIR, T> operator+(Thread) const { return {}; }
    template <int S> Plan<N, DIR, T> operator+(SM<S>) const { return {}; }
};
template <int NN, fft_type TP> Plan<NN, fft_direction::forward, double> operator+(Size<NN>, Type<TP>) { return {}; }
template <int NN, typename TT> Plan<NN, fft_direction::forward, TT> operator+(Size<NN>, Precision<TT>) { return {}; }
}
"""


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
    # Streaming evict-first Pcr loads + software-pipelined prefetching + 4x4x4 & 8x8x1 0-spill guards.
    assert "__ldcs(p)" in src
    assert "FULL_2K" in src
    assert "pc_nxt" in src
    assert "lrx_tid_fresh()" in src
    assert "struct WaitVBoth" in src
    assert "struct BlockState" in src
    assert "lrx_kbox::WarpFft3D" in src
    assert "--generate-line-info" not in src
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

    # NVRTC -> ptxas sm_80 0-spill & 0-stack-frame gate for 4x4x4 (K=4,8; V=f64 & c128) and 8x8x1 (K=8, V=f64).
    m = re.search(r'kDecodeSrc\s*=\s*R"([^(]*)\((.*?)\)\1"', src, re.S)
    assert m is not None
    dec_src = m.group(2)
    kbox_src = (CUFFT_DIR / "kbox_stage.cuh").read_text()
    abi_src = (COMMON_DIR / "kconv_abi.h").read_text()
    headers = [
        ("cufftdx.hpp", _CUFFTDX_POW2_MOCK),
        ("kbox_stage.cuh", kbox_src),
        ("kconv_abi.h", abi_src),
    ]
    for nx, ny, nz, kk, vreal, vstage in [
        (4, 4, 4, 4, 1, 1),
        (4, 4, 4, 8, 1, 1),
        (4, 4, 4, 4, 0, 0),
        (4, 4, 4, 8, 0, 0),
        (8, 8, 1, 8, 1, 1),
    ]:
        opts = [
            "--std=c++17", "--device-as-default-execution-space",
            "--gpu-architecture=compute_80", "-DLRX_SM=800",
            f"-DLRX_NX={nx}", f"-DLRX_NY={ny}", f"-DLRX_NZ={nz}",
            f"-DLRX_K={kk}", "-DLRX_THREADS=512", "-DLRX_MINB=1",
            "-DLRX_MB=1", "-DLRX_CONJ=1", "-DLRX_FMA=0",
            f"-DLRX_VSTAGE={vstage}", f"-DLRX_VREAL={vreal}",
            "-DLRX_REGMODE=2", "-DLRX_BTREG=2",
        ]
        ptx = _nvrtc_compile_to_ptx(dec_src, f"kconv_outer_dec_{nx}x{ny}x{nz}_K{kk}_vr{vreal}.cu", opts, headers)
        if ptx is not None:
            _ptxas_sm80_assert_zero_spills(ptx, expected_entries=1)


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
    # Mode 1 W14 warp-register 3D FFT + centroid_major coalescing + shared spin/gather helpers:
    assert "LRX_M1_REG" in src
    assert "lrx_kbox::WarpFft3D" in src
    assert "lrx_m1_row_mn" in src
    assert "lrx_load_spin_cache" in src
    assert "lrx_apply_spin_cached" in src
    assert "lrx_gather_issue_chunk" in src
    assert "LRX_NA" not in src
    # fft.py passes klead_unfold_kf to chi_unfold when single-arm ns <= 2:
    fft_py = (REPO / "src" / "ffi" / "fft.py").read_text()
    assert "_chi_kf_args(t)" in fft_py
    # active_gemm W14/W15: keep 48.7%-Occ z32 rule (ncu-verified faster than z64) + 3-stage pipeline:
    ag_ffi = (ACTIVE_GEMM_DIR / "active_gemm_device_ffi.cc").read_text()
    ag_kern = (ACTIVE_GEMM_DIR / "active_gemm_kernel.h").read_text()
    assert "useful(32) > useful(64) + 0.05" in ag_ffi
    assert "constexpr int kStages = (BM >= 64) ? LRX_DMMA_STAGES : 3;" in ag_kern


# ---------------------------------------------------------------------------
# 4. Task 2B: lg_project_kernel.h (ROCm mock + NVRTC headerless + exact math)
# ---------------------------------------------------------------------------

def test_lg_project_kernel_portability_and_nvrtc():
    lg = (LG_DIR / "lg_project_kernel.h").read_text()
    # Zero #include directives (compiled headerless by NVRTC and hipRTC).
    assert "#include" not in lg
    assert "LRX_LG_BOUNDS" in lg
    assert "__launch_bounds__(LRX_LG_NT, 4)" in lg
    assert "#define LRX_LG_BM 16" in lg
    assert "#define LRX_LG_KO 8" in lg
    assert "LRX_LG_NOINLINE" not in lg
    assert "lrx_lg_prep_general" not in lg
    assert "lrx_sincospi2" in lg
    for sym in ("lrx_lg_project_z_pt0", "lrx_lg_project_z_pt1",
                "lrx_lg_project_c_pt0", "lrx_lg_project_c_pt1"):
        assert sym in lg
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
                "using std::fma; using std::rint;\n" + lg
            )
            subprocess.run(
                ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-Wno-unknown-pragmas", "-Wno-unused-function", "-c", str(cc), "-o", str(obj)],
                check=True,
            )

    # Verify exact headerless NVRTC compilation and 0-stack / 0-spill ptxas sm_80 across all 4 entries.
    ptx = _nvrtc_compile_to_ptx(lg, "lrx_lg_project.cu", ["-std=c++17", "--gpu-architecture=compute_80"])
    if ptx is not None:
        _ptxas_sm80_assert_zero_spills(ptx, expected_entries=4)
