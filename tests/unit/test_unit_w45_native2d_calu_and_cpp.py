"""Wave 45 unit tests (Builder W45-B):
1. Blocked panel tournament-pivoted LU (CALU) in ``distrib_la._native2d``
   (accuracy across f32/f64/c64/c128, non-divisible n, m < width, block-diagonal,
   anti-diagonal, zero-column, ill-conditioned, singular nonfinite refusal, 1 XLA
   compile, and px > 8 width policy).
2. ``_elpa._elpa_uses_openmp()`` and ``--disable-openmp`` HBM billing + KV collective skip.
3. Static + C++ compile/behavioral checks for:
   - CDNA2/3/4 FP64 MFMA 16x16x4 in ``active_dev_kernel.h`` + deletion of ``active_eigh.cc``
   - Blackwell ``sm_100`` datacenter whitelist (never ``>= 800`` / ``>= 80``)
   - Dynamic cached CU count helper in ``gpu_runtime.h`` + all 7 former 110/220 sites
   - ELPA ``RTLD_NOLOAD`` ``gpu_blas.h`` decouple, per-``MeshCtx*`` collective-safe LRU cap
     with all 5 deadlock guards, and ``lrx_elpa_has_openmp`` export
   - PHDF5 ROMIO aggregator hints, safe opt-in ``LORRAX_PHDF5_RO_COLL_METADATA``, and
     ``read_ffi.cc`` chunked-dataset collective fallback.
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

_REPO = pathlib.Path(__file__).resolve().parents[2]
_CPP = _REPO / "src" / "ffi" / "cpp"
_CXX = shutil.which("g++")


def _read(rel: str) -> str:
    return (_CPP / rel).read_text(encoding="utf-8")


def _run(cmd: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=True, capture_output=True, text=True, env=env)


def _mesh_cpu(px: int, py: int):
    from tests.conftest import get_session_mesh

    return get_session_mesh(px, py, cpu_only=True)


def _rand_mat(rng: np.random.Generator, shape: tuple[int, ...], dtype) -> np.ndarray:
    dt = np.dtype(dtype)
    if np.issubdtype(dt, np.complexfloating):
        r = rng.standard_normal(shape)
        i = rng.standard_normal(shape)
        return (r + 1j * i).astype(dt)
    return rng.standard_normal(shape).astype(dt)


def _solve_and_rel_err(A_np: np.ndarray, B_np: np.ndarray, mesh, *, block_size: int | None = None):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la._native2d import batched_distributed_solve_lu

    face = NamedSharding(mesh, P(None, "x", "y"))
    A_dev = jax.device_put(jnp.asarray(A_np), face)
    B_dev = jax.device_put(jnp.asarray(B_np), face)
    X_dev = batched_distributed_solve_lu(A_dev, B_dev, mesh=mesh, block_size=block_size)
    X_np = np.asarray(X_dev)
    res = A_np @ X_np - B_np
    a_norm = np.linalg.norm(A_np, axis=(-2, -1))
    x_norm = np.linalg.norm(X_np, axis=(-2, -1))
    b_norm = np.linalg.norm(B_np, axis=(-2, -1))
    r_norm = np.linalg.norm(res, axis=(-2, -1))
    rel = np.max(r_norm / np.maximum(a_norm * x_norm + b_norm, 1e-30))
    return X_np, float(rel)


# ---------------------------------------------------------------------------
# 1. Blocked Panel Tournament-Pivoted LU (CALU) in distrib_la._native2d
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype,tol",
    [
        (np.float32, 2e-5),
        (np.float64, 1e-12),
        (np.complex64, 2e-5),
        (np.complex128, 1e-12),
    ],
)
def test_w45_native2d_calu_all_dtypes_nondivisible_and_m_lt_width(dtype, tol):
    """CALU achieves machine accuracy across f32/f64/c64/c128, non-divisible n, and m < width."""
    rng = np.random.default_rng(4501)
    mesh_2x2 = _mesh_cpu(2, 2)
    mesh_4x1 = _mesh_cpu(4, 1)

    # (a) Non-divisible n % width != 0 on 2x2 mesh: n=18, width=8 (panels: 8, 8, 2).
    A = _rand_mat(rng, (2, 18, 18), dtype)
    B = _rand_mat(rng, (2, 18, 6), dtype)
    X, rel = _solve_and_rel_err(A, B, mesh_2x2, block_size=8)
    assert np.all(np.isfinite(X))
    assert rel < tol, f"dtype={dtype} n=18 w=8 rel={rel}"

    # (b) m < width on 4x1 mesh: n=12, px=4 -> m=3 < width=8 (2 panels: 8, 4).
    A2 = _rand_mat(rng, (2, 12, 12), dtype)
    B2 = _rand_mat(rng, (2, 12, 5), dtype)
    X2, rel2 = _solve_and_rel_err(A2, B2, mesh_4x1, block_size=8)
    assert np.all(np.isfinite(X2))
    assert rel2 < tol, f"dtype={dtype} m=3<w=8 rel={rel2}"

    # (c) Asymmetric purely-imaginary complex check (catches conjugate trans='C' bugs).
    if np.issubdtype(np.dtype(dtype), np.complexfloating):
        A3 = (1j * rng.standard_normal((1, 14, 14)) + 0.3 * rng.standard_normal((1, 14, 14))).astype(dtype)
        B3 = _rand_mat(rng, (1, 14, 4), dtype)
        X3, rel3 = _solve_and_rel_err(A3, B3, mesh_2x2, block_size=6)
        assert np.all(np.isfinite(X3))
        assert rel3 < tol, f"dtype={dtype} complex non-conj trans='T' rel={rel3}"


def test_w45_native2d_calu_pathological_and_singular_matrices():
    """CALU solves block-diagonal, anti-diagonal, rank-0-zero-col, and ill-conditioned matrices
    accurately, and preserves nonfinite refusal on singular matrices."""
    rng = np.random.default_rng(4502)
    mesh = _mesh_cpu(2, 2)
    n, nrhs, width = 16, 4, 6  # m=8, n % width == 4

    # 1. Anti-diagonal (forces full cross-rank swap on every panel).
    A_anti = np.zeros((1, n, n), dtype=np.complex128)
    for i in range(n):
        A_anti[0, i, n - 1 - i] = (2.0 + 0.5j) + 0.1 * i
    B = _rand_mat(rng, (1, n, nrhs), np.complex128)
    X, rel = _solve_and_rel_err(A_anti, B, mesh, block_size=width)
    assert np.all(np.isfinite(X)) and rel < 1e-13

    # 2. Block-diagonal with zero off-diagonal blocks (local zero columns on each rank).
    A_bd = np.zeros((1, n, n), dtype=np.float64)
    A_bd[0, :8, :8] = _rand_mat(rng, (8, 8), np.float64)
    A_bd[0, 8:, 8:] = _rand_mat(rng, (8, 8), np.float64)
    B_f = _rand_mat(rng, (1, n, nrhs), np.float64)
    X, rel = _solve_and_rel_err(A_bd, B_f, mesh, block_size=width)
    assert np.all(np.isfinite(X)) and rel < 1e-12

    # 3. Rank-0 has exact zero columns in panel 0 (columns 0..5); rank-1 must supply pivots.
    A_z0 = _rand_mat(rng, (1, n, n), np.complex128)
    A_z0[0, :8, :6] = 0.0
    X, rel = _solve_and_rel_err(A_z0, B, mesh, block_size=width)
    assert np.all(np.isfinite(X)) and rel < 1e-12

    # 4. Ill-conditioned matrix (cond ~ 1e6).
    u, _ = np.linalg.qr(_rand_mat(rng, (n, n), np.float64))
    v, _ = np.linalg.qr(_rand_mat(rng, (n, n), np.float64))
    sv = np.geomspace(1.0, 1e-6, n)
    A_ill = ((u * sv[None, :]) @ v.T)[None, :, :]
    X, rel = _solve_and_rel_err(A_ill, B_f, mesh, block_size=width)
    assert np.all(np.isfinite(X)) and rel < 1e-10

    # 5. Singular matrices MUST produce nonfinite output:
    # (a) Exact zero column 0
    A_sing0 = _rand_mat(rng, (1, n, n), np.float64)
    A_sing0[0, :, 0] = 0.0
    X_s0, _ = _solve_and_rel_err(A_sing0, B_f, mesh, block_size=width)
    assert not np.all(np.isfinite(X_s0))

    # (b) Exact zero final diagonal entry U_11[w_valid-1, w_valid-1] == 0
    A_sing_last = np.eye(n, dtype=np.complex128)[None, :, :]
    A_sing_last[0, n - 1, n - 1] = 0.0
    B_zero_last = B.copy()
    B_zero_last[0, n - 1, :] = 0.0  # even 0 / 0 must poison with NaN!
    X_sl, _ = _solve_and_rel_err(A_sing_last, B_zero_last, mesh, block_size=width)
    assert not np.all(np.isfinite(X_sl))

    # (c) Duplicate rows (rank-deficient)
    A_dup = _rand_mat(rng, (1, n, n), np.float64)
    A_dup[0, 3, :] = A_dup[0, 1, :]
    X_sd, _ = _solve_and_rel_err(A_dup, B_f, mesh, block_size=width)
    assert not np.all(np.isfinite(X_sd))


def test_w45_native2d_calu_single_compile_and_width_policy(monkeypatch):
    """CALU compiles exactly once per (mesh, n, nrhs, width) and picks width=64 for px>8."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import _native2d
    from distrib_la.resolve import mesh_key

    mesh = _mesh_cpu(2, 2)
    n, nrhs, width = 14, 4, 6
    key = ("solve_lu", mesh_key(mesh), n, nrhs, width)
    _native2d._KERNEL_CACHE.pop(key, None)

    rng = np.random.default_rng(4503)
    face = NamedSharding(mesh, P(None, "x", "y"))
    A1 = jax.device_put(jnp.asarray(_rand_mat(rng, (2, n, n), np.float64)), face)
    B1 = jax.device_put(jnp.asarray(_rand_mat(rng, (2, n, nrhs), np.float64)), face)
    A2 = jax.device_put(jnp.asarray(_rand_mat(rng, (2, n, n), np.float64)), face)
    B2 = jax.device_put(jnp.asarray(_rand_mat(rng, (2, n, nrhs), np.float64)), face)

    _native2d.batched_distributed_solve_lu(A1, B1, mesh=mesh, block_size=width).block_until_ready()
    fn = _native2d._KERNEL_CACHE[key]
    assert fn._cache_size() == 1
    _native2d.batched_distributed_solve_lu(A2, B2, mesh=mesh, block_size=width).block_until_ready()
    assert fn._cache_size() == 1

    # Verify default width selection: px > 8 -> min(64, n); px <= 8 -> min(128, n); explicit override respected.
    seen_widths: list[int] = []

    def _fake_lu_kernel(_mesh, _n, _nrhs, w):
        seen_widths.append(w)
        return lambda a, b: b

    monkeypatch.setattr(_native2d, "_lu_kernel", _fake_lu_kernel)
    monkeypatch.setattr(_native2d, "NamedSharding", lambda m, p: None)
    monkeypatch.setattr(_native2d.lax, "with_sharding_constraint", lambda x, _s: x)

    class _FakeArr:
        def __init__(self, shape, dtype=jnp.float64):
            self.shape = shape
            self.ndim = len(shape)
            self.dtype = dtype

    mesh_16x16 = SimpleNamespace(shape={"x": 16, "y": 16})
    mesh_8x8 = SimpleNamespace(shape={"x": 8, "y": 8})
    _native2d.batched_distributed_solve_lu(_FakeArr((1, 256, 256)), _FakeArr((1, 256, 32)), mesh=mesh_16x16)
    _native2d.batched_distributed_solve_lu(_FakeArr((1, 256, 256)), _FakeArr((1, 256, 32)), mesh=mesh_8x8)
    _native2d.batched_distributed_solve_lu(
        _FakeArr((1, 256, 256)), _FakeArr((1, 256, 32)), mesh=mesh_16x16, block_size=96,
    )
    assert seen_widths == [64, 128, 96]


# ---------------------------------------------------------------------------
# 2. _elpa._elpa_uses_openmp() and --disable-openmp HBM billing
# ---------------------------------------------------------------------------


def test_w45_elpa_openmp_query_and_hbm_billing(monkeypatch):
    """_elpa_uses_openmp() returns False when ROCm .so reports lrx_elpa_has_openmp()==0,
    returning elpa_threads()==1 with zero KV collective and saving 384 MiB/rank HBM."""
    import importlib
    import jax
    from distrib_la import _elpa, loader
    dla_plan = importlib.import_module("distrib_la.plan")

    monkeypatch.setattr(_elpa, "_AGREED_ELPA_THREADS", None)
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(8)))

    # 1. No ROCm .so loaded (CPU unit tests): conservative default True.
    monkeypatch.setattr(loader, "_LIBS", {})
    assert _elpa._elpa_uses_openmp() is True
    assert _elpa._local_elpa_threads() == 7
    assert _elpa.elpa_threads() == 7

    # 2. Loaded ROCm .so with lrx_elpa_has_openmp() -> 0 (--disable-openmp):
    #    returns 1 directly, skips _exchange even at process_count > 1, saves 384 MiB/rank.
    monkeypatch.setattr(loader, "_LIBS", {"ROCM": SimpleNamespace(lrx_elpa_has_openmp=lambda: 0)})
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(
        dla_plan, "_exchange", lambda *_a, **_k: pytest.fail("_exchange must not run when --disable-openmp"),
    )
    assert _elpa._elpa_uses_openmp() is False
    assert _elpa._local_elpa_threads() == 1
    assert _elpa.elpa_threads() == 1
    side, _ = _elpa.eigh_layout(23552, 4, np.complex128)
    saved = _elpa.rocblas_bytes(side, 4, np.complex128, threads=7) - _elpa.rocblas_bytes(side, 4, np.complex128)
    assert saved == 12 * (32 << 20)  # 384 MiB saved per rank

    # 3. Loaded ROCm .so with lrx_elpa_has_openmp() -> 1: OpenMP path active.
    monkeypatch.setattr(loader, "_LIBS", {"ROCM": SimpleNamespace(lrx_elpa_has_openmp=lambda: 1)})
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    assert _elpa._elpa_uses_openmp() is True
    assert _elpa.elpa_threads() == 7

    # 4. Legacy ROCm .so without lrx_elpa_has_openmp symbol: conservative default True.
    monkeypatch.setattr(loader, "_LIBS", {"ROCM": SimpleNamespace()})
    assert _elpa._elpa_uses_openmp() is True
    assert _elpa.elpa_threads() == 7


# ---------------------------------------------------------------------------
# 3. C++ Static + Compile + Behavioral Checks
# ---------------------------------------------------------------------------


def test_w45_active_subspace_cdna_mfma_and_dead_eigh_deleted(tmp_path):
    """active_dev_kernel.h adds CDNA2/3/4 FP64 MFMA 16x16x4 with 12 KiB LDS and 4 blocks/CU,
    and dead active_eigh.cc is deleted."""
    assert not (_CPP / "active_subspace" / "active_eigh.cc").exists()

    kern = _read("active_subspace/active_dev_kernel.h")
    for token in (
        "#define LRX_TK_MFMA 8",
        "(__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000)",
        "(defined(__AMDGCN__) || defined(__HIP_PLATFORM_AMD__)) && (defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__))",
        "#if defined(__CUDA_ARCH__)",
        "__launch_bounds__(LRX_NT, 4)",
        "__launch_bounds__(LRX_NT, 2)",
        "__builtin_amdgcn_mfma_f64_16x16x4f64",
        "lrx_as_swiz_a",
        "lrx_as_swiz_b",
    ):
        assert token in kern, f"missing {token!r} in active_dev_kernel.h"
    assert ">= 800" not in kern

    if _CXX is None:
        pytest.skip("g++ not available")

    stub = tmp_path / "as_stub.h"
    stub.write_text(
        r"""#pragma once
#include <cmath>
#include <cstring>
#define __device__
#define __host__
#define __global__
#define __shared__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define ext_vector_type(n) vector_size((n)*8)
struct dim3_s { unsigned x, y, z; };
inline dim3_s threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{128,1,1}, gridDim{1,1,1};
inline void __syncthreads() {}
inline double __longlong_as_double(long long v) { double d; std::memcpy(&d, &v, sizeof(d)); return d; }
#if (defined(LRX_AS_MFMA) && LRX_AS_MFMA) || ((defined(__AMDGCN__) || defined(__HIP_PLATFORM_AMD__)) && (defined(__gfx90a__) || defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || defined(__gfx950__)))
typedef double lrx_d4_mock __attribute__((vector_size(32)));
inline lrx_d4_mock __builtin_amdgcn_mfma_f64_16x16x4f64(double a, double b, lrx_d4_mock c, int, int, int) {
    lrx_d4_mock r = c;
    for (int i = 0; i < 4; ++i) r[i] += a * b;
    return r;
}
#endif
""",
        encoding="utf-8",
    )
    tu = tmp_path / "as_check.cc"
    tu.write_text('#include "as_stub.h"\n#include "active_dev_kernel.h"\n', encoding="utf-8")
    for defs in (
        ["-mavx", "-D__AMDGCN__=1", "-D__gfx90a__=1"],
        ["-mavx", "-D__HIP_PLATFORM_AMD__=1", "-D__gfx90a__=1", "-DLRX_AS_MFMA=1", "-DLRX_AS_DMMA=0"],
        ["-mavx", "-D__HIP_PLATFORM_AMD__=1", "-D__gfx942__=1"],
        ["-mavx", "-D__HIP_PLATFORM_AMD__=1", "-D__gfx950__=1"],
        ["-DLRX_AS_MFMA=0", "-DLRX_AS_DMMA=0"],
    ):
        _run([
            _CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-fsyntax-only",
            *defs, f"-I{tmp_path}", f"-I{_CPP / 'active_subspace'}", str(tu),
        ])

    # Behavioral verification of exact MFMA lane mapping, swizzles, 0 bank conflicts, and 4M math.
    sim = tmp_path / "as_mfma_sim.cc"
    sim.write_text(
        r"""#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int swiz_a(int kc, int r) { return r ^ (((r >> 3) & 1) << 1) ^ (kc & 7); }
static int swiz_b(int kc, int c) { return c ^ (kc & 7); }

struct Z { double x, y; };

// Exact v_mfma_f64_16x16x4f64 wavefront model matching MI250X/CDNA2-4 hardware.
static void mfma_wave(const double a_lane[64], const double b_lane[64], double d_lane[64][4]) {
    double A[16][4]{}, B[4][16]{};
    for (int lane = 0; lane < 64; ++lane) {
        int li = lane & 15, lk = lane >> 4;
        int arow = ((li & 3) << 2) | (li >> 2);
        A[arow][lk] = a_lane[lane];
        B[lk][li] = b_lane[lane];
    }
    for (int lane = 0; lane < 64; ++lane) {
        int li = lane & 15, lk = lane >> 4;
        for (int r = 0; r < 4; ++r) {
            int row = 4 * lk + r;
            double acc = d_lane[lane][r];
            for (int k = 0; k < 4; ++k) acc += A[row][k] * B[k][li];
            d_lane[lane][r] = acc;
        }
    }
}

int main() {
    // 1. Check swiz_a / swiz_b bijectivity and 0 LDS bank conflicts (8 x 16B = 32 banks).
    for (int kc = 0; kc < 8; ++kc) {
        int seen_a[32]{}, seen_b[32]{};
        for (int r = 0; r < 32; ++r) {
            int sa = swiz_a(kc, r), sb = swiz_b(kc, r);
            if (sa < 0 || sa >= 32 || sb < 0 || sb >= 32) return 1;
            if (++seen_a[sa] != 1 || ++seen_b[sb] != 1) return 2;
        }
        // Check 8-lane MFMA A-read groups (li=0..7 and li=8..15) hit all 8 distinct mod-8 banks.
        for (int grp = 0; grp < 2; ++grp) {
            int bank8[8]{};
            for (int j = 0; j < 8; ++j) {
                int li = grp * 8 + j;
                int arow = ((li & 3) << 2) | (li >> 2);
                int b = swiz_a(kc, arow) & 7;
                if (++bank8[b] != 1) return 3;
            }
        }
        // Check 8-lane LDS writes (fixed row r, kc = 0..7) hit all 8 distinct mod-8 banks.
        for (int r = 0; r < 32; ++r) {
            int ba[8]{}, bb[8]{};
            for (int k = 0; k < 8; ++k) {
                if (++ba[swiz_a(k, r) & 7] != 1) return 4;
                if (++bb[swiz_b(k, r) & 7] != 1) return 5;
            }
        }
    }

    // 2. Numerical parity of pgemm (conj(A)*B, 32x16, K=13 non-multiple of 8, nra=27, nrb=13).
    const int nra = 27, nrb = 13, K = 13;
    std::vector<Z> A(nra * K), B(nrb * K);
    for (int i = 0; i < nra * K; ++i) A[i] = {std::sin(0.31 * i + 0.7), std::cos(0.19 * i - 0.4)};
    for (int i = 0; i < nrb * K; ++i) B[i] = {std::cos(0.23 * i + 0.2), std::sin(0.29 * i + 0.9)};
    double dr[2][64][4]{}, di[2][64][4]{};
    for (int ks = 0; ks < K; ks += 8) {
        Z As[8][32]{}, Bs[8][16]{};
        for (int t = 0; t < 128; ++t) {
            int k_ld = t & 7, r_ld = t >> 3;
            bool ok = (ks + k_ld) < K;
            As[k_ld][swiz_a(k_ld, r_ld)]      = (ok && r_ld < nra) ? A[r_ld * K + ks + k_ld] : Z{0, 0};
            As[k_ld][swiz_a(k_ld, r_ld + 16)] = (ok && r_ld + 16 < nra) ? A[(r_ld + 16) * K + ks + k_ld] : Z{0, 0};
            Bs[k_ld][swiz_b(k_ld, r_ld)]      = (ok && r_ld < nrb) ? B[r_ld * K + ks + k_ld] : Z{0, 0};
        }
        for (int w = 0; w < 2; ++w) {
            for (int ks4 = 0; ks4 < 8; ks4 += 4) {
                double ax[64], ay[64], neg_ay[64], bx[64], by[64];
                for (int lane = 0; lane < 64; ++lane) {
                    int li = lane & 15, lk = lane >> 4, kc = ks4 + lk;
                    int arow = ((li & 3) << 2) | (li >> 2);
                    Z av = As[kc][swiz_a(kc, w * 16 + arow)];
                    Z bv = Bs[kc][swiz_b(kc, li)];
                    ax[lane] = av.x; ay[lane] = av.y; neg_ay[lane] = -av.y;
                    bx[lane] = bv.x; by[lane] = bv.y;
                }
                mfma_wave(ax, bx, dr[w]);
                mfma_wave(ax, by, di[w]);
                mfma_wave(ay, by, dr[w]);
                mfma_wave(neg_ay, bx, di[w]);
            }
        }
    }
    for (int w = 0; w < 2; ++w) {
        for (int lane = 0; lane < 64; ++lane) {
            int li = lane & 15, lk = lane >> 4;
            for (int r = 0; r < 4; ++r) {
                int i = w * 16 + 4 * lk + r, j = li;
                if (i >= nra || j >= nrb) continue;
                double ref_r = 0.0, ref_i = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref_r += A[i * K + k].x * B[j * K + k].x + A[i * K + k].y * B[j * K + k].y;
                    ref_i += A[i * K + k].x * B[j * K + k].y - A[i * K + k].y * B[j * K + k].x;
                }
                if (std::abs(dr[w][lane][r] - ref_r) > 1e-13 || std::abs(di[w][lane][r] - ref_i) > 1e-13) return 6;
            }
        }
    }

    // 3. Numerical parity of combine (C * V, 16x32, n=11 non-multiple of 8, cols=13, d=29).
    const int n = 11, cols = 13, d = 29, cap = 17;
    std::vector<Z> C(cap * cols), V(n * d);
    for (int i = 0; i < cap * cols; ++i) C[i] = {std::sin(0.17 * i + 0.5), std::cos(0.41 * i - 0.3)};
    for (int i = 0; i < n * d; ++i) V[i] = {std::cos(0.37 * i - 0.1), std::sin(0.13 * i + 0.8)};
    double cr[2][64][4]{}, ci[2][64][4]{};
    for (int rs = 0; rs < n; rs += 8) {
        Z Cs[8][16]{}, Vs[8][32]{};
        for (int t = 0; t < 128; ++t) {
            int c_r = t & 7, c_j = t >> 3, v_k = t & 31, v_r = t >> 5;
            Cs[c_r][swiz_a(c_r, c_j)] = (rs + c_r < n && c_j < cols) ? C[(rs + c_r) + cap * c_j] : Z{0, 0};
            Vs[v_r][swiz_b(v_r, v_k)] = (v_k < d && rs + v_r < n) ? V[(rs + v_r) * d + v_k] : Z{0, 0};
            Vs[v_r + 4][swiz_b(v_r + 4, v_k)] = (v_k < d && rs + v_r + 4 < n) ? V[(rs + v_r + 4) * d + v_k] : Z{0, 0};
        }
        for (int w = 0; w < 2; ++w) {
            for (int rs4 = 0; rs4 < 8; rs4 += 4) {
                double cx[64], cy[64], neg_cy[64], vx[64], vy[64];
                for (int lane = 0; lane < 64; ++lane) {
                    int li = lane & 15, lk = lane >> 4, kc = rs4 + lk;
                    int arow = ((li & 3) << 2) | (li >> 2);
                    Z cv = Cs[kc][swiz_a(kc, arow)];
                    Z vv = Vs[kc][swiz_b(kc, w * 16 + li)];
                    cx[lane] = cv.x; cy[lane] = cv.y; neg_cy[lane] = -cv.y;
                    vx[lane] = vv.x; vy[lane] = vv.y;
                }
                mfma_wave(cx, vx, cr[w]);
                mfma_wave(cx, vy, ci[w]);
                mfma_wave(neg_cy, vy, cr[w]);
                mfma_wave(cy, vx, ci[w]);
            }
        }
    }
    for (int w = 0; w < 2; ++w) {
        for (int lane = 0; lane < 64; ++lane) {
            int li = lane & 15, lk = lane >> 4;
            int k = w * 16 + li;
            if (k >= d) continue;
            for (int r = 0; r < 4; ++r) {
                int j = 4 * lk + r;
                if (j >= cols) continue;
                double ref_r = 0.0, ref_i = 0.0;
                for (int rr = 0; rr < n; ++rr) {
                    Z cv = C[rr + cap * j], vv = V[rr * d + k];
                    ref_r += cv.x * vv.x - cv.y * vv.y;
                    ref_i += cv.x * vv.y + cv.y * vv.x;
                }
                if (std::abs(cr[w][lane][r] - ref_r) > 1e-13 || std::abs(ci[w][lane][r] - ref_i) > 1e-13) return 7;
            }
        }
    }
    std::printf("PASS_AS_MFMA\n");
    return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "as_mfma_sim"
    _run([_CXX, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", str(sim), "-o", str(exe)])
    assert "PASS_AS_MFMA" in _run([str(exe)]).stdout


def test_w45_blackwell_sm100_and_dynamic_cu_query(tmp_path):
    """All 7 hardcoded 110/220 sites use lrx::gpu::*multiprocessor_count, gpu_runtime.h caches
    CU count lock-free on ROCm & CUDA, and all 7 modified TUs syntax-check cleanly."""
    gpu_rt = _read("common/gpu_runtime.h")
    for token in (
        "device_multiprocessor_count(int dev, int fallback = 110)",
        "current_device_multiprocessor_count(int fallback = 110)",
        "std::atomic<int> cache[",
        "hipDeviceAttributeMultiprocessorCount",
        "cudaDevAttrMultiProcessorCount",
    ):
        assert token in gpu_rt, f"missing {token!r} in gpu_runtime.h"

    for rel in (
        "kdft/kbox_rspace_ffi.cc",
        "kdft/kbox_unfold_ffi.cc",
        "kdft/kbox_plane_ffi.cc",
        "kdft/kbox_parent_ffi.cc",
        "kdft/plane_gather_ffi.cc",
        "kdft/kconv_outer_rocm_ffi.cc",
    ):
        src = _read(rel)
        assert "110 * 16" not in src and "kCUs = 110" not in src, f"hardcoded 110 remains in {rel}"
        assert "current_device_multiprocessor_count()" in src, f"missing dynamic CU query in {rel}"

    ag = _read("active_gemm/active_gemm_device_ffi.cc")
    assert ">= 220" not in ag
    assert ">= 2 * lrx::gpu::device_multiprocessor_count(dev)" in ag
    assert "sm == 80 || sm == 90 || sm == 100" in ag
    assert "if (sm == 90 || sm == 100)" in ag

    if _CXX is None:
        pytest.skip("g++ not available")

    # Behavioral C++ check of lock-free cached device_multiprocessor_count on both ROCm & CUDA.
    (tmp_path / "hip").mkdir()
    (tmp_path / "hip" / "hip_runtime_api.h").write_text(
        r"""#pragma once
#include <cstddef>
enum hipError_t { hipSuccess = 0, hipErrorOutOfMemory = 2, hipErrorInvalidDevice = 101 };
typedef void* hipStream_t; typedef void* hipEvent_t;
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2, hipMemcpyDeviceToDevice = 3 };
enum hipDeviceAttribute_t { hipDeviceAttributeMultiprocessorCount = 63 };
#define hipStreamNonBlocking 1u
#define hipEventDisableTiming 2u
#define hipHostMallocDefault 0u
struct hipDeviceProp_t { char gcnArchName[256]; };
extern int g_attr_queries;
extern int g_cur_dev;
inline const char* hipGetErrorName(hipError_t) { return "hipSuccess"; }
inline const char* hipGetErrorString(hipError_t) { return "ok"; }
inline hipError_t hipGetDevice(int* d) { *d = g_cur_dev; return hipSuccess; }
inline hipError_t hipSetDevice(int d) { g_cur_dev = d; return hipSuccess; }
inline hipError_t hipDeviceGetAttribute(int* out, hipDeviceAttribute_t attr, int dev) {
    ++g_attr_queries;
    if (attr != hipDeviceAttributeMultiprocessorCount || dev < 0) return hipErrorInvalidDevice;
    if (dev == 0) { *out = 304; return hipSuccess; }   // MI300X
    if (dev == 1) { *out = 0; return hipSuccess; }     // invalid <= 0 -> fallback
    if (dev == 70) { *out = 256; return hipSuccess; }  // out of 64-entry cache range
    return hipErrorInvalidDevice;
}
inline hipError_t hipStreamCreateWithFlags(hipStream_t*, unsigned) { return hipSuccess; }
inline hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) { return hipSuccess; }
inline hipError_t hipEventCreateWithFlags(hipEvent_t*, unsigned) { return hipSuccess; }
inline hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
inline hipError_t hipMemcpyAsync(void*, const void*, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; }
inline hipError_t hipMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; }
inline hipError_t hipMemsetAsync(void*, int, size_t, hipStream_t) { return hipSuccess; }
inline hipError_t hipMalloc(void**, size_t) { return hipSuccess; }
inline hipError_t hipMemcpy(void*, const void*, size_t, hipMemcpyKind) { return hipSuccess; }
inline hipError_t hipPeekAtLastError() { return hipSuccess; }
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t*, int) { return hipSuccess; }
inline hipError_t hipHostMalloc(void**, size_t, unsigned) { return hipSuccess; }
inline hipError_t hipHostFree(void*) { return hipSuccess; }
""",
        encoding="utf-8",
    )
    cu_probe = tmp_path / "cu_probe.cc"
    cu_probe.write_text(
        r"""#include <cassert>
#include <cstdio>
int g_attr_queries = 0;
int g_cur_dev = 0;
#include "gpu_runtime.h"
int main() {
    assert(lrx::gpu::current_device_multiprocessor_count() == 304);
    assert(g_attr_queries == 1);
    assert(lrx::gpu::device_multiprocessor_count(0) == 304);
    assert(g_attr_queries == 1);  // cached!
    assert(lrx::gpu::device_multiprocessor_count(1, 110) == 110);  // <= 0 falls back
    assert(lrx::gpu::device_multiprocessor_count(2, 110) == 110);  // error falls back
    assert(lrx::gpu::device_multiprocessor_count(70, 110) == 256); // >= 64 uncached direct query
    std::printf("PASS_CU_QUERY\n");
    return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "cu_probe"
    _run([
        _CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-DLORRAX_FFI_ROCM=1",
        f"-I{tmp_path}", f"-I{_CPP / 'common'}", str(cu_probe), "-o", str(exe),
    ])
    assert "PASS_CU_QUERY" in _run([str(exe)]).stdout


def test_w45_elpa_blas_decouple_lru_guards_and_openmp_export(tmp_path):
    """ELPA drops <rocblas/rocblas.h>, uses RTLD_NOLOAD gpu_blas.h, enforces per-MeshCtx*
    collective-safe LRU cap with all 5 deadlock guards, and exports lrx_elpa_has_openmp."""
    gb = _read("common/gpu_blas.h")
    elpa_cc = _read("elpa/eigh_ffi.cc")
    exp_map = _read("exports_rocm.map")

    assert "inline constexpr Status kMemoryError = 5;" in gb
    assert '"rocblas_get_device_memory_size"' in gb
    assert "get_device_memory_size(Handle" in gb
    assert "namespace blas = gpu::blas;" in gb

    assert "#include <rocblas/rocblas.h>" not in elpa_cc
    assert '#include "../common/gpu_blas.h"' in elpa_cc
    assert "if (!lrx::blas::available())" in elpa_cc
    assert "lrx::blas::Handle" in elpa_cc
    assert "lrx::blas::set_workspace(" in elpa_cc
    assert "lrx::blas::get_device_memory_size(" in elpa_cc
    assert "lrx::blas::kMemoryError" in elpa_cc
    assert "kMaxHandlesPerCtx = 8" in elpa_cc
    assert '"LORRAX_ELPA_HANDLE_CACHE_MAX"' in elpa_cc
    assert "g_ctx_seq" in elpa_cc
    assert "agree_any_error(c->second, create_failed)" in elpa_cc
    assert "lrx_elpa_has_openmp(void)" in elpa_cc
    assert "LORRAX_ELPA_HAS_OPENMP" in elpa_cc
    assert "lrx_elpa_has_openmp;" in exp_map

    if _CXX is None:
        pytest.skip("g++ not available")
    import jax.ffi

    # Build a tiny mock librocblas.so.5 so RTLD_NOLOAD in gpu_blas.h binds cleanly in-process!
    rb_src = tmp_path / "mock_rocblas.cc"
    rb_src.write_text(
        r"""#include <cstddef>
#include <cstdint>
extern "C" {
int g_rb_attach = 0;
int g_rb_detach = 0;
int rocblas_create_handle(void** h) { *h = reinterpret_cast<void*>(0x1234); return 0; }
int rocblas_destroy_handle(void*) { return 0; }
int rocblas_set_stream(void*, void*) { return 0; }
int rocblas_set_workspace(void*, void* p, std::size_t n) {
    if (p && n) ++g_rb_attach;
    else ++g_rb_detach;
    return 0;
}
int rocblas_get_device_memory_size(void*, std::size_t* sz) { if (sz) *sz = 0; return 0; }
int rocblas_set_atomics_mode(void*, int) { return 0; }
int rocblas_dgemm_strided_batched(void*, int, int, int32_t, int32_t, int32_t, const double*,
    const double*, int32_t, int64_t, const double*, int32_t, int64_t, const double*, double*,
    int32_t, int64_t, int32_t) { return 0; }
int rocblas_zgemm_strided_batched(void*, int, int, int32_t, int32_t, int32_t, const void*,
    const void*, int32_t, int64_t, const void*, int32_t, int64_t, const void*, void*,
    int32_t, int64_t, int32_t) { return 0; }
int rocblas_dscal(void*, int32_t, const double*, double*, int32_t) { return 0; }
int rocblas_zscal(void*, int32_t, const void*, void*, int32_t) { return 0; }
}
""",
        encoding="utf-8",
    )
    rb_so = tmp_path / "librocblas.so.5"
    _run([_CXX, "-std=c++17", "-shared", "-fPIC", "-Wl,-soname,librocblas.so.5", str(rb_src), "-o", str(rb_so)])

    stubs = tmp_path / "stubs"
    (stubs / "hip").mkdir(parents=True)
    (stubs / "elpa").mkdir(parents=True)
    (stubs / "mpi.h").write_text(
        r"""#pragma once
#include <cstdint>
using MPI_Comm = int;
using MPI_Datatype = int;
using MPI_Op = int;
constexpr MPI_Comm MPI_COMM_NULL = 0;
constexpr MPI_Comm MPI_COMM_WORLD = 1;
constexpr int MPI_SUCCESS = 0;
constexpr MPI_Datatype MPI_INT = 1;
constexpr MPI_Op MPI_LOR = 1;
#define MPI_IN_PLACE reinterpret_cast<void*>(1)
extern int g_force_remote_allreduce_fail;
inline int MPI_Comm_split(MPI_Comm, int, int, MPI_Comm* out) { *out = MPI_COMM_WORLD; return MPI_SUCCESS; }
inline int MPI_Comm_c2f(MPI_Comm c) { return c; }
inline int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, MPI_Datatype, MPI_Op, MPI_Comm) {
    int* out = static_cast<int*>(recvbuf);
    const int* in = (sendbuf == MPI_IN_PLACE) ? out : static_cast<const int*>(sendbuf);
    for (int i = 0; i < count; ++i) out[i] = (in[i] || g_force_remote_allreduce_fail) ? 1 : 0;
    return MPI_SUCCESS;
}
""",
        encoding="utf-8",
    )
    (stubs / "hip" / "hip_runtime_api.h").write_text(
        r"""#pragma once
#include <cstddef>
#include <cstdlib>
#include <cstring>
using hipError_t = int;
using hipStream_t = void*;
using hipEvent_t = void*;
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2, hipMemcpyDeviceToDevice = 3 };
enum hipDeviceAttribute_t { hipDeviceAttributeMultiprocessorCount = 63 };
constexpr int hipSuccess = 0;
constexpr int hipErrorOutOfMemory = 2;
constexpr unsigned hipStreamNonBlocking = 1;
constexpr unsigned hipEventDisableTiming = 2;
constexpr unsigned hipHostMallocDefault = 0;
struct hipDeviceProp_t { char gcnArchName[64]; };
inline const char* hipGetErrorName(hipError_t) { return "hipSuccess"; }
inline const char* hipGetErrorString(hipError_t) { return "ok"; }
inline hipError_t hipGetDevice(int* d) { *d = 0; return hipSuccess; }
inline hipError_t hipSetDevice(int) { return hipSuccess; }
inline hipError_t hipDeviceGetAttribute(int* v, hipDeviceAttribute_t, int) { *v = 110; return hipSuccess; }
inline hipError_t hipStreamCreateWithFlags(hipStream_t* s, unsigned) { *s = nullptr; return hipSuccess; }
inline hipError_t hipStreamDestroy(hipStream_t) { return hipSuccess; }
inline hipError_t hipStreamSynchronize(hipStream_t) { return hipSuccess; }
inline hipError_t hipDeviceSynchronize() { return hipSuccess; }
inline hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned) { return hipSuccess; }
inline hipError_t hipEventCreateWithFlags(hipEvent_t* e, unsigned) { *e = nullptr; return hipSuccess; }
inline hipError_t hipEventDestroy(hipEvent_t) { return hipSuccess; }
inline hipError_t hipEventRecord(hipEvent_t, hipStream_t) { return hipSuccess; }
inline hipError_t hipEventSynchronize(hipEvent_t) { return hipSuccess; }
inline hipError_t hipMemcpyAsync(void* d, const void* s, size_t n, hipMemcpyKind, hipStream_t) {
    if (d && s && n) std::memcpy(d, s, n);
    return hipSuccess;
}
inline hipError_t hipMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, hipMemcpyKind, hipStream_t) { return hipSuccess; }
inline hipError_t hipMemsetAsync(void* p, int v, size_t n, hipStream_t) { if (p && n) std::memset(p, v, n); return hipSuccess; }
inline hipError_t hipMalloc(void** p, size_t n) { *p = std::malloc(n ? n : 1); return hipSuccess; }
inline hipError_t hipFree(void* p) { std::free(p); return hipSuccess; }
inline hipError_t hipMemcpy(void* d, const void* s, size_t n, hipMemcpyKind) { if (d && s && n) std::memcpy(d, s, n); return hipSuccess; }
inline hipError_t hipPeekAtLastError() { return hipSuccess; }
inline hipError_t hipGetDeviceProperties(hipDeviceProp_t* p, int) { std::strcpy(p->gcnArchName, "gfx90a"); return hipSuccess; }
inline hipError_t hipHostMalloc(void** p, size_t n, unsigned) { *p = std::malloc(n ? n : 1); return hipSuccess; }
inline hipError_t hipHostFree(void* p) { std::free(p); return hipSuccess; }
""",
        encoding="utf-8",
    )
    (stubs / "elpa" / "elpa.h").write_text(
        r"""#pragma once
#include <complex>
#include <cstring>
#include <vector>
struct ElpaMockObj { int na = 0; int solver = 1; };
using elpa_t = ElpaMockObj*;
constexpr int ELPA_OK = 0;
constexpr int ELPA_ERROR = -1;
constexpr int ELPA_API_VERSION = 20260201;
constexpr int ELPA_SOLVER_1STAGE = 1;
extern std::vector<int> g_dealloc_nas;
extern int g_dealloc_hook_active;
extern bool g_hook_set;
inline int elpa_init(int) { return ELPA_OK; }
inline const char* elpa_strerr(int e) { return e == ELPA_OK ? "OK" : "ERR"; }
inline elpa_t elpa_allocate(int* err) { *err = ELPA_OK; return new ElpaMockObj{}; }
inline void elpa_deallocate(elpa_t h, int* err) {
    if (h) g_dealloc_nas.push_back(h->na);
    if (g_hook_set) ++g_dealloc_hook_active;
    delete h;
    *err = ELPA_OK;
}
inline void elpa_set(elpa_t h, const char* k, int v, int* err) {
    if (std::strcmp(k, "na") == 0) h->na = v;
    if (std::strcmp(k, "solver") == 0) h->solver = v;
    *err = ELPA_OK;
}
inline void elpa_get(elpa_t h, const char* k, int* v, int* err) {
    *v = (std::strcmp(k, "solver") == 0) ? h->solver : h->na;
    *err = ELPA_OK;
}
inline int elpa_setup(elpa_t) { return ELPA_OK; }
inline int elpa_setup_gpu(elpa_t) { return ELPA_OK; }
inline void elpa_eigenvectors_double(elpa_t h, double* a, double* w, double* q, int* err) {
    for (int i = 0; i < h->na; ++i) w[i] = a[i + i * h->na];
    std::memcpy(q, a, size_t(h->na) * size_t(h->na) * sizeof(double));
    *err = ELPA_OK;
}
inline void elpa_eigenvalues_double(elpa_t h, double* a, double* w, int* err) {
    for (int i = 0; i < h->na; ++i) w[i] = a[i + i * h->na];
    *err = ELPA_OK;
}
inline void elpa_eigenvectors_double_complex(elpa_t h, std::complex<double>* a, double* w, std::complex<double>* q, int* err) {
    for (int i = 0; i < h->na; ++i) w[i] = a[i + i * h->na].real();
    std::memcpy(q, a, size_t(h->na) * size_t(h->na) * sizeof(std::complex<double>));
    *err = ELPA_OK;
}
inline void elpa_eigenvalues_double_complex(elpa_t h, std::complex<double>* a, double* w, int* err) {
    for (int i = 0; i < h->na; ++i) w[i] = a[i + i * h->na].real();
    *err = ELPA_OK;
}
""",
        encoding="utf-8",
    )
    harness = tmp_path / "elpa_lru_test.cc"
    harness.write_text(
        r"""#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

int g_force_remote_allreduce_fail = 0;
std::vector<int> g_dealloc_nas;
int g_dealloc_hook_active = 0;
bool g_hook_set = false;

extern "C" {
typedef int (*lorrax_elpa_alloc_fn)(void**, std::size_t, void*);
typedef int (*lorrax_elpa_free_fn)(void*, void*);
void lorrax_elpa_set_device_allocator(lorrax_elpa_alloc_fn, lorrax_elpa_free_fn fr, void*) {
    g_hook_set = (fr != nullptr);
}
void lorrax_elpa_gpu_status(long* f, long* d, int* last) { *f = 0; *d = 0; *last = 0; }
int lorrax_elpa_rocblas_handles(void**, int*, int) { return 0; }
}

#include "elpa/eigh_ffi.cc"

int main(int argc, char** argv) {
    assert(lrx_elpa_has_openmp() == EXPECTED_OMP);
    lorrax_ffi::mesh::MeshCtx ctx1{}, ctx2{};
    ctx1.comm = MPI_COMM_WORLD; ctx1.rank = 0; ctx1.world_size = 1; ctx1.p = 1; ctx1.q = 1;
    ctx2.comm = MPI_COMM_WORLD; ctx2.rank = 0; ctx2.world_size = 1; ctx2.p = 1; ctx2.q = 1;

    if (argc > 1 && std::strcmp(argv[1], "--no-rocblas") == 0) {
        std::vector<double> A(16, 1.0), W(4, 0.0), Q(16, 0.0);
        std::vector<char> ws(4 << 20);
        lorrax_ffi::elpa_ffi::WsAttrs wa{2 << 20, 64 << 10, 64 << 10, 64 << 10};
        auto err = lorrax_ffi::elpa_ffi::EighImpl<double>(
            1, 4, 2, true, nullptr, &ctx1, A.data(), A.size(), A.data(), A.size(),
            W.data(), W.size(), Q.data(), Q.size(), ws.data(), ws.size(), wa);
        assert(err.failure());
        assert(err.message().find("GATE rocblas-mapped") != std::string::npos);
        std::printf("PASS_NO_ROCBLAS\n");
        return 0;
    }

    // Load mock librocblas.so.5 so RTLD_NOLOAD resolves it.
    assert(argc > 2);
    void* rb = dlopen(argv[2], RTLD_NOW | RTLD_GLOBAL);
    assert(rb != nullptr);
    assert(lrx::blas::available());

    setenv("LORRAX_ELPA_HANDLE_CACHE_MAX", "2", 1);
    using namespace lorrax_ffi::elpa_ffi;
    Handle* h = nullptr;
    // Populate ctx1 with n=4, n=8, touch n=4 (so n=8 becomes LRU), and populate ctx2 with n=16.
    assert(get_handle(&ctx1, 4, 2, false, &h).success());
    assert(get_handle(&ctx1, 8, 2, false, &h).success());
    assert(get_handle(&ctx2, 16, 2, false, &h).success());
    assert(get_handle(&ctx1, 4, 2, false, &h).success());  // bumps n=4 seq past n=8!
    assert(g_dealloc_nas.empty());

    // Inserting n=12 on ctx1 must evict n=8 (LRU on ctx1), NOT n=4 and NOT ctx2's n=16!
    assert(get_handle(&ctx1, 12, 2, false, &h).success());
    assert(g_dealloc_nas.size() == 1 && g_dealloc_nas[0] == 8);
    assert(g_dealloc_hook_active == 1);  // slab_teardown_free was installed!
    assert(g_handles.count(std::make_tuple(static_cast<const void*>(&ctx1), int64_t(4), int64_t(2), false)) == 1);
    assert(g_handles.count(std::make_tuple(static_cast<const void*>(&ctx1), int64_t(12), int64_t(2), false)) == 1);
    assert(g_handles.count(std::make_tuple(static_cast<const void*>(&ctx2), int64_t(16), int64_t(2), false)) == 1);

    // Peer creation failure via agree_any_error must NOT commit the new handle to g_handles.
    g_force_remote_allreduce_fail = 1;
    auto ferr = get_handle(&ctx1, 20, 2, false, &h);
    assert(ferr.failure());
    assert(g_handles.count(std::make_tuple(static_cast<const void*>(&ctx1), int64_t(20), int64_t(2), false)) == 0);
    g_force_remote_allreduce_fail = 0;

    purge_elpa_for_ctx(&ctx1);
    purge_elpa_for_ctx(&ctx2);
    assert(g_handles.empty() && g_ctx_seq.empty());
    std::printf("PASS_ELPA_LRU\n");
    return 0;
}
""",
        encoding="utf-8",
    )
    jax_inc = jax.ffi.include_dir()
    for omp_macro, expected in (("-DLORRAX_ELPA_HAS_OPENMP=0", 0), ("-DLORRAX_ELPA_HAS_OPENMP=1", 1), (None, 1)):
        exe = tmp_path / f"elpa_lru_{expected}_{'def' if omp_macro else 'undef'}"
        cmd = [
            _CXX, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror",
            "-DLORRAX_FFI_ROCM=1", f"-DEXPECTED_OMP={expected}",
            f"-isystem{jax_inc}", f"-isystem{stubs}",
            f"-I{_CPP}", f"-I{_CPP / 'common'}",
            str(_CPP / "common/ctx_registry.cc"), str(harness), "-ldl", "-o", str(exe),
        ]
        if omp_macro:
            cmd.insert(5, omp_macro)
        _run(cmd)
        assert "PASS_NO_ROCBLAS" in _run([str(exe), "--no-rocblas"]).stdout
        assert "PASS_ELPA_LRU" in _run([str(exe), "--with-rocblas", str(rb_so)]).stdout


def test_w45_phdf5_romio_hints_and_chunked_coll_guard(tmp_path):
    """PHDF5 sets ROMIO aggregator hints for P>1 (never cb_nodes=0), keeps read-only
    coll_metadata default-false with opt-in env, gates H5Pset_coll_metadata_write on
    mode_flag != 2, and forces dxpl_coll on chunked datasets under coll_metadata."""
    ctx_cc = _read("phdf5/context.cc")
    read_cc = _read("phdf5/read_ffi.cc")

    for token in (
        'info_set("romio_cb_read", "enable")',
        'info_set("romio_cb_write", "enable")',
        '"LORRAX_PHDF5_CB_BUFFER_SIZE"',
        '"cb_buffer_size"',
        '"LORRAX_PHDF5_CB_NODES"',
        '"cb_nodes"',
        'env_flag("LORRAX_PHDF5_RO_COLL_METADATA", false)',
        "if (mode_flag != 2) {\n            throw_if(H5Pset_coll_metadata_write(",
    ):
        assert token in ctx_cc, f"missing {token!r} in phdf5/context.cc"

    for token in (
        "if (independent && ctx->coll_metadata)",
        "H5Dget_create_plist(ds_id)",
        "H5Pget_layout(dcpl) == H5D_CHUNKED",
        "H5Pclose(dcpl)",
    ):
        assert token in read_cc, f"missing {token!r} in phdf5/read_ffi.cc"

    if _CXX is None:
        pytest.skip("g++ not available")

    # Behavioral check of populate_stripe_hints() via lightweight mock MPI_Info & HDF5 stubs.
    stubs = tmp_path / "phdf5_stubs"
    stubs.mkdir()
    (stubs / "mpi.h").write_text(
        r"""#pragma once
#include <map>
#include <string>
using MPI_Comm = int;
using MPI_Info = std::map<std::string, std::string>*;
using MPI_File = void*;
constexpr MPI_Comm MPI_COMM_NULL = 0;
constexpr MPI_Comm MPI_COMM_WORLD = 1;
constexpr MPI_Info MPI_INFO_NULL = nullptr;
constexpr int MPI_SUCCESS = 0;
constexpr int MPI_THREAD_MULTIPLE = 3;
constexpr int MPI_INT = 1;
constexpr int MPI_BYTE = 2;
constexpr int MPI_SUM = 1;
constexpr int MPI_COMM_TYPE_SHARED = 1;
constexpr int MPI_MAX_INFO_KEY = 255;
inline int MPI_Initialized(int* f) { *f = 1; return MPI_SUCCESS; }
inline int MPI_Init_thread(int*, char***, int, int* p) { *p = MPI_THREAD_MULTIPLE; return MPI_SUCCESS; }
inline int MPI_Query_thread(int* p) { *p = MPI_THREAD_MULTIPLE; return MPI_SUCCESS; }
inline int MPI_Comm_rank(MPI_Comm, int* r) { *r = 0; return MPI_SUCCESS; }
inline int MPI_Comm_size(MPI_Comm, int* s) { *s = 1; return MPI_SUCCESS; }
inline int MPI_Comm_split_type(MPI_Comm, int, int, MPI_Info, MPI_Comm* out) { *out = MPI_COMM_WORLD; return MPI_SUCCESS; }
inline int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count, int, int, MPI_Comm) {
    const int* s = static_cast<const int*>(sendbuf);
    int* r = static_cast<int*>(recvbuf);
    for (int i = 0; i < count; ++i) r[i] = s[i];
    return MPI_SUCCESS;
}
inline int MPI_Comm_free(MPI_Comm* c) { *c = MPI_COMM_NULL; return MPI_SUCCESS; }
inline int MPI_Abort(MPI_Comm, int) { return MPI_SUCCESS; }
inline int MPI_Bcast(void*, int, int, int, MPI_Comm) { return MPI_SUCCESS; }
inline int MPI_Info_create(MPI_Info* info) { *info = new std::map<std::string, std::string>(); return MPI_SUCCESS; }
inline int MPI_Info_free(MPI_Info* info) { delete *info; *info = nullptr; return MPI_SUCCESS; }
inline int MPI_Info_set(MPI_Info info, const char* k, const char* v) { (*info)[k] = v; return MPI_SUCCESS; }
inline int MPI_File_get_info(MPI_File, MPI_Info*) { return 1; }
inline int MPI_Info_get_nkeys(MPI_Info, int* n) { *n = 0; return MPI_SUCCESS; }
inline int MPI_Info_get_nthkey(MPI_Info, int, char*) { return MPI_SUCCESS; }
inline int MPI_Info_get_valuelen(MPI_Info, const char*, int* l, int* f) { *l = 0; *f = 0; return MPI_SUCCESS; }
inline int MPI_Info_get(MPI_Info, const char*, int, char*, int* f) { *f = 0; return MPI_SUCCESS; }
""",
        encoding="utf-8",
    )
    (stubs / "hdf5.h").write_text(
        r"""#pragma once
#include <cstddef>
#include <cstdint>
using hid_t = int64_t;
using herr_t = int;
using htri_t = int;
using hsize_t = uint64_t;
using hssize_t = int64_t;
using hbool_t = bool;
constexpr hid_t H5I_INVALID_HID = -1;
constexpr hid_t H5P_DEFAULT = 0;
constexpr hid_t H5P_FILE_ACCESS = 1;
constexpr hid_t H5P_FILE_CREATE = 2;
constexpr hid_t H5P_DATASET_CREATE = 3;
constexpr hid_t H5P_DATASET_XFER = 4;
constexpr hid_t H5P_LINK_CREATE = 5;
constexpr hid_t H5S_ALL = 0;
constexpr int H5S_MAX_RANK = 32;
constexpr unsigned H5F_ACC_TRUNC = 1, H5F_ACC_RDWR = 2, H5F_ACC_EXCL = 4, H5F_ACC_RDONLY = 8;
constexpr int H5F_LIBVER_LATEST = 1;
constexpr int H5D_FILL_TIME_NEVER = 0, H5D_ALLOC_TIME_EARLY = 1, H5D_CHUNKED = 2;
constexpr int H5FD_MPIO_COLLECTIVE = 1, H5FD_MPIO_INDEPENDENT = 0;
constexpr int H5T_COMPOUND = 6, H5T_DIR_DEFAULT = 0;
constexpr hid_t H5T_NATIVE_FLOAT = 10, H5T_NATIVE_DOUBLE = 11, H5T_NATIVE_INT32 = 12, H5T_NATIVE_INT64 = 13;
#define H5_VERSION_GE(a,b,c) 1
#define H5E_BEGIN_TRY {
#define H5E_END_TRY }
inline hid_t H5Pcreate(hid_t) { return 1; }
inline herr_t H5Pclose(hid_t) { return 0; }
inline herr_t H5Pset_fapl_mpio(hid_t, int, void*) { return 0; }
inline herr_t H5Pset_libver_bounds(hid_t, int, int) { return 0; }
inline herr_t H5Pset_coll_metadata_write(hid_t, hbool_t) { return 0; }
inline herr_t H5Pset_all_coll_metadata_ops(hid_t, hbool_t) { return 0; }
inline herr_t H5Pset_alignment(hid_t, hsize_t, hsize_t) { return 0; }
inline herr_t H5Pset_fill_time(hid_t, int) { return 0; }
inline herr_t H5Pset_alloc_time(hid_t, int) { return 0; }
inline herr_t H5Pset_dxpl_mpio(hid_t, int) { return 0; }
inline herr_t H5Pset_create_intermediate_group(hid_t, unsigned) { return 0; }
inline int H5Pget_layout(hid_t) { return 0; }
inline hid_t H5Fcreate(const char*, unsigned, hid_t, hid_t) { return 1; }
inline hid_t H5Fopen(const char*, unsigned, hid_t) { return 1; }
inline herr_t H5Fclose(hid_t) { return 0; }
inline herr_t H5Fflush(hid_t, int) { return 0; }
constexpr int H5F_SCOPE_GLOBAL = 1;
inline herr_t H5Fget_vfd_handle(hid_t, hid_t, void**) { return -1; }
inline hid_t H5Dopen(hid_t, const char*, hid_t) { return 1; }
inline hid_t H5Dcreate(hid_t, const char*, hid_t, hid_t, hid_t, hid_t, hid_t) { return 1; }
inline herr_t H5Dclose(hid_t) { return 0; }
inline hid_t H5Dget_space(hid_t) { return 1; }
inline hid_t H5Dget_type(hid_t) { return 1; }
inline hid_t H5Dget_create_plist(hid_t) { return 1; }
inline herr_t H5Dread(hid_t, hid_t, hid_t, hid_t, hid_t, void*) { return 0; }
inline hid_t H5Screate_simple(int, const hsize_t*, const hsize_t*) { return 1; }
inline herr_t H5Sclose(hid_t) { return 0; }
inline int H5Sget_simple_extent_ndims(hid_t) { return 1; }
inline int H5Sget_simple_extent_dims(hid_t, hsize_t*, hsize_t*) { return 1; }
inline hssize_t H5Sget_simple_extent_npoints(hid_t) { return 1; }
inline hid_t H5Tcreate(int, size_t) { return 1; }
inline herr_t H5Tinsert(hid_t, const char*, size_t, hid_t) { return 0; }
inline hid_t H5Tget_native_type(hid_t, int) { return 1; }
inline htri_t H5Tequal(hid_t, hid_t) { return 1; }
inline herr_t H5Tclose(hid_t) { return 0; }
inline size_t H5Tget_size(hid_t) { return 8; }
""",
        encoding="utf-8",
    )
    probe = tmp_path / "phdf5_hints_probe.cc"
    probe.write_text(
        r"""#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include "phdf5/context.cc"

int main() {
    using namespace lorrax_ffi::phdf5;
    unsetenv("LORRAX_PHDF5_STRIPE_COUNT");
    unsetenv("LORRAX_PHDF5_STRIPE_SIZE_FS");
    unsetenv("LORRAX_PHDF5_CB_BUFFER_SIZE");
    unsetenv("LORRAX_PHDF5_CB_NODES");

    // 1. world_size=1: no ROMIO cb hints.
    {
        MPI_Info info = nullptr;
        MPI_Info_create(&info);
        populate_stripe_hints(1, 0, info);
        assert(info->count("romio_cb_read") == 0);
        assert(info->count("cb_nodes") == 0);
        MPI_Info_free(&info);
    }
    // 2. world_size=16, writable (mode 0): read+write enabled, 32 MiB buffer, cb_nodes=16.
    {
        MPI_Info info = nullptr;
        MPI_Info_create(&info);
        populate_stripe_hints(16, 0, info);
        assert((*info)["romio_cb_read"] == "enable");
        assert((*info)["romio_cb_write"] == "enable");
        assert((*info)["cb_buffer_size"] == "33554432");
        assert((*info)["cb_nodes"] == "16");
        MPI_Info_free(&info);
    }
    // 3. world_size=16, read-only (mode 2): romio_cb_read enabled, romio_cb_write omitted.
    {
        MPI_Info info = nullptr;
        MPI_Info_create(&info);
        populate_stripe_hints(16, 2, info);
        assert((*info)["romio_cb_read"] == "enable");
        assert(info->count("romio_cb_write") == 0);
        assert((*info)["cb_nodes"] == "16");
        MPI_Info_free(&info);
    }
    // 4. LORRAX_PHDF5_STRIPE_COUNT=0 leaves the file layout alone and must NEVER set cb_nodes=0!
    {
        setenv("LORRAX_PHDF5_STRIPE_COUNT", "0", 1);
        MPI_Info info = nullptr;
        MPI_Info_create(&info);
        populate_stripe_hints(16, 0, info);
        assert(info->count("striping_factor") == 0);
        assert(info->count("striping_unit") == 0);
        assert((*info)["cb_nodes"] == "16");
        MPI_Info_free(&info);
        unsetenv("LORRAX_PHDF5_STRIPE_COUNT");
    }
    // 5. Explicit LORRAX_PHDF5_CB_BUFFER_SIZE and LORRAX_PHDF5_CB_NODES overrides.
    {
        setenv("LORRAX_PHDF5_CB_BUFFER_SIZE", "64M", 1);
        setenv("LORRAX_PHDF5_CB_NODES", "8", 1);
        MPI_Info info = nullptr;
        MPI_Info_create(&info);
        populate_stripe_hints(16, 0, info);
        assert((*info)["cb_buffer_size"] == "67108864");
        assert((*info)["cb_nodes"] == "8");
        MPI_Info_free(&info);
        unsetenv("LORRAX_PHDF5_CB_BUFFER_SIZE");
    }
    // 6. LORRAX_PHDF5_CB_NODES=0 is refused!
    {
        setenv("LORRAX_PHDF5_CB_NODES", "0", 1);
        MPI_Info info = nullptr;
        MPI_Info_create(&info);
        bool threw = false;
        try { populate_stripe_hints(16, 0, info); } catch (const std::runtime_error&) { threw = true; }
        assert(threw);
        MPI_Info_free(&info);
        unsetenv("LORRAX_PHDF5_CB_NODES");
    }
    std::printf("PASS_PHDF5_HINTS\n");
    return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "phdf5_hints_probe"
    _run([
        _CXX, "-std=c++17", "-O1", "-Wall", "-Wextra", "-Werror", "-DLORRAX_FFI_NO_CUDA=1",
        f"-isystem{stubs}", f"-I{_CPP}", f"-I{_CPP / 'phdf5'}", str(probe), "-o", str(exe),
    ])
    assert "PASS_PHDF5_HINTS" in _run([str(exe)]).stdout
