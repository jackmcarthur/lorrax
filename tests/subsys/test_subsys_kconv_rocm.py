"""Consolidated LORRAX test suite: ``tests/subsys/test_subsys_kconv_rocm.py``.

Covers: test_subsys_kconv_rocm, test_w12_cuda_roofline, test_w17_nvrtc_prewarm, test_w18_lane1_prewarm_hlo_vcoul.
"""
from __future__ import annotations


# ==========================================================================
# Source: tests/test_subsys_kconv_rocm.py
# ==========================================================================
import ast
import ctypes
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import tests._wave_fixtures as wf
from tests._wave_fixtures import mesh2x2  # noqa: F401

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

REPO_ROOT = Path(__file__).resolve().parents[2]
CXX = shutil.which("g++")
NVCC = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").exists() else None)


def _run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"cmd failed ({proc.returncode}): {' '.join(cmd)}\nOUT:\n{proc.stdout}\nERR:\n{proc.stderr}"
    return proc


def _gpu_mesh(require_p4: bool = False) -> Mesh:
    from lxkit import device_vendor
    if require_p4 and int(os.environ.get("SLURM_NTASKS", "1")) != 4:
        pytest.skip("requires P=4 4-rank GPU launcher")
    if wf._STACK is not None:
        if device_vendor(wf._STACK.mesh.devices.flat[0]) != "cuda":
            pytest.skip("requires CUDA mesh")
        return wf._STACK.mesh
    devs = [d for d in jax.devices() if device_vendor(d) == "cuda"]
    if not devs:
        pytest.skip("requires CUDA device")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y")) if len(devs) >= 4 else Mesh(np.asarray(devs[:1]).reshape(1, 1), ("x", "y"))


def _unfold_tables(rng, nk, n_parent, ml, mr, ns, mesh_shape, *, mixed_spin=False):
    from symmetry_maps import UnfoldLoadTables
    px, py = mesh_shape
    row = rng.integers(0, n_parent, nk).astype(np.int32)
    trs = (rng.random(nk) < 0.4).astype(np.int32)
    lsrc = rng.integers(-1, ml * ns, (nk, px * ml * ns)).astype(np.int32)
    rsrc = rng.integers(-1, mr * ns, (nk, py * mr * ns)).astype(np.int32)
    mph = np.exp(2j * np.pi * rng.random(lsrc.shape))
    nph = np.exp(2j * np.pi * rng.random(rsrc.shape))
    if mixed_spin:
        spin = np.zeros((nk, ns, ns), np.complex128)
        eye = np.eye(ns, dtype=np.complex128)
        for k in range(nk):
            r = k % 5
            if r == 0:
                spin[k] = eye
            elif r == 1:
                spin[k] = -eye
            elif r == 2:
                spin[k] = np.diag(np.exp(1j * rng.uniform(-np.pi, np.pi, ns)))
            elif r == 3 and ns == 2:
                a0, a1 = rng.uniform(-np.pi, np.pi, 2)
                spin[k] = [[0.0, np.exp(1j * a0)], [np.exp(1j * a1), 0.0]]
            else:
                spin[k], _ = np.linalg.qr(wf.cgrand(rng, ns, ns))
    else:
        spin, _ = np.linalg.qr(wf.cgrand(rng, nk, ns, ns))
    return UnfoldLoadTables(row=row, trs=trs, lsrc=lsrc, rsrc=rsrc, mph=mph, nph=nph,
                            spin=spin.astype(np.complex128), n_parent=n_parent, mesh_shape=(px, py), conj_trs=0)


# ---------------------------------------------------------------------------
# 1. CPU-Runnable Mathematical, Pipeline, Cache & AST Invariants
# ---------------------------------------------------------------------------

def test_fast_divmod32_ibz_pruning_conj_close_and_m11_f64_math():
    from ffi import fft as F

    # Mode 10 plane_fft_split prime-power support
    assert F.plane_fft_split(64) is None
    assert F.plane_fft_split(64, allow_noncoprime=True) == (8, 8)
    assert F.plane_fft_split(128, allow_noncoprime=True) == (16, 8)
    assert F.plane_fft_split(81, allow_noncoprime=True) == (9, 9)

    # Granlund-Montgomery 32-bit fast-divmod across [1, 2^31]
    rng = np.random.default_rng(20261204)
    rand_x = rng.integers(0, 1 << 32, size=128, dtype=np.uint64).tolist()
    edge_x = [0, 1, 2, 3, 7, 24, 25, 26, (1 << 31) - 1, 1 << 31, (1 << 32) - 2, (1 << 32) - 1]
    divs = list(range(1, 257)) + [1 << k for k in range(9, 32)] + [(1 << k) - 1 for k in range(9, 32)] + [
        (1 << k) + 1 for k in range(9, 31)] + [25, 36, 48, 96, 125, 255, 1000, 1009, 65521, 1000003, (1 << 31) - 1]
    for d in divs:
        if d <= 1:
            mul, sh1, sh2 = 0, 0, 0
        else:
            l, p = 0, 1
            while p < d:
                p <<= 1; l += 1
            mul, sh1, sh2 = (0 if p == d else (((p - d) << 32) // d) + 1), 1, l - 1
            assert 0 <= mul < (1 << 32)
        for x in edge_x + [max(0, d - 1), d, min((1 << 32) - 1, d + 1)] + rand_x:
            t = (mul * int(x)) >> 32
            q = (t + ((int(x) - t) >> sh1)) >> sh2
            assert q == int(x) // d and int(x) - q * d == int(x) % d

    # Two-stage (y, x) IBZ output pruning exact equivalence vs np.fft.fftn
    for grid in ((4, 4, 4), (8, 8, 8)):
        nx, ny, nz = grid
        nk = nx * ny * nz
        arr = wf.cgrand(rng, *grid)
        ref_full = np.fft.fftn(arr, axes=(0, 1, 2), norm="backward").reshape(nk)
        for kind in ("cubic_ibz", "kz0_slab", "empty"):
            kout = np.full(nk, -1, np.int32)
            if kind == "cubic_ibz":
                idx = 0
                for kx in range(nx // 2 + 1):
                    for ky in range(kx + 1):
                        for kz in range(ky + 1):
                            kout[(kx * ny + ky) * nz + kz] = idx; idx += 1
            elif kind == "kz0_slab":
                kout[::nz] = np.arange(nx * ny, dtype=np.int32)
            fz = np.fft.fft(arr, axis=2)
            k3 = kout.reshape(grid)
            akz = [kz for kz in range(nz) if np.any(k3[:, :, kz] >= 0)]
            fy = np.zeros_like(fz)
            for kz in akz:
                fy[:, :, kz] = np.fft.fft(fz[:, :, kz], axis=1)
            fx = np.zeros_like(fy)
            for ky in range(ny):
                for kz in akz:
                    if np.any(k3[:, ky, kz] >= 0):
                        fx[:, ky, kz] = np.fft.fft(fy[:, ky, kz], axis=0)
            kept = np.where(kout >= 0)[0]
            if kept.size:
                assert wf.rel_err(fx.reshape(nk)[kept], ref_full[kept]) <= 1e-14

    # Mode 1/6 2*Re(accum) conjugation-closure Fourier identity
    for grid in ((4, 4, 4), (6, 6, 6), (8, 8, 1)):
        nx, ny, nz = grid
        zr = wf.cgrand(rng, *grid)
        uf = np.fft.fftn(zr, norm="ortho")
        ref = uf + np.conj(uf[np.ix_((-np.arange(nx)) % nx, (-np.arange(ny)) % ny, (-np.arange(nz)) % nz)])
        assert wf.rel_err(np.fft.fftn(2.0 * np.real(zr), norm="ortho"), ref) <= 1e-14

    # Mode 11 float64 acc + universal m11q (ns=1, 2, 4)
    qsel = np.array([0, 1, 5, 13, 27, 63], np.int32)
    for ns in (1, 2, 4):
        gv, gc = wf.cgrand(rng, 64, ns, ns), wf.cgrand(rng, 64, ns, ns)
        chi = np.einsum("kab,kab->k", np.conj(gc), gv)
        c_full, f_full = chi + np.conj(chi), 2.0 * np.real(chi)
        assert float(np.max(np.abs(c_full.imag))) == 0.0
        assert float(np.max(np.abs(c_full.real - f_full))) <= 1e-15
        rq = np.fft.fftn((-0.375 * c_full).reshape(4, 4, 4), norm="ortho").reshape(64)[qsel]
        gq = np.fft.fftn((-0.375 * f_full).reshape(4, 4, 4), norm="ortho").reshape(64)[qsel]
        assert wf.rel_err(gq, rq) <= 1e-14


def test_psi_g_store_twiddles_galerkin_cache_and_zero_jit_lambdas(mesh2x2, monkeypatch):
    from common import psi_G_store as G
    from isdf import galerkin
    from lxkit import memory

    # 1. Zero uncached jax.jit(lambda ...) in hot pipeline & FFI files
    targets = ("src/isdf/galerkin.py", "src/gw/downfold.py",
               "src/gw/plane_wave_pipeline.py", "src/gw/epsmat_export.py", "src/ffi/fft.py")
    hits = []
    for rel in targets:
        for node in ast.walk(ast.parse((REPO_ROOT / rel).read_text())):
            if isinstance(node, ast.Call):
                fn = node.func
                if ((isinstance(fn, ast.Attribute) and fn.attr == "jit") or (isinstance(fn, ast.Name) and fn.id == "jit")) and node.args and isinstance(node.args[0], ast.Lambda):
                    hits.append(f"{rel}:{node.lineno}")
    assert not hits, f"Found uncached jax.jit(lambda): {hits}"

    # 2. psi_G_store separable 1-D twiddles + fused G-pad/slice + depth-1 pipeline
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(1 << 28)
    grid, nk, nb_file, ng = (5, 6, 7), 3, 15, 19
    n_rtot = int(np.prod(grid))
    rng = np.random.default_rng(777)
    coords = np.stack(np.unravel_index(np.arange(9) * 17 % n_rtot, grid), axis=-1).astype(np.int32)
    kvecs_arr = rng.uniform(-0.5, 0.5, (nk, 3))
    sidx_arr = np.stack([rng.choice(n_rtot, ng, replace=False) for _ in range(nk)]).astype(np.int32)
    r_frac = coords.astype(np.float64) / np.asarray(grid, np.float64)[None, :]
    for ns in (1, 2):
        full_vals = wf.cgrand(rng, nk, nb_file, ns, ng)
        meta = SimpleNamespace(nspinor=ns, nk_tot=nk, fft_grid=grid, b_id_4_user=13, memory_per_device_gb=0.25)

        class Loader:
            nbands, nkpts, nspinor, ngkmax = nb_file, nk, ns, ng
            box_index = lambda self, *, k: sidx_arr.copy()
            kvecs = lambda self, *, k: kvecs_arr.copy()

            def load(self, *, bands, k, sharding, **kw):
                lo, hi = bands
                nb_pad = 4 * ((hi - lo + 3) // 4)
                buf = np.zeros((nk, nb_pad, ns, ng), np.complex128)
                buf[:, :hi - lo] = full_vals[:, lo:hi]
                return wf.put(buf, mesh2x2, sharding)

        prod = G.load_parent_psi_G(wfn=Loader(), mesh_xy=mesh2x2, meta=meta, band_range=(1, 13), band_chunk=4,
                                   centroid_indices=coords, centroid_lattice=grid, store_band_range=(3, 11), placement="device", print_fn=lambda *_: None)
        exp_store = np.zeros((nk, 8, ns, 20), np.complex128)
        exp_store[..., :ng] = full_vals[:, 3:11]
        np.testing.assert_array_equal(wf.gather(prod.psi_G), exp_store)
        exp_y = np.zeros((nk, 12, ns, prod.faces[0].shape[-1]), np.complex128)
        for k in range(nk):
            gvec = np.stack(np.unravel_index(sidx_arr[k], grid), axis=-1)
            ph = np.exp(2j * np.pi * ((gvec + kvecs_arr[k][None, :]) @ r_frac.T)) / np.sqrt(n_rtot)
            exp_y[k, :, :, :len(coords)] = np.einsum("bsg,gm->bsm", full_vals[k, 1:13], ph)
        np.testing.assert_allclose(wf.gather(prod.faces[0]), exp_y, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(wf.gather(prod.faces[1]), exp_y.conj().transpose(0, 3, 1, 2), rtol=2e-12, atol=2e-12)

    # 3. galerkin._run_priced executable cache
    compile_calls = {"n": 0}
    _add_one = jax.jit(lambda x: x + 1.0)

    class _CountingJit:
        def lower(self, *args):
            lo = _add_one.lower(*args)
            return SimpleNamespace(compile=lambda: (compile_calls.__setitem__("n", compile_calls["n"] + 1) or lo.compile()))

    fn = _CountingJit()
    a = wf.put(np.arange(16, dtype=np.float64).reshape(4, 4), mesh2x2, P("x", "y"))
    b = wf.put(np.arange(16, 32, dtype=np.float64).reshape(4, 4), mesh2x2, P("x", "y"))
    try:
        np.testing.assert_allclose(wf.gather(galerkin._run_priced("test_cache", fn, (a,), mesh2x2)), np.arange(16).reshape(4, 4) + 1.0)
        np.testing.assert_allclose(wf.gather(galerkin._run_priced("test_cache", fn, (b,), mesh2x2)), np.arange(16, 32).reshape(4, 4) + 1.0)
        assert compile_calls["n"] == 1
    finally:
        for k in [k for k in galerkin._PRICED_EXECUTABLES if k[0] is fn]:
            galerkin._PRICED_EXECUTABLES.pop(k, None)


# ---------------------------------------------------------------------------
# 2. Live Compiled C++17 Verification: kdft/kbox N=1..40, orbit_pair, Spin, MFMA & Zero-Warning ROCm/CUDA
# ---------------------------------------------------------------------------

def test_kdft_and_kbox_line_fft_cpp_parity_n1_to_40(tmp_path: Path):
    if CXX is None:
        pytest.skip("g++ not available")
    harness = tmp_path / "test_line_fft.cc"
    harness.write_text(r"""
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define __device__
#define __host__
#define __forceinline__ inline
#define __HIPCC_RTC__ 1
#define LRX_KBOX_DIRECT_DFT 1
#define LRX_F32 0
struct dim3_s { unsigned x, y, z; };
static dim3_s threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{1,1,1}, gridDim{1,1,1};
struct int2 { int x, y; };
struct int4 { int x, y, z, w; };
inline void __syncthreads() {}
inline double __shfl(double v, int, int) { return v; }
inline float __shfl(float v, int, int) { return v; }
inline void sincospi(double a, double* s, double* c) { *s = std::sin(3.1415926535897932384626433832795 * a); *c = std::cos(3.1415926535897932384626433832795 * a); }
using std::fma; using std::min;
#include "src/ffi/cpp/kdft/kdft_core.h"
#include "src/ffi/cpp/cufft/kbox_stage.cuh"
long long count_reg_muls(int N);
long long count_pow2_muls(int R) {
    if (R <= 4) return 0;
    long long m = 2 * count_pow2_muls(R / 2);
    for (int q = 1; q < R / 2; ++q) { if (4 * q == R) continue; m += (8 * q == R || 8 * q == 3 * R) ? 2 : 4; }
    return m;
}
long long count_bfly_muls(int R) {
    if (R == 2 || R == 4 || R == 8 || R == 16 || R == 32) return count_pow2_muls(R);
    if (R == 3) return 4;
    if (R == 5) return 12;
    if (R >= 11 && kdft::is_prime(R)) return 2 * count_reg_muls(R - 1) + 4LL * (R - 1);
    const int H = (R - 1) / 2; return 4LL * H * H;
}
long long count_reg_muls(int N) {
    if (N <= 1) return 0;
    const kdft::Plan pl = kdft::make_reg_plan(N); long long muls = 0;
    for (int st = 0; st < pl.n; ++st) {
        const int R = pl.r[st], P = pl.p[st], M = N / R;
        for (int i = 0; i < M; ++i) {
            const int k = i % P;
            if (k > 0) for (int r = 1; r < R; ++r) {
                const int m = ((N / (P * R)) * r * k) % N;
                if (m == 0 || 2*m == N || 4*m == N || 4*m == 3*N) continue;
                muls += (8*m == N || 8*m == 3*N || 8*m == 5*N || 8*m == 7*N) ? 2 : 4;
            }
            muls += count_bfly_muls(R);
        }
    }
    return muls;
}
struct cplx32 { float x, y; };
template <int N> void test_n() {
    static constexpr double kPi = 3.1415926535897932384626433832795;
    std::vector<cplx> in(N);
    for (int j = 0; j < N; ++j) in[j] = {std::sin(0.37*(j+1)+0.11*N), std::cos(0.53*(j+1)-0.19*N)};
    for (int dir = 0; dir < 2; ++dir) {
        const double sgn = dir == 0 ? -1.0 : 1.0;
        std::vector<cplx> ref(N, {0.0, 0.0});
        for (int m = 0; m < N; ++m) {
            double rx = 0, ry = 0;
            for (int j = 0; j < N; ++j) {
                const double ang = sgn * 2.0 * kPi * double((m * j) % N) / double(N);
                const double c = std::cos(ang), s = std::sin(ang);
                rx += in[j].x*c - in[j].y*s; ry += in[j].x*s + in[j].y*c;
            }
            ref[m] = {rx, ry};
        }
        std::vector<cplx> a = in, b(5 * N, {0.0, 0.0}); std::vector<cplx32> bf(N);
        for (int j = 0; j < N; ++j) { b[5*j] = in[j]; bf[j] = {float(in[j].x), float(in[j].y)}; }
        kdft::line_reg<N>(a.data(), sgn);
        if (dir == 0) { lrx_kbox::line_fft<N, 0, lrx_kbox::fft_direction::forward>(b.data(), 5); lrx_kbox::line_fft<N, 0, lrx_kbox::fft_direction::forward>(bf.data(), 1); }
        else          { lrx_kbox::line_fft<N, 0, lrx_kbox::fft_direction::inverse>(b.data(), 5); lrx_kbox::line_fft<N, 0, lrx_kbox::fft_direction::inverse>(bf.data(), 1); }
        double norm = 1.0, ek = 0, eb = 0, ef = 0;
        for (int m = 0; m < N; ++m) {
            norm = std::max(norm, std::hypot(ref[m].x, ref[m].y));
            ek = std::max(ek, std::hypot(a[m].x - ref[m].x, a[m].y - ref[m].y));
            eb = std::max(eb, std::hypot(b[5*m].x - ref[m].x, b[5*m].y - ref[m].y));
            ef = std::max(ef, std::hypot(double(bf[m].x) - ref[m].x, double(bf[m].y) - ref[m].y));
        }
        if (ek/norm > 1e-13 || eb/norm > 1e-13 || ef/norm > 1e-5) std::exit(1);
    }
    std::vector<cplx> rt = in;
    lrx_kbox::line_fft<N, 0, lrx_kbox::fft_direction::forward>(rt.data(), 1);
    lrx_kbox::line_fft<N, 0, lrx_kbox::fft_direction::inverse>(rt.data(), 1);
    double norm = 1.0, er = 0;
    for (int j = 0; j < N; ++j) { norm = std::max(norm, std::hypot(in[j].x, in[j].y)); er = std::max(er, std::hypot(rt[j].x/N - in[j].x, rt[j].y/N - in[j].y)); }
    if (er / norm > 1e-13) std::exit(2);
    auto is235 = [](int x){ while(x%2==0)x/=2; while(x%3==0)x/=3; while(x%5==0)x/=5; return x==1; };
    if (N >= 12 && double(4LL*N*N) / double(std::max(1LL, count_reg_muls(N))) < (is235(N) ? 6.0 : 3.0)) std::exit(3);
    const kdft::Plan p1 = kdft::make_reg_plan(N); const lrx_kbox::dft::Plan p2 = lrx_kbox::dft::make_plan(N);
    if (p1.n != p2.n) std::exit(4);
    for (int s = 0; s < p1.n; ++s) if (p1.r[s] != p2.r[s] || p1.p[s] != p2.p[s]) std::exit(5);
}
template <int N> void run_all() { test_n<N>(); if constexpr (N < 40) run_all<N + 1>(); }
int main() { (void)threadIdx;(void)blockIdx;(void)blockDim;(void)gridDim; static_assert(kdft::kRegMax >= 40); run_all<1>(); std::printf("OK\n"); return 0; }
""")
    exe = tmp_path / "test_line_fft"
    _run_cmd([CXX, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", f"-I{REPO_ROOT}", str(harness), "-o", str(exe)])
    assert "OK" in _run_cmd([str(exe)]).stdout


def test_orbit_pair_spin_fastpaths_and_mfma_swizzle_cpp_parity(tmp_path: Path):
    if CXX is None:
        pytest.skip("g++ not available")
    # 1. orbit_pair bijection + lrx_spin_apply_same<1,2,4>
    h1 = tmp_path / "orbit_spin.cc"
    h1.write_text(r"""
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define __device__
#define __host__
#define __global__
#define __shared__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __HIPCC_RTC__ 1
#define LRX_KBOX_DIRECT_DFT 1
#define LRX_NX 4
#define LRX_NY 4
#define LRX_NZ 4
#define LRX_NS 2
#define LRX_TR 8
#define LRX_NT 256
#define LRX_LIVE 0
struct dim3_s { unsigned x, y, z; };
inline dim3_s threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{256,1,1}, gridDim{1,1,1};
struct int2 { int x, y; }; struct int4 { int x, y, z, w; };
inline void __syncthreads() {}
inline double __shfl(double v, int, int) { return v; }
using std::fma; using std::min;
#include "kbox_unfold_kernel.h"
lrx_c2 sm[4096];
template <int SL> void chk(const lrx_c2 (&u)[SL][SL], const lrx_c2 (&g)[SL][SL]) {
    lrx_c2 got[SL][SL], ref[SL][SL];
    lrx_spin_apply_same<SL>(u, g, got);
    for (int a = 0; a < SL; ++a) lrx_spin_row<SL, SL>(u, u, g, a, ref[a]);
    double err = 0, norm = 1.0;
    for (int a = 0; a < SL; ++a) for (int b = 0; b < SL; ++b) {
        norm = std::max(norm, std::hypot(ref[a][b].x, ref[a][b].y));
        err = std::max(err, std::hypot(got[a][b].x - ref[a][b].x, got[a][b].y - ref[a][b].y));
    }
    if (err / norm > 1e-14) std::exit(1);
}
int main() {
    const int sh[][2] = {{1,1},{7,13},{16,32},{17,33},{35,67},{48,19}};
    for (const auto& s : sh) {
        std::vector<int> seen(s[0]*s[1], 0);
        for (int q = 0; q < s[0]*s[1]; ++q) { int r=-1,y=-1; lrx_kbox::orbit_pair(q, s[0], s[1], r, y); if (r<0||r>=s[0]||y<0||y>=s[1]) return 1; seen[r*s[1]+y]++; }
        for (int v : seen) if (v != 1) return 1;
    }
    lrx_c2 g1[1][1]={{{1.3,-0.7}}}, u1i[1][1]={{{1,0}}}, u1n[1][1]={{{-1,0}}}, u1p[1][1]={{{0.6,0.8}}};
    chk<1>(u1i,g1); chk<1>(u1n,g1); chk<1>(u1p,g1);
    lrx_c2 g2[2][2]={{{1.1,-0.3},{0.5,0.9}},{{-0.4,0.7},{1.2,-0.8}}};
    lrx_c2 u2i[2][2]={{{1,0},{0,0}},{{0,0},{1,0}}}, u2n[2][2]={{{-1,0},{0,0}},{{0,0},{-1,0}}};
    lrx_c2 u2d[2][2]={{{0.6,0.8},{0,0}},{{0,0},{-0.28,0.96}}}, u2a[2][2]={{{0,0},{0.8,-0.6}},{{0.36,0.93},{0,0}}};
    lrx_c2 u2f[2][2]={{{0.5,0.3},{-0.7,0.4}},{{0.2,-0.8},{0.6,0.1}}};
    chk<2>(u2i,g2); chk<2>(u2n,g2); chk<2>(u2d,g2); chk<2>(u2a,g2); chk<2>(u2f,g2);
    lrx_c2 g4[4][4], u4i[4][4]={}, u4n[4][4]={}, u4d[4][4]={}, u4f[4][4]={};
    for (int a=0;a<4;++a) { u4i[a][a]={1,0}; u4n[a][a]={-1,0}; u4d[a][a]={std::cos(0.4*(a+1)),std::sin(0.4*(a+1))};
        for (int b=0;b<4;++b) { g4[a][b]={std::sin(0.7*a+1.1*b+0.3),std::cos(0.9*a-0.5*b)}; u4f[a][b]={std::sin(0.3*a+0.8*b+0.1),std::cos(0.5*a-0.7*b)}; } }
    chk<4>(u4i,g4); chk<4>(u4n,g4); chk<4>(u4d,g4); chk<4>(u4f,g4);
    std::printf("OK\n"); return 0;
}
""")
    e1 = tmp_path / "orbit_spin"
    _run_cmd([CXX, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-Wno-maybe-uninitialized",
              f"-I{REPO_ROOT}/src/ffi/cpp/cufft", f"-I{REPO_ROOT}/src/ffi/cpp/kdft", str(h1), "-o", str(e1)])
    assert "OK" in _run_cmd([str(e1)]).stdout

    # 2. MFMA swizzle zero LDS bank conflicts + double-buffered hoisted-Wq GEMM parity
    h2 = tmp_path / "mfma_swiz.cc"
    h2.write_text(r"""
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define __device__
#define __host__
#define __global__
#define __shared__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __AMDGCN__ 1
#define LRX_MFMA 1
#define LRX_DMMA 0
#define LRX_TM 64
#define LRX_TN 64
#define LRX_TK 8
#define ext_vector_type(n) vector_size((n)*8)
struct dim3_s { unsigned x, y, z; };
inline dim3_s threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{256,1,1}, gridDim{1,1,1};
inline void __syncthreads() {}
inline int __syncthreads_and(int p) { return p; }
inline double __shfl(double v, int, int) { return v; }
typedef double lrx_d4_stub __attribute__((vector_size(32)));
inline lrx_d4_stub __builtin_amdgcn_mfma_f64_16x16x4f64(double a, double b, lrx_d4_stub c, int, int, int) {
    lrx_d4_stub r = c; for (int i = 0; i < 4; ++i) r[i] += a * b; return r;
}
#include "active_gemm_kernel.h"
template <typename T, int BM, int BN> void chk_banks() {
    constexpr int eb = sizeof(T) / 4, gl = 32 / eb;
    for (int kc = 0; kc < 8; ++kc) {
        std::vector<int> sa(BM, 0), sb(BN, 0);
        for (int r = 0; r < BM; ++r) { int sr = lrx_mfma_swiz_a<T>(kc, r); if (sr < 0 || sr >= BM) std::exit(1); sa[sr]++; }
        for (int c = 0; c < BN; ++c) { int sc = lrx_mfma_swiz_b<T>(kc, c); if (sc < 0 || sc >= BN) std::exit(1); sb[sc]++; }
        for (int v : sa) if (v != 1) std::exit(1);
        for (int v : sb) if (v != 1) std::exit(1);
    }
    for (int r = 0; r < BM; ++r) { bool u[32]={}; for (int kc=0;kc<8;++kc) { int b0=((kc*BM+lrx_mfma_swiz_a<T>(kc,r))*eb)&31; for(int k=0;k<eb;++k){if(u[(b0+k)&31])std::exit(2);u[(b0+k)&31]=true;} } }
    for (int kc=0;kc<8;++kc) for (int base=0;base<BM;base+=16) for (int g0=0;g0<16;g0+=gl) {
        bool u[32]={}; for (int d=0;d<gl;++d) { int li=g0+d, ar=((li&3)<<2)|(li>>2), b0=((kc*BM+lrx_mfma_swiz_a<T>(kc,base+ar))*eb)&31; for(int k=0;k<eb;++k){if(u[(b0+k)&31])std::exit(3);u[(b0+k)&31]=true;} }
    }
    for (int kc=0;kc<8;++kc) for (int g0=0;g0<BN;g0+=gl) {
        bool u[32]={}; for (int d=0;d<gl;++d) { int b0=((kc*BN+lrx_mfma_swiz_b<T>(kc,g0+d))*eb)&31; for(int k=0;k<eb;++k){if(u[(b0+k)&31])std::exit(4);u[(b0+k)&31]=true;} }
    }
}
template <typename T, int WT> void sim(const T* Aq, const T* Bq, const T* Wq, int m, int k, int n, int lo, int hi, int r0, int c0, T al, T be, T* Cq) {
    constexpr int NT = WT/16, BM = 2*WT, BN = 2*WT, TK = 8, EA = BM*TK/256, EB = TK*BN/256;
    const T z = lrx_zero(T()); T As[2][TK][BM], Bs[2][TK][BN], ra[256][EA], rb[256][EB];
    double cr[4][NT][NT][16][16]={}, ci[4][NT][NT][16][16]={};
    auto fetch = [&](int k0) { for (int t=0;t<256;++t) {
        int kc=t%TK, kka=k0+kc; T wv=(Wq&&kka<hi)?Wq[kka]:z;
        for (int x=0;x<EA;++x) { int e=t+x*256, i=r0+e/TK; T v=z; if(i<m&&kka<hi){v=Aq[(long long)i*k+kka]; if(Wq)v=lrx_mul(v,wv);} ra[t][x]=v; }
        for (int x=0;x<EB;++x) { int e=t+x*256, kr=e/BN, jc=e-kr*BN, jj=c0+jc, kk=k0+kr; T v=(kk<hi&&jj<n)?lrx_conj(Bq[(long long)kk*n+jj]):z; rb[t][x]=v; }
    }};
    auto store = [&](int b) { for (int t=0;t<256;++t) {
        int kc=t%TK;
        for (int x=0;x<EA;++x) As[b][kc][lrx_mfma_swiz_a<T>(kc,(t+x*256)/TK)] = ra[t][x];
        for (int x=0;x<EB;++x) { int e=t+x*256, kr=e/BN; Bs[b][kr][lrx_mfma_swiz_b<T>(kr,e-kr*BN)] = rb[t][x]; }
    }};
    if (lo < hi) { fetch(lo); store(0); int cur=0;
        for (int k0=lo; k0<hi; k0+=TK, cur^=1) {
            if (k0+TK<hi) fetch(k0+TK);
            for (int ks=0;ks<TK;ks+=4) for (int w=0;w<4;++w) { int wr=w>>1, wc=w&1;
                for (int rt=0;rt<NT;++rt) for (int ct=0;ct<NT;++ct) for (int lk=0;lk<4;++lk) { int kc=ks+lk;
                    for (int i16=0;i16<16;++i16) { T av=As[cur][kc][lrx_mfma_swiz_a<T>(kc,wr*WT+rt*16+i16)];
                        for (int j16=0;j16<16;++j16) { T bv=Bs[cur][kc][lrx_mfma_swiz_b<T>(kc,wc*WT+ct*16+j16)];
                            cr[w][rt][ct][i16][j16]+=av.re*bv.re-av.im*bv.im; ci[w][rt][ct][i16][j16]+=av.re*bv.im+av.im*bv.re; } } } }
            if (k0+TK<hi) store(cur^1);
        }
    }
    for (int w=0;w<4;++w) { int wr=w>>1, wc=w&1;
        for (int rt=0;rt<NT;++rt) for (int ct=0;ct<NT;++ct) for (int i16=0;i16<16;++i16) { int i=r0+wr*WT+rt*16+i16; if (i>=m) continue;
            for (int j16=0;j16<16;++j16) { int j=c0+wc*WT+ct*16+j16; if (j>=n) continue;
                Cq[(long long)i*n+j]=lrx_add(lrx_mul(al,lrx_acc(cr[w][rt][ct][i16][j16],ci[w][rt][ct][i16][j16],T())),lrx_mul(be,Cq[(long long)i*n+j])); } } }
}
int main() {
    chk_banks<lrx_z,64,64>(); chk_banks<lrx_z,32,32>(); chk_banks<double,64,64>(); chk_banks<double,32,32>();
    const int m=70, k=37, n=67, lo=5, hi=28; const double qn=lrx_qnan();
    std::vector<lrx_z> A(m*k), B(k*n), W(k), C(m*n), Cr(m*n);
    for(int i=0;i<m;++i) for(int kk=0;kk<k;++kk) A[i*k+kk]=(kk>=lo&&kk<hi)?lrx_z{std::sin(0.13*i+0.29*kk),std::cos(0.17*i-0.23*kk)}:lrx_z{qn,qn};
    for(int kk=0;kk<k;++kk){ W[kk]=(kk>=lo&&kk<hi)?lrx_z{std::cos(0.31*kk),std::sin(0.19*kk)}:lrx_z{qn,qn};
        for(int j=0;j<n;++j) B[kk*n+j]=(kk>=lo&&kk<hi)?lrx_z{std::cos(0.11*kk+0.37*j),std::sin(0.21*kk-0.13*j)}:lrx_z{qn,qn}; }
    const lrx_z al{1.25,-0.5}, be{0.35,0.2};
    for(int i=0;i<m*n;++i) C[i]=Cr[i]={std::sin(0.07*i),std::cos(0.09*i)};
    for(int i=0;i<m;++i) for(int j=0;j<n;++j){ lrx_z s{0,0}; for(int kk=lo;kk<hi;++kk) lrx_mac(s,lrx_mul(A[i*k+kk],W[kk]),lrx_conj(B[kk*n+j])); Cr[i*n+j]=lrx_add(lrx_mul(al,s),lrx_mul(be,Cr[i*n+j])); }
    for (int wt : {32, 16}) {
        auto Cg = C; int bm = 2 * wt;
        for (int r0=0;r0<m;r0+=bm) for (int c0=0;c0<n;c0+=bm) { if(wt==32) sim<lrx_z,32>(A.data(),B.data(),W.data(),m,k,n,lo,hi,r0,c0,al,be,Cg.data()); else sim<lrx_z,16>(A.data(),B.data(),W.data(),m,k,n,lo,hi,r0,c0,al,be,Cg.data()); }
        double err=0, norm=1; for (int i=0;i<m*n;++i) { if(!std::isfinite(Cg[i].re)||!std::isfinite(Cg[i].im)) return 5; norm=std::max(norm,std::hypot(Cr[i].re,Cr[i].im)); err=std::max(err,std::hypot(Cg[i].re-Cr[i].re,Cg[i].im-Cr[i].im)); }
        if (err/norm > 1e-13) return 6;
    }
    std::printf("OK\n"); return 0;
}
""")
    e2 = tmp_path / "mfma_swiz"
    _run_cmd([CXX, "-std=c++17", "-O2", "-mavx", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
              f"-I{REPO_ROOT}/src/ffi/cpp/active_gemm", str(h2), "-o", str(e2)])
    assert "OK" in _run_cmd([str(e2)]).stdout


def test_rocm_host_tus_device_kernels_and_cuda_dmma_zero_warnings(tmp_path: Path):
    if CXX is None:
        pytest.skip("g++ not available")
    import jax.ffi

    # Mock HIP runtime + generated headers for -DLORRAX_FFI_ROCM=1 host syntax check
    (tmp_path / "hip").mkdir(parents=True, exist_ok=True)
    (tmp_path / "generated").mkdir(parents=True, exist_ok=True)
    (tmp_path / "hip" / "hip_runtime_api.h").write_text(r"""
#pragma once
#include <cstddef>
enum hipError_t { hipSuccess = 0, hipErrorOutOfMemory = 2 };
typedef void* hipStream_t; typedef void* hipEvent_t; typedef void* hipModule_t; typedef void* hipFunction_t;
enum hipMemcpyKind { hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2, hipMemcpyDeviceToDevice = 3 };
#define hipStreamNonBlocking 1u
#define hipEventDisableTiming 2u
#define hipHostMallocDefault 0u
enum hipDeviceAttribute_t { hipDeviceAttributeMultiprocessorCount = 63 };
struct hipDeviceProp_t { char gcnArchName[256]; };
extern "C" {
const char* hipGetErrorName(hipError_t); const char* hipGetErrorString(hipError_t);
hipError_t hipGetDevice(int*); hipError_t hipSetDevice(int);
hipError_t hipDeviceGetAttribute(int*, hipDeviceAttribute_t, int);
hipError_t hipStreamCreateWithFlags(hipStream_t*, unsigned); hipError_t hipStreamDestroy(hipStream_t);
hipError_t hipStreamSynchronize(hipStream_t); hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t, unsigned);
hipError_t hipEventCreateWithFlags(hipEvent_t*, unsigned); hipError_t hipEventDestroy(hipEvent_t);
hipError_t hipEventRecord(hipEvent_t, hipStream_t); hipError_t hipEventSynchronize(hipEvent_t);
hipError_t hipMemcpyAsync(void*, const void*, size_t, hipMemcpyKind, hipStream_t);
hipError_t hipMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, hipMemcpyKind, hipStream_t);
hipError_t hipMemsetAsync(void*, int, size_t, hipStream_t);
hipError_t hipMalloc(void**, size_t); hipError_t hipMemcpy(void*, const void*, size_t, hipMemcpyKind);
hipError_t hipPeekAtLastError(); hipError_t hipGetDeviceProperties(hipDeviceProp_t*, int);
hipError_t hipHostMalloc(void**, size_t, unsigned); hipError_t hipHostFree(void*);
}
""")
    for name, body in {
        "kbox_stage_src.h": 'namespace lorrax_ffi::kbox { inline constexpr const char kHeaderName[] = "kbox_stage.cuh"; inline constexpr const char kHeaderSrc[] = ""; }',
        "kbox_unfold_src.h": 'namespace lorrax_ffi::kbox_unfold { inline constexpr const char kKernelSrc[] = ""; }',
        "kbox_rspace_src.h": 'namespace lorrax_ffi::kbox_rspace { inline constexpr const char kKernelSrc[] = ""; }',
        "kbox_parent_src.h": 'namespace lorrax_ffi::kbox_parent { inline constexpr const char kKernelSrc[] = ""; }',
        "kbox_plane_src.h": 'namespace lorrax_ffi::kbox_plane { inline constexpr const char kKernelSrc[] = ""; }',
        "kconv_outer_src.h": 'namespace lorrax_ffi::kconv_outer_rocm { inline constexpr const char kKernelSrc[] = ""; }',
        "kdft_klead_src.h": 'namespace lorrax_ffi::kdft { inline constexpr const char kKernelSrc[] = ""; inline constexpr const char kCoreSrc[] = ""; inline constexpr const char kPlanSrc[] = ""; }',
        "kdft_kminor_src.h": 'namespace lorrax_ffi::kdft { inline constexpr const char kKminorSrc[] = ""; }',
        "plane_gather_src.h": 'namespace lorrax_ffi::plane_gather { inline constexpr const char kKernelSrc[] = ""; }',
        "active_gemm_src.h": 'namespace lorrax_ffi::active_gemm { inline constexpr const char kKernelSrc[] = ""; }',
    }.items():
        (tmp_path / "generated" / name).write_text("#pragma once\n" + body + "\n")

    jax_inc = jax.ffi.include_dir()
    for tu in ("src/ffi/cpp/kdft/kbox_unfold_ffi.cc", "src/ffi/cpp/kdft/kbox_rspace_ffi.cc",
               "src/ffi/cpp/kdft/kbox_parent_ffi.cc", "src/ffi/cpp/kdft/kbox_plane_ffi.cc",
               "src/ffi/cpp/kdft/kdft_klead_ffi.cc", "src/ffi/cpp/kdft/kdft_kminor_ffi.cc",
               "src/ffi/cpp/kdft/plane_gather_ffi.cc", "src/ffi/cpp/kdft/kconv_outer_rocm_ffi.cc",
               "src/ffi/cpp/active_gemm/active_gemm_device_ffi.cc"):
        _run_cmd([CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-DLORRAX_FFI_ROCM=1", "-fsyntax-only",
                  "-isystem", str(jax_inc), "-isystem", str(tmp_path),
                  f"-I{REPO_ROOT}/src/ffi/cpp", f"-I{REPO_ROOT}/src/ffi/cpp/common", f"-I{tmp_path}", str(REPO_ROOT / tu)])

    # ROCm device kernel variants + MFMA
    (tmp_path / "hiprtc_stub.h").write_text(r"""
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#define __device__
#define __host__
#define __global__
#define __shared__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__
#define __HIPCC_RTC__ 1
#define LRX_KBOX_DIRECT_DFT 1
struct dim3_s { unsigned x, y, z; };
inline dim3_s threadIdx{0,0,0}, blockIdx{0,0,0}, blockDim{256,1,1}, gridDim{1,1,1};
struct int2 { int x, y; }; struct int4 { int x, y, z, w; };
inline void __syncthreads() {}
inline int __syncthreads_and(int p) { return p; }
inline double __shfl(double v, int, int) { return v; }
inline float __shfl(float v, int, int) { return v; }
inline void sincospi(double a, double* s, double* c) { *s = std::sin(3.14159265358979323846 * a); *c = std::cos(3.14159265358979323846 * a); }
inline void sincospif(float a, float* s, float* c) { *s = std::sin(3.14159265f * a); *c = std::cos(3.14159265f * a); }
using std::fma; using std::min; using std::max;
#if defined(LRX_MFMA) && LRX_MFMA
typedef double lrx_d4_mock __attribute__((vector_size(32)));
inline lrx_d4_mock __builtin_amdgcn_mfma_f64_16x16x4f64(double a, double b, lrx_d4_mock c, int, int, int) {
    lrx_d4_mock r = c; for (int i = 0; i < 4; ++i) r[i] += a * b; return r;
}
#endif
""")
    dev_cfgs = [
        ("kbox_unfold_kernel.h", ["-DLRX_NX=8", "-DLRX_NY=8", "-DLRX_NZ=8", "-DLRX_NS=2", "-DLRX_TR=8", "-DLRX_NT=256", "-DLRX_M7F=1", "-DLRX_M7F_SMEM_KOUT=1", "-DLRX_M7F_SMEM_SPIN=2", "-DLRX_LIVE=1"]),
        ("kbox_unfold_kernel.h", ["-DLRX_NX=4", "-DLRX_NY=4", "-DLRX_NZ=4", "-DLRX_NS=4", "-DLRX_TR=16", "-DLRX_NT=256", "-DLRX_M7F=1", "-DLRX_M7F_SMEM_SPIN=2", "-DLRX_LIVE=1"]),
        ("kbox_unfold_kernel.h", ["-DLRX_NX=12", "-DLRX_NY=12", "-DLRX_NZ=12", "-DLRX_NS=2", "-DLRX_TR=16", "-DLRX_NT=256", "-DLRX_NT2=256", "-DLRX_ARM=2", "-DLRX_LIVE=1"]),
        ("kbox_unfold_kernel.h", ["-DLRX_NX=20", "-DLRX_NY=20", "-DLRX_NZ=20", "-DLRX_NS=2", "-DLRX_TR=8", "-DLRX_NT=256", "-DLRX_NT2=256", "-DLRX_ARM=1", "-DLRX_LIVE=1"]),
        ("kbox_unfold_kernel.h", ["-DLRX_NX=4", "-DLRX_NY=4", "-DLRX_NZ=4", "-DLRX_NS=4", "-DLRX_WA=2", "-DLRX_WB=2", "-DLRX_TR=20", "-DLRX_NT=256", "-DLRX_LIVE=1"]),
        ("kbox_rspace_kernel.h", ["-DLRX_MODE=11", "-DLRX_ARM=0", "-DLRX_M11F=1", "-DLRX_M11Q=1", "-DLRX_COMPLETE=1", "-DLRX_ACC_F64=1", "-DLRX_VTX=0", "-DLRX_NX=6", "-DLRX_NY=6", "-DLRX_NZ=6", "-DLRX_NS=1", "-DLRX_NSR=1", "-DLRX_TR=8", "-DLRX_NT=256", "-DLRX_LIVE=1"]),
        ("kbox_rspace_kernel.h", ["-DLRX_MODE=11", "-DLRX_ARM=1", "-DLRX_M11F=0", "-DLRX_M11Q=1", "-DLRX_COMPLETE=1", "-DLRX_ACC_F64=1", "-DLRX_VTX=0", "-DLRX_NX=8", "-DLRX_NY=8", "-DLRX_NZ=8", "-DLRX_NS=4", "-DLRX_NSR=4", "-DLRX_TR=16", "-DLRX_QTP=16", "-DLRX_NT=256", "-DLRX_NT2=256", "-DLRX_LIVE=1"]),
        ("kbox_parent_kernel.h", ["-DLRX_NX=6", "-DLRX_NY=6", "-DLRX_NZ=6", "-DLRX_NS=2", "-DLRX_NO=2", "-DLRX_NT=256", "-DLRX_ZR=2", "-DLRX_CM=1", "-DLRX_CONJ_CLOSE=1"]),
        ("kbox_parent_kernel.h", ["-DLRX_NX=8", "-DLRX_NY=8", "-DLRX_NZ=8", "-DLRX_NS=2", "-DLRX_NO=1", "-DLRX_NT=256", "-DLRX_ZR=2", "-DLRX_CM=1", "-DLRX_CONJ_CLOSE=1", "-DLRX_EQ_WIN=1"]),
        ("kbox_plane_kernel.h", ["-DLRX_NX=6", "-DLRX_NY=6", "-DLRX_NZ=6", "-DLRX_NS=2", "-DLRX_NO=2", "-DLRX_NT=256", "-DLRX_ZR=2", "-DLRX_CONJ_CLOSE=1"]),
        ("kbox_plane_kernel.h", ["-DLRX_NX=8", "-DLRX_NY=8", "-DLRX_NZ=8", "-DLRX_NS=2", "-DLRX_NO=1", "-DLRX_NT=256", "-DLRX_ZR=2", "-DLRX_CONJ_CLOSE=1", "-DLRX_EQ_WIN=1"]),
        ("plane_gather_kernel.h", ["-DLRX_NB=36", "-DLRX_NC=30", "-DLRX_B1=9", "-DLRX_C1=5", "-DLRX_ROWS=18", "-DLRX_PB=1", "-DLRX_NT=256"]),
    ]
    tu = tmp_path / "dev_check.cc"
    for hdr, defs in dev_cfgs:
        tu.write_text(f'#include "hiprtc_stub.h"\n#include "{hdr}"\n')
        _run_cmd([CXX, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-fsyntax-only",
                  f"-I{tmp_path}", f"-I{REPO_ROOT}/src/ffi/cpp/cufft", f"-I{REPO_ROOT}/src/ffi/cpp/kdft", *defs, str(tu)])

    mfma_tu = tmp_path / "mfma_check.cc"
    mfma_tu.write_text('#include "hiprtc_stub.h"\n#define ext_vector_type(n) vector_size((n)*8)\n#include "active_gemm_kernel.h"\n')
    _run_cmd([CXX, "-std=c++17", "-mavx", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-fsyntax-only",
              "-D__AMDGCN__=1", "-DLRX_MFMA=1", "-DLRX_DMMA=0", "-DLRX_TM=64", "-DLRX_TN=64", "-DLRX_TK=8",
              f"-I{tmp_path}", f"-I{REPO_ROOT}/src/ffi/cpp/active_gemm", str(mfma_tu)])

    if NVCC is not None:
        cu = tmp_path / "cuda_dmma.cu"
        cu.write_text('#include "active_gemm_kernel.h"\n')
        for st in (2, 3):
            _run_cmd([NVCC, "-std=c++17", "-arch=sm_80", "-c", "-DLRX_DMMA=1", f"-DLRX_DMMA_STAGES={st}", "-DLRX_MFMA=0",
                      "-Xcompiler", "-Wall,-Wextra,-Werror", f"-I{REPO_ROOT}/src/ffi/cpp/active_gemm", str(cu), "-o", str(tmp_path / f"dmma_{st}.o")])


# ---------------------------------------------------------------------------
# 3. CUDA GPU Parity Tests (skipped cleanly on CPU-only runs)
# ---------------------------------------------------------------------------

def test_gpu_kconv_modes_3_7_8_11_and_occupancy():
    mesh = _gpu_mesh(require_p4=True)
    from ffi import fft as F
    from symmetry_maps import device_load_tables
    if F.kconv_backend(mesh) != "mathdx":
        pytest.skip("requires CUDA mathdx backend")
    rng = np.random.default_rng(101)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])

    # Mode 3 Gamma identity short-circuit
    arr = wf.cgrand(rng, 1, 4 * px, 4 * py)
    x = wf.put(arr, mesh, P(None, "x", "y"))
    fn3 = F.make_kfft_klead(mesh, (1, 1, 1), P(None, None, None, "x", "y"), kind="fftn", norm="ortho")
    assert F.KFFT_KLEAD_TARGET not in jax.jit(fn3).lower(x).as_text()
    np.testing.assert_array_equal(wf.gather(fn3(x)), arr)
    with pytest.raises(TypeError):
        fn3(wf.put(np.ones((1, 4 * px, 4 * py), np.float64), mesh, P(None, "x", "y")))

    # Mode 7 m7f/TT/split + dead _kf check + live zero_dead + 48 KiB SMEM boundary
    g_spec, w_spec = P(None, "x", None, "y", None), P(None, "x", "y")
    for kg, ns, m, want_kf in (((4, 4, 4), 2, 6, True), ((4, 4, 4), 4, 6, False), ((14, 14, 14), 2, 6, False), ((11, 18, 15), 2, 4, False)):
        nk, mu = int(np.prod(kg)), m * px
        tg = _unfold_tables(rng, nk, 4, m, m, ns, (px, py), mixed_spin=True)
        G = wf.put(wf.cgrand(rng, 4, mu, ns, mu, ns), mesh, g_spec)
        Gt = wf.put(wf.cgrand(rng, 4, mu, ns, mu, ns), mesh, g_spec)
        Wp = F.make_kconv_klead(mesh, kg, P(None, None, None, None, "x", None, "y"), P(None, None, None, "x", "y"), norm="ortho", mult=0.7).prep(
            wf.put(wf.cgrand(rng, nk, mu, mu), mesh, w_spec))
        live = wf.put_rep(np.asarray([1, m - 1], np.int32), mesh)
        fn7 = F.make_kconv_klead_unfold(mesh, kg, tg, store_rows=[0, 3, 7, 11], norm="ortho", mult=0.7)
        hlo = jax.jit(lambda g, gt, w, lv: fn7(g, gt, w, live=lv)).lower(G, Gt, Wp, live).as_text()
        assert (F.KCONV_KLEAD_UNFOLD_TARGET in hlo) == want_kf
        got = wf.gather(fn7(G, Gt, Wp, live=live))
        with F.xla_reference():
            ref = wf.gather(F.make_kconv_klead_unfold(mesh, kg, tg, store_rows=[0, 3, 7, 11], norm="ortho", mult=0.7)(G, Gt, Wp, live=live))
        assert wf.rel_err(got, ref) <= 1e-12

    # Mode 8 single-arm (4^3) & split-arm (8^3) Lorentz parity
    vl = (((0, 1, 2, 3), (1, 1, 1, 1)), ((3, 2, 1, 0), (-1j, 1j, -1j, 1j)))
    for kg in ((4, 4, 4), (8, 8, 8)):
        nk, m = int(np.prod(kg)), 2
        mu = m * px
        tg = _unfold_tables(rng, nk, 4, m, m, 4, (px, py), mixed_spin=True)
        tw = _unfold_tables(rng, nk, 4, m, m, 2, (px, py), mixed_spin=True)
        G, Gt = (wf.put(wf.cgrand(rng, 4, mu, 4, mu, 4), mesh, g_spec) for _ in range(2))
        W, Wt = (wf.put(wf.cgrand(rng, 4, mu, 2, mu, 2), mesh, g_spec) for _ in range(2))
        gl, wl = device_load_tables(tg, mesh), device_load_tables(tw, mesh)
        fn8 = F.make_kconv_lorentz_unfold(mesh, kg, tg, w_tables=tw, left_vertices=vl, right_vertices=vl, store_rows=[0, 3, nk - 1], norm="ortho", mult=0.7)
        with F.xla_reference():
            ref8 = F.make_kconv_lorentz_unfold(mesh, kg, tg, w_tables=tw, left_vertices=vl, right_vertices=vl, store_rows=[0, 3, nk - 1], norm="ortho", mult=0.7)
        assert wf.rel_err(wf.gather(fn8(G, Gt, W, Wt, load=gl, w_load=wl)), wf.gather(ref8(G, Gt, W, Wt, load=gl, w_load=wl))) <= 1e-12

    # Mode 11 small-nk, 4^3 m11f/m11q, m=35 orbit blocks + A100 occupancy >= 2 blocks/SM
    for kg, ns, m in (((1, 1, 1), 2, 6), ((3, 3, 3), 2, 6), ((4, 4, 4), 2, 35), ((4, 4, 4), 1, 8)):
        nk, mu = int(np.prod(kg)), m * px
        tg = _unfold_tables(rng, nk, 3, m, m, ns, (px, py))
        Gv, Gvt, Gc, Gct = (wf.put(wf.cgrand(rng, 3, mu, ns, mu, ns), mesh, g_spec) for _ in range(4))
        a2, live = wf.put_rep(wf.cgrand(rng, 2), mesh), wf.put_rep(np.asarray([1, m - 2], np.int32), mesh)
        acc = wf.put(wf.cgrand(rng, 2, nk, mu, mu), mesh, P(None, None, "x", "y"))
        fn11 = F.make_kconv_chi_unfold(mesh, kg, tg, n_out=2, complete=True, norm="ortho")
        with F.xla_reference():
            ref11 = F.make_kconv_chi_unfold(mesh, kg, tg, n_out=2, complete=True, norm="ortho")
        assert wf.rel_err(wf.gather(fn11(acc, Gv, Gc, a2, Gvt, Gct, live=live)), wf.gather(ref11(acc, Gv, Gc, a2, Gvt, Gct, live=live))) <= 1e-12

    cache_dir = F.cubin_cache_dir()
    if cache_dir and F._optin_smem_bytes() == 166912:
        assert not glob.glob(os.path.join(cache_dir, "*.lock"))
        cubins = sorted(glob.glob(os.path.join(cache_dir, "kconv_m11_4x4x4_ns2_sm80_*.cubin")), key=os.path.getmtime)
        if cubins:
            raw = open(cubins[-1], "rb").read()
            elf = ctypes.create_string_buffer(raw[raw.find(b"\x7fELF"):])
            cu = ctypes.CDLL("libcuda.so.1")
            mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
            assert cu.cuModuleLoadData(ctypes.byref(mod), elf) == 0
            try:
                assert cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"lrx_kconv") == 0
                stat, blk = ctypes.c_int(), ctypes.c_int()
                assert cu.cuFuncGetAttribute(ctypes.byref(stat), 1, fn) == 0 and stat.value == 0
                assert cu.cuFuncSetAttribute(fn, 8, 82944) == 0 and cu.cuFuncSetAttribute(fn, 9, 100) == 0
                assert cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(blk), fn, 512, 82944) == 0 and blk.value >= 2
            finally:
                cu.cuModuleUnload(mod)


def test_gpu_kconv_modes_0_1_6_10_prewarm_active_gemm_fourier_and_potrf():
    mesh = _gpu_mesh(require_p4=True)
    from ffi import fft as F
    from distrib_la._cusolvermp import batched_distributed_cholesky, batched_distributed_potrs, cholesky_handle_to_natural_L
    from distrib_la import _active_local_device as dvc
    import common.fourier_plan as fp

    rng = np.random.default_rng(701)
    # Mode 10 prime-power planes
    for nb, nc in ((64, 64), (128, 64)):
        occ = rng.random(nb * nc) < 0.45
        n_col = int(occ.sum())
        pfc = np.full(nb * nc, n_col, np.int64); pfc[occ] = np.arange(n_col)
        Fc = wf.put_rep(wf.cgrand(rng, 2, 3, n_col), mesh)
        f10 = F.make_plane_fft_gather(mesh, pfc, n_col, (nb, nc))
        assert f10.route == "mathdx"
        with F.xla_reference():
            r10 = F.make_plane_fft_gather(mesh, pfc, n_col, (nb, nc))
        assert wf.rel_err(wf.gather(jax.shard_map(f10, mesh=mesh, in_specs=(P(),), out_specs=P(), check_vma=False)(Fc)),
                          wf.gather(jax.shard_map(r10, mesh=mesh, in_specs=(P(),), out_specs=P(), check_vma=False)(Fc))) <= 1e-12

    # Cached probe JIT
    F._probe_kconv_compile(mesh)
    F._probe_kconv_compile(mesh)

    # Relabeled distributed Cholesky (n=640, mrhs=1024 + mid-batch non-PD + n=64 handle)
    for n, mrhs in ((640, 320), (640, 1024)):
        M = wf.cgrand(rng, 2, n, n)
        H = M @ np.conj(np.swapaxes(M, -1, -2)) + (n * 0.5) * np.eye(n)[None]
        B = wf.cgrand(rng, 2, n, mrhs)
        L = batched_distributed_cholesky(wf.put(H, mesh, P(None, "x", "y")), mesh=mesh)
        X = wf.gather(batched_distributed_potrs(L, wf.put(B, mesh, P(None, "x", "y")), mesh=mesh))
        assert float(np.linalg.norm(H @ X - B)) / float(np.linalg.norm(B)) < 1e-12
    M64 = wf.cgrand(rng, 2, 64, 64)
    H64 = M64 @ np.conj(np.swapaxes(M64, -1, -2)) + 20.0 * np.eye(64)[None]
    L64 = wf.gather(cholesky_handle_to_natural_L(batched_distributed_cholesky(wf.put(H64, mesh, P(None, "x", "y")), mesh=mesh)))
    assert float(np.linalg.norm(L64 @ np.conj(np.swapaxes(L64, -1, -2)) - H64)) / float(np.linalg.norm(H64)) < 1e-12

    # active_gemm DMMA (64x64 3-stage, 32x32 2-stage, nb=300 coop bounds + NaN poison + conj_b)
    dvc.require_active_local_device("CUDA")
    for nq, m, k, n in ((16, 130, 36, 127), (16, 156, 96, 156), (300, 17, 32, 19)):
        a, b, w, c = wf.cgrand(rng, nq, m, k), wf.cgrand(rng, nq, k, n), wf.cgrand(rng, nq, k), wf.cgrand(rng, nq, m, n)
        lo = rng.integers(0, k // 2, nq, dtype=np.int32)
        hi = np.minimum(k, lo + rng.integers(0, k // 2 + 1, nq, dtype=np.int32)).astype(np.int32)
        lo[0], hi[0] = 0, 0
        bnds = np.stack([lo, hi], 1)
        ref = np.zeros((nq, m, n), np.complex128)
        for q, (l, h) in enumerate(bnds):
            ref[q] = (a[q, :, l:h] * w[q, l:h]) @ b[q, l:h]
            dead = np.r_[0:l, h:k]
            a[q, :, dead] = np.nan; b[q, dead, :] = np.nan; w[q, dead] = np.nan
        al, be = np.complex128(1.25 - 0.5j), np.complex128(0.35 + 0.2j)
        got = np.asarray(jax.jit(lambda A, B, BD, W, C: dvc.active_local_device(A, B, BD, W, C, alpha=al, beta=be))(
            jnp.asarray(a), jnp.asarray(b), jnp.asarray(bnds), jnp.asarray(w), jnp.asarray(c)))
        assert wf.rel_err(got, al * ref + be * c) <= 1e-13
        got_cj = np.asarray(jax.jit(lambda A, B, BD, W, C: dvc.active_local_device(A, B, BD, W, C, alpha=al, beta=be, conj_b=True))(
            jnp.asarray(a), jnp.asarray(np.conj(b)), jnp.asarray(bnds), jnp.asarray(w), jnp.asarray(c)))
        assert np.array_equal(got_cj, got, equal_nan=True)

    # LocalFourierPlan compact hash + unit-FFT axis parity
    saved_rows, saved_leg = dict(fp.GEMM_CROSSOVER), fp._default_leg
    fp.GEMM_CROSSOVER["GATE unit-fft"] = (range(20, 21), range(20, 21), 1.0, range(20, 21))
    try:
        plan = fp.LocalFourierPlan((1, 20, 16), (-3, -2, -1), sign=-1, norm="ortho",
                                   in_support={-2: np.arange(-5, 6) % 20}, mesh=mesh, device_kind="GATE unit-fft")
        spec = P(tuple(mesh.axis_names))
        x = wf.put(wf.cgrand(rng, 8, 1, 11, 16), mesh, spec)
        out = {}
        for leg in ("ffi", "xla"):
            fp._default_leg = (lambda leg=leg: leg)
            f = jax.jit(jax.shard_map(plan, mesh=mesh, in_specs=spec, out_specs=spec))
            out[leg] = wf.gather(f(x))
            np.testing.assert_array_equal(wf.gather(f(x)), out[leg])
        assert wf.rel_err(out["ffi"], out["xla"]) <= 1e-12
    finally:
        fp._default_leg = saved_leg
        fp.GEMM_CROSSOVER.clear(); fp.GEMM_CROSSOVER.update(saved_rows)


# ==========================================================================
# Source: tests/test_w12_cuda_roofline.py
# ==========================================================================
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

REPO = Path(__file__).resolve().parents[2]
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
                      "static_assert(sizeof(DecodeGeo) == 176);\n")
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
    # BT_REG=2 unlocked for 8x8x1 MB=1 staged (kw*mb_chunk == 4 <= 4) + in-kernel c_blk chunking.
    assert "max_axis == 8 && (kw * mb_chunk > 4 || vstage == 0)" in src
    assert "LRX_CCHUNK" in src
    assert "kconv-outer-dec-v2" in src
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
    for nx, ny, nz, kk, mb_chunk, cchunk, vreal, vstage, bt_reg in [
        (4, 4, 4, 4, 1, 0, 1, 1, 2),
        (4, 4, 4, 8, 1, 0, 1, 1, 2),
        (4, 4, 4, 4, 1, 0, 0, 0, 2),
        (4, 4, 4, 8, 1, 0, 0, 0, 2),
        (8, 8, 1, 8, 1, 0, 1, 1, 2),
        # In-kernel c_blk chunking (4x4x4 nc=24/32/48 -> mb_chunk=2, cchunk=1; 8x8x1 nc=24/32 -> mb_chunk=1, cchunk=1).
        (4, 4, 4, 4, 2, 1, 1, 1, 1),
        (4, 4, 4, 8, 2, 1, 1, 1, 1),
        (4, 4, 4, 8, 2, 1, 0, 0, 1),
        (8, 8, 1, 8, 1, 1, 1, 1, 2),
        (8, 8, 1, 8, 1, 1, 0, 0, 1),
        (8, 8, 1, 8, 1, 1, 0, 1, 2),
    ]:
        opts = [
            "--std=c++17", "--device-as-default-execution-space",
            "--gpu-architecture=compute_80", "-DLRX_SM=800",
            f"-DLRX_NX={nx}", f"-DLRX_NY={ny}", f"-DLRX_NZ={nz}",
            f"-DLRX_K={kk}", "-DLRX_THREADS=512", "-DLRX_MINB=1",
            f"-DLRX_MB={mb_chunk}", f"-DLRX_CCHUNK={cchunk}", "-DLRX_CONJ=1", "-DLRX_FMA=0",
            f"-DLRX_VSTAGE={vstage}", f"-DLRX_VREAL={vreal}",
            "-DLRX_REGMODE=2", f"-DLRX_BTREG={bt_reg}",
        ]
        ptx = _nvrtc_compile_to_ptx(
            dec_src, f"kconv_outer_dec_{nx}x{ny}x{nz}_K{kk}_mb{mb_chunk}_cc{cchunk}_vr{vreal}.cu",
            opts, headers,
        )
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

    # Verify exact headerless NVRTC compilation and 0-stack / 0-spill ptxas sm_80 across all 10 entries
    # (4 lrx_lg_project_* + 4 lrx_lg_presum_* + 2 lrx_lg_copy_trim_*).
    ptx = _nvrtc_compile_to_ptx(lg, "lrx_lg_project.cu", ["-std=c++17", "--gpu-architecture=compute_80"])
    if ptx is not None:
        _ptxas_sm80_assert_zero_spills(ptx, expected_entries=10)


# ==========================================================================
# Source: tests/test_w17_nvrtc_prewarm.py
# ==========================================================================
import contextlib
import ctypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

REPO__w17_nvrtc_prewarm = Path(__file__).resolve().parents[2]
CPP_DIR__w17_nvrtc_prewarm = REPO__w17_nvrtc_prewarm / "src" / "ffi" / "cpp"
COMMON_DIR__w17_nvrtc_prewarm = CPP_DIR__w17_nvrtc_prewarm / "common"
CUFFT_DIR__w17_nvrtc_prewarm = CPP_DIR__w17_nvrtc_prewarm / "cufft"


def _find_ptxas__w17_nvrtc_prewarm() -> str | None:
    p = shutil.which("ptxas")
    if p:
        return p
    for base in (os.environ.get("CUDA_HOME", ""), "/usr/local/cuda"):
        if base:
            cand = Path(base) / "bin" / "ptxas"
            if cand.exists():
                return str(cand)
    return None


def _load_nvrtc__w17_nvrtc_prewarm() -> ctypes.CDLL | None:
    cands = []
    if os.environ.get("CUDA_HOME"):
        cands.append(str(Path(os.environ["CUDA_HOME"]) / "lib64" / "libnvrtc.so"))
    cands.extend(["/usr/local/cuda/lib64/libnvrtc.so", "libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"])
    for cand in cands:
        try:
            return ctypes.CDLL(cand)
        except OSError:
            continue
    return None


def _nvrtc_compile_to_ptx__w17_nvrtc_prewarm(src: str, name: str, opts: list[str],
                          headers: list[tuple[str, str]]) -> tuple[bytes, str] | None:
    nvrtc = _load_nvrtc__w17_nvrtc_prewarm()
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

    h_srcs = (ctypes.c_char_p * len(headers))(*[h[1].encode() for h in headers]) if headers else None
    h_names = (ctypes.c_char_p * len(headers))(*[h[0].encode() for h in headers]) if headers else None
    prog = ctypes.c_void_p()
    assert nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), name.encode(),
                                    len(headers), h_srcs, h_names) == 0
    opt_arr = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    rc = nvrtc.nvrtcCompileProgram(prog, len(opts), opt_arr)
    log = ""
    sz = ctypes.c_size_t()
    if nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(sz)) == 0 and sz.value > 1:
        buf = ctypes.create_string_buffer(sz.value)
        nvrtc.nvrtcGetProgramLog(prog, buf)
        log = buf.value.decode(errors="replace").strip()
    if rc != 0:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        pytest.fail(f"NVRTC failed on {name}:\n{log}")
    ptx_sz = ctypes.c_size_t()
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
    ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
    nvrtc.nvrtcGetPTX(prog, ptx_buf)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx_buf.raw[:-1], log


# ---------------------------------------------------------------------------
# Task 1: Headerless m1reg pow2 radix-2/4/8 FFT parity, zero spills, & ROCm
# ---------------------------------------------------------------------------

def test_pow2_line_fft_exact_fp64_parity_and_rocm_clean():
    """kbox_stage.cuh pow2_line_fft<N, Dir> matches np.fft and dft::fft_pow2 to <1e-15."""
    if shutil.which("g++") is None:
        pytest.skip("g++ not available")
    kbox = CUFFT_DIR__w17_nvrtc_prewarm / "kbox_stage.cuh"
    rng = np.random.default_rng(1701)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # 1a. Build a small shared lib exposing pow2_line_fft & dft::fft_pow2 for N=1,2,4,8.
        cc_m1 = td / "pow2_m1.cc"
        cc_m1.write_text(f"""
#include <algorithm>
#define __CUDACC_RTC__ 1
#define __device__
#define __host__
#define __forceinline__ inline
struct dim3 {{ unsigned x, y, z; }};
static dim3 threadIdx{{0,0,0}}, blockDim{{1,1,1}}, blockIdx{{0,0,0}}, gridDim{{1,1,1}};
struct int2 {{ int x, y; }};
struct int4 {{ int x, y, z, w; }};
static inline void __syncthreads() {{}}
template <class T> static inline T __ldg(const T* p) {{ return *p; }}
template <class T> static inline T __shfl_sync(unsigned, T v, int) {{ return v; }}
template <class T> static inline T __shfl_xor_sync(unsigned, T v, int) {{ return v; }}
static inline unsigned __cvta_generic_to_shared(void*) {{ return 0; }}
using std::min;
#define LRX_M1_NO_CUFFTDX 1
#include "{kbox}"
struct C64 {{ double x, y; }};
extern "C" void run_pow2(int n, int fwd, int stride, double* buf) {{
    auto* p = reinterpret_cast<C64*>(buf);
    if (fwd) {{
        if (n == 1) lrx_kbox::line_fft<1, 800, lrx_kbox::fft_direction::forward>(p, stride);
        else if (n == 2) lrx_kbox::line_fft<2, 800, lrx_kbox::fft_direction::forward>(p, stride);
        else if (n == 4) lrx_kbox::line_fft<4, 800, lrx_kbox::fft_direction::forward>(p, stride);
        else if (n == 8) lrx_kbox::line_fft<8, 800, lrx_kbox::fft_direction::forward>(p, stride);
    }} else {{
        if (n == 1) lrx_kbox::line_fft<1, 800, lrx_kbox::fft_direction::inverse>(p, stride);
        else if (n == 2) lrx_kbox::line_fft<2, 800, lrx_kbox::fft_direction::inverse>(p, stride);
        else if (n == 4) lrx_kbox::line_fft<4, 800, lrx_kbox::fft_direction::inverse>(p, stride);
        else if (n == 8) lrx_kbox::line_fft<8, 800, lrx_kbox::fft_direction::inverse>(p, stride);
    }}
}}
""")
        so_m1 = td / "pow2_m1.so"
        subprocess.run([
            "g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
            "-Wno-unused-function", "-Wno-unknown-pragmas", str(cc_m1), "-o", str(so_m1),
        ], check=True)

        # 1b. Compile ROCm LRX_KBOX_DIRECT_DFT=1 path with -Werror and compare against pow2_line_fft.
        cc_rocm = td / "pow2_rocm.cc"
        cc_rocm.write_text(f"""
#include <algorithm>
#include <cmath>
#define __HIPCC_RTC__ 1
#define __device__
#define __host__
#define __forceinline__ inline
struct dim3 {{ unsigned x, y, z; }};
static dim3 threadIdx{{0,0,0}}, blockDim{{1,1,1}}, blockIdx{{0,0,0}}, gridDim{{1,1,1}};
struct int2 {{ int x, y; }};
struct int4 {{ int x, y, z, w; }};
static inline void __syncthreads() {{}}
template <class T> static inline T __shfl(T v, int, int) {{ return v; }}
using std::min;
using std::fma;
#include "{kbox}"
struct C64 {{ double x, y; }};
extern "C" void run_dft(int n, int fwd, double* buf) {{
    auto* p = reinterpret_cast<C64*>(buf);
    if (fwd) {{
        if (n == 1) lrx_kbox::line_fft<1, 0, lrx_kbox::fft_direction::forward>(p, 1);
        else if (n == 2) lrx_kbox::line_fft<2, 0, lrx_kbox::fft_direction::forward>(p, 1);
        else if (n == 4) lrx_kbox::line_fft<4, 0, lrx_kbox::fft_direction::forward>(p, 1);
        else if (n == 8) lrx_kbox::line_fft<8, 0, lrx_kbox::fft_direction::forward>(p, 1);
    }} else {{
        if (n == 1) lrx_kbox::line_fft<1, 0, lrx_kbox::fft_direction::inverse>(p, 1);
        else if (n == 2) lrx_kbox::line_fft<2, 0, lrx_kbox::fft_direction::inverse>(p, 1);
        else if (n == 4) lrx_kbox::line_fft<4, 0, lrx_kbox::fft_direction::inverse>(p, 1);
        else if (n == 8) lrx_kbox::line_fft<8, 0, lrx_kbox::fft_direction::inverse>(p, 1);
    }}
}}
""")
        so_rocm = td / "pow2_rocm.so"
        subprocess.run([
            "g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
            "-Wno-unused-function", "-Wno-unknown-pragmas", str(cc_rocm), "-o", str(so_rocm),
        ], check=True)

        lib_m1 = ctypes.CDLL(str(so_m1))
        lib_m1.run_pow2.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        lib_rocm = ctypes.CDLL(str(so_rocm))
        lib_rocm.run_dft.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]

        for n in (1, 2, 4, 8):
            for fwd in (1, 0):
                for stride in (1, 3):
                    x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
                    ref = np.fft.fft(x) if fwd else (n * np.fft.ifft(x))
                    buf = np.zeros(n * stride, dtype=np.complex128)
                    buf[::stride] = x
                    lib_m1.run_pow2(n, fwd, stride, buf.view(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                    got = buf[::stride]
                    rel = float(np.linalg.norm(got - ref) / max(1.0, float(np.linalg.norm(ref))))
                    assert rel < 1e-15, f"N={n} fwd={fwd} stride={stride}: rel={rel}"
                    if stride == 1:
                        buf_d = x.copy()
                        lib_rocm.run_dft(n, fwd, buf_d.view(np.float64).ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
                        np.testing.assert_allclose(got, buf_d, rtol=1e-15, atol=1e-15)


def test_headerless_m1reg_nvrtc_zero_spills_and_cache_key_guards():
    """m1reg compiles headerless (no <cufftdx.hpp>, no -I paths) with 0 spills / 0 stack frame on sm_80."""
    kconv_txt = (CUFFT_DIR__w17_nvrtc_prewarm / "kconv_mathdx_cuda_ffi.cc").read_text()
    kbox_txt = (CUFFT_DIR__w17_nvrtc_prewarm / "kbox_stage.cuh").read_text()
    abi_txt = (COMMON_DIR__w17_nvrtc_prewarm / "kconv_abi.h").read_text()

    # Source & cache-key invariants: LRX_M1_NO_CUFFTDX=1 keyed in defs, mathdx_toolchain & cutlass macro skipped.
    assert "#if !(LRX_MODE == 1 && LRX_M1_REG)\n#include <cufftdx.hpp>\n#include \"lrx_async_gather.cuh\"\n#endif" in kconv_txt
    assert 'defs.push_back("-DLRX_M1_NO_CUFFTDX=1");' in kconv_txt
    assert 'if (!m1_reg) defs.push_back("-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY");' in kconv_txt
    assert 'if (!m1_reg) rtc::mathdx_toolchain(root, cuda_inc, "cufftdx", &prog);' in kconv_txt
    assert "#if LRX_KBOX_DIRECT_DFT || defined(LRX_M1_NO_CUFFTDX)" in kbox_txt
    assert "#elif defined(LRX_M1_NO_CUFFTDX)" in kbox_txt
    assert "pow2_line_fft<N, Dir>(r + g);" in kbox_txt

    m = re.search(r'kSrc\s*=\s*R"([^(]*)\((.*?)\)\1"', kconv_txt, re.S)
    assert m is not None
    ksrc = m.group(2)

    headers = [("kconv_abi.h", abi_txt), ("kbox_stage.cuh", kbox_txt)]
    ptxas = _find_ptxas__w17_nvrtc_prewarm()
    for nx, ny, nz, ns, rb, thr, hwp, asplit, minb, eq_win, qsel, cc in [
        (4, 4, 4, 2, 4, 256, 1, 2, 4, 0, 1, 1),   # v=17
        (4, 4, 4, 2, 8, 256, 0, 2, 3, 1, 1, 1),   # v=19
        (8, 8, 1, 2, 4, 256, 1, 4, 3, 0, 1, 1),   # 8x8x1 ns=2 v=17
        (8, 8, 1, 1, 8, 128, 1, 1, 4, 0, 1, 1),   # 8x8x1 ns=1 v=17
        (2, 2, 2, 2, 16, 128, 1, 1, 8, 0, 1, 1),  # 2x2x2 ns=2 v=17
    ]:
        opts = [
            "--std=c++17", "--device-as-default-execution-space",
            "--gpu-architecture=compute_80",
            "-DLRX_MODE=1", f"-DLRX_NX={nx}", f"-DLRX_NY={ny}", f"-DLRX_NZ={nz}",
            f"-DLRX_NS={ns}", f"-DLRX_NSR={ns}", f"-DLRX_RB={rb}", "-DLRX_F32=0", "-DLRX_SM=800",
            "-DLRX_M1_STAGE=0", "-DLRX_M1_REG=1", "-DLRX_M1_NO_CUFFTDX=1",
            f"-DLRX_M1_THREADS={thr}", f"-DLRX_M1_HWP={hwp}", f"-DLRX_M1_ASPLIT={asplit}",
            f"-DLRX_PAIR_MINB={minb}",
        ]
        if cc:
            opts.append("-DLRX_CLOSE_CONJ=1")
        if eq_win:
            opts.append("-DLRX_EQ_WIN=1")
        if qsel:
            opts.append("-DLRX_QSEL=1")
        compiled = _nvrtc_compile_to_ptx__w17_nvrtc_prewarm(ksrc, f"m1reg_{nx}x{ny}x{nz}_ns{ns}.cu", opts, headers)
        if compiled is None:
            pytest.skip("libnvrtc.so not available")
        ptx, log = compiled
        assert log == "", f"unexpected NVRTC warning:\n{log}"
        if ptxas is not None:
            with tempfile.TemporaryDirectory() as td:
                pf = Path(td) / "k.ptx"
                cf = Path(td) / "k.cubin"
                pf.write_bytes(ptx)
                res = subprocess.run([ptxas, "-arch=sm_80", "-v", str(pf), "-o", str(cf)],
                                     capture_output=True, text=True, check=True)
                spills = [ln for ln in res.stderr.splitlines() if "spill stores" in ln]
                assert len(spills) == 1, res.stderr
                assert "0 bytes stack frame" in spills[0], spills[0]
                assert "0 bytes spill stores, 0 bytes spill loads" in spills[0], spills[0]


# ---------------------------------------------------------------------------
# Task 2: Shared rtc::PrewarmPool hoisted to rtc_build.{h,cc} (CUDA + ROCm)
# ---------------------------------------------------------------------------

def test_shared_prewarm_pool_hoisted_and_rocm_portable():
    """PrewarmPool lives in rtc_build.{h,cc} with 2 workers and compiles cleanly on ROCm."""
    rtc_h = (COMMON_DIR__w17_nvrtc_prewarm / "rtc_build.h").read_text()
    rtc_cc = (COMMON_DIR__w17_nvrtc_prewarm / "rtc_build.cc").read_text()
    kconv_cc = (CUFFT_DIR__w17_nvrtc_prewarm / "kconv_mathdx_cuda_ffi.cc").read_text()
    fplan_cc = (CUFFT_DIR__w17_nvrtc_prewarm / "fourier_plan_cuda_ffi.cc").read_text()

    assert "struct PrewarmTask" in rtc_h
    assert "void prewarm_enqueue(PrewarmTask task, bool urgent = false);" in rtc_h
    assert "void prewarm_drain();" in rtc_h
    assert "std::clamp(hw / 4u, 2u, 4u)" in rtc_cc
    assert "for (int i = 0; i < n_workers; ++i) workers_.emplace_back" in rtc_cc
    assert "class PrewarmPool" not in kconv_cc
    assert "rtc::prewarm_enqueue(" in kconv_cc
    assert "lorrax_ffi::rtc::prewarm_drain();" in kconv_cc
    assert "lorrax_ffi::rtc::prewarm_enqueue(" in fplan_cc

    if shutil.which("g++") is None:
        pytest.skip("g++ not available")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        hip = td / "hip"
        hip.mkdir()
        (hip / "hip_runtime_api.h").write_text(
            "#pragma once\n#define HIP_VERSION_MAJOR 6\n"
            "enum hipError_t { hipSuccess = 0, hipErrorOutOfMemory = 2, "
            "hipErrorNotInitialized = 3, hipErrorDeinitialized = 4, hipErrorInvalidContext = 201 };\n"
            "typedef void* hipModule_t; typedef void* hipFunction_t; typedef void* hipStream_t;\n"
            "extern \"C\" {\n"
            "hipError_t hipModuleLoadData(hipModule_t*, const void*);\n"
            "hipError_t hipModuleUnload(hipModule_t);\n"
            "hipError_t hipModuleGetFunction(hipFunction_t*, hipModule_t, const char*);\n"
            "hipError_t hipModuleLaunchKernel(hipFunction_t, unsigned, unsigned, unsigned, "
            "unsigned, unsigned, unsigned, unsigned, hipStream_t, void**, void**);\n"
            "const char* hipGetErrorName(hipError_t); const char* hipGetErrorString(hipError_t);\n}\n"
        )
        (hip / "hiprtc.h").write_text(
            "#pragma once\n#include <cstddef>\n"
            "enum hiprtcResult { HIPRTC_SUCCESS = 0 }; typedef void* hiprtcProgram;\n"
            "extern \"C\" {\n"
            "hiprtcResult hiprtcCreateProgram(hiprtcProgram*, const char*, const char*, int, "
            "const char* const*, const char* const*);\n"
            "hiprtcResult hiprtcCompileProgram(hiprtcProgram, int, const char* const*);\n"
            "hiprtcResult hiprtcGetProgramLogSize(hiprtcProgram, size_t*);\n"
            "hiprtcResult hiprtcGetProgramLog(hiprtcProgram, char*);\n"
            "hiprtcResult hiprtcDestroyProgram(hiprtcProgram*);\n"
            "const char* hiprtcGetErrorString(hiprtcResult);\n"
            "hiprtcResult hiprtcVersion(int*, int*);\n"
            "hiprtcResult hiprtcGetCodeSize(hiprtcProgram, size_t*);\n"
            "hiprtcResult hiprtcGetCode(hiprtcProgram, char*);\n}\n"
        )
        subprocess.run([
            "g++", "-std=c++17", "-O2", "-fPIC", "-Wall", "-Wextra", "-Werror",
            "-DLORRAX_FFI_ROCM=1", "-I", str(td), "-I", str(COMMON_DIR__w17_nvrtc_prewarm),
            "-c", str(COMMON_DIR__w17_nvrtc_prewarm / "rtc_build.cc"), "-o", str(td / "rtc_rocm.o"),
        ], check=True)


# ---------------------------------------------------------------------------
# Task 3: Variant-exact PrewarmPool & WFN-open prewarm_gw_kgrid
# ---------------------------------------------------------------------------

def test_pair_variant_prewarm_and_prewarm_gw_kgrid():
    """make_fused_conv_kparent/kplane pass exact pair_variant; prewarm_gw_kgrid encodes chi_flags."""
    from ffi import fft as F
    from ffi.common import ffi_loader

    kconv_cc = (CUFFT_DIR__w17_nvrtc_prewarm / "kconv_mathdx_cuda_ffi.cc").read_text()
    assert "extern \"C\" void lrx_kconv_prewarm_grid(int dev, int mode, int nkx, int nky, int nkz, int ns," in kconv_cc
    assert "extern \"C\" void lrx_kconv_prewarm_run(int dev, int nkx, int nky, int nkz, int ns," in kconv_cc
    assert "enqueue_siblings(dp, mode, false, nkx, nky, nkz, ns, prep.variant_clean," in kconv_cc
    assert "specs.push_back({11, ns, ns, 1});" in kconv_cc
    assert "specs.push_back({11, ns, ns, 1 | kLiveBit});" in kconv_cc
    assert "specs.push_back({3, 1, 1, 0});" in kconv_cc
    assert "specs.push_back({11, ns, ns, 4});" in kconv_cc
    assert "specs.push_back({11, ns, ns, 4 | kLiveBit});" in kconv_cc

    fake_dev = SimpleNamespace(process_index=0, local_hardware_id=2, device_kind="NVIDIA A100")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev]]))

    run_calls = []
    grid_calls = []

    class _FakeFn:
        def __init__(self, sink):
            self._sink = sink
        def __call__(self, *args):
            self._sink.append(args)

    fake_new_lib = SimpleNamespace(lrx_kconv_prewarm_run=_FakeFn(run_calls))
    fake_old_lib = SimpleNamespace(lrx_kconv_prewarm_grid=_FakeFn(grid_calls))

    # 3a. make_fused_conv_kparent & make_fused_conv_kplane exact pair_variant forwarding.
    with patch.object(F, "kconv_backend", return_value="mathdx"), \
         patch.object(F, "pair_resident_refusal", return_value=""), \
         patch.object(F, "_require_target"), \
         patch.object(F, "_mathdx_common", return_value={"mathdx_root": "/m", "cubin_dir": "/c"}), \
         patch.object(ffi_loader, "get_lib", return_value=fake_new_lib):
        F.make_fused_conv_kparent(
            fake_mesh, (4, 4, 4), 2, (8, 8),
            perm_l=[0, 1], phase_l=[1, 1], perm_r=[0, 1], phase_r=[1, 1],
            close_conj=True, equal_windows=False)
        F.make_fused_conv_kparent(
            fake_mesh, (4, 4, 4), 2, (8, 8),
            perm_l=[0, 1], phase_l=[1, 1], perm_r=[0, 1], phase_r=[1, 1],
            close_conj=True, equal_windows=True)
        verts4 = [([0, 1], [1, 1], [0, 1], [1, 1])] * 4
        F.make_fused_conv_kplane(
            fake_mesh, (4, 4, 4), 2, vertices=verts4,
            close_conj=True, equal_windows=True, q_sel=np.array([0, 1], np.int32))
        F.make_fused_conv_kplane(
            fake_mesh, (4, 4, 4), 2,
            perm_l=[0, 1], phase_l=[1, 1], perm_r=[0, 1], phase_r=[1, 1],
            close_conj=False, equal_windows=False, q_sel=np.array([0], np.int32))

    assert run_calls == [
        (2, 4, 4, 4, 2, 17, 12, b"/m", b"/c"),   # mode 1 close_conj -> v=17, chi=4|8
        (2, 4, 4, 4, 2, 19, 12, b"/m", b"/c"),   # mode 1 close_conj + eq_win -> v=19
        (2, 4, 4, 4, 2, 31, 28, b"/m", b"/c"),   # mode 6 4-vtx + close_conj + eq_win + qsel -> v=31, trig6=16
        (2, 4, 4, 4, 2, 16, 28, b"/m", b"/c"),   # mode 6 qsel only -> v=16
    ]

    # 3b. Legacy .so fallback: when lrx_kconv_prewarm_run is absent, falls back to 8-arg lrx_kconv_prewarm_grid.
    with patch.object(F, "kconv_backend", return_value="mathdx"), \
         patch.object(F, "pair_resident_refusal", return_value=""), \
         patch.object(F, "_require_target"), \
         patch.object(F, "_mathdx_common", return_value={"mathdx_root": "/m", "cubin_dir": "/c"}), \
         patch.object(ffi_loader, "get_lib", return_value=fake_old_lib):
        F.make_fused_conv_kparent(
            fake_mesh, (4, 4, 4), 2, (8, 8),
            perm_l=[0, 1], phase_l=[1, 1], perm_r=[0, 1], phase_r=[1, 1],
            close_conj=True)
    assert grid_calls == [(2, 1, 4, 4, 4, 2, b"/m", b"/c")]

    # 3c. prewarm_gw_kgrid chi_flags bitmask & CUDA-only non-fatal gating.
    run_calls.clear()
    with patch.object(F, "kconv_backend", return_value="mathdx"), \
         patch.object(F, "_mathdx_common", return_value={"mathdx_root": "/m", "cubin_dir": "/c"}), \
         patch.object(ffi_loader, "get_lib", return_value=fake_new_lib):
        F.prewarm_gw_kgrid(fake_mesh, (4, 4, 4), 2, pair_variant=17, minimax=True, tangential=False, include_m7=True)
        F.prewarm_gw_kgrid(fake_mesh, (4, 4, 4), 2, pair_variant=17, minimax=False, tangential=True, include_m7=True)
        F.prewarm_gw_kgrid(fake_mesh, (6, 6, 1), 1, pair_variant=19, minimax=True, tangential=True, include_m7=False)
        F.prewarm_gw_kgrid(fake_mesh, (2, 1, 1), 2, pair_variant=0, minimax=True)  # nk <= 2 skipped
    assert run_calls == [
        (2, 4, 4, 4, 2, 17, 1 | 2 | 8, b"/m", b"/c"),
        (2, 4, 4, 4, 2, 17, 4 | 8, b"/m", b"/c"),
        (2, 6, 6, 1, 1, 19, 1 | 2 | 4, b"/m", b"/c"),
    ]

    # Non-CUDA / failing lib must silently no-op.
    run_calls.clear()
    with patch.object(F, "kconv_backend", return_value="plan"), \
         patch.object(ffi_loader, "get_lib", side_effect=AssertionError("must not touch CUDA lib")):
        F.prewarm_gw_kgrid(fake_mesh, (4, 4, 4), 2, pair_variant=17, minimax=True)
    with patch.object(F, "kconv_backend", return_value="mathdx"), \
         patch.object(ffi_loader, "get_lib", side_effect=RuntimeError("no lib")):
        F.prewarm_gw_kgrid(fake_mesh, (4, 4, 4), 2, pair_variant=17, minimax=True)


# ---------------------------------------------------------------------------
# Task 4: fourier_plan fused pair prewarm
# ---------------------------------------------------------------------------

def test_fourier_plan_prewarm_pair_hook_and_cpp_invariants():
    """LocalFourierPlan.__init__ prewarms trailing fused cuBLASDx pair on CUDA only."""
    import common.fourier_plan as fp
    from ffi import fft as F
    from ffi.common import ffi_loader

    fplan_cc = (CUFFT_DIR__w17_nvrtc_prewarm / "fourier_plan_cuda_ffi.cc").read_text()
    assert "static bool prepare_pair_program(" in fplan_cc
    assert "extern \"C\" void lrx_fourier_plan_prewarm_pair(" in fplan_cc
    assert "pair_smem(n1, k1, n2, k2) > optin" in fplan_cc

    fake_dev = SimpleNamespace(process_index=0, local_hardware_id=1, device_kind="NVIDIA A100-SXM4-40GB")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev]]))

    # 4a. Direct prewarm_fourier_pair ctypes dispatch & non-CUDA guard.
    pair_calls = []

    class _PairFn:
        def __call__(self, *args):
            pair_calls.append(args)

    fake_lib = SimpleNamespace(lrx_fourier_plan_prewarm_pair=_PairFn())

    with patch("ffi.gate.mesh_ffi_platform", return_value="CUDA"), \
         patch.object(F, "pair_build_attrs", return_value={"mathdx_root": "/m", "cubin_dir": "/c"}), \
         patch.object(F, "stage_nvrtc_headers"), \
         patch.object(ffi_loader, "get_lib", return_value=fake_lib):
        F.prewarm_fourier_pair(fake_mesh, 24, 11, 20, 9)
    assert pair_calls == [(1, 24, 11, 20, 9, b"/m", b"/c")]

    pair_calls.clear()
    with patch("ffi.gate.mesh_ffi_platform", return_value="ROCM"), \
         patch.object(ffi_loader, "get_lib", side_effect=AssertionError("ROCM must not call CUDA")):
        F.prewarm_fourier_pair(fake_mesh, 24, 11, 20, 9)
    assert pair_calls == []

    # 4b. LocalFourierPlan.__init__ triggers prewarm_fourier_pair iff CUDA + 2D trailing (0, 1) GEMM pair
    # (3D plans stay on precompiled cuBLAS ZGEMM + 1D cuFFT to avoid 21-94s cold NVRTC stalls).
    hooked = []
    with patch.object(fp, "_leg_present", side_effect=lambda leg, m: leg == "CUDA"), \
         patch.object(F, "_require_target"), \
         patch.object(F, "fourier_plan_build_attrs",
                      side_effect=lambda leg, n_gemm: {"mathdx_root": "/m", "cubin_dir": "/c"} if n_gemm >= 2 else {"mathdx_root": "", "cubin_dir": ""}), \
         patch.object(F, "prewarm_fourier_pair", side_effect=lambda *a: hooked.append(a)):
        # 2D sphere->box (both axes supported in 32..64 -> pair (0, 1) fuses with (40,18,36,16))
        fp.LocalFourierPlan(
            (40, 36), (-2, -1), sign=-1,
            in_support={-2: np.arange(18), -1: np.arange(16)},
            mesh=fake_mesh, device_kind="NVIDIA A100")
        # 2D box->sphere (both axes out_support -> pair (0, 1) fuses with (18,40,16,36))
        fp.LocalFourierPlan(
            (40, 36), (-2, -1), sign=1,
            out_support={-2: np.arange(18), -1: np.arange(16)},
            mesh=fake_mesh, device_kind="NVIDIA A100")
        # 3D sphere->box -> must NOT trigger 3D kPair NVRTC prewarm
        fp.LocalFourierPlan(
            (36, 36, 36), (-3, -2, -1), sign=-1,
            in_support={-3: np.arange(19), -2: np.arange(19), -1: np.arange(19)},
            mesh=fake_mesh, device_kind="NVIDIA A100")
        # 2D where only -1 is GEMM and -2 is full FFT -> must NOT prewarm
        fp.LocalFourierPlan(
            (40, 36), (-2, -1), sign=-1,
            in_support={-1: np.arange(16)},
            mesh=fake_mesh, device_kind="NVIDIA A100")

    assert hooked == [
        (fake_mesh, 40, 18, 36, 16),
        (fake_mesh, 18, 40, 16, 36),
    ]


# ---------------------------------------------------------------------------
# Task 5: Fast ctypes toolchain probe (lrx_kconv_probe_toolchain)
# ---------------------------------------------------------------------------

def test_fast_ctypes_probe_success_failure_fallback_and_sm_check(tmp_path):
    """_probe_kconv_jit uses ctypes lrx_kconv_probe_toolchain (no XLA JIT), falls back on older .so."""
    from ffi import fft as F
    from ffi.common import ffi_loader

    cdir = str(tmp_path / "cubin")
    os.makedirs(cdir, exist_ok=True)
    fake_dev = SimpleNamespace(process_index=0, local_hardware_id=3, device_kind="NVIDIA A100",
                               compute_capability="8.0")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev]]))
    stamp = {"schema": 1, "sm_arch": "8.0", "mathdx_version": "25.6.0|abcd",
             "nvrtc_version": "runtime=13.0", "liblorrax_ffi_sha256": "0" * 64}

    # 5a. Fast path succeeds (rc=0 -> returns None -> block_until_ready NOT called -> stamp cached).
    seen = []

    class _GoodProbeFn:
        def __call__(self, dev_id, root_b, err_buf, cap):
            seen.append((dev_id, root_b, cap))
            return 0

    good_lib = SimpleNamespace(lrx_kconv_probe_toolchain=_GoodProbeFn())

    with patch.object(F, "mathdx_root", return_value="/fake/mathdx"), \
         patch.object(F, "cubin_cache_dir", return_value=cdir), \
         patch.object(F, "_kconv_ready_stamp_payload", return_value=stamp), \
         patch.object(ffi_loader, "get_lib", return_value=good_lib), \
         patch.object(F.jax, "default_device", lambda _: contextlib.nullcontext()), \
         patch.object(F.jax, "local_devices", return_value=[fake_dev]), \
         patch.object(F.jax, "block_until_ready", side_effect=AssertionError("must not call block_until_ready(None)")):
        F._probe_kconv_compile(fake_mesh)
        F._probe_kconv_compile(fake_mesh)  # second call hits stamp!
    assert len(seen) == 1 and seen[0][:2] == (3, b"/fake/mathdx")

    # 5b. Fast path failure (rc=1 -> GATE mathdx-probe RuntimeError with C++ message).
    class _BadProbeFn:
        def __call__(self, dev_id, root_b, err_buf, cap):
            msg = b"cuFFTDx header sm.hpp does not list sm_120 (1200)"
            ctypes.memmove(err_buf, msg, len(msg))
            return 1

    bad_lib = SimpleNamespace(lrx_kconv_probe_toolchain=_BadProbeFn())

    cdir2 = str(tmp_path / "cubin2")
    os.makedirs(cdir2, exist_ok=True)
    with patch.object(F, "mathdx_root", return_value="/fake/mathdx"), \
         patch.object(F, "cubin_cache_dir", return_value=cdir2), \
         patch.object(F, "_kconv_ready_stamp_payload", return_value=stamp), \
         patch.object(ffi_loader, "get_lib", return_value=bad_lib), \
         patch.object(F.jax, "default_device", lambda _: contextlib.nullcontext()), \
         patch.object(F.jax, "local_devices", return_value=[fake_dev]):
        with pytest.raises(RuntimeError, match=r"GATE mathdx-probe.*sm_120"):
            F._probe_kconv_compile(fake_mesh)

    # 5c. Legacy fallback when older .so lacks lrx_kconv_probe_toolchain.
    class LegacyLib:
        pass

    sentinel = SimpleNamespace(ready=True)
    legacy_mock = Mock(return_value=sentinel)
    blocked = []
    cdir3 = str(tmp_path / "cubin3")
    os.makedirs(cdir3, exist_ok=True)
    with patch.object(F, "mathdx_root", return_value="/fake/mathdx"), \
         patch.object(F, "cubin_cache_dir", return_value=cdir3), \
         patch.object(F, "_kconv_ready_stamp_payload", return_value=stamp), \
         patch.object(ffi_loader, "get_lib", return_value=LegacyLib()), \
         patch.object(F, "_probe_kconv_jit_legacy", legacy_mock), \
         patch.object(F.jax, "default_device", lambda _: contextlib.nullcontext()), \
         patch.object(F.jax, "block_until_ready", side_effect=lambda x: blocked.append(x)):
        F._probe_kconv_compile(fake_mesh)
    assert legacy_mock.call_count == 1
    assert blocked == [sentinel]

    # 5d. Verify C++ static SM token check handles enumerated SM headers & tolerant fallback cleanly.
    kconv_cc = (CUFFT_DIR__w17_nvrtc_prewarm / "kconv_mathdx_cuda_ffi.cc").read_text()
    assert 'extern "C" int lrx_kconv_probe_toolchain(int dev, const char* mathdx_root, char* err_buf, int err_cap)' in kconv_cc
    assert 'extern \\"C\\" __global__ void _lrx_probe(){}' in kconv_cc
    if shutil.which("g++") is not None:
        m = re.search(r"static bool has_int_token\(.*?\n\}", kconv_cc, re.S)
        assert m is not None
        with tempfile.TemporaryDirectory() as td:
            cc = Path(td) / "tok.cc"
            exe = Path(td) / "tok"
            cc.write_text(
                "#include <cassert>\n#include <string>\n#include <string_view>\n"
                + m.group(0) + "\n"
                "int main() {\n"
                "  std::string hdr = \"(Arch == 700 || Arch == 800u || Arch == 860 || Arch == 890 || Arch == 900)\";\n"
                "  assert(has_int_token(hdr, 800) && has_int_token(hdr, 860) && has_int_token(hdr, 900));\n"
                "  assert(!has_int_token(hdr, 1200) && !has_int_token(hdr, 80) && !has_int_token(hdr, 8000));\n"
                "  std::string range_hdr = \"static_assert(Arch >= 700 && Arch <= 1200);\";\n"
                "  assert(!(has_int_token(range_hdr, 800) && has_int_token(range_hdr, 860) && has_int_token(range_hdr, 900)));\n"
                "  return 0;\n"
                "}\n"
            )
            subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", str(cc), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)


# ==========================================================================
# Source: tests/test_w18_lane1_prewarm_hlo_vcoul.py
# ==========================================================================
import logging
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh2x2() -> Mesh:
    devs = np.array(jax.devices())
    assert devs.size >= 4, f"need >= 4 devices, got {devs.size}"
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


class _CompileCounter(logging.Handler):
    """Capture JAX ``Compiling ...`` log lines inside a test block."""

    def __init__(self):
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record):
        msg = record.getMessage()
        if "Compiling " in msg:
            self.messages.append(msg)


def _count_compiles():
    """Context manager yielding a list of JAX ``Compiling ...`` log strings."""
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        handler = _CompileCounter()
        logger = logging.getLogger("jax")
        prev = jax.config.jax_log_compiles
        logger.addHandler(handler)
        jax.config.update("jax_log_compiles", True)
        try:
            yield handler.messages
        finally:
            jax.config.update("jax_log_compiles", prev)
            logger.removeHandler(handler)

    return _ctx()


# ===========================================================================
# Target 1: mode=10 plane FFT + fourier_plan fused pair WFN-open prewarm
# ===========================================================================

def _make_synthetic_wfn_and_sym(fft_grid, kgrid, bvec, ecutwfc, *, q_subset=None):
    """Build a lightweight synthetic WFN + SymMaps matching real WFN.h5 conventions."""
    from common.coulomb_sphere import compute_per_q_bare_coulomb_components
    from symmetry_maps import bgw_integer_q_to_fractional

    nx, ny, nz = fft_grid
    nkx, nky, nkz = kgrid
    kvecs_asints = np.stack(
        np.meshgrid(np.arange(nkx), np.arange(nky), np.arange(nkz), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3).astype(np.int32)
    q_irr_kgrid_int = kvecs_asints if q_subset is None else kvecs_asints[np.asarray(q_subset)]
    k_frac = bgw_integer_q_to_fractional(kvecs_asints, kgrid)
    psi_pkg = compute_per_q_bare_coulomb_components(
        fft_grid=fft_grid, bvec=bvec, q_irr_frac=k_frac, vcoul_cutoff_ry=ecutwfc)
    # Build box_index with n_rtot sentinel for pad slots (matches WfnLoader.box_index)
    n_rtot = nx * ny * nz
    sp = psi_pkg["sphere_idx_padded"].copy()
    ngk = psi_pkg["ngk_per_q"]
    for ik in range(sp.shape[0]):
        sp[ik, ngk[ik]:] = n_rtot

    box_calls = []

    def _box_index(k="full_bz"):
        box_calls.append(k)
        return sp

    wfn = SimpleNamespace(
        fft_grid=tuple(fft_grid),
        kgrid=tuple(kgrid),
        bvec=np.asarray(bvec, dtype=np.float64),
        blat=1.0,
        cell_volume=float((2.0 * np.pi) ** 3 / abs(np.linalg.det(bvec))),
        ecutwfc=float(ecutwfc),
        ecutrho=float(4.0 * ecutwfc),
        ngkmax=int(psi_pkg["ngkmax"]),
        nspinor=1,
        nelec=8,
        box_index=_box_index,
        _box_calls=box_calls,
    )
    sym = SimpleNamespace(
        kvecs_asints=kvecs_asints,
        q_irr_kgrid_int=q_irr_kgrid_int,
    )
    return wfn, sym


def test_derive_zeta_prewarm_specs_matches_runtime_si_and_cri3(monkeypatch):
    """WFN-open derivation matches make_plane_fft_gather & LocalFourierPlan 100% identically."""
    import runtime
    monkeypatch.setattr(runtime, "_enforce_required_ffi", lambda *a, **kw: None)
    from common.coulomb_sphere import compute_per_q_bare_coulomb_components
    from common.fourier_plan import LocalFourierPlan
    from common.wfn_transforms import psi_cylinder_tables
    from ffi import fft as ffi_fft
    from gw import gw_jax
    from isdf.zeta_mubatch import zeta_plane_tables
    from symmetry_maps import bgw_integer_q_to_fractional
    from vcoul import CoulombGeometry

    mesh = _mesh2x2()
    # Mock CUDA A100 environment so derivation exercises the exact Perlmutter path
    monkeypatch.setattr(ffi_fft, "kconv_backend", lambda m, kg=None: "mathdx")
    fake_dev = SimpleNamespace(device_kind="NVIDIA A100-SXM4-40GB")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev, fake_dev], [fake_dev, fake_dev]]))

    # Case 1: Si-like cubic cell (36, 36, 36), kgrid (4, 4, 4), IBZ subset (asymmetric b/c!)
    a_si = 10.26
    bvec_si = (2.0 * np.pi / a_si) * np.array(
        [[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]], dtype=np.float64)
    # Asymmetric IBZ q-subset (mirrors Si 4^3 IBZ wedge where nb_occ != nc_occ!)
    ibz_si = [0, 1, 2, 5, 6, 10, 21, 22]

    # Case 2: CrI3-like hexagonal cell (36, 36, 40), kgrid (3, 3, 1)
    a_hex, c_hex = 13.0, 30.0
    bvec_hex = 2.0 * np.pi * np.array([
        [1.0 / a_hex, 1.0 / (np.sqrt(3.0) * a_hex), 0.0],
        [0.0, 2.0 / (np.sqrt(3.0) * a_hex), 0.0],
        [0.0, 0.0, 1.0 / c_hex],
    ], dtype=np.float64)
    ibz_hex = [0, 1, 4]

    for label, fft_grid, kgrid, bvec, ecut, q_sub, zc_override, ordered in [
        ("Si_ibz", (36, 36, 36), (4, 4, 4), bvec_si, 12.0, ibz_si, None, False),
        ("Si_ordered", (36, 36, 36), (4, 4, 4), bvec_si, 12.0, ibz_si, None, True),
        ("Si_override_cut", (36, 36, 36), (4, 4, 4), bvec_si, 12.0, ibz_si, 16.0, False),
        ("CrI3_hex", (36, 36, 40), (3, 3, 1), bvec_hex, 10.0, ibz_hex, None, False),
    ]:
        wfn, sym = _make_synthetic_wfn_and_sym(fft_grid, kgrid, bvec, ecut, q_subset=q_sub)
        cfg = SimpleNamespace(
            restart=False,
            sys_dim=3,
            head=SimpleNamespace(zeta_cutoff=zc_override),
            sigma=SimpleNamespace(w_accuracy="ordered_optical" if ordered else "standard"),
        )
        plane_spec, fourier_pair = gw_jax._derive_zeta_prewarm_specs(
            fake_mesh, wfn, cfg, sym)

        # Compare plane_spec against runtime psi_cylinder_tables + _plane_gather_tables
        axis = int(np.argmax(fft_grid))
        cyl = psi_cylinder_tables(wfn.box_index(k="full_bz"), fft_grid, axis, ngkmax=wfn.ngkmax)
        others = tuple(i for i in range(3) if i != axis)
        nb, nc = fft_grid[others[0]], fft_grid[others[1]]
        rows_rt, _ = ffi_fft._plane_gather_tables(cyl[2], int(cyl[0].shape[1]), nb, nc)
        expected_plane = (nb, nc, max(1, int(rows_rt.size)))
        assert plane_spec == expected_plane, f"{label}: {plane_spec} != {expected_plane}"

        # Compare fourier_pair against runtime zeta_plane_tables + LocalFourierPlan
        zc_ry = float(ecut if zc_override is None else zc_override)
        q_ints = sym.kvecs_asints if ordered else sym.q_irr_kgrid_int
        q_frac = bgw_integer_q_to_fractional(q_ints, kgrid)
        sphere = compute_per_q_bare_coulomb_components(
            fft_grid=fft_grid, bvec=CoulombGeometry.from_wfn(wfn).bvec,
            q_irr_frac=q_frac, vcoul_cutoff_ry=zc_ry)
        from runtime.padding import padded_axis
        g_ax = padded_axis(int(sphere["ngkmax"]), 1, name="test")
        zc, _, _ = zeta_plane_tables(
            sphere["gvec_components_padded"], sphere["ngk_per_q"], fft_grid, axis, g_ax)
        zc_b = np.unique(zc // nc)
        zc_c = np.unique(zc % nc)
        out_sup = {-2: zc_b, -1: zc_c} if (zc_b.size < nb or zc_c.size < nc) else None

        # Run LocalFourierPlan with the exact same A100 device_kind & capture _prewarm_fourier_pair!
        captured_pairs = []
        monkeypatch.setattr(ffi_fft, "prewarm_fourier_pair",
                            lambda m, n1, k1, n2, k2: captured_pairs.append((n1, k1, n2, k2)))
        plan = LocalFourierPlan(
            (nb, nc), (-2, -1), sign=-1, norm="backward",
            out_support=out_sup, device_kind="NVIDIA A100-SXM4-40GB", mesh=mesh)
        plan._prewarm_fourier_pair(mesh)
        expected_pair = captured_pairs[0] if captured_pairs else None
        assert fourier_pair == expected_pair, f"{label}: {fourier_pair} != {expected_pair}"
        assert fourier_pair is not None, f"{label}: expected fused pair to be derived"


def test_prewarm_gating_and_queue_ordering(monkeypatch):
    """Zero work on CPU/ROCm/restart/0D; CUDA queues fourier_pair -> mode=10 -> kconv run."""
    import runtime
    monkeypatch.setattr(runtime, "_enforce_required_ffi", lambda *a, **kw: None)
    from ffi import fft as ffi_fft
    from gw import gw_jax

    mesh = _mesh2x2()
    wfn, sym = _make_synthetic_wfn_and_sym(
        (36, 36, 36), (4, 4, 4), np.eye(3) * 0.6, 10.0, q_subset=[0, 1])

    # 1. CPU (kconv_backend != "mathdx"): returns (None, None) without touching wfn.box_index
    cfg = SimpleNamespace(restart=False, sys_dim=3, head=SimpleNamespace(zeta_cutoff=None),
                          sigma=SimpleNamespace(w_accuracy="standard"))
    assert gw_jax._derive_zeta_prewarm_specs(mesh, wfn, cfg, sym) == (None, None)
    assert wfn._box_calls == []

    # 2. Restart or 0-D box: skipped even if mathdx mocked
    monkeypatch.setattr(ffi_fft, "kconv_backend", lambda m, kg=None: "mathdx")
    assert gw_jax._derive_zeta_prewarm_specs(
        mesh, wfn, SimpleNamespace(restart=True, sys_dim=3), sym) == (None, None)
    assert gw_jax._derive_zeta_prewarm_specs(
        mesh, wfn, SimpleNamespace(restart=False, sys_dim=0), sym) == (None, None)
    assert wfn._box_calls == []

    # 3. Queue ordering in prewarm_gw_kgrid: slowest zeta-critical mode=10 & fourier_pair
    #    first (urgent), then kconv run (mode=1,6 urgent + screening/sigma siblings).
    order = []
    monkeypatch.setattr(ffi_fft, "prewarm_fourier_pair",
                        lambda m, n1, k1, n2, k2: order.append(("pair", n1, k1, n2, k2)))
    monkeypatch.setattr(ffi_fft, "_optin_smem_bytes", lambda: 163840)
    monkeypatch.setattr(ffi_fft, "_prewarm_mathdx",
                        lambda m, kind, *ints: order.append((kind, *ints)))

    ffi_fft.prewarm_gw_kgrid(
        mesh, (4, 4, 4), 1,
        pair_variant=17, minimax=True, tangential=True, include_m7=True,
        plane_spec=(36, 36, 18), fourier_pair=(18, 36, 19, 36))
    sb = ffi_fft.plane_fft_split(36, allow_noncoprime=True)
    assert order == [
        ("plane", 36, 36, sb[0], sb[0], 18),
        ("pair", 18, 36, 19, 36),
        ("run", 4, 4, 4, 1, 17, 1 | 2 | 4 | 8),
    ]

    # 4. Gamma-only kgrid=(1, 1, 1): still enqueues mode=10 & fourier_pair!
    order.clear()
    ffi_fft.prewarm_gw_kgrid(
        mesh, (1, 1, 1), 1,
        pair_variant=17, plane_spec=(36, 36, 18), fourier_pair=(18, 36, 19, 36))
    assert order == [
        ("plane", 36, 36, sb[0], sb[0], 18),
        ("pair", 18, 36, 19, 36),
    ]


# ===========================================================================
# Target 2: maps.py StableHLO inline-constant elimination
# ===========================================================================

def test_unfold_isdf_operator_hlo_size_reduction_and_parity():
    """unfold_isdf_operator passes perm/L as traced operands: >100x HLO shrink, <1e-14 parity."""
    from lxkit import device_put_process_local
    from symmetry_maps import maps

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(20261206)

    n_sym, n_mu, n_q_ibz, n_q_full = 48, 648, 8, 64
    V_np = rng.standard_normal((n_q_ibz, n_mu, n_mu)) + 1j * rng.standard_normal((n_q_ibz, n_mu, n_mu))
    V_ibz = device_put_process_local(V_np, sh)
    perm = np.empty((2 * n_sym, n_mu), dtype=np.int32)
    lperm = np.empty((2 * n_sym, n_mu), dtype=np.int32)
    for s in range(2 * n_sym):
        p0 = rng.permutation(n_mu // 2).astype(np.int32)
        p1 = rng.permutation(n_mu // 2).astype(np.int32)
        perm[s, :n_mu // 2] = p0
        perm[s, n_mu // 2:] = p1 + n_mu // 2
        lperm[s, :n_mu // 2] = p0
        lperm[s, n_mu // 2:] = p1
    L_table = rng.integers(-2, 3, size=(2 * n_sym, n_mu, 3), dtype=np.int64)
    irr_idx = rng.integers(0, n_q_ibz, size=(n_q_full,), dtype=np.int32)
    sym_idx = rng.integers(0, 2 * n_sym, size=(n_q_full,), dtype=np.int32)
    q_irr_frac = rng.uniform(-0.5, 0.5, size=(n_q_ibz, 3))

    # 1. Direct unfold StableHLO size (was 3,421 KB before W18; must stay < 40 KB = >85x shrink!)
    fn_loc, ops_loc = maps.unfold_isdf_operator(
        V_ibz, irr_idx=irr_idx, sym_idx=sym_idx, sym_perm=perm,
        L_table=L_table, q_irr_frac=q_irr_frac, n_sym_spatial=n_sym,
        mesh_xy=mesh, axis_local_sym_perm=lperm, prepare=True)
    hlo_loc = fn_loc.lower(*ops_loc).as_text()
    assert len(hlo_loc) < 40 * 1024, f"direct LOCAL StableHLO too large: {len(hlo_loc)/1024:.1f} KB"

    fn_nl, ops_nl = maps.unfold_isdf_operator(
        V_ibz, irr_idx=irr_idx, sym_idx=sym_idx, sym_perm=perm,
        L_table=L_table, q_irr_frac=q_irr_frac, n_sym_spatial=n_sym,
        mesh_xy=mesh, prepare=True)
    hlo_nl = fn_nl.lower(*ops_nl).as_text()
    assert len(hlo_nl) < 40 * 1024, f"direct NONLOCAL StableHLO too large: {len(hlo_nl)/1024:.1f} KB"

    # 2. Nested double-unfold outer @jax.jit (like gw_init.py:2777 jit_stats):
    #    deduplicated int16 perm + int8 wraps -> < 800 KB (was ~7,800 KB!)
    @jax.jit
    def outer_two(v, r1, r2):
        a = maps.unfold_isdf_operator(
            v, irr_idx=irr_idx, sym_idx=sym_idx, sym_perm=perm,
            L_table=L_table, q_irr_frac=q_irr_frac, n_sym_spatial=n_sym,
            mesh_xy=mesh, axis_local_sym_perm=lperm, q_rows=r1)
        b = maps.unfold_isdf_operator(
            v, irr_idx=irr_idx, sym_idx=sym_idx, sym_perm=perm,
            L_table=L_table, q_irr_frac=q_irr_frac, n_sym_spatial=n_sym,
            mesh_xy=mesh, axis_local_sym_perm=lperm, q_rows=r2)
        return a - b

    r1 = device_put_process_local(np.arange(16, dtype=np.int32), rep)
    r2 = device_put_process_local(np.arange(16, 32, dtype=np.int32), rep)
    hlo_outer = outer_two.lower(V_ibz, r1, r2).as_text()
    assert len(hlo_outer) < 800 * 1024, f"outer 2-unfold StableHLO too large: {len(hlo_outer)/1024:.1f} KB"

    # 3. Cache reuse across DISTINCT geometry tables of the same shape (zero recompile!)
    perm2 = np.roll(perm, 1, axis=0)
    lperm2 = np.roll(lperm, 1, axis=0)
    L_table2 = -L_table
    fn_loc2, ops_loc2 = maps.unfold_isdf_operator(
        V_ibz, irr_idx=irr_idx, sym_idx=sym_idx, sym_perm=perm2,
        L_table=L_table2, q_irr_frac=q_irr_frac, n_sym_spatial=n_sym,
        mesh_xy=mesh, axis_local_sym_perm=lperm2, prepare=True)
    assert fn_loc2 is fn_loc, "distinct geometry tables of identical shape must reuse one JIT"

    # 4. Numerical parity (< 1e-14) for both tables and both LOCAL & NONLOCAL
    for label, fn_use, ops_use, p_ref, L_ref in [
        ("loc1", fn_loc, ops_loc, perm, L_table),
        ("nl1", fn_nl, ops_nl, perm, L_table),
        ("loc2", fn_loc2, ops_loc2, perm2, L_table2),
    ]:
        got = np.asarray(jax.device_get(fn_use(*ops_use)))
        ref = np.empty_like(got)
        for q in range(n_q_full):
            p, s = int(irr_idx[q]), int(sym_idx[q])
            ph = np.exp(2j * np.pi * (L_ref[s] @ q_irr_frac[p]))
            a = V_np[p][p_ref[s, :, None], p_ref[s, None, :]]
            a = ph[:, None] * a * ph.conj()[None, :]
            ref[q] = a.conj() if s >= n_sym else a
        rel = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
        assert rel < 1e-14, f"{label}: rel={rel:.2e}"


def test_unfold_isdf_one_leg_no_inline_perm_and_parity(monkeypatch):
    """unfold_isdf_one_leg passes perm/idx/rows/trs as traced operands with tiny StableHLO."""
    from lxkit import device_put_process_local
    from symmetry_maps import bgw_integer_q_to_fractional, maps

    mesh = _mesh2x2()
    rng = np.random.default_rng(77)
    n_mu = 648
    eye = np.eye(3, dtype=int)
    spatial = np.array([eye, -eye])
    mats = np.concatenate((spatial, -spatial))
    grid = (5, 1, 1)
    kints = np.array([[i, 0, 0] for i in range(5)], dtype=np.int32)
    parents = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.int32)
    idx = np.array([0, 1, 2, 2, 1], dtype=np.int32)
    rows = np.array([3, 0, 0, 1, 2], dtype=np.int32)
    sym = SimpleNamespace(
        kvecs_asints=kints, q_irr_kgrid_int=parents, irr_idx_q=idx,
        sym_matrices=spatial, sym_mats_k=mats,
        translations=np.array([[0.0, 0.0, 0.0], [0.25 * np.pi, 0.0, 0.0]]),
    )
    q = bgw_integer_q_to_fractional(parents, grid)
    perm = np.tile(np.arange(n_mu, dtype=np.int32), (4, 1))
    perm[1, :n_mu // 2] = rng.permutation(n_mu // 2)
    perm[1, n_mu // 2:] = n_mu // 2 + rng.permutation(n_mu // 2)
    perm[3] = perm[1]
    wraps = rng.integers(-2, 3, size=(4, n_mu, 3), dtype=np.int64)
    wraps[0] = 0
    zeta_np = rng.standard_normal((len(parents), n_mu)) + 1j * rng.standard_normal((len(parents), n_mu))
    zeta_d = device_put_process_local(zeta_np, NamedSharding(mesh, P(None, "x")))

    hlo_sizes = []
    orig = maps._get_unfold_isdf_one_leg_jit

    def _spy(**kw):
        fn = orig(**kw)

        def _wrapped(*args):
            hlo_sizes.append(len(fn.lower(*args).as_text()))
            return fn(*args)

        return _wrapped

    monkeypatch.setattr(maps, "_get_unfold_isdf_one_leg_jit", _spy)
    out = maps.unfold_isdf_one_leg(
        zeta_d, source_gvec_components=np.zeros((len(parents), 3), dtype=np.int32),
        sym=sym, sym_idx=rows, sym_perm=perm, L_table=wraps,
        q_irr_frac=q, kgrid=grid, mesh_xy=mesh, component_action="scalar")
    assert hlo_sizes and hlo_sizes[0] < 40 * 1024, f"one-leg HLO too large: {hlo_sizes[0]/1024:.1f} KB"

    got = np.asarray(jax.device_get(out))
    ref = np.empty_like(got)
    for iq, (p, s) in enumerate(zip(idx, rows)):
        sp = int(s % 2)
        tau = np.exp(-1j * (spatial[sp] @ q[p]) @ sym.translations[sp])
        ph = tau * np.exp(-2j * np.pi * (wraps[s] @ q[p]))
        val = ph * zeta_np[p, perm[s]]
        ref[iq] = val.conj() if s >= 2 else val
    rel = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
    assert rel < 1e-14, f"one-leg parity rel={rel:.2e}"


# ===========================================================================
# Target 3: qgrid_trs.py compile deduplication, HLO shrink & exact parity
# ===========================================================================

def _cubic_sym_group(n_mu: int, *, local: bool, seed: int = 11):
    """Build a synthetic 8-op spatial (+ 8 TRS) group on a (4, 4, 4) q-grid."""
    rng = np.random.default_rng(seed)
    # 8 sign-flip diagonal rotations on 3D cubic mesh (exact subgroup of O_h)
    spatial = np.array([
        np.diag([sx, sy, sz])
        for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)
    ], dtype=np.int64)
    n_sp = spatial.shape[0]
    sym_mats_k = np.concatenate([spatial, -spatial], axis=0)
    perm = np.empty((2 * n_sp, n_mu), dtype=np.int32)
    perm[0] = np.arange(n_mu, dtype=np.int32)
    for s in range(1, n_sp):
        if local:
            h = n_mu // 2
            perm[s, :h] = rng.permutation(h)
            perm[s, h:] = h + rng.permutation(h)
        else:
            perm[s] = rng.permutation(n_mu)
    perm[n_sp:] = perm[:n_sp]
    L_table = np.zeros((2 * n_sp, n_mu, 3), dtype=np.int64)
    L_table[1:n_sp] = rng.integers(-2, 3, size=(n_sp - 1, n_mu, 3))
    L_table[n_sp:] = L_table[:n_sp]
    kgrid = (4, 4, 4)
    # 4 IBZ parents including 2 TRIM points (0,0,0) and (2,0,0) and 2 general points
    q_coords = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=np.int64)
    q_full_idx = np.ravel_multi_index(q_coords.T, kgrid).astype(np.int64)
    q_frac = q_coords / np.array(kgrid, dtype=np.float64)
    return dict(
        q_irr_frac=q_frac, q_irr_full_idx=q_full_idx, sym_mats_k=sym_mats_k,
        sym_perm=perm, L_table=L_table, kgrid=kgrid, n_sym_spatial=n_sp,
    )


def _literal_covariance_residual(V_np, *, q_irr_frac, q_irr_full_idx, sym_mats_k,
                                 sym_perm, L_table, kgrid, n_sym_spatial,
                                 active_symmetry_rows=None, parents="self_negative",
                                 ops_budget=64):
    """Independent pure-NumPy reference oracle for little_group_covariance_residual."""
    from symmetry_maps import qgrid_trs

    grid = np.asarray(kgrid, dtype=np.int64)
    reps = np.asarray(q_irr_full_idx, dtype=np.int64)
    active = (np.arange(n_sym_spatial, dtype=np.int32)
              if active_symmetry_rows is None
              else np.asarray(active_symmetry_rows, dtype=np.int32))
    coords = np.stack(np.unravel_index(reps, tuple(grid)), axis=1)
    keep = (np.flatnonzero(np.all((2 * coords) % grid[None, :] == 0, axis=1))
            if parents == "self_negative" else np.arange(reps.size))
    stabs = qgrid_trs._little_group_operations(
        reps, kgrid=grid, sym_mats_k=sym_mats_k, active_symmetry_rows=active)
    pairs = []
    for p in keep:
        for s in stabs[int(p)]:
            s = int(s)
            if (s < n_sym_spatial and np.array_equal(sym_mats_k[s], np.eye(3, dtype=int))
                    and np.array_equal(sym_perm[s], np.arange(V_np.shape[-1]))
                    and np.all(L_table[s] == 0)):
                continue
            pairs.append((int(p), s))
    if len(pairs) > ops_budget:
        stride = int(np.ceil(len(pairs) / ops_budget))
        pairs = pairs[::stride][:ops_budget]
    scale = float(np.max(np.abs(V_np)))
    worst_abs, worst_p, worst_s = -1.0, -1, -1
    for p, s in pairs:
        row = V_np[p]
        a = sym_perm[s]
        ph = np.exp(2j * np.pi * (L_table[s] @ q_irr_frac[p]))
        img = row[a[:, None], a[None, :]] * (ph[:, None] * ph.conj()[None, :])
        if s >= n_sym_spatial:
            img = img.conj()
        d = float(np.max(np.abs(img - row)))
        if d > worst_abs:
            worst_abs, worst_p, worst_s = d, p, s
    return dict(max_abs=worst_abs, scale=scale,
                max_rel=worst_abs / scale if scale > 0 else worst_abs,
                worst_parent=worst_p, worst_sym=worst_s)


def test_qgrid_trs_covariance_dedup_hlo_and_parity():
    """qgrid_trs deduplicates compiles across pair budgets and same-shape local/nonlocal calls."""
    from lxkit import device_put_process_local
    from symmetry_maps import qgrid_trs

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(314)

    # Clear caches so compile counts are exact
    qgrid_trs._JIT_CACHE.clear()
    qgrid_trs._COVARIANCE_NONLOCAL_COMPILED.clear()

    n_mu = 64
    V_np = rng.standard_normal((4, n_mu, n_mu)) + 1j * rng.standard_normal((4, n_mu, n_mu))
    V_d = device_put_process_local(V_np, sh)
    tbl_nl = _cubic_sym_group(n_mu, local=False, seed=1)
    tbl_loc = _cubic_sym_group(n_mu, local=True, seed=2)
    active_mix = np.arange(2 * tbl_nl["n_sym_spatial"], dtype=np.int32)

    # 1. Plain NumPy input: ZERO XLA compiles!
    with _count_compiles() as comps:
        res_np = qgrid_trs.little_group_covariance_residual(
            V_np, **tbl_nl, active_symmetry_rows=active_mix)
    assert len(comps) == 0, f"plain NumPy triggered compiles: {comps}"
    ref_nl = _literal_covariance_residual(V_np, **tbl_nl, active_symmetry_rows=active_mix)
    assert abs(res_np["max_abs"] - ref_nl["max_abs"]) < 1e-14
    assert res_np["worst_parent"] == ref_nl["worst_parent"]
    assert res_np["worst_sym"] == ref_nl["worst_sym"]

    # 2. Varying pair counts (14 vs 8 vs 32) AND nonlocal -> local at SAME shape: ONLY 1 compile!
    with _count_compiles() as comps:
        r1 = qgrid_trs.little_group_covariance_residual(
            V_d, **tbl_nl, active_symmetry_rows=active_mix, parents="self_negative", ops_budget=64)
        r2 = qgrid_trs.little_group_covariance_residual(
            V_d, **tbl_nl, active_symmetry_rows=active_mix, parents="self_negative", ops_budget=8)
        r3 = qgrid_trs.little_group_covariance_residual(
            V_d, **tbl_nl, active_symmetry_rows=active_mix, parents="all", ops_budget=64)
        r4 = qgrid_trs.little_group_covariance_residual(
            V_d, **tbl_loc, active_symmetry_rows=active_mix, parents="self_negative", ops_budget=64)
    assert len(comps) == 1, f"expected 1 compile across all 4 calls, got {len(comps)}: {comps}"
    for got, kw in [
        (r1, dict(tbl_nl, active_symmetry_rows=active_mix, parents="self_negative", ops_budget=64)),
        (r2, dict(tbl_nl, active_symmetry_rows=active_mix, parents="self_negative", ops_budget=8)),
        (r3, dict(tbl_nl, active_symmetry_rows=active_mix, parents="all", ops_budget=64)),
        (r4, dict(tbl_loc, active_symmetry_rows=active_mix, parents="self_negative", ops_budget=64)),
    ]:
        ref = _literal_covariance_residual(V_np, **kw)
        assert abs(got["max_abs"] - ref["max_abs"]) < 1e-14
        assert abs(got["max_rel"] - ref["max_rel"]) < 1e-14
        assert got["worst_parent"] == ref["worst_parent"]
        assert got["worst_sym"] == ref["worst_sym"]

    # 3. Fresh shape with LOCAL perm: uses zero-collective LOCAL shard_map (no all-gather!)
    n_mu2 = 72
    V2_np = rng.standard_normal((4, n_mu2, n_mu2)) + 1j * rng.standard_normal((4, n_mu2, n_mu2))
    V2_d = device_put_process_local(V2_np, sh)
    tbl_loc2 = _cubic_sym_group(n_mu2, local=True, seed=3)
    r_loc2 = qgrid_trs.little_group_covariance_residual(
        V2_d, **tbl_loc2, active_symmetry_rows=active_mix)
    ref_loc2 = _literal_covariance_residual(V2_np, **tbl_loc2, active_symmetry_rows=active_mix)
    assert abs(r_loc2["max_abs"] - ref_loc2["max_abs"]) < 1e-14

    fn_loc_sm = qgrid_trs._covariance_residual_sharded_fn(mesh, "x", "y", is_local=True)
    sh_x = NamedSharding(mesh, P(None, "x"))
    sh_y = NamedSharding(mesh, P(None, "y"))
    sh_r = NamedSharding(mesh, P())
    hlo_loc = fn_loc_sm.lower(
        V2_d,
        device_put_process_local(np.zeros(64, np.int32), sh_r),
        device_put_process_local(np.zeros((64, n_mu2), np.int32), sh_x),
        device_put_process_local(np.zeros((64, n_mu2), np.int32), sh_y),
        device_put_process_local(np.ones((64, n_mu2), np.complex128), sh_x),
        device_put_process_local(np.ones((64, n_mu2), np.complex128), sh_y),
        device_put_process_local(np.zeros(64, bool), sh_r),
        device_put_process_local(np.array([10], np.int32), sh_r),
    ).compile().as_text()
    assert "all-gather" not in hlo_loc, "LOCAL covariance kernel must not emit all-gather"
    assert "collective-permute" not in hlo_loc, "LOCAL covariance kernel must not emit collective-permute"


def test_qgrid_trs_project_fixed_q_compiles_and_parity():
    """project_fixed_q uses 1-all-reduce shard_map, cached partner JIT, and 0-compile NumPy path."""
    from jax import shard_map
    from lxkit import device_put_process_local
    from symmetry_maps import qgrid_trs

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(99)
    grid = (4, 4, 4)
    n_full = 64
    q_coords = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=np.int64)
    q_full_idx = np.ravel_multi_index(q_coords.T, grid).astype(np.int32)
    pol = qgrid_trs.build_qgrid_trs_policy(
        trs_measured=True,
        irr_idx_q=np.zeros(n_full, dtype=np.int32),
        sym_idx_q=np.zeros(n_full, dtype=np.int32),
        q_irr_full_idx=q_full_idx,
        kgrid=grid, n_sym_spatial=1,
    )

    op_np = rng.standard_normal((4, 32, 32)) + 1j * rng.standard_normal((4, 32, 32))
    partner_np = rng.standard_normal((4, 32, 32)) + 1j * rng.standard_normal((4, 32, 32))
    op_d = device_put_process_local(op_np, sh)
    partner_d = device_put_process_local(partner_np, sh)

    qgrid_trs._JIT_CACHE.clear()
    # 1. Plain NumPy path: 0 compiles + exact parity
    with _count_compiles() as comps:
        out_np, rem_np = pol.project_fixed_q(op_np, q_full_idx)
    assert len(comps) == 0

    # 2. 2D-sharded path: 1 compile, exact parity, only 1 all-reduce in HLO
    with _count_compiles() as comps:
        out_d, rem_d = pol.project_fixed_q(op_d, q_full_idx)
        out_d2, rem_d2 = pol.project_fixed_q(op_d, q_full_idx)
    assert len(comps) == 1, f"expected 1 compile, got {len(comps)}: {comps}"
    np.testing.assert_allclose(np.asarray(jax.device_get(out_d)), out_np, rtol=0, atol=1e-15)
    assert abs(rem_d - rem_np) < 1e-15
    assert abs(rem_d2 - rem_np) < 1e-15

    # 3. transposed_partner path (eager: 1 compile per measure flag; inside shard_map: works cleanly!)
    with _count_compiles() as comps:
        p_out, p_rem = pol.project_fixed_q(op_d, q_full_idx, transposed_partner=partner_d, measure=True)
        p_out2, p_rem2 = pol.project_fixed_q(op_d, q_full_idx, transposed_partner=partner_d, measure=True)
    assert len(comps) == 1, f"transposed_partner eager should compile once, got {len(comps)}: {comps}"
    fixed = qgrid_trs.self_negative_q_mask(q_full_idx, kgrid=grid)
    expected_p = np.where(fixed[:, None, None], 0.5 * (op_np + partner_np), op_np)
    np.testing.assert_allclose(np.asarray(jax.device_get(p_out)), expected_p, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(jax.device_get(p_out2)), expected_p, rtol=1e-14, atol=1e-14)

    # Inside collective-free shard_map with measure=False
    sm_fn = jax.jit(shard_map(
        lambda a, b: pol.project_fixed_q(a, q_full_idx, transposed_partner=b, measure=False)[0],
        mesh=mesh, in_specs=(P(None, "x", "y"), P(None, "x", "y")),
        out_specs=P(None, "x", "y"), check_vma=False))
    sm_out = np.asarray(jax.device_get(sm_fn(op_d, partner_d)))
    np.testing.assert_allclose(sm_out, expected_p, rtol=1e-14, atol=1e-14)


# ===========================================================================
# Target 4: vcoul/bulk_3d.py compile count <= 2 & exact numerical parity
# ===========================================================================

def test_bulk3d_compile_count_and_parity(monkeypatch):
    """Bulk3D cuts ~19 compiles down to <= 2 while preserving < 1e-14 numerical parity."""
    from jax.experimental import multihost_utils
    from vcoul import Bulk3D, CoulombGeometry
    from vcoul.minibz import _sample_q0_minibz_qpoints, minibz_average, minibz_inscribed_sphere_r2

    geom = CoulombGeometry(
        bvec=np.array([[0.55, 0.05, 0.0], [0.0, 0.60, 0.02], [0.01, 0.0, 0.50]], dtype=np.float64),
        cell_volume=135.0,
    )
    kgrid = (4, 4, 4)
    nsamples, qmc_reps = 256, 4
    kernel = Bulk3D()
    S1 = np.array([[-0.12 + 0.02j, 0.01, 0.0], [0.01, -0.10 + 0.01j, 0.0], [0.0, 0.0, -0.09 + 0.03j]])
    S2 = np.array([[-0.22 + 0.04j, 0.0, 0.01], [0.0, -0.18 + 0.02j, 0.0], [0.01, 0.0, -0.15 + 0.01j]])

    # Warm minibz draws (out-of-scope module) so we measure ONLY Bulk3D compiles
    batches_raw = _sample_q0_minibz_qpoints(
        geom, kgrid, nsamples=nsamples, method="sobol", qmc_reps=qmc_reps,
        analytic_sphere=False, is_2d=False)
    batches_sph = _sample_q0_minibz_qpoints(
        geom, kgrid, nsamples=nsamples, method="sobol", qmc_reps=qmc_reps,
        analytic_sphere=True, is_2d=False)
    batches_np = [np.asarray(b, dtype=np.float64) for b in batches_raw]
    batches_sph_np = [np.asarray(b, dtype=np.float64) for b in batches_sph]

    # 1. Host branches: static_kappa2 + epshead -> <= 1 compile total (only scalar stage!)
    with _count_compiles() as comps_host:
        vc_k, wc_k = kernel.q0_average(
            geom, kgrid, static_kappa2=0.07, nsamples=nsamples, qmc_reps=qmc_reps)
        vc_e, wc_e = kernel.q0_average(
            geom, kgrid, epshead=11.7, nsamples=nsamples, qmc_reps=qmc_reps)
    assert len(comps_host) <= 1, f"static_kappa2+epshead compiles={len(comps_host)}: {comps_host}"
    assert isinstance(vc_k, jax.Array) and vc_k.dtype == jnp.complex128
    assert isinstance(wc_k, jax.Array) and wc_k.dtype == jnp.complex128

    # Parity vs exact NumPy reference
    ref_vc0 = float(np.mean([np.mean(8.0 * np.pi / np.sum(b * b, axis=1)) for b in batches_np]))
    ref_wc_k = complex(np.mean([np.mean(8.0 * np.pi / (np.sum(b * b, axis=1) + 0.07)) for b in batches_np]))
    q0_c = np.array([0.001, 0.0, 0.0]) @ geom.bvec
    q0sq = float(q0_c @ q0_c)
    gamma = (1.0 / 11.7 - 1.0) / (8.0 * np.pi)
    ref_wc_e = complex(np.mean([
        np.mean((8.0 * np.pi / np.sum(b * b, axis=1)) / (1.0 + 8.0 * np.pi * gamma))
        for b in batches_np
    ]))
    assert abs(complex(vc_k) - ref_vc0) / abs(ref_vc0) < 1e-14
    assert abs(complex(wc_k) - ref_wc_k) / abs(ref_wc_k) < 1e-14
    assert abs(complex(vc_e) - ref_vc0) / abs(ref_vc0) < 1e-14
    assert abs(complex(wc_e) - ref_wc_e) / abs(ref_wc_e) < 1e-14

    # 2. Multi-process q0_average_screened (the production Frontier path!): <= 2 compiles!
    #    Test BOTH even (2 ranks) and non-divisible (3 ranks -> padding mask live_np!) splits.
    for n_ranks in (2, 3):
        def _run_rank(r):
            monkeypatch.setattr(jax, "process_count", lambda: n_ranks)
            monkeypatch.setattr(jax, "process_index", lambda: r)
            # Capture this rank's local sums before allgather
            captured = []

            def _fake_ag(arr, tiled=False):
                captured.append(np.asarray(arr, dtype=np.complex128))
                return np.asarray(arr, dtype=np.complex128)[None]

            monkeypatch.setattr(multihost_utils, "process_allgather", _fake_ag)
            vc, _ = kernel.q0_average_screened(
                geom, kgrid, S_carts=[S1, S2], nsamples=nsamples, qmc_reps=qmc_reps,
                analytic_sphere=(n_ranks == 3))
            return complex(vc), captured[0]

        with _count_compiles() as comps_mp:
            per_rank = [_run_rank(r) for r in range(n_ranks)]
        assert len(comps_mp) <= 2, f"multi-proc (ranks={n_ranks}) compiles={len(comps_mp)}: {comps_mp}"

        # Combine per-rank sums identically to process_allgather and verify < 1e-14 parity!
        total = sum(s for _, s in per_rank)
        got_mp = np.mean(total / float(nsamples), axis=0)
        b_ref = batches_sph_np if n_ranks == 3 else batches_np
        q0sph2 = (
            minibz_inscribed_sphere_r2(geom.bvec, kgrid, is_2d=False)
            if n_ranks == 3 else 0.0
        )
        ref_screened = []
        for S_mat in (S1, S2):
            rm = []
            for b in b_ref:
                q2 = np.sum(b * b, axis=1)
                vq = 8.0 * np.pi / q2
                qSq = np.einsum("qi,ij,qj->q", b, S_mat, b)
                terms = vq / (1.0 - vq * qSq)
                if n_ranks == 3:
                    terms = np.where(q2 > q0sph2, terms, 0.0)
                rm.append(np.mean(terms))
            ref_screened.append(complex(np.mean(rm)))
        np.testing.assert_allclose(got_mp, ref_screened, rtol=1e-14, atol=1e-14)
        if n_ranks == 3:
            ref_sph = minibz_average(
                np.zeros(3), batches_sph_np, kind="bulk_3d",
                celvol=geom.cell_volume, n_kpts=64, q0sph2=q0sph2, analytic_sphere=True)
            assert abs(per_rank[0][0] - ref_sph) / abs(ref_sph) < 1e-14
            # Verify full multi-process sphere+outside matches single-process analytic_sphere=True.
            from vcoul.bulk_3d import _analytic_sphere_screened_head
            sphere_term = _analytic_sphere_screened_head(
                np.stack([S1, S2]), q0sph2=q0sph2, celvol=geom.cell_volume, n_kpts=64)
            monkeypatch.undo()
            vc_sp, wc_sp = kernel.q0_average_screened(
                geom, kgrid, S_carts=[S1, S2], nsamples=nsamples, qmc_reps=qmc_reps,
                analytic_sphere=True)
            assert abs(complex(vc_sp) - ref_sph) / abs(ref_sph) < 1e-14
            np.testing.assert_allclose(got_mp + sphere_term, np.asarray(wc_sp), rtol=1e-14, atol=1e-14)

    # Restore single-process mocks for 1-proc check + extra_chi_rows check
    monkeypatch.undo()
    extra_fn = lambda rq: np.full((2, rq.shape[0]), -0.015 + 0.0j, dtype=np.complex128)
    with _count_compiles() as comps_1p:
        vc_1p, wc_1p = kernel.q0_average_screened(
            geom, kgrid, S_carts=[S1, S2], extra_chi_rows=extra_fn,
            nsamples=nsamples, qmc_reps=qmc_reps, analytic_sphere=False)
    assert len(comps_1p) <= 2, f"1-proc extra_chi_rows compiles={len(comps_1p)}: {comps_1p}"
    for i, S_mat in enumerate((S1, S2)):
        rm = []
        for b in batches_np:
            vq = 8.0 * np.pi / np.sum(b * b, axis=1)
            qSq = np.einsum("qi,ij,qj->q", b, S_mat, b) - 0.015
            rm.append(np.mean(vq / (1.0 - vq * qSq)))
        assert abs(wc_1p[i] - np.mean(rm)) / abs(np.mean(rm)) < 1e-14
