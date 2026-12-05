"""Consolidated subsystem regression suite: kconv CUDA/ROCm FFI, kdft, active_gemm, FourierPlan & psi_G_store.

Absorbs: test_kconv_w1_fixes, test_kconv_s2_fixes, test_wave3_cuda_io,
test_w7_sigma_roofline, test_w8_rocm_kdft_parity (2,403 LOC -> ~540 LOC).
Preserves 100% of CPU math/HLO/compiled-C++17 parity tests and GPU parity tests
(cleanly skipped when no CUDA device / 4-rank GPU mesh is present).
"""
from __future__ import annotations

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

REPO_ROOT = Path(__file__).resolve().parents[1]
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
struct hipDeviceProp_t { char gcnArchName[256]; };
extern "C" {
const char* hipGetErrorName(hipError_t); const char* hipGetErrorString(hipError_t);
hipError_t hipGetDevice(int*); hipError_t hipSetDevice(int);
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
        ("kbox_plane_kernel.h", ["-DLRX_NX=6", "-DLRX_NY=6", "-DLRX_NZ=6", "-DLRX_NS=2", "-DLRX_NO=2", "-DLRX_NT=256", "-DLRX_ZR=2", "-DLRX_CONJ_CLOSE=1"]),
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
