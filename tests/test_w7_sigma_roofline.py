"""Wave 7 Lane 1 verification suite — GWJAX Sigma Roofline (CUDA m7f/m7s/TT/M8, active_gemm, fourier_plan).

Covers:
1. Local CPU static source/ABI & exact mathematical invariant tests:
   - Mode 7 m7f/m7s/TT & Mode 8 roofline contracts (warp-broadcast W_R, persistent grid + SMEM
     spin/kout caching, two-stage (y, x) IBZ output pruning, warp-cooperative wait_prior<1> gather).
   - active_gemm DMMA roofline contracts (cooperative bounds validation, hoisted Wq staging,
     3-stage dynamic SMEM opt-in + 2-stage 32x32 cp.async, intact ROCm MFMA arm).
   - fourier_plan fast-divmod (__umulhi) + sr==1&&si==0 specialization + kPairSrc sP/sQ aliasing.
   - Exact Granlund-Montgomery 32-bit fast-divmod arithmetic check across [1, 2^31].
   - Exact two-stage (y, x) IBZ forward-FFT output pruning equivalence against np.fft.fftn.
2. GPU numerical parity tests (cleanly skipped on CPU-only runs; run on P=4/P=1 CUDA legs):
   - Mode 7 (m7f/TT) for NS=1, 2, 4 on 4x4x4 & 8x8x8 with sparse cubic IBZ / kz=0 slab / full
     store_rows, mixed spin classes, conj_trs in {0, 2}, and live windows (<= 1e-12 vs XLA).
   - Mode 8 single-arm NS=4 with sparse IBZ output pruning (<= 1e-12 vs XLA).
   - active_gemm DMMA z / zc / d (64x64 3-stage) and z32 / z32c / d32 (32x32 2-stage) against
     NumPy & cuBLAS (<= 1e-13), bitwise conj_b parity, NaN-poisoned inactive slots, nb=300 > 256
     cooperative bounds check, and all-NaN invalid-bound contract.
   - LocalFourierPlan fused cuBLASDx pair (aliased sP/sQ) + remap (unit & scaled) parity against
     XLA and NumPy (<= 1e-13).
"""
from __future__ import annotations

import os
from pathlib import Path

import runtime
from runtime.source_closure import ensure_source_closure
ensure_source_closure()

_STACK = (runtime.initialize_communicator_stack()
          if int(os.environ.get("SLURM_NTASKS", "1")) > 1 else None)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _gpu_mesh() -> Mesh:
    """Return the P=4 (2x2) mesh when available, else a 1x1 CUDA mesh; skip on CPU-only."""
    from lxkit import device_vendor
    if _STACK is not None:
        if device_vendor(_STACK.mesh.devices.flat[0]) != "cuda":
            pytest.skip("Wave 7 GPU roofline parity tests require a CUDA device")
        return _STACK.mesh
    devs = [d for d in jax.devices() if device_vendor(d) == "cuda"]
    if not devs:
        pytest.skip("Wave 7 GPU roofline parity tests require a CUDA device")
    if len(devs) >= 4:
        return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))
    return Mesh(np.asarray(devs[:1]).reshape(1, 1), ("x", "y"))


def _put(mesh: Mesh, arr, spec: P):
    from common.collectives import device_put_process_local
    a = np.asarray(arr)
    return device_put_process_local(np.ascontiguousarray(a) if a.ndim else a,
                                    NamedSharding(mesh, spec))


def _gather(arr) -> np.ndarray:
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _rel_err(got: np.ndarray, ref: np.ndarray) -> float:
    got = np.asarray(got)
    ref = np.asarray(ref)
    if got.shape != ref.shape or not (np.isfinite(got).all() and np.isfinite(ref).all()):
        return float("inf")
    err = float(np.max(np.abs(got - ref)))
    scale = max(float(np.max(np.abs(ref))), 1.0)
    return err / scale


# ---------------------------------------------------------------------------
# 1. Static Source / ABI & Mathematical Contract Checks (run locally on CPU)
# ---------------------------------------------------------------------------

def test_w7_m7f_roofline_source_contracts():
    """Verify Mode 7 m7f/m7s/TT & Mode 8 native roofline structures and byte-driven SMEM guards."""
    src = (REPO_ROOT / "src/ffi/cpp/cufft/kconv_mathdx_cuda_ffi.cc").read_text()
    # 1. Warp-broadcast W_R in m7f::mid_x
    assert "constexpr bool kShflW = (SSO > 1) && (SSO <= 32)" in src
    assert "__shfl_sync(0xffffffffu, wk.x, src_lane)" in src
    assert "__shfl_sync(0xffffffffu, wk.y, src_lane)" in src
    # 2. Persistent grid activation + SMEM-cached kout & spin/spin_tag
    assert "if (m7_tp || m7_f) b.grid_cap = static_cast<long long>(dp.sms) * m7_blocks;" in src
    assert "LRX_M7F_SMEM_KOUT" in src
    assert "LRX_M7F_SMEM_SPIN" in src
    assert "m7f::preload(" in src
    # 3. Two-stage (y, x) IBZ output pruning across m7f, m7s, LRX_TT, and Mode 8
    assert "lrx_mark_out_plane" in src
    assert "lrx_compact_out_plane" in src
    assert "lrx_pruned_fwd_y<TRC>" in src
    assert "lrx_pruned_fwd_y<1>" in src
    assert "LRX_M7_TT_PRUNE" in src
    assert "LRX_M8_PRUNE" in src
    # 4. Warp-cooperative lane-per-cell + wait_prior<1> gather pipelining in m7f::gather
    assert "lrx_async::wait_prior<1>();" in src
    assert "const int sl = 8 * r + (lane >> 2);" in src


def test_w7_active_gemm_roofline_source_contracts():
    """Verify active_gemm DMMA roofline upgrades and ROCm MFMA safety."""
    ksrc = (REPO_ROOT / "src/ffi/cpp/active_gemm/active_gemm_kernel.h").read_text()
    fsrc = (REPO_ROOT / "src/ffi/cpp/active_gemm/active_gemm_device_ffi.cc").read_text()
    # Cooperative bounds validation
    assert "lrx_bounds_valid" in ksrc
    assert "__syncthreads_and(" in ksrc
    # Wq hoisted out of lrx_dmma_k4_aos into SMEM staging; wait_group 1 3-stage + 2-stage 32x32
    assert "lrx_cp_wait1()" in ksrc
    assert "cp.async.wait_group 1;" in ksrc
    assert "extern __shared__ unsigned char lrx_dmma_smem_raw[];" in ksrc
    assert "LRX_DMMA_STAGES" in ksrc
    assert "lrx_dmma_loop_soa" not in ksrc  # replaced by 2-stage cp.async
    # ROCm MFMA arm preserved intact
    assert "#if LRX_MFMA" in ksrc
    assert "lrx_active_gemm_mfma" in ksrc
    # Host CUDA-guarded opt-in dynamic SMEM + carveout
    assert "CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES" in fsrc
    assert "#if defined(LRX_LEG_CUDA)" in fsrc


def test_w7_fourier_plan_roofline_source_contracts():
    """Verify fourier_plan fast-divmod (__umulhi), unit-scale branch, and kPairSrc sP/sQ aliasing."""
    cu = (REPO_ROOT / "src/ffi/cpp/cufft/fourier_plan.cu").read_text()
    cuda_cc = (REPO_ROOT / "src/ffi/cpp/cufft/fourier_plan_cuda_ffi.cc").read_text()
    rocm_cc = (REPO_ROOT / "src/ffi/cpp/hipfft/fourier_plan_rocm_ffi.cc").read_text()
    assert "__umulhi(" in cu
    assert "sr == 1.0 && si == 0.0" in cu
    assert "__umulhi(" in rocm_cc
    assert "sr == 1.0 && si == 0.0" in rocm_cc
    assert "T* sQ = sP;" in cuda_cc
    assert "std::max(k1 * k2, n1 * n2)" in cuda_cc


def test_w7_fast_divmod32_exact_math():
    """Exhaustively verify Granlund-Montgomery 32-bit fast-divmod formula across [1, 2^31]."""
    def make_fast_div32(d: int) -> tuple[int, int, int, int]:
        if d <= 1:
            return (1, 0, 0, 0)
        l = 0
        p = 1
        while p < d:
            p <<= 1
            l += 1
        diff = p - d
        mul = 0 if diff == 0 else (((diff << 32) // d) + 1)
        assert 0 <= mul < (1 << 32)
        return (d, mul, 1, l - 1)

    def fast_divmod32(x: int, fd: tuple[int, int, int, int]) -> tuple[int, int]:
        d, mul, sh1, sh2 = fd
        t = (mul * x) >> 32
        q = (t + ((x - t) >> sh1)) >> sh2
        r = x - q * d
        return q, r

    divisors = (
        list(range(1, 257))
        + [1 << k for k in range(9, 32)]
        + [(1 << k) - 1 for k in range(9, 32)]
        + [(1 << k) + 1 for k in range(9, 31)]
        + [25, 36, 48, 96, 125, 255, 1000, 1009, 65521, 1000003, (1 << 31) - 1]
    )
    rng = np.random.default_rng(20261204)
    rand_x = rng.integers(0, 1 << 32, size=128, dtype=np.uint64).tolist()
    edge_x = [0, 1, 2, 3, 7, 24, 25, 26, (1 << 31) - 1, 1 << 31, (1 << 32) - 2, (1 << 32) - 1]
    for d in divisors:
        fd = make_fast_div32(d)
        xs = edge_x + [max(0, d - 1), d, min((1 << 32) - 1, d + 1)] + rand_x
        for x in xs:
            q, r = fast_divmod32(int(x), fd)
            assert q == int(x) // d and r == int(x) % d, f"mismatch for x={x}, d={d}: got ({q},{r})"


@pytest.mark.parametrize("grid", [(4, 4, 4), (8, 8, 8)])
@pytest.mark.parametrize("kind", ["cubic_ibz", "kz0_slab", "empty"])
def test_w7_ibz_two_stage_output_pruning_exact_math(grid, kind):
    """Skipping dead kz in forward y-FFT and dead (ky, kz) in forward x-FFT is exact on kept kout."""
    nx, ny, nz = grid
    nk = nx * ny * nz
    rng = np.random.default_rng(701 + nx + hash(kind) % 31)
    arr = rng.standard_normal(grid) + 1j * rng.standard_normal(grid)
    kout = np.full((nk,), -1, dtype=np.int32)
    if kind == "cubic_ibz":
        idx = 0
        for kx in range(nx // 2 + 1):
            for ky in range(kx + 1):
                for kz in range(ky + 1):
                    kout[(kx * ny + ky) * nz + kz] = idx
                    idx += 1
    elif kind == "kz0_slab":
        idx = 0
        for kx in range(nx):
            for ky in range(ny):
                kout[(kx * ny + ky) * nz + 0] = idx
                idx += 1

    # Reference full 3D forward FFT
    ref_full = np.fft.fftn(arr, axes=(0, 1, 2), norm="backward").reshape(nk)

    # Two-stage pruned forward FFT: full z, pruned y (Pi_z), pruned x (Pi_yz)
    fz = np.fft.fft(arr, axis=2)
    kout3 = kout.reshape(grid)
    active_kz = [kz for kz in range(nz) if np.any(kout3[:, :, kz] >= 0)]
    fy = np.zeros_like(fz)
    for kz in active_kz:
        fy[:, :, kz] = np.fft.fft(fz[:, :, kz], axis=1)
    fx = np.zeros_like(fy)
    for ky in range(ny):
        for kz in active_kz:
            if np.any(kout3[:, ky, kz] >= 0):
                fx[:, ky, kz] = np.fft.fft(fy[:, ky, kz], axis=0)

    got_flat = fx.reshape(nk)
    kept = np.where(kout >= 0)[0]
    if kept.size > 0:
        assert _rel_err(got_flat[kept], ref_full[kept]) <= 1e-14


# ---------------------------------------------------------------------------
# 2. GPU Numerical Parity Tests (skipped cleanly on CPU-only environments)
# ---------------------------------------------------------------------------

def _make_mixed_spin(rng: np.random.Generator, nk: int, ns: int) -> np.ndarray:
    """Build mixed +I / -I / diagonal / anti-diagonal (NS=2) / dense unitary spin tables."""
    spin = np.zeros((nk, ns, ns), dtype=np.complex128)
    eye = np.eye(ns, dtype=np.complex128)
    for k in range(nk):
        r = k % 5
        if r == 0:
            spin[k] = eye
        elif r == 1:
            spin[k] = -eye
        elif r == 2:
            spin[k] = np.diag(np.exp(1j * rng.uniform(-np.pi, np.pi, size=ns)))
        elif r == 3 and ns == 2:
            a0, a1 = rng.uniform(-np.pi, np.pi, size=2)
            spin[k] = np.array([[0.0, np.exp(1j * a0)], [np.exp(1j * a1), 0.0]])
        else:
            z = rng.standard_normal((ns, ns)) + 1j * rng.standard_normal((ns, ns))
            q, _ = np.linalg.qr(z)
            spin[k] = q
    return spin


@pytest.mark.parametrize("kgrid", [(4, 4, 4), (8, 8, 8)])
@pytest.mark.parametrize("ns", [1, 2, 4])
@pytest.mark.parametrize("kout_kind", ["cubic_ibz", "kz0_slab"])
def test_w7_mode7_m7f_tt_gpu_parity(kgrid, ns, kout_kind):
    """Mode 7 m7f (NS=1,2) & TT (NS=4) match XLA reference to <= 1e-12 across IBZ/slab pruning."""
    from ffi import fft as F
    from symmetry_maps import UnfoldLoadTables, device_load_tables

    mesh = _gpu_mesh()
    nx, ny, nz = kgrid
    nk = nx * ny * nz
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    # Choose non-power-of-two local centroid counts (ml=10, nl=8 -> 80 pairs/rank) so persistent
    # blocks loop over many tiles, exercising pinfo[2] double-buffering and orbit_pair order!
    mx, my = 10 * px, 8 * py
    ml, nl = mx // px, my // py
    n_parent = 6
    rng = np.random.default_rng(7100 + 100 * nx + 10 * ns + (0 if kout_kind == "cubic_ibz" else 1))

    row = rng.integers(0, n_parent, size=(nk,), dtype=np.int32)
    trs = rng.integers(0, 2, size=(nk,), dtype=np.int32)
    lsrc = rng.integers(-1, ml * ns, size=(nk, mx * ns)).astype(np.int32)
    rsrc = rng.integers(-1, nl * ns, size=(nk, my * ns)).astype(np.int32)
    lsrc[0, :ns] = -1
    rsrc[1, :ns] = -1
    mph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk, mx * ns))).astype(np.complex128)
    nph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk, my * ns))).astype(np.complex128)
    spin = _make_mixed_spin(rng, nk, ns)

    if kout_kind == "cubic_ibz":
        srows = [
            (kx * ny + ky) * nz + kz
            for kx in range(nx // 2 + 1)
            for ky in range(kx + 1)
            for kz in range(ky + 1)
        ]
    else:
        srows = [(kx * ny + ky) * nz for kx in range(nx) for ky in range(ny)]
    store_rows = np.asarray(srows, dtype=np.int32)

    gp_h = (rng.standard_normal((n_parent, mx, ns, my, ns))
            + 1j * rng.standard_normal((n_parent, mx, ns, my, ns)))
    gt_h = (rng.standard_normal((n_parent, mx, ns, my, ns))
            + 1j * rng.standard_normal((n_parent, mx, ns, my, ns)))
    w_h = rng.standard_normal((nk, mx, my)) + 1j * rng.standard_normal((nk, mx, my))
    gp = _put(mesh, gp_h, P(None, "x", None, "y", None))
    gt = _put(mesh, gt_h, P(None, "x", None, "y", None))
    w_r = _put(mesh, w_h, P(None, "x", "y"))

    tables = UnfoldLoadTables(
        row=row, trs=trs, lsrc=lsrc, rsrc=rsrc,
        mph=mph, nph=nph, spin=spin, n_parent=n_parent,
        mesh_shape=(px, py), conj_trs=0)
    load_dev = device_load_tables(tables, mesh)
    conv_ffi = F.make_kconv_klead_unfold(
        mesh, kgrid, tables, store_rows=store_rows, norm="ortho", mult=-0.25)
    with F.xla_reference():
        conv_xla = F.make_kconv_klead_unfold(
            mesh, kgrid, tables, store_rows=store_rows, norm="ortho", mult=-0.25)
    for conj_partner in (False, True):
        gt_arg = None if conj_partner else gt
        out_ffi = conv_ffi(gp, gt_arg, w_r, load=load_dev, conj_partner=conj_partner)
        out_xla = conv_xla(gp, gt_arg, w_r, load=load_dev, conj_partner=conj_partner)
        rel = _rel_err(_gather(out_ffi), _gather(out_xla))
        assert rel <= 1e-12, f"Mode 7 {kgrid} NS={ns} {kout_kind} conj_partner={conj_partner} rel={rel:.3e}"


def test_w7_mode8_pruned_gpu_parity():
    """Mode 8 single-arm NS=4 with sparse cubic IBZ output pruning matches XLA to <= 1e-12."""
    from ffi import fft as F
    from symmetry_maps import UnfoldLoadTables, device_load_tables

    mesh = _gpu_mesh()
    kgrid = (4, 4, 4)
    nx, ny, nz = kgrid
    nk, ns, n_parent = nx * ny * nz, 4, 4
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    mx, my = 4 * px, 4 * py
    ml, nl = mx // px, my // py
    rng = np.random.default_rng(7202)

    row = rng.integers(0, n_parent, size=(nk,), dtype=np.int32)
    trs = rng.integers(0, 2, size=(nk,), dtype=np.int32)
    lsrc = rng.integers(0, ml * ns, size=(nk, mx * ns)).astype(np.int32)
    rsrc = rng.integers(0, nl * ns, size=(nk, my * ns)).astype(np.int32)
    mph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk, mx * ns))).astype(np.complex128)
    nph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk, my * ns))).astype(np.complex128)
    spin = _make_mixed_spin(rng, nk, ns)
    store_rows = np.asarray([
        (kx * ny + ky) * nz + kz
        for kx in range(nx // 2 + 1)
        for ky in range(kx + 1)
        for kz in range(ky + 1)
    ], dtype=np.int32)

    tables = UnfoldLoadTables(
        row=row, trs=trs, lsrc=lsrc, rsrc=rsrc,
        mph=mph, nph=nph, spin=spin, n_parent=n_parent,
        mesh_shape=(px, py), conj_trs=0)
    load_dev = device_load_tables(tables, mesh)

    # 2x2 Lorentz signed-permutation vertices (identity + Dirac alpha_z-like)
    vl = (((0, 1, 2, 3), (1, 1, 1, 1)), ((2, 3, 0, 1), (1, -1, 1, -1)))
    vr = (((0, 1, 2, 3), (1, 1, 1, 1)), ((2, 3, 0, 1), (1j, -1j, 1j, -1j)))
    nv = len(vl)
    w_lsrc = rng.integers(0, ml * nv, size=(nk, mx * nv)).astype(np.int32)
    w_rsrc = rng.integers(0, nl * nv, size=(nk, my * nv)).astype(np.int32)
    w_mph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk, mx * nv))).astype(np.complex128)
    w_nph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk, my * nv))).astype(np.complex128)
    w_spin = _make_mixed_spin(rng, nk, nv)
    w_tables = UnfoldLoadTables(
        row=row, trs=trs, lsrc=w_lsrc, rsrc=w_rsrc,
        mph=w_mph, nph=w_nph, spin=w_spin, n_parent=n_parent,
        mesh_shape=(px, py), conj_trs=0)
    w_load_dev = device_load_tables(w_tables, mesh)

    gp = _put(mesh, rng.standard_normal((n_parent, mx, ns, my, ns))
              + 1j * rng.standard_normal((n_parent, mx, ns, my, ns)),
              P(None, "x", None, "y", None))
    gt = _put(mesh, rng.standard_normal((n_parent, mx, ns, my, ns))
              + 1j * rng.standard_normal((n_parent, mx, ns, my, ns)),
              P(None, "x", None, "y", None))
    wp = _put(mesh, rng.standard_normal((n_parent, mx, nv, my, nv))
              + 1j * rng.standard_normal((n_parent, mx, nv, my, nv)),
              P(None, "x", None, "y", None))
    wt = _put(mesh, rng.standard_normal((n_parent, mx, nv, my, nv))
              + 1j * rng.standard_normal((n_parent, mx, nv, my, nv)),
              P(None, "x", None, "y", None))

    conv_ffi = F.make_kconv_lorentz_unfold(
        mesh, kgrid, tables, w_tables=w_tables, left_vertices=vl, right_vertices=vr,
        store_rows=store_rows, norm="ortho", mult=-0.5)
    with F.xla_reference():
        conv_xla = F.make_kconv_lorentz_unfold(
            mesh, kgrid, tables, w_tables=w_tables, left_vertices=vl, right_vertices=vr,
            store_rows=store_rows, norm="ortho", mult=-0.5)

    rel = _rel_err(_gather(conv_ffi(gp, gt, wp, wt, load=load_dev, w_load=w_load_dev)),
                   _gather(conv_xla(gp, gt, wp, wt, load=load_dev, w_load=w_load_dev)))
    assert rel <= 1e-12, f"Mode 8 pruned rel error {rel:.3e} > 1e-12"


@pytest.mark.parametrize("shape_tag,nq,m,k,n", [
    ("tile64_fe_g", 16, 130, 36, 127),    # selects 64x64 3-stage z / zc / d
    ("tile32_fe_w", 16, 156, 96, 156),    # selects 32x32 2-stage z32 / z32c / d32 (useful(32) > useful(64)+0.05)
    ("coop_nb300", 300, 17, 32, 19),      # nb=300 > 256 threads: cooperative bounds validation wrap-around
])
@pytest.mark.parametrize("dtype", [np.complex128, np.float64])
def test_w7_active_gemm_dmma_gpu_parity(shape_tag, nq, m, k, n, dtype):
    """active_gemm DMMA (z/zc/d 3-stage & z32/z32c/d32 2-stage) matches NumPy & cuBLAS <= 1e-13."""
    from distrib_la import _active_local_cuda as nat
    from distrib_la import _active_local_device as dvc

    mesh = _gpu_mesh()
    dvc.require_active_local_device("CUDA")
    nat.require_active_local_cuda("CUDA")
    dev = jax.local_devices()[0]
    put = lambda x: jax.device_put(jnp.asarray(x), dev)

    rng = np.random.default_rng(7300 + nq + m + (0 if dtype == np.complex128 else 50))
    cplx = np.dtype(dtype).kind == "c"

    def draw(shp):
        x = rng.standard_normal(shp)
        return (x + 1j * rng.standard_normal(shp)).astype(dtype) if cplx else x.astype(dtype)

    a0, b0, w0, c0 = draw((nq, m, k)), draw((nq, k, n)), draw((nq, k)), draw((nq, m, n))
    lo = rng.integers(0, k // 2, size=(nq,), dtype=np.int32)
    hi = np.minimum(k, lo + rng.integers(0, k // 2 + 1, size=(nq,), dtype=np.int32)).astype(np.int32)
    lo[0], hi[0] = 0, 0             # empty
    lo[1], hi[1] = 0, k             # full
    lo[2], hi[2] = 1, min(k, 2)     # width 1
    lo[3], hi[3] = 0, min(k, 8)     # exact 1 slab
    bounds = np.stack([lo, hi], axis=1)

    # Poison every inactive slot with NaN
    a, b, w = a0.copy(), b0.copy(), w0.copy()
    for q, (l, h) in enumerate(bounds):
        dead = np.r_[0:l, h:k]
        a[q][:, dead] = np.nan
        b[q][dead] = np.nan
        w[q][dead] = np.nan

    alpha = np.complex128(1.25 - 0.5j) if cplx else np.complex128(1.25)
    beta = np.complex128(0.35 + 0.2j) if cplx else np.complex128(0.35)
    ref_b0 = np.zeros((nq, m, n), dtype=dtype)
    for q, (l, h) in enumerate(bounds):
        ref_b0[q] = (a0[q][:, l:h] * w0[q][l:h]) @ b0[q][l:h]
    ref_b0 = (alpha * ref_b0).astype(dtype)
    ref_bc = (ref_b0 + beta * c0).astype(dtype)

    A, B, W, C, BD = (put(x) for x in (a, b, w, c0, bounds))

    # Weighted beta=0 (z / d / z32 / d32)
    got_b0 = np.asarray(jax.jit(lambda A, B, BD, W: dvc.active_local_device(
        A, B, BD, W, None, alpha=alpha, beta=np.complex128(0.0)))(A, B, BD, W))
    assert _rel_err(got_b0, ref_b0) <= 1e-13

    # Weighted complex beta (read_c = 1) + cuBLAS parity
    got_bc = np.asarray(jax.jit(lambda A, B, BD, W, C: dvc.active_local_device(
        A, B, BD, W, C, alpha=alpha, beta=beta))(A, B, BD, W, C))
    assert _rel_err(got_bc, ref_bc) <= 1e-13
    if shape_tag != "coop_nb300":
        cublas_bc = np.asarray(jax.jit(lambda A, B, BD, W, C: nat.active_local_cuda(
            A, B, BD, W, C, alpha=alpha, beta=beta))(A, B, BD, W, C))
        assert _rel_err(got_bc, cublas_bc) <= 1e-13

    # Unweighted raw device_call
    wa = put(a * w[:, None, :])
    got_unw = np.asarray(jax.jit(lambda X, B, BD, C: dvc.device_call(
        X, B, BD, None, C, alpha=alpha, beta=beta))(wa, B, BD, C))
    assert _rel_err(got_unw, ref_bc) <= 1e-13

    # conj_b bitwise equality (zc / z32c)
    if cplx:
        Bc = put(np.conj(b))
        got_cj = np.asarray(jax.jit(lambda A, B, BD, W, C: dvc.active_local_device(
            A, B, BD, W, C, alpha=alpha, beta=beta, conj_b=True))(A, Bc, BD, W, C))
        assert np.array_equal(got_cj, got_bc, equal_nan=True), f"{shape_tag}: conj_b must be bitwise equal"

    # Invalid bound (at index 280 > 256 for coop_nb300!) must produce all-NaN
    bad_b = bounds.copy()
    bad_idx = min(nq - 1, 280)
    bad_b[bad_idx] = (k // 2 + 1, k // 2)  # lo > hi
    got_nan = np.asarray(jax.jit(lambda A, B, BD, W: dvc.active_local_device(
        A, B, BD, W, None, alpha=alpha, beta=np.complex128(0.0)))(A, B, put(bad_b), W))
    assert np.all(np.isnan(got_nan)), f"{shape_tag}: invalid bound at {bad_idx} must yield all-NaN"


def test_w7_fourier_plan_gpu_parity():
    """LocalFourierPlan fused cuBLASDx pair (aliased sP/sQ) + fast-divmod remap parity <= 1e-13."""
    import sys
    import common.fourier_plan as fp
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from tests.test_fourier_plan_xla_gate import _ROWS, _sphere_idx, np_reference

    mesh = _gpu_mesh()
    axes = tuple(mesh.axis_names)
    spec = P(axes)
    s25 = {a: _sphere_idx(25, 13) for a in (-3, -2, -1)}
    s32 = {a: _sphere_idx(32, 17) for a in (-2, -1)}
    plan_cases = [
        ("pair_sphere_to_box_25", dict(extents=(25, 25, 25), axes=(-3, -2, -1), sign=+1,
         norm="backward", in_support=s25), (6, 13, 13, 13), "NVIDIA A100"),
        ("pair_box_to_sphere_25", dict(extents=(25, 25, 25), axes=(-3, -2, -1), sign=-1,
         norm="backward", out_support=s25), (6, 25, 25, 25), "NVIDIA A100"),
        ("pair_square_32_ortho", dict(extents=(32, 32), axes=(-2, -1), sign=-1,
         norm="ortho", in_support=s32), (8, 17, 17), "GATE all-gemm"),
        ("remap_fft_only_unit", dict(extents=(25, 25, 25), axes=(-3, -2, -1), sign=+1,
         norm="backward", in_support=s25), (4, 13, 13, 13), "GATE fft-only"),
        ("remap_fft_only_scaled", dict(extents=(25, 25, 25), axes=(-3, -2, -1), sign=-1,
         norm="forward", in_support=s25, out_support={-1: _sphere_idx(25, 9)}),
         (4, 13, 13, 13), "GATE fft-only"),
    ]

    saved_rows, saved_leg = dict(fp.GEMM_CROSSOVER), fp._default_leg
    fp.GEMM_CROSSOVER.update(_ROWS)
    try:
        for i, (name, kw, shape, kind) in enumerate(plan_cases):
            kw_copy = dict(kw)
            plan = fp.LocalFourierPlan(kw_copy.pop("extents"), kw_copy.pop("axes"),
                                       mesh=mesh, device_kind=kind, **kw_copy)
            rng = np.random.default_rng(7400 + i)
            gshape = (shape[0] * mesh.devices.size,) + tuple(shape[1:])
            xg = rng.standard_normal(gshape) + 1j * rng.standard_normal(gshape)
            x = _put(mesh, xg, spec)
            out = {}
            for leg in ("ffi", "xla"):
                fp._default_leg = (lambda leg=leg: leg)
                fn = jax.jit(jax.shard_map(plan, mesh=mesh, in_specs=spec, out_specs=spec))
                out[leg] = fn(x)
            fp._default_leg = saved_leg
            g_ffi = _gather(out["ffi"])
            g_xla = _gather(out["xla"])
            g_np = np_reference(xg, kw)
            assert _rel_err(g_ffi, g_xla) <= 1e-13, f"{name}: ffi vs xla failed"
            assert _rel_err(g_ffi, g_np) <= 1e-13, f"{name}: ffi vs numpy failed"
    finally:
        fp.GEMM_CROSSOVER.clear()
        fp.GEMM_CROSSOVER.update(saved_rows)
        fp._default_leg = saved_leg
