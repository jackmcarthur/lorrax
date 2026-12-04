# The ROCm leg's kernels and their CUDA twins

This page owns the native kernels that the ROCm leg runs where
CUDA uses a vendor library or a CUDA-only kernel, and each one's CUDA twin and
status. The handler catalog and the leg table are in
[The FFI layer](ffi_layout.md#platform-legs). The k-convolution modes are in
[k-convolution](kconv.md). Host-sync properties are in
[Host–device synchronization](host_device_sync.md#legs).

Every number on this page is from MI250X (Frontier). gfx94x (MI300) takes the
MFMA path by the target-id rule, but it has not been measured.

**Rules for a leg kernel.**
- **Parallel legs.** One leg-neutral source where the operation allows it
  (`lrx::gpu`, `common/gpu_blas.h`, run-time compiled text). Every CUDA-only or
  ROCm-only optimization names its twin, or says why there is none.
- **Gated against XLA.** Every vendor or native route is gated against the XLA
  route on the same device, with a stated tolerance (`ffi.common.families`
  `gate`, `tol`).
- **Forward-portable.** Kernel text compiles at run time for the device's own
  target id (hipRTC / NVRTC, `common/rtc_build`). Tile sizes, matrix-core paths
  and routes are chosen at run time from the shape and the target, by a stated
  rule, and there is always a generic path. Nothing works only on gfx90a or
  only on sm_80.
- **Never lower the size ceiling.** A kernel adds no workspace beyond the
  existing capped budgets, no resident copy and no second layout.

## 1 Active-range GEMM, device bounds {#active-gemm}

Σ's W synthesis and G builds multiply only the active K range of each row.
`ACTIVE_LOCAL_ROUTE` (`distrib_la._active_local`) picks the implementation per
leg: CUDA `device`, ROCm `device`, cpu `interval`.

**`device`** (`active_gemm/active_gemm_device_ffi.cc`; targets
`lorrax_active_gemm_device`, `lorrax_active_gemm_device_out`) is one run-time
compiled kernel:
- the K loop is clamped per row from the bounds, which are read on the device;
- the weights are applied on load;
- there is no host read or sync, no operand or weighted copy and no workspace;
- inactive storage is never loaded, and FLOPs run over the active width only;
- invalid bounds give NaN.

**FP64 matrix cores** (lanes mfma, mfma2, Wave 8 XOR-swizzled LDS). Under
`LRX_MFMA`, which the host sets only for gfx90a and gfx94x target ids, the
inner product runs on `v_mfma_f64_16x16x4f64`, with complex128 as the exact 4M
form. The shared device kernel also has a CUDA 3-stage `cp.async` pipelined
DMMA arm (`LRX_DMMA_STAGES=3`, 48 KiB smem, 2 blocks/SM) for compute capability
8.0 or newer; other targets use its generic FMA arm. Both GPU legs default to
`device`; the optional `native` arm uses cuBLAS or rocBLAS.
- **Unpadded double-buffered XOR-swizzled LDS (ROCm MFMA).** Two K-slabs sit in
  unpadded XOR-swizzled LDS (32 KiB at 64×64 → 2 blocks/CU; 16 KiB at 32×32 → 4
  blocks/CU) with zero CDNA LDS bank conflicts across all 32 banks, hoisted
  `Wq` weighting, and a single `__syncthreads()` per K-slab.
- The block tile is chosen per call from (m, n). The 32×32 entry is used when its
  useful fraction exceeds 64×64 by more than five percentage points:
  m = n = 156 covers 160 instead of 192, while 312
  stays on 64×64.

| Fe V2 (one GCD, µs per call, 64 chained) | w8 MFMA | w9 (32×32 + prefetch) | rocBLAS |
|---|---:|---:|---:|
| W c128[64,156,936], full K | 1125 (10.4 TF/s) | 840 (13.9 TF/s) | 793 (14.7 TF/s) |
| W, synthetic live 0.32 | 442 | 312 | 594 |
| G c128[64,312,36], full K | 324 | 305 | 313 |

Fe's real active fraction is 0.747, FLOP-weighted (the W calls 0.819; the G
calls 0.625 and 0.503). At partial bounds the kernel beats rocBLAS 1.9–3.5×.
Fe V2 P=4 Σ τ other went 8.13 → 7.07 / 7.02 s with MFMA (w8), then 7.00 → 6.67 s
with the w9 tile and prefetch (mean of 2 runs each); A100 `native` is 7.54 s.
eqp was within 2.1e-8 eV (w8) and 4.8e-8 eV (w9) of the reference, at run-to-run
level. Gate: `tests/test_active_local_native_gate.py` (against masked, interval
and dense, same device, 1e-13), at P=1 and on every rank at P=4.

**Rejected on ROCm.**
- `native` (rocBLAS behind the leg-neutral `cublas/local_active_gemm_ffi.cc`):
  its per-call bounds read and stream sync drain the stream inside the τ loop
  (Σ τ 13.28 s with the `select` guard).
- rocBLAS over all K with zeroed weights (the `full` guard): 7.99 s, and it reads
  inactive storage.

**CUDA twin.** The same `device` source is compiled by NVRTC, using its 3-stage
`cp.async` pipelined DMMA (`mma.sync.m8n8k4.f64`, `LRX_DMMA_STAGES=3`) arm on
sm_80 and newer, or generic FMA on older devices. The optional `native` cuBLAS
handler remains available to the gate; it reads bounds on the host per call and
uses two guard `cond`s.

## 2 kdft $O(N\log N)$ engine and k-box parity {#kdft}

The ROCm ports of the CUDA mathdx k-convolution family, parent-load pair
convolution, plane FFT and BSE outer kernels. The designs are in
[k-convolution](kconv.md).
- **Compile-time $O(N\log N)$ line FFT (`kdft_plan.h`, `kdft_core.h`,
  `kbox_stage.cuh`).** The retired $O(N^2)$ direct DFT fallback has been
  replaced across all `kdft` and `plane_gather` kernels by compile-time
  mixed-radix Stockham + Winograd `{2, 3, 4, 5, 8, 16, 32}` + conjugate-pair
  `{7}` + Rader prime `{11..37}` up to $N \le 40$ (max FP64 error $7.76\times
  10^{-16}$ across $N = 1..40$; 10–38× fewer multiplies on $\{2,3,5\}$-smooth
  k-grids $N = 12..40$).
- **Modes 1 and 6 (`kdft/kbox_{parent,plane}_*`)**: typed parent load and
  route-G plane pair convolution on the k-box stage, including the fused
  `2 * Re(accum)` conjugation-closure option (`LRX_CONJ_CLOSE`).
- **Mode 7 (`kdft/kbox_unfold_*`)**: `orbit_pair`, fused single-arm `m7f` with
  wavefront SSO broadcast of $W_R$ (4×/16× fewer $W_R$ loads for spinor/bispinor),
  SMEM `kout`/spin cache, identity/diag/antidiag spin fast-paths, 2-stage
  `(y, x)` IBZ output pruning (`uint16` plane tables), split arms (arm 2
  column-resident and arm 1 4-phase), and fused `W_wedge` (scalar and Lorentz,
  `lorrax_kdft_kconv_klead_unfold_wparent`).
- **Modes 9 and 11 (`kdft/kbox_rspace_*`)**: spin fast-paths, aligned `load_ns`,
  `float64` accumulator when `complete=1` (`LRX_ACC_F64`, halving HBM traffic),
  write-only overwrite mode, and universal `m11f`/`m11q` across $n_s \in \{1, 2, 4\}$
  on both single and race-free 3-kernel split arms (`lorrax_kdft_kconv_chi_unfold_q`).
- **Mode 10 (`kdft/plane_gather_*`)**: resident planes, gather-on-load,
  Good–Thomas splits with $O(N\log N)$ `kdft::line_reg` factor lines. A
  32-point axis stays on XLA (`GATE kdft-plane-slower`, 0.93×).
- **Little-group projector (`lg_project/lg_project_device_ffi.cc`)**: leg-neutral
  hipRTC kernel `lorrax_lg_project` fusing shard-local Reynolds projection,
  `fixed_q_trs` and optional `raw_partner` transpose in 1 launch per τ node.
- Per call, one GCD, XLA → kdft: mode 1 on the Fe tile 4.21 → 1.71 ms (2.45×);
  mode 10 on the Fe 25² slab 20.00 → 15.16 ms (1.32×), and 1.07–3.26× elsewhere.
- Fe V2 P=4: ζ 3.14 → 3.00 s, and the **ζ device peak per rank 10.70 → 6.77 GB**.
- Gates: `tests/test_kdft_parent_gate.py`, `tests/test_w8_rocm_kdft_parity.py`
  against `xla_reference` / FP64 reference, 1e-12.

**CUDA twin.** The mathdx originals (`mathdx_kconv_*`, `mathdx_plane_fft_gather`)
and `lorrax_lg_project` (NVRTC). The mode-10 CUDA branch goes through the shared
`_plane_gather_call` with identical HLO.

## 3 rocSOLVER batched eigh {#batched-eigh}

`lorrax_rocsolver_batched_eigh` (`rocsolver/batched_eigh_ffi.cc`) makes one
`rocsolver_{z,d}{heevd,syevd}_strided_batched` call per stack; jaxlib's eigh
loops `zheevd` per matrix. `distrib_la.local_eigh.BATCHED_EIGH_ROUTE` holds the
windows:

| dtype | driver | stack ≥ | n | workspace per matrix |
|---|---|---:|---|---:|
| complex128 | `heevd` | 1 | 128–3120 | native query |
| float64 | `syevd` | 2 | 40–3120 | native query |

The native query and execution share one cached chunk plan. Its aligned
vendor workspace and tridiagonal E are an explicit byte-buffer result,
so the actual executable owns and prices them. Legacy JAX solves outside
these windows, and the scalar complex128 JAX Jacobi retry, retain their
separate measured allowance; this change does not make those prices exact.

- `heevdj` (Jacobi) wins only at n ≤ 312 and is 2.8× slower than `heevd` at
  16 × 312, so no window takes it.
- The complex lower bound of 128 is a stopgap for hsuite na_sc's c128[4,96,96]
  stack, whose outcome follows the solver's rounding.
- A matrix rocSOLVER leaves non-finite with `info = 0` (its silent failure) is NaN
  in both outputs, so the checked solve refuses it by name.
- `COMPLEX_EIGH_ROUTE` ROCm `reflector` fences the wave-1 `zheevd` defect.
- Gate: `tests/test_rocsolver_eigh_gate.py` (residual, orthogonality,
  eigenvalues and eigenspaces against `jnp.linalg.eigh` on the same GCD,
  1e-12).

Whole-matrix LU uses the unified byte-driven capacity route
(`distrib_la.analytic_op_bytes` / `distrib_la.decide_route` via
`distrib_la.resolve`, identical across CUDA, ROCm and CPU).
When either A or its RHS spans more than 2³¹ bytes, `distrib_la.local_lu`
uses rocSOLVER factorization followed by a blocked rocBLAS triangular solve;
this avoids the offset defect in the unblocked solve. The native handler's
queried workspace and pivot buffer are explicit XLA results. When a complete
solve does not fit the caller's room, `distributed` uses the existing
`native2d` owner: blocked general LU with global partial pivoting and bounded
face panels. There is no hardcoded matrix-size cutoff; local-vs-distributed
routing follows exact byte thresholds (`SINGLE_MATRIX_DISTRIBUTE_BYTES = 3.0 GiB`
and available device room). Pivot steps have communication latency; the mesh
route provides capacity, with no unconditional speedup claim.

**CUDA twin.** Local eigensolves and LU solves use jaxlib's cuSOLVER
(`families` row `rocsolver`, CUDA `xla`). The room-based capacity route and
cuSOLVERMp serve the local and distributed placements respectively.

## 4 Active subspace on the device {#active-subspace}

`active_subspace/active_devsize.cc` (`NATIVE_HANDLERS` ROCm `devsize`): run-time
compiled kernels that read the active descriptors on the device, with no
per-call host sync. The shifted, reflected capacity eigensolve goes through
`lorrax_rocsolver_batched_eigh`. `distributed_ortho` needs cuSolverMp's
communicator and is CUDA-only; on ROCm the JAX psum route serves it and the
native collective refuses by `GATE subspace_native_collectives`. Gate:
`tests/test_subspace_native_gate.py`. **CUDA twin:** `blas` (`active_ops.cc`,
`active_eigh.cc`), with the descriptors read on the host per call.

## 5 Status by family {#status}

| operation | ROCm | CUDA | status |
|---|---|---|---|
| Σ active-range GEMM | `active_gemm` device (double-buffered XOR-swizzled MFMA on gfx90a/gfx94x, FMA elsewhere) | `active_gemm` device (3-stage `cp.async` DMMA on sm_80+, FMA elsewhere) | both built |
| k-box k-convolution, modes 2–5, 7–9, 11 | kdft $O(N\log N)$ ($N \le 40$, hipRTC; Mode 7 `m7f`/split/`W_wedge`, Mode 11 universal `m11f`/`m11q` + `f64` acc) | mathdx (NVRTC) | both built |
| pair convolution / plane FFT, modes 1, 6, 10 | kdft `kbox_parent`, `kbox_plane` (`2*Re`), `plane_gather` | mathdx | both built |
| little-group Reynolds projector | `lorrax_lg_project` (hipRTC) | `lorrax_lg_project` (NVRTC) | both built (+ CPU OpenMP) |
| BSE outer-product k-convolution | `kdft_kconv_klead_outer[_decode]` (real `W_R` + batched trials) | `mathdx_kconv_klead_outer[_decode]` (DMMA + real `W_R` + batched trials + `t_groups`) | both built |
| Local Fourier plan | `fourier_plan_rocm` (rocBLAS + hipFFT, no fused pair) | `fourier_plan_mathdx` | both built |
| batched local eigh | `rocsolver_batched_eigh` | jaxlib cuSOLVER | by design |
| distributed eigh | ELPA above byte threshold (`decide_route`), one device within room | cuSOLVERMp above byte threshold (`decide_route`), one device within room | by design (unified byte rule) |
| distributed LU | one device within room (`decide_route`), otherwise partial-pivot `native2d` | cuSOLVERMp, or one device within room (`decide_route`); `native2d` also available | shared face-distributed capacity route |
| active subspace | `devsize` | `blas` | both built |
| parallel HDF5 | `phdf5` (`stream_wait_event` + `PinnedBufSettler`) | `phdf5` (`stream_wait_event` + `PinnedBufSettler`) | one source |
