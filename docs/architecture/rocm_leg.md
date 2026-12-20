# The ROCm leg's kernels and their CUDA twins

`liblorrax_ffi_rocm.so` (`config/frontier/build_ffi_rocm.sh`) is LORRAX's AMD
ROCm leg (MI250X `gfx90a`; `gfx94x` shares the MFMA paths). Full catalog & CUDA
twins: [FFI layer](ffi_layout.md#kernel-operations); router:
[kconv](kconv.md#router); dense LA & sentinel rules:
[`distrib_la`](../services/distrib_la.md#size-route); sync:
[host–device sync](host_device_sync.md#legs).

**ROCm leg rules:** share leg-neutral source (`lrx::gpu`, `common/gpu_blas.h`,
RTC text); gate against same-device XLA (`ffi.common.families`); hipRTC-compile
for live `gfx*` with FMA fallback; and **NEVER enable `cuda_lhs_jit` /
`xla_gpu_enable_latency_hiding_scheduler` on ROCm** (RCCL async collectives
deadlock across communicators; `panel_matmul` and scalar $\Sigma$ keep LHS off).

## Active-range GEMM, device bounds {#active-gemm}

`ACTIVE_LOCAL_ROUTE` sets `"ROCM": "device"` (`active_gemm/active_gemm_device_ffi.cc`,
shared source with CUDA). Bounds are read on device (zero host copy, zero stream
sync, zero workspace; invalid bounds yield NaN), fusing `weights` and `conj_b`
on load. Under `LRX_MFMA` (`gfx90a`/`gfx94x`), inner products run on
`v_mfma_f64_16x16x4f64` (exact 4M complex128) with unpadded double-buffered
XOR-swizzled LDS (zero conflicts across 32 banks, 1 `__syncthreads()` per K-slab).
Calls select 32×32 (`z32`/`d32`) over 64×64 when useful fraction improves by
$> 5$ percentage points; the `native` rocBLAS arm is rejected in production
because per-call bounds sync stalls the $\tau$ stream.

## `kdft` $O(N\log N)$ engine and k-box parity {#kdft}

Startup (`ffi.fft.require_kconv`) checks `_ROCM_{KLEAD,KBOX}_TARGETS` and a
content-keyed hipRTC readiness stamp `(device_kind, hiprtc_version,
liblorrax_ffi_rocm_sha256)` before the 2×1×1 probe (uniform KV-store demotion).
All `kdft` and `plane_gather` kernels share compile-time $O(N\log N)$
`kdft::line_reg` (mixed-radix Stockham + Winograd `{2,3,4,5,8,16,32}` +
conjugate-pair `{7}` + Rader `{11..37}` for $N \le 40$, error $\le 8\times 10^{-16}$):
Modes 2–5 ($\le 128$, $N_k \le 10240$; Mode 4 `out_layout=1` queries
`lrx_kminor_workspace_bytes_rocm`), plain Modes 1/6, Mode 7 single-arm (`m7f`),
Modes 9 & 11 (`single`/`split`/`split3`, prebuilt via
`lrx_kbox_rspace_prebuild_rocm`, Mode 11 2-D cap `24`; Mode 8 stays on XLA +
`kdft` Mode 3), coprime Mode 10 ($\le 40$ excl. 32 via `GATE kdft-plane-slower`),
BSE outer (8×8 in half LDS; decode stays XLA unless `LORRAX_KDFT_OUTER=all`),
and hipRTC `lorrax_lg_project`.

## rocSOLVER, ELPA, and `active_devsize` {#batched-eigh}

- **Local solvers (`rocsolver/`):** `lorrax_rocsolver_batched_eigh` runs
  strided-batched `{z,d}{heevd,syevd}` (`c128` $n \in [128, 3120]$, `f64`
  $n \in [40, 3120]$) with an ABI-15 `u8` arena (`lrx_rocsolver_eigh_workspace_bytes`)
  and Householder reflector $HAH$. Spans $> 2^{31}$ B route to
  `lorrax_rocsolver_{lu,tri}_solve` (64-bit-offset blocked TRSM, ABI-14 `u8` arena).
- **Distributed `eigh` & active subspace:** `elpa_[batched_]eigh` pins
  `ELPA_SOLVER_1STAGE` with an explicit XLA `u8` pool; `active_devsize.cc` runs
  zero-sync hipRTC subspace kernels + reflected `rocsolver_batched_eigh`
  (distributed CGS2 uses `ordered_psum`; `native_collectives=True` refuses with
  `GATE subspace_native_collectives`).
