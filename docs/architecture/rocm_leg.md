# The ROCm leg's kernels and their CUDA twins

This page owns the native kernels that `liblorrax_ffi_rocm.so` (built by
`config/frontier/build_ffi_rocm.sh`) runs where CUDA uses a vendor library or a
CUDA-only kernel, and each one's CUDA twin and status. The complete handler
catalog and leg table live in [The FFI layer](ffi_layout.md#platform-legs);
k-convolution mode rules live in [k-convolution](kconv.md); host-sync rules live
in [Host–device synchronization](host_device_sync.md#legs).

Every number on this page is from MI250X (Frontier). gfx94x (MI300) takes the
MFMA path by the target-id rule, but it has not been measured.

## Available ROCm kernels & Python entry points — reuse instead of re-implementing

| operation | Python entry point | ROCm native target(s) | gate |
|---|---|---|---|
| Device-bounds active-range GEMM | `distrib_la.panel_matmul` / `_active_local_device` | `lorrax_active_gemm_device[_out]` (hipRTC MFMA) | `tests/gates/test_active_local_native_gate.py` |
| k-leading / k-minor FFT & conv (modes 2–5) | `common.fft_helpers.make_[local_]k{conv,fft}_{klead,kminor}` | `lorrax_kdft_k{conv,fft}_{klead,kminor}` (hipRTC) | `tests/subsys/test_subsys_kconv_rocm.py` |
| Unfolded Σ / W / χ₀ k-box (modes 7, 9, 11) | `common.fft_helpers.make_{kconv_klead_unfold,kfft_klead_unfold,kconv_chi_unfold,kconv_chi_vertex}` | `lorrax_kdft_{kconv_klead_unfold,kfft_klead_unfold,kconv_chi_unfold,kconv_chi_vertex}` | `tests/gates/test_kdft_kbox_gate.py`, `tests/subsys/test_subsys_kconv_rocm.py` |
| ISDF pair & plane FFT (modes 1, 6, 10) | `common.fft_helpers.make_fused_conv_{kparent,kplane}`, `ffi.fft.make_plane_fft_gather` | `lorrax_kdft_{kconv_parent,kconv_plane,plane_fft_gather}` | `tests/gates/test_kdft_parent_gate.py`, `tests/gates/test_kdft_plane_gate.py` |
| BSE outer-product load / decode | `common.fft_helpers.make_local_kconv_klead_outer[_decode]` | `lorrax_kdft_kconv_klead_outer[_decode]` | `tests/gates/test_kdft_outer_gate.py` |
| Little-group Reynolds projector | `ffi.lg_project.lg_project_local` | `lorrax_lg_project` (hipRTC) | `tests/subsys/test_subsys_gw_sigma.py` |
| Local separable DFT (`LocalFourierPlan`) | `common.fourier_plan.LocalFourierPlan` | `lorrax_fourier_plan_rocm` (rocBLAS + hipFFT + hipRTC remap) | `tests/gates/test_fourier_plan_xla_gate.py` |
| Batched local eigh & > 2 GiB local LU | `distrib_la.local_eigh.eigh_local`, `distrib_la.local_lu.solve_local` | `lorrax_rocsolver_{batched_eigh,lu_solve,tri_solve}` | `tests/gates/test_rocsolver_eigh_gate.py`, `tests/gates/test_rocsolver_lu_gate.py` |
| Distributed eigh (single & batched) | `distrib_la.plan('eigh')` | `lorrax_elpa_eigh`, `lorrax_elpa_batched_eigh` | `tests/gates/test_distrib_la_elpa_gate.py`, `tests/subsys/test_subsys_distrib_la.py` |
| Device-descriptor active subspace | `distrib_la.plan_subspace`, `plan_orthogonalization` | `lorrax_active_subspace_{store,project,reconstruct,gram,ortho,subtract,subtract_gram}` (`devsize`) | `tests/gates/test_subspace_native_gate.py` |
| Parallel HDF5 slab/union I/O | `file_io.slab_io` over `ffi.io` | `lorrax_phdf5_{read,read_multi,read_kchunk_union,write,write_independent}` | `tests/subsys/test_subsys_io_phdf5_slab.py` |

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
- the weights (and optional `conj_b`) are applied on load;
- there is no host read or sync, no operand or weighted copy and no workspace;
- inactive storage is never loaded, and FLOPs run over the active width only;
- invalid bounds give NaN.

**FP64 matrix cores** (lanes mfma, mfma2, Wave 8 XOR-swizzled LDS). Under
`LRX_MFMA`, which the host sets only for gfx90a and gfx94x target ids, the
inner product runs on `v_mfma_f64_16x16x4f64`, with complex128 as the exact 4M
form. The shared device kernel also has a CUDA 3-stage `cp.async` pipelined
DMMA arm (`LRX_DMMA_STAGES=3`, 48 KiB smem, 2 blocks/SM, plus 32×32 `z32` tile
rule) for compute capability 8.0 or newer; other targets use its generic FMA
arm. Both GPU legs default to `device`; the optional `native` arm uses cuBLAS
or rocBLAS.
- **Unpadded double-buffered XOR-swizzled LDS (ROCm MFMA).** Two K-slabs sit in
  unpadded XOR-swizzled LDS (32 KiB at 64×64 → 2 blocks/CU; 16 KiB at 32×32 → 4
  blocks/CU) with zero CDNA LDS bank conflicts across all 32 banks, hoisted
  `Wq` weighting, and a single `__syncthreads()` per K-slab.
- The block tile is chosen per call from (m, n). The 32×32 entry (`z32`/`d32`)
  is used when its useful fraction exceeds 64×64 by more than five percentage
  points: m = n = 156 covers 160 instead of 192, while 312 stays on 64×64.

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
level. Gate: `tests/gates/test_active_local_native_gate.py` (against masked, interval
and dense, same device, 1e-13), at P=1 and on every rank at P=4.

**Rejected on ROCm.**
- `native` (rocBLAS behind the leg-neutral `cublas/local_active_gemm_ffi.cc`):
  its per-call bounds read and stream sync drain the stream inside the τ loop
  (Σ τ 13.28 s with the `select` guard).
- rocBLAS over all K with zeroed weights (the `full` guard): 7.99 s, and it reads
  inactive storage.

**CUDA twin.** The same `device` source is compiled by NVRTC, using its 3-stage
`cp.async` pipelined DMMA (`mma.sync.m8n8k4.f64`, `LRX_DMMA_STAGES=3`, 64×64
and 32×32 tiles) arm on sm_80 and newer, or generic FMA on older devices. The
optional `native` cuBLAS handler remains available to the gate.

## 2 kdft $O(N\log N)$ engine and k-box parity {#kdft}

The ROCm ports of the CUDA mathdx k-convolution family, parent-load pair
convolution, plane FFT and BSE outer kernels. Full launch rules and gates live
in [k-convolution](kconv.md).
- **Startup probe & readiness stamp (`ffi.fft.require_kconv`, Wave 19.5).**
  Startup verifies every target in `_ROCM_KLEAD_TARGETS` and `_ROCM_KBOX_TARGETS`
  (`_require_kdft_targets`) and runs `_probe_kdft`, which checks a content-keyed
  readiness stamp `(device_kind, hiprtc_version [hiprtcVersion + mapped
  libhiprtc/libamdhip64 SHA-256], liblorrax_ffi_rocm_sha256)` in
  `cubin_cache_dir()` before running the 2×1×1 hipRTC probe. Any per-rank probe
  failure demotes every rank uniformly via host KV-store `_demote_if_any_failed`
  (`common.collectives.all_gather_processes`).
- **Compile-time $O(N\log N)$ line FFT (`kdft_plan.h`, `kdft_core.h`,
  `kbox_stage.cuh`).** Replaces the retired $O(N^2)$ direct DFT across all
  `kdft` and `plane_gather` kernels using compile-time mixed-radix Stockham +
  Winograd `{2, 3, 4, 5, 8, 16, 32}` + conjugate-pair `{7}` + Rader prime
  `{11..37}` up to $N \le 40$ (max FP64 error $7.76\times 10^{-16}$ across
  $N = 1..40$; 10–38× fewer multiplies on $\{2,3,5\}$-smooth grids $N = 12..40$).
- **Modes 2–5 (`kdft/kdft_{klead,kminor}_*`):** k-leading and k-minor FFT and
  stored-kernel convolution up to axis ≤ 128, $N_k \le 10240$. Mode 4 split
  `out_layout=1` work buffer is queried by `lrx_kminor_workspace_bytes_rocm`.
- **Modes 1 and 6 (`kdft/kbox_{parent,plane}_*`):** typed parent load and
  route-G plane pair convolution on the k-box stage (`lorrax_kdft_kconv_parent`,
  `lorrax_kdft_kconv_plane`). Note: C++ also compiles conjugation-closure
  handlers (`KDftKconv{Parent,Plane}ConjFfi`), while `ffi.fft` currently routes
  ROCm to `kdft` when `close_conj=False, equal_windows=False, q_sel=None,
  vertices=None` and uses XLA otherwise.
- **Mode 7 (`kdft/kbox_unfold_*`):** `lorrax_kdft_kconv_klead_unfold` implements
  fused single-arm `m7f` (wavefront SSO broadcast of $W_R$, SMEM `kout`/spin
  cache, spin identity/diag/antidiag fast-paths, 2-stage `(y, x)` IBZ output
  pruning) plus C++ split arms (arm 2 column-resident / arm 1 4-phase) and a
  C++ fused `W_wedge` symbol (`KDftKconvKleadUnfoldWParentFfi`). In Python
  (`ffi.fft.kdft_kbox_refusal`), `make_kconv_klead_unfold` currently routes
  ROCm to `lorrax_kdft_kconv_klead_unfold` on the single arm (`arm 0`, unfused
  `W_prep` or XLA-prepped `w_tables`), falling back to XLA unfold + `kdft`
  mode 2 above single-arm residency.
- **Modes 9 and 11 (`kdft/kbox_rspace_*`):** `lorrax_kdft_kfft_klead_unfold`,
  `lorrax_kdft_kconv_chi_unfold`, and `lorrax_kdft_kconv_chi_vertex` run on
  three arms (`single`, `split`, `split3`; prebuilt at trace time via
  `lrx_kbox_rspace_prebuild_rocm`). C++ also builds `KDftKconvChiUnfoldQFfi`
  (universal `m11q`), while `ffi.fft.chi_q_store_ok` currently enables `rows=`
  only on CUDA and promotes `float64` `acc` on ROCm at the Python wrapper.
- **Mode 10 (`kdft/plane_gather_*`):** `lorrax_kdft_plane_fft_gather` —
  resident planes, gather-on-load, coprime Good–Thomas splits with $O(N\log N)$
  `kdft::line_reg` factor lines ≤ 40. A 32-point axis stays on XLA
  (`GATE kdft-plane-slower`, 0.93×).
- **BSE outer (`kdft/kconv_outer_*`):** `lorrax_kdft_kconv_klead_outer` and
  `lorrax_kdft_kconv_klead_outer_decode` (real `float64` `W_R` + batched
  trials; default measured box rule routes outer load when 8×8 fits half LDS
  and keeps decode on XLA unless `LORRAX_KDFT_OUTER=all`).
- **Little-group projector (`lg_project/lg_project_device_ffi.cc`):**
  leg-neutral hipRTC kernel `lorrax_lg_project` fusing shard-local Reynolds
  projection, `fixed_q_trs` and optional `raw_partner` transpose in 1 launch
  per τ node.
- Per call, one GCD, XLA → kdft: mode 1 on the Fe tile 4.21 → 1.71 ms (2.45×);
  mode 10 on the Fe 25² slab 20.00 → 15.16 ms (1.32×), and 1.07–3.26× elsewhere.
  Fe V2 P=4: ζ 3.14 → 3.00 s, **ζ device peak per rank 10.70 → 6.77 GB**.
- Gates: `tests/gates/test_kdft_kbox_gate.py`, `tests/gates/test_kdft_parent_gate.py`,
  `tests/gates/test_kdft_plane_gate.py`, `tests/gates/test_kdft_outer_gate.py`,
  `tests/subsys/test_subsys_kconv_rocm.py` against `xla_reference` / FP64 reference,
  1e-12.

**CUDA twin.** The mathdx originals (`lorrax_mathdx_kconv_*`,
`lorrax_mathdx_plane_fft_gather`) and `lorrax_lg_project` (NVRTC).

## 3 rocSOLVER batched eigh, local LU & ELPA {#batched-eigh}

**Batched local eigh (`lorrax_rocsolver_batched_eigh`,
`rocsolver/batched_eigh_ffi.cc`).** Makes one
`rocsolver_{z,d}{heevd,syevd}_strided_batched` call per stack (jaxlib's eigh
loops `zheevd` per matrix). `distrib_la.local_eigh.BATCHED_EIGH_ROUTE` holds
the windows:

| dtype | driver | stack ≥ | n | workspace per matrix |
|---|---|---:|---|---:|
| complex128 | `heevd` | 1 | 128–3120 | native query (`lrx_rocsolver_eigh_workspace_bytes`) |
| float64 | `syevd` | 2 | 40–3120 | native query (`lrx_rocsolver_eigh_workspace_bytes`) |

The native query and execution share one cached chunk plan. Its aligned vendor
workspace and tridiagonal E are an explicit `uint8` FFI result (ABI 15), so
XLA buffer assignment owns and prices them. Legacy JAX solves outside these
windows, and the scalar complex128 JAX Jacobi retry, retain their separate
measured allowance.
- `heevdj` (Jacobi) wins only at n ≤ 312 and is 2.8× slower than `heevd` at
  16 × 312, so no window takes it.
- The complex lower bound of 128 is a stopgap for hsuite na_sc's c128[4,96,96]
  stack, whose outcome follows the solver's rounding.
- A matrix rocSOLVER leaves non-finite with `info = 0` (its silent failure) is
  NaN in both outputs on device, so the checked solve refuses it by name.
- `COMPLEX_EIGH_ROUTE` ROCm `reflector` fences the wave-1 `zheevd` defect.
- Gate: `tests/gates/test_rocsolver_eigh_gate.py` (residual, orthogonality,
  eigenvalues and eigenspaces against `jnp.linalg.eigh` on the same GCD, 1e-12).

**Distributed eigh (`lorrax_elpa_eigh`, `lorrax_elpa_batched_eigh`,
`elpa/eigh_ffi.cc`).** One-stage GPU ELPA 2026.02.001 over the MPI mesh context
(`cpp/mesh/`), using XLA-owned workspace buffers for ELPA's device pool and
rocBLAS regions, with batched multi-matrix dispatch (`ElpaBatchedEighFfi`, Wave
17). Gate: `tests/gates/test_distrib_la_elpa_gate.py`,
`tests/subsys/test_subsys_distrib_la.py`.

**Local > 2 GiB LU & distributed LU (`lorrax_rocsolver_lu_solve`,
`lorrax_rocsolver_tri_solve`, `rocsolver/lu_solve_ffi.cc`).** Whole-matrix LU
uses the unified byte-driven capacity route (`distrib_la.analytic_op_bytes` /
`distrib_la.decide_route` via `distrib_la.resolve`, identical across CUDA, ROCm
and CPU; `SINGLE_MATRIX_DISTRIBUTE_BYTES = 3.0 GiB`). Whenever A or RHS spans
more than $2^{31}$ bytes, `distrib_la.local_lu` routes to rocSOLVER `getrf` +
a 64-bit-offset blocked rocBLAS triangular solve to avoid rocBLAS's unblocked
offset defect, with queried workspace + pivot buffer exposed as an explicit
`uint8` FFI result (ABI 14, `lrx_rocsolver_lu_workspace_bytes`). Gate:
`tests/gates/test_rocsolver_lu_gate.py`. Above device room, `distributed` uses the
face-distributed `native2d` owner (blocked partial-pivot LU).

**CUDA twin.** Local eigensolves and LU solves use jaxlib's cuSOLVER
(`families` row `rocsolver`, CUDA `xla`). Distributed solves use cuSOLVERMp
(`lorrax_cusolvermp_eigh`, `lorrax_cusolvermp_batched_eigh`,
`lorrax_cusolvermp_batched_solve_lu_{factors,rm}`).

## 4 Active subspace on the device {#active-subspace}

`active_subspace/active_devsize.cc` + `active_dev_kernel.h` (both ROCm and CUDA
use `handlers = 'devsize'` in `distrib_la.active_subspace.LocalSubspacePlan`):
run-time compiled kernels (`hipRTC` on ROCm, `NVRTC` on CUDA) that read the
active descriptors on the device with zero per-call host sync. On ROCm the
shifted, reflected capacity eigensolve goes through
`lorrax_rocsolver_batched_eigh`. `lorrax_active_subspace_distributed_ortho`
needs cuSOLVERMp's NCCL communicator (`active_ops.cc`, CUDA-only); on ROCm the
JAX `psum` route serves it and native collectives refuse by
`GATE subspace_native_collectives`. Gate: `tests/gates/test_subspace_native_gate.py`.

**CUDA twin.** The **same** `active_devsize.cc` / `active_dev_kernel.h` source,
compiled with NVRTC using 4-warp FP64 DMMA (`mma.sync.m8n8k4` + `cp.async`) on
sm_80+, solving the capacity matrix directly without ROCm's Householder
reflector, plus `active_ops.cc` for `distributed_ortho`.

## 5 Status by family {#status}

| operation | ROCm (`liblorrax_ffi_rocm.so`) | CUDA (`liblorrax_ffi.so`) | status |
|---|---|---|---|
| Σ active-range GEMM | `active_gemm` device (XOR-swizzled MFMA on gfx90a/gfx94x, FMA elsewhere) | `active_gemm` device (3-stage `cp.async` DMMA on sm_80+, 64×64 & 32×32, FMA elsewhere) | both built (one source) |
| k-box k-convolution, modes 2–5, 7, 9, 11 | `kdft` $O(N\log N)$ hipRTC (modes 2–5 up to 128; modes 7 single-arm, 9 & 11 single/split/split3; mode 8 XLA) | mathdx NVRTC (modes 2–5, 7 + fused W / multi-bracket, 8, 9, 11 universal `m11q` + `f64` acc) | both built (mode 8 XLA on ROCm) |
| pair convolution / plane FFT, modes 1, 6, 10 | `kdft` `kbox_parent`, `kbox_plane`, `plane_gather` (coprime ≤ 40; plain options) | mathdx (incl. headerless `m1reg`, `close_conj`/`equal_windows`/`q_sel`/`vertices`, mode 10 non-coprime CT) | both built |
| little-group Reynolds projector | `lorrax_lg_project` (hipRTC) | `lorrax_lg_project` (NVRTC) | both built (+ CPU OpenMP) |
| BSE outer-product k-convolution | `kdft_kconv_klead_outer[_decode]` (real `W_R` + batched trials; measured rule) | `mathdx_kconv_klead_outer[_decode]` (DMMA + `WarpFft3D` + real `W_R` + batched trials + `t_groups`) | both built |
| Local Fourier plan | `fourier_plan_rocm` (rocBLAS + hipFFT + hipRTC remap + Bloch phases, explicit `u8` arena) | `fourier_plan_mathdx` (cuBLAS + cuBLASDx pair + cuFFT + Bloch phases) | both built |
| batched local eigh & > 2 GiB local LU | `rocsolver_batched_eigh`, `rocsolver_{lu,tri}_solve` (explicit `u8` arenas) | jaxlib cuSOLVER | by design |
| distributed eigh | `elpa_eigh`, `elpa_batched_eigh` above byte threshold (`decide_route`), one device within room | `cusolvermp_eigh`, `cusolvermp_batched_eigh` above byte threshold (`decide_route`), one device within room | by design (unified byte rule) |
| distributed LU | one device within room (`decide_route`), otherwise partial-pivot `native2d` | `cusolvermp_batched_solve_lu_{factors,rm}`, or one device within room (`decide_route`); `native2d` also available | shared face-distributed capacity route |
| active subspace | `devsize` (`active_devsize.cc` hipRTC, no host sync) + `rocsolver_batched_eigh` | `devsize` (`active_devsize.cc` NVRTC DMMA, no host sync) + `active_ops.cc` (`distributed_ortho`) | both built (one source) |
| parallel HDF5 | `phdf5` (`stream_wait_event` + `PinnedBufSettler`, `read_multi`) | `phdf5` (`stream_wait_event` + `PinnedBufSettler`, `read_multi`) | one source (+ host leg) |
