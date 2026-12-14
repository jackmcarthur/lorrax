# The FFI layer

This page describes how LORRAX reaches vendor libraries: the core kernel
operations and the engine each has on each hardware class
([kernel operations](#kernel-operations)), every native target (the
[kernel catalog](#kernel-catalog)), the five layers between a physics call
and a vendor routine, the one C++ tree and its **three platform legs**
(`CUDA`, `ROCM`, `cpu`), which library serves each engine on each machine,
which cuSOLVERMp selects which communication path, which FFT engine the host
library binds, the C++ parallel-HDF5 defaults, closure/ABI enforcement, and how
to tell native failure modes apart. The k-axis convolution kernels have their
own page, [k-convolution](kconv.md); ROCm kernel specifics live in
[ROCm leg](rocm_leg.md); building and sealing the libraries is
[Building the FFI libraries](../installation/ffi-build.md); owner rulings are
in [`decisions.md`](decisions.md), the SlabIO contract in
[`slab_io.md`](slab_io.md), and knob spellings in the
[environment-variable registry](../reference/env_vars.md).

## Kernel operations

One row per core operation — **reuse these Python entry points instead of
re-implementing FFTs, k-convolutions, GEMMs, or solvers.** A plain-XLA route is
built from XLA ops alone (no LORRAX native library); where the column says
*none*, a platform without a LORRAX library has no engine for that operation.

| operation | where it acts | NVIDIA (`CUDA` leg) | AMD (`ROCM` leg) | CPU (`cpu` leg) | plain XLA route | gate | Python entry point |
|---|---|---|---|---|---|---|---|
| **χ₀ = G ⋆ G**, one τ node: `χ₀(R) += α_τ Σ_ab conj(Gᶜ)·Gᵛ` (+ c.c. / `f64` acc / `rows=q`) | gwjax screening (`gw.w_isdf`) | mode 11 on k-box stage (universal `m11f`/`m11q` across `ns∈{1,2,4}` single & split, `LRX_REAL_ACC` `f64` acc, `kconv_chi_vertex`); non-raw-parent paths use mode 3 + XLA trace ([router](kconv.md#router)) | `kdft` mode 11 (`kconv_chi_unfold`, `kconv_chi_vertex`; single/split/split3, `2D ≤ 24`) | XLA unfold + spin trace, host flat-k FFTs | XLA unfold, DFT GEMM / `jnp.fft`, trace | `tests/gates/test_kconv_xla_gate.py`, `tests/gates/test_kdft_kbox_gate.py` | `common.fft_helpers.make_kconv_chi_unfold`, `make_kconv_chi_vertex` |
| **Σ = G ⋆ W**: `Σ_k = FFT_k[IFFT_k Ĝ · W(R)]` (optional fused `W_wedge` & multi-bracket `G`) | gwjax Σ (`gw.ppm_tau_kernel`, `gw.mpa.sigma`, `gw.cohsex_sigma`) | mode 7 on raw-parent Green (`_unfold_kf` single-arm `ns≤2`, `_unfold_xblock` `ns=4`/split; supports `w_tables` Mode 9→7 fusion & 6-D multi-bracket `G`); mode 2 for full-k | `kdft` mode 7 single-arm (`lorrax_kdft_kconv_klead_unfold`), else XLA unfold + `kdft` mode 2 | XLA unfold, `lorrax_mklfft_gw_conv` / `_kconv_klead` | XLA unfold + transforms + product | `tests/gates/test_kconv_xla_gate.py`, `tests/subsys/test_subsys_kconv_rocm.py` | `common.fft_helpers.make_kconv_klead_unfold`, `make_kconv_klead` |
| **Four-current Σ**: `Σ = FFT_k Σ_AB γ_A (IFFT_k Ĝ) γ_B† ∘ W_AB(R)` | gwjax bispinor Σ (`gw.mpa.sector_sigma`) | mode 8 (`lorrax_mathdx_kconv_klead_lorentz_wparent`, single or split arm, unfolds G & W on load) | XLA unfold + `kdft` mode 3 + γ block sum | XLA unfold + host flat-k FFT + γ block sum | XLA unfold + transforms + γ sum | `tests/gates/test_kconv_xla_gate.py` | `common.fft_helpers.make_kconv_lorentz_unfold` |
| **W, V wedge → R space**: `Y_k = IFFT_k(L_k Ô_k R_k†)` | `gw.screening`, `gw.ppm_tau_kernel`, `gw.mpa.sigma`, `gw.cohsex_sigma` | mode 9 (`lorrax_mathdx_kfft_klead_unfold`); full-zone takes mode 3 | `kdft` mode 9 (`lorrax_kdft_kfft_klead_unfold`, single/split/split3) | XLA unfold + host flat-k FFT | XLA unfold + DFT GEMM / `jnp.fft` | `tests/gates/test_kconv_xla_gate.py`, `tests/gates/test_kdft_kbox_gate.py` | `common.fft_helpers.make_kfft_klead_unfold` |
| **k-axis FFT**: `Y = s·FFT^±_k X`, k leading or trailing | χ₀(R)→χ₀(q) (`gw.w_isdf`), `gw.qsgw_head`, `bandstructure.{fh_interp,orbital}`, BSE | mode 3 (k leading), mode 5 (k trailing) | `kdft` modes 3 & 5 (`lorrax_kdft_kfft_{klead,kminor}`, axis ≤ 128, `nk ≤ 10240`) | `lorrax_mklfft_flat_k` (FFTW3 ABI via `dlsym`, [§3c](#3c-which-fft-engine-the-host-library-binds)) | DFT GEMM (ROCm/CPU `nk ≤ 144`) or `jnp.fft` | `tests/gates/test_kconv_xla_gate.py`, `tests/gates/test_kconv_host_gate.py` | `common.fft_helpers.make_flat_k_{fft,fftn,ifftn}`, `make_[local_]kfft_{klead,kminor}`, `get_donated_kfft_kminor` |
| **ζ-fit pair Gram** `C_q` (modes 0, 1) | face-ψ ζ fit (`isdf.core`), `gw.downfold` | mode 1 (`_kconv_parent`, incl. headerless warp-reg `m1reg` for `nk≤64` pow2≤8, `close_conj`, `equal_windows`, `q_sel`, multi-vertex); mode 0 full-k | `kdft` mode 1 (`lorrax_kdft_kconv_parent` for plain options; else XLA) | XLA unfold + host FFTs + spin contraction | XLA unfold + transforms + spin sum | `tests/gates/test_kconv_xla_gate.py`, `tests/gates/test_kdft_parent_gate.py` | `common.fft_helpers.make_fused_conv_kparent`, `make_fused_conv_kpair` |
| **Route-G plane pair contraction** (mode 6) | charge ζ fit route G (`isdf.zeta_mubatch`), `gw.mixed_basis_pair_convolution` | mode 6 (`_kconv_plane`: Bloch phase + L/R split on load, `close_conj`, `equal_windows`, `q_sel`, multi-vertex) | `kdft` mode 6 (`lorrax_kdft_kconv_plane` for plain options; else XLA) | XLA phase/split + host pair tail | XLA phase/split + mode 0 composition | `tests/gates/test_kconv_xla_gate.py`, `tests/gates/test_kdft_plane_gate.py` | `common.fft_helpers.make_fused_conv_kplane` |
| **Route-G plane FFT** (mode 10): `Y = FFT₂(P)` from compact cylinder | charge ζ fit route G (`isdf.zeta_mubatch`) | mode 10 (`_plane_fft_gather`: Good–Thomas or non-coprime Cooley–Tukey splits ≤ 40 within opt-in smem; else XLA; [mode 10](kconv.md#mode-10)) | `kdft` mode 10 (`lorrax_kdft_plane_fft_gather`: coprime splits ≤ 40 within 64 KiB LDS, excluding axis 32) | XLA static-run concat + `local_fftn3` | static-run concat + `local_fftn3` | `tests/gates/test_kconv_xla_gate.py`, `tests/gates/test_kdft_plane_gate.py` | `LocalFourierPlan(in_gather=…)` → `ffi.fft.make_plane_fft_gather` |
| **Little-group Reynolds projection**: `W_q = (1/|G_q|) Σ_g g W_q g†` | tangential Σ W(τ) (`gw.mpa.sigma`, `symmetry_maps`) | `lorrax_lg_project` (NVRTC, 1 launch/τ node) | `lorrax_lg_project` (hipRTC, 1 launch/τ node) | `lorrax_lg_project` (OpenMP host handler) | `ffi.lg_project.xla_reference` | `tests/subsys/test_subsys_gw_sigma.py` | `ffi.lg_project.lg_project_local`, `is_lg_project_available` |
| **BSE W term, trial-stack matvec** | `bse.bse_stack_matvec`, `bse.bse_nontda`, `bse.exciton_bands` | `mathdx_kconv_klead_outer_decode` (DMMA + `WarpFft3D` + batched trials + real `f64` `W_R` + `t_groups`) → `_outer` → mode 2 | `kdft_kconv_klead_outer` (8×8 in half LDS) / `_outer_decode` (`LORRAX_KDFT_OUTER=all`) → `kdft` mode 2 | XLA encode + `lorrax_mklfft_kconv_klead` + XLA decode | XLA encode + `make_local_kconv_klead` + decode | `tests/subsys/test_subsys_bse_roofline.py`, `tests/gates/test_kdft_outer_gate.py` | `common.fft_helpers.make_local_kconv_klead_outer[_decode]` |
| **BSE W term, ring matvec** (mode 4) | `bse.bse_ring_comm`, `bse.w_ladder`, `bse.bse_w_exact` | mode 4 (`lorrax_mathdx_kconv_kminor`) | `kdft` mode 4 (`lorrax_kdft_kconv_kminor`, queried workspace for `out_layout=1`) | `lorrax_mklfft_kconv_kminor` (complex128) | transpose + k-FFT/mul + transpose | `tests/gates/test_kconv_xla_gate.py`, `tests/subsys/test_subsys_kconv_rocm.py` | `common.fft_helpers.make_[local_]kconv_kminor` |
| **Sphere ↔ box 3-D FFT** | `common.wfn_transforms`, `psp.get_DFT_mtxels`, `common.mtxel_sweep`, `gw.qsgw_density` | XLA `fft` → cuFFT | XLA `fft` → hipFFT | XLA:CPU `fft` | this row (`jnp.fft` inside `shard_map`) | `tools/lint/test_fft_shardmap_context.py` | `common.fft_helpers.local_{i,}fftn3`, `make_sharded_{i,}fftn_3d` |
| **Separable local DFT with supports / Bloch phases** | `gw.plane_wave_pipeline`, route-G `in_gather` | `lorrax_fourier_plan_mathdx` (cuBLAS + cuBLASDx pair + cuFFT + Bloch phases; unvalidated wheel turns pair off, no refusal) | `lorrax_fourier_plan_rocm` (rocBLAS + hipFFT + hipRTC remap + Bloch phases; explicit `u8` arena) | XLA (`tensordot` + `local_{i,}fftn3`) | XLA leg | `tests/gates/test_fourier_plan_xla_gate.py`, `tests/unit/test_unit_rocm_cpu.py` | `common.fourier_plan.LocalFourierPlan` ([service](../dev/fourier_plan.md)) |
| **Green build active-range GEMM** | χ₀ (`gw.w_isdf`), Σ (`gw.ppm_tau_kernel`, `gw.cohsex_sigma`, `gw.mpa.sigma`), ζ fit | 2-D SUMMA `panel_matmul` + `lorrax_active_gemm_device[_out]` (3-stage `cp.async` DMMA, 64×64 & 32×32, zero host sync) | same SUMMA + `lorrax_active_gemm_device[_out]` (XOR-swizzled MFMA, zero host sync) | SUMMA + JAX interval matmul (`_active_local`) | CPU engine is plain XLA | `tests/gates/test_active_local_native_gate.py` | `distrib_la.panel_matmul`; `gw.greens_function_kernel.build_G_parents` |
| **Band projection** | Σ_mn, BSE decode, `common.zeta_projection` | face stationary-operator stream (XLA dots); legacy body XLA einsums | same as CUDA | legacy body: `lorrax_mklblas_gemm_batch` (`LORRAX_BANDS_GEMM_FFI`, default on) | XLA einsums (`=0` opt-out on cpu) | `tests/subsys/test_subsys_gw_sigma.py` | `common.contract_bands.contract_bands_block_reshard`; `ffi.gemm.gemm_batch` |
| **Hermitian eigensolve** (local & distributed) | ζ charge factor (`isdf.cplus.factor`), QSGW `H_k`, tangential W | local: cuSOLVER (`jnp.linalg.eigh`); distributed: `cusolvermp_eigh`, `cusolvermp_batched_eigh` | local: `rocsolver_batched_eigh` (ABI 15 `u8` arena) / reflector `eigh`; distributed: `elpa_eigh`, `elpa_batched_eigh` | local: LAPACK; distributed: `scalapack_eigh` | `jnp.linalg.eigh` | `tests/gates/test_rocsolver_eigh_gate.py`, `tests/gates/test_distrib_la_elpa_gate.py`, `tests/subsys/test_subsys_distrib_la.py` | `distrib_la.plan('eigh')`, `distrib_la.local_eigh.eigh_local` |
| **Dyson LU & Cholesky solves** | `gw.w_isdf.solve_w`, `gw.response_bank`, transverse ζ | local: cuSOLVER; distributed: `cusolvermp_batched_solve_lu_{factors,rm}`, `potrf`/`potrs` | local: `rocsolver_{lu,tri}_solve` (> $2^{31}$ B span, ABI 14 `u8` arena) else jaxlib; distributed: `one_device` / `native2d` | local: LAPACK; distributed: `scalapack_batched_solve_lu_factors`; Cholesky `native2d` | local LU & `native2d` | `tests/gates/test_rocsolver_lu_gate.py`, `tests/subsys/test_subsys_distrib_la.py` | `distrib_la.plan('solve_lu')`, `plan('cholesky')`, `distrib_la.local_lu.solve_local` |
| **Active-subspace kernels** (store, project, reconstruct, Gram, CGS2, eigh) | Davidson (`psp.run_nscf`, `bse.bse_solve`, `bse.exciton_bands`) | `active_devsize.cc` (zero-sync NVRTC DMMA) + `_capacity_eigh` + `active_ops.cc` (`distributed_ortho`, NCCL) | `active_devsize.cc` (zero-sync hipRTC) + `rocsolver_batched_eigh`; `distributed_ortho` via JAX `psum` | `CpuSubspacePlan` (NumPy/LAPACK `pure_callback`) | none | `tests/gates/test_subspace_native_gate.py` | `distrib_la.plan_subspace`, `plan_orthogonalization` |
| **Parallel HDF5 slab/union I/O** | all sharded reads/writes via `file_io.slab_io` | `phdf5_{read,read_multi,read_kchunk_union,write,write_independent}` (async GPU staging) | same C++ source over HIP runtime | same C++ source (direct host buffers) | none (one transport; refuses at open) | `tests/subsys/test_subsys_io_phdf5_slab.py` | `file_io.slab_io` ← `ffi.io` ([§5](#5-parallel-hdf5-the-ffi-side)) |

**Every mathdx/kdft kernel** is RTC-compiled for the device's own `sm_<cc>` /
`gfx*`. At startup, `require_kconv` verifies a content-keyed readiness stamp
(CUDA: `sm_arch`, `mathdx_version`, `nvrtc_version`, `liblorrax_ffi_sha256`;
ROCm: `device_kind`, `hiprtc_version`, `liblorrax_ffi_rocm_sha256`) before
running its fast probe (`lrx_kconv_probe_toolchain` on CUDA, `_probe_kdft_jit`
on ROCm), and coordinates demotion via host KV-store `_demote_if_any_failed`.
Operands are complex128; modes 2–5 also accept complex64 on CUDA/ROCm.

**Gaps.**
* No CPU engine: face-layout band projection (gwjax face ψ carriers) and
  prepared active-range Green GEMM.
* No plain-XLA route: face-layout native GEMMs, active-subspace kernels, and
  parallel HDF5 slab I/O.

## Kernel catalog

Every native entry point is an XLA FFI target (registered by a loader) or a
ctypes C entry point. From a target string:
1. **Symbol:** its row in `ffi_loader._{CUDA,ROCM_OWN,HOST}_TARGET_SYMBOLS` or
   `distrib_la.loader._{CUDA,ROCM,HOST}_TARGET_SYMBOLS` gives the C++ symbol.
2. **File:** `git grep -n 'XLA_FFI_DEFINE_HANDLER_SYMBOL' -- src/ffi/cpp` lists
   every handler; phdf5 uses `LRX_PHDF_HANDLER(<X>)` (`<X>Ffi` on CUDA/ROCm,
   `<X>HostFfi` on host).
3. **Python caller:** `git grep -n <target>` finds the constant and `ffi_call`.

Startup refuses a provider missing a required target (`require_kconv`,
`require_fourier_plan`, `ffi.gemm.GATE.enforce`).

| family | source (`src/ffi/cpp/`) | leg; build | registered targets (`lorrax_…`) |
|---|---|---|---|
| mathdx k-convolution | `cufft/kconv_mathdx_cuda_ffi.cc`, `cufft/kbox_stage.cuh`, `common/kconv_abi.h` | CUDA; NVRTC (`-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY`, headerless `m1reg` pow2 FFT, `rtc::PrewarmPool` background prewarm) | `mathdx_kconv_{pair,parent,plane,klead,klead_unfold_kf,klead_unfold_xblock,klead_lorentz_wparent,chi_unfold,chi_unfold_q,chi_vertex,kminor}`, `mathdx_kfft_{klead,klead_unfold,kminor}` |
| BSE outer-product k-convolution | `cufft/kconv_outer_cuda_ffi.cc`, `kdft/kconv_outer_{rocm_ffi.cc,kernel.h}` | CUDA (NVRTC DMMA + `WarpFft3D` + real `f64` `W_R` + batched decode + `t_groups`) & ROCM (hipRTC FMA + real `f64` `W_R` + batched trials) | `mathdx_kconv_klead_outer[_ksum\|_decode]`, `kdft_kconv_klead_outer[_decode]` |
| plane FFT (mode 10) | `cufft/kconv_mathdx_cuda_ffi.cc` (`kPlaneSrc`), `kdft/plane_gather_{ffi.cc,kernel.h}` | CUDA (NVRTC, Good–Thomas & Cooley–Tukey ≤ 40) & ROCM (hipRTC, coprime ≤ 40) | `mathdx_plane_fft_gather`, `kdft_plane_fft_gather` |
| little-group Reynolds projector | `lg_project/lg_project_{device_ffi.cc,host_ffi.cc,kernel.h}` | CUDA (NVRTC), ROCM (hipRTC), host (OpenMP C++) | `lg_project` |
| Local Fourier plan | `cufft/fourier_plan_cuda_ffi.cc`, `cufft/fourier_plan.cu`, `common/fourier_plan_common.h` | CUDA; C++ (cuBLAS, cuFFT), nvcc remap, NVRTC cuBLASDx pair (`lrx_fourier_plan_prewarm_pair`) | `fourier_plan_mathdx`; legacy: `fourier_plan` |
| Local Fourier plan, ROCM leg | `hipfft/fourier_plan_rocm_ffi.cc`, `common/fourier_plan_common.h` | ROCM; C++ over mapped rocBLAS + hipFFT (`dlsym`), hipRTC remap, ABI 14 explicit `u8` arena | `fourier_plan_rocm` |
| run-time compilation & prewarm service | `common/rtc_build.{h,cc}`, `common/lrx_async_gather.h`, `common/kconv_abi.h`, `cufft/kbox_stage_src.h.in` | CUDA (NVRTC) & ROCM (hipRTC); `rtc::PrewarmPool` (2–4 CPU workers, urgent front-queue, atomic `.lock`, separate `lock_wait_ms` vs `disk_load_ms` accounting), `/tmp/lorrax-<user>/rtc-meta` stat-validated metadata cache, pure-Python `LOCK_EX` `/tmp` header staging (`stage_nvrtc_headers`) | none ([compilation §2](compilation.md#2-native-kernels-and-nvrtc-images)) |
| kdft k-leading & k-minor pairs (modes 2–5) | `kdft/kdft_{klead,kminor}_{ffi.cc,kernel.h,plan.h}`, `kdft/kdft_{core,plan}.h` | ROCM; hipRTC, compile-time $O(N\log N)$ Stockham + Winograd + Rader ($N \le 40$) | `kdft_kconv_{klead,kminor}`, `kdft_kfft_{klead,kminor}` |
| kdft k-box modes 1, 6, 7, 9, 11 | `kdft/kbox_{parent,plane,unfold,rspace}_{ffi.cc,kernel.h}` | ROCM; hipRTC, $O(N\log N)$ `line_fft` + `LRX_ACC_F64` (`acc_f64` for `LRX_COMPLETE && !LRX_VTX`) ([ROCm leg §2](rocm_leg.md#kdft)); C++ also compiles `KDftKconv{KleadUnfoldWParent,ChiUnfoldQ,ParentConj,PlaneConj}Ffi` (not yet registered in `ffi_loader.py`) | `kdft_kconv_{parent,plane,klead_unfold,chi_unfold,chi_vertex}`, `kdft_kfft_klead_unfold` |
| host flat-k FFT | `fftw/fft_flat_k_ffi.cc` | host; C++, FFTW3 ABI bound by `dlsym` | `mklfft_{flat_k,gw_conv,kconv_klead,kconv_kminor}` |
| host CBLAS GEMM | `cblas/gemm_batch_ffi.cc` | host; C++ (`LORRAX_BANDS_GEMM_FFI`) | `mklblas_gemm_batch` |
| distributed dense LA | `cusolvermp/`, `scalapack/`, `elpa/`, `mesh/` | CUDA: cuSOLVERMp (2 GiB-capped persistent high-water workspace + `ScratchAllocator` fallback, decoupled `mb = 988 < 1024` LU/potrf blocks, in-place donated square-tile transpose & `A is B` aliasing guard, W30-A RAII stream/workspace guards); host: ScaLAPACK; ROCM: ELPA eigh | [below](#dense-linear-algebra-targets) |
| local active-range GEMM (vendor BLAS) | `cublas/local_active_gemm_ffi.cc` (leg-neutral over `common/gpu_blas.h`) | CUDA (cuBLAS) & ROCM (mapped `librocblas.so.5`); C++ | `cublas_local_active_range_gemm[_out]`, `cublas_local_prepared_active_range_gemm` |
| active-range GEMM, device bounds | `active_gemm/active_gemm_device_ffi.cc`, `active_gemm_kernel.h` | CUDA & ROCM (`ACTIVE_LOCAL_ROUTE` default `device`); 3-stage `cp.async` DMMA (64×64 & 32×32) on sm_80+, XOR-swizzled MFMA on gfx90a/gfx94x, FMA elsewhere | `active_gemm_device[_out]` |
| active subspace (device descriptors) | `active_subspace/active_devsize.cc`, `active_dev_kernel.h`, `active_ops.cc`, `active_eigh.cc` | CUDA (NVRTC 4-warp DMMA `devsize` + `active_ops.cc` `distributed_ortho` over NCCL) & ROCM (hipRTC `devsize` + `rocsolver_batched_eigh`); `ActiveSubspaceEighFfi` retained in C++ only | `active_subspace_{store,project,reconstruct,gram,ortho,subtract,subtract_gram}` (CUDA & ROCM); `active_subspace_distributed_ortho` (CUDA only) |
| local rocSOLVER eigh & > 2 GiB LU | `rocsolver/batched_eigh_ffi.cc`, `rocsolver/lu_solve_ffi.cc` | ROCM; mapped rocSOLVER/rocBLAS; ABI 14/15 explicit `u8` workspace arenas ([ROCm leg §3](rocm_leg.md#batched-eigh)) | `rocsolver_batched_eigh`, `rocsolver_{lu,tri}_solve` |
| parallel HDF5 | `phdf5/` | all 3 legs; C++ (HDF5, MPI; non-blocking GPU staging + `PinnedBufSettler`, `stream_synchronize(ctx->stream)` teardown, `has_side_effect=True` FFI calls) | `phdf5_{read,read_multi,read_kchunk_union,write,write_independent}` |

**Architectures.** Every nvcc TU carries the SASS and PTX of
`CMAKE_CUDA_ARCHITECTURES` (§2); every NVRTC/hipRTC kernel compiles for the
device's own `sm_<cc>` / `gfx*` ([compilation §2](compilation.md#2-native-kernels-and-nvrtc-images)).
Launch sizes derive from device attributes; `cp.async` (sm_80+) is the only
architecture-specific instruction (`common/lrx_async_gather.h`,
`cufft/kbox_stage.cuh`, `active_gemm_kernel.h`, `active_dev_kernel.h`).

**Kernel lessons.** Each family's measured record stays in one comment block at
its Python owner (never inside RTC C++ text, which hashes into the cubin key):

| family | comment block above |
|---|---|
| k-box k-convolution, modes 2–5, 7–9, 11 | `src/ffi/fft.py:make_kconv_klead_unfold` |
| ζ-fit pair convolution and plane FFT, modes 0, 1, 6, 10 | `src/ffi/fft.py:make_fused_conv_kpair` |
| BSE outer-product load and fused decode | `src/ffi/fft.py:make_local_kconv_klead_outer_decode` |
| local active-range GEMM | `services/distrib_la/src/distrib_la/_active_local_cuda.py:active_local_cuda` |
| 2-D SUMMA Green build | `services/distrib_la/src/distrib_la/_panel_matmul.py:panel_matmul` |
| tangential W(τ) synthesis and transposes | `src/gw/mpa/sigma.py:synthesize_tangential_parents` |

### Dense linear algebra targets

`distrib_la` owns all calls, routing, and refusals ([`distrib_la`](../services/distrib_la/api.md));
the handlers live in `src/ffi/cpp/`.

| target (`lorrax_…`) | symbol, file | `distrib_la` entry | selected by |
|---|---|---|---|
| `cusolvermp_eigh`, `cusolvermp_batched_eigh` | `EighMpFfi`, `CusolverMpBatchedEighFfi`, `cusolvermp/eigh_ffi.cc` | `_cusolvermp.distributed_eigh` (single & batched async infos) | `linalg = distributed` / `auto` on CUDA |
| `cusolvermp_batched_potrf`, `_potrs` | `CusolverMpBatched{Potrf,Potrs}Ffi`, `cusolvermp/batched_{potrf,potrs}_ffi.cc` | `batched_distributed_cholesky`, `_potrs` | explicit `cholesky` request |
| `cusolvermp_batched_solve_lu_factors`, `_rm` | `CusolverMpBatchedSolveLu{Factors,RowMajor}Ffi`, `cusolvermp/batched_solve_lu_ffi.cc` | `batched_distributed_solve_lu` | W Dyson solve under `linalg = distributed` / `auto` |
| `scalapack_eigh` | `ScalapackEighHostFfi`, `scalapack/eigh_ffi.cc` | `_scalapack.distributed_eigh` | `linalg = distributed` on cpu |
| `scalapack_batched_solve_lu_factors` (`_getrf`, `_getrs` in `ffi_loader`) | `ScalapackBatched{SolveLuFactors,Getrf,Getrs}HostFfi`, `scalapack/{solve_lu,getrf_getrs}_ffi.cc` | `batched_distributed_solve_lu` | `solve_lu` distributed on cpu |
| `elpa_eigh`, `elpa_batched_eigh` | `ElpaEighFfi`, `ElpaBatchedEighFfi`, `elpa/eigh_ffi.cc` | `_elpa` (one-stage GPU ELPA 2026.02.001 built via `LORRAX_ELPA_ROCM_DIR`) | `linalg = distributed` / `auto` eigh on ROCm above byte threshold |
| `rocsolver_batched_eigh` | `RocsolverBatchedEighFfi`, `rocsolver/batched_eigh_ffi.cc` | `local_eigh.BATCHED_EIGH_ROUTE` | local complex/real eigh stacks on ROCm |
| `rocsolver_lu_solve`, `_tri_solve` | `Rocsolver{Lu,Tri}SolveFfi`, `rocsolver/lu_solve_ffi.cc` | `local_lu.LOCAL_LU_ROUTE` | local ROCm LU / triangular solves > $2^{31}$ B span |

ROCm has no distributed LU or Cholesky FFI target: `distributed` LU uses
`one_device` within room and face-distributed partial-pivot `native2d`
otherwise ([size route](../services/distrib_la/backends.md#size-route)).
Legacy C++ symbols `CusolverMpBatched{SolveLu,Getrf,Getrs}Ffi` and
`ScalapackBatchedSolveLuHostFfi` remain in C++ for backward compatibility with
older trees, while `distrib_la.loader` registers the active factor-aliasing and
row-major LU targets above.

**ctypes C entry points** (suffixed per `common/c_abi.h` where compiled into
multiple legs):
- Contexts & registry: `lrx_{nccl_unique_id_bytes,fill_nccl_unique_id,create_cusolvermp_context,destroy_cusolvermp_context,cusolvermp_release_workspace,smoke_allreduce_sum,version_info}` (CUDA); `lrx_mesh_{context_create,context_destroy,init_mpi}` (host/ROCm, `mesh/context.cc`); `lrx_ctx_{bind,unbind}` (all legs, `common/ctx_registry.cc`).
- phdf5 lifecycle & posted controls: `lrx_phdf5_{open,close,close_timed,init_mpi,ensure_dataset,open_dataset_ro,dataset_geometry,read_whole,staging_totals,post_control,retract_control,pending_controls}`.
- Workspace queries: `lrx_eigh_workspace_bytes[_block]`, `lrx_lu_{workspace_bytes,getrs_room}`, `lrx_active_eigh_lwork` (CUDA); `lrx_rocsolver_{eigh,lu}_workspace_bytes`, `lrx_kminor_workspace_bytes`, `lrx_fourier_plan_workspace_bytes` (ROCm; emitted with `_rocm` via `LRX_C_ENTRY` and bound unsuffixed by `_bind_c_abi`).
- RTC probe & prewarm hooks: `lrx_kconv_{probe_toolchain,prewarm_grid,prewarm_run,prewarm_plane,prewarm_drain}`, `lrx_fourier_plan_prewarm_pair` (CUDA); `lrx_kbox_rspace_prebuild` (ROCm; emitted as `_rocm`).
- Per-leg stamps: `lorrax_ffi_{cuda,rocm,host}_abi_version` and `lorrax_ffi_{cuda,rocm,host}_build_config`.

---

## 1. The layers

Five, outermost first. Each one can refuse; none silently substitutes.

| # | Layer | Lives in | Job |
|---|---|---|---|
| 1 | **Consumer** | `src/gw/`, `src/file_io/`, `src/bse/`, … | states *logical* intent: shapes, not strides |
| 2 | **Service facade** (Python) | `src/ffi/{io,fft,gemm,lg_project}.py`; `services/distrib_la/` | owns call grammar, descriptors, backend routing |
| 3 | **Gate** | `lxkit.gate` via `src/ffi/gate.py`; `distrib_la.resolve`; `ffi.fft.require_kconv` | announce-or-refuse: explicit requests refuse, never downgrade |
| 4 | **XLA FFI custom call & closure** | `src/ffi/common/ffi_loader.py`, `distrib_la.loader`, both over `lxkit.native_provider` | locates, enforces dependency closure + ABI 15, registers targets |
| 5 | **C++ handler + vendor library** | `src/ffi/cpp/<vendor>/` | MPI-IO / BLAS / FFT / RTC / solver call |

**A vendor dependency enters only through one facade, with run-time resolution
and an announced refusal, and is gated against the XLA path on the same device**
([XLA reference ruling](decisions.md#xla-reference)).

### Python-side module map

* `ffi/io.py` (parallel HDF5, `has_side_effect=True` on all FFI read/write
  calls), `ffi/fft.py` ([k-convolution router](kconv.md#router), ROCm `kdft`
  rules, readiness stamps, pure-Python `LOCK_EX` `stage_nvrtc_headers()`, CUDA
  prewarm hooks, `LocalFourierPlan` FFI glue), `ffi/gemm.py` (host batched
  GEMM), `ffi/lg_project.py` (little-group Reynolds projector), `ffi/gate.py`
  (`lxkit.gate` bound to `ffi_loader.probe_target`), `ffi/common/families.py`
  (`FAMILIES` per-leg table), and `ffi/common/ffi_loader.py`. Loader, probe,
  and I/O memo tables are guarded by `threading.RLock()`.
* Distributed dense linear algebra and active subspace live in
  `services/distrib_la` (`distrib_la.loader`), sharing `lxkit.native_provider`.

### Platform legs {#platform-legs}

A *leg* is one library that registers LORRAX's target names under one XLA
platform. `lxkit.LEGS` (`services/lxkit/src/lxkit/legs.py`) is the single table
of per-leg facts (ABI symbols, XLA flag defaults, allocators, kernel caches,
memory-model allowances, collective libraries, profiler limits) shared by both
loaders, `lxkit.native_provider`, `lxkit.memory`, `lxkit.gate`, and `runtime`.

| key | vendor | library | pin | C-ABI suffix | process hosts it when |
|---|---|---|---|---|---|
| `cpu` | `cpu` | `liblorrax_ffi_host.so` | `LORRAX_FFI_HOST_SO` | `_host` | always |
| `CUDA` | `cuda` | `liblorrax_ffi.so` | `LORRAX_FFI_SO` | (none) | `JAX_PLATFORMS` unset or `cuda`/`gpu`, `/dev/nvidia*` (or WSL2 `libcuda.so.1`), `CUDA_VISIBLE_DEVICES` not empty |
| `ROCM` | `rocm` | `liblorrax_ffi_rocm.so` (`config/frontier/build_ffi_rocm.sh`) | `LORRAX_FFI_ROCM_SO` | `_rocm` | `JAX_PLATFORMS` unset or `rocm`, `/dev/kfd`, `ROCR_`/`HIP_VISIBLE_DEVICES` not empty |

The process's accelerator leg opens before the host leg
(`lxkit.accelerator_leg_to_open_first`). A sealed bundle binds the host leg and
exactly one device leg (`lorrax_ffi_bundle.json`, schema 2).

**Dependency closure & fast startup attestation (`lxkit.native_provider`, Wave 19.5).**
Every leg enforces its recorded NEEDED closure (`CLOSURE_SCHEMA = 2`:
`<leg>.closure.json` for checkout builds, or `closures` inside
`lorrax_ffi_bundle.json` for sealed bundles; CLI `python -m lxkit.closure
verify|identity <leg.so>`):
1. Checks leg bytes, recorded file sizes/mtimes, and SHA-256 digests (`check_record_files`). Large files (≥ 1 MiB) use a **user-private `0o700` `flock`-locked node-local SHA-256 cache** (`/tmp/lorrax-<uid>/native_sha256_v1.json`, capped at 512 entries, 50 ms non-racy stat guard) plus **4-thread parallel prefetch** (`_prefetch_sha256` when ≥ 2 uncached files ≥ 1 MiB).
2. Preloads recorded non-`attest` dependencies by exact path (`RTLD_GLOBAL`), opens the leg, and verifies `/proc/self/maps` via **in-memory `dl_iterate_phdr()` SONAME inspection** (`_dl_sonames()` / `_mapped_sonames()` — reads `DT_SONAME` directly from loaded ELF program headers with zero filesystem opens or EOF mmap faults on CFS/Lustre, falling back to `_elf_dynamic` only if unavailable).
3. Requires every recorded family to be mapped **exactly once** at the recorded path or byte-identical SHA-256 (`GATE native-closure`), verifies one mapped MPI runtime (`assert_one_mapped_mpi_runtime`), checks live `lorrax_ffi_{cuda,rocm,host}_abi_version == 15` (`LORRAX_FFI_ABI_VERSION`), and verifies `dladdr` symbol origin matches the selected `.so`.

**Native families per leg.** `src/ffi/common/families.py` (`FAMILIES`) declares
each family's per-leg state (`built`, `xla`, `elsewhere`, `host`, `refused`),
tolerance, and gate. `ffi_loader` derives shared ROCm family prefixes from it.
Tests: `tests/unit/test_unit_runtime_and_closure.py`, `tests/subsys/test_subsys_kconv_rocm.py`.

**Per-leg facts in C++.** `src/ffi/cpp/common/leg.h` is the C++ counterpart of
`lxkit.LEGS` (`LRX_LEG_BLOCK_LDS`: 64 KiB on ROCM, 48 KiB on CUDA);
`common/rtc_build.h` owns RTC spellings (`-O3` for hipRTC, `--dopt=on` for
NVRTC, `.hsaco` vs `.cubin`).

---

## 2. The one C++ tree

`src/ffi/cpp/`: one `CMakeLists.txt`, all three platform legs behind an
explicit `-DLORRAX_FFI_PLATFORM=cuda|rocm|host` selector (`FATAL_ERROR` when
unset).

```
src/ffi/cpp/
├── CMakeLists.txt           -DLORRAX_FFI_PLATFORM=cuda|rocm|host; FATAL_ERROR when unset
├── build.sh  build_host.sh  leg build scripts (container CUDA leg; generic host leg)
├── exports_{cuda,rocm,host}.map  version scripts: *lorrax_ffi* internals are local
├── gate_one_{mpi,hdf5,fftw}.sh  gate_one_odr.py
├── run_shifter.sh  in_container.sh  select_gpu.sh
├── stage/                   vendor stage scripts, seal_bundle.py, write_checkout_closure.py, stamp_provenance.sh
├── common/                  c_abi.h, lorrax_ffi_abi.h (ABI 15), leg.h, kconv_abi.h,
│                            ctx_registry, rtc_build (NVRTC/hipRTC + PrewarmPool),
│                            fourier_plan_common.h, gpu_{runtime,blas}.h, lrx_async_gather.h
├── phdf5/  lg_project/                               all 3 legs
├── mesh/                                             host & ROCM legs (ScaLAPACK / ELPA MPI mesh)
├── fftw/  cblas/  scalapack/                         host leg
├── active_gemm/  active_subspace/  cublas/           CUDA & ROCM legs
├── kdft/  hipfft/  rocsolver/  elpa/                 ROCM leg
└── cusolvermp/  cufft/                               CUDA leg
```

Basenames repeat across directories (`api.cc`, `context.cc`, `ctx.h`,
`eigh_ffi.cc`), so includes name the directory.

| leg | CMake | library | feature options (default `ON`) |
|---|---|---|---|
| host | `-DLORRAX_FFI_PLATFORM=host` | `liblorrax_ffi_host.so` | `LORRAX_FFI_HAVE_PHDF5`, `LORRAX_HOST_HAVE_SCALAPACK`, `LORRAX_HOST_HAVE_FFTW3` |
| CUDA | `-DLORRAX_FFI_PLATFORM=cuda` | `liblorrax_ffi.so` | `LORRAX_FFI_HAVE_CAL`, `LORRAX_FFI_HAVE_PHDF5` |
| ROCM | `-DLORRAX_FFI_PLATFORM=rocm` | `liblorrax_ffi_rocm.so` | `LORRAX_FFI_HAVE_PHDF5` (required) |
| unset | — | `FATAL_ERROR` naming all legs | — |

* **Host leg.** CUDA-free by construction (`LORRAX_FFI_NO_CUDA=1`); FFTW3 is
  never linked (only recorded as `LORRAX_FFTW3_SO_HINT` for runtime `dlopen`);
  linked with `-Wl,--no-undefined`.
* **CUDA leg.** Complete NVIDIA stack (nvcc, cuBLAS, cuBLASMp, cuSOLVERMp,
  cuSOLVER, cuFFT, NVRTC, NCCL); `nvidia-mathdx` is a run-time wheel.
  `CMAKE_CUDA_ARCHITECTURES` defaults to
  `80;86-real;89-real;90-real;100-real;120`.
* **ROCM leg.** Compiled with `-DLORRAX_FFI_ROCM=1` against `hip::host` and
  parallel HDF5/MPI (no device compiler at build time); hipRTC, rocBLAS,
  rocSOLVER, and hipFFT are resolved lazily from the libraries mapped by the
  JAX ROCm plugin (`dlsym` / beside `libamdhip64`); ELPA links when present.
* **All legs.** `DT_RUNPATH` is `$ORIGIN` alone (`--enable-new-dtags`).
  `exports_{cuda,rocm,host}.map` localise `*lorrax_ffi*` while explicitly
  exporting each leg's two stamps (`lorrax_ffi_{cuda,rocm,host}_abi_version`,
  `lorrax_ffi_{cuda,rocm,host}_build_config`), and `common/c_abi.h` appends
  `_host` / `_rocm` to shared C entry points so any two legs coexist under
  `RTLD_GLOBAL` with zero LORRAX symbol collisions.

Build, verification, sealing, and bundle selection live in
[Building the FFI libraries](../installation/ffi-build.md).

---

## 3. What each machine provides

Versions and launch recipes live in
[Perlmutter](../environment/machines/perlmutter.md) and
[Frontera](../environment/machines/frontera.md).

### 3a. The dependency matrix

| Routine | Perlmutter | Frontera | Alternatives | Check |
|---|---|---|---|---|
| **Flat-k FFT, host leg** | FFTW3 ABI by `dlsym` → cray-fftw | MKL's FFTW3 export, already resident | candidate ladder (§3c) | GATE 5 (load), GATE 8 (engine identity) |
| **Host band-block GEMM** (`ffi.gemm`) | LibSci CBLAS (loops `cblas_?gemm`) | MKL CBLAS (batched entry) | any CBLAS provider (MKL, LibSci, OpenBLAS, BLIS) | GATE 2 |
| **Distributed dense solvers** | cuSOLVERMp (GPU); LibSci ScaLAPACK (CPU) | MKL ScaLAPACK (`-DLORRAX_HOST_HAVE_SCALAPACK=ON`) | ELPA (Frontier ROCm) | — |
| **Distributed transport** | NCCL for cuSOLVERMp (§4); `MPI_COMM_WORLD` split in mesh order for ScaLAPACK / ELPA | Intel MPI | — | `[lorrax cusolverMp] … comm path:` |
| **Parallel HDF5** | `cray-hdf5-parallel/1.14.3.7` over `cray-mpich/9.0.1` | phdf5 over Intel MPI | none: one transport | GATE 1, GATE 7 |
| **OpenMP runtime** | `libgomp` | `libiomp5` | `libgomp`, `libiomp5`, `libomp` | GATE 6 |
| **Runtime** | bare-host CUDA 13 (`lorrax_A`); Shifter stages for container sites | apptainer | Frontier bare-host ROCm | — |

### 3c. Which FFT engine the host library binds

One source, `cpp/fftw/fft_flat_k_ffi.cc`, serves every host FFT through the
FFTW3 advanced interface (`fftw_plan_many_dft`). No FFTW symbol binds at link
time. Resolved at first use:
1. **Already loaded:** `resolve_sym` (`RTLD_DEFAULT`, then `RTLD_NEXT`; hits
   MKL's FFTW3 export automatically on MKL sites).
2. **Candidate ladder** (`dlopen(RTLD_GLOBAL)`, first hit wins):
   `$LORRAX_FFTW3_SO` → compile-time `LORRAX_FFTW3_SO_HINT` → `libfftw3.so.3` →
   `libfftw3.so.mpi31.3` → `libmkl_rt.so` → `libfftw3.so`.
3. **Refusal:** returns `mklfft: no FFTW3 engine in this process`, naming every
   candidate tried. `require_kconv` catches this at startup via
   `_probe_host_engines` (`GATE plan-engine`).

**Hazard.** CUDA images ship `libcufftw.so`, which exports the same three
symbols; GATE 8 (`gate_one_fftw.sh`) checks engine identity. Engine swaps hold
value parity at relative 1e-12, never bit-exactness.

---

## 4. The cuSOLVERMp version picks the communication path

cuSOLVERMp moved its grid communicator from CAL (≤ 0.6.x) to NCCL (≥ 0.7.0).
Context creation reads `cusolverMpGetVersion` (`cusolvermp/context.cc`) and
rank 0 prints `[lorrax cusolverMp] library X.Y.Z, NCCL …, comm path: NCCL|CAL`.

| cuSOLVERMp | ships `cal.h` / `libcal` | comm path | build flag |
|---|---|---|---|
| ≤ 0.6.x | yes | CAL | `-DLORRAX_FFI_HAVE_CAL=ON` (CMake default) |
| ≥ 0.7.0 | no | NCCL | `-DLORRAX_FFI_HAVE_CAL=OFF` |

* **Every version exports SONAME `libcusolverMp.so.0`.** Closure enforcement
  ensures exactly one mapped copy matching the build record.
* **Minimum supported release is cuSOLVERMp ≥ 0.9.1 on every grid** (enforced
  at context creation via `GATE cusolvermp_2d_grid_version` and ABI ≥ 13; fixes
  0.4.2–0.9.0 large-problem eigenvector bugs).
* **Matching pair & NCCL:** pin cuSOLVERMp ≥ 0.9.1, cuBLASMp ≥ 0.10.0, and
  NCCL ≥ 2.29.2.
* **Persistent high-water-mark workspace reuse:** `LorraxCusolverMpCtx`
  (`cusolvermp/ctx.h`, `context.cc`) caches a persistent device/host workspace
  capped at 2 GiB per context across solves (releasable via
  `lrx_cusolvermp_release_workspace`), falling back automatically to XLA's
  `ScratchAllocator` above 2 GiB (releasing the pinned buffer first).
* **Container stages:** `build.sh` requires `LORRAX_NVHPC_ROOT` or
  `LORRAX_NVHPC_SUBPATH` (`config/perlmutter/site_config.sh`, default
  `0.9.1_cuda12.9/math_libs/12.9/lib64`).

---

## 5. Parallel HDF5: the FFI side

[`slab_io.md`](slab_io.md) owns the SlabIO subsystem; this section holds the
FFI facts.

* **One transport, no router.** `file_io.slab_io` refuses at open if the native
  phdf5 path is unavailable ([availability](slab_io.md#availability)).
* **One C++ source, all three legs.** `phdf5/` compiles into `CUDA`, `ROCM`,
  and `cpu`. On GPU legs (`phdf5/read_ffi.cc`), staged reads synchronize with
  the XLA compute stream via non-blocking `stream_wait_event`, recycle pinned
  host buffers on a background `PinnedBufSettler` thread rather than blocking
  `event_synchronize`, and call `stream_synchronize(ctx->stream)` in
  `phdf5/context.cc` before releasing staging buffers or tearing down a
  context. On the host leg device staging collapses to direct host buffers.
  Every PHDF5 FFI call registers `has_side_effect=True` (Rule 9D, preventing
  XLA DCE/reordering across posted-control barriers). Posted controls
  (`lrx_phdf5_post_control` keyed by buffer address, ABI ≥ 7/8) carry per-call
  offsets/counts without extra XLA control operands. Writable opens (`w`, `a`)
  enable collective metadata
  (`coll_metadata = true`) to avoid MDS storms; read-only opens (`r`) keep
  metadata independent so Cray MPICH ROMIO does not stall. Lustre striping is
  applied via `MPI_Info` / native `ioctl`.
* **Disjoint leg entry points.** Host and ROCm C entry points carry `_host` /
  `_rocm` suffixes and localise internals because `PhdfCtx` has distinct GPU vs
  host struct layouts (GATE 9 / GATE 10).
* **`ffi.io.open_file(path, *, mesh, mode)`** picks the leg from `mesh` and
  records it per handle so `close_file` closes via the opening library. `mode`
  must be in `{w, a, r}`, `mesh` must have axes `('x', 'y')` with
  `p·q == jax.process_count()`. Re-opening an open path is allowed only when
  both opens are read-only on the same platform and mesh (shared context).

---

## 6. phdf5 defaults

The struct initialisers in `phdf5/ctx.h` are overridden by `open_ctx_impl` in
`phdf5/context.cc` on every file open:

| Field | Effective default | Override | Role |
|---|---|---|---|
| `use_collective_read` | `true` | none (hardwired; band-block `read_slabs` uses independent DXPL when requested) | collective MPI-IO reads |
| `use_collective_write` | `true` | none (use `lorrax_phdf5_write_independent` for independent writes) | collective MPI-IO writes |
| `coll_metadata` | `mode != "r"` (`true` for `w`/`a`, `false` for `r`) | none | avoids MDS storms on write and Cray MPICH ROMIO stalls on read-only opens |
| `align_threshold`, `align_length` | 4 MiB (header default: 1 MiB) | none | HDF5 dataset alignment |
| `timing_enabled` | `false` | `LORRAX_DEBUG_PRINT=1` | per-call phdf5 timing counters |
| Lustre `striping_factor` / `striping_unit` | `clamp(P, 4, 128)` / `1→4 MiB` ramp | `LORRAX_PHDF5_STRIPE_COUNT`, `LORRAX_PHDF5_STRIPE_SIZE_FS` | Lustre stripe + ROMIO aggregator hints ([`slab_io.md`](slab_io.md#tuning)) |

**Boolean grammar (`env_flag` in `phdf5/ctx.h`).** Unset or empty → default;
otherwise trimmed/lowercased and true only for `1`, `true`, `yes`, `on` (tested
against `runtime.env_flags.env_bool` by `tools/lint/test_env_grammar.py`).

---

## 7. Failure modes, and how to tell them apart

### 7a. The PMI-flavour mismatch gives wrong answers

Launching Cray MPICH with the wrong PMI (`--mpi=pmi2` instead of `cray_shasta`)
gives every rank a singleton `MPI_COMM_WORLD` (`MPI_Comm_size == 1` while
`jax.process_count() == P`), which silently corrupts overlapping collective
writes at rc = 0.

**The guard** (`file_io/_slab_io_ffi._assert_mpi_world` / `_mpi_world_verdict`)
probes `MPI_Comm_size(MPI_COMM_WORLD)` once per tier at first collective open:
* A mismatch (`mpi_size != jax.process_count()`) **always refuses identically on
  every rank** with no env downgrade. Fix the launcher (`srun --mpi=cray_shasta`).
* If MPI world size cannot be probed (`mpi_size is None`), it emits a warning
  (`slabio_mpi_world_unprobed`).

### 7b. The ROMIO collective-buffer OOM

Cray MPICH collective writes can exhaust memory at large per-rank aggregates
(`Out of memory in .../ad_cray/ad_cray_write_coll.c … "HDF5: infinite loop closing library"`).
The same symptom appears under a PMI mismatch (§7a): always verify
`MPI_Comm_size == jax.process_count()` first, then use the SlabIO streaming /
independent-tier guidance in [`slab_io.md`](slab_io.md).

### 7c. SONAME aliases that look like two MPIs

In Shifter containers, `stage/phdf5_stage_cray.sh` symlinks
`libmpi_gnu_{91,110,123}.so.12` to `/opt/udiImage/modules/mpich/libmpi.so.12`
(`SHIM_TARGET`). Check closure on a compute node inside the container, where
`gate_one_mpi.sh` (GATE 1) and `lxkit.native_provider` deduplicate by `realpath`.

### 7d. Bounds-check asymmetry hangs with no traceback

Bounds are tested once on the replicated logical slab `offset + valid_shape` so
every rank reaches the same verdict. Never skip a collective on one rank after a
local error: record it, participate in teardown, then raise
([`decisions.md`](decisions.md), 2026-08-04).

---

## 8. Hard invariants

1. **Registered FFI target names and C++ handler symbols do not change.** A
   changed operand contract adds a new target; refactors never rename a target.
2. **Env knob spellings do not change.** Add an alias instead.
3. **Library names are `liblorrax_ffi.so`, `liblorrax_ffi_rocm.so`, and
   `liblorrax_ffi_host.so`.** Any change updates every consumer in one commit.
4. **No two legs share a LORRAX-owned dynamic symbol** (GATE 9, GATE 10).
5. **Stage and build scripts refuse unstated environment facts rather than
   guessing** (missing `HDF5_DIR`, `MPICH_DIR`, cuSOLVERMp stage, CAL flag, or
   `LORRAX_MPI_*`).
6. **Any change to a required handler signature or behavioral contract bumps
   `src/ffi/cpp/common/lorrax_ffi_abi.h`** (`LORRAX_FFI_ABI_VERSION`, currently
   **15**) together with its mirrors in `src/ffi/common/ffi_loader.py` and
   `services/distrib_la/src/distrib_la/loader.py`, so stale bundles refuse at
   `dlopen`.

---

## 9. The Local Fourier plan's device legs {#local-fourier-plan-localfourierplan}

`common.fourier_plan.LocalFourierPlan` computes `y = R_out·F·E_in·x` over 1–3
local axes; its API, supports, Bloch phases, and `GEMM_CROSSOVER` rules live on
[`../dev/fourier_plan.md`](../dev/fourier_plan.md). This section owns its two
device legs: `cpp/cufft/fourier_plan_cuda_ffi.cc` + `fourier_plan.cu` (CUDA)
and `cpp/hipfft/fourier_plan_rocm_ffi.cc` (ROCm), sharing
`cpp/common/fourier_plan_common.h`.

* **Lowering & legs.** A plan with a GEMM stage, separable Bloch phases
  (`pre_kvecs`/`post_kvecs`), or a device policy with `native_fft=True` (MI250X)
  dispatches via `jax.lax.platform_dependent` across the legs present in the
  process (`ffi.fft.FOURIER_PLAN_TARGETS`: `lorrax_fourier_plan_mathdx` on CUDA,
  `lorrax_fourier_plan_rocm` on ROCm; XLA ops elsewhere). On A100, FFT-only
  plans stay on the XLA leg (remap + cuFFT is 1.20–1.33× slower than XLA's
  take-embed + cuFFT). Legacy `lorrax_fourier_plan` (without mathdx pair attrs)
  stays in the CUDA library for older trees.
* **CUDA leg (`lorrax_fourier_plan_mathdx`).** cuBLAS ZGEMMs (stride-0 matrix,
  no transposes), the fused cuBLASDx pair below, one cuFFT Z2Z plan per
  contiguous FFT run, nvcc remap kernels, and optional fused separable Bloch
  phases (`pre_kvecs`/`post_kvecs`). Caches per `(device, attributes, batch)`:
  device Fourier matrices, remap tables, and cuFFT plans without work areas;
  work areas and ping-pong intermediates come from XLA's `ScratchAllocator`
  with RAII stream/workspace guards and `stream_wait_event` ordering on
  staging buffers.
* **ROCm leg (`lorrax_fourier_plan_rocm`).** Step-for-step port over mapped
  rocBLAS + hipFFT + hipRTC remap + optional Bloch phases (no fused pair; GEMM
  pairs run as two rocBLAS calls; `pre_kvecs` is applied on input when the plan
  starts with a GEMM stage; `stream_synchronize(stream)` guards owned/staging
  teardown). Each ping-pong bank is sized by its largest
  intermediate. `lrx_fourier_plan_workspace_bytes` (bound from `_rocm`) queries
  the exact arena (two aligned intermediate banks + shared hipFFT/rocBLAS work
  region), which is returned as an explicit trailing `uint8` FFI result (since
  ABI 14; current tree ABI 15) so XLA buffer assignment prices it directly. A
  missing or failed query refuses (`GATE fourier-plan-workspace`).
* **Fused cuBLASDx pair (CUDA) & background prewarm.** When the two trailing
  axes are back-to-back GEMM axes and `16·(N1'K1 + N2'K2 + K1K2 + N1'K2 + N1'N2')`
  fits opt-in shared memory, one NVRTC cuBLASDx kernel per plane executes both
  on DMMA without writing the intermediate to HBM (8–13 s cold; disk-cached
  under `cubin_dir`). `LocalFourierPlan` and `gw.gw_jax` WFN open enqueue
  `ffi.fft.prewarm_fourier_pair` → `lrx_fourier_plan_prewarm_pair` as an urgent
  task on `rtc::PrewarmPool` so compilation overlaps setup.
* **CUTLASS under NVRTC.** `PAIR_MATHDX_WHEELS = ("25.6.0",)` validates the
  CCCL/CUTLASS include-guard workaround (`_CUDA_STD___TUPLE_STRUCTURED_BINDINGS_H`);
  on any other wheel `ffi.fft.pair_build_attrs` announces `fused pair off` and
  runs GEMM pairs via cuBLAS without refusing.
* **Refusals, accuracy, determinism.** `GATE fourier-plan-int32` (cuFFT/cuBLAS
  size ≥ $2^{31}$), `GATE mathdx-headers` (missing `cublasdx.hpp` when building
  a pair). Relative 1e-12 vs `np.fft` (`tests/gates/test_fourier_plan_xla_gate.py`);
  bitwise deterministic at fixed device and toolkit.
* **`in_gather=(plane_from_col, n_col)`** routes to mode 10
  ([k-convolution mode 10](kconv.md#mode-10)) on CUDA/ROCm or static-run XLA.
