# The FFI layer

LORRAX reaches vendor libraries through one C++ tree (`src/ffi/cpp/`) built into
**three platform legs** (`CUDA`, `ROCM`, `cpu`), gated against XLA on the same
device ([decisions](decisions.md#xla-reference)). Related:
[k-convolution](kconv.md), [ROCm leg](rocm_leg.md),
[Building the FFI libraries](../installation/ffi-build.md),
[SlabIO](slab_io.md), [env vars](../reference/env_vars.md).

## Kernel operations {#kernel-operations}

| Operation | CUDA leg | ROCm leg | CPU leg | Plain XLA | Python entry point |
|---|---|---|---|---|---|
| $\chi_0 = G \star G$ (Mode 11) | mathdx `m11f`/`m11q`/`chi_vertex`, `LRX_REAL_ACC` | `kdft` Mode 11 (`single`/`split`/`split3`, 2-D $\le 24$) | XLA unfold + host flat-k FFT | XLA unfold + FFT | `common.fft_helpers.make_kconv_chi_{unfold,vertex}` |
| $\Sigma = G \star W$ (Modes 7, 2) | mathdx `_unfold_{kf,xblock}` (+ Mode 9→7 `w_tables`, multi-bracket) | `kdft` Mode 7 single-arm, else XLA + Mode 2 | XLA unfold + `mklfft_gw_conv` | XLA unfold + FFT | `common.fft_helpers.make_kconv_klead[_unfold]` |
| Four-current $\Sigma$ (Mode 8) | mathdx `_lorentz_wparent` | XLA unfold + `kdft` Mode 3 | XLA unfold + host FFT | XLA unfold + FFT | `common.fft_helpers.make_kconv_lorentz_unfold` |
| W/V wedge → R (Mode 9) | mathdx `kfft_klead_unfold` | `kdft` Mode 9 (`single`/`split`/`split3`) | XLA unfold + host FFT | XLA unfold + FFT | `common.fft_helpers.make_kfft_klead_unfold` |
| k-axis FFT (Modes 3, 5) | mathdx Modes 3 & 5 | `kdft` Modes 3 & 5 (axis $\le 128, N_k \le 10240$) | `mklfft_flat_k` (FFTW3 ABI) | DFT GEMM / `jnp.fft` | `common.fft_helpers.make_[local_]kfft_{klead,kminor}` |
| $\zeta$-fit `C_q` & Route-G (Modes 0, 1, 6, 10) | mathdx (incl. `m1reg`, `close_conj`/`q_sel`, Mode 10 GT+CT $\le 40$) | `kdft` (plain Modes 1/6; coprime Mode 10 $\le 40$ excl. 32) | XLA + host FFT | XLA | `make_fused_conv_{kpair,kparent,kplane}`, `make_plane_fft_gather` |
| Little-group projection | `lorrax_lg_project` (NVRTC) | `lorrax_lg_project` (hipRTC) | `lorrax_lg_project` (OpenMP) | `ffi.lg_project.xla_reference` | `ffi.lg_project.lg_project_local` |
| BSE outer / ring (Mode 2+outer, 4) | mathdx DMMA + `WarpFft3D` + f64 `W_R`; Mode 4 | `kdft` outer (8×8 box) + Mode 4 | `mklfft_kconv_{klead,kminor}` | XLA | `make_local_kconv_klead_outer[_decode]`, `make_kconv_kminor` |
| Sphere↔box 3-D FFT & `LocalFourierPlan` | XLA cuFFT; `fourier_plan_mathdx` (cuBLASDx) | XLA hipFFT; `fourier_plan_rocm` (`u8` arena) | XLA:CPU | XLA | `local_{i,}fftn3`, `common.fourier_plan.LocalFourierPlan` |
| Active-range GEMM & band proj. | `panel_matmul` + `active_gemm_device` (DMMA); XLA dots | `panel_matmul` + `active_gemm_device` (MFMA); XLA dots | SUMMA + JAX panels; `mklblas_gemm_batch` | XLA | `distrib_la.panel_matmul`, `common.contract_bands` |
| Dense LA (`eigh`, LU, Cholesky, subspace) | cuSOLVER / cuSOLVERMp + `active_devsize` (NVRTC) | `rocsolver` + ELPA 1-stage + `native2d` + `active_devsize` (hipRTC) | LAPACK + ScaLAPACK + `CpuSubspacePlan` | `jnp.linalg.*` / `native2d` | `distrib_la.{plan,plan_subspace,eigh_local,solve_local}` |
| Parallel HDF5 slab/union I/O | `phdf5_*` (async `PinnedBufSettler`) | `phdf5_*` (HIP staging) | `phdf5_*` (direct host) | none (refuses) | `file_io.slab_io` ← `ffi.io` |

## Kernel catalog {#kernel-catalog}

Lookup: `ffi_loader._{CUDA,ROCM_OWN,HOST}_TARGET_SYMBOLS` or
`distrib_la.loader._{CUDA,ROCM,HOST}_TARGET_SYMBOLS` maps target names to C++
symbols (`XLA_FFI_DEFINE_HANDLER_SYMBOL` / `LRX_PHDF_HANDLER`).

| Family (`src/ffi/cpp/`) | Legs | Registered targets (`lorrax_…`) |
|---|---|---|
| `cufft/kconv_mathdx_cuda_ffi.cc`, `kbox_stage.cuh`, `kconv_outer_cuda_ffi.cc` | CUDA (NVRTC) | `mathdx_kconv_{pair,parent,plane,klead,klead_unfold_{kf,xblock},klead_lorentz_wparent,chi_{unfold,unfold_q,vertex},kminor,klead_outer[_decode]}`, `mathdx_kfft_{klead,klead_unfold,kminor}`, `mathdx_plane_fft_gather` |
| `kdft/` (`kdft_*`, `kbox_*`, `plane_gather_*`, `kconv_outer_*`) | ROCM (hipRTC) | `kdft_kconv_{klead,kminor,parent,plane,klead_unfold,chi_{unfold,vertex},klead_outer[_decode]}`, `kdft_kfft_{klead,klead_unfold,kminor}`, `kdft_plane_fft_gather` |
| `lg_project/` | CUDA, ROCM, host | `lg_project` |
| `cufft/fourier_plan_*`, `hipfft/fourier_plan_rocm_ffi.cc` | CUDA, ROCM | `fourier_plan_mathdx` (legacy `fourier_plan`), `fourier_plan_rocm` |
| `fftw/fft_flat_k_ffi.cc`, `cblas/gemm_batch_ffi.cc` | host | `mklfft_{flat_k,gw_conv,kconv_{klead,kminor}}`, `mklblas_gemm_batch` |
| `active_gemm/`, `cublas/local_active_gemm_ffi.cc`, `active_subspace/` | CUDA, ROCM | `active_gemm_device[_out]`, `cublas_local_[prepared_]active_range_gemm[_out]`, `active_subspace_{store,project,reconstruct,gram,ortho,subtract,subtract_gram}` (+ `distributed_ortho` CUDA-only) |
| `phdf5/` | all 3 legs | `phdf5_{read,read_multi,read_kchunk_union,write,write_independent}` |
| `common/rtc_build.{h,cc}` | CUDA, ROCM | Shared RTC compiler + `rtc::PrewarmPool` ([compilation §2](compilation.md#2-native-kernels-and-nvrtc-images)) |

Measurement notes stay in Python comment blocks above each factory (never inside
RTC C++ text, which hashes into the cubin key).

### Dense linear algebra targets {#dense-linear-algebra-targets}

Owned and automatically routed via `distrib_la.decide_route`
([`distrib_la`](../services/distrib_la.md), [size route](../services/distrib_la.md#size-route)):

| Target (`lorrax_…`) | C++ owner (`src/ffi/cpp/`) | Leg & role |
|---|---|---|
| `cusolvermp_[batched_]eigh`, `cusolvermp_batched_{potrf,potrs}`, `cusolvermp_batched_solve_lu_{factors,rm}` | `cusolvermp/` | CUDA distributed `eigh` (async `infos`), Cholesky, donated RM LU (`mb <= 1020`, 2 GiB persistent workspace + `ScratchAllocator`) |
| `elpa_[batched_]eigh` | `elpa/eigh_ffi.cc` | ROCm distributed 1-stage ELPA `eigh` (XLA-owned `u8` workspace pool) |
| `rocsolver_{batched_eigh,lu_solve,tri_solve}` | `rocsolver/` | ROCm local batched `eigh` & $>2^{31}$ B LU/TRSM (ABI 14/15 `u8` arenas; [ROCm leg](rocm_leg.md#batched-eigh)) |
| `scalapack_eigh`, `scalapack_batched_solve_lu_factors` | `scalapack/` | Host CPU distributed `eigh` & LU (`MKL` 4-thread cap) |

**ctypes C entry points** (suffixed `_host`/`_rocm` via `common/c_abi.h` where
shared): `lrx_{create,destroy}_cusolvermp_context`, `lrx_cusolvermp_release_workspace`,
`lrx_mesh_{context_create,context_destroy,init_mpi}`, `lrx_ctx_{bind,unbind}`,
`lrx_phdf5_*`, workspace queries (`lrx_{eigh,lu}_workspace_bytes*`, `lrx_lu_getrs_room`,
`lrx_rocsolver_{eigh,lu}_workspace_bytes`, `lrx_kminor_workspace_bytes`,
`lrx_fourier_plan_workspace_bytes`), RTC prewarm/probe hooks
(`lrx_kconv_{probe_toolchain,prewarm_*}`, `lrx_fourier_plan_prewarm_pair`,
`lrx_kbox_rspace_prebuild`), and per-leg ABI stamps
`lorrax_ffi_{cuda,rocm,host}_{abi_version,build_config}`.

## Layers, platform legs, and C++ tree {#platform-legs}

Five strict layers (none silently substitutes): (1) Consumer (`src/gw/`, `bse/`,
`file_io/`) → (2) Service facade (`src/ffi/{io,fft,gemm,lg_project}.py`,
`services/distrib_la/`) → (3) Gate (`lxkit.gate`, `distrib_la.resolve`,
`ffi.fft.require_kconv`) → (4) Loader & closure (`ffi_loader.py`,
`distrib_la.loader` over `lxkit.native_provider`, `threading.RLock()` guarded) →
(5) C++ handler (`src/ffi/cpp/<vendor>/`). `lxkit.LEGS` is the single leg table:

| Key | Vendor | Library (`-DLORRAX_FFI_PLATFORM=`) | Env pin | Suffix | Stack |
|---|---|---|---|---|---|
| `cpu` | `cpu` | `liblorrax_ffi_host.so` (`host`) | `LORRAX_FFI_HOST_SO` | `_host` | CUDA-free; FFTW3 via `dlopen`, CBLAS, ScaLAPACK, `lg_project`, `phdf5` |
| `CUDA` | `cuda` | `liblorrax_ffi.so` (`cuda`) | `LORRAX_FFI_SO` | none | nvcc (`sm_80..120`), NVRTC/mathdx, cuBLAS/cuFFT/cuSOLVERMp/NCCL, `phdf5` |
| `ROCM` | `rocm` | `liblorrax_ffi_rocm.so` (`rocm`) | `LORRAX_FFI_ROCM_SO` | `_rocm` | `hip::host` + `phdf5`/MPI; hipRTC/rocBLAS/rocSOLVER/hipFFT via `dlsym`; ELPA |

Accelerator leg opens before host leg. **`lxkit.native_provider`** enforces
schema-2 dependency closures (`<leg>.closure.json` or `lorrax_ffi_bundle.json`)
using `/tmp/lorrax-<uid>/native_sha256_v1.json` (`0o700`, `flock`, 4-thread
prefetch), lock-free ELF64 program-header (`PT_LOAD`/`PT_DYNAMIC` unbuffered front-page read)
`DT_SONAME` inspection (zero disk EOF faults and zero glibc `_dl_load_write_lock`
↔ GIL AB-BA deadlock), single mapped MPI runtime, `dladdr` origin check, and
`LORRAX_FFI_ABI_VERSION == 15` (`GATE native-closure`). `DT_RUNPATH` is `$ORIGIN`
alone; `exports_{cuda,rocm,host}.map` localise internals so two legs coexist
under `RTLD_GLOBAL` with zero symbol collisions (`common/leg.h`: `LRX_LEG_BLOCK_LDS`
64 KiB ROCm / 48 KiB CUDA).

### Dependency matrix {#3a-the-dependency-matrix}

| Routine | Perlmutter | Frontera | Alternatives / Checks |
|---|---|---|---|
| Host flat-k FFT | `dlsym` → cray-fftw | MKL FFTW3 (resident) | [Host FFTW3 binding](#3c-which-fft-engine-the-host-library-binds); GATE 5, GATE 8 |
| Host band-block GEMM | LibSci CBLAS (mutex plain loop) | MKL `cblas_?gemm_batch` | Any CBLAS; GATE 2 |
| Distributed dense solvers | cuSOLVERMp (GPU), LibSci ScaLAPACK (CPU) | MKL ScaLAPACK | ELPA (Frontier ROCm) |
| Transport & PHDF5 | NCCL + `cray-hdf5-parallel` / `cray-mpich` | Intel MPI + phdf5 | `MPI_Comm_size == P` guard; GATE 1, GATE 7 |
| OpenMP runtime | `libgomp` | `libiomp5` | `libgomp`/`libiomp5`/`libomp`; GATE 6 |

### Host FFTW3 binding {#3c-which-fft-engine-the-host-library-binds}

`fftw/fft_flat_k_ffi.cc` links no FFTW symbol. First use resolves
`fftw_plan_many_dft` via `RTLD_DEFAULT`/`RTLD_NEXT` (hitting resident MKL
automatically), then `dlopen(RTLD_GLOBAL)` along `$LORRAX_FFTW3_SO` →
`LORRAX_FFTW3_SO_HINT` → `libfftw3.so.3` → `libfftw3.so.mpi31.3` →
`libmkl_rt.so` → `libfftw3.so`, refusing if none matches (`GATE plan-engine`).
GATE 8 (`gate_one_fftw.sh`) prevents `libcufftw.so` shadowing.

### cuSOLVERMp communication path {#4-the-cusolvermp-version-picks-the-communication-path}

cuSOLVERMp ≤ 0.6.x uses CAL (`-DLORRAX_FFI_HAVE_CAL=ON`); ≥ 0.7.0 uses NCCL
(`-DLORRAX_FFI_HAVE_CAL=OFF`). LORRAX requires **cuSOLVERMp ≥ 0.9.1**
(`GATE cusolvermp_2d_grid_version`), **cuBLASMp ≥ 0.10.0**, and **NCCL ≥ 2.29.2**;
unified context and workspace details live in [`distrib_la`](../services/distrib_la.md#size-route).

### Parallel HDF5: the FFI side {#5-parallel-hdf5-the-ffi-side}

One source (`phdf5/`) compiles into all three legs (no router; refuses at open,
[SlabIO availability](slab_io.md#availability)). On GPU legs, staged reads use
non-blocking `stream_wait_event`, recycle pinned buffers via `PinnedBufSettler`,
and call `stream_synchronize(ctx->stream)` before teardown. Every PHDF5 call
declares `has_side_effect=True` (Rule 9D) and passes offsets/counts via posted
controls (`lrx_phdf5_post_control`). Effective defaults (`open_ctx_impl`):
`use_collective_{read,write}=true`, `coll_metadata=(mode != "r")` (avoids MDS
storms on write and Cray ROMIO stalls on read), 4 MiB alignment, Lustre striping
`clamp(P, 4, 128)` / `1→4 MiB` ([SlabIO tuning](slab_io.md#tuning)).

**Native PHDF5 failure modes:**
- **PMI mismatch:** launching Cray MPICH with `--mpi=pmi2` instead of
  `cray_shasta` gives every rank `MPI_Comm_size == 1`, corrupting writes at
  `rc = 0`. `_assert_mpi_world` probes `MPI_Comm_size == P` at first collective
  open and refuses identically on all ranks (no env downgrade).
- **ROMIO OOM / SONAME aliases / bounds asymmetry:** check PMI world size before
  diagnosing Cray `ad_cray_write_coll.c` OOM; Shifter MPI symlinks deduplicate
  by `realpath` (`gate_one_mpi.sh`); bounds validate once on replicated logical
  slabs so no rank skips a collective after a local error ([decisions](decisions.md)).

## Local Fourier Plan (`LocalFourierPlan`) {#local-fourier-plan-localfourierplan}

`common.fourier_plan.LocalFourierPlan(N, axes, sign, norm)` computes
`y = R_out · F_{sign,norm} · E_in · x` (`complex128`, 1–3 axes) with optional
`in_support`/`out_support`, `out_perm`, separable Bloch phases (`pre_kvecs`,
`post_kvecs`), or cylinder `in_gather=(plane_from_col, n_col)` (routing to
[Mode 10](kconv.md#mode-10)). Never call `jnp.fft.*` directly in stage kernels
(use `LocalFourierPlan` or `common.fft_helpers.local_{i,}fftn3`).

An axis runs as a GEMM (`A[j',j] = s·exp(sign·2πi (idx'[j']·idx[j] mod N)/N)`)
iff $N \in \texttt{sup}$ (or `sup12` for 1–2-D) and $n_{\rm in} n_{\rm out} \le \kappa N^2$:

| `device_kind` prefix (`GEMM_CROSSOVER`) | `sup` (3-D) | $\kappa$ | `sup12` (1–2-D) | `restrict_gemm` | `native_fft` |
|---|---|---:|---|---|---|
| `"NVIDIA A100"` (+ H100/H200/GH200/B200) | `16..64` | `0.54` | `32..64` | `True` | `False` (FFT-only stays XLA) |
| `"AMD Instinct MI250X"` (+ MI300A/MI300X) | `12..80` | `0.54` | `16..128` | `False` | `True` (`fourier_plan_rocm`) |
| Unknown / CPU | `∅` | — | `∅` | — | `False` (XLA leg) |

- **Shared schedule (`common/fourier_plan_common.h`):** for non-trailing
  contiguous FFT runs with `left > 1 && right > 1` (and `left * right <= 2^31 - 1`),
  `build_schedule` transposes `[f0..f1]` to trailing unit-stride slots via
  coalesced `RemapT2D` passes on both CUDA and ROCm (fusing per-run embed/restrict,
  or `remap_phase_sep`/`remap_phase` when Bloch phases are fused) so cuFFT/hipFFT
  runs as a single in-place unit-stride launch (`loops == 1`) with zero extra scratch.
- **CUDA (`lorrax_fourier_plan_mathdx`):** cuBLAS ZGEMMs, cuFFT, nvcc remap,
  optional fused NVRTC cuBLASDx trailing-axis pair (prewarmed via
  `rtc::PrewarmPool`; `PAIR_MATHDX_WHEELS = ("25.6.0",)` — unvalidated wheels
  announce `fused pair off` and use cuBLAS), and XLA `ScratchAllocator` staging.
- **ROCm (`lorrax_fourier_plan_rocm`):** mapped rocBLAS + hipFFT + hipRTC remap
  with its exact arena returned as an explicit trailing `uint8` FFI result
  queried by `lrx_fourier_plan_workspace_bytes` (`GATE fourier-plan-workspace`).
- **Refusals:** `GATE fourier-plan-contract`, `GATE fourier-plan-workspace`,
  `GATE fourier-plan-int32`, `GATE fourier-plan-rocm-mapped`,
  `GATE fourier-plan-rocm-symbols`, `GATE mathdx-headers`,
  `GATE plane-fft-dtype`; gated to `1e-12` vs XLA.

## Host CBLAS GEMM (`ffi.gemm`) & Gate contract {#adding-a-dial}

- **CPU batched GEMM (`ffi.gemm.gemm_batch` → `lorrax_mklblas_gemm_batch`):**
  rank-local host-only (`liblorrax_ffi_host.so`) handler computing
  `C[i] = A[i] @ B[i % BB]` (`f64`/`f32`/`c128`/`c64`, row-major NN,
  `BA % BB == 0`, LP64 $\le 2^{31}-1$, zero aliasing) exclusively for
  `common.contract_bands`'s legacy right GEMM on CPU (1.6–1.9× faster than
  XLA:CPU Eigen). Resolves `cblas_?gemm_batch` per precision via `dlsym`,
  falling back to a mutex-serialized `cblas_?gemm` loop on Cray LibSci;
  `LORRAX_MKLBLAS_THREADS` (`auto`|`off`|`1..4096`) sets full local MKL threads
  via `MklThreadScope` (unlike ScaLAPACK's 4-thread cap).
- **`Gate` API (`lxkit.gate.Gate` / `ffi.gate`):** strict two-valued resolver
  (`0/off/false/no` vs `1/on/true/yes`; unknown spelling logs locally and uses
  default) for rank-local env dials (communicator-holding solvers stay in
  `distrib_la.resolve`). **Tier 1** (`GATE.enabled()`) reads env only (safe
  before `jax.distributed.initialize`; used for kernel cache keys via
  `rank_id()` from launcher env). **Tier 2** (`require`/`resolve`/`enforce`)
  inspects `lxkit.mesh_ffi_platform(mesh)` (`cpu`/`CUDA`/`ROCM`, never raw
  `device.platform`) and `probe_target`. Sole active `Gate` dial:
  **`LORRAX_BANDS_GEMM_FFI`** (CPU-only, default `on`, `=0` debug opt-out to
  XLA einsum; GPU silently demotes to cuBLAS/rocBLAS). Startup also runs
  non-`Gate` checks `require_kconv` and `require_fourier_plan`.
- **Adding a dial:** declare `Gate` in the owning FFI module next to its
  `ffi_call`, export `<dial>_enabled()` into every consumer's kernel cache key,
  wire `enforce` into startup if required, and test grammar, refusals, and zero
  library load when off.

## Hard invariants {#8-hard-invariants}

1. **Registered FFI target names and C++ handler symbols never rename** (changed
   contract adds a new target).
2. **Env knob spellings never change** (add an alias instead).
3. **Library names stay `liblorrax_ffi{,_rocm,_host}.so`.**
4. **No two legs share a LORRAX dynamic symbol** (GATE 9 / GATE 10).
5. **Build/stage scripts refuse unstated env facts instead of guessing.**
6. **Any required handler signature/contract change bumps `LORRAX_FFI_ABI_VERSION`**
   (`cpp/common/lorrax_ffi_abi.h`, currently **15**) and its mirrors in
   `ffi_loader.py` and `distrib_la/loader.py`.
