# `src/ffi/` — the XLA FFI bridge

LORRAX's native kernels and vendor handlers, built into **three platform legs**
(`lxkit.LEGS`) from the one C++ tree `src/ffi/cpp/`:

| leg key | library | pin env | stack |
|---|---|---|---|
| `CUDA` | `liblorrax_ffi.so` | `LORRAX_FFI_SO` | complete NVIDIA stack: cuFFTDx/cuBLASDx (NVRTC), `active_gemm`/`active_subspace` (DMMA NVRTC), `lg_project` (NVRTC), cuBLAS, cuFFT, cuSOLVERMp/cuBLASMp/NCCL, `phdf5` |
| `ROCM` | `liblorrax_ffi_rocm.so` | `LORRAX_FFI_ROCM_SO` | AMD stack: `kdft` $O(N\log N)$ k-conv (hipRTC), `active_gemm` (MFMA hipRTC), `active_subspace` (`devsize` hipRTC), `lg_project` (hipRTC), `fourier_plan_rocm` (rocBLAS+hipFFT), rocSOLVER, ELPA, `phdf5` |
| `cpu` | `liblorrax_ffi_host.so` | `LORRAX_FFI_HOST_SO` | CUDA-free host leg: FFTW3-ABI flat-k FFT, CBLAS batched GEMM, `lg_project` (OpenMP), ScaLAPACK, `phdf5` |

## Available kernels / entry points — reuse instead of re-implementing

Physics code imports FFTs/k-convolutions from `common.fft_helpers` (never raw
`jnp.fft.*` in a stage kernel) and distributed/active dense LA from `distrib_la`:

| need | Python entry point | CUDA / ROCm / CPU engine | owner doc |
|---|---|---|---|
| k-axis FFT / convolution (modes 0–11, BSE outer, plane gather) | `common.fft_helpers` (re-exports `ffi.fft.make_*`) | mathdx (NVRTC) / `kdft` (hipRTC) / FFTW3-ABI host (`plan`) or XLA | [`kconv.md`](../../docs/architecture/kconv.md#modes) |
| Startup k-conv & Fourier-plan check + prewarm | `ffi.fft.require_kconv`, `require_fourier_plan`, `stage_nvrtc_headers`, `prewarm_{gw_kgrid,plane_fft,fourier_pair}` | ctypes probe + ready stamp + `rtc::PrewarmPool` / hipRTC stamp / host probe | [`kconv.md`](../../docs/architecture/kconv.md#router) |
| Local separable DFT with supports, Bloch phases, or cylinder `in_gather` | `common.fourier_plan.LocalFourierPlan` | `fourier_plan_mathdx` (cuBLAS/cuBLASDx/cuFFT) / `fourier_plan_rocm` / XLA | [`fourier_plan.md`](../../docs/dev/fourier_plan.md) |
| Real-space 3-D box FFT inside `shard_map` | `common.fft_helpers.local_{i,}fftn3`, `make_sharded_{i,}fftn_3d` | XLA `fft` (cuFFT / hipFFT / XLA:CPU) | [`ffi_layout.md`](../../docs/architecture/ffi_layout.md#kernel-operations) |
| Shard-local little-group Reynolds projection | `ffi.lg_project.lg_project_local`, `is_lg_project_available` | `lorrax_lg_project` (NVRTC / hipRTC / OpenMP host) | [`ffi_layout.md`](../../docs/architecture/ffi_layout.md#kernel-catalog) |
| Parallel HDF5 sharded slab/union I/O | `file_io.slab_io` over `ffi.io` (`open_file`, `ffi_{read,read_multi,read_kchunk_union,write}_call`) | `phdf5_*` (MPI-IO; async `PinnedBufSettler` on GPU legs) | [`ffi_layout.md`](../../docs/architecture/ffi_layout.md#5-parallel-hdf5-the-ffi-side) |
| Host band-projection right GEMM | `ffi.gemm.gemm_batch` (`LORRAX_BANDS_GEMM_FFI`, CPU-only) | `lorrax_mklblas_gemm_batch` (CBLAS); XLA cuBLAS/rocBLAS on GPU | [`ffi_gate_contract.md`](../../docs/dev/ffi_gate_contract.md) |
| Active-range GEMM, active subspace, local/distributed eigh & LU | `services/distrib_la` (`panel_matmul`, `plan`, `plan_subspace`, `eigh_local`, `solve_local`) | `active_gemm_device`, `active_devsize`, cuSOLVERMp / ELPA / rocSOLVER / ScaLAPACK | [`ffi_layout.md`](../../docs/architecture/ffi_layout.md#dense-linear-algebra-targets) |

## Layout & contracts

- **Python modules:** `fft.py` (k-convolution router, ROCm `kdft` rules, readiness stamps, non-blocking `stage_nvrtc_headers()`, CUDA `PrewarmPool` hooks, `LocalFourierPlan` FFI glue), `lg_project.py` (little-group projector + `xla_reference()`), `io.py` (parallel HDF5 lifecycle & posted-control FFI), `gemm.py` (host CBLAS batched GEMM dial), `gate.py` (`lxkit.gate` bound to `ffi_loader.probe_target`), `common/families.py` (`FAMILIES` single per-leg state table), and `common/ffi_loader.py` (locate, attest, register targets).
- **Closure & ABI (`lxkit.native_provider`):** Every leg enforces its recorded dependency closure (`<leg>.closure.json` or schema-2 `lorrax_ffi_bundle.json`, `GATE native-closure`), inspects mapped SONAMEs in memory via `dl_iterate_phdr()` (zero disk EOF faults), caches ≥ 1 MiB SHA-256 digests in `/tmp/lorrax-<uid>/native_sha256_v1.json` (`0o700`, `flock`-locked, 4-thread prefetch), and enforces **`LORRAX_FFI_ABI_VERSION = 15`** (`cpp/common/lorrax_ffi_abi.h` mirrored in `ffi_loader.py` and `distrib_la/loader.py`).
- **XLA is the reference path** ([decisions](../../docs/architecture/decisions.md#xla-reference)): every native route stays only while ≥ 2× faster on a production stage or decisive on memory, and is gated against the same-device XLA path (`ffi.fft.xla_reference()`, `ffi.lg_project.xla_reference()`).
- **Find a kernel:** [kernel operations](../../docs/architecture/ffi_layout.md#kernel-operations) and [kernel catalog](../../docs/architecture/ffi_layout.md#kernel-catalog).
- **Build, verify, seal, dependencies:** [`docs/installation/ffi-build.md`](../../docs/installation/ffi-build.md).
- **Add a target:** k-convolution mode → [Adding a mode](../../docs/architecture/kconv.md#adding-a-mode); linear-algebra backend → [`docs/services/distrib_la/backends.md`](../../docs/services/distrib_la/backends.md#adding-a-backend); env-gated rank-local handler → [`docs/dev/ffi_gate_contract.md`](../../docs/dev/ffi_gate_contract.md#adding-a-dial). Any required handler signature or behavioral contract change bumps `cpp/common/lorrax_ffi_abi.h` ([ABI rule](../../docs/installation/ffi-build.md#abi)).
