# `src/ffi/` — the XLA FFI bridge

LORRAX's native kernels and vendor handlers, compiled from `src/ffi/cpp/` into
**three platform legs** (`lxkit.LEGS`, **ABI 15** via `lxkit.native_provider`):

- **`CUDA`** (`liblorrax_ffi.so`, `LORRAX_FFI_SO`): NVRTC mathdx/cuFFTDx, DMMA `active_gemm`/`active_devsize`, `lg_project`, cuSOLVERMp/NCCL, `phdf5`.
- **`ROCM`** (`liblorrax_ffi_rocm.so`, `LORRAX_FFI_ROCM_SO`): hipRTC `kdft`, MFMA `active_gemm`/`active_devsize`, `lg_project`, `fourier_plan_rocm`, rocSOLVER, ELPA, `phdf5`.
- **`cpu`** (`liblorrax_ffi_host.so`, `LORRAX_FFI_HOST_SO`): FFTW3-ABI flat-k FFT, CBLAS batched GEMM, OpenMP `lg_project`, ScaLAPACK, `phdf5`.

**Python surfaces:** `fft.py`, `lg_project.py`, `io.py`, `gemm.py`, `gate.py`,
`common/{families,ffi_loader}.py`. Physics code imports FFTs/k-convolutions via
`common.fft_helpers` / `LocalFourierPlan`, dense LA via `distrib_la`, and slab
I/O via `file_io.slab_io`.

**Owner docs:**
- Operations, catalog, `LocalFourierPlan`, PHDF5, gates & invariants: [`ffi_layout.md`](../../docs/architecture/ffi_layout.md)
- k-convolution router, Modes 0–11, unfold-on-load & adding a mode: [`kconv.md`](../../docs/architecture/kconv.md)
- Distributed & active dense LA, backends & adding a backend: [`distrib_la.md`](../../docs/services/distrib_la.md)
- ROCm internals & build/seal/ABI rules: [`rocm_leg.md`](../../docs/architecture/rocm_leg.md), [`ffi-build.md`](../../docs/installation/ffi-build.md)
