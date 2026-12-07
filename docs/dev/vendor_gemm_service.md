# The vendor-BLAS batched-GEMM handler (`ffi.gemm`)

Rank-local CPU batched-GEMM FFI handler backing **one** contraction: the large
right GEMM of `common.contract_bands.contract_bands_block_reshard`'s legacy
body ([band-projection primitive](staged_reshard_primitive.md)) on CPU meshes.
Nothing else routes through it (the stationary-operator face layout of
`contract_bands_block_reshard` uses XLA dots; general distributed GEMMs use
`distrib_la.matmul` / `gemm_plan` / `panel_matmul`).

## What lives here & when to reuse it

| Task | Function / symbol | Source file | Platform & sharding contract | Caveats |
|---|---|---|---|---|
| Rank-local batched CBLAS GEMM (`C[i] = A[i] @ B[i % BB]`) | `gemm_batch`, `GEMM_TARGET` (`lorrax_mklblas_gemm_batch`) | `src/ffi/gemm.py`, `src/ffi/cpp/cblas/gemm_batch_ffi.cc` | **CPU host only** (`liblorrax_ffi_host.so`); rank-local inside caller's `shard_map` (no communicator) | `f64`/`f32`/`c128`/`c64`, row-major NN, `BA % BB == 0`, LP64 extents $\le 2^{31}-1$; no buffer aliasing; do not adopt for new call sites without measurement |
| Dial query & startup/factory enforcement | `GATE`, `gemm_ffi_mode`, `gemm_ffi_enabled`, `require_gemm_ffi` | `src/ffi/gemm.py` (`ffi.gate.Gate`) | Safe before `jax.distributed.initialize`; GPU silently demotes to XLA/cuBLAS | Controlled by `LORRAX_BANDS_GEMM_FFI` (default `on`); `=0` is an announced, uncertified debug opt-out; `ffi.fft._probe_host_engines` self-tests a 1×1×1 multiply at startup (`GATE plan-engine`) |

## API

```python
from ffi.gemm import gemm_ffi_enabled, gemm_ffi_mode, require_gemm_ffi, gemm_batch

C = gemm_batch(A, B)   # A (BA, M, K), B (BB, K, N) -> C (BA, M, N), BA % BB == 0
```

Computes `C[i] = A[i] @ B[i % BB]` (row-major, `NoTrans`/`NoTrans`).

| property | contract |
|---|---|
| dtypes | `f64`, `f32`, `c128`, `c64` (operands must match); dispatched in C++ to `cblas_{d,s,z,c}gemm[_batch]` |
| platform | Host CPU only (`lorrax_mklblas_gemm_batch` is registered only in `ffi_loader`'s host table) |
| sharding | Rank-local (no communicator); invoked inside the caller's `shard_map` |
| aliasing | None (`(BA, M, N)` output cannot alias `(BA, M, K)` or `(BB, K, N)` operands) |
| extent bounds | `BA, M, N, K <= INT32_MAX` (LP64 `blas_int` guard refuses overflow explicitly in C++); zero `BA`/`M`/`N` returns immediately |

Cycling `B` with period `BB` lets one handler serve both plain per-$k$ batches
(`BA == BB == nk`) and extra-stacked batches (`BA == E * nk` against $k$-only
$\psi$, stack axis outermost).

## The dial (`LORRAX_BANDS_GEMM_FFI`)

- **Default `on`** (modes `on`/`off`; [gate contract](ffi_gate_contract.md)).
- On a CPU mesh, a missing/unloadable handler refuses at startup
  (`Gate.enforce` in `runtime.initialize_communicator_stack`, plus
  `ffi.fft._probe_host_engines` `GATE plan-engine`) and at the factory, naming
  `liblorrax_ffi_host.so` / `LORRAX_FFI_HOST_SO`.
- `LORRAX_BANDS_GEMM_FFI=0` is an announced, uncertified debug opt-out to the
  retained XLA einsum arm (retained because `extra="minor"` cannot ride a
  batched GEMM).
- On GPU meshes, `silent_platform_demote` keeps XLA's dot lowering (which
  already calls cuBLAS/rocBLAS).
- `gemm_ffi_enabled()` is safe before `jax.distributed.initialize`; callers
  key kernel caches on it (`common.contract_bands.bands_gemm_ffi_enabled`,
  `gw.ppm_tau_kernel`'s pipeline key).

| phase | refusal |
|---|---|
| factory | non-CPU mesh under `require_gemm_ffi`; host `.so` missing/unusable handler (quotes `probe_target` reason) |
| trace / C++ | dtype outside `f64`/`f32`/`c128`/`c64`, mismatched operand dtypes, `A.K != B.K`, `BA % BB != 0`, or extent $> 2^{31}-1$ |

## Why a handler

XLA:CPU lowers the legacy right contraction through Eigen dots running
1.6–1.9× below vendor BLAS at full threads (measured at P=64 on Frontera, MKL
2020.1, 28 threads/rank: staged projection 29.4 → 19.6 s, $\Sigma$ execution
58.3 → 49.2 s). The small left dots ($1.6\times 10^{-3}$ of the right's flops)
stay on XLA.

## Runtime batched vs plain dispatch (per precision)

`cblas_?gemm_batch` is an MKL/OpenBLAS extension absent from Cray LibSci.
Availability is resolved **at run time via `dlsym`** (`mklpin::resolve_sym`,
`RTLD_DEFAULT` → `RTLD_NEXT`) **per precision**—never by a CMake link probe
(which false-negatives under `--no-allow-shlib-undefined`):

- Precision with `cblas_?gemm_batch`: one batched call per invocation (no
  mutex).
- Precision without it: sequential loop of standard `cblas_?gemm` serialized by
  a process mutex (`plain_gemm_mutex`), preventing concurrent XLA `split_reim`
  custom calls from colliding OpenMP teams inside Cray LibSci 25.09.
- **Receipts (rank 0 stderr):**
  - Unconditional, once per precision at first use:
    `[mklblas] GEMM entry (<dtype>): cblas_<x>gemm_batch (batched) — ...` (or
    `plain cblas_<x>gemm loop — ...`).
  - Behind `LORRAX_DEBUG_PRINT=1`, once per process:
    `[mklblas] gemm_batch first call: dtype=... BA=... BB=... M=... N=... K=... threads=... via ...`.

## Threading

`LORRAX_MKLBLAS_THREADS` accepts `auto` (ambient `omp_get_max_threads()`),
`off` (= 1), or a positive integer `<= 4096` (strict full-string match via
`mklpin::parse_thread_knob`; invalid values announce on rank 0 stderr and fall
back to `auto`). Applied via `mklpin::MklThreadScope`
(`mkl_set_num_threads_local` resolved by `dlsym`; no-op on non-MKL BLAS, where
`OMP_NUM_THREADS` governs). Unlike the collective ScaLAPACK handlers (which
cap MKL at 4 threads;
[distrib_la backends](../services/distrib_la/backends.md#inside-the-scalapack-handlers)),
this rank-local BLAS call uses the full thread team.

## Gating a change

1. Value-level parity at `1e-12` (never bit-exact: vendor BLAS reassociates).
2. Cold-compile HLO pins on a 4-emulated-device CPU mesh:
   `lorrax_mklblas_gemm_batch` custom-call count, identical reduce-scatter
   payloads on/off, zero rank-$\ge 2$ `convert(f64)->c128`.
3. Gate the dial itself: grammar, announce strings, refusal messages, and zero
   library load when off, each paired with a failing negative control.
