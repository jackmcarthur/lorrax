# Substrate services

<a id="what-is-a-service"></a>*Which capabilities are services, which expose choices, the layering boundary, and the implemented-vs-not-implemented
matrix. Module levels live in [layers](layers.md); native FFI bindings in [FFI layer](ffi_layout.md); source-tree
layout in [codebase](../codebase.md).*

## The service inventory {#inventory}

### Backend services

| Service | Caller entry point | Varies underneath | Caller picks backend? | Contract |
|---|---|---|---|---|
| **`file_io.slab_io`** | `SlabIO(path, *, mode, mesh)` + `StreamedBank` | PHDF5 FFI (CUDA/ROCm/CPU), emulated-CPU `_SerialBackend`, async POSIX, Lustre striping, DVS gate | **no** ([below](#choice)) | [SlabIO](slab_io.md) |
| **`ffi.io`** | `open_file(path, *, mesh, mode)` | `liblorrax_ffi.so` / `_rocm.so` / `_host.so` | no | [FFI layer](ffi_layout.md#5-parallel-hdf5-the-ffi-side); `SlabIO` only |
| **`ffi.fft`** (via `common.fft_helpers`) | `make_kconv_*`, `make_kfft_*`, `make_plane_fft_gather`, `make_flat_k_fft` | CUDA mathdx (cuFFTDx); ROCm hipRTC `kdft`; CPU FFTW3-ABI; plain XLA | no (device vendor) | [kconv](kconv.md#router) |
| **`ffi.gemm`** | `gemm_batch(a3, b3)` inside `shard_map` | host CBLAS (`lorrax_mklblas_gemm_batch`) | no (`LORRAX_BANDS_GEMM_FFI=0` CPU opt-out) | `src/ffi/gemm.py` |
| **`distrib_la`** | `plan`, `matmul`, `gemm_plan`, `panel_matmul`, `plan_subspace`, `plan_orthogonalization`, `decide_route` | ScaLAPACK/PBLAS (CPU), cuSOLVERMp + `active_gemm_device` (CUDA), ELPA/rocSOLVER + `active_gemm_device` (ROCm), `native2d` | **no** — automatic via `decide_route` ([below](#choice)) | [`distrib_la`](../services/distrib_la.md) |
| **`wfn_loader`** | `WfnLoader(path, *, mesh=None, backend='auto', qe_schema=None)` | `eager` (h5py) or `phdf5` (`SlabIO` + device unfold) | escape hatch: `LORRAX_WFN_BACKEND` | [`wfn_loader`](../services/wfn_loader.md) |
| **`ffi.common.ffi_loader`** over `lxkit.native_provider` | `get_lib(platform)`, `probe_target(target, platform)` | sealed bundle vs build tree; flock-locked node-local SHA-256 cache + SONAME check | no (`LORRAX_FFI_SO` / `_HOST_SO` pin path) | [FFI build](../installation/ffi-build.md#loader) |
| **`common.collectives`** | `prepare_mesh`, `gather_k_blocks`, `spill_to_host`/`restore_from_host`, `agree_io_error`, `rank0_read`, `rank0_transaction` | NCCL (CUDA), RCCL (ROCm), MPI (CPU); `ordered_psum*` & `device_put_process_local*` from `lxkit` | no (deployment fact) | [transports](../environment/transports.md) |
| **`runtime`** | `initialize_communicator_stack()` | allocator, plugin discovery, CUDA/ROCm/CPU leg, network transport, compile cache | no | [below](#runtime) |
| **`common.jax_compile_cache`** | `ensure_jax_compile_cache()`, `install_compile_agreement()` | filesystem, world size, jaxlib generation, 1-node writer short-circuit | no | [compilation](compilation.md) |

### Single-owner services {#single-owner-services}

Packages under `services/` owning one cross-driver source of truth (strict top-level public API, no backend dial):

| Package | Owns | Contract |
|---|---|---|
| `symmetry_maps` | IBZ⇄BZ tables (`SymMaps`), `QgridTrsPolicy`, star maps, sharded/device-table unfolds, refined centroid lattices, 2c TRS check | [`symmetry_maps`](../services/symmetry_maps.md) |
| `minimax` | Runtime quadrature rules (screening, $\Sigma$ boxes, tangential response trees, Matsubara, damped line) and certificates | [`minimax`](../services/minimax.md) |
| `vcoul` | 3D/2D/0D Coulomb kernels, exact slab WS polygon $q\to 0$ cubature, bulk mini-BZ head, LR channels, BGW parity | [`vcoul`](../services/vcoul.md) |
| `zeta_loader` | Zero-JAX `zeta_q.h5` probe, rank-0 header broadcast, collective `SlabIO` `G_flat` slab/union reads | [`zeta_loader`](../services/zeta_loader.md) |
| `lxkit` | Stdlib-only foundation: `memory` (`admit`/`room`/`room_cap_bytes`), `legs`, `native_provider`, `collectives` (`ordered_psum*`), `placement` (`device_put_process_local*`), `gate`, `probe`, `cache` | `services/lxkit/` |

### The runtime entry {#runtime}

Call `runtime.initialize_communicator_stack()` **once** at driver startup **above `import jax`**. It seals source
closure, configures env/pool/transport defaults, runs `jax.distributed`, enforces `runtime.jax_support` and native
BLAS/FFI preloads before first NCCL/RCCL communicator creation, arms the compile cache ahead of `prepare_mesh()`,
and prints the rank-0 startup block ([startup order](startup_environment.md),
[startup block](../environment/overview.md#startup-block), [`env_vars.md`](../reference/env_vars.md)). It returns
`RuntimeStack` carrying the run's single square `('x','y')` `.mesh`; exit via `runtime.finalize_process(rc)`.

### Backends are not services {#ffilinalg}

`distrib_la._scalapack`, `._elpa`, `._cusolvermp`, `._active_local_device`, and `local_eigh` are private backends
behind `distrib_la`'s public API (`tools/lint/test_layering.py` bans importing submodules from `src/`). `ffi.gate`
wraps `lxkit.gate`. Non-service movement/instrumentation helpers beside the services:
`common.{contract_bands,staged_reshard,sharding_fit,timing}` and `runtime.xla_memory`.

## Which services expose a choice, and which hide one {#choice}

- **`SlabIO` hides choice:** no `backend=` arg or deck key; gathering fallbacks OOM at scale ([decisions](decisions.md)); missing PHDF5 FFI refuses at open.
- **`distrib_la` routes automatically:** the `linalg` deck key is retired and refused; `distrib_la.plan.decide_route` chooses local-batch (`ROUTE_BATCH_RESHARD`) vs full-mesh distributed from device room, matrix size, and utilization (`LORRAX_FORCE_DISTRIBUTED_LA=1` diagnostic override only; [`distrib_la`](../services/distrib_la.md#the-deck-dial)).
- **`wfn_loader` exposes a parity-tested escape hatch:** `LORRAX_WFN_BACKEND` (`eager` | `phdf5`), allowed because both paths are tested bit-identical.
- **`ffi.fft` & `ffi.gemm` hide choice:** `ffi.fft` routes by `device_vendor`; `LORRAX_BANDS_GEMM_FFI=0` is a CPU-only announced XLA fallback ([XLA reference](decisions.md#xla-reference)).

## The boundary & adding a service {#boundary}

[The three levels](layers.md) assigns `lxkit`/`distrib_la` to L3 and single-owner services to L1: `src/` imports
top-level service packages only (rule 6); drivers never name a backend; demotions announce and impossible requests
refuse at resolve time (or trace time for operand shapes). New services use typed `lxkit.Gate` or explicit
parameters, register factory dials in `ffi.FFI_DIAL_ENV` / `ffi.ffi_dial_key()`, and update the
[inventory](#inventory), [kernel operations](ffi_layout.md#kernel-operations), and
[dependency matrix](ffi_layout.md#3a-the-dependency-matrix).

## Implemented vs. not-yet-implemented boundary {#implemented-boundary}

| Capability | Status | Exact reality / boundary |
|---|---|---|
| **2D-mesh WFN load + $\rho(r)$/$\rho(G)$/$V_H(r)$** | **Implemented** | `WfnLoader.load` → `gw.qsgw_density.{rho_from_wfns,rho_r_to_G}` → `gw.hartree.hartree_potential_from_rho` |
| **ISDF-free (real-space plane-wave) GW** | **Implemented (opt-in)** | `python -m gw.plane_wave_pipeline` |
| **3-tier Class I/II/III streaming & offload** | **Implemented (automatic)** | Route-G 3-tier `ZStore`/`ZDiskSpill`, `1× psi_parent`, `SubTile2DGrid`, `QStore`/`staged_q_sweep`/`RankLocalScratchFile`, `SlabIO.open_prefetch` ([memory model](memory-model.md), [SlabIO](slab_io.md)) |
| **Distributed 3D spatial FFT (split box)** | **Not implemented** | 3D spatial FFTs keep box axes replicated (`None`) and shard batch axes |
| **Non-square 2D meshes or idle ranks** | **Refused by policy** | `resolve_mesh` refuses non-square `P` ([decisions](decisions.md)) |
| **Pure-JAX fallback for SlabIO / kconv / distrib LA** | **Absent by design** | Native FFI pair is mandatory at every `P`, including `P = 1` ([Installation](../installation/index.md)) |
| **Gather-to-root / generic `shard_map` / autotune** | **Absent by design** | Use `gather_indexed_blocks_to_owner`, named `staged_reshard` primitives, and deterministic `GEMM_CROSSOVER` |
| **CUDA graphs across FFI / streaming `mtxel_sweep` / Freivalds `psum_scatter_checked`** | **Not implemented / unwired** | FFI calls end CUDA graphs; `mtxel_sweep` keeps `(nk, c, nb²/P)` resident; `psum_scatter_checked` exists unwired |
