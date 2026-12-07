# Substrate services

*Which capabilities are services, which expose a backend choice to callers, the
layering boundary, and where to grab canonical 2D-mesh routines instead of
rewriting them. Individual service contracts live on their own pages; levels
and import rules are on [the three levels](layers.md); native FFI bindings and
build gates are on [the FFI layer](ffi_layout.md).*

## Reuse this for… (canonical 2D-mesh routines)

| task | exact symbol | module | mesh sharding (`('x','y')`) | inputs → outputs |
|---|---|---|---|---|
| Driver startup & the one 2D square mesh | `initialize_communicator_stack()` | `runtime` | builds `RUNTIME.mesh` (`px == py`) | `platform='gpu'|'cpu'` → `RuntimeStack` (call before `import jax`) |
| Load `WFN.h5` ψ(G) band-sharded | `WfnLoader(path, mesh=mesh_xy).load(...)` | `wfn_loader` | `P(None, ('x','y'), None, None)` | `(bands, k)` → `(n_k, nb_pad, ns, ngkmax)` c128 (+ `.box_index_dev`, `.kvecs`) |
| One-pass G-slot ψ(G) store + centroid faces | `load_parent_psi_G(...)` | `common.psi_G_store` | G-slot `P(None,None,None,('x','y'))`; faces `P(None,'x',None,'y')` / `P(None,None,'x','y')` | `(wfn, mesh_xy, meta, band_range, ...)` → `ParentPsiG` (supports off-box `centroid_lattice`, `on_chunk`) |
| Real-space charge/current/spin density `ρ(r)` | `rho_from_wfns(...)` | `gw.qsgw_density` | in `P(None,('x','y'),None,None)` + opt `U` `P(None,'x','y')`; out replicated | `(psi_G, occ, kweights, mesh, box_index, fft_grid, ...)` → `ρ(r)` `(nx,ny,nz)` / 4-current / `(ns,ns,nx,ny,nz)` |
| G-space charge density `ρ(G)` on FFT box | `rho_r_to_G(rho_r, *, mesh=mesh_xy)` | `gw.qsgw_density` | replicated 3D FFT (`make_sharded_fftn_3d`, `norm='backward'`) | `rho_r` `(nx,ny,nz)` → `rho_G` `(nx,ny,nz)` c128 |
| Hartree potential `V_H(r)` & `⟨mk\|V_H\|nk⟩` | `hartree_potential_from_rho`, `direct_field_matrices` | `gw.hartree` | `V_H(r)` replicated; `⟨m\|V_H\|n⟩` `P(None,'x','y')` (`return_sharded=True`) | `(rho_r, wfn)` → `V_H(r)` Ry; `(wfn, sym, meta)` → `ExactHartreeMatrices` |
| Band-window densities & q=0 feature metric | `build_feature_metric_diagonal(...)` | `centroid.sampling_metric` | band-sharded via `rho_from_wfns(..., per_k=True)` | `(wfn, sym, left, right, gamma_mode, dist_mesh)` → `s(r)` (+ optional `(rho_L, rho_R)`) |
| G-flat ψ → FFT box / r-space / centroids / r-chunks | `to_box`, `to_rbox`, `to_rmu`, `to_rchunk`, `load_centroids_band_chunked` | `common.wfn_transforms` | preserves band sharding `P(None,('x','y'),None,...)`; `LocalFourierPlan` / `local_ifftn3` | `(psi_G, box_index, fft_grid, mesh=mesh_xy, ...)` → sharded box/r/centroid array |
| Collective sharded HDF5 slab read/write | `SlabIO(path, *, mode, mesh)` | `file_io.slab_io` | any `NamedSharding` on `mesh` | `write_slab` / `read_slab` / `read_slabs` / `read_multi` / `read_small` |
| Read `zeta_q.h5` G-flat slabs | `ZetaLoader(path, mesh=mesh_xy).read_zeta_G_slab(...)` | `zeta_loader` | `P(None, ('x','y'), None)` | `(q_offset, q_count, mu_offset, mu_count)` → `(Q, μ, ngkmax)` c128 |
| Distributed dense LA, 2D SUMMA, active-range GEMM, subspace | `plan`, `matmul`, `gemm_plan`, `panel_matmul`, `plan_subspace`, `plan_orthogonalization` | `distrib_la` | 2D face `P(None,'x','y')` or `P('x','y')` | `(op, mesh, backend=...)` → trace-safe callable / plan |
| k-axis convolutions & spatial 3D FFTs | `make_kconv_*` / `make_kfft_*`; `local_{i,}fftn3` / `LocalFourierPlan` | `ffi.fft`; `common.fft_helpers`, `common.fourier_plan` | k-axis replicated inside `shard_map`; spatial local | fused cuFFTDx (CUDA) / hipRTC `kdft` (ROCm) / FFTW3 (CPU) |
| IBZ ⇄ full-BZ crystal symmetry & unfolds | `SymMaps`, `KStarMap`, `unfold_isdf_operator`, `QirrOperator`, `device_load_tables` | `symmetry_maps` | `P(None,'x','y')` operators; `P(None,'x')`/`P(None,'y')` load tables | `(wfn)` / `(V_q_ibz, ...)` → canonical tables & unfolded tiles |
| Bare/truncated Coulomb tables & q→0 cell averages | `CoulombGeometry.from_wfn`, `get_kernel`, `v_qG_table`, `lr_channels`, `scalar_resolvent_head` | `vcoul` | host NumPy (+ jitted Voronoi fold / distributed `Bulk3D.q0_average_screened`) | `(kernel, q_frac, gvec_components, geometry=...)` → `v(q+G)` `(n_q, ngkmax)` f64 |
| Frequency quadrature rules (screening, Σ, tangential, Matsubara) | `serve`, `analytic_box_rule`, `response_group_rules`, `ResponseGroupTree`, `response_laplace_rule`, `matsubara_response_rule`, `damped_line_rule` | `minimax` | host NumPy/SciPy (pure node builders) | domain & tolerance → certified nodes/weights/rules |
| Rank-ordered reductions, zero-allgather placement & memory admission | `ordered_psum`, `ordered_psum_scatter`, `device_put_process_local`, `memory.admit` | `lxkit` (re-exported in `common.collectives`) | inside `shard_map` / process-local | deterministic sums across ranks; process-local staging; byte-budget admission |

## What a service is {#what-is-a-service}

A capability is a service when it has all four of:

1. **An interface a caller can use without knowing the backend.** Callers state
   *what* (a path, a mesh, a spec, an operand), never *how*.
2. **A stated guarantee strong enough to design against.** SlabIO: nothing
   larger than one rank's tile is materialised. `distrib_la`: a resolved
   backend name is a promise that cannot fail for availability reasons.
3. **Something that varies underneath, per machine** (vendor library,
   transport, driver generation). Where nothing varies, the module is a helper
   or single-owner service.
4. **A gate proving it built right**, or a stated admission that there is none.

## The service inventory {#inventory}

### Backend services

| service | the call a caller makes | varies underneath | caller picks backend? | contract |
|---|---|---|---|---|
| **`file_io.slab_io`** | `SlabIO(path, *, mode, mesh)` → `create_dataset` / `write_slab` / `read_slab` / `read_slabs` / `read_multi`, plus `StreamedBank` | PHDF5 FFI on CUDA / ROCm / CPU (or emulated-CPU `_SerialBackend`), MPI/HDF5, Lustre striping, DVS gate | **no**, by design ([below](#choice)) | [SlabIO](slab_io.md) |
| **`ffi.io`** | `open_file(path, *, mesh, mode)` → `ffi_write_call` / `ffi_read_call` / `ffi_read_multi_call` / `read_kchunk_union_sharded` | CUDA (`liblorrax_ffi.so`), ROCm (`liblorrax_ffi_rocm.so`), or CPU (`liblorrax_ffi_host.so`) leg from mesh devices | no | [FFI layer §5](ffi_layout.md); `SlabIO` is its only transport consumer |
| **`ffi.fft`** (entered through `common.fft_helpers`) | `make_fused_conv_kpair`, `make_kconv_klead*`, `make_kfft_klead*`, `make_kconv_chi_*`, `make_plane_fft_gather`, `make_flat_k_fft` | CUDA `nvidia-mathdx` (cuFFTDx); ROCm hipRTC `cpp/kdft/` (modes up to axis 40/128); CPU FFTW3-ABI; plain XLA elsewhere | no: device vendor decides | [k-convolution family](kconv.md#router) |
| **`ffi.gemm`** | `gemm_batch(a3, b3)` inside caller's `shard_map` | host CBLAS provider (`lorrax_mklblas_gemm_batch`) | no: `LORRAX_BANDS_GEMM_FFI` is CPU on/off opt-out only | `src/ffi/gemm.py` |
| **`distrib_la`** | `plan(op, mesh_xy, *, backend=…)` → `plan(A)` / `plan.batched(A)`, plus `matmul`, `gemm_plan`, `panel_matmul`, `plan_subspace`, `plan_orthogonalization` | ScaLAPACK/PBLAS (CPU), cuSOLVERMp + `active_gemm_device` (CUDA), ELPA / rocSOLVER + `active_gemm_device` (ROCm), or native XLA | **yes**, via deck key `linalg` ([below](#choice)) | [`distrib_la`](../services/distrib_la/api.md) |
| **`wfn_loader`** | `WfnLoader(path, *, mesh=None, backend='auto', qe_schema=None)` | `eager` (per-rank h5py) or `phdf5` (`SlabIO.read_slabs` + on-device unfold) | escape hatch only: `LORRAX_WFN_BACKEND` | [`wfn_loader`](../services/wfn_loader.md) |
| **`ffi.common.ffi_loader`** over `lxkit.native_provider` | `get_lib(platform)`, `probe_target(target, platform)` | sealed bundle vs build tree across CUDA/ROCm/CPU; Wave 19.5 node-local flock-locked SHA-256 cache + `dl_iterate_phdr()` SONAME inspection | no (`LORRAX_FFI_SO` / `_HOST_SO` pin an explicit file path) | [how a run selects the pair](../installation/ffi-build.md#loader) |
| **`common.collectives`** | `prepare_mesh()`, `gather_k_blocks()`, `spill_to_host()`/`restore_from_host()`, `agree_io_error()`, `rank0_read()`, `rank0_transaction()` | NCCL (CUDA), RCCL (ROCm), MPI (CPU); `ordered_psum*` and `device_put_process_local*` from `lxkit` | no: transport is a deployment fact | [transports](../environment/transports.md) |
| **`runtime`** | `initialize_communicator_stack()` | allocator, plugin discovery, CUDA/ROCm/CPU leg, network transport, compile cache | no | [below](#runtime) |
| **`common.jax_compile_cache`** | `ensure_jax_compile_cache()`, `install_compile_agreement()` (called by `runtime`) | filesystem, world size, jaxlib generation, 1-node writer short-circuit | no | [compilation](compilation.md) |

### Single-owner services

Packages under `services/` that hold one source of truth shared across drivers
(no backend choice; strict top-level public API):

| package | owns | contract |
|---|---|---|
| `symmetry_maps` | IBZ ⇄ full-BZ tables (`SymMaps`), star maps, sharded/device-table unfolds, directed edges, refined centroid lattices, 2c TRS check (Wave 19.5 host KV-store gather) | [`symmetry_maps`](../services/symmetry_maps.md) |
| `minimax` | runtime quadrature rules (screening, Σ boxes, tangential response trees, Matsubara, damped MPA) and their certificates; lazy SciPy | [`minimax`](../services/minimax.md) |
| `vcoul` | 3D/2D/0D Coulomb kernels, exact slab WS polygon q→0 cubature, bulk mini-BZ head, LR channels, BGW parity; Wave 19.5 PEP 562 lazy `__init__.py` | [`vcoul`](../services/vcoul.md) |
| `zeta_loader` | `zeta_q.h5` format probe (zero-JAX), header surface (rank-0 broadcast), collective `SlabIO` slab/union reads, local h5py reads | [`zeta_loader`](../services/zeta_loader.md) |
| `lxkit` | stdlib-only foundation: `memory` (`admit`/`book`/`room`), `legs` (CUDA/ROCm/CPU), `native_provider` (closure attestation & node-local SHA-256 cache), `collectives` (`ordered_psum*`), `placement` (`device_put_process_local*`), `gate`, `probe`, `cache` (`atomic_write_bytes`) | `services/lxkit/` |

### The runtime entry {#runtime}

`runtime.initialize_communicator_stack()` is called **once**, at the top of a
driver **above `import jax`**, in this load-bearing order (Wave 19.5):

- `0`–`5`: install fail-fast excepthook, seal source closure, set env defaults
  (x64, GPU pool policy, glibc malloc, CPU plugin skip), select CPU collectives
  transport, run `jax.distributed.initialize()`, resolve CUDA/ROCm/CPU backend.
- `5b`–`5e`: enforce supported JAX generation, verify CPU `MPI_THREAD_MULTIPLE`
  and 1-GPU-per-process placement, install cross-rank compile agreement, open
  the device FFI leg and preload native BLAS code objects **before** the first
  NCCL/RCCL communicator binds site plugins.
- `6`–`7b`: arm `ensure_jax_compile_cache()` **ahead of** `prepare_mesh()` so
  `warm_mesh_cliques` / `nccl_warmup` (trimmed to 6 ops) hit the persistent
  compile cache on warm runs; enforce required FFI gates (`_enforce_required_ffi`)
  and leg vendor first-use policies (`runtime.vendor_kernels`).
- `8`–`8a`: print rank-0 startup report and verify resolved `jax_enable_x64`.

It returns a `RuntimeStack` whose `.mesh` is the run's one square `('x','y')`
mesh; never construct a second mesh. Exit via `runtime.finalize_process(rc)`.
Report format: [environment overview](../environment/overview.md#startup-block);
knobs: [`env_vars.md`](../reference/env_vars.md).

### Backends are not services {#ffilinalg}

`distrib_la._scalapack`, `._elpa`, `._cusolvermp`, `._active_local_device`, and
`local_eigh` (rocSOLVER) are internal backends behind `distrib_la`'s public
API; importing a submodule from `src/` fails `tools/lint/test_layering.py`.

`ffi.gate` wraps `lxkit.gate` (backing `LORRAX_BANDS_GEMM_FFI` and
`mesh_ffi_platform`); `distrib_la` resolves from its deck key and arguments
without env dials.

Movement/instrumentation helpers beside the services (not services):
`common.contract_bands`, `common.staged_reshard`, `common.sharding_fit`,
`common.timing`, `runtime.xla_memory`.

## Which services expose a choice, and which hide one {#choice}

- **SlabIO hides the choice.** No `backend=` argument or deck key; any
  gathering alternative OOMs at production scale ([`decisions.md`](decisions.md)
  2026-08-05). Missing PHDF5 FFI refuses at open.
- **`distrib_la` exposes the choice.** The deck key
  `linalg = local | distributed | auto` chooses dense-stage layout without env
  dials. Explicit requests refuse rather than silently downgrade; `auto` picks
  via `decide_route` / byte pricing and announces on rank 0
  ([`distrib_la` backends](../services/distrib_la/backends.md#the-deck-dial)).
- **`wfn_loader` exposes an escape hatch.** `LORRAX_WFN_BACKEND` (`eager` or
  `phdf5`) is allowed only because both backends are tested bit-identical.
- **FFT and GEMM hide backend choice.** `ffi.fft` routes purely by device
  vendor; `LORRAX_BANDS_GEMM_FFI=0` is a CPU-only announced XLA fallback
  ([XLA reference ruling](decisions.md#xla-reference)).

**The rule:** expose a choice only where alternatives have distinct costs that
the call site (not deployment) must judge, backed by a parity contract or
explicit cost trade-off.

## The boundary {#boundary}

[The three levels](layers.md) assigns service levels (`lxkit` and `distrib_la`
are L3; single-owner services default to L1), with downhill-only imports:

- **The package is the public API.** `src/` imports top-level service packages
  only (`tools/lint/test_layering.py` rule 6).
- **Drivers never name a backend.** Backend resolution stays inside the service.
- **Announce or refuse.** Demotions announce; impossible explicit requests
  refuse with reason and fix. Resolve-time checks run at factory/plan creation;
  trace-time checks run on operand dtype/rank/extent.

## Adding a service

Use a typed `lxkit.Gate` or explicit parameters (never loose env reads). Refuse
at resolve time where known, trace time otherwise. Keep announcements greppable
and rank-disciplined. Put factory-time dials into `ffi.FFI_DIAL_ENV` /
`ffi.ffi_dial_key()` so compile caches fingerprint them. Update the
[inventory](#inventory),
[kernel operations](ffi_layout.md#kernel-operations), and
[dependency matrix](ffi_layout.md#3a-the-dependency-matrix).
