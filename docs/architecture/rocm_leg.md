# The ROCm leg's kernels and their CUDA twins

`liblorrax_ffi_rocm.so` (`config/frontier/build_ffi_rocm.sh`) is LORRAX's AMD
ROCm leg (MI250X `gfx90a`; `gfx94x` shares the MFMA path by target-id rule,
unmeasured). Full catalog & CUDA twins: [FFI layer](ffi_layout.md#kernel-operations);
router: [kconv](kconv.md#router); dense LA & sentinel rules:
[`distrib_la`](../services/distrib_la.md#size-route); sync:
[host–device sync](host_device_sync.md#legs).

**ROCm leg rules:** share leg-neutral source (`lrx::gpu`, `common/gpu_blas.h`,
RTC text); gate against same-device XLA (`ffi.common.families`); hipRTC-compile
for live `gfx*` with generic FMA fallback; never add workspace beyond capped
budgets; and **NEVER enable `cuda_lhs_jit` /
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
because per-call bounds sync drains the $\tau$ stream (`13.28 s` vs `6.67 s` on
Fe V2 P=4), and zeroed full-K rocBLAS (`7.99 s`) reads inactive storage.

## `kdft` $O(N\log N)$ engine, k-box parity & C++/Python wiring {#kdft}

Startup (`ffi.fft.require_kconv`) checks `_ROCM_{KLEAD,KBOX}_TARGETS` and a
content-keyed hipRTC readiness stamp `(device_kind, hiprtc_version,
liblorrax_ffi_rocm_sha256)` before the 2×1×1 probe (uniform KV-store demotion).
All `kdft` and `plane_gather` kernels share compile-time $O(N\log N)$
`kdft::line_reg` (mixed-radix Stockham + Winograd `{2,3,4,5,8,16,32}` +
conjugate-pair `{7}` + Rader `{11..37}` for $N \le 40$, error $\le 8\times 10^{-16}$),
plus hipRTC `lorrax_lg_project` and `lorrax_fourier_plan_rocm`.

**C++ vs Python `kdft` wiring asymmetry (do not assume compiled C++ symbols are wired):**
- **Modes 2–5 (`kdft_{klead,kminor}`):** fully wired up to axis $\le 128$,
  $N_k \le 10240$; Mode 4 `out_layout=1` queries `lrx_kminor_workspace_bytes_rocm`.
- **Modes 1 & 6 (`kbox_{parent,plane}`):** Python `ffi.fft` routes ROCm to `kdft`
  for both plain and conjugation-closure calls (`close_conj=True` via
  `KDFT_KCONV_{PARENT,PLANE}_CONJ_TARGET`, gated by `not equal_windows and
  q_static is None and not stacked`, with Mode 1 slicing runtime `q_rows` via
  `jnp.take`) and stays on XLA otherwise.
- **Mode 7 (`kbox_unfold`):** unfused `lorrax_kdft_kconv_klead_unfold` routes ROCm
  via `rocm_kbox_target(..., "kconv_klead_unfold", ns)` / `kdft_kbox_refusal` across
  `single`, `col`, and `split` arms (accounting for `prune_static` and
  `kdft_kbox_m7_scratch_bytes` capped at 1 GiB, unblocking `12³ ns=2` and
  `20³ ns=1,2`); fused `W_wedge` (`KDftKconvKleadUnfoldWParentFfi` /
  `KDFT_KCONV_KLEAD_UNFOLD_WPARENT_TARGET`) is advertised via platform-neutral
  `ffi.fft.has_fused_w_parent(mesh, kg, ns)` -> `rocm_kbox_wparent_target(mesh, kg, ns, 1, 1)`
  when `block is None` (across `single`, `col`, and 3-pass palindrome `split`
  arms via `kdft_kbox_wparent_refusal` and `kdft_kbox_wparent_scratch_bytes`,
  with multi-branch `B > 1` sharing `W` once across branches), falling back to
  XLA `W_prep` + `lorrax_kdft_kconv_klead_unfold` or XLA unfold + `kdft` Mode 2.
- **Mode 8 (four-current $\Sigma$):** wired via `rocm_kbox_wparent_target(mesh, kg, ns, na, nb)`
  (`KDFT_KCONV_KLEAD_UNFOLD_WPARENT_TARGET`) for `na > 1`, `nb > 1`, or identity scalar
  vertices across `single` and 3-pass Lorentz `split` arms, falling back to XLA
  unfold + `kdft` Mode 3 above split-arm LDS residency or on non-identity scalar
  vertices.
- **Modes 9 & 11 (`kbox_rspace`):** `kfft_klead_unfold`, `kconv_chi_unfold`, and
  `kconv_chi_vertex` run `single`/`split`/`split3` (prebuilt via
  `lrx_kbox_rspace_prebuild_rocm`; Mode 11 2-D cap `24`, native `float64` `acc` flag).
  `ffi.fft.chi_q_store_ok` (`rows=`, `ns in (1, 2, 4)`, `n_out == 1`) is wired on ROCm
  via `rocm_kbox_target(..., "kconv_chi_unfold_q", ns)` -> `KDFT_KCONV_CHI_UNFOLD_Q_TARGET`
  (`KDftKconvChiUnfoldQFfi`, `m11q`).
- **Mode 10 (`plane_gather`) & BSE outer:** coprime splits $\le 40$ excluding `32`
  (`GATE kdft-plane-slower`, `0.93×` slower than XLA); BSE outer runs 8×8 in half
  LDS while decode stays XLA unless `LORRAX_KDFT_OUTER=all`.

## rocSOLVER, ELPA, and `active_devsize` (protective workarounds) {#batched-eigh}

Do **not** "clean up" the protective ROCm workarounds below — each fences a live vendor defect:

- **Householder reflector $HAH$ (`COMPLEX_EIGH_ROUTE` `"ROCM": "reflector"`):**
  fences the wave-1 rocSOLVER `zheevd` defect on complex Hermitian matrices.
- **Silent `NaN` with `info = 0` & distinct sentinels:** rocSOLVER can return
  non-finite outputs while still reporting `info = 0` (and repeated inert/padded
  diagonal sentinels trigger NaN eigenvectors). `batched_eigh_ffi.cc` NaN-poisons
  **both** `W` and `Q` on device whenever non-finite values or `info != 0` occur
  so checked solves refuse by name (`GATE distrib_la_result_check`), and callers
  must fill padded diagonal slots with **distinct spread sentinels** (strictly
  increasing positive sentinels above the Gershgorin bound / matrix scale for
  ascending full `eigh` in `isdf/core.py`, `qsgw_density.py`, `fh_interp.py`,
  and `active_devsize.cc`; distinct negative sentinels for descending top-$k$
  dilations in `tangential_directions.py`).
- **Batched `eigh` windows & `heevdj` ban (`distrib_la.local_eigh.BATCHED_EIGH_ROUTE`):**
  `lorrax_rocsolver_batched_eigh` runs strided-batched `heevd` (`c128`: `stack >= 1`,
  $n \in [128, 3120]$) and `syevd` (`f64`: `stack >= 2`, $n \in [40, 3120]$) with
  an ABI-15 `u8` arena (`lrx_rocsolver_eigh_workspace_bytes`).
  - The `c128` lower bound **`n >= 128`** is a deliberate stopgap for `hsuite na_sc`'s
    `c128[4, 96, 96]` stack, whose convergence follows solver rounding.
  - **`heevdj` (Jacobi) is banned** from all windows: it wins only on small stacks
    ($n \le 312$) and is **`2.8×` slower** than `heevd` at `16 × 312`.
- **$> 2^{31}$ B local LU & distributed LU:** spans $> 2^{31}$ B route to
  `lorrax_rocsolver_{lu,tri}_solve` (`getrf` + 64-bit-offset blocked TRSM, ABI-14
  `u8` arena via `lrx_rocsolver_lu_workspace_bytes`) to avoid rocBLAS's unblocked
  32-bit offset defect; above device room `distributed` uses `native2d` LU.
- **ELPA 1-stage & `active_devsize`:** `elpa_[batched_]eigh` pins
  `ELPA_SOLVER_1STAGE` (2-stage produces wrong vectors at $n \ge 47104$) with an
  explicit XLA `u8` pool; `active_devsize.cc` runs zero-sync hipRTC subspace
  kernels + reflected `rocsolver_batched_eigh` (distributed CGS2 uses `ordered_psum`;
  `native_collectives=True` refuses with `GATE subspace_native_collectives`).

## Frontier Portability & JAX 0.9.1 Rules {#portability}

Enforced statically by `tools/lint/test_cluster_portability_lint.py` (Rules P-1–P-10)
and at runtime by `lxkit.LEGS` / `runtime.jax_support`:

- **ROCm XLA flag defaults (`LEGS["ROCM"].xla_flag_defaults`, caller wins):**
  `runtime.set_default_xla_gpu_autotune` merges four ROCm defaults into `XLA_FLAGS`
  (flag by flag; any caller-supplied value wins):
  - `--xla_gpu_autotune_level=0` — cuts cold compile ~12–16% with unchanged GEMMs.
  - `--xla_gpu_disable_async_collectives=ALLCOLLECTIVES` — avoids RCCL cross-communicator deadlocks.
  - `--xla_gpu_enable_nccl_comm_splitting=false` — retains direct subgroup communicators.
  - `--xla_gpu_enable_command_buffer=` (`("--xla_gpu_enable_command_buffer", "")`) —
    disables XLA GPU command buffers (HIP graphs) on ROCm 7.14.1 / JAX 0.9.1 to
    prevent the reproducible `P=1` HIP-graph crash
    `JaxRuntimeError: INTERNAL: Failed to set HIP graph child node params: HIP_ERROR_Unknown`
    (Frontier MI250X job `6208368`, `face_chol_qr2 (n=4096)` at `P=1`; `P=4`/`P=16`
    passed only because RCCL collectives split the HIP graph).
- **Never set `JAX_PLATFORMS=rocm` alone:** hiding the `cpu` device breaks
  `jax.debug.callback` and host-staged diagnostics. Export `JAX_PLATFORMS=rocm,cpu`
  (or leave unset for `runtime` auto-selection) and route host callbacks and JAX
  private-cache introspection through `runtime.jax_support.{jit_debug_callback,probe_lru_cache_internals,probe_cache_write_signature}`
  so JAX 0.9.1 (ROCm) and JAX 0.12 (CUDA/CPU) stay compatible.
- **Never invert permutations with `jnp.argsort(order)` (Rule P-1):** chained or
  nested `jnp.argsort` triggers an upstream JAX 0.9.1 XLA ROCm
  `permutation_sort_simplifier` `s32[] vs s64[]` HLO verification crash. Invert
  in $O(n)$ with `.at[b_idx, order_i32].set(...)` scatter (zero violations allowed).
- **Never run Python `ctypes` callbacks inside `dl_iterate_phdr`:** glibc's
  `dl_iterate_phdr` holds `_dl_load_write_lock` across every callback invocation,
  while a Python `ctypes` callback must acquire the Python GIL — creating an AB-BA
  deadlock against any thread that holds the GIL while invoking `dlopen` (lazy FFI
  or plugin loads). Inspect mapped shared objects lock-free by reading ELF64
  `PT_LOAD`/`PT_DYNAMIC` headers directly via unbuffered front-page reads.
- **ROCm Tensile eager-vs-lazy trap on shared NFS venvs (Rule P-7):**
  Never call `rocblas_initialize()` unconditionally at startup on ROCm 6/7.
  Unlike cuBLAS handle creation, `rocblas_initialize()` sets
  `rocblas_initialize_called() = true` (`tensile_host.cpp`), overriding
  `tensile_lazy_load_enabled` and serially loading every non-experimental
  `gfx90a` `.co` file across **all** precisions (`FP8`/`BF16`/`FP16`/`INT8`/`F32`/`F64`/`CF32`/`CF64`)
  via `hipModuleLoadData()`, permanently retaining every buffer in host RAM
  and GPU HBM (`18–28 s` warm/cold startup, up to `119 s` under NFS contention,
  `~1.0 GB` HBM/rank and `~2.7 GB` RSS/rank). `runtime.vendor_kernels.start_blas_host_warmup`
  defaults to `LORRAX_ROCM_BLAS_PRELOAD=lazy`: synchronous `rocblas_create_handle` +
  tiny `16×16` `rocblas_dgemm` (`NN/NT/TN/TT`) and `rocblas_zgemm`
  (`NN/NT/TN/TT/CN/NC`) on one `12 KiB` `hipMalloc` scratch + `hipDeviceSynchronize`
  + cleanup before collectives, preserving `tensile_lazy_load_enabled = true`
  so only FP64/CF64 Tensile `.co` files load (`eager` opts into `rocblas_initialize()`
  for diagnostics; `off` skips startup warmup).
- **Multi-node Frontier launch & storage contract (Rules P-4, P-5, P-6, P-8, P-9):**
  - `config/frontier/rocm_env.sh` places `libhsa-runtime64.so` in **node-local**
    `$BBPATH/lorrax/rocr-hmem/<id>` / `/mnt/bb/$USER/lorrax/rocr-hmem/<id>` (or
    `/tmp/lorrax-$USER/rocr-hmem/<id>`, never NFS `$HOME/.cache` on `LD_LIBRARY_PATH`,
    which adds tens of seconds of failed `open` syscalls per `dlopen`/`comgr`/`hiprtc`
    invocation), exports `LORRAX_ROCR_SHIM` so `runtime.launch_env` /
    `runtime.network_env` materialize the exact symlink on every node of `-N >= 2`
    steps, optionally stages Tensile to node-local NVMe (`ROCBLAS_TENSILE_LIBPATH`)
    when `/mnt/bb/$USER` is mounted (0 ms no-op when absent), and stays safe under
    `set -euo pipefail` with or without a ROCm wheel active.
  - `config/frontier/gpu_env.sh` maintains Perlmutter parity by exporting
    `MPICH_GPU_SUPPORT_ENABLED=0` (neither FFI leg links Cray GTL),
    `HDF5_USE_FILE_LOCKING=FALSE`, and `PYTHONDONTWRITEBYTECODE=1`.
  - `runtime.set_default_gpu_pool()` guards BFC arenas against stale
    `XLA_PYTHON_CLIENT_MEM_FRACTION` exports (warning on deprecated spelling,
    clamping fractions above `runtime.pool_fraction` to protect outside-pool
    RCCL/ROCr headroom, and leaving `XLA_PYTHON_CLIENT_PREALLOCATE=false` untouched).
  - Ephemeral rank-local spills prefer node-local NVMe (`$BBPATH`, `/mnt/bb/$USER`,
    `$SLURM_TMPDIR` via `common.gpu_utils.node_local_nvme_dir()`) ahead of generic
    `$SCRATCH` / `$MEMBERWORK/$SLURM_JOB_ACCOUNT` (never bare `PSCRATCH`).
  - Query local rank count via `common.gpu_utils.local_ranks_per_node()`, which
    falls back from `SLURM_NTASKS_PER_NODE` to `SLURM_TASKS_PER_NODE` (omitted by
    multi-node Frontier `srun -N 2 -n 16`). Never divide `_physical_cores_in_affinity()`
    by `local_ranks` without checking whether `sched_getaffinity(0)` is unbound
    (Rule P-8).
  - Launch with Cray MPICH native PMI (`--mpi=cray_shasta`, never `pmi2`/`pmix`)
    on **square 2D meshes** only: `P=4` half-node (`2×2`) or `P=16` 2-node (`4×4`);
    **NEVER `P=8`** (non-square `2×4` breaks square-mesh dense LA and ELPA contracts).
  - **Multi-node `N=2 P=16` live verification (Frontier MI250X):** verified end-to-end
    with per-node `rocr-hmem`, `/mnt/bb/$USER` NVMe scratch,
    `lpn=8` (`SLURM_TASKS_PER_NODE` fallback), inter-node RCCL `136.0 OK`, and
    `4×4` distributed ELPA accuracy `<= 1.5e-15`.
- **`rocprofv3` `P=1`-only rule:** `rocprofv3 --kernel-trace` deadlocks RCCL at
  `P > 1` (`LEGS["ROCM"].profiler = ("rocprofv3", "librocprofiler-sdk-tool", 1)`,
  refused by `runtime.check_profiler_ranks`). Collect kernel traces on `P=1`
  (`tools/frontier_profile_suite.py --mode micro`) and multi-rank wall/roofline
  timings without `rocprofv3` at `P=4` / `P=16`.
- **Capability-based routing (Rules P-2, P-3):** branch on `lxkit.LEGS[platform]`
  (`PlatformLeg`: `distributed_context`, `has_distributed_cholesky`,
  `eigh_workspace_external`, `build_script`), `ffi.fft.has_fused_w_parent(mesh, kgrid, ns)`,
  and `ffi.fft.RTC_IMAGE_EXTS` (`(".cubin", ".hsaco")`) instead of raw
  `== "CUDA"`, `== "mathdx"`, hardcoded `build_ffi_cuda.sh`, or `.endswith(".cubin")`.

### Wave-42 CDNA2 Kernel, Profiling & Runtime Rules {#wave42}

- **Hidden `+256 B` HIP LDS inside `__syncthreads_and()` (AMDGPU vs PTX):**
  CUDA lowers `__syncthreads_and()` to a 0-byte `bar.red.and` instruction, whereas
  HIP on `gfx90a`/`gfx94x` allocates a hidden 256-byte LDS reduction buffer,
  silently pushing kernels sitting on exact 32 KiB / 16 KiB LDS boundaries over
  the occupancy cliff (halving waves/CU). Reuse existing LDS scratch before the
  main loop for block-wide predicates instead of calling `__syncthreads_and()`.
- **`gfx90a` `__launch_bounds__(1024)` 128-VGPR hard ceiling (`dft::line_reg<N>`):**
  A 1024-thread workgroup on CDNA2 allows at most 128 VGPRs/thread (512 VGPRs per
  SIMD across 4 waves); multi-stage and Rader `dft::line_reg<N>` instances exceed
  that ceiling and spill to scratch unless tiered to the 3-tier launch-bounds
  rule (`1024` / `512` / `256` threads by register demand).
- **`rocprofv3` `SIGABRT` on Frontier `ROCm 7.14.1` + `JAX 0.9.1`:**
  Running `rocprofv3` around JAX init aborts with
  `clang CommandLine Error: Option 'sanitizer-early-opt-ep' registered more than once`.
  Inspect exact kernel VGPR/AGPR/LDS/scratch usage offline via
  `llvm-readobj --notes` on cached `.hsaco` images (skipping to the `b"\x7fELF"`
  header offset), paired with `tools/frontier_profile_suite.py` for wall and
  roofline timing.
- **`O(1)` whole-mesh `eigh` (`ROUTE_SCAN`) & SMT-aware OpenBLAS thread cap:**
  Large multi-matrix whole-mesh `eigh` stacks (`extra > 128 MiB/rank` on ELPA,
  `> 512 MiB/rank` on cuSOLVERMp, or over `budget_bytes`) route to `ROUTE_SCAN`
  (`O(1)` single-matrix scratch vs `O(w)` whole-stack wrapper copies in
  `ROUTE_BACKEND_BATCHED`), while `Plan.mesh_bytes` prices ELPA with true
  `elpa_threads()` for both `float64` and `complex128`. Host minimax/pencil
  OpenBLAS pools count unique physical cores in `sched_getaffinity(0)` via
  sysfs `thread_siblings_list` (falling back to `(pkg, die, core)` with `-1`
  VM sentinel guards, and dividing unbound masks by local ranks), capping at
  **7** on Frontier 8-GCD nodes (vs **16** on Perlmutter) to eliminate SMT
  oversubscription stalls in `bank.rule_construction`.

## Generalized HIP / CDNA2 (`gfx90a`) Kernel Craft & Hardware-PMU Roofline {#cdna2-craft}

Every native ROCm kernel and performance audit on Frontier MI250X (`gfx90a`,
110 CUs @ 1.70 GHz per GCD) follows these hardware-calibrated design rules:

- **True 1-GCD FP64 peaks (never confuse MFMA with VALU):**
  - **FP64 MFMA (`v_mfma_f64_16x16x4f64`):** `256 FLOPs/CU/cycle × 110 CUs × 1.70 GHz = 47.9 TF/s`
    per GCD (`95.7 TF/s` per 2-GCD MI250X package). All MFMA compute kernels
    (`active_gemm`, `active_subspace`, `kconv_outer_dec` at `nc >= 16`, `face_chol_qr2`,
    `ELPA`, `native2d_calu`) are evaluated against **`47.9 TF/s`**.
  - **FP64 VALU (vector FMA):** `128 FLOPs/CU/cycle × 110 CUs × 1.70 GHz = 23.9 TF/s`
    per GCD (`47.9 TF/s` per 2-GCD package). Vector-bound kernels (scalar
    `kconv_outer_dec` at `nc=8`, small batched `eigh` reductions) divide by
    **`23.9 TF/s`**.
  - **HBM2e bandwidth:** `1,638.4 GB/s` per GCD (`3,276.8 GB/s` per package).
- **Zero-LDS reductions:** never call `__syncthreads_and()` / `__syncthreads_or()`
  in tight LDS budgets (HIP inserts a hidden `+256 B` LDS buffer); use
  wavefront-64 DPP/shuffle reductions or reuse already-allocated LDS scratch.
- **`BANK_XOR` swizzle with `NK=64`:** XOR-swizzle LDS tile addresses across
  CDNA2's 32 LDS banks so 64-lane wavefront reads/writes for `NK=64` slices
  incur zero bank conflicts without padding waste.
- **2-bank double-buffered LDS streaming:** ping-pong two LDS banks so global
  prefetch overlaps MFMA execution with a single `__syncthreads()` per K-slab.
- **`2×2` register-blocking:** accumulate `2×2` MFMA / output subtiles per lane
  to cut LDS read pressure in half and saturate dual-issue VALU+MFMA pipelines.
- **`128-bit` vectorized `double2` LD/ST:** align and vectorize global memory
  loads/stores as `double2` (`complex128`, 16 B per lane) for full HBM2e cache
  line coalescing (`64 × 16 B = 1024 B` per wavefront transaction).
- **`minB=2` occupancy (`<= 32 KiB` LDS):** size workgroup LDS `<= 32 KiB`
  (CDNA2 has 64 KiB LDS/CU) and annotate `__launch_bounds__(threads, 2)` so at
  least 2 workgroups co-reside per CU while keeping VGPR+AGPR within SIMD limits
  (avoiding register spills on `gfx90a`).
- **3-pass hardware-PMU roofline (`tools/rocprof_analyze.py` + `tools/roctx_driver.py`):**
  measure true hardware FLOPs and HBM traffic via `rocprofv3 -i <pmc.yaml>` at
  `P = 1` (Pass 1: `SQ_INSTS_VALU_MFMA_MOPS_F64` × `512` + VALU `ADD`/`MUL`/`2×FMA` × `64`;
  Pass 2: `(FETCH_SIZE + WRITE_SIZE) × 1024 B`; Pass 3: `TCC_HIT`/`TCC_MISS`,
  `GRBM_GUI_ACTIVE`, `SQ_WAVES`), plus exact interval-union GPU-busy % and
  `scratch_bytes` / VGPR / AGPR / LDS attribution over `rocpd_kernel_dispatch` /
  `rocpd_kernel_symbol` / `rocpd_memory_copy` / `regions`. `runtime.finalize_process`
  automatically flushes `rocprofv3` / `nsys` / `ncu` cleanly at `P = 1` via
  `RTLD_NOLOAD` GPU sync + restored stderr + `libc exit(rc)` (with opt-in
  `LORRAX_PROFILER_LIBC_EXIT=1` for `P > 1`). Note: on Frontier ROCm 7.14.1,
  omit `--stats` when capturing `--output-format rocpd` on full `gw_jax` (`P = 1`)
  to avoid a rocprofiler-sdk teardown hang in `queue_interposition.cpp:374`;
  `tools/rocprof_analyze.py` computes complete summaries directly from `*_results.db`.

## ROCm Gate Tests {#gates}

| Kernel family | Verification gate(s) |
|---|---|
| Active-range GEMM (`active_gemm_device`) | `tests/gates/test_active_local_native_gate.py` |
| `kdft` Modes 1–11 & BSE outer | `tests/gates/test_kdft_{kbox,parent,plane,outer}_gate.py`, `tests/subsys/test_subsys_kconv_rocm.py` |
| `lorrax_lg_project` & `fourier_plan_rocm` | `tests/subsys/test_subsys_gw_sigma.py`, `tests/gates/test_fourier_plan_xla_gate.py` |
| `rocsolver` batched `eigh` & $>2^{31}$ B LU | `tests/gates/test_rocsolver_eigh_gate.py`, `tests/gates/test_rocsolver_lu_gate.py` |
| ELPA `eigh`, `active_devsize`, PHDF5 SlabIO | `tests/gates/test_distrib_la_elpa_gate.py`, `tests/subsys/test_subsys_distrib_la.py`, `tests/gates/test_subspace_native_gate.py`, `tests/subsys/test_subsys_io_phdf5_slab.py` |
| Cross-cluster portability, HIP-graph XLA flags & hipRTC wiring | `tools/lint/test_cluster_portability_lint.py`, `tests/unit/test_unit_w40_{frontier_portability,rocm_kconv_and_hiprtc}.py`, `tests/unit/test_unit_w41_rocm_hip_graph_and_env.py`, `tests/unit/test_unit_w42_{rocm_cpp_fixes,fe1536_oom_and_blas}.py`, `tests/unit/test_unit_w44_startup_compile_portability.py`, `tools/frontier_profile_suite.py` |
