# LORRAX Master Index ("Index of Indexes")

One-page jump table across every index, driver, service, native FFI leg, and
quality gate in **LORRAX** (**LO**w-scaling **R**eal-space **R**eal-**A**xis
e**X**cited-state package). Start here to locate the authoritative doc or
reusable 2-D square-mesh routine in five seconds — then follow the link to the
single owner rather than duplicating facts.

---

## 1. Top-Level Navigation Map (The 6 Indexes) {#six-indexes}

| # | Index | Owning Page | What It Gives You |
|---|---|---|---|
| **1** | **Docs Register (One Owner Per Fact)** | [`docs/index.md`](index.md#register) | Maps every user, theory, architecture, service, and developer fact to its single authoritative page (machine-checked by `tools/lint/test_docs_register.py`). |
| **2** | **Support-Module Capability & Recipe Index** (*"Copy, Don't Re-Implement"*) | [`docs/architecture/support_modules_index.md`](architecture/support_modules_index.md) | 2-D square-mesh task → canonical routine matrix (`WfnLoader` → `ρ(r)`/`ρ(G)`, `SlabIO`, FFTs/`kconv`, `distrib_la`, collectives, `symmetry_maps`, `vcoul`, `minimax`, `runtime`), copy-ready recipes with `file:line`, and the implemented-vs-absent boundary. |
| **3** | **Full Source Tree & Module Map** | [`docs/codebase.md`](codebase.md) | Every `src/` package (14 packages), all 7 standalone services under `services/`, L1/L2/L3 layer assignments, entry points, one-line summary per module, and the 30 static AST lint gates. |
| **4** | **Native FFI Kernel & Platform Leg Catalog** (*CUDA / ROCm / CPU*) | [`FFI layer`](architecture/ffi_layout.md#kernel-operations) · [`Kernel catalog`](architecture/ffi_layout.md#kernel-catalog) · [`k-convolution`](architecture/kconv.md) · [`ROCm leg`](architecture/rocm_leg.md) | Every native target across `liblorrax_ffi.so` (CUDA), `liblorrax_ffi_rocm.so` (ROCm), and `liblorrax_ffi_host.so` (CPU): k-conv modes 0–11, NVRTC/hipRTC engines, dependency matrix, closure rules, and XLA parity gates. |
| **5** | **Physics Drivers & Algorithm Index** | [Table below](#drivers-index) · [`Drivers`](drivers.md) · [`Input reference`](input_reference.md) | Direct map from all 6 core drivers (7 modules) and companion tools to CLI entry points, architecture/theory owners, and deck keys. |
| **6** | **Quality, Symmetry & Release Gates Index** | `AGENTS.md` · [`Contributing`](contributing.md#the-test-suite) · [`Symmetry register`](architecture/symmetry_register.md) · [`Quality patterns`](dev/QUALITY_PATTERNS.md) · [`Pipeline Gantt`](architecture/gw_pipeline_gantt.md) | Coding standards, the 11 failure rubrics + 10 Wave 26–30 systemic bug classes, `bash tools/release_check.sh` (all 30 landed `tools/lint/test_*.py` AST gates + pyflakes + `input_reference.md` drift + blob/secret scans), `tests/README.md`, and the P=4 GPU `tests/hsuite` gate. |

### Physics Drivers & Algorithm Index {#drivers-index}

| Stage | Driver Module (CLI) | Architecture & Theory Owners | Input / Flag Reference |
|---|---|---|---|
| **1. ISDF Centroids** | `centroid.kmeans_cli` (`lorrax-centroids`; defaults: `n_centroids auto`, `--refine auto`) | [Coulomb refinement](architecture/coulomb_refinement.md) · [Centroid selection](theory/centroid-selection.md) · [ISDF exchange accuracy](theory/isdf-exchange-accuracy.md) | [Drivers: centroids](drivers.md#centroids-centroidkmeans_cli) |
| **2. GW Preprocessing** | `psp.get_dipole_mtxels` (`dipole.h5`) & `gw.kin_ion_io` (`kin_ion.h5`) | [The velocity operator](theory/qp-velocity.md) · [The NSCF Hamiltonian](architecture/nscf_hamiltonian.md) | [Drivers: dipole](drivers.md#dipole-pspget_dipole_mtxels) · [Drivers: kin-ion](drivers.md#kin-ion-gwkin_ion_io) |
| **3. GW / QSGW (GWJAX)** | `gw.gw_jax` (`lorrax-gw`, `gw_jax`: ζ-fit → $V_q$ → $\chi_0$/$W$ → $\Sigma$ → `eqp`) | [Production QSGW](how-to/production-qsgw.md) · [Tangential W](architecture/tangential_model.md) · [Route-G ζ fit](architecture/zeta_fit_mubatch.md) · [Self-consistency](self_consistency.md) · [Bispinor wiring](architecture/four_current_wiring.md) | [Drivers: gw](drivers.md#gw-gwgw_jax) · [Input reference](input_reference.md) |
| **4. Optical BSE** | `bse.bse_jax` (TDA & full structure-preserving Davidson, Haydock, dense, `w_bse` ladder) | [BSE](architecture/bse.md) · [Iterative eigensolvers](architecture/iterative_eigensolvers.md) | [Drivers: bse](drivers.md#bse-bsebse_jax) · [Input reference](input_reference.md) |
| **5. QP Band Interpolation** | `bandstructure.htransform` (Galerkin nodal $f(H)$ interpolation, spin/orbital moments) | [Band & exciton interpolation](how-to/htransform-and-exciton-bands.md) | [Drivers: htransform](drivers.md#htransform-bandstructurehtransform) |
| **6. Exciton Dispersion** | `bse.exciton_bands` (finite-$\mathbf{Q}$ $E_S(\mathbf{Q})$, TDA & full BSE) | [Band & exciton interpolation](how-to/htransform-and-exciton-bands.md) · [BSE](architecture/bse.md) | [Drivers: exciton bands](drivers.md#exciton-bands-bseexciton_bands) |
| **Companion Tools** | `gw.downfold_cli` (`lorrax-downfold`), `gw.epsmat_cli`, `bse.bsemat_cli`, `tdagw.tdgw_jax` / `tdagw.kernel_export` / `tdagw.tdgw_bridge`, `postprocess.rotate_wfn_to_qp`, `psp.run_nscf`, `psp.run_dense_h` | [Downfold](downfold.md) · [TD-aGW end to end](how-to/td-agw-workflow.md) · [Complete-basis WFN](how-to/complete-basis-wfn.md) · [BerkeleyGW users](how-to/berkeleygw-users.md) | [Drivers](drivers.md) · [Input reference](input_reference.md) |

### Static Quality & Release Gates (30 Landed AST Suites) {#quality-gates}

Run `bash tools/release_check.sh` on any login node or CPU host (zero GPU required). It auto-discovers all **30** landed `tools/lint/test_*.py` suites alongside `pyflakes` F821/F823, `tools/gen_input_reference.py` drift, `> 1 MB` blob scan, secrets scan, and `git status` cleanliness:

- **Architecture & layering (4):** `test_layering.py`, `test_runtime_first.py`, `test_runtime_cli_imports.py`, `test_crossfile_requests.py`.
- **Startup & compile hygiene (4):** `test_startup_hygiene_lint.py`, `test_compile_hygiene_lint.py`, `test_no_device_array_global_caches.py`, `test_solver_and_error_hygiene_lint.py`.
- **Collectives, host transfer, SlabIO, scratch spills, RAM/FS & memory invariants (14):** `test_collective_determinism_lint.py`, `test_host_transfer_chunking_lint.py`, `test_hdf5_slab_io_hygiene.py`, `test_spill_and_backend_hygiene_lint.py`, `test_no_raw_device_put.py`, `test_no_replicated_nb2.py`, `test_numpy_mixed_indexing_lint.py`, `test_mesh_divisibility_lint.py`, `test_ram_fs_agreement_lint.py`, `test_thread_collective_safety_lint.py`, `test_collective_temp_and_slice_lint.py`, `test_chunk_scaling_lint.py`, `test_delete_aliasing_lint.py`, `test_hardcoded_cap_and_headroom_lint.py`.
- **Kernels & FFT owners (4):** `test_eigh_owner.py`, `test_linalg_flag_forwarding.py`, `test_fft_shardmap_context.py`, `test_wfn_fft_centralization_lint.py`.
- **Config, arity & docs contracts (4):** `test_env_grammar.py`, `test_env_registry.py`, `test_nested_call_arity.py`, `test_docs_register.py`.

Full per-gate table: [`docs/codebase.md`](codebase.md#static-ast-lint-gates-toolslint) · [`support_modules_index.md`](architecture/support_modules_index.md#lint-gates).

---

## 2. "I Need To…" Fast Jump Table {#fast-jump}

| # | I Need To… | Canonical Routine / Command | Authoritative Doc |
|---|---|---|---|
| 1 | **Load `WFN.h5` on the 2-D mesh & compute `ρ(r)` / `ρ(G)` / `V_H(r)`** | `wfn_loader.WfnLoader.load(..., band_sphere_spec())` → `gw.qsgw_density.rho_from_wfns` → `rho_r_to_G` / `gw.hartree.hartree_potential_from_rho` | [Support index §1](architecture/support_modules_index.md#wfn-charge-density) · [Direct Hartree](theory/hartree.md) |
| 2 | **Sample WFNs at ISDF centroids `ψ(r_μ)` (FFT box or fine lattice)** | `common.wfn_transforms.load_centroids_band_chunked` / `gflat_to_rmu`; `common.psi_G_store.load_parent_psi_G` | [Support index §1](architecture/support_modules_index.md#wfn-charge-density) · [Face-ψ ζ fit](architecture/zeta_fit_face_psi_cct.md) |
| 3 | **Understand Coulomb centroid refinement, `n_centroids auto`, ES-NUFFT & caches** | `centroid.kmeans_cli` (`--refine auto\|coulomb`, `--tolerance`, `centroid.es_nufft`, `centroid.refine_{stage,probes,objective,descent}`) | [Coulomb refinement](architecture/coulomb_refinement.md) ([physics](architecture/coulomb_refinement.md#physics) · [pipeline](architecture/coulomb_refinement.md#pipeline) · [caches](architecture/coulomb_refinement.md#caches) · [symmetry](architecture/coulomb_refinement.md#symmetry)) |
| 4 | **Add or invoke a distributed/batched `eigh`, `solve_lu`, `potrf`, QR, SVD, or GEMM** | `distrib_la.plan`, `decide_route`, `eigh_local`, `solve_local`, `matmul`, `panel_matmul`, `gemm_plan`, `chol_qr2`, `plan_subspace` | [Dense LA](architecture/dense_linear_algebra.md) · [`distrib_la` API](services/distrib_la/api.md) · [Support index §4](architecture/support_modules_index.md#distrib-la) |
| 5 | **Add or invoke a k-axis convolution / FFT (modes 0–11) or 3-D spatial FFT** | `common.fft_helpers.local_{i,}fftn3` (inside `shard_map`), `LocalFourierPlan`, `make_kconv_*` / `make_kfft_*` via `ffi.fft` | [k-convolution](architecture/kconv.md) · [FFI operations](architecture/ffi_layout.md#kernel-operations) · [Support index §3](architecture/support_modules_index.md#ffts-kconv) |
| 6 | **Read or write collective sharded HDF5 slabs (`SlabIO` / `StreamedBank` / `ZetaLoader`)** | `file_io.slab_io.SlabIO` (`write_slab`, `read_slab`, `read_multi`, `StreamedBank`); `zeta_loader.ZetaLoader` | [SlabIO](architecture/slab_io.md) · [`zeta_loader`](services/zeta_loader.md) · [Support index §2](architecture/support_modules_index.md#slab-io) |
| 7 | **Unfold a scalar, vector, band matrix, WFN, or ISDF operator from IBZ & check TRS** | `symmetry_maps.SymMaps`, `cached_density_symmetry_check`, `resolve_qgrid_symmetry`, `star_broadcast`, `unfold_isdf_operator`, `unfold_psi`, `QirrOperator` | [Symmetry register](architecture/symmetry_register.md) · [`symmetry_maps`](services/symmetry_maps.md) · [Support index §6](architecture/support_modules_index.md#symmetry) |
| 8 | **Reshard, permute, or project operators without O($N_\mu^2$)/O($N_k N_b^2$) replication** | `common.staged_reshard` (`face_to_batch_reshard`, `batch_to_face_reshard`, `permute_sharded_axis`), `common.contract_bands.contract_bands_block_reshard` | [Support index §5](architecture/support_modules_index.md#collectives-reshard) · [Band projection](dev/staged_reshard_primitive.md) |
| 9 | **Sum floating-point arrays deterministically across ranks (bitwise reproducible)** | `lxkit.ordered_psum`, `lxkit.ordered_psum_scatter`, `lxkit.ordered_sum`, `lxkit.ordered_norm` | [Determinism](architecture/determinism.md) · [Support index §5](architecture/support_modules_index.md#collectives-reshard) |
| 10 | **Check Stage 0–4 residency tiers, pipeline Gantt, trace optimality, or Class I/II/III layout** | `SubTile2DGrid`, `QHostSpill`, `DiskPoleSource`, `SlabIO.open_prefetch`, `DirectW0SlabWriter`, `lxkit.device_put_process_local[_cached\|_tiles]` | [GW/BSE pipeline Gantt & optimality](architecture/gw_pipeline_gantt.md) · [Execution & memory taxonomy](architecture/execution_taxonomy.md) · [GWJAX async offload reference](architecture/gw_async_offload_gantt.md) · [Host–device sync](architecture/host_device_sync.md) |
| 11 | **Build bare/truncated Coulomb `v(q+G)` tables or `q→0` mini-BZ heads** | `vcoul.CoulombGeometry.from_wfn`, `vcoul.get_kernel`, `vcoul.v_qG_table`, `q0_average`, `slab_minibz_photon_cubature`, `lr_channels` | [`vcoul`](services/vcoul.md) · [Support index §7](architecture/support_modules_index.md#vcoul) |
| 12 | **Construct minimax, Laplace, Matsubara, tangential, or Σ-box quadrature rules** | `minimax.serve`, `response_group_rules`, `response_laplace_rule`, `matsubara_response_rule`, `analytic_box_rule`, `damped_line_rule` | [`minimax`](services/minimax.md) · [Support index §8](architecture/support_modules_index.md#minimax) |
| 13 | **Check compiled memory pricing, budgets, streaming tiles, and admission** | `runtime.aot_memory.compiled_price`, `runtime.tiles.TILE_BYTES`, `lxkit.memory.admit` / `room` / `book` | [Memory model](architecture/memory-model.md#measured) · [Support index §9](architecture/support_modules_index.md#runtime-memory) |
| 14 | **Pad a logical axis to mesh-legal extents (`PaddedAxis`)** | `runtime.padding` (`padded_axis`, `pad_axis`, `strip_axis`, `spec_divisor`, `authenticate_padded_axis`) | [Mesh-padded axes](architecture/padding.md) |
| 15 | **Add, parse, or look up a `LORRAX_*` environment variable** | Parse booleans via `runtime.env_flags`; register every `LORRAX_*` read in `docs/reference/env_vars.md` (checked by `test_env_registry.py` & `test_env_grammar.py`) | [Environment variables](reference/env_vars.md) · [Startup & env freeze](architecture/startup_environment.md#env-freeze) |
| 16 | **Rename a deck key, value, CLI flag, symbol, or HDF5 name safely** | Register in `src/runtime/renames.py`, run `tools/gen_input_reference.py`, sweep per procedure | [Renaming](dev/renaming.md) |
| 17 | **Build, verify, seal, or debug the CUDA / ROCm / CPU native FFI libraries** | `config/perlmutter/build_ffi_{cuda,host}.sh`, `config/frontier/build_ffi_{rocm,host}.sh`, `src/ffi/cpp/stage/seal_bundle.py`, `lxkit.native_provider` | [Building FFI](installation/ffi-build.md) · [FFI layer](architecture/ffi_layout.md) · [ROCm leg](architecture/rocm_leg.md) |
| 18 | **Launch LORRAX on Perlmutter (CUDA 13), Frontier (ROCm), or Frontera (CPU/RTX)** | `source config/<site>/gpu_env.sh` + `srun -N 1 -n 4 --gpus-per-node=4 src/ffi/cpp/select_gpu.sh ...` | [Perlmutter install](installation/perlmutter.md) · [Perlmutter env](environment/machines/perlmutter.md) · [Frontier](installation/frontier.md) · [Frontera](environment/machines/frontera.md) |
| 19 | **Run pre-push release checks, CPU tests, and the P=4 GPU `hsuite`** | `bash tools/release_check.sh`; `JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=4" pytest -q ...`; P=4 `srun ... pytest tests/hsuite` | [Contributing](contributing.md#the-test-suite) · `tests/README.md` · `AGENTS.md` |
| 20 | **Audit a performance claim, compile count, GPU transfer, or symmetry check** | Check the 11 failure rubrics (`#1`–`#11`), `common.jax_compile_cache`, `LORRAX_STAGE_SYNC`, `scripts/perf_check.py` | [Quality patterns](dev/QUALITY_PATTERNS.md) · [Compilation](architecture/compilation.md) · [Host–device sync](architecture/host_device_sync.md) |

---

## 3. Services × Capabilities Matrix {#services-matrix}

All 7 standalone services under `services/<name>/src/<name>/` (import top-level package only — gated by `tools/lint/test_layering.py`) plus the 4 core runtime/infrastructure packages in `src/`:

| Package | Layer | 3-Leg Status (CUDA / ROCm / CPU) | Owning Doc | Top Entry Points |
|---|---|---|---|---|
| **`distrib_la`** | L3 | **CUDA:** cuSOLVERMp, cuBLAS, NVRTC DMMA · **ROCm:** ELPA, rocSOLVER, rocBLAS, hipRTC MFMA · **CPU:** ScaLAPACK, LAPACK, XLA | [`distrib_la` API](services/distrib_la/api.md) · [backends](services/distrib_la/backends.md) · [subspace](services/distrib_la/subspace.md) | `plan`, `decide_route`, `eigh_local`, `solve_local`, `svd_local`, `matmul`, `panel_matmul`, `gemm_plan`, `chol_qr2`, `polar_factor`, `plan_subspace`, `checked_program` |
| **`lxkit`** | L3 (`deck_doctor` L1) | **All 3 legs:** single `LEGS` table (`CUDA` / `ROCM` / `cpu`), stdlib-only core | [Substrate services](architecture/services.md#single-owner-services) (`services/lxkit/`) | `ordered_psum`, `ordered_psum_scatter`, `device_put_process_local[_cached\|_tiles]`, `memory.admit`, `Gate`, `LEGS`, `native_provider`, `cache.atomic_write_bytes`, `mark_varying` |
| **`minimax`** | L1 | **All 3 legs:** host NumPy/SciPy (PEP 562 lazy SciPy imports) | [`minimax`](services/minimax.md) | `serve`, `analytic_box_rule`, `response_group_rules`, `ResponseGroupTree`, `response_laplace_rule`, `matsubara_response_rule`, `damped_line_rule`, `damped_rectangle_rule` |
| **`symmetry_maps`** | L1 | **All 3 legs:** host tables + sharded JAX unfolds + `lorrax_lg_project` FFI | [`symmetry_maps`](services/symmetry_maps.md) · [Symmetry register](architecture/symmetry_register.md) | `SymMaps`, `cached_density_symmetry_check`, `resolve_qgrid_symmetry`, `build_qgrid_trs_policy`, `unfold_isdf_operator`, `unfold_psi`, `star_broadcast`, `QirrOperator`, `fft_grid_pullback_perm` |
| **`vcoul`** | L1 | **All 3 legs:** host NumPy/JAX 3-D bulk, 2-D slab, 0-D box kernels (PEP 562 lazy) | [`vcoul`](services/vcoul.md) | `CoulombGeometry.from_wfn`, `get_kernel`, `v_qG_table`, `q0_average`, `slab_minibz_photon_cubature`, `minibz_average`, `lr_channels`, `read_bgw_vcoul` |
| **`wfn_loader`** | L1 | **All 3 legs:** `eager` h5py + collective `phdf5` via `SlabIO` (bit-identical shards) | [`wfn_loader`](services/wfn_loader.md) | `WfnLoader`, `WfnLoader.load`, `box_index_dev` |
| **`zeta_loader`** | L1 | **All 3 legs:** collective `SlabIO` + local h5py + zero-JAX header probe | [`zeta_loader`](services/zeta_loader.md) | `ZetaLoader`, `read_zeta_G_slab`, `read_zeta_G_local`, `probe_zeta_file` |
| **`src/ffi`** | L3 | **CUDA:** `liblorrax_ffi.so` (cuFFTDx, cuBLASDx, NVRTC, PHDF5) · **ROCm:** `liblorrax_ffi_rocm.so` (`kdft`, hipFFT/rocBLAS, hipRTC, PHDF5) · **CPU:** `liblorrax_ffi_host.so` (FFTW3, CBLAS, OpenMP, PHDF5) | [FFI layer](architecture/ffi_layout.md) · [k-convolution](architecture/kconv.md) · [ROCm leg](architecture/rocm_leg.md) | `ffi.fft`, `ffi.io`, `ffi.gemm`, `ffi.lg_project`, `ffi.gate`, `ffi.common.ffi_loader` |
| **`src/file_io`** | L3 (`SlabIO`), L1 (formats) | **All 3 legs:** collective PHDF5 FFI + `_SerialBackend` (emulated multi-CPU) + `StreamedBank` | [SlabIO](architecture/slab_io.md) · [Codebase](codebase.md#srcfile_io) | `SlabIO`, `StreamedBank`, `centroids`, `restart_bundle`, `tangential_store`, `sigma_output`, `hdf5_owner`, `commit_state` |
| **`src/runtime`** | L3 (`chain`, `cli_seam`, `tiles` L1) | **All 3 legs:** CUDA 13/12, ROCm, CPU MPI/OFI bootstrap, GPU pool & compile cache | [Startup & caches](architecture/startup_environment.md) · [Padding](architecture/padding.md) | `initialize_communicator_stack`, `run_session`, `padding`, `tiles.TILE_BYTES`, `aot_memory`, `env_flags`, `source_closure`, `renames`, `finalize_process` |
| **`src/common`** | Mixed (L3 glue, L2 rank/closure, L1 physics) | **All 3 legs:** NCCL / RCCL / MPI collectives, XLA 3-D FFTs & `LocalFourierPlan` | [Support index](architecture/support_modules_index.md) · [Codebase](codebase.md#srccommon) | `fft_helpers`, `fourier_plan`, `collectives`, `staged_reshard`, `contract_bands`, `wfn_transforms`, `mtxel_sweep`, `jax_compile_cache`, `rank_criterion`, `host_read`, `device_index` |

---

## 4. Known Gaps, Not-Yet-Implemented Boundaries & Active Invariants {#known-gaps}

Before hunting for an absent API or designing a new distributed kernel, check these hard boundaries:

- **Implemented vs. not yet implemented boundary:** [`docs/architecture/support_modules_index.md#implemented-boundary`](architecture/support_modules_index.md#implemented-boundary) — authoritative list of deliberate absences and current limits (no distributed 3-D spatial box FFT across ranks, no non-square `p_x != p_y` meshes, no pure-JAX fallback for `SlabIO` / `kconv` / `distrib_la`, no CUDA-graph capture across FFI calls). For the current Wave 28 Stage 0–4 residency tiers, multi-lane Gantt, and trace-backed optimality verdicts, see [GW/BSE pipeline Gantt & optimality](architecture/gw_pipeline_gantt.md); for the Three-Class taxonomy and 10-stage Universal Scaling Ceiling, see [Execution & memory taxonomy](architecture/execution_taxonomy.md).
- **Hard scaling & memory invariants** ([Quality patterns](dev/QUALITY_PATTERNS.md) · [Memory model](architecture/memory-model.md#measured)):
  - **2-D square mesh (`P = p × p`):** every $O(N_\mu^2)$ or $O(N_k N_b^2)$ tensor must stay sharded across all `P` ranks (`[k, μ_X, ν_Y]` or `[k_XY, μ, ν]`, gated by `tools/lint/test_no_replicated_nb2.py`).
  - **Four-GPU rule:** every GPU verification leg runs at `P = 4` (`-N 1 -n 4 --gpus-per-node=4`); P=1 greens never certify collectives, sharded loaders, or allocators.
  - **Bounded caches:** device-side placement and NUFFT/refinement caches are bounded 1-slot or small capped caches (never unbounded per-shape growth).
- **Active symmetry invariants** ([Symmetry register](architecture/symmetry_register.md) · [Symmetry theory](theory/symmetry.md) · [Support index §6](architecture/support_modules_index.md#symmetry)):
  - **Translation units:** `SymMaps.translations` stores raw BGW `tnp = 2π·τ`; G-space (`tau_phase_row`) takes `tnp` undivided, while real-space `orbit_syms` helpers divide by `2π`.
  - **Unfold families:** band-index objects (`Σ`, `V_H`, `U_qp`) use `star_broadcast`; centroid-indexed ISDF operators (`V_q`, `W_q`, `χ₀`, `ζ`) use `unfold_isdf_operator` (1× tile residency). Never mix them.
  - **Measured 2c TRS:** always query `cached_density_symmetry_check(wfn)` rather than inferring time-reversal symmetry from input flags (Quality Pattern `#1`). Never clip or nearest-map an unmapped k-point.
- **Coulomb refinement & ES-NUFFT fine-lattice invariants** ([Coulomb refinement § Symmetry](architecture/coulomb_refinement.md#symmetry) · [Caches](architecture/coulomb_refinement.md#caches) · [Drivers: centroids](drivers.md#centroids-centroidkmeans_cli)):
  - Refined centroid tables (`# centroid lattice: M1 M2 M3`) preserve exact crystal-symmetry orbit closure via integer arithmetic on the fine invariant lattice and evaluate off-box wavefunctions via native JAX Barnett ES Type-2 3-D NUFFT (`centroid.es_nufft`).
  - Supported downstream across scalar/spinor `gw_jax`, `bse_jax`, `htransform`, `exciton_bands`, `bsemat_cli`, `downfold_cli`, and `lx doctor`; bispinor decks and TD-aGW explicitly refuse fine-lattice tables (`GATE centroid_lattice_unported`).
