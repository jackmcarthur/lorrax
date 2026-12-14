# Support-module capability & recipe index ("Copy, Don't Re-Implement")

**Rule.** Before writing any distributed I/O, FFT, collective, dense solve,
wavefunction loader, charge-density build, symmetry unfold, Coulomb kernel,
frequency quadrature, or memory planner, reuse the canonical routine below.
Every entry is 2-D square-mesh native (`P = p × p`, axes `('x', 'y')`), 3-leg
portable (CUDA / ROCm / CPU), and compliant with LORRAX's 30 static AST lint
gates ([§ Static gates](#lint-gates)). Import standalone services through their
top-level package only (`import distrib_la`, never `distrib_la.<submodule>`;
gated by `tools/lint/test_layering.py`).

## Quick-lookup task → routine matrix {#task-matrix}

| If you need to… | Canonical import & entry point | Mesh / sharding contract | Owning doc |
|---|---|---|---|
| **Initialize runtime, MPI/NCCL, compile cache & 2-D mesh** | `runtime.initialize_communicator_stack()` | Square `('x','y')` mesh; call once before `import jax` | [Startup](startup_environment.md#startup-order) |
| **Load `WFN.h5` ψ(G) onto 2-D mesh** | `wfn_loader.WfnLoader.load` + `common.wfn_layout.band_sphere_spec()` | `(nk, nb, ns, ngkmax)` at `P(None, ('x','y'), None, None)` | [`wfn_loader`](../services/wfn_loader.md) |
| **Compute charge density `ρ(r)` / `ρ(G)` & `V_H(r)`** | `gw.qsgw_density.rho_from_wfns` → `rho_r_to_G`; `gw.hartree.hartree_potential_from_rho` | Input `band_sphere_spec()`, output replicated `P()` via 1 `ordered_psum` | [Direct Hartree](../theory/hartree.md) |
| **Transform wavefunction G-spheres ↔ FFT boxes / centroids** | `common.sphere_fft.SphereBoxPlan` (`scatter_to_compact`, `to_points`); `common.wfn_transforms.load_centroids_band_chunked` | Zero-sentinel gather + pruned IFFT / ES-NUFFT; `PSI_NMU_SPEC = P(None,'x',None,'y')` (`1× psi_parent` on square non-bispinor) | [Face-ψ ζ fit](zeta_fit_face_psi_cct.md) |
| **Compute distributed band matrix elements `⟨mk\|O\|nk⟩`** | `common.mtxel_sweep.sweep_matrix_elements` | Input `band_sphere_spec()`, output `(nk, nb, nb)` at `P(None,'x','y')` | [Memory model](memory-model.md#large-band-matrix-element-sweeps) |
| **Read / write sharded HDF5 tensors** | `file_io.slab_io.SlabIO` (`expected_bytes=`, `early_alloc=True`, `write_slab(..., async_contig=True)`, `open_prefetch`, `read_slab`, `read_multi`, `StreamedBank`) | Any `PartitionSpec` on `mesh_xy`; collective PHDF5 + async contiguous POSIX | [SlabIO](slab_io.md) |
| **Ephemeral rank-local disk spills (`O(1)` Host RAM)** | `file_io._rank_local_scratch.RankLocalScratchFile` via `QDiskSpill`, `ZDiskSpill`, `gw.mpa.poles.DiskPoleStore`/`DiskPoleSource` | `unlink_on_open=True`, `POSIX_FADV_DONTNEED`, `<= 256 MiB` stage cap, `agree_io_error` | [SlabIO](slab_io.md) · [GW/BSE Gantt](gw_pipeline_gantt.md) |
| **Read `zeta_q.h5` slabs** | `zeta_loader.ZetaLoader` (`read_zeta_G_slab`, `probe_zeta_file`) | `(Q, μ, ngkmax)` at `P(None, ('x','y'), None)` | [`zeta_loader`](../services/zeta_loader.md) |
| **Run shard-local 3-D spatial FFTs & support DFT** | `common.fft_helpers.local_{i,}fftn3`, `make_sharded_{i,}fftn_3d`; `common.fourier_plan.LocalFourierPlan` | Box axes `(-3,-2,-1)` replicated (`None`); never raw `jnp.fft.*` | [FFI layer](ffi_layout.md#kernel-operations) |
| **Run k-axis FFTs & convolutions (Modes 0–11)** | `ffi.fft` (`make_kconv_klead_unfold` [7], `make_kconv_lorentz_unfold` [8], `make_kfft_klead_unfold` [9], `make_kconv_chi_unfold` [11], `get_donated_kfft_kminor`) | Flat-k `(nk, *trail)`, k replicated, `(μ, ν)` at `('x','y')` | [k-convolution](kconv.md) |
| **Distributed/batched `eigh`, `potrf`, `solve_lu`, `matmul`, SVD, QR** | `distrib_la` (`plan`, `eigh_local`, `svd_local`, `solve_local`, `matmul`, `panel_matmul`, `gemm_plan`, `chol_qr2`, `polar_factor`, `plan_subspace`, `decide_route`, `checked_program`) | Tiles `P('x','y')` or stacks `P(None,'x','y')`; never raw `jnp.linalg.eigh` | [`distrib_la` API](../services/distrib_la/api.md) · [Dense LA](dense_linear_algebra.md) |
| **Project centroid operator to band block `ψ† O ψ`** | `common.contract_bands.contract_bands_block_reshard` | `O` at `P(None,None,'x',None,'y')` → `(nk, m, n)` at `P(None,'x','y')` | [Band projection](../dev/staged_reshard_primitive.md) |
| **Placement-independent floating sums** | `lxkit.ordered_psum` / `ordered_psum_scatter` / `ordered_sum` / `ordered_norm` | Inside `shard_map` (or global `ordered_sum`); bitwise across rings | [Determinism](determinism.md) |
| **Stage host arrays without hidden all-gather** | `lxkit.device_put_process_local` (`_cached`, `_tiles`), `common.device_index`, `common.host_read.host_tree` | Zero-collective process-local placement; never raw `jax.device_put` | [Host–device sync](host_device_sync.md#placement-cache) |
| **Host/disk q-spills, reshards & rank-0 I/O** | `common.collectives` (`QSpillBase`, `QHostSpill`, `AsyncQHostWriter`, `stream_q_host_subtile_4d`, `to_transpose_partner`, `transpose_xy`, `all_gather_processes`, `barrier`, `rank0_read`, `rank0_atomic_file_transaction`); `common.staged_reshard` | `<= 512 MiB` PJRT strip cap, `is_q_spill` duck-typing, 1× shard reshards | [Async offload ref](gw_async_offload_gantt.md) · [Host–device sync](host_device_sync.md#stage-sync) |
| **IBZ/BZ symmetry maps, TRS check & unfolds** | `symmetry_maps` (`SymMaps`, `cached_density_symmetry_check`, `resolve_qgrid_symmetry`, `unfold_isdf_operator`, `unfold_psi`, `star_broadcast`, `fft_grid_pullback_perm`) | `unfold_isdf_operator` keeps 1× tile on `P(None,'x','y')` | [`symmetry_maps`](../services/symmetry_maps.md) · [Symmetry register](symmetry_register.md) |
| **Bare/truncated Coulomb `v(q+G)` & `q→0` heads** | `vcoul` (`CoulombGeometry.from_wfn`, `get_kernel`, `v_qG_table`, `q0_average`, `slab_minibz_photon_cubature`, `lr_channels`) | 3D bulk (LLL mini-BZ Voronoi) / 2D slab / 0D box | [`vcoul`](../services/vcoul.md) |
| **Minimax / Laplace / Matsubara / Σ-box quadrature** | `minimax` (`serve`, `analytic_box_rule`, `response_group_rules`, `response_laplace_rule`, `matsubara_response_rule`, `damped_*_rule`) | Zero-SciPy certified host rules | [`minimax`](../services/minimax.md) |
| **Padding, fixed tiles, compile cache & memory admission** | `runtime.padding`, `runtime.tiles.TILE_BYTES`, `runtime.aot_memory`, `common.jax_compile_cache.compile_ahead`, `lxkit.memory`, `common.memory_plan` | `PaddedAxis` receipts, 1 GiB fixed tile, warn-and-run admission | [Padding](padding.md) · [Memory model](memory-model.md) · [Compilation](compilation.md) |

---

## Key Recipes & Domain Notes

### 1. WFN → `ρ(r)` → `ρ(G)` (2-D mesh canonical pattern) {#wfn-charge-density}

Shared by one-shot Hartree, QSGW density rebuilds, and centroid metric builds
(zero redundant `WFN.h5` reads; `1` `ordered_psum` across the k-grid):

```python
from common.wfn_layout import band_sphere_spec
from gw.hartree import star_wedge_kspec, wedge_density_occupations
from gw.qsgw_density import rho_from_wfns, rho_r_to_G
from symmetry_maps import SymMaps
from wfn_loader import WfnLoader

wfn = WfnLoader(wfn_path, mesh=mesh_xy)
sym = SymMaps(wfn)
k_spec, _, _ = star_wedge_kspec(wfn, sym)
nb_occ = int(wfn.physical_density_band_stop)
psi_G = wfn.load(bands=(0, nb_occ), k=k_spec, sharding=band_sphere_spec())
box_index = wfn.box_index_dev(k=k_spec, mesh=mesh_xy)
occ, kweights = wedge_density_occupations(wfn, sym, k_spec, nb_occ, nb_occ)
sym_perm = sym.fft_grid_pullback(sym.active_symmetry_rows, tuple(int(s) for s in wfn.fft_grid))
rho_r = rho_from_wfns(psi_G, occ, kweights, mesh=mesh_xy, box_index=box_index, fft_grid=wfn.fft_grid,
                      cell_volume=float(wfn.cell_volume), spin_degeneracy=float(wfn.occupation_state_capacity),
                      sym_perm=sym_perm)
rho_G = rho_r_to_G(rho_r, mesh=mesh_xy)
```

### 2. Collective HDF5 & ephemeral rank-local scratch {#slab-io}

- Use `SlabIO(path, mode='w'|'a'|'r', mesh=mesh_xy, expected_bytes=...)` with
  `create_dataset(..., early_alloc=True)`, `write_slab(..., async_contig=True)`,
  and `SlabIO.open_prefetch(...)` — never open one path concurrently with `h5py`
  and `SlabIO` (`file_io.hdf5_owner` refuses), and never write raw `pread`/`pwrite`
  outside `src/file_io/`.
- Ephemeral `O(1)`-in-$N_q$ spills (`QDiskSpill`, `ZDiskSpill`, `DiskPoleStore`)
  share `RankLocalScratchFile` (`unlink_on_open=True`, `agree_io_error`). Use
  `rank0_read` and `rank0_atomic_file_transaction` for rank-0 metadata/commits.

### 3. Spatial FFTs, `SphereBoxPlan`, & k-convolutions {#ffts-kconv}

- All wavefunction G-sphere↔FFT-box and off-grid transforms route through
  `common.sphere_fft.SphereBoxPlan` (zero-sentinel gather + pruned 3D IFFT /
  ES-NUFFT; sealed by `test_wfn_fft_centralization_lint.py`).
- Inside `shard_map`, call `local_{i,}fftn3` (box axes replicated); support-restricted
  transforms use `LocalFourierPlan`; k-axis convolutions use `ffi.fft` modes 0–11
  ([kconv](kconv.md)). Never call `jnp.fft.*` in stage kernels.

### 4. Dense linear algebra (`distrib_la`) {#distrib-la}

Import only from top-level `distrib_la`: `plan(op, mesh_xy, ...)` (`eigh`,
`potrf`, `solve_lu`, trace-safe `donate=False` default with `A is B` guard),
`decide_route` / `analytic_op_bytes`, `checked_program`, local wrappers
(`eigh_local`, `svd_local`, `solve_local`), 2-D SUMMA (`matmul`, `panel_matmul`,
`gemm_plan`), `chol_qr2`, `polar_factor`, `plan_subspace`, and face helpers
(`ensure_sharding`, `hermitian_part`).

### 5. Collectives, placement & reshards {#collectives-reshard}

Use `lxkit.ordered_psum` / `ordered_psum_scatter` for floating sums (raw `psum`
only with `# exact-reduce: <reason>`), `device_put_process_local` (`_cached`,
`_tiles`) for H2D, `common.staged_reshard` for 1×-memory reshards, `transpose_xy`
/ `to_transpose_partner` for 2-D face transposes, `is_q_spill` / `view_q_spill_rows`
for spill duck-typing, and `host_tree` / `barrier` for control sync.

### 6. Symmetry (`symmetry_maps`) {#symmetry}

- `SymMaps(wfn)` builds `kq_map`/`kqfull_map` lazily; measure TRS via
  `cached_density_symmetry_check(wfn)`.
- Keep band-index unfolds (`star_broadcast`) distinct from centroid-operator
  unfolds (`unfold_isdf_operator`, `QirrOperator`) and wavefunction unfolds
  (`unfold_psi`, `fft_grid_pullback_perm`).
- **Translation unit rule:** `SymMaps.translations` stores raw BGW `tnp = 2π·τ`;
  G-space uses `tnp` undivided, while real-space `orbit_syms` divides by `2π`.

### 7. Coulomb (`vcoul`), 8. Minimax (`minimax`), 9. Runtime & memory {#vcoul}

<a id="minimax"></a>
<a id="runtime-memory"></a>
- **`vcoul`:** `CoulombGeometry.from_wfn` + `get_kernel(sys_dim)` + `v_qG_table`
  + `q0_average` (exact 2D slab polygon; LLL-reduced 3D mini-BZ Voronoi + exact
  `math.erf` `bulk_3d_lr` sphere) + `lr_channels`.
- **`minimax`:** zero-SciPy `serve`, `response_group_rules`,
  `response_laplace_rule`, `matsubara_response_rule`, `analytic_box_rule`,
  `damped_*_rule`.
- **Runtime & memory:** `runtime.padding` (`PaddedAxis`, producers pad / consumers
  strip), `runtime.tiles.TILE_BYTES` (`1 GiB`), `runtime.aot_memory.compiled_price`,
  `common.jax_compile_cache.compile_ahead`, `lxkit.memory` (`admit`/`room`/`book`),
  `common.memory_plan`, `common.input_preflight`.

---

## Implemented vs not yet implemented boundary {#implemented-boundary}

| Capability | Status | Exact reality / boundary |
|---|---|---|
| **2-D mesh WFN load + `ρ(r)` / `ρ(G)` / `V_H(r)`** | **Implemented** | `WfnLoader.load` → `rho_from_wfns` → `rho_r_to_G` / `hartree_potential_from_rho` ([§1](#wfn-charge-density)) |
| **ISDF-free (real-space plane-wave) GW** | **Implemented (opt-in)** | `python -m gw.plane_wave_pipeline` ([Real-space GW](plane_wave_gw_stages.md)) |
| **Route-G 3-tier streaming, 1-$q$ Class II & 2D sub-tile Class I** | **Implemented (automatic)** | 3-tier `plan_zeta_route_g`, `1× psi_parent`, `SubTile2DGrid` `"axis"` `χ₀`/`Σ_c`/`Σ_x`, `RankLocalScratchFile` (`QDiskSpill`, `ZDiskSpill`, `DiskPoleStore`/`DiskPoleSource`), `SlabIO.open_prefetch` ([GW/BSE Gantt](gw_pipeline_gantt.md)) |
| **Distributed 3-D spatial FFT (box split across ranks)** | **Not implemented** | 3-D spatial FFTs keep box axes replicated (`None`) and shard batch axes |
| **Non-square 2-D meshes (`p_x != p_y`) or idle ranks** | **Refused by policy** | `resolve_mesh` refuses non-square `P` ([decisions](decisions.md)) |
| **Pure-JAX fallback for SlabIO, kconv, or distributed LA** | **Not implemented (by design)** | Native FFI pair is mandatory at every `P`, including `P = 1` ([Installation](../installation/index.md)) |
| **True JAX gather-to-root / generic `shard_map` wrapper / runtime autotune** | **Absent by design** | Use `gather_indexed_blocks_to_owner`, named `staged_reshard` primitives, and deterministic `GEMM_CROSSOVER` |
| **CUDA graph capture across FFI / streaming `mtxel_sweep` to SlabIO / Freivalds `psum_scatter_checked`** | **Not implemented / unwired** | FFI calls end CUDA graphs; `mtxel_sweep` keeps `(nk, c, nb²/P)` resident; `psum_scatter_checked` exists unwired |

---

## Static AST lint gates (checked before push) {#lint-gates}

Run `bash tools/release_check.sh` (auto-discovers all **30** `tools/lint/test_*.py`
suites; every gate runs standalone with plain Python):

- **Layering & services (4):** `test_layering.py`, `test_runtime_first.py`, `test_runtime_cli_imports.py`, `test_crossfile_requests.py`.
- **Startup, compile & solver hygiene (4):** `test_startup_hygiene_lint.py`, `test_compile_hygiene_lint.py`, `test_no_device_array_global_caches.py`, `test_solver_and_error_hygiene_lint.py`.
- **Collectives, I/O, spill, RAM/FS & memory invariants (14):** `test_collective_determinism_lint.py`, `test_host_transfer_chunking_lint.py`, `test_hdf5_slab_io_hygiene.py`, `test_spill_and_backend_hygiene_lint.py` (Rules 9A–9E: `QSpillBase` duck-typing, backend vendor checks, PHDF5 `has_side_effect=True`, `COMMIT_STATE=1` / `amortized_slab_accumulation`), `test_no_raw_device_put.py`, `test_no_replicated_nb2.py`, `test_numpy_mixed_indexing_lint.py`, `test_mesh_divisibility_lint.py`, `test_ram_fs_agreement_lint.py`, `test_thread_collective_safety_lint.py`, `test_collective_temp_and_slice_lint.py`, `test_chunk_scaling_lint.py`, `test_delete_aliasing_lint.py`, `test_hardcoded_cap_and_headroom_lint.py`.
- **Kernels & FFTs (4):** `test_eigh_owner.py`, `test_linalg_flag_forwarding.py`, `test_fft_shardmap_context.py`, `test_wfn_fft_centralization_lint.py` (Rules 1–3: `SphereBoxPlan` centralization, zero complex `.at` G-scatters, zero direct-DFT phase GEMMs).
- **Config, arity & docs (4):** `test_env_grammar.py`, `test_env_registry.py`, `test_nested_call_arity.py`, `test_docs_register.py`.
