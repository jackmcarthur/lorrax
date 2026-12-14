# Support-module capability & recipe index ("Copy, Don't Re-Implement")

**Rule.** Before writing any distributed I/O, FFT, collective, dense solve,
wavefunction loader, charge-density build, symmetry unfold, Coulomb kernel,
frequency quadrature, or memory planner, check this index. Every routine listed
here is 2-D square-mesh native (`P = p × p`, axes `('x', 'y')`), 3-leg portable
(CUDA / ROCm / CPU), and compliant with LORRAX's static AST lint gates
([§ Static gates](#lint-gates)). All standalone services must be imported
through their top-level package only (`import distrib_la`, never
`distrib_la.<submodule>`; gated by `tools/lint/test_layering.py`).

## Quick-lookup task → routine matrix {#task-matrix}

| If you need to… | Canonical import & entry point | Verified source | Mesh / sharding contract | Owning doc |
|---|---|---|---|---|
| **Initialize runtime, MPI/NCCL, compile cache & 2-D mesh** | `runtime.initialize_communicator_stack()` | `src/runtime/__init__.py:1934` | Square `('x','y')` mesh; call once before `import jax` | [Startup](startup_environment.md#startup-order) |
| **Load `WFN.h5` ψ(G) onto 2-D mesh** | `wfn_loader.WfnLoader.load` + `common.wfn_layout.band_sphere_spec()` | `services/wfn_loader/src/wfn_loader/loader.py:1891` · `src/common/wfn_layout.py:35` | `(nk, nb, ns, ngkmax)` at `P(None, ('x','y'), None, None)` | [`wfn_loader`](../services/wfn_loader.md) |
| **Compute real-space & G-space charge density `ρ(r)` / `ρ(G)`** | `gw.qsgw_density.rho_from_wfns` → `rho_r_to_G` (or `gw.hartree.hartree_potential_from_rho`) | `src/gw/qsgw_density.py:835,1090` · `src/gw/hartree.py:232,518` | Input `band_sphere_spec()`, output `ρ(r)`/`ρ(G)` replicated `P()` via 1 `ordered_psum` | [Direct Hartree](../theory/hartree.md) |
| **Sample WFNs at ISDF centroids `ψ(r_μ)`** | `common.wfn_transforms.load_centroids_band_chunked` / `gflat_to_rmu` | `src/common/wfn_transforms.py:2871,919` | `PSI_NMU_SPEC = P(None,'x',None,'y')`, `PSI_MUN_SPEC = P(None,None,'x','y')` | [Face-ψ ζ fit](zeta_fit_face_psi_cct.md) |
| **Compute distributed band matrix elements `⟨mk\|O\|nk⟩`** | `common.mtxel_sweep.sweep_matrix_elements` | `src/common/mtxel_sweep.py:1599` | Input `band_sphere_spec()`, output `(nk, nb, nb)` at `P(None,'x','y')` | [Memory model](memory-model.md#large-band-matrix-element-sweeps) |
| **Read / write sharded HDF5 tensors** | `file_io.slab_io.SlabIO` (`write_slab`, `read_slab`, `read_multi`, `StreamedBank`) | `src/file_io/slab_io.py:43` | Any `PartitionSpec` on `mesh_xy`; auto-clips/pads; collective PHDF5 FFI | [SlabIO](slab_io.md) |
| **Read `zeta_q.h5` slabs** | `zeta_loader.ZetaLoader` (`read_zeta_G_slab`, `probe_zeta_file`) | `services/zeta_loader/src/zeta_loader/__init__.py:16` | `(Q, μ, ngkmax)` at `P(None, ('x','y'), None)` | [`zeta_loader`](../services/zeta_loader.md) |
| **Run shard-local 3-D spatial FFTs** | `common.fft_helpers.local_ifftn3` / `local_fftn3` / `make_sharded_{i,}fftn_3d` | `src/common/fft_helpers.py:56,75,84,166` | Box axes `(-3,-2,-1)` replicated (`None`); batch axes sharded; never raw `jnp.fft.*` | [FFI layer](ffi_layout.md#kernel-operations) |
| **Run support-restricted sphere↔box DFT** | `common.fourier_plan.LocalFourierPlan` | `src/common/fourier_plan.py:187` | Local inside `shard_map`; static `GEMM_CROSSOVER` (CUDA/ROCm FFI, XLA CPU) | [FFI layer](ffi_layout.md) |
| **Run k-axis FFTs & convolutions (Modes 0–11)** | `common.fft_helpers` / `ffi.fft` (`make_kconv_klead_unfold` [7], `make_kconv_lorentz_unfold` [8], `make_kfft_klead_unfold` [9], `make_kconv_chi_unfold` [11], `get_donated_kfft_kminor`) | `src/common/fft_helpers.py:137,196` · `src/ffi/fft.py:2794,2977,3091,3396` | Flat-k `(nk, *trail)` with k replicated, `(μ, ν)` at `('x','y')` | [k-convolution](kconv.md) |
| **Distributed/batched `eigh`, `potrf`, `solve_lu`, `matmul`, SVD, QR** | `distrib_la.plan`, `eigh_local`, `svd_local`, `solve_local`, `matmul`, `panel_matmul`, `gemm_plan`, `chol_qr2`, `polar_factor`, `plan_subspace`, `decide_route` | `services/distrib_la/src/distrib_la/__init__.py:19` | Tiles at `P('x','y')` or stacks at `P(None,'x','y')`; route via `decide_route` | [`distrib_la` API](../services/distrib_la/api.md) · [Dense LA](dense_linear_algebra.md) |
| **Project centroid operator to band block `ψ† O ψ`** | `common.contract_bands.contract_bands_block_reshard` | `src/common/contract_bands.py:1` | `O` at `P(None,None,'x',None,'y')` → `(nk, m, n)` at `P(None,'x','y')` | [Band projection](../dev/staged_reshard_primitive.md) |
| **Placement-independent floating sums** | `lxkit.ordered_psum` / `ordered_psum_scatter` / `ordered_sum` / `ordered_norm` | `services/lxkit/src/lxkit/collectives.py:155,278,382,442` | Inside `shard_map` (or global `ordered_sum`); rank-ordered bits | [Determinism](determinism.md) |
| **Stage host arrays without hidden all-gather** | `lxkit.device_put_process_local` (`_cached`, `_tiles`), `common.device_index.device_index`, `common.host_read.host_tree` | `services/lxkit/src/lxkit/placement.py:18,77,111` · `src/common/device_index.py:21` · `src/common/host_read.py:14` | Process-identical host data → `NamedSharding(mesh, spec)` with 0 collectives | [Host–device sync](host_device_sync.md#placement-cache) · [`device_put`](../dev/device_put_hidden_allgather.md) |
| **Volume-preserving staged reshards & sharded permutes** | `common.staged_reshard` (`face_to_batch_reshard`, `batch_to_face_reshard`, `band_to_product_r_reshard`, `permute_sharded_axis`, `shard_local_slice_pad`, `shard_local_update`) | `src/common/staged_reshard.py:182,301,382,525,592,634` | 1× shard residency per rank; zero GSPMD replicate-then-slice | [Memory model](memory-model.md#routes) |
| **Process gathers, host spills & atomic rank-0 I/O** | `common.collectives` (`all_gather_processes`, `gather_to_host`, `spill_to_host`, `restore_from_host`, `transpose_xy`, `barrier`, `rank0_read`, `rank0_atomic_file_transaction`) | `src/common/collectives.py:212,594,679,841,896,1601,1764` | Host KV store for ≤ 64 KiB gathers/barriers; zero-collective local host spill | [Host–device sync](host_device_sync.md#stage-sync) |
| **IBZ/BZ symmetry maps, TRS check & unfolds** | `symmetry_maps` (`SymMaps`, `cached_density_symmetry_check`, `resolve_qgrid_symmetry`, `unfold_isdf_operator`, `unfold_psi`, `star_broadcast`, `fft_grid_pullback_perm`) | `services/symmetry_maps/src/symmetry_maps/__init__.py:51` | `unfold_isdf_operator` keeps 1× tile on `P(None,'x','y')` | [`symmetry_maps`](../services/symmetry_maps.md) · [Symmetry register](symmetry_register.md) |
| **Bare/truncated Coulomb `v(q+G)` & `q→0` heads** | `vcoul` (`CoulombGeometry.from_wfn`, `get_kernel`, `v_qG_table`, `q0_average`, `slab_minibz_photon_cubature`, `lr_channels`) | `services/vcoul/src/vcoul/__init__.py:20` | 3D bulk / 2D slab / 0D box; pure NumPy/JAX math | [`vcoul`](../services/vcoul.md) |
| **Minimax / Laplace / Matsubara / Σ-box quadrature** | `minimax` (`serve`, `analytic_box_rule`, `response_group_rules`, `response_laplace_rule`, `matsubara_response_rule`, `damped_*_rule`) | `services/minimax/src/minimax/__init__.py:1` | Certified host rules; lazy SciPy import | [`minimax`](../services/minimax.md) |
| **Axis padding, streaming tiles, compile cache & memory admission** | `runtime.padding`, `runtime.tiles.TILE_BYTES`, `runtime.aot_memory.compiled_price`, `common.jax_compile_cache.compile_ahead`, `lxkit.memory` (`admit`, `room`, `book`) | `src/runtime/padding.py:153,537` · `src/runtime/tiles.py:19` · `src/runtime/aot_memory.py:831,927` · `services/lxkit/src/lxkit/memory.py:703,740` | `PaddedAxis` receipts; 1 GiB fixed streaming tile; warn-and-run admission | [Padding](padding.md) · [Memory model](memory-model.md) · [Compilation](compilation.md) |

---

## 1. Load WFNs onto 2-D mesh & compute real-space / G-space charge density {#wfn-charge-density}

**Fastest verified canonical path** (shared by one-shot Hartree, QSGW density
rebuilds, and centroid metric construction — zero redundant `WFN.h5` reads and
one rank-ordered reduction across the whole k-grid):

1. **Star-wedge selection & occupations**: `gw.hartree.star_wedge_kspec`
   (`src/gw/hartree.py:399`) and `gw.hartree.wedge_density_occupations`
   (`src/gw/hartree.py:365`) select one WFN row per symmetry orbit and exact
   star weights.
2. **Band-sharded `ψ(G)` load onto the 2-D mesh**: `wfn_loader.WfnLoader.load`
   (`services/wfn_loader/src/wfn_loader/loader.py:1891`) with
   `sharding=common.wfn_layout.band_sphere_spec()` (`src/common/wfn_layout.py:35`
   → `P(None, ('x', 'y'), None, None)`, shape `(nk, nb_pad, ns, ngkmax)`) and
   device-cached sphere index `wfn.box_index_dev(k=k_spec, mesh=mesh)`
   (`loader.py:1304`). Both `eager` and collective PHDF5 backends produce
   bit-identical shards.
3. **Real-space `ρ(r)` scan (`shard_map` + `lax.scan` + `local_ifftn3` + 1 `ordered_psum`)**:
   `gw.qsgw_density.rho_from_wfns` (`src/gw/qsgw_density.py:835`) scatters each
   rank's local bands into the FFT box (`_box_kernel`), runs
   `common.fft_helpers.local_ifftn3(box, axes=(-3, -2, -1), norm="ortho")`
   inside `shard_map` (`qsgw_density.py:773`), chunks local bands against
   `runtime.tiles.TILE_BYTES` (`density_band_chunk`, `:532`), sums over k in a
   single `lax.scan`, executes **one** `lxkit.ordered_psum(..., ('x', 'y'))`
   (`:820`), and enforces space-group pullback symmetrization (`symmetrise_density`,
   `:361`) on reduced k-sets. Supports unrotated (`U=None`, `local` route: 0
   collectives inside the scan), QP-rotated (`U` at `P(None,'x','y')`,
   `g_split` / `band_2d`), per-k spin density matrices (`per_k=True`,
   `return_spin_density_matrix=True` — used by
   `centroid.sampling_metric.build_feature_metric_diagonal`,
   `src/centroid/sampling_metric.py:316`), and 4-current (`include_dirac_current=True`).
4. **G-space `ρ(G)` & Hartree potential `V_H(r)`**:
   - Full FFT box `ρ(G)`: `gw.qsgw_density.rho_r_to_G(rho_r, mesh=mesh)`
     (`src/gw/qsgw_density.py:1090`, calls `make_sharded_fftn_3d(..., P(None,None,None), norm='backward')`).
   - Hartree potential `V_H(r)` (with charge-normalization & energy checks):
     `gw.hartree.hartree_potential_from_rho` (`src/gw/hartree.py:232`, calls
     `make_sharded_fftn_3d(..., P(), norm='ortho')` → `psp.dft_operators.poisson_potential_from_rhoG`),
     or end-to-end `gw.hartree.direct_field_matrices` (`src/gw/hartree.py:518`)
     with single-slot host-spill reuse (`retain_occupied_psi_G`, `:99`).
5. **Centroid-sampled faces `ψ(r_μ)`** (when you need ISDF centroid faces
   instead of full-grid `ρ`): `common.wfn_transforms.load_centroids_band_chunked`
   (`src/common/wfn_transforms.py:2871`) streams band tiles through
   `gflat_to_rmu` (`:919`) directly onto `PSI_NMU_SPEC = P(None,'x',None,'y')`
   and `PSI_MUN_SPEC = P(None,None,'x','y')` (or `faces='cand'` at
   `P(None,None,None,('y','x'))`).

### Copy-ready 10-line pattern (2-D mesh WFN → `ρ(r)` → `ρ(G)`)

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
psi_G = wfn.load(bands=(0, nb_occ), k=k_spec, sharding=band_sphere_spec())  # P(None,('x','y'),None,None)
box_index = wfn.box_index_dev(k=k_spec, mesh=mesh_xy)
occ, kweights = wedge_density_occupations(wfn, sym, k_spec, nb_occ, nb_occ)
sym_perm = sym.fft_grid_pullback(sym.active_symmetry_rows, tuple(int(s) for s in wfn.fft_grid))
rho_r = rho_from_wfns(psi_G, occ, kweights, mesh=mesh_xy, box_index=box_index, fft_grid=wfn.fft_grid,
                      cell_volume=float(wfn.cell_volume), spin_degeneracy=float(wfn.occupation_state_capacity),
                      sym_perm=sym_perm)                                    # replicated float64 (nx,ny,nz)
rho_G = rho_r_to_G(rho_r, mesh=mesh_xy)                                     # replicated complex128 (nx,ny,nz)
```

---

## 2. Collective HDF5 I/O (`SlabIO` & `StreamedBank`) {#slab-io}

- **Sharded datasets**: `file_io.slab_io.SlabIO(path, mode='w'|'a'|'r', mesh=mesh_xy)`
  (`src/file_io/slab_io.py:43`). Pre-create with `create_dataset(name, shape=logical_shape, dtype=...)`,
  write/read hyperslabs directly from/to sharded `jax.Array`s with `write_slab`,
  `read_slab(..., partition_spec=spec)`, batched `read_multi(requests, partition_spec=spec)`,
  or multi-window `read_slabs`. Never materialize a whole global tensor on host.
  Emulated single-process multi-CPU meshes automatically use `_SerialBackend`.
- **Per-rank streamed scratch**: `file_io.slab_io.StreamedBank` (`src/file_io/_slab_io_rank.py`)
  streams large response banks to host RAM or per-rank files with quota fallback.
- **Metadata & atomic commits**: never open one path concurrently with `h5py` and
  `SlabIO` (`file_io.hdf5_owner` refuses). Use `common.collectives.rank0_read`
  (`src/common/collectives.py:1601`) for rank-0 metadata reads broadcast over the
  host KV store, and `rank0_atomic_file_transaction` /
  `collective_atomic_file_transaction` (`:1764,1798`) for staging + validate +
  atomic `os.replace`.
- **Zeta store**: `zeta_loader.ZetaLoader(path, mesh=mesh_xy)` (`read_zeta_G_slab`
  collective at `P(None, ('x','y'), None)`; `read_zeta_G_local` non-collective;
  `probe_zeta_file` JAX-free).

---

## 3. 3-D FFTs, `LocalFourierPlan` & k-space convolutions {#ffts-kconv}

- **Spatial 3-D boxes** (`src/common/fft_helpers.py`):
  - Inside an existing `shard_map`: call `local_ifftn3(x, axes=(-3,-2,-1), norm=...)`
    (`:56`) or `local_fftn3` (`:75`). Gated by `tools/lint/test_fft_shardmap_context.py`.
  - Auto-partitioned callers: `make_sharded_ifftn_3d(mesh, spec, spec, norm=...)`
    (`:84`) and `make_sharded_fftn_3d` (`:166`). Box axes must be `None` in `spec`.
- **Restricted-support sphere↔box DFT**: `common.fourier_plan.LocalFourierPlan`
  (`src/common/fourier_plan.py:187`) fuses embed + transform + restrict via static
  `GEMM_CROSSOVER` (CUDA `lorrax_fourier_plan_mathdx`, ROCm `lorrax_fourier_plan_rocm`,
  XLA FFT on CPU). Supports cylinder plane-gather (`in_gather=`).
- **k-axis transforms & convolutions** (`src/common/fft_helpers.py:196`, router in
  `src/ffi/fft.py`; full mode table in [k-convolution](kconv.md)):
  - **Mode 7** (`make_kconv_klead_unfold`, `src/ffi/fft.py:2794`): Σ(τ) = G ⋆ W
    with parent-k Green unfold on load.
  - **Mode 8** (`make_kconv_lorentz_unfold`, `:2977`): four-current bispinor Σ
    unfold + vertex contraction.
  - **Mode 9** (`make_kfft_klead_unfold`, `:3091`): W / V wedge IFFT from
    irreducible q parents to R space.
  - **Mode 11** (`make_kconv_chi_unfold` / `make_kconv_chi_vertex`, `:3396,3403`):
    χ₀(τ) pair convolution with parent unfold on load.
  - **Modes 1, 6, 10** (`make_fused_conv_kparent`, `make_fused_conv_kplane`,
    `make_plane_fft_gather`): ζ-fit pair Gram & plane transforms.
  - **Modes 2, 3, 4, 5**: k-leading (`make_kconv_klead`, `make_flat_k_fftn` /
    `make_flat_k_ifftn`, `make_local_flat_k_fftn`) and k-minor
    (`make_kconv_kminor`, memoized input-donating `get_donated_kfft_kminor`,
    `src/common/fft_helpers.py:137`).
  - **Never** call `jnp.fft.*` directly in a stage kernel.

---

## 4. Distributed & batched linear algebra (`distrib_la`) {#distrib-la}

Import everything from top-level `distrib_la` (`services/distrib_la/src/distrib_la/__init__.py`):

- **Planned distributed / batched factorizations**:
  `plan(op, mesh_xy, backend='auto', n=None, batched_route=None, budget_bytes=None)`
  (`plan.py:2200`) for `op ∈ {"eigh", "potrf", "solve_lu"}`.
  - Single tile `P('x','y')`: `p(A)`; stack `P(None,'x','y')`: `p.batched(A_stack)`
    (automatically picks `ROUTE_BATCH_RESHARD`, `ROUTE_BACKEND_BATCHED` — cuSOLVERMp /
    ELPA batched eigh with async device `infos`, or `ROUTE_SCAN`).
  - Unified byte-driven route decision across CUDA/ROCm/CPU:
    `decide_route` (`plan.py:546`) + `analytic_op_bytes`.
  - Wrap checked dense solves in `distrib_la.checked_program` so no host callback
    forces a per-call host round trip.
- **Local dense primitives** (never call `jnp.linalg.eigh` directly — gated by
  `tools/lint/test_eigh_owner.py`): `eigh_local` (`local_eigh.py:352`),
  `svd_local` / `lstsq_local` (`local_svd.py:27`), `solve_local` /
  `lu_solve_local` / `tri_solve_local` (`local_lu.py:176`),
  `solve_nonnegative_quadratic`.
- **Distributed GEMM & SUMMA panels**:
  - `matmul(A, B, ..., mesh=mesh_xy)` (`matmul.py:265`) for rank-2 / batched rank-3 face products.
  - `panel_matmul(a, b, mesh=mesh_xy, panel_bytes=TILE_BYTES)` (`_panel_matmul.py:99`) & `batch_gram`:
    2-D SUMMA inside `shard_map` / `jit`, keeping operands at `O(1/P)` per rank.
  - `gemm_plan(mesh_xy, m=..., k=..., n=..., nq=..., dtype=..., enable_active_range=True)`
    (`matmul_plan.py:510`): trace-safe planned GEMM with device-bounds `active_range`
    (NVRTC DMMA on CUDA, hipRTC MFMA on ROCm — zero host syncs).
- **QR, SVD, Polar & Subspace**:
  - `chol_qr2` / `batched_chol_qr2` / `distributed_chol_qr2` (`chol_qr.py:57,192,405`),
    `batched_gram_right_svd`, `batched_hermitian_subspace_eigh`.
  - `polar_factor` / `plan_polar_factor` / `leading_eigenvectors` (`polar.py:1285`).
  - `plan_subspace` / `plan_local_subspace` / `plan_orthogonalization`
    (`subspace.py:499`, `active_subspace.py`) — fixed-capacity Davidson/CGS2 with
    device-side descriptors (`NATIVE_HANDLERS = "devsize"` on both CUDA and ROCm).
  - `project_out`, `column_norms`, `replicated_gram` (flattened-mesh column panels).
- **Face-pinned glue & band projection**:
  - `ensure_sharding`, `hermitian_part`, `hermitian_block`, `join_columns`, `on_face`
    keep face-sharded arrays on `P(None,'x','y')` without accidental replication.
  - `common.contract_bands.contract_bands_block_reshard` (`src/common/contract_bands.py:1`):
    `ψ_L† O ψ_R` onto `P(None,'x','y')` (`face`, `axis`, or `legacy` layouts) using
    `ordered_psum_scatter`.

---

## 5. Mesh collectives, determinism & resharding {#collectives-reshard}

- **Rank-ordered floating reductions** (required by `tools/lint/test_collective_determinism_lint.py`):
  `lxkit.ordered_psum(x, axis_name)` (`services/lxkit/src/lxkit/collectives.py:278`),
  `lxkit.ordered_psum_scatter(x, axis_name, scatter_dimension=..., tiled=True)` (`:155`),
  `lxkit.ordered_sum`, `lxkit.ordered_norm` (all re-exported from `common.collectives`).
  Raw `lax.psum` / `lax.psum_scatter` / `lax.pmean` is allowed **only** with
  `# exact-reduce: <reason>` for integers, disjoint owners, or zero warmups.
- **Process-local H2D placement** (required by `tools/lint/test_no_raw_device_put.py`):
  - `common.collectives.device_put_process_local(host_arr, NamedSharding(mesh, spec))`
    (`services/lxkit/src/lxkit/placement.py:18`): zero collectives, no `O(P)` all-gather.
  - `device_put_process_local_cached(small_host, sharding)` (`:111`): bounded 8 MiB/dev
    LRU for repeated ≤ 64 KiB control operands (never donate!).
  - `device_put_process_tiles(shape, sharding, tile_fn)` (`:77`): builds only local shards.
  - `common.device_index.device_index(mesh_xy, i)` (`src/common/device_index.py:21`):
    replicated `int32` scalars cached per `(mesh_xy, i)` with 0 XLA compiles.
  - `common.collectives.replicate_to_mesh(host_arr, mesh_xy)` (`src/common/collectives.py:648`).
- **Host reads, gathers, spills & barriers** (`src/common/collectives.py`, `src/common/host_read.py`):
  - `all_gather_processes(x, tiled=False)` (`:841`): different value per process; uses
    the host KV store for ≤ 64 KiB host records (zero GPU collectives/compiles).
  - `gather_to_host(x)` (`:896`): ONE global `jax.Array` → host (zero collectives when
    already addressable or `is_fully_replicated`).
  - `common.host_read.host_tree(tree)` (`src/common/host_read.py:14`): packs multiple
    small replicated device arrays into one D2H read.
  - `spill_to_host(arr)` / `restore_from_host(spill)` (`:594,632`): zero-collective
    local-shard HBM offload with immediate `.delete()`.
  - `transpose_xy(x, mesh)` / `to_transpose_partner(t, p)` (`:679,707`): single-tile
    `ppermute` transpose of `P(...,'x','y')`.
  - `barrier(name)` (`:212`): host coordination-service barrier (never swallows errors).
- **Volume-preserving staged reshards** (`src/common/staged_reshard.py`):
  `face_to_batch_reshard` (`:525`), `batch_to_face_reshard` (`:592`),
  `band_to_product_r_reshard` (`:182`), `permute_sharded_axis` (`:634`),
  `permute_sharded_operator` (`:677`), `shard_local_slice_pad` (`:301`),
  `shard_local_update` (`:382`). Every intermediate stays 1× shard size.

---

## 6. IBZ symmetry maps, unfolding & TRS checks (`symmetry_maps`) {#symmetry}

- **Master table & TRS verdict**:
  - `sym = symmetry_maps.SymMaps(wfn)` (`services/symmetry_maps/src/symmetry_maps/maps.py:2491`):
    canonical IBZ⇄full-BZ tables (`kq_map`, `kqfull_map` built lazily on first access).
  - `cached_density_symmetry_check(wfn)` (`density_symmetry_check.py:1095`): measures
    2c TRS (cached via `wfn-trs-stamp-v2`, KV-store gathers); never infer TRS from flags.
  - `resolve_qgrid_symmetry` (`orbit_syms.py:1586`) + `build_qgrid_trs_policy`
    (`qgrid_trs.py`): single q-axis IBZ/full-BZ and Θ-projection decision.
- **Unfolding (two distinct families — never confuse them)**:
  - *Band-index objects* (`Σ`, `V_H`, `U_qp`): `star_select`, `star_broadcast`
    (`maps.py:3713`), `unfold_file_wedge_to_full_bz`, `unfold_star_wedge_to_full_bz`,
    `reduce_full_bz_to_file_wedge`.
  - *Centroid-indexed operators* (`V_q`, `W_q`, `χ₀`, `ζ`): `unfold_isdf_operator`
    (`maps.py:355`, 1× tile residency on `P(None,'x','y')`, traced table operands),
    `unfold_isdf_one_leg`, `QirrOperator` / `device_load_tables` (`unfold_load.py`),
    and q-IBZ persistence `write_qirr_tensor` / `read_tensor` (`qirr_store.py`).
  - *Wavefunctions & real-space grids*: `unfold_psi` (`maps.py:2331`),
    `spinor_rotation_for_sym_row`, `fft_grid_pullback_perm` (`orbit_syms.py:2049`),
    `project_polar_fft_field`, `centroid_source_map_and_wrap` (`orbit_syms.py:767`),
    `verify_centroid_orbit_closure`.
- **Translation unit rule (critical)**: `SymMaps.translations` stores raw BGW
  `tnp = 2π·τ`. G-space (`tau_phase_row`) consumes `tnp` undivided; real-space
  `orbit_syms` helpers divide by `2π`. Never pass `τ` where `tnp` is expected or
  vice versa.

---

## 7. Coulomb potentials & truncation (`vcoul`) {#vcoul}

Import top-level `vcoul` (PEP 562 lazy exports, `services/vcoul/src/vcoul/__init__.py`):

- `geom = vcoul.CoulombGeometry.from_wfn(wfn)` + `kernel = vcoul.get_kernel(sys_dim)`
  (`base.py:142` → `Bulk3D`, `Slab2D`, `Box0D`).
- `vcoul.v_qG_table(kernel, q_irr_frac, gvec_components, geometry=geom, ...)`
  (`base.py:174`) or `v_qG_single` — the one `v(q+G)` driver per dimensionality.
- `q→0` heads & mini-BZ averages: `kernel.q0_average(geom, kgrid, ...)` (exact WS
  polygon cubature `Q0_RULE_EXACT` for 2-D slabs; Sobol + Baldereschi for 3-D bulk),
  `slab_minibz_photon_cubature` (`minibz.py:935`), `minibz_average` (`:1345`),
  `minibz_moment_tensor`, `build_v_head_miniBZ_fn_3d`.
- Long-range channels & spheres: `lr_channels` / `lr_kernel` (SR/LR W densification),
  `bare_coulomb_sphere_indices` / `common.coulomb_sphere`, `compute_vcoul_box` (0-D),
  `read_bgw_vcoul` (BGW parity).

---

## 8. Minimax time / frequency quadrature (`minimax`) {#minimax}

Import top-level `minimax` (PEP 562 lazy SciPy imports, `services/minimax/src/minimax/__init__.py`):

- Screening grids: `minimax.serve(family=..., target=..., range_value=...)` (`serving.py:167`).
- Tangential response bank (value + derivative): `minimax.response_group_rules`
  (`complex_response.py:567`), `ResponseGroupTree`.
- Imaginary-axis Laplace / CD / finite-T KMS: `response_laplace_rule`
  (`response_rules.py:44`), `response_imaginary_rule`, `matsubara_response_rule`,
  `augment_odd_laplace`.
- Σ denominator boxes & MPA damped lines/rectangles: `analytic_box_rule`
  (`analytic_box.py:348`), `damped_line_reciprocal`, `damped_line_rule`,
  `damped_rectangle_rule`, `damped_rectangle_gauss_rule`,
  `damped_rectangle_positive_rule`.

---

## 9. Runtime init, padding, compile cache & memory budgeting {#runtime-memory}

- **Process bootstrap & session**: `runtime.initialize_communicator_stack()`
  (`src/runtime/__init__.py:1934`), `runtime.run_session`, `runtime.env_flags`.
- **Mesh-padded axes**: `runtime.padding.padded_axis`, `pad_axis`,
  `authenticate_padded_axis`, `spec_divisor`, `strip_axis`
  (`src/runtime/padding.py:153,200,537,611`). Producers pad, consumers strip.
- **Fixed streaming tile**: `runtime.tiles.TILE_BYTES` (1 GiB) and
  `tile_units(per_unit_bytes, n_units)` (`src/runtime/tiles.py:19`) — size
  streamed loops from shapes alone so every rank agrees with 0 collectives.
- **Compiled pricing & admission**: `runtime.aot_memory.compiled_price` /
  `compiled_new_bytes` / `check_chunk` (`src/runtime/aot_memory.py:646,831,927`)
  paired with `lxkit.memory.admit`, `room`, `book`, `priced`, `Price`, `Term`
  (`services/lxkit/src/lxkit/memory.py:133,703,740`).
- **Compile overlap & receipts**: `common.jax_compile_cache.compile_ahead` /
  `compile_ahead_once` / `compile_receipt` (`src/common/jax_compile_cache.py:1317,1360,1432`),
  `lxkit.cache.atomic_write_bytes`, `lxkit.mark_varying` (loop carries inside `shard_map`).

---

## Implemented vs not yet implemented boundary {#implemented-boundary}

Check this table before searching for a helper or assuming a capability exists:

| Capability | Status | Exact reality / boundary |
|---|---|---|
| **2-D mesh WFN load + `ρ(r)` / `ρ(G)` / `V_H(r)`** | **Implemented** | `WfnLoader.load(..., band_sphere_spec())` → `gw.qsgw_density.rho_from_wfns` → `rho_r_to_G` / `gw.hartree.hartree_potential_from_rho` ([§1](#wfn-charge-density)) |
| **ISDF-free (real-space plane-wave) GW** | **Implemented (opt-in, unwired)** | `python -m gw.plane_wave_pipeline` (`src/gw/plane_wave_pipeline.py`); not wired into `gw.gw_jax` ([Real-space GW](plane_wave_gw_stages.md)) |
| **Distributed 3-D spatial FFT (box split across ranks)** | **Not implemented** | All 3-D spatial FFTs (`local_{i,}fftn3`, `LocalFourierPlan`) require the 3 box axes replicated (`None`) and shard batch axes (bands / k / centroids). Do not shard spatial box axes into an FFT |
| **Non-square 2-D meshes (`p_x != p_y`) or idle-rank truncation** | **Refused by policy** | `resolve_mesh` and `RuntimeStack.reshape` refuse non-square `P` ([design decisions](decisions.md)) |
| **Route-G ζ-fit `ψ(G)` streaming & 1-q host offloading** | **Implemented (automatic)** | 3-tier `plan_zeta_route_g` (`resident` → `host` double-buffered `RouteGHostPipeline` → `host_passes`/`device_passes`, 1× `WFN.h5` read) + `b_host_staged` + 1-q `V(q)` / Screening / Dyson / GN-PPM (`QHostSpill`, `AsyncQHostWriter`) + `K`-slab `Σ_c` ([GWJAX async offload Gantt](gw_async_offload_gantt.md)) |
| **Disk-backed `(μ, ν)` sub-tiled `χ₀` / `Σ_c` k-convolution** | **Implemented** | k-convolution requires the full k axis on every rank; 2-D `(μ_b, ν_c)` sub-tiled `"axis"` `χ₀` writes directly to `QHostSpill` or reusable rank-local `QDiskSpill` (`LORRAX_DISK_Q_SPILL=auto`, `O(1)` in $N_q$ Host RAM), and 2-D sub-tiled `Σ_c` streams poles in `<= 256–512 MiB` strips from either `MemoryPoleSource` or `DiskPoleSource` (`LORRAX_DISK_POLES=auto`, `SlabIO` scratch) |
| **Pure-JAX fallback for SlabIO, kconv, or distributed LA** | **Not implemented (by design)** | Native FFI pair (`liblorrax_ffi_host.so` + device leg) is mandatory at every `P`, including `P = 1` ([Installation](../installation/index.md)) |
| **True JAX gather-to-root collective** | **Not available in JAX** | `common.collectives.gather_indexed_blocks_to_owner` uses chunked `all_gather_processes` bounded by `LORRAX_COLLECTIVE_CHUNK_MB` so peers drop chunks immediately |
| **Generic `shard_map` wrapper helper** | **Deliberately absent** | Only named movement primitives (`contract_bands`, `staged_reshard`) exist ([Layers](layers.md)) |
| **Runtime autotuning for `LocalFourierPlan` or `XLA_FLAGS`** | **Deliberately absent** | Deterministic `GEMM_CROSSOVER` table and `--xla_gpu_autotune_level=0` keep all ranks identical and cold compiles bounded |
| **Freivalds-checked `psum_scatter_checked` in production** | **Implemented, unwired** | `common.collectives.psum_scatter_checked` exists (`src/common/collectives.py:1309`), left unwired at large payloads because its bandwidth pass adds +56–107% on CPU MPI |
| **CUDA graph / command-buffer capture across FFI calls** | **Not implemented** | LORRAX FFI custom calls do not declare command-buffer compatibility; each custom call ends any captured graph ([Host–device sync](host_device_sync.md#loops)) |
| **Streaming matrix-element k outputs straight to SlabIO** | **Not yet implemented** | `common.mtxel_sweep` bounds partials with row panels, while keeping the `(nk, c, nb²/P)` output resident ([Memory model](memory-model.md#large-band-matrix-element-sweeps)) |

---

## Static AST lint gates (checked before push) {#lint-gates}

Run `bash tools/release_check.sh` (auto-discovers all `tools/lint/test_*.py`, or
run any file standalone with plain Python). Any new module must pass all 28
gates:

- **Layering & services (4)**: `test_layering.py` (L1 → L2 → L3; top-level service imports only), `test_runtime_first.py`, `test_runtime_cli_imports.py`, `test_crossfile_requests.py`.
- **Startup, compile & solver hygiene (4)**: `test_startup_hygiene_lint.py`, `test_compile_hygiene_lint.py`, `test_no_device_array_global_caches.py`, `test_solver_and_error_hygiene_lint.py`.
- **Collectives, I/O, RAM/FS & memory invariants (13)**: `test_collective_determinism_lint.py` (use `ordered_psum` / `ordered_psum_scatter`), `test_host_transfer_chunking_lint.py`, `test_hdf5_slab_io_hygiene.py`, `test_no_raw_device_put.py` (use `device_put_process_local`), `test_no_replicated_nb2.py` (Invariant #8: no replicated `O(N_k N_b²)` / `O(N_μ²)` tensors or host gathers), `test_numpy_mixed_indexing_lint.py`, `test_mesh_divisibility_lint.py`, `test_ram_fs_agreement_lint.py`, `test_thread_collective_safety_lint.py`, `test_collective_temp_and_slice_lint.py`, `test_chunk_scaling_lint.py`, `test_delete_aliasing_lint.py`, `test_hardcoded_cap_and_headroom_lint.py`.
- **Kernels & FFTs (3)**: `test_eigh_owner.py` (use `distrib_la.eigh_local`), `test_linalg_flag_forwarding.py`, `test_fft_shardmap_context.py` (`local_{i,}fftn3` only inside `shard_map`).
- **Config, arity & docs (4)**: `test_env_grammar.py`, `test_env_registry.py`, `test_nested_call_arity.py`, `test_docs_register.py`.
