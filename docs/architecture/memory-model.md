# Memory model, execution taxonomy & scaling {#top}

This page is the single authoritative owner of LORRAX's per-rank device/host
budget, admission rules, 4-class distributed execution taxonomy, 3 residency
tiers, weak-scaling floor (`P = 1..256` and up to `P = 576+`), and decision-tree
seams. All stages run on a square 2-D mesh $P = p_x \cdot p_y$ (`('x', 'y')`,
1 rank/GPU) and share `lxkit.memory` (`services/lxkit/src/lxkit/memory.py`).

| symbol | meaning (complex128 = 16 B unless stated) |
|---|---|
| `d` | `N_μ / √P` — per-rank centroid face edge on the `√P × √P` mesh |
| `M` | `16 · μ² / P` (= `16 · d²`) — one per-rank 2-D sharded `(μ_X, ν_Y)` operator face |
| `Q` | stored IBZ `q` rows (`N_k` full-zone `k`/`q` points) |
| `F₁` | `16 · n_par · N_b · n_s · μ / P` — permanent `1× psi_parent` (`psi_nmu`, square non-bispinor) |
| `G_tile` | `16 · N_k · n_s² · μ² / P` — one `k`-resolved spinor `(μ, ν)` face |
| `TILE_BYTES` | `1 GiB` (`runtime.tiles.TILE_BYTES`) — fixed streamed-loop chunk unit ([fixed-tile ruling](decisions.md#fixed-tile)) |

---

## 1. Budget, pool & admission {#budget}

### Pool & budget rule {#rule}

On CUDA, XLA and FFI `cudaMallocAsync` share the driver's stream-ordered pool
(`cuda_async`, [environment § GPU pool](../environment/overview.md#gpu-pool)),
pre-reserved at `R` (`lxkit.memory.pool_reservation`). On ROCm, XLA uses a
preallocated BFC arena (`60.18 / 68.70 GB` on MI250X GCD, `outside_allowance = 4.92 GB`).

```text
L = bytes_limit                                                       where enforced (ROCm BFC)
L = M_card − max(O_now, O_leg + _peer_outside_bytes("local"))         otherwise (CUDA cuda_async)
B = L · (1 − r) − T_ord                                               lxkit.memory.resolve (min across ranks; T_ord = 0)
R = max(M_card − (O_leg + O_dist + _peer_outside_bytes("distributed")), 0.5 · M_card)  pool_reservation
```

- **Reserve `r = 0.18567`** (`lxkit.legs`, provisional `1.2φ/(1 + 1.2φ)` at
  `φ = 0.19`): covers unpriced transient peaks (measured `+5.8%`) and post-sync
  pool fragmentation (`6.6%`).
- **Outside-pool terms:** `O_leg` (`3.6 GB` CUDA / `4.92 GB` ROCm, measured ×
  `1.2`), `O_dist = 3.6 GB` (`distributed_context`), `T_ord = 0`
  (`lxkit.ordered_transient_bytes()`; `ordered_psum`/`ordered_psum_scatter` wrap
  native hardware collectives with zero extra slab overhead,
  [determinism](determinism.md#ordered)).
- **Single unified cuSOLVERMp context on CUDA:** `distrib_la._cusolvermp.get_or_init_context`
  defaults to row-major (`col_major=False`), sharing **one** process-lifetime
  context across `eigh`/`LU`/`Cholesky`/`subspace` (`second_context = 0.0` on
  CUDA; see [`distrib_la`](../services/distrib_la.md#capacity-route)).
- **`_peer_outside_bytes` ($O(P)$ overhead above $P = 4$):** `lxkit.memory._peer_outside_bytes`
  adds `((P + 2√P) − 8) × (3 MiB XLA + 5 MiB provider)` per rank, where the
  `5 MiB` provider peer term applies to `"distributed"` routes only (~`2.35 GB`
  / `2.19 GiB` at `P = 256`, `9.06 GB (8.44 GiB)` at `P = 1024` on `"distributed"`).
- **Room & quantized caps:** `memory.room()` returns the rank-agreed minimum of
  `B − max(distributed_context_bytes, extra_outside) − second_context − bytes_in_use`,
  capped by BFC contiguous free space and CPU cgroup `MemAvailable`, where
  `distributed_context_bytes` is `0.0` until `note_distributed_context_open()`
  (and permanently `0.0` when `first_withheld=True` on enforced BFC/ROCm). Values
  quantize via `memory.bucket()` / `snap_pow2_bucket()`, sized through
  `lxkit.memory.room_cap_bytes` and `runtime.tiles.static_cap_bytes`. Positive
  `memory_per_device_gb` can only lower `B`; the `linalg` deck key is retired
  and refused (`gw.gw_config`).

### Routes, admission & compiled checks {#routes}

`lxkit.memory.admit(stage, routes, room)` evaluates `(name, Price)` candidates
fastest-first (`Price = operands + xla + vendor + outside`). Planners never
refuse on price alone: if none fits, the cheapest runs with a warning (or a
shortfall banner plus `memory.sizing()`'s minimum square `P`). `require_backup`
(`GATE nmu2_no_backup`) forbids whole `N_μ`-scale matrices (`side >= N_μ/2`)
without a distributed mesh backup (`tools/lint/test_no_replicated_nb2.py`
guards statically).

<a id="measured"></a>
<a id="the-compiled-check"></a>
- **Compiled measurement & `check_chunk`:** `runtime.aot_memory.compiled_new_bytes`
  reads `temp + outputs − alias` plus dynamic FFT scratch (max across ranks) and
  reuses the priced executable. `check_chunk` corrects chunk slope once in
  lockstep across ranks so all ranks agree on chunk size.
- **Vendor workspaces:** `distrib_la.workspace.lu_workspace_model` is analytic
  (avoiding cuSOLVERMp `bufferSize` grid splits that deadlock libfabric hooks);
  `lu_workspace_query` agrees cache/epoch across ranks via `_agree_min_int`
  (cuSOLVERMp LU tiling & `mb <= 1020` rules live in
  [`distrib_la`](../services/distrib_la.md#size-route) and
  [dense LA](dense_linear_algebra.md#dense-la-meta)). Distributed `eigh` adds
  `1.0·M` for `d_A_col` (`3.5·M + 64 MiB` analytic bound when closed).
- <a id="pricing-coverage"></a>**Pricing coverage limits:** ROCm ELPA arenas, batched
  EIGH, and wide local LU/TRSM (`> 2³¹ B`) appear as explicit executable outputs
  (ELPA retained handles stay outside); `native2d` LU streams `<= 128`-col panels.
  `ZetaG.contract_v` prices its compiled chain without retiling an existing
  `ZStore`. Opt-in `LORRAX_KDFT_OUTER=all` scratch stays outside quotes
  ([kconv](kconv.md#bse-outer)).

### Oversized modules, native handlers & receipts {#module-does-not-fit}

HLO rematerialization is disabled globally (`--xla_disable_hlo_passes=rematerialization`).
Instead, `runtime.aot_memory.refuse_over_device` checks every compiled module
once at first execution on GPU and refuses (`GATE xla_rematerialization`) if
`temp + arguments + outputs − aliased > device_total_bytes`.

<a id="native-handlers"></a>
- **Native handlers:** CUDA `mathdx` uses zero external workspace except
  split-arm scratch in modes 7, 8, and 11 from XLA's scratch allocator
  ([kconv](kconv.md#tiles)); ROCm k-minor mode 4 queries
  `lrx_kminor_workspace_bytes_rocm` (added via `max(kminor, xla_fft)`); CPU
  `gw_conv` reuses a `16·N_k·m_x·m_y` host arena.
- <a id="receipts"></a>**Receipts:** `memory.book(price, stage=...)` logs
  `γ = measured / priced` (target `1/1.3 <= γ <= 1`) using CUDA resettable
  `CU_MEMPOOL_ATTR_USED_MEM_HIGH`, ROCm BFC `peak_bytes_in_use`, CPU live
  interval union, and host `ru_maxrss`. Enable waits with
  `LORRAX_MEMORY_RECEIPTS=calibrate`, unpriced-row refusal with
  `LORRAX_MEMORY_STRICT=1` (`GATE memory_unpriced`), and JSONL logging with
  `LORRAX_MEMORY_TRACE=<path>`.

---

## 2. Four-class operation taxonomy & three residency tiers {#taxonomy}

| class | operations | GPU HBM floor & layout | residency / streaming primitive |
|---|---|---|---|
| **I** | `(μ, ν)`-tiled `k`/`q`/`ω` convolutions (`chi0(τ)`, `Sigma_c`, `Sigma_x`, ISDF `C_q`) | `1× psi_parent` (`F₁`, square non-bispinor; `2×` bispinor/non-square) + 2D `(μ_b, ν_c)` sub-tile `"axis"` or SUMMA `"face"` | `SubTile2DGrid`, `plan_windows` (`TILE_BYTES`), `DeviceLoadTables`, `StreamedBank` / `QStore` |
| **II** | `q`-parallel `(μ, ν)` dense LA (`C_q^+`, `V_q^(±1/2)`, Dyson, tangential pole fit) | Single-tile floor `M = 16·μ²/P`: CUDA donated 1-`q` Dyson **`3M + lu_ws`**, 1-`q` `C_q` `eigh` **`4M + ctx`**; local-batch only when `n` fits 1 GPU | Unified 3-tier **`QStore`** (`DeviceQStore` / `HostQStore` / `DiskQStore` / `Hdf5ReadOnlyQStore`), `staged_q_sweep`, `F`-vacation |
| **III** | `G`-vector / WFN-bearing quantities (`WFN.h5`, `ψ(G)`, `ζ(G)`, `V_q`, `onebody.h5`) | Bounded `G`/`k`/band slabs (`<= TILE_BYTES`); never monolithic `N_G · N_μ` on GPU | `_WfnContigBandPrefetcher`, `ZStore`/`ZDiskSpill`, `v_q_g_flat`, `SlabIO` |
| **IV** | `BSE`, `exciton_bands`, `htransform`, `downfold`, `centroid` (`refine_face`) | Driver-specific floor (BSE resident `W_R`; `htransform` 1-`R`; `downfold` 1-`q`; `refine_face` 1-`q` mesh Cholesky) | `plan_w_blocks`, `QHostSpill`/`QDiskSpill`, `SlabIO.open_prefetch`, `LocalFourierPlan` |

### Class I — Green-side & pair-space convolutions {#the-green-side-stages}

`chi0(τ)` and `Sigma_c(τ)` unfold parent Greens on load inside `kconv` over
equal orbit-closed `R`-row windows (`plan_windows`, `TILE_BYTES`, `live` mask
[kconv](kconv.md#live-rows), placed `DeviceLoadTables` avoiding HLO literal
bloat).

| face / mode | shape | `PartitionSpec` | residency rule |
|---|---|---|---|
| `psi_nmu` | `(N_k^par, N_b, n_s, N_μ)` | `P(None, 'x', None, 'y')` | Permanent `1× psi_parent` face (`gw.subtile_stream.is_psi_nmu_sharding`) |
| `psi_mun` | `(N_k^par, n_s, N_μ, N_b)` | `P(None, None, 'x', 'y')` | Transposed partner face (derived via `to_transpose_partner` on `1×`, live on `2×`) |
| `1×` vs `2×` | `1×`: `psi_nmu` only (`F₁`); `2×`: both faces (`2·F₁`) | `common.wfn_layout.psi_specs("face")` | `1×` on square non-bispinor meshes (`conj_on_load=True`); `2×` on bispinor or non-square meshes |

- **3-branch Class I fallback contract (`gw.subtile_stream`):**
  1. **`1×1 axis`** when the resident single-tile `"axis"` pass fits stage room
     (zero sub-tile overhead).
  2. **`select_subtile_2d_grid`** (Col-Outer `ν_c` gathers each right slab once
     at `1.00×` inter-node traffic; Row-Inner `μ_b` gathers left slabs via
     chunked `axis=0` `all_gather`, temp cap scaled compile-safely across
     `{512 MiB, 1 GiB, 2 GiB}` via `_slab_gather_temp_cap_bytes` /
     `static_cap_bytes`): applies the `n_tau_eff` SUMMA crossover where a
     `"face"` fallback (`distrib_la.panel_matmul`) is reachable, and disables
     that crossover on mandatory sub-tile routes.
  3. **`select_finest_subtile_grid`** on tight room when no coarse `(N_μ, N_ν)`
     fits — never silently falls back to an OOM `1×1` pass (returning `"face"`
     only when neither axis can split or on CPU).
  `Sigma_c` plans `(W layout, (N_μ, N_ν) sub-tile, R window)` statically via
  `gw.ppm_tau_kernel.choose_sigma_subtile_plan` with **zero live `memory.room()`
  calls in inner loops**.
- **Class I call-order blueprint:**
  1. `common.stage_plan.plan_stage_memory` — single stage-entry room + collective host-RAM snapshot.
  2. `response_bank_residence` / `choose_q_tier` — commit GPU / host / file tier once.
  3. `choose_chi_subtile_2d` / `choose_sigma_subtile_plan` — static 3-branch grid & `R`-window selection.
  4. `gw.subtile_stream.run_chi_subtile_2d_axis` — Col-Outer `ν_c`, Row-Inner `μ_b` tile driver.
  5. `window_load_2d` + `ffi.fft` — orbit-closed placed load tables + fused `kconv` unfold-on-load.
  6. `StreamedBank` / `QStore` / `SlabIO` + `CollectiveIOGuard` — bounded strip writeback + agreed close.
- **ISDF `C_q` (`isdf.core`):** monolithic `shard_map` over `TILE_BYTES` column
  tiles, band-weighted (`make_fused_conv_kparent` mode 1 selects IBZ `q` in-kernel).
- <a id="streamed-chi-bank"></a>**The sweep's samples of χ** (`2 · N_samples · N_rows · 16 · d²`
  in all) stay on the devices, in groups if they do not fit together: each group is one more
  pass over the time nodes, which multiplies the wavefunctions only
  (`gw._bank_quadrature.sample_pass_costs`; 7 % of the samples' matrix work at 368 atoms, 20,000
  points). Where storing them is faster (`passes_beat_store`: many k points, many bands), one pass writes
  finished row passes to per-rank `StreamedBank` (`host` lazy mmap vs `file`
  `O_DIRECT` chosen by `gw._bank_quadrature.response_bank_residence`,
  [SlabIO](slab_io.md#streamed-tier),
  [tangential model §6](tangential_model.md#10-byte-model)).
  A group also stops growing at the memory the pole fit will take, as far as the further passes cost
  no more than a tenth of the sweep: the fit then sets the memory of the run, not the budget.

### Class II — Per-`q` dense LA & unified 3-tier offload {#class-2-offload}

- **1-`q` distributed floor:** CUDA donated `dyson_sym_1q_donated` peaks at
  `3M + lu_ws` (`4M`/`5M + lu_ws` non-donated; `+1M` if `keep_v_live`); 1-`q`
  `C_q` `eigh` peaks at `4M + ctx` CUDA (`5M` at `n_q=1`; `6M`/`7M` ROCm; see
  [dense LA](dense_linear_algebra.md#dense-la-meta) for crossover and `chunk = 1`
  rules).
- **3-tier `QStore` & `staged_q_sweep`:** `common.stage_plan.plan_stage_memory`
  takes at most one `memory.room(bucketed=False)` snapshot at stage entry, and
  `common.gpu_utils.host_bytes_per_process()` is **collective** (returning the
  cross-rank minimum), so `plan_stage_memory()` is cross-rank safe by default.
  `common.stage_plan.choose_q_tier` and `common.host_spill.should_use_disk_q_spill`
  (which skips disk spill on CPU unified RAM) assign Tier 1 (`DeviceQStore`),
  Tier 2 (`HostQStore` / `QHostSpill`), or Tier 3 (`DiskQStore` / `QDiskSpill`
  or zero-preload `Hdf5ReadOnlyQStore` / `DiskVStaticSource`), honoring
  `LORRAX_TIER_PIN` and `LORRAX_DISK_Q_SPILL`. `common.q_sweep.staged_q_sweep`
  and `AsyncQStoreWriter` handle all `b_q` (`1-q` or `B_q = k·P > 1`) waves and
  writeback internally (depth-1 prefetch; `AsyncQHostWriter` overlaps D2H strips
  `<= 256–512 MiB` on `1-q` waves while `B_q > 1` waves write synchronously via
  `write_q_host_slice`) — callers never special-case `b_q > 1` writeback. When
  Class II peak with `F₁` exceeds budget, `vacate_psi_faces_for_class2` spills
  `psi_nmu` to host (`F`-vacation), drops `psi_mun` (re-derived on restore), and
  runs Class II at full HBM.
- **Canonical Class II blueprint & packed-centroid zero pads:** follow
  `gw/_bank_coulomb.py::_coulomb_roots_staged_1q` as the canonical Class-II
  per-$q$ sweep template. Remember that GW's runtime centroid axis uses
  `PackedCentroidBasis` with **per-shard interior zero pads** (not a global
  suffix; [padding](padding.md#orbit-packed-runtime-centroids)) — always mask
  inactive slots via `basis.packed_roundtrip_keep_mask` before dense LA.
- **Cross-SC caching & ownership:** never cache concrete `jax.Array`s in module
  globals (`tools/lint/test_no_device_array_global_caches.py`). Hold cross-map
  `QStore`s only on session-owned handles (the `gw.response_bank._DysonVPlusCache`
  pattern) authenticated by input digest (`_operator_digest_program` /
  `file_io.tagged_arrays.verify_artifact_identity`) so QSGW map purity $F(H)$ is
  never violated.

### Class III — `G`-vector & WFN streaming {#route-g-zeta-fit}

- **`WFN.h5` & `onebody.h5`:** `WfnLoader` reads G-flat `(k, b, s, ngkmax)` via
  `_WfnContigBandPrefetcher` (64 MiB subblocks, `max(1, min(4, 256 // P))`
  threads, `DONTNEED`); `onebody.h5` streams `kin_ion` (star-wedge) and `dipole`
  shard-directly via `SlabIO` with rank-0 header broadcasts.
- **Route-G ζ fit:** `plan_zeta_route_g` cascades Tier 1 (GPU `ψ(G)`), Tier 2
  (host `ψ(G)` via `RouteGHostPipeline`, `128 MiB` default scaling `<= 256 MiB`
  with `room_bytes`), and Tier 3
  (`_Tier3ChannelRunner` band passes from disk), spilling `parent_psi.psi_G`
  during `CCT + cholesky` when tight ([μ-batch fit](zeta_fit_mubatch.md)).
  `ZStore` never lives on GPU (host or Layout-C `ZDiskSpill`, with `face` read
  keeping `Q < P` strictly `O(1/P)`).
- <a id="vq-g-panels-and-q-tiles"></a>**`V_q` G-panels & q-tiles:** `gw.v_q_g_flat`
  keeps `ζ_q` on `P(None, ('x', 'y'), None)` and contracts `V_q` in bounded
  `G`-panels (`<= 4096..16384`) inside `shard_map`, or uses 1-`q` 2-GEMM `V_q`
  (`ZetaG._use_2gemm_face`) + `SlabIO` (`DiskVStaticSource`).
- <a id="large-band-matrix-element-sweeps"></a>**Large-band matrix-element sweeps:**
  `common.mtxel_sweep` streams interleaved row panels of width `t`
  (`2·K·c·p_x·t·nb·16 <= TILE_BYTES`, floor `t = 1`) with zero-filled bra
  gathers; output `(nk, c, nb²/P)` and loaded WFN sphere stay resident.

### Class IV — Other drivers {#class-4-drivers}

- **BSE & `exciton_bands`:** **cannot spill `W_R(R, μ, ν)` over `q` or `R`** —
  every Davidson/Haydock/SDY matvec accesses all `N_k` slices in one 3D `k`-FFT
  convolution. Resident floor: `8·N_k·μ²/P` (`float64` when measured real-in-`R`
  via `w_q_is_real_in_r` / `maybe_real_w_r`) or `16·N_k·μ²/P` (`complex128`),
  plus `V_{q=0}` (`16·μ²/P`), 1D-sharded `ψ_c`/`ψ_v` (`16·N_k(N_c+N_v)n_s μ/√P`
  plus compact 2D-sharded `psi_c_Y_cX`/`psi_v_X_vY` in TDA; doubled to
  `32·N_k(N_c+N_v)n_s μ/√P` in full-BSE), and Davidson subspace
  (`2 m_max N_c N_v N_k · 16/P`). On TRS-breaking magnets, unprojected TRIM or
  non-TRIM `W(q)` with finite-ISDF imaginary noise above `1e-12`
  (`w_q_is_real_in_r` / `maybe_real_w_r`; `1e-10` in `densify_w_srlr`) falls
  back to `complex128` (`2×` `W_R` HBM; `full_bse` hard-refuses reciprocity
  errors above `1e-6` via `check_restart_reciprocity`). Matvec tiles `(μ, ν)`
  blocks (`plan_w_blocks`) and trial chunks (`_outer_trial_chunk_width`) to
  `TILE_BYTES`; `downfold` bridges large GW `N_μ` into compact BSE bases.
  **`exciton_bands`** additionally keeps all path + certification `V_stack`
  faces (`16·(n_Q + n_cert)·N_μ² / P`) and 1D-sharded `psi_cQ_X/Y`
  (`32·(n_Q + n_cert)·N_k·n_c·n_s·N_μ / √P`, doubled with `psi_vQ_X/Y` in
  `full_bse`) resident on GPU.
- <a id="ws-geometry-memory"></a>**`htransform`:** Class III G-sphere nodal sampling →
  Class II 1-`R` `QHostSpill` (`fH_R`, `L_R`, int16 WS pair codes on
  `P(None,'x','y')`; WS constructor builds addressable tiles `<= TILE_BYTES`),
  auto-routing `q-batched` vs `face` chunk eval (`top_block_eigh` on `P(...,'y',None)`).
- **`downfold`:** strictly 1-`q` `Q_IBZ` streaming via `SlabIO.open_prefetch` +
  `QHostSpill`/`QDiskSpill` (hoisted parent Grams; never unfolds parent `V`/`W0`).
- **`centroid` (`refine_face`):** Class III orbital eval (`direct`,
  `nufft_resident`, `nufft_streamed`) → Class II 1-`q` point-sharded `mesh`
  Cholesky + FP32 `L_host` PCG/IR (`owners` vs `mesh` chosen by
  `centroid.refine_face.route_verdict` / `MESH_FACE_FRACTION`, with `solve_lu`
  fallback).

---

## 3. Weak-scaling floor & communication disclosure (`P = 1..256` to `576+`) {#scaling-ceiling}

Across the full square-mesh range **`P = 1..256`** (including `P = 1`, `P = 4`,
odd-square `P = 9, 25`, and `P = 16..256`) and up to **`P = 576+`** under weak
scaling ($N_\mu^2 \propto P \implies N_\mu \propto \sqrt{P}$, $M = 16 N_\mu^2/P = O(1)$):

| scaling per rank | what sits in this regime (live code) |
|---|---|
| **`O(1)` HBM & I/O** | 2D faces (`M`), `1× psi_parent` (fixed `n_par, N_b`), 1-`q` donated Dyson (`3M + lu_ws`) & `eigh` (`4M + ctx`), fixed-$N_b$ Class I `chi0`/`Sigma_c` (`1×1` $O(1)$), Tier-3 `QDiskSpill`/`ZDiskSpill`/`DiskPoleSource`, BSE `W_R` at fixed `N_k` *(grows linearly with `N_{k,fine}` under densification)* |
| **`O(√P)` HBM or comm** | Supercell Class I ($N_b, N_\mu \propto \sqrt{P}$): `psi_1x1` grows $O(\sqrt{P})$, requiring $(N_r, N_c)$ sub-tiles up to `max_slabs = 32` / `min_subtile_width = 128`; 2D SUMMA / cuSOLVERMp / ScaLAPACK comm `O(N_μ²/√P) = O(√P)` (compute `O(N_μ³/P) = O(√P)`); `ZetaG` 2-GEMM surface; BSE 1D-sharded `ψ_c`/`ψ_v` when `(N_c, N_v) ∝ √P`; `kmeans` replicated `(n_c, 3)` centroids & `(n_c, 4)` reduce; `sketch_select` `Q_full (n_rows, t_pad)`; `refine_face` replicated `u (N, 3)` & `potrf` comm |
| **`O(P)` hard walls** | **`ROUTE_BATCH_RESHARD`** whole-matrix solves ($O(N_\mu^2) = O(P)$/rank and $n_b < P$ idle wall — see [dense LA](dense_linear_algebra.md#2-layouts-and-the-moves-between-them)); **`lxkit.memory._peer_outside_bytes`** (`((P + 2√P) − 8) × (3 MiB + 5 MiB dist)` above `P = 4`); BSE single-trial gathered `X_full` is $16 N_c N_v N_k = O(P)$/rank when $N_c N_v \propto P$ (`_outer_trial_chunk_width` chunks multi-trial blocks down to `bt = 1`); `downfold` CUR pivoted Cholesky reductions if `μ_S, N_{μ,L} ∝ √P`; `refine_face` `couplings[q]` / `htransform` `b×b` Ritz if band window `∝ √P` |

- **Open `model.h5:factor` residency seam (tangential $\Sigma$):**
  `gw.mpa.sigma_tangential._tangential_w_synthesis` reads and holds all `n_q`
  parent factors from `model.h5:factor` resident on GPU across the $\Sigma$
  sweep (`~2 · n_q · M` per rank in `"face"` layout when `Kmax ~ N_μ`; no
  host/disk spill yet, scaling linearly with `n_q` and `Kmax / N_μ`).

---

## 4. Decision-tree discipline (single owning function per seam) {#decision-seams}

Never duplicate threshold constants in docs or call sites; consult the owning function:

| crossover / seam | owning function |
|---|---|
| Local-batch vs 2D distributed dense LA (`eigh`/`solve_lu`/`cholesky`) | `distrib_la.plan.{decide_route,_speed_prefers_distributed}` ([`distrib_la`](../services/distrib_la.md), [dense LA](dense_linear_algebra.md)) |
| Whole parents per rank vs whole mesh for the bank's Dyson pair and line selection | `gw.tangential_execution.whole_parent_execution`: the faster one that fits (`distrib_la.mesh_is_faster`) |
| Staged sweep width `B_q = k·P` vs `1-q` | `common.stage_plan.choose_q_batch_width`, `gw.w_dyson.dyson_sym_sweep_1q`, `gw._bank_coulomb._coulomb_roots_staged_1q` |
| cuSOLVERMp LU one-tile vs relabeled `mb <= 1020` | `distrib_la._cusolvermp.{lu_one_tile,lu_layout}` |
| Tier 1 / 2 / 3 `QStore` & disk spill | `common.stage_plan.choose_q_tier`, `common.host_spill.should_use_disk_q_spill` |
| Screening Tier 0 vs Tier 2/3 & `F`-vacation | `gw._screening_plan.{screening_host_staging_plan,vacate_psi_faces_for_class2}` |
| Charge ISDF staging & `psi_G` spill during `CCT` | `gw.isdf_fitting.should_stage_charge_cct_host`, `gw.gw_init.should_spill_parent_psi_during_cct` |
| Route-G 3-tier & 2-GEMM `V_q` headroom | `gw.gflat_memory_model.plan_zeta_route_g`, `isdf.zeta_mubatch.ZetaG.{_use_2gemm_face,_allow_2gemm_for_branch}` |
| `chi0` `1×1` vs 2D sub-tile vs `face` | `gw.chi0_kernels.choose_chi_subtile_2d`, `gw.subtile_stream.select_subtile_2d_grid`, `gw._bank_quadrature._resolve_stream_program` |
| `Sigma_c` 3-axis layout (`axis` / `local` / `face`) | `gw.mpa.sigma_tangential.choose_tangential_w_layout`, `gw.ppm_tau_kernel.choose_sigma_subtile_plan` |
| Tangential bank / constructor / rSVD / `V_+` / Ritz compaction | `gw._bank_quadrature.response_bank_residence`, `gw.tangential_execution.{constructor_execution,staged_face_batch_width}`, `gw.tangential_directions._should_use_distributed_rsvd_dilation`, `gw.response_bank._DysonVPlusCache`, `gw.tangential_reduction.compact_ritz_carrier` |
| `ZDiskSpill` `k_gt` coalescing; `htransform` & BSE tiling | `file_io._disk_spill._resolve_zspill_coalesce_bytes`, `bandstructure._chunk_eval.should_force_face_route`, `bse.bse_stack_matvec.{plan_w_blocks,_outer_trial_chunk_width}` |
