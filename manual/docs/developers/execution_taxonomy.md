# Distributed Execution & Memory Taxonomy {#top}

Authoritative architectural taxonomy for distributed execution layouts, memory
residency, and collective communication across every LORRAX driver (`gw.gw_jax`,
`centroid.kmeans_cli`, `gw.downfold_cli`, `bse.bse_jax`,
`bandstructure.htransform`, `psp.get_dipole_mtxels`, `gw.kin_ion_io`,
`file_io.qe2wfn`).

Related owners:
- **End-to-end Stage 0–4 Gantt, Three Residency Tiers & Optimality Scorecard:** `docs/architecture/gw_pipeline_gantt.md`
- **Per-stage closed-form prices, allocator pool, and admission:** `docs/architecture/memory-model.md`
- **Low-level `collectives.py` / `RankLocalScratchFile` / `SlabIO` sync barriers:** [GWJAX async offload reference](gw_async_offload_gantt.md)
- **Distributed / local dense linear algebra (`distrib_la`):** [distrib_la](distrib_la.md) · `docs/architecture/dense_linear_algebra.md`
- **Anti-patterns & 10 Wave 26–30 systemic bug classes:** `docs/dev/QUALITY_PATTERNS.md`

---

## 1. The Three-Class Distributed Execution & Memory Taxonomy {#three-classes}

Every distributed computation runs on a **square 2-D processor mesh**
$P = p \times p$ (`axes = ('x', 'y')`, one MPI rank per GPU) and belongs to one
of **three execution classes**, plus the **bridged BSE domain** fed by
`gw.downfold_cli`:

| Class | Operation Family & Cost | Canonical Backend & Layout (Post-Wave-30) | GPU HBM Scaling (`P`, `Q`) | Host RAM Scaling (`N_q`) | Fast Path / Fallback |
|---|---|---|---|---|---|
| **Class I** | **Pair-/Time-Space Convolutions** $O(N_\mu^2 N_k \log N_k)$ | Permanent **`1× psi_parent`** (`psi_nmu` only, on-demand `to_transpose_partner`) + **2D $(\mu_b, \nu_c)$ Sub-Tile `"axis"`** (`SubTile2DGrid` / `select_subtile_2d_grid`), Col-Outer $\nu_c$ / Row-Inner $\mu_b$, `conj_b=True`, `<= 512 MiB` strips, amortized `finish()` | Strict **`O(1)`** in `(P, Q)` (`1/N_\mu`, `1/N_\nu` on $\psi$, `1/(N_\mu N_\nu)` on $Q \cdot M$) | **`O(1)`** via `RankLocalScratchFile`-backed `DiskPoleSource` & `QDiskSpill` (or `QHostSpill` in Tier 2) | Unsplit `1×1` `"axis"` when `<= 0.84·B`; **`"face"` SUMMA** strictly for indivisible orbits, unported routes, or CPU |
| **Class II** | **Per-$q$ Dense Linear Algebra** $O(N_\mu^3 N_q)$ | **1-$q$ 2D face `P(None, 'x', 'y')`** (`M = 16 N_\mu^2 / P`): `VSource` (`DiskVStaticSource` / `SlabIO.open_prefetch` `4×64 MiB`), `DirectW0SlabWriter` (`async_contig=True`), `RankLocalScratchFile` (`QDiskSpill`, `ZDiskSpill`, `DiskPoleSource`), 2-GEMM `V_q`, decoupled `mb=988 < 1024` LU, donated **`eigh` (`4M`)** & **LU (`3M + lu_ws`)**, `F_1` vacated to Host/Disk across `eigh`/Dyson | Strict **`O(1)`** (`3–4·M`; zero monolithic $Q \cdot M$ on GPU) | **`O(1)`** in $N_q$ (`1·M + 0.5 GB` active stage buffer in Tier 3) | **Fast path (small $N_\mu$ / many GPUs):** 1-$q$-per-GPU reshard `P(('x','y'), None, None)` (`distrib_la` Route C) |
| **Class III** | **Mixed Basis Axes** (`G × μ`, `r × μ`, `b × μ`) | **Chunked streaming over the outer axis:** `WfnLoader` `512 MiB` slabs, Route-G Tiers 1/2/3 (`RouteGHostPipeline` `128 MiB`), `ZDiskSpill`, `k_t=1` dipole (`<= 16 GiB`), `TILE_BYTES` sweeps, Gen-2 `refine_face` (`ShardedCarriedBands`, `SphereBoxPlan` `FACE_NUFFT`, real TRIM `dpotrf`/`dpotrs`, FP32 `L_host` + FP64 IR/PCG), `qe2wfn` `O_DIRECT` | Strict **`O(1)`** (`<= 256–512 MiB` PJRT strips; never full `G × μ` or `N_b × N_G` on GPU) | Tier 2 host RAM or Tier 3 `O(1)` disk spill | Tier-1 GPU-resident (`ψ(G)` on GPU) when budget allows (`LORRAX_TIER_PIN=gpu`) |
| **Bridged BSE** | **Iterative Exciton & Band Solvers** (200–500 matvecs) | **GPU-resident downfolded real `float64` $W_R$** (`8 N_k N_{\mu,s}^2 / P`), bridged via Class II 1-$q$ `gw.downfold_cli` ($N_\mu \to N_{\mu,s} \sim 6\text{–}8\text{k}$); zero-transpose `ktMbsN` Matvec v2 | **`< 0.3 GB/GPU`** coarse (`P=16`) | `~10 GB` | `bse_densify` fine-grid `srlr`; `htransform` `admit_node_route` (`q-batched` vs `face`) |

### Key Class Details {#class-1}

<a id="class-2"></a><a id="class-3"></a><a id="bse-bridge"></a>
- **Class I (`gw.subtile_stream`):** Covers static/probe/COHSEX `χ₀`, GN/HL-PPM/MPA/tangential `Σ_c`, `Σ_x`, and `sigma.invalid_static` (remaining unported routes: bispinor `photon_subtiles` & `sector_node`). Col-Outer $\nu_c$ / Row-Inner $\mu_b$ keeps inter-node `'x'` traffic strictly `1.00×` (`~12,500×` wire reduction vs `"face"` on 80 Ry `P=16`), uses `conj_b=True` (`1.00×` placement peak), shares 1 compiled executable across all `(c, b)` slabs, streams poles/interactions in `<= 256–512 MiB` strips (`stream_q_host_subtile_4d` / `DiskPoleSource.read_subtile_2d`, `consume=True` strictly on the final `(c, b)` tile), and amortizes `DeviceOmegaAccumulator.finish()` to `<= 2` `ordered_psum_scatter` collectives. Permanent **`1× psi_parent`** (`psi_nmu` only on square non-bispinor meshes) halves resident $\psi$ HBM (`-8.71 GB/GPU` on 80 Ry `P=16`).
- **Class II (`isdf.core`, `isdf.zeta_mubatch`, `gw.w_isdf`, `gw.screening`, `centroid.refine_face`, `gw.downfold_run`):** Streams 1 $q$ onto `P(None, 'x', 'y')` via `VSource` (`QHostSpill` / `DiskVStaticSource` + `SlabIO.open_prefetch`), solves via `distrib_la` (`cuSOLVERMp` with `mb = 988 < 1024`, donated in-place `eigh` `4M` and LU `3M + lu_ws`, `ELPA`, `ScaLAPACK`, `rocSOLVER`, `_native2d.cholesky`), fuses per-$q$ GN/HL-PPM fits (`1 ms/q` GPU `hist16`), and spills outputs via `QDiskSpill`/`DiskPoleSource` (`RankLocalScratchFile`) or `DirectW0SlabWriter` (`SlabIO` `async_contig=True`). 2-GEMM `V_q = conj(B M B^H)` activates when `N_G > 4.0·N_μ` and `3.5·M <= 0.85·room`.
- **Class III (`wfn_loader`, `common.psi_G_store`, `common.sphere_fft`, `centroid.refine_face`, `centroid.refine_sketch`, `file_io.qe2wfn`):** Streams outer basis axes in bounded `<= 256–512 MiB` strips; all WFN sphere↔box 3D FFTs route through `SphereBoxPlan` (zero direct-DFT phase GEMMs); Gen-2 `refine_face` eliminates `N×pairs` and `dX/du` materialization completely.
- **Bridged BSE (`gw.downfold_cli`, `bse.bse_jax`, `bandstructure.htransform`):** Never streams `W_R` over PCIe/disk inside Davidson/Haydock's 200–500 matvecs; `gw.downfold_cli` bridges arbitrarily large GW $N_\mu$ to $N_{\mu,s} \sim 6\text{–}8\text{k}$ via Class II 1-$q$ congruence (`W_R < 0.3 GB/GPU`).

---

## 2. Kernel Layout & Backend Decision Tree {#decision-tree}

```mermaid
flowchart TD
    START["New or modified distributed kernel"] --> Q1{"Dominant cost & outer structure?"}
    Q1 -->|"Pair/time-space conv: O(N_mu^2 N_k log N_k)"| C1["CLASS I: 1x psi_parent + 2D Sub-Tile axis"]
    Q1 -->|"Per-q dense LA: O(N_mu^3 N_q)"| C2["CLASS II: Per-q Dense LA"]
    Q1 -->|"Mixed basis: G x mu, r x mu, or b x mu"| C3["CLASS III: Chunked Outer-Axis Stream"]
    Q1 -->|"Tight iterative matvec (200-500 iters)"| C4["BRIDGED BSE: Downfold -> GPU-resident f64 W_R"]

    C1 -->|"GPU + divisible orbits, <=0.84*B"| C1A["1x1 axis (conj_b=True)"]
    C1 -->|"GPU + divisible orbits, >0.84*B"| C1B["2D (mu_b, nu_c) Sub-Tile axis (Col-Outer/Row-Inner, <=512 MiB strips, DiskPoleSource/QHostSpill)"]
    C1 -->|"CPU or indivisible orbits"| C1C["Fallback: 2D face SUMMA (panel_matmul)"]

    C2 -->|"1-q fits 1 GPU (decide_route)"| C2A["Fast path: Route C P(('x','y'), None, None) + local solver"]
    C2 -->|"Large N_mu / O(1) scaling"| C2B["1-q 2D face P(None,'x','y') + VSource / QDiskSpill / DirectW0SlabWriter + donated mb=988 distrib_la"]

    C3 -->|"Fits HBM (Tier 1)"| C3A["GPU-resident + TILE_BYTES (1 GiB)"]
    C3 -->|"Tight HBM/RAM"| C3B["RouteGHostPipeline 128 MiB / ZDiskSpill / WfnLoader 512 MiB / SphereBoxPlan / ShardedCarriedBands"]
```

---

## 3. Universal Scaling Law & 10-Stage 80 Ry Ceiling Table {#scaling-ceiling}

> [!IMPORTANT]
> **Post-Wave-30 GPU-Only Ceiling (`251 GiB` Node == `503 GiB` Node):** With
> permanent `1× psi_parent`, `cuSOLVERMp` GPU donation (`eigh` `4M`, LU
> `3M + lu_ws`), and unified `RankLocalScratchFile` Tier-3 spills (`QDiskSpill`,
> `ZDiskSpill`, `DiskPoleSource`) keeping Host RAM strictly `O(1)` in $N_q$,
> **GPU HBM alone** sets the ceiling on standard 251 GiB (`gpu_ss11`) and 503 GiB
> (`pod`) Perlmutter nodes: **`126k` fresh / `141.5k` restart** on `16×A100-80GB`
> (and `179.9k–191k` in Gen-2 `refine_face`).

Reference units — 80 Ry 8×8 MoS₂ (`P = 16`, `4×4` A100-80GB, $N_k=9$, $Q=5$,
$N_b=20{,}032$, $N_G=200{,}000$, $N_\mu=86{,}910$, $B=63.4\text{ GB}$):
$M = 16\mu^2/P = \mathbf{7.55\text{ GB}}$, $Q\cdot M = \mathbf{37.77\text{ GB}}$,
$F_1 = 16\,n_{\text{par}}N_b n_s\mu / P = \mathbf{8.71\text{ GB}}$ (`1× psi_parent`, down from `17.41 GB`).

| # | Pipeline Stage | Class | Post-Wave-30 Canonical Mechanism | `86.9k` `P=16` HBM / GPU | Tier-3 Host RAM / rank (`251 GiB` node) | Scaling (`P`, `Q`) |
|---|---|---|---|---:|---:|---|
| **1** | **DFT → `WFN.h5`** (`file_io.qe2wfn`) | III | Aligned contiguous HDF5 + parallel `O_DIRECT` `os.pwrite` | `0 GB` | `~4–8 GB` | `O(1)` |
| **2** | **Centroids & Gen-2 Refine** (`kmeans_cli`, `refine_face`) | II + III | Zero `N×pairs`/`dX/du`, TRS `9→5`, real TRIM `dpotrf`/`dpotrs`, all-$q$ Gram, FP32 `L_host` + FP64 IR/PCG, `SphereBoxPlan` `FACE_NUFFT` (`179.9k–191k` ceiling) | `~18–26 GB` | `<= 25 GB` | `O(1)` |
| **3** | **Dipole & Kin-Ion** (`get_dipole_mtxels`, `kin_ion_io`) | III | `k_t=1` star-wedge auto-stream (`<= 16 GiB`) + `mtxel_sweep` `TILE_BYTES = 1 GiB` | `<= 16 GB` | `~10–20 GB` | `O(1)` |
| **4** | **ISDF Load, `C_q` & 1-$q$ `eigh(B)`** (`psi_G_store`, `isdf.core`) | III + II | `1× psi_parent` ($F_1$), direct column-tile `C_q → QDiskSpill` (overwritten by `B_q`), donated 1-$q$ `eigh` (`4M`, $F_1$ vacated if tight) | `~31–38 GB` | `~18–28 GB` (`O(1)` in $Q$) | `O(1)` |
| **5** | **Route-G $\zeta_q(G)$ & 1-$q$ `V_q` Finalize** (`zeta_mubatch`) | III + II | `plan_zeta_route_g` Tiers 1/2/3 (`RouteGHostPipeline` `128 MiB`, D2 `psi_nmu_parent` gather) → `ZDiskSpill` → 2-GEMM 1-$q$ `V_q` + `early_alloc` restart | `~26–34 GB` | `~18–32 GB` (`O(1)` in $Q$) | `O(1)` |
| **6** | **Bare Exchange `Σ_x` & `sigma.invalid_static`** (`cohsex_sigma`, `ppm_sigma`) | I | 2D $(\mu_b, \nu_c)$ sub-tile `"axis"` streaming `V_q`/`W` from `VSource`/`SlabIO.open_prefetch` | `~20–28 GB` | `~12–18 GB` | `O(1)` |
| **7** | **Screening `χ₀` & 1-$q$ Dyson `W` + GN-PPM** (`w_isdf`, `screening`) | I + II | 2D sub-tile `"axis"` `χ₀ → QDiskSpill`; 1-$q$ donated `mb=988` LU (`3M + lu_ws`, $F_1$ vacated if tight) + `DiskVStaticSource` + `DirectW0SlabWriter` + `1 ms/q` GPU `hist16` → `DiskPoleSource` | `~32–42 GB` | `~20–32 GB` (`O(1)` in $Q$) | `O(1)` |
| **8** | **Dynamic Self-Energy `Σ_c(ω)`** (`mpa/sigma.py`, `ppm_tau_kernel`) | I | 2D $(\mu_b, \nu_c)$ Col-Outer/Row-Inner `"axis"` + `conj_b=True` + `DiskPoleSource.read_subtile_2d` (`<= 256–512 MiB`) + amortized `finish()` (`<= 2` collectives) | `~30–46 GB` | `~18–28 GB` (`O(1)` in $Q$) | `O(1)` |
| **9** | **Basis Downfold** (`gw.downfold_cli`, `downfold_run`) | II | 1-$q$ congruence ($86.9\text{k} \to 6\text{–}8\text{k}$), `SlabIO.open_prefetch`, hoisted parent Grams, `G`-chunked `zeta_q.h5` | `~14–18 GB` | `~10–15 GB` | `O(1)` |
| **10** | **Optical BSE & QP Bands** (`bse_jax`, `htransform`) | Bridged BSE / II | GPU-resident `float64` downfolded $W_R$ (`< 0.3 GB` coarse), zero-transpose `ktMbsN` Matvec v2; `htransform` `admit_node_route` | `< 0.5 GB` | `~10 GB` | `O(1)` |

---

## 4. Unified Nomenclature Glossary {#glossary}

| Legacy / Colloquial Term | Canonical Name | Class | Owning Module / Symbol |
|---|---|---|---|
| `"Scheme D"`, `"2D axis"`, `"K-slab poles"` | **2D $(\mu_b, \nu_c)$ Sub-Tile `"axis"`** | Class I | `gw.subtile_stream` (`SubTile2DGrid`, `select_subtile_2d_grid`) |
| `"1-q host Dyson"`, `"Tier-2 Dyson"`, `"T2"` | **1-$q$ Host/Disk-Staged Dyson (T2/T3)** | Class II | `gw.w_isdf._run_1q_host_staged_dyson`, `gw.screening.screening_host_staging_plan` |
| `"Route C"`, `"local-batch"`, `"q-batched"` | **1-$q$-per-GPU Batch Layout** (`P(('x','y'), None, None)`) | Class II (fast) | `distrib_la.decide_route`, `distrib_la._batch_reshard` |
| `"SUMMA"`, `"face"` | **2D Face SUMMA** (`P(None, 'x', 'y')`) | Class I fallback / II | `distrib_la.panel_matmul`, `distrib_la.cuda_lhs_jit` |
| `"disk spill"`, `"QDiskSpill"`, `"ZDiskSpill"`, `"DiskPoleSource"` | **Unified `RankLocalScratchFile` Tier-3 Spills** | Class I & II | `file_io._rank_local_scratch.RankLocalScratchFile`, `file_io.slab_io`, `gw.mpa.poles` |
| `"direct W0"`, `"disk V"` | **`DirectW0SlabWriter` & `VSource` (`DiskVStaticSource`)** | Class II | `gw.gw_output.DirectW0SlabWriter`, `gw.v_source.VSource`, `SlabIO.open_prefetch` |
| `"face refine"` | **Gen-2 1-$q$ Face Coulomb Refinement** | Class II + III | `centroid.refine_face`, `centroid.refine_sketch`, `common.sphere_fft.SphereBoxPlan` |
| `"Route-G host stream"` | **3-Tier Route-G Pipeline (`RouteGHostPipeline`)** | Class III | `gw.gflat_memory_model.plan_zeta_route_g`, `isdf.zeta_mubatch.RouteGHostPipeline` |
| `"512 MiB strips"` | **PJRT-Safe `<= 256–512 MiB` Streaming** | Class I & II | `common.collectives` (`stream_q_host_subtile_4d`, `write_q_host_subtile`, `slice_host_spill`) |
| `"downfold"` | **1-$q$ Congruence Downfold** ($N_\mu \to N_{\mu,s}$) | Class II → BSE | `gw.downfold_cli`, `gw.downfold_run.run_downfold` |

---

## 5. Boundary Rules & Rejected Anti-Patterns {#boundaries}

- **Keep `"face"` SUMMA only for:** indivisible orbits (`col_cuts == ()`/`row_cuts == ()`), unported Class I routes (bispinor `photon_subtiles`/`sector_node`), or `JAX_PLATFORMS=cpu`.
- **Keep BSE `W_R` GPU-resident:** bridge large GW $N_\mu$ through `gw.downfold_cli`; never stream `W_R` over PCIe/disk inside Davidson/Haydock.
- **Tier-1 / Tier-2 Preservation Mandate:** never spawn disk spills, async staging pools, or 2-GEMM `V_q` (`N_G <= 4.0·N_μ`) when operands already fit GPU HBM or Host RAM (`LORRAX_TIER_PIN=gpu|host`).
- **Rejected Anti-Patterns (Do Not Re-Introduce):**
  1. **Double-buffered `(c, b)` sub-tile prefetch in Class I:** doubles GPU live set (`2×`) and violates the `512 MiB` PJRT pinned-pool cap for `< 1–3%` overlap.
  2. **Band-chunking the Green build instead of 2D $(\mu_b, \nu_c)$ sub-tiling:** amplifies inter-node `'x'` traffic `~12,500×` and does not shrink `Q·M` or `psi_proj`.
  3. **Monolithic `(Q, μ, μ)` GPU materialization under staged routes** or **single-threaded NumPy scans on large host spills** (compute stats/conj/`hist16` on GPU before D2H).
  4. **Off-main-thread JAX/NCCL/MPI/collective-HDF5 dispatch** (worker threads run pure POSIX / pure NumPy only; see [sync contracts](gw_async_offload_gantt.md#sync-contracts)).
