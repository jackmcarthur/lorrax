# Distributed Execution & Memory Taxonomy {#top}

This page is the **authoritative architectural taxonomy** for distributed
execution layouts, memory residency, and collective communication across every
LORRAX driver (`gw.gw_jax`, `centroid.kmeans_cli`, `gw.downfold_cli`,
`bse.bse_jax`, `bandstructure.htransform`, `psp.get_dipole_mtxels`,
`gw.kin_ion_io`, `file_io.qe2wfn`).

Consult this page **first** whenever designing, profiling, or modifying a
distributed kernel so every stage uses the single canonical layout and backend
for its operation class:

- **Per-stage closed-form prices, allocator pool, and admission:** [Memory model](memory-model.md).
- **Stage 0–4 multi-lane pipeline Gantt, 3 residency tiers & trace optimality:** [GW/BSE pipeline Gantt & optimality](gw_pipeline_gantt.md).
- **Low-level `collectives.py` / `RankLocalScratchFile` / `SlabIO` sync barriers:** [GWJAX async offload reference](gw_async_offload_gantt.md).
- **Distributed / local dense linear algebra (`distrib_la`):** [Dense solves and GEMMs on P devices](dense_linear_algebra.md).
- **Host–device sync & transfer rules:** [Host–device sync](host_device_sync.md).
- **Anti-pattern & verification rubrics:** [Quality patterns](../dev/QUALITY_PATTERNS.md).

---

## 1. The Three-Class Distributed Execution & Memory Taxonomy {#three-classes}

Every distributed computation in LORRAX runs on a **square 2-D processor mesh**
$P = p \times p$ (`axes = ('x', 'y')`, one MPI rank per GPU) and belongs to one
of **three execution classes**, plus the **bridged BSE domain** fed by
`gw.downfold_cli`:

| Class | Operation Family & Asymptotic Cost | Canonical Backend & Layout | GPU HBM Scaling (`P`, `Q`) | Inter-Node Traffic | Fast Path / Fallback |
|---|---|---|---|---|---|
| **Class I** | **Pair-Space / Time-Space Convolutions** $O(N_\mu^2 N_k \log N_k)$ | **2D $(\mu_b, \nu_c)$ Sub-Tile `"axis"`** (`SubTile2DGrid` / `select_subtile_2d_grid` in `gw.subtile_stream`) over permanent **`1× psi_parent`** (`psi_mun=None`, per-slab `to_transpose_partner`), Col-Outer $\nu_c$ / Row-Inner $\mu_b$, chunked `lax.scan` slab gathers (`<= 256–512 MiB` temp cap), `conj_b=True`, uniform `0.84·B` headroom across `1×1` & `2D`, amortized `finish()` | Strict **`O(1)`** in both $P$ and $Q$ (`-F/2` permanent `1× psi_parent`, `1/N_\mu`, `1/N_\nu` on $\psi$ & $\psi_{\text{proj}}$, `1/(N_\mu N_\nu)` on $Q \cdot M$) | **`1.00×`** inter-node `'x'` volume (`~12,500×` wire reduction vs `"face"` on 80 Ry `P=16`) | Unsplit `1×1` `"axis"` when `<= min(0.90·room, 0.84·B − base)`; **`"face"` SUMMA** strictly for indivisible orbits, unported routes, or CPU |
| **Class II** | **Per-$q$ Dense Linear Algebra** $O(N_\mu^3 N_q)$ | **Primary (large $N_\mu$):** bounded `B_q = k·P` waves (via `common.q_sweep.staged_q_sweep` when Route C fits) or 1-$q$-at-a-time 2D face `P(None, 'x', 'y')` (`M = 16 N_\mu^2 / P`) with **`O(1)`-in-$N_q$ Host RAM** (`DiskPoleSource`, reusable rank-local `QDiskSpill` for `chi0`/`C_q`/`B_q`, `DiskVStaticSource`) + consolidated **`SlabIO`** async contig prefetch/write (`open_prefetch`, `write_slab(..., async_contig=True)`, `early_alloc=True`, `expected_bytes=`) + `distrib_la` (`cuSOLVERMp` decoupled `mb=988 < 1024`, C++ buffer donation + in-place square-tile transpose: `eigh` `6M→4M`, Dyson LU `5M→3M+lu_ws`) + 2-GEMM `V_q` + GPU `hist16` `gn_ppm.fit` | Strict **`O(1)`** GPU (`3–4·M` beside $F_1$, or `3–4·M` with `F_1` vacated; zero monolithic $Q \cdot M$ on GPU) & **`O(1)` in $N_q$ Host RAM** (`1·M + 0.5 GB`) | Intra-solve 2D cyclic collectives on 1 $q$ at a time (or zero intra-solve comms in `B_q = k·P` Route C waves) | **Fast path (small $N_\mu$ / many GPUs):** `B_q = k·P` 1-$q$-per-GPU resharding `P(('x','y'), None, None)` (`[q_xy, μ, ν]`, `distrib_la` Route C) |
| **Class III** | **Mixed Basis Axes** (`G × μ`, `r × μ`, `b × μ`) | **Chunked streaming over the large outer axis** (band-chunked `WFN.h5`, Route-G Tier 1/2/3 `μ`-/`G`-batches with `RouteGHostPipeline` + bounded 1-batch async `ZStore` + `SlabIO.open_prefetch` tile prefetch, `k_t=1` dipole stream, `TILE_BYTES` sweeps, `G`-chunked Downfold `zeta_q.h5` with `SlabIO.open_prefetch`, Wave 28A Gen-2 `refine_face` (`ShardedCarriedBands`, lockstep 1-slot `u_grid`, G-sharded `ChunkMixer`, `FACE_NUFFT`), `O_DIRECT` export) | Strict **`O(1)`** (`<= 256–512 MiB` PJRT strips with `MADV_HUGEPAGE`; never materializes full `G × μ` or `N_b × N_G` on GPU) | Bounded chunk collectives; zero full-basis all-gathers | Resident Tier 1 (`ψ(G)` on GPU) when budget allows; automatic Tier 2/3 host or multi-pass streaming |
| **Bridged BSE** | **Iterative Exciton & Band Solvers** (200–500 matvecs) | **GPU-resident downfolded real `float64` $W_R$** across all $q$ (`8 N_k N_{\mu,\text{small}}^2 / P`), bridged from GW via Class II 1-$q$ `gw.downfold_cli` ($N_\mu \to N_{\mu,\text{small}}$); pure-Python `FFI_DIFF=0` `bse_stack_matvec` (always-on fused factorized exchange for TDA & full BSE with zero hoisted `M`, packed block-major `psi_c`/`psi_v` & k-leading `W_R`, asymmetric `(bm, bn)`, outer trial chunking) | **`< 0.3 GB/GPU`** coarse (`N_{\mu,\text{small}} \sim 6\text{–}8\text{k}`, `P=16`) | Zero PCIe/disk traffic inside Davidson / Haydock inner loop | `bse_densify` centroid-face tile scan for fine-grid `srlr`; `htransform` `admit_node_route` (`q-batched` vs `face`) |

### 1.1 Class I — Pair-Space / Time-Space Convolutions (`O(N_μ² N_k log N_k)`) {#class-1}

- **Canonical stages:** `chi0` (static, probe, COHSEX, and Tangential `integrate_response_group` via shared `run_chi_subtile_2d_axis`), `Sigma_c` (GN-PPM, HL-PPM, MPA, and Tangential `_tangential_subtile_realizer`), `Sigma_x`, and `sigma.invalid_static`. *(Remaining Class I ports: stream Tangential `model.h5:factor` `(b_X, b_Y)` per `(b, c)` slab, compress Stage 4 `spole.gram_reduction`, and port bispinor `photon_subtiles` & `sector_node`.)*
- **Canonical engine (`src/gw/subtile_stream.py`):**
  1. **Permanent `1× psi_parent`:** on square non-bispinor meshes, GW retains only `psi_nmu` ($F_1 = 16\,n_{\text{par}}\,N_b\,n_s\,\mu/P$, `8.71 GB/GPU` on `80 Ry` `86.9k` `P=16`), deriving transposed row slabs per slab via `to_transpose_partner` (`ppermute`) and contracting `C_q` via 4D `panel_matmul`.
  2. **Single grid owner (`SubTile2DGrid` / `select_subtile_2d_grid`) with uniform `0.84·B` headroom:** chooses `(N_\mu, N_\nu)` ($1 \le N_\nu \le N_\mu$) on intersection orbit cuts minimizing `(N_\mu N_\nu, N_\nu, N_\mu)` under `min(0.90·room, max(0, 0.84·B − base))` uniformly across both `1×1` gates and 2D sub-tiles (`86.9k`: `3×2` `49.97 GB`; `60k`: `3×1` `49.93 GB`).
  3. **Col-Outer $\nu_c$ / Row-Inner $\mu_b$ + chunked `lax.scan` gathers + `conj_b=True`:** outer $c$ gathers $S_\nu$ columns once over inter-node `'x'` (`1.00×` volume, deriving `proj_right_c` with zero second `all_gather`); inner $b$ gathers $S_\mu$ rows via `to_transpose_partner` + intra-node `'y'`. Non-leading gathers chunk via `lax.scan` (`<= 256–512 MiB` temp cap), and `lorrax_active_gemm_device(..., conj_b=True)` conjugates in registers (`1.00×` placement peak).
  4. **PJRT-safe streaming & amortized `finish()`:** `Sigma` streams `(Omega, B, B_odd)` / `V` / `W` in `<= 256–512 MiB` strips from `MemoryPoleSource` (`QHostSpill`) or `DiskPoleSource` (`RankLocalScratchFile`, `O(1)` Host RAM; `consume=True` strictly on final `(c, b)` tile); `chi0` writes directly into `QHostSpill` or `QDiskSpill`. One XLA executable serves all `(c, b)` slabs, and `amortized_slab_accumulation` reduces all slabs in `<= 2` `ordered_psum_scatter` calls.
- **Fallback:** `"face"` SUMMA (`distrib_la.panel_matmul`) strictly for indivisible orbits, unported routes, or CPU.

### 1.2 Class II — Per-$q$ Dense Linear Algebra (`O(N_μ³ N_q)`) {#class-2}

- **Canonical stages:** `isdf.core._factor_c_q_face` (1-$q$ donated `eigh` `6M→4M` → `QHostSpill`/`QDiskSpill`), `isdf.zeta_mubatch._contract_v_face_1q_host` (2-GEMM `V_q = conj(B M B^H)` gated on `write_zeta_file=False`, `N_G > 4.0·N_μ`, and `3.5·M <= 0.85·eff_room_1q`, GPU pre-D2H `_valid_vq_gpu_stats`, `SlabIO.open_prefetch`), 1-$q$ Dyson + fused GN-PPM (`gw.w_isdf._run_1q_host_staged_dyson`: decoupled `mb=988 < 1024` LU `2.44×` faster, C++ donation `5M→3M+lu_ws`, GPU `_omega_top16_hist_1q`, eager `q=0` head fold, `DirectW0SlabWriter`, `DiskPoleSource`), Gen-2 `centroid.refine_face` (TRS `9→5`, real TRIM `dpotrf`, all-$q$ Gram, FP32 `L_host` + FP64 IR/PCG), and `gw.downfold_run` (1-$q$ overlap congruence + `SlabIO.open_prefetch` + G-chunked `zeta_q.h5`).
- **Primary path (`O(1)` GPU & `O(1)`-in-$N_q$ Host RAM):** stream bounded `B_q = k·P` waves (via `common.q_sweep.staged_q_sweep` with overlapped `.prefetch()` / async D2H when Route C fits) or 1 $q$ onto `P(None, 'x', 'y')` (zero monolithic `Q·M` on GPU), vacate `F_1` when tight, store `V_q`/`W0` via `SlabIO` (`open_prefetch`, `early_alloc=True`, `async_contig=True`, `expected_bytes=`), and spill ephemeral operators/poles via `RankLocalScratchFile` (`DiskPoleSource`, `QDiskSpill`, `ZDiskSpill`, `1·M + 0.5 GB` active host RAM so `251 GiB == 503 GiB`).
- **Fast path (small $N_\mu$ / many GPUs):** 1-$q$-per-GPU resharding `P(('x', 'y'), None, None)` (`distrib_la` Route C) selected automatically by `distrib_la.decide_route` ([Dense LA](dense_linear_algebra.md)).

### 1.3 Class III — Mixed Basis Axes (`G × μ`, `r × μ`, `b × μ`) {#class-3}

- **Canonical stages:** band-chunked `WFN.h5` (`WfnLoader`, `psi_G_store` GPU `_conj_donate_program`), 3-tier Route-G `plan_zeta_route_g` (`RouteGHostPipeline` `128 MiB` H2D, `ZDiskSpill`/`ZStore`, `SlabIO.open_prefetch`), `dipole` (`k_t=1` star-wedge `<= min(16 GiB, 0.25·B)`), `kin_ion_io` (`TILE_BYTES`), `kmeans_isdf`/`sketch_select` (G-sharded `ChunkMixer <= 256 MiB`, `ShardedCarriedBands`, 1-slot `u_grid` `SphereBoxPlan` NUFFT), and `file_io.qe2wfn` (`O_DIRECT` parallel export).
- **Rule:** chunk over the large outer axis in `<= 256–512 MiB` PJRT-safe strips; never materialize `(G, μ)` or `(N_b, N_G)` on GPU.

### 1.4 Bridged BSE Domain (`bse.bse_jax`, `bandstructure.htransform`) {#bse-bridge}

- Iterative Davidson/Haydock loops run 200–500 matvecs and must keep `W_R` GPU-resident across all $q$ (never stream `W_R` over PCIe/disk per matvec).
- `gw.downfold_cli` bridges arbitrarily large GW $N_\mu$ (`45k–87k`) onto compact BSE bases (`6–8k`, [Downfold](../downfold.md)): real `float64` `W_R` (`8 N_k N_{\mu,s}^2 / P`, auto `complex128` fallback) fits in `< 0.3 GB/GPU` at `P=16`. `bse_stack_matvec` always fuses factorized exchange into the W `shard_map` for both TDA and full BSE (zero hoisted `M`), uses asymmetric `(bm, bn)` tiling, and outer-chunks trials past `TILE_BYTES`; ladder `w_bse` shares this path ([BSE](bse.md#w_bse-the-ladder-in-gw-screening)), and `htransform` stays `< 0.5 GB/GPU` via `admit_node_route`.

---

## 2. Kernel Layout & Backend Decision Tree {#decision-tree}

Given any new or modified distributed kernel, walk this decision tree from the
top:

```mermaid
flowchart TD
    START["New or modified distributed kernel"] --> Q1{"Outer-loop structure & dominant cost?"}

    Q1 -->|"Pair/time-space conv: O(N_mu^2 N_k log N_k)"| C1["CLASS I: Pair/Time-Space Convolution"]
    Q1 -->|"Per-q dense LA: O(N_mu^3 N_q)"| C2["CLASS II: Per-q Dense Linear Algebra"]
    Q1 -->|"Mixed basis: G x mu, r x mu, or b x mu"| C3["CLASS III: Mixed Basis Streaming"]
    Q1 -->|"Tight iterative matvec (200-500 iters)"| C4["BRIDGED BSE / INTERPOLATION"]

    C1 --> C1_DEV{"GPU accelerator & divisible orbit cuts?"}
    C1_DEV -->|"Yes, 1x1 fits 0.84*B headroom"| C1_AX1["1x1 axis (1x psi_parent, conj_b=True, chunked scan gathers)"]
    C1_DEV -->|"Yes, 1x1 exceeds 0.84*B"| C1_2D["CANONICAL: 2D (mu_b, nu_c) Sub-Tile axis (1x psi_parent + to_transpose_partner, select_subtile_2d_grid 0.84*B, chunked lax.scan gathers, DiskPoleSource / QDiskSpill)"]
    C1_DEV -->|"CPU or indivisible orbits or unported route"| C1_FACE["Fallback: 2D face SUMMA (panel_matmul, borrowed faces)"]

    C2 --> C2_FIT{"1-q whole matrix + ws fits 1 GPU (decide_route)?"}
    C2_FIT -->|"Yes (small N_mu or many GPUs)"| C2_FAST["FAST PATH: 1-q-per-GPU Route C batch P(('x','y'), None, None) + local cuSOLVER/rocSOLVER"]
    C2_FIT -->|"No (large N_mu / O(1) GPU & Host)"| C2_1Q["CANONICAL: 1-q 2D face P(None, 'x', 'y') via DiskPoleSource / QDiskSpill / SlabIO open_prefetch + async_contig + 2-GEMM V_q + mb=988 LU + GPU donation (eigh 4M, LU 3M+lu_ws)"]

    C3 --> C3_FIT{"Outer basis fits GPU HBM (Tier 1)?"}
    C3_FIT -->|"Yes"| C3_T1["Tier 1 resident + TILE_BYTES (1 GiB) inner chunks"]
    C3_FIT -->|"No"| C3_ST["CANONICAL: Chunked outer-axis stream (RouteGHostPipeline 128 MiB, async ZStore + SlabIO open_prefetch, WfnLoader 512 MiB, Gen-2 refine_face, O_DIRECT)"]

    C4 --> C4_BR["Downfold via Class II 1-q congruence (N_mu -> N_mu,small ~ 6-8k) -> GPU-resident float64 W_R (<0.3 GB/GPU) across q"]
```

---

## 3. Universal Scaling Law ("Jack's Ceiling"), Wave 28 10-Stage Table & Verified `16×A100-80GB` Ceilings {#scaling-ceiling}

> [!IMPORTANT]
> **Universal Scaling Law (Wave 28 Final-Boss):** With permanent **`1× psi_parent`**
> ($F_1$), **`O(1)`-in-$N_q$ Host RAM** (`DiskPoleSource` + reusable rank-local
> `QDiskSpill` for `chi0`/`C_q`/`B_q` + `SlabIO` async contiguous I/O), and
> **Class II GPU buffer donation + in-place square-tile transpose** (`eigh`
> `6M → 4M`, Dyson LU `5M + lu_ws → 3M + lu_ws`), a single 4-node
> **`16×A100-80GB` (`251 GiB` standard `gpu_ss11`)** allocation scales all the
> way from `86.9k` to **`N_μ ≈ 126k` (fresh) / `141.5k` (restart)** — identical
> to `503 GiB` `pod` nodes — and handles **`N_b` up to `139k–150k`** at compact
> refined `N_μ = 60k`!

### Reference Benchmark Units (80 Ry 8×8 MoS₂, `P = 16`, `4×4` A100-80GB)

Parameters: `192` atoms, `3×3×1` $k$ ($N_k = 9$, TRS-reduced $Q = n_{\text{par}} = 5$),
$N_b = 20{,}032$, $N_{b,\Sigma} = 1{,}216$, $n_s = 1$, $N_G = 724{,}500$,
$N_\mu = 86{,}910$ (padded carrier $\mu = 86{,}912$),
$N_{\mu,\text{small}} \approx 6\text{–}8\text{k}$, per-GPU planner budget
$B = 63.43\text{ GB}$, `4 ranks/node` (`251 GiB` `gpu_ss11` = `67.38 GB/rank`
physical / `53.90 GB/rank` @ 80% safe; `503 GiB` `pod` = `135.02 GB/rank`
physical / `108.02 GB/rank` @ 80% safe; `HOST_BASE = 9.00 GB`):

- **Single-$q$ 2D face:** $M = 16\,\mu^2 / P = N_\mu^2\text{ B} = \mathbf{7.55\text{ GB/GPU}}$ (`10.00 GB` at `100k`, `15.85 GB` at `126k`, `20.03 GB` at `141.5k`)
- **Full $Q$-wedge stack:** $Q \cdot M = 5 \cdot M = \mathbf{37.77\text{ GB/GPU}}$ (`50.00 GB` at `100k`)
- **Permanent `1× psi_parent` ($F_1$, Wave 28B):** $F_1 = 16\,n_{\text{par}}\,N_b\,n_s\,\mu / P = \mathbf{8.71\text{ GB/GPU}}$ *(half the legacy `2×` `17.41 GB/GPU`)*; at `60k / 20,032`: $F_1 = \mathbf{6.01\text{ GB/GPU}}$
- **GN-PPM poles:** `1.56·QM = 59.0 GB/rank` TRS (`94.4 GB/rank` non-TRS) → **`O(1)` Host RAM** (`<= 1·M` strip buffer) when `DiskPoleSource` (`LORRAX_DISK_POLES=auto`) is active.

### 10-Stage Universal Scaling Ceiling Table (Wave 28 Final-Boss)

| # | Pipeline Stage | Class | Canonical Mechanism (Wave 28 Final-Boss) | GPU HBM Formula (per rank) | 80 Ry `86.9k` `P=16` HBM / GPU | 80 Ry `P=16` Host RAM / rank (`O(1)`-in-$N_q$) | Scaling (`P`, `Q`) |
|---|---|---|---|---|---:|---:|---|
| **1** | **DFT → `WFN.h5`** (`file_io.qe2wfn`) | III | Aligned contiguous HDF5 + parallel `O_DIRECT` `os.pwrite` (`--workers N`) | CPU-only | `0 GB` | `~4–8 GB` | `O(1)` |
| **2** | **Centroids & Coulomb Refine** (`kmeans_cli`, `refine_face`) | II + III | Gen-2 `refine_face`: TRS `9→5`, real `dpotrf`/`dpotrs` on TRIM $q$, single-pass subtile-outer all-$q$ Gram, FP32 `L_host` + FP64 IR/PCG, G-sharded `ChunkMixer`, lockstep 1-slot `u_grid` (`<= 256 MiB`) | `~2–3·M + 1-slot u_grid` | **`<= 30 GB`** *(was `701 GB`)* | `<= 25 GB` (capped `<= 35%` avail) | `O(1)` |
| **3** | **Dipole & Kin-Ion** (`get_dipole_mtxels`, `kin_ion_io`) | III | `k_t=1` star-wedge auto-stream (`<= 16 GiB`) + `mtxel_sweep` `TILE_BYTES = 1 GiB` band chunks | `min(16 GiB, 0.25·B)` / `TILE_BYTES` | **`<= 16 GB`** | `~10–20 GB` | `O(1)` |
| **4** | **ISDF Load, `C_q` & 1-$q$ `eigh(B)`** (`psi_G_store`, `isdf.core`) | III + II | Permanent `1× psi_parent` (`-8.71 GB`, GPU `_conj_donate_program` + `_parallel_copy_2d`); 4D `panel_matmul` `C_q` → `QHostSpill`/`QDiskSpill`; 1-$q$ `eigh` with C++ donation (`6M→4M`) + `F_1` vacate when tight | `C_q`: `F_1 + 2·M`; `eigh`: `4·M` (`6·M` pre-don) + ctx | **`~31–46 GB`** *(was `70.3 GB`)* | **`~25–32 GB`** w/ `QDiskSpill` *(else `~47 GB`)* | `O(1)` |
| **5** | **Route-G $\zeta_q(G)$ & 1-$q$ 2-GEMM `V_q` / Restart** (`zeta_mubatch`, `restart_bundle`) | III + II | `plan_zeta_route_g` Tiers 1/2/3 (`b_host_staged=True`, `RouteGHostPipeline`, bounded 1-batch async `ZStore` + `expected_bytes=` prestripe) → `SlabIO.open_prefetch` → **2-GEMM `V_q = conj(B M B^H)`** (`<= 3·M + panels`) + GPU stats (`_valid_vq_gpu_stats`) + `SlabIO.write_slab(..., async_contig=True)` | Finalize: `F_1 + 3·M + panels`; Restart: `DiskVStaticSource` | **`~32–38 GB`** *(was `77.8 GB`)* | **`~25–32 GB`** (`O(1)` disk `ZStore` + `QDiskSpill`) | `O(1)` |
| **6** | **Bare Exchange `Σ_x` & `sigma.invalid_static`** (`cohsex_sigma`, `ppm_sigma`) | I | 2D $(\mu_b, \nu_c)$ sub-tile `"axis"` on `1× psi_parent` streaming `V_q` / `W` sub-tiles from `DiskVStaticSource` / `SlabIO` (`0` monolithic `Q·M` GPU) | `F_1 + psi_sub + Q·M/(N_μ N_ν) + row_pass` | **`~24–34 GB`** *(was `60.3 GB`)* | **`~15–20 GB`** (`DiskVStaticSource`) | `O(1)` |
| **7** | **Screening `χ₀(0, iω_p)` & 1-$q$ Dyson `W` (`mb=988`) + GPU `hist16` GN-PPM** (`w_isdf`, `screening`, `minimax_screening`, `mpa.poles`) | I + II | `χ₀`: 2D sub-tile `"axis"` (`1× psi_parent`, chunked `lax.scan` gathers, `0.84·B` headroom) → `QHostSpill`/`QDiskSpill`; Dyson: 1-$q$ T2 `mb=988` (`2.44×` faster) + C++ donation (`5M→3M+lu_ws`) + `SlabIO.open_prefetch` `V_q` + `DirectW0SlabWriter` (`async_contig=True`) + fused 1-$q$ GN-PPM + GPU `hist16` (`_omega_top16_hist_1q`) + `DiskPoleSource` (`LORRAX_DISK_POLES=auto`) | `χ₀`: `F_1 + psi_sub + acc_sub`; Dyson: `3·M + lu_ws` (`5·M+lu` pre-don) + ctx | `χ₀`: **`~45–50 GB`**; Dyson: **`~33–48 GB`** (`F_1` vacated when tight) | **`~25–36 GB`** w/ `DiskPoleSource` + `QDiskSpill` *(else `~47–83 GB`)* | `O(1)` |
| **8** | **Dynamic Self-Energy `Σ_c(ω)`** (`mpa/sigma.py`, `ppm_tau_kernel`) | I | 2D $(\mu_b, \nu_c)$ Col-Outer/Row-Inner sub-tile `"axis"` (`1× psi_parent`, `3×2` at `86.9k` / `3×1` at `60k`, chunked `lax.scan` gathers, `0.84·B` headroom, `conj_b=True`, amortized `finish()`) streaming from `DiskPoleSource` / `MemoryPoleSource` | `F_1 + psi_sub + 1.5·Q·M/(N_μ N_ν) + row_pass` | **`49.97 GB`** (`3×2`, `78.8%`! `60k`: **`49.93 GB`** `3×1`) | **`~20–30 GB`** w/ `DiskPoleSource` *(else `~68 GB`)* | `O(1)` |
| **9** | **Basis Downfold** (`gw.downfold_cli`, `downfold_run`) | II | 1-$q$ overlap congruence ($86.9\text{k} \to 6\text{–}8\text{k}$), hoisted `_pair_density_gram_parent_hoisted`, **`SlabIO.open_prefetch`** overlapping `1.21 TB` `V_q`/`W0` reads (`3–5×` faster), `G`-chunked `zeta_q.h5` transport | `~2·M + 2·T_q` | **`~16–18 GB`** | `~10–15 GB` | `O(1)` |
| **10** | **Optical BSE & QP Bands** (`bse_jax`, `bse_stack_matvec`, `htransform`) | Bridged BSE / II | GPU-resident real `float64` downfolded $W_R$ (`8 N_k N_{\mu,s}^2 / P`); pure-Python `FFI_DIFF=0` matvec; `htransform` nodal `f(H)_R` + `L_R` (`admit_node_route`) | BSE: `8 N_k N_{\mu,s}^2 / P`; `htransform`: `32 N_k N_B^2 / P` | BSE coarse **`< 0.3 GB`** (`12×12` fine `~3.0 GB`); `htransform` **`< 0.5 GB`** | `~10 GB` | `O(1)` |

### Verified `16×A100-80GB` (`251 GiB` vs `503 GiB`) Scaling Ceiling Table {#ceiling-table-16gpu}

Computed directly from `common.memory_plan.build_gw_memory_plan` and
`build_kmeans_memory_plan` on **`P = 16` (`4×4` A100-80GB, `B = 63.43 GB/GPU`,
`3×3×1` TRS `Q = 5`, `gn_ppm`, `linalg="distributed"`, `persist_w0=True`,
`4 ranks/node`)** at the `80 Ry` supercell ratio `N_μ / N_b = 4.34` (`86,910 / 20,032`):

| Architecture Configuration | `251 GiB` `gpu_ss11` Fresh (`H<=80%` / `<=100%`) | `251 GiB` `gpu_ss11` Restart (`H<=80%` / `<=100%`) | `503 GiB` `pod` Fresh (`H<=80%`) | `503 GiB` `pod` Restart (`H<=80%` / `<=100%`) | Binding Wall |
|---|---|---|---|---|---|
| **Pre-W28E baseline (`c7bff7098`)** | `88,190 / 20,327` | `94,751 / 21,839` *(99,614)* | `102,813 / 23,698` | `105,087 / 24,222` | `vacate_host_cap` / `c_host_stream` / late `DiskPoleSource` bugs |
| **Planner fixes (`vac_cap` + early `DiskPoleSource`)** | `94,159 / 21,703` *(97,401)* | `94,745 / 21,838` *(99,628)* | `102,812 / 23,697` | `110,312 / 25,426` | `251 GiB`: Host `5M` wall; `503 GiB`: GPU S2 `6M` / S3 `5M+lu` |
| **+ `O(1)`-in-$N_q$ `QDiskSpill` (`chi0`/`C_q`/`B_q`)** | **`102,812 / 23,697`** (`H=32.3 GB`!) | **`110,312 / 25,426`** (`H=35.7 GB`!) | `102,812 / 23,697` | `110,312 / 25,426` | **GPU-only!** `251 GiB == 503 GiB`: S2 `6M` / S3 `5M+lu` |
| **+ GPU donation (`-1M` eigh, `-2M` LU) alone** | `94,745 / 21,838` *(101,523)* | `94,745 / 21,838` *(108,046)* | `112,617 / 25,957` | `126,855 / 29,239` *(141,542)* | `251 GiB`: blocked at `94.7k` by Host `5M`! |
| **Final-Boss (`QDiskSpill` + `-1M` eigh / `-2M` LU)** | **`112,617 / 25,957`** (`H=36.8 GB`) | **`141,542 / 32,624`** (`H=52.6 GB / 78%`) | `112,617 / 25,957` | **`141,542 / 32,624`** | GPU: S2 `5M=63.4 GB` / S3 `3M+lu=63.4 GB` |
| **Final-Boss (`QDiskSpill` + `-2M` eigh / `-2M` LU)** | **`125,917 / 29,023`** (`H=43.6 GB / 65%`) | **`141,542 / 32,624`** (`H=52.6 GB / 78%`) | **`125,917 / 29,023`** | **`141,542 / 32,624`** | **GPU: S2 `4M=63.4 GB` / S3 `3M+lu=63.4 GB` (`M=20.03 GB, lu=3.33 GB`)** |

*Compact-basis ratio (`N_μ / N_b = 3.00`, refined centroids):* Final-Boss (`QDiskSpill` + `-2M/-2M` donation) lifts `251 GiB` to **`(125,917, 41,972)` fresh** (`H = 51.8 GB / 77%`) and **`(129,023, 43,008)` @ 80% / `(141,542, 47,181)` @ 93% restart** — matching `503 GiB` with zero extra GPUs.

#### Fixed-$N_\mu$ Band-Scaling Ceilings & `kmeans_cli` Headroom (`16×A100-80GB`)

- **G0W0 mode (`nb_sigma = 1,216`, `nb_chi = N_b` swept):**
  - **Compact refined `N_μ = 60,000`:** **`N_b = 139,414`** (`251 GiB` fresh, `H=77%`), **`N_b = 144,257`** (`251 GiB` restart, `H=67%`), **`N_b = 150,039`** (`503 GiB` fresh/restart, `F_1 = 45.0 GB`!). All `N_b = 20k..100k` run at `50.6–53.3 GB/GPU`.
  - **Raw `N_μ = 86,910`:** `N_b = 41,640` (`251 GiB` fresh) / `54,062` (restart / `503 GiB`), rising to **`~110,000`** with `QDiskSpill` + GPU donation (`F_1 = 47.8 GB`, `chi0/Sigma` `30×26` sub-tiles).
  - **Large `N_μ = 100,000`:** `N_b = 41,757` (`503 GiB`), rising to **`~95,000`** with `QDiskSpill` + GPU donation (`F_1 = 47.5 GB`).
- **Full-band QSGW caveat (`nb_sigma == N_b`):** Stage 5 `QP Hamiltonian` (`27 · nb_sigma²`) independently hits `63.43 GB` at **`nb_sigma = 48,468`** regardless of `N_μ` or node RAM.
- **`kmeans_cli` + `refine_face` (`os = 1.0`, `face`):** admits up to **`N_μ = 191,000`** (fixed PW) / **`179,900`** (scaled PW) at `63.4 GB` (`213.1k` at `75 GB` card limit; `~2×` GW headroom, never Host-bound).
- **End-to-end `16×A100-80GB` speedup:** **`~1.5–2.0×`** faster at fixed `86,910` (`2.44×` `mb=988` Dyson LU, `-8.71 GB` `1× psi_parent`, 2-GEMM `V_q`, GPU stats/`hist16`, `SlabIO` async overlap, `3–5×` Gen-2 `refine_face`), and **`~3.5–5.0×`** faster end-to-end when paired with compact refined `60,000` (`3.04×` fewer $O(N_\mu^3)$ FLOPs → `~7.4×` faster Dyson LU, `2.10×` less $O(N_\mu^2)$ compute & I/O, `3×1` `Sigma` / `2×1` `chi0`).

### Post-Wave-32 Architecture Status & Open Frontier {#follow-ups}

- **Current closed baseline (post-Wave-32, `ABI = 15`, 31 auto-discovered AST lint suites):**
  - **Class I & II scaling closure:** permanent `1× psi_parent`, chunked `lax.scan` slab gathers, uniform `0.84·B` headroom across `1×1` & `2D` `SubTile2DGrid` `"axis"` (`χ₀`, `Σ_c`, `Σ_x`, `invalid_static`, Tangential `χ₀` & `Σ_c`), decoupled `mb=988 < 1024` Dyson LU (`2.44×` faster), `cuSOLVERMp` C++ buffer donation + in-place square-tile transpose (`eigh` `6M→4M`, Dyson LU `5M→3M+lu_ws`, trace-safe `donate=False` default + `A is B` aliasing guard), 2-GEMM `V_q = conj(B M B^H)`, GPU pre-D2H stats & `hist16`, and Gen-2 `refine_face` (`40.1 s` live on `4×A100`).
  - **Single-owner I/O, scratch & FFT substrates:** `SlabIO` (`_slab_io_contig.py`: `open_prefetch`, `write_slab(..., async_contig=True)`, `early_alloc=True`, `expected_bytes=`, PHDF5 `has_side_effect=True` Rule 9D, `COMMIT_STATE=1` abort guards Rule 9E); unified **`RankLocalScratchFile`** (`_rank_local_scratch.py`) backing `QDiskSpill`, contiguous POSIX `ZDiskSpill`, and `DiskPoleStore`/`DiskPoleSource` (`unlink_on_open=True`, `POSIX_FADV_DONTNEED`, `<= 256 MiB` stage cap, `agree_io_error`, `QSpillBase` Rules 9A–9B); **`SphereBoxPlan`** (`common/sphere_fft.py`, D2 `psi_nmu_parent` reuse in `zeta_mubatch`, zero direct-DFT ratchets); unified `ArtifactIdentity` provenance, zero-SciPy `minimax`, LLL 3D mini-BZ Voronoi, RAII C++ FFI error agreement, and ROCm `f64` `LRX_ACC_F64` + `eigh` consensus guards.
  - **Live Perlmutter `4×A100-80GB` Gate (`Job 63174833`, fresh ABI-15 FFI):** `22/22 tests/hsuite` PASS across all 4 ranks (`162.1 s` warm / `387.2 s` cold fresh FFI); `MoS₂ 4×4` Resident warm `111.12 s` (`0.000e+00 eV`); `L4` Tight `3.2 GB` (`QDiskSpill` + `DiskPoleStore`) `250.29 s` (`14.81 GB/rank`, `0` orphans); `L4b` Tier-3 `ZDiskSpill` `262.18 s` (`8.00 GB/rank` / `31.99 GB/node`, `2.08×` lower host RAM, `0` orphans); `L5` `kmeans_cli 2048 --refine coulomb` `40.12 s`.
- **Open post-Wave-30 follow-ups:**
  1. **Tangential large-$N_\mu$ factor streaming & Stage 4 compression:** stream `(b_X[b], b_Y[c])` (`model.h5:factor`) per `(b, c)` slab inside Seam D's `SubTile2DGrid` `"axis"` `Σ_c` and compress Stage 4 `spole.gram_reduction` / `passivity_held`.
  2. **Fused static + probe $\chi_0(0, i\omega_p)$ (Class I):** evaluate both in one shared 2D sub-tile sweep, halving GN-PPM $\chi_0$ Green-build GEMMs and gathers.
  3. **Remaining Class I & I/O ports:** port bispinor `photon_subtiles` & `sector_node` onto `SubTile2DGrid`, add async `SlabIO.open_prefetch` WFN band-chunk reads, and add Frontier ROCm dense-LA donation (`6M → 4M`).

---

## 4. Unified Nomenclature Glossary {#glossary}

Use these canonical terms in code, logs, PR descriptions, and docs instead of
ad-hoc wave nicknames:

| Legacy / Colloquial Term | Canonical Name | Class | Owning Module / Symbol |
|---|---|---|---|
| `"Scheme D"`, `"2D axis"`, `"K-slab poles"`, `"axis vs face"` | **2D $(\mu_b, \nu_c)$ Sub-Tile `"axis"` over `1× psi_parent`** | Class I | `gw.subtile_stream` (`SubTile2DGrid`, `select_subtile_2d_grid`, `gather_col_slab_program`, `gather_row_slab_program`, `to_transpose_partner`) |
| `"1-q host Dyson"`, `"Tier-2 Dyson"`, `"T2"` | **1-$q$ Host/Disk-Staged Dyson (T2, `mb=988`, donated `3M+lu_ws`)** | Class II | `gw.w_isdf._run_1q_host_staged_dyson`, `gw.screening.screening_host_staging_plan`, `distrib_la._cusolvermp._LU_BLOCK_MAX` |
| `"Route C"`, `"local-batch"`, `"q-batched"` | **1-$q$-per-GPU Batch Layout** (`P(('x','y'), None, None)`) | Class II (fast path) | `distrib_la.decide_route`, `distrib_la._batch_reshard` |
| `"SUMMA"`, `"face"` | **2D Face SUMMA** (`P(None, 'x', 'y')`) | Class I fallback / Class II | `distrib_la.panel_matmul`, `distrib_la.cuda_lhs_jit` |
| `"direct W0"`, `"disk W0"`, `"disk V"`, `"disk poles"`, `"QDiskSpill"`, `"ZDiskSpill"` | **`O(1)`-in-$N_q$ Disk-Backed Operator & Pole Tiers** (`RankLocalScratchFile` for `QDiskSpill`/`ZDiskSpill`/`DiskPoleSource`; `SlabIO` for `DirectW0SlabWriter`/`DiskVStaticSource`) | Class I & II | `file_io._rank_local_scratch.RankLocalScratchFile`, `file_io.slab_io.SlabIO` (`open_prefetch`, `async_contig=True`, `early_alloc=True`), `gw.mpa.poles.DiskPoleSource`, `gw.gw_output.DirectW0SlabWriter`, `file_io.restart_bundle.DiskVStaticSource` |
| `"2-GEMM V_q"`, `"GPU hist16"` | **2-GEMM `V_q = conj(B M B^H)` & GPU Pre-D2H Stats / `hist16`** | Class II | `isdf.zeta_mubatch._contract_v_face_1q_host`, `gw.v_q_g_flat._valid_vq_gpu_stats`, `gw.minimax_screening._omega_top16_hist_1q` |
| `"ag_w27_refine_face"`, `"face refine"` | **Gen-2 1-$q$ Face Coulomb Refinement** (TRS `9→5`, real TRIM `dpotrf`/`dpotrs`, subtile-outer all-$q$ Gram, FP32 `L_host` + FP64 IR/PCG) | Class II + III | `centroid.refine_face`, `centroid.refine_stage`, `centroid.es_nufft` |
| `"Route-G host stream"`, `"Tier 2/3"` | **3-Tier Route-G Pipeline (`RouteGHostPipeline` & Bounded 1-Batch Async `ZStore`)** | Class III | `gw.gflat_memory_model.plan_zeta_route_g`, `isdf.zeta_mubatch.{RouteGHostPipeline,ZStore}` |
| `"512 MiB strips"`, `"PJRT safe H2D/D2H"` | **Central PJRT-Safe `<= 256–512 MiB` Streaming (`MADV_HUGEPAGE`, `_parallel_copy_2d`, Double-Buffered H2D)** | Class I & II | `common.collectives` (`HostSpill`, `QHostSpill`, `AsyncQHostWriter`, `_parallel_copy_2d`, `stream_q_host_subtile_4d`, `write_q_host_subtile`) |
| `"amortized finish"`, `"deferred slab reduce"` | **Cross-Slab Amortized `DeviceOmegaAccumulator.finish()`** | Class I | `gw.ppm_accumulators.DeviceOmegaAccumulator` (`begin_slab_accumulation`, `finish_slab_accumulation`, `abort_slab_accumulation`) |
| `"downfold"`, `"small W"` | **1-$q$ Congruence Downfold + `SlabIO.open_prefetch` + `G`-Chunked `zeta_q.h5`** ($N_\mu \to N_{\mu,\text{small}}$) | Class II → Bridged BSE | `gw.downfold_cli`, `gw.downfold_run.{run_downfold,_stream_transport_zeta_1q,_pair_density_gram_parent_hoisted}` |

---

## 5. Boundary Rules & Rejected Anti-Patterns {#boundaries}

### When to Keep `"face"` SUMMA

Keep `"face"` SUMMA (`distrib_la.panel_matmul` with borrowed canonical faces and
active-panel prefetch) **only** in three cases:

1. **Indivisible orbits:** `orbit_cuts` returns empty (`col_cuts == ()` and
   `row_cuts == ()`), so no orbit-closed `(N_\mu, N_\nu)` partition exists.
2. **Unported Class I routes:** bispinor `photon_subtiles` / `sector_node` until
   ported onto `SubTile2DGrid` (Tangential `chi0` `integrate_response_group` and
   `Sigma_c` `_tangential_subtile_realizer` now run on `SubTile2DGrid` `"axis"`).
3. **`JAX_PLATFORMS=cpu`:** host RAM *is* device RAM, so GPU-style host spills
   (`QHostSpill`) only add copies without freeing memory.

### When to Keep Tier-1 GPU-Resident & Tier-2 Host-Resident Paths

**Tier-1 GPU-resident** (small/moderate systems and `TDGW` collision loops) and
**Tier-2 Host-resident** (moderate systems whose operators/poles fit cleanly in
node RAM) remain first-class zero-tax paths:

- Never spawn async staging thread pools, allocate extra staging buffers, or
  spill `W_static` / `V_q` / poles to host or disk when operands fit within HBM
  (`<= 0.85·B`, or host RAM for Tier-2); honor `LORRAX_TIER_PIN=auto|gpu|host`
  and `LORRAX_DISK_Q_SPILL=auto|1|0`.
- Gate every asymptotic rewrite on an explicit analytic crossover (e.g.,
  `N_G > 4.0 * N_μ` + `3.5·M <= 0.85·eff_room_1q` for 2-GEMM `V_q`), short-circuit cheap local budget checks
  before calling collective `host_bytes_per_process()`, and hoist invariant
  projections (`T_base[iq]`, TDGW `psi_mun`) outside iterative hot loops
  ([Quality patterns §12.9](../dev/QUALITY_PATTERNS.md#bug-class-9)).

### When to Keep BSE GPU-Resident

Keep `W_R` GPU-resident across all $q$ in `bse.bse_jax` whenever
`gw.downfold_cli` compresses the GW basis to $N_{\mu,\text{small}} \sim 6\text{–}8\text{k}$
(float64 `W_R` `< 0.3 GB/GPU` coarse, a few GB fine). Never introduce per-matvec
host/disk streaming inside Davidson or Haydock: bridge large GW $N_\mu$ through
Class II 1-$q$ downfolding instead. Ladder screening (`screening_diagrams = w_bse`)
operates under the same GPU-resident rule on modest correlated systems (up to
~30 atoms on a 4-GPU NVLink node) and refuses upfront via
`GATE w_bse_memory_limit` when `W_R` plus Krylov scratch exceeds the device
envelope rather than streaming `W_R` over PCIe ([BSE](bse.md#memory-envelope-scaling-regime-and-progress)).

### Rejected Anti-Patterns (Do Not Re-Introduce)

1. **Double-buffered `(c, b)` sub-tile prefetch in Class I:**
   Prefetching the next `(c, b)` sub-tile (`psi_left_{b+1}` + `proj_left_{b+1}`
   + `(Omega, B)_{b+1}`) **doubles** the active GPU sub-tile live set (`2×`),
   forcing finer `(N_\mu, N_\nu)` grids and smaller GEMMs while hiding `< 1–3%`
   of multi-window $\tau$-sweep wall time (intra-node NVLink `'y'` gather +
   `<= 512 MiB` strip H2D is tiny compared to `kconv` + GEMMs). Worse,
   overlapping large H2D against concurrent GPU compute/D2H violates the
   `PINNED_BURST_FLUSH_BYTES = 512 MiB` PJRT pinned-pool cap.
2. **Band-chunking the Green build instead of 2D $(\mu_b, \nu_c)$ sub-tiling:**
   Band-chunking (`G = \sum_c \psi_c \psi_c^\dagger`) is structurally identical
   to `"face"` SUMMA along $N_b$: it re-writes the `R × S_\nu` Green tile in HBM
   on every band chunk, repeats inter-node `'x'` AllGathers across every row
   pass and every $\tau$ node (`~12,500×` wire amplification at 80 Ry `P=16`),
   and does **not** shrink the `Q·M` interaction/pole tile or the `N_{b,\Sigma}`
   QP projector. 2D $(\mu_b, \nu_c)$ sub-tiling shrinks **all three** (`psi`,
   `psi_proj`, and `Q·M`) simultaneously to `O(1)` HBM at `1.00×` FLOPs and
   `1.00×` inter-node `'x'` traffic.
3. **Monolithic `(Q, μ, μ)` GPU materialization under host-staged routes:**
   Materializing all $Q$ faces on GPU (`37.8 GB/GPU` at `86.9k`) re-opens the
   exact `Q·M` HBM cliffs closed in Wave 27D and triggers multi-GB permanent PJRT
   pinned BFC host locks ([Quality patterns #3 & #5](../dev/QUALITY_PATTERNS.md)).
4. **Off-main-thread JAX / NCCL / MPI / collective-HDF5 dispatch or bespoke POSIX I/O outside `SlabIO`:**
   Never run `jax.device_put`, `shard_map`, `SlabIO` PHDF5, or `h5py` inside a
   background worker thread concurrently with NCCL/Dyson, and never leak raw
   `os.pread`/`os.pwrite`/`H5Dget_offset` into drivers. All async contiguous
   prefetching and writing goes exclusively through `SlabIO`'s internal
   `_slab_io_contig.py` engine (pure POSIX on private fds + `_parallel_copy_2d`
   + sticky `agree_io_error`; see the full catalog of all 10 systemic bug classes
   in [Quality patterns §12](../dev/QUALITY_PATTERNS.md#systemic-bug-classes)).
