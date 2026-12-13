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
- **Six-lane PCIe H2D/D2H overlap, `QHostSpill`, and sync barriers:** [GWJAX async offload & residency Gantt](gw_async_offload_gantt.md).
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
| **Class I** | **Pair-Space / Time-Space Convolutions** $O(N_\mu^2 N_k \log N_k)$ | **2D $(\mu_b, \nu_c)$ Sub-Tile `"axis"`** (`SubTile2DGrid` / `select_subtile_2d_grid` in `gw.subtile_stream`), Col-Outer $\nu_c$ / Row-Inner $\mu_b$, `conj_b=True`, `<= 512 MiB` 2D host strips, amortized `finish()` | Strict **`O(1)`** in both $P$ and $Q$ (`1/N_\mu`, `1/N_\nu` on $\psi$ & $\psi_{\text{proj}}$, `1/(N_\mu N_\nu)` on $Q \cdot M$) | **`1.00×`** inter-node `'x'` volume (`~12,500×` wire reduction vs `"face"` on 80 Ry `P=16`) | Unsplit `1×1` `"axis"` when it fits; **`"face"` SUMMA** strictly for indivisible orbits, unported routes, or CPU |
| **Class II** | **Per-$q$ Dense Linear Algebra** $O(N_\mu^3 N_q)$ | **Primary (large $N_\mu$):** 1-$q$-at-a-time 2D face `P(None, 'x', 'y')` (`M = 16 N_\mu^2 / P`) with `QHostSpill` (`ZetaG._contract_v_face_1q_host(..., return_host_spill=True)`, `write_1q_face_sharded` `<= 256 MiB` `"as-is"` Lustre writes, `restart=true` 1-$q$ `QHostSpill` reload) or `SlabIO` disk backing (`DirectW0SlabWriter`, `read_1q_face_sharded`) + `distrib_la` (`cuSOLVERMp` / `ELPA` / `ScaLAPACK` / `rocSOLVER` / `_native2d.cholesky`) | Strict **`O(1)`** (`1–4·M` beside $F$; zero monolithic $Q \cdot M$ on GPU) | Intra-solve 2D cyclic collectives on 1 $q$ at a time | **Fast path (small $N_\mu$ / many GPUs):** 1-$q$-per-GPU resharding `P(('x','y'), None, None)` (`[q_xy, μ, ν]`, `distrib_la` Route C) |
| **Class III** | **Mixed Basis Axes** (`G × μ`, `r × μ`, `b × μ`) | **Chunked streaming over the large outer axis** (band-chunked `WFN.h5`, Route-G Tier 1/2/3 `μ`-/`G`-batches with persistent 1-thread `RouteGHostPipeline` & Tier-2 `b_host_staged=True`, `k_t=1` dipole stream, `TILE_BYTES` sweeps, `256 MiB` `G`-chunked Downfold `zeta_q.h5`, `FACE_NUFFT` NUFFT grids + `ag_w27_refine_face` branch `ShardedCarriedBands` / `build_kb_grids`, `O_DIRECT` export) | Strict **`O(1)`** (`<= 512 MiB` PJRT strips with `MADV_HUGEPAGE`; never materializes full `G × μ` or `N_b × N_G` on GPU) | Bounded chunk collectives; zero full-basis all-gathers | Resident Tier 1 (`ψ(G)` on GPU) when budget allows; automatic Tier 2/3 host or multi-pass streaming |
| **Bridged BSE** | **Iterative Exciton & Band Solvers** (200–500 matvecs) | **GPU-resident downfolded real `float64` $W_R$** across all $q$ (`8 N_k N_{\mu,\text{small}}^2 / P`), bridged from GW via Class II 1-$q$ `gw.downfold_cli` ($N_\mu \to N_{\mu,\text{small}}$); pure-Python `FFI_DIFF=0` `bse_stack_matvec` (fused `factorized_v`, packed block-major `psi_c`/`psi_v` & k-leading `W_R`, asymmetric `(bm, bn)`, outer trial chunking) | **`< 0.3 GB/GPU`** coarse (`N_{\mu,\text{small}} \sim 6\text{–}8\text{k}`, `P=16`) | Zero PCIe/disk traffic inside Davidson / Haydock inner loop | `bse_densify` centroid-face tile scan for fine-grid `srlr`; `htransform` `admit_node_route` (`q-batched` vs `face`) |

### 1.1 Class I — Pair-Space / Time-Space Convolutions (`O(N_μ² N_k log N_k)`) {#class-1}

- **Canonical stages:**
  - *Implemented on 2D Sub-Tile `"axis"`:* `chi0` (static $\chi_0(0)$, probe $\chi_0(i\omega_p)$, COHSEX), `Sigma_c` (GN-PPM, HL-PPM, MPA), `Sigma_x`, and `sigma.invalid_static` (the latter two closed in Wave 27D).
  - *Post-80 Ry follow-ups to port onto the same owner:* tangential/MPA `chi0` `direct_subtiles`, `tangential Sigma_c`, and bispinor `photon_subtiles` & `sector_node`.
- **Canonical engine (`src/gw/subtile_stream.py`):**
  1. **Single grid owner (`SubTile2DGrid` / `select_subtile_2d_grid`):** computes intersection orbit cuts from `(lsrc, rsrc)` (`orbit_cuts`) and searches `(N_\mu, N_\nu)` with `1 <= N_\nu <= N_\mu` minimizing `(N_\mu \cdot N_\nu,\; N_\nu,\; N_\mu)` so sub-tile count and inter-node column passes stay minimal.
  2. **Col-Outer $\nu_c$ / Row-Inner $\mu_b$ execution order:**
     - Outer loop over column slabs $c = 0 \dots N_\nu - 1$ gathers $S_\nu$ columns of `psi_nmu` (and derives `proj_right_c` directly with zero second `all_gather`, masking dead columns outside `[clo, chi)` to `0.0`) over the **inter-node `'x'` axis** (`gather_col_slab_program`). Total inter-node `'x'` traffic across the entire stage is strictly **`1.00×`** the right wavefunction — a **`~12,500×` inter-node wire reduction** vs `"face"` SUMMA on 80 Ry `P = 16`, where `"face"` re-gathers over `'x'` on every row pass of every $\tau$ node.
     - Inner loop over row slabs $b = 0 \dots N_\mu - 1$ gathers $S_\mu$ rows of `psi_mun` (and derives `proj_left_b`) over the **intra-node `'y'` axis** (`gather_row_slab_program`; maps 1:1 to NVLink on 4-GPU Perlmutter nodes where $p_y = 4$).
  3. **In-register conjugation (`conj_b=True`, `1.00×` placement peak):** `lorrax_active_gemm_device(..., conj_b=True)` conjugates $B$ in registers on load across CUDA DMMA and ROCm MFMA (`uses_device_conj_b`), and local transpose/merge runs on the `1/p` face shard **before** `all_gather` — eliminating the `+psi_1` copy spike (`-29.2 GB` on 80 Ry, `-4.57 GB` on 50 Ry).
  4. **Central PJRT-safe `<= 512 MiB` streaming (`src/common/collectives.py`):**
     - All `HostSpill` / `QHostSpill` H2D and D2H paths route through central `<= 512 MiB` strip-chunked helpers with best-effort Linux `MADV_HUGEPAGE` on `>= 64 MiB` staging buffers (`LORRAX_HOST_HUGEPAGE=0` kill-switch) and a shared threaded host-copy pool (`_get_host_copy_pool`, released via `clear_collectives_staging_cache()`).
     - `Sigma` H2D reads `(Omega_bc, B_bc, B_odd_bc)` (or `V_bc` / `W_bc`) via `stream_q_host_subtile_4d` in `<= 512 MiB` strips with per-strip `jax.block_until_ready` and explicit `strip.delete()`, passing `consume=True` **strictly on the final `(c, b)` tile**.
     - `chi0` D2H writes live `[rlo:rhi, clo:chi]` directly into `allocate_q_host_spill(..., preallocate=True)` writable NumPy buffers via `write_q_host_subtile` (`<= 512 MiB` strips, zero monolithic `Q·M` GPU accumulator).
  5. **Zero wasted FLOPs, 1 compiled executable, & amortized `finish()`:** every `(c, b)` slab shares **one** compiled XLA executable at padded `(S_\mu, S_\nu)` with traced `(rs, rlo, rhi, cs, clo, chi)`, `window_load_2d` masking dead entries to `-1`, per-window metadata hoisted once outside `(c, b)`, and `DeviceOmegaAccumulator.begin_slab_accumulation()` / `finish_slab_accumulation()` amortizing all `(c, b)` reductions into **`<= 2` `ordered_psum_scatter` collectives** whenever `2 * local_acc_bytes <= 512 MiB`.
- **Fallback rule:** `"face"` SUMMA (`distrib_la.panel_matmul`) is kept strictly for indivisible orbits (`col_cuts == ()` / `row_cuts == ()`), unported routes, or `JAX_PLATFORMS=cpu`.

### 1.2 Class II — Per-$q$ Dense Linear Algebra (`O(N_μ³ N_q)`) {#class-2}

- **Canonical stages:**
  - ISDF metric eigensolve $C_q \to B_q$ (`isdf.core._factor_c_q_face`),
  - Coulomb contraction $V_q = \langle \zeta_q | v_q | \zeta_q \rangle$ (`isdf.zeta_mubatch._contract_v_face_1q_host`),
  - Dyson screening $W_q = (1 - V_q \chi_{0,q})^{-1} V_q$ + fused per-$q$ GN-PPM / HL-PPM / tangential model extraction (`gw.w_isdf._run_1q_host_staged_dyson`, `gw.screening`), followed by host-direct radix bit-bisection `finalize_host_staged_gn_ppm_fit` (`0 B` GPU HBM) and in-place threaded `b_odd_cpu` (`gw.minimax_screening._inplace_b_odd_cpu_host`),
  - **1-$q$ Coulomb-refine `face` Cholesky + host-staged Recycled-L PCG** (`centroid.refine_face`, current `distrib_la.plan("cholesky", ...)` / `_native2d.cholesky` / cuSOLVERMp `potrf`; `ag_w27_refine_face` branch adds `distrib_la.cholesky_factor` / `cholesky_solve` via `native2d_chol` + TRS `9 → 5`),
  - `gw.downfold_cli` 1-$q$ overlap congruence ($N_\mu \to N_{\mu,\text{small}}$, `gw.downfold_run`) with hoisted `_pair_density_gram_parent_hoisted` and `256 MiB` `G`-chunked `zeta_q.h5` transport (`_stream_transport_zeta_1q`).
- **Canonical Primary Path (Large Systems / Strict `O(1)` Scaling):**
  **1-$q$-at-a-time 2D face (`QHostSpill` / `SlabIO` disk-backed).** Hold the $q$-stack in CPU RAM (`QHostSpill`, e.g., `ZetaG._contract_v_face_1q_host(..., return_host_spill=True)`, `write_1q_face_sharded` `<= 256 MiB` pinned `"as-is"` Lustre writes in `file_io.restart_bundle.open_restart_bundle_v3_session`, and symmetric `restart=true` 1-$q$ `QHostSpill` reload via `read_restart_state_from_h5(..., return_v_host_spill=True)`) or on disk (`DirectW0SlabWriter`, `read_1q_face_sharded` in `256 MiB` strips), stream **one $q$** onto the full $P$-GPU 2D face `P(None, 'x', 'y')` (`M = 16 N_\mu^2 / P`), solve through `distrib_la` (`cuSOLVERMp` / `ELPA` / `ScaLAPACK` / `rocSOLVER` / `_native2d.cholesky`), immediately fuse per-$q$ model extraction or congruence while the face is hot, and stream the single-$q$ result back with `PINNED_BURST_FLUSH_BYTES = 512 MiB` protection (counting `anti_q` when `ordered=True`).
- **Canonical Fast Path (Small Systems / Many GPUs where 1 $q$ fits inside 1 GPU):**
  **1-$q$-per-GPU resharding (`P(('x', 'y'), None, None)`, `[q_xy, μ, ν]`, `distrib_la` Route C / `q`-batched).** One volume-preserving `all_to_all` over `('x', 'y')` hands $\lceil Q / P \rceil$ whole matrices to each GPU for embarrassingly parallel local cuSOLVER / rocSOLVER / LAPACK with zero intra-solve communication. `distrib_la.decide_route` (`analytic_op_bytes`) selects Route C vs 2D face automatically from shapes and live room ([Dense LA](dense_linear_algebra.md)).

### 1.3 Class III — Mixed Basis Axes (`G × μ`, `r × μ`, `b × μ`) {#class-3}

- **Canonical stages:**
  - `WFN.h5` loading (`wfn_loader.WfnLoader`, `common.psi_G_store.load_parent_psi_G` `512 MiB` band slabs),
  - ISDF $\zeta_q(\mathbf{G}, \mu)$ / $V_q(\mathbf{G}, \mu)$ Route-G projection (`gw.gflat_memory_model.plan_zeta_route_g` Tiers 1/2/3 with Tier-2 `b_host_staged=True` fix cutting 80 Ry H2D `19.75 TB → 2.31 TB` + persistent 1-thread double-buffered `RouteGHostPipeline` `128 MiB` H2D + `ZStore`),
  - `dipole` (`psp.get_dipole_mtxels`, `k_t=1` star-wedge auto-stream capped at `<= min(16 GiB, 0.25 * budget)`),
  - `gw.kin_ion_io` (`common.mtxel_sweep`, `TILE_BYTES = 1 GiB` band chunks),
  - `centroid.kmeans_isdf` & `centroid.sketch_select` (column-panel sketched QRCP, `faces='cand'`),
  - NUFFT oversampled grid evaluation (`centroid.refine_stage.FACE_NUFFT = (4, 1.5)` default on this tree + `centroid.es_nufft`; `ag_w27_refine_face` branch adds lockstep `ShardedCarriedBands` `<= 256 MiB` host/PJRT + `(k, channel_block)`-sharded `build_kb_grids` with `FACE_NUFFT = (6, 1.5)`),
  - `file_io.qe2wfn` aligned contiguous HDF5 + parallel `O_DIRECT` `os.pwrite` export.
- **Canonical pattern:** **Chunked streaming over the large outer axis** — band-chunked `WFN.h5` reads across the 2D processor grid, $\mu$-batched or $G$-batched Route-G Tier 1/2/3 pipelines, and `<= 512 MiB` PJRT-safe host/device strips (`<= 256 MiB` in `ag_w27_refine_face` `ShardedCarriedBands`). **Never** materialize a full `(G, μ)` or `(N_b, N_G)` matrix on GPU.

### 1.4 Bridged BSE Domain (`bse.bse_jax`, `bandstructure.htransform`) {#bse-bridge}

- **Why BSE stays GPU-resident across $q$:** Iterative Davidson and Haydock eigensolvers execute **200–500 matvecs** in a tight loop (`bse_stack_matvec`). Re-streaming $W_R$ over PCIe or Lustre on every matvec would turn a compute-bound solver into a PCIe/I/O bottleneck.
- **How `gw.downfold_cli` bridges arbitrarily large GW $N_\mu$ into BSE:** `gw.downfold_cli` executes a **Class II 1-$q$ congruence** ($V_S(q) = T_q V_L(q) T_q^\dagger$, $W_S(q) = T_q W_L(q) T_q^\dagger$, $\tilde{F}_S(q) = \tilde{F}_L(q) T_q^\dagger$) with hoisted `_pair_density_gram_parent_hoisted` and `256 MiB` `G`-chunked `zeta_q.h5` transport (`_stream_transport_zeta_1q`), compressing large GW bases ($N_{\mu,L} \sim 45\text{k}–87\text{k}$) onto compact BSE-window bases ($N_{\mu,\text{small}} \sim 6\text{–}8\text{k}$, [Downfold](../downfold.md)). Because `bse.bse_jax` stores static $W_R$ in real `float64` (`8 N_k N_{\mu,\text{small}}^2 / P`), coarse-grid $W_R$ takes **`< 0.3 GB/GPU`** at `P = 16` (`0.16 GB` at $6\text{k}$, `0.29 GB` at $8\text{k}$), remaining 100% GPU-resident across $q$ with zero degradation in matvec speed. In Wave 27F, `src/bse/bse_stack_matvec.py` adds pure-Python (`FFI_DIFF=0`) optimizations: fusing `factorized_v` directly into the W-term `shard_map`, one-time weakly-cached packing of contiguous block-major `psi_c`/`psi_v` (`_pack_psi_block_fn`) and block-k-leading `W_R` (`pack_w_r_block_klead`) on XLA, asymmetric `(bm, bn)` tiling for `bt > 1` (`plan_w_blocks`), and outer trial chunking (`_outer_trial_chunk_width` / `_chunked_trial_apply`) whenever `2 * B * V_X > TILE_BYTES`. `bandstructure.htransform` similarly stays compact (`< 0.5 GB/GPU`) on nodal `f(H)_R` + `L_R` tiles, with `admit_node_route` choosing `q-batched` vs `face`.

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
    C1_DEV -->|"Yes, 1x1 axis fits HBM"| C1_AX1["1x1 axis (conj_b=True, 1.00x placement)"]
    C1_DEV -->|"Yes, 1x1 exceeds HBM"| C1_2D["CANONICAL: 2D (mu_b, nu_c) Sub-Tile axis (select_subtile_2d_grid, Col-Outer nu_c / Row-Inner mu_b, <=512 MiB strips, amortized finish)"]
    C1_DEV -->|"CPU or indivisible orbits or unported route"| C1_FACE["Fallback: 2D face SUMMA (panel_matmul, borrowed faces)"]

    C2 --> C2_FIT{"1-q whole matrix + ws fits 1 GPU (decide_route)?"}
    C2_FIT -->|"Yes (small N_mu or many GPUs)"| C2_FAST["FAST PATH: 1-q-per-GPU Route C batch P(('x','y'), None, None) + local cuSOLVER/rocSOLVER"]
    C2_FIT -->|"No (large N_mu / O(1) scaling)"| C2_1Q["CANONICAL: 1-q 2D face P(None, 'x', 'y') via QHostSpill or SlabIO (DirectW0SlabWriter / 1-q V_q restart stream) + distrib_la (cuSOLVERMp/ELPA/cholesky)"]

    C3 --> C3_FIT{"Outer basis fits GPU HBM (Tier 1)?"}
    C3_FIT -->|"Yes"| C3_T1["Tier 1 resident + TILE_BYTES (1 GiB) inner chunks"]
    C3_FIT -->|"No"| C3_ST["CANONICAL: Chunked outer-axis stream (RouteGHostPipeline 128 MiB, WfnLoader 512 MiB, k_t=1 dipole, NUFFT / ag_w27_refine_face ShardedCarriedBands, O_DIRECT)"]

    C4 --> C4_BR["Downfold via Class II 1-q congruence (N_mu -> N_mu,small ~ 6-8k) -> GPU-resident float64 W_R (<0.3 GB/GPU) across q"]
```

---

## 3. Universal Scaling Law ("Jack's Ceiling") & 10-Stage 80 Ry Table {#scaling-ceiling}

> [!IMPORTANT]
> **Universal Scaling Law:** If CPU RAM can hold (or stream) the wavefunctions
> and GPU HBM can hold **`~2–3` copies of a single $q$-point's $N_\mu \times N_\mu$
> face** ($M = 16 N_\mu^2 / P$) beside the resident centroid wavefunction faces
> $F$ (`~35–45 GB/GPU` on 80 Ry 8×8 MoS₂ at `P = 16`, `N_μ = 86,910`), the
> **entire** `qe2wfn → KMeans/Refine → Dipole/KinIon → GW (ISDF + V_q + Screening + Sigma) → Downfold → HTransform / BSE`
> pipeline fits in HBM!

### Reference Benchmark Units (80 Ry 8×8 MoS₂, `P = 16`, `4×4` A100-80GB)

Parameters: `192` atoms, `3×3×1` $k$ ($N_k = 9$, TRS-reduced $Q = n_{\text{par}} = 5$),
$N_b = 20{,}032$, $N_{b,\Sigma} = 1{,}216$, $n_s = 1$, $N_G = 200{,}000$,
$N_{G,\zeta} = 50{,}000$, $N_\mu = 86{,}910$ (padded carrier $\mu = 86{,}912$),
$N_{\mu,\text{small}} \approx 6\text{–}8\text{k}$, per-GPU planner budget
$B = 63.4\text{ GB}$:

- **Single-$q$ 2D face:** $M = 16\,\mu^2 / P = 16 \times 86{,}912^2 / 16 = \mathbf{7.55\text{ GB/GPU}}$
- **Full $Q$-wedge stack:** $Q \cdot M = 5 \times 7.55 = \mathbf{37.77\text{ GB/GPU}}$
- **Resident $\psi$ faces:** $F = 2 \cdot 16\,n_{\text{par}}\,N_b\,n_s\,\mu / P = \mathbf{17.41\text{ GB/GPU}}$ (`F + 2M = 32.5 GB`, `F + 3M = 40.1 GB`, `F + 4M = 47.6 GB`)
- **TRS GN-PPM poles (`1.56·QM`):** `Omega` (`0.5·QM`) + `B` (`1.0·QM`) + `valid_mask` (`0.0625·QM`) $= \mathbf{59.01\text{ GB/rank}}$ (`236.1 GB/node` across 4 ranks)

### 10-Stage Universal Scaling Ceiling Table (Post-Wave-27F)

| # | Pipeline Stage | Class | Canonical Mechanism (Post-Wave-27F) | GPU HBM Formula (per rank) | 80 Ry `86.9k` `P=16` HBM / GPU | 80 Ry `P=16` Host RAM / rank | Scaling (`P`, `Q`) |
|---|---|---|---|---|---:|---:|---|
| **1** | **DFT → `WFN.h5`** (`file_io.qe2wfn`) | III | Aligned contiguous HDF5 + parallel `O_DIRECT` `os.pwrite` (`--workers N`) | CPU-only | `0 GB` | `~4–8 GB` | `O(1)` |
| **2** | **Centroids & Coulomb Refine** (`kmeans_cli`, `refine_face`) | II + III | `FACE_NUFFT=(4, 1.5)` (`ag_w27_refine_face` branch: 1-$q$ `native2d_chol`/cuSOLVERMp `potrf` (`1×` tile) + host Recycled-L PCG + TRS `9→5` + `ShardedCarriedBands` (`<= 256 MiB`) + `FACE_NUFFT=(6, 1.5)` `build_kb_grids`) | `~2–3·M + NUFFT grids` | **`<= 35 GB`** *(was `701 GB`)* | `<= 25 GB` | `O(1)` |
| **3** | **Dipole & Kin-Ion** (`get_dipole_mtxels`, `kin_ion_io`) | III | `k_t=1` star-wedge auto-stream (`<= 16 GiB`) + `mtxel_sweep` `TILE_BYTES = 1 GiB` band chunks | `min(16 GiB, 0.25·B)` / `TILE_BYTES` | **`<= 16 GB`** | `~10–20 GB` | `O(1)` |
| **4** | **ISDF Load, `C_q` & 1-$q$ `eigh(B)`** (`psi_G_store`, `isdf.core`) | III + II | `WfnLoader` `512 MiB` slabs; direct column-tile `C_q` → `QHostSpill` (`MADV_HUGEPAGE`, `0` monolithic `Q·M` GPU); 1-$q$ face `eigh` → `B` `QHostSpill` (`512 MiB` flush guard) | `C_q`: `F + 2·M`; `eigh`: `F + 6·M_1q_ws + ctx` | **`~33–48 GB`** *(was `70.3 GB`)* | `~47 GB` (`Q·M + HOST_BASE`) | `O(1)` |
| **5** | **Route-G $\zeta_q(G)$ & 1-$q$ `V_q` Finalize / Restart** (`zeta_mubatch`, `restart_bundle`) | III + II | `plan_zeta_route_g` Tiers 1/2/3 (Tier-2 `b_host_staged=True` fix `19.75 TB → 2.31 TB`, persistent 1-thread `RouteGHostPipeline` `128 MiB` H2D) → `ZStore` → `ZetaG._contract_v_face_1q_host(..., return_host_spill=True)` + `write_1q_face_sharded` (`<= 256 MiB` `"as-is"` Lustre writes) + `restart=true` 1-$q$ `QHostSpill` reload + 1-$q$ Coulomb check | Finalize: `F + 2·M + g_tile`; Check: `F + 3·M` | **`~35–42 GB`** *(was `77.8 GB`)* | `~47–69 GB` (`Q·M + ZStore`, or `~47 GB` if `ZStore` on disk) | `O(1)` |
| **6** | **Bare Exchange `Σ_x` & `sigma.invalid_static`** (`cohsex_sigma`, `ppm_sigma`) | I | 2D $(\mu_b, \nu_c)$ sub-tile `"axis"` streaming `V_q` / `W` sub-tiles from `QHostSpill` / `SlabIO` (`0` monolithic `Q·M` GPU) | `F + psi_sub(N_μ, N_ν) + Q·M/(N_μ N_ν) + row_pass` | **`~28–38 GB`** *(was `60.3 GB`)* | `~47 GB` (or `~9 GB` with `disk_v`) | `O(1)` |
| **7** | **Screening `χ₀(0, iω_p)` & 1-$q$ Dyson `W` + Fused GN-PPM** (`w_isdf`, `screening`, `minimax_screening`) | I + II | `χ₀`: 2D sub-tile `"axis"` → `write_q_host_subtile` (`<= 512 MiB`); Dyson: 1-$q$ T2 + `disk_backed_v` (`256 MiB`) + `DirectW0SlabWriter` (`0 B` `W0_host`) + fused 1-$q$ GN-PPM fit + host-direct radix bit-bisection `finalize_host_staged_gn_ppm_fit` (`0 B` GPU) & in-place threaded `b_odd_cpu` | `χ₀`: `F + psi_sub + Q·M/(N_μ N_ν) + 1 GiB`; Dyson: `F + 4·M + lu_ws + ctx` | `χ₀`: **`~40–54 GB`**; Dyson: **`~51–58 GB`** *(note `jit(_prep)` `4M+max(lu,3M)` bounds `F`)* | `~47 GB` static (`1·QM`), **`~83 GB`** (`1.56·QM + 2·M` Gamma rows + `HOST_BASE`) | `O(1)` |
| **8** | **Dynamic Self-Energy `Σ_c(ω)`** (`mpa/sigma.py`, `ppm_tau_kernel`) | I | 2D $(\mu_b, \nu_c)$ Col-Outer/Row-Inner sub-tile `"axis"` + `conj_b=True` + `stream_q_host_subtile_4d` (`<= 512 MiB`) + amortized `finish()` (`<= 2` collectives) | `F + psi_sub(N_μ, N_ν) + 1.5·Q·M/(N_μ N_ν) + row_pass` | **`~42–59 GB`** (e.g. `3×2` / `4×2` sub-tiles) | **`~68 GB`** (`1.56·QM = 59.0 GB` + `HOST_BASE`, Gamma rows popped) | `O(1)` |
| **9** | **Basis Downfold** (`gw.downfold_cli`, `downfold_run`) | II | 1-$q$ overlap congruence $T_q = S_{SS}^+ S_{SL}$ ($86.9\text{k} \to 6\text{–}8\text{k}$), hoisted `_pair_density_gram_parent_hoisted`, `read_1q_face_sharded`, and `256 MiB` `G`-chunked `zeta_q.h5` transport (`_stream_transport_zeta_1q`) | `~2·M + 2·T_q` | **`~16–18 GB`** | `~10–15 GB` | `O(1)` |
| **10** | **Optical BSE & QP Bands** (`bse_jax`, `bse_stack_matvec`, `htransform`) | Bridged BSE / II | GPU-resident real `float64` downfolded $W_R$ (`8 N_k N_{\mu,s}^2 / P`); pure-Python `FFI_DIFF=0` matvec (fused `factorized_v`, packed block-major `psi_c`/`psi_v` & k-leading `W_R`, asymmetric `(bm, bn)`, outer trial chunking); `htransform` nodal `f(H)_R` + `L_R` (`admit_node_route`) | BSE: `8 N_k N_{\mu,s}^2 / P`; `htransform`: `32 N_k N_B^2 / P` | BSE coarse **`< 0.3 GB`** (`12×12` fine `~3.0 GB`); `htransform` **`< 0.5 GB`** | `~10 GB` | `O(1)` |

> [!WARNING]
> **Honest Host-RAM Ceiling Note (`1.56·QM` GN-PPM Poles at `86.9k` on 256 GB vs 512 GB Nodes):**
> Closing the three GPU `Q·M` cliffs in Wave 27D (`zeta C_q`, `V_q` restore,
> `Sigma_x` & `sigma.invalid_static`) plus `disk_backed_v` and
> `DirectW0SlabWriter` (`0 B` `W0_host`) eliminates every GPU `Q·M` spike, but
> **GN-PPM TRS poles still reside in host `QHostSpill` at `1.5625·Q·M = 59.01 GB/rank`**
> (`~68 GB/rank` / `~272 GB/node` across 4 GPUs/node with `HOST_BASE`; broken-TRS
> needs `2.5625·Q·M = 96.7 GB/rank`).
> - On **512 GB nodes** (Perlmutter A100-80GB, `128 GB/rank`), `~68 GB/rank` fits
>   cleanly with `~60 GB/rank` headroom.
> - On **256 GB nodes** (Perlmutter A100-40GB, `64 GB/rank`), `86.9k` at `P = 16`
>   exceeds node host RAM during Stage 7/8 and requires either `P >= 25` (`5×5`,
>   `37.8 GB/rank` poles) or the planned **`DiskPoleSource`** follow-up below.

### Post-80 Ry Follow-Ups (Not Yet Wired on `main`) {#follow-ups}

The following extensions stay cleanly aligned with the same Three-Class taxonomy
and are explicitly separated from currently implemented code:

1. **`DiskPoleSource` (Class I host-RAM `O(1)` closure):** stream 2D $(\mu_b, \nu_c)$
   GN-PPM/MPA pole sub-tiles directly from `SlabIO` into `<= 512 MiB` strips,
   removing the `1.56·Q·M` host-RAM pole ceiling on 256 GB nodes and broken-TRS
   `>= 80k` runs.
2. **Fused static + probe $\chi_0(0, i\omega_p)$ (Class I):** compute static and
   probe responses in one shared 2D sub-tile sweep, halving $\chi_0$ Green-build
   GEMMs and `'x'`/`'y'` gathers in GN-PPM.
3. **Remaining Class I 2D sub-tile ports:** bring tangential/MPA `chi0`
   `direct_subtiles`, `tangential Sigma_c`, and bispinor `photon_subtiles` &
   `sector_node` onto `SubTile2DGrid` / `select_subtile_2d_grid`.

---

## 4. Unified Nomenclature Glossary {#glossary}

Use these canonical terms in code, logs, PR descriptions, and docs instead of
ad-hoc wave nicknames:

| Legacy / Colloquial Term | Canonical Name | Class | Owning Module / Symbol |
|---|---|---|---|
| `"Scheme D"`, `"2D axis"`, `"K-slab poles"`, `"axis vs face"` | **2D $(\mu_b, \nu_c)$ Sub-Tile `"axis"`** | Class I | `gw.subtile_stream` (`SubTile2DGrid`, `select_subtile_2d_grid`, `gather_col_slab_program`, `gather_row_slab_program`) |
| `"1-q host Dyson"`, `"Tier-2 Dyson"`, `"T2"` | **1-$q$ Host-Staged Dyson (T2)** | Class II | `gw.w_isdf._run_1q_host_staged_dyson`, `gw.screening.screening_host_staging_plan` |
| `"Route C"`, `"local-batch"`, `"q-batched"` | **1-$q$-per-GPU Batch Layout** (`P(('x','y'), None, None)`) | Class II (fast path) | `distrib_la.decide_route`, `distrib_la._batch_reshard` |
| `"SUMMA"`, `"face"` | **2D Face SUMMA** (`P(None, 'x', 'y')`) | Class I fallback / Class II | `distrib_la.panel_matmul`, `distrib_la.cuda_lhs_jit` |
| `"direct W0"`, `"disk W0"` | **`DirectW0SlabWriter`** (`disk_backed_w0`, `0 B` `W0_host`) | Class II | `gw.gw_output.DirectW0SlabWriter`, `gw.screening._resolve_direct_w0_spec` |
| `"direct V_q"`, `"disk V"` | **1-$q$ `QHostSpill` `V_q`, `write_1q_face_sharded` & `disk_backed_v`** (`<= 256 MiB` `"as-is"` strips) | Class II | `isdf.zeta_mubatch.ZetaG._contract_v_face_1q_host(..., return_host_spill=True)`, `file_io.restart_bundle.{open_restart_bundle_v3_session,write_1q_face_sharded,read_1q_face_sharded,read_restart_state_from_h5}` |
| `"ag_w27_refine_face"`, `"face refine"` | **1-$q$ Face Coulomb Refinement** (current `distrib_la.plan("cholesky", ...)` / `_native2d.cholesky`; `ag_w27_refine_face` branch: `distrib_la.cholesky_factor` / `cholesky_solve` / `native2d_chol` + Recycled-L PCG) | Class II + III | `centroid.refine_face`, `distrib_la.plan("cholesky", ...)` (`ag_w27_refine_face` branch: `cholesky_factor` / `cholesky_solve`) |
| `"carried bands"`, `"NUFFT grids"` | **NUFFT Grids (`FACE_NUFFT=(4, 1.5)` default; `ag_w27_refine_face` branch: `ShardedCarriedBands` + `build_kb_grids`, `FACE_NUFFT=(6, 1.5)`)** | Class III | `centroid.refine_stage`, `centroid.refine_face`, `centroid.es_nufft` |
| `"Route-G host stream"`, `"Tier 2/3"` | **3-Tier Route-G Pipeline (Persistent 1-Thread `RouteGHostPipeline` & Tier-2 `b_host_staged`)** | Class III | `gw.gflat_memory_model.plan_zeta_route_g`, `isdf.zeta_mubatch.RouteGHostPipeline` |
| `"512 MiB strips"`, `"PJRT safe H2D/D2H"` | **Central PJRT-Safe `<= 512 MiB` Streaming (`MADV_HUGEPAGE`, Threaded Copy Pool)** | Class I & II | `common.collectives` (`HostSpill`, `QHostSpill`, `_advise_hugepage`, `_get_host_copy_pool`, `stream_q_host_subtile_4d`, `write_q_host_subtile`, `restore_q_host_spill_streaming`, `slice_host_spill`) |
| `"amortized finish"`, `"deferred slab reduce"` | **Cross-Slab Amortized `DeviceOmegaAccumulator.finish()`** | Class I | `gw.ppm_accumulators.DeviceOmegaAccumulator` (`begin_slab_accumulation`, `finish_slab_accumulation`, `abort_slab_accumulation`) |
| `"downfold"`, `"small W"` | **1-$q$ Congruence Downfold + `256 MiB` `G`-Chunked `zeta_q.h5`** ($N_\mu \to N_{\mu,\text{small}}$) | Class II → Bridged BSE | `gw.downfold_cli`, `gw.downfold_run.{run_downfold,_stream_transport_zeta_1q,_pair_density_gram_parent_hoisted}` |

---

## 5. Boundary Rules & Rejected Anti-Patterns {#boundaries}

### When to Keep `"face"` SUMMA

Keep `"face"` SUMMA (`distrib_la.panel_matmul` with borrowed canonical faces and
active-panel prefetch) **only** in three cases:

1. **Indivisible orbits:** `orbit_cuts` returns empty (`col_cuts == ()` and
   `row_cuts == ()`), so no orbit-closed `(N_\mu, N_\nu)` partition exists.
2. **Unported Class I routes:** tangential/MPA `direct_subtiles`, `tangential
   Sigma_c`, and bispinor `photon_subtiles` / `sector_node` until ported onto
   `SubTile2DGrid`.
3. **`JAX_PLATFORMS=cpu`:** host RAM *is* device RAM, so GPU-style host spills
   (`QHostSpill`) only add copies without freeing memory.

### When to Keep BSE GPU-Resident

Keep `W_R` GPU-resident across all $q$ in `bse.bse_jax` whenever
`gw.downfold_cli` compresses the GW basis to $N_{\mu,\text{small}} \sim 6\text{–}8\text{k}$
(float64 `W_R` `< 0.3 GB/GPU` coarse, a few GB fine). Never introduce per-matvec
host/disk streaming inside Davidson or Haydock: bridge large GW $N_\mu$ through
Class II 1-$q$ downfolding instead.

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
4. **Background-threading `DirectW0SlabWriter` concurrently with NCCL/Dyson:**
   When `flush_before_h2d=True` (large $M \ge 512\text{ MiB}$ or shared
   `disk_backed_v` handle), synchronous `DirectW0SlabWriter` is intentional to
   preserve single-threaded MPI/Slingshot collective safety
   ([Gantt §5.4](gw_async_offload_gantt.md#empirical-validation)).
