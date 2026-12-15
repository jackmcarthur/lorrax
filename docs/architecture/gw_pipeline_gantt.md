# GW/BSE Pipeline Gantt, Residency Tiers & Trace-Backed Optimality {#top}

**Single source of truth** for where tensors live across **GPU HBM**, **Host RAM**, and **Lustre / Scratch Disk**, how compute overlaps **PCIe H2D/D2H**, **NCCL**, and **`SlabIO`** across **Stages 0–4**, and whether each sub-stage is actually optimized based on live GPU profiling traces.

Update this page whenever a stage changes residency tier, async overlap, or measured GPU utilization. Related owners:

- **Three-Class execution taxonomy & `16×A100` scaling ceilings:** [Execution & memory taxonomy](execution_taxonomy.md)
- **Closed-form stage HBM formulas & `lxkit.memory.admit`:** [Memory model](memory-model.md)
- **Anti-patterns & 10 Wave 26–32 systemic bug classes:** [Quality patterns](../dev/QUALITY_PATTERNS.md#systemic-bug-classes)
- **Low-level `collectives.py` / `RankLocalScratchFile` primitives & sync barriers:** [GWJAX async offload reference](gw_async_offload_gantt.md)
- **Single-owner parallel HDF5 / async contiguous I/O:** [SlabIO](slab_io.md)

---

## 1. The Three Residency Tiers (At a Glance) {#residency-tiers}

Let $M = 16\,\mu^2 / P$ be one per-rank 2-D sharded `(μ_X, ν_Y)` operator face, $Q$ be the stored IBZ $q$-count, and $F_1 = 16\,n_{\text{par}}\,N_b\,n_s\,\mu / P$ be **permanent `1× psi_parent`** (`psi_nmu` only on square non-bispinor meshes; `-8.71 GB/GPU` on `80 Ry` `86.9k` `P=16`).

| Tier | Target Regime | GPU HBM | Host RAM (per rank) | Lustre / Scratch Disk (`SlabIO`) | Zero-Tax / Scaling Contract |
|---|---|---|---|---|---|
| **Tier 1: GPU-Resident** | Small/moderate GW (`Si`, `MoS₂ 4×4` @ `63.4 GB`) & **TDGW** (`src/tdagw/`) | `psi_parent` (`1×` GW; `2×` cached for TDGW `window_sigma_c`), `psi(G)`, `C_q`, `B_q`, `V_q`, `χ₀`, `W`, `poles` all resident | `ZStore` only *(no GPU `ZStore` tier yet)* + base runtime (`~10–17 GB`); **zero** `QHostSpill` / `W_static` host bounce | Optional final `isdf_tensors.h5` restart write only; **zero** scratch spill | **Tier-1 Preservation Mandate:** never spawn async staging pools, spill `W_static`/poles, or trigger 2-GEMM `V_q` (`N_G <= 4.0 N_μ` or `3.5·M > 0.85·room`) when operands fit `<= 0.85·B`; pin explicitly with `LORRAX_TIER_PIN=gpu`. |
| **Tier 2: Host-Staged** | Moderate-large GW (`60k` on `256 GiB` `gpu_ss11`, `86.9k` on `512 GiB` `pod`) | `1× psi_parent` ($F_1$, vacated to Host across Class II `eigh`/`Dyson` when tight); bounded `B_q = k·P` waves (via `common.q_sweep.staged_q_sweep`) or 1-$q$ face (`3–4·M`) in Class II; 2D $(\mu_b, \nu_c)$ sub-tile `"axis"` (`<= 0.84·B`) in Class I | `C_q`, `B_q`, `χ₀`, `poles` (`1.56·QM` TRS) in `QHostSpill` (streamed in `<= 256–512 MiB` strips, `MADV_HUGEPAGE`, `_parallel_copy_2d`); pin with `LORRAX_TIER_PIN=host` | `V_q` (`DiskVStaticSource`) & `W0` (`DirectW0SlabWriter`) via `SlabIO.open_prefetch` + `write_slab(..., async_contig=True)` + `expected_bytes=` | Strict `O(1)` GPU HBM in `(P, Q)` at `1.00×` inter-node `'x'` traffic; `<= 512 MiB` PJRT pinned-pool cap prevents permanent BFC host lock. |
| **Tier 3: Elite `O(1)`-in-$N_q$ Disk-Spilled** | Extreme scale on `256 GiB` nodes (`86.9k → 126k` fresh / `141.5k` restart on `16×A100-80GB`) | `F_1` vacated to Host/Disk across Class II; `cuSOLVERMp` donated in-place **`eigh (4M)`** & **`LU (3M + lu_ws)`** (`mb=988 < 1024`); 2D sub-tile `"axis"` (`3×2`+); **GPU-only ceiling** (`251 GiB == 503 GiB`) | **`O(1)` in $N_q$ (`1·M + 0.5 GB` active):** single reusable strip/1-$q$ buffer + `HOST_BASE` (`32–53 GB/rank <= 78%` of `251 GiB` node; live `4×4` `L4b` W30 `63174833`: **`8.00 GB/rank` / `31.99 GB/node`**, **`2.08×` lower** than host `ZStore`!) | Unified **`RankLocalScratchFile`** (`unlink_on_open=True`, `POSIX_FADV_DONTNEED`, `<= 256 MiB` stage cap, `0` orphans) backing **`DiskPoleSource`** (`LORRAX_DISK_POLES=auto`), **`QDiskSpill`** (`LORRAX_DISK_Q_SPILL=auto`, `C_q → B_q`, `χ₀_static → χ₀_probe`), & **`ZDiskSpill`** (batch-leading contiguous POSIX `ZStore`) + `V_q`/`W0` via `SlabIO` (`LORRAX_TIER_PIN=auto`) | Unlocks `126k` fresh / `141.5k` restart on standard `251 GiB` nodes (`+43–60%` centroids vs pre-W28E) with zero extra GPUs and `-15.0%` faster Tier-3 wall time (`L4` `250.29 s` vs `294.40 s`, W30 `63174833`). |

### Tensor-by-Tensor Residency Matrix & Hardware Transfer Limits {#tensor-matrix}

| Tensor / Artifact | Tier 1 (GPU-Resident) | Tier 2 (Host-Staged) | Tier 3 (`O(1)`-in-$N_q$ Disk) | H2D / D2H / Disk Transport Rule |
|---|---|---|---|---|
| `psi_parent` (`psi_nmu`, $F_1$) | GPU HBM (`2×` in TDGW) | GPU HBM (vacated to Host across `eigh`/`Dyson` if tight) | GPU HBM in Class I; vacated to Host/Disk across Class II | Single `psi_nmu` (`-8.71 GB` on `80 Ry`); `to_transpose_partner` per slab (`~0.9 s` total). |
| `psi(G)` (Route-G input) | GPU HBM (Tier-1 fit) | Host RAM (`RouteGHostPipeline`, `128 MiB` H2D) | 1-pass (`n_r_passes=1` if fits RAM) or multi-pass host slabs | GPU `_conj_donate_program` before D2H + `_parallel_copy_2d` (zero 1-core `np.conjugate`). |
| `ZStore` (`Z_q(μ, G)`) | Host RAM *(zero disk I/O)* | Host RAM or prestriped Scratch Disk | **`ZDiskSpill`** (`RankLocalScratchFile`, batch-leading contiguous POSIX, `unlink_on_open=True`) | Bounded 1-batch async write + double-buffered Pass-2 RMW + `SlabIO.open_prefetch` for `V_q`; live `4×4` `L4b`: `8.22 GB/rank` host peak, `0` orphans, `0.000e+00 eV` parity. |
| `C_q` → `B_q` (`L_q`) | GPU HBM (`Q·M`) | `QHostSpill` (`B_q = k·P` `staged_q_sweep` or 1-$q$ H2D/D2H) | Reusable rank-local `QDiskSpill` (`C_q` overwritten by `B_q`) | `common.q_sweep.staged_q_sweep` (`B_q = k·P` Route C waves when whole matrices fit, else 1-$q$ donated `cuSOLVERMp` `eigh` `4M`); `<= 256–512 MiB` strips + `.prefetch()`. |
| `V_q` (`<ζ\|v\|ζ>`) | GPU HBM (`Q·M`) | `QHostSpill` or `DiskVStaticSource` (`SlabIO`) | `DiskVStaticSource` (`isdf_tensors.h5`, `early_alloc=True`) | GPU stats/projection before D2H (`_valid_vq_gpu_stats`); `SlabIO.open_prefetch` (`4×64 MiB` POSIX). |
| `χ₀(0)` / `χ₀(iω_p)` | GPU HBM (`1×1 axis`) | `QHostSpill` (`write_q_host_subtile`, `preallocate=True`) | Reusable rank-local `QDiskSpill` (`static` reused by `probe`) | 2D sub-tile `"axis"` (`0` monolithic `Q·M` GPU acc); chunked `lax.scan` gathers (`<= 256 MiB` temp). |
| `W(0)` / `W(iω_p)` | GPU HBM (no `W_static` bounce) | `DirectW0SlabWriter` (`0 B` `W0_host`) + 1-$q$ probe | `DirectW0SlabWriter` (`SlabIO` `async_contig=True`) | Decoupled `mb=988` LU (`2.44×` faster) + donated `3M + lu_ws`; `W0_lr` & `W0_lr_bare` embedded. |
| GN-PPM `poles` (`Ω, B, B_odd`) | GPU HBM (`MemoryPoleSource`) | `QHostSpill` (`1.56·QM` TRS) | **`DiskPoleSource`** (`RankLocalScratchFile` scratch, `1 ms/q` GPU `hist16`) | Double-buffered `<= 256–512 MiB` H2D (`stream_q_host_subtile_4d` / `read_subtile_2d`); GPU pad mask. |
| Downfolded BSE `W_R` (`f64`) | GPU HBM (`< 0.3 GB/GPU`) | GPU HBM (`< 0.3 GB/GPU`, via `downfold_cli`) | GPU HBM (`< 0.3 GB/GPU`, `200×` downfold from `86.9k → 6k`) | **Bridged BSE:** never stream `W_R` over PCIe/disk inside Davidson/Haydock (`200–500` matvecs). |

> [!CAUTION]
> **Hard Data-Movement Laws (Enforced Statically & at Runtime):**
> 1. **PJRT `<= 256–512 MiB` Pinned Cap:** Never pass multi-GB arrays to raw `device_put` or unchunked D2H (PJRT's BFC pinned pool never returns pages to Linux until exit).
> 2. **Single `SlabIO`, `RankLocalScratchFile`, & `SphereBoxPlan` Owners (AST-Sealed):** All parallel HDF5 `os.pread`/`os.pwrite`/`H5Dget_offset`/`H5P_ALLOC_TIME_EARLY` logic lives strictly in `src/file_io/_slab_io_contig.py` behind `SlabIO`; all ephemeral rank-local scratch spills (`QDiskSpill`, `ZDiskSpill`, `DiskPoleStore`) share `src/file_io/_rank_local_scratch.py` (`RankLocalScratchFile`, `unlink_on_open=True`, deadlock-immune `agree_io_error`, `POSIX_FADV_DONTNEED`, `<= 256 MiB` stage cap); and all wavefunction sphere↔box 3D FFTs route through `src/common/sphere_fft.py` (`SphereBoxPlan`, zero direct-DFT phase GEMMs, sealed by `tools/lint/test_wfn_fft_centralization_lint.py` and `tools/lint/test_spill_and_backend_hygiene_lint.py`). Worker threads run pure POSIX / pure NumPy (`_parallel_copy_2d`) only — **zero off-main-thread JAX/NCCL/MPI/HDF5**.
> 3. **Zero Single-Threaded Host Scans:** Stats (`_valid_vq_gpu_stats`), conjugates (`_conj_donate_program`), padding masks, and `hist16` (`_omega_top16_hist_1q`) execute on GPU before D2H (`< 5 ms`).

---

## 2. Multi-Lane Pipeline Gantt Charts (Stages 0–4) {#pipeline-gantt}

### End-to-End Stage & Residency Dataflow {#e2e-flow}

```mermaid
flowchart LR
    S0["Stage 0: kmeans_cli + Gen-2 refine_face (SlabIO WFN, ChunkMixer, Lloyd, a2a probes, all-q TRS Gram, real TRIM dpotrf, FP32 L_host, FACE_NUFFT)"]
    S1["Stage 1: ISDF + factor_c_q + V_q (WFN + GPU conj, 1-pass async ZStore, 1x psi_parent C_q, donated eigh 4M, SlabIO prefetch + 2-GEMM V_q + GPU stats, early_alloc restart)"]
    S2["Stage 2: Screening + GN-PPM + Sigma_c + QP (3x2 axis chi0, SlabIO prefetch V_q + mb=988 LU 3M, async W0 + GPU hist16 -> DiskPoleSource, 3x2 axis Sigma_c <=256MiB H2D, QP eigh)"]
    S3["Stage 3: Downfold 24x (86.9k -> 6,144 200x, SlabIO.open_prefetch V_q/W0, 1-q congruence + W0_lr + G-chunk zeta)"]
    S4["Stage 4: BSE 20x20x1 srlr (H-transform + W_R densify, GPU-resident f64 W_R, ktMbsN Matvec v2 0.00s transposes, Davidson + Haydock)"]

    S0 -->|"orbit-closed centroids"| S1
    S1 -->|"isdf_tensors.h5 (V_q, psi_nmu) or Tier-1/2 QHostSpill"| S2
    S2 -->|"isdf_tensors.h5 (+W0, W0_lr) + eqp1.dat"| S3
    S3 -->|"15.9 GB child bundle (6,144 sites)"| S4
    S2 -->|"eqp1.dat + dipole.h5"| S4
```

Below are the aligned **four-lane hardware execution timelines** (`GPU Compute`, `H2D / D2H (PCIe)`, `NCCL`, `Disk (SlabIO POSIX/PHDF5)`) for the current Wave 28 Final-Boss pipeline.

### Stage 0 — `kmeans_cli` + Gen-2 `refine_face` (`Class II + III`) {#stage-0-gantt}

```text
Time ───────────────────────────────────────────────────────────────────────────────────────────────►
[Disk (SlabIO) ] |=== WFN.h5 1.165TB (4.4 GB/s) ===|                                                 |write|
[H2D / D2H PCIe] |   <=256MiB band_sink D2H   |        |FP32 L_host D2H/H2D (5/5 hits, _parallel_copy)|
[NCCL          ] | G-sharded a2a |             |Lloyd |a2a probes(0.37TB)|subtile Gram|potrf/potrs|   |
[GPU Compute   ] |== FFT wt ==|  |== Lloyd k-means (100% util) ==|probes|all-q TRS Gram+real TRIM dpotrf|FACE_NUFFT val|
[Host/HBM Live ]  HBM <=30 GB (1-slot u_grid + <=256MiB ChunkMixer); Host <=38 GB/rank (FP32 L_host c64/f32)
                  ▲ Gen-2 fixes: 16x less probe NCCL (5.95->0.37 TB), TRS 9->5 q, real TRIM dpotrf (~4x at Gamma),
                    5/5 L_host hits at validation, streamed (k,blk) FACE_NUFFT (541s -> ~10-103s).
```

For the smaller **balanced owner** case, the 7,800-site MoS₂ traces on four
A100 40 GB GPUs (jobs `63207186` and `63209256`) measured 312 and 235 ms
per full-$q$ evaluation before and after splitting $\Gamma$ and separating
the Gram outputs. Explicit host copies took 0.044 ms per GPU with no
measurable overlap. The large mesh timeline above uses a different route.

### Stage 1 — `ISDF` Route-G + `factor_c_q` + `V_q` + Restart Write (`Class III + II`) {#stage-1-gantt}

```text
Time ───────────────────────────────────────────────────────────────────────────────────────────────►
[Disk (SlabIO) ] |== WFN 1.165TB ==|  |== async ZStore write (64x4M OSTs) ==|      |open_prefetch Z_t+1|async V_q+psi|
[H2D / D2H PCIe] |   psi D2H(1x)   |  |128M H2D|b0 D2H|128M H2D|b1 D2H|   |C_q<->B_q|B_q H2D|V_q D2H|  |  early_alloc |
[NCCL          ] | a2a faces       |  |p_ex|          |p_ex|           |C_q|eigh q0..Q-1|   |2-GEMM |  |              |
[GPU Compute   ] |FFT+GPU conj(1x) |  |stage0+planes b0|stage0+planes b1|4D |donated eigh(4M)|2-GEMM V_q+GPU stats|   |
[Host/HBM Live ]  HBM: F_1(8.7GB) vacated across eigh (4M) & V_q (3M+g_tile<=256MiB); Host: 1-pass psi(G) or QDiskSpill
                  ▲ W28 fixes: GPU _conj_donate_program + Tier-3 async <=512MiB D2H overlap behind next WFN.h5 read
                    (kills 25-55s 1-core WFN conj), n_r_passes=1 (-49m), ZStore expected_bytes prestripe (-12-20m) +
                    g_tile<=256MiB (kills 700x cudaFreeHost), SlabIO.open_prefetch + 2-GEMM V_q (N_G>4.0*N_mu &
                    3.5*M<=0.85*room, 66m->~28m), GPU _valid_vq_gpu_stats (kills 93s Block A), early_alloc +
                    async_contig restart write (kills 229s Block B).
```

### Stage 2 — `Screening` + `GN-PPM` + `Sigma_c` + `QP` (`Class I + II`) {#stage-2-gantt}

```text
Time ───────────────────────────────────────────────────────────────────────────────────────────────►
[Disk (SlabIO) ]                     |open_prefetch V_q+1|async W0_q-1|    |prefetch V,W0|async DiskPoleStore|persist|
[H2D / D2H PCIe]         |chi0 sub D2H|   chi_q H2D      |            |sub |chi_q|pole D2H|    |<=256M dbl-buf H2D|
[NCCL          ] |x(1x)|y|           |LR| panel_mm + LU q0..Q-1       |x|y |  LU q0..Q-1  |    |x(1x)|y|  <=2 fin|
[GPU Compute   ] |3x2 axis chi0(0)   |FC| donated mb=988 LU(3M+lu_ws) |chi0|LU+fit+hist16 |    |3x2 axis Sigma_c |QP|
[Host/HBM Live ]  HBM: chi0/Sigma_c <=50.0 GB (0.84*B, 1x psi_nmu, scan gather); Dyson 3M+lu_ws (F_1 vacated if tight)
                  Host: QHostSpill (Tier 2) or O(1)-in-N_q QDiskSpill + DiskPoleSource (Tier 3, 251 GiB safe!)
                  ▲ W28 fixes: permanent 1x psi_parent (-8.71 GB) + chunked scan gathers (-11-17 GB temp),
                    decoupled mb=988 LU (5.31->12.98 TF/s, 2.44x) + donated 3M+lu_ws, SlabIO open_prefetch +
                    async_contig W0 (kills ~15m Dyson I/O troughs), 1ms/q GPU hist16 + GPU pad mask (kills 3.95 TB
                    disk scan & _apply_host_mask), single-open persist_w0 + embedded W0_lr_bare.
```

### Stage 3 (`Downfold 24x`) & Stage 4 (`BSE 20×20×1` `srlr`) (`Class II → Bridged BSE`) {#stage-3-4-gantt}

```text
Time ───────────────────────────────────────────────────────────────────────────────────────────────►
[Disk (SlabIO) ] |WFN|     |=== SlabIO.open_prefetch V_q/W0 (1.21 TB, 4x64MiB) ===|write 15.9G|read 15.9G|  |out|
[H2D / D2H PCIe]           |<=256MiB strips|                                                   |           |
[NCCL          ]     |S_SS |  SUMMA T_q A_L T_q^H (5 q)                           |            |AllG+RedSc |
[GPU Compute   ]     |6144 |proj q0|proj q1|proj q2|proj q3|proj q4|W0_lr+wings   |            |H-trans+dens|Dav+Hay|
[Host/HBM Live ]  Stage 3: HBM 18.8 GB, Host 8.1 GB (200.1x reduction); Stage 4: HBM 26.1 GB densify / 17.1 Dav / 14.9 Hay
                  ▲ Stage 3 W28 fix: SlabIO.open_prefetch replaces sync read_1q_face_sharded (350s @ 4.9% GPU -> 3-5x faster).
                    Stage 4: GPU-resident float64 W_R + Matvec v2 right-axis ktMbsN (0.00s T/U transposes, 194-195 ms/mv,
                    99.9% GPU util); W28F adds BSE NVRTC prewarm + -DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY (kills 32s gap).
```

---

## 3. Trace-Backed Optimality Scorecard ("Is This Stage Optimized?") {#optimality-scorecard}

Every verdict below is anchored to live Perlmutter `16×A100-80GB` (`80 Ry` `86.9k` Jobs `63109303`, `63116905`, `63121288`; `60k` Gen-2 Job `63126697`; `50 Ry` `nsys` Jobs `63011643`, `63026793`; `20×20` BSE `nsys` Job `63109730`) and `4×A100-80GB` `nsys` (`4×4` Job `63108399`). A100-SXM4 FP64 DMMA peak = **`19.5 TF/s/GPU`**.

| Stage / Sub-Stage | Measured Trace Evidence | Optimized? | Terse Engineering Verdict |
|---|---|---|---|
| **0A. WFN feature-weight read** (`sampling_metric`) | `63126697`: `425 s` (`267 s` Lustre read on `1.165 TB` ≈ `4.4 GB/s`, `135 s` FFT; `58–70%` GPU util) | **CAVEAT** | Compute is fast; exposed wall time is bounded by synchronous `4.4 GB/s` Lustre reads — async band-chunk read prefetch is open. |
| **0B. Weighted Lloyd k-means** (`kmeans_isdf`) | `63126697`: `257 s`, **`100.0%` GPU util** | **YES** | Fully GPU-saturated with zero idle polls; leave untouched. |
| **0C. Gen-2 `refine_face` descent + val** (`refine_face`) | `63126697`: `931 s` (`6–38%` GPU util on `>50%` polls from 1-core `L_host`/Gram sync copies; `220` compiles; `5/5` `L_host` val hits); `63162266` (`MoS₂ 4×4` `2048` live GPU): **`45.42 s`** total (`20.00 s` refine, `J: 2.278e-2→1.417e-2`, `26.53 GB` dev) | **FIXED IN W28/W29H** | Gen-2 (`all_to_all` probes, real TRIM `dpotrf`, all-$q$ Gram, `FACE_NUFFT`, `5/5` `L_host` hits) + W29H vacuum-slab support mask, `donate=use_trans` Cholesky, D3 streamed `SphereBoxPlan` NUFFT, and `_ops_in_descent_group` closure. |
| **1A. WFN read in ISDF** (`psi_G_store` / `isdf_fitting`) | `63109303`: `370 s @ 48.3%` + `334 s @ 58.5%` util (`1.165 TB @ ~4.4 GB/s`); `63162266` `L4` (`3.2 GB`): **`5.1 s`** vs `7.2 s` prior (`-29%`) | **FIXED (FFT) / CAVEAT (Lustre)** | Wave 29H migrated `psi_G_store` onto `SphereBoxPlan` (`0` direct-DFT ratchets) + GPU `_conj_donate_program` + Tier-3 async `<= 512 MiB` D2H; still `4.4 GB/s` Lustre read floor on `1.165 TB`, async `SlabIO.open_prefetch` WFN band-chunk read open. |
| **1B. Route-G `ζ` μ-batch + `ZDiskSpill`** (`zeta_mubatch`) | `63162266` `L2b` (`4×4`): **`14.0 s`** vs `15.6 s` (`-10.3%` from D2 Stage-0 direct-DFT kill!); `63163379` `L4b` (`ZDiskSpill`): **`8.22 GB/rank`** (`2.02×` lower host RAM, `0` orphans, `0.000e+00 eV` parity); `50 Ry` `nsys`: **`98.4%` busy / `95.6%` D2H ov** | **YES (W29H)** | D2 reuses `psi_nmu_parent` directly (eliminates Stage-0 FFTs/phase GEMMs/`ordered_psum`s); batch-leading contiguous POSIX `ZDiskSpill` on `RankLocalScratchFile` replaces collective strided PHDF5 `ZStore` (`-35–40 m` on `80 Ry` 2-pass runs). |
| **1C. `C_q` CCT host-stream** (`isdf.core`) | `63109303`: `87 s`, `80.8%` GPU util (`0` polls `<=5%`); `4×4` `nsys`: `2.06 s` | **YES** | 4D `panel_matmul` on `1× psi_parent` (`< 1%` of run, `0` monolithic `Q·M` GPU cliff); optimal. |
| **1D. `factor_c_q` 1-$q$ `eigh`** (`isdf.core` / `cuSOLVERMp`) | `63109303`: `17m 51s` (`214 s/q`), **`100.0%` GPU util** (`11/11` polls), **`2.6–3.0 TF/s/GPU`**; `4×4` `nsys`: `92.5%` steady | **YES (HW-bound)** | Saturated at `100%` GPU util; throughput is hardware-bound by BLAS-2 Householder tridiagonalization. W28F C++ buffer donation cuts HBM `6M → 4M` and fixes unpriced `d_A_col`. |
| **1E. `<ζ\|V_q\|ζ>` + stats + restart write** (`zeta_mubatch` / `v_q_g_flat`) | `63109303`: `66.2 m @ 61.7%` (`25.4 m` idle on sync `ZStore.read_tile` + `430 MiB` `cudaFreeHost` thrash) + `93 s` Block A + `229 s` Block B | **FIXED IN W28** | `SlabIO.open_prefetch` + `g_tile <= 256 MiB` + 2-GEMM `V_q` (`N_G > 4.0 N_μ` & `3.5·M <= 0.85·room`) cut `66m → ~28m`; GPU `_valid_vq_gpu_stats` (`< 5 ms`) kills Block A; `SlabIO` `early_alloc` + `expected_bytes` + `async_contig` kills Block B. |
| **2A. `χ₀(0)` & `χ₀(iω_p)` 2D sub-tile `"axis"`** (`w_isdf` / `response_bank`) | `63116905`: `1,072 s` (`96–100%`, **`12.00 TF/s/GPU`**); `63147435` (`60k`): `654 s` (`89–97%`); `63147766` Tangential `T1`: `subtile_2d` `15×4` engaged live (`68.9 s`) | **YES** | Compute-saturated at `61.5%` FP64 peak; Wave 29 unified Tangential `integrate_response_group` onto shared `run_chi_subtile_2d_axis` (`15×4` live-verified!). |
| **2B. `minimax` & `head_dft` (`Quadrature & q->0 head`)** | `63147044` (`4×4`): **`minimax` `2.48 s → 0.04 s` (`60×`!)**, **`head_dft` `3.98 s → 2.65 s`** (`2.24 s` for `nw=40` tangential) | **YES (W29)** | Zero-SciPy `minimax` + parent-only `S_direct` star rotation + rank-0 dipole provenance; cleanly broken out of `Screening` into peer timing rows + crisp `<= 92`-col logs. |
| **2C. `W.lr_channels` (`F·χ₀`)** (`lr_channels`) | `63116905`: `3.7 s` (`5 q`); `63147435` (`60k` restart w/ embedded `W0_lr_bare`): `2.6 s` | **YES** | Stationary-`C` skinny `shard_map`, `< 0.1%` of run; embedded `W0_lr_bare` verified live with zero `zeta_q.h5`. |
| **2D. Static & probe Dyson `W`** (`w_isdf` / `cuSOLVERMp`) | `63147435` (`60k` `mb=1000` donated LU): **`278.8 s` (`4m 39s`, `25 s/q`)** vs `2,550 s` on `86.9k` W27 (**`9.14×` faster!**); `63143667` `3.2 GB`: `-35.0%` | **YES (W28/W29)** | Decoupled `mb=988–1000 < 1024` + C++ buffer donation (`3M + lu_ws`) + `SlabIO.open_prefetch` + `DirectW0SlabWriter` (`0.53 s`, `245×` faster). |
| **2E. GN-PPM fit, tail finalize & `W0` persist** (`minimax_screening` / `mpa.poles`) | `63147435` (`60k` GPU `hist16`): **`19.82 s`** vs `255.8 s` on `86.9k` W27 (**`12.91×` faster!**); `63162266` `L4` (`DiskPoleStore` on `RankLocalScratchFile`): poles **`12.1 s`** vs `14.2 s`, `Σ` **`74.6 s`** vs `88.7 s`, total **`253.31 s`** vs `294.40 s` (**`-14.0%` faster, `-8.39 GB/node` RAM, `0` orphans!**) | **YES (W29H)** | `1 ms/q` GPU 16-bit radix histogram + GPU pad mask + `DiskPoleStore` unified onto `RankLocalScratchFile` (`-1,083` LOC deleted, `unlink_on_open=True`, `<= 256 MiB` stage cap, active `POSIX_FADV_DONTNEED`, `0.000e+00 eV` parity). |
| **2F. `Σ_c` 2D sub-tile `"axis"`** (`mpa/sigma` / `ppm_tau_kernel`) | `63116905` (`86.9k`): `2,658 s`, **`99.9%` util**, **`11.57 TF/s/GPU`**; `63147435` (`60k`): `1,464 s`, **`99.7%` mean / `100%` med util** | **YES (GN-PPM); CAVEAT (Tangential)** | GN-PPM gold standard (`59.3%` peak, `0.02 s` NCCL). Wave 29 Seam D ported Tangential `Σ_c` onto `SubTile2DGrid` `"axis"` (`< 1e-12` parity), **but** live `63147766` proved `model.h5:factor` `(b_X, b_Y)` (`Kmax ~ 0.5–1.0 N_μ`) stays GPU-resident (`2.54 GB` on `4×4`), starving tight `3.2 GB` runs until host/disk factor streaming lands. |
| **3. Downfold `df_24x` (`86.9k → 6,144`)** (`downfold_run`) | `63121288`: `468 s` total (`98.5 s` basis + **`350 s` transfer @ `4.4–4.9%` GPU util**, `1.21 TB @ 3.4 GB/s`) | **FIXED IN W28** | GPU congruence takes `< 1.5 s/q`; migrating sync `read_1q_face_sharded` to `SlabIO.open_prefetch` (`4×64 MiB` POSIX) + `expected_bytes` cuts Stage 3 by **`3–5×`**. |
| **4. BSE `20×20×1` `srlr` (`6.55M` trans.)** (`bse_jax` / `bse_stack_matvec`) | `63121288` & `63109730` `nsys`: `641 s`, **`99.9%` GPU util**, **`0.00 s` `T`/`U` transposes**, **`194.2–195.1 ms/mv`** Haydock / `224.8 ms/mv` Dav (`1` `32 s` NVRTC gap) | **YES** | Matvec v2 right-axis `ktMbsN` + fused `factorized_v` + exact `(256,6)×(256,6)` blocks is compute-bound (`1.25×` warm speedup). W28F `-DCUFFTDX_DISABLE_CUTLASS_DEPENDENCY` + BSE prewarm + `lock_wait_ms` split closes the `32 s` cold NVRTC gap. |
| **TDGW Hot-Loop (`src/tdagw/`)** | Wave 28F closure (`test_unit_w28f_tdgw_bse_rocm_polish.py` + `test_unit_tdagw.py`): hoisted `psi_mun` + `T_base[iq]` once at setup, batched `sample_projected`, cached `step_growth` compile, predicate-gated `gather_to_host(pops(rho))` | **FIXED IN W28F** | Zero per-refresh `nmu_to_mun_face`, zero `snapshot_runtime` GPU↔CPU ping-pong, single `step_growth` XLA compile, and predicate-gated host sync ([Quality patterns §12.9](../dev/QUALITY_PATTERNS.md#bug-class-9)). |

### Honest Open Optimization Frontier (Post-Wave 29) {#open-seams}

1. **Tangential Large-$N_\mu$ Closure (Two Walls Caught Live in `Job 63147766`):**
   - **Stream `(b_X, b_Y)` (`model.h5:factor`) per `(b, c)` slab from `QHostSpill`/disk:** Because Tangential retains `Kmax ~ 0.5–1.0 * N_μ` shared poles (`2.54 GB/rank` on `4×4`; `O(Q N_μ² / sqrt(P))`), holding monolithic `(b_X, b_Y)` on GPU starves Seam D's `SubTile2DGrid` `"axis"` on tight budgets. Streaming `(b_X[b], b_Y[c])` slices like `DiskPoleSource` unlocks true `O(1)` Tangential `Σ_c` at `3.2 GB` and `86.9k`.
   - **Compress / Stream Stage 4 Tangential `spole.gram_reduction` & `passivity_held`:** Stacked multi-frequency Gram `eigh` (`30.19 GB` on `4×4` `relaxed`, `59.5 GB` in `production`) and whole-mesh passivity `eigh` (`15.09 GB`) currently dominate Tangential Stage 4 HBM (`memory_plan.py` now truthfully prices both).
2. **WFN `1.165 TB` Lustre Read Floor (`~4.4 GB/s`):** While Tier-3 WFN GPU conj/D2H (`<= 512 MiB`) now overlaps behind the next `wfn.load`, Stage 0 (`sampling_metric`) and Stage 1 (`load_parent_psi_G` Tier-3) still issue synchronous Lustre reads; overlapping `SlabIO.open_prefetch` band-chunk reads with GPU FFT/sampling is the remaining multi-minute I/O win (`~5–8 min` on `80 Ry`).
3. **Fused Static + Probe `χ₀(0, iω_p)` Sweep (Class I):** Computing static and probe polarizabilities in one shared 2D sub-tile sweep halves `χ₀` Green-build GEMMs and `'x'`/`'y'` gathers in GN-PPM (`~1,072 s → ~550–600 s` on `80 Ry`).
4. **Bispinor Four-Current `SubTile2DGrid`, Frontier ROCm Donation & Tier-1 GPU `ZStore`:** Port bispinor `photon_subtiles`/`sector_node` onto `SubTile2DGrid`, add ROCm buffer donation (`6M → 4M`), and add optional Tier-1 GPU-resident `ZStore` (`placement="device"`).
