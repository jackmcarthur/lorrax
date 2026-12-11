# GWJAX Async Offload, Overlap & Residency Gantt Manual {#top}

This page is the **single architectural source of truth** for host–device data
movement, asynchronous pipeline overlap, GPU HBM residency, host RAM & PJRT
pinned-pool lifecycle, collective HDF5 I/O, and observability (`timing.section`
/ `LoopProgress`) across every core stage of `gw.gw_jax`.

Use this manual before adding a new host spill, async transfer, stage loop,
timing hook, or memory-saving route in GWJAX:

- **Rules for *when* host syncs / `device_put` are allowed:** `docs/architecture/host_device_sync.md`
- **Closed-form HBM formulas, allocator pool, and admission:** `docs/architecture/memory-model.md`
- **Collective HDF5 slab transport:** `docs/architecture/slab_io.md`
- **Route-G μ-batch math and planner breakdown:** `docs/architecture/zeta_fit_mubatch.md`

---

## 1. Six-Lane Execution Model & Shared Backend {#six-lanes}

Every stage in GWJAX is tracked across **six concurrent hardware/memory lanes**:

| Lane | Owner / Hardware | Primitives in LORRAX |
|---|---|---|
| **1. GPU HBM Live Set** | Accelerator DRAM (per rank, budget `B`) | `lxkit.memory.room()`, `admit()`, `donate_argnums`, explicit `.delete()` |
| **2. GPU Compute** | CUDA / ROCm default stream (or CPU BLAS/FFTW) | XLA GEMMs, `distrib_la` (cuSOLVERMp / rocSOLVER / ELPA / ScaLAPACK), `ffi.fft` (`kconv` modes 0–11) |
| **3. PCIe H2D** | Async host → device DMA (capped `<= 512 MiB` chunks) | `common.collectives.put_local_device_shards`, `slice_host_spill`, `restore_q_host_spill_streaming`, `stream_q_host_row_slab_4d`, `RouteGHostPipeline` |
| **4. PCIe D2H** | Async device → host DMA | `common.collectives.AsyncQHostWriter` (PJRT `copy_to_host_async`), `spill_to_q_host`, `ZStore` host slabs |
| **5. Host RAM & PJRT Pinned Pool** | Per-rank process RSS (budget `H_rank`) | `QHostSpill`, `HostSpill`, `ZStore`, `PsiGStore`, `_H2D_CHUNK_BYTES = 512 MiB` PJRT BFC cap, `release_q_slice` progressive free |
| **6. Collective HDF5** | Parallel Lustre / NVMe (`SlabIO`) | `WfnLoader` (`WFN.h5`), `isdf_tensors_<N>.h5` (`V_q`, `W0_qmunu`, `W0_lr`), optional `zeta_q.h5` |

### Shared Offloading Primitives (`src/common/collectives.py`) {#primitives}

All GW host-offloading paths share **one** backend in `src/common/collectives.py`
(zero raw `jax.device_put` outside `collectives.py` / `lxkit.placement`, enforced
by `tools/lint/test_no_raw_device_put.py`, and **100% CUDA + ROCm portable** —
zero CUDA-specific host-staging APIs):

| Primitive (`file:line`) | Exact Contract | GPU (CUDA / ROCm) vs CPU Behaviour |
|---|---|---|
| `QHostSpill` (`collectives.py:735`) | Stores an axis-0 unsharded `(nq, ...)` tensor as `nq` per-local-device NumPy dict slots (`q_shards[q][dev]`). Supports `release_q_slice(spill, q0, q1)` (`collectives.py:1013`) for progressive host RSS release. | **GPU:** owned C-contiguous NumPy shards, 1-q slices. **CPU:** unified RAM guard — `spill_to_q_host` (`collectives.py:810`) preserves single non-aliased copies so `arr.delete()` never doubles node RAM. |
| `_dynamic_slice_1q` (`collectives.py:633`) | Single cached `@jax.jit` axis-0 1-q slicer used by `spill_to_q_host` and `write_q_host_slice`. | Eliminates per-q Python/XLA slice retracing (`6×` less GPU compute overhead in `spill_to_q_host`). |
| `AsyncQHostWriter` (`collectives.py:908`) | Context-managed async D2H writer. `submit(spill, q, arr, delete=True, overlap=True, flush_prior=True)` triggers PJRT `buf.copy_to_host_async()` on every local shard and returns immediately so step `q+1` compute overlaps step `q` D2H. `flush()` materializes via `_materialize_q_shard_host` (zero redundant `copy=True` on CUDA/ROCm) and deletes donated GPU arrays; `discard()` cleans up GPU buffers on exception without blocking. | **GPU (`w==1`):** 1-step (or multi-tensor with `flush_prior=False`) async D2H overlap (`96.8%` overlap measured on A100). **CPU / `w>1`:** synchronous `write_q_host_slice` fallback. |
| `put_local_device_shards` (`collectives.py:990`) | Assembles a global `jax.Array` from per-local-device host buffers with zero collectives and zero `np.ascontiguousarray` copy when already C-contiguous; initiates async H2D via `jax.device_put(arr_np, dev)`. | **GPU:** async H2D. **CPU:** direct shard wrap. |
| `slice_host_spill` (`collectives.py:1040`) | Uploads `[q0:q1)` from `QHostSpill` or `HostSpill` onto `spill.sharding` with zero collectives. On non-CPU accelerators, whenever the slice exceeds `_H2D_CHUNK_BYTES = 512 MiB`, automatically delegates to `_stream_q_host_slice_to_device` (`<= 512 MiB` row strips with per-strip `block_until_ready`, Wave 25), bounding PJRT's pinned BFC pool even on `5.33 GB` 1-q faces (`73k` centroids). | **GPU:** async H2D `<= 512 MiB` direct or strip-streamed `> 512 MiB`. **CPU:** slice copy. |
| `_H2D_CHUNK_BYTES = 512 MiB` & `PINNED_BURST_FLUSH_BYTES` (`collectives.py:628,639`) / `restore_q_host_spill_streaming` (`collectives.py:1229`) | Shared `_stream_q_host_slice_to_device` helper rebuilds `(nq, ...)` or 1-q GPU arrays in **`<= 512 MiB` row strips** via a cached `shard_map` `dynamic_update_slice` + `jax.block_until_ready(out)` per strip. `PINNED_BURST_FLUSH_BYTES` also flushes `q-1` async D2H before `q` H2D across Dyson (`w_isdf.py:1980`), 1-q `C_q` eigh (`isdf/core.py:1490`), and 1-q `V_q` finalize (`zeta_mubatch.py:2891`). | **GPU:** **Caps PJRT's permanent `host_memory_allocator_` pinned BFC pool at `<= 512 MiB`** instead of locking `2×–4×` full tensors (`~8–38 GB/rank` on 8×8!). **CPU:** zero-copy assembly. |
| `stream_q_host_row_slab_4d` (`collectives.py:1309`) | Streams a 4-D pole row slab `[s0:s1)` across `q = 0..Q-1` directly from `QHostSpill` onto GPU in `<= 512 MiB` strips (`0 B` host `np.concatenate` spike; `consume=True` when `K=1` frees host pole slots *before* `Sigma_c` XLA compile!). | **GPU:** eliminates the `+17–35 GB/rank` host-RAM OOM spike during `Sigma_c` slab staging on 8×8. **CPU:** direct NumPy slice. |
| `QHostSpill` lifecycle helpers (`collectives.py:1340-1410`) | `ensure_q_host_spill`, `release_q_host_spill`, `q_host_spill_nbytes`, `q_host_spill_slice_nbytes` unify spilling, idempotent teardown, and byte accounting across Stages 1–3 (`-200 LOC` boilerplate in W24L). | **All platforms:** single source of truth for per-q host buffers. |
| Unified 1-q Dyson (`w_isdf.py:2100`, `_run_1q_host_staged_dyson`) | Single pipelined 1-q host-staged Dyson driver serving both `local` and `distributed` (`cuSOLVERMp`/`rocSOLVER`/`ELPA`/`ScaLAPACK`) backends with shared `AsyncQHostWriter`, `LoopProgress`, and `_PINNED_BURST_FLUSH_BYTES` guard. | **All platforms:** zero duplicated 1-q Dyson loops (W24L). |
| Unified Memory Model (`memory_plan.py` + `stage_inventory.py`) | `_evaluate_gw_stage_model` owns the single stage HBM/host peak calculation shared by `MEMORY PLAN` and runtime admission (`-431 LOC` in `stage_inventory.py`, W24L), with `k_slabs <= mu // px` clamp (W24K). | **All platforms:** zero drift between printed plan and runtime decisions. |

> [!CAUTION]
> **Hard PJRT Pinned-Pool Rule (Learned from 8×8 Live Host OOM):** Never pass a
> multi-GB NumPy array directly to `jax.device_put` or concatenate all `Q` host
> shards on CPU before H2D. PJRT's `host_memory_allocator_` uses a power-of-2
> BFC pinned-memory pool that **never returns pinned pages to Linux** until
> process exit: a single `10.2 GB` monolithic H2D permanently locks `~21.5 GB/rank`
> (`86 GB/node`!) of host RAM. Always stream multi-GB restores through
> `restore_q_host_spill_streaming` / `stream_q_host_row_slab_4d` (`<= 512 MiB`
> strips with per-strip `block_until_ready`) — `slice_host_spill` does this
> automatically above `512 MiB` — and guard concurrent D2H+H2D bursts in Dyson
> and ISDF 1-q loops with `PINNED_BURST_FLUSH_BYTES = 512 MiB`
> (`src/common/collectives.py:639`).

> [!IMPORTANT]
> **Hard CPU Unified-RAM Invariant:** On `JAX_PLATFORMS=cpu`, host RAM *is*
> device RAM. Both `plan_zeta_route_g` (`src/gw/gflat_memory_model.py:278`) and
> `screening_host_staging_plan` (`src/gw/screening.py:127`) automatically forbid
> redundant GPU-style host spills on CPU (`b_host_staged=False`,
> `mode="resident"`, CPU Tier-3 uses `device_passes` directly on JAX arrays).

---

## 2. End-to-End GWJAX Dataflow & Residency Map {#overview-flow}

Let $M = 16 N_\mu^2 / P$ be one per-rank 2-D sharded `(μ_X, ν_Y)` operator face,
$Q$ be the number of stored irreducible $q$-points ($Q \le N_k$), and
$F = 2 \cdot 16 N_{k,\text{par}} N_b n_s N_\mu / P$ be the resident pair of
canonical centroid wavefunction faces (`psi_nmu`, `psi_mun`).

As of Wave 24J, GWJAX maintains strictly **two screening tracks** (**Resident T0**
and **1-q Host-Staged T2**; middle Tier-1 retired, `-255 LOC`) and strictly **one
host Route-G transfer engine** (`RouteGHostPipeline`; legacy `io_callback` retired,
`-95 LOC`):

```mermaid
flowchart TD
    WFN["1A. WFN.h5 1x Read (WfnLoader, 512 MiB band slabs + LoopProgress)"] --> PSI_MU["Resident psi(r_mu) faces F + Direct Hartree V_H"]
    WFN --> SRC{"Route-G psi(G) Tier (plan_zeta_route_g)"}
    SRC -->|"Tier 1: fits"| T1["GPU resident psi(G)"]
    SRC -->|"Tier 2: host fits"| T2["Host psi(G) -> RouteGHostPipeline 128 MiB async H2D"]
    SRC -->|"Tier 3: > host RAM"| T3["host_passes (GPU) / device_passes (CPU) multi-pass slabs"]

    PSI_MU --> CQ["1B. C_q normal equations + 1-q eigh -> B factor"]
    CQ -->|"comfort budget"| B_DEV["B resident on GPU (Q*M)"]
    CQ -->|"tight budget (b_host_staged)"| B_HOST["B spilled to QHostSpill (Q*M host, 0 GPU)"]

    T1 --> ZFIT["1C. Route-G zeta(G) mu-batch fit -> ZStore (host/disk)"]
    T2 --> ZFIT
    T3 --> ZFIT

    ZFIT --> VQ{"1D. <zeta|V_q|zeta> Finalize + Coulomb Validation (full / parents)"}
    B_DEV --> VQ
    B_HOST -->|"1-q H2D B_next prefetch + AsyncQHostWriter D2H"| VQ
    VQ -->|"comfort"| V_DEV["V_q resident on GPU (Q*M)"]
    VQ -->|"tight (1-q V_q)"| V_HOST["Early Sigma_x -> V_q spilled to QHostSpill BEFORE gw.head_dft"]

    V_DEV --> SCR{"2. Screening (screening_host_staging_plan: T0 vs T2)"}
    V_HOST --> SCR
    SCR -->|"Resident (T0)"| SCR_RES["Batched chi0 -> Dyson W(0), W(iw_p) -> GPU PPM fit"]
    SCR -->|"Host-staged (T2 1-q)"| SCR_1Q["2A. chi0 -> spill -> 1-q W.lr_channels -> 1-q Dyson W(0) + Async D2H + 1-q HDF5"]
    SCR_1Q --> PROBE["2B. Probe chi0 -> Fused 1-q Dyson + 1-q GN/HL-PPM + CPU sparse tail + pop _gamma_rows"]

    SCR_RES --> SIGMA["3. Sigma_c(omega): Resident poles -> tau-window sweep"]
    PROBE --> SIGMA_K["3. Sigma_c(omega): CPU MemoryPoleSource + CPU sigma.census -> <=512 MiB K-slab H2D -> tau sweep"]
    SIGMA --> QP["4. QP solve + eqp0/eqp1/sigma_diag output"]
    SIGMA_K --> QP
```

---

## 3. Stage-by-Stage Gantt Swimlanes, Overlap & Observability Contracts {#gantt-stages}

Each stage below documents the steady-state 6-lane overlap diagram, verified
source owners, HBM/host peak formulas, and the exact Wave 24K `LoopProgress` /
`timing.section` hooks that instrument it (all child timers verified
non-double-counting in `GWProductionReport.timings()`).

### Stage 1A — WFN Read, Centroid Sampling & Single-Pass Direct Hartree {#stage-1a}

- **Owners:** `src/gw/gw_init.py:4277` (`_prepare_fresh_isdf`),
  `src/common/psi_G_store.py:1451` (`load_parent_psi_G`),
  `src/gw/isdf_fitting.py:1723,1818` (`_Tier3ChannelRunner`, `stream_parent_psi_and_zstores`),
  `src/gw/hartree.py:645-650` (unconditional `release_read_staging()` + `clear_retained_psi_G()`).
- **Observability (W24K):** `LoopProgress` over WFN band slabs (`show_progress=False`
  on Tier-3 reloads so cards never nest); `psi_G_store.gslot.{read,a2a_faces,keep}`;
  `zeta_fit.tier3.pass` + per-pass Tier-3 `LoopProgress`.
- **Mechanism:** Every `WFN.h5` coefficient read streams through a single
  band-chunked `WfnLoader` path (`512 MiB` band slabs). In the same single disk
  pass, LORRAX extracts `ψ(r_μ)` onto `P(None, None, 'x', 'y')` faces (`F`),
  accumulates occupied-band density `ρ(r)` → `V_H(G)` via a zero-collective
  G-slot observer, and populates Tier-1 GPU `ψ(G)`, Tier-2 host `ψ(G)`, or
  Tier-3 right-band slabs (`1× WFN.h5` read even on 20,000-band 80 Ry decks).

```text
Time ────────────────────────────────────────────────────────────────────────►
[6 HDF5 SlabIO ] |═read bc0 (512MB)═|═read bc1═|═read bc2═| ...
[2 GPU Compute ]       |FFT→psi(r_mu)+rho bc0|  |FFT+rho bc1| ...
[4 PCIe D2H    ]         |bc0->host (T2 only)|   |bc1->host |
[5 Host RAM    ]         [psi(G) tile grows to nb/P * Gp * 16B]
[1 GPU HBM Live] [F_acc] + [1x 512 MiB band slab (freed each chunk)]
```

### Stage 1B — ISDF `C_q` Normal Equations & 1-q `B` Charge Factor (`b_host_staged`) {#stage-1b}

- **Owners:** `src/isdf/core.py:1364` (`_factor_c_q_face`),
  `src/gw/gflat_memory_model.py:152,278` (`plan_zeta_route_g`, `b_host_staged`).
- **Observability (W24K):** `LoopProgress` (`ISDF metric eigh C_q^+ (1-q host-staged)`)
  over `q = 1..Q`; child timers inside `zeta_fit.cholesky`:
  `cplus.1q_{spill,h2d,eigh,d2h,restore}`.
- **Mechanism:** When `b_host_staged=True`, `_factor_c_q_face` runs `eigh(C_q)`
  **1 `q` at a time** and immediately spills `B_q` to `QHostSpill` via
  `AsyncQHostWriter`, freeing `Q*M` GPU HBM (`2.54 GB` on 4×4, `10.18 GB` on
  8×8, `26.8 GB` on 80 Ry 73k) so `ψ(G)` stays GPU-resident whenever it fits and
  Tier-3 μ-batches widen `4×`.

```text
Time (b_host_staged=True) ──────────────────────────────────────────────────►
[2 GPU Compute ] |== eigh(C_0) -> B_0 ==|== eigh(C_1) -> B_1 ==| ...
[4 PCIe D2H    ]                        |AsyncQHostWriter B_0  |B_1| ...
[5 Host RAM    ]                        [B_host: q=0..q populated  ]
[1 GPU HBM Live] [F] + [C_q + eigh ws + 1*M B_q + 1*M B_{q-1} inflight]
                 ▲ flush_prior=True bounds inflight GPU copy to <= 1*M
```

### Stage 1C — Route-G `ζ(G)` μ-Batch Fit (`RouteGHostPipeline`) {#stage-1c}

- **Owners:** `src/isdf/zeta_mubatch.py:953` (`RouteGHostPipeline`),
  `src/isdf/zeta_mubatch.py:1345` (`make_route_g_kernel`, GPU-resident only — legacy
  `io_callback` retired in W24J!), `src/isdf/zeta_mubatch.py:1932` (`ZStore`),
  `src/gw/gflat_memory_model.py:278` (`plan_zeta_route_g`).
- **Observability (W24K):** Existing `mu-batch` `LoopProgress` + `progress.finish(details=...)`
  H2D GB/chunk receipt; child timers `zeta_fit.mubatch.{host_stage0,planes,zstore_write}`.
- **Three Automatic Tiers (zero user switches):**
  1. **Tier 1 (`resident`):** Full `ψ(G)` stays on GPU HBM (`make_route_g_kernel`,
     0 B PCIe H2D; `97.3%` GPU busy, `96.8%` `ZStore` D2H overlap measured on A100).
  2. **Tier 2 (`host`):** Full `ψ(G)` in host RAM; **`RouteGHostPipeline`**
     streams double-buffered `128 MiB` band chunks (`put_local_device_shards`)
     into a single static-shape compiled step kernel (`_route_g_stage0_step_kernel`,
     traced `int32` `[off, hi)` mask → **0 extra compiles**).
  3. **Tier 3 (`host_passes` on GPU / `device_passes` on CPU):** Right-band
     slabs streamed in `n_r_passes` passes through the same `RouteGHostPipeline`,
     reserving `max(psi_slab, b_host_bytes)` before placing `ZStore` in host RAM
     vs disk.

```text
Time (Tier 2/3 RouteGHostPipeline, per mu-batch) ───────────────────────────►
[3 PCIe H2D    ] |H2D bc0 (128MB)|H2D bc1 (128MB)|H2D bc2 (128MB)|
[2 GPU Compute ]                 |GEMM+kconv bc0 |GEMM+kconv bc1 |GEMM bc2|
[4 PCIe D2H    ]                                                          |Z_b -> ZStore|
[1 GPU HBM Live] [F] + [2x 128 MiB psi(G) staging buffers] + [mu-batch planes & Z_b]
                 ▲ explicit bc_{i-1}.delete() as soon as step i enqueues
```

### Stage 1D — `<ζ|V_q|ζ>` 1-q Face Finalize & Bounded Coulomb Validation {#stage-1d}

- **Owners:** `src/isdf/zeta_mubatch.py:2510` (`precompile_contract_v_ahead`),
  `src/isdf/zeta_mubatch.py:2763` (`_contract_v_face_1q_host`),
  `src/gw/gflat_memory_model.py:537` (`will_1q_v` 1-q `g_tile` formula),
  `src/gw/gw_init.py:2912,2939` (`_parent_finite_stats_program`, `_canonical_coulomb_stats`),
  `src/gw/gw_jax.py:2245` (`_prepare_oneshot_host_staging` hoisted BEFORE `_prepare_oneshot_response`).
- **Observability (W24K):** Enhanced `q-G-tile` `LoopProgress` (`note="q k/Q, G-tile t/T"`)
  with `finish(details=...)`; child timers `v_q.1q_{b_stage,zstore_read,gemm,zeta_write,v_d2h,v_restore}`,
  `coulomb.validate`, and (on restart) `restart_load.{read_h5,charge_carrier,current_carrier}`.
- **Wave 24J Hardening:**
  - **1-q `g_tile` (`gflat_memory_model.py:540`):** Prices 1 `q` at a time (`4×–5×`
    wider tiles), bringing 1-q `V_q` within `+0.7 s` of Resident (`11.50 s` vs
    `10.75 s` at `89.9%` GPU busy on `4×4`, and `1 min 56 s` on `8×8`).
  - **Bounded Coulomb Validation (`gw_init.py:2939`):** Lazy `("parents", _price_parents)`
    route with lockstep `agreed_chunks` checks irreducible parents finite + `q=0`
    trace/Hermiticity using standard `jax.lax.psum`/`pmax` (zero `ordered_psum`),
    dropping ISDF peak **`7.95 → 5.55 GB`** on `4×4` (`7.41 → 5.02 GB` on restart)
    and **`30.79 → 20.60 GB`** on `8×8`. **Never taken under `LORRAX_SANITY=strict`.**
  - **Pre-`gw.head_dft` `V_q` Spill (`gw_jax.py:2245`):** Runs early `Σ_x` and spills
    `V_q` to `QHostSpill` *before* `gw.head_dft`, dropping head-wing peak
    **`6.05 → 3.51 GB`** (`4×4`) and cutting head-wing wall `8.94 → 2.80 s`.

```text
Time (_contract_v_face_1q_host, overlap=True) ──────────────────────────────►
[3 PCIe H2D    ] |H2D B_0|H2D B_1      |H2D B_2      |
[2 GPU Compute ]         |==G-tiles q0==|==G-tiles q1==|==G-tiles q2==|val(parents)|Sigma_x|
[4 PCIe D2H    ]                        |Async D2H V_0 |Async D2H V_1 |D2H V_2|    |spill V|
[5 Host RAM    ] [B_0..Q-1] -> free B_0, store V_0 -> free B_1, store V_1 ... [V_host ready]
[1 GPU HBM Live] [F] + [B_q (1M) + B_{q+1} (1M)] + [V_q acc (1M)] + [V_{q-1} (1M)] + [g_tile]
                 ▲ V_q freed BEFORE gw.head_dft; restore_q_host_spill_streaming <= 512 MiB
```

### Stage 2A — `χ₀(0)`, 1-q `W.lr_channels`, 1-q Static Dyson `W(0)` & Streamed HDF5 {#stage-2a}

- **Owners:** `src/gw/screening.py:127` (`screening_host_staging_plan` — strictly
  `resident` T0 vs `host_staged` T2), `src/gw/screening.py:1195`
  (`_compute_static_w_host_staged`), `src/gw/lr_channels.py:374,479,626,656,716`
  (stationary-`C` skinny `shard_map` `_lr_programs`, 1-q `begin`/`fchiw_slice`/`finish_from_fchiw`/`finish`),
  `src/gw/w_isdf.py:1955,2100,2197,2701` (`_PINNED_BURST_FLUSH_BYTES`, `_run_1q_host_staged_dyson`, `_post_dyson_chunk_room`,
  `solve_w`), `src/gw/gw_output.py:445` (`_stream_write_w0_slab`).
- **Observability (W24K):** Sequential non-nesting `LoopProgress` cards for
  `long-range W0 channels (F*chi0)`, `static Dyson W(0) (1-q host-staged)`, and
  `writing W0_qmunu (1-q host stream)`; child timers `chi.spill_to_host`,
  `lr_channels.1q_{h2d,contract}`, `dyson.1q_{h2d,solve,d2h}`, `persist_w0.write_slab_q`.
- **Wave 24J & 24N Hardening:**
  - `chi0_q_solve` is spilled to `QHostSpill` **before** `lr_channels.begin(chi0_host, ...)`
    (with `except BaseException:` cleanup), and `lr_channels` contracts 1 `q` at
    a time (`admit=(q==0)`, preserving `len(_LR_COMPILED) == 3`), dropping
    Screening peak **`5.69 → 3.64 GB`** on `4×4` and eliminating the `10.19 GB`
    over-budget warning on `8×8`.
  - **Stationary-`C` Skinny `shard_map` (`lr_channels.py:374`, W24N):** Replaces
    `distrib_la.matmul` in `_lr_programs` (whose tiny `O(n_L * mu / P)` output
    tile fragmented `n_L=22 × 11,280` into `1,128` panels / `33,840` NCCLs on
    `4×4` and `7,520` panels / `225,600` NCCLs on `8×8`!) with direct
    stationary-`C` contractions (`all_gather` + local GEMM + `ordered_psum_scatter`
    on `O(n_L * mu)` channel rows, zero `n_L` padding, zero copies of `C`,
    reduction-guard compliant at `P >= 9`). Cuts `W.lr_channels` from
    **`7.51 s` (W24J) → `0.3 s` (W24N, `25×` faster, measured in `62984595`)**
    on `4×4` (`screened W` `32.4 → 20.85 s`, `-35.6%`) and projects
    `~60+ s → < 0.5 s` on `8×8`. Additionally, `distrib_la.matmul._panel_budget_bytes`
    floors skinny-output `panel_matmul` calls (such as tangential reductions) at
    `min(a_tile + b_tile, 16 MiB)` while leaving large-square GEMMs untouched.
  - `_PINNED_BURST_FLUSH_BYTES = 512 MiB` flushes pending D2H before launching a
    large H2D prefetch whenever concurrent D2H+H2D would spike PJRT pinned RAM.

```text
Time (Stage 2A, Tier-2 1-q Static Dyson) ───────────────────────────────────►
[3 PCIe H2D    ] |chi0_q(LR)| |V_0,chi_0|V_1,chi_1       |V_2,chi_2       |
[2 GPU Compute ] |1q F*chi  |           |LU Dyson q0+cov |LU Dyson q1+cov |LU q2|LR finish|
[4 PCIe D2H    ] |spill chi0|                            |Async D2H W0_0  |W0_1 |W0_2|
[5 Host RAM    ] [V_host + chi0_host -> release chi0_q, store W0_q (<= 2*QM)]
[6 HDF5 SlabIO ]                                                                    |1-q SlabIO W0|
[1 GPU HBM Live] [F] + [V_q, chi_q, A, W0_q <= 4*M] + [cusolverMp ws + ctx]
                 ▲ single deferred host sync AFTER loop; _PINNED_BURST_FLUSH_BYTES <= 512 MiB
```

### Stage 2B — Probe `χ₀(iω_p)`, Fused 1-q Dyson + GN/HL-PPM & Sparse CPU Tail {#stage-2b}

- **Owners:** `src/gw/screening.py:1504` (`compute_screening_host_staged`),
  `src/gw/screening.py:1858` (`_on_probe_q`),
  `src/gw/minimax_screening.py:1303,1372` (`_gn_ppm_fit_1q_from_w`,
  `finalize_host_staged_gn_ppm_fit`).
- **Observability (W24K):** `log_stage_row("screening route", ...)` + 1-q
  `LoopProgress` (`probe Dyson + GN-PPM fit (1-q host-staged)`); child timers
  `gn_ppm.fit.{1q_kernel,1q_d2h,tail_mask,tail_cpu_apply,b_odd_cpu}` (nested
  safely under `gn_ppm.fit`, zero double-counting).
- **Wave 24J Hardening:**
  - `W0_q.delete()` immediately after `_gn_ppm_fit_1q_from_w`; `V_host[q]` and
    `W0_host[q]` released progressively via `release_q_slice`.
  - `_persist_screening` pops `W_by_role.pop("_gamma_rows")` once persisted,
    freeing **`4.07 GB/rank`** on `8×8` (`1.02 GB/rank` on `4×4`) before Stage 3!
  - `finalize_host_staged_gn_ppm_fit` rescales the `<= 0.4%` extreme-tail entries
    in-place on CPU NumPy (`~5 ms`, `0 B` PCIe, bit-identical IEEE-754 float64).

```text
Time (Stage 2B, Fused 1-q Probe Dyson + GN-PPM Fit) ────────────────────────►
[3 PCIe H2D    ] |V_q,chi_q|   |W0_q,V_q|       |V_{q+1},chi_{q+1}|
[2 GPU Compute ]           |LU Dyson q|cov|fit_1q(Om,B,v)|        |LU Dyson q+1|
[4 PCIe D2H    ]                                         |Async D2H (Om,B,v)_q |
[5 Host RAM    ] [release V_q, W0_q -> store Om_q, B_q, v_q] [CPU sparse tail] [pop _gamma_rows]
[1 GPU HBM Live] [F] + [<= 4*M Dyson] -> [<= 3*M fit_1q] -> [0*M after flush]
```

### Stage 2C — Tangential Screening (`response_bank.py`) {#stage-2c}

- **Owners:** `src/gw/response_bank.py:2782,3000,4763` (CPU `memory.room // 2`
  bank cap, `compute_moment_bank` with W24K `LoopProgress`, `produce_sample_bank`).
- **Mechanism:** Already fuses `(W_c, dW_c/ds)` pair Dyson solves per `q_batch`
  (`qwidth >= 1`) and streams bank payloads to host or rank-local `StreamedBank`
  files. One remaining optional optimization (`roots = V^{1/2}` on `QHostSpill`)
  is tracked in [§6](#known-seams).

### Stage 3 — `Σ_c(ω)`: Zero-PCIe CPU Pole Census & `<= 512 MiB` `K`-Slab Row Stream {#stage-3}

- **Owners:** `src/gw/ppm_sigma.py:1687` (`compute_sigma_c_ppm_omega_grid`),
  `src/gw/mpa/sigma.py:2959,2994,3960,4258` (`_spill_pole_4d_to_host_slabs`,
  `_q_host_spill_row_slab`, `MemoryPoleSource`, `summarize_host_staged`).
- **Observability (W24K):** `log_stage_row("pole staging", ...)`, `K`-slab note
  on `tau_sweep` `LoopProgress` (`slab k/K, node i/N`), 1-q `LoopProgress` for
  invalid-mode static `W` when `n_invalid > 0`; child timers `sigma.invalid_static`,
  `sigma.mask_live_poles`, `tau.pole_slab_h2d`, and `tau.pole_slab_spill`
  (the `tau.*` pair surfaces automatically in verbose `timing.sigma_tau`!).
- **Wave 24J, 24M & 24N Hardening (Eliminated the `8×8` Host OOM, `30.5 GB` PCIe, & CPU/Face Stalls):**
  1. **Threaded Clean-Chunk CPU `MemoryPoleSource` & `sigma.census` (`sigma.py:4026-4490`, W24J + W24N):**
     Masks, validates, and summarizes `QHostSpill` poles directly on CPU NumPy
     (**`0 B` GPU D2H/H2D**, eliminating `7.64 GB` PCIe on `4×4` and `30.5 GB`
     on `8×8`). Wave 24L fused counts+bounds into 1 process gather (and a 2-int
     fast path in `__init__`); Wave 24N replaced 1-thread `np.abs(complex128)`
     (`hypot()`) + 18-pass selector scans with contiguous `view(float)`
     `isfinite`, `(re!=0)|(im!=0)` live masks, single `(a_lo, a_hi)` selector
     interval short-circuits, and affinity-bounded `ThreadPoolExecutor` (`<= 8`
     threads), cutting `Sigma_c` setup (`head, at-DFT & I/O`, incl.
     `MemoryPoleSource` + `sigma.census`) from **`11.11 s → 4.62 s` (`−6.49 s`,
     measured in `62984595`)** on `4×4` and `56 s → ~1.5 s` projected on `8×8`!
  2. **Fixed `om_q` `+0.254 GB` leak (`ppm_sigma.py:1282,1939`):** Recovers
     `"axis"` layout on `4×4` (`65.16 → 38.82 s`, `95.3%` GPU busy!).
  3. **`stream_q_host_row_slab_4d` (`sigma.py:2994` → `collectives.py:1309`):**
     Streams each slab `[s0:s1)` in `<= 512 MiB` strips (`0 B` `np.concatenate`
     host spike, `<= 512 MiB` PJRT pinned pool; `consume=True` when `K=1` frees
     `Omega`/`B` host slots before `tau_sweep` XLA compilation!).
  4. **Face-Layout Active-Panel Prefetch + Outer CUDA LHS + Zero-Copy `face_raw_b` (W24M):**
     When tight budgets drop `chi0` or `Sigma_c` from `"axis"` (`O(sqrt(P))`) to
     `"face"` (`O(1)`), `distrib_la._panel_matmul` (`active=True`) compacts live
     panels via `vmap(interval)` into an unconditional double-buffered
     `lax.while_loop` (`gather(j_next)` overlapped with `product(j)` behind an
     R82 `optimization_barrier`), and outer `cuda_lhs_jit` restores XLA's
     LatencyHidingScheduler across all face kernels (`w_isdf.py`,
     `response_bank.py`, `ppm_tau_kernel.py`, `ppm_accumulators.py`,
     `cohsex_sigma.py`, `isdf/core.py`, `common/contract_bands.py`,
     `lr_channels.py`; ROCm/CPU/`1×1` safely no-op). Additionally, `w_isdf.py`
     (`direct_subtiles`, `photon_subtiles`), `response_bank.py`, and
     `mpa/sigma.py` eliminate redundant `1×F/P` conjugated right-operand copies
     in `"face"` mode. Live Perlmutter CUPTI proves **`65.2%` NCCL overlap** in
     `"face"` `chi.exec` (`10.48 → 8.43 s`, `-19.6%`) and **`41.7%` NCCL
     overlap** in `"face"` `sigma.tau_sweep` (`64.68 → 57.04 s`, `-11.8%`,
     `95.7%` GPU busy)!

```text
Time (Stage 3, Zero-PCIe Threaded Census + <=512 MiB K-Slab + Face Prefetch) ──►
[5 Host RAM    ] [8-thr CPU mask+census (0.2s, 0B GPU)] [free Om/B if K=1]
[3 PCIe H2D    ]   |<=512MB strips slab 0 (0.15s)|               |strips slab 1|
[2 GPU Compute ]                                 |=== active_gemm panel j ===|=== j+1 ===|
[  GPU NCCL    ]                                 |   all_gather(j+1) (42-65% overlapped!)|
[1 GPU HBM Live] [F (psi_nmu, psi_mun, zero-copy face_raw_b)] + [1.5*Q*M / K pole slab]
```

---

## 4. Master Sync, Flush, Barrier & Pinned-Pool Contract Table {#sync-contracts}

Every blocking synchronization, collective metadata gather, or pinned-pool flush
in the offloading pipeline exists for **one specific correctness, liveness, or
HBM/host-RAM ceiling contract**. Do not remove or reorder any row without proving
the invariant holds at both `P = 4` and `P = 16`:

| Stage / Site (`file:line`) | Sync / Barrier Mechanism | Collective? | Mandatory Contract (What Breaks If Removed/Moved) |
|---|---|---|---|
| `restore_q_host_spill_streaming` & `stream_q_host_row_slab_4d` (`collectives.py:1204,1309`) | `jax.block_until_ready(out)` per `<= 512 MiB` row strip | Local | **Critical Host-RAM Cap:** keeps PJRT's permanent `host_memory_allocator_` pinned BFC pool at `<= 512 MiB` instead of `21.5–38 GB/rank` (removing causes Linux OOM on 8×8!). |
| `AsyncQHostWriter.submit(..., flush_prior=True)` (`collectives.py:935`) | `flush()` of step `q-1` before step `q` D2H | Local | Caps inflight D2H GPU HBM to `1*M` (prevents `Q*M` GPU accumulation). |
| `AsyncQHostWriter.__exit__` (`collectives.py:982`) | `flush()` on normal exit, `discard()` on error | Local | Ensures all `q_shards[q]` are materialized in NumPy before readers touch them, and frees GPU buffers on exception without hanging. |
| `_PINNED_BURST_FLUSH_BYTES = 512 MiB` (`w_isdf.py:1955,2313`) | Flush pending D2H before prefetching next `q` H2D if combined `> 512 MiB` | Local | Prevents `~7.3 GB` simultaneous D2H+H2D PJRT pinned burst in 1-q Screening on 8×8. |
| `_contract_v_face_1q_host` (`zeta_mubatch.py:2763`) | `block_until_ready(V_q)` gated on `if not overlap:` | Local | When `overlap=False` (tight room), guarantees `V_q` frees before `B_{q+1}` allocates; skipped when `overlap=True` so `AsyncQHostWriter` overlaps D2H. |
| `_canonical_coulomb_stats` (`gw_init.py:2939`) | Lockstep `agreed_chunks` on `ModuleDoesNotFit`/`RESOURCE_EXHAUSTED` → `"parents"` | Yes (KV) | All ranks must agree on falling back to `"parents"` (never taken under `LORRAX_SANITY=strict`); prevents per-rank collective divergence. |
| `_post_dyson_chunk_room` (`w_isdf.py:2197`) | `agreed_chunk(avail_room)` + `all_gather_processes` (`q_hi`, `base`) | Yes (KV) | **Critical multi-rank liveness:** every rank must select identical `getrs` cap; divergence deadlocks cuSOLVERMp/NCCL. |
| `screening.py` `chi0_host` spill before `lr_channels.begin` | `try ... except BaseException: release_q_slice(chi0_host, ...)` | Local | Ensures `chi0` GPU buffer is freed before 1-q `W.lr_channels` and host slots are freed on any exception. |
| `_persist_screening` (`screening.py`) | `W_by_role.pop("_gamma_rows", None)` | Local | Releases `2*M` (`4.07 GB/rank` on 8×8) before Stage 3 enters `Sigma_c`. |
| `hartree.py:645-650` | Unconditional `release_read_staging()` + `clear_retained_psi_G()` | Local | Prevents stale host `psi_G` staging buffers from lingering into Screening/Sigma. |
| `_on_probe_q` (`screening.py:1858`) | Single deferred `jax.device_get` **after** `q` loop + `probe_writer.flush()` before host read | Local | Replaces `4*Q` per-q stream drains with one boundary sync while guaranteeing all D2H slots exist before CPU finalize. |
| `_prepare_fresh_isdf` (`gw_init.py`) | `_sess.close()` (drains async `SlabIO` writes) | Yes (MPI) | Guarantees background PHDF5 writers finish reading `V_qmunu` before `_coulomb_on_wedge(..., consume=True)` deletes it. |

---

## 5. Empirical Perlmutter `nsys` & `LORRAX_MEMORY_TRACE` Validation {#empirical-validation}

All measurements below were captured on NERSC Perlmutter `4×A100-SXM4-80GB`
(`MoS₂ 4×4` ZG, `1,264` bands, `11,280` centroids, `3×3×1` $k$, `30 Ry`, warm
JAX cache) and `16×A100-SXM4-80GB` (`MoS₂ 8×8` ZG, `5,057` bands, `45,120`
centroids, `25 Ry`). Evidence class is tagged on every row.

### 5.1 Whole-Run CUPTI Overlap & HBM Proof (`4×4` ZG, `4×A100-80GB`)

| Metric | Evidence Tag | **Resident `63.4 GB`** *(W24I `62969285`)* | **Regressed `5.5 GB`** *(W24G `62954410`)* | **Async `5.5 GB`** *(W24I `62969285`)* | **Hardened `5.5 GB`** *(W24J `62973317`)* | **Gantt-Optimized `5.55 GB`** *(W24N `62984595`)* | **Hardened `5.5 GB` Restart** *(W24J/M `62979720`)* |
|---|---|---:|---:|---:|---:|---:|---:|
| **Peak GPU HBM / rank** | `LORRAX_MEMORY_TRACE` | `31.00 GB` | `7.95 GB` *(145%)* | `7.95 GB` *(145%)* | `5.55 GB` *(101%)* | **`5.55 GB`** *(100%, 0 over)* | **`5.33 GB`** *(97%, 0 over)* |
| **Peak Host RSS / rank** | `Stage Timer` (`ru_maxrss`) | `22.04 GB` | `17.34 GB` | `18.57 GB` | `17.54 GB` | **`16.67 GB`** *(`17.55` nsys)* | **`11.62 GB`** |
| **JAX Compile (warm)** | `Stage Timer` | `8.66 s` | `12.31 s` | `0.00 s` | `0.00 s` | **`0.00 s` (`0/205`)** | `1.13 s` |
| **ISDF + `V(q)` (`<ζ\|V_q\|ζ>`)** | `Stage Timer` | `50.6 s` (`10.8 s`) | `178.2 s` (`14.8 s`) | `62.8 s` (`11.8 s`) | `69.7 s` (`11.5 s`) | **`70.5 s` (`10.8 s` == Res!)** | `5.9 s` *(load)* |
| **`W.lr_channels` (`F·χ₀`)** | `nsys` / `Stage Timer` | `1.76 s` *(batched)* | — | `1.76 s` *(5.69 GB)* | `7.51 s` *(panel bug)* | **`0.3 s` (`25×` faster!)** | — |
| **`screened W (GN-PPM)`** | `Stage Timer` | `11.1 s` / `24.51 G` | `26.9 s` / `5.69 G` | `27.1 s` / `5.69 G` | `32.4 s` / `3.64 G` | **`20.85 s` (`-35.6%`) / `3.64 G`** | `21.82 s` / `3.63 G` |
| **`Self-energy` (total / `head+census`)** | `Stage Timer` | `48.2 s` | `51.0 s` | `50.2 s` | `55.0 s` (`~11 s`) | **`46.82 s` (`4.62 s`!)** | `49.9 s` |
| **`sigma.tau_sweep`** | `nsys` + `MEMORY_TRACE` | `38.85 s` (`94.6%`) / `7.09 G` | `40.0 s` / `5.33 G` | `39.69 s` (`93.1%`) / `5.33 G` | `38.82 s` (`95.3%`) / `5.33 G` | **`38.9–39.0 s` / `5.33 G`** | **`38.31 s` / `5.33 G`** |
| **Net Exposed PCIe (H2D+D2H)** | `nsys Kernel/Memcpy Union` | `2.73 s` | — | `4.15 s` (`+1.42 s`) | **`3.65 s` (`+0.92 s` / `+0.7%`)** | *(same 0-PCIe pole path)* | — |
| **Numerical Parity (`eqp1` mean)** | `Stage Timer` (`eqp1.dat`) | Reference | `~1e-9 eV` | `~1e-9 eV` | `1.64e-9 eV` vs Res | **`6.56e-12 eV` vs W24M** (`1.37e-9` vs Res) | **`0.000e+00 eV`** vs Fresh |

### 5.2 Wave 24M `"face"` Active-Panel Prefetch & Outer CUDA LHS Proof (`4×4` @ `4.9 GB`, `62983363`)

Measured on `4×A100-80GB` (`n4_4p9G_face` warm `nsys`, `4.9 GB` budget forcing `"face"` layout in both `chi0` and `Sigma_c`, parity `0.000e+00 eV` vs `"axis"` on all `1,525` states):

| NVTX Stage (`"face"` layout) | **Wave 24I** *(no active prefetch, nested LHS stripped)* | **Wave 24M** *(double-buffered active `while_loop` + outer `cuda_lhs_jit`)* | **Speedup & Hardware Overlap** |
|---|---:|---:|---|
| `stage:chi.exec` (`compute_chi0`) | `10.48 s` (`0.00 s` ov) | **`8.43 s`** (`95.6%` busy, `6.51 s` comp, `4.46 s` NCCL) | **`−2.05 s` (`−19.6%`)**, **`2.91 s` (`65.2%`) NCCL hidden!** |
| `stage:sigma.tau_sweep` | `64.68 s` (`93.6%` busy, `0.00 s` ov) | **`57.04 s`** (`95.7%` busy, `46.04 s` comp, `14.67 s` NCCL) | **`−7.64 s` (`−11.8%`)**, **`6.11 s` (`41.7%`) NCCL hidden!** |
| `compute_screening_host_staged` | `41.03 s` (`64.4%` busy) | **`33.99 s`** (`67.5%` busy, `dyson.1q_solve 85.8%` busy) | **`−7.04 s` (`−17.2%`)** |
| `AsyncQHostWriter.flush` | `3.24 s` | **`2.02 s`** | **`−1.22 s` (`−37.7%`)** |

### 5.3 `192`-Atom `MoS₂ 8×8` ZG (`16×A100-80GB`), Multi-Approach Parity & ROCm/Frontier Portability

- **`P=16 8×8` (`22.0 GB` budget, job `62973317`, `Stage Timer`):**
  - `MEMORY PLAN` predicts `20.90 GB/rank` device peak (`95%` budget) and `47.94 GB/rank` host peak.
  - Stage `[1/4] ISDF + V(q) + Coulomb validation (parents)` measured **`20.60 GB/rank` in `8 min 33 s`** (vs `38.82 GB` / `8 min 18 s` Resident and `30.79 GB` in W24H — **`-18.22 GB` HBM for `+15 s`**).
  - Stage `[2/4] Screening (host-staged 1-q T2)` completed in **`17 min 42 s` at `24.21 GB/rank`** (vs `50.13 GB` Resident — **`-25.92 GB` HBM**, zero over-budget warnings, live Node-0 host RSS **`31.1–31.8 GB/rank`** vs `69.54 GB/rank` Linux host OOM in W24H!).
  - Stage `[3/4] Self-energy Sigma` entered `Sigma_c` cleanly (`68 / 294` quadrature nodes before hitting the 40-min interactive slot limit — zero OOM!). That log also empirically confirmed the two `8×8` gaps eliminated by Wave 24M+24N: `56 s` in 1-thread CPU `MemoryPoleSource`+`sigma.census` (now threaded `~1.5 s` in W24N) and `~60+ s` in fragmented `W.lr_channels` + serialized `"face"` `chi0`/`Sigma_c` (now stationary-`C` `< 0.5 s` in W24N and `42–65%` NCCL-overlapped in W24M).
- **Multi-Approach Parity (`4×A100-80GB`, Jobs `62979720` & `62983363`):**
  - **`k12_tight` (`0.25 GB`, `0.49 GB` peak, `RouteGHostPipeline` `nsys` `94.3%` `zstore_write` D2H overlap) vs `k12_res` (`5.34 GB`):** `eqp0` mean **`1.62e-11 eV`**, `eqp1` mean **`4.50e-11 eV`**.
  - **`k12_tan_tight` (Tangential, `3.0 GB`, `3.11 GB` peak, `94.5 s`) vs `k12_tan_res` (`5.60 GB`, `84.0 s`):** `eqp0` mean **`5.57e-12 eV`**, `eqp1` mean **`1.37e-11 eV`**.
  - **`k12_qsgw_tight` (`0.25 GB`, `qp_solver = self_consistent`, 3 SC maps) vs `k12_qsgw_res` (`63.4 GB`):** **bit-identical SC gaps to all 9 printed decimals** (`2.991692671`, `2.396819014`, `2.890407140 eV`).
- **ROCm / OLCF Frontier Live Hardware Verification (`4×MI250X`, ROCm 7.14.1, JAX 0.9.1, Jobs `6149851` & `6151305` on `frontier00028`):**
  Every Wave 24A–24N offloading primitive (`QHostSpill`, `AsyncQHostWriter`,
  `_H2D_CHUNK_BYTES` `shard_map`, `stream_q_host_row_slab_4d`, `RouteGHostPipeline`,
  1-q `V_q`, unified `_run_1q_host_staged_dyson`, stationary-`C` `W.lr_channels`,
  threaded CPU `MemoryPoleSource`/`sigma.census`, `canonical Coulomb` `"parents"`,
  and `cuda_lhs_jit` guarded strictly to `platform == "CUDA"` so RCCL is untouched)
  passed live on real MI250X hardware with **zero ROCm/RCCL/JAX-0.9.1 errors**:
  - `gate_aot_hbm_ceilings.py` (`LORRAX_STRICT_POST_W21=1`): **9/9 PASS** (`26.3 s`);
    `gate_coulomb_q_stream.py` (`P=4` MPI): **4/4 PASS** (`7.18e-15`).
  - **`CrI₃ b1120` (magnetic TRS-broken, GN-PPM, `4×MI250X`):** `49.0 GB` Resident (`24.53 GB` peak, `140.85 s`) vs `2.0 GB` Tight (`2.98 GB` peak — **8.2× HBM cut**, `eqp0` mean `1.72e-8 eV`, `eqp1` mean `2.71e-8 eV`, `H(QP)` gap `3.059 eV` exact) vs `1.5 GB` Ultra-Tight (`3-slab` poles, `Sigma_c` `1.91 → 0.89 GB`, **bit-exact `0.000e+00 eV`** vs `2.0 GB`).
  - **`Si 1092` Tangential (`head_correction=full`, `4×MI250X`):** `49.0 GB` Resident (`11.40 GB` peak, **`89.84 s`** vs `125.69 s` W21) vs `2.0 GB` Tight (**`1.98 GB` peak = `99%` of budget**, `5.76×` HBM cut, `~88 s` compute, `H(QP)` gap `1.194 vs 1.194 eV`).

---

## 6. Completed Simplifications, Remaining Seams & Architectural HBM Floor {#known-seams}

### Completed Simplifications (Waves 24J, 24L, 24M, 24N)

1. **Retired legacy synchronous `io_callback` path in `make_route_g_kernel(..., psi_source='host')` (`-95 LOC`, W24J):**
   All host-staged Route-G (Tier 2 & Tier 3) now runs exclusively through
   `RouteGHostPipeline` (double-buffered `128 MiB` async H2D + single static-shape
   compiled kernel).
2. **Collapsed middle Dyson Tier-1 into Tier-2 (`-255 LOC`, W24J) and unified `local`+`distributed` 1-q Dyson into `_run_1q_host_staged_dyson` (W24L):**
   Screening now has strictly **two** tracks — **Resident (T0)** and **1-q
   Host-Staged (T2)** — backed by one shared 1-q Dyson loop, preserving
   identical asymptotic FLOPs and collectives with strictly lower HBM.
3. **Unified `memory_plan.py` and `stage_inventory.py` around `_evaluate_gw_stage_model` (`-431 LOC`, W24L) and added 4 `QHostSpill` lifecycle helpers:**
   Single formula source for both `MEMORY PLAN` printing and runtime admission;
   removed 11 redundant `agreed_chunk` double-collectives and cached `_processes_on_this_node()`.
4. **Eliminated `restart load` `7.41 GB` transient peak (`→ 5.02 GB`, `10.94 → 4.85 s`, W24J):**
   Solved automatically with zero restart-HDF5 complexity by the `"parents"` route
   in `_canonical_coulomb_stats`.
5. **Replaced `lr_channels` padded `distrib_la.matmul` with stationary-`C` skinny `shard_map` & simplified active `panel_matmul` to one `lax.while_loop` (W24N):**
   Deleted `channel_face` padding and nested `lax.cond(n_live > 1)` while
   eliminating `33,840–225,600` tiny NCCLs and keeping `42–65%` face-panel overlap.

### Remaining Optional Seams (Low Priority — Do Only If Needed)

1. **Tangential `roots` (`V^{1/2}`, `src/gw/response_bank.py:5165`):**
   Allowing `roots` to live on `QHostSpill` (reusing `slice_host_spill` per
   `q_batch`) would drop tangential screening HBM to the same `1*M` floor as
   GN-PPM whenever `V^{1/2}` is large.
2. **Symmetric-crystal `not mu_basis.is_identity` 1-q restart pack (`src/gw/gw_init.py`):**
   On crystals with non-identity spatial point-group packing on restart, a
   ~35-LOC 1-q spill+pack loop in `_coulomb_on_wedge` would avoid temporary full-Q
   device packing if a tight-budget restart ever spikes there.

### Architectural HBM Floor (Where to Stop)

Every GW stage now sits at the natural single-`q` / single-copy architectural
floor without disk-backed `(μ, ν)` sub-tiling of `χ₀` and `Σ_c`:

- **ISDF & `V(q)`:** `F + 2*M + g_tile` (or `F + 256 MiB + μ-batch` during Route-G).
- **Screening & GN-PPM:** `F + 4*M + cuSOLVERMp/rocSOLVER ws + ctx`.
- **Self-Energy `Σ_c`:** `F + 1.5*Q*M/K + row_pass`.
- **Host RAM:** `HOST_BASE + 3*Q*M + ng_zeta` (or `max(psi_slab, Q*M) + ZStore` in ISDF; `<= 2*Q*M` with `disk_backed_w0`, and `<= 1*Q*M` in static Dyson / `1.56*Q*M` in TRS GN-PPM with automatic `disk_backed_v` reading 1-q `V_qmunu` from `isdf_tensors_<N>.h5` via `SlabIO` when `2*Q*M > host_budget`, Wave 25; `<= 512 MiB` PJRT pinned pool).

Going below `F + 1*M` HBM or `Q*M` host RAM would require disk-backed `(μ, ν)`
sub-tiling of the `k`-convolution in `χ₀` and `Σ_c` — only warranted if a future
system exceeds `~80k` centroids or `nq >= 9` on 4 nodes.
