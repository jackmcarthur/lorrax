# GWJAX Async Offload, Overlap & Residency Reference {#top}

> [!NOTE]
> **Single source of truth for the current Wave 28 pipeline:** For the
> up-to-date Three Residency Tiers (GPU HBM / Host RAM / Disk, including
> permanent `1× psi_parent`, `DiskPoleSource`, `QDiskSpill`, `SlabIO.open_prefetch`,
> 2-GEMM `V_q`, `mb=988` / donated Dyson & `eigh`), Stage 0–4 multi-lane Gantt
> timelines, and trace-backed optimality verdicts, see
> **[GW/BSE Pipeline Gantt & Optimality](gw_pipeline_gantt.md)**.
>
> This page remains the detailed reference for low-level `src/common/collectives.py`
> primitives, master sync/flush barrier contracts ([§4](#sync-contracts)), and
> Wave 24–27 CUPTI/ROCm validation logs ([§5](#empirical-validation)).

Use this manual before adding a new host spill, async transfer, stage loop,
timing hook, or memory-saving route in GWJAX:

- **Three-Class execution & memory taxonomy and 80 Ry ceiling:** [Execution & memory taxonomy](execution_taxonomy.md).
- **Rules for *when* host syncs / `device_put` are allowed:** [Host–device sync](host_device_sync.md).
- **Closed-form HBM formulas, allocator pool, and admission:** [Memory model](memory-model.md).
- **Collective HDF5 slab transport:** [SlabIO](slab_io.md).
- **Route-G μ-batch math and planner breakdown:** [μ-batch fit (route G)](zeta_fit_mubatch.md).

---

## 1. Six-Lane Execution Model & Shared Backend {#six-lanes}

Every stage in GWJAX is tracked across **six concurrent hardware/memory lanes**:

| Lane | Owner / Hardware | Primitives in LORRAX |
|---|---|---|
| **1. GPU HBM Live Set** | Accelerator DRAM (per rank, budget `B`) | `lxkit.memory.room()`, `admit()`, `donate_argnums`, explicit `.delete()` |
| **2. GPU Compute** | CUDA / ROCm default stream (or CPU BLAS/FFTW) | XLA GEMMs, `distrib_la` (cuSOLVERMp / rocSOLVER / ELPA / ScaLAPACK), `ffi.fft` (`kconv` modes 0–11) |
| **3. PCIe H2D** | Async host → device DMA (capped `<= 512 MiB` chunks, `MADV_HUGEPAGE` + threaded copy pool) | `common.collectives.put_local_device_shards`, `slice_host_spill`, `restore_q_host_spill_streaming`, `stream_q_host_row_slab_4d`, `stream_q_host_subtile_4d`, persistent 1-thread `RouteGHostPipeline` |
| **4. PCIe D2H** | Async device → host DMA (central `<= 512 MiB` strip-chunked) | `common.collectives.AsyncQHostWriter` (double-buffered `_double_buf_strip_cap`), `spill_to_q_host`, `write_q_host_slice`, `write_q_host_subtile`, Tier-2 `load_parent_psi_G` `pending_host`, `ZStore` host slabs |
| **5. Host RAM & PJRT Pinned Pool** | Per-rank process RSS (budget `H_rank`) | `QHostSpill`, `HostSpill`, `_advise_hugepage` (`>= 64 MiB`, `LORRAX_HOST_HUGEPAGE=0`), `_get_host_copy_pool`, `ZStore`, `PsiGStore`, `_H2D_CHUNK_BYTES = 512 MiB` PJRT BFC cap, `release_q_slice` progressive free |
| **6. Collective HDF5** | Parallel Lustre / NVMe (`SlabIO`) | `WfnLoader` (`WFN.h5`), `isdf_tensors_<N>.h5` (`write_1q_face_sharded` `<= 256 MiB` `"as-is"` writes, `restart=true` 1-$q$ `QHostSpill` reload, `DirectW0SlabWriter`, `W0_lr`), `read_1q_face_sharded` (`256 MiB` strips), `256 MiB` `G`-chunked `zeta_q.h5` |

### Shared Offloading Primitives (`src/common/collectives.py`) {#primitives}

All GW host-offloading paths share **one** backend in `src/common/collectives.py`
(zero raw `jax.device_put` outside `collectives.py` / `lxkit.placement`, enforced
by `tools/lint/test_no_raw_device_put.py`, zero unchunked `.copy_to_host_async()`
outside the audited allowlist, enforced by `tools/lint/test_host_transfer_chunking_lint.py`,
and **100% CUDA + ROCm portable** — zero CUDA-specific host-staging APIs):

| Primitive (`file:line`) | Exact Contract | GPU (CUDA / ROCm) vs CPU Behaviour |
|---|---|---|
| `HostSpill` (`collectives.py:613`) & `QHostSpill` (`collectives.py:1458`) | Store unsharded `(nq, ...)` / full-shard host buffers as per-local-device NumPy slots (`.ndim`/`.size`/`.is_deleted()`/`.delete()` protocol). `QHostSpill` supports `release_q_slice(spill, q0, q1)` for progressive RSS release and `allocate_q_host_spill(..., preallocate=True)` for writable `np.empty` sub-tile slots. | **GPU:** owned C-contiguous NumPy shards, 1-q slices, `<= 512 MiB` strip-chunked H2D/D2H. **CPU:** unified RAM guard — `spill_to_q_host` preserves single non-aliased copies so `arr.delete()` never doubles node RAM. |
| `_advise_hugepage` (`collectives.py:704`) & `_get_host_copy_pool` (`collectives.py:867`) | Best-effort Linux `madvise(MADV_HUGEPAGE)` on `>= 64 MiB` `HostSpill`/`QHostSpill` & `RouteGHostPipeline` staging buffers (page-aligned interior range, `LORRAX_HOST_HUGEPAGE=0` kill-switch) + shared affinity-bounded `ThreadPoolExecutor` for parallel 2D slice copies (`clear_collectives_staging_cache()` / `atexit` teardown). | **Linux GPU/CPU:** reduces TLB misses on multi-GB host spills & accelerates multi-GB slice staging (`0` behavior change on non-Linux). |
| `AsyncQHostWriter` (`collectives.py:1738`) & `write_q_host_slice` (`collectives.py:1662`) | Context-managed async D2H writer with central `<= 512 MiB` strip-chunking (`_double_buf_strip_cap`). `submit(spill, q, arr, delete=True, overlap=True, flush_prior=True)` overlaps PJRT `copy_to_host_async()` when per-shard bytes `<= PINNED_BURST_FLUSH_BYTES` (512 MiB) and transparently strip-chunks larger shards (`<= 2 * strip_cap <= 512 MiB` pinned peak). `discard()` cleans up GPU buffers on exception without blocking. | **GPU (`w==1`, `<= 512 MiB`):** 1-step (or multi-tensor with `flush_prior=False`) async D2H overlap (`96.8%` overlap measured on A100). **GPU (`> 512 MiB`):** double-buffered strip D2H. **CPU:** synchronous slice copy. |
| `put_local_device_shards` & `slice_host_spill` (`collectives.py:1896`) | Assembles a global `jax.Array` from per-local-device host buffers with zero collectives. On non-CPU accelerators, whenever a `HostSpill`/`QHostSpill` slice exceeds `_H2D_CHUNK_BYTES = 512 MiB`, automatically strip-streams in `<= 512 MiB` row strips with per-strip `block_until_ready`, bounding PJRT's pinned BFC pool even on `5.33–7.55 GB` 1-q faces (`73k–86.9k` centroids). | **GPU:** async H2D `<= 512 MiB` direct or strip-streamed `> 512 MiB`. **CPU:** direct shard wrap / slice copy. |
| `_H2D_CHUNK_BYTES = 512 MiB` & `PINNED_BURST_FLUSH_BYTES` (`collectives.py:662,667`) / `restore_q_host_spill_streaming` (`collectives.py:2261`) | Shared strip-streaming rebuilds `(nq, ...)` or 1-q GPU arrays in **`<= 512 MiB` row strips** via a cached `shard_map` `dynamic_update_slice` + `jax.block_until_ready(out)` per strip. `PINNED_BURST_FLUSH_BYTES` also flushes `q-1` async D2H before `q` H2D across Dyson, 1-q `C_q` eigh, 1-q `V_q` finalize, and 1-q GN-PPM probe writes (counting `anti_q` when `ordered=True`). | **GPU:** **Caps PJRT's permanent `host_memory_allocator_` pinned BFC pool at `<= 512 MiB`** instead of locking `2×–4×` full tensors (`~8–38 GB/rank` on 8×8!). **CPU:** zero-copy assembly. |
| `stream_q_host_row_slab_4d` & `stream_q_host_subtile_4d` (`collectives.py:2415`) / `write_q_host_subtile` (`collectives.py:2591`) | Streams a 1-D row slab `[s0:s1)` or 2-D sub-tile `[rs:rs+S_mu, cs:cs+S_nu]` across `q = 0..Q-1` between `QHostSpill` and GPU in contiguous strips strictly `<= 512 MiB` with per-strip `block_until_ready` and explicit `strip.delete()` (`0 B` host `np.concatenate` spike; `allocate_q_host_spill(..., preallocate=True)` allocates writable `np.empty` buffers, never mutating read-only PJRT views; `consume=True` ONLY on the final `(c, b)` tile). | **GPU:** bounds PJRT pinned pool `<= 512 MiB` for `Sigma_c`/`Sigma_x`/`invalid_static` 2D sub-tile H2D and `chi0` 2D sub-tile D2H (zero monolithic `Q·M` GPU `acc0` or D2H). **CPU:** direct NumPy slice. |
| `QHostSpill` lifecycle helpers (`ensure_q_host_spill`, `restore_any_host_spill`, `release_host_spill`, `q_host_spill_nbytes`) | Unify spilling, restoring, idempotent teardown, and byte accounting across Stages 1–3 (`-200 LOC` boilerplate in W24L). | **All platforms:** single source of truth for per-q host buffers. |
| Unified 1-q Dyson (`w_isdf.py`, `_run_1q_host_staged_dyson`) | Single pipelined 1-q host-staged Dyson driver serving both `local` and `distributed` (`cuSOLVERMp`/`rocSOLVER`/`ELPA`/`ScaLAPACK`) backends with pluggable `async_writer` (`AsyncQHostWriter` or `DirectW0SlabWriter`), `v_slice_fn` (`disk_backed_v`), `pass_v_to_callback`, `LoopProgress`, and `_PINNED_BURST_FLUSH_BYTES` guard. | **All platforms:** zero duplicated 1-q Dyson loops (W24L/W25/W26). |
| Direct 1-q disk streaming (`restart_bundle.py:2501,2680,2879`, `gw_output.py`) | Symmetric `read_1q_face_sharded` / `write_1q_face_sharded` (`<= 256 MiB` pinned `"as-is"` Lustre strips) + `write_psi_parent_sharded` + `read_restart_state_from_h5(..., return_v_host_spill=True)` for 1-$q$ `restart=true` reload. `DirectW0SlabWriter` streams 1-q `W0_q` directly GPU → `SlabIO` (`0 B` `W0_host`, atomic `W0_ready=False` guard until `persist_w0_and_head`). | **GPU (tight host RAM):** drops static screening host RAM to `1*QM` (`disk_backed_v` + `disk_backed_w0`), eliminates D2H/H2D round-trips, and keeps `restart=true` at `0` monolithic `Q·M` GPU peak (W25–27F). |
| Unified Memory Model (`src/common/memory_plan.py` + `src/gw/stage_inventory.py`) | `_evaluate_gw_stage_model` owns the single stage HBM/host peak calculation shared by `MEMORY PLAN` and runtime admission (preserving `lu_ws` in `Price.vendor` even when resident `jit(_prep)` dominates `dyson_dist_raw`), with `k_slabs <= mu // px` clamp. | **All platforms:** zero drift between printed plan and runtime decisions. |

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
> (`src/common/collectives.py:642`).

> [!IMPORTANT]
> **Hard CPU Unified-RAM Invariant:** On `JAX_PLATFORMS=cpu`, host RAM *is*
> device RAM. Both `plan_zeta_route_g` (`src/gw/gflat_memory_model.py:286`) and
> `screening_host_staging_plan` (`src/gw/screening.py:156`) automatically forbid
> redundant GPU-style host spills on CPU (`b_host_staged=False`,
> `mode="resident"`, CPU Tier-3 uses `device_passes` directly on JAX arrays).

---

## 2. End-to-End GWJAX Dataflow & Residency Map {#overview-flow}

Let $M = 16 N_\mu^2 / P$ be one per-rank 2-D sharded `(μ_X, ν_Y)` operator face,
$Q$ be the number of stored irreducible $q$-points ($Q \le N_k$), and
$F = 2 \cdot 16 N_{k,\text{par}} N_b n_s N_\mu / P$ be the resident pair of
canonical centroid wavefunction faces (`psi_nmu`, `psi_mun`).

GWJAX maintains strictly **two screening tracks** (**Resident T0** and **1-q
Host-Staged T2**; middle Tier-1 retired in W24J, `-255 LOC`) and strictly **one
host Route-G transfer engine** (`RouteGHostPipeline`; legacy `io_callback`
retired, `-95 LOC`), augmented in Waves 25–26 with automatic **disk-backed `V_q`
and direct GPU → `SlabIO` `W0_qmunu` streaming** whenever `2*Q*M` or `3*Q*M`
exceeds per-process host RAM:

```mermaid
flowchart TD
    WFN["1A. WFN.h5 Read (WfnLoader, 512 MiB band slabs + LoopProgress)"] --> PSI_MU["Resident psi(r_mu) faces F + Direct Hartree V_H"]
    WFN --> SRC{"Route-G psi(G) Tier (plan_zeta_route_g)"}
    SRC -->|"Tier 1: fits"| T1["GPU resident psi(G) (depth-1 FFT/read overlap)"]
    SRC -->|"Tier 2: host fits"| T2["Host psi(G) (W26 depth-1 async D2H/read overlap) -> RouteGHostPipeline 128 MiB H2D"]
    SRC -->|"Tier 3: > host RAM"| T3["host_passes (GPU) / device_passes (CPU) multi-pass slabs (sync on_g_chunk)"]

    PSI_MU --> CQ["1B. C_q direct column-tile QHostSpill (W27D, 0 Q*M GPU) + 1-q eigh -> B factor"]
    CQ -->|"comfort budget"| B_DEV["B resident on GPU (Q*M)"]
    CQ -->|"tight budget (b_host_staged)"| B_HOST["B spilled to QHostSpill (Q*M host, 0 GPU; 512 MiB flush guard)"]

    T1 --> ZFIT["1C. Route-G zeta(G) mu-batch fit -> ZStore (host/disk)"]
    T2 --> ZFIT
    T3 --> ZFIT

    ZFIT --> VQ{"1D. <zeta|V_q|zeta> 1-q Finalize (return_host_spill=True + 1-q restart stream) + 1-q Coulomb check + Deferred Restart Close"}
    B_DEV --> VQ
    B_HOST -->|"1-q B H2D + AsyncQHostWriter V D2H (512 MiB guard)"| VQ
    VQ -->|"comfort"| V_DEV["V_q resident on GPU (Q*M) -> Deferred restart close overlaps quad + gw.head_dft"]
    VQ -->|"tight (1-q V_q host/disk)"| V_HOST["Early 2D sub-tile Sigma_x (from QHostSpill/disk_v, 0 Q*M GPU) -> close -> drop V (disk_v) or keep V_host BEFORE gw.head_dft"]

    V_DEV --> SCR{"2. Screening (screening_host_staging_plan: T0 vs T2)"}
    V_HOST --> SCR
    SCR -->|"Resident (T0)"| SCR_RES["Batched chi0 -> Dyson W(0), W(iw_p) -> GPU PPM fit"]
    SCR -->|"Host-staged (T2 1-q)"| SCR_1Q["2A. 2D (mu_b, nu_c) chi0 -> direct QHostSpill (write_q_host_subtile) -> 1-q W.lr_channels -> 1-q Dyson W(0) (QHostSpill or DirectW0SlabWriter GPU->SlabIO, optional disk_v 256 MiB strips)"]
    SCR_1Q --> PROBE["2B. 2D (mu_b, nu_c) probe chi0 -> Fused 1-q Dyson (pass_v_to_callback when disk_v) + 1-q GN/HL-PPM + CPU sparse tail + pop _gamma_rows"]

    SCR_RES --> SIGMA["3. Sigma_c(omega): Resident poles -> tau-window sweep (CUDA-only WINDOW_OVERLAP)"]
    PROBE --> SIGMA_K["3. Sigma_c(omega): Threaded CPU prep + 2D (mu_b, nu_c) Col-Outer/Row-Inner sub-tile axis (<=512 MiB stream_q_host_subtile_4d) + amortized finish() (<=2 collectives)"]
    SIGMA --> QP["4. QP solve + eqp0/eqp1/sigma_diag output"]
    SIGMA_K --> QP
```

---

## 3. Stage-by-Stage Gantt Swimlanes, Overlap & Observability Contracts {#gantt-stages}

Each stage below documents the verified steady-state 6-lane overlap diagram,
source owners, HBM/host peak formulas, and the exact `LoopProgress` /
`timing.section` hooks that instrument it (all child timers verified
non-double-counting in `GWProductionReport.timings()`).

### Stage 1A — WFN Read, Centroid Sampling & Single-Pass Direct Hartree {#stage-1a}

- **Owners:** `src/gw/gw_init.py:4305` (`_prepare_fresh_isdf`),
  `src/common/psi_G_store.py:1195` (`load_parent_psi_G`, `_drain_pending_host` at `:1454`,
  `copy_to_host_async` at `:1580`, `on_g_chunk` callback at `:1559`),
  `src/gw/isdf_fitting.py:1402,1861` (`_Tier3ChannelRunner`, `stream_parent_psi_and_zstores`),
  `src/gw/hartree.py:645-650` (unconditional `release_read_staging()` + `clear_retained_psi_G()`).
- **Observability:** `LoopProgress` over WFN band slabs (`show_progress=False`
  on Tier-3 reloads so cards never nest); `psi_G_store.gslot.{read,a2a_faces,keep}`;
  `zeta_fit.tier3.pass` + per-pass Tier-3 `LoopProgress`.
- **Mechanism & Exact Tier Overlap:** Every `WFN.h5` coefficient read streams
  through a band-chunked `WfnLoader` path (`512 MiB` band slabs), extracting
  `ψ(r_μ)` onto `P(None, None, 'x', 'y')` faces (`F`) and accumulating
  occupied-band density `ρ(r)` → `V_H(G)` via a zero-collective G-slot observer.
  The **`1× WFN.h5` read** property holds for **asymmetric `L < R`** windows
  (including Tier-3 asymmetric passes where the small left window `L` stays
  resident while right-band slabs stream once); **symmetric `L == R` Tier-3**
  re-reads off-diagonal right-band blocks from `WFN.h5`.
  - **Tier 1 (`placement="device"` / `"none"`):** Depth-1 `pending` throttle
    overlaps chunk `b`'s GPU FFT+faces(+insert) with chunk `b+1`'s HDF5 read
    (`jax.block_until_ready(pending)` runs after read `b+1`). *Empirical 16-GPU
    `nsys` note (§5.4):* releasing chunk `b`'s pinned host staging buffer invokes
    `cudaFreeHost_v3020`, which performs an implicit `cudaDeviceSynchronize()`
    waiting on active `a2a_faces` kernels (`98%` GPU-busy time, not unpinning
    overhead), partially serializing chunk `b+1` read behind chunk `b`.
  - **Tier 2 (`placement="host"`, Wave 26):** Initiates `buf.copy_to_host_async()`
    on every addressable shard of `g_chunk` (`psi_G_store.py:1580`) and stores
    `pending_host = (g_chunk, _pending_shards, src, dst)`. Chunk `b`'s GPU FFT +
    async D2H overlaps chunk `b+1`'s HDF5 read; right after read `b+1` finishes
    (`t1`) and **before** any ragged tail-chunk `_finish_priced` memory admission
    or chunk `b+1` GPU FFT launch, `_drain_pending_host()` (`psi_G_store.py:1454`)
    materializes chunk `b` into `host_tiles` and releases the device buffer (at
    most 2 chunks live on GPU: `prev_g_chunk` during read, then `chunk + g_chunk`
    during FFT).
  - **Tier 3 (`on_g_chunk` callback):** Calls `jax.block_until_ready(accs)` (when
    `with_faces`) and executes `on_g_chunk(lo, wc, g_box)` synchronously before
    starting the next HDF5 read (no D2H/read overlap).

```text
Time (Tier 1 device/none & Wave 26 Tier 2 host — depth-1 overlap) ──────────►
[6 HDF5 SlabIO ] |═read bc0 (512MB)═|═read bc1═|═read bc2═| ...
[2 GPU Compute ]                    |FFT+rho 0 |FFT+rho 1 |FFT+rho 2|
[4 PCIe D2H    ]                    |  d2h0(T2)|  d2h1(T2)|  d2h2(T2)|
                                               ▲ _drain_pending_host() after read b+1, BEFORE _finish_priced
[5 Host RAM    ]                    [T2: host_tiles grows to nb/P * Gp * 16B]
[1 GPU HBM Live] [F_acc] + [<= 2x band slabs: prev_g_chunk during read, chunk+g_chunk during FFT]

Time (Tier 3 on_g_chunk — synchronous callback per chunk) ──────────────────►
[6 HDF5 SlabIO ] |═read bc0═|                  |═read bc1═|                  |
[2 GPU Compute ]            |FFT+rho 0|sync|cb0|          |FFT+rho 1|sync|cb1|
```

### Stage 1B — ISDF `C_q` Normal Equations & 1-q `B` Charge Factor (`b_host_staged`) {#stage-1b}

- **Owners:** `src/isdf/core.py:1368` (`_factor_c_q_face`, `flush_before_h2d` at `:1512`),
  `src/gw/gflat_memory_model.py:160,286` (`b_host_staged`, `plan_zeta_route_g`).
- **Observability:** `LoopProgress` (`ISDF metric eigh C_q^+ (1-q host-staged)`)
  over `q = 1..Q`; child timers inside `zeta_fit.cholesky`:
  `cplus.1q_{spill,h2d,eigh,d2h,restore}`.
- **Mechanism:** When `b_host_staged=True`, Wave 27D builds `C_q` directly
  from column tiles into `QHostSpill` (closing the `zeta C_q` `Q*M` GPU cliff —
  zero monolithic `(Q, μ, μ)` GPU allocation!), and `_factor_c_q_face` runs
  `eigh(C_q)` **1 `q` at a time**, immediately spilling `B_q` to `QHostSpill`
  via `AsyncQHostWriter`. This frees `Q*M` GPU HBM (`2.54 GB` on 4×4,
  `10.18 GB` on 8×8, `26.8 GB` on 80 Ry 73k, `37.8 GB` on 80 Ry 86.9k) so
  `ψ(G)` stays GPU-resident whenever it fits and Tier-3 μ-batches widen `4×`.
- **Pinned-Pool Guard (`core.py:1512`):**
  - When **`1*M < 512 MiB`** (`flush_before_h2d=False`, `overlap=True`): `B_{q-1}`
    async D2H overlaps `C_q` H2D and `eigh(C_q)` (drained inside `writer.submit`
    via `flush_prior=True`).
  - When **`1*M >= 512 MiB`** (`PINNED_BURST_FLUSH_BYTES`, `flush_before_h2d=True`):
    `writer.flush()` drains `B_{q-1}` D2H **strictly before** `C_q` H2D — giving
    **0% D2H overlap with `eigh(C_q)`** intentionally so multi-GB D2H and H2D
    bursts never coexist inside PJRT's permanent pinned host BFC pool.

```text
Time (b_host_staged=True, 1*M < 512 MiB: overlap=True) ─────────────────────►
[3 PCIe H2D    ] |C_0|                  |C_1|                  |C_2|
[2 GPU Compute ]     |== eigh(C_0)->B_0 ==|== eigh(C_1)->B_1 ==|== eigh(C_2) ==|
[4 PCIe D2H    ]                          |Async D2H B_0       |Async D2H B_1  |
[1 GPU HBM Live] [F] + [C_q + eigh ws + 1*M B_q + 1*M B_{q-1} inflight]

Time (b_host_staged=True, 1*M >= 512 MiB: flush_before_h2d=True) ───────────►
[3 PCIe H2D    ] |C_0|                 |C_1|                 |C_2|
[2 GPU Compute ]     |== eigh(C_0) ==|     |== eigh(C_1) ==|     |== eigh(C_2) ==|
[4 PCIe D2H    ]                     |D2H B_0 (flush)|       |D2H B_1 (flush)|
                 ▲ 0% D2H/H2D/eigh overlap — intentional PJRT pinned-pool safety
```

### Stage 1C — Route-G `ζ(G)` μ-Batch Fit (`RouteGHostPipeline`) {#stage-1c}

- **Owners:** `src/isdf/zeta_mubatch.py:954` (`RouteGHostPipeline`),
  `src/isdf/zeta_mubatch.py:1357` (`make_route_g_kernel`, GPU-resident only — legacy
  `io_callback` retired in W24J!), `src/isdf/zeta_mubatch.py:1972` (`ZStore`),
  `src/gw/gflat_memory_model.py:286` (`plan_zeta_route_g`).
- **Observability:** Existing `mu-batch` `LoopProgress` + `progress.finish(details=...)`
  H2D GB/chunk receipt; child timers `zeta_fit.mubatch.{host_stage0,planes,zstore_write}`.
- **Three Automatic Tiers (zero user switches):**
  1. **Tier 1 (`resident`):** Full `ψ(G)` stays on GPU HBM (`make_route_g_kernel`,
     0 B PCIe H2D; `97.3%` GPU busy, `96.8%` `ZStore` D2H overlap measured on A100).
  2. **Tier 2 (`host`):** Full `ψ(G)` in host RAM; **`RouteGHostPipeline`**
     streams double-buffered `128 MiB` band chunks (`put_local_device_shards`
     backed by `MADV_HUGEPAGE` ring buffers) from a **persistent 1-thread
     producer executor** (`_get_executor`, reused across μ-batches and torn down
     cleanly on `close()`/`__exit__` or immediately on exception) into a single
     static-shape compiled step kernel (`_route_g_stage0_step_kernel`, traced
     `int32` `[off, hi)` mask → **0 extra compiles**). Wave 27F's Tier-2
     `b_host_staged=True` fix + `0.70 * avail` batch widening (`n_batch > 16`)
     cuts 80 Ry Route-G PCIe H2D traffic from **`19.75 TB → 2.31 TB`**.
  3. **Tier 3 (`host_passes` on GPU / `device_passes` on CPU):** Right-band
     slabs streamed in `n_r_passes` passes through the same `RouteGHostPipeline`
     (also auto-promoted from Tier-2 when `vq_will_1q` holds or keeping `B` on
     HBM would move more H2D / batches than Tier-3), reserving
     `max(psi_slab, b_host_bytes)` before placing `ZStore` in host RAM vs disk.

```text
Time (Tier 2/3 RouteGHostPipeline, per mu-batch) ───────────────────────────►
[3 PCIe H2D    ] |H2D bc0 (128MB)|H2D bc1 (128MB)|H2D bc2 (128MB)|
[2 GPU Compute ]                 |GEMM+kconv bc0 |GEMM+kconv bc1 |GEMM bc2|
[4 PCIe D2H    ]                                                          |Z_b -> ZStore|
[1 GPU HBM Live] [F] + [2x 128 MiB psi(G) staging buffers] + [mu-batch planes & Z_b]
                 ▲ explicit bc_{i-1}.delete() as soon as step i enqueues
```

### Stage 1D — `<ζ|V_q|ζ>` 1-q Face Finalize, Bounded Coulomb Validation & Deferred Restart Close {#stage-1d}

- **Owners:** `src/isdf/zeta_mubatch.py:2550` (`precompile_contract_v_ahead`),
  `src/isdf/zeta_mubatch.py:2787` (`_contract_v_face_1q_host`, `flush_before_h2d` at `:2898`,
  `block_until_ready((V_q, S_q))` at `:2959`),
  `src/gw/gflat_memory_model.py:546` (`will_1q_v` 1-q `g_tile` formula),
  `src/gw/gw_init.py:2912,2939,4733,4786` (`_parent_finite_stats_program`,
  `_canonical_coulomb_stats`, `_make_restart_session_closer`,
  `prepare_isdf_and_wavefunctions`),
  `src/gw/gw_jax.py:737,746,852,2278` (`_close_isdf_restart_sessions`,
  `_managed_restart_sessions`, `_prepare_oneshot_response`,
  `_prepare_oneshot_host_staging`).
- **Observability:** Enhanced `q-G-tile` `LoopProgress` (`note="q k/Q, G-tile t/T"`)
  with `finish(details=...)`; child timers `v_q.1q_{b_stage,zstore_read,gemm,zeta_write,v_d2h,v_restore}`,
  `coulomb.validate`, and (on restart) `restart_load.{read_h5,charge_carrier,current_carrier}`.
- **Exact `_contract_v_face_1q_host` Overlap (`zeta_mubatch.py:2910-2986`):**
  - Inside each `q`, `ZStore` reads `st.read_tile(t+1, q_idx=q)` overlap `e_step_1q`
    across G-tiles `t = 0..n_Gt-1`.
  - After the G-tile loop, `jax.block_until_ready((V_q, S_q))` (`:2959`) runs
    **before** `B_q.delete()`, `v_writer.submit(V_host, q, V_q, ...)`, and
    `B_next = slice_host_spill(B_host, q+1, q+2)` — so `B_{q+1}` H2D does **not**
    overlap `G-tiles q`.
  - When **`1*M < 512 MiB`** (`flush_before_h2d=False`): `V_q` async D2H overlaps
    `B_{q+1}` H2D + `tile 0` ZStore read, and `v_writer.flush()` runs at `:2929`
    **before** `G-tiles q+1` allocates carry/peak HBM (`0 B` net peak rise).
  - When **`1*M >= 512 MiB`** (`flush_before_h2d=True`): `v_writer.flush()` runs
    at `:2977` **before** `B_{q+1}` H2D (preventing multi-GB concurrent D2H+H2D
    inside PJRT's pinned BFC pool).
- **Hardening & Wave 26 Deferred Restart Session Close:**
  - **1-q `g_tile` (`gflat_memory_model.py:546`):** Prices 1 `q` at a time (`4×–5×`
    wider tiles), bringing 1-q `V_q` within `+0.7 s` of Resident (`11.50 s` vs
    `10.75 s` at `89.9%` GPU busy on `4×4`, and `1 min 56 s` on `8×8`).
  - **Wave 27D–27F Zero-Restore `return_host_spill=True`, `write_1q_face_sharded` & Symmetric `restart=true` Reload:**
    Under tight/host-staged budgets, `ZetaG._contract_v_face_1q_host(..., return_host_spill=True)`
    keeps `V_q` in `QHostSpill`, `file_io.restart_bundle.write_1q_face_sharded`
    (used by `open_restart_bundle_v3_session`) streams 1-$q$ `V_q` slabs into
    `SlabIO` in **`<= 256 MiB` pinned `"as-is"` Lustre writes** (alongside
    band-chunked `write_psi_parent_sharded`), and `restart=true` symmetrically
    reloads `V_q` 1 $q$ at a time into `QHostSpill` via
    `read_restart_state_from_h5(..., return_v_host_spill=True)` — closing the
    `V_q` restore / Coulomb-check `Q*M` cliff (`77.8 → ~35–42 GB` at `86.9k, P=16`)
    on both fresh and restart paths.
  - **Bounded Coulomb Validation (`gw_init.py:2939`):** Lazy `("parents", _price_parents)`
    route with lockstep `agreed_chunks` checks irreducible parents finite + `q=0`
    trace/Hermiticity using standard `jax.lax.psum`/`pmax` (zero `ordered_psum`),
    dropping ISDF peak **`7.95 → 5.55 GB`** on `4×4` (`7.41 → 5.02 GB` on restart)
    and **`30.79 → 20.60 GB`** on `8×8`. **Never taken under `LORRAX_SANITY=strict`.**
  - **Wave 26 Deferred `_AsyncRestartWriteSession.close()` (`gw_init.py:4733,4786`,
    `gw_jax.py:737,746,852,2278`):** When `mu_basis.is_identity` (so `_coulomb_on_wedge`
    neither donates nor mutates canonical `V_qmunu`/`psi_nmu`), one-shot runs keep
    the background `SlabIO` restart write session open past `prepare_isdf_and_wavefunctions`:
    - **Host-staged runs (`_prepare_oneshot_host_staging`):** background HDF5
      writes overlap **early `Σ_x`**, then drain via `_close_isdf_restart_sessions(isdf)`
      strictly **before** `_probe_disk_v` or releasing/spilling `V_q` (`gw_jax.py:2333,2383`,
      still freeing `V_q` before `gw.head_dft`, dropping head-wing peak `6.05 → 3.51 GB`).
    - **Resident runs (`_prepare_oneshot_response`):** background HDF5 writes
      overlap `minimax_quadrature` + `gw.head_dft`, then drain immediately after.
    - **Non-identity `mu_basis`:** still closes immediately before `_coulomb_on_wedge`
      so canonical `V_qmunu` has no background reader before packing/consumption.
    - `_make_restart_session_closer` captures only plain shape tuples (zero array
      retention), emits `emit_file_written` reliably on both immediate and deferred
      close, and `_managed_restart_sessions(isdf)` guarantees exception-safe cleanup.
    - *Empirical 16-GPU `nsys` note (§5.4):* overlapping background Lustre writes
      against CPU-heavy `minimax_quadrature` slowed quadrature `10.6×`
      (`3.8 → 40.21 s`) for only `~2 s` net wall savings; keep deferred close
      strictly scoped to its current boundary and do **not** expand it to other
      stages.

```text
Time (_contract_v_face_1q_host, 1*M < 512 MiB) ─────────────────────────────►
[3 PCIe H2D    ] |B_0|               |B_1+t0|               |B_2+t0|
[2 GPU Compute ]     |==G-tiles q0==|sync   |==G-tiles q1==|sync   |==G-tiles q2==|val|Sigma_x|
[4 PCIe D2H    ]                    |D2H V_0|              |D2H V_1|              |V_2|
                                     ▲ flush BEFORE G-tiles q+1 (and BEFORE B_{q+1} H2D if >=512 MiB!)
[6 HDF5 SlabIO ]                                                             |==async restart V_q/psi_mu==|close|
                                                                              ▲ W26 (identity mu_basis): overlaps Sigma_x (staged) or quad+head_dft (resident)
[5 Host RAM    ] [B_0..Q-1] -> free B_0, store V_0 -> free B_1, store V_1 ... [drop V (disk_v) or spill V_host]
[1 GPU HBM Live] [F] + [B_q (1M) + V_q (1M) + g_tile] -> [B_{q+1} (1M) + V_q inflight (1M) if <512 MiB]
```

### Stage 2A — `χ₀(0)`, 1-q `W.lr_channels`, 1-q Static Dyson `W(0)` & Direct `SlabIO` Streaming {#stage-2a}

- **Owners:** `src/gw/screening.py:156,330` (`screening_host_staging_plan` / `_for_run` —
  strictly `resident` T0 vs `host_staged` T2), `src/gw/screening.py:1443,1534,1735`
  (`_resolve_direct_w0_spec`, `_compute_static_w_host_staged`, `_on_static_q`),
  `src/gw/lr_channels.py:374,505,652,682,742` (stationary-`C` skinny `shard_map`
  `_lr_programs`, 1-q `begin`/`fchiw_slice`/`finish_from_fchiw`/`finish`),
  `src/gw/w_isdf.py:1983,1986,2035,2292,2795` (`_PINNED_BURST_FLUSH_BYTES`,
  `_run_1q_host_staged_dyson`, `flush_before_h2d`, `_post_dyson_chunk_room`, `solve_w`),
  `src/file_io/restart_bundle.py:2319` (`read_1q_face_sharded`, `strip_bytes = 256 MiB`),
  `src/gw/gw_output.py:494,732,1009` (`DirectW0SlabWriter`, `_stream_write_w0_slab`, `persist_w0_and_head`).
- **Observability:** Sequential non-nesting `LoopProgress` cards for
  `long-range W0 channels (F*chi0)`, `static Dyson W(0)` (tagged `1-q host-staged`,
  `1-q disk-V`, `1-q direct W0`, or `1-q disk-V + direct W0`), and fallback
  `writing W0_qmunu (1-q host stream)`; child timers `chi.spill_to_host`,
  `lr_channels.1q_{h2d,contract}`, `dyson.1q_{h2d,solve,d2h}`,
  `persist_w0.write_slab_{q,sync}`.
- **Exact `_run_1q_host_staged_dyson` Overlap (`w_isdf.py:2035-2135`):**
  - `V_q, chi_q` H2D runs at the top of iteration `q` (there is **no** `V_{q+1}, chi_{q+1}`
    prefetch overlapped with `LU Dyson q`).
  - **Standard `AsyncQHostWriter` path (`disk_backed_w0=False`):**
    - When `1*M < 512 MiB` and `disk_v is None` (`flush_before_h2d=False`): `W0_{q-1}`
      async D2H overlaps `V_q, chi_q` H2D, and `writer.flush()` drains at `:2083`
      **before** `LU Dyson q` (`0 B` net GPU peak rise; `W0_{q-1}` D2H does **not**
      overlap `LU Dyson q`).
    - When `1*M >= 512 MiB` or `disk_v` is active (`flush_before_h2d=True`):
      `writer.flush()` drains at `:2060` **before** `V_q, chi_q` H2D.
  - **Wave 25/26 `disk_backed_v` (`screening.py:271,2079`, `restart_bundle.py:2319`):**
    When `2*QM > host_budget` and `V_qmunu` is persisted on disk, releases `V_q`
    host spill (`0 B` live in RAM) and streams 1-q `V_qmunu` straight to
    `P(None,'x','y')` via `read_1q_face_sharded` (`strip_bytes = 256 MiB`, Wave 26,
    strictly `<= _H2D_CHUNK_BYTES`).
  - **Wave 26 `disk_backed_w0` + `DirectW0SlabWriter` (`gw_output.py:494`, `screening.py:1443,1822`):**
    Streams 1-q `W0_q` straight from GPU into `SlabIO` (**`0 B` `W0_host`**
    allocated in RAM, zero D2H/H2D round-trip, bypassing `_stream_write_w0_slab`).
    - **`overlap_dyson=True`** when `disk_v is None` and HBM fits
      `dyson_t2 + 16 * max(n_packed^2, n_can^2) / P <= budget`: `writer.flush()`
      before `solve_1q_fn(q)` is a no-op, so `W0_{q-1}`'s background `SlabIO`
      write **overlaps `LU Dyson q`**, draining strictly inside `submit(q)`
      before unpacking/submitting `W0_q` (zero use-after-free).
    - **`overlap_dyson=False`** when `disk_v` is active or HBM is tight: drains
      `W0_{q-1}` before iteration `q` (`0 B` extra HBM). *Empirical 16-GPU `nsys`
      note (§5.4):* when `flush_before_h2d=True`, `DirectW0SlabWriter` executes
      synchronously (`41.70 s` billed inside `W.exec` on Run B, `~8.34 s/q`);
      this is **intentionally NOT background-threaded with Dyson/NCCL** to avoid
      MPI/Slingshot thread-safety deadlocks.
    - **Shared single `SlabIO` handle:** when `disk_backed_v + disk_backed_w0`
      co-activate on the same `tensors_filename`, static Dyson opens **one**
      shared `SlabIO(mode="a")` handle (and probe Dyson opens one shared
      `SlabIO(mode="r")` handle).
    - **Atomic `W0_ready=False` guard (`gw_output.py:595`):** `DirectW0SlabWriter.__enter__`
      creates/stamps `W0_qmunu` with `W0_ready=False`; only `persist_w0_and_head`
      flips `W0_ready=True` atomically with `vhead`/`whead`/`q_irr` tables.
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

```text
Time (Stage 2A, Wave 27C/D 2D (mu_b, nu_c) Sub-Tile "axis" chi0 -> QHostSpill) ►
[  GPU NCCL    ] |col_gather c0 ('x' 1.0x)| |row_gather b0 ('y')| |row_gather b1 ('y')| ... |col_gather c1 ('x')| ...
[2 GPU Compute ]                          |== chi0(c0,b0) ==|     |== chi0(c0,b1) ==| ...
[4 PCIe D2H    ]                                            |write_q_host_subtile <=512MB|  |write <=512MB| ...
[5 Host RAM    ] [preallocate=True QHostSpill chi0_host receives live [rlo:rhi, clo:chi] strips — 0 monolithic GPU acc0!]
[1 GPU HBM Live] [F] + [psi_sub(S_mu, S_nu)] + [acc_sub = Q*M/(N_mu*N_nu)] + [row_pass(R(S_nu)) <= 1 GiB]

Time (Stage 2A, AsyncQHostWriter: disk_w0=False, 1*M < 512 MiB, disk_v=None) ─►
[3 PCIe H2D    ] |chi0(LR)| |V_0,chi_0|            |V_1,chi_1|            |V_2,chi_2|
[2 GPU Compute ] |1q F*chi|           |LU q0+cov|  |         |LU q1+cov|  |         |LU q2|LR fin|
[4 PCIe D2H    ] |from host|                    |W0_0 D2H|             |W0_1 D2H|         |W0_2  |
                                                ▲ flush BEFORE LU q+1 (and BEFORE H2D if >=512 MiB or disk_v!)
[5 Host RAM    ] [V_host + chi0_host -> release chi0_q, store W0_q (<= 2*QM)]
[1 GPU HBM Live] [F] + [V_q, chi_q, A, W0_q <= 4*M] + [cusolverMp ws + ctx]

Time (Stage 2A, Wave 26 DirectW0SlabWriter: disk_w0=True, overlap_dyson=True) ►
[3 PCIe H2D    ] |chi0(LR)| |V_0,chi_0|            |V_1,chi_1|            |V_2,chi_2|
[2 GPU Compute ] |1q F*chi|           |LU q0+cov|            |LU q1+cov|            |LU q2+cov|LR fin|
[6 HDF5 SlabIO ]                                |==W0_0 SlabIO write==|sync|==W0_1 SlabIO==|sync|W0_2|
                                                 ▲ 0 B W0_host! Overlaps LU q+1 when disk_v=None & HBM fits;
                                                   if disk_v=True (shared mode="a" handle) or tight HBM -> drains BEFORE q+1
```

### Stage 2B — Probe `χ₀(iω_p)`, Fused 1-q Dyson + GN/HL-PPM & Sparse CPU Tail {#stage-2b}

- **Owners:** `src/gw/screening.py:1989` (`compute_screening_host_staged`),
  `src/gw/screening.py:2434` (`_on_probe_q`), `src/gw/gw_jax.py:1167,1218`
  (`_persist_screening`, popping `_gamma_rows`),
  `src/gw/minimax_screening.py:1305,1374` (`_gn_ppm_fit_1q_from_w`,
  `finalize_host_staged_gn_ppm_fit`).
- **Observability:** `log_stage_row("screening route", ...)` + 1-q
  `LoopProgress` (`probe Dyson + GN-PPM fit (1-q host-staged)`); child timers
  `gn_ppm.fit.{1q_kernel,1q_d2h,tail_mask,tail_cpu_apply,b_odd_cpu}` (nested
  safely under `gn_ppm.fit`, zero double-counting); `record_host_hold("screening.host_staged", ...)`
  updated after `disk_v` and `disk_w0_active` actually resolve.
- **Wave 24J / 25 / 26 Hardening:**
  - When `disk_backed_v` (or HL-PPM IBZ→full unfold) is active, `_run_1q_host_staged_dyson`
    sets `pass_v_to_callback=True` (`screening.py:2591`) so `V_q` is read from
    disk (`read_1q_face_sharded`, `256 MiB` strips) **once** per `q` and handed
    directly to `_on_probe_q` for `W - V` (never re-read). When both `disk_v`
    and `disk_w0` are active on the same file, probe Dyson shares one
    `SlabIO(mode="r")` handle.
  - `W0_q.delete()` immediately after `_gn_ppm_fit_1q_from_w`; `V_host[q]` and
    `W0_host[q]` released progressively via `release_q_slice` (when resident).
  - `_persist_screening` (`gw_jax.py:1218`) pops `W_by_role.pop("_gamma_rows")`
    once persisted, freeing **`4.07 GB/rank`** on `8×8` (`1.02 GB/rank` on
    `4×4`) before Stage 3!
  - **Wave 27F Host-Direct Radix Bit-Bisection Tail Coarsening (`0 B` GPU HBM) & In-Place Threaded `b_odd_cpu` (`minimax_screening.py:1555,1951`):**
    `finalize_host_staged_gn_ppm_fit` computes exact IEEE-754 float64 tail
    boundaries directly on host `QHostSpill` buffers via radix bit-bisection
    (`_host_radix_tail_boundaries`) + 1-$q$ orbit-interior checks
    (`_orbit_interior_1q_host_or_stream`), rescales the `<= 0.4%` extreme-tail
    entries in-place on CPU NumPy (**`0 B` GPU HBM**, `0 B` monolithic restore,
    bit-identical vs GPU `_coarsen_gn_ppm_tail_mask_impl`), and for broken-TRS
    runs computes `B_odd` in place inside `a_odd_host` via threaded `<= 16 MiB`
    row chunks (`_inplace_b_odd_cpu_host`, `0 B` extra full-tile RAM). Host-RAM
    accounting (`_screening_host_bytes`) includes `+2·M` for retained
    `W0_gamma + W_probe_gamma` rows plus `release_v`/`release_w0` flags, and
    `_submit_probe_1q_pole_writes` counts `anti_q` in `_probe_1q_d2h_overlap_allowed`
    when `ordered=True`.

```text
Time (Stage 2B, Fused 1-q Probe Dyson + GN-PPM Fit) ────────────────────────►
[6 HDF5 / H2D  ] |V_q,chi_q|              |W0_q (+V_q if !pass_v)|              |V_{q+1},chi_{q+1}|
[2 GPU Compute ]           |LU Dyson q|cov|                      |fit_1q(Om,B,v)|                  |LU q+1|
[4 PCIe D2H    ]                                                                |D2H (Om,B,v)_q|
                                                                                ▲ flush BEFORE H2D if >=512 MiB or disk_v, else BEFORE LU q+1
[5 Host RAM    ] [release V_q, W0_q -> store Om_q, B_q, v_q] [CPU sparse tail] [pop _gamma_rows]
[1 GPU HBM Live] [F] + [<= 4*M Dyson (+1*M if pass_v_to_callback)] -> [<= 3*M fit_1q] -> [0*M after flush]
```

### Stage 2C — Tangential Screening (`response_bank.py`) {#stage-2c}

- **Owners:** `src/gw/response_bank.py:2789,2927,4769,4783` (CPU `memory.room // 2`
  bank cap, `compute_moment_bank` with `LoopProgress`, `produce_sample_bank`).
- **Mechanism:** Already fuses `(W_c, dW_c/ds)` pair Dyson solves per `q_batch`
  (`qwidth >= 1`) and streams bank payloads to host or rank-local `StreamedBank`
  files. One remaining optional optimization (`roots = V^{1/2}` on `QHostSpill`)
  is tracked in [§6](#known-seams).

### Stage 3 — `Σ_c(ω)`, `Σ_x` & `sigma.invalid_static`: Zero-PCIe CPU Prep & 2D `(μ_b, ν_c)` Sub-Tile `"axis"` {#stage-3}

- **Owners:** `src/gw/ppm_sigma.py:1687,1724,1858,2137` (`_PPM_CPU_CHUNK_BYTES = 16 MiB`,
  `_count_invalid_qhost_spills`, `_mask_live_poles_qhost_spills`,
  `compute_sigma_c_ppm_omega_grid`),
  `src/gw/ppm_accumulators.py:174,206,219` (`WINDOW_OVERLAP`,
  `window_overlap_options` — CUDA-only, `None` on ROCm/CPU — `WINDOW_PAIRING`),
  `src/gw/mpa/sigma.py:2965,3000,3605,4270,4566` (`_spill_pole_4d_to_host_slabs`,
  `_q_host_spill_row_slab`, `slab`-outer/`tau`-inner loop, `MemoryPoleSource`,
  `summarize_host_staged`).
- **Observability:** `log_stage_row("pole staging", ...)`, `K`-slab note
  on `tau_sweep` `LoopProgress` (`slab k/K, node i/N`), 1-q `LoopProgress` for
  invalid-mode static `W` when `n_invalid > 0`; child timers `sigma.invalid_static`,
  `sigma.mask_live_poles`, `sigma.census`, `tau.pole_slab_h2d`, and `tau.pole_slab_spill`
  (the `tau.*` pair surfaces automatically in verbose `timing.sigma_tau`!).
- **Wave 24J, 24M, 24N & 26 Hardening (Eliminated the `8×8` Host OOM, `30.5 GB` PCIe, & CPU/Face Stalls):**
  1. **Threaded/Chunked Zero-PCIe CPU Pole Prep (`ppm_sigma.py:1724,1858`, `sigma.py:4270-4730`, W24J + W24N + W26):**
     Invalid-mode counting (`_count_invalid_qhost_spills`), live-pole masking
     (`sigma.mask_live_poles` → `_mask_live_poles_qhost_spills`), `MemoryPoleSource`
     validation, and `sigma.census` (`summarize_host_staged`) all execute directly
     on CPU NumPy (**`0 B` GPU D2H/H2D**, eliminating `7.64 GB` PCIe on `4×4`
     and `30.5 GB` on `8×8`).
     - Wave 24N replaced 1-thread `np.abs(complex128)` (`hypot()`) + 18-pass
       selector scans with contiguous `view(float)` `isfinite`, `(re!=0)|(im!=0)`
       live masks, single `(a_lo, a_hi)` selector interval short-circuits, and
       affinity-bounded `ThreadPoolExecutor` (`<= 8` threads), cutting `Sigma_c`
       setup (`head, at-DFT & I/O`) from **`11.11 s → 4.62 s` (`−6.49 s`,
       measured in `62984595`)** on `4×4` and `56 s → ~1.5 s` projected on `8×8`.
     - Wave 26 extended threaded `16 MiB` row-chunk execution to both
       `_count_invalid_qhost_spills` and `_mask_live_poles_qhost_spills` with a
       **zero-copy fast path on clean read-only PJRT host shards** (avoiding
       full-shard copies when padded/dead entries are already zero; selectively
       copying only dirty shards).
  2. **Fixed `om_q` `+0.254 GB` leak (`ppm_sigma.py:1283,2343,2393`):** Recovers
     `"axis"` layout on `4×4` (`65.16 → 38.82 s`, `95.3%` GPU busy!).
  3. **Optimal `slab`-outer / `tau`-inner Single-Pass `K`-Slab H2D (`sigma.py:3000,3605` → `collectives.py:1509`):**
     The `K`-slab loop runs **`slab` outer / `tau`-windows inner**, so each row
     slab `[s0:s1)` is transferred over PCIe **exactly once** via
     `stream_q_host_row_slab_4d` in `<= 512 MiB` strips (`0 B` `np.concatenate`
     host spike, `<= 512 MiB` PJRT pinned pool; `consume=True` on the last slab
     or when `K=1` frees `Omega`/`B` host slots before `tau_sweep` XLA compile!).
  4. **Face-Layout Active-Panel Prefetch + Outer CUDA LHS + CUDA-Only `WINDOW_OVERLAP` (W24M + W26):**
     When tight budgets drop `chi0` or `Sigma_c` from `"axis"` (`O(sqrt(P))`) to
     `"face"` (`O(1)`), `distrib_la._panel_matmul` (`active=True`) compacts live
     panels via `vmap(interval)` into an unconditional double-buffered
     `lax.while_loop` (`gather(j_next)` overlapped with `product(j)` behind an
     R82 `optimization_barrier`), and outer `cuda_lhs_jit` restores XLA's
     LatencyHidingScheduler across all face kernels (`w_isdf.py`,
     `response_bank.py`, `ppm_tau_kernel.py`, `ppm_accumulators.py`,
     `cohsex_sigma.py`, `isdf/core.py`, `common/contract_bands.py`,
     `lr_channels.py`; ROCm/CPU/`1×1` safely no-op). In Wave 26,
     `window_overlap_options(mesh)` (`ppm_accumulators.py:206`) strictly gates
     `WINDOW_OVERLAP` (`xla_gpu_enable_latency_hiding_scheduler`) and
     `DeviceOmegaAccumulator._gpu` to **CUDA only** (`None` / `False` on ROCm
     and CPU, preventing RCCL cross-communicator hangs on Frontier). Live
     Perlmutter CUPTI proves **`65.2%` NCCL overlap** in `"face"` `chi.exec`
     (`10.48 → 8.43 s`, `-19.6%`) and **`41.7%` NCCL overlap** in `"face"`
     `sigma.tau_sweep` (`64.68 → 57.04 s`, `-11.8%`, `95.7%` GPU busy)!
  5. **Wave 27C/D Hybrid 2D `(μ_b, ν_c)` Sub-Tile `"axis"` Engine (`SubTile2DGrid` / `select_subtile_2d_grid` in `src/gw/subtile_stream.py` + `greens_function_kernel.py` + `ppm_tau_kernel.py` + `ppm_accumulators.py` + `mpa/sigma.py` + `cohsex_sigma.py` + `ppm_sigma.py` + `w_isdf.py`):**
     On `16×A100` (`MoS₂ 8×8` Run B), dropping from `"axis"` to `"face"` layout
     caused a **`6.2–6.8×` AllGather slowdown** (`Sigma_c` `158.85 s → 980.06 s`,
     `chi0` `9.45 s → 64.59 s`), while `1×1` `"axis"` scales as `O(sqrt(P))` in
     HBM and fails at `80 Ry` (`73k–86.9k μ, 20k b`) and `P = 64..256`. Wave 27C/D
     eliminates BOTH failure modes with zero user knobs and zero C++ FFI changes
     (also closing `Σ_x` and `sigma.invalid_static` in Wave 27D):
     - **`conj_b=True` Zero-Spike Placement (`1.00×` peak):** `lorrax_active_gemm_device(..., conj_b=True)`
       conjugates `B` in registers on load (CUDA DMMA & ROCm MFMA), antiunitary `Gt`
       uses `conj(A diag(conj w) conj(B))`, and local transpose/merge runs on the
       `1/p` face shard **before** `all_gather` (eliminating the `+psi_1` spike:
       `-29.2 GB` on `80 Ry`, `-4.57 GB` on `50 Ry`).
     - **Col-Outer `ν_c` / Row-Inner `μ_b` 2D Orbit-Aligned Sub-Tiles (`N_nu <= N_mu`):**
       When `1×1` `"axis"` does not fit, the single grid owner
       `select_subtile_2d_grid` automatically selects `(N_mu, N_nu)` with
       `1 <= N_nu <= N_mu` minimizing `(N_mu * N_nu, N_nu, N_mu)` along
       intersection orbit cuts (`lsrc` & `rsrc`, masking dead entries to `-1`
       via `window_load_2d` and dead `proj_right` columns to `0.0`). Outer `c`
       gathers `S_nu` columns once (`1.00×` inter-node `'x'` traffic total —
       `~12,500×` wire reduction vs `"face"` on 80 Ry `P=16`); inner `b`
       gathers `S_mu` rows over node-local NVLink `'y'`, streams
       `(Omega_bc, B_bc, B_odd_bc)` (or `V_bc` / `W_bc` in `Σ_x` /
       `sigma.invalid_static`) via `stream_q_host_subtile_4d` in `<= 512 MiB`
       strips (`consume=True` strictly on the final `(c, b)` tile), shares
       **1 compiled XLA executable** (`0%` wasted FLOPs), hoists per-window
       metadata once outside `(c, b)`, and amortizes
       `DeviceOmegaAccumulator.finish()` across all `(c, b)` slabs into
       `<= 2` `ordered_psum_scatter` collectives when
       `2 * local_acc_bytes <= 512 MiB`.
     - **Direct 2D Sub-Tile `chi0` → `QHostSpill`:** Under T2 host-staged screening
       (`return_host_spill=True`), `chi0` shrinks both `psi` banks and `acc_sub`
       by `1/(N_mu * N_nu)` (`26.8 GB → 1.67 GB` at `4×4` on `80 Ry 73k`) and
       streams live `[rlo:rhi, clo:chi]` directly into `allocate_q_host_spill(..., preallocate=True)`
       writable `QHostSpill` via `write_q_host_subtile` (`<= 512 MiB` strips,
       zero monolithic GPU `acc0`).
     - **Clean Fallback & Terse Receipts:** Falls back to `"face"` (SUMMA) only if
       indivisible orbits (`col_cuts == ()` / `row_cuts == ()`) or CPU prevent
       any `(N_mu, N_nu)` fit, and always prints a terse `layout` row in
       `gwjax.out` (`axis (4x2 sub-tiles, S=4563x9125, R=202)` or
       `face (SUMMA, ...)`).

```text
Time (Stage 3, Wave 27C/D Zero-PCIe CPU Prep + 2D (mu_b, nu_c) Col-Outer/Row-Inner "axis") ►
[5 Host RAM    ] [8-thr 16MiB-chunk count+mask(RO)+census (0B GPU)]               [consume=True ONLY on final (c,b)!]
[  GPU NCCL    ]   |col_gather c0 ('x' 1.0x)| |row b0 ('y')|         |row b1 ('y')|         ... |amortized finish (<=2)|
[3 PCIe H2D    ]                              |<=512MB (c0,b0) strips|<=512MB (c0,b1) strips| ...
[2 GPU Compute ]                                            |== all tau windows (c0,b0), conj_b=True ==|== (c0,b1) ==|
[1 GPU HBM Live] [F] + [psi_sub(S_mu,S_nu) + proj_sub] + [1.5*Q*M/(N_mu*N_nu)] + [row_pass(R(S_nu))]  (strict O(1)!)
                 ▲ 1 compiled XLA executable, 1.00x inter-node 'x' volume (~12,500x vs "face"), <=2 finish collectives;
                   falls back to "face" SUMMA (K-slab + 42-65% active-panel overlap) ONLY on indivisible orbits or CPU
```

---

## 4. Master Sync, Flush, Barrier & Pinned-Pool Contract Table {#sync-contracts}

Every blocking synchronization, collective metadata gather, or pinned-pool flush
in the offloading pipeline exists for **one specific correctness, liveness, or
HBM/host-RAM ceiling contract**. Do not remove or reorder any row without proving
the invariant holds across the supported `P = 1..256` square meshes (including `P = 4` and `P = 16`):

| Stage / Site (`file:line`) | Sync / Barrier Mechanism | Collective? | Mandatory Contract (What Breaks If Removed/Moved) |
|---|---|---|---|
| `restore_q_host_spill_streaming`, `stream_q_host_row_slab_4d`, `stream_q_host_subtile_4d`, `write_q_host_subtile` (`collectives.py:1352,1470,1596,1712,1848`) | `jax.block_until_ready` + explicit `strip.delete()` per `<= 512 MiB` strip; `allocate_q_host_spill(..., preallocate=True)` for writable sub-tile slots; `consume=True` ONLY on final `(c, b)` tile | Local | **Critical Host-RAM & Correctness Cap:** keeps PJRT's permanent `host_memory_allocator_` pinned BFC pool at `<= 512 MiB` (preventing `21.5–38 GB/rank` Linux OOM), avoids mutating read-only PJRT views, and prevents premature release of `q_shards` before later `(c, b)` tiles read them. |
| Cross-slab amortized `DeviceOmegaAccumulator.finish()` (`ppm_accumulators.py:732,766,779`, `mpa/sigma.py:4116,4195`) | `begin_slab_accumulation()` only when `2 * local_acc_bytes <= 512 MiB`; `finish_slab_accumulation()` once after final `(c, b)` tile; `abort_slab_accumulation()` on exception | Yes (at final finish only) | Reduces `N_mu * N_nu * n_windows` per-window reductions to `<= 2` `ordered_psum_scatter` collectives while capping extra HBM at `<= 512 MiB` and releasing partials cleanly with zero collectives on error. |
| R82 + `HloEvaluator` `cuda_lhs_jit` barriers (`subtile_stream.py:344,368`, `isdf/core.py:670-725`, `w_isdf.py:801,2220`) | Barrier the outer constant schedule table (`_window_table`) before `lax.scan`; NEVER wrap integer scan indices in `optimization_barrier`; keep one R82 barrier on sliced operands / loop carry | Local | Prevents XLA GPU `HloEvaluator UNIMPLEMENTED` crashes under `cuda_lhs_jit` (JAX 0.12 small-loop specialization) while preserving R82 ordering against counter-indexed rematerialization. |
| `load_parent_psi_G` Tier-2 (`psi_G_store.py:1454,1529`) | `_drain_pending_host()` right after read `b+1`, **before** `_finish_priced` & FFT `b+1` | Local | Materializes `prev_g_chunk` async D2H and frees GPU buffer before any ragged tail-chunk memory admission or next FFT launch (bounds GPU live set to `<= 2` chunks). |
| `AsyncQHostWriter.submit(..., flush_prior=True)` (`collectives.py:937`) | `flush()` of step `q-1` before step `q` D2H | Local | Caps inflight D2H GPU HBM to `1*M` (prevents `Q*M` GPU accumulation). |
| `AsyncQHostWriter.__exit__` (`collectives.py:996`) | `flush()` on normal exit, `discard()` on error | Local | Ensures all `q_shards[q]` are materialized in NumPy before readers touch them, and frees GPU buffers on exception without hanging. |
| `PINNED_BURST_FLUSH_BYTES = 512 MiB` (`collectives.py:642`, `isdf/core.py:1512`, `zeta_mubatch.py:2898`, `w_isdf.py:1983,2035`) | Flush `q-1` D2H **before** `q` H2D if `1*M >= 512 MiB` (or `v_slice_fn is not None` in Dyson); else flush **before** compute (`G-tiles q+1` / `LU Dyson q+1`) | Local | Prevents multi-GB simultaneous D2H+H2D PJRT pinned bursts (`~7.3 GB` on 8×8) and guarantees `0 B` net GPU peak rise across `LU Dyson q` and `G-tiles q`. |
| `_contract_v_face_1q_host` (`zeta_mubatch.py:2959`) | `jax.block_until_ready((V_q, S_q))` after G-tile loop, before `B_q.delete()`, D2H submit, and `B_{q+1}` H2D | Local | Guarantees G-tile GEMM finishes reading `B_q` before `B_q.delete()` and before `V_q` unpack/D2H submit starts. |
| `_canonical_coulomb_stats` (`gw_init.py:2939`) | Lockstep `agreed_chunks` on `ModuleDoesNotFit`/`RESOURCE_EXHAUSTED` → `"parents"` | Yes (KV) | All ranks must agree on falling back to `"parents"` (never taken under `LORRAX_SANITY=strict`); prevents per-rank collective divergence. |
| Deferred restart session close (`gw_init.py:4733,4786`, `gw_jax.py:737,746,2333,2383`) | `_close_isdf_restart_sessions(isdf)` (MPI `SlabIO.close()`), wrapped in `_managed_restart_sessions(isdf)` | Yes (MPI) | Closes immediately before `_coulomb_on_wedge` for non-identity `mu_basis`; under identity `mu_basis`, drains strictly **before** `_probe_disk_v` or releasing/spilling `V_q` (staged) or after `gw.head_dft` (resident), preventing concurrent open HDF5 writers/readers or deleted-source UAF. |
| `DirectW0SlabWriter` (`gw_output.py:494,595`, `screening.py:1443,1822`) | Stamps `W0_ready=False` in `__enter__`; drains `io.sync_writes()` before deleting GPU slab in `submit()` / `discard()` / `__exit__`; `flush()` drains before `q+1` when `overlap_dyson=False` | Yes (MPI) | Prevents torn `W0_ready=True` on crash before `persist_w0_and_head`, eliminates GPU buffer UAF during background `SlabIO` writes, and shares one `SlabIO(mode="a")` handle when co-active with `disk_backed_v`. |
| `_post_dyson_chunk_room` (`w_isdf.py:2292`) | `agreed_chunk(avail_room)` + `all_gather_processes` (`q_hi`, `base`) | Yes (KV) | **Critical multi-rank liveness:** every rank must select identical `getrs` cap; divergence deadlocks cuSOLVERMp/NCCL. |
| `screening.py:1655,1863` `chi0_host` spill before `lr_channels.begin` | `try ... except BaseException: release_host_spill(chi0_host)` | Local | Ensures `chi0` GPU buffer is freed before 1-q `W.lr_channels` and host slots are freed on any exception. |
| `_persist_screening` (`gw_jax.py:1218`) | `W_by_role.pop("_gamma_rows", None)` | Local | Releases `2*M` (`4.07 GB/rank` on 8×8) before Stage 3 enters `Sigma_c`. |
| `hartree.py:645-650` | Unconditional `release_read_staging()` + `clear_retained_psi_G()` | Local | Prevents stale host `psi_G` staging buffers from lingering into Screening/Sigma. |
| `_on_probe_q` (`screening.py:2434`) | Single deferred `jax.device_get` **after** `q` loop + `probe_writer.flush()` before host read | Local | Replaces `4*Q` per-q stream drains with one boundary sync while guaranteeing all D2H slots exist before CPU finalize. |
| `window_overlap_options` (`ppm_accumulators.py:206`) | CUDA-only gate (`None` on ROCm/CPU) | Local | Prevents XLA `xla_gpu_enable_latency_hiding_scheduler` from triggering RCCL cross-communicator deadlocks on AMD/ROCm. |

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

### 5.4 Empirical 16-GPU Perlmutter `nsys` Validation (`b8d213f65`, Jobs `63011643` & `63026793`)

Full-run `nsys` CUPTI timelines on `16×A100-SXM4-80GB` (`MoS₂ 8×8`, `192` atoms,
`5,057` bands, `45,120` centroids, `3×3×1` $k$, `25 Ry`) comparing **Run A**
(Resident `66.0 GB` device / `54.7 GB` host, job `63011643`, GW `636.6 s`) and
**Run B** (Tight Staged `19.0 GB` device / `17.5 GB` host forcing `disk_v +
disk_w0`, job `63026793`, GW `1,668.4 s`, `eqp1` parity `5.73e-10 eV` vs Run A)
empirically validated every Wave 26 offload contract and surfaced four key hardware
rules:

| Mechanism / Stage | Evidence Tag | Measured 16-GPU Perlmutter Result (`b8d213f65`) | Architectural Takeaway |
|---|---|---|---|
| `ZStore` D2H/disk overlap (`Route-G`) | `nsys` CUPTI (Run A & B) | **`95.6%` overlap**, **`98.4%` GPU busy** over `87.4 s`; `RouteGHostPipeline` moved **`1,014.14 GB`** in `101` batches (`2.61 s` enqueue) | Tier-2/Route-G host offload is completely compute-bound — zero PCIe bottleneck. |
| `DirectW0SlabWriter` (`disk_v + disk_w0`) | `nsys` + `Stage Timer` (Run B) | `flush_before_h2d=True` ran synchronously (**`41.70 s`** billed in `W.exec`, `~8.34 s/q`), `0 B` `W0_host` RAM | **Intentionally NOT threaded with Dyson/NCCL:** preserves single-threaded MPI/Slingshot safety and avoids collective deadlocks. |
| `cudaFreeHost_v3020` in Tier-1 `load_parent_psi_G` | `nsys` CUDA API (Run A) | Implicit `cudaDeviceSynchronize()` waited on active `a2a_faces` kernels (`98%` active GPU time, not unpinning cost) | Freeing pinned staging buffers synchronizes the stream, capping chunk `b+1` read overlap behind chunk `b` `a2a_faces`. |
| Deferred `_AsyncRestartWriteSession.close()` | `Stage Timer` (Run A) | Background Lustre write contended with `minimax_quadrature` (`3.8 → 40.21 s`, `10.6×`), net wall savings only `~2 s` | Keep deferred close bounded to its existing Stage-1D site; do **not** expand to other stages. |
| Wave 26 threaded Stage-3 host-pole prep | `Stage Timer` (Run B) | **`< 14 s` total** (`_count_invalid` `0.14 s`, `_mask_live_poles` `0.31 s`, `summarize_host_staged` `4.45 s`, `finalize_host_staged_gn_ppm_fit` `5.36 s`, `K=2` `restore_q_host_spill_streaming` `3.69 s`) | Threaded `16 MiB`-chunk host prep completely eliminated the `56 s` single-thread CPU bottleneck. |
| `"axis"` vs `"face"` layout (`chi0`, `Sigma_c`) | `nsys` CUPTI (Run A vs B) | Dropping `"axis"` → `"face"` on `P=16` cost **`6.2–6.8×`** (`Sigma_c` `158.85 → 980.06 s`, `chi0` `9.45 → 64.59 s`, `62%` NCCL AllGather) | **Wave 27C/D 2D `(μ_b, ν_c)` Sub-Tile `"axis"` (`select_subtile_2d_grid`):** `conj_b=True` zero-spike placement + Col-Outer/Row-Inner `(N_mu, N_nu)` `"axis"` sub-tiling keeps strict `O(1)` HBM (`0%` wasted FLOPs, `1.00×` `'x'` traffic, `<= 2` amortized finish collectives, direct `chi0` `QHostSpill` streaming) across `50 Ry`, `80 Ry` (`P=16..256`), and Frontier `CrI₃`, falling back to `"face"` only on indivisible orbits. |

### 5.5 Wave 27D Live Perlmutter 4×A100-80GB Gate & `nsys` Validation (`90de9acae`, Jobs `63099803`, `63100208`, `63100472`) {#w27d-validation}

Live 1-node `4×A100-SXM4-80GB` Perlmutter runs (CUDA 13.0, JAX 0.12, bare-host venv)
on `MoS₂ 4×4` ZG (`n4_zg_rep`: `11,280` centroids, `1,264` bands, `304` protected,
`5` IBZ $q$, `head_correction=full`, `spectral_shell`, `WFN.h5` staged to `/tmp`)
compared **Leg A** (COLD caches, `memory_per_device_gb = 3.2`, forcing every Wave 27D
path simultaneously) against **Leg B** (WARM Resident reference, `63.43 GB` budget),
**Leg C1** (`3.2 GB` + 1-$q$ `QHostSpill` restart write), **Leg C2** (`100%` warm
rank-0 `nsys` CUPTI profile, `compile = 0.00 s`, `210` cached / `0` compiled), and
**Leg D1** (10-stage `tests.hsuite.chain` including bispinor `bisp_sc`, metal `na_sc`,
and `bse`):

| Mechanism / Stage | Evidence Tag | Measured 4×A100-80GB Result (`90de9acae`) | Architectural Takeaway |
|---|---|---|---|
| End-to-end tight (`3.2 GB`) vs resident (`63.4 GB`) | `Stage Timer` + `eqp1.dat` (Job `63099803`) | Device HBM peak **`31.00 → 3.64 GB` (`8.5×` cut, `-34%` vs W27C `5.55 GB`)**; host peak **`16.93 GB/rank`** (`< 20.75 GB` resident); cold GW `201.12 s` / warm `184.13 s` vs `136.94 s` resident; `eqp1` max parity **`1.610e-07 eV`** across `1,520` states (`0.000e+00 eV` DFT) | All three Wave 27D `Q·M` GPU cliffs (`C_q`, `V_q`, `Sigma_x`/`invalid_static`) and 2D sub-tile `"axis"` run cleanly in `<= 3.64 GB/rank` with `< 2e-7 eV` parity. |
| Startup (`setup` 3-line breakdown) | `Stage Timer` (Job `63099803`) | **COLD:** **`18.91 s`** (`runtime bring-up 16.60 s`, `pre-main & imports 0.85 s`, `input & deck setup 1.46 s`). **WARM:** **`13.34 s`** (`11.27 / 1.00 / 1.07 s`) | Cold startup stays strictly `< 20 s` even with empty node-local JAX/cubin/nvrtc caches. |
| `C_q` direct `QHostSpill` + 1-$q$ `eigh` | `nsys` CUPTI (Job `63100208`) | ISDF peak **`31.00 → 2.80 GB` (`11.1×` cut)**; `cct.host_stream` `3.49 s` (`0.10 s` copy); `cplus.1q_eigh` `17.45 s` (**`84.6%` GPU busy**, `9.08 s` compute, `5.57 s` NCCL, `0.12 s` copy) | Layout receipt `Tier-2 host-psi(G) · C_q host-stream · eigh 1-q host · V_q 1-q host`; eliminates the `Q·M` `C_q` GPU cliff. |
| 1-$q$ `V_q` (`return_host_spill=True`) + restart write | `nsys` CUPTI + Leg C1 (Job `63100208`) | `V_q` peak **`2.56 GB`**, `12.39 s` (`81.3%` busy; `v_q.1q_gemm` **`99.7%`**, `v_q.1q_zstore_read` **`96.0%`**, `v_q.1q_v_d2h` `0.98 s` / `0.15 s` copy); Leg C1 `open_restart_bundle_v3_session` wrote `isdf_tensors_11280.h5` (**`21.50 GB`** in **`0.3 s`**) at **`3.64 GB`** peak | Zero GPU re-assembly spike for `V_q` compute or HDF5 restart serialization. |
| 1-$q$ Host-Staged Dyson (`dyson.1q_solve`) | `nsys` CUPTI (Job `63100208`) | Screening peak **`24.51 → 3.64 GB` (`6.7×` cut)**; `dyson.1q_solve` (`n=10`) `18.08 s` (**`94.8%` GPU busy**, `7.99 s` compute, `8.63 s` cuSOLVERMp NCCL, `dyson.1q_h2d` `0.02 s`) | 1-$q$ streaming keeps cuSOLVERMp saturated with negligible H2D stall. |
| `chi0` 2D `(2×2)` sub-tile `"axis"` (`stage:chi.exec`) | `nsys` CUPTI (Job `63100208`) | Peak **`7.54 → 2.47 GB` (`3.1×` cut)**; `chi.exec` (`n=2`) `7.66 s` (`64.9%` GPU busy, `4.72 s` compute, **`0.04 s` NCCL (`0.6%`)**, `0.20 s` copy); direct `QHostSpill` write | `2×2` sub-tile `"axis"` (`S=2820×2820`, `R=705`) retains `~0%` NCCL overhead without falling back to `"face"`. |
| `Sigma_x` & `sigma.invalid_static` 2D sub-tile `"axis"` | `nsys` CUPTI (Job `63100208`) | `Sigma_x` peak **`4.78 → 1.92 GB`** (`sigma.exchange` `1.18 s`, `0.01 s` NCCL, `0.10 s` copy); `sigma.invalid_static` `2.24 s` (`0.15 s` NCCL, `0.16 s` copy) | Both static `QHostSpill` contractions stay strictly bounded below `2 GB` HBM. |
| `Sigma_c` 2D `(4×2)` sub-tile `"axis"` (`stage:sigma.tau_sweep`) | `nsys` CUPTI (Job `63100208`) | Peak **`7.16 → 3.17 GB` (`2.26×` cut)**; `40.01 s` warm (`40.68 s` cold) vs `38.39 s` resident (**`+4.2%`**); **`92.6%` GPU busy** (`89.6%` compute `35.84 s`, **`0.02 s` NCCL (`0.05%`)**, `1.18 s` copy; `tau.pole_slab_h2d` `1.17 s` / `0.16 s` copy, `tau.subtile_col_gather` `0.02 s`, `tau.subtile_row_gather` `0.01 s`) | Proves 2D `(4×2)` sub-tile `"axis"` (`S=1612×2820`, `R=806`) achieves near-resident speed (`+4.2%`) and `0.05%` NCCL instead of Wave 26 `"face"`'s `6.2×` slowdown. |
| Bispinor, Metal & BSE CUDA 13 JAX 0.12 gate | `tests.hsuite.chain` (Job `63100472`) | **10/10 stages PASS** (`358.0 s`, `problems: []`, `0` tracebacks): `bisp_sc` (`139.9 s`), `na_sc` (`53.1 s`), `bse` (`17.6 s`) | Confirms outer-schedule + inner-R82 `optimization_barrier` contract compiles and matches references under CUDA 13 JAX 0.12 `cuda_lhs_jit` with zero `HloEvaluator` crash. |

*Next large-scale target:* `16×A100-80GB` (`MoS₂ 8×8` 50 Ry & 80 Ry) full-run `nsys` + `LORRAX_MEMORY_TRACE` campaign comparing Wave 27D 2D sub-tile `"axis"` directly against Wave 26 Run B (`980.06 s` `Sigma_c` / `64.59 s` `chi0`).

---

## 6. Completed Simplifications, Remaining Seams & Architectural HBM Floor {#known-seams}

### Completed Simplifications & Overlap Hardening (Waves 24J–27G)

1. **Retired legacy synchronous `io_callback` path in `make_route_g_kernel(..., psi_source='host')` (`-95 LOC`, W24J):**
   All host-staged Route-G (Tier 2 & Tier 3) now runs exclusively through
   `RouteGHostPipeline` (double-buffered `128 MiB` async H2D + single static-shape
   compiled kernel).
2. **Collapsed middle Dyson Tier-1 into Tier-2 (`-255 LOC`, W24J) and unified `local`+`distributed` 1-q Dyson into `_run_1q_host_staged_dyson` (W24L):**
   Screening now has strictly **two** tracks — **Resident (T0)** and **1-q
   Host-Staged (T2)** — backed by one shared 1-q Dyson loop, preserving
   identical asymptotic FLOPs and collectives with strictly lower HBM.
3. **Unified `common/memory_plan.py` and `gw/stage_inventory.py` around `_evaluate_gw_stage_model` (`-431 LOC`, W24L) and added 4 `QHostSpill` lifecycle helpers:**
   Single formula source for both `MEMORY PLAN` printing and runtime admission;
   removed 11 redundant `agreed_chunk` double-collectives and cached `_processes_on_this_node()`.
4. **Eliminated `restart load` `7.41 GB` transient peak (`→ 5.02 GB`, `10.94 → 4.85 s`, W24J):**
   Solved automatically with zero restart-HDF5 complexity by the `"parents"` route
   in `_canonical_coulomb_stats`.
5. **Replaced `lr_channels` padded `distrib_la.matmul` with stationary-`C` skinny `shard_map` & simplified active `panel_matmul` to one `lax.while_loop` (W24N):**
   Deleted `channel_face` padding and nested `lax.cond(n_live > 1)` while
   eliminating `33,840–225,600` tiny NCCLs and keeping `42–65%` face-panel overlap.
6. **Hardened 80 Ry host-RAM & overlap pipeline (Waves 25–26):**
   - `slice_host_spill` auto-streams `> 512 MiB` slices; `read_1q_face_sharded`
     uses `256 MiB` strips for `disk_backed_v` (with `pass_v_to_callback=True`
     eliminating duplicate disk reads in probe Dyson).
   - `DirectW0SlabWriter` streams `disk_backed_w0` directly GPU → `SlabIO`
     (`0 B` `W0_host`, shared `SlabIO(mode="a")` with `disk_backed_v`, atomic
     `W0_ready=False` guard, optional `overlap_dyson=True`).
   - Tier-2 `load_parent_psi_G` overlaps `copy_to_host_async` + FFT with chunk
     `b+1` HDF5 read; identity-basis Stage-1 `_AsyncRestartWriteSession.close()`
     overlaps early `Σ_x` (staged) or `minimax_quadrature + gw.head_dft` (resident).
   - Threaded `16 MiB` row-chunk invalid-count & `sigma.mask_live_poles` with
     zero-copy read-only fast path, and CUDA-only `window_overlap_options`.
7. **Unified 2D `(μ_b, ν_c)` Sub-Tile `"axis"` & Closed the Final Three `Q·M` GPU Cliffs (Waves 27C–27D):**
   - Single grid owner `SubTile2DGrid` / `select_subtile_2d_grid` in
     `src/gw/subtile_stream.py` (`1 <= N_nu <= N_mu`, minimizing
     `(N_mu * N_nu, N_nu, N_mu)`), `conj_b=True` `1.00×` placement,
     `stream_q_host_subtile_4d` & `write_q_host_subtile` (`<= 512 MiB` strips,
     `preallocate=True`, `consume=True` final tile only), and cross-slab
     amortized `DeviceOmegaAccumulator.finish()` (`<= 2` collectives when
     `2 * local_acc_bytes <= 512 MiB`).
   - **Closed the 3 remaining `Q·M` GPU cliffs:** (i) `zeta C_q` direct
     column-tile `QHostSpill`, (ii) `ZetaG._contract_v_face_1q_host(..., return_host_spill=True)`
     + 1-$q$ `QHostSpill` restart streaming in `file_io.restart_bundle.open_restart_bundle_v3_session`
     + 1-$q$ Coulomb check (zero monolithic `V_q` GPU
     restore), and (iii) `Sigma_x` & `sigma.invalid_static` 2D sub-tile `"axis"`.
   - **1-$q$ Coulomb-refine `face` (`ag_w27_refine_face` branch / `centroid.refine_face`):**
     `native2d_chol`/cuSOLVERMp 1-$q$ Cholesky + Recycled-L PCG + TRS `9 → 5` +
     `ShardedCarriedBands` (`<= 256 MiB`) + `build_kb_grids` (`FACE_NUFFT=(6, 1.5)`;
     `FACE_NUFFT=(4, 1.5)` default on this tree),
     dropping 80 Ry `86.9k, P=16` refinement from `701 GB` to `<= 35 GB/GPU`.
8. **Wave 27E–27F Host-Transfer, Route-G, Restart, GN-PPM Finalize, Downfold, BSE & CI Seal Hardening:**
   - **Central `<= 512 MiB` strip-chunked `HostSpill`/`QHostSpill` + `MADV_HUGEPAGE` & threaded copy pool (`src/common/collectives.py`):** unified double-buffered strip D2H/H2D (`_double_buf_strip_cap`), best-effort Linux `MADV_HUGEPAGE` on `>= 64 MiB` staging buffers (`LORRAX_HOST_HUGEPAGE=0` kill-switch), and shared `_HOST_COPY_POOL` torn down by `clear_collectives_staging_cache()`.
   - **Route-G persistent 1-thread `RouteGHostPipeline` & Tier-2 `b_host_staged=True` fix (`src/isdf/zeta_mubatch.py`, `src/gw/gflat_memory_model.py`):** reuses one `route_g_h2d` worker across μ-batches (clean teardown on `close()` or immediately on exception) and unlocks `0.70 * avail` batch widening / Tier-3 promotion, cutting 80 Ry Route-G H2D **`19.75 TB → 2.31 TB`**.
   - **Symmetric `<= 256 MiB` `"as-is"` restart I/O (`src/file_io/restart_bundle.py`):** `write_1q_face_sharded` & `write_psi_parent_sharded` (`_file_order_plan == "as-is"`), plus `restart=true` 1-$q$ `QHostSpill` reload via `read_restart_state_from_h5(..., return_v_host_spill=True)`.
   - **Host-direct `0 B`-GPU GN-PPM finalize & `+2·M` host accounting (`src/gw/minimax_screening.py`, `src/gw/screening.py`):** radix bit-bisection `_host_radix_tail_boundaries` + in-place threaded `_inplace_b_odd_cpu_host`, `+2·M` (`W0_gamma + W_probe_gamma`) & `release_v`/`release_w0` host accounting, and `anti_q`-aware `_probe_1q_d2h_overlap_allowed`.
   - **Downfold streaming & hoisting (`src/gw/downfold_run.py`):** `256 MiB` `G`-chunked `zeta_q.h5` transport (`_stream_transport_zeta_1q`) and hoisted `_pair_density_gram_parent_hoisted`.
   - **Pure-Python `FFI_DIFF=0` BSE matvec (`src/bse/bse_stack_matvec.py`):** fused `factorized_v` into the W-term `shard_map`, weakly-cached contiguous block-major `psi_c`/`psi_v` & block-k-leading `W_R` on XLA, asymmetric `(bm, bn)` for `bt > 1`, and outer trial chunking (`2 * B * V_X > TILE_BYTES`).
   - **Permanent `tools/lint/` CI seals:** `test_numpy_mixed_indexing_lint.py`, `test_collective_determinism_lint.py`, `test_host_transfer_chunking_lint.py`, and `test_hdf5_slab_io_hygiene.py`.
9. **Wave 27G Memory Floors, I/O Prestriping, Eager Head Fold, Class II `F` Vacate, `V_H` 1-`k` Streaming & Mode P0 Closures (`FFI_CPP_DIFF = 0`):**
   - **Tier-3 `Z-before-B` (`n_r_passes = 1`) & Disk-`ZStore` I/O Floor (`src/gw/gflat_memory_model.py`, `src/isdf/zeta_mubatch.py`, `src/file_io/_slab_io_ffi.py`):** allows `n_r_passes = 1` when full `ψ(G)` fits before `B` is built (zero off-diagonal WFN re-reads), passes `expected_bytes=` to `SlabIO` for `64 × 4 MiB` Lustre prestriping on disk `ZStore`, caps disk-`ZStore` `g_tile <= 256 MiB/rank` (`kReadRetainBudget`), and generalizes `_lead_as_is_plan` to pack multiple leading axes `(step_Gt, Q)` per bounded collective I/O.
   - **`w_isdf` `256 MiB` `panel_cap` & Exact Model Sync (`src/gw/w_isdf.py`, `src/gw/screening.py`, `services/distrib_la/src/distrib_la/workspace.py`):** clamps `_ab_from_slices`/`_ab_1q_donate` `panel_cap <= 256 MiB`, aligning `dyson_route_prices` and `screening_host_staging_plan` to `0.0 B` (`max(4·M + lu_ws, 4·M + min(2·M, 256 MiB))` static / `5·M + lu_ws` probe), and honestly prices `cusolverMp` `eigh`'s `+1·M` `d_A_col` `ScratchAllocator` tile.
   - **Eager `q=0` Head-Wing Fold (`src/gw/screening.py`, `src/gw/sc_iteration.py`):** folds `q=0` head wings eagerly on GPU inside 1-$q$ host-staged screening (`0 B` `_gamma_rows` retention, `-2·M` host peak, `-4·M` GPU in `finalize_screening_head`).
   - **Class II `F` Vacate (`vacate_psi_faces_for_class2` in `src/gw/screening.py`, wired across `src/gw/isdf_fitting.py` `factor_c_q`, `src/gw/gw_init.py` `V_q`, and `src/gw/screening.py` 1-$q$ Dyson):** drops `psi_mun` (`-F/2`, `0 B` host/PCIe) and spills only `psi_nmu` (`+F/2` host) whenever GPU `peak + F > 0.85·budget` (or `room`) and host headroom `>= F/2`, reclaiming `-F` GPU HBM (`-17.41 GB` at `80 Ry` `86,910` `P=16`, fitting all 5 stages strictly `< 63.4 GB`) and rebuilding `psi_mun` bit-identically on exit.
   - **`V_H` 1-$k$ Streaming & Budget-Aware FFT (`src/gw/hartree.py`, `src/gw/qsgw_density.py`, `src/common/mtxel_sweep.py`):** streams `direct_field_matrices` 1 $k$-point at a time (`_hartree_k_chunk_size`, donating `psi_G`) and caps FFT/k-tile scratch at `min(TILE_BYTES, 0.25·room)`.
   - **`hl_ppm` / `cohsex` / `QSGW` P0 Closures (`src/gw/screening.py`, `src/gw/cohsex_sigma.py`, `src/gw/gw_init.py`, `src/gw/gw_jax.py`, `src/gw/sc_iteration.py`, `src/common/memory_plan.py`):** `hl_ppm` prices `n_q_eff = nk_full` (not `Q_ibz`), `cohsex` keeps `W_0` in `QHostSpill` with zero GPU restore, and `QSGW` (`SELF_CONSISTENT`) retains `V_q` on `QHostSpill` across self-consistent iterations (with `x_only` `restart=true` checking `Q·M + F > budget`).

### Remaining Optional Seams & Post-80 Ry Follow-Ups

1. **Host-RAM `1.56·QM` GN-PPM Pole Ceiling & `DiskPoleSource`:**
   At `80 Ry` `8×8 MoS₂` (`N_μ = 86,910, Q = 5, P = 16`), TRS GN-PPM poles
   (`Omega` + `B` + `valid_mask`) take **`1.5625·Q·M = 59.01 GB/rank`**
   (`~68 GB/rank` / `~272 GB/node` with `HOST_BASE`), which fits **512 GB**
   A100-80GB nodes (`128 GB/rank`) cleanly but exceeds **256 GB** A100-40GB
   nodes (`64 GB/rank`, requiring `P >= 25` or a future **`DiskPoleSource`**
   streaming 2D pole sub-tiles directly from `SlabIO` in `<= 512 MiB` strips).
2. **Fused Static + Probe `χ₀(0, iω_p)`:**
   Evaluate static and probe imaginary-time responses in one shared 2D sub-tile
   pass, halving `χ₀` Green-build GEMMs and `'x'`/`'y'` gathers in GN-PPM.
3. **Remaining Class I 2D Sub-Tile Ports:**
   Port tangential/MPA `chi0` `direct_subtiles`, `tangential Sigma_c`, and
   bispinor `photon_subtiles` & `sector_node` onto `SubTile2DGrid` /
   `select_subtile_2d_grid`.
4. **Tangential `roots` (`V^{1/2}`, `src/gw/response_bank.py:5191`):**
   Allowing `roots` to live on `QHostSpill` (reusing `slice_host_spill` per
   `q_batch`) would drop tangential screening HBM to the same `1*M` floor as
   GN-PPM whenever `V^{1/2}` is large.
5. **Symmetric-crystal `not mu_basis.is_identity` 1-q restart pack (`src/gw/gw_init.py`):**
   On crystals with non-identity spatial point-group packing on restart, a
   ~35-LOC 1-q spill+pack loop in `_coulomb_on_wedge` would avoid temporary full-Q
   device packing if a tight-budget restart ever spikes there.

### Architectural HBM Floor (Where to Stop)

With Wave 27D closing all three `Q·M` GPU cliffs, every core GW stage now sits
at the strict `O(1)`-HBM architectural floor across `P = 1..256` (see the
complete 10-stage Universal Scaling Ceiling table in
[Execution & memory taxonomy](execution_taxonomy.md#scaling-ceiling)):

- **ISDF `C_q`, `eigh(B)`, & `V(q)`:** `F + 2*M` (direct column-tile `C_q` `QHostSpill`), `6*M + ctx` (`1-q` `eigh` with Class II `F` vacate `-F` GPU when host headroom `>= F/2`, else `+F`), `2*M + g_tile` (`1-q` `V_q` with Class II `F` vacate via `ZetaG._contract_v_face_1q_host(..., return_host_spill=True)` + 1-$q$ `open_restart_bundle_v3_session` streaming, else `+F`), and `F + 256 MiB + μ-batch` during Route-G (with `n_r_passes = 1` `Z-before-B`, disk-`ZStore` `g_tile <= 256 MiB`, and `64×4 MiB` Lustre prestriping).
- **Screening & GN/HL-PPM/COHSEX:** `chi0` `F + (psi_left/N_mu + psi_right/N_nu) + Q*M/(N_mu*N_nu) + row_pass(R(S_nu))` (direct `QHostSpill` `<= 512 MiB` strips) and 1-$q$ Dyson `max(4*M + lu_ws, 4*M + min(2*M, 256 MiB)) + ctx` static / `5*M + lu_ws + ctx` probe (plus `F` unless Class II `F` vacate fires; eager `q=0` head-wing fold removes `-2*M` host / `-4*M` GPU).
- **Self-Energy (`Σ_c`, `Σ_x`, `sigma.invalid_static`):** `F + (psi_left/N_mu + psi_right/N_nu) + {1.0|1.5}*Q*M/(N_mu*N_nu) + row_pass(R(S_nu))` (`conj_b=True` `1.00×` placement, `<= 2` amortized finish collectives, `<= 512 MiB` 2D H2D strips).
- **Host RAM:** `HOST_BASE + Q*M` in ISDF (`ZStore` host or disk, `+F/2` transiently during Class II `F` vacate), `<= 1*Q*M` in static Dyson (`disk_backed_v` + `DirectW0SlabWriter` `0 B` `W0_host`), and **`1.5625*Q*M`** (`59.01 GB/rank` at `86.9k, P=16`, `-2*M` via eager `q=0` head fold) in TRS GN-PPM poles (`<= 512 MiB` PJRT pinned pool).

Going below `1.56*Q*M` host RAM on 256 GB nodes at `>= 80k` centroids (or
broken-TRS `2.56*Q*M`) is addressed cleanly by the planned **`DiskPoleSource`**
without changing any Class I GPU kernel.
