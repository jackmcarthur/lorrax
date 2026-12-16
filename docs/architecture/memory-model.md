# Memory model

A LORRAX calculation must fit its per-rank live set into available device memory
and its combined per-node processes into host RAM. The leading device faces are
tiled over the square `x × y` mesh and scale as `1/P`, while GPU Class I stages
hold permanent **`1× psi_parent`** (`psi_mun = None` on square non-bispinor
meshes) with automatic **2D $(\mu_b, \nu_c)$ sub-tile `"axis"`** partitioning,
and Class II stages run 1-$q$ donated solvers (`eigh` `6M→4M`, Dyson LU
`5M→3M+lu_ws`) over **`O(1)`-in-$N_q$ Host RAM** (`DiskPoleSource`, `QDiskSpill`,
`ZDiskSpill`, `SlabIO`). For the Three-Class execution taxonomy and verified
`16×A100-80GB` ceilings (`126k` fresh / `141.5k` restart), see
[Execution & memory taxonomy](execution_taxonomy.md); for Stage 0–4 timelines
and residency tiers, see [GW/BSE pipeline Gantt & optimality](gw_pipeline_gantt.md)
(low-level offload & sync barrier contracts:
[GWJAX async offload reference](gw_async_offload_gantt.md)).

Stages share the pricing, admission, and measurement API `lxkit.memory`
(`services/lxkit/src/lxkit/memory.py`). A quote combines compiled-program
statistics (`memory_analysis`), provider size queries, measured vendor rows, and
shape-based proposals ([§ Prices from measurement](#measured),
[known gaps](#pricing-coverage)). No planner refuses on a price (`memory.admit`):
the fastest route that fits runs; when none fits, the cheapest runs with one
`RuntimeWarning` (or a loud banner naming the shortfall and estimated minimum
`P` when over the allocator's physical limit). Separate gates refuse unavailable
workspace queries, compiled modules above the card total
([`GATE xla_rematerialization`](#module-does-not-fit)), out-of-range vendor rows
under `LORRAX_MEMORY_STRICT` (`GATE memory_unpriced`), and correctness failures.

| symbol | meaning |
|---|---|
| `N_k` | full-zone k points (= full-zone q points) |
| `Q` | q rows the ζ fit keeps (the IBZ wedge when the grid is reduced) |
| `n_s` | spinor components (1, 2; 4 for the bispinor fit) |
| `μ` | centroid count, mesh-padded |
| `N_b` | bands in the fit window |
| `N_G`, `N_Gψ` | ζ sphere and ψ sphere sizes (`ngkmax`) |
| `N_r` | FFT grid points |
| `P = p_x·p_y` | ranks on the square mesh |

All arrays are complex128 (16 B) unless stated.

## Budget

Every planner prices its stage against one per-device budget `B`
(`common.gpu_utils.device_budget_bytes`, held by `lxkit.memory`), derived from
the allocator limit `L`, outside bytes, and the leg's reserve (`lxkit.LEGS`).

### The pool {#pool}

On CUDA, XLA draws every device buffer (returned arrays and one temporary buffer
per executable) from the CUDA driver's stream-ordered pool (`cuda_async`); FFI
handlers calling `cudaMallocAsync` share the same pool
([environment § GPU pool](../environment/overview.md#gpu-pool)). Two counts
describe the pool at time `t`:

```text
U(t)   bytes in use: allocated and not yet freed        (CU_MEMPOOL_ATTR_USED_MEM_CURRENT)
V(t)   bytes reserved: device memory the pool maps      (CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)
```

At start-up XLA allocates and frees one block of `R` bytes and sets the pool's
release threshold to `R`, so `V = R` initially and free pool memory is unmapped
only above `R` at a stream synchronize. Everything outside the pool is `O(t)`
(CUDA context/modules, NCCL communicators, cuFFT plans, cuSOLVERMp contexts and
workspace), leaving `F(t) = M − O(t) − V(t)` free on the card.

### The rule {#rule}

```text
L = bytes_limit                    where the allocator enforces it (BFC: ROCm)
L = M − max(O_now, O_leg)          otherwise (cuda_async), M the card total
B = (L − O_pend)·(1 − r) − T_ord   lxkit.memory.resolve, the minimum over processes
R = M − O_leg − O_dist             the pool's reservation (memory.pool_reservation; runtime.pool_fraction = R/M)
```

- `O_leg`: leg `outside_allowance` (CUDA `3.6 GB`, ROCm `4.92 GB`: measured
  `3.0` / `4.1 GB` × `1.2`).
- `O_dist`: distributed provider contexts (`lxkit.legs.DISTRIBUTED_CONTEXT_BYTES`,
  `3.6 GB`); `O_pend = O_dist` under `linalg = distributed` when the allocator
  does not enforce `L`.
- `r = 0.18567` (provisional: `1.2φ/(1 + 1.2φ)` at `φ = 0.19`, giving
  A100-80GB `B = 66.4 GB` local / `63.4 GB` distributed; MI250X GCD `48.99 GB`
  of `60.18 GB` arena).
- `T_ord`: fixed transient of rank-order reductions,
  `lxkit.ORDERED_TRANSIENT_SLABS` (2) × `LORRAX_ORDERED_SLAB_MB` (8 MiB) =
  `16 MiB` ([rank-order reductions](../environment/transports.md#rank-order-reductions)).

A positive `memory_per_device_gb` can only lower `B` (above `B`, warns once and
keeps `B`). Room beside live allocations is `memory.room() = B − bytes_in_use`,
minimum over processes, floored to a whole GiB (layout selectors that do not
key caches on room use the exact agreed minimum). On CPU, `L` is per-rank
`MemTotal`, `bytes_in_use` is the per-device union of live local storage
intervals (no sync, aliases counted once), and room is also capped by fresh
cgroup-aware `MemAvailable` per local device (covering NumPy/compiler host
memory without double-counting JAX arrays).

At eager stage boundaries, `distrib_la.ensure_sharding` keeps a concrete operand
already in the required sharding (avoiding eager `with_sharding_constraint`
copies), and the PPM wrapper adopts matching pole arrays directly on their face.
After real cold compiles on both CPU and GPU, `common.jax_compile_cache`
reclaims free glibc pages via `malloc_trim(0)` under RSS/free-heap hysteresis
(default `128 MiB`, tunable/disabled via `LORRAX_MALLOC_TUNE`); cache hits and
tiny compiles do not trim.

### Routes and admission {#routes}

`lxkit.memory.admit(stage, routes, room)` admits `(name, Price)` candidates
fastest-first. Each `Price` sums four per-rank terms (`operands`, `xla`,
`vendor`, `outside`), each `fixed + spread/P (+ grid(P))` with provenance. When
no candidate fits, the cheapest runs with a warning (or a loud banner naming
the shortfall and `memory.sizing()`'s estimated minimum square `P ≤ 4096` when
over `room + reserve`). Routes that open a provider context under
`linalg = local` carry `memory.contexts()` in `outside` (zero on CPU,
`one_device`, and `native2d`; only vendor MPI grids charge contexts). Every
decision logs once on rank 0 (`route <site>: <route> (<prices>)`); dense LA
routing uses `distrib_la.analytic_op_bytes` / `decide_route`, and `gwjax.out`
renders both the upfront `MEMORY & ROUTING PLAN` and closing `ROUTING SUMMARY`.

| site | routes |
|---|---|
| W Dyson (`gw.w_isdf._dyson_route`) | local: faces + $16\mu^2(3\lceil Q/P\rceil + 2)$; distributed: faces + one LU pair + contexts |
| response-bank Coulomb roots (`gw.response_bank._select_coulomb_program`) | compiled checked program for both `V^(1/2)` and `V^(-1/2)` (`H_q(μ_X,ν_Y)` faces) + native GEMM/eigh workspace + contexts; local first, distributed fallback; cached roots shared across bank/moment/constructor calls (released after W0 persistence in one-shot GW, or final map in QSGW) |
| charge Cplus factor (`isdf.core._factor_c_q_face`) | compiled first + whole-chain programs + native EIGH query + contexts; smaller local shares double before whole-mesh, each including checked backup |
| SC eigh, density scan (`gw.sc_iteration`, `gw.qsgw_density`) | one $(n_b, n_b)$ tile within 1% of `B`; cuSOLVERMp eigh / `band_2d` |
| tangential parents, constructor, staged eigh (`gw.tangential_execution`) | local compiled programs; face / whole mesh + contexts |
| head Γ GEMM (`gw.tangential_head._gamma_gemm_route`), ζ face GEMMs | staged where compiled fits (`distrib_la.staged_fits`); `panel_matmul` faces |
| transverse ζ factor, Galerkin factor, coarse V(q) chunk | each route's compiled program (`runtime.aot_memory.compiled_price`) |
| htransform node-pair stages (`bandstructure.fh_interp.admit_node_route`) | `q-batched` (whole $(N_B, N_B)$ after face→q exchange) vs `face` (one q tiled over mesh; `linalg = distributed` pins it); compiled then executed |
| nodal fit (`isdf.galerkin`) | orbit normal equations & nonnegative principal solves on `P(x,y)` (CUDA capacity route + lazy whole-mesh LU backup); point-pair scratch streamed; band Gram/Loewdin/full-grid refit on 2D faces via bounded SUMMA panels; replicated metadata strictly `O(N_orbit)` / `O(N_k N_b)` |

### Prices from measurement {#measured}

- **Programs.** Compiled-price sites lower and compile at abstract operands:
  `temp + outputs − alias` plus the largest dynamic FFT workspace
  (`runtime.aot_memory.compiled_new_bytes`: cuFFT/hipFFT plans or ROCm split
  k-minor query), taking the max across ranks. These are *new* bytes beside live
  operands; where the program then runs, the priced executable is reused with no
  extra compile. `check_chunk` corrects chunks from this figure
  ([§ The compiled check](#the-compiled-check)).
- **Proposals, then the run's check.** When runtime cuts are unknown at stage
  admission, a closed form proposes (`distrib_la.eigh_stack_proposal`: 5
  matrices per rank's share + `local_eigh_workspace`). At execution, eager
  route-(c) attempts (`Plan._checked_reshard`) check `memory_analysis` + solver
  workspace against agreed `memory.room()`, doubling rounds until it fits (max
  choice agreed across all ranks).
- **Room classes.** `distrib_la.room_class` caches programs/prices per room
  equivalence class induced by `distrib_la.room_test` comparisons, reusing
  compiles across calls with matching outcomes.
- **Vendors.** External workspaces come from provider queries (cuSOLVERMp eigh;
  Dyson LU at its posted `getrs` cap via `distrib_la.lu_workspace_query`) or
  measured rows (`lxkit.LEGS` `vendor_rows`; out-of-range warns or refuses with
  `GATE memory_unpriced` under `LORRAX_MEMORY_STRICT`).
  - `distrib_la.workspace.lu_workspace_model` prices per local tile at complex
    rate: `5.0` panels `Px(L + mb)nb` (square one-tile), `L(0.82 n + 1.53 nb) + 32 MiB`
    (non-square), `11.2` panels or `>= 2 GiB` `getrs` room (relabeled).
  - `solve_lu` decouples its relabeled block cap (`_LU_BLOCK_MAX = 1020`, e.g.
    `mb = 988 < 1024`) from `syevd`'s `256` cap, avoiding cuSOLVERMp 0.9.1's
    `mb = 1024` workspace cliff (`2.15 GB` vs `12.94 GB`, `2.44×` faster).
  - Native C++ buffer donation + in-place square-tile transpose eliminates
    `d_A_col` / `d_B_col` copies (`eigh`: `6M → 4M`; Dyson LU:
    `5M + lu_ws → 3M + lu_ws`).
  - cuSOLVERMp keeps one context per grid layout (eigh column-major, LU/potrf
    row-major): `memory.contexts(layouts=2)` adds `second_context` (`1.65 GB`).
  - Response-bank Dyson resolves its plan at the actual operand batch and
    withdraws its `getrs` cap on dispatch or failed admission.
- **Route completeness.** No whole `N_μ`-scale matrix (`side ≥ N_μ/2`) may sit
  on a rank without a mesh backup (`GATE nmu2_no_backup`; `LORRAX_NMU2_BACKUP=report`
  for census). Statically, `tools/lint/test_no_replicated_nb2.py` forbids
  replicated `O(N_k N_b²)` / `O(N_μ²)` shardings, whole-matrix gathers, and
  pickling sharded arrays.

### Pricing coverage limits {#pricing-coverage}

- **ROCm / ELPA / native2d LU:** ELPA's device pool, per-handle rocBLAS regions,
  the qualified native ROCm batched EIGH arena, and wide ROCm local LU/TRSM
  (`> 2³¹ B`) workspace/pivot buffers are explicit byte-buffer outputs in the
  compiled executable (counted once; ELPA's small retained handles and legacy
  Jacobi fallback remain outside). Checked EIGH adds local gathered-retry
  scratch sequentially via `max(primary, retry)`. When single-device LU does not
  fit, `native2d` LU keeps faces distributed in `<= 128`-column panels
  (exchanging at most 256 row pieces per panel) with compiled factor/TRSM prices.
- **Route-G finalize & grouped V:** `ZetaG.contract_v` / `contract_v_group`
  price their full compiled chains (including prefetch/async overlap), but do
  not retile an already-written `ZStore`. Grouped Coulomb accumulators always
  keep outputs on centroid faces (`6·16·Q·μ²/P` for TT), though q-owner LU
  factors still carry `16·ceil(Q/P)·μ²` per channel.
- **Opt-in ROCm fused outer decode (`LORRAX_KDFT_OUTER=all`):** phase-slot
  scratch is outside compiled quotes ([kconv](kconv.md#bse-outer)); default
  keeps XLA decode.

### Why the pool grows, what φ covers, and the allocator {#pool-growth}

<a id="what-phi-covers"></a>
<a id="allocator"></a>
Under CUDA's stream-ordered pool (`cuda_async`), XLA allocates and frees on one
compute stream while JAX dispatches asynchronously ahead of device execution.
The driver serves requests from completed coalesced free blocks or adjacent
pending frees, **not** a mix of both: a request needing both maps new card
memory so `V` spikes transiently above `R` until the next stream synchronize
(if the card fills, XLA's `AllocateRaw` synchronizes once and retries inside
`R`). Thus `V_high − U_peak` reflects async dispatch depth, not live footprint.

Two real terms require budget margin `φ = 0.19` (`1.2·φ·B`: `7.2 GB` on
A100-40GB, `15.1 GB` on A100-80GB):
1. **Unpriced peaks (`U_peak / B − 1`):** small solver/runtime peaks above
   planner quotes (measured up to `+5.8%`).
2. **Pool fragmentation:** unusable gaps between live buffers after synchronize
   (measured `6.6%` of pool on a tight 4-GPU bispinor eigh).

Allocator choice is declared per leg (`PlatformLeg.xla_allocator`):
- **CUDA:** `cuda_async` reserved at `R` — keeps per-stage resettable
  `CU_MEMPOOL_ATTR_USED_MEM_HIGH` receipts, shares one pool between XLA and FFI
  `cudaMallocAsync`, and borrows free card memory across transient spikes
  (`platform` `cudaMalloc` costs `6–10%` wall time and hides memory stats; fixed
  BFC loses resettable per-stage peaks and FFI pool sharing).
- **ROCm:** BFC preallocated at `R` (`60.18 / 68.70 GB` on MI250X GCD, with
  `outside_pool_bytes = 4.1 GB` under `HSA_NO_SCRATCH_RECLAIM=1`; hipFFT plans
  stay inside the arena).

### Streamed loops take a fixed tile {#fixed-tile}

Streamed loops (over k, q, bands, centroids, samples, rows) take the most units
whose per-rank scaling bytes fit `runtime.tiles.TILE_BYTES` (`1 GiB`;
`tile_units`), computed purely from shapes with zero collectives and independent
of budget ([fixed-tile ruling](decisions.md#fixed-tile)).

<a id="streamed-chi-bank"></a>
**The χ bank streams instead of splitting into sample groups.** When the
tangential response bank's carry does not fit on devices, one pass runs all
samples and writes each finished row pass to SlabIO's per-rank streamed tier
([SlabIO](slab_io.md#streamed-tier); `response_bank.response_bank_residence`:
host RAM when `<= 0.5` host budget, else one file per rank), holding two pass
carries then three sample reads on device:

```text
χ bank = 2 · N_samples · N_rows · 16 · d²       bytes (over all ranks)
```

where `N_rows` is the parent q rows (plus `-q` partners on ordered banks without
unitary inversion) and `d` is `μ` (charge) or `μ + 3μ_T` (four-current). The W
bank overlaps while samples solve ([tangential model §10](tangential_model.md#10-byte-model));
both release within the map. If disk/quota cannot fit the bank, it halves into
disk groups before falling back to device groups (each extra group repeats the
Green pairs).

## The unit: one Green's-function tile

```text
G_tile = 16 · N_k · n_s² · μ² / P          bytes per rank
```

`G_tile` is one k-resolved spinor `(μ, ν)` operator (`G`, `W`, `V`) sharded
`P(None, 'x', 'y')`. Tangential's capacity ledger warns above `3·G_tile`, and
the ζ-fit receipt prints every term in `G_tile` units against a `4·G_tile`
ceiling.

## ψ carriers: faces and band panels {#psi-carriers}

The raw-parent carrier stores `ψ_{n k̄ s}(r_μ)` on `n_par` parents as a 2-D
face. On square non-bispinor meshes (`p_x = p_y`), GW holds **permanent
`1× psi_parent`** (`psi_nmu` only; `psi_mun = None`, obtaining transposed row
slabs on the fly via per-slab `common.collectives.to_transpose_partner`, and
contracting `C_q` directly via 4D `distrib_la.panel_matmul`). Bispinor and
non-square routes retain `2×` faces.

```text
M_face_1x  = 16·n_par·n_s·μ·N_b / P                                    permanent 1× psi_parent (square non-bispinor)
M_face_2x  = 2·16·n_par·n_s·μ·N_b / P                                  bispinor / non-square dual-face fallback
M_axis     = 16·n_par·n_s·μ·N_b·(1/p_x + 1/p_y)
           = 2·16·n_par·n_s·μ·N_b / √P                                 unsplit 1×1 axis orientations (1.00× peak with conj_b=True)
M_axis_sub = 16·n_par·n_s·N_b·(S_μ + S_ν)
           = 16·n_par·n_s·μ·N_b·(1/(p_x·N_μ) + 1/(p_y·N_ν))            2D (μ_b, ν_c) sub-tile axis (strict O(1) HBM in P and Q)
M_panel    = 2·16·n_par·n_s·μ·(N_b/p_x)·(1/p_x + 1/p_y)                one Green build's two live SUMMA panels
```

The centroid sampler (`load_centroids_band_chunked`) emits `M_axis` outputs, or
one candidate face `16·N_k·N_b·n_s·μ/P` (`faces='cand'`) for kmeans. Centroid
padding stays in the band-all-ranks transfer tile before face reshards, terminal
tiles are trimmed before donated insertion, and FFT rows are capped by agreed
room (min 1 row). The raw-parent loader re-admits its compiled allocation,
transform, insert, and conversion programs per load while reusing geometry
executables.

With `s = n_par/N_k` and `r = N_b/μ`, in units of `G_tile`:

```text
M_face / G_tile     = 2·s·r / n_s                                      independent of P
M_axis / G_tile     = 2·s·r·√P / n_s                                   unsplit 1×1 axis grows as √P
M_axis_sub / G_tile = s·r·√P·(1/N_μ + 1/N_ν) / n_s                     O(1) when (N_μ, N_ν) scales with √P
M_panel / G_tile    = 4·s·r / n_s                                      independent of P
```

At `μ = 10·N_b` (`r = 0.1`), `M_axis / G_tile` (`M_face = 0.2·s/n_s`,
`M_panel = 0.4·s/n_s`):

| P | n_s=1, s=1 | n_s=2, s=1 | n_s=4, s=1 | n_s=2, s=1/6 |
|---|---|---|---|---|
| 16 | 0.8 | 0.4 | 0.2 | 0.07 |
| 64 | 1.6 | 0.8 | 0.4 | 0.13 |
| 256 | 3.2 | 1.6 | 0.8 | 0.27 |
| 1024 | 6.4 | 3.2 | 1.6 | 0.53 |

A `"face"` Green build uses batched 2-D SUMMA (`distrib_la.panel_matmul`, two
live prefetched panels of `<= N_b/p` columns). Under **2D $(\mu_b, \nu_c)$
sub-tile `"axis"`** (`gw.subtile_stream`), the Σ projector `ψ†·O·ψ` reuses the
exact same `(1/N_μ, 1/N_ν)` gathered Green slabs (`16·n_par·n_s·N_bΣ·(S_μ + S_ν)`,
zero second `all_gather`), and `lorrax_active_gemm_device(..., conj_b=True)`
conjugates in registers on CUDA/ROCm (`1.00×` placement peak).

## The Green-side stages

χ₀ and Σ(τ) read parent Greens through fused k-convolutions that unfold on load
(no full-k Green exists), scanning orbit-closed row windows of `R` local rows
with `ν = μ/P_y` and `T_R = 16·n_par·n_s²·R·ν`. Real node times read antiunitary
partners as `conj(G)` (`partner = 0`); complex times build a conjugate partner
tile (`partner = 1`). New bytes per rank beside live operands:

```text
χ₀ carry  = 16·n_out·N_k·μ²/P
χ₀ window = 2·(1 + partner)·T_R + 2·16·n_out·N_k·R·ν + ψ rows/panels + S_11
Σ(τ) row  = 16·[(2 + partner)·n_par·n_s²·ν + N_k·ν + 2·n_q,irr·ν + n_par·n_s·(N_b + 2·N_bΣ)]
Σ(τ) pass = R·(Σ(τ) row) + ψ + S_7
```

- `S_11` (`greens_function_kernel.chi0_kconv_scratch`): mode 11 split-arm
  scratch, `<= T_R` (`0` on single pass).
- `S_7` (`sigma_kconv_scratch` → `ffi.fft.klead_unfold_scratch_bytes`): mode 7
  split-arm scratch, `min(R·ν, ⌊1 GiB / s⌋)` pairs of `s = 16·N_k·n_s²`
  (`+ 16·N_k` on m7s arm for `14³–21³` `n_s = 2`), `<= 1 GiB` (`0` on single arm).
- **Bounded kconv cache:** one owner holds each mesh/plan's placed charge
  unfold tables (counted once across row variants); eviction retires bound
  executables without cancelling active work.

**Layout selection (`1×1 axis` → `2D sub-tile axis` → `face` SUMMA):**
Minimax χ₀, scalar/tangential Σ, and response streams share
`subtile_stream.green_operand_program` and `select_subtile_2d_grid`, pricing
placement + consumer + native scratch against exact agreed room (no GiB rounding):
1. If `1×1` `"axis"` fits `min(0.90·room, max(0, 0.84·B − base))`, gather once
   and run local Green GEMMs.
2. Else on GPU with divisible orbit cuts, select **2D $(\mu_b, \nu_c)$ sub-tile
   `"axis"`** (`Col-Outer ν_c / Row-Inner μ_b`, chunked `lax.scan` gathers
   `<= 256–512 MiB`, `conj_b=True`, `1.00×` inter-node `'x'` traffic, strict
   `O(1)` HBM in `P` and `Q`; details in
   [Execution & memory taxonomy](execution_taxonomy.md)).
3. Else (indivisible orbits, unported routes, or CPU), fall back to `"face"`
   SUMMA (`face_raw_b=True`, panels scale as `N_b/P`).

**Accumulators & compaction:** On-shell Σ outputs retain a `32·n_par·N_bΣ_pad²/P`
matrix floor (plus diagonals; frequency-grid mode retains full `ω`). Under
`use_band_extrapolation`, `ppm_tau_kernel`, `mpa.sigma`, and `mpa.sector_sigma`
compact live brackets into one `lax.fori_loop` over the same spatial tile carry
(`1.00×` spatial HBM, zero empty-bracket mode-7 calls; `ppm_sigma` computes
`static_limit` once; `cohsex_sigma` traces `band_lo`/`band_hi` in 1 compile).

**Row passes run as one `lax.scan`:** `subtile_stream.plan_windows` builds
equal orbit-aligned `R`-row windows within `TILE_BYTES`, barriers the 3-int32
schedule table once outside `lax.scan` (avoiding GPU small-loop evaluator
crashes), cuts placed unfold tables via `window_load`, and masks padding via the
`live` operand ([kconv](kconv.md#live-rows)), so compile time is independent of
pass count. On packed bispinor routes, static photon `V_packed`/`W_packed`
(`2·16·Q·(μ + 3μ_T)²/P`) are freed before Hartree and the τ sweep.

## Stage inventory

| stage | resident per rank (leading terms) | priced by | over budget |
|---|---|---|---|
| ψ(G) and centroid faces | charge fit: `16·N_k·N_b·n_s·N_Gψ/P`; centroid carrier: permanent `1× psi_parent` (`M_face_1x`; `2×` bispinor/non-square); transient SUMMA panels `<= G_tile` | `plan_zeta_route_g` | with the fit |
| ζ fit, charge (route G) | **3-tier `plan_zeta_route_g`:** Tier 1 GPU `ψ(G)`, Tier 2 host `ψ(G)` (`RouteGHostPipeline` `128 MiB` H2D), Tier 3 `Z-before-B`; 4D `panel_matmul` `C_q` on `1× psi_parent` → `QHostSpill`/`QDiskSpill`; 1-$q$ donated `eigh` (`4M`) + optional `F_1` vacate → `B` spill; host or POSIX `ZDiskSpill` (`RankLocalScratchFile`) | `plan_zeta_route_g` ([§ route G](#route-g-zeta-fit)) | cascades Tier 1 → 2 → 3; warns at Tier-3 min batch |
| ζ fit, current (bispinor) | same at `μ_T` with `n_vertex = 3` factors, accumulators, and Z stores | `plan_zeta_route_g(n_vertex=3)` | warns; smallest μ-batch |
| V_q | Resident `16·Q·μ_L·μ_R/P` + G panels; or 1-$q$ 2-GEMM `V_q = conj(B M B^H)` (`<= 3·M + panels`) with GPU pre-D2H stats, `SlabIO` `early_alloc`+`async_contig` write, and `DiskVStaticSource` / `SlabIO.open_prefetch` reload | `vq_tile_bytes` / `vq_1q_route` ([§ V_q](#vq-g-panels-and-q-tiles)) | switches to 1-$q$ 2-GEMM + `DiskVStaticSource` |
| V_q unfold | `16·N_k·μ²/P`, `P(None,'x','y')` (full-q fallback only; reduced grids keep IBZ wedge) | — | — |
| tangential screening & Σ | response-bank faces, pencils, eigh workspace, `G`/`W` tiles | capacity ledger ([tangential model](tangential_model.md)) | warns and admits |
| static / GN-PPM / HL-PPM / COHSEX screening | `χ₀` `1×1` or 2D sub-tile `"axis"` → `QHostSpill`/`QDiskSpill`; 1-$q$ Dyson (`mb=988` donated LU `3M + lu_ws`, optional `F_1` vacate, `DiskVStaticSource`, `DirectW0SlabWriter`); fused 1-$q$ PPM + GPU `hist16` + eager `q=0` head fold → `MemoryPoleSource` / `DiskPoleSource` (`RankLocalScratchFile`) | `screening_host_staging_plan`, `select_subtile_2d_grid`, `dyson_route_prices` | selects T2 1-$q$ + 2D sub-tiles + Tier-3 disk spills |
| Σ(τ) sweep, `Σ_x`, `invalid_static` | `1×1` or 2D Col-Outer/Row-Inner sub-tile `"axis"` on `1× psi_parent`, streaming `<= 256–512 MiB` strips from `DiskPoleSource`/`MemoryPoleSource`/`DiskVStaticSource`; `"face"` SUMMA fallback | `select_subtile_2d_grid`, `plan_windows`, `sigma_subtile_2d_route` | selects 2D `(N_μ, N_ν)` sub-tiles, else `"face"` |
| matrix-element sweep (`V_H`, 4-current) | slabs + FFT boxes `(2 + 2·n_comp)·n_s·N_r·16`/band; `V_H` streams 1-$k$ donating `psi_G`; FFT/k-tile capped at `min(TILE_BYTES, 0.25·room)` | `mtxel_sweep.plan_sweep`, `density_band_chunk`, `_hartree_k_chunk_size` | shrinks band/k chunk to 1 |
| ψ loader off fit plan | one band tile of G-flat rows, samples, faces | `loader_band_chunk` (fixed tile, `>= 16`) | warns; 1 scan row |
| kmeans candidate sketch | sketch `16·R·M/P` (`R = r'` rounded to `P`); `faces='cand'` `16·N_k·N_b·n_s·M/P`; per select block: gather `16·R·m_b`, CholQR `3·16·R·t/P`, replicated `16·R·t` (`m_b <= 1024`), streamed deflation panel (`<= TILE_BYTES`) | `centroid.sketch_select` (proposal + compiled executables) | warns and admits |
| centroid Coulomb refinement (`--refine coulomb`) | `refine_objective` (small/med) or Gen-2 1-$q$ `centroid.refine_face`: zero `N·pairs`, TRS `9→5`, real TRIM `dpotrf`, single-pass all-$q$ Gram, FP32 `L_host` + FP64 IR/PCG, `<= 256 MiB` `ChunkMixer`, 1-slot `u_grid` (`179.9k–191k` on `16×A100`) | `refine_face.face_bytes_estimate`, `build_kmeans_memory_plan` | streams 1-$q$ face & k-blocks |
| Hartree occupied `psi_G` reuse | single-slot bounded host-spill (`gw.hartree.retain_occupied_psi_G`) when per-rank bytes fit `min(host_share/16, dev_room/8)` | `gw.hartree._book_density_price` | skips spill; re-reads WFN |
| moment/sample/line q spans | `(per_q·w + 16)` faces; streamed sample span `6·w` faces | `response_bank.parent_span` (`>= P` local, else fixed tile) | ledger warns |
| sector Σ(τ) sweep (bispinor) | band-complete ψ + one 4-spinor row pass (`G`, partner, kconv Σ, `W(t)`) | `subtile_stream.plan_windows` | — |
| direct Γ head (bulk metals) | compiled per-sample footprint × samples/call split across ranks | `direct_gamma_chunk_plan` (`2¹⁰–2¹⁷` samples) | — |
| head wings | `n_ends` gathered endpoint blocks `16·N_k·n_s·block·N_b` | `head_wing_mu_block` (fixed tile, `>= 16`) | — |
| exciton_bands `C_q` | `P_R` + update + one ψ chunk and `Pk` | `build_cq_q_chunk` (fixed tile) | — |
| htransform `R` images | `f(H)_R`, `L_R`: `16·N_k·N_B·(N_B + N_T)/P`; int16 WS codes `2·N_k·N_B·(N_B + N_T)/P` | `fh_interp.build_fH_R`, `node_pair_table`, tie-mask compiled | warns and admits |
| BSE coarse→fine W & `W_R` | real `f64` `W_R` (`8·N_k·μ²/P`), streamed `srlr` (`output='R'`), always-on fused factorized exchange (TDA & full BSE, zero hoisted `M`), outer trial chunks when `2·B·V_X > TILE_BYTES` | `make_w_densifier` (`TILE_BYTES`), `densify_w`, `plan_w_blocks` | warns and admits |
| downfold & restart I/O | hoisted parent Gram, `SlabIO.open_prefetch` for `V_q`/`W0`, G-chunked `zeta_q.h5`, `early_alloc` + `async_contig` restart writes | `build_downfold_memory_plan`, `SlabIO` | streams `<= 256 MiB` strips |

**Secondary & metadata footprints:**
- **Symmetry tables:** TRS centroid permutation/wrap tables (`O(n_sym·μ)`) and
  q-representatives (`O(N_k)`) are replicated. `SymMaps` builds dense
  `kq_map` (`4·N_k·N_q,red`) and `kqfull_map` / `all_unfolded_qpt_ids`
  (`4·N_k²` each) lazily on first access (`trivial_view()` materializes them).
- **Centroid sampling (`SphereBoxPlan` / `gflat_to_rmu`):** A scan chunk of `c`
  rows and `b` local bands touches at most `w = min(N_k, ceil((c + b - gcd(c, b))/b))`
  distinct k rows: `<= 4·w·N_r` inverse-index bytes and
  `<= 16·w·min(3·μ, nx+ny+nz)` Bloch-phase bytes (never all-k). When `c | b`,
  an outer-k / inner-band `unroll=1` scan reuses one k row's tables. The
  feature-metric accumulator donates its overwritten density arrays directly.
- <a id="ws-geometry-memory"></a>**htransform WS geometry & fine W densifier:**
  The WS constructor builds only addressable node×node and target×node int16
  code tiles (`O(C)` host, displacement width `m·(64·N_k + 32·n_image + 48) <= TILE_BYTES`,
  admitted compiled tie-mask program, no all-site matrix). The shared W
  densifier scans centroid-face blocks inside `shard_map` within `TILE_BYTES`
  with the 5D output as the scan carry, avoiding a whole-output copy and freeing
  coarse W before the Q sweep.
- **Role spilling:** χ₀ cannot chunk over q (k-convolution needs full k); a
  completed W of an earlier role spills to host (`spill_to_host`) while a later
  role runs.

## Route G: every ζ fit {#route-g-zeta-fit}

Each ζ fit builds `Z_q(μ, G)` in centroid batches and solves `ζ = C⁻¹ Z` in G
tiles ([μ-batch fit (route G)](zeta_fit_mubatch.md); `n_v = 1` charge, `n_v = 3`
bispinor current at `μ_T`). Per rank:

```text
fixed    = n_v · C/B factor (0 on GPU when b_host_staged=True via 1-q spill;
                             else 16·Q·μ²/P on face or 16·⌈Q/P⌉·μ² on q owners)
         + centroid faces F + sphere and cylinder index tables
Ψ        = 16·n_par·N_b·n_s·⌈N_Gψ/P⌉                         Tier 1: device-resident;
                                                             Tier 2: host (RouteGHostPipeline 2×128 MiB GPU);
                                                             Tier 3: n_r_passes host/device slabs
work(b)  = max over the batch's three stages (GEMM + all-to-all;
           D cylinder; plane groups) of their live sets      b centroids, b = multiple of P·orbit_width;
                                                             plane stages at c_out ≤ b/P rows;
                                                             Z rows, k-conv output and ζ accumulator × n_v
store    = n_v · 16·Q·μ·N_G/P                                host RAM or RankLocalScratchFile ZDiskSpill
```

**Automatic 3-tier cascade (`gw.gflat_memory_model.plan_zeta_route_g`):**
1. **Tier 1 (`resident`):** $\psi(G)$ stays on GPU if minimum config fits
   `0.85·target`; `b = (M_f - Ψ)/c_μ` in multiples of `P·orbit_width`.
2. **Tier 2 (`host`, GPU only):** $\psi(G)$ lives in host RAM (loaded with
   GPU `_conj_donate_program` + async D2H overlap) and streams in `128 MiB`
   chunks through persistent 1-thread `RouteGHostPipeline` (`MADV_HUGEPAGE`,
   single static-shape step kernel). When `n_batch > 16`, batch width expands up
   to `0.70·avail`; promotes to Tier 3 if keeping `B` on GPU would force extra
   H2D/batches.
3. **Tier 3 (`host_passes` GPU / `device_passes` CPU):** `Z-before-B`
   (`n_r_passes = 1` when full $\psi(G)$ fits before `B` is built, else disjoint
   right-window passes), pairing `1× psi_parent` 4D `C_q` → `QHostSpill`/`QDiskSpill`,
   1-$q$ donated `eigh` (`4M`, optional `F_1` vacate), and `ZDiskSpill`
   (`RankLocalScratchFile` batch-leading contiguous POSIX, `<= 256 MiB` stage
   cap) or host `ZStore`.

Parent chunks and plane-group widths take `TILE_BYTES`. Host vs disk `ZStore`
checks `0.8` of cgroup-capped per-process `MemAvailable` (refreshed after WFN
load and compile; on CPU also capped by CPU room minus the batch executable).
Finalize proposes `g_tile` from `0.25·B` (priced 1-$q$ when `will_1q_v=True`,
capped `<= 256 MiB/rank` on disk) and admits the compiled pass against room.

- **Over the budget:** cascades Tier 1 → Tier 2 → Tier 3 automatically; warns
  only at Tier 3's minimum (`b = P·orbit_width`, 1 plane/group). See
  [GW/BSE pipeline Gantt (Stage 1)](gw_pipeline_gantt.md#stage-1-gantt).

## Vq G panels and q-tiles

`V_q[μ, ν] = Σ_G conj ζ̃_q(μ, G) · v_q(G) · ζ̃_q(ν, G)` (or the exact 2-GEMM
algebraic form `conj(B_q M_q B_q^H)` in 1-$q$ host-staged mode when
`write_zeta_file=False` and `N_G > 4.0·N_μ`). With `ζ̃` sharded
`P(('x','y'), None)`, each G step all-gathers `(μ/p_x, g)` over `'y'` and
`(μ/p_y, g)` over `'x'` inside `shard_map`. `gw.v_q_g_flat.vq_tile_bytes`:

```text
resident = 16·Q·μ_L·μ_R/P + 16·Q·μ_L/p_x + 16·Q·μ_L·n_sub/P    V_acc, g0, one-leg columns
per_q    = 16·(μ_L [+ μ_R])·N_G/P + 16·N_G                    ζ rows + replicated v row
work     = 16·(μ_L + μ_R [+ μ_R])·N_G/P                       sliced faces, R permute
         + 2·16·μ_L·μ_R/P                                     V_q carry
         + 16·g·(2·μ_L/p_x + μ_R/p_y)                         L, L·v, R panels
peak     = resident + work + q_tile·per_q
host     = 16·(μ_L [+ μ_R])·N_G/P per q                       phdf5 read staging
```

`_plan_vq_tiles` picks `g <= 4096` (or `vq_g_chunk_size`) fitting
`LORRAX_COLLECTIVE_CHUNK_MB` and half the remaining room, then `q_tile` within
`TILE_BYTES` and host staging (warns and falls back to `q_tile = 1` if over
budget).

- **Live fit & Z-store transport:** `ZetaG.contract_v` accumulates `V_q`
  tile-by-tile (`contract_v(None, with_v=False)` skips V weights on ζ-only
  passes). `Z_q_XY(μ, G)` moves to `Z_q(μ_X, G_Y)` through `_to_mu_owner`
  (`16·ceil(Q/P)·μ·g` in → `16·Q·μ·g/P` out, avoiding full-tile replication).
- **1-$q$ staged finalize & canonical IBZ wedge:** Under tight budgets,
  `_contract_v_face_1q_host` holds `<= 3·M + g_tile`, runs GPU stats before D2H
  (`_valid_vq_gpu_stats`), writes restart slabs via `SlabIO` (`early_alloc`,
  `async_contig`), and reloads via `DiskVStaticSource` / `SlabIO.open_prefetch`.
  On reduced q grids, fresh init and restart retain canonical `V_qirr`
  (`16·N_q,irr·μ_canonical²/P`, then packed `μ_packed²/P`) without materializing
  full-zone `V`; all-q finite/reciprocity checks stream fixed-width panels
  (`2·16·B·μ_canonical²/P`).

## What the closed forms cannot see

### The compiled check

At `runtime.aot_memory.check_chunk` sites, the closed form proposes a chunk, the
check compiles it to read `compiled_new_bytes` (plus donated carries, queried
native scratch, or lookahead outputs), and takes the **max across ranks** so all
ranks agree (preventing silent collective hangs). If over room, it corrects the
slope once — `per_unit = max(per_unit, (compiled − fixed)/chunk)` — solves the
new chunk, and recompiles once (at minimum chunk or second failure, warns and
runs).

| stage | chunk | compiled figure available | what it misses (priced elsewhere) |
|---|---|---|---|
| response direct stream (`gw.response_bank`) | samples per group | yes: temporaries | donated carry, mode 11 split-arm scratch (`chi0_kconv_scratch`) |
| Σ τ window (`gw.mpa.sigma.SynthesisTau.admit`) | row pass | yes: first window executable | synthesis GEMM native workspace, mode 7 scratch `S_7` (added) |
| ζ μ batch (`gw.isdf_fitting`, route G) | centroids per owner | yes: batch executable (reused) | lookahead batch rows (added) |

The direct stream's group fits the tangential capacity ledger plus this check
(carry + larger of stream and line-selection phases).

### A module larger than the device {#module-does-not-fit}

XLA HLO rematerialization is disabled globally (`runtime.set_default_env` merges
`--xla_disable_hlo_passes=rematerialization` into `XLA_FLAGS`): it changes
nothing on fitting modules and can stall compilation for hours on oversized
ones. Instead, `runtime.aot_memory.refuse_over_device` checks every compiled
module once at first execution (not at compile, so planners may probe oversized
candidates) on GPU legs with readable card total, stopping before allocation if
`temp + arguments + outputs − aliased > device_total_bytes`:

```text
GATE xla_rematerialization: REFUSED module '<name>': its compiled buffers
need 137.04 GB per device (temp 125.49 + arguments 11.55 + outputs 0.22
- aliased 0.22), and the device has 85.09 GB.  …
```

This checks against card total (not `B`; modules between `B` and card total warn
under `admit`).

### What compiled statistics miss

Compiled stats track XLA's internal buffers (capturing latency-hiding scheduler
growth that closed forms miss, matching measured pool peaks to within `< 1 MB`
for small dispatch args), but do **not** see allocations outside the pool: CUDA
contexts, NCCL communicators, library handles, mathdx modules, and cuSOLVERMp
contexts (`~2.65–4.7 GB/rank`, covered by `O` and `φ` in [§ Budget](#budget)).

### Native handlers

- **CUDA k-convolution (`mathdx`):** zero device workspace beyond shared memory
  except split-arm scratch in modes 7, 8, and 11 (from XLA's scratch allocator,
  [kconv](kconv.md#tiles)).
- **ROCm k-minor mode 4:** split plan with output layout 1 adds one queried
  buffer (`lrx_kminor_workspace_bytes_rocm`, parsed from the compiled local
  shape); layout 0 and mode 5 need none. Missing query symbols refuse by name.
  Executable totals add `max(kminor_scratch, xla_fft_scratch)` since calls run
  serially; wide ROCm LU and general Fourier arenas are explicit executable
  outputs ([§ Pricing coverage limits](#pricing-coverage)).
- **CPU `gw_conv`:** reuses a host arena of `16·N_k·m_x·m_y` bytes plus
  per-thread compact chunks outside XLA.

## Communication cost model

`gw/comm_model.py` models one collective moving `V` bytes/rank among `n_peers`
peers as `T = α₀ + α_peer·n_peers + V / β` (`gw.comm_model.MACHINES`,
calibrated for Perlmutter / Frontier / Frontera). It is diagnostic only; route-G
receipts compare batch collectives against
`min_efficient_payload(n_peers) = 4·β·(α₀ + α_peer·n_peers)` (20% latency share).

## Planning a run

0. **Offline (`gw.stage_inventory`, `common.memory_plan`):** `minimum_p(deck)`
   prices every GN-PPM and shared tangential stage per rank in seconds using the
   runtime's own formulas (`plan_zeta_route_g`, `dyson_route_prices`,
   `sigma_row_plan`, `select_subtile_2d_grid`, `density_band_chunk`), matching
   measured peaks within `0.80–1.22×` across `P = 4..36` tests. Both GPU and
   Host-RAM ceilings are enforced automatically via Class I 2D sub-tile `"axis"`
   and Class II 1-$q$ donated solvers + Tier-3 disk spills
   ([scaling ceiling table](execution_taxonomy.md#scaling-ceiling)). Tangential
   `Σ(τ)` places pole factors via `mpa.sigma.tangential_panel_route` (replicated
   axis `2·16·Q·μ·n_s·K/√P` if it fits, else 2-D face `32·Q·μ·n_s·K/P`), with
   window peak `~11.3` parent tiles `16·b·μ²/P`.
1. **Budget:** leave `memory_per_device_gb = 0` for the model's `B`, or set
   lower to cap it.
2. **Mesh:** use a square mesh (`P = p²`) and price padded carriers. Leading
   face terms fall as `1/P`; q-owner factors stop at `ceil(Q/P) = 1`; unsplit
   `1×1` axis copies scale as `1/√P`, while GPU Class I 2D sub-tile `"axis"`
   restores strict `O(1)` scaling in `P` and `Q`.
3. **Read the receipts** in `gwjax.out`: `MEMORY & ROUTING PLAN`, `ISDF μ-batch
   plan`, `Resident ψ`, and the `layout` row (`axis (N_μxN_ν sub-tiles, ...)` vs
   `face (SUMMA, ...)`).
4. **Over-budget warning / banner:** follow the banner's estimated minimum `P`
   or add memory per device. Route-G auto-cascades Tier 1 → 2 → 3 and V_q
   auto-switches to 1-$q$ host/disk streaming before warning.
5. **Compare with the run:** `MAJOR-STAGE DEVICE AND HOST MEMORY` reports per-stage
   device peak, price, `γ = peak/price`, host peak, and host `rise`. Investigate
   `γ > 1`. Note device prices do not bound host RSS (`gw.stage_inventory.host_bytes`
   estimates ZStore + ~9 GB/rank baseline).

<a id="receipts"></a>
## The per-stage receipt

Every `common.timing` section tracks `lxkit.memory`. A planner books its price
with `memory.book(price, stage=...)` (or tangential `reserve(..., runs_in=...)`),
printing one rank-0 line:

```text
memory <stage>: priced P (operands a, xla b, vendor c, outside d) | measured M | γ g
```

with `γ = measured / priced` (gate: `1/1.3 ≤ γ ≤ 1`). Production reads the
allocator at section boundaries with zero waits:
- `LORRAX_MEMORY_RECEIPTS=calibrate`: waits at entry/exit of priced stages and
  reads every section.
- `LORRAX_MEMORY_STRICT=1`: adds the unpriced-row census (`GATE memory_unpriced`).
- `LORRAX_MEMORY_TRACE=<path>`: appends JSONL per closed section without waits
  (`lxkit.memory_residuals`).

Incremental prices (`priced(..., increment=True)`) fold entry `bytes_in_use`
into `operands`. Per-leg `peak_reader` uses CUDA `CU_MEMPOOL_ATTR_USED_MEM_HIGH`
(reset per section, exact), ROCm BFC `peak_bytes_in_use` (exact on first raise,
else polled lower bound `>=M`), or CPU live arrays (`live M`). Host peaks read
`getrusage(RUSAGE_SELF).ru_maxrss` (monotone max across ranks, paired with
per-stage `rise`).

## Large-band matrix-element sweeps

The shared kinetic, ionic, and dipole sweep (`common/mtxel_sweep.py`)
distributes the G contraction across all ranks into an x/y band-block matrix,
streaming interleaved row panels of width `t` through the band-block
reduce-scatter. For k tile `K`, `c` components, and local row-panel width `t`,
the partial and reorder cost `2·K·c·p_x·t·nb·16` bytes (balanced within
`TILE_BYTES`, floor `t = 1`). A zero-filled gather builds only the current bra
panel (never padding a second whole G-slab WFN), and compiled analysis covers
any padded output shard beside its crop. The full requested `nk·c·nb²/P` output
and loaded WFN sphere remain resident in memory.
