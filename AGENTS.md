# LORRAX Agent Guide

**LORRAX** (**Lo**w-scaling **R**eal-space **R**eal-**A**xis e**X**cited state package) is a multi-GPU / multi-CPU
JAX GW and BSE code with ISDF compression. The GW driver is **GWJAX** (`gw.gw_jax` / `lorrax gw`).

> [!IMPORTANT]
> **Startup Read (2 files only before editing Python or C++):**
> 1. **This file (`AGENTS.md`)** — 4-Class execution paradigm, crossover discipline, and non-obvious invariants.
> 2. **[`docs/dev/QUALITY_PATTERNS.md`](docs/dev/QUALITY_PATTERNS.md)** — LORRAX runtime traps, GPU data-movement micro-patterns, and the 10 systemic bug classes ([`#systemic-bug-classes`](docs/dev/QUALITY_PATTERNS.md#systemic-bug-classes)).

| Documentation Tier | Authoritative For |
|---|---|
| `manual/docs/` ([`llms.txt`](manual/docs/llms.txt)) | **LORRAX 1.0 user UX** (TOML `lorrax.in`, `lorrax <subcommand>`, defaults, tutorials), **`bse_ladder` (`w_bse`) theory** ([`ladder-w.md`](manual/docs/theory/ladder-w.md)), and **`lxkit` public service API** ([`lxkit.md`](manual/docs/developers/lxkit.md)). |
| `docs/theory/` + [`self_consistency.md`](docs/self_consistency.md) + [`orbital_magnetization_THEORY.md`](src/psp/orbital_magnetization_THEORY.md) | **Agent physics/math implementation** (sign conventions, BGW parity traps, antiunitary spinor phases, 4c bispinor, TD-aGW, metals $\chi_{\rm FS}$/Form A/wings, on-shell $\Sigma_c$ slot swaps, quadrature proofs — **not** subsumed by `manual/docs/`). |
| `docs/architecture/` + `docs/services/` + `docs/dev/` | **Sharding, FFI, CUDA/ROCm quirks, memory floors, SlabIO, open v1.1 seams ([`open_seams.md`](docs/architecture/open_seams.md)), and `GATE` contracts.** |

| Task | Authoritative Owner |
|---|---|
| Memory budget, 4-Class taxonomy, 3-Tier offload & scaling floors | [`memory-model.md`](docs/architecture/memory-model.md) |
| Class I GW kernels, tangential screening, QSGW & rank cuts | [`tangential_model.md`](docs/architecture/tangential_model.md) · [`fractional_chi0_response_face.md`](docs/architecture/fractional_chi0_response_face.md) · [`self_consistency.md`](docs/self_consistency.md) · [`rank_truncation_policy.md`](docs/architecture/rank_truncation_policy.md) |
| Dense LA, SUMMA/CholQR2, cuSOLVERMp/ELPA & Shardy invariants | [`dense_linear_algebra.md`](docs/architecture/dense_linear_algebra.md) · [`distrib_la.md`](docs/services/distrib_la.md) |
| Sharded HDF5, rank-local scratch, async I/O & PJRT sync/strips | [`slab_io.md`](docs/architecture/slab_io.md) · [`host_device_sync.md`](docs/architecture/host_device_sync.md) |
| Symmetry, TRS, magnetic SOC & unfolds | [`symmetry_maps.md`](docs/services/symmetry_maps.md) · [`symmetry_register.md`](docs/architecture/symmetry_register.md) · [`symmetry.md`](docs/theory/symmetry.md) |
| Native FFI targets, k-convolutions, NVRTC/XLA compile & padding | [`ffi_layout.md`](docs/architecture/ffi_layout.md) · [`kconv.md`](docs/architecture/kconv.md) · [`compilation.md`](docs/architecture/compilation.md) · [`padding.md`](docs/architecture/padding.md) |
| Determinism, testing & pre-push gates | [`determinism.md`](docs/architecture/determinism.md) · [`contributing.md`](docs/contributing.md) · [`tests/stress/README.md`](tests/stress/README.md) |
| Module layers, binding rulings, open seams & bug-class checklist | [`layers.md`](docs/architecture/layers.md) · [`decisions.md`](docs/architecture/decisions.md) · [`open_seams.md`](docs/architecture/open_seams.md) · [`QUALITY_PATTERNS.md`](docs/dev/QUALITY_PATTERNS.md) |
| Drivers, install/launch, decks, physics & full topic register | [`docs/index.md#register`](docs/index.md#register) |

## 1. The 4-Class Operation Taxonomy

Every production kernel runs on a perfect-square 2D process mesh (`P = p²`, axes `('x', 'y')`, 1 rank/GPU;
non-square `P` refuses in `common.collectives.resolve_mesh`). Never materialize an $O(N_\mu^2)$ object on `< P` ranks.

| Class | Operations | Governing Memory Floor & Streaming Primitive |
|---|---|---|
| **I — $(\mu,\nu)$-tiled convolutions** | `chi0(τ)`, `Sigma_c`, ISDF `C_q` ($k$/$q$/$\omega$-coupled) | `1× psi_parent` on square non-bispinor (`gw.subtile_stream.is_psi_nmu_sharding`; `2×` bispinor/non-square); 2D $(\mu_b,\nu_c)$ sub-tile `"axis"` (`select_subtile_2d_grid`) or SUMMA `"face"` (`distrib_la.panel_matmul`); `kconv` unfolds IBZ $q$ on load. |
| **II — $q$-parallel $(\mu,\nu)$ dense LA** | `C_q^+`, $V_q^{\pm 1/2}$, Dyson, tangential pole fit | Single $(\mu,\nu)$-tile floor ($M = 16 N_\mu^2/P$, e.g. $3M + \text{lu\_ws}$ CUDA donated Dyson) + 3-tier offload (`QStore`, `staged_q_sweep`, `QHostSpill`/`QDiskSpill`, `SlabIO`, `RankLocalScratchFile`) + `F`-vacation (`vacate_psi_faces_for_class2`). |
| **III — $G$-vector / WFN-bearing** | `WFN.h5`, $\psi(\mathbf{G})$, $\zeta(\mathbf{G})$, $V_q$, `onebody.h5` | Bounded $G$/$k$-slabs only (`ZStore`/`ZDiskSpill`, `gw.v_q_g_flat`, `WfnLoader`/`ZetaLoader`); never materialize monolithic $N_G \cdot N_\mu$ on GPU. |
| **IV — Other drivers** | `BSE`, `htransform`, `exciton_bands`, `downfold`, `centroid` | **BSE cannot spill $W_R(R,\mu,\nu)$ over $q/R$** — every Davidson/Haydock matvec needs all $R$ for $k$-FFT convolution (see [`memory-model.md#class-4-drivers`](docs/architecture/memory-model.md#class-4-drivers) for all 4 drivers' floors). |

- **Tier-1 GPU / Tier-2 Host zero-tax mandate:** disk, sub-tile, and async staging must never tax runs that fit in
  HBM or Host RAM; gate via `common.stage_plan.choose_q_tier`, `gw._screening_plan.screening_host_staging_plan`, and
  `isdf.zeta_mubatch.ZetaG._use_2gemm_face`. `[gw] write_zeta = false` (INI: `write_zeta_file = false`) embeds `W0_lr_bare` in `tmp/interactions.h5`.
- **Measured program admission:** closed forms only propose; compiled executables admit via `lxkit.memory.admit`
  (warns with minimum `P`, never refuses — [`memory-model.md#measured`](docs/architecture/memory-model.md#measured)).

## 2. Small→Large Crossover & Decision-Tree Discipline

- **Default `chunk = 1`:** never invent multi-level chunking when 1 slab saturates SMs/CUs at production $N_\mu$
  (`_leading_subspace_face_kernel` always runs `b = 1`). Strictly **two exemptions** permit `chunk > 1`:
  - **Exemption A — Shared-work amortization:** never split a shared axis across passes (e.g., 1-pass `chi0(τ)`
    frequency sweep in `gw.response_bank` draining to GPU or `StreamedBank("host"|"file")`).
  - **Exemption B — Small-matrix `ROUTE_BATCH_RESHARD`:** `common.stage_plan.choose_q_batch_width` and
    `distrib_la.plan.decide_route` batch local solves when matrices fit comfortably, collapsing to `1` once one matrix
    saturates or overflows.
- **Do NOT design around `ROUTE_BATCH_RESHARD`:** scale production Class II solves on the 2D distributed face ([`dense_linear_algebra.md#2-layouts-and-the-moves-between-them`](docs/architecture/dense_linear_algebra.md#2-layouts-and-the-moves-between-them)).
- **Single owning function per seam:** delegate every route, tier, and grid choice to its owning function in
  [`memory-model.md#decision-seams`](docs/architecture/memory-model.md#decision-seams) — zero magic fractions or duplicate heuristics.

## 3. Non-Obvious Invariants

- **Physics & Symmetry:**
  - **TRS is *measured*, never assumed:** `symmetry_maps.QgridTrsPolicy(trs_measured)` (required arg) is a no-op on
    TRS-breaking magnets; static $\omega=0$ TRIM $\Theta$-projection is disabled when `trs_measured = False` so no
    symmetry is fabricated on magnets ([`symmetry.md#5-interpolation-vectors-and-the-q-axis`](docs/theory/symmetry.md#5-interpolation-vectors-and-the-q-axis)).
    Bare charge reciprocity $V_{-q} = V_q^*$ is conjugation-equivariance (independent of TRS) and stays armed on
    ferromagnets. Complex-$\tau$ TRS acts as pair-transpose $W^T$, **not** $\mathrm{Re}\,W$.
  - **Orbits, multiplets & spectra:** centroids obey real-space point-group orbits (`PackedCentroidBasis`); close
    boundary multiplets downward (`isdf.cplus`, `gw.tangential_reduction`); route every unfold through
    `symmetry_maps.SymMaps`; handle time-reversal indices explicitly and never clip or nearest-map an unmapped $k$
    (a silently wrong partner passes norm checks while corrupting physics); guard $q=\Gamma$ head–body dynamic range,
    metallic Fermi-surface cancellation, and pole passivity (`gw.tangential_gates`).
  - **Physics reporting:** do not blame residuals on ISDF rank without evidence — a LORRAX-vs-BGW difference that
    plateaus as centroid count grows is a convention or algorithm bug, not basis error.
- **Dense-LA Meta, Loops & Shardy:** Follow [`dense_linear_algebra.md#dense-la-meta`](docs/architecture/dense_linear_algebra.md#dense-la-meta)
  and [`#shardy-invariants`](docs/architecture/dense_linear_algebra.md#shardy-invariants) — prefer CholQR2/sCholQR3,
  Lanczos/rSVD/thin-$r$, single-pass $V^{\pm 1/2}$, and relabeled LU `mb <= 1020`; wrap 2D reshards/transposes inside
  `shard_map` (`common.collectives.transpose_xy`) against silent Shardy $P$-fold replication. Loops inside jit are
  `lax.scan`/`lax.while_loop` inside `shard_map` (Python-unrolling keeps one unsharded slot per trip alive); never
  carry large accumulators through `lax.cond` inside a loop.
- **Async I/O & Determinism ([`slab_io.md`](docs/architecture/slab_io.md), [`determinism.md`](docs/architecture/determinism.md)):**
  - Two distinct async models: pure-POSIX/NumPy worker pools (`RankLocalScratchFile`, `StreamedBank`, `SlabPrefetcher`,
    `_ContigMultiDatasetWriter`) never call JAX/NCCL/MPI/PHDF5 off the main thread; `file_io._slab_io_ffi._CollectiveLane` (`_LANE`)
    compiles on the main thread and runs pre-compiled collective PHDF5/MPI-IO FFI on one serialized background lane
    (requiring `MPI_THREAD_MULTIPLE`). Cap rank-local Lustre OSTs via `max(1, min(4, 256 // P))`.
  - Accumulate distributed Grams via `lxkit.ordered_psum` and `common.collectives.broadcast_from_process` any local
    `eigh` feeding `P()`; all 10 I/O, host-transfer, compile, and consensus bug classes (plus AST vs unit/stress
    coverage) live in [`QUALITY_PATTERNS.md#systemic-bug-classes`](docs/dev/QUALITY_PATTERNS.md#systemic-bug-classes).
- **Vendor Boundary & Refusals:** Seal `jax._src.*` hooks and CUDA/ROCm quirks inside `lxkit`, `distrib_la`, `ffi`,
  and `common.jax_compile_cache` (detect legs via `device_vendor`, never `platform == "cuda"`). Fail closed with
  `GATE <id>` (`got:`/`want:`/`why:` + fix), print `RUNTIME HEALTH` (`common.runtime_health`, emitted on every
  `ProductionReport` driver), NaN-poison both `W` and `Q` on `info != 0`, and never ship silent $0.1\times$ fallbacks.
- **FFTs, Layers & Renaming:** Route $k$-convolutions through `ffi.fft` ([`kconv.md#router`](docs/architecture/kconv.md#router))
  and spatial transforms through `LocalFourierPlan`/`SphereBoxPlan`/`common.fft_helpers` (never raw `jnp.fft.*`); keep
  `k`/`q` as flat leading axes. Imports run downhill L1 → L2 → L3 ([`layers.md`](docs/architecture/layers.md); services
  top-level only). GW/TD/CLI/HDF5 renames live in `src/runtime/renames.py`, while TOML (`src/common/deck_toml.py`),
  downfold (`src/gw/downfold_config.py`), and BSE (`src/bse/bse_deck.py`) also own section-local retirement tables
  (all cross-linked in [`docs/dev/renaming.md`](docs/dev/renaming.md)).

## 4. Verification & Pre-Commit

- **Login node:** `bash tools/release_check.sh` runs all auto-discovered `tools/lint/test_*.py` suites, `pyflakes`,
  `input_reference.md` drift, and repo hygiene checks.
- **Compute node (`P = 4` mandatory for GPU/physics):** `tests/hsuite` (judge by all 4 ranks' logs & artifacts, never
  `rc = 0`); targeted unit tests live in `tests/`.
- **Opt-in stress monitor:** run [`tests/stress/README.md`](tests/stress/README.md) after major
  `distrib_la`/`lxkit.memory`/`SlabIO`/tiling/cache changes or pre-release; never blindly re-baseline over a regression.
- **Pre-commit:** pass `tools/release_check.sh` (plus `P = 4` `tests/hsuite` for driver/physics edits) and cite the
  evidence path ([`docs/contributing.md#the-test-suite`](docs/contributing.md#the-test-suite)).

## 5. Code Standards Audit Protocol (4-Gate Review)

When asked for a **code standards audit** (or before shipping any nontrivial branch), execute all 4 gates in order:

1. **Mechanical Gate (CPU, 0 ratchet loosenings):** run `bash tools/release_check.sh` (all 33 AST lints, exact
   bidirectional ratchets, `pyflakes`, `input_reference` drift), `pytest tests/unit/test_unit_planner_monotonicity_and_parity.py`,
   and `pytest tests/stress -m stress_cpu` (enforcing `< 8s` 7-regime planner latency). Never loosen a ratchet or
   re-baseline over a regression without fixing root cause.
2. **Diff & Complexity Smell Check (`git diff origin/main..HEAD`):** flag any new env knob, duplicate planner/scratch/I/O
   helper, dynamic `if room < X` branching inside an inner loop, unintended `src/ffi/cpp/` churn, or bloated net LOC.
3. **Fresh Read-Only Adversarial Critic:** spawn an independent read-only review pass over the full diff targeting:
   (a) rank-asymmetric branches or rank-0 writes before collectives (`agree_io_error`, `all_ranks_agree`, `rank0_transaction`),
   (b) `vmap`/`fori_loop` over `lax.cond` (verify lowered HLO, not just Python source),
   (c) unbucketed `@lru_cache` keys, raw `id()` keys, or compile-cardinality spikes, and
   (d) analytical (`memory_plan.py`/`stage_inventory.py`) vs runtime (`choose_*`) drift.
   Classify findings strictly as **P0 / P1 / P2** and fix all P0/P1 before sign-off.
4. **Live GPU `RUNTIME HEALTH` Receipt (for GPU/physics/I/O/tiling edits):** inspect `RUNTIME HEALTH` across **all rank
   logs** (`demotions: 0`, `0 fallbacks`, HBM `<= 1.02 * budget` matching `MEMORY PLAN`, no cold/warm compile-count jump,
   `HEALTH OK`) plus `tests/stress -m stress_gpu` (`0.00 M` HBM leak, `0` extra compiles).
