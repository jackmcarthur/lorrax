# Design decisions

Dated, binding rulings from the code owner, newest first. **These override older prose anywhere in the tree**,
including pages in the [register](../index.md#register). Only active rulings appear here (git history is the
archive); deck keys and defaults live in the [input reference](../input_reference.md).

## 2026-11-11 — Bispinor charge takes two-component density; current takes Pauli current {#pauli-four-current}

Every charge vertex (Hartree, charge $\zeta$, $\Pi_{00}$, $W_C$, $\Sigma^{CC}$, $q\to 0$ charge head) takes
$\psi_L^\dagger\psi_L$ (two-spinor `dipole.h5`). Every current vertex ($\boldsymbol\alpha\cdot\mathbf A$, current
$\zeta$, bare/screened TT, CT/TC) takes $[\psi_L; (\alpha_{\rm FS}/2)\boldsymbol\sigma\cdot\mathbf p\,\psi_L]$,
yielding the conserved Pauli current ([theory](../theory/bispinor-gw.md#carrier)). Stamp
`pauli_charge_rkb_current_v1`; other carriers refuse. *Why:* relativistic PPs already carry screened-atom
Darwin/spin-orbit terms; four-component charge double-counts valence–valence Darwin/SSO.

## 2026-10-23 — SLATE removed; ROCm LU is one-device within room {#no-slate}

LORRAX has no SLATE backend (`slate` refuses). Distributed libraries are ScaLAPACK (CPU), cuSOLVERMp (CUDA;
single unified context — see [`distrib_la`](../services/distrib_la.md#capacity-route)), and ELPA (ROCm `eigh`);
Cholesky beyond cuSOLVERMp is `native2d`. ROCm LU runs single-GCD `one_device` within room and falls back to
`native2d` global partial-pivot LU beyond room; `src/ffi/cpp/mesh/` (`MeshCtx`) retains the mesh context.

## 2026-10-20 — One q→0 head prescription; `no_local_fields` deleted {#one-head}

The head is the folded head (`head_correction = full`): direct head plus GW-mesh wing fold through $W(\Gamma)$ on
metals and insulators (`off` is debug-only for CD, TD-aGW SPM, and convergence checks). On
`bispinor_gw = full_tangential`, `full` is the direct sector head; `bare_transverse` folds charge identically to
scalar runs. Dropping local fields omits $v\cdot\Delta(1/\varepsilon_M)$ and is unphysical.

## 2026-10-14 — Six `compute_mode` values (MPA removed); `gw.cd` is the sole CD route

`compute_mode` takes exactly six values: `x_only`, `cohsex`, `gn_ppm`, `hl_ppm`, `cd`, `tangential` (`mpa` refuses
with `GATE compute_mode_mpa_removed`; `sigma_w_model` and `sigma_frequency_integration` are retired).
`compute_mode = cd` (`gw.cd`) is LORRAX's only CD route: one-shot only (`qp_solver != self_consistent`),
`screening_diagrams = w_rpa`, `head_correction = off`, single $\eta$, `use_band_extrapolation = false`, no
`write_w`/`write_poles`, streaming $W(z)$ in `runtime.tiles` chunks into the dynamic-$\Sigma$ finalizer.

## 2026-10-08 — One memory rule sets device budget and pool {#headroom}

`lxkit.memory.resolve` computes device budget $B$ from card total $M$, `lxkit.legs` reserve, outside-pool allowance
(incl. `_peer_outside_bytes` and unified CUDA context accounting — [memory model](memory-model.md#rule)), and
`runtime.pool_fraction`. Positive `memory_per_device_gb` can only lower $B$; startup probes warn, never route
([memory model](memory-model.md#budget)).

## 2026-10-08 — XLA is the reference path; vendor routes stay only where they pay {#xla-reference}

XLA is the reference on every leg. A vendor kernel or library stays only when $\ge 2\times$ faster on a production
stage or decisive on memory, behind one service, gated against XLA on the same device. Detect legs via
`device_vendor` (never `"gpu"`). Mathdx `kconv` is CUDA default ([kconv](kconv.md#why-fused)); gaps lacking
plain-XLA routes live in [FFI layer](ffi_layout.md#kernel-operations).

## 2026-10-01..05 — Frozen per-round shapes & placed-table scan loops {#fixed-round-shapes}

<a id="scan-pass-loops"></a>
Per-round and per-SC-map shapes freeze before round 0 (`parent_rounds`), padding the final round behind `real` with
inert zeros; only the TRS-odd partner pencil grows in SC map 0 and freezes from map 1. Row-pass and tile loops run
as one `jax.lax.scan` over barriered `DeviceLoadTables` (`gw.subtile_stream`, `distrib_la.panel_matmul`), never
unrolled Python loops or HLO literals.

## 2026-10-01 — Dense per-q LA runs local or full-mesh, never sub-mesh; routing is automatic {#no-sub-mesh}

Batched per-$q$ dense solves have two plans: **local** (`ROUTE_BATCH_RESHARD`, whole matrices on each rank's batch
slice) or **full-mesh distributed** across all $P$ ranks (cuSOLVERMp, ScaLAPACK, ELPA, `native2d`) — zero
sub-meshes (`MPI_Comm_split`). The `linalg` deck key is retired and refused; `distrib_la.plan.decide_route` chooses
automatically from device room, matrix size, and utilization ([memory model § routes](memory-model.md#routes)).

## 2026-10-01 — Use every QE symmetry operation; TRS is measured {#all-qe-symmetries}

WFNs keep every unitary and antiunitary QE operation (`symmetry_maps.qe_schema` reads `t_rev` from
`data-file-schema.xml`); decks never require `no_t_rev`/`nosym`. Standalone TRS (`wfn.trs_holds`) is measured,
never assumed (`symmetry_maps.QgridTrsPolicy(trs_measured)`); missing schema logs `SYMMETRY PROVENANCE WARNING`
([inputs from DFT](../preprocessing.md#magnetic)).

## 2026-10-01 — A memory price over budget warns; it never refuses {#warn-not-refuse}

No planner refuses on a memory price or tile budget. Over budget, `lxkit.memory.admit` emits one `RuntimeWarning`
(or shortfall banner with minimum `P`), takes the smallest candidate, and runs. Correctness gates (e.g.
`GATE tangential_gram_valid`) still refuse.

## 2026-09-30 — Streamed loops take one fixed tile; caps are bucketed {#fixed-tile}

Streamed loops size chunks from shapes against `runtime.tiles.TILE_BYTES` (`tile_units`), independent of free
memory ([memory model](memory-model.md#budget)). Compile-safe caps use `runtime.tiles.static_cap_bytes`; live-room
caps use power-of-2 bucketed `lxkit.memory.room_cap_bytes` (never raw `memory.room()` in compiled keys). Two
budget-following sizes exist by design: `response_group_size` and `htransform` Galerkin fits.

## 2026-09-30 — W is built on irreducible q and unfolded on load {#w-parents}

Screened $W$ is formed on irreducible $q$-parents and unfolded on `kconv` load (modes 7, 8, 9). No full-$q$
$W(\tau)$ or pole table is materialized; restart `W0_qmunu` stores $q$-parents and BSE unfolds on load.

## 2026-09-29 — Production GW is full-frequency QSGW with tangential W {#production-gw-route}

Production GW is `compute_mode = tangential` (TOML `[gw] frequency_dependence = "tangential"`),
`qp_solver = self_consistent` (GN-PPM is comparison-only and refuses metals). One band count serves $\chi_0$ and
$\Sigma$ with pooled `spectral_shell` band extrapolation ([production QSGW](../how-to/production-qsgw.md)).

## 2026-09-25..29 — Velocity current vertex, in-memory quadrature & deterministic Fourier plan {#current-vertex-q0}

- **Current vertex:** exclusively $v = i[H, r]$ from `dipole.h5` (no finite-$q$ $\Gamma_{\rm NL}$ planned).
- **Quadrature rules:** computed in memory per run; never cached on disk ([Σ quadrature](../theory/sigma-quadrature-problem.md)).
- **GEMM vs FFT:** `LocalFourierPlan` (`common.fourier_plan.GEMM_CROSSOVER`) picks GEMM vs FFT per axis
  deterministically by device kind (CPU/unknown always FFT; zero autotuning — [LocalFourierPlan](ffi_layout.md#local-fourier-plan-localfourierplan)).

## 2026-09-24 — One memory path per stage {#one-memory-path}

Stages tile/stream one canonical layout rather than maintaining low/high-memory forks:
- **$\psi$ carrier (`ParentGreenCarrier`):** permanent `1× psi_parent` (`psi_nmu` at `P(None,'x',None,'y')`) on
  square non-bispinor meshes (`to_transpose_partner` on demand; `2×` bispinor/non-square); `low_mem_bands` refuses.
- **Class I contractions:** 3-branch cascade — `1×1 axis` when resident fits,
  else 2D $(\mu_b,\nu_c)$ sub-tile `"axis"` (`gw.subtile_stream.select_subtile_2d_grid`,
  applying the `n_tau_eff` SUMMA crossover to `"face"` `distrib_la.panel_matmul`
  where `"face"` fallback is reachable and disabling it on mandatory sub-tile
  routes), else `select_finest_subtile_grid` on tight room (falling back to
  SUMMA `"face"` only when neither axis can split or on CPU; never an OOM `1×1` pass).
- **Class II solves:** stream via `QStore`/`staged_q_sweep` (`choose_q_batch_width` collapsing to 1-$q$ donated
  2D-face solves) with `F`-vacation (`vacate_psi_faces_for_class2`) when tight.

## 2026-09-01..18 — Headless tangential SC, raw parents, covariant transport, orbits & padding

- **Headless tangential SC & COHSEX:** `compute_mode = tangential`, `qp_solver = self_consistent`,
  `head_correction = off` warns (`warn_headless_tangential_self_consistency`) while keeping
  `GATE tangential_gram_valid` armed; ordered insulators/metals support `head_correction = full`
  ([metal head](../theory/metal-q0-head.md#5-limits-of-the-model)). Bispinor static COHSEX defaults to
  `head_correction = full` ([four-current wiring](four_current_wiring.md)).
- **Raw-parent carrier & covariant transport:** `Wavefunctions` holds no full-$k$ copies; Green GEMMs contract raw
  parents; four-spinors transform with $\mathrm{diag}(U_2, \det(S)U_2)$, Lorentz blocks with $\Lambda\otimes\Lambda$,
  TT Ward contact subtracted on $q$-IBZ before Dyson, and $\Gamma$ photon completion averaged over the little group.
- **Orbit-packed in memory, canonical on disk:** GW centroid axes use `PackedCentroidBasis` for rank-local symmetry
  actions; file boundaries convert to logical order; non-closed sets warn and use `SymMaps.trivial_view()`.
  `isdf.cplus.factor_from_eigh` excludes pad modes by eigenvector pad-weight.
- **Single padding owner:** `runtime.padding` (`pad_axis`, `PaddedAxis` receipts) owns all mesh divisibility
  padding and stripping ([padding](padding.md)); ad-hoc `% p_x`/`% p_y` is banned.

## 2026-07-30..08-18 — SlabIO transport, TRS veto, ζ chunk, square meshes & D10

- **$\zeta$ chunk & screening:** fixed `gw_config.AUTOMATIC_BAND_CHUNK_SIZE` (`band_chunk_size` refuses);
  minimax is the sole screening engine (the `screening_method` deck key itself is retired and refuses at parse time in `runtime.renames`, as does `ctsp`); LR cutoff owned by `bse.vq_interp.lr_fit_degrees`;
  `bse/bse_io.py` is a compatibility facade.
- **SlabIO & Lustre striping:** one transport per geometry (`_SerialBackend` on single-process emulated CPU only;
  MPI PHDF5 required at `P > 1`, zero allgather fallback — [`slab_io.md`](slab_io.md#tiers-history)); callers pass
  logical shapes and `expected_bytes=` for deterministic Lustre prestriping; `SlabIO` owns clipping and error sync.
- **TRS veto:** forbids folding $k$-grid FFT convolutions ($\chi_0$, $W$, $\Sigma$) via TRS while allowing TRS for
  density, IBZ SC updates, matrix elements, and WFN unfolds via `symmetry_maps`.
- **Square meshes & D10 `ngkmax`:** perfect-square `P = p²` only (non-square refuses); per-$k$ kernels take fixed
  `(n_k, ngkmax, 3)` $G$ tables + masks for single-shape compilation; no $N_\mu^2$-class object may be required to
  fit on one rank at large $P$.
