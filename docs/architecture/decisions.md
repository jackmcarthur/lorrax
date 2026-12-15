# Design decisions

Dated, binding rulings from the code owner, newest first. **These override older
prose anywhere in the tree**, including every page the
[register](../index.md#register) names as an owner. Only active rulings appear
here (git history is the archive). For driver phase invariants and `gw_config`
contracts, see [GW driver and configuration contracts](../dev/gw_config_contracts.md).

## 2026-11-11 — Bispinor charge vertices take the two-component density; current vertices the Pauli current {#pauli-four-current}

**Rule (owner).** Every charge vertex of a bispinor run — Hartree density and
matrix elements, charge ζ, $\Pi_{00}$, $W_C$, $\Sigma^{CC}$, and the $q\to 0$
charge head — takes $\psi_L^\dagger\psi_L$ (large-block carrier $[\psi_L;0]$;
two-spinor `dipole.h5`). Every current vertex — $\boldsymbol\alpha\cdot\mathbf A$,
current ζ, bare/screened TT, CT/TC — takes the raw kinetic-balance lift
$[\psi_L;(\alpha_{\rm FS}/2)\boldsymbol\sigma\cdot\mathbf p\,\psi_L]$, whose
$c\Psi^\dagger\boldsymbol\alpha\Psi$ is the conserved Pauli current
([theory](../theory/bispinor-gw.md#carrier)). Stamp `pauli_charge_rkb_current_v1`;
other carriers refuse.

**Why.** A fully relativistic pseudopotential already carries the screened-atom
Darwin and spin–orbit terms; a four-component charge double-counts valence–valence
Darwin and spin-same-orbit terms (shifting bcc Fe orbital moments by −7 to −9%),
whereas the two-component charge shifts them by exactly 0 at first order while
leaving transverse $\Sigma$ unchanged ($\le 0.004$ meV).

## 2026-10-23 — SLATE is removed; ROCm LU is one device within the room {#no-slate}

**Rule (owner).** LORRAX has no SLATE backend. Distributed libraries are
ScaLAPACK (CPU), cuSOLVERMp (CUDA), and ELPA (ROCm `eigh`); Cholesky beyond
cuSOLVERMp is `native2d`. ROCm LU uses `one_device` when a complete solve fits
`budget_bytes`, falling back to `native2d` global partial-pivot LU beyond that
room. A request for `slate` refuses by name.

**Why.** ELPA outperformed SLATE `5–8×` on ROCm `eigh` (`n = 20k–30k`), and
single-GCD rocSOLVER beat 2×2 SLATE across `n = 8k–28k` while Perlmutter CUDA
never shipped SLATE. The mesh context survives as `src/ffi/cpp/mesh/` (`MeshCtx`).

## 2026-10-20 — One q→0 head prescription; `no_local_fields` is deleted {#one-head}

**Rule (owner).** The head is the folded head (`head_correction = full`): direct
head plus GW-mesh wing fold through $W(\Gamma)$ on metals and insulators. `off`
remains debug-only (CD, TD-aGW SPM, and head-off convergence). On
`bispinor_gw = full_tangential`, `full` is the direct sector head (logged as
"no local-field fold on the four-current bank"); `bare_transverse` folds the
charge carrier identically to scalar runs.

**Why.** Dropping local fields omits $v\cdot\Delta(1/\varepsilon_M)$ (~21 meV on
Si $4^3$); a dial that drops local fields is not a physical prescription.

## 2026-10-14 — Contour deformation is a Σ frequency-integration axis; `gw.cd` is the only CD route

**Rule.** `sigma_frequency_integration = pole_model | contour_deformation` under
`compute_mode = mpa`. `gw.cd` evaluates $\Sigma_c$ on ISDF $W(z)$ from the
tangential bank's response-quadrature $\chi^0$ (`cd_chi0_rule_tolerance`) and
response-bank Dyson pairs, streaming $W$ in `runtime.tiles` chunks into the
shared dynamic-$\Sigma$ finalizer without persisting $W(z)$. `gw.cd` is LORRAX's
only CD implementation (`head_correction != off`, `linalg != local`, band
extrapolation, per-window $\eta$, and `write_w` refuse by name).

## 2026-10-08 — One memory rule sets the device budget and the pool {#headroom}

**Rule (owner).** From card total $M$ and outside-pool bytes $O$ (`3 GB`, plus
`3 GB` under `linalg = distributed`), the budget is
$B = (M - 1.2 O)/(1 + 1.2\varphi)$ ($\varphi = 0.19$) and the XLA pool reserves
$M - 1.2 O_{\max}$ (`lxkit.memory.resolve`, `runtime.pool_fraction`). A positive
`memory_per_device_gb` can only lower $B$ (above $B$, warns and keeps $B$).
Startup readings of outside bytes may warn, never route
([memory model](memory-model.md#budget)).

**Why.** Outside-pool memory is constant across card sizes (`~2.2–2.8 GB`), and
deriving $B$ from card total and deck alone keeps every rank identical.

## 2026-10-08 — XLA is the reference path; a vendor route stays only where it pays {#xla-reference}

**Rule (owner).** XLA is the reference path for every operation on every
platform. A vendor kernel/library stays only when it is $\ge 2\times$ faster on
a production stage or decisive on memory, sits behind one service, and is gated
against XLA on the same device. cuSOLVERMp remains the capacity route for
matrices exceeding one device.

- Detect platform via device vendor (`device_vendor`), never the string `"gpu"`.
- Mathdx k-convolutions remain CUDA default because they cap Σ τ pass scratch
  at $\le 1$ GiB vs `2.5–3.2 GB` on XLA and run `1.7–2.1×` faster
  ([kconv](kconv.md#why-fused)).
- Operations listed under *Gaps* in [FFI layer](ffi_layout.md#kernel-operations)
  still lack a plain-XLA route.

## 2026-10-05 — A per-round program's shape is decided before the first round {#fixed-round-shapes}

**Rule (owner).** Per-round and per-SC-map program shapes and pytree structures
are fixed before round 0 from recipe carriers, deck, $N_\mu$, $n_b$, and
admitted batch width (`parent_rounds`). The final round pads with a repeated
real item behind a `real` count; excess columns stay inert zeros excluded by
the zero-row-safe eigensolver. Only the TRS-odd partner pencil extent grows in
SC map 0 and freezes from map 1 (`round_tables`).

## 2026-10-01 — Per-pass loops are scans over device tables {#scan-pass-loops}

**Rule (owner).** Loops over row passes or tiles run as one `jax.lax.scan` over
a barriered device operand table (`gw.subtile_stream.plan_windows`, `scan_passes`,
`stream_passes`, `window_load`, `distrib_la.panel_matmul`), never an unrolled
Python loop or inline HLO constants. One executable serves every pass regardless
of pass count. *(Remaining exception: scalar tangential parent panels in
`gw.mpa.sigma._tangential_w_synthesis`.)*

## 2026-10-01 — Dense per-q linear algebra runs local or on the full mesh, never on a sub-mesh {#no-sub-mesh}

**Rule (owner).** Batched per-q dense factorizations/eigensolves have strictly
two plans: **local** (whole matrices on each rank's batch slice) or
**distributed** (each matrix distributed across all $P$ ranks via cuSOLVERMp,
ScaLAPACK, ELPA, or `native2d`). No sub-meshes or sub-communicators (`MPI_Comm_split`).
`linalg = local | distributed` selects the plan; under `local`, tangential
parents and W Dyson automatically promote to `distributed` when whole matrices
do not fit (`lxkit.memory.admit`, [memory model § routes](memory-model.md#routes)).

## 2026-10-01 — LORRAX uses every symmetry operation QE reports {#all-qe-symmetries}

**Rule (owner).** WFNs keep every operation QE reports, including antiunitary
(time-reversal-composed) operations; decks never need `no_t_rev`/`nosym`.
`symmetry_maps.qe_schema` reads each operation's `t_rev` bit from the NSCF
`data-file-schema.xml` beside `WFN.h5` (verified against WFN ops and k-rows).
Standalone TRS (`k ↔ −k`) holds only when QE confirms zero `t_rev = 1` ops and
SCF $|M| < 10^{-4}\,\mu_B$/cell (`wfn.trs_holds`). Without a schema, LORRAX logs
`SYMMETRY PROVENANCE WARNING` and treats header ops as unitary
([inputs from DFT](../preprocessing.md#magnetic)).

## 2026-10-01 — A memory price over the budget warns; it never refuses {#warn-not-refuse}

**Rule (owner).** No planner refuses on a memory price or tile budget. Over
budget, `lxkit.memory.admit` emits one `RuntimeWarning` (or a shortfall banner
above physical limits), takes the smallest candidate, and runs. Correctness
gates (e.g. `GATE tangential_gram_valid`) still refuse.

## 2026-09-30 — Streamed loops take one fixed tile sized from their shapes {#fixed-tile}

**Rule (owner).** Streamed loops size chunks from shapes alone to fit
`runtime.tiles.TILE_BYTES = 1 GiB` (`tile_units`), independent of rank-local
free memory or `memory_per_device_gb` ([memory model](memory-model.md#budget)).
When a budget-scaled cap is needed near compile/trace boundaries with zero
collectives, use `runtime.tiles.static_cap_bytes` (reads fixed deck budget only,
power-of-2 bucketed); when a runtime cap scales with agreed live device room,
use `lxkit.memory.room_cap_bytes` (power-of-2 bucketed, never raw `int(frac * room)`
in compiled cache keys; `test_wave32_canonical_guards_lint.py` Rules 10A/10B.2/10C.2).
Under `linalg = local`, response-bank per-parent dense stages take at least one
layer of $P$ parents (`response_bank.parent_span`). Two budget-following sizes
exist by design: tangential response sample groups (`response_group_size`) and
htransform Galerkin fits. *(Remaining legacy planners sizing from
`memory_per_device_gb`: `plan_zeta_route_g` batch/G-tile, tangential W panels,
`mixed_basis_pair_convolution`, `bse_nontda` dense col chunk, `tangential_head`
Γ GEMM, `plane_wave_screening`.)*

## 2026-09-30 — W is built on the irreducible q and unfolded on the kernel's load {#w-parents}

**Rule (owner).** Screened $W$ is formed on irreducible $q$-parents and unfolded
to the full $q$-grid on k-convolution load (`make_kfft_klead_unfold` mode 9,
`make_kconv_klead_unfold` mode 7, `make_kconv_lorentz_unfold` mode 8). No
full-$q$ $W(\tau)$ or pole table is materialized; restart `W0_qmunu` stores $q$
parents with unfold tables and BSE unfolds on load.

## 2026-09-29 — Production GW is full-frequency QSGW with the tangential W {#production-gw-route}

**Rule (owner).** Production GW is `compute_mode = mpa`,
`sigma_w_model = tangential`, `qp_solver = self_consistent` (GN-PPM is a
comparison route and refuses metals). One band count serves $\chi_0$ and $\Sigma$
with pooled `spectral_shell` band extrapolation. Controllable (~1 meV) and
systematic error budgets are reported separately
([production QSGW](../how-to/production-qsgw.md)).

## 2026-09-29 — The current vertex is the q = 0 velocity operator {#current-vertex-q0}

**Rule (owner).** The current vertex is exclusively the $q\to 0$ velocity
$v = i[H, r]$ from `dipole.h5`; no finite-$q$ nonlocal transfer vertex
$\Gamma_{\rm NL}(k, q)$ is planned.

## 2026-09-28 — No quadrature rule is stored across runs

**Rule (owner).** Every run computes its own quadrature rules in memory; no
minimax or Σ quadrature rule is cached on disk across runs
([Σ quadrature §10](../theory/sigma-quadrature-problem.md)).

## 2026-09-25 — GEMM or FFT per axis is decided by measurement, per device

**Rule (owner).** `LocalFourierPlan` (`common.fourier_plan.GEMM_CROSSOVER`)
selects GEMM vs FFT per axis deterministically by device kind (CPU and unknown
devices always take FFT; zero runtime autotuning), preserving $O(N\log N)$
asymptotic scaling while fusing bounded supported axes
([`../dev/fourier_plan.md`](../dev/fourier_plan.md)).

## 2026-09-24 — One memory path per stage {#one-memory-path}

**Rule (owner).** Stages avoid ad-hoc low/high-memory code forks; instead they
tile/stream a single canonical layout:

- **ψ is band-distributed (`ParentGreenCarrier`):** on square non-bispinor
  meshes, GW holds **permanent `1× psi_parent`** (`psi_nmu` at `P(None,'x',None,'y')`,
  `16·n_par·n_s·μ·N_b/P`, deriving transposed row slabs via per-slab
  `to_transpose_partner`); bispinor and non-square meshes retain both
  orientations (`2×`). `low_mem_bands` and explicit dense `Gij` refuse.
- **Band contractions:** Class I GPU stages (`χ₀`, `Σ_c`, `Σ_x`, `invalid_static`)
  use `1×1` or **2D $(\mu_b, \nu_c)$ sub-tile `"axis"`** (`SubTile2DGrid`) over
  `1× psi_parent`, falling back to 2-D SUMMA `"face"` (`panel_matmul`) on
  indivisible orbits or CPU; no band-complete ψ copy outlives its dispatch.
- **ζ back-solve:** the charge channel factors `C_q` in bounded `B_q = k·P`
  waves via `common.q_sweep.staged_q_sweep` (saturating Route C batch `eigh`
  when whole matrices fit, falling back to 1-$q$ donated `eigh` on the 2-D face
  when tight → `B_q` on `QHostSpill`/`QDiskSpill` when staged, or face resident);
  transverse/current channels use whole-tile q-owner LU (`16·⌈Q/P⌉·μ²`) or face
  fallback when whole tiles exceed device room.

## 2026-09-18 — Headless tangential SC is allowed for brute-grid development

`sigma_w_model = tangential` with `qp_solver = self_consistent` and
`head_correction = off` runs with a warning (`warn_headless_tangential_self_consistency`,
noting map-1 $q=0$ Gram risk; `GATE tangential_gram_valid` remains active).
Ordered (TRS-broken) insulators and metals support `head_correction = full`
([metal head §5](../theory/metal-q0-head.md#5-limits-of-the-model)).

## 2026-09-06 — The GW carrier is the raw parent

- `Wavefunctions` carries no full-k copies; persistent GW states live in
  `ParentGreenCarrier` (`1× psi_nmu` on square non-bispinor, `2×` on bispinor /
  non-square).
- `fit_zeta_to_h5`, `c_q_from_psi_sm`, and `parent_sigma_operands` accept only
  typed parent faces and orbit-tile tables; Green GEMMs contract raw parents
  (`build_G_parents`) with antiunitary partner transposition (`conj(G)` for real
  weights, conjugated face for complex weights) and single post-ω band transpose.
- Restart files store raw parent faces in logical centroid order (`restart_bundle`
  authenticates and unfolds for BSE); `sigma_freq_debug_output` gates head
  attribution; ordered four-current Σ runs one transient compiled scan per
  endpoint-family class (`9·nk_tot·M_T_packed²·16/P` for TT).

## 2026-09-06 — Covariant Γ photon completion

Γ completion averages typed transported rank-four factors under the full
authenticated little group via `head_correction._photon_q0_factor_orbit`
(`O(group_size·4·packed_extent/√P)` per rank; updates distributed across all $P$).

## 2026-09-05 — Covariant four-current transport on the parent route

- Four-spinors transform with `diag(U₂, det(S)·U₂)`; Lorentz blocks apply
  scalar centroid transport followed by `Λ ⊗ Λ` (`Λ = diag(1, polar time-odd)`).
- TT Ward contact is subtracted on the q-IBZ before Dyson and transported with
  proper phases (never a constant unphased Γ matrix or centroid-diagonal contact).
- Static Σ sectors route through `photon_sigma.contract_lorentz_blocks`; SC
  density projects scalar and polar-current grids through `symmetry_maps`;
  `restart_q_storage = auto | ibz` follows computed q-parents.

## 2026-09-05 — One in-memory centroid order (orbit-packed); files canonical

Every in-memory GW centroid axis uses orbit-packed order
(`common.centroid_basis.PackedCentroidBasis`, `meta.mu_basis`) so symmetry
actions are rank-local; file boundaries convert to/from canonical logical order
so restart files and MPA stores are mesh-agnostic. Dense μ solves run at
`meta.mu_solve_extent` with active-mask/pad exclusion (`cplus.factor_from_eigh`
excludes pad eigenvectors by `pad_mask`/`n_logical` on charge). Non-orbit-closed
centroid sets trigger a WARNING and switch GW to `SymMaps.trivial_view()`
(unreduced parents, same kernels) without altering WFN physical symmetry.

## 2026-09-04 — One owner for every mesh-padded axis; producers pad and consumers strip

`runtime.padding` (`pad_axis` returning `PadAxisResult(array, logical, padded)`
with keyword-only `fill`, plus `PaddedAxis` receipts serialized by
`file_io.tagged_arrays`) is the single owner of mesh divisibility, padding,
authentication, and stripping ([Mesh-padded axes](padding.md)). Local `% p_x` /
`% p_y` / LCM padding arithmetic is banned by `tools/lint/test_mesh_divisibility_lint.py`.
There is deliberately no `LORRAX_EXTRA_BAND_PAD` until every band-axis producer
honors one `runtime.padding` owner.

## 2026-09-01 — COHSEX with bispinors always carries the q→0 head; `head_correction = off` is debug-only

Bispinor static COHSEX (`full_static_cohsex`) always includes Γ-cell head
corrections under default `head_correction = full` (`⟨D⟩` in bare, charge
$S^{00}$/wings in screened, optional Hall); `off` logs `WARNING -- DEBUG`
([Four-current wiring](four_current_wiring.md)).

## 2026-08-18 — Fixed ζ band chunk (16), BSE module split, LR cutoff, and `minimax`-only screening

- **ζ band chunk = 16** (`gw_config.AUTOMATIC_BAND_CHUNK_SIZE`, mesh-rounded,
  zero-padded tails; `band_chunk_size` refuses).
- **`bse/bse_io.py` split:** new code imports `bse_window`, `bse_head`,
  `bse_densify`, or `bse_loading` directly (`bse_io.py` is a compatibility facade).
- **LR channel cutoff:** `bse/vq_interp.py::lr_fit_degrees` keeps channel $n$
  iff $(n|b_3|)^2 \le \max(E_{\rm cut}, (2|b_3|)^2(1+\text{margin}))$ with
  `FIT_SHELL_FLOOR = 2` and default `E_CUT_FIT = 1.0` Ry.
- **`screening_method = minimax` only:** `ctsp` refuses at parse time.

## 2026-08-04..05 — SlabIO transport, Lustre striping, padding, and TRS veto

- **Lustre striping (`_slab_io_ffi._stripe_policy` / `phdf5/context.cc`):**
  default `count = clamp(nranks, 4, 128)` with 1→4 MiB stripe size (or
  `64 × 4 MiB` prestriping via `expected_bytes=`); negative counts refuse.
- **No allgather fallback:** one transport per geometry (`_SerialBackend` only
  on single-process emulated CPU meshes; MPI required at `P > 1`;
  [`slab_io.md`](slab_io.md#tiers-history)).
- **Padding belongs to `SlabIO`:** callers pass logical shapes only; `SlabIO`
  tests bounds on replicated `offset + valid_shape`, clips overhanging slabs,
  reuses matching existing datasets (refusing shape/dtype mismatch), and agrees
  errors collectively before raising.
- **TRS veto:** forbids using time reversal to fold k-grid FFT convolutions
  ($\chi_0$, $W$, $\Sigma$), while allowing TRS for density, IBZ SC updates,
  matrix elements, and WFN unfolding via `symmetry_maps` (both $i\sigma_y\cdot\mathrm{conj}$
  and $-G$ applied together).

## 2026-07-30..08-01 — Square process meshes only & D10 fixed-shape `ngkmax`

- **Square meshes only:** `P ∈ {1, 4, 9, 16, 25, 36, ...}`; non-square `P`
  refuses (`common/collectives.py`) with no idle-rank truncation.
- **D10 fixed-shape `ngkmax`:** per-k kernels consume fixed `(n_k, ngkmax, 3)`
  G tables + masks (`RTOL_D10 = 1e-12` vs ragged reference) for single-shape
  compilation.
- **Standing scaling target:** thousands of low-memory ranks — no `N_μ²`-class
  object may be required to fit on one rank at large `P`.
