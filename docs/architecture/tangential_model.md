# The tangential screened interaction: implementation

This page documents how `compute_mode = tangential` (TOML
`frequency_dependence = "tangential"`) executes each map: the response bank
sampling $W_c$, constructor reducing samples to one real-pole model per parent
$q$, store schema, $\Sigma$ consumer, gates, and byte model. Theory:
[tangential W](../theory/tangential-w-model.md); deck keys:
[input reference](../input_reference.md); QSGW retention:
[self-consistency](../self_consistency.md#tangential-w-with-retained-quadrature).
Notation: `q` is an irreducible parent (`-q` distinct under broken TRS), `n` is
`meta.mu_basis.n_packed`, `b` is dataset `factor`, faces are `P(None,'x','y')`
on square $P = P_x P_y$.

## Code owners

| Stage | Module(s) |
|---|---|
| Deck / recipe / screening orchestration | `gw.gw_config._resolve_tangential_inputs`, `gw.tangential_recipe`, `gw.tangential_screening` |
| Response bank, Coulomb roots, `_DysonVPlusCache`, pencils | `gw.response_bank`, `gw._bank_coulomb`, `gw.response_pencil`, `minimax.response_group_rules` |
| Directions, pencils, reduction, gates, constructor | `gw.tangential_{directions,pencil,reduction,gates,constructor,local,execution,sectors,capacity}` |
| Store, $\Sigma$ consumer, $\Gamma$ head | `file_io.tangential_store`, `gw.mpa.sigma`, `gw.mpa.sigma_tangential`, `gw.tangential_head` |

## 1 One map {#1-one-map}

1. **Recipe (`resolve_tangential_recipe`):** reads census (occupations, $\mu$,
   gap, active charge, cell volume) and fixes supports, `direction_cutoff`,
   widths, direction caps, pole budgets, and `bank_rule_tolerance` across the
   six live `sigma_w_accuracy` tiers (`gw.gw_config._resolve_tangential_inputs`,
   `gw.tangential_recipe.shared_real_pole_v1_r3b`; global default **`production`**
   for **both** 2-D and 3-D):
   - `production` (global default, 2-D and 3-D): `direction_cutoff = 1e-3`,
     `imaginary_width = ceil(n/4)`, `infinity_width = ceil(n/8)`,
     `line_direction_cap = ceil(n/16)`, `pole_budget = ceil(1.0 * n)`,
     `bank_rule_tolerance = 1e-8`.
   - `compact`: inherits `production` with `pole_budget_fraction = 0.75`
     (`pole_budget = 0.75 * n`, `line_retained_fraction = 0.75`), widening to
     `conservative_pole_fraction = 15/16` when line-capped or under broken TRS.
   - `compact_narrow`: same `compact` policy and pole cap on an explicit narrow
     support (reciprocal scalar charge screening only).
   - `optical`: QP-window far-pole screening (reciprocal scalar charge;
     auto-promotes to `ordered_optical` when TRS is broken); selects
     `production` on 2-D (`sys_dim == 2`) vs `compact` on 3-D.
   - `ordered_optical`: ordered scalar charge QP-window screening (broken TRS,
     `one_shot_dft`, `w_rpa`, `head_correction = off`), backed by `compact`.
   - `relaxed`: 8 line + 2 imaginary sites, cutoff `1e-2`, halved
     `imaginary_width_fraction = 0.125` and `infinity_width_fraction = 0.0625`,
     `line_direction_cap_fraction = 0.0625`, `pole_budget_fraction = 1.0`,
     `bank_rule_tolerance = 1e-7`.
2. **Bank (§2):** Coulomb roots $V^{\pm 1/2}$, dense $W_c, \partial_s W_c$ at
   imaginary and held supports, line direction panels (§3), and exact moments
   $M_1, M_3$ (+ $M_0, M_2$ ordered).
3. **Residence (`response_bank_residence`):** stays on GPU if payload + read
   copy fit the device-residence threshold without changing constructor route;
   else streams via per-rank `StreamedBank` ([SlabIO](slab_io.md#streamed-tier):
   `kind="host"` mmap or `kind="file"` `O_DIRECT` per `response_bank_residence`).
   Shared `bank.h5` is used only for `write_w`, distributed file handoff, or
   disk-refused fallback (`ResidentBankPayload` warning) and unlinked once
   `model.h5` commits.
4. **Constructor (§3) → `model.h5`:** one parent round at a time. An SC map
   keeps `ResidentSectorModel` on device when admitted by `admit_resident_model`.
   Interrupted SC maps reuse a committed `model.h5` (or `sectors.json`) whose
   identity (including WFN fingerprint and `recipe_hash`) authenticates
   collectively (`GATE tangential_output`).
5. **$\Sigma$ (§5):** synthesizes $W_c(\tau)$ on irreducible parents. Quadrature
   rules, supports, and bucketed executable shapes persist across SC maps for
   zero-recompile steady state from map 2 onward.

## 2 The response bank {#2-the-response-bank}

- **Coulomb roots & `_DysonVPlusCache`:** `gw.v_source.VSource` wraps GPU,
  `QHostSpill`, `QDiskSpill`, or `DiskVStaticSource` with dynamic traced `q0`.
  `_build_local_coulomb_cached` computes both $H = V^{1/2}$ and $H^+ = V^{-1/2}$
  from **one** `eigh`, verifies via a `k = 8` randomized Frobenius probe
  (avoiding a 3rd $N \times N$ GEMM), and caches across SC iterations.
  `_DysonVPlusCache` (`gw.response_bank`) computes bit-exact $V_+ = H H$ once
  per parent and caches it off-GPU (`host` or `disk` per `_DysonVPlusCache`'s
  host-budget and matrix-size policy), eliminating $(N_{\rm samples}-1)/N_{\rm samples}$
  of `H @ H` GEMMs while keeping donated 1-$q$ Dyson at `<= 3M + lu_ws`.
- **Real $V$:** with one $q$ whose $V$ on the devices is real to rounding
  (`_bank_coulomb.coulomb_is_real`: $\Gamma$ alone), $H$ comes from a real `eigh`
  and every product with it has a real operand: 26.7 instead of 42.7 $N^3$ flops
  for $W_c$ at one frequency. $H$ stays stored as `complex128`.
- **No pivots under time reversal:** $1-H\chi(z)H$ is then inverted by products
  alone (`distrib_la.complement_solve`, the reason in `w_dyson.dyson_sym_wc`),
  checked on probes, with the pivoted LU where the check fails. Without time
  reversal and for photons the LU solves.
- **Shared-node rule & 2-D sub-tile $\chi_0$:** `minimax.response_group_rules`
  fits shared complex times $t_j$ across samples so one Green-pair evaluation
  $A(t) = G_u(t)\,\overline{G_f(\bar t)}$ serves every member's value and
  $\partial_s$ derivative in both orientations ($1/(d\mp z) \simeq \sum_j c_j^{F/B} e^{-(d-r)t_j/\bar t_j}$).
  Raw-parent charge streams build $A(t)$ via mathdx Mode 11
  ([fractional $\chi_0$](fractional_chi0_response_face.md)) inside Class I's 2-D
  $(\mu_b, \nu_c)$ sub-tile `"axis"` driver (`run_chi_subtile_2d_axis` over
  `1× psi_parent`, `"face"` SUMMA fallback only on indivisible orbits/CPU),
  in groups of samples on the devices or streaming into `StreamedBank` when all samples exceed one carry
  ([memory model](memory-model.md#streamed-chi-bank),
  [the compiled check](memory-model.md#the-compiled-check)). Shift pencils run
  on GPU via `gw.response_pencil.DEVICE_PENCILS` (`batched_chol_qr2` + dilation
  `eigh_local`, exact shapes, host-LAPACK fallback when `sigma_error * s1 > 1e-3 * sn`).
- **Domain, orientation, minus-$q$ partner, moments:** occupations use
  $|w| \ge 10^{-5}$ with log-slope envelope $0 \le \operatorname{Re}t \le \beta$
  (padded 4 eV in SC). TRS streams return $\mathcal F_q[\chi^{\mathsf T}]$;
  ordered banks (`ordered=True`) return $\mathcal F_q[\chi]$ via $-q$ gather.
  Off-axis line supports solve $W_q(-\bar z) = \overline{W_{-q}(z)}$ beside
  $W_q(z)$ (using unitary inversion via `_unitary_inversion` when authorized,
  else streaming $-q$ rows). `exact_bare_moments` assembles $M_1, M_3$ (+ $M_0, M_2$
  ordered) from 8 energy-weighted Green factors via `node_poly=True` and verifies
  even-moment Hermiticity against `distrib_la.roundoff_tol` (`GATE response_moment_hermiticity`).

## 3 Directions, pencils, reduction, and execution {#3-directions}

- **Direction selection (`gw.tangential_directions`):** cuts right singular
  vectors of line samples above `direction_cutoff` ($\le$ `line_direction_cap`,
  multiplet-closed within $10^{-6}$), leading eigenvectors of $-\operatorname{Herm} W_c(iu)$
  to `imaginary_width`, and $\operatorname{Herm} M_1$ to `infinity_width`
  (ranks snapped to `runtime.padding.ladder_extent`). Producer-side
  `LineSelection` builds $(Q, WQ, W'Q)$ (and mirrors for ordered / cross rows
  for photon) while line samples are live; probed ladder banks (`screening_diagrams = w_bse`,
  [direct probing](bse.md#direct-tangential-line-panel-probing)) supply those
  panels directly with per-parent `conjugate_direction` (`"conj_q"` at TRIM $q$,
  `"output"` at non-TRIM $q$). For $n \ge 4096$, selection uses adaptive 4× rSVD
  (`128 → 512 → 2048 → ell_full`, 32 guard values, lazy fallback outside main
  Krylov HLO; each parent starts at the rung that holds the directions it had one
  frequency before, `LineSelection._ranks`) and `b = 1` face subspace iteration with regenerated zero-action
  complement certification (`_SUBSPACE_FACE_SEED`) rather than full $n \times n$
  `eigh`. From $n = 16{,}384$ on the imaginary and infinity selections, a quarter and an
  eighth of the spectrum, come from `face_kept_subspace` (below; `_wide_subspace_kernel`).
- **Pencils, reduction & `compact_ritz_carrier`:** `tangential_pencil` builds
  TRS/ordered pencils on `P(None,'x','y')`. `tangential_reduction` applies
  diagonal equilibration, Weyl-floored multiplet-closed keep cut,
  `_metric_inverse_root` (0/1-GEMM Taylor or fixed-trip coupled Newton–Schulz),
  and Hermitian `eigh`. `face_ritz_carrier` snaps per-rank tiles to
  `ladder_extent` (avoiding prime-tile `mb = 1` 12× cuSOLVERMp slowdowns), and
  **`compact_ritz_carrier`** (`gw.tangential_reduction`, capped at
  `_COMPACT_EVEN_MAX_RUNGS = 2` in `tangential_constructor._select_bounded_compact_width`)
  compacts `eigh_ritz` + Stage 2/3 whenever the carrier size reduction satisfies
  `compact_ritz_carrier`'s minimum-size and contraction gates.
  An even face round (`_face_reduce_even_compact`) holds at most two $R\times R$
  matrices: `face_even_members` writes $G$ strip by strip into the tile of its
  second product, $Q^\dagger\partial_sWQ$, with the pencil axes tile-interleaved
  ([finite | infinity] on every rank, so blocks join and split without exchange).
  `face_kept_subspace` then takes the kept directions from products with $G$
  ([theory](../theory/tangential-w-model.md)): five of them, a check, and then as many as
  the check finds missing (`_next_shifts`). It falls back to the eigensolver,
  in $G$'s own tile, when it is not accepted. The second state
  of a conjugate line pair is not stored. `even_reduction_entries` prices all of it.
  Inert padding uses **distinct** negative sentinels (preventing rocSOLVER
  `zheevd` NaN eigenvectors). Matrix-free 24-step DGKS Lanczos certifies
  passivity without materializing $n \times n$.
- **Route (`constructor_route`):** decided once upfront from
  `constructor_side_upper_bound`. Runs **local parent rounds** (`P(('x','y'),...)`)
  only when the full selection + reduction pencil fits device room; otherwise
  runs the **face route** (`panel_matmul` + `common.staged_reshard` +
  `distrib_la.checked_program` with per-stack room routed via
  [`distrib_la` § eigh stack](../services/distrib_la.md#eigh-stack);
  `stream_to_file=True` unconditionally on face). Photon sectors route
  separately ([bispinor sectors](bispinor_tangential_w.md#sector-route)).

<a id="7-store-schema"></a>
## 4 Store schema {#4-store-schema}

`model.h5` (`lorrax.tangential.v1`) and `bank.h5` (`lorrax.tangential-bank.v3`)
share one authenticated header (`file_io.tangential_store`) over SlabIO:

| Dataset / header | Contents |
|---|---|
| Header | `identity`, `recipe`, `recipe_hash`, `representation` (`scalar-trs-even-s` \| `scalar-ordered-ph` \| `charge-ordered-z`), `n_q_irr`, `q_irr_full_idx`, `qirr`, `operations`, `n_mu_logical`, `nspinor`, `centroid_digest` |
| `model.h5` | `factor [q, μ, comp, Kmax]` c128 (Ry$^{3/2}$), `poles2_ry2 [q, Kmax]` f64 (Ry²), `K [q]` i64 (inactive: $b=0, \Lambda=1$) |
| `bank.h5` | `Wc`, `dWc_ds` at dense samples; `M1`, `M3` (+ `M0`, `M2` ordered); `constant` (photon); `line_<family>_<sid> [q, 1+2S, rows, r]` (+ `_cross`, `line_panels`, `conjugate_direction`/`conj_q_mask`, `held_samples_omitted`) |

Retired bank schemas (v1/v2) refuse and rebuild. `write_restart_tensors = true`
persists `W0_qmunu` $= V + W_c(0)$ on V's parent wedge (CC sector for
four-current, [sector store](bispinor_tangential_w.md#sector-store); unfolded
on load by [BSE](bse.md)). One-shot $\Sigma$ checkpoints (`file_io.sigma_checkpoint`)
authenticate on restart ([on-shell $\Sigma_c$](../theory/sigma-on-shell.md#grid-debug));
`write_w = true` dumps the raw bank; `write_poles = true` exports $(b, \Lambda)$.

## 5 Scalar $\Sigma$ consumer & fixed-shape execution

`gw.mpa.sigma_tangential` (`_tangential_w_synthesis`, `choose_tangential_w_layout`,
`_tangential_memory_schedule`) synthesizes
$W_{c,+}(q,\tau) = b\,\mathrm{diag}(e^{-i(\Omega_j - E_{\rm ref})\tau}/(2\Omega_j))\,b^\dagger$
at irreducible parents and unfolds on load inside Mode-9/7 `kconv` (never
forming full-$q$ $W$):

- **3-axis layout & `form_pair=False` / `raw_partner` / `lorrax_lg_project`:**
  Axis 1 (`choose_tangential_w_layout`) selects `W` factor layout (`"axis"`
  local GEMM, `"local"` via slab-sliced `distrib_la.batch_gram` when $n_q \ge P$,
  or `"face"` SUMMA `panel_matmul` placed pole-major `(3,0,1,2)`) against the
  device budget. On square `same_factor` face synthesis with `raw_partner=True`,
  **`form_pair=False`** halves SUMMA GEMMs (skipping the 2nd GEMM and
  `swapaxes`/`transpose_xy`) and passes one `ppermute` directly into native
  **`lorrax_lg_project`** FFI (`partner_transposed`;
  `GATE lg_project_ffi_unavailable` forbids XLA fallback on GPU, cutting LG
  scratch from 11.3× to `2.0 * b * tile`).
- **`policy.trs_measured` fixed-$q$ projector gating:** self-negative $q \equiv -q$
  projection runs ONLY when `policy.trs_measured` is true (strict no-op on
  TRS-breaking magnets so ordered $W$ is never symmetrized) and applies
  pair-transpose averaging $\tfrac{1}{2}(W + W^{\mathsf T})$ at complex $\tau$
  (not Hermitian $W^\dagger$). Ordered valence windows route to
  $W_-(q,\tau) = W_+(-q,\tau)^{\mathsf T}$ via q-negated `hole_tables`.
- **2-D sub-tile $\Sigma$ & fixed-shape bracket scan:** Axes 2–3 solve
  $(\mu_b, \nu_c)$ sub-tiles and $R$-windows statically via
  `gw.ppm_tau_kernel.choose_sigma_subtile_plan` (zero live `memory.room()`
  queries; `GATE tangential_w_parent_local` if an endpoint map crosses shards;
  [memory model](memory-model.md#the-green-side-stages), open `model.h5:factor`
  residency seam in [scaling ceiling](memory-model.md#scaling-ceiling)).
  `gw.ppm_tau_kernel` scans band-extrapolation brackets sequentially inside ONE
  fixed-shape window executable (output `P(None, None, 'x', 'y')`, Green/FFT
  scratch inside the loop — never stack Green functions across brackets), uses
  exact zero-column support intervals via [active-range GEMMs](../services/distrib_la.md#active-ranges),
  skips zero brackets in `_bracketed_face` via rank-agreed `lax.cond`, and
  accepts dynamic int32 active-prefix pole counts from `_batch_rows` without
  recompiling. On CUDA, scalar $\Sigma$ pairs two $\tau$ nodes per trip under
  `WINDOW_OVERLAP` when fitting (`SynthesisTau.fits`, never on ROCm).
- **Photon sectors & $\Gamma$ head:** photon sectors share the placement rule
  ([sector $\Sigma$](bispinor_tangential_w.md#sector-sigma)). `gw.tangential_head`
  folds `head_correction = full` at $\Gamma$ one frequency at a time
  ([metal head](../theory/metal-q0-head.md#5-limits-of-the-model),
  [four-current heads](../theory/four-current-head-corrections.md),
  [Drude head](../self_consistency.md#metals-direct-drude-head)).

<a id="10-byte-model"></a>
## 6 Gates and byte model {#6-gates-and-byte-model}

Receipt tables (`shared_real_pole_gates_v1_r3b`, `shared_real_pole_gates_ordered_v1`,
`shared_real_pole_charge4_v1`) hard-gate `representation`,
`normalized_gram_validity` ($\gamma_{\min}/\gamma_{\max} \ge -10^{-7}$),
`retained_subspace_moments` (TRS $10^{-10}$), `zero_ritz_policy` ($10^{-6}$),
`finite_factors_poles`, `passivity`, `model_reciprocity` (TRS), `capacity`
(above budget warns & proceeds per [decisions](decisions.md#warn-not-refuse)),
`rule_validity`, and `sc_rebuild`; `normalized_gram_keep`, `held_w`, and
`full_m{1,3}_defect` are diagnostic/WARN.

Per rank (`tangential_capacity.tangential_byte_terms`), for parent batch $b$,
sample batch $a$, pencil side $R$, and $c_b = \lceil b/P\rceil$ (local) or
$b/P$ (face):

$$\text{bytes} \approx \frac{16\,b\,s_f\,n^2}{P} + \frac{16\,b\,3nR}{P} + 8b(12R+4n) + 16\,c_b\,D + \text{eigh\_ws}, \tag{SP 6}$$

with $D = 24 n^2$ (selection), $14 R^2 + 12 nR$ (reduction; local paired ordered
$5 R^2 + 3(2c)^2 + 12 nR$), $8 n^2 + 4 nR$ (checks), or
$CT + 8 R^2 + 4 nR + \max(C, T)R$ (local CT), plus `workspace_bytes_per_rank`.
Bank payload admission (`file_io.tangential_store.tangential_bank_payload_bytes`) is
$B = \frac{16 N_q}{P}[(2 N_{\rm dense} + N_m) d^2 + N_{\rm line}\sum_f((1+2S)n_f + 2S n_{f'}) r_f]$.
Face-batch search short-circuits widths whose zero-program lower bound already
forces `w = 1`, compiling only fitting candidates and the `w = 1` fallback.

**One parent on the face, reciprocal scalar route.** The peak of the pole fit is
the assembly of $G$ and $H$: about $(6R^2 + 4nR)\,16/P$ bytes beside $V$ and
$\psi$. The packed columns replace the direction panels before it starts, and
$H$ and the outputs wait on the host while $G$ is diagonalized. The eigenproblems
of the dense samples before it are nearly as large. $R$ is $1.9n$ at 28368
points and $3n$ at 3000. `port_extent` repeats shapes between rounds and SC maps;
a one-shot run whose parents fit one round takes `one_round_extent` instead.
Measured on 4 A100, one k point, no band tail: 47.1 GB per rank before these
rules and 28.5 GB with them at 14400 points ($R = 2.1n$), the same energies.
A sheet of 108 atoms with 28368 points on 16 GPUs: 38.0 and 25.4 GB for the whole W stage. Every quasiparticle
energy came out the same.
All of it is complex, also at $\Gamma$, where $V$, $W(iu)$ and the residues are
real: real arithmetic would halve it.
