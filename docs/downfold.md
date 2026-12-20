# The downfold driver

`gw.downfold_cli` (`lorrax downfold`) compresses a finished GW restart bundle
from its large GW ISDF basis ($\mu_L$ centroids, sized for thousands of
$\chi_0$/$\Sigma$ bands) onto a compact BSE-window ISDF basis ($\mu_S$
centroids), writing a drop-in child restart bundle natively on the parent's
irreducible $Q_{\mathrm{ibz}}$ wedge with transported long-range channels
(`W0_lr`), covariant head wings, child centroid table, and a ready-to-run
`<output_restart>/lorrax.in` (for TOML parents) or `<output_restart>/bse.in`
(for legacy INI parents).

`bse.bse_jax` (including fine-grid `kgrid_fine` SR/LR (`srlr`) densification,
e.g., $3\times 3\times 1 \to 20\times 20\times 1$) and
`bse.exciton_bands` consume the child bundle unmodified. Every stored
$(\mu,\nu)$ interaction tensor shrinks by $(\mu_L/\mu_S)^2$, turning an
expensive multi-node GW interaction ($N_{\mu_L} \sim 45{,}000$) into a fast,
memory-lean dense-grid BSE calculation ($N_{\mu_S} \sim 4{,}000\text{--}6{,}000$).

## Workflow: GW → Downfold → Dense BSE

1. **Run GW once** (`gw.gw_jax`) at the large basis $\mu_L$ needed for
   converged quasiparticle energies (`write_restart_tensors = true`, default).
   Static-Dyson routes (`cohsex`, `gn_ppm`, `hl_ppm`, and one-shot scalar
   `tangential`) persist `W0_lr` beside `W0_qmunu` on the irreducible
   $Q_{\mathrm{ibz}}$ wedge — even when `[gw] write_zeta = false` (INI:
   `write_zeta_file = false`), because Stage 1 embeds `W0_lr_bare` inside
   `tmp/interactions.h5`.
   - If an older parent bundle was written without `W0_lr` (and without
     `zeta_q.h5`), backfill the long-range channels once using
     `gw.downfold_run.reconstruct_w0_lr_sidecar` (bounded-HBM 2D-sharded
     projection of only the $n_L$ long-range $G_z$ plane waves, zero full-sphere
     Route-G FFTs) and pass the sidecar via `w0_lr_file`.
2. **Run downfold** (`lorrax downfold -i lorrax.in` or
   `python3 -u -m gw.downfold_cli -i downfold.in`) targeting the BSE
   valence/conduction window (`nval`/`ncond` in `[downfold]`,
   `bse_val_bands`/`bse_cond_bands`, or auto-inherited from `[bse]` /
   `parent_input_file`).
3. **Validate on a small grid** (`3x3 -> 4x4` or coarse grid): run the same
   `bse.bse_jax` deck on parent and child and confirm the lowest exciton
   eigenvalues agree to **1–2 meV** (see [Procedure](#procedure)).
4. **Run dense BSE** (`kgrid_fine = [20, 20, 1]`, using the built-in `srlr`
   SR/LR densification) or
   `bse.exciton_bands` directly in `output_restart` using the auto-staged
   `lorrax.in` (or `bse.in` for INI parents).

## Equations

Write $X^L_q[\mu, a]$ for the parent ISDF pair-density coefficient matrix over
the retained band window ($a = (m, n, \mathbf{k})$, $\rho_a = \psi^*_{m\mathbf{k}}\psi_{n,\mathbf{k}+\mathbf{q}}$)
and $X^S_q[\sigma, a]$ for the same pair densities evaluated at the small
centroid set $\mathcal{R}^S$. `mode = auto` (default) resolves to `overlap`
whenever matched orbitals are available (DFT parents, QP parents with matched
`WFN_qp.h5`, or QP parents with `/qp_rotations`), falling back to accuracy-sized
`cur` otherwise. Two concrete modes build $\mathcal{R}^S$:

- **`mode = overlap` (fresh-centroid overlap projection):**
  $\mathcal{R}^S$ is either loaded from `centroids_file_small` or generated on
  the fly as an orbit-closed BSE-window centroid set (weighted k-means +
  sketched QRCP sized by `mu_small` or the interior ISDF count rule calibrated
  at `downfold_tolerance_mev = 1.0` meV). The parent and child sets need not
  overlap at all ($\mathcal{R}^S \cap \mathcal{R}^L$ may be empty), and the
  large Gram $S_{LL}(q)$ is **never formed** unless `report_residual = true`.
- **`mode = cur` (orbit-closed CUR subset):**
  Builds only the single 1-$q$ Gram $S_{LL}(q=0)$ and runs row-sharded
  orbit-closed pivoted Cholesky to choose a symmetry-closed subset
  $\mathcal{R}^S \subset \mathcal{R}^L$.

Both modes share the exact same 1-$q$ least-squares overlap transfer on the
retained band window:

$$
S_{SS}(q) = X^S_q (X^S_q)^\dagger,\qquad
S_{SL}(q) = X^S_q (X^L_q)^\dagger,\qquad
T_q = S_{SS}(q)^{+}\, S_{SL}(q),
$$

with the Hermitian pseudo-inverse $S_{SS}(q)^{+}$ truncated at
`downfold_rcond` (default `1e-8`, matching GW `zeta_rcond = 1e-8`; eigenvalues
$\lambda \le \mathrm{rcond}\cdot\lambda_{\max}$ are dropped with spectral
closure and no ridge, capping amplification at $1/\mathrm{rcond}$). Every
linear object transforms while $T_q$ is hot in device memory:

$$
V_S(q) = T_q V_L(q) T_q^\dagger,\qquad
W_S(q) = T_q W_L(q) T_q^\dagger,\qquad
\tilde{F}_S(q) = \tilde{F}_L(q)\, T_q^\dagger,
$$

$$
g_{0,S} = \bar{T}_0\, g_{0,L},\qquad
L_S = L_L T_0^\dagger,\qquad
R_S = T_0 R_L,\qquad
\zeta_S(q) = \bar{T}_q\, \zeta_L(q).
$$

Because $W_L = J_L + \tilde{F}_L^\dagger D \tilde{F}_L$, transporting
$\tilde{F}_S = \tilde{F}_L T_q^\dagger$ with $P_q$ (and therefore $D_q$)
unchanged preserves the exact dressed short-/long-range split
$W_S = T_q J_L T_q^\dagger + \tilde{F}_S^\dagger D \tilde{F}_S$, enabling
fine-grid SR/LR (`srlr`) densification natively on downfolded bundles. Similarly,
$L_S W_S(0) R_S = L_L W_L(0) R_L$ preserves the $q \to 0$ head Schur fold.

When `report_residual = true`, the driver also forms the 1-$q$ parent Gram
$S_{LL}(q)$ and evaluates the exact Pythagorean relative observable error bar
on the retained window via 2D SUMMA `panel_matmul`:

$$
\epsilon_W(q) = \sqrt{1 - \lVert W_S(q)\rVert^2 / \lVert W_L(q)\rVert^2},
\qquad \lVert A\rVert^2 = \operatorname{tr}(A S A^\dagger S).
$$

## The 1-$q$ $Q_{\mathrm{ibz}}$ distributed architecture

One 1-$q$ 2D-sharded distributed plan serves every square 2D processor grid
$P = p^2$ on the mesh `('x','y')`; a single device is its $P = 1$ case.
The `plan` deck key is retired and refuses (`GATE downfold_retired_plan`).

- **Never unfolds parent tensors to the full BZ:** reads parent `V_qmunu`,
  `W0_qmunu` (and optional `_nohead` twins), `W0_lr/Ft`, and optional
  `zeta_q.h5` natively on the parent's stored $Q_{\mathrm{ibz}}$ wedge, **one
  $q$-point at a time** ($N_q^0$ device workspace) via `SlabIO.open_prefetch`
  (OST-throttled async POSIX prefetch via `capped_stripe_workers`,
  `max(1, min(4, 256 // P))` workers on `64 MiB` stripes with `max_inflight=1`,
  falling back to `read_1q_face_sharded` strips bounded to
  $\le 256\text{ MiB/rank}$ into `P(None,'x','y')`). Child
  output bundles and `zeta_q.h5` pass `expected_bytes=` to `SlabIO` for
  size-aware Lustre prestriping, and optional `zeta_q.h5`, WFN, and $\psi$
  transfers stream in bounded $\le 256\text{ MiB/rank}$ strips (never
  materializing full `(Q, μ, N_G)` on GPU).
- **Never loads full parent $\psi$ onto device:** reads only the exact
  fit-window band slice `[b_lo, b_hi)` of raw-parent `psi_parent_y`
  (`single_face=True`, keeping `1x` `psi_parent` on non-bispinor square meshes;
  `nk_parent` rows, never unfolded to `nk_tot` in memory), and stamps
  `downfold_provenance/psi_populated_band_range` on the child bundle so
  narrow-window reads (`WFN.h5` Stage 3) never touch unused bands and downstream
  readers refuse out-of-window accesses loudly.
- **Fine-grid `mu_small = auto` budget guard:** when `mu_small = auto` produces
  a basis large enough to pressure dense `kgrid_fine` BSE memory, the driver
  warns explicitly so users can choose a compact BSE-window basis (e.g.
  `mu_small = 24x` or an explicit count) before launching `bse.bse_jax`.
- **Hoisted rectangular Mode-1 parent pair-density Grams:** `S_SS`, `S_SL`
  (and optional `S_LL`) are evaluated across the parent wedge via
  `_pair_density_gram_parent_hoisted` over rectangular `isdf.core.c_q_from_psi_sm`
  (`CUDA` `mathdx` Mode-1 with `equal_windows`, `ROCm` `kdft` Mode-1 with
  `equal_windows=False, q_sel=None`, `CPU` XLA/FFTW fallback), hoisting shared
  parent transforms out of the per-$q$ loop into `QHostSpill` or gated disk
  `QDiskSpill` ($N_q^0$ host RAM when hoisted Grams exceed host headroom).
- **2D-sharded dense linear algebra:** `build_transfer` routes local vs
  distributed `eigh` stages automatically via `distrib_la.plan.decide_route`
  (through `distrib_la.plan("eigh", ...)` on `S_SS(q)`; the `linalg` deck key
  is retired and refuses with `GATE downfold_retired_linalg`) and uses 2D SUMMA
  `panel_matmul` (`cuda_lhs_jit`) for $T_q$, congruence $T_q A_L T_q^\dagger$,
  and optional `observable_norm2`. No $O(\mu_L^2)$ object is ever replicated or
  gathered onto fewer than all $P$ ranks.
- **Native $Q_{\mathrm{ibz}}$ child storage, pre-commit gates & atomic commit:**
  lattice-invariant symmetries are filtered via `filter_lattice_invariant_group`,
  geometric orbit closure of $\mathcal{R}^S$ is verified against the
  authenticated WFN space group (`verify_centroid_orbit_closure`), and native
  child `QirrTables` are stamped onto child `V_qmunu`, `W0_qmunu`, and `_nohead`
  twins. Pre-commit gates verify finiteness, Hermiticity, the $q = 0$ head-wing
  Schur fold, and $\zeta(q = 0, G = 0)$–$g_0$ parity before atomic
  `rank0_transaction` staging (`os.replace` + `COMMIT_STATE` verification)
  publishes the child bundle, centroids, and staged deck.

### Pre-flight `MEMORY PLAN`

Every CLI run reads only the tiny parent HDF5 header on rank 0 before any heavy
device work and prints a universal decimal-GB `MEMORY PLAN`
(`common.memory_plan.build_downfold_memory_plan`) covering the three device
phases:

1. **`1. Fit psi & small basis`:** live fit-window $\psi^L, \psi^S$ plus
   either the fresh $\psi^S$ sampling chunk (`min(256, nb_parent)` bands,
   `mode = overlap`) or 1-$q$ $S_{LL}(q=0)$ (`mode = cur`).
2. **`2. 1-q Gram & transfer`:** 1-$q$ $S_{SS}$, $S_{SL}$, $T_q$, `eigh(S_SS)`,
   and live fit-window $\psi$.
3. **`3. 1-q Congruence & I/O`:** 1-$q$ $A_L(q)$ (+ OST-throttled `SlabIO.open_prefetch` on `64 MiB` stripes via `capped_stripe_workers`, `max(1, min(4, 256 // P))` workers, `max_inflight=1`), $T_q$,
   SUMMA panel workspace, $A_S(q)$, live fit-window $\psi$, and (when
   `report_residual = true`) 1-$q$ $S_{LL}(q)$ + norm workspace.

Because only a single $q$ slice is live at once, device workspace scales as
**$N_q^0$** (independent of $n_q$). On a large 2D supercell such as $\mathrm{MoS}_2$
$8\times 8$ ($\mu_L = 45{,}120 \to \mu_S = 6{,}144$, $P = 16$), peak device
memory is only **~4–8 GB/rank** (far below GW's ~35–39 GB/rank).

## Input

`gw.downfold_cli` (`lorrax downfold`) reads either the `[downfold]` table of a
unified `lorrax.in` deck (TOML syntax; `lorrax.toml` also accepted; automatically inheriting `nval`/`ncond` from `[bse]`,
`verbose` from `[system]`, `source_restart = "."`, and
`parent_input_file`) or a standalone `[downfold]` INI file (never a bare GW
`[cohsex]` INI deck). The [input reference](input_reference.md#downfold-the-downfold-input-file)
owns the complete key table and defaults; `python3 -m gw.downfold_cli --print-schema`
prints every key and default without importing JAX. Unknown keys refuse
(`GATE downfold_unknown_keys`).

Recommended production deck (`mode = auto` default, VBM-centered BSE window,
auto-discovered `parent_input_file`, auto-sized small basis at 1.0 meV target):

```ini
[downfold]
source_restart         = /path/to/gw_run
output_restart         = /path/to/downfold_bse
mode                   = auto
bse_val_bands          = 8
bse_cond_bands         = 8
mu_small               = auto
downfold_tolerance_mev = 1.0
downfold_rcond         = 1e-8
write_bse_deck         = true
```

Key highlights:

- **Retained band window (choose at most one spelling; omitting all inherits
  `number_val_bands_fine`/`number_cond_bands_fine` from `parent_input_file`):**
  - `bse_val_bands` / `bse_cond_bands` — preferred VBM-centered symmetric BSE
    window `[n_occ - nv, n_occ + nc)`, matching `bse.bse_jax`.
  - `band_range = lo:hi` — symmetric 0-based half-open absolute band range.
  - `band_range_left` / `band_range_right` — explicit 0-based `lo:hi` legs.
  - Legacy `n_val` / `n_cond` are **retired** and raise
    `GATE downfold_retired_n_val` (they anchored at band 0, silently including
    deep semicore states).
- **`mode` (`auto` | `overlap` | `cur`, default `auto`):** `auto` selects
  `overlap` whenever matched orbitals or `/qp_rotations` are available (falling
  back to accuracy-sized `cur` otherwise). `overlap` projects onto
  `centroids_file_small` or freshly generated orbit-closed BSE-window centroids
  without forming $S_{LL}$. `cur` selects an orbit-closed subset of the parent's
  centroids using 1-$q$ $S_{LL}(q=0)$.
- **`mu_small` (`auto` | `<int>` | `<N>x`):**
  - Under `mode = overlap`: optional when `centroids_file_small` is supplied;
    `auto` uses the interior ISDF count rule calibrated at
    `downfold_tolerance_mev` (default `1.0` meV, range `1.0`–`10.0` meV);
    `<N>x` (e.g. `16x`) multiplies the window band span.
  - Under `mode = cur`: integer point budget spent in whole symmetry orbits, or
    `auto` for the eigenvalue rank ceiling of $S_{LL}(q=0)$ (warning: rank
    ceiling is not an accuracy guarantee).
- **`downfold_rcond` (default `1e-8`):** relative eigenvalue cutoff on
  $S_{SS}(q)$, matching GW `zeta_rcond = 1e-8`. Avoid coarser cuts like `1e-6`,
  which over-truncate narrow BSE windows and cause rank jumps across $q$ that
  degrade Wigner–Seitz `srlr` interpolation.
- **`parent_input_file` (optional):** when omitted, defaults to the same
  `lorrax.in` (when invoked on a TOML deck) or is auto-discovered as the
  unique `[gw]`/`[cohsex]` `.toml`/`.in` deck in the parent run directory
  (refuses if 0 or more than 1).
- **`w0_lr_file` (optional):** path to an HDF5 sidecar holding `W0_lr`
  (produced by `gw.downfold_run.reconstruct_w0_lr_sidecar`) for legacy parents
  that lack a `W0_lr` group.
- **`linalg` (retired):** refused at parse time (`GATE downfold_retired_linalg`);
  `build_transfer` routes local vs distributed `eigh` automatically via
  `distrib_la.plan.decide_route`.
- **`verbose` (default `false`; inherits `[system] verbose` in `lorrax.in`):**
  enables verbose diagnostics in `downfold.out`.
- **`write_bse_deck` (default `true`):** stages `<output_restart>/lorrax.in`
  when `parent_input_file` is a TOML deck (`lorrax.in`), or `<output_restart>/bse.in` for
  legacy INI parents, resolving all relative paths to absolute paths, pointing
  `centroids_file` to the child centroid table, and clamping coarse BSE band
  counts (`number_val_bands_coarse`/`number_cond_bands_coarse`) to the retained
  window.
- **`memory_per_device_gb` (default `0.0` = auto):** optional per-device memory
  budget cap in GB honored by both `MEMORY PLAN` and `lxkit.memory`.

## Procedure {#procedure}

1. Run GW (`gw.gw_jax`) at $\mu_L$ with `write_restart_tensors = true`.
2. Write `downfold.in` and run:

   ```bash
   python3 -u -m gw.downfold_cli -i downfold.in [--report-file downfold.out]
   ```

   Relative `--report-file` paths resolve inside `output_restart` (default
   `<output_restart>/downfold.out`).
3. Inspect `downfold.out`: verify `MEMORY PLAN`, the five `[i/5]` stages, the
   `RESULTS` table (compression ratio, constant `retained rank` and `kappa_eff`
   across `q`, `W0_lr transport: yes`, `head wings: yes`), and `WARNINGS`.
4. **Validate accuracy (1–2 meV target):** solve the same small-grid BSE (e.g.
   coarse grid or `3x3 -> 4x4`) on the parent and child bundles with identical
   `number_val_bands_fine`/`number_cond_bands_fine`, and compare the lowest
   exciton eigenvalues:

   ```bash
   for d in /path/to/gw_run /path/to/downfold_bse; do
     (cd "$d" && python3 -u -m bse.bse_jax -i bse.in 2>&1 | tail -40)
   done
   ```

   If the lowest eigenvalues disagree by more than 1–2 meV, raise `mu_small`
   (or lower `downfold_tolerance_mev` toward `1.0` meV) or supply a denser
   `centroids_file_small`. Note that `eps_W` (when `report_residual = true`) is
   a useful relative diagnostic within one parent and window, not a substitute
   for the direct BSE eigenvalue comparison.
5. Run production dense-grid BSE (`kgrid_fine`, with built-in `srlr` SR/LR
   densification) or
   `bse.exciton_bands` directly in `output_restart`.

## What it prints {#what-it-prints}

`downfold.out` follows LORRAX's uniform 92-column production report format:

- **Header & `RESOURCES`:** active device mesh (`basis axes X x Y`) and memory pool.
- **`MEMORY PLAN`:** upfront per-stage decimal-GB estimate and minimum square
  grid $P$, built from a fast host-only header read before device allocations.
- **`INPUT PARAMETERS`:** resolved mode, plan, retained window, $\mu_L \to \mu_S$,
  `downfold_rcond`, `downfold_tolerance_mev`, `W0_lr` source, `report_residual`,
  and `write_bse_deck`.
- **Five `[i/5]` stages:**
  1. `Parent metadata & symmetry`
  2. `Fit-window wavefunctions`
  3. `Small ISDF basis selection`
  4. `1-q Q_ibz overlap transfer & projection`
  5. `Child bundle, provenance & BSE deck`
- **`RESULTS`:** compression ratio $(\mu_L/\mu_S)^2$, `q_storage` (`Q_ibz` /
  `full_bz`), retained rank min/max and $\kappa_{\mathrm{eff}}$ across $q$,
  `W0_lr` and covariant `head_wings` transport status, optional per-tensor
  $\epsilon_W$ min/median/max, and the parent-vs-child BSE validation recipe.
- **`TIMING`, `WARNINGS`, `OUTPUT FILES AND INPUTS`:** per-stage wall times and
  peaks, structured warnings, and every file read or written.

## Output

All tensor artifacts live under `<output_restart>/tmp/`, with `lorrax.in`
(for TOML parents) or `bse.in` (for INI parents) and `downfold.out` in
`<output_restart>/`:

- `tmp/interactions.h5` (legacy bundles: `tmp/isdf_tensors_<mu_S>.h5`):
  - `V_qmunu`, `W0_qmunu` (and optional `_nohead` twins) stored natively on the
    parent's $Q_{\mathrm{ibz}}$ wedge with child `QirrTables` stamped onto each
    dataset (full BZ only when the parent itself is full BZ), plus `V_ready` /
    `W0_ready` and `@screening_diagrams`.
  - `W0_lr/` (`Ft`, `P`, `gvec`, `v`, `q_frac`, attributes): transported dressed
    long-range channels enabling fine-grid SR/LR (`srlr`) densification in
    `bse.bse_jax` and `bse.exciton_bands`.
  - `G0_mu_nu`, `vhead`, `whead`, `S_cart_head`, and covariant `head_wing_L`,
    `head_wing_R`, `S_cart_head_direct` (when present in the parent).
  - `psi_parent_y` (`@psi_layout = "face"`, raw-parent $k$ rows, full band
    axis), `psi_parent_k_rows`, `enk_full`, `kgrid`, `band_window*`,
    `zeta_fit_windows` (stamped to the child's actual retained window so
    downstream BSE refuses out-of-window band requests), `coulomb_policy`,
    `qp_state_source_provenance`, and `@centroids_charge_md5` (always computed
    directly from the child centroid table — no parent `zeta_q.h5` required).
  - `downfold_provenance/` (`@downfold_provenance_version = 4`): mode, plan,
    `q_storage`, parent file and $\mu_L$, $\mu_S$, tolerances, retained window,
    selection/rank receipts, `centroids_file`, `centroids_charge_md5`,
    `parent_centroids_file`, optional `w0_lr_source` and `zeta_file`, plus
    `keep_idx`, `retained_rank_per_q`, `kappa_eff_per_q`, and optional `eps_w_*`.
- `tmp/centroids_frac_<mu_S>_downfold.txt`: self-contained $\mu_S$-row child
  centroid coordinate table (read directly by `bse.bse_jax` under `kgrid_fine`
  and by `bse.exciton_bands` without needing the parent table).
- `tmp/zeta_q.h5` (optional): streamed 1-$q$ transported $\zeta_S(q)$ when the
  parent carries a finished `G_flat` `zeta_q.h5`, verified at $(q=0, G=0)$
  against `G0_mu_nu`.
- `lorrax.in` / `bse.in` (when `write_bse_deck = true`): ready-to-run BSE deck
  staged as `<output_restart>/lorrax.in` for TOML parents or `bse.in` for
  legacy INI parents, with absolute paths, `centroids_file` pointing to
  `tmp/centroids_frac_<mu_S>_downfold.txt`, and coarse BSE band counts clamped
  to the retained window.
- `downfold.out`: 92-column production run report.

## Limits

- **Pole models do not transform.** `Omega_q` is a pole position per matrix
  element and has no linear change of basis. Downfold static/linear objects
  ($V$, $W(0)$, `W0_lr`) for BSE and exciton bands.
- **Not validated for $\Sigma$.** The child bundle targets the retained BSE
  window; `zeta_fit_windows` is stamped to that window so out-of-window BSE
  requests refuse cleanly.
- **`plan`, `linalg`, and legacy `n_val`/`n_cond` refuse**
  (`GATE downfold_retired_plan`, `GATE downfold_retired_linalg`,
  `GATE downfold_retired_n_val`).
- **`W0_lr` requirement for `kgrid_fine` (`srlr`):** if the parent bundle lacked
  `W0_lr` and no `w0_lr_file` was given, the child bundle still works for
  coarse-grid BSE, while fine-grid `srlr` refuses with `GATE srlr_downfold`
  until `reconstruct_w0_lr_sidecar` + `w0_lr_file` is supplied.
