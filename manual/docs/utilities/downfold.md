# Downfold utility

`gw.downfold_cli` Compresses a finished GW ISDF tensor file onto a compact BSE-window ISDF basis, natively on $Q_{\mathrm{ibz}}$ with `W0_lr` transport for fine-grid `srlr` BSE.
{: .page-summary }

<div class="workflow-map" data-driver="downfold" data-page="files"></div>

Compresses the bare and screened interaction $V_\bq(\mu,\nu)$, $W_\bq(\mu,\nu;0)$, dressed long-range channels `W0_lr`, and covariant head wings of a finished GW run from its large basis ($N_{\mu_L}$ centroids) onto a compact BSE-window basis ($N_{\mu_S}$ centroids), writing a drop-in $Q_{\mathrm{ibz}}$ ISDF tensor file and staging a ready-to-run `bse.in` deck. [`bse.bse_jax`](../drivers/bse/index.md) (including `kgrid_fine` with `w_head_densify = srlr`) and [`bse.exciton_bands`](../drivers/exciton-bands/index.md) read it with no flag; every stored $(\mu,\nu)$ tensor shrinks by $(N_{\mu_L}/N_{\mu_S})^2$.
{: .lead }

<div class="glance" markdown>

Invoke
:   `python -m gw.downfold_cli -i downfold.in [--report-file downfold.out]`

Reads
:   its own `[downfold]` file, `<parent>/tmp/isdf_tensors_<N_μ>.h5`, the parent GW input file (auto-discovered if omitted), `WFN.h5`, optional `centroids_file_small`, optional `w0_lr_file`, optional `<parent>/tmp/zeta_q.h5`

Writes
:   `<output>/tmp/isdf_tensors_<N_σ>.h5`, `tmp/centroids_frac_<N_σ>_downfold.txt`, `<output>/bse.in`, `<output>/downfold.out`, optional `tmp/zeta_q.h5`

Modes
:   `overlap` (default: fresh BSE-window centroids, zero $S_{LL}$) · `cur` (orbit-closed parent subset)

Basis size
:   `mu_small = auto` (interior count rule at `downfold_tolerance_mev = 1.0` meV in `overlap`; rank ceiling in `cur`) · `<int>` · `<N>x` multiplier · or omitted with `centroids_file_small`

</div>

## What it computes {: #what }

<figure class="flowchart" markdown>
[![Downfolding V and W to fewer centroids](../assets/figures/d1.png)](../assets/figures/d1.png)
<figcaption><strong>Fig. D1.</strong> On each irreducible $\bq \in Q_{\mathrm{ibz}}$ in a 1-$\bq$ stream, the driver builds the retained-window pair-density Grams $S_{SS}(\bq)$ and $S_{SL}(\bq)$ directly from raw-parent wavefunctions (1), forms the rank-truncated overlap transfer $T_\bq = S_{SS}(\bq)^{+} S_{SL}(\bq)$ at `downfold_rcond = 1e-8` (2), and projects $V$, $W$, `W0_lr`, $g_0$, covariant head wings, and optional $\zeta$ onto the small orbit-closed basis (3).</figcaption>
</figure>

<div class="stages" markdown>

1. **Parent metadata & fit-window wavefunctions**
   Reads parent bundle geometry on rank 0 (emitting a pre-flight `MEMORY PLAN` before device allocations), authenticates crystal symmetry against `WFN.h5`, and loads only the retained BSE fit-window band slice of raw-parent `psi_parent_y` (`nk_parent` rows, never unfolded to the full BZ).
2. **Small orbit-closed ISDF basis $\mathcal{R}^S$**
   Under `mode = overlap` (default), loads `centroids_file_small` or generates fresh orbit-closed BSE-window centroids via weighted k-means + sketched QRCP (sized by `mu_small` or the interior count rule at `downfold_tolerance_mev = 1.0` meV) and samples $\psi^S$ directly from `WFN.h5` on the raw-parent $k$-domain without ever forming $S_{LL}$. Under `mode = cur`, builds only 1-$\bq$ $S_{LL}(\bq=0)$ and runs orbit-closed pivoted Cholesky to choose $\mathcal{R}^S \subset \mathcal{R}^L$. Verifies geometric orbit closure and constructs native child $Q_{\mathrm{ibz}}$ tables.
3. **1-$\bq$ $Q_{\mathrm{ibz}}$ streaming transfer & projection**
   Streams over each stored $\bq \in Q_{\mathrm{ibz}}$ one at a time via `read_1q_face_sharded` (64 MiB P-aligned host strip). Computes rectangular Mode-1 parent pair Grams $S_{SS}(\bq), S_{SL}(\bq)$ (`CUDA` `mathdx`, `ROCm` `kdft`, `CPU` fallback), solves $T_\bq = S_{SS}(\bq)^{+} S_{SL}(\bq)$ via 2D-sharded `distrib_la` `eigh` + SUMMA `panel_matmul` at `downfold_rcond` (`1e-8`, no ridge), and transforms $V_S = T_\bq V_L T_\bq^\dagger$, $W_S = T_\bq W_L T_\bq^\dagger$, `_nohead` twins, dressed long-range channels $\tilde{F}_S = \tilde{F}_L T_\bq^\dagger$ (preserving $W_S = J_S + \tilde{F}_S^\dagger D \tilde{F}_S$ for `w_head_densify = srlr`), $g_{0,S} = \bar{T}_0 g_{0,L}$, covariant head wings $L_S = L_L T_0^\dagger$, $R_S = T_0 R_L$, and optional `zeta_q.h5`.
4. **Child bundle, provenance & ready-to-run `bse.in`**
   Writes the self-contained child centroid table `centroids_frac_<N_σ>_downfold.txt`, stamps `centroids_charge_md5` directly (no parent `zeta_q.h5` needed), stamps native $Q_{\mathrm{ibz}}$ tables and `zeta_fit_windows` (matching the child's retained window) in one committed transaction, and stages `<output>/bse.in` with resolved absolute paths.

</div>

The overlap transfer minimizes $\lVert (X^S)^\dagger W_S X^S - (X^L)^\dagger W_L X^L \rVert_F$ over pair densities $\rho_{mn}=\psi^*_{m\bk}\psi_{n,\bk+\bq}$ in the retained window. Because $\mathcal{R}^S$ consists of real-space centroid points (not a rotated auxiliary basis), $\psi_{n\bk}(\br_\sigma)$ remains separable leg by leg for every downstream BSE and exciton-band kernel. When `report_residual = true`, the driver also forms 1-$\bq$ $S_{LL}(\bq)$ and reports the exact Pythagorean relative observable error bar on the window:

$$
\epsilon_W(\bq)=\Big(1-\lVert W_S(\bq)\rVert^2/\lVert W_L(\bq)\rVert^2\Big)^{1/2}.
$$

!!! note
    Always validate a new downfold setting directly on the physical observable: solve the same small-grid BSE (e.g. coarse grid or $3\times 3 \to 4\times 4$) on the parent and child bundles with identical band counts and confirm the lowest exciton eigenvalues agree to **1–2 meV**. `downfold.out` prints the parent and child validation paths and command in its `RESULTS` block.

## Running {: #run }

=== "Local"
    ```bash
    uv run python -m gw.downfold_cli -i downfold.in
    ```
=== "Perlmutter"
    ```bash
    srun -N 1 -n 4 --gpus-per-node=4 src/ffi/cpp/select_gpu.sh \
      .venv/bin/python -u -m gw.downfold_cli -i downfold.in
    ```
=== "Frontera"
    ```bash
    # config/frontera/templates/gw_dev.sbatch, launch line changed to -m gw.downfold_cli
    sbatch downfold.sbatch
    ```

The console script `lorrax-downfold` is the same entry point. `--print-schema` lists every `[downfold]` key with its default to stdout without starting JAX, then exits.

A typical production input file for the **GW → Downfold → Dense `kgrid_fine` BSE (`20x20x1`, `srlr`)** workflow:

```ini
[downfold]
source_restart         = /path/to/the/gw/run
output_restart         = /path/to/the/small/bundle
mode                   = overlap
bse_val_bands          = 8
bse_cond_bands         = 8
mu_small               = auto
downfold_tolerance_mev = 1.0
downfold_rcond         = 1e-8
write_bse_deck         = true
```

Then run `bse.bse_jax -i bse.in` directly inside `output_restart` (adding `kgrid_fine = 20 20 1` to `bse.in` for dense-grid `srlr` absorption).

## Choosing `mu_small` {: #mu-small }

1. **Start with `mode = overlap` and `mu_small = auto` (`downfold_tolerance_mev = 1.0`).** The driver generates fresh orbit-closed centroids dedicated to the VBM-centered BSE window using the interior ISDF count rule (which drops deep semicore states outside the window). Stage 3 reads only the retained BSE-window bands from `WFN.h5` and stamps `downfold_provenance/psi_populated_band_range` on the child bundle so downstream readers never touch unpopulated bands. Because 1-$\bq$ streaming holds only a single $\bq$ face at a time, memory on a large 2D supercell such as $\mathrm{MoS}_2$ $8\times 8$ ($\mu_L = 45{,}120 \to \mu_S = 6{,}144$, $P = 16$) stays around 4–8 GB/rank; if `mu_small = auto` proposes a basis large enough to pressure dense `kgrid_fine` BSE memory, the driver warns explicitly so you can pass a compact explicit size or multiplier.
2. **Or supply an explicit size (`mu_small = 16x` or `<int>`) or precomputed table (`centroids_file_small`).** With `centroids_file_small`, `mu_small` may be omitted.
3. **Validate to 1–2 meV:** solve the same small-grid BSE (e.g., coarse grid or $3\times 3 \to 4\times 4$) on the parent and on the child with identical band counts, and verify the lowest $\Omega_S$ agree within 1–2 meV. If the discrepancy is larger, increase `mu_small` or pass a denser `centroids_file_small`.
4. **Legacy parent without `W0_lr`:** if the parent GW bundle predates `W0_lr` persistence and you need `kgrid_fine` (`w_head_densify = srlr`), run `gw.downfold_run.reconstruct_w0_lr_sidecar` once to backfill `W0_lr` directly from `WFN.h5` + `psi_parent_y` (zero full-sphere Route-G FFTs) and pass the sidecar via `w0_lr_file`.

The child serves the retained-window BSE and exciton bands only (`zeta_fit_windows` is stamped to the child's retained window). Pole models do not transform linearly.

## Keywords {: #keywords }

The driver reads its own `[downfold]` file, `key = value`, `#` comments; a GW `[cohsex]` deck is refused. Unknown keys refuse (`GATE downfold_unknown_keys`). Defaults match `src/gw/downfold_config.py` and `src/gw/downfold_cli.py`.

Required
{: .kw-group }

**Command line**

### `-i`, `--input` {: .kw data-type="path" data-default="required" }
The `[downfold]` input file.

**Files**

### `source_restart` {: .kw data-type="path" data-default="required" }
The finished GW run: its directory (the driver locates the unique `tmp/isdf_tensors_*.h5`) or the `.h5` file directly.

Relative paths resolve beside the input file. More than one bundle in the directory refuses (`GATE downfold_bundle_ambiguous`); name the `.h5` file directly.
{: .kw-details }

### `output_restart` {: .kw data-type="path" data-default="required" }
Directory for the downfolded bundle; the driver writes `<dir>/tmp/isdf_tensors_<N_σ>.h5`, `<dir>/tmp/centroids_frac_<N_σ>_downfold.txt`, `<dir>/bse.in` (when `write_bse_deck = true`), and `<dir>/downfold.out`. Must differ from `source_restart` (`GATE downfold_same_source_and_output`).

Optional
{: .kw-group }

**Files**

### `parent_input_file` {: .kw data-type="path" data-default="auto-discovered" }
The parent GW `[cohsex]` deck, used to locate `WFN.h5`, authenticate raw-parent symmetries, inherit BSE band counts if no window keys are set, and stage `bse.in`.

When omitted, auto-discovered as the unique `[cohsex]` `*.in` file in the parent run directory (refuses with `GATE downfold_parent_input_missing` or `GATE downfold_parent_input_ambiguous` if 0 or >1 exist).
{: .kw-details }

### `parent_centroids_file` {: .kw data-type="path" data-default="empty" }
Override for the parent centroid table. When omitted, resolved from `parent_input_file`, sibling `zeta_q.h5`, or matching sibling tables in the parent directory.

### `centroids_file_small` {: .kw data-type="path" data-default="empty" }
Precomputed small orbit-closed centroid coordinate table for `mode = overlap`. When omitted under `mode = overlap`, fresh orbit-closed BSE-window centroids are generated automatically.

### `w0_lr_file` {: .kw data-type="path" data-default="empty" }
Optional sidecar HDF5 file carrying group `W0_lr` (e.g., produced by `gw.downfold_run.reconstruct_w0_lr_sidecar`) for legacy parent bundles written without `W0_lr`.

**Retained band window**

Specify at most one spelling. If all window keys are omitted, the driver auto-inherits `number_val_bands_fine` / `number_cond_bands_fine` (falling back to `*_coarse`) from `parent_input_file`.

### `bse_val_bands`, `bse_cond_bands` {: .kw data-type="int" data-default="inherited from parent deck" }
Preferred VBM-centered symmetric BSE window $[n_{\mathrm{occ}} - N_v,\; n_{\mathrm{occ}} + N_c)$, matching `bse.bse_jax`. Both must be given together when set explicitly.

### `band_range` {: .kw data-type="str" data-default="empty" }
Symmetric retained window `lo:hi`, 0-based half-open absolute band indices into the stored wavefunctions (sets both legs equal).

### `band_range_left`, `band_range_right` {: .kw data-type="str" data-default="empty" }
Explicit left/right legs $m, n$ of $\rho_{mn}=\psi^*_m\psi_n$ as 0-based half-open `lo:hi` ranges. Equal legs are the BSE shape; unequal legs are accepted as unvalidated for $\Sigma$.

### `n_val`, `n_cond` {: .kw data-type="int" data-default="retired" }
Retired legacy band-0 shorthand. Setting either raises `GATE downfold_retired_n_val` directing to `bse_val_bands`/`bse_cond_bands` or `band_range`.

**Basis size and conditioning**

### `mu_small` {: .kw data-type="int | auto | <N>x" data-default="auto (overlap) / required (cur)" }
Target size $N_{\mu_S}$ of the small basis.

Under `mode = overlap`: optional when `centroids_file_small` is supplied; `auto` invokes the interior ISDF count rule at `downfold_tolerance_mev`; a multiplier such as `16x` sets $N_{\mu_S} \approx 16 \cdot N_{\mathrm{win}}$; an integer sets the target point count. Under `mode = cur`: positive integer point budget spent in whole symmetry orbits, or `auto` for the eigenvalue rank ceiling of $S_{LL}(\bq=0)$ (warns that rank is not accuracy).
{: .kw-details }

### `downfold_rcond` {: .kw data-type="float" data-default="1e-8" }
Relative eigenvalue cutoff $\lambda \le \mathrm{rcond}\,\lambda_{\max}$ on $S_{SS}(\bq)$, matching GW `zeta_rcond = 1e-8` and capping pseudo-inverse amplification at $1/\mathrm{rcond}$. Must lie in $(0, 1)$.

### `downfold_tolerance_mev` {: .kw data-type="float" data-default="1.0" }
Target exchange/BSE error bar in meV (`1.0` to `10.0`) passed to the interior ISDF count rule when `mode = overlap` auto-generates fresh centroids (`mu_small = auto`).

### `downfold_select_tol` {: .kw data-type="float" data-default="sqrt(eps)" }
Pivoted-Cholesky stopping tolerance for `mode = cur`, relative to the largest Gram diagonal. Must lie in $(0, 1)$.

**Residual check & execution**

### `mode` {: .kw data-type="enum" data-default="overlap" }
`overlap` (default) projects onto fresh BSE-window centroids (`centroids_file_small` or auto-generated) without forming $S_{LL}$. `cur` selects an orbit-closed subset of parent centroids from 1-$\bq$ $S_{LL}(\bq=0)$.

`overlap` `cur`
{: .kw-values }

### `plan` {: .kw data-type="enum" data-default="auto" }
`auto` and `distributed` both select the single 1-$\bq$ $Q_{\mathrm{ibz}}$ 2D-sharded plan (a single device is its $P = 1$ case). The retired all-$\bq$ `local` plan refuses (`GATE downfold_plan_local`).

`auto` `distributed`
{: .kw-values }

### `report_residual` {: .kw data-type="bool" data-default="false" }
When `true`, builds 1-$\bq$ $S_{LL}(\bq)$ and computes $\epsilon_W(\bq)$ for `W0_qmunu` and `V_qmunu` via 2D SUMMA `panel_matmul`.

### `residual_refuse_above` {: .kw data-type="float" data-default="empty = report only" }
When `report_residual = true`, refuses to keep the child bundle if the worst $\epsilon_W(\bq)$ exceeds this threshold (`GATE downfold_residual_above_limit`).

### `memory_per_device_gb` {: .kw data-type="float" data-default="0.0" }
Optional per-device memory budget cap in GB (`0.0` = auto-detect from runtime). Honored by `MEMORY PLAN` and `lxkit.memory`.

### `write_bse_deck` {: .kw data-type="bool" data-default="true" }
When `true`, writes a ready-to-run `<output_restart>/bse.in` copied from `parent_input_file` with absolute path resolution and `centroids_file` pointed to the child centroid table.

### `verbose` {: .kw data-type="bool" data-default="false" }
When `true`, emits DEBUG diagnostics under each stage (equivalent to `--verbose` or `LORRAX_DEBUG_PRINT=1`).

**Command line**

### `--report-file` {: .kw data-type="path" data-default="downfold.out" }
Human-readable 92-column calculation report. Relative paths resolve inside `output_restart` (or beside the input file if `output_restart` is unset).

### `--px`, `--py` {: .kw data-type="int" data-default="the startup square mesh" }
Device-mesh rows and columns; given together, square meshes only.

### `--print-schema` {: .kw data-type="flag" data-default="off" }
Prints every `[downfold]` input-file key with its default to stdout without starting JAX, then exits.

## Output format {: #output }

Tensor outputs live under `<output_restart>/tmp/`; `bse.in` and `downfold.out` live in `<output_restart>/`. Whenever the parent is wedge-stored, the child bundle is written natively on the parent's irreducible $Q_{\mathrm{ibz}}$ wedge with orbit-closed child `QirrTables`.

<div class="file-list" markdown>

`tmp/isdf_tensors_<N_σ>.h5`
:   The downfolded ISDF tensor file in the standard GW restart format (native $Q_{\mathrm{ibz}}$ wedge, `W0_lr`, covariant head wings, child `zeta_fit_windows`, and `downfold_provenance`).

`tmp/centroids_frac_<N_σ>_downfold.txt`
:   Self-contained $N_{\mu_S}$-row child centroid coordinate table (read directly by `bse.bse_jax` under `kgrid_fine` and by `bse.exciton_bands`); its hash is stamped as `@centroids_charge_md5` directly (no `zeta_q.h5` required).

`bse.in`
:   Auto-staged BSE deck (when `write_bse_deck = true`) copied from `parent_input_file` with absolute paths and `centroids_file` pointing to `tmp/centroids_frac_<N_σ>_downfold.txt`.

`downfold.out`
:   92-column production report (`RESOURCES`, pre-flight `MEMORY PLAN`, `INPUT PARAMETERS`, five `[i/5]` stages, `RESULTS` with validation recipe, `TIMING`, `WARNINGS`, `OUTPUT FILES AND INPUTS`).

`tmp/zeta_q.h5`
:   Optional streamed 1-$\bq$ transported $\zeta_{\bq\sigma}(\bG)$ when the parent carries a finished `G_flat` `zeta_q.h5`.

</div>

### Small ISDF tensor file {: #bundle }

Written by `gw.downfold_run.run_downfold` through `SlabIO` and one consolidated rank-0 transaction (`_finalize_child_bundle`). Small root metadata items written via `SlabIO.write_attr` are HDF5 datasets; `@` marks HDF5 attributes; bracketed entries are conditional on parent presence or configuration.

```tree
isdf_tensors_<N_σ>.h5
  @centroids_charge_md5          str          child-table index hash (always stamped)
  [@gw_screening_diagrams]       str          inherited from parent
  [@gw_compute_mode]             str          inherited from parent
  lorrax_io_committed            int          = 1 once committed
  restart_format_version         int64        = 2
  kgrid                          int64[3]
  n_rmu_logical                  int64        N_σ
  coulomb_policy                 bytes        inherited from parent
  band_window_schema             int64
  band_window                    int64[5]     inherited
  band_window_carrier            int64[5]
  band_window_split              int64[2]
  zeta_fit_windows               int64[4]     child's retained window [l0, l1, r0, r1]
  [qp_state_source_provenance]   bytes        inherited
  V_qmunu                        complex[N_q, N_σ, N_σ]   @V_ready, [@q_storage = "ibz"]
  W0_qmunu                       complex[N_q, N_σ, N_σ]   @W0_ready, [@screening_diagrams], [@q_storage = "ibz"]
  [V_qmunu_nohead]               complex[N_q, N_σ, N_σ]   optional twin
  [W0_qmunu_nohead]              complex[N_q, N_σ, N_σ]   optional twin
  [q_irr/]                       native Q_ibz unfold tables stamped onto V/W0/_nohead
  [W0_lr/]                       transported dressed long-range channels (enables srlr)
    Ft                           complex[N_q, N_L, N_σ]   Ft_L @ T_q^H
    P                            complex[N_q, N_L, N_L]   unchanged from parent/sidecar
    gvec                         int[N_q, N_L, 3]
    v                            float64[N_q, N_L]
    q_frac                       float64[N_q, 3]
    @n_z  @sys_dim  @head_kernel  @convention  [@screening_diagrams]
  [G0_mu_nu]                     complex[N_σ]             conj(T_0) g_0
  enk_full                       float64[N_k, N_b]        unchanged
  psi_parent_y                   complex[N_k_parent, N_b, n_s, N_σ]   @psi_layout = "face"
  psi_parent_k_rows              int64[N_k_parent]
  [vhead]                        complex
  [whead]                        complex[n_ω]   @omega_grid, [@screening_diagrams]
  [S_cart_head]                  complex[3, 3]
  [S_cart_head_direct]           complex[3, 3]
  [head_wing_L]                  complex[3, N_σ]          L_L @ T_0^H
  [head_wing_R]                  complex[N_σ, 3]          T_0 @ R_L
  downfold_provenance/
    @downfold_provenance_version int64      = 4
    @mode  @plan  @q_storage     str        overlap|cur, auto|distributed, ibz|full_bz
    @parent_file                 str
    @parent_mu  @mu_small  @mu_small_requested   int64
    @downfold_rcond  @downfold_select_tol        float64
    @window                      int64[4]   left lo, hi, right lo, hi
    @eigen_rank_pool  @select_rank  @eigen_rank_kept   int64
    @selection_granularity       str        orbit | point
    @centroids_file  @centroids_charge_md5       str
    @[parent_centroids_file  parent_centroids_md5  parent_centroids_charge_md5]   str
    @[w0_lr_source  zeta_file]   str
    @r19_anchor                  str
    keep_idx                     int64[N_σ or 0]   parent rows kept (empty in overlap mode)
    retained_rank_per_q          int64[N_q]
    kappa_eff_per_q              float64[N_q]
    [eps_w_W0_qmunu  eps_w_V_qmunu]   float64[N_q]   when report_residual = true
```

Not copied from the parent: `charge_zeta_identity`, `@charge_representation`, the transverse (bispinor) family, and tangential pole-model datasets. `W0_lr/` IS transported whenever present in the parent or provided via `w0_lr_file`, so `w_head_densify = srlr` works natively on downfolded bundles.

### Transported ζ {: #zeta }

```tree
zeta_q.h5
  mf_header/                     copied from the parent zeta_q.h5
  isdf_header/
    centroids/r_mu_fft_idx       int[N_σ, 3]   child centroid rows
    centroids/r_mu_crystal       float[N_σ, 3]
    density  zeta_layout         bytes         zeta_layout = G_flat
    vertex_mu_L                  int32
    gvec_components  ngk  zeta_cutoff_ry       parent's
    zeta_is_done                 bool          = true
  zeta_q_G                       complex128[N_q(parent), N_σ, ngkmax]
```

The run checks $\zeta_{\bq=0,\sigma}(\bG{=}0)$ against the separately transported `G0_mu_nu` and prints the parity verdict.

## Refusals {: #refusals }

!!! refuses
    - An input file with no section, a section other than `[downfold]` (for example a GW `[cohsex]` deck), an unknown key, or INI syntax errors (`GATE downfold_missing_section`, `GATE downfold_wrong_section`, `GATE downfold_unknown_keys`, `GATE downfold_parse_error`).
    - `source_restart` or `output_restart` unset; `source_restart` missing or ambiguous (`GATE downfold_source_missing`, `GATE downfold_bundle_missing`, `GATE downfold_bundle_ambiguous`); `output_restart == source_restart` (`GATE downfold_same_source_and_output`).
    - `parent_input_file` missing on disk, or auto-discovery finding 0 or >1 `[cohsex]` decks in the parent directory (`GATE downfold_parent_input_missing`, `GATE downfold_parent_input_ambiguous`).
    - Legacy `n_val` / `n_cond` set (`GATE downfold_retired_n_val`); conflicting or incomplete window spellings; empty or out-of-bounds `band_range` or VBM-centered BSE window (`GATE downfold_window_ambiguous`, `GATE downfold_bse_window_bounds`, `GATE downfold_window_missing`).
    - Invalid `mode` (only `overlap` and `cur` are accepted), retired `plan = local` (`GATE downfold_plan_local`), or invalid `plan`.
    - Invalid `mu_small` (unset under `mode = cur`, multiplier `<N>x` under `mode = cur`, `< 1`, or above the `cur` rank ceiling).
    - `downfold_rcond` or `downfold_select_tol` outside $(0, 1)$; `downfold_tolerance_mev` outside $[1.0, 10.0]$; negative `memory_per_device_gb`.
    - Missing `centroids_file_small` or `w0_lr_file` (`GATE downfold_centroids_file_small_missing`, `GATE downfold_w0_lr_file_missing`).
    - Small centroid set not closed under the crystal space group when the parent is wedge-stored (`GATE downfold_small_centroids_not_orbit_closed`).
    - Worst $\epsilon_W(\bq)$ above `residual_refuse_above` when `report_residual = true` (`GATE downfold_residual_above_limit`): the child bundle is removed.
    - Raw-parent $k$-rows disagreeing with the authenticated WFN symmetry plan (`GATE downfold_parent_k_rows_mismatch`), or parent centroid row count mismatching $\mu_L$ (`GATE downfold_parent_centroids_count`).
