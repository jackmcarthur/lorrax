# Centroids utility

`centroid.kmeans_cli` Selects $N_\mu$ ISDF interpolation points: orbit-closed k-means plus off-grid Coulomb refinement (default), or FFT-grid sketched QRCP pruning.
{: .page-summary }

<div class="workflow-map" data-driver="centroids" data-page="files"></div>

Selects the $N_\mu$ real-space points $\br_\mu$ in the unit cell for ISDF pair-density interpolation,
{: .lead }

$$
\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br) \approx \sum_\mu \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n\bk+\bq}(\br_\mu).
$$

Points are closed under the crystal's space group so quasiparticle degeneracies stay exact and GW/BSE operate on irreducible $\bk$ and $\bq$ wedges. By default, `n_centroids = auto` and `--refine auto` pick the count from wavefunction densities and refine points off the FFT grid using the Coulomb kernel in `lorrax.toml`.

<div class="glance" markdown>

Invoke
:   `python -m centroid.kmeans_cli -i lorrax.toml` (optional positional `n_centroids`, default `auto`)

Reads
:   `lorrax.toml` (`-i`; legacy `[cohsex]` INI also supported), `WFN.h5`

Writes
:   `centroids_frac_<N><suffix>.txt`, `kmeans<suffix>.out` (optional `kmeans_centroids.png` with `--plot`)

Channel
:   `scalar` (charge Gram) · `current` (transverse three-current Gram for 4c bispinor GW)

</div>

## Left and right band windows {: #windows }

Pair densities couple a left state $m \in L$ with a right state $n \in R$:

$$
\underbrace{\psi^*_{m\bk}(\br)}_{\text{left},\ m\in L}\;\underbrace{\psi_{n\bk+\bq}(\br)}_{\text{right},\ n\in R} \approx \sum_\mu \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n\bk+\bq}(\br_\mu).
$$

$L$ holds all occupied bands plus the GW conduction window (`ncond` or `number_bands_protected`); $R$ holds all bands in `WFN.h5` (covering every band reached by $\chi^0$ and $\Sigma$ sums). Omitting high-conduction $\times$ high-conduction pairs reduces $N_\mu$, directly cutting downstream $N_\mu^2$ and $N_\mu^3$ costs.

## Spinor wavefunctions {: #spinors }

On two-component (spinor) WFNs, the charge pair density is spin-traced:

$$
\psi^\dagger_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br) = \sum_{s=\uparrow,\downarrow}\psi^*_{m\bk s}(\br)\,\psi_{n\bk+\bq\,s}(\br).
$$

Scalar and 2c spinor GW use the default `--density-mode scalar` ($L, B$ in the $4S$ budget count Kramers pairs). Four-component bispinor GW (`relativity = "4c"`) also needs an orbit-closed FFT-grid current set via `--density-mode current` ([Centroid selection §5.3](../theory/centroid-selection.md#cs-current)).

## How the points are chosen {: #what }

<figure class="flowchart" markdown>
[![ISDF centroid selection](../assets/figures/k1.png)](../assets/figures/k1.png)
<figcaption><strong>Fig. K1.</strong> Unrefined pool path (`--refine none`, `--density-mode current`, or when `--refine auto` falls back): feature weight $w(\br)$, oversampled orbit-closed Lloyd k-means, Khatri–Rao Gaussian sketch, blocked column-pivoted QR in whole orbits, and the $\zeta$ fit.</figcaption>
</figure>

- **Default (`--refine auto`, `--start density`):** When eligible (see [`--refine`](#-refine)), weighted k-means places $N_\mu$ points on the occupied charge density with no pruning, then moves one representative per orbit off the FFT grid down the Coulomb fit error $J$ ([Centroid selection §6](../theory/centroid-selection.md#cs-refine)). Stage 2 places start 1 only; Stage 3 lazily tries additional seeds until the probe-estimated near-gap bare-exchange error (`x_near`) meets `--tolerance` ([`--starts`](#-starts)), writing the start with the lowest `x_near`.
- **Fallback / unrefined (`--start pool`):** Runs Fig. K1—orbit-closed Lloyd k-means on $\lceil 3 N_\mu \rceil$ FFT-grid candidates weighted by $s(\br)^{5/6}$, followed by star-wedge-accelerated Gaussian sketching and blocked QRCP in whole orbits ([Centroid selection §2–3](../theory/centroid-selection.md)).

!!! note
    Always pass `-i lorrax.toml` so $L$ matches your GW `ncond` and refinement uses the GW Coulomb truncation. Without `-i`, `./WFN.h5` is read, $L$ widens to all bands with a warning, and refinement cannot run.

## How many points {: #count }

`centroid.count_rule`
{: .in-code }

With `n_centroids = auto`, LORRAX evaluates the Thomas–Fermi / Weyl phase-space floor $N_\mathrm{floor}(J_v)$ directly from the FFT-grid window densities (vacuum contributes zero; independent of the $\bk$-grid; [Centroid selection §4.3](../theory/centroid-selection.md#cs-count)):

$$
N_\mu^{\mathrm{refined}} = 1.10 \times 1.45 \times N_\mathrm{floor}(J_v), \qquad
J_v = \min\!\left(10^{-3},\; 1.16\times10^{-6}\,\Big(\frac{\epsilon}{5\ \mathrm{meV}}\Big)^{1.73}\Big(\frac{B}{N_\mathrm{occ}}\Big)^{1.34}\right).
$$

Unrefined runs use $N_\mu^{\mathrm{unrefined}} = 1.65\,N_\mu^{\mathrm{refined}}$ (refinement saves 32–56% in $N_\mu$). Here $B$ and $N_\mathrm{occ}$ are spinor band counts, and $\epsilon$ (`--tolerance`, default `5` meV, range `1`–`10`) targets RMS $\Sigma^x$ error within 10 eV of the gap.

- **Calibration:** Across 15 bulk and monolayer cells at 5 meV, refined `auto` hits 1.0–6.0 meV RMS near-gap $\Sigma^x$ (14/15 $\le 5$ meV).
- **Deep shells & GW QP energies:** Semicore levels (10–100 eV below the gap) converge later ($<9$ meV at $1.15\times$), and large-band-sum GW QP energies can need $1.4$–$1.8\times$ when tangential $W$ pole count scales with $N_\mu$. Pass an explicit count or lower `--tolerance` if needed.
- **Report:** Default `kmeans.out` prints compact `count rule`, `occupied edge`, and `safe budget` ($4S$, [ISDF §4.1](../theory/isdf.md#isdf-budget)) rows in `RESULTS`; `--verbose` or `[system] verbose = true` prints the full `POINT COUNT RULE` block.

## Running {: #run }

=== "Local"
    ```bash
    uv run python -m centroid.kmeans_cli -i lorrax.toml
    ```
=== "Perlmutter"
    ```bash
    srun --kill-on-bad-exit=1 -N 1 -n 4 -c 16 --cpu-bind=threads --threads-per-core=1 \
      --gpus-per-node=4 lorrax-run python -u -m centroid.kmeans_cli -i lorrax.toml
    ```
=== "Frontera"
    ```bash
    $LORRAX_PY -u -m centroid.kmeans_cli -i lorrax.toml
    ```

Run in the `lorrax.toml` directory; outputs land in the working directory. Minimal shared `lorrax.toml`:

```toml
[system]
coulomb_truncation = "none"   # "none" (3D bulk), "slab" (2D), "box" (0D)
kgrid              = [2, 2, 2]
wfn_file           = "WFN.h5"

[gw]
calculation          = "g0w0"
frequency_dependence = "tangential"
number_bands         = 64
nval                 = 4
ncond                = 4
sigma_omega_range    = [-8.0, 8.0]
broadening           = 0.25

[centroids]
n_centroids = "auto"
refine      = "auto"
```

In `[gw]`, $(\omega_{\max}-\omega_{\min})/\eta$ (from `sigma_omega_range` and `broadening`) sets the real-time minimax node count and runtime of $\Sigma$. `kmeans_cli` itself reads only `wfn_file`, `coulomb_truncation`, `kgrid`/`kshift`, `ncond` (or `number_bands_protected`), `relativity`, GW Coulomb settings for refinement, and `[centroids]`. When `[gw] centroids_file` is omitted, downstream drivers automatically pick up a unique `centroids_frac_*.txt` (and `centroids_frac_*_current.txt` for `relativity = "4c"`) in the deck directory. Legacy `[cohsex]` INI decks remain supported (`python -m common.deck_toml gw.in -o lorrax.toml` converts them).

## Common calculations {: #recipes }

??? treatment recipe "Default GW points (auto count + Coulomb refinement)"
    With the `lorrax.toml` above (2-atom Si, $2\times2\times2$ $\bk$-grid, 8 spinor occupied bands, 64 bands):

    ```bash
    python -m centroid.kmeans_cli -i lorrax.toml
    ```

    Stage 2 places start 1 only; Stage 3 refines lazily until probe `x_near <= 5` meV:

    ```text
    [2/3] Weighted k-means                                                              12:00:03
    --------------------------------------------------------------------------------------------
          target         240 candidates = 5 orbit representatives x 48 operations
          start 1        seed 0: 240 grid points

          => start 1 of 240 grid points (up to 10 starts) after orbit unfold and FFT snap  1.2 s
    [3/3] Coulomb refinement                                                            12:00:05
    --------------------------------------------------------------------------------------------
          start 1        seed 0, 240 points: J 1.1340e-03 -> 3.5914e-06; exchange error near the
                         gap 1.00 meV (probe estimate)
          J              1.1340e-03 -> 3.5914e-06 in 65 evaluations, lattice (483840, 483840,
                         483840)
          exchange error 1.00 meV rms (max 2.64) over k and the 10 bands within 10 eV of the
                         gap, estimated from the probes; 5 meV asked

      [12:00:08] Wrote centroids_frac_240.txt (orbit-closed)                             14.8 KB
                 written to   /work/si_2x2x2/centroids_frac_240.txt
                 dimensions   240 centroids on (483840, 483840, 483840)

          => refined 240 centroids (J 1.134e-03 -> 3.591e-06)                              3.2 s
    ```

    Off-grid refined tables work in **scalar and 2c spinor GW, BSE (including `kgrid_fine`, `bsemat_export`, `exciton_bands`), downfold, static-$W$ rebuild, `epsmat_export`, and `htransform`**. Only **4c bispinor GW** and **TD-aGW** require FFT-box points (`auto` skips refinement for 4c decks).

??? treatment recipe "Tighter tolerance or explicit count"
    ```bash
    python -m centroid.kmeans_cli -i lorrax.toml --tolerance 2     # auto count at 2 meV
    python -m centroid.kmeans_cli 600 -i lorrax.toml               # explicit count
    ```

??? treatment recipe "Unrefined FFT-box points, or 4c current-channel points"
    ```bash
    python -m centroid.kmeans_cli -i lorrax.toml --refine none
    python -m centroid.kmeans_cli 400 -i lorrax.toml --density-mode current --refine none
    ```

    Current mode requires an explicit integer count, symmetries enabled, and `--oversample > 1`; it writes `centroids_frac_<N>_current.txt` and `kmeans_current.out`.

## Keywords {: #keywords }

### `lorrax.toml` keys

`[centroids]` accepts five keys (`n_centroids`, `refine`, `density_mode`, `seed`, `fit_window`); unknown keys stop with an error. `kmeans_cli` also reads `[system]` (`coulomb_truncation`, `kgrid`, `kshift`, `wfn_file`, `verbose`), `[gw]` (`ncond` or `number_bands_protected`, `relativity`, Coulomb flags), and `[expert] memory_per_device_gb` (`0.0` = auto).

| Table & key | Default | Role |
|---|---|---|
| `[system] coulomb_truncation` | required | `"none"` (3D), `"slab"` (2D), or `"box"` (0D); refinement supports 2D/3D (`"box"` falls back under `auto`). |
| `[system] kgrid` | optional | Verified against `WFN.h5` when set (`kshift` optional, default `[0,0,0]`). |
| `[system] wfn_file` / `verbose` | `"WFN.h5"` / `false` | Wavefunction path; `verbose = true` (or `--verbose`) prints full `POINT COUNT RULE`. |
| `[gw] ncond` | required* | Protected conduction bands; sets $L = [0, n_\mathrm{val}+\texttt{ncond})$. (*Or `number_bands_protected`.) |
| `[centroids] n_centroids` | `"auto"` | Target count; pass a positional CLI integer to override `auto` explicitly. |
| `[centroids] refine` / `density_mode` | `"auto"` / `"scalar"` | Refinement mode (`auto`/`coulomb`/`none`) and channel (`scalar`/`current`). |
| `[centroids] seed` / `fit_window` | `0` / unset | RNG seed; explicit `L0:L1,R0:R1` 0-based half-open band windows. |

Core CLI arguments
{: .kw-group }

### `n_centroids` {: .kw data-type="int or auto" data-default="auto" }
Optional positional count or `auto` (count rule at `--tolerance`). Written count may differ slightly due to whole symmetry orbits; `--density-mode current` requires an explicit integer.

### `-i`, `--input` {: .kw data-type="path" data-default="unset" }
Path to `lorrax.toml` (or legacy `[cohsex]` INI). Required for `--refine coulomb`.

### `--refine` {: #-refine .kw data-type="enum" data-default="auto" }
Off-grid Coulomb refinement. `auto` refines when eligible (charge channel, `-i` deck, non-bispinor, insulator, full uniform $\bk$-grid, 2D/3D Coulomb settings, peak memory $\le 85\%$ of a GPU) and otherwise falls back to `pool` with reason logged; `coulomb` requires eligibility; `none` skips refinement.

`auto` `coulomb` `none`
{: .kw-values }

### `--tolerance` {: #-tolerance .kw data-type="float (meV)" data-default="5.0" }
Target near-gap $\Sigma^x$ RMS error in `[1.0, 10.0]` meV; sets `auto` count and multi-start stopping threshold.

### `--start` {: #-start .kw data-type="enum" data-default="auto" }
Initial placement: `density` (occupied charge density, no pruning) or `pool` (oversampled k-means + sketched QRCP). `auto` uses `density` when refining the charge channel and `pool` otherwise.

`auto` `density` `pool`
{: .kw-values }

### `--starts` {: #-starts .kw data-type="int" data-default="0 (auto)" }
k-means seeds (`--seed`, `--seed + 1`, …) tried under `density` start + refinement. `0` runs seeds lazily until probe `x_near <= --tolerance` (max 10 for $<12$ orbits, else 3); positive $K$ runs all $K$. Writes the lowest `x_near`.

### `--no-symmetries` {: #-no-symmetries .kw data-type="flag" data-default="off" }
Disable atomic space-group orbit closure and select literal points. Not supported with `--density-mode current`.

### `--density-mode` {: #-density-mode .kw data-type="enum" data-default="scalar" }
`scalar` (charge pair densities) or `current` (three stacked Dirac-current channels for 4c bispinor GW; requires 2c WFN, symmetries on, `--oversample > 1`, explicit integer count).

`scalar` `current`
{: .kw-values }

Additional and experimental CLI flags
{: .kw-group }

| Flag | Default | Description |
|---|---|---|
| `--fit-window` | unset | Explicit 0-based half-open `L0:L1,R0:R1` windows (must start at 0 and cover occupied bands). |
| `--seed` | `0` | Seed for k-means++ (density-weighted random if $N_\mu > 0.10 N_r$), pruning sketch, and probes. |
| `--out-suffix` / `--plot` | `""` or `_current` / off | Output filename suffix; `--plot` saves `kmeans_centroids.png` (headless). |
| `--oversample` / `--weight-power` | `3.0` / `5/6` | Pool multiplier (`1.0` disables pruning); Lloyd mass exponent $P$ ($5/6 \Rightarrow n \propto s^{1/2}$). |
| `--sketch-rows` / `--sketch-gamma` | `0` (auto) / `0.7` | Sketch rows $N_\mu + \max(64, \lceil 0.1 N_\mu \rceil)$; in-block acceptance cut in $(0, 1]$. |
| `--sketch-block` | `0` (auto) | Orbits per QRCP block; auto caps at **4096** candidate columns (lowered to fit a 1 GiB tile). |
| `--semicore-bands` | from atoms | Override $N_\mathrm{sc}$ in verbose `by hand` check (e.g., charged cells). |
| `--refine-iterations` | `200` | L-BFGS cap (stops when $J$ drops $<3\%$ over 5 steps; cap errors under `coulomb`, keeps last under `auto`). |
| `--refine-probes` | adaptive | Probes per $\bq$ ($\ge 2$): `16` for `ngkmax <= 16384`, else $\max(8, \min(16, \lceil 64/N_q \rceil))$ (1 largest-$v_\bq(\bG)$ + $P-1$ random; `4` + `8` validation on `face`). |
| `--refine-step` | `kernel` | `kernel` (exact bands) or experimental `face` (2D-sharded Grams on a band sketch, full $\bk/\bq$ grid). |
| `--refine-sketch` / `--refine-face-route` | `K,K,2K` / `auto` | Experimental (`face` only): `L,O,V` sketch sizes (`0` = exact); `auto`/`owners` vs `mesh` (cuSOLVERMp). |
| `--refine-stop-at` | `0.0` (off) | Experimental: stop descent once probe `x_near <= F * --tolerance`. |

## Output format {: #output }

<div class="file-list" markdown>

`centroids_frac_<N><suffix>.txt`
:   Rank-0 fractional coordinates: `%.6f` triples on the FFT grid, or exact rationals `n1/M1 n2/M2 n3/M3` with `# refine: ...` and `# centroid lattice: M1 M2 M3` after refinement. Header records WFN, band windows, symmetry closure, $4S$, and (on pool starts) `pool rank=`.

`kmeans<suffix>.out`
:   92-column report in order: banner, `RESOURCES`, `PARAMETERS`, `INPUT FILES`, `WAVEFUNCTIONS (WFN.h5)`, `MEMORY PLAN`, stages (`[1/N]`…`[N/N]` + file-write card), optional `POINT COUNT RULE` (`verbose = true`), compact `RESULTS`, `TIMING`, `WARNINGS`, and `OUTPUT FILES AND INPUTS`.

</div>

Downstream drivers hash integer rows and lattice extents; replacing a centroid file invalidates existing `tmp/zeta_q.h5` and `tmp/isdf_tensors_<N>.h5`.

## Errors and unsupported inputs {: #refusals }

!!! warning "Stops with an error"
    - **Counts & options:** non-positive/non-`auto` `n_centroids`, $N_\mu > N_r$, $N_\mu$ smaller than every orbit, `--tolerance` outside `[1, 10]`, `--weight-power <= 0`, `--semicore-bands < 0`, `--sketch-gamma` outside `(0, 1]`, `--sketch-rows < 0` or `--sketch-block < 0`, `--sketch-rows` below `n_centroids` or paired with `auto`, `--starts < 0`, or `--starts > 1` without density start + refinement.
    - **Deck & windows:** missing `coulomb_truncation` (or `sys_dim`) or `ncond` (or `number_bands_protected`), unknown TOML keys, `kgrid`/`kshift` mismatching `WFN.h5`, malformed `--fit-window`, windows dropping occupied bands or exceeding `WFN.h5` bands, or pruning top band $> 0.5\,n_{\bG,\max} n_\mathrm{spinor}$.
    - **Current mode:** `--density-mode current` with `auto`, `--start density`, `--no-symmetries`, `--oversample <= 1`, or a scalar WFN.
    - **Face-step options (error even under `auto`):** invalid `--refine-step` / `--refine-face-route`, malformed `--refine-sketch`, or `--refine-sketch` / `--refine-face-route` without `--refine-step face`.
    - **Refinement preflight & runtime:** `--refine-probes < 2`, `--refine-iterations < 1`, ineligible decks/occupations/$\bk$-grids/lattice/memory $>85\%$ GPU (error under `coulomb`, pool fallback with reason logged under `auto`); non-convergence under `coulomb`, colliding rows or site-symmetry change, broken orbit closure, cross-rank digest mismatch, or face-step HBM/route overflow.

Numerical rank deficiency during QRCP logs a warning/note rather than stopping; extra points remain as quadrature points.
