# Centroids utility

`centroid.kmeans_cli` The ISDF interpolation points, selected by weighted k-means and pruned by column-pivoted QR on a Gaussian sketch, optionally refined off the FFT grid by the Coulomb-weighted fit error.
{: .page-summary }

<div class="workflow-map" data-driver="centroids" data-page="files"></div>

Selects the $N_\mu$ real-space points $\br_\mu$ in the unit cell that the ISDF fit uses. ISDF samples the wavefunctions $\psi_{n\bk}$ at these points and approximates every pair density by an expansion in interpolating vectors $\zeta_{\bq\mu}(\br)$,
{: .lead }

$$
\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br) \approx \sum_\mu \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n\bk+\bq}(\br_\mu).
$$

The points are chosen to respect the symmetries of the crystal's space group, so every operation maps the set onto itself. As a result the self-energy keeps the symmetry of the crystal, degenerate quasiparticle levels stay degenerate, and the GW and BSE runs can work on the irreducible wedges of k and q.

The utility reads the wavefunctions from `WFN.h5`. It reads the GW input input file for the band counts that set the fit windows below, and for the name of the wavefunction file. Nothing else in the input file affects the selection. With `--refine coulomb` the Coulomb keys of the GW run (`sys_dim`, `bare_coulomb_cutoff`, `mc_average_vcoul_body`, `vhead`, `head_correction`, `head_minibz_average`) set the kernel of the refinement. It writes the centroid table that the input file names with `centroids_file`.

<div class="glance" markdown>

Invoke
:   `python -m centroid.kmeans_cli n_centroids -i gw.in`, with `auto` or a number for `n_centroids`

Reads
:   input file (`-i`), `WFN.h5`

Writes
:   `centroids_frac_<N>.txt`, `kmeans.out`

Channel
:   `scalar` (charge Gram) · `current` (transverse three-current Gram)

</div>

## Left and right band windows {: #windows }

Each pair density in the fit is a product of two wavefunctions, which we call the left and right factors:

$$
\underbrace{\psi^*_{m\bk}(\br)}_{\text{left},\ m\in L}\;\underbrace{\psi_{n\bk+\bq}(\br)}_{\text{right},\ n\in R} \approx \sum_\mu \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n\bk+\bq}(\br_\mu)
$$

The two factors are drawn from different sets of bands. To compute the matrix elements of Σ, or to update Σ self-consistently in QSGW, the run needs products of a band in the quasiparticle window with every band of the band sum. The quasiparticle bands therefore go in the left window $L$, and the high conduction bands, which enter only through the sum, go in the right window $R$ together with everything else. Products of two high conduction bands never appear, so the fit does not have to reproduce them, and the basis can be smaller than a fit over all pairs would need.

- **The points respect the crystal's symmetry.** The set is closed under the space group, so Σ and the quasiparticle energies keep the symmetry of the crystal.
- **The fit covers two band windows.** The left window holds the protected bands, which are every occupied band and the low conduction bands that GW corrects. The right window holds every band the band sums reach, by default every band in `WFN.h5`.
- **The basis size sets the cost.** The points become the basis of the whole run. $G^{\gtrless}_\bk(\br_\mu,\br_\nu;t)$ is sampled at them and $W_\bq(\mu,\nu;z)$ is written in the ζ basis, so $N_\mu$ controls the expense of every later step.

## Spinor wavefunctions {: #spinors }

On a two-component (spinor) WFN, each pair density in the fit is the sum of the spin-up and spin-down products,

$$
\psi^\dagger_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br) = \sum_{s=\uparrow,\downarrow}\psi^*_{m\bk s}(\br)\,\psi_{n\bk+\bq\,s}(\br).
$$

This spin-traced density is the charge density that standard GW screens, and the default `--density-mode scalar` selects points for it. The window widths $L$ and $B$ of the count budget then count Kramers pairs. A four-component (bispinor) run also screens the transverse current, which needs a second point set selected with `--density-mode current`. That case is more involved and is described on [Centroid selection §5.3](../theory/centroid-selection.md#cs-current).

## How the points are chosen {: #what }

<figure class="flowchart" markdown>
[![ISDF centroid selection](../assets/figures/k1.png)](../assets/figures/k1.png)
<figcaption><strong>Fig. K1.</strong> The selection and its consumer, top to bottom: the feature weight $w(\br)$ from the band-window densities; weighted Lloyd k-means for an oversampled candidate pool; the Gaussian sketch of the pair densities on the candidates; the blocked column-pivoted QR, which keeps whole symmetry orbits until the point budget is spent; and the $\zeta$ fit on the selected points.</figcaption>
</figure>

The weight is the diagonal of the $\bq = 0$ pair-density Gram over the left and right band windows $L$ and $R$, $s(\br) = \sum_\bk w_\bk\,\rho^L_\bk(\br)\,\rho^R_\bk(\br) = K(\br,\br)$, and Lloyd's mass is $w(\br) = s(\br)^{5/6}$, which places points with density $\propto s^{1/2}$; occupations do not enter. Lloyd places $\lceil 3\,N_\mu\rceil$ candidates as orbit representatives. Each representative is snapped to the FFT grid and then unfolded by the space group of the decorated atoms, so every orbit lands exactly on grid points. Column-pivoted QR on a Gaussian sketch of the candidates' pair densities, whose expected Gram is $K(\br_a,\br_b)$, then keeps the candidates that add the most independent directions, admitting or rejecting whole orbits, never single points, until $N_\mu$ points are used. With `--refine coulomb` a last stage moves one representative per orbit, inside its site-symmetry subspace, down the Coulomb energy of the fit error at every $\bq$, and writes the set on a finer centroid lattice ([Centroid selection §6](../theory/centroid-selection.md#cs-refine)). The written set is therefore closed under every spatial operation, including improper and nonsymmorphic ones ([Centroid selection §5](../theory/centroid-selection.md#cs-symmetry)). The objective, the Gram and the limits of the method are on [Centroid selection](../theory/centroid-selection.md); the fit that consumes the points is on [ISDF and V(q)](../theory/isdf.md).

!!! note
    The selection must be made against the band window that $\Sigma^c$ and $\chi^0$ consume. The default right window is every band in `WFN.h5`, and the default left window is the occupied bands plus the input file's `ncond` protected conduction bands, so always pass `-i`. For the count, see [How many points](#count) below.

## How many points {: #count }

`centroid.count_rule`
{: .in-code }

The count that a tolerance on the bare exchange $\Sigma^x$ needs follows from numbers the run already has: the tops $L$ and $B$ of the left and right windows and the occupied bands $N_\mathrm{occ}$, all in spinor bands (a scalar file counts each band twice), and the atoms in the cell $N_\mathrm{at}$. The $\bk$ grid does not enter.

1. **Semicore.** $N_\mathrm{sc}$ is the number of electrons in shells below each atom's outermost $s$ shell that the pseudopotentials keep (Na 2s2p: 8; Ga or Br 3d: 10; Ni 3s3p3d: 16). The selector takes it as the electrons of the file minus the outer-shell electrons of its atoms. It is the only input that depends on the species.
2. **Volume.** $s'^3 = \big[(L-N_\mathrm{sc})^{1/3} + (B-N_\mathrm{sc})^{1/3}\big]^3 + 6\,N_\mathrm{sc}$.
3. **Skin.** $b = 0.1425\,N_\mathrm{at}^{1/3} + 0.0157\,\big(L^{1/3}+B^{1/3}\big)$.
4. **Residual.** $J_v = J_0\,(B/N_\mathrm{occ})^{p}$, with $(J_0, p) = (3.10\times10^{-6},\,1.43)$ for 10 meV RMS on $\Sigma^x$, $(1.16\times10^{-6},\,1.34)$ for 5 meV and $(9.4\times10^{-8},\,1.34)$ for 1 meV.
5. **Count.** $N = 1.10 \times 1.45 \times \tfrac12\big[s' + b\,\ln(1.86\times10^{-4}/J_v)\big]^3$ for points refined with `--refine coulomb`, and 1.65 times more without refinement.

Give `auto` in place of the count to select the predicted number; `--tolerance 1` or `--tolerance 10` picks one of the other two tolerances. `kmeans.out` prints every step for the windows of the run, here silicon with windows 16 and 52:

```text
POINT COUNT RULE
----------------
  windows          L = 16, B = 52 (window tops, spinor bands); N_occ = 8; N_at = 2
  semicore         N_sc = 0 = 8 electrons - 8 outer-shell (2 Si x 4)
  volume           s'^3 = [(L - N_sc)^1/3 + (B - N_sc)^1/3]^3 + 6 N_sc = 244
  skin             b = 0.1425 N_at^1/3 + 0.0157 (L^1/3 + B^1/3) = 0.278
  residual         J_v = 1.16e-6 (B/N_occ)^1.34 = 1.42e-5 at 5 meV RMS on Sigma_x
  floor            N_floor = 1/2 [s' + b ln(1.86e-4/J_v)]^3 = 169
  predicted N      269 refined (1.10 x 1.45 x floor); 445 unrefined (x 1.65)
  other tolerances 10 meV: 234 refined, 386 unrefined; 1 meV: 359 refined, 592 unrefined
  this run         268 written, refined: 1.00 x predicted (n_centroids = auto)
  safe budget      4 S = 489: bound for unrefined points on every material measured
```

[Centroid selection §4.3](../theory/centroid-selection.md#cs-count) says where each term comes from and how it was tested.

!!! note "Measured"
    The rule reproduces the exact count of 35 band-window sets in 19 materials to 4.0 % RMS; eight of them were predicted before they were computed (6.9 % RMS). The count is the exchange's: quasiparticle energies needed 1.4 to 1.8 times more points in NiO and Si, because the pole model of $W$ grows with the point count. In 8-atom cells of Si and MgO the exact count stays within 6 % of the rule, and a cell without symmetry needed fewer points than the rule gives. A CrI₃ monolayer with 1018 bands reached 5 meV at 2115 unrefined points, against 5116 from the rule. An `extrapolated` row appears in the block when $L$, $B$ or the atoms per cell lie outside the tested range ($L$ 8–72, $B$ 40–380, 1–8 atoms). The last row, `safe budget`, is $4S$ of [ISDF §4.1](../theory/isdf.md#isdf-budget), the bound for points selected without refinement.

## Running {: #run }

=== "Local"
    ```bash
    uv run python -m centroid.kmeans_cli 400 -i gw.in
    ```
=== "Perlmutter"
    ```bash
    srun -n 4 --gpus-per-task=1 --gpu-bind=closest python -m centroid.kmeans_cli 400 -i gw.in
    ```
=== "Frontera"
    ```bash
    $LORRAX_PY -u -m centroid.kmeans_cli 400 -i gw.in
    ```

Run it in the directory of the GW input file: both output files land in the working directory. The input file lines it reads:

```ini
wfn_file   = WFN.h5
sys_dim    = 3
ncond      = 4
```

After the run, set `centroids_file = centroids_frac_<N>.txt` in the GW input file, with `<N>` the count actually written.

## Common calculations {: #recipes }

Each line below is one calculation. Open it to see the input file and the command. The example is silicon, 2 atoms, spinor wavefunctions on a $2\times2\times2$ $\bk$ grid, 8 occupied bands.

??? treatment recipe "I want the points refined for the Coulomb interaction of my GW run, and the count chosen for me."
    ```ini
    [cohsex]
    wfn_file               = WFN.h5
    sys_dim                = 3     # the Coulomb kernel of the refinement: 3 bulk, 2 slab truncation
    number_bands_protected = 8
    ```

    ```bash
    python -m centroid.kmeans_cli auto -i gw.in --fit-window 0:16,0:52 --refine coulomb
    ```

    `auto` takes the count of [How many points](#count) for the two windows at 5 meV, and the selection runs as usual. The refinement then moves the 268 points, in whole orbits of the crystal's 48 operations, down the Coulomb-weighted fit error $J$ of [Centroid selection §6](../theory/centroid-selection.md#cs-refine). It needs `-i`: the kernel is the one the GW run builds from the same input file. Use the GW input file itself; the three keys above are the least it needs. The run prints

    ```text
    [4/4] Coulomb refinement                                                                    11:11:21
          J              8.8200e-04 -> 8.3163e-06 in 35 evaluations, lattice (483840, 483840, 483840)
          => 268 centroids written to centroids_frac_268.txt closed under the crystal's symmetries  24.6 s
    ```

    and the table ends its header with

    ```text
    # coordinates: x y z = n/M on the centroid lattice (483840, 483840, 483840); 268 unique points
    # intended channels: gamma^0 (charge) ISDF
    # refine: coulomb J 8.820026e-04 -> 8.316303e-06, 35 evaluations, 28 iterates, stopped by: rule, last 5-iterate decrease 0.0243 (rule < 0.03), probes 15+1, q stars 8/8, sys_dim 3, seed 0
    # centroid lattice: 483840 483840 483840
    40644/483840 40644/483840 430781/483840
    ```

    $J$ fell by a factor of 106, and the descent stopped by its rule (less than 3 % over the last five iterates) at iterate 28 of the 60 allowed. On 64 CPU cores the whole workflow step took 2 min 47 s, of which the refinement took 25 s.

    Set `centroids_file` in the GW input file as usual. `lorrax-gw` reads the lattice rows for the charge set of a scalar or spinor input file. A $\zeta$ file or ISDF tensor file in the run directory that was fitted on other points stops the run (`GATE isdf_centroid_lattice`): move it away and the run fits again. The BSE, the bispinor route, the downfold, exciton bands and the Fourier-Hamiltonian interpolation do not read a lattice table yet: give them a table selected without `--refine`.

??? treatment recipe "I want a tighter or a looser point set."
    ```bash
    python -m centroid.kmeans_cli auto -i gw.in --refine coulomb --tolerance 1
    ```

    `--tolerance` is the RMS error of the bare exchange that the count aims at: 5 meV by default, 1 or 10 meV on request. For silicon with windows 16 and 52 the three counts are 359, 269 and 234 refined points. A number in place of `auto` is used as given, and the block in `kmeans.out` then says how it compares with the rule.

## Keywords {: #keywords }

The count goes on the command line, and the input file named with `-i` supplies the input keys. Defaults are read from the argument parser (`src/centroid/kmeans_cli.py`) and the keyword schema (`src/gw/gw_config.py`).

Required
{: .kw-group }

**Command line**

### `n_centroids` {: .kw data-type="int or auto" data-default="required" }
Number of points to select, or `auto` for the count of [How many points](#count); positional.

`auto` takes the count for refined points with `--refine coulomb` and the count for unrefined points otherwise, at `--tolerance`. It is the charge rule: `--density-mode current` needs a number.
{: .kw-details }

The delivered number of centroids may be slightly below `n_centroids`, because the points are selected in symmetric "orbits of points".
{: .kw-details }

**Input keys**

The input file passes through the GW reader, so with `-i` an unknown key or a missing `sys_dim` refuses.

### `ncond` {: .kw data-type="int" data-default="required" }
Number of protected conduction bands, the conduction bands whose quasiparticle energies GW corrects. With `-i`, required unless `number_bands_protected` is given. The default left window ends at $n_\mathrm{val}+\texttt{ncond}$, every occupied band plus the protected conduction bands.

### `number_bands_protected` {: .kw data-type="int" data-default="instead of ncond" }
The protected window as one band count, every occupied band plus conduction bands up to this total. Resolved against the WFN as in [GW](../drivers/gw/keywords.md#number_bands_protected), so the default left window ends at this total.

### `sys_dim` {: .kw data-type="int" data-default="required" }
Checked by the input file reader. The selection does not use it; `--refine coulomb` takes its Coulomb kernel from it (3 bulk, 2 slab truncation) and refuses other values.

Optional
{: .kw-group }

**Band windows**

### `-i`, `--input` {: .kw data-type="path" data-default="unset" }
GW input file. Supplies `wfn_file` and the protected window, `ncond` or `number_bands_protected`.

With it the left window is every occupied band plus the protected conduction bands, and the right window every band in `WFN.h5`. Without it the WFN is `./WFN.h5` and the left window widens to every band, with a warning.
{: .kw-details }

### `--fit-window` {: .kw data-type="string" data-default="unset" }
Explicit windows `L0:L1,R0:R1`, 0-based and half-open, for both the weight and the Gram, in place of the windows set by the input file.

Both windows must start at band 0 and reach the occupied-band count.
{: .kw-details }

**Selection**

### `--oversample` {: .kw data-type="float" data-default="3" }
Candidate factor: k-means places $\lceil n_{\mathrm{centroids}} \cdot \mathrm{oversample}\rceil$ points before pruning.

`1.0` disables pruning. Without pruning the symmetric unfold can return more than `n_centroids` points.
{: .kw-details }

### `--no-symmetries` {: .kw data-type="flag" data-default="off" }
Select points without imposing the crystal's symmetries.

By default the points respect every spatial symmetry of the decorated atoms whenever there is more than one, improper and nonsymmorphic operations included. Electronic and time-reversal data are not consulted.
{: .kw-details }

### `--weight-power` {: .kw data-type="float" data-default="5/6" }
Exponent $P$ of the k-means mass $w(\br) = s(\br)^P$; must be positive.

Lloyd places points with density $\propto w^{3/5}$, so the default makes the point density follow the feature norm $s^{1/2}$.
{: .kw-details }

### `--sketch-rows` {: .kw data-type="int" data-default="0 (auto)" }
Rows $r'$ of the pruning sketch, at least `n_centroids`. `0` takes $N_\mu + \max(64, \lceil 0.1\,N_\mu\rceil)$.

### `--sketch-block` {: .kw data-type="int" data-default="0 (auto)" }
Orbits gathered per select block. `0` fills at most 1024 candidate columns, fewer when one fixed memory tile holds fewer columns of $r'$ rows.

### `--sketch-gamma` {: .kw data-type="float" data-default="0.7" }
In-block acceptance cut in $(0, 1]$: an orbit enters the block while its residual score is at least this fraction of the block's leading score.

### `--seed` {: .kw data-type="int" data-default="0" }
Seed of the k-means++ initialization, of the pruning sketch and of the probes of `--refine coulomb`.

When `n_centroids` exceeds $0.1\,N_r$ ($N_r$ the number of FFT grid points), the start is density-weighted random instead of k-means++.
{: .kw-details }

**Point count**

### `--tolerance` {: .kw data-type="int" data-default="5" }
RMS error of the bare exchange, in meV, that the count rule aims at. Sets the predicted count printed in `kmeans.out` and the count of `auto`; a number given as `n_centroids` is used as it is.

`1` `5` `10`
{: .kw-values }

### `--semicore-bands` {: .kw data-type="int" data-default="from the atoms" }
The semicore count $N_\mathrm{sc}$ of the rule, in spinor bands. By default it is the electrons of the file minus the outer-shell electrons of its atoms; give it for a charged cell.

**Refinement**

### `--refine` {: .kw data-type="enum" data-default="none" }
`coulomb` moves the selected set down the Coulomb-weighted fit error of the same windows and writes it on the centroid lattice. Needs `-i`.

`none` `coulomb`
{: .kw-values }

### `--refine-iterations` {: .kw data-type="int" data-default="60" }
Cap on L-BFGS iterates. The descent stops when $J$ fell by less than 3 % over 5 iterates; reaching the cap first refuses.

### `--refine-probes` {: .kw data-type="int" data-default="16" }
Coulomb probes per $\bq$: one on the largest $v(\bq+\bG)$ and the rest random. At least 2.

**Output**

### `--out-suffix` {: .kw data-type="string" data-default="'' or _current" }
Suffix of the table and report names. Default `''` for `scalar`, `_current` for `current`.

**Input keys**

### `wfn_file` {: .kw data-type="string" data-default="WFN.h5" }
Wavefunction file, relative to the input file directory.

### `memory_per_device_gb` {: .kw data-type="float" data-default="0.0" }
Device budget for the planners' prices; `0` keeps auto-detection.

**Four-current runs**

### `--density-mode` {: .kw data-type="enum" data-default="scalar" }
Feature family used by both k-means and pruning. `scalar` is the charge density of every GW run.

`current` uses the three stacked Dirac-current rows and the transverse Gram for the second point set of a bispinor run. It needs a two-component WFN, symmetric selection and `--oversample` above 1, and writes the suffix `_current`.
{: .kw-details }

`scalar` `current`
{: .kw-values }

## Output format {: #output }

<div class="file-list" markdown>

`centroids_frac_<N><suffix>.txt`
:   The $N$ written points in fractional crystal coordinates, one point per line: on the FFT grid as `%.6f` fractions, or, after `--refine coulomb`, as exact rows `n1/M n2/M n3/M` of the centroid lattice named by the header's last line, `# centroid lattice: M M M`. A header of `#` lines records the source WFN, the band windows, the requested and written counts, the symmetry closure, the pool rank and the safe budget $4S$; a refined table also records the descent in a `refine:` line. Written in the working directory by rank 0.

`kmeans<suffix>.out`
:   Run report: architecture, settings, the stages, the [point count rule](#count) for the run's windows, results, file paths, phase timings and any warnings.

</div>

The GW run hashes the table's contents. A new table, even with the same count, invalidates the ζ file and the ISDF tensor file built from the old one.

## Refusals {: #refusals }

!!! refuses
    - A `--fit-window` that is malformed, empty, beyond the window top, or that does not start at band 0 and reach the occupied-band count.
    - `--density-mode current` with `--no-symmetries`, with `--oversample` at or below 1, or on a WFN with one spinor component.
    - A window that reaches past the bands in `WFN.h5`, or whose top band exceeds half the plane-wave basis ($0.5\,n_{\bG,\max}\,n_\mathrm{spinor}$). Raise the cutoff or lower the band count.
    - A point budget smaller than every orbit. Raise `n_centroids`.
    - `--sketch-rows` below `n_centroids`, `--sketch-gamma` outside $(0, 1]$, or a `--weight-power` that is not positive.
    - No `n_centroids` on the command line, or one that is neither a positive integer nor `auto`.
    - `auto` with `--density-mode current` or with an explicit `--sketch-rows`; a negative `--semicore-bands`; an atom beyond $Z = 86$ without `--semicore-bands`.
    - `--refine coulomb` without `-i`, with `sys_dim` other than 2 or 3, with `use_bgw_vcoul`, with an `mc_average_placement` other than `off` or a `bgw_metal_q0_treatment` other than `exact` (`GATE refine_coulomb_settings`); on the current channel (`GATE refine_density_mode`); with smeared or $\bk$-dependent occupations (`GATE refine_occupations`); or on a WFN whose $\bk$ points are not each node of the regular grid once (`GATE refine_wfn_kgrid`).
    - A descent that reaches `--refine-iterations` (`GATE refine_not_converged`: no table is written), a move that makes two points coincide (`GATE refine_point_count`), or a refined set that is no longer closed under the crystal's operations (`GATE centroid_orbit_closure`).
    - `--refine coulomb` on an FFT grid with an extent that does not divide $483840 = 2^9\cdot3^3\cdot5\cdot7$, such as 50, 100, 125 or 250 (`GATE centroid_lattice_rescale`), or on a system whose probe projection exceeds the memory of a card (`GATE xla_rematerialization`; a CrI₃ monolayer at 80 Ry on a $3\times3$ grid needs 119 GB).
    - An input file (`-i`) without `sys_dim`, or with an unknown key, or without `ncond` or `number_bands_protected` (`ncond is required (or number_bands_protected)`).

A pool that is numerically flat (fewer certified directions than points) is reported, not refused: the extra points are kept as quadrature points.

