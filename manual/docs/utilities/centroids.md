# Centroids utility

`centroid.kmeans_cli` The ISDF interpolation points: weighted k-means, then either a prune by column-pivoted QR on a Gaussian sketch or a refinement off the FFT grid by the Coulomb-weighted fit error.
{: .page-summary }

<div class="workflow-map" data-driver="centroids" data-page="files"></div>

Selects the $N_\mu$ real-space points $\br_\mu$ in the unit cell that the ISDF fit uses. ISDF samples the wavefunctions $\psi_{n\bk}$ at these points and approximates every pair density by an expansion in interpolating vectors $\zeta_{\bq\mu}(\br)$,
{: .lead }

$$
\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br) \approx \sum_\mu \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n\bk+\bq}(\br_\mu).
$$

The points are chosen to respect the symmetries of the crystal's space group, so every operation maps the set onto itself. As a result the self-energy keeps the symmetry of the crystal, degenerate quasiparticle levels stay degenerate, and the GW and BSE runs can work on the irreducible wedges of k and q.

The utility reads the wavefunctions from `WFN.h5`. It reads the GW input file for the band counts that set the fit windows below, and for the name of the wavefunction file. Nothing else in the input file affects the selection. With `--refine coulomb` the Coulomb keys of the GW run (`sys_dim`, `bare_coulomb_cutoff`, `mc_average_vcoul_body`, `vhead`, `head_correction`, `head_minibz_average`) set the kernel of the refinement. It writes the centroid table that the input file names with `centroids_file`.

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
<figcaption><strong>Fig. K1.</strong> The pool start and its consumer, top to bottom: the feature weight $w(\br)$ from the band-window densities; weighted Lloyd k-means for an oversampled candidate pool; the Gaussian sketch of the pair densities on the candidates; the blocked column-pivoted QR, which keeps whole symmetry orbits until the point budget is spent; and the $\zeta$ fit on the selected points.</figcaption>
</figure>

By default the points are refined (`--refine auto`). They start from weighted k-means on the occupied charge density at `n_centroids` points, with no pool and no prune (`--start density`). The refinement then moves one representative per orbit down the Coulomb energy of the fit error of the two band windows, and writes the set on a finer centroid lattice ([Centroid selection §6](../theory/centroid-selection.md#cs-refine)). The refinement also estimates the exchange error of the bands near the gap, and k-means seeds are tried until that estimate meets the tolerance ([`--starts`](#-starts)). The fit that consumes the points is on [ISDF and V(q)](../theory/isdf.md).

The refinement evaluates its objective on a sketch of the bands: a few random combinations of the left-window bands, of the occupied bands and of the empty bands stand for all of them, and the matrices are spread over the devices (`--refine-step face`, the default). The earlier evaluation on every band remains as `--refine-step kernel`. [The refinement step](#refine-step) says what each does, what the log shows, what it costs against the ζ fit and what happens when memory is short.

Where the refinement does not run, the selection is the pool start of Fig. K1 (`--start pool`): on the current channel, with `--refine none`, and where `auto` declines (no input file, a bispinor input file, a metal, a WFN without the full uniform $\bk$ grid, or a memory estimate above 85 % of a card); the `refinement` row of `kmeans.out` gives the reason. Lloyd's algorithm places $\lceil 3\,N_\mu\rceil$ candidates on the FFT grid where the weight $s(\br) = \sum_\bk w_\bk\,\rho^L_\bk(\br)\,\rho^R_\bk(\br)$ of the two band windows is large, in whole orbits of the crystal's space group ([Centroid selection §5](../theory/centroid-selection.md#cs-symmetry)). Column-pivoted QR on a Gaussian sketch of the candidates' pair densities then admits the orbits that add the most independent directions, until $N_\mu$ points are used ([Centroid selection](../theory/centroid-selection.md)).

!!! note
    The selection must be made against the band window that $\Sigma^c$ and $\chi^0$ consume. The default right window is every band in `WFN.h5`, and the default left window is the occupied bands plus the input file's `ncond` protected conduction bands, so always pass `-i`. For the count, see [How many points](#count) below.

## How many points {: #count }

`centroid.count_rule`
{: .in-code }

The count is the number of functions that the pair densities of the two band windows need for a fit residual $J_v$, computed from the two window densities on the FFT grid. At each grid point the windows fill Fermi balls of radii $k_X(\br) = (3\pi^2\rho_X(\br))^{1/3}$, and the floor $N_\mathrm{floor}(J_v)$ is the volume of the phase-space cells where the Coulomb-weighted overlap of the two balls exceeds the level that $J_v$ sets ([Centroid selection §4.3](../theory/centroid-selection.md#cs-count)).

$$
N = 1.10 \times 1.45 \times N_\mathrm{floor}(J_v), \qquad J_v = 1.16\times10^{-6}\,\Big(\frac{\epsilon}{5\ \mathrm{meV}}\Big)^{1.73}\Big(\frac{B}{N_\mathrm{occ}}\Big)^{1.34}
$$

This $N$ is for refined points; unrefined points need 1.65 times more. $B$ is the top of the right window and $N_\mathrm{occ}$ the occupied bands, in spinor bands. $\epsilon$ is the tolerance (`--tolerance`, 5 meV by default, any value from 1 to 10): the RMS error of the bare exchange $\Sigma^x$ of the bands within 10 eV of the gap. The $\bk$ grid is not an input.

`auto` writes this count as it is. Measured at the count, refined by the kernel step, 5 meV asked: 1.0 to 6.0 meV on fifteen cells, fourteen of them at or under 5. Nine are light-atom crystals (hBN the highest, 5.95) and six have pseudopotentials that keep deep shells (HfO₂ with and without Hf 4f in the valence, LaAlO₃, CsAu, MoS₂ and WSe₂ monolayers: 1.4 to 4.7 meV). The default step gives 0.7 to 6.1 meV on the same cells, thirteen at or under 5 (hBN 6.09, diamond 5.11). The levels of the kept shells themselves, 10 to 100 eV below the gap, are outside the tolerance: they converge later and shell by shell, 1 to 45 meV at the count and under 9 meV at 1.15 times it (the Hf 4f levels 16 meV). For those levels, give a larger count as a number.

The k-means draw matters more than the count, because the refinement never moves a point from one orbit to another: two draws of one cell differ by 1.1 to 13 times in this error, and 15 % more points change it by 2. The fit error $J$ does not tell a good draw from a bad one (NaBr has two sets of equal $J$ at 0.66 and 8.54 meV). The refinement therefore estimates the error itself, from Coulomb probes, and `kmeans.out` prints it as `exchange error` ([Centroid selection §6.7](../theory/centroid-selection.md#cs-refine-score)). Seeds are refined one after another until the estimate meets the tolerance, at most ten for a set of fewer than 12 orbits and three otherwise, and the lowest estimate is written ([`--starts`](#-starts)). Against the exact exchange of 82 refined sets the kernel step's estimate is within 0.88 to 1.19 times (10th to 90th percentile), and no set passed by the estimate that fails exactly. The default step's estimate is within 0.86 to 1.46 times on fifteen cells, where one set passes by the estimate at 4.83 meV and is at 5.11 exactly, and it reads 0.64 to 0.76 of the reference error on a CrI₃ monolayer ([Centroid selection §6.11](../theory/centroid-selection.md#cs-face-score)). Where no seed meets the tolerance (hBN) the row says so; a larger count lowers the error, by about half for 1.15 times the points.

`auto`, the default when no count is given, selects this number. `kmeans.out` prints the count for the windows of the run, here silicon with the input file of the [recipes](#recipes): the left window is the 8 occupied bands and the right window every one of the 64 bands of the file.

```text
POINT COUNT RULE
----------------
  windows          L = 8, B = 64 (window tops, spinor bands); N_occ = 8; N_at = 2
  material         left window in 100.0 % of the cell; 64 of 64 right-window bands inside it
  residual         J_v = 1.16e-6 (B/N_occ)^1.34 = 1.88e-5 at 5 meV RMS on Sigma_x
  floor            N_floor(J_v) = 150, phase-space count of the window densities (edge 105)
  by hand          1/2 [s' + b ln(1.86e-4/J_v)]^3 = 145 with B -> 64, N_sc = 0, b = 0.274
  predicted N      240 refined (1.10 x 1.45 x floor); 395 unrefined (x 1.65)
  other tolerances 10 meV: 207 refined, 341 unrefined; 1 meV: 329 refined, 543 unrefined
  this run         240 written, refined: 1.00 x predicted (n_centroids = auto)
  scope            Sigma_x RMS of the bands within 10 eV of the gap (0.7-7.3 meV at 5 asked
                   on 16 cells); QP energies needed up to 1.8 x (W pole model)
  safe budget      4 S = 432: bound for unrefined points on every material measured
```

!!! note "Measured"
    The count reproduces the exact floor of 16 band-window sets to 7.6 % RMS between residuals $10^{-5}$ and $10^{-3}$. A CrI₃ monolayer with windows 144 and 1018 got 2187 refined points. The kernel step gave 2.3 meV from them, with a refinement of 141 to 155 s on one node with four A100; the default step gave 1.7 to 2.3 meV over three seeds against a 2400-point reference set, with a refinement of 24 s. 1700 points gave 6.9 meV. The count is the exchange's: quasiparticle energies needed 1.4 to 1.8 times more points in NiO and Si. The `hard shells` row says what the kept shells' own levels have at the count; the `safe budget` row is $4S$ of [ISDF §4.1](../theory/isdf.md#isdf-budget).

## The refinement step {: #refine-step }

`centroid.refine_stage` · `centroid.refine_face` · `centroid.refine_sketch`
{: .in-code }

One seed takes some tens of evaluations of the objective $J$ and its gradient, 26 to 139 on the cells measured. `--refine-step` chooses how an evaluation is made.

`face`, the default, works on a sketch of the bands. The left-window bands, the occupied bands and the empty bands are each replaced by random combinations, 32, 32 and 64 of them or more by a rule in the point count, which keep the matrices of the fit right on average. A block with no more bands than its number stays exact, so a small cell is not sketched at all. Each point-by-point matrix is built in tiles over the devices and factored on one of them, or streamed one $\bq$ at a time across all devices by distributed Cholesky with recycled-factor PCG where one card cannot hold it ([When memory is short](#refine-memory)). When time-reversal symmetry holds, real orthonormal sketches with TRIM pairing reduce the $\bk$ and $\bq$ work exactly (e.g. $9\to5$ on a $3\times3\times1$ grid), and large carried wavefunctions stay row-sharded across ranks (`O(WFN/P)` host RAM). The exchange error is estimated once per seed, on the exact bands within 10 eV of the gap and with 8 probes that the points were never moved on ([Centroid selection §6.8](../theory/centroid-selection.md#cs-face-sketch)).

`kernel` is the earlier step. It works on every band of the two windows, with one $\bq$ per star, and holds whole Gram stacks on every card, which grow as $N_\mu^2 N_k$ ([Centroid selection §6.5](../theory/centroid-selection.md#cs-refine-cost)). Its estimate also covers the deeper left bands. Use it to compare, or where a figure for all left bands is wanted.

### What the log shows {: #refine-log }

The face step writes lines of its own to the run's log, one line each, wrapped here. Before the descent, from a CrI₃ monolayer (windows 144 and 1018, $3\times3$ $\bk$ grid, 2187 points, one node with four A100):

```text
[refine] band sketch: left, occupied and empty blocks of 144, 130 and 888 bands as 32, 32 and 64
         (random combinations/random combinations/random combinations; sizes 32,32,64 by the
         rule); 128 bands in the descent, every k and q with unit weight, no symmetry reduction;
         the estimate on the 56 left bands within 10 eV of the gap x 130 occupied right bands,
         exact; read as the bands the weight sweep kept (its band-sharded chunks, mixed on the
         devices there with sketch 64,64,128 in about 8.9 s; the file is not read again)
[refine] orbitals at the points: interpolated from grids built once; kernel 8 per axis,
         oversampling 1.5, grid (56, 56, 192), 6.9 GiB per device against 32.6 allowed
```

The `band sketch` line gives each block before and after (`exact` for a block that is kept), who set the sizes (`by the rule`, `from --refine-sketch`, or `by the rule, lowered from 48 to 32 for memory`), the pairs the estimate is made for, and where the bands came from. `read as the bands the weight sweep kept` means the file was read once. `read as band-sharded chunks of the file` and `read as each process the window of its own k` mean that the refinement read it again, and the reason follows in parentheses: why the bands of the sweep were not used, or what keeps the file from being read row by row (for example `the file stores 9 k for the 25 k of the grid`, a file reduced by symmetry). A file that holds the whole grid is read once, also when it wrote its $\bk$ between $-1/2$ and $1/2$ as Quantum ESPRESSO's automatic grids do. The `orbitals at the points` line says whether the orbitals are interpolated from grids or summed over their plane waves at every evaluation, which is the route of a cell with fewer than 20000 plane waves per $\bk$. The present code prints a third line there: `[refine] factorization: by the q owners, one Cholesky and two solves per q: …`, or `by the whole mesh, two LU solves per q (distrib_la solve_lu: …); … q in … groups of at most …` where a matrix does not fit a $\bq$ owner.

After the descent of each seed, the `face step` line gives the evaluations, the seconds of the first (with the compilation and the grids) and of each later one, the two routes taken, and `Gram tiles rebuilt per q` where the kept tiles did not fit a card. Two such lines, from earlier versions of the step at 8748 and at 15309 points:

```text
[refine] face step: 68 evaluations, first 2.29 s (with its compile and the grids), then 0.917 s
         each; orbitals interpolated; factorization by the q owners
[refine] face step: 91 evaluations, first 4.45 s (with its compile and the grids), then 3.188 s
         each; orbitals interpolated; factorization by the q owners; Gram tiles rebuilt per q
```

The present code ends this line with the estimates it made and their seconds (`; the estimate once, at the result: …`). The estimate itself is the line that begins `[refine] exchange error by 8 validation probes (not the descent's):`. It gives the RMS and the maximum over $\bk$ and the near-gap left bands, says `near-gap bands only` where the kernel step prints a figure for all left bands, and ends with $J_v$ and $J_x$ of the same fit on the validation probes. The `exchange error` row of the stage and the `start` rows name the probes of the estimate: `estimated with 8 validation probes` and `(8 validation probes)` on the face step, `estimated from the probes` and `(probe estimate)` on the kernel step.

### Time against the fit {: #refine-time }

Expect the refinement stage to take about as long as the ζ fit and $V_\bq$ of the GW run that follows. Measured on one node with four A100, against the `zeta and V(q)` time of a GW run at the same count:

| Cell | Points | Evaluations | Seconds each | Stage (s) | Fit (s) |
|---|---|---|---|---|---|
| NiO | 1618 | 52 to 60 | 0.057 | 6.7 to 7.3 | 3.8 to 4.2 |
| CrI₃ monolayer | 2187 | 48 | 0.138 | 24.5 | 20.7 |
| CrI₃ monolayer | 8748 | 60 | 1.332 | 102.6 | 90.0 |
| CrI₃ monolayer | 13122 | 81 | 1.846 | 171.0 | 161.0 |
| CrI₃ monolayer | 15309 | 75 | 3.185 | 261.2 | 213.0 |

On CrI₃ the stage is 1.06 to 1.23 times the fit over a sevenfold range of counts; on NiO it is 1.6 to 1.9 times. One evaluation grows faster with the count than the fit does, about as $N_\mu^{1.5}$ against $N_\mu^{1.15}$ on the CrI₃ series, because every evaluation factors one dense matrix per $\bq$. The series adds points to one cell and says nothing yet about larger cells ([Centroid selection §6.12](../theory/centroid-selection.md#cs-face-cost)). The weight stage before the refinement is 5 to 12 s longer on CrI₃ than on the kernel step (18.9 to 25.9 s against 14.0 s), because it forms the band combinations in its own pass over `WFN.h5`.

### When memory is short {: #refine-memory }

Before any point is selected, the stage estimates its peak memory per card and compares it with 85 % of a card: `memory_per_device_gb` of the input file when it is set, otherwise the smallest card of the run.

When the sketch of the rule does not fit, its sizes are lowered in steps of 16, never below 32, 32 and 64 nor below 1.5 pairs of bands per point ($3K^2N_k \ge 1.5\,N_\mu$), and the `band sketch` line reads `sizes 32,32,64 by the rule, lowered from 48 to 32 for memory` and gives the pairs per point of the run. Nothing needs doing: the run goes on with fewer combinations per point than the rule asks. On CrI₃ with four 80 GB cards this happened at 13122, 15309 and 17496 points (2.1, 1.8 and 1.6 pairs per point). The first two descents ran to their stop rule, with estimates of 0.15 and 0.14 meV that were not checked against a reference.

When the smallest sizes allowed do not fit either, `--refine auto` writes the unrefined selection (at the count for unrefined points when the count is `auto`), and the `refinement` row of `kmeans.out` begins `none (auto): about … GB per card for … points on … k with the face step`. `--refine coulomb` refuses with the same text (`GATE refine_memory`). The remedies are the ones the message names: fewer points, more devices, or `--refine none`. More devices divide the tiles of the matrices and the $\bq$ that each device owns. A matrix of one $\bq$ that does not fit one card with its factor and working copies, from about 24600 points on an 80 GB A100 (whose limit reads 77.7 GB), stays spread over the devices, and the distributed LU solve of the linear-algebra service solves there at about four times the factorization work ([`--refine-face-route`](#-refine-face-route)); that route has not run on GPUs. What every card holds on either route is the values of the band pairs at the points, which grow as $N_k K_L K_R N_\mu$ and decide the count that fits. Sizes named with `--refine-sketch` are never lowered: the run declines or refuses at the named sizes.

Each process also holds the mixed bands on its host from the weight stage to the end of the refinement. The processes of the CrI₃ runs peaked at 10 to 20 GB of host memory.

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

??? treatment recipe "I want the points for my GW run, with the count chosen for me."
    ```ini
    [cohsex]
    wfn_file               = WFN.h5
    sys_dim                = 3     # the Coulomb kernel of the refinement: 3 bulk, 2 slab truncation
    number_bands_protected = 8
    ```

    ```bash
    python -m centroid.kmeans_cli -i gw.in
    ```

    With nothing else on the command line the count is `auto` at 5 meV and the refinement is `auto`. Here the run qualifies (the charge channel of a spinor input file, an insulator on the full $2\times2\times2$ grid), so the points start from k-means on the occupied charge density and are refined in whole orbits of the crystal's 48 operations, down the Coulomb-weighted fit error $J$ of [Centroid selection §6](../theory/centroid-selection.md#cs-refine). The set has 5 orbits, fewer than 12, so up to ten k-means seeds are tried, until one meets the tolerance. The refinement needs `-i`: its kernel is the one the GW run builds from the same input file, and the three keys above are the least it needs. The run prints

    <!-- TODO (owner): replace the block below, and the figures of the two paragraphs after it, with the log of a real run of this recipe on the present code. The rows were assembled from earlier runs; only the wording of the two estimate rows (validation probes) follows the present code. -->

    ```text
    [2/3] Weighted k-means
          target         240 candidates = 5 orbit representatives x 48 operations
          start 1        seed 0: 240 grid points
          start 2        seed 1: 240 grid points
          ...
          start 10       seed 9: 240 grid points
          => 10 starts of about 240 grid points after orbit unfold and FFT snap  3.6 s
    [3/3] Coulomb refinement
          start 1        seed 0, 240 points: J 1.0093e-03 -> 2.4781e-06; exchange error near the
                         gap 2.63 meV (8 validation probes)
          J              1.0093e-03 -> 2.4781e-06 in 47 evaluations, lattice (483840, 483840,
                         483840)
          exchange error 2.63 meV rms (max 4.51) over k and the 8 bands within 10 eV of the gap,
                         estimated with 8 validation probes; 5 meV asked
          => 240 centroids written to centroids_frac_240.txt closed under the crystal's symmetries
    ```

    (progress lines of the k-means and of the descent and the time of the last stage are left out) and `kmeans.out` ends its RESULTS with the `refinement` row: `coulomb (auto)`, the two values of $J$, $J_v$, the estimated exchange error and what stopped the descent. The set has 5 orbits, so ten seeds are placed; the first one meets the tolerance, and only it is refined. On one node with four A100 the refinement stage took 1.7 s, 47 evaluations of 0.005 s each, and the weight stage 0.7 s.

    The blocks of this cell hold 8, 8 and 56 bands, no more than the sizes 32, 32 and 64 of the default step, so every block stays exact and nothing is sketched. The run then differs from `--refine-step kernel` by its probes, 4 for the descent and 8 others for the estimate. With `--refine-step kernel` the same command prints `J 1.1340e-03 -> 3.5914e-06 in 65 evaluations` and an estimate of 1.00 meV (max 2.64).

    Set `centroids_file` in the GW input file as usual. GW, the BSE (also on `kgrid_fine`), the static-W rebuild, the downfold, exciton bands, the Fourier-Hamiltonian interpolation and the BerkeleyGW exports read the refined table. A bispinor input file and time-dependent GW read FFT-box points only: for them `auto` does not refine. A $\zeta$ file or ISDF tensor file in the run directory that was fitted on other points stops the run (`GATE isdf_centroid_lattice`): move it away and the run fits again.

??? treatment recipe "I want a tighter or a looser point set."
    ```bash
    python -m centroid.kmeans_cli -i gw.in --tolerance 2
    ```

    `--tolerance` is the RMS error of the bare exchange of the bands within 10 eV of the gap that the count aims at: 5 meV by default, any value from 1 to 10 meV. The `other tolerances` row of the count block in `kmeans.out` lists the counts at 10, 5 and 1 meV. A number in place of the count is used as given, and the block then says how it compares with the count.

??? treatment recipe "I want the selection without the refinement."
    ```bash
    python -m centroid.kmeans_cli -i gw.in --refine none
    ```

    The pool start of Fig. K1 at the count for unrefined points (1.65 times the refined one), on FFT-box points. Use it to compare, or for a consumer that reads FFT-box points only.

## Keywords {: #keywords }

The count goes on the command line, and the input file named with `-i` supplies the input keys. Defaults are read from the argument parser (`src/centroid/kmeans_cli.py`) and the keyword schema (`src/gw/gw_config.py`).

Required
{: .kw-group }

**Command line**

### `n_centroids` {: .kw data-type="int or auto" data-default="auto" }
Number of points to select, or `auto` for the count of [How many points](#count); positional, and `auto` when left out.

`auto` takes the count for refined points when the refinement runs and the count for unrefined points otherwise, at `--tolerance`. The count is the charge channel's: `--density-mode current` needs a number.
{: .kw-details }

The written number can differ slightly from `n_centroids`, because the points come in whole symmetry orbits. It is at most `n_centroids` with the pool start and can exceed it with the density start, which prunes nothing.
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

**Start**

### `--start` {: .kw data-type="enum" data-default="auto" }
Where the selection starts. `density` runs weighted k-means on the occupied charge density at `n_centroids`, with no pool and no prune. `pool` runs k-means on an oversampled pool and prunes it by sketched QRCP.

`auto` takes `density` with `--refine coulomb` on the charge channel and `pool` otherwise.
{: .kw-details }

`auto` `density` `pool`
{: .kw-values }

### `--starts` {: .kw data-type="int" data-default="0 (auto)" }
k-means seeds tried by the density start with `--refine coulomb`: `--seed`, `--seed` + 1, and so on. Each seed is refined and scored by the estimated exchange error of the bands within 10 eV of the gap (the `exchange error` row), and the lowest estimate is written.

`0` tries seeds until the estimate meets `--tolerance`, at most 10 for a set of fewer than 12 orbits and at most 3 otherwise. A number $K$ tries exactly $K$. Each seed costs one refinement.
{: .kw-details }

**Selection**

### `--oversample` {: .kw data-type="float" data-default="3" }
Candidate factor of the pool start: k-means places $\lceil n_{\mathrm{centroids}} \cdot \mathrm{oversample}\rceil$ points before pruning. The density start does not use it.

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
Seed of the k-means++ initialization, of the pruning sketch, and of the probes and the band sketch of the refinement.

When `n_centroids` exceeds $0.1\,N_r$ ($N_r$ the number of FFT grid points), the start is density-weighted random instead of k-means++.
{: .kw-details }

**Point count**

### `--tolerance` {: .kw data-type="float" data-default="5" }
RMS error of the bare exchange of the bands within 10 eV of the gap, in meV, that the count rule aims at: any value from 1 to 10. Sets the predicted count printed in `kmeans.out` and the count of `auto`; a number given as `n_centroids` is used as it is.

### `--semicore-bands` {: .kw data-type="int" data-default="from the atoms" }
The semicore count $N_\mathrm{sc}$, in spinor bands, of the `by hand` row of the count block in `kmeans.out`; the count itself does not use it. By default it is the electrons of the file minus the outer-shell electrons of its atoms; give it for a charged cell.

**Refinement**

### `--refine` {: .kw data-type="enum" data-default="auto" }
`coulomb` moves the points down the Coulomb-weighted fit error of the two band windows and writes them on the centroid lattice. The points then start from the occupied density (`--start`). Needs `-i`.

`auto` refines when the run allows it and writes the unrefined selection otherwise; the `refinement` row of `kmeans.out` says which, and why. It refines on the charge channel of a scalar or spinor input file whose Coulomb settings the refinement reproduces, for an insulator on the full uniform $\bk$ grid, when its memory estimate fits in 85 % of a card. `coulomb` refuses where `auto` would not refine. `none` writes the selection as it is.
{: .kw-details }

`auto` `coulomb` `none`
{: .kw-values }

### `--refine-iterations` {: .kw data-type="int" data-default="200" }
Cap on L-BFGS iterates. The descent stops when $J$ fell by less than 3 % over 5 iterates. Reaching the cap first refuses under `--refine coulomb`; under `auto` the last iterate is kept.

### `--refine-step` {: .kw data-type="enum" data-default="face" }
How the refinement evaluates $J$ and its gradient ([The refinement step](#refine-step)). `face` works on a sketch of the bands, with the matrices spread over the devices, every $\bq$ and no symmetry reduction; its estimate of the exchange error is made on the exact bands near the gap, with probes of its own. `kernel` works on every band of the two windows, with one $\bq$ per star.

`kernel` holds whole Gram stacks on every card, so it runs out of memory at smaller counts than `face`.
{: .kw-details }

`face` `kernel`
{: .kw-values }

### `--refine-probes` {: .kw data-type="int" data-default="4 (face), 16 (kernel)" }
Coulomb probes per $\bq$ of the descent: one on the largest $v(\bq+\bG)$ and the rest random. At least 2.

Left out, the face step descends on 4 and the kernel step on 16. The estimate of the face step always has 8 further probes of its own.
{: .kw-details }

### `--refine-stop-at` {: .kw data-type="float" data-default="0 (off)" }
End the descent of a seed at the first checked iterate whose estimated exchange error near the gap is at or below this fraction of `--tolerance`, for example `0.8`; the log then reads `stopped by: tolerance`. `0` descends until $J$ stalls.

The face step reads the estimate at every fifth accepted iterate, the kernel step at every one. Measured on the kernel step, fifteen cells, 5 meV asked: with `0.8` the descents take 1015 evaluations instead of 1707 and the exact near-gap error has median 3.61 meV instead of 2.27, with no further cell above 5 ([Centroid selection §6.14](../theory/centroid-selection.md#cs-face-stop)).
{: .kw-details }

**Refinement, expert options**

### `--refine-sketch` {: .kw data-type="L,O,V" data-default="the rule" }
Numbers of random combinations that stand for the left-window bands, the occupied right-window bands and the empty right-window bands on the face step, in place of the rule. `0` keeps a block exact, and `0,0,0` is the problem on every band.

The rule is $K, K, 2K$ with $K$ the smallest multiple of 16, at least 32, such that $3K^2 N_k \ge 4 N_\mu$, lowered for memory but never below $3K^2 N_k \ge 1.5\,N_\mu$ ([When memory is short](#refine-memory)). Named sizes are never lowered. Refuses with `--refine-step kernel`.
{: .kw-details }

### `--refine-face-route` {: .kw data-type="enum" data-default="auto" }
Where the face step solves with the matrix of each $\bq$. `owners` moves whole matrices to the devices that own the $\bq$, one Cholesky factorization each. `mesh` leaves the matrices spread over all devices and streams one $\bq$ at a time via distributed Cholesky (`potrf` + `2 x potrs`, with host-staged recycled-$L$ PCG on small L-BFGS steps and automatic pivoted-LU fallback on non-PD steps) on square meshes, or distributed LU on non-square meshes. `auto` takes the owners whenever a matrix fits one with its factor and working copies, and the mesh when it does not.

Leave it at `auto`. A run that gets an impossible objective or an out-of-tolerance solve residual refuses (`GATE refine_face_value`). A device mesh without a distributed solver (e.g. a CPU build without ScaLAPACK) has the owners only, and `mesh` refuses there (`GATE refine_face_route`). Refuses with `--refine-step kernel`.
{: .kw-details }

`auto` `owners` `mesh`
{: .kw-values }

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
:   The $N$ written points in fractional crystal coordinates, one point per line: on the FFT grid as `%.6f` fractions, or, after `--refine coulomb`, as exact rows `n1/M n2/M n3/M` of the centroid lattice given in the header's last line, `# centroid lattice: M M M`. A header of `#` lines records the source WFN, the band windows, the requested and written counts, the symmetry closure, the safe budget $4S$ and, for the pool start, the pool rank. A refined table also records the descent of the start it wrote in a `refine:` line. Written in the working directory by rank 0.

`kmeans<suffix>.out`
:   Run report: architecture, settings, the stages, the [point count](#count) for the run's windows, results, file paths, phase timings and any warnings. The refinement stage lists each seed tried with its $J$ and its estimated exchange error, and the `exchange error` row gives the estimate of the set written against the tolerance.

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
    - `auto` with `--density-mode current` (also when `n_centroids` is left out) or with an explicit `--sketch-rows`; a negative `--semicore-bands`; a `--tolerance` outside 1 to 10 meV.
    - `--start density` with `--density-mode current`; `--starts` above 1 with `--refine none` or `--start pool`; a negative `--starts`.
    - `--refine coulomb` with a bispinor input file (`GATE refine_bispinor`), with a memory estimate above 85 % of a card (`GATE refine_memory`; on the face step after its sketch was lowered as far as 1.5 pairs per point allow), without `-i`, with `sys_dim` other than 2 or 3, with `use_bgw_vcoul`, with an `mc_average_placement` other than `off` or a `bgw_metal_q0_treatment` other than `exact` (`GATE refine_coulomb_settings`); on the current channel (`GATE refine_density_mode`); with smeared or $\bk$-dependent occupations (`GATE refine_occupations`); or on a WFN whose $\bk$ points are not each node of the regular grid once (`GATE refine_wfn_kgrid`).
    - With `--refine coulomb`, a descent that reaches `--refine-iterations` (`GATE refine_not_converged`: no table is written; `auto` keeps the last iterate instead), an orbit that changes its site symmetry under the move (`GATE refine_point_count`), or a refined set that is no longer closed under the crystal's operations (`GATE centroid_orbit_closure`).
    - `--refine-sketch` or `--refine-face-route` with `--refine-step kernel`, or a `--refine-sketch` that is not three non-negative integers (`GATE refine_options`). This refuses under `--refine auto` as well.
    - On the face step, under `--refine auto` as well: `--refine-face-route mesh` on a device mesh without a distributed LU solve, or, where no card limit is known, a matrix of one $\bq$ that neither route can hold (`GATE refine_face_route`); a solve that returns an impossible objective (`GATE refine_face_value`, seen only with the earlier whole-mesh factorization, now removed).
    - An input file (`-i`) without `sys_dim`, or with an unknown key, or without `ncond` or `number_bands_protected` (`ncond is required (or number_bands_protected)`).

A pool that is numerically flat (fewer certified directions than points) is reported, not refused: the extra points are kept as quadrature points.

