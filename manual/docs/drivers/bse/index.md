---
driver: bse
page: overview
---

# BSE driver

`lorrax bse` (`bse.bse_jax`) Exciton energies, eigenvectors, and optical absorption spectra from the Bethe–Salpeter equation.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="overview"></div>

The BSE driver runs after GW, in the GW run directory or in a downfolded bundle directory. It reads the wavefunctions, bare exchange $V_\bq$, and static screened interaction $W(0)$ stored in `tmp/interactions.h5`, solves the Bethe–Salpeter equation for optical ($\bQ = 0$) excitons, and writes their energies, eigenvectors, and absorption spectra. All BSE settings live in the `[bse]` table of the same `lorrax.in` file (TOML syntax; `lorrax.toml` also accepted) used for GW, and neither coarse nor `kgrid_fine` BSE requires `tmp/zeta.h5`.
{: .lead }

```bash
lorrax bse
```

`lorrax bse` auto-discovers `-i lorrax.in` in the working directory (`lorrax-bse` and `python -m bse.bse_jax -i lorrax.in` remain supported). On a cluster, run the same command under `srun` with one MPI rank per GPU ([Running on clusters](../../using/clusters.md)).

## Common calculations {: #recipes }

Open any row below to see what to add to your GW `lorrax.in`; the `[system]` and `[gw]` tables stay unchanged. The silicon examples follow [`examples/Si_soc`](https://github.com/jackmcarthur/lorrax/tree/main/examples/Si_soc), which includes spin–orbit coupling (8 valence spinor bands) and GW on a 6 × 6 × 6 grid; the large-cell and exciton-band examples use monolayer MoS₂.

??? treatment recipe "I ran GW on a 6 × 6 × 6 grid. I want the 10 lowest excitons on a 10 × 10 × 10 grid."
    ```toml
    [bse]
    nval                     = 8
    ncond                    = 8
    number_cond_bands_coarse = 16       # coarse conduction bands entering interpolation
    kgrid_fine               = [10, 10, 10]
    eqp_corrections          = "auto"   # eqp1.dat (G0W0) or sigma_mnk.h5 /qp_rotations (QSGW)
    number_eigenvalues       = 10
    write_eigenvectors       = -1       # write all 10 states to eigenvectors.h5
    energy_resolution        = 0.1      # broadening in eV
    ```

    This is the standard production route: LORRAX interpolates the bands, quasiparticle energies, dipoles, and $W(0)$ from the coarse GW grid to the fine grid in memory before solving, so no fine-grid DFT calculation and no `tmp/zeta.h5` are needed. Add `kshift_fine` if you want to shift the fine grid off $\Gamma$, and keep `number_cond_bands_coarse` at least four bands above `ncond`. If `onebody.h5` (`/dipole`, or legacy `dipole.h5`) is present in the run directory, it is discovered automatically; see [Short- and long-range W](../../theory/w-range-splitting.md) for how $W(0)$ is interpolated.

??? treatment recipe "I ran GW on a 6 × 6 × 6 grid. I want the 10 lowest excitons and the full absorption spectrum on that grid."
    ```toml
    [bse]
    nval               = 8
    ncond              = 8
    eqp_corrections    = "auto"
    number_eigenvalues = 10
    write_eigenvectors = -1
    haydock            = true           # full-window spectrum by Haydock recursion
    energy_resolution  = 0.1            # broadening in eV
    ```

    With `onebody.h5` (`/dipole`, or legacy `dipole.h5`) present in the run directory, the exciton energies and oscillator strengths are written to `eigenvalues_b1.dat`, `_b2`, and `_b3` (one file per Cartesian polarization), and the full-window spectrum is written to `absorption_haydock_b1_eh.dat`, `_b2`, and `_b3`. Omitting `eqp_corrections` solves the BSE with DFT band energies.

??? treatment recipe "My cell is large and GW needed thousands of points. I want to downfold V and W(0) before fine-grid BSE."
    ```toml
    [bse]
    nval               = 8
    ncond              = 8
    number_eigenvalues = 20
    kgrid_fine         = [24, 24, 1]
    eqp_corrections    = "auto"
    energy_resolution  = 0.1

    [downfold]
    output_restart     = "bse_small"    # inherits [bse] nval/ncond and source_restart = "."
    n_centroids        = "auto"         # compact orbit-closed BSE basis (1.0 meV target)
    ```

    ```bash
    lorrax downfold && cd bse_small && lorrax bse
    ```

    Downfolding compresses $V$, $W(0)$, the long-range `W0_lr` channels, and the embedded 2D-slab `zeta_vq_lr` shells from the large GW basis of $N_{\mu_L}$ points onto a compact BSE-window basis of $N_{\mu_S}$ points without needing `tmp/zeta.h5`. That reduces interaction memory by $(N_{\mu_L}/N_{\mu_S})^2$ while keeping full fine-grid `srlr` accuracy, and stages a ready-to-run `lorrax.in` inside `bse_small` ([Downfold utility](../../utilities/downfold.md)).

??? treatment recipe "I want the full BSE, without the Tamm–Dancoff approximation."
    ```toml
    [bse]
    full_bse = true
    ```

    Add this line to either `[bse]` block above. The solver preserves the $\pm\Omega_S$ pairing of the full resonant–antiresonant problem, applies the bare exchange kernel in fused factorized form directly from `V_qmunu` (without hoisting a pair-amplitude tensor), and returns the positive excitation energies together with $(X^S, Y^S)$. Whereas BerkeleyGW requires building an extended kernel for this calculation, here a single key suffices.

??? treatment recipe "I want to diagonalize in BerkeleyGW. Write `bsemat.h5`, with the extended kernel."
    ```toml
    [bse]
    nval            = 12
    ncond           = 12
    extended_kernel = true              # all band blocks, for absorption.x with full_bse
    ```

    ```bash
    lorrax bsemat -i lorrax.in --wfn-co WFN_co.h5 -o bsemat.h5
    ```

    BerkeleyGW's `absorption.x` reads `bsemat.h5` in place of the output of `kernel.x`. Here `WFN_co.h5` is the full-grid coarse wavefunction file (without symmetry reduction) that `absorption.x` will read. Plane-wave export is the one step that requires `tmp/zeta.h5` (`[gw] write_zeta = true`, or a cheap `hf` backfill); omit `extended_kernel` if you only need the Tamm–Dancoff kernel ([BerkeleyGW export and import](../berkeleygw-export.md#bsemat)).

??? treatment recipe "I want the exciton band structure along a path of exciton momentum $\bQ$, on an interpolated grid."
    ```toml
    [bse]
    kgrid_fine               = [18, 18, 1]
    nval                     = 6
    ncond                    = 8
    number_cond_bands_coarse = 22
    eqp_corrections          = "auto"
    number_eigenvalues       = 8
    qpath = { coords = [[0.0, 0.0, 0.0], [0.003, 0.003, 0.0], [0.333333333333, 0.333333333333, 0.0]], labels = ["G", "", "K"], counts = [2, 4, 1] }
    ```

    ```bash
    lorrax exciton-bands --vq-mode refit --refit-window bse \
        --cert-grade visualization --q-per-segment 1
    ```

    These settings follow the monolayer MoS₂ example in [`examples/MoS2_SOC_2026`](https://github.com/jackmcarthur/lorrax/tree/main/examples/MoS2_SOC_2026), which starts from GW on a 3 × 3 × 1 grid. It runs directly from `tmp/interactions.h5` without `tmp/zeta.h5` and writes $\Omega_S(\bQ)$ to `exciton_bands.dat` along with a plot ([Exciton bands](../exciton-bands/index.md)).

## Essential keys {: #keys }

| `[bse]` key | Purpose |
|---|---|
| `nval`, `ncond` | Active valence and conduction bands counted from the gap (required; spinor bands count one each). |
| `number_eigenvalues` | Number of lowest excitons to converge (default `5`). |
| `kgrid_fine`, `kshift_fine` | Fine $\bk$-grid and optional subgrid shift for in-memory band and `srlr` $W(0)$ interpolation. |
| `eqp_corrections` | `"auto"` (selects `sigma_mnk.h5` `/qp_rotations` for QSGW or `eqp1.dat` for $G_0W_0$), explicit path, or `"none"` for DFT energies. |
| `dipole_file` | Velocity matrix elements (`onebody.h5` `/dipole` or legacy `dipole.h5` auto-discovered if present; set `dipoles = false` to skip optical post-processing). |
| `energy_resolution`, `broadening_type` | Optical broadening in eV, defaulting to `0.1`, and line shape (`"gaussian"` by default, or `"lorentzian"`). |
| `haydock`, `number_iterations` | Run TDA Haydock recursion after Davidson for the full-window spectrum (default `200` steps). |
| `write_eigenvectors` | Number of exciton states written to `eigenvectors.h5` (`0` for none, `-1` or `true` for all computed). |
| `full_bse`, `spin_channel` | Enable non-TDA coupling beyond the Tamm–Dancoff approximation and choose the kernel channel (`"auto"`, `"singlet"`, `"triplet"`, `"spinor"`, or `"rpa"`). |

Every key, default, and `[expert]` override is documented on [Input keywords](keywords.md).

## What it writes {: #files }

| File | Contents |
|---|---|
| `bse.out` | Run report with settings, Davidson convergence, top exciton energies, timings, and written files. |
| `eigenvalues*.dat` | Exciton energies in eV and oscillator strengths in BerkeleyGW format (opt-in `eigenvalues*_noeh.dat` requires `[expert] write_noeh_transitions = true` or `--write-noeh-transitions`). |
| `eigenvectors.h5` | Exciton amplitudes $A^S_{cv\bk}$ (or $X^S, Y^S$) in BerkeleyGW 4.0 layout, written in parallel across ranks. |
| `absorption*_eh.dat`, `absorption*_noeh.dat` | $\varepsilon_2(\omega)$ and $\varepsilon_1(\omega)$ from the computed excitons, and without the electron–hole interaction. |
| `absorption_haydock.h5`, `absorption_haydock*_eh.dat` | Full-window Haydock spectrum and continued-fraction coefficients when `haydock = true`. |

`absorption_eh.dat` sums only the excitons that were computed, so it is complete only below the highest of them. For the spectrum of the whole band window, set `haydock = true`. When `polarization` is omitted, spectra and eigenvalue files receive `_b1`, `_b2`, and `_b3` suffixes for the Cartesian $x$, $y$, and $z$ polarizations; setting `polarization` produces a single unsuffixed file. Full layouts are documented on [Files](files.md).

## What to converge {: #converge }

- **The fine $\bk$-grid (`kgrid_fine`).** Exciton binding energies converge slowly with $\bk$-sampling, especially in two dimensions. In the repository's monolayer MoS₂ example, the lowest exciton binding energy drops from 0.86 eV on a 6 × 6 grid to 0.53 eV on a 24 × 24 grid. Increase `kgrid_fine` until the energies you report stop moving.
- **The band window (`nval`, `ncond`).** Low-lying bound excitons require only a few bands around the gap, whereas an absorption spectrum up to higher energies needs every band that contributes transitions in that range.
- **The Haydock steps (`number_iterations`).** The default of 200 steps reproduced a 500-state sum to $10^{-5}$ of the peak height for CrI₃ on an 8 × 8 × 1 grid, whereas 100 steps differed by 0.2–0.5%.
- **The underlying GW run.** Static $W(0)$ and the quasiparticle energies come directly from the GW run, so its convergence in bands and ISDF interpolation points propagates straight into the BSE.

## How it works {: #what }

<div class="stages" markdown>

1. **Read**
   The wavefunctions at the ISDF points, band energies, bare exchange $V_{\bq=0}(\mu,\nu)$, static $W_\bq(\mu,\nu;0)$, and long-range channels are loaded from `tmp/interactions.h5` (legacy `tmp/isdf_tensors_<N_mu>.h5`), and the $\bq \to 0$ head of $W$ is prepared. No `tmp/zeta.h5` is needed.
2. **Interpolate with `kgrid_fine`**
   When `kgrid_fine` is set, bands, quasiparticle energies, and dipoles are interpolated in memory by H-transform (reusing or caching `interp_basis_<N>.h5` with embedded `/nodes`). Static $W(0)$ is split into a smooth short-range remainder and a singular long-range part, then assembled directly in real space on the fine grid.
3. **Solve**
   Rather than materializing the BSE Hamiltonian, distributed block Davidson applies it matrix-free to trial vectors, combining diagonal transition energies, fused factorized bare exchange through $V_{\bq=0}$ (for TDA, full BSE, and folded RPA alike, without hoisting pair-amplitude tensors), and the direct term as an FFT convolution in $\bk$ with $W_\bR$. The iteration stops once every requested root has a residual below `davidson_tol_mev` (0.01 meV by default).
4. **Dipoles and spectra**
   Velocity matrix elements from `onebody.h5` (`/dipole`, or legacy `dipole.h5`) give each converged exciton its oscillator strength and produce the sum-over-states absorption spectra. If `haydock = true`, a Lanczos recursion then evaluates the full-window absorption spectrum without forming any additional eigenvectors.

</div>

<figure class="flowchart" markdown>
[![BSE driver overview](../../assets/figures/b1.png)](../../assets/figures/b1.png)
<figcaption><strong>Fig. B1.</strong> The four stages of the BSE pipeline: bringing bands and static $W$ to the BSE grid, defining the Tamm–Dancoff Hamiltonian, applying the exchange and direct branches matrix-free, and computing eigenpairs and optical absorption.</figcaption>
</figure>

The underlying equations are given on [Theory](theory.md), and the kernel combinations are tabulated on [Input keywords](keywords.md#kernel). Both spin-restricted and full two-component spinor wavefunctions are supported; collinear spin-polarized wavefunctions (`nspin = 2`) are not.

### Excitons on QSGW states {: #qsgw }

Setting `eqp_corrections = "auto"` in a QSGW run directory detects `sigma_mnk.h5` (`/qp_rotations`, or a legacy `qp_wfn_rotations.h5`) automatically and solves the BSE in the rotated QSGW eigenbasis (this route cannot be combined with `haydock = true`). If you prefer to keep the DFT orbitals and apply only the diagonal QSGW quasiparticle energies, set `eqp_corrections = "eqp1.dat"` explicitly.

## When the run stops {: #refusals }

The driver checks the input deck and restart bundle before launching the eigensolver and stops with a clear message if something is inconsistent:

- **Cut degenerate multiplet.** Under the default `band_degeneracy = "strict"`, cutting across a degenerate multiplet such as a Kramers pair halts the run and prints valid band counts. Set `band_degeneracy = "snap"` in `[expert]` to widen the window automatically.
- **Window out of range or bundle mismatch.** Requesting more bands than the GW (or downfolded) $\zeta$-fit kept, or running with a restart bundle that does not match the current interpolation points, band window, or wavefunction file, halts the run.
- **Missing `W0_lr` under `kgrid_fine`.** Fine-grid `srlr` interpolation requires a $\bq \to 0$ head and `W0_lr` data in `tmp/interactions.h5`; self-consistent or four-component tangential GW runs and legacy downfolded bundles without `W0_lr` cannot use `kgrid_fine`.
- **No static $W(0)$.** Screened BSE requires a ready `W0_qmunu` dataset in `tmp/interactions.h5`; bare-exchange (`frequency_dependence = "hf"`) bundles carry no static $W(0)$ and stop unless you run a screened GW step (or select `spin_channel = "rpa"`).
- **Unconverged Davidson or obsolete keys.** Reaching `solver_max_iter` stops without writing partial results, and retired solver or alias keywords stop and print their replacements.
