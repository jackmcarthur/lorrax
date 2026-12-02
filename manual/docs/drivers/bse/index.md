---
driver: bse
page: overview
---

# BSE driver

`bse.bse_jax` Exciton energies, eigenvectors and absorption spectra from the Bethe–Salpeter equation.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="overview"></div>

The BSE driver runs after GW, in the GW run directory. It takes the wavefunctions and the static screened interaction $W$ that the GW run stored, solves the Bethe–Salpeter equation for optical ($\bQ = 0$) excitons, and writes their energies, their eigenvectors and the absorption spectrum. Its settings are extra lines in the GW input file, under the names of BerkeleyGW's `absorption.inp` wherever the meaning is the same.
{: .lead }

```bash
python -m bse.bse_jax -i gw.in
```

On a cluster the same command runs under `srun` with one rank per GPU ([Running on clusters](../../using/clusters.md)).

## Common calculations {: #recipes }

Each line below is one calculation. Open it to see the lines to add to the GW input file; the GW keys stay as they are. The first three use the silicon example of the repository ([`examples/Si_soc`](https://github.com/jackmcarthur/lorrax/tree/main/examples/Si_soc)): spin–orbit coupling, so 8 valence spinor bands, and GW on a 6 × 6 × 6 grid. The last two use its MoS₂ example.

??? treatment recipe "I ran GW on a 6 × 6 × 6 grid. I want the 10 lowest excitons and the absorption spectrum on that grid."
    ```ini
    [cohsex]
    # ... the keys of the GW run, unchanged ...

    number_val_bands_fine  = 8           # valence bands, counted down from the gap
    number_cond_bands_fine = 8           # conduction bands, counted up from the gap
    eqp_corrections        = eqp1.dat    # quasiparticle energies from the GW run
    number_eigenvalues     = 10
    write_eigenvectors     = -1          # write all 10 to eigenvectors.h5
    dipole_file            = dipole.h5   # oscillator strengths and spectra
    haydock                              # the full spectrum, by Haydock recursion
    energy_resolution      = 0.1         # broadening in eV
    ```

    The exciton energies and oscillator strengths go to `eigenvalues_b1.dat`, `_b2` and `_b3`, one file for each Cartesian polarization, and the spectrum to `absorption_haydock_b1_eh.dat`, `_b2` and `_b3`. Without `eqp_corrections` the run uses the DFT energies.

??? treatment recipe "I ran GW on 6 × 6 × 6. I want the 10 lowest excitons on a 10 × 10 × 10 grid."
    ```ini
    kgrid_fine               = 10 10 10
    number_val_bands_fine    = 8
    number_cond_bands_fine   = 8
    number_cond_bands_coarse = 16         # conduction bands that enter the interpolation
    eqp_co_corrections       = eqp1.dat   # QP energies on the GW grid
    number_eigenvalues       = 10
    write_eigenvectors       = -1
    ```

    The bands, the quasiparticle energies, the dipoles and $W$ are interpolated from the GW grid to the fine grid before the solve. No DFT run on the fine grid is needed. `kgrid_fine_shift` moves the grid off Γ, as `kgrid.x` does. Keep `number_cond_bands_coarse` at least four bands above `number_cond_bands_fine`. The interpolation of $W$ is described on [Short- and long-range W](../../theory/w-range-splitting.md).

??? treatment recipe "I want the full BSE, without the Tamm–Dancoff approximation."
    ```ini
    full_bse = true
    ```

    Add the line to either input above. The solver keeps the $\pm\Omega$ pairing of the full problem and returns the positive energies with their eigenvectors $(X, Y)$. In BerkeleyGW this calculation needs the extended kernel; here the one key is enough.

??? treatment recipe "I want to diagonalize in BerkeleyGW. Write `bsemat.h5`, with the extended kernel."
    ```ini
    number_val_bands  = 12
    number_cond_bands = 12
    extended_kernel   = true      # every band block, for absorption.x with full_bse
    ```

    ```bash
    python -m bse.bsemat_cli -i gw.in --wfn-co WFN_co.h5 -o bsemat.h5
    ```

    `absorption.x` reads the file in place of the output of `kernel.x`. `WFN_co.h5` is the coarse-grid wavefunction file that `absorption.x` will read, on the full grid without symmetry reduction. Leave `extended_kernel` out for the Tamm–Dancoff kernel. More on [BerkeleyGW export and import](../berkeleygw-export.md#bsemat).

??? treatment recipe "I want the exciton band structure along a path of exciton momentum $\bQ$, on an interpolated grid."
    ```ini
    kgrid_fine               = 18 18 1
    number_val_bands_fine    = 6
    number_cond_bands_fine   = 8
    number_cond_bands_coarse = 22
    eqp_co_corrections       = eqp1.dat
    number_eigenvalues       = 8

    K_POINTS crystal_b
    3
      0.000000000000 0.000000000000 0.000  2   #G
      0.003000000000 0.003000000000 0.000  4
      0.333333333333 0.333333333333 0.000  1   #K
    ```

    ```bash
    python -m bse.exciton_bands -i gw.in --vq-mode refit --refit-window bse \
        --cert-grade visualization --q-per-segment 1
    ```

    These lines are those of the MoS₂ example in the repository ([`examples/MoS2_SOC_2026`](https://github.com/jackmcarthur/lorrax/tree/main/examples/MoS2_SOC_2026)): a monolayer, GW on a 3 × 3 × 1 grid. The path is written as in Quantum ESPRESSO's `crystal_b`: each count is the number of steps to the next corner. The energies $\Omega_S(\bQ)$ go to `exciton_bands.dat`, with a plot beside it. The flags, and what is served for bulk crystals, are on the [exciton-bands](../exciton-bands/index.md) page.

## The keys you will set {: #keys }

| Key | What it sets |
|---|---|
| `number_val_bands_fine`, `number_cond_bands_fine` | The bands in the BSE, counted from the gap. Spinor bands count one each. |
| `number_eigenvalues` | How many of the lowest excitons to compute. The default is 5. |
| `eqp_corrections` | The file of quasiparticle energies, `eqp1.dat` from GW. With `kgrid_fine` the key is `eqp_co_corrections`. |
| `kgrid_fine` | The k grid of the BSE, when it is finer than the GW grid. |
| `dipole_file` | `dipole.h5`. It gives every exciton its oscillator strength and switches the spectra on. |
| `haydock` | Compute the full absorption spectrum by Haydock recursion, with `number_iterations` steps (default 200). |
| `energy_resolution` | The broadening of the spectra, in eV. The default is 0.1. |
| `write_eigenvectors` | How many eigenvectors to write to `eigenvectors.h5`; `-1` writes all that were computed. |
| `full_bse` | Solve the full BSE instead of the Tamm–Dancoff approximation. |
| `spin_triplet` | Triplet excitons of a calculation without spinors. The default there is the singlet. |

Every key, with its default, is on [Input keywords](keywords.md).

## What it writes {: #files }

| File | Holds |
|---|---|
| `bse.out` | The run report: settings, exciton energies, timings, files written. |
| `eigenvalues*.dat` | Exciton energies in eV and, with `dipole_file`, their oscillator strengths, in BerkeleyGW's layout. |
| `eigenvectors.h5` | The eigenvectors $A^S_{cv\bk}$, in BerkeleyGW's layout. |
| `absorption*_eh.dat`, `absorption*_noeh.dat` | $\varepsilon_2(\omega)$ and $\varepsilon_1(\omega)$ from the computed excitons, and without the electron–hole interaction. |
| `absorption_haydock*_eh.dat` | The full spectrum from the Haydock recursion. |

`absorption_eh.dat` sums only the excitons that were computed, so it is complete only below the highest of them. For the spectrum of the whole band window use `haydock`. The suffixes `_b1`, `_b2`, `_b3` are the Cartesian $x$, $y$, $z$ polarizations; with `polarization` set there is one file without a suffix. The layouts are on [Files](files.md).

## What to converge {: #converge }

- **The k grid.** Exciton binding energies converge slowly with the grid, most of all in two dimensions. In the MoS₂ example of the repository the lowest exciton binds by 0.86 eV on a 6 × 6 grid and by 0.53 eV on 24 × 24. Raise `kgrid_fine` until the energies you report stop moving.
- **The bands.** `number_val_bands_fine` and `number_cond_bands_fine`. The low excitons need few bands; a spectrum up to high energy needs every band that has a transition there.
- **The Haydock steps.** The default of 200 reproduced a sum over 500 states to $10^{-5}$ of the peak height for CrI₃ on 8 × 8 × 1. With 100 steps the peaks were 0.2 to 0.5 % off.
- **The GW run behind it.** $W$ and the quasiparticle energies are the GW run's, so its convergence, in bands and in the number of ISDF points, carries over.

## How it works {: #what }

<div class="stages" markdown>

1. **Read**
   The bands at the ISDF points, the energies, the bare interaction $V_\bq(\mu,\nu)$ and the static $W_\bq(\mu,\nu;0)$ come from the ISDF tensor file of the GW run. The $\bq \to 0$ head of $W$ is added.
2. **Interpolate, with `kgrid_fine`**
   The bands go to the fine grid by H-transform interpolation. $W$ is split into a short-range part, which is smooth in $\bq$ and Fourier-interpolated, and a long-range part, which is evaluated at every fine $\bq$.
3. **Solve**
   The Hamiltonian is never stored. A block Davidson applies it to trial vectors: the diagonal $E^{\mathrm{QP}}_{c\bk} - E^{\mathrm{QP}}_{v\bk}$, the exchange through $V_{\bq=0}$, and the direct term as a convolution in $\bk$ with $W$. It stops when the residual of every exciton is below `davidson_tol_mev`, 0.01 meV by default, and it does not return unconverged energies.
4. **Dipoles and spectra**
   The velocity matrix elements of `dipole.h5` give each exciton its dipole. The spectrum of the computed excitons is a sum over them; the Haydock recursion gives the spectrum of the whole window without eigenvectors.

</div>

<figure class="flowchart" markdown>
[![BSE driver overview](../../assets/figures/b1.png)](../../assets/figures/b1.png)
<figcaption><strong>Fig. B1.</strong> The four stages: bands and $W$ carried to the BSE grid; the Tamm–Dancoff Hamiltonian; its product with a trial vector, exchange branch above and direct branch below; the eigensolve and the spectrum.</figcaption>
</figure>

The equations are on [Theory](theory.md), and the kernels the keys select are tabulated on [Input keywords](keywords.md#kernel). Collinear spin-polarized wavefunctions are not supported; spinor wavefunctions are.

## Excitons on QSGW states {: #qsgw }

`eqp_corrections` changes the energies only; the wavefunctions stay those of the WFN the GW run read. There are two ways to use QSGW:

- **QSGW energies, DFT states.** Run the BSE in the directory of the self-consistent run with `eqp_corrections = eqp1.dat`.
- **QSGW states.** Run the BSE in the directory of the self-consistent run with `qp_rotations_file = qp_wfn_rotations.h5` and without the eqp key. The BSE is then solved in the eigenbasis of the QSGW Hamiltonian. The Haydock spectrum is not available on this route.

## When the run stops {: #refusals }

The driver stops with a one-line message when it cannot do what the input file asks. The ones a first run usually meets:

!!! refuses
    - The band window cuts a degenerate multiplet, for example a Kramers pair. The message names band counts that work. `band_degeneracy = snap` widens the window instead.
    - `number_val_bands_fine` or `number_cond_bands_fine` asks for more bands than the GW run kept.
    - The ISDF tensor file does not belong to this input file: other centroids, another band window or another WFN.
    - `kgrid_fine` on a GW run made without the $\bq \to 0$ head, or on one that did not store the long-range part of $W$ (a self-consistent tangential run).
    - A GW run with `compute_mode = mpa`: it stores no static $W$ the BSE can read.
    - The Davidson did not converge within `solver_max_iter` iterations.
    - A key of a retired solver or option. The message names the replacement.
