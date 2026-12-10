---
driver: bse
page: overview
---

# BSE driver

`bse.bse_jax` Exciton energies, eigenvectors, and optical absorption spectra from the Bethe–Salpeter equation.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="overview"></div>

Run the BSE driver in a finished GW directory (or a downfolded bundle directory). It reads the stored wavefunctions and static screened interaction $W(0)$, interpolates onto a fine $\bk$-grid in memory via H-transform, solves the $\bQ = 0$ Bethe–Salpeter equation in the Tamm–Dancoff approximation (TDA) with distributed block Davidson, and writes exciton energies, eigenvectors, and absorption spectra. All settings go into the `[bse]` table of `lorrax.toml`.
{: .lead }

```bash
python -m bse.bse_jax -i lorrax.toml
```

On clusters, launch under `srun` with one MPI rank per GPU ([Running on clusters](../../using/clusters.md)).

## Common workflows {: #recipes }

Add `[bse]` to the same `lorrax.toml` used for GW (leaving `[system]` and `[gw]` unchanged).

??? treatment recipe "Standard fine-grid TDA BSE (recommended production route)"
    ```toml
    [bse]
    nval               = 8
    ncond              = 8
    number_eigenvalues = 10
    kgrid_fine         = [18, 18, 1]    # in-process H-transform + srlr W
    kshift_fine        = [0.0, 0.0, 0.0]
    eqp_corrections    = "auto"         # eqp1.dat (G0W0) or qp_wfn_rotations.h5 (QSGW)
    energy_resolution  = 0.1            # optical broadening (eV); gaussian default
    write_eigenvectors = -1             # write all computed states to eigenvectors.h5
    ```

    No fine-grid DFT calculation is needed: bands, QP energies, dipoles, and $W(0)$ interpolate in memory ([Short- and long-range W](../../theory/w-range-splitting.md)). `dipole.h5` auto-discovers when present alongside `lorrax.toml`, producing per-axis `eigenvalues_b{1,2,3}.dat` and `absorption_b{1,2,3}_{eh,noeh}.dat`.

??? treatment recipe "Large-cell fine-grid BSE via ISDF downfolding"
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
    n_centroids        = "auto"         # fresh orbit-closed BSE centroids (1.0 meV target)
    ```

    ```bash
    python -m gw.downfold_cli -i lorrax.toml && cd bse_small && python -m bse.bse_jax -i bse.in
    ```

    Downfolding compresses $V$, $W(0)$, and `W0_lr` from the GW basis ($N_{\mu_L}$) onto a compact BSE-window basis ($N_{\mu_S}$), cutting interaction memory by $(N_{\mu_L}/N_{\mu_S})^2$ while keeping full `srlr` accuracy and staging a ready-to-run `bse.in` ([Downfold utility](../../utilities/downfold.md)).

??? treatment recipe "Full BSE, Haydock spectrum, coarse-only, BGW export, or exciton bands"
    - **Full BSE (beyond TDA):** set `full_bse = true` in `[bse]`. Uses structure-preserving Davidson and returns positive roots $\Omega_S$ with $(X^S, Y^S)$.
    - **Full-window absorption spectrum:** add `haydock = true` (and optional `number_iterations = 200`) to run Haydock recursion over the entire band window after the Davidson solve (TDA only, requires dipoles).
    - **Coarse-grid BSE only:** omit `kgrid_fine` and `kshift_fine` from `[bse]`.
    - **BerkeleyGW `bsemat.h5` export:** run `python -m bse.bsemat_cli -i lorrax.toml --wfn-co WFN_co.h5 -o bsemat.h5` ([BerkeleyGW export](../berkeleygw-export.md#bsemat)).
    - **Finite-$\bQ$ exciton bands:** add `[bse] qpath = { points = ["G", "M", "K", "G"], n_per_segment = 16 }` and run `python -m bse.exciton_bands -i lorrax.toml` ([Exciton bands](../exciton-bands/index.md)).

## Essential keys {: #keys }

| `[bse]` key | Purpose |
|---|---|
| `nval`, `ncond` | Active valence/conduction bands around the gap (required; spinor bands count one each). |
| `number_eigenvalues` | Number of lowest excitons to converge (default `5`). |
| `kgrid_fine`, `kshift_fine` | Fine $\bk$-grid and optional subgrid shift for in-process H-transform + `srlr` $W$ interpolation. |
| `eqp_corrections` | `"auto"` (discovers `qp_wfn_rotations.h5` for QSGW or `eqp1.dat` for G0W0), explicit path, or `"none"` (DFT energies). |
| `dipole_file` | Velocity matrix elements (`dipole.h5` auto-discovered if present; set `dipoles = false` to skip). |
| `energy_resolution`, `broadening_type` | Spectrum broadening in eV (default `0.1`) and line shape (`"gaussian"` default, or `"lorentzian"`). |
| `haydock`, `number_iterations` | Run TDA Haydock recursion after Davidson for the full-window spectrum (default `200` steps). |
| `write_eigenvectors` | Number of states to write to `eigenvectors.h5` (`0` none, `-1` or `true` all computed). |
| `full_bse`, `spin_channel` | Toggle non-TDA coupling (`false` = TDA) and spin kernel (`"auto"`, `"singlet"`, `"triplet"`, `"spinor"`, `"rpa"`). |

Every key and `[expert]` override is documented on [Input keywords](keywords.md).

## Outputs {: #files }

| File | Contents |
|---|---|
| `bse.out` | Run report: `METHOD`, `INPUT FILES`, `MEMORY PLAN`, stages with Davidson progress bar, top 6 states, timings. |
| `eigenvalues*.dat`, `eigenvalues*_noeh.dat` | Exciton and independent-particle energies and oscillator strengths (BerkeleyGW format). |
| `eigenvectors.h5` | Parallel-written exciton amplitudes $A^S_{cv\bk}$ (or $X^S, Y^S$) in BerkeleyGW 4.0 layout. |
| `absorption*_eh.dat`, `absorption*_noeh.dat` | $\varepsilon_2(\omega)$ and $\varepsilon_1(\omega)$ from the computed roots and without e–h interaction. |
| `absorption_haydock.h5`, `absorption_haydock*_eh.dat` | Full-window Haydock spectrum and continued-fraction coefficients (`haydock = true`). |

Without `polarization`, spectra and eigenvalue files receive `_b1`, `_b2`, `_b3` suffixes for Cartesian $x, y, z$. See [Files](files.md) for full layouts.

## Convergence {: #converge }

- **Fine $\bk$-grid (`kgrid_fine`):** Exciton binding energies converge slowly with $\bk$-sampling, especially in 2D (for monolayer MoS₂, binding drops from 0.86 eV on 6×6 to 0.53 eV on 24×24). Increase `kgrid_fine` until $\Omega_S$ stabilizes.
- **Band window (`nval`, `ncond`):** Low-lying bound excitons need few bands; high-energy spectra require all bands contributing transitions in the target energy range.
- **Haydock iterations:** `number_iterations = 200` reproduces a 500-state sum to $10^{-5}$ of peak height in CrI₃ (100 steps is ~0.2–0.5% off).
- **Parent GW run:** $W(0)$ and QP energies are inherited directly, so GW band and centroid convergence propagate into the BSE.

## How it works {: #what }

<div class="stages" markdown>

1. **Read & interpolate**
   Loads raw-parent wavefunctions, $V_{\bq=0}$, and static $W_\bq(0)$ from `tmp/isdf_tensors_<N_mu>.h5` (GW or downfolded). Under `kgrid_fine`, runs in-process H-transform for bands/dipoles and direct $\bR$-space `srlr` densification for $W_\bR$.
2. **Solve**
   Applies the BSE Hamiltonian matrix-free: diagonal QP transitions, rank-$N_\mu$ exchange via $V_{\bq=0}$, and direct term via FFT $\bk$-convolution with $W_\bR$. Distributed block Davidson converges all requested roots below `davidson_tol_mev` (default `0.01` meV).
3. **Dipoles & spectra**
   Contracts converged eigenvectors with `dipole.h5` for oscillator strengths and sum-over-states spectra, writes `eigenvectors.h5`, and optionally runs Haydock recursion for the full-window spectrum.

</div>

<figure class="flowchart" markdown>
[![BSE driver overview](../../assets/figures/b1.png)](../../assets/figures/b1.png)
<figcaption><strong>Fig. B1.</strong> BSE pipeline: coarse-to-fine band and $W$ interpolation, the Tamm–Dancoff Hamiltonian, matrix-free exchange and direct matvec branches, and the eigensolve and optical spectrum.</figcaption>
</figure>

Collinear spin-polarized wavefunctions (`nspin = 2`) are not supported; spin-restricted (`nspinor = 1`) and full spinor (`nspinor = 2`) wavefunctions are. See [Theory](theory.md) for equations.

### Excitons on QSGW states {: #qsgw }

Setting `eqp_corrections = "auto"` in a QSGW run directory automatically detects `qp_wfn_rotations.h5` and solves the BSE in the rotated QSGW eigenbasis (not combinable with `haydock = true`). To keep DFT orbitals with diagonal QSGW energies only, set `eqp_corrections = "eqp1.dat"`.

## Common errors {: #refusals }

!!! warning
    - **Cut multiplet:** `band_degeneracy = "strict"` (default) stops if the band window splits a degenerate multiplet (e.g., Kramers pair) and prints valid counts; set `band_degeneracy = "snap"` in `[expert]` to widen automatically.
    - **Window out of range or bundle mismatch:** requested bands exceed the GW (or downfolded) $\zeta$-fit window, or `tmp/isdf_tensors_*.h5` mismatches centroids, WFN, or band counts.
    - **Missing `W0_lr` under `kgrid_fine`:** the GW run lacked a $\bq \to 0$ head or `W0_lr` (e.g., self-consistent or 4-component tangential GW, or a legacy downfold without `W0_lr`).
    - **No static $W(0)$:** MPA restarts (`frequency_dependence = "mpa"`) stop with an error because no static $W(0)$ exists. Non-MPA restarts missing `W0_qmunu` (e.g., `hf` or metals) rebuild static Dyson $W(0)$ in memory when `G0_mu_nu` is present.
    - **Unconverged Davidson or obsolete keys:** reaching `solver_max_iter` stops without writing outputs; retired solver keys stop and print their replacements.
