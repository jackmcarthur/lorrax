---
driver: gw
page: overview
---

# GW driver

`gw.gw_jax` Quasiparticle energies and orbitals from the ISDF-compressed GW self-energy.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="overview"></div>

Computes one-shot ($G_0W_0$) or quasiparticle self-consistent (QSGW) energies and rotated orbitals on the real frequency axis. It runs after the mean field and the [centroids](../../utilities/centroids.md), [kin-ion](../../utilities/kin-ion.md), and [dipole](../../utilities/dipole.md) preprocessors, and supplies inputs to [htransform](../../utilities/htransform.md), [downfold](../../utilities/downfold.md), and both BSE drivers.
{: .lead }

<div class="glance" markdown>

Invoke
:   `python -m gw.gw_jax -i lorrax.toml`

Reads
:   `lorrax.toml`, `WFN.h5`, `centroids_frac_<N>.txt`, `kin_ion.h5`, `dipole.h5`; under QSGW also `parallel_transport.h5` (Berry curvature)

Writes
:   `eqp0.dat`, `eqp1.dat`, `sigma_diag.dat`, `qp_wfn_rotations.h5`, `WFN_qp.h5`, `tmp/isdf_tensors_<N>.h5`, `gwjax.out`

Σ model
:   full-frequency tangential model (`frequency_dependence = "tangential"`) or Godby–Needs PPM (`"gn_ppm"`) ([below](#treatment))

</div>

## What it computes {: #what }

<div class="stages" markdown>

1. **ISDF basis and bare Coulomb metric**
   Fits interpolation vectors $\zeta_{\bq\mu}(\bG)$ over the pair-density band windows and contracts them into $V_\bq(\mu,\nu)$ on $|\bq+\bG|^2\le$ `bare_coulomb_cutoff`. Reuses a matching `tmp/zeta_q.h5` or `tmp/isdf_tensors_<N>.h5` cache when enabled.
2. **Screening**
   Evaluates $\chi^0_\bq(\br_\mu,\br_\nu;z)$ from real-time Green's-function products $-iG^{\gtrless}G^{\lessgtr}$ on the ISDF points, solves the Dyson equation $W_\bq(z)=[I-V_\bq\chi^0_\bq(z)]^{-1}V_\bq$, and compresses $W^c=W-V$ into shared real poles per $\bq$ ([Tangential W model](../../theory/tangential-w.md)).
3. **Self-energy**
   Builds $\Sigma^x$ and $\Sigma^c(\omega)$ on the real axis with the macroscopic $\bq\to 0$ head as a separate scalar channel ([the q → 0 head](../../theory/q0-head.md)). Dynamic modes extrapolate the $\Sigma^c$ band sum past `number_bands_sigma` ([band extrapolation](../../theory/band-extrapolation.md)).
4. **Quasiparticle Hamiltonian**
   Assembles the static Hermitian $\Sigma^{\mathrm{QSGW}}$ into $H = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{\mathrm{QSGW}}$ in the DFT basis and diagonalizes once (`calculation = "g0w0"`) or iterates to self-consistency with Anderson mixing (`calculation = "qsgw"`, [QSGW](../../theory/qsgw.md)).

</div>

<figure class="flowchart" markdown>
[![Full-frequency GW driver](../../assets/figures/g0.png)](../../assets/figures/g0.png)
<figcaption><strong>Fig. G0.</strong> The four stages on the production route (tangential <i>W</i>), read left to right within a stage, with input and output objects on the right; the dark strip on stage 4 is the QSGW loop back to stage 2.</figcaption>
</figure>

## Running {: #run }

=== "Local"
    ```bash
    uv run python -u -m gw.gw_jax -i lorrax.toml
    ```
=== "Perlmutter"
    ```bash
    source $SCRATCH/lorrax/lorrax-env.sh
    srun -N 1 -n 4 --gpus-per-node=4 lorrax-run python -u -m gw.gw_jax -i lorrax.toml
    ```
=== "Frontera"
    ```bash
    LORRAX_ROOT=$LORRAX LORRAX_RUN_DIR=$PWD LORRAX_INPUT=lorrax.toml sbatch $LORRAX/config/frontera/templates/gw_dev.sbatch
    ```

Run on a compute node with one MPI rank per GPU on a square $X \times Y$ device grid ($P = 1, 4, 9, 16, \dots$). See [Installation](../../using/installation.md#routes) for site builds.

A minimal production `lorrax.toml` (shared by `kin-ion`, `dipole`, and `gw.gw_jax`):

```toml
[system]
coulomb_truncation = "none"     # "none" (3D bulk) or "slab" (2D)
kgrid              = [4, 4, 4]  # verified against WFN.h5 at startup

[gw]
calculation          = "qsgw"        # "g0w0" or "qsgw"
frequency_dependence = "tangential"  # full-frequency real-axis minimax (recommended)
number_bands         = 200           # total bands in chi0 and Sigma sums
nval                 = 8             # valence subset near VBM/E_F (skip deep semicore!)
ncond                = 24            # conduction bands above CBM/E_F
sigma_omega_range    = [-8.0, 8.0]   # eV relative to E_F/VBM (default: QP span +/- 2 eV)
broadening           = 0.25          # eV (eta); (w_max - w_min)/eta sets minimax nodes & Sigma runtime
sc                   = { max_iter = 6, tol_ev = 0.005 }
```

Key choices to get right on the first run:

- **Pick an explicit `nval` / `ncond` subset.** Never request deep semicore bands in `nval` unless you need their quasiparticle shifts—they waste compute and in QSGW stay pinned to their DFT block by default anyway (`sc.semicore = "auto"`). If you set `ncond` and omit `nval`, LORRAX automatically selects every valence band in `WFN.h5`.
- **Keep band boundaries multiplet-clean.** Interior protected cuts at each $\bk$-point automatically expand to keep degenerate multiplets intact, while the outer QP top ($n_{\mathrm{occ}} + \texttt{ncond}$) and sum-over-bands tops (`number_bands`, `number_bands_chi`, `number_bands_sigma`) must not split a degenerate multiplet (1 meV tolerance) and require at least one spare band in `WFN.h5`. Check the resolved slices under `BAND WINDOWS` in `gwjax.out`.
- **Understand `sigma_omega_range` and `broadening`.** `sigma_omega_range` is in eV relative to $E_F$ (or DFT VBM/midgap); if omitted, it defaults to the requested QP band energy span padded by 2 eV on each side. The broadening `broadening` ($\eta$, default `0.25` eV) controls both spectral smoothing and cost: on crossing product windows the minimax real-time quadrature node count scales with $(\omega_{\max} - \omega_{\min}) / \eta$, directly governing $\Sigma$ runtime.
- **Auto-discovery and legacy decks.** If the run directory contains a single `centroids_frac_*.txt` file, `[gw] centroids_file` is discovered automatically. Metals also require `[gw] smearing` (eV). Legacy `[cohsex]` INI decks still parse; convert them with `python -m common.deck_toml gw.in -o lorrax.toml`.

## Choosing a Σ treatment {: #treatment }

Set `frequency_dependence` under `[gw]` independently of `calculation` (`"g0w0"` or `"qsgw"`). Use `"tangential"` for production full-frequency runs or `"gn_ppm"` for fast plasmon-pole checks on insulators; see [Theory §3.5](theory.md#sig-treat) and [Frequency treatments](../../theory/frequency-treatments.md) for derivations.

| `frequency_dependence` | Model for $W^c(z)$ | $W$ sampled at | Metals / Broken TR / QSGW |
|---|---|---|---|
| `"tangential"` *(recommended)* | Shared real poles per $\bq$ | Line + imaginary ladders + high-$\omega$ moments | Yes / Yes / Yes |
| `"gn_ppm"` | Godby–Needs one pole per $(\mu,\nu)$ | $W(0)$, $W(i\omega_p)$ ($\omega_p = 2$ Ry) | No / Yes / Yes |
| `"hl_ppm"` | Hybertsen–Louie one pole per $(\mu,\nu)$ | $W(0)$, $W(\omega_p)$ (real $\omega_p = 200$ Ry) | No / No / Yes |
| `"cd"` | Exact contour deformation (no pole fit) | Imaginary axis + real-axis knots | Insulators & metals / Yes / One-shot only (no head or band extrap.) |
| `"cohsex"` | Static screened exchange + Coulomb hole | $W(0)$ | No / Yes / Yes |
| `"hf"` (`"x_only"`) | Bare Hartree–Fock exchange ($\Sigma^c = 0$) | None ($V_\bq$ only) | Yes / Yes / Yes |

## Accuracy and convergence {: #accuracy }

The numerical controls (`sigma_quadrature_eps`, ISDF centroid count, tangential pole budget) each reach roughly 1 meV at their defaults. Band counts, the $\bk$-grid, and the QP matrix size are material-dependent convergence parameters. Errors below are `eqp0` (RMS / max over multiplet-closed states within ±10 eV of midgap / smallest gap error) against converged references:

| Parameter | Key | Measured sensitivity | How to converge |
|---|---|---|---|
| $\chi^0$ / $W$ band sum | `number_bands` | Si $4^3$ vs 536-band complete basis ($\Sigma^c$ extrapolated): 19.7 / 58 / −67 meV at 64 bands, 7.0 / 20 / −21 meV at 142 ($\sim N^{-1.2}$). | Increase `number_bands` ($\chi^0$ is never extrapolated; [band extrapolation](../../theory/band-extrapolation.md#trunc-scope)). |
| $\Sigma^c$ band sum | `band_extrapolation` | On by default; see [band extrapolation §5.4](../../theory/band-extrapolation.md#ex-measured). | Keep enabled (`true`). |
| QP matrix top $b_3$ | `ncond` | Si $4^3$ SOC QSGW (100 bands), direct gap vs $b_3 = N$: −107 meV at $b_3 = 16$, −59 at 40, −39 at 64. | Raise `ncond` toward `number_bands` ([QSGW §3.1](../../theory/qsgw.md#bands-qp)). |
| $\bk$-grid & Berry curvature | `kgrid` (`WFN.h5`) | Link error $\epsilon_{\mathrm{link}}$ printed by `dipole` and QSGW: 9% on MoS₂ $3\times 3$, 4.6% on Fe $4^3$, 3.4% on Si $4^3$. | Refine the $\bk$-grid ([velocity operator §3.6](../../theory/velocity-operator.md#berry-valid)). |
| ISDF centroids | `centroids_file` | $\Sigma^x$ RMS ≤ 1 meV at $N_\mu \approx 0.5\,r$ ([ISDF §4](../../theory/isdf.md#isdf-accuracy)). | Generate centroids on the $\Sigma$ pair window. |
| $\Sigma$ quadrature | `[expert]` `sigma_quadrature_eps` | Default `1e-4` agrees within 0.89 meV of `1e-6` (Fe $4^3$ QSGW, $E_F \pm 15$ eV). | Lower `sigma_quadrature_eps`. |
| Tangential poles | `[expert]` `sigma_w_accuracy` | 0.80 meV QP RMS vs contour deformation on Si ([Tangential W §7.9](../../theory/tangential-w.md#ritz-count)). | Keep `"production"`. |
| Deep semicore in QSGW | `sc.semicore` | Default `"auto"` (`"dft"`) pins semicore blocks to DFT; `"qp"` evaluates them at $\eta = 5$ eV (3.6 / 15.9 meV on Fe $4^3$ near $E_F$). | Keep `"auto"`, or add `[expert]` `sigma_omega_patches_ev` for explicit semicore windows. |

!!! note "Agreement with BerkeleyGW"
    On bulk Si with spin–orbit coupling, matched full-frequency $G_0W_0$ gaps agree with BerkeleyGW contour deformation to +0.1 meV (indirect) and +1.5 meV (direct), and static COHSEX $\Sigma$ agrees to 0.34 meV mean ([Measured agreement](../../using/berkeleygw-users.md#agreement)).

## Common startup checks {: #refusals }

Before Stage 1 begins, `gw.gw_jax` validates the deck, `WFN.h5`, all auxiliary HDF5 files (`INPUT FILES`), and estimated device memory (`MEMORY PLAN`). Every error prints the cause and exact fix in `gwjax.out`.

| Check | Cause | Fix |
|---|---|---|
| `kgrid` / `kshift` mismatch | `[system] kgrid` or `kshift` disagrees with `WFN.h5`. | Match `WFN.h5` or regenerate the NSCF wavefunction. |
| Ambiguous centroids | Multiple `centroids_frac_*.txt` files exist in the run directory. | Set `[gw] centroids_file` explicitly or remove stale files. |
| Missing or stale `kin_ion.h5` / `dipole.h5` | File missing, too few bands, wrong `nspinor`, or wrong operator/WFN provenance. | Rerun `gw.kin_ion_io` and `psp.get_dipole_mtxels` on the same `lorrax.toml`. |
| Split multiplet or no spare band | `ncond` or `number_bands*` cuts a degenerate multiplet or reaches the top of `WFN.h5`. | Pick a legal edge printed in the message and keep ≥ 1 spare band in `WFN.h5`. |
| Metal setup | Fractional occupations without `[gw] smearing`, or paired with `cohsex`/`gn_ppm`/`hl_ppm`. | Set `frequency_dependence = "tangential"` (or `"hf"`) and `smearing` (eV). |
| `tmp/` on unstriped CFS/DVS | `<run>/tmp` points to a filesystem that cannot safely host collective HDF5 writes. | Symlink `<run>/tmp` to a striped directory on `$PSCRATCH`. |
| `tmp/zeta_q.h5` clash | Existing `tmp/zeta_q.h5` was built for another centroid count or FFT grid. | Delete `tmp/zeta_q.h5` or use a separate run directory. |
| Memory plan warning | Estimated stage peak reaches or exceeds 85% of the GPU memory budget. | Increase the square GPU grid to at least the `P` printed in `MEMORY PLAN`. |
| QSGW unconverged | $\max\lvert E^{\mathrm{out}} - E^{\mathrm{in}}\rvert$ stays above `sc.tol_ev` after `sc.max_iter` maps. | Raise `sc.max_iter` (or seed from `qp_wfn_rotations.h5`) or widen `ncond`. |
