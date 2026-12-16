---
driver: gw
page: overview
---

# GW driver

`lorrax gw` (`gw.gw_jax`) Quasiparticle energies and orbitals from the ISDF-compressed GW self-energy.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="overview"></div>

Computes one-shot $G_0W_0$ or quasiparticle self-consistent QSGW energies and rotated orbitals on the real frequency axis. It runs after the mean field and preprocessing ([`lorrax interp-points`](../../utilities/centroids.md) and [`lorrax onebody`](../../utilities/kin-ion.md), or builds both automatically via `[gw] restart = "do_preprocessing"`), and supplies inputs to [`lorrax bands`](../../utilities/htransform.md), [`lorrax downfold`](../../utilities/downfold.md), and both BSE drivers.
{: .lead }

<div class="glance" markdown>

Invoke
:   `lorrax gw` (auto-discovers `-i lorrax.in`; aliases `lorrax-gw`, `python -m gw.gw_jax -i lorrax.in`)

Reads
:   `lorrax.in` (TOML; `lorrax.toml` also accepted), `WFN.h5`, `interp_points.dat`, `onebody.h5` (`/kin_ion`, `/dipole`, and `/parallel_transport` under QSGW; legacy standalone files also read)

Writes
:   `gw.out`, `eqp0.dat`, `eqp1.dat`, `sigma_diag.dat`, `sigma_mnk.h5` (with embedded `/qp_rotations`), `tmp/interactions.h5`

Σ treatment
:   full-frequency `tangential` model or Godby–Needs plasmon pole `gn_ppm`, plus reference modes `cd`, `hl_ppm`, `cohsex`, and `hf` ([below](#treatment))

</div>

## What it computes {: #what }

<div class="stages" markdown>

1. **ISDF basis and bare Coulomb metric**
   Fits the interpolation vectors $\zeta_{\bq\mu}(\bG)$ over the pair-density band windows and contracts them with the Coulomb kernel on $|\bq+\bG|^2 \le$ `bare_coulomb_cutoff` to form $V_\bq(\mu,\nu)$ (plus a separate `V_qmunu_scr` when `screened_coulomb_cutoff` is set below `bare_coulomb_cutoff`), storing interactions, long-range channels, and low-$\bG$ slab shells in `tmp/interactions.h5`. By default `[gw] write_zeta = false` skips writing `tmp/zeta.h5`; when `restart` is `"auto"`, `"do_preprocessing"`, or `true`, a matching `tmp/interactions.h5` is reused directly.
2. **Screening**
   Evaluates the independent-particle response $\chi^0_\bq(\br_\mu,\br_\nu;z)$ from real-time Green's-function products $-i G^{\gtrless} G^{\lessgtr}$ on the ISDF points, then solves the Dyson equation $W_\bq(z) = [I - V_\bq\chi^0_\bq(z)]^{-1} V_\bq$ at each irreducible $\bq$. On the production route, the correlation part $W^c = W - V$ is condensed into a single set of shared real poles per $\bq$ ([Tangential W model](../../theory/tangential-w.md)).
3. **Self-energy**
   Evaluates bare exchange $\Sigma^x$ and dynamic correlation $\Sigma^c(\omega)$ on the real axis at each state's own energy, treating the singular $\bq \to 0$ head as a separate scalar channel ([the q → 0 head](../../theory/q0-head.md)). On dynamic frequency treatments, the $\Sigma^c$ band sum is extrapolated past `number_bands_sigma` ([band extrapolation](../../theory/band-extrapolation.md)).
4. **Quasiparticle Hamiltonian**
   Rather than solving a nonlinear quasiparticle equation, LORRAX assembles the static Hermitian self-energy $\Sigma^{\mathrm{QSGW}}$ into $H = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{\mathrm{QSGW}}$ in the DFT basis. That Hamiltonian is diagonalized once for `calculation = "g0w0"`, or iterated to self-consistency with Anderson mixing for `calculation = "qsgw"` ([QSGW](../../theory/qsgw.md)), storing the unitary rotations $U_\bk$ and $E^{\mathrm{QP}}$ under `/qp_rotations` inside `sigma_mnk.h5`.

</div>

<figure class="flowchart" markdown>
[![Full-frequency GW driver](../../assets/figures/g0.png)](../../assets/figures/g0.png)
<figcaption><strong>Fig. G0.</strong> The four stages on the production route (tangential <i>W</i>), read left to right within a stage, with input and output objects on the right. The dark strip on stage 4 is the QSGW loop back to stage 2.</figcaption>
</figure>

## Running {: #run }

=== "Local"
    ```bash
    uv run lorrax gw
    ```
=== "Perlmutter"
    ```bash
    module load lorrax    # or: source $SCRATCH/lorrax/lorrax-env.sh
    srun -N 1 -n 4 --gpus-per-node=4 lorrax gw
    ```
=== "Frontera"
    ```bash
    LORRAX_ROOT=$LORRAX LORRAX_RUN_DIR=$PWD LORRAX_INPUT=lorrax.in sbatch $LORRAX/config/frontera/templates/gw_dev.sbatch
    ```

Run on a compute node with one MPI rank per GPU on a square $X \times Y$ device grid ($P = 1, 4, 9, 16, \dots$). `lorrax gw` auto-discovers `-i lorrax.in` in the working directory; `lorrax-gw` and `python -u -m gw.gw_jax -i lorrax.in` remain supported. Site builds and environment setup are covered on [Installation](../../using/installation.md#routes).

A minimal production `lorrax.in` shared by preprocessing, GW, bands, and BSE:

```toml
[system]
coulomb_truncation = "none"              # "none" (3D bulk) or "slab" (2D)
kgrid              = [4, 4, 4]           # verified against WFN.h5 at startup

[gw]
calculation          = "qsgw"            # "g0w0" or "qsgw"
frequency_dependence = "tangential"      # full-frequency real-axis minimax (default: "gn_ppm" on insulators)
restart              = "do_preprocessing" # builds missing interp_points.dat and onebody.h5 inline
number_bands         = 200               # total bands in chi0 and Sigma sums
nval                 = 8                 # valence subset near VBM/E_F (skip deep semicore!)
ncond                = 24                # conduction bands above CBM/E_F
sigma_omega_range    = [-8.0, 8.0]       # eV relative to E_F/VBM (default: QP span +/- 2 eV)
broadening           = 0.25              # eV (eta); (w_max - w_min)/eta sets minimax nodes & Sigma runtime
sc                   = { max_iter = 6, tol_ev = 0.005 }
```

Every other keyword takes its default ([Input keywords](keywords.md)). Choose `number_bands` for $\chi^0$, which is never extrapolated, and request an explicit frontier window with `nval` and `ncond` near the gap or Fermi level. Deep semicore states should usually be left out of `nval` because they add unnecessary work and stay pinned to their DFT block in QSGW under the default `sc.semicore = "auto"`. If you set `ncond` and omit `nval`, LORRAX includes every valence band in `WFN.h5`. Interior cuts at each $\bk$-point expand automatically to keep degenerate multiplets intact. By contrast, the outer QP edge at $n_{\mathrm{occ}} + n_{\mathrm{cond}}$ and the sum-over-bands tops set by `number_bands`, `number_bands_chi`, and `number_bands_sigma` must not split any degenerate multiplet within 1 meV and require at least one spare band in `WFN.h5`. You can inspect the exact resolved slices under `BAND WINDOWS` in `gw.out`.

The frequency window `sigma_omega_range` is given in eV relative to $E_F$, or the DFT VBM/midgap on insulators. When omitted, it defaults to the requested QP band energy span padded by 2 eV on each side. The retarded broadening `broadening` ($\eta$, default `0.25` eV) governs both spectral smoothing and cost. On crossing product windows, the minimax real-time quadrature node count scales proportionally to $(\omega_{\max} - \omega_{\min}) / \eta$, so widening `sigma_omega_range` or lowering `broadening` directly increases the runtime of the $\Sigma$ stage.

With `restart = "do_preprocessing"`, `lorrax gw` probes preprocessing and restart state in one collective pass, prints `PREPROCESSING CHECKLIST` and `RESTART CHECKLIST` in `gw.out`, and runs any missing `interp_points.dat` (calibrated by `[interp_points]` / `[gw]` `p_tolerance`, default `5.0` meV in `[1.0, 10.0]` meV) or `onebody.h5` groups automatically before Stage 1. Existing `interp_points.dat` (or a single legacy `centroids_frac_*.txt`) and `onebody.h5` (or legacy `kin_ion.h5`, `dipole.h5`, `parallel_transport.h5`) files are discovered automatically. Metals additionally require `[gw] smearing` in eV to define their Fermi–Dirac occupations (e.g. `0.1` eV ≈ 1160 K; typical literature range `0.05`–`0.1` eV ≈ 580–1160 K; [Metals](../../theory/metals.md)). Legacy `[cohsex]` INI decks still parse directly and convert to TOML with `lorrax migrate gw.in -o lorrax.in`.

## Choosing a Σ treatment {: #treatment }

Two treatments are meant for production runs: the full-frequency tangential model, which handles insulators, metals, and systems with broken time-reversal symmetry, and the Godby–Needs plasmon pole for fast checks on insulators. The remaining modes are kept for debugging and comparison, while `calculation` (`"g0w0"` or `"qsgw"`) is an independent choice. Elementwise body MPA (`"mpa"`) is retired in LORRAX 1.0 in favor of `"tangential"` and `"cd"`. Derivations and equations appear in [Theory](theory.md#sig-treat) and [Frequency treatments](../../theory/frequency-treatments.md).

| `frequency_dependence` | Model for $W^c(z)$ | $W$ sampled at | Metals / Broken TR / QSGW |
|---|---|---|---|
| `"tangential"` *(recommended)* | Shared real poles per $\bq$ | Line, imaginary ladders, and high-$\omega$ moments | Yes / Yes / Yes |
| `"gn_ppm"` *(default on insulators)* | Godby–Needs one pole per $(\mu,\nu)$ | $W(0)$ and $W(i\omega_p)$ at $\omega_p = 2$ Ry | No / Yes / Yes |
| `"hl_ppm"` | Hybertsen–Louie one pole per $(\mu,\nu)$ | $W(0)$ and real $W(\omega_p)$ at $\omega_p = 200$ Ry | No / No / Yes |
| `"cd"` | Exact contour deformation without a pole fit | Imaginary axis and real-axis knots | Yes / Yes / One-shot only (no head or band extrap.) |
| `"cohsex"` | Static screened exchange plus Coulomb hole | $W(0)$ | No / Yes / Yes |
| `"hf"` *(alias `"x_only"`)* | Bare Hartree–Fock exchange with $\Sigma^c = 0$ | None ($V_\bq$ only) | Yes / Yes / Yes |

## Accuracy and convergence {: #accuracy }

The numerical controls—`sigma_quadrature_eps`, the ISDF interpolation-point count, and the tangential pole budget—each reach roughly 1 meV at their defaults. Band counts, the $\bk$-grid, the QP matrix size, and deep semicore settings are material-dependent physical parameters that need to be converged for each system. Unless noted otherwise, the numbers below are `eqp0` errors against a converged reference, reported as RMS / maximum over multiplet-closed states within ±10 eV of midgap / error in the smallest gap.

| Parameter | Key | Measured sensitivity | How to converge |
|---|---|---|---|
| $\chi^0$ and $W$ band sum | `number_bands` | On Si $4^3$ against a 536-band complete basis with extrapolated $\Sigma^c$: 19.7 / 58 / −67 meV at 64 bands, dropping to 7.0 / 20 / −21 meV at 142 bands ($\sim N^{-1.2}$). | Increase `number_bands`, since $\chi^0$ is never extrapolated ([band extrapolation](../../theory/band-extrapolation.md#trunc-scope)). |
| $\Sigma^c$ band sum | `band_extrapolation` | Enabled by default; measured accuracy is tabulated in [band extrapolation](../../theory/band-extrapolation.md#ex-measured). | Keep enabled (`true`). |
| QP matrix top $b_3$ | `ncond` | On Si $4^3$ SOC QSGW with 100 bands, direct-gap error against $b_3 = N$: −107 meV at $b_3 = 16$, −59 meV at 40, and −39 meV at 64. | Raise `ncond` toward `number_bands` ([QSGW](../../theory/qsgw.md#bands-qp)). |
| $\bk$-grid and Berry curvature | `kgrid` (`WFN.h5`) | Link error $\epsilon_{\mathrm{link}}$ printed by `onebody` and QSGW: 9% on MoS₂ $3\times 3$, 4.6% on Fe $4^3$, and 3.4% on Si $4^3$. On MoS₂ $3\times 3$, the QSGW gap is 5.167 eV without the Berry-curvature link term and 4.483 eV with it. | Refine the $\bk$-grid ([velocity operator](../../theory/velocity-operator.md#berry-valid)). |
| ISDF interpolation points | `p_tolerance`, `interp_points_file` | Bare-exchange RMS stays at or below 1 meV once $N_\mu \approx 0.5\,r$ ([ISDF](../../theory/isdf.md#isdf-accuracy)). | Tune `p_tolerance` (default `5.0`, range `1.0`–`10.0` meV) or run `lorrax interp-points` (or `restart = "do_preprocessing"`). |
| $\Sigma$ quadrature | `[expert]` `sigma_quadrature_eps` | Default `1e-4` agrees within 0.89 meV of `1e-6` on Fe $4^3$ QSGW across $E_F \pm 15$ eV. | Lower `sigma_quadrature_eps`. |
| Tangential poles | `[expert]` `sigma_w_accuracy` | 0.80 meV QP RMS against contour deformation on bulk Si ([Tangential W](../../theory/tangential-w.md#ritz-count)). | Keep `"production"`. |
| Deep semicore in QSGW | `sc.semicore` | Default `"auto"` pins semicore blocks to DFT. Setting `"qp"` evaluates them at $\eta = 5$ eV, shifting states within $E_F \pm 1$ eV by 3.6 / 15.9 meV on Fe $4^3$ and 2.9 / 20.0 meV on MoS₂ $3\times 3$. | Keep `"auto"`, or add `[expert]` `sigma_omega_patches_ev` windows at smaller $\eta$. |

!!! note "Agreement with BerkeleyGW"
    On bulk Si with spin–orbit coupling, matched full-frequency $G_0W_0$ calculations agree with BerkeleyGW contour deformation to +0.1 meV on the indirect gap and +1.5 meV on the direct gap, and static COHSEX $\Sigma$ agrees to 0.34 meV mean. No metal or slab has a matched comparison yet. Settings and the full comparison table appear on [Measured agreement](../../using/berkeleygw-users.md#agreement).

## Common startup checks {: #refusals }

Before Stage 1 begins, `lorrax gw` checks the deck, `WFN.h5`, all auxiliary HDF5 inputs, restart artifacts, and the estimated memory plan. Whenever a check fails, `gw.out` reports the exact cause and how to resolve it.

| Check | Cause | Fix |
|---|---|---|
| `kgrid` or `kshift` mismatch | `[system] kgrid` or `kshift` disagrees with `WFN.h5`. | Match `WFN.h5` or regenerate the NSCF wavefunction. |
| Ambiguous interpolation points | No `interp_points.dat` exists and multiple legacy point tables sit in the run directory. | Set `[gw] interp_points_file` explicitly or remove stale files. |
| Missing or stale `onebody.h5` | Required `/kin_ion`, `/dipole`, or `/parallel_transport` group (or legacy standalone file) is missing, has too few bands, or mismatches `WFN.h5`. | Set `restart = "do_preprocessing"` or rerun `lorrax onebody`. |
| Split multiplet or no spare band | `ncond` or `number_bands*` cuts a degenerate multiplet or reaches the top of `WFN.h5`. | Pick a legal edge printed in the error message and keep at least one spare band in `WFN.h5`. |
| Metal setup | Fractional occupations without `[gw] smearing`, or paired with `cohsex`, `gn_ppm`, or `hl_ppm`. | Set `frequency_dependence = "tangential"` (or `"cd"` / `"hf"`) and provide `smearing` in eV. |
| `tmp/` on unstriped CFS/DVS | `<run>/tmp` points to a filesystem that cannot safely host collective HDF5 writes. | Symlink `<run>/tmp` to a striped directory on `$PSCRATCH`. |
| `tmp/zeta.h5` clash | With `write_zeta = true`, an existing `tmp/zeta.h5` was built for another point count or FFT grid. | Delete `tmp/zeta.h5` or use a separate run directory. |
| Memory plan warning | Estimated stage peak reaches or exceeds 85% of the GPU memory budget. | Increase the square GPU grid to at least the $P$ printed in `MEMORY PLAN`. |
| QSGW unconverged | $\max\lvert E^{\mathrm{out}} - E^{\mathrm{in}}\rvert$ stays above `sc.tol_ev` after `sc.max_iter` maps. | Raise `sc.max_iter`, warm-start from `sigma_mnk.h5` (`/qp_rotations`), or widen `ncond`. |
