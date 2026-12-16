---
driver: gw
page: overview
---

# GW driver

`lorrax gw` Real-axis $G_0W_0$ and QSGW quasiparticle energies and orbitals via ISDF.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="overview"></div>

`lorrax gw` evaluates one-shot $G_0W_0$ or self-consistent QSGW directly on the real frequency axis from a single coarse `WFN.h5`. With `restart = "do_preprocessing"`, missing `interp_points.dat` and `onebody.h5` build automatically before Stage 1, feeding [`lorrax bands`](../../utilities/bands.md), [`lorrax downfold`](../../utilities/downfold.md), and [`lorrax bse`](../bse/index.md).
{: .lead }

<figure class="flowchart" markdown>
[![Full-frequency GW driver](../../assets/figures/g0.png)](../../assets/figures/g0.png)
<figcaption><strong>Fig. G0.</strong> Four tangential GW stages; the dark strip loops QSGW back to stage 2.</figcaption>
</figure>

## What it computes {: #what }

1. **ISDF basis and $V_\bq$.** Stage 1 fits $\zeta_{\bq\mu}(\bG)$ in $\bG$ space and contracts it into `tmp/interactions.h5`, skipping `tmp/zeta.h5` by default.
2. **Screening $W_\bq(z)$.** Stage 2 evaluates real-time $\chi^0=-iGG$, solves Dyson on the irreducible $\bq$ wedge, and condenses $W^c$ into shared real poles (`"tangential"`) or a single pole (`"gn_ppm"`).
3. **Self-energy $\Sigma$.** Stage 3 integrates $\Sigma^x$ and real-axis $\Sigma^c(\omega)$ on shell with the analytic $\bq\to 0$ head and band extrapolation.
4. **QP Hamiltonian.** Stage 4 diagonalizes static Hermitian $H=T+V^{\mathrm{ion}}+V^{\mathrm H}+\Sigma^{\mathrm{QSGW}}$ once (`"g0w0"`) or under Anderson mixing (`"qsgw"`), writing `eqp0.dat`, `eqp1.dat`, and `sigma_mnk.h5` (`/qp_rotations`).

## Running {: #run }

Launch on a square number of GPUs ($P = 1, 4, 9, 16, \dots$). `lorrax gw` reads `lorrax.in` and binds ranks automatically ([Installation](../../using/installation.md#routes)):

```bash
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw
```

```toml
[system]
pseudo_dir         = "."            # UPFs needed for kinetic, ionic, and dipole matrix elements
coulomb_truncation = "none"         # "none" (3D) or "slab" (2D)
kgrid              = [4, 4, 4]

[gw]
calculation          = "g0w0"       # or "qsgw" (with sc = { max_iter = 6, tol_ev = 0.005 })
frequency_dependence = "tangential" # "gn_ppm" default on insulators
restart              = "do_preprocessing"   # auto-builds interp_points.dat and onebody.h5
number_bands         = 200
nval                 = 8
ncond                = 24
broadening           = 0.25         # eV
```

With `restart = "do_preprocessing"`, `lorrax gw` automatically selects the ISDF interpolation points (`interp_points.dat`) and computes all kinetic, ionic, and dipole matrix elements (`onebody.h5`) in one pass before Stage 1, reusing valid caches on restarts. For self-consistent QSGW set `calculation = "qsgw"` (tuned via `sc = { max_iter = 6, tol_ev = 0.005 }`); for electron–hole vertex corrections in $W$, set `screening = "bse_ladder"`. Converge `number_bands` for $\chi^0$ (never extrapolated) with at least one spare band in `WFN.h5`, and avoid cutting through a degenerate set of bands. Omitting `nval` selects every valence band; setting a smaller `nval` skips deep semicore. `sigma_omega_range` is optional (defaulting to the requested QP band span $\pm 2$ eV), and its width divided by `broadening` controls real-axis $\Sigma$ runtime—leave `broadening = 0.25` eV unless you need sharper spectral resolution. Metals also require `[gw] smearing` (`0.05`–`0.1` eV) and `"tangential"` ([Input keywords](keywords.md)).

## Σ treatments {: #treatment }

| `frequency_dependence` | $W^c(z)$ model | Scope |
|---|---|---|
| `"tangential"` | Shared real poles | Production full-frequency (insulators, metals, magnets, QSGW) |
| `"gn_ppm"` *(default)* | Godby–Needs pole | Fast insulators (broken TRS, QSGW) |

??? note "Advanced Σ treatments (`cohsex`, `cd`, `hl_ppm`)"
    - `"cohsex"` — static $W(0)$ COHSEX reference on insulators.
    - `"cd"` — one-shot contour deformation benchmark (requires `head_correction = "off"` and `band_extrapolation = false`).
    - `"hl_ppm"` — Hybertsen–Louie plasmon-pole probe ($200$ Ry) on TRS insulators; prefer `"gn_ppm"` or `"tangential"` for production.

See [Theory](theory.md#sig-treat) and [Frequency treatments](../../theory/frequency-treatments.md).

## Memory, accuracy, and preflight {: #accuracy }

<span id="refusals"></span>Dielectric inversion distributes $N_\mu\times N_\mu$ `complex128` matrices ($16N_\mu^2$ bytes each; $N_\mu\approx 5N_b$ scalar or $\sim 3N_b$ SOC at 5 meV) across all $P$ GPUs. Automatic three-tier GPU → host → disk streaming keeps device memory scaling as $N_q^0$, trading wall time and scratch disk instead of HBM as you refine the $\bk$-grid.

Default numerical controls hit ~1 meV precision; converge `number_bands`, `kgrid`, and QSGW `ncond` per material. Matched SOC Si $G_0W_0$ agrees with BerkeleyGW contour deformation to +0.1 meV indirect and +1.5 meV direct ([Measured agreement](../../using/berkeleygw-users.md#agreement)). Preflight gates check `kgrid`, degenerate band edges, metallic `smearing`, striped `tmp/`, and `MEMORY PLAN` before Stage 1.
