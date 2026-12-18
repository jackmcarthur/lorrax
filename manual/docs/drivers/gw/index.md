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

- **Step 0 — Preprocessing (automatic with `restart = "do_preprocessing"`):** selects orbit-closed ISDF interpolation points (`interp_points.dat`) via weighted k-means + **Coulomb refinement**, and builds `onebody.h5` ($T + V^{\mathrm{ion}}$, analytic velocity dipoles, Berry links).
- **Stage 1 — ISDF basis and $V_\bq$:** fits $\zeta_{\bq\mu}(\bG)$ in $\bG$ space and contracts it into `tmp/interactions.h5`, skipping `tmp/zeta.h5` by default.
- **Stage 2 — Screening $W_\bq(z)$:** evaluates real-time $\chi^0=-iGG$, solves Dyson on the irreducible $\bq$ wedge, and condenses $W^c$ into **shared real-axis poles** (`"tangential"`) or a **plasmon-pole model** (`"gn_ppm"`, or one-shot 3D `"hl_ppm"`).
- **Stage 3 — Self-energy $\Sigma$:** integrates $\Sigma^x$ and real-axis $\Sigma^c(\omega)$ on shell with the analytic $\bq\to 0$ head and band extrapolation.
- **Stage 4 — QP Hamiltonian:** diagonalizes static Hermitian $H=T+V^{\mathrm{ion}}+V^{\mathrm H}+\Sigma^{\mathrm{QSGW}}$ once (`"g0w0"`) or under Anderson mixing (`"qsgw"`), writing `eqp0.dat`, `eqp1.dat`, and `sigma_mnk.h5` (full off-diagonal $\Sigma_{mn\bk}$ matrices and `/qp_rotations`).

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
frequency_dependence = "tangential" # "gn_ppm" default; "hl_ppm" (one-shot 2D/3D), "tangential" (full-freq)
restart              = "do_preprocessing"   # auto-builds interp_points.dat and onebody.h5
number_bands         = 200
nval                 = 8
ncond                = 24
broadening           = 0.25         # eV
```

`restart = "do_preprocessing"` builds missing `interp_points.dat` and `onebody.h5` before Stage 1 and reuses valid caches on restarts. Set `calculation = "qsgw"` for self-consistent QSGW (`sc = { max_iter = 6, tol_ev = 0.005 }`) or `screening = "bse_ladder"` for electron–hole vertex corrections in $W$. Converge `number_bands` for $\chi^0$ (never extrapolated) with at least one spare band in `WFN.h5` and without cutting a degenerate multiplet; omit `nval` to keep every valence band or lower it to skip deep semicore. `sigma_omega_range` is optional (defaulting to the QP band span $\pm 2$ eV), and its width divided by `broadening` (`0.25` eV default) controls real-axis $\Sigma$ cost; metals also require `[gw] smearing` (`0.05`–`0.1` eV) and `"tangential"` ([Input keywords](keywords.md)).

## Σ treatments {: #treatment }

| `frequency_dependence` | $W^c(z)$ model | Scope |
|---|---|---|
| `"tangential"` | Shared real poles | Production full-frequency (insulators, metals, magnets, QSGW) |
| `"gn_ppm"` *(default)* | Godby–Needs pole (native ISDF) | Fast insulators (2D/3D, broken TRS, QSGW) |
| `"hl_ppm"` | Hybertsen–Louie $\bG$-space $f$-sum $\to$ $K = 24$ poles | One-shot $G_0W_0$ on 2D/3D insulators (BerkeleyGW default; `hl_ppm_one_shot_only`) |

??? note "Advanced Σ treatments (`cohsex`, `cd`, `hf`)"
    - `"cohsex"` — static $W(0)$ COHSEX reference on insulators.
    - `"cd"` — one-shot contour deformation benchmark (requires `head_correction = "off"` and `band_extrapolation = false`).
    - `"hf"` — bare exchange $\Sigma^x$ only, very fast (useful for `tmp/zeta.h5` backfill or [BerkeleyGW projection](../berkeleygw-export.md#import)).

See [Theory](theory.md#sig-treat) and [Frequency treatments](../../theory/frequency-treatments.md) (including [Hybertsen–Louie PPM](../../theory/frequency-treatments.md#hl-ppm)).

## Memory, accuracy, and preflight {: #accuracy }

<span id="refusals"></span>Dielectric inversion distributes $N_\mu\times N_\mu$ `complex128` matrices ($16N_\mu^2$ bytes each; $N_\mu\approx 5N_b$ scalar or $\sim 3N_b$ SOC at 5 meV) across all $P$ GPUs. Automatic three-tier GPU → host → disk streaming keeps device memory scaling as $N_q^0$, trading wall time and scratch disk instead of HBM as you refine the $\bk$-grid.

Default numerical controls hit ~1 meV precision; converge `number_bands`, `kgrid`, and QSGW `ncond` per material. Matched SOC Si $G_0W_0$ agrees with BerkeleyGW contour deformation to +0.1 meV indirect and +1.5 meV direct ([Measured agreement](../../using/berkeleygw-users.md#agreement)). Preflight gates check `kgrid`, degenerate band edges, metallic `smearing`, striped `tmp/`, and `MEMORY PLAN` before Stage 1.
