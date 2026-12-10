---
driver: gw
page: theory
---

# The multipole W model

`[gw] frequency_dependence = "mpa"` The elementwise multipole approximation (MPA) fit of $W^c$, retained as a comparison model against the production tangential $W$ model.
{: .page-summary }

This unlisted reference documents `[gw] frequency_dependence = "mpa"`, which fits $n_p$ complex poles independently to every matrix element of $W^c$ from $2n_p$ complex samples on two lines above the real axis (Leon *et al.* [1, 2]). For production full-frequency GW and QSGW, use `frequency_dependence = "tangential"` ([Tangential W model](tangential-w.md)). Parts of the MPA sampling machinery are also reused for the scalar $\bq\to 0$ head fit on the tangential route ([The q → 0 head §3](q0-head.md#poles)).

## Overview {: #overview }

!!! treatment supported "mpa · Elementwise multipole · full frequency"
    $n_p$ complex poles per matrix element (`[expert] mpa_n_poles`, default 8), fitted to $2n_p$ samples on two lines above the real axis.

    $$
    W^c_{\bq}(\mu,\nu;z)=\sum_{j=1}^{n_p}R_{j\bq}(\mu,\nu)\left[\frac{1}{z-\Omega_{j\bq}(\mu,\nu)}-\frac{1}{z+\Omega_{j\bq}(\mu,\nu)}\right],\qquad \mathrm{Im}\,\Omega_j\le 0 \tag{1}
    $$

    ```toml
    [gw]
    calculation          = "g0w0"
    frequency_dependence = "mpa"
    nval                 = 4
    ncond                = 4
    sigma_omega_range    = [-10.0, 10.0]
    broadening           = 0.25

    [expert]
    mpa_n_poles = 8
    ```

    Runs on insulators and time-reversal-symmetric metals; broken-TRS metals are not supported (use `frequency_dependence = "tangential"`).

## The model and double-parallel sampling {: #model }

`gw.mpa.model` · `gw.mpa.sampling.double_parallel_grid`
{: .in-code }

<span id="mpa-samples"></span>With $\omega_m=\max\Delta$ over the screening bands and $n_p$ nested fractions $0=s_0<\dots<s_{n_p-1}=1$, the $2n_p$ samples lie on two parallel lines above the real axis:

$$
z^{(1)}_n=\omega_m s_n^{\alpha}+i\varpi_1,\qquad z^{(2)}_n=\omega_m s_n^{\alpha}+i\varpi_2,\qquad n=0,\dots,n_p-1 \tag{2}
$$

with `[expert] mpa_varpi_near_ry = 0.2` Ry, `mpa_varpi_far_ry = 2.0` Ry, and `mpa_sampling_alpha` defaulting to 1 on insulators and 2 on metals. On insulators the first near point is $z=0$; on metals it shifts to $i\varpi_0$ (`mpa_metal_origin_shift_ry`, default $2\times 10^{-5}$ Ry) to avoid zero-energy intraband poles.

<figure class="flowchart" markdown>
[![Multipole W (MPA, elementwise)](../assets/figures/g8.png)](../assets/figures/g8.png)
<figcaption><strong>Fig. G8.</strong> Elementwise MPA: $\chi^0$ and Dyson at $2n_p$ double-parallel points, elementwise Loewner pole identification and residue fit, followed by batched pole evaluation in time-node $\Sigma$.</figcaption>
</figure>

## Elementwise pole fit, metals and χ⁰ lines {: #mpa-fit }

`gw.mpa.pade_fit.fit_mpa_poles` · `minimax.damped_line_rule`
{: .in-code }

<span id="mpa-metal"></span><span id="mpa-lines"></span>For each matrix element on the $\bq$ wedge, splitting samples into even ($s$) and odd ($r$) sets in $x=z^2$ forms the Loewner pencil (`mpa_pole_solver = "loewner"`, or `"companion"` / `"thiele"`):

$$
L_{sr}=\frac{W^c_s-W^c_r}{x_s-x_r},\qquad L^{x}_{sr}=\frac{x_sW^c_s-x_rW^c_r}{x_s-x_r},\qquad \Omega_j^2=\mathrm{eig}\big(L^{+}L^{x}\big) \tag{3}
$$

Poles are reflected to $\mathrm{Re}\,\Omega^2\ge 0$ and $\mathrm{Im}\,\Omega^2\le 0$, pruned for coincidences/outliers, and refitted by complex least squares for residues $R_{j\bq}(\mu,\nu)$ (`B_p`). On broken-TRS insulators, an odd residue $D_j$ is fitted to $W_{\mathrm{odd}}$:

$$
W^c(z)=\sum_j\left[\frac{R_{j,+}}{z-\Omega_j}-\frac{R_{j,-}}{z+\Omega_j}\right],\qquad R_{j,\pm}=R_j\pm D_j \tag{4}
$$

with empty branches using $R_+$ and occupied branches $R_-$ ([Frequency treatments (4.4)](frequency-treatments.md#ppm-odd)). On metals, the origin sample $i\varpi_0$ uses an exact ordered band-pair scan ([Metals §2.3](metals.md#resp-origin)), while all other points on line $i$ share a positive real-time Gauss–Legendre rule damped by $\varpi_i$ (panels 16 periods wide, order capped at `minimax_max_nodes`, error target `minimax_target_error` relative to $1/\varpi_i$):

$$
\frac{\Delta}{\Delta^2-z^2}=\int_0^\infty e^{izt}\sin(\Delta t)\,dt\approx\sum_i w_i\,e^{izt_i}\sin(\Delta t_i),\qquad t_{\max}=\frac{\ln(2/\varepsilon_\chi)}{\varpi},\quad w_i>0 \tag{5}
$$

## Σ, head and BSE compatibility {: #sigma }

`gw.mpa.sigma`
{: .in-code }

<span id="head"></span><span id="bgw-q0"></span><span id="files"></span>The shared time-node $\Sigma$ executor processes MPA poles in resident batches of `[expert] mpa_pole_batch_size` (default 4), repeating each time node once per batch (unlike tangential $W$, which synthesizes all poles inside one pass). Scalar `mpa` supports band extrapolation ([Band extrapolation](band-extrapolation.md)), coarse 5 eV semicore windows ([Time–frequency transforms §8.3](time-frequency.md#win-coarse)), and one-shot `screening = "bse_ladder"` on TRS insulators. Under QSGW, elementwise MPA is poorly conditioned across iterations (10–20 meV jitter between maps); use `frequency_dependence = "tangential"` instead.

The $\bq\to 0$ head is fitted on the identical $2n_p$ grid with exact static pinning (`dipole.h5` required). For 3D cross-code checks (`[system] coulomb_truncation = "none"`), `[expert] bgw_metal_q0_treatment = "bgw_q0shift"` emulates BerkeleyGW's shifted $\bq_0$ using `[expert] bgw_metal_q0_vector` (default `"0 0 0.125"`), disabling `mc_average_vcoul_body`.

MPA writes `tmp/mpa/mpa_samples_<label>.h5` and `tmp/mpa/mpa_fit_<label>.h5` (reusable in one-shot runs via `[expert] mpa_fit_reuse_file`, write-once unless `mpa_overwrite_completed_artifacts = true`). Because MPA does not persist a validated static $W(0)$ or `W0_lr`, running BSE against an MPA restart stops with an error: rerun GW with `frequency_dependence = "tangential"` (one-shot scalar/2c), `"cohsex"`, `"gn_ppm"`, or `"hl_ppm"` and `write_restart_tensors = true`.

## Limits and `[expert]` keywords {: #refusals }

<span id="keywords"></span><span id="mpa"></span><span id="retired"></span>Configuration validation stops on `mpa_n_poles` outside 1–16, `mpa_sampling_alpha` outside `{1, 2}`, invalid line heights ($0<\varpi_1<\varpi_2$), `mpa_metal_origin_shift_ry` on an insulator, coincident $z^2$ samples, broken-TRS metals, `mpa_fit_reuse_file` outside one-shot `mpa`, `bgw_q0shift` on 2D slabs or outside `mpa`, or retired `sigma_w_model` (replaced by `[gw] frequency_dependence`). Under `frequency_dependence = "tangential"` with `head_correction = "full"`, the first seven `mpa_*` sampling keys below tune the scalar head fit; the remaining three `mpa_*` keys (and all ten when `head_correction = "off"`) raise an unused-key error.

| `[expert]` key | Default | Role |
|---|---|---|
| `mpa_n_poles` | `8` | Poles per element (1–16) |
| `mpa_sampling_alpha` | `1` (ins.) / `2` (metal) | Nested grid exponent $\alpha$ |
| `mpa_sampling_schedule` | `"nested"` | Point continuation above 8 poles (`"nested"` / `"leon"`) |
| `mpa_pole_solver` | `"loewner"` | Pole solver (`"loewner"` / `"companion"` / `"thiele"`) |
| `mpa_varpi_near_ry`, `mpa_varpi_far_ry` | `0.2`, `2.0` | Near and far sampling line heights (Ry) |
| `mpa_metal_origin_shift_ry` | `2e-5` | Metal-only first near-line shift $i\varpi_0$ (Ry) |
| `mpa_pole_batch_size` | `4` | Resident pole batch size in $\Sigma$ (1–8) |
| `mpa_fit_reuse_file` | `""` | Authenticated one-shot MPA fit file to reuse |
| `mpa_overwrite_completed_artifacts` | `false` | Allow overwriting completed MPA HDF5 files |
| `bgw_metal_q0_treatment`, `bgw_metal_q0_vector` | `"exact"`, `"0 0 0.125"` | `"bgw_q0shift"` shifted-$\bq_0$ emulation (3D `mpa` only) |

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $n_p$, $\varpi_1$, $\varpi_2$, $\omega_m$, $\alpha$ | MPA pole count, line heights, span, grading exponent |
| $R_{j\bq}(\mu,\nu)$, $\Omega_{j\bq}(\mu,\nu)$; $R_{j,\pm}$ | elementwise residues and poles; broken-TRS branch residues $R_j\pm D_j$ |

## References {: #refs }

1. D. A. Leon, C. Cardoso, T. Chiarotti, D. Varsano, E. Molinari and A. Ferretti, Phys. Rev. B 104, 115157 (2021).
2. D. A. Leon, A. Ferretti, D. Varsano, E. Molinari and C. Cardoso, Phys. Rev. B 107, 155130 (2023).
