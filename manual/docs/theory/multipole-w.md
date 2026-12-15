---
driver: gw
page: theory
---

# The multipole W model

`[gw] frequency_dependence = "mpa"` The elementwise multipole approximation (MPA) fit of $W^c$, retained as a comparison model alongside the production tangential $W$ model.
{: .page-summary }

This unlisted reference documents `[gw] frequency_dependence = "mpa"`, which fits $n_p$ complex poles independently to every matrix element of $W^c_\bq(\mu,\nu;z)$ from $2n_p$ frequency samples on two lines above the real axis (Leon *et al.* [1, 2]). For production full-frequency GW and QSGW runs, use `frequency_dependence = "tangential"` ([tangential W model](tangential-w.md)). Parts of the MPA double-parallel sampling machinery are also reused to fit the scalar $\bq\to 0$ head on the tangential route ([the q → 0 head](q0-head.md#poles)).

## Double-parallel sampling and elementwise pole fit {: #model }

!!! treatment supported "mpa · Elementwise multipole · full frequency"
    Fits $n_p$ complex poles per matrix element (`[expert] mpa_n_poles`, default 8) to $2n_p$ complex samples along two parallel lines above the real axis:

    $$
    W^c_{\bq}(\mu,\nu;z) = \sum_{j=1}^{n_p} R_{j\bq}(\mu,\nu)\left[\frac{1}{z - \Omega_{j\bq}(\mu,\nu)} - \frac{1}{z + \Omega_{j\bq}(\mu,\nu)}\right],
    \qquad \mathrm{Im}\,\Omega_j \le 0.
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

    Supports insulators and time-reversal-symmetric metals; broken-TRS metals are not supported (use `frequency_dependence = "tangential"`).

With $\omega_m = \max\Delta$ across the screening bands and $n_p$ nested fractions $0 = s_0 < \dots < s_{n_p-1} = 1$, the $2n_p$ frequency samples lie on two lines parallel to the real axis:

$$
z^{(1)}_n = \omega_m s_n^{\alpha} + i\varpi_1,
\qquad
z^{(2)}_n = \omega_m s_n^{\alpha} + i\varpi_2,
\qquad n = 0, \dots, n_p - 1.
$$

By default, `[expert] mpa_varpi_near_ry = 0.2` Ry, `mpa_varpi_far_ry = 2.0` Ry, and `mpa_sampling_alpha` is `1` on insulators and `2` on metals. On insulators the first near-line point is $z = 0$ exactly; on metals it shifts to $i\varpi_0$ (`mpa_metal_origin_shift_ry`, default $2\times 10^{-5}$ Ry) to step off the zero-energy intraband transitions.

<figure class="flowchart" markdown>
[![Multipole W (MPA, elementwise)](../assets/figures/g8.png)](../assets/figures/g8.png)
<figcaption><strong>Fig. G8.</strong> Elementwise MPA workflow: evaluating $\chi^0$ and Dyson at $2n_p$ double-parallel points, identifying poles element by element via a Loewner pencil and refitting residues, and sweeping $\Sigma^c$ in resident pole batches.</figcaption>
</figure>

For each matrix element $(\bq, \mu, \nu)$ on the irreducible $\bq$ wedge, splitting the samples into even indices $s$ and odd indices $r$ in $x = z^2$ forms a small Loewner pencil—controlled by `[expert] mpa_pole_solver = "loewner"`, `"companion"`, or `"thiele"`:

$$
L_{sr} = \frac{W^c_s - W^c_r}{x_s - x_r},
\qquad
L^x_{sr} = \frac{x_s W^c_s - x_r W^c_r}{x_s - x_r},
\qquad
\Omega_j^2 = \mathrm{eig}\big(L^+ L^x\big).
$$

Identified poles pass through physical guards in order—reflecting $\mathrm{Re}\,\Omega^2 < 0$, enforcing time ordering $\mathrm{Im}\,\Omega^2 \le 0$, and pruning coincident or outlier poles—before a complex least-squares solve over all $2n_p$ samples fixes the residues $R_{j\bq}(\mu,\nu)$. More poles are not monotonically better: raise $n_p$ only against held-out $W$ and QP energies.

On insulators with broken time-reversal symmetry, an additional fixed-pole least-squares fit on the antisymmetric part $W_{\mathrm{odd}}$ supplies an odd residue $D_j$ so that empty branches consume $R_{j,+}$ and occupied branches consume $R_{j,-}$ ([frequency treatments](frequency-treatments.md#ppm-odd)):

$$
W^c(z) = \sum_j \left[\frac{R_{j,+}}{z - \Omega_j} - \frac{R_{j,-}}{z + \Omega_j}\right],
\qquad R_{j,\pm} = R_j \pm D_j.
$$

On metals, the near-origin sample $i\varpi_0$ is evaluated by an exact ordered band-pair scan ([metals](metals.md#resp-origin)). All remaining line samples share a positive real-time Gauss–Legendre rule damped by the line height $\varpi_i$ (using 16-period panels capped at `minimax_max_nodes` and certified to `minimax_target_error` relative to $1/\varpi_i$):

$$
\frac{\Delta}{\Delta^2 - z^2} = \int_0^\infty e^{izt}\sin(\Delta t)\,dt \approx \sum_i w_i\,e^{izt_i}\sin(\Delta t_i),
\qquad t_{\max} = \frac{\ln(2/\varepsilon_\chi)}{\varpi}, \quad w_i > 0.
$$

## Self-energy, head, and BSE compatibility {: #sigma }

The shared time-node $\Sigma^c$ executor processes elementwise MPA poles in resident batches of `[expert] mpa_pole_batch_size` (default 4), repeating each time node once per batch—unlike the tangential model, which synthesizes all poles inside a single node pass. Scalar MPA supports [band extrapolation](band-extrapolation.md), coarse 5 eV semicore windows ([time–frequency transforms](time-frequency.md#win-coarse)), and one-shot `screening = "bse_ladder"` on time-reversal-symmetric insulators. Under QSGW, the elementwise fit is not identifiable from its 16 samples, so $\Sigma^c$ jumps by 10–20 meV between maps: use the tangential model instead.

The $\bq\to 0$ head is fitted on the same $2n_p$ frequency grid with exact static pinning (requiring `dipole.h5`). <span id="bgw-q0"></span>For 3D cross-code comparisons with `[system] coulomb_truncation = "none"`, setting `[expert] bgw_metal_q0_treatment = "bgw_q0shift"` emulates BerkeleyGW's finite shifted-$\bq_0$ head using `[expert] bgw_metal_q0_vector` (default `"0 0 0.125"`) and disables `mc_average_vcoul_body`.

MPA saves its samples and pole fits under `tmp/mpa/mpa_samples_<label>.h5` and `tmp/mpa/mpa_fit_<label>.h5`, which are write-once unless `mpa_overwrite_completed_artifacts = true`. One-shot runs can reuse a finished fit via `[expert] mpa_fit_reuse_file`. Because elementwise MPA does not write a validated static `W0_qmunu` or `W0_lr` tensor, running BSE from an MPA restart stops with an error. To run BSE downstream, rerun GW with `frequency_dependence = "tangential"` (one-shot scalar or 2c), `"cohsex"`, `"gn_ppm"`, or `"hl_ppm"` and `write_restart_tensors = true`.

## Limits and [expert] keywords {: #keywords }

Input validation stops if `mpa_n_poles` lies outside 1–16, if `mpa_sampling_alpha` is not `1` or `2`, if line heights violate $0 < \varpi_1 < \varpi_2$, if `mpa_metal_origin_shift_ry` is set on an insulator, if any $z^2$ samples coincide, if elementwise MPA is requested on a broken-TRS metal, if `mpa_fit_reuse_file` is used outside one-shot MPA, or if `bgw_q0shift` is requested on a 2D slab or outside MPA. <span id="retired"></span>The former `sigma_w_model` keyword is retired and replaced directly by `[gw] frequency_dependence`.

When running `frequency_dependence = "tangential"` with `head_correction = "full"`, the first seven `mpa_*` sampling keys below remain active to configure the scalar $\bq\to 0$ head fit; setting the remaining three `mpa_*` keys—or any of the ten when `head_correction = "off"`—stops with an unused-key error.

| `[expert]` key | Default | Role |
|---|---|---|
| `mpa_n_poles` | `8` | Poles per matrix element (1–16) |
| `mpa_sampling_alpha` | `1` (insulator) / `2` (metal) | Nested grid exponent $\alpha$ |
| `mpa_sampling_schedule` | `"nested"` | Point continuation above 8 poles (`"nested"` or `"leon"`) |
| `mpa_pole_solver` | `"loewner"` | Pole identification solver (`"loewner"`, `"companion"`, or `"thiele"`) |
| `mpa_varpi_near_ry`, `mpa_varpi_far_ry` | `0.2`, `2.0` | Near and far sampling line heights (Ry) |
| `mpa_metal_origin_shift_ry` | `2e-5` | Metal-only first near-line shift $i\varpi_0$ (Ry) |
| `mpa_pole_batch_size` | `4` | Resident pole batch size during $\Sigma$ (1–8) |
| `mpa_fit_reuse_file` | `""` | Authenticated one-shot MPA fit file to reuse |
| `mpa_overwrite_completed_artifacts` | `false` | Permit overwriting completed MPA HDF5 files |
| `bgw_metal_q0_treatment`, `bgw_metal_q0_vector` | `"exact"`, `"0 0 0.125"` | `"bgw_q0shift"` shifted-$\bq_0$ emulation (3D `mpa` only) |

## References

1. D. A. Leon, C. Cardoso, T. Chiarotti, D. Varsano, E. Molinari, and A. Ferretti, *Phys. Rev. B* **104**, 115157 (2021).
2. D. A. Leon, A. Ferretti, D. Varsano, E. Molinari, and C. Cardoso, *Phys. Rev. B* **107**, 155130 (2023).
