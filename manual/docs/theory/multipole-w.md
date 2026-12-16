---
driver: gw
page: theory
---

# The multipole W model (retired)

Elementwise body MPA was removed in LORRAX 1.0 and superseded by the shared-pole [tangential W model](tangential-w.md) and [contour deformation](contour-deformation.md).
{: .page-summary }

!!! warning "Retired in LORRAX 1.0"
    `frequency_dependence = "mpa"` (legacy `compute_mode = mpa`) and all `mpa_*` deck keys are **removed** and stop at parse time. For full-frequency GW and QSGW runs, use `frequency_dependence = "tangential"` (production) or `"cd"` (pole-free contour-deformation reference).

## Why tangential real-axis poles replaced body MPA {: #model }

Earlier LORRAX versions included an elementwise multipole approximation (MPA; Leon *et al.* [1, 2]) that fitted $n_p$ complex poles independently to every matrix element $W^c_\bq(\mu,\nu;z)$ from $2n_p$ samples along two parallel lines above the real axis:

$$
W^c_{\bq}(\mu,\nu;z) = \sum_{j=1}^{n_p} R_{j\bq}(\mu,\nu)\left[\frac{1}{z - \Omega_{j\bq}(\mu,\nu)} - \frac{1}{z + \Omega_{j\bq}(\mu,\nu)}\right],
\qquad \mathrm{Im}\,\Omega_j \le 0.
$$

In practice, fitting each $(\mu,\nu)$ entry separately had three limitations that the [tangential W model](tangential-w.md) resolves cleanly:

- **QSGW stability:** Elementwise poles were not uniquely identifiable across self-consistent maps, introducing 10–20 meV map-to-map jitter under QSGW. Tangential $W$ enforces real poles, positive semidefinite rank-1 residues $b_{j\bq}(\mu)b^*_{j\bq}(\nu)$, and exact high-frequency moments $M_1, M_3$ across all $(\mu,\nu)$ simultaneously.
- **Metals and broken time-reversal symmetry:** Elementwise MPA did not handle broken-TRS metals, whereas tangential $W$ handles insulators, metals, and magnetic systems uniformly with a shared pole bank per $\bq$.
- **Downstream compatibility:** Body MPA did not persist a validated static $W(0)$ or long-range `W0_lr` bundle for BSE; tangential $W$ writes `tmp/interactions.h5` directly for BSE, `kgrid_fine`, `lorrax exciton-bands`, and `lorrax downfold`.

## Scalar q → 0 head fit and retired keys {: #keywords }

<span id="sigma"></span><span id="bgw-q0"></span><span id="retired"></span>On the tangential route with `head_correction = "full"`, LORRAX still fits the scalar $\bq \to 0$ macroscopic head along two parallel lines above the real axis with exact static pinning ([the q → 0 head](q0-head.md#poles)), using converged internal defaults that require no user tuning.

All former `mpa_*` and shifted-$\bq_0$ deck keys (`mpa_n_poles`, `mpa_sampling_alpha`, `mpa_sampling_schedule`, `mpa_pole_solver`, `mpa_varpi_near_ry`, `mpa_varpi_far_ry`, `mpa_metal_origin_shift_ry`, `mpa_pole_batch_size`, `mpa_fit_reuse_file`, `mpa_overwrite_completed_artifacts`, `bgw_metal_q0_treatment`, `bgw_metal_q0_vector`, and `sigma_w_model`) refuse at parse time and should be deleted from old decks. Use:

```toml
[gw]
calculation          = "g0w0"        # or "qsgw"
frequency_dependence = "tangential"  # or "cd" for pole-free reference
nval                 = 4
ncond                = 4
sigma_omega_range    = [-10.0, 10.0]
broadening           = 0.25
```

## References

1. D. A. Leon, C. Cardoso, T. Chiarotti, D. Varsano, E. Molinari, and A. Ferretti, *Phys. Rev. B* **104**, 115157 (2021).
2. D. A. Leon, A. Ferretti, D. Varsano, E. Molinari, and C. Cardoso, *Phys. Rev. B* **107**, 155130 (2023).
