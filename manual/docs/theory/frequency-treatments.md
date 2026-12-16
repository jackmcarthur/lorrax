# Frequency treatments of Σ

`[gw] frequency_dependence` How each GW frequency treatment samples $W$, models $W^c(\omega)$, and evaluates the correlation self-energy $\Sigma^c$.
{: .page-summary }

Two treatments serve production runs in LORRAX: the tangential model, which is the preferred full-frequency treatment for insulators, metals, and systems with broken time-reversal symmetry, and the Godby–Needs plasmon-pole model for fast insulating calculations. The other options—exchange only, static COHSEX, Hybertsen–Louie generalized plasmon pole, and contour deformation—are references for debugging and cross-code validation (elementwise body MPA was retired in LORRAX 1.0 in favor of the tangential model and contour deformation). Every treatment shares Fock exchange $\Sigma^x$, the analytic $\bq\to 0$ head, and the quasiparticle solver. A treatment fixes three things only: where $W$ is sampled, the model of $W^c(\omega)$ built from those samples, and how $\Sigma^c$ is evaluated from the model.

## The common time and pole framework {: #frame-time }

In real time, the correlation self-energy is a $\bk$-grid convolution of the time-ordered Green's function with the correlation part of the screened interaction, $W^c = W - V$:

$$
\Sigma^c_{\bk}(\br_\mu,\br_\nu;t) = \frac{i}{N_k}\sum_{\bq} G^{\gtrless}_{\bk-\bq}(\br_\mu,\br_\nu;t)\,W^c_{\bq}(\mu,\nu;t), \qquad t \gtrless 0.
$$

Here $G^{>}_{\bk}(\br_\mu,\br_\nu;t) = -i\sum_n(1-f_{n\bk})\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t}$ and $G^{<}_{\bk}(\br_\mu,\br_\nu;t) = +i\sum_n f_{n\bk}\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t}$ are evaluated at the ISDF points $\br_\mu$, while $W^c_\bq(\mu,\nu;t)$ is expanded in the $\zeta$ basis.

<span id="frame-poles"></span>Every pole-based treatment writes $W^c$ as a sum of resonant and antiresonant poles, $W^c_\bq(\mu,\nu;z) = \sum_j R_{j\bq}(\mu,\nu)\big[(z-\Omega_{j\bq})^{-1} - (z+\Omega_{j\bq})^{-1}\big]$. Integrating over frequency then closes analytically into

$$
\Sigma^c_{\bk}(\br_\mu,\br_\nu;\omega) = \frac{1}{N_k}\sum_{\bq,n,j} \psi_{n\bk-\bq}(\br_\mu)\psi^*_{n\bk-\bq}(\br_\nu)\,R_{j\bq}(\mu,\nu)\left[\frac{1 - f_{n\bk-\bq}}{\omega - E_{n\bk-\bq} - \Omega_{j\bq} + i\eta} + \frac{f_{n\bk-\bq}}{\omega - E_{n\bk-\bq} + \Omega_{j\bq} - i\eta}\right].
$$

The real-axis broadening $\eta$ (`[gw] broadening`, default 0.25 eV) is applied once, inside $\Sigma$. Treatments differ in their pole structure: plasmon-pole models fit one pole per matrix element $(\bq,\mu,\nu)$, whereas the tangential model constructs one set of real poles shared by all elements at a given $\bq$, with rank-1 residues $R_{j\bq}(\mu,\nu) = b_{j\bq}(\mu)b^*_{j\bq}(\nu)$ ([normalization of $b$](tangential-w.md#model-form)). LORRAX never sums this double series explicitly; instead, it evaluates it with certified complex-time quadrature.

Choose a treatment with `[gw] frequency_dependence` in `lorrax.in` (defaults to `"gn_ppm"` on insulators; set `"tangential"` explicitly for full-frequency GW, metals, or QSGW; [GW keywords](../drivers/gw/keywords.md#frequency_dependence); legacy INI names are listed under [retired keywords](../drivers/gw/keywords.md#retired)). Every dynamic run also sets the frontier valence and conduction subset (`nval`, `ncond`), the evaluation window `sigma_omega_range` in eV relative to $E_F$ or the VBM, and `broadening`:

```toml
[gw]
calculation          = "g0w0"        # or "qsgw"
frequency_dependence = "tangential"  # "gn_ppm" | "hl_ppm" | "cd" | "cohsex" | "hf"
nval                 = 4
ncond                = 4
sigma_omega_range    = [-10.0, 10.0]
broadening           = 0.25
```

Keep `sigma_omega_range` tight around the states you actually need. The ratio $(\omega_{\max} - \omega_{\min})/\eta$ sets the minimax real-time node count on near-resonance windows and directly controls $\Sigma$ runtime ([time–frequency transforms](time-frequency.md#sampling-count)). When `WFN.h5` has fractional metallic occupations, static COHSEX and both plasmon-pole models do not apply and stop with an error; use `"tangential"` instead ([metals](metals.md#refusals)).

## Comparing the treatments {: #compare }

<span id="compare-table"></span>In the table below, one "W solve" means one $\chi^0(z)$ evaluation and one Dyson solve $W = [1 - V\chi^0(z)]^{-1}V$ across the irreducible $\bq$ wedge.

| Treatment | `frequency_dependence` | Where $W$ is sampled | Model for $W^c(\omega)$ | W solves | Metals | Status |
|---|---|---|---|---|---|---|
| Exchange only | `"hf"` | — | $W^c = 0$ | 0 | supported | <span class="status supported">Supported</span> |
| COHSEX | `"cohsex"` | $z = 0$ | static ($t = 0$) | 1 | unsupported | <span class="status supported">Supported</span> |
| GN-PPM *(default on insulators)* | `"gn_ppm"` | $0$, $i\omega_p$ | 1 real pole per element | 2 | unsupported | <span class="status supported">Supported</span> |
| HL-GPP | `"hl_ppm"` | $0$, real $\omega_p > \Delta_{\max}$ | 1 real pole per element | 2 | unsupported | <span class="status in-progress">In progress</span> |
| Tangential | `"tangential"` | 18–40 complex supports + $M_1, M_3$ | $K_\bq$ shared real poles | 18–40 | supported | <span class="status production">Production</span> |
| Contour deformation | `"cd"` | imaginary rule + knots $x_j + i\eta$ | none (exact ISDF $W^c(z)$) | hundreds | supported | <span class="status in-progress">In progress</span> |
| Analytic continuation | — | imaginary axis | Padé fit of $\Sigma^c(i\omega)$ | grid | — | <span class="status not-in-lorrax">Not in LORRAX</span> |

Use `"tangential"` for production one-shot and QSGW runs on insulators, metals, and broken-TRS systems, and `"gn_ppm"` for fast plasmon-pole runs on insulators (including magnetic systems with broken TRS). Static `"cohsex"` provides a quick single-solve estimate and `"cd"` serves as a pole-free benchmark; elementwise body MPA was retired in LORRAX 1.0 ([historical note](multipole-w.md)).

=== "Exchange only"
    `frequency_dependence = "hf"` evaluates bare Fock exchange with $\Sigma^c = 0$ on both insulators and metals:

    $$
    \Sigma^x_{\bk}(\br_\mu,\br_\nu) = \frac{i}{N_k}\sum_{\bq} G^{<}_{\bk-\bq}(\br_\mu,\br_\nu;t{=}0)\,V_{\bq}(\mu,\nu).
    $$

=== "COHSEX"
    `frequency_dependence = "cohsex"` solves once for static $W(0)$ and evaluates screened exchange plus a band-truncated Coulomb hole at $t = 0$:

    $$
    \Sigma^{\mathrm{COHSEX}} = i\,G^{<}(t{=}0)\,W(0) + \tfrac{i}{2}\big[G^{>} - G^{<}\big](t{=}0)\,W^c(0).
    $$

=== "GN-PPM"
    `frequency_dependence = "gn_ppm"` solves $W$ at $z = 0$ and $z_p = i\omega_p$ (`[expert] ppm_omega_p = 2.0` Ry) to fit one real pole per matrix element, with an extra odd residue when time reversal is broken:

    $$
    W^c_{\bq}(\mu,\nu;z) = R_{\bq}(\mu,\nu)\left[\frac{1}{z - \Omega_{\bq}(\mu,\nu)} - \frac{1}{z + \Omega_{\bq}(\mu,\nu)}\right], \qquad z_p = i\omega_p.
    $$

=== "HL-GPP"
    `frequency_dependence = "hl_ppm"` solves $W$ at $z = 0$ and a real probe $\omega_p > \Delta_{\max}$ (default 200 Ry) across the full Brillouin zone:

    $$
    \Omega^2 = -\omega_p^2\,\frac{W^c(\omega_p)}{W^c(0) - W^c(\omega_p)}, \qquad \omega_p > \Delta_{\max}.
    $$

=== "Tangential"
    `frequency_dependence = "tangential"` combines 18–40 complex samples at $z_a = \omega_a + ih$ and $iu_a$ with exact moments $M_1, M_3$ into $K_\bq \le N_\mu$ shared real poles per irreducible $\bq$ ([tangential W model](tangential-w.md)):

    $$
    W^c_{\bq}(\mu,\nu;z) = \sum_{j=1}^{K_\bq} b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\left[\frac{1}{z - \Omega_{j\bq}} - \frac{1}{z + \Omega_{j\bq}}\right], \qquad \Omega_{j\bq} > 0.
    $$

=== "CD"
    `frequency_dependence = "cd"` integrates exact ISDF RPA $W^c(z)$ along 96 imaginary Gauss–Legendre nodes and a uniform real-axis Hermite knot line $x_j + i\eta$ in one-shot mode without head correction or band extrapolation ([contour deformation](contour-deformation.md)):

    $$
    \Sigma^c(E) = A(E) + \sum_i I_i(E) - S_A(E) + \sum_j R_j(E).
    $$

=== "AC"
    *Not in LORRAX.* Analytic continuation computes $\Sigma^c(i\omega_k)$ on the imaginary axis and continues it to the real axis with a Padé fit. LORRAX instead models $W^c(z)$ and integrates $\Sigma^c$ directly on the real axis:

    $$
    \Sigma^c(i\omega_k)\ \xrightarrow{\ \text{Padé}\ }\ \Sigma^c(\omega + i\eta).
    $$

## Static treatments: exchange and COHSEX {: #static }

Every GW calculation begins with bare Fock exchange at $t = 0$. Using $G^<(t{=}0) = i\sum_n f_n \psi_n \psi_n^*$, it takes the form

$$
\Sigma^x_{\bk}(\br_\mu,\br_\nu) = \frac{i}{N_k}\sum_{\bq} G^{<}_{\bk-\bq}(\br_\mu,\br_\nu;0)\,V_{\bq}(\mu,\nu) = -\frac{1}{N_k}\sum_{\bq,n} f_{n\bk-\bq}\,\psi_{n\bk-\bq}(\br_\mu)\psi^*_{n\bk-\bq}(\br_\nu)\,V_{\bq}(\mu,\nu).
$$

Adding the analytic $\bq\to 0$ exchange head shifts the band diagonal by $-\bar v_{00}f_{m\bk}\delta_{mn}/(V_{\mathrm{cell}}N_k)$ ([the q → 0 head](q0-head.md#sigma-x)). An exchange-only run (`frequency_dependence = "hf"`) stops here.

Taking the static limit $\omega - E \to 0$ in the pole expression for $\Sigma^c$ gives static COHSEX. Because $W^c(0) = -\sum_j 2R_j/\Omega_j$, the poles sum to $-f W^c(0) + \tfrac{1}{2}W^c(0)$, and combining with $\Sigma^x$ replaces $V$ by $W(0)$ in the occupied term:

$$
\Sigma^{\mathrm{COHSEX}}_{\bk} = \underbrace{i\,G^{<}_{\bk-\bq}(0)\,W_{\bq}(0)}_{\text{SEX}} + \underbrace{\tfrac{i}{2}\big[G^{>} - G^{<}\big]_{\bk-\bq}(0)\,W^c_{\bq}(0)}_{\text{COH}},
\qquad
i\big[G^{>} - G^{<}\big](0) = \sum_{n=1}^{N_b} \psi_n\psi_n^*,
$$

with the sum over $\bq$ and factor $1/N_k$ implied. The static screening $W(0)$ is computed using the Laplace minimax rule for $1/\Delta$ ([time–frequency transforms](time-frequency.md#static)). Notice that the Coulomb hole uses a unit-weight sum truncated to the $N_b$ bands of the $\Sigma$ summation rather than the local completeness relation $\delta(\br-\br')$, so COH must be converged with respect to $N_b$.

<figure class="flowchart" markdown>
[![Static self-energies: exchange and COHSEX](../assets/figures/g5.png)](../assets/figures/g5.png)
<figcaption><strong>Fig. G5.</strong> Bare exchange (1) and static COHSEX (2) evaluated as equal-time $\bk$-convolutions via FFT, followed by band-diagonal $\bq\to 0$ head shifts (3).</figcaption>
</figure>

## Plasmon-pole models {: #ppm }

Both plasmon-pole models—Godby–Needs, or GN-PPM [2], and Hybertsen–Louie, or HL-GPP [1]—fit one pole pair at $\pm\Omega$ for each matrix element $(\bq,\mu,\nu)$ from two screened samples, $W^c(0)$ and $W^c(z_p)$:

$$
\Omega^2 = -z_p^2\,\frac{W^c(z_p)}{W^c(0) - W^c(z_p)}, \qquad
R = -\tfrac{1}{2}\Omega\,W^c(0), \qquad
W^c(z) = R\left[\frac{1}{z - \Omega} - \frac{1}{z + \Omega}\right].
$$

Because the fit is elementwise, $\Omega_\bq(\mu,\nu)$ and $R_\bq(\mu,\nu)$ are independent numbers at each matrix entry, with valid poles defined by positive, finite $\mathrm{Re}\,\Omega^2$ and $\Omega = \sqrt{\mathrm{Re}\,\Omega^2}$; neither plasmon-pole model supports metals.

GN takes $z_p = i\omega_p$ (`[expert] ppm_omega_p = 2.0` Ry by default) on the irreducible $\bq$ wedge, a point where $W^c$ is smooth and real-symmetric, and needs no sum rule. HL instead places a real probe $z_p = \omega_p$ (default 200 Ry) across the full $\bq$ zone above the largest $\chi^0$ transition $\Delta_{\max}$, stopping with an error if the probe lies at or below $\Delta_{\max}$. In the high-frequency limit,

$$
\omega_p^2\,W^c(\omega_p)\ \xrightarrow{\ \omega_p \to \infty\ }\ 2\Omega R = -\Omega^2 W^c(0),
$$

so the HL body reads the $f$-sum coefficient directly from the band-summed response rather than from the charge density $\rho(\bG-\bG')$; the density enters only through the $\bq\to 0$ head ([the q → 0 head](q0-head.md#poles-fit)).

<figure class="flowchart" markdown>
[![Plasmon-pole models: GN and HL](../assets/figures/g7.png)](../assets/figures/g7.png)
<figcaption><strong>Fig. G7.</strong> The two plasmon-pole routes: two screened samples (GN at $i\omega_p$, HL at real $\omega_p > \Delta_{\max}$) feed an elementwise two-point fit; valid poles enter the time-node $\Sigma^c$ sweep and invalid entries take a static limit term.</figcaption>
</figure>

<span id="ppm-invalid"></span>Elements whose fit yields $\mathrm{Re}\,\Omega^2 \le 0$ are handled according to `[expert] ppm_invalid_mode`. The default `"static_limit"` drops the unphysical pole and adds its $\Omega\to\infty$ static COHSEX limit across every frequency:

$$
\Sigma^{\mathrm{inv}}_{\bk} = \frac{i}{2N_k}\sum_{\bq} \big[G^{>} + G^{<}\big]_{\bk-\bq}(t{=}0)\,W^c_{\bq}(0)\big|_{\mathrm{invalid}} = \frac{1}{2N_k}\sum_{\bq,n}(1 - 2f_n)\,\psi_n\psi_n^*\,W^c_{\bq}(0)\big|_{\mathrm{invalid}}.
$$

Alternatively, `"zero"` drops invalid elements outright, and `"2ry"` replaces them with `[expert] ppm_fallback_omega` (2.0 Ry). Under GN-PPM, the lowest and highest 0.2% tails of valid poles are also clamped to `ppm_fallback_omega` with recomputed residues; HL-GPP keeps every fitted pole as is.

<span id="ppm-odd"></span>When time-reversal symmetry is broken, $W^c(i\omega_p) = h_p + a_p$ acquires a magnetization-odd anti-Hermitian part $a_p$. GN-PPM fits $\Omega$ and $R = -\tfrac{1}{2}\Omega W^c(0)$ from the Hermitian part $h_p$ and introduces a Hermitian odd residue $D$:

$$
W^c(z) = \frac{R_+}{z - \Omega} - \frac{R_-}{z + \Omega}, \qquad
R_\pm = R \pm D, \qquad
D = \frac{i\,a_p\,(\omega_p^2 + \Omega^2)}{2\,\omega_p}.
$$

Empty-state branches of $\Sigma^c$ then take $R_+$ while occupied-state branches take $R_-$. Because a real-axis sample $W^c(\omega_p)$ is always Hermitian and cannot separate $R_+$ from $R_-$, `"hl_ppm"` stops with an error whenever measured time-reversal symmetry is broken.

## Tangential W and shared time-node evaluation of Σᶜ {: #sigma }

The preferred full-frequency treatment, `[gw] frequency_dependence = "tangential"`, avoids elementwise fitting altogether. For each irreducible $\bq$, LORRAX samples $W^c$ along a line $z_a = \omega_a + ih$ above the real axis and a log-spaced imaginary ladder $z_a = iu_a$, combines those samples with the exact high-frequency moments $M_1$ and $M_3$ in a Hermitian Loewner pencil, and extracts $K_\bq \le N_\mu$ shared real poles with positive semidefinite residues ([tangential W model](tangential-w.md#model-form)):

$$
W^c_{\bq}(\mu,\nu;z) = \sum_{j=1}^{K_\bq} b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\left[\frac{1}{z - \Omega_{j\bq}} - \frac{1}{z + \Omega_{j\bq}}\right], \qquad \Omega_{j\bq} > 0.
$$

Because real poles, positive residues, and exact moments hold by construction, the model works uniformly across insulators, metals, and broken-TRS magnets with a sample count scaling only as $\ln(1/\varepsilon)$.

GN-PPM, HL-GPP, and the tangential model all feed the same $\Sigma^c$ planner and time-node executor. Each denominator $d = \omega - E \mp \Omega \pm i\eta$ in the pole sum is replaced by a certified complex-time exponential sum $Q(d) = \sum_\ell w_\ell e^{it_\ell d} \approx 1/d$. Over any Cartesian product window of states $S$ and poles $P$, the band and pole sums completely decouple into one $\bk$-convolution per time node:

$$
\Sigma^{c}_{\bk}(\omega) \approx -\frac{1}{N_k}\sum_\ell w_\ell\,e^{\pm i\omega t_\ell}\sum_{\bq} G^{S}_{\bk-\bq}(\pm t_\ell)\,W^{c,P}_{\bq}(\pm t_\ell),
\qquad
W^{c,P}_{\bq}(\pm t) = -i\sum_{j\in P} R_{j\bq}\,e^{-i\Omega_{j\bq}t},
$$

with the upper sign and $G^>$ on empty-state branches and the lower sign and $G^<$ on occupied-state branches. The plasmon-pole routes evaluate their single pole per element directly, while the tangential route synthesizes $W^c_\bq(t_\ell)$ from all $K_\bq$ poles inside each node so every time node is paid only once.

Each causal branch is partitioned into at most four product windows using a state margin $a = f_e\eta$ set by `[expert] sigma_window_edge_factor = 1.5`. Every window's quadrature rule is certified over its denominator box to `[expert] sigma_quadrature_eps`, which defaults to $\varepsilon = 10^{-4}$, and any uncertified box stops cleanly in planning before the sweep starts ([time–frequency transforms](time-frequency.md#windows) and [denominator rules](time-frequency.md#sigma-boxes)):

$$
\text{crossing:}\quad \sup_{\mathrm{box}}\eta_{\min}\,\big|Q(d) - 1/d\big| \le \varepsilon,
\qquad
\text{sign-definite:}\quad \sup_{\mathrm{box}}|d|\,\big|Q(d) - 1/d\big| \le \varepsilon.
$$

As the time nodes accumulate, LORRAX folds them directly into the on-shell matrix elements and exact quadrature derivative required by $G_0W_0$ and QSGW—avoiding an intermediate frequency grid unless `[expert] sigma_omega_grid_debug = true` is set to write a uniform `sigma_omega_step_ev` grid:

$$
\Sigma^{c}_{mn\bk}(E_{m\bk}), \qquad
\Sigma^{c}_{mn\bk}(E_{n\bk}), \qquad
\frac{\partial\Sigma^{c}_{nn\bk}}{\partial\omega}\Big|_{E_{n\bk}}.
$$

Finally, the analytic $\bq\to 0$ correlation head is added in closed form after the sweep ([the q → 0 head](q0-head.md#sigma-c)).

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965); M. S. Hybertsen and S. G. Louie, *Phys. Rev. B* **34**, 5390 (1986).
2. R. W. Godby and R. J. Needs, *Phys. Rev. Lett.* **62**, 1169 (1989); H. N. Rojas, R. W. Godby, and R. J. Needs, *Phys. Rev. Lett.* **74**, 1827 (1995).
3. J. Deslippe, G. Samsonidze, D. A. Strubbe, M. Jain, M. L. Cohen, and S. G. Louie, *Comput. Phys. Commun.* **183**, 1269 (2012).
