# Frequency treatments of Σ

`[gw] frequency_dependence` How each LORRAX 1.0 treatment samples $W_\bq(\mu,\nu;z)$, models its frequency dependence, and evaluates $\Sigma^c(\omega)$.
{: .page-summary }

Every GW run in LORRAX shares bare exchange $\Sigma^x$, the analytic $\bq \to 0$ head, and the quasiparticle solver. Setting `[gw] frequency_dependence` in `lorrax.in` selects how the screened interaction $W_\bq(\mu,\nu;z)$ is sampled, modeled, and integrated into $\Sigma^c(\omega)$. Production work relies on `"gn_ppm"` (insulator default) for fast calculations and `"tangential"` for full-frequency real-axis RPA across insulators, metals, broken-TRS magnets, and satellites.

## Comparing the treatments {: #compare }

<span id="compare-table"></span>

| Option | $W_\bq(\mu,\nu;z)$ solves | Model of $W^c_\bq(\mu,\nu;z)$ | Metals | Role |
|---|---|---|---|---|
| `"hf"` | 0 | $W^c_\bq(\mu,\nu;z) = 0$ | Yes | Bare exchange only (very fast) |
| `"cohsex"` | 1 ($z = 0$) | Static $W^c_\bq(\mu,\nu;0)$ | No | Static screening reference |
| `"gn_ppm"` *(default)* | 2 ($0, i\omega_p$) | 1 pole per $(\mu,\nu)$ | No | Production fast insulators |
| `"hl_ppm"` | 2 ($0, \omega_p > \Delta_{\max}$) | 1 pole per $(\mu,\nu)$ | No | High-frequency probe (200 Ry, TRS insulators) |
| `"tangential"` | 18–40 complex + high-freq. moments | $K_\bq \le N_\mu$ shared poles | Yes | Production full-frequency |
| `"cd"` | 100s (imag. GL + knots) | Exact ISDF $W^c_\bq(\mu,\nu;z)$ ($O(N^4)$) | Yes | Pole-free benchmark (`[expert]`) |

**Versus plane-wave BerkeleyGW.** BerkeleyGW [3] defaults to Hybertsen–Louie GPP (`frequency_dependence 1`), driven by $\varepsilon^{-1}(0)$ and the charge-density $f$-sum rule $\rho(\bG - \bG')$. LORRAX defaults to `"gn_ppm"` on insulators: two smooth solves at $0$ and $i\omega_p$ preserve full off-diagonal ISDF matrix structure, require no sum rule, and handle broken time-reversal symmetry. For full-frequency GW, BerkeleyGW evaluates hundreds of real-axis $\varepsilon^{-1}(\bG,\bG';\omega)$ slices or contour deformation (`frequency_dependence 2`); LORRAX's `"tangential"` instead extracts shared real poles from 18–40 complex probes and evaluates $\Sigma^c(\omega)$ directly on the real frequency axis without analytic continuation. Metallic occupations refuse static and plasmon-pole routes ([metals](metals.md#refusals)).

## Shared pole and time-axis framework {: #frame-time }

<span id="frame-poles"></span>In the ISDF basis, the correlation self-energy is the frequency convolution of $G$ with $W^c_\bq(\mu,\nu;\omega') = W_\bq(\mu,\nu;\omega') - V_\bq(\mu,\nu)$:

$$
\Sigma^c_{\bk}(\br_\mu,\br_\nu;\omega) = \frac{i}{2\pi N_k}\sum_{\bq}\int d\omega'\,G_{\bk-\bq}(\br_\mu,\br_\nu;\omega - \omega')\,W^c_{\bq}(\mu,\nu;\omega').
$$

Because $G(z)$ has a representation as a sum of simple poles at the band energies $E_{n,\bk-\bq}$, introducing an analytic pole model for the screened interaction,

$$
W^c_\bq(\mu,\nu;z) = \sum_{p} R_{p\bq}(\mu,\nu)\left[\frac{1}{z - \Omega_{p\bq}} - \frac{1}{z + \Omega_{p\bq}}\right],
$$

allows us to perform the frequency integral analytically, giving an explicit sum over all $(n, p)$ band–pole pairs:

$$
\begin{aligned}
\Sigma^c_{\bk}(\br_\mu,\br_\nu;\omega) = \frac{1}{N_k}\sum_{\bq,n,p} &\psi_{n,\bk-\bq}(\br_\mu)\psi^*_{n,\bk-\bq}(\br_\nu)\,R_{p\bq}(\mu,\nu) \\
&\times\left[\frac{1 - f_{n,\bk-\bq}}{\omega - E_{n,\bk-\bq} - \Omega_{p\bq} + i\eta} + \frac{f_{n,\bk-\bq}}{\omega - E_{n,\bk-\bq} + \Omega_{p\bq} - i\eta}\right].
\end{aligned}
$$

Evaluating that $n \times p$ sum directly for every $\bq$ costs $O(N^4)$. However, the same analytic pole model transforms analytically onto the **real time axis** as a sum of exponentials,

$$
W^c_\bq(\mu,\nu;t) = -i\sum_p R_{p\bq}(\mu,\nu)\,e^{-i\Omega_{p\bq}|t|},
$$

which lets LORRAX evaluate the exact same correlation self-energy as an equal-time product on the time axis (after Fourier-transforming $\bk, \bq \to \bR$)—$\Sigma^c_\bR(\br_\mu,\br_\nu;t) = i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t)$ ($t \gtrless 0$)—decoupling the band and pole sums into $O(N^3)$ products and FFTs via mixed **real-time to real-frequency** and **imaginary-time to real-frequency** transforms ([time–frequency transforms](time-frequency.md#windows)).

The broadening $\eta$ (`[gw] broadening`, default `0.25` eV) enters once inside $\Sigma^c$, never inside $\chi^0$. Keep `[gw] sigma_omega_range` tight around (`nval`, `ncond`) if you override the automatic window, since $(\omega_{\max} - \omega_{\min})/\eta$ sets the real-time node count and $\Sigma^c$ cost ([time–frequency transforms](time-frequency.md#sampling-count)).

## Static treatments: exchange and COHSEX {: #static }

Bare exchange (`"hf"`, very fast) evaluates $\Sigma^x_\bk(\br_\mu,\br_\nu) = \frac{i}{N_k}\sum_\bq G^<_{\bk-\bq}(\br_\mu,\br_\nu;0)\,V_\bq(\mu,\nu)$ plus the analytic head ([q → 0 head](q0-head.md#sigma-x)). Taking $\omega - E \to 0$ yields static COHSEX (`"cohsex"`):

$$
\begin{aligned}
\Sigma^{\mathrm{COHSEX}}_{\bk}(\br_\mu,\br_\nu) = \frac{i}{N_k}\sum_\bq \Big(&G^{<}_{\bk-\bq}(\br_\mu,\br_\nu;0)\,W_{\bq}(\mu,\nu;0) \\
&+ \tfrac{1}{2}\big[G^{>} - G^{<}\big]_{\bk-\bq}(\br_\mu,\br_\nu;0)\,W^c_{\bq}(\mu,\nu;0)\Big),
\end{aligned}
$$

with $W_\bq(\mu,\nu;0)$ from imaginary-time minimax quadrature ([time–frequency transforms](time-frequency.md#response)). Because $G^>(0^+) = -i\sum_n(1 - f_n)\psi_n\psi_n^*$ and $G^<(0^-) = i\sum_n f_n\psi_n\psi_n^*$ give $i[G^> - G^<](0) = \sum_{n=1}^{N_b}\psi_n\psi_n^*$ truncated at `number_bands` rather than invoking $\delta(\br - \br')$, COH requires band convergence.

<figure class="flowchart" markdown>
[![Static self-energies: exchange and COHSEX](../assets/figures/g5.png)](../assets/figures/g5.png)
<figcaption markdown="span"><strong>Fig. G5.</strong> Exchange (1) and static COHSEX (2) as equal-time FFT $\bk$-convolutions, plus $\bq \to 0$ head shifts (3).</figcaption>
</figure>

## Plasmon-pole models {: #ppm }

Both `"gn_ppm"` [2] and `"hl_ppm"` [1] fit one pole pair $\pm\Omega$ per matrix entry $(\bq,\mu,\nu)$ from $W^c_\bq(\mu,\nu;0)$ and $W^c_\bq(\mu,\nu;z_p)$:

$$
\Omega^2 = -z_p^2\,\frac{W^c_\bq(\mu,\nu;z_p)}{W^c_\bq(\mu,\nu;0) - W^c_\bq(\mu,\nu;z_p)}, \qquad R = -\tfrac{1}{2}\Omega\,W^c_\bq(\mu,\nu;0).
$$

`"gn_ppm"` probes $z_p = i\omega_p$ (`[expert] ppm_omega_p = 2.0` Ry) on the irreducible $\bq$ wedge. `"hl_ppm"` probes real $\omega_p > \Delta_{\max}$ (the maximum band-transition energy; default `200` Ry) across the full $\bq$ zone so $\omega_p^2 W^c_\bq(\mu,\nu;\omega_p) \to -\Omega^2 W^c_\bq(\mu,\nu;0)$ reads the band-summed $f$-sum directly, using only the mean electron density $\rho(\mathbf{0}) = N_e/V_{\mathrm{cell}}$ via bulk $\omega_{\mathrm{pl}}^2$ in the 3D head ([q → 0 head](q0-head.md#poles-fit)).

<figure class="flowchart" markdown>
[![Plasmon-pole models: GN and HL](../assets/figures/g7.png)](../assets/figures/g7.png)
<figcaption markdown="span"><strong>Fig. G7.</strong> Elementwise plasmon poles (GN at $i\omega_p$, HL at $\omega_p > \Delta_{\max}$) feeding the time-node $\Sigma^c$ sweep.</figcaption>
</figure>

<span id="ppm-invalid"></span>Invalid entries ($\mathrm{Re}\,\Omega^2 \le 0$) obey `[expert] ppm_invalid_mode`: `"static_limit"` (default, BGW mode 3) adds the $\Omega \to \infty$ COHSEX term, `"zero"` drops them, and `"2ry"` uses `ppm_fallback_omega` (`2.0` Ry). GN-PPM also clamps the extreme 0.2% tails of valid poles.

<span id="ppm-odd"></span>Under broken time-reversal symmetry, $W^c_\bq(\mu,\nu;i\omega_p) = h_p + a_p$ acquires an anti-Hermitian part $a_p$. GN-PPM fits $\Omega, R$ from $h_p$ and splits empty/occupied residues via $R_\pm = R \pm D$, where $D = ia_p(\omega_p^2 + \Omega^2)/(2\omega_p)$. Real-axis $W^c_\bq(\mu,\nu;\omega_p)$ is Hermitian and cannot separate $R_\pm$, so `"hl_ppm"` refuses broken-TRS runs.

## Full-frequency routes and Σᶜ evaluation {: #sigma }

`"tangential"` replaces elementwise fits with $K_\bq \le N_\mu$ shared real poles per irreducible $\bq$ and outer-product residues $b_{p\bq}(\mu)b^*_{p\bq}(\nu)$ ([tangential W model](tangential-w.md#model-form)). All pole routes share one certified time-axis $\Sigma^c$ executor ([time–frequency transforms](time-frequency.md#windows)): expanding each energy denominator to `[expert] sigma_quadrature_eps` ($10^{-4}$) decouples band and pole sums into one FFT $\bk$-convolution per time node, folding straight into on-shell $\Sigma^c_{mn\bk}(E_{m\bk})$, $\Sigma^c_{mn\bk}(E_{n\bk})$, and exact $\partial_\omega\Sigma^c_{nn\bk}|_{E_{n\bk}}$, followed by the analytic head ([q → 0 head](q0-head.md#sigma-c)).

<span id="qp-equations"></span>Combining $\Sigma^{xc}(\omega) = \Sigma^x + \Sigma^c(\omega)$ with the DFT energies and exchange–correlation potential $V^{xc}$ yields the one-shot $G_0W_0$ quasiparticle energies (`eqp0.dat` and `eqp1.dat`):

$$
\begin{aligned}
E^{(0)}_{n\bk} &= E^{\mathrm{DFT}}_{n\bk} + \langle n\bk|\Sigma^{xc}(E^{\mathrm{DFT}}_{n\bk}) - V^{xc}|n\bk\rangle, \\
Z_{n\bk} &= \Big[1 - \partial_\omega\mathrm{Re}\,\Sigma^c_{nn\bk}\big|_{E^{\mathrm{DFT}}_{n\bk}}\Big]^{-1}, \\
E^{(1)}_{n\bk} &= E^{\mathrm{DFT}}_{n\bk} + Z_{n\bk}\big(E^{(0)}_{n\bk} - E^{\mathrm{DFT}}_{n\bk}\big).
\end{aligned}
$$

On every dynamic pole route (`"tangential"`, `"gn_ppm"`, `"hl_ppm"`), [band extrapolation](band-extrapolation.md) is enabled by default (`band_extrapolation = true`). In a single $\Sigma^c$ pass, LORRAX accumulates three band cutoffs (70%, 85%, and 100% of `number_bands_sigma`) and fits a pooled $E^{-3}$ spectral tail to extrapolate omitted virtual bands to the complete plane-wave basis limit.

For pole-free validation, `"cd"` (tuned in `[expert]`) streams exact ISDF RPA $W^c_\bq(\mu,\nu;z)$ along imaginary Gauss–Legendre nodes and a real-axis Hermite knot line, requiring `head_correction = "off"` and `band_extrapolation = false` ([contour deformation](contour-deformation.md)). Because its explicit real-axis residue sum scales as $O(N^4)$, `"cd"` is reserved for small benchmarks—whereas `"tangential"` controls every approximation error systematically (~5 meV default) while keeping production full-frequency calculations $O(N^3)$.

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965); M. S. Hybertsen and S. G. Louie, *Phys. Rev. B* **34**, 5390 (1986).
2. R. W. Godby and R. J. Needs, *Phys. Rev. Lett.* **62**, 1169 (1989); H. N. Rojas *et al.*, *Phys. Rev. Lett.* **74**, 1827 (1995).
3. J. Deslippe *et al.*, *Comput. Phys. Commun.* **183**, 1269 (2012).
