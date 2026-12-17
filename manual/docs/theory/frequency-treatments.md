# Frequency treatments of Σ

`[gw] frequency_dependence` How each LORRAX 1.0 treatment samples $W_\bq(\mu,\nu;z)$, models its frequency dependence, and evaluates $\Sigma^c(\omega)$.
{: .page-summary }

Every GW run in LORRAX shares bare exchange $\Sigma^x$, the analytic $\bq \to 0$ head, and the quasiparticle solver. Setting `[gw] frequency_dependence` in `lorrax.in` selects how the screened interaction $W_\bq(\mu,\nu;z)$ is sampled, modeled, and integrated into $\Sigma^c(\omega)$. Production work uses `"gn_ppm"` (insulator default, fast native ISDF for $G_0W_0$ and QSGW), `"hl_ppm"` (**BerkeleyGW's default**, one-shot $G_0W_0$ on 3D bulk insulators via the plane-wave $\bG$-space $f$-sum rule), or `"tangential"` (full-frequency real-axis RPA across insulators, metals, broken-TRS magnets, and QSGW).

## Comparing the treatments {: #compare }

<span id="compare-table"></span>

| Option | $W_\bq(\mu,\nu;z)$ solves | Model of $W^c_\bq(\mu,\nu;z)$ | Metals | Role |
|---|---|---|---|---|
| `"hf"` | 0 | $W^c_\bq(\mu,\nu;z) = 0$ | Yes | Bare exchange only (very fast) |
| `"cohsex"` | 1 ($z = 0$) | Static $W^c_\bq(\mu,\nu;0)$ | No | Static screening reference |
| `"gn_ppm"` *(default)* | 2 ($0, i\omega_p$) | 1 pole per $(\mu,\nu)$ | No | Fast insulators (2D/3D, broken TRS, QSGW) |
| `"hl_ppm"` | 1 ($z = 0$) + $\bG$-space $f$-sum | $K = 24$ shared poles + $W^{\mathrm{st}}$ | No | One-shot 3D $G_0W_0$ (BerkeleyGW default) |
| `"tangential"` | 18–40 complex + high-freq. moments | $K_\bq \le N_\mu$ shared poles | Yes | Production full-frequency (insulators, metals, QSGW) |
| `"cd"` | 100s (imag. GL + knots) | Exact ISDF $W^c_\bq(\mu,\nu;z)$ ($O(N^4)$) | Yes | Pole-free benchmark (`[expert]`) |

**Versus plane-wave BerkeleyGW.** BerkeleyGW [3] defaults to the Hybertsen–Louie generalized plasmon-pole model (`frequency_dependence 1`), driven by static $\varepsilon^{-1}(\bq, 0)$ and the plane-wave charge-density $f$-sum rule $\rho(\bG - \bG')$. LORRAX provides that exact model at the top level via `"hl_ppm"` for **one-shot $G_0W_0$ on 3D bulk insulators** ([Hybertsen–Louie PPM](#hl-ppm)), while defaulting to native-ISDF `"gn_ppm"` on insulators because two smooth solves at $0$ and $i\omega_p$ stay entirely in ISDF and extend directly to 2D slabs, broken time-reversal symmetry, and QSGW. For full-frequency GW, BerkeleyGW evaluates hundreds of real-axis $\varepsilon^{-1}(\bG,\bG';\omega)$ slices or contour deformation (`frequency_dependence 2`); LORRAX's `"tangential"` instead extracts shared real poles from 18–40 complex probes and evaluates $\Sigma^c(\omega)$ directly on the real frequency axis without analytic continuation. Metallic occupations refuse static and plasmon-pole routes ([metals](metals.md#refusals)).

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

### Godby–Needs plasmon-pole model (`"gn_ppm"`) {: #gn-ppm }

`"gn_ppm"` [2] (LORRAX's insulator default) stays entirely in the ISDF basis, fitting one pole pair $\pm\Omega$ per matrix entry $(\bq,\mu,\nu)$ from static $W^c_\bq(\mu,\nu;0)$ and one imaginary-frequency probe at $z_p = i\omega_p$ (`[expert] ppm_omega_p = 2.0` Ry) on the irreducible $\bq$ wedge:

$$
\Omega^2 = \omega_p^2\,\frac{W^c_\bq(\mu,\nu;i\omega_p)}{W^c_\bq(\mu,\nu;0) - W^c_\bq(\mu,\nu;i\omega_p)}, \qquad R = -\tfrac{1}{2}\Omega\,W^c_\bq(\mu,\nu;0).
$$

<span id="ppm-invalid"></span>Invalid entries ($\mathrm{Re}\,\Omega^2 \le 0$) obey `[expert] ppm_invalid_mode`: `"static_limit"` (default, BGW mode 3) adds the $\Omega \to \infty$ COHSEX term, `"zero"` drops them, and `"2ry"` uses `ppm_fallback_omega` (`2.0` Ry). GN-PPM also clamps the extreme 0.2% tails of valid poles.

<span id="ppm-odd"></span>Under broken time-reversal symmetry, $W^c_\bq(\mu,\nu;i\omega_p) = h_p + a_p$ acquires an anti-Hermitian part $a_p$. GN-PPM fits $\Omega, R$ from $h_p$ and splits empty/occupied residues via $R_\pm = R \pm D$, where $D = ia_p(\omega_p^2 + \Omega^2)/(2\omega_p)$. Because `"gn_ppm"` never leaves ISDF and needs no bulk-density $f$-sum rule, it supports 3D bulk, 2D slabs, broken-TRS magnets, and self-consistent QSGW.

### Hybertsen–Louie plasmon-pole model (`"hl_ppm"`) {: #hl-ppm }

`"hl_ppm"` [1, 4] implements **BerkeleyGW's default** generalized plasmon-pole model (`frequency_dependence 1` [3]) as a top-level **one-shot $G_0W_0$ option for 3D bulk insulators** (`coulomb_truncation = "none"`). Unlike `"gn_ppm"`, it needs only the static screening solve $W_\bq(0)$ together with the symmetrized valence charge density $\rho(\bG)$.

From static ISDF $(V_\bq, W_\bq(0))$, LORRAX forms $\chi^\mu_\bq = V_\bq^+\big(W_\bq(0) - V_\bq\big)V_\bq^+$ and reconstructs the plane-wave static inverse dielectric matrix $\varepsilon^{-1}_{\bG\bG'}(\bq, 0) - \delta_{\bG\bG'} = [v(\bq+\bG)/V_{\mathrm{cell}}]\sum_{\mu,\nu}\zeta_{\bq\mu}(\bG)\,\chi^\mu_\bq(\mu,\nu)\,\zeta^*_{\bq\nu}(\bG')$. In Rydberg units ($v(\bq+\bG) = 8\pi/|\bq+\bG|^2$), the plane-wave $f$-sum-rule effective plasma frequency matrix is

$$
\Omega_{\bG\bG'}^2(\bq) = \omega_p^2\,\frac{(\bq+\bG)\cdot(\bq+\bG')}{|\bq+\bG|^2}\,\frac{\rho(\bG-\bG')}{\rho(\mathbf{0})},
\qquad
\omega_p^2 = \frac{16\pi N_e}{V_{\mathrm{cell}}},
$$

where $\omega_p^2$ is the bulk valence plasma frequency squared in $\mathrm{Ry}^2$ ($4\pi N_e / V_{\mathrm{cell}}$ in $\mathrm{Ha}^2$). Pairing $\Omega_{\bG\bG'}^2(\bq)$ with static $\varepsilon^{-1}_{\bG\bG'}(\bq, 0)$ yields the Zhang–Hybertsen–Louie complex generalized plasmon-pole mode frequency [1, 4]:

$$
\begin{aligned}
\lambda_{\bG\bG'}(\bq) &= \frac{\Omega_{\bG\bG'}^2(\bq)}{\delta_{\bG\bG'} - \varepsilon^{-1}_{\bG\bG'}(\bq, 0)}, \\
\tilde\omega_{\bG\bG'}^2(\bq) &= \frac{|\lambda_{\bG\bG'}(\bq)|}{\cos\phi_{\bG\bG'}(\bq)}
\qquad\Big(\cos\phi_{\bG\bG'} = \frac{\mathrm{Re}\,\lambda_{\bG\bG'}}{|\lambda_{\bG\bG'}|} > 10^{-4}\Big),
\end{aligned}
$$

which reduces to $\tilde\omega_{\bG\bG'}^2(\bq) = \Omega_{\bG\bG'}^2(\bq)/\big[\delta_{\bG\bG'} - \varepsilon^{-1}_{\bG\bG'}(\bq, 0)\big]$ whenever $\lambda_{\bG\bG'}$ is real and positive (e.g., centrosymmetric crystals). Each valid mode contributes $W^c_{\bG\bG'}(\bq, z) = W^c_{\bG\bG'}(\bq, 0)\,[-\tilde\omega_{\bG\bG'}^2(\bq)]/[z^2 - \tilde\omega_{\bG\bG'}^2(\bq)]$ with $W^c_{\bG\bG'}(\bq, 0) = [\varepsilon^{-1}_{\bG\bG'}(\bq, 0) - \delta_{\bG\bG'}]\,v(\bq+\bG')$, while invalid/unphysical modes ($\cos\phi_{\bG\bG'} \le 10^{-4}$) follow `[expert] ppm_invalid_mode` (default `"static_limit"`, keeping them in the exact static remainder $W^{\mathrm{st}}_\bq$, matching BerkeleyGW's `invalid_gpp_mode 3`). The 3D $\bq \to 0$ head uses the matching bulk-plasmon relation $\Omega_h^2 = \omega_p^2/[1 - \bar W_{00}(0)/\bar v_{00}]$ ([q → 0 head](q0-head.md#poles-fit)).

Each valid $(\bG, \bG')$ mode is interpolated with non-negative rational weights $c_j(\tilde\omega_{\bG\bG'})$ onto $K = 24$ shared real poles $\Omega_1 < \dots < \Omega_K$ (geometrically spaced around $\omega_p$) and contracted directly back into the ISDF basis alongside the static remainder $W^{\mathrm{st}}_\bq$:

$$
\begin{aligned}
R_{j\bq}(\mu,\nu) &= -\frac{\Omega_j}{2\,V_{\mathrm{cell}}}\sum_{\bG,\bG'} \zeta^*_{\bq\mu}(\bG)\,c_j\!\big(\tilde\omega_{\bG\bG'}(\bq)\big)\,W^c_{\bG\bG'}(\bq, 0)\,\zeta_{\bq\nu}(\bG'), \\
W^{\mathrm{st}}_\bq(\mu,\nu) &= \frac{1}{V_{\mathrm{cell}}}\sum_{\bG,\bG'} \zeta^*_{\bq\mu}(\bG)\,c_{\mathrm{st}}(\bG,\bG';\bq)\,W^c_{\bG\bG'}(\bq, 0)\,\zeta_{\bq\nu}(\bG'),
\end{aligned}
$$

where $c_{\mathrm{st}}$ collects invalid modes and high-frequency tails above $\Omega_K$. The resulting shared-pole model feeds the same certified $O(N^3)$ real-axis $\Sigma^c$ integrator as `"tangential"`.

**Why $\bG$-space is required — and why `"hl_ppm"` is one-shot $G_0W_0$ only.** Because the elementwise HL-GPP mode relation and validity mask are nonlinear in $(\bG, \bG')$, evaluating the $f$-sum rule directly in the ISDF basis introduces ~15–45 meV basis-dependent error. LORRAX therefore reconstructs $\varepsilon^{-1}_{\bG\bG'}(\bq, 0)$ on bounded $\bG$-tiles (streaming one irreducible $\bq$ at a time in $O(N_q^0)$ memory from live $\zeta_{\bq\mu}(\bG)$, with no `tmp/zeta.h5` file required), evaluates the exact $\bG$-space HL-GPP weights, and projects them onto $K = 24$ shared real poles plus $W^{\mathrm{st}}_\bq$ in ISDF—matching BerkeleyGW `frequency_dependence 1` $\Sigma^c$ within ~4–10 meV. Because that plane-wave $\bG$-space step would have to be repeated at every self-consistent iteration, LORRAX implements `"hl_ppm"` strictly as a **one-shot $G_0W_0$ option** (refusing QSGW with `hl_ppm_one_shot_only`) and recommends `"gn_ppm"` or `"tangential"` for QSGW—as well as for 2D slabs, where the bulk $\omega_p^2 \propto 1/L_z$ head is vacuum-dependent (refused by `hl_head_3d_only`).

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
4. S. B. Zhang, D. Tománek, M. L. Cohen, S. G. Louie, and M. S. Hybertsen, *Phys. Rev. B* **40**, 3162 (1989).
