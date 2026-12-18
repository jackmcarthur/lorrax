# Frequency treatments of Σ

`[gw] frequency_dependence` How LORRAX models the frequency dependence of $W^c_\bq(\mu,\nu;z)$ and integrates $\Sigma^c(\omega)$.
{: .page-summary }

Every GW run in LORRAX shares the same bare exchange $\Sigma^x$, analytic $\bq \to 0$ head, and quasiparticle solver. Setting `[gw] frequency_dependence` chooses how the correlation part of the screened interaction, $W^c = W - V$, is modeled in frequency and integrated into $\Sigma^c(\omega)$.

<span id="compare"></span><span id="compare-table"></span>

| Option | $W$ solves | Model of $W^c_\bq(\mu,\nu;z)$ | Metals | Typical use |
|---|---|---|---|---|
| `"gn_ppm"` *(default)* | 2 ($0, i\omega_p$) | $\dfrac{2\Omega_{\mu\nu}\,R(\mu,\nu)}{z^2 - \Omega_{\mu\nu}^2}$ | No | Fast insulator GW and QSGW |
| `"hl_ppm"` | 1 ($z = 0$) + $f$-sum | $\sum_{p=1}^{24}\dfrac{2\Omega_p\,R_p(\mu,\nu)}{z^2 - \Omega_p^2} + W^{\mathrm{st}}$ | No | BerkeleyGW-compatible 2D/3D $G_0W_0$ |
| `"tangential"` | 18–40 complex + moments | $\sum_{p=1}^{K_\bq}\dfrac{2\Omega_p\,b_p(\mu)b_p^*(\nu)}{z^2 - \Omega_p^2}$ ($K_\bq \le N_\mu$) | Yes | Production full-frequency GW and QSGW |
| `"hf"` | 0 | $0$ | Yes | Bare exchange only |
| `"cohsex"` | 1 ($z = 0$) | $W^c_\bq(\mu,\nu;0)$ | No | Static screening reference |
| `"cd"` | 100s | Exact ISDF $W^c_\bq(\mu,\nu;z)$ ($O(N^4)$) | Yes | Pole-free benchmark (`[expert]`) |

!!! note "Versus BerkeleyGW"
    - **Plasmon-pole default:** BerkeleyGW defaults to Hybertsen–Louie GPP (`frequency_dependence 1`). LORRAX provides that exact $\bG$-space model via `"hl_ppm"` for one-shot 2D and 3D $G_0W_0$, and defaults to Godby–Needs (`"gn_ppm"`) on insulators so QSGW also works out of the box.
    - **Full frequency:** Instead of real-axis grids or $O(N^4)$ contour deformation (`frequency_dependence 2`), LORRAX uses `"tangential"`—sampling $W^c$ at 18–40 complex frequencies and integrating directly on the real axis at $O(N^3)$ scaling.
    - **Metals:** Static and plasmon-pole routes refuse metallic occupations; use `"tangential"` ([metals](metals.md#refusals)).

## From pole models of Wᶜ to Σᶜ(ω) {: #frame-time }

<span id="frame-poles"></span>In the ISDF basis, the correlation self-energy is the frequency convolution of $G$ and $W^c$:

$$
\Sigma^c_{\bk}(\br_\mu,\br_\nu;\omega) = \frac{i}{2\pi N_k}\sum_{\bq}\int d\omega'\,G_{\bk-\bq}(\br_\mu,\br_\nu;\omega - \omega')\,W^c_{\bq}(\mu,\nu;\omega').
$$

Writing $W^c$ as a sum of causal poles (shown above in its time-reversal-symmetric $z^2$ form),

$$
W^c_\bq(\mu,\nu;z) = \sum_{p} R_{p\bq}(\mu,\nu)\left[\frac{1}{z - \Omega_{p\bq}} - \frac{1}{z + \Omega_{p\bq}}\right] = \sum_{p} \frac{2\Omega_{p\bq}\,R_{p\bq}(\mu,\nu)}{z^2 - \Omega_{p\bq}^2},
$$

lets us evaluate the $\omega'$ integral analytically:

$$
\begin{aligned}
\Sigma^c_{\bk}(\br_\mu,\br_\nu;\omega) = \frac{1}{N_k}\sum_{\bq,n,p} &\psi_{n,\bk-\bq}(\br_\mu)\psi^*_{n,\bk-\bq}(\br_\nu)\,R_{p\bq}(\mu,\nu) \\
&\times\left[\frac{1 - f_{n,\bk-\bq}}{\omega - E_{n,\bk-\bq} - \Omega_{p\bq} + i\eta} + \frac{f_{n,\bk-\bq}}{\omega - E_{n,\bk-\bq} + \Omega_{p\bq} - i\eta}\right].
\end{aligned}
$$

Rather than summing over $(n, p)$ pairs directly ($O(N^4)$), LORRAX uses the closed time-domain form of the same pole expansion:

$$
W^c_\bq(\mu,\nu;t) = -i\sum_p R_{p\bq}(\mu,\nu)\,e^{-i\Omega_{p\bq}|t|}.
$$

Transforming $\bk, \bq \to \bR$ turns the convolution into the equal-time product $\Sigma^c_\bR(t) = i\,G^{\gtrless}_\bR(t)\,W^c_\bR(t)$ ($t \gtrless 0$), evaluated at $O(N^3)$ cost on the real frequency axis with broadening $\eta$ (`[gw] broadening`, default `0.25` eV; [time–frequency transforms](time-frequency.md#windows)).

## Static treatments: exchange and COHSEX {: #static }

Bare exchange (`"hf"`) evaluates the equal-time product

$$
\Sigma^x_\bk(\br_\mu,\br_\nu) = \frac{i}{N_k}\sum_\bq G^<_{\bk-\bq}(\br_\mu,\br_\nu;0)\,V_\bq(\mu,\nu),
$$

plus the analytic $\bq \to 0$ head ([q → 0 head](q0-head.md#sigma-x)). Taking the static limit $\omega - E \to 0$ gives COHSEX (`"cohsex"`):

$$
\Sigma^{\mathrm{COHSEX}}_{\bk}(\br_\mu,\br_\nu) = \frac{i}{N_k}\sum_\bq \Big(G^{<}_{\bk-\bq}(\br_\mu,\br_\nu;0)\,W_{\bq}(\mu,\nu;0) + \tfrac{1}{2}\big[G^{>} - G^{<}\big]_{\bk-\bq}(\br_\mu,\br_\nu;0)\,W^c_{\bq}(\mu,\nu;0)\Big).
$$

Because $i[G^> - G^<](0) = \sum_{n=1}^{N_b} \psi_n\psi_n^*$ is truncated at `number_bands` rather than using $\delta(\br - \br')$, the Coulomb-hole term converges with `number_bands`.

<figure class="flowchart" markdown>
[![Static self-energies: exchange and COHSEX](../assets/figures/g5.png)](../assets/figures/g5.png)
<figcaption markdown="span"><strong>Fig. G5.</strong> Exchange (1) and static COHSEX (2) as equal-time FFT $\bk$-convolutions, plus $\bq \to 0$ head shifts (3).</figcaption>
</figure>

## Plasmon-pole models {: #ppm }

### Godby–Needs (`"gn_ppm"`) {: #gn-ppm }

`"gn_ppm"` [2] fits one pole pair $\pm\Omega$ per ISDF matrix element from static screening $W^c(0)$ and a single imaginary-frequency solve at $z_p = i\omega_p$ (`[expert] ppm_omega_p = 2.0` Ry):

$$
\Omega^2 = \omega_p^2\,\frac{W^c_\bq(\mu,\nu;i\omega_p)}{W^c_\bq(\mu,\nu;0) - W^c_\bq(\mu,\nu;i\omega_p)}, \qquad R = -\tfrac{1}{2}\Omega\,W^c_\bq(\mu,\nu;0).
$$

<span id="ppm-invalid"></span><span id="ppm-odd"></span>Entries with $\mathrm{Re}\,\Omega^2 \le 0$ fall back to the static COHSEX limit by default (`[expert] ppm_invalid_mode = "static_limit"`). When magnetism breaks time-reversal symmetry, the anti-Hermitian part of $W^c(i\omega_p)$ splits the empty and occupied residues $R_\pm$ cleanly.

### Hybertsen–Louie (`"hl_ppm"`) {: #hl-ppm }

`"hl_ppm"` [1, 4] reproduces BerkeleyGW's generalized plasmon-pole model (`frequency_dependence 1` [3]) for one-shot 2D and 3D $G_0W_0$ on insulators. From static $W_\bq(0)$ and the valence charge density $\rho(\bG)$, LORRAX reconstructs $\varepsilon^{-1}_{\bG\bG'}(\bq, 0)$ on bounded $\bG$-tiles (streaming live $\zeta_{\bq\mu}(\bG)$ in $O(N_q^0)$ memory) and evaluates the plane-wave $f$-sum-rule plasma frequency (in Ry):

$$
\Omega_{\bG\bG'}^2(\bq) = \omega_p^2\,\frac{v(\bq+\bG)}{8\pi}\,(\bq+\bG)\cdot(\bq+\bG')\,\frac{\rho(\bG-\bG')}{\rho(\mathbf{0})},
\qquad
\omega_p^2 = \frac{16\pi N_e}{V_{\mathrm{cell}}},
$$

where $v(\bq+\bG)$ is the bare ($8\pi/|\bq+\bG|^2$ in 3D) or Ismail–Beigi slab-truncated (2D) Coulomb interaction. Combining $\Omega_{\bG\bG'}^2(\bq)$ with static screening gives the generalized plasmon-pole mode frequency [4]:

$$
\lambda_{\bG\bG'}(\bq) = \frac{\Omega_{\bG\bG'}^2(\bq)}{\delta_{\bG\bG'} - \varepsilon^{-1}_{\bG\bG'}(\bq, 0)},
\qquad
\tilde\omega_{\bG\bG'}^2(\bq) = \frac{|\lambda_{\bG\bG'}(\bq)|}{\cos\phi_{\bG\bG'}(\bq)},
$$

where $\cos\phi_{\bG\bG'} = \mathrm{Re}\,\lambda_{\bG\bG'}/|\lambda_{\bG\bG'}|$ (reducing to $\lambda_{\bG\bG'}$ when real and positive; modes with $\cos\phi \le 10^{-4}$ go into the static remainder $W^{\mathrm{st}}$, matching BerkeleyGW `invalid_gpp_mode 3`). Valid modes are interpolated with rational weights $c_j(\tilde\omega_{\bG\bG'})$ onto $K = 24$ shared real poles and contracted back into the ISDF basis (exploiting exact upper-triangle $\bG'\ge\bG$ Hermiticity and batched pole contractions at full wavefunction cutoff, and folding the exact complement $V_{\mathrm{full}}\chi^\mu V_{\mathrm{full}} - V_{\mathrm{core}}\chi^\mu V_{\mathrm{core}}$ above $20\;\mathrm{Ry}$ only on very large supercells with $N_G > 16{,}384$):

$$
\begin{aligned}
R_{j\bq}(\mu,\nu) &= -\frac{\Omega_j}{2\,V_{\mathrm{cell}}}\sum_{\bG,\bG'} \zeta^*_{\bq\mu}(\bG)\,c_j\!\big(\tilde\omega_{\bG\bG'}(\bq)\big)\,W^c_{\bG\bG'}(\bq, 0)\,\zeta_{\bq\nu}(\bG'), \\
W^{\mathrm{st}}_\bq(\mu,\nu) &= \frac{1}{V_{\mathrm{cell}}}\sum_{\bG,\bG'} \zeta^*_{\bq\mu}(\bG)\,c_{\mathrm{st}}(\bG,\bG';\bq)\,W^c_{\bG\bG'}(\bq, 0)\,\zeta_{\bq\nu}(\bG').
\end{aligned}
$$

For the $\bq \to 0$ head, 3D cells use $\Omega_h^2 = \omega_p^2 / [1 - \varepsilon^{-1}_{00}(0)]$, while 2D slabs integrate the truncated 2D $f$-sum dispersion $\tilde\omega^2(\bq) = (\omega_p^2/8\pi)\,[q^2/(-\bq^{\mathsf T} S\bq)]\,[1 - v_{\mathrm{2D}}(\bq)\,\bq^{\mathsf T} S\bq]$ over the exact Wigner–Seitz mini-BZ cubature—reproducing BerkeleyGW's 2D NNS subsampling without vacuum-height drift. Evaluating the $f$-sum rule in $\bG$-space matches BerkeleyGW $\Sigma^c$ within ~4–10 meV (whereas an ISDF-basis approximation introduces 15–45 meV error). `"hl_ppm"` is restricted to one-shot $G_0W_0$ (use `"gn_ppm"` or `"tangential"` for QSGW).

## Full-frequency GW and quasiparticle energies {: #sigma }

`"tangential"` replaces single-pole fits with $K_\bq \le N_\mu$ shared real poles and rank-1 residues $b_{p\bq}(\mu)b^*_{p\bq}(\nu)$ extracted from 18–40 complex probes ([tangential W model](tangential-w.md#model-form)). All pole routes feed the same $O(N^3)$ real-axis time integrator to obtain $\Sigma^c_{mn\bk}(E_{m\bk})$, $\Sigma^c_{mn\bk}(E_{n\bk})$, and $\partial_\omega \Sigma^c_{nn\bk}|_{E_{n\bk}}$.

<span id="qp-equations"></span>Combining $\Sigma^{xc}(\omega) = \Sigma^x + \Sigma^c(\omega)$ with the DFT energies and potential yields the one-shot $G_0W_0$ quasiparticle energies (`eqp0.dat` and `eqp1.dat`):

$$
\begin{aligned}
E^{(0)}_{n\bk} &= E^{\mathrm{DFT}}_{n\bk} + \langle n\bk|\Sigma^{xc}(E^{\mathrm{DFT}}_{n\bk}) - V^{xc}|n\bk\rangle, \\
Z_{n\bk} &= \Big[1 - \partial_\omega\mathrm{Re}\,\Sigma^c_{nn\bk}\big|_{E^{\mathrm{DFT}}_{n\bk}}\Big]^{-1}, \\
E^{(1)}_{n\bk} &= E^{\mathrm{DFT}}_{n\bk} + Z_{n\bk}\big(E^{(0)}_{n\bk} - E^{\mathrm{DFT}}_{n\bk}\big).
\end{aligned}
$$

By default, every dynamic route enables [band extrapolation](band-extrapolation.md) (`band_extrapolation = true`), fitting three partial band cutoffs in one pass to extrapolate the empty-band tail to the complete plane-wave limit. For small pole-free benchmarks, `"cd"` evaluates exact ISDF contour deformation at $O(N^4)$ cost ([contour deformation](contour-deformation.md)).

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965); M. S. Hybertsen and S. G. Louie, *Phys. Rev. B* **34**, 5390 (1986).
2. R. W. Godby and R. J. Needs, *Phys. Rev. Lett.* **62**, 1169 (1989); H. N. Rojas *et al.*, *Phys. Rev. Lett.* **74**, 1827 (1995).
3. J. Deslippe *et al.*, *Comput. Phys. Commun.* **183**, 1269 (2012).
4. S. B. Zhang, D. Tománek, M. L. Cohen, S. G. Louie, and M. S. Hybertsen, *Phys. Rev. B* **40**, 3162 (1989).
