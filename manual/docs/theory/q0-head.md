# The q → 0 head

`[gw] head_correction` How LORRAX restores the singular $\bq + \bG = 0$ component of $V$ and $W$ via local fields, mini-BZ cell averaging, and scalar pole models for $\Sigma$ and BSE.
{: .page-summary }

A finite $\bk$ grid never samples $\bq + \bG = 0$, so the $\zeta$-basis tiles $V_\bq(\mu,\nu)$ and $W_\bq(\mu,\nu;z)$ omit that component and LORRAX restores it analytically through the head channel. Using velocity matrix elements from `dipole.h5`, LORRAX evaluates the long-wavelength polarizability tensor with local fields, averages the bare and screened Coulomb kernels over the $\Gamma$ cell of the mini-BZ, and feeds the result analytically into $\Sigma$ and into the $\Gamma$ tiles of the Bethe–Salpeter equation.

<figure class="flowchart" markdown>
[![The q→0 head: local fields, mini-BZ quadrature and the head in Σ](../assets/figures/g10.png)](../assets/figures/g10.png)
<figcaption><strong>Fig. G10.</strong> Stage 1 constructs the $\chi^0$ head from velocity matrix elements and folds in local fields through the wings and headless $\Gamma$ body of $W$. Stage 2 averages the bare and screened kernels over the mini-BZ $\Gamma$ cell, fits a scalar pole model, and delivers closed-form $\Sigma^{\mathrm{head}}_{n\bk}$ to the QP solver and rank-1 $V^{\mathrm{head}}, W^{\mathrm{head}}$ tiles to BSE.</figcaption>
</figure>

## Long-wavelength response and local fields {: #s-tensor }

Writing $00$ for $\bG = \bG' = 0$, the long-wavelength response separates into the head $\chi^0_{00}$, the wings $\chi^0_{0\bG'}$ and $\chi^0_{\bG 0}$, and the body $\chi^0_{\bG\bG'}$ ($\bG, \bG' \neq 0$). The head vanishes as $q^2$ and the Coulomb kernel diverges as $1/q^2$, so their product is finite and depends on the direction of $\bq$:

$$
v(\bq)\,\chi^0_{00}(\bq \to 0, z) = \frac{8\pi}{q^2}\,q_a S_{ab}(z)\,q_b,
\qquad
v(\bq) = \frac{8\pi}{q^2},
$$

in Rydberg atomic units ($\bq$ in bohr⁻¹, $v$ in Ry bohr³). Measured in Ry⁻¹ bohr⁻², the polarizability tensor $S_{ab}(z)$ is summed over the `number_bands_chi` band window from the velocity matrix elements $v^a_{mn\bk} = \langle m\bk|\hat{v}_a|n\bk\rangle$ in `dipole.h5` ([velocity operator](velocity-operator.md)):

$$
S_{ab}(z) = \frac{4}{V_{\mathrm{cell}} N_k\,n_{\mathrm{spin}}n_{\mathrm{spinor}}} \sum_{\bk} \sum_{E_{m\bk} > E_{n\bk}} \frac{(f_{n\bk} - f_{m\bk})\,v^{a*}_{mn\bk}\,v^{b}_{mn\bk}}{\Delta_{mn\bk}\big[(z + i\eta)^2 - \Delta_{mn\bk}^2\big]},
\qquad
\Delta_{mn\bk} = E_{m\bk} - E_{n\bk}.
$$

Only the symmetric part of $S_{ab}$ contributes to $q_a S_{ab} q_b$, so any antisymmetric Hall component in a magnetic crystal is removed before the cell average. Leave `[expert] wcoul0_eta` at its default `0.0` Ry on insulators. On metals, $S_{ab}$ holds only the interband portion of each pair while the intraband Drude and Thomas–Fermi terms enter inside the mini-BZ average ([metals](metals.md#head)).

<span id="schur"></span>Eliminating the body block from the bordered Dyson equation adds local-field effects [1] through the wings $Y^a(\br_\mu;z)$ and $Z^b(\br_\nu;z)$—which have one velocity leg and one pair-density leg—and the headless $\Gamma$ body $W^{\mathrm{body}}_\Gamma(\mu,\nu;z)$:

$$
\chi_{00}(\bq, z) = q_a S^{\mathrm{eff}}_{ab}(z)\,q_b,
\qquad
S^{\mathrm{eff}}_{ab}(z) = S_{ab}(z) + \frac{1}{V_{\mathrm{cell}}}\,Y^a(z)\,W^{\mathrm{body}}_\Gamma(z)\,Z^b(z).
$$

On a metal's static row, $W^{\mathrm{body}}_\Gamma(0)$ is dressed by the static Fermi-surface intraband block $\chi_{FS}$ before this Schur fold ([metals](metals.md#head-tf)).

<span id="sources"></span>The `[gw] head_correction` setting controls how this head is constructed ([GW keywords](../drivers/gw/keywords.md#head_correction)). By default (`"auto"` or `"full"`), RPA runs fold local fields through $S^{\mathrm{eff}}$—and broken-TRS tangential runs, including magnetic metals using static Thomas–Fermi at $z = 0$, fold the signed $\Gamma$ body directly. Under `[gw] screening = "bse_ladder"`, the ladder resolvent supplies an already-dressed $3\times 3$ tensor $\Xi(z)$ with no second wing fold ([ladder vertex corrections](ladder-w.md#head)). Four-component runs with `bispinor_route = "full_tangential"` use the direct four-current head. Setting `head_correction = "off"` sets $\bar{v}_{00} = \bar{W}_{00} = 0$ for brute-force $\bk$-convergence tests, and passing a path `"<dense_dipole.h5>"` runs `"full"` using that dipole file. In QSGW, `sc.head_update` rebuilds $S$ at each iteration from quasiparticle velocities (`"berry"` or `"dft_velocity"`). Every run validates `dipole.h5` provenance against the active velocity operator, wavefunction file, and band window; if they do not match, LORRAX stops and asks you to rerun [dipole](../utilities/dipole.md).

## Mini-BZ cell averages {: #minibz }

<span id="minibz-avg"></span>Because the $\Gamma$ point of a finite $\bk$ grid represents an entire Voronoi cell of the mini-Brillouin zone, LORRAX replaces the missing $\bq = 0$ slot by the bare and screened cell averages (in Ry bohr³):

$$
\bar{v}_{00} = \big\langle v(\bq) \big\rangle_{\mathrm{mBZ}},
\qquad
\bar{W}_{00}(z_s) = \left\langle \frac{v(\bq)}{1 - v(\bq)\,\chi_{00}(\bq, z_s)} \right\rangle_{\mathrm{mBZ}}.
$$

Screening comes before averaging: $\langle v/(1 - v\chi)\rangle \neq \bar{v}/(1 - \bar{v}\langle\chi\rangle)$. On an insulator $\chi_{00}(0) < 0$, so $\bar{W}_{00}(0) < \bar{v}_{00}$.

For 3D bulk crystals (`[system] coulomb_truncation = "none"`), LORRAX integrates both averages over the $\Gamma$ Voronoi cell using scrambled Sobol cubature—10 replicates of $2^{18}$ points shared across all head frequencies:

$$
\bar{W}_{00}(z_s) \approx \frac{1}{N_q}\sum_i \frac{v(\bq_i)}{1 - v(\bq_i)\,q_{i,a} S^{\mathrm{eff}}_{ab}(z_s)\,q_{i,b}}.
$$

Setting `[expert] head_minibz_average = true` adds the analytic Baldereschi–Tosatti sphere to $\bar{v}_{00}$ and widens the Voronoi fold to three shells [1]; any downstream BSE calculation must use the same setting as GW.

For 2D slabs (`[system] coulomb_truncation = "slab"`, truncation length $z_c = L_z/2$ along vacuum), the bare interaction approaches a $1/q$ singularity at small in-plane $\bq$ [3]:

$$
v(\bq) = \frac{8\pi}{q^2}\big(1 - e^{-z_c q}\big) \xrightarrow{\ q \to 0\ } \frac{8\pi z_c}{q}.
$$

The integrand is a $1/q$ cusp, not a pole. LORRAX integrates both averages on the exact Wigner–Seitz polygon of the 2D mini-lattice by dividing it into $\Gamma$-to-edge triangles and applying the Duffy transformation [4], whose Jacobian cancels the $1/q$ cusp exactly, across graded 16-, 24-, and 32-point Gauss–Legendre panels, stopping with an error if the 24-to-32 convergence check fails. The `head_minibz_average = true` option is not supported on slabs.

Projected onto the $\Gamma$ ISDF interpolation vectors, these scalar averages produce rank-1 $\zeta$-basis tiles:

$$
W^{\mathrm{head}}(\mu,\nu;z) = \langle \zeta_{\Gamma\mu}|\,\bar{W}_{00}(z)\,|\zeta_{\Gamma\nu}\rangle = \frac{1}{V_{\mathrm{cell}}}\,\zeta^*_{\Gamma\mu}(\bG{=}0)\,\bar{W}_{00}(z)\,\zeta_{\Gamma\nu}(\bG{=}0),
$$

with $V^{\mathrm{head}}(\mu,\nu)$ given by the same expression using $\bar{v}_{00}$. While the BSE inserts these rank-1 tiles into its $\Gamma$ kernel, $\Sigma$ uses the scalar averages $\bar{v}_{00}$ and $\bar{W}_{00}(z)$ directly.

## The head pole model {: #poles }

<span id="poles-samples"></span><span id="poles-fit"></span>To close the frequency integral of the correlation head analytically inside $\Sigma$, LORRAX samples $\bar{W}^c_{00}(z) = \bar{W}_{00}(z) - \bar{v}_{00}$ on a frequency grid matched to `[gw] frequency_dependence` and fits a scalar complex-pole model:

| Treatment | Head samples $z_s$ | Head model | `whead` stored at |
|---|---|---|---|
| `"cohsex"` | $0$ | static | $0$ |
| `"gn_ppm"` | $0$, $i\omega_p$ | 1 pole, two-point fit | $0$, $i\omega_p$ |
| `"hl_ppm"` | $0$ | 1 pole, $f$-sum rule | $0$, $\omega_p$ |
| `"tangential"` | $2n_p$ double-parallel grid ($0.2, 2.0$ Ry, $n_p = 8$) | $n_p$ complex poles, static sample exact | $0$ |

Because the tangential body has no fixed sample grid of its own, its head uses a $2n_p$-point double-parallel plan along two lines above the real axis (configurable through the head-fit sampling keys in [multipole W](multipole-w.md#keywords)), evaluating the tangential $\Gamma$ body at those points. In every dynamic treatment, the fitted head takes the form

$$
\bar{W}_{00}(z) = \bar{v}_{00} + \sum_j R_j\left[\frac{1}{z - \Omega_j} - \frac{1}{z + \Omega_j}\right],
\qquad \mathrm{Im}\,\Omega_j < 0.
$$

On tangential runs, LORRAX fits $n_p$ poles to the $2n_p$ samples and re-solves the residues with the sample nearest $z = 0$ pinned as an equality constraint, ensuring that the static limit is exact. For HL-GPP, the single pole comes from the $f$-sum rule using the electron count $N_e$ [2]:

$$
\Omega_h^2 = \frac{\omega_{\mathrm{pl}}^2}{1 - \bar{W}_{00}(0)/\bar{v}_{00}},
\qquad
\omega_{\mathrm{pl}}^2 = \frac{16\pi N_e}{V_{\mathrm{cell}}},
\qquad
R_h = -\tfrac{1}{2}\bar{W}^c_{00}(0)\,\Omega_h.
$$

Setting `[expert] ppm_head_omega_h_ry` overrides $\Omega_h$ on either plasmon-pole route while keeping the computed $\bar{W}^c_{00}(0)$ to set $R_h$.

## Adding the head to Σ and the BSE {: #sigma }

The $\bG = 0$ pair density $\langle m\bk|e^{i\bq\cdot\br}|n\bk\rangle$ tends to $\delta_{mn}$ as $\bq \to 0$, so the missing slot couples only the band diagonal. $\Sigma$ uses this exact $\delta_{mn}$ scalar route, not the rank-1 $\zeta$ tile, which would introduce the ISDF error of the $\bG = 0$ pair density:

$$
\Sigma_{mn\bk}(\omega) = \Sigma^{\mathrm{body}}_{mn\bk}(\omega) + \delta_{mn}\,\Sigma^{\mathrm{head}}_{n\bk}(\omega).
$$

The $\Gamma$ wings of $W$ are not reattached inside $\Sigma$; their leading behavior is odd in $\bq$ and cancels in the cell average up to $O(1/N_k)$.

<span id="sigma-x"></span>In bare Fock exchange, the head supplies a static band-diagonal shift proportional to the occupation:

$$
\Sigma^{x,\mathrm{head}}_{n\bk} = \frac{i\,G^<_{n\bk}(t{=}0)\,\bar{v}_{00}}{V_{\mathrm{cell}} N_k} = -\frac{\bar{v}_{00}\,f_{n\bk}}{V_{\mathrm{cell}} N_k}.
$$

<span id="sigma-c"></span>Integrating the scalar pole model against $G_{n\bk}$ by residues gives the complete dynamic head analytically, added during final assembly outside the body's time quadrature:

$$
\Sigma^{\mathrm{head}}_{n\bk}(\omega) = \frac{1}{V_{\mathrm{cell}} N_k}\left\{-\bar{v}_{00} f_{n\bk} + \sum_j R_j\left[\frac{1 - f_{n\bk}}{\omega - E_{n\bk} - \Omega_j} + \frac{f_{n\bk}}{\omega - E_{n\bk} + \Omega_j}\right]\right\},
\qquad \mathrm{Im}\,\Omega_j < 0.
$$

On tangential runs, the fitted pole widths $-\mathrm{Im}\,\Omega_j$ provide the time-ordered broadening, while plasmon-pole heads use $10^{-6}$ Ry; neither depends on `[gw] broadening`. Notice that on shell ($\omega = E_{n\bk}$), every pole model reduces identically to $(\tfrac{1}{2} - f_{n\bk})\,\bar{W}^c_{00}(0)/(V_{\mathrm{cell}} N_k)$, which is why pinning the static sample matters. Under static COHSEX, the screened-exchange and Coulomb-hole heads take the matching static forms, stopping with an error if occupations split an exact degenerate multiplet:

$$
\Sigma^{\mathrm{SX,head}}_{n\bk} = -\frac{\bar{W}_{00}(0)\,f_{n\bk}}{V_{\mathrm{cell}} N_k},
\qquad
\Sigma^{\mathrm{COH,head}}_{n\bk} = \frac{\bar{W}_{00}(0) - \bar{v}_{00}}{2\,V_{\mathrm{cell}} N_k}.
$$

<span id="bse-scalars"></span>The BSE adds the head back into the $\Gamma$ tiles of $V$ and $W$ instead of shifting band energies, because its kernel is not band-diagonal. When `write_restart_tensors` is left at its default `true`, `tmp/isdf_tensors_<N_mu>.h5` stores the bare head $\bar{v}_{00}$ as `vhead`, the screened head $\bar{W}_{00}$ as `whead`, and the static polarizability tensor $S^{\mathrm{eff}}(0)$ as `S_cart_head`. Writing $g_0(\mu) = \zeta_\Gamma(\mu, \bG{=}0)$, the BSE injects the static rank-1 tiles directly:

$$
V_\Gamma(\mu,\nu) \mathrel{+}= \frac{\bar{v}_{00}}{V_{\mathrm{cell}}}\,g^*_0(\mu)\,g_0(\nu),
\qquad
W_\Gamma(\mu,\nu;0) \mathrel{+}= \frac{\bar{W}_{00}(0)}{V_{\mathrm{cell}}}\,g^*_0(\mu)\,g_0(\nu).
$$

When `[bse] kgrid_fine` is finer than `[system] kgrid`, the BSE automatically applies [W range splitting](w-range-splitting.md) into short- and long-range parts and reattaches the fine-grid $\Gamma$ head from `S_cart_head` ([BSE theory](../drivers/bse/theory.md)).

## Imposed heads and BerkeleyGW comparisons {: #bgw }

<span id="bgw-impose"></span>BerkeleyGW computes $\varepsilon^{-1}$ at a small shifted vector $\bq_0$ and combines its head with the mini-BZ average of $v$. For exact cross-code comparisons, LORRAX provides `[expert]` overrides `vhead`, `whead_0freq`, and `whead_imfreq` (in Ry bohr³) that directly replace $\bar{v}_{00}$, $\bar{W}_{00}(0)$, and the GN-PPM probe $\bar{W}_{00}(i\omega_p)$:

$$
\bar{v}_{00} \longleftrightarrow \texttt{vcoul}(\bq_0),
\qquad
\bar{W}_{00}(0) \longleftrightarrow \bar{v}_{00}\,\varepsilon^{-1}_{00}(\bq_0, 0).
$$

If you override `whead_0freq` on GN-PPM without setting `whead_imfreq`, LORRAX combines the imposed static value with the computed imaginary probe and logs a mixed-head notice. Finally, `[expert] wcoul0_source = "epshead"` fits a static isotropic head from BerkeleyGW's `eps0mat.h5` for the direct head resolver; folded `"full"` heads always use `dipole.h5`.

## References

1. S. L. Adler, *Phys. Rev.* **126**, 413 (1962); N. Wiser, *Phys. Rev.* **129**, 62 (1963); A. Baldereschi and E. Tosatti, *Phys. Rev. B* **17**, 4710 (1978).
2. M. S. Hybertsen and S. G. Louie, *Phys. Rev. B* **34**, 5390 (1986); R. W. Godby and R. J. Needs, *Phys. Rev. Lett.* **62**, 1169 (1989).
3. S. Ismail-Beigi, *Phys. Rev. B* **73**, 233103 (2006); J. Deslippe, G. Samsonidze, D. A. Strubbe, M. Jain, M. L. Cohen, and S. G. Louie, *Comput. Phys. Commun.* **183**, 1269 (2012).
4. D. A. Leon, C. Cardoso, T. Chiarotti, D. Varsano, E. Molinari, and A. Ferretti, *Phys. Rev. B* **104**, 115157 (2021); M. G. Duffy, *SIAM J. Numer. Anal.* **19**, 1260 (1982).
