# Frequency treatments of Σ

`[gw] frequency_dependence` How each GW route models $W^c(\omega)$ and integrates $\Sigma^c$ over frequency.
{: .page-summary }

<div class="section-cards"></div>

## <span class="n">1</span> The common frame {: #frame }

Two routes are designed for production GW: **tangential** (preferred full-frequency model for insulators, metals, and broken TRS) and **GN-PPM** (plasmon pole for insulators). All treatments share $\Sigma^x$, the $\bq\to 0$ head, and the QP solver, differing only in how $W^c(\omega)$ is sampled, modeled, and integrated into $\Sigma^c$.
{: .intro }

### <span class="n">1.1</span> Σᶜ as a product in time {: #frame-time }

In real time, $\Sigma^c$ is a $\bk$-convolution of the time-ordered Green's function ($G^{>}_{\bk}=-i\sum_n(1-f_{n\bk})\psi_{n\bk}\psi^*_{n\bk}e^{-iE_{n\bk}t}$, $G^{<}_{\bk}=+i\sum_nf_{n\bk}\psi_{n\bk}\psi^*_{n\bk}e^{-iE_{n\bk}t}$) with $W^c=W-V$:

$$ \Sigma^c_{\bk}(\br_\mu,\br_\nu;t)=\frac{i}{N_k}\sum_{\bq}G^{\gtrless}_{\bk-\bq}(\br_\mu,\br_\nu;t)\,W^c_{\bq}(\mu,\nu;t),\qquad t\gtrless 0 \tag{1.1} $$

### <span class="n">1.2</span> Σᶜ of a pole model {: #frame-poles }

For any pole model $W^c_\bq(\mu,\nu;z)=\sum_jR_{j\bq}(\mu,\nu)\big[(z-\Omega_{j\bq})^{-1}-(z+\Omega_{j\bq})^{-1}\big]$, the frequency integral closes as

$$ \Sigma^c_{\bk}(\br_\mu,\br_\nu;\omega)=\frac{1}{N_k}\sum_{\bq,n,j}\psi_{n\bk-\bq}(\br_\mu)\psi^*_{n\bk-\bq}(\br_\nu)\,R_{j\bq}(\mu,\nu)\left[\frac{1-f_{n\bk-\bq}}{\omega-E_{n\bk-\bq}-\Omega_{j\bq}+i\eta}+\frac{f_{n\bk-\bq}}{\omega-E_{n\bk-\bq}+\Omega_{j\bq}-i\eta}\right] \tag{1.2} $$

Broadening $\eta$ (`[gw] broadening`, default 0.25 eV) is applied once in $\Sigma$. LORRAX evaluates (1.2) via certified time-node quadrature (§6) rather than an explicit $(n,j)$ double sum.

### <span class="n">1.3</span> Selecting a treatment {: #frame-select }

`gw.gw_config.ComputeMode`
{: .in-code }

Set `[gw] frequency_dependence` in `lorrax.toml` ([keywords](../drivers/gw/keywords.md#frequency_dependence); legacy INI aliases in [retired keywords](../drivers/gw/keywords.md#retired)). Every dynamic GW run specifies a band subset (`nval`, `ncond`), evaluation window `sigma_omega_range` (eV relative to $E_F$/VBM), and `broadening` (whose ratio $(\omega_{\max}-\omega_{\min})/\eta$ sets the minimax real-time node count and $\Sigma$ runtime, [Time–frequency §2.3](time-frequency.md#sampling-count)):

```toml
[gw]
calculation          = "g0w0"        # or "qsgw"
frequency_dependence = "tangential"  # "gn_ppm" | "hl_ppm" | "cd" | "mpa" | "cohsex" | "hf"
nval                 = 4
ncond                = 4
sigma_omega_range    = [-10.0, 10.0]
broadening           = 0.25
```

On metals (fractional occupations in `WFN.h5`), `cohsex`, `gn_ppm`, and `hl_ppm` stop with an error; use `"tangential"` ([Metals §5](metals.md#refusals)).

## <span class="n">2</span> Comparison {: #compare }

### <span class="n">2.1</span> The treatments side by side {: #compare-table }

<span id="compare-choose"></span>One "W solve" is one $\chi^0(z)$ evaluation plus one Dyson solve $W=[1-V\chi^0(z)]^{-1}V$ across irreducible $\bq$:

| Treatment | `frequency_dependence` | $W$ sampled at | Model for $W^c(\omega)$ | W solves | Metals | Status |
|---|---|---|---|---|---|---|
| Exchange only | `"hf"` | — | $W^c=0$ | 0 | runs | <span class="status supported">Supported</span> |
| COHSEX | `"cohsex"` | $z=0$ | static ($t=0$) | 1 | unsupported | <span class="status supported">Supported</span> |
| GN-PPM | `"gn_ppm"` | $0$, $i\omega_p$ | 1 real pole / element | 2 | unsupported | <span class="status supported">Supported</span> |
| HL-GPP | `"hl_ppm"` | $0$, real $\omega_p>\Delta_{\max}$ | 1 real pole / element | 2 | unsupported | <span class="status in-progress">In progress</span> |
| Tangential | `"tangential"` | 18–40 supports + $M_1,M_3$ | $K_\bq$ shared real poles | 18–40 | runs | <span class="status production">Production</span> |
| CD | `"cd"` | imag. rule + knots $x_j+i\eta$ | none (exact $W^c(z)$) | hundreds | runs | <span class="status in-progress">In progress</span> |
| AC | — | imaginary axis | Padé of $\Sigma^c(i\omega)$ | grid | — | <span class="status not-in-lorrax">Not in LORRAX</span> |

Use `"tangential"` for production GW/QSGW on insulators, metals, and broken-TRS systems; `"gn_ppm"` for fast insulator PPM runs (including broken TRS via §4.3); `"cohsex"` for static estimates; `"cd"` as a pole-free reference (and `"mpa"` for [legacy multipole](multipole-w.md) comparisons).

=== "Exchange only"
    `frequency_dependence = "hf"` — Bare Fock exchange ($\Sigma^c=0$, runs on metals):

    $$ \Sigma^x_{\bk}(\br_\mu,\br_\nu)=\frac{i}{N_k}\sum_{\bq}G^{<}_{\bk-\bq}(\br_\mu,\br_\nu;t{=}0)\,V_{\bq}(\mu,\nu) \tag{2.1} $$

=== "COHSEX"
    `frequency_dependence = "cohsex"` — One static $W(0)$ solve, closed-form $t=0$ screened exchange + Coulomb hole (§3):

    $$ \Sigma^{\mathrm{COHSEX}}=i\,G^{<}(t{=}0)\,W(0)+\tfrac{i}{2}\big[G^{>}-G^{<}\big](t{=}0)\,W^c(0) \tag{2.1} $$

=== "GN-PPM"
    `frequency_dependence = "gn_ppm"` — Two W solves ($0, i\omega_p$, `[expert] ppm_omega_p = 2.0` Ry), 1 pole/element (+ odd residue under broken TRS, §4.3):

    $$ W^c_{\bq}(\mu,\nu;z)=R_{\bq}(\mu,\nu)\left[\frac{1}{z-\Omega_{\bq}(\mu,\nu)}-\frac{1}{z+\Omega_{\bq}(\mu,\nu)}\right],\qquad z_p=i\omega_p \tag{2.1} $$

=== "HL-GPP"
    `frequency_dependence = "hl_ppm"` — Two W solves ($0$ and real $\omega_p>\Delta_{\max}$, default 200 Ry) on the full zone:

    $$ \Omega^2=-\omega_p^2\,\frac{W^c(\omega_p)}{W^c(0)-W^c(\omega_p)},\qquad \omega_p>\Delta_{\max} \tag{2.1} $$

=== "Tangential"
    `frequency_dependence = "tangential"` — 18–40 complex samples ($z_a=\omega_a+ih, iu_a$) + exact $M_1, M_3$ build $K_\bq\le N_\mu$ shared real poles ([Tangential W](tangential-w.md)):

    $$ W^c_{\bq}(\mu,\nu;z)=\sum_{j=1}^{K_\bq}b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\left[\frac{1}{z-\Omega_{j\bq}}-\frac{1}{z+\Omega_{j\bq}}\right],\qquad \Omega_{j\bq}>0 \tag{2.1} $$

=== "CD"
    `frequency_dependence = "cd"` (requires `head_correction = "off"`, `band_extrapolation = false`, one-shot) — Exact ISDF RPA $W^c(z)$ on 96 imaginary nodes + Hermite knots $x_j+i\eta$ ([Contour deformation](contour-deformation.md)):

    $$ \Sigma^c(E)=A(E)+\sum_iI_i(E)-S_A(E)+\sum_jR_j(E) \tag{2.1} $$

=== "AC"
    *Not in LORRAX* — Padé analytic continuation of $\Sigma^c(i\omega)$. LORRAX models $W^c(z)$ instead and integrates $\Sigma^c$ directly on the real axis:

    $$ \Sigma^c(i\omega_k)\ \xrightarrow{\ \text{Padé}\ }\ \Sigma^c(\omega+i\eta) \tag{2.1} $$

## <span class="n">3</span> Static treatments {: #static }

`gw.cohsex_sigma.compute_sigma_x` · `gw.cohsex_sigma.compute_cohsex_sigma`
{: .in-code }

<span id="static-x"></span><span id="static-cohsex"></span>Every route evaluates bare Fock exchange at $t=0$ (plus head $-\bar v_{00}f_{m\bk}\delta_{mn}/(V_{\mathrm{cell}}N_k)$, [q → 0 head §4.2](q0-head.md#sigma-x); `"hf"` stops here):

$$ \Sigma^x_{\bk}(\br_\mu,\br_\nu)=\frac{i}{N_k}\sum_{\bq}G^{<}_{\bk-\bq}(\br_\mu,\br_\nu;0)\,V_{\bq}(\mu,\nu)=-\frac{1}{N_k}\sum_{\bq,n}f_{n\bk-\bq}\,\psi_{n\bk-\bq}(\br_\mu)\psi^*_{n\bk-\bq}(\br_\nu)\,V_{\bq}(\mu,\nu) \tag{3.1} $$

Taking $\omega-E\to 0$ in (1.2) with static $W(0)$ (from the Laplace minimax rule, [Time–frequency §7.1](time-frequency.md#static)) yields COHSEX (band-truncated Coulomb hole converging with $N_b$):

$$ \Sigma^{\mathrm{COHSEX}}_{\bk}=\underbrace{i\,G^{<}_{\bk-\bq}(0)\,W_{\bq}(0)}_{\text{SEX}}+\underbrace{\tfrac{i}{2}\big[G^{>}-G^{<}\big]_{\bk-\bq}(0)\,W^c_{\bq}(0)}_{\text{COH}},\qquad i\big[G^{>}-G^{<}\big](0)=\sum_{n}^{N_b}\psi_n\psi_n^* \tag{3.2} $$

<figure class="flowchart" markdown>
[![Static self-energies: exchange and COHSEX](../assets/figures/g5.png)](../assets/figures/g5.png)
<figcaption><strong>Fig. G5.</strong> Exchange (1) and COHSEX (2) as $t=0$ $\bk$-convolutions, followed by band-diagonal $\bq\to 0$ head shifts (3).</figcaption>
</figure>

## <span class="n">4</span> Plasmon-pole models {: #ppm }

`gw.minimax_screening.fit_gn_ppm_from_wc_pair` · `gw.ppm_pipeline.compute_ppm_sigma_pipeline` · `gw.ppm_sigma._compute_invalid_static_sigma` · `gw.minimax_screening._gn_ppm_odd_residue`
{: .in-code }

<span id="ppm-fit"></span><span id="ppm-probe"></span>GN-PPM ($z_p=i\omega_p$ on irreducible $\bq$, default 2.0 Ry) and HL-GPP (real $z_p=\omega_p>\Delta_{\max}$ on the full zone, default 200 Ry; $\omega_p\le\Delta_{\max}$ stops with an error) fit one pole pair per element $(\bq,\mu,\nu)$ (neither supports metals):

$$ \Omega^2=-z_p^2\,\frac{W^c(z_p)}{W^c(0)-W^c(z_p)},\qquad R=-\tfrac12\Omega\,W^c(0),\qquad W^c(z)=R\left[\frac{1}{z-\Omega}-\frac{1}{z+\Omega}\right] \tag{4.1} $$

$$ \omega_p^2\,W^c(\omega_p)\ \xrightarrow{\ \omega_p\to\infty\ }\ 2\Omega R=-\Omega^2W^c(0) \tag{4.2} $$

<figure class="flowchart" markdown>
[![Plasmon-pole models: GN and HL](../assets/figures/g7.png)](../assets/figures/g7.png)
<figcaption><strong>Fig. G7.</strong> GN-PPM ($i\omega_p$) and HL-GPP (real $\omega_p>\Delta_{\max}$) share the two-point fit; valid poles enter time-node $\Sigma^c$, invalid elements take a static term.</figcaption>
</figure>

### <span class="n">4.3</span> Invalid poles and broken time reversal {: #ppm-invalid }

<span id="ppm-odd"></span>Elements with $\mathrm{Re}\,\Omega^2\le 0$ follow `[expert] ppm_invalid_mode` (default `"static_limit"`, adding the $\Omega\to\infty$ static COHSEX limit; `"zero"` drops them; `"2ry"` uses `ppm_fallback_omega = 2.0` Ry). GN also clips the extreme 0.2% tails of valid poles to `ppm_fallback_omega`:

$$ \Sigma^{\mathrm{inv}}_{\bk}=\frac{i}{2N_k}\sum_{\bq}\big[G^{>}+G^{<}\big]_{\bk-\bq}(t{=}0)\,W^c_{\bq}(0)\big|_{\mathrm{invalid}}=\frac{1}{2N_k}\sum_{\bq,n}(1-2f_n)\,\psi_n\psi_n^*\,W^c_{\bq}(0)\big|_{\mathrm{invalid}} \tag{4.3} $$

Under broken TRS, $W^c(i\omega_p)=h_p+a_p$ gains an anti-Hermitian part $a_p$. GN fits $(\Omega, R)$ from $h_p$ and adds an odd Hermitian residue $D$ (empty branches use $R_+$, occupied use $R_-$); `hl_ppm` stops with an error under broken TRS because real-axis $W^c(\omega_p)$ cannot separate $R_\pm$:

$$ W^c(z)=\frac{R_+}{z-\Omega}-\frac{R_-}{z+\Omega},\qquad R_\pm=R\pm D,\qquad D=\frac{i\,a_p\,(\omega_p^2+\Omega^2)}{2\,\omega_p} \tag{4.4} $$

## <span class="n">5</span> The tangential model: preferred full frequency {: #tangential }

`gw.tangential_screening.screen_tangential_poles`
{: .in-code }

<span id="shared"></span>`frequency_dependence = "tangential"` constructs one Hermitian Loewner pencil per irreducible $\bq$ from complex samples $z_a=\omega_a+ih, iu_a$ and exact moments $M_1, M_3$, giving shared real poles and positive semidefinite residues by construction (sample count $\propto\ln(1/\varepsilon)$; unused MPA or disabled head-fit `[expert]` keys stop with an error; full derivation in [Tangential W model](tangential-w.md), normalisation of $b$ in [§2.1](tangential-w.md#model-form)):

$$ W^c_{\bq}(\mu,\nu;z)=\sum_{j=1}^{K_\bq}b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\left[\frac{1}{z-\Omega_{j\bq}}-\frac{1}{z+\Omega_{j\bq}}\right],\qquad \Omega_{j\bq}>0 \tag{5.1} $$

## <span class="n">6</span> Evaluating Σᶜ {: #sigma }

`gw.mpa.sigma.compute_sigma_c_mpa_omega_grid` · `gw.sigma_box_plan` · `gw.ppm_accumulators.DeviceOmegaAccumulator`
{: .in-code }

<span id="sigma-nodes"></span><span id="sigma-boxes"></span><span id="sigma-onshell"></span>GN-PPM, HL-GPP, and tangential $W$ share one $\Sigma^c$ planner and executor. Replacing each denominator $1/d$ in (1.2) by a complex-time sum $Q(d)=\sum_\ell w_\ell e^{it_\ell d}$ factorizes every Cartesian product window of states $S$ and poles $P$ into one $\bk$-convolution per node:

$$ \Sigma^{c}_{\bk}(\omega)\approx-\frac{1}{N_k}\sum_\ell w_\ell\,e^{\pm i\omega t_\ell}\sum_{\bq}G^{S}_{\bk-\bq}(\pm t_\ell)\,W^{c,P}_{\bq}(\pm t_\ell),\qquad W^{c,P}_{\bq}(\pm t)=-i\sum_{j\in P}R_{j\bq}\,e^{-i\Omega_{j\bq}t} \tag{6.1} $$

Each branch splits into at most four windows at edge $a=f_e\eta$ (`[expert] sigma_window_edge_factor = 1.5`), certified to `[expert] sigma_quadrature_eps` ($\varepsilon=10^{-4}$; uncertified boxes stop in planning; [Time–frequency §4](time-frequency.md#windows), [§9](time-frequency.md#sigma-boxes)):

$$ \text{crossing: }\ \sup_{\mathrm{box}}\eta_{\min}\,\big|Q(d)-1/d\big|\le\varepsilon,\qquad \text{sign-definite: }\ \sup_{\mathrm{box}}|d|\,\big|Q(d)-1/d\big|\le\varepsilon \tag{6.2} $$

Time nodes fold directly into on-shell energies and exact quadrature derivatives (setting `[expert] sigma_omega_grid_debug = true` writes a uniform `sigma_omega_step_ev` grid; the $\bq\to 0$ head is added analytically afterward, [q → 0 head §4.3](q0-head.md#sigma-c)):

$$ \Sigma^{c}_{mn\bk}(E_{m\bk}),\quad \Sigma^{c}_{mn\bk}(E_{n\bk}),\quad \frac{\partial\Sigma^{c}_{nn\bk}}{\partial\omega}\Big|_{E_{n\bk}} \tag{6.3} $$

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $V_\bq, W_\bq, W^c$; $G^{\gtrless}_\bk, E_{n\bk}, f_{n\bk}$ | Coulomb matrices in $\zeta$ basis; Green's functions, band energies, occupations |
| $\Omega_{j\bq}, R_{j\bq}, b_{j\bq}, K_\bq$; $z_p, R_\pm$ | pole frequencies/residues/tangential factors; PPM probe and broken-TRS residues |
| $\eta$; $t_\ell, w_\ell, \varepsilon$ | `[gw] broadening`; $\Sigma$ time nodes, weights, `sigma_quadrature_eps` |

## References {: #refs }

1. L. Hedin, Phys. Rev. 139, A796 (1965); M. S. Hybertsen and S. G. Louie, Phys. Rev. B 34, 5390 (1986).
2. R. W. Godby and R. J. Needs, Phys. Rev. Lett. 62, 1169 (1989); H. N. Rojas, R. W. Godby and R. J. Needs, Phys. Rev. Lett. 74, 1827 (1995).
3. J. Deslippe *et al.*, Comput. Phys. Commun. 183, 1269 (2012).
