# Contour deformation

`gw.cd` Pole-free correlation self-energy integrated on the deformed frequency contour: imaginary-axis quadrature plus real-axis Green's-function residues directly from ISDF RPA $W^c(z)$.
{: .page-summary }

<div class="section-cards"></div>

<figure class="flowchart" markdown>
[![Contour-deformation self-energy](../assets/figures/g17.png)](../assets/figures/g17.png)
<figcaption><strong>Fig. G17.</strong> (1) Lay out imaginary Gauss–Legendre nodes and uniform real knots $x_j+i\eta$ (with 4 ghost knots/end). (2) Evaluate $\chi^0$ via response-bank quadrature and solve Dyson for $W^c$ and $\partial_sW^c$. (3) Contract into imaginary sum, two-pole anchor, and cubic-Hermite residues. (4) Read on-shell energies and exact derivatives for $Z$.</figcaption>
</figure>

## <span class="n">1</span> Overview {: #overview }

`[gw] frequency_dependence = "cd"` evaluates $\Sigma^c(\omega)$ without any pole model of $W^c$, deforming the integral onto the imaginary axis and adding enclosed residues from exact ISDF RPA $W^c(z)$. It provides a pole-free benchmark against the tangential model, BerkeleyGW, and Yambo.
{: .intro }

### <span class="n">1.1</span> Selecting the route and execution flow {: #select }

`gw.gw_config._resolve_cd_inputs` · `gw.cd.sigma.compute_sigma_c_cd_omega_grid`
{: .in-code }

<span id="where"></span><span class="status in-progress">In progress</span> In `lorrax.toml`, `frequency_dependence = "cd"` maps internally to `compute_mode = "mpa"` + `sigma_frequency_integration = "contour_deformation"`. CD currently requires one-shot RPA with `head_correction = "off"`, `band_extrapolation = false`, single $\eta$, and `linalg = "local"` (unsupported options or unused pole/head keys stop at validation; tune `cd_*` in `[expert]`, [keywords](../drivers/gw/keywords.md#cd)):

```toml
[gw]
calculation          = "g0w0"
frequency_dependence = "cd"
nval                 = 4
ncond                = 4
sigma_omega_range    = [-10.0, 10.0]
broadening           = 0.25
head_correction      = "off"
band_extrapolation   = false
```

Screening passes only $V_\bq$ without storing $W$; $\Sigma$ streams $W^c(z)$ in frequency chunks after a $\Sigma^x$ check, unfolds the file-wedge cube to the full zone, and finalizes on-shell values and exact $Z$ (§6).

## <span class="n">2</span> The contour {: #contour }

`gw.cd.laws`
{: .in-code }

<span id="contour-kernels"></span><span id="contour-terms"></span>With ISDF pair densities $M_{ml}$, $W^c$ contractions $a_{mn,l}$ ($a^\dagger$ for $W^{c\dagger}$, $\tilde a$ for $W^c_{-\bq}{}^{\mathsf T}$, $d=\partial_s a$ for $\partial_s W^c$), and single-broadening propagator $G_l$ ($x=E-E_{l,\bk-\bq}$):

$$ M_{ml}(\br_\mu)=\psi^*_{m\bk}(\br_\mu)\,\psi_{l,\bk-\bq}(\br_\mu),\qquad a_{mn,l}(z)=-\frac{1}{N_k}\sum_{\mu\nu}M_{ml}(\br_\mu)\,W^c_\bq(\mu,\nu;z)\,M^*_{nl}(\br_\nu) \tag{2.1} $$

$$ G_l(\zeta)=\frac{f_l}{\zeta-E_{l,\bk-\bq}-i\eta}+\frac{1-f_l}{\zeta-E_{l,\bk-\bq}+i\eta} \tag{2.2} $$

$$ \Sigma^c(E)=A(E)+\sum_iI_i(E)-S_A(E)+\sum_jR_j(E) \tag{2.3} $$

where $I_i$ are imaginary-axis nodes (§3), $A-S_A$ removes steep $u\to 0$ behavior analytically (§3), and $R_j$ are real-axis residues (§4).

## <span class="n">3</span> The imaginary axis {: #imag }

`gw.cd.rule.tan_mapped_gauss_rule` · `gw.cd.laws.anchor_part`
{: .in-code }

<span id="imag-rule"></span><span id="imag-anchor"></span>Two Gauss–Legendre panels on $[0,\pi/4]$ ($\mathrm{round}(n/5)$ nodes) and $[\pi/4,\pi/2]$ ($n=$ `[expert] cd_imaginary_nodes`, default 96, $\ge 5$; 96→192 shifts Fe $\Sigma^c$ by <0.02 meV) map onto $(0,\infty)$, sharing one $W^c(iu_i)$ evaluation across both half-lines via $W^c(\bar z)=W^c(z)^\dagger$:

$$ u_i=\eta\tan\theta_i,\qquad w_i=w^{\mathrm{GL}}_i\,\frac{b-a}{2}\,\frac{\eta}{\cos^2\theta_i} \tag{3.1} $$

$$ I_i(E)=\frac{w_i}{2\pi}\sum_{\bq l}\Big[a_l(iu_i)\,G_l(E-iu_i)+a_l(iu_i)^\dagger\,G_l(E+iu_i)\Big] \tag{3.2} $$

Matching $a_l$ and $\partial_s a_l$ at $z=i\eta$ with a two-pole anchor gives closed-form integral $A(E)$ (right-hand branch at $x\to 0^+$) minus its discrete sum $S_A(E)$ on (3.1):

$$ a_l(z)\simeq\sum_{\beta}\frac{c^{+}_{\beta}}{\beta^2-z^2},\qquad \beta\in\{0.5,\ 4.0\}\ \mathrm{eV} \tag{3.3} $$

$$ K(d,\beta)=\int_0^\infty\frac{u\,du}{(u^2+d^2)(u^2+\beta^2)}=\frac{\ln(\beta^2/d^2)}{2(\beta^2-d^2)} \tag{3.4} $$

## <span class="n">4</span> Real-axis residues {: #real }

`gw.cd.laws.hermite_coefficients` · `gw.cd.sigma.residue_reach_need` · `gw.cd.laws.real_knot` · `gw.cd.sigma.residue_band_tables`
{: .in-code }

<span id="real-which"></span><span id="real-knots"></span><span id="real-hermite"></span><span id="real-banded"></span>Occupations (floored at $10^{-14}$) smoothly weight empty ($x\ge 0$, using $W^c_\bq$) and occupied ($x<0$, using $W^c_{-\bq}{}^{\mathsf T}$ via $W_\bq(z)=W_{-\bq}(-z)^{\mathsf T}$) residues on both insulators and metals:

$$ R(E)=\sum_{\bq l}\begin{cases}-(1-f_l)\,a_l(\lvert x\rvert+i\eta), & x\ge 0\\ f_l\,\tilde a_l(\lvert x\rvert+i\eta), & x<0\end{cases}\qquad x=E-E_{l,\bk-\bq} \tag{4.1} $$

Uniform knots $x_j=jh$ ($h=$ `[expert] cd_knot_step_ev`, default 0.0625 eV, required $0<h\le\eta/4$; halving $h$ shifts Fe semicore <0.025 meV) span the active reach $\Omega_R$ (use `cd_own_energy_band_min` to keep deep semicore from inflating $\Omega_R$; explicit `cd_residue_reach_ev` $<\Omega_R$ stops with an error):

$$ J=\Big\lceil\frac{\Omega_R}{h}\Big\rceil+2,\qquad \Omega_R=\max\Big[\max_{l:\,f_l>0}\big(E_{l}-E_{\min}\big),\ \max_{l:\,f_l<1}\big(E_{\max}-E_{l}\big)\Big] \tag{4.2} $$

Cubic Hermite interpolation reads knots $(j,j+1)$ using 9-point central differences of $\chi^0$ (4 rolling ghost knots per chunk) and $\partial_sW^c=W(\partial_s\chi^0)W$, while banded host tables skip inactive intermediate rows (~35% contracted on Fe):

$$ a(\lvert x\rvert)\simeq h_{00}(t)\,a_j+h_{01}(t)\,a_{j+1}+h\,h_{10}(t)\,a'_j+h\,h_{11}(t)\,a'_{j+1},\qquad t=\frac{\lvert x\rvert}{h}-j,\qquad a'_j=2z_j\,\partial_sa(z_j) \tag{4.3} $$

$$ \partial_s\chi^0(z_j)=\frac{1}{2z_j}\,\frac{1}{h}\sum_{m=\pm1}^{\pm4}c_m\,\chi^0(z_{j+m}),\qquad c_{\pm1}=\pm\tfrac45,\ c_{\pm2}=\mp\tfrac15,\ c_{\pm3}=\pm\tfrac{4}{105},\ c_{\pm4}=\mp\tfrac{1}{280} \tag{4.4} $$

## <span class="n">5</span> χ⁰, Dyson and precomputed rules {: #chi0 }

`gw.cd.chi0_rules.cd_windows` · `gw.cd.chi0_rules.build_rules` · `gw.cd.sigma.build_dyson_kernels` · `python -m gw.cd.chi0_rules`
{: .in-code }

<span id="chi0-points"></span><span id="chi0-rules"></span><span id="chi0-bands"></span><span id="chi0-dyson"></span><span id="chi0-precompute"></span>Points are memory-tiled (`runtime.tiles` or `cd_knot_chunk`) and $\chi^0$ uses response-bank quadrature ([Tangential W §6.2](tangential-w.md#bank-times)) certified to `cd_chi0_rule_tolerance` ($\epsilon_{\mathrm{CD}}=10^{-8}$): ordered Laplace rules on insulator imaginary chunks (fallback tree $\le 20\,000$ pencil samples or TRS even rule), and bank trees (capacity `cd_chi0_rule_capacity = 1088`) on knots and metals with mass cap (5.1). For wide-gap insulators, `[expert] cd_chi0_band_windows = "auto"` splits crossing vs. remote pairs at margin `cd_chi0_remote_margin_ev = 4.0` eV. Local batched LU per irreducible $(\bq,z)$ yields $W^c$ and $\partial_sW^c$ (5.2, $H=V_\bq^{1/2}$, $p=2/(\sqrt{N_q}\,n_{\mathrm{spin}}n_{\mathrm{spinor}})$), unfolded by `symmetry_maps.QirrOperator.unfold`:

$$ \mathrm{Im}\,p\sum_\ell\lvert c_\ell(p)\rvert\le\kappa_{\max},\qquad \kappa_{\max}=\max\!\big(5000,\ 10^{-2}\,\epsilon_{\mathrm{CD}}/\epsilon_{64}\big) \tag{5.1} $$

$$ X=p\,H\chi^0H,\qquad W^c=H\,X(1-X)^{-1}H,\qquad W=W^c+HH,\qquad \partial_sW^c=W\,\big(p\,\partial_s\chi^0\big)\,W \tag{5.2} $$

Large knot-window pencils scale as $(\Delta_{\max}-\Delta_{\min})/\eta$ and can be built ahead on a CPU node (`--windows` / `--merge`) and passed via `[expert] cd_chi0_rules_file` (verified by star-invariant hashes):

```bash
python -m gw.cd.chi0_rules --wfn WFN.h5 --nocc N --nb-chi NB --b4-logical NB \
    --knots J --ndev P --nq-irr NQ --nk NK --n-packed N_MU --knot-chunk C \
    --imaginary-nodes 96 --eta-ev 0.25 --knot-step-ev 0.0625 --tolerance 1e-8 --out cd_chi0_rules.pkl
```

## <span class="n">6</span> Assembly, on-shell finalize and checkpointing {: #assembly }

`gw.cd.sigma.sigma_x_identity_check` · `gw.cd.sigma.stream_cd_chunks` · `gw.cd.sigma.cd_on_shell_body` · `gw.cd.sigma.CdCheckpoint`
{: .in-code }

<span id="sigma-x"></span><span id="layout"></span><span id="assemble"></span><span id="on-shell"></span><span id="broadening"></span><span id="checkpoint"></span>Before streaming, contracting $V_\bq$ verifies $\Sigma^x$ within $10^{-3}$ meV. Each chunk reshards unfolded $W^c_\bq$ from 2D faces to $\bq$-parallel slabs via two staged all-to-alls so each rank adds both $x\ge 0$ ($\bq'$) and $x<0$ ($-\bq'$), then unfolds file-wedge accumulators via `symmetry_maps.unfold_file_wedge_band_operator`. On-shell finalize reads exact energies (within $10^{-9}$ Ry) plus closed-form derivative accumulators for $Z$ (right-hand branch at $x=0$; under `sigma_omega_grid_debug = true`, ±0.5 eV finite differences):

$$ \partial_\omega\Sigma^c_{nn}(E)=\partial_xA+\sum_i\partial_xI_i-\partial_xS_A+\sum_j\partial_xR_j,\qquad \partial_x\,a(\lvert x\rvert)=\mathrm{sgn}(x)\,\frac{d}{d\lvert x\rvert}\,a(\lvert x\rvert) \tag{6.1} $$

One broadening $\eta=$ `[gw] broadening` sets propagator width, knot height, anchor, imaginary scale, and $h\le\eta/4$. `[expert] cd_checkpoint = "write" | "resume"` saves/resumes `tmp/cd_checkpoint.h5` atomically per chunk (hashed to deck + accumulator digest); `LORRAX_CD_STOP_AFTER = "imag:N,real:M,real_from:K"` enables timing probes.

## <span class="n">7</span> Comparison, keys and outputs {: #compare }

<span id="compare-tangential"></span><span id="compare-bgw"></span><span id="keys"></span><span id="keys-list"></span><span id="keys-constants"></span><span id="keys-refusals"></span><span id="keys-out"></span>

| | LORRAX `gw.cd` | Tangential W ([page](tangential-w.md)) | BerkeleyGW CD |
|---|---|---|---|
| $W^c$ / Dyson | exact ISDF RPA; hundreds of solves | $K_\bq$ real poles; 18–40 solves | plane-wave $\varepsilon^{-1}$ (Adler–Wiser) |
| Imaginary / real axis | 96 tan-GL + 2-pole anchor; Hermite knots ($h\le\eta/4$) | complex-time bank + real-space $\Sigma$ | 15 rational nodes; linear real grid |
| Head / extrap. / clipped residue | off / off / stops with error | on / on / — | on / static rem. / warns & clamps |

Full `[expert]` CD keyword list: [GW keywords](../drivers/gw/keywords.md#cd). Internal constants: `BETA_EV = (0.5, 4.0)` eV, `GH = 4`, `FD9`, `HERMITE_STENCIL = (0, 1)`, `OCCUPATION_FLOOR = 1e-14`, `BAND_RUNG = 8`, `SIGMA_X_IDENTITY_TOL_MEV = 1e-3`, `CD_ON_SHELL_LOOKUP_RY = 1e-9`, `CD_KAPPA_ROUNDING_SHARE = 1e-2`, `CD_FALLBACK_PENCIL_SIZE = 20000`. Runtime checks stop on clipped residues, unfit $\chi^0$ rules, mismatched rules files, `cd_chi0_band_windows = "auto"` on a metal, $\Sigma^x$ mismatch, negative $V_\bq$ eigenvalues, or non-finite $\Sigma^c$. Rank-0 outputs alongside [GW files](../drivers/gw/files.md): `cd_sigma_receipt.json`, `cd_sigma_own_energy.npz`, `cd_leak_ledger.csv`, `cd_partial_{imag,anchor}.npz`, `cd_chi0_rules.pkl` (`.sha256`, `.census.csv`), and `tmp/cd_checkpoint.h5`.

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $M_{ml}, a_l, \tilde a_l, a^\dagger_l$; $x, f_l, G_l$ | ISDF pair density and $W^c$ contractions (2.1); $E-E_{l,\bk-\bq}$, occupation, propagator |
| $u_i, w_i, n$; $\beta, c^\pm_\beta$; $x_j, h, J, \Omega_R$ | imaginary rule; anchor poles; real knots, step, count, reach |
| $H, p$; $\epsilon_{\mathrm{CD}}, \kappa_{\max}$; $\eta$ | $V_\bq^{1/2}$, Dyson prefactor; $\chi^0$ tolerance/mass cap; `[gw] broadening` |

## References {: #refs }

1. L. Hedin, Phys. Rev. 139, A796 (1965); R. W. Godby, M. Schlüter and L. J. Sham, Phys. Rev. B 37, 10159 (1988).
2. J. Deslippe *et al.*, Comput. Phys. Commun. 183, 1269 (2012).
