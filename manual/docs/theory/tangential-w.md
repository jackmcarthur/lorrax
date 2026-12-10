# Tangential W model

`[gw] frequency_dependence = "tangential"` The correlation part of $W$ as one shared set of real poles per $\bq$, built from a few dozen complex-frequency samples without nonlinear fitting.
{: .page-summary }

<div class="section-cards"></div>

## <span class="n">1</span> W as a sum of poles {: #dyson }

Developing the first formalism of [Analytic structure of W](w-structure.md), the Dyson equations and independent-particle response are

$$ \chi=\chi^0+\chi^0v\chi,\qquad W=v+v\chi v=\big[1-v\chi^0\big]^{-1}v,\qquad W^c=W-v \tag{1.1} $$

$$ \chi^0_\bq(\br,\br';z)=\sum_{mn\bk}M_{mn\bk\bq}(\br)\left[\frac{f_{m\bk}-f_{n\bk+\bq}}{z-(E_{n\bk+\bq}-E_{m\bk})}\right]M^*_{mn\bk\bq}(\br') \tag{1.2} $$

with $M_{mn\bk\bq}=\psi^*_{m\bk}\psi_{n\bk+\bq}$. The $2N_t$ resonant/antiresonant transitions span Casida's RPA Hamiltonian [2, 3], whose eigenpairs $(\Omega_S,x_S)$ yield the exact resolvent expansion [2–4]:

$$ \big(H_\bq\big)_{\substack{mn\bk\\m'n'\bk'}}=\big(E_{n\bk+\bq}-E_{m\bk}\big)\,\delta_{\substack{mn\bk\\m'n'\bk'}}+\big(f_{m\bk}-f_{n\bk+\bq}\big)\int d\br\,d\br'\,M^*_{mn\bk\bq}(\br)\,v(\br,\br')\,M_{m'n'\bk'\bq}(\br') \tag{1.3} $$

$$ W^c_\bq(\br,\br';z)=\sum_S\mathrm{sgn}(\Omega_S)\,\frac{b_S(\br)\,b_S^*(\br')}{z-\Omega_S},\qquad b_S(\br)=\sum_{mn\bk}x_S^{mn\bk}\,\phi_{mn\bk\bq}(\br),\qquad \phi_{mn\bk\bq}=vM_{mn\bk\bq} \tag{1.4} $$

Direct diagonalization is intractable, whereas single samples $W^c(z)$ cost one $N_\mu\times N_\mu$ Dyson solve (1.1). LORRAX compresses (1.4) to $K_\bq\le N_\mu$ poles from samples alone.

## <span class="n">2</span> The stored form {: #lehmann }

### <span class="n">2.1</span> Shared poles and Casida's form {: #model-form }

`file_io.tangential_store`
{: .in-code }

<span id="model-structure"></span>Under time reversal, resonant ($+\Omega_j$) and antiresonant ($-\Omega_j$) poles share factor vectors $b_{j\bq}(\mu)$ on the $N_\mu$ ISDF points (strictly real poles because $\eta$ enters once in $\Sigma$; static limit $W^c_\bq(0)=-\sum_j 2b_{j\bq}b^\dagger_{j\bq}/\Omega_{j\bq}$; broken TRS in §7.7):

$$ W^c_\bq(\mu,\nu;z)=\sum_{j=1}^{K_\bq}b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\left[\frac{1}{z-\Omega_{j\bq}}-\frac{1}{z+\Omega_{j\bq}}\right]=\sum_{j=1}^{K_\bq}\frac{2\Omega_{j\bq}\,b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)}{z^2-\Omega_{j\bq}^2} \tag{2.1} $$

In $s=z^2$, Casida's Hermitian matrix $C_\bq=\Delta^{1/2}(\Delta+2K)\Delta^{1/2}$ (eigenvalues $\Omega_S^2$, $\sqrt2\,\phi\Delta^{1/2}e_S=\sqrt{2\Omega_S}\,b_S$) makes $-W^c$ matrix Stieltjes in $-s$ with exact high-frequency moments and even time transform:

$$ W^c_\bq(s)=2\,\phi\,\Delta^{1/2}\big(s-C_\bq\big)^{-1}\Delta^{1/2}\phi^\dagger \tag{2.2} $$

$$ W^c_\bq(z)=\frac{2M_1}{z^2}+\frac{2M_3}{z^4}+\dots,\qquad M_1=\phi\,\Delta\,\phi^\dagger=\sum_S\Omega_S\,b_Sb_S^\dagger,\qquad M_3=\phi\,\Delta^{1/2}C_\bq\Delta^{1/2}\phi^\dagger=\sum_S\Omega_S^3\,b_Sb_S^\dagger \tag{2.3} $$

$$ W^c_\bq(\mu,\nu;t)=-i\sum_jb_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\,e^{-i\Omega_{j\bq}|t|} \tag{2.4} $$

## <span class="n">3</span> Model reduction {: #reduction }

<span id="red-transfer"></span>In the ISDF basis ([Analytic structure of W §4](w-structure.md#transfer)), (1.4) is an order-$2N_t$ transfer function (symmetrically $F^\dagger(s-C_\bq)^{-1}F$ with $F=\sqrt2\,\Delta^{1/2}\phi^\dagger$ under TRS):

$$ W^c_\bq(\mu,\nu;z)=\sum_{\mu'\nu'}\sum_{\substack{mn\bk\\m'n'\bk'}}V_\bq(\mu,\mu')\,\psi^*_{m\bk}(\br_{\mu'})\,\psi_{n\bk+\bq}(\br_{\mu'})\,\Big[\big(z-H^{\mathrm{RPA}}_\bq\big)^{-1}\Big]_{mn\bk,\,m'n'\bk'}\sigma_{m'n'\bk'}\,\psi_{m'\bk'}(\br_{\nu'})\,\psi^*_{n'\bk'+\bq}(\br_{\nu'})\,V_\bq(\nu',\nu) \tag{3.1} $$

$$ W^c_\bq(z)=\mathcal C\,(z-\mathcal A)^{-1}\mathcal B,\qquad \mathcal C=\phi,\quad \mathcal A=H^{\mathrm{RPA}}_\bq,\quad \mathcal B=\sigma\phi^\dagger \tag{3.2} $$

## <span class="n">4</span> The Loewner framework {: #loewner }

`gw.tangential_pencil.assemble_tangential_pencil`
{: .in-code }

<span id="loewner-identities"></span><span id="loewner-pencil"></span><span id="loewner-hermitian"></span>Tangential samples along right directions $r_j$ at $\lambda_j$ and left directions $\ell_i$ at $\xi_i$ probe the resolvent without forming $H_\bq$ [5–7]:

$$ W(\lambda_j)\,r_j=\phi\,u_j,\quad u_j=(\lambda_j-H)^{-1}\sigma\phi^\dagger r_j;\qquad \ell_i\,W(\xi_i)=\tilde u_i\,\sigma\phi^\dagger,\quad \tilde u_i=\ell_i\,\phi\,(\xi_i-H)^{-1} \tag{4.1} $$

Resolvent identities extract overlaps and projected $H$ elements directly from divided differences (becoming derivatives $\ell_iW'(\lambda_j)r_j$ when $\xi_i=\lambda_j$):

$$ \tilde u_i\,u_j=-\frac{\ell_i\big[W(\xi_i)-W(\lambda_j)\big]r_j}{\xi_i-\lambda_j},\qquad \tilde u_i\,H\,u_j=-\frac{\ell_i\big[\xi_iW(\xi_i)-\lambda_jW(\lambda_j)\big]r_j}{\xi_i-\lambda_j} \tag{4.2} $$

$$ \mathbb L_{ij}=-\tilde u_i\,u_j,\qquad \mathbb L_{s,ij}=-\tilde u_i\,H\,u_j \tag{4.3} $$

$$ W_r(z)=\mathbb W\,(\mathbb L_s-z\,\mathbb L)^{-1}\,\mathbb V,\qquad \mathbb W=\big[W(\lambda_j)r_j\big]_j,\qquad \mathbb V=\big[\ell_iW(\xi_i)\big]_i \tag{4.4} $$

Applying (4.2)–(4.4) to Casida's form (2.2) in $s=z^2$ pairs each right block $(s_a,Q_a)$ with its conjugate left block $(\bar s_a,Q_a^\dagger)$ via $W^c(\bar s)=W^c(s)^\dagger$, making $\mathbb G=-\mathbb L\succeq 0$ (the Pick matrix [12]) and $\mathbb H=-\mathbb L_s$ strictly Hermitian ($U_a=(s_a-C_\bq)^{-1}FQ_a$; imaginary diagonal blocks use $-Q_a^\dagger\partial_sW^c(s_a)Q_a$):

$$ \mathbb G_{ab}=U_a^\dagger U_b=\frac{Q_a^\dagger\big[W^c(s_a)^\dagger-W^c(s_b)\big]Q_b}{s_b-\bar s_a},\qquad \mathbb H_{ab}=U_a^\dagger C_\bq U_b=s_b\,\mathbb G_{ab}-Q_a^\dagger W^c(s_a)^\dagger Q_b \tag{4.5} $$

Adding a support at $s=\infty$ ($U_\infty=FQ_\infty$, $\mathbb W_\infty=2M_1Q_\infty$) enforces the exact $f$-sum and depolarization-shifted moments $M_1,M_3$ from band sums (no Dyson solve):

$$ \mathbb G_{\infty b}=Q_\infty^\dagger W^c(s_b)Q_b,\quad \mathbb H_{\infty b}=s_b\,\mathbb G_{\infty b}-2(M_1Q_\infty)^\dagger Q_b,\quad \mathbb G_{\infty\infty}=2Q_\infty^\dagger M_1Q_\infty,\quad \mathbb H_{\infty\infty}=2Q_\infty^\dagger M_3Q_\infty \tag{4.6} $$

Diagonalizing the Hermitian pencil gives exact interpolation ($W_r(s_a)Q_a=W^c(s_a)Q_a$), strictly real $\Omega_j^2\in[\Omega_{\min}^2,\Omega_{\max}^2]$, and positive semidefinite residues (rational Gauss quadrature [10]):

$$ \mathbb H\,x_j=\Omega_j^2\,\mathbb G\,x_j,\qquad x_j^\dagger\mathbb Gx_k=\delta_{jk},\qquad \sqrt{2\Omega_j}\,b_j=\mathbb Wx_j=\sum_aW^c(s_a)\,Q_a\,x_{j,a} \tag{4.7} $$

## <span class="n">5</span> Where the samples go {: #supports }

`gw.tangential_recipe.resolve_tangential_recipe`
{: .in-code }

One shared support set for all irreducible $\bq$ is placed from band energies, requested QP window, $E_F$, and $\eta$ (Fig. 5.1; for Si: 15 line + 4 imaginary + 4 held sites; no sample at $z=0$): **line supports** at $z_a=\omega_a+ih$ ($h=\max(2.6\ \mathrm{eV},4\eta)$) at equal quantiles of $g^{1/2}$ (§7.1); **imaginary ladder** log-spaced from $\max(E_g,4\eta)$ to $\max(16\ \mathrm{eV},\omega_{\mathrm{pl}}+3.5\ \mathrm{eV})$ (§7.1); and **infinity** supplying $M_1,M_3$. Widening `[gw] sigma_omega_range` expands both $\Omega_R$ (more line supports) and the $(\omega_{\max}-\omega_{\min})/\eta$ minimax real-time node count controlling $\Sigma$ runtime ([Time–frequency §2.3](time-frequency.md#sampling-count)).

<figure class="flowchart" markdown>
[![Supports of the tangential W model in the complex frequency plane](../assets/figures/theory-tangential-supports.png)](../assets/figures/theory-tangential-supports.png)
<figcaption><strong>Fig. 5.1.</strong> Production supports for Si (4×4×4 $\bk$, $\eta=0.25$ eV, 4+4 QP bands): filled circles enter the pencil, open circles are held checks, dotted line marks $\omega_{\mathrm{pl}}$, and (b) splits $g^{1/2}$ area equally.</figcaption>
</figure>

## <span class="n">6</span> Poles in time {: #time }

### <span class="n">6.1</span> Synthesis at the Σ time nodes {: #sig-synth }

`gw.mpa.sigma.synthesize_tangential_parents`
{: .in-code }

On each $\Sigma$ product window ([Time–frequency §4](time-frequency.md#windows)), $W^c_\bq(\pm t_\ell)$ is synthesized across all poles $j\in P$ in one GEMM ($O(N_\mu^2|P|)$) and multiplied by $G^{\gtrless}_\bR$ once per node (Fig. G9b). $\Sigma$ runtime therefore scales directly with the crossing-window minimax real-time node count, set by $(\omega_{\max}-\omega_{\min})/\eta$ (`sigma_omega_range` span over `broadening`):

$$ W^c_\bq(\mu,\nu;\pm t_\ell)=-i\sum_{j\in P}b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\,e^{-i\Omega_{j\bq}t_\ell},\qquad \Sigma^c_\bR(\br_\mu,\br_\nu;\pm t_\ell)=i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;\pm t_\ell)\,W^c_\bR(\mu,\nu;\pm t_\ell) \tag{6.1} $$

<figure class="flowchart" markdown>
[![The tangential W model in the self-energy](../assets/figures/g9b.png)](../assets/figures/g9b.png)
<figcaption><strong>Fig. G9b.</strong> $\Sigma$ from tangential $W$: synthesize $W^c_\bq(\pm t_\ell)$ per node, multiply with $G^{\gtrless}$ in $\bR$, fold to frequency (Fig. G4), and save $W_\bq(0)$ for BSE.</figcaption>
</figure>

### <span class="n">6.2</span> χ⁰ at the supports {: #bank-times }

`minimax.response_group_rules`
{: .in-code }

One shared Hankel-derived complex-time set ($\mathrm{Re}\,t_i\ge 0$, [Time–frequency §5](time-frequency.md#response)) fits every support pole $p\in\{z_a,-\bar z_a\}$ and its square simultaneously so one $G\cdot G$ pass produces all $\chi^0(z_a)$ and $\partial_s\chi^0(z_a)$:

$$ \frac{1}{\Delta-p}\approx\sum_ic_i(p)\,e^{-(\Delta-\Delta_r)t_i},\qquad \frac{1}{(\Delta-p)^2}\approx\sum_ic'_i(p)\,e^{-(\Delta-\Delta_r)t_i},\qquad \mathrm{Re}\,t_i\ge 0 \tag{6.2} $$

### <span class="n">6.3</span> Bank accuracy {: #bank-accuracy }

`gw.response_bank.response_quadrature`
{: .in-code }

$$ \mathrm{Im}\,p\,\max_\Delta\Big|\sum_ic_i(p)\,e^{-(\Delta-\Delta_r)t_i}-\frac{1}{\Delta-p}\Big|\le\frac{\epsilon_{\mathrm{bank}}}{2A},\qquad \mathrm{Im}\,p\sum_i|c_i(p)|\le 5000 \tag{6.3} $$

with $\epsilon_{\mathrm{bank}}=10^{-8}$ (`production`) or $10^{-7}$ (`relaxed`), occupation amplitude $A\ge 1$ (under smearing $\Delta_r=0$, $\mathrm{Re}\,t_i\le\beta$; else $\Delta_r=\Delta_{\min}$), and up to 192 imaginary retry nodes before halving. If a single support still fails (typically $\mathrm{Re}\,z/\mathrm{Im}\,z\gtrsim 26$, e.g. >67 eV at $h=2.6$ eV), narrow `sigma_omega_range`, raise the line height in `[expert] sigma_w_support_sites_ev`, or set `sigma_w_accuracy = "relaxed"`.

---

## <span class="n">7</span> Reference: the construction as implemented {: #construction }

<figure class="flowchart" markdown>
[![Tangential W model of the screened interaction](../assets/figures/g9.png)](../assets/figures/g9.png)
<figcaption><strong>Fig. G9.</strong> Stage 1: sample $W^c,\partial_sW^c$ on line and imaginary supports. Stage 2: project onto $Q_a$ and $M_1,M_3$ into $(\mathbb H,\mathbb G)$. Stage 3: whiten and diagonalize to $(\Omega_{j\bq}, b_{j\bq})$.</figcaption>
</figure>

### <span class="n">7.1</span> Supports, tiers and bank moments {: #sup-line }

`gw.tangential_recipe.support_rule_line_sites` · `gw.tangential_recipe.imaginary_sample_count` · `gw.response_bank.produce_sample_bank`
{: .in-code }

<span id="sup-imag"></span><span id="sup-held"></span><span id="bank"></span>Line sites divide $g(\omega)^{1/2}$ equally over requested states (±5 eV pad, $\epsilon=10^{-3}$, clamped to $\ge 18$ fitted / $\le 40$ total including 4 held midpoint checks); imaginary sites run geometrically from $u_{\min}=\max(E_g,4\eta)$ to $u_{\max}=\max(16\ \mathrm{eV},\omega_{\mathrm{pl}}+3.5\ \mathrm{eV})$ ($n_e$ within 15 eV of $E_F$):

$$ z_a=\omega_a+ih,\quad g(\omega)=\sum_{E}\sum_{m\bk:\ E_{m\bk}\text{ betw. }E_F,E}\frac{\eta/\pi}{(\omega-|E-E_{m\bk}|)^2+\eta^2},\quad n_{\mathrm{line}}=\max\!\Big(18-n_{\mathrm{im}},\min\Big(\Big\lceil\frac{(\Omega_R-h)\ln(4/\epsilon)}{\pi h}\Big\rceil,40-n_{\mathrm{im}}-n_{\mathrm{held}}\Big)\Big) \tag{7.1} $$

$$ z_a=iu_a,\quad u_a=u_{\min}\Big(\frac{u_{\max}}{u_{\min}}\Big)^{a/(n_{\mathrm{im}}-1)},\quad n_{\mathrm{im}}=\max\!\Big(2,\mathrm{round}\Big[\frac{\ln(4\kappa)\ln(4/\epsilon)}{\pi^2}\Big]\Big),\quad \kappa=\frac{\omega_{\mathrm{pl}}+3.5\ \mathrm{eV}}{u_{\min}} \tag{7.2} $$

Accuracy tiers (`[expert] sigma_w_accuracy`): `production` (default, (7.1)–(7.2)), `compact` / `compact_narrow` (occupation-aware subset: 1.5–3.3 meV mean error vs. CD in Si/MgO/diamond at 0.25 eV; 0.33 meV at 0.05 eV in Si), `optical` (default `sigma_w_qp_window_ev = "-2.5:2.5"`, auto-routes to `ordered_optical` under broken TRS for one-shot RPA with `head_correction = "off"`: 3–4 meV MAE vs. CD across AgI/TlBr/Fe/Ni), and `relaxed` (8 line + 2 imag, `1e-7` bank, `5e-4` default $\Sigma$ eps). `[expert] sigma_w_support_sites_ev = "<line> | <imag> [| <height>]"` overrides both ladders.

Each support computes $W^c$ and $\partial_sW^c$ in one Dyson solve, while $M_1,M_3$ come from `number_bands_chi` band sums:

$$ W_\bq(z_a)=\big[1-V_\bq\chi^0_\bq(z_a)\big]^{-1}V_\bq,\qquad W^c_\bq(z_a)=W_\bq(z_a)-V_\bq,\qquad \partial_sW^c_\bq(z_a)=W_\bq(z_a)\,\partial_s\chi^0_\bq(z_a)\,W_\bq(z_a) \tag{7.3} $$

$$ 2M_1=V_\bq X_2V_\bq,\qquad 2M_3=V_\bq X_4V_\bq+V_\bq X_2V_\bq X_2V_\bq,\qquad X_{2p}=\sum_{\bk,mn}f_{m\bk-\bq}(1-f_{n\bk})\,2\Delta_{mn}^{2p-1}M_{mn}M_{mn}^\dagger \tag{7.4} $$

### <span class="n">7.5</span> Directions and broken time reversal {: #pen-directions }

`gw.tangential_directions._select` · `gw.tangential_pencil.assemble_ordered_tangential_pencil`
{: .in-code }

<span id="pencil"></span>Probe blocks $Q_a$ (multiplet-closed at $10^{-6}$) take right singular vectors above $10^{-3}\sigma_{\max}$ ($\le\lceil N_\mu/16\rceil$) on the line (plus free conjugate states at $\bar s_a$), leading $\lceil N_\mu/4\rceil$ eigenvectors of $-\mathrm{Re}\,W^c(iu_a)$ on the imaginary axis, and leading $\lceil N_\mu/8\rceil$ eigenvectors of $M_1$ at $\infty$.

### <span class="n">7.7</span> Broken time reversal {: #pen-ordered }

Under broken TRS, a linear pencil in $z$ keeps indefinite metric $\mathbb G=U^\dagger\sigma U$ (rank cut $10^{-7}$), mirrors $-z,-\bar z$ from $-\bq$, adds $M_0\dots M_3$, and stores only positive poles per $\bq$ so $W_\bq(z)=W_{-\bq}(-z)^{\mathsf T}$ holds by storage:

$$ W_\bq(z)-V_\bq=\sum_{j\in\bq}\frac{b_jb_j^\dagger}{z-\Omega_j}-\sum_{k\in-\bq}\frac{\bar b_k\,b_k^{\mathsf T}}{z+\Omega_k} \tag{7.5} $$

### <span class="n">7.9</span> Pole count, verification and QSGW {: #ritz-count }

`gw.tangential_reduction.reduce_tangential_pencil` · `gw.tangential_gates` · `gw.tangential_recipe._held_line_sites`
{: .in-code }

<span id="ritz"></span><span id="ritz-gates"></span><span id="bank-sc"></span>Diagonally equilibrated $\mathbb G$ is truncated to its rank budget, whitened via Newton–Schulz ($Z^\dagger\mathbb GZ=I$), and diagonalized on $\mathrm{Re}(Z^\dagger\mathbb HZ)$ (default $K_\bq\le N_\mu$ gives ~5 meV QP error vs. CD on Si, 0.80 meV at $1.8N_\mu$, 0.29 meV uncapped):

$$ K_\bq=\min\Big(\#\big\{\gamma>10^{-8}\gamma_{\max}\big\},\ N_\mu\Big) \tag{7.6} $$

Every model is verified for passivity (7.7), Gram positivity ($\ge -10^{-7}$), retained-subspace moments ($10^{-10}$), finite positive poles, zero-Ritz drop ($\Omega^2\le 10^{-6}$ Ry² weight $\le 10^{-6}$), and transpose reciprocity ($10^{-8}$) before storage (failures stop the run):

$$ 0\ \preceq\ -\mathrm{Re}\big[V_\bq^{-1/2}\,W^c_\bq(i\eta)\,V_\bq^{-1/2}\big]\ \preceq\ I \tag{7.7} $$

In QSGW, line sites stay fixed across maps unless a site moves by $>\max(3\ \mathrm{meV}, 0.1\times\text{SC residual})$ (`line_site_replan`), and bank time rules are reused while intervals stay covered (else rebuilt with a 4 eV pad).

## <span class="n">8</span> Input file, static W(0) and outputs {: #keys }

`gw.tangential_screening.screen_tangential_poles` · `gw.mpa.sigma.tangential_static_wc`
{: .in-code }

<span id="model-select"></span><span id="sig-static"></span><span id="keys-list"></span><span id="keys-recipe"></span><span id="keys-out"></span>Select `frequency_dependence = "tangential"` in `[gw]` (<span class="status production">Production</span> for insulators, metals, and broken TRS; [GW keywords](../drivers/gw/keywords.md#frequency_dependence); `[gw] restart = "auto"` reuses one-shot models, [restart](../drivers/gw/keywords.md#restart)):

```toml
[gw]
calculation          = "g0w0"        # or "qsgw"
frequency_dependence = "tangential"
nval                 = 4
ncond                = 4
sigma_omega_range    = [-10.0, 10.0]
broadening           = 0.25
```

Low-level controls (`sigma_w_accuracy`, `sigma_w_qp_window_ev`, `sigma_w_support_sites_ev`, `sigma_quadrature_eps`, `write_poles`, `write_w`, `linalg`, `memory_per_device_gb`) go in `[expert]` (unused MPA or disabled head-fit keys raise an error). With `write_restart_tensors = true`, **one-shot scalar (1c) and two-component (2c)** runs perform one extra static $\chi^0$ + Dyson solve (`gw.screening.restart_static_w`) writing both `W0_qmunu` and [`W0_lr`](w-range-splitting.md#writers) for fine-grid BSE; QSGW and 4c runs store $V_\bq+W^c_\bq(0)$ without `W0_lr`, and metals skip `W0_qmunu`.

Recipe `shared_real_pole_v1_r5` (`production` / `relaxed`): $h=\max(2.6\ \mathrm{eV},4\eta)$, $g^{1/2}$ quantiles, ±5 eV pad, clamp 18–40 (8+2 relaxed), line cutoff $10^{-3}$ ($10^{-2}$), widths $1/16, 1/4, 1/8$ (none, $1/8, 1/16$), $K_\bq\le N_\mu$, Gram cut $10^{-8}$ ($10^{-7}$ ordered), $\epsilon_{\mathrm{bank}}=10^{-8}$ ($10^{-7}$).

Outputs under `tmp/mpa/` (`<label>` = `oneshot` or `sc_NNNN`): `<label>_tangential/model.h5` (schema `lorrax.tangential.v1`, storing $\sqrt{2\Omega_{j\bq}}b_{j\bq}$, $\Omega^2_{j\bq}$, `K`, `header_json`), `*_receipt.json`, scratch `bank.h5`, and optional `<label>_{poles,w}.h5`.

## <span class="n">9</span> Background on model reduction {: #background }

<span id="red-methods"></span><span id="red-small"></span>Unlike Lanczos–Haydock (needing explicit $H$-products) or balanced truncation (full-space Lyapunov solves), the Loewner framework [6–8] builds a rational Krylov projection from samples alone without nonlinear fitting (cf. AAA [9]) while preserving real poles, positive residues, and exact $M_1,M_3$. Because $\Sigma$ smooths $W^c$ on scale $\eta$, off-axis rational error decays geometrically [10, 11] independent of $N_t$, so $K_\bq\le N_\mu$ captures the spectral measure to a few meV.

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $M_{mn\bk\bq}, \phi, H_\bq, \sigma$; $s, C_\bq, F$ | pair density, potential, RPA Hamiltonian (1.3); $z^2$, Casida form (2.2) |
| $b_{j\bq}, \Omega_{j\bq}, K_\bq$; $M_1, M_3, X_{2p}$ | residue factors (stored $\sqrt{2\Omega}\,b$), poles, count; high-frequency moments |
| $\mathbb L, \mathbb L_s, \mathbb G, \mathbb H, \mathbb W$; $z_a, Q_a, h, g, \Omega_R$ | Loewner/Hermitian pencil matrices; supports, directions, line height, reach |
| $\eta, \epsilon_{\mathrm{bank}}, \gamma$ | `[gw] broadening`, bank tolerance, equilibrated $\mathbb G$ eigenvalues |

## References {: #refs }

1. L. Hedin, Phys. Rev. 139, A796 (1965).
2. M. E. Casida, in *Recent Advances in Density Functional Methods, Part I* (World Scientific, 1995), p. 155.
3. M. Grüning, A. Marini and X. Gonze, Comput. Mater. Sci. 50, 2148 (2011).
4. M. Shao *et al.*, SIAM J. Matrix Anal. Appl. 39, 683 (2018).
5. A. C. Antoulas, C. A. Beattie and S. Gugercin, *Interpolatory Methods for Model Reduction* (SIAM, 2020).
6. A. J. Mayo and A. C. Antoulas, Linear Algebra Appl. 425, 634 (2007).
7. K. Gallivan, A. Vandendorpe and P. Van Dooren, SIAM J. Matrix Anal. Appl. 26, 328 (2004).
8. A. Ruhe, Linear Algebra Appl. 58, 391 (1984).
9. Y. Nakatsukasa, O. Sète and L. N. Trefethen, SIAM J. Sci. Comput. 40, A1494 (2018).
10. S. Güttel, GAMM-Mitt. 36, 8 (2013).
11. S. Massei and L. Robol, BIT Numer. Math. 61, 237 (2021).
12. J. Fei, C.-N. Yeh and E. Gull, Phys. Rev. Lett. 126, 056402 (2021).
