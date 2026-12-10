# Time–frequency transforms

How LORRAX evaluates the frequency convolutions of $\chi^0$ and $\Sigma$ as compact sums over complex time nodes, and how those rules are certified.
{: .page-summary }

<div class="section-cards"></div>

## <span class="n">1</span> Frequency convolutions in GW {: #convolutions }

Moving GW frequency convolutions into time turns $O(N^4)$ band-pair sums into $O(N^3)$ products on a small set of certified nodes.
{: .intro }

### <span class="n">1.1</span> Canonical convolutions and plane-wave cost {: #conv-freq }

<span id="conv-cost"></span>Omitting spin factors and $1/N_k$ weights, $\chi^0$ and $\Sigma$ are convolutions of $G$ and $W$ [1] (both sums of simple poles, [Frequency treatments §1.2](frequency-treatments.md#frame-poles)):

$$ \chi^0_\bq(\br,\br';\omega)=-i\sum_\bk\int\frac{d\omega'}{2\pi}\,G_{\bk+\bq}(\br,\br';\omega+\omega')\,G_{\bk}(\br',\br;\omega'),\qquad \Sigma_\bk(\br,\br';\omega)=i\sum_\bq\int\frac{d\omega'}{2\pi}\,e^{i\omega'0^+}\,G_{\bk-\bq}(\br,\br';\omega+\omega')\,W_\bq(\br,\br';\omega') \tag{1.1} $$

$$ G_\bk(\br,\br';\omega)=\sum_n\psi_{n\bk}(\br)\left[\frac{f_{n\bk}}{\omega-E_{n\bk}-i0^+}+\frac{1-f_{n\bk}}{\omega-E_{n\bk}+i0^+}\right]\psi^*_{n\bk}(\br') \tag{1.2} $$

$$ W^c_\bq(\br,\br';\omega)=\sum_jb_{j\bq}(\br)\left[\frac{1}{\omega-\Omega_{j\bq}+i0^+}-\frac{1}{\omega+\Omega_{j\bq}-i0^+}\right]b^*_{j\bq}(\br') \tag{1.3} $$

Evaluating (1.1) by residues yields $O(N^4)$ explicit sums over band pairs ($\Delta_{mn}=E_{n\bk+\bq}-E_{m\bk}$) and state–pole pairs:

$$ \chi^0_\bq(\br,\br';\omega)=\sum_{\bk mn}\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br)\left[\frac{f_{m\bk}-f_{n\bk+\bq}}{\omega-\Delta_{mn}+i0^+\,\mathrm{sgn}\,\Delta_{mn}}\right]\psi^*_{n\bk+\bq}(\br')\,\psi_{m\bk}(\br') \tag{1.4} $$

$$ \Sigma^c_\bk(\br,\br';\omega)=\sum_{\bq mj}\psi_{m\bk-\bq}(\br)\,b_{j\bq}(\br)\left[\frac{f_m}{\omega-E_m+\Omega_j-i0^+}+\frac{1-f_m}{\omega-E_m-\Omega_j+i0^+}\right]b^*_{j\bq}(\br')\,\psi^*_{m\bk-\bq}(\br') \tag{1.5} $$

### <span class="n">1.3</span> Products in time {: #conv-time }

`gw.greens_function_kernel.build_G_tau`
{: .in-code }

Fourier transforming to time factorizes $e^{-i(E_c-E_v)t}=e^{-iE_ct}e^{+iE_vt}$ ($G=G^{\gtrless}$ for $t\gtrless 0$), reducing each convolution to an equal-time product evaluated on $N_\mu$ ISDF points with FFTs over $\bk$ ($O(N_\tau N_kN_\mu^2(N_c+N_v+\log N_k))$, cubic in $N$ [3, 6]):

$$ G^>_\bk(\br,\br';t)=-i\sum_{c}\psi_{c\bk}(\br)\,\psi^*_{c\bk}(\br')\,e^{-iE_{c\bk}t},\qquad G^<_\bk(\br,\br';t)=+i\sum_{v}\psi_{v\bk}(\br)\,\psi^*_{v\bk}(\br')\,e^{-iE_{v\bk}t} \tag{1.6} $$

$$ \chi^0_\bq(\br,\br';t)=-i\sum_\bk G^{\gtrless}_{\bk+\bq}(\br,\br';t)\,G^{\lessgtr}_{\bk}(\br',\br;-t),\qquad \Sigma^c_\bk(\br,\br';t)=i\sum_\bq G^{\gtrless}_{\bk-\bq}(\br,\br';t)\,W^c_\bq(\br,\br';t),\qquad t\gtrless 0 \tag{1.7} $$

$$ X(\omega)=\int dt\,e^{i\omega t}\,X(t)\;\approx\;\sum_i w_i(\omega)\,X(t_i) \tag{1.8} $$

## <span class="n">2</span> The problem {: #problem }

<span id="poles"></span><span id="imag-time"></span>Converged band sums span hundreds of eV (Fig. 2.1), while QP energies are read only near $E_F$. Conventional space-time GW codes work on the imaginary axis $t=-i\tau$ (Fig. 2.2b) and analytically continue $\Sigma(i\omega)$ [3–7]. LORRAX uses imaginary/complex times for $\chi^0$, models $W^c$ by poles, and integrates $\Sigma$ directly on the broadened real axis without continuation.

<figure class="flowchart" markdown>
[![The single-particle spectrum of Si](../assets/figures/theory-timefreq-si-spectrum.png)](../assets/figures/theory-timefreq-si-spectrum.png)
<figcaption><strong>Fig. 2.1.</strong> All 537 bands of Si (25 Ry, 4×4×4 $\bk$) relative to midgap $E_F$: the band sum reaches 320 eV, while QP reads stay inside ±10 eV.</figcaption>
</figure>

### <span class="n">2.3</span> Real-axis broadening and node scaling {: #broadening }

<span id="sampling-count"></span><span id="constraints"></span>Applying `[gw] broadening` $\eta$ (default 0.25 eV) once in $\Sigma$ damps real-time oscillations as $e^{-\eta t}$ (Figs. 2.2–2.3). Resolving bandwidth $B$ to tolerance $\varepsilon$ requires horizon $T=\ln(1/\varepsilon)/\eta$ and step $\Delta t\le 2\pi/B$ (equivalently frequency step $h\le 2\pi\eta/\ln(1/\varepsilon)$ from trapezoid aliasing [9]):

$$ N\approx\frac{T}{\Delta t}=\frac{B}{\eta}\cdot\frac{\ln(1/\varepsilon)}{2\pi} \tag{2.1} $$

At $\eta=0.25$ eV and $\varepsilon=10^{-4}$, a uniform grid takes ~2200 nodes across a 370 eV branch [10, 12], versus ~117 for a ±10 eV window. On LORRAX's crossing windows (§4), the **minimax real-time node count scales with $(\omega_{\max}-\omega_{\min})/\eta$** — the `[gw] sigma_omega_range` span divided by `[gw] broadening` — and directly governs $\Sigma$ runtime.

<figure class="flowchart" markdown>
[![The poles of G and the three prescriptions in time](../assets/figures/theory-timefreq-prescriptions.png)](../assets/figures/theory-timefreq-prescriptions.png)
<figcaption><strong>Fig. 2.2.</strong> (a) Poles of $G$ shifted by $\eta$. (b)–(d) Time behavior on the imaginary, broadened real ($E=8$ eV, $\eta=1$ eV), and exact real axes.</figcaption>
</figure>

<figure class="flowchart" markdown>
[![A model self-energy at three broadenings](../assets/figures/theory-timefreq-broadening.png)](../assets/figures/theory-timefreq-broadening.png)
<figcaption><strong>Fig. 2.3.</strong> Model $\Sigma^c(\omega)$ for Si VBM at $\eta=0.05$, $0.25$, and $1$ eV.</figcaption>
</figure>

### <span class="n">2.5</span> Product-window splitting {: #approach }

Terms in $G^>(t)W^c(t)$ with $E_m+\Omega_j$ inside `sigma_omega_range` cross $\mathrm{Re}\,d=0$ (**resonant**, decaying only at $\eta$); all other terms keep one sign of $\mathrm{Re}\,d$ (**sign-definite**, decaying exponentially after time rotation, Fig. 2.4). Splitting states and poles into "low" and "high" keeps every window a Cartesian product $G_w\cdot W^c_w$ so only the resonant square pays the $(\omega_{\max}-\omega_{\min})/\eta$ cost:

$$ G^>(t)\,W^c(t)=\underbrace{G^>_{\mathrm{low}}(t)\,W^c_{\mathrm{low}}(t)}_{\text{resonant window}}+\underbrace{G^>_{\mathrm{high}}(t)\,W^c_{\mathrm{low}}(t)}_{\text{state tail, sign-definite}}+\underbrace{G^>(t)\,W^c_{\mathrm{high}}(t)}_{\text{pole tail, sign-definite}} \tag{2.2} $$

$$ \Sigma^c(\omega)\approx\sum_{\text{windows }w}\ \sum_i w^{(w)}_i(\omega)\,G^>_w\big(t^{(w)}_i\big)\,W^c_w\big(t^{(w)}_i\big) \tag{2.3} $$

<figure class="flowchart" markdown>
[![Resonant and sign-definite terms of Σ](../assets/figures/theory-timefreq-crossing.png)](../assets/figures/theory-timefreq-crossing.png)
<figcaption><strong>Fig. 2.4.</strong> Empty-state branch of $\Sigma$: (a) resonant terms crossing zero in the read window (red) vs. sign-definite terms (grey); (b) $\eta$-damped oscillation vs. rotated-time decay.</figcaption>
</figure>

## <span class="n">3</span> Fitting a family of exponentials {: #exponentials }

`minimax.levelled.noncrossing_levelled`
{: .in-code }

<span id="exp-decays"></span><span id="frame-node"></span><span id="exp-generic"></span><span id="exp-minimax"></span>Rotated-time decays $e^{-xt}$ span $[x_{\min},x_{\max}]$ with ratio $R=x_{\max}/x_{\min}$ ($10^2$–$10^4$ for $\chi^0$). Approximating $1/x$ by an exponential sum factorizes each node into one $G\cdot G$ product (Fig. 3.1). On $[1,100]$ eV at $\varepsilon_\chi=10^{-6}$ Ry⁻¹, the minimax rule takes 11 nodes (growing as $\ln R\cdot\ln(1/\varepsilon)$, evenly spaced in $\ln t$, [5, 7, 8]) vs. ~70 for Gauss–Legendre and >1000 for uniform grids (Figs. 3.2–3.3):

$$ \frac1x=\int_0^\infty e^{-xt}\,dt\;\approx\;\sum_{i=1}^{N}w_i\,e^{-xt_i},\qquad x_{\min}\le x\le x_{\max} \tag{3.1} $$

$$ \min_{\{t_i,\,w_i\}}\ \max_{x_{\min}\le x\le x_{\max}}\ \Big|\sum_{i=1}^{N}w_i\,e^{-xt_i}-\frac1x\Big| \tag{3.2} $$

<figure class="flowchart" markdown>
[![The time–frequency transform as a sum of exponentials](../assets/figures/theory-timefreq-transform.png)](../assets/figures/theory-timefreq-transform.png)
<figcaption><strong>Fig. 3.1.</strong> (a) $1/x$ on $[1,100]$ eV approximated by 4 weighted exponentials; (b) 4-node and 11-node minimax nodes on a log time axis.</figcaption>
</figure>

<figure class="flowchart" markdown>
[![Error of the minimax rule and generic rules](../assets/figures/theory-timefreq-laplace-error.png)](../assets/figures/theory-timefreq-laplace-error.png)
<figcaption><strong>Fig. 3.2.</strong> Error on $[1,100]$ eV: (a) 11-node error vs. $x$; (b) max error vs. $N$ (dotted line: $\varepsilon_\chi=10^{-6}$ Ry⁻¹).</figcaption>
</figure>

<figure class="flowchart" markdown>
[![Exponential decays on a log time axis](../assets/figures/theory-timefreq-exponentials.png)](../assets/figures/theory-timefreq-exponentials.png)
<figcaption><strong>Fig. 3.3.</strong> Each decay $e^{-xt}$ is a shifted bump in $\ln t$ at $t=1/x$, spaced evenly across decades by minimax nodes.</figcaption>
</figure>

## <span class="n">4</span> The self-energy transform {: #windows }

`minimax.analytic_box_rule` · `gw.sigma_box_plan._state_products`
{: .in-code }

<span id="win-kinds"></span><span id="win-products"></span><span id="win-currency"></span>On sign-definite windows, rotated time turns every term into a pure decay covered by ~8–12 sector-rule nodes (Fig. 4.1a). On near-resonance windows (Fig. 4.1b–c), LORRAX bends the contour slightly below the real time axis so node count follows only the narrow read-side width $(\omega_{\max}-\omega_{\min})/\eta$ — the `[gw] sigma_omega_range` span over `[gw] broadening` — taking 110 nodes instead of ~2200 and directly driving $\Sigma$ runtime. Splitting each causal branch into Cartesian product windows with margin $1.5\,\eta$ (Fig. 4.2, cf. [11]) guarantees relative error $\varepsilon_\Sigma$ on distant terms rather than peak-relative $\varepsilon_\Sigma|d|/\eta$ (Fig. 4.3), using 129 total nodes vs. ~4500 for composite Gauss–Legendre (Fig. 4.4).

<figure class="flowchart" markdown>
[![Denominators near and far from resonance](../assets/figures/theory-timefreq-sigma-kinds.png)](../assets/figures/theory-timefreq-sigma-kinds.png)
<figcaption><strong>Fig. 4.1.</strong> (a) Sign-definite window ($[-112,-1]$ eV): 8 nodes. (b)–(c) Near-resonance window ($[-21,+9]$ eV): 110 nodes on the bent contour ($\eta=0.25$ eV, $\varepsilon_\Sigma=10^{-4}$).</figcaption>
</figure>

<figure class="flowchart" markdown>
[![Product windows of one branch of Σ](../assets/figures/theory-timefreq-windows.png)](../assets/figures/theory-timefreq-windows.png)
<figcaption><strong>Fig. 4.2.</strong> Empty-state branch at $\omega\ge E_F$ partitioned into three product windows; only the shaded region crosses $\mathrm{Re}\,d=0$.</figcaption>
</figure>

<figure class="flowchart" markdown>
[![The error each term is certified to](../assets/figures/theory-timefreq-windows-error.png)](../assets/figures/theory-timefreq-windows-error.png)
<figcaption><strong>Fig. 4.3.</strong> Relative error below resonance for the three-window partition vs. one global crossing window.</figcaption>
</figure>

<figure class="flowchart" markdown>
[![A near-resonance window: generic rule against LORRAX's rule](../assets/figures/theory-timefreq-sigma-error.png)](../assets/figures/theory-timefreq-sigma-error.png)
<figcaption><strong>Fig. 4.4.</strong> Peak-relative error vs. node count: LORRAX bent contour (110 / 187 nodes) vs. composite Gauss–Legendre (~300 / ~4500).</figcaption>
</figure>

## <span class="n">5</span> The response transform {: #response }

$\chi^0$ uses ~10 imaginary-time minimax nodes at $z=0$ (§7.1), one or two Laplace rules for PPM probes (§7.1), or one shared complex-time bank across all tangential supports ([Tangential W §6.2](tangential-w.md#bank-times), [Parallel algorithms §4](parallel-algorithms.md#par-time)).

---

## <span class="n">6</span> Reference: rules and keys {: #frame }

`gw.minimax_config.MinimaxConfig`
{: .in-code }

<span id="frame-keys"></span>Rules are built cold per run (never cached on disk across runs). $\Sigma$ windows read `[gw] broadening` (0.25 eV), `[gw] sigma_omega_range`, and `[expert] sigma_window_edge_factor` (1.5):

| Rule | Used for | Times | Accuracy key (`[expert]` unless noted) | Node cap |
|---|---|---|---|---|
| Minimax exponential (§7.1) | static $W(0)$ | imaginary | [`minimax_target_error`](../drivers/gw/keywords.md#minimax_target_error) ($10^{-6}$ Ry⁻¹, abs.) | [`minimax_max_nodes`](../drivers/gw/keywords.md#minimax_max_nodes) (64) |
| GN / HL probes (§7.1) | PPM at $i\omega_p$ or real $\omega_p$ | imaginary ($\pm$) | `minimax_target_error` (rel. GN / abs. HL) | 64 / `minimax_max_nodes` |
| Shared complex bank | tangential supports | complex | [`sigma_w_accuracy`](../drivers/gw/keywords.md#sigma_w_accuracy) (`"production"` $10^{-8}$, `"relaxed"` $10^{-7}$) | 192 / bank |
| Sector / bent-contour (§9) | every $\Sigma$ window | complex | [`sigma_quadrature_eps`](../drivers/gw/keywords.md#sigma_quadrature_eps) ($10^{-4}$; $5\times 10^{-4}$ relaxed) | none |

## <span class="n">7</span> Reference: χ⁰ rules at fixed frequencies {: #laplace }

### <span class="n">7.1</span> Static rule and PPM probes {: #static }

`gw.minimax_screening.solve_laplace_minimax_interval` · `gw.minimax_screening.build_imag_probe_response_rule` · `gw.minimax_screening.build_real_quadrature`
{: .in-code }

<span id="probes"></span><span id="probes-hl"></span>At $z=0$, $1/\Delta$ is fitted by (3.1)–(3.2) on $[\Delta_{\min},\Delta_{\max}]$ (failing `minimax_max_nodes` or encountering a gapless window on non-tangential routes stops with an error; use `frequency_dependence = "tangential"` on metals). At $z=i\omega_p$ (GN-PPM), elliptic-decay times project $\Delta/(\Delta^2+\omega_p^2)$ (plus the odd target under broken TRS) up to 64 nodes. For HL-GPP ($\omega_p>\Delta_{\max}$, TRS required), real-axis splitting applies two static $1/y$ rules (second at negated times):

$$ \frac{\Delta}{\Delta^2-\omega_p^2}=\frac{1/2}{\omega_p+\Delta}-\frac{1/2}{\omega_p-\Delta},\qquad \omega_p>\Delta_{\max} \tag{7.1} $$

## <span class="n">8</span> Reference: Σ windows {: #sigma-windows }

`gw.sigma_box_plan._state_products` · `gw.sigma_box_plan._accept_rule`
{: .in-code }

<span id="win-partition"></span><span id="win-constraints"></span>Each branch $(\omega\ge E_F,\ \omega<E_F)\times(\text{empty, occupied})$ splits at $a=f_e\eta$ and $\Lambda_h=\max|\omega|+a+\delta$ ($\delta\ge 0$ wrong-side excursion) into crossing (resonant $\le\Lambda_h$, state tail, pole tail) and non-crossing (bulk $>a$, $\le a$ tails) disjoint windows, bounding error without multiplying by window count:

$$ \lvert\delta\Sigma_n(\omega)\rvert\le\varepsilon_\Sigma\sum_{p\,\in\,\text{near}}\frac{\lvert M_{np}\rvert}{\eta}+\varepsilon_\Sigma\sum_{p\,\in\,\text{sign-definite}}\frac{\lvert M_{np}\rvert}{\lvert d_{np}\rvert} \tag{8.1} $$

Planning enforces 2% sign-preserving padding ($\le 30\%$ shift toward zero), factored exponential growth $\le e^{30}$, round-off amplification $\le 83.3=5\times 10^{-6}/6\times 10^{-8}$, and constant $(\eta,\varepsilon_\Sigma)$ across QSGW maps.

### <span class="n">8.3</span> Semicore windows {: #win-coarse }

`gw.qp_support.coarse_windows_plan`
{: .in-code }

On **every dynamic $\Sigma$ route** (`tangential`, `mpa`, `gn_ppm`, `hl_ppm`), excluded occupied semicore states run on coarse 5 eV windows (2.5 eV step, tolerance $\max(\varepsilon_\Sigma,3\times 10^{-3})$), overridable by non-overlapping `lo:hi:eta` triples in `[expert] sigma_omega_patches_ev`.

## <span class="n">9</span> Reference: Σ denominator rules {: #sigma-boxes }

`minimax.analytic_box_rule` · `minimax.crossing_nodes` · `minimax.sector_degree`
{: .in-code }

<span id="box-trapezoid"></span><span id="box-bent"></span><span id="box-sector"></span><span id="box-accept"></span>For $\mathrm{Im}\,d>0$ and $|\mathrm{Re}\,d|<B_0$, $1/d$ splits into a trapezoid sum plus decaying imaginary-axis remainders [9]:

$$ \frac1d=\frac{\pi}{B_0}\cot\frac{\pi d}{B_0}+\frac2{B_0}\int_0^\infty\frac{\sinh(td/B_0)}{e^t-1}\,dt,\qquad \frac{\pi}{B_0}\cot\frac{\pi d}{B_0}=-\frac{2\pi i}{B_0}\Big[\frac12+\sum_{k\ge 1}e^{ik(2\pi/B_0)d}\Big] \tag{9.1} $$

Crossing boxes place nodes on a bent contour at depth $4/(m\eta)$ (where $m$ is the narrow side in units of $\eta$, keeping growth $e^4<83.3$) plus two imaginary Gauss sets; sign-definite boxes use rotated elliptic times (§7.1) with degree from $\ln|d|$. Weights solve one boundary least-squares problem (ridge $0.05\,\varepsilon_\Sigma$) and pass when

$$ \sup_{d\in\partial\mathrm{box}}\rho(d)\,\Big\lvert Q(d)-\frac1d\Big\rvert\le\varepsilon_\Sigma,\qquad \sup_{d\in\partial\mathrm{box}}\rho(d)\sum_i\big\lvert w_ie^{it_id}\big\rvert\le 83.3,\qquad \rho=\begin{cases}\eta_{\min}&\text{near resonance}\\ \lvert d\rvert&\text{sign-definite}\end{cases} \tag{9.2} $$

Uncertified boxes stop in planning; accepted rules are reused within the run for enclosed boxes.

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $\eta$; $\varepsilon_\Sigma, \varepsilon_\chi$; $B, T, \Delta t, N_\tau$ | `[gw] broadening`; tolerances; bandwidth, horizon, step, node count |
| $\Delta, x\in[x_{\min},x_{\max}], R$; $t_i, w_i$ | transition/decay rate and ratio $x_{\max}/x_{\min}$; quadrature nodes and weights |
| $d, Q(d)$; $a, \delta, \Lambda_h$ | $\Sigma$ denominator and rule; state edge $f_e\eta$, excursion, pole edge |

## References {: #refs }

1. L. Hedin, Phys. Rev. 139, A796 (1965).
2. M. S. Hybertsen and S. G. Louie, Phys. Rev. B 34, 5390 (1986).
3. H. N. Rojas, R. W. Godby and R. J. Needs, Phys. Rev. Lett. 74, 1827 (1995).
4. D. Golze, M. Dvorak and P. Rinke, Front. Chem. 7, 377 (2019).
5. M. Kaltak, J. Klimeš and G. Kresse, J. Chem. Theory Comput. 10, 2498 (2014).
6. P. Liu, M. Kaltak, J. Klimeš and G. Kresse, Phys. Rev. B 94, 165109 (2016).
7. M. Azizi *et al.*, Phys. Rev. B 109, 245101 (2024).
8. D. Braess and W. Hackbusch, IMA J. Numer. Anal. 25, 685 (2005).
9. L. N. Trefethen and J. A. C. Weideman, SIAM Rev. 56, 385 (2014).
10. F. Hüser, T. Olsen and K. S. Thygesen, Phys. Rev. B 87, 235132 (2013).
11. M. Kim, G. J. Martyna and S. Ismail-Beigi, Phys. Rev. B 101, 035139 (2020).
12. D. A. Leon *et al.*, Phys. Rev. B 104, 115157 (2021).
