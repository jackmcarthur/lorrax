# Time–frequency transforms

How LORRAX evaluates the frequency convolutions of $\chi^0$ and $\Sigma$ as compact sums over certified complex time nodes, without analytic continuation.
{: .page-summary }

In the GW approximation, the independent-particle response $\chi^0$ and the self-energy $\Sigma$ are frequency convolutions of the Green's function $G$ and the screened interaction $W$. Evaluating them directly in frequency requires quartic sums over band pairs or state–pole pairs, whereas moving into time factorizes every energy denominator into a product of single-band sums and lowers the cost to $O(N^3)$. Rather than working purely on the imaginary axis and analytically continuing $\Sigma(i\omega)$, LORRAX samples $\chi^0$ with compact complex-time rules, represents $W^c$ by real poles, and evaluates $\Sigma^c$ directly on the broadened real frequency axis using product-window quadratures.

## Frequency convolutions and products in time {: #conv-cost }

Omitting spin factors and the $1/N_k$ grid weight, the canonical GW convolutions are [1]

$$
\chi^0_\bq(\br,\br';\omega) = -i\sum_\bk \int \frac{d\omega'}{2\pi}\,G_{\bk+\bq}(\br,\br';\omega+\omega')\,G_{\bk}(\br',\br;\omega'),
\qquad
\Sigma_\bk(\br,\br';\omega) = i\sum_\bq \int \frac{d\omega'}{2\pi}\,e^{i\omega'0^+}\,G_{\bk-\bq}(\br,\br';\omega+\omega')\,W_\bq(\br,\br';\omega').
$$

Both the time-ordered Green's function and every dynamic model of $W^c = W - V$ in LORRAX ([frequency treatments](frequency-treatments.md#frame-poles)) are sums of simple poles:

$$
G_\bk(\br,\br';\omega) = \sum_n \psi_{n\bk}(\br)\left[\frac{f_{n\bk}}{\omega - E_{n\bk} - i0^+} + \frac{1 - f_{n\bk}}{\omega - E_{n\bk} + i0^+}\right]\psi^*_{n\bk}(\br'),
$$

$$
W^c_\bq(\br,\br';\omega) = \sum_j b_{j\bq}(\br)\left[\frac{1}{\omega - \Omega_{j\bq} + i0^+} - \frac{1}{\omega + \Omega_{j\bq} - i0^+}\right]b^*_{j\bq}(\br').
$$

Evaluating the $\omega'$ integrals by residues yields explicit sums over band pairs with $\Delta_{mn} = E_{n\bk+\bq} - E_{m\bk}$ and over state–pole pairs, where $E_m = E_{m\bk-\bq}$, $f_m = f_{m\bk-\bq}$, and $\Omega_j = \Omega_{j\bq}$:

$$
\chi^0_\bq(\br,\br';\omega) = \sum_{\bk mn} \psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br)\left[\frac{f_{m\bk} - f_{n\bk+\bq}}{\omega - \Delta_{mn} + i0^+\,\mathrm{sgn}\,\Delta_{mn}}\right]\psi^*_{n\bk+\bq}(\br')\,\psi_{m\bk}(\br'),
$$

$$
\Sigma^c_\bk(\br,\br';\omega) = \sum_{\bq mj} \psi_{m\bk-\bq}(\br)\,b_{j\bq}(\br)\left[\frac{f_m}{\omega - E_m + \Omega_j - i0^+} + \frac{1 - f_m}{\omega - E_m - \Omega_j + i0^+}\right]b^*_{j\bq}(\br')\,\psi^*_{m\bk-\bq}(\br').
$$

Plane-wave codes evaluate these sums as written, and they are expensive. At a fixed $\bk$-grid, both the band counts and the basis size grow linearly with the number of atoms $N$, so assembling an $O(N^2)$ operator from $O(N^2)$ pairs costs $O(N^4)$ per frequency.

<span id="conv-time"></span>LORRAX instead transforms to time, where each convolution becomes a pointwise product that decouples conduction and valence bands. A frequency denominator $1/(\omega - E_c + E_v)$ couples the two states, whereas its counterpart in time factorizes, $e^{-i(E_c - E_v)t} = e^{-iE_c t} e^{+iE_v t}$, so the cost falls from $N_c N_v$ pairs per frequency to $N_c + N_v$ bands per time node. Splitting $G(t)$ into an empty branch for $t > 0$ and an occupied branch for $t < 0$,

$$
G^>_\bk(\br,\br';t) = -i\sum_{c} \psi_{c\bk}(\br)\,\psi^*_{c\bk}(\br')\,e^{-iE_{c\bk}t},
\qquad
G^<_\bk(\br,\br';t) = +i\sum_{v} \psi_{v\bk}(\br)\,\psi^*_{v\bk}(\br')\,e^{-iE_{v\bk}t},
$$

turns both convolutions into equal-time products evaluated on the $N_\mu$ ISDF points and convolved across $\bk$ by FFT:

$$
\chi^0_\bq(\br,\br';t) = -i\sum_\bk G^{\gtrless}_{\bk+\bq}(\br,\br';t)\,G^{\lessgtr}_{\bk}(\br',\br;-t),
\qquad
\Sigma^c_\bk(\br,\br';t) = i\sum_\bq G^{\gtrless}_{\bk-\bq}(\br,\br';t)\,W^c_\bq(\br,\br';t),
\qquad t \gtrless 0.
$$

With $N_\tau$ time nodes, the total cost is $O\big(N_\tau N_k N_\mu^2(N_c + N_v + \log N_k)\big)$, which is cubic in system size because $N_\tau$ depends only on the energy range and not on $N$ [3, 6]. Evaluating the frequency transform by quadrature,

$$
X(\omega) = \int dt\,e^{i\omega t}\,X(t) \approx \sum_i w_i(\omega)\,X(t_i),
$$

means that every node $t_i$ costs one equal-time product. The entire challenge is keeping $N_\tau$ small without losing real-axis accuracy.

## The real-axis sampling problem {: #broadening }

A converged band sum for $\Sigma$ spans hundreds of eV—for silicon with a 25 Ry basis, all 537 bands extend to 320 eV above midgap $E_F$ (Fig. 1)—yet quasiparticle energies are read only within a narrow window around $E_F$. Most low-scaling space-time GW codes work on the imaginary time axis $t = -i\tau$, where every contribution decays purely exponentially at rate $|E - E_F|$ [3, 5–7], and then analytically continue $\Sigma(i\omega)$ to the real axis with Padé approximants, which become less reliable away from $E_F$ [4]. LORRAX uses imaginary and complex times only for $\chi^0$, models $W^c$ by poles, and integrates $\Sigma$ directly on the real axis so that no analytic continuation is ever needed.

<figure class="flowchart" markdown>
[![The single-particle spectrum of Si](../assets/figures/theory-timefreq-si-spectrum.png)](../assets/figures/theory-timefreq-si-spectrum.png)
<figcaption><strong>Fig. 1.</strong> All 537 band energies of Si (25 Ry cutoff, 4×4×4 $\bk$ grid) measured from midgap $E_F$. The band sum reaches 320 eV, while quasiparticle energies are evaluated only inside the shaded ±10 eV region.</figcaption>
</figure>

On the exact real axis, $e^{-iEt}$ oscillates forever and the time integral does not converge. Introducing a finite broadening $\eta$ (`[gw] broadening`, default 0.25 eV), applied once inside $\Sigma$, moves every pole a distance $\eta$ off the real axis (Fig. 2a) and turns each pole of $\Sigma$ into a feature of width $\eta$ (Fig. 3). The three panels of Fig. 2 show how each prescription behaves in time: on the imaginary axis every contribution only decays, on the broadened real axis it oscillates and decays on the time scale $1/\eta$, and on the exact real axis it only oscillates.

<figure class="flowchart" markdown>
[![The poles of G and the three prescriptions in time](../assets/figures/theory-timefreq-prescriptions.png)](../assets/figures/theory-timefreq-prescriptions.png)
<figcaption><strong>Fig. 2.</strong> (a) Poles of $G$ shifted by $\eta$. (b)–(d) Time behavior on the imaginary axis, on the broadened real axis ($E = 8$ eV, $\eta = 1$ eV), and on the exact real axis.</figcaption>
</figure>

<figure class="flowchart" markdown>
[![A model self-energy at three broadenings](../assets/figures/theory-timefreq-broadening.png)](../assets/figures/theory-timefreq-broadening.png)
<figcaption><strong>Fig. 3.</strong> A model $\Sigma^c(\omega)$ for the Si valence-band maximum at broadenings $\eta = 0.05$, $0.25$, and $1$ eV.</figcaption>
</figure>

<span id="sampling-count"></span>On a uniform real-time grid, resolving a bandwidth $B$ to tolerance $\varepsilon$ requires a time horizon $T = \ln(1/\varepsilon)/\eta$—long enough for the envelope $e^{-\eta t}$ to fall below $\varepsilon$—and a time step $\Delta t \le 2\pi/B$ to prevent aliasing [9]. That sets the node count to

$$
N \approx \frac{T}{\Delta t} = \frac{B}{\eta}\cdot\frac{\ln(1/\varepsilon)}{2\pi}.
$$

At $\eta = 0.25$ eV and $\varepsilon = 10^{-4}$, a uniform real-time grid requires about 2200 nodes to cover the 370 eV span of a full $\Sigma$ branch [10, 12], compared with roughly 117 nodes across a ±10 eV read window. On LORRAX's crossing windows, the minimax real-time node count is governed by the ratio $(\omega_{\max} - \omega_{\min})/\eta$—the width of `[gw] sigma_omega_range` divided by `[gw] broadening`—and directly sets the runtime of the $\Sigma$ stage.

??? note "Derivation of the node count from the frequency side"
    The trapezoid rule with step $h$ for $\int f(\omega)\,d\omega$ incurs an aliasing error given by the Fourier transform of $f$ at times $2\pi k/h$ ($k \ne 0$) [9]. A Lorentzian peak of half-width $\eta$ transforms to $e^{-\eta|t|}$, so achieving error $\varepsilon$ requires $h \le 2\pi\eta/\ln(1/\varepsilon)$, and covering bandwidth $B$ at that spacing gives the same node count $N \approx (B/\eta)\ln(1/\varepsilon)/(2\pi)$.

To avoid paying for the entire 370 eV bandwidth at resolution $\eta$, LORRAX splits every term of $G^>(t)W^c(t)$ according to whether its denominator $d = \omega - (E_m + \Omega_j) + i\eta$ can cross zero inside `sigma_omega_range` (Fig. 4). Terms with $E_m + \Omega_j$ inside the read region are **resonant**: their real part changes sign and their time integral must be followed out to the decay time $1/\eta$. All higher terms keep one sign of $\mathrm{Re}\,d$ across every read frequency and are **sign-definite**, so rotating time off the real axis turns them into pure exponential decays that need only a handful of nodes.

<figure class="flowchart" markdown>
[![Resonant and sign-definite terms of Σ](../assets/figures/theory-timefreq-crossing.png)](../assets/figures/theory-timefreq-crossing.png)
<figcaption><strong>Fig. 4.</strong> Empty-state branch of $\Sigma$: (a) resonant terms whose denominator $d = \omega - (E + \Omega)$ crosses zero inside the read region (red) versus sign-definite terms that remain negative everywhere (grey); (b) $\eta$-damped oscillation on the real time axis versus rapid decay on the rotated time axis.</figcaption>
</figure>

Partitioning states and poles into "low" and "high" sets keeps every piece a Cartesian product of part of $G$ and part of $W^c$:

$$
G^>(t)\,W^c(t) = \underbrace{G^>_{\mathrm{low}}(t)\,W^c_{\mathrm{low}}(t)}_{\text{resonant window}} + \underbrace{G^>_{\mathrm{high}}(t)\,W^c_{\mathrm{low}}(t)}_{\text{state tail, sign-definite}} + \underbrace{G^>(t)\,W^c_{\mathrm{high}}(t)}_{\text{pole tail, sign-definite}},
$$

$$
\Sigma^c(\omega) \approx \sum_{\text{windows }w}\ \sum_i w^{(w)}_i(\omega)\,G^>_w\big(t^{(w)}_i\big)\,W^c_w\big(t^{(w)}_i\big).
$$

Because every window remains a product, each node still costs one equal-time contraction, and only the small resonant square pays the $(\omega_{\max} - \omega_{\min})/\eta$ cost.

## Exponential sums and minimax rules {: #exponentials }

Rotating time into the imaginary or complex plane turns sign-definite oscillations into decaying exponentials $e^{-xt}$ whose rates span a known interval $[x_{\min}, x_{\max}]$ with ratio $R = x_{\max}/x_{\min}$ (typically $10^2$ to $10^4$ for $\chi^0$). <span id="frame-node"></span>Because $1/x$ is the Laplace integral of $e^{-xt}$, replacing that integral by a short sum of weighted exponentials turns every denominator into a sum over time nodes (Fig. 5):

$$
\frac{1}{x} = \int_0^\infty e^{-xt}\,dt \approx \sum_{i=1}^{N} w_i\,e^{-xt_i}, \qquad x_{\min} \le x \le x_{\max}.
$$

For static $\chi^0$ at $z = 0$, where $x = \Delta = E_c - E_v$, each term factors as $e^{-\Delta t_i} = e^{-(E_c - E_c^{\min})t_i} e^{-(E_v^{\max} - E_v)t_i} e^{-E_g t_i}$, so each node is one $G^> \cdot G^<$ product.

<figure class="flowchart" markdown>
[![The time–frequency transform as a sum of exponentials](../assets/figures/theory-timefreq-transform.png)](../assets/figures/theory-timefreq-transform.png)
<figcaption><strong>Fig. 5.</strong> (a) Approximating $1/x$ on $[1, 100]$ eV by four weighted exponentials $w_i e^{-xt_i}$; by 8 or 11 nodes the sum is indistinguishable from $1/x$ at this scale. (b) Nodes and weights of the 4-node and 11-node minimax rules on a logarithmic time axis.</figcaption>
</figure>

Generic quadrature rules ignore the structure of this exponential family. A uniform grid needs step $\sim 1/x_{\max}$ and span $\sim \ln(1/\varepsilon)/x_{\min}$, scaling as $R\ln(1/\varepsilon)$, and even Gauss–Legendre grows as a power of $R$. On $[1, 100]$ eV at the default static $\chi^0$ tolerance $\varepsilon_\chi = 10^{-6}$ Ry⁻¹, a uniform grid needs over 1000 nodes and Gauss–Legendre takes about 70, whereas a minimax rule reaches the same accuracy in 11 nodes (Fig. 6).

<figure class="flowchart" markdown>
[![Error of the minimax rule and generic rules](../assets/figures/theory-timefreq-laplace-error.png)](../assets/figures/theory-timefreq-laplace-error.png)
<figcaption><strong>Fig. 6.</strong> Approximating $1/x$ on $[1, 100]$ eV: (a) error versus decay rate $x$ for 11-node rules; (b) largest error on the interval versus node count $N$, with the dotted line marking $\varepsilon_\chi = 10^{-6}$ Ry⁻¹.</figcaption>
</figure>

The minimax rule chooses nodes and weights to minimize the largest error across the interval [5, 7, 8],

$$
\min_{\{t_i,\,w_i\}}\ \max_{x_{\min} \le x \le x_{\max}}\ \Big|\sum_{i=1}^{N} w_i\,e^{-xt_i} - \frac{1}{x}\Big|,
$$

producing equal-height error ripples across $[x_{\min}, x_{\max}]$. Because the problem rescales to $[1, R]$, the node count grows only as $\ln R \cdot \ln(1/\varepsilon)$. The nodes are evenly spaced in $\ln t$, because each decay $e^{-xt}$ acts on the time scale $1/x$ and every decade of $x$ needs the same number of nodes (Fig. 7).

<figure class="flowchart" markdown>
[![Exponential decays on a log time axis](../assets/figures/theory-timefreq-exponentials.png)](../assets/figures/theory-timefreq-exponentials.png)
<figcaption><strong>Fig. 7.</strong> Per unit $\ln t$, the terms $e^{-xt}$ on $[1, 100]$ eV are identical bumps shifted to $t = 1/x$. The 11 minimax nodes spread evenly across decades in $\ln t$, whereas 11 uniform nodes crowd into the slow end.</figcaption>
</figure>

## Product windows and bent-contour rules for Σ {: #windows }

<span id="win-products"></span><span id="win-currency"></span>At a complex time $t = \sigma - i\tau$, each term of $\Sigma$ has magnitude $|e^{itd}| = e^{-\sigma\,\mathrm{Im}\,d + \tau\,\mathrm{Re}\,d}$. On sign-definite windows, rotating time turns every denominator into a pure decay covered by roughly 8 to 12 log-spaced sector-rule nodes placed directly from the box geometry (Fig. 8a). On near-resonance windows, $\mathrm{Re}\,d$ passes through zero, so any single straight rotation makes half the terms grow. LORRAX instead bends the time contour slightly below the real axis, where the wide high-energy tail already decays rapidly, and adds a few nodes along the imaginary axis (Fig. 8b–c). As a result, the node count follows only the narrow read-side width $(\omega_{\max} - \omega_{\min})/\eta$—taking 110 nodes rather than ~2200 for the Si example.

<figure class="flowchart" markdown>
[![Denominators near and far from resonance](../assets/figures/theory-timefreq-sigma-kinds.png)](../assets/figures/theory-timefreq-sigma-kinds.png)
<figcaption><strong>Fig. 8.</strong> (a) A sign-definite window ($\mathrm{Re}\,d \in [-112, -1]$ eV) takes 8 rotated-time nodes. (b)–(c) A near-resonance window ($\mathrm{Re}\,d \in [-21, +9]$ eV) takes 110 nodes on LORRAX's bent contour at $\eta = 0.25$ eV and $\varepsilon_\Sigma = 10^{-4}$.</figcaption>
</figure>

LORRAX partitions each of the four causal branches—$(\omega \ge E_F, \omega < E_F) \times (\text{empty, occupied})$—into at most four disjoint Cartesian product windows using a state margin $a = f_e\eta$ set by `[expert] sigma_window_edge_factor = 1.5` (Fig. 9; cf. [11]). Measure energies from $E_F$ in each branch's direction, with wrong-side excursion $\delta \ge 0$ (zero on an insulator) and pole edge $\Lambda_h = \max|\omega| + a + \delta$ per frequency half. On a crossing branch, states and poles up to $\Lambda_h$ form the resonant square, while higher states and higher poles split into two sign-definite tails. On a non-crossing branch, bulk states past $a$ form one sign-definite window, leaving only states within $a$ of $E_F$ to be split.

<figure class="flowchart" markdown>
[![Product windows of one branch of Σ](../assets/figures/theory-timefreq-windows.png)](../assets/figures/theory-timefreq-windows.png)
<figcaption><strong>Fig. 9.</strong> Empty-state branch at $\omega \ge E_F$ partitioned into three product windows; only the shaded lower-left corner contains denominators where $\mathrm{Re}\,d$ crosses zero.</figcaption>
</figure>

The windows therefore mainly buy relative accuracy for the many distant terms, which make up the large smooth part of $\Sigma$, and do less for the node count. A near-resonance window can only certify error relative to the peak $1/\eta$, which corresponds to a relative error up to $\varepsilon_\Sigma |d|/\eta$ far from resonance. By separating the tails into sign-definite windows, every distant term is certified to relative accuracy $\varepsilon_\Sigma$ (Fig. 10), and because the windows are disjoint, the total error adds without multiplying by the number of windows:

$$
\lvert\delta\Sigma_n(\omega)\rvert \le \varepsilon_\Sigma \sum_{p\,\in\,\text{near}} \frac{\lvert M_{np}\rvert}{\eta} + \varepsilon_\Sigma \sum_{p\,\in\,\text{sign-definite}} \frac{\lvert M_{np}\rvert}{\lvert d_{np}\rvert}.
$$

For the Si branch of Fig. 9, the three windows need $110 + 8 + 11 = 129$ nodes in total, compared with 187 for one global bent-contour window and roughly 4500 for composite Gauss–Legendre in real time (Fig. 11).

<figure class="flowchart" markdown>
[![The error each term is certified to](../assets/figures/theory-timefreq-windows-error.png)](../assets/figures/theory-timefreq-windows-error.png)
<figcaption><strong>Fig. 10.</strong> Relative error per term below resonance for the three-window partition of Fig. 9 compared with a single near-resonance window over the whole branch.</figcaption>
</figure>

<figure class="flowchart" markdown>
[![A near-resonance window: generic rule against LORRAX's rule](../assets/figures/theory-timefreq-sigma-error.png)](../assets/figures/theory-timefreq-sigma-error.png)
<figcaption><strong>Fig. 11.</strong> Peak-relative error versus node count for LORRAX's bent-contour rule (110 nodes on the resonant window, 187 on the whole branch) compared with composite Gauss–Legendre in real time (~300 and ~4500 nodes).</figcaption>
</figure>

<span id="sigma-boxes"></span>The quadrature rule $Q(d) = \sum_i w_i e^{it_i d}$ for each box rests on an exact cotangent-plus-remainder identity for $\mathrm{Im}\,d > 0$ and $|\mathrm{Re}\,d| < B_0$ [9]:

$$
\frac{1}{d} = \frac{\pi}{B_0}\cot\frac{\pi d}{B_0} + \frac{2}{B_0}\int_0^\infty \frac{\sinh(td/B_0)}{e^t - 1}\,dt,
\qquad
\frac{\pi}{B_0}\cot\frac{\pi d}{B_0} = -\frac{2\pi i}{B_0}\left[\frac{1}{2} + \sum_{k\ge 1} e^{ik(2\pi/B_0)d}\right].
$$

For a near-resonance box whose narrow side has width $m\eta$, LORRAX places trapezoid nodes along a bent contour at depth $4/(m\eta)$ below the real axis—keeping exponential growth on the narrow side bounded by $e^4$—and pairs them with two small Gauss sets along the imaginary axes for the remainder. Sign-definite boxes use rotated elliptic-decay times whose degree scales with $\ln|d|$. In both cases, the weights solve a boundary least-squares problem and must pass both accuracy and numerical-stability certificates on a 2%-padded box boundary, keeping every edge within 30% of its unpadded distance from zero and bounding individual state and pole factors by $e^{30}$:

$$
\sup_{d\in\partial\mathrm{box}} \rho(d)\,\Big\lvert Q(d) - \frac{1}{d}\Big\rvert \le \varepsilon_\Sigma,
\qquad
\sup_{d\in\partial\mathrm{box}} \rho(d)\sum_i \big\lvert w_i e^{it_i d}\big\rvert \le 83.3,
\qquad
\rho(d) = \begin{cases}\eta_{\min} & \text{near resonance}, \\ \lvert d\rvert & \text{sign-definite}.\end{cases}
$$

Occupied-branch boxes lie in the lower half-plane and take the conjugate rule. Any window whose rule fails certification—or any QSGW run that tries to change $\eta$ or $\varepsilon_\Sigma$ mid-loop—stops cleanly in planning before the time sweep begins; accepted rules are reused within the run for any smaller enclosed box.

<span id="win-coarse"></span>Occupied semicore states tens of eV below `sigma_omega_range` would otherwise stretch the resonant windows across the entire valence band at fine broadening $\eta$. On every dynamic $\Sigma$ route (`tangential`, `mpa`, `gn_ppm`, and `hl_ppm`), excluded semicore states are therefore evaluated on coarse windows broadened by 5 eV with a 2.5 eV spacing and tolerance $\max(\varepsilon_\Sigma, 3\times 10^{-3})$. You can override these coarse patches with non-overlapping `lo:hi:eta` triples in `[expert] sigma_omega_patches_ev`, provided every patch broadening is at least `[gw] broadening`.

## Response rules and accuracy controls {: #response }

<span id="static"></span><span id="probes"></span>Unlike $\Sigma$, the independent-particle response $\chi^0$ is needed only at the handful of fixed frequencies where $W$ is sampled. At $z = 0$, LORRAX fits $1/\Delta$ on $[\Delta_{\min}, \Delta_{\max}]$ with the imaginary-time minimax exponential sum, taking about ten nodes on typical semiconductors; if the gap vanishes on a static or plasmon-pole route, planning stops with an error because metals require `"tangential"` ([metals](metals.md)). For the GN-PPM imaginary probe $z = i\omega_p$, LORRAX builds up to 64 elliptic-decay time nodes and projects $\Delta/(\Delta^2 + \omega_p^2)$—plus the odd target when time reversal is broken—by one linear fit. For the HL-GPP real probe $\omega_p > \Delta_{\max}$, the kernel splits into two sign-definite terms,

$$
\frac{\Delta}{\Delta^2 - \omega_p^2} = \frac{1/2}{\omega_p + \Delta} - \frac{1/2}{\omega_p - \Delta}, \qquad \omega_p > \Delta_{\max},
$$

each evaluated with a static $1/y$ rule, negating the times on the second term. On the production tangential route, all line and imaginary supports share one complex-time response bank so every Green-function product serves every support simultaneously ([tangential W](tangential-w.md#bank-times), [parallel algorithms](parallel-algorithms.md#par-time)).

<span id="frame-keys"></span>All quadrature rules are generated cold per run and never cached on disk across runs. The accuracy dials and caps are summarized below:

| Rule | Used for | Time axis | Accuracy key (`[expert]` unless noted) | Node cap |
|---|---|---|---|---|
| Minimax exponential sum | static $W(0)$ | imaginary | [`minimax_target_error`](../drivers/gw/keywords.md#minimax_target_error) ($10^{-6}$ Ry⁻¹, abs.) | [`minimax_max_nodes`](../drivers/gw/keywords.md#minimax_max_nodes) (64) |
| Elliptic-decay probe / two $1/y$ rules | GN-PPM ($i\omega_p$) / HL-GPP (real $\omega_p$) | imaginary ($\pm$) | `minimax_target_error` (rel. GN / abs. HL) | 64 / `minimax_max_nodes` |
| Shared complex-time bank | tangential $W$ supports | complex | [`sigma_w_accuracy`](../drivers/gw/keywords.md#sigma_w_accuracy) (`"production"` $10^{-8}$, `"relaxed"` $10^{-7}$) | 192 per bank |
| Sector / bent-contour rule | every $\Sigma$ window | complex | [`sigma_quadrature_eps`](../drivers/gw/keywords.md#sigma_quadrature_eps) ($10^{-4}$; $5\times 10^{-4}$ relaxed) | none |

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. M. S. Hybertsen and S. G. Louie, *Phys. Rev. B* **34**, 5390 (1986).
3. H. N. Rojas, R. W. Godby, and R. J. Needs, *Phys. Rev. Lett.* **74**, 1827 (1995).
4. D. Golze, M. Dvorak, and P. Rinke, *Front. Chem.* **7**, 377 (2019).
5. M. Kaltak, J. Klimeš, and G. Kresse, *J. Chem. Theory Comput.* **10**, 2498 (2014).
6. P. Liu, M. Kaltak, J. Klimeš, and G. Kresse, *Phys. Rev. B* **94**, 165109 (2016).
7. M. Azizi, J. Wilhelm, D. Golze, F. A. Delesma, R. L. Panadés-Barrueta, P. Rinke, M. Giantomassi, and X. Gonze, *Phys. Rev. B* **109**, 245101 (2024).
8. D. Braess and W. Hackbusch, *IMA J. Numer. Anal.* **25**, 685 (2005).
9. L. N. Trefethen and J. A. C. Weideman, *SIAM Rev.* **56**, 385 (2014).
10. F. Hüser, T. Olsen, and K. S. Thygesen, *Phys. Rev. B* **87**, 235132 (2013).
11. M. Kim, G. J. Martyna, and S. Ismail-Beigi, *Phys. Rev. B* **101**, 035139 (2020).
12. D. A. Leon, C. Cardoso, T. Chiarotti, D. Varsano, E. Molinari, and A. Ferretti, *Phys. Rev. B* **104**, 115157 (2021).
