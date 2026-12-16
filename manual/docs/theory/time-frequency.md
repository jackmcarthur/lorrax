# Time–frequency transforms

How LORRAX evaluates the frequency convolutions of $\chi^0$ and $\Sigma$ as compact sums over certified complex time nodes, without analytic continuation.
{: .page-summary }

Direct frequency evaluation of $\chi^0$ and $\Sigma$ requires $O(N^4)$ sums over band or state–pole pairs; transforming to time factorizes every denominator into single-band sums and lowers scaling to $O(N^3)$. Whereas a uniform real-time grid spanning a full 370 eV spectrum—like converged silicon—takes ~2,200 nodes, logarithmic minimax exponential rules collapse smooth off-resonant denominators to ~11 nodes. Rather than analytically continuing $\Sigma(i\omega)$ from the imaginary axis, LORRAX samples $\chi^0$ on compact complex-time rules, compresses $W^c$ onto shared real poles, and evaluates $\Sigma^c(\omega)$ directly on the broadened real axis.

## Frequency convolutions as equal-time products {: #conv-cost }

Both $G(\omega)$ and the pole expansion of $W^c(\omega) = W(\omega) - V$ ([frequency treatments](frequency-treatments.md#frame-poles)) are sums of simple poles [1]. Residue integration of $\chi^0 = -i\,G*G$ and $\Sigma = i\,G*W$ produces $N_c N_v$ band-pair denominators $\omega - (E_c - E_v) \pm i0^+$ and state–pole denominators $\omega - E_m \mp \Omega_j \pm i0^+$. Because band counts and basis size each grow linearly with atom count $N$, evaluating those sums directly costs $O(N^4)$ per frequency.

<span id="conv-time"></span>In time, $e^{-i(E_c - E_v)t} = e^{-iE_c t}e^{iE_v t}$ decouples every pair into $N_c + N_v$ single-band sums. Splitting the time-ordered Green's function into empty ($t > 0$, $G^>_\bk$) and occupied ($t < 0$, $G^<_\bk$) branches converts both convolutions into equal-time products on the $N_\mu$ ISDF points, convolved across $\bk$ by FFT:

$$
\chi^0_\bq(\br,\br';t) = -i\sum_\bk G^{\gtrless}_{\bk+\bq}(\br,\br';t)\,G^{\lessgtr}_{\bk}(\br',\br;-t),
\qquad
\Sigma^c_\bk(\br,\br';t) = i\sum_\bq G^{\gtrless}_{\bk-\bq}(\br,\br';t)\,W^c_\bq(\br,\br';t),
\qquad t \gtrless 0.
$$

On metals and at complex upper-half-plane frequencies $z$, $\chi^0$ uses the retarded prescription ($t > 0$) with $G^>$ weighted by $1 - f$ and $G^<$ by $f$ ([metals](metals.md#response)). Evaluating $X(\omega) \approx \sum_i w_i(\omega) X(t_i)$ over $N_\tau$ nodes costs $O\big(N_\tau N_k N_\mu^2(N_c + N_v + \log N_k)\big)$—cubic in $N$ because $N_\tau$ depends solely on energy spans [2, 3].

## Broadening and the real-axis scaling law {: #broadening }

Converged band sums span hundreds of eV—537 silicon bands at 25 Ry reach 320 eV above $E_F$—while quasiparticles sit inside a narrow read window. Undamped real-time oscillations $e^{-iEt}$ never converge; applying one broadening $\eta$ (`[gw] broadening`, default `0.25` eV) inside $\Sigma$ shifts every pole off the real axis by $\eta$ and introduces the envelope $e^{-\eta t}$ (Fig. 1).

<figure class="flowchart" markdown>
[![The poles of G and the three prescriptions in time](../assets/figures/theory-timefreq-prescriptions.png)](../assets/figures/theory-timefreq-prescriptions.png)
<figcaption markdown="span"><strong>Fig. 1.</strong> Poles of time-ordered $G$ shifted by $\eta$ (a), contrasting imaginary-time decay (b), $\eta$-damped real time setting horizon $T$ and step $\Delta t$ (c), and undamped exact real time (d).</figcaption>
</figure>

<span id="sampling-count"></span>Resolving bandwidth $B$ to tolerance $\varepsilon$ on a uniform real-time grid requires horizon $T = \ln(1/\varepsilon)/\eta$ and anti-aliasing step $\Delta t \le 2\pi/B$ [4]:

$$
N \approx \frac{T}{\Delta t} = \frac{B}{\eta}\cdot\frac{\ln(1/\varepsilon)}{2\pi}.
$$

At $\eta = 0.25$ eV and $\varepsilon = 10^{-4}$, a uniform grid needs ~2,200 nodes over a 370 eV $\Sigma$ branch versus ~117 across ±10 eV. Delegating distant tails to rotated contours confines this linear cost to the resonant window.

!!! important "Practical scaling law for $\Sigma^c$ runtime"
    On crossing windows, the minimax node count—and thus $\Sigma^c$ contraction runtime—scales linearly with $(\omega_{\max} - \omega_{\min}) / \eta$, the span of `[gw] sigma_omega_range` divided by `[gw] broadening`. Keep `sigma_omega_range` tight: doubling the window or halving `broadening` roughly doubles crossing-window nodes.

## Minimax exponential sums {: #exponentials }

When a denominator keeps one sign on $[x_{\min}, x_{\max}]$ (ratio $R = x_{\max}/x_{\min}$), rotating time off the real axis converts oscillation into pure decay. <span id="frame-node"></span>Discretizing the Laplace integral yields a short exponential sum:

$$
\frac{1}{x} = \int_0^\infty e^{-xt}\,dt \approx \sum_{i=1}^{N} w_i\,e^{-xt_i}, \qquad x_{\min} \le x \le x_{\max}.
$$

Minimizing the worst-case error over $\{t_i, w_i\}$ yields an equioscillating minimax rule [3] whose log-spaced nodes scale only as $O\big(\ln R \cdot \ln(1/\varepsilon)\big)$, vastly outperforming uniform ($O(R)$) and Gauss–Legendre grids (Fig. 2). On $[1, 100]$ eV at $\varepsilon_\chi = 10^{-6}$ Ry⁻¹, minimax needs 11 nodes versus ~70 for Gauss–Legendre and $>1000$ uniformly.

<figure class="flowchart" markdown>
[![Error of the minimax rule and generic rules](../assets/figures/theory-timefreq-laplace-error.png)](../assets/figures/theory-timefreq-laplace-error.png)
<figcaption markdown="span"><strong>Fig. 2.</strong> Minimax equioscillation for $1/x$ at $N = 11$ (a) and worst-case error versus $N$ (b), demonstrating logarithmic growth from $R = 10^2$ to $10^4$.</figcaption>
</figure>

## Product windows and bent-contour rules for Σ {: #windows }

<span id="win-products"></span><span id="win-currency"></span>Across `sigma_omega_range`, empty-branch self-energy denominators $d = \omega - (E_m + \Omega_j) + i\eta$ behave in two qualitatively different ways. Near resonance ($\omega \approx E_m + \Omega_j$), $\mathrm{Re}\,d$ crosses zero, so $e^{itd}$ oscillates and cannot be rotated cleanly onto the imaginary time axis without amplifying half the spectrum. High-energy bands and poles, by contrast, stay far from zero and decay exponentially in ~8–12 rotated-time nodes; splitting off those high-energy tails confines the costly real-time grid strictly to the small resonant window, where a gently bent time contour speeds up decay along the flanks.

To preserve $O(N^3)$ separation between $G$ and $W^c$, LORRAX partitions each causal branch—$(\omega \ge E_F, \omega < E_F) \times (\text{empty, occupied})$—into disjoint Cartesian product windows using margin $a = 1.5\eta$ (`[expert] sigma_window_edge_factor`, Fig. 3; cf. [5]):

$$
G^>(t)\,W^c(t) = G^>_{\mathrm{low}}(t)\,W^c_{\mathrm{low}}(t) + G^>_{\mathrm{high}}(t)\,W^c_{\mathrm{low}}(t) + G^>(t)\,W^c_{\mathrm{high}}(t).
$$

<figure class="flowchart" markdown>
[![Product windows of one branch of Σ](../assets/figures/theory-timefreq-windows.png)](../assets/figures/theory-timefreq-windows.png)
<figcaption markdown="span"><strong>Fig. 3.</strong> Empty $\omega \ge E_F$ branch in Si partitioned into a resonant square (110 nodes) plus state (8) and pole (11) sign-definite tails—129 nodes total versus 187 for one global window.</figcaption>
</figure>

<span id="sigma-boxes"></span>Each box rule $Q(d) = \sum_i w_i e^{it_i d}$ builds on the cotangent-plus-remainder representation [4]. Near resonance, trapezoid nodes follow a bent contour dipping below the real axis—attenuating the high-energy flank while bounding narrow-side growth—paired with compact imaginary-axis Gauss sets (Fig. 4). Sign-definite boxes instead use rotated elliptic-decay nodes whose count scales with $\ln|d|$; lower-half-plane occupied branches take the conjugate rule.

<figure class="flowchart" markdown>
[![Denominators near and far from resonance](../assets/figures/theory-timefreq-sigma-kinds.png)](../assets/figures/theory-timefreq-sigma-kinds.png)
<figcaption markdown="span"><strong>Fig. 4.</strong> Si rules ($\eta = 0.25$ eV, $\varepsilon_\Sigma = 10^{-4}$): 8 log-spaced rotated nodes on a sign-definite tail (a) versus 110 bent-contour and imaginary-axis nodes near resonance (b–c).</figcaption>
</figure>

Boundary least-squares weights are certified on each box boundary to $\sup_{d\in\partial\mathrm{box}} \rho(d)|Q(d) - 1/d| \le \varepsilon_\Sigma$ under strict weight-norm stability bounds, with $\rho(d) = \eta_{\min}$ near resonance and $\rho(d) = |d|$ on sign-definite tails. Isolating the tails certifies true relative accuracy $\varepsilon_\Sigma$ across the high-energy background rather than $\varepsilon_\Sigma |d|/\eta$; any uncertified box halts during planning.

<span id="win-coarse"></span>Deep semicore states below `sigma_omega_range` use coarse 5 eV patches (2.5 eV spacing, tolerance $\max(\varepsilon_\Sigma, 3\times 10^{-3})$) across dynamic routes (`tangential`, `gn_ppm`, `hl_ppm`) so they never stretch fine-$\eta$ windows; override via `[expert] sigma_omega_patches_ev`.

## Response rules and accuracy controls {: #response }

<span id="static"></span><span id="probes"></span>Static $W(0)$ uses imaginary-time minimax on $[\Delta_{\min}, \Delta_{\max}]$ (~10 nodes on semiconductors; vanishing gaps halt static/PPM routes because metals require `"tangential"`, [metals](metals.md)). GN-PPM ($i\omega_p$) uses $\le 64$ elliptic-decay nodes, HL-GPP ($\omega_p > \Delta_{\max}$) splits $\Delta/(\Delta^2 - \omega_p^2)$ into two $1/y$ rules, and `"tangential"` shares one complex-time response bank across all supports ([tangential W](tangential-w.md#bank-times), [parallel algorithms](parallel-algorithms.md#par-time)).

<span id="frame-keys"></span>Rules are built cold per run and never cached on disk:

| Rule | Target | Axis | `[expert]` accuracy key | Cap |
|---|---|---|---|---|
| Minimax sum | static $W(0)$ | imag. | [`minimax_target_error`](../drivers/gw/keywords.md#minimax_target_error) ($10^{-6}$ Ry⁻¹, abs.) | [`minimax_max_nodes`](../drivers/gw/keywords.md#minimax_max_nodes) (64) |
| Elliptic / split $1/y$ | GN-PPM / HL-GPP | imag. ($\pm$) | `minimax_target_error` (rel. GN / abs. HL) | 64 / cap |
| Shared bank | tangential $W$ | complex | [`sigma_w_accuracy`](../drivers/gw/keywords.md#sigma_w_accuracy) (`"production"` $10^{-8}$) | 192 |
| Sector / bent-contour | $\Sigma^c$ windows | complex | [`sigma_quadrature_eps`](../drivers/gw/keywords.md#sigma_quadrature_eps) ($10^{-4}$) | none |

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. H. N. Rojas *et al.*, *Phys. Rev. Lett.* **74**, 1827 (1995).
3. M. Kaltak *et al.*, *J. Chem. Theory Comput.* **10**, 2498 (2014).
4. L. N. Trefethen and J. A. C. Weideman, *SIAM Rev.* **56**, 385 (2014).
5. M. Kim *et al.*, *Phys. Rev. B* **101**, 035139 (2020).
