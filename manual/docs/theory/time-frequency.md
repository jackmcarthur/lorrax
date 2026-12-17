# Time–frequency transforms

How LORRAX evaluates $\chi^0$ and $\Sigma(\omega)$ directly on the real frequency axis using **real-time to real-frequency** and **imaginary-time to real-frequency** minimax transforms—with no analytic continuation.
{: .page-summary }

In plane-wave GW (such as BerkeleyGW), evaluating $\chi^0$ and $\Sigma$ in frequency space requires explicit sums over every band pair $(c, v)$ and every $\bk$-point pair ($N_c N_v N_k^2$), giving $O(N^4)$ scaling. Moving to time turns those convolutions into pointwise products and FFTs at $O(N^3)$ scaling, as in the space–time method [1]. Traditional space–time codes stay on the imaginary axis and rely on ill-posed analytic continuation to return to real frequencies. LORRAX instead keeps the $O(N^3)$ time-domain products while transforming directly to the **real frequency axis** by splitting each self-energy branch by energy into a small **real-time to real-frequency** window and ~8-node **imaginary-time to real-frequency** windows.

## 1. Why move to time? Frequency convolutions as equal-time products {: #conv-cost }

<span id="conv-time"></span>In frequency space, $\chi^0 = -i\,G*G$ and $\Sigma^c = i\,G*W^c$ produce $N_c N_v$ band-pair denominators $\omega - (E_c - E_v) \pm i0^+$ and state–pole denominators $\omega - E_m \mp \Omega_p \pm i\eta$. On the time axis, the exponential factorizes—$e^{-i(E_c - E_v)t} = e^{-iE_c t}\,e^{iE_v t}$—so conduction and valence bands decouple into single-band sums inside the empty ($t > 0$) and occupied ($t < 0$) Green's functions on the $N_\mu$ ISDF points:

$$
\begin{aligned}
G^{>}_\bk(\br_\mu,\br_\nu;t) &= -i \sum_n (1 - f_{n\bk})\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t} && (t > 0), \\
G^{<}_\bk(\br_\mu,\br_\nu;t) &= +i \sum_n f_{n\bk}\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t} && (t < 0).
\end{aligned}
$$

Transforming $G_\bk \to G_\bR$ onto the Born–von Kármán supercell lattice $\bR$ (a $4\times 4\times 4$ $\bk$-grid corresponds to a $4\times 4\times 4$ supercell) turns every $\bk$-convolution into a pointwise product in $\bR$ [1]:

$$
\begin{aligned}
\chi^0_\bR(\br_\mu,\br_\nu;t) &= -i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t), \\
\Sigma^c_\bR(\br_\mu,\br_\nu;t) &= i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t), \qquad t \gtrless 0.
\end{aligned}
$$

Two bottlenecks disappear at once:

- **Bands enter once instead of in pairs:** $N_c N_v$ becomes $(N_c + N_v) N_t$ when building $G$ at each of $N_t$ time nodes.
- **$\bk$-sums become FFTs:** $N_k^2$ becomes $N_k \log N_k$ via lattice FFTs on a uniform $\bk$-grid.

On metals and at complex upper-half-plane frequencies $z$, $\chi^0$ uses the retarded commutator ($t > 0$) so fractional occupations enter smoothly ([metals](metals.md#response)). Evaluating $X(\omega) \approx \sum_i w_i(\omega) X(t_i)$ one time node at a time—storing nothing over time—costs $O\big(N_t N_k N_\mu^2(N_c + N_v + \log N_k)\big)$, which is **cubic** in atom count $N$ provided $N_t$ stays small.

## 2. Why imaginary time is easy—and why analytic continuation is not {: #exponentials }

<span id="frame-node"></span>On the imaginary time axis ($t = -i\tau$), every band contributes a purely decaying exponential $e^{-|E_n - E_F|\tau}$. Any smooth, sign-definite energy denominator $1/x$ on $x \in [x_{\min}, x_{\max}]$ (ratio $R = x_{\max}/x_{\min}$) is a Laplace integral approximated by a short exponential sum:

$$
\frac{1}{x} = \int_0^\infty e^{-x\tau}\,d\tau \approx \sum_{i=1}^{N_t} w_i\,e^{-x\tau_i}, \qquad x_{\min} \le x \le x_{\max}.
$$

To integrate every band accurately, the imaginary-time grid only needs to resolve decay scales from $1/E_{\mathrm{gap}}$ down to $1/B$ (the inverse bandwidth). Optimizing $\{\tau_i, w_i\}$ in the minimax ($L_\infty$) norm produces a log-spaced grid whose node count grows only logarithmically as $O\big(\ln R \cdot \ln(1/\varepsilon)\big)$ [2, 3]:

<figure class="flowchart" markdown>
[![Decaying exponentials in imaginary time resolved by 20 minimax points](../assets/figures/theory-imag-time-minimax.png)](../assets/figures/theory-imag-time-minimax.png)
<figcaption markdown="span"><strong>Fig. 1.</strong> On the imaginary time axis every band is a decaying exponential $e^{-|E_n - E_F|\tau}$. About 20 log-spaced minimax points $\tau_j$ resolve every scale from gap ($0.6$ eV) to bandwidth ($20+$ eV) at once.</figcaption>
</figure>

On $[1, 100]$ eV at $\varepsilon = 10^{-6}\;\text{Ry}^{-1}$, minimax needs just 11 nodes versus ~70 for Gauss–Legendre and $>1000$ uniformly. That makes imaginary-axis space–time GW fast—but returning from $\Sigma(i\omega)$ to real frequencies $\Sigma(\omega)$ requires **analytic continuation**, which is mathematically ill-posed and breaks down away from the band edges.

## 3. Why naive real-time sampling takes thousands of points {: #broadening }

<span id="sampling-count"></span>To stay on the real frequency axis without analytic continuation, suppose $W^c_\bq(\mu,\nu;\omega)$ is a sum of real poles at $\pm\Omega_j$ with residues $R_j$ ([tangential W](tangential-w.md#model-form)), so $W^c_\bq(\mu,\nu;t) = -i\sum_j R_j e^{-i\Omega_j|t|}$. Each band–pole pair then contributes one energy denominator to $\Sigma^c(\omega)$:

$$
\frac{1}{\omega - (E_c + \Omega_j) + i\eta} = -i \int_0^\infty e^{i\omega t}\,e^{-i(E_c + \Omega_j)t}\,e^{-\eta t}\,dt.
$$

Unlike the imaginary time axis, **nothing decays on its own on the real time axis**: every term oscillates forever at frequency $E_c + \Omega_j$, damped *only* by the broadening $\eta$ (`[gw] broadening`, default `0.25` eV):

<figure class="flowchart" markdown>
[![Real-time oscillations damped only by eta requiring fine step and long horizon](../assets/figures/theory-real-time-sampling.png)](../assets/figures/theory-real-time-sampling.png)
<figcaption markdown="span"><strong>Fig. 2.</strong> Real-time contributions to $\Sigma(t)$ for $E_n + \Omega_p = 1$ eV and $8$ eV at $\eta = 0.25$ eV. Uniform sampling must keep step $\Delta t$ fine enough for the fastest oscillation while running all the way out to $t_{\max} = \ln(1/\varepsilon)/\eta$.</figcaption>
</figure>

Two competing scales now set the uniform real-time node count [4]:

- **Time step $\Delta t \le 2\pi / B$:** must resolve the *fastest* oscillation across the full bandwidth $B$ (hundreds of eV in converged GW).
- **Time horizon $t_{\max} = \ln(1/\varepsilon)/\eta$:** must run until the *slowest* damping envelope $e^{-\eta t}$ drops below tolerance $\varepsilon$.

Their ratio gives the uniform node count:

$$
N_t \approx \frac{t_{\max}}{\Delta t} = \frac{B}{\eta}\cdot\frac{\ln(1/\varepsilon)}{2\pi}.
$$

At $\eta = 0.25$ eV and $\varepsilon = 10^{-4}$, a converged silicon band sum ($B \approx 370$ eV) takes **~2,200 uniform real-time nodes**—compared to ~20 on the imaginary time axis.

## 4. Mixed real-time and imaginary-time transforms to real frequency {: #windows }

<span id="win-products"></span><span id="win-currency"></span>Most of those ~2,200 nodes are wasted because bands and poles reach hundreds of eV, whereas quasiparticle energies are only needed inside a **narrow requested frequency window** around $E_F$ (say $0$ to $10$ eV; `[gw] sigma_omega_range`). Look at how two different band–pole terms behave across that shaded window:

<figure class="flowchart" markdown>
[![Low-energy resonant red term versus high-energy smooth blue term over the requested omega window](../assets/figures/theory-mixed-real-imag-window.png)](../assets/figures/theory-mixed-real-imag-window.png)
<figcaption markdown="span"><strong>Fig. 3.</strong> Two band–pole contributions across a requested $[0, 10]$ eV window. <strong>Red ($E_c + \Omega_p = 6$ eV):</strong> the denominator changes sign inside the window, so imaginary time diverges and a <strong>real-time to real-frequency</strong> transform is required. <strong>Blue ($E_c + \Omega_p = 15$ eV):</strong> smooth and strictly negative everywhere in the window, so an <strong>imaginary-time to real-frequency</strong> transform needs only ~8 nodes.</figcaption>
</figure>

Every band–pole pair falls into one of two regimes across the requested $\omega$ window:

- **Low-energy pairs (red):** $\omega - (E_c + \Omega_p)$ changes sign *inside* the requested window. In imaginary time, $e^{(\omega - E_c - \Omega_p)\tau}$ grows exponentially for $\omega > E_c + \Omega_p$, so imaginary time fails. These pairs use a **real-time to real-frequency transform**, whose node count scales only with the *requested window width* divided by $\eta$ (roughly $4\,\Delta\omega/\eta$), not the 370 eV full bandwidth.
- **High-energy pairs (blue):** $\omega - (E_c + \Omega_p)$ stays strictly negative for *every* requested $\omega$, so rotating to imaginary time ($t = -i\tau$) turns the denominator directly into a decaying Laplace integral at **real** frequency $\omega$:

    $$
    \frac{1}{\omega - (E_c + \Omega_p) + i\eta} = -\int_0^\infty e^{(\omega + i\eta)\tau}\,e^{-E_c\tau}\,e^{-\Omega_p\tau}\,d\tau \approx -\sum_i w_i\,e^{(\omega + i\eta)\tau_i}\,e^{-E_c\tau_i}\,e^{-\Omega_p\tau_i}.
    $$

    These smooth pairs therefore use an **imaginary-time to real-frequency transform**, needing only **~8 minimax nodes** [3].

### Splitting $G(t)\,W^c(t)$ by energy

Because a time node costs one product $G_\bR\,W^c_\bR$, the two transforms must act on *groups* of pairs without ever enumerating $(c, j)$ pairs explicitly. That is why the shared-pole form of [tangential $W^c$](tangential-w.md#model-form) is essential: $W^c_\bq(\mu,\nu;t) = -i\sum_j R_j e^{-i\Omega_j|t|}$ is a sum of exponentials just like $G^>(t) = -i\sum_c \psi_c\psi_c^* e^{-iE_c t}$ (measuring energies from $E_F = 0$), so **both sums can be cut at the top of the requested $\omega$ range** (padded by margin $a = 1.5\eta$, `[expert] sigma_window_edge_factor`):

$$
G^>W^c \;\longrightarrow\; \underbrace{G^>_{\mathrm{low}}(t)\,W^c_{\mathrm{low}}(t)}_{\text{real-time} \to \text{real-}\omega} \;+\; \underbrace{G^>_{\mathrm{high}}(-i\tau)\,W^c_{\mathrm{low}}(-i\tau) + G^>(-i\tau)\,W^c_{\mathrm{high}}(-i\tau)}_{\text{imaginary-time} \to \text{real-}\omega},
$$

where the last term combines the two high-$\Omega_p$ blue diamonds in Fig. 4.

<figure class="flowchart" markdown>
[![Band-pole pairs partitioned into one red real-time diamond and three blue imaginary-time diamonds](../assets/figures/theory-pole-window-diamonds.png)](../assets/figures/theory-pole-window-diamonds.png)
<figcaption markdown="span"><strong>Fig. 4.</strong> Cutting $G$ and $W^c$ at the top of the requested $\omega$ range ($10$ eV) sorts every band–pole pair into four diamonds: the single <strong>red</strong> low-energy diamond ($E_c, \Omega_p \le 10$ eV, containing every pair that can resonate inside the window) uses the real-time to real-frequency transform (~110 nodes in Si), while the three <strong>blue</strong> high-energy diamonds use imaginary-time to real-frequency transforms (~8 nodes each)—replacing ~2,200 uniform nodes.</figcaption>
</figure>

The same split applies to each causal branch—$(\omega \ge E_F, \omega < E_F) \times (\text{empty, occupied})$ [5].

!!! important "Practical scaling law for $\Sigma^c$ runtime"
    Adding hundreds of empty bands or high-energy poles enters only through $\ln(\text{bandwidth})$ in the imaginary-time windows—adding **almost zero extra time nodes**. By contrast, widening `[gw] sigma_omega_range` or shrinking `[gw] broadening` ($\eta$) increases the real-time node count linearly as $(\omega_{\max} - \omega_{\min}) / \eta$. Keep `sigma_omega_range` tight (or leave it automatic) and leave `broadening = 0.25` eV unless you need sharper spectral features.

## 5. Contour construction, certification, and χ⁰ rules {: #sigma-boxes }

<span id="win-coarse"></span>Inside each energy box, LORRAX constructs certified exponential weights $Q(d) = \sum_i w_i e^{it_i d}$ approximating the complex energy denominator $1/d$ ($d = \omega - E_n \mp \Omega_p \pm i\eta$) using the cotangent-plus-remainder representation [4]:

- **Resonant (real-time to real-frequency) boxes:** trapezoid nodes along a gently bent contour dipping just below the real time axis—speeding up decay on the high-energy flank while keeping narrow-side growth bounded—paired with compact imaginary-axis Gauss nodes.
- **Sign-definite (imaginary-time to real-frequency) boxes:** log-spaced rotated elliptic-decay nodes whose count scales only with $\ln|d|$ (lower-half-plane occupied branches take the conjugate rule).

Weights are certified on every box boundary to $\sup_{d\in\partial\mathrm{box}} \rho(d)|Q(d) - 1/d| \le \varepsilon_\Sigma$ (`[expert] sigma_quadrature_eps = 1e-4`, giving $< 1$ meV integration error) with strict weight-norm stability bounds, where $\rho(d) = \eta_{\min}$ near resonance and $\rho(d) = |d|$ on sign-definite tails; any uncertified box halts at startup. Deep semicore states below `sigma_omega_range` automatically use coarse 5 eV patches (`[expert] sigma_omega_patches_ev`) so they never stretch fine-$\eta$ windows.

### Response rules for $\chi^0(z)$ {: #response }

<span id="static"></span><span id="probes"></span>Computing $\chi^0_\bq(z)$ at the complex probe frequencies of the tangential model is even cheaper than $\Sigma^c$: along the complex sample line $z = \omega + ih$ ($h \ge 4\eta$), the line height $h$ acts as a much larger broadening, so all complex probe frequencies share one compact complex-time response bank ([tangential W](tangential-w.md#bank-times)). Static $W(0)$ uses pure imaginary-time minimax on $[\Delta_{\min}, \Delta_{\max}]$ (~10 nodes on semiconductors; metals have vanishing gaps and require `"tangential"`, [metals](metals.md)), while `"gn_ppm"` uses $\le 64$ elliptic-decay nodes at $i\omega_p$.

<span id="frame-keys"></span>All time–frequency rules are built on the fly per run (never cached on disk) and are fixed by default—users do not need to converge them:

| Rule | Target | Transform | `[expert]` accuracy key | Cap |
|---|---|---|---|---|
| Minimax sum | static $W(0)$ | imag.-time $\to \omega=0$ | [`minimax_target_error`](../drivers/gw/keywords.md#minimax_target_error) ($10^{-6}$ Ry⁻¹) | [`minimax_max_nodes`](../drivers/gw/keywords.md#minimax_max_nodes) (64) |
| Elliptic / split $1/y$ | GN-PPM / HL-PPM | imag.-time $\to z_p$ | `minimax_target_error` | 64 / cap |
| Shared bank | tangential $\chi^0(z)$ | complex-time $\to z_a$ | [`sigma_w_accuracy`](../drivers/gw/keywords.md#sigma_w_accuracy) (`"production"` $10^{-8}$) | 192 |
| Mixed real/imag. boxes | $\Sigma^c(\omega)$ | real- & imag.-time $\to \omega$ | [`sigma_quadrature_eps`](../drivers/gw/keywords.md#sigma_quadrature_eps) ($10^{-4}$) | none |

## References

1. H. N. Rojas, R. W. Godby, and R. J. Needs, *Phys. Rev. Lett.* **74**, 1827 (1995).
2. M. Kaltak, J. Klimeš, and G. Kresse, *J. Chem. Theory Comput.* **10**, 2498 (2014); M. Azizi *et al.*, *J. Open Source Softw.* **8**, 5570 (2023).
3. W. Hackbusch, *Comput. Vis. Sci.* **20**, 1 (2019).
4. L. N. Trefethen and J. A. C. Weideman, *SIAM Rev.* **56**, 385 (2014).
5. M. Kim *et al.*, *Phys. Rev. B* **101**, 035139 (2020).
