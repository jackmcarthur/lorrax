# Time–frequency transforms

`minimax` Direct real-axis evaluation of $\chi^0$ and $\Sigma^c(\omega)$ using mixed **real-time to real-frequency** and **imaginary-time to real-frequency** minimax quadratures, without analytic continuation.
{: .page-summary }

Direct frequency evaluation of $\chi^0$ and $\Sigma^c$ sums over band pairs $(c, v)$ or state–pole pairs $(n, p)$ across all $\bk$-point pairs, scaling as $O(N^4)$ in system size. Transforming to time turns both convolutions into pointwise products and lattice FFTs at $O(N^3)$ scaling [1]. Conventional space–time codes stay on the imaginary axis and rely on ill-posed analytic continuation to return to real frequencies. LORRAX evaluates $\Sigma^c(\omega)$ directly on the real frequency axis by separating each branch into a narrow resonant window (real-time quadrature) and high-energy tails (~8-node imaginary-time minimax quadrature).

## 1. Frequency convolutions and time-domain factorization {: #conv-cost }

In the GW approximation, the polarizability $\chi^0$ and correlation self-energy $\Sigma^c$ are frequency convolutions of $G$ and $W^c = W - V$ (omitting spin factors and $1/N_k$) [1]:

$$
\begin{aligned}
\chi^0_\bq(\br,\br';\omega) &= -i \sum_\bk \int \frac{d\omega'}{2\pi}\,G_{\bk+\bq}(\br,\br';\omega+\omega')\,G_\bk(\br',\br;\omega'), \\
\Sigma^c_\bk(\br,\br';\omega) &= i \sum_\bq \int \frac{d\omega'}{2\pi}\,e^{i\omega' 0^+}\,G_{\bk-\bq}(\br,\br';\omega+\omega')\,W^c_\bq(\br,\br';\omega').
\end{aligned}
$$

Both the mean-field Green's function $G$ and the shared-pole model of $W^c$ ([frequency treatments](frequency-treatments.md#frame-poles)) are sums of simple poles:

$$
\begin{aligned}
G_\bk(\br,\br';\omega) &= \sum_n \psi_{n\bk}(\br)\psi^*_{n\bk}(\br')\left[\frac{f_{n\bk}}{\omega - E_{n\bk} - i0^+} + \frac{1 - f_{n\bk}}{\omega - E_{n\bk} + i0^+}\right], \\
W^c_\bq(\br,\br';\omega) &= \sum_p b_{p\bq}(\br)b^*_{p\bq}(\br')\left[\frac{1}{\omega - \Omega_{p\bq} + i0^+} - \frac{1}{\omega + \Omega_{p\bq} - i0^+}\right].
\end{aligned}
$$

Integrating over $\omega'$ by residues couples band energies inside energy denominators $\omega - (E_{c,\bk+\bq} - E_{v\bk}) \pm i0^+$ and $\omega - E_{n,\bk-\bq} \mp \Omega_{p\bq} \pm i0^+$. Because $N_v$, $N_c$, $K_\bq$, and the spatial basis size $N_\mu$ each grow linearly with atom count $N$, evaluating those sums directly costs $O(N^4)$ per frequency and $O(N_k^2)$ over $\bk$-points.

<span id="conv-time"></span>In the time domain, the exponential factorizes—$e^{-i(E_c - E_v)t} = e^{-iE_c t}\,e^{iE_v t}$—decoupling conduction and valence sums inside the empty ($t > 0$) and occupied ($t < 0$) Green's functions on the ISDF points $\br_\mu$:

$$
\begin{aligned}
G^{>}_\bk(\br_\mu,\br_\nu;t) &= -i \sum_n (1 - f_{n\bk})\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t} && (t > 0), \\
G^{<}_\bk(\br_\mu,\br_\nu;t) &= +i \sum_n f_{n\bk}\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t} && (t < 0).
\end{aligned}
$$

Transforming $\bk \to \bR$ onto the Born–von Kármán supercell lattice turns both convolutions into equal-time products [1]:

$$
\begin{aligned}
\chi^0_\bR(\br_\mu,\br_\nu;t) &= -i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t), \\
\Sigma^c_\bR(\br_\mu,\br_\nu;t) &= i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t), \qquad t \gtrless 0.
\end{aligned}
$$

Band sums enter singly rather than in pairs, and $N_k^2$ momentum loops become $O(N_k \log N_k)$ lattice FFTs. Evaluating $X(\omega) \approx \sum_i w_i(\omega) X(t_i)$ one time node at a time stores nothing over time and scales as $O(N^3)$ whenever the node count $N_t$ stays bounded. (On metals and at complex frequencies $z$, $\chi^0$ uses the retarded form for $t > 0$; [metals](metals.md#response).)

## 2. Imaginary-time minimax quadrature {: #exponentials }

<span id="frame-node"></span>On the imaginary time axis ($t = -i\tau$, energies measured from $E_F$), every band contributes a decaying exponential $e^{-|E_n - E_F|\tau}$. Any positive energy denominator $1/x$ on $[x_{\min}, x_{\max}]$ (ratio $R = x_{\max}/x_{\min}$) can therefore be written as a Laplace integral and discretized into a short exponential sum:

$$
\frac{1}{x} = \int_0^\infty e^{-x\tau}\,d\tau \approx \sum_{i=1}^{N_t} w_i\,e^{-x\tau_i}, \qquad x_{\min} \le x \le x_{\max}.
$$

Optimizing the nodes and weights $\{\tau_i, w_i\}$ in the minimax ($L_\infty$) norm yields a logarithmically spaced grid spanning every decay scale from $1/E_{\mathrm{gap}}$ down to the inverse bandwidth $1/B$ in $N_t = O(\ln R \cdot \ln(1/\varepsilon))$ nodes [2, 3]. On $[1, 100]$ eV at $\varepsilon = 10^{-6}\;\text{Ry}^{-1}$, minimax takes 11 nodes versus ~70 for Gauss–Legendre and $>1000$ for uniform sampling.

The drawback is the return to real frequencies: reconstructing $\Sigma(\omega)$ from $\Sigma(i\omega)$ requires analytic continuation (Padé or multipole fitting), which is ill-conditioned away from the band edges. LORRAX therefore uses imaginary and complex time for $\chi^0(z)$ and off-resonant high-energy tails, while keeping $\Sigma^c(\omega)$ directly on the real frequency axis.

## 3. Real-axis broadening and uniform sampling cost {: #broadening }

<span id="sampling-count"></span>Given a shared-pole expansion of $W^c_\bq(\mu,\nu;t) = -i\sum_p R_p e^{-i\Omega_p|t|}$ ([tangential W](tangential-w.md#model-form)), each band–pole pair oscillates as $e^{-i(E_c + \Omega_p)t}$ along the real time axis. Without broadening, the Fourier integral does not converge. Introducing a finite real-axis broadening $\eta$ (`[gw] broadening`, default `0.25` eV) inside $\Sigma^c$ shifts the poles off the real axis by $\eta$ and supplies an exponential decay envelope $e^{-\eta t}$:

$$
\frac{1}{\omega - (E_c + \Omega_p) + i\eta} = -i \int_0^\infty e^{i\omega t}\,e^{-i(E_c + \Omega_p)t}\,e^{-\eta t}\,dt.
$$

<figure class="flowchart wide" markdown>
[![Real-time oscillations damped by eta requiring fine step and long horizon](../assets/figures/theory-real-time-sampling.png)](../assets/figures/theory-real-time-sampling.png)
<figcaption markdown="span"><strong>Fig. 1.</strong> Real-time contributions to $\Sigma^c(t)$ at $E_c + \Omega_p = 1$ eV and $8$ eV with $\eta = 0.25$ eV. The envelope $e^{-\eta t}$ sets the time horizon $t_{\max}$, while the fastest oscillation sets the time step $\Delta t$.</figcaption>
</figure>

Resolving a total bandwidth $B$ to tolerance $\varepsilon$ on a uniform real-time grid requires both a fine step $\Delta t \le 2\pi/B$ and a long horizon $t_{\max} = \ln(1/\varepsilon)/\eta$ [4]:

$$
N_t \approx \frac{t_{\max}}{\Delta t} = \frac{B}{\eta}\cdot\frac{\ln(1/\varepsilon)}{2\pi}.
$$

At $\eta = 0.25$ eV and $\varepsilon = 10^{-4}$, a converged silicon band sum ($B \approx 370$ eV) takes ~2,200 uniform real-time nodes, versus ~117 nodes across a ±10 eV interval around $E_F$.

## 4. Mixed real-time and imaginary-time transforms {: #windows }

<span id="win-products"></span><span id="win-currency"></span>Quasiparticle energies are needed only within a narrow target window around $E_F$ (`[gw] sigma_omega_range`, set automatically from the requested bands). Across that interval, empty-branch denominators $d = \omega - (E_c + \Omega_p) + i\eta$ fall into two regimes (Fig. 2):

<figure class="flowchart wide" markdown>
[![Low-energy resonant red term versus high-energy smooth blue term over the requested omega window](../assets/figures/theory-mixed-real-imag-window.png)](../assets/figures/theory-mixed-real-imag-window.png)
<figcaption markdown="span"><strong>Fig. 2.</strong> Two band–pole terms across a $[0, 10]$ eV target window: a resonant term at $E_c + \Omega_p = 6$ eV whose denominator changes sign inside the window (red), and an off-resonant term at $15$ eV that stays strictly negative throughout (blue).</figcaption>
</figure>

- **Resonant pairs (red):** $\mathrm{Re}\,d$ crosses zero inside the window, so rotating to imaginary time causes exponential growth. These pairs use a **real-time to real-frequency** quadrature whose node count scales with the target window width $\Delta\omega/\eta$, not the full bandwidth $B$.
- **Off-resonant pairs (blue):** $\mathrm{Re}\,d$ keeps a single sign across the entire window, so contour rotation $t = -i\tau$ turns the integral directly into a decaying Laplace sum at **real** frequency $\omega$:

    $$
    \frac{1}{\omega - (E_c + \Omega_p) + i\eta}
    = -\int_0^\infty e^{(\omega + i\eta)\tau}\,e^{-E_c\tau}\,e^{-\Omega_p\tau}\,d\tau
    \approx -\sum_{i=1}^{N_\tau} w_i\,e^{(\omega + i\eta)\tau_i}\,e^{-E_c\tau_i}\,e^{-\Omega_p\tau_i},
    $$

    converging in ~8 **imaginary-time to real-frequency** minimax nodes [3].

### Energy-partitioned product windows

To keep $G$ and $W^c$ factorized at $O(N^3)$ cost, LORRAX cuts both single-index sums—bands $E_c$ in $G^>$ and poles $\Omega_p$ in $W^c$ (measured from $E_F = 0$)—at the top of the target window padded by $a = 1.5\eta$:

$$
G^>W^c = \underbrace{G^>_{\mathrm{low}}(t)\,W^c_{\mathrm{low}}(t)}_{\text{real-time} \to \text{real-}\omega}
+ \underbrace{G^>_{\mathrm{high}}(-i\tau)\,W^c_{\mathrm{low}}(-i\tau) + G^>(-i\tau)\,W^c_{\mathrm{high}}(-i\tau)}_{\text{imaginary-time} \to \text{real-}\omega},
$$

where the last term combines the two high-$\Omega_p$ off-resonant regions in Fig. 3. The same decomposition applies to each causal branch, $(\omega \ge E_F, \omega < E_F) \times (\text{empty, occupied})$ [5].

<figure class="flowchart compact" markdown>
[![Band-pole pairs partitioned into one red real-time diamond and three blue imaginary-time diamonds](../assets/figures/theory-pole-window-diamonds.png)](../assets/figures/theory-pole-window-diamonds.png)
<figcaption markdown="span"><strong>Fig. 3.</strong> Partitioning $G$ and $W^c$ at the top of a $[0, 10]$ eV window divides all $(E_c, \Omega_p)$ pairs into one resonant region (red, ~110 real-time nodes in Si) and three off-resonant regions (blue, ~8 imaginary-time nodes each), replacing ~2,200 uniform nodes.</figcaption>
</figure>

!!! important "Scaling of $\Sigma^c$ runtime"
    Adding high-energy empty bands or poles enters only logarithmically inside the imaginary-time windows—adding almost no extra time nodes. Widening `sigma_omega_range` or shrinking `broadening` ($\eta$) increases resonant-window nodes linearly as $(\omega_{\max} - \omega_{\min})/\eta$.

## 5. Response rules for χ⁰ and quadrature certification {: #sigma-boxes }

<span id="win-coarse"></span><span id="response"></span><span id="static"></span><span id="probes"></span>All time–frequency quadratures are generated at startup and certified to sub-meV integration accuracy (deep semicore states below `sigma_omega_range` use coarse 5 eV patches automatically so they never widen the fine-$\eta$ window). Along the complex sample line $z = \omega + ih$ ($h \ge \max(2.6\;\text{eV}, 4\eta)$) of the tangential model, the offset $h$ provides strong damping, so one shared complex-time bank evaluates $\chi^0_\bq(z_j)$ across all sample frequencies in a single pass ([tangential W](tangential-w.md#bank-times)). Static $W(0)$ uses imaginary-time minimax quadrature (~10 nodes on insulators), and `"gn_ppm"` adds $W(i\omega_p)$ in $\le 64$ imaginary-time nodes.

<span id="frame-keys"></span>
??? note "Quadrature construction and certification"
    Inside each $\Sigma^c$ energy box, LORRAX builds exponential weights $Q(d) = \sum_i w_i e^{it_i d}$ approximating $1/d$ via the cotangent-plus-remainder representation [4]: bent-contour trapezoid plus imaginary-axis Gauss nodes on resonant boxes, and log-spaced rotated elliptic-decay nodes on sign-definite boxes. Every box is certified on its boundary to $\sup_{d\in\partial\mathrm{box}} \rho(d)|Q(d) - 1/d| \le \varepsilon_\Sigma$ (`[expert] sigma_quadrature_eps = 1e-4`, $< 1$ meV error), where $\rho(d) = \eta_{\min}$ near resonance and $\rho(d) = |d|$ on sign-definite tails.

    | Rule | Target | Transform | `[expert]` accuracy key | Cap |
    |---|---|---|---|---|
    | Minimax sum | static $W(0)$ (`"cohsex"`, `"hl_ppm"`) | imag.-time $\to \omega=0$ | [`minimax_target_error`](../drivers/gw/keywords.md#minimax_target_error) ($10^{-6}$ Ry⁻¹) | [`minimax_max_nodes`](../drivers/gw/keywords.md#minimax_max_nodes) (64) |
    | Shifted Laplace / elliptic | `"gn_ppm"` ($i\omega_p$) | imag.-time $\to i\omega_p$ | `minimax_target_error` | `minimax_max_nodes` (64) |
    | Shared complex bank | tangential $\chi^0(z)$ | complex-time $\to z_a$ | [`sigma_w_accuracy`](../drivers/gw/keywords.md#sigma_w_accuracy) (`"production"` $10^{-8}$) | 192 |
    | Mixed real/imag. boxes | $\Sigma^c(\omega)$ | real- & imag.-time $\to \omega$ | [`sigma_quadrature_eps`](../drivers/gw/keywords.md#sigma_quadrature_eps) ($10^{-4}$) | none |

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965); H. N. Rojas, R. W. Godby, and R. J. Needs, *Phys. Rev. Lett.* **74**, 1827 (1995).
2. M. Kaltak, J. Klimeš, and G. Kresse, *J. Chem. Theory Comput.* **10**, 2498 (2014); M. Azizi *et al.*, *J. Open Source Softw.* **8**, 5570 (2023).
3. W. Hackbusch, *Comput. Vis. Sci.* **20**, 1 (2019).
4. L. N. Trefethen and J. A. C. Weideman, *SIAM Rev.* **56**, 385 (2014).
5. M. Kim *et al.*, *Phys. Rev. B* **101**, 035139 (2020).
