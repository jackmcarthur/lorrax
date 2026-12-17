# Time–frequency transforms

`minimax` Direct real-axis evaluation of $\chi^0$ and $\Sigma^c(\omega)$ via mixed **real-time to real-frequency** and **imaginary-time to real-frequency** minimax quadratures, without analytic continuation.
{: .page-summary }

Direct frequency evaluation of $\chi^0$ and $\Sigma^c$ sums explicitly over band pairs $(c, v)$ or state–pole pairs $(n, p)$ and $\bk$-point pairs, incurring $O(N^4)$ cost in atom count $N$. Transforming to the time domain factorizes each energy denominator into single-band sums and lowers scaling to $O(N^3)$ via equal-time products and lattice FFTs [1]. Conventional space–time GW codes work exclusively on the imaginary axis and rely on ill-posed analytic continuation to recover $\Sigma(\omega)$. LORRAX instead keeps $\Sigma^c(\omega)$ directly on the **real frequency axis**, pairing a **real-time to real-frequency** quadrature on the narrow resonant energy window around $E_F$ with ~8-node **imaginary-time to real-frequency** minimax rules on all off-resonant high-energy tails.

## 1. Frequency convolutions and time-domain factorization {: #conv-cost }

In the GW approximation, the independent-particle polarizability $\chi^0$ and correlation self-energy $\Sigma^c$ are frequency convolutions of $G$ and $W^c = W - V$ (omitting spin factors and $1/N_k$ here) [1]:

$$
\begin{aligned}
\chi^0_\bq(\br,\br';\omega) &= -i \sum_\bk \int \frac{d\omega'}{2\pi}\,G_{\bk+\bq}(\br,\br';\omega+\omega')\,G_\bk(\br',\br;\omega'), \\
\Sigma^c_\bk(\br,\br';\omega) &= i \sum_\bq \int \frac{d\omega'}{2\pi}\,e^{i\omega' 0^+}\,G_{\bk-\bq}(\br,\br';\omega+\omega')\,W^c_\bq(\br,\br';\omega').
\end{aligned}
$$

Both the mean-field Green's function $G_\bk(\omega)$ and the shared-pole model of $W^c_\bq(\omega)$ ([frequency treatments](frequency-treatments.md#frame-poles)) are sums of simple poles:

$$
\begin{aligned}
G_\bk(\br,\br';\omega) &= \sum_n \psi_{n\bk}(\br)\left[\frac{f_{n\bk}}{\omega - E_{n\bk} - i0^+} + \frac{1 - f_{n\bk}}{\omega - E_{n\bk} + i0^+}\right]\psi^*_{n\bk}(\br'), \\
W^c_\bq(\br,\br';\omega) &= \sum_p b_{p\bq}(\br)\left[\frac{1}{\omega - \Omega_{p\bq} + i0^+} - \frac{1}{\omega + \Omega_{p\bq} - i0^+}\right]b^*_{p\bq}(\br').
\end{aligned}
$$

Evaluating the $\omega'$ integrals by residues produces explicit band-pair and state–pole sums with coupled denominators $\omega - (E_{n,\bk+\bq} - E_{m\bk}) \pm i0^+$ and $\omega - E_{m,\bk-\bq} \mp \Omega_{p\bq} \pm i0^+$. Because $N_v$, $N_c$, $K_\bq$, and the spatial basis size $N_\mu$ each scale linearly with atom count $N$, direct frequency summation requires $O(N^4)$ operations per frequency and $O(N_k^2)$ over $\bk$-points.

<span id="conv-time"></span>In the time domain, each exponential factorizes—$e^{-i(E_c - E_v)t} = e^{-iE_c t}\,e^{iE_v t}$—decoupling conduction and valence sums inside the greater ($t > 0$) and lesser ($t < 0$) Green's functions on the $N_\mu$ ISDF points:

$$
\begin{aligned}
G^{>}_\bk(\br_\mu,\br_\nu;t) &= -i \sum_n (1 - f_{n\bk})\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t} && (t > 0), \\
G^{<}_\bk(\br_\mu,\br_\nu;t) &= +i \sum_n f_{n\bk}\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t} && (t < 0).
\end{aligned}
$$

Fourier-transforming $G^{\gtrless}_\bk \to G^{\gtrless}_\bR$ onto the Born–von Kármán supercell lattice $\bR$ turns both convolutions into equal-time pointwise products, $\chi^0_\bR(t) = -i\,G^{\gtrless}_\bR(t)\,G^{\lessgtr}_{-\bR}(-t)$ and $\Sigma^c_\bR(t) = i\,G^{\gtrless}_\bR(t)\,W^c_\bR(t)$ ($t \gtrless 0$) [1] ([physics overview](physics.md#space-time)). Band sums enter singly ($(N_c + N_v) N_t$ rather than $N_c N_v$), and $N_k^2$ momentum sums become $O(N_k \log N_k)$ lattice FFTs. On metals and at upper-half-plane frequencies $z$, $\chi^0$ uses the retarded commutator ($t > 0$) so fractional occupations enter smoothly ([metals](metals.md#response)). Accumulating $X(\omega) \approx \sum_i w_i(\omega) X(t_i)$ one time node at a time—with no storage over time—costs $O\big(N_t N_k N_\mu^2(N_c + N_v + \log N_k)\big)$, which is $O(N^3)$ in system size whenever $N_t$ is bounded independently of $N$.

## 2. Imaginary-time minimax quadrature {: #exponentials }

<span id="frame-node"></span>Along the imaginary time axis ($t = -i\tau$, energies measured from $E_F$), every propagator term decays monotonically as $e^{-|E_n - E_F|\tau}$. Any sign-definite energy denominator $1/x$ on $x \in [x_{\min}, x_{\max}]$ (ratio $R = x_{\max}/x_{\min}$) admits a Laplace representation approximated by a compact exponential sum:

$$
\frac{1}{x} = \int_0^\infty e^{-x\tau}\,d\tau \approx \sum_{i=1}^{N_t} w_i\,e^{-x\tau_i}, \qquad x_{\min} \le x \le x_{\max}.
$$

Optimizing $\{\tau_i, w_i\}$ in the minimax ($L_\infty$) norm yields an equioscillating, logarithmically spaced grid resolving decay scales from $1/E_{\mathrm{gap}}$ down to $1/B$ (the inverse bandwidth) in $N_t = O\big(\ln R \cdot \ln(1/\varepsilon)\big)$ nodes [2, 3]:

<figure class="flowchart wide" markdown>
[![Decaying exponentials in imaginary time resolved by 20 minimax points](../assets/figures/theory-imag-time-minimax.png)](../assets/figures/theory-imag-time-minimax.png)
<figcaption markdown="span"><strong>Fig. 1.</strong> Logarithmically spaced minimax nodes ($\sim 20$ points $\tau_j$) resolving imaginary-time exponentials $e^{-|E_n - E_F|\tau}$ from the gap ($0.6$ eV) across the full bandwidth ($20+$ eV).</figcaption>
</figure>

On $[1, 100]$ eV at $\varepsilon = 10^{-6}\;\text{Ry}^{-1}$, minimax quadrature requires 11 nodes versus ~70 for Gauss–Legendre and $>1000$ for uniform sampling. Reconstructing real-frequency $\Sigma(\omega)$ from imaginary-frequency $\Sigma(i\omega)$, however, requires analytic continuation (e.g., Padé or multipole fitting), which is ill-conditioned away from $E_F$. LORRAX therefore confines imaginary and complex time to $\chi^0(z)$ and off-resonant tails of $\Sigma^c$, evaluating the self-energy directly on the real frequency axis.

## 3. Real-axis broadening and uniform sampling cost {: #broadening }

<span id="sampling-count"></span>With $W^c_\bq(\mu,\nu;\omega)$ expanded in shared real poles $(\Omega_p, R_p)$ ([tangential W](tangential-w.md#model-form)), its time form is $W^c_\bq(\mu,\nu;t) = -i\sum_p R_p e^{-i\Omega_p|t|}$. On the unbroadened real time axis, each band–pole term $e^{-i(E_c + \Omega_p)t}$ is purely oscillatory and the time integral does not converge. Introducing a single real-axis broadening $\eta$ (`[gw] broadening`, default `0.25` eV) inside $\Sigma^c$ displaces every pole off the real axis by $\eta$ and supplies an exponential envelope $e^{-\eta t}$:

$$
\frac{1}{\omega - (E_c + \Omega_p) + i\eta} = -i \int_0^\infty e^{i\omega t}\,e^{-i(E_c + \Omega_p)t}\,e^{-\eta t}\,dt.
$$

<figure class="flowchart wide" markdown>
[![Real-time oscillations damped by eta requiring fine step and long horizon](../assets/figures/theory-real-time-sampling.png)](../assets/figures/theory-real-time-sampling.png)
<figcaption markdown="span"><strong>Fig. 2.</strong> Real-time contributions to $\Sigma^c(t)$ for $E_c + \Omega_p = 1$ eV and $8$ eV at $\eta = 0.25$ eV: the decay envelope $e^{-\eta t}$ sets the integration horizon $t_{\max}$, while the fastest oscillation sets the step $\Delta t$.</figcaption>
</figure>

Resolving a spectrum of total bandwidth $B$ to tolerance $\varepsilon$ on a uniform real-time mesh requires both a time step $\Delta t \le 2\pi / B$ (to prevent aliasing of the fastest oscillation) and a time horizon $t_{\max} = \ln(1/\varepsilon)/\eta$ (for $e^{-\eta t}$ to fall below $\varepsilon$), yielding [4]

$$
N_t \approx \frac{t_{\max}}{\Delta t} = \frac{B}{\eta}\cdot\frac{\ln(1/\varepsilon)}{2\pi}.
$$

At $\eta = 0.25$ eV and $\varepsilon = 10^{-4}$, a converged silicon band sum ($B \approx 370$ eV) requires ~2,200 uniform real-time nodes, versus ~117 nodes across a ±10 eV interval around $E_F$.

## 4. Mixed real-time and imaginary-time transforms to real frequency {: #windows }

<span id="win-products"></span><span id="win-currency"></span>Quasiparticle energies are evaluated only within a bounded target window around $E_F$ (`[gw] sigma_omega_range`, automatically bracketing the requested bands). Across this interval, empty-branch denominators $d = \omega - (E_c + \Omega_p) + i\eta$ separate into two distinct analytic regimes (Fig. 3):

<figure class="flowchart wide" markdown>
[![Low-energy resonant red term versus high-energy smooth blue term over the requested omega window](../assets/figures/theory-mixed-real-imag-window.png)](../assets/figures/theory-mixed-real-imag-window.png)
<figcaption markdown="span"><strong>Fig. 3.</strong> Two band–pole contributions across a $[0, 10]$ eV target window: a resonant term at $E_c + \Omega_p = 6$ eV whose real part changes sign inside the window (red), and an off-resonant term at $15$ eV that remains strictly negative throughout the window (blue).</figcaption>
</figure>

- **Resonant pairs (red):** $\mathrm{Re}\,d = \omega - (E_c + \Omega_p)$ changes sign inside the target window, so rotating to imaginary time causes $e^{(\omega - E_c - \Omega_p)\tau}$ to diverge for $\omega > E_c + \Omega_p$. These pairs are integrated with a **real-time to real-frequency** quadrature whose node count scales with the window width $\Delta\omega/\eta$ rather than the full bandwidth $B$.
- **Off-resonant pairs (blue):** $\mathrm{Re}\,d$ remains strictly negative for every $\omega$ in the target window, so rotating the contour to imaginary time ($t = -i\tau$) yields a convergent Laplace integral evaluated directly at **real** frequency $\omega$:

    $$
    \begin{aligned}
    \frac{1}{\omega - (E_c + \Omega_p) + i\eta}
    &= -\int_0^\infty e^{(\omega + i\eta)\tau}\,e^{-E_c\tau}\,e^{-\Omega_p\tau}\,d\tau \\
    &\approx -\sum_{i=1}^{N_\tau} w_i\,e^{(\omega + i\eta)\tau_i}\,e^{-E_c\tau_i}\,e^{-\Omega_p\tau_i}.
    \end{aligned}
    $$

    These sign-definite tails therefore use an **imaginary-time to real-frequency** minimax quadrature requiring only ~8 nodes [3].

### Energy-partitioned product windows

To retain $O(N^3)$ separation between $G$ and $W^c$ without enumerating $(c, p)$ pairs, LORRAX splits both sums—$G^>(t) = -i\sum_c \psi_c\psi_c^* e^{-iE_c t}$ and $W^c(t) = -i\sum_p R_p e^{-i\Omega_p|t|}$ (energies measured from $E_F = 0$)—at the upper edge of the target $\omega$ window padded by margin $a = 1.5\eta$ (`[expert] sigma_window_edge_factor`):

$$
\begin{aligned}
G^>W^c \;=\;& \underbrace{G^>_{\mathrm{low}}(t)\,W^c_{\mathrm{low}}(t)}_{\text{real-time} \to \text{real-}\omega} \\
&+ \underbrace{G^>_{\mathrm{high}}(-i\tau)\,W^c_{\mathrm{low}}(-i\tau) + G^>(-i\tau)\,W^c_{\mathrm{high}}(-i\tau)}_{\text{imaginary-time} \to \text{real-}\omega},
\end{aligned}
$$

where the final term combines the two high-$\Omega_p$ off-resonant regions in Fig. 4. The identical Cartesian decomposition applies to each causal branch, $(\omega \ge E_F, \omega < E_F) \times (\text{empty, occupied})$ [5].

<figure class="flowchart compact" markdown>
[![Band-pole pairs partitioned into one red real-time diamond and three blue imaginary-time diamonds](../assets/figures/theory-pole-window-diamonds.png)](../assets/figures/theory-pole-window-diamonds.png)
<figcaption markdown="span"><strong>Fig. 4.</strong> Partitioning $G$ and $W^c$ at the top of a $[0, 10]$ eV window separates all $(E_c, \Omega_p)$ pairs into one resonant region (red, ~110 real-time nodes in Si) and three off-resonant regions (blue, ~8 imaginary-time nodes each)—replacing ~2,200 uniform nodes.</figcaption>
</figure>

!!! important "Scaling law for $\Sigma^c$ runtime"
    High-energy virtual bands and poles enter solely through $\ln(\text{bandwidth})$ in the imaginary-time windows, adding negligible time-node cost. Conversely, widening `[gw] sigma_omega_range` or reducing `[gw] broadening` ($\eta$) increases resonant-window nodes linearly as $(\omega_{\max} - \omega_{\min})/\eta$. Keep `sigma_omega_range` tight (or automatic) and retain `broadening = 0.25` eV unless finer spectral resolution is required.

## 5. Response rules for χ⁰ and quadrature certification {: #sigma-boxes }

<span id="win-coarse"></span>All time–frequency quadratures for $\chi^0$ and $\Sigma^c$ are generated per run (never cached on disk) and certified at startup to sub-meV integration error. Deep semicore states below `sigma_omega_range` are automatically assigned to coarse 5 eV patches so they do not expand the fine-$\eta$ resonant windows (`[expert] sigma_omega_patches_ev`).

### Response rules for $\chi^0(z)$ {: #response }

<span id="static"></span><span id="probes"></span>Along the complex sample line $z = \omega + ih$ ($h \ge \max(2.6\;\text{eV},\;4\eta)$) of the tangential model, the offset $h$ supplies strong exponential damping, allowing a single shared complex-time response bank to evaluate $\chi^0_\bq(z_j)$ across all sample frequencies in one pass ([tangential W](tangential-w.md#bank-times)). Static $W(0)$ (used by `"cohsex"` and one-shot 3D `"hl_ppm"`, [Hybertsen–Louie PPM](frequency-treatments.md#hl-ppm)) uses imaginary-time minimax quadrature on $[\Delta_{\min}, \Delta_{\max}]$ (~10 nodes on insulators; metals require `"tangential"`, [metals](metals.md)), while `"gn_ppm"` adds $W(i\omega_p)$ using $\le 64$ imaginary-time nodes.

<span id="frame-keys"></span>
??? note "Quadrature construction and certification"
    Inside each $\Sigma^c$ energy box, LORRAX constructs exponential weights $Q(d) = \sum_i w_i e^{it_i d}$ approximating $1/d$ ($d = \omega - E_n \mp \Omega_p \pm i\eta$) from the cotangent-plus-remainder representation [4]:

    - **Resonant (real-time to real-frequency) boxes:** trapezoid nodes along a bent contour dipping just below the real time axis—accelerating high-energy decay while bounding narrow-side growth—paired with compact imaginary-axis Gauss nodes.
    - **Sign-definite (imaginary-time to real-frequency) boxes:** log-spaced rotated elliptic-decay nodes whose count scales with $\ln|d|$ (lower-half-plane occupied branches take the conjugate rule).

    Every box is certified on its boundary to $\sup_{d\in\partial\mathrm{box}} \rho(d)|Q(d) - 1/d| \le \varepsilon_\Sigma$ (`[expert] sigma_quadrature_eps = 1e-4`, $< 1$ meV integration error) under weight-norm stability bounds, with $\rho(d) = \eta_{\min}$ near resonance and $\rho(d) = |d|$ on sign-definite tails; any uncertified box halts at startup.

    | Rule | Target | Transform | `[expert]` accuracy key | Cap |
    |---|---|---|---|---|
    | Minimax sum | static $W(0)$ (`"cohsex"`, `"hl_ppm"`) | imag.-time $\to \omega=0$ | [`minimax_target_error`](../drivers/gw/keywords.md#minimax_target_error) ($10^{-6}$ Ry⁻¹) | [`minimax_max_nodes`](../drivers/gw/keywords.md#minimax_max_nodes) (64) |
    | Shifted Laplace / elliptic | `"gn_ppm"` ($i\omega_p$) | imag.-time $\to i\omega_p$ | `minimax_target_error` | `minimax_max_nodes` (64) |
    | Shared complex bank | tangential $\chi^0(z)$ | complex-time $\to z_a$ | [`sigma_w_accuracy`](../drivers/gw/keywords.md#sigma_w_accuracy) (`"production"` $10^{-8}$, `"relaxed"` $10^{-7}$) | 192 |
    | Mixed real/imag. boxes | $\Sigma^c(\omega)$ | real- & imag.-time $\to \omega$ | [`sigma_quadrature_eps`](../drivers/gw/keywords.md#sigma_quadrature_eps) ($10^{-4}$) | none |

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965); H. N. Rojas, R. W. Godby, and R. J. Needs, *Phys. Rev. Lett.* **74**, 1827 (1995).
2. M. Kaltak, J. Klimeš, and G. Kresse, *J. Chem. Theory Comput.* **10**, 2498 (2014); M. Azizi *et al.*, *J. Open Source Softw.* **8**, 5570 (2023).
3. W. Hackbusch, *Comput. Vis. Sci.* **20**, 1 (2019).
4. L. N. Trefethen and J. A. C. Weideman, *SIAM Rev.* **56**, 385 (2014).
5. M. Kim *et al.*, *Phys. Rev. B* **101**, 035139 (2020).
