---
driver: gw
page: theory
---

# Theory

`lorrax gw` Equations evaluated across the four stages of the GW driver.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="theory" data-treatment="tangential"></div>

`lorrax gw` solves Hedin's equations [1] ($\hbar=1$, Ry, $\chi^0=-iGG$, $\Sigma=iGW$) on the real frequency axis at $O(N^3)$ cost without analytic continuation. Step 0 prepares `interp_points.dat` (k-means plus Coulomb refinement; [Interpolation points](../../theory/centroid-selection.md)) and `onebody.h5` ($T+V^{\mathrm{ion}}$, velocity dipoles, Berry links; [Velocity operator](../../theory/velocity-operator.md)).

<figure class="flowchart" markdown>
[![Full-frequency GW driver](../../assets/figures/g0.png)](../../assets/figures/g0.png)
<figcaption><strong>Fig. G0.</strong> Four tangential GW stages; the dark strip loops QSGW back to stage 2.</figcaption>
</figure>

## 1. ISDF basis and bare Coulomb {: #isdf }

Stage 1 fits pair-density interpolation vectors $\zeta_{\bq\mu}(\bG)$ onto $N_\mu$ points $\br_\mu$ via factored $\bG$-space projectors (`[expert] zeta_rcond = 1e-8`) and contracts them on the fly into $V_\bq$ inside `tmp/interactions.h5` [4] ([ISDF and V(q)](../../theory/isdf.md#isdf-fit)):

$$
\begin{aligned}
\psi^*_{m\bk}(\br)\psi_{n,\bk+\bq}(\br) &\approx \sum_\mu\zeta_{\bq\mu}(\br)\psi^*_{m\bk}(\br_\mu)\psi_{n,\bk+\bq}(\br_\mu), \\
V_\bq(\mu,\nu) &= \frac{1}{V_{\mathrm{cell}}}\sum_{|\bq+\bG|^2\le E_V}\zeta^*_{\bq\mu}(\bG)\,v(\bq+\bG)\,\zeta_{\bq\nu}(\bG).
\end{aligned}\tag{1}
$$

## 2. Screening and the tangential model {: #screening }

Stage 2 accumulates $\chi^0_\bR(t)$ on the Born–von Kármán lattice [5], transforms to frequency via minimax time rules ([Time–frequency](../../theory/time-frequency.md#response)), and solves one $N_\mu\times N_\mu$ Dyson equation per irreducible $\bq$ (Fig. G3):

$$
\begin{aligned}
\chi^0_\bR(\br_\mu,\br_\nu;t) &= -i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t), \\
W_\bq(z) &= \big[I-V_\bq\chi^0_\bq(z)\big]^{-1}V_\bq.
\end{aligned}\tag{2}
$$

<figure class="flowchart" markdown>
[![Independent-particle response and RPA screening](../../assets/figures/g3.png)](../../assets/figures/g3.png)
<figcaption markdown="span"><strong>Fig. G3.</strong> Minimax time nodes, $\bR$-space $\chi^0$ accumulation, and per-$\bq$ Dyson solves.</figcaption>
</figure>

`"tangential"` projects $W^c_\bq = W_\bq - V_\bq$ from 18–40 complex probes (divided differences on the upper line; Hermite $\partial_s$ derivatives, $s=z^2$, only at coinciding imaginary-axis points) plus moments $M_1, M_3$ onto $K_\bq \le N_\mu$ shared real poles ([Tangential W](../../theory/tangential-w.md#loewner)); `screening = "bse_ladder"` replaces RPA inversion with a Krylov resolvent ([Ladder W](../../theory/ladder-w.md#vertex)):

$$
\begin{aligned}
W^c_\bq(\mu,\nu;z) &= \sum_j b_{j\bq}(\mu)b^*_{j\bq}(\nu)\!\left[\frac{1}{z-\Omega_{j\bq}}-\frac{1}{z+\Omega_{j\bq}}\right], \\
W^c_\bq(\mu,\nu;t) &= -i\sum_j b_{j\bq}(\mu)b^*_{j\bq}(\nu)e^{-i\Omega_{j\bq}|t|}.
\end{aligned}\tag{3}
$$

## 3. Self-energy and frequency treatments {: #sigma }

Stage 3 evaluates static exchange $\Sigma^x$ as one $\bk$-convolution and dynamic correlation $\Sigma^c$ as an equal-time product (Fig. G4), folding each node onto the real axis ($\eta = \texttt{broadening}$) via mixed real- and imaginary-time transforms (Fig. G6; [Time–frequency](../../theory/time-frequency.md#windows)):

$$
\begin{aligned}
\Sigma^x_\bk(\br_\mu,\br_\nu) &= \frac{i}{N_k}\sum_\bq G^<_{\bk-\bq}(\br_\mu,\br_\nu;0)\,V_\bq(\mu,\nu), \\
\Sigma^c_\bR(\br_\mu,\br_\nu;t) &= i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t) \qquad (t \gtrless 0).
\end{aligned}\tag{4}
$$

<figure class="flowchart" markdown>
[![Σ at one time node: the G·W kernel](../../assets/figures/g4.png)](../../assets/figures/g4.png)
<figcaption markdown="span"><strong>Fig. G4.</strong> Real-time $G^{\gtrless}\cdot W^c$ kernel in $\bR$ space folded to target frequencies.</figcaption>
</figure>

<figure class="flowchart" markdown>
[![Dynamic correlation Σ(ω): branches, windows and time rules](../../assets/figures/g6.png)](../../assets/figures/g6.png)
<figcaption markdown="span"><strong>Fig. G6.</strong> Causal branches of $\Sigma^c(\omega)$ split into product windows with minimax time rules.</figcaption>
</figure>

<span id="sig-treat"></span>`[gw] frequency_dependence` selects `"tangential"`, `"gn_ppm"`, `"hl_ppm"` [2] (BerkeleyGW's default; one-shot 2D/3D $G_0W_0$ via the $\bG$-space $f$-sum rule, [Hybertsen–Louie PPM](../../theory/frequency-treatments.md#hl-ppm)), `"cohsex"`, `"hf"`, or `"cd"` ([Frequency treatments](../../theory/frequency-treatments.md#compare), [Contour deformation](../../theory/contour-deformation.md)).

## 4. Quasiparticles, q → 0 head, and band extrapolation {: #qp }

Stage 4 builds the Mode-A Hermitian self-energy [3] ($\mathrm{Re}[M]\equiv\tfrac{1}{2}(M+M^\dagger)$) with $T+V^{\mathrm{ion}}$ from `onebody.h5`:

$$
\begin{aligned}
\Sigma^{\mathrm{QSGW}}_{mn\bk} &= \tfrac{1}{2}\,\mathrm{Re}\big[\Sigma^{xc}_{\bk}(E_{m\bk})+\Sigma^{xc}_{\bk}(E_{n\bk})\big]_{mn}, \\
H_\bk &= T+V^{\mathrm{ion}}+V^{\mathrm H}+\Sigma^{\mathrm{QSGW}}.
\end{aligned}\tag{5}
$$

`"g0w0"` diagonalizes $H_\bk$ once alongside `eqp0.dat` and `eqp1.dat`; `"qsgw"` rotates $\psi^{\mathrm{QP}}=U\psi$ and Anderson-mixes $H_\bk$ ([QSGW](../../theory/qsgw.md)). Analytic $\bq\to 0$ heads enter from `onebody.h5` ([q → 0 head](../../theory/q0-head.md), [Metals](../../theory/metals.md)), and dynamic modes extrapolate high-band tails ([Band extrapolation](../../theory/band-extrapolation.md)).

## 5. Four-current GW {: #four-current }

`relativity = "4c"` pairs Pauli charge with kinetic-balance Dirac current $J^i$ and transverse photon $t_{ij}$ ([ISDF spinors](../../theory/isdf.md#isdf-spin)): `[gw] bispinor_route = "bare_transverse"` adds static Breit exchange; `"full_tangential"` solves coupled CC/CT/TT screening.

## References {: #refs }

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. M. S. Hybertsen & S. G. Louie, *PRB* **34**, 5390 (1986); R. W. Godby & R. J. Needs, *PRL* **62**, 1169 (1989).
3. T. Kotani, M. van Schilfgaarde, & S. V. Faleev, *PRB* **76**, 165106 (2007).
4. J. Lu & L. Ying, *JCP* **302**, 329 (2015).
5. H. N. Rojas, R. W. Godby, & R. J. Needs, *PRL* **74**, 1827 (1995).
