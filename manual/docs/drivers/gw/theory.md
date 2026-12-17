---
driver: gw
page: theory
---

# Theory

`lorrax gw` Equations evaluated across the four stages of the GW driver.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="theory" data-treatment="tangential"></div>

In plane-wave BerkeleyGW, `epsilon.x` and `sigma.x` form plane-wave matrix elements $M_{mn}(\bk,\bq,\bG)$, invert $N_G \times N_G$ dielectric matrices on a frequency grid, and sum explicitly over band pairs ($O(N^4)$). `lorrax gw` solves the same Hedin GW equations [1] ($\hbar=1$, Ry, $\chi^0=-iGG$, $\Sigma=iGW$) at $O(N^3)$ cost directly on the **real frequency axis** across four stages: ISDF compresses pair densities onto $N_\mu$ real-space points and builds $V_\bq$; minimax time–frequency transforms evaluate $\chi^0_\bq(z)$ and the tangential model condenses $W^c_\bq(z)$ into shared real poles; mixed **real-time to real-frequency** and **imaginary-time to real-frequency** transforms integrate $\Sigma^c(\omega)$ straight onto the real axis without analytic continuation; and Stage 4 forms a static Hermitian quasiparticle Hamiltonian $H_\bk$ alongside diagonal `eqp0.dat` and `eqp1.dat`.

<figure class="flowchart" markdown>
[![Full-frequency GW driver](../../assets/figures/g0.png)](../../assets/figures/g0.png)
<figcaption><strong>Fig. G0.</strong> Four tangential GW stages; the dark strip loops QSGW back to stage 2.</figcaption>
</figure>

## 1. ISDF basis and bare Coulomb {: #isdf }

Rather than storing $O(N_b^2)$ plane-wave matrix elements $M_{mn}(\bk,\bq,\bG)$ and carrying $N_G \times N_G$ matrices through every frequency step, Stage 1 builds a compact real-space basis that reconstructs every orbital product from its values at $N_\mu$ symmetry-closed points $\br_\mu$. Once the band-independent interpolation vectors $\zeta_{\bq\mu}$ are fit and contracted against the bare Coulomb kernel, every later GW and BSE operator shrinks to an $N_\mu \times N_\mu$ matrix [4]:

$$
\begin{aligned}
\psi^*_{m\bk}(\br)\psi_{n,\bk+\bq}(\br) &\approx \sum_\mu\zeta_{\bq\mu}(\br)\psi^*_{m\bk}(\br_\mu)\psi_{n,\bk+\bq}(\br_\mu), \\
V_\bq(\mu,\nu) &= \frac{1}{V_{\mathrm{cell}}}\sum_{|\bq+\bG|^2\le E_V}\zeta^*_{\bq\mu}(\bG)v(\bq+\bG)\zeta_{\bq\nu}(\bG).
\end{aligned}\tag{1}
$$

Factoring the least-squares normal equations through $\bG$-space band projectors avoids ever building pair densities on the real-space grid. A rank-truncated pseudo-inverse (`zeta_rcond = 1e-8`) contracts $\zeta_{\bq\mu}(\bG)$ directly into $V_\bq$ inside `tmp/interactions.h5` ([ISDF and V(q)](../../theory/isdf.md#isdf-fit)).

<figure class="flowchart" markdown>
[![ζ fit and bare Coulomb](../../assets/figures/g1.png)](../../assets/figures/g1.png)
<figcaption markdown="span"><strong>Fig. G1.</strong> Factored $\bG$-space projectors, $\bk$-convolution, pseudo-inverse $\zeta$ solve, and contraction into $V_\bq$.</figcaption>
</figure>

## 2. Screening and the tangential model {: #screening }

In frequency space, computing $\chi^0_\bq(z)$ requires a quartic sum over every occupied–unoccupied band pair at every frequency. Moving to imaginary or complex time separates occupied and empty bands into an equal-time product of single-particle Green's functions on $\br_\mu$ [5], transformed back via minimax quadrature to drive one $N_\mu \times N_\mu$ Dyson solve per irreducible $\bq$:

$$
\chi^0_\bR(\br_\mu,\br_\nu;t)=-iG^{\gtrless}_\bR(\br_\mu,\br_\nu;t)G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t),\qquad
W_\bq(z)=\big[I-V_\bq\chi^0_\bq(z)\big]^{-1}V_\bq.\tag{2}
$$

<figure class="flowchart" markdown>
[![Independent-particle response and RPA screening](../../assets/figures/g3.png)](../../assets/figures/g3.png)
<figcaption markdown="span"><strong>Fig. G3.</strong> Minimax time nodes, $\bR$-space $\chi^0$ accumulation, and per-$\bq$ Dyson solves.</figcaption>
</figure>

Evaluating $W^c_\bq = W_\bq - V_\bq$ across hundreds of real frequencies would still be expensive, so `"tangential"` applies Loewner–Hermite projection to $W^c_\bq$ and $\partial_z W^c_\bq$ at 18–40 complex probes—anchored by high-frequency moments $M_1, M_3$—to extract $K_\bq \le N_\mu$ shared positive real poles with positive semidefinite residues $b_{j\bq}b^\dagger_{j\bq}$ ([Tangential W](../../theory/tangential-w.md#loewner)):

$$
\begin{aligned}
W^c_\bq(\mu,\nu;z) &= \sum_j b_{j\bq}(\mu)b^*_{j\bq}(\nu)\!\left[\frac{1}{z-\Omega_{j\bq}}-\frac{1}{z+\Omega_{j\bq}}\right], \\
W^c_\bq(\mu,\nu;t) &= -i\sum_j b_{j\bq}(\mu)b^*_{j\bq}(\nu)e^{-i\Omega_{j\bq}|t|}.
\end{aligned}\tag{3}
$$

With `screening = "bse_ladder"`, a matrix-free Krylov resolvent replaces RPA inversion ([Ladder vertex corrections](../../theory/ladder-w.md#vertex)).

## 3. Self-energy and frequency treatments {: #sigma }

Like $\chi^0$, the correlation self-energy $\Sigma^c = iG * W^c$ is a frequency convolution that collapses to a pointwise product on the time axis, avoiding both $O(N^4)$ state–pole sums and analytic continuation from the imaginary axis. Because every pole model has an analytic transform $W^c_\bq(\mu,\nu;t)$ on the real time axis, LORRAX integrates $\Sigma^c$ straight onto the broadened real frequency axis.

Bare exchange $\Sigma^x_\bk(\br_\mu,\br_\nu)=\frac{i}{N_k}\sum_\bq G^<_{\bk-\bq}(\br_\mu,\br_\nu;0)\,V_\bq(\mu,\nu)$ is one static $\bk$-convolution. Every pole model enters the same correlation kernel $\Sigma^c_\bR(\br_\mu,\br_\nu;t)=iG^{\gtrless}_\bR(\br_\mu,\br_\nu;t)W^c_\bR(\mu,\nu;t)$ ($t \gtrless 0$, Fig. G4), evaluated one time node at a time and transformed to the real axis ($\eta = \texttt{broadening}$, default `0.25` eV) using **real-time to real-frequency** rules on the low-energy resonant window and ~8-node **imaginary-time to real-frequency** rules on high-energy windows (Fig. G6). Real-time node counts scale linearly as $(\omega_{\max}-\omega_{\min})/\eta$, so `sigma_omega_range` and `broadening` govern $\Sigma$ runtime while extra empty bands add almost no nodes ([Time–frequency transforms](../../theory/time-frequency.md#windows)).

<figure class="flowchart" markdown>
[![Σ at one time node: the G·W kernel](../../assets/figures/g4.png)](../../assets/figures/g4.png)
<figcaption markdown="span"><strong>Fig. G4.</strong> Real-time $G^{\gtrless}\cdot W^c$ kernel in $\bR$ space folded to target frequencies.</figcaption>
</figure>

<figure class="flowchart" markdown>
[![Dynamic correlation Σ(ω): branches, windows and time rules](../../assets/figures/g6.png)](../../assets/figures/g6.png)
<figcaption markdown="span"><strong>Fig. G6.</strong> Causal branches of $\Sigma^c(\omega)$ split into product windows with minimax time rules.</figcaption>
</figure>

<span id="sig-treat"></span>`[gw] frequency_dependence` selects the $W^c$ model ([Frequency treatments](../../theory/frequency-treatments.md#compare)):

| Mode | Sampling & model | Scope |
|---|---|---|
| `"tangential"` | Line + imag. ladder + $M_1,M_3$; shared real poles | Production full-frequency (insulators, metals, broken TRS) |
| `"gn_ppm"` | $W(0),W(i\omega_p)$; single pole per $(\mu,\nu)$ | Insulator default (fast, supports broken TRS) |
| `"hl_ppm"` | $W(0)$ + 200 Ry real-frequency probe; single pole per $(\mu,\nu)$ | Insulators with TRS (no plane-wave $f$-sum) [2] |
| `"cd"` | Imag. GL + real-axis knots; exact ISDF $W^c$ | One-shot benchmark ([CD](../../theory/contour-deformation.md)) |
| `"cohsex"` | Static $W(0)$ only | Static screening reference |

Bare exchange without correlation ($\Sigma^c = 0$) is also available via `"hf"`.

## 4. Quasiparticles, q → 0 head, and band extrapolation {: #qp }

Standard one-shot $G_0W_0$ updates only the diagonal quasiparticle energies while leaving the DFT wavefunctions unchanged. To capture band hybridization—and to support self-consistent QSGW or rotated orbitals in BSE—LORRAX also constructs a static, Hermitian quasiparticle Hamiltonian $H_\bk$ in the DFT basis alongside the familiar diagonal shifts. Specifically, it assembles Kotani–van Schilfgaarde–Faleev Mode-A Hermitian $\Sigma^{\mathrm{QSGW}}$ [3] with $T+V^{\mathrm{ion}}$ from [`onebody.h5`](../../utilities/onebody.md) (`/kin_ion`):

$$
\Sigma^{\mathrm{QSGW}}_{mn\bk}=\tfrac{1}{2}\big[\mathrm{Re}\,\Sigma^{xc}_{\bk}(E_{m\bk})+\mathrm{Re}\,\Sigma^{xc}_{\bk}(E_{n\bk})\big]_{mn},\qquad
H_\bk=T+V^{\mathrm{ion}}+V^{\mathrm H}+\Sigma^{\mathrm{QSGW}},\tag{4}
$$

where $\mathrm{Re}[M] \equiv \tfrac{1}{2}(M + M^\dagger)$ denotes the Hermitian part of $M$. One-shot `"g0w0"` diagonalizes $H_\bk$ once alongside diagonal `eqp0.dat` and $Z$-linearized `eqp1.dat` (Fig. G11); `"qsgw"` rotates $\psi^{\mathrm{QP}}=U\psi$ and iterates $H_\bk$ with Anderson mixing ([QSGW](../../theory/qsgw.md)). The $\bq\to 0$ head is integrated analytically from `onebody.h5` (`/dipole`, updated via `/parallel_transport` Berry connection in QSGW; [q → 0 head](../../theory/q0-head.md), [Metals](../../theory/metals.md)), while dynamic modes extrapolate $\Sigma^c$ across three band brackets ([Band extrapolation](../../theory/band-extrapolation.md)).

<figure class="flowchart" markdown>
[![One-shot quasiparticles](../../assets/figures/g11.png)](../../assets/figures/g11.png)
<figcaption markdown="span"><strong>Fig. G11.</strong> Static Hermitian $\Sigma^{\mathrm{QSGW}}$, diagonalization of $H_\bk$, and <code>eqp0.dat</code> / <code>eqp1.dat</code> outputs.</figcaption>
</figure>

## 5. Four-current GW {: #four-current }

`relativity = "4c"` keeps the two-component Pauli charge (avoiding relativistic-pseudopotential double-counting) while coupling the kinetic-balance Dirac current $J^i$ to the transverse photon $t_{ij}$ ([ISDF spinors](../../theory/isdf.md#isdf-spin)): `[gw] bispinor_route = "bare_transverse"` adds static Breit exchange, whereas `"full_tangential"` solves coupled full-frequency charge/transverse (CC/CT/TT) screening for magnets.

## References {: #refs }

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. M. S. Hybertsen & S. G. Louie, *PRB* **34**, 5390 (1986); R. W. Godby & R. J. Needs, *PRL* **62**, 1169 (1989).
3. T. Kotani, M. van Schilfgaarde, & S. V. Faleev, *PRB* **76**, 165106 (2007).
4. J. Lu & L. Ying, *JCP* **302**, 329 (2015).
5. H. N. Rojas, R. W. Godby, & R. J. Needs, *PRL* **74**, 1827 (1995).
