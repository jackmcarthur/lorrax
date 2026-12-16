---
driver: gw
page: theory
---

# Theory

`lorrax gw` (`gw.gw_jax`) Equations evaluated across the four stages of the GW driver.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="theory" data-treatment="tangential"></div>

`lorrax gw` solves Hedin's GW equations [1] in real time ($\hbar=1$, Ry, $\chi^0=-iGG$, $\Sigma=iGW$) across four stages: ISDF compression into $V_\bq$, real-time screening $W_\bq(z)$, real-axis $\Sigma(\omega)$ integration, and diagonalization of a static Hermitian quasiparticle Hamiltonian.

<figure class="flowchart" markdown>
[![Full-frequency GW driver](../../assets/figures/g0.png)](../../assets/figures/g0.png)
<figcaption><strong>Fig. G0.</strong> Four tangential GW stages; the dark strip loops QSGW back to stage 2.</figcaption>
</figure>

## 1. ISDF basis and bare Coulomb {: #isdf }

LORRAX compresses pair densities onto $N_\mu$ orbit-closed interpolation points $\br_\mu$ via shared interpolation vectors $\zeta_{\bq\mu}$ [4]:

$$
\psi^*_{m\bk}(\br)\psi_{n\bk+\bq}(\br)\approx\sum_\mu\zeta_{\bq\mu}(\br)\psi^*_{m\bk}(\br_\mu)\psi_{n\bk+\bq}(\br_\mu),\qquad
V_\bq(\mu,\nu)=\sum_{|\bq+\bG|^2\le E_{\mathrm{cut}}}\zeta^*_{\bq\mu}(\bG)v(\bq+\bG)\zeta_{\bq\nu}(\bG).\tag{1}
$$

Factoring the least-squares normal equations through $\bG$-space band projectors avoids ever building pair densities on the real-space grid. A rank-truncated pseudo-inverse (`zeta_rcond = 1e-8`) contracts $\zeta_{\bq\mu}(\bG)$ directly into $V_\bq$ inside `tmp/interactions.h5` ([ISDF and V(q)](../../theory/isdf.md#isdf-fit)).

<figure class="flowchart" markdown>
[![ζ fit and bare Coulomb](../../assets/figures/g1.png)](../../assets/figures/g1.png)
<figcaption markdown="span"><strong>Fig. G1.</strong> Factored $\bG$-space projectors, $\bk$-convolution, pseudo-inverse $\zeta$ solve, and contraction into $V_\bq$.</figcaption>
</figure>

## 2. Screening and the tangential model {: #screening }

In space–time [5], $\chi^0$ is an equal-time product of Green's functions on $\br_\mu$, transformed via minimax quadrature to feed one Dyson solve per irreducible $\bq$:

$$
\chi^0_\bR(\br_\mu,\br_\nu;t)=-iG^{\gtrless}_\bR(\br_\mu,\br_\nu;t)G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t),\qquad
W_\bq(z)=\big[I-V_\bq\chi^0_\bq(z)\big]^{-1}V_\bq.\tag{2}
$$

<figure class="flowchart" markdown>
[![Independent-particle response and RPA screening](../../assets/figures/g3.png)](../../assets/figures/g3.png)
<figcaption markdown="span"><strong>Fig. G3.</strong> Minimax time nodes, $\bR$-space $\chi^0$ accumulation, and per-$\bq$ Dyson solves.</figcaption>
</figure>

On `"tangential"`, Loewner–Hermite projection of $W^c=W-V$ and $\partial_zW^c$ across 18–40 complex probes—anchored by moments $M_1,M_3$—extracts $K_\bq\le N_\mu$ shared positive real poles with positive semidefinite residues $b_{j\bq}b^\dagger_{j\bq}$ ([Tangential W](../../theory/tangential-w.md#loewner)):

$$
W^c_\bq(\mu,\nu;z)=\sum_j b_{j\bq}(\mu)b^*_{j\bq}(\nu)\!\left[\frac{1}{z-\Omega_{j\bq}}-\frac{1}{z+\Omega_{j\bq}}\right]\;\Longleftrightarrow\; W^c_\bq(\mu,\nu;t)=-i\sum_j b_{j\bq}(\mu)b^*_{j\bq}(\nu)e^{-i\Omega_{j\bq}|t|}.\tag{3}
$$

With `screening = "bse_ladder"`, a matrix-free Krylov resolvent replaces RPA inversion ([Ladder vertex corrections](../../theory/ladder-w.md#vertex)).

## 3. Self-energy and frequency treatments {: #sigma }

Bare exchange $\Sigma^x_\bk=i\sum_\bq G^<_{\bk-\bq}(0)V_\bq$ is one static $\bk$-convolution. Every pole model enters the same correlation kernel $\Sigma^c_\bR(t)=iG^{\gtrless}_\bR(t)W^c_\bR(t)$ (Fig. G4), folded onto the real axis with retarded broadening $\eta$ (`broadening = 0.25` eV) via product-window minimax rules (Fig. G6). Crossing-window node counts scale as $(\omega_{\max}-\omega_{\min})/\eta$, so `sigma_omega_range` and `broadening` govern $\Sigma$ runtime ([Time–frequency transforms](../../theory/time-frequency.md#windows)).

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
| `"tangential"` | Line + imag. ladder + $M_1,M_3$; shared real poles | Production (insulators, metals, broken TRS) |
| `"gn_ppm"` | $W(0),W(i\omega_p)$; single pole per $(\mu,\nu)$ | Insulator default (fast, broken TRS) |
| `"hl_ppm"` | $W(0),W(\omega_p)$; single pole + $f$-sum head | Insulators with TRS [2] |
| `"cd"` | Imag. GL + real-axis knots; exact ISDF $W^c$ | One-shot benchmark ([CD](../../theory/contour-deformation.md)) |
| `"cohsex"` / `"hf"` | Static $W(0)$ / $\Sigma^c=0$ | Static reference / bare exchange |

## 4. Quasiparticles, q → 0 head, and band extrapolation {: #qp }

LORRAX assembles Kotani–van Schilfgaarde–Faleev Mode-A Hermitian $\Sigma^{\mathrm{QSGW}}$ in the DFT basis [3] with $T+V^{\mathrm{ion}}$ from `onebody.h5` (`/kin_ion`):

$$
\Sigma^{\mathrm{QSGW}}_{mn\bk}=\tfrac{1}{2}\mathrm{Re}\big[\Sigma^{xc}_{mn\bk}(E_{m\bk})+\Sigma^{xc}_{mn\bk}(E_{n\bk})\big],\qquad
H_\bk=T+V^{\mathrm{ion}}+V^{\mathrm H}+\Sigma^{\mathrm{QSGW}}.\tag{4}
$$

One-shot `"g0w0"` diagonalizes $H_\bk$ once alongside diagonal `eqp0.dat` and $Z$-linearized `eqp1.dat` (Fig. G11); `"qsgw"` rotates $\psi^{\mathrm{QP}}=U\psi$ and iterates $H_\bk$ with Anderson mixing ([QSGW](../../theory/qsgw.md)). The $\bq\to 0$ head is integrated analytically from `onebody.h5` (`/dipole`, updated via `/parallel_transport` Berry curvature in QSGW; [q → 0 head](../../theory/q0-head.md), [Metals](../../theory/metals.md)), while dynamic modes extrapolate $\Sigma^c$ across three band brackets ([Band extrapolation](../../theory/band-extrapolation.md)).

<figure class="flowchart" markdown>
[![One-shot quasiparticles](../../assets/figures/g11.png)](../../assets/figures/g11.png)
<figcaption markdown="span"><strong>Fig. G11.</strong> Static Hermitian $\Sigma^{\mathrm{QSGW}}$, diagonalization of $H_\bk$, and <code>eqp0.dat</code> / <code>eqp1.dat</code> outputs.</figcaption>
</figure>

## 5. Four-current GW {: #four-current }

`relativity = "4c"` keeps the two-component Pauli charge (avoiding relativistic-pseudopotential double-counting) while coupling the kinetic-balance Dirac current $J^i$ to the transverse photon $t_{ij}$ ([ISDF spinors](../../theory/isdf.md#isdf-spin)): `"bare_transverse"` adds static Breit exchange, whereas `"full_tangential"` solves coupled full-frequency CC/CT/TT screening for magnets.

## References {: #refs }

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. M. S. Hybertsen & S. G. Louie, *PRB* **34**, 5390 (1986); R. W. Godby & R. J. Needs, *PRL* **62**, 1169 (1989).
3. T. Kotani, M. van Schilfgaarde, & S. V. Faleev, *PRB* **76**, 165106 (2007).
4. J. Lu & L. Ying, *JCP* **302**, 329 (2015).
5. H. N. Rojas, R. W. Godby, & R. J. Needs, *PRL* **74**, 1827 (1995).
