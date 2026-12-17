# Physics overview

`LORRAX` Real-space, real-axis GW and Bethe–Salpeter equations: ISDF compression, minimax time–frequency transforms, full-frequency screening, and matrix-free BSE.
{: .page-summary }

In the GW approximation ($\Gamma = 1$), Hedin's equations [1] define the independent-particle polarizability $\chi^0$, the dynamically screened Coulomb interaction $W$, and the electron self-energy $\Sigma$:

$$
\begin{aligned}
\chi^0(1,2) &= -i\,G(1,2)\,G(2,1), \\
W(1,2) &= v(1,2) + \int d(3,4)\,v(1,3)\,\chi^0(3,4)\,W(4,2), \\
\Sigma(1,2) &= i\,G(1,2)\,W(1^+,2).
\end{aligned}
$$

Standard plane-wave GW codes (such as BerkeleyGW) evaluate these equations in reciprocal space [2]. Introducing the plane-wave matrix elements $M_{mn}(\bk,\bq,\bG) = \langle m,\bk+\bq | e^{i(\bq+\bG)\cdot\br} | n\bk \rangle$, the polarizability takes the Adler–Wiser sum-over-states form

$$
\chi^0_{\bG\bG'}(\bq,\omega) = \sum_{cv\bk} M^*_{cv}(\bk,\bq,\bG)\,M_{cv}(\bk,\bq,\bG')\left[\frac{1}{\omega - (E_{c,\bk+\bq} - E_{v\bk}) + i0^+} - \frac{1}{\omega + (E_{c,\bk+\bq} - E_{v\bk}) - i0^+}\right],
$$

followed by $N_G \times N_G$ inversions $W_{\bG\bG'}(\bq,\omega) = \big[\delta_{\bG\bG''} - v(\bq+\bG)\chi^0_{\bG\bG''}(\bq,\omega)\big]^{-1} v(\bq+\bG')$ and explicit frequency convolutions for $\Sigma = iGW$. Summing explicitly over $(c, v)$ band pairs and $\bk$-point pairs scales as $O(N^4)$ in atom count $N$ (and $O(N^6)$ for the Bethe–Salpeter equation), while requiring separate shifted- and fine-grid DFT wavefunctions for optical absorption. The space–time method [3] lowers GW scaling to $O(N^3)$, but conventional implementations stay on the imaginary axis and rely on ill-posed analytic continuation to recover real frequencies.

LORRAX achieves $O(N^3)$ GW and $O(N^4)$ BSE directly on the **real frequency axis** from a single coarse DFT grid through four methods, introduced in order below:

1. **ISDF spatial compression** — replaces $N_G \times N_G$ plane-wave matrices with compact $N_\mu \times N_\mu$ operators on $N_\mu \ll N_r$ real-space interpolation points $\br_\mu$.
2. **Minimax time–frequency transforms on the real axis** — evaluates $\chi^0$ and $\Sigma^c$ as equal-time products and lattice FFTs using real-time quadratures near $E_F$ and imaginary-time quadratures on high-energy tails, with no analytic continuation.
3. **A compact real-axis full-frequency screening model** — samples $W^c_\bq(z)$ at a few tens of smooth complex frequencies and represents its spectrum as shared real poles that integrate directly onto the real axis.
4. **Matrix-free BSE with direct fine-grid interpolation** — applies $H^{\mathrm{BSE}} X$ matrix-free on the $N_\mu$ points while interpolating orbitals, quasiparticle energies, and range-split $W(0)$ onto dense fine grids and finite exciton momentum $\bQ$.

## 1. ISDF compression and scaling {: #isdf }

Interpolative separable density fitting (ISDF) [4] reconstructs every orbital pair density across the unit cell from its values at $N_\mu$ orbit-closed real-space points $\br_\mu$:

$$
\psi^*_{m\bk}(\br)\,\psi_{n,\bk+\bq}(\br) \approx \sum_{\mu=1}^{N_\mu} \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n,\bk+\bq}(\br_\mu).
$$

Contracting the band-independent interpolation vectors $\zeta_{\bq\mu}(\bG)$ once with the bare Coulomb kernel defines the $N_\mu \times N_\mu$ bare Coulomb matrix ([ISDF and V(q)](isdf.md)):

$$
V_\bq(\mu,\nu) = \frac{1}{V_{\mathrm{cell}}}\sum_{|\bq+\bG|^2 \le E_V} \zeta^*_{\bq\mu}(\bG)\,v(\bq+\bG)\,\zeta_{\bq\nu}(\bG).
$$

Every two-particle operator—$V_\bq$, $\chi^0_\bq$, $W_\bq$, $\Sigma$, and the BSE kernels—closes inside $N_\mu \times N_\mu$ algebra. Because $N_b$ and $N_\mu$ grow linearly with atom count $N$ at fixed $\bk$-grid while lattice FFTs replace $\bk$-pair sums, scaling drops along both axes:

| Scaling axis | Plane-wave (e.g., BerkeleyGW) | LORRAX |
|---|---|---|
| Atoms $N$ (fixed $\bk$-grid) | $O(N^4)$ GW · $O(N^6)$ BSE | $O(N^3)$ GW · $O(N^4)$ BSE |
| $\bk$-points $N_k$ (fixed cell) | $O(N_k^2)$ GW and BSE | $O(N_k \log N_k)$ GW and BSE |

The GPU memory bottleneck is inverting $\varepsilon_\bq(\omega) = I - V_\bq\chi^0_\bq(\omega)$ for one $(\bq, \omega)$. Each $N_\mu \times N_\mu$ `complex128` matrix takes $16 N_\mu^2$ bytes ($16 N_\mu^2/P$ per GPU on a square $P = p^2$ mesh), with roughly 4–5 copies live in GN-PPM and up to ~20 peak copies during full-frequency pole fitting. Three-tier residency (GPU HBM, host RAM, scratch disk) keeps device memory independent of $N_q$ ($N_q^0$). At the default `eqp_tolerance = 5.0` meV, off-grid Coulomb refinement gives $N_\mu \approx 3 N_b$ for SOC spinors and $N_\mu \approx 5 N_b$ for scalar runs ([interpolation-point selection](centroid-selection.md))—fitting ~10k / ~15k spinor bands in GN-PPM or ~6k / ~9k in full-frequency GW on one 4×40 GB / 4×80 GB GPU node ([Running on clusters](../using/clusters.md#workspace-heuristics)).

## 2. Space–time evaluation on the real frequency axis {: #space-time }

On the points $\br_\mu$, the time-ordered Green's function separates into single-band empty ($t > 0$) and occupied ($t < 0$) sums:

$$
\begin{aligned}
G^>_\bk(\br_\mu,\br_\nu;t) &= -i \sum_n (1 - f_{n\bk})\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t} && (t > 0), \\
G^<_\bk(\br_\mu,\br_\nu;t) &= +i \sum_n f_{n\bk}\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t} && (t < 0).
\end{aligned}
$$

Fourier-transforming $\bk \to \bR$ onto the Born–von Kármán supercell lattice converts the frequency and momentum convolutions of $\chi^0$ and $\Sigma^c$ into equal-time products [3]:

$$
\begin{aligned}
\chi^0_\bR(\br_\mu,\br_\nu;t) &= -i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t), \\
\Sigma^c_\bR(\br_\mu,\br_\nu;t) &= i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t), \qquad t \gtrless 0,
\end{aligned}
$$

with bare exchange given by the equal-time limit $\Sigma^x_\bk(\br_\mu,\br_\nu) = i\sum_\bq G^<_{\bk-\bq}(\br_\mu,\br_\nu;0)\,V_\bq(\mu,\nu)$ (omitting $1/N_k$ and spin factors; full normalizations appear in [frequency treatments](frequency-treatments.md#frame-time)). Building $G^{\gtrless}$ one time node at a time avoids storing any time-indexed arrays and replaces explicit $(c,v)$ pair sums with single-band GEMMs and $O(N_k \log N_k)$ FFTs.

## 3. Full-frequency screening model {: #screening }

In the ISDF basis, the Dyson equation for the correlation part of the screened interaction is

$$
W^c_\bq(z) = \big[I - V_\bq\,\chi^0_\bq(z)\big]^{-1} V_\bq - V_\bq.
$$

Rather than solving this inversion at hundreds of real frequencies or using ill-posed analytic continuation, LORRAX's [tangential model](tangential-w.md) samples $W^c_\bq(z)$ at 18–40 smooth complex frequencies and projects the underlying RPA excitation spectrum onto $K_\bq \le N_\mu$ shared real poles $(\Omega_{p\bq}, b_{p\bq})$. Its time-domain form is a closed sum of exponentials:

$$
W^c_\bq(\mu,\nu;t) = -i \sum_{p=1}^{K_\bq} b_{p\bq}(\mu)\,b^*_{p\bq}(\nu)\,e^{-i\Omega_{p\bq}|t|}.
$$

Because both $G^{\gtrless}(t)$ and $W^c(t)$ are sums of known exponentials, LORRAX partitions them by energy—applying a **real-time to real-frequency** quadrature only inside the narrow resonant window around $E_F$, and ~8-node **imaginary-time to real-frequency** minimax rules to all high-energy tails ([time–frequency transforms](time-frequency.md)). Fast plasmon-pole models (`"gn_ppm"`, `"hl_ppm"`) and exact contour deformation (`"cd"`) are also available ([frequency treatments](frequency-treatments.md)).

## 4. Quasiparticle Hamiltonian and Bethe–Salpeter equation {: #chain }

<span id="approx"></span>Combining $\Sigma^{xc}(\omega) = \Sigma^x + \Sigma^c(\omega)$ with the one-body kinetic and pseudopotential operator from [`onebody.h5`](../utilities/onebody.md) and the live Hartree potential $V^{\mathrm H}$ defines the quasiparticle Hamiltonian in the fixed mean-field basis:

$$
H_\bk = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{\mathrm{QSGW}}_\bk, \qquad H_\bk = U_\bk\,\mathrm{diag}(E^{\mathrm{QP}}_\bk)\,U_\bk^\dagger.
$$

One-shot $G_0W_0$ evaluates $\Sigma^{xc}$ at the DFT eigenvalues ($U_\bk = I$), whereas [QSGW](qsgw.md) iterates $H_\bk$ to self-consistency [5].

From the quasiparticle energies $E^{\mathrm{QP}}_{n\bk}$ and static screening $W_\bq(0)$ archived in `tmp/interactions.h5`, the [BSE driver](../drivers/bse/index.md) solves for neutral excitations $(\Omega_S, A^S_{cv\bk})$ in the electron–hole basis $|cv\bk\rangle$ [5]:

$$
\langle cv\bk|H^{\mathrm{BSE}}|c'v'\bk'\rangle = \big(E^{\mathrm{QP}}_{c\bk}-E^{\mathrm{QP}}_{v\bk}\big)\delta_{cc'}\delta_{vv'}\delta_{\bk\bk'} + \langle cv\bk|K^x - K^d|c'v'\bk'\rangle,
$$

where $K^x$ is bare exchange from $V$ and $K^d$ is direct attraction from $W(0)$, applied matrix-free on the $N_\mu$ points for Davidson diagonalization or Haydock absorption ([BSE theory](../drivers/bse/theory.md)); [exciton-bands](../drivers/exciton-bands/index.md) solves the same equation at finite momentum $\bQ$. Dense fine $\bk$-grids are reached in memory without fine-grid DFT runs via the [H-transform](../utilities/bands.md#how) and [short-/long-range splitting](w-range-splitting.md) of $W(0)$.

Beyond RPA, LORRAX supports electron–hole ladder screening (`screening = "bse_ladder"`, [ladder vertex corrections](ladder-w.md)), analytic $\bq \to 0$ velocity heads from nonlocal UPF projectors ([q → 0 head](q0-head.md), [velocity operator](velocity-operator.md)), band-tail extrapolation ([band extrapolation](band-extrapolation.md)), full space-group and time-reversal unfolding ([symmetry](symmetry.md)), and ab initio Drude/Lindhard screening for metals ([metals](metals.md)).

<figure class="flowchart compact" markdown>
[![Full-frequency GW driver](../assets/figures/g0.png)](../assets/figures/g0.png)
<figcaption markdown="span"><strong>Fig. G0.</strong> GW workflow: (1) ISDF fit and $V_\bq$, (2) $\chi^0 \to W$ and the tangential model of $W^c$, (3) real-axis $\Sigma^c = iG^{\gtrless}W^c$ and $\Sigma^x$, and (4) quasiparticle diagonalization with optional QSGW iteration.</figcaption>
</figure>

## Conventions and notation {: #map }

Operator labels appear as superscripts ($V^{\mathrm H}, \Sigma^x, E^{\mathrm{QP}}_{n\bk}$) and state or momentum indices as subscripts; point-sampled arrays carry $(\br_\mu,\br_\nu)$ whereas $\zeta$-basis operators carry $(\mu,\nu)$. Internally LORRAX uses Rydberg atomic units; `lorrax.in`, `eqp*.dat`, and logs use eV.

### Notation {: #notation }

| Symbol | Quantity |
|---|---|
| $\psi_{n\bk}$, $E_{n\bk}$, $f_{n\bk}$ | Mean-field Bloch orbitals, eigenvalues, and occupations |
| $G^{\gtrless}_\bk(\br_\mu,\br_\nu;t)$ | Greater ($t > 0$) and lesser ($t < 0$) Green's functions |
| $\chi^0_\bq$ | Independent-particle polarizability |
| $V_\bq$, $W_\bq$, $W^c_\bq = W_\bq - V_\bq$ | Bare, screened, and correlation Coulomb matrices |
| $\Omega_{p\bq}$, $b_{p\bq}(\mu)$ | Shared real pole energies and residue vectors of $W^c_\bq$ |
| $\Sigma^x$, $\Sigma^c$, $\Sigma^{xc}$, $\Sigma^{\mathrm{QSGW}}$ | Exchange, correlation, total GW, and static Hermitian QSGW self-energies |
| $V^{\mathrm{ion}}$, $V^{\mathrm H}$ | Ionic pseudopotential and Hartree potential |
| $U_\bk$, $E^{\mathrm{QP}}_{n\bk}$ | Quasiparticle rotation matrices and energies |
| $N_\mu$, $\br_\mu$, $\zeta_{\bq\mu}(\br)$ | ISDF point count, interpolation points, and interpolation vectors |
| $\bR$ | Born–von Kármán supercell lattice vector (Fourier partner of $\bk$) |
| $\eta$ | Real-axis self-energy broadening |
| $K^x$, $K^d$, $A^S_{cv\bk}$, $\Omega_S$ | BSE exchange/direct kernels, exciton amplitudes, and excitation energies |

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. M. S. Hybertsen and S. G. Louie, *Phys. Rev. B* **34**, 5390 (1986).
3. H. N. Rojas, R. W. Godby, and R. J. Needs, *Phys. Rev. Lett.* **74**, 1827 (1995).
4. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015); K. Dong, W. Hu, and L. Lin, *J. Chem. Theory Comput.* **14**, 1311 (2018).
5. T. Kotani, M. van Schilfgaarde, and S. V. Faleev, *Phys. Rev. B* **76**, 165106 (2007); M. Rohlfing and S. G. Louie, *Phys. Rev. B* **62**, 4927 (2000).
