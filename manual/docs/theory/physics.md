# Physics overview

`LORRAX` Real-space, real-axis GW and BSE: core many-body equations, ISDF compression, minimax time–frequency transforms on the real frequency axis, tangential $W(\omega)$, and matrix-free BSE.
{: .page-summary }

Plane-wave GW–BSE codes solve Hedin's equations and the Bethe–Salpeter equation (BSE) via explicit sums over band pairs $(c,v)$ and $\bk$-point pairs ($N_c N_v N_k^2$), inverting $N_G \times N_G$ dielectric matrices across dense frequency grids at $O(N^4)$ cost in GW and $O(N^6)$ in BSE, and requiring separate shifted- and fine-grid DFT wavefunctions for optical absorption. LORRAX evaluates the same GW and BSE equations from a single coarse DFT grid using four algorithmic formulations:

- **ISDF spatial compression.** Reconstructs every orbital pair density from its samples at $N_\mu \ll N_r$ real-space interpolation points $\br_\mu$, replacing $N_G \times N_G$ Coulomb and dielectric operators with compact $N_\mu \times N_\mu$ matrices.
- **Minimax time–frequency transforms on the real frequency axis.** Converts $O(N^4)$ band-pair frequency convolutions in $\chi^0$ and $\Sigma^c$ into $O(N^3)$ equal-time products of Green's functions $G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)$ and $O(N_k \log N_k)$ $\bk$-space FFTs—pairing **real-time to real-frequency** quadratures for resonant states with **imaginary-time to real-frequency** quadratures for high-energy states, without analytic continuation.
- **Tangential shared-pole $W(\omega)$.** Samples dynamic screening $W^c_\bq(z)$ at 18–40 complex frequencies and condenses the RPA excitation spectrum into at most $N_\mu$ shared real poles whose closed-form time transform $W^c_\bq(t)$ integrates $\Sigma^c(\omega)$ directly on the real frequency axis.
- **Matrix-free BSE with ingredient interpolation.** Applies $H^{\mathrm{BSE}} X$ matrix-free on the $N_\mu$ points—scaling cleanly to many hundreds of bands and millions of transitions—while interpolating orbitals, quasiparticle energies, and range-split $W(0)$ onto fine grids and finite $\bQ$ via the [H-transform](../utilities/bands.md#how) and [short-/long-range splitting](w-range-splitting.md).

## Core equations: GW and BSE {: #chain }

<span id="approx"></span>Starting from Kohn–Sham orbitals $\psi_{n\bk}$, energies $E_{n\bk}$, and occupations $f_{n\bk}$ on one coarse $\bk$-grid (`WFN.h5`), LORRAX truncates Hedin's equations at the GW level ($\Gamma = 1$ in $\Sigma = iGW\Gamma$ and $P = -iGG\Gamma$) [1, 2]:

$$
\Sigma(1,2) = i\,G(1,2)\,W(1^+,2), \qquad P(1,2) = \chi^0(1,2) = -i\,G(1,2)\,G(2,1),
$$

with the random-phase-approximation (RPA) Dyson equation for the screened Coulomb interaction and its correlation part $W^c$:

$$
W_\bq(z) = \big[I - V_\bq\,\chi^0_\bq(z)\big]^{-1} V_\bq, \qquad W^c_\bq(z) = W_\bq(z) - V_\bq.
$$

Splitting $\Sigma^{xc}(\omega) = \Sigma^x + \Sigma^c(\omega)$ defines the quasiparticle Hamiltonian in the fixed mean-field basis:

$$
H_\bk = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{\mathrm{QSGW}}_\bk, \qquad H_\bk = U_\bk\,\mathrm{diag}(E^{\mathrm{QP}}_\bk)\,U_\bk^\dagger,
$$

where $T + V^{\mathrm{ion}}$ is read once from [`onebody.h5`](../utilities/onebody.md) and $V^{\mathrm H}$ is built live from the orbitals (the DFT exchange–correlation potential $V^{xc}$ is replaced directly by $\Sigma^{xc}$). One-shot $G_0W_0$ evaluates $\Sigma^{xc}$ at $E_{n\bk}$ ($U_\bk = I$), while [QSGW](qsgw.md) iterates $H_\bk$ to self-consistency [3].

On top of the quasiparticle energies $E^{\mathrm{QP}}_{n\bk}$ and static screening $W_\bq(0)$, the [BSE driver](../drivers/bse/index.md) solves for neutral excitations $(\Omega_S, A^S_{cv\bk})$ in the transition basis $|cv\bk\rangle$ [3]:

$$
\langle cv\bk|H^{\mathrm{BSE}}|c'v'\bk'\rangle = \big(E^{\mathrm{QP}}_{c\bk}-E^{\mathrm{QP}}_{v\bk}\big)\delta_{cc'}\delta_{vv'}\delta_{\bk\bk'} + \langle cv\bk|K^x - K^d|c'v'\bk'\rangle,
$$

where $K^x$ is the exchange kernel built from bare $V$ and $K^d$ is the direct electron–hole attraction built from $W(0)$, under either the Tamm–Dancoff approximation (TDA) or full resonant–antiresonant coupling ([BSE theory](../drivers/bse/theory.md)); [exciton-bands](../drivers/exciton-bands/index.md) solves the same equation at finite center-of-mass momentum $\bQ$. Beyond RPA, `[gw] screening = "bse_ladder"` includes electron–hole ladder diagrams inside $W$ ([ladder vertex corrections](ladder-w.md)). Analytic $\bq\to 0$ velocity heads ([q → 0 head](q0-head.md)), band-tail extrapolation in $\Sigma^c$ ([band extrapolation](band-extrapolation.md)), and an ab initio metallic Drude/Lindhard response ([metals](metals.md)) complete the physical model.

## Space–time formulation on the real frequency axis {: #space-time }

On the real-space interpolation points $\br_\mu$, the time-ordered Green's function separates into empty ($t > 0$) and occupied ($t < 0$) single-band sums:

$$
\begin{aligned}
G^>_\bk(\br_\mu,\br_\nu;t) &= -i \sum_n (1 - f_{n\bk})\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t} && (t > 0), \\
G^<_\bk(\br_\mu,\br_\nu;t) &= +i \sum_n f_{n\bk}\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t} && (t < 0).
\end{aligned}
$$

Transforming $G^{\gtrless}_\bk \to G^{\gtrless}_\bR$ onto the Born–von Kármán supercell lattice $\bR$ converts both $\chi^0$ and $\Sigma^c$ into equal-time pointwise products [4]:

$$
\begin{aligned}
\chi^0_\bR(\br_\mu,\br_\nu;t) &= -i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t), \\
\Sigma^c_\bR(\br_\mu,\br_\nu;t) &= i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t), \qquad t \gtrless 0,
\end{aligned}
$$

while bare exchange is the equal-time limit $\Sigma^x_\bk(\br_\mu,\br_\nu) = i\sum_\bq G^<_{\bk-\bq}(\br_\mu,\br_\nu;0)\,V_\bq(\mu,\nu)$ (omitting $1/N_k$ and spin factors here; full normalizations appear in [frequency treatments](frequency-treatments.md#frame-time)). Every dynamic route represents $W^c_\bq(\mu,\nu;z)$ as shared real poles $(\Omega_{p\bq}, b_{p\bq})$—via the [tangential model](tangential-w.md) or a plasmon-pole model—whose time-domain representation is closed and separable:

$$
W^c_\bq(\mu,\nu;t) = -i \sum_p b_{p\bq}(\mu)\,b^*_{p\bq}(\nu)\,e^{-i\Omega_{p\bq}|t|}.
$$

Evaluating $G^{\gtrless}_\bk(\br_\mu,\br_\nu;t)$ on the fly one time node at a time removes explicit $N_c N_v$ band-pair sums and replaces $N_k^2$ momentum loops with $O(N_k \log N_k)$ lattice FFTs. Partitioning $G^{\gtrless}$ and $W^c$ by energy restricts the **real-time to real-frequency** quadrature to the narrow resonant window around $E_F$, while off-resonant high-energy tails converge in ~8 **imaginary-time to real-frequency** minimax nodes without analytic continuation ([time–frequency transforms](time-frequency.md)). Exact contour deformation (`"cd"`) provides a pole-free $O(N^4)$ reference ([frequency treatments](frequency-treatments.md)).

## ISDF compression, scaling, and memory footprint {: #isdf }

Interpolative separable density fitting (ISDF) [5] expands every pair density across the unit cell from its values at $N_\mu$ orbit-closed interpolation points $\br_\mu$:

$$
\psi^*_{m\bk}(\br)\,\psi_{n,\bk+\bq}(\br) \approx \sum_{\mu=1}^{N_\mu} \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n,\bk+\bq}(\br_\mu).
$$

Contracting the band-independent interpolation vectors $\zeta_{\bq\mu}(\bG)$ once against the bare Coulomb interaction $v(\bq+\bG)$ defines the compact $N_\mu \times N_\mu$ bare Coulomb matrix ([ISDF and V(q)](isdf.md)):

$$
V_\bq(\mu,\nu) = \frac{1}{V_{\mathrm{cell}}}\sum_{|\bq+\bG|^2 \le E_V} \zeta^*_{\bq\mu}(\bG)\,v(\bq+\bG)\,\zeta_{\bq\nu}(\bG),
$$

closing $\chi^0_\bq$, $W_\bq$, $\Sigma$, and the BSE kernels inside $N_\mu \times N_\mu$ algebra. Because $N_b$ and $N_\mu$ grow linearly with atom count $N$ at fixed $\bk$-grid while lattice FFTs replace $\bk$-pair sums, LORRAX lowers asymptotic scaling across both system size and Brillouin-zone sampling:

| Scaling axis | Plane-wave (e.g., BerkeleyGW) | LORRAX |
|---|---|---|
| Atoms $N$ (fixed $\bk$-grid) | $O(N^4)$ GW · $O(N^6)$ BSE | $O(N^3)$ GW · $O(N^4)$ BSE |
| $\bk$-points $N_k$ (fixed cell) | $O(N_k^2)$ GW and BSE | $O(N_k \log N_k)$ GW and BSE |

The GPU memory bottleneck is inverting $\varepsilon_\bq(\omega) = I - V_\bq\chi^0_\bq(\omega)$ for a single $(\bq,\omega)$. Each $N_\mu \times N_\mu$ `complex128` matrix occupies $16 N_\mu^2$ bytes ($16 N_\mu^2/P$ per GPU on a square $P = p^2$ mesh), with roughly 4–5 aggregate copies resident during GN-PPM inversion and up to ~20 peak copies during full-frequency tangential pole fitting. Three-tier residency across GPU HBM, host RAM, and local scratch keeps device memory independent of $N_q$ ($N_q^0$) across arbitrary $\bk$-grids. At the default `eqp_tolerance = 5.0` meV, off-grid Coulomb refinement yields $N_\mu \approx 3 N_b$ for two-component SOC spinors and $N_\mu \approx 5 N_b$ for scalar runs ([interpolation-point selection](centroid-selection.md))—fitting roughly ~10k / ~15k spinor bands (~7k / ~11k scalar) in GN-PPM or ~6k / ~9k spinor bands in tangential GW on a single 4×40 GB / 4×80 GB GPU node ([Running on clusters](../using/clusters.md#workspace-heuristics)).

## Workflow, conventions, and notation {: #map }

Every calculation starts from one coarse `WFN.h5`, Quantum ESPRESSO's `data-file-schema.xml`, and norm-conserving `*.upf` pseudopotentials—with `[gw] restart = "do_preprocessing"` building `interp_points.dat` and [`onebody.h5`](../utilities/onebody.md) ($T + V^{\mathrm{ion}}$, analytic nonlocal velocity operator $\hat{\mathbf{v}} = \hat{\mathbf{p}} - i[\hat{\mathbf{r}}, V^{\mathrm{NL}}]$, and discrete Berry links $\mathbf{A}_\bk$) before GW. Keeping full spatial and time-reversal symmetries enabled in QE (`K_POINTS automatic`, never `nosym` or `noinv`) allows LORRAX to unfold the irreducible $\bk$-wedge on the fly across both time-reversal-symmetric and magnetic crystals ([symmetry](symmetry.md), [velocity operator](velocity-operator.md)). The [GW driver](../drivers/gw/index.md) archives $V_\bq$ and static $W_\bq(0)$ in `tmp/interactions.h5` for downstream [bands](../utilities/bands.md), [downfold](../utilities/downfold.md), [BSE](../drivers/bse/index.md), and [exciton-bands](../drivers/exciton-bands/index.md).

<figure class="flowchart compact" markdown>
[![Full-frequency GW driver](../assets/figures/g0.png)](../assets/figures/g0.png)
<figcaption markdown="span"><strong>Fig. G0.</strong> GW workflow: (1) ISDF fit and $V_\bq$, (2) $\chi^0 \to W$ and the tangential model of $W^c$, (3) real-axis $\Sigma^c = iG^{\gtrless}W^c$ and $\Sigma^x$, and (4) quasiparticle diagonalization with optional QSGW iteration.</figcaption>
</figure>

Operator labels appear as superscripts ($V^{\mathrm H}, \Sigma^x, E^{\mathrm{QP}}_{n\bk}$) and state or momentum indices as subscripts; point-sampled arrays take $(\br_\mu,\br_\nu)$ whereas $\zeta$-basis operators take $(\mu,\nu)$. Internally LORRAX uses Rydberg atomic units, while inputs in `lorrax.in`, `eqp*.dat`, and logs use eV.

### Notation {: #notation }

| Symbol | Quantity |
|---|---|
| $\psi_{n\bk}$, $E_{n\bk}$, $f_{n\bk}$ | Mean-field Bloch orbitals, eigenvalues, and occupations |
| $G^{\gtrless}_\bk(\br_\mu,\br_\nu;t)$ | Greater ($t > 0$) and lesser ($t < 0$) Green's functions |
| $\chi^0_\bq$, $V_\bq$, $W_\bq$, $W^c_\bq = W_\bq - V_\bq$ | Independent-particle polarizability; bare, screened, and correlation Coulomb matrices |
| $\Omega_{p\bq}$, $b_{p\bq}(\mu)$ | Shared real pole energies and residue vectors of $W^c_\bq$ |
| $\Sigma^x$, $\Sigma^c$, $\Sigma^{xc}$, $\Sigma^{\mathrm{QSGW}}$ | Exchange, correlation, total GW, and static Hermitian QSGW self-energies |
| $V^{\mathrm{ion}}$, $V^{\mathrm H}$, $U_\bk$, $E^{\mathrm{QP}}_{n\bk}$ | Ionic pseudopotential, Hartree potential, QP rotations, and QP energies |
| $N_\mu$, $\br_\mu$, $\zeta_{\bq\mu}(\br)$ | ISDF point count, interpolation points, and interpolation vectors |
| $\bR$, $\eta$ | Born–von Kármán lattice vector (Fourier partner of $\bk$); real-axis broadening |
| $K^x$, $K^d$, $A^S_{cv\bk}$, $\Omega_S$ | BSE exchange/direct kernels, exciton amplitudes, and excitation energies |

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. M. S. Hybertsen and S. G. Louie, *Phys. Rev. B* **34**, 5390 (1986).
3. T. Kotani, M. van Schilfgaarde, and S. V. Faleev, *Phys. Rev. B* **76**, 165106 (2007); M. Rohlfing and S. G. Louie, *Phys. Rev. B* **62**, 4927 (2000).
4. H. N. Rojas, R. W. Godby, and R. J. Needs, *Phys. Rev. Lett.* **74**, 1827 (1995).
5. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015); K. Dong, W. Hu, and L. Lin, *J. Chem. Theory Comput.* **14**, 1311 (2018).
