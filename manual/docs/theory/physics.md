# Physics overview

`LORRAX` Real-space, real-axis GW and Bethe–Salpeter equations: ISDF compression, minimax time–frequency transforms, full-frequency screening, and matrix-free BSE.
{: .page-summary }

In the GW approximation ($\Gamma = 1$), Hedin's equations [1] relate the independent-particle polarizability $\chi^0$, the dynamically screened Coulomb interaction $W$, and the electron self-energy $\Sigma$:

$$
\begin{aligned}
\chi^0(1,2) &= -i\,G(1,2)\,G(2,1), \\
W(1,2) &= v(1,2) + \int d(3,4)\,v(1,3)\,\chi^0(3,4)\,W(4,2), \\
\Sigma(1,2) &= i\,G(1,2)\,W(1^+,2).
\end{aligned}
$$

In standard plane-wave GW [2], two operations dominate the $O(N^4)$ cost in atom count $N$ and $O(N_k^2)$ cost in $\bk$-points: summing explicitly over all particle–hole transitions $(c, v, \bk)$ and solving dense $N_G \times N_G$ Dyson equations across frequency (followed by $O(N^6)$ explicit BSE diagonalizations and separate fine-grid DFT runs). Space–time methods [3] lower GW scaling to $O(N^3)$, but conventional implementations work on the imaginary axis and rely on ill-posed analytic continuation to reach real frequencies.

LORRAX achieves $O(N^3)$ GW and $O(N^4)$ BSE directly on the **real frequency axis** from a single coarse DFT grid through four methods, outlined in order below:

1. **ISDF spatial compression** — replaces $N_G \times N_G$ plane-wave operators with compact $N_\mu \times N_\mu$ matrices on $N_\mu$ real-space interpolation points $\br_\mu$.
2. **Real-axis minimax time–frequency transforms** — turns frequency and momentum convolutions into equal-time products and lattice FFTs, combining real-time quadratures near $E_F$ with imaginary-time minimax rules on high-energy tails without analytic continuation.
3. **Compact full-frequency screening** — samples $W^c_\bq(z)$ at a few tens of smooth complex frequencies and represents its spectrum as shared real poles that integrate directly onto the real axis.
4. **Quasiparticle Hamiltonian and matrix-free BSE** — applies $H^{\mathrm{BSE}} X$ matrix-free on the $N_\mu$ points and interpolates orbitals, quasiparticle energies, and range-split $W(0)$ onto dense fine grids and finite exciton momentum $\bQ$.

## 1. ISDF spatial compression {: #isdf }

Interpolative separable density fitting (ISDF) [4] reconstructs every Bloch orbital pair density from its values at $N_\mu \ll N_r$ orbit-closed real-space points $\br_\mu$:

$$
\psi^*_{m\bk}(\br)\,\psi_{n,\bk+\bq}(\br) \approx \sum_{\mu=1}^{N_\mu} \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n,\bk+\bq}(\br_\mu).
$$

The band-independent interpolation vectors $\zeta_{\bq\mu}(\bG)$ are fit once per irreducible $\bq$ directly in $\bG$-space and contracted against the bare Coulomb kernel $v$ up to cutoff $E_V$:

$$
V_\bq(\mu,\nu) = \frac{1}{V_{\mathrm{cell}}}\sum_{|\bq+\bG|^2 \le E_V} \zeta^*_{\bq\mu}(\bG)\,v(\bq+\bG)\,\zeta_{\bq\nu}(\bG).
$$

Every two-particle operator in GW and BSE—$V_\bq$, $\chi^0_\bq$, $W_\bq$, $\Sigma$, and the BSE kernels—closes directly inside $N_\mu \times N_\mu$ algebra with no auxiliary overlap matrix ([ISDF and V(q)](isdf.md)). Moving the interpolation points continuously off the FFT mesh to minimize bare-Coulomb error cuts $N_\mu$ sharply at fixed accuracy ([interpolation-point selection](centroid-selection.md)).

## 2. Real-axis minimax time–frequency transforms {: #space-time }

On the points $\br_\mu$, the time-ordered Green's function separates into single-band empty ($t > 0$) and occupied ($t < 0$) sums:

$$
\begin{aligned}
G^>_\bk(\br_\mu,\br_\nu;t) &= -i \sum_n (1 - f_{n\bk})\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t} && (t > 0), \\
G^<_\bk(\br_\mu,\br_\nu;t) &= +i \sum_n f_{n\bk}\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t} && (t < 0).
\end{aligned}
$$

Fourier-transforming $\bk \to \bR$ onto the Born–von Kármán supercell lattice converts the momentum and frequency convolutions of $\chi^0$, $\Sigma^c$, and bare exchange $\Sigma^x$ into equal-time products [3]:

$$
\begin{aligned}
\chi^0_\bR(\br_\mu,\br_\nu;t) &= -i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t) && (t \gtrless 0), \\
\Sigma^c_\bR(\br_\mu,\br_\nu;t) &= i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t) && (t \gtrless 0), \\
\Sigma^x_\bR(\br_\mu,\br_\nu) &= i\,G^<_\bR(\br_\mu,\br_\nu;0)\,V_\bR(\mu,\nu).
\end{aligned}
$$

Building $G^{\gtrless}$ one time node at a time avoids storing time-indexed arrays and replaces explicit $(c,v)$ pair sums with single-band GEMMs and $O(N_k \log N_k)$ lattice FFTs. (Spin and $1/N_k$ normalizations are restored in [frequency treatments](frequency-treatments.md#frame-time).)

To stay on the **real frequency axis** without analytic continuation, LORRAX splits the time-to-frequency transform of $\Sigma^c$ by energy ([time–frequency transforms](time-frequency.md)). Resonant terms near $E_F$ use a real-time to real-frequency quadrature damped by broadening $\eta$, while all off-resonant high-energy tails rotate to imaginary time and converge in roughly 8 minimax nodes.

## 3. Compact full-frequency screening {: #screening }

In the ISDF basis, the correlation part of the screened interaction $W^c_\bq = W_\bq - V_\bq$ satisfies the $N_\mu \times N_\mu$ Dyson equation

$$
W^c_\bq(z) = \big[I - V_\bq\,\chi^0_\bq(z)\big]^{-1} V_\bq - V_\bq.
$$

Solving this inverse across hundreds of real frequencies is prohibitive. Instead, LORRAX samples $W^c_\bq(z)$ at 18–40 smooth complex frequencies off the real axis and projects the underlying RPA excitation spectrum onto $K_\bq \le N_\mu$ shared real poles $(\Omega_{p\bq}, b_{p\bq})$.

This [tangential model](tangential-w.md) guarantees strictly real poles and positive semidefinite weights, giving a closed sum of exponentials in time:

$$
W^c_\bq(\mu,\nu;t) = -i \sum_{p=1}^{K_\bq} b_{p\bq}(\mu)\,b^*_{p\bq}(\nu)\,e^{-i\Omega_{p\bq}|t|}.
$$

Because every pole has a known frequency $\Omega_{p\bq}$, $W^c_\bq(t)$ partitions cleanly into the low-energy real-time and high-energy imaginary-time quadratures above at $O(N^3)$ cost. Faster plasmon-pole models (`"gn_ppm"`, `"hl_ppm"`) and an $O(N^4)$ contour-deformation benchmark (`"cd"`) share the same framework ([frequency treatments](frequency-treatments.md)).

## 4. Quasiparticle Hamiltonian and matrix-free BSE {: #chain }

<span id="approx"></span>Combining $\Sigma^{xc}(\omega) = \Sigma^x + \Sigma^c(\omega)$ with the kinetic energy $T$, ionic pseudopotential $V^{\mathrm{ion}}$, and live Hartree potential $V^{\mathrm H}$ defines the quasiparticle Hamiltonian in the mean-field basis:

$$
H_\bk = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{\mathrm{QSGW}}_\bk, \qquad H_\bk = U_\bk\,\mathrm{diag}(E^{\mathrm{QP}}_\bk)\,U_\bk^\dagger.
$$

One-shot $G_0W_0$ evaluates $\Sigma^{xc}$ diagonally at the DFT eigenvalues ($U_\bk = I$), whereas [QSGW](qsgw.md) iterates $H_\bk$ to self-consistency [5].

From $E^{\mathrm{QP}}_{n\bk}$ and static screening $W_\bq(0)$, the Bethe–Salpeter equation determines neutral excitations $(\Omega_S, A^S_{cv\bk})$ in the transition basis $|cv\bk\rangle$ [5]:

$$
\langle cv\bk|H^{\mathrm{BSE}}|c'v'\bk'\rangle = \big(E^{\mathrm{QP}}_{c\bk}-E^{\mathrm{QP}}_{v\bk}\big)\delta_{cc'}\delta_{vv'}\delta_{\bk\bk'} + \langle cv\bk|K^x - K^d|c'v'\bk'\rangle.
$$

On the $N_\mu$ points, bare exchange $K^x$ acts as an $O(N_k)$ low-rank point sum and direct attraction $K^d$ acts as an $O(N_k \log N_k)$ lattice FFT convolution. Applying $H^{\mathrm{BSE}} X$ matrix-free eliminates explicit kernel storage for Davidson diagonalization and Haydock absorption ([BSE theory](../drivers/bse/theory.md)), extending directly to finite momentum $\bQ$ ([exciton-bands](../drivers/exciton-bands/index.md)).

Dense fine $\bk$-grids are constructed in memory without fine-grid DFT runs via the [H-transform](../utilities/bands.md#how) and [short-/long-range splitting](w-range-splitting.md) of $W(0)$. Beyond gapped RPA screening, LORRAX supports electron–hole [ladder vertex corrections](ladder-w.md), analytic $\bq \to 0$ [velocity heads](q0-head.md) ([velocity operator](velocity-operator.md)), [band-tail extrapolation](band-extrapolation.md), and ab initio Drude/Lindhard screening for [metals](metals.md).

## Scaling and implementation {: #scaling }

Because $N_b$ and $N_\mu$ grow linearly with atom count $N$ at fixed $\bk$-grid while lattice FFTs replace $\bk$-pair sums, asymptotic scaling drops along both axes:

| Scaling axis | Plane-wave (BerkeleyGW) | LORRAX |
|---|---|---|
| Atoms $N$ (fixed $\bk$-grid) | $O(N^4)$ GW · $O(N^6)$ BSE | $O(N^3)$ GW · $O(N^4)$ BSE |
| $\bk$-points $N_k$ (fixed cell) | $O(N_k^2)$ GW and BSE | $O(N_k \log N_k)$ GW and BSE |

Every $N_\mu \times N_\mu$ `complex128` matrix distributes across a square $P = p^2$ GPU mesh at $16 N_\mu^2 / P$ bytes per device, keeping the full $\bk$ and $\bq$ axes rank-local so lattice FFTs require no communication ([parallel algorithms](parallel-algorithms.md)). Device memory is set by inverting $\varepsilon_\bq(z) = I - V_\bq\chi^0_\bq(z)$ for one $(\bq, z)$, with 4–5 live copies in plasmon-pole GW and up to ~20 peak copies during full-frequency pole fitting.

Three-tier residency across GPU HBM, host RAM, and rank-local scratch streams single $\bq$-faces so GPU memory stays independent of $\bk$-grid density ($O(N_q^0)$). At the default `eqp_tolerance = 5.0` meV, off-grid Coulomb refinement gives $N_\mu \approx 3 N_b$ for spin–orbit spinors and $N_\mu \approx 5 N_b$ for scalar runs—fitting roughly 10k or 15k spinor bands in GN-PPM and 6k or 9k in full-frequency GW on one 4×40 GB or 4×80 GB GPU node ([Running on clusters](../using/clusters.md#workspace-heuristics)).

Orbit-closed points restrict fitting and screening to the irreducible wedge, unfolding full space-group and time-reversal [symmetry](symmetry.md) on the fly. One-body operators enter from [`onebody.h5`](../utilities/onebody.md), and converged $V_\bq$, static $W_\bq(0)$, and long-range heads archive to `tmp/interactions.h5` for downstream BSE and interpolation drivers (Fig. G0).

<figure class="flowchart compact" markdown>
[![Full-frequency GW driver](../assets/figures/g0.png)](../assets/figures/g0.png)
<figcaption markdown="span"><strong>Fig. G0.</strong> GW workflow: (1) ISDF fit and $V_\bq$, (2) $\chi^0 \to W$ and the tangential model of $W^c$, (3) real-axis $\Sigma^c = iG^{\gtrless}W^c$ and $\Sigma^x$, and (4) quasiparticle diagonalization with optional QSGW iteration.</figcaption>
</figure>

## Conventions and notation {: #map }

Operator labels appear as superscripts ($V^{\mathrm H}, \Sigma^x, E^{\mathrm{QP}}_{n\bk}$) and state or momentum indices as subscripts. Point-sampled arrays carry $(\br_\mu,\br_\nu)$, whereas $\zeta$-basis operators carry $(\mu,\nu)$. Internally LORRAX uses Rydberg atomic units; `lorrax.in`, `eqp*.dat`, and logs report eV.<span id="notation"></span>

| Symbol | Quantity |
|---|---|
| $N_\mu$, $N_b$, $N_k$, $N_G$ | ISDF point, band, $\bk$-point, and plane-wave counts |
| $\br_\mu$, $\zeta_{\bq\mu}(\br)$ | ISDF interpolation points and interpolation vectors |
| $\bR$ | Born–von Kármán supercell lattice vector |
| $\psi_{n\bk}$, $E_{n\bk}$, $f_{n\bk}$ | Mean-field Bloch orbitals, eigenvalues, and occupations |
| $G^{\gtrless}_\bk(\br_\mu,\br_\nu;t)$ | Greater ($t > 0$) and lesser ($t < 0$) Green's functions |
| $\chi^0_\bq$ | Independent-particle polarizability |
| $V_\bq$, $W_\bq$, $W^c_\bq$ | Bare, screened, and correlation ($W_\bq - V_\bq$) Coulomb matrices |
| $\Omega_{p\bq}$, $b_{p\bq}(\mu)$ | Shared real pole energies and residue vectors of $W^c_\bq$ |
| $\Sigma^x$, $\Sigma^c$, $\Sigma^{xc}$, $\Sigma^{\mathrm{QSGW}}$ | Exchange, correlation, total GW, and static Hermitian QSGW self-energies |
| $\eta$ | Real-axis self-energy broadening |
| $T$, $V^{\mathrm{ion}}$, $V^{\mathrm H}$ | Kinetic energy, ionic pseudopotential, and Hartree potential |
| $U_\bk$, $E^{\mathrm{QP}}_{n\bk}$ | Quasiparticle rotation matrices and energies |
| $K^x$, $K^d$ | BSE bare exchange and screened direct kernels |
| $\Omega_S$, $A^S_{cv\bk}$ | Exciton excitation energies and electron–hole amplitudes |

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. M. S. Hybertsen and S. G. Louie, *Phys. Rev. B* **34**, 5390 (1986).
3. H. N. Rojas, R. W. Godby, and R. J. Needs, *Phys. Rev. Lett.* **74**, 1827 (1995).
4. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015); K. Dong, W. Hu, and L. Lin, *J. Chem. Theory Comput.* **14**, 1311 (2018).
5. T. Kotani, M. van Schilfgaarde, and S. V. Faleev, *Phys. Rev. B* **76**, 165106 (2007); M. Rohlfing and S. G. Louie, *Phys. Rev. B* **62**, 4927 (2000).
