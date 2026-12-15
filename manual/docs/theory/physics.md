# Physics overview

`LORRAX` The workflow from plane-wave DFT to GW quasiparticles and Bethe–Salpeter excitons, the approximations made at each stage, and the two ideas that set the scaling.
{: .page-summary }

LORRAX starts from a plane-wave density-functional calculation, computes GW quasiparticles on top of those orbitals, and solves the Bethe–Salpeter equation on top of the resulting quasiparticle spectrum and static screening. Evaluating the response and self-energy in space and real time while compressing every pair density with interpolative separable density fitting (ISDF) removes explicit band-pair sums, bringing GW down to $O(N^3)$ and BSE to $O(N^4)$ in system size.

## From mean field to quasiparticles and excitons {: #chain }

Every calculation begins with a BerkeleyGW-format `WFN.h5` containing Kohn–Sham orbitals $\psi_{n\bk}$, energies $E_{n\bk}$, and occupations $f_{n\bk}$ on a uniform $\bk$ grid, produced either by Quantum ESPRESSO with `pw2bgw` or by the [nscf driver](../drivers/nscf/index.md). The one-body operator $T + V^{\mathrm{ion}}$, where $V^{\mathrm{ion}} = V^{\mathrm{loc}} + V^{\mathrm{NL}}$ is the pseudopotential of the mean-field run, is written once to `kin_ion.h5` by [kin-ion](../utilities/kin-ion.md). The Hartree potential $V^{\mathrm H}$ is always rebuilt directly from the current orbitals. The mean-field exchange-correlation potential is never needed: GW replaces it by $\Sigma^{xc} = \Sigma^x + \Sigma^c(\omega)$.

From these ingredients, the [GW driver](../drivers/gw/index.md) constructs a static Hermitian quasiparticle Hamiltonian in the mean-field basis,

$$
H = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{\mathrm{QSGW}}, \qquad
H_\bk = U_\bk\,\mathrm{diag}(E^{\mathrm{QP}}_\bk)\,U^\dagger_\bk.
$$

A one-shot $G_0W_0$ calculation evaluates $\Sigma^{xc}$ at the mean-field energies, whereas a QSGW calculation iterates this Hamiltonian until its own orbitals and eigenvalues reproduce it ([quasiparticle self-consistency](qsgw.md)). Production GW runs use the full-frequency tangential model of $W^c$.

<figure class="flowchart" markdown>
[![Full-frequency GW driver](../assets/figures/g0.png)](../assets/figures/g0.png)
<figcaption><strong>Fig. G0.</strong> The GW driver workflow: building the ISDF basis and bare Coulomb matrix $V_\bq$ (1), computing $\chi^0 \to W$ and the tangential model of $W^c$ (2), evaluating $\Sigma^c = iG^{\gtrless}W^c$ in real time alongside Fock exchange $\Sigma^x$ (3), and assembling the quasiparticle Hamiltonian with its optional QSGW loop (4).</figcaption>
</figure>

The [BSE driver](../drivers/bse/index.md) then solves for neutral optical excitations in the basis of valence-to-conduction transitions $|cv\bk\rangle$, using the GW quasiparticle energies together with the static screened interaction $W(0)$ saved in the ISDF tensor file:

$$
\langle cv\bk|H^{\mathrm{BSE}}|c'v'\bk'\rangle = \big(E^{\mathrm{QP}}_{c\bk} - E^{\mathrm{QP}}_{v\bk}\big)\delta_{cc'}\delta_{vv'}\delta_{\bk\bk'} + \langle cv\bk|K^x - K^d|c'v'\bk'\rangle.
$$

Here $K^x$ is the repulsive exchange kernel built from the bare interaction $V$, and $K^d$ is the attractive direct kernel built from $W(0)$. The resulting exciton energies $\Omega_S$ and amplitudes $A^S_{cv\bk}$ yield the optical absorption spectrum, while the [exciton-bands driver](../drivers/exciton-bands/index.md) solves the same eigenvalue problem at finite exciton momentum $\bQ$.

## Approximations {: #approx }

Hedin's equations close the one-particle many-body problem through the self-energy $\Sigma = iGW\Gamma$ and irreducible polarizability $P = -iGG\Gamma$ [1]. LORRAX sets the vertex $\Gamma = 1$ in $\Sigma$, and by default in $P$ as well, giving the random-phase approximation (RPA) for the screened interaction:

$$
\Sigma(1,2) = i\,G(1,2)\,W(1^+,2), \qquad
P(1,2) = \chi^0(1,2) = -i\,G(1,2)\,G(2,1),
$$

$$
W(z) = \big[1 - V\chi^0(z)\big]^{-1}V, \qquad
W^c = W - V.
$$

In a one-shot run, $\chi^0$ is built from the mean-field states; in QSGW, it is rebuilt at each iteration from the current quasiparticle states. For time-reversal-symmetric insulators—both one-shot $G_0W_0$ and self-consistent $\mathrm{QSG\hat{W}}$ (`calculation = "qsgw"` under `"tangential"`, `"cohsex"`, or `"gn_ppm"`)—setting `[gw] screening = "bse_ladder"` adds electron–hole ladder vertex corrections inside $W$ while keeping $\Sigma = iGW$ ([ladder vertex corrections](ladder-w.md)).

| Approximation | Where it enters | `lorrax.toml` control | Details |
|---|---|---|---|
| $\Gamma = 1$ in $\Sigma$ | $\Sigma$ | — | this page |
| RPA vs. electron–hole ladder screening | $W$ | `[gw] screening` (`"rpa"` or `"bse_ladder"`) | [ladder vertex corrections](ladder-w.md) |
| Frequency model of $W^c$ | $\Sigma^c$ | `[gw] frequency_dependence` | [frequency treatments](frequency-treatments.md) |
| Static Hermitian $\Sigma$ in $H$ | QP Hamiltonian | `[gw] calculation` (`"g0w0"` or `"qsgw"`) | [QSGW](qsgw.md) |
| Extrapolated $G$ band tail / unextrapolated $\chi^0$ | $\Sigma^c$ / $W$ | `[gw] band_extrapolation`, `number_bands_chi` | [band extrapolation](band-extrapolation.md) |
| Rank-$N_\mu$ pair-density basis | two-body tensors | `[centroids] n_centroids` | [ISDF](isdf.md) |
| Analytic $\bq\to 0$ head | $W$ and $\Sigma$ at $\bq=0$ | `[gw] head_correction` | [the q → 0 head](q0-head.md) |
| Static $W(0)$ and Tamm–Dancoff (default) | BSE | `[bse] full_bse = true` adds coupling | [BSE theory](../drivers/bse/theory.md) |

## Space-time evaluation on the real axis {: #space-time }

Writing $\chi^0$ and $\Sigma^c$ as products in real space and time removes every explicit sum over band pairs [2], while evaluating $\Sigma^c$ directly on the broadened real frequency axis avoids analytic continuation from the imaginary axis. Working at $T = 0$ with $\hbar = 1$, the time-ordered Green's function splits into a greater branch for $t > 0$ and a lesser branch for $t < 0$, evaluated on the ISDF points $\br_\mu$:

$$
G^>_\bk(\br_\mu,\br_\nu;t) = -i\sum_n (1 - f_{n\bk})\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t},
\qquad
G^<_\bk(\br_\mu,\br_\nu;t) = +i\sum_n f_{n\bk}\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t}.
$$

Occupations select and weight each branch without shifting any band energy, so the same form serves both insulators and metals. Because $G$ is formed on the fly from these $\psi\psi^*$ products at each time node, it is never stored on the full real-space grid.

After an inverse Fourier transform from $\bk$ to lattice vectors $\bR$, the independent-particle polarizability becomes a pointwise product of two Green's functions:

$$
\chi^0_\bR(\br_\mu,\br_\nu;t) = -i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t), \qquad t \gtrless 0.
$$

Transforming back from $\bR$ to $\bq$ and integrating against $e^{i z t}$ yields $\chi^0_\bq(z)$ at the complex frequencies where $W$ is sampled. Whereas the direct frequency-space sum over valence–conduction pairs scales quartically with system size, each time node costs only two band matrix multiplications and one lattice FFT, and the required node count grows only logarithmically with the energy span ([time–frequency transforms](time-frequency.md#exponentials)).

When the correlation part of the screened interaction is represented in pole form,

$$
W^c_\bq(\mu,\nu;z) = \sum_j b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\left[\frac{1}{z - \Omega_{j\bq}} - \frac{1}{z + \Omega_{j\bq}}\right]
$$

with $b$ normalized as in the [tangential W model](tangential-w.md#model-form), its time transform takes a closed, even form in $t$ and turns the correlation self-energy into a second pointwise product:

$$
W^c_\bq(\mu,\nu;t) = -i\sum_j b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\,e^{-i\Omega_{j\bq}|t|},
\qquad
\Sigma^c_\bR(\br_\mu,\br_\nu;t) = i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t), \qquad t \gtrless 0.
$$

LORRAX transforms $\Sigma^c(t)$ directly onto the real frequency axis with a single broadening $\eta$ set by `[gw] broadening` (default 0.25 eV), so no Padé continuation from imaginary frequencies is needed. Bare Fock exchange is simply the equal-time limit $\Sigma^x_\bk(\br_\mu,\br_\nu) = i\sum_\bq G^<_{\bk-\bq}(\br_\mu,\br_\nu;t{=}0)\,V_\bq(\mu,\nu)$.

## Interpolative separable density fitting and scaling {: #isdf }

Interpolative separable density fitting [3] replaces every pair-density index with $N_\mu$ real-space interpolation points $\br_\mu$. Each pair density is approximated from its values at those points using band-independent interpolation vectors $\zeta_{\bq\mu}(\br)$,

$$
\psi^*_{m\bk}(\br)\,\psi_{n,\bk+\bq}(\br) \approx \sum_{\mu=1}^{N_\mu} \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n,\bk+\bq}(\br_\mu).
$$

By default, LORRAX selects the $N_\mu$ points with periodic weighted k-means and refines whole symmetry orbits off the FFT grid against the Coulomb energy of the interpolation error; where refinement is disabled or does not apply, it falls back to weighted k-means and sketched column-pivoted QR on the FFT grid ([centroid selection](centroid-selection.md)). Once $\zeta_{\bq\mu}$ is fitted over the band windows consumed by $\chi^0$ and $\Sigma$, the bare Coulomb interaction compresses into an $N_\mu \times N_\mu$ matrix at each momentum transfer $\bq$,

$$
V_\bq(\mu,\nu) = \sum_\bG \zeta^*_{\bq\mu}(\bG)\,v(\bq+\bG)\,\zeta_{\bq\nu}(\bG),
$$

and $\chi^0$, $W$, and $W^c$ are matrices of the same size ([ISDF and V(q)](isdf.md)). After the fit, no band pair appears again.

At a fixed $\bk$-grid, the number of bands $N_b$, the number of interpolation points $N_\mu$, and the real-space grid size all grow linearly with the number of atoms $N$. Combining ISDF with space-time evaluation lowers every stage of GW to cubic scaling in $N$, and lowers BSE to $O(N^4)$:

| Step | Direct plane-wave | LORRAX (ISDF + space-time) |
|---|---|---|
| $\chi^0$ per frequency | $N_k N_q N_v N_c N_\mu^2$, $O(N^4)$ | $N_\tau\,(N_k N_b N_\mu^2 + N_\mu^2 N_k \log N_k)$, $O(N^3)$ |
| $W$ Dyson solve | $N_q N_z N_G^3$, $O(N^3)$ | $N_q N_z N_\mu^3$, $O(N^3)$ |
| $\Sigma^c$ | explicit state–pole sum, $O(N^4)$ | one contraction per time node and window, $O(N^3)$ |

## Conventions and guide to the theory pages {: #map }

A consistent notation runs through the theory pages and figures. Word labels are written as superscripts and indices as subscripts—$V^{\mathrm H}$, $V^{\mathrm{ion}}$, $V^{\mathrm{NL}}_\bk$, $\Sigma^x$, $\Sigma^c$, $\Sigma^{xc}$, $\Sigma^{\mathrm{QSGW}}$, and $E^{\mathrm{QP}}_{n\bk}$—while mean-field energies are plain $E_{n\bk}$. Objects sampled at the ISDF interpolation points take $(\br_\mu,\br_\nu)$, such as $\psi_{n\bk}(\br_\mu)$, $G^{\gtrless}_\bk(\br_\mu,\br_\nu;t)$, and $\chi^0_\bR(\br_\mu,\br_\nu;t)$, whereas two-body operators expanded in the $\zeta$ basis take $(\mu,\nu)$, such as $V_\bq(\mu,\nu)$, $W_\bq(\mu,\nu;z)$, and $b_{j\bq}(\mu)$.

Reciprocal-to-real transforms ($\bk\to\bR$, $\bq\to\bR$, $\bG\to\br$) are always inverse FFTs, and real-to-reciprocal transforms are forward FFTs. Overview equations on this page suppress the $1/N_k$ grid weight and the spin factor of 2 in $\chi^0$; individual theory pages retain exact normalizations where they are defined (for example in [frequency treatments](frequency-treatments.md#frame-time)). Internally LORRAX works in Rydberg atomic units, while user-facing energies in `lorrax.toml` (`broadening`, `sigma_omega_range`, `smearing`, `sc.tol_ev`), `eqp0.dat`, `eqp1.dat`, and log files are reported in eV.

| Topic | Figures | Pages |
|---|---|---|
| Mean-field $\bk$ grids, $T + V^{\mathrm{ion}}$, velocity and Berry curvature | M1, P1 | [nscf](../drivers/nscf/index.md), [kin-ion](../utilities/kin-ion.md), [dipole](../utilities/dipole.md), [velocity operator](velocity-operator.md) |
| Centroids, $\zeta$ fit, $V_\bq$, parallel 2D mesh, and memory | K1, G1, G3–G4 | [centroid selection](centroid-selection.md), [ISDF](isdf.md), [parallel algorithms](parallel-algorithms.md) |
| Time–frequency transforms, frequency treatments, and contour deformation | G5, G7, G17 | [time–frequency transforms](time-frequency.md), [frequency treatments](frequency-treatments.md), [contour deformation](contour-deformation.md) |
| Analytic structure of $W$, tangential $W$, and ladder screening | G9, G9b | [analytic structure of W](w-structure.md), [tangential W](tangential-w.md), [ladder vertex corrections](ladder-w.md) |
| $\bq\to 0$ head, $W$ range splitting, metals, band extrapolation, QSGW, symmetry | G10–G16 | [q → 0 head](q0-head.md), [W range splitting](w-range-splitting.md), [metals](metals.md), [band extrapolation](band-extrapolation.md), [QSGW](qsgw.md), [symmetry](symmetry.md) |
| Drivers and post-processing utilities | G0, B1–B4, H1, D1, X1 | [GW](../drivers/gw/theory.md), [BSE](../drivers/bse/theory.md), [exciton-bands](../drivers/exciton-bands/theory.md), [htransform](../utilities/htransform.md), [downfold](../utilities/downfold.md) |

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965); M. S. Hybertsen and S. G. Louie, *Phys. Rev. B* **34**, 5390 (1986).
2. H. N. Rojas, R. W. Godby, and R. J. Needs, *Phys. Rev. Lett.* **74**, 1827 (1995).
3. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015); K. Dong, W. Hu, and L. Lin, *J. Chem. Theory Comput.* **14**, 1311 (2018).
4. T. Kotani, M. van Schilfgaarde, and S. V. Faleev, *Phys. Rev. B* **76**, 165106 (2007); M. Rohlfing and S. G. Louie, *Phys. Rev. B* **62**, 4927 (2000).
