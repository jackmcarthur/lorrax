# Physics overview

`LORRAX` The physics workflow from mean field to GW to BSE, the approximations at each step, and the two ideas that set the scaling.
{: .page-summary }

<div class="section-cards"></div>

## <span class="n">1</span> The workflow {: #chain }

LORRAX starts from plane-wave DFT orbitals, computes GW quasiparticles, and solves the Bethe–Salpeter equation on top of them.
{: .intro }

### <span class="n">1.1</span> Mean field and GW quasiparticles {: #ch-mf }

<span id="ch-gw"></span>Input is a BerkeleyGW-format `WFN.h5` containing Kohn–Sham orbitals $\psi_{n\bk}$, energies $E_{n\bk}$, and occupations $f_{n\bk}$ on a uniform $\bk$ grid (from Quantum ESPRESSO + `pw2bgw` or the [nscf driver](../drivers/nscf/index.md)). The single-particle operator $T + V^{\mathrm{ion}}$ ($V^{\mathrm{ion}} = V^{\mathrm{loc}} + V^{\mathrm{NL}}$) is written once to `kin_ion.h5` by [kin-ion](../utilities/kin-ion.md); $V^{\mathrm H}$ is built on the fly from the current orbitals, and DFT $V^{xc}$ is never needed because GW replaces it with $\Sigma^{xc} = \Sigma^x + \Sigma^c(\omega)$.

The [GW driver](../drivers/gw/index.md) constructs a static Hermitian quasiparticle Hamiltonian in the mean-field basis:

$$ H = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{\mathrm{QSGW}},\qquad H_\bk = U_\bk\,\mathrm{diag}(E^{\mathrm{QP}}_\bk)\,U^\dagger_\bk \tag{1.1} $$

One-shot $G_0W_0$ evaluates $\Sigma^{xc}$ at DFT energies; QSGW iterates (1.1) to self-consistency ([QSGW](qsgw.md)). Production GW uses full-frequency tangential $W$.

<figure class="flowchart" markdown>
[![Full-frequency GW driver](../assets/figures/g0.png)](../assets/figures/g0.png)
<figcaption><strong>Fig. G0.</strong> GW driver workflow: (1) ISDF basis and $V_\bq$, (2) $\chi^0\to W$ and tangential $W^c$, (3) real-time $\Sigma^c = iG^{\gtrless}W^c$ and $\Sigma^x$, and (4) QP Hamiltonian and QSGW loop.</figcaption>
</figure>

### <span class="n">1.2</span> BSE excitons {: #ch-bse }

The [BSE driver](../drivers/bse/index.md) solves for neutral excitations in the transition basis $|cv\bk\rangle$ using QP energies and static $W(0)$ (bare exchange $K^x$ from $V$, screened direct $K^d$ from $W(0)$):

$$ \langle cv\bk|H^{\mathrm{BSE}}|c'v'\bk'\rangle = \big(E^{\mathrm{QP}}_{c\bk}-E^{\mathrm{QP}}_{v\bk}\big)\delta_{cc'}\delta_{vv'}\delta_{\bk\bk'} + \langle cv\bk|K^x - K^d|c'v'\bk'\rangle \tag{1.2} $$

Eigenvalues $\Omega_S$ and amplitudes $A^S_{cv\bk}$ yield optical absorption; [exciton-bands](../drivers/exciton-bands/index.md) extends (1.2) to finite momentum $\bQ$.

## <span class="n">2</span> Approximations {: #approx }

### <span class="n">2.1</span> Hedin's equations and screening {: #ap-gw }

<span id="ap-rpa"></span><span id="ap-table"></span>LORRAX sets the vertex $\Gamma = 1$ in $\Sigma = iGW$, and by default in $\chi^0$ (RPA screening when `[gw] screening` is omitted):

$$ \Sigma(1,2) = i\,G(1,2)\,W(1^+,2),\qquad P(1,2) = \chi^0(1,2) = -i\,G(1,2)\,G(2,1) \tag{2.1} $$

$$ W(z) = \big[1 - V\chi^0(z)\big]^{-1}V,\qquad W^c = W - V \tag{2.2} $$

For one-shot insulating runs, `[gw] screening = "bse_ladder"` adds electron–hole ladder vertex corrections in $W$ ([ladder vertex corrections](ladder-w.md)).

| Approximation | Where | `lorrax.toml` control | Page |
|---|---|---|---|
| $\Gamma = 1$ in $\Sigma$ | $\Sigma$ | — | this page |
| RPA vs. ladder screening | $W$ | `[gw] screening` (omitted for RPA, or `"bse_ladder"`) | [ladder vertex corrections](ladder-w.md) |
| Frequency model of $W^c$ | $\Sigma$ | `[gw] frequency_dependence` | [frequency treatments](frequency-treatments.md) |
| Static Hermitian $\Sigma$ in $H$ | QP Hamiltonian | `[gw] calculation` (`"g0w0"` / `"qsgw"`) | [QSGW](qsgw.md) |
| Extrapolated $G$ band tail / unextrapolated $\chi^0$ | $\Sigma$ / $W$ | `[gw] band_extrapolation`, `number_bands_chi` | [band extrapolation](band-extrapolation.md) |
| Rank-$N_\mu$ pair-density basis | two-body tensors | `[centroids] n_centroids` | [ISDF](isdf.md) |
| Analytic $\bq\to 0$ head | $W$ and $\Sigma$ at $\bq=0$ | `[gw] head_correction` | [the q → 0 head](q0-head.md) |
| Static $W(0)$ and Tamm–Dancoff (default) | BSE | `[bse] full_bse = true` adds coupling | [BSE theory](../drivers/bse/theory.md) |

## <span class="n">3</span> Space-time, real-axis {: #space-time }

`gw.greens_function_kernel`
{: .in-code }

<span id="st-g"></span><span id="st-chi"></span><span id="st-sigma"></span>Evaluating $\chi^0$ and $\Sigma^c$ as real-space/time products removes explicit band-pair sums, while integrating $\Sigma^c$ directly on the real axis avoids analytic continuation. In real time ($T=0$, $\hbar=1$, $G(t)=G^{\gtrless}(t)$ for $t\gtrless 0$), occupations weight both branches uniformly for insulators and metals:

$$ G^>_\bk(\br_\mu,\br_\nu;t) = -i\sum_n(1-f_{n\bk})\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t},\qquad G^<_\bk(\br_\mu,\br_\nu;t) = +i\sum_n f_{n\bk}\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t} \tag{3.1} $$

After an IFFT $\bk\to\bR$, $\chi^0$ is a pointwise product costing two band GEMMs and one lattice FFT per node (with logarithmic node count, [Time–frequency transforms §3](time-frequency.md#exponentials)):

$$ \chi^0_\bR(\br_\mu,\br_\nu;t) = -i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t),\qquad t\gtrless 0 \tag{3.2} $$

Writing $W^c_\bq(\mu,\nu;z) = \sum_j b_{j\bq}(\mu)b^*_{j\bq}(\nu)\big[(z-\Omega_{j\bq})^{-1}-(z+\Omega_{j\bq})^{-1}\big]$ ([normalisation of $b$](tangential-w.md#model-form)) makes $\Sigma^c$ another pointwise product transformed directly onto the real axis with broadening $\eta$ (`[gw] broadening`, default 0.25 eV; exchange is the $t=0$ limit $\Sigma^x_\bk = i\sum_\bq G^<_{\bk-\bq}(0)\,V_\bq$):

$$ W^c_\bq(\mu,\nu;t) = -i\sum_jb_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\,e^{-i\Omega_{j\bq}|t|},\qquad \Sigma^c_\bR(\br_\mu,\br_\nu;t) = i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t),\quad t\gtrless 0 \tag{3.3} $$

## <span class="n">4</span> ISDF {: #isdf }

`gw.isdf_fitting`
{: .in-code }

<span id="isdf-pairs"></span><span id="isdf-v"></span><span id="isdf-scaling"></span>ISDF interpolates pair densities from $N_\mu$ centroids $\br_\mu$ (placed by k-means + Coulomb-energy refinement or sketched QR, [centroid selection](centroid-selection.md)) via band-independent vectors $\zeta_{\bq\mu}$, projecting $V$, $\chi^0$, and $W$ into $N_\mu\times N_\mu$ matrices ([ISDF and V(q)](isdf.md)):

$$ \psi^*_{m\bk}(\br)\,\psi_{n,\bk+\bq}(\br) \approx \sum_\mu \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n,\bk+\bq}(\br_\mu) \tag{4.1} $$

$$ V_\bq(\mu,\nu) = \sum_\bG \zeta^*_{\bq\mu}(\bG)\,v(\bq+\bG)\,\zeta_{\bq\nu}(\bG) \tag{4.2} $$

At fixed $N_k$, $N_b$ and $N_\mu$ grow linearly with atom count $N$, reducing GW from $O(N^4)$ to $O(N^3)$ (and BSE to $O(N^4)$):

| Step | Direct plane-wave | LORRAX (ISDF + space-time) |
|---|---|---|
| $\chi^0$ per frequency | $N_kN_qN_vN_cN_\mu^2$, $O(N^4)$ | $N_\tau\,(N_kN_bN_\mu^2 + N_\mu^2N_k\log N_k)$, $O(N^3)$ |
| $W$ Dyson solve / $\Sigma^c$ | explicit state–pole sum | $N_qN_zN_\mu^3$ / one contraction per node, $O(N^3)$ |

## <span class="n">5</span> Conventions {: #conventions }

<span id="cv-labels"></span><span id="cv-isdf"></span><span id="cv-units"></span>Text labels are superscripts and indices are subscripts ($V^{\mathrm H}, V^{\mathrm{ion}}, \Sigma^x, \Sigma^c, \Sigma^{\mathrm{QSGW}}, E^{\mathrm{QP}}_{n\bk}$; mean-field energies are $E_{n\bk}$). Centroid-point objects take $(\br_\mu,\br_\nu)$ ($\psi_{n\bk}(\br_\mu), G^{\gtrless}_\bk, \chi^0_\bR$); $\zeta$-basis operators take $(\mu,\nu)$ ($V_\bq, W_\bq, b_{j\bq}$). Reciprocal-to-real transforms are IFFTs; real-to-reciprocal are FFTs. Prefactors $1/N_k$ and spin weights are suppressed on overview pages and kept where normalizations are defined ([Frequency treatments (1.1)](frequency-treatments.md#frame-time)). Internals use Rydberg; `lorrax.toml` user energies (`broadening`, `sigma_omega_range`, `smearing`, `sc.tol_ev`), `eqp*.dat`, and logs are in eV.

## <span class="n">6</span> Where each piece is documented {: #map }

<span id="map-table"></span>

| Topic | Figure | Page |
|---|---|---|
| Mean-field $\bk$ grids, $T+V^{\mathrm{ion}}$, velocity & Berry curvature | M1, P1 | [nscf](../drivers/nscf/index.md), [kin-ion](../utilities/kin-ion.md), [dipole](../utilities/dipole.md), [velocity operator](velocity-operator.md) |
| Centroids, $\zeta$ fit, $V_\bq$, parallel 2D mesh & memory | K1, G1, G3–G4 | [centroid selection](centroid-selection.md), [ISDF](isdf.md), [parallel algorithms](parallel-algorithms.md) |
| Time–frequency rules, frequency treatments & CD | G5, G7, G17 | [time–frequency](time-frequency.md), [frequency treatments](frequency-treatments.md), [contour deformation](contour-deformation.md) |
| Analytic structure of $W$, tangential $W$, ladder $W$ | G9, G9b | [analytic structure of W](w-structure.md), [tangential W](tangential-w.md), [ladder vertex corrections](ladder-w.md) |
| $\bq\to 0$ head, $W$ range splitting, metals, band extrap., QSGW, symmetry | G10–G16 | [q → 0 head](q0-head.md), [W range splitting](w-range-splitting.md), [metals](metals.md), [band extrap.](band-extrapolation.md), [QSGW](qsgw.md), [symmetry](symmetry.md) |
| Drivers & post-processing | G0, B1–B4, H1, D1, X1 | [GW](../drivers/gw/theory.md), [BSE](../drivers/bse/theory.md), [exciton-bands](../drivers/exciton-bands/theory.md), [htransform](../utilities/htransform.md), [downfold](../utilities/downfold.md) |

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $\psi_{n\bk}, E_{n\bk}, f_{n\bk}$; $G^{\gtrless}, \chi^0$ | DFT orbitals, energies, occupations; Green's functions and polarizability |
| $V, W, W^c$; $b_{j\bq}, \Omega_{j\bq}$ | bare, screened, and correlation Coulomb matrices; tangential vectors and poles |
| $\Sigma^x, \Sigma^c, \Sigma^{\mathrm{QSGW}}$; $U_\bk, E^{\mathrm{QP}}_{n\bk}$ | exchange, correlation, QSGW self-energies; QP eigenvectors and energies |
| $N_\mu, \br_\mu, \zeta_{\bq\mu}$; $K^x, K^d, A^S_{cv\bk}, \Omega_S$; $\eta$ | ISDF basis; BSE kernels and excitons; broadening (`[gw] broadening`) |

## References {: #refs }

1. L. Hedin, Phys. Rev. 139, A796 (1965); M. S. Hybertsen and S. G. Louie, Phys. Rev. B 34, 5390 (1986).
2. H. N. Rojas, R. W. Godby and R. J. Needs, Phys. Rev. Lett. 74, 1827 (1995).
3. J. Lu and L. Ying, J. Comput. Phys. 302, 329 (2015); K. Dong, W. Hu and L. Lin, J. Chem. Theory Comput. 14, 1311 (2018).
4. T. Kotani, M. van Schilfgaarde and S. V. Faleev, Phys. Rev. B 76, 165106 (2007); M. Rohlfing and S. G. Louie, Phys. Rev. B 62, 4927 (2000).
