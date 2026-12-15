---
driver: gw
page: theory
---

# Theory

`gw.gw_jax` Equations evaluated by each stage of the GW driver.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="theory" data-treatment="tangential"></div>

The GW driver evaluates the self-energy in four stages: compressing pair densities into an ISDF basis to build $V_\bq$, forming the screened interaction $W_\bq(z)$ on the ISDF points, integrating $\Sigma^x + \Sigma^c(\omega)$ in real time, and diagonalizing a static Hermitian quasiparticle Hamiltonian. Equations below are written in real time $t$, time-ordered at $T = 0$ with $\hbar = 1$ and energies in Ry ($\chi^0 = -iGG$ and $\Sigma = iGW$ in Hedin's convention [1]). Spin multiplicities and $1/N_k$ prefactors are omitted from display formulas and applied during the Dyson solve with unitary lattice FFTs.

<figure class="flowchart" markdown>
[![Full-frequency GW driver](../../assets/figures/g0.png)](../../assets/figures/g0.png)
<figcaption><strong>Fig. G0.</strong> The four stages of <code>gw.gw_jax</code> on the production route (tangential <i>W</i>), read left to right within a stage and top to bottom between stages; the loop strip on stage 4 is the QSGW cycle back to stage 2.</figcaption>
</figure>

## ISDF basis and bare Coulomb {: #isdf }

<span id="isdf-pairs"></span>GW in LORRAX is performed on a compressed sketch of the pair densities [8]. A pair density $\psi^*_{m\bk}(\br)\psi_{n\bk+\bq}(\br)$ spans the entire real-space grid, and there is one for every pair of bands. Rather than storing them all, LORRAX keeps only their values at $N_\mu$ interpolation points $\br_\mu$—far fewer than the grid points—and fits one set of shared interpolation vectors $\zeta_{\bq\mu}(\br)$ that reconstructs every pair density from those values:

$$
\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br) \approx \sum_\mu \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n\bk+\bq}(\br_\mu). \tag{1.1}
$$

After the fit, $\chi^0$, $W$, and $\Sigma$ are $N_\mu \times N_\mu$ matrices and every band sum reduces to a matrix product, so no band pair appears again. The left window $L = [0, b_3)$ covers all occupied bands plus the active conduction window `ncond`, while the right window $R = [0, b_4)$ spans every band reached by the $\chi^0$ and $\Sigma$ sums. Both windows start at band 0 and hold all pairs consumed by $\chi^0$ and $\Sigma$ ([ISDF windows](../../theory/isdf.md#isdf-windows)), using interpolation points $\br_\mu$ from [centroids](../../utilities/centroids.md).

<span id="isdf-fit"></span>Solving the least-squares problem for Eq. (1.1) literally—by forming every pair density on the full real-space grid—would be prohibitively expensive. LORRAX never forms a pair density and performs the entire fit in $\bG$ space. Evaluating $\psi_{n\bk}(\br_\mu)$ directly from the `WFN.h5` plane-wave coefficients collapses the double band sum of the normal equations into one band projector per window, $P^X_\bk(\br_\mu, \bG) = \sum_{n\in X}\psi_{n\bk}(\br_\mu)\,\overline{c_{n\bk}(\bG)}$ for $X = L, R$. Convolving those projectors across $\bk$ gives both the Gram matrix $C_\bq$ and the right-hand side $Z_\bq$, from which $\zeta$ follows directly in reciprocal space:

$$
Z_\bq(\br_\mu,\bG)=\frac{1}{N_k}\sum_{\bk}\big[P^{L}_{\bk}\,\overline{P^{R}_{\bk+\bq}}\big](\br_\mu,\bq+\bG),\qquad \zeta_{\bq\mu}(\bG)=\sum_\nu C^{+}_\bq(\br_\mu,\br_\nu)\,Z_\bq(\br_\nu,\bG). \tag{1.2}
$$

Because the $\bk$-convolution is accumulated directly onto the $\zeta$ sphere, neither $\psi$ nor $\zeta$ is ever formed on the full real-space grid. The pseudo-inverse $C_\bq^+$ truncates eigenvalues below `zeta_rcond` (default `1e-8`) relative to the largest eigenvalue, and crystal symmetry restricts the fit to the irreducible $\bq$ wedge, optionally cached in `tmp/zeta_q.h5` (skipped when `[gw] write_zeta_file = false`). See [ISDF and V(q)](../../theory/isdf.md) and [Caches](dependencies.md#caches) for details.

<figure class="flowchart" markdown>
[![ζ fit and bare Coulomb](../../assets/figures/g1.png)](../../assets/figures/g1.png)
<figcaption><strong>Fig. G1.</strong> Band projectors in G space (stage 1) yield the Gram matrix and right-hand side $Z_\bq(\br_\mu,\bG)$ via k-convolutions (stage 2); the pseudo-inverse solve produces $\zeta_{\bq\mu}(\bG)$, which contracts with the Coulomb kernel (stage 3).</figcaption>
</figure>

<span id="isdf-v"></span>In the $\zeta$ basis, the bare Coulomb interaction is a single $\bG$-space contraction per momentum transfer $\bq$:

$$
V_\bq(\mu,\nu)=\sum_{|\bq+\bG|^2\le E_\mathrm{cut}}\zeta^*_{\bq\mu}(\bG)\,v(\bq+\bG)\,\zeta_{\bq\nu}(\bG),\qquad v(\bq+\bG)=\frac{8\pi}{|\bq+\bG|^2}. \tag{1.3}
$$

Here $E_{\mathrm{cut}}$ is `bare_coulomb_cutoff`, which defaults to the wavefunction `ecutwfc`, and $v(\bq+\bG)$ incorporates `[system] coulomb_truncation` along with mini-BZ Monte Carlo averaging at every $\bq \neq 0$ when `mc_average_vcoul_body = true`. The divergent $\bq+\bG = 0$ term is omitted from this sum and handled separately as the macroscopic head ([below](#qp-head)). The resulting $V_\bq$ matrices are saved to `tmp/isdf_tensors_<N_mu>.h5`.

## Screening and the tangential model {: #screening }

<span id="scr-g"></span>Following the space–time formulation of Rojas, Godby, and Needs [9], the independent-particle response $\chi^0$ is built in real time on the interpolation points from the greater and lesser Green's functions:

$$
G^{>}_\bk(\br_\mu,\br_\nu;t)=-i\sum_n(1-f_{n\bk})\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t},\qquad G^{<}_\bk(\br_\mu,\br_\nu;t)=+i\sum_n f_{n\bk}\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t}. \tag{2.1}
$$

<span id="scr-chi"></span>The time-ordered Green's function equals $G^>(t)$ for $t > 0$ and $G^<(t)$ for $t < 0$. Crucially, $G$ is never stored and never formed on the real-space grid: LORRAX builds it one time node at a time on the points $\br_\mu$ alone and transforms it by IFFT from $\bk$ to lattice vectors $\bR$. In real space and time, $\chi^0$ is then a pointwise product of the two Green's functions:

$$
\chi^0_\bR(\br_\mu,\br_\nu;t)=-i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t),\qquad t\gtrless 0. \tag{2.2}
$$

An FFT from $\bR$ back to $\bq$ produces $\chi^0_\bq(\br_\mu,\br_\nu; t)$. Once transformed to frequency, Eq. (2.2) reproduces the full Adler–Wiser sum over all occupied–empty transitions at the cost of band matrix multiplications and lattice FFTs per time node instead of an explicit loop over transition pairs.

<span id="scr-tf"></span>Rather than integrating on a uniform time mesh, LORRAX evaluates $\chi^0_\bq(z)$ only at the complex frequencies requested by the self-energy treatment using a compact minimax quadrature over time nodes $t_\ell$ [10]:

$$
\sum_\ell w_\ell(z)\,e^{-i\Delta t_\ell}\approx\frac{2\Delta}{\Delta^2-z^2},\qquad \chi^0_\bq(\br_\mu,\br_\nu;z)=\int\!dt\,e^{izt}\,\chi^0_\bq(t)\approx-i\sum_\ell w_\ell(z)\,\chi^0_\bq(\br_\mu,\br_\nu;t_\ell). \tag{2.3}
$$

The weights $w_\ell(z)$ approximate the frequency kernel across every transition energy $\Delta \in [E_g, \Delta_{\max}]$ simultaneously. On the tangential route, neighboring frequencies share a single batched set of complex time nodes so the node count stays small ([Time–frequency transforms](../../theory/time-frequency.md)). <span id="scr-w"></span>At each irreducible $\bq$ and frequency $z$, one LU solve yields the screened interaction $W_\bq$ and its correlation part $W^c_\bq$:

$$
W_\bq(\mu,\nu;z)=\big[I-V_\bq\,\chi^0_\bq(z)\big]^{-1}V_\bq,\qquad W^c_\bq(z)=W_\bq(z)-V_\bq. \tag{2.4}
$$

The static screening $W_\bq(0)$ is saved into `tmp/isdf_tensors_<N_mu>.h5` for downstream BSE runs, and the linear algebra routes through `[expert] linalg` without changing any numerical result.

<figure class="flowchart" markdown>
[![Independent-particle response and RPA screening](../../assets/figures/g3.png)](../../assets/figures/g3.png)
<figcaption><strong>Fig. G3.</strong> Minimax time nodes per requested frequency (stage 1), χ⁰ accumulated in R space over nodes (stage 2), and one FFT plus Dyson solve per q and frequency (stage 3).</figcaption>
</figure>

<span id="scr-sp"></span>On the production route (`frequency_dependence = "tangential"`), the correlation interaction $W^c_\bq(z)$ is compressed into one set of positive real poles $\Omega_{j\bq}$ shared across every matrix element $(\mu,\nu)$ [12]:

$$
W^c_\bq(\mu,\nu;z)=\sum_j b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\left[\frac{1}{z-\Omega_{j\bq}}-\frac{1}{z+\Omega_{j\bq}}\right]\quad\Longleftrightarrow\quad W^c_\bq(\mu,\nu;t)=-i\sum_j b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\,e^{-i\Omega_{j\bq}|t|}. \tag{2.5}
$$

LORRAX samples $W^c$ and its derivative $\partial_z W^c = W\,\partial_z\chi^0\,W$ along a real-offset line and an imaginary ladder, incorporates the exact high-frequency moments, and extracts $\Omega_{j\bq}^2$ and the factor vectors $b_{j\bq}$ from the Ritz pairs of a two-sided tangential Loewner pencil. Nothing is fitted element by element: the poles are real, the residues $b_{j\bq}b^\dagger_{j\bq}$ are positive semidefinite, and the static limit $W_\bq(0) = V_\bq - \sum_j 2 b_{j\bq}b^\dagger_{j\bq}/\Omega_{j\bq}$ follows directly from the model. Because $W^c(t)$ is even in $t$, a single time representation serves both causal orderings in $\Sigma$. The poles are written to `tmp/mpa/<label>_tangential/model.h5` and rebuilt on every QSGW iteration ([Tangential W model](../../theory/tangential-w.md)).

<span id="scr-resolvent"></span>For insulating calculations with vertex corrections (`screening = "bse_ladder"`), LORRAX bypasses Eq. (2.4) and evaluates $W^c_\bq(z) = V_\bq\chi_\bq(z)V_\bq$ directly via matrix-free Krylov resolvent solves of the particle–hole Hamiltonian. Ladder screening supports both one-shot $G_0W_0$ (`"tangential"`, `"cohsex"`, `"gn_ppm"`, `"mpa"`) and quasiparticle self-consistent $\mathrm{QSG\hat{W}}$ (`calculation = "qsgw"` under `"tangential"`, `"cohsex"`, or `"gn_ppm"`, requiring `sc.head_update != "off"` when `head_correction = "full"` and refusing `"mpa"`). `"w_rpa_resolvent"` remains available for one-shot COHSEX and GN-PPM cross-checks. Full derivations and benchmarks appear on [Ladder vertex corrections](../../theory/ladder-w.md).

## Self-energy and frequency treatments {: #sigma }

<span id="sig-x"></span>The self-energy separates into static bare exchange $\Sigma^x$, which depends only on $V_\bq$, and dynamic correlation $\Sigma^c(\omega)$, which depends on $W^c$. Bare exchange is a single static $\bk$-convolution of the equal-time lesser Green's function with the bare Coulomb matrix:

$$
\Sigma^x_\bk(\br_\mu,\br_\nu)=i\sum_\bq G^{<}_{\bk-\bq}(\br_\mu,\br_\nu;t{=}0)\,V_\bq(\mu,\nu)=-\sum_{\bq,n}f_{n\bk-\bq}\,\psi_{n\bk-\bq}(\br_\mu)\psi^*_{n\bk-\bq}(\br_\nu)\,V_\bq(\mu,\nu). \tag{3.1}
$$

The missing $\bq+\bG = 0$ head term, $-V^{\mathrm{head}} f_{m\bk}\delta_{mn}/(\Omega_{\mathrm{cell}} N_k)$, is added directly in the band basis ([below](#qp-head)).

<span id="sig-c"></span>Every dynamic pole model—tangential, GN-PPM, and HL-GPP—hands its poles to the same real-time correlation kernel. Both $G^{\gtrless}_\bk(t)$ and $W^c_\bq(t)$ are transformed by IFFT to lattice vectors $\bR$ and multiplied pointwise:

$$
\Sigma^c_\bR(\br_\mu,\br_\nu;t)=i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t),\qquad t\gtrless 0. \tag{3.2}
$$

An FFT back to $\bk$ yields $\Sigma^c_\bk(t)$ using only band matrix multiplications and lattice FFTs per time node, avoiding any explicit loop over states and poles.

<figure class="flowchart" markdown>
[![Σ at one time node: the G·W kernel](../../assets/figures/g4.png)](../../assets/figures/g4.png)
<figcaption><strong>Fig. G4.</strong> One time node of a product window: the two propagators (stage 1), their R-space product (stage 2), and folding into every target frequency of the window (stage 3).</figcaption>
</figure>

<span id="sig-tf"></span>Folding Eq. (3.2) onto the real frequency axis with retarded broadening $\eta$ (`broadening`, default `0.25` eV) produces the two causal branches of $\Sigma^c(\omega)$:

$$
\Sigma^c_\bk(\br_\mu,\br_\nu;\omega)=\int\!dt\,e^{i\omega t-\eta|t|}\,\Sigma^c_\bk(t)=\sum_{\bq,n,j}\psi_{n\bk-\bq}(\br_\mu)\psi^*_{n\bk-\bq}(\br_\nu)\,b_{j\bq}(\mu)b^*_{j\bq}(\nu)\Big[\frac{1-f_{n\bk-\bq}}{d^{>}}+\frac{f_{n\bk-\bq}}{d^{<}}\Big],\quad d^{\gtrless}=\omega-E_{n\bk-\bq}\mp\Omega_{j\bq}\pm i\eta. \tag{3.3}
$$

To evaluate this integral efficiently, LORRAX partitions the states and poles into product windows and builds a minimax rule $1/d^{\gtrless} \approx \sum_\ell w_\ell\,e^{i t_\ell d^{\gtrless}}$ for each window, certified to `sigma_quadrature_eps` (default `1e-4`). Windows whose denominators keep one sign require only logarithmically many nodes, whereas windows whose real part crosses zero use a bent contour whose node count grows in proportion to $(\omega_{\max} - \omega_{\min})/\eta$. Because of that scaling, `sigma_omega_range` and `broadening` directly control the cost of the $\Sigma$ stage ([Time–frequency transforms](../../theory/time-frequency.md#windows)). The same kernel evaluates GN-PPM and HL-GPP by substituting their elementwise residues $R_\bq(\mu,\nu)$.

<figure class="flowchart" markdown>
[![Dynamic correlation Σ(ω): branches, windows and time rules](../../assets/figures/g6.png)](../../assets/figures/g6.png)
<figcaption><strong>Fig. G6.</strong> The two causal branches of Σ<sup>c</sup>(ω) split into product windows (stage 1) and the quadrature rule assigned to each window type (stage 2).</figcaption>
</figure>

<span id="sig-me"></span>Projecting $\Sigma$ onto the orbitals at the interpolation points gives the band matrix $\langle m\bk|\Sigma^{xc}(\omega)|n\bk\rangle = \sum_{\mu\nu}\psi^*_{m\bk}(\br_\mu)\,\Sigma^{xc}_\bk(\br_\mu,\br_\nu;\omega)\,\psi_{n\bk}(\br_\nu)$. By default, LORRAX evaluates $\Sigma^c$ directly on shell at $(E_{m\bk}, E_{n\bk})$ along with the exact diagonal derivative $\partial_\omega\Sigma^c_{nn}$; a full frequency cube is allocated only when `sigma_omega_grid_debug = true`. Before quasiparticle assembly, the band-diagonal $\bq \to 0$ head and dynamic band extrapolation are added.

<span id="sig-treat"></span>The `[gw] frequency_dependence` keyword selects the model for $W^c$ (`"hf"` keeps bare exchange $\Sigma^x$ alone, and `"cd"` performs exact contour deformation without a pole fit):

| Treatment | `frequency_dependence` | $W$ sampled at | Model for $W^c(z)$ | Restrictions |
|---|---|---|---|---|
| COHSEX | `"cohsex"` | $W(0)$ | Static | Insulators only |
| GN-PPM | `"gn_ppm"` | $W(0)$, $W(i\omega_p)$ | One pole per element | Insulators only |
| HL-GPP | `"hl_ppm"` | $W(0)$, $W(\omega_p)$ ($\omega_p>\Delta_{\max}$) | One pole per element; $f$-sum head | Insulators with time reversal only |
| Tangential | `"tangential"` | Line + imaginary ladders + moments | Shared real poles per $\bq$ | Production default (insulators, metals, broken TR) |

=== "COHSEX"
    **Static COHSEX** <span class="status supported">Supported</span>

    Screened exchange plus Coulomb hole from static $W(0)$, evaluated at $t = 0$ with no frequency integral [1, 3]. Because the Coulomb hole uses the unit-weight Green's function $i[G^{>}-G^{<}](t{=}0) = \sum_n\psi_n\psi_n^*$—a band-truncated identity—it converges directly with the band sum and no band extrapolation applies:

    $$
    \Sigma^\mathrm{COHSEX}_\bk(\br_\mu,\br_\nu)=\sum_\bq\Big\{i\,G^{<}_{\bk-\bq}(0)\,W_\bq(\mu,\nu;0)+\tfrac{i}{2}\big[G^{>}_{\bk-\bq}(0)-G^{<}_{\bk-\bq}(0)\big]\,W^c_\bq(\mu,\nu;0)\Big\}. \tag{3.4}
    $$

    ```toml
    [gw]
    frequency_dependence = "cohsex"
    ```

=== "GN-PPM"
    **Godby–Needs plasmon pole** <span class="status supported">Supported</span>

    One real pole per $(\mu,\nu)$ matched to $W^c(0)$ and $W^c(i\omega_p)$ with $\omega_p =$ `ppm_omega_p` (default `2.0` Ry), assuming no sum rule [4]. When time-reversal symmetry is broken, the anti-Hermitian part of $W^c(i\omega_p)$ supplies an odd residue so the empty and occupied branches take distinct weights:

    $$
    W^c_\bq(\mu,\nu;z)=R_\bq(\mu,\nu)\left[\frac{1}{z-\Omega_\bq(\mu,\nu)}-\frac{1}{z+\Omega_\bq(\mu,\nu)}\right],\qquad \Omega^2=-z_p^2\,\frac{W^c(z_p)}{W^c(0)-W^c(z_p)},\qquad R=-\tfrac12\Omega\,W^c(0),\qquad z_p=i\omega_p. \tag{3.4}
    $$

    ```toml
    [gw]
    frequency_dependence = "gn_ppm"
    ```

=== "HL-GPP"
    **Hybertsen–Louie plasmon pole** <span class="status in-progress">In progress</span>

    The same single-pole algebra using a real high-frequency probe $\omega_p > \Delta_{\max}$ (default `200` Ry) in the body and the density $f$-sum rule $\Omega_{\mathrm{head}}^2 = \omega_{\mathrm{pl}}^2/[1-\epsilon^{-1}_{00}(0)]$ in the $\bq \to 0$ head [3]:

    $$
    W^c_\bq(\mu,\nu;z)=R_\bq(\mu,\nu)\left[\frac{1}{z-\Omega_\bq(\mu,\nu)}-\frac{1}{z+\Omega_\bq(\mu,\nu)}\right],\qquad \Omega^2=-\omega_p^2\,\frac{W^c(\omega_p)}{W^c(0)-W^c(\omega_p)},\qquad \omega_p>\Delta_\mathrm{max}. \tag{3.4}
    $$

    ```toml
    [gw]
    frequency_dependence = "hl_ppm"
    ```

===+ "Tangential"
    **Tangential model** <span class="status production">Production</span>

    Shared positive real poles per $\bq$ built from two-sided Hermite tangential interpolation of $W^c$, $\partial_z W^c$, and the exact high-frequency moments ([above](#scr-sp)) [5, 6, 12]. The poles themselves are undamped; broadening $\eta$ enters once during the $\Sigma$ fold:

    $$
    W^c_\bq(\mu,\nu;z)=\sum_j b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\left[\frac{1}{z-\Omega_{j\bq}}-\frac{1}{z+\Omega_{j\bq}}\right],\qquad \Omega_{j\bq}>0. \tag{3.4}
    $$

    ```toml
    [gw]
    frequency_dependence = "tangential"
    ```

## Quasiparticles, the q → 0 head, and band extrapolation {: #qp }

<span id="qp-os"></span>Rather than solving a nonlinear Dyson quasiparticle equation, LORRAX constructs a static Hermitian quasiparticle Hamiltonian in the DFT basis [7]. Under `calculation = "g0w0"`, $\Sigma^{xc}$ is evaluated at the mean-field energies, Hermitized via $\mathrm{Re}[X] = (X + X^\dagger)/2$, and added to the fixed one-body operator from `kin_ion.h5` together with the Hartree potential $V^{\mathrm H}(\bG) = v(\bG)\rho(\bG)$ ($\bG \neq 0$):

$$
\langle m\bk|\Sigma^\mathrm{QSGW}|n\bk\rangle=\tfrac12\,\mathrm{Re}\big[\Sigma^{xc}_{mn\bk}(E_{m\bk})+\Sigma^{xc}_{mn\bk}(E_{n\bk})\big],\qquad H_{mn\bk}=\langle m\bk|T+V^\mathrm{ion}+V^\mathrm{H}+\Sigma^\mathrm{QSGW}|n\bk\rangle. \tag{4.1}
$$

Diagonalizing $H_\bk = U_\bk\,\mathrm{diag}(E^{\mathrm{QP}}_\bk)\,U_\bk^\dagger$ yields the rotated orbitals and eigenvalues written to `qp_wfn_rotations.h5`. By contrast, the BerkeleyGW-format text files report diagonal one-shot values rather than eigenvalues of $H$: `eqp0.dat` stores $E^{(0)}_{n\bk} = \mathrm{Re}\langle n\bk|T+V^{\mathrm{ion}}+V^{\mathrm H}+\Sigma^{xc}(E_{n\bk})|n\bk\rangle$, and `eqp1.dat` stores $E^{(1)}_{n\bk} = E_{n\bk} + Z_{n\bk}(E^{(0)}_{n\bk} - E_{n\bk})$ using the exact on-shell renormalization factor $Z_{n\bk} = [1 - \partial_\omega\mathrm{Re}\,\Sigma^c_{nn\bk}]^{-1}$ [13].

<figure class="flowchart" markdown>
[![One-shot quasiparticles](../../assets/figures/g11.png)](../../assets/figures/g11.png)
<figcaption><strong>Fig. G11.</strong> Static Hermitian self-energy (stage 1), quasiparticle Hamiltonian diagonalization (stage 2), and diagonal one-shot outputs <code>eqp0.dat</code> / <code>eqp1.dat</code> (stage 3).</figcaption>
</figure>

<span id="qp-sc"></span>Under `calculation = "qsgw"`, each iteration rotates the active orbitals by the current eigenvectors and rebuilds stages 2–4 while keeping the ISDF centroids and $\zeta$ basis fixed:

$$
\psi^\mathrm{QP}_{n\bk}=\sum_m U_{mn\bk}\,\psi_{m\bk},\qquad H'_{mn\bk}=\langle m\bk|T+V^\mathrm{ion}+V^\mathrm{H}[\psi^\mathrm{QP}]+\Sigma^\mathrm{QSGW}[\psi^\mathrm{QP},E^\mathrm{QP}]|n\bk\rangle. \tag{4.2}
$$

Anderson mixing with a history depth of 20 iterates on $H$ until $\max\lvert E^{\mathrm{out}} - E^{\mathrm{in}}\rvert$ falls below `sc.tol_ev` within `sc.max_iter` maps (default `1e-4` eV, with `0.005`–`1e-3` eV typical in production). Deep semicore blocks remain pinned to DFT under the default `sc.semicore = "auto"` ([QSGW](../../theory/qsgw.md)).

<span id="qp-head"></span>At $\bq \to 0$, the $1/q^2$ Coulomb singularity multiplies a polarizability that vanishes as $q^2$, so the $\bq+\bG = 0$ element is evaluated as a separate scalar channel from the long-wavelength response tensor:

$$
\chi_{00}(\bq,z)=q_a\,S_{ab}(z)\,q_b+O(q^3). \tag{4.3}
$$

LORRAX builds $S_{ab}(z)$ from the Cartesian velocity matrix elements in `dipole.h5`. Cell averages yield $V^{\mathrm{head}}$ and $W^{\mathrm{head}}(z)$, while the default `head_correction = "full"` folds in the wings and body local fields. During QSGW, `sc.head_update = "berry"` updates the velocity matrix with the commutator $[\mathbf{A}_\bk, \Sigma_\bk]$ using the Berry curvature data in `parallel_transport.h5` ([the q → 0 head](../../theory/q0-head.md)).

<span id="qp-bx"></span>On dynamic treatments with `band_extrapolation = true` (the default), LORRAX extrapolates the $\Sigma^c$ band sum past `number_bands_sigma` using three multiplet-clean brackets at 70%, 85%, and 100% of $N_\Sigma$, which requires $N_\Sigma \ge 2 n_{\mathrm{occ}}$. Unextrapolated values remain in the `*_raw` columns of `sigma_diag.dat`. Because $\chi^0$ is never extrapolated, `number_bands` must still converge the screening ([Band extrapolation](../../theory/band-extrapolation.md)).

## Four-current GW {: #four-current }

<span id="fc-carrier"></span>Setting `relativity = "4c"` lifts the two-component spinors of `WFN.h5` to four-component states via restricted kinetic balance so that both charge and Dirac current couple through the Coulomb-gauge photon ($\alpha$ is the fine-structure constant and $\bk+\bG$ is in bohr⁻¹):

$$
\Psi_{n\bk}(\bG)=\begin{pmatrix}\psi_{n\bk}(\bG)\\ \tfrac{\alpha}{2}\,\boldsymbol\sigma\cdot(\bk+\bG)\,\psi_{n\bk}(\bG)\end{pmatrix},\qquad
D=\begin{pmatrix}v&0\\0&t\end{pmatrix},\qquad t_{ij}=-v\,\big(\delta_{ij}-\hat K_i\hat K_j\big),\qquad \mathbf K=\bq+\bG. \tag{5.1}
$$

The Dirac current $J^i_{mn} = \Psi^\dagger_m \alpha^i \Psi_n$ reproduces the exact Pauli orbital and spin magnetization current, while the static transverse photon $t_{ij}$ mediates the Breit interaction and vanishes as $\alpha \to 0$. The charge density $\rho_{mn} = \psi^\dagger_m\psi_n$, however, remains the two-component Pauli density from `WFN.h5` in $V^{\mathrm H}$, charge screening, $\Sigma^{CC}$, and the $\bq \to 0$ head. Fully relativistic pseudopotentials already include the spin–orbit and Darwin parts of the electron–electron Coulomb interaction, so using a four-component charge would double-count them. In tests on bcc Fe, that double-counting lowered the orbital moment by about 8%. Keeping the Pauli charge and adding the Dirac current supplies the missing Breit terms while satisfying the continuity equation exactly.

<span id="fc-order"></span>Because the transverse current scales as $O(c^{-1})$ while the charge is $O(1)$, the polarization blocks form a clean $1/c$ hierarchy: $\Pi_{00} \sim c^0$, $\Pi_{0T}$ and $\Pi_{T0} \sim c^{-1}$, and $\Pi_{TT} \sim c^{-2}$. Under time-reversal symmetry, a static scalar potential induces no current, so $\Pi_{T0}(\bq, 0) = 0$ and static current screening vanishes (measured at $1.2\times 10^{-8}$ eV on monolayer MoS₂). In magnetic systems, however, $\Pi_{T0}(\bq, 0) \neq 0$ generates a magnetization current whose mixed screening contribution is comparable to the spin part of the bare Breit exchange $\Sigma^B$.

<span id="fc-routes"></span>The `bispinor_route` option chooses which terms of the block Dyson expansion are retained, with $W_C = (v^{-1} - \Pi_{00})^{-1}$:

| `bispinor_route` | Target systems | Terms retained beyond $\rho W_C \rho$ ($c^0$) | Requirements |
|---|---|---|---|
| `"bare_transverse"` *(default)* | Time-reversal invariant | Bare Breit exchange $J^T t J^T$ and direct fields ($c^{-2}$) | Any `frequency_dependence` |
| `"full_tangential"` | Magnetic, half-metal, Hall/Chern | Bare Breit, mixed $\rho W_C \Pi_{0T} t J^T$ and feedback ($c^{-2}$), and screened transverse $J^T t [\Pi_{TT} + \Pi_{T0} W_C \Pi_{0T}] t J^T$ ($c^{-4}$), all full frequency | `frequency_dependence = "tangential"`, RPA screening; supports `head_correction = "full"` |
| `"full_static_cohsex"` | Static cross-checks | Same mixed and screened transverse channels at $\omega = 0$ (feedback under `cohsex` only) | One-shot `cohsex`, `gn_ppm`, or `hl_ppm`; requires `coulomb_truncation = "slab"` when head is on |

`full_tangential` fits the charge, mixed, and transverse sectors (CC, CT/TC, and TT) as separate tangential models and applies band extrapolation to CC alone. Four-current QSGW always updates both $\rho$ and $\mathbf{J}$ on every iteration (`density_self_consistent = false` is not allowed) and writes the channel breakdown `sigCC`, `sigCT`, and `sigTT` into `sigma_diag.dat`.

## References {: #refs }

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. A. L. Fetter and J. D. Walecka, *Quantum Theory of Many-Particle Systems* (McGraw-Hill, 1971).
3. M. S. Hybertsen and S. G. Louie, *Phys. Rev. B* **34**, 5390 (1986).
4. R. W. Godby and R. J. Needs, *Phys. Rev. Lett.* **62**, 1169 (1989).
5. D. A. Leon, C. Cardoso, T. Chiarotti, D. Varsano, E. Molinari, and A. Ferretti, *Phys. Rev. B* **104**, 115157 (2021).
6. D. A. Leon, A. Ferretti, D. Varsano, E. Molinari, and C. Cardoso, *Phys. Rev. B* **107**, 155130 (2023).
7. T. Kotani, M. van Schilfgaarde, and S. V. Faleev, *Phys. Rev. B* **76**, 165106 (2007).
8. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015).
9. H. N. Rojas, R. W. Godby, and R. J. Needs, *Phys. Rev. Lett.* **74**, 1827 (1995).
10. M. Kaltak, J. Klimeš, and G. Kresse, *J. Chem. Theory Comput.* **10**, 2498 (2014).
11. M. Kim, G. J. Martyna, and S. Ismail-Beigi, *Phys. Rev. B* **101**, 035139 (2020).
12. C. Beattie and S. Gugercin, in *Model Reduction and Approximation* (SIAM, 2017).
13. J. Deslippe, G. Samsonidze, D. A. Strubbe, M. Jain, M. L. Cohen, and S. G. Louie, *Comput. Phys. Commun.* **183**, 1269 (2012).
