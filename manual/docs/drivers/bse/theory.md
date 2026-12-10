---
driver: bse
page: theory
---

# Theory

`bse.bse_jax` Equations evaluated at each stage of the optical Bethe–Salpeter solver.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="theory"></div>

<div class="section-cards"></div>

## <span class="n">1</span> Bands and interactions on the BSE grid {: #grid }

All BSE inputs come from the GW (or downfolded) ISDF tensor bundle: wavefunctions at the ISDF centroids, band energies, $V_\bq(\mu,\nu)$, and static $W_\bq(\mu,\nu;0)$. When `kgrid_fine` is set, bands, dipoles, and $W$ are interpolated from the coarse GW grid $\bk_{\mathrm{co}}$ to the fine grid $\bk_{\mathrm{fi}}$ in memory; below, $\bk$ denotes the active BSE grid.
{: .intro }

### <span class="n">1.1</span> Transition window and QP energies {: #grid-window }

<span id="grid-qp"></span>The electron–hole basis $|cv\bk\rangle$ pairs $n_v$ valence bands below $n_{\mathrm{occ}}$ with $n_c$ conduction bands above it:

$$
v \in [\,n_{\mathrm{occ}} - n_v,\; n_{\mathrm{occ}}\,), \qquad c \in [\,n_{\mathrm{occ}},\; n_{\mathrm{occ}} + n_c\,), \qquad N = n_c\, n_v\, N_k \tag{1.1}
$$

Every band in the window must lie inside both legs of the stored $\zeta$-fit window so $v v'$ and $c c'$ pair densities are represented. Band axes are zero-padded to device-mesh multiples with guard energies $\pm 10^3$ Ry and stripped on output. Under `band_degeneracy = "strict"`, cutting a degenerate multiplet (within 1 meV) stops the run; `"snap"` widens outward.

Diagonal quasiparticle energies (`eqp_corrections = "eqp1.dat"`) unfold from the IBZ by crystal symmetry, $E^{\mathrm{QP}}_{n, S\bk_{\mathrm{irr}}} = E^{\mathrm{QP}}_{n\bk_{\mathrm{irr}}}$, replacing mean-field energies on the diagonal without modifying wavefunctions. Passing `qp_wfn_rotations.h5` (or `"auto"` in a QSGW directory) rotates the states into the QSGW eigenbasis.

### <span class="n">1.2</span> Band interpolation {: #grid-bands }

When `kgrid_fine` differs from the GW grid, one in-process H-transform interpolates both wavefunctions and QP energies onto every fine point (no fine-grid DFT run required):

$$
\big\{\psi_{n\bk_{\mathrm{co}}}(\br_\mu),\, E^{\mathrm{QP}}_{n\bk_{\mathrm{co}}}\big\} \;\longrightarrow\; \big\{\psi_{n\bk_{\mathrm{fi}}}(\br_\mu),\, E^{\mathrm{QP}}_{n\bk_{\mathrm{fi}}}\big\}, \qquad n \in [\,n_{\mathrm{occ}} - n_v,\; n_{\mathrm{occ}} + n_c\,) \tag{1.2}
$$

Each fine axis must be $\ge$ the coarse axis (commensurability is not required). See [htransform](../../utilities/htransform.md#how) for the nodal Galerkin construction; keep at least 4 coarse conduction guard bands above `ncond`.

### <span class="n">1.3</span> Static W, the q → 0 head, and direct R-space densification {: #grid-w }

<span id="grid-v"></span>Static $W_\bq(\mu,\nu;0)$ comes from `W0_qmunu` (Dyson $W(0)$, or $V + W^c(0)$ for QSGW/bispinor tangential runs; rebuilt via static Dyson in memory if missing on non-MPA runs). On the coarse grid, the $\bq \to 0$ heads enter as rank-one $\Gamma$ terms with $g_0(\mu) = \zeta_{\bq=0,\mu}(\bG = 0)$:

$$
V_{\bq=0}(\mu,\nu) \mathrel{+}= \frac{V^{\mathrm{head}}}{\Omega_{\mathrm{cell}}}\, g_0^*(\mu)\, g_0(\nu), \qquad
W_{\bq=0}(\mu,\nu;0) \mathrel{+}= \frac{W^{\mathrm{head}}}{\Omega_{\mathrm{cell}}}\, g_0^*(\mu)\, g_0(\nu) \tag{1.3}
$$

and $W_\bR = \mathrm{IFFT}_{\bq\to\bR} W_\bq$ is formed once.

Under `kgrid_fine`, $W_\bq$ is split into a smooth short-range remainder $W^{\mathrm{SR}}$ and a singular long-range part $W^{\mathrm{LR}}_\bq = w(|\bq|)\,\tilde\zeta^\dagger_\bq [v_L^{-1} - P_\bq]^{-1}\tilde\zeta_\bq/\Omega_{\mathrm{cell}}$ fitted from `W0_lr` ([Short- and long-range W](../../theory/w-range-splitting.md)). Rather than interpolating back to fine $\bq$ and round-tripping through a full fine FFT, LORRAX assembles $W_\bR^{\mathrm{fi}}$ **directly in real space** (with the unitary IFFT, normalization $1/\sqrt{N_{k,\mathrm{fi}}}$):

$$
W_{\bR}^{\mathrm{fi}}(\mu,\nu) = \big[W^{\mathrm{SR}}\big]_{\bR}^{\mathrm{fi}}(\mu,\nu) + \mathrm{IFFT}_{\bq_{\mathrm{fi}}\to\bR}\!\big[w(|\bq_{\mathrm{fi}}|)\,W^{\mathrm{LR}}_{\bq_{\mathrm{fi}}}(\mu,\nu)\big] + \frac{h_{\mathrm{fi}}}{\Omega_{\mathrm{cell}}\sqrt{N_{k,\mathrm{fi}}}}\, g_0^*(\mu)\, g_0(\nu) \tag{1.4}
$$

This eliminates the fine $\mathrm{FFT}\to\mathrm{IFFT}$ round-trip, halves peak fine-$W$ GPU memory, works for arbitrary non-commensurate grids, and allocates $W_\bR^{\mathrm{fi}}$ directly in real `float64` whenever $\max|\mathrm{Im}|/\max|\mathrm{Re}| < 10^{-10}$ (falling back to `complex128` otherwise). Downfolded bundles transport `W0_lr` onto the compact basis $N_{\mu_S}$, so Eq. (1.4) runs identically after downfolding.

For $\bQ = 0$ exchange, $V_{\bq=0}(\mu,\nu)$ is grid-independent and reused directly (unless `head_minibz_average = true`, which updates the fine mini-BZ head scalar).

<figure class="flowchart" markdown>
[![Static W for the BSE](../../assets/figures/b4.png)](../../assets/figures/b4.png)
<figcaption><strong>Fig. B4.</strong> Static $W$ densification: coarse $W(0)$ and plane-wave polarizability blocks (stage 1), Schur complement on long-range vectors $\bG_L$ (stage 2), and fine-grid assembly with the $\bq = 0$ head (stage 3; see [Short- and long-range W](../../theory/w-range-splitting.md#c1)).</figcaption>
</figure>

## <span class="n">2</span> The BSE Hamiltonian {: #ham }

### <span class="n">2.1</span> Tamm–Dancoff and full BSE {: #ham-tda }

<span id="ham-kernel"></span><span id="ham-full"></span><span id="ham-spin"></span>In the default Tamm–Dancoff approximation (TDA), the resonant block $A$ is diagonalized:

$$
\langle cv\bk|A|c'v'\bk'\rangle = \big(E^{\mathrm{QP}}_{c\bk} - E^{\mathrm{QP}}_{v\bk}\big)\,\delta_{cc'}\delta_{vv'}\delta_{\bk\bk'} + w_x\,\langle cv\bk|V|c'v'\bk'\rangle - \langle cv\bk|W|c'v'\bk'\rangle \tag{2.1}
$$

In the ISDF basis, the bare exchange ($V$) and screened direct ($W$) matrix elements are

$$
\begin{aligned}
\langle cv\bk|V|c'v'\bk'\rangle &= \frac{1}{N_k}\sum_{\mu\nu} M_{cv\bk}(\br_\mu)\, V_{\bq=0}(\mu,\nu)\, M^*_{c'v'\bk'}(\br_\nu), \qquad M_{cv\bk}(\br_\mu) = \sum_s \psi^*_{c\bk,s}(\br_\mu)\psi_{v\bk,s}(\br_\mu),\\
\langle cv\bk|W|c'v'\bk'\rangle &= \frac{1}{N_k}\sum_{\mu\nu}\sum_{ts} \big(\psi^*_{c\bk,t}\psi_{c'\bk',t}\big)(\br_\mu)\, W_{\bk-\bk'}(\mu,\nu;0)\, \big(\psi_{v\bk,s}\psi^*_{v'\bk',s}\big)(\br_\nu)
\end{aligned} \tag{2.2}
$$

where $s, t$ index spinor components and $W$ is the charge-sector static interaction (including $W_{CC}(0)$ for 4-component runs). The exchange spin weight is $w_x = 2$ for spin-restricted singlets ($n_{\mathrm{spinor}} = 1$), $w_x = 1$ for spinors ($n_{\mathrm{spinor}} = 2$), and $w_x = 0$ for `spin_channel = "triplet"`. Setting `spin_channel = "rpa"` drops $W$ entirely.

With `full_bse = true`, excitations couple to de-excitations through the complex-symmetric block $B = w_x V^B - W^B$:

$$
\begin{pmatrix} A & B \\ -B^* & -A^* \end{pmatrix}\begin{pmatrix} X^S \\ Y^S \end{pmatrix} = \Omega_S \begin{pmatrix} X^S \\ Y^S \end{pmatrix}, \qquad X^{S\dagger}X^S - Y^{S\dagger}Y^S = 1 \tag{2.3}
$$

When the stability matrix $\begin{pmatrix}A & B \\ B^* & A^*\end{pmatrix}$ is positive definite, eigenvalues are real and occur in $\pm\Omega_S$ pairs.

## <span class="n">3</span> Matrix-free Hamiltonian product HX {: #hx }

<span id="hx-x"></span><span id="hx-d"></span><span id="hx-sum"></span>The Hamiltonian is never materialized. Every solver — TDA Davidson, full-BSE Davidson, Haydock, and GW ladder screening ([Ladder vertex corrections](../../theory/ladder-w.md)) — accesses $H$ strictly through its action on trial vectors $X_{cv\bk}$:

$$
(HX)_{cv\bk} = \big(E^{\mathrm{QP}}_{c\bk} - E^{\mathrm{QP}}_{v\bk}\big)X_{cv\bk} + (VX)_{cv\bk} - (WX)_{cv\bk} \tag{3.1}
$$

**Exchange ($VX$):** contracts $X$ into a transition density at the centroids, applies $V_{\bq=0}$, and projects back:

$$
\rho(\br_\mu) = \frac{w_x}{\sqrt{N_k}}\sum_{c'v'\bk'}\psi_{c'\bk'}(\br_\mu)\psi^*_{v'\bk'}(\br_\mu)\,X_{c'v'\bk'}, \quad
(VX)_{cv\bk} = \frac{1}{\sqrt{N_k}}\sum_\mu \psi^*_{c\bk}(\br_\mu)\psi_{v\bk}(\br_\mu)\,\big(V_{\bq=0}\rho\big)(\mu) \tag{3.2}
$$

When the hoisted pair tensor $M_{cv\bk}(\br_\mu)$ exceeds 256 MiB per rank in TDA, LORRAX automatically switches to factorized exchange, contracting $\psi_c$ and $\psi_v$ on the fly without storing $M$.

**Direct term ($WX$):** maps $X$ to a real-space electron–hole amplitude $\Phi_\bk(\br_\mu, \br_\nu)$ and evaluates the $\bk$-convolution by unitary FFT against $W_\bR$:

$$
\Phi_{\bk}(\br_\mu,\br_\nu) = \sum_{cv}\psi_{c\bk}(\br_\mu)\,X_{cv\bk}\,\psi^*_{v\bk}(\br_\nu), \qquad
(W\Phi)_\bk = \mathrm{FFT}_{\bR\to\bk}\big[W_\bR(\mu,\nu)\,\mathrm{IFFT}_{\bk\to\bR}\Phi_\bk(\br_\mu,\br_\nu)\big] \tag{3.3}
$$

followed by $(WX)_{cv\bk} = \frac{1}{\sqrt{N_k}}\sum_{\mu\nu}\psi^*_{c\bk}(\br_\mu)(W\Phi)_\bk(\br_\mu,\br_\nu)\psi_{v\bk}(\br_\nu)$. Full BSE reuses the same kernels through the pair applier $\mathrm{pair}(X, s) = AX + s\,B\bar{X}$.

<figure class="flowchart" markdown>
[![The BSE matvec](../../assets/figures/b2.png)](../../assets/figures/b2.png)
<figcaption><strong>Fig. B2.</strong> Matrix-free TDA matvec: exchange via transition density $\rho(\br_\mu)$ (stage 1), direct term via $\bk$-convolution with $W_\bR$ (stage 2), and final assembly into $(HX)_{cv\bk}$ (stage 3).</figcaption>
</figure>

## <span class="n">4</span> Eigensolvers {: #solve }

<span id="solve-krylov"></span><span id="solve-routes"></span>Block Davidson builds an orthonormal subspace $Q = [q_1, \ldots, q_m]$ and solves the projected problem $Q^\dagger H Q\, y_S = \Omega_S y_S$ ($A^S = Q y_S$), appending preconditioned residuals

$$
|r_S\rangle = (H - \Omega_S)|S\rangle, \qquad t_{S,cv\bk} = \frac{r_{S,cv\bk}}{H_{\mathrm{diag}, cv\bk} - \Omega_S + \epsilon} \tag{4.1}
$$

until $\lVert r_S\rVert < \texttt{davidson\_tol\_mev}$ (default `0.01` meV) for all requested roots (plus `davidson_margin` = 8 buffer roots). The default preconditioner `exact` uses the exact diagonal of $H$; `bare` uses $E^{\mathrm{QP}}_{c\bk} - E^{\mathrm{QP}}_{v\bk}$.

| Route | Key | Returns | Notes |
|---|---|---|---|
| TDA Davidson | default | $\Omega_S$, $A^S$ | Production solver; restarts at `davidson_m_max`. |
| Full BSE, Davidson | `full_bse = true` | $\Omega_S$, $(X^S, Y^S)$ | Structure-preserving paired subspace $(X, Y)$ and $(\bar{Y}, \bar{X})$, keeping exact $\pm\Omega_S$ symmetry. |
| Full BSE, dense | `full_bse = true`, `[expert] full_bse_solver = "dense"` | $\Omega_S$, $(X^S, Y^S)$ | Reference definite-pencil diagonalization ($N \le 4096$ padded transitions). |

<figure class="flowchart" markdown>
[![BSE eigenpairs](../../assets/figures/b3.png)](../../assets/figures/b3.png)
<figcaption><strong>Fig. B3.</strong> BSE eigensolvers: iterative Davidson projection in a growing residual subspace (stage 1) and dense full-BSE pencil for small reference systems (stage 2).</figcaption>
</figure>

## <span class="n">5</span> Dipoles and optical absorption {: #abs }

### <span class="n">5.1</span> Transition and exciton dipoles {: #abs-dip }

<span id="abs-ds"></span>`dipole.h5` stores velocity matrix elements $\langle c\bk|\hat v_\alpha|v\bk\rangle$ (or momentum $\hat p_\alpha$ if generated with [`--skip-vnl`](../../utilities/dipole.md#skip-vnl)). Position dipoles use the dipole file's own band energies (so `eqp_corrections` shifts the BSE Hamiltonian without rescaling dipoles) and contract onto each exciton state as

$$
d^\alpha_{cv\bk} = \frac{\langle c\bk|\hat v_\alpha|v\bk\rangle}{E_{c\bk} - E_{v\bk}} = i\,\langle c\bk|\hat r_\alpha|v\bk\rangle, \qquad
d^\alpha_S = \sum_{cv\bk} \left( X^S_{cv\bk}\, d^{\alpha*}_{cv\bk} - Y^S_{cv\bk}\, d^{\alpha}_{cv\bk} \right) = -i\,\langle 0|\hat r_\alpha|S\rangle \tag{5.1}
$$

with $Y^S = 0$ in TDA. Under `kgrid_fine`, dipoles are interpolated onto the fine grid alongside the wavefunctions. Under `spin_channel = "rpa"` (`local_fields`) with time-reversal symmetry, full BSE satisfies the window $f$-sum rule $\sum_S \Omega_S |d^\alpha_S|^2 = \sum_{cv\bk} \Delta E_{cv\bk} |d^\alpha_{cv\bk}|^2$, whereas TDA omits the exchange contribution $d^{\alpha\dagger} K^x d^\alpha$.

### <span class="n">5.2</span> Sum-over-states spectrum and Kramers–Kronig {: #abs-eps }

<span id="abs-kk"></span>The imaginary dielectric function sums broadened positive-frequency poles (Gaussian $G_\eta$ by default; Lorentzian $L_\eta$ with `broadening_type = "lorentzian"`):

$$
\varepsilon^\alpha_2(\omega) = \kappa\sum_S |d^\alpha_S|^2\,\delta_\eta(\omega - \Omega_S), \qquad
G_\eta(x) = \frac{1}{\sqrt{2\pi}\,\eta}\,e^{-x^2/(2\eta^2)}, \quad
L_\eta(x) = \frac{\eta/\pi}{x^2 + \eta^2}, \qquad
\kappa = \frac{16\pi^2}{\Omega_{\mathrm{cell}}\, N_k\, n_{\mathrm{spin}}\, n_{\mathrm{spinor}}} \tag{5.2}
$$

where $\eta$ is `energy_resolution`. The real part $\varepsilon_1(\omega)$ follows from a Kramers–Kronig principal-value integral over the output grid, and the independent-particle spectrum $\varepsilon^{0,\alpha}_2(\omega)$ replaces $(\Omega_S, d^\alpha_S)$ with $(E^{\mathrm{QP}}_{c\bk}-E^{\mathrm{QP}}_{v\bk}, d^\alpha_{cv\bk})$.

### <span class="n">5.3</span> Haydock continued fraction {: #abs-haydock }

With `haydock = true`, `bse.bse_jax` computes the full-window TDA spectrum without eigenvectors by running a Lanczos recursion from $|d_\alpha\rangle = \sum_{cv\bk} d^\alpha_{cv\bk}|cv\bk\rangle$ for `number_iterations` steps (coefficients $a_n, b_n$):

$$
\varepsilon^\alpha_2(\omega) = -\frac{\kappa}{\pi}\,\lVert d_\alpha\rVert^2\,\mathrm{Im}\,g^\alpha(\omega + i\eta), \qquad g^\alpha(z) = \cfrac{1}{z - a_1 - \cfrac{b_1^2}{z - a_2 - \cfrac{b_2^2}{z - a_3 - \cdots}}} \tag{5.3}
$$

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $\bk_{\mathrm{co}}$, $\bk_{\mathrm{fi}}$, $N_k$ | Coarse GW grid, fine BSE grid, and BSE $\bk$-point count |
| $n_v$, $n_c$, $n_{\mathrm{occ}}$, $N$ | Active valence/conduction counts, occupied count, transition dimension $n_c n_v N_k$ |
| $\br_\mu$, $\zeta_{\bq\mu}$, $N_\mu$ | ISDF centroids, interpolation vectors, centroid count |
| $V_\bq$, $W_\bq(0)$, $W_\bR$ | Bare and static screened interactions in the ISDF basis |
| $W^{\mathrm{SR}}$, $W^{\mathrm{LR}}$, $h_{\mathrm{fi}}$ | Short-/long-range $W$ split and fine-$\Gamma$ head scalar |
| $A$, $B$, $X^S$, $Y^S$, $\Omega_S$ | Resonant/coupling blocks, exciton amplitudes, excitation energies |
| $w_x$, $d^\alpha_{cv\bk}$, $d^\alpha_S$, $\kappa$, $\eta$ | Exchange spin weight, transition/exciton dipoles, optical prefactor, broadening |

## References {: #refs }

1. M. Rohlfing and S. G. Louie, Phys. Rev. B 62, 4927 (2000).
2. G. Onida, L. Reining, and A. Rubio, Rev. Mod. Phys. 74, 601 (2002).
3. J. Deslippe et al., Comput. Phys. Commun. 183, 1269 (2012).
4. R. Haydock, V. Heine, and M. J. Kelly, J. Phys. C 5, 2845 (1972).
5. E. R. Davidson, J. Comput. Phys. 17, 87 (1975).
6. M. Shao, F. H. da Jornada, C. Yang, J. Deslippe, and S. G. Louie, Linear Algebra Appl. 488, 148 (2016).
7. J. Lu and L. Ying, J. Comput. Phys. 302, 329 (2015).
