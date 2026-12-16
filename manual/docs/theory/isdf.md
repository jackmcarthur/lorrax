# ISDF and V(q)

`gw.isdf_fitting` Pair-density compression onto $N_\mu$ interpolation points, the factored $\bG$-space $\zeta$ fit, and the bare Coulomb metric $V_\bq(\mu,\nu)$.
{: .page-summary }

In plane-wave GW, a window of $N_b$ orbitals generates $O(N_b^2)$ pair densities $\psi^*_{m\bk}(\br)\psi_{n\bk+\bq}(\br)$ on a fine real-space FFT grid (or as $M_{mn}(\bk,\bq,\bG)$ in reciprocal space), even though smooth Bloch states span a much lower-rank subspace than $N_b^2$ or $N_G$. Interpolative separable density fitting (ISDF) exploits that numerical redundancy by reconstructing every pair density across the unit cell from its values at $N_\mu \ll N_G, N_b^2$ selected real-space points $\br_\mu$, using band-independent interpolation vectors $\zeta_{\bq\mu}(\br)$ [1, 2]. That factorization cleanly separates the orbital indices $(m,n)$—which appear only through point values $\psi^*_{m\bk}(\br_\mu)\psi_{n\bk+\bq}(\br_\mu)$—from the plane-wave index $\bG$, which lives solely inside $\zeta_{\bq\mu}(\bG)$. Contracting the bare Coulomb kernel once with $\zeta_{\bq\mu}(\bG)$ collapses every $N_G \times N_G$ two-particle operator—$V_\bq$, $\chi^0_\bq$, $W_\bq$, $\Sigma$, and the BSE kernels—into a compact $N_\mu \times N_\mu$ matrix for the entire workflow.

## Pair-density ansatz {: #isdf-ansatz }

<span id="isdf-pairs"></span>At momentum transfer $\bq$, every orbital product $\rho_{mn\bk\bq}(\br) \equiv \psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br)$ is interpolated from its values at the $N_\mu$ selected points:

$$
\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br) \approx \sum_{\mu=1}^{N_\mu} \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n\bk+\bq}(\br_\mu).
$$

Given a symmetry-closed set of points $\{\br_\mu\}$ and training band windows $m \in L$, $n \in R$, determining the interpolation vectors $\zeta_{\bq\mu}$ is a linear least-squares fit solved once per irreducible $\bq$ at startup.

## Factored G-space fit {: #isdf-fit }

<figure class="flowchart" markdown>
[![ζ fit and bare Coulomb (route G)](../assets/figures/g1.png)](../assets/figures/g1.png)
<figcaption markdown="span"><strong>Fig. G1.</strong> Route-G $\zeta$ fit: (1) form projectors $P^X_\bk(\br_\mu,\bG)$, (2) build $C_\bq, Z_\bq$ via $\bk$-convolution and solve per $\bG$-tile, and (3) contract into $V_\bq$.</figcaption>
</figure>

<span id="isdf-normal"></span>Let $M_{mn\bk\bq}(\bG) = \int d\br\, e^{-i(\bq+\bG)\cdot\br}\,\rho_{mn\bk\bq}(\br)$ be the exact plane-wave pair density. Fitting $\zeta_{\bq\mu}(\bG)$ by least squares across all $\bk$ and training pairs $(m,n) \in L \times R$ forms two matrices: the $N_\mu \times N_\mu$ Gram matrix $C_\bq$ of point-sampled pair densities and the $N_\mu \times N_G$ overlap matrix $Z_\bq$ linking those point samples to $M_{mn\bk\bq}(\bG)$,

$$
C_\bq(\br_\mu,\br_\nu) = \sum_{\bk, m\in L, n\in R} \overline{\rho_{mn\bk\bq}(\br_\mu)}\,\rho_{mn\bk\bq}(\br_\nu),
\qquad
Z_\bq(\br_\mu,\bG) = \sum_{\bk, m\in L, n\in R} \overline{\rho_{mn\bk\bq}(\br_\mu)}\,M_{mn\bk\bq}(\bG).
$$

Minimizing the squared residual over $\bk$ and $L \times R$ then yields the normal equations directly in $\bG$-space:

$$
\sum_{\nu=1}^{N_\mu} C_\bq(\br_\mu,\br_\nu)\,\zeta_{\bq\nu}(\bG) = Z_\bq(\br_\mu,\bG).
$$

To avoid enumerating band pairs or storing real-space wavefunctions on the fine FFT mesh, LORRAX factors the band sums through single-window projectors $P^X_\bk(\br_\mu,\br_\nu) = \sum_{n\in X}\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)$ and $P^X_\bk(\br_\mu,\bG) = \sum_{n\in X}\psi_{n\bk}(\br_\mu)\overline{c_{n\bk}(\bG)}$. <span id="isdf-kconv"></span>Transforming $P^X_\bk$ to the Born–von Kármán lattice $\bR$ turns both $C_\bq$ and $Z_\bq$ into $O(N_k\log N_k)$ correlations:

$$
C_\bq = \sum_\bR e^{i\bq\cdot\bR}\,P^L_\bR\,\overline{P^R_\bR}, \qquad
C_\bq \leftarrow C_\bq + \overline{C_{-\bq}}, \quad Z_\bq \leftarrow Z_\bq + \overline{Z_{-\bq}}.
$$

Conjugation symmetrization closes the asymmetric $L \neq R$ training set into one Hermitian positive-semidefinite Gram matrix over $L\times R \cup R\times L$.

<span id="isdf-rcond"></span>Past the numerical rank of the pair space, $C_\bq$ grows ill-conditioned. LORRAX therefore builds a rank-truncated pseudoinverse $C_\bq^+ = B_\bq B_\bq^\dagger$ retaining eigenvalues $\lambda > \epsilon_\zeta\lambda_{\max}$ (`[expert] zeta_rcond = 1e-8`), dropping any straddled multiplet intact to preserve $\bk$-star symmetry. Startup halts if the effective condition number exceeds $10^8$ or if truncation discards more than $10^{-3}$ of $\mathrm{tr}|C_\bq|$. <span id="isdf-qirr"></span>Orbit-closed points restrict fitting to the irreducible $\bq$-wedge ([symmetry](symmetry.md)); unclosed tables warn and fit every $\bq$-point.

## Bare Coulomb metric V(q) and storage {: #isdf-vq }

<span id="isdf-v"></span>In Rydberg atomic units, the bare Coulomb matrix in the $\zeta$ basis is

$$
V_\bq(\mu,\nu) = \sum_{|\bq+\bG|^2 \le E_V} \zeta^*_{\bq\mu}(\bG)\, v(\bq+\bG)\, \zeta_{\bq\nu}(\bG), \qquad
\zeta_{\bq\mu}(\bG) = \sum_\nu C_\bq^+(\br_\mu,\br_\nu)\,Z_\bq(\br_\nu,\bG),
$$

with $v(\bq+\bG) = 8\pi/|\bq+\bG|^2$ in 3D bulk (or slab/box-truncated kernels for 2D/0D) and `bare_coulomb_cutoff <= zeta_cutoff <= ecutrho`. Applying $C_\bq^+$ per $\bG$-tile and contracting through $\zeta$ keeps round-off linear rather than quadratic in $\kappa(C_\bq)$.

`tmp/zeta.h5` is **not** written by default (`[gw] write_zeta = false`): LORRAX computes $\zeta_{\bq\mu}(\bG)$ on the fly per $\bq$-point and writes $V_\bq$, static $W_\bq(0)$, heads, and compact low-$\bG$ slab shells to `tmp/interactions.h5`. GW restarts, BSE (`kgrid_fine`), exciton bands, and downfolding all run solely from `tmp/interactions.h5`; enable `write_zeta = true` only for BerkeleyGW exports (`lorrax epsmat`/`bsemat`). <span id="isdf-head"></span>In 3D bulk (`mc_average_vcoul_body = true`), the $\bq+\bG\to 0$ slot uses the mini-BZ average $\langle v\rangle$ while retaining $\zeta(\bG=0)$ for the analytic head ([q → 0 head](q0-head.md)); $V_{-\bq} = \overline{V_\bq}$ verifies the fit independently of time reversal.

## Training windows, sizing, and pitfalls {: #isdf-accuracy }

<span id="isdf-windows"></span>LORRAX auto-discovers `interp_points.dat` (generated under `[interp_points]`, default `eqp_tolerance = 5.0` meV in `[1.0, 10.0]` meV), whose crystal space-group orbits permute exactly under every symmetry operation ([orbit closure](centroid-selection.md#cs-symmetry)). Training runs over $m \in L = [0, b_3)$ (occupied bands plus `ncond`) and $n \in R = [0, b_4)$, with $b_4 = \max(\texttt{number\_bands\_chi}, \texttt{number\_bands\_sigma})$. Anchoring both windows at band 0 ensures every occupied pair density enters the fit, and startup halts if any window edge bisects a degenerate multiplet ([band counts](../using/inputs-from-dft.md#bands)); `[expert] zeta_nband` may narrow $R$ only within $[b_3, b_4]$.

<span id="isdf-budget"></span>At `eqp_tolerance = 5.0` meV, off-grid Coulomb refinement ([count rule](centroid-selection.md#cs-count)) cuts $N_\mu$ by 32–56% versus unrefined FFT grids, hitting 1–6 meV RMS near-gap $\Sigma^x$ error. As a sizing rule of thumb, refined sets sit near $N_\mu \approx 5 N_b$ for scalar runs and $N_\mu \sim 3 N_b$ for two-component SOC spinors (Kramers pairs share spatial support). Because each $N_\mu \times N_\mu$ `complex128` matrix occupies $16 N_\mu^2$ bytes ($16 N_\mu^2/P$ per rank on $P = p^2$ GPUs), cutting $N_\mu$ yields quadratic memory savings and cubic speedups. Unrefined FFT-grid sets require $1.4\text{–}4.0\,S$ points, with $S = (L^{1/3} + B^{1/3})^3$ in Kramers pairs.

<figure class="flowchart" markdown>
[![Σx error against N_μ/S](../assets/figures/theory-isdf-sigmax-accuracy.png)](../assets/figures/theory-isdf-sigmax-accuracy.png)
<figcaption markdown="span">RMS (top) and max (bottom) near-gap $\Sigma^x$ error vs. unrefined $N_\mu/S$ for $\mathrm{CrI}_3$, $\mathrm{NiPS}_3$, and CrSBr (diamonds: QR; dashed: 5 meV).</figcaption>
</figure>

Four-component transverse bare exchange $\Sigma^B$ converges just as rapidly, reaching 1% RMS by $1.1\text{–}1.7\,S$ unrefined points and fewer with refinement.

<figure class="flowchart" markdown>
[![Σ^B error against N_μ/S](../assets/figures/theory-isdf-sigmab-convergence.png)](../assets/figures/theory-isdf-sigmab-convergence.png)
<figcaption markdown="span">Diagonal RMS relative error of transverse exchange $\Sigma^B$ vs. unrefined current-mode $N_\mu/S$ for $\mathrm{MoS}_2$ ($S = 226$) and $\mathrm{CrI}_3$ ($S = 769$).</figcaption>
</figure>

<span id="isdf-selection-window"></span>Selection-window hygiene matters as much as $N_\mu$. Picking points on a window narrower than the GW band sum leaves $\Sigma^x$ and the Gram rank deceptively intact while inducing a catastrophic gap collapse. On 1024-band $\mathrm{MoS}_2$ at 897 orbits, selecting on 52 bands drives `eqp1` from 3.455 eV down to −0.364 eV; always span the full `WFN.h5` band window.

## Spinors and four-current channels {: #isdf-spin }

Two-component spinors trace spinor indices $a, b$ inside $C_\bq$, so $(2L, 2B)$ matches the scalar $(L, B)$ rank within 2%. <span id="isdf-bispinor"></span>For four-component GW (`relativity = "4c"`), three transverse-current channels insert Dirac $\alpha^i$ vertices on a dedicated `interp_points_current.dat` table ([current channel](centroid-selection.md#cs-current)). Because $\alpha^i$ makes $C_\bq$ indefinite, current channels solve via pivoted LU with a $10^{-12}\mathrm{tr}(C_\bq)/N_\mu$ signed ridge and strictly require orbit closure.

## References

1. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015).
2. W. Hu, L. Lin, and C. Yang, *J. Chem. Theory Comput.* **13**, 5420 (2017); K. Dong, W. Hu, and L. Lin, *J. Chem. Theory Comput.* **14**, 1311 (2018).
