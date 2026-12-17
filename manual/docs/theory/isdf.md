# ISDF and V(q)

`gw.isdf_fitting` Pair-density compression onto $N_\mu$ interpolation points, the factored $\bG$-space $\zeta$ fit, and the bare Coulomb metric $V_\bq(\mu,\nu)$.
{: .page-summary }

In real-space GW, storing $G_\bR(\br,\br';t)$ on the full FFT mesh requires $N_r^2$ entries at every lattice vector and time node. Interpolative separable density fitting (ISDF) keeps a compact real-space sketch instead: every orbital product $\psi^*_{m\bk}(\br)\psi_{n\bk+\bq}(\br)$ across the unit cell is reconstructed from its values at $N_\mu \ll N_r, N_b^2$ selected real-space points $\br_\mu$, using band-independent interpolation vectors $\zeta_{\bq\mu}(\br)$ [1, 2].

## Pair-density ansatz and closure on interpolation points {: #isdf-ansatz }

<span id="isdf-pairs"></span>At momentum transfer $\bq$, every pair density $\rho_{mn\bk\bq}(\br) \equiv \psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br)$ is interpolated from its values at the $N_\mu$ selected points:

$$
\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br) \approx \sum_{\mu=1}^{N_\mu} \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n\bk+\bq}(\br_\mu).
$$

<figure class="flowchart compact" markdown>
[![Full real-space grid versus selected ISDF interpolation points](../assets/figures/theory-isdf-grid-vs-points.png)](../assets/figures/theory-isdf-grid-vs-points.png)
<figcaption markdown="span"><strong>Fig. 1.</strong> Full FFT mesh of $N_r$ real-space grid points (left) versus $N_\mu \ll N_r$ orbit-closed ISDF interpolation points $\br_\mu$ concentrated where pair densities carry spectral weight (right).</figcaption>
</figure>

Every four-point quantity in GW is a matrix element between pair densities, so substituting the ansatz closes the entire workflow on these $N_\mu$ points without further approximation:

- **$\chi^0_\bq(\br,\br';t) \approx \sum_{\mu\nu} \zeta_{\bq\mu}(\br)\,\chi^0_\bq(\br_\mu,\br_\nu;t)\,\zeta^*_{\bq\nu}(\br')$** needs $G$ at the points $\br_\mu$ alone—never leaving $\{\br_\mu\}$.
- **$\zeta_{\bq\mu}$ enters only once**, contracting against $v$ into the bare Coulomb matrix $V_\bq(\mu,\nu) = \langle \zeta_{\bq\mu} | v | \zeta_{\bq\nu} \rangle$ (unlike auxiliary-basis RI-GW, no $\langle\zeta_\mu|\zeta_\nu\rangle$ overlap matrix ever enters).
- **The Dyson series closes on the points:** every term of $W_\bq = V_\bq + V_\bq\chi^0_\bq V_\bq + \dots$ multiplies $N_\mu \times N_\mu$ matrices directly, and the self-energy follows the same way ($\Sigma = iGW$, then project onto bands).

The **only** approximation is the pair-density ansatz itself, and its error is controlled directly by $N_\mu$ (`eqp_tolerance`). Given an **orbit-closed** set of points $\{\br_\mu\}$ (meaning every crystal symmetry maps points back onto the set) and training band windows $m \in L$, $n \in R$, finding $\zeta_{\bq\mu}$ is a linear least-squares fit solved once per irreducible $\bq$ at startup.

## Factored G-space fit {: #isdf-fit }

<figure class="flowchart" markdown>
[![ζ fit and bare Coulomb (route G)](../assets/figures/g1.png)](../assets/figures/g1.png)
<figcaption markdown="span"><strong>Fig. G1.</strong> Route-G $\zeta$ fit: (1) form projectors $P^X_\bk(\br_\mu,\bG)$, (2) build $C_\bq, Z_\bq$ via $\bk$-convolution and solve per $\bG$-tile, and (3) contract into $V_\bq$.</figcaption>
</figure>

<span id="isdf-normal"></span>Let $M_{mn\bk\bq}(\bG) = \int d\br\, e^{-i(\bq+\bG)\cdot\br}\,\rho_{mn\bk\bq}(\br)$ be the exact plane-wave pair density. Fitting $\zeta_{\bq\mu}(\bG)$ by least squares across all $\bk$ and training pairs $(m,n) \in L \times R$ forms two matrices: the $N_\mu \times N_\mu$ Gram matrix $C_\bq$ of point-sampled pair densities and the $N_\mu \times N_G$ overlap matrix $Z_\bq$ linking those point samples to $M_{mn\bk\bq}(\bG)$,

$$
\begin{aligned}
C_\bq(\br_\mu,\br_\nu) &= \sum_{\bk, m\in L, n\in R} \rho^*_{mn\bk\bq}(\br_\mu)\,\rho_{mn\bk\bq}(\br_\nu), \\
Z_\bq(\br_\mu,\bG) &= \sum_{\bk, m\in L, n\in R} \rho^*_{mn\bk\bq}(\br_\mu)\,M_{mn\bk\bq}(\bG).
\end{aligned}
$$

Minimizing the squared residual over $\bk$ and $L \times R$ yields the normal equations directly in $\bG$-space:

$$
\sum_{\nu=1}^{N_\mu} C_\bq(\br_\mu,\br_\nu)\,\zeta_{\bq\nu}(\bG) = Z_\bq(\br_\mu,\bG).
$$

Naive real-space ISDF forms or takes an SVD of the full pair-density matrix $M_{mn\bk\bq}(\br)$ in $O(N_r N_k^2 N_b^2)$ loops, while prior momentum-dependent ISDF implementations [2] factor the band sums into single-window projectors but still accumulate $C_\bq$ and $Z_\bq$ via explicit $O(N_k^2)$ sums over $(\bk, \bq)$. LORRAX never forms explicit band pairs or an $N_r$-grid wavefunction table, and accelerates the assembly with **two FFTs**:

1. **Real-space FFTs on single-window projectors ($\bG \leftrightarrow \br$).** For each window $X \in \{L, R\}$, LORRAX forms the $\bG$-space projector $\tilde{P}^X_\bk(\br_\mu,\bG) = \sum_{n\in X}\psi_{n\bk}(\br_\mu)\,c^*_{n\bk}(\bG)$ via one batched GEMM over bands (using plane-wave coefficients $c_{n\bk}(\bG)$), unfolds $\bar{\bk} \to \bk$ in $\bG$-space, and transforms $\bG \to \br$ in streamed centroid batches and real-space planes to obtain $P^X_\bk(\br_\mu,\br) = \sum_{n\in X}\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br) = e^{-i\bk\cdot\br}\sum_\bG \tilde{P}^X_\bk(\br_\mu,\bG)\,e^{-i\bG\cdot\br}$.
2. **Lattice FFT momentum convolutions ($\bk \leftrightarrow \bR$).** <span id="isdf-kconv"></span>With the unitary Born–von Kármán Fourier transform $P^X_\bR(\br_\mu,\br) = N_k^{-1/2}\sum_\bk e^{i\bk\cdot\bR}\,P^X_\bk(\br_\mu,\br)$, the $\bk$-convolution collapses into an elementwise $O(N_k\log N_k)$ product assembling $C_\bq$ and $Z_\bq$ simultaneously across $\bq$:

$$
\begin{aligned}
Z_\bq(\br_\mu,\br) &= \sum_\bk P^L_\bk(\br_\mu,\br)\,P^{R*}_{\bk+\bq}(\br_\mu,\br) \\
                   &= \sum_\bR e^{i\bq\cdot\bR}\,P^L_\bR(\br_\mu,\br)\,P^{R*}_\bR(\br_\mu,\br).
\end{aligned}
$$

Evaluating $Z_\bq(\br_\mu,\br)$ at the $N_\mu$ points directly gives $C_\bq(\br_\mu,\br_\nu) = Z_\bq(\br_\mu,\br_\nu)$ (from point-sampled $P^X_\bk(\br_\mu,\br_\nu)$ without touching the FFT box), while a forward real-space FFT of $e^{-i\bq\cdot\br}Z_\bq(\br_\mu,\br)$ restricted to the $\zeta$ sphere $|\bq+\bG|^2 \le E_\zeta$ produces $Z_\bq(\br_\mu,\bG) = \int d\br\,e^{-i(\bq+\bG)\cdot\br}\,Z_\bq(\br_\mu,\br)$. Because $C_\bq^+$ acts only on the centroid index $\mu$, it commutes with $\br \to \bG$, so LORRAX solves $C_\bq\zeta_\bq(\bG) = Z_\bq(\bG)$ per $\bG$-tile directly on the sphere and never materializes $\zeta_{\bq\mu}(\br)$ on the full 3D FFT mesh. Completing the asymmetric $L \neq R$ training set into $L\times R \cup R\times L$ yields one Hermitian positive-semidefinite Gram matrix:

$$
\begin{aligned}
C_\bq(\br_\mu,\br_\nu) &\leftarrow C_\bq(\br_\mu,\br_\nu) + C^*_{-\bq}(\br_\mu,\br_\nu), \\
Z_\bq(\br_\mu,\bG) &\leftarrow Z_\bq(\br_\mu,\bG) + Z^*_{-\bq}(\br_\mu,-\bG).
\end{aligned}
$$

<span id="isdf-rcond"></span>Past the numerical rank of the pair space, $C_\bq$ grows ill-conditioned. LORRAX therefore builds a rank-truncated pseudoinverse $C_\bq^+ = B_\bq B_\bq^\dagger$ retaining eigenvalues $\lambda > \epsilon_\zeta\lambda_{\max}$ (`[expert] zeta_rcond = 1e-8`), dropping any straddled multiplet intact to preserve $\bk$-star symmetry. Startup halts if the effective condition number exceeds $10^8$ or if truncation discards more than $10^{-3}$ of $\mathrm{tr}|C_\bq|$. <span id="isdf-qirr"></span>Orbit-closed points restrict fitting to the irreducible $\bq$-wedge ([symmetry](symmetry.md)); unclosed tables warn and fit every $\bq$-point.

## Bare Coulomb metric V(q) and storage {: #isdf-vq }

<span id="isdf-v"></span>In Rydberg atomic units, the bare Coulomb matrix in the $\zeta$ basis is

$$
\begin{aligned}
V_\bq(\mu,\nu) &= \frac{1}{V_{\mathrm{cell}}}\sum_{|\bq+\bG|^2 \le E_V} \zeta^*_{\bq\mu}(\bG)\, v(\bq+\bG)\, \zeta_{\bq\nu}(\bG), \\
\zeta_{\bq\mu}(\bG) &= \sum_\nu C_\bq^+(\br_\mu,\br_\nu)\,Z_\bq(\br_\nu,\bG),
\end{aligned}
$$

with $v(\bq+\bG) = 8\pi/|\bq+\bG|^2$ in 3D bulk (or slab/box-truncated kernels for 2D/0D) and `bare_coulomb_cutoff <= zeta_cutoff <= ecutrho`. Applying $C_\bq^+$ per $\bG$-tile and contracting through $\zeta$ keeps round-off linear rather than quadratic in $\kappa(C_\bq)$.

`tmp/zeta.h5` is **not** written by default (`[gw] write_zeta = false`): LORRAX computes $\zeta_{\bq\mu}(\bG)$ on the fly per $\bq$-point and writes $V_\bq$, static $W_\bq(0)$, heads, and compact low-$\bG$ slab shells to `tmp/interactions.h5`. GW restarts, BSE (`kgrid_fine`), exciton bands, and downfolding all run solely from `tmp/interactions.h5`; enable `write_zeta = true` only for BerkeleyGW exports (`lorrax epsmat`/`bsemat`). <span id="isdf-head"></span>The singular $\bq = \bG = 0$ head is omitted from $V_\Gamma$ and restored analytically from `onebody.h5` ([q → 0 head](q0-head.md)); in 3D bulk (`mc_average_vcoul_body = true`), finite $\bq + \bG \ne 0$ Coulomb weights are mini-BZ averaged around each mesh point, and $V_{-\bq}(\mu,\nu) = V^*_\bq(\mu,\nu)$ verifies the fit independently of time reversal.

## Training windows, sizing, and pitfalls {: #isdf-accuracy }

<span id="isdf-windows"></span>LORRAX auto-discovers `interp_points.dat` (generated under `[interp_points]`, default `eqp_tolerance = 5.0` meV in `[1.0, 10.0]` meV). Rather than snapping points onto the discrete FFT mesh by geometry alone, [`lorrax interp-points`](centroid-selection.md) sizes $N_\mu$ automatically from a local Thomas–Fermi/Weyl phase-space integral of the wavefunction densities, then moves orbit-closed space-group representatives continuously off the grid to minimize the bare-Coulomb interpolation error ([orbit closure](centroid-selection.md#cs-symmetry)). Training runs over $m \in L = [0, b_3)$ (occupied bands plus `ncond`) and $n \in R = [0, b_4)$, with $b_4 = \max(\texttt{number\_bands\_chi}, \texttt{number\_bands\_sigma})$. Anchoring both windows at band 0 ensures every occupied pair density enters the fit, and startup halts if any window edge bisects a degenerate multiplet ([band counts](../utilities/qe2wfn.md#bands)); `[expert] zeta_nband` may narrow $R$ only within $[b_3, b_4]$.

<span id="isdf-budget"></span>At `eqp_tolerance = 5.0` meV, off-grid Coulomb refinement ([count rule](centroid-selection.md#cs-count)) cuts $N_\mu$ by 32–56% versus unrefined FFT grids, hitting 1–6 meV RMS near-gap $\Sigma^x$ error. As a sizing rule of thumb, refined sets sit near $N_\mu \approx 5 N_b$ for scalar runs and $N_\mu \sim 3 N_b$ for two-component SOC spinors (Kramers pairs share spatial support). Because dense screening scales quadratically in memory and cubically in work with $N_\mu$ ([ISDF compression and scaling](physics.md#isdf)), shrinking $N_\mu$ pays off immediately in both HBM and wall time. Unrefined FFT-grid sets require $1.4\text{–}4.0\,S$ points, where $S = (|L|^{1/3} + |R|^{1/3})^3$ in Kramers pairs.

<figure class="flowchart" markdown>
[![Σx error against N_μ/S](../assets/figures/theory-isdf-sigmax-accuracy.png)](../assets/figures/theory-isdf-sigmax-accuracy.png)
<figcaption markdown="span">RMS (top) and max (bottom) near-gap $\Sigma^x$ error vs. unrefined $N_\mu/S$ for $\mathrm{CrI}_3$, $\mathrm{NiPS}_3$, and CrSBr (diamonds: QR; dashed: 5 meV).</figcaption>
</figure>

<span id="isdf-selection-window"></span>Selection-window hygiene matters as much as $N_\mu$. Choosing points on a window narrower than the GW band sum leaves $\Sigma^x$ and the Gram rank deceptively intact while inducing a catastrophic gap collapse: on 1024-band monolayer $\mathrm{MoS}_2$, selecting points from only 52 bands collapses the K-point quasiparticle gap (`eqp1`) from 3.455 eV to −0.364 eV. Always select points across the full `WFN.h5` band window.

## Spinors and four-current channels {: #isdf-spin }

Two-component spinors trace spinor indices $a, b$ inside $C_\bq$, so $(2|L|, 2|R|)$ matches the scalar $(|L|, |R|)$ rank within 2%. <span id="isdf-bispinor"></span>For four-component GW (`relativity = "4c"`), three transverse-current channels insert Dirac $\alpha^i$ vertices on a dedicated `interp_points_current.dat` table ([current channel](centroid-selection.md#cs-current)). Because $\alpha^i$ makes $C_\bq$ indefinite, current channels solve via pivoted LU with a $10^{-12}\mathrm{tr}(C_\bq)/N_\mu$ signed ridge and strictly require orbit closure. Four-component transverse bare exchange $\Sigma^B$ converges rapidly, reaching 1% RMS by $1.1\text{–}1.7\,S$ unrefined points and fewer with refinement:

<figure class="flowchart" markdown>
[![Σ^B error against N_μ/S](../assets/figures/theory-isdf-sigmab-convergence.png)](../assets/figures/theory-isdf-sigmab-convergence.png)
<figcaption markdown="span">Diagonal RMS relative error of transverse exchange $\Sigma^B$ vs. unrefined current-mode $N_\mu/S$ for $\mathrm{MoS}_2$ ($S = 226$) and $\mathrm{CrI}_3$ ($S = 769$).</figcaption>
</figure>

## References

1. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015).
2. W. Hu, L. Lin, and C. Yang, *J. Chem. Theory Comput.* **13**, 5420 (2017); K. Dong, W. Hu, and L. Lin, *J. Chem. Theory Comput.* **14**, 1311 (2018).
