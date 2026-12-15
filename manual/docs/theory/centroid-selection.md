# Centroid selection

`centroid.kmeans_cli` How LORRAX chooses the $N_\mu$ real-space ISDF points by weighted k-means and Coulomb-weighted off-grid refinement.
{: .page-summary }

In LORRAX, every two-particle object—$V_\bq$, $\chi^0_\bq$, $W_\bq$, and $\Sigma$—is compressed onto $N_\mu$ real-space interpolation points $\br_\mu$. Because the expensive linear algebra scales as $N_\mu^3$, finding the smallest accurate point set directly determines the cost of a GW or BSE calculation. By default (`n_centroids = "auto"`, `--refine auto`, `--refine-step face`), LORRAX estimates the point count from the wavefunction densities, seeds $N_\mu$ symmetry-closed points with fast orbit-summed weighted k-means, and refines whole symmetry orbits off the FFT grid to minimize the Coulomb energy of the pair-density interpolation error.

## The Coulomb-weighted objective {: #cs-refine }

ISDF approximates every pair density $\rho_P(\br) = \psi^\dagger_{m\bk}(\br)\psi_{n\bk+\bq}(\br)$ across a left band window $m \in L$ and right band window $n \in R$ from its values at the points $\{\br_\mu\}$:

$$
\rho_P(\br) \approx \sum_{\mu=1}^{N_\mu} \zeta_{\bq\mu}(\br)\,\rho_P(\br_\mu).
$$

With `-i lorrax.toml`, the left window $L$ covers every occupied band plus the GW conduction window (`ncond`), and the right window $R$ covers all bands in `WFN.h5`. Keeping $L$ narrower than $R$ avoids spending points on high-conduction pairs that never enter $\chi^0$ or $\Sigma$.

If we collect the pair densities at momentum transfer $\bq$ into columns of a matrix $\phi_\bq$ and their values at the selected points into $\Phi_\bq$, then the least-squares ISDF fit is a rank-$N_\mu$ projection in pair space,

$$
\zeta_\bq(\br) = (C_\bq + \lambda_\bq I)^{-1}\,\Phi_\bq^\dagger\,\phi_\bq(\br), \qquad
\Pi_\bq = \Phi_\bq\,(C_\bq + \lambda_\bq I)^{-1}\,\Phi_\bq^\dagger,
$$

where $C_\bq = \Phi_\bq^\dagger \Phi_\bq$ is the pair-density Gram matrix on the points and $\lambda_\bq = 10^{-9}\,\mathrm{tr}(C_\bq)/N_\mu$ is a small ridge for numerical stability. Replacing each pair density by its ISDF interpolant replaces the exact Coulomb matrix $\mathcal{V}_\bq = \sum_\bG v(\bq+\bG)\,\phi_\bq(\bG)\phi_\bq(\bG)^\dagger$ by $\Pi_\bq \mathcal{V}_\bq \Pi_\bq$. LORRAX chooses the point positions by minimizing the fraction of the Coulomb trace left uncovered by this projection [1, 2]:

$$
J_v = \frac{\sum_\bq \mathrm{tr}\big[(1 - \Pi_\bq)\,\mathcal{V}_\bq\big]}{\sum_\bq \mathrm{tr}\,\mathcal{V}_\bq}
    = \frac{\sum_{\bq, P} \langle \delta\rho_P | v_\bq | \delta\rho_P \rangle}{\sum_{\bq, P} \langle \rho_P | v_\bq | \rho_P \rangle},
\qquad
J = \tfrac{1}{2}(J_v + J_x).
$$

This is the Coulomb self-energy of the interpolation error $\delta\rho_P$, the same metric used in Whitten's density fitting [3]. Because $(1 - \Pi_\bq)\mathcal{V}_\bq(1 - \Pi_\bq)$ is positive semidefinite, its trace bounds every off-diagonal error integral $\langle \delta\rho_P | v_\bq | \delta\rho_{P'} \rangle$ and does not depend on the choice of basis in pair space. The second term, $J_x$, evaluates the same fraction restricted to exchange pairs (with an occupied right band) using the same full-window projector $\Pi_\bq$, and the objective combines both with equal weight.

Evaluating $J$ literally would require every pair density on the full real-space grid. Instead, LORRAX uses a stochastic trace with a small set of random Coulomb potentials $\eta_p(\br)$ whose power spectrum is the run's Coulomb kernel $v(\bq+\bG)$—bare in 3D or slab-truncated in 2D:

$$
\eta_p(\br) = \sum_\bG \sqrt{v(\bq+\bG)}\,\xi_p(\bG)\,e^{i(\bq+\bG)\cdot\br},
\qquad
\mathrm{tr}\big[(1 - \Pi_\bq)\,\mathcal{V}_\bq\big] \approx \sum_{p=1}^{n_p} \Big(\|c_p\|^2 - b_p^\dagger (C_\bq + \lambda_\bq I)^{-1} b_p\Big),
$$

where the couplings $c_p[P] = N_k^{-1/2}\langle \eta_p | \rho_P \rangle$ are computed once by FFT and $b_p = \Phi_\bq^\dagger c_p$. Together with the factored band projectors $P^X_\bk(\br,\br') = \sum_{n\in X}\psi_{n\bk}(\br)\psi^\dagger_{n\bk}(\br')$, which yield $C_\bq$ without ever enumerating band pairs, both $J$ and its analytic gradient depend only on the wavefunctions evaluated at the $N_\mu$ points.

By default (`--refine-step face`, `[centroids] refine_step = "face"`), LORRAX evaluates this objective with a Gen-2 face-sharded formulation that keeps memory bounded on large supercells. It replaces the left, occupied, and empty band blocks with $K$, $K$, and $2K$ random orthonormal combinations (keeping any smaller block exact) whose carried wavefunctions stay row-sharded across ranks (`ShardedCarriedBands`, $O(\mathrm{WFN}/P)$ host RAM). Forward orbital evaluation and analytic pullback run through `SphereBoxPlan`-backed exponential-of-semicircle interpolation (`FACE_NUFFT`, half-width 6, oversampling 1.5 [8]) or bounded direct plane-wave sums, without ever materializing `N × pairs` intermediates or persistent $\partial X/\partial \mathbf{u}$ arrays. Pair Gram matrices stay 2D-sharded across the device mesh and are factored by Cholesky on their $\bq$ owners—or streamed one $\bq$ at a time ($N_q^0$ device workspace) via distributed Cholesky with host-staged recycled-factor PCG when a single matrix exceeds card memory—using exact real `dpotrf`/`dpotrs` on time-reversal-invariant momentum (TRIM) points whenever time-reversal symmetry holds. The descent uses 4 Coulomb probes per $\bq$ (one exact on the largest $v(\bq+\bG)$ plus three random), while the earlier full-band replicated-Gram route remains available as `--refine-step kernel` (16 or adaptive probes, coarser symmetry-reduced $\bk$-grid) for reference comparisons.

## Weighted k-means and symmetry-preserving refinement {: #cs-symmetry }

Because the Bloch wavefunctions are smooth functions of position, $J$ is differentiable with respect to the coordinates and can be minimized directly with L-BFGS. To start the optimization, LORRAX runs fast periodic weighted k-means [4] (`kmeans-isdf-v4`, summing directly over grid orbits on device) to place $N_\mu$ well-distributed, orbit-closed points across the unit cell. Under the default `--start auto`, 3D bulk cells (`sys_dim = 3`) seed directly on the occupied charge density (`density`), whereas low-dimensional slabs and molecules with vacuum (`sys_dim < 3`) whose fit window includes unoccupied bands automatically switch to an unpruned full-window pair-density start (`pool` with `oversample = 1`, masked to the active slab support) so vacuum regions neither starve conduction states nor distort k-means. Neither path needs an oversampled pool or QR pruning when refinement runs.

Throughout the refinement, LORRAX moves only one representative point $\br_o$ per symmetry orbit of the crystal's atomic space group $\mathcal{G}$, restricting its displacement $\mathbf{u}_o$ to the subspace left invariant by that site's stabilizer group $\mathcal{G}_o$:

$$
\{\br_\mu\} = \big\{ R\,\br_o + \boldsymbol{\tau} : \{R|\boldsymbol{\tau}\} \in \mathcal{G} \big\},
\qquad
\br_o = \br_o^0 + \mathbf{u}_o,
\qquad
R\,\mathbf{u}_o = \mathbf{u}_o \ \text{for}\ \{R|\boldsymbol{\tau}\} \in \mathcal{G}_o.
$$

Refined points do not have to lie on the FFT grid. LORRAX stores each point as exact rational coordinates on a fine lattice invariant under the space group and regenerates all symmetry images at every step. <span id="cs-closure-check"></span>As a result, the point set stays exactly closed under the crystal symmetry—including magnetic subgroups—degenerate quasiparticle levels never split, and downstream GW and BSE runs work on the irreducible $\bk$ and $\bq$ wedges. If a centroid table is not closed under the wavefunction space group, GW logs a warning and falls back to the full Brillouin zone. Off-grid refined tables work in scalar and two-component spinor GW, BSE (including fine-grid interpolation, exciton bands, and BerkeleyGW exports), downfolding, and `htransform`; only four-component bispinor GW and TD-aGW still require FFT-grid points.

<span id="cs-refine-score"></span>The L-BFGS descent stops once $J$ improves by less than 3% over five steps, typically after 15 to 40 evaluations, and takes about a sixth to a third of a one-shot GW run while reducing $N_\mu$ by 32–56% compared to unrefined points. Because different k-means seeds can land in local minima with similar $J$ but noticeably different near-gap exchange errors, LORRAX scores each finished seed directly on the per-band bare-exchange error. Writing $Q_\bq = 1 - \Pi_\bq$, the error on band $m\bk$ is

$$
\delta\Sigma^x_{m\bk} = -\sum_\bq \sum_{n\in\mathrm{occ}} \big(\Pi_\bq \mathcal{V}_\bq \Pi_\bq - \mathcal{V}_\bq\big)_{PP},
\qquad
\Pi\mathcal{V}\Pi - \mathcal{V} = -Q\mathcal{V}Q - (\Pi\mathcal{V}Q + Q\mathcal{V}\Pi).
$$

The cross term $\Pi\mathcal{V}Q + Q\mathcal{V}\Pi$ has zero trace—so $J$ is blind to it—yet dominates the error of individual bands. Reusing the already-solved probe vectors $a_p = (C_\bq + \lambda_\bq I)^{-1} b_p$ to form $\hat{c}_p = \Phi_\bq a_p$ gives both terms for almost no extra cost:

$$
\big(\Pi_\bq \mathcal{V}_\bq \Pi_\bq - \mathcal{V}_\bq\big)_{PP} \approx \sum_{p=1}^{n_p} \Big(|\hat{c}_{pP}|^2 - |c_{pP}|^2\Big).
$$

By default on `--refine-step face`, LORRAX evaluates this exchange-error score once per finished seed on the exact bands within 10 eV of the gap using **8 validation probes** drawn independently of the 4 descent probes, preventing in-sample bias from underestimating the error (the `kernel` step scores on its descent probes across all left bands). Seeds are refined one by one until the estimated near-gap RMS exchange error meets `--tolerance` (trying up to 3 starts, or 10 for small cells with fewer than 12 orbits), and the start with the lowest near-gap exchange error is written out.

## Choosing the number of points {: #cs-count }

For free electrons below Fermi momenta $k_L$ and $k_B$, pair densities lie strictly inside a sphere of radius $k_L + k_B$, which holds $\tfrac{1}{2}(L^{1/3} + B^{1/3})^3$ plane waves. In a real crystal, Bloch states are not strictly band-limited; their Fourier coefficients decay exponentially past that edge, adding a thin logarithmic skin whose thickness grows as $\ln(1/J_v)$ with the tolerated residual $J_v$.

With `n_centroids = "auto"`, LORRAX predicts the required subspace dimension $N_{\mathrm{floor}}(J_v)$ directly from the FFT-grid densities $\rho_L(\br)$ and $\rho_R(\br)$ of the two band windows using local Thomas–Fermi momentum balls and Weyl counting [5, 6]:

$$
N_{\mathrm{floor}}(J_v) = \int d^3r \int \frac{d^3k}{(2\pi)^3}\,\theta\!\left[\frac{4\pi}{k^2}\,n(\br,k) - \lambda\right],
\qquad
\int_{v n < \lambda} v\,n = J_v \int v\,n,
$$

where $n(\br,k)$ is the overlap volume of the two local Fermi balls with an exponential tail matched past $k_L + k_B$, and $v = 4\pi/k^2$. Because $n(\br,k)$ vanishes wherever $\rho_L(\br)$ vanishes, vacuum in a slab adds nothing to the count, and the integral does not depend on the $\bk$-grid. LORRAX maps the requested `--tolerance` $\epsilon$ (default 5 meV, allowed in 1–10 meV) to $J_v$ and multiplies the subspace floor by the empirical point-to-subspace overhead ($1.45\times$) and a 10% safety margin:

$$
N_\mu^{\mathrm{refined}} = 1.10 \times 1.45 \times N_{\mathrm{floor}}(J_v),
\qquad
J_v = \min\!\left(10^{-3},\; 1.16 \times 10^{-6}\left(\frac{\epsilon}{5\;\mathrm{meV}}\right)^{1.73}\left(\frac{B}{N_{\mathrm{occ}}}\right)^{1.34}\right).
$$

Here $B$ and $N_{\mathrm{occ}}$ are spinor band counts (twice the scalar counts). Without refinement, LORRAX scales this count up by $1.65\times$. The same density count rule also handles interior band windows $[l_0, l_1) \times [r_0, r_1)$ during [BSE downfolding](../utilities/downfold.md).

In benchmarks across 15 bulk crystals and monolayers at the default 5 meV setting, automatic refined counts achieve 0.7–6.1 meV RMS near-gap $\Sigma^x$ error with the default `face` step (13 of 15 at or below 5 meV, closely matching the 1.0–6.0 meV `kernel` step while running at roughly the cost of the GW $\zeta$ fit). Keep two caveats in mind when converging a production calculation: deep semicore levels 10–100 eV below the gap converge slightly more slowly than frontier bands, and GW runs with very large empty-band sums can need roughly $1.4$–$1.8\times$ the exchange count when the tangential $W$ pole count scales with $N_\mu$. In either case, simply lower `--tolerance` or pass an explicit integer count.

## When refinement is turned off {: #cs-pool-rank }

When Coulomb refinement is disabled (`--refine none`) or cannot run—for example on metals, non-uniform $\bk$-grids, runs without `-i lorrax.toml`, or <span id="cs-current"></span>four-component relativistic current-density sets (`--density-mode current`, which write `centroids_frac_<N>_current.txt` from the stacked Dirac current $\psi^\dagger_{m\bk}\alpha^i\psi_{n\bk}$)—LORRAX falls back to selecting points on the FFT grid.

In that fallback path, fast orbit-summed weighted k-means places an oversampled pool of $\lceil 3N_\mu \rceil$ orbit-closed candidates weighted by $s(\br)^{5/6}$ (masked to the slab support on vacuum cells), where $s(\br) = \sum_\bk w_\bk\,\mathrm{Tr}_\sigma[\boldsymbol\rho^L_\bk(\br)\boldsymbol\rho^R_\bk(\br)]$ is the diagonal of the $\bq = 0$ pair-density Gram. Any snapping duplicates are moved to the highest-weight unoccupied FFT points so the pool stays unique and symmetric. LORRAX then builds a random Khatri–Rao Gaussian sketch [7] of the pair densities on those candidates and prunes the pool down to $N_\mu$ by blocked column-pivoted QR in whole symmetry orbits, logging the certified `pool rank=` in `kmeans.out`.

## References

1. I. Duchemin and X. Blase, *J. Chem. Theory Comput.* **17**, 2383 (2021).
2. E. Cancès, G. Kemlin, and A. Levitt, *SIAM J. Matrix Anal. Appl.* **45** (2024).
3. J. L. Whitten, *J. Chem. Phys.* **58**, 4496 (1973).
4. K. Dong, W. Hu, and L. Lin, *J. Chem. Theory Comput.* **14**, 1311 (2018).
5. H. Weyl, *Math. Ann.* **71**, 441 (1912).
6. L. H. Thomas, *Proc. Cambridge Philos. Soc.* **23**, 542 (1927); E. Fermi, *Rend. Accad. Naz. Lincei* **6**, 602 (1927).
7. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015).
8. A. H. Barnett, J. Magland, and L. af Klinteberg, *SIAM J. Sci. Comput.* **41**, C479 (2019).
