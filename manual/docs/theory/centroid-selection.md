# Centroid selection

`centroid.kmeans_cli` How the ISDF interpolation points are chosen: weighted k-means on a pair-density weight, then column-pivoted QR on a Gaussian sketch, in whole symmetry orbits, and on request a Coulomb-weighted refinement off the FFT grid.
{: .page-summary }

<div class="section-cards"></div>

## <span class="n">1</span> What is optimized {: #cs-objective }

The points $\br_\mu$ must make the pair densities of the $\zeta$ fit linearly independent and well sampled. Both selection stages read one object, the positive pair-density Gram at $\bq = 0$, over the same band windows the fit uses; the pruning reads it through a random sketch. The optional refinement of §6 reads the Gram at every $\bq$, weighted by the Coulomb kernel.
{: .intro }

<figure class="flowchart" markdown>
[![ISDF centroid selection](../assets/figures/k1.png)](../assets/figures/k1.png)
<figcaption><strong>Fig. K1.</strong> Centroid selection. Stage 1 builds the k-means weight $w(\br)$, a power of the Gram diagonal; stage 2 runs weighted Lloyd iterations and closes the candidates under the crystal's symmetry; stages 3 and 4 sketch the pair densities on the candidates and keep whole orbits in blocks by their sketched residual until the $N_\mu$ budget is spent. With `--refine coulomb` a fifth stage, not drawn, moves whole orbits down the Coulomb-weighted fit error (§6).</figcaption>
</figure>

### <span class="n">1.1</span> The pair-density Gram {: #cs-gram }

`isdf.core.c_q_from_psi_sm`
{: .in-code }

Every pair $m \in L$, $n \in R$ at every $\bk$ defines a feature $\psi^*_{n\bk}(\br)\psi_{m\bk}(\br)$. Their Gram, with the full-zone k weights $w_\bk$, is:

$$
K(\br,\br') = \sum_\bk w_\bk \sum_{m\in L,\,n\in R} \psi_{m\bk}(\br)\psi^*_{n\bk}(\br)\;\overline{\psi_{m\bk}(\br')\psi^*_{n\bk}(\br')} \tag{1.1}
$$

Restricted to the points, $K(\br_\mu,\br_\nu)$ is the $\bq = 0$ Gram $C_{\bq=0}$ of the [ζ fit](isdf.md). On spinors the spinor indices are contracted open, as in the fit. Occupations never enter: every band in a window has unit weight.

### <span class="n">1.2</span> The importance weight {: #cs-weight }

`centroid.sampling_metric.build_feature_metric_diagonal`
{: .in-code }

The weight is a power of the Gram diagonal, the squared norm of the feature row at each grid point:

$$
s(\br) = K(\br,\br) = \sum_\bk w_\bk\,\rho^L_\bk(\br)\,\rho^R_\bk(\br), \qquad \rho^A_\bk(\br) = \sum_{n\in A}|\psi_{n\bk}(\br)|^2, \qquad w(\br) = s(\br)^{P} \tag{1.2}
$$

with $P = 5/6$ (`--weight-power`; §2.2).

The product form holds for scalar wavefunctions; on spinors $s$ is the open-spin trace. The product is summed per k, not formed from separately k-summed densities. $s$ is symmetrized over the crystal's space group on the FFT grid. A pair adds weight only where both of its states have density, which is why the left window carries the Σ conduction bands as well as the occupied ones: an occupied-only left window gives a slab's vacuum almost no weight.

### <span class="n">1.3</span> Band windows {: #cs-windows }

`centroid.production_output.prune_band_ranges`
{: .in-code }

The default window pair is $L = [0, N_v + N_c^\Sigma)$ and $R = [0, N_b)$: every occupied band plus the input file's `ncond` on the left, every band of the WFN on the right. Without an input file (`-i`) the Σ window is unknown and $L$ widens to $R$. The windows are written into the centroid file's header, and the GW run compares them with its own fit windows ([ISDF §1.2](isdf.md)).

The right window must reach the top of every band sum the centroid file will serve. A basis selected on a smaller window is wrong by electron-volts in $\Sigma^c$ while every upstream check passes ([ISDF §4.4](isdf.md)). The selector flags are on [centroids](../utilities/centroids.md).

!!! refuses
    - A window that drops an occupied band (a `--fit-window` not starting at band 0).
    - A window whose top band exceeds half the plane-wave basis, $0.5\,N_\bG^{\max} n_s$. Raise the cutoff or lower the band count.

## <span class="n">2</span> Weighted k-means {: #cs-kmeans }

Lloyd's algorithm places $M$ candidate points where $w(\br)$ is large, on the periodic cell. It controls spatial coverage, not linear independence; the pruning of §3 supplies the latter.
{: .intro }

### <span class="n">2.1</span> The Lloyd objective {: #cs-lloyd }

`centroid.kmeans_isdf.weighted_kmeans_jax`
{: .in-code }

With positions in fractional coordinates and the lattice metric $\mathsf G = AA^{\mathsf T}$ ($A$ has the lattice vectors as rows), Lloyd's iterations decrease:

$$
J(\{\br_a\}) = \sum_{\br} w(\br)\,\min_a \min_{\mathbf n\in\mathbb Z^3}\,(\br-\br_a+\mathbf n)^{\mathsf T}\,\mathsf G\,(\br-\br_a+\mathbf n) \tag{2.1}
$$

Each step assigns grid points to their nearest candidate under the minimum-image distance (the Voronoi cells $V_a$) and moves each candidate to the $w$-weighted mean of the unwrapped displacements in its cell. Seeding is k-means++; the loop stops when no candidate moves by more than $5\times10^{-3}$ Å, or after 200 steps.

### <span class="n">2.2</span> Point density {: #cs-density }

For a smooth weight in 3-D, weighted quantization places points with asymptotic density:

$$
n(\br) \propto w(\br)^{3/5} = s(\br)^{3P/5} \tag{2.2}
$$

LORRAX uses $P = 5/6$, so the points follow the feature norm, $n \propto s^{1/2}$. The exponent changes only the Lloyd weight; the pruning sketch keeps unit band weights. Eq. (2.2) need not hold after snapping, orbit closure or pruning, or on a thin slab.

### <span class="n">2.3</span> Snapping and orbit closure {: #cs-snap }

`centroid.kmeans_cli._snap_and_unfold`
{: .in-code }

Lloyd runs for $M = \lceil 3\,N_\mu \rceil$ candidates (`--oversample`, default 3). When the crystal has more than one spatial operation, it runs on $\lceil M/n_{\mathrm{sym}} \rceil$ orbit representatives; the representatives are snapped to the FFT grid first and then unfolded by the space group, so every orbit lands exactly on grid points. Without symmetry, duplicates after snapping are moved to nearby free grid points. The refinement of §6 moves the points off the grid onto a finer centroid lattice.

## <span class="n">3</span> Sketched QRCP pruning {: #cs-prune }

The candidate pool is pruned to the point budget $N_\mu$ by column-pivoted QR on a Gaussian sketch whose expected Gram is Eq. (1.1), keeping the candidates that add the most new feature directions.
{: .intro }

### <span class="n">3.1</span> The candidate sketch {: #cs-sketch }

`centroid.sketch_select.build_sketch_q0_via_loadwfns`
{: .in-code }

The orbitals are evaluated at the $M$ candidates $\br_a$ on every full-zone $\bk$. Let $Z$ be the pair matrix, rows $(\bk,m,n)$ and columns the candidates, with $Z^\dagger Z = K(\br_a,\br_b)$. Neither $Z$ nor $K$ is formed; the selector builds the Khatri–Rao Gaussian sketch $Y = \Omega Z$ of $r'$ rows,

$$
Y_j(\br_a) = \frac{1}{\sqrt{r'}}\sum_\bk \sqrt{w_\bk}\,\Big(\sum_{m\in L} g^L_{j\bk m}\,\psi^*_{m\bk}(\br_a)\Big)\Big(\sum_{n\in R} g^R_{j\bk n}\,\psi_{n\bk}(\br_a)\Big), \qquad g \sim \mathcal{CN}(0,1), \qquad \mathbb E\,[Y^\dagger Y] = K \tag{3.1}
$$

with $r' = N_\mu + \max(64, \lceil 0.1\,N_\mu\rceil)$ rows (`--sketch-rows`), against $M \approx 3N_\mu$ columns. On spinors the spinor index of the two factors is contracted, as in the fit. The draws depend on $\bk$, the row and `--seed`, not on the device mesh.

### <span class="n">3.2</span> Blocked pivots {: #cs-pivots }

`centroid.sketch_select.sketch_block_select`
{: .in-code }

With $t$ directions kept, $Q$ their orthonormal basis, a Gaussian sketch keeps on average the fraction $(r'-t)/r'$ of a column's true residual. The selector therefore reads

$$
\hat d(\br_a) = \frac{r'}{r'-t}\,\big\|(1-QQ^\dagger)\,Y(\br_a)\big\|^2 \tag{3.2}
$$

which is unbiased, for a candidate the selection has not conditioned on, for the Schur-complement residual of the kept points $\br_\mu$:

$$
d(\br_a) = K(\br_a,\br_a) - \sum_{\mu\nu} K(\br_a,\br_\mu)\,[K^{-1}]_{\mu\nu}\,K(\br_\nu,\br_a) \tag{3.3}
$$

Each block gathers the columns $C$ of the $b$ best-scoring orbits (`--sketch-block`) and their Gram $H = C^\dagger C$. Orbits enter while their in-block score is at least $\gamma$ times the block's leading score ($\gamma$ = `--sketch-gamma`, 0.7) and they fit the budget; each member is pivoted by pivoted Cholesky on $H$, largest residual first. The block's directions are orthonormalized by CholQR2 and $Y$ is deflated once, $Y \leftarrow Y - QQ^\dagger Y$. With $b = 1$ this is sequential greedy pivoting on $\hat d$. A member below the floor $\sqrt{\epsilon}\,\max_a \|Y(\br_a)\|^2$ of the undeflated sketch, with $\epsilon$ the double-precision machine epsilon, is kept with its orbit but adds no direction.

### <span class="n">3.3</span> Whole orbits {: #cs-orbits }

When the candidates form symmetry orbits, pruning admits orbits, never single points. Each orbit is scored by its mean residual $\langle \hat d \rangle_O$, admitted only if the whole orbit fits in the remaining point budget, and deflated by every member. The written count is therefore at most $N_\mu$, and the output stays orbit-closed.

!!! note
    Near-greedy pivoting maximizes successive residuals, not the smallest eigenvalue of the final Gram. The trace of the discarded residual is a loss in this training metric, not a bound in meV. Pruning a fixed pool cannot recover a region the k-means left empty, and a healthy $\bq = 0$ Gram does not certify every $C_\bq$ of the fit. The refinement of §6 scores the fit at every $\bq$.

## <span class="n">4</span> Rank and the target count {: #cs-rank }

The selector reports how many independent directions it certified, a safe budget for the count, and the count that a tolerance on $\Sigma^x$ needs. The first two are written into the centroid file's header and `kmeans.out`; the third is printed in `kmeans.out`.
{: .intro }

### <span class="n">4.1</span> Pool rank {: #cs-pool-rank }

The rank is the number of pivots taken above the floor, read on the sketch by Eq. (3.2), printed as `pool rank=`. Two stops differ:

- `stop: pool spent`: no unpicked candidate is above the floor. The rank is that of the pool, a lower bound on the rank of the pair set; a larger pool can raise it.
- `stop: point budget`: the budget ran out while candidates still carried directions. The rank of the pair set is not measured, and the run warns `CentroidRankNotEstablished`.

Numerical rank deficiency is reported and never refuses.

### <span class="n">4.2</span> Choosing N_μ {: #cs-target }

`centroid.production_output.centroid_budget`
{: .in-code }

The header also prints, as `budget:`, the safe budget for a 5 meV RMS error in $\Sigma^x$, with $L$ and $B$ the window widths (per Kramers pair on spinors):

$$
N_\mu \approx 4S, \qquad S = \big(L^{1/3} + B^{1/3}\big)^3 \tag{4.1}
$$

Eq. (4.1) is a safe budget for the selection of §3; §4.3 gives the count that a tolerance needs. Eq. (4.1) reached 5 meV on every material measured and over-spends by up to about 2.8×. The measurements are on [ISDF §4](isdf.md#isdf-accuracy), for sets selected without the refinement of §6; the `budget:` line is the same with `--refine coulomb`. Points beyond the pool rank add no direction.

### <span class="n">4.3</span> Where the count comes from {: #cs-count }

`centroid.count_rule`
{: .in-code }

The count that a tolerance on $\Sigma^x$ needs follows from the band windows, the atoms and the semicore count. Here $L$ and $B$ are the tops of the left and right windows and $N_\mathrm{occ}$ the occupied bands, in spinor bands as `kmeans.out` prints them (a scalar file counts each band twice). $N_\mathrm{at}$ counts the atoms in the cell and $N_\mathrm{sc}$ the semicore electrons. The $\bk$ grid is not an input.

No $N_\mu$ points bring $J_v$ below the floor $F_v(N_\mu)$ of Eq. (6.8); $N_\mathrm{floor}(J_v)$ is the count at which that floor equals $J_v$. Its volume term is derived: products of plane waves below two Fermi-like radii $k_L$ and $k_B$ fill a sphere of radius $k_L + k_B$, so the pair space has a sharp edge at $\tfrac12\big(L^{1/3}+B^{1/3}\big)^3$ functions per cell, where the $\tfrac12$ is the Kramers pair. This number equals $S$ of Eq. (4.1), which counts Kramers pairs. A crystal adds a skin and a semicore term:

$$
N_\mathrm{floor}(J_v) = \tfrac12\Big[s' + b\,\ln\frac{J_*}{J_v}\Big]^3, \qquad J_* = 1.86\times10^{-4} \tag{4.2}
$$

$$
b = 0.1425\,N_\mathrm{at}^{1/3} + 0.0157\,\big(L^{1/3}+B^{1/3}\big), \qquad s'^3 = \big[(L-N_\mathrm{sc})^{1/3} + (B-N_\mathrm{sc})^{1/3}\big]^3 + 6\,N_\mathrm{sc} \tag{4.3}
$$

The skin $b\,\ln(J_*/J_v)$ is argued, not proven. Past the edge the Coulomb-weighted spectrum of the pair densities falls exponentially, at a rate set by the atoms, so a residual $J_v$ costs a shell whose thickness grows as the logarithm. The constants 0.1425, 0.0157 and $J_*$ are fitted.

The semicore term is argued, and its coefficient 6 is fitted: the pair densities of semicore shells are atom-like and add a count of their own instead of widening the sphere. $N_\mathrm{sc}$ counts the electrons of shells below each atom's outermost $s$ shell that the pseudopotentials treat as valence (Na 2s2p: 8; Ga or Br 3d: 10; Ni 3s3p3d: 16). The selector reads it as the electrons of the file minus the outer-shell electrons of its atoms. It is the only input that depends on the species.

The production rule adds three factors:

$$
N_\mu^{\mathrm{refined}} = 1.10\times1.45\times N_\mathrm{floor}(J_v), \qquad N_\mu^{\mathrm{unrefined}} = 1.65\,N_\mu^{\mathrm{refined}} \tag{4.4}
$$

The factor 1.45 is fitted: what the refined points of §6 need above the best subspace of the same size. The buffer 1.10 is chosen, not fitted: the largest shortfall seen in a real compound. The factor 1.65 is measured: what the selection of §3 needs above refined points.

The residual $J_v$ at which the RMS error of the bare exchange of the left-window bands reaches a tolerance is fitted, per tolerance:

$$
J_v = J_0\,\big(B/N_\mathrm{occ}\big)^{p} \tag{4.5}
$$

| RMS error of $\Sigma^x$ | $J_0$ | $p$ |
|---|---|---|
| 10 meV | $3.10\times10^{-6}$ | 1.43 |
| 5 meV | $1.16\times10^{-6}$ | 1.34 |
| 1 meV | $9.4\times10^{-8}$ | 1.34 |

For a given tolerance the rule has seven fitted constants and none per species. `kmeans.out` prints every step, and `n_centroids = auto` selects the count ([centroids](../utilities/centroids.md#count)).

!!! note "Measured"
    Eq. (4.2) gives the exact floor of 35 primitive-cell spectra (19 materials, 1–6 atoms) to 4.0 % RMS for $10^{-6}\le J_v\le 10^{-3}$: 20 two-atom spectra set the skin constants (2.7 %), seven the semicore coefficient (4.7 %), and eight were blind (6.9 %), including fcc Al, bcc Na, hBN, antiferromagnetic NiO and solid CH₄ (worst, +18 to +21 %). The skin scales with the atoms, not the first reciprocal lattice vector. Below $J_v=10^{-6}$ hBN needs up to twice the rule (hard 2p tail of the wavefunctions). A fit of the factor 1.45 to pseudopotential hardness failed its blind test (GaAs, GaN: 1.89 predicted, 1.67 and 1.51 measured); it is left constant. The floor is extensive: in three 8-atom cells (Si ideal and with displaced atoms, MgO) it is within 6 % of the rule. For 5 meV the displaced Si cell, which has no symmetry, needed fewer than 0.72 of the rule's refined count and the ideal cell, with 192 operations, 0.90 of it; the unrefined selection was erratic in the ideal cell and stayed above 5 meV at the rule's unrefined count. A CrI₃ monolayer with windows of 144 and 1018 bands, where only unrefined sets could be made, reached 5 meV at 2115 points; the rule gives 3100 refined and 5116 unrefined. Counts are the exchange's: with the pole model of $W$ tied to the point count, quasiparticle energies needed 1.4–1.5 times more in NiO, up to 1.8 in Si.

The tested range is $L$ 8–72, $B$ 40–380 and cells of 1–8 atoms; outside it the rule extrapolates, and `kmeans.out` says so. For slabs and metals the count at a tolerance is not measured beyond what the box states, and Eq. (4.1) remains the safe bound for unrefined points.

## <span class="n">5</span> Symmetry closure {: #cs-symmetry }

An orbit-closed point set lets the GW and BSE runs work on the irreducible k and q wedges. The selector closes the set under the crystal structure; the GW run checks the closure against the WFN.
{: .intro }

### <span class="n">5.1</span> The atomic space group {: #cs-atomic-group }

`symmetry_maps.recover_atomic_space_group`
{: .in-code }

The selector recovers the spatial Seitz operations $\{R|\boldsymbol\tau\}$ that map the lattice onto itself and every atom onto one of the same species. The electronic density, magnetism, time reversal and the WFN's own symmetry table are not consulted: the points are a sampling set, closed under the decorated crystal. A magnetic WFN, whose group is a subgroup, sees a set closed under every operation it uses. `--no-symmetries` selects points without them.

### <span class="n">5.2</span> What the GW run checks {: #cs-closure-check }

On load, the GW run measures whether each operation of the WFN's group permutes the points ([Symmetry](symmetry.md)). A set that is not closed runs, with a warning, on every k and q. Its ISDF tensor file stores every q (4.15× larger on a small Si BSE test input file), and on the 960-point Si test set $\Sigma$ spreads across a k star by 16.9 meV, against 0.7 meV on a closed set.

### <span class="n">5.3</span> Current-density points {: #cs-current }

`--density-mode current` builds the weight and Gram from the three stacked Dirac-current features, $\sum_i |\Psi^\dagger_{m\bk}\alpha^i\Psi_{n\bk}|^2/\alpha_{\mathrm{FS}}^2$ in place of $|\psi^\dagger_{m\bk}\psi_{n\bk}|^2$, with unit band weights. The pruning sketches each component $Z_i(\br_a) = \langle\Psi^L(\br_a)|\alpha^i|\Psi^R(\br_a)\rangle$ with its own Gaussian draw, so $\mathbb E\,[Y^\dagger Y] = \sum_i Z_i^\dagger Z_i$. It writes `centroids_frac_<N>_current.txt` for `centroids_file_current`. The bispinor fit refuses a current set that is not orbit-closed. The refinement of §6 does not apply to a current set (`GATE refine_density_mode`).

## <span class="n">6</span> Coulomb-weighted refinement {: #cs-refine }

With `--refine coulomb` (default `none`) a last stage moves the selected points down the gradient of the Coulomb energy of the interpolation error, at every $\bq$, on a set that remains orbit-closed. The selection of §2 and §3 never reads the Coulomb interaction.
{: .intro }

### <span class="n">6.1</span> The objective {: #cs-refine-objective }

`centroid.refine_objective.value_and_grad`
{: .in-code }

Let $\phi_\bq(\br)$ have one entry $N_k^{-1/2}\rho_{mn\bk}(\br)$ per pair density $\rho_{mn\bk} = \psi^\dagger_{m\bk}\psi_{n\bk+\bq}$, $m \in L$, $n \in R$, and let $\Phi_\bq$ have the columns $\phi_\bq(\br_\mu)$. Then $C_\bq = \Phi_\bq^\dagger\Phi_\bq$ is the Gram of the [ζ fit](isdf.md#isdf-normal), and the fit is a projection in the space of pairs:

$$
\zeta_\bq(\br) = C_\bq^{-1}\,\Phi_\bq^\dagger\,\phi_\bq(\br), \qquad \Pi_\bq = \Phi_\bq\,C_\bq^{-1}\,\Phi_\bq^\dagger \tag{6.1}
$$

ISDF replaces the Coulomb tensor of the pairs, $\mathcal V_\bq = \sum_\bG v(\bq+\bG)\,\phi_\bq(\bG)\,\phi_\bq(\bG)^\dagger$, by $\Pi_\bq\mathcal V_\bq\Pi_\bq$. The loss is the fraction of the trace that the projector does not cover:

$$
J_v = \frac{\sum_\bq \mathrm{tr}\big[(1-\Pi_\bq)\,\mathcal V_\bq\big]}{\sum_\bq \mathrm{tr}\,\mathcal V_\bq} \tag{6.2}
$$

This is the Coulomb energy of the interpolation errors $\delta\rho_{mn\bk}$ relative to that of the pair densities, the metric of density fitting [5]. With $\delta_\bq = 1-\Pi_\bq$, the error tensor $\mathcal V_\bq - \Pi_\bq\mathcal V_\bq\Pi_\bq$ has the positive part $\delta_\bq\mathcal V_\bq\delta_\bq$, whose trace bounds every Coulomb integral $\langle\delta\rho_{mn\bk}|v|\delta\rho_{m'n'\bk'}\rangle$ between two errors. The cross blocks $\delta_\bq\mathcal V_\bq\Pi_\bq$ and $\Pi_\bq\mathcal V_\bq\delta_\bq$ are traceless.

$J_x$ is Eq. (6.2) restricted to the pairs with an occupied right band, the pairs of $\Sigma^x$, in the fit of the full pair set. The stage minimizes the equal mix, which is chosen and not derived, and prints it as `J`:

$$
J = \tfrac12\,\big(J_v + J_x\big) \tag{6.3}
$$

### <span class="n">6.2</span> Kernel and probes {: #cs-refine-kernel }

`centroid.refine_stage.coulomb_table` · `centroid.refine_probes.draw_probes`
{: .in-code }

The Gram needs no sum over pairs. With $P^X_\bk(\br,\br') = \sum_{n\in X}\psi_{n\bk}(\br)\,\psi^\dagger_{n\bk}(\br')$ the projector on window $X$ and $\mathrm{tr}_\sigma$ the spinor trace:

$$
K_\bq(\br,\br') = \phi_\bq(\br)^\dagger\,\phi_\bq(\br') = \frac{1}{N_k}\sum_\bk \mathrm{tr}_\sigma\big[P^L_\bk(\br,\br')\,P^R_{\bk+\bq}(\br',\br)\big], \qquad C_\bq = K_\bq(\br_\mu,\br_\nu) \tag{6.4}
$$

The kernel $v(\bq+\bG)$ is the one that the GW run builds from the same input file, so `-i` is required: the bare kernel for `sys_dim = 3`, the slab truncation for `sys_dim = 2`. The trace is estimated with $n_p$ probes per $\bq$, random functions whose covariance is $v$:

$$
\eta_p(\br) = \sum_\bG \sqrt{v(\bq+\bG)}\;\xi_p(\bG)\,e^{i(\bq+\bG)\cdot\br}, \qquad \mathbb E\,\sum_{p=1}^{n_p} \xi_p(\bG)\,\overline{\xi_p(\bG')} = \delta_{\bG\bG'} \tag{6.5}
$$

With $c_p$ the overlaps $N_k^{-1/2}\langle\eta_p|\rho_{mn\bk}\rangle$ of probe $p$ with every pair density, computed once by FFT:

$$
\mathrm{tr}\big[(1-\Pi_\bq)\,\mathcal V_\bq\big] \approx \sum_{p=1}^{n_p}\Big(\lVert c_p\rVert^2 - \lVert \Pi_\bq c_p\rVert^2\Big) \tag{6.6}
$$

The default is $n_p = 16$ (`--refine-probes`): 15 random probes and one on the $\bG$ of the largest $v(\bq+\bG)$, included exactly.

### <span class="n">6.3</span> Moving whole orbits {: #cs-refine-orbits }

`centroid.refine_descent.refine_points`
{: .in-code }

The variables of the descent are the displacements $\mathbf u_o$ of one representative per orbit, inside the subspace that its site-symmetry group $\mathcal G_o$ leaves fixed:

$$
\{\br_\mu\} = \big\{R\,\br_o + \boldsymbol\tau \;:\; \{R|\boldsymbol\tau\} \in \mathcal G\big\}, \qquad \br_o = \br_o^{0} + \mathbf u_o, \qquad R\,\mathbf u_o = \mathbf u_o \ \ \text{for } \{R|\boldsymbol\tau\} \in \mathcal G_o \tag{6.7}
$$

Every trial representative is placed on a fine centroid lattice of $483840 = 2^9\cdot3^3\cdot5\cdot7$ points per axis, and its images are regenerated by the integer action of the atomic space group $\mathcal G$ (§5.1). L-BFGS starts from the selection and stops when $J$ fell by less than 3 % over 5 iterates. The cap is 60 iterates (`--refine-iterations`); reaching the cap refuses, and no file is written.

### <span class="n">6.4</span> The floor {: #cs-refine-floor }

$\Pi_\bq$ has rank at most $N_\mu$, so by the Eckart–Young theorem [6] no $N_\mu$ points, however chosen, leave less of the trace uncovered than the eigenvalues $\lambda_i$ of $\mathcal V_\bq$ beyond the $N_\mu$ largest:

$$
J_v \;\ge\; F_v(N_\mu) = \frac{\sum_\bq \sum_{i>N_\mu}\lambda_i(\mathcal V_\bq)}{\sum_\bq \mathrm{tr}\,\mathcal V_\bq} \tag{6.8}
$$

The floor $F_v$ is not known to be attainable, and the selector does not compute it; §4.3 gives a rule for it. The descent is local, and different seeds of the selection end in different minima.

!!! note "Measured"
    Si, $L = 16$, $B = 52$ (spinor bands), 192 points: $J$ falls from $3.39\times10^{-3}$ to $7.06\times10^{-5}$ in 43 iterates. Refined sets need 1.4–1.9 times the count at which the floor reaches their $J_v$ (prototype of the same objective); the selection of §3 needs 1.9–3.4 times.
    <!-- 1.4–1.9 and 1.9–3.4: the first campaign's prototype (exact J_v, 32 + 1 probes, sets of 192–576 points in Si, cBN and MgO); the landed code computes neither the floor nor the exact J_v. -->

### <span class="n">6.5</span> Cost {: #cs-refine-cost }

Measured on four A100 for NiO with 2112 points: the refinement takes 22 s warm (compiled programs cached) and 28 s cold. Selection plus refinement take 131 s warm, against 128–209 s for the GW run. Every card holds the whole Gram stacks, which grow as $N_\mu^2 N_k$: 4224 points on the $2\times2\times2$ grid peak at 36.4 GB per card, so an 80 GB card tops out near 5080 points there, and denser $\bk$ grids reach the limit at fewer points. The probe projection holds one array per $\bq$, left band and cell of the FFT box on every card, whatever $N_\mu$: a CrI₃ monolayer at 80 Ry on a $3\times3$ grid ($80\times80\times250$ box, 144 left bands) needs 119 GB per card and refuses.
<!-- 36.4 GB and 5080 points: stage B landing note, item B1 (measured and estimated on the landed code). 131 s and 128–209 s: the same note (data/cold_sel.txt, data/ref_main.json); 22 s and 28 s: leg Bst1 (21.9 s warm, 27.6 s cold). -->

### <span class="n">6.6</span> The refined file {: #cs-refine-file }

`centroid.refine_stage.refine_selection` · `file_io.centroids.write_centroid_file`
{: .in-code }

The rows are written as exact fractions `n1/M n2/M n3/M`, and the header has two more lines, `refine:` and `# centroid lattice: M M M`. `lorrax-gw` reads such a table for the charge set of a scalar or spinor input file.

!!! refuses
    - Other readers (`GATE centroid_lattice_unported`): the bispinor route, the BSE, static screening, htransform, time-dependent GW, the downfold and exciton bands. The epsmat export refuses the ISDF tensor file fitted on such a table (`GATE isdf_centroid_lattice`).
    - The stage itself: `GATE refine_wfn_kgrid` (the stored $\bk$ points are not each node of the regular grid once), `refine_occupations` (smeared or $\bk$-dependent filling), `refine_density_mode` (a current set), `refine_coulomb_settings` (no input file, or a kernel the stage does not build), `refine_point_count` (two points coincide after a move), `refine_not_converged` (the cap), `centroid_orbit_closure`, and `centroid_lattice_rescale` (an FFT extent that does not divide 483840, such as 50, 100, 125 or 250: the fine lattice must contain the FFT grid).

## Notation

| Symbol | Meaning |
|---|---|
| $N_\mu$, $\br_\mu$ | point budget; the selected points |
| $M$, $\br_a$, $\br_b$ | candidate count $\lceil 3\,N_\mu\rceil$; candidate points |
| $L$, $R$ | left and right band windows; $N_v$, $N_c^\Sigma$, $N_b$ occupied, Σ conduction and total bands |
| $w_\bk$ | full-zone k weights, $\sum_\bk w_\bk = 1$ |
| $K(\br,\br')$ | positive pair-density Gram at $\bq = 0$ |
| $s(\br)$, $w(\br)$ | Gram diagonal; k-means weight $s^{P}$ |
| $P$ | Lloyd weight exponent, 5/6 |
| $\rho^A_\bk$ | window density, $A \in \{L,R\}$ |
| $\mathsf G$, $A$ | lattice metric $AA^{\mathsf T}$; lattice vectors as rows |
| $Z$, $Y$, $r'$ | pair matrix on the candidates; its Gaussian sketch; sketch rows |
| $t$, $Q$ | directions kept; their orthonormal basis in the sketch |
| $b$, $\gamma$ | in §3.2: orbits per block; in-block acceptance cut |
| $d(\br_a)$, $\hat d(\br_a)$, $\langle \hat d\rangle_O$ | Schur-complement residual; its sketched estimate; the mean over an orbit $O$ |
| $n_{\mathrm{sym}}$, $\{R\vert\boldsymbol\tau\}$ | number of spatial operations; a Seitz operation |
| $L$, $B$, $S$ | in §4.2: window widths per Kramers pair, and $S = (L^{1/3}+B^{1/3})^3$; in §4.3: the tops of the left and right windows in spinor bands |
| $N_\mathrm{occ}$, $N_\mathrm{at}$, $N_\mathrm{sc}$ | occupied bands, in spinor bands; atoms in the cell; semicore electrons |
| $N_\mathrm{floor}(J_v)$, $J_*$ | count at which the floor $F_v$ equals $J_v$, Eq. (4.2); its fitted reference residual, $1.86\times10^{-4}$ |
| $s'$, $b$ | in §4.3: $L^{1/3}+B^{1/3}$ with the semicore term, and the skin per unit of $\ln(1/J_v)$, Eq. (4.3) |
| $J_0$, $p$ | constants of the tolerance map, Eq. (4.5) |
| $\phi_\bq(\br)$, $\Phi_\bq$ | feature vector of the pair densities at $\br$, entries $N_k^{-1/2}\rho_{mn\bk}(\br)$ with $\rho_{mn\bk} = \psi^\dagger_{m\bk}\psi_{n\bk+\bq}$; the matrix of its columns at the points |
| $C_\bq$, $\Pi_\bq$, $\delta_\bq$ | Gram of the fit, $\Phi_\bq^\dagger\Phi_\bq$; projector $\Phi_\bq C_\bq^{-1}\Phi_\bq^\dagger$ in the space of pairs; $1-\Pi_\bq$ |
| $\mathcal V_\bq$, $v(\bq+\bG)$, $\lambda_i$ | Coulomb tensor of the pairs; Coulomb kernel of the GW run; eigenvalues of $\mathcal V_\bq$ in descending order |
| $J_v$, $J_x$, $J$, $F_v$ | uncovered Coulomb fraction over all pairs; over the pairs with an occupied right band; in §4.3 and §6 their equal mix (`J` in the log; in §2.1 $J$ is the Lloyd objective); the floor of $J_v$ at $N_\mu$ points |
| $K_\bq(\br,\br')$, $P^X_\bk(\br,\br')$, $\mathrm{tr}_\sigma$ | pair-density kernel at transfer $\bq$, with $K = K_{\bq=0}$; projector on the bands of window $X \in \{L,R\}$; trace over the spinor index |
| $\eta_p$, $\xi_p$, $n_p$, $c_p$ | probe; its coefficients; probes per $\bq$ (`--refine-probes`, 16); overlaps of the probe with every pair density |
| $\mathcal G$, $\mathcal G_o$, $\br_o^0$, $\mathbf u_o$ | atomic space group; site-symmetry group, selected position and displacement of the representative of orbit $o$ |
| $N_k$ | number of k-points of the full grid |

## References

1. K. Dong, W. Hu, and L. Lin, J. Chem. Theory Comput. 14, 1311 (2018).
2. A. Gersho, IEEE Trans. Inf. Theory 25, 373 (1979).
3. H. Harbrecht, M. Peters, and R. Schneider, Appl. Numer. Math. 62, 428 (2012).
4. J. Lu and L. Ying, J. Comput. Phys. 302, 329 (2015).
5. J. L. Whitten, J. Chem. Phys. 58, 4496 (1973).
6. C. Eckart and G. Young, Psychometrika 1, 211 (1936).

