# Centroid selection

`centroid.kmeans_cli` How the ISDF interpolation points are chosen: weighted k-means on a pair-density weight, then column-pivoted QR on a Gaussian sketch, in whole symmetry orbits, and, where the run qualifies, a Coulomb-weighted refinement off the FFT grid.
{: .page-summary }

<div class="section-cards"></div>

## <span class="n">1</span> What is optimized {: #cs-objective }

The points $\br_\mu$ must make the pair densities of the $\zeta$ fit linearly independent and well sampled. Both selection stages read one object, the positive pair-density Gram at $\bq = 0$, over the same band windows the fit uses; the pruning reads it through a random sketch. The refinement of §6 reads the Gram at every $\bq$, weighted by the Coulomb kernel.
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

Eq. (4.1) is the safe bound for points selected without the refinement of §6. It reached 5 meV on every material measured ([ISDF §4](isdf.md#isdf-accuracy)) and over-spends by up to about 2.8×. §4.3 gives the count that a tolerance needs, for refined and for unrefined points. The `budget:` line is printed unchanged with `--refine coulomb`, and points beyond the pool rank add no direction.

### <span class="n">4.3</span> Where the count comes from {: #cs-count }

`centroid.count_rule.phase_space_floor`
{: .in-code }

The points interpolate $K_\bq$ of Eq. (6.4), the entrywise product of the two windows' density matrices. $N_\mathrm{floor}(J)$ is the size of the best subspace that leaves the residual $J$, a bound derived in Eq. (6.8). Two semiclassical steps evaluate it: eigenvalues are counted by phase-space volume (Weyl [7]), and at each grid point window $X$ fills a Fermi ball of radius $k_X(\br) = (3\pi^2\rho_X(\br))^{1/3}$ (Thomas–Fermi [8]). The symbol of $K_\bq$ is then the overlap volume $n(\br,k)$ of the two balls at separation $k$:

$$
N_\mathrm{floor}(J) = \int\! d^3r \int\! \frac{d^3k}{(2\pi)^3}\;\theta\Big[\frac{4\pi}{k^2}\,n(\br,k) - \lambda\Big], \qquad \int_{v n<\lambda}\! v\,n \;=\; J \int\! v\,n \tag{4.2}
$$

The second relation sets the level $\lambda$, with $v=4\pi/k^2$. $\rho_X$ is the density of the bands below the window top $X \in \{L, B\}$, in spinor bands. Eq. (4.2) has no fitted constant, and the $\bk$ grid is not an input.

Four results follow without a fit. Eq. (4.2) is bounded by $\tfrac12\big(L^{1/3}+B^{1/3}\big)^3$, the $S$ of Eq. (4.1), reached when the two densities are proportional. It approaches that edge as $J^{1/3}$: fcc Al gives 20.3, 53.4 and 75.8 functions at $J=10^{-1}$, $10^{-2}$, $10^{-3}$, against 20.0, 53.3 and 78.9 exact. Vacuum is excluded, because $n \le \tfrac{4\pi}{3}k_L^3$ vanishes with the left density. Each semicore band adds about 3 functions.

Beyond $k_L+k_B$ the spectrum decays exponentially, so the overlap is continued as $e^{-k/\kappa}$, matched in value and slope at $k_L+k_B-2\kappa$. The form is argued; the two constants of $\kappa = (3\pi^2/\Omega_\mathrm{mat})^{1/3}\big[0.1425\,N_\mathrm{at}^{1/3} + 0.0157\,\big(L_\mathrm{mat}^{1/3}+B_\mathrm{mat}^{1/3}\big)\big]$ are fitted. $\Omega_\mathrm{mat}$ is the volume where $\rho_L > 10^{-3}$ bohr$^{-3}$, and $L_\mathrm{mat}$, $B_\mathrm{mat}$ count each window's bands inside it.

The production count, which `n_centroids = auto` selects ([centroids](../utilities/centroids.md#count)), adds three factors and a tolerance map:

$$
N_\mu^{\mathrm{refined}} = 1.10\times1.45\times N_\mathrm{floor}(J_v), \qquad N_\mu^{\mathrm{unrefined}} = 1.65\,N_\mu^{\mathrm{refined}}, \qquad J_v = 1.16\times10^{-6}\Big(\frac{\epsilon}{5\ \mathrm{meV}}\Big)^{1.73}\Big(\frac{B}{N_\mathrm{occ}}\Big)^{1.34} \tag{4.3}
$$

The factor 1.45 (fitted) is what the refined points of §6 need above the best subspace; 1.65 (measured) is what unrefined points need above refined ones. The buffer 1.10 is chosen: the largest shortfall seen in a real compound. The map from the tolerance $\epsilon$ (1 to 10 meV) to the residual is fitted on 122 refined sets of 27 light-atom crystals, there with the RMS error of $\Sigma^x$ over the whole left window: within one set $\epsilon \propto J^{1/2}$, as for a norm of the fit error, and across sets $J \propto \epsilon^{1.73}$. It has no cell-size factor, and $J_v$ is capped at $10^{-3}$, the top of the tested residuals.

`auto` writes the count of Eq. (4.3) as it is. Measured at that count, refined by the kernel step with the seeds of §6.3, 5 meV asked: the bare exchange of the bands within 10 eV of the gap is at 1.0 to 6.0 meV on fifteen cells, fourteen at or under 5: nine light-atom crystals (hBN the highest, 5.95) and six whose pseudopotentials keep deep shells (HfO₂ with and without Hf 4f in the valence, LaAlO₃, CsAu, MoS₂ and WSe₂ monolayers: 1.4 to 4.7 meV). The default step of §6.8 gives 0.7 to 6.1 meV on the same cells, thirteen at or under 5 (hBN 6.09, diamond 5.11), the six deep-shell cells 1.1 to 4.7. From the best of three or ten seeds, with the error falling about as $N_\mu^{-5}$ near 5 meV, the count each cell needs is 0.67 to 1.08 times Eq. (4.3). The levels of the kept shells themselves, 10 to 100 eV below the gap, are outside the tolerance: they converge later and shell by shell, 1 to 45 meV at the count (La 5s 44, Au 5s 27, Hf 4f 13 to 18) and under 9 meV at 1.15 times it, the Hf 4f levels 16 meV. The residual $J_v$ of a refined set does not order the near-gap error across materials (NaBr and hBN meet the $J_v$ of Eq. (4.3) at 7 to 9 meV; the heavy cells sit at 2 to 4 times theirs with 3 to 5 meV), so the selector does not grow a set on it; §6.7 gives the reason and the estimate it uses instead.

By hand, the band-count form $\tfrac12\big[s' + b\,\ln(J_*/J_v)\big]^3$, with $s'^3 = \big[(L-N_\mathrm{sc})^{1/3} + (B_\mathrm{mat}-N_\mathrm{sc})^{1/3}\big]^3 + 6\,N_\mathrm{sc}$, $b = 0.1425\,N_\mathrm{at}^{1/3} + 0.0157\,\big(L^{1/3}+B_\mathrm{mat}^{1/3}\big)$ and $J_* = 1.86\times10^{-4}$, approximates the floor; `kmeans.out` prints it with $B_\mathrm{mat}$ and the semicore electrons $N_\mathrm{sc}$.

!!! note "Measured"
    Eq. (4.2) with the skin gives the exact floor of 16 spectra (bulk and monolayers) to 7.4 % RMS at $J=10^{-3}$ and 7.6 % at $10^{-4}$ to $10^{-5}$; the band-count form gives 30 % and 8.9 %. A leave-one-class-out refit of the two tail constants, the material threshold, 1.45 and the buffer changes none of them by more than 3 % in $N$. Doubling a MoS₂ monolayer's vacuum raises the exact floor by 1 to 5 %; band counts predict 24 to 29 %. In 8-atom cells the floor is within 6 %; refined sets need 1.17 times it without symmetry, 1.55 with 192 operations. A CrI₃ monolayer (windows 144 and 1018; 507 right-window bands inside the material) gets 2187 points from Eq. (4.3) and 2.3 meV from them, refined by this stage; 1700 points give 6.9 meV. The band-count form gives 3100.

The floor of Eq. (4.2) is low where the pseudopotentials keep deep shells, any shell below the valence with principal quantum number 4 or more (Mo 4s4p, Hf 5s5p and 4f, La 5s5p, Cs 5p, Au 5d): 5 to 26 % at $J_v=10^{-5}$ and up to a factor 2 at $10^{-6}$, where these shells add a steeper tail the densities do not show; for 5 meV over all left bands refined sets then needed 1.05 to 1.74 times Eq. (4.3) ($\mathrm{HfO_2}$ with 4f in the valence the most). That is the kept shells' own levels (above); the bands near the gap are served by the count, and the `hard shells` row of `kmeans.out` names the atoms. The floor is high for antiferromagnetic NiO (21 % at $10^{-3}$; spin-resolved Fermi radii do not change it) and for solid CH₄, a stress test (20 to 26 %). The counts are the exchange's: with the pole model of $W$ tied to the point count, quasiparticle energies needed 1.4 to 1.8 times more points in NiO and Si.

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

Where the run qualifies (`--refine auto`, the default) the points start from k-means on the occupied density, and a last stage moves them in whole orbits down the Coulomb energy of the interpolation error at every $\bq$. The selection of §2 and §3 never reads the Coulomb interaction. Two steps evaluate the same objective. The default, `--refine-step face`, works on a random sketch of the bands and spreads every point-by-point matrix over the device mesh (§6.8 to §6.14). The earlier one, `--refine-step kernel`, works on every band and holds whole Gram stacks on each card (§6.5).
{: .intro }

### <span class="n">6.1</span> The objective {: #cs-refine-objective }

`centroid.refine_objective.value_and_grad`
{: .in-code }

Let $\phi_\bq(\br)$ have one entry $N_k^{-1/2}\rho_{mn\bk}(\br)$ per pair density $\rho_{mn\bk} = \psi^\dagger_{m\bk}\psi_{n\bk+\bq}$, $m \in L$, $n \in R$, and let $\Phi_\bq$ have the columns $\phi_\bq(\br_\mu)$. With $C_\bq = \Phi_\bq^\dagger\Phi_\bq$, the Gram of the [ζ fit](isdf.md#isdf-normal), the fit is a projection in the space of pairs:

$$
\zeta_\bq(\br) = C_\bq^{-1}\,\Phi_\bq^\dagger\,\phi_\bq(\br), \qquad \Pi_\bq = \Phi_\bq\,C_\bq^{-1}\,\Phi_\bq^\dagger \tag{6.1}
$$

ISDF replaces the Coulomb tensor of the pairs, $\mathcal V_\bq = \sum_\bG v(\bq+\bG)\,\phi_\bq(\bG)\,\phi_\bq(\bG)^\dagger$, by $\Pi_\bq\mathcal V_\bq\Pi_\bq$. The loss is the fraction of the trace that the projector does not cover:

$$
J_v = \frac{\sum_\bq \mathrm{tr}\big[(1-\Pi_\bq)\,\mathcal V_\bq\big]}{\sum_\bq \mathrm{tr}\,\mathcal V_\bq} \tag{6.2}
$$

$J_v$ is the Coulomb energy of the interpolation errors relative to that of the pair densities, the metric of density fitting [5]. Its numerator bounds every Coulomb integral between two errors.

$J_x$ is Eq. (6.2) restricted to the pairs of $\Sigma^x$, those with an occupied right band, in the fit of the full pair set. The stage minimizes their equal mix, which is chosen and not derived, and prints it as `J`:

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

The kernel $v(\bq+\bG)$ is that of the GW run (bare for `sys_dim = 3`, slab-truncated for `sys_dim = 2`), so `-i` is required. The trace is estimated with $n_p$ probes per $\bq$, random functions of covariance $v$:

$$
\eta_p(\br) = \sum_\bG \sqrt{v(\bq+\bG)}\;\xi_p(\bG)\,e^{i(\bq+\bG)\cdot\br}, \qquad \mathbb E\,\sum_{p=1}^{n_p} \xi_p(\bG)\,\overline{\xi_p(\bG')} = \delta_{\bG\bG'} \tag{6.5}
$$

With $c_p$ the overlaps $N_k^{-1/2}\langle\eta_p|\rho_{mn\bk}\rangle$ of probe $p$ with every pair density, computed once by FFT:

$$
\mathrm{tr}\big[(1-\Pi_\bq)\,\mathcal V_\bq\big] \approx \sum_{p=1}^{n_p}\Big(\lVert c_p\rVert^2 - \lVert \Pi_\bq c_p\rVert^2\Big) \tag{6.6}
$$

One probe sits on the $\bG$ of the largest $v(\bq+\bG)$ and is included exactly; the others are random (`--refine-probes`). The kernel step uses $n_p = 16$. The face step descends on $n_p = 4$ unless the flag is given, and judges the result on 8 further probes of its own (§6.11).

### <span class="n">6.3</span> Moving whole orbits {: #cs-refine-orbits }

`centroid.kmeans_cli.select_points` · `centroid.refine_descent.refine_points`
{: .in-code }

The descent starts from weighted k-means at $N_\mu$ points on the occupied density (Eq. (1.2) with both windows set to the occupied bands), with no pool and no prune (`--start density`). After the refinement this start agrees with the pool start of §3 in NiO, hBN, an 8-atom Si cell without symmetry and CrI₃: 2.5 against 2.1 meV RMS on $\Sigma^x$ in NiO at 573 points. `--start pool` remains the default without refinement and on the current channel.

The variables of the descent are the displacements $\mathbf u_o$ of one representative per orbit, inside the subspace that its site-symmetry group $\mathcal G_o$ leaves fixed:

$$
\{\br_\mu\} = \big\{R\,\br_o + \boldsymbol\tau \;:\; \{R|\boldsymbol\tau\} \in \mathcal G\big\}, \qquad \br_o = \br_o^{0} + \mathbf u_o, \qquad R\,\mathbf u_o = \mathbf u_o \ \ \text{for } \{R|\boldsymbol\tau\} \in \mathcal G_o \tag{6.7}
$$

Every trial representative is placed on a centroid lattice that contains the FFT box on every axis and that every operation maps onto itself: $483840 = 2^9\cdot3^3\cdot5\cdot7$ points per axis wherever the box divides it, otherwise the multiple of the box extents nearest that size (484000 for an $80\times80\times250$ box; `symmetry_maps.fine_lattice`), and the integer action of the atomic space group $\mathcal G$ (§5.1) regenerates its images. L-BFGS stops when $J$ fell by less than 3 % over 5 iterates. Reaching the cap of 200 iterates (`--refine-iterations`) refuses under `--refine coulomb`, and no file is written; under `auto` the last iterate is kept. A trial step that would put two points on one lattice row is refused by the line search, which shortens the step.

The descent never creates or merges orbits, so a set keeps its k-means seed, and at the count of Eq. (4.3) the seed decides more than the count. Two seeds of one cell differ by 1.1 to 13 times in the near-gap exchange error (NaBr 0.66 and 8.54 meV; NaH, 5 orbits of 48, 2.0 to 34 meV over ten seeds; CsAu 3.4 and 22.6); 15 % more points change it by 2. The final $J$ does not rank the seeds (§6.7). Seeds are therefore refined one after another until the estimate of §6.7 (§6.11 on the face step) meets the tolerance, at most ten below 12 orbits and three otherwise, and the lowest estimate is written (`--starts`). On fifteen cells the kernel step takes 1.8 seeds on average and ends at 1.0 to 6.0 meV for 5 asked; hBN is the one above 5, because none of its seeds passes. The face step takes 2.1 seeds on the same cells and ends at 0.7 to 6.1 meV, with hBN (6.09) and diamond (5.11) above 5.

### <span class="n">6.4</span> The floor {: #cs-refine-floor }

$\Pi_\bq$ has rank at most $N_\mu$, so by the Eckart–Young theorem [6] no $N_\mu$ points leave less of the trace uncovered than the eigenvalues $\lambda_i$ of $\mathcal V_\bq$ beyond the $N_\mu$ largest:

$$
J_v \;\ge\; F_v(N_\mu) = \frac{\sum_\bq \sum_{i>N_\mu}\lambda_i(\mathcal V_\bq)}{\sum_\bq \mathrm{tr}\,\mathcal V_\bq} \tag{6.8}
$$

$F_v$ is not known to be attainable, and the selector does not compute it. §4.3 estimates the count at which it equals a given $J_v$. The descent is local.

!!! note "Measured"
    Si, $L = 16$, $B = 52$ (spinor bands), 192 points from the pool start: $J$ falls from $3.39\times10^{-3}$ to $7.06\times10^{-5}$ in 43 iterates. The points that refined and unrefined sets need above the floor are in §4.3.

### <span class="n">6.5</span> Cost of the kernel step {: #cs-refine-cost }

The numbers of this section are those of `--refine-step kernel`, named for the device kernel that holds the whole Gram stacks, not for the Coulomb kernel $v$. §6.12 has the default step's. On four A100, NiO with 2112 points from the pool start is refined in 12 s, against 128–209 s for the GW run. Every card holds the whole Gram stacks, which grow as $N_\mu^2 N_k$: 4224 points on the $2\times2\times2$ grid peak at 36.4 GB per card, so an 80 GB card tops out near 5080 points there.

The probe projection works through the left window in blocks, so that the boxes of one block stay within 12 GB per card (`refine_probes._blocks`); a window that fits is one block. A CrI₃ monolayer at 80 Ry on a $3\times3$ grid ($80\times80\times250$ box, windows 144 and 1018, 9 $\bq$) is refined at the 2187 points of Eq. (4.3) in 155 s on one node with four A100: 31 s of projection and 89 s of descent (47 evaluations), at 44 GB per card and 51 GB of host memory per rank. One seed is refined there, because its estimate (§6.7) meets the tolerance. Before the blocks it needed 119 GB per card. Before the selection is spent, `--refine auto` estimates the stage's memory per card (the Gram stacks, the wavefunctions of the window hull and the couplings) and does not refine above 85 % of a card; a $20\times20\times20$ grid is far beyond that. Points refined on a coarser grid of the same cell serve a denser one in part: at 280 points on $4\times4\times4$, MgO gives 8.2 meV with points refined on $3\times3\times3$, 4.9 with points refined on $4\times4\times4$ and 143 with unrefined points (Si at 272 points on $3\times3\times3$: 4.4, 1.8 and 73).

The kernel step uses the irreducible wedge of $\bk$ where the set is closed under the operations, and pads the point count to a multiple of 64 so that seeds share one compiled program. Its first implementation took 407 s on the CrI₃ case above.

### <span class="n">6.6</span> The refined file {: #cs-refine-file }

`centroid.refine_stage.refine_selection` · `file_io.centroids.write_centroid_file`
{: .in-code }

The rows are written as exact fractions `n1/M1 n2/M2 n3/M3`, and the header has two more lines, `refine:` and `# centroid lattice: M1 M2 M3`. A table from the density start has no `pool rank=` line, because nothing is pruned. GW (charge set of a scalar or spinor input file), the BSE (also on `kgrid_fine`), the static-W rebuild, the downfold, exciton bands, htransform and the BerkeleyGW exports read a refined table; they evaluate the wavefunctions at the points by a direct sum over the plane waves.

!!! refuses
    - Readers of FFT-box points only (`GATE centroid_lattice_unported`): the bispinor route and time-dependent GW. `--refine auto` does not refine for a bispinor input file.
    - The stage under `--refine coulomb`: `GATE refine_bispinor`, `refine_memory`, `refine_wfn_kgrid`, `refine_occupations`, `refine_density_mode`, `refine_coulomb_settings`, `refine_point_count`, `refine_not_converged` and `centroid_orbit_closure`. Under `auto` the same conditions select the unrefined pool start instead. The condition of each is on [centroids](../utilities/centroids.md#refusals).
    - The stage under `auto` as well: `GATE refine_options` (`--refine-sketch` or `--refine-face-route` with `--refine-step kernel`, or a malformed value), and on the face step `refine_face_route` (no route for the solves: `--refine-face-route mesh` on a device mesh without a distributed LU solve, or, where no card limit is known, a pair Gram that neither route can hold, §6.13) and `refine_face_value` (a solve that returned wrong numbers).

### <span class="n">6.7</span> The exchange error of a band {: #cs-refine-score }

`centroid.refine_objective._band_caps` · `centroid.refine_stage.exchange_score`
{: .in-code }

$J$ does not rank two point sets by the exchange error of the bands near the gap, because that error holds a term that no trace can hold. For the pair $P = (m\bk,\,n\,\bk{+}\bq)$ the fit replaces the diagonal element $(\mathcal V_\bq)_{PP}$ by that of $\Pi_\bq\mathcal V_\bq\Pi_\bq$, so the exchange of band $m$ at $\bk$ changes by

$$
\delta\Sigma^x_{m\bk} = -\sum_\bq\,\sum_{n\,\in\,\mathrm{occ}}\Big[\big(\Pi_\bq\mathcal V_\bq\Pi_\bq\big)_{PP} - \big(\mathcal V_\bq\big)_{PP}\Big] \tag{6.9}
$$

With $Q_\bq = 1-\Pi_\bq$,

$$
\Pi\,\mathcal V\,\Pi - \mathcal V \;=\; -\,Q\,\mathcal V\,Q \;-\; \big(\Pi\,\mathcal V\,Q + Q\,\mathcal V\,\Pi\big) \tag{6.10}
$$

The first term is the Coulomb norm of the residual, of second order in it; summed over the pairs with an occupied right band it is the numerator of $J_x$. The second is a cross term between the fit and its residual, of first order and of either sign. Its trace over all pairs vanishes, $\mathrm{tr}\,\Pi\mathcal V Q = 0$, but its diagonal elements do not. On a model crystal at $J = 4\times10^{-6}$ the cross term of a band is 20 to 50 times its norm term.

The probes of §6.2 give both terms. Each evaluation already solves for $a_p = C_\bq^{-1}\Phi_\bq^\dagger c_p$, so the fitted overlaps $\hat c_p = \Pi_\bq c_p = \Phi_\bq a_p$ cost one more product, and

$$
\big(\Pi_\bq\mathcal V_\bq\Pi_\bq\big)_{PP} - \big(\mathcal V_\bq\big)_{PP} \;\approx\; \sum_{p=1}^{n_p}\Big(\lvert\hat c_{pP}\rvert^2 - \lvert c_{pP}\rvert^2\Big) \tag{6.11}
$$

The kernel carries its units, so Eq. (6.9) with Eq. (6.11) is in meV. With one $\bq$ per star the sum over a star at $\bk$ equals the sum over the orbit of $\bk$ at the representative $\bq$, so the sums are averaged over the orbit of each $\bk$. The cost is $N_q N_k\,n_p\,L\,N_\mathrm{occ}\,N_\mu$ per evaluation, about 1 % of it. The stage prints the RMS over $\bk$ and the bands within 10 eV of the gap as `exchange error`, and the selector ranks the seeds by it (§6.3). On the kernel step these sums are part of every evaluation and use the probes of the descent. The face step makes the estimate apart, on exact bands and on probes of its own (§6.11).

!!! note "Measured"
    82 refined sets of eleven cells, six or ten seeds each, against the exact exchange: estimate over exact is 0.88, 1.03 and 1.19 at the 10th, 50th and 90th percentile (probe noise adds in quadrature). The rank correlation with the exact error over the seeds of a cell is 0.77 to 1.00, against $-0.54$ to 0.89 for $J$. No set passes 5 meV by the estimate and fails it exactly; three fail by the estimate at 5.1 to 5.2 meV with 4.8 to 4.9 exact.

### <span class="n">6.8</span> The band sketch {: #cs-face-sketch }

`centroid.refine_sketch.sketch_plan` · `centroid.refine_sketch.default_sketch`
{: .in-code }

§6.8 to §6.14 describe the default step, `--refine-step face`. The objective is Eq. (6.3), the probes are those of §6.2 and the descent is that of §6.3. What changes is which bands enter an evaluation and where its matrices live.

The bands enter the Gram $C_\bq$ and the right-hand sides of the fit only through the two window projectors of Eq. (6.4), and the work of an evaluation grows with the number of bands under each projector. The step replaces each projector by a random estimate of itself. It splits the bands into three blocks, the left window, the occupied right bands and the empty right bands, and replaces a block of $n$ bands by $K < n$ combinations:

$$
\varphi_{s\bk} = \sqrt{\frac{n}{K}}\,\sum_{b=1}^{n}\overline{Q_{bs}}\,\psi_{b\bk}, \qquad \sum_{s=1}^{K}\lvert\varphi_{s\bk}\rangle\langle\varphi_{s\bk}\rvert = \frac{n}{K}\sum_{b,b'}\overline{(QQ^\dagger)_{bb'}}\;\lvert\psi_{b\bk}\rangle\langle\psi_{b'\bk}\rvert \tag{6.12}
$$

$Q$ is an $n\times K$ matrix, the orthonormalized columns of a complex Gaussian matrix, the same at every $\bk$. Its column space is uniformly distributed, so $\mathbb E\,[QQ^\dagger]$ commutes with every unitary matrix and has trace $K$:

$$
\mathbb E\,[QQ^\dagger] = \frac{K}{n}\,\mathbf 1 \quad\Longrightarrow\quad \mathbb E\,\Big[\sum_{s=1}^{K}\lvert\varphi_{s\bk}\rangle\langle\varphi_{s\bk}\rvert\Big] = \sum_{b=1}^{n}\lvert\psi_{b\bk}\rangle\langle\psi_{b\bk}\rvert \tag{6.13}
$$

The sketched projector is unbiased, and the Gram inherits it. By Eq. (6.4) $C_\bq$ is a sum of products of one left and one right projector, the right one is the sum of its occupied and empty blocks, and the three blocks are drawn independently, so the sketched Gram $\tilde C_\bq$ has $\mathbb E\,[\tilde C_\bq] = C_\bq$. The right-hand side $\Phi_\bq^\dagger c_p$ is the kernel $K_\bq$ with one leg at a point and the other integrated against the probe, and $\lVert c_p\rVert^2$ is $K_\bq$ integrated against the probe on both legs, so both keep their expectation too. All of this is derived. $J$ itself is not linear in these objects (it holds $\tilde C_\bq^{-1}$ and a ratio), so the descent sees the objective of Eq. (6.3) up to sketch noise, not an unbiased estimate of it. A block with $n \le K$ is kept exact.

One rule in the point count sets the three sizes, for the left, occupied and empty blocks:

$$
K_L = K_O = K, \qquad K_V = 2K, \qquad K = \min\big\{K' = 32, 48, 64, \dots \;:\; 3K'^2\,N_k \ge 4\,N_\mu\big\} \tag{6.14}
$$

The form is derived and the constant is measured. $\tilde C_\bq$ is a sum of one rank-one term per sketched pair and $\bk$, $K_L(K_O+K_V)N_k = 3K^2N_k$ of them, so with fewer pairs than points it is singular wherever the points are: the count of pairs must reach $N_\mu$. The factor 4 comes from runs on a CrI₃ monolayer (windows 144 and 1018, 9 $\bk$). At 12.6 pairs per point (2187 points, sizes 32, 32, 64) the refined sets are within 1.7 to 2.8 meV of their reference (§6.11). At 7.1 (8748 points, 48, 48, 96) and at 3.2 (8748 points, 32, 32, 64, in an earlier version of the step) the descents ran to the stop rule of §6.3, with $J$ near $10^{-7}$ at the end. No run has located the ratio below which the descent degrades. The floor of 32, the step of 16 and $K_V = 2K_O$ are chosen. On the 9 $\bk$ of CrI₃ the rule gives 32 up to 6912 points, 48 up to 15552 and 64 above.

Memory can override the rule. When the memory estimate of the step at this $K$ passes 85 % of a card, $K$ is lowered in steps of 16, and the log says so, but never below 32 nor below 1.5 pairs per point, $3K^2N_k \ge 1.5\,N_\mu$. That takes the pairs below Eq. (6.14): on four 80 GB cards the CrI₃ runs at 13122, 15309 and 17496 points were lowered to $K = 32$, to 2.1, 1.8 and 1.6 pairs per point. The first two ran to the stop rule and the third was capped at 8 iterates; their sets were not compared with a reference, and the floor sits just under what ran. When the smallest $K$ allowed does not fit, `auto` writes the unrefined selection and `coulomb` refuses (`GATE refine_memory`).

The combinations are formed on the devices during the pass over `WFN.h5` that the weight of §1.2 makes anyway, and no process holds a band window. The point count is not yet known in that pass when the count rule sets it, so 64, 64 and 128 combinations are kept and the stage takes the first $K$, $K$ and $2K$ of them: the Gaussian matrix is drawn column by column, and a subset of the columns of a random orthonormal basis is again one. The exact bands that the estimate of §6.11 needs are kept in the same pass. Each process holds the kept bands on its host until the stage ends, $16\,N_k\,n_\mathrm{rows}\,n_s N_\bG$ bytes with $n_\mathrm{rows}$ the kept combinations plus the exact bands and $N_\bG$ the plane waves of a $\bk$ (442 rows and 10.4 GB for CrI₃). A file that does not store the full $\bk$ grid, a request for more than 64 combinations, and kept bands above 16 GiB per process take a second pass over the file instead; the `band sketch` line of the log says which.

!!! note "Measured"
    Fifteen cells at the count of Eq. (4.3), 5 meV asked, one A100 each, against the exact exchange of the written sets: the near-gap error has median 2.63 meV and maximum 6.09 on the face step, against 2.27 and 5.95 on the kernel step. In nine of the cells at least one block is sketched; in the other six every block has no more bands than its $K$, and the step differs from the kernel step by its probes. With the empty block alone sketched (64 or 128 combinations, an earlier version of the step), Na₂O and HfO₂ sets at twice their count end where sets refined on every band end: 0.07 to 0.14 meV sketched, 0.07 to 0.12 on every band.

### <span class="n">6.9</span> Orbitals at the points {: #cs-face-orbitals }

`centroid.refine_stage.orbital_route` · `centroid.es_nufft.eval_and_grad_nufft`
{: .in-code }

Every evaluation needs the $n_b = K_L+K_O+K_V$ sketched orbitals and their gradients at $N_\mu$ points off the FFT grid. The plane-wave sum gives them exactly,

$$
\varphi_{s\bk}(\br_\mu) = \sum_\bG c_{s\bk}(\bG)\,e^{i(\bk+\bG)\cdot\br_\mu} \tag{6.15}
$$

at $N_k\,n_b\,n_s\,N_\bG\,N_\mu$ operations for the values and three times that for the gradient. The other route interpolates. Once per run the plane-wave coefficients of each band are divided by the transform of the interpolation kernel and transformed to a grid of 1.5 times their extent on every axis. At each evaluation the value and the gradient at a point are read from the $8\times8\times8$ grid values around it, with the exponential-of-semicircle kernel of Barnett, Magland and af Klinteberg [9] and its analytic derivative. That is 512 grid values per point and band whatever $N_\bG$, and the gradient returned is the exact gradient of the interpolant, so the line search sees one consistent function.

The accuracy this needs follows from what $J$ is. At a refined set $J \approx 10^{-6}$ is the square of a relative residual, $\sqrt J \approx 10^{-3}$ in the Coulomb norm. A relative error $\varepsilon$ in the orbitals at the points enters that residual once, to first order, so it moves $\sqrt J$ by about $\varepsilon$ and not $J$ by $\varepsilon$: $\varepsilon = 10^{-5}$ changes $\sqrt J$ by a percent. This is an estimate, not a bound. The width of 8 was chosen on it.

The route is picked once per run. The orbitals are interpolated when a $\bk$ has at least 20000 plane waves and the grids of the sketched bands, $\lceil N_k/N_\mathrm{dev}\rceil\,n_b n_s$ complex fields per card, fit 45 % of a card. Otherwise every device sums the plane waves of its own $\bk$. Both thresholds are chosen.

!!! note "Measured"
    On a test crystal (CPU), 8 values per axis at oversampling 1.5 reproduce the objective of the plane-wave sum to $9\times10^{-9}$ and its gradient to $3\times10^{-6}$, relative; 16 values per axis at oversampling 2 reproduce both to $6\times10^{-15}$. CrI₃ interpolates: its 128 sketched bands on a $56\times56\times192$ grid take 6.9 GiB per card on four cards. The fifteen cells of §6.8 took the plane-wave sum.

### <span class="n">6.10</span> Layout on the device mesh {: #cs-face-layout }

`centroid.refine_face.value_and_grad_face`
{: .in-code }

The step is laid out as the ζ fit is ([Parallel algorithms §1](parallel-algorithms.md#par-mesh)), on the $p_x\times p_y$ mesh of $N_\mathrm{dev}$ devices. In this section $C_\bq$, $\Phi_\bq$ and $c_p$ are those of the sketched pairs.

**Orbitals at the points.** The sketched spinors $X_{\bk b}(\mu) = \varphi_{b\bk}(\br_\mu)$ need $N_k\,n_b\,n_s\,N_\mu$ entries. The $q$ owners share the values. With `balanced` and enough room, each device keeps the three spatial derivatives for its own grid slots until it contracts the gradient. Otherwise the pullback samples the orbitals again.

**The Gram, tile by tile.** $C_\bq$ has rows on `x` and columns on `y`. Each device builds its tile from the two orbital projectors. The triangular schedule exchanges conjugate tiles with their transpose partners. The entries are

$$
C_\bq(\mu,\nu) = \frac{1}{N_k}\sum_\bk \mathrm{tr}_\sigma\big[P^L_\bk(\mu,\nu)\,P^R_{\bk+\bq}(\nu,\mu)\big], \qquad P^W_\bk(\mu,\nu) = \sum_{b\in W} X_{\bk b}(\mu)\,X_{\bk b}(\nu)^\dagger \tag{6.16}
$$

This is Eq. (6.4) at the points, on the sketched bands. For each $\bk$ a device forms the two projector tiles and one entrywise product per $\bq$, $N_k\,(K_L+K_R+N_q)\,n_s^2N_\mu^2$ operations over the mesh, with $K_R = K_O+K_V$. A device keeps the right tiles of every $\bk$ while it sums. When they and the stack pass 0.6 of a card it rebuilds the right tile for each pair of $\bq$ and $\bk$ instead, at $N_q$ times the right-tile work (`Gram tiles rebuilt per q` in the log).

**The owner solve.** Each owner normally gets up to $\lceil N_q/N_\mathrm{dev}\rceil$ matrices and reuses each Cholesky factor for two solves. The ridge is $\lambda_\bq = 10^{-9}\,\mathrm{tr}\,C_\bq/N_\mu$. With $b_p = \Phi_\bq^\dagger c_p$ and $D$ the projector on pairs with an occupied right band, the solves are

$$
\begin{aligned}
a_p &= (C_\bq+\lambda_\bq)^{-1}\,b_p, & b^D_p &= \Phi_\bq^\dagger D\,c_p,\\
z_p &= (C_\bq+\lambda_\bq)^{-1}\big(b^D_p - C^D_\bq\,a_p\big), & C^D_\bq &= \Phi_\bq^\dagger D\,\Phi_\bq
\end{aligned} \tag{6.17}
$$

The two parts of the objective follow from $a_p$:

$$
J_v = 1 - \frac{\sum_{\bq p}\mathrm{Re}\;b_p^\dagger a_p}{\sum_{\bq p}\lVert c_p\rVert^2}, \qquad J_x = \frac{\sum_{\bq p}\lVert D\,(c_p - \Phi_\bq a_p)\rVert^2}{\sum_{\bq p}\lVert D\,c_p\rVert^2} \tag{6.18}
$$

**The gradient without a point-by-point matrix.** Hold $a_p$ and $z_p$ fixed and define, with $w_v = 1/\big(2\sum\lVert c_p\rVert^2\big)$ and $w_x = 1/\big(2\sum\lVert D c_p\rVert^2\big)$:

$$
\begin{aligned}
S = -\sum_{\bq p}\Big\{\,& w_v\big[\,2\,\mathrm{Re}\;a_p^\dagger b_p - a_p^\dagger(C_\bq+\lambda_\bq)\,a_p\big]\\
{}+{}& w_x\big[\,2\,\mathrm{Re}\;z_p^\dagger b_p - 2\,\mathrm{Re}\;z_p^\dagger(C_\bq+\lambda_\bq)\,a_p + 2\,\mathrm{Re}\;a_p^\dagger b^D_p - a_p^\dagger C^D_\bq\,a_p\big]\Big\}
\end{aligned} \tag{6.19}
$$

At the solution of Eq. (6.17) $S = J - 1$, and the gradient of $S$ with respect to the points at fixed $a_p$, $z_p$ is the gradient of $J$: the first bracket is stationary in $a_p$, and $z_p$ is the adjoint variable that carries the dependence of $a_p$ on the points in the second (derived). Every term of $S$ is a contraction of $X$ with the $N_\mu\times n_p$ fields $a$ and $z$. A quadratic form is evaluated in the space of pairs, never through $C_\bq$:

$$
u^\dagger C_\bq\,w = (\Phi_\bq u)^\dagger(\Phi_\bq w), \qquad (\Phi_\bq w)_{mn\bk} = \frac{1}{\sqrt{N_k}}\sum_\mu \rho_{mn\bk}(\br_\mu)\,w(\mu) \tag{6.20}
$$

Put differently, the derivative of $S$ with respect to $C_\bq$ is a sum of outer products of the $a_p$ and $z_p$, of rank at most $2n_p$, so it is never formed as a matrix. The owners differentiate $S$ with respect to $X$, the result is summed over the devices in rank order and contracted with $\partial X/\partial\br_\mu$, and L-BFGS runs on the host of every process on the same numbers.

| Part of one evaluation | Work | Memory |
|---|---|---|
| orbitals at the points | $512\,N_k n_b n_s N_\mu$ grid values read, or $4\,N_k n_b n_s N_\bG N_\mu$ summed | $5\cdot16\,N_k n_b n_s N_\mu$ bytes on every device: the values, three derivatives, the derivative of $S$ |
| Gram tiles | $N_k\,(K_L+K_R+N_q)\,n_s^2 N_\mu^2$ | $16\,[(N_k+2)\,n_s^2 + 2N_q]\,N_\mu^2/N_\mathrm{dev}$ bytes per device; $16\,(3n_s^2 + 2N_q)\,N_\mu^2/N_\mathrm{dev}$ when rebuilt per $\bq$ |
| factorization and solves | $N_q N_\mu^3/3$, and $O(N_q\,n_p N_\mu^2)$ | $16\,(\lceil N_q/N_\mathrm{dev}\rceil + 2)\,N_\mu^2$ bytes on a $\bq$ owner |
| right-hand sides, forms and gradient | $O\big(N_q N_k K_L K_R N_\mu (n_s + n_p)\big)$ | $3\cdot16\,N_k K_L K_R N_\mu$ bytes on a $\bq$ owner |

The work column is counted from the programs. The memory column is the estimate the stage gates on; its count of three pair-value arrays and of two matrices beside the owner's stack are each fitted to one measured peak.

### <span class="n">6.11</span> The exchange error on validation probes {: #cs-face-score }

`centroid.refine_face.exchange_sums_face` · `centroid.refine_stage.exchange_score`
{: .in-code }

The estimate of §6.7 speaks of band $m$ at $\bk$, so it needs exact bands: a sketched left band is a random combination of the whole window. Beside the sketch the step therefore carries the exact left bands within 10 eV of the gap and the exact occupied bands (56 and 130 in CrI₃), and makes the estimate for their pairs. It gives no figure for the deeper left bands.

It also uses other probes than the descent. The descent lowers the residual of its own $n_p$ probes, so at its end those probes are fitted better than a fresh probe of the same covariance would be. An estimate made with them is an in-sample error and reads low, the more so the fewer the probes (argued). The step draws 8 validation probes per $\bq$ from another random stream, which the points are never moved on, and projects them on the sketched pairs and on the exact pairs. At the result of each seed the owners solve once more with the matrix of the descent, and the fit is read on the exact pairs:

$$
a^{\mathrm v}_p = (\tilde C_\bq+\lambda_\bq)^{-1}\,\tilde\Phi_\bq^\dagger\,\tilde c^{\,\mathrm v}_p, \qquad \hat c^{\,\mathrm v}_{pP} = \frac{1}{\sqrt{N_k}}\sum_\mu \rho_P(\br_\mu)\,a^{\mathrm v}_p(\mu) \tag{6.21}
$$

$\tilde c^{\,\mathrm v}_p$ are the overlaps of validation probe $p$ with the sketched pairs, $\rho_P(\br_\mu)$ is the exact pair density of $P = (m\bk,\,n\,\bk{+}\bq)$ at the point, from the plane-wave sum of the two exact bands, and Eqs. (6.9) and (6.11) are evaluated with $\hat c^{\,\mathrm v}_{pP}$ and the validation overlaps $c^{\mathrm v}_{pP}$ of the exact pairs. The fit that is judged is the fit of the sketched normal equations at these points. It stands for the fit that the GW run will make with every band: unbiased in its matrix and right-hand sides by §6.8, not in its solution.

One estimate costs a factorization and a solve per $\bq$ (an evaluation without its gradient), the exact bands at the points, $N_k\,(n_j+N_\mathrm{occ})\,n_s N_\bG N_\mu$ with $n_j$ the judged left bands, and the sums, $8\,N_q N_k\,n_j N_\mathrm{occ}\,n_s N_\mu$. It is made once per seed. The three probe projections cost more: one FFT per left band, probe, $\bk$ and $\bq$, $(4K_L + 8K_L + 8n_j)\,N_kN_q$ in all, 67392 for CrI₃.

!!! note "Measured"
    - **In-sample.** CrI₃, an earlier version that used the probes of the descent: 0.81 to 0.88 of the reference error with 16 probes, 0.52 with 4.
    - **Fifteen cells**, exact exchange of the written set (one A100 each, count of Eq. (4.3), 5 meV asked): estimate over exact is 0.86, 1.20 and 1.46 at the minimum, median and maximum. The kernel step's estimate on the same cells: 0.80, 1.00, 1.44. One set passes 5 meV by the estimate and fails it exactly (diamond, 4.83 against 5.11); one fails by the estimate and passes exactly (CsAu, 5.50 against 4.60).
    - **CrI₃**, 2187 points, four runs over three seeds, four A100: 1.28 to 1.79 meV estimated against 1.69 to 2.80 measured, ratios 0.64 to 0.76. The measurement is the difference of the near-gap bare exchange between two exchange-only GW runs, one on these points and one on a separately refined set of 2400 points. That reference is itself a fitted set, so its own error is inside the measured figure.
    - **NiO**, 1618 points, three seeds: 2.06 to 2.17 meV estimated against 1.88 to 1.96 measured, ratios 1.07 to 1.13. The measurement is the difference of $\Sigma^x$ between one-shot GW runs on these points and on a refined set of 2112 points.

    The estimate is within 0.86 to 1.46 of the exact error on the small cells and reads low on CrI₃, by a quarter to a third against its reference. The seed test of §6.3 inherits both.

### <span class="n">6.12</span> Cost against the fit {: #cs-face-cost }

`centroid.refine_stage.refine_selection`
{: .in-code }

The comparison is with the ζ fit and $V_\bq$ of the GW run that reads the points (the timer row `zeta and V(q)` of an exchange-only run), at the same count on a node of the same kind. The series is the CrI₃ monolayer of §6.5 on one node with four A100 of 80 GB, from the 2187 points of Eq. (4.3) to eight times that:

| $N_\mu$ | Sizes | Seconds per evaluation | Evaluations | Stage (s) | Fit (s) | Peak per card (GB) |
|---|---|---|---|---|---|---|
| 2187 | 32, 32, 64 | 0.138 | 48 | 24.5 | 20.7 | 19.4 |
| 8748 | 48, 48, 96 | 1.332 | 60 | 102.6 | 90.0 | 45.5 |
| 13122 | 32, 32, 64, lowered from 48 | 1.846 | 81 | 171.0 | 161.0 | 49.5 |
| 15309 | 32, 32, 64, lowered from 48 | 3.185 | 75 | 261.2 | 213.0 | 44.3 |
| 17496 | 32, 32, 64, lowered from 64 | 4.310 | 9, capped | not completed | not run | 51.4 |

The first four descents ran to the stop rule. The last was capped at 8 iterates. The ζ part of the fit alone takes 7.0, 27.0, 41.0 and 47.0 s.

The complete stage takes 1.06 to 1.23 times the fit at the four counts where both ran. The time of one evaluation grows faster than the fit. It grows as $N_\mu^{1.45}$ from 2187 to 13122 points, at equal sizes and with the tiles kept, and as $N_\mu^{1.65}$ to 17496, where the tiles are rebuilt per $\bq$. The fit grows as $N_\mu^{1.15}$ to 13122 points and $N_\mu^{1.20}$ to 15309. The stage kept pace on this series because its fixed parts weigh less as the count grows: the evaluations are about 6.6 s of the 24.5 s at 2187 points and 239 s of the 261 s at 15309. At the largest counts the stage is nine tenths evaluations, so it grows as they do.

At fixed $k$ grid and sketch, Gram assembly scales as $N_k(K_L+K_R+N_q)\,n_s^2 N_\mu^2$. A dense Cholesky costs about $4N_\mu^3/3$ real operations for a complex matrix and $N_\mu^3/3$ for a real one. Refinement repeats these costs as the points move. The sketch, solve route and number of iterations can all change with size, so doubling $N_\mu$ need not multiply the wall time by eight.

The series adds points to one cell, at fixed bands, plane waves and $\bk$ grid. It is not the scaling with the size of the system, which has not been measured, and no count above 17496 has been run.

!!! note "Measured"
    NiO at 1618 points, three seeds on four A100: 52 to 60 evaluations of 0.057 s and a stage of 6.7 to 7.3 s, against 3.8 to 4.2 s for the fit. Si at 240 points: 47 evaluations of 0.005 s, a stage of 1.7 s. On CrI₃ at 2187 points the whole selector run takes 70.2 s against 171.8 s with the kernel step. Its weight stage is the longer for forming the combinations: 18.9 to 25.9 s, of which 7.7 to 8.9 s of mixing, against 14.0 s on the kernel step. The probe projections are 9.9 to 12.5 s of every stage in the table.

### <span class="n">6.13</span> Limits {: #cs-face-limits }

**Symmetry.** The full-grid sums can use one representative per time-reversed pair with its multiplicity when the orbitals and sketch permit. The point set still respects the crystal orbits. A general random band sketch does not preserve every space-group operation.

**Device memory.** Leave `--refine-face-route auto` to use whole matrices on their $q$ owners when the tiles, factors and working copies fit. Larger matrices use a distributed mesh solve. The solver checks for invalid objective values (`GATE refine_face_value`).

**The estimate.** It covers the left bands within 10 eV of the gap only, and it reads low on CrI₃ (§6.11).

**The draw.** The combinations depend on `--seed` and on the sizes. Two runs whose sizes differ agree to sketch noise, not row for row.

### <span class="n">6.14</span> Stopping at the tolerance {: #cs-face-stop }

`centroid.refine_descent.refine_points`
{: .in-code }

`--refine-stop-at F` is an option, off by default. It ends the descent of a seed at the first checked iterate whose estimated near-gap error is at or below $F$ times the tolerance, instead of descending until $J$ stalls, and the log then reads `stopped by: tolerance`. The kernel step reads the estimate at every accepted iterate, where it is free. On the face step one estimate costs a solve and the exact bands (§6.11), so it is read at every fifth accepted iterate.

!!! note "Measured"
    Kernel step, the fifteen cells of §6.8 at their counts, 5 meV asked, one A100 each, exact exchange of the written sets. With $F = 0.8$ the descents take 1015 evaluations instead of 1707, and the near-gap error has median 3.61 meV instead of 2.27, with the same maximum (hBN, 5.95) and no further cell above 5. With $F = 1.0$: 945 evaluations, median 4.13, and a second cell above 5 (Na₂O, 5.44). On the eight cells whose default runs were repeated in the same job, the refinement took 83.0 s with $F = 0.8$ against 97.0 s. The option trades the margin under the tolerance for evaluations; on cells of this size it saves little time.

### <span class="n">6.15</span> Choosing the face optimizer {: #cs-face-curvature }

The face step uses balanced L-BFGS by default. To require a final near-gap exchange estimate below 1 meV, add

```bash
--refine coulomb --require-probe-rms 1
```

**Balanced L-BFGS.** NumPy chooses trial steps and JAX evaluates the same $J$ and gradient on the device mesh. In the full-$q$ phase, the displacement $s_{ti}$ and gradient change $y_{ti}$ of orbit $i$ at accepted step $t$ give a relative inverse scale

$$
p_i=\sqrt{\frac{\sum_t\rho_t\lVert s_{ti}\rVert^2}
                 {\sum_t\rho_t\lVert y_{ti}\rVert^2}},
\qquad \rho_t=(s_t^\mathsf{T}y_t)^{-1}.
$$

The optimizer checks this estimate on alternating steps, damps it and keeps scalar scaling when the history is uninformative. It needs no extra solve. On a supported four-device layout, each rank solves one nonzero $q$ and one of four independent $\Gamma$ probes. A real $\Gamma$ factor serves both parts of the complex right-hand side. A failed reality check restores the ordinary complex solve.

**Final check.** `--require-probe-rms` tests the unrounded held-out estimate (§6.11) strictly. The check requires occupied right bands and near-gap left bands. Automatic starts can retry eligible seeds. Use `--starts 1` for one attempt. Failure preserves any previous table, so check the exit status. The bound does not set the point count or certify the final GW error. Reusing probes to select a seed can bias the estimate.

The weighted random initializer uses a separate random stream per grid shard. For reproducible starts, keep both the seed and the device count fixed.

For experiments, `block` estimates a local $3\times3$ inverse metric once and `subspace` adds a solve for directional residual derivatives. Both need additional memory and either $q$ owners or mesh Cholesky.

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
| $L$, $B$, $S$ | in §4.2: window widths per Kramers pair, and $S = (L^{1/3}+B^{1/3})^3$; in §4.3: the tops of the left and right windows in spinor bands (a scalar file counts each band twice) |
| $N_\mathrm{occ}$, $N_\mathrm{at}$ | occupied bands, in spinor bands; atoms in the cell |
| $N_\mathrm{floor}(J)$ | count at which the floor $F_v$ equals $J$; Eq. (4.2) estimates it |
| $\rho_X(\br)$, $k_X(\br)$ | in §4.3: density of the bands below the top of window $X \in \{L,B\}$, $\bk$ average and spinor trace, with $\int\rho_X = X$; local Fermi radius $(3\pi^2\rho_X)^{1/3}$ |
| $n(\br,k)$, $v$, $\lambda$ | in §4.3: overlap volume of the two Fermi balls at separation $k$ (in §2.2 $n(\br)$ is the point density); the kernel $4\pi/k^2$; level that the residual sets |
| $\kappa$, $\Omega_\mathrm{mat}$, $L_\mathrm{mat}$, $B_\mathrm{mat}$ | tail length of the skin; volume where $\rho_L > 10^{-3}$ bohr$^{-3}$; bands of the left and right windows inside it |
| $s'$, $b$, $J_*$, $N_\mathrm{sc}$ | by-hand form of §4.3: $L^{1/3}+B_\mathrm{mat}^{1/3}$ with the semicore term; skin per unit of $\ln(1/J_v)$; fitted reference residual, $1.86\times10^{-4}$; semicore electrons, those of shells below each atom's outermost $s$ shell that the pseudopotentials treat as valence |
| $J_0$, $p$ | constants of the tolerance map, Eq. (4.3) |
| $\phi_\bq(\br)$, $\Phi_\bq$ | feature vector of the pair densities at $\br$, entries $N_k^{-1/2}\rho_{mn\bk}(\br)$ with $\rho_{mn\bk} = \psi^\dagger_{m\bk}\psi_{n\bk+\bq}$; the matrix of its columns at the points |
| $C_\bq$, $\Pi_\bq$ | Gram of the fit, $\Phi_\bq^\dagger\Phi_\bq$; projector $\Phi_\bq C_\bq^{-1}\Phi_\bq^\dagger$ in the space of pairs |
| $\mathcal V_\bq$, $v(\bq+\bG)$, $\lambda_i$ | Coulomb tensor of the pairs; Coulomb kernel of the GW run; eigenvalues of $\mathcal V_\bq$ in descending order |
| $J_v$, $J_x$, $J$, $F_v$ | uncovered Coulomb fraction over all pairs; over the pairs with an occupied right band; in §6 their equal mix (`J` in the log), in §4.3 a value of the residual $J_v$, in §2.1 the Lloyd objective; the floor of $J_v$ at $N_\mu$ points |
| $K_\bq(\br,\br')$, $P^X_\bk(\br,\br')$, $\mathrm{tr}_\sigma$ | pair-density kernel at transfer $\bq$, with $K = K_{\bq=0}$; projector on the bands of window $X \in \{L,R\}$; trace over the spinor index |
| $\eta_p$, $\xi_p$, $n_p$, $c_p$ | probe; its coefficients; probes per $\bq$ of the descent (`--refine-probes`: 16 on the kernel step, 4 on the face step); overlaps of the probe with every pair density |
| $\mathcal G$, $\mathcal G_o$, $\br_o^0$, $\mathbf u_o$ | atomic space group; site-symmetry group, selected position and displacement of the representative of orbit $o$ |
| $N_k$ | number of k-points of the full grid |
| $K$; $K_L$, $K_O$, $K_V$; $K_R$, $n_b$ | in §6.8 to §6.13: sketch size of Eq. (6.14); combinations kept for the left, occupied and empty blocks; $K_O+K_V$ and the sketched bands $K_L+K_R$ |
| $Q$, $\varphi_{s\bk}$ | random $n\times K$ matrix with orthonormal columns that mixes a block of $n$ bands; its combinations, Eq. (6.12) |
| $\tilde C_\bq$, $\tilde\Phi_\bq$, $\tilde c_p$ | Gram, feature matrix and probe overlaps of the sketched pairs |
| $X_{\bk b}(\mu)$ | sketched orbital $b$ at $\bk$ and point $\br_\mu$, a spinor |
| $b_p$, $a_p$, $z_p$ | right-hand side $\Phi_\bq^\dagger c_p$; fit coefficients; adjoint variable of Eq. (6.17) |
| $D$, $b^D_p$, $C^D_\bq$ | projector on the pairs with an occupied right band; $\Phi_\bq^\dagger D c_p$; $\Phi_\bq^\dagger D\Phi_\bq$ |
| $\lambda_\bq$, $S$, $w_v$, $w_x$ | ridge $10^{-9}\,\mathrm{tr}\,C_\bq/N_\mu$; surrogate of Eq. (6.19); its two weights |
| $c^{\mathrm v}_p$, $a^{\mathrm v}_p$, $n_j$ | overlaps and fit coefficients of a validation probe; left bands the estimate is made for, those within 10 eV of the gap |
| $N_q$, $N_\bG$, $n_s$ | $\bq$ points evaluated; plane waves of a $\bk$; spinor components |
| $N_\mathrm{dev}$, $p_x$, $p_y$ | devices of the mesh, $p_x p_y$ |
| $\varepsilon$ | in §6.9: relative error of the orbitals at the points (in §4.3 $\epsilon$ is the tolerance) |

## References

1. K. Dong, W. Hu, and L. Lin, J. Chem. Theory Comput. 14, 1311 (2018).
2. A. Gersho, IEEE Trans. Inf. Theory 25, 373 (1979).
3. H. Harbrecht, M. Peters, and R. Schneider, Appl. Numer. Math. 62, 428 (2012).
4. J. Lu and L. Ying, J. Comput. Phys. 302, 329 (2015).
5. J. L. Whitten, J. Chem. Phys. 58, 4496 (1973).
6. C. Eckart and G. Young, Psychometrika 1, 211 (1936).
7. H. Weyl, Math. Ann. 71, 441 (1912).
8. L. H. Thomas, Proc. Cambridge Philos. Soc. 23, 542 (1927); E. Fermi, Rend. Accad. Naz. Lincei 6, 602 (1927).
9. A. H. Barnett, J. Magland, and L. af Klinteberg, SIAM J. Sci. Comput. 41, C479 (2019).

