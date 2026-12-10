# Centroid selection

`centroid.kmeans_cli` How LORRAX selects $N_\mu$ ISDF points: density count rule, orbit-closed k-means, off-grid Coulomb refinement (default), and sketched QRCP pruning for unrefined/current runs.
{: .page-summary }

<div class="section-cards"></div>

## <span class="n">1</span> What is optimized {: #cs-objective }

Because $W_\bq$ and $\Sigma$ are $N_\mu \times N_\mu$ matrices with $N_\mu^3$ operations, minimizing $N_\mu$ at fixed accuracy drives GW/BSE cost. Under the default `--refine auto` and `n_centroids = auto`, LORRAX starts from occupied-density k-means and moves whole symmetry orbits off the FFT grid to minimize the Coulomb energy of the pair-density fit error across $\bq$ (§6). When refinement is disabled or ineligible (`--refine none`, `--density-mode current`), it runs the FFT-grid pool-and-prune pipeline of Fig. K1 (§2–3) on the $\bq = 0$ pair-density Gram.
{: .intro }

<figure class="flowchart" markdown>
[![ISDF centroid selection](../assets/figures/k1.png)](../assets/figures/k1.png)
<figcaption><strong>Fig. K1.</strong> Unrefined pool pipeline: band-window weight $w(\br)$ (1), orbit-closed Lloyd k-means (2), Khatri–Rao Gaussian sketch (3), blocked QRCP in whole orbits (4), and the $\zeta$ fit. Default `--refine auto` replaces stages 1–4 with occupied-density k-means and off-grid Coulomb refinement (§6).</figcaption>
</figure>

### <span class="n">1.1</span> The pair-density Gram {: #cs-gram }

`isdf.core.c_q_from_psi_sm`
{: .in-code }

With full-zone weights $w_\bk$ ($\sum_\bk w_\bk = 1$), pairs $m \in L, n \in R$ define the $\bq = 0$ positive Gram:

$$
K(\br,\br') = \sum_\bk w_\bk \sum_{m\in L,\,n\in R} \psi_{m\bk}(\br)\psi^*_{n\bk}(\br)\;\overline{\psi_{m\bk}(\br')\psi^*_{n\bk}(\br')}. \tag{1.1}
$$

Restricted to $\{\br_\mu\}$, $K(\br_\mu,\br_\nu) = C_{\bq=0}$ of the [$\zeta$ fit](isdf.md). For spinors, each pair density traces over spin components ($\psi^\dagger_{n\bk}(\br)\psi_{m\bk}(\br)$); all bands in $L, R$ have unit weight.

### <span class="n">1.2</span> The importance weight {: #cs-weight }

`centroid.sampling_metric.build_feature_metric_diagonal`
{: .in-code }

The space-group-symmetrized k-means weight is a power of the Gram diagonal ($P = 5/6$, §2.2):

$$
s(\br) = K(\br,\br) = \sum_\bk w_\bk\,\rho^L_\bk(\br)\,\rho^R_\bk(\br), \qquad \rho^A_\bk(\br) = \sum_{n\in A}|\psi_{n\bk}(\br)|^2, \qquad w(\br) = s(\br)^{P}. \tag{1.2}
$$

For spinors ($n_s = 2$), $s(\br) = \sum_\bk w_\bk\,\mathrm{Tr}_\sigma[\boldsymbol\rho^L_\bk(\br)\,\boldsymbol\rho^R_\bk(\br)]$ with $\boldsymbol\rho^A_{\bk,ab}(\br) = \sum_{n\in A}\psi_{n\bk a}(\br)\psi^*_{n\bk b}(\br)$. Summing per $\bk$ puts weight only where both states overlap, so including $\Sigma$ conduction states in $L$ prevents slab vacuum from collapsing to zero weight.

### <span class="n">1.3</span> Band windows {: #cs-windows }

`centroid.production_output.prune_band_ranges`
{: .in-code }

With `-i lorrax.toml`, $L = [0, N_v + N_c^\Sigma)$ (occupied plus `ncond` / `number_bands_protected`) and $R = [0, N_b)$ (all WFN bands); without `-i`, $L$ widens to $R$. Selecting on a narrower $R$ than GW sums over breaks $\Sigma^c$ by eV ([ISDF §4.4](isdf.md#isdf-selection-window)). Windows dropping occupied bands or pruning windows with top band $> 0.5\,N_\bG^{\max} n_s$ stop with an error.

## <span class="n">2</span> Weighted k-means {: #cs-kmeans }

Periodic Lloyd clustering [1] controls spatial coverage; §3 (pruning) or §6 (Coulomb refinement) optimizes pair-density independence.
{: .intro }

### <span class="n">2.1</span> The Lloyd objective {: #cs-lloyd }

`centroid.kmeans_isdf.weighted_kmeans_jax`
{: .in-code }

In fractional coordinates with metric $\mathsf G = AA^{\mathsf T}$ (lattice vectors as rows of $A$), Lloyd minimizes:

$$
J_{\mathrm{Lloyd}}(\{\br_a\}) = \sum_{\br} w(\br)\,\min_a \min_{\mathbf n\in\mathbb Z^3}\,(\br-\br_a+\mathbf n)^{\mathsf T}\,\mathsf G\,(\br-\br_a+\mathbf n). \tag{2.1}
$$

Updates average unwrapped Voronoi displacements. Seeding uses distributed k-means++ (density-weighted random for $N_\mu > 0.10 N_r$), stopping at $<5\times10^{-3}$ Å max shift or 200 steps.

### <span class="n">2.2</span> Point density {: #cs-density }

In 3D, high-resolution weighted quantization gives asymptotic density [2]:

$$
n(\br) \propto w(\br)^{3/5} = s(\br)^{3P/5}, \tag{2.2}
$$

matching the feature norm $s^{1/2}$ at $P = 5/6$ (`--weight-power`). Pruning and refinement always keep unit band weights.

### <span class="n">2.3</span> Snapping and orbit closure {: #cs-snap }

`centroid.kmeans_cli._snap_and_unfold`
{: .in-code }

Under `--start density` (default with refinement), Lloyd places $N_\mu$ points on the occupied charge density with no pruning; under `--start pool`, it places $M = \lceil 3 N_\mu \rceil$ candidates (`--oversample = 3`). When $n_{\mathrm{sym}} > 1$, Lloyd optimizes $\lceil M/n_{\mathrm{sym}} \rceil$ orbit representatives, snaps them to the FFT grid, and unfolds them. Any duplicates created by snapping are moved to the **highest-weight unoccupied FFT-grid points** (or complete spatial orbits, flat grid index breaking ties)—not nearby points.

## <span class="n">3</span> Sketched QRCP pruning {: #cs-prune }

Pool starts prune $M$ candidates to $N_\mu$ via orbit-blocked QRCP on a Gaussian sketch whose expected Gram is Eq. (1.1).
{: .intro }

### <span class="n">3.1</span> The candidate sketch {: #cs-sketch }

`centroid.sketch_select.build_sketch_q0_via_loadwfns`
{: .in-code }

Without forming $Z$ or $K = Z^\dagger Z$, LORRAX builds the $r' \times M$ Khatri–Rao Gaussian sketch $Y = \Omega Z$ [4] with $r' = N_\mu + \max(64, \lceil 0.1 N_\mu \rceil)$ rows (`--sketch-rows`):

$$
Y_j(\br_a) = \frac{1}{\sqrt{r'}}\sum_\bk \sqrt{w_\bk}\sum_s\Big(\sum_{m\in L} g^L_{j\bk m}\,\psi^*_{m\bk s}(\br_a)\Big)\Big(\sum_{n\in R} g^R_{j\bk n}\,\psi_{n\bk s}(\br_a)\Big), \qquad g \sim \mathcal{CN}(0,1), \qquad \mathbb E\,[Y^\dagger Y] = K. \tag{3.1}
$$

On orbit-closed pools with symmetry-reduced WFNs, star-wedge sketching (`sketch_from_parent_faces`) runs band-factor GEMMs on IBZ star parents only and expands over stars via candidate permutations, time-reversal conjugation, and QPSK ($\{+1,-1,+i,-i\}$) mixing—giving an $N_k / N_{k,\mathrm{ir}}$ speedup with exact $\mathbb E[Y^\dagger Y] = K$.

### <span class="n">3.2</span> Blocked pivots {: #cs-pivots }

`centroid.sketch_select.sketch_block_select`
{: .in-code }

After $t$ orthonormal directions $Q$, the debiased residual estimates the true Schur complement $d(\br_a)$:

$$
\hat d(\br_a) = \frac{r'}{r'-t}\,\big\|(1-QQ^\dagger)\,Y(\br_a)\big\|^2 \;\approx\; d(\br_a) = K(\br_a,\br_a) - \sum_{\mu\nu} K(\br_a,\br_\mu)\,[K^{-1}]_{\mu\nu}\,K(\br_\nu,\br_a). \tag{3.2}
$$

Blocks gather columns $C$ of the top $b$ orbits (`--sketch-block`; auto cap **$m_b \le 4096$** candidate columns, lowered to fit one 1 GiB tile), form $H = C^\dagger C$, select orbits above $\gamma = 0.7$ (`--sketch-gamma`) of the leading score, pivot by pivoted Cholesky [3] on $H$, orthonormalize via CholQR2, and deflate $Y \leftarrow Y - QQ^\dagger Y$ once. Directions below $\sqrt{\epsilon_{\mathrm{mach}}}\max_a\|Y(\br_a)\|^2$ stay in their orbit without adding rank.

### <span class="n">3.3</span> Whole orbits {: #cs-orbits }

Symmetric pruning scores orbits by mean residual $\langle\hat d\rangle_O$, selects an orbit only if all members fit the budget, and deflates $Y$ by all members, keeping $N_\mathrm{written} \le N_\mu$ orbit-closed. Pool pruning maximizes $\bq = 0$ residuals on fixed candidates only; §6 optimizes the Coulomb fit across all $\bq$.

## <span class="n">4</span> Rank and the target count {: #cs-rank }

`kmeans.out` reports certified pool rank, safe unrefined budget $4S$, and the phase-space count rule for a target $\Sigma^x$ error.
{: .intro }

### <span class="n">4.1</span> Pool rank {: #cs-pool-rank }

`pool rank=` counts pivots above the floor in Eq. (3.2). `stop: pool spent` means no unpicked candidate exceeded the floor; `stop: point budget` means the budget ended first (warning if below the count rule, note otherwise; never an error).

### <span class="n">4.2</span> Choosing $N_\mu$ {: #cs-target }

`centroid.production_output.centroid_budget`
{: .in-code }

For unrefined points at 5 meV RMS $\Sigma^x$ ($L, B$ in Kramers pairs on spinors), the conservative upper bound is:

$$
N_\mu \approx 4S, \qquad S = \big(L^{1/3} + B^{1/3}\big)^3. \tag{4.1}
$$

Eq. (4.1) over-spends by up to ~2.8× ([ISDF §4](isdf.md#isdf-accuracy)); §4.3 predicts the needed count directly.

### <span class="n">4.3</span> Where the count comes from {: #cs-count }

`centroid.count_rule.phase_space_floor`
{: .in-code }

Free-electron pair densities below Fermi momenta $k_L, k_B$ lie in a ball of radius $k_L + k_B$ holding $\tfrac12(L^{1/3}+B^{1/3})^3$ states; Bloch analyticity (strip width $A$ set by interatomic spacing, Fourier decay $e^{-A|\bG|}$) adds a logarithmic skin $\propto \ln(1/J_v)$. LORRAX computes the subspace floor $N_\mathrm{floor}(J_v)$ from FFT-grid window densities $\rho_L, \rho_R$ (spinor bands) via local Thomas–Fermi balls $k_X(\br)=(3\pi^2\rho_X)^{1/3}$ and Weyl counting [7, 8], independent of the $\bk$-grid:

$$
N_\mathrm{floor}(J_v) = \int d^3r \int \frac{d^3k}{(2\pi)^3}\;\theta\!\left[\frac{4\pi}{k^2}\,n(\br,k) - \lambda\right], \qquad \int_{v n < \lambda} v\,n = J_v \int v\,n, \tag{4.2}
$$

where $n(\br,k)$ is the overlap volume of the two local Fermi balls and $v = 4\pi/k^2$ (vacuum gives zero since $n$ vanishes with $\rho_L$). Beyond $k_L + k_B$, $n$ continues smoothly as $e^{-k/\kappa}$ matched at $k_L + k_B - 2\kappa$, with $\kappa = (3\pi^2/\Omega_\mathrm{mat})^{1/3}[0.1425 N_\mathrm{at}^{1/3} + 0.0157(L_\mathrm{mat}^{1/3}+B_\mathrm{mat}^{1/3})]$ inside material volume $\Omega_\mathrm{mat}$ ($\rho_L > 10^{-3}\ \text{bohr}^{-3}$).

Automatic sizing (`n_centroids = auto`) maps tolerance $\epsilon \in [1, 10]$ meV to $J_v$ and multiplies by point-to-subspace overhead ($1.45\times$) and buffer ($1.10\times$):

$$
N_\mu^{\mathrm{refined}} = 1.10 \times 1.45 \times N_\mathrm{floor}(J_v), \qquad
N_\mu^{\mathrm{unrefined}} = 1.65\,N_\mu^{\mathrm{refined}}, \qquad
J_v = \min\!\left(10^{-3},\; 1.16\times10^{-6}\Big(\frac{\epsilon}{5\ \mathrm{meV}}\Big)^{1.73}\Big(\frac{B}{N_\mathrm{occ}}\Big)^{1.34}\right). \tag{4.3}
$$

The closed-form `by hand` check (verbose `kmeans.out`) uses $\tfrac12[s' + b\ln(J_*/J_v)]^3$ with $s'^3=[(L-N_\mathrm{sc})^{1/3}+(B_\mathrm{mat}-N_\mathrm{sc})^{1/3}]^3 + 6N_\mathrm{sc}$, $b = 0.1425 N_\mathrm{at}^{1/3} + 0.0157(L^{1/3}+B_\mathrm{mat}^{1/3})$, $J_* = 1.855\times10^{-4}$. For **interior downfold/BSE windows** $[l_0,l_1)\times[r_0,r_1)$ (`count_rule_for_windows`), widths $L = l_1 - l_0$ and $B = r_1 - r_0$ (in spinor bands, $2\times$ on scalar WFNs) are used with $N_\mathrm{occ}=\min(N_{\mathrm{occ,full}}, L)$ and semicore bands below $\min(l_0,r_0)$ subtracted from $N_\mathrm{sc}$.

!!! note "Calibration and limits"
    Eq. (4.2) reproduces exact $\mathcal V_\bq$ floors across 16 spectra to 7.4–7.6% RMS (vacuum-independent: doubling $\mathrm{MoS}_2$ vacuum shifts it 1–5% vs 24–29% for band counts). Refinement cuts $N_\mu$ by 32–56% vs unrefined pools; on 15 cells at 5 meV asked, `auto` hits 1.0–6.0 meV RMS near-gap $\Sigma^x$ (14/15 $\le 5$ meV; $\mathrm{CrI}_3$ monolayer: 2187 pts, 2.3 meV). Deep kept shells ($n \ge 4$, 10–100 eV below the gap) converge later ($<9$ meV at $1.15\times$ except Hf 4f at 16 meV), and large-band-sum GW QP energies can need $1.4$–$1.8\times$ when tangential $W$ pole count scales with $N_\mu$.

## <span class="n">5</span> Symmetry closure {: #cs-symmetry }

Closing points under the atomic space group keeps degeneracies exact and enables irreducible $\bk/\bq$ reductions.
{: .intro }

### <span class="n">5.1</span> The atomic space group {: #cs-atomic-group }

`symmetry_maps.recover_atomic_space_group`
{: .in-code }

Recovers all spatial Seitz operations $\{R|\boldsymbol\tau\}$ preserving lattice and species (ignoring magnetism and time reversal, so magnetic WFN subgroups stay closed automatically). Unconstrained selection cuts unrefined counts ~2× but splits NiO multiplets by 2–98 meV; symmetric refinement (§6) buys back that ~2× cost with exact degeneracies.

### <span class="n">5.2</span> What the GW run checks {: #cs-closure-check }

GW checks closure against the WFN's space group ([Symmetry](symmetry.md)). An unclosed set logs a warning, runs full-zone $\bk/\bq$ ($4.15\times$ larger tensor file on Si), and spreads $\Sigma$ across a $\bk$-star (16.9 vs 0.7 meV on Si).

### <span class="n">5.3</span> Current-density points {: #cs-current }

`--density-mode current` uses the stacked Dirac-current norm $\sum_{i=1}^3|\Psi^\dagger_{m\bk}\alpha^i\Psi_{n\bk}|^2/\alpha_{\mathrm{FS}}^2$ and sketches each $Z_i$ independently ($\mathbb E[Y^\dagger Y] = \sum_i Z_i^\dagger Z_i$), writing `centroids_frac_<N>_current.txt`. 4c bispinor GW requires orbit closure; refinement does not apply.

## <span class="n">6</span> Coulomb-weighted refinement {: #cs-refine }

Under default `--refine auto`, LORRAX starts from occupied-density k-means and moves whole orbits off the FFT grid to minimize the Coulomb energy of pair-density fit errors across $\bq$ [9, 10].
{: .intro }

### <span class="n">6.1</span> The objective {: #cs-refine-objective }

`centroid.refine_objective.value_and_grad`
{: .in-code }

Stacking $\phi_\bq(\br)$ with entries $N_k^{-1/2}\psi^\dagger_{m\bk}(\br)\psi_{n\bk+\bq}(\br)$ ($m\in L, n\in R$) and columns $\Phi_\bq$ at $\{\br_\mu\}$, the ridge-regularized ($\lambda_\bq = 10^{-9}\,\mathrm{tr}(C_\bq)/N_\mu$) ISDF projector is:

$$
\zeta_\bq(\br) = (C_\bq + \lambda_\bq I)^{-1}\,\Phi_\bq^\dagger\,\phi_\bq(\br), \qquad \Pi_\bq = \Phi_\bq\,(C_\bq + \lambda_\bq I)^{-1}\,\Phi_\bq^\dagger. \tag{6.1}
$$

Because $(1-\Pi_\bq)\mathcal V_\bq(1-\Pi_\bq) \succeq 0$ for $\mathcal V_\bq = \sum_\bG v(\bq+\bG)\phi_\bq(\bG)\phi_\bq(\bG)^\dagger$, the uncovered trace fraction (Whitten's Coulomb self-energy metric [5]) is basis-invariant and bounds every off-diagonal error integral $\langle\delta\rho_P|v_\bq|\delta\rho_{P'}\rangle$:

$$
J_v = \frac{\sum_\bq \mathrm{tr}\big[(1-\Pi_\bq)\,\mathcal V_\bq\big]}{\sum_\bq \mathrm{tr}\,\mathcal V_\bq} = \frac{\sum_{\bq,P}\langle\delta\rho_P|v_\bq|\delta\rho_P\rangle}{\sum_{\bq,P}\langle\rho_P|v_\bq|\rho_P\rangle}, \qquad J = \tfrac12\,(J_v + J_x), \tag{6.2}
$$

where $J_x$ restricts the pair sum $P$ to occupied right bands (exchange pairs) using the same full-window fit $\Pi_\bq$.

### <span class="n">6.2</span> Kernel, probes, and evaluation {: #cs-refine-kernel }

`centroid.refine_stage.coulomb_table` · `centroid.refine_probes.draw_probes`
{: .in-code }

Band projectors $P^X_\bk(\br,\br') = \sum_{n\in X}\psi_{n\bk}(\br)\psi^\dagger_{n\bk}(\br')$ factor $C_\bq$ without enumerating pairs:

$$
K_\bq(\br,\br') = \frac{1}{N_k}\sum_\bk \mathrm{tr}_\sigma\big[P^L_\bk(\br,\br')\,P^R_{\bk+\bq}(\br',\br)\big], \qquad C_\bq = K_\bq(\br_\mu,\br_\nu). \tag{6.3}
$$

With $v(\bq+\bG)$ from `lorrax.toml` (3D bare or 2D slab-truncated), $n_p$ stochastic probes per $\bq$ normalized so $\sum_{p=1}^{n_p}|\xi_p(\bG)|^2 = 1$ (covariance $v_\bq$) estimate the trace from one-time FFT couplings $c_p[P] = N_k^{-1/2}\langle\eta_p|\rho_P\rangle$:

$$
\eta_p(\br) = \sum_\bG \sqrt{v(\bq+\bG)}\,\xi_p(\bG)\,e^{i(\bq+\bG)\cdot\br}, \qquad
\mathrm{tr}\big[(1-\Pi_\bq)\,\mathcal V_\bq\big] \approx \sum_{p=1}^{n_p}\Big(\|c_p\|^2 - b_p^\dagger (C_\bq + \lambda_\bq I)^{-1} b_p\Big), \tag{6.4}
$$

with $b_p = \Phi_\bq^\dagger c_p$. Default `--refine-probes` is adaptive: `16` when `ngkmax <= 16384`, else $\max(8, \min(16, \lceil 64/N_q \rceil))$ (1 deterministic probe on largest $v_\bq(\bG)$ + $n_p-1$ random unit-modulus phases scaled by $1/\sqrt{n_p-1}$; `4` descent + `8` validation on `--refine-step face`).

Each step runs six stages: (1) evaluate $\psi(\br_\mu)$ via ES-NUFFT/plane waves, (2) build $A^L_\bk, A^R_\bk$, (3) correlate via `kconv` (or direct $\bk$-sum when streaming) into $C_\bq$, (4) form $b_p$, (5) Cholesky-solve $(C_\bq + \lambda_\bq I)a_p = b_p$, and (6) accumulate analytic adjoints. Large runs automatically apply symmetry-preserving $\bk$-grid downsampling (divisors $4,3,5,6,7,8$) and a 256-vector orthonormalized real virtual-band sketch above $\max(L, N_\mathrm{occ})$ when $n_\mathrm{vir} > 256$ (keeping left and occupied bands exact).

### <span class="n">6.3</span> Moving whole orbits {: #cs-refine-orbits }

`centroid.kmeans_cli.select_points` · `centroid.refine_descent.refine_points_device`
{: .in-code }

Variables are orbit-representative displacements $\mathbf u_o$ inside each site-symmetry subspace $\mathcal G_o$:

$$
\{\br_\mu\} = \big\{R\,\br_o + \boldsymbol\tau : \{R|\boldsymbol\tau\} \in \mathcal G\big\}, \qquad \br_o = \br_o^0 + \mathbf u_o, \qquad R\,\mathbf u_o = \mathbf u_o \ \text{for}\ \{R|\boldsymbol\tau\} \in \mathcal G_o. \tag{6.5}
$$

Each step snaps representatives onto an invariant fine lattice (`symmetry_maps.fine_lattice`: $483840^3$ when divisible by the FFT box, else nearest `lcm(fft_grid)` multiple / scaled box $<2^{21}$) and regenerates images in exact integers. GPU-resident two-loop L-BFGS (`memory = 20`) runs inside one `shard_map` `lax.while_loop` (zero per-step host syncs) with $\log J$ scaling, $1/\sqrt{|O|}$ orbit-multiplicity preconditioning, and cubic weak-Wolfe line search, stopping when $J$ drops $<3\%$ over 5 steps (cap 200). Because seeds vary $1.1$–$13\times$ in near-gap exchange error at equal $J$, Stage 2 places start 1 only and Stage 3 lazily refines seeds until probe `x_near <= --tolerance` (max 10 for $<12$ orbits, else 3; 1.8 average) and writes the lowest `x_near`.

### <span class="n">6.4</span> The floor {: #cs-refine-floor }

By Eckart–Young [6], tail eigenvalues $\lambda_i(\mathcal V_\bq)$ lower-bound any rank-$N_\mu$ projector:

$$
J_v \;\ge\; F_v(N_\mu) = \frac{\sum_\bq \sum_{i>N_\mu}\lambda_i(\mathcal V_\bq)}{\sum_\bq \mathrm{tr}\,\mathcal V_\bq}. \tag{6.6}
$$

### <span class="n">6.5</span> Cost and scaling {: #cs-refine-cost }

Refinement takes 1/6–1/3 of one-shot GW (NiO 2112 pts: 12–22 s vs 128–218 s GW on 4 A100s; $\mathrm{CrI}_3$ 2187 pts, 1018 bands: 155 s at 44 GB/GPU) while cutting $N_\mu^3$ GW stages by $\ge 3\times$. Key HBM controls: IBZ $\bk$-reduction + bucketed $N_\mu$ padding (exact $\le 64$, step 64 to 2560, step 128 above) to reuse one compiled program; automatic $\bk$-streaming (`stream_k="auto"`) leaving $N_{q,\mathrm{loc}} N_\mu^2$ Gram memory; $\bk$-sharded $\psi$ above 15% HBM; 12 GB/GPU probe FFT blocking; and experimental `--refine-step face` (2D-mesh-sharded $G_\bq[\mu_X,\nu_Y]$ on a `K,K,2K` band sketch, exact-band 8-probe validation) for huge supercells.

### <span class="n">6.6</span> The refined file {: #cs-refine-file }

`centroid.refine_stage.refine_selection` · `file_io.centroids.write_centroid_file`
{: .in-code }

Refined files write `# refine: ...`, `# centroid lattice: M1 M2 M3`, and exact rational rows `n1/M1 n2/M2 n3/M3`. Downstream drivers evaluate $\psi_{n\bk}(\br_\mu)$ directly from plane waves across **scalar and 2c spinor GW, BSE (incl. `kgrid_fine`, `bsemat_export`, `exciton_bands`), downfold, static-$W$ rebuild, `htransform`, and BGW exports**. Only **4c bispinor GW** and **TD-aGW** require FFT-box points (`--refine auto` skips 4c decks); full eligibility/runtime error rules are listed on [centroids](../utilities/centroids.md#refusals).

### <span class="n">6.7</span> The exchange error of a band {: #cs-refine-score }

`centroid.refine_objective.band_caps` · `centroid.refine_stage.exchange_score`
{: .in-code }

Band exchange error depends on diagonal elements of $\Pi_\bq\mathcal V_\bq\Pi_\bq - \mathcal V_\bq$ ($Q_\bq = 1 - \Pi_\bq$, $P = (m\bk, n\,\bk{+}\bq)$):

$$
\delta\Sigma^x_{m\bk} = -\sum_\bq \sum_{n\in\mathrm{occ}}\big(\Pi_\bq\mathcal V_\bq\Pi_\bq - \mathcal V_\bq\big)_{PP}, \qquad
\Pi\mathcal V\Pi - \mathcal V = -Q\mathcal V Q - \big(\Pi\mathcal V Q + Q\mathcal V\Pi\big). \tag{6.7}
$$

While $-Q\mathcal V Q$ sums to $J_x$, the first-order cross term $\Pi\mathcal V Q + Q\mathcal V\Pi$ has zero trace (so $J$ misses it) yet dominates per band by 20–50×. Reusing the solved $a_p = (C_\bq+\lambda_\bq I)^{-1}\Phi_\bq^\dagger c_p$ to form $\hat c_p = \Phi_\bq a_p$ recovers both terms at ~1% extra cost:

$$
\big(\Pi_\bq\mathcal V_\bq\Pi_\bq - \mathcal V_\bq\big)_{PP} \approx \sum_{p=1}^{n_p}\Big(|\hat c_{pP}|^2 - |c_{pP}|^2\Big). \tag{6.8}
$$

RMS over $\bk$-orbits and bands above $\mathrm{VBM} - 10\ \mathrm{eV}$ (`exchange error`) tracks exact $\Sigma^x$ within 0.88–1.19× (10th–90th percentile across 82 sets; rank correlation 0.77–1.00 vs $-0.54$ to 0.89 for $J$).

## Notation

| Symbol | Meaning |
|---|---|
| $N_\mu$, $\br_\mu$ | Target point budget; selected interpolation points |
| $L$, $R$ ($B$) | Left/right band windows (§4.2 Kramers pairs; §4.3 spinor tops $L, B$) |
| $K_\bq$, $C_\bq$, $s(\br)$ | Pair kernel ($K = K_0$); Gram $K_\bq(\br_\mu,\br_\nu)$; diagonal $K(\br,\br)$ |
| $Y$, $r'$, $\hat d(\br_a)$ | Gaussian sketch ($r'$ rows); debiased Schur-complement residual |
| $N_\mathrm{floor}$, $\Omega_\mathrm{mat}$ | Phase-space floor; material volume ($\rho_L > 10^{-3}\ \text{bohr}^{-3}$) |
| $N_\mathrm{occ}$, $N_\mathrm{sc}$, $N_\mathrm{at}$ | Occupied and semicore spinor bands; atoms per cell |
| $\Phi_\bq$, $\Pi_\bq$, $\lambda_\bq$ | Features at $\br_\mu$; regularized projector; ridge $10^{-9}\mathrm{tr}(C_\bq)/N_\mu$ |
| $\mathcal V_\bq$, $J_v$, $J_x$, $J$, $F_v$ | Pair Coulomb tensor; full/exchange/mixed losses; Eckart–Young floor |
| $\eta_p$, $c_p$, $n_p$, $\mathcal G_o$ | Coulomb probe; overlaps; adaptive probe count; orbit site-symmetry group |

## References

1. K. Dong, W. Hu, and L. Lin, J. Chem. Theory Comput. 14, 1311 (2018).
2. A. Gersho, IEEE Trans. Inf. Theory 25, 373 (1979).
3. H. Harbrecht, M. Peters, and R. Schneider, Appl. Numer. Math. 62, 428 (2012).
4. J. Lu and L. Ying, J. Comput. Phys. 302, 329 (2015).
5. J. L. Whitten, J. Chem. Phys. 58, 4496 (1973).
6. C. Eckart and G. Young, Psychometrika 1, 211 (1936).
7. H. Weyl, Math. Ann. 71, 441 (1912).
8. L. H. Thomas, Proc. Cambridge Philos. Soc. 23, 542 (1927); E. Fermi, Rend. Accad. Naz. Lincei 6, 602 (1927).
9. I. Duchemin and X. Blase, J. Chem. Theory Comput. 17, 2383 (2021) (arXiv:2101.11966).
10. E. Cancès, G. Kemlin, and A. Levitt, SIAM J. Matrix Anal. Appl. 45 (2024) (arXiv:2206.04954).
