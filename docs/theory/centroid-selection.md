# Centroid selection: coverage, conditioning and cost

Production centroid selection (`centroid.kmeans_cli`, [Drivers](../drivers.md)) defaults to `n_centroids = auto` (Thomas–Fermi / Weyl `phase_space_floor` at 5 meV RMS near-gap $\Sigma^x$; `count_rule_for_windows` also supports interior BSE windows for `gw.downfold_cli`), `--refine auto`, and `--start auto`: occupied-density k-means plus off-grid Coulomb refinement with lazy multi-start selection minimizing probe `x_near` ([Coulomb refinement](../architecture/coulomb_refinement.md)). When refinement is off or ineligible (`--refine none`, `--density-mode current`), it falls back to oversampled periodic Lloyd clustering, FFT snapping, orbit closure, and sketched-QRCP pruning. Fit conditioning is owned by [ISDF](isdf-zeta-vq.md) and the [rank policy](../architecture/rank_truncation_policy.md); band-window accuracy rules are in [ISDF exchange accuracy](isdf-exchange-accuracy.md#selection-window). Full-grid pivoting and orbit-swap coverage below are unimplemented alternatives.

Requests exceeding $N_r$ raise an error before clustering. Under symmetric oversampling, the seed count converts to orbit representatives and caps at $N_r$ (mesh padding never enlarges the pool). Snap duplicates are replaced by `ensure_unique_centroids` / `_restore_orbit_pool` from the highest-weight unoccupied FFT points or complete spatial orbits (flat grid index breaks ties) in $O(N_r + M)$ host storage. FFT positions and weights are sharded before k-means++ (density-weighted random above $0.10 N_r$), exchanging one local winner per rank per seed while keeping centroid arrays replicated at $O(M)$.

## What is being optimized?

Over explicit windows $m \in L, n \in R$, define the pair feature and **positive feature Gram**:

\[
 f_{kmni}(r)=\sqrt{w_k}\,\psi^\dagger_{nk}(r)\Gamma_i\psi_{mk}(r),\qquad
 K(r,r')=\sum_{kmni}f_{kmni}(r)f_{kmni}(r')^*,
\]

with $\Gamma = I$ for charge and stacked Hermitian $\alpha_i$ for current (distinct from the signed transverse fit Gram and the $W$ frequency pencil). `centroid.sampling_metric` evaluates $s(r) = K(r,r)$ (divided by $\alpha_{\mathrm{FS}}^2$ for current), and Lloyd minimizes periodic minimum-image quantization error with $w(r) = s(r)^P$ ($P = 5/6$):

\[
 J_{\mathrm{Lloyd}}(R)=\sum_r w(r)\min_\mu\min_{n\in\mathbb Z^3}
 (r-r_\mu+n)^T G(r-r_\mu+n),\qquad G=AA^T.
\]

Updates average unwrapped displacements (componentwise rounding fails on skew cells). In 3D continuum limits, $P = 5/6$ gives point density $\propto w^{3/5} = s^{1/2}$, but spatial quantization does not directly minimize pair-density fit error where orbital character rotates rapidly.

## The sketched prune {#sketched-prune}

`centroid.sketch_select` prunes the snapped, orbit-closed $M$-point pool to $N$ via an $r' \times M$ Khatri–Rao Gaussian sketch $Y = \Omega Z$ ($r' = N + \max(64, \lceil 0.1 N \rceil)$):

\[
 Y_j(a)=r'^{-1/2}\sum_k\sqrt{w_k}\sum_s
 \Big(\sum_{m\in L}g^L_{jkm}\,\psi^*_{mks}(a)\Big)
 \Big(\sum_{n\in R}g^R_{jkn}\,\psi_{nks}(a)\Big),\qquad
 g\sim\mathcal{CN}(0,1),\qquad \mathbb{E}[Y^H Y] = K.
\]

RNG streams (`jax.random.fold_in`) depend only on $(k, j, \texttt{--seed})$, independent of mesh; batching comes solely from shapes (`runtime.tiles`). On orbit-closed pools with symmetry-reduced WFNs, star-wedge sketching (`candidate_star_wedge_plan`, `sketch_from_parent_faces`) runs band-factor GEMMs on IBZ parents only and expands over stars via candidate permutations, TRS conjugation, and QPSK ($\{+1,-1,+i,-i\}$) mixing ($N_k / N_{k,\mathrm{ir}}$ speedup, exact $\mathbb{E}[Y^H Y] = K$). Current mode sketches $\sum_i Z_i^H Z_i$ independently per component.

Orbit-blocked near-greedy QRCP scores orbits by mean residual, gathers the top $b$ orbits' columns $C$, forms $H = C^H C$ (`distrib_la.replicated_gram`), selects orbits above $\gamma = 0.7$ of the block leader fitting the budget, pivots via Cholesky on $H$, orthonormalizes with CholQR2, and deflates $Y \leftarrow Y - QQ^H Y$ once (`distrib_la.project_out`). Auto block size uses $b = \max(1, \lfloor m_b / |O|_{\max} \rfloor)$ with **$m_b \le 4096$** columns (`BLOCK_COLUMNS = _gram_block_cap()`, lowered to fit a 1 GiB tile). After $t$ directions, residuals and `pool rank=` apply the unbiased factor $r' / (r' - t)$. Memory matches the [memory model](../architecture/memory-model.md) `kmeans` sketch row. On $\mathrm{MoS}_2$/hBN (3264 bands, P4 A100-80GB): $45\mathrm{k}$ selects in 44 s (18 GB/GPU) and $90\mathrm{k}$ in 183 s (62 GB/GPU), reaching 5 meV $\Sigma^x$ at $1.5$–$1.9S$.

## What full-grid pivoting would fix, and what it would not

Global pivoted Cholesky ($d_j(r) = K(r,r) - \sum_{l<j}|L_l(r)|^2$) can discover regions absent from a geometric pool, but $\sum d_j$ only measures unweighted $\bq = 0$ loss—not meV QP error, covering radius, or per-$\bq$ conditioning. Greedy pivots do not optimize $\lambda_{\min}$, points beyond rank cannot restore full rank, and multi-$\bq$ sums can mask a singular $\bq$ (addressed directly by Coulomb refinement).

## Exact column oracle and its real cost

With open-spin projectors $D_{X,k}(r,r') = \sum_{n\in X}\psi_{nk}(r)\psi_{nk}(r')^\dagger$,

\[
 K(r,r') = \sum_{ki} w_k\,\operatorname{Tr}\!\big[\Gamma_i D_{L,k}(r,r')\,\Gamma_i^\dagger D_{R,k}(r',r)\big].
\]

(`centroid.sketch_select.sketch_vertices` owns the conjugated current vertex.) Even with `isdf.pair_kernels.pair_projectors_lr`, unblocked full-grid selection costs $\sim O(M N_k N_r (N_b + \log N_r)) + O(N_r M^2)$ and stores $O(N_r M)$ factors (320 GB for one `complex128` factor at $N_r = 10^6, M = 20\mathrm{k}$). Separable EDT and jump flooding are not drop-in Lloyd replacements due to off-grid updates and skew-cell cross terms.

## Off-grid points

Off-grid centroids are stored as exact integer rows on an invariant fine lattice `(M1, M2, M3)` (`symmetry_maps.fine_lattice`: $483840^3$ when divisible by the FFT box, else nearest `lcm(fft_grid)` multiple / scaled box $< 2^{21}$). `symmetry_maps` acts in exact integers; off-box plane-wave evaluation uses signed Miller indices, while on-box (`M == fft_grid`) keeps FFT residue bits. Unsnapped Lloyd coordinates are unsupported.

Coulomb refinement (`--refine auto` / `coulomb`, [Coulomb refinement](../architecture/coulomb_refinement.md)) minimizes $J = \tfrac12(J_v + J_x)$ with ridge $\lambda_q = 10^{-9}\mathrm{tr}(C_q)/N_\mu$, adaptive `--refine-probes` (`16` for `ngkmax <= 16384`, else $\max(8, \min(16, \lceil 64/n_q \rceil))$; 1 deterministic + $P-1$ random), symmetry-preserving $\bk$-downsampling, a 256-band virtual sketch, GPU-resident zero-SciPy L-BFGS (`log(J)` scaling, $1/\sqrt{|O|}$ preconditioning), and lazy multi-start on probe `x_near`. Experimental `--refine-step face` shards $G_q[\mu_X, \nu_Y]$ across the 2D mesh on a `K,K,2K` sketch (4 descent + 8 validation probes). Downstream consumers supporting off-grid tables include scalar/2c GW, BSE (incl. `kgrid_fine`, `bsemat_export`, `exciton_bands`), downfold, static-$W$, `epsmat_export`, and `htransform`; only 4c bispinor GW and TD-aGW require FFT-box cells.

## A coverage-preserving alternative to full-grid factors

As an unimplemented alternative to dense full-grid pivoting, one could minimize the worst normalized residual across representative $\bq$ subject to complete orbits and a covering-radius bound,

\[
 E_q(S)=\frac{\operatorname{tr}\!\left(K_q - K_{q,:,S}K_{q,S,S}^{+}K_{q,S,:}\right)}{\operatorname{tr} K_q},
\]

enriching a CVT scaffold from high-residual regions via orbit swaps while pricing sharded wavefunction faces carefully (30k candidates at 64 $\bk$, 1024 bands, 4 spinors exceeds 31 GB/rank on a 1D-sharded 4×4 mesh without streaming).

## Decision criteria

Benchmark any new selector against the real `kmeans.out` breakdown at fixed $N_\mu$ and band windows using per-$\bq$ residual, discarded weight, effective $\kappa$, and $\Sigma^x$/QP accuracy rather than geometric coverage alone; do not extrapolate 20k-point claims from small fixtures.
