# Interpolation-point selection

`lorrax interp-points` Orbit-closed weighted k-means seeding, continuous off-grid Coulomb refinement, and the automatic phase-space count rule.
{: .page-summary }

Geometrically, ISDF interpolation points $\br_\mu$ form a sparse real-space skeleton of the crystal—sampling atomic and bonding regions where electron wavefunctions actually have weight, skipping empty vacuum, and closing exactly under crystal space-group symmetries. Letting those points slide continuously off the discrete FFT grid captures the same pair-density subspace with far fewer points, shrinking $N_\mu$ and cutting the $O(N_\mu^3)$ dense linear algebra and $O(N_\mu^2)$ memory of GW and BSE sharply. Under the defaults (`[interp_points]` `n_points = "auto"`, `refine = "auto"`), `lorrax interp-points` sizes $N_\mu$ from the wavefunction densities, seeds orbit-closed points by charge-density-weighted k-means, and refines their continuous coordinates before writing `interp_points.dat`.

## Off-grid Coulomb refinement {: #cs-refine }

Conventional ISDF snaps points onto the discrete FFT mesh using geometry alone, ignoring the Coulomb metric. LORRAX instead refines coordinates continuously off the grid to minimize the bare-Coulomb energy of the interpolation error [1]. Writing $\rho_P(\br) = \psi^*_{m\bk}(\br)\psi_{n\bk+\bq}(\br)$ for a pair density drawn from the left ($L$, occupied plus `ncond`) and right ($R$, all WFN bands) training windows, and $\delta\rho_P(\br) = \rho_P(\br) - \sum_\mu \zeta_{\bq\mu}(\br)\rho_P(\br_\mu)$ for its ISDF fitting residual, refinement minimizes the uncovered fraction of the Coulomb trace:

$$
J_v = \frac{\sum_{\bq,P} \langle \delta\rho_P | v_\bq | \delta\rho_P \rangle}{\sum_{\bq,P} \langle \rho_P | v_\bq | \rho_P \rangle}.
$$

Balanced equally with the exchange-pair residual, minimizing this positive-semidefinite error functional cuts $N_\mu$ by 32–56% versus unrefined FFT grids at matched $\Sigma^x$ accuracy. <span id="cs-refine-score"></span>Because distinct seeds can settle into local minima with similar $J_v$ yet different near-gap accuracy, LORRAX scores each refined charge-channel seed out of sample within 10 eV of the gap and halts once `eqp_tolerance` is met. <span id="cs-current"></span>For four-component GW (`relativity = "4c"`), `density_mode = "current"` (`--density-mode current`) optimizes the same objective with Dirac transverse-current vertices $\psi^\dagger_{m\bk}\alpha^i\psi_{n\bk+\bq}$ and writes `interp_points_current.dat`.

## Weighted k-means and orbit closure {: #cs-symmetry }

Seeding runs periodic orbit-summed weighted k-means [2] at the target $N_\mu$: 3D bulk cells weight by occupied charge density, while slabs with vacuum weight by a vacuum-masked full-window density so empty space never starves the material. Throughout refinement, LORRAX moves one representative per crystal space-group orbit inside its stabilizer-invariant subspace and regenerates all symmetry images exactly. <span id="cs-closure-check"></span>Strict orbit closure prevents spurious splitting of crystallographic or magnetic multiplets and keeps GW, BSE, downfolding, and H-transform stages confined to the irreducible $\bk$- and $\bq$-wedges.

## Automatic point count and FFT-grid fallback {: #cs-count }

With `n_points = "auto"`, LORRAX predicts the pair-space rank floor $N_{\mathrm{floor}}(J_v)$ from the left- and right-window densities via a local Thomas–Fermi / Weyl phase-space integral over Coulomb-weighted Fermi-ball overlaps [3]. Vacuum contributes zero volume, and the result is independent of the $\bk$-grid. Mapping `eqp_tolerance` $\epsilon$ (default `5.0` meV, calibrated in `[1.0, 10.0]` meV; out-of-range values are rejected) to the target residual gives

$$
N_\mu^{\mathrm{refined}} = 1.10 \times 1.45 \times N_{\mathrm{floor}}(J_v),
\qquad
J_v = \min\!\left(10^{-3},\; 1.16 \times 10^{-6}\left(\frac{\epsilon}{5\;\mathrm{meV}}\right)^{1.73}\left(\frac{B}{N_{\mathrm{occ}}}\right)^{1.34}\right),
$$

with spinor band counts $B$ and $N_{\mathrm{occ}}$; four-component current mode scales this count by $1/2$. Across 15 bulk and monolayer benchmarks at `5.0` meV, refined auto sets achieve 1.0–6.0 meV RMS near-gap $\Sigma^x$ error (14 of 15 $\le 5$ meV). Deep semicore levels or large empty-band GW sums occasionally warrant tighter `eqp_tolerance` or an explicit integer `n_points`.

<span id="cs-pool-rank"></span>When refinement is disabled (`refine = "none"`) or ineligible—metals, 0D boxes, non-uniform $\bk$-grids, or runs without `-i lorrax.in`—LORRAX scales $N_\mu$ by $1.65\times$ and selects orbit-closed FFT-grid points via weighted k-means and sketched column-pivoted QR [2].

## References

1. J. L. Whitten, *J. Chem. Phys.* **58**, 4496 (1973); I. Duchemin and X. Blase, *J. Chem. Theory Comput.* **17**, 2383 (2021); E. Cancès, G. Kemlin, and A. Levitt, *SIAM J. Matrix Anal. Appl.* **45** (2024).
2. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015); K. Dong, W. Hu, and L. Lin, *J. Chem. Theory Comput.* **14**, 1311 (2018).
3. H. Weyl, *Math. Ann.* **71**, 441 (1912); L. H. Thomas, *Proc. Cambridge Philos. Soc.* **23**, 542 (1927); E. Fermi, *Rend. Accad. Naz. Lincei* **6**, 602 (1927).
