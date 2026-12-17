# Interpolation-point selection

`lorrax interp-points` Orbit-closed weighted k-means seeding, off-grid Coulomb refinement, and automatic phase-space sizing.
{: .page-summary }

ISDF points $\br_\mu$ form a symmetry-closed real-space skeleton of the crystal's bonding density. Sliding points continuously off the FFT mesh spans the same pair space with far smaller $N_\mu$, cutting GW and BSE $O(N_\mu^3)$ dense algebra and $O(N_\mu^2)$ memory. Under defaults (`n_points = "auto"`, `refine = "auto"`), selection runs automatically via `[gw] restart = "do_preprocessing"` or via `lorrax interp-points`, writing `interp_points.dat`.

## Off-grid Coulomb refinement {: #cs-refine }

LORRAX refines coordinates continuously in the bare-Coulomb metric [1]. For pair densities $\rho_P(\br) = \psi^*_{m\bk}(\br)\psi_{n,\bk+\bq}(\br)$ across left ($L$, occupied plus `ncond`) and right ($R$, all WFN bands) windows with ISDF residual $\delta\rho_P$, refinement minimizes the balanced total and exchange-pair residuals:

$$
\begin{aligned}
J &= \tfrac{1}{2}(J_v + J_x), \\[4pt]
J_S &= \frac{\sum_{\bq,\,P\in S} \langle \delta\rho_P | v_\bq | \delta\rho_P \rangle}{\sum_{\bq,\,P\in S} \langle \rho_P | v_\bq | \rho_P \rangle},
\quad S \in \{L\times R,\; L\times\mathrm{occ}\},
\end{aligned}
$$

where $J_v$ spans $L\times R$ and $J_x$ restricts the right leg to occupied bands to control bare exchange $\Sigma^x$ directly. Minimizing $J$ cuts $N_\mu$ by 32–56% versus unrefined FFT grids at matched $\Sigma^x$ error. <span id="cs-refine-score"></span>Seeds are scored out of sample within 10 eV of the gap, stopping once `eqp_tolerance` is met. <span id="cs-current"></span>*(For 4c GW, `density_mode = "current"` optimizes Dirac current vertices $\psi^\dagger_{m\bk}\alpha^i\psi_{n,\bk+\bq}$ into `interp_points_current.dat` at half the count.)*

## Weighted k-means and orbit closure {: #cs-symmetry }

Seeding runs periodic orbit-summed weighted k-means [2]. Bulk 3D cells weight by occupied charge density. On slabs with vacuum, occupied-only density starves vacuum-extending virtual states while unmasked full-window density floods deep vacuum; slabs therefore weight by a vacuum-masked full-window density zeroed where $\rho_{\mathrm{occ}} < 10^{-5}\ \mathrm{bohr}^{-3}$. Refinement moves one representative per crystal orbit inside its stabilizer subspace and regenerates images exactly. <span id="cs-closure-check"></span>Strict orbit closure preserves multiplet degeneracies and keeps GW, BSE, downfolding, and H-transform on irreducible wedges.

## Automatic point count and fallback {: #cs-count }

With `n_points = "auto"`, LORRAX predicts the rank floor $N_{\mathrm{floor}}(J_v)$ from window densities via a local Thomas–Fermi / Weyl phase-space integral over Coulomb-weighted Fermi-ball overlaps [3]—independent of vacuum volume and $\bk$-grid. `eqp_tolerance` (default `5.0` meV, accepted in `[1.0, 10.0]` meV) sets $J_v$, achieving 1.0–6.0 meV RMS near-gap $\Sigma^x$ error across 15 benchmarks (14 of 15 $\le 5$ meV).

??? note "Calibration formula"
    With spinor band counts $B$, $N_{\mathrm{occ}}$ and `eqp_tolerance` $\epsilon\in[1,10]$ meV:

    $$
    \begin{aligned}
    N_\mu^{\mathrm{refined}} &= 1.10 \times 1.45 \times N_{\mathrm{floor}}(J_v), \\[4pt]
    J_v &= \min\!\left(10^{-3},\; 1.16 \times 10^{-6}\left(\frac{\epsilon}{5\;\mathrm{meV}}\right)^{1.73}\left(\frac{B}{N_{\mathrm{occ}}}\right)^{1.34}\right).
    \end{aligned}
    $$

    Current mode scales $N_\mu^{\mathrm{refined}}$ by $1/2$.

<span id="cs-pool-rank"></span>When `refine = "none"` or `--refine auto` is ineligible—metals, 0D boxes, non-uniform $\bk$-grids, deckless runs without `-i lorrax.in`, or refinement exceeding 85% of a GPU's HBM—LORRAX scales $N_\mu$ by $1.65\times$ and selects orbit-closed FFT-grid points via weighted k-means and sketched column-pivoted QR [2].

## References

1. J. L. Whitten, *J. Chem. Phys.* **58**, 4496 (1973); I. Duchemin and X. Blase, *J. Chem. Theory Comput.* **17**, 2383 (2021); E. Cancès, G. Kemlin, and A. Levitt, *SIAM J. Matrix Anal. Appl.* **45** (2024).
2. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015); K. Dong, W. Hu, and L. Lin, *J. Chem. Theory Comput.* **14**, 1311 (2018).
3. H. Weyl, *Math. Ann.* **71**, 441 (1912); L. H. Thomas, *Proc. Cambridge Philos. Soc.* **23**, 542 (1927); E. Fermi, *Rend. Accad. Naz. Lincei* **6**, 602 (1927).
