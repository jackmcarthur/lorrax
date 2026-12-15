# Short- and long-range W

`srlr` Static screened interaction $W(0)$ densified from the coarse GW grid to a fine BSE grid directly in real space by separating its singular long-range plane-wave block from the smooth short-range remainder.
{: .page-summary }

<figure class="flowchart" markdown>
[![Static W for the BSE](../assets/figures/b4.png)](../assets/figures/b4.png)
<figcaption markdown="span"><strong>Fig. B4.</strong> Static $W$ densification for fine-grid BSE in three stages: forming static $W(0)$ and plane-wave polarizability blocks on the GW grid, taking the Schur complement on the long-range vectors $\bG_L$ to obtain $P$, $D$, $\Lambda$, and $W^{\mathrm{LR}}$, and assembling $W_\bR^{\mathrm{fi}}$ directly in real space with the fine $\bq = 0$ head. Self-consistent and four-component tangential GW runs do not write `W0_lr`.</figcaption>
</figure>

Exciton binding energies usually converge much more slowly with $\bk$-grid density than GW quasiparticle energies. Rather than interpolating electron–hole kernel matrix elements directly on a dual grid [3, 5], LORRAX applies the BSE Hamiltonian matrix-free using the static interaction $W_\bR(\mu,\nu)$ in real space. Because $W_\bR(\mu,\nu)$ decays in real space and becomes insensitive to the supercell size beyond a finite range, we can interpolate $W$ itself from the coarse GW grid $\bq_{\mathrm{co}}$ to the fine BSE grid $\bq_{\mathrm{fi}}$.

## Separating short- and long-range screening {: #overview }

Plain Fourier interpolation fails near $\Gamma$ because $W_\bq$ diverges as $1/q^2$ in three-dimensional bulk crystals and as $1/q$ with non-analytic cusps in the out-of-plane components in two-dimensional slabs. Following the range-splitting approach established in phonon and electron–phonon interpolation [9–12], LORRAX separates $W = W^{\mathrm{SR}} + W^{\mathrm{LR}}$ in the ISDF basis: the singular long-range block $W^{\mathrm{LR}}$ is evaluated analytically at every fine $\bq_{\mathrm{fi}}$, while only the smooth short-range remainder $W^{\mathrm{SR}}$ is Fourier-interpolated:

$$
W_{\bq_{\mathrm{fi}}}(\mu,\nu) = \big[W^{\mathrm{SR}}\big]^{\mathrm{interp}}_{\bq_{\mathrm{fi}}}(\mu,\nu) + W^{\mathrm{LR}}_{\bq_{\mathrm{fi}}}(\mu,\nu).
$$

Because $W^{\mathrm{LR}}$ is subtracted on the coarse grid and added back on the fine grid, every coarse momentum point is reproduced exactly, and any small error in the long-range fit only affects how smooth the interpolated remainder is. This `srlr` construction is the default and sole densification method in LORRAX.

<figure class="flowchart" markdown>
[![W along a line through Γ: the split and the two routes](../assets/figures/theory-wrange-split.png)](../assets/figures/theory-wrange-split.png)
<figcaption markdown="span"><strong>Fig. 1.</strong> Schematic along a line through $\Gamma$, showing total $W_\bq$, the windowed long-range part $w(|\bq|)W^{\mathrm{LR}}_\bq$ (grey, right axis), and the smooth remainder $W^{\mathrm{SR}}_\bq$ on top. On the bottom, `srlr` tracks the exact curve on a 4× finer grid, whereas the removed head-only interpolation (`c1`) overshoots between coarse neighbors of $\Gamma$.</figcaption>
</figure>

<span id="channels"></span>The split starts from the bare Coulomb kernel $v(\bq + \bG)$ (in Ry·bohr³, set to zero at $\bq + \bG = 0$) used to build $V$:

$$
v^{\mathrm{3D}}(\bq+\bG) = \frac{8\pi}{|\bq+\bG|^2}, \qquad
v^{\mathrm{2D}}(\bq+\bG) = \frac{8\pi}{|\bq+\bG|^2}\Big(1 - e^{-z_c|\bq_\parallel+\bG_\parallel|}\cos G_z z_c\Big),
$$

where $z_c = \pi/b_{3z}$ is the slab truncation half-height [4]. We collect into the long-range subspace $\bG_L$ every plane wave where $v$ diverges or has a cusp as $\bq \to 0$, leaving all other vectors in the short-range set $\bG_S$:

- **3D bulk (`coulomb_truncation = "none"`):** the single vector $\bG_{\mathrm{ws}}(\bq) = \arg\min_\bG |\bq + \bG|$, which equals $\bG = 0$ inside the first Brillouin zone. When `mc_average_vcoul_body = true` (default), `W0_lr` uses the same mini-BZ-averaged kernel at $\bG_{\mathrm{ws}}$ that builds $V$.
- **2D slab (`coulomb_truncation = "slab"`):** the out-of-plane column $\bG_{\mathrm{ws}} + n\,\mathbf{b}_3$ with $|n| \le n_z = \max\big(2, \lfloor 1\,\mathrm{bohr}^{-1}/|\mathbf{b}_3|\rfloor\big)$, covering $G_z^2 < 1$ Ry and at least two shells, such as $|n| \le 3$ for MoS₂. This column captures both the $1/|\bq_\parallel|$ head and the finite-$|\bq_\parallel|$ cusps at $G_z \ne 0$, and slabs always use the point Coulomb kernel.

## Exact Schur-complement split on the GW grid {: #split }

<span id="rows"></span>The GW run constructs the split alongside its static Dyson solve, where the static polarizability $\chi$ is already available. During the GW $V_\bq$ build, LORRAX captures the bare long-range rows $\zeta_{\bq\mu}(\bG_L)$ directly in host memory, so `W0_lr` is computed and saved even when `write_zeta_file = false` and no `zeta_q.h5` exists on disk.

<span id="dressed"></span>Partitioning the plane-wave static polarizability $\chi_\bq(\bG,\bG')$ and bare Coulomb $v$ into $\bG_L$ and $\bG_S$ blocks and taking the Schur complement of $W = (1 - v\chi)^{-1}v$ on $\bG_L$ yields an exact decomposition on the coarse GW grid:

$$
W = W^{\mathrm{SR}} + W^{\mathrm{LR}}, \qquad
W^{\mathrm{SR}} = (1 - v_S\chi)^{-1}v_S, \qquad
W^{\mathrm{LR}} = \Lambda^\dagger D\,\Lambda,
$$

$$
P = \chi_{LL} + \chi_{LS}\,v_S\,(1 - \chi_{SS}v_S)^{-1}\chi_{SL}, \qquad
D = \big[v_L^{-1} - P\big]^{-1}, \qquad
\Lambda = \Big(1\quad \chi_{LS}\,v_S\,(1 - \chi_{SS}v_S)^{-1}\Big).
$$

Each matrix has a direct physical reading. $P$ is the polarizability of the long-range plane waves with all short-range local fields folded in—the macroscopic polarizability of Adler and Wiser [1, 2, 13] in matrix form. $D$ is the screened interaction between the long-range plane waves, which in 3D bulk ($N_L = 1$) reduces directly to the screened head $v/(1 - vP) = v/\varepsilon_M$. The second block of $\Lambda$ gives the short-range local field induced by a unit long-range potential, so $W^{\mathrm{LR}}$ collects the $1/q^2$ head $D$, the $1/q$ wings $D\Lambda$, and the direction-dependent body correction $\Lambda^\dagger D\Lambda$ together with nothing dropped.

Projected back into the ISDF basis, $W^{\mathrm{LR}}$ requires only $N_L$ dressed vectors per $\bq$:

$$
W^{\mathrm{LR}}_\bq(\mu,\nu) = \frac{1}{V_{\mathrm{cell}}}\sum_{\bG_L,\bG_L'}\tilde\zeta^*_{\bq\mu}(\bG_L)\,D_\bq(\bG_L,\bG_L')\,\tilde\zeta_{\bq\nu}(\bG_L'), \qquad
\tilde\zeta_{\bq\mu}(\bG_L) = \zeta_{\bq\mu}(\bG_L) + \sum_{\bG_S}\Lambda_\bq(\bG_L,\bG_S)\,\zeta_{\bq\mu}(\bG_S),
$$

where $V_{\mathrm{cell}}$ is the unit-cell volume. LORRAX evaluates both $\tilde\zeta$ and $P$ directly in the ISDF basis using Woodbury's identity $(1 - \chi V)^{-1} = 1 + \chi W$, never materializing the $\bG_S$ blocks. Because $\chi$ is negative definite at zero frequency, $P$ must be negative definite as well; if the ratio of its largest to its most negative eigenvalue exceeds $10^{-3}$ at any $\bq \ne 0$, GW logs a warning and omits `W0_lr` while continuing the run. At $\Gamma$, the $\bG = 0$ vector has $v = 0$, so only odd $G_z$ shells contribute in a 2D slab.

<span id="w0lr"></span>LORRAX stores the dressed vectors and $P$ alongside `W0_qmunu` in `tmp/isdf_tensors_<N_mu>.h5` on the irreducible $\bq$-wedge, costing only $N_L N_\mu$ complex numbers per wedge point:

| Dataset | Shape | Contents |
|---|---|---|
| `W0_lr/Ft`, `W0_lr/P` | `(n_q_irr, N_L, N_μ)`, `(n_q_irr, N_L, N_L)` | Dressed $\tilde\zeta_{\bq\mu}(\bG_L)/\sqrt{V_{\mathrm{cell}}}$ and polarizability $P_\bq$ in (Ry·bohr³)⁻¹. |
| `W0_lr/gvec`, `W0_lr/v`, `W0_lr/q_frac` | `(n_q_irr, N_L, 3)`, `(n_q_irr, N_L)`, `(n_q_irr, 3)` | Crystal $\bG_L$, bare $v(\bq + \bG_L)$, and wedge $\bq$, plus attributes `n_z`, `sys_dim`, `head_kernel`, and `convention`. |

## Fitting and direct R-space assembly {: #interp }

<span id="fit"></span>When a BSE run requests a fine grid, LORRAX unfolds `W0_lr` from the irreducible wedge to the coarse grid and fits both $\tilde\zeta$ and $P$ locally inside the ball $|\bq| < 0.9\,q_{\mathrm{ins}}$, where $q_{\mathrm{ins}}$ is the inscribed radius of the Brillouin zone. Staying inside this ball guarantees a unique shortest vector $\bq + \bG_{\mathrm{ws}}$ and avoids umklapp discontinuities at the zone boundary; near the zone boundary, $W$ is analytic and Fourier-interpolated whole.

Removing the Bloch phase $e^{-i\bq\cdot\br_\mu}$ from each $\tilde\zeta_{\bq\mu}(\bG_L)$ leaves a smooth expansion in multipole moments about $\br_\mu$, analogous to the Born-charge and quadrupole expansion in long-range electron–phonon interpolation [10, 14, 15]. LORRAX fits this remainder as a polynomial up to fourth order in the periodic components of $\bq$. Each block of $P$ is fitted similarly with direction-resolved monomials up to degree 4 plus higher radial $|\bq|^{2k}$ terms. The head $P(\bG_{\mathrm{ws}}, \bG_{\mathrm{ws}}) = \bq \cdot S_{\mathrm{fit}} \cdot \bq + \text{even terms up to } q^8$ is softly anchored to `S_cart_head` via $\|S_{\mathrm{fit}} - \mathrm{Re}\,S\|_F^2 / d$, slab head–wing elements run linearly through $q^8$ with no constant term by charge neutrality, and the $G_z \ne 0$ block runs from a constant through $q^6$. Polynomial degrees automatically step down on small grids so the sample count always exceeds twice the number of parameters, and a positive eigenvalue of $S_{\mathrm{fit}}$ prints a warning indicating a metal or an overly coarse GW grid. At every fine momentum $\bq_{\mathrm{fi}}$, the fitted $P$ is screened with the exact Coulomb kernel via $D_{\bq_{\mathrm{fi}}} = (1 - v_L P_{\bq_{\mathrm{fi}}})^{-1}v_L$.

<span id="remainder"></span>A smooth $C^2$ window $w(|\bq|)$, equal to 1 below $q_{\mathrm{ins}}/3$ and falling smoothly to 0 at $0.9\,q_{\mathrm{ins}}$, restricts the long-range fit to the neighborhood of $\Gamma$. On the coarse grid, LORRAX subtracts the windowed long-range part to form $W^{\mathrm{SR}}_{\bq_{\mathrm{co}}} = W_{\bq_{\mathrm{co}}} - w(|\bq_{\mathrm{co}}|)W^{\mathrm{LR}}_{\bq_{\mathrm{co}}}$ (using the exact stored $W^{\mathrm{LR}}_\Gamma$ at $\Gamma$). Because the BSE matvec consumes $W_\bR^{\mathrm{fi}}$ in real space, LORRAX assembles $W_\bR^{\mathrm{fi}}$ directly in $\bR$-space with unitary FFT normalization $1/\sqrt{N_{k,\mathrm{fi}}}$ instead of transforming to fine $\bq$ and round-tripping through a fine FFT:

$$
W_{\bR}^{\mathrm{fi}}(\mu,\nu) = \big[W^{\mathrm{SR}}\big]_{\bR}^{\mathrm{fi}}(\mu,\nu) + \mathrm{IFFT}_{\bq_{\mathrm{fi}}\to\bR}\!\big[w(|\bq_{\mathrm{fi}}|)\,W^{\mathrm{LR}}_{\bq_{\mathrm{fi}}}(\mu,\nu)\big] + \frac{h_{\mathrm{fi}}}{V_{\mathrm{cell}}\sqrt{N_{k,\mathrm{fi}}}}\,\zeta^*_{\Gamma\mu}(\mathbf 0)\,\zeta_{\Gamma\nu}(\mathbf 0).
$$

Each coarse supercell vector $\bR$ is placed at the Wigner–Seitz periodic image minimizing $|\br_\mu + \bR - \br_\nu|$ (shared equally on ties) [8]. Assembling $W_\bR^{\mathrm{fi}}$ directly in real space eliminates the fine $\mathrm{FFT}\to\mathrm{IFFT}$ round-trip, halves peak fine-$W$ GPU memory, preserves every crystal symmetry of the centroid set, and supports arbitrary non-commensurate grids whenever each fine axis is at least as dense as the coarse axis.

<span id="head"></span><span id="c1"></span>The final term restores the singular $\bG = 0$ head at $\Gamma$ using the mini-BZ-averaged screened integrand from [The q → 0 head](q0-head.md#minibz-avg):

$$
h_{\mathrm{fi}} = \bar W_{00}\,\frac{\langle s\rangle_{\Gamma_f}}{\langle s\rangle_{\Gamma_c}}, \qquad s(\bq) = \frac{v(\bq)}{1 - v(\bq)\,\bq\cdot S\cdot\bq},
$$

where $\bar W_{00}$ is the stored static head (or `whead_0freq`) and $\Gamma_c, \Gamma_f$ are the coarse and fine $\Gamma$ cells. Notice that the long-range plane waves and the $\Gamma$ head describe the same singular element from two sides: in 3D bulk with $P(\bG_{\mathrm{ws}}, \bG_{\mathrm{ws}}) \approx \bq \cdot S \cdot \bq$, the fitted $D_{\bq_{\mathrm{fi}}}$ reproduces the exact screened integrand $8\pi/(q^2 - 8\pi\,\bq\cdot S\cdot\bq)$ that the head averages over the mini-BZ, while in a slab it matches $(8\pi z_c/q)(1 + O(q))$. By treating all finite $\bq_{\mathrm{fi}}$ through $W^{\mathrm{LR}}$ and reserving $h_{\mathrm{fi}}$ strictly for $\Gamma$, `srlr` eliminates both the coarse-neighbor overshoot and the missing slab $G_z \ne 0$ channels of the removed head-only `c1` curve shown in Fig. 1.

## Availability, downfolding, and common errors {: #files }

<span id="writers"></span>`W0_lr` is written automatically whenever `write_restart_tensors = true` (the default) on static-Dyson GW routes, with no `zeta_q.h5` file required on disk:

| `[gw]` configuration | `W0_qmunu` | `W0_lr` written? |
|---|---|---|
| `frequency_dependence = "cohsex"`, `"gn_ppm"`, or `"hl_ppm"` | Dyson $W(0)$ | Yes (unless `mc_average_placement != "off"`) |
| `frequency_dependence = "tangential"`, one-shot (`calculation = "g0w0"`, non-4c) | Dyson $W(0)$ (one extra static solve) | Yes |
| `frequency_dependence = "tangential"`, `calculation = "qsgw"` or `relativity = "4c"` | $V + W^c(0)$ from poles | No |
| `frequency_dependence = "hf"`, `"mpa"`, or `"cd"` | None | No |

Downfolded bundles produced by [`gw.downfold_cli`](../utilities/downfold.md) automatically transport `W0_lr` onto the compact BSE basis ($\tilde{F}_S = \tilde{F}_L T_\bq^\dagger$, keeping $P$, $\bG_L$, and $v$ unchanged), so fine-grid `srlr` BSE and `exciton_bands --w-coarse-grid` run natively on compressed bundles. Older parent bundles that predate `W0_lr` can be backfilled once via `gw.downfold_run.reconstruct_w0_lr_sidecar` and supplied to downfolding through `w0_lr_file`.

<span id="keys"></span>Range-split densification runs automatically in `bse.bse_jax` and `bse.exciton_bands` whenever `[bse] kgrid_fine` differs from `[system] kgrid`, as well as under `exciton_bands --w-coarse-grid` or `[bse] qgrid`. Before densifying, the loader checks that `W0_lr` and `S_cart_head` are present (including transported `W0_lr` on downfolded bundles), that `W0_lr` matches the dimensionality, $\bq$-wedge, and centroid count $N_\mu$, and that at least two coarse points lie inside the fit ball. It also stops with an error if a symmetry-reducible `W0_qmunu` lacks wedge unfold tables (rerun GW with `restart_q_storage = "ibz"`) or if a retired `w_head_densify` value such as `c1` or `legacy` is set.

## Measured accuracy {: #example }

The table below compares the lowest 40 TDA exciton energies (8 valence × 8 conduction bands, identical quasiparticle energies) obtained by densifying coarse-grid static $W(0)$ with `srlr` against a direct fine-grid LORRAX BSE reference:

| System, coarse → fine grid | $\Omega_1$ direct (eV) | `srlr` mean abs. / signed offset (meV) | BerkeleyGW direct (meV) | BerkeleyGW dual-grid (meV) |
|---|---|---|---|---|
| Si (SOC), 4×4×4 → 8×8×8 ($N_L = 1$, 26 fit $\bq$) | 2.96915 | 1.41 / +1.41 | 0.37 | +36.97 |
| MoS₂, 9×9×1 → 12×12×1 ($N_L = 7$, 60 fit $\bq$) | 2.91743 | 2.65 / +0.42 | 1.90 | −178.7 |

Here "BerkeleyGW direct" denotes BerkeleyGW `absorption.x` on a directly computed fine-grid kernel, and "BerkeleyGW dual-grid" denotes BerkeleyGW's coarse-to-fine kernel interpolation from the same coarse grid, both reported relative to the direct fine-grid LORRAX reference.

## References {: #refs }

1. S. L. Adler, *Phys. Rev.* **126**, 413 (1962).
2. N. Wiser, *Phys. Rev.* **129**, 62 (1963).
3. M. Rohlfing and S. G. Louie, *Phys. Rev. B* **62**, 4927 (2000).
4. S. Ismail-Beigi, *Phys. Rev. B* **73**, 233103 (2006).
5. J. Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
6. D. Y. Qiu, T. Cao, and S. G. Louie, *Phys. Rev. Lett.* **115**, 176801 (2015).
7. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015).
8. G. Pizzi et al., *J. Phys.: Condens. Matter* **32**, 165902 (2020).
9. X. Gonze and C. Lee, *Phys. Rev. B* **55**, 10355 (1997).
10. C. Verdi and F. Giustino, *Phys. Rev. Lett.* **115**, 176401 (2015).
11. J. Sjakste, N. Vast, M. Calandra, and F. Mauri, *Phys. Rev. B* **92**, 054307 (2015).
12. T. Sohier, M. Calandra, and F. Mauri, *Phys. Rev. B* **94**, 085415 (2016).
13. G. Onida, L. Reining, and A. Rubio, *Rev. Mod. Phys.* **74**, 601 (2002).
14. G. Brunin et al., *Phys. Rev. Lett.* **125**, 136601 (2020).
15. V. A. Jhalani et al., *Phys. Rev. Lett.* **125**, 136602 (2020).
