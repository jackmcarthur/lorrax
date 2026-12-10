# Short- and long-range W

`srlr` Static screened interaction $W(0)$ densified from the coarse GW grid to a fine BSE grid directly in real space by separating its singular long-range plane-wave block from the smooth short-range remainder.
{: .page-summary }

<div class="section-cards"></div>

<figure class="flowchart" markdown>
[![Static W for the BSE](../assets/figures/b4.png)](../assets/figures/b4.png)
<figcaption><strong>Fig. B4.</strong> Static $W$ densification: coarse $W(0)$ and plane-wave polarizability blocks (stage 1), Schur complement on long-range vectors $\bG_L$ yielding $P$, $D$, $\Lambda$, and $W^{\mathrm{LR}}$ (stage 2), and fine-grid assembly with the $\bq=0$ head (stage 3). Self-consistent and 4-component tangential GW runs do not write `W0_lr`.</figcaption>
</figure>

## <span class="n">1</span> Overview {: #overview }

Exciton binding energies converge much more slowly with $\bk$-grid density than GW quasiparticle energies. Because LORRAX applies the BSE Hamiltonian matrix-free via FFT convolution with $W_\bR(\mu,\nu)$, reaching a fine grid only requires densifying static $W_\bq(\mu,\nu;0)$ from the coarse GW grid $\bq_{\mathrm{co}}$ to the fine BSE grid $\bq_{\mathrm{fi}}$.

Plain Fourier interpolation fails because $W_\bq$ diverges as $1/q^2$ in 3D bulk and as $1/q$ with out-of-plane cusps in 2D slabs. Following the standard range-splitting approach [9–12], LORRAX separates $W = W^{\mathrm{SR}} + W^{\mathrm{LR}}$ using the ISDF plane-wave coefficients $\zeta_{\bq\mu}(\bG)$: the singular long-range block $W^{\mathrm{LR}}$ (head and wings) is evaluated analytically at every fine $\bq_{\mathrm{fi}}$, while only the smooth remainder $W^{\mathrm{SR}}$ is Fourier-interpolated:

$$
W_{\bq_{\mathrm{fi}}}(\mu,\nu)=\big[W^{\mathrm{SR}}\big]^{\mathrm{interp}}_{\bq_{\mathrm{fi}}}(\mu,\nu)+W^{\mathrm{LR}}_{\bq_{\mathrm{fi}}}(\mu,\nu) \tag{1.1}
$$

Because $W^{\mathrm{LR}}$ is subtracted on the coarse grid and added back on the fine grid, every coarse point is reproduced exactly. `srlr` is the default and only densification model.

<figure class="flowchart" markdown>
[![W along a line through Γ: the split and the two routes](../assets/figures/theory-wrange-split.png)](../assets/figures/theory-wrange-split.png)
<figcaption><strong>Fig. 1.</strong> Schematic along a line through $\Gamma$. Top: total $W_\bq$, windowed long-range part $w(|\bq|)W^{\mathrm{LR}}_\bq$ (grey, right axis), and smooth remainder $W^{\mathrm{SR}}_\bq$. Bottom: `srlr` follows the exact curve on a 4× finer grid, whereas head-only interpolation (`c1`, removed) overshoots near coarse neighbors of $\Gamma$.</figcaption>
</figure>

## <span class="n">2</span> Long-range plane waves {: #channels }

Using the same Coulomb kernel $v(\bq+\bG)$ that constructs $V$ (Ry·bohr³; set to zero at $\bq + \bG = 0$),

$$
v^{\mathrm{3D}}(\bq+\bG)=\frac{8\pi}{|\bq+\bG|^2},\qquad
v^{\mathrm{2D}}(\bq+\bG)=\frac{8\pi}{|\bq+\bG|^2}\Big(1-e^{-z_c|\bq_\parallel+\bG_\parallel|}\cos G_z z_c\Big) \tag{2.1}
$$

with slab half-height $z_c = \pi/b_{3z}$ [4], we define the long-range subspace $\bG_L$ as the vectors where $v$ diverges or has a cusp as $\bq \to 0$ (all remaining vectors form $\bG_S$):

- **3D bulk (`coulomb_truncation = "none"`):** the single vector $\bG_{\mathrm{ws}}(\bq) = \arg\min_\bG |\bq+\bG|$ ($\bG = 0$ inside the first BZ). When `mc_average_vcoul_body = true` (default), `W0_lr` uses the same mini-BZ-averaged kernel at $\bG_{\mathrm{ws}}$ as $V$.
- **2D slab (`coulomb_truncation = "slab"`):** the column $\bG_{\mathrm{ws}} + n\,\mathbf{b}_3$ with $|n| \le n_z = \max\big(2, \lfloor 1\,\mathrm{bohr}^{-1}/|\mathbf{b}_3|\rfloor\big)$ (covering every $G_z^2 < 1$ Ry and at least two shells; $|n|\le 3$ on the MoS₂ cell), capturing both the $1/|\bq_\parallel|$ head and the finite $|\bq_\parallel|$ cusps at $G_z \ne 0$. Always uses the point kernel.

## <span class="n">3</span> Exact Schur-complement split on the GW grid {: #split }

### <span class="n">3.1</span> Plane-wave blocks and dressed channels {: #rows }

<span id="dressed"></span>During the GW $V_\bq$ build, LORRAX captures the bare long-range rows $\zeta_{\bq\mu}(\bG_L)$ directly into host RAM, so `W0_lr` is built and saved **even when `write_zeta_file = false`** (no `tmp/zeta_q.h5` on disk is required). Partitioning the plane-wave static polarizability $\chi_\bq(\bG,\bG')$ and bare Coulomb $v$ into $\bG_L$ and $\bG_S$ blocks and taking the Schur complement of $W = (1 - v\chi)^{-1}v$ on $\bG_L$ yields an exact decomposition:

$$
W = W^{\mathrm{SR}} + W^{\mathrm{LR}}, \qquad W^{\mathrm{SR}} = (1 - v_S\chi)^{-1}v_S, \qquad W^{\mathrm{LR}} = \Lambda^\dagger D\,\Lambda \tag{3.1}
$$

$$
P = \chi_{LL} + \chi_{LS}\,v_S(1 - \chi_{SS}v_S)^{-1}\chi_{SL}, \qquad D = \big[v_L^{-1} - P\big]^{-1}, \qquad \Lambda = \Big(1\quad \chi_{LS}\,v_S(1 - \chi_{SS}v_S)^{-1}\Big) \tag{3.2}
$$

Here $P$ is the macroscopic polarizability of $\bG_L$ with all short-range local fields folded in [1, 2, 13], $D$ is the screened interaction on $\bG_L$ ($v/\varepsilon_M$ in bulk), and $\Lambda$ dresses the bare ISDF vectors with induced short-range fields. In the ISDF basis, $W^{\mathrm{LR}}$ requires only $N_L$ dressed vectors per $\bq$:

$$
W^{\mathrm{LR}}_\bq(\mu,\nu)=\frac{1}{V_{\mathrm{cell}}}\sum_{\bG_L,\bG_L'}\tilde\zeta^*_{\bq\mu}(\bG_L)\,D_\bq(\bG_L,\bG_L')\,\tilde\zeta_{\bq\nu}(\bG_L'),\qquad
\tilde\zeta_{\bq\mu}(\bG_L)=\zeta_{\bq\mu}(\bG_L)+\sum_{\bG_S}\Lambda_\bq(\bG_L,\bG_S)\,\zeta_{\bq\mu}(\bG_S) \tag{3.3}
$$

Both $\tilde\zeta$ and $P$ follow directly in the $\zeta$ basis via Woodbury's identity $(1 - \chi V)^{-1} = 1 + \chi W$ without ever forming the $\bG_S$ blocks. Negative definiteness of $P$ is checked at every $\bq \ne 0$ (warns and skips writing `W0_lr` if $\lambda_{\max}/|\lambda_{\min}| > 10^{-3}$). At $\Gamma$, $\bG=0$ has $v=0$, so only odd $G_z$ shells contribute in slabs.

### <span class="n">3.2</span> Stored `W0_lr` group {: #w0lr }

Stored alongside `W0_qmunu` in `tmp/isdf_tensors_<N_mu>.h5` on the irreducible $\bq$-wedge (cost $N_L N_\mu$ complex numbers per wedge $\bq$):

| Dataset | Shape | Contents |
|---|---|---|
| `W0_lr/Ft`, `W0_lr/P` | `(n_q_irr, N_L, N_μ)`, `(n_q_irr, N_L, N_L)` | Dressed $\tilde\zeta_{\bq\mu}(\bG_L)/\sqrt{V_{\mathrm{cell}}}$ and polarizability $P_\bq$ (1/(Ry·bohr³)). |
| `W0_lr/gvec`, `W0_lr/v`, `W0_lr/q_frac` | `(n_q_irr, N_L, 3)`, `(n_q_irr, N_L)`, `(n_q_irr, 3)` | Crystal $\bG_L$, bare $v(\bq+\bG_L)$, wedge $\bq$, plus `n_z`, `sys_dim`, `head_kernel`, `convention`. |

## <span class="n">4</span> Direct R-space interpolation to the fine grid {: #interp }

### <span class="n">4.1</span> Local polynomial fit of F̃ and P {: #fit }

After unfolding `W0_lr` from the $\bq$-wedge onto the coarse grid, both $\tilde\zeta$ (with Bloch phase $e^{-i\bq\cdot\br_\mu}$ removed) and $P$ are fitted locally inside the ball $|\bq| < 0.9\,q_{\mathrm{ins}}$ ($q_{\mathrm{ins}}$ = BZ inscribed radius, avoiding umklapp discontinuities):

- **$\tilde\zeta$:** polynomial up to degree 4 in periodic $\bq$ components (capturing dipole–quadrupole moments about $\br_\mu$ [10, 14, 15]).
- **$P$:** direction-resolved monomials up to degree 4 plus higher radial $|\bq|^{2k}$ terms: head $P(\bG_{\mathrm{ws}}, \bG_{\mathrm{ws}}) = \bq \cdot S_{\mathrm{fit}} \cdot \bq + \text{even terms up to } q^8$ (softly anchored to `S_cart_head` via $\|S_{\mathrm{fit}} - \mathrm{Re}\,S\|_F^2/d$), slab head–wing elements linear through $q^8$ (no constant by charge neutrality), and $G_z \ne 0$ block constant through $q^6$. Polynomial degrees automatically lower on small grids so points exceed twice the parameter count. A positive eigenvalue of $S_{\mathrm{fit}}$ warns (indicates a metal or too coarse a GW grid).

At every fine $\bq_{\mathrm{fi}}$, $D_{\bq_{\mathrm{fi}}} = (1 - v_L P_{\bq_{\mathrm{fi}}})^{-1} v_L$ uses the exact Coulomb kernel (2.1). The run report prints a compact summary line under stage `[1/3]`:

```text
W densify (srlr)  coarse 9x9x1 -> fine 12x12x1; n_L = 7 LR channels, fit res F~ 0.0748 / P 0.0309, head point
```

(The full multi-line breakdown of polynomial degrees, direction-resolved degrees, $S_{\mathrm{fit}}$ diagonals, and window radii appears in verbose/debug logs.)

### <span class="n">4.2</span> Direct R-space assembly {: #remainder }

<span id="head"></span>A $C^2$ window $w(|\bq|)$ ($1$ below $q_{\mathrm{ins}}/3$, falling smoothly to $0$ at $0.9\,q_{\mathrm{ins}}$) restricts the long-range fit to the vicinity of $\Gamma$. On the coarse grid, $W^{\mathrm{SR}}_{\bq_{\mathrm{co}}} = W_{\bq_{\mathrm{co}}} - w(|\bq_{\mathrm{co}}|) W^{\mathrm{LR}}_{\bq_{\mathrm{co}}}$ (using exact stored $W^{\mathrm{LR}}_\Gamma$ at $\Gamma$).

Because the BSE matvec consumes $W_\bR^{\mathrm{fi}}$ in real space, LORRAX constructs $W_\bR^{\mathrm{fi}}$ **directly in $\bR$-space** (using the unitary IFFT, normalization $1/\sqrt{N_{k,\mathrm{fi}}}$) without transforming $W^{\mathrm{SR}}$ back to fine $\bq$ and round-tripping through a fine FFT:

$$
W_{\bR}^{\mathrm{fi}}(\mu,\nu) = \big[W^{\mathrm{SR}}\big]_{\bR}^{\mathrm{fi}}(\mu,\nu) + \mathrm{IFFT}_{\bq_{\mathrm{fi}}\to\bR}\!\big[w(|\bq_{\mathrm{fi}}|)\,W^{\mathrm{LR}}_{\bq_{\mathrm{fi}}}(\mu,\nu)\big] + \frac{h_{\mathrm{fi}}}{V_{\mathrm{cell}}\sqrt{N_{k,\mathrm{fi}}}}\,\zeta^*_{\Gamma\mu}(\mathbf 0)\,\zeta_{\Gamma\nu}(\mathbf 0) \tag{4.1}
$$

Each coarse lattice vector $\bR$ is placed at the Wigner–Seitz periodic image minimizing $|\br_\mu + \bR - \br_\nu|$ (shared equally on ties) [8]. This works for arbitrary non-commensurate grids (every fine axis $\ge$ coarse axis), eliminates the fine $\mathrm{FFT}\to\mathrm{IFFT}$ round-trip, halves peak fine-$W$ GPU memory, and allocates $W_\bR^{\mathrm{fi}}$ directly as real `float64` whenever $\max|\mathrm{Im}|/\max|\mathrm{Re}| < 10^{-10}$ (falling back to `complex128` otherwise).

### <span class="n">4.3</span> Fine Γ head {: #c1 }

The singular $\bG = 0$ head at $\Gamma$ is added separately in Eq. (4.1) using the mini-BZ-averaged screened integrand from the [q → 0 head](q0-head.md#minibz-avg):

$$
h_{\mathrm{fi}} = \bar W_{00}\,\frac{\langle s\rangle_{\Gamma_f}}{\langle s\rangle_{\Gamma_c}}, \qquad s(\bq) = \frac{v(\bq)}{1 - v(\bq)\,\bq\cdot S\cdot\bq} \tag{4.2}
$$

where $\bar W_{00}$ is the stored static head (or `whead_0freq`) and $\Gamma_c, \Gamma_f$ are the coarse and fine $\Gamma$ cells. Unlike the obsolete head-only `c1` model (which left the $1/q^2$ rise in coarse $\Gamma$-neighbors and ignored slab $G_z \ne 0$ channels), `srlr` uses Eq. (4.2) strictly at $\Gamma$ while Eq. (4.1) treats all finite $\bq_{\mathrm{fi}}$ consistently.

## <span class="n">5</span> Writers, downfolding, and error conditions {: #files }

### <span class="n">5.1</span> Which GW runs write `W0_lr` {: #writers }

`W0_lr` is written automatically whenever `write_restart_tensors = true` (default) on static-Dyson GW routes — **no `zeta_q.h5` file is needed on disk**:

| `[gw]` configuration | `W0_qmunu` | `W0_lr` written? |
|---|---|---|
| `frequency_dependence = "cohsex"`, `"gn_ppm"`, or `"hl_ppm"` | Dyson $W(0)$ | Yes (unless `mc_average_placement != "off"`) |
| `frequency_dependence = "tangential"`, one-shot (`calculation = "g0w0"`, non-4c) | Dyson $W(0)$ (extra static solve) | Yes |
| `frequency_dependence = "tangential"`, `calculation = "qsgw"` or `relativity = "4c"` | $V + W^c(0)$ from poles | No |
| `frequency_dependence = "hf"`, `"mpa"`, or `"cd"` | None | No |

**Downfolded bundles:** [`gw.downfold_cli`](../utilities/downfold.md) automatically transports `W0_lr` onto the compact BSE centroid basis ($\tilde F_S = \tilde F_L T_\bq^\dagger$, keeping $P, \bG_L, v$ unchanged), so `kgrid_fine` `srlr` BSE and `exciton_bands --w-coarse-grid` run natively after downfolding. Legacy parent bundles written without `W0_lr` can be backfilled once via `gw.downfold_run.reconstruct_w0_lr_sidecar` and passed via `w0_lr_file`.

### <span class="n">5.2</span> Keys and common errors {: #keys }

Densification triggers automatically in `bse.bse_jax` and `bse.exciton_bands` whenever `[bse] kgrid_fine` differs from `[system] kgrid` (or under `exciton_bands --w-coarse-grid` / `[bse] qgrid`).

!!! warning
    - **Missing `W0_lr`:** stops if the bundle lacks `W0_lr` (e.g. QSGW/4c tangential GW or a legacy downfold without `W0_lr`). Use a GW route from §5.1 or backfill `W0_lr` during downfolding.
    - **Full-BZ `W0_qmunu` on a symmetry-reducible grid:** stops if `W0_lr` lacks wedge unfold tables (rerun GW with `restart_q_storage = "ibz"`).
    - **Mismatched metadata or obsolete model:** stops if `W0_lr` mismatches dimensionality, $\bq$-wedge, or $N_\mu$, if fewer than 2 coarse points lie inside the fit ball, if `S_cart_head` is unavailable, or if retired `w_head_densify = c1/legacy` is set.

## <span class="n">6</span> Measured accuracy {: #example }

Comparison of the lowest 40 TDA exciton energies (8 valence × 8 conduction bands, identical QP energies) from coarse-grid $W$ densified by `srlr` against a direct fine-grid LORRAX BSE reference:

| System, coarse → fine grid | $\Omega_1$ direct (eV) | `srlr` mean abs. / signed offset (meV) | BerkeleyGW direct (meV) | BerkeleyGW dual-grid (meV) |
|---|---|---|---|---|
| Si (SOC), 4×4×4 → 8×8×8 ($N_L = 1$, 26 fit $\bq$) | 2.96915 | 1.41 / +1.41 | 0.37 | +36.97 |
| MoS₂, 9×9×1 → 12×12×1 ($N_L = 7$, 60 fit $\bq$) | 2.91743 | 2.65 / +0.42 | 1.90 | −178.7 |

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $\bq_{\mathrm{co}}$, $\bq_{\mathrm{fi}}$ | Coarse GW and fine BSE momentum grids |
| $\bG_L$, $\bG_S$, $N_L$, $\bG_{\mathrm{ws}}$ | Long-/short-range plane waves, count, nearest $\bG$ to origin |
| $v_L$, $v_S$, $z_c$, $n_z$ | Bare Coulomb blocks, slab half-height $\pi/b_{3z}$, slab $G_z$ shells |
| $\zeta_{\bq\mu}(\bG)$, $\tilde\zeta_{\bq\mu}(\bG_L)$ | Bare and short-range-dressed ISDF coefficients |
| $P_\bq$, $D_\bq$, $\Lambda$ | Macroscopic polarizability, screened LR interaction, local-field factor |
| $w(|\bq|)$, $q_{\mathrm{ins}}$, $S$, $S_{\mathrm{fit}}$, $h_{\mathrm{fi}}$ | Cutoff window, BZ inscribed radius, head tensor & fit, fine-$\Gamma$ head |

## References {: #refs }

1. S. L. Adler, Phys. Rev. 126, 413 (1962).
2. N. Wiser, Phys. Rev. 129, 62 (1963).
3. M. Rohlfing and S. G. Louie, Phys. Rev. B 62, 4927 (2000).
4. S. Ismail-Beigi, Phys. Rev. B 73, 233103 (2006).
5. J. Deslippe et al., Comput. Phys. Commun. 183, 1269 (2012).
6. D. Y. Qiu, T. Cao, and S. G. Louie, Phys. Rev. Lett. 115, 176801 (2015).
7. J. Lu and L. Ying, J. Comput. Phys. 302, 329 (2015).
8. G. Pizzi et al., J. Phys.: Condens. Matter 32, 165902 (2020).
9. X. Gonze and C. Lee, Phys. Rev. B 55, 10355 (1997).
10. C. Verdi and F. Giustino, Phys. Rev. Lett. 115, 176401 (2015).
11. J. Sjakste, N. Vast, M. Calandra, and F. Mauri, Phys. Rev. B 92, 054307 (2015).
12. T. Sohier, M. Calandra, and F. Mauri, Phys. Rev. B 94, 085415 (2016).
13. G. Onida, L. Reining, and A. Rubio, Rev. Mod. Phys. 74, 601 (2002).
14. G. Brunin et al., Phys. Rev. Lett. 125, 136601 (2020).
15. V. A. Jhalani et al., Phys. Rev. Lett. 125, 136602 (2020).
