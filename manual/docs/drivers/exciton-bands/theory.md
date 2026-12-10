---
driver: exciton-bands
page: theory
---

# Theory

`bse.exciton_bands` Equations evaluated along a finite-momentum exciton path.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="theory"></div>

<div class="section-cards"></div>

## <span class="n">1</span> The finite-Q BSE {: #bse-q }

An exciton of center-of-mass momentum $\bQ$ pairs a hole at $\bk$ with an electron at $\bk + \bQ$. The driver solves this eigenproblem at every point of `qpath` (TDA by default, or full BSE with `full_bse = true`).
{: .intro }

### <span class="n">1.1</span> Path and TDA Hamiltonian {: #path }

<span id="ham"></span><span id="kernels"></span>Each segment from corner $\bQ_i$ to $\bQ_{i+1}$ uses $n_i = \max(n_i^{\mathrm{deck}}, n_{\mathrm{floor}})$ uniform steps ($\bQ_{i,t} = (1 - t/n_i)\bQ_i + (t/n_i)\bQ_{i+1}$, $t=1\dots n_i$), tracked by cumulative Cartesian path length $s$ (bohr⁻¹). In the pair basis $|cv\bk\rangle = |v\bk,\,c\,\bk+\bQ\rangle$, the TDA Hamiltonian is

$$
\langle cv\bk|H_\bQ|c'v'\bk'\rangle = \big(E^{\mathrm{QP}}_{c\,\bk+\bQ}-E^{\mathrm{QP}}_{v\bk}\big)\,\delta_{cc'}\delta_{vv'}\delta_{\bk\bk'} + \langle cv\bk|V_\bQ - W|c'v'\bk'\rangle \tag{1.1}
$$

with ISDF matrix elements

$$
\begin{aligned}
\langle cv\bk|V_\bQ|c'v'\bk'\rangle &= \frac{w_x}{N_k}\sum_{\mu\nu}\psi^*_{c\,\bk+\bQ}(\br_\mu)\psi_{v\bk}(\br_\mu)\,V_\bQ(\mu,\nu)\,\psi_{c'\,\bk'+\bQ}(\br_\nu)\psi^*_{v'\bk'}(\br_\nu),\\
\langle cv\bk|W|c'v'\bk'\rangle &= \frac{1}{N_k}\sum_{\mu\nu}\psi^*_{c\,\bk+\bQ}(\br_\mu)\psi_{c'\,\bk'+\bQ}(\br_\mu)\,W_{\bk-\bk'}(\mu,\nu;0)\,\psi_{v\bk}(\br_\nu)\psi^*_{v'\bk'}(\br_\nu)
\end{aligned} \tag{1.2}
$$

Because $(\bk + \bQ) - (\bk' + \bQ) = \bk - \bk'$, the direct kernel $W$ depends only on grid momenta exactly as at $\bQ = 0$, whereas the exchange needs $V_\bQ$ at arbitrary off-grid $\bQ$. Exchange weights are $w_x = 2$ (scalar singlet), $1$ (spinor), and $0$ (triplet).

### <span class="n">1.2</span> Full BSE at finite Q {: #full }

With `full_bse = true`, excitations at $+\bQ$ couple to de-excitations at $-\bQ$ (electron at $\bk$, hole at $\bk+\bQ$):

$$
\begin{pmatrix} A(\bQ) & B(\bQ) \\ -B(\bQ)^\dagger & -\overline{A(-\bQ)} \end{pmatrix}\begin{pmatrix} X^S \\ Y^S \end{pmatrix} = \Omega_S(\bQ) \begin{pmatrix} X^S \\ Y^S \end{pmatrix} \tag{1.3}
$$

For $\bQ \ne 0$, $B \ne B^T$ and the spectrum is $\{\Omega_S(\bQ)\} \cup \{-\Omega_S(-\bQ)\}$; the solver returns the lowest roots of the $+\bQ$ branch provided the stability matrix is positive definite (`full_bse_instability`). Valence states at $\bk+\bQ$ come from the same H-transform pass as conduction states.

## <span class="n">2</span> Conduction states at k + Q {: #bands }

### <span class="n">2.1</span> H-transform, exact on-grid bypass, and QP energies {: #bands-ht }

<span id="bands-window"></span><span id="bands-qp"></span><span id="bands-gate"></span>Conduction states at shifted points $\{\bk+\bQ\}$ come from one in-memory H-transform ([htransform](../../utilities/htransform.md#how)):

$$
f(H)_{\bk+\bQ} = \sum_\bR e^{-2\pi i(\bk+\bQ)\cdot\bR} f(H)_\bR, \qquad \psi_{c\,\bk+\bQ}(\br_\mu) = \sum_\alpha c_c(\bk+\bQ)[\alpha]\,B_\alpha(\br_\mu) \tag{2.1}
$$

built over `[gw] nval`/`ncond` with $n_{\mathrm{guard}} = n_{\mathrm{cond}}^{\mathrm{gw}} - n_c$ conduction guard bands above the BSE window ($\ge 4$ recommended to suppress edge ringing). When every path $\bQ$ lies on the BSE $\bk$-grid within $10^{-8}$, LORRAX automatically bypasses the H-transform and obtains $\psi_{c,\bk+\bQ}$ by exact torus permutation of the stored grid states.

With `eqp_corrections = "eqp1.dat"`, unfolded diagonal QP energies replace mean-field energies on both holes at $\bk$ and $f(H)$, yielding interpolated $E^{\mathrm{QP}}_{c,\bk+\bQ}$ (full off-diagonal QSGW mixing requires a GW bundle built from `WFN_qp.h5`). At the first $\Gamma$ path point, interpolated states are verified against stored states ($\max|\Delta E_{c\bk}| < 0.05$ Ry, subspace $s_{\min} > 0.5$; warns above 20 meV).

## <span class="n">3</span> Exchange at Q {: #exchange }

### <span class="n">3.1</span> Long-range G = 0 term and routes {: #ex-g0 }

<span id="ex-routes"></span>At finite $\bQ$, the $\bG = 0$ term of $v(\bQ+\bG)$ is retained (BerkeleyGW's `energy_loss` convention), giving the non-analytic longitudinal–transverse splitting as $\bQ \to 0$. At $\Gamma$, the optical $\bq = 0$ tile with its cell-averaged head is used instead:

$$
V_\bQ(\mu,\nu) = \frac{1}{\Omega_{\mathrm{cell}}}\sum_\bG \zeta^*_{\bQ\mu}(\bG)\,v(\bQ+\bG)\,\zeta_{\bQ\nu}(\bG), \qquad V_{\Gamma}(\mu,\nu) = V_{\bq=0}(\mu,\nu) + \frac{v^{\mathrm{head}}}{\Omega_{\mathrm{cell}}}\,g_0^*(\mu)\,g_0(\nu) \tag{3.1}
$$

Each tile is Hermitized and indexed at $\bq = \mathrm{wrap}(+\bQ)$.

| `--vq-mode` | Method | Scope |
|---|---|---|
| `interp` | Tikhonov-filtered Gaussian split: real-space stencil for $V^{\mathrm{SR}}$ + per-$|G_z|$ polynomial form-factor model for $v^{\mathrm{LR}}(\mathbf{K}) = v(\mathbf{K})e^{-K^2/4\alpha^2}$ (`--alpha`, `--eps-tik`). | 2D slabs, with full-BZ or IBZ `zeta_q.h5` (paired with IBZ `V_qmunu`). |
| `refit` | Fresh per-$\bQ$ ISDF solve $\zeta'_\bQ = Z_\bQ C_\bQ^\dagger(C_\bQ C_\bQ^\dagger)^{-1}$ from H-transform states, contracted with the GW Coulomb kernel. | Any dimension (3D or 2D). |
| `ongrid` | Stored coarse tile $V_{\mathrm{wrap}(+\bQ)}$ with no interpolation or refit. | Path $\bQ$ on the coarse exchange grid. |

### <span class="n">3.2</span> Refit certification and mini-BZ head {: #ex-cert }

<span id="ex-head"></span>Before writing results under `refit`, LORRAX checks on-grid path tiles against stored tiles ($\lVert V^{\mathrm{refit}}_\bq - V_\bq\rVert / \lVert V_\bq\rVert \le 5\times 10^{-2}$ for `--refit-window zeta`) and re-solves every finite on-grid path point with the stored tile, requiring $\max_S|\Omega^{\mathrm{refit}}_S(\bQ) - \Omega^{\mathrm{stored}}_S(\bQ)| \le 0.01$ meV (`reference`) or $1.0$ meV (`visualization`). Any violation stops the run before writing files.

Under `interp` with `head_minibz_average = true`, the singular point value $v(\bQ+\bG^*)$ is removed from $V_\bQ$ and replaced by a rank-3 mini-BZ average built from exact `dipole.h5` matrix elements and the cell moment $M_{ab}(\bQ)$:

$$
K^{\mathrm{head}}_{cv\bk,\,c'v'\bk'} = \frac{w_x}{N_k}\, d^{a*}_{cv\bk}\,M_{ab}(\bQ)\,d^{b}_{c'v'\bk'} \tag{3.2}
$$

## <span class="n">4</span> Screened interaction W {: #screening }

<span id="w-grid"></span><span id="w-srlr"></span><span id="w-coarse"></span>On the native GW grid, $W_\bR = \mathrm{IFFT}_{\bq\to\bR}[W_\bq + \frac{w^{\mathrm{head}}}{\Omega_{\mathrm{cell}}}g_0^* g_0]$ is computed once and reused for the entire $\bQ$ scan.

### <span class="n">4.1</span> Fine-grid and sub-grid densification {: #w-fine }

Under `kgrid_fine` (or `--w-coarse-grid` / `[bse] qgrid`, which decimates $W$ to a sub-grid before densifying back), `srlr` builds $W_\bR^{\mathrm{fi}}$ **directly in real space** (using the unitary IFFT) from `W0_lr` ([Short- and long-range W](../../theory/w-range-splitting.md)):

$$
W_{\bR}^{\mathrm{fi}}(\mu,\nu) = \big[W^{\mathrm{SR}}\big]_{\bR}^{\mathrm{fi}}(\mu,\nu) + \mathrm{IFFT}_{\bq_{\mathrm{fi}}\to\bR}\!\big[w(|\bq_{\mathrm{fi}}|)\,W^{\mathrm{LR}}_{\bq_{\mathrm{fi}}}(\mu,\nu)\big] + \frac{h_{\mathrm{fi}}}{\Omega_{\mathrm{cell}}\sqrt{N_{k,\mathrm{fi}}}}\, g_0^*(\mu)\, g_0(\nu) \tag{4.1}
$$

eliminating the fine $\mathrm{FFT}\to\mathrm{IFFT}$ round-trip and allocating real `float64` when $\max|\mathrm{Im}|/\max|\mathrm{Re}| < 10^{-10}$. Downfolded bundles containing transported `W0_lr` work natively. Exchange tiles remain on the coarse GW grid, so `ongrid` and refit certification refer to the coarse grid.

## <span class="n">5</span> Path solver {: #solver }

<span id="solve-matvec"></span><span id="solve-path"></span><span id="solve-out"></span>Each $\bQ$ applies the matrix-free BSE product of [`bse.bse_jax`](../bse/theory.md#hx) with $\psi_{c,\bk+\bQ}$ and $V_\bQ$, using one compiled block Davidson solver across all path points:

- **$\bQ$-star deduplication:** When centroids are orbit-closed under crystal symmetry, only unique star representatives on the path are solved; symmetry-equivalent path rows inherit those exact eigenvalues.
- **Warm starting:** Along smooth segments in TDA Davidson, converged eigenvectors from $\bQ_{i-1}$ are transported onto $\bQ_i$ via the unitary polar projection of conduction Bloch overlaps $\langle\psi_{c',\bk+\bQ_i}|\psi_{c,\bk+\bQ_{i-1}}\rangle$, reducing iteration counts with identical residual tolerance.

Every $\bQ$ must converge below `davidson_tol_mev` before rank 0 writes `<prefix>.dat`, `<prefix>_continuum.dat`, and `<prefix>.png`.

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $\bQ$, $|cv\bk\rangle$ | Exciton momentum; hole in $v$ at $\bk$, electron in $c$ at $\bk+\bQ$ |
| $A(\bQ)$, $B(\bQ)$, $\Omega_S(\bQ)$ | Resonant/coupling blocks and finite-$\bQ$ exciton dispersion |
| $V_\bQ$, $W_\bR$, $W^{\mathrm{SR}}$, $W^{\mathrm{LR}}$ | Finite-$\bQ$ bare exchange, real-space static $W$, short-/long-range split |
| $B_\alpha$, $f(H)$, $\zeta'_\bQ$ | H-transform Galerkin basis, smoothed Hamiltonian, refitted ISDF vectors |
| $d^a_{cv\bk}$, $M_{ab}(\bQ)$ | Velocity dipoles and mini-BZ cell moment |

## References {: #refs }

1. M. Rohlfing and S. G. Louie, Phys. Rev. B 62, 4927 (2000).
2. M. Gatti and F. Sottile, Phys. Rev. B 88, 155113 (2013).
3. D. Y. Qiu, T. Cao, and S. G. Louie, Phys. Rev. Lett. 115, 176801 (2015).
4. A. Baldereschi and E. Tosatti, Phys. Rev. B 17, 4710 (1978).
5. J. Deslippe et al., Comput. Phys. Commun. 183, 1269 (2012).
6. J. Lu and L. Ying, J. Comput. Phys. 302, 329 (2015).
