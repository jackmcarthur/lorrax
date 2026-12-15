---
driver: exciton-bands
page: theory
---

# Theory

`bse.exciton_bands` Equations evaluated along a finite-momentum exciton path.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="theory"></div>

An exciton with finite center-of-mass momentum $\bQ$ pairs a hole at $\bk$ with an electron at $\bk + \bQ$. Rather than running a separate shifted DFT calculation for every momentum along a dispersion path, `bse.exciton_bands` obtains the shifted Bloch states in memory by H-transform interpolation, constructs the finite-$\bQ$ bare exchange $V_\bQ$, reuses the grid static screening $W$, and solves the Bethe–Salpeter eigenproblem at each path point with a single compiled Davidson solver.

## The finite-Q Bethe–Salpeter equation {: #bse-q }

<span id="path"></span>The input `qpath` lists path corners $\bQ_0, \dots, \bQ_m$ in crystal coordinates together with per-segment point counts $n_i$, raised to the floor `--q-per-segment` ($n_i \leftarrow \max(n_i, n_{\mathrm{floor}})$). Each segment steps uniformly from $\bQ_i$ to $\bQ_{i+1}$ via $\bQ_{i,t} = (1 - t/n_i)\bQ_i + (t/n_i)\bQ_{i+1}$ for $t = 1, \dots, n_i$, and the path coordinate $s$ accumulates the Cartesian arc length in bohr⁻¹.

<span id="ham"></span><span id="kernels"></span>In the pair basis $|cv\bk\rangle = |v\bk,\,c\,\bk+\bQ\rangle$, where the electron leg receives the shift $\bQ$, the Tamm–Dancoff Hamiltonian is

$$
\langle cv\bk|H_\bQ|c'v'\bk'\rangle = \big(E^{\mathrm{QP}}_{c\,\bk+\bQ} - E^{\mathrm{QP}}_{v\bk}\big)\,\delta_{cc'}\delta_{vv'}\delta_{\bk\bk'} + \langle cv\bk|V_\bQ - W|c'v'\bk'\rangle, \qquad H_\bQ A^{S\bQ} = \Omega_S(\bQ)\,A^{S\bQ}.
$$

In the ISDF basis at centroids $\br_\mu$, the bare exchange and screened direct matrix elements are

$$
\begin{aligned}
\langle cv\bk|V_\bQ|c'v'\bk'\rangle &= \frac{w_x}{N_k}\sum_{\mu\nu}\psi^*_{c\,\bk+\bQ}(\br_\mu)\psi_{v\bk}(\br_\mu)\,V_\bQ(\mu,\nu)\,\psi_{c'\,\bk'+\bQ}(\br_\nu)\psi^*_{v'\bk'}(\br_\nu),\\
\langle cv\bk|W|c'v'\bk'\rangle &= \frac{1}{N_k}\sum_{\mu\nu}\psi^*_{c\,\bk+\bQ}(\br_\mu)\psi_{c'\,\bk'+\bQ}(\br_\mu)\,W_{\bk-\bk'}(\mu,\nu;0)\,\psi_{v\bk}(\br_\nu)\psi^*_{v'\bk'}(\br_\nu),
\end{aligned}
$$

with spinor indices summed implicitly and exchange weight $w_x = 2$ for spin-restricted singlets, $1$ for spinors, and $0$ for triplets. Because the electron pair has momentum transfer $(\bk + \bQ) - (\bk' + \bQ) = \bk - \bk'$, matching the hole pair, static $W$ enters only at grid momenta just as at $\bQ = 0$. The exchange kernel, by contrast, requires $V_\bQ$ at every off-grid momentum along the path.

<span id="full"></span>When `full_bse = true`, excitations at $+\bQ$ couple to de-excitations at $-\bQ$ (which place the electron at $\bk$ and the hole at $\bk + \bQ$):

$$
\begin{pmatrix} A(\bQ) & B(\bQ) \\ -B(\bQ)^\dagger & -\overline{A(-\bQ)} \end{pmatrix}\begin{pmatrix} X^S \\ Y^S \end{pmatrix} = \Omega_S(\bQ) \begin{pmatrix} X^S \\ Y^S \end{pmatrix}.
$$

At finite $\bQ$, the coupling block $B(\bQ)$ is no longer complex-symmetric, so the spectrum forms $\{\Omega_S(\bQ)\} \cup \{-\Omega_S(-\bQ)\}$ rather than $\pm\Omega$ pairs. Provided the stability matrix is positive definite (`full_bse_instability`), the structure-preserving block Davidson solver returns the lowest roots of the $+\bQ$ branch; valence states at $\bk + \bQ$ needed for the lower-right block come from the same H-transform pass as the conduction states.

## Shifted conduction states at k + Q {: #bands }

<span id="bands-ht"></span><span id="bands-window"></span>Conduction states at the $N_k \times N_Q$ shifted points $\{\bk + \bQ\}$ are generated in memory by a single H-transform over the coarse GW wavefunctions ([htransform](../../utilities/htransform.md#how)). LORRAX constructs the nodal Galerkin basis $B_\alpha(\br_\mu)$ and the smoothed Hamiltonian $f(H)$ once on the coarse grid, Fourier-interpolates $f(H)$ to each $\bk + \bQ$, and diagonalizes it to obtain both the shifted wavefunctions and band energies:

$$
f(H)_{\bk+\bQ} = \sum_\bR e^{-2\pi i(\bk+\bQ)\cdot\bR} f(H)_\bR, \qquad \psi_{c\,\bk+\bQ}(\br_\mu) = \sum_\alpha c_c(\bk+\bQ)[\alpha]\,B_\alpha(\br_\mu).
$$

The smoothed Hamiltonian spans the GW band window (`[gw] nval` and `ncond`), leaving $n_{\mathrm{guard}} = n_{\mathrm{cond}}^{\mathrm{gw}} - n_c$ conduction guard bands above the active BSE conduction states. Keeping at least four guard bands prevents edge ringing off the grid (a narrow conduction-only window can ring by 100–1000 meV), while more than 16 widens the basis with little gain. Whenever every $\bQ$ on the path already lies on the BSE $\bk$-grid (within $10^{-8}$), LORRAX bypasses the H-transform automatically and obtains $\psi_{c,\bk+\bQ}$ by exact periodic permutation of the stored grid states.

<span id="bands-qp"></span>When `eqp_corrections` points to `eqp1.dat`, LORRAX unfolds the diagonal quasiparticle energies by symmetry and applies them both to the holes at $\bk$ and to $f(H)$, so $E^{\mathrm{QP}}_{c,\bk+\bQ}$ is an interpolated quasiparticle band. Off-diagonal QSGW state mixing is not applied through `qp_wfn_rotations.h5`; a full QSGW exciton dispersion requires a GW restart bundle built directly from `WFN_qp.h5`.

<span id="bands-gate"></span>At the first path point on $\Gamma$, every $\bk + \bQ$ lies on the stored grid, so LORRAX checks the interpolated conduction states against the stored ones before proceeding. The run requires $\max|\Delta E_{c\bk}| < 0.05$ Ry (warning above 20 meV) and a minimum conduction-subspace overlap singular value $s_{\min} > 0.5$. Keep in mind that agreement on the grid is a necessary sanity check rather than proof of interpolation accuracy midway between grid points.

## Bare exchange at finite Q {: #exchange }

<span id="ex-g0"></span>At finite $\bQ$, LORRAX retains the $\bG = 0$ term of the bare Coulomb potential $v(\bQ + \bG)$, matching BerkeleyGW's `energy_loss` convention and producing the physical non-analytic longitudinal–transverse splitting as $\bQ \to 0$ ([q → 0 head](../../theory/q0-head.md)). At $\Gamma$, LORRAX instead uses the optical $\bq = 0$ tile with its cell-averaged head $v^{\mathrm{head}}$:

$$
V_\bQ(\mu,\nu) = \frac{1}{\Omega_{\mathrm{cell}}}\sum_\bG \zeta^*_{\bQ\mu}(\bG)\,v(\bQ+\bG)\,\zeta_{\bQ\nu}(\bG), \qquad
V_{\Gamma}(\mu,\nu) = V_{\bq=0}(\mu,\nu) + \frac{v^{\mathrm{head}}}{\Omega_{\mathrm{cell}}}\,g_0^*(\mu)\,g_0(\nu),
$$

where $g_0(\mu) = \zeta_{\bq=0,\mu}(\bG = 0)$. Every exchange tile is Hermitized as $\tfrac{1}{2}(V_\bQ + V_\bQ^\dagger)$ and indexed at $\bq = \bQ \bmod \bG$.

<span id="ex-routes"></span>Three `--vq-mode` routes supply $V_\bQ$ along the path:

| `--vq-mode` | Method | Scope |
|---|---|---|
| `interp` | Tikhonov-filtered Gaussian split: real-space stencil for $V^{\mathrm{SR}}$ plus a per-$|G_z|$ polynomial form-factor model for $v^{\mathrm{LR}}(\mathbf{K}) = v(\mathbf{K})e^{-K^2/4\alpha^2}$ (`--alpha`, `--eps-tik`). | 2D slabs, reading full-BZ or IBZ `zeta_q.h5` (paired with IBZ `V_qmunu`). |
| `refit` | Fresh per-$\bQ$ ISDF fit $\zeta'_\bQ = Z_\bQ C_\bQ^\dagger(C_\bQ C_\bQ^\dagger)^{-1}$ from the H-transform states, contracted with the GW Coulomb kernel. | Any dimensionality (3D bulk or 2D slab). |
| `ongrid` | Stored coarse tile $V_{\bQ \bmod \bG}$ directly, with no interpolation or refit. | Path momenta lying on the coarse exchange grid. |

<span id="ex-cert"></span>Before writing results under `refit`, LORRAX certifies the refitted tiles against the stored GW tiles. Under `--refit-window zeta`, where $\zeta'_\bQ$ matches the GW fit window, on-grid tiles must agree within $\lVert V^{\mathrm{refit}}_\bq - V_\bq\rVert / \lVert V_\bq\rVert \le 5 \times 10^{-2}$. In both `--refit-window` modes, LORRAX re-solves every finite on-grid path point at a tightened tolerance using the stored $V_\bQ$ tile, checking that $\max_S|\Omega^{\mathrm{refit}}_S(\bQ) - \Omega^{\mathrm{stored}}_S(\bQ)|$ stays within `0.01` meV for `reference` grade or `1.0` meV for `visualization` grade. Any failure halts the run before writing output files.

<span id="ex-head"></span>On the `interp` route with `head_minibz_average = true`, LORRAX removes the singular point value $v(\bQ + \bG^*)$ nearest $\bQ$ from $V_\bQ$ and replaces it with a rank-3 mini-BZ average constructed from exact `dipole.h5` velocity dipoles $d^a_{cv\bk}$ and the cell moment $M_{ab}(\bQ)$:

$$
K^{\mathrm{head}}_{cv\bk,\,c'v'\bk'} = \frac{w_x}{N_k}\, d^{a*}_{cv\bk}\,M_{ab}(\bQ)\,d^{b}_{c'v'\bk'}.
$$

Because those dipoles are exact plane-wave matrix elements rather than ISDF-reconstructed ones, a calculation with `head_minibz_average = true` is not bit-comparable to one without it.

## Static screened interaction W {: #screening }

<span id="w-grid"></span><span id="w-srlr"></span><span id="w-coarse"></span>Because static $W$ depends only on grid momentum transfers $\bk - \bk'$, LORRAX builds the real-space interaction $W_\bR(\mu,\nu)$ once before the $\bQ$ loop and reuses it across the entire path. On the native coarse GW grid, $W_\bR$ is simply the inverse FFT of $W_\bq(\mu,\nu;0)$ with the cell-averaged $\Gamma$ head injected.

<span id="w-fine"></span>When `kgrid_fine` is set, or when `--w-coarse-grid` or `[bse] qgrid` decimates $W$ to a sub-grid to test coarse-screening accuracy, LORRAX uses `srlr` range splitting from `W0_lr` to separate the smooth short-range remainder $W^{\mathrm{SR}}$ from the singular long-range part $W^{\mathrm{LR}}$ ([Short- and long-range W](../../theory/w-range-splitting.md)). Just as in the optical BSE, $W_\bR^{\mathrm{fi}}$ is assembled directly in real space using unitary FFT normalization $1/\sqrt{N_{k,\mathrm{fi}}}$:

$$
W_{\bR}^{\mathrm{fi}}(\mu,\nu) = \big[W^{\mathrm{SR}}\big]_{\bR}^{\mathrm{fi}}(\mu,\nu) + \mathrm{IFFT}_{\bq_{\mathrm{fi}}\to\bR}\!\big[w(|\bq_{\mathrm{fi}}|)\,W^{\mathrm{LR}}_{\bq_{\mathrm{fi}}}(\mu,\nu)\big] + \frac{h_{\mathrm{fi}}}{\Omega_{\mathrm{cell}}\sqrt{N_{k,\mathrm{fi}}}}\, g_0^*(\mu)\, g_0(\nu).
$$

This eliminates the fine $\mathrm{FFT}\to\mathrm{IFFT}$ round-trip and runs natively on downfolded bundles whose `W0_lr` channels were transported by [`gw.downfold_cli`](../../utilities/downfold.md); if a legacy downfolded bundle lacks `W0_lr`, the run stops cleanly with an error. Note that bare exchange tiles remain on the coarse GW grid, so `ongrid` and refit certification always reference the coarse grid.

## Solving along the path {: #solver }

<span id="solve-matvec"></span><span id="solve-path"></span><span id="solve-out"></span>At each momentum $\bQ$, LORRAX applies the matrix-free BSE action of [`bse.bse_jax`](../bse/theory.md#hx) with $\psi_{c,\bk+\bQ}$ in the conduction leg and $V_\bQ$ in place of $V_{\bq=0}$. A single compiled block Davidson solver (or structure-preserving paired Davidson under `full_bse = true`) handles every point along the path and every refit certification check, so changing the number of path points does not recompile the solver.

Two optimizations speed up dense paths without altering the final eigenvalues:

- **$\bQ$-star deduplication.** When the ISDF centroids are closed under the crystal space group, LORRAX solves only one representative from each symmetry star along the path and copies the converged eigenvalues to symmetry-equivalent path rows.
- **Unitary warm starts.** Along smooth segments in TDA Davidson, converged eigenvectors from $\bQ_{i-1}$ are transported onto $\bQ_i$ using the unitary polar projection of the conduction Bloch overlaps $\langle\psi_{c',\bk+\bQ_i}|\psi_{c,\bk+\bQ_{i-1}}\rangle$, cutting iteration counts while keeping the exact same `davidson_tol_mev` convergence criterion.

Every momentum along the path must converge below `davidson_tol_mev` before rank 0 writes `<prefix>.dat`, `<prefix>_continuum.dat`, and `<prefix>.png`.

## References {: #refs }

1. M. Rohlfing and S. G. Louie, *Phys. Rev. B* **62**, 4927 (2000).
2. M. Gatti and F. Sottile, *Phys. Rev. B* **88**, 155113 (2013).
3. D. Y. Qiu, T. Cao, and S. G. Louie, *Phys. Rev. Lett.* **115**, 176801 (2015).
4. A. Baldereschi and E. Tosatti, *Phys. Rev. B* **17**, 4710 (1978).
5. J. Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
6. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015).
