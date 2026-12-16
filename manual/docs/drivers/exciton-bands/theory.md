---
driver: exciton-bands
page: theory
---

# Theory

`bse.exciton_bands` Equations along a finite-momentum exciton path.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="theory"></div>

An exciton of center-of-mass momentum $\bQ$ pairs a hole at $\bk$ with an electron at $\bk+\bQ$. Rather than running shifted DFT calculations, `lorrax exciton-bands` interpolates $\psi_{c,\bk+\bQ}$ in memory via the H-transform and builds off-grid $V_\bQ$ directly from `tmp/interactions.h5` (or `downfold/tmp/interactions.h5`) without `tmp/zeta.h5`. Static $W$ is reused across the path under one compiled Davidson solver.

## Finite-Q Bethe–Salpeter equation {: #bse-q }

<span id="path"></span><span id="ham"></span><span id="kernels"></span>Each `qpath` segment steps uniformly between crystal corners $\bQ_i$ and $\bQ_{i+1}$ using $n_i\leftarrow\max(n_i,n_{\mathrm{floor}})$ (`--q-per-segment`), accumulating Cartesian arc length $s$ (bohr⁻¹). In the pair basis $|cv\bk\rangle=|v\bk,c\,\bk+\bQ\rangle$, the Tamm–Dancoff eigenproblem is

$$
\langle cv\bk|H_\bQ|c'v'\bk'\rangle = \big(E^{\mathrm{QP}}_{c\,\bk+\bQ}-E^{\mathrm{QP}}_{v\bk}\big)\delta_{cc'}\delta_{vv'}\delta_{\bk\bk'} + \langle cv\bk|V_\bQ-W|c'v'\bk'\rangle, \quad H_\bQ A^{S\bQ}=\Omega_S(\bQ)A^{S\bQ}.
$$

At ISDF interpolation points $\br_\mu$,

$$
\begin{aligned}
\langle cv\bk|V_\bQ|c'v'\bk'\rangle &= \frac{w_x}{N_k}\sum_{\mu\nu}\psi^*_{c\,\bk+\bQ}(\br_\mu)\psi_{v\bk}(\br_\mu)V_\bQ(\mu,\nu)\psi_{c'\,\bk'+\bQ}(\br_\nu)\psi^*_{v'\bk'}(\br_\nu),\\
\langle cv\bk|W|c'v'\bk'\rangle &= \frac{1}{N_k}\sum_{\mu\nu}\psi^*_{c\,\bk+\bQ}(\br_\mu)\psi_{c'\,\bk'+\bQ}(\br_\mu)W_{\bk-\bk'}(\mu,\nu;0)\psi_{v\bk}(\br_\nu)\psi^*_{v'\bk'}(\br_\nu),
\end{aligned}
$$

with $w_x=2$ (singlets), $1$ (spinors), or $0$ (triplets). Because $(\bk+\bQ)-(\bk'+\bQ)=\bk-\bk'$ stays on the BSE grid, static $W$ is $\bQ$-independent, whereas bare exchange requires off-grid $V_\bQ$.

<span id="full"></span>With `full_bse = true`, $+\bQ$ excitations couple to $-\bQ$ de-excitations:

$$
\begin{pmatrix}A(\bQ)&B(\bQ)\\-B(\bQ)^\dagger&-\overline{A(-\bQ)}\end{pmatrix}\begin{pmatrix}X^S\\Y^S\end{pmatrix}=\Omega_S(\bQ)\begin{pmatrix}X^S\\Y^S\end{pmatrix}.
$$

Since $B(\bQ)\neq B(\bQ)^T$, roots form $\{\Omega_S(\bQ)\}\cup\{-\Omega_S(-\bQ)\}$ rather than $\pm\Omega$ pairs. Structure-preserving Davidson extracts the $+\bQ$ branch using $\psi_{v,\bk+\bQ}$ from the same H-transform pass.

## Shifted Bloch states at k + Q {: #bands }

<span id="bands-ht"></span><span id="bands-window"></span><span id="bands-qp"></span><span id="bands-gate"></span>LORRAX builds the nodal basis $B_\alpha(\br_\mu)$ and smoothed $f(H)_\bR$ once ([htransform](../../utilities/htransform.md#how)), Fourier-interpolates $f(H)_{\bk+\bQ}=\sum_\bR e^{-2\pi i(\bk+\bQ)\cdot\bR}f(H)_\bR$, and diagonalizes it for $\psi_{c,\bk+\bQ}$ and $E^{\mathrm{QP}}_{c,\bk+\bQ}$. Accurate interpolation demands **all valence bands** from band 1 (smooth occupied projector) plus at least four **protecting conduction bands** above `[bse] ncond` to absorb the upper $f'(E)\to 0$ shoulder and prevent 100–1000 meV ringing. All-on-grid paths bypass H-transform by exact periodic permutation.

Diagonal `eqp1.dat` shifts enter $f(H)$ directly (rotated QSGW states require a `WFN_qp.h5` GW bundle). At $\Gamma$, LORRAX checks $\max|\Delta E_{c\bk}|<0.05$ Ry and conduction overlap $s_{\min}>0.5$.

## Bare exchange at finite Q {: #exchange }

<span id="ex-g0"></span><span id="ex-routes"></span><span id="ex-cert"></span><span id="ex-head"></span>Finite $\bQ$ retains the $\bG=0$ Coulomb component $v(\bQ+\bG)$ (BerkeleyGW `energy_loss`), capturing non-analytic longitudinal–transverse splitting as $\bQ\to 0$ ([q → 0 head](../../theory/q0-head.md)). At $\Gamma$, LORRAX uses the optical tile $V_\Gamma=V_{\bq=0}+(v^{\mathrm{head}}/\Omega_{\mathrm{cell}})g_0^*g_0$ with $g_0(\mu)=\zeta_{\bq=0,\mu}(\mathbf 0)$; every tile is Hermitized at $\bq=\bQ\bmod\bG$. Three `--vq-mode` routes read `tmp/interactions.h5` directly:

- **`interp` (2D slabs):** Gaussian split pairing a real-space $V^{\mathrm{SR}}$ stencil with a Tikhonov-filtered per-$|G_z|$ model from embedded `zeta_vq_lr`. Setting `head_minibz_average = true` replaces singular $v(\bQ+\bG^*)$ with the `onebody.h5` (`/dipole`) rank-3 mini-BZ tensor.
- **`refit` (3D or 2D):** Per-$\bQ$ ISDF refit $\zeta'_\bQ=Z_\bQ C_\bQ^\dagger(C_\bQ C_\bQ^\dagger)^{-1}$ contracted with the GW Coulomb kernel, certified on-grid before writing (5% tile gate under `zeta`; on-grid eigenvalue check within `0.01` meV `reference` or `1.0` meV `visualization`).
- **`ongrid`:** Stored coarse $V_{\bQ\bmod\bG}$ directly.

## Screening and path solver {: #screening }

<span id="w-grid"></span><span id="w-srlr"></span><span id="w-coarse"></span><span id="w-fine"></span><span id="solver"></span><span id="solve-matvec"></span><span id="solve-path"></span><span id="solve-out"></span>Static $W_\bR(\mu,\nu)$ is assembled once before the $\bQ$ loop—using direct real-space range splitting from `W0_lr` under `kgrid_fine` or `--w-coarse-grid` ([W range splitting](../../theory/w-range-splitting.md))—and works directly on [`lorrax downfold`](../../utilities/downfold.md) bundles. One compiled block Davidson engine applies the matrix-free BSE action ([BSE theory](../bse/theory.md#hx)) with fused factorized exchange across all $\bQ$, accelerated by $\bQ$-star deduplication and unitary polar-projection warm starts.

## References {: #refs }

1. Rohlfing & Louie, *Phys. Rev. B* **62**, 4927 (2000).
2. Gatti & Sottile, *Phys. Rev. B* **88**, 155113 (2013).
3. Qiu, Cao & Louie, *Phys. Rev. Lett.* **115**, 176801 (2015).
4. Baldereschi & Tosatti, *Phys. Rev. B* **17**, 4710 (1978).
5. Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
6. Lu & Ying, *J. Comput. Phys.* **302**, 329 (2015).
