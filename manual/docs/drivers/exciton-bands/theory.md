---
driver: exciton-bands
page: theory
---

# Theory

`lorrax exciton-bands` Equations evaluated along a finite-momentum exciton dispersion path.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="theory"></div>

An exciton of finite center-of-mass momentum $\bQ$ binds a hole at $\bk$ to an electron at $\bk+\bQ$, tracing out exciton dispersion curves $\Omega_S(\bQ)$ across the Brillouin zone. In standard plane-wave BSE, computing each $\bQ$ along a high-symmetry path typically demands separate shifted DFT calculations and rebuilt interaction kernels. LORRAX exploits a direct kinematic cancellation: the momentum transfer in the direct electron–hole attraction is $(\bk+\bQ)-(\bk'+\bQ)=\bk-\bk'$, completely independent of $\bQ$. As a result, the static screened interaction $W$ is identical along the entire $\bQ$-path; only the shifted conduction orbitals $\psi_{c,\bk+\bQ}$—obtained in memory via the H-transform with no shifted DFT runs—and the off-grid bare exchange $V_\bQ$ change with $\bQ$.

## Finite-Q Bethe–Salpeter equation {: #bse-q }

<span id="ham"></span>In the finite-$\bQ$ pair basis $|cv\bk\rangle=|v\bk,c\,\bk+\bQ\rangle$, the Tamm–Dancoff eigenproblem is

$$
\langle cv\bk|H_\bQ|c'v'\bk'\rangle = \big(E^{\mathrm{QP}}_{c\,\bk+\bQ}-E^{\mathrm{QP}}_{v\bk}\big)\delta_{cc'}\delta_{vv'}\delta_{\bk\bk'} + \langle cv\bk|V_\bQ-W|c'v'\bk'\rangle, \quad H_\bQ A^{S\bQ}=\Omega_S(\bQ)A^{S\bQ}.
$$

<span id="kernels"></span>Represented on the $N_\mu$ real-space ISDF interpolation points $\br_\mu$, both interaction kernels factorize just as at $\bQ=0$:

$$
\begin{aligned}
\langle cv\bk|V_\bQ|c'v'\bk'\rangle &= \frac{w_x}{N_k}\sum_{\mu\nu}\psi^*_{c\,\bk+\bQ}(\br_\mu)\psi_{v\bk}(\br_\mu)V_\bQ(\mu,\nu)\psi_{c'\,\bk'+\bQ}(\br_\nu)\psi^*_{v'\bk'}(\br_\nu),\\
\langle cv\bk|W|c'v'\bk'\rangle &= \frac{1}{N_k}\sum_{\mu\nu}\psi^*_{c\,\bk+\bQ}(\br_\mu)\psi_{c'\,\bk'+\bQ}(\br_\mu)W_{\bk-\bk'}(\mu,\nu;0)\psi_{v\bk}(\br_\nu)\psi^*_{v'\bk'}(\br_\nu),
\end{aligned}
$$

with $w_x=2$ (singlets), $1$ (spinors), or $0$ (triplets). Just as in the optical solver ([BSE theory](../bse/theory.md#hx)), LORRAX never materializes $H_\bQ$: it applies $V_\bQ$ as a low-rank sum over the $N_\mu$ points and applies $W$ via an $O(N_k\log N_k)$ lattice FFT convolution against the $\bQ$-independent real-space matrix $W_\bR(\mu,\nu)$. Because $(\bk+\bQ)-(\bk'+\bQ)=\bk-\bk'$ always stays on the fixed BSE difference grid, static $W_\bR$ is built once for the whole path, while bare exchange requires the off-grid matrix $V_\bQ$.

<span id="full"></span>With `full_bse = true`, $+\bQ$ excitations couple to $-\bQ$ de-excitations:

$$
\begin{pmatrix}A(\bQ)&B(\bQ)\\-B(\bQ)^\dagger&-\overline{A(-\bQ)}\end{pmatrix}\begin{pmatrix}X^S\\Y^S\end{pmatrix}=\Omega_S(\bQ)\begin{pmatrix}X^S\\Y^S\end{pmatrix}.
$$

Since $B(\bQ)\neq B(\bQ)^T$ at general $\bQ$, eigenvalues form $\{\Omega_S(\bQ)\}\cup\{-\Omega_S(-\bQ)\}$ rather than exact $\pm\Omega$ pairs. Structure-preserving Davidson extracts the $+\bQ$ branch using $\psi_{v,\bk+\bQ}$ from the same H-transform pass.

<span id="path"></span>Along a user-defined `qpath`, each segment steps uniformly between crystal corners $\bQ_i$ and $\bQ_{i+1}$ using $n_i\leftarrow\max(n_i,n_{\mathrm{floor}})$ (`--q-per-segment`), accumulating Cartesian arc length $s$ (bohr⁻¹) for plotting $\Omega_S(s)$.

## Shifted Bloch states at k + Q {: #bands }

<span id="bands-ht"></span>Interpolating Bloch states off the coarse $\bk$-grid normally struggles with sharp upper-band cutoffs, which create kinks at band crossings and cause Fourier ringing. The [H-transform](../../utilities/bands.md#how) avoids Wannier disentanglement by passing the coarse Hamiltonian through a smooth spectral filter $f(H)$ that stays linear ($f'(E)=1$) across the active bands and tapers smoothly to zero over a few high-energy guard bands. LORRAX constructs the $\bk$-independent nodal basis $B_\alpha(\br_\mu)$ and real-space filtered Hamiltonian $f(H)_\bR$ once, Fourier-interpolates $f(H)_{\bk+\bQ}=\sum_\bR e^{-2\pi i(\bk+\bQ)\cdot\bR}f(H)_\bR$ at each $\bQ$, and diagonalizes it to obtain both $\psi_{c,\bk+\bQ}(\br_\mu)$ and $E^{\mathrm{QP}}_{c,\bk+\bQ}$.

<span id="bands-window"></span>Accurate interpolation demands **all valence bands** from band 1 (keeping the occupied projector smooth across $\bk$) plus at least four **protecting conduction bands** above `[bse] ncond` to absorb the upper $f'(E)\to 0$ shoulder and prevent 100–1000 meV ringing. All-on-grid paths bypass the H-transform by exact periodic $\bk$-grid permutation. <span id="bands-qp"></span>Diagonal `eqp1.dat` shifts enter $f(H)$ directly (rotated QSGW states require a `WFN_qp.h5` GW bundle). <span id="bands-gate"></span>At $\Gamma$, LORRAX verifies interpolation fidelity by checking $\max|\Delta E_{c\bk}|<0.05$ Ry and minimum conduction-subspace overlap $s_{\min}>0.5$.

## Bare exchange at finite Q {: #exchange }

<span id="ex-g0"></span><span id="ex-head"></span>Unlike the purely transverse $\bQ=0$ optical limit, finite-$\bQ$ exchange retains the macroscopic $\bG=0$ Coulomb component $v(\bQ+\bG)$ (BerkeleyGW's `energy_loss` convention), capturing non-analytic longitudinal–transverse splitting as $\bQ\to 0$ ([q → 0 head](../../theory/q0-head.md)). Exactly at $\Gamma$, LORRAX uses the optical tile $V_\Gamma=V_{\bq=0}+(v^{\mathrm{head}}/\Omega_{\mathrm{cell}})g_0^*g_0$ with $g_0(\mu)=\zeta_{\bq=0,\mu}(\mathbf 0)$; every off-grid tile is Hermitized at $\bq=\bQ\bmod\bG$.

<span id="ex-routes"></span><span id="ex-cert"></span>Because the parent GW run stores $V_\bq$ only on the coarse $\bq$-grid inside `tmp/interactions.h5` (without requiring `tmp/zeta.h5`), LORRAX obtains off-grid $V_\bQ$ via one of three `--vq-mode` strategies—splitting and interpolating coarse $V_\bq$ analytically (`interp`), refitting ISDF pair vectors directly at each $\bQ$ (`refit`), or looking up coarse tiles directly (`ongrid`):

- **`interp` (2D slabs):** Splits the 2D bare Coulomb interaction into a smooth short-range real-space stencil $V^{\mathrm{SR}}$ plus an analytical long-range model built from embedded low-$|G_z|$ shells (`zeta_vq_lr`) with Tikhonov filtering. Setting `head_minibz_average = true` replaces singular $v(\bQ+\bG^*)$ with the `onebody.h5` (`/dipole`) rank-3 mini-BZ tensor.
- **`refit` (3D or 2D):** Re-solves the ISDF pair fit $\zeta'_\bQ=Z_\bQ C_\bQ^\dagger(C_\bQ C_\bQ^\dagger)^{-1}$ at each $\bQ$ and contracts it with the GW Coulomb kernel. On-grid points are certified automatically before writing (a 5% tile gate under `zeta`, and an on-grid eigenvalue check within `0.01` meV in `reference` mode or `1.0` meV in `visualization` mode).
- **`ongrid`:** Uses stored coarse $V_{\bQ\bmod\bG}$ tiles directly when every path point lies on the GW grid.

## Screening and path solver {: #screening }

<span id="w-grid"></span><span id="w-srlr"></span><span id="w-coarse"></span><span id="w-fine"></span>Static $W_\bR(\mu,\nu)$ is assembled once before the $\bQ$-loop from `tmp/interactions.h5` (or a downfolded [`lorrax downfold`](../../utilities/downfold.md) bundle), using direct real-space range splitting under `kgrid_fine` or `--w-coarse-grid` ([W range splitting](../../theory/w-range-splitting.md)). <span id="solver"></span><span id="solve-matvec"></span><span id="solve-path"></span><span id="solve-out"></span>Across all $\bQ$, one compiled block Davidson engine applies the matrix-free BSE action ([BSE theory](../bse/theory.md#hx)) with fused factorized exchange, accelerated by $\bQ$-star deduplication and unitary polar-projection warm starts between neighboring points.

## References {: #refs }

1. Rohlfing & Louie, *Phys. Rev. B* **62**, 4927 (2000).
2. Gatti & Sottile, *Phys. Rev. B* **88**, 155113 (2013).
3. Qiu, Cao & Louie, *Phys. Rev. Lett.* **115**, 176801 (2015).
4. Baldereschi & Tosatti, *Phys. Rev. B* **17**, 4710 (1978).
5. Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
6. Lu & Ying, *J. Comput. Phys.* **302**, 329 (2015).
