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

<span id="ham"></span>In the finite-$\bQ$ pair basis $|cv\bk\rangle=|v\bk,c\,\bk+\bQ\rangle$, the Tamm–Dancoff eigenproblem is [1, 2]

$$
\begin{aligned}
\langle cv\bk|H_\bQ|c'v'\bk'\rangle &= \big(E^{\mathrm{QP}}_{c\,\bk+\bQ}-E^{\mathrm{QP}}_{v\bk}\big)\delta_{cc'}\delta_{vv'}\delta_{\bk\bk'} \\
&\quad + \langle cv\bk|V_\bQ-W|c'v'\bk'\rangle, \\
H_\bQ A^{S\bQ} &= \Omega_S(\bQ)A^{S\bQ}.
\end{aligned}
$$

<span id="kernels"></span>Represented on the $N_\mu$ real-space ISDF interpolation points $\br_\mu$ [5], both interaction kernels factorize just as at $\bQ=0$:

$$
\begin{aligned}
\langle cv\bk|V_\bQ|c'v'\bk'\rangle &= \frac{w_x}{N_k}\sum_{\mu\nu}\psi^*_{c\,\bk+\bQ}(\br_\mu)\psi_{v\bk}(\br_\mu) \\
&\qquad\qquad\times V_\bQ(\mu,\nu)\,\psi_{c'\,\bk'+\bQ}(\br_\nu)\psi^*_{v'\bk'}(\br_\nu), \\
\langle cv\bk|W|c'v'\bk'\rangle &= \frac{1}{N_k}\sum_{\mu\nu}\psi^*_{c\,\bk+\bQ}(\br_\mu)\psi_{c'\,\bk'+\bQ}(\br_\mu) \\
&\qquad\qquad\times W_{\bk-\bk'}(\mu,\nu;0)\,\psi_{v\bk}(\br_\nu)\psi^*_{v'\bk'}(\br_\nu),
\end{aligned}
$$

with $w_x=2$ (singlets), $1$ (spinors), or $0$ (triplets). Just as in the optical solver ([BSE theory](../bse/theory.md#hx)), LORRAX never materializes $H_\bQ$: it applies $V_\bQ$ as a low-rank sum over the $N_\mu$ points and applies $W$ via an $O(N_k\log N_k)$ lattice FFT convolution against the $\bQ$-independent real-space matrix $W_\bR(\mu,\nu)$. Because $(\bk+\bQ)-(\bk'+\bQ)=\bk-\bk'$ always stays on the fixed BSE difference grid, static $W_\bR$ is built once for the whole path, while bare exchange requires the off-grid matrix $V_\bQ$.

<span id="full"></span>With `full_bse = true`, $+\bQ$ excitations couple to $-\bQ$ de-excitations:

$$
\begin{pmatrix}A(\bQ)&B(\bQ)\\-B(\bQ)^\dagger&-A^*(-\bQ)\end{pmatrix}\begin{pmatrix}X^S\\Y^S\end{pmatrix}=\Omega_S(\bQ)\begin{pmatrix}X^S\\Y^S\end{pmatrix}.
$$

Since $B(\bQ)\neq B(\bQ)^T$ at general $\bQ$, eigenvalues form $\{\Omega_S(\bQ)\}\cup\{-\Omega_S(-\bQ)\}$ rather than exact $\pm\Omega$ pairs. Structure-preserving Davidson extracts the $+\bQ$ branch using $\psi_{v,\bk+\bQ}$ from the same H-transform pass.

<span id="path"></span>Along a user-defined `qpath`, each segment steps uniformly between high-symmetry path vertices $\bQ_i$ and $\bQ_{i+1}$ (with per-segment point counts floored by `--q-per-segment`), accumulating Cartesian arc length $s$ (bohr⁻¹) for plotting $\Omega_S(s)$.

## Shifted Bloch states at k + Q {: #bands }

<span id="bands-ht"></span>At each off-grid momentum $\bQ$, LORRAX evaluates the shifted conduction orbitals $\psi_{c,\bk+\bQ}(\br_\mu)$ and energies $E^{\mathrm{QP}}_{c,\bk+\bQ}$ in memory via the [H-transform](../../utilities/bands.md#how), constructing the real-space filtered Hamiltonian $f(H)_\bR$ once and Fourier-interpolating it to $\bk+\bQ$. <span id="bands-window"></span>As in fine-grid optical BSE, this requires **all valence bands** from band 1 (barring a $\ge 3$ eV semicore gap) plus at least four **protecting conduction bands** above `[bse] ncond`; paths whose $\bQ$-points all lie on the coarse grid bypass the H-transform by exact periodic $\bk$-grid permutation. <span id="bands-qp"></span>Diagonal `eqp1.dat` shifts enter $f(H)$ directly (rotated QSGW states require a `WFN_qp.h5` GW bundle). <span id="bands-gate"></span>At $\Gamma$, LORRAX verifies interpolation fidelity by checking $\max|\Delta E_{c\bk}|<0.05$ Ry and minimum conduction-subspace overlap $s_{\min}>0.5$.

## Bare exchange at finite Q {: #exchange }

<span id="ex-g0"></span><span id="ex-head"></span>Unlike the purely transverse $\bQ=0$ optical limit, finite-$\bQ$ exchange retains the macroscopic $\bG=0$ Coulomb component $v(\bQ+\bG)$ (BerkeleyGW's `energy_loss` convention [2, 4]), capturing non-analytic longitudinal–transverse splitting as $\bQ\to 0$ [3] ([q → 0 head](../../theory/q0-head.md)). Exactly at $\Gamma$, LORRAX uses the optical tile $V_\Gamma(\mu,\nu)=V_{\bq=0}(\mu,\nu)+(\bar v_{00}/V_{\mathrm{cell}})\,g_0^*(\mu)g_0(\nu)$ with $g_0(\mu)=\zeta_{\bq=0,\mu}(\mathbf 0)$; every off-grid tile is Hermitized at $\bq=\bQ\bmod\bG$.

<span id="ex-routes"></span><span id="ex-cert"></span>Because the parent GW run stores $V_\bq$ only on the coarse $\bq$-grid inside `tmp/interactions.h5` (without requiring `tmp/zeta.h5`), LORRAX obtains off-grid $V_\bQ$ via one of three `--vq-mode` strategies—splitting and interpolating coarse $V_\bq$ analytically (`interp`), refitting ISDF pair vectors directly at each $\bQ$ (`refit`), or looking up coarse tiles directly (`ongrid`):

- **`interp` (2D slabs):** Splits the 2D bare Coulomb interaction into a smooth short-range real-space stencil $V^{\mathrm{SR}}$ plus an analytical long-range model built from embedded low-$|G_z|$ shells (`zeta_vq_lr`) with Tikhonov filtering. Setting `[expert] head_minibz_average = true` zeroes the singular point value $v(\bQ+\bG^*)$ in $V_\bQ$ and adds the mini-BZ cell-averaged dipole head $(w_x/N_k)\,d^{\alpha*}_{cv\bk}\,M_{\alpha\beta}(\bQ)\,d^\beta_{c'v'\bk'}$ in the matvec from `onebody.h5` (`/dipole`) and the symmetric $3\times 3$ moment $M_{\alpha\beta}(\bQ) = V_{\mathrm{cell}}^{-1}\langle q_\alpha q_\beta\,v_{\mathrm{LR}}(\bq)\rangle_{\mathrm{mBZ}}$ ($\bq = \bQ+\bG^*+\delta\bq$).
- **`refit` (3D or 2D):** Re-solves the ISDF normal equations $C_\bQ\zeta_\bQ = Z_\bQ$ at each $\bQ$ via the same rank-truncated Gram factor $C_\bQ^+ = B_\bQ B_\bQ^\dagger$ used in [GW Stage 1](../../theory/isdf.md#isdf-fit) (spanning either the GW $\zeta$-fit window or the BSE window via `--refit-window`) and contracts $\zeta_\bQ$ with the bare Coulomb kernel. Before writing outputs, LORRAX checks every on-grid path point against the stored coarse $V_\bq$ tiles to the eigenvalue tolerance selected by `--cert-grade` (`0.01` meV or `1.0` meV).
- **`ongrid`:** Uses stored coarse $V_{\bQ\bmod\bG}$ tiles directly when every path point lies on the GW grid.

## Screening and path solver {: #screening }

<span id="w-grid"></span><span id="w-srlr"></span><span id="w-coarse"></span><span id="w-fine"></span>Static $W_\bR(\mu,\nu)$ is assembled once before the $\bQ$-loop from `tmp/interactions.h5` (or a downfolded [`lorrax downfold`](../../utilities/downfold.md) bundle), using direct real-space range splitting under `kgrid_fine` or `--w-coarse-grid` ([W range splitting](../../theory/w-range-splitting.md)). <span id="solver"></span><span id="solve-matvec"></span><span id="solve-path"></span><span id="solve-out"></span>Across all $\bQ$, one compiled block Davidson engine applies the matrix-free BSE action ([BSE theory](../bse/theory.md#hx)) with fused factorized exchange, avoiding redundant solves at symmetry-equivalent $\bQ$-points and reusing eigenvectors from the previous $\bQ$-point as warm starts.

## References {: #refs }

1. Rohlfing & Louie, *Phys. Rev. B* **62**, 4927 (2000).
2. Gatti & Sottile, *Phys. Rev. B* **88**, 155113 (2013).
3. Qiu, Cao & Louie, *Phys. Rev. Lett.* **115**, 176801 (2015).
4. Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
5. Lu & Ying, *J. Comput. Phys.* **302**, 329 (2015).
