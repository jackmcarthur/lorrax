---
driver: bse
page: theory
---

# Theory

`lorrax bse` Equations evaluated by the matrix-free optical Bethe–Salpeter solver.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="theory"></div>

Just as plane-wave DFT never builds the full Hamiltonian matrix $H$—supplying only a routine that returns $H\psi$ for iterative Davidson diagonalization—LORRAX never builds the $(n_c n_v N_k) \times (n_c n_v N_k)$ BSE kernel. Working in the ISDF basis on $N_\mu$ interpolation points, it applies bare exchange as a low-rank point sum ($O(N_k)$) and direct attraction as a lattice FFT convolution ($O(N_k \log N_k)$), feeding that fast matrix–vector product straight into Davidson diagonalization or Haydock recursion. Because no kernel is ever stored, LORRAX scales cleanly to **many hundreds of bands** and millions of electron–hole transitions where explicit dense BSE is prohibitive. To reach dense $\bk$-grids without fine-grid DFT runs (`WFN_fi`) or dual-grid kernel interpolation [3], LORRAX interpolates the orbitals $\psi$, quasiparticle energies $E^{\mathrm{QP}}$, and static interactions ($V$, $W(0)$) directly in memory via the H-transform and range-split $W(0)$.

## BSE Hamiltonian and matrix-free action {: #ham }

In the vertical electron–hole transition basis $|cv\bk\rangle$ of dimension $N = n_c n_v N_k$, the Tamm–Dancoff approximation (TDA) diagonalizes the resonant block $A = D + w_x V - W$ [1, 2]:

$$
(AX)_{cv\bk} = (E^{\mathrm{QP}}_{c\bk}-E^{\mathrm{QP}}_{v\bk})X_{cv\bk} + w_x(VX)_{cv\bk} - (WX)_{cv\bk},
$$

with exchange weight $w_x = 2$ (singlet), $1$ (two-component spinor), or $0$ (triplet); setting `spin_channel = "rpa"` omits $W$. Enabling `full_bse = true` couples resonant amplitudes $X^S$ and antiresonant amplitudes $Y^S$:

$$
\begin{pmatrix}A&B\\-B^*&-A^*\end{pmatrix}\begin{pmatrix}X^S\\Y^S\end{pmatrix}=\Omega_S\begin{pmatrix}X^S\\Y^S\end{pmatrix},\qquad X^{S\dagger}X^S-Y^{S\dagger}Y^S=1.
$$

Whenever the stability matrix $\begin{pmatrix}A & B \\ B^* & A^*\end{pmatrix}$ is positive definite, eigenvalues are real and occur in exact $\pm\Omega_S$ pairs.

### Matrix-free matvec {: #hx }

TDA Davidson, full-BSE Davidson, Haydock recursion, and [ladder screening](../../theory/ladder-w.md) all evaluate the same fused matrix-free action in the [ISDF](../../theory/isdf.md) basis [8], where bare exchange $V_{\bq=0}(\mu,\nu)$ and real-space static screening $W_\bR(\mu,\nu)$ (the unitary $1/\sqrt{N_k}$ inverse lattice FFT of $W_\bq(\mu,\nu;0)$) live on the $N_\mu$ interpolation points $\br_\mu$. Bare exchange contracts the trial vector $X$ into an $N_\mu$-component transition density $\rho(\br_\mu)$, applies $V_{\bq=0}$, and projects back in $O(N_k)$ time:

$$
\begin{aligned}
\rho(\br_\mu) &= \frac{1}{\sqrt{N_k}}\sum_{c'v'\bk'}\psi_{c'\bk'}(\br_\mu)\psi^*_{v'\bk'}(\br_\mu)X_{c'v'\bk'}, \\
(VX)_{cv\bk} &= \frac{1}{\sqrt{N_k}}\sum_\mu\psi^*_{c\bk}(\br_\mu)\psi_{v\bk}(\br_\mu)(V_{\bq=0}\rho)(\mu).
\end{aligned}
$$

Direct attraction forms the $\bk$-resolved pair matrix $\Phi_\bk(\br_\mu,\br_\nu)=\sum_{cv}\psi_{c\bk}(\br_\mu)X_{cv\bk}\psi^*_{v\bk}(\br_\nu)$, turning the $O(N_k^2)$ sum against $W_{\bk-\bk'}$ into an $O(N_k\log N_k)$ lattice FFT convolution (multiplying **elementwise** in $(\mu,\nu)$):

$$
\begin{aligned}
(W\Phi)_\bk &= \mathrm{FFT}_{\bR\to\bk}\!\big[W_\bR(\mu,\nu)\,\mathrm{IFFT}_{\bk\to\bR}\Phi_\bk(\br_\mu,\br_\nu)\big], \\
(WX)_{cv\bk} &= \frac{1}{\sqrt{N_k}}\sum_{\mu\nu}\psi^*_{c\bk}(\br_\mu)(W\Phi)_\bk(\br_\mu,\br_\nu)\psi_{v\bk}(\br_\nu).
\end{aligned}
$$

When $W_\bR$ is numerically real, LORRAX compresses it automatically to `float64`, halving memory bandwidth. Downfolding $N_\mu \to N_{\mu_S}$ via [`lorrax downfold`](../../utilities/downfold.md) reduces $V$ and $W_\bR$ memory by $(N_\mu/N_{\mu_S})^2$.

<figure class="flowchart" markdown>
[![The BSE matvec](../../assets/figures/b2.png)](../../assets/figures/b2.png)
<figcaption markdown="span"><strong>Fig. B2.</strong> Matrix-free TDA action: low-rank exchange via $\rho(\br_\mu)$, direct FFT convolution with $W_\bR$, and assembly into $(HX)_{cv\bk}$.</figcaption>
</figure>

## Iterative diagonalization {: #solve }

Because optical spectra depend on the lowest bound and near-edge excitons rather than all $n_c n_v N_k$ states, LORRAX pairs the matrix-free matvec with distributed block Davidson diagonalization [6]. At each iteration it projects $H$ onto an orthonormal Krylov subspace and appends diagonally preconditioned residuals $t_{S,cv\bk}=r_{S,cv\bk}/(H_{\mathrm{diag},cv\bk}-\Omega_S+\epsilon)$, using the exact BSE diagonal by default. Tracking `[expert] davidson_margin` buffer roots ensures degenerate multiplets at the top of the requested window close intact, converging every target root below `[expert] davidson_tol_mev` (`0.01` meV) with live progress output. Full BSE uses structure-preserving paired Davidson [7] on $(X, Y)$ and $(Y^*, X^*)$ (plus a dense definite-pencil option up to 4096 transitions for small reference checks).

<figure class="flowchart" markdown>
[![BSE eigenpairs](../../assets/figures/b3.png)](../../assets/figures/b3.png)
<figcaption><strong>Fig. B3.</strong> Davidson projection in a preconditioned Krylov subspace alongside the dense full-BSE definite pencil for small reference checks.</figcaption>
</figure>

## Optical absorption and Haydock recursion {: #abs }

<span id="abs-haydock"></span>Analytic velocity matrix elements from `onebody.h5` (`/dipole`, [velocity operator](../../theory/velocity-operator.md)) yield optical transition dipoles $d^\alpha_{cv\bk}=\langle c\bk|\hat v_\alpha|v\bk\rangle/(E^{\mathrm{DFT}}_{c\bk}-E^{\mathrm{DFT}}_{v\bk})$ on $G_0W_0$ runs—using the **DFT** eigenvalue difference to match the DFT velocity operator (on QSGW runs, rotated quasiparticle velocities and eigenvalues enter via `dipole_qsgw.h5`; [QSGW velocity commutator](../../theory/velocity-operator.md#forms-qp)). Contracting with the exciton eigenstates gives amplitudes $d^\alpha_S=\sum_{cv\bk}(X^S_{cv\bk}d^{\alpha*}_{cv\bk}-Y^S_{cv\bk}d^\alpha_{cv\bk})$ ($Y^S=0$ in TDA) and the imaginary dielectric function [1, 2]

$$
\varepsilon^\alpha_2(\omega)=\kappa\sum_S|d^\alpha_S|^2\delta_\eta(\omega-\Omega_S),\qquad
\kappa=\frac{16\pi^2}{V_{\mathrm{cell}}N_k n_{\mathrm{spin}}n_{\mathrm{spinor}}},
$$

with Gaussian or Lorentzian broadening $\delta_\eta$, Kramers–Kronig $\varepsilon_1(\omega)$, and the independent-particle spectrum $\varepsilon^{0,\alpha}_2(\omega)$.

On large supercells or dense fine grids, thousands of BSE eigenstates can lie inside the optical energy range, making explicit Davidson diagonalization of every root prohibitive. Setting `haydock = true` bypasses eigenvectors entirely: starting from each normalized optical dipole vector $|s_0^\alpha\rangle = |d^\alpha\rangle/\lVert d^\alpha\rVert$, LORRAX runs a three-term TDA Lanczos recursion [4, 5] using the same matrix-free matvec—storing only two Lanczos vectors in memory—to generate tridiagonal coefficients $(\alpha_n, \beta_n)$ and evaluate the optical resolvent analytically as a continued fraction:

$$
g^\alpha(z) = \cfrac{1}{z - \alpha_0 - \cfrac{\beta_0^2}{z - \alpha_1 - \cfrac{\beta_1^2}{z - \alpha_2 - \cdots}}},
\qquad
\varepsilon^\alpha_2(\omega) = -\frac{\kappa}{\pi}\,\lVert d^\alpha\rVert^2\,\mathrm{Im}\,g^\alpha(\omega + i\eta).
$$

This converges the full-window absorption spectrum cleanly even at fine meV broadenings (increasing `number_iterations` as $\eta$ shrinks), and archives $(\alpha_n, \beta_n, \lVert d^\alpha\rVert)$ in `absorption_haydock.h5` so $\varepsilon^\alpha_2(\omega)$ can be re-evaluated at any broadening or energy range without re-running the BSE.

## Fine-grid interpolation, active window, and static W {: #grid }

<span id="grid-bands"></span>Evaluating the matrix-free action on a dense mesh requires only two grid-dependent inputs: quasiparticle orbitals and energies $\{\psi_{n\bk}(\br_\mu), E^{\mathrm{QP}}_{n\bk}\}$ in the active transition window, and the real-space static interaction $W_\bR(\mu,\nu)$ (alongside $V_{\bq=0}$). Every operator comes directly from the parent GW bundle (`tmp/interactions.h5`, or `downfold/tmp/interactions.h5` from [`lorrax downfold`](../../utilities/downfold.md)). The active window spans `nval` valence and `ncond` conduction bands around $n_{\mathrm{occ}}$ inside the parent $\zeta$-fit window, avoiding cuts through degenerate multiplets at its edges; under `eqp_corrections = "auto"`, LORRAX unfolds $G_0W_0$ energies (`eqp1.dat`) or rotates into the QSGW eigenbasis (`sigma_mnk.h5` `/qp_rotations`).

When `kgrid_fine` specifies a denser mesh than the coarse GW grid, an in-memory [H-transform](../../utilities/bands.md#how) maps $\{\psi_{n\bk_{\mathrm{co}}}(\br_\mu), E^{\mathrm{QP}}_{n\bk_{\mathrm{co}}}\} \to \{\psi_{n\bk_{\mathrm{fi}}}(\br_\mu), E^{\mathrm{QP}}_{n\bk_{\mathrm{fi}}}\}$ with no fine-grid DFT calculation. Keeping the occupied projector and smooth spectral cutoff analytic requires **all valence bands** from band 1 (barring a $\ge 3$ eV semicore gap) plus **$\ge 4$ protecting conduction bands** (`number_cond_bands_coarse >= ncond + 4`) in the coarse GW `WFN.h5`.

To avoid Fourier ringing near the $\Gamma$ singularity and coarse-grid overbinding from dual-grid kernel interpolation, LORRAX splits static $W(0) = W^{\mathrm{SR}} + W^{\mathrm{LR}}$ via a Schur complement on the singular plane-wave channels. Reconstructing $W^{\mathrm{LR}}$ analytically at every $\bq_{\mathrm{fi}}$ and assembling $W^{\mathrm{fi}}_\bR$ directly in real space supports non-commensurate fine grids at half peak $W$ memory ([Short- and long-range W](../../theory/w-range-splitting.md)).

## References {: #refs }

1. Rohlfing & Louie, *Phys. Rev. B* **62**, 4927 (2000).
2. Onida, Reining, & Rubio, *Rev. Mod. Phys.* **74**, 601 (2002).
3. Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
4. Haydock, Heine, & Kelly, *J. Phys. C* **5**, 2845 (1972); Haydock, *Solid State Physics* **35**, 215 (1980).
5. Benedict, Shirley, & Bohn, *Phys. Rev. Lett.* **80**, 4514 (1998).
6. Davidson, *J. Comput. Phys.* **17**, 87 (1975).
7. Shao et al., *Linear Algebra Appl.* **488**, 148 (2016).
8. Lu & Ying, *J. Comput. Phys.* **302**, 329 (2015).
