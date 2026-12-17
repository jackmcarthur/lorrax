---
driver: bse
page: theory
---

# Theory

`lorrax bse` Equations evaluated by the matrix-free optical Bethe–Salpeter solver.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="theory"></div>

Just as plane-wave DFT never builds the full Hamiltonian matrix $H$—supplying only a routine that returns $H\psi$ for iterative Davidson diagonalization—LORRAX never builds the $(n_c n_v N_k) \times (n_c n_v N_k)$ BSE kernel. Working in the ISDF basis on $N_\mu$ interpolation points, it applies bare exchange as a low-rank point sum ($O(N_k)$) and direct attraction as a lattice FFT convolution ($O(N_k \log N_k)$), feeding that fast matrix–vector product straight into Davidson diagonalization or Haydock recursion. To reach dense $\bk$-grids without fine-grid DFT runs (`WFN_fi`) or dual-grid kernel interpolation, LORRAX interpolates the *ingredients* ($\psi$, $E^{\mathrm{QP}}$, $V$, $W(0)$) in memory via the H-transform and range-split $W(0)$.

## BSE Hamiltonian and matrix-free action {: #ham }

In the vertical electron–hole transition basis $|cv\bk\rangle$ of dimension $N = n_c n_v N_k$, the Tamm–Dancoff approximation (TDA) diagonalizes the resonant block $A = D + w_x V - W$:

$$
(AX)_{cv\bk} = (E^{\mathrm{QP}}_{c\bk}-E^{\mathrm{QP}}_{v\bk})X_{cv\bk} + w_x(VX)_{cv\bk} - (WX)_{cv\bk},
$$

with exchange weight $w_x = 2$ (singlet), $1$ (two-component spinor), or $0$ (triplet); setting `spin_channel = "rpa"` omits $W$. Enabling `full_bse = true` couples resonant amplitudes $X^S$ and antiresonant amplitudes $Y^S$:

$$
\begin{pmatrix}A&B\\-B^*&-A^*\end{pmatrix}\begin{pmatrix}X^S\\Y^S\end{pmatrix}=\Omega_S\begin{pmatrix}X^S\\Y^S\end{pmatrix},\qquad X^{S\dagger}X^S-Y^{S\dagger}Y^S=1.
$$

Whenever the stability matrix $\begin{pmatrix}A & B \\ B^* & A^*\end{pmatrix}$ is positive definite, eigenvalues are real and occur in exact $\pm\Omega_S$ pairs.

### Matrix-free matvec {: #hx }

TDA Davidson, full-BSE Davidson, Haydock recursion, and [ladder screening](../../theory/ladder-w.md) all evaluate the same fused matrix-free action in the [ISDF](../../theory/isdf.md) basis, where bare exchange $V_{\bq=0}(\mu,\nu)$ and real-space static screening $W_\bR(\mu,\nu)$ (the unitary $1/\sqrt{N_k}$ inverse lattice FFT of $W_\bq(\mu,\nu;0)$) live on the $N_\mu$ interpolation points $\br_\mu$. Bare exchange contracts the trial vector $X$ into an $N_\mu$-component transition density $\rho(\br_\mu)$, applies $V_{\bq=0}$, and projects back in $O(N_k)$ time:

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

Because optical spectra depend on the lowest bound and near-edge excitons rather than all $n_c n_v N_k$ states, LORRAX pairs the matrix-free matvec with distributed block Davidson diagonalization. At each iteration it projects $H$ onto an orthonormal Krylov subspace and appends diagonally preconditioned residuals $t_{S,cv\bk}=r_{S,cv\bk}/(H_{\mathrm{diag},cv\bk}-\Omega_S+\epsilon)$, using the exact BSE diagonal by default. Tracking `davidson_margin` buffer roots ensures degenerate multiplets at the top of the requested window close intact, converging every target root below `davidson_tol_mev` (`0.01` meV) with live progress output. Full BSE uses structure-preserving paired Davidson on $(X,Y)$ and $(\bar Y,\bar X)$ (plus a dense definite-pencil option up to 4096 transitions for small reference checks).

<figure class="flowchart" markdown>
[![BSE eigenpairs](../../assets/figures/b3.png)](../../assets/figures/b3.png)
<figcaption><strong>Fig. B3.</strong> Davidson projection in a preconditioned Krylov subspace alongside the dense full-BSE definite pencil for small reference checks.</figcaption>
</figure>

## Optical absorption and Haydock recursion {: #abs }

<span id="abs-haydock"></span>Analytic velocity matrix elements from `onebody.h5` (`/dipole`) yield optical transition dipoles $d^\alpha_{cv\bk}=\langle c\bk|\hat v_\alpha|v\bk\rangle/(E_{c\bk}-E_{v\bk})$ and exciton amplitudes $d^\alpha_S=\sum_{cv\bk}(X^S_{cv\bk}d^{\alpha*}_{cv\bk}-Y^S_{cv\bk}d^\alpha_{cv\bk})$ ($Y^S=0$ in TDA), giving the imaginary dielectric function

$$
\varepsilon^\alpha_2(\omega)=\kappa\sum_S|d^\alpha_S|^2\delta_\eta(\omega-\Omega_S),\qquad
\kappa=\frac{16\pi^2}{V_{\mathrm{cell}}N_k n_{\mathrm{spin}}n_{\mathrm{spinor}}},
$$

with Gaussian or Lorentzian broadening $\delta_\eta$, Kramers–Kronig $\varepsilon_1(\omega)$, and the independent-particle spectrum $\varepsilon^{0,\alpha}_2(\omega)$. To obtain full-window absorption spectra without solving for thousands of individual eigenvectors, `haydock = true` runs TDA Lanczos recursion starting from $|d_\alpha\rangle$ using the same matrix-free matvec and evaluates $\varepsilon^\alpha_2(\omega)=-(\kappa/\pi)\lVert d_\alpha\rVert^2\mathrm{Im}\,g^\alpha(\omega+i\eta)$ via continued fraction.

## Fine-grid interpolation, active window, and static W {: #grid }

<span id="grid-bands"></span>Evaluating the matrix-free action on a dense mesh requires only two grid-dependent inputs: quasiparticle orbitals and energies $\{\psi_{n\bk}(\br_\mu), E^{\mathrm{QP}}_{n\bk}\}$ in the active transition window, and the real-space static interaction $W_\bR(\mu,\nu)$ (alongside $V_{\bq=0}$). Every operator comes directly from the parent GW bundle (`tmp/interactions.h5`, or `downfold/tmp/interactions.h5` from [`lorrax downfold`](../../utilities/downfold.md)). The active window spans `nval` valence and `ncond` conduction bands around $n_{\mathrm{occ}}$ inside the parent $\zeta$-fit window, avoiding cuts through degenerate multiplets at its edges; under `eqp_corrections = "auto"`, LORRAX unfolds $G_0W_0$ energies (`eqp1.dat`) or rotates into the QSGW eigenbasis (`sigma_mnk.h5` `/qp_rotations`).

When `kgrid_fine` specifies a denser mesh than the coarse GW grid, an in-memory [H-transform](../../utilities/bands.md#how) maps $\{\psi_{n\bk_{\mathrm{co}}}(\br_\mu), E^{\mathrm{QP}}_{n\bk_{\mathrm{co}}}\} \to \{\psi_{n\bk_{\mathrm{fi}}}(\br_\mu), E^{\mathrm{QP}}_{n\bk_{\mathrm{fi}}}\}$ with no fine-grid DFT calculation. Keeping the occupied projector and smooth spectral cutoff analytic requires **all valence bands** from band 1 (barring a $\ge 3$ eV semicore gap) plus **$\ge 4$ protecting conduction bands** (`number_cond_bands_coarse >= ncond + 4`) in the coarse GW `WFN.h5`.

Densifying static $W(0)$ onto $\bq_{\mathrm{fi}}$ cannot rely on plain Fourier interpolation (which rings near the $\Gamma$ singularity) or BerkeleyGW-style dual-grid kernel interpolation (which inherits coarse-grid exciton overbinding). Instead, LORRAX splits $W = W^{\mathrm{SR}} + W^{\mathrm{LR}}$ via an exact Schur complement on singular plane waves, reconstructs $W^{\mathrm{LR}}$ analytically at every $\bq_{\mathrm{fi}}$, and assembles $W^{\mathrm{fi}}_\bR$ directly in real space—halving fine-$W$ memory and supporting non-commensurate grids. See [Short- and long-range W](../../theory/w-range-splitting.md) for the full derivation.

<figure class="flowchart" markdown>
[![Static W for the BSE](../../assets/figures/b4.png)](../../assets/figures/b4.png)
<figcaption markdown="span"><strong>Fig. B4.</strong> Static $W(0)$ densification: coarse screening, Schur complement on singular $\bG_L$ channels, and direct real-space assembly of $W^{\mathrm{fi}}_\bR$ ([Short- and long-range W](../../theory/w-range-splitting.md)).</figcaption>
</figure>

## References {: #refs }

1. Rohlfing & Louie, *Phys. Rev. B* **62**, 4927 (2000).
2. Onida, Reining, & Rubio, *Rev. Mod. Phys.* **74**, 601 (2002).
3. Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
4. Haydock, Heine, & Kelly, *J. Phys. C* **5**, 2845 (1972).
5. Davidson, *J. Comput. Phys.* **17**, 87 (1975).
6. Shao et al., *Linear Algebra Appl.* **488**, 148 (2016).
7. Lu & Ying, *J. Comput. Phys.* **302**, 329 (2015).
