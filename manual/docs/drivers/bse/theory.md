---
driver: bse
page: theory
---

# Theory

`bse.bse_jax` Equations evaluated by the matrix-free optical Bethe–Salpeter solver.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="theory"></div>

Every operator entering the optical ($\bQ = 0$) BSE comes directly from `tmp/interactions.h5` (or `downfold/tmp/interactions.h5` from [`lorrax downfold`](../../utilities/downfold.md)): ISDF wavefunctions $\psi_{n\bk}(\br_\mu)$, energies, bare exchange $V_{\bq=0}(\mu,\nu)$, and static screening $W_\bq(\mu,\nu;0)$. LORRAX never materializes $H$; it acts matrix-free in the ISDF basis.

## Active window, interpolation, and static W {: #grid }

<span id="grid-bands"></span>The BSE spans vertical transitions $|cv\bk\rangle$ ($N = n_c n_v N_k$) around $n_{\mathrm{occ}}$ inside the parent $\zeta$-fit window, avoiding cuts through degenerate bands at its edges. Under `eqp_corrections = "auto"`, LORRAX unfolds $G_0W_0$ energies (`eqp1.dat`) or rotates into the QSGW eigenbasis (`sigma_mnk.h5` `/qp_rotations`).

Under `kgrid_fine`, an in-memory [H-transform](../../utilities/htransform.md#how) maps $\{\psi_{n\bk_{\mathrm{co}}}(\br_\mu), E^{\mathrm{QP}}_{n\bk_{\mathrm{co}}}\} \to \{\psi_{n\bk_{\mathrm{fi}}}(\br_\mu), E^{\mathrm{QP}}_{n\bk_{\mathrm{fi}}}\}$ with no fine-grid DFT calculation. Smoothness of the occupied projector and spectral cutoff requires **all valence bands** (barring a $\ge 3$ eV semicore gap) plus **$\ge 4$ protecting conduction bands** (`number_cond_bands_coarse >= ncond + 4`) in the coarse GW `WFN.h5`.

Naive Fourier interpolation of static $W(0)$ rings near $\Gamma$, while dual-grid kernel interpolation inherits coarse-grid exciton overbinding. LORRAX splits $W = W^{\mathrm{SR}} + W^{\mathrm{LR}}$ via an exact Schur complement on singular plane waves, reconstructs $W^{\mathrm{LR}}$ analytically on $\bq_{\mathrm{fi}}$, and assembles $W^{\mathrm{fi}}_\bR$ directly in real space—halving fine-$W$ memory and supporting non-commensurate grids. See [Short- and long-range W](../../theory/w-range-splitting.md) for the full derivation.

<figure class="flowchart" markdown>
[![Static W for the BSE](../../assets/figures/b4.png)](../../assets/figures/b4.png)
<figcaption markdown="span"><strong>Fig. B4.</strong> Static $W(0)$ densification: coarse screening, Schur complement on singular $\bG_L$ channels, and direct real-space assembly of $W^{\mathrm{fi}}_\bR$ ([Short- and long-range W](../../theory/w-range-splitting.md)).</figcaption>
</figure>

## BSE Hamiltonian and matrix-free action {: #ham }

In the Tamm–Dancoff approximation (TDA), LORRAX diagonalizes the resonant block $A = D + w_x V - W$:

$$
(AX)_{cv\bk} = (E^{\mathrm{QP}}_{c\bk}-E^{\mathrm{QP}}_{v\bk})X_{cv\bk} + (VX)_{cv\bk} - (WX)_{cv\bk},
$$

with exchange weight $w_x = 2$ (singlet), $1$ (2c spinor), or $0$ (triplet); `"rpa"` omits $W$. Setting `full_bse = true` couples resonant $X^S$ and antiresonant $Y^S$:

$$
\begin{pmatrix}A&B\\-B^*&-A^*\end{pmatrix}\begin{pmatrix}X^S\\Y^S\end{pmatrix}=\Omega_S\begin{pmatrix}X^S\\Y^S\end{pmatrix},\qquad X^{S\dagger}X^S-Y^{S\dagger}Y^S=1.
$$

Whenever the stability matrix is positive definite, eigenvalues are real and occur in exact $\pm\Omega_S$ pairs.

### Matrix-free matvec {: #hx }

TDA Davidson, full-BSE Davidson, Haydock recursion, and [ladder screening](../../theory/ladder-w.md) all evaluate the same fused ISDF action. Bare exchange contracts through the $N_\mu$ interpolation points:

$$
\rho(\br_\mu)=\frac{w_x}{\sqrt{N_k}}\sum_{c'v'\bk'}\psi_{c'\bk'}(\br_\mu)\psi^*_{v'\bk'}(\br_\mu)X_{c'v'\bk'},\qquad
(VX)_{cv\bk}=\frac{1}{\sqrt{N_k}}\sum_\mu\psi^*_{c\bk}(\br_\mu)\psi_{v\bk}(\br_\mu)(V_{\bq=0}\rho)(\mu).
$$

Direct attraction encodes $\Phi_\bk(\br_\mu,\br_\nu)=\sum_{cv}\psi_{c\bk}(\br_\mu)X_{cv\bk}\psi^*_{v\bk}(\br_\nu)$, turning the $O(N_k^2)$ sum against $W_{\bk-\bk'}$ into an $O(N_k\log N_k)$ FFT convolution:

$$
(W\Phi)_\bk=\mathrm{FFT}_{\bR\to\bk}\!\big[W_\bR(\mu,\nu)\,\mathrm{IFFT}_{\bk\to\bR}\Phi_\bk(\br_\mu,\br_\nu)\big],\qquad
(WX)_{cv\bk}=\frac{1}{\sqrt{N_k}}\sum_{\mu\nu}\psi^*_{c\bk}(\br_\mu)(W\Phi)_\bk(\br_\mu,\br_\nu)\psi_{v\bk}(\br_\nu).
$$

Numerically real $W_\bR$ compresses automatically to `float64`, halving bandwidth. Downfolding $N_\mu \to N_{\mu_S}$ cuts $V$ and $W_\bR$ memory by $(N_\mu/N_{\mu_S})^2$.

<figure class="flowchart" markdown>
[![The BSE matvec](../../assets/figures/b2.png)](../../assets/figures/b2.png)
<figcaption markdown="span"><strong>Fig. B2.</strong> Matrix-free TDA action: low-rank exchange via $\rho(\br_\mu)$, direct FFT convolution with $W_\bR$, and assembly into $(HX)_{cv\bk}$.</figcaption>
</figure>

## Iterative diagonalization {: #solve }

Distributed block Davidson projects $H$ onto an orthonormal subspace and appends preconditioned residuals $t_{S,cv\bk}=r_{S,cv\bk}/(H_{\mathrm{diag},cv\bk}-\Omega_S+\epsilon)$ using the exact diagonal by default. It tracks `davidson_margin` buffer roots so top multiplets close intact, converging every requested root below `davidson_tol_mev` (`0.01` meV) with live progress output. Full BSE uses structure-preserving paired Davidson on $(X,Y)$ and $(\bar Y,\bar X)$ (plus a dense pencil option up to 4096 transitions).

<figure class="flowchart" markdown>
[![BSE eigenpairs](../../assets/figures/b3.png)](../../assets/figures/b3.png)
<figcaption><strong>Fig. B3.</strong> Davidson projection in a preconditioned Krylov subspace alongside the dense full-BSE definite pencil for small reference checks.</figcaption>
</figure>

## Optical absorption and Haydock recursion {: #abs }

<span id="abs-haydock"></span>Velocity matrix elements (`onebody.h5` `/dipole`) yield $d^\alpha_{cv\bk}=\langle c\bk|\hat v_\alpha|v\bk\rangle/(E_{c\bk}-E_{v\bk})$ and exciton dipoles $d^\alpha_S=\sum_{cv\bk}(X^S_{cv\bk}d^{\alpha*}_{cv\bk}-Y^S_{cv\bk}d^\alpha_{cv\bk})$ ($Y^S=0$ in TDA), giving

$$
\varepsilon^\alpha_2(\omega)=\kappa\sum_S|d^\alpha_S|^2\delta_\eta(\omega-\Omega_S),\qquad
\kappa=\frac{16\pi^2}{\Omega_{\mathrm{cell}}N_k n_{\mathrm{spin}}n_{\mathrm{spinor}}},
$$

with Gaussian or Lorentzian $\delta_\eta$, Kramers–Kronig $\varepsilon_1(\omega)$, and independent-particle $\varepsilon^{0,\alpha}_2(\omega)$. For full-window spectra without solving all eigenvectors, `haydock = true` runs TDA Lanczos recursion from $|d_\alpha\rangle$ and evaluates $\varepsilon^\alpha_2(\omega)=-(\kappa/\pi)\lVert d_\alpha\rVert^2\mathrm{Im}\,g^\alpha(\omega+i\eta)$ via continued fraction.

## References {: #refs }

1. Rohlfing & Louie, *Phys. Rev. B* **62**, 4927 (2000).
2. Onida, Reining, & Rubio, *Rev. Mod. Phys.* **74**, 601 (2002).
3. Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
4. Haydock, Heine, & Kelly, *J. Phys. C* **5**, 2845 (1972).
5. Davidson, *J. Comput. Phys.* **17**, 87 (1975).
6. Shao et al., *Linear Algebra Appl.* **488**, 148 (2016).
7. Lu & Ying, *J. Comput. Phys.* **302**, 329 (2015).
