---
driver: nscf
page: theory
---

# Theory

Equations evaluated by the optional experimental `lorrax nscf` solver.
{: .page-summary }

<div class="workflow-map" data-driver="nscf" data-page="theory" data-treatment="davidson"></div>

`lorrax nscf` rebuilds the Kohn–Sham Hamiltonian in Rydberg units ($\hbar^2/2m = 1$) from UPF files and a converged Quantum ESPRESSO SCF valence density.

## Kohn–Sham Hamiltonian {: #hamiltonian }

Each $\bk$-point uses the sphere $|\bk+\bG|^2 \le E_{\mathrm{cut}}$, padded to `ngkmax` for a single compiled solver. Kinetic energy is diagonal: $T_\bk(\bG,\bG') = |\bk+\bG|^2\delta_{\bG\bG'}$. Local potentials $V^{\mathrm{loc}}$ and core charge $\rho_{\mathrm{core}}$ come from UPF tables (2D-truncated under `assume_isolated = '2D'`). The Kleinman–Bylander nonlocal operator uses projectors $\beta_{\kappa i}$, real spherical harmonics $S_{lm}$, and couplings $D_{ij}$ (spin-blocked for SOC):

$$
V^{\mathrm{NL}}_\bk(\bG,\bG') = \sum_{\kappa,ij} Z_{\kappa i}(\bk+\bG)\,D_{ij}\,Z^*_{\kappa j}(\bk+\bG'), \qquad
Z_{\kappa i}(\mathbf K) = (-i)^{l_i}\,\beta_{\kappa i}(|\mathbf K|)\,S_{l_im_i}(\hat{\mathbf K})\,e^{-i\mathbf K\cdot\boldsymbol\tau_\kappa}.
$$

Fixed Hartree and autodiff PBE potentials are built once from `charge-density.hdf5` ($\rho_{\mathrm{core}}$ enters $V^{xc}$ only):

$$
V^{\mathrm H}(\bG) = \frac{8\pi\,\rho_{\mathrm{val}}(\bG)}{|\bG|^2}\ (\bG \ne 0), \qquad
V^{xc}(\br) = \frac{\delta E^{\mathrm{PBE}}_{xc}}{\delta\rho}\Big[\rho_{\mathrm{val}}+\rho_{\mathrm{core}}\Big](\br).
$$

For 2D slabs, $8\pi/|\bG|^2$ includes $1 - e^{-|\bG_\parallel|L_z/2}\cos(G_z L_z/2)$. $H_\bk = T_\bk + V^{\mathrm{loc}} + V^{\mathrm{NL}}_\bk + V^{\mathrm H} + V^{xc}$ acts matrix-free via diagonal $T_\bk$, FFT real-space products, and projector contractions.

## Block Davidson eigensolver {: #davidson }

Davidson initializes from $H_\bk$ projected onto the lowest $2N_b$ plane waves per spinor and restarts at subspace size $10N_b$. Corrections use QE's diagonal preconditioner (omitting $V^{\mathrm H}$ and $V^{xc}$, floored at $0.01\text{ Ry}$):

$$
p_n(\bG) = \frac{r_n(\bG)}{h_\bG - E_n}, \qquad h_\bG = |\bk+\bG|^2 + V^{\mathrm{loc}}(\bG{=}0) + \big[V^{\mathrm{NL}}_\bk\big]_{\bG\bG}.
$$

Every band must satisfy $\|r_n\| < \texttt{tol}\cdot\max(1,|E_n|)$. Reaching 100 iterations or stalling 20 iterations without 1% improvement stops the run.

## Grid and output {: #output }

The unshifted grid reduces to the IBZ using `.save` symmetries and time reversal (unless `nosym = true`; [Symmetry](../../theory/symmetry.md)), with weights $w_\bk = |\{S\bk,-S\bk\}|/(N_1 N_2 N_3)$. Occupations are insulator steps ($N_{\mathrm{occ}} = \tfrac12 N_{\mathrm{el}} n_{\mathrm{spinor}}$). Eigenvectors permute into QE's master $\bG$-order before writing `WFN.h5`.

## Pseudobands {: #pseudobands }

With `pseudobands = true`, an experimental post-Davidson stage keeps `pb_n_prot` exact bands (set explicitly; the automatic crossover assumes $E_F = 0\text{ Ry}$) and splits higher energies into `pb_n_windows` DOS-weighted windows. Unconverged windows filter `pb_k` random vectors with an order-$M$ Chebyshev–Jackson polynomial and Galerkin–Ritz rotation into `<stem>_pseudobands.h5`.

## References {: #references }

1. Giannozzi et al., *J. Phys.: Condens. Matter* **21**, 395502 (2009).
2. Davidson, *J. Comput. Phys.* **17**, 87 (1975).
3. Kleinman & Bylander, *Phys. Rev. Lett.* **48**, 1425 (1982).
4. Perdew, Burke & Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996).
5. Altman, Kundu & da Jornada, *Phys. Rev. Lett.* **132**, 086401 (2024).
