---
driver: nscf
page: theory
---

# Theory

`psp.run_nscf` Equations evaluated in each stage of the NSCF driver.
{: .page-summary }

<div class="workflow-map" data-driver="nscf" data-page="theory" data-treatment="davidson"></div>

`psp.run_nscf` reconstructs the plane-wave Kohn–Sham Hamiltonian directly from the UPF pseudopotentials and a converged Quantum ESPRESSO SCF valence density, rather than reading orbitals or matrix elements from QE. All quantities are evaluated in Rydberg atomic units ($\hbar^2/2m = 1$) to solve for the lowest $N_b$ bands at every irreducible $\bk$-point.

## The Kohn–Sham Hamiltonian {: #hamiltonian }

At each $\bk$-point, the basis is the plane-wave sphere $|\bk+\bG|^2 \le E_{\mathrm{cut}}$, where $E_{\mathrm{cut}}$ is QE's `ecutwfc` converted from Hartree to Rydberg. Every sphere is padded with a mask to the global maximum `ngkmax` so that the same solver runs unchanged across all $\bk$-points. On this basis, the kinetic energy operator is diagonal, $T_\bk(\bG,\bG') = |\bk+\bG|^2\,\delta_{\bG\bG'}$.

The local ionic potential $V^{\mathrm{loc}}(\br) = \sum_\kappa v^{\mathrm{loc}}_\kappa(|\br-\boldsymbol\tau_\kappa|)$ is summed over atoms $\kappa$ in $\bG$-space from the UPF radial tables, including QE's $\alpha Z$ term at $\bG = 0$ in 3D or the 2D slab cutoff on the long-range tail when `assume_isolated = '2D'`. The same setup constructs the UPF nonlinear core charge $\rho_{\mathrm{core}}$. The nonlocal pseudopotential takes the separable Kleinman–Bylander form built from radial projectors $\beta_{\kappa i}$, real spherical harmonics $S_{lm}$, and UPF couplings $D_{ij}$ (which expand into spin blocks $D^{\sigma\sigma'}_{ij}$ when QE's `lspinorb` flag is set):

$$
V^{\mathrm{NL}}_\bk(\bG,\bG') = \sum_{\kappa,ij} Z_{\kappa i}(\bk+\bG)\,D_{ij}\,Z^*_{\kappa j}(\bk+\bG'), \qquad
Z_{\kappa i}(\mathbf K) = (-i)^{l_i}\,\beta_{\kappa i}(|\mathbf K|)\,S_{l_im_i}(\hat{\mathbf K})\,e^{-i\mathbf K\cdot\boldsymbol\tau_\kappa}.
$$

Both the Hartree potential $V^{\mathrm H}$ and the exchange–correlation potential $V^{xc}$ are built once from the converged QE valence density $\rho_{\mathrm{val}}$ in `charge-density.hdf5`. The Hartree potential depends on $\rho_{\mathrm{val}}$ alone, whereas the core charge enters $V^{xc}$ only:

$$
V^{\mathrm H}(\bG) = \frac{8\pi\,\rho_{\mathrm{val}}(\bG)}{|\bG|^2}\ (\bG \ne 0), \quad V^{\mathrm H}(\bG{=}0) = 0, \qquad
V^{xc}(\br) = \frac{\delta E^{\mathrm{PBE}}_{xc}}{\delta\rho}\Big[\rho_{\mathrm{val}}+\rho_{\mathrm{core}}\Big](\br).
$$

When `assume_isolated = '2D'`, the Coulomb factor $8\pi/|\bG|^2$ is multiplied by the slab truncation factor $1 - e^{-|\bG_\parallel|L_z/2}\cos(G_z L_z/2)$. The exchange–correlation potential $V^{xc}$ is evaluated by automatic differentiation of the PBE energy functional, and startup validation stops with an error on non-PBE functionals or magnetic QE runs before any heavy work begins.

The full Hamiltonian $H_\bk = T_\bk + V^{\mathrm{loc}} + V^{\mathrm{NL}}_\bk + V^{\mathrm H} + V^{xc}$ is applied matrix-free and never stored explicitly. The kinetic term acts diagonally in $\bG$-space, the local sum $V^{\mathrm{loc}} + V^{\mathrm H} + V^{xc}$ is applied by inverse FFT, real-space multiplication, and forward FFT, and $V^{\mathrm{NL}}_\bk$ acts through projector contractions on the $\bG$-sphere.

## Block Davidson eigensolver {: #davidson }

A preconditioned block Davidson solver finds the lowest $N_b$ eigenpairs of $H_\bk\psi_{n\bk} = E_{n\bk}\psi_{n\bk}$ at every $\bk$-point by Rayleigh–Ritz projection on a growing subspace. The initial guess comes from the lowest $N_b$ eigenvectors of $H_\bk$ projected onto the $2N_b$ lowest-kinetic-energy plane waves per spinor component. At each iteration, diagonalizing the subspace Hamiltonian gives the current Ritz pairs $(E_n, x_n)$ and residuals $r_n$:

$$
H_{mn\bk} = \langle x_m|H_\bk|x_n\rangle, \qquad r_n = (H_\bk - E_n)\,x_n.
$$

Whenever appending the new block would push the subspace past $10N_b$ vectors, the solver restarts from the current $N_b$ Ritz vectors.

Correction vectors are built with QE's diagonal preconditioner,

$$
p_n(\bG) = \frac{r_n(\bG)}{h_\bG - E_n}, \qquad h_\bG = |\bk+\bG|^2 + V^{\mathrm{loc}}(\bG{=}0) + \big[V^{\mathrm{NL}}_\bk\big]_{\bG\bG},
$$

which omits $V^{\mathrm H}$ and $V^{xc}$ and floors $|h_\bG - E_n|$ at $0.01\text{ Ry}$. Each $p_n$ is normalized, orthogonalized against the existing subspace $\{x_m\}$, and appended. Convergence requires every requested band to satisfy

$$
\|r_n\| < \texttt{tol}\cdot\max(1,|E_n|), \qquad n = 1,\dots,N_b.
$$

Because there are no unconverged buffer bands, the highest band in a dense manifold sets the iteration count. Reaching 100 iterations or stalling for 20 iterations without a 1% residual drop stops the run before writing output.

## Brillouin-zone grid and output conventions {: #output }

The $\bk$-set, occupations, and $\bG$-vector order follow Quantum ESPRESSO and BerkeleyGW conventions so that `WFN.h5` reads identically to a `pw2bgw.x` file. The unshifted $\Gamma$-centered Monkhorst–Pack grid $\bk_{ijl} = (i/N_1, j/N_2, l/N_3)$ is folded into $[-\tfrac12, \tfrac12)$ and reduced to the irreducible Brillouin zone using the `.save` space-group operations $\{S\}$ together with time reversal (unless `nosym = true`; see [Symmetry](../../theory/symmetry.md)), with orbit-size weights

$$
w_\bk = \frac{|\{S\bk,\,-S\bk\}|}{N_1 N_2 N_3}.
$$

Occupations follow an insulator step determined by QE's electron count $N_{\mathrm{el}}$ ($n_{\mathrm{spin}} = 1$):

$$
f_{n\bk} = \begin{cases} 1, & n \le N_{\mathrm{occ}}, \\ 0, & n > N_{\mathrm{occ}}, \end{cases} \qquad N_{\mathrm{occ}} = \tfrac12\,N_{\mathrm{el}}\,n_{\mathrm{spinor}}.
$$

No smearing or Fermi level is written; metals require QE `nscf` + `pw2bgw.x` ([Metals](../../theory/metals.md)). Because Davidson works in $|\bk+\bG|^2$ order, each $\bk$-point's eigenvectors are permuted by $\pi$ into QE's master $\bG$-list order in `wfns/gvecs` before writing, $\psi_{n\bk}(\bG_{\pi(j)}) \leftarrow x_n(\bG_j)$.

## Pseudobands {: #pseudobands }

An optional post-Davidson stage (`pseudobands = true`) compresses high conduction bands into stochastic window vectors written to `<stem>_pseudobands.h5`. No downstream LORRAX driver reads that file yet.

The lowest `pb_n_prot` Davidson bands are kept exact; if `pb_n_prot = 0`, the code keeps every band at the first $\bk$-point $\bk_0$ below the crossover energy

$$
E_{n\bk_0} < E_F + \frac{\pi B}{M F}, \qquad F = \texttt{pb\_F},
$$

where $B$ is the spectral width of $H_\bk$ and $M = \texttt{pb\_M\_max}$ is the Chebyshev filter order (with energy resolution $\delta E = \pi B / M$). Because $E_F$ is fixed at $0\text{ Ry}$ against absolute QE energies, always set `pb_n_prot` explicitly. The spectrum above the protected bands is divided into `pb_n_windows` DOS-weighted windows determined at $\bk_0$ and reused across all $\bk$-points. Windows already covered by converged Davidson bands use exact eigenvalues, or `pb_k`-point Gauss-quadrature compression when more than `pb_k` states fall in one window. Higher windows filter `pb_k` random vectors with an order-$M$ Chebyshev–Jackson polynomial, apply a Galerkin–Ritz rotation, and fold uniform window DOS weights into the vectors, zeroing any window with fewer than 0.5 states.

## References {: #references }

1. P. Giannozzi et al., *J. Phys.: Condens. Matter* **21**, 395502 (2009).
2. E. R. Davidson, *J. Comput. Phys.* **17**, 87 (1975).
3. L. Kleinman & D. M. Bylander, *Phys. Rev. Lett.* **48**, 1425 (1982).
4. S. G. Louie, S. Froyen & M. L. Cohen, *Phys. Rev. B* **26**, 1738 (1982).
5. J. P. Perdew, K. Burke & M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996).
6. S. Ismail-Beigi, *Phys. Rev. B* **73**, 233103 (2006).
7. J. Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
8. A. R. Altman, S. Kundu & F. H. da Jornada, *Phys. Rev. Lett.* **132**, 086401 (2024).
