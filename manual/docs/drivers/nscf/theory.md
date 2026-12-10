---
driver: nscf
page: theory
---

# Theory

`psp.run_nscf` Equations evaluated in each stage of the NSCF driver.
{: .page-summary }

<div class="workflow-map" data-driver="nscf" data-page="theory" data-treatment="davidson"></div>

<div class="section-cards"></div>

## <span class="n">1</span> The Kohn–Sham Hamiltonian {: #hamiltonian }

$H_\bk$ is reconstructed from UPF pseudopotentials and the converged QE valence density in Rydberg atomic units ($\hbar^2/2m = 1$).
{: .intro }

### <span class="n">1.1</span> Plane-wave basis and kinetic energy {: #ham-basis }

At each $\bk$-point, the sphere set by QE `ecutwfc` (Ha $\to$ Ry) is padded with a mask to the global maximum `ngkmax` so every $\bk$-point shares one array shape:

$$ \{|\bk+\bG\rangle : |\bk+\bG|^2 \le E_{\mathrm{cut}}\}, \qquad T_\bk(\bG,\bG') = |\bk+\bG|^2\,\delta_{\bG\bG'} \tag{1.1} $$

### <span class="n">1.2</span> Local ionic potential {: #ham-loc }

Summed over atoms $\kappa$ in $\bG$-space from UPF radial tables (with QE's $\alpha Z$ term at $\bG = 0$ in 3D, or the 2D slab cutoff below on the long-range tail when `assume_isolated = '2D'`), alongside core charge $\rho_{\mathrm{core}}$:

$$ V^{\mathrm{loc}}(\br) = \sum_\kappa v^{\mathrm{loc}}_\kappa(|\br-\boldsymbol\tau_\kappa|) \tag{1.2} $$

### <span class="n">1.3</span> Nonlocal potential {: #ham-nl }

Kleinman–Bylander projectors from radial functions $\beta_{\kappa i}$, real spherical harmonics $S_{lm}$, and UPF couplings $D_{ij}$ (spin blocks $D^{\sigma\sigma'}_{ij}$ under spin–orbit coupling, set by QE `lspinorb`):

$$ V^{\mathrm{NL}}_\bk(\bG,\bG') = \sum_{\kappa,ij} Z_{\kappa i}(\bk+\bG)\,D_{ij}\,Z^*_{\kappa j}(\bk+\bG'), \qquad Z_{\kappa i}(\mathbf K) = (-i)^{l_i}\,\beta_{\kappa i}(|\mathbf K|)\,S_{l_im_i}(\hat{\mathbf K})\,e^{-i\mathbf K\cdot\boldsymbol\tau_\kappa} \tag{1.3} $$

### <span class="n">1.4</span> Hartree and exchange–correlation {: #ham-hxc }

Built once from the QE valence density $\rho_{\mathrm{val}}$ in `charge-density.hdf5` ($\rho_{\mathrm{core}}$ enters $V^{xc}$ only):

$$ V^{\mathrm H}(\bG) = \frac{8\pi\,\rho_{\mathrm{val}}(\bG)}{|\bG|^2}\ (\bG \ne 0), \quad V^{\mathrm H}(\bG{=}0) = 0, \qquad V^{xc}(\br) = \frac{\delta E^{\mathrm{PBE}}_{xc}}{\delta\rho}\Big[\rho_{\mathrm{val}}+\rho_{\mathrm{core}}\Big](\br) \tag{1.4} $$

$V^{xc}$ uses automatic differentiation of PBE kernels; for `assume_isolated = '2D'`, $8\pi/|\bG|^2$ is multiplied by $1 - e^{-|\bG_\parallel|L_z/2}\cos(G_zL_z/2)$. Startup validation stops with an error for non-PBE functionals or magnetic runs.

### <span class="n">1.5</span> Applying $H_\bk$ {: #ham-apply }

$H_\bk$ acts matrix-free in batches of 32 vectors: $T_\bk$ diagonally in $\bG$-space, $V^{\mathrm{loc}} + V^{\mathrm H} + V^{xc}$ by IFFT–multiply–FFT on the real-space grid, and $V^{\mathrm{NL}}_\bk$ via projector GEMMs:

$$ H_\bk = T_\bk + V^{\mathrm{loc}} + V^{\mathrm{NL}}_\bk + V^{\mathrm H} + V^{xc} \tag{1.5} $$

## <span class="n">2</span> Block Davidson {: #davidson }

One compiled solver finds the lowest $N_b$ eigenpairs of $H_\bk\psi_{n\bk} = E_{n\bk}\psi_{n\bk}$ at each $\bk$-point by Rayleigh–Ritz on a growing subspace.
{: .intro }

### <span class="n">2.1</span> Initial guess {: #dav-init }

Lowest $N_b$ eigenvectors of $H_\bk$ projected onto the $2N_b$ lowest-$|\bk+\bG|^2$ plane waves per spinor component:

$$ x^{(0)}_n = \sum_{\bG \in \mathcal P} c_{n\bG}\,|\bk+\bG\rangle, \qquad |\mathcal P| = 2N_b \tag{2.1} $$

### <span class="n">2.2</span> Rayleigh–Ritz step {: #dav-rr }

Diagonalizing the subspace Hamiltonian yields Ritz pairs $(E_n, x_n)$ and residuals $r_n$; the subspace restarts from the current $N_b$ Ritz vectors whenever it would exceed $10 N_b$:

$$ H_{mn\bk} = \langle x_m|H_\bk|x_n\rangle, \qquad r_n = (H_\bk - E_n)\,x_n \tag{2.2} $$

### <span class="n">2.3</span> Preconditioner {: #dav-precond }

QE diagonal preconditioner (omitting $V^{\mathrm H}$ and $V^{xc}$, flooring $|h_\bG - E_n|$ at 0.01 Ry), normalized, orthogonalized against $\{x_m\}$, and appended:

$$ p_n(\bG) = \frac{r_n(\bG)}{h_\bG - E_n}, \qquad h_\bG = |\bk+\bG|^2 + V^{\mathrm{loc}}(\bG{=}0) + \big[V^{\mathrm{NL}}_\bk\big]_{\bG\bG} \tag{2.3} $$

### <span class="n">2.4</span> Convergence {: #dav-conv }

Every requested band must pass the relative residual test (no buffer bands); reaching 100 iterations or stalling 20 iterations without a 1% drop stops before writing output:

$$ \|r_n\| < \texttt{tol}\cdot\max(1,|E_n|), \qquad n = 1,\dots,N_b \tag{2.4} $$

## <span class="n">3</span> $\bk$-points and written bands {: #output }

$\bk$-points, occupations, and $\bG$-ordering follow QE/BerkeleyGW conventions so downstream drivers read `WFN.h5` identically to `pw2bgw.x`.
{: .intro }

### <span class="n">3.1</span> $\bk$-grid and symmetry {: #out-kgrid }

The unshifted $\Gamma$-centered grid is folded into $[-\tfrac12,\tfrac12)$ and reduced by `.save` symmetry $\{S\}$ plus time reversal (unless `nosym = true`; see [Symmetry](../../theory/symmetry.md)):

$$ \bk_{ijl} = \Big(\tfrac{i}{N_1},\tfrac{j}{N_2},\tfrac{l}{N_3}\Big), \qquad w_\bk = \frac{|\{S\bk,\,-S\bk\}|}{N_1N_2N_3} \tag{3.1} $$

### <span class="n">3.2</span> Occupations {: #out-occ }

Insulator step occupation from QE's electron count $N_{\mathrm{el}}$ (metals require QE + `pw2bgw.x`; see [Metals](../../theory/metals.md)):

$$ f_{n\bk} = \begin{cases} 1, & n \le N_{\mathrm{occ}} \\ 0, & n > N_{\mathrm{occ}} \end{cases}, \qquad N_{\mathrm{occ}} = \tfrac12\,N_{\mathrm{el}}\,n_{\mathrm{spinor}} \quad (n_{\mathrm{spin}} = 1) \tag{3.2} $$

### <span class="n">3.3</span> $\bG$-vector order {: #out-gorder }

Coefficients solved in $|\bk+\bG|^2$ order are permuted by $\pi$ to match QE's master $\bG$-list in `wfns/gvecs`:

$$ \psi_{n\bk}(\bG_{\pi(j)}) \leftarrow x_{n}(\bG_j) \tag{3.3} $$

## <span class="n">4</span> Pseudobands {: #pseudobands }

Optional post-Davidson stage compressing high conduction bands into stochastic window vectors in `<stem>_pseudobands.h5` (not yet read by downstream drivers).
{: .intro }

### <span class="n">4.1</span> Windows and filtering {: #pb-windows }

The spectrum of width $B$ above the protected bands is split into `pb_n_windows` DOS-weighted windows (fixed at $\bk_0$). Windows covered by converged Davidson bands use exact eigenvalues (or `pb_k`-point Gauss-quadrature compression when $> \texttt{pb\_k}$ states fall in a window). Higher windows filter `pb_k` random vectors by Chebyshev–Jackson order $M = \texttt{pb\_M\_max}$ (resolution $\delta E$), Ritz-rotate them, and assign Ritz eigenvalues with uniform DOS weights $n_{\mathrm{eff}}/\texttt{pb\_k}$ (folding $\sqrt{w}$ into the vectors; windows with $< 0.5$ state are zeroed):

$$ \delta E = \frac{\pi B}{M} \tag{4.1} $$

### <span class="n">4.2</span> Protected bands {: #pb-prot }

The lowest `pb_n_prot` Davidson bands are kept exact. With `pb_n_prot = 0`, bands at $\bk_0$ below the crossover ($E_F$ fixed at $0\text{ Ry}$ against absolute QE energies, so set `pb_n_prot` explicitly) are kept:

$$ E_{n\bk_0} < E_F + \frac{\pi B}{M F}, \qquad F = \texttt{pb\_F} \tag{4.2} $$

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $H_\bk, T_\bk, V^{\mathrm{loc}}, V^{\mathrm{NL}}_\bk, V^{\mathrm H}, V^{xc}$ | Kohn–Sham Hamiltonian terms (Ry) |
| $\rho_{\mathrm{val}}, \rho_{\mathrm{core}}, Z_{\kappa i}, D_{ij}$ | Valence/core densities, UPF projector form factors and couplings |
| $E_{\mathrm{cut}}, N_b, N_{\mathrm{occ}}$ | Cutoff (Ry), solved bands, occupied bands |
| $x_n, E_n, r_n, p_n, h_\bG$ | Trial vector, Ritz value, residual, preconditioned residual, preconditioner diagonal |
| $B, M, F$ | Spectral width, Chebyshev order (`pb_M_max`), crossover ratio (`pb_F`) |

## References {: #references }

1. P. Giannozzi et al., *J. Phys.: Condens. Matter* **21**, 395502 (2009).
2. E. R. Davidson, *J. Comput. Phys.* **17**, 87 (1975).
3. L. Kleinman & D. M. Bylander, *Phys. Rev. Lett.* **48**, 1425 (1982).
4. S. G. Louie, S. Froyen & M. L. Cohen, *Phys. Rev. B* **26**, 1738 (1982).
5. J. P. Perdew, K. Burke & M. Ernzerhof, *Phys. Rev. Lett.* **77**, 3865 (1996).
6. S. Ismail-Beigi, *Phys. Rev. B* **73**, 233103 (2006).
7. J. Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
8. A. R. Altman, S. Kundu & F. H. da Jornada, *Phys. Rev. Lett.* **132**, 086401 (2024).
