---
driver: bse
page: theory
---

# Theory

`bse.bse_jax` Equations evaluated at each stage of the optical Bethe–Salpeter solver.
{: .page-summary }

<div class="workflow-map" data-driver="bse" data-page="theory"></div>

In LORRAX, every quantity entering the optical Bethe–Salpeter equation at $\bQ = 0$ comes from the ISDF restart bundle left behind by GW or compressed by [`gw.downfold_cli`](../../utilities/downfold.md): wavefunctions at the $N_\mu$ interpolation points $\br_\mu$, band energies, bare exchange $V_\bq(\mu,\nu)$, and the static screened interaction $W_\bq(\mu,\nu;0)$. Rather than assembling the full electron–hole Hamiltonian, LORRAX applies it matrix-free in the ISDF basis, keeping the direct term at $O(N_k \log N_k)$ through FFT convolution and solving for the lowest excitons by distributed block Davidson.

## Bands, quasiparticle energies, and static W {: #grid }

<span id="grid-window"></span>The BSE acts in the space of vertical electron–hole transitions $|cv\bk\rangle$ pairing $n_v$ valence bands below the highest occupied band $n_{\mathrm{occ}}$ with $n_c$ conduction bands above it on the active BSE grid of $N_k$ points:

$$
v \in [\,n_{\mathrm{occ}} - n_v,\; n_{\mathrm{occ}}\,), \qquad c \in [\,n_{\mathrm{occ}},\; n_{\mathrm{occ}} + n_c\,), \qquad N = n_c\, n_v\, N_k.
$$

Every band in this window must lie inside both legs of the GW run's $\zeta$-fit window, because the direct kernel involves $v v'$ and $c c'$ pair densities. Under the default `band_degeneracy = "strict"`, placing a window edge inside a degenerate multiplet (within 1 meV) stops the run and prints valid band counts; setting `band_degeneracy = "snap"` widens the window outward so multiplets stay intact.

<span id="grid-qp"></span>The restart bundle stores mean-field band energies $E_{n\bk}$ on the coarse GW grid $\bk_{\mathrm{co}}$. When `eqp_corrections` points to `eqp1.dat`, LORRAX unfolds the quasiparticle energies from the irreducible wedge by crystal symmetry, $E^{\mathrm{QP}}_{n, S\bk_{\mathrm{irr}}} = E^{\mathrm{QP}}_{n\bk_{\mathrm{irr}}}$, replacing the energies on the diagonal of the Hamiltonian while leaving the wavefunctions unchanged. Passing `qp_wfn_rotations.h5` (or `"auto"` in a QSGW directory) rotates the states themselves into the eigenbasis of the QSGW Hamiltonian.

<span id="grid-bands"></span>When `kgrid_fine` is set, LORRAX runs one in-memory H-transform over the coarse GW band window to obtain both the wavefunctions at the centroids and the quasiparticle energies at every fine point $\bk_{\mathrm{fi}}$, requiring no fine-grid DFT run:

$$
\big\{\psi_{n\bk_{\mathrm{co}}}(\br_\mu),\, E^{\mathrm{QP}}_{n\bk_{\mathrm{co}}}\big\} \;\longrightarrow\; \big\{\psi_{n\bk_{\mathrm{fi}}}(\br_\mu),\, E^{\mathrm{QP}}_{n\bk_{\mathrm{fi}}}\big\}, \qquad n \in [\,n_{\mathrm{occ}} - n_v,\; n_{\mathrm{occ}} + n_c\,).
$$

Each fine axis must be at least as dense as the coarse axis, though the two grids do not have to be commensurate. Keep `number_cond_bands_coarse` at least four bands above `ncond` so the highest interpolated conduction states remain accurate. For large fine grids, `htransform` uses unified `1-R` streaming over real-space lattice vectors $\bR$ so the interpolated Hamiltonian and wavefunctions never exceed device headroom; the nodal Galerkin construction is detailed on the [htransform](../../utilities/htransform.md#how) page. Below, $\bk$ always denotes the active BSE grid.

<span id="grid-w"></span>Static screening $W_\bq(\mu,\nu;0)$ comes from the stored Dyson $W(0)$ in the restart bundle (or $V + W^c(0)$ for QSGW and four-component tangential runs; on non-MPA bundles missing `W0_qmunu`, LORRAX rebuilds static Dyson $W(0)$ in memory). On the coarse grid, the $\bq \to 0$ heads enter as rank-one $\Gamma$ contributions built from $g_0(\mu) = \zeta_{\bq=0,\mu}(\bG = 0)$,

$$
V_{\bq=0}(\mu,\nu) \mathrel{+}= \frac{V^{\mathrm{head}}}{\Omega_{\mathrm{cell}}}\, g_0^*(\mu)\, g_0(\nu), \qquad
W_{\bq=0}(\mu,\nu;0) \mathrel{+}= \frac{W^{\mathrm{head}}}{\Omega_{\mathrm{cell}}}\, g_0^*(\mu)\, g_0(\nu),
$$

where $\Omega_{\mathrm{cell}}$ is the unit-cell volume, and a single inverse transform produces $W_\bR = \mathrm{IFFT}_{\bq\to\bR} W_\bq$ for the direct kernel.

Under `kgrid_fine`, direct Fourier interpolation of $W_\bq$ would ring badly because of the $1/q^2$ head in bulk crystals and the non-analytic $G_z \ne 0$ plane waves in 2D slabs. LORRAX therefore splits $W_\bq$ into a smooth short-range remainder $W^{\mathrm{SR}}_\bq$ and a singular long-range part $W^{\mathrm{LR}}_\bq = w(|\bq|)\,\tilde\zeta^\dagger_\bq [v_L^{-1} - P_\bq]^{-1}\tilde\zeta_\bq / \Omega_{\mathrm{cell}}$ reconstructed from `W0_lr` ([Short- and long-range W](../../theory/w-range-splitting.md)). Instead of transforming to fine $\bq$ and round-tripping through a full fine FFT, LORRAX assembles the fine real-space interaction $W_\bR^{\mathrm{fi}}$ directly in real space using unitary FFT normalization $1/\sqrt{N_{k,\mathrm{fi}}}$:

$$
W_{\bR}^{\mathrm{fi}}(\mu,\nu) = \big[W^{\mathrm{SR}}\big]_{\bR}^{\mathrm{fi}}(\mu,\nu) + \mathrm{IFFT}_{\bq_{\mathrm{fi}}\to\bR}\!\big[w(|\bq_{\mathrm{fi}}|)\,W^{\mathrm{LR}}_{\bq_{\mathrm{fi}}}(\mu,\nu)\big] + \frac{h_{\mathrm{fi}}}{\Omega_{\mathrm{cell}}\sqrt{N_{k,\mathrm{fi}}}}\, g_0^*(\mu)\, g_0(\nu).
$$

Building $W_\bR^{\mathrm{fi}}$ directly in real space eliminates the fine $\mathrm{FFT}\to\mathrm{IFFT}$ round-trip, halves peak fine-$W$ memory, and supports non-commensurate grids cleanly. Because [`gw.downfold_cli`](../../utilities/downfold.md) transports `W0_lr` onto the compact basis $N_{\mu_S}$, the same direct real-space assembly runs unchanged on downfolded bundles.

<figure class="flowchart" markdown>
[![Static W for the BSE](../../assets/figures/b4.png)](../../assets/figures/b4.png)
<figcaption markdown="span"><strong>Fig. B4.</strong> Static $W$ densification for the BSE across three stages: forming static $W(0)$ and plane-wave polarizability blocks on the GW grid, taking the Schur complement on the long-range plane waves $\bG_L$, and assembling the fine-grid interaction in real space with the $\bq = 0$ head (see [Short- and long-range W](../../theory/w-range-splitting.md#c1)).</figcaption>
</figure>

<span id="grid-v"></span>For $\bQ = 0$ bare exchange, only the $\bq = 0$ tile $V_{\bq=0}(\mu,\nu)$ enters. Because its body depends only on the centroids and the $\bG$-sphere and never sees the $\bk$-grid, it transfers to the fine grid unchanged unless `head_minibz_average = true` updates the fine mini-BZ head scalar. At $\bQ = 0$, that head term is annihilated by Bloch orthogonality $\langle u_{c\bk}|u_{v\bk}\rangle = 0$ up to the ISDF residual anyway.

## The BSE Hamiltonian {: #ham }

<span id="ham-tda"></span>In the default Tamm–Dancoff approximation (TDA), LORRAX diagonalizes the Hermitian resonant block $A$, coupling vertical transitions through the bare exchange $V$ and the attractive statically screened direct interaction $W$:

$$
\langle cv\bk|A|c'v'\bk'\rangle = \big(E^{\mathrm{QP}}_{c\bk} - E^{\mathrm{QP}}_{v\bk}\big)\,\delta_{cc'}\delta_{vv'}\delta_{\bk\bk'} + w_x\,\langle cv\bk|V|c'v'\bk'\rangle - \langle cv\bk|W|c'v'\bk'\rangle.
$$

<span id="ham-kernel"></span>In the ISDF basis, the bare exchange is a $\bq = 0$ product of transition densities $M_{cv\bk}(\br_\mu)$, whereas the direct interaction couples $\bk$ to $\bk'$ through $W$ evaluated at momentum transfer $\bk - \bk'$:

$$
\begin{aligned}
\langle cv\bk|V|c'v'\bk'\rangle &= \frac{1}{N_k}\sum_{\mu\nu} M_{cv\bk}(\br_\mu)\, V_{\bq=0}(\mu,\nu)\, M^*_{c'v'\bk'}(\br_\nu), \qquad M_{cv\bk}(\br_\mu) = \sum_s \psi^*_{c\bk,s}(\br_\mu)\psi_{v\bk,s}(\br_\mu),\\
\langle cv\bk|W|c'v'\bk'\rangle &= \frac{1}{N_k}\sum_{\mu\nu}\sum_{ts} \big(\psi^*_{c\bk,t}\psi_{c'\bk',t}\big)(\br_\mu)\, W_{\bk-\bk'}(\mu,\nu;0)\, \big(\psi_{v\bk,s}\psi^*_{v'\bk',s}\big)(\br_\nu).
\end{aligned}
$$

Here $s$ and $t$ index spinor components, and $W$ is the charge-sector static interaction (taking $W_{CC}(0)$ for four-component runs).

<span id="ham-spin"></span>A spin-restricted calculation stores one of two degenerate spin channels per transition, while a spinor calculation already sums both components inside $M_{cv\bk}$. Consequently, the exchange spin weight is $w_x = 2$ for spin-restricted singlets with $n_{\mathrm{spinor}} = 1$, and $w_x = 1$ for two-component spinors with $n_{\mathrm{spinor}} = 2$. For non-spinor wavefunctions, `spin_channel = "triplet"` drops the exchange ($w_x = 0$); setting `spin_channel = "rpa"` drops the direct term $W$ altogether, yielding the RPA local-field kernel $D + w_x V$.

<span id="ham-full"></span>When `full_bse = true`, resonant excitations $X^S$ couple to antiresonant de-excitations $Y^S$ through the complex-symmetric block $B = w_x V^B - W^B$:

$$
\begin{pmatrix} A & B \\ -B^* & -A^* \end{pmatrix}\begin{pmatrix} X^S \\ Y^S \end{pmatrix} = \Omega_S \begin{pmatrix} X^S \\ Y^S \end{pmatrix}, \qquad X^{S\dagger}X^S - Y^{S\dagger}Y^S = 1.
$$

Whenever the stability matrix $\begin{pmatrix}A & B \\ B^* & A^*\end{pmatrix}$ is positive definite, all eigenvalues are real and occur in exact $\pm\Omega_S$ pairs.

## Matrix-free Hamiltonian action {: #hx }

<span id="hx-sum"></span>Because LORRAX never materializes $H$, TDA Davidson, full-BSE Davidson, Haydock recursion, and GW ladder screening ([Ladder vertex corrections](../../theory/ladder-w.md)) all access $H$ solely through its action on trial vectors $X_{cv\bk}$:

$$
(HX)_{cv\bk} = \big(E^{\mathrm{QP}}_{c\bk} - E^{\mathrm{QP}}_{v\bk}\big)X_{cv\bk} + (VX)_{cv\bk} - (WX)_{cv\bk}.
$$

<span id="hx-x"></span>The bare exchange is a low-rank product through the $N_\mu$ centroids. LORRAX contracts the trial vector into a transition density $\rho(\br_\mu)$, applies $V_{\bq=0}$ once, and projects the resulting potential back onto the transitions:

$$
\rho(\br_\mu) = \frac{w_x}{\sqrt{N_k}}\sum_{c'v'\bk'}\psi_{c'\bk'}(\br_\mu)\psi^*_{v'\bk'}(\br_\mu)\,X_{c'v'\bk'}, \qquad
(VX)_{cv\bk} = \frac{1}{\sqrt{N_k}}\sum_\mu \psi^*_{c\bk}(\br_\mu)\psi_{v\bk}(\br_\mu)\,\big(V_{\bq=0}\rho\big)(\mu).
$$

For large band windows where storing the pair tensor $M_{cv\bk}(\br_\mu)$ would consume too much memory, LORRAX automatically switches to contracting $\psi_c$ and $\psi_v$ on the fly with the exact same result.

<span id="hx-d"></span>In the direct term, transforming $X_{cv\bk}$ into a real-space electron–hole amplitude $\Phi_\bk(\br_\mu,\br_\nu)$ turns the $O(N_k^2)$ sum over $\bk'$ against $W_{\bk-\bk'}$ into an $O(N_k \log N_k)$ convolution evaluated by unitary FFT against the precomputed real-space tensor $W_\bR$:

$$
\Phi_{\bk}(\br_\mu,\br_\nu) = \sum_{cv}\psi_{c\bk}(\br_\mu)\,X_{cv\bk}\,\psi^*_{v\bk}(\br_\nu), \qquad
(W\Phi)_\bk = \mathrm{FFT}_{\bR\to\bk}\!\Big[W_\bR(\mu,\nu)\,\mathrm{IFFT}_{\bk\to\bR}\Phi_\bk(\br_\mu,\br_\nu)\Big],
$$

followed by decoding back to the transition basis, $(WX)_{cv\bk} = \frac{1}{\sqrt{N_k}}\sum_{\mu\nu}\psi^*_{c\bk}(\br_\mu)(W\Phi)_\bk(\br_\mu,\br_\nu)\psi_{v\bk}(\br_\nu)$ (with spinor indices summed implicitly). Before the eigensolve begins, `maybe_real_w_r` checks whether $\max|\mathrm{Im}\,W_\bR| < 10^{-12}\max|W_\bR|$ across the mesh and compresses `complex128` $W_\bR$ to real `float64` whenever it holds (typical for physical static $W_\bR$ in real/time-reversal gauges and static retarded $W_\bR$ even with spin–orbit coupling), halving $W_\bR$ storage, HBM bandwidth, and direct-kernel multiply work while leaving genuinely complex $W_\bR$ untouched. Full BSE reuses the exact same exchange and direct kernels by combining the resonant and antiresonant blocks into paired actions on $(X, Y)$.

<figure class="flowchart" markdown>
[![The BSE matvec](../../assets/figures/b2.png)](../../assets/figures/b2.png)
<figcaption><strong>Fig. B2.</strong> Matrix-free Tamm–Dancoff action in three stages: bare exchange through the transition density $\rho(\br_\mu)$, direct attraction as a $\bk$-space FFT convolution with $W_\bR$, and final assembly into $(HX)_{cv\bk}$.</figcaption>
</figure>

## Iterative diagonalization {: #solve }

<span id="solve-krylov"></span>To find the lowest excitons without building $H$, LORRAX runs distributed block Davidson. At each step, the solver projects $H$ onto an orthonormal search subspace $Q = [q_1, \ldots, q_m]$, solves the small projected eigenproblem $Q^\dagger H Q\, y_S = \Omega_S y_S$ with Ritz vectors $A^S = Q y_S$, and appends preconditioned residuals for every unconverged root:

$$
|r_S\rangle = (H - \Omega_S)|S\rangle, \qquad t_{S,cv\bk} = \frac{r_{S,cv\bk}}{H_{\mathrm{diag}, cv\bk} - \Omega_S + \epsilon}.
$$

Here $\epsilon$ is `davidson_eps_shift`, and $H_{\mathrm{diag}}$ is either the exact diagonal of $H$ under the default `davidson_precond = "exact"` or the bare transition energy $E^{\mathrm{QP}}_{c\bk} - E^{\mathrm{QP}}_{v\bk}$ under `"bare"`. The iteration stops once $\lVert r_S\rVert$ falls below `davidson_tol_mev` (0.01 meV by default) for every requested root. LORRAX also tracks `davidson_margin` extra buffer roots (default 8) above the requested count so multiplets at the top of the window converge whole, and restarts cleanly whenever the basis reaches `davidson_m_max`.

<span id="solve-routes"></span>Three solver routes cover TDA, full BSE, and small-system reference checks:

| Route | Settings | Returns | Notes |
|---|---|---|---|
| TDA Davidson | default | $\Omega_S$, $A^S$ | Standard production solver; restarts at `davidson_m_max`. |
| Full BSE, Davidson | `full_bse = true` | $\Omega_S$, $(X^S, Y^S)$ | Structure-preserving paired subspace $(X, Y)$ and $(\bar{Y}, \bar{X})$ that maintains exact $\pm\Omega_S$ symmetry. |
| Full BSE, dense | `full_bse = true`, `[expert] full_bse_solver = "dense"` | $\Omega_S$, $(X^S, Y^S)$ | Explicit Hermitian-definite pencil diagonalization for at most 4096 transitions, used as a reference check. |

<figure class="flowchart" markdown>
[![BSE eigenpairs](../../assets/figures/b3.png)](../../assets/figures/b3.png)
<figcaption><strong>Fig. B3.</strong> BSE eigensolvers: iterative Davidson projection in a growing subspace of preconditioned residuals, alongside the dense full-BSE definite pencil for small reference systems.</figcaption>
</figure>

## Dipoles and optical absorption {: #abs }

<span id="abs-dip"></span>Optical oscillator strengths require transition dipoles from `dipole.h5`, which stores velocity matrix elements $\langle c\bk|\hat v_\alpha|v\bk\rangle$ (or momentum $\hat p_\alpha$ when built with [`--skip-vnl`](../../utilities/dipole.md#-skip-vnl)). LORRAX forms the position dipole using the dipole file's own band energies, so applying `eqp_corrections` shifts the BSE Hamiltonian without rescaling the dipoles; under `kgrid_fine`, the dipoles are interpolated alongside the bands.

<span id="abs-ds"></span>Contracting the transition dipoles with each converged exciton state gives the exciton dipole along polarization $\alpha$, with both resonant and antiresonant amplitudes entering under `full_bse`:

$$
d^\alpha_{cv\bk} = \frac{\langle c\bk|\hat v_\alpha|v\bk\rangle}{E_{c\bk} - E_{v\bk}} = i\,\langle c\bk|\hat r_\alpha|v\bk\rangle, \qquad
d^\alpha_S = \sum_{cv\bk} \left( X^S_{cv\bk}\, d^{\alpha*}_{cv\bk} - Y^S_{cv\bk}\, d^{\alpha}_{cv\bk} \right) = -i\,\langle 0|\hat r_\alpha|S\rangle,
$$

where $X^S = A^S$ and $Y^S = 0$ in TDA. Because the exchange block $B$ pairs $Y^S$ with the conjugate pair density $\rho^*_{cv\bk} = \psi^*_{c\bk}\psi_{v\bk}$, the de-excitation enters with the minus sign $-Y^S d^\alpha$. The left eigenvector is $(X^S, -Y^S)$, so left and right dipoles coincide and only $|d^\alpha_S|^2$ enters absorption. With the normalization $X^{S\dagger}X^S - Y^{S\dagger}Y^S = 1$, the first moment satisfies

$$
\sum_S \Omega_S\,|d^\alpha_S|^2 = d^{\alpha\dagger} A\,d^\alpha + \mathrm{Re}\!\left(d^{\alpha\dagger} B\,d^{\alpha*}\right).
$$

Under the pure RPA local-field kernel (`spin_channel = "rpa"`) on a time-reversal-symmetric window, the exchange terms cancel and full BSE obeys the window $f$-sum rule $\sum_S \Omega_S |d^\alpha_S|^2 = \sum_{cv\bk} \Delta E_{cv\bk} |d^\alpha_{cv\bk}|^2$, whereas TDA omits $d^{\alpha\dagger} K^x d^\alpha$. Including $W$ breaks the window sum rule in both approximations.

<span id="abs-eps"></span><span id="abs-kk"></span>The imaginary part of the macroscopic dielectric function is a broadened sum over the positive-frequency excitons, using a Gaussian line shape $G_\eta$ by default or a Lorentzian $L_\eta$ when `broadening_type = "lorentzian"`:

$$
\varepsilon^\alpha_2(\omega) = \kappa\sum_S |d^\alpha_S|^2\,\delta_\eta(\omega - \Omega_S), \qquad
G_\eta(x) = \frac{1}{\sqrt{2\pi}\,\eta}\,e^{-x^2/(2\eta^2)}, \quad
L_\eta(x) = \frac{\eta/\pi}{x^2 + \eta^2}, \qquad
\kappa = \frac{16\pi^2}{\Omega_{\mathrm{cell}}\, N_k\, n_{\mathrm{spin}}\, n_{\mathrm{spinor}}},
$$

where $\eta$ is `energy_resolution`. The real part $\varepsilon_1(\omega)$ follows from a Kramers–Kronig principal-value integral over the output frequency grid, and the independent-particle spectrum $\varepsilon^{0,\alpha}_2(\omega)$ replaces $(\Omega_S, d^\alpha_S)$ with the bare transitions $(E^{\mathrm{QP}}_{c\bk} - E^{\mathrm{QP}}_{v\bk}, d^\alpha_{cv\bk})$.

<span id="abs-haydock"></span>When you need the absorption spectrum across the entire band window rather than only the lowest Davidson states, setting `haydock = true` runs a Lanczos recursion on the TDA Hamiltonian starting from the dipole vector $|d_\alpha\rangle = \sum_{cv\bk} d^\alpha_{cv\bk}|cv\bk\rangle$ for `number_iterations` steps. The resulting tridiagonal coefficients $a_n$ and $b_n$ yield the spectrum directly as a continued fraction without forming any eigenvectors:

$$
\varepsilon^\alpha_2(\omega) = -\frac{\kappa}{\pi}\,\lVert d_\alpha\rVert^2\,\mathrm{Im}\,g^\alpha(\omega + i\eta), \qquad g^\alpha(z) = \cfrac{1}{z - a_1 - \cfrac{b_1^2}{z - a_2 - \cfrac{b_2^2}{z - a_3 - \cdots}}}.
$$

## References {: #refs }

1. M. Rohlfing and S. G. Louie, *Phys. Rev. B* **62**, 4927 (2000).
2. G. Onida, L. Reining, and A. Rubio, *Rev. Mod. Phys.* **74**, 601 (2002).
3. J. Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
4. R. Haydock, V. Heine, and M. J. Kelly, *J. Phys. C* **5**, 2845 (1972).
5. E. R. Davidson, *J. Comput. Phys.* **17**, 87 (1975).
6. M. Shao, F. H. da Jornada, C. Yang, J. Deslippe, and S. G. Louie, *Linear Algebra Appl.* **488**, 148 (2016).
7. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015).
