# The q → 0 head

`[gw] head_correction` Analytic restoration of the singular $\bq + \bG = 0$ head and local-field wings of $V_\bq(\mu,\nu)$ and $W_\bq(\mu,\nu;z)$ via mini-BZ quadrature and closed-form frequency integration.
{: .page-summary }

On a uniform $\bk$-mesh, the bare Coulomb interaction $v(\bq + \bG)$ diverges at $\bq + \bG = 0$, so that singular head term is omitted from $V_\bq(\mu,\nu)$ and $W_\bq(\mu,\nu;z)$ and integrated separately over the mini-Brillouin zone (mini-BZ) around $\Gamma$. Instead of running BerkeleyGW's shifted `WFNq` calculation along one small $\bq_0$ vector, LORRAX evaluates the long-wavelength response directly from analytic velocity matrix elements in `onebody.h5` (`/dipole`). One calculation yields the full anisotropic $3 \times 3$ optical response tensor at once—eliminating finite-$\bq_0$ direction bias, step-size tuning, and gauge mismatches between shifted and unshifted grids.

<figure class="flowchart" markdown>
[![The q→0 head: local fields, mini-BZ quadrature and the head in Σ](../assets/figures/g10.png)](../assets/figures/g10.png)
<figcaption markdown="span"><strong>Fig. G10.</strong> Analytic $\bq \to 0$ head pipeline: (1) velocity matrix elements and the $\bG \ne 0$ (headless) $\Gamma$ screening body yield the local-field-dressed tensor $S^{\mathrm{eff}}_{ab}(z)$; (2) mini-BZ quadrature and a quadrature-pinned pole model deliver closed-form $\Sigma^{\mathrm{head}}_{n\bk}$ and rank-1 BSE $\Gamma$ tiles.</figcaption>
</figure>

## Long-wavelength response and local fields {: #s-tensor }

Writing $00$ for $\bG = \bG' = 0$, the independent-particle polarizability vanishes quadratically as $\bq \to 0$ and can be written as

$$
\chi^0_{00}(\bq, z) = q_a S_{ab}(z)\,q_b,
$$

where $S_{ab}(z)$ is the $3 \times 3$ optical head tensor defined below (with Einstein summation over Cartesian axes $a, b \in \{x, y, z\}$), cancelling the $8\pi/q^2$ divergence of $v(\bq)$ into a finite directional product $v(\bq)\chi^0_{00}(\bq, z)$. Using the $\bq \to 0$ limit of the plane-wave matrix elements (from $\bk\cdot\mathbf{p}$ / $\hat{\mathbf{v}} = i[H, \br]$),

$$
\langle m,\bk + \bq | e^{i\bq\cdot\br} | n\bk \rangle = \frac{\bq\cdot\mathbf{v}_{mn\bk}}{E_{m\bk} - E_{n\bk}} + O(q^2) \qquad (m \ne n),
$$

$S_{ab}(z)$ is summed over `number_bands_chi` directly from the analytic velocity elements $v^a_{mn\bk} = \langle m\bk | \hat v_a | n\bk \rangle$ in `onebody.h5` (`/dipole`, formed by differentiating nonlocal UPF pseudopotential projectors analytically; [velocity operator](velocity-operator.md)):

$$
S_{ab}(z) = \frac{4}{V_{\mathrm{cell}} N_k\,n_{\mathrm{spin}}n_{\mathrm{spinor}}}\sum_{\bk,\,E_{m\bk} > E_{n\bk}}\frac{(f_{n\bk} - f_{m\bk})\,v^{a*}_{mn\bk}v^{b}_{mn\bk}}{\Delta_{mn\bk}\big(z^2 - \Delta_{mn\bk}^2\big)},
$$

where $\Delta_{mn\bk} = E_{m\bk} - E_{n\bk}$. Only the symmetric part of $S_{ab}$ enters $q_a S_{ab} q_b$, discarding any antisymmetric Hall part.

<span id="schur"></span><span id="sources"></span>**Microscopic local fields (RPA).** To dress $\chi^0_{00}$ with microscopic local fields, LORRAX forms the **wings** $Y^a(\br_\mu;z)$ and $Z^b(\br_\nu;z)$—the $O(q)$ coefficients of $\chi^0_{0,\mu}(\bq,z) = q_a Y^a(\br_\mu;z)$ and $\chi^0_{\nu,0}(\bq,z) = q_b Z^b(\br_\nu;z)$ coupling the macroscopic $\bG = 0$ field along Cartesian axes $a, b$ to the $\bG \ne 0$ density response on the ISDF points—and contracts them with the **headless $\Gamma$ body** $W^{\mathrm{body}}_\Gamma(\mu,\nu;z)$ (the $\bq = 0$ screened interaction restricted to $\bG, \bG' \ne 0$). Because $Y^a$ and $Z^b$ absorb the opposite $\mp i$ factors from $e^{\mp i\bq\cdot\br} \approx 1 \mp i\bq\cdot\hat{\br}$ (so $Z^b = (Y^b)^\dagger$ at $z = 0$), taking the Schur complement over $\bG, \bG' \ne 0$ enters with a `+` sign [1]—making $S^{\mathrm{eff}}_{ab}(0)$ less negative and reducing the macroscopic dielectric constant:

$$
\begin{aligned}
\chi_{00}(\bq, z) &= q_a S^{\mathrm{eff}}_{ab}(z)\,q_b, \\
S^{\mathrm{eff}}_{ab}(z) &= S_{ab}(z) + \frac{1}{V_{\mathrm{cell}}}\,Y^a(z)\,W^{\mathrm{body}}_\Gamma(z)\,Z^b(z).
\end{aligned}
$$

**Implicit BSE dipole resolvent (ladder screening).** Under `[gw] screening = "bse_ladder"`, local fields and electron–hole attraction cannot be folded separately. Instead, LORRAX evaluates the dressed $3 \times 3$ optical tensor $\Xi_{ab}(z)$ directly via an **implicit matrix-free BSE resolvent solve** (GMRES) driven by the velocity dipole vectors $d^a_{cv\bk} = v^a_{cv\bk}/\Delta_{cv\bk}$ ([ladder vertex corrections](ladder-w.md#head)). Because $\Xi_{ab}(z)$ already incorporates both microscopic local fields and the ladder rung (and reproduces the exact local-field RPA $S^{\mathrm{eff}}_{ab}(z)$ when ladder attraction is zeroed), the macroscopic Coulomb head is restored once inside the mini-BZ average without double-folding.

**Metals.** On metallic crystals, LORRAX supplements the interband tensor with an ab initio intraband response built from tetrahedron Fermi-surface weights—forming the Drude tensor $D_{ab}$ and evaluating an anisotropic Lindhard $\chi^{\mathrm{intra}}(\bq, z)$ inside the mini-BZ average that bridges the $1/\omega^2$ Drude limit ($|z| \gg q v_F$) to static Thomas–Fermi screening ($z \to 0$) without fitted plasma frequencies ([metals](metals.md#head)).

Default `[gw] head_correction = "full"` enables this head treatment ([GW keywords](../drivers/gw/keywords.md#head_correction)), including broken-TRS signed $\Gamma$ bodies and metallic screening; set `"off"` to disable or pass an HDF5 path to load dense-$\bk$ velocities. Startup gates authenticate `onebody.h5` (`/dipole`) against the wavefunction, operator type, and band window.

## Self-consistent GW (QSGW) {: #qsgw-head }

In self-consistent QSGW (`calculation = "qsgw"`), both the quasiparticle orbitals $\psi^{\mathrm{QP}}_{n\bk} = \sum_m U_{mn\bk}\psi^{\mathrm{DFT}}_{m\bk}$ and the static potential difference $\Delta H_\bk = \Delta V^{\mathrm H} + \Sigma^{\mathrm{QSGW}}_\bk - V^{xc}_\bk$ evolve at every iteration. Because $\Sigma^{\mathrm{QSGW}}_\bk$ is $\bk$-dependent, the quasiparticle velocity operator picks up an extra commutator with the position operator—evaluated via the Berry connection $\mathbf{A}_\bk$ stored in `onebody.h5` (`/parallel_transport`, [velocity operator](velocity-operator.md#forms-qp)):

$$
\hat{\mathbf{v}}^{\mathrm{QP}}_\bk = \hat{\mathbf{v}}^{\mathrm{DFT}}_\bk + \partial_\bk \Delta H_\bk - i\big[\mathbf{A}_\bk, \Delta H_\bk\big].
$$

At each QSGW iteration, LORRAX refreshes $S_{ab}(z)$ and the local-field wings $Y^a, Z^b$ (or the implicit BSE dipole resolvent in $\mathrm{QSG}\hat{W}$) using the updated QP energies and rotated velocities, controlled by `[gw] sc.head_update` (auto-selecting `"berry"` when parallel-transport links are present, else `"dft_velocity"`; `"interband_commutator"` and `"off"` are also accepted).

## Mini-BZ quadrature across geometries {: #minibz }

<span id="minibz-avg"></span>Because $\Gamma$ represents a finite mini-BZ Voronoi cell on which $v(\bq)$ and $\chi_{00}(\bq, z)$ depend on the direction and magnitude of $\bq$, LORRAX replaces $\bq = 0$ by cell averages (Ry·bohr³), screening strictly before integrating:

$$
\bar v_{00} = \langle v(\bq)\rangle_{\mathrm{mBZ}},
\qquad
\bar W_{00}(z) = \left\langle\frac{v(\bq)}{1 - v(\bq)\,\chi_{00}(\bq, z)}\right\rangle_{\mathrm{mBZ}}.
$$

Quadrature matches `[system] coulomb_truncation`:

- **3D bulk (`"none"`):** Scrambled Sobol Monte Carlo (10 replicates of $2^{18}$ points shared across frequencies); `[expert] head_minibz_average` (default `false`; setting `true` splits out the analytic Baldereschi–Tosatti sphere [1] and must match BSE).
- **2D slab (`"slab"`):** Ismail–Beigi $v(\bq) = (8\pi/q^2)(1 - e^{-z_c q}) \to 8\pi z_c/q$ (with half-cell height $z_c = \pi/b_{3z}$ [3]) carries a $1/q$ cusp, integrated deterministically on the exact 2D Wigner–Seitz polygon via Duffy triangulation [4] across a verified 16/24/32-point Gauss–Legendre ladder.
- **0D box (`"box"`):** Wigner–Seitz FFT truncation gives finite $v(\bG = 0)$ with no singularity ($\bar W_{00} = \bar v_{00}$ in `vcoul`; `lorrax gw` runs `"none"` and `"slab"`).

### 2D vacuum-independent polarizability {: #alpha-2d }

For a 2D slab in a periodic supercell of height $L_z = 2 z_c = 2\pi / b_{3z}$, the supercell dielectric tensor $\varepsilon_{\mathrm{supercell}} = I - 8\pi \operatorname{Re} S_{\mathrm{cart}}$ depends on the vacuum spacing because $S_{\mathrm{cart}} \propto 1/V_{\mathrm{cell}} = 1/(A L_z)$. Multiplying out $L_z$ gives the vacuum-independent 2D polarizability tensor (in bohr, and converted to $\text{\AA}$ in the GW log):

$$
\alpha_{\mathrm{2D}} = -2 L_z \operatorname{Re} S_{\mathrm{cart}} = \frac{L_z}{4\pi}\big(\varepsilon_{\mathrm{supercell}} - I\big),
$$

so that the long-wavelength 2D dielectric function takes the standard linear-in-$q_\parallel$ Rytova–Keldysh form with screening length $r_0 = 2\pi \alpha_{\mathrm{2D}}$:

$$
\varepsilon_{\mathrm{2D}}(\bq_\parallel) = 1 + 2\pi \hat{\bq}_\parallel^\top \alpha_{\mathrm{2D}} \hat{\bq}_\parallel\, q_\parallel = 1 + r_0(\hat{\bq}_\parallel)\, q_\parallel.
$$

LORRAX reports both the full $3\times 3$ Cartesian supercell dielectric tensor and $\alpha_{\mathrm{2D}}$ for the independent-particle DFT head (`eps_0`) and the local-field-dressed RPA head (`eps_M(0)`). See [2D material $\bk$-grid convergence](../using/berkeleygw-users.md#2d-convergence) for the measured 1,204-band monolayer MoS$_2$ convergence benchmark (`18×18` within 16 meV, `24×24` within 5 meV without NNS).

## Frequency quadrature and analytic integration {: #poles }

<span id="poles-samples"></span><span id="poles-fit"></span>To perform $\Sigma$'s frequency integral analytically, LORRAX represents $\bar W^c_{00}(z) = \bar W_{00}(z) - \bar v_{00}$ as causal poles $\sum_p R_p[(z - \Omega_p)^{-1} - (z + \Omega_p)^{-1}]$ ($\mathrm{Im}\,\Omega_p \le 0$). On `"tangential"` runs, LORRAX evaluates $\bar W^c_{00}(z)$ on two lines above the real axis alongside a **24-point Gauss–Legendre imaginary-axis quadrature** for the on-shell slope moment $M_{-1} = \frac{1}{\pi}\int_0^\infty d\xi\,[\bar W^c_{00}(i\xi) - \bar W^c_{00}(0^+)]/\xi^2$ (proportional to $-\partial_\omega\Sigma^{\mathrm{head}}|_{E_{n\bk}}$). A compact Loewner solve pins both $\bar W^c_{00}(0)$ and $M_{-1}$ identically, so on-shell $\Sigma^{\mathrm{head}}_{n\bk}(E_{n\bk})$ and $\partial\Sigma^{\mathrm{head}}/\partial\omega$ match exact quadrature to machine precision. Plasmon-pole models fit one pole (`"gn_ppm"` at $0, i\omega_p$; `"hl_ppm"` via the $f$-sum rule $\Omega_h^2 = \omega_{\mathrm{pl}}^2/[1 - \bar W_{00}(0)/\bar v_{00}]$ [2]); `"cohsex"` uses static $\bar W_{00}(0)$.

## Head injection into Σ and BSE {: #sigma }

<span id="sigma-x"></span><span id="sigma-c"></span>Because $\langle m,\bk + \bq | e^{i\bq\cdot\br} | n\bk \rangle \to \delta_{mn}$ as $\bq \to 0$, $\Sigma$ adds the head strictly on the diagonal (bypassing ISDF compression error at $\bq \to 0$; odd wings cancel over the centrosymmetric mini-BZ under $\bq \to -\bq$):

$$
\begin{aligned}
\Sigma^{\mathrm{head}}_{n\bk}(\omega) = \frac{1}{V_{\mathrm{cell}} N_k}\Bigg\{&-\bar v_{00}f_{n\bk} \\
&+ \sum_p R_p\left[\frac{1 - f_{n\bk}}{\omega - E_{n\bk} - \Omega_p} + \frac{f_{n\bk}}{\omega - E_{n\bk} + \Omega_p}\right]\Bigg\}.
\end{aligned}
$$

Exchange keeps $-\bar v_{00}f_{n\bk}/(V_{\mathrm{cell}}N_k)$; on shell ($\omega = E_{n\bk}$), the correlation part $\Sigma^{c,\mathrm{head}}_{n\bk}(E_{n\bk})$ of every dynamic route reduces to $(\tfrac{1}{2} - f_{n\bk})\bar W^c_{00}(0)/(V_{\mathrm{cell}}N_k)$, matching COHSEX. <span id="bse-scalars"></span>`tmp/interactions.h5` persists `vhead`, `whead`, and `S_cart_head`; BSE injects rank-1 tiles $V_\Gamma(\mu,\nu) \mathrel{+}= (\bar v_{00}/V_{\mathrm{cell}})g^*_0(\mu) g_0(\nu)$ and $W_\Gamma(\mu,\nu;0) \mathrel{+}= (\bar W_{00}(0)/V_{\mathrm{cell}})g^*_0(\mu) g_0(\nu)$ ($g_0(\mu) = \zeta_{\Gamma\mu}(\mathbf 0)$), or rescales under `kgrid_fine` via [W range splitting](w-range-splitting.md) ([BSE theory](../drivers/bse/theory.md)).

## BerkeleyGW comparisons {: #bgw }

<span id="bgw-impose"></span>For parity with BerkeleyGW's shifted-$\bq_0$ head, `[expert]` overrides `vhead`, `whead_0freq`, and `whead_imfreq` (Ry·bohr³) impose $\bar v_{00} \leftrightarrow \texttt{vcoul}(\bq_0)$ and $\bar W_{00}(0) \leftrightarrow \bar v_{00}\varepsilon^{-1}_{00}(\bq_0, 0)$; `wcoul0_source = "epshead"` imports `eps0mat.h5`.

## References

1. Adler, *Phys. Rev.* **126**, 413 (1962); Wiser, *Phys. Rev.* **129**, 62 (1963); Baldereschi & Tosatti, *Phys. Rev. B* **17**, 4710 (1978).
2. Hybertsen & Louie, *Phys. Rev. B* **34**, 5390 (1986); Godby & Needs, *Phys. Rev. Lett.* **62**, 1169 (1989).
3. Ismail-Beigi, *Phys. Rev. B* **73**, 233103 (2006); Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
4. Leon et al., *Phys. Rev. B* **104**, 115157 (2021); Duffy, *SIAM J. Numer. Anal.* **19**, 1260 (1982).
