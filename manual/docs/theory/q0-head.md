# The q → 0 head

`[gw] head_correction` Analytic restoration of the singular $\bq+\bG=0$ head and local-field wings of $V$ and $W$ via mini-BZ quadrature and closed-form frequency integration.
{: .page-summary }

On a uniform $\bk$-mesh, the bare Coulomb interaction $v(\bq+\bG)$ diverges at $\bq+\bG=0$, leaving that singular head term out of $V_\bq(\mu,\nu)$ and $W_\bq(\mu,\nu;z)$ where it must be integrated over the mini-Brillouin zone (mini-BZ) around $\Gamma$. Instead of running BerkeleyGW's shifted `WFNq` calculation along a single small $\bq_0$ vector, LORRAX constructs the long-wavelength response directly from analytic velocity matrix elements in `onebody.h5` (`/dipole`). One evaluation delivers the full anisotropic $3\times 3$ optical response tensor at once—avoiding finite-$\bq_0$ direction bias, step-size tuning, and wavefunction gauge mismatch between shifted and unshifted grids. After folding in microscopic local fields and integrating over the mini-BZ, LORRAX injects the analytic head directly onto diagonal self-energy elements (bypassing ISDF compression error at $\bq\to 0$) and as rank-1 $\Gamma$ corrections in BSE.

<figure class="flowchart" markdown>
[![The q→0 head: local fields, mini-BZ quadrature and the head in Σ](../assets/figures/g10.png)](../assets/figures/g10.png)
<figcaption markdown="span"><strong>Fig. G10.</strong> Analytic $\bq\to 0$ head pipeline: (1) velocity matrix elements and the $\bG\ne 0$ (headless) $\Gamma$ screening body yield the local-field-dressed tensor $S^{\mathrm{eff}}_{ab}(z)$; (2) mini-BZ quadrature and a quadrature-pinned pole model deliver closed-form $\Sigma^{\mathrm{head}}_{n\bk}$ and rank-1 BSE $\Gamma$ tiles.</figcaption>
</figure>

## Long-wavelength response and local fields {: #s-tensor }

Writing $00$ for $\bG=\bG'=0$, $\chi^0_{00}(\bq,z)=q_a S_{ab}(z)q_b$ vanishes as $q^2$ while $v(\bq)=8\pi/q^2$ diverges, leaving a finite directional product $v\chi^0_{00}$. Summed over `number_bands_chi` using velocity elements $v^a_{mn\bk}=\langle m\bk|\hat v_a|n\bk\rangle$ from `onebody.h5` (`/dipole`, [velocity operator](velocity-operator.md)),

$$
S_{ab}(z)=\frac{4}{V_{\mathrm{cell}} N_k\,n_{\mathrm{spin}}n_{\mathrm{spinor}}}\sum_{\bk,E_{m\bk}>E_{n\bk}}\frac{(f_{n\bk}-f_{m\bk})\,v^{a*}_{mn\bk}v^{b}_{mn\bk}}{\Delta_{mn\bk}[(z+i\eta)^2-\Delta_{mn\bk}^2]},\qquad
\Delta_{mn\bk}=E_{m\bk}-E_{n\bk}.
$$

Only the symmetric part of $S_{ab}$ enters $q_a S_{ab} q_b$, discarding any Hall term. <span id="schur"></span><span id="sources"></span>To include microscopic local fields, LORRAX defines the **wings** $Y^a(\br_\mu;z)$ and $Z^b(\br_\nu;z)$ as the $O(q)$ polarizability vectors coupling the macroscopic $\bG=0$ field (along Cartesian axes $a,b$) to the $\bG\ne 0$ density response on the ISDF points, and the **headless $\Gamma$ body** $W^{\mathrm{body}}_\Gamma(\mu,\nu;z)$ as the $\bq=0$ screened interaction evaluated strictly on the non-singular $\bG,\bG'\ne 0$ channels. Taking the Schur complement over $\bG,\bG'\ne 0$ folds these local fields into the effective long-wavelength tensor $S^{\mathrm{eff}}_{ab}(z)$ [1]:

$$
\chi_{00}(\bq,z)=q_a S^{\mathrm{eff}}_{ab}(z)\,q_b,\qquad
S^{\mathrm{eff}}_{ab}(z)=S_{ab}(z)+\frac{1}{V_{\mathrm{cell}}}\,Y^a(z)\,W^{\mathrm{body}}_\Gamma(z)\,Z^b(z).
$$

This fold runs under default `[gw] head_correction = "auto"` or `"full"` ([GW keywords](../drivers/gw/keywords.md#head_correction)), covering broken-TRS signed $\Gamma$ bodies and metallic Drude/Thomas–Fermi screening ([metals](metals.md#head)). Under `screening = "bse_ladder"`, the resolvent supplies dressed local fields without double-folding ([ladder vertex corrections](ladder-w.md#head)), while four-component `full_tangential` uses the direct four-current head. In QSGW, `sc.head_update` (`"berry"` or `"dft_velocity"`) refreshes velocities at every iteration. Setting `head_correction = "off"` disables the head, whereas supplying an HDF5 path loads dense-$\bk$ velocities. Startup gates authenticate `onebody.h5` (`/dipole`) against the wavefunction, operator type, and band window.

## Mini-BZ quadrature across geometries {: #minibz }

<span id="minibz-avg"></span>Because $\Gamma$ represents a finite mini-BZ Voronoi cell where $v(\bq)$ and $\chi_{00}(\bq,z)$ depend on the direction and magnitude of $\bq$, LORRAX replaces $\bq=0$ by cell averages (Ry·bohr³), screening strictly before integrating:

$$
\bar v_{00}=\langle v(\bq)\rangle_{\mathrm{mBZ}},\qquad
\bar W_{00}(z)=\left\langle\frac{v(\bq)}{1-v(\bq)\,\chi_{00}(\bq,z)}\right\rangle_{\mathrm{mBZ}}.
$$

Quadrature follows `[system] coulomb_truncation`:

- **3D bulk (`"none"`):** Scrambled Sobol Monte Carlo (10 replicates of $2^{18}$ points shared across frequencies); `[expert] head_minibz_average = true` splits out the analytic Baldereschi–Tosatti sphere [1] (must match BSE).
- **2D slab (`"slab"`):** Ismail–Beigi $v(\bq)=(8\pi/q^2)(1-e^{-z_c q})\to 8\pi z_c/q$ carries a $1/q$ cusp [3], integrated deterministically on the exact 2D Wigner–Seitz polygon via Duffy triangulation [4] across a verified 16/24/32-point Gauss–Legendre ladder.
- **0D box (`"box"`):** Wigner–Seitz FFT truncation gives finite $v(\bG=0)$ with no singularity ($\bar W_{00}=\bar v_{00}$ in `vcoul`; `lorrax gw` runs `"none"` and `"slab"`).

## Frequency quadrature and analytic integration {: #poles }

<span id="poles-samples"></span><span id="poles-fit"></span>To close $\Sigma$'s frequency integral analytically, LORRAX represents $\bar W^c_{00}(z)=\bar W_{00}(z)-\bar v_{00}$ as causal poles $\sum_j R_j[(z-\Omega_j)^{-1}-(z+\Omega_j)^{-1}]$ ($\mathrm{Im}\,\Omega_j<0$). On `"tangential"` runs, LORRAX evaluates $\bar W^c_{00}(z)$ on two lines above the real axis alongside a **24-point Gauss–Legendre imaginary-axis quadrature** for $M_1=\frac{1}{\pi}\int_0^\infty d\xi\,[\bar W^c_{00}(i\xi)-\bar W^c_{00}(0^+)]/\xi^2$. A compact Loewner solve pins both $\bar W^c_{00}(0)$ and $M_1$ identically, so on-shell $\Sigma^{\mathrm{head}}_{n\bk}(E_{n\bk})$ and $\partial\Sigma^{\mathrm{head}}/\partial\omega$ match exact quadrature to machine precision. Plasmon-pole models fit one pole (`"gn_ppm"` at $0,i\omega_p$; `"hl_ppm"` via the $f$-sum rule $\Omega_h^2=\omega_{\mathrm{pl}}^2/[1-\bar W_{00}(0)/\bar v_{00}]$ [2]); `"cohsex"` uses static $\bar W_{00}(0)$.

## Head injection into Σ and BSE {: #sigma }

<span id="sigma-x"></span><span id="sigma-c"></span>Since $\langle m\bk|e^{i\bq\cdot\br}|n\bk\rangle\to\delta_{mn}$ as $\bq\to 0$, $\Sigma$ adds the head strictly on the diagonal (bypassing ISDF error; odd wings vanish by inversion):

$$
\Sigma^{\mathrm{head}}_{n\bk}(\omega)=\frac{1}{V_{\mathrm{cell}} N_k}\left\{-\bar v_{00}f_{n\bk}+\sum_j R_j\left[\frac{1-f_{n\bk}}{\omega-E_{n\bk}-\Omega_j}+\frac{f_{n\bk}}{\omega-E_{n\bk}+\Omega_j}\right]\right\}.
$$

Exchange keeps $-\bar v_{00}f_{n\bk}/(V_{\mathrm{cell}}N_k)$; on shell ($\omega=E_{n\bk}$), every dynamic route reduces to $(\tfrac{1}{2}-f_{n\bk})\bar W^c_{00}(0)/(V_{\mathrm{cell}}N_k)$, matching COHSEX. <span id="bse-scalars"></span>`tmp/interactions.h5` persists `vhead`, `whead`, and `S_cart_head`; BSE injects rank-1 tiles $V_\Gamma\mathrel{+}=(\bar v_{00}/V_{\mathrm{cell}})g^*_0 g_0$ and $W_\Gamma\mathrel{+}=(\bar W_{00}(0)/V_{\mathrm{cell}})g^*_0 g_0$ ($g_0(\mu)=\zeta_{\Gamma\mu}(\mathbf 0)$), or rescales under `kgrid_fine` via [W range splitting](w-range-splitting.md) ([BSE theory](../drivers/bse/theory.md)).

## BerkeleyGW comparisons {: #bgw }

<span id="bgw-impose"></span>For parity with BerkeleyGW's shifted-$\bq_0$ head, `[expert]` overrides `vhead`, `whead_0freq`, and `whead_imfreq` (Ry·bohr³) impose $\bar v_{00}\leftrightarrow\texttt{vcoul}(\bq_0)$ and $\bar W_{00}(0)\leftrightarrow\bar v_{00}\varepsilon^{-1}_{00}(\bq_0,0)$; `wcoul0_source = "epshead"` imports `eps0mat.h5`.

## References

1. Adler, *Phys. Rev.* **126**, 413 (1962); Wiser, *Phys. Rev.* **129**, 62 (1963); Baldereschi & Tosatti, *Phys. Rev. B* **17**, 4710 (1978).
2. Hybertsen & Louie, *Phys. Rev. B* **34**, 5390 (1986); Godby & Needs, *Phys. Rev. Lett.* **62**, 1169 (1989).
3. Ismail-Beigi, *Phys. Rev. B* **73**, 233103 (2006); Deslippe et al., *Comput. Phys. Commun.* **183**, 1269 (2012).
4. Leon et al., *Phys. Rev. B* **104**, 115157 (2021); Duffy, *SIAM J. Numer. Anal.* **19**, 1260 (1982).
