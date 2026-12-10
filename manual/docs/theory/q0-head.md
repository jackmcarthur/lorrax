# The q → 0 head

`gw.head_correction` The singular long-wavelength element of $V$ and $W$, replaced by its mini-BZ cell average with local fields and added to $\Sigma$ and the BSE.
{: .page-summary }

<div class="section-cards"></div>

<figure class="flowchart" markdown>
[![The q→0 head: local fields, mini-BZ quadrature and the head in Σ](../assets/figures/g10.png)](../assets/figures/g10.png)
<figcaption><strong>Fig. G10.</strong> (1) Build the $\chi^0$ head from velocity matrix elements and fold in local fields via wings and headless $W^{\mathrm{body}}_\Gamma$. (2) Average bare/screened kernels over the mini-BZ $\Gamma$ cell, fit a scalar pole model, and add closed-form $\Sigma^{\mathrm{head}}_{n\bk}$ to QP energies and $V^{\mathrm{head}},W^{\mathrm{head}}$ to BSE.</figcaption>
</figure>

## <span class="n">1</span> The long-wavelength response {: #response }

`gw.qsgw_head.head_s_tensor_sharded` · `gw.head_correction.fold_cartesian_head_wings_sharded`
{: .in-code }

<span id="head-wings-body"></span><span id="s-tensor"></span><span id="schur"></span>A finite $\bk$ grid omits $\bq+\bG=0$, so $\zeta$-basis $V_\bq$ and $W_\bq$ zero that slot and this scalar channel restores it analytically. As $\bq\to 0$ (Rydberg units: $\bq$ in bohr⁻¹, $v$ in Ry bohr³), $\chi^0_{00}\propto q^2$ cancels $v(\bq)=8\pi/q^2$:

$$ v(\bq)\,\chi^0_{00}(\bq\to 0,z) = \frac{8\pi}{q^2}\,q_a S_{ab}(z)\,q_b , \qquad v(\bq)=\frac{8\pi}{q^2} \tag{1.1} $$

The polarizability tensor $S_{ab}(z)$ ($\text{Ry}^{-1}\text{bohr}^{-2}$, symmetric part only; `[expert] wcoul0_eta = 0.0` Ry for insulators) sums over `number_bands_chi` using velocities from `dipole.h5` ([Velocity operator](velocity-operator.md); on metals $S$ holds the interband share while Drude/Thomas–Fermi terms enter in the cell average, [Metals §3](metals.md#head)):

$$ S_{ab}(z)=\frac{4}{V_{\mathrm{cell}}N_k\,n_{\mathrm{spin}}n_{\mathrm{spinor}}}\sum_{\bk}\sum_{E_{m\bk}>E_{n\bk}}\frac{(f_{n\bk}-f_{m\bk})\,v^{a*}_{mn\bk}\,v^{b}_{mn\bk}}{\Delta_{mn\bk}\big[(z+i\eta)^2-\Delta_{mn\bk}^2\big]},\qquad \Delta_{mn\bk}=E_{m\bk}-E_{n\bk} \tag{1.2} $$

Eliminating the body via wings $Y^a(\br_\mu;z), Z^b(\br_\nu;z)$ and headless $W^{\mathrm{body}}_\Gamma$ (dressed by static $\chi_{FS}$ on a metal's static row, [Metals §3.3](metals.md#head-tf)) adds local fields:

$$ \chi_{00}(\bq,z)=q_aS^{\mathrm{eff}}_{ab}(z)\,q_b,\qquad S^{\mathrm{eff}}_{ab}(z)=S_{ab}(z)+\frac{1}{V_{\mathrm{cell}}}\,Y^a(z)\,W^{\mathrm{body}}_\Gamma(z)\,Z^b(z) \tag{1.3} $$

### <span class="n">1.4</span> Head policy and sources {: #sources }

`gw.qsgw_head.build_dft_head_response`
{: .in-code }

Set `[gw] head_correction` ([keywords](../drivers/gw/keywords.md#head_correction)): `"auto"` / `"full"` (default) folds local fields (or uses the already-dressed ladder tensor $\Xi$ under `screening = "bse_ladder"`, [Ladder §2.3](ladder-w.md#head); on broken-TRS tangential runs, including ordered metals using static Thomas–Fermi at $z=0$, folds the signed $\Gamma$ body $bD_+b^\dagger-[bD_-b^\dagger]^{\mathsf T}$); `"off"` sets $\bar v_{00}=\bar W_{00}=0$; `"<dense_dipole.h5>"` runs `"full"` with a dense dipole file. Under `relativity = "4c"` (`bispinor_route = "full_tangential"`), `"full"` uses the direct four-current sector head. In QSGW, `sc.head_update` updates $S$ from QP velocities (`"berry"` or `"dft_velocity"`). Any `dipole.h5` built with a mismatched velocity operator (or wrong WFN/band window on folded `"full"` heads) stops the run; rebuild with [dipole](../utilities/dipole.md).

## <span class="n">2</span> Mini-BZ cell averages {: #minibz }

`gw.vcoul.compute_q0_averages_screened` · `vcoul.Bulk3D` · `vcoul.Slab2D` · `gw.head_correction.apply_q0_head_rank1`
{: .in-code }

<span id="minibz-avg"></span><span id="minibz-bulk"></span><span id="minibz-slab"></span><span id="zeta"></span>Screening is evaluated inside the $\Gamma$ Voronoi cell average (in Ry bohr³), since $\langle v/(1-v\chi)\rangle\neq\bar v/(1-\bar v\langle\chi\rangle)$:

$$ \bar v_{00}=\big\langle v(\bq)\big\rangle_{\mathrm{mBZ}},\qquad \bar W_{00}(z_s)=\Big\langle\frac{v(\bq)}{1-v(\bq)\,\chi_{00}(\bq,z_s)}\Big\rangle_{\mathrm{mBZ}} \tag{2.1} $$

- **3D bulk (`[system] coulomb_truncation = "none"`):** scrambled Sobol cubature ($2^{18}$ points × 10 replicates shared across $z_s$; `[expert] head_minibz_average = true` adds the Baldereschi–Tosatti sphere and 3-shell fold, must match GW and BSE):

$$ \bar W_{00}(z_s)\approx\frac{1}{N_q}\sum_i\frac{v(\bq_i)}{1-v(\bq_i)\,q_{i,a}S^{\mathrm{eff}}_{ab}(z_s)\,q_{i,b}} \tag{2.2} $$

- **2D slabs (`[system] coulomb_truncation = "slab"`, $z_c=L_z/2$):** the $1/q$ cusp is integrated on the exact Wigner–Seitz polygon via Duffy-mapped triangles on graded 16/24/32-point Gauss–Legendre panels (stopping if 24→32 fails; `head_minibz_average = true` unsupported):

$$ v(\bq)=\frac{8\pi}{q^2}\big(1-e^{-z_c q}\big)\;\xrightarrow{q\to 0}\;\frac{8\pi z_c}{q} \tag{2.3} $$

Projected onto $\Gamma$ ISDF vectors, the head yields rank-1 tiles used by BSE (§5; $\Sigma$ uses scalars directly, §4):

$$ W^{\mathrm{head}}(\mu,\nu;z)=\langle\zeta_{\Gamma\mu}|\,\bar W_{00}(z)\,|\zeta_{\Gamma\nu}\rangle=\frac{1}{V_{\mathrm{cell}}}\,\zeta^*_{\Gamma\mu}(\bG{=}0)\,\bar W_{00}(z)\,\zeta_{\Gamma\nu}(\bG{=}0) \tag{2.4} $$

## <span class="n">3</span> The head pole model {: #poles }

### <span class="n">3.1</span> Head frequencies and pole fit {: #poles-samples }

`gw.mpa.model.fit_head_samples`
{: .in-code }

<span id="poles-fit"></span>$\bar W^c_{00}(z)=\bar W_{00}(z)-\bar v_{00}$ is sampled per `[gw] frequency_dependence` and fitted to complex scalar poles:

| Treatment | Head samples $z_s$ | Head model | `whead` stored at |
|---|---|---|---|
| `"cohsex"` / `"gn_ppm"` / `"hl_ppm"` | $0$ / $(0,i\omega_p)$ / $0$ | static / 2-point pole / $f$-sum pole | $0$ / $(0,i\omega_p)$ / $(0,\omega_p)$ |
| `"tangential"` | $2n_p$ double-parallel ($0.2, 2.0$ Ry, $n_p=8$, [keys](multipole-w.md#keywords)) | $n_p$ poles, static sample constrained exact | $0$ |

$$ \bar W_{00}(z)=\bar v_{00}+\sum_jR_j\left[\frac{1}{z-\Omega_j}-\frac{1}{z+\Omega_j}\right],\qquad \mathrm{Im}\,\Omega_j<0 \tag{3.1} $$

For HL-GPP (or either PPM mode with `[expert] ppm_head_omega_h_ry` overriding $\Omega_h$):

$$ \Omega_h^2=\frac{\omega_{\mathrm{pl}}^2}{1-\bar W_{00}(0)/\bar v_{00}},\qquad \omega_{\mathrm{pl}}^2=\frac{16\pi N_e}{V_{\mathrm{cell}}},\qquad R_h=-\tfrac12\bar W^c_{00}(0)\,\Omega_h \tag{3.2} $$

## <span class="n">4</span> The head in Σ {: #sigma }

### <span class="n">4.2</span> Exchange head {: #sigma-x }

`gw.head_correction.compute_static_head_terms`
{: .in-code }

<span id="sigma-diag"></span>Because $\langle m\bk|e^{i\bq\cdot\br}|n\bk\rangle\to\delta_{mn}$ as $\bq\to 0$, $\Sigma$ adds the head directly on the band diagonal (avoiding ISDF $\bG=0$ error; odd $\Gamma$ wings vanish up to $O(1/N_k)$):

$$ \Sigma_{mn\bk}(\omega)=\Sigma^{\mathrm{body}}_{mn\bk}(\omega)+\delta_{mn}\,\Sigma^{\mathrm{head}}_{n\bk}(\omega) \tag{4.1} $$

$$ \Sigma^{x,\mathrm{head}}_{n\bk}=\frac{i\,G^<_{n\bk}(t{=}0)\,\bar v_{00}}{V_{\mathrm{cell}}N_k}=-\frac{\bar v_{00}\,f_{n\bk}}{V_{\mathrm{cell}}N_k} \tag{4.2} $$

### <span class="n">4.3</span> Correlation and COHSEX heads {: #sigma-c }

`gw.head_correction._head_pole_sum`
{: .in-code }

<span id="sigma-cohsex"></span>Integrating (3.1) against $G_{n\bk}$ by residues gives the full dynamic head analytically at finalize (widths $-\mathrm{Im}\,\Omega_j$ on tangential, $10^{-6}$ Ry on PPM, independent of `[gw] broadening`; on-shell correlation equals $(\tfrac12-f_{n\bk})\bar W^c_{00}(0)/(V_{\mathrm{cell}}N_k)$ for every pole model; internally `B_p` $=R_j$, `R_h` $=R_h$, `B_h` $=2\Omega_hR_h$):

$$ \Sigma^{\mathrm{head}}_{n\bk}(\omega)=\frac{1}{V_{\mathrm{cell}}N_k}\Big\{-\bar v_{00}f_{n\bk}+\sum_jR_j\Big[\frac{1-f_{n\bk}}{\omega-E_{n\bk}-\Omega_j}+\frac{f_{n\bk}}{\omega-E_{n\bk}+\Omega_j}\Big]\Big\},\qquad \mathrm{Im}\,\Omega_j<0 \tag{4.3} $$

Under `"cohsex"` (stopping if occupations split an exact degenerate multiplet):

$$ \Sigma^{\mathrm{SX,head}}_{n\bk}=-\frac{\bar W_{00}(0)\,f_{n\bk}}{V_{\mathrm{cell}}N_k},\qquad \Sigma^{\mathrm{COH,head}}_{n\bk}=\frac{\bar W_{00}(0)-\bar v_{00}}{2\,V_{\mathrm{cell}}N_k} \tag{4.4} $$

## <span class="n">5</span> What the BSE receives {: #bse }

`gw.gw_output.persist_w0_and_head` · `bse.bse_head._inject_q0_head`
{: .in-code }

<span id="bse-scalars"></span><span id="bse-rank1"></span>With `write_restart_tensors = true`, `tmp/isdf_tensors_<N_mu>.h5` stores `vhead` ($\bar v_{00}$), `whead` ($\bar W_{00}$), and `S_cart_head` ($S^{\mathrm{eff}}(0)$). With $g_0(\mu)=\zeta_\Gamma(\mu,\bG{=}0)$, BSE injects (2.4) at $z=0$:

$$ V_\Gamma(\mu,\nu)\mathrel{+}=\frac{\bar v_{00}}{V_{\mathrm{cell}}}\,g^*_0(\mu)\,g_0(\nu),\qquad W_\Gamma(\mu,\nu;0)\mathrel{+}=\frac{\bar W_{00}(0)}{V_{\mathrm{cell}}}\,g^*_0(\mu)\,g_0(\nu) \tag{5.1} $$

When `[bse] kgrid_fine` differs from `[system] kgrid`, BSE automatically applies short/long-range $W$ splitting ([W range splitting](w-range-splitting.md)) and reattaches the fine-grid $\Gamma$ head from `S_cart_head` ([BSE theory](../drivers/bse/theory.md)).

## <span class="n">6</span> Imposed heads and BerkeleyGW {: #bgw }

`gw.head_correction.resolve_head_override`
{: .in-code }

<span id="bgw-impose"></span><span id="bgw-epshead"></span>For cross-code checks, `[expert]` overrides `vhead`, `whead_0freq`, and `whead_imfreq` (Ry bohr³) replace $\bar v_{00}$, $\bar W_{00}(0)$, and $\bar W_{00}(i\omega_p)$:

$$ \bar v_{00}\;\leftrightarrow\;\texttt{vcoul}(\bq_0),\qquad \bar W_{00}(0)\;\leftrightarrow\;\bar v_{00}\,\varepsilon^{-1}_{00}(\bq_0,0) \tag{6.1} $$

Setting `whead_0freq` on GN-PPM without `whead_imfreq` logs `mixed q->0 head: static override combined with computed probe head`. `[expert] wcoul0_source = "epshead"` fits a static isotropic head from `eps0mat.h5` for the direct resolver (folded `"full"` heads always use `dipole.h5`).

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $S_{ab}(z), S^{\mathrm{eff}}_{ab}(z)$; $Y^a, Z^b, W^{\mathrm{body}}_\Gamma$ | bare and local-field-dressed polarizability tensor; wings and headless $\Gamma$ body |
| $\bar v_{00}, \bar W_{00}(z), \bar W^c_{00}$; $g_0(\mu)$ | mini-BZ averages (Ry bohr³); $\zeta_\Gamma(\mu,\bG{=}0)$ |
| $R_j, \Omega_j$ ($R_h, \Omega_h$); $z_c, V_{\mathrm{cell}}, N_k$ | head residues/poles; slab cutoff $L_z/2$, cell volume, $\bk$-point count |

## References {: #refs }

1. S. L. Adler, Phys. Rev. 126, 413 (1962); N. Wiser, Phys. Rev. 129, 62 (1963); A. Baldereschi and E. Tosatti, Phys. Rev. B 17, 4710 (1978).
2. M. S. Hybertsen and S. G. Louie, Phys. Rev. B 34, 5390 (1986); R. W. Godby and R. J. Needs, Phys. Rev. Lett. 62, 1169 (1989).
3. S. Ismail-Beigi, Phys. Rev. B 73, 233103 (2006); J. Deslippe *et al.*, Comput. Phys. Commun. 183, 1269 (2012).
4. D. A. Leon *et al.*, Phys. Rev. B 104, 115157 (2021); M. G. Duffy, SIAM J. Numer. Anal. 19, 1260 (1982).
