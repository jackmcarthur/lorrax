# Velocity operator

`psp.get_dipole_mtxels` Analytic velocity matrix elements for the $\bq\to 0$ head and optical dipoles, plus the Berry curvature connection used for the QSGW velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$.
{: .page-summary }

<div class="section-cards"></div>

<figure class="flowchart" markdown>
[![One-body Hamiltonian, velocity and Berry connection](../assets/figures/p1.png)](../assets/figures/p1.png)
<figcaption><strong>Fig. P1.</strong> (2) Differentiate kinetic + nonlocal $H_\bk$ with respect to $\bk$ for $\langle m\bk|\hat v_a|n\bk\rangle$. (3) Build neighbor $\bk$ overlaps, polar link matrices, and the discrete Berry curvature connection. (1) $T+V^{\mathrm{ion}}$ is produced by <code>kin-ion</code>.</figcaption>
</figure>

## <span class="n">1</span> The velocity operator {: #velocity }

`psp.vnl_ops.vnl_velocity_block_from_coefficients`
{: .in-code }

<span id="vel-def"></span><span id="vel-nl"></span>In Bloch representation ($\hbar=1$, Rydberg units: $\bk$ in bohr⁻¹, energies in Ry, velocities in Ry bohr), $\hat{\mathbf v}$ is the exact $\bk$-derivative of $H_\bk=e^{-i\bk\cdot\br}He^{i\bk\cdot\br}$ (kinetic term $\to 2(\bk+\bG)$, local potential drops out):

$$ \hat{\mathbf v}=i[H,\hat{\mathbf r}]=\frac{\partial H_\bk}{\partial\bk} \tag{1.1} $$

Separable nonlocal projectors $Z_{\kappa i}(\mathbf K)=\beta_{\kappa i}(|\mathbf K|)\,S_{l_im_i}(\hat{\mathbf K})\,e^{-i\mathbf K\cdot\boldsymbol\tau_\kappa}$ ($\mathbf K=\bk+\bG$) are differentiated analytically in forward mode (SOC enters via $D^{\sigma\sigma'}_{ij}$; DFT+U decks add $+i[V_U,\hat{\mathbf r}]$):

$$ \partial_{k_a}V^{\mathrm{NL}}_\bk=\sum_{\kappa,ij}\big[(\partial_{k_a}Z_{\kappa i})\,D_{ij}\,Z^*_{\kappa j}+Z_{\kappa i}\,D_{ij}\,(\partial_{k_a}Z_{\kappa j})^*\big]=-i\,[\hat r_a,V^{\mathrm{NL}}] \tag{1.2} $$

`dipole.h5` stores $\hat v_a=2(\bk+\bG)_a+\partial_{k_a}V^{\mathrm{NL}}_\bk$. `--skip-vnl` writes bare momentum $\hat p_a=2(\bk+\bG)_a$ for comparisons only and is rejected by the GW head.

## <span class="n">2</span> Velocity and position forms {: #forms }

`bse.absorption_common.slice_dipole_to_bse_window`
{: .in-code }

<span id="forms-r"></span><span id="forms-use"></span>Between eigenstates of $H_\bk$, (1.1) gives interband position matrix elements (the intraband part is the Berry connection of §3). The $\bq\to 0$ head uses $v_{mn\bk}$ directly in $S_{ab}$ ([q → 0 head](q0-head.md#s-tensor)), metallic Drude tensors use diagonal/near-degenerate elements ([Metals §3.1](metals.md#head-drude)), and BSE divides by the DFT energies in `dipole.h5`:

$$ \langle m\bk|\hat{\mathbf r}|n\bk\rangle=\frac{\langle m\bk|\hat{\mathbf v}|n\bk\rangle}{i\,(E_{m\bk}-E_{n\bk})},\qquad m\neq n \tag{2.1} $$

$$ d^a_{cv\bk}=\frac{\langle c\bk|\hat v_a|v\bk\rangle}{E_{c\bk}-E_{v\bk}}=i\,\langle c\bk|\hat r_a|v\bk\rangle \tag{2.2} $$

### <span class="n">2.3</span> The quasiparticle velocity {: #forms-qp }

`gw.qsgw_head.qp_velocity`
{: .in-code }

Because $\Delta H=\Delta V^{\mathrm H}+\Sigma^{\mathrm{QSGW}}-V^{xc}$ is nonlocal, QSGW adds its commutator with $\hat{\mathbf r}$ as the covariant derivative (3.4) from the **Berry curvature** gauge connection, giving $U^\dagger(v^{\mathrm{DFT}}+D_\bk\Delta H)\,U$ (written to `dipole_qsgw.h5`):

$$ \hat{\mathbf v}^{\mathrm{QSGW}}=\hat{\mathbf v}^{\mathrm{DFT}}+i[\Delta H,\hat{\mathbf r}],\qquad \big(i[\Delta H,\hat{\mathbf r}]\big)_{mn\bk}=(D_\bk\Delta H)_{mn} \tag{2.3} $$

Leaving `sc.head_update` unset on tangential QSGW with `head_correction = "full"` auto-selects `"berry"` (reading `parallel_transport.h5` for $[\mathbf{A}_\bk, \Sigma_\bk]$) when present, falling back to `"dft_velocity"` (`dipole.h5`).

## <span class="n">3</span> Berry curvature and covariant derivative {: #berry }

`common.parallel_transport.make_cross_k_overlap` · `common.parallel_transport.link_connection` · `common.parallel_transport.link_covariant_derivative` · `common.parallel_transport.link_stencil`
{: .in-code }

<span id="berry-overlap"></span><span id="berry-links"></span><span id="berry-conn"></span><span id="berry-cov"></span><span id="berry-stencil"></span>Neighboring cell-periodic overlaps on an outer window $\min(N_{\mathrm{WFN}},\lceil 1.25\,n_b\rceil)$ (`--parallel-transport-bands`) define SVD polar link matrices $L_{\mathbf b}(\bk)=VW^\dagger$ (dropping singular values below `--parallel-transport-rcond = 1e-10`; $L_{-\mathbf b}(\bk)=L_{\mathbf b}(\bk-\mathbf b)^\dagger$):

$$ M_{mn}(\bk,\mathbf b)=\langle u_{m\bk}|u_{n,\bk+\mathbf b}\rangle \tag{3.1} $$

$$ L_{\mathbf b}(\bk)=VW^\dagger \tag{3.2} $$

Centered link differences (2nd order for 3–4 mesh points, 4th order for $\ge 5$) give the non-Abelian Berry connection $A_{mn}=i\langle u_{m\bk}|\nabla_\bk u_{n\bk}\rangle$, and transporting operators via $T_{+\mathbf b}O=L_{\mathbf b}(\bk)O(\bk+\mathbf b)L_{\mathbf b}(\bk)^\dagger$ before differencing yields the gauge-covariant derivative for $[\mathbf{A}_\bk, \Sigma_\bk]$ without subtracting separate gauge-dependent terms:

$$ A_{\mathbf b}=\tfrac{i}{2}\big[L_{+\mathbf b}-L_{-\mathbf b}\big],\qquad A_{\mathbf b}=\tfrac{i}{12}\big[-L_{+2\mathbf b}+8L_{+\mathbf b}-8L_{-\mathbf b}+L_{-2\mathbf b}\big] \tag{3.3} $$

$$ D_\bk O=\partial_\bk O-i[A_\bk,O],\qquad [\hat{\mathbf r},O]_{mn\bk}=i\,(D_\bk O)_{mn}=i\,\partial_\bk O_{mn}+[A_\bk,O]_{mn} \tag{3.4} $$

Mesh shells satisfy Marzari–Vanderbilt completeness [5] (orthogonal 3 axes, fcc 4, bcc 6, hex slab 3, hex bulk 4; incomplete shells stop; single-point slab normals use wrapped $A_a=Z_a$ cut in the vacuum gap, stopping if occupied density $>10^{-3}$; 2-point axes omit `parallel_transport.h5`):

$$ \sum_{\mathbf b}w_{\mathbf b}\,b_a\,b_c=\delta_{ac} \tag{3.5} $$

### <span class="n">3.6</span> Validating the links {: #berry-valid }

`file_io.parallel_transport.complete_velocity_validation`
{: .in-code }

Validation checks that links reconstruct $v^{\mathrm{DFT}}$ from DFT eigenvalues within `--parallel-transport-validation-rtol` (default $5\times 10^{-3}$; `--parallel-transport-validation-atol` logs block diagnostics). If an outer-link singular value falls below 0.5 inside the head window (edge hybridization), QSGW falls back to $U^\dagger v^{\mathrm{DFT}}U$:

$$ v^{\mathrm{DFT}}=D_\bk\,\mathrm{diag}(E^{\mathrm{DFT}}),\qquad \epsilon_{\mathrm{link}}=\frac{\lVert v^{\mathrm{links}}-v^{\mathrm{DFT}}\rVert}{\lVert v^{\mathrm{DFT}}\rVert} \tag{3.6} $$

## <span class="n">4</span> Sign conventions {: #conventions }

<span id="conv-table"></span>

| Object | Definition | Dataset / file |
|---|---|---|
| Velocity | $\hat v_a=\partial H_\bk/\partial k_a=\hat p_a-i[\hat r_a,V^{\mathrm{NL}}]$ (Ry bohr) | `dipole_cart` $(3,n_k,n_b,n_b)$ in `dipole.h5` |
| Link & Berry connection | $L_{\mathbf b}(\bk)X(\bk+\mathbf b)L_{\mathbf b}(\bk)^\dagger$; $A_{mn}=i\langle u_{m\bk}\vert\nabla_\bk u_{n\bk}\rangle$ | `links_ibz`, `berry_connection_cart` in `parallel_transport.h5` |
| Covariant deriv. / position / BSE | $D_\bk O=\partial_\bk O-i[A_\bk,O]$; $r_{mn}=-i v_{mn}/\Delta_{mn}$; $d_{cv\bk}=v_{cv\bk}/\Delta_{cv}$ | evaluated on the fly |

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $\hat{\mathbf v}, Z_{\kappa i}, D_{ij}$ ($D^{\sigma\sigma'}_{ij}$); $u_{n\bk}, \mathbf b, w_{\mathbf b}$ | velocity operator, nonlocal projectors/couplings; cell-periodic state, stencil |
| $M_{mn}(\bk,\mathbf b), L_{\mathbf b}(\bk), A_\bk, D_\bk, \epsilon_{\mathrm{link}}$ | neighbor overlap, polar link, Berry connection, covariant derivative, link error |

## References {: #refs }

1. E. I. Blount, Solid State Phys. 13, 305 (1962).
2. A. F. Starace, Phys. Rev. A 3, 1242 (1971).
3. A. J. Read and R. J. Needs, Phys. Rev. B 44, 13071 (1991).
4. R. Del Sole and R. Girlanda, Phys. Rev. B 48, 11789 (1993).
5. N. Marzari and D. Vanderbilt, Phys. Rev. B 56, 12847 (1997).
6. S. Ismail-Beigi, E. K. Chang and S. G. Louie, Phys. Rev. Lett. 87, 087402 (2001).
