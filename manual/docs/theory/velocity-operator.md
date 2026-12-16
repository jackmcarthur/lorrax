# Velocity operator and one-body container

`onebody.h5` Single-pass construction of $T+V^{\mathrm{ion}}$, the analytic nonlocal velocity, and the discrete Berry connection for QSGW.
{: .page-summary }

Position is ill-defined in a periodic crystal, yet its interband matrix elements follow directly from $\hat{\mathbf{v}}=i[H,\hat{\mathbf{r}}]$. LORRAX builds `/kin_ion`, `/dipole`, and `/parallel_transport` in a single `WFN.h5` and UPF pass into `onebody.h5`, run automatically via `[gw] restart = "do_preprocessing"` or explicitly via `lorrax onebody`.

<figure class="flowchart" markdown>
[![One-body Hamiltonian, velocity and Berry connection](../assets/figures/p1.png)](../assets/figures/p1.png)
<figcaption markdown="span"><strong>Fig. P1.</strong> The <code>onebody.h5</code> pass: $T+V^{\mathrm{ion}}$ on the star wedge (1), analytic velocity $\langle m\bk|\hat{v}_\alpha|n\bk\rangle$ (2), and unitary links for the Berry connection $\mathbf{A}_\bk$ (3).</figcaption>
</figure>

## One-body Hamiltonian and analytic velocity {: #velocity }

Because $V^{\mathrm H}$ evolves during QSGW while the ionic potential does not, LORRAX evaluates $\langle m\bk|T+V^{\mathrm{ion}}|n\bk\rangle$ once on the star wedge into `/kin_ion`. This pass applies slab truncation to $V^{\mathrm{loc}}$ under `coulomb_truncation = "slab"` and uses $j$-resolved UPF projectors whenever QE's `<spinorbit>` flag is true.

In the Bloch basis $H_\bk=e^{-i\bk\cdot\br}He^{i\bk\cdot\br}$ (Rydberg atomic units: $\hbar=1$, velocity in Ry·bohr), the velocity is the exact $\bk$-derivative of $H_\bk$ [1]:

$$
\hat{v}_\alpha=\frac{\partial H_\bk}{\partial k_\alpha}=\hat{p}_\alpha-i[\hat{r}_\alpha,V^{\mathrm{NL}}].
$$

Local potentials commute with $\hat{\mathbf{r}}$ and drop out, while kinetic energy gives $\hat{p}_\alpha=2(\bk+\bG)_\alpha$. Separable nonlocal projectors $V^{\mathrm{NL}}_\bk=\sum_{\kappa,ij}Z_{\kappa i}(\bk+\bG)D_{ij}Z^*_{\kappa j}(\bk+\bG')$ depend explicitly on $\bk+\bG$, supplying $-i[\hat{r}_\alpha,V^{\mathrm{NL}}]=\partial_{k_\alpha}V^{\mathrm{NL}}_\bk$ [2, 3]. LORRAX differentiates the UPF projectors analytically, incorporating spin–orbit blocks $D^{\sigma\sigma'}_{ij}$ and DFT+$U$ commutators directly into `/dipole`. Bare-momentum files (`--skip-vnl`) exist solely for diagnostics and are refused by the GW head.

## Position form and QSGW velocity commutator {: #forms }

Between eigenstates of $H_\bk$, velocity fixes interband position elements without `WFNq`: $\langle m\bk|\hat{\mathbf{r}}|n\bk\rangle=\langle m\bk|\hat{\mathbf{v}}|n\bk\rangle/[i(E_{m\bk}-E_{n\bk})]$ ($m\neq n$). GW feeds `/dipole` into the $\bq\to 0$ head tensor $S_{\alpha\beta}(z)$ ([q → 0 head](q0-head.md#s-tensor)) and Drude sums ([metals](metals.md#head-drude)); BSE divides by DFT energies for optical dipoles $d^\alpha_{cv\bk}=v^\alpha_{cv\bk}/(E_{c\bk}-E_{v\bk})=i\langle c\bk|\hat{r}_\alpha|v\bk\rangle$.

<span id="forms-qp"></span>In QSGW, replacing $V^{xc}$ with the nonlocal self-energy adds $\Delta H=\Delta V^{\mathrm H}+\Sigma^{\mathrm{QSGW}}-V^{xc}$ and shifts the velocity [5]:

$$
\hat{\mathbf{v}}^{\mathrm{QSGW}}=\hat{\mathbf{v}}^{\mathrm{DFT}}+D_\bk\Delta H,\qquad
(D_\bk\Delta H)_{mn}=\partial_\bk\Delta H_{mn}-i[\mathbf{A}_\bk,\Delta H]_{mn}.
$$

Rotating into the quasiparticle basis yields $U^\dagger(\mathbf{v}^{\mathrm{DFT}}+D_\bk\Delta H)U$ in `dipole_qsgw.h5`. Under tangential QSGW with `head_correction = "full"`, `sc.head_update = "berry"` evaluates the velocity commutator $[\mathbf{A}_\bk,\Sigma_\bk]$ at each map.

## Discrete Berry connection {: #berry }

Because $\Delta H_\bk$ sits in an independent gauge at each $\bk$, plain finite differences mix unrelated frames. Under `/parallel_transport`, LORRAX stores the discrete Berry connection $\mathbf{A}_{mn\bk}=i\langle u_{m\bk}|\nabla_\bk u_{n\bk}\rangle$ and unitary polar links $L_{\mathbf{b}}(\bk)=VW^\dagger$. Those links come from the SVD of overlaps $M_{mn}(\bk,\mathbf{b})=\langle u_{m\bk}|u_{n,\bk+\mathbf{b}}\rangle$ across $\min(N_{\mathrm{WFN}},\lceil 1.25\,n_b\rceil)$ bands on Marzari–Vanderbilt shells $\sum_{\mathbf{b}}w_{\mathbf{b}}b_\alpha b_\beta=\delta_{\alpha\beta}$ [4].

Transporting $O(\bk+\mathbf{b})$ to $\bk$ via $L_{\mathbf{b}}(\bk)O(\bk+\mathbf{b})L_{\mathbf{b}}(\bk)^\dagger$ before centered differencing evaluates the gauge-covariant derivative $D_\bk O=\partial_\bk O-i[\mathbf{A}_\bk,O]$ directly, avoiding cancellation between gauge-dependent terms. One-point slab normals use a vacuum-centered wrapped position operator; two-point axes omit `/parallel_transport`.

<span id="berry-valid"></span>`lorrax onebody` audits the links by reconstructing $\mathbf{v}^{\mathrm{links}}=D_\bk\mathrm{diag}(E^{\mathrm{DFT}})$ and logging $\epsilon_{\mathrm{link}}=\|\mathbf{v}^{\mathrm{links}}-\mathbf{v}^{\mathrm{DFT}}\|/\|\mathbf{v}^{\mathrm{DFT}}\|$. If outer-edge hybridization drives any singular value below 0.5, QSGW falls back automatically to $U^\dagger\mathbf{v}^{\mathrm{DFT}}U$.

## Layout and conventions {: #conventions }

| `onebody.h5` group | Operator |
|---|---|
| `/kin_ion` | $\langle m\bk\|T+V^{\mathrm{ion}}\|n\bk\rangle$ (Ry, star wedge) |
| `/dipole` | $\hat{v}_\alpha=\hat{p}_\alpha-i[\hat{r}_\alpha,V^{\mathrm{NL}}]$ (Ry·bohr, full BZ) |
| `/parallel_transport` | Berry connection $\mathbf{A}_{mn\bk}$ and links $L_{\mathbf{b}}(\bk)$ for $[\mathbf{A}_\bk,\Sigma_\bk]$ |

## References

1. E. I. Blount, *Solid State Phys.* **13**, 305 (1962).
2. A. F. Starace, *Phys. Rev. A* **3**, 1242 (1971); A. J. Read and R. J. Needs, *Phys. Rev. B* **44**, 13071 (1991).
3. R. Del Sole and R. Girlanda, *Phys. Rev. B* **48**, 11789 (1993).
4. N. Marzari and D. Vanderbilt, *Phys. Rev. B* **56**, 12847 (1997).
5. S. Ismail-Beigi, E. K. Chang, and S. G. Louie, *Phys. Rev. Lett.* **87**, 087402 (2001).
