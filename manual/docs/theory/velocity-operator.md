# Velocity operator and one-body container

`onebody.h5` Single-pass construction of $T+V^{\mathrm{ion}}$, analytic nonlocal velocity, and discrete Berry connection for QSGW.
{: .page-summary }

Position is ill-defined in periodic crystals, yet interband elements follow from $\hat{\mathbf{v}}=i[H,\hat{\mathbf{r}}]$. <span id="conventions"></span>In one pass over `WFN.h5` and UPFs, LORRAX writes `/kin_ion` ($\langle m\bk|T+V^{\mathrm{ion}}|n\bk\rangle$, Ry, star wedge), `/dipole` ($\hat{v}_\alpha$, Ry·bohr, full BZ), and `/parallel_transport` (Berry connection $\mathbf{A}_{mn\bk}$ and links $L_{\mathbf{b}}(\bk)$) into `onebody.h5`, run via `[gw] restart = "do_preprocessing"` or `lorrax onebody`.

<figure class="flowchart" markdown>
[![One-body Hamiltonian, velocity and Berry connection](../assets/figures/p1.png)](../assets/figures/p1.png)
<figcaption markdown="span"><strong>Fig. P1.</strong> The <code>onebody.h5</code> pass: $T+V^{\mathrm{ion}}$ (1), analytic velocity $\hat{v}_\alpha$ (2), and unitary links for $\mathbf{A}_\bk$ (3).</figcaption>
</figure>

## One-body Hamiltonian and analytic velocity {: #velocity }

Because $V^{\mathrm H}$ evolves in QSGW while $T+V^{\mathrm{ion}}$ does not, `/kin_ion` is evaluated once (with slab-truncated $V^{\mathrm{loc}}$ under `coulomb_truncation = "slab"` and $j$-resolved projectors under `<spinorbit>`).

In the Bloch basis $H_\bk=e^{-i\bk\cdot\br}He^{i\bk\cdot\br}$ (Ry a.u., $\hbar=1$), the velocity is the exact $\bk$-derivative [1]:

$$
\hat{v}_\alpha=\frac{\partial H_\bk}{\partial k_\alpha}=\hat{p}_\alpha-i[\hat{r}_\alpha,V^{\mathrm{NL}}].
$$

Local potentials drop out, leaving $\hat{p}_\alpha=2(\bk+\bG)_\alpha$ plus the analytic projector derivative $\partial_{k_\alpha}V^{\mathrm{NL}}_\bk$ [2, 3], including SOC and DFT+$U$ commutators. Bare-momentum files (`--skip-vnl`) are diagnostic only and refused by the GW head.

## Position form and QSGW velocity commutator {: #forms }

Between $H_\bk$ eigenstates, $\langle m\bk|\hat{\mathbf{r}}|n\bk\rangle=\langle m\bk|\hat{\mathbf{v}}|n\bk\rangle/[i(E_{m\bk}-E_{n\bk})]$ ($m\neq n$). GW feeds `/dipole` into $S_{\alpha\beta}(z)$ ([q → 0 head](q0-head.md#s-tensor)) and Drude sums ([metals](metals.md#head-drude)); BSE divides by DFT energies for $d^\alpha_{cv\bk}$.

<span id="forms-qp"></span>In QSGW, replacing $V^{xc}$ adds $\Delta H=\Delta V^{\mathrm H}+\Sigma^{\mathrm{QSGW}}-V^{xc}$ and shifts the velocity [5]:

$$
\hat{\mathbf{v}}^{\mathrm{QSGW}}=\hat{\mathbf{v}}^{\mathrm{DFT}}+D_\bk\Delta H,
\qquad
(D_\bk\Delta H)_{mn}=\partial_\bk\Delta H_{mn}-i[\mathbf{A}_\bk,\Delta H]_{mn}.
$$

Under tangential QSGW with `head_correction = "full"`, `[gw.sc] head_update = "berry"` evaluates $[\mathbf{A}_\bk,\Delta H]$ per iteration, keeping $U^\dagger(\mathbf{v}^{\mathrm{DFT}}+D_\bk\Delta H)U$ in memory and writing `dipole_qsgw.h5` to disk only when `[gw] write_wfn = true`.

## Discrete Berry connection {: #berry }

Independent Bloch gauges prevent plain finite differences across $\bk$. `/parallel_transport` builds the discrete Berry connection $\mathbf{A}_{mn\bk}=i\langle u_{m\bk}|\nabla_\bk u_{n\bk}\rangle$ and unitary polar links $L_{\mathbf{b}}(\bk)=VW^\dagger$ from SVDs of neighbor overlaps $\langle u_{m\bk}|u_{n,\bk+\mathbf{b}}\rangle$, with a guard-band buffer above the head window on Marzari–Vanderbilt shells $\sum_{\mathbf{b}}w_{\mathbf{b}}b_\alpha b_\beta=\delta_{\alpha\beta}$ [4].

Transporting $O(\bk+\mathbf{b})$ via $L_{\mathbf{b}}(\bk)O(\bk+\mathbf{b})L_{\mathbf{b}}(\bk)^\dagger$ gives $D_\bk O$ directly—using 4th-order stencils for $\ge 5$ $\bk$-points/axis and 2nd-order for 3–4. One-point vacuum axes use a wrapped position operator; two-point axes omit `/parallel_transport`.

<span id="berry-valid"></span>Validation checks $D_\bk\mathrm{diag}(E^{\mathrm{DFT}})$ against $\mathbf{v}^{\mathrm{DFT}}$ and logs `head-response rel=...` (diagnostic `full-matrix max_abs=...`). If any edge singular value drops below 0.5, QSGW falls back to $U^\dagger\mathbf{v}^{\mathrm{DFT}}U$.

## References

1. E. I. Blount, *Solid State Phys.* **13**, 305 (1962).
2. A. F. Starace, *Phys. Rev. A* **3**, 1242 (1971); A. J. Read and R. J. Needs, *Phys. Rev. B* **44**, 13071 (1991).
3. R. Del Sole and R. Girlanda, *Phys. Rev. B* **48**, 11789 (1993).
4. N. Marzari and D. Vanderbilt, *Phys. Rev. B* **56**, 12847 (1997).
5. S. Ismail-Beigi, E. K. Chang, and S. G. Louie, *Phys. Rev. Lett.* **87**, 087402 (2001).
