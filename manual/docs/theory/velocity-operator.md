# Velocity operator

`dipole` Analytic velocity matrix elements for the $\bq\to 0$ head and optical dipoles, plus the Berry curvature connection used for the QSGW velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$.
{: .page-summary }

Position is ill-defined in a periodic solid, but its interband matrix elements follow directly from the velocity. The `dipole` utility computes the velocity analytically at each $\bk$, including the commutator of the nonlocal pseudopotential with $\hat{\mathbf{r}}$, and builds the discrete **Berry curvature** connection from parallel-transport links needed to evaluate the nonlocal self-energy velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$ in QSGW.

<figure class="flowchart" markdown>
[![One-body Hamiltonian, velocity and Berry connection](../assets/figures/p1.png)](../assets/figures/p1.png)
<figcaption><strong>Fig. P1.</strong> The preprocessing pipeline: differentiating the kinetic and nonlocal parts of $H_\bk$ with respect to $\bk$ gives $\langle m\bk|\hat{v}_a|n\bk\rangle$ (2), overlapping neighboring $\bk$ points produces polar link matrices and the discrete Berry curvature connection (3), and the one-body operator $T + V^{\mathrm{ion}}$ is written separately by <code>kin-ion</code> (1).</figcaption>
</figure>

## The analytic velocity operator {: #velocity }

In the Bloch representation $H_\bk = e^{-i\bk\cdot\br} H e^{i\bk\cdot\br}$ (with $\hbar = 1$ and Rydberg atomic units: $\bk$ in bohr⁻¹, energies in Ry, velocities in Ry bohr), the velocity operator is the exact $\bk$-derivative of the crystal Hamiltonian [1]:

$$
\hat{\mathbf{v}} = i[H, \hat{\mathbf{r}}] = \frac{\partial H_\bk}{\partial\bk}.
$$

The kinetic term $|\bk + \bG|^2$ differentiates to $2(\bk + \bG)$, while the local potential commutes with $\hat{\mathbf{r}}$ and drops out. Separable nonlocal pseudopotentials, $V^{\mathrm{NL}}_\bk(\bG, \bG') = \sum_{\kappa,ij} Z_{\kappa i}(\bk+\bG)\,D_{ij}\,Z^*_{\kappa j}(\bk+\bG')$ with $Z_{\kappa i}(\mathbf{K}) = \beta_{\kappa i}(|\mathbf{K}|)\,S_{l_i m_i}(\hat{\mathbf{K}})\,e^{-i\mathbf{K}\cdot\boldsymbol\tau_\kappa}$, depend explicitly on $\bk + \bG$ and contribute a nonlocal commutator [2–4]. LORRAX differentiates the projectors analytically in forward mode:

$$
\partial_{k_a} V^{\mathrm{NL}}_\bk = \sum_{\kappa,ij}\big[(\partial_{k_a} Z_{\kappa i})\,D_{ij}\,Z^*_{\kappa j} + Z_{\kappa i}\,D_{ij}\,(\partial_{k_a} Z_{\kappa j})^*\big] = -i\,[\hat{r}_a, V^{\mathrm{NL}}].
$$

Spin–orbit coupling enters through the spin-dependent coupling blocks $D^{\sigma\sigma'}_{ij}$, and DFT+$U$ calculations add the corresponding $+i[V_U, \hat{\mathbf{r}}]$ commutator. The full operator $\hat{v}_a = 2(\bk+\bG)_a + \partial_{k_a} V^{\mathrm{NL}}_\bk$ is written to `dipole.h5`. Passing `--skip-vnl` writes bare momentum $\hat{p}_a = 2(\bk+\bG)_a$ for diagnostic comparisons only; any GW head calculation stops with an error if handed a momentum-only file.

## Velocity, position, and quasiparticle forms {: #forms }

Between eigenstates of $H_\bk$, the commutator relation gives the interband position matrix elements directly from the velocity (while the intraband part is the Berry connection):

$$
\langle m\bk|\hat{\mathbf{r}}|n\bk\rangle = \frac{\langle m\bk|\hat{\mathbf{v}}|n\bk\rangle}{i\,(E_{m\bk} - E_{n\bk})}, \qquad m \neq n.
$$

Each consumer uses the form appropriate to its operator. The [$\bq\to 0$ head](q0-head.md#s-tensor) uses $v_{mn\bk}$ directly in the polarizability tensor $S_{ab}(z)$, metallic Drude tensors sum the diagonal and near-degenerate elements ([metals](metals.md#head-drude)), and the BSE converts optical transition dipoles to position form by dividing by the DFT eigenvalues stored inside `dipole.h5`:

$$
d^a_{cv\bk} = \frac{\langle c\bk|\hat{v}_a|v\bk\rangle}{E_{c\bk} - E_{v\bk}} = i\,\langle c\bk|\hat{r}_a|v\bk\rangle.
$$

<span id="forms-qp"></span>In QSGW, the quasiparticle Hamiltonian $H = H^{\mathrm{DFT}} + \Delta H$ adds the nonlocal correction $\Delta H = \Delta V^{\mathrm H} + \Sigma^{\mathrm{QSGW}} - V^{xc}$, so the velocity gains a second commutator term [6]:

$$
\hat{\mathbf{v}}^{\mathrm{QSGW}} = \hat{\mathbf{v}}^{\mathrm{DFT}} + i[\Delta H, \hat{\mathbf{r}}],
\qquad
\big(i[\Delta H, \hat{\mathbf{r}}]\big)_{mn\bk} = (D_\bk \Delta H)_{mn}.
$$

LORRAX evaluates $(D_\bk \Delta H)_{mn}$ via the gauge-covariant derivative built from the **Berry curvature** connection and rotates into the quasiparticle basis to form $U^\dagger(v^{\mathrm{DFT}} + D_\bk\Delta H)\,U$, written to `dipole_qsgw.h5` on the converged iteration. On tangential QSGW with `head_correction = "full"`, leaving `sc.head_update` unset automatically selects `"berry"`, reading `parallel_transport.h5` to evaluate $[\mathbf{A}_\bk, \Sigma_\bk]$ whenever that file is present, and falls back to `"dft_velocity"` using `dipole.h5` otherwise.

## Berry curvature connection and covariant derivative {: #berry }

Because $\Delta H$ is known only on the discrete $\bk$ grid in a band frame chosen independently at each $\bk$, taking a plain finite difference between neighboring points compares unrelated bases; parallel-transport links map one frame into the next before differencing.

To build those links, `dipole` computes cell-periodic overlaps $M_{mn}(\bk, \mathbf{b}) = \langle u_{m\bk}|u_{n,\bk+\mathbf{b}}\rangle$ across an outer band window of $\min(N_{\mathrm{WFN}}, \lceil 1.25\,n_b\rceil)$ states (`--parallel-transport-bands`) so that bands crossing the outer edge do not disturb singular values inside the head window. Taking the singular-value decomposition $M = V\Sigma W^\dagger$ and dropping singular values below `--parallel-transport-rcond` ($10^{-10}$) yields the unitary polar link matrix $L_{\mathbf{b}}(\bk) = V W^\dagger$, with backward links $L_{-\mathbf{b}}(\bk) = L_{\mathbf{b}}(\bk - \mathbf{b})^\dagger$.

Centered differences of these links—second order on mesh lines of 3 to 4 points, fourth order for 5 or more points—give the non-Abelian Berry connection $A_{mn} = i\langle u_{m\bk}|\nabla_\bk u_{n\bk}\rangle$:

$$
A_{\mathbf{b}} = \tfrac{i}{2}\big[L_{+\mathbf{b}} - L_{-\mathbf{b}}\big],
\qquad
A_{\mathbf{b}} = \tfrac{i}{12}\big[-L_{+2\mathbf{b}} + 8 L_{+\mathbf{b}} - 8 L_{-\mathbf{b}} + L_{-2\mathbf{b}}\big].
$$

Transporting any band operator from $\bk + \mathbf{b}$ into the frame at $\bk$ via $T_{+\mathbf{b}} O = L_{\mathbf{b}}(\bk)\,O(\bk+\mathbf{b})\,L_{\mathbf{b}}(\bk)^\dagger$ before taking the centered difference yields the gauge-covariant derivative $D_\bk O$ and the exact position commutator needed for $[\mathbf{A}_\bk, \Sigma_\bk]$:

$$
D_\bk O = \partial_\bk O - i[A_\bk, O],
\qquad
[\hat{\mathbf{r}}, O]_{mn\bk} = i\,(D_\bk O)_{mn} = i\,\partial_\bk O_{mn} + [A_\bk, O]_{mn}.
$$

Both terms of $\partial_\bk O - i[A, O]$ depend on the gauge and only their sum does not; the transported difference never forms them separately, so no two large gauge-dependent terms cancel on the finite grid.

Neighbor steps and weights are assembled from whole symmetry shells satisfying the Marzari–Vanderbilt completeness relation $\sum_{\mathbf{b}} w_{\mathbf{b}} b_a b_c = \delta_{ac}$ [5], ensuring crystal-symmetric $O(b^2)$ accuracy (incomplete shells stop with an error):

| Lattice | Stored steps (one per ± pair) |
|---|---|
| Orthogonal | the three axes |
| BCC | 6: $(100)$, $(010)$, $(001)$, $(10\bar{1})$, $(1\bar{1}0)$, $(01\bar{1})$ |
| FCC | 4: the three axes and $(111)$ |
| Hexagonal slab | 3: $(100)$, $(010)$, $(1\bar{1}0)$ |
| Hexagonal bulk | 4: the slab's three and the $c$ axis |

Along a collapsed 1-point axis such as a 2D slab normal, LORRAX evaluates the wrapped position operator $A_a = Z_a = 2\pi\langle m|\mathrm{wrap}(f_a - f^0_a)|n\rangle$ with its branch cut $f^0_a$ placed in the center of the vacuum gap, stopping with an error if the occupied charge density there exceeds $10^{-3}$. Grids with a 2-point axis lack a valid centered stencil and omit `parallel_transport.h5`.

<span id="berry-valid"></span>Because $H^{\mathrm{DFT}}$ is diagonal in its own basis, `dipole` validates the links by checking that they reconstruct the analytic velocity from the DFT eigenvalues alone:

$$
v^{\mathrm{DFT}} = D_\bk\,\mathrm{diag}(E^{\mathrm{DFT}}),
\qquad
\epsilon_{\mathrm{link}} = \frac{\lVert v^{\mathrm{links}} - v^{\mathrm{DFT}}\rVert}{\lVert v^{\mathrm{DFT}}\rVert}.
$$

Validation passes when the reconstructed head response agrees within `--parallel-transport-validation-rtol` (default $5 \times 10^{-3}$). If bands inside the head window hybridize strongly across the outer window edge—causing an outer-link singular value to drop below 0.5—QSGW automatically logs a notice and falls back to $U^\dagger v^{\mathrm{DFT}} U$ on every map.

## Sign conventions {: #conventions }

Every operator and file follows one consistent set of sign and storage conventions:

| Object | Definition | Dataset and file |
|---|---|---|
| Velocity | $\hat{v}_a = \partial H_\bk/\partial k_a = \hat{p}_a - i[\hat{r}_a, V^{\mathrm{NL}}]$ (Ry bohr) | `dipole_cart` $(3, n_k, n_b, n_b)$ in `dipole.h5` |
| Parallel-transport link | $L_{\mathbf{b}}(\bk)\,X(\bk+\mathbf{b})\,L_{\mathbf{b}}(\bk)^\dagger$ transports $X$ to $\bk$ | `links_ibz` in `parallel_transport.h5` |
| Berry connection | $A_{mn} = i\langle u_{m\bk}|\nabla_\bk u_{n\bk}\rangle$ (Hermitian) | `berry_connection_cart` in `parallel_transport.h5` |
| Covariant derivative | $D_\bk O = \partial_\bk O - i[A_\bk, O]$; $[\hat{\mathbf{r}}, O] = i\,D_\bk O$ | evaluated on the fly |
| Position and BSE dipole | $r_{mn} = -i v_{mn}/(E_m - E_n)$; $d_{cv\bk} = v_{cv\bk}/(E_c - E_v) = i r_{cv\bk}$ | derived on read |

## References

1. E. I. Blount, *Solid State Phys.* **13**, 305 (1962).
2. A. F. Starace, *Phys. Rev. A* **3**, 1242 (1971).
3. A. J. Read and R. J. Needs, *Phys. Rev. B* **44**, 13071 (1991).
4. R. Del Sole and R. Girlanda, *Phys. Rev. B* **48**, 11789 (1993).
5. N. Marzari and D. Vanderbilt, *Phys. Rev. B* **56**, 12847 (1997).
6. S. Ismail-Beigi, E. K. Chang, and S. G. Louie, *Phys. Rev. Lett.* **87**, 087402 (2001).
