# Quasiparticle self-consistency

`gw.sc_iteration` Building the static Hermitian $\Sigma^{\mathrm{QSGW}}$ and iterating the quasiparticle Hamiltonian to self-consistency.
{: .page-summary }

<div class="section-cards"></div>

<figure class="flowchart" markdown>
[![QSGW self-consistency cycle](../assets/figures/g12.png)](../assets/figures/g12.png)
<figcaption><strong>Fig. G12.</strong> One QSGW iteration: (1) diagonalize $H$ and rotate orbitals, (2) update occupations and $V^{\mathrm H}$, (3) rebuild $W$, $\Sigma$, and $\Sigma^{\mathrm{QSGW}}$, and (4) assemble $F[H]$ and apply Anderson mixing ($\mathrm{Re}$ = Hermitian part).</figcaption>
</figure>

## <span class="n">1</span> The QSGW map {: #map }

`gw.qsgw_utils.build_qsgw_sigma_xc` · `gw.sc_iteration.gw_iteration_map`
{: .in-code }

<span id="map-sigma"></span><span id="map-h"></span><span id="map-fixed"></span>QSGW (`[gw] calculation = "qsgw"`) forms the static Hermitian Kotani–van Schilfgaarde–Faleev self-energy [1] on shell (with band extrapolation and $\bq\to 0$ head; $\mathrm{Re}[M]=\tfrac12(M+M^\dagger)$) and iterates $H$ in the fixed mean-field basis ($T+V^{\mathrm{ion}}$ fixed from `kin_ion.h5`, $V^{\mathrm H}$ and $\Sigma^{\mathrm{QSGW}}$ rebuilt per map) to solve $H=F[H]$ with no $Z$ factor:

$$ \langle m\bk|\Sigma^{\mathrm{QSGW}}|n\bk\rangle = \tfrac12\,\mathrm{Re}\big[\Sigma^{xc}_{mn\bk}(E^{\mathrm{QP}}_{m\bk}) + \Sigma^{xc}_{mn\bk}(E^{\mathrm{QP}}_{n\bk})\big] \tag{1.1} $$

$$ H = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{\mathrm{QSGW}} \tag{1.2} $$

$$ H = F[H] \tag{1.3} $$

## <span class="n">2</span> One map {: #one-map }

`gw.sc_iteration.qp_eigh` · `gw.sc_iteration._solve_occupation_state` · `gw.sc_iteration.rebuild_hartree_dft_basis` · `gw.sigma_dispatch.compute_sigma_xc`
{: .in-code }

<span id="om-rotate"></span><span id="om-occ"></span><span id="om-hartree"></span><span id="om-sigma"></span><span id="om-assemble"></span>Each map diagonalizes $H_\bk$ and rotates directly from the original DFT orbitals (with linear-assignment band tracking across crossings), updates occupations (step fill on insulators; fixed-$N$ Fermi–Dirac on metals without mixing $E_F$, [Metals §1](metals.md#occ-map)), and rebuilds $V^{\mathrm H}$ from the rotated density (default on in QSGW unless `[expert] density_self_consistent = false`; 4c always updates $\rho$ and $J$):

$$ H_\bk = U_\bk\,\mathrm{diag}(E^{\mathrm{QP}}_\bk)\,U_\bk^\dagger,\qquad \psi^{\mathrm{QP}}_{n\bk}(\br) = \sum_m U_{mn\bk}\,\psi_{m\bk}(\br) \tag{2.1} $$

$$ \rho(\br) = \sum_{\bk n} w_\bk\,f_{n\bk}\,\big|\psi^{\mathrm{QP}}_{n\bk}(\br)\big|^2,\qquad V^{\mathrm H}(\bG) = \frac{8\pi\,\rho(\bG)}{|\bG|^2},\quad V^{\mathrm H}(\mathbf 0) = 0 \tag{2.2} $$

$\chi^0\to W\to\Sigma^{xc}$ and band extrapolation are rebuilt from $(\psi^{\mathrm{QP}}, E^{\mathrm{QP}}, f)$ (`"tangential"` for production; `"cd"` is one-shot only). Under `head_correction = "full"`, `sc.head_update` updates the $\bq\to 0$ head using QP velocities — defaulting on tangential QSGW to `"berry"` (**Berry curvature** from `parallel_transport.h5` for the QSGW velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$, [Velocity operator §2.3](velocity-operator.md#forms-qp)) when `parallel_transport.h5` is present, else `"dft_velocity"` (`dipole.h5`). Rotating back gives

$$ F[H] = T + V^{\mathrm{ion}} + V^{\mathrm H} + U\,\Sigma^{\mathrm{QSGW}}U^\dagger \tag{2.3} $$

## <span class="n">3</span> Band classes {: #bands }

### <span class="n">3.1</span> QP matrix and scissored tail {: #bands-qp }

`gw.gw_init.assert_qp_matrix_fitted` · `gw.sc_iteration._fit_sum_band_tail` · `gw.sc_iteration._pin_semicore_block_to_dft`
{: .in-code }

<span id="bands-tail"></span><span id="bands-core"></span>Only bands $[0,b_3)$ rotate ($b_3=n_{\mathrm{occ}}+$ `ncond` or `number_bands_protected`, inside the $\zeta$ left range). Higher bands $[b_3,\text{number\_bands})$ keep DFT orbitals and take a $Z$-weighted rigid scissor shift over empty QP states:

$$ E_{n\bk} \to E_{n\bk} + \beta,\qquad \beta = \frac{\sum_{\bk n} w_\bk u_{n\bk}\,(E^{\mathrm{QP}}_{n\bk} - E_{n\bk})}{\sum_{\bk n} w_\bk u_{n\bk}},\qquad u = \begin{cases}\min(Z,Z^{-1}) & Z>0\\ 0 & Z\le 0\end{cases} \tag{3.1} $$

States below `nval` (or a $\ge 4$ eV valence gap) form the semicore class and run on 5 eV coarse windows so deep states ($Z\notin(0,1]$) do not stall iteration. `sc.semicore = "auto"` (`"dft"`, default) pins the semicore diagonal block to DFT while keeping valence–semicore mixing (`"qp"` lets semicore move; `sc.frozen_core_bands = N` decouples the lowest $N$ bands). Broadening by $\eta_{\mathrm{semi}}=5$ eV shifts deep states by ~0.5–2 eV via (3.2) while shifting near-$E_F$ bands by ~3 meV RMS (override via `[expert] sigma_omega_patches_ev`):

$$ \delta\,\mathrm{Re}\,\Sigma^c_{ss}(E_s)\approx(\eta_{\mathrm{semi}}-\eta)\,\mathrm{Im}\,\partial_\omega\Sigma^c_{ss}(E_s) \tag{3.2} $$

## <span class="n">4</span> Mixing and convergence {: #mixing }

`mixing.acceleration.anderson_nojit` · `gw.sc_iteration.protected_band_convergence` · `gw.sc_iteration._run_anderson` · `gw.sc_iteration._record_sc`
{: .in-code }

<span id="mix-anderson"></span><span id="mix-why"></span><span id="convergence"></span><span id="conv-crit"></span><span id="conv-stall"></span><span id="conv-log"></span>Because dense-manifold QSGW Jacobians have eigenvalues $\le -3$, linear mixing 2-cycles; LORRAX requires Anderson type-II mixing (`[expert] sc_accelerator = "anderson"`, history `sc_history_depth = 20`, real weights $\alpha_i$, $\bk$-star metric $P$, initial half-step, Gram cap $10^{12}$, and secant fallback):

$$ H_{n+1} = \sum_i \alpha_i\,F[H_i],\qquad \alpha = \arg\min_{\sum_i\alpha_i=1}\Big\|\sum_i\alpha_i f_i\Big\|_P \tag{4.1} $$

Convergence tests input vs. output eigenvalues across the QP matrix (excluding the scissored tail; `sc.tol_ev` default $10^{-4}$ eV, $10^{-3}$ eV typical for production; budget `sc.max_iter = 30`):

$$ \max_{n\bk}\big|E^{\mathrm{QP}}_{\mathrm{out},n\bk} - E^{\mathrm{QP}}_{\mathrm{in},n\bk}\big| < \varepsilon^{\mathrm{tol}} \tag{4.2} $$

If $r_n=\max_\bk\|P(F[H_n]-H_n)P\|_2$ fails to drop 10% over 12 maps or hits `max_iter`, the run stops without writing terminal outputs and leaves `sc_seed/` for diagnosis/restart. Watch `SC convergence:`, `SC matrix residual:`, `SC map gain:`, `SC W line sites re-planned`, and `SC semicore Z` in `gwjax.out` — stalls usually come from high empty states with $Z>1$ inside $b_3$ (lower `ncond`).

## <span class="n">5</span> One-shot as map 0 {: #one-shot }

`gw.gw_jax._solve_qp_stage` · `gw.eqp_bgw`
{: .in-code }

<span id="os-map0"></span><span id="os-eqp"></span>One-shot $G_0W_0$ (`calculation = "g0w0"`) stops after map 0 ($U=I$, $E^{\mathrm{QP}}=E$), forming $H^{(0)}$ and reporting BerkeleyGW-style diagonal energies ($h=T+V^{\mathrm{ion}}+V^{\mathrm H}$, $Z_{n\bk}=[1-\partial_\omega\mathrm{Re}\,\Sigma^c_{nn\bk}]^{-1}_{E_{n\bk}}$; in QSGW both `eqp0.dat` and `eqp1.dat` store converged $F[H]$ eigenvalues):

<figure class="flowchart" markdown>
[![One-shot quasiparticles](../assets/figures/g11.png)](../assets/figures/g11.png)
<figcaption><strong>Fig. G11.</strong> One-shot $G_0W_0$: (1) $\Sigma^{\mathrm{QSGW}}$ at DFT energies, (2) QP Hamiltonian eigensystem, and (3) diagonal `eqp0`, `eqp1`.</figcaption>
</figure>

$$ H^{(0)} = T + V^{\mathrm{ion}} + V^{\mathrm H} + \tfrac12\,\mathrm{Re}\big[\Sigma^{xc}_{mn\bk}(E_{m\bk}) + \Sigma^{xc}_{mn\bk}(E_{n\bk})\big] \tag{5.1} $$

$$ E^{(0)}_{n\bk} = \mathrm{Re}\,\langle n\bk|h + \Sigma^{xc}(E_{n\bk})|n\bk\rangle,\qquad E^{(1)}_{n\bk} = E_{n\bk} + Z_{n\bk}\big(E^{(0)}_{n\bk}-E_{n\bk}\big) \tag{5.2} $$

## <span class="n">6</span> Outputs, continuation and `lorrax.toml` {: #outputs }

`gw.sc_iteration.make_initial_state_from_qp_rotations`
{: .in-code }

<span id="out-files"></span><span id="out-seed"></span><span id="keys"></span><span id="keys-list"></span>Terminal outputs: `eqp0.dat`, `eqp1.dat`, `eqp0_iterNNNN.dat` (eigenvalues and history), `qp_wfn_rotations.h5` ($U_\bk, E^{\mathrm{QP}}, f, E_F$), `WFN_qp.h5` (`write_wfn_h5 = true`), `dipole_qsgw.h5` (QP velocities on velocity heads), `sigma_diag.dat` (mean-field diagnostics; on-shell SC omits `sigC`/`sigXC` unless `sigma_omega_grid_debug = true`), and `sc_seed/{qp_wfn_rotations,sc_checkpoint}.h5` (pass via `sc.initial_qp_rotations_file` to resume or seed 4c QSGW).

```toml
[gw]
calculation          = "qsgw"
frequency_dependence = "tangential"
nval                 = 4
ncond                = 4
sigma_omega_range    = [-10.0, 10.0]
broadening           = 0.25
sc = { max_iter = 30, tol_ev = 1.0e-3, semicore = "auto", frozen_core_bands = 0, head_update = "berry" }
```

Low-level controls (`density_self_consistent`, `sc_history_depth`, `sc_on_ibz`, `sc_dump_dir`, `sigma_out_of_grid`, `sigma_omega_grid_debug`, `sigma_omega_patches_ev`) belong in `[expert]` ([GW keywords](../drivers/gw/keywords.md#sc)).

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $H_{mn\bk}, F[H], \Sigma^{\mathrm{QSGW}}$; $U_\bk, E^{\mathrm{QP}}_{n\bk}$ | mean-field-basis QP Hamiltonian, map, self-energy; QP eigensystem |
| $b_3, \beta, u, Z$; $\alpha_i, f_i, m$; $E^{(0)}, E^{(1)}$ | QP-matrix cutoff, scissor shift/weight, $Z$; Anderson mixing; diagonal energies |

## References {: #refs }

1. T. Kotani, M. van Schilfgaarde and S. V. Faleev, Phys. Rev. B 76, 165106 (2007); M. van Schilfgaarde, T. Kotani and S. Faleev, Phys. Rev. Lett. 96, 226402 (2006).
2. D. G. Anderson, J. ACM 12, 547 (1965); P. Pulay, Chem. Phys. Lett. 73, 393 (1980); L. Hedin, Phys. Rev. 139, A796 (1965).
