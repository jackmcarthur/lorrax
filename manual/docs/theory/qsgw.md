# Quasiparticle self-consistency

`[gw] calculation = "qsgw"` Constructing the static Hermitian $\Sigma^{\mathrm{QSGW}}$ operator and iterating the quasiparticle Hamiltonian to self-consistency.
{: .page-summary }

QSGW replaces the energy-dependent $\Sigma(\omega)$ by a static Hermitian operator built from it, and looks for the Hamiltonian whose own orbitals and energies regenerate it [1]. Working in the fixed mean-field basis with Anderson acceleration, LORRAX updates the quasiparticle orbitals, occupations, Hartree potential, screening, and long-wavelength head at every iteration until the quasiparticle spectrum converges tightly.

<figure class="flowchart" markdown>
[![QSGW self-consistency cycle](../assets/figures/g12.png)](../assets/figures/g12.png)
<figcaption><strong>Fig. G12.</strong> One QSGW iteration: diagonalizing $H$ and rotating orbitals (1), updating occupations and the Hartree field (2), rebuilding screening, $\Sigma$, and $\Sigma^{\mathrm{QSGW}}$ (3), and assembling $F[H]$ for Anderson mixing (4). Here $\mathrm{Re}$ denotes the Hermitian part.</figcaption>
</figure>

## The QSGW map and one iteration {: #om-occ }

In the basis of the current quasiparticle states, LORRAX forms the static Hermitian Kotani–van Schilfgaarde–Faleev self-energy by evaluating $\Sigma^{xc} = \Sigma^x + \Sigma^c(\omega)$ (including band extrapolation and the $\bq\to 0$ head) on shell at both state energies and taking the Hermitian part $\mathrm{Re}[M] = \tfrac{1}{2}(M + M^\dagger)$:

$$
\langle m\bk|\Sigma^{\mathrm{QSGW}}|n\bk\rangle = \tfrac{1}{2}\,\mathrm{Re}\big[\Sigma^{xc}_{mn\bk}(E^{\mathrm{QP}}_{m\bk}) + \Sigma^{xc}_{mn\bk}(E^{\mathrm{QP}}_{n\bk})\big].
$$

The quasiparticle Hamiltonian is held in the fixed mean-field basis,

$$
H = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{\mathrm{QSGW}}, \qquad H = F[H],
$$

where $T + V^{\mathrm{ion}}$ comes once from `kin_ion.h5` while $V^{\mathrm H}$ and $\Sigma^{\mathrm{QSGW}}$ are rebuilt on every map. A fixed basis gives every iterate the same coordinates, so the differences and linear combinations the mixer forms are meaningful. No renormalization factor $Z$ enters: at the fixed point $H = F[H]$, $\Sigma$ is already evaluated at the self-consistent quasiparticle energies.

Each evaluation of the map $F[H]$ proceeds through five steps:

1. **Diagonalize and rotate.** LORRAX diagonalizes $H_\bk = U_\bk\,\mathrm{diag}(E^{\mathrm{QP}}_\bk)\,U_\bk^\dagger$ and rotates the orbitals directly from the original DFT basis, $\psi^{\mathrm{QP}}_{n\bk}(\br) = \sum_m U_{mn\bk}\,\psi_{m\bk}(\br)$. The rotation always starts from the mean-field orbitals, so no product of rotations accumulates round-off. Each state keeps the label of the mean-field band it overlaps most (via a linear assignment at each $\bk$), so a level crossing never relabels a state.
2. **Update occupations.** On insulators, LORRAX assigns step occupations with $E_F$ at midgap; on metals, each map solves fixed-$N$ Fermi–Dirac occupations directly from its own spectrum without ever mixing $E_F$ ([metals](metals.md#occ-map)).
3. **Rebuild the Hartree potential.** By default in QSGW—unless `[expert] density_self_consistent = false`—LORRAX recomputes the charge density $\rho(\br) = \sum_{\bk n} w_\bk f_{n\bk} |\psi^{\mathrm{QP}}_{n\bk}(\br)|^2$ and solves Poisson's equation $V^{\mathrm H}(\bG) = 8\pi\rho(\bG)/|\bG|^2$ with $V^{\mathrm H}(\mathbf{0}) = 0$. Four-component runs update both $\rho$ and the current $J$.
4. **Rebuild screening, head, and $\Sigma^{xc}$.** From $(\psi^{\mathrm{QP}}, E^{\mathrm{QP}}, f)$, LORRAX rebuilds $\chi^0 \to W \to \Sigma^{xc}$ using `"tangential"` in production (`"cd"` is one-shot only) and refits band extrapolation. Under `head_correction = "full"`, `sc.head_update` updates the $\bq\to 0$ head using quasiparticle velocities: tangential QSGW defaults to `"berry"`, which reads **Berry curvature** data from `parallel_transport.h5` to evaluate the velocity commutator $[\mathbf{A}_\bk, \Sigma_\bk]$ ([velocity operator](velocity-operator.md#forms-qp)), and falls back to `"dft_velocity"` using `dipole.h5` if `parallel_transport.h5` is absent. For time-reversal-symmetric insulators, QSGW also supports BSE-ladder screening (`[gw] screening = "bse_ladder"`, i.e. $\mathrm{QSG\hat{W}}$) under `"tangential"`, `"cohsex"`, and `"gn_ppm"`, rebuilding the per-map RPA static rung and QP-basis ladder resolvent on every iteration (requiring `sc.head_update != "off"` when `head_correction = "full"` and refusing `"mpa"`; [ladder vertex corrections](ladder-w.md)).
5. **Rotate back.** Finally, $\Sigma^{\mathrm{QSGW}}$ is rotated back into the fixed mean-field basis to yield

$$
F[H] = T + V^{\mathrm{ion}} + V^{\mathrm H} + U\,\Sigma^{\mathrm{QSGW}} U^\dagger.
$$

## Band classes: QP matrix, scissored tail, and semicore {: #bands-qp }

Only the states in the rotating QP matrix $[0, b_3)$ mix through $U_\bk$, where $b_3 = n_{\mathrm{occ}} + \text{ncond}$ (or `number_bands_protected`) must lie within the left band range of the ISDF $\zeta$ fit. Higher bands $[b_3, \text{number\_bands})$ keep their mean-field orbitals and receive one rigid scissor shift $\beta$ per map, computed as a $Z$-weighted mean over the empty QP-matrix states so that satellite-contaminated states cannot drag the tail:

$$
E_{n\bk} \to E_{n\bk} + \beta,
\qquad
\beta = \frac{\sum_{\bk n} w_\bk u_{n\bk}\,(E^{\mathrm{QP}}_{n\bk} - E_{n\bk})}{\sum_{\bk n} w_\bk u_{n\bk}},
\qquad
u = \begin{cases}\min(Z, Z^{-1}) & Z > 0, \\ 0 & Z \le 0.\end{cases}
$$

<span id="bands-core"></span>Deep occupied states below `nval`—or separated by a valence gap of at least 4 eV—form the semicore class. At the fine frontier broadening $\eta = 0.25$ eV, deep semicore states often lose well-defined quasiparticle character ($Z \notin (0, 1]$), which can stall self-consistency from the very first map. LORRAX therefore evaluates semicore states on coarse windows broadened by $\eta_{\mathrm{semi}} = 5$ eV. By default (`sc.semicore = "auto"`, resolving to `"dft"`), LORRAX pins the semicore diagonal block of $H$ to its mean-field energies while retaining valence–semicore off-diagonal mixing. Setting `sc.semicore = "qp"` lets semicore eigenvalues move freely, whereas `sc.frozen_core_bands = N` completely decouples the lowest $N$ bands from the QP matrix while keeping them inside all band sums.

Smoothing $\Sigma^c$ with $\eta_{\mathrm{semi}} = 5$ eV introduces a controlled systematic shift governed to first order by the Cauchy–Riemann relation $\partial_\eta\,\mathrm{Re}\,\Sigma^c = \mathrm{Im}\,\partial_\omega\Sigma^c$:

$$
\delta\,\mathrm{Re}\,\Sigma^c_{ss}(E_s) \approx (\eta_{\mathrm{semi}} - \eta)\,\mathrm{Im}\,\partial_\omega\Sigma^c_{ss}(E_s).
$$

On a 6×6×6 AgI grid, the 5 eV semicore windows shift $\mathrm{Re}\,\Sigma^c$ downward by 0.51–2.19 eV on deep Ag 4s/4p and I 4d/5s shells, while near-gap levels within $E_F \pm 1$ eV move by only 3.6 meV RMS on 4×4×4 Fe and 2.9 meV RMS on 3×3 MoS₂. If you want sharper resolution on a specific semicore shell, override its window broadening with `[expert] sigma_omega_patches_ev`.

## Anderson mixing and convergence {: #mixing }

On dense band manifolds, the Jacobian of the QSGW map develops eigenvalues near $-3$ or below along oscillatory directions, so simple linear mixing falls into a 2-cycle. LORRAX therefore accelerates the fixed-point iteration exclusively with Anderson type-II mixing [2] (`[expert] sc_accelerator = "anderson"`, history depth `sc_history_depth = 20`), forming the next trial Hamiltonian from the newest $m + 1$ residuals $f_i = F[H_i] - H_i$:

$$
H_{n+1} = \sum_i \alpha_i\,F[H_i],
\qquad
\alpha = \arg\min_{\sum_i \alpha_i = 1} \left\|\sum_i \alpha_i f_i\right\|_P.
$$

Here $\alpha$ is real, because Hermitian matrices form a real vector space, and the metric $P$ weights each $\bk$ row by the square root of its star size so the norm matches the full Brillouin zone. The first update takes a half-step $H_1 = H_0 + f_0/2$; subsequent steps are undamped, dropping the oldest history vectors whenever the Gram condition number exceeds $10^{12}$ and taking a two-point secant step if a trial worsens past every residual in the window.

Stopping is decided solely by the driver rather than by the mixer: every evaluated input is judged against its own output, and convergence is accepted when the largest eigenvalue change across the rotating QP matrix—excluding the scissored tail—drops below `sc.tol_ev` (default $10^{-4}$ eV, typically $10^{-3}$ eV in production, within `sc.max_iter = 30` accelerated maps):

$$
\max_{n\bk}\big|E^{\mathrm{QP}}_{\mathrm{out},n\bk} - E^{\mathrm{QP}}_{\mathrm{in},n\bk}\big| < \varepsilon^{\mathrm{tol}}.
$$

If the label-free matrix residual $r_n = \max_\bk\|P(F[H_n] - H_n)P\|_2$ fails to fall by at least 10% over 12 maps—or if `sc.max_iter` is reached—LORRAX stops without writing terminal QP files and leaves `sc_seed/` on disk for inspection or restart. When diagnosing a slow run in `gwjax.out`, check `SC convergence:`, `SC matrix residual:`, `SC map gain:`, `SC W line sites re-planned`, and `SC semicore Z`. Most stalls trace to high empty bands near the top of $b_3$ whose $Z > 1$ drives local map gain above 1; lowering `ncond` cleanly removes them from the rotating subspace.

## One-shot G₀W₀ as map 0 {: #one-shot }

A one-shot $G_0W_0$ calculation (`[gw] calculation = "g0w0"`, the default) is simply map 0 of the same machinery, starting with $U = I$ and $E^{\mathrm{QP}} = E$ so $\Sigma^{xc}$ is evaluated at the mean-field energies and $V^{\mathrm H}$ uses the mean-field density (Fig. G11):

$$
H^{(0)} = T + V^{\mathrm{ion}} + V^{\mathrm H} + \tfrac{1}{2}\,\mathrm{Re}\big[\Sigma^{xc}_{mn\bk}(E_{m\bk}) + \Sigma^{xc}_{mn\bk}(E_{n\bk})\big].
$$

<figure class="flowchart" markdown>
[![One-shot quasiparticles](../assets/figures/g11.png)](../assets/figures/g11.png)
<figcaption><strong>Fig. G11.</strong> One-shot $G_0W_0$: evaluating $\Sigma^{\mathrm{QSGW}}$ at the mean-field energies (1), diagonalizing the one-shot QP Hamiltonian (2), and reporting BerkeleyGW-style diagonal energies `eqp0` and `eqp1` (3).</figcaption>
</figure>

Alongside the eigensystem of $H^{(0)}$, one-shot runs write the standard BerkeleyGW diagonal energies using $h = T + V^{\mathrm{ion}} + V^{\mathrm H}$ and $Z_{n\bk} = [1 - \partial_\omega\mathrm{Re}\,\Sigma^c_{nn\bk}]^{-1}_{E_{n\bk}}$:

$$
E^{(0)}_{n\bk} = \mathrm{Re}\,\langle n\bk|h + \Sigma^{xc}(E_{n\bk})|n\bk\rangle,
\qquad
E^{(1)}_{n\bk} = E_{n\bk} + Z_{n\bk}\big(E^{(0)}_{n\bk} - E_{n\bk}\big).
$$

In a converged QSGW run, by contrast, both `eqp0.dat` and `eqp1.dat` contain the self-consistent eigenvalues of $F[H]$.

## Outputs, continuation, and configuration {: #out-files }

A converged QSGW run writes its terminal outputs from the accepted map (along with updated static $W(0)$ tensors when enabled, so BSE can run directly on top of QSGW):

<div class="file-list" markdown>

`eqp0.dat`, `eqp1.dat`, `eqp0_iterNNNN.dat`
:   Converged $F[H]$ eigenvalues (sorted per $\bk$ on the WFN wedge) and per-map iteration history.

`qp_wfn_rotations.h5`
:   Accepted-map rotations $U_\bk$, eigenvalues $E^{\mathrm{QP}}$, occupations, and $E_F$.

`WFN_qp.h5`
:   Rotated quasiparticle orbitals with updated energies (written when `write_wfn_h5 = true`; opt-in, default `false`).

`dipole_qsgw.h5`
:   Quasiparticle velocity matrix elements $U^\dagger \hat{\mathbf{v}}^{\mathrm{QSGW}} U$ when a velocity head update is active.

`sigma_diag.dat`
:   Mean-field-basis diagnostic diagonals (on-shell QSGW omits `sigC` and `sigXC` unless `sigma_omega_grid_debug = true`).

`sc_seed/qp_wfn_rotations.h5`, `sc_seed/sc_checkpoint.h5`
:   Warm seed and Anderson history updated after each map. Pass `sc_seed/qp_wfn_rotations.h5` via `sc.initial_qp_rotations_file` to resume an interrupted trajectory or seed a four-component QSGW run from a converged charge QSGW run.

</div>

A typical production QSGW section in `lorrax.toml` looks like this:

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

Low-level iteration controls—`density_self_consistent`, `sc_history_depth`, `sc_on_ibz`, `sc_dump_dir`, `sigma_out_of_grid`, `sigma_omega_grid_debug`, and `sigma_omega_patches_ev`—belong in `[expert]` ([GW keywords](../drivers/gw/keywords.md#sc)).

## References

1. T. Kotani, M. van Schilfgaarde, and S. V. Faleev, *Phys. Rev. B* **76**, 165106 (2007); M. van Schilfgaarde, T. Kotani, and S. Faleev, *Phys. Rev. Lett.* **96**, 226402 (2006).
2. D. G. Anderson, *J. ACM* **12**, 547 (1965); P. Pulay, *Chem. Phys. Lett.* **73**, 393 (1980); L. Hedin, *Phys. Rev.* **139**, A796 (1965).
