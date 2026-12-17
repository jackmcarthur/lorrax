# Quasiparticle self-consistency

`[gw] calculation = "qsgw"` Static Hermitian $\Sigma^{\mathrm{QSGW}}$, full-matrix quasiparticle self-consistency, and one-shot $G_0W_0$ as iteration 0.
{: .page-summary }

Quasiparticle self-consistent GW (QSGW) projects the dynamical self-energy $\Sigma^{xc}(\omega)$ onto a static Hermitian operator and solves for the Hamiltonian whose own orbitals and eigenvalues regenerate it [1]. Converging that fixed point removes mean-field starting-point bias across the Brillouin zone. LORRAX solves this full-matrix fixed-point problem in the fixed mean-field basis by applying exact unitary rotations to the DFT orbitals at every step—preventing cumulative round-off drift and avoiding DFT restarts—while updating the Hartree potential and Berry-connection velocity matrix elements on the fly ([QSGW head update](q0-head.md#qsgw-head)). Each iteration rebuilds real-axis [tangential screening](tangential-w.md) $W_\bq(\mu,\nu;\omega)$—or electron–hole [ladder screening](ladder-w.md) for $\mathrm{QSG}\hat{W}$—directly on the updated quasiparticle spectrum, with standard one-shot $G_0W_0$ falling out cleanly as iteration 0.

<figure class="flowchart" markdown>
[![QSGW self-consistency cycle](../assets/figures/g12.png)](../assets/figures/g12.png)
<figcaption markdown="span"><strong>Fig. G12.</strong> One QSGW iteration: diagonalize $H$ and rotate orbitals (1), update occupations and $V^{\mathrm H}$ (2), rebuild $W$ and $\Sigma^{\mathrm{QSGW}}$ (3), and assemble $F[H]$ for Anderson mixing (4).</figcaption>
</figure>

## The QSGW fixed-point map {: #om-occ }

In the quasiparticle eigenbasis, LORRAX forms the Kotani–van Schilfgaarde–Faleev **Mode A** Hermitian self-energy by averaging on-shell matrix elements at both state energies:

$$
\langle m\bk|\Sigma^{\mathrm{QSGW}}|n\bk\rangle=\tfrac{1}{2}\,\mathrm{Re}\big[\Sigma^{xc}_{mn\bk}(E^{\mathrm{QP}}_{m\bk})+\Sigma^{xc}_{mn\bk}(E^{\mathrm{QP}}_{n\bk})\big],
$$

where $\mathrm{Re}[M]\equiv\tfrac{1}{2}(M+M^\dagger)$ denotes the **Hermitian part** of the matrix $M$ (not its elementwise real part, which would break complex Bloch-state phases and unitarity). Unlike Mode B—which freezes off-diagonal elements at a single reference energy $E_F$ and favors states near the Fermi level—Mode A evaluates every $(m,n)$ coupling at the actual quasiparticle energies $E^{\mathrm{QP}}_{m\bk}$ and $E^{\mathrm{QP}}_{n\bk}$, treating all active valence and conduction states symmetrically. Writing the Hamiltonian in the fixed mean-field basis defines the fixed-point map $H = F[H]$,

$$
F[H] = T + V^{\mathrm{ion}} + V^{\mathrm H} + U\Sigma^{\mathrm{QSGW}}U^\dagger, \qquad H = F[H],
$$

where $U_\bk$ rotates from the quasiparticle eigenbasis back to the fixed DFT basis and $T + V^{\mathrm{ion}}$ is read once from `onebody.h5` (`/kin_ion`). Fixed coordinates keep mixer differences well defined, and no linearization $Z$-factor enters at the fixed point since $\Sigma$ is already evaluated at the converged $E^{\mathrm{QP}}$.

Each iteration evaluates $F[H]$ in five steps:

1. **Diagonalize and rotate.** Diagonalizing $H_\bk=U_\bk\mathrm{diag}(E^{\mathrm{QP}}_\bk)U_\bk^\dagger$ rotates $\psi^{\mathrm{QP}}_{n\bk}=\sum_m U_{mn\bk}\psi_{m\bk}$ directly from DFT orbitals, avoiding cumulative round-off; overlap assignment preserves band labels across crossings.
2. **Update occupations.** Insulators take midgap steps; metals solve fixed-$N$ Fermi–Dirac occupations directly from each spectrum without mixing $E_F$ ([metals](metals.md#occ-map)).
3. **Rebuild Hartree.** Unless `[expert] density_self_consistent = false`, Poisson's equation updates $V^{\mathrm H}$ (and the relativistic current on 4c runs) from $\psi^{\mathrm{QP}}$.
4. **Rebuild $W$, head, and $\Sigma^{xc}$.** LORRAX rebuilds $\chi^0\to W\to\Sigma^{xc}$ (`"tangential"` in production) and refits [band extrapolation](band-extrapolation.md). Because RPA omits electron–hole attraction in $W$ and tends to overshoot QSGW band gaps, setting `screening = "bse_ladder"` swaps $\mathcal{H}^{\mathrm{RPA}} \to \mathcal{H}^{\mathrm{BSE}}$ matrix-free for $\mathrm{QSG}\hat{W}$ ([ladder vertex corrections](ladder-w.md)). Under `head_correction = "full"`, `sc.head_update = "berry"` reads the Berry connection from `onebody.h5` (`/parallel_transport`) for the velocity commutator $[\mathbf{A}_\bk,\Sigma_\bk]$ ([velocity operator](velocity-operator.md#forms-qp)).
5. **Rotate back.** Transforming $\Sigma^{\mathrm{QSGW}}$ to the DFT basis yields $F[H]$.

## Band classes and semicore {: #bands-qp }

Only states inside $[0,b_3)$ ($b_3=n_{\mathrm{occ}}+\text{ncond}$) mix through $U_\bk$. Higher empty bands retain DFT orbitals and receive a $Z$-weighted rigid scissor shift at each iteration so poorly defined satellite states do not distort the upper conduction manifold.

<span id="bands-core"></span>Deep shells below `nval` (or below a 4 eV gap) often lose quasiparticle weight ($Z\notin(0,1]$) at $\eta=0.25$ eV and are evaluated on coarse windows ($\eta_{\mathrm{semi}}=5$ eV). The default `sc.semicore = "dft"` (with `"auto"` accepted as an alias) pins the semicore diagonal block to DFT while retaining valence–semicore hybridization. Setting `"qp"` frees those eigenvalues, and `sc.frozen_core_bands = N` decouples the lowest $N$ bands from $H$ without dropping them from band sums.

## Anderson mixing and convergence {: #mixing }

Because the Jacobian of $F[H]$ acquires strongly negative eigenvalues on dense manifolds, linear mixing oscillates. LORRAX accelerates the fixed point with Anderson type-II mixing [2] (`[expert] sc_history_depth = 20`) over $\sqrt{w_\bk}$-weighted Hermitian matrices: one half-step, then undamped updates guarded by conditioning checks and a secant fallback. Convergence holds once $\max_{n\bk}|E^{\mathrm{QP}}_{\mathrm{out},n\bk}-E^{\mathrm{QP}}_{\mathrm{in},n\bk}|$ over the protected (non-scissored) bands drops below `sc.tol_ev` (default $10^{-4}$ eV; $10^{-3}$–$5\times10^{-3}$ eV in production). Stalls almost always stem from high empty states near $b_3$ with anomalous $Z$; lowering `ncond` resolves them immediately.

## One-shot G₀W₀ as iteration 0 {: #one-shot }

One-shot $G_0W_0$ (`calculation = "g0w0"`) runs iteration 0 from $U = I$ and DFT energies (Fig. G11), writing the diagonal perturbative $E^{(0)}_{n\bk}$ and $Z$-linearized $E^{(1)}_{n\bk} = E^{\mathrm{DFT}}_{n\bk} + Z_{n\bk}(E^{(0)}_{n\bk} - E^{\mathrm{DFT}}_{n\bk})$ ([quasiparticle equations](frequency-treatments.md#qp-equations)) to `eqp0.dat` and `eqp1.dat` (matching BerkeleyGW), while the eigenvalues and eigenvectors $U_\bk$ of $H^{(0)}$ go to `sigma_mnk.h5`. Converged QSGW writes the eigenvalues of $F[H]$ to both `eqp0.dat` and `eqp1.dat`.

<figure class="flowchart" markdown>
[![One-shot quasiparticles](../assets/figures/g11.png)](../assets/figures/g11.png)
<figcaption markdown="span"><strong>Fig. G11.</strong> One-shot $G_0W_0$: build $\Sigma^{\mathrm{QSGW}}$ at DFT energies (1), diagonalize $H^{(0)}$ into <code>sigma_mnk.h5</code> (2), and write diagonal <code>eqp0.dat</code>/<code>eqp1.dat</code> (3).</figcaption>
</figure>

## Outputs and configuration {: #out-files }

Enable self-consistency with `[gw] calculation = "qsgw"` and configure iteration limits, tolerances, semicore handling, and head updates under `[gw] sc` ([GW keywords](../drivers/gw/keywords.md#sc)). Converged runs write `eqp0.dat`, `eqp1.dat`, `eqp0_iterNNNN.dat`, `sigma_diag.dat`, `dipole_qsgw.h5`, updated $W(0)$ in `tmp/interactions.h5`, and `sigma_mnk.h5` (embedding $U_\bk$, $E^{\mathrm{QP}}$, and occupations under `/qp_rotations`), with per-iteration checkpoints in `tmp/sc_seed/` (`sc.initial_qp_rotations_file`) and optional rotated `WFN_qp.h5` via `[gw] write_wfn = true` ([GW files](../drivers/gw/files.md)).

## References

1. T. Kotani, M. van Schilfgaarde, and S. V. Faleev, *Phys. Rev. B* **76**, 165106 (2007).
2. D. G. Anderson, *J. ACM* **12**, 547 (1965); P. Pulay, *Chem. Phys. Lett.* **73**, 393 (1980).
