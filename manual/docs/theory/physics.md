# Physics overview

`LORRAX` Real-space, real-axis GW and BSE: ISDF compression, minimax time–frequency transforms, H-transform interpolation, and $O(N_q^0)$ three-tier residency.
{: .page-summary }

Plane-wave GW codes spend most of their budget constructing matrix elements $M_{mn}(\bk,\bq,\bG)$ and summing explicitly over band pairs across dense frequency meshes. LORRAX removes both bottlenecks by compressing pair densities onto $N_\mu$ real-space interpolation points $\br_\mu$ and evaluating $\chi^0$ and $\Sigma^c$ directly in real time on the broadened real frequency axis.

## Workflow and departures from plane-wave GW/BSE {: #chain }

Every calculation starts from a single coarse BerkeleyGW-format `WFN.h5` and `onebody.h5`, which bundles $T + V^{\mathrm{ion}}$, analytic velocity dipoles, and Berry connection links—obviating `vxc.dat`, `kih.dat`, and `WFNq`. The [GW driver](../drivers/gw/index.md) builds the Hermitian quasiparticle Hamiltonian $H_\bk = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{\mathrm{QSGW}}$ in the mean-field basis for one-shot $G_0W_0$ or self-consistent [QSGW](qsgw.md). It archives $V_\bq$ and static $W_\bq(0)$ in `tmp/interactions.h5`, and embeds quasiparticle rotations inside `sigma_mnk.h5` (`/qp_rotations`).

<figure class="flowchart" markdown>
[![Full-frequency GW driver](../assets/figures/g0.png)](../assets/figures/g0.png)
<figcaption><strong>Fig. G0.</strong> GW workflow: (1) ISDF fit and $V_\bq$, (2) $\chi^0 \to W$ and the tangential model of $W^c$, (3) real-time $\Sigma^c = iG^{\gtrless}W^c$ and $\Sigma^x$, and (4) quasiparticle diagonalization with optional QSGW iteration.</figcaption>
</figure>

Downstream, the [BSE](../drivers/bse/index.md) and finite-$\bQ$ [exciton-bands](../drivers/exciton-bands/index.md) drivers apply the exchange and direct kernels matrix-free straight from `tmp/interactions.h5` (or a compact `downfold/tmp/interactions.h5` bundle on large supercells). Instead of a separate fine-grid DFT run (`WFN_fi`), `[bse] kgrid_fine` interpolates quasiparticle states and dipoles in process via the [H-transform](../utilities/htransform.md), paired with short-/long-range splitting of $W(0)$ ([W range splitting](w-range-splitting.md)).

## Real-axis space–time evaluation {: #space-time }

<span id="approx"></span>On the interpolation points $\br_\mu$, both $\chi^0$ and $\Sigma^c$ factor into pointwise products on the Born–von Kármán lattice $\bR$ and real time $t$ [1]:

$$
\chi^0_\bR(\br_\mu,\br_\nu;t) = -i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t), \qquad
\Sigma^c_\bR(\br_\mu,\br_\nu;t) = i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t), \qquad t \gtrless 0.
$$

Evaluating $G^{\gtrless}_\bk(\br_\mu,\br_\nu;t)$ on the fly at a logarithmic set of minimax time nodes removes explicit band-pair sums and reduces momentum convolutions to rank-local lattice FFTs ([time–frequency transforms](time-frequency.md)). Production GW represents $W^c_\bq(\mu,\nu;z)$ via a shared-pole tangential model (`tmp/screening/model.h5`) whose time transform $W^c_\bq(t)$ is analytic—and even under time-reversal symmetry ([tangential W](tangential-w.md)). Crucially, transforming $\Sigma^c(t)$ straight onto the broadened real axis ($\eta = \texttt{broadening}$, default `0.25` eV) obviates analytic continuation and eliminates Padé instability. Exact contour deformation (`"cd"`) remains available as a pole-free reference ([frequency treatments](frequency-treatments.md), [contour deformation](contour-deformation.md)).

By default LORRAX sets $\Gamma = 1$ in $\Sigma$ and $P$ (RPA), with optional electron–hole ladder screening in $W$ (`screening = "bse_ladder"`, [ladder vertex corrections](ladder-w.md)). Analytic $\bq\to 0$ velocity heads ([q → 0 head](q0-head.md)), band-tail extrapolation in $G$ ([band extrapolation](band-extrapolation.md)), and static $W(0)$ under TDA or full BSE coupling ([BSE theory](../drivers/bse/theory.md)) complete the physical model.

## ISDF scaling and GPU memory footprint {: #isdf }

ISDF [2] expands pair densities from their samples at $N_\mu$ orbit-closed points, $\psi^*_{m\bk}(\br)\psi_{n,\bk+\bq}(\br) \approx \sum_\mu \zeta_{\bq\mu}(\br)\psi^*_{m\bk}(\br_\mu)\psi_{n,\bk+\bq}(\br_\mu)$, compressing $V_\bq$, $\chi^0_\bq$, and $W_\bq$ into $N_\mu \times N_\mu$ matrices ([ISDF and V(q)](isdf.md)). Because $N_b$ and $N_\mu$ both grow linearly with atom count $N$ at fixed $\bk$-grid, GW scales as $O(N^3)$ and BSE as $O(N^4)$, keeping large supercells tractable.

Inverting $\varepsilon_\bq = I - V_\bq\chi^0_\bq$ sets the salient GPU memory footprint: each $N_\mu \times N_\mu$ `complex128` matrix occupies $16 N_\mu^2$ bytes and is distributed across a square $P = p^2$ GPU mesh ($16 N_\mu^2/P$ per rank). At the default 5 meV tolerance (`[interp_points] p_tolerance = 5.0`), off-grid Coulomb refinement typically gives $N_\mu \sim 5 N_b$ for scalar runs and $N_\mu \sim 3 N_b$ for two-component SOC spinor runs ([interpolation-point selection](centroid-selection.md)). Indeed, dense $\bq$-meshes never exhaust GPU HBM: LORRAX streams single $\bq$-faces and 2D sub-tiles automatically across GPU HBM, host RAM, and rank-local disk, holding GPU memory at $O(N_q^0)$ ([parallel algorithms](parallel-algorithms.md)).

## Conventions {: #map }

Operator labels are superscripts ($V^{\mathrm H}, \Sigma^x, E^{\mathrm{QP}}_{n\bk}$) and indices are subscripts; point-sampled arrays take $(\br_\mu,\br_\nu)$ whereas $\zeta$-basis operators take $(\mu,\nu)$. Reciprocal-to-real transforms are always inverse FFTs. Internally LORRAX uses Rydberg atomic units, while energies in `lorrax.in`, `eqp*.dat`, and logs are in eV.

## References

1. H. N. Rojas, R. W. Godby, and R. J. Needs, *Phys. Rev. Lett.* **74**, 1827 (1995).
2. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015); K. Dong, W. Hu, and L. Lin, *J. Chem. Theory Comput.* **14**, 1311 (2018).
3. T. Kotani, M. van Schilfgaarde, and S. V. Faleev, *Phys. Rev. B* **76**, 165106 (2007); M. Rohlfing and S. G. Louie, *Phys. Rev. B* **62**, 4927 (2000).
