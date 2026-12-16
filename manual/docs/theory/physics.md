# Physics overview

`LORRAX` Real-space, real-axis GW and BSE: ISDF compression, minimax time–frequency transforms, H-transform interpolation, and $N_q^0$ three-tier residency.
{: .page-summary }

Plane-wave GW codes such as BerkeleyGW spend most of their budget constructing matrix elements $M_{mn}(\bk,\bq,\bG)$, inverting $N_G \times N_G$ dielectric matrices $\varepsilon_{\bG\bG'}$ across dense frequency meshes, and summing explicitly over band pairs—then require separate fine- and shifted-grid DFT runs for optical absorption. LORRAX solves the same Hedin GW and Bethe–Salpeter physics from one coarse DFT grid via four ideas:

- **ISDF spatial compression.** Reconstructs $O(N_b^2)$ orbital products from their values at $N_\mu$ real-space interpolation points $\br_\mu$, shrinking $N_G \times N_G$ Coulomb and screening matrices into compact $N_\mu \times N_\mu$ operators.
- **Minimax space–time.** Converts $O(N^4)$ band-pair frequency sums in $\chi^0$ and $\Sigma^c$ into $O(N^3)$ equal-time products of Green's functions $G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)$ and $\bk$-space FFTs across a handful of logarithmic time nodes.
- **Tangential real-axis $W(\omega)$.** Probes dynamic screening $W^c_\bq(z)$ at 18–40 complex frequencies and condenses it into shared real poles whose analytic time transform $W^c_\bq(t)$ integrates $\Sigma^c(\omega)$ straight onto the real axis—no analytic continuation.
- **Matrix-free BSE, H-transform, and range-split $W(0)$.** Applies BSE exchange and direct kernels matrix-free in real space while interpolating quasiparticles and splitting $W(0)$ in process, eliminating explicit BSE matrices and all fine-grid or shifted DFT runs.

## ISDF scaling and GPU memory footprint {: #isdf }

ISDF [2] expands every pair density from its samples at $N_\mu$ orbit-closed points $\br_\mu$:

$$
\psi^*_{m\bk}(\br)\,\psi_{n,\bk+\bq}(\br) \approx \sum_{\mu=1}^{N_\mu} \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n,\bk+\bq}(\br_\mu).
$$

Contracting the band-independent vectors $\zeta_{\bq\mu}$ with the bare Coulomb kernel compresses $V_\bq$, $\chi^0_\bq$, and $W_\bq$ into $N_\mu \times N_\mu$ matrices indexed by $(\mu,\nu)$ ([ISDF and V(q)](isdf.md)). Since $N_b$ and $N_\mu$ both grow linearly with atom count $N$ at fixed $\bk$-grid, GW scales as $O(N^3)$ and BSE as $O(N^4)$.

Inverting $\varepsilon_\bq = I - V_\bq\chi^0_\bq$ sets GPU memory: each $N_\mu \times N_\mu$ `complex128` matrix occupies $16 N_\mu^2$ bytes ($16 N_\mu^2/P$ per rank on a square $P = p^2$ GPU mesh). At the default 5 meV tolerance (`[interp_points] eqp_tolerance = 5.0`), off-grid Coulomb refinement gives $N_\mu \sim 5 N_b$ (scalar) or $3 N_b$ (SOC spinors; [interpolation-point selection](centroid-selection.md)). Three-tier streaming across GPU HBM, host RAM, and rank-local disk keeps device memory scaling as $N_q^0$ on dense $\bq$-meshes ([parallel algorithms](parallel-algorithms.md)).

## Real-axis space–time evaluation {: #space-time }

<span id="approx"></span>On the points $\br_\mu$ (with $\zeta$-basis interactions $W^c_\bR(\mu,\nu;t)$), both $\chi^0$ and $\Sigma^c$ become pointwise products on the Born–von Kármán lattice $\bR$ and real time $t$ [1]:

$$
\chi^0_\bR(\br_\mu,\br_\nu;t) = -i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t), \qquad
\Sigma^c_\bR(\br_\mu,\br_\nu;t) = i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t), \qquad t \gtrless 0.
$$

Building $G^{\gtrless}_\bk(\br_\mu,\br_\nu;t)$ on the fly at logarithmic minimax time nodes replaces explicit band-pair sums with rank-local lattice FFTs ([time–frequency transforms](time-frequency.md)). Shared-pole tangential $W^c_\bq(\mu,\nu;z)$ ([tangential W](tangential-w.md)) folds $\Sigma^c(t)$ directly onto the broadened real axis ($\eta = \texttt{broadening}$, default `0.25` eV), while exact contour deformation (`"cd"`) provides a pole-free reference ([frequency treatments](frequency-treatments.md), [contour deformation](contour-deformation.md)).

By default LORRAX uses RPA ($\Gamma = 1$), with optional electron–hole ladder screening (`screening = "bse_ladder"`, [ladder vertex corrections](ladder-w.md)), analytic $\bq\to 0$ velocity heads ([q → 0 head](q0-head.md)), band-tail extrapolation in $G$ ([band extrapolation](band-extrapolation.md)), and static $W(0)$ under TDA or full BSE coupling ([BSE theory](../drivers/bse/theory.md)).

## Workflow and file pipeline {: #chain }

Every run starts from one coarse BerkeleyGW-format `WFN.h5` and [`onebody.h5`](../utilities/onebody.md) ($T + V^{\mathrm{ion}}$, analytic velocity dipoles, and Berry links—replacing `vxc.dat`, `kih.dat`, and `WFNq`). The [GW driver](../drivers/gw/index.md) builds the Hermitian quasiparticle Hamiltonian $H_\bk = T + V^{\mathrm{ion}} + V^{\mathrm H} + \Sigma^{\mathrm{QSGW}}$ for one-shot $G_0W_0$ or [QSGW](qsgw.md), writes shared-pole screening to `tmp/screening/model.h5`, archives $V_\bq$ and static $W_\bq(0)$ in `tmp/interactions.h5`, and embeds quasiparticle rotations in `sigma_mnk.h5` (`/qp_rotations`).

<figure class="flowchart" markdown>
[![Full-frequency GW driver](../assets/figures/g0.png)](../assets/figures/g0.png)
<figcaption markdown="span"><strong>Fig. G0.</strong> GW workflow: (1) ISDF fit and $V_\bq$, (2) $\chi^0 \to W$ and the tangential model of $W^c$, (3) real-time $\Sigma^c = iG^{\gtrless}W^c$ and $\Sigma^x$, and (4) quasiparticle diagonalization with optional QSGW iteration.</figcaption>
</figure>

Downstream, [BSE](../drivers/bse/index.md) and finite-$\bQ$ [exciton-bands](../drivers/exciton-bands/index.md) read `tmp/interactions.h5` (or `downfold/tmp/interactions.h5` on large supercells), using in-process [H-transform](../utilities/bands.md) interpolation on `[bse] kgrid_fine` and analytical long-range splitting of $W(0)$ ([W range splitting](w-range-splitting.md)) in place of `WFN_fi`.

## Conventions {: #map }

Operator labels are superscripts ($V^{\mathrm H}, \Sigma^x, E^{\mathrm{QP}}_{n\bk}$) and indices are subscripts; point-sampled arrays take $(\br_\mu,\br_\nu)$ whereas $\zeta$-basis operators take $(\mu,\nu)$. Reciprocal-to-real transforms are always inverse FFTs. Internally LORRAX uses Rydberg atomic units, while energies in `lorrax.in`, `eqp*.dat`, and logs are in eV.

## References

1. H. N. Rojas, R. W. Godby, and R. J. Needs, *Phys. Rev. Lett.* **74**, 1827 (1995).
2. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015); K. Dong, W. Hu, and L. Lin, *J. Chem. Theory Comput.* **14**, 1311 (2018).
3. T. Kotani, M. van Schilfgaarde, and S. V. Faleev, *Phys. Rev. B* **76**, 165106 (2007); M. Rohlfing and S. G. Louie, *Phys. Rev. B* **62**, 4927 (2000).
