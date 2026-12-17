# Physics overview

`LORRAX` Real-space, real-axis GW and BSE: ISDF compression, minimax time–frequency transforms on the real frequency axis, tangential $W(\omega)$, and matrix-free BSE.
{: .page-summary }

Plane-wave GW codes such as BerkeleyGW solve Hedin's equations by summing explicitly over band pairs $(c,v)$ and $\bk$-point pairs ($N_c N_v N_k^2$) and inverting $N_G \times N_G$ dielectric matrices across dense frequency grids. That formulation scales as $O(N^4)$ in GW and $O(N^6)$ in BSE, and requires separate fine- and shifted-grid DFT runs for optical absorption. LORRAX solves the same GW and Bethe–Salpeter equations from a single coarse DFT grid around four algorithmic ideas:

- **ISDF spatial compression.** Reconstructs every orbital product from its values at $N_\mu \ll N_r$ real-space interpolation points $\br_\mu$, replacing $N_G \times N_G$ Coulomb and dielectric matrices with compact $N_\mu \times N_\mu$ operators.
- **Minimax time–frequency transforms on the real frequency axis.** Converts $O(N^4)$ band-pair frequency sums in $\chi^0$ and $\Sigma^c$ into $O(N^3)$ equal-time products of Green's functions $G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)$ and $O(N_k \log N_k)$ $\bk$-space FFTs—pairing **real-time to real-frequency** transforms for low-energy resonant states with **imaginary-time to real-frequency** transforms for high-energy states, with no analytic continuation.
- **Tangential shared-pole $W(\omega)$.** Probes dynamic screening $W^c_\bq(z)$ at 18–40 smooth complex frequencies and condenses millions of RPA transitions into at most $N_\mu$ shared real poles whose analytic time transform $W^c_\bq(t)$ integrates $\Sigma^c(\omega)$ directly on the real frequency axis.
- **Matrix-free BSE with ingredient interpolation.** Just as plane-wave DFT supplies $H\psi$ to Davidson without ever building $H$, LORRAX applies $H^{\mathrm{BSE}} X$ matrix-free on the $N_\mu$ points—scaling cleanly to **many hundreds of bands** and millions of transitions where explicit dense kernels are prohibitive—and interpolates the ingredients ($\psi$, $E^{\mathrm{QP}}$, $V$, $W(0)$) directly to fine grids and finite $\bQ$ via the [H-transform](../utilities/bands.md#how) (in-memory orbital interpolation) and range-split $W(0)$.

## ISDF compression and scaling {: #isdf }

ISDF [2] expands every pair density across the unit cell from its values at $N_\mu$ orbit-closed real-space points $\br_\mu$:

$$
\psi^*_{m\bk}(\br)\,\psi_{n,\bk+\bq}(\br) \approx \sum_{\mu=1}^{N_\mu} \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n,\bk+\bq}(\br_\mu).
$$

Contracting the band-independent interpolation vectors $\zeta_{\bq\mu}$ once with the bare Coulomb kernel compresses the $\zeta$-basis interactions $V_\bq(\mu,\nu)$ and $W_\bq(\mu,\nu;z)$—and point-sampled $\chi^0_\bq(\br_\mu,\br_\nu;z)$—into compact $N_\mu \times N_\mu$ matrices ([ISDF and V(q)](isdf.md)). Because $N_b$ and $N_\mu$ both grow linearly with atom count $N$ at fixed $\bk$-grid—and lattice FFTs replace explicit $\bk$-pair sums—LORRAX cuts scaling from $O(N^4) \to O(N^3)$ in GW, from $O(N^6) \to O(N^4)$ in BSE, and from $O(N_k^2) \to O(N_k\log N_k)$ in $\bk$-points:

| Scaling axis | Plane-wave (e.g., BerkeleyGW) | LORRAX |
|---|---|---|
| Atoms $N$ (fixed $\bk$-grid) | $O(N^4)$ GW · $O(N^6)$ BSE | $O(N^3)$ GW · $O(N^4)$ BSE |
| $\bk$-points $N_k$ (fixed cell) | $O(N_k^2)$ GW and BSE | $O(N_k \log N_k)$ GW and BSE |

The calculation memory bottleneck is inverting $\varepsilon_\bq(\omega) = I - V_\bq\chi^0_\bq(\omega)$ for a single $(\bq,\omega)$. Each $N_\mu \times N_\mu$ `complex128` matrix takes $16 N_\mu^2$ bytes ($16 N_\mu^2/P$ per GPU on a square $P = p^2$ mesh), with roughly 4–5 aggregate copies live during GN-PPM inversion and up to ~20 peak copies during full-frequency tangential pole fitting. Three-tier streaming across GPU HBM, host RAM, and local scratch disk keeps device memory scaling as $N_q^0$ across arbitrary $\bk$-grids.

At the default `eqp_tolerance = 5.0` meV, off-grid Coulomb refinement gives $N_\mu \approx 3 N_b$ for two-component SOC spinors and $N_\mu \approx 5 N_b$ for scalar runs ([interpolation-point selection](centroid-selection.md)). As a rough single-node guide on 4 GPUs (40 GB / 80 GB per GPU), that fits ~10k / ~15k spinor bands (~7k / ~11k scalar) in GN-PPM or ~6k / ~9k spinor bands in full-frequency tangential GW ([Running on clusters](../using/clusters.md#workspace-heuristics)).

## Space–time products on the real frequency axis {: #space-time }

<span id="approx"></span>On the points $\br_\mu$, both $\chi^0$ and $\Sigma^c$ become equal-time products on the Born–von Kármán supercell lattice $\bR$ [1]:

$$
\begin{aligned}
\chi^0_\bR(\br_\mu,\br_\nu;t) &= -i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t), \\
\Sigma^c_\bR(\br_\mu,\br_\nu;t) &= i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t), \qquad t \gtrless 0,
\end{aligned}
$$

where $G^>$ ($t > 0$) sums over empty states, $G^<$ ($t < 0$) sums over occupied states, $W^c = W - V$, and the products act elementwise across point-sampled $(\br_\mu, \br_\nu)$ and $\zeta$-basis $(\mu, \nu)$ slots.

Building $G^{\gtrless}_\bk(\br_\mu,\br_\nu;t)$ on the fly at one time node at a time replaces explicit band-pair sums with single-band products and lattice FFTs—nothing is stored over time. Splitting $G$ and the shared-pole [tangential $W^c$](tangential-w.md) by energy restricts the costly **real-time to real-frequency** transform to the small resonant window around $E_F$, while high-energy states use ~8-node **imaginary-time to real-frequency** transforms ([time–frequency transforms](time-frequency.md)). Exact contour deformation (`"cd"`) provides a pole-free benchmark ([frequency treatments](frequency-treatments.md)).

By default LORRAX uses RPA ($\Gamma = 1$), with optional electron–hole ladder screening (`screening = "bse_ladder"`, [ladder vertex corrections](ladder-w.md)), analytic $\bq\to 0$ velocity heads ([q → 0 head](q0-head.md)), band-tail extrapolation in $G$ ([band extrapolation](band-extrapolation.md)), and static $W(0)$ under TDA or full BSE coupling ([BSE theory](../drivers/bse/theory.md)) [3]. Fractional `WFN.h5` occupations automatically engage LORRAX's [metallic route](metals.md)—combining fixed-$N$ Fermi–Dirac occupations, retarded $\chi^0$, and an ab initio Drude/Lindhard $\bq\to 0$ head under `frequency_dependence = "tangential"`.

## Workflow and conventions {: #chain }

<span id="map"></span>Every run starts from one coarse `WFN.h5`, `data-file-schema.xml`, and norm-conserving `*.upf` files—with `[gw] restart = "do_preprocessing"` building `interp_points.dat` and [`onebody.h5`](../utilities/onebody.md) ($T + V^{\mathrm{ion}}$, analytic velocity dipoles, and Berry links) automatically before GW. The [GW driver](../drivers/gw/index.md) solves one-shot $G_0W_0$ or [QSGW](qsgw.md) [3], archiving $V_\bq$ and static $W_\bq(0)$ in `tmp/interactions.h5` for downstream [bands](../utilities/bands.md), [downfold](../utilities/downfold.md), [BSE](../drivers/bse/index.md), and [exciton-bands](../drivers/exciton-bands/index.md).

LORRAX reads Quantum ESPRESSO's irreducible $\bk$-wedge directly together with `data-file-schema.xml`—handling spin–orbit coupling and broken time-reversal symmetry in magnets—and unfolds operators on the fly, so never disable symmetries (`nosym`, `noinv`, or `no_t_rev`) in QE ([symmetry](symmetry.md)). Meanwhile, `onebody.h5` differentiates nonlocal UPF projectors analytically to build $\hat{\mathbf{v}} = \hat{\mathbf{p}} - i[\hat{\mathbf{r}}, V^{\mathrm{NL}}]$—eliminating BerkeleyGW's shifted `WFNq` run—together with discrete Berry connection links $\mathbf{A}_\bk$ for QSGW ([velocity operator](velocity-operator.md)).

<figure class="flowchart" markdown>
[![Full-frequency GW driver](../assets/figures/g0.png)](../assets/figures/g0.png)
<figcaption markdown="span"><strong>Fig. G0.</strong> GW workflow: (1) ISDF fit and $V_\bq$, (2) $\chi^0 \to W$ and the tangential model of $W^c$, (3) real-axis $\Sigma^c = iG^{\gtrless}W^c$ and $\Sigma^x$, and (4) quasiparticle diagonalization with optional QSGW iteration.</figcaption>
</figure>

Operator labels are superscripts ($V^{\mathrm H}, \Sigma^x, E^{\mathrm{QP}}_{n\bk}$) and indices are subscripts; point-sampled arrays take $(\br_\mu,\br_\nu)$ whereas $\zeta$-basis operators take $(\mu,\nu)$. Internally LORRAX uses Rydberg atomic units, while energies in `lorrax.in`, `eqp*.dat`, and logs are in eV.

## References

1. H. N. Rojas, R. W. Godby, and R. J. Needs, *Phys. Rev. Lett.* **74**, 1827 (1995).
2. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015); K. Dong, W. Hu, and L. Lin, *J. Chem. Theory Comput.* **14**, 1311 (2018).
3. T. Kotani, M. van Schilfgaarde, and S. V. Faleev, *Phys. Rev. B* **76**, 165106 (2007); M. Rohlfing and S. G. Louie, *Phys. Rev. B* **62**, 4927 (2000).
