# Metals

`[gw] smearing` Fixed-$N$ Fermi–Dirac occupations, intraband Drude/Thomas–Fermi screening, and full-frequency metallic GW.
{: .page-summary }

LORRAX flags a metal whenever any `WFN.h5` occupation differs from an integer by $>10^{-6}$ (or the filled band count varies with $\bk$), threading one fixed-$N$ Fermi–Dirac state through $\chi^0$, the $\bq\to 0$ head, and $\Sigma$ under `[gw] frequency_dependence = "tangential"`.

<figure class="flowchart" markdown>
[![Metals: Fermi–Dirac occupations](../assets/figures/g14.png)](../assets/figures/g14.png)
<figcaption markdown="span"><strong>Fig. G14.</strong> Fixed-$N$ Fermi–Dirac occupations through retarded $\chi^0$, the intraband head, and $\Sigma$.</figcaption>
</figure>

## Fixed-N Fermi–Dirac occupations {: #occ-map }

Because `WFN.h5` omits DFT smearing, **`[gw] smearing` (eV, $k_B T$) is mandatory for metals** and refused on insulators (typically `0.05`–`0.1` eV $\approx 580$–$1160$ K; QE Fermi–Dirac `degauss * 13.605693`). Safeguarded Newton–bisection solves $f_{n\bk} = [1 + e^{(E_{n\bk}-E_F)/(k_B T)}]^{-1}$ at fixed $N_e$, checking `WFN.h5` to $10^{-8}$ in $N_e$ and $10^{-6}$ in $\max|\Delta f|$. Partially occupied states within $\approx 11.5\,k_B T$ of $E_F$ contribute to both $G^<$ and $G^>$. QSGW refreshes $(f, E_F)$ each iteration without mixing $E_F$ ([QSGW](qsgw.md#om-occ)).

## Retarded response and sampling {: #response }

Across gapless transitions, retarded $\chi^0(\mathrm{Im}\,z > 0)$ uses $f_m - f_n = f_m(1 - f_n) - (1 - f_m)f_n$ (Fig. G14), factoring in real time ($t > 0$) into $-iG^>_\bR(t)G^<_{-\bR}(-t) + iG^<_\bR(t)G^>_{-\bR}(-t)$ at $O(N^3)$ cost while canceling occupied–occupied blocks. <span id="resp-plan"></span><span id="resp-origin"></span>Low-frequency sampling clusters quadratically near $\omega = 0$ with a small positive-imaginary origin shift, using $-\partial f/\partial E = f(1 - f)/(k_B T)$ on degenerate static pairs. Converging $N_0$, the Drude tensor, and small-$q$ screening requires much denser $\bk$-grids than insulators.

## Intraband head and wing local fields {: #head }

In metals, $q\to 0$ first gives a $1/\omega^2$ Drude pole while $\omega\to 0$ first gives Thomas–Fermi screening. <span id="head-drude"></span>From star-covariant tetrahedron $\delta(E - E_F)$ weights $\bar{w}_{nm} = \tfrac{1}{2}(w_n + w_m)$, spin degeneracy $C$, and nonlocal velocities (`/dipole`; [velocity operator](velocity-operator.md)),

$$
D_{ab} = \frac{C}{V_{\mathrm{cell}} N_k}\sum_{\bk nm} \phi_{nm}\,\bar{w}_{nm}\,v^{a*}_{nm\bk}\,v^b_{nm\bk},
\qquad
\omega_{\mathrm{pl}}^2(\hat{\bq}) = 8\pi\,\hat{\bq}\cdot D\cdot\hat{\bq}.
$$

With $\Delta_{nm} = E_{n\bk} - E_{m\bk}$, $\delta\mathbf{v} = \mathbf{v}_{mm} - \mathbf{v}_{nn}$, and mini-BZ Coulomb second moment $Q_{ab} = \langle v(\bq)q_a q_b\rangle/\langle v(\bq)\rangle$, the Padé weight $\phi_{nm} = \epsilon_{nm}^2/(\Delta_{nm}^2 + \epsilon_{nm}^2)$, where

$$
\epsilon_{nm}^2 = \mathrm{tr}\,Q\,\big[\delta\mathbf{v}\,\delta\mathbf{v}^{\mathsf T} + 4\,\mathrm{Re}\,\mathbf{v}^*_{nm}\mathbf{v}^{\mathsf T}_{nm}\big],
$$

transfers exact degeneracies ($\phi_{nm} = 1$) and near-degenerate Fermi-surface pairs from interband $S_{ab}$ to $D_{ab}$ while conserving the $S + D$ $f$-sum. <span id="head-tf"></span>Tetrahedron velocity atoms $(W_s, \mathbf{u}_s)$ define an anisotropic Lindhard response $\chi^{\mathrm{intra}}(\bq, z) = \sum_s W_s (\bq\cdot\mathbf{u}_s)/(z - \bq\cdot\mathbf{u}_s)$ bridging Drude ($\bq\cdot D\cdot\bq/z^2$) at $|z|\gg q v_F$ to $-N_0$ at $z\to 0$ ($\kappa^2 = 8\pi N_0$) [1]—evaluated per mini-BZ sample in the 4c direct head, while the bulk scalar head (`coulomb_truncation = "none"`) uses generalized Drude $D\,r(z)/z^2$ dynamically and Thomas–Fermi at $z\to 0$. Under `head_correction = "full"`, the static Fermi-surface intraband polarizability $\chi_{\mathrm{FS}}(\mu,\nu) = -(C/N_k)\sum_{\bk n} w_{\bk n}\,|\psi_{\bk n}(\br_\mu)|^2|\psi_{\bk n}(\br_\nu)|^2$ dresses the static $\Gamma$ body ($W_{\mathrm{st}} = (I - W\chi_{\mathrm{FS}})^{-1}W$) before the wing Schur fold into $S^{\mathrm{eff}}_{ab}$ and $\kappa_{\mathrm{eff}}^2$ ([q → 0 head](q0-head.md#schur)).

## Required frequency model {: #refusals }

Plasmon-pole models (`gn_ppm`, `hl_ppm`) and `cohsex` assume a band gap and a single pole per mode; validation refuses them on metals. Metallic GW and QSGW require `[gw] frequency_dependence = "tangential"` [2].

| `frequency_dependence` | Metals | Notes |
|---|---|---|
| `"tangential"` | <span class="status production">Production</span> | 3D bulk and broken-TRS metals; $G_0W_0$ and QSGW |
| `"cd"` | Benchmark | Pole-free $O(N^4)$ reference (`head_correction = "off"`, `band_extrapolation = false`; [CD](contour-deformation.md)) |
| `"hf"` | Supported | Bare exchange only |
| `"cohsex"`, `"gn_ppm"`, `"hl_ppm"`, `bse_ladder` | Rejected | Insulators only; halted at validation |

## Current scope and open gaps {: #gaps }

Metallic capabilities not yet implemented in LORRAX 1.0:

- **2D metallic slabs:** `coulomb_truncation = "slab"` is refused on scalar/2c heads; requires a 2D $\sqrt{q}$ plasmon and 2D Thomas–Fermi mini-BZ kernel (4c direct WS-polygon head only).
- **Fermi-surface interpolation:** Tetrahedron weights and $\phi_{nm}$ run on the coarse GW $\bk$-grid (`head_dense_file` refused on metals); sharp pockets need Wannier or H-transform interpolation, and coarse grids shift the head plasmon toward cell-effective $D_{\mathcal{C}}$.
- **Collinear spin-polarized metals:** `nspin = 2` is refused at load; use noncollinear SOC (`noncolin = .true.`, `nspinor = 2`).
- **Metallic / doped BSE and ladder screening:** BSE and `screening = "bse_ladder"` refuse fractional occupations; requires Pauli-blocked $(f_n - f_m)$ transitions and a Thomas–Fermi / dynamically screened intraband kernel.
- **Off-grid ISDF refinement:** `--refine coulomb` is refused on metals ($J_x$ assumes a $\bk$-independent occupied projector), falling back to unrefined FFT-grid points at $1.65\times$ larger $N_\mu$.
- **QSGW metallic head checks:** `sc.head_update = "interband_commutator"` is refused (no stencil-free intraband $\partial_\bk\Delta H_{nn}$); `berry` falls back to $U^\dagger\mathbf{v}^{\mathrm{DFT}}U$ if edge link singular values drop below $0.5$, scalar dynamic heads omit the Landau continuum, and QSGW runs no Luttinger-volume or Fermi-surface topology check.

## References

1. J. Lindhard, *K. Dan. Vidensk. Selsk. Mat.-Fys. Medd.* **28**, 8 (1954); S. L. Adler, *Phys. Rev.* **126**, 413 (1962); N. Wiser, *Phys. Rev.* **129**, 62 (1963).
2. H. N. Rojas *et al.*, *Phys. Rev. Lett.* **74**, 1827 (1995); M. Kim *et al.*, *Phys. Rev. B* **101**, 035139 (2020).
