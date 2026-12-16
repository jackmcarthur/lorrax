# Metals

`[gw] smearing` Fixed-$N$ Fermi–Dirac occupations, intraband Drude screening, and full-frequency metallic GW in LORRAX.
{: .page-summary }

LORRAX detects metals automatically whenever any `WFN.h5` occupation deviates from an integer by $>10^{-6}$, applying one fixed-$N$ Fermi–Dirac state across $\chi^0$, the intraband $\bq \to 0$ head and wings, and $\Sigma$ under `[gw] frequency_dependence = "tangential"`.

<figure class="flowchart" markdown>
[![Metals: Fermi–Dirac occupations](../assets/figures/g14.png)](../assets/figures/g14.png)
<figcaption markdown="span"><strong>Fig. G14.</strong> Fixed-$N$ Fermi–Dirac occupations propagating through retarded $\chi^0$, the Lindhard intraband head, and $\Sigma$.</figcaption>
</figure>

## Mandatory smearing and fixed-N occupations {: #occ-map }

Because `WFN.h5` omits DFT smearing, **`[gw] smearing` (eV) is mandatory for metals in `lorrax.in`**—LORRAX refuses to guess silently, and rejects `smearing` on insulators. Typical values are `0.05`–`0.1` eV ($\approx 580$–$1160$ K; QE Fermi–Dirac `smearing = degauss * 13.605693`). Bisection solves $f_{n\bk} = [1 + e^{(E_{n\bk}-E_F)/(k_B T)}]^{-1}$ at fixed $N_e$, checking `WFN.h5` to $10^{-8}$ in $N_e$ and $10^{-6}$ in $\max|\Delta f|$. Bands within $\approx 11.5\,k_B T$ of $E_F$ enter both supports. QSGW refreshes $(f, E_F)$ each iteration without mixing $E_F$ ([QSGW](qsgw.md#om-occ)); never pair `smearing` with `[expert] occ_broadening`.

## Retarded response and dense k-grids {: #response }

Across gapless transitions, LORRAX evaluates retarded $\chi^0(\mathrm{Im}\,z > 0)$ via $f_m - f_n = f_m(1 - f_n) - (1 - f_m)f_n$ (Fig. G14). In real time ($t > 0$), this factors into $-iG^>_\bR(t)G^<_{-\bR}(-t) + iG^<_\bR(t)G^>_{-\bR}(-t)$, retaining $O(N^3)$ scaling while canceling occupied–occupied blocks so Fermi-shell products stay $\le 1/4$. <span id="resp-plan"></span><span id="resp-origin"></span>The metallic head concentrates low-frequency samples quadratically and offsets the origin to $z_0 = i\varpi_0$ ($\varpi_0 = 2\times 10^{-5}$ Ry), using $-\partial f/\partial E = f(1 - f)/(k_B T)$ for degenerate static pairs.

Metals require much denser $\bk$-grids than insulators to converge the Fermi-level DOS $N_0$, the Drude tensor, and small-$q$ screening, with `smearing` wide enough for smooth occupations without blurring narrow $d$ bands.

## Intraband Drude head and wing local fields {: #head }

In metals, $\omega \to 0$ first gives Thomas–Fermi screening while $q \to 0$ first gives a $1/\omega^2$ Drude pole; LORRAX resolves both ab initio without fitted plasma frequencies. <span id="head-drude"></span>From tetrahedron $\delta(E - E_F)$ weights $\bar{w}_{nm}$, spin factor $C$, and nonlocal velocities (`onebody.h5` `/dipole`; [velocity operator](velocity-operator.md)), the Drude tensor and directional plasma frequency are

$$
D_{ab} = \frac{C}{V_{\mathrm{cell}} N_k}\sum_{\bk nm} \phi_{nm}\,\bar{w}_{nm}\,v^{a*}_{nm\bk}\,v^b_{nm\bk},
\qquad
\omega_{\mathrm{pl}}^2(\hat{\bq}) = 8\pi\,\hat{\bq}\cdot D\cdot\hat{\bq}.
$$

A Padé weight $\phi_{nm} = \epsilon^2_{nm}/(\Delta^2_{nm} + \epsilon^2_{nm})$ separates intraband pairs ($\phi_{nm} = 1$ on degeneracies) from interband $S_{ab}$ while preserving the $S + D$ $f$-sum. <span id="head-tf"></span>Inside the mini-BZ average, anisotropic Lindhard $\chi^{\mathrm{intra}}(\bq, z)$ bridges Drude ($|z| \gg q v_F$) to $-N_0$ at $z \to 0$, recovering Thomas–Fermi $\kappa^2 = 8\pi N_0$ [1]. Under `head_correction = "full"` on 3D bulk (`coulomb_truncation = "none"`), static $\chi_{FS}$ dresses the $\Gamma$ body before the wing Schur fold into $S^{\mathrm{eff}}_{ab}$ ([q → 0 head](q0-head.md#schur)).

## Why tangential full-frequency screening is required {: #refusals }

Plasmon-pole models (`gn_ppm`, `hl_ppm`) and `cohsex` assume a band gap and a single pole per mode, breaking down once gapless intraband continua and Drude screening enter. Metallic GW and QSGW therefore require `[gw] frequency_dependence = "tangential"` [2], pairing shared real poles with occupation-weighted $\Sigma^c$ branches broadened by `[gw] broadening` across `[gw] sigma_omega_range` (Fig. G14).

| `frequency_dependence` | Metals | Notes |
|---|---|---|
| `"tangential"` | <span class="status production">Production</span> | Bulk and broken-TRS metals; QSGW |
| `"hf"` / `"cd"` | Supported | Bare exchange; pole-free CD (`head_correction = "off"`) |
| `"cohsex"`, `"gn_ppm"`, `"hl_ppm"`, `bse_ladder` | Rejected | Insulators only; halt at validation |

Startup checks also enforce `coulomb_truncation = "none"` for the scalar metallic head (2D metallic slabs are unsupported) and verify velocity provenance.

## References

1. J. Lindhard, *K. Dan. Vidensk. Selsk. Mat.-Fys. Medd.* **28**, 8 (1954); S. L. Adler, *Phys. Rev.* **126**, 413 (1962); N. Wiser, *Phys. Rev.* **129**, 62 (1963).
2. H. N. Rojas *et al.*, *Phys. Rev. Lett.* **74**, 1827 (1995); M. Kim *et al.*, *Phys. Rev. B* **101**, 035139 (2020).
