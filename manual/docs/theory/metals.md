# Metals

`gw.efermi` Fixed-$N$ Fermi–Dirac occupations in $\chi^0$, the intraband $\bq\to 0$ head, and $\Sigma$, plus supported routes on metallic systems.
{: .page-summary }

<div class="section-cards"></div>

<figure class="flowchart" markdown>
[![Metals: Fermi–Dirac occupations](../assets/figures/g14.png)](../assets/figures/g14.png)
<figcaption><strong>Fig. G14.</strong> Fixed-$N$ Fermi–Dirac occupations $f_{n\bk}$ weight $G^>$ ($1-f$) and $G^<$ ($f$) in retarded $\chi^0$, enter the intraband head average, and weight both branches of $\Sigma$.</figcaption>
</figure>

## <span class="n">1</span> Occupations {: #occupations }

`gw.gw_config.infer_material_class` · `gw.efermi.solve_smearing_occupations` · `gw.efermi.band_in_occupation_window`
{: .in-code }

<span id="occ-class"></span><span id="occ-fd"></span><span id="occ-support"></span><span id="occ-map"></span><span id="occ-insulator"></span>Any `WFN.h5` occupation farther than $10^{-6}$ from an integer classifies the system as a metal. Metals always use Fermi–Dirac occupations with $k_BT=$ `[gw] smearing` (**in eV**, converted internally to `occ_smearing_width_ry` $=k_BT/\text{Ry}$; required on metals and rejected on insulators), solving $E_F$ at fixed $N_e$:

$$ f_{n\bk}=\frac{1}{1+e^{(E_{n\bk}-E_F)/k_BT}},\qquad \frac{2}{n_{\mathrm{spin}}n_{\mathrm{spinor}}}\sum_{\bk}w_\bk\sum_n f_{n\bk}=N_e \tag{1.1} $$

Match Quantum ESPRESSO `smearing = 'fd'` by converting `degauss` from Ry to eV (`smearing = degauss * 13.605693`); startup checks match `WFN.h5` ($N_e$ to $10^{-8}$, $\max|\Delta f|\le 10^{-6}$). A band enters the occupied/empty branches when $|f|\ge 10^{-5}$ / $|1-f|\ge 10^{-5}$:

$$ \lvert E_{n\bk}-E_F\rvert\le\ln(10^5-1)\,k_BT\approx 11.5\,k_BT \tag{1.2} $$

In QSGW, each map solves $(f,E_F)$ freshly from its own Hamiltonian ($E_F$ is never mixed; [QSGW §2](qsgw.md#om-occ)). Insulator-only `[expert] occ_broadening` (Methfessel–Paxton) cannot be paired with `[gw] smearing`.

## <span class="n">2</span> Response with fractional occupations {: #response }

`gw.w_isdf.compute_chi0_contour_fractional`
{: .in-code }

<span id="resp-chi"></span>Splitting $f_m-f_n=f_m(1-f_n)-(1-f_m)f_n$ ($m$ at $\bk-\bq$, $n$ at $\bk$) keeps occupied–occupied and empty–empty weights identically zero and turns retarded $\chi^0$ ($t>0$) into two single-band GEMM products per node ($-iG^>_\bR(t)G^<_{-\bR}(-t)+iG^<_\bR(t)G^>_{-\bR}(-t)$):

$$ \chi^0_\bq(\br_\mu,\br_\nu;z)=\frac{1}{N_k}\sum_{\bk mn}\frac{f_{m}(1-f_{n})-(1-f_{m})f_{n}}{E_{m}-E_{n}+z}\,\rho_{mn}(\br_\mu)\,\rho^*_{mn}(\br_\nu),\qquad \mathrm{Im}\,z>0 \tag{2.1} $$

### <span class="n">2.3</span> Frequency plan, origin and static rows {: #resp-origin }

`gw.mpa.sampling` · `gw.w_isdf.compute_chi0_direct_fractional`
{: .in-code }

<span id="resp-plan"></span>On the scalar head's double-parallel plan ([q → 0 head §3.1](q0-head.md#poles-samples), grading $\alpha=2$), the first near-line sample shifts off zero (`[expert] mpa_metal_origin_shift_ry`) and is evaluated directly by an ordered pair scan:

$$ z_0=i\varpi_0,\qquad \varpi_0=2\times 10^{-5}\ \mathrm{Ry} \tag{2.2} $$

At static $z=0$, degenerate pairs use the exact derivative limit replacing the $\bq=0$ diagonal block with $\chi_{FS}$ (§3.3):

$$ \lim_{E'\to E}\frac{f(E)-f(E')}{E'-E}=-\frac{\partial f}{\partial E}=\frac{f(1-f)}{k_BT} \tag{2.3} $$

## <span class="n">3</span> The intraband term and the metallic head {: #head }

### <span class="n">3.1</span> Drude tensor and intraband/interband split {: #head-drude }

`gw.qsgw_head.head_drude_tensor_sharded` · `gw.fermi_surface.intraband_pair_fraction`
{: .in-code }

<span id="head-split"></span>With tetrahedron $\delta(E-E_F)$ weights $\bar w_{nm}=(w_n+w_m)/2$, $C=2/(n_{\mathrm{spin}}n_{\mathrm{spinor}})$, and nonlocal velocities ([Velocity operator](velocity-operator.md)), the multiplet-invariant Drude tensor and smooth intraband/interband split (using cell second moment $Q_{ab}$; $\phi=1$ for $|\Delta|<10^{-6}$ Ry, keeping $S+D$ $f$-sum invariant) are

$$ D_{ab}=\frac{C}{V_{\mathrm{cell}}N_k}\sum_\bk\sum_{nm}\phi_{nm}\,\bar w_{nm}\,v^{a*}_{nm\bk}\,v^b_{nm\bk},\qquad \omega_{\mathrm{pl}}^2(\hat\bq)=8\pi\,\hat\bq\cdot D\cdot\hat\bq \tag{3.1} $$

$$ \phi_{nm}=\frac{\epsilon^2_{nm}}{\Delta^2_{nm}+\epsilon^2_{nm}},\qquad \epsilon^2_{nm}=\mathrm{tr}\,Q\,\big[\delta v\,\delta v^{\mathsf T}+4\,\mathrm{Re}\,v^*_{nm}v^{\mathsf T}_{nm}\big],\qquad \delta v=v_{mm}-v_{nn} \tag{3.2} $$

### <span class="n">3.3</span> Cell average and Thomas–Fermi limit {: #head-tf }

`gw.fermi_surface.FermiSurfaceIntraband`
{: .in-code }

<span id="head-routes"></span>Inside the mini-BZ cell average, the anisotropic Lindhard function $\chi^{\mathrm{intra}}(\bq,z)$ smoothly bridges Drude ($|z|\gg qu$) to static Thomas–Fermi ($z\to 0$, $\chi^{\mathrm{intra}}\to -N_0$):

$$ \bar W^c_{00}(z)=\Big\langle\frac{v(\bq)}{1-v(\bq)\,\big[\bq\cdot S(z)\cdot\bq+\chi^{\mathrm{intra}}(\bq,z)\big]}\Big\rangle_{\mathrm{mBZ}}-\bar v_{00} \tag{3.3} $$

$$ \bar W_{00}(0)=\Big\langle\frac{8\pi}{\bq\cdot\epsilon_\infty\cdot\bq+\kappa^2}\Big\rangle_{\mathrm{mBZ}},\qquad \epsilon_\infty=1-8\pi S(0),\qquad \kappa^2=8\pi N_0 \tag{3.4} $$

Under `head_correction = "full"`, dressing the $\Gamma$ body with $\chi_{FS}=-C\sum_{n\bk}w_{n\bk}u_{n\bk}u_{n\bk}^{\mathsf T}$ ($u=\sum_\sigma|\psi|^2$) via $W_{\mathrm{st}}=(1-W_\Gamma\chi_{FS})^{-1}W_\Gamma$ gives $0<\kappa^2_{\mathrm{eff}}\le\kappa^2$. This folded head runs on all bulk (`coulomb_truncation = "none"`; 2D slabs unsupported) tangential metals — including broken-TRS metals using static Thomas–Fermi at $z=0$. Per-map QSGW heads (`sc.head_update = "berry"` / `"dft_velocity"`) require `frequency_dependence = "tangential"`.

## <span class="n">4</span> Screening and Σ on a metal {: #sigma }

`gw.mpa.sigma._branches` · `gw.head_correction.compute_complex_pole_head_sigma_diag`
{: .in-code }

<span id="sigma-w"></span><span id="sigma-branches"></span><span id="sigma-head"></span>Production metal runs use `frequency_dependence = "tangential"` ([Tangential W §6.3](tangential-w.md#bank-accuracy)), weighting $\Sigma^c$ branches by $1-f_m$ and $f_m$ and adding the occupation-weighted scalar head (on-shell reducing to static Thomas–Fermi (3.4); exchange checks $N_e$ to $10^{-8}$ and verifies matching head occupations):

$$ \Sigma^c_{n\bk}(\omega)=\sum_{\bq mj}\lvert\langle n\bk|b_{j\bq}|m\,\bk-\bq\rangle\rvert^2\Big[\frac{1-f_m}{\omega-E_m-\Omega_{j\bq}+i\eta}+\frac{f_m}{\omega-E_m+\Omega_{j\bq}-i\eta}\Big] \tag{4.1} $$

$$ \Sigma^{c,\mathrm{head}}_{n\bk}(E_{n\bk})=\frac{\tfrac12-f_{n\bk}}{V_{\mathrm{cell}}N_k}\,\bar W^c_{00}(z\to 0) \tag{4.2} $$

## <span class="n">5</span> Supported routes and limits {: #refusals }

<span id="ref-treatments"></span><span id="ref-deck"></span>

| Setting | Status on metals | Notes |
|---|---|---|
| `frequency_dependence = "tangential"` | <span class="status production">Production</span> | Insulators, metals, and broken-TRS metals |
| `frequency_dependence = "hf"` / `"cd"` | Supported | Exchange only; pole-free CD (`head_correction = "off"`) |
| `frequency_dependence = "mpa"` | TRS metals only | Broken-TRS metals stop with an error |
| `"cohsex"`, `"gn_ppm"`, `"hl_ppm"`, `"bse_ladder"`, `"w_rpa_resolvent"`, `interband_commutator` | Unsupported | Require a gapped insulator (stop during validation) |

Deck checks: `[gw] smearing > 0` (eV, not paired with `occ_broadening > 0`), `[system] coulomb_truncation = "none"` for the metallic head, `tangential` for per-map QSGW heads, and `dipole.h5` matching operator, WFN, and band window ([q → 0 head §1.4](q0-head.md#sources)).

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $f_{n\bk}, E_F, k_BT$; $C, \rho_{mn}$ | Fermi–Dirac occupation, Fermi level, `[gw] smearing`; $2/(n_{\mathrm{spin}}n_{\mathrm{spinor}})$, pair density |
| $z_0=i\varpi_0$; $D_{ab}, \phi_{nm}, Q_{ab}$ | shifted head origin; Drude tensor, intraband split, cell second moment |
| $\chi^{\mathrm{intra}}, N_0, \kappa^2, \epsilon_\infty$ | Lindhard intraband response, $E_F$ DOS, Thomas–Fermi $8\pi N_0$, $1-8\pi S(0)$ |

## References {: #refs }

1. J. Lindhard, K. Dan. Vidensk. Selsk. Mat.-Fys. Medd. 28, 8 (1954); S. L. Adler, Phys. Rev. 126, 413 (1962); N. Wiser, Phys. Rev. 129, 62 (1963).
2. H. N. Rojas, R. W. Godby and R. J. Needs, Phys. Rev. Lett. 74, 1827 (1995); M. Kim, G. J. Martyna and S. Ismail-Beigi, Phys. Rev. B 101, 035139 (2020); D. A. Leon *et al.*, Phys. Rev. B 107, 155130 (2023).
