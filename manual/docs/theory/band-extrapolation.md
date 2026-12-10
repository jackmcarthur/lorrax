# Band extrapolation

`gw.band_extrapolation` Extrapolating the correlation self-energy band sum from three cutoffs evaluated in one pass to the complete plane-wave basis.
{: .page-summary }

<div class="section-cards"></div>

<figure class="flowchart" markdown>
[![Band extrapolation of the correlation self-energy](../assets/figures/g16.png)](../assets/figures/g16.png)
<figcaption><strong>Fig. G16.</strong> One $\Sigma^c$ pass keeps three band cutoffs (1); a pooled one-pole shell model is fitted to their diagonals via a 1D $\Omega$ search with closed-form amplitudes (2) and summed to $N^{\mathrm{PW}}$ to produce $\hat\Sigma^c$ (3).</figcaption>
</figure>

## <span class="n">1</span> What is truncated {: #truncation }

`gw.sigma_dispatch` · `gw.gw_config.band_extrapolation_is_consumable`
{: .in-code }

<span id="trunc-sum"></span><span id="trunc-scope"></span><span id="trunc-where"></span>Restricting the intermediate band sum $n'$ inside $G^{\gtrless}$ of $\Sigma^c_\bR(t)=iG^{\gtrless}_\bR(t)W^c_\bR(t)$ defines

$$ \Sigma^c_{mn\bk}(\omega;N) = \langle m\bk|\Sigma^c(\omega)|n\bk\rangle\big|_{n'\le N} \tag{1.1} $$

`[gw] band_extrapolation` (default `true`) extrapolates (1.1) to the full plane-wave dimension $N^{\mathrm{PW}}$ on all dynamic pole-sum routes (`gn_ppm`, `hl_ppm`, scalar/2c `mpa`/`tangential`, and the charge–charge class of 4c `bare_transverse`/`full_tangential`). Static routes (`cohsex`, `hf`) automatically ignore it, while `"cd"` requires `band_extrapolation = false` (leaving it `true` stops with an error). Neither $\Sigma^x$ (occupied only) nor $\chi^0$/$W$ (`number_bands_chi`, fixed by the ISDF fit window) is extrapolated — converge $W$ via `number_bands_chi`.

### <span class="n">1.4</span> Comparison with other tail corrections {: #trunc-compare }

| Correction | Tail model | Frequency dependence | Status |
|---|---|---|---|
| **Spectral shell (LORRAX)** | Pooled one-pole model summed to $N^{\mathrm{PW}}$ | Dynamical, from $\Sigma^c(\omega;N)$ | <span class="status production">Production</span> |
| Static remainder (BerkeleyGW [1]) | $\tfrac12(\Sigma^{\mathrm{COH},\infty}-\Sigma^{\mathrm{COH},N})$ | Static | <span class="status not-in-lorrax">Not in LORRAX</span> |
| Extrapolar / effective energy [2, 3] | Single effective energy + closure | From effective energy | <span class="status not-in-lorrax">Not in LORRAX</span> |
| None (`band_extrapolation = false`) | $\hat\Sigma^c = \Sigma^c(N_3)$ | — | <span class="status supported">Supported</span> |

LORRAX combines two truncated matrices with a real symmetric weight (preserving Hermiticity and $\mathrm{Im}\,\Sigma^c$), whereas BerkeleyGW adds half the static COHSEX closure error (raw unextrapolated columns `sigC_raw`, `eqp0_raw`, `eqp1_raw` are also printed):

$$ \hat\Sigma^c = \Sigma^c(N_3) + \bar r\,\big[\Sigma^c(N_3)-\Sigma^c(N_1)\big],\qquad \Sigma^{\mathrm{CH},\infty} = \Sigma^{\mathrm{CH},N} + \tfrac12\big(\Sigma^{\mathrm{COH},\infty} - \Sigma^{\mathrm{COH},N}\big) \tag{1.2} $$

## <span class="n">2</span> Three cutoffs in one pass {: #brackets }

`gw.mpa.sector_sigma` · `gw.band_extrapolation.plan_band_brackets` · `gw.ppm_sigma.BandCountCube`
{: .in-code }

<span id="br-windows"></span><span id="br-cuts"></span><span id="br-store"></span>Splitting $G^{\gtrless}$ into $(0,N_1]$, $(N_1,N_2]$, $(N_2,N_3]$ ($N_3=$ `number_bands_sigma`, required $N_3\ge 2n_{\mathrm{occ}}$) shares one $W^c$, ISDF basis, and quadrature pass, storing full matrices at $N_1, N_3$ and the diagonal at $N_2$:

$$ \Sigma^c_{mn\bk}(\omega;N_s) = \sum_{s'\le s} \langle m\bk|\Sigma^c(\omega)|n\bk\rangle\big|_{N_{s'-1}<n'\le N_{s'}},\qquad s=1,2,3,\ \ N_0=0 \tag{2.1} $$

$$ N_1 = \mathrm{round}(0.70\,N_3),\qquad N_2 = \mathrm{round}(0.85\,N_3) \tag{2.2} $$

Default `[expert] band_extrapolation_bracket_scheme = "total_fractions"` (or `"conduction_fractions"`, `"conduction_energy_midpoint"`) snaps interior cuts to multiplet-clean boundaries (1 meV).

## <span class="n">3</span> The band-convergence model {: #model }

`gw.band_extrapolation.SHELL_BETA` · `gw.band_extrapolation._pooled_shell_grid` · `gw.band_extrapolation.weyl_ladder_fit`
{: .in-code }

<span id="mod-band"></span><span id="mod-shell"></span><span id="mod-weyl"></span>High bands approach plane waves ($1/E$ pair element, $1/E$ $W^c$, one energy denominator), giving fixed exponent $\beta=3$ (fixing $\beta$ avoids QSGW jitter) and one pooled pole $\Omega$ (shell sums compressed in $\log(E-E^{\mathrm{ref}})$ to ~$10^{-16}$):

$$ \delta\Sigma^c_{mm}(n') = a_m\sum_\bk w_\bk\,\big(E_{n'\bk} - E_m + \Omega\big)^{-\beta},\qquad \beta = 3 \tag{3.1} $$

$$ g_m(N,N') = \sum_{N<n'\le N'}\sum_\bk w_\bk\,\big(E_{n'\bk}-E_m+\Omega\big)^{-3},\qquad \Sigma^c_{mm}(N) \approx \Sigma^c_{mm}(N_1) + a_m\,g_m(N_1,N) \tag{3.2} $$

Above $N^{\mathrm{WFN}}$ up to $N^{\mathrm{PW}}$, energies follow 3D Weyl scaling [4] fitted to the $\bk$-averaged top 90% of DFT bands ($n_0\in\{0,\dots,199\}$):

$$ E_{n'} = E_0 + C\,(n'+n_0)^{2/3},\qquad n' > N^{\mathrm{WFN}} \tag{3.3} $$

## <span class="n">4</span> Searching for Ω {: #fit }

`gw.ppm_pipeline._report_band_extrapolation` · `gw.band_extrapolation.fit_band_extrapolation_spectral`
{: .in-code }

<span id="fit-data"></span><span id="fit-amp"></span><span id="fit-grid"></span>From on-shell $\mathrm{Re}\,\Sigma^c_{mm}(N_s)$ (refitted per QSGW map; $\bq\to 0$ head cancels), each trial $\Omega$ fixes $a_m(\Omega)$ in closed form, and a 2 eV search over $[\Omega^{\mathrm{lo}}, 40\ \mathrm{eV}]$ minimizes the $N_2$ residual pooled over multiplet-closed states (0.1 meV) within ±10 eV of midgap $E_F$ (if none exist, $\hat\Sigma^c=\Sigma^c(N_3)$):

$$ a_m(\Omega) = \frac{\Sigma^c_{mm}(N_3) - \Sigma^c_{mm}(N_1)}{g_m(N_1,N_3)} \tag{4.1} $$

$$ \Omega = \arg\min_{\Omega}\sum_{|E_m-E_F|\le 10\,\mathrm{eV}}\Big|\Sigma^c_{mm}(N_1) + a_m(\Omega)\,g_m(N_1,N_2) - \Sigma^c_{mm}(N_2)\Big|^2 \tag{4.2} $$

$$ \Omega^{\mathrm{lo}} = \max\Big(0,\ \max_m E_m - \min_\bk E_{N_1+1,\bk} + 2\ \mathrm{eV}\Big) \tag{4.3} $$

## <span class="n">5</span> The extrapolated self-energy {: #extrap }

`gw.band_extrapolation.plane_wave_band_count` · `gw.ppm_pipeline.extrapolate_sigma_body`
{: .in-code }

<span id="ex-ratio"></span><span id="ex-combine"></span><span id="ex-limits"></span>Amplitudes cancel in the tail ratio ($N_3\ge N^{\mathrm{PW}}$ stops with an error), and each matrix element applies $\bar r=\tfrac12(r_m+r_n)$ before diagonalization:

$$ r_m = \frac{g_m(N_3,N^{\mathrm{PW}})}{g_m(N_1,N_3)},\qquad N^{\mathrm{PW}} = n_{\mathrm{spinor}}\min_\bk N_\bG(\bk) \tag{5.1} $$

$$ \hat\Sigma^c_{mn\bk}(\omega) = \Sigma^c_{mn\bk}(\omega;N_3) + \bar r\,\big[\Sigma^c_{mn\bk}(\omega;N_3) - \Sigma^c_{mn\bk}(\omega;N_1)\big],\qquad \bar r = \tfrac12(r_m+r_n) \tag{5.2} $$

Not extrapolated: $W$'s truncation (`number_bands_chi`) and invalid-pole static terms under `ppm_invalid_mode = "static_limit"`.

### <span class="n">5.4</span> Measured accuracy {: #ex-measured }

Si 4×4×4 (scalar, 25 Ry, one-shot tangential $W$, $W$ complete vs. 536-band basis, 71 states within ±10 eV of midgap, std / max / gap):

| $N$ | No extrapolation | Extrapolated |
|---|---|---|
| 78 / 64–142 | 29.2 / 68 / −90 meV | 9.0 / 27 / −2.6 meV (64–142: std ≤ 12.6, \|gap\| ≤ 10.7 meV) |

With $W$ also truncated at $N$, extrapolation opens the Si gap by 13–23 meV, leaving $W$'s band convergence as the main error ([GW driver](../drivers/gw/index.md#accuracy)). On 4c Fe (`full_tangential`, 36 bands), CC-class extrapolation shifts `eqp0` by 342 meV median (within 0.08 meV of all-class extrapolation).

## <span class="n">6</span> Keys and outputs {: #keys }

<span id="keys-list"></span><span id="keys-out"></span>Control via `[gw] band_extrapolation`, `number_bands` / `number_bands_sigma` / `number_bands_chi`, and `[expert]` overrides (`band_extrapolation_bracket_scheme`, `band_extrapolation_estimator = "spectral_shell"`, `ppm_invalid_mode`, `sigma_omega_grid_debug`; [GW keywords](../drivers/gw/keywords.md#band_extrapolation)). Outputs: `sigma_mnk.h5` (`sigma_c_extrap_{inf,last,sigma}_kn_ev`, `pooled_omega_ev`, Weyl attributes), one-shot `sigma_diag.dat` (`*_raw` columns), and `gwjax.out`.

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $\Sigma^c(\omega;N)$, $\hat\Sigma^c$; $N_1, N_2, N_3, N^{\mathrm{PW}}$ | truncated/extrapolated $\Sigma^c$; band cutoffs and plane-wave dimension |
| $\Omega, a_m, \beta=3, g_m$; $E_0, C, n_0$; $r_m, \bar r$ | shell model parameters; Weyl ladder; tail ratio and pair average |

## References {: #refs }

1. J. Deslippe *et al.*, Phys. Rev. B 87, 165124 (2013).
2. F. Bruneval and X. Gonze, Phys. Rev. B 78, 085125 (2008).
3. J. A. Berger, L. Reining and F. Sottile, Phys. Rev. B 82, 041103(R) (2010).
4. H. Weyl, Math. Ann. 71, 441 (1912).
