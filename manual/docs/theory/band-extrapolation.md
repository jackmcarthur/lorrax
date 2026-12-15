# Band extrapolation

`[gw] band_extrapolation` Extrapolating the correlation self-energy's empty-band sum from three cutoffs evaluated in one pass to the complete plane-wave basis.
{: .page-summary }

The sum over empty bands inside the Green's function of $\Sigma^c$ converges notoriously slowly with band count, often requiring hundreds or thousands of virtual states to reach meV accuracy. By default (`[gw] band_extrapolation = true`), LORRAX splits the intermediate band sum into three cutoffs evaluated during a single $\Sigma^c$ sweep, fits a pooled physical tail model to their diagonals, and sums the omitted states all the way to the complete plane-wave basis dimension $N^{\mathrm{PW}}$.

<figure class="flowchart" markdown>
[![Band extrapolation of the correlation self-energy](../assets/figures/g16.png)](../assets/figures/g16.png)
<figcaption><strong>Fig. G16.</strong> One $\Sigma^c$ pass keeps three truncated band sums (stage 1); a pooled one-pole spectral-shell model is fitted to their diagonals by a 1D search in $\Omega$ with closed-form amplitudes (stage 2) and summed to $N^{\mathrm{PW}}$ to form $\hat{\Sigma}^c$ (stage 3).</figcaption>
</figure>

## What is extrapolated and how it compares {: #trunc-scope }

In space and time, $\Sigma^c_\bR(t) = i\,G^{\gtrless}_\bR(t)\,W^c_\bR(t)$ depends on an intermediate band index $n'$ running inside $G^{\gtrless}$. Truncating that sum at $n' \le N$ defines

$$
\Sigma^c_{mn\bk}(\omega; N) = \langle m\bk|\Sigma^c(\omega)|n\bk\rangle\big|_{n' \le N}.
$$

LORRAX extrapolates this band sum to $N^{\mathrm{PW}}$ on every dynamic pole-sum route: `gn_ppm`, `hl_ppm`, scalar and two-component `mpa` and `tangential`, and the charge–charge sector of four-component `bare_transverse` and `full_tangential`. Static treatments—`cohsex` and `hf`—ignore band extrapolation automatically because a static Coulomb hole does not converge monotonically with empty bands, while contour deformation (`"cd"`) requires setting `band_extrapolation = false`.

Neither bare exchange $\Sigma^x$ (which sums only occupied bands) nor the polarizability $\chi^0$ and screened interaction $W$ is extrapolated. Because the ISDF basis is fitted over the pair densities inside `number_bands_chi`, extrapolating $\chi^0$ would place screening onto pairs the basis never represented. With `band_extrapolation` enabled, the remaining band-count dependence belongs to $W$, so `number_bands` should be chosen to converge $\chi^0$.

<span id="trunc-compare"></span>Compared with published tail corrections, LORRAX constructs a fully dynamical tail directly from the evaluated $\Sigma^c(\omega; N)$ rather than a static closure approximation:

| Correction | How omitted bands are modeled | Frequency dependence | Status |
|---|---|---|---|
| **Pooled spectral shell (LORRAX)** | One-pole shell model summed to $N^{\mathrm{PW}}$ | Dynamical, from $\Sigma^c(\omega; N)$ | <span class="status production">Production</span> |
| Modified static remainder (BerkeleyGW [1]) | Half the static COHSEX closure error | Static | <span class="status not-in-lorrax">Not in LORRAX</span> |
| Extrapolar / effective energy [2, 3] | Single effective energy with completeness closure | From the effective energy | <span class="status not-in-lorrax">Not in LORRAX</span> |
| None (`band_extrapolation = false`) | No tail correction ($\hat{\Sigma}^c = \Sigma^c(N_3)$) | — | <span class="status supported">Supported</span> |

Because LORRAX forms $\hat{\Sigma}^c$ as a real symmetric combination of two truncated matrices, it preserves Hermiticity and retains the full dynamical imaginary part of $\Sigma^c$, in contrast to BerkeleyGW's static closure remainder:

$$
\hat{\Sigma}^c = \Sigma^c(N_3) + \bar{r}\,\big[\Sigma^c(N_3) - \Sigma^c(N_1)\big],
\qquad
\Sigma^{\mathrm{CH},\infty} = \Sigma^{\mathrm{CH},N} + \tfrac{1}{2}\big(\Sigma^{\mathrm{COH},\infty} - \Sigma^{\mathrm{COH},N}\big).
$$

For direct diagnostics, one-shot runs also write the raw unextrapolated values alongside the extrapolated ones (`sigC_raw`, `eqp0_raw`, and `eqp1_raw`).

## Three cutoffs in one pass {: #brackets }

To measure how $\Sigma^c$ converges without repeating the calculation, LORRAX splits the intermediate band sum of $G^{\gtrless}$ into three consecutive slices—$(0, N_1]$, $(N_1, N_2]$, and $(N_2, N_3]$, where $N_3 =$ `number_bands_sigma` must be at least $2 n_{\mathrm{occ}}$—and contracts all three against the same $W^c_\bR(t)$ during one pass:

$$
\Sigma^c_{mn\bk}(\omega; N_s) = \sum_{s' \le s} \langle m\bk|\Sigma^c(\omega)|n\bk\rangle\big|_{N_{s'-1} < n' \le N_{s'}},
\qquad s = 1, 2, 3, \quad N_0 = 0.
$$

The three cutoffs share the ISDF basis, $W^c$, and the complex-time quadrature, so $\Sigma^c(N_3)$ matches an unsplit run to numerical round-off. Because only the diagonal at $N_2$ enters the tail fit, the sweep stores full matrices at $N_1$ and $N_3$ and only the band diagonal at $N_2$.

By default (`[expert] band_extrapolation_bracket_scheme = "total_fractions"`), the interior cutoffs are placed at 70% and 85% of the band sum:

$$
N_1 = \mathrm{round}(0.70\,N_3), \qquad N_2 = \mathrm{round}(0.85\,N_3).
$$

Alternative `[expert]` schemes place the cuts by fractions of empty bands via `"conduction_fractions"`, or at the energy midpoint between $N_1$ and $N_3$ via `"conduction_energy_midpoint"`. In every scheme, interior cuts snap to the nearest boundary that does not split a degenerate multiplet within 1 meV.

## The pooled spectral-shell model and Ω search {: #model }

A high band is close to a plane wave of energy $E$. Its pair matrix element and $W^c$ each fall as $1/E$, and the empty-branch denominator of $\Sigma^c$ at $\omega = E_m$ is $(E_m - E_{n'\bk} - \Omega)^{-1}$, where $\Omega$ is the effective pole energy of $W^c$ seen by high-energy transitions. Together these give a fixed exponent $\beta = 3$ and a state-independent pole energy $\Omega$, with the target state entering only through its energy $E_m$:

$$
\delta\Sigma^c_{mm}(n') = a_m \sum_\bk w_\bk\,\big(E_{n'\bk} - E_m + \Omega\big)^{-3},
\qquad
g_m(N, N') = \sum_{N < n' \le N'} \sum_\bk w_\bk\,\big(E_{n'\bk} - E_m + \Omega\big)^{-3}.
$$

Summing over a shell of bands models the cutoff dependence as $\Sigma^c_{mm}(N) \approx \Sigma^c_{mm}(N_1) + a_m\,g_m(N_1, N)$. Fixing $\beta = 3$ is essential: leaving the exponent free absorbs part of $W$'s own band truncation—drifting to 4.25–5.25 when $W$ is truncated at the same $N$—and toggles between grid points across QSGW iterations, stalling the self-consistency loop.

Evaluating $g_m(N_3, N^{\mathrm{PW}})$ requires band energies far above the $N^{\mathrm{WFN}}$ bands stored in `WFN.h5`. Past $N^{\mathrm{WFN}}$, the ladder follows Weyl's law for the eigenvalues of the Laplacian (number of levels $\propto E^{3/2}$ in three dimensions), the free-electron limit of high bands [4]:

$$
E_{n'} = E_0 + C\,(n' + n_0)^{2/3}, \qquad n' > N^{\mathrm{WFN}}.
$$

Here $E_0$ and $C$ are fitted by linear least squares—scanning integer offsets $n_0 \in \{0, \dots, 199\}$—to the $\bk$-averaged mean-field energies of the top 90% of DFT bands.

From the on-shell diagonals $\mathrm{Re}\,\Sigma^c_{mm}(N_s)$—where the cutoff-independent $\bq\to 0$ head cancels from every difference—each trial $\Omega$ determines the per-state amplitudes $a_m(\Omega)$ in closed form so that the increment from $N_1$ to $N_3$ is exact; during QSGW, the fit is repeated fresh at every iteration:

$$
a_m(\Omega) = \frac{\Sigma^c_{mm}(N_3) - \Sigma^c_{mm}(N_1)}{g_m(N_1, N_3)}.
$$

A simple 1D grid search over $[\Omega^{\mathrm{lo}}, 40\ \mathrm{eV}]$ in 2 eV steps then picks the single $\Omega$ that best predicts the middle cutoff $N_2$, pooled over all multiplet-closed states (within 0.1 meV) lying within ±10 eV of midgap $E_F$:

$$
\Omega = \arg\min_{\Omega} \sum_{|E_m - E_F| \le 10\,\mathrm{eV}} \Big|\Sigma^c_{mm}(N_1) + a_m(\Omega)\,g_m(N_1, N_2) - \Sigma^c_{mm}(N_2)\Big|^2,
\qquad
\Omega^{\mathrm{lo}} = \max\!\left(0,\ \max_m E_m - \min_\bk E_{N_1+1,\bk} + 2\ \mathrm{eV}\right).
$$

The lower bound $\Omega^{\mathrm{lo}}$ keeps the model pole safely outside the band sum so the fit varies smoothly with energy. If no requested state lies within 10 eV of $E_F$, LORRAX skips extrapolation and keeps $\hat{\Sigma}^c = \Sigma^c(N_3)$.

## Tail ratio, accuracy, and controls {: #ex-measured }

Once $\Omega$ is chosen, the per-state amplitudes cancel completely in the dimensionless tail ratio $r_m$ up to the plane-wave dimension $N^{\mathrm{PW}} = n_{\mathrm{spinor}}\min_\bk N_\bG(\bk)$, with $N_3 \ge N^{\mathrm{PW}}$ rejected at validation:

$$
r_m = \frac{g_m(N_3, N^{\mathrm{PW}})}{g_m(N_1, N_3)},
\qquad
\hat{\Sigma}^c_{mn\bk}(\omega) = \Sigma^c_{mn\bk}(\omega; N_3) + \bar{r}\,\big[\Sigma^c_{mn\bk}(\omega; N_3) - \Sigma^c_{mn\bk}(\omega; N_1)\big],
\qquad
\bar{r} = \tfrac{1}{2}(r_m + r_n).
$$

Because $\bar{r}$ is symmetric in $(m, n)$, the extrapolated matrix remains Hermitian before quasiparticle diagonalization. Two terms are intentionally not extrapolated: the finite band truncation of $W$ (`number_bands_chi`) and any static invalid-pole correction added under `ppm_invalid_mode = "static_limit"`.

To isolate the accuracy of the tail model, the table below compares one-shot tangential $G_0W_0$ on silicon (4×4×4 $\bk$, 25 Ry cutoff, complete 536-band $W$, 71 multiplet-closed states within ±10 eV of midgap) against the complete 536-band basis, reporting standard deviation, maximum error, and band-gap error:

| Cutoff $N$ | No extrapolation (std / max / gap) | Extrapolated (std / max / gap) |
|---|---|---|
| $78$ | 29.2 / 68 / −90 meV | 9.0 / 27 / −2.6 meV |
| $64\text{–}142$ | — | std $\le$ 12.6 meV, \|gap\| $\le$ 10.7 meV |

In production runs where $W$ is also truncated at $N$, extrapolation opens the silicon band gap by 13–23 meV, leaving $W$'s band count as the dominant remaining error ([GW driver](../drivers/gw/index.md#accuracy)). On four-component ferromagnetic Fe (`full_tangential`, 36 bands), extrapolating the charge–charge sector shifts `eqp0` within $E_F \pm 10$ eV by a median of 342 meV, agreeing within 0.08 meV with extrapolating every sector.

Band extrapolation is controlled through `[gw] band_extrapolation` together with `number_bands`, `number_bands_sigma`, and `number_bands_chi`. Low-level options—`band_extrapolation_bracket_scheme`, `band_extrapolation_estimator = "spectral_shell"`, `ppm_invalid_mode`, and `sigma_omega_grid_debug`—belong under `[expert]` ([GW keywords](../drivers/gw/keywords.md#band_extrapolation)). Fitted parameters and extrapolated diagonals are stored in `sigma_mnk.h5`, raw comparison columns appear in one-shot `sigma_diag.dat`, and a summary of the cutoffs, Weyl fit, and $\Omega$ is logged in `gwjax.out`.

## References

1. J. Deslippe, G. Samsonidze, M. Jain, M. L. Cohen, and S. G. Louie, *Phys. Rev. B* **87**, 165124 (2013).
2. F. Bruneval and X. Gonze, *Phys. Rev. B* **78**, 085125 (2008).
3. J. A. Berger, L. Reining, and F. Sottile, *Phys. Rev. B* **82**, 041103(R) (2010).
4. H. Weyl, *Math. Ann.* **71**, 441 (1912).
