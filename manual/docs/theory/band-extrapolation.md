# Band extrapolation

`[gw] band_extrapolation` Single-pass dynamical extrapolation of $\Sigma^c$'s empty-band sum from three multiplet-clean cutoffs to the complete plane-wave basis.
{: .page-summary }

The virtual-state sum inside $G$ of $\Sigma^c$ converges sluggishly, often requiring thousands of empty bands for meV accuracy. Enabled by default (`[gw] band_extrapolation = true`), LORRAX evaluates three cutoffs in one $\Sigma^c$ pass, fits a pooled physical tail, and sums omitted states to the complete plane-wave basis $N^{\mathrm{PW}}=n_{\mathrm{spinor}}\min_\bk N_\bG(\bk)$.

<figure class="flowchart" markdown>
[![Band extrapolation of the correlation self-energy](../assets/figures/g16.png)](../assets/figures/g16.png)
<figcaption markdown="span"><strong>Fig. G16.</strong> One $\Sigma^c$ pass accumulates three cutoffs (1); a pooled one-pole spectral-shell model is fitted via a 1D $\Omega$ search (2) and summed to $N^{\mathrm{PW}}$ to form $\hat\Sigma^c$ (3).</figcaption>
</figure>

## Scope, BerkeleyGW comparison, and when to disable {: #trunc-scope }

<span id="trunc-compare"></span>LORRAX extrapolates the intermediate sum $n'\le N$ in $\Sigma^c_\bR(t)=i\,G^{\gtrless}_\bR(t)\,W^c_\bR(t)$ on every dynamic pole-sum route (`tangential`, `gn_ppm`, `hl_ppm`, and the 4c charge–charge sector). Bare exchange $\Sigma^x$, $\chi^0$, and $W$ are never extrapolated, so converge screening through `number_bands` (`number_bands_chi`). Static `cohsex` and `hf` skip extrapolation automatically—a static Coulomb hole anti-converges under empty-band fits—while `"cd"` requires `band_extrapolation = false`.

Whereas BerkeleyGW's modified static remainder (`eqp_corrections` / static remainder [1], or extrapolar closure [2]) adds half the static COHSEX closure error, $\Sigma^{\mathrm{CH},\infty}=\Sigma^{\mathrm{CH},N}+\tfrac{1}{2}(\Sigma^{\mathrm{COH},\infty}-\Sigma^{\mathrm{COH},N})$, LORRAX builds a dynamical, Hermitian tail directly from the evaluated $\Sigma^c(\omega;N)$ matrices:

$$
\hat\Sigma^c_{mn\bk}(\omega)=\Sigma^c_{mn\bk}(\omega;N_3)+\bar r\,\big[\Sigma^c_{mn\bk}(\omega;N_3)-\Sigma^c_{mn\bk}(\omega;N_1)\big],\qquad
\bar r=\tfrac{1}{2}(r_m+r_n).
$$

Leave `band_extrapolation = true` for production calculations. Disable it (`band_extrapolation = false`) **only** when benchmarking strictly against truncated-sum BerkeleyGW runs without static remainder, or read the unextrapolated `sigC_raw`, `eqp0_raw`, and `eqp1_raw` columns written in `sigma_diag.dat`.

## Three multiplet-clean cutoffs in one pass {: #brackets }

To measure convergence without extra screening solves, LORRAX splits $G^{\gtrless}$ into three slices—$(0,N_1]$, $(N_1,N_2]$, $(N_2,N_3]$ with $N_3=\texttt{number\_bands\_sigma}$—contracted against the shared $W^c_\bR(t)$, ISDF basis, and quadrature, defaulting to $70\%$ and $85\%$ of $N_3$ (`[expert] band_extrapolation_bracket_scheme = "total_fractions"`).

**Multiplet-clean band window requirement.** Extrapolation enforces $2n_{\mathrm{occ}}\le N_3<N^{\mathrm{PW}}$ and strict multiplet closure (1 meV) at $N_3$. Keep at least one spare band above `number_bands` in `WFN.h5` so startup checks verify closure. Interior cuts $N_1,N_2$ snap automatically to clean gaps, and only multiplet-closed states within $E_F\pm 10\ \mathrm{eV}$ enter the fit.

## Pooled spectral-shell tail and accuracy {: #model }

High virtual bands behave like plane waves of energy $E$: matrix elements and $W^c$ each decay as $1/E$ alongside $(E_{n'\bk}-E_m+\Omega)^{-1}$, fixing $\beta=3$ with one pooled $\Omega$ and per-state amplitude $a_m$:

$$
g_m(N,N')=\sum_{N<n'\le N'}\sum_\bk w_\bk\big(E_{n'\bk}-E_m+\Omega\big)^{-3},\qquad
r_m=\frac{g_m(N_3,N^{\mathrm{PW}})}{g_m(N_1,N_3)}.
$$

Past `WFN.h5`, energies extend by Weyl's law $E_{n'}=E_0+C(n'+n_0)^{2/3}$ fitted strictly to DFT eigenvalues [3]. Each trial $\Omega\in[\Omega^{\mathrm{lo}},40\ \mathrm{eV}]$ fixes $a_m(\Omega)=[\Sigma^c_{mm}(N_3)-\Sigma^c_{mm}(N_1)]/g_m(N_1,N_3)$ on the real on-shell diagonals (where the head cancels); a 1D search minimizes the pooled $N_2$ residual, and $a_m$ cancels from $r_m$.

<span id="ex-measured"></span>On Si (4×4×4 $\bk$, 25 Ry, complete 536-band $W$, 71 states in $E_F\pm 10\ \mathrm{eV}$), extrapolation slashes truncation error against the 536-band truth:

| Cutoff $N$ | Unextrapolated (std / max / gap) | Extrapolated (std / max / gap) |
|---|---|---|
| $78$ | 29.2 / 68 / −90 meV | 9.0 / 27 / −2.6 meV |
| $64\text{–}142$ | — | std $\le$ 12.6 meV, \|gap\| $\le$ 10.7 meV |

When $W$ is also truncated at $N$, `number_bands_chi` dominates residual error ([GW driver](../drivers/gw/index.md#accuracy); [GW keywords](../drivers/gw/keywords.md#band_extrapolation)). Cutoffs, Weyl fit, and $\Omega$ appear in `gw.out` and `sigma_mnk.h5`.

## References

1. Deslippe et al., *Phys. Rev. B* **87**, 165124 (2013).
2. Bruneval & Gonze, *Phys. Rev. B* **78**, 085125 (2008).
3. Weyl, *Math. Ann.* **71**, 441 (1912).
