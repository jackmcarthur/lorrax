# Band extrapolation

`[gw] band_extrapolation` Single-pass dynamical extrapolation of $\Sigma^c$'s empty-band sum to the complete plane-wave basis.
{: .page-summary }

The virtual-state sum in $\Sigma^c$ converges slowly with band count. Enabled by default (`[gw] band_extrapolation = true`), LORRAX accumulates three cutoffs in one $\Sigma^c$ pass, fits a pooled spectral-shell tail, and sums omitted states to $N^{\mathrm{PW}}=n_{\mathrm{spinor}}\min_\bk N_\bG(\bk)$.

<figure class="flowchart" markdown>
[![Band extrapolation of the correlation self-energy](../assets/figures/g16.png)](../assets/figures/g16.png)
<figcaption markdown="span"><strong>Fig. G16.</strong> One $\Sigma^c$ pass accumulates three cutoffs (1); a pooled tail is fitted via 1D $\Omega$ search (2) and summed to $N^{\mathrm{PW}}$ (3).</figcaption>
</figure>

## Scope and BerkeleyGW comparison {: #trunc-scope }

<span id="trunc-compare"></span>LORRAX extrapolates the intermediate sum $n'\le N$ in $\Sigma^c_\bR(t)=i\,G^{\gtrless}_\bR(t)\,W^c_\bR(t)$ on dynamic pole-sum routes (`tangential`, `gn_ppm`, `hl_ppm`). `band_extrapolation` applies to $\Sigma^c$ only and does not extrapolate $\Sigma^x$, $\chi^0$, or $W$ (`number_bands_chi` controls the explicit screening sum); on one-shot tangential RPA runs, `[gw] w_band_tail = true` completes $\chi^0$ and $W$ above `number_bands_chi` via closure moments, and `[gw] sigma_band_tail = true` closes $\Sigma^c$'s own band sum by the same moments in place of `band_extrapolation`. Static `cohsex` and `hf` skip extrapolation (a static Coulomb hole anti-converges under empty-band fits), and `"cd"` requires `band_extrapolation = false`.

Whereas BerkeleyGW's static remainder [1] (or extrapolar closure [2]) adds half the static COHSEX closure error, $\tfrac{1}{2}(\Sigma^{\mathrm{COH},\infty}-\Sigma^{\mathrm{COH},N})$, LORRAX builds a dynamical Hermitian tail directly from $\Sigma^c(\omega;N)$:

$$
\begin{aligned}
\hat\Sigma^c_{mn\bk}(\omega) &= \Sigma^c_{mn\bk}(\omega;N_3) + \bar r\,\big[\Sigma^c_{mn\bk}(\omega;N_3)-\Sigma^c_{mn\bk}(\omega;N_1)\big], \\[4pt]
\bar r &= \tfrac{1}{2}(r_m+r_n).
\end{aligned}
$$

Disable `band_extrapolation` only to match truncated-sum BerkeleyGW runs without static remainder; unextrapolated `*_raw` columns are always written in `sigma_diag.dat`.

## Three cutoffs in one pass {: #brackets }

LORRAX splits $G^{\gtrless}$ into $(0,N_1]$, $(N_1,N_2]$, and $(N_2,N_3]$ ($N_3=\texttt{number\_bands\_sigma}$, defaulting to 70% and 85% of $N_3$) against one shared $W^c_\bR(t)$, ISDF basis, and quadrature. Extrapolation requires $2n_{\mathrm{occ}}\le N_3<N^{\mathrm{PW}}$ and 1 meV multiplet closure at $N_3$ (keep at least one spare band in `WFN.h5`). Interior cuts snap to clean gaps, and only multiplet-closed states within $E_F\pm 10\ \mathrm{eV}$ enter the fit.

## Spectral-shell tail and accuracy {: #model }

High virtual plane-wave states carry density of states $\propto E^{1/2}$, so a per-state $E^{-3}$ tail integrates to $\int_{E_N}^\infty E^{1/2}E^{-3}\,dE \propto E_N^{-3/2} \propto N^{-1}$, reproducing the exact $1/N$ plane-wave GW convergence law. This fixes $\beta=3$ with one pooled $\Omega$ and per-state amplitude $a_m$:

$$
g_m(N,N')=\sum_{N<n'\le N'}\sum_\bk w_\bk\big(E_{n'\bk}-E_m+\Omega\big)^{-3},
\qquad
r_m=\frac{g_m(N_3,N^{\mathrm{PW}})}{g_m(N_1,N_3)}.
$$

Past `WFN.h5`, energies extend via Weyl's law $E_{n'}=E_0+C(n'+n_0)^{2/3}$ fitted to DFT eigenvalues [3]. A 1D search over $\Omega\in[\Omega^{\mathrm{lo}},40\ \mathrm{eV}]$ minimizes the pooled on-shell $N_2$ residual ($a_m$ cancels from $r_m$).

<span id="ex-measured"></span>On Si ($4^3$ $\bk$, 25 Ry, 536-band $W$, 71 states in $E_F\pm 10\ \mathrm{eV}$), truncation error drops sharply:

| Cutoff $N$ | Unextrapolated (std / max / gap) | Extrapolated (std / max / gap) |
|---|---|---|
| $78$ | 29.2 / 68 / −90 meV | 9.0 / 27 / −2.6 meV |
| $64\text{–}142$ | — | std $\le$ 12.6 meV, \|gap\| $\le$ 10.7 meV |

When $W$ is also truncated at $N$, `number_bands_chi` dominates residual error unless `[gw] w_band_tail = true` is enabled ([GW keywords](../drivers/gw/keywords.md#w_band_tail)).

## References

1. J. Deslippe *et al.*, *Phys. Rev. B* **87**, 165124 (2013).
2. F. Bruneval and X. Gonze, *Phys. Rev. B* **78**, 085125 (2008).
3. H. Weyl, *Math. Ann.* **71**, 441 (1912).
