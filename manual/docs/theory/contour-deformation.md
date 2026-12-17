# Contour deformation

`[gw] frequency_dependence = "cd"` Pole-free $O(N^4)$ correlation self-energy along the deformed contour using exact ISDF RPA $W^c(z)$.
{: .page-summary }

Setting `[gw] frequency_dependence = "cd"` evaluates $\Sigma^c(\omega)$ without fitting poles to $W^c$, deforming the frequency integral onto the imaginary axis plus enclosed Green's-function residues. Because each frequency $E$ sums explicit real-axis residues of $W^c_\bq$ over all enclosed intermediate bands, contour deformation scales as **$O(N^4)$** in system size—unlike the error-controlled **$O(N^3)$** [tangential real-axis route](tangential-w.md) used in production. LORRAX keeps `"cd"` as a pole-free one-shot RPA benchmark for semicore states, satellites, and cross-code checks.

<figure class="flowchart" markdown>
[![Contour-deformation self-energy](../assets/figures/g17.png)](../assets/figures/g17.png)
<figcaption markdown="span"><strong>Fig. G17.</strong> ISDF contour deformation: imaginary nodes and Hermite knots (1), streamed Dyson $W^c, \partial_s W^c$ (2), imaginary, anchor, and residue sums (3), and finalization (4).</figcaption>
</figure>

## Imaginary-axis split and anchor {: #contour }

Writing $W^c_{\bq,mnl}(z) = -N_k^{-1}\sum_{\mu\nu} M_{ml}(\br_\mu)W^c_\bq(\mu,\nu;z)M^*_{nl}(\br_\nu)$ for pair densities $M_{ml} = \psi^*_{m\bk}\psi_{l,\bk-\bq}$, with $x = E - E_{l,\bk-\bq}$ and broadening $\eta$ (`[gw] broadening`), deforming the contour splits $\Sigma^c$ into [1]:

$$
\Sigma^c(E) = A(E) + \sum_i I_i(E) - S_A(E) + \sum_j R_j(E).
$$

Tangent-mapped Gauss–Legendre panels on $u \in (0,\eta)$ and $(\eta,\infty)$ reuse $W^c(iu_i)$ across $\pm iu_i$ via $W^c(\bar{z}) = W^c(z)^\dagger$. Matching a two-pole anchor to $W^c$ and $\partial_s W^c$ ($s = z^2$) at $z = i\eta$, integrating it analytically into $A(E)$, and subtracting its discrete quadrature $S_A(E)$ cancels the $u \approx 0$ peak near $E \approx E_{l,\bk-\bq}$ without bias.

## Real-axis residues and Hermite knots {: #real }

Enclosed Green's-function poles contribute occupation-weighted residues at $z = |x| + i\eta$:

$$
R_{mn}(E) = \sum_{\bq l} \begin{cases}
-(1 - f_l)\,W^c_{\bq,mnl}(\lvert x\rvert + i\eta), & x \ge 0, \\[4pt]
f_l\,\widetilde{W}^c_{\bq,mnl}(\lvert x\rvert + i\eta), & x < 0,
\end{cases}
$$

with $\widetilde{W}^c_{\bq,mnl}$ contracting $W^c_{-\bq}(z)^{\mathsf T}$. Reciprocity $W_\bq(z) = W_{-\bq}(-z)^{\mathsf T}$ keeps evaluations in $\mathrm{Re}\,z \ge 0$, while smooth $f_l$ unifies metals and insulators. Uniform knots $z_j = jh + i\eta$ ($h \le \eta/4$) and exact derivatives $\partial_s W^c = W(\partial_s\chi^0)W$ supply cubic Hermite interpolation between knots out to $\max|E - E_l|$.

## Streaming assembly and scope {: #on-shell }

<span id="select"></span><span id="compare-bgw"></span>Frequency chunks stream through the Dyson solve without storing $W(z)$ globally, accumulating $\Sigma^c$ and analytic $\partial_\omega\Sigma^c_{nn}$ (for $Z$). `"cd"` is a one-shot RPA benchmark (`calculation = "g0w0"`) requiring `head_correction = "off"` and `band_extrapolation = false`. Unlike plane-wave contour deformation in BerkeleyGW [2], LORRAX uses exact ISDF Dyson solves with cubic Hermite real-axis interpolation and halts rather than clipping out-of-range residues ([GW keywords](../drivers/gw/keywords.md#cd)).

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965); R. W. Godby *et al.*, *Phys. Rev. B* **37**, 10159 (1988).
2. J. Deslippe *et al.*, *Comput. Phys. Commun.* **183**, 1269 (2012).
