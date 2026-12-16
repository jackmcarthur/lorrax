# Contour deformation

`gw.cd` Pole-free correlation self-energy along the deformed contour using exact ISDF RPA $W^c(z)$.
{: .page-summary }

Setting `[gw] frequency_dependence = "cd"` (<span class="status in-progress">In progress</span>), tuned via `[expert] cd_*` keys, evaluates $\Sigma^c(\omega)$ without fitting any pole model to $W^c$. LORRAX deforms the frequency integral onto the imaginary axis and adds enclosed Green's-function residues from exact ISDF RPA Dyson solves. This yields a pole-free reference for benchmarking tangential and plasmon-pole models on deep semicore states, correlated satellites, and cross-code comparisons against BerkeleyGW or Yambo.

<figure class="flowchart" markdown>
[![Contour-deformation self-energy](../assets/figures/g17.png)](../assets/figures/g17.png)
<figcaption markdown="span"><strong>Fig. G17.</strong> ISDF contour deformation: imaginary nodes and Hermite knots (1), chunk-streamed $\chi^0$ and Dyson $W^c, \partial_s W^c$ (2), imaginary, anchor, and residue sums (3), and on-shell finalization (4).</figcaption>
</figure>

## Imaginary-axis split and anchor {: #contour }

Between ISDF pair densities $M_{ml}(\br_\mu) = \psi^*_{m\bk}(\br_\mu)\psi_{l,\bk-\bq}(\br_\mu)$, LORRAX contracts exact RPA $W^c_\bq(\mu,\nu;z)$ into $a_{mn,l}(z) = -N_k^{-1}\sum_{\mu\nu} M_{ml}(\br_\mu)W^c_\bq(\mu,\nu;z)M^*_{nl}(\br_\nu)$. Here $a^\dagger_l$, $\tilde{a}_l$, and $\partial_s a_l$ ($s = z^2$) contract $W^c_\bq(z)^\dagger$, $W^c_{-\bq}(z)^{\mathsf T}$, and $\partial_s W^c_\bq(z)$. With $x = E - E_{l,\bk-\bq}$ and broadening $\eta$ (`[gw] broadening`) in $G_l(\zeta)$, deforming the contour splits $\Sigma^c$ into four pieces [1]:

$$
\Sigma^c(E) = A(E) + \sum_i I_i(E) - S_A(E) + \sum_j R_j(E).
$$

Two tangent-mapped Gauss–Legendre panels $u_i = \eta\tan\theta_i$ (`[expert] cd_imaginary_nodes = 96`) span $(0, \eta)$ and $(\eta, \infty)$, reusing $W^c(iu_i)$ across $\pm iu_i$ via $W^c(\bar{z}) = W^c(z)^\dagger$. Near $E \approx E_{l,\bk-\bq}$, the integrand spikes sharply on scale $\eta$ at $u = 0$. Matching a two-pole anchor ($\beta \in \{0.5, 4.0\}$ eV) to $a_l$ and $\partial_s a_l$ at $z = i\eta$, integrating it analytically into $A(E)$, and subtracting its discrete quadrature $S_A(E)$ removes the peak without bias.

## Real-axis residues and Hermite knots {: #real }

Enclosed Green's-function poles contribute occupation-weighted residues at $z = |x| + i\eta$:

$$
R(E) = \sum_{\bq l} \begin{cases}-(1 - f_l)\,a_l(\lvert x\rvert + i\eta), & x \ge 0, \\[2pt] f_l\,\tilde{a}_l(\lvert x\rvert + i\eta), & x < 0. \end{cases}
$$

Symmetry $W_\bq(z) = W_{-\bq}(-z)^{\mathsf T}$ keeps evaluations in $\mathrm{Re}\,z \ge 0$, while smooth $f_l$ unifies metals and insulators without $E_F$ discontinuities. Rather than solving the Dyson equation at every $|x|$, LORRAX sweeps uniform knots $z_j = jh + i\eta$ (`[expert] cd_knot_step_ev = 0.0625` eV, $h \le \eta/4$) out to $\Omega_R = \max|E - E_l|$. Residues between knots follow from cubic Hermite interpolation using exact derivatives $\partial_s W^c = W(\partial_s\chi^0)W$. Raise `[expert] cd_own_energy_band_min` so deep semicore levels do not inflate $\Omega_R$; `cd_residue_reach_ev = "auto"` halts rather than clipping residues.

## Streaming screening and on-shell assembly {: #on-shell }

$W(z)$ is never stored globally. Instead, $\Sigma$ streams frequency chunks (`LORRAX_CD_KNOT_CHUNK`), evaluates $\chi^0$ via the response bank (`[expert] cd_chi0_rule_tolerance = 1e-8`, or a precomputed `[expert] cd_chi0_rules_file`), and contracts only active intermediate bands. One $\eta$ sets propagator width, knot elevation, anchor point, and $h \le \eta/4$; closed-form $\partial_\omega\Sigma^c_{nn}$ accumulates alongside $\Sigma^c$ for $Z$, while `[expert] cd_checkpoint` saves progress to `tmp/cd_checkpoint.h5`.

## Configuration and comparison {: #select }

Enable contour deformation in `lorrax.in` (one-shot RPA; `head_correction = "off"`, `band_extrapolation = false`):

```toml
[gw]
calculation          = "g0w0"
frequency_dependence = "cd"
sigma_omega_range    = [-10.0, 10.0]
broadening           = 0.25
head_correction      = "off"
band_extrapolation   = false
```

<span id="compare-bgw"></span>

| Aspect | LORRAX `cd` | Tangential W ([page](tangential-w.md)) | BerkeleyGW CD [2] |
|---|---|---|---|
| Screening | exact ISDF RPA | shared real poles | plane-wave $\varepsilon^{-1}$ |
| Imaginary / real | 96 GL + anchor / Hermite | response bank / windows | 15 rational / linear grid |
| Head / extrap. / clip | off / off / stops | on / on / — | on / static rem. / clamps |

See [GW keywords](../drivers/gw/keywords.md#cd) for `[expert] cd_*` keys; runs emit `cd_sigma_receipt.json` and `cd_sigma_own_energy.npz`.

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965); R. W. Godby *et al.*, *Phys. Rev. B* **37**, 10159 (1988).
2. J. Deslippe *et al.*, *Comput. Phys. Commun.* **183**, 1269 (2012).
