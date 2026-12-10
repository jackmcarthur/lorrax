# Contour deformation

`gw.cd` Pole-free correlation self-energy integrated along the deformed frequency contour using exact ISDF RPA $W^c(z)$.
{: .page-summary }

Setting `[gw] frequency_dependence = "cd"` (<span class="status in-progress">In progress</span>) evaluates $\Sigma^c(\omega)$ without fitting any pole model to $W^c$. Instead, LORRAX rotates the frequency integral onto the imaginary axis and explicitly adds the Green's-function residues crossed during that deformation, using the exact ISDF RPA value of $W^c(z)$ at every point. Because it shares the broadening, Fermi reference, occupations, and on-shell quasiparticle assembly of the pole-model routes, contour deformation serves as a clean pole-free reference for checking the tangential $W$ model and comparing directly with BerkeleyGW and Yambo.

<figure class="flowchart" markdown>
[![Contour-deformation self-energy](../assets/figures/g17.png)](../assets/figures/g17.png)
<figcaption><strong>Fig. G17.</strong> Stages of contour deformation: laying out the tan-mapped imaginary Gauss–Legendre nodes and uniform real-axis knot line $x_j + i\eta$ (1), evaluating $\chi^0$ via complex-time quadrature and solving Dyson for $W^c$ and $\partial_s W^c$ (2), contracting into the imaginary integral, two-pole anchor, and cubic-Hermite residues (3), and reading on-shell energies with exact derivatives for $Z$ (4).</figcaption>
</figure>

## The deformed contour and imaginary-axis quadrature {: #contour }

For each state pair $(m\bk, l\,\bk-\bq)$, LORRAX forms the ISDF pair density $M_{ml}(\br_\mu) = \psi^*_{m\bk}(\br_\mu)\,\psi_{l,\bk-\bq}(\br_\mu)$ and contracts $W^c_\bq$ between pairs:

$$
a_{mn,l}(z) = -\frac{1}{N_k}\sum_{\mu\nu} M_{ml}(\br_\mu)\,W^c_\bq(\mu,\nu;z)\,M^*_{nl}(\br_\nu).
$$

We write $a^\dagger_l$ for the matching contraction of $W^c_\bq(z)^\dagger$, $\tilde{a}_l$ for the contraction of $W^c_{-\bq}(z)^{\mathsf T}$, and $\partial_s a_l$ (with $s = z^2$) for the contraction of $\partial_s W^c_\bq(z)$. With $x = E - E_{l,\bk-\bq}$ and the time-ordered propagator broadened by a single $\eta$ (`[gw] broadening`),

$$
G_l(\zeta) = \frac{f_l}{\zeta - E_{l,\bk-\bq} - i\eta} + \frac{1 - f_l}{\zeta - E_{l,\bk-\bq} + i\eta},
$$

the deformed contour splits the correlation self-energy into four pieces [1]:

$$
\Sigma^c(E) = A(E) + \sum_i I_i(E) - S_A(E) + \sum_j R_j(E).
$$

Here $I_i(E)$ is the imaginary-axis quadrature, $A(E) - S_A(E)$ handles the sharp low-frequency peak analytically, and $R_j(E)$ collects the enclosed real-axis residues.

Along the imaginary axis, LORRAX maps two Gauss–Legendre panels in $\theta$ onto $(0, \infty)$ using $u_i = \eta\tan\theta_i$: roughly one-fifth of the $n$ nodes (`[expert] cd_imaginary_nodes`, default 96, minimum 5) span $[0, \pi/4]$, covering $(0, \eta)$, and the rest span $[\pi/4, \pi/2]$, covering $(\eta, \infty)$:

$$
u_i = \eta\tan\theta_i, \qquad
w_i = w^{\mathrm{GL}}_i\,\frac{b - a}{2}\,\frac{\eta}{\cos^2\theta_i},
$$

$$
I_i(E) = \frac{w_i}{2\pi}\sum_{\bq l}\Big[a_l(iu_i)\,G_l(E - iu_i) + a_l(iu_i)^\dagger\,G_l(E + iu_i)\Big].
$$

Because $W^c(\bar{z}) = W^c(z)^\dagger$, both half-lines share one evaluation of $W^c(iu_i)$. On all 1664 states of ferromagnetic Fe, doubling `cd_imaginary_nodes` from 96 to 192 shifts $\Sigma^c$ by less than 0.02 meV.

Near $u = 0$, the integrand varies steeply on the scale $\eta$ whenever $E$ approaches $E_{l,\bk-\bq}$. To keep the quadrature smooth, LORRAX matches $a_l$ and $\partial_s a_l$ at $z = i\eta$ with a two-pole anchor at $\beta \in \{0.5, 4.0\}$ eV,

$$
a_l(z) \simeq \sum_{\beta} \frac{c^+_\beta}{\beta^2 - z^2}, \qquad
K(d, \beta) = \int_0^\infty \frac{u\,du}{(u^2 + d^2)(u^2 + \beta^2)} = \frac{\ln(\beta^2/d^2)}{2(\beta^2 - d^2)},
$$

integrates that anchor analytically over $(0, \infty)$ to form $A(E)$ (fixing the right-hand branch as $x \to 0^+$), and subtracts its discrete sum $S_A(E)$ on the same Gauss–Legendre nodes. The anchor terms cancel exactly in the limit of a converged rule; they move the steep part of the integrand near $u = 0$ out of the quadrature.

## Real-axis residues and cubic Hermite interpolation {: #real }

Each intermediate state $l$ contributes a residue evaluated at $z = |x| + i\eta$, weighted smoothly by its occupation with a $10^{-14}$ floor:

$$
R(E) = \sum_{\bq l} \begin{cases}-(1 - f_l)\,a_l(\lvert x\rvert + i\eta), & x \ge 0, \\[2pt] f_l\,\tilde{a}_l(\lvert x\rvert + i\eta), & x < 0, \end{cases}
\qquad x = E - E_{l,\bk-\bq}.
$$

Empty-state residues for $x \ge 0$ evaluate $W^c_\bq$, whereas occupied-state residues for $x < 0$ evaluate the transposed partner $W^c_{-\bq}(|x| + i\eta)^{\mathsf T}$ using the particle–hole relation $W_\bq(z) = W_{-\bq}(-z)^{\mathsf T}$, so $W^c$ is only ever computed for $\mathrm{Re}\,z \ge 0$. There are no $\theta$-functions of $E_F$ here. The Fermi level enters through the occupations $f_l$—a step table on insulators and the fixed-$N$ Fermi–Dirac distribution on metals—and through the shifted evaluation energies, so partially filled metallic states naturally contribute their empty share for $x \ge 0$ and their occupied share for $x < 0$.

Rather than solving $W^c$ at every individual $|x|$, LORRAX evaluates $W^c$ along a uniform knot line $z_j = jh + i\eta$ with spacing $h =$ `[expert] cd_knot_step_ev` (default 0.0625 eV; required $0 < h \le \eta/4$) out to the largest active residue energy $\Omega_R$:

$$
J = \left\lceil\frac{\Omega_R}{h}\right\rceil + 2,
\qquad
\Omega_R = \max\Big[\max_{l:\,f_l > 0}(E_l - E_{\min}),\ \max_{l:\,f_l < 1}(E_{\max} - E_l)\Big].
$$

Setting `[expert] cd_own_energy_band_min` omits deep semicore states from the own-energy rows so they do not stretch $\Omega_R$ needlessly (for instance, Zn 3s/3p semicore levels in ZnO push $\Omega_R$ to 123 eV and nearly 2000 knots). Leaving `cd_residue_reach_ev = "auto"` computes $\Omega_R$ automatically; specifying an explicit reach below $\Omega_R$ stops with an error so no residue is silently clipped.

Between bracketing knots $j = \lfloor|x|/h\rfloor$ and $j + 1$, each residue is read by cubic Hermite interpolation:

$$
a(|x|) \simeq h_{00}(t)\,a_j + h_{01}(t)\,a_{j+1} + h\,h_{10}(t)\,a'_j + h\,h_{11}(t)\,a'_{j+1},
\qquad t = \frac{|x|}{h} - j,
\qquad a'_j = 2z_j\,\partial_s a(z_j).
$$

The slope $\partial_s W^c = W\,(\partial_s\chi^0)\,W$ uses a 9-point central finite difference of $\chi^0$ along the knot line, with four overlap knots shared between adjacent chunks so $\chi^0$ is computed only once per knot:

$$
\partial_s\chi^0(z_j) = \frac{1}{2z_j}\,\frac{1}{h}\sum_{m=\pm 1}^{\pm 4} c_m\,\chi^0(z_{j+m}),
\qquad c_{\pm 1} = \pm\tfrac{4}{5},\ c_{\pm 2} = \mp\tfrac{1}{5},\ c_{\pm 3} = \pm\tfrac{4}{105},\ c_{\pm 4} = \mp\tfrac{1}{280}.
$$

Halving $h$ from 0.0625 to 0.03125 eV moves Fe semicore $\Sigma^c$ values by less than 0.025 meV. Because each knot chunk serves only the narrow band of $|x|$ values falling inside it, LORRAX builds per-chunk tables of active intermediate bands and skips inactive rows completely—contracting only about 35% of the dense rows on Fe.

## Screening evaluation and on-shell assembly {: #on-shell }

During contour deformation, the screening stage passes only $V_\bq$ and never stores $W(z)$ on disk or across the whole frequency line. Instead, $\Sigma$ streams imaginary and real frequency points in memory-bounded chunks (`[expert] cd_knot_chunk`). Within each chunk, $\chi^0$ is evaluated with the complex-time response-bank quadrature of the [tangential W model](tangential-w.md#bank-times), certified to `[expert] cd_chi0_rule_tolerance` ($\epsilon_{\mathrm{CD}} = 10^{-8}$) and a coefficient-mass cap:

$$
\mathrm{Im}\,p\sum_\ell |c_\ell(p)| \le \kappa_{\max},
\qquad
\kappa_{\max} = \max\!\big(5000,\ 10^{-2}\,\epsilon_{\mathrm{CD}}/\epsilon_{64}\big).
$$

Imaginary chunks on insulators use compact ordered Laplace rules, whereas real-axis knots and metals use response-bank trees (capacity `[expert] cd_chi0_rule_capacity = 1088`). On wide-gap insulators, `[expert] cd_chi0_band_windows = "auto"` splits crossing and remote band pairs at a margin of `cd_chi0_remote_margin_ev = 4.0` eV to shrink the time rule further. At each irreducible $(\bq, z)$, a symmetric square-root Dyson solve with $H = V_\bq^{1/2}$ and $p = 2/(\sqrt{N_q}\,n_{\mathrm{spin}}n_{\mathrm{spinor}})$ yields $W^c$ and $\partial_s W^c$ directly:

$$
X = p\,H\chi^0 H, \qquad
W^c = H\,X(1 - X)^{-1}H, \qquad
W = W^c + HH, \qquad
\partial_s W^c = W\,(p\,\partial_s\chi^0)\,W.
$$

Because wide knot-window rules scale with $(\Delta_{\max} - \Delta_{\min})/\eta$, you can precompute them ahead of time on a CPU node (splitting across workers with `--windows` and combining with `--merge`) and pass the verified rule file via `[expert] cd_chi0_rules_file`:

```bash
python -m gw.cd.chi0_rules --wfn WFN.h5 --nocc N --nb-chi NB --b4-logical NB \
    --knots J --ndev P --nq-irr NQ --nk NK --n-packed N_MU --knot-chunk C \
    --imaginary-nodes 96 --eta-ev 0.25 --knot-step-ev 0.0625 --tolerance 1e-8 --out cd_chi0_rules.pkl
```

Before streaming begins, LORRAX contracts $V_\bq$ through the CD pair-density kernels to verify exact agreement with $\Sigma^x$ within $10^{-3}$ meV. After all chunks finish and unfold from the irreducible wedge to the full Brillouin zone, LORRAX evaluates $\Sigma^c$ directly on shell alongside its closed-form frequency derivative for the renormalization factor $Z$, taking the right-hand branch at $x = 0$:

$$
\partial_\omega\Sigma^c_{nn}(E) = \partial_x A + \sum_i \partial_x I_i - \partial_x S_A + \sum_j \partial_x R_j,
\qquad
\partial_x\,a(|x|) = \mathrm{sgn}(x)\,\frac{d}{d|x|}\,a(|x|).
$$

One $\eta$ plays every role: it sets the propagator width, the height of the knot line above the real axis, the anchor point $z = i\eta$, the imaginary tangent scale, and the spacing limit $h \le \eta/4$. For long benchmark jobs, `[expert] cd_checkpoint = "write"` or `"resume"` saves and restores progress atomically per chunk in `tmp/cd_checkpoint.h5`, hashed to the input deck so mismatched resumes stop safely.

## Configuration and comparison with other routes {: #select }

Select contour deformation in `[gw]` of `lorrax.toml`. Because it currently supports only one-shot RPA with a single $\eta$, local linear algebra, no $\bq\to 0$ head correction, and no band extrapolation, set `head_correction = "off"` and `band_extrapolation = false` explicitly—any unused pole-model or head-fit keys stop during validation:

```toml
[gw]
calculation          = "g0w0"
frequency_dependence = "cd"
nval                 = 4
ncond                = 4
sigma_omega_range    = [-10.0, 10.0]
broadening           = 0.25
head_correction      = "off"
band_extrapolation   = false
```

<span id="compare-bgw"></span>The table below compares LORRAX's contour deformation against the production tangential model and BerkeleyGW's contour deformation [2]:

| Aspect | LORRAX `cd` | Tangential W ([page](tangential-w.md)) | BerkeleyGW CD |
|---|---|---|---|
| Screening model | exact ISDF RPA; hundreds of Dyson solves | $K_\bq$ shared real poles; 18–40 solves | plane-wave $\varepsilon^{-1}$ (Adler–Wiser) |
| Imaginary axis | 96 tan-mapped Gauss–Legendre + 2-pole anchor | complex-time bank | 15 rational nodes |
| Real axis | cubic Hermite knots ($h \le \eta/4$) | real-space product windows | linear real frequency grid |
| Head / extrapolation / clipped residue | off / off / stops with error | on / on / — | on / static remainder / warns and clamps |

All `[expert]` contour-deformation knobs are documented under [GW keywords](../drivers/gw/keywords.md#cd). Alongside the standard [GW output files](../drivers/gw/files.md), a CD run writes `cd_sigma_receipt.json` with sampling counts, timings, and symmetry checks, `cd_sigma_own_energy.npz` with the anchor, imaginary, and residue components plus exact on-shell derivatives, `cd_chi0_rules.pkl` with the quadrature rules and census, and `tmp/cd_checkpoint.h5` when checkpointing is enabled.

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965); R. W. Godby, M. Schlüter, and L. J. Sham, *Phys. Rev. B* **37**, 10159 (1988).
2. J. Deslippe, G. Samsonidze, D. A. Strubbe, M. Jain, M. L. Cohen, and S. G. Louie, *Comput. Phys. Commun.* **183**, 1269 (2012).
