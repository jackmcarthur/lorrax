# Tangential W model

`[gw] frequency_dependence = "tangential"` The correlation part of $W$ represented as one shared set of real poles per $\bq$, built from a few dozen complex-frequency samples without nonlinear fitting.
{: .page-summary }

The tangential model is LORRAX's production full-frequency treatment for insulators, metals, and magnetic systems with broken time-reversal symmetry. Instead of fitting each matrix element of $W^c_\bq(\mu,\nu;z)$ independently with a nonlinear optimizer, it probes the RPA resolvent along chosen directions at 18 to 40 complex frequencies and combines those samples with the exact high-frequency moments $M_1$ and $M_3$ in a Hermitian Loewner pencil. Diagonalizing that small pencil compresses millions of RPA transitions into at most $N_\mu$ shared real poles per irreducible $\bq$, guaranteeing positive semidefinite residues and exact moments by construction.

## From the RPA resolvent to shared real poles {: #model-form }

Developing the transfer-function picture from [analytic structure of W](w-structure.md#transfer), the Dyson equations $\chi = \chi^0 + \chi^0 v\chi$, $W = [1 - v\chi^0]^{-1}v$, and $W^c = W - v$ sum the independent-particle response

$$
\chi^0_\bq(\br,\br';z) = \sum_{mn\bk} M_{mn\bk\bq}(\br)\left[\frac{f_{m\bk} - f_{n\bk+\bq}}{z - (E_{n\bk+\bq} - E_{m\bk})}\right] M^*_{mn\bk\bq}(\br'),
\qquad
M_{mn\bk\bq} = \psi^*_{m\bk}\psi_{n\bk+\bq},
$$

into the exact resolvent of the $2N_t$-dimensional RPA particle–hole Hamiltonian $H_\bq$ [2–4]:

$$
W^c_\bq(z) = \phi\,(z - H_\bq)^{-1}\sigma\phi^\dagger = \sum_S \mathrm{sgn}(\Omega_S)\,\frac{b_S\,b_S^\dagger}{z - \Omega_S},
\qquad
b_S = \sum_{mn\bk} x_S^{mn\bk}\,\phi_{mn\bk\bq},
\qquad
\phi_{mn\bk\bq} = v M_{mn\bk\bq}.
$$

In the ISDF basis this is a linear transfer function $W^c_\bq(z) = \mathcal{C}(z - \mathcal{A})^{-1}\mathcal{B}$ with $\mathcal{C} = \phi$, $\mathcal{A} = H_\bq$, and $\mathcal{B} = \sigma\phi^\dagger$. Direct diagonalization of $H_\bq$ is out of the question because $N_t$ reaches millions, yet evaluating $W^c_\bq(z)$ at any single complex frequency requires only an $N_\mu \times N_\mu$ Dyson solve.

Under time-reversal symmetry, resonant poles at $+\Omega_j$ and antiresonant poles at $-\Omega_j$ share the same factor vector $b_{j\bq}(\mu)$ on the $N_\mu$ ISDF points, so LORRAX stores $K_\bq \le N_\mu$ strictly real positive poles per irreducible $\bq$:

$$
W^c_\bq(\mu,\nu;z) = \sum_{j=1}^{K_\bq} b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\left[\frac{1}{z - \Omega_{j\bq}} - \frac{1}{z + \Omega_{j\bq}}\right] = \sum_{j=1}^{K_\bq} \frac{2\Omega_{j\bq}\,b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)}{z^2 - \Omega_{j\bq}^2}.
$$

The poles have no intrinsic width because the real-axis broadening $\eta$ is applied once inside $\Sigma$. Taking $z = 0$ immediately gives the static limit $W^c_\bq(0) = -\sum_j 2 b_{j\bq} b^\dagger_{j\bq}/\Omega_{j\bq}$, and transforming to real time yields an even closed form ready for the $\Sigma$ quadrature:

$$
W^c_\bq(\mu,\nu;t) = -i\sum_{j=1}^{K_\bq} b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\,e^{-i\Omega_{j\bq}|t|}.
$$

In the squared variable $s = z^2$, Casida's Hermitian matrix $C_\bq = \Delta^{1/2}(\Delta + 2K)\Delta^{1/2}$ (with resonant energies $\Delta$ and exchange integrals $K$) puts $W^c_\bq$ into symmetric form,

$$
W^c_\bq(s) = F^\dagger\,(s - C_\bq)^{-1} F, \qquad F = \sqrt{2}\,\Delta^{1/2}\phi^\dagger,
$$

whose $1/s$ Laurent expansion defines the exact high-frequency moments

$$
W^c_\bq(z) = \frac{2M_1}{z^2} + \frac{2M_3}{z^4} + \dots,
\qquad
M_1 = \phi\,\Delta\,\phi^\dagger = \sum_S \Omega_S\,b_S b_S^\dagger,
\qquad
M_3 = \phi\,\Delta^{1/2} C_\bq \Delta^{1/2}\phi^\dagger = \sum_S \Omega_S^3\,b_S b_S^\dagger.
$$

Why does a compact set of $K_\bq \le N_\mu$ poles reproduce a spectrum of millions of transitions? $\Sigma$ uses $W^c$ only through sums over its poles weighted by $1/(\omega - E \mp \Omega \pm i\eta)$, which vary with $\Omega$ on the scale $\eta$. Poles closer together than $\eta$ therefore need not be resolved one by one. Off the real axis, rational approximation error decays geometrically with pole count independently of $N_t$ [10, 11], so a few dozen samples suffice to capture the spectral measure to within a few meV.

## The Hermitian Loewner pencil {: #loewner }

Rather than forming $H_\bq$, the Loewner framework [5–7] projects it directly onto the span of sampled resolvent vectors using only tangential evaluations of $W^c$. A potential pattern $r$ is applied at the ISDF points at frequency $z$, and the induced potential $W(z)\,r$ is read out at every point, as a network analyzer drives a circuit through a chosen combination of its ports. Probing at right points $(\lambda_j, r_j)$ and left points $(\xi_i, \ell_i)$ defines implicit resolvent vectors $u_j = (\lambda_j - H)^{-1}\sigma\phi^\dagger r_j$ and $\tilde{u}_i = \ell_i\phi(\xi_i - H)^{-1}$ satisfying $W(\lambda_j)r_j = \phi u_j$ and $\ell_i W(\xi_i) = \tilde{u}_i\sigma\phi^\dagger$.

Two elementary resolvent identities extract both the overlaps of these implicit vectors and the matrix elements of $H$ between them directly from divided differences of the samples:

$$
\mathbb{L}_{ij} = -\tilde{u}_i u_j = \frac{\ell_i\big[W(\xi_i) - W(\lambda_j)\big]r_j}{\xi_i - \lambda_j},
\qquad
\mathbb{L}_{s,ij} = -\tilde{u}_i H u_j = \frac{\ell_i\big[\xi_i W(\xi_i) - \lambda_j W(\lambda_j)\big]r_j}{\xi_i - \lambda_j}.
$$

When $\xi_i = \lambda_j$, the divided difference becomes the Hermite derivative $\ell_i W'(\lambda_j)r_j$. Because $\mathbb{L}$ holds overlaps, it allows the operations of an explicit basis. Its rank shows how many independent directions the samples span, and its eigenvectors orthogonalize them, all without the vectors themselves. The reduced transfer function $W_r(z) = \mathbb{W}(\mathbb{L}_s - z\,\mathbb{L})^{-1}\mathbb{V}$, where $\mathbb{W} = [W(\lambda_j)r_j]_j$ and $\mathbb{V} = [\ell_i W(\xi_i)]_i$, interpolates every sample exactly.

LORRAX applies this construction to Casida's symmetric form in $s = z^2$. For every support $s_a = z_a^2$ with an $N_\mu \times r_a$ block of probe directions $Q_a$, the conjugate symmetry $W^c(\bar{s}) = W^c(s)^\dagger$ automatically supplies the paired left support $(\bar{s}_a, Q_a^\dagger)$. Writing $U_a = (s_a - C_\bq)^{-1} F Q_a$, the overlap matrix $\mathbb{G} = -\mathbb{L}$ (the Pick matrix [12]) is Hermitian positive semidefinite and the projected Casida matrix $\mathbb{H} = -\mathbb{L}_s$ is Hermitian:

$$
\mathbb{G}_{ab} = U_a^\dagger U_b = \frac{Q_a^\dagger\big[W^c(s_a)^\dagger - W^c(s_b)\big]Q_b}{s_b - \bar{s}_a},
\qquad
\mathbb{H}_{ab} = U_a^\dagger C_\bq U_b = s_b\,\mathbb{G}_{ab} - Q_a^\dagger W^c(s_a)^\dagger Q_b.
$$

On the imaginary axis, $s_a$ is real and the diagonal block uses the Hermite derivative $-Q_a^\dagger\,\partial_s W^c(s_a)\,Q_a$.

Finite supports alone always lose spectral weight, underestimating the $f$-sum coefficient $2M_1$ in every direction. A support at $s = \infty$ removes this loss because the rescaled resolvent vector approaches $U_\infty = F Q_\infty$ with $\mathbb{W}_\infty = 2M_1 Q_\infty$, contributing exact entries to the pencil:

$$
\mathbb{G}_{\infty b} = Q_\infty^\dagger W^c(s_b) Q_b, \quad
\mathbb{H}_{\infty b} = s_b\,\mathbb{G}_{\infty b} - 2(M_1 Q_\infty)^\dagger Q_b, \quad
\mathbb{G}_{\infty\infty} = 2 Q_\infty^\dagger M_1 Q_\infty, \quad
\mathbb{H}_{\infty\infty} = 2 Q_\infty^\dagger M_3 Q_\infty.
$$

Both moments come directly from band sums over `number_bands_chi` without a Dyson solve:

$$
2M_1 = V_\bq X_2 V_\bq, \qquad
2M_3 = V_\bq X_4 V_\bq + V_\bq X_2 V_\bq X_2 V_\bq, \qquad
X_{2p} = \sum_{\bk,mn} f_{m\bk-\bq}(1 - f_{n\bk})\,2\Delta_{mn}^{2p-1} M_{mn} M_{mn}^\dagger.
$$

The Coulomb kernel $K$ of $C_\bq$ drops out of the $f$-sum. It enters $M_3$ once, through the positive semidefinite second term, which raises the weight-averaged $\Omega_S^2$ above the bare transition energies. This is the depolarization, or plasma, shift.

Diagonalizing the Hermitian pencil produces the stored poles and factor vectors:

$$
\mathbb{H}\,x_j = \Omega_j^2\,\mathbb{G}\,x_j, \qquad
x_j^\dagger \mathbb{G}\,x_k = \delta_{jk}, \qquad
\sqrt{2\Omega_j}\,b_j = \mathbb{W}\,x_j = \sum_a W^c(s_a)\,Q_a\,x_{j,a}.
$$

Because every exact resolvent vector $U_a$ lies in the projected space, the reduced model reproduces every sample $W_r(s_a)Q_a = W^c(s_a)Q_a$, keeps all $\Omega_j^2$ strictly real inside $[\Omega_{\min}^2, \Omega_{\max}^2]$, and yields positive semidefinite residues. Rayleigh–Ritz on a rational Krylov space is a rational Gauss quadrature of the spectral measure of $C_\bq$ [10], which is why so few supports reach high accuracy. Unlike Lanczos–Haydock, which needs explicit $H$-products, balanced truncation, which requires full-space Lyapunov solves, or AAA rational fitting [9], the Hermitian Loewner pencil needs only frequency samples and preserves positivity and moments without nonlinear optimization.

<span id="pen-ordered"></span>When measured time-reversal symmetry is broken, $W^c$ is no longer even in $z$ and the $s = z^2$ form does not apply. LORRAX then builds a linear Loewner pencil directly in $z$ with the indefinite metric $\mathbb{G} = U^\dagger\sigma U$ (rank cut $10^{-7}$), pairing each support with conjugate and mirror states at $-z, -\bar{z}$ read from $-\bq$ and including moments $M_0$ through $M_3$. Each $\bq$ stores only its positive poles, while the negative side is supplied by the transpose of its partner at $-\bq$:

$$
W_\bq(z) - V_\bq = \sum_{j\in\bq} \frac{b_j b_j^\dagger}{z - \Omega_j} - \sum_{k\in-\bq} \frac{\bar{b}_k\,b_k^{\mathsf T}}{z + \Omega_k}.
$$

Particle–hole reciprocity $W_\bq(z) = W_{-\bq}(-z)^{\mathsf T}$ thus holds automatically by storage, and $\Sigma$ routes occupied branches to $-\bq$.

## Support placement, reduction, and verification {: #sup-line }

LORRAX places one shared support set for all irreducible $\bq$ from the band energies, requested quasiparticle window, $E_F$, and $\eta$ alone (Fig. 1). No support lies at $z = 0$, so the static value $W^c(0)$ is an output of the model. Most samples lie along a line $z_a = \omega_a + ih$ above the real axis at height $h = \max(2.6\ \mathrm{eV},\,4\eta)$, spaced at equal quantiles of $g(\omega)^{1/2}$, where $g(\omega)$ is the $\eta$-broadened density of $\Sigma$ crossings within ±5 eV of the requested states. The total sample count is clamped between 18 fitted supports and 40 total samples, including four held midpoint checks:

$$
g(\omega) = \sum_{E}\sum_{m\bk:\ E_{m\bk}\text{ between }E_F\text{ and }E} \frac{\eta/\pi}{(\omega - |E - E_{m\bk}|)^2 + \eta^2},
\qquad
n_{\mathrm{line}} = \max\!\left(18 - n_{\mathrm{im}},\ \min\!\left(\left\lceil\frac{(\Omega_R - h)\ln(4/\epsilon)}{\pi h}\right\rceil,\ 40 - n_{\mathrm{im}} - n_{\mathrm{held}}\right)\right),
$$

with $\epsilon = 10^{-3}$ and reach $\Omega_R = \max|E - E_F|$. A second group lies on the imaginary axis, spaced geometrically from $u_{\min} = \max(E_g, 4\eta)$ to $u_{\max} = \max(16\ \mathrm{eV},\,\omega_{\mathrm{pl}} + 3.5\ \mathrm{eV})$ using the active valence electron density within 15 eV of $E_F$:

$$
z_a = i u_a, \qquad
u_a = u_{\min}\left(\frac{u_{\max}}{u_{\min}}\right)^{a/(n_{\mathrm{im}} - 1)}, \qquad
n_{\mathrm{im}} = \max\!\left(2,\ \mathrm{round}\!\left[\frac{\ln(4\kappa)\ln(4/\epsilon)}{\pi^2}\right]\right), \qquad
\kappa = \frac{\omega_{\mathrm{pl}} + 3.5\ \mathrm{eV}}{u_{\min}}.
$$

Notice that widening `[gw] sigma_omega_range` increases both $\Omega_R$—adding more line supports—and the ratio $(\omega_{\max} - \omega_{\min})/\eta$, which sets the minimax real-time node count and drives $\Sigma$ runtime ([time–frequency transforms](time-frequency.md#sampling-count)).

<figure class="flowchart" markdown>
[![Supports of the tangential W model in the complex frequency plane](../assets/figures/theory-tangential-supports.png)](../assets/figures/theory-tangential-supports.png)
<figcaption><strong>Fig. 1.</strong> Production supports for Si (4×4×4 $\bk$ grid, $\eta = 0.25$ eV, 4+4 frontier bands): (a) filled circles enter the Loewner pencil, open circles are held checks, and the dotted line marks $\omega_{\mathrm{pl}}$; (b) line sites divide the area under $g^{1/2}$ into equal intervals.</figcaption>
</figure>

For each support, a single Dyson solve yields both $W^c_\bq(z_a)$ and its exact frequency derivative $\partial_s W^c_\bq(z_a) = W_\bq(z_a)\,[\partial_s\chi^0_\bq(z_a)]\,W_\bq(z_a)$ (Fig. G9). Probe blocks $Q_a$ are extracted directly from each sample while keeping degenerate multiplets closed to $10^{-6}$ relative tolerance. Line supports take right singular vectors above $10^{-3}\sigma_{\max}$ up to $\lceil N_\mu/16\rceil$, reusing each sample for free on its conjugate state at $\bar{s}_a$. Imaginary supports take the leading $\lceil N_\mu/4\rceil$ eigenvectors of $-\mathrm{Re}\,W^c(iu_a)$, and the support at infinity takes the leading $\lceil N_\mu/8\rceil$ eigenvectors of $M_1$.

<figure class="flowchart" markdown>
[![Tangential W model of the screened interaction](../assets/figures/g9.png)](../assets/figures/g9.png)
<figcaption><strong>Fig. G9.</strong> Construction of the tangential model: sampling $W^c$ and $\partial_s W^c$ on the line and imaginary ladders (stage 1), projecting onto probe directions $Q_a$ and moments $M_1, M_3$ into $(\mathbb{H}, \mathbb{G})$ (stage 2), and whitening and diagonalizing into $(\Omega_{j\bq}, b_{j\bq})$ (stage 3).</figcaption>
</figure>

<span id="ritz"></span><span id="ritz-count"></span>To solve the generalized eigenvalue problem stably, LORRAX equilibrates $\mathbb{G}$ by its diagonal, truncates to its well-conditioned rank up to the pole budget, whitens the retained metric with coupled Newton–Schulz iterations ($Z^\dagger\mathbb{G}Z = I$), and diagonalizes the Hermitian part of $Z^\dagger\mathbb{H}Z$:

$$
K_\bq = \min\Big(\#\big\{\gamma > 10^{-8}\gamma_{\max}\big\},\ N_\mu\Big).
$$

On silicon against a contour-deformation reference, capping $K_\bq$ at $N_\mu$ gives roughly 5 meV quasiparticle RMS error, compared with 0.80 meV at $1.8 N_\mu$ and 0.29 meV uncapped. Before any model is stored, LORRAX checks Gram positivity with $\gamma_{\min}/\gamma_{\max} \ge -10^{-7}$ and Coulomb-whitened passivity,

$$
0 \preceq -\mathrm{Re}\big[V_\bq^{-1/2}\,W^c_\bq(i\eta)\,V_\bq^{-1/2}\big] \preceq I,
$$

along with retained-subspace moment consistency to $10^{-10}$, finite positive poles, negligible dropped weight below $\Omega^2 = 10^{-6}$ Ry² (at most $10^{-6}$), and transpose reciprocity to $10^{-8}$. Any failure stops the run before $\Sigma$.

The `[expert] sigma_w_accuracy` setting selects between accuracy tiers. The default `"production"` tier uses the full placement above. The `"compact"` and `"compact_narrow"` tiers use an occupation-aware subset of line sites, achieving 1.5–3.3 meV mean error against contour deformation on Si, MgO, and diamond at $\eta = 0.25$ eV (and 0.33 meV within 2 eV of $E_F$ on Si at $\eta = 0.05$ eV). The `"optical"` tier targets narrow optical windows (`sigma_w_qp_window_ev = "-2.5:2.5"`), giving 3.15–4.39 meV MAE across AgI, TlBr, Fe, and Ni at 0.25 eV broadening; on one-shot RPA runs without head correction under broken TRS, it automatically selects the signed model. Finally, `"relaxed"` uses 8 uniform line sites, 2 imaginary sites, a $10^{-7}$ bank tolerance, and a $5\times 10^{-4}$ default $\Sigma$ tolerance for quick tests. In QSGW, line sites stay fixed across iterations unless a site would shift by more than $\max(3\ \mathrm{meV},\,0.1\times\text{SC residual})$, keeping successive maps smooth.

## Evaluating χ⁰ and Σ in complex time {: #sig-synth }

Within each $\Sigma$ product window ([time–frequency transforms](time-frequency.md#windows)), LORRAX synthesizes $W^c_\bq(\pm t_\ell)$ across all active poles $j \in P$ in a single $O(N_\mu^2 |P|)$ matrix multiplication and contracts it against $G^{\gtrless}_\bR(\pm t_\ell)$ once per time node (Fig. G9b):

$$
W^c_\bq(\mu,\nu;\pm t_\ell) = -i\sum_{j\in P} b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\,e^{-i\Omega_{j\bq} t_\ell},
\qquad
\Sigma^c_\bR(\br_\mu,\br_\nu;\pm t_\ell) = i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;\pm t_\ell)\,W^c_\bR(\mu,\nu;\pm t_\ell).
$$

Because every pole is combined inside each node, the FFTs and Green-function contractions are paid only once per node regardless of $K_\bq$. In practice, $\Sigma$ runtime scales directly with the minimax real-time node count on the crossing windows, which is controlled by $(\omega_{\max} - \omega_{\min})/\eta$—the `sigma_omega_range` span divided by `broadening`.

<figure class="flowchart" markdown>
[![The tangential W model in the self-energy](../assets/figures/g9b.png)](../assets/figures/g9b.png)
<figcaption><strong>Fig. G9b.</strong> Evaluating $\Sigma$ from tangential $W$: synthesize $W^c_\bq(\pm t_\ell)$ at each window node, multiply with $G^{\gtrless}$ in $\bR$, fold to frequency (Fig. G4), and store static $W_\bq(0)$ for BSE.</figcaption>
</figure>

<span id="bank-times"></span><span id="bank-accuracy"></span>To evaluate $\chi^0_\bq(z_a)$ and $\partial_s\chi^0_\bq(z_a)$ at all supports simultaneously, LORRAX builds one shared Hankel-derived complex-time bank with $\mathrm{Re}\,t_i \ge 0$ ([time–frequency transforms](time-frequency.md#response)). Each support gives a forward pole $p = z_a$ and a reverse pole $p = -\bar{z}_a$, and the shared times fit both $1/(\Delta - p)$ and $1/(\Delta - p)^2$ across the transition interval using a reference energy $\Delta_r$ (set to $\Delta_{\min}$ on insulators, or $0$ with $\mathrm{Re}\,t_i \le \beta$ under metallic smearing):

$$
\frac{1}{\Delta - p} \approx \sum_i c_i(p)\,e^{-(\Delta - \Delta_r)t_i},
\qquad
\frac{1}{(\Delta - p)^2} \approx \sum_i c'_i(p)\,e^{-(\Delta - \Delta_r)t_i}.
$$

Every pole is certified on dense transition samples against both accuracy and coefficient-mass bounds:

$$
\mathrm{Im}\,p\,\max_\Delta\Big|\sum_i c_i(p)\,e^{-(\Delta - \Delta_r)t_i} - \frac{1}{\Delta - p}\Big| \le \frac{\epsilon_{\mathrm{bank}}}{2A},
\qquad
\mathrm{Im}\,p\sum_i |c_i(p)| \le 5000,
$$

where $\epsilon_{\mathrm{bank}} = 10^{-8}$ in production ($10^{-7}$ in relaxed mode) and $A \ge 1$ is the occupation amplitude. If a bank misses its certificate, LORRAX retries with up to 192 imaginary nodes before splitting the support group in half. During QSGW, an accepted bank is reused across iterations as long as the transition interval stays covered, and is otherwise rebuilt with a 4 eV pad. If a single high-frequency line support still exceeds the mass bound—which typically happens once $\mathrm{Re}\,z/\mathrm{Im}\,z \gtrsim 26$, around 67 eV at $h = 2.6$ eV—narrow `sigma_omega_range`, raise the line height via `[expert] sigma_w_support_sites_ev`, or switch to `sigma_w_accuracy = "relaxed"`.

## Configuration, static W(0), and outputs {: #keys }

Select the tangential model in `[gw]` of `lorrax.toml` ([GW keywords](../drivers/gw/keywords.md#frequency_dependence)); one-shot models are reused automatically whenever `[gw] restart = "auto"`:

```toml
[gw]
calculation          = "g0w0"        # or "qsgw"
frequency_dependence = "tangential"
nval                 = 4
ncond                = 4
sigma_omega_range    = [-10.0, 10.0]
broadening           = 0.25
```

Low-level controls (`sigma_w_accuracy`, `sigma_w_qp_window_ev`, `sigma_w_support_sites_ev`, `sigma_quadrature_eps`, `write_poles`, `write_w`) belong in `[expert]`. Unused MPA keys—or head-fit sampling keys when `head_correction = "off"`—stop the run with an error so mismatched settings never slip through quietly.

When `write_restart_tensors = true` (the default), LORRAX also writes static $W_\bq(0)$ for downstream BSE runs. One-shot scalar and two-component calculations perform one extra static $\chi^0$ build and Dyson solve to write both `W0_qmunu` and the long-range arrays [`W0_lr`](w-range-splitting.md#writers) required by fine-grid BSE interpolation. Self-consistent QSGW and four-component runs instead store $V_\bq + W^c_\bq(0)$ from the pole model without `W0_lr`, and metallic runs skip `W0_qmunu`.

Model files are written under `tmp/mpa/` with `<label>` equal to `oneshot` or `sc_NNNN`:

<div class="file-list" markdown>

`<label>_tangential/model.h5`
:   The stored shared-pole model containing $\sqrt{2\Omega_{j\bq}}\,b_{j\bq}(\mu)$, $\Omega^2_{j\bq}$, the per-$\bq$ pole counts `K`, and metadata headers.

`<label>_tangential/*_receipt.json`
:   Verification receipts for the response bank, moments, pencil reduction, and $\bq\to 0$ head.

`<label>_{poles,w}.h5`
:   Optional exports written when `[expert] write_poles = true` or `write_w = true`.

</div>

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. M. E. Casida, in *Recent Advances in Density Functional Methods, Part I*, edited by D. P. Chong (World Scientific, 1995), p. 155.
3. M. Grüning, A. Marini, and X. Gonze, *Comput. Mater. Sci.* **50**, 2148 (2011).
4. M. Shao, F. H. da Jornada, L. Lin, C. Yang, J. Deslippe, and S. G. Louie, *SIAM J. Matrix Anal. Appl.* **39**, 683 (2018).
5. A. C. Antoulas, C. A. Beattie, and S. Gugercin, *Interpolatory Methods for Model Reduction* (SIAM, 2020).
6. A. J. Mayo and A. C. Antoulas, *Linear Algebra Appl.* **425**, 634 (2007).
7. K. Gallivan, A. Vandendorpe, and P. Van Dooren, *SIAM J. Matrix Anal. Appl.* **26**, 328 (2004).
8. A. Ruhe, *Linear Algebra Appl.* **58**, 391 (1984).
9. Y. Nakatsukasa, O. Sète, and L. N. Trefethen, *SIAM J. Sci. Comput.* **40**, A1494 (2018).
10. S. Güttel, *GAMM-Mitt.* **36**, 8 (2013).
11. S. Massei and L. Robol, *BIT Numer. Math.* **61**, 237 (2021).
12. J. Fei, C.-N. Yeh, and E. Gull, *Phys. Rev. Lett.* **126**, 056402 (2021).
