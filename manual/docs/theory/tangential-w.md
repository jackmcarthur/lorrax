# Tangential W model

`[gw] frequency_dependence = "tangential"` Passive shared-pole real-axis screening built via Hermitian Loewner–Hermite interpolation.
{: .page-summary }

Full-frequency GW needs the dynamic screened interaction $W^c_\bq(\omega) = W_\bq(\omega) - V_\bq$ across the excitation spectrum, yet evaluating and storing an $N_\mu \times N_\mu$ matrix on hundreds of real frequencies is prohibitive in memory and runtime. Fitting each $(\mu,\nu)$ matrix entry independently is no remedy: elementwise pole fits break the low-rank structure of $W^c_\bq$ and can violate causality with unphysical gain. LORRAX instead builds a shared-pole model by **tangential** interpolation: rather than matching every entry of $W^c_\bq(z)$ at every frequency (which multiplies the pole count by $N_\mu$), it matches only how $W^c_\bq(z)$ acts along a small set of dominant singular directions $Q_a$ at 18–40 complex probe frequencies—anchored by exact moments $M_1, M_3$—condensing millions of RPA transitions into at most $N_\mu$ shared real poles used by every matrix entry at once. The construction guarantees physical **passivity**—real poles $\Omega_{j\bq}$ paired with positive semidefinite residue matrices $b_{j\bq}b^\dagger_{j\bq} \succeq 0$—ensuring causal response and non-negative absorption everywhere. Because every entry shares these real poles, the Fourier transform to real time $W^c_\bq(t)$ is exact and analytic, letting LORRAX evaluate $\Sigma^c(\omega)$ straight on the real axis without Padé fitting or analytic continuation.

## Shared real-pole representation {: #model-form }

From the [resolvent form of $W$](w-structure.md#transfer), summing the RPA Dyson series over the $2N_t$ active particle–hole transitions writes $W^c_\bq(z) = \phi(z - H_\bq)^{-1}\sigma\phi^\dagger$, where $H_\bq$ is the $2N_t \times 2N_t$ particle–hole Hamiltonian, $\sigma$ holds the transition occupation differences $f_{m\bk} - f_{n\bk+\bq}$, and $\phi$ maps each bare transition to its bare Coulomb potential on the $N_\mu$ ISDF points. Under time-reversal symmetry, resonant and antiresonant branches share factor vectors $b_{j\bq}(\mu)$, reducing $W^c_\bq$ to $K_\bq \le N_\mu$ real positive poles per irreducible $\bq$:

$$
W^c_\bq(\mu,\nu;z) = \sum_{j=1}^{K_\bq} b_{j\bq}(\mu)b^*_{j\bq}(\nu)\left[\frac{1}{z-\Omega_{j\bq}} - \frac{1}{z+\Omega_{j\bq}}\right].
$$

Poles carry no intrinsic width because $\eta$ enters once inside $\Sigma$. Setting $z=0$ yields static $W^c_\bq(0) = -\sum_j 2b_{j\bq}b^\dagger_{j\bq}/\Omega_{j\bq}$, and transforming to real time gives an even kernel:

$$
W^c_\bq(\mu,\nu;t) = -i\sum_{j=1}^{K_\bq} b_{j\bq}(\mu)b^*_{j\bq}(\nu)\,e^{-i\Omega_{j\bq}|t|}.
$$

Because $\Sigma^c(\omega)$ weights poles by $1/(\omega - E \mp \Omega \pm i\eta)$, transitions closer than $\eta$ merge into one effective weight; rational approximation off the real axis converges geometrically in pole count independent of $N_t$ [5].

## Hermitian Loewner–Hermite tangential interpolation {: #loewner }

In $s = z^2$, Casida's $N_t \times N_t$ Hermitian matrix $C_\bq = \Delta^{1/2}(\Delta + 2K)\Delta^{1/2}$ (built from bare transition energies $\Delta$ and bare exchange kernel $K$) writes $W^c_\bq(s) = F^\dagger(s - C_\bq)^{-1}F$ with $F = \sqrt{2}\Delta^{1/2}\phi^\dagger$ [1, 2]. Direct diagonalization is impossible for $N_t \sim 10^6$, yet probing $W^c_\bq(s)$ takes one $N_\mu\times N_\mu$ Dyson solve and yields $\partial_s W^c_\bq(s) = W_\bq(s)[\partial_s\chi^0_\bq(s)]W_\bq(s)$ for free.

The Loewner framework [3, 4] projects $C_\bq$ onto implicit resolvent vectors $U_a = (s_a - C_\bq)^{-1}FQ_a$ along dominant singular directions $Q_a$ at each support $s_a = z_a^2$. Its two compact Loewner matrices—the Gram (Pick) matrix $\mathbb{G}_{ab} = U_a^\dagger U_b$ of inner products and the projected Hamiltonian $\mathbb{H}_{ab} = U_a^\dagger C_\bq U_b$—never build $C_\bq$ or $U_a$ explicitly; conjugate symmetry $W^c(\bar{s}) = W^c(s)^\dagger$ pairs each right probe $(s_b, Q_b)$ with $(\bar{s}_a, Q_a^\dagger)$ and expresses both matrices straight from divided differences of the $N_\mu \times N_\mu$ probes [3, 6]:

$$
\mathbb{G}_{ab} = \frac{Q_a^\dagger\big[W^c(s_a)^\dagger - W^c(s_b)\big]Q_b}{s_b - \bar{s}_a},
\qquad
\mathbb{H}_{ab} = s_b\mathbb{G}_{ab} - Q_a^\dagger W^c(s_a)^\dagger Q_b.
$$

On the imaginary axis ($s_a \in \mathbb{R}_-$), diagonal blocks become Hermite derivatives $\mathbb{G}_{aa} = -Q_a^\dagger\partial_s W^c(s_a)Q_a$, matching values and slopes tangentially along $Q_a$.

Finite supports alone lose high-energy weight and underestimate the $f$-sum rule. Adding a support at $s=\infty$ ($U_\infty = FQ_\infty$) restores exact asymptotics from band-summed moments $2M_1 = V_\bq X_2 V_\bq$ and $2M_3 = V_\bq X_4 V_\bq + V_\bq X_2 V_\bq X_2 V_\bq$:

$$
\begin{aligned}
\mathbb{G}_{\infty b} &= Q_\infty^\dagger W^c(s_b)Q_b, &
\mathbb{H}_{\infty b} &= s_b\mathbb{G}_{\infty b} - 2(M_1 Q_\infty)^\dagger Q_b, \\
\mathbb{G}_{\infty\infty} &= 2Q_\infty^\dagger M_1 Q_\infty, &
\mathbb{H}_{\infty\infty} &= 2Q_\infty^\dagger M_3 Q_\infty.
\end{aligned}
$$

Bare exchange cancels from $M_1$ and enters $M_3$ via the positive semidefinite depolarization term $V_\bq X_2 V_\bq X_2 V_\bq$. Diagonalizing this small Hermitian pencil yields the poles and factor vectors:

$$
\mathbb{H}x_j = \Omega_j^2\mathbb{G}x_j, \qquad
x_j^\dagger\mathbb{G}x_k = \delta_{jk}, \qquad
\sqrt{2\Omega_j}\,b_j = \sum_a W^c(s_a)Q_a x_{j,a}.
$$

Because this eigenproblem is Rayleigh–Ritz projection on a rational Krylov space (a matrix form of rational Gauss quadrature [5]), it requires no iterative optimization and guarantees exact tangential interpolation $W_r(s_a)Q_a = W^c(s_a)Q_a$, real poles in $[\Omega_{\min}^2,\Omega_{\max}^2]$, positive semidefinite residues $b_j b_j^\dagger$, and exact moments.

<span id="pen-ordered"></span>**Broken time-reversal symmetry.** Without TRS, LORRAX forms a linear Loewner pencil in $z$ with indefinite metric $\mathbb{G} = U^\dagger\sigma U$, pairing $(z,\bar{z})$ with $(-z,-\bar{z})$ from $-\bq$ and moments $M_0$–$M_3$. Each $\bq$ stores positive poles while $-\bq$ supplies the negative branch, enforcing reciprocity $W^c_\bq(z) = W^c_{-\bq}(-z)^{\mathsf T}$ automatically:

$$
W^c_\bq(z) = \sum_{j\in\bq}\frac{b_j b_j^\dagger}{z-\Omega_j} - \sum_{k\in-\bq}\frac{\bar{b}_k b_k^{\mathsf T}}{z+\Omega_k}.
$$

## Support placement, reduction, and verification {: #sup-line }

One shared support set serves all irreducible $\bq$, fixed by the eigenvalues, `sigma_omega_range`, $E_F$, and $\eta$ (Fig. 1; omitting $z=0$ so $W^c(0)$ emerges from the poles). A line $z_a = \omega_a + ih$ ($h \ge 4\eta$) places sites at quantiles of the $\eta$-broadened $\Sigma$-crossing density $g(\omega)^{1/2}$, paired with a geometric imaginary ladder $iu_a$ up to $\omega_{\mathrm{pl}}$ (18–40 samples, four held for validation). Widening `sigma_omega_range` lengthens this line and raises $(\omega_{\max}-\omega_{\min})/\eta$, increasing screening and $\Sigma$ cost ([time–frequency transforms](time-frequency.md#sampling-count)).

<figure class="flowchart" markdown>
[![Supports of the tangential W model](../assets/figures/theory-tangential-supports.png)](../assets/figures/theory-tangential-supports.png)
<figcaption markdown="span"><strong>Fig. 1.</strong> Si supports ($4^3$ $\bk$ grid, $\eta=0.25$ eV): (a) filled circles enter the pencil, open circles are held checks; (b) line sites partition $g^{1/2}$.</figcaption>
</figure>

Each solve yields multiplet-closed probe blocks $Q_a$: right singular vectors on the line, eigenvectors of $-\mathrm{Re}\,W^c(iu_a)$ on the imaginary ladder, and eigenvectors of $M_1$ at infinity (Fig. G9).

<figure class="flowchart" markdown>
[![Tangential W model assembly](../assets/figures/g9.png)](../assets/figures/g9.png)
<figcaption markdown="span"><strong>Fig. G9.</strong> Model build: sample $W^c, \partial_s W^c$ (1), form $(\mathbb{H},\mathbb{G})$ with $M_1, M_3$ (2), whiten and diagonalize into $(\Omega_{j\bq}, b_{j\bq})$ (3).</figcaption>
</figure>

<span id="ritz"></span><span id="ritz-count"></span>LORRAX truncates redundant directions of the Gram matrix (retaining at most $K_\bq \le N_\mu$ modes), whitens $\mathbb{G}$, and diagonalizes the reduced pencil. Against exact contour deformation on Si, $K_\bq \le N_\mu$ achieves ~5 meV QP RMS error, falling to 0.80 meV at $1.8N_\mu$. Before $\Sigma$ starts, automated gates verify Gram positivity, passivity $0 \preceq -\mathrm{Re}[V_\bq^{-1/2}W^c_\bq(i\eta)V_\bq^{-1/2}] \preceq I$, high-frequency moments, and reciprocity; accuracy tiers are set via `[expert] sigma_w_accuracy` (`"production"`, `"optical"` via `sigma_w_qp_window_ev`, `"relaxed"`).

## Complex-time χ⁰ response bank and Σ synthesis {: #sig-synth }

Within each $\Sigma$ window ([time–frequency transforms](time-frequency.md#windows)), LORRAX synthesizes $W^c_\bq(\pm t_\ell)$ across active poles $j\in P$ via one $O(N_\mu^2|P|)$ multiply and contracts with $G^{\gtrless}_\bR(\pm t_\ell)$ once per node (Fig. G9b):

$$
\begin{aligned}
W^c_\bq(\mu,\nu;\pm t_\ell) &= -i\sum_{j\in P} b_{j\bq}(\mu)b^*_{j\bq}(\nu)e^{-i\Omega_{j\bq}t_\ell}, \\
\Sigma^c_\bR(\br_\mu,\br_\nu;\pm t_\ell) &= i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;\pm t_\ell)W^c_\bR(\mu,\nu;\pm t_\ell).
\end{aligned}
$$

Fusing all $K_\bq$ poles per node keeps FFT work independent of pole count, scaling only with the minimax nodes set by $(\omega_{\max}-\omega_{\min})/\eta$.

<figure class="flowchart" markdown>
[![Tangential W in the self-energy](../assets/figures/g9b.png)](../assets/figures/g9b.png)
<figcaption markdown="span"><strong>Fig. G9b.</strong> Evaluating $\Sigma$: synthesize $W^c_\bq(\pm t_\ell)$ per node, multiply with $G^{\gtrless}$ in $\bR$, fold to frequency, and save $W_\bq(0)$ for BSE.</figcaption>
</figure>

<span id="bank-times"></span><span id="bank-accuracy"></span>To evaluate $\chi^0_\bq(z_a)$ and $\partial_s\chi^0_\bq(z_a)$ in a single pass, LORRAX constructs one shared complex-time response bank ($\mathrm{Re}\,t_i \ge 0$, [time–frequency transforms](time-frequency.md#response)) fitting $1/(\Delta-p)$ and $1/(\Delta-p)^2$ simultaneously across all transitions. Every support is certified to $10^{-8}$ ($10^{-7}$ in `"relaxed"` mode) under bounded quadrature weights. If an unusually wide frequency line fails certification at high aspect ratio, narrow `sigma_omega_range` or raise the line height via `[expert] sigma_w_support_sites_ev`.

## Configuration and outputs {: #keys }

Enable tangential screening in `[gw]` of `lorrax.in` ([GW keywords](../drivers/gw/keywords.md#frequency_dependence)); one-shot models reuse under `restart = "auto"`:

```toml
[gw]
calculation = "g0w0"
frequency_dependence = "tangential"
sigma_omega_range = [-10.0, 10.0]
```

One-shot insulating runs (`write_restart_tensors = true`) add a static solve storing `W0_qmunu` and [`W0_lr`](w-range-splitting.md#writers) in `tmp/interactions.h5` for fine-grid BSE, whereas QSGW and 4c runs reconstruct $V_\bq + W^c_\bq(0)$ directly from the poles. Screening outputs live under `tmp/screening/`:

<div class="file-list" markdown>

`tmp/screening/model.h5`
:   Shared-pole model ($\sqrt{2\Omega_{j\bq}}\,b_{j\bq}(\mu)$, $\Omega^2_{j\bq}$, pole counts `K`, metadata).

`tmp/screening/*_receipt.json`
:   Verification receipts for bank, moments, reduction, and $\bq\to 0$ head.

</div>

Set `[gw] write_poles = true` or `[expert] write_w = true` for optional dumps.

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. M. E. Casida, *Recent Advances in DFT*, Part I (World Scientific, 1995), p. 155.
3. A. C. Antoulas, C. A. Beattie, and S. Gugercin, *Interpolatory Methods for Model Reduction* (SIAM, 2020).
4. A. J. Mayo and A. C. Antoulas, *Linear Algebra Appl.* **425**, 634 (2007).
5. S. Güttel, *GAMM-Mitt.* **36**, 8 (2013).
6. J. Fei, C.-N. Yeh, and E. Gull, *Phys. Rev. Lett.* **126**, 056402 (2021).
