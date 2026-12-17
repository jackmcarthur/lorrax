# Tangential W model

`[gw] frequency_dependence = "tangential"` A compact shared-pole model of $W^c(\omega)$ built by exact tangential interpolation at complex frequencies—like pseudobands for the RPA exciton sum.
{: .page-summary }

In RPA, the correlation part of the screened interaction $W^c_\bq(\omega) = W_\bq(\omega) - V_\bq$ is formally a sum over all neutral excitation (RPA exciton) eigenstates $S$ of the giant particle–hole RPA Hamiltonian $H_\bq$:

$$
W^c_\bq(\mu,\nu;z) = \sum_S A_{S\bq}(\mu)A^*_{S\bq}(\nu)\left[\frac{1}{z-\Omega_{S\bq}} - \frac{1}{z+\Omega_{S\bq}}\right].
$$

A plasmon-pole model (`"gn_ppm"`) replaces that entire sum with one pole per matrix entry $(\mu,\nu)$. Full-frequency GW needs the true spectral structure, yet $H_\bq$ has millions of transitions ($N_t \sim 10^6$) and evaluating $W^c_\bq(\omega)$ every $0.25$ eV over hundreds of eV would take more than a thousand frequencies. The **tangential model** instead compresses millions of RPA eigenstates into a small set of **$K_\bq \le N_\mu$ shared real poles**—like pseudobands for the exciton sum—whose residues are outer products of vectors $b_{j\bq}b^\dagger_{j\bq}$ instead of full $N_\mu \times N_\mu$ matrices. That cuts storage dramatically, guarantees physical **passivity** (real poles and positive semidefinite residues, so no unphysical gain), and gives an analytic time transform $W^c_\bq(t)$ that splits cleanly into low- and high-energy windows on the real axis ([time–frequency transforms](time-frequency.md#windows)).

## 1. Shared real-pole representation {: #model-form }

Under time-reversal symmetry, resonant and antiresonant branches share factor vectors $b_{j\bq}(\mu)$, reducing $W^c_\bq$ to at most $K_\bq \le N_\mu$ positive real poles per irreducible $\bq$:

$$
W^c_\bq(\mu,\nu;z) = \sum_{j=1}^{K_\bq} b_{j\bq}(\mu)b^*_{j\bq}(\nu)\left[\frac{1}{z-\Omega_{j\bq}} - \frac{1}{z+\Omega_{j\bq}}\right].
$$

The poles carry no intrinsic width because the broadening $\eta$ enters once inside $\Sigma^c$. Setting $z = 0$ recovers static screening $W^c_\bq(0) = -\sum_j 2b_{j\bq}b^\dagger_{j\bq}/\Omega_{j\bq}$, and transforming to real time yields a sum of exponentials just like $G(t)$:

$$
W^c_\bq(\mu,\nu;t) = -i\sum_{j=1}^{K_\bq} b_{j\bq}(\mu)b^*_{j\bq}(\nu)\,e^{-i\Omega_{j\bq}|t|}.
$$

Because $\Sigma^c(\omega)$ convolves $W^c$ with broadening $\eta$, RPA transitions closer than $\eta$ merge into a single effective weight; rational approximation off the real axis therefore converges geometrically in pole count, independent of the millions of underlying transitions $N_t$ [5].

## 2. A small Hamiltonian from samples of W {: #loewner }

How do we find the shared poles $\Omega_{j\bq}$ and vectors $b_{j\bq}$ without ever building or diagonalizing $H_\bq$? From the [resolvent form of $W$](w-structure.md#transfer), $W^c_\bq(z) = \phi(z - H_\bq)^{-1}\sigma\phi^\dagger$ is a **transfer function**: apply a potential at the $N_\mu$ points ($\phi^\dagger$), propagate with the giant RPA Hamiltonian $H_\bq$, and read out at the points ($\phi$). We want a *small* projected Hamiltonian with the same frequency response.

On the real axis, $W^c_\bq(\omega)$ is spiky with dense poles merging into branch cuts. Off the real axis, it is smooth—so LORRAX evaluates $W^c_\bq(z)$ at just **18–40 complex probe frequencies** (a horizontal line $z = \omega + ih$ above the real axis, a few log-spaced imaginary-axis points, and exact $z \to \infty$ moments):

<figure class="flowchart" markdown>
[![Complex frequency sampling plane for the tangential W model](../assets/figures/theory-tangential-plane.png)](../assets/figures/theory-tangential-plane.png)
<figcaption markdown="span"><strong>Fig. 1.</strong> Complex frequency probes of $W^c_\bq(z)$ (Si): a horizontal line $z = \omega + ih$ well above the real-axis poles, a few log-spaced points on the imaginary axis, and exact $z \to \infty$ high-frequency moments.</figcaption>
</figure>

In the squared frequency $s = z^2$, Casida's $N_t \times N_t$ Hermitian matrix $C_\bq = \Delta^{1/2}(\Delta + 2K)\Delta^{1/2}$ (from bare transition energies $\Delta$ and bare exchange $K$) writes $W^c_\bq(s) = F^\dagger(s - C_\bq)^{-1}F$ with $F = \sqrt{2}\Delta^{1/2}\phi^\dagger$ [1, 2]. Probing $W^c_\bq(s)$ takes one $N_\mu \times N_\mu$ Dyson solve and also gives the derivative $\partial_s W^c_\bq(s) = W_\bq(s)[\partial_s\chi^0_\bq(s)]W_\bq(s)$ for free.

Now apply a small block of dominant singular directions $Q_a$ at each complex frequency $s_a = z_a^2$. Formally, each probe defines an implicit resolvent vector $U_a = (s_a - C_\bq)^{-1}FQ_a$ in the giant transition space. The key result of the **Loewner framework** [3, 4] is that both the **overlap matrix** $\mathbb{G}_{ab} = U_a^\dagger U_b$ and the **projected Hamiltonian** $\mathbb{H}_{ab} = U_a^\dagger C_\bq U_b$ between these resolvent vectors follow directly from **divided differences** of the $N_\mu \times N_\mu$ samples—neither $C_\bq$ nor $U_a$ is ever formed [3, 6]:

$$
\mathbb{G}_{ab} = \frac{Q_a^\dagger\big[W^c(s_a)^\dagger - W^c(s_b)\big]Q_b}{s_b - \bar{s}_a},
\qquad
\mathbb{H}_{ab} = s_b\mathbb{G}_{ab} - Q_a^\dagger W^c(s_a)^\dagger Q_b.
$$

On the imaginary axis ($s_a \in \mathbb{R}_-$), the diagonal blocks take the derivative limit $\mathbb{G}_{aa} = -Q_a^\dagger\partial_s W^c(s_a)Q_a$, matching both value and slope tangentially along $Q_a$.

Finite probes alone miss the high-frequency tail and underestimate the $f$-sum rule. Appending a support at $s = \infty$ ($U_\infty = FQ_\infty$) locks in exact high-frequency asymptotics from the band-summed moments $2M_1 = V_\bq X_2 V_\bq$ and $2M_3 = V_\bq X_4 V_\bq + V_\bq X_2 V_\bq X_2 V_\bq$:

$$
\begin{aligned}
\mathbb{G}_{\infty b} &= Q_\infty^\dagger W^c(s_b)Q_b, &
\mathbb{H}_{\infty b} &= s_b\mathbb{G}_{\infty b} - 2(M_1 Q_\infty)^\dagger Q_b, \\
\mathbb{G}_{\infty\infty} &= 2Q_\infty^\dagger M_1 Q_\infty, &
\mathbb{H}_{\infty\infty} &= 2Q_\infty^\dagger M_3 Q_\infty.
\end{aligned}
$$

Diagonalizing this small Hermitian generalized eigenproblem gives the shared poles $\Omega_j$ and factor vectors $b_j$:

$$
\mathbb{H}x_j = \Omega_j^2\mathbb{G}x_j, \qquad
x_j^\dagger\mathbb{G}x_k = \delta_{jk}, \qquad
\sqrt{2\Omega_j}\,b_j = \sum_a W^c(s_a)Q_a x_{j,a}.
$$

**This is interpolation, not fitting.** Because it is an exact Rayleigh–Ritz projection on a rational Krylov space [5], there is no nonlinear optimization: the reduced model reproduces $W^c_\bq$ **exactly** at every sampled complex frequency along every probed direction ($W_r(s_a)Q_a = W^c(s_a)Q_a$), guarantees real poles in $[\Omega_{\min}^2, \Omega_{\max}^2]$ and positive semidefinite residues $b_j b_j^\dagger \succeq 0$, and matches the exact moments $M_1, M_3$.

<span id="pen-ordered"></span>**Broken time-reversal symmetry.** On magnetic systems without TRS, LORRAX builds a linear Loewner pencil in $z$ with indefinite metric $\mathbb{G} = U^\dagger\sigma U$, pairing $(z, \bar{z})$ with $(-z, -\bar{z})$ from $-\bq$ and moments $M_0$–$M_3$. Each $\bq$ stores its positive poles while $-\bq$ supplies the negative branch, enforcing reciprocity $W^c_\bq(z) = W^c_{-\bq}(-z)^{\mathsf T}$ automatically:

$$
W^c_\bq(z) = \sum_{j\in\bq}\frac{b_j b_j^\dagger}{z-\Omega_j} - \sum_{k\in-\bq}\frac{\bar{b}_k b_k^{\mathsf T}}{z+\Omega_k}.
$$

## 3. Support placement, reduction, and verification {: #sup-line }

One shared set of 18–40 complex probes serves all irreducible $\bq$, chosen automatically from the eigenvalues, `sigma_omega_range`, $E_F$, and $\eta$ (leaving $z = 0$ out so $W^c(0)$ emerges from the poles, and holding four extra probes for validation). Along the horizontal line $z_a = \omega_a + ih$ ($h \ge 4\eta$), sites sit at quantiles of the $\eta$-broadened $\Sigma$-crossing density $g(\omega)^{1/2}$, paired with a log-spaced imaginary ladder up to $\omega_{\mathrm{pl}}$. Each probe yields multiplet-closed direction blocks $Q_a$ (right singular vectors on the line, eigenvectors of $-\mathrm{Re}\,W^c(iu_a)$ on the imaginary axis, and eigenvectors of $M_1$ at infinity; Fig. G9).

<figure class="flowchart" markdown>
[![Tangential W model assembly](../assets/figures/g9.png)](../assets/figures/g9.png)
<figcaption markdown="span"><strong>Fig. G9.</strong> Building the tangential model: sample $W^c, \partial_s W^c$ (1), assemble $(\mathbb{H}, \mathbb{G})$ with $M_1, M_3$ (2), whiten and diagonalize into $(\Omega_{j\bq}, b_{j\bq})$ (3).</figcaption>
</figure>

<span id="ritz"></span><span id="ritz-count"></span>LORRAX truncates redundant directions of $\mathbb{G}$ (retaining at most $K_\bq \le N_\mu$ modes), whitens $\mathbb{G}$, and solves the reduced pencil. Against exact contour deformation on Si, $K_\bq \le N_\mu$ reaches ~5 meV QP RMS accuracy (0.80 meV at $1.8 N_\mu$). Before $\Sigma$ starts, automated gates verify Gram positivity, passivity $0 \preceq -\mathrm{Re}[V_\bq^{-1/2}W^c_\bq(i\eta)V_\bq^{-1/2}] \preceq I$, high-frequency moments, and reciprocity (`[expert] sigma_w_accuracy` selects `"production"`, `"optical"`, or `"relaxed"`).

## 4. Complex-time χ⁰ bank and Σ synthesis {: #sig-synth }

Within each $\Sigma$ energy window ([time–frequency transforms](time-frequency.md#windows)), LORRAX synthesizes $W^c_\bq(\pm t_\ell)$ over the active poles $j \in P$ in one $O(N_\mu^2|P|)$ matrix product and multiplies with $G^{\gtrless}_\bR(\pm t_\ell)$ one time node at a time (Fig. G9b):

$$
\begin{aligned}
W^c_\bq(\mu,\nu;\pm t_\ell) &= -i\sum_{j\in P} b_{j\bq}(\mu)b^*_{j\bq}(\nu)e^{-i\Omega_{j\bq}t_\ell}, \\
\Sigma^c_\bR(\br_\mu,\br_\nu;\pm t_\ell) &= i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;\pm t_\ell)W^c_\bR(\mu,\nu;\pm t_\ell).
\end{aligned}
$$

Because all $K_\bq$ poles fuse at each time node, lattice FFT work is independent of pole count and scales only with the minimax time nodes set by $(\omega_{\max} - \omega_{\min})/\eta$.

<figure class="flowchart" markdown>
[![Tangential W in the self-energy](../assets/figures/g9b.png)](../assets/figures/g9b.png)
<figcaption markdown="span"><strong>Fig. G9b.</strong> Evaluating $\Sigma^c$: synthesize $W^c_\bq(\pm t_\ell)$ per node, multiply with $G^{\gtrless}$ in $\bR$, fold to frequency, and archive $W_\bq(0)$ for BSE.</figcaption>
</figure>

<span id="bank-times"></span><span id="bank-accuracy"></span>To evaluate $\chi^0_\bq(z_a)$ and $\partial_s\chi^0_\bq(z_a)$ in a single pass, LORRAX builds one shared complex-time response bank ($\mathrm{Re}\,t_i \ge 0$) fitting $1/(\Delta - p)$ and $1/(\Delta - p)^2$ simultaneously across all transitions, certified to $10^{-8}$ ($10^{-7}$ in `"relaxed"`). If an unusually wide frequency line fails certification, narrow `sigma_omega_range` or raise the line height via `[expert] sigma_w_support_sites_ev`.

## Configuration and outputs {: #keys }

Enable tangential screening in `[gw]` of `lorrax.in` ([GW keywords](../drivers/gw/keywords.md#frequency_dependence)); one-shot models reuse under `restart = "auto"`:

```toml
[gw]
calculation          = "g0w0"
frequency_dependence = "tangential"
sigma_omega_range    = [-10.0, 10.0]   # optional; defaults to QP bands +/- 2 eV
```

One-shot insulating runs save `W0_qmunu` and [`W0_lr`](w-range-splitting.md#writers) in `tmp/interactions.h5` for fine-grid BSE, whereas QSGW reconstructs $V_\bq + W^c_\bq(0)$ directly from the poles. Screening caches live in `tmp/screening/` (`model.h5` and `*_receipt.json`; set `[gw] write_poles = true` or `[expert] write_w = true` for optional dumps).

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. M. E. Casida, *Recent Advances in DFT*, Part I (World Scientific, 1995), p. 155.
3. A. C. Antoulas, C. A. Beattie, and S. Gugercin, *Interpolatory Methods for Model Reduction* (SIAM, 2020).
4. A. J. Mayo and A. C. Antoulas, *Linear Algebra Appl.* **425**, 634 (2007).
5. S. Güttel, *GAMM-Mitt.* **36**, 8 (2013).
6. J. Fei, C.-N. Yeh, and E. Gull, *Phys. Rev. Lett.* **126**, 056402 (2021).
