# Tangential W model

`[gw] frequency_dependence = "tangential"` A compact shared-pole model of $W^c(\omega)$ built by projecting the RPA Hamiltonian onto a small subspace directly from complex-frequency samples—without ever storing an RPA eigenvector.
{: .page-summary }

In the random-phase approximation, the correlation part of the screened interaction $W^c_\bq(z) = W_\bq(z) - V_\bq$ is formally a sum over all neutral excitations $S$ of the RPA Hamiltonian $H^{\mathrm{RPA}}_\bq$:

$$
W^c_\bq(\br,\br';z) = \sum_S \mathrm{sgn}(\Omega_{S\bq})\,\frac{b_{S\bq}(\br)\,b^*_{S\bq}(\br')}{z - \Omega_{S\bq}},
\qquad
b_{S\bq}(\br) = \sum_{mn\bk} A^{S\bq}_{mn\bk}\int d\br'\,v(\br,\br')\,M_{mn\bk\bq}(\br'),
$$

where $A^{S\bq}_{mn\bk}$ are the RPA exciton amplitudes and $M_{mn\bk\bq}(\br) = \psi^*_{m\bk}(\br)\psi_{n,\bk+\bq}(\br)$ are the pair densities.

Equivalently, written in operator form on the $N_\mu$ ISDF points (see [Analytic structure of W](w-structure.md#resolvent)), $W^c_\bq(z)$ is the resolvent of the giant $2N_t \times 2N_t$ RPA Hamiltonian $H^{\mathrm{RPA}}_\bq$ sandwiched between two $N_\mu$-channel matrices—$B$ applying a potential at the interpolation points to all $2N_t$ particle–hole transitions, and $A$ reading the response back out at the points:

$$
W^c_\bq(z) = \underbrace{A}_{\text{read out}}\,\underbrace{\big(zI - H^{\mathrm{RPA}}_\bq\big)^{-1}}_{\text{all } 2N_t \text{ transitions}}\,\underbrace{B}_{\text{apply}}.
$$

For real materials, $N_t \sim 10^6$, so we can never form $H^{\mathrm{RPA}}_\bq$ or keep even a single one of its eigenvectors in memory. Yet evaluating the $N_\mu \times N_\mu$ matrix $W^c_\bq(z) = [I - V_\bq\chi^0_\bq(z)]^{-1}V_\bq - V_\bq$ at any complex frequency $z$ away from the real axis takes just one Dyson solve.

## 1. The goal: Ritz poles of a compressed RPA Hamiltonian {: #model-form }

A plasmon-pole model (`"gn_ppm"`) replaces the entire RPA sum with one pole per matrix element $(\mu,\nu)$. Full-frequency GW needs the true spectral structure, yet evaluating $W^c_\bq(\omega)$ across hundreds of real frequencies is prohibitive. The **tangential model** instead finds a **small** projected Hamiltonian and overlap matrix $(\tilde{H}, \tilde{S})$ acting on a compact subspace of size $K_\bq \le N_\mu$,

$$
W^c_\bq(z) = A\big(zI - H^{\mathrm{RPA}}_\bq\big)^{-1}B \;\longrightarrow\; W_r(z) = \tilde{A}\big(z\tilde{S} - \tilde{H}\big)^{-1}\tilde{B},
$$

whose generalized eigenpairs give a small set of **shared real poles**—like pseudobands for the RPA exciton sum—with outer-product residues $b_{j\bq}b^\dagger_{j\bq}$ instead of full $N_\mu \times N_\mu$ matrices:

$$
W^c_\bq(\mu,\nu;z) \approx \sum_{j=1}^{K_\bq} b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\left[\frac{1}{z-\Omega_{j\bq}} - \frac{1}{z+\Omega_{j\bq}}\right].
$$

Storing one vector $b_{j\bq}$ per pole instead of a matrix cuts memory dramatically, guarantees physical **passivity** (real poles $\Omega_{j\bq}$ and positive semidefinite residues $b_{j\bq}b^\dagger_{j\bq} \succeq 0$), recovers static screening at $z = 0$, and transforms analytically to real time as a sum of exponentials just like $G(t)$:

$$
W^c_\bq(\mu,\nu;t) = -i\sum_{j=1}^{K_\bq} b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\,e^{-i\Omega_{j\bq}|t|}.
$$

That analytic real-time form lets LORRAX split $W^c$ into low- and high-energy windows and evaluate $\Sigma^c(\omega)$ directly on the real frequency axis ([time–frequency transforms](time-frequency.md#windows)).

## 2. Tangential sampling and the Loewner matrices {: #loewner }

How do we build the compressed Hamiltonian $\tilde{H}$ and overlap matrix $\tilde{S}$ for $H = H^{\mathrm{RPA}}_\bq$ without ever forming a vector of length $2N_t$?

Choose a small set of complex probe frequencies $\lambda_j$ paired with right probe directions $r_j$ (small blocks of vectors in $\mathbb{C}^{N_\mu}$), and similarly left frequencies $\xi_i$ with left directions $\ell_i$. Formally, each probe defines a resolvent vector in the giant $2N_t$-dimensional transition space:

$$
u_j = (\lambda_j I - H)^{-1} B\,r_j,
\qquad
\tilde{u}_i = \ell_i\, A\,(\xi_i I - H)^{-1}.
$$

To compute the Ritz eigenpairs of $H$ on this subspace, we need only the **overlap matrix** $\tilde{S}_{ij} = \tilde{u}_i u_j$ and the **projected Hamiltonian** $\tilde{H}_{ij} = \tilde{u}_i H u_j$. At first glance, evaluating them looks impossible because $u_j$ and $\tilde{u}_i$ live in the giant $2N_t$-dimensional space we can never hold in memory.

The key identity of the **Loewner framework** [3, 4] resolves this completely. Applying the resolvent identity

$$
(\xi_i I - H)^{-1}(\lambda_j I - H)^{-1} = -\frac{(\xi_i I - H)^{-1} - (\lambda_j I - H)^{-1}}{\xi_i - \lambda_j}
$$

between $\ell_i A$ on the left and $B r_j$ on the right expresses both matrices purely as **divided differences of the $N_\mu \times N_\mu$ samples $W^c(z) = A(zI - H)^{-1}B$**:

$$
\begin{aligned}
\tilde{S}_{ij} = \tilde{u}_i u_j &= -\frac{\ell_i\big[W^c(\xi_i) - W^c(\lambda_j)\big]r_j}{\xi_i - \lambda_j}, \\[6pt]
\tilde{H}_{ij} = \tilde{u}_i H u_j &= -\frac{\ell_i\big[\xi_i W^c(\xi_i) - \lambda_j W^c(\lambda_j)\big]r_j}{\xi_i - \lambda_j}.
\end{aligned}
$$

The projected readout and input matrices are simply the samples themselves: $\tilde{A}_{:,j} = W^c(\lambda_j) r_j$ and $\tilde{B}_{i,:} = \ell_i W^c(\xi_i)$.

Three properties make this construction remarkable:

- **No RPA eigenvectors are ever formed.** We obtain the *exact* overlap matrix $\tilde{S}$ and *exact* projected Hamiltonian $\tilde{H}$ of $H^{\mathrm{RPA}}_\bq$ purely from divided differences of a few tens of $N_\mu \times N_\mu$ Dyson solves.
- **Why "tangential"?** Matching every entry of $W^c_\bq(z)$ at every frequency would multiply the subspace dimension by $N_\mu$ per probe. Probing only along a few dominant singular directions $(r_j, \ell_i)$—*tangentially*—keeps $(\tilde{H}, \tilde{S})$ compact while capturing the active spectral weight.
- **Exact interpolation, not a fit.** There is no nonlinear optimization: by construction, the reduced model $W_r(z) = \tilde{A}(z\tilde{S} - \tilde{H})^{-1}\tilde{B}$ reproduces $W^c_\bq$ **exactly** at every sampled complex frequency along every probed direction ($W_r(\lambda_j)r_j = W^c_\bq(\lambda_j)r_j$ and $\ell_i W_r(\xi_i) = \ell_i W^c_\bq(\xi_i)$). Diagonalizing the small generalized eigenproblem $\tilde{H} x_k = \Omega_k \tilde{S} x_k$ yields the Ritz poles $\Omega_k$ and their residue vectors $b_k = \tilde{A} x_k$ directly [5].

## 3. Hermitian intertwining and frequency placement {: #sup-line }

Because $W^c_\bq(\bar{z}) = W^c_\bq(z)^\dagger$, choosing the left probes as the conjugate mirrors of the right probes—**Hermitian intertwining**, $\xi_i = \bar{\lambda}_i$ and $\ell_i = r_i^\dagger$—makes both $\tilde{S}$ and $\tilde{H}$ strictly Hermitian. Under time-reversal symmetry, pairing $+z$ and $-z$ (working in $s = z^2$) further makes $\tilde{S} \succ 0$ positive definite, guaranteeing that every Ritz pole $\Omega_{j\bq}$ is real and every residue $b_{j\bq}b^\dagger_{j\bq} \succeq 0$ is positive semidefinite (physical passivity).

<span id="pen-ordered"></span>When magnetism breaks time-reversal symmetry, $+z$ and $-z$ no longer pair at a single $\bq$, so the construction works directly in $z$ by pairing conjugate probes across $+\bq$ and $-\bq$. Each $\bq$ stores its positive poles while $-\bq$ supplies the negative branch, preserving exact reciprocity $W^c_\bq(z) = W^c_{-\bq}(-z)^{\mathsf T}$.

### Where we sample $W^c_\bq(z)$

On the real axis, $W^c_\bq(\omega)$ is spiky with dense poles merging into branch cuts; off the real axis it is smooth. LORRAX evaluates $W^c_\bq(z)$ at a single shared set of 18–40 complex frequencies for all irreducible $\bq$: a horizontal line $z = \omega + ih$ ($h \ge 4\eta$) spaced according to the joint density of states $J_{\mathrm{dos}}(\varepsilon_c - \varepsilon_v)$ across the requested energy range, together with a handful of log-spaced points on the imaginary axis:

<figure class="flowchart" markdown>
[![Complex frequency sampling plane for the tangential W model](../assets/figures/theory-tangential-plane.png)](../assets/figures/theory-tangential-plane.png)
<figcaption markdown="span"><strong>Fig. 1.</strong> Complex frequency probes of $W^c_\bq(z)$ (Si): a horizontal line $z = \omega + ih$ above the real-axis poles, a few log-spaced points on the imaginary axis, and exact $z \to \infty$ high-frequency moments.</figcaption>
</figure>

### Practical refinements: coinciding points, moments at infinity, and reduction {: #ritz }

<span id="ritz-count"></span>Two boundary cases complete the construction (Fig. G9):

- **Coinciding left and right frequencies ($\xi_i = \lambda_j$):** For points on the imaginary axis ($\bar{\lambda}_i = \lambda_i$), the divided difference smoothly becomes the Hermite derivative limit $-r_i^\dagger [\partial W^c(\lambda_i)] r_i$, matching both value and slope tangentially.
- **High-frequency asymptotics ($z \to \infty$):** Finite probes alone can miss distant high-energy weight and underestimate the $f$-sum rule, so LORRAX appends one support at $z \to \infty$ anchored by the first two high-frequency moments $M_1, M_3$ ([Analytic structure of W](w-structure.md#positivity)).
- **Subspace truncation and passivity checks:** LORRAX drops near-zero redundant directions of $\tilde{S}$ (retaining at most $K_\bq \le N_\mu$ modes), whitens $\tilde{S}$, and solves the small generalized eigenproblem. Before $\Sigma$ starts, automated gates verify passivity, moments, and reciprocity (`[expert] sigma_w_accuracy` selects `"production"`, `"optical"`, or `"relaxed"`). Against exact contour deformation on Si, $K_\bq \le N_\mu$ reaches ~5 meV QP RMS error (0.80 meV at $1.8 N_\mu$).

<figure class="flowchart" markdown>
[![Tangential W model assembly](../assets/figures/g9.png)](../assets/figures/g9.png)
<figcaption markdown="span"><strong>Fig. G9.</strong> Model build: sample $W^c$ at complex probes (1), assemble $(\tilde{H}, \tilde{S})$ with $z \to \infty$ moments (2), and whiten/diagonalize into $(\Omega_{j\bq}, b_{j\bq})$ (3).</figcaption>
</figure>

## 4. Complex-time χ⁰ bank and Σ synthesis {: #sig-synth }

Within each $\Sigma$ energy window ([time–frequency transforms](time-frequency.md#windows)), LORRAX synthesizes $W^c_\bq(\pm t_\ell)$ over the active poles $j \in P$ via one $O(N_\mu^2|P|)$ multiply and contracts with $G^{\gtrless}_\bR(\pm t_\ell)$ one time node at a time (Fig. G9b):

$$
\begin{aligned}
W^c_\bq(\mu,\nu;\pm t_\ell) &= -i\sum_{j\in P} b_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\,e^{-i\Omega_{j\bq}t_\ell}, \\
\Sigma^c_\bR(\br_\mu,\br_\nu;\pm t_\ell) &= i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;\pm t_\ell)\,W^c_\bR(\mu,\nu;\pm t_\ell).
\end{aligned}
$$

Because all $K_\bq$ poles fuse at each node, lattice FFT work is independent of pole count and scales only with the minimax time nodes set by $(\omega_{\max} - \omega_{\min})/\eta$.

<figure class="flowchart" markdown>
[![Tangential W in the self-energy](../assets/figures/g9b.png)](../assets/figures/g9b.png)
<figcaption markdown="span"><strong>Fig. G9b.</strong> Evaluating $\Sigma^c$: synthesize $W^c_\bq(\pm t_\ell)$ per node, multiply with $G^{\gtrless}$ in $\bR$, fold to frequency, and archive $W_\bq(0)$ for BSE.</figcaption>
</figure>

<span id="bank-times"></span><span id="bank-accuracy"></span>All complex probes $\chi^0_\bq(z_a)$ are evaluated in a single pass using one shared complex-time response bank certified to $10^{-8}$ ($10^{-7}$ in `"relaxed"`). If an unusually wide frequency line fails certification, narrow `sigma_omega_range` or raise the line height via `[expert] sigma_w_support_sites_ev`.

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
