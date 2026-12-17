# Tangential W model

`[gw] frequency_dependence = "tangential"` A compact shared-pole model of $W^c_\bq(\mu,\nu;\omega)$ built by projecting the RPA Hamiltonian onto a small subspace directly from complex-frequency samples—without ever storing an RPA eigenvector.
{: .page-summary }

In the random-phase approximation, the correlation part of the screened interaction $W^c_\bq(z) = W_\bq(z) - V_\bq$ is formally a sum over all neutral excitations $S$ of the RPA Hamiltonian:

$$
\begin{aligned}
W^c_\bq(\br,\br';z) &= \sum_S \mathrm{sgn}(\Omega_{S\bq})\,\frac{b_{S\bq}(\br)\,b^*_{S\bq}(\br')}{z - \Omega_{S\bq}}, \\
b_{S\bq}(\br) &= \int d\br'\,v(\br,\br')\sum_{mn\bk} M_{mn\bk\bq}(\br')\,A^{S\bq}_{mn\bk},
\end{aligned}
$$

where $A^{S\bq}_{mn\bk}$ are the RPA exciton amplitudes and $M_{mn\bk\bq}(\br) = \psi^*_{m\bk}(\br)\psi_{n,\bk+\bq}(\br)$ are the pair densities [1].

Equivalently, written in operator form on the $N_\mu$ ISDF basis, $W^c_\bq(\mu,\nu;z)$ is the resolvent of the $2N_{\mathrm{ph}} \times 2N_{\mathrm{ph}}$ Hermitian RPA Hamiltonian $\mathcal{H}^{\mathrm{RPA}}_\bq$ [2] (with $N_{\mathrm{ph}} = N_c N_v N_k$ particle–hole transitions and $\sigma = \mathrm{diag}(+I, -I)$ separating resonant and antiresonant branches). That resolvent sits between the coupling/readout matrix $C$ (corresponding to $V M$ on the ISDF points) and its adjoint $C^\dagger$: $C^\dagger$ applies a spatial potential on the $N_\mu$ points to all $2N_{\mathrm{ph}}$ transitions, and $C$ reads the screened response back out at the points:

$$
W^c_\bq(z) = \underbrace{C}_{\text{read out at }\br_\mu}\,\underbrace{\big(z\sigma - \mathcal{H}^{\mathrm{RPA}}_\bq\big)^{-1}}_{\text{all } 2N_{\mathrm{ph}} \text{ transitions}}\,\underbrace{C^\dagger}_{\text{apply at }\br_\mu}.
$$

For real materials, $N_{\mathrm{ph}} \sim 10^6$, so we can never form $\mathcal{H}^{\mathrm{RPA}}_\bq$ or hold even a single one of its eigenvectors in memory. Yet evaluating the $N_\mu \times N_\mu$ matrix $W^c_\bq(\mu,\nu;z) = [I - V_\bq\chi^0_\bq(z)]^{-1}V_\bq - V_\bq$ at any complex frequency $z$ away from the real axis takes just one Dyson solve.

## 1. Compressing the RPA Hamiltonian into shared poles {: #model-form }

A plasmon-pole model (`"gn_ppm"`) collapses the entire RPA sum to one pole per matrix element $(\mu,\nu)$. Full-frequency GW needs the true spectral structure, yet evaluating $W^c_\bq(\mu,\nu;\omega)$ across hundreds of real frequencies is prohibitive. The **tangential model** instead builds a **small** compressed Hamiltonian $\tilde{H}$ and overlap matrix $\tilde{S}$:

$$
W^c_\bq(z) = C\big(z\sigma - \mathcal{H}^{\mathrm{RPA}}_\bq\big)^{-1}C^\dagger \;\longrightarrow\; W_r(z) = \tilde{C}\big(z\tilde{S} - \tilde{H}\big)^{-1}\tilde{C}^\dagger.
$$

Solving the small generalized eigenproblem $\tilde{H}_\bq B_p = \Omega_{p\bq}\,\tilde{S}_\bq B_p$ directly yields a compact set of **shared real poles** with outer-product residues $b_{p\bq}b^\dagger_{p\bq}$ instead of full $N_\mu \times N_\mu$ matrices:

$$
W^c_\bq(\mu,\nu;z) \approx \sum_{p=1}^{K_\bq} b_{p\bq}(\mu)\,b^*_{p\bq}(\nu)\left[\frac{1}{z-\Omega_{p\bq}} - \frac{1}{z+\Omega_{p\bq}}\right]
$$

under time-reversal symmetry (when magnetism breaks time-reversal symmetry, poles enter individually with signed residues $\mathrm{sgn}(\Omega_{p\bq})$ as in the RPA Lehmann sum above). Because $W^c_\bq(z)$ maps an $N_\mu$-dimensional space to itself and rational interpolation off the real axis converges geometrically in a fixed number of complex frequencies (independent of $N_{\mathrm{ph}}$), the number of poles needed for ~5 meV accuracy scales only with the ISDF basis size ($K_\bq \approx N_\mu$), never with the millions of particle–hole transitions $2N_{\mathrm{ph}}$. Storing one vector $b_{p\bq}$ per pole cuts memory dramatically, guarantees physical **passivity** (real poles $\Omega_{p\bq}$ and positive semidefinite residues $b_{p\bq}b^\dagger_{p\bq} \succeq 0$, analogous to passive causal rational interpolation [6]), and recovers static screening at $z = 0$.

## 2. Building $(\tilde{H}, \tilde{S})$ from spatial test potentials {: #loewner }

Our goal is a compressed representation of $\mathcal{H} = \mathcal{H}^{\mathrm{RPA}}_\bq$ (its action on the ISDF channels) without ever forming a vector of length $2N_{\mathrm{ph}}$. Naively, one might try to build this compressed basis out of the eigenvectors $A^{S\bq}_{mn\bk}$ in the particle–hole space; sampling directly on the $N_\mu$ ISDF basis is vastly cheaper because $N_\mu \ll N_{\mathrm{ph}}$.

Pick a small set of complex frequencies $z_j$ and, at each $z_j$, a few **spatial test potentials** $q_j(\mu)$ (vectors defined on the $N_\mu$ ISDF basis—specifically the dominant singular vectors of each sampled $N_\mu \times N_\mu$ matrix $W^c_\bq(z_j)$). Applying $q_j$ at frequency $z_j$ formally excites an implicit state in the $2N_{\mathrm{ph}}$-dimensional transition space:

$$
|\phi_j\rangle = (z_j\sigma - \mathcal{H})^{-1}C^\dagger q_j,
\qquad
\langle\phi_i| = q_i^\dagger C\,(\bar{z}_i\sigma - \mathcal{H})^{-1}.
$$

Choosing the left states at the conjugate frequencies $\bar{z}_i$ with $q_i^\dagger$ (**Hermitian intertwining**) makes the projected matrices strictly Hermitian from the start.

To write the Ritz eigenproblem of $\mathcal{H}$ in this basis, we need the **overlap matrix** $\tilde{S}_{ij} = \langle\phi_i|\sigma|\phi_j\rangle$ and the **compressed Hamiltonian** $\tilde{H}_{ij} = \langle\phi_i|\mathcal{H}|\phi_j\rangle$. Although $|\phi_j\rangle$ lives in the full $2N_{\mathrm{ph}}$-dimensional space we can never store, the **Loewner resolvent identity** [3, 4],

$$
(\bar{z}_i\sigma - \mathcal{H})^{-1}\,\sigma\,(z_j\sigma - \mathcal{H})^{-1} = \frac{(\bar{z}_i\sigma - \mathcal{H})^{-1} - (z_j\sigma - \mathcal{H})^{-1}}{z_j - \bar{z}_i},
$$

combined with Hermitian symmetry $W^c(\bar{z}_i) = W^c(z_i)^\dagger$, expresses both matrices purely as **divided differences of the $N_\mu \times N_\mu$ samples $W^c_\bq(z_j)$**:

$$
\begin{aligned}
\tilde{S}_{ij} = \langle\phi_i|\sigma|\phi_j\rangle &= \frac{q_i^\dagger\big[W^c(z_i)^\dagger - W^c(z_j)\big]q_j}{z_j - \bar{z}_i}, \\[6pt]
\tilde{H}_{ij} = \langle\phi_i|\mathcal{H}|\phi_j\rangle &= \frac{q_i^\dagger\big[\bar{z}_i W^c(z_i)^\dagger - z_j W^c(z_j)\big]q_j}{z_j - \bar{z}_i}.
\end{aligned}
$$

The compressed readout columns are simply the screened responses to those test potentials, $\tilde{C}_{:,j} = C|\phi_j\rangle = W^c(z_j)\,q_j$. Notice three consequences:

- **No RPA eigenvectors are ever formed:** the exact overlap $\tilde{S}$ and compressed Hamiltonian $\tilde{H}$ come solely from divided differences of a few tens of $N_\mu \times N_\mu$ Dyson solves.
- **Why "tangential":** matching every entry of $W^c_\bq(z)$ at every frequency would multiply the subspace size by $N_\mu$ per sample; matching only the action on a few dominant spatial test potentials $q_j$ keeps $(\tilde{H}, \tilde{S})$ compact.
- **Exact interpolation, not a nonlinear fit:** by construction, $W_r(z) = \tilde{C}(z\tilde{S} - \tilde{H})^{-1}\tilde{C}^\dagger$ reproduces $W^c_\bq$ **exactly** at every sampled frequency along every test potential ($W_r(z_j)q_j = W^c_\bq(z_j)q_j$), and solving $\tilde{H}_\bq B_p = \Omega_{p\bq}\,\tilde{S}_\bq B_p$ yields the Ritz poles $\Omega_{p\bq}$ and residue vectors $b_{p\bq} = \tilde{C} B_p$ directly [5].

<span id="pen-ordered"></span>Under time-reversal symmetry, pairing $+z$ and $-z$ (working in $s = z^2$) combines each $\pm\Omega_{p\bq}$ pair into positive-residue poles $2\Omega_{p\bq} b_{p\bq} b_{p\bq}^\dagger / (s - \Omega_{p\bq}^2)$, making $\tilde{S}_\bq \succ 0$ strictly positive definite so standard whitening yields even $\pm\Omega_{p\bq}$ pole pairs anchored by the even high-frequency moments $M_1, M_3$. When magnetism breaks time-reversal symmetry ([symmetry](symmetry.md#sym-trs)), $+z$ and $-z$ no longer pair at a single $\bq$: poles enter individually with signed residues $\mathrm{sgn}(\Omega_{p\bq})$ as in the RPA Lehmann sum above, and the indefinite metric $\tilde{S}_\bq$ is reduced via an ordered Schur-complement solve pairing $+\bq$ and $-\bq$ with the odd high-frequency moments $M_0, M_2$, preserving exact reciprocity $W^c_\bq(z) = W^c_{-\bq}(-z)^{\mathsf T}$.

*(The exact same resolvent construction extends beyond RPA: replacing $\mathcal{H}^{\mathrm{RPA}}_\bq \to \mathcal{H}^{\mathrm{BSE}}_\bq$ sums electron–hole ladder diagrams in $W$ for $\mathrm{QSG}\hat{W}$—see [Ladder vertex corrections](ladder-w.md) and [Quasiparticle self-consistency](qsgw.md).)*

## 3. Using the shared poles in Σᶜ(ω) {: #sig-synth }

This shared-pole expansion feeds directly into the mixed time–frequency transforms on the [Time–frequency transforms](time-frequency.md#windows) page. On the **real time axis**, $W^c_\bq(\mu,\nu;t)$ is a sum of exponentials just like $G(t)$:

$$
W^c_\bq(\mu,\nu;t) = -i\sum_{p=1}^{K_\bq} b_{p\bq}(\mu)\,b^*_{p\bq}(\nu)\,e^{-i\Omega_{p\bq}|t|}
$$

(under TRS; on broken-TRS crystals, positive and negative poles separate cleanly onto the $t > 0$ and $t < 0$ branches). LORRAX can therefore partition the poles into low- and high-energy subspaces, evaluate $\Sigma^c_\bR(\br_\mu,\br_\nu;t) = i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t)$ one time node at a time, and transform straight onto the real frequency axis at $O(N^3)$ cost (Fig. G9b).

<figure class="flowchart" markdown>
[![Tangential W in the self-energy](../assets/figures/g9b.png)](../assets/figures/g9b.png)
<figcaption markdown="span"><strong>Fig. G9b.</strong> Evaluating $\Sigma^c(\omega)$ from shared poles: build $W^c_\bq(\mu,\nu;t)$ per time node, multiply with $G^{\gtrless}$ in $\bR$, transform to real frequency, and archive $W_\bq(0)$ for BSE.</figcaption>
</figure>

## 4. Implementation details {: #sup-line }

<span id="bank-times"></span><span id="bank-accuracy"></span><span id="ritz"></span><span id="ritz-count"></span>To sample $W^c_\bq(z)$ smoothly away from the real-axis poles, LORRAX uses a single shared set of 18–40 complex frequencies for all irreducible $\bq$: a horizontal line $z = \omega + ih$ ($h \ge \max(2.6\;\text{eV},\;4\eta)$) spaced according to the joint density of states $J_{\mathrm{dos}}(E_c - E_v)$ across the requested energy range, together with a handful of log-spaced points on the imaginary axis (Fig. 1). A dedicated time–frequency transform chooses one shared set of complex time nodes that evaluates $\chi^0_\bq(z_j)$ at all frequencies in Fig. 1 in a single pass (certified to $10^{-8}$, or $10^{-7}$ in `"relaxed"` mode).

<figure class="flowchart" markdown>
[![Complex frequency sampling plane for the tangential W model](../assets/figures/theory-tangential-plane.png)](../assets/figures/theory-tangential-plane.png)
<figcaption markdown="span"><strong>Fig. 1.</strong> Complex frequency samples of $W^c_\bq(z)$ (Si): a horizontal line $z = \omega + ih$ above the real-axis poles, a few log-spaced points on the imaginary axis, and exact $z \to \infty$ high-frequency moments.</figcaption>
</figure>

??? note "Practical refinements: coinciding points, moments at infinity, truncation, and checks"
    - **Coinciding left and right frequencies:** On the imaginary axis in the paired variable $s = z^2$ (where $s_i = -\omega_i^2$ is real so $\bar{s}_i = s_i$), the divided difference smoothly becomes the Hermite derivative limit $-q_i^\dagger [\partial_s W^c(s_i)] q_i$, matching both value and slope tangentially.
    - **High-frequency asymptotics ($z \to \infty$) and Stieltjes passivity:** Finite samples alone can miss distant spectral weight and underestimate the $f$-sum rule, so LORRAX appends a support at $z \to \infty$ anchored by exact high-frequency moments computed directly from band sums. Under time-reversal symmetry, $W^c_\bq(z) = M_1/z^2 + M_3/z^4 + \cdots$ with $M_{2k-1} = 2\sum_{\Omega_{S\bq}>0}\Omega_{S\bq}^{2k-1}\,b_{S\bq}b_{S\bq}^\dagger$, and $-W^c_\bq(s)$ is a matrix Stieltjes function of $-s$ satisfying $W^c_\bq(i\omega) \preceq 0$ and $\partial_s W^c_\bq(s) \preceq 0$ for all $s < 0$. When magnetism breaks time-reversal symmetry, the odd moments $M_0, M_2$ enter alongside $M_1, M_3$ inside the ordered Schur-complement pencil.
    - **Subspace truncation and verification:** LORRAX drops near-zero redundant directions of $\tilde{S}$ (retaining at most $K_\bq \le N_\mu$ modes), whitens $\tilde{S}$ (or runs the ordered Schur-complement solve without TRS), and solves the compressed eigenproblem (Fig. G9). Automated gates verify passivity, moments, and reciprocity before $\Sigma$ starts (`[expert] sigma_w_accuracy` selects `"production"`, `"optical"`, or `"relaxed"`). Against exact contour deformation on Si, $K_\bq \le N_\mu$ reaches ~5 meV QP RMS error (0.80 meV at $1.8 N_\mu$).

    <figure class="flowchart" markdown>
    [![Tangential W model assembly](../assets/figures/g9.png)](../assets/figures/g9.png)
    <figcaption markdown="span"><strong>Fig. G9.</strong> Model build: sample $W^c$ at complex frequencies (1), assemble $(\tilde{H}, \tilde{S})$ with $z \to \infty$ moments (2), and whiten/diagonalize into $(\Omega_{p\bq}, b_{p\bq})$ (3).</figcaption>
    </figure>

## Configuration and outputs {: #keys }

Select full-frequency screening with `[gw] frequency_dependence = "tangential"` (with optional `sigma_omega_range` defaulting to the requested QP bands $\pm 2\;\text{eV}$; [GW keywords](../drivers/gw/keywords.md#frequency_dependence)). One-shot models reuse automatically under `restart = "auto"` from `tmp/screening/` (`model.h5` and `*_receipt.json`; optional dumps via `[gw] write_poles = true` or `[expert] write_w = true`), while insulating runs archive `W0_qmunu` and [`W0_lr`](w-range-splitting.md#writers) in `tmp/interactions.h5` for fine-grid BSE ([GW files](../drivers/gw/files.md)).

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. M. E. Casida, *Recent Advances in DFT*, Part I (World Scientific, 1995), p. 155.
3. A. C. Antoulas, C. A. Beattie, and S. Gugercin, *Interpolatory Methods for Model Reduction* (SIAM, 2020).
4. A. J. Mayo and A. C. Antoulas, *Linear Algebra Appl.* **425**, 634 (2007).
5. S. Güttel, *GAMM-Mitt.* **36**, 8 (2013).
6. J. Fei, C.-N. Yeh, and E. Gull, *Phys. Rev. Lett.* **126**, 056402 (2021).
