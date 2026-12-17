# Tangential W model

`[gw] frequency_dependence = "tangential"` is LORRAX's $O(N^3)$-scaling full-frequency GW method—a real-axis alternative to $O(N^4)$ contour deformation and plasmon-pole models.
{: .page-summary }

In standard plane-wave GW (such as BerkeleyGW), the correlation part of the screened Coulomb interaction $W^c_\bq(z) = W_\bq(z) - V_\bq$ is built from the Dyson equation. In LORRAX's compact [ISDF](isdf.md) auxiliary basis of size $N_\mu = O(N_{\mathrm{at}})$ (replacing plane waves $\bG, \bG'$), this reads

$$
W^c_\bq(z) = \big[I - V_\bq\,\chi^0_\bq(z)\big]^{-1}V_\bq - V_\bq.
$$

Evaluating $W^c_\bq(z)$ at any single complex frequency $z$ away from the real axis takes just one $N_\mu \times N_\mu$ matrix solve. Computing full-frequency $\Sigma^c(\omega)$ directly on the real axis, however, would require hundreds of solves near the real-axis poles, while exact contour deformation (`"cd"`) scales as $O(N^4)$ because of its explicit residue sum ([frequency treatments](frequency-treatments.md)).

In the random-phase approximation (RPA), $W^c_\bq(z)$ also has an exact spectral representation over all neutral excitations $S$ of the RPA Hamiltonian $H_{\mathrm{RPA}}(\bq)$ [1, 2]:

$$
\begin{aligned}
W^c_\bq(\br,\br';z) &= \sum_S \mathrm{sgn}(\Omega_{S\bq})\,\frac{b_{S\bq}(\br)\,b^*_{S\bq}(\br')}{z - \Omega_{S\bq}}, \\
b_{S\bq}(\br) &= \sqrt{w_x}\int d\br'\,v(\br,\br')\sum_{mn\bk} M_{mn\bk\bq}(\br')\,A^{S\bq}_{mn\bk},
\end{aligned}
$$

where $(m,n)$ runs over all $2N_{\mathrm{ph}} = 2N_c N_v N_k$ particle–hole transitions $(v,c)$ and $(c,v)$, $M_{mn\bk\bq}(\br) = \psi^*_{m\bk}(\br)\psi_{n,\bk+\bq}(\br)$ are the pair densities, and $w_x$ is the spin degeneracy ($2$ for spin-unpolarized spatial orbitals, $1$ for spinors). Here $H_{\mathrm{RPA}}(\bq) = \begin{pmatrix}A(\bq) & B(\bq) \\ B(\bq)^\dagger & A'(\bq)\end{pmatrix} \succ 0$ is the Hermitian $2N_{\mathrm{ph}} \times 2N_{\mathrm{ph}}$ RPA stability matrix whose resonant block is

$$
\big[A(\bq)\big]_{vc\bk,\,v'c'\bk'} = (E_{c,\bk+\bq} - E_{v\bk})\,\delta_{vv'}\delta_{cc'}\delta_{\bk\bk'} + w_x\,V_{vc\bk,\,v'c'\bk'}(\bq),
$$

with bare Coulomb pair integrals $V_{vc\bk,\,v'c'\bk'}(\bq)$ and off-diagonal resonant–antiresonant coupling $B(\bq)$. Its eigenpairs $(\Omega_{S\bq}, A^{S\bq})$ satisfy the generalized eigenproblem $H_{\mathrm{RPA}}(\bq)\,A^{S\bq} = \Omega_{S\bq}\,\sigma\,A^{S\bq}$ with the resonant–antiresonant metric $\sigma = \mathrm{diag}(+I,-I)$ and normalization $(A^{S\bq})^\dagger\sigma A^{S'\bq} = \mathrm{sgn}(\Omega_{S\bq})\,\delta_{SS'}$. This exact form places one real-axis pole at each of the $2N_{\mathrm{ph}} \sim 10^6$ neutral excitations.

For real materials, forming $H_{\mathrm{RPA}}(\bq)$—or holding even a single eigenvector—is prohibitive. Instead, LORRAX constructs a compact approximation of this exact same real-axis pole form, with $K_\bq \ll 2N_{\mathrm{ph}}$ shared poles $\Omega_{p\bq}$ and residue vectors $b_{p\bq}$, directly from a few tens of smooth complex-frequency Dyson solves.

## 1. Compressing $H_{\mathrm{RPA}}(\bq)$ into shared poles {: #model-form }

Unlike a plasmon-pole model (`"gn_ppm"`), which collapses each $(\mu,\nu)$ matrix element to a single pole, full-frequency GW preserves the shared spectral structure across matrix elements. Written in matrix form on the $N_\mu$-dimensional ISDF basis, the exact RPA spectral sum is

$$
W^c_\bq(z) = C\,\big(z\sigma - H_{\mathrm{RPA}}(\bq)\big)^{-1}C^\dagger,
$$

where the $N_\mu \times 2N_{\mathrm{ph}}$ coupling matrix $C$ ($C_{\mu,\,mn\bk\bq} = \sqrt{w_x}\sum_{\mu'} V_\bq(\mu,\mu')M_{mn\bk\bq}(\br_{\mu'})$) reads the particle–hole response out onto the ISDF basis ($b_{S\bq} = C A^{S\bq}$), and $C^\dagger$ applies a spatial potential on the ISDF basis to all $2N_{\mathrm{ph}}$ transitions.

The **tangential model** projects $H_{\mathrm{RPA}}(\bq)$ onto a small subspace, yielding a compressed Hamiltonian $\tilde{H}_\bq$, overlap $\tilde{S}_\bq$, and readout $\tilde{C}$:

$$
W_r(z) = \tilde{C}\,\big(z\tilde{S}_\bq - \tilde{H}_\bq\big)^{-1}\tilde{C}^\dagger.
$$

Solving the small generalized eigenproblem $\tilde{H}_\bq B_p = \Omega_{p\bq}\,\tilde{S}_\bq B_p$ (normalized by $B_p^\dagger\tilde{S}_\bq B_{p'} = \mathrm{sgn}(\Omega_{p\bq})\,\delta_{pp'}$, with $b_{p\bq} = \tilde{C}B_p$) directly produces a compact set of **shared real-axis poles** with rank-1 outer-product residues instead of full $N_\mu \times N_\mu$ matrices:

$$
W^c_\bq(\mu,\nu;z) \approx \sum_{p=1}^{K_\bq} b_{p\bq}(\mu)\,b^*_{p\bq}(\nu)\left[\frac{1}{z-\Omega_{p\bq}} - \frac{1}{z+\Omega_{p\bq}}\right], \qquad \Omega_{p\bq} > 0,
$$

under time-reversal symmetry (when magnetism breaks time-reversal symmetry, positive and negative poles enter individually with signed residues $\mathrm{sgn}(\Omega_{p\bq})$ as in the exact RPA sum). Because $W^c_\bq(z)$ maps an $N_\mu$-dimensional space to itself, accurate screening needs only $K_\bq \lesssim N_\mu$ shared poles rather than $2N_{\mathrm{ph}}$. Storing a single vector $b_{p\bq}$ per pole cuts memory dramatically; together with RPA stability ($H_{\mathrm{RPA}}(\bq) \succ 0 \implies \tilde{H}_\bq \succ 0$), this guarantees strictly real poles $\Omega_{p\bq}$ and positive semidefinite spectral weights $b_{p\bq}b^\dagger_{p\bq} \succeq 0$ (**passivity** [6]).

## 2. Building $(\tilde{H}_\bq, \tilde{S}_\bq)$ from spatial test potentials {: #loewner }

To project $H_{\mathrm{RPA}}(\bq)$ without ever forming a vector of length $2N_{\mathrm{ph}}$, we sample $W^c_\bq(z)$ via the Dyson equation at a few tens of complex frequencies off the real axis. At each sampled frequency, $W^c_\bq(z)$ is dominated by its leading screening modes—its dominant right singular vectors (or eigenvectors on the imaginary axis). Taking these **spatial test potentials** $u_j$ and indexing each frequency–direction pair $(z_j, u_j)$ by $j = 1,\dots,M$ (multiple directions $u_j$ share each complex frequency $z_j$), each pair defines the exact RPA particle–hole response state driven by $u_j$ at frequency $z_j$:

$$
|\phi_j\rangle = \big(z_j\sigma - H_{\mathrm{RPA}}(\bq)\big)^{-1}C^\dagger u_j,
\qquad
\langle\phi_i| = (|\phi_i\rangle)^\dagger = u_i^\dagger C\,\big(\bar{z}_i\sigma - H_{\mathrm{RPA}}(\bq)\big)^{-1}.
$$

Because $H_{\mathrm{RPA}}(\bq)$ and $\sigma$ are Hermitian, ordinary Galerkin projection onto $\{|\phi_j\rangle\}$—using $\langle\phi_i| = (|\phi_i\rangle)^\dagger$ at the conjugate frequency $\bar{z}_i$—makes both projected matrices strictly Hermitian from the start.

We need only the **overlap matrix** $\tilde{S}_{ij} = \langle\phi_i|\sigma|\phi_j\rangle$ and the **compressed Hamiltonian** $\tilde{H}_{ij} = \langle\phi_i|H_{\mathrm{RPA}}(\bq)|\phi_j\rangle$. Although $|\phi_j\rangle$ lives in the full $2N_{\mathrm{ph}}$-dimensional space, the **Loewner identity** [3, 4],

$$
\big(\bar{z}_i\sigma - H_{\mathrm{RPA}}(\bq)\big)^{-1}\sigma\,\big(z_j\sigma - H_{\mathrm{RPA}}(\bq)\big)^{-1}
= \frac{\big(\bar{z}_i\sigma - H_{\mathrm{RPA}}(\bq)\big)^{-1} - \big(z_j\sigma - H_{\mathrm{RPA}}(\bq)\big)^{-1}}{z_j - \bar{z}_i},
$$

combined with $H_{\mathrm{RPA}}(\bq) = z_j\sigma - (z_j\sigma - H_{\mathrm{RPA}}(\bq))$ and Hermitian symmetry $W^c_\bq(\bar{z}_i) = W^c_\bq(z_i)^\dagger$, turns both matrix elements into divided differences of the sampled $N_\mu \times N_\mu$ matrices $W^c_\bq(z_j)$:

$$
\begin{aligned}
\tilde{S}_{ij} = \langle\phi_i|\sigma|\phi_j\rangle &= \frac{u_i^\dagger\big[W^c_\bq(z_i)^\dagger - W^c_\bq(z_j)\big]u_j}{z_j - \bar{z}_i}, \\[6pt]
\tilde{H}_{ij} = \langle\phi_i|H_{\mathrm{RPA}}(\bq)|\phi_j\rangle &= \frac{u_i^\dagger\big[\bar{z}_i W^c_\bq(z_i)^\dagger - z_j W^c_\bq(z_j)\big]u_j}{z_j - \bar{z}_i}.
\end{aligned}
$$

The compressed readout columns are simply the screened responses to those test potentials, $\tilde{C}_{:,j} = C|\phi_j\rangle = W^c_\bq(z_j)\,u_j$. Both $\tilde{S}_\bq$ and $\tilde{H}_\bq$ thus come solely from $N_\mu \times N_\mu$ Dyson solves, with no particle–hole vectors ever formed.

Even better, checking the $j$-th column of $z_j\tilde{S}_\bq - \tilde{H}_\bq$ gives $(z_j\tilde{S}_\bq - \tilde{H}_\bq)_{ij} = u_i^\dagger W^c_\bq(z_i)^\dagger u_j = (\tilde{C}^\dagger)_{i,:} u_j$, so $(z_j\tilde{S}_\bq - \tilde{H}_\bq)e_j = \tilde{C}^\dagger u_j$ and immediately

$$
W_r(z_j)\,u_j = \tilde{C}\,(z_j\tilde{S}_\bq - \tilde{H}_\bq)^{-1}\tilde{C}^\dagger u_j = \tilde{C}\,e_j = W^c_\bq(z_j)\,u_j.
$$

Before subspace truncation, $W_r(z)$ satisfies this **tangential interpolation** condition at every sampled pair $(z_j, u_j)$—reproducing the exact action of $W^c_\bq(z_j)$ on its dominant right singular subspace ($W_r(z_j)v_k = \sigma_k w_k$, and equivalently $v_k^\dagger W_r(\bar{z}_j) = \sigma_k w_k^\dagger$ at $\bar{z}_j$) rather than matching all $N_\mu$ columns at every frequency [5]. In practice the raw $M \times M$ sample space ($M \gtrsim N_\mu$) is overcomplete, so LORRAX drops near-zero redundant directions before diagonalizing to at most $K_\bq \le N_\mu$ modes.

<span id="pen-ordered"></span>**Time-reversal symmetry vs. magnetism.** Under time-reversal symmetry (TRS), $W^c_\bq(z)$ is even in $z$ and can be written in $s = z^2$ as $\mathcal{W}_\bq(s) = \sum_{p=1}^{K_\bq} 2\Omega_{p\bq}\,b_{p\bq}b^\dagger_{p\bq}/(s - \Omega_{p\bq}^2)$. Applying the exact same divided-difference formulas in $s$ produces a strictly positive definite overlap $\tilde{S}^{(s)}_\bq \succ 0$ and Hamiltonian $\tilde{H}^{(s)}_\bq \succ 0$: solving $\tilde{H}^{(s)}_\bq B_p = \Omega_{p\bq}^2\tilde{S}^{(s)}_\bq B_p$ ($B_p^\dagger\tilde{S}^{(s)}_\bq B_{p'} = \delta_{pp'}$) yields $K_\bq$ guaranteed real $\pm\Omega_{p\bq}$ pairs with $b_{p\bq} = \tilde{C}^{(s)} B_p / \sqrt{2\Omega_{p\bq}}$. When magnetism breaks TRS ([symmetry](symmetry.md#sym-trs)), $+z$ and $-z$ no longer pair at a single $\bq$: LORRAX works directly in $z$ with the indefinite overlap $\tilde{S}_\bq$, whitening the positive-definite Hamiltonian $\tilde{H}_\bq \succ 0$ across paired $+\bq$ and $-\bq$ samples to preserve exact real poles and reciprocity $W^c_\bq(z) = W^c_{-\bq}(-z)^{\mathsf T}$.

**Beyond RPA:** Replacing $H_{\mathrm{RPA}}(\bq)$ with the Bethe–Salpeter Hamiltonian $H_{\mathrm{BSE}}(\bq)$ in this exact construction sums electron–hole ladder diagrams inside $W$ for $\mathrm{QSG}\hat{W}$—see [Ladder vertex corrections](ladder-w.md) and [Quasiparticle self-consistency](qsgw.md).

## 3. Using the shared poles in $\Sigma^c(\omega)$ {: #sig-synth }

Once you have a pole expansion, why transform it onto the time axis instead of plugging each pole into an analytic frequency sum like a plasmon-pole model? With $K_\bq \sim N_\mu$ poles instead of one, summing over all band–pole pairs $(n, p)$ for every external state scales as $O(N^4)$—the same scaling as contour deformation's explicit residue sum.

On the real time axis, however, the shared-pole model is a simple sum of exponentials just like $G(t)$:

$$
W^c_\bq(\mu,\nu;t) = -i\sum_{p=1}^{K_\bq} b_{p\bq}(\mu)\,b^*_{p\bq}(\nu)\,e^{-i\Omega_{p\bq}|t|}, \qquad \Omega_{p\bq} > 0
$$

(under TRS; on broken-TRS crystals, positive and negative poles separate cleanly onto the $t > 0$ and $t < 0$ branches). Reconstructing $W^c_\bq(\mu,\nu;t)$ at each time node costs one $O(N_\mu^2 K_\bq) = O(N^3)$ outer-product GEMM independent of $N_{\mathrm{ph}}$. Because each pole enters linearly with a known oscillation frequency $\Omega_{p\bq}$, LORRAX partitions the poles into low- and high-energy windows ([Time–frequency transforms](time-frequency.md#windows)), transforms $W^c_\bq$ and the single-particle Green's functions $G^{\gtrless}_\bk$ onto the Born–von Kármán supercell lattice $\bR$, multiplies $\Sigma^c_\bR(\br_\mu,\br_\nu;t) = i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t)$ one time node at a time, and transforms straight onto the real frequency axis at $O(N^3)$ cost (Fig. G9b).

<figure class="flowchart" markdown>
[![Tangential W in the self-energy](../assets/figures/g9b.png)](../assets/figures/g9b.png)
<figcaption markdown="span"><strong>Fig. G9b.</strong> Evaluating $\Sigma^c(\omega)$ from shared poles: build $W^c_\bq(\mu,\nu;t)$ per time node, multiply with $G^{\gtrless}$ in $\bR$, transform to real frequency, and archive $W_\bq(0)$ for BSE.</figcaption>
</figure>

## 4. Sampling plane, high-frequency moments, and accuracy {: #sup-line }

<span id="bank-times"></span><span id="bank-accuracy"></span><span id="ritz"></span><span id="ritz-count"></span>To sample $W^c_\bq(z)$ cleanly without ill-conditioned imaginary-axis analytic continuation, LORRAX uses one shared set of 18–40 complex frequencies for all irreducible $\bq$ (Fig. 1), dividing the labor across three regions:

- **Horizontal line $z = \omega + ih$** ($h \ge \max(2.6\;\text{eV},\;4\eta)$, where $\eta$ is `[gw] broadening`): resolves sharp real-axis plasmon and satellite structure across the requested energy window, spaced by the joint density of states $J_{\mathrm{dos}}(E_c - E_v)$.
- **Imaginary axis ($z = i\omega$):** a handful of log-spaced points anchor the smooth high-energy response tail.
- **Exact $z \to \infty$ moments:** finite samples alone can miss distant spectral weight and underestimate the $f$-sum rule, so LORRAX anchors the high-frequency asymptotics $W^c_\bq(z) = \sum_{k=0}^\infty M_k / z^{k+1}$ using exact band-sum moments $M_k = \sum_S \mathrm{sgn}(\Omega_{S\bq})\Omega_{S\bq}^k\,b_{S\bq}b^\dagger_{S\bq}$.

A dedicated [time–frequency transform](time-frequency.md) selects one shared set of complex time nodes that evaluates $\chi^0_\bq(z_j)$ at every frequency in Fig. 1 in a single pass (certified to $10^{-8}$, or $10^{-7}$ in `"relaxed"` mode). Truncating the assembled pencil to the default production cap $K_\bq \le N_\mu$ reaches ~5 meV quasiparticle RMS error against exact contour deformation on Si (and 0.80 meV when the cap is raised to $1.8 N_\mu$; Fig. G9).

<figure class="flowchart" markdown>
[![Complex frequency sampling plane for the tangential W model](../assets/figures/theory-tangential-plane.png)](../assets/figures/theory-tangential-plane.png)
<figcaption markdown="span"><strong>Fig. 1.</strong> Complex frequency samples of $W^c_\bq(z)$ (Si): a horizontal line $z = \omega + ih$ above the real-axis poles, log-spaced imaginary-axis points, and exact $z \to \infty$ high-frequency moments.</figcaption>
</figure>

<figure class="flowchart" markdown>
[![Tangential W model assembly](../assets/figures/g9.png)](../assets/figures/g9.png)
<figcaption markdown="span"><strong>Fig. G9.</strong> Model build: sample $W^c$ at complex frequencies (1), assemble $(\tilde{H}_\bq, \tilde{S}_\bq)$ with $z \to \infty$ moments (2), and truncate/diagonalize into $(\Omega_{p\bq}, b_{p\bq})$ (3).</figcaption>
</figure>

??? note "Numerical details: coinciding points, moment asymptotics, broken-TRS solver, and gates"
    - **Coinciding imaginary-axis points:** In the TRS variable $s = z^2$, imaginary-axis samples sit at real $s_i = -\omega_i^2 = \bar{s}_i$, where the $s$-space divided difference smoothly becomes the Hermite derivative limit $-u_i^\dagger [\partial_s \mathcal{W}_\bq(s_i)] u_i \ge 0$, matching both value and slope tangentially.
    - **High-frequency moments and Stieltjes positivity:** Under TRS, $W^c_\bq(z) = M_1/z^2 + M_3/z^4 + \cdots$ uses the $z$-even ($1/z^2, 1/z^4$) moments $M_{2k-1} = 2\sum_{\Omega_{S\bq}>0}\Omega_{S\bq}^{2k-1}\,b_{S\bq}b^\dagger_{S\bq}$, and $-\mathcal{W}_\bq(s)$ satisfies $\mathcal{W}_\bq(-\omega^2) \preceq 0$ and $\partial_s \mathcal{W}_\bq(s) \preceq 0$ for all $s < 0$. Without TRS, the $z$-odd ($1/z, 1/z^3$) moments $M_0, M_2$ enter alongside $M_1, M_3$.
    - **Broken-TRS solver & verification gates:** Without TRS, LORRAX whitens the positive-definite Hamiltonian $\tilde{H}_\bq \succ 0$ via an ordered Schur-complement solve ($Y^\dagger\tilde{H}_\bq Y = I$) and diagonalizes the Hermitian matrix $Y^\dagger\tilde{S}_\bq Y$ to extract strictly real poles $\Omega_{p\bq}$. Automated gates verify passivity, high-frequency moments, and reciprocity before $\Sigma$ starts (`[expert] sigma_w_accuracy` selects `"production"`, `"optical"`, or `"relaxed"`).

## Configuration and outputs {: #keys }

Select full-frequency screening with `[gw] frequency_dependence = "tangential"` (with optional `sigma_omega_range` defaulting to the requested QP bands $\pm 2\;\text{eV}$; [GW keywords](../drivers/gw/keywords.md#frequency_dependence)). One-shot models reuse automatically under `restart = "auto"` from `tmp/screening/` (`model.h5` and `*_receipt.json`; optional dumps via `[gw] write_poles = true` or `[expert] write_w = true`), while insulating runs archive `W0_qmunu` and [`W0_lr`](w-range-splitting.md#writers) in `tmp/interactions.h5` for fine-grid BSE ([GW files](../drivers/gw/files.md)).

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. M. E. Casida, *Recent Advances in DFT*, Part I (World Scientific, 1995), p. 155.
3. A. C. Antoulas, C. A. Beattie, and S. Gugercin, *Interpolatory Methods for Model Reduction* (SIAM, 2020).
4. A. J. Mayo and A. C. Antoulas, *Linear Algebra Appl.* **425**, 634 (2007).
5. S. Güttel, *GAMM-Mitt.* **36**, 8 (2013).
6. J. Fei, C.-N. Yeh, and E. Gull, *Phys. Rev. Lett.* **126**, 056402 (2021).
