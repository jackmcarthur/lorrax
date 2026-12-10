# Analytic structure of W

$W^c(z)$ The screened interaction as the resolvent of a particle–hole Hamiltonian, and the two formalisms LORRAX builds on that structure.
{: .page-summary }

GW calculations usually obtain the screened interaction one frequency at a time from the Dyson equation,

$$
\chi = \chi^0 + \chi^0 v \chi, \qquad
W = v + v\chi v = \big[1 - v\chi^0\big]^{-1} v, \qquad
W^c = W - v.
$$

Written that way, $W$ appears as a separate matrix inverse at every complex frequency $z$. In reality, $W^c(z)$ is a single rational function of frequency whose poles and residues come from one particle–hole eigenvalue problem. LORRAX is organized around this structure: it turns a handful of frequency samples into a compact pole model for full-frequency GW, and it lets electron–hole ladder diagrams enter screening simply by changing the Hamiltonian inside the resolvent.

## W as a particle–hole resolvent {: #resolvent }

Denote the pair densities at momentum transfer $\bq$ by $M_{mn\bk\bq}(\br) = \psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br)$, their bare Coulomb potentials by $\phi_{mn\bk\bq} = v M_{mn\bk\bq}$, and the occupation differences by $\sigma_{mn\bk} = f_{m\bk} - f_{n\bk+\bq}$. The $2N_t$ resonant and antiresonant transitions with nonzero $\sigma_{mn\bk}$ span the RPA particle–hole Hamiltonian of Casida's equation [3],

$$
\big(H_\bq\big)_{\substack{mn\bk \\ m'n'\bk'}} = \big(E_{n\bk+\bq} - E_{m\bk}\big)\,\delta_{\substack{mn\bk \\ m'n'\bk'}} + \sigma_{mn\bk}\int d\br\,d\br'\,M^*_{mn\bk\bq}(\br)\,v(\br,\br')\,M_{m'n'\bk'\bq}(\br').
$$

Summing the Dyson series in this transition basis expresses the correlation part of $W$ directly as the resolvent of $H_\bq$ sandwiched between pair potentials [1, 2]:

$$
W^c_\bq(z) = \phi\,(z - H_\bq)^{-1}\sigma\phi^\dagger = \sum_S \mathrm{sgn}(\Omega_S)\,\frac{b_S\,b_S^\dagger}{z - \Omega_S},
\qquad
b_S = \sum_{mn\bk} x_S^{mn\bk}\,\phi_{mn\bk\bq}.
$$

Here $\phi$ collects the pair potentials as columns, and the eigenpairs $(\Omega_S, x_S)$ of $H_\bq$ are normalized in the metric $\sigma^{-1}$, $x_S^\dagger\sigma^{-1}x_{S'} = \mathrm{sgn}(\Omega_S)\,\delta_{SS'}$, which reduces to the block signature $\pm 1$ for integer occupations (spin weights and $1/N_k$ factors are suppressed here and included in the implementation). Each neutral excitation $S$ of the system contributes one pole, and its residue is the outer product of the Coulomb potential $b_S$ of its transition density. The plasmon of a plasmon-pole model is simply one such excitation, or a weighted average over many of them.

## Positivity and high-frequency moments {: #positivity }

When time-reversal symmetry holds, every antiresonant transition mirrors a resonant one, so $W^c_\bq$ depends on frequency only through $s = z^2$. For insulating RPA restricted to the $N_t$ resonant transitions—with bare transition energies $\Delta$ and exchange integrals $K$—the resolvent collapses to a Hermitian eigenvalue problem:

$$
W^c_\bq(s) = F^\dagger\,(s - C_\bq)^{-1} F,
\qquad
C_\bq = \Delta^{1/2}(\Delta + 2K)\Delta^{1/2},
\qquad
F = \sqrt{2}\,\Delta^{1/2}\phi^\dagger.
$$

Because $C_\bq$ is Hermitian and positive definite for an insulator, its eigenvalues $\Omega_S^2$ are strictly real and positive, and every residue is positive semidefinite, making $-W^c$ a matrix Stieltjes function of $-s$. When an attractive ladder interaction is added to $H_\bq$, a band gap alone no longer guarantees positive definiteness, so stability must be checked separately. Expanding the resolvent in $1/s$ yields the exact high-frequency moments directly from band sums without any Dyson solve:

$$
W^c_\bq(z) = \frac{2M_1}{z^2} + \frac{2M_3}{z^4} + \dots,
\qquad
M_1 = \phi\Delta\phi^\dagger,
\qquad
M_3 = \phi\Delta^{1/2}C_\bq\Delta^{1/2}\phi^\dagger.
$$

Here $2M_1$ is the $f$-sum weight of the band window. When electron–hole ladder interactions are included, the moments instead follow from powers of the full Hamiltonian, $M_1 = \mathcal{C}\mathcal{A}\mathcal{B}/2$ and $M_3 = \mathcal{C}\mathcal{A}^3\mathcal{B}/2$ ([ladder vertex corrections](ladder-w.md#head)).

## Transfer function and matrix-free products {: #transfer }

In linear-systems theory [4], the resolvent form of $W^c$ is the transfer function of a dynamical system of order $2N_t$:

$$
W^c_\bq(z) = \mathcal{C}\,(z - \mathcal{A})^{-1}\mathcal{B},
\qquad
\mathcal{C} = \phi, \quad \mathcal{A} = H_\bq, \quad \mathcal{B} = \sigma\phi^\dagger.
$$

A potential applied at the $N_\mu$ ISDF points enters the transitions through $\sigma\phi^\dagger$, evolves under $H_\bq$, and is read out through $\phi$ as the induced potential. Although $N_t$ runs into the millions in a converged GW calculation—far too large to diagonalize explicitly—two operations remain inexpensive.

First, evaluating $W^c_\bq(z)$ at a single complex frequency is cheap under RPA. Because the bare Coulomb term in $H_\bq$ has rank at most $N_\mu$, the Woodbury identity collapses $(z - H_\bq)^{-1}$ to the $N_\mu \times N_\mu$ Dyson solve $[1 - V_\bq\chi^0_\bq(z)]^{-1}V_\bq$. Samples of $W^c$ therefore probe $H_\bq$ through its resolvent without ever forming the $N_t \times N_t$ matrix.

Second, applying $H_\bq$ directly to a block of trial transition vectors $X$ is also fast in the ISDF basis. The diagonal transition energies act elementwise, the bare exchange term passes through a density on the $N_\mu$ interpolation points, and—when the statically screened ladder is included—the direct attraction becomes a $\bk$-grid convolution evaluated by FFT in $O(N_k\log N_k)$. With $n_v$ occupied and $n_c$ empty bands, one product costs $O\big(N_k N_\mu^2(n_v + n_c) + N_\mu^2 N_k\log N_k\big)$ operations and holds only a few $N_\mu \times N_\mu$ arrays per $\bk$-point, enabling matrix-free Krylov solves when the ladder breaks the low-rank structure of RPA.

## Two formalisms built on the resolvent {: #formalisms }

LORRAX builds two complementary methods on top of this resolvent structure:

- **[Tangential W model](tangential-w.md):** A few dozen complex-frequency samples of $W^c$ together with the exact moments $M_1$ and $M_3$ assemble a Loewner projection of $H_\bq$ from samples alone. Its Ritz pairs give one shared set of real poles per $\bq$ with positive semidefinite residues and exact high-frequency moments—LORRAX's production full-frequency GW route.
- **[Ladder vertex corrections](ladder-w.md):** Replacing $H^{\mathrm{RPA}}_\bq$ with the Bethe–Salpeter Hamiltonian $H^{\mathrm{BSE}}_\bq$ inserts the full electron–hole ladder into the screening. Matrix-free Krylov solves evaluate the resolvent over the entire $\chi^0$ band window at $O(N_k\log N_k)$ cost per $\bq$, without subspace truncation.

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. G. Strinati, *Riv. Nuovo Cimento* **11**, 1 (1988).
3. M. E. Casida, in *Recent Advances in Density Functional Methods, Part I*, edited by D. P. Chong (World Scientific, 1995), p. 155.
4. A. C. Antoulas, C. A. Beattie, and S. Gugercin, *Interpolatory Methods for Model Reduction* (SIAM, 2020).
