# Analytic structure of W

$W^c(z)$ The screened interaction as the resolvent of a particle–hole Hamiltonian, and the two formalisms LORRAX builds on it.
{: .page-summary }

<div class="section-cards"></div>

## <span class="n">1</span> Beyond the Dyson equation {: #dyson }

Written as $W(z)=[1-v\chi^0(z)]^{-1}v$, screening looks like a separate matrix inverse at every frequency $z$. Analytically, $W^c(z)$ is one rational function whose poles and residues come from a single particle–hole eigenvalue problem:

$$ \chi=\chi^0+\chi^0v\chi,\qquad W=v+v\chi v=\big[1-v\chi^0\big]^{-1}v,\qquad W^c=W-v \tag{1.1} $$

## <span class="n">2</span> W as a resolvent {: #resolvent }

With pair densities $M_{mn\bk\bq}(\br)=\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br)$, potentials $\phi_{mn\bk\bq}=vM_{mn\bk\bq}$, and occupation differences $\sigma_{mn\bk}=f_{m\bk}-f_{n\bk+\bq}$, the $2N_t$ resonant and antiresonant transitions span the RPA particle–hole Hamiltonian (Casida's equation [3]):

$$ \big(H_\bq\big)_{\substack{mn\bk\\m'n'\bk'}}=\big(E_{n\bk+\bq}-E_{m\bk}\big)\,\delta_{\substack{mn\bk\\m'n'\bk'}}+\sigma_{mn\bk}\int d\br\,d\br'\,M^*_{mn\bk\bq}(\br)\,v(\br,\br')\,M_{m'n'\bk'\bq}(\br') \tag{2.1} $$

Summing the Dyson series (1.1) in this basis writes $W^c$ directly as a resolvent (with eigenpairs $(\Omega_S, x_S)$ normalized in $\sigma^{-1}$, $x_S^\dagger\sigma^{-1}x_{S'}=\mathrm{sgn}(\Omega_S)\delta_{SS'}$, spin and $1/N_k$ weights suppressed here [1, 2]):

$$ W^c_\bq(z)=\phi\,(z-H_\bq)^{-1}\sigma\phi^\dagger=\sum_S\mathrm{sgn}(\Omega_S)\,\frac{b_S\,b_S^\dagger}{z-\Omega_S},\qquad b_S=\sum_{mn\bk}x_S^{mn\bk}\,\phi_{mn\bk\bq} \tag{2.2} $$

## <span class="n">3</span> Positivity and moments {: #positivity }

With time reversal, $W^c$ depends only on $s=z^2$; for insulating RPA on resonant transitions (energies $\Delta$, exchange integrals $K$),

$$ W^c_\bq(s)=F^\dagger\,(s-C_\bq)^{-1}F,\qquad C_\bq=\Delta^{1/2}(\Delta+2K)\Delta^{1/2},\qquad F=\sqrt2\,\Delta^{1/2}\phi^\dagger \tag{3.1} $$

Here $C_\bq\succ 0$ has eigenvalues $\Omega_S^2$ (attractive ladder kernels need a separate stability check), so all poles in $s$ are real and positive, residues are positive semidefinite ($-W^c$ is matrix Stieltjes in $-s$), and expanding in $1/s$ gives exact high-frequency moments with no Dyson solve ($2M_1$ is the $f$-sum weight; with the ladder, $M_1=\mathcal C\mathcal A\mathcal B/2$ and $M_3=\mathcal C\mathcal A^3\mathcal B/2$, [Ladder vertex corrections §2.3](ladder-w.md#head)):

$$ W^c_\bq(z)=\frac{2M_1}{z^2}+\frac{2M_3}{z^4}+\dots,\qquad M_1=\phi\Delta\phi^\dagger,\qquad M_3=\phi\Delta^{1/2}C_\bq\Delta^{1/2}\phi^\dagger \tag{3.2} $$

## <span class="n">4</span> W as a transfer function {: #transfer }

In linear-systems theory [4], (2.2) is an order-$2N_t$ transfer function:

$$ W^c_\bq(z)=\mathcal C\,(z-\mathcal A)^{-1}\mathcal B,\qquad \mathcal C=\phi,\quad \mathcal A=H_\bq,\quad \mathcal B=\sigma\phi^\dagger \tag{4.1} $$

Although $N_t$ reaches millions and $H_\bq$ cannot be diagonalized, single RPA samples $W^c(z)$ cost only an $N_\mu\times N_\mu$ Dyson solve (1.1) via the Woodbury identity. When the statically screened ladder is added, the kernel is no longer low rank and the resolvent is applied by matrix-free Krylov solves (§5).

## <span class="n">5</span> Products with the particle–hole Hamiltonian {: #products }

Matrix-free products $H_\bq X$ in the ISDF basis combine diagonal transition energies, rank-$N_\mu$ exchange, and (with the ladder) an FFT $\bk$-convolution, scaling as $N_kN_\mu^2(n_v+n_c)+N_\mu^2N_k\log N_k$ using only a few $N_\mu\times N_\mu$ arrays per $\bk$-point.

## <span class="n">6</span> Two formalisms {: #formalisms }

<div class="grid cards" markdown>

-   **[Tangential W model](tangential-w.md)**

    ---

    Samples of $W^c$ build a Loewner projection of $H_\bq$ from samples alone, yielding one shared set of real poles with positive residues and exact moments (3.2) — LORRAX's production full-frequency GW route.

-   **[Ladder vertex corrections](ladder-w.md)**

    ---

    Replacing $H^{\mathrm{RPA}}$ with $H^{\mathrm{BSE}}$ in (2.2) adds the electron–hole ladder to $W$, evaluated by matrix-free Krylov solves over the full $\chi^0$ transition space at $N_k\log N_k$ cost per $\bq$.

</div>

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $M_{mn\bk\bq}, \phi, H_\bq, \sigma$ | pair density, pair potential $vM$, RPA Hamiltonian (2.1), occupation differences |
| $\Omega_S, x_S, b_S$; $N_t, n_v, n_c, N_\mu, N_k$ | excitations, eigenvectors, residue vectors; transitions, bands, centroids, $\bk$-points |
| $s, \Delta, K, C_\bq, F$; $M_1, M_3$; $\mathcal C,\mathcal A,\mathcal B$ | $z^2$, Casida form (3.1), high-frequency moments, transfer realization (4.1) |

## References {: #refs }

1. L. Hedin, Phys. Rev. 139, A796 (1965).
2. G. Strinati, Riv. Nuovo Cimento 11, 1 (1988).
3. M. E. Casida, in *Recent Advances in Density Functional Methods, Part I* (World Scientific, 1995), p. 155.
4. A. C. Antoulas, C. A. Beattie and S. Gugercin, *Interpolatory Methods for Model Reduction* (SIAM, 2020).
