# Analytic structure of W

$W^c(z)$ The screened interaction as the resolvent of a particle–hole Hamiltonian, and the two formalisms LORRAX builds on that form.
{: .page-summary }

<div class="section-cards"></div>

## <span class="n">1</span> Beyond the Dyson equation {: #dyson }

GW calculations usually obtain the screened interaction one frequency at a time, from the Dyson equation $W(z)=[1-v\chi^0(z)]^{-1}v$. Written that way, $W$ appears as a separate matrix inverse at every $z$. It is in fact a single rational function of frequency whose poles and residues come from one Hermitian eigenvalue problem. LORRAX is organized around this structure.
{: .intro }

The density response $\chi$, the independent-particle response $\chi^0$ and the screened interaction obey

$$
\chi=\chi^0+\chi^0v\chi,\qquad W=v+v\chi v=\big[1-v\chi^0\big]^{-1}v,\qquad W^c=W-v \tag{1.1}
$$

The Dyson form is how $W$ is computed at a given $z$. The rest of this page derives the closed form that the Dyson equation sums, and the two consequences LORRAX draws from it.

## <span class="n">2</span> W as a resolvent {: #resolvent }

With the pair densities $M_{mn\bk\bq}(\br)=\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br)$ and their Coulomb potentials $\phi_{mn\bk\bq}=vM_{mn\bk\bq}$, the independent-particle response is a sum over the $2N_t$ resonant and antiresonant transitions $mn\bk$ of $\bk\to\bk+\bq$. The same transitions span the RPA particle–hole Hamiltonian

$$
\begin{aligned}
\big(H_\bq\big)_{\substack{mn\bk\\m'n'\bk'}}&=\big(E_{n\bk+\bq}-E_{m\bk}\big)\,\delta_{\substack{mn\bk\\m'n'\bk'}}\\
&\quad+\sigma_{mn\bk}\int d\br\,d\br'\,M^*_{mn\bk\bq}(\br)\,v(\br,\br')\,M_{m'n'\bk'\bq}(\br')
\end{aligned} \tag{2.1}
$$

with the occupation differences $\sigma_{mn\bk}=f_{m\bk}-f_{n\bk+\bq}$. Its eigenvalue problem is Casida's equation [3]. Summing the Dyson series (1.1) in this basis gives the correlation part of $W$ as a resolvent of $H_\bq$ between pair potentials,

$$
W^c_\bq(z)=\phi\,(z-H_\bq)^{-1}\sigma\phi^\dagger=\sum_S\mathrm{sgn}(\Omega_S)\,\frac{b_S\,b_S^\dagger}{z-\Omega_S},\qquad b_S=\sum_{mn\bk}x_S^{mn\bk}\,\phi_{mn\bk\bq} \tag{2.2}
$$

where $\phi$ collects the pair potentials as columns and $(\Omega_S,x_S)$ are the eigenpairs of $H_\bq$. Only transitions with a nonzero occupation difference are kept. $H_\bq$ is in general not Hermitian in the Euclidean inner product. In a stable system its eigenvectors are normalized in the metric $\sigma^{-1}$, $x_S^\dagger\sigma^{-1}x_{S'}=\mathrm{sgn}(\Omega_S)\,\delta_{SS'}$, and (2.2) uses this normalization. For integer occupations the metric reduces to the signature of the resonant and antiresonant blocks. Spin weights and the cell and k-point normalizations are suppressed here, and the implementation includes them in its vertices and prefactors. Each neutral excitation $S$ of the system contributes one pole, and its residue is the outer product of the potential $b_S$ of its transition density [1, 2]. The plasmon of a plasmon-pole model is one such excitation, or a weighted average over many of them.

## <span class="n">3</span> Positivity and moments {: #positivity }

With time reversal, the antiresonant transitions mirror the resonant ones and $W^c$ depends on $z$ only through $s=z^2$. For the RPA with integer occupations, on the $N_t$ resonant transitions with $\Delta$ their energies and $K$ their Coulomb integrals,

$$
W^c_\bq(s)=F^\dagger\,(s-C_\bq)^{-1}F,\qquad C_\bq=\Delta^{1/2}(\Delta+2K)\Delta^{1/2},\qquad F=\sqrt2\,\Delta^{1/2}\phi^\dagger \tag{3.1}
$$

$C_\bq$ is Hermitian and, for an insulator, positive definite, with eigenvalues $\Omega_S^2$. A different Hamiltonian, such as one with the attractive ladder, needs its own stability check, since a band gap alone does not guarantee it. Three properties follow directly. The poles in $s$ are real and lie between the smallest and the largest $\Omega_S^2$. Every residue is positive semidefinite, so $-W^c$ is a matrix Stieltjes function of $-s$. The expansion in $1/s$ gives the exact high-frequency moments,

$$
W^c_\bq(z)=\frac{2M_1}{z^2}+\frac{2M_3}{z^4}+\dots,\qquad M_1=\phi\Delta\phi^\dagger,\qquad M_3=\phi\Delta^{1/2}C_\bq\Delta^{1/2}\phi^\dagger \tag{3.2}
$$

$2M_1$ is the $f$-sum weight of the band window. Neither moment requires a Dyson solve. An approximation of $W^c$ that keeps real poles, positive residues and these moments is physical by construction, although these properties alone do not bound its error between sampled frequencies. With the ladder in $H_\bq$, the moments come instead from the full Hamiltonian, $M_1=\mathcal C\mathcal A\mathcal B/2$ and $M_3=\mathcal C\mathcal A^3\mathcal B/2$ in the notation of (4.1) ([Ladder vertex corrections §2.3](ladder-w.md#head)).

## <span class="n">4</span> W as a transfer function {: #transfer }

In the language of linear systems [4], (2.2) is the transfer function of a system of order $2N_t$. A potential applied at the $N_\mu$ ISDF points enters the transitions through $\sigma\phi^\dagger$, evolves under $H_\bq$, and is read out through $\phi$ as the induced potential,

$$
W^c_\bq(z)=\mathcal C\,(z-\mathcal A)^{-1}\mathcal B,\qquad \mathcal C=\phi,\quad \mathcal A=H_\bq,\quad \mathcal B=\sigma\phi^\dagger \tag{4.1}
$$

$N_t$ runs to millions in a converged GW calculation, so $H_\bq$ cannot be diagonalized. A value of $W^c$ at one complex $z$ is nevertheless cheap. The Coulomb term of (2.1) has rank at most $N_\mu$, and the Woodbury identity reduces the resolvent to the $N_\mu\times N_\mu$ Dyson solve (1.1). One such sample, applied to a chosen vector $r$ on the points, is the action of the resolvent on the known vector $\sigma\phi^\dagger r$ read out through $\phi$. Samples of $W$ therefore probe $H_\bq$ through its resolvent, without the matrix ever being formed. This small Dyson reduction holds for the RPA kernel. The statically screened ladder is not of low rank, and its resolvent is applied by Krylov solves built from the products of §5.

## <span class="n">5</span> Products with the particle–hole Hamiltonian {: #products }

The same Hamiltonian is also cheap to apply directly. In the ISDF basis a product $H_\bq X$ with a block of trial vectors consists of the diagonal transition energies, an exchange term that passes through a density on the $N_\mu$ points, and, when the electron–hole ladder is included, a convolution over the k grid that FFTs evaluate in $\mathcal O(N_k\log N_k)$. With $n_v$ occupied and $n_c$ empty bands, its cost is of order $N_kN_\mu^2(n_v+n_c)$ plus the FFTs, and its memory is that of a few $N_\mu\times N_\mu$ arrays per k-point. The matrix it represents, with $N_t^2$ entries, is never stored.

## <span class="n">6</span> Two formalisms {: #formalisms }

The resolvent form (2.2) and the low cost of both samples and products lead to the two formalisms LORRAX uses for the frequency dependence and the vertex structure of $W$.

<div class="grid cards" markdown>

-   **[Tangential W model](tangential-w.md)**

    ---

    A few samples of $W^c$ define a projection of $H_\bq$ onto the span of the sampled resolvent vectors. The Loewner framework of model reduction builds this projection from the samples alone, and its Ritz values are one set of real poles shared by every matrix element, with positive residues and the exact moments of (3.2). This is the preferred full-frequency treatment of GW in LORRAX.

-   **[Ladder vertex corrections](ladder-w.md)**

    ---

    Replacing $H^{\mathrm{RPA}}$ in (2.2) by the Bethe–Salpeter Hamiltonian adds the electron–hole ladder to the screening. Krylov solves with matrix-free products evaluate the resolvent at each frequency over the whole transition space of the $\chi^0$ band sum, at a cost that grows as $N_k\log N_k$ per $\bq$.

</div>

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $M_{mn\bk\bq}$, $\phi_{mn\bk\bq}$, $\phi$ | pair density $\psi^*_{m\bk}\psi_{n\bk+\bq}$; its Coulomb potential $vM$; the matrix of the potentials |
| $H_\bq$, $\sigma$ | RPA particle–hole Hamiltonian (2.1); occupation differences $f_{m\bk}-f_{n\bk+\bq}$ |
| $\Omega_S$, $x_S$, $b_S$ | neutral excitation energy; eigenvector of $H_\bq$; residue vector |
| $N_t$, $N_\mu$, $N_k$ | resonant transitions; ISDF points; k-points |
| $n_v$, $n_c$ | occupied and empty bands of the transition space |
| $s$, $\Delta$, $K$, $C_\bq$, $F$ | $z^2$; resonant transition energies; their Coulomb integrals; Casida matrix; input matrix of the form in $s$ |
| $M_1$, $M_3$ | high-frequency moments of $W^c$ |
| $\mathcal C$, $\mathcal A$, $\mathcal B$ | output, state and input matrices of the realization (4.1) |

## References {: #refs }

1. L. Hedin, Phys. Rev. 139, A796 (1965).
2. G. Strinati, Riv. Nuovo Cimento 11, 1 (1988). doi:10.1007/BF02725962
3. M. E. Casida, in *Recent Advances in Density Functional Methods, Part I*, edited by D. P. Chong (World Scientific, 1995), p. 155. doi:10.1142/9789812830586_0005
4. A. C. Antoulas, C. A. Beattie and S. Gugercin, *Interpolatory Methods for Model Reduction* (SIAM, 2020). doi:10.1137/1.9781611976083

