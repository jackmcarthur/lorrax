# Analytic structure of W

$W^c(z)$ The screened interaction as a particle–hole resolvent, and how its analytic structure shapes LORRAX.
{: .page-summary }

Plane-wave GW codes typically evaluate $W_\bq(z) = [1 - v\chi^0_\bq(z)]^{-1}v$ as an independent matrix inverse at each frequency. Analytically, however, $W^c_\bq(z) = W_\bq(z) - v$ is the resolvent of one particle–hole Hamiltonian—a single meromorphic function whose analyticity and symmetries anchor LORRAX's screening models.

## W as a particle–hole resolvent {: #resolvent }

With pair densities $M_{mn\bk\bq} = \psi^*_{m\bk}\psi_{n\bk+\bq}$, bare potentials $\phi_{mn\bk\bq} = vM_{mn\bk\bq}$, and occupation differences $\sigma_{mn\bk} = f_{m\bk} - f_{n\bk+\bq}$, summing the RPA Dyson series across the $2N_t$ active transitions yields Casida's resolvent [1–3]:

$$
W^c_\bq(z) = \phi(z - H_\bq)^{-1}\sigma\phi^\dagger = \sum_S \mathrm{sgn}(\Omega_S)\,\frac{b_S b_S^\dagger}{z - \Omega_S},
\qquad
b_S = \sum_{mn\bk} x_S^{mn\bk}\phi_{mn\bk\bq},
$$

where $x_S^\dagger\sigma^{-1}x_{S'} = \mathrm{sgn}(\Omega_S)\delta_{SS'}$ (absorbing $1/N_k$ and spin factors). Each neutral excitation contributes a simple real pole with a positive semidefinite residue $b_S b_S^\dagger$. Because the spectrum is real, $W^c_\bq(z)$ is holomorphic throughout $\mathrm{Im}\,z \neq 0$, obeying Hermitian symmetry $W^c_\bq(\bar{z}) = W^c_\bq(z)^\dagger$ and reciprocity $W^c_\bq(z) = W^c_{-\bq}(-z)^{\mathsf T}$.

## Positivity and high-frequency moments {: #positivity }

Under time-reversal symmetry, resonant and antiresonant branches pair so $W^c_\bq$ depends only on $s = z^2$. For gapped RPA with bare energies $\Delta$ and exchange kernel $K$, Casida's Hermitian operator $C_\bq = \Delta^{1/2}(\Delta + 2K)\Delta^{1/2}$ gives

$$
W^c_\bq(s) = F^\dagger(s - C_\bq)^{-1}F,
\qquad
F = \sqrt{2}\,\Delta^{1/2}\phi^\dagger.
$$

Because $C_\bq \succ 0$, every $\Omega_S^2$ is positive and $-W^c_\bq$ is a matrix Stieltjes function of $-s$, guaranteeing upper-half-plane passivity (attractive ladders lift automatic positivity, requiring an explicit stability check). Expanding in $1/s$ fixes exact high-frequency moments from band sums alone:

$$
W^c_\bq(z) = \frac{2M_1}{z^2} + \frac{2M_3}{z^4} + \cdots,
\qquad
M_1 = \phi\Delta\phi^\dagger,
\qquad
M_3 = \phi\Delta^{1/2}C_\bq\Delta^{1/2}\phi^\dagger.
$$

Here $2M_1$ is the $f$-sum weight of the $\chi^0$ window; with a ladder vertex, $M_1 = \mathcal{C}\mathcal{A}\mathcal{B}/2$ and $M_3 = \mathcal{C}\mathcal{A}^3\mathcal{B}/2$ ([ladder vertex corrections](ladder-w.md#head)).

## Transfer function and inexpensive probes {: #transfer }

Equivalently, $W^c_\bq(z) = \mathcal{C}(z - \mathcal{A})^{-1}\mathcal{B}$ ($\mathcal{C}=\phi$, $\mathcal{A}=H_\bq$, $\mathcal{B}=\sigma\phi^\dagger$) is an $N_\mu\times N_\mu$ transfer function of order $2N_t$ [4]. Direct diagonalization is prohibitive for $N_t \sim 10^6$, yet two ISDF operations remain cheap. Under RPA, bare exchange has rank at most $N_\mu$, so the Woodbury identity collapses $(z - H_\bq)^{-1}$ to one $N_\mu\times N_\mu$ Dyson solve $[1 - V_\bq\chi^0_\bq(z)]^{-1}V_\bq$. Beyond RPA, matrix-free $H_\bq$ products contract exchange on $N_\mu$ points and apply the screened ladder via $O(N_k\log N_k)$ FFT convolution.

## Two formalisms built on the resolvent {: #formalisms }

This is precisely why LORRAX avoids dense frequency grids and elementwise pole fits, anchoring two formalisms on one resolvent:

- **[Tangential W model](tangential-w.md):** Combines 18–40 complex probes of $W^c_\bq(z)$ with exact $M_1, M_3$ in a Hermitian Loewner pencil for passive, shared-pole full-frequency GW.
- **[Ladder vertex corrections](ladder-w.md):** Substitutes $H^{\mathrm{BSE}}_\bq$ for $H^{\mathrm{RPA}}_\bq$ inside the resolvent, summing the electron–hole ladder across all $\chi^0$ bands via matrix-free Krylov solves.

## References

1. L. Hedin, *Phys. Rev.* **139**, A796 (1965).
2. G. Strinati, *Riv. Nuovo Cimento* **11**, 1 (1988).
3. M. E. Casida, *Recent Advances in Density Functional Methods*, Part I (World Scientific, 1995), p. 155.
4. A. C. Antoulas, C. A. Beattie, and S. Gugercin, *Interpolatory Methods for Model Reduction* (SIAM, 2020).
