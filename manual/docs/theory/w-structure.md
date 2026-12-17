# Analytic structure of W

Reference summary of the particle–hole resolvent representation of $W^c_\bq(z)$, folded into the tangential and ladder screening pages.
{: .page-summary }

## Resolvent, passivity, and moments {: #resolvent }

<span id="positivity"></span><span id="moments"></span><span id="transfer"></span><span id="formalisms"></span>On the $N_\mu$ ISDF points, $W^c_\bq(z) = W_\bq(z) - V_\bq$ is the resolvent of one Hermitian particle–hole Hamiltonian $\mathcal{H}_\bq$ with metric $\sigma = \mathrm{diag}(+I,-I)$ and coupling/readout matrix $C$:

$$
\begin{aligned}
W^c_\bq(z) &= C\big(z\sigma - \mathcal{H}_\bq\big)^{-1}C^\dagger = \sum_{n=0}^{\infty}\frac{2M_n}{z^{n+1}}, \\[4pt]
M_n &= \tfrac{1}{2}\,C(\sigma\mathcal{H}_\bq)^n\sigma C^\dagger.
\end{aligned}
$$

Under time-reversal symmetry, $M_0 = M_2 = 0$, $W^c_\bq$ depends only on $s = z^2$, and under RPA $-W^c_\bq(s)$ is a passive matrix Stieltjes function of $-s$ with real poles and positive semidefinite residues. Full derivations live in:

- **[Tangential W model](tangential-w.md):** Shared real poles from complex probes and $M_1, M_3$ via a Hermitian Loewner pencil.
- **[Ladder vertex corrections](ladder-w.md):** $\mathcal{H}^{\mathrm{BSE}}_\bq$ inside the same resolvent via matrix-free Krylov solves.
