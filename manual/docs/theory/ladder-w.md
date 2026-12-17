# Ladder vertex corrections

`[gw] screening = "bse_ladder"` Vertex-corrected screening $W^{\mathrm{BSE}}$ summing electron–hole ladders inside $W$ for $G_0W_0$ and $\mathrm{QSG}\hat{W}$.
{: .page-summary }

RPA screens through independent electron–hole pairs, systematically underestimating dielectric constants and overshooting QSGW gaps [3, 4]—most severely in transition-metal oxides, wide-gap insulators, and excitonic insulators. Summing repeated electron–hole scattering upgrades $W^{\mathrm{RPA}}$ to $W^{\mathrm{BSE}}$ ($\hat{W}$) while preserving $\Sigma=iGW$ [1, 2, 4].

Vertex-corrected screening is inherently expensive, and previous implementations built the entire Bethe–Salpeter Hamiltonian $H_{\mathrm{BSE}}(\bq)$ explicitly on a small band subspace and inverted it to form the polarizability in a Wannier-function basis [4]. LORRAX speeds this up dramatically: because our matrix-free ISDF BSE engine never forms $H_{\mathrm{BSE}}(\bq)$, it computes the exact ladder polarizability across **many hundreds of bands**—the full $\chi^0$ window with zero subspace truncation.

## From RPA to the Bethe–Salpeter Hamiltonian {: #vertex }

In the [matrix form of $W^c_\bq(z)$](tangential-w.md#model-form), inserting the electron–hole ladder swaps only the two-particle Hamiltonian inside $W^c_\bq(z) = C(z\sigma - \mathcal{H}_\bq)^{-1}C^\dagger$:

$$
\begin{aligned}
W^c_\bq(z) &= C\big(z\sigma - \mathcal{H}_\bq\big)^{-1}C^\dagger, \\[4pt]
C_{\mu,\,mn\bk\bq} &= \sum_{\mu'} V_\bq(\mu,\mu')\,\psi^*_{m\bk}(\br_{\mu'})\,\psi_{n,\bk+\bq}(\br_{\mu'}).
\end{aligned}
$$

Setting $\mathcal{H}_\bq = \mathcal{H}^{\mathrm{RPA}}_\bq$ recovers RPA; substituting $\mathcal{H}^{\mathrm{BSE}}_\bq$ adds direct attraction mediated by static $W^{\mathrm{RPA}}(0)$. On closed-shell scalar crystals, $\mathcal{H}^{\mathrm{BSE}}$ splits into singlet ($D + 2V - W_d$) and triplet ($D - W_d$) blocks [5]; the spin-diagonal charge vertex couples exclusively to the singlet block.

LORRAX never forms $\mathcal{H}^{\mathrm{BSE}}_\bq$. Matrix-free GMRES solves $(z\sigma - \mathcal{H}^{\mathrm{BSE}}_\bq)^{-1}C^\dagger u_j$ directly per test potential $u_j$ and reads out via $C$, contracting exchange through $V_\bq(\mu,\nu)$ and direct attraction via $\bk$-grid FFT convolution with $W_\bR(\mu,\nu)$ ([BSE theory](../drivers/bse/theory.md#hx)). Every solve verifies its true residual.

## Tangential sampling and the q → 0 head {: #head }

Under `frequency_dependence = "tangential"`, GMRES yields complex-frequency samples $W^c_\bq(z_a)$ and derivatives $\partial_s W^c_\bq(z_a)$, while applying $\mathcal{H}^{\mathrm{BSE}}_\bq$ directly gives the exact high-frequency moments ([tangential W](tangential-w.md#sup-line)):

$$
M_1 = C\sigma\mathcal{H}^{\mathrm{BSE}}_\bq\sigma C^\dagger,
\qquad
M_3 = C\big(\sigma\mathcal{H}^{\mathrm{BSE}}_\bq\big)^3\sigma C^\dagger,
$$

matching $W^c_\bq(z) = M_1/z^2 + M_3/z^4 + \cdots$ under TRS ($M_0 = M_2 = 0$). Unconverged solves halt before pencil assembly.

At $\bq\to 0$, velocity elements contract with the BSE resolvent into a dressed $3\times 3$ tensor $\Xi_{ab}(z)$ already containing local fields and the ladder rung; mini-BZ averaging restores the macroscopic channel once ([q → 0 head](q0-head.md#sources)):

$$
\bar{W}^c_{00}(z)=\left\langle\frac{v(\bq)^2 q_a\Xi_{ab}(z)q_b}{1-v(\bq)q_a\Xi_{ab}(z)q_b}\right\rangle_{\mathrm{mBZ}}.
$$

In $\mathrm{QSG}\hat{W}$ (`calculation = "qsgw"`), each iteration rebuilds the RPA rung, QP ladder screening, and QP velocity head (`head_correction = "full"` requires `sc.head_update != "off"`).

## Matrix-free scaling {: #scaling }

Dense $N_t\times N_t$ BSE matrices ($N_t=n_v n_c N_k$) scale as $O(N_k^2)$ in memory and $O(N_k^3)$ in operations—prohibitive past a small valence/conduction window. Matrix-free ISDF actions scale as $O(N_\mu^2 N_k)$ in memory and $O(N_\mu^2 N_k\log N_k)$ in work, scaling cleanly to **many hundreds of bands** across the full $\chi^0$ window with zero truncation.

## Enabling $W^{\mathrm{BSE}}$ in LORRAX {: #lorrax }

Set `[gw] screening = "bse_ladder"`. Both $G_0W_0$ and $\mathrm{QSG}\hat{W}$ support `"tangential"`, `"cohsex"`, and `"gn_ppm"` on TRS-symmetric scalar or two-component insulators with orbit-closed points (and `data-file-schema.xml` on spinor decks).

??? note "Expert controls and datasets"
    - `[expert] screening_diagrams = "w_bse"` aliases `screening = "bse_ladder"`; `"w_rpa_resolvent"` swaps $\mathcal{H}^{\mathrm{RPA}}_\bq$ for one-shot cross-checks.
    - `tmp/interactions.h5` keeps the RPA rung in `W0_qmunu` and stores static ladder screening in `W0_ladder_qmunu` for `[expert] bse_screening_diagrams = "w_bse"`.
    - Tune `LORRAX_LADDER_PROBE_CHUNK` to cap GPU memory during probe solves.

## References

1. G. Strinati, *Riv. Nuovo Cimento* **11**, 1 (1988).
2. G. Onida, L. Reining, and A. Rubio, *Rev. Mod. Phys.* **74**, 601 (2002).
3. M. Shishkin, M. Marsman, and G. Kresse, *Phys. Rev. Lett.* **99**, 246403 (2007).
4. B. Cunningham *et al.*, *Phys. Rev. B* **108**, 165104 (2023).
5. M. Marsili *et al.*, *Phys. Rev. B* **103**, 155152 (2021).
