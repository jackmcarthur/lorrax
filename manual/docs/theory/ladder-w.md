# Ladder vertex corrections

`[gw] screening = "bse_ladder"` Vertex-corrected screening $W^{\mathrm{BSE}}$ summing electron–hole ladder diagrams inside $W$ for $G_0W_0$ and $\mathrm{QSG}\hat{W}$.
{: .page-summary }

The random-phase approximation screens the Coulomb interaction through independent virtual electron–hole pairs. Omitting their mutual attraction systematically underestimates dielectric constants and overshoots quasiparticle gaps in QSGW [3, 4]. That omission bites hardest whenever excitonic correlation reshapes screening itself—in strongly correlated transition-metal and ionic oxides, wide-gap insulators, and excitonic insulators bordering a condensate. Summing repeated electron–hole scattering inside the polarizability upgrades $W^{\mathrm{RPA}}$ to $W^{\mathrm{BSE}}$ ($\hat{W}$) while preserving $\Sigma=iGW$ [1, 2, 4].

## From RPA to the Bethe–Salpeter resolvent {: #vertex }

In the [resolvent form of $W$](w-structure.md#resolvent) used by the [tangential W model](tangential-w.md), inserting the electron–hole ladder swaps only the two-particle Hamiltonian inside $W^c_\bq(z) = U^\dagger(z\sigma - \mathcal{H}_\bq)^{-1}U$:

$$
W^c_\bq(z) = U^\dagger\big(z\sigma - \mathcal{H}_\bq\big)^{-1}U,
\qquad
U_{mn\bk\bq}(\mu) = \sum_{\mu'} V_\bq(\mu,\mu')\,\psi_{m\bk}(\br_{\mu'})\,\psi^*_{n,\bk+\bq}(\br_{\mu'}).
$$

Setting $\mathcal{H}_\bq = \mathcal{H}^{\mathrm{RPA}}_\bq$ (transition energies plus bare exchange) recovers RPA screening. Substituting $\mathcal{H}^{\mathrm{BSE}}_\bq$, which adds direct electron–hole attraction mediated by static $W^{\mathrm{RPA}}(0)$, sums the full electron–hole ladder inside $W$. On closed-shell scalar crystals, $\mathcal{H}^{\mathrm{BSE}}$ splits into singlet ($A_S = D + 2V - W_d$) and triplet ($A_T = D - W_d$) blocks [5]; because the charge vertex is spin-diagonal, $W^{\mathrm{BSE}}$ couples exclusively to the singlet resolvent.

LORRAX never forms $\mathcal{H}^{\mathrm{BSE}}_\bq$. Matrix-free GMRES evaluates $(z\sigma - \mathcal{H}^{\mathrm{BSE}}_\bq)^{-1}U q_j$ directly for each spatial test potential $q_j$: bare exchange contracts through $V_\bq(\mu,\nu)$, while direct attraction convolves pair amplitudes $\Phi_\bk(\br_\mu,\br_\nu)$ with $W_\bR(\mu,\nu)$ via $\bk$-grid FFTs ([BSE theory](../drivers/bse/theory.md#hx)). Resonant and antiresonant branches keep distinct orbitals and energies, and every solve verifies its true residual.

## Tangential sampling and the q → 0 head {: #head }

Under `frequency_dependence = "tangential"`, matrix-free GMRES yields every support sample $W^c_\bq(z_a)$ and exact derivative $\partial_s W^c_\bq(z_a)$, while applying $H^{\mathrm{BSE}}_\bq$ gives exact ladder moments $M_1=\mathcal{C}H\mathcal{B}/2$ and $M_3=\mathcal{C}H^3\mathcal{B}/2$ ([analytic structure of W](w-structure.md#transfer)). Unconverged solves halt before fitting the Loewner pencil.

At $\bq\to 0$, velocity elements contract with the BSE resolvent into a dressed $3\times 3$ tensor $\Xi_{ab}(z)$. Because $\Xi(z)$ already contains local fields and the ladder rung, the head restores the macroscopic Coulomb channel once before mini-BZ averaging ([q → 0 head](q0-head.md#sources)):

$$
\bar{W}^c_{00}(z)=\left\langle\frac{v(\bq)^2 q_a\Xi_{ab}(z)q_b}{1-v(\bq)q_a\Xi_{ab}(z)q_b}\right\rangle_{\mathrm{mBZ}}.
$$

In self-consistent $\mathrm{QSG}\hat{W}$ (`calculation = "qsgw"`), each map rebuilds the RPA rung, QP-basis ladder resolvent, and QP velocity head (`head_correction = "full"` requires `sc.head_update != "off"`).

## Matrix-free scaling {: #scaling }

A dense $N_t\times N_t$ Bethe–Salpeter kernel ($N_t=n_v n_c N_k$) scales as $O(N_k^2)$ in memory and $O(N_k^3)$ in operations—an untenable $0.39\ \mathrm{EB}$ on a $12^3$ mesh ($n_v=100$, $n_c=900$). Matrix-free ISDF products scale as $O(N_\mu^2 N_k\log N_k)$ in work and $O(N_\mu^2 N_k)$ in memory (under $1\ \mathrm{TB}$ across the mesh), spanning the full $\chi^0$ band window with zero truncation.

## Enabling $W^{\mathrm{BSE}}$ in LORRAX {: #lorrax }

Activate ladder screening in `lorrax.in` via `[gw] screening = "bse_ladder"`—or equivalently `[expert] screening_diagrams = "w_bse"` (with `"w_rpa_resolvent"` for one-shot cross-checks). Both $G_0W_0$ and $\mathrm{QSG}\hat{W}$ support `"tangential"`, `"cohsex"`, and `"gn_ppm"`, requiring a time-reversal-symmetric scalar or two-component insulator, orbit-closed points, and a bound `data-file-schema.xml` on spinor decks.

While $\Sigma$ uses $W^{\mathrm{BSE}}$, `tmp/interactions.h5` keeps the RPA rung in `W0_qmunu` (storing static ladder screening as `W0_ladder_qmunu` on static/PPM runs for `[expert] bse_screening_diagrams = "w_bse"`). Solving $N_\mu$ probes per irreducible $\bq$ and frequency makes ladder screening costlier than Dyson RPA; tune `LORRAX_LADDER_PROBE_CHUNK` to cap GPU memory.

## References

1. G. Strinati, *Riv. Nuovo Cimento* **11**, 1 (1988).
2. G. Onida, L. Reining, and A. Rubio, *Rev. Mod. Phys.* **74**, 601 (2002).
3. M. Shishkin, M. Marsman, and G. Kresse, *Phys. Rev. Lett.* **99**, 246403 (2007).
4. B. Cunningham *et al.*, *Phys. Rev. B* **108**, 165104 (2023).
5. M. Marsili *et al.*, *Phys. Rev. B* **103**, 155152 (2021).
