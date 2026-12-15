# Ladder vertex corrections

`[gw] screening = "bse_ladder"` Screening with the electron–hole ladder vertex via matrix-free resolvent solves with the Bethe–Salpeter Hamiltonian.
{: .page-summary }

The RPA screens the Coulomb interaction by independent electron–hole pairs. When the electron and the hole of each virtual pair attract each other, the response of the system grows, and the screened interaction changes accordingly. In the language of diagrams this attraction is the ladder series of the two-particle vertex, the same series that produces bound excitons in the Bethe–Salpeter equation [1, 2]. Setting `[gw] screening = "bse_ladder"` includes these electron–hole ladder diagrams inside $W$ for insulating GW calculations—both one-shot $G_0W_0$ (`calculation = "g0w0"`) and quasiparticle self-consistent $\mathrm{QSG\hat{W}}$ (`calculation = "qsgw"`)—correcting much of RPA's underestimation of dielectric screening while keeping $\Sigma = iGW$ and using the current map's RPA $W(0)$ as the static rung.

## From the RPA to the Bethe–Salpeter resolvent {: #vertex }

In a self-consistent GW calculation, RPA screening typically underestimates dielectric constants and overestimates quasiparticle band gaps [3, 4]. Within the [resolvent form of $W$](w-structure.md#resolvent), inserting the electron–hole ladder is simply a change of particle–hole Hamiltonian:

$$
W^c_\bq(z) = \phi_\bq\,(z - H_\bq)^{-1}\sigma\,\phi_\bq^\dagger,
\qquad
\phi_{mn\bk\bq}(\mu) = \sum_{\mu'} V_\bq(\mu,\mu')\,\psi^*_{m\bk}(\br_{\mu'})\,\psi_{n\bk+\bq}(\br_{\mu'}).
$$

Using $H_\bq = H^{\mathrm{RPA}}_\bq$ (transition energies plus bare exchange) recovers standard RPA screening. Replacing it with $H_\bq = H^{\mathrm{BSE}}_\bq$, which adds the direct attraction mediated by static RPA $W(0)$, sums the complete electron–hole ladder in $W$ [4]. LORRAX evaluates this ladder screening with $\Sigma = iGW$ (no vertex in $\Sigma$) in both one-shot $G_0W_0$ and self-consistent $\mathrm{QSG\hat{W}}$ (`calculation = "qsgw"`), rebuilding the live per-map RPA $W(0)$ rung, QP-basis BSE ladder resolvent, and QP velocity head on every iteration.

The matrix $H^{\mathrm{BSE}}_\bq$ is never constructed explicitly. Instead, GMRES solves $(z - H_\bq)^{-1}\sigma\phi^\dagger_\bq r$ for each probe vector $r$ using matrix-free ISDF products: the bare exchange term contracts through $V_\bq$, while the direct ladder term forms the pair amplitude $\Phi_\bk(\br_\mu,\br_\nu)$, convolves it with $W_\bR(\mu,\nu)$ by FFT across the $\bk$-grid, and transforms back ([BSE theory](../drivers/bse/theory.md#hx)). At momentum transfer $\bq$, the resonant $c(\bk+\bq)v(\bk)$ and antiresonant $v(\bk+\bq)c(\bk)$ branches keep their own distinct orbitals, energies, and vertices without assuming real wavefunctions, and every GMRES solve verifies its true residual. For $N_t = n_v n_c N_k$ transitions, one matrix-free product scales as

$$
\mathcal{C}_{HX} \sim N_k N_\mu^2(n_v + n_c) + N_\mu^2 N_k \log N_k,
\qquad
\mathcal{M}_{HX} \sim 16 N_\mu^2 N_k\ \text{bytes}
$$

globally across the processor mesh, with two-component spinors multiplying $\Phi$ storage by four and Krylov subspace vectors adding to peak memory.

For a closed-shell scalar calculation without spin–orbit coupling, $H^{\mathrm{BSE}}$ decouples into a singlet block and three equivalent triplet blocks [5]:

$$
A_S = D + 2V - W_d, \qquad A_T = D - W_d,
$$

with matching exchange weights in the coupling blocks. The charge vertex is the identity in spin space. It projects onto the normalized singlet with amplitude $\sqrt{2}$ and has no projection onto any triplet, so $W = v + v\chi v$ needs only the singlet resolvent. The spin factor of 2 multiplies only the bare exchange $V$, never the screened direct attraction $W_d$ (triplet optical excitations are computed separately in BSE via `[bse] spin_channel = "triplet"`).

## Tangential sampling and the q → 0 head {: #head }

Under `frequency_dependence = "tangential"`, matrix-free GMRES solves supply every support sample $W^c_\bq(z_a)$ and its exact frequency derivative $\partial_s W^c_\bq(z_a)$, while applying $H^{\mathrm{BSE}}_\bq$ directly yields the exact ladder moments $M_1 = \mathcal{C} H \mathcal{B}/2$ and $M_3 = \mathcal{C} H^3 \mathcal{B}/2$ ([analytic structure of W](w-structure.md#transfer)). Any unconverged GMRES solve stops the run before the Loewner pencil is fitted.

At $\bq \to 0$, velocity matrix elements build a $3\times 3$ microscopic response tensor $\Xi_{ab}(z)$ from the full BSE resolvent. Because $\Xi(z)$ already includes both local-field effects and the static ladder rung, the head restores only the macroscopic long-wavelength Coulomb channel once before averaging over the mini-BZ—avoiding any second RPA wing fold ([the q → 0 head](q0-head.md#sources)):

$$
\bar{W}^c_{00}(z) = \left\langle \frac{v(\bq)^2\,q_a \Xi_{ab}(z)\,q_b}{1 - v(\bq)\,q_a \Xi_{ab}(z)\,q_b} \right\rangle_{\mathrm{mBZ}}.
$$

On the tangential route, this scalar head is fitted with a validated positive pole sum. Constant head overrides (`vhead`, `whead_0freq`, `whead_imfreq`), `head_minibz_average = true`, and non-`"off"` values of `mc_average_placement` are not supported with ladder screening. Under self-consistent $\mathrm{QSG\hat{W}}$ (`calculation = "qsgw"`), `head_correction = "full"` requires a live QP velocity update (`sc.head_update` set to `"berry"`/`"parallel_transport"`, `"interband_commutator"`, or `"dft_velocity"`); setting `sc.head_update = "off"` is refused (`GATE w_bse_sc_head_requires_velocity`) because contracting unrotated DFT dipoles against a rotated QP ladder resolvent mixes incompatible bases.

## Scaling compared with a dense kernel {: #scaling }

Building a dense $N_t \times N_t$ Bethe–Salpeter kernel at each $\bq$ requires $O(N_k^2)$ memory and $O(N_k^3)$ operations, which quickly becomes impossible when hundreds of empty bands are included. Matrix-free ISDF products instead grow as $N_k\log N_k$ per $\bq$ and operate across the entire $\chi^0$ band window. In effect, the Bethe–Salpeter equation is solved over hundreds of bands so that the screened interaction is converged with respect to the transition subspace, leaving only the band window itself to converge.

| One $\bq$, $n_v = 100$, $n_c = 900$, $N_k = 12^3$, $N_\mu = 4000$ | Memory |
|---|---|
| Dense kernel ($N_t = 1.56\times 10^8$, complex128) | $16 N_t^2 \approx 0.39$ EB |
| Matrix-free: $W_\bR$ and one trial $\Phi$ | $2 \times 16 N_\mu^2 N_k \approx 0.88$ TB |
| Matrix-free: band values $\psi$ at the centroids | $16 N_k(n_v + n_c)N_\mu \approx 0.11$ TB |

The matrix-free figures reflect one scalar trial vector; spinor branches, probe block widths, and Krylov vectors add to actual peak memory.

## Using ladder screening in LORRAX {: #lorrax }

Set `[gw] screening = "rpa"` (default, or omitted) for Dyson RPA screening, or `[gw] screening = "bse_ladder"` to include the electron–hole ladder. `"w_rpa_resolvent"` is also accepted for one-shot `"cohsex"` and `"gn_ppm"` cross-checks using $H^{\mathrm{RPA}}$ inside the matrix-free resolvent.

One-shot ladder screening (`calculation = "g0w0"`) supports `"tangential"`, `"cohsex"`, `"gn_ppm"`, and `"mpa"`, whereas `"hf"` and `"hl_ppm"` are unsupported. Self-consistent ladder screening (`calculation = "qsgw"`, $\mathrm{QSG\hat{W}}$) supports `"tangential"`, `"cohsex"`, and `"gn_ppm"`; it refuses `"mpa"` (`GATE w_bse_mpa_sc_unimplemented`) and requires `sc.head_update != "off"` whenever `head_correction = "full"` (`GATE w_bse_sc_head_requires_velocity`). Both routes require an insulator, orbit-closed centroids, scalar or two-component wavefunctions (`relativity = "4c"` is unsupported), and verified time-reversal symmetry. For two-component wavefunctions, that symmetry verdict is read from Quantum ESPRESSO's `data-file-schema.xml` ([symmetry record](../using/inputs-from-dft.md#schema)); without a matching schema, TRS is treated as broken and ladder screening stops with an error.

During a ladder GW run, $\Sigma$ uses ladder $W$ at every frequency and in the $\bq\to 0$ head, while the ISDF tensor file retains RPA $W(0)$ in `W0_qmunu`, `whead`, and `W0_lr` (under `"cohsex"` and `"gn_ppm"`, the ladder static screening is also saved separately as `W0_ladder_qmunu` and `whead_ladder`). Downstream BSE runs read RPA $W(0)$ by default unless you opt in with `[expert] bse_screening_diagrams = "w_bse"` ([BSE keywords](../drivers/bse/keywords.md#bse_screening_diagrams)); [BerkeleyGW kernel export](../drivers/berkeleygw-export.md#bsemat) and downfolding always require RPA $W(0)$.

Because each frequency requires solving $N_\mu$ probe columns per irreducible $\bq$, ladder screening is substantially more expensive than Dyson RPA. Measured screening-stage wall times on one node with four A100 GPUs for silicon with spin–orbit coupling under COHSEX (one frequency, `head_correction = "off"`) illustrate the scaling:

| $N_k$ | Bands | $N_\mu$ | RPA (default) | `w_rpa_resolvent` | `bse_ladder` |
|---|---|---|---|---|---|
| $4^3$ | 28 | 480 | 17 s | 62 s | 203 s |
| $6^3$ | 68 | 756 | 22 s | 963 s | ~63 min (projected from 623 of 3024 blocks) |

Adjust `[expert] ladder_probe_chunk` ([GW keywords](../drivers/gw/keywords.md#ladder_probe_chunk)) to bound per-block GPU memory without changing total arithmetic work.

## References

1. G. Strinati, *Riv. Nuovo Cimento* **11**, 1 (1988).
2. G. Onida, L. Reining, and A. Rubio, *Rev. Mod. Phys.* **74**, 601 (2002).
3. M. Shishkin, M. Marsman, and G. Kresse, *Phys. Rev. Lett.* **99**, 246403 (2007).
4. B. Cunningham, M. Grüning, D. Pashov, and M. van Schilfgaarde, *Phys. Rev. B* **108**, 165104 (2023).
5. M. Marsili, A. Molina-Sánchez, M. Palummo, D. Sangalli, and A. Marini, *Phys. Rev. B* **103**, 155152 (2021).
