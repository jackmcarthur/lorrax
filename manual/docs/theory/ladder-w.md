# Ladder vertex corrections

`[gw] screening = "bse_ladder"` Screening with the electron–hole ladder via matrix-free products with the Bethe–Salpeter Hamiltonian.
{: .page-summary }

<div class="section-cards"></div>

## <span class="n">1</span> Vertex corrections in W {: #vertex }

RPA screens via independent electron–hole pairs, typically underestimating dielectric screening and overestimating QSGW gaps [3, 4]. Adding electron–hole attraction inserts the two-particle ladder vertex — the same series that binds excitons in BSE [1, 2]. In the [resolvent form of $W$](w-structure.md#resolvent), this replaces $H^{\mathrm{RPA}}$ with $H^{\mathrm{BSE}}$ (adding the static direct rung $W(0)$):

$$ W^c_\bq(z)=\phi_\bq\,(z-H_\bq)^{-1}\sigma\,\phi_\bq^\dagger,\qquad \phi_{mn\bk\bq}(\mu)=\sum_{\mu'}V_\bq(\mu,\mu')\,\psi^*_{m\bk}(\br_{\mu'})\,\psi_{n\bk+\bq}(\br_{\mu'}) \tag{1.1} $$

LORRAX evaluates ladder $W$ in one-shot GW (`calculation = "g0w0"`), using RPA $W(0)$ as the static rung and $\Sigma=iGW$ (no vertex in $\Sigma$, and no self-consistent ladder loop).

## <span class="n">2</span> Matrix-free resolvent, spin and head {: #products }

`bse.bse_stack_matvec.build_bse_stack_matvec`
{: .in-code }

<span id="branches"></span><span id="scalar-spin"></span>$H^{\mathrm{BSE}}_\bq$ is never formed. GMRES applies $(z-H_\bq)^{-1}\sigma\phi^\dagger_\bq r$ via matrix-free ISDF products (exchange through $V_\bq$, ladder through FFT convolution with $W_\bR$, [BSE theory §3](../drivers/bse/theory.md#hx)), keeping distinct resonant ($c(\bk+\bq)v(\bk)$) and antiresonant ($v(\bk+\bq)c(\bk)$) branches and checking true residuals on every solve (spinors quadruple $\Phi$; Krylov vectors add to peak memory):

$$ \mathcal C_{HX}\sim N_kN_\mu^2\,(n_v+n_c)+N_\mu^2\,N_k\log N_k,\qquad \mathcal M_{HX}\sim 16\,N_\mu^2N_k\ \text{bytes} \tag{2.1} $$

On closed-shell scalar WFNs, $H^{\mathrm{BSE}}$ decouples into singlet and triplet blocks [5]; the charge vertex projects solely onto the singlet (`2V` exchange, `-W_d` direct rung; `[bse] spin_channel = "triplet"` solves a separate excitation channel):

$$ A_S=D+2V-W_d,\qquad A_T=D-W_d \tag{2.2} $$

### <span class="n">2.3</span> Frequency treatments and the head {: #head }

Under `frequency_dependence = "tangential"`, GMRES solves supply $W^c$, exact $\partial_sW^c$, and ladder moments $M_1=\mathcal CH\mathcal B/2$, $M_3=\mathcal CH^3\mathcal B/2$ ([Analytic structure of W §4](w-structure.md#transfer)); unconverged solves stop the run before fitting. Velocity matrix elements build a $3\times 3$ microscopic tensor $\Xi(z)$ already containing local fields and the static ladder rung, so the $\bq\to 0$ head restores only the macroscopic Coulomb channel once before mini-BZ averaging (no second RPA wing fold, [q → 0 head §1.4](q0-head.md#sources)):

$$ \bar W^c_{00}(z)=\Big\langle\frac{v(\bq)^2\,q_a\Xi_{ab}(z)\,q_b}{1-v(\bq)\,q_a\Xi_{ab}(z)\,q_b}\Big\rangle_{\mathrm{mBZ}} \tag{2.3} $$

Under tangential screening, the scalar head is fitted with a validated positive pole sum; constant overrides (`vhead`, `whead_0freq`, `whead_imfreq`), `head_minibz_average = true`, and `mc_average_placement != "off"` are not supported.

## <span class="n">3</span> Cost against a dense kernel {: #scaling }

Matrix-free ISDF products scale as $N_k\log N_k$ per $\bq$ (vs. $N_k^2$ memory and $N_k^3$ time for a dense $N_t\times N_t$ kernel) and run over the entire $\chi^0$ band window without subspace truncation:

| One $\bq$, $n_v=100$, $n_c=900$, $N_k=12^3$, $N_\mu=4000$ | Memory |
|---|---|
| Dense kernel ($N_t=1.56\times 10^8$, complex128) | $16N_t^2\approx 0.39$ EB |
| Matrix-free: $W_\bR$ + one $\Phi$ / band values $\psi$ | $0.88$ TB / $0.11$ TB |

## <span class="n">4</span> In LORRAX {: #lorrax }

Omit `[gw] screening` ([keyword](../drivers/gw/keywords.md#screening)) for default Dyson RPA, or set `"bse_ladder"` (1.1 with $H^{\mathrm{BSE}}$) or `"w_rpa_resolvent"` (1.1 with $H^{\mathrm{RPA}}$ cross-check under `cohsex`/`gn_ppm`).

- **Scope & limits:** `"bse_ladder"` supports `"cohsex"`, `"gn_ppm"`, `"mpa"`, and `"tangential"` (`"hf"` and `"hl_ppm"` unsupported), and is **one-shot only** (`calculation = "g0w0"`; `"qsgw"` stops with an error). It requires an insulator, orbit-closed centroids, scalar or 2c WFNs (`relativity = "4c"` unsupported), and verified TRS (2c WFNs need a matching QE `data-file-schema.xml`, [Symmetry record](../using/inputs-from-dft.md#schema)).
- **Downstream $W(0)$:** $\Sigma$ uses ladder $W$, while `W0_qmunu`, `whead`, and `W0_lr` retain RPA $W(0)$ (`W0_ladder_qmunu` is also saved under `cohsex`/`gn_ppm`). BSE reads RPA $W(0)$ unless `[expert] bse_screening_diagrams = "w_bse"` ([BSE keywords](../drivers/bse/keywords.md#bse_screening_diagrams)); [BerkeleyGW kernel export](../drivers/berkeleygw-export.md#bsemat) and downfold always require RPA $W(0)$.
- **Cost (1 node, 4× A100, Si SOC, COHSEX, `head_correction = "off"`):** $4^3$ (28 bands, $N_\mu=480$): 17 s RPA / 62 s `w_rpa_resolvent` / 203 s `bse_ladder`; $6^3$ (68 bands, $N_\mu=756$): 22 s / 963 s / ~63 min (projected). Tune block memory with `[expert] ladder_probe_chunk` ([keyword](../drivers/gw/keywords.md#ladder_probe_chunk)).

## Notation {: #notation }

| Symbol | Meaning |
|---|---|
| $H^{\mathrm{RPA}}, H^{\mathrm{BSE}}$; $\phi_{mn\bk\bq}, \sigma$ | particle–hole Hamiltonians; pair potential and occupation differences |
| $\Phi_\bk(\br_\mu,\br_\nu), W_\bR(\mu,\nu)$; $N_t, n_v, n_c, N_k, N_\mu$ | trial pair amplitude, static $W(0)$; transitions, bands, $\bk$-points, centroids |

## References {: #refs }

1. G. Strinati, Riv. Nuovo Cimento 11, 1 (1988).
2. G. Onida, L. Reining and A. Rubio, Rev. Mod. Phys. 74, 601 (2002).
3. M. Shishkin, M. Marsman and G. Kresse, Phys. Rev. Lett. 99, 246403 (2007).
4. B. Cunningham *et al.*, Phys. Rev. B 108, 165104 (2023).
5. M. Marsili *et al.*, Phys. Rev. B 103, 155152 (2021).
