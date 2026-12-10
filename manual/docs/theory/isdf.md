# ISDF and V(q)

`gw.isdf_fitting` Pair-density interpolation on $N_\mu$ real-space points and the bare Coulomb interaction in the $\zeta$ basis.
{: .page-summary }

<div class="section-cards"></div>

## <span class="n">1</span> Interpolating pair densities {: #isdf-pairs }

LORRAX compresses every two-particle operator onto $N_\mu$ real-space points $\br_\mu$ using band-independent interpolation vectors $\zeta_{\bq\mu}(\br)$, fitted once per run [1, 2].
{: .intro }

### <span class="n">1.1</span> The interpolation ansatz {: #isdf-ansatz }

For transfer $\bq$, products of a left state $m$ at $\bk$ and a right state $n$ at $\bk+\bq$ are approximated by:

$$
\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br) \approx \sum_\mu \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n\bk+\bq}(\br_\mu). \tag{1.1}
$$

In `lorrax.toml`, `[gw]` auto-discovers a unique `centroids_frac_*.txt` in the run directory when `centroids_file` is omitted (legacy INI defaults to `centroids_frac.txt`). Points lie on the FFT grid or on the fine lattice (`# centroid lattice: M1 M2 M3`) from [Coulomb refinement](centroid-selection.md#cs-refine). Space-group closure ([Centroid selection §5](centroid-selection.md#cs-symmetry)) restricts the fit to the irreducible $\bq$-wedge (§2.5); one $\zeta_{\bq\mu}$ set covers $\chi^0$, $W$, $\Sigma^x$, $\Sigma^c$, and BSE.

### <span class="n">1.2</span> Band windows {: #isdf-windows }

`gw.gw_init.zeta_fit_band_ranges`
{: .in-code }

The fit trains on $L = [0, b_3)$ (all occupied bands plus the $\Sigma$ conduction window) and $R = [0, b_4)$ with $b_4 = \max(\texttt{number\_bands\_chi}, \texttt{number\_bands\_sigma})$, so every occupied product $|\psi_{n\bk}|^2$ and every $\chi^0/\Sigma$ pair is trained. `zeta_nband` narrows only the right fit window without changing band sums.

!!! warning "Window validation errors"
    - `zeta_nband` outside $[b_3, b_4]$ (cannot widen the fit or exclude states in the QP matrix).
    - Centroid selection windows dropping occupied bands (shorter conduction windows or missing headers log a warning).
    - A window edge cutting a degenerate multiplet or landing on the last band of `WFN.h5` ([Band counts](../using/inputs-from-dft.md#bands)).

## <span class="n">2</span> The $\zeta$ fit {: #isdf-fit }

$\zeta_{\bq\mu}(\bG)$ is the least-squares solution of Eq. (1.1) solved directly in $\bG$ space through factored window projectors, without storing full real-space $\psi(\br)$ or $\zeta(\br)$.
{: .intro }

<figure class="flowchart" markdown>
[![ζ fit and bare Coulomb (route G)](../assets/figures/g1.png)](../assets/figures/g1.png)
<figcaption><strong>Fig. G1.</strong> $\zeta$ fit and bare Coulomb build: evaluate $\psi$ at centroids and form projectors $P^X_\bk(\br_\mu,\bG)$ (1); build $C_\bq$ and $Z_\bq(\br_\mu,\bG)$ by $\bk$-convolution and solve per $\bG$-tile (2); contract $\zeta(\bG)$ with $v(\bq+\bG)$ (3).</figcaption>
</figure>

### <span class="n">2.1</span> Normal equations {: #isdf-normal }

`isdf.core.c_q_from_psi_sm`
{: .in-code }

With $\rho_{mn\bk}(\br) = \psi^*_{m\bk}(\br)\psi_{n\bk+\bq}(\br)$ and plane-wave coefficients $c_{n\bk}(\bG)$, least squares yields $\sum_\nu C_\bq(\br_\mu,\br_\nu)\,\zeta_{\bq\nu}(\bG) = Z_\bq(\br_\mu,\bG)$:

$$
C_\bq(\br_\mu,\br_\nu) = \frac{1}{N_k}\sum_\bk\sum_{m\in L,\,n\in R} \overline{\rho_{mn\bk}(\br_\mu)}\,\rho_{mn\bk}(\br_\nu), \qquad
Z_\bq(\br_\mu,\bG) = \frac{1}{N_k}\sum_\bk\sum_{m\in L,\,n\in R} \overline{\rho_{mn\bk}(\br_\mu)}\,\rho_{mn\bk}(\bq+\bG). \tag{2.1}
$$

The double band sum factors through one GEMM-built projector per window (spinor indices contracted open; §5.1):

$$
P^X_\bk(\br_\mu,\bG) = \sum_{n\in X} \psi_{n\bk}(\br_\mu)\,\overline{c_{n\bk}(\bG)}, \qquad
\psi_{n\bk}(\br_\mu) = \frac{1}{\sqrt{N}}\sum_\bG c_{n\bk}(\bG)\,e^{i(\bk+\bG)\cdot\br_\mu}. \tag{2.2}
$$

### <span class="n">2.2</span> The $\bk$ sum as an FFT {: #isdf-kconv }

`isdf.zeta_mubatch.make_route_g_kernel`
{: .in-code }

The $\bk$-sums in Eq. (2.1) are periodic correlations evaluated in $N_k \log N_k$ steps via Born–von Kármán transforms:

$$
P^X_\bR = \frac{1}{N_k}\sum_\bk e^{-i\bk\cdot\bR} P^X_\bk, \qquad
C_\bq = \sum_\bR e^{-i\bq\cdot\bR}\,P^L_\bR\,\overline{P^R_\bR} = \frac{1}{N_k}\sum_\bk P^L_\bk\,\overline{P^R_{\bk+\bq}}. \tag{2.3}
$$

For $Z_\bq$, centroid batches transform to real-space planes, multiply inside the $\bk$-convolution, and transform back onto the $\zeta$ sphere $|\bq+\bG|^2 \le E_\zeta$. Projectors are built on IBZ $\bk$-points and unfolded on load ([Symmetry](symmetry.md)).

### <span class="n">2.3</span> Conjugation closure {: #isdf-closure-conj }

`isdf.core.complete_ordered_pair_normal_equations`
{: .in-code }

Since conjugation maps $LR$ at $\bq$ to $RL$ at $-\bq$, the fit solves the conjugation-closed equations:

$$
C_\bq \leftarrow C_\bq + \overline{C_{-\bq}}, \qquad Z_\bq \leftarrow Z_\bq + \overline{Z_{-\bq}}. \tag{2.4}
$$

### <span class="n">2.4</span> Conditioning {: #isdf-rcond }

`isdf.cplus.factor`
{: .in-code }

Charge fitting uses a rank-truncated pseudo-inverse keeping $\lambda > \epsilon_\zeta \lambda_{\max}$ per $\bq$ ($\epsilon_\zeta = \texttt{zeta\_rcond}$, default `1e-8`):

$$
C_\bq^{+} = B B^\dagger, \qquad B = U_{\mathrm{keep}}\,\Lambda_{\mathrm{keep}}^{-1/2}, \qquad \kappa_{\mathrm{eff}} = \lambda_{\max}/\lambda_{\min}^{\mathrm{kept}} \le 1/\epsilon_\zeta. \tag{2.5}
$$

The cutoff never splits a degenerate multiplet: any straddled block is dropped intact (`[spectral-closure]` warning) to preserve $C_{S\bq}$ symmetry. Default `gwjax.out` logs a one-line `zeta Gram` summary (`max kappa_eff`, `discarded weight`, `max dropped/q`, `[PASS]`); per-$\bq$ `[zeta rank_truncate]` lines appear under `LORRAX_DEBUG_PRINT=1`. If a binding cut drops eigenvalues with $\kappa_{\mathrm{eff}} > 10^8$ or discards $> 10^{-3}$ of $\mathrm{tr}|C_\bq|$, the run stops (`LORRAX_RANK_POLICY`; reduce $N_\mu$ or raise `zeta_rcond`). Nonzero `zeta_ridge` is unsupported. `tmp/zeta_q.h5` is reused only when the stored centroid rows/lattice and all provenance fields (`zeta_rcond`, WFN, windows, cutoffs, spinors) match.

### <span class="n">2.5</span> Irreducible $\bq$ {: #isdf-qirr }

`gw.qgrid_symmetry.resolve_qgrid_symmetry_tables`
{: .in-code }

On orbit-closed centroids, $C_\bq$ and $\zeta_{\bq\mu}$ are fitted on the irreducible $\bq$-wedge and $V_\bq$ unfolds via centroid permutations and wrap phases ([Symmetry](symmetry.md)); unclosed sets fall back to full-zone $\bq$ with a warning.

## <span class="n">3</span> Bare Coulomb in the $\zeta$ basis {: #isdf-v }

$V_\bq(\mu,\nu)$ is contracted in $\bG$ space while solving $\zeta$ tiles.
{: .intro }

### <span class="n">3.1</span> $V(\bq)$ {: #isdf-vq }

`isdf.zeta_mubatch.ZetaG.contract_v`
{: .in-code }

In Rydberg, with $E_V$ = `bare_coulomb_cutoff` (default `ecutwfc`) and $v(\bq+\bG)$ from `vcoul` (3D bulk, 2D `[system] coulomb_truncation = "slab"` / legacy `sys_dim = 2`, or 0D `"box"`):

$$
V_\bq(\mu,\nu) = \sum_{|\bq+\bG|^2 \le E_V} \zeta^*_{\bq\mu}(\bG)\, v(\bq+\bG)\, \zeta_{\bq\nu}(\bG), \qquad v(\bq+\bG) = \frac{8\pi}{|\bq+\bG|^2}\ \text{(3D bulk)}. \tag{3.1}
$$

Contracting via $\zeta$ keeps round-off linear in $\kappa(C)$ instead of quadratic.

### <span class="n">3.2</span> The solve by $\bG$ tiles {: #isdf-gspace }

`isdf.zeta_mubatch.ZetaG._contract_v_face`
{: .in-code }

$C_\bq^{+}$ acts one $\bG$-tile at a time and accumulates directly into Eq. (3.1):

$$
\zeta_{\bq\mu}(\bG) = \sum_\nu C^{+}_\bq(\br_\mu,\br_\nu)\, Z_\bq(\br_\nu,\bG), \qquad |\bq+\bG|^2 \le E_\zeta, \tag{3.2}
$$

with $E_\zeta$ = `zeta_cutoff` (default `ecutwfc`). Both `[gw] write_restart_tensors` and `[expert] write_zeta_file` default to `true`, writing `tmp/zeta_q.h5` alongside `tmp/isdf_tensors_<N>.h5` (set `[expert] write_zeta_file = false` to skip it). `bare_coulomb_cutoff <= zeta_cutoff <= ecutrho` is enforced at startup.

### <span class="n">3.3</span> Head slots and the full zone {: #isdf-head }

`gw.v_q_g_flat.compute_all_V_q_g_flat`
{: .in-code }

In 3D bulk (`mc_average_vcoul_body = true`), the $\bG$ slot closest to $\bq+\bG=0$ uses the mini-BZ average $\langle v \rangle$, and $\zeta(\bG=0)$ is kept for the $\bq\to 0$ head ([q → 0 head](q0-head.md)). $V_{-\bq} = \overline{V_\bq}$ holds independently of time reversal.

## <span class="n">4</span> Accuracy {: #isdf-accuracy }

Default Coulomb-weighted refinement (`--refine auto`, `n_centroids = auto`) uses the phase-space count rule ([Centroid selection §4.3](centroid-selection.md#cs-count)) to cut $N_\mu$ by **32–56%** ($1.65\times$ in the count rule) vs unrefined pools across 17 crystals and a monolayer. Eq. (4.1) and Figs. 4.1–4.2 calibrate the unrefined FFT-grid baseline and 4c current channel, where errors decay smoothly without a plateau up to the pair-density rank.
{: .intro }

### <span class="n">4.1</span> The unrefined centroid budget {: #isdf-budget }

`centroid.production_output.centroid_budget`
{: .in-code }

With $L$ and $B$ the window widths (Kramers pairs on spinors), the conservative upper bound for 5 meV RMS $\Sigma^x$ on **unrefined** points is:

$$
N_\mu \approx 4S, \qquad S = \big(L^{1/3} + B^{1/3}\big)^3. \tag{4.1}
$$

Across ten materials, unrefined 5 meV RMS $\Sigma^x$ needed $1.4S$–$4.0S$ (bcc Fe sets $4S$), so $4S$ over-spends by up to $2.8\times$ in $N_\mu$ ($\sim 20\times$ in $N_\mu^3$ work). Production runs should use `n_centroids = auto` with refinement.

### <span class="n">4.2</span> Error against $N_\mu$ {: #isdf-error }

On the magnetic slabs of Fig. 4.1, unrefined sketched QRCP reaches 5 meV RMS $\Sigma^x$ at $1.4$–$1.9S$; worst-state errors depend strongly on point positions.

<figure class="flowchart" markdown>
[![Σx error against N_μ/S](../assets/figures/theory-isdf-sigmax-accuracy.png)](../assets/figures/theory-isdf-sigmax-accuracy.png)
<figcaption><strong>Fig. 4.1.</strong> RMS (top) and max (bottom) $\Sigma^x$ error within 10 eV of $\mu$ vs unrefined $N_\mu/S$ for $\mathrm{CrI}_3$ 8×8, $\mathrm{NiPS}_3$ 6×4, and CrSBr 16×12 (diamonds: sketched QRCP; dashed: 5 meV).</figcaption>
</figure>

The 4c transverse exchange $\Sigma^B$ (§5.2) converges smoothly against exact plane-wave $\Sigma^B$ down to 0.003% (1% RMS at $1.65S$ on $\mathrm{MoS}_2$, $1.11S$ on $\mathrm{CrI}_3$).

<figure class="flowchart" markdown>
[![Σ^B error against N_μ/S](../assets/figures/theory-isdf-sigmab-convergence.png)](../assets/figures/theory-isdf-sigmab-convergence.png)
<figcaption><strong>Fig. 4.2.</strong> Diagonal RMS relative error of transverse $\Sigma^B$ vs plane-wave reference against current-mode $N_\mu/S$ for $\mathrm{MoS}_2$ 3×3 (SOC, $S=226$) and ferromagnetic $\mathrm{CrI}_3$ 6×6 ($S=769$).</figcaption>
</figure>

### <span class="n">4.3</span> Out to the complete basis {: #isdf-complete }

The numerical rank $r$ of $C_\bq$ caps useful points; surplus directions are dropped by Eq. (2.5). On complete-basis Si WFNs, $r$ grows without plateau to $0.82$–$0.98\,N_\bG(4E_{\mathrm{wfc}})$—ISDF compresses truncated band sums, not complete plane-wave bases.

### <span class="n">4.4</span> The selection window {: #isdf-selection-window }

Selecting centroids on a narrower window than GW sums over breaks $\Sigma^c$ even when $\Sigma^x$ and $C_\bq$ rank look healthy ($\mathrm{MoS}_2$ 4×4×1, 30 Ry, 1024 bands, fixed 897-orbit budget, $N_\mu \approx 10\,000$):

| Selection window | Pool rank | `eqp0` gap (eV) | `eqp1` gap (eV) |
|---|---|---|---|
| `(0, 52)` | 630 / 897 | 0.364 | −0.364 |
| `(0, 256)` | 897 / 897 | 3.135 | 3.071 |
| `(0, 1024)` | 897 / 897 | 3.723 | 3.455 |

Always keep the right selection window at all bands in `WFN.h5`.

## <span class="n">5</span> Spinors and four-current channels {: #isdf-spin }

Spinor indices contract inside projectors; 4c bispinor GW adds three transverse-current $\zeta$ fits on FFT-grid current centroids.
{: .intro }

### <span class="n">5.1</span> Two-component spinors {: #isdf-spinor }

For $n_s = 2$, projectors keep spinor indices $a, b$ open and the Gram traces over them:

$$
C_\bq(\br_\mu,\br_\nu) = \frac{1}{N_k}\sum_\bk \sum_{a,b} P^L_{\bk,ab}(\br_\mu,\br_\nu)\,\overline{P^R_{\bk+\bq,ab}(\br_\mu,\br_\nu)}, \qquad
P^X_{\bk,ab}(\br_\mu,\br) = \sum_{n\in X} \psi_{n\bk a}(\br_\mu)\,\psi^*_{n\bk b}(\br). \tag{5.1}
$$

Spinor $(2L, 2B)$ matches scalar $(L, B)$ rank within 2%.

### <span class="n">5.2</span> Four-current channels {: #isdf-bispinor }

`gw.isdf_fitting.fit_zeta_to_h5`
{: .in-code }

With `[gw] relativity = "4c"` (legacy `bispinor = true`), channels $i = 1, 2, 3$ insert Dirac vertices $\alpha^i$ on both legs and fit separately on the `--density-mode current` table (auto-discovered `centroids_frac_*_current.txt` or explicit `centroids_file_current`; missing current tables stop with an error). Because $C_\bq$ is negative semidefinite for $\alpha^2$ (non-PSD), it is solved by pivoted LU with signed relative ridge $10^{-12}\,\mathrm{tr}(C_\bq)/N_\mu$. Both charge and current tables must lie on the FFT grid and be orbit-closed (no full-zone fallback for current channels).

## Notation

| Symbol | Meaning |
|---|---|
| $N_\mu$, $\br_\mu$ | Interpolation point count and positions (FFT grid or centroid lattice) |
| $\zeta_{\bq\mu}(\bG)$, $P^X_\bk$ | Interpolation Fourier coefficients; window-$X$ band projector ($L=[0,b_3), R=[0,b_4)$) |
| $C_\bq$, $Z_\bq$, $C_\bq^{+}$ | Fit Gram, RHS, and rank-truncated pseudo-inverse (`zeta_rcond` = $\epsilon_\zeta$) |
| $V_\bq$, $v(\bq+\bG)$ | Bare Coulomb matrix in $\zeta$ basis and kernel (Ry; cutoffs $E_V, E_\zeta$) |
| $S$, $r$ | Unrefined scale $(L^{1/3}+B^{1/3})^3$ (Kramers pairs); numerical pair-density rank |

## References

1. J. Lu and L. Ying, J. Comput. Phys. 302, 329 (2015).
2. W. Hu, L. Lin, and C. Yang, J. Chem. Theory Comput. 13, 5420 (2017).
3. K. Dong, W. Hu, and L. Lin, J. Chem. Theory Comput. 14, 1311 (2018).
