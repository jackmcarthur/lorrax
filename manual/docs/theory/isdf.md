# ISDF and V(q)

`gw.isdf_fitting` Pair-density interpolation on $N_\mu$ real-space points and the bare Coulomb interaction in the $\zeta$ basis.
{: .page-summary }

In LORRAX, every two-particle operator ($V_\bq$, $\chi^0_\bq$, $W_\bq$, $\Sigma$, and the Bethe–Salpeter kernels) is represented on $N_\mu$ real-space interpolation points $\br_\mu$ (legacy term: centroids) rather than on plane-wave pairs. Each pair density is approximated by its values at those points multiplied by band-independent interpolation vectors $\zeta_{\bq\mu}(\br)$, which are fitted once per run and shared across $\chi^0$, $W$, $\Sigma^x$, $\Sigma^c$, and BSE [1, 2].

## Pair-density interpolation and band windows {: #isdf-ansatz }

<span id="isdf-pairs"></span>For momentum transfer $\bq$, products of a left Bloch state $m$ at $\bk$ and a right state $n$ at $\bk+\bq$ are expanded as

$$
\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br) \approx \sum_{\mu=1}^{N_\mu} \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n\bk+\bq}(\br_\mu).
$$

When `interp_points_file` (or `centroids_file`) is omitted from `[gw]` in `lorrax.in`, LORRAX automatically discovers `interp_points.dat` in the run directory (legacy `centroids_frac_*.txt` and `centroids_frac.txt` tables are still auto-discovered and read seamlessly). The points $\br_\mu$ lie either on the FFT grid or on the finer rational lattice declared by `# centroid lattice: M1 M2 M3` in refined tables from [Interpolation-point selection](centroid-selection.md#cs-refine). Because the points are generated in closed orbits of the crystal space group, every symmetry operation permutes them ([Symmetry-preserving refinement](centroid-selection.md#cs-symmetry)), allowing the fit to run on the irreducible $\bq$-wedge alone.

<span id="isdf-windows"></span>The fit trains on left bands $m \in L = [0, b_3)$, covering all occupied states plus the $\Sigma$ conduction window, and right bands $n \in R = [0, b_4)$, where $b_4 = \max(\texttt{number\_bands\_chi}, \texttt{number\_bands\_sigma})$. Both windows start at band 0 so that every occupied product, including each state density $|\psi_{n\bk}|^2$, enters the fit. Taking the larger of the two band counts for $b_4$ prevents either $\chi^0$ or $\Sigma$ from using pair densities that were never seen during training. Setting `zeta_nband` narrows only the right fit window without altering the band sums themselves.

!!! warning "Window validation"
    LORRAX stops at startup if `zeta_nband` falls outside $[b_3, b_4]$—it can only narrow the right fit window, never widen it or exclude bands in the QP matrix. It also stops if an interpolation-point file's selection window drops any occupied band, or if a window edge splits a degenerate multiplet or lands on the last band of `WFN.h5`, where multiplet closure cannot be checked ([Band counts](../using/inputs-from-dft.md#bands)). Point tables whose conduction window stops short of the fit window, or that lack a window header, log a warning instead.

## Fitting the interpolation vectors {: #isdf-fit }

The interpolation vectors $\zeta_{\bq\mu}(\bG)$ are the least-squares solution of the pair-density ansatz over all $\bk$ and all pairs in $L \times R$. Because the fit works in $\bG$-space through factored band projectors from start to finish, individual pair densities are never formed explicitly and neither $\psi$ nor $\zeta$ is ever stored on the full real-space grid.

<figure class="flowchart" markdown>
[![ζ fit and bare Coulomb (route G)](../assets/figures/g1.png)](../assets/figures/g1.png)
<figcaption><strong>Fig. G1.</strong> The $\zeta$ fit and bare Coulomb build. Stage 1 evaluates $\psi$ at the interpolation points and forms the window projectors $P^X_\bk(\br_\mu,\bG)$. Stage 2 builds the Gram matrix $C_\bq$ and right-hand side $Z_\bq(\br_\mu,\bG)$ by $\bk$-convolution and solves per $\bG$-tile. Stage 3 contracts $\zeta_{\bq\mu}(\bG)$ with $v(\bq+\bG)$ to assemble $V_\bq$.</figcaption>
</figure>

<span id="isdf-normal"></span>Write $\rho_{mn\bk}(\br) = \psi^*_{m\bk}(\br)\psi_{n\bk+\bq}(\br)$ for a training pair density, $\rho_{mn\bk}(\bq+\bG)$ for its plane-wave coefficients, and $c_{n\bk}(\bG)$ for those of $\psi_{n\bk}$ in `WFN.h5`. Minimizing the squared residual yields the normal equations $\sum_\nu C_\bq(\br_\mu,\br_\nu)\,\zeta_{\bq\nu}(\bG) = Z_\bq(\br_\mu,\bG)$, where

$$
C_\bq(\br_\mu,\br_\nu) = \frac{1}{N_k}\sum_\bk\sum_{m\in L,\,n\in R} \overline{\rho_{mn\bk}(\br_\mu)}\,\rho_{mn\bk}(\br_\nu), \qquad
Z_\bq(\br_\mu,\bG) = \frac{1}{N_k}\sum_\bk\sum_{m\in L,\,n\in R} \overline{\rho_{mn\bk}(\br_\mu)}\,\rho_{mn\bk}(\bq+\bG).
$$

Because $C_\bq$ is Hermitian and positive semidefinite and $Z_\bq$ is already in $\bG$-space, solving these equations returns $\zeta_{\bq\mu}(\bG)$ directly. To avoid enumerating band pairs, the double band sum factors through one projector per window, with one leg at the interpolation points and the other in plane waves:

$$
P^X_\bk(\br_\mu,\bG) = \sum_{n\in X} \psi_{n\bk}(\br_\mu)\,\overline{c_{n\bk}(\bG)}, \qquad
\psi_{n\bk}(\br_\mu) = \frac{1}{\sqrt{N}}\sum_\bG c_{n\bk}(\bG)\,e^{i(\bk+\bG)\cdot\br_\mu},
$$

where $N$ is the FFT-grid size and $X$ is $L$ or $R$. Evaluating $\psi_{n\bk}(\br_\mu)$ is a direct Fourier sum over the plane waves of each state, and forming $P^X_\bk$ is a single matrix multiplication over bands.

<span id="isdf-kconv"></span>Both $\bk$-sums in the normal equations are periodic correlations on the $N_k$ grid. Transforming each projector to the Born–von Kármán supercell lattice $\bR$ turns the correlation into a pointwise product,

$$
P^X_\bR = \frac{1}{N_k}\sum_\bk e^{-i\bk\cdot\bR} P^X_\bk, \qquad
C_\bq = \sum_\bR e^{-i\bq\cdot\bR}\,P^L_\bR\,\overline{P^R_\bR},
$$

which costs $O(N_k\log N_k)$ per point pair instead of $O(N_k^2)$. For $Z_\bq$, batches of point rows are transformed onto real-space planes, multiplied inside the $\bk$-convolution, and transformed back onto the $\zeta$ cutoff sphere $|\bq+\bG|^2 \le E_\zeta$. Projectors are built only on the irreducible $\bk$-points in `WFN.h5` and unfolded to the full grid on load ([Symmetry](symmetry.md)). Because the windows are asymmetric ($L \neq R$) and complex conjugation swaps $LR$ at $\bq$ with $RL$ at $-\bq$, LORRAX completes the training set by solving the conjugation-closed equations

$$
C_\bq \leftarrow C_\bq + \overline{C_{-\bq}}, \qquad Z_\bq \leftarrow Z_\bq + \overline{Z_{-\bq}}.
$$

<span id="isdf-rcond"></span>Once $N_\mu$ exceeds the numerical rank of the pair densities, $C_\bq$ becomes nearly singular and a direct inverse amplifies round-off error. For the charge channel, LORRAX forms a rank-truncated pseudo-inverse from the eigendecomposition $C_\bq = U\Lambda U^\dagger$, keeping eigenvalues $\lambda > \epsilon_\zeta\lambda_{\max}$ at each $\bq$ with $\epsilon_\zeta = \texttt{zeta\_rcond}$ (default `1e-8`):

$$
C_\bq^{+} = B B^\dagger, \qquad B = U_{\mathrm{keep}}\,\Lambda_{\mathrm{keep}}^{-1/2}, \qquad \kappa_{\mathrm{eff}} = \frac{\lambda_{\max}}{\lambda_{\min}^{\mathrm{kept}}} \le \frac{1}{\epsilon_\zeta}.
$$

The rank cut is never placed inside a degenerate multiplet; if the threshold falls inside a degenerate block, the whole block is dropped intact so that $C_{S\bq}$ and $C_\bq$ remain symmetry-equivalent. Cutting through a multiplet would break the $\bk$-star symmetry of $W$ and $\Sigma$. If rank truncation still leaves $\kappa_{\mathrm{eff}} > 10^8$ or discards more than $10^{-3}$ of $\mathrm{tr}|C_\bq|$, the run stops after logging the Gram summary in `gw.out` (lower $N_\mu$ or raise `zeta_rcond`; nonzero `zeta_ridge` is unsupported). An existing `tmp/zeta.h5` (or legacy `tmp/zeta_q.h5`) is reused only when the interpolation-point coordinates, lattice dimensions, `zeta_rcond`, wavefunction, band windows, cutoffs, and spinor count all match.

<span id="isdf-qirr"></span>When the interpolation-point set is closed under the crystal space group, $C_\bq$ and $\zeta_{\bq\mu}$ are fitted only on the irreducible $\bq$-wedge, and $V_\bq$ unfolds to the full Brillouin zone via point permutations and lattice-wrap phases ([Symmetry](symmetry.md)). Orbit closure is a correctness condition rather than an approximation: if an unclosed table is provided, LORRAX logs a warning and falls back to fitting the charge channel at every $\bq$-point.

## Bare Coulomb interaction in the $\zeta$ basis {: #isdf-vq }

<span id="isdf-v"></span>In Rydberg atomic units, the bare Coulomb matrix in the $\zeta$ basis is

$$
V_\bq(\mu,\nu) = \sum_{|\bq+\bG|^2 \le E_V} \zeta^*_{\bq\mu}(\bG)\, v(\bq+\bG)\, \zeta_{\bq\nu}(\bG), \qquad v(\bq+\bG) = \frac{8\pi}{|\bq+\bG|^2}\ \text{(3D bulk)},
$$

where $E_V$ is `bare_coulomb_cutoff` (default `ecutwfc`), and $v(\bq+\bG)$ is replaced by the truncated Coulomb interaction for 2D slabs under `coulomb_truncation = "slab"` or for 0D boxes under `"box"`. Contracting directly through $\zeta$ keeps numerical round-off linear in $\kappa(C_\bq)$, whereas sandwiching the raw overlap matrix between two factors of $C_\bq^{+}$ would make round-off grow quadratically as $\kappa(C_\bq)^2$.

Because $C_\bq^{+}$ acts only on the interpolation-point index, LORRAX applies the solve one $\bG$-tile at a time and accumulates each tile straight into $V_\bq$:

$$
\zeta_{\bq\mu}(\bG) = \sum_\nu C^{+}_\bq(\br_\mu,\br_\nu)\, Z_\bq(\br_\nu,\bG), \qquad |\bq+\bG|^2 \le E_\zeta,
$$

where $E_\zeta$ is `zeta_cutoff` (default `ecutwfc`). Startup checks enforce `bare_coulomb_cutoff <= zeta_cutoff <= ecutrho` so $V_\bq$ never reads outside the fitted $\zeta$ sphere. By default, GW writes the canonical restart bundle `tmp/interactions.h5` (`write_restart_tensors = true`, legacy `tmp/isdf_tensors_<N>.h5` still read) and skips `tmp/zeta.h5` (`[gw] write_zeta = false`, legacy `tmp/zeta_q.h5`). Neither GW restarts, BSE (including `kgrid_fine` and `exciton_bands` `--vq-mode interp|refit|ongrid`), downfolding, nor TD-aGW requires `tmp/zeta.h5`, because `tmp/interactions.h5` embeds the compact low-$\bG$ slab shells (`zeta_vq_lr`) and fit metadata needed for long-range interpolation and refits. Only plane-wave BerkeleyGW exports (`lorrax epsmat` and `lorrax bsemat`) require `tmp/zeta.h5` ([BerkeleyGW export](../drivers/berkeleygw-export.md)).

<span id="isdf-head"></span>In 3D bulk calculations with the default `mc_average_vcoul_body = true`, the $\bG$ slot closest to $\bq+\bG = 0$ uses the mini-Brillouin-zone average $\langle v \rangle$ instead of the singular point value, and the $\zeta(\bG = 0)$ column is retained for the $\bq \to 0$ head ([q → 0 head](q0-head.md)). Across the full zone, $V_{-\bq} = \overline{V_\bq}$ holds for any mean field and checks the fit independently of time-reversal symmetry.

## Accuracy and convergence {: #isdf-accuracy }

On the default route (`n_centroids = "auto"` with `--refine auto`), LORRAX estimates $N_\mu$ from the band-window densities and refines whole symmetry orbits off the FFT grid; see [Choosing the number of points](centroid-selection.md#cs-count). Across 17 bulk crystals and monolayers, Coulomb refinement reduces $N_\mu$ by 32–56% compared with unrefined FFT-grid point sets at the same bare-exchange accuracy, reaching 1–6 meV RMS near-gap $\Sigma^x$ error at the default 5 meV setting.

<span id="isdf-budget"></span>When refinement is disabled (`--refine none` or ineligible inputs such as metals), a conservative upper bound for 5 meV RMS $\Sigma^x$ error on unrefined FFT-grid sets is set by the window widths $L$ and $B$ (counted in Kramers pairs on spinor wavefunctions):

$$
N_\mu \approx 4S, \qquad S = \big(L^{1/3} + B^{1/3}\big)^3.
$$

Across ten benchmark materials (2- and 8-atom Si, GaAs, MgO, bcc Fe, monolayer hBN and $\mathrm{MoS}_2$, $\mathrm{CrI}_3$, $\mathrm{NiPS}_3$, and CrSBr), reaching 5 meV RMS within 10 eV of $\mu$ on unrefined points required between $1.4S$ and $4.0S$, with bcc Fe setting the constant. Using $4S$ blindly therefore overspends by up to $2.8\times$ in $N_\mu$, or roughly $20\times$ in $N_\mu^3$ linear algebra, so production runs should use `n_centroids = "auto"` with refinement whenever eligible. On the magnetic slabs below, unrefined sketched QR pruning reaches 5 meV RMS at $1.4$–$1.9S$, while the worst single-state error remains governed by point placement.

<figure class="flowchart" markdown>
[![Σx error against N_μ/S](../assets/figures/theory-isdf-sigmax-accuracy.png)](../assets/figures/theory-isdf-sigmax-accuracy.png)
<figcaption>RMS (top) and maximum (bottom) bare-exchange $\Sigma^x$ error within 10 eV of $\mu$ against unrefined $N_\mu/S$ for $\mathrm{CrI}_3$ 8×8, $\mathrm{NiPS}_3$ 6×4, and CrSBr 16×12. Diamonds show sketched QR pruning and the dashed line marks 5 meV.</figcaption>
</figure>

The transverse bare exchange $\Sigma^B$ of the four-component current channel converges just as smoothly against an exact plane-wave reference down to 0.003%, reaching 1% RMS relative error at $1.65S$ unrefined current-mode points on $\mathrm{MoS}_2$ and $1.11S$ on $\mathrm{CrI}_3$—and substantially fewer points with off-grid Coulomb refinement.

<figure class="flowchart" markdown>
[![Σ^B error against N_μ/S](../assets/figures/theory-isdf-sigmab-convergence.png)](../assets/figures/theory-isdf-sigmab-convergence.png)
<figcaption>Diagonal RMS relative error of transverse bare exchange $\Sigma^B$ against an exact plane-wave reference versus unrefined current-mode $N_\mu/S$ for $\mathrm{MoS}_2$ 3×3 with SOC ($S = 226$) and ferromagnetic $\mathrm{CrI}_3$ 6×6 ($S = 769$).</figcaption>
</figure>

Past the numerical rank $r$ of $C_\bq$, extra points add no new directions and are dropped by the pseudo-inverse. On complete-basis Si wavefunctions, $r$ grows steadily with the right band count without any plateau until it reaches $0.82$–$0.98$ of the density plane-wave basis $N_\bG(4E_{\mathrm{wfc}})$. ISDF compresses a truncated band sum rather than a complete plane-wave basis.

<span id="isdf-selection-window"></span>Equally critical is matching the interpolation-point selection window to the GW band sum. Selecting points on a narrower window than GW sums over can pass every check upstream of $\Sigma^c$—leaving $\Sigma^x$ virtually unchanged and moving the retained rank of $C_\bq$ by barely 1%—while ruining the quasiparticle gap. On monolayer $\mathrm{MoS}_2$ (4×4×1, 30 Ry, 1024 bands) at a fixed 897-orbit budget, narrowing the selection window collapses `eqp1`:

| Selection window | Pool rank | `eqp0` gap (eV) | `eqp1` gap (eV) |
|---|---|---|---|
| `(0, 52)` | 630 / 897 | 0.364 | −0.364 |
| `(0, 256)` | 897 / 897 | 3.135 | 3.071 |
| `(0, 1024)` | 897 / 897 | 3.723 | 3.455 |

Which points are selected decides the accuracy as much as how many directions the fit keeps. Always leave the right selection window at all bands in `WFN.h5` ([Interpolation-point selection](centroid-selection.md)).

## Spinors and four-current channels {: #isdf-spin }

Spin is handled inside the band projectors rather than as an extra point index. For two-component spinor wavefunctions ($n_s = 2$), the projectors keep spinor indices $a, b$ open and the Gram matrix traces over them:

$$
C_\bq(\br_\mu,\br_\nu) = \frac{1}{N_k}\sum_\bk \sum_{a,b} P^L_{\bk,ab}(\br_\mu,\br_\nu)\,\overline{P^R_{\bk+\bq,ab}(\br_\mu,\br_\nu)}, \qquad
P^X_{\bk,ab}(\br_\mu,\br) = \sum_{n\in X} \psi_{n\bk a}(\br_\mu)\,\psi^*_{n\bk b}(\br).
$$

Because Kramers pairs share spatial support, a spinor window $(2L, 2B)$ matches the pair-density rank of the corresponding scalar window $(L, B)$ to within 2%.

<span id="isdf-bispinor"></span>With four-component relativistic GW (`[gw] relativity = "4c"`, legacy `bispinor = true`), LORRAX fits three additional transverse-current channels $i = 1, 2, 3$ by inserting the Dirac matrices $\alpha^i$ on both projector legs. Each current channel is fitted on a `--density-mode current` table ([Four-component current refinement](centroid-selection.md#cs-current)), auto-discovered from `interp_points_current.dat` (or legacy `centroids_frac_*_current.txt`) or set via `centroids_file_current`; missing current tables stop the run unless `restart = "do_preprocessing"` generates them automatically. Because the $\alpha^2$ vertex yields an indefinite Gram matrix, current channels are solved by pivoted LU with a signed relative ridge of $10^{-12}\,\mathrm{tr}(C_\bq)/N_\mu$ instead of rank truncation. Both charge and current interpolation-point tables support off-grid Coulomb refinement on fine rational lattices and must remain orbit-closed under the crystal space group, because the current fit has no full-zone fallback.

## References

1. J. Lu and L. Ying, *J. Comput. Phys.* **302**, 329 (2015).
2. W. Hu, L. Lin, and C. Yang, *J. Chem. Theory Comput.* **13**, 5420 (2017).
3. K. Dong, W. Hu, and L. Lin, *J. Chem. Theory Comput.* **14**, 1311 (2018).
