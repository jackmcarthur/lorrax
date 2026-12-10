---
driver: gw
page: theory
---

# Theory

`gw.gw_jax` Equations evaluated by each stage of the GW driver.
{: .page-summary }

<div class="workflow-map" data-driver="gw" data-page="theory" data-treatment="tangential"></div>

<div class="section-cards"></div>

<figure class="flowchart" markdown>
[![Full-frequency GW driver](../../assets/figures/g0.png)](../../assets/figures/g0.png)
<figcaption><strong>Fig. G0.</strong> The four stages of <code>gw.gw_jax</code> on the production route (tangential <i>W</i>), read left to right within a stage and top to bottom between stages; the loop strip on stage 4 is the QSGW cycle back to stage 2.</figcaption>
</figure>

## <span class="n">1</span> ISDF basis and Coulomb metric {: #isdf }

Instead of storing every band-pair density $\psi^*_{m\bk}\psi_{n\bk+\bq}$ on the full FFT grid, LORRAX compresses all pair densities onto $N_\mu$ interpolation points $\br_\mu$ with shared interpolation vectors $\zeta_{\bq\mu}(\br)$. Once $\zeta$ is fitted, $\chi^0$, $W$, and $\Sigma$ are $N_\mu \times N_\mu$ matrices and every band sum reduces to matrix multiplications.
{: .intro }

### <span class="n">1.1</span> Interpolating pair densities {: #isdf-pairs }

Every pair density at momentum transfer $\bq$ is reconstructed from its values at the interpolation points:

$$
\psi^*_{m\bk}(\br)\,\psi_{n\bk+\bq}(\br) \approx \sum_\mu \zeta_{\bq\mu}(\br)\,\psi^*_{m\bk}(\br_\mu)\,\psi_{n\bk+\bq}(\br_\mu) \tag{1.1}
$$

The left window $L=[0,b_3)$ covers occupied states plus the active conduction window (`ncond`), and the right window $R=[0,b_4)$ spans all bands in $\chi^0$ and $\Sigma$ ([ISDF §1.2](../../theory/isdf.md#isdf-windows)). Centroids $\br_\mu$ come from [centroids](../../utilities/centroids.md).

### <span class="n">1.2</span> Fitting ζ {: #isdf-fit }

`isdf_fitting.fit_zeta_to_h5`
{: .in-code }

Solving the least-squares problem for Eq. (1.1) directly in $\bG$ space avoids ever forming pair densities on the full real-space grid. Contracting orbital values at $\br_\mu$ with plane-wave coefficients produces one band projector per window, $P^{X}_{\bk}(\br_\mu,\bG)=\sum_{n\in X}\psi_{n\bk}(\br_\mu)\,\overline{c_{n\bk}(\bG)}$ ($X=L,R$), and k-space convolutions give the Gram matrix $C_\bq$ and right-hand side $Z_\bq$:

$$
Z_\bq(\br_\mu,\bG)=\frac{1}{N_k}\sum_{\bk}\big[P^{L}_{\bk}\,\overline{P^{R}_{\bk+\bq}}\big](\br_\mu,\bq+\bG),\qquad \zeta_{\bq\mu}(\bG)=\sum_\nu C^{+}_\bq(\br_\mu,\br_\nu)\,Z_\bq(\br_\nu,\bG) \tag{1.2}
$$

$C_\bq^{+}$ is truncated at `zeta_rcond` (default `1e-8`) relative to its largest eigenvalue, and crystal symmetry restricts the fit to the irreducible $\bq$-wedge, saved in `tmp/zeta_q.h5` ([ISDF and V(q)](../../theory/isdf.md), [Caches](dependencies.md#caches)).

<figure class="flowchart" markdown>
[![ζ fit and bare Coulomb](../../assets/figures/g1.png)](../../assets/figures/g1.png)
<figcaption><strong>Fig. G1.</strong> Band projectors in G space (stage 1) yield the Gram matrix and right-hand side $Z_\bq(\br_\mu,\bG)$ via k-convolutions (stage 2); the pseudo-inverse solve produces $\zeta_{\bq\mu}(\bG)$, which contracts with the Coulomb kernel (stage 3).</figcaption>
</figure>

### <span class="n">1.3</span> Coulomb metric {: #isdf-v }

`v_q_g_flat`
{: .in-code }

The bare Coulomb interaction in the $\zeta$ basis is one $\bG$-space contraction per $\bq$:

$$
V_\bq(\mu,\nu)=\sum_{|\bq+\bG|^2\le E_\mathrm{cut}}\zeta^*_{\bq\mu}(\bG)\,v(\bq+\bG)\,\zeta_{\bq\nu}(\bG),\qquad v(\bq+\bG)=\frac{8\pi}{|\bq+\bG|^2} \tag{1.3}
$$

Here $E_\mathrm{cut}$ is `bare_coulomb_cutoff` (default `ecutwfc`), $v$ uses `[system] coulomb_truncation` with mini-BZ averaging at $\bq\neq 0$ (`mc_average_vcoul_body = true`), and $\bq+\bG=0$ is omitted and handled separately as the head (§[4.3](#qp-head)). $V_\bq$ is written to `tmp/isdf_tensors_<N_mu>.h5`.

## <span class="n">2</span> Screened interaction and the tangential model {: #screening }

$\chi^0$ is formed as a real-time product of two Green's functions on the points $\br_\mu$, transformed only to the complex frequencies required by the $\Sigma$ model, inverted via Dyson's equation, and condensed into shared real poles per $\bq$.
{: .intro }

### <span class="n">2.1</span> Green's functions on the points {: #scr-g }

`greens_function_kernel.build_G_tau`
{: .in-code }

Greater and lesser Green's functions are assembled directly on the ISDF points one time node at a time and IFFTed $\bk \to \bR$:

$$
G^{>}_\bk(\br_\mu,\br_\nu;t)=-i\sum_n(1-f_{n\bk})\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t},\qquad G^{<}_\bk(\br_\mu,\br_\nu;t)=+i\sum_n f_{n\bk}\,\psi_{n\bk}(\br_\mu)\psi^*_{n\bk}(\br_\nu)\,e^{-iE_{n\bk}t} \tag{2.1}
$$

<figure class="flowchart" markdown>
[![Green's functions on the centroids](../../assets/figures/g2.png)](../../assets/figures/g2.png)
<figcaption><strong>Fig. G2.</strong> The real-time <i>G</i><sup>≷</sup> (stage 1) and the two forms evaluated: imaginary Laplace nodes for χ⁰ (stage 2) and complex nodes per product window for Σ (stage 3).</figcaption>
</figure>

### <span class="n">2.2</span> χ⁰ in real time {: #scr-chi }

`w_isdf.compute_chi0`
{: .in-code }

In real space and time, $\chi^0$ is a pointwise product of Green's functions followed by an FFT $\bR \to \bq$:

$$
\chi^0_\bR(\br_\mu,\br_\nu;t)=-i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,G^{\lessgtr}_{-\bR}(\br_\nu,\br_\mu;-t),\qquad t\gtrless0 \tag{2.2}
$$

In frequency this reproduces the full Adler–Wiser sum over all occupied–empty transitions using band GEMMs and lattice FFTs per time node rather than explicit pair loops.

### <span class="n">2.3</span> Transform to complex frequency nodes {: #scr-tf }

`minimax_screening`
{: .in-code }

A compact minimax quadrature over complex time nodes $t_\ell$ maps $\chi^0_\bq(t_\ell)$ directly onto every transition energy $\Delta \in [E_g, \Delta_{\max}]$ simultaneously:

$$
\sum_\ell w_\ell(z)\,e^{-i\Delta t_\ell}\approx\frac{2\Delta}{\Delta^2-z^2},\qquad \chi^0_\bq(\br_\mu,\br_\nu;z)=\int\!dt\,e^{izt}\,\chi^0_\bq(t)\approx-i\sum_\ell w_\ell(z)\,\chi^0_\bq(\br_\mu,\br_\nu;t_\ell) \tag{2.3}
$$

On the tangential route, neighboring frequencies share a single batched node set ([Time–frequency transforms](../../theory/time-frequency.md)).

<figure class="flowchart" markdown>
[![Independent-particle response and RPA screening](../../assets/figures/g3.png)](../../assets/figures/g3.png)
<figcaption><strong>Fig. G3.</strong> Minimax time nodes per requested frequency (stage 1), χ⁰ accumulated in R space over nodes (stage 2), and one FFT plus Dyson solve per q and frequency (stage 3).</figcaption>
</figure>

### <span class="n">2.4</span> Dyson equation {: #scr-w }

`screening.compute_screening_model`
{: .in-code }

At each irreducible $\bq$ and frequency $z$:

$$
W_\bq(\mu,\nu;z)=\big[I-V_\bq\,\chi^0_\bq(z)\big]^{-1}V_\bq,\qquad W^c_\bq(z)=W_\bq(z)-V_\bq \tag{2.4}
$$

One LU solve runs per $(\bq, z)$, routed via `[expert]` `linalg` (`local`, `distributed`, or `auto`; [Parallel algorithms §5.1](../../theory/parallel-algorithms.md#par-dense-dyson)). The static $W_\bq(0)$ is stored in `tmp/isdf_tensors_<N_mu>.h5` for BSE. With `screening = "bse_ladder"` (or `w_rpa_resolvent`), $W^c_\bq(z) = V_\bq\chi_\bq(z)V_\bq$ is computed instead via matrix-free GMRES resolvent solves (§[2.6](#scr-resolvent)).

<figure class="flowchart" markdown>
[![Screening by the resolvent identity](../../assets/figures/g13.png)](../../assets/figures/g13.png)
<figcaption><strong>Fig. G13.</strong> The resolvent route: particle–hole Hamiltonians (stage 1), shifted Krylov solves per probe column (stage 2), and the consistent head tensor (stage 3).</figcaption>
</figure>

### <span class="n">2.5</span> The tangential model: preferred full-frequency W {: #scr-sp }

`tangential_screening.screen_tangential_poles`
{: .in-code }

On the production route (`frequency_dependence = "tangential"`), $W^c_\bq(z)$ is compressed into one set of real positive poles shared across all $(\mu,\nu)$:

$$
W^c_\bq(\mu,\nu;z)=\sum_jb_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\left[\frac{1}{z-\Omega_{j\bq}}-\frac{1}{z+\Omega_{j\bq}}\right]\quad\Longleftrightarrow\quad W^c_\bq(\mu,\nu;t)=-i\sum_jb_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\,e^{-i\Omega_{j\bq}|t|} \tag{2.5}
$$

Sampling $W^c$ and $\partial_z W^c = W\,\partial_z\chi^0\,W$ along a real-offset line and imaginary ladder plus exact high-frequency moments builds a Loewner pencil whose Ritz pairs yield real $\Omega_{j\bq} > 0$ and positive-semidefinite residues without elementwise fitting. Results are stored in `tmp/mpa/<label>_tangential/model.h5` ([Tangential W model](../../theory/tangential-w.md)).

### <span class="n">2.6</span> W from the particle–hole resolvent {: #scr-resolvent }

With `screening = "bse_ladder"` (one-shot, time-reversal symmetric), $W^c$ is evaluated from matrix-free Krylov solves of the particle–hole Hamiltonian $H^{\mathrm{BSE}}$ (or $H^{\mathrm{RPA}}$ under `w_rpa_resolvent`). Full derivation and benchmarks: [Ladder vertex corrections](../../theory/ladder-w.md).

## <span class="n">3</span> Self-energy {: #sigma }

$\Sigma$ splits into static bare exchange $\Sigma^x$ and dynamic correlation $\Sigma^c(\omega)$. Every dynamic pole model uses the same real-time $G \cdot W^c$ correlation kernel.
{: .intro }

### <span class="n">3.1</span> Exchange {: #sig-x }

`cohsex_sigma.compute_sigma_x`
{: .in-code }

Bare exchange is a single static $\bk$-convolution of $G^{<}(t=0)$ with $V_\bq$:

$$
\Sigma^x_\bk(\br_\mu,\br_\nu)=i\sum_\bq G^{<}_{\bk-\bq}(\br_\mu,\br_\nu;t{=}0)\,V_\bq(\mu,\nu)=-\sum_{\bq,n}f_{n\bk-\bq}\,\psi_{n\bk-\bq}(\br_\mu)\psi^*_{n\bk-\bq}(\br_\nu)\,V_\bq(\mu,\nu) \tag{3.1}
$$

The head term $-V^{\mathrm{head}} f_{m\bk}\delta_{mn}/(\Omega_{\mathrm{cell}} N_k)$ is added in the band basis (§[4.3](#qp-head)).

<figure class="flowchart" markdown>
[![Static self-energies: exchange and COHSEX](../../assets/figures/g5.png)](../../assets/figures/g5.png)
<figcaption><strong>Fig. G5.</strong> Static self-energies: bare exchange (stage 1), screened exchange and Coulomb hole for COHSEX (stage 2), and band matrix elements with q → 0 heads (stage 3).</figcaption>
</figure>

### <span class="n">3.2</span> Correlation in time {: #sig-c }

`ppm_tau_kernel`
{: .in-code }

$G^{\gtrless}_\bk(t)$ and $W^c_\bq(t)$ are IFFTed to $\bR$, multiplied pointwise, and FFTed back to $\bk$:

$$
\Sigma^c_\bR(\br_\mu,\br_\nu;t)=i\,G^{\gtrless}_\bR(\br_\mu,\br_\nu;t)\,W^c_\bR(\mu,\nu;t),\qquad t\gtrless0 \tag{3.2}
$$

Each time node uses only band GEMMs and lattice FFTs, avoiding any state-by-pole loop.

<figure class="flowchart" markdown>
[![Σ at one time node: the G·W kernel](../../assets/figures/g4.png)](../../assets/figures/g4.png)
<figcaption><strong>Fig. G4.</strong> One time node of a product window: the two propagators (stage 1), their R-space product (stage 2), and folding into every target frequency of the window (stage 3).</figcaption>
</figure>

### <span class="n">3.3</span> Time–frequency transform {: #sig-tf }

`sigma_box_plan`
{: .in-code }

Folding Eq. (3.2) with retarded broadening $\eta$ (`broadening`, default `0.25` eV) yields the two causal branches:

$$
\Sigma^c_\bk(\br_\mu,\br_\nu;\omega)=\int\!dt\,e^{i\omega t-\eta|t|}\,\Sigma^c_\bk(t)=\sum_{\bq,n,j}\psi_{n\bk-\bq}(\br_\mu)\psi^*_{n\bk-\bq}(\br_\nu)\,b_{j\bq}(\mu)b^*_{j\bq}(\nu)\Big[\frac{1-f_{n\bk-\bq}}{d^{>}}+\frac{f_{n\bk-\bq}}{d^{<}}\Big],\quad d^{\gtrless}=\omega-E_{n\bk-\bq}\mp\Omega_{j\bq}\pm i\eta \tag{3.3}
$$

States and poles are grouped into product windows, each with a minimax rule $1/d^{\gtrless}\approx\sum_\ell w_\ell e^{it_\ell d^{\gtrless}}$ certified to `sigma_quadrature_eps` (`1e-4`). Sign-definite windows need only logarithmically many nodes, whereas windows crossing $\mathrm{Re}\,d = 0$ use a bent contour whose node count scales proportionally to $(\omega_{\max} - \omega_{\min})/\eta$—so `sigma_omega_range` and `broadening` directly control $\Sigma$ runtime ([Time–frequency transforms §4](../../theory/time-frequency.md#windows)). The same kernel handles GN-PPM and HL-GPP with elementwise residues $R_\bq(\mu,\nu)$.

<figure class="flowchart" markdown>
[![Dynamic correlation Σ(ω): branches, windows and time rules](../../assets/figures/g6.png)](../../assets/figures/g6.png)
<figcaption><strong>Fig. G6.</strong> The two causal branches of Σ<sup>c</sup>(ω) split into product windows (stage 1) and the quadrature rule assigned to each window type (stage 2).</figcaption>
</figure>

### <span class="n">3.4</span> Matrix elements {: #sig-me }

`sigma_dispatch.compute_sigma_xc`
{: .in-code }

Projecting onto the ISDF orbital values produces the band matrix $\langle m\bk|\Sigma|n\bk\rangle = \sum_{\mu\nu}\psi^*_{m\bk}(\br_\mu)\,\Sigma_\bk(\br_\mu,\br_\nu)\,\psi_{n\bk}(\br_\nu)$:

$$
\langle m\bk|\Sigma^{xc}(\omega)|n\bk\rangle=\langle m\bk|\Sigma^{x}+\Sigma^{c}(\omega)|n\bk\rangle \tag{3.4}
$$

By default $\Sigma^c$ is evaluated directly on shell at $(E_{m\bk}, E_{n\bk})$ along with the exact diagonal derivative $\partial_\omega\Sigma^c_{nn}$; a full frequency cube is allocated only when `sigma_omega_grid_debug = true`. The $\bq\to 0$ head (§[4.3](#qp-head)) and band extrapolation (§[4.4](#qp-bx)) are added before quasiparticle assembly.

### <span class="n">3.5</span> Frequency treatments {: #sig-treat }

`[gw] frequency_dependence` selects the model for $W^c$ (`"hf"` keeps $\Sigma^x$ only; `"cd"` runs exact contour deformation).

| Treatment | `frequency_dependence` | $W$ sampled at | Model for $W^c(z)$ | Restrictions |
|---|---|---|---|---|
| COHSEX | `"cohsex"` | $W(0)$ | Static | Insulators only |
| GN-PPM | `"gn_ppm"` | $W(0)$, $W(i\omega_p)$ | One pole per element | Insulators only |
| HL-GPP | `"hl_ppm"` | $W(0)$, $W(\omega_p)$ ($\omega_p>\Delta_{\max}$) | One pole per element; $f$-sum head | Insulators with time reversal only |
| Tangential | `"tangential"` | Line + imaginary ladders + moments | Shared real poles per $\bq$ | Production default (insulators, metals, broken TR) |

=== "COHSEX"
    **Static COHSEX** <span class="status supported">Supported</span>

    Screened exchange plus Coulomb hole from static $W(0)$, evaluated at $t=0$ with no frequency integral or band extrapolation:

    $$
    \Sigma^\mathrm{COHSEX}_\bk(\br_\mu,\br_\nu)=\sum_\bq\Big\{i\,G^{<}_{\bk-\bq}(0)\,W_\bq(\mu,\nu;0)+\tfrac{i}{2}\big[G^{>}_{\bk-\bq}(0)-G^{<}_{\bk-\bq}(0)\big]\,W^c_\bq(\mu,\nu;0)\Big\} \tag{3.5}
    $$

    ```toml
    [gw]
    frequency_dependence = "cohsex"
    ```

=== "GN-PPM"
    **Godby–Needs plasmon pole** <span class="status supported">Supported</span>

    One real pole per $(\mu,\nu)$ matched to $W^c(0)$ and $W^c(i\omega_p)$ ($\omega_p$ = `ppm_omega_p`, default `2.0` Ry), with no sum rule assumed and an odd residue added when time reversal is broken:

    $$
    W^c_\bq(\mu,\nu;z)=R_\bq(\mu,\nu)\left[\frac{1}{z-\Omega_\bq(\mu,\nu)}-\frac{1}{z+\Omega_\bq(\mu,\nu)}\right],\qquad \Omega^2=-z_p^2\,\frac{W^c(z_p)}{W^c(0)-W^c(z_p)},\qquad R=-\tfrac12\Omega\,W^c(0),\qquad z_p=i\omega_p \tag{3.5}
    $$

    ```toml
    [gw]
    frequency_dependence = "gn_ppm"
    ```

=== "HL-GPP"
    **Hybertsen–Louie plasmon pole** <span class="status in-progress">In progress</span>

    One pole per element using a real high-frequency probe $\omega_p > \Delta_{\max}$ (default `200` Ry) in the body and the $f$-sum rule $\Omega_{\mathrm{head}}^2 = \omega_{\mathrm{pl}}^2/[1-\epsilon^{-1}_{00}(0)]$ in the head:

    $$
    W^c_\bq(\mu,\nu;z)=R_\bq(\mu,\nu)\left[\frac{1}{z-\Omega_\bq(\mu,\nu)}-\frac{1}{z+\Omega_\bq(\mu,\nu)}\right],\qquad \Omega^2=-\omega_p^2\,\frac{W^c(\omega_p)}{W^c(0)-W^c(\omega_p)},\qquad \omega_p>\Delta_\mathrm{max} \tag{3.5}
    $$

    ```toml
    [gw]
    frequency_dependence = "hl_ppm"
    ```

===+ "Tangential"
    **Tangential model** <span class="status production">Production</span>

    Shared positive real poles per $\bq$ from Hermite tangential interpolation of $W^c$, $\partial_z W^c$, and high-frequency moments (§[2.5](#scr-sp)). Poles are undamped; broadening $\eta$ enters once during the $\Sigma$ fold:

    $$
    W^c_\bq(\mu,\nu;z)=\sum_jb_{j\bq}(\mu)\,b^*_{j\bq}(\nu)\left[\frac{1}{z-\Omega_{j\bq}}-\frac{1}{z+\Omega_{j\bq}}\right],\qquad \Omega_{j\bq}>0 \tag{3.5}
    $$

    ```toml
    [gw]
    frequency_dependence = "tangential"
    ```

## <span class="n">4</span> Quasiparticles {: #qp }

LORRAX builds a static Hermitian quasiparticle Hamiltonian in the DFT basis and diagonalizes it once (`calculation = "g0w0"`) or iterates to self-consistency (`calculation = "qsgw"`).
{: .intro }

### <span class="n">4.1</span> One-shot {: #qp-os }

`gw_jax._solve_qp_stage`
{: .in-code }

With `calculation = "g0w0"`, $\Sigma^{xc}$ is evaluated at the DFT energies, Hermitized ($\mathrm{Re}[X] = (X+X^\dagger)/2$), and combined with `kin_ion.h5` and the Hartree potential $V^{\mathrm H}(\bG) = v(\bG)\rho(\bG)$ ($\bG \neq 0$):

$$
\langle m\bk|\Sigma^\mathrm{QSGW}|n\bk\rangle=\tfrac12\,\mathrm{Re}\big[\Sigma^{xc}_{mn\bk}(E_{m\bk})+\Sigma^{xc}_{mn\bk}(E_{n\bk})\big],\qquad H_{mn\bk}=\langle m\bk|T+V^\mathrm{ion}+V^\mathrm{H}+\Sigma^\mathrm{QSGW}|n\bk\rangle \tag{4.1}
$$

Diagonalization yields $H_\bk = U_\bk\,\mathrm{diag}(E^{\mathrm{QP}}_\bk)\,U_\bk^\dagger$ (`qp_wfn_rotations.h5`). Separately, the BerkeleyGW diagonal outputs write $E^{(0)}_{n\bk} = \mathrm{Re}\langle n\bk|T+V^{\mathrm{ion}}+V^{\mathrm H}+\Sigma^{xc}(E_{n\bk})|n\bk\rangle$ (`eqp0.dat`) and $E^{(1)}_{n\bk} = E_{n\bk} + Z_{n\bk}(E^{(0)}_{n\bk} - E_{n\bk})$ (`eqp1.dat`) with exact on-shell $Z_{n\bk} = [1 - \partial_\omega\mathrm{Re}\,\Sigma^c_{nn\bk}]^{-1}$.

<figure class="flowchart" markdown>
[![One-shot quasiparticles](../../assets/figures/g11.png)](../../assets/figures/g11.png)
<figcaption><strong>Fig. G11.</strong> Static Hermitian self-energy (stage 1), quasiparticle Hamiltonian diagonalization (stage 2), and diagonal one-shot outputs <code>eqp0.dat</code> / <code>eqp1.dat</code> (stage 3).</figcaption>
</figure>

### <span class="n">4.2</span> Quasiparticle self-consistency {: #qp-sc }

`sc_iteration.run_sc_driver`
{: .in-code }

With `calculation = "qsgw"`, each map rotates the orbitals by the current eigenvectors and rebuilds stages 2–4 while reusing the fixed ISDF basis $\zeta$ and centroids:

$$
\psi^\mathrm{QP}_{n\bk}=\sum_m U_{mn\bk}\,\psi_{m\bk},\qquad H'_{mn\bk}=\langle m\bk|T+V^\mathrm{ion}+V^\mathrm{H}[\psi^\mathrm{QP}]+\Sigma^\mathrm{QSGW}[\psi^\mathrm{QP},E^\mathrm{QP}]|n\bk\rangle \tag{4.2}
$$

Anderson mixing acts on $H$ (`sc_history_depth = 20`) until $\max\lvert E^{\mathrm{out}} - E^{\mathrm{in}}\rvert <$ `sc.tol_ev` (default `1e-4` eV; `0.005`–`1e-3` eV typical) within `sc.max_iter` maps (default `30`). Deep semicore blocks stay pinned to DFT under default `sc.semicore = "auto"` ([QSGW](../../theory/qsgw.md)).

### <span class="n">4.3</span> The q → 0 head {: #qp-head }

`head_correction.HeadResolver`
{: .in-code }

At $\bq \to 0$, the singular Coulomb kernel pairs with a vanishing polarizability:

$$
\chi_{00}(\bq,z)=q_a\,S_{ab}(z)\,q_b+O(q^3) \tag{4.3}
$$

The long-wavelength tensor $S_{ab}(z)$ is built from velocity matrix elements in `dipole.h5`; cell averages give $V^{\mathrm{head}}$ and $W^{\mathrm{head}}(z)$, and `head_correction = "full"` folds in wings and body local fields. In QSGW, `sc.head_update = "berry"` updates the velocity with the commutator $[\mathbf{A}_\bk, \Sigma_\bk]$ using Berry curvature from `parallel_transport.h5` ([the q → 0 head](../../theory/q0-head.md)).

### <span class="n">4.4</span> Band extrapolation {: #qp-bx }

`band_extrapolation`
{: .in-code }

On dynamic modes (`band_extrapolation = true`), $\Sigma^c$ is extrapolated past `number_bands_sigma` from three multiplet-clean brackets (default 70%, 85%, and 100% of $N_\Sigma$, requiring $N_\Sigma \ge 2 n_{\mathrm{occ}}$). Raw unextrapolated values remain in the `*_raw` columns of `sigma_diag.dat`. $\chi^0$ is never extrapolated ([Band extrapolation](../../theory/band-extrapolation.md)).

## <span class="n">5</span> Four-current GW {: #four-current }

`relativity = "4c"` (`bispinor = true`) lifts two-component spinors to four-component kinetic-balance states so both charge and Dirac current couple through the Coulomb-gauge photon.
{: .intro }

### <span class="n">5.1</span> Carrier and interaction {: #fc-carrier }

`common.bispinor_init.lift_to_4spinor`
{: .in-code }

Restricted kinetic balance generates the small component from the large two-spinor ($\alpha$ is the fine-structure constant, $\bk+\bG$ in bohr⁻¹):

$$
\Psi_{n\bk}(\bG)=\begin{pmatrix}\psi_{n\bk}(\bG)\\ \tfrac{\alpha}{2}\,\boldsymbol\sigma\cdot(\bk+\bG)\,\psi_{n\bk}(\bG)\end{pmatrix} \tag{5.1}
$$

The current $J^i_{mn} = \Psi^\dagger_m \alpha^i \Psi_n$ gives the exact Pauli orbital + spin magnetization current, while the charge $\rho_{mn} = \psi^\dagger_m\psi_n$ remains the two-spinor Pauli density (avoiding double-counting relativistic PSP spin–orbit/Darwin terms already in the pseudopotential). In Coulomb gauge the static bare interaction is:

$$
D=\begin{pmatrix}v&0\\0&t\end{pmatrix},\qquad t_{ij}=-v\,\big(\delta_{ij}-\hat K_i\hat K_j\big),\qquad \mathbf K=\bq+\bG \tag{5.2}
$$

where $t$ mediates the static transverse Breit interaction and vanishes as $\alpha \to 0$.

### <span class="n">5.2</span> Order in 1/c {: #fc-order }

`gw.gw_config.BispinorGWMode`
{: .in-code }

Because $J^T \sim c^{-1}$ and $\rho \sim c^0$, the polarization blocks scale as $\Pi_{00} \sim c^0$, $\Pi_{0T},\Pi_{T0} \sim c^{-1}$, and $\Pi_{TT} \sim c^{-2}$. With $W_C = (v^{-1}-\Pi_{00})^{-1}$, each `bispinor_route` keeps a distinct order:

| Term of $\Sigma$ | Order | `bare_transverse` | `full_static_cohsex` | `full_tangential` |
|---|---|---|---|---|
| $\rho W_C \rho$ | $c^0$ | run's treatment | static / PPM | full frequency |
| $J^T t J^T$ (bare Breit $\Sigma^B$) + direct fields | $c^{-2}$ | yes | yes | yes |
| $\rho W_C \Pi_{0T} t J^T$ and transpose (mixed) | $c^{-2}$ | no | $\omega=0$ | yes |
| $\rho W_C \Pi_{0T} t \Pi_{T0} W_C \rho$ (mixed feedback) | $c^{-2}$ | no | `cohsex` only, $\omega=0$ | yes |
| $J^T t [\Pi_{TT} + \Pi_{T0} W_C \Pi_{0T}] t J^T$ | $c^{-4}$ | no | $\omega=0$ | yes |

Under time reversal $\Pi_{T0}(\bq, 0) = 0$, so static current screening vanishes (1.2×10⁻⁸ eV on MoS₂); in magnetic systems $\Pi_{T0}(\bq,0) \neq 0$ generates mixed charge–magnetization screening comparable to the spin part of $\Sigma^B$.

### <span class="n">5.3</span> Routes {: #fc-routes }

| System | `bispinor_route` | Requirements |
|---|---|---|
| Time-reversal invariant | `"bare_transverse"` (default) | Any `frequency_dependence` |
| Magnetic, half-metal, Hall/Chern | `"full_tangential"` | `frequency_dependence = "tangential"`, RPA screening; supports `head_correction = "full"` |
| Static screening check | `"full_static_cohsex"` | One-shot `cohsex`/`gn_ppm`/`hl_ppm`; requires `coulomb_truncation = "slab"` when head is on |

`full_tangential` fits the CC, CT/TC, and TT sectors as separate tangential models (band extrapolation applies to CC only). Four-current QSGW always updates both $\rho$ and $\mathbf{J}$ (`density_self_consistent = false` is not supported) and breaks $\Sigma^{xc}$ into `sigCC`, `sigCT`, and `sigTT` in `sigma_diag.dat`.

## Notation {: #notation }

Equations use real time $t$, time-ordered, $\hbar = 1$, and energies in Ry (spin factors and $1/N_k$ prefactors are applied in the Dyson solve with unitary lattice FFTs).

| Symbol | Meaning |
|---|---|
| $N_\mu$, $\br_\mu$, $\zeta_{\bq\mu}(\bG)$ | ISDF centroid count, real-space points, and G-space interpolation vectors |
| $L$, $R$, $P^X_\bk$, $C_\bq$, $Z_\bq$ | Left/right fit windows, band projectors, $\zeta$-fit Gram matrix, and RHS |
| $V_\bq(\mu,\nu)$, $W_\bq(z)$, $W^c=W-V$ | Bare Coulomb, screened interaction, and correlation screening |
| $G^{\gtrless}_\bk$, $\chi^0_\bq$, $t_\ell$, $w_\ell$ | Greater/lesser Green's functions, RPA polarizability, minimax time nodes/weights |
| $b_{j\bq}(\mu)$, $\Omega_{j\bq}$, $R_\bq(\mu,\nu)$ | Shared tangential factors/poles and elementwise PPM residues |
| $\eta$, $\Sigma^x$, $\Sigma^c$, $\Sigma^{\mathrm{QSGW}}$ | Broadening (`broadening`), exchange, correlation, and static Hermitian self-energy |
| $T+V^{\mathrm{ion}}$, $V^{\mathrm H}$, $H_\bk$, $U_\bk$ | One-body operator (`kin_ion.h5`), Hartree potential, QP Hamiltonian, eigenvectors |
| $S_{ab}(z)$, $V^{\mathrm{head}}$, $W^{\mathrm{head}}$ | Long-wavelength response tensor and $\bq \to 0$ heads |
| $\Psi_{n\bk}$, $\alpha$, $t_{ij}$, $\Pi_{IJ}$, $\Sigma^B$ | Kinetic-balance 4-spinor, fine-structure constant, transverse photon, polarization blocks, bare Breit exchange |

## References {: #refs }

1. L. Hedin, Phys. Rev. 139, A796 (1965).
2. A. L. Fetter and J. D. Walecka, *Quantum Theory of Many-Particle Systems* (McGraw-Hill, 1971).
3. M. S. Hybertsen and S. G. Louie, Phys. Rev. B 34, 5390 (1986).
4. R. W. Godby and R. J. Needs, Phys. Rev. Lett. 62, 1169 (1989).
5. D. A. Leon, C. Cardoso, T. Chiarotti, D. Varsano, E. Molinari and A. Ferretti, Phys. Rev. B 104, 115157 (2021).
6. D. A. Leon, A. Ferretti, D. Varsano, E. Molinari and C. Cardoso, Phys. Rev. B 107, 155130 (2023).
7. T. Kotani, M. van Schilfgaarde and S. V. Faleev, Phys. Rev. B 76, 165106 (2007).
8. J. Lu and L. Ying, J. Comput. Phys. 302, 329 (2015).
9. H. N. Rojas, R. W. Godby and R. J. Needs, Phys. Rev. Lett. 74, 1827 (1995).
10. M. Kaltak, J. Klimeš and G. Kresse, J. Chem. Theory Comput. 10, 2498 (2014).
11. M. Kim, G. J. Martyna and S. Ismail-Beigi, Phys. Rev. B 101, 035139 (2020).
12. C. Beattie and S. Gugercin, in *Model Reduction and Approximation* (SIAM, 2017).
13. J. Deslippe, G. Samsonidze, D. A. Strubbe, M. Jain, M. L. Cohen and S. G. Louie, Comput. Phys. Commun. 183, 1269 (2012).
