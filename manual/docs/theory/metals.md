# Metals

`[gw] smearing` Fixed-$N$ Fermi–Dirac occupations across $\chi^0$, the intraband $\bq\to 0$ head, and $\Sigma$, and how metallic GW runs are configured in LORRAX.
{: .page-summary }

LORRAX detects metals automatically from fractional occupations in `WFN.h5` rather than from a separate material flag. Once classified as metallic, the entire GW pipeline uses one consistent fixed-$N$ Fermi–Dirac occupation state across the independent-particle polarizability, the intraband $\bq\to 0$ head, and the self-energy, with `[gw] frequency_dependence = "tangential"` serving as the production full-frequency route.

<figure class="flowchart" markdown>
[![Metals: Fermi–Dirac occupations](../assets/figures/g14.png)](../assets/figures/g14.png)
<figcaption><strong>Fig. G14.</strong> Fixed-$N$ Fermi–Dirac occupations $f_{n\bk}$ weight the greater branch by $1 - f$ and the lesser branch by $f$ in retarded $\chi^0$, enter the intraband head average, and weight both causal branches of $\Sigma$. Partly filled bands contribute to both $G^>$ and $G^<$.</figcaption>
</figure>

## Fixed-N Fermi–Dirac occupations {: #occ-map }

If any occupation in `WFN.h5` lies more than $10^{-6}$ away from an integer, LORRAX classifies the system as a metal. Metallic calculations always use Fermi–Dirac occupations with electronic temperature $k_B T$ given by `[gw] smearing` in **eV**, solving for the Fermi level $E_F$ by safeguarded bisection at fixed electron count $N_e$:

$$
f_{n\bk} = \frac{1}{1 + e^{(E_{n\bk} - E_F)/(k_B T)}},
\qquad
\frac{2}{n_{\mathrm{spin}}n_{\mathrm{spinor}}}\sum_{\bk} w_\bk \sum_n f_{n\bk} = N_e.
$$

Because `WFN.h5` does not record the DFT smearing width, `[gw] smearing` is required on metals (e.g. `0.1` eV ≈ 1160 K; typical literature range `0.05`–`0.1` eV ≈ 580–1160 K) and rejected on insulators. When preparing inputs with Quantum ESPRESSO using `smearing = 'fd'`, convert `degauss` from Rydberg to eV via `smearing = degauss * 13.605693`. At startup, LORRAX verifies that the solved Fermi–Dirac table matches `WFN.h5` to $10^{-8}$ in $N_e$ and $10^{-6}$ in $\max|\Delta f|$.

A band belongs to the occupied support whenever $|f_{n\bk}| \ge 10^{-5}$ and to the empty support whenever $|1 - f_{n\bk}| \ge 10^{-5}$, which for Fermi–Dirac occupations corresponds to

$$
|E_{n\bk} - E_F| \le \ln(10^5 - 1)\,k_B T \approx 11.5\,k_B T.
$$

Partly filled bands near the Fermi surface therefore appear in both supports across $\chi^0$ and $\Sigma$. In QSGW, each iteration solves a fresh $(f, E_F)$ pair from its own Hamiltonian without ever mixing $E_F$, keeping $F[H]$ a pure function of $H$ ([QSGW](qsgw.md#om-occ)). Do not combine `[gw] smearing` with the insulator-only Methfessel–Paxton dial `[expert] occ_broadening`; a metal uses only $k_B T$.

## Independent-particle response with fractional occupations {: #response }

Because partially filled bands act as both electrons and holes and transition energies run continuously through zero, LORRAX evaluates the retarded Adler–Wiser polarizability using the exact algebraic identity $f_m - f_n = f_m(1 - f_n) - (1 - f_m)f_n$ (with $m$ at $\bk - \bq$ and $n$ at $\bk$):

$$
\chi^0_\bq(\br_\mu,\br_\nu;z) = \frac{1}{N_k}\sum_{\bk mn} \frac{f_m(1 - f_n) - (1 - f_m)f_n}{E_m - E_n + z}\,\rho_{mn}(\br_\mu)\,\rho^*_{mn}(\br_\nu),
\qquad \mathrm{Im}\,z > 0.
$$

In real time ($t > 0$), these two terms become the retarded product $-i\,G^>_\bR(\br_\mu,\br_\nu;t)\,G^<_{-\bR}(\br_\nu,\br_\mu;-t) + i\,G^<_\bR(\br_\mu,\br_\nu;t)\,G^>_{-\bR}(\br_\nu,\br_\mu;-t)$, where $G^>$ is weighted by $1 - f$ and $G^<$ by $f$. Each time node still requires only two single-band matrix products, and no band-pair array is ever formed. The weights $f(1 - f)$ vanish pointwise on the occupied–occupied and empty–empty blocks. The only cancellation left is in the Fermi shell, where each product is at most $1/4$, so the time quadrature never discretizes a large cancellation.

<span id="resp-plan"></span><span id="resp-origin"></span>For the scalar head's double-parallel frequency plan ([the q → 0 head](q0-head.md#poles-samples)), metals use a quadratic grading exponent $\alpha = 2$ to concentrate samples near low frequencies and displace the first near-line sample slightly off the zero-energy intraband transitions:

$$
z_0 = i\varpi_0, \qquad \varpi_0 = 2 \times 10^{-5}\ \mathrm{Ry},
$$

controlled by `[expert] mpa_metal_origin_shift_ry` (rejected on insulators). Because a damped complex-time quadrature at height $\varpi_0$ would need roughly $10^6$ nodes, LORRAX evaluates this single origin sample directly by an ordered band-pair scan. At strictly static $z = 0$, degenerate pairs use the exact analytical derivative limit rather than a divided difference,

$$
\lim_{E' \to E}\frac{f(E) - f(E')}{E' - E} = -\frac{\partial f}{\partial E} = \frac{f(1 - f)}{k_B T},
$$

and at $\bq = 0$ the diagonal-pair block is replaced by the static Fermi-surface operator $\chi_{FS}$ defined below.

## The intraband response and metallic head {: #head }

A metal's long-wavelength limit depends on the order of limits. Taking $\omega \to 0$ first gives Thomas–Fermi screening; taking $q \to 0$ first gives a Drude term that diverges as $1/\omega^2$. Inside the $\Gamma$ cell of the mini-BZ both meet, and the head resolves them sample by sample.

<span id="head-drude"></span>At high frequencies ($|z| \gg q v_F$), the intraband polarizability behaves as $\bq\cdot D\cdot\bq/z^2$. Using tetrahedron $\delta(E - E_F)$ weights $\bar{w}_{nm} = (w_n + w_m)/2$, spin prefactor $C = 2/(n_{\mathrm{spin}}n_{\mathrm{spinor}})$, and nonlocal velocities from `dipole.h5` ([velocity operator](velocity-operator.md)), LORRAX constructs the multiplet-invariant Drude tensor and directional plasma frequency directly from the electronic structure:

$$
D_{ab} = \frac{C}{V_{\mathrm{cell}} N_k}\sum_\bk \sum_{nm} \phi_{nm}\,\bar{w}_{nm}\,v^{a*}_{nm\bk}\,v^b_{nm\bk},
\qquad
\omega_{\mathrm{pl}}^2(\hat{\bq}) = 8\pi\,\hat{\bq}\cdot D\cdot\hat{\bq}.
$$

Free electrons give $D = 2n$, i.e. $\omega_{\mathrm{pl}}^2 = 16\pi n$ Ry². No fitted or experimental plasma frequency enters.

A near-degenerate pair at the Fermi level is neither purely interband nor purely intraband on a finite grid. LORRAX splits every pair continuously using a two-band Padé weight built from the mini-BZ cell's Coulomb-weighted second moment $Q_{ab}$:

$$
\phi_{nm} = \frac{\epsilon^2_{nm}}{\Delta^2_{nm} + \epsilon^2_{nm}},
\qquad
\epsilon^2_{nm} = \mathrm{tr}\,Q\,\big[\delta v\,\delta v^{\mathsf T} + 4\,\mathrm{Re}\,v^*_{nm}v^{\mathsf T}_{nm}\big],
\qquad
\delta v = v_{mm} - v_{nn}.
$$

The interband tensor $S_{ab}$ keeps $1 - \phi_{nm}$ while the intraband term takes $\phi_{nm}$ (exact degeneracies with $|\Delta_{nm}| < 10^{-6}$ Ry take $\phi_{nm} = 1$), leaving the combined $S + D$ $f$-sum exact.

<span id="head-tf"></span>Inside the mini-BZ cell average, the Drude limit is replaced at every sample $\bq$ by the anisotropic Lindhard intraband response $\chi^{\mathrm{intra}}(\bq, z)$ computed from the band velocities [1]:

$$
\bar{W}^c_{00}(z) = \left\langle \frac{v(\bq)}{1 - v(\bq)\,\big[\bq\cdot S(z)\cdot\bq + \chi^{\mathrm{intra}}(\bq, z)\big]} \right\rangle_{\mathrm{mBZ}} - \bar{v}_{00}.
$$

Because $\chi^{\mathrm{intra}}(\bq, z)$ smoothly connects the Drude regime ($|z| \gg q v_F$) to $-N_0$ as $z \to 0$—where $N_0 = \frac{C}{V_{\mathrm{cell}} N_k}\sum_{n\bk} w_{n\bk}$ is the Fermi-level density of states per volume—the static head naturally recovers Thomas–Fermi screening on top of the interband dielectric tensor:

$$
\bar{W}_{00}(0) = \left\langle \frac{8\pi}{\bq\cdot\epsilon_\infty\cdot\bq + \kappa^2} \right\rangle_{\mathrm{mBZ}},
\qquad
\epsilon_\infty = 1 - 8\pi S(0),
\qquad
\kappa^2 = 8\pi N_0.
$$

Under the default `head_correction = "full"`, LORRAX dresses the headless $\Gamma$ body with the static intraband operator $\chi_{FS} = -C\sum_{n\bk} w_{n\bk} u_{n\bk} u_{n\bk}^{\mathsf T}$, where $u_{n\bk}(\br_\mu) = \sum_\sigma |\psi_{n\bk\sigma}(\br_\mu)|^2$, via $W_{\mathrm{st}} = (1 - W_\Gamma\chi_{FS})^{-1}W_\Gamma$, yielding an effective screening wavevector $0 < \kappa^2_{\mathrm{eff}} \le \kappa^2$. This folded metallic head works on all bulk tangential metals (`coulomb_truncation = "none"`), including magnetic metals with broken time-reversal symmetry, which fold the signed $\Gamma$ body using static Thomas–Fermi at $z = 0$. Two-dimensional metallic slabs are not yet supported.

## Self-energy and supported routes on metals {: #refusals }

Production metallic GW and QSGW runs use `[gw] frequency_dependence = "tangential"` ([tangential W](tangential-w.md#bank-accuracy)). The causal branches keep their topology; their membership becomes a weight, with $1 - f_m$ weighting the empty branch and $f_m$ weighting the occupied branch:

$$
\Sigma^c_{n\bk}(\omega) = \sum_{\bq mj} \lvert\langle n\bk|b_{j\bq}|m\,\bk-\bq\rangle\rvert^2 \left[\frac{1 - f_m}{\omega - E_m - \Omega_{j\bq} + i\eta} + \frac{f_m}{\omega - E_m + \Omega_{j\bq} - i\eta}\right].
$$

The dynamic $\bq\to 0$ head uses the exact same per-state occupations, reducing on shell to

$$
\Sigma^{c,\mathrm{head}}_{n\bk}(E_{n\bk}) = \frac{\tfrac{1}{2} - f_{n\bk}}{V_{\mathrm{cell}} N_k}\,\bar{W}^c_{00}(z \to 0).
$$

On-shell energies and QSGW maps therefore see the static head; the intraband shape moves $Z$ and off-shell values.

Routes that assume a band gap or integer occupations stop during input validation on metallic wavefunctions:

| Setting | Behavior on metals | Notes |
|---|---|---|
| `frequency_dependence = "tangential"` | <span class="status production">Production</span> | Insulators, metals, and broken-TRS metals |
| `frequency_dependence = "hf"` or `"cd"` | Supported | Bare exchange; pole-free CD (`head_correction = "off"`) |
| `frequency_dependence = "mpa"` | TRS metals only | Broken-TRS metals stop with an error |
| `"cohsex"`, `"gn_ppm"`, `"hl_ppm"`, `"bse_ladder"`, `"w_rpa_resolvent"`, `interband_commutator` | Unsupported | Require a gapped insulator and stop at validation |

In addition, metallic runs verify several consistency conditions at startup: `[gw] smearing` must be positive and not paired with `[expert] occ_broadening > 0`, `[system] coulomb_truncation` must be `"none"` whenever the metallic head is active, per-map QSGW head updates via `"berry"` or `"dft_velocity"` require `frequency_dependence = "tangential"`, and `dipole.h5` must match the active wavefunction file, velocity operator, and band window ([the q → 0 head](q0-head.md#sources)).

## References

1. J. Lindhard, *K. Dan. Vidensk. Selsk. Mat.-Fys. Medd.* **28**, 8 (1954); S. L. Adler, *Phys. Rev.* **126**, 413 (1962); N. Wiser, *Phys. Rev.* **129**, 62 (1963).
2. H. N. Rojas, R. W. Godby, and R. J. Needs, *Phys. Rev. Lett.* **74**, 1827 (1995); M. Kim, G. J. Martyna, and S. Ismail-Beigi, *Phys. Rev. B* **101**, 035139 (2020); D. A. Leon, A. Ferretti, D. Varsano, E. Molinari, and C. Cardoso, *Phys. Rev. B* **107**, 155130 (2023).
