# minimax

`import minimax` Time–frequency quadrature service: short exponential sums for every frequency kernel in GW.
{: .page-summary }

`minimax` replaces frequency convolutions in $\chi^0$ and $\Sigma$ with short sums over time nodes by approximating each complex pole denominator as $1/d \approx \sum_i w_i e^{i t_i d}$. Node counts depend only on the pole bandwidths of $G$ and $W$, the broadening $\eta$, and the target error — never on the number of bands, k points, or centroids. Derivations are in [Time–frequency transforms](../theory/time-frequency.md) and [Frequency treatments](../theory/frequency-treatments.md).
{: .lead }

<div class="glance" markdown>

Import
:   `import minimax` (top-level names only; PEP 562 lazy submodules)

Depends on
:   NumPy at import; SciPy loads lazily inside builders that need it

Devices
:   Host `float64` NumPy; GW converts rules to `complex128` JAX arrays (`gw.minimax_screening.MinimaxNodes`)

Used by
:   `gw.minimax_screening`, `gw.screening`, `gw.sigma_box_plan`, `gw.response_bank`, `gw.mpa.model`, `gw.cd.chi0_rules`, `gw.w_isdf`

</div>

## 1 From physics to a rule {: #physics }

### 1.1 Regimes and node counts {: #poles }

Every $\chi^0(z)$ term has a transition denominator $z \pm \Delta$ with $\Delta = \varepsilon_c - \varepsilon_v \in [\Delta_{\min}, \Delta_{\max}]$, and every $\Sigma^c(\omega)$ term has a pole-pair denominator $d = \omega - \varepsilon_{n'} \mp \Omega_j \pm i(\eta + \gamma_j)$ ([Time–frequency transforms](../theory/time-frequency.md)). Approximating $1/d = -i\int_0^\infty e^{ids}\,ds$ uniformly on the denominator box factorizes each node into $G(t_i)$, $W^c(t_i)$, and $e^{i t_i \omega}$. The occupied branch of $\Sigma$ is the lower-half-plane mirror image and uses the complex-conjugate rule.

| Regime | Domain | Contour | Node count |
|---|---|---|---|
| sign-definite | $\mathrm{Re}\,d$ keeps one sign ($\chi^0$ at $z=0$ or $i\omega_p$; off-resonant $\Sigma$) | imaginary time (pure decay $e^{-\lvert d\rvert\tau}$) | $N \approx \ln(16R)\ln(1/\varepsilon)/\pi^2$, $R=\lvert d\rvert_{\max}/\lvert d\rvert_{\min}$; independent of $\eta$ |
| resonant | $\mathrm{Re}\,d$ crosses zero ($\Sigma$ near $\omega \approx \varepsilon + \Omega$) | bent complex-time contour | $N \propto m/\eta$ with $m$ the shorter side of $\mathrm{Re}\,d$ around zero (vs $(B/\eta)\ln(1/\varepsilon)/2\pi$ for a uniform grid) |
| damped line | $\chi^0$ on $\mathrm{Im}\,z = \varpi$ (MPA) | real time damped by $\varpi$ | $N \propto a = (\max\lvert\omega\rvert + \Delta_{\max})/\varpi$ (~$7a$ at $10^{-8}$) |

### 1.2 Input parameters {: #variables }

All internal energies are in Ry and times in $\text{Ry}^{-1}$.

| Symbol | Meaning | Source / keyword | Default |
|---|---|---|---|
| $\Delta_{\min}, \Delta_{\max}$ | smallest/largest transition ($R = \Delta_{\max}/\Delta_{\min}$); floored at occupation smearing on metals | band energies across $\chi^0$/$\Sigma$ windows | — |
| $\varepsilon_\chi$, $N_{\max}$ | static/probe $1/\Delta$ absolute error ($\text{Ry}^{-1}$) and node cap | [`minimax_target_error`](../drivers/gw/keywords.md#minimax_target_error), [`minimax_max_nodes`](../drivers/gw/keywords.md#minimax_max_nodes) | $10^{-6}$, `64` |
| $\omega_p$, $z=\omega+i\varpi$ | plasmon-pole probe frequency (GN imaginary, HL real); MPA/tangential sample frequencies | `ppm_omega_p`, screening sample plan | 2 Ry (GN) |
| $\eta$, $\varepsilon_\Sigma$ | $\Sigma$ broadening (eV in deck, converted to Ry) and $\Sigma$ error bound (peak-relative near resonance, relative off-resonance) | [`broadening`](../drivers/gw/keywords.md#broadening) (legacy `sigma_regularization_ev`), [`sigma_quadrature_eps`](../drivers/gw/keywords.md#sigma_quadrature_eps) | 0.25 eV, $10^{-4}$ |
| $[E_{\min},E_{\max}]$, $[\Omega,\gamma]$, $[\omega_{\min},\omega_{\max}]$ | $G$ window states (from $E_F$), $W^c$ pole ranges, $\Sigma$ output frequency window | window setup | $\approx \pm 10$ eV |
| $\beta$, bank tolerance | inverse temperature (finite-$T$ $\chi^0$); tangential shared-rule relative tolerance | occupation state; [`sigma_w_accuracy`](../drivers/gw/keywords.md#sigma_w_accuracy) | —; $10^{-8}$ (`"production"`) |

### 1.3 Constructor map {: #which }

| Kernel and domain | Contour | Constructor | Error measure | LORRAX caller |
|---|---|---|---|---|
| $1/\Delta$ on $[\Delta_{\min},\Delta_{\max}]$ (static $\chi^0$) | imaginary, $\tau_i>0$ | `serve(family='noncrossing')` | absolute, Remez-optimal | `gw.minimax_screening.solve_laplace_minimax_interval` |
| $\Delta/(\Delta^2+\omega_p^2)$ (GN probe) | imaginary | `response_laplace_rule` at $z=i\omega_p$ | relative, continuum bound | `gw.minimax_screening.build_imag_probe_response_rule` |
| $\Delta/(\Delta^2+\omega_p^2)$ (imaginary MPA) | imaginary | `serve(family='noncrossing_imag')` | absolute, grid-checked | `gw.minimax_screening.build_imag_quadrature` |
| $\Delta/(\Delta^2-\omega_p^2)$, real $\omega_p>\Delta_{\max}$ (HL) | imaginary, both signs | two `serve(family='noncrossing')` | absolute | `gw.minimax_screening.build_real_quadrature` |
| odd $\omega_p/(\Delta^2+\omega_p^2)$ (broken TRS) | even times + $\le 16$ | `augment_odd_laplace` | absolute, sampled | `gw.minimax_screening.solve_laplace_minimax_imag_interval` |
| $K_z(\Delta)$ on $\mathrm{Im}\,z=\varpi$ (MPA) | real, $t_i>0$, positive | `damped_line_rule` | relative to $1/\varpi$ | `gw.mpa.model` |
| $K_z(\Delta)$ at many complex $z$ (tangential $W$) | complex | `ResponseGroupTree`, `response_group_rules` | relative, sampled | `gw.response_bank` |
| $K_z(\Delta)$ crossing support (CD) | imaginary, closed form | `response_imaginary_rule` | relative, sampled | `gw.cd.chi0_rules` |
| finite-$T$ bosonic Matsubara $\chi^0$ | imaginary, $(0,\beta/2]$ | `matsubara_response_rule` | relative per target | `gw.w_isdf` |
| $1/d$ on a $\Sigma$ denominator box | complex (bent or ray) | `analytic_box_rule` | peak-relative or relative | `gw.sigma_box_plan` |
| $1/d$ on one line $\mathrm{Im}\,d=\eta$ (PPM $\Sigma$) | real | `analytic_line_box_rule` | peak-relative | `gw.sigma_box_plan` |

Rules are specific to their kernel, domain, and error norm and cannot be swapped across kernels even at identical bandwidths.

### 1.4 Construction recipes {: #recipe }

- **Static $\chi^0$ ($z=0$):** set $\Delta_{\min}=\max(E_c^{\min}-E_v^{\max}, \sigma_{\rm occ})$ ($\sigma_{\rm occ}=10^{-12}$ on insulators), $R=\Delta_{\max}/\Delta_{\min}$, call `serve(family='noncrossing', target='inverse', range_value=R, error_bound=eps*x_min, n_max=N_max)`, and rescale $\tau_i = \hat{\tau}_i/\Delta_{\min}$, $\alpha_i = \hat w_i/\Delta_{\min}$, error $= \hat{\varepsilon}/\Delta_{\min}$. If `max_error > error_bound` at $N_{\max}$, raise `GATE minimax_node_cap`.
- **$\Sigma$ window (empty branch):** take $\mathrm{Re}\,d \in [\omega_{\min}-E_{\max}-\Omega_{\max}, \omega_{\max}-E_{\min}-\Omega_{\min}]$, pad by $\max(0.02\,\text{width}, 0.02\,\eta)$ without moving any edge more than 30% toward zero (preserving sign-definiteness), set $\mathrm{Im}\,d \in [\eta+\gamma_{\min}, \eta+\gamma_{\max}]$, and call `analytic_box_rule(box, eps_sigma)`. Reject the rule if `sup_error > eps_sigma`.
- **MPA damped line:** pass `freq_max` $= \max\lvert\omega\rvert + \Delta_{\max}$ (not $\Delta_{\max}$ alone, since $e^{i\omega t}\sin\Delta t$ oscillates at $\omega\pm\Delta$) to `damped_line_rule(varpi, freq_max, rel_tol=...)`.

### 1.5 Representative counts {: #examples }

| Request | Inputs | Nodes | Achieved error | CPU time |
|---|---|---|---|---|
| static $\chi^0$, `noncrossing` | gap 0.5 eV, $\Delta_{\max}$ 100 eV ($R=200$), $\varepsilon_\chi=10^{-6}\;\text{Ry}^{-1}$ | 12 | $4.9\times 10^{-7}$ | 0.1 s |
| GN probe, `response_laplace_rule` | same window, $z=2i$ Ry, `rel_tol` $10^{-6}$ | 27 | certified | 0.3 s |
| $\Sigma$ crossing box, `analytic_box_rule` | $\mathrm{Re}\,d \in [-21, +9]$ eV, $\eta=0.25$ eV, $\varepsilon_\Sigma=10^{-4}$ | 110 | $4.0\times 10^{-5}$ | 0.5 s |
| $\Sigma$ sign-definite box | $\mathrm{Re}\,d \in [-112, -1]$ eV, $\eta=0.25$ eV | 8 (88° ray) | $8.3\times 10^{-5}$ | < 0.1 s |
| MPA / Matsubara | $\varpi=0.2$ Ry, `freq_max`=200 eV / $T=300$ K, $k\in\{0,1,2,4,8\}$ | 519 / 30 | $10^{-8}$ rel | — / 2.3 s |

```python
import minimax

RY = 13.605693122994
x_min, x_max = 0.5 / RY, 100.0 / RY
q = minimax.serve(family="noncrossing", target="inverse",
                  range_value=x_max / x_min, error_bound=1e-6 * x_min, n_max=64)
tau, alpha = q.nodes / x_min, q.weights / x_min      # 1/x ~ sum(alpha * exp(-tau * x))

eta = 0.25 / RY
rule = minimax.analytic_box_rule((-21 / RY, 9 / RY, eta, eta), 1e-4)
# 1/d ~ sum(rule.weights * exp(1j * rule.times * d))
```

## 2 API reference {: #api }

All names are top-level attributes of `minimax`; items marked *lazy* import SciPy/builders on first access via PEP 562.

### 2.1 Vocabulary {: #api-vocabulary }

- `TARGETS: Mapping[str, TargetSpec(name, definition, version, domain)]`: `inverse`, `inverse_imag`, `hgl`, `fermi`, `complex_laplace`, `damped_line`.
- `FAMILIES: Mapping[str, FamilySpec(name, route, target, character, range_param, wired, description)]`: indexed by `(omega, varpi)` character from `CHARACTERS = ('static', 'real', 'imag', 'strip')`:
  - $\varpi = 0$: `noncrossing` ($\omega=0$, wired), `crossing` ($\omega \ne 0$, wired).
  - $\varpi \ne 0$: `noncrossing_imag` (wired) and `complex_laplace` (unwired) at $\omega=0$; `damped_line` (unwired; MPA calls `damped_*_rule`) at $\omega \ne 0$.
- `families_for_character(character)` and `family_for_character(character) -> str` (raises `SamplingUnsupported` on `'strip'`).

### 2.2 Served rules {: #api-serve }

```python
serve(*, family, target, range_value, error_bound, n_max,
      eps_q=None, omega_hat=None) -> Quadrature
```

Solves one scaled rule in process (LRU-cached per process on rounded inputs) and emits a one-time `RuntimeWarning` per distinct request (`reset_announcements()` clears it). `solve_uncertified(...)` is the underlying validated entry point.

- `family`/`target`: `('noncrossing', 'inverse')`, `('noncrossing_imag', 'inverse_imag')` (requires `omega_hat = omega_p / x_min`), or `('crossing', 'hgl' | 'fermi')` (`eps_q` tail cut, default $10^{-3}$).
- `error_bound`: sup-norm error on the scaled interval ($[1, R]$ or $[0, A]$); pass $\varepsilon x_{\min}$ for physical tolerance $\varepsilon$.
- `n_max`: node cap. If $N_{\max}$ misses `error_bound`, `serve` returns the $N_{\max}$ rule with its larger `max_error` rather than raising.

`Quadrature` fields: `nodes`, `weights`, `family`, `target`, `range_param`, `range_value`, `error_bound`, `max_error`, `kappa0`, `kappa1`, `provenance`, `node_count`. `Provenance(source, table_hash, generator_commit, generation_backend, certified)` (`runtime_provenance(tau, w)`) records `source='runtime-uncertified'`, `certified=False`, SHA-256 `table_hash`, and `one_line()`.

- `noncrossing_kappa0(tau, weights, range_value, *, n_eval=512) -> float`: evaluates $\max_{u\in[1,R]} u \sum_l \lvert w_l \rvert e^{-\tau_l u}$ (`n_eval` is keyword-only).
- `noncrossing_levelled(R, eps, N_max=64) -> (tau, weights, N, err)` (*lazy*): minimax-optimal Remez rule on $[1, R]$.
- `certify_noncrossing(tau, weights, R, M=None, iters=12) -> (lower, upper)` (*lazy*): brackets true error via alternation lower bound and refined dense sup.
- Internal solver helpers (*lazy*, SciPy): `G_hgl`, `G_fermi`, `tau_max_hgl`, `tau_max_fermi`, `noncrossing_imag_grids`, `crossing_grids`, `solve_noncrossing_imag`, `solve_crossing`.

### 2.3 $\Sigma$ denominator rules {: #api-box }

```python
analytic_box_rule(box, eps, *, mass_cap=83.0, relative=None) -> UniformRule   # lazy
analytic_line_box_rule(box, eps) -> UniformRule                              # lazy
```

`analytic_box_rule` builds $1/d \approx \sum_k w_k e^{i t_k d}$ on `(re_lo, re_hi, im_lo, im_hi)` ($0 < \text{im\_lo} \le \text{im\_hi}$) in one energy unit via formulaic nodes + one ridge linear least-squares solve (`0.05 * eps`), under a BLAS thread pin of $\min(16, \text{affinity CPUs})$:

- **Crossing box** ($0 \in [\text{re\_lo}, \text{re\_hi}]$): bent contour at depth $c/m$ ($c \in [2, 4]$, narrow sides $< 4\eta$ padded to $4\eta$) with vertical leg and imaginary-axis Gauss sets (`eps` peak-relative $\eta\lvert Q-1/d\rvert$).
- **Sign-definite box:** log-spaced times on a rotated ray (`eps` relative $\lvert d\rvert\lvert Q-1/d\rvert$; override via `relative=`).
- **Acceptance:** requires boundary sup $\le \text{eps}$ and term mass $\rho \sum_k \lvert w_k e^{i t_k d}\rvert \le \text{mass\_cap}$ across up to six refinement steps; if all miss, returns the last rule with `sup_error > eps` for the caller to reject.

`analytic_line_box_rule` handles zero-height crossing lines (`im_lo == im_hi`, real PPM poles) with composite real-time Gauss–Legendre (without $e^{-\eta t}$ baked into weights).

`UniformRule` fields: `times`, `weights`, `box`, `eps`, `relative`, `theta_deg`, `rank`, `sup_error`, `kappa_max`, `seconds`, `roundoff_amplification`; plus `node_count` and `one_line()`. Helpers (*lazy*): `crossing_nodes(box, eps, rung=0, bend=None)`, `sector_degree(box, eps, rung=0)`, `boundary_samples(box, theta_deg, horizon, eps, p=6.0)`, `rule_sup_error(times, weights, d, rho=None)`, `rule_roundoff_amplification(times, weights, d, rho)`.

### 2.4 Response rules {: #api-response }

All take Ry inputs with $\mathrm{Im}\,z > 0$ and `rel_tol` $\in [10^{-13}, 0.1)$, returning $\text{Ry}^{-1}$ times and $s = z^2$ derivatives (*lazy*):

```python
response_laplace_rule(delta_lo_ry, delta_hi_ry, z_ry, *, rel_tol=1e-8,
                      previous=None, domain_pad_ry=0.0, ordered=False,
                      reference_ry=None) -> dict
response_group_rules(lo_ry, hi_ry, z_ry, *, rel_tol=1e-8, previous=None,
                     decay_rate=0.0, pencil=None, panels=False,
                     capacity=None, max_kappa=None) -> list[dict]
ResponseGroupTree(lo_ry, hi_ry, z_ry, *, rel_tol=1e-8, previous=None,
                  decay_rate=0.0, pencil=None, panels=False, capacity=None,
                  max_kappa=None, causal_packets=False, share_line=False)
response_imaginary_rule(lo_ry, hi_ry, z_ry, *, rel_tol=1e-8,
                        node_capacity=384, max_kappa=RESPONSE_MAX_KAPPA)
```

- `response_laplace_rule`: positive real times for $\mathrm{Re}\,z$ outside $[\Delta_{\rm lo}, \Delta_{\rm hi}]$ with continuum residual certificate (degree $\le 64$); supports `ordered=True` for odd channel and `previous=` reuse.
- `response_group_rules` / `ResponseGroupTree`: stacked Hankel shift pencil sharing complex times across multiple tangential supports (`RESPONSE_RULE_CAPACITY = 192`, padded to `RESPONSE_NODE_CAPACITY = 384`, coefficient-mass cap `RESPONSE_MAX_KAPPA = 5000.0`). On failure, falls back to `response_imaginary_rule` or halves the group. `ResponseGroupTree` exposes node-by-node execution (`size`, `children`, `speculative_children`, `tried`, `attempt`, `pending`, `pencil_shapes`, `warm`, `rules`) for parallel multi-process construction.
- `response_imaginary_rule`: closed-form Gauss–Legendre on $t = is$ for poles inside the transition interval (`None` if capacity or error cap is exceeded).

### 2.5 Damped-line rules (MPA) {: #api-damped }

```python
damped_line_rule(varpi, freq_max, *, rel_tol=DEFAULT_DAMPED_REL_TOL,
                 wavelengths_per_panel=DEFAULT_WAVELENGTHS_PER_PANEL,
                 max_order=256) -> dict   # lazy
```

Composite positive-weight Gauss–Legendre rule for $K_z(\Delta) = -2\int_0^\infty dt\,e^{-\varpi t} e^{i\omega t} \sin(\Delta t)$ ($\varpi > 0$, `freq_max` $= \max\lvert\omega\rvert + \Delta_{\max}$, `rel_tol` relative to $1/\varpi$; defaults `1e-8` and `16.0`). Returns `t`, `h`, `t_max`, `n_panels`, `orders`, `a_dim`, `kappa0`. Rectangle variants (*lazy*): `damped_rectangle_rule(gamma_min, gamma_max, freq_max, *, rel_tol=1e-8, wavelengths_per_panel=16.0, max_order=256)`, `damped_rectangle_gauss_rule(gamma_min, gamma_max, freq_max, *, rel_tol=1e-8, max_nodes=500)`, and `damped_rectangle_positive_rule(gamma_min, gamma_max, freq_max, *, rel_tol=1e-8, max_nodes=500)` (scores panelled and global rules and returns the smaller passing rule).

### 2.6 Other constructors {: #api-other }

| Constructor (*lazy*) | Kernel | Returns |
|---|---|---|
| `augment_odd_laplace(times, x_min, x_max, omega, *, tolerance, max_extra=16, grid_size=4096, candidates=48)` | odd $\omega/(x^2+\omega^2)$ extending an even rule by $\le 16$ nodes | `(times, odd_weights, added_count, sampled_max_error)`; raises if `tolerance` is missed |
| `matsubara_response_rule(beta_ry_inv, delta_max_ry, n_indices, *, rel_tol=1e-8)` | bosonic Matsubara $\chi(i\nu_k)$ via KMS pairing on $(0,\beta/2]$ | dict with `t`, complex `weights [n_nu, L]`, `nu_ry`, `certificate`, `node_digest` |
| `damped_line_reciprocal(bandwidth_over_broadening, tolerance)` | $1/(u+i)$ on $\lvert u\rvert \le u_{\max}$; rescale via `.rescaled(eta)` | analytic reciprocal rule (`times`, `evaluate(x)`) |

### 2.7 Exceptions {: #api-refusals }

Service errors inherit from `MinimaxRefusal(RuntimeError)`: `UnknownTarget` (invalid family/target/keyword or missing `omega_hat`), `UncertifiedSolveRefused` (unwired `complex_laplace` or `damped_line`), and `SamplingUnsupported` (`family_for_character('strip')` or unknown character). Invalid domains raise `ValueError`.

## 3 Invariants and gotchas {: #gotchas }

- **Pass scaled tolerances to `serve`.** Request `error_bound = eps * x_min` and divide returned `nodes`/`weights`/`max_error` by `x_min`.
- **Check `max_error` after `serve` and `sup_error` after `analytic_box_rule`.** Neither raises automatically when its cap is hit.
- **Floor $\Delta_{\min}$ at the smearing width on metals.** Passing $10^{-12}$ stalls the solver because $(f_v - f_c)$ vanishes linearly below the smearing scale.
- **Include $\max\lvert\omega\rvert$ in `damped_line_rule(..., freq_max=...)`.** Using $\Delta_{\max}$ alone under-resolves nonzero real frequencies.
- **Compare rules by node count and error, not raw bytes.** Local LAPACK and thread counts can perturb node positions in the last digits across hosts.

## 4 Where LORRAX uses it {: #uses }

| File | Use |
|---|---|
| `src/gw/minimax_screening.py`, `src/gw/screening.py` | rescales `serve`, `response_laplace_rule`, and `augment_odd_laplace` into Ry for static, GN, and HL probes |
| `src/gw/sigma_box_plan.py` | builds $\Sigma$ denominator boxes via `analytic_box_rule` / `analytic_line_box_rule` |
| `src/gw/response_bank.py` | tangential shared complex-time rules via `ResponseGroupTree` |
| `src/gw/cd/chi0_rules.py`, `src/gw/mpa/model.py`, `src/gw/w_isdf.py` | `response_imaginary_rule`, `damped_line_rule`, `matsubara_response_rule` |
| `src/gw/minimax_config.py` | `MinimaxConfig(target_error=1e-6, max_nodes=64, energy_reference='midgap')` for $\chi^0$ |

See [Kernels](kernels.md) for the time-domain convolutions that consume these rules.
