# minimax — numerical quadrature service

`services/minimax/` is an independently installable NumPy service for frequency
and imaginary-time quadrature rules. Import top-level `minimax` only (submodule
imports from LORRAX fail `tools/lint/test_layering.py`). Its PEP 562 lazy
`__init__.py` loads neither JAX nor SciPy on `import minimax`; numerical
constructors import SciPy/mpmath (from the `solve` extra) only when called.

Each rule family targets one specific kernel, domain, and error currency —
bandwidth matching does **not** transfer validity across targets. Every rule is
computed in-process at runtime (no cross-process store; repeated calls hit an
in-process `lru_cache`) with `source='runtime-uncertified'`, `certified=False`.

## Reuse this for…

| need | exact symbol | module | target kernel & domain | production consumer |
|---|---|---|---|---|
| Static / imag-probe / regularized crossing screening rules | `serve(*, family, target, range_value, error_bound, n_max, ...)` | `minimax` | `noncrossing`, `noncrossing_imag` (`omega_hat`), `crossing` (`eps_q`, `hgl`\|`fermi`) → `Quadrature` | `gw.minimax_screening` |
| Σ denominator-box time rules `1/d ≈ Σ w e^{itd}` | `analytic_box_rule(box, eps, *, mass_cap=83.0, relative=None)` | `minimax` | complex box `[re_lo, re_hi] × [im_lo, im_hi]` (`im_lo > 0`) → `UniformRule` | `gw.sigma_box_plan` |
| Fixed-height real-pole crossing line (`1/d`) | `analytic_line_box_rule(box, eps)`, `damped_line_reciprocal(u_max, tol)` | `minimax` | crossing line at single positive height `η` → `UniformRule` / reciprocal rule | `gw.sigma_box_plan`, PPM real-pole crossing |
| Tangential W shared response rules (serial or multi-rank) | `response_group_rules(...)`, `ResponseGroupTree(...)` | `minimax` | value `1/(d ± z)` & `d/d(z²)` on `[lo_ry, hi_ry]` (Ry), capacity 192/384 | `gw.response_bank` |
| Closed-form imaginary-time crossing response rule | `response_imaginary_rule(lo_ry, hi_ry, z_ry, *, rel_tol=1e-8, ...)` | `minimax` | poles inside `[lo_ry, hi_ry]` on `t = i·s` Gauss–Legendre nodes | `gw.cd.chi0_rules` |
| Remote noncrossing response rule (certified continuum bound) | `response_laplace_rule(delta_lo_ry, delta_hi_ry, z_ry, ...)` | `minimax` | `delta_lo > max\|Re z\|`, positive real times (even + optional `ordered`) | `gw.minimax_screening` |
| Finite-temperature bosonic Matsubara KMS rule | `matsubara_response_rule(beta_ry_inv, delta_max_ry, n_indices, *, rel_tol=1e-8)` | `minimax` | `τ ∈ (0, β/2]`, `ν_k = 2πk/β`, mirrored KMS weights | `gw.w_isdf` |
| Odd imaginary-axis GN-PPM channel | `augment_odd_laplace(times, x_min, x_max, omega, *, tolerance, max_extra=16)` | `minimax` | `ω/(x² + ω²)` keeping served even nodes + `<= 16` greedy nodes | `gw.minimax_screening` |
| Positive-time damped line & rectangle rules (standalone/archival) | `damped_line_rule`, `damped_rectangle_{gauss_,positive_,}rule` | `minimax` | causal positive-time composite Gauss–Legendre | standalone/archival service exports (no active LORRAX consumer) |

## Caller contract

| surface | contract | production consumer |
|---|---|---|
| `serve(*, family, target, range_value, error_bound, n_max, eps_q=None, omega_hat=None) -> Quadrature` | Solves in-process for `noncrossing` (levelled + de la Vallée Poussin alternation bound), `noncrossing_imag` (`omega_hat`), and `crossing` (`eps_q`, `hgl`\|`fermi`). Unknown keywords (incl. retired `use_shipped`) refuse (`UnknownTarget`). Announces each distinct request once (`RuntimeWarning`); if `n_max` misses `error_bound`, returns the `n_max` rule with its measured `max_error` for the caller to check. Compare rules across hosts by node count and error, not bytes (LAPACK rounding). | `gw.minimax_screening` |
| `TARGETS`, `FAMILIES`, `CHARACTERS`, `family_for_character(...)`, `noncrossing_kappa0(...)`, `RESPONSE_RULE_CAPACITY` (192), `RESPONSE_NODE_CAPACITY` (384), `RESPONSE_MAX_KAPPA` | Vocabulary, capacity constants, and amplification functional as data. | |
| `Quadrature`, `Provenance`, `UniformRule`, `boundary_samples`, `rule_sup_error`, `rule_roundoff_amplification` | Returned rule records and boundary/roundoff diagnostics. | |
| `analytic_box_rule(box, eps, *, mass_cap=83.0, relative=None)` (`crossing_nodes`, `sector_degree`) | Derived `1/d` rule on `[re_lo, re_hi] × [im_lo, im_hi]` in `Σ w e^{itd}` convention (`UniformRule`). Crossing boxes: bent contour + two imaginary-time Gauss image sets (narrow side `< 4η` built as `4η`); sign-definite boxes: elliptic time-Ritz sector rule. Weights come from one linear least-squares solve under pinned BLAS threads `min(16, affinity CPUs)`; rungs climb a fixed ladder until boundary `sup <= eps` and term mass `<= mass_cap`, else returns uncertified for the planner to refuse. Theory: [minimax quadrature §7](../theory/minimax-quadrature.md#sigma-box-rules). | `gw.sigma_box_plan` |
| `analytic_line_box_rule(box, eps)` | Fixed-height crossing-line rule in `Σ w e^{itd}` convention (peak-relative error); one positive imaginary height only. | `gw.sigma_box_plan`, PPM crossing |
| `damped_line_rule`, `damped_rectangle_rule`, `damped_rectangle_gauss_rule`, `damped_rectangle_positive_rule` | Positive-time line and rectangle rules (standalone/archival exports), § [Damped MPA rules](#damped-mpa-rules). | standalone/archival |
| `augment_odd_laplace(times, x_min, x_max, omega, *, tolerance, max_extra=16)` | Odd GN-PPM channel on even rule's times, § [Odd imaginary-axis channel](#odd-imaginary-axis-channel). | `gw.minimax_screening` |
| `response_group_rules`, `ResponseGroupTree`, `response_imaginary_rule`, `response_laplace_rule` | Tangential, CD, and remote-Laplace response rules, § [Response-bank rule sessions](#response-bank-rule-sessions). | `gw.response_bank`, `gw.cd.chi0_rules`, `gw.minimax_screening` |
| `matsubara_response_rule(beta_ry_inv, delta_max_ry, n_indices, *, rel_tol=1e-8)` | Finite-temperature KMS-paired imaginary-time rule, § [Finite-temperature Matsubara rules](#finite-temperature-matsubara-rules). | `gw.w_isdf` |
| `damped_line_reciprocal(bandwidth_over_broadening, tolerance)` | Analytic fixed-height crossing-line constructor, § [Analytic reciprocal constructors](#analytic-reciprocal-constructors). | wrapped by `analytic_line_box_rule` |

**Refusals** (`MinimaxRefusal(RuntimeError)` subclasses): `UnknownTarget` (F3:
unknown family/target/selector), `UncertifiedSolveRefused` (F5: declared family
without an in-process solver, `complex_laplace` / `damped_line`), and
`SamplingUnsupported` (F6: `family_for_character` on the strip cell).

## Damped MPA rules

Take physical frequencies and damping heights in one energy unit and return
positive times in the inverse unit.
`damped_line_rule(varpi, freq_max, *, rel_tol=DEFAULT_DAMPED_REL_TOL, wavelengths_per_panel=DEFAULT_WAVELENGTHS_PER_PANEL, max_order=256)`
is a composite Gauss–Legendre quadrature of the causal positive-time integral
with cached Legendre nodes. All four damped builders remain exported directly by
`minimax` as standalone/archival service constructors (no active LORRAX driver
consumes them).

## Odd imaginary-axis channel

`augment_odd_laplace` keeps the served even nodes in order and greedily appends
at most `max_extra = 16` nodes to fit `ω/(x² + ω²)` on `[x_min, x_max]` to the
requested absolute error using Lawson fits on precomputed exponential columns.
Returns `(times, odd_weights, added_count, sampled_max_error)` and raises on
gate miss (sampled fit, not a continuum certificate). Derivation:
[non-Hermitian GN-PPM](../theory/gn-ppm-nonhermitian.md).

## Response-bank rule sessions

Frequencies and transition intervals are in Ry, times in Ry⁻¹, and derivatives
with respect to $s = z^2$. Rules never see band masks, occupations, or response
arrays.

- **`response_group_rules(lo_ry, hi_ry, z_ry, *, rel_tol=1e-8, previous=None, decay_rate=0., pencil=None, panels=False, capacity=None, max_kappa=None)`:**
  a stacked Hankel shift pencil proposes shared complex Laplace times for
  forward (`z`) and reverse (`-z̄`) poles; linear projection fits `1/(d - p)`
  and `1/(d - p)²`. Each node is one Green-pair evaluation `A(t)` (reverse uses
  `conj(A(t))`). Failed groups fall back to closed-form imaginary-axis
  Gauss–Legendre times `t = i·s` when they fit capacity (`192` shared / `384`
  single-sample; or multi-panel when `panels=True`), else bisect down to single
  samples. Each rule dict carries `members`, `t[2·capacity]`, `value` &
  `derivative` `[members, 2, 2·capacity]`, `count`, `sampled_error`,
  `coefficient_mass`, and `reference_ry` (zero coefficients mark inactive
  slots; bounds are sampled, not proven). Positive `decay_rate` restricts
  `0 <= Re t <= decay_rate` for occupation envelopes. `previous` rules with
  matching members are tried first. `pencil` allows a device pencil source to
  accelerate rejections while accepted sets rebuild on `host_pencils`. Runs
  under pinned OpenBLAS threads `min(16, affinity CPUs)` for cross-rank node
  determinism.
- **`ResponseGroupTree(lo_ry, hi_ry, z_ry, *, ..., causal_packets=False, share_line=False)`:**
  exposes the halving tree node-by-node (`children`, `tried`, `size`,
  `pencil_shapes`, `attempt`, `pending`, `rules`) so `gw.response_bank` can
  evaluate pure `attempt(node)` calls across ranks and assemble the exact bytes
  of `response_group_rules`. With `causal_packets=True` (and optional
  `share_line=True` for gapped off-axis lines), the compact scalar charge bank
  can also propose shared Gaussian/causal packets (plus two 45° Gauss–Laguerre
  imaginary-axis nodes for full off-axis lines) and pivoted-QR compress accepted
  node sets subject to identical value, slope, and coefficient-mass checks.
- **`response_imaginary_rule(lo_ry, hi_ry, z_ry, *, rel_tol=1e-8, node_capacity=RESPONSE_NODE_CAPACITY, max_kappa=RESPONSE_MAX_KAPPA)`:**
  closed-form imaginary-axis Gauss–Legendre rule for all poles of `z_ry` on
  `[lo_ry, hi_ry]`, or `None` if it exceeds `node_capacity` or fails acceptance.
- **`response_laplace_rule(delta_lo_ry, delta_hi_ry, z_ry, *, rel_tol=1e-8, previous=None, domain_pad_ry=0.0, ordered=False, reference_ry=None)`:**
  elliptic decay rates + Lyapunov/time-moment Ritz solve on positive real nodes
  for remote noncrossing cells (`delta_lo > max|Re z|`), certified by a
  continuum polynomial/exponential residual bound on the rounded arrays
  (grows up to 64 nodes; [derivation](../theory/response-laplace.md)).
  `previous` reuse requires domain containment, intact `node_digest`, and
  passing frequency bounds; reports `reuse_status`, `reuse_reason`,
  `node_digest`, and certified domain.

## Finite-temperature Matsubara rules

`matsubara_response_rule(beta_ry_inv, delta_max_ry, n_indices, *, rel_tol=1e-8)`
returns nodes $t_l \in (0, \beta/2]$ and complex weights $W_{kl}$ for bosonic
$\nu_k = 2\pi k/\beta$:

$$\chi(i\nu_k) \approx \sum_l W_{kl}\, h(t_l) + \overline{W_{kl}}\, h(\beta - t_l)$$

for Fermi–Dirac KMS-bounded correlations (mirroring negative transitions onto
$\beta - t_l$). Built by pivoted-QR compression of a graded Gauss–Legendre pool
with batched QR least-squares weights; certified on a dense refined $y \in [0,
\Delta_{\max}]$ grid for both even and odd targets; refuses if roundoff
amplification exceeds `0.1 * rel_tol / eps_machine` or node count exceeds 256.

## Analytic reciprocal constructors

| constructor | target | form | guarantee |
|---|---|---|---|
| `damped_line_reciprocal(u_max, tolerance)` | `1/(u + i)` on `\|u\| <= u_max` | `Σ weights·e^{iut}` (damping in weights) | composite Gauss–Legendre: tail `e^{-T}` + `2n`-derivative remainder |

For `1/(x + i·height)` to absolute error `ε`, call
`damped_line_reciprocal(span/height, height*ε).rescaled(height)`.
`analytic_line_box_rule` strips `e^{-height·t}` because Σ's `e^{itd}` already
carries that damping.

## Verification

`tools/lint/test_layering.py` enforces top-level imports only. `import minimax`
and `noncrossing` solves load neither JAX nor SciPy.
