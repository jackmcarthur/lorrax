# minimax — numerical quadrature service

`services/minimax/` is an independently installable NumPy service. Consumers
write `import minimax` and use top-level names; importing a submodule from
LORRAX is a layering failure. Importing the package loads neither JAX nor
SciPy. Each constructor loads its numerical dependencies when called; SciPy
and mpmath come from the `solve` extra.

The namespace holds several distinct rule families, one per kernel, domain
and error currency. A rule valid for one target is not valid for another with
the same bandwidth, so callers select the constructor that matches their
kernel. Every rule is solved in the calling process and nothing is stored
across processes: a repeated request in one process is served by an
in-process `lru_cache`. A served rule carries `source='runtime-uncertified'`
and `certified=False`.

## Caller contract

| surface | contract | production consumer |
|---|---|---|
| `serve(*, family, target, range_value, error_bound, n_max, eps_q=None, omega_hat=None) -> Quadrature` | Solves a screening rule in process for families `noncrossing`, `noncrossing_imag` (needs `omega_hat`) and `crossing` (`eps_q`, target `hgl` or `fermi`). Every rule is computed at run time; any other selector keyword refuses. | `gw.minimax_screening` |
| `TARGETS`, `FAMILIES`, `CHARACTERS`, `family_for_character(...)` | Target and family vocabulary as data. | |
| `Quadrature`, `Provenance` | Nodes, weights, `max_error`, κ₀, and the source (always `runtime-uncertified`: solved in this process) with its hash and backend. | |
| `analytic_box_rule(box, eps, *, mass_cap=83, relative=None)` | Derived rule for `1/d` on a denominator box `[re_lo, re_hi] × [im_lo, im_hi]` in the executor convention `Σ w e^{itd}`, returned as a `UniformRule`. Crossing boxes: the bent contour (trapezoid line plus two imaginary-time Gauss image sets), a narrow side under 4η built as 4η; sign-definite boxes: the elliptic time-Ritz sector rule with the local extremal-length count. No node is optimized; the weights are one linear least-squares solve. A rung is accepted when the boundary certificate reads sup ≤ eps and term mass ≤ `mass_cap` in the box's currency; each family climbs a fixed ladder, and a rule that does not certify is returned uncertified for the planner to refuse. Runs under the BLAS pin, min(16, CPUs of the affinity mask) threads. Theory: [minimax quadrature §7](../theory/minimax-quadrature.md#sigma-box-rules). | `gw.sigma_box_plan` (the Σ box-rule builder) |
| `analytic_line_box_rule(box, eps)` | Fixed-height line rule in Σ's `Σ w e^{itd}` convention, checked to peak-relative error. Crossing boxes with one positive imaginary height only. | `gw.sigma_box_plan`, PPM real-pole crossing windows |
| `fit_damped_reciprocal(rectangles, *, target_error, ...)` | One positive rule `1/d ≈ Σ w e^{−d t}` for `1/(x − iγ)` over rectangles `(x_min, x_max, γ_min, γ_max)`, `x_min > 0`. | none (the Σ windows take `analytic_box_rule`) |
| `damped_line_rule`, `damped_rectangle_rule`, `damped_rectangle_gauss_rule`, `damped_rectangle_positive_rule` | MPA positive-time line and rectangle rules, § [Damped MPA rules](#damped-mpa-rules). | `damped_line_rule`: `gw.mpa.model`; rectangle rules: none (re-exported by `gw.mpa.evaluator`) |
| `augment_odd_laplace(times, x_min, x_max, omega, *, tolerance, max_extra=16)` | Odd GN-PPM channel on the even rule's times, § [Odd imaginary-axis channel](#odd-imaginary-axis-channel). | `gw.minimax_screening` |
| `response_group_rules`, `ResponseGroupTree`, `response_imaginary_rule`, `response_laplace_rule`, `response_bank_rule` | Tangential response rules, § [Response-bank rule sessions](#response-bank-rule-sessions). | `response_group_rules`, `ResponseGroupTree`: `gw.response_bank`; `response_imaginary_rule`: `gw.cd.chi0_rules`; `response_laplace_rule`: `gw.minimax_screening`; `response_bank_rule`: none |
| `matsubara_response_rule(beta_ry_inv, delta_max_ry, n_indices, *, rel_tol=1e-8)` | Finite-temperature KMS-paired imaginary-time rule, § [Matsubara rules](#finite-temperature-matsubara-rules). | `gw.w_isdf` |
| `positive_reciprocal`, `odd_reciprocal`, `damped_line_reciprocal` | Analytic constructions on three one-dimensional reciprocal domains, § [Analytic reciprocal constructors](#analytic-reciprocal-constructors). | none directly; `analytic_line_box_rule` wraps the line rule |

`gw.mpa.evaluator` re-exports the four damped builders for import
compatibility and keeps the scalar MPA kernel as a physics oracle, not a node
selector.

**`serve`.** `noncrossing` is solved by `noncrossing_levelled` and bounded by a
de la Vallée Poussin alternation certificate; `noncrossing_imag` and
`crossing` return the smallest rule whose measured grid error meets the
target. When `n_max` nodes do not reach `error_bound`, the `n_max` rule is
returned with its larger `Quadrature.max_error`; the caller checks it. Every
distinct request is announced once (`RuntimeWarning`) with node count,
max error, Σ|w|, κ₀ and provenance. Node positions can differ in the last
digits between hosts, because the solve goes through the local LAPACK, so
compare rules by node count and error, not bytes.

**Refusals** are `MinimaxRefusal` subclasses (`RuntimeError`):
`UnknownTarget` (F3: a family, target or selector outside the vocabulary,
including the retired `use_shipped`), `UncertifiedSolveRefused` (F5: a
declared family with no in-process solver, `complex_laplace` and
`damped_line`) and `SamplingUnsupported` (F6: `family_for_character` on the
strip cell, which no family serves).

## Damped MPA rules

The damped builders take physical frequencies and damping heights in one
energy unit and return positive times in the inverse unit.
`damped_line_rule(varpi, freq_max, *, rel_tol=DEFAULT_DAMPED_REL_TOL,
wavelengths_per_panel=DEFAULT_WAVELENGTHS_PER_PANEL, max_order=256)` is a
composite Gauss–Legendre quadrature of the causal positive-time integral. The
rectangle constructors keep their own geometric and error contracts; GW passes
scalar bounds and receives times and weights. Legendre interval nodes are
cached inside the service, so repeated panel widths do not repeat the
polynomial eigensolve.

## Odd imaginary-axis channel

`augment_odd_laplace` keeps the served even nodes in order and greedily adds
at most `max_extra = 16` nodes to fit ω/(x² + ω²) on `[x_min, x_max]` to the
requested absolute error, reusing precomputed candidate exponential columns
across weight-only Lawson fits. It returns
`(times, odd_weights, added_count, sampled_max_error)` and raises if the
sampled gate is missed. It is a sampled fit, not a continuum certificate.
`gw.minimax_screening` converts units and appends zero even weights on the
added nodes; `gw.w_isdf.compute_chi0_imag_ordered` consumes even and odd
weights on one node axis. The derivation is in the
[non-Hermitian GN-PPM memo](../theory/gn-ppm-nonhermitian.md).

## Response-bank rule sessions

Frequencies and transition intervals are in Ry, times in Ry⁻¹, and
derivatives are with respect to s = z². No rule sees band masks, occupations
or response arrays, and none certifies W or Σ accuracy.

* **`response_group_rules(lo_ry, hi_ry, z_ry, *, rel_tol=1e-8, previous=None,
  decay_rate=0)`** (the tangential bank). A stacked Hankel shift pencil
  proposes complex Laplace times shared by every forward (z) and reverse
  (−z̄) pole of a sample group; linear projection fits 1/(d − p) and
  1/(d − p)² on those nodes. Each node is one Green-pair evaluation A(t):
  forward rows use exp[−(d − reference)t], reverse rows use conj(A(t)). A
  group whose pencil fit fails takes a closed-form set when it fits the
  pencil's capacity (192 nodes; 384 for one sample): Gauss–Legendre times on
  the imaginary axis, t = i·s, s ∈ [0, horizon/η], n = ⌈W·horizon/4⌉ for the
  interval width W in units of the narrowest height η. From
  1/(x − z) = i∫₀^∞ e^{−i(x−z)s} ds its coefficient mass is O(1) wherever
  Re z lies, so a pole near the interval top, which the pencil's decaying
  nodes carry only with mass ~e^{Re t·Re z}, still builds. Otherwise the
  group is halved down to single samples; a group whose pencil is wider than
  both halves' (the narrowest height in one, the farthest line reach in the
  other) is halved without a try. Each rule
  has `members`, `t[RESPONSE_NODE_CAPACITY]` (384; one pencil holds
  `RESPONSE_RULE_CAPACITY = 192`), `value`/`derivative` of shape
  `[members, 2, 384]`, `count`, `sampled_error`, `coefficient_mass` and
  `reference_ry`; zero coefficients mark inactive slots. Errors are sampled,
  not proven. A positive `decay_rate` bounds occupation products by
  min(1, e^{decay_rate·d}) and restricts 0 ≤ Re t ≤ decay_rate. `previous`
  rules with matching members are tried first. The build runs every loaded
  OpenBLAS (numpy's and scipy's) at min(16, CPUs of the affinity mask) threads
  (the pin of `analytic_box_rule`): the pencil's QR,
  SVD and least squares pick different times at different thread counts, and
  the tangential W poles inherit them.
* The compact scalar charge bank can share a Gaussian time rule across a
  failed group. The first group accepted along the tree's low-frequency
  branch sets the maximum number of simultaneous frequencies for this
  alternative. Both orientations can share a real-time integral. A strictly
  decaying reverse branch can instead use imaginary time within the
  occupation envelope. A bound on the omitted tail and polynomial quadrature
  error covers the full transition interval for η times the value error and
  η³ times the slope error. If both branches fit the existing 384 time
  slots, the bank also prices the two halves. A cheaper split exposes distinct
  time scales. Each half containing several sites can then try its native fit
  and keep the shorter rule. A final Gaussian group longer than one pencil
  (192 times) also supplies candidate times for the shared fit below. Its
  Gaussian orders are recorded only if the original weights are used.
  When the original frequency budget constrains a wider gapped line and all
  sample rows fit, the bank first tries a single Gaussian packet for the
  full off-axis line. Two long Gauss–Laguerre times on the 45-degree contour
  supplement it for the imaginary samples. The combined rule must fit one
  192-node pencil and pass the same independent value, slope and
  coefficient-mass checks. Smaller allocations and rejected proposals use the
  ordinary packet planner. A held rule keeps its nodes if evaluation batches shrink.
  For a set of accepted pencil times, the automatic compact bank fits the
  values and slopes together on a common energy grid. Pivoted QR ranks the
  times by their largest contribution to any requested response. The reduced
  set must pass the original value, slope and coefficient-mass tests at all
  frequencies. A rejected reduction retains the original rule. A previously
  held set of times is tried before a new pencil is constructed.
* **`ResponseGroupTree(lo_ry, hi_ry, z_ry, *, rel_tol=1e-8, previous=None,
  decay_rate=0)`** (the same build, one node at a time). Nodes are tuples of
  sample indices; `children(node)` gives the two halves, `tried(node)` is False
  for a node halved without a try, `size(node)` is its pencil sample count,
  and `attempt(node)` is the node's whole-group construction: `[rule]` or None
  (halve it); one sample returns its rule or raises the refusal. An attempt
  is a pure function of its node on one machine class at the pinned thread
  count, so any process may evaluate it. `pending(attempts)` lists the tried
  nodes the serial walk still needs; `rules(attempts)` walks the tree with
  attempts evaluated elsewhere (computing any missing ones) and returns the
  bytes of `response_group_rules`, which is `ResponseGroupTree(...).rules()`.
  `gw.response_bank` evaluates the attempts across processes.
* **`response_laplace_rule(delta_lo_ry, delta_hi_ry, z_ry, *, rel_tol=1e-8,
  previous=None, domain_pad_ry=0, ordered=False, reference_ry=None)`** (remote
  noncrossing cells). Elliptic decay rates, a small Lyapunov solve and a
  symmetric time-moment eigensolve prescribe positive real nodes; linear
  projection fits exact even value/ds (and, with `ordered`, K/dsK) targets on
  them. Projections include e^{−reference·t}; the consumer supplies
  e^{−(δ − reference)t}. A continuum polynomial/exponential residual bound
  certifies the rounded returned arrays, and the degree grows until it passes.
  The norm is relative error. [Derivation and accuracy
  scope](../theory/response-laplace.md).
* **`response_bank_rule(z_ry, delta_max_ry, *, rel_tol=1e-8, previous=None,
  domain_pad_ry=0)`** (no production consumer). Positive real-time Hermite
  panels `(t, h)` returning h e^{izt} and h e^{izt}·it/(2z). The currency is
  peak-scaled absolute error (η|value|, η³|derivative|, η = min Im z), and
  the certificate covers the full signed transition interval, both branches,
  tail and panels.

For the two real-time rules, `domain_pad_ry` enlarges a newly built domain
(remote lower padding stops at positivity and cannot cross
δ_lo > max|Re z|). Reuse of `previous` requires current-domain containment,
an intact node digest and passing current-frequency bounds at the requested
tolerance (the bank rule also needs an unchanged tolerance); otherwise a new
rule is built, and corrupt integration arrays refuse. Results report
`reuse_status`, `reuse_reason`, `node_digest` and the certified domain.

## Finite-temperature Matsubara rules

`matsubara_response_rule(beta_ry_inv, delta_max_ry, n_indices, *,
rel_tol=1e-8)` returns nodes t ∈ (0, β/2] and complex weights W[k, l] for
bosonic ν_k = 2πk/β, applied as

$$\chi(i\nu_k) \approx \sum_l W_{kl}\, h(t_l) + \overline{W_{kl}}\, h(\beta - t_l)$$

to any imaginary-time correlation whose terms are
f_m(1 − f_n) e^{−(ε_n − ε_m)τ} (Fermi–Dirac, KMS-bounded by 1). KMS maps
negative transitions onto the mirrored node, so pairs of either sign are
covered. The certificate is the sup over y ∈ [0, δ_max] of the even target
y(1 − e^{−βy})/(y² + ν²) and odd target ν(1 − e^{−βy})/(y² + ν²) errors, each
relative to its own sup, on a dense grid refined near the largest samples; an
amplification above 0.1·rel_tol/ε_machine refuses. Nodes come from pivoted-QR
compression of a graded Gauss–Legendre pool with least-squares weights (the
Kaltak–Kresse finite-temperature problem, PRB 101, 205145 (2020), solved
without their nonlinear minimax optimization).

## Analytic reciprocal constructors

All three take a dimensionless **absolute** tolerance and return an object
with `times` and `evaluate(x)`.

| constructor | target | form | guarantee |
|---|---|---|---|
| `positive_reciprocal(R, tolerance)` | 1/x on 1 ≤ x ≤ R | Σ strengths·e^{−(x−1)t} (unshifted coefficients are strengths·e^{t}) | high-precision numerical extremum audit (mpmath), not an interval certificate |
| `odd_reciprocal(A, tolerance)` | 1/x on [−A, −1] ∪ [1, A] | Σ weights·sin(xt) | exact-arithmetic bound: reported core plus correction bounds |
| `damped_line_reciprocal(u_max, tolerance)` | 1/(u + i) on \|u\| ≤ u_max | Σ weights·e^{iut}, damping folded into the weights | composite Gauss–Legendre: tail e^{−T}, panel bound from the 2n-derivative remainder |

To approximate the physical 1/(x + i·height) to absolute error ε, construct
the line rule with `(span/height, height·ε)` and call
`rule.rescaled(height)`. `analytic_line_box_rule` removes e^{−height·t} from
the weights, because Σ's e^{itd} already carries that damping; it accepts only
a real interval crossing zero at one positive height. Sign-definite tails and
finite-height rectangles use `analytic_box_rule`.

## Verification

The monorepo layering test enforces the top-level public API. `import minimax` and a
`noncrossing` solve load neither JAX nor SciPy.
