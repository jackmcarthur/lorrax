# Finite-occupation $\chi_0$ on the response carrier

This page covers the distributed fractional-occupation $\chi_0$ kernels in
`gw.chi0_kernels` and `gw.w_isdf`: the tangential direct contour kernel
(`_get_chi_fractional_contour_kernel_face`) and the explicit band-pair scan
(`compute_chi0_direct_fractional`). Physics and weight factorization live in
[Metallic screening](../theory/metallic-mpa-screening.md); static
finite-occupation $\chi_0$ uses `compute_chi0_matsubara` at $\nu = 0$.

## Carrier and band-weight supports

| Array | Shape | Face layout | Axis layout |
|---|---|---|---|
| `psi_nmu` | `(N_k^in, N_b, n_s, N_μ)` | `P(None, 'x', None, 'y')` | `P(None, None, None, 'y')` |
| `psi_mun` (bispinor / non-square) | `(N_k^in, n_s, N_μ, N_b)` | `P(None, None, 'x', 'y')` | `P(None, None, 'x', None)` |
| Energies, occupations | `(N_k, N_b)` | replicated | replicated |

Face-carrier ownership (`1× psi_parent` on square non-bispinor meshes;
`(psi_mun, psi_nmu)` on bispinor/non-square) lives in
[memory model](memory-model.md#the-green-side-stages). When `wfns.green_parent`
carries raw symmetry parents ($N_k^{\text{in}} = N_k^{\text{par}}$), typed
unfold plans transport Green or $\psi$ tiles on each rank without forming a
band-replicated face.

`gw.efermi.band_in_occupation_window` selects bands with $|w| \ge 10^{-5}$
(`OCCUPATION_WEIGHT_FLOOR`; Methfessel–Paxton overshoot kept by magnitude;
partially occupied bands enter both branches). For the contour bank,
`gw._bank_quadrature.response_sample_weights` zeroes weights outside that
window, `gw._bank_quadrature.response_occupation_envelope` derives the
exponential log-slope envelope bounding $|f_n u_m|$, and
`gw._bank_quadrature.response_blocks` validates frozen/active block intervals
so quadrature rules and contracted bands always agree (while axis-layout
streams pass active ranges directly to active-range GEMMs).

## Direct tangential fractional contour kernel

Because $(f_a - f_b)/(\varepsilon_a - \varepsilon_b + z)$ does not factor in
frequency, the time representation $f_a - f_b = f_a(1 - f_b) - (1 - f_a)f_b$
separates into per-band Green's functions $G_u(t)$ and $G_f(\bar t)$ ($O(N^3)$
per complex node $t$ from `minimax.response_group_rules`):

- **`pair_mode = "direct"`** (tangential response bank) forms
  $A(t) = G_u(t)\odot G_f(\bar t)^*$ once per shared node and writes selected
  $q$ rows into the donated carry `[sample, q, μ_X, μ_Y]` or per-rank
  `StreamedBank`. Forward rows take $A(t)$ at $q$; reverse rows at $\bar t$ read
  $\overline{A(t)}$ at $-q$ from the same transform.
- **`pair_mode = "laplace_ordered"` / `"kms_static"`** build the photon bank's
  static contact for one selected $q$ row each map.
- **Raw-parent unfold & orientation:** under TRS, mathdx Mode 11
  (`ffi.fft.make_kconv_chi_unfold` / `make_kconv_chi_vertex` for 4-spinor
  vertices; XLA fallback on unsupported grids per [kconv router](kconv.md#router))
  computes $v = \sum_{ab}\overline{G'_u} G'_f$ directly from parent Greens
  (returning $\mathcal F_q[\chi^{\mathsf T}]$). When TRS is broken (`ordered=True`),
  conjugation moves to forward rows and $-q$ rows are gathered so the kernel
  returns $\mathcal F_q[\chi]$ matching $\Sigma$'s $G_{k-q} W_q$ orientation.
  Per-node cost: two Green GEMMs ($8 N_k^{\text{in}}(N_\mu n_s)^2 N_b / P$ FLOPs,
  $2\times$ with antiunitary partners) + Mode-11 unfold/spin-trace + one flat-$k$
  FFT of $A$.

## Ordered-pair scan (`compute_chi0_direct_fractional`)

For nonzero $z$ where a time rule needs excessive nodes,
`compute_chi0_direct_fractional` (`gw.w_isdf`, calling
`gw.chi0_kernels._get_chi_fractional_q_kernel_face`) evaluates the explicit
$O(N^4)$ Kubo sum
$\chi_{\mu\nu}(\mathbf q, z) = N_k^{-1/2}\sum_{\mathbf k, ab} \frac{f_a(\mathbf k) - f_b(\mathbf k-\mathbf q)}{\varepsilon_a(\mathbf k) - \varepsilon_b(\mathbf k-\mathbf q) + z}\,\rho_{ab}(r_\mu)\rho^*_{ab}(r_\nu)$
**$q$-vectorized over all `n_q` rows inside one `shard_map` call**, outputting
`(n_z, n_q, N_μ, N_μ)` at `P(None, None, 'x', 'y')` (`w_isdf` squeezes axis 0
to `(n_q, N_μ, N_μ)` only when `z.size == 1`). It restricts the scan to the
exact nonzero occupation support $|f| > 0$, $|1 - f| > 0$ (returning sharded
zeros when empty), tiling bands by `_FRACTIONAL_PAIR_TILE = 32` via nested
`lax.scan`s with clamped owner-masked `take` + `psum` (never full-face
`all_gather`). Each 32-band tile unfolds raw parents **once** across all `q`
rows (inner `lax.scan` over `kmq_rows`, masking the overlap square for unit
multiplicity; working set $O(32)$ bands; phantom pad bands zero-masked).

## Refusals

| Refusal / condition | Cause and fix |
|---|---|
| `GATE direct_fractional_needs_nonzero_z` | `z = 0` in pair scan; use `compute_chi0_matsubara` ($\nu = 0$) |
| `GATE direct_fractional_ordered_rows` | Ordered $k - q$ row is not a full-grid permutation |
| `GATE response_vertex` | Current vertices require ordered full-$k$ endpoints after unfold |
| Empty weight support / narrow carrier / bad nodes | Check occupation table, loaded band count, or `(n_z, n_t)` finite positive nodes |
