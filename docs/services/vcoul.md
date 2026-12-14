# vcoul — the bare and truncated Coulomb interaction

`services/vcoul/` owns `v(q+G)`: the three dimensional truncation kernels, the
single per-q table driver, q→0 cell averages (exact 2D slab Wigner–Seitz
polygon cubature, 3D bulk scrambled-Sobol + Baldereschi–Tosatti sphere,
macroscopic scalar resolvent completion), long-range W-densification channels,
and BerkeleyGW `vcoul` table parsing. It is standalone (NumPy + JAX, optional
SciPy, zero LORRAX imports) and speaks `CoulombGeometry`, explicit `kgrid`, and
`sys_dim`. Import top-level names only (`tools/lint/test_layering.py` fails
submodule imports).

Since Wave 19.5, `vcoul/__init__.py` uses **PEP 562 lazy `__getattr__` /
`__dir__`** (`_LAZY_EXPORTS`): `import vcoul` imports neither JAX nor SciPy
until an export requiring them is accessed.

Physics owner for q→0 heads:
[`theory/four-current-head-corrections.md`](../theory/four-current-head-corrections.md);
four-current wiring:
[`architecture/four_current_wiring.md`](../architecture/four_current_wiring.md).

## Reuse this for…

| task | exact symbol | module | execution / sharding | inputs → outputs |
|---|---|---|---|---|
| Build cell geometry once (folds `blat * bvec`) | `CoulombGeometry.from_wfn(wfn)` | `vcoul` | host frozen dataclass | `wfn` → `CoulombGeometry(bvec, cell_volume, bdot, fft_grid)` |
| Select 3D / 2D / 0D Coulomb kernel | `get_kernel(sys_dim)` | `vcoul` | host dispatch (`0\|2\|3\|None`) | `sys_dim` → `Box0D` / `Slab2D` / `Bulk3D` |
| Production `v(q+G)` table on per-q G spheres | `v_qG_table(kernel, q_frac, gvec_components, *, geometry, ...)` | `vcoul` | host NumPy f64 | `(n_q, 3)` + `(n_q, 3, ngkmax)` → `(n_q, ngkmax)` f64 Ry (`1/Ω` folded in) |
| Inspect head-slot selection without modifying `v` | `head_slot_table(...)` | `vcoul` | host NumPy | same args → `HeadSlotTable(sel, mask, v_bare, v_avg, mult, len2)` |
| 3D body mini-BZ head callable `f(K) = f(-K)` | `build_v_head_miniBZ_fn_3d(kgrid, bvec, cell_volume)` | `vcoul` | host NumPy (centrosymmetric draw) | `K (m, 3)` → `(m,)` f64 for `v_qG_table(..., v_head_fn=...)` |
| q→0 scalar & screened cell average (2D exact / 3D MC) | `kernel.q0_average(geometry, kgrid, *, S_cart=..., ...)` | `vcoul` | 2D exact host cubature; 3D jitted Voronoi + Sobol | `(geometry, kgrid, S_cart)` → `(vc0_mean, wcoul0)` c128 **bare units** (no `1/Ω`) |
| Multi-frequency 3D screened head (distributed `1/P`) | `Bulk3D.q0_average_screened(geometry, kgrid, *, S_carts, extra_chi_rows=None, ...)` | `vcoul` | shared across processes (`process_allgather`) | stack `[Z, 3, 3]` → `(vc0_mean, [wcoul0_z])` on one shared draw |
| Bare transverse (TT) q→0 head tensor | `kernel.q0_average_transverse_tensor(geometry, kgrid)` | `vcoul` | 2D exact receipt / 3D Sobol+sphere | `(geometry, kgrid)` → `(3, 3)` f64 bare units |
| Exact 2D slab Wigner–Seitz photon cubature receipt | `slab_minibz_photon_cubature` / `slab_minibz_graded_photon_cubature` | `vcoul` | host NumPy (16/24/32 Duffy–Gauss ladder) | `(Slab2D(), geometry, kgrid)` → `SlabMinibzPhotonReceipt` |
| Macroscopic scalar resolvent completion (`Wc`, `dWc_ds`, `M1/M3`) | `scalar_resolvent_head(kernel, geometry, kgrid, response)` | `vcoul` | 2D certified ladder / 3D streamed draws | `response={'Xi','dXi_ds','moments'}` → dict (`vc0`, `Wc`, `dWc_ds`, `M1`, `M3`, `quadrature`) |
| Long-range channels for W densification | `lr_channels(q_frac, *, bvec, sys_dim, n_z=0, head_fn=None)` | `vcoul` | host NumPy | `q_frac` → `LRChannels(gvec, v)` (bare units) |
| Bare Coulomb sphere predicate | `bare_coulomb_sphere_indices`, `bare_coulomb_sphere_mask`, `fft_box_miller` | `vcoul` | host NumPy | `|q+G|² <= cutoff` (Ry) |
| BerkeleyGW `vcoul` file parity | `read_bgw_vcoul`, `fill_v_grid_for_q`, `BGWVcoulTable` | `vcoul` | host NumPy | parses & scatters BGW `vcoul` dumps |

## Kernels

All `v_qG_table` / `v_qG` outputs are in Rydberg with BerkeleyGW's `1/Ω`
volume factor applied (`ζ v ζ†` needs no further factor). With Cartesian
$K = q + G$ in 1/bohr:

| `sys_dim` | kernel | $v(K)$ |
|---|---|---|
| `3` (default) | `Bulk3D` | $\dfrac{8\pi}{\Omega\,\lvert K\rvert^2}$ |
| `2` | `Slab2D` | $\dfrac{8\pi}{\Omega\,\lvert K\rvert^2}\left[1 - e^{-z_c \lvert K_\parallel\rvert}\cos(K_z z_c)\right]$, $z_c = \pi / b_{3z}$ (Ismail-Beigi) |
| `0` | `Box0D` | Wigner–Seitz cell-box FFT (`compute_vcoul_box`, BGW `trunc_cell_box.f90`) |

- `Bulk3D` and `Slab2D` zero $K = 0$ (head enters as a separate rank-1 term);
  `Box0D` has finite $v(G = 0)$ and refuses $q \neq 0$.
- `Slab2D` requires $b_1, b_2$ in Cartesian $xy$ and $b_3$ along $+z$; tilted
  or reversed slabs refuse.
- `get_kernel(sys_dim)` accepts `SysDim`, `0`, `2`, `3`, or `None` (`3`);
  anything else refuses.

## API

| name | contract |
|---|---|
| `CoulombGeometry(bvec, cell_volume, bdot=None, fft_grid=None)` | Frozen (`eq=False`). `bvec` rows are Cartesian reciprocal vectors (1/bohr, `blat` folded in); `bdot`/`fft_grid` are used only by `Box0D`. Build from loaders with `CoulombGeometry.from_wfn(wfn)`. |
| `v_qG_table(kernel, q_irr_frac, gvec_components, *, geometry, vcoul_cutoff_ry=None, v_head_fn=None, head_tie_rtol=1e-9)` | Production `v(q+G)` driver (`(n_q, 3, ngkmax)` → `(n_q, ngkmax)` f64). Order: bare kernel → head injection → cutoff mask (so out-of-cutoff heads are zeroed). Pad slots are untouched (`ζ̃ = 0` there). |
| `head_slot_table(...)`, `v_qG_single(kernel, geometry, qvec_wrapped, comps_qG)` | Same slot predicate without mutation (`HeadSlotTable`); single-q c128 `(nG,)` wrapper over `v_qG_table`. |
| `lr_channels(q_frac, *, bvec, sys_dim, n_z=0, head_fn=None)`, `lr_kernel`, `ws_shift`, `inscribed_radius` | Non-analytic long-range W-densification channels (bulk WS slot; slab WS slot with $G_z = n b_3$, $|n| \le n_z$) in **bare** units (no `1/Ω`), zero at $q+G = 0$. Physics: [SR/LR densification](../theory/w-srlr-densification.md). |
| `build_v_head_miniBZ_fn_3d`, `build_miniBZ_dq_cart` | Centrosymmetric (`{δq} = {-δq}`, `2·nmc`, pinned defaults `nmc=2**18, seed=42`) 3D body head callable for `v_head_fn`. |
| `minibz_frac_to_cart(U, bvec)`, `minibz_cell_affine(bvec, kgrid)` | Row-convention `U @ bvec` (never `U @ bvec.T`) and full-cell → mini-BZ affine map. |
| `minibz_voronoi_batches`, `sample_minibz_qpoints`, `minibz_average`, `minibz_inscribed_sphere_r2`, `minibz_moment_tensor`, `minibz_coulomb_moment`, `wrap_points_to_voronoi` | BGW `minibzaverage.f90` port, second-moment tensor `⟨v q_a q_b⟩`, slab Coulomb moment `Q_ab`, and the single jitted Voronoi fold (`bare` units, no `1/Ω`). |
| `slab_minibz_photon_cubature`, `slab_minibz_graded_photon_cubature`, `validate_slab_minibz_photon_receipt`, `SlabMinibzPhotonReceipt` | Exact slab Wigner–Seitz polygon cubature (Γ-to-edge Duffy triangulation, 7 geometric radial panels, fixed 16/24/32 Gauss–Legendre ladder, 32 edge points), shared by `Slab2D.q0_average`, `Slab2D.q0_average_transverse_tensor`, and bispinor Γ completions. |
| `iter_minibz_photon_samples`, `bulk_photon_D_raw`, `transverse_projector`, `apply_transverse_projector`, `COULOMB_GAUGE_TT_SIGN` | Streamed Sobol `(C, Tx, Ty, Tz)` Coulomb-gauge photon samples and transverse projector primitives. |
| `Bulk3D.q0_average`, `Bulk3D.q0_average_screened`, `Slab2D.q0_average`, `*.q0_average_transverse_tensor` | q→0 cell averages `(⟨v⟩, ⟨v/(1 - v qᵀSq)⟩)` in bare units and bare TT head, § [q→0 cell averages](#q0-cell-averages). |
| `scalar_resolvent_head(kernel, geometry, kgrid, response, *, analytic_sphere=False)` | Macroscopic scalar completion of microscopic `Xi`, exact `dXi_ds`, and high-frequency `M1`/`M3` (including the nonlinear $M_1^2$ completion term); certifies every action on the slab ladder, accelerates 3D mini-BZ chunks via a lazy-jitted GPU kernel on CUDA/ROCm (with NumPy CPU/x32 fallback), and refuses `analytic_sphere=True`. |
| `gauss_legendre_interval(order, left, right)` | Cached read-only f64 Gauss–Legendre rules on finite intervals. |
| `bare_coulomb_sphere_indices`, `bare_coulomb_sphere_mask`, `fft_box_miller` | `|q+G|² <= cutoff` predicate; sentinel padding stays on the LORRAX side (`common.coulomb_sphere`). |
| `compute_vcoul_box`, `read_bgw_vcoul`, `fill_v_grid_for_q`, `BGWVcoulTable` | 0D cell-box FFT and BGW `vcoul` parser (`find_q_index` has no shifted-q₀ fallback). |

## Head-slot rule

When `v_head_fn` is passed, at every non-Γ q (`min |q+G|² > 1e-12`) the head is
injected at **every** slot attaining

$$\min_G \lvert q+G\rvert^2 \quad\text{within relative window } \texttt{head\_tie\_rtol} = 10^{-9},$$

and every tied slot receives the **mean** of `v_head_fn` over the tied set
(each slot evaluated at its own Cartesian $K$).

- **Equivariance:** $q \mapsto -q$ pairs $K \mapsto -K$, preserving
  $\operatorname{argmin} |K|$ (unlike a Miller-`(0,0,0)` label rule). Injecting
  all tied slots preserves $V_q = \overline{V_{-q}}$ on self-paired even-grid q;
  taking the tied-set mean restores little-group symmetry broken by the
  parallelepiped mini-BZ.
- **Caller obligation:** `v_head_fn` must satisfy $f(K) = f(-K)$ (guaranteed by
  `build_miniBZ_dq_cart`). Passing a non-callable table raises `TypeError`
  naming `build_v_head_miniBZ_fn_3d`.

## q→0 cell averages {#q0-cell-averages}

**2D Slab (`Slab2D.q0_average`):** accepts **one** rule only:
`rule=Q0_RULE_EXACT = "wigner_seitz_polygon"` (the exact Wigner–Seitz polygon
Duffy–Gauss cubature from `slab_minibz_photon_cubature`). Any other `rule`
refuses (`GATE slab_q0_rule_unknown` — `Q0_RULE_SOBOL_DEBUG` is retired).

- `nsamples`, `method`, and `qmc_reps` are ignored (kept for API parity with
  `Bulk3D`). `analytic_sphere=True` refuses
  (`GATE slab_q0_analytic_sphere_unavailable`: 2D has a $|q|$ cusp, not a
  $1/q^2$ Baldereschi–Tosatti sphere). `static_kappa2` raises
  `NotImplementedError`.
- Both bare and screened averages on the final `24 → 32` ladder pair must pass
  `atol = 1e-12`, `rtol = 1e-8` (mixed error ratio `<= 1`), else
  `GATE slab_q0_polygon_not_converged` refuses. The certificate prints once per
  process and is handed to `certificate_fn` as `SlabQ0Certificate` (`Slab WS
  cert` in `gwjax.out`).
- `Slab2D.q0_average_transverse_tensor` and
  `minibz_coulomb_moment(..., is_2d=True)` consume the exact same finest
  polygon receipt with the same convergence gate.

**3D Bulk (`Bulk3D.q0_average`, `Bulk3D.q0_average_screened`):** uses
scrambled-Sobol Voronoi draws (`method='sobol'` refuses without `scipy.stats.qmc`;
`method='auto'` warns and falls back to uniform) plus optional
`analytic_sphere=True` (Baldereschi–Tosatti sphere + `ncell=3` Voronoi fold),
`static_kappa2` (Thomas–Fermi), and `extra_chi` / `extra_chi_rows` (metallic
finite-q intraband Lindhard response). `q0_average_screened` evaluates a stack
of `S_carts` `[Z, 3, 3]` on one draw distributed across all processes (`1/P`
work per rank, gathered once in process order).

## Backends and cost

Host NumPy plus lazy-jitted JAX helpers (`wrap_points_to_voronoi`,
`Bulk3D._screened_{rows,sums}`, and the 3D `scalar_resolvent_head` chunk
kernel, which packs symmetric $3\times 3$ tensors into 6 components with
power-of-2 $n_z$ padding on GPU and falls back to host NumPy on CPU or x32);
no `.so`, no mesh required. Optional SciPy
for Sobol draws. `v_qG_table` takes milliseconds at setup; 3D Sobol draws run
once per calculation (`nmc = 2**18`, doubled by centrosymmetrization) and are
off the GPU steady state.

## Antipatterns

- **Hand-rolling fractional→Cartesian draws with `U @ bvec.T`** (wrong shape on
  non-cubic cells; use `minibz_frac_to_cart` / `minibz_voronoi_batches`).
- **Hand-multiplying `wfn.blat * wfn.bvec`** at Coulomb sites (use
  `CoulombGeometry.from_wfn`).
- **Cubic-only mini-BZ tests** (blind to `bvec` transpose bugs; include
  hexagonal/triclinic cells) or testing a formula against itself.
- **Monte-Carlo q→0 averages where an exact rule exists** (`Slab2D` is exact
  polygon cubature with a mandatory refusal certificate).
