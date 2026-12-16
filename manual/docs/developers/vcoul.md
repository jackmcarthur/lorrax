# vcoul

`import vcoul` Bare and truncated Coulomb interaction $v(\bq+\bG)$, $\bq\to0$ mini-Brillouin-zone cell averages, scalar-resolvent heads, and long-range plane-wave channels.
{: .page-summary }

`vcoul` computes $v(\bq+\bG)$ in Ry (with $1/\Omega$ applied) for 3-D bulk, 2-D slab (Ismail-Beigi), and 0-D isolated box geometries ([ISDF §3.1](../theory/isdf.md#isdf-vq)), together with mini-BZ $\bq\to0$ averages ([q → 0 head](../theory/q0-head.md#minibz)) and long-range channel tables for splitting $W$ ([Short- and long-range W](../theory/w-range-splitting.md#channels)).
{: .lead }

<div class="glance" markdown>

Import
:   `import vcoul` (top-level names only)

Depends on
:   NumPy, JAX; SciPy optional (scrambled-Sobol QMC). No dependency on LORRAX drivers.

Devices
:   Host NumPy (`wrap_points_to_voronoi` is one jitted JAX helper). Mesh-free.

Used by
:   `gw.v_q_g_flat`, `gw.v_q_bispinor`, `gw.head_correction`, `gw.w_isdf`, `gw.lr_channels`, `bse.vq_interp`, `bse.bse_densify` ([below](#used-by))

</div>

## Conventions {: #conventions }

| Quantity | Convention |
|---|---|
| `bvec`, $\mathbf{K} = \bq + \bG$ | `bvec (3, 3)` float64 **rows** are $\mathbf b_1,\mathbf b_2,\mathbf b_3$ in $\text{bohr}^{-1}$ with `blat` folded in; Cartesian $\mathbf{K} = n \mathbin{@} \texttt{bvec}$ (never `bvec.T`) |
| `q_irr_frac`, `gvec_components` | `(n_q, 3)` fractional $\bq$; `(n_q, 3, ngkmax)` int Miller indices ([`tmp/zeta.h5`](../drivers/gw/files.md#zeta)) |
| Cutoffs (`vcoul_cutoff_ry`) | Ry: keep $\lvert\bq+\bG\rvert^2 \le$ cutoff ($\text{bohr}^{-2}$) |
| Point kernels (`v_qG_table`, `v_qG`) | Ry with $1/\Omega$: $8\pi/(\lvert\mathbf{K}\rvert^2 \Omega)$; returns `0.0` at $\mathbf{K} = 0$ (bulk, slab) |
| Cell averages & LR channels | **bare** $\text{Ry}\cdot\text{bohr}^3$ (no $1/\Omega$); exceptions with $1/\Omega$ applied: `Box0D.q0_average`, `build_v_head_miniBZ_fn_3d` |

## Geometry and dispatch {: #dispatch }

### CoulombGeometry {: #geometry }

```python
CoulombGeometry(bvec, cell_volume, bdot=None, fft_grid=None)    # frozen, eq=False
CoulombGeometry.from_wfn(wfn) -> CoulombGeometry
```

Accepts `bvec` `(3, 3)` in $\text{bohr}^{-1}$, `cell_volume` ($\text{bohr}^3$; `.fact == 1 / cell_volume`), plus optional `bdot` (BGW $2\pi/a$ metric) and `fft_grid` (`Box0D` only). `from_wfn` duck-types any object with `blat`, `bvec`, `cell_volume` (including `WfnLoader` and `ZetaLoader`).

### `get_kernel` and kernel classes {: #kernels }

`get_kernel(sys_dim) -> Bulk3D | Slab2D | Box0D` accepts `SysDim` (`BULK_3D = 3`, `SLAB_2D = 2`, `BOX_0D = 0`), plain `0|2|3`, or `None` (`3`), raising `ValueError` otherwise. Each implements `CoulombKernel` (`v_qG`, `q0_average`):

| Kernel | $v(\mathbf{K})\,\Omega$ ($\text{Ry}\cdot\text{bohr}^3$) | Requirements |
|---|---|---|
| `Bulk3D` | $8\pi / \lvert\mathbf{K}\rvert^2$ | none |
| `Slab2D` | $(8\pi/\lvert\mathbf{K}\rvert^2)[1 - e^{-z_c\lvert\mathbf{K}_\parallel\rvert}\cos(K_z z_c)]$, $z_c = \pi/b_{3z}$ | $\mathbf b_1, \mathbf b_2$ in $xy$, $\mathbf b_3$ along $+z$ (`Slab2D.truncation_half_height(geometry)` gives $z_c$) |
| `Box0D` | Wigner–Seitz cell-box FFT (BGW `trunc_cell_box.f90`) | $\Gamma$ only ($\bq \ne 0$ raises `NotImplementedError`); needs `bdot` and `fft_grid` |

`kernel.v_qG(geometry, qvec_wrapped, comps_qG)` (or `v_qG_single(kernel, geometry, qvec_wrapped, comps_qG)`) evaluates one $\bq$ (`complex128 (nG,)` in Ry) via `v_qG_table`.

## The $v(\bq+\bG)$ table {: #table }

### `v_qG_table` {: #v-qg-table }

```python
v_qG_table(kernel, q_irr_frac, gvec_components, *, geometry,
           vcoul_cutoff_ry=None, v_head_fn=None, head_tie_rtol=1e-9) -> np.ndarray
```

Returns host `float64 (n_q, ngkmax)` in Ry in fixed order: bare kernel → head injection → cutoff mask (so a head slot above `vcoul_cutoff_ry` is zeroed). Pad slots are untouched ($\zeta$ is zero there). `v_head_fn(K_cart)` maps `(m, 3)` Cartesian $\mathbf{K}$ to `(m,)` float64 in Ry (with $1/\Omega$).

### Head slots {: #head-slots }

At every $\bq \ne \Gamma$ ($\min\lvert\bq+\bG\rvert^2 \ge 10^{-12}$), `v_head_fn` writes the **mean** over **all** slots tied for $\min_\bG \lvert\bq+\bG\rvert^2$ within `head_tie_rtol`. Using the norm argmin and averaging tied slots preserves $+\bq \leftrightarrow -\bq$ pairing and $\mathbf{K} \to R\mathbf{K}$ covariance on even grids; `v_head_fn` must be even ($f(\mathbf{K}) = f(-\mathbf{K})$).

`head_slot_table(kernel, q_irr_frac, gvec_components, *, geometry, vcoul_cutoff_ry=None, v_head_fn=None, head_tie_rtol=1e-9, k_max=None) -> HeadSlotTable` returns `sel (n_q, k_max)`, `mask`, `v_bare`, `v_avg`, `mult`, `len2` without mutating a table.

## $\bq \to 0$ cell averages {: #q0 }

### `q0_average` and `q0_average_screened` {: #q0-average }

```python
Bulk3D().q0_average(geometry, kgrid, *, S_cart=None, epshead=None, static_kappa2=None,
                    nsamples=2**18, method="sobol", qmc_reps=10,
                    analytic_sphere=False, extra_chi=None) -> (vc0_mean, wcoul0)
Slab2D().q0_average(geometry, kgrid, *, S_cart=None, epshead=None, static_kappa2=None,
                    rule=Q0_RULE_EXACT, nsamples=2**18, method="sobol", qmc_reps=10,
                    analytic_sphere=False, certificate_fn=None) -> (vc0_mean, wcoul0)
Box0D().q0_average(geometry, kgrid=None, ...) -> (vc0, vc0)
```

Returns `complex128` JAX scalars $\langle v(\bq)\rangle_{\rm mBZ}$ and $\langle v(\bq)/(1 - v(\bq)\,\bq^{\mathsf T} S \bq)\rangle_{\rm mBZ}$ (bare units for bulk/slab; $1/\Omega$ included for `Box0D`). Supply one screening source: `S_cart (3, 3)` (plus optional `extra_chi(q)` on bulk), `static_kappa2` (3-D Thomas–Fermi $\kappa^2$ in $\text{bohr}^{-2}$; bulk only), or legacy isotropic `epshead`.

- **Bulk:** scrambled-Sobol points folded into the $\Gamma$ Voronoi cell (`nsamples` $\times$ `qmc_reps`; `method="sobol"` raises `RuntimeError` without SciPy; `method="auto"` falls back to uniform draw with a warning; `analytic_sphere=True` uses a Baldereschi–Tosatti sphere and 3-shell fold). `Bulk3D.q0_average_screened(geometry, kgrid, *, S_carts, extra_chi_rows=None, nsamples=2**18, method="sobol", qmc_reps=10, analytic_sphere=False)` evaluates a stack of `S_cart` tensors on one shared draw.
- **Slab:** exact mini-lattice Wigner–Seitz polygon cubature (`rule = Q0_RULE_EXACT = "wigner_seitz_polygon"`; 7-panel graded Duffy–Gauss ladder of orders 16/24/32; `nsamples`/`method`/`qmc_reps` ignored). Raises `ValueError` on `static_kappa2` (`GATE slab_q0_metallic_unsupported`), unknown `rule` (`GATE slab_q0_rule_unknown`), `analytic_sphere=True` (`GATE slab_q0_analytic_sphere_unavailable`), or 24→32 non-convergence (`atol=1e-12, rtol=1e-8`, `GATE slab_q0_polygon_not_converged`). `certificate_fn` receives `SlabQ0Certificate(orders, physical_counts, polygon_edges, final_error_ratio)` (also emitted once at `DEBUG` log level). `Slab2D.q0_average_screened(geometry, kgrid, *, S_carts, extra_chi_rows=None, rule=Q0_RULE_EXACT, nsamples=2**18, method="sobol", qmc_reps=10, analytic_sphere=False, certificate_fn=None)` vectorizes over `S_carts` on one cached receipt.
- **Transverse & resolvent heads:** `Bulk3D.q0_average_transverse_tensor(geometry, kgrid, *, nsamples=2**18, method="sobol", qmc_reps=10, analytic_sphere=False)` and `Slab2D.q0_average_transverse_tensor(geometry, kgrid, *, analytic_sphere=False)` return the bare Coulomb-gauge transverse head. `scalar_resolvent_head(kernel, geometry, kgrid, response, *, analytic_sphere=False)` completes and averages a microscopic scalar-head resolvent given `response = {"Xi", "dXi_ds", "moments": {"M1", "M3"}}` (`(nz, 3, 3)` and `(3, 3)`), returning `vc0`, `Wc`, `dWc_ds`, `M1`, `M3`, and quadrature receipt (raises `GATE scalar_resolvent_head_sphere` if `analytic_sphere=True`).

### 3D body head {: #body-head }

```python
build_miniBZ_dq_cart(kgrid, bvec, *, nmc=2**18, seed=42) -> np.ndarray   # (2*nmc, 3)
build_v_head_miniBZ_fn_3d(kgrid, bvec, cell_volume, *, nmc=2**18, seed=42) -> head_fn
```

`build_miniBZ_dq_cart` pairs `nmc` mini-BZ draws with their negations so $\{\delta\bq\} = \{-\delta\bq\}$ exactly, guaranteeing even `v_head_fn`. `head_fn(K_cart)` returns $\langle 8\pi/\lvert\mathbf{K}+\delta\bq\rvert^2\rangle_{\rm mBZ}/\Omega$ in Ry (pinned defaults `nmc=2**18, seed=42`).

### Mini-BZ sampling primitives {: #minibz }

| Function | Signature / return |
|---|---|
| `minibz_frac_to_cart(U, bvec)`, `minibz_cell_affine(bvec, kgrid)` | `U @ bvec` (NumPy/JAX); full-cell to mini-BZ affine map |
| `wrap_points_to_voronoi(randcart, bvec, nmax=1)` | jitted Voronoi fold (`nmax=3` matches BGW `ncell`) |
| `minibz_voronoi_batches(bvec, kgrid, *, nsamples=2**18, method="sobol", qmc_reps=10, nmax=1, is_2d=False, seed_offset=0)` | list of `(N, 3)` Cartesian $\delta\bq$ replicate batches (`sample_minibz_qpoints` accepts `CoulombGeometry` and `stream_reps=True`) |
| `minibz_inscribed_sphere_r2(bvec, kgrid, *, is_2d=False)` | squared inscribed radius ($\text{bohr}^{-2}$) |
| `minibz_average(shift_cart, dq_batches, *, kind, celvol, n_kpts, q0sph2, alpha=None, zc=None, analytic_sphere=False, adaptive=True, n_coarse=250000)` | BGW `minibzaverage.f90` cell average $\langle v(\text{shift}+\delta\bq)\rangle$ in bare units (`kind`: `"bulk_3d"`, `"bulk_3d_lr"`, `"slab"`, or `"slab_lr"`) |
| `minibz_moment_tensor(shift_cart, dq_batches, *, kind, celvol, n_kpts, q0sph2, alpha=None, zc=None, analytic_sphere=False, adaptive=True, n_coarse=250000)` | `(3, 3)` tensor $\langle v(\bq) q_a q_b \rangle$ in bare units |
| `minibz_coulomb_moment(bvec, kgrid, *, is_2d=False, ndirections=8192)` | `(3, 3)` Coulomb-weighted second moment $Q_{ab}$ ($\text{bohr}^{-2}$) |
| `_minibz_kernel_bare(shift_cart, dq_cart, *, kind, alpha=None, zc=None)` | `(v, len2)` raw bare kernel on a batch |

### Photon and transverse heads {: #photon }

In basis $(C, T_x, T_y, T_z)$: $D_{CC} = v(\bq)$, $D_{TT} = \texttt{COULOMB\_GAUGE\_TT\_SIGN}\cdot v(\bq)(I-\hat{\bq}\hat{\bq})$ (`COULOMB_GAUGE_TT_SIGN = -1.0`), $D_{CT} = 0$ (bare units):

| Name | Role |
|---|---|
| `transverse_projector(K_cart, len2, *, eps_K2=1e-30)`, `apply_transverse_projector(K_cart, vector_cart, len2, *, eps_K2=1e-30, component_axis=-1)`, `bulk_photon_D_raw(q_cart)` | $I-\hat{\mathbf{K}}\hat{\mathbf{K}}$ (identity at $\mathbf{K}=0$), vector projection without materializing the tensor, and `(N, 4, 4)` raw bulk $D$ |
| `iter_minibz_photon_samples(kernel, geometry, kgrid, *, nsamples, method, qmc_reps, analytic_sphere, chunk_size=2**15)` | yields fixed-shape `(rep, start, stop, q_cart, D_raw, valid_count, mc_weight, analytic_D_raw)` host chunks |
| `slab_minibz_photon_cubature(kernel, geometry, kgrid)` (`slab_minibz_graded_photon_cubature` alias) | returns the canonical 7-panel graded Duffy–Gauss `SlabMinibzPhotonReceipt` (verified by `validate_slab_minibz_photon_receipt`) |

## Long-range channels {: #lr }

```python
lr_channels(q_frac, *, bvec, sys_dim, n_z=0, head_fn=None) -> LRChannels(gvec, v)
lr_kernel(q_frac, gvec, *, bvec, sys_dim) -> np.ndarray       # (n_q, n_L)
ws_shift(q_frac, bvec, sys_dim) -> np.ndarray                 # (n, 3) int64
inscribed_radius(bvec, sys_dim) -> float                      # bohr^-1
```

Selects plane waves whose $v(\bq+\bG)$ is non-analytic as $\bq\to0$: Wigner–Seitz shift $\bG_{\rm ws}(\bq)$ in bulk, plus $G_z = n b_3$ ($\lvert n\rvert \le n_z$) in slabs (`sys_dim` must be 2 or 3). `LRChannels` holds `gvec (n_q, n_L, 3)` int32 and bare-unit `v (n_q, n_L)` float64 (zero at $\bq+\bG = 0$; optional bare-unit `head_fn` replaces $G_z = 0$ where $\bq+\bG \ne 0$).

## Sphere predicate, cell box, and quadrature {: #sphere }

- `fft_box_miller(fft_grid)` returns `(G_frac, G_int)` (`(n_rtot, 3)` float64/int32) in `fftfreq` C order.
- `bare_coulomb_sphere_mask(fft_grid, bvec, q_irr_frac, vcoul_cutoff_ry)` and `bare_coulomb_sphere_indices(fft_grid, bvec, q_irr_frac, vcoul_cutoff_ry)` select $\lvert\bq+\bG\rvert^2 \le$ cutoff (padding to the WFN sentinel layout is handled by `common.coulomb_sphere`).
- `compute_vcoul_box(bdot, fft_grid, gvecs)` returns bare 0-D cell-box $v(\bG)$ at $\bq = 0$; `gauss_legendre_interval(order, left, right)` returns read-only `(nodes, weights)` (`GAUSS_LEGENDRE_INTERVAL_PROVENANCE`).

## BerkeleyGW parity {: #bgw }

```python
read_bgw_vcoul(path) -> BGWVcoulTable
fill_v_grid_for_q(table, q_frac, fft_grid, cell_volume, tol=1e-4, sym_mats_k=None) -> np.ndarray
```

`read_bgw_vcoul` reads the first block per $\bq$ from a BerkeleyGW `vcoul` dump (`q_fracs`, `G_miller_per_q`, `vcoul_per_q`, `find_q_index(q_frac, tol=1e-4, sym_mats_k=None)`). `fill_v_grid_for_q` scatters one $\bq$ onto `(nx, ny, nz)` in LORRAX Ry units ($/\Omega$, $\bG = 0$ zeroed) for `use_bgw_vcoul = true`.

## Invariants and gotchas {: #gotchas }

- **Check the $1/\Omega$ convention before combining terms.** `v_qG_table`, `Box0D.q0_average`, and `build_v_head_miniBZ_fn_3d` include $1/\Omega$; bulk/slab `q0_average`, `minibz_*`, `scalar_resolvent_head`, and `lr_channels` return bare $\text{Ry}\cdot\text{bohr}^3$.
- **Row convention on `bvec`.** Use `minibz_frac_to_cart` (`U @ bvec`) and test on non-cubic cells; `U @ bvec.T` preserves volume but distorts hexagonal/triclinic cells.
- **Point kernels return `0.0` at $\mathbf{K} = 0$ (bulk and slab).** Supply the $\Gamma$ head separately through `q0_average` or `scalar_resolvent_head`.
- **Even `v_head_fn` is required for $V_{-\bq} = \overline{V_\bq}$.** Use `build_miniBZ_dq_cart` so draws are inversion-paired.

## Where LORRAX uses it {: #used-by }

| File | Purpose |
|---|---|
| `src/gw/compute_vcoul.py`, `src/gw/v_q_g_flat.py`, `src/gw/v_q_bispinor.py` | `v_qG_table`, `head_slot_table`, JAX-vectorized body head over `build_miniBZ_dq_cart`, BGW `vcoul` reader |
| `src/gw/vcoul.py`, `src/gw/coulomb/`, `src/gw/{head_correction,qsgw_head}.py` | `q0_average`, `q0_average_screened`, `scalar_resolvent_head` |
| `src/gw/w_isdf.py`, `src/gw/photon_direct_head.py` | `slab_minibz_photon_cubature`, `iter_minibz_photon_samples` |
| `src/gw/lr_channels.py`, `src/bse/{bse_densify,bsemat_export,vq_interp}.py` | `lr_channels`, `minibz_voronoi_batches`, `_minibz_kernel_bare` |
| `src/common/coulomb_sphere.py`, `src/gw/{gw_init,isdf_fitting}.py` | `CoulombGeometry`, bare-Coulomb G sphere |
