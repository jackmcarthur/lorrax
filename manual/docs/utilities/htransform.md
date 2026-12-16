# H-transform utility

`lorrax bands` (`bandstructure.htransform`) Interpolates band energies and wavefunctions to arbitrary $\bk$-points using the H-transform method of Wu *et al.* (2025).
{: .page-summary }

<div class="workflow-map" data-driver="htransform" data-page="files"></div>

The H-transform is the Hamiltonian transformation method of Wu *et al.* ([1](#refs)), which interpolates both eigenvalues and eigenvectors from a coarse $\bk$-grid to a Brillouin-zone path or a uniform BSE fine grid—see [Band structures](htransform-bands.md) and [Fine grids](htransform-fine-grid.md).
{: .lead }

LORRAX uses the H-transform instead of BerkeleyGW's `inteqp.x` or Wannier90 because it propagates eigenvectors directly—carrying rotated self-consistent QSGW orbitals onto the fine grid rather than leaving DFT wavefunctions fixed—builds both high-symmetry paths and fine BSE grids from the coarse `WFN.h5` alone without extra DFT runs, and matches Wannier interpolation on entangled bands with no initial projections, spread minimization, or disentanglement windows.

!!! warning "Band window starts at band 1"
    Whereas Wannier interpolation can isolate a few valence and conduction bands, the H-transform normally needs the entire occupied manifold starting at band 1 (`nval` $= n_{\mathrm{occ}}$) so that the occupied-subspace projector varies smoothly in $\bk$. Deep semicore bands may be omitted only across a verified, multiplet-clean global gap of at least $3.0\text{ eV}$. Standalone runs add 4 guard bands above the returned window by default ([`--guard-bands`](#-guard-bands)); BSE fine-grid runs add none automatically, so leave at least 4 extra conduction bands in the coarse fit.

<div class="glance" markdown>

Invoke
:   `lorrax bands` (auto-discovers `-i lorrax.in`; aliases `lorrax htransform`, `lorrax-htransform`, `python -m bandstructure.htransform -i lorrax.in`)

Reads
:   `lorrax.in` (TOML; `lorrax.toml` or INI also accepted), `WFN.h5` (or `WFN_qp.h5`), `interp_points.dat` (legacy `centroids_frac_*.txt`); optionally `sigma_mnk.h5` (`/qp_rotations`), `eqp1.dat`, `dipole_qsgw.h5` / `onebody.h5` (`/dipole`), `interp_basis_<N>.h5`

Writes
:   `bandstructure.dat`, `htransform.out`, `interp_basis_<N>.h5` (plus `<stem>_fine.h5` or operator files when requested)

Energies
:   WFN eigenvalues · `eqp_corrections = "auto"` (`sigma_mnk.h5` `/qp_rotations` for QSGW, or `eqp1.dat` for diagonal QP)

</div>

| | H-transform | Wannier interpolation |
|---|---|---|
| Band window | Band 1 (or above a $\ge 3\text{ eV}$ semicore gap) plus guard bands | Arbitrary band subset |
| Basis | $\bk$-independent orthonormal real-space nodal basis | Maximally localized Wannier functions |
| Optimization | None | Spread minimization and disentanglement |
| Interpolated object | Smoothly rescaled Hamiltonian $f(H)$ | Hamiltonian in the Wannier basis |
| Main controls | Guard bands, shoulder band `--a-band` | Projections, energy windows, iteration counts |

## How it works {: #how }

Truncating $H_\bk$ at an upper band cutoff kinks the subspace projector wherever that top band crosses higher states, making its real-space Fourier series slow to decay. The H-transform removes that kink in four stages.

<figure class="flowchart" markdown>
[![H-transform band interpolation](../assets/figures/h1.png)](../assets/figures/h1.png)
<figcaption><strong>Fig. H1.</strong> Four-step H-transform method of Wu <i>et al.</i> (2025): build a <b>k</b>-independent compressed basis (1), smoothly rescale the spectrum with <i>f</i> (2), Fourier-interpolate real-space hoppings of <i>f</i>(<i>H</i>) to <b>k</b><sub>fi</sub> (3), and recover <i>E</i><sub><i>n</i><b>k</b><sub>fi</sub></sub> and ψ<sub><i>n</i><b>k</b><sub>fi</sub></sub>(<b>r</b><sub>μ</sub>) by eigensolve and Newton inversion (4). In LORRAX, step 1 builds an orbit-closed real-space nodal basis with NNLS quadrature weights and Löwdin orthonormalization rather than pivoted QR.</figcaption>
</figure>

<div class="stages" markdown>

1. **Orthonormal real-space basis**
   Standalone runs default to `k_storage = "ibz"` (storing the basis on irreducible $\bk$-points rather than replicating the full zone) and `decouple_galerkin_nodes = "auto"`: LORRAX reuses the ISDF interpolation points (FFT-grid or off-grid refined) when they cover the fitted window compactly, and automatically switches to an orbit-closed density-weighted k-means node set built on the FFT-grid window density $\rho_w$ when the point count is too small for the window (`nspinor * N_μ < N_fit`) or greatly exceeds the window node budget. It fits orbit-tied non-negative least-squares quadrature weights $W$ and applies per-$\bk$ Löwdin orthonormalization $C_\bk = W^{1/2}\Phi_\bk G_\bk^{-1/2}$ with $G_\bk = \Phi_\bk^\dagger W \Phi_\bk$, yielding `rank` $= n_{\mathrm{spinor}} N_{\mathrm{nodes}}$ orthonormal basis functions reported in `htransform.out` with percentage fidelity $100(1 - \varepsilon)$ (e.g. `99.76% fidelity`).
2. **Smooth spectral rescaling $f(H)$**
   A smooth function $f(E)$ acts linearly deep inside the window, with $f'(E) = 1$ for $y \le -a$, and vanishes at and above $E^{\mathrm{top}} = \max_{\bk_{\mathrm{co}}} E_{\mathrm{top}}(\bk_{\mathrm{co}})$. Between these regimes lies an error-function shoulder of width $a = 4W(b_a)$, four times the bandwidth of shoulder band $b_a$, parameterized by $y = E - E^{\mathrm{top}}$ and $n = 3$:

    $$
    f'(E) = \frac12 - \frac{\mathrm{erf}\big(n(\tfrac12 + y/a)\big)}{2\,\mathrm{erf}(n/2)} \quad (-a < y < 0), \qquad
    f(H_{\bk_{\mathrm{co}}}) = C_{\bk_{\mathrm{co}}}\,f(E_{\bk_{\mathrm{co}}})\,C_{\bk_{\mathrm{co}}}^\dagger.
    $$

    Because $f(H_{\bk_{\mathrm{co}}})$ is gauge-invariant, no gauge fixing or disentanglement is needed; the guard bands absorb the compressed shoulder where $f' \to 0$.
3. **Short-range Fourier interpolation (unified 1-$\bR$ streaming)**
   The rescaled Hamiltonian $f(H_{\bk_{\mathrm{co}}})$ is transformed to real-space hoppings $f(H)_\bR$ on the coarse supercell and evaluated at $\bk_{\mathrm{fi}}$ using space-group-covariant minimum-image cell shifts along $\bk$-paths, or a box-pruned FFT on uniform fine grids. On large cells, LORRAX automatically engages unified **1-$\bR$ streaming** (`QHostSpill`-backed hoppings and Wigner–Seitz tie-code slabs), building and summing one lattice vector $\bR$ at a time so device memory stays independent of the momentum grid ($N_q^0$, bounded to $\le 2\times$ one $\bR$-slice) while remaining bit-exact to full-array IFFT.
4. **Subspace eigensolve and Newton inversion**
   Block subspace iteration seeded from the nearest coarse $\bk$-point (or 2D-sharded `top_block_eigh` on large ranks) finds the lowest eigenpairs of $f(H_{\bk_{\mathrm{fi}}})$. Newton's method inverts $f(E)$ to recover $E_{n\bk_{\mathrm{fi}}}$, while the eigenvectors supply the fine-grid wavefunctions $\psi_{n\bk_{\mathrm{fi}}}(\br_\mu)$ for BSE.

</div>

## Running {: #run }

Invoke `lorrax bands` directly to interpolate band structures along a path or write standalone fine-grid eigenvalues; see [Band structures](htransform-bands.md) and [Fine grids](htransform-fine-grid.md). `lorrax bse` and `lorrax exciton-bands` call the same engine in memory.

## Keywords {: #keywords }

Configure standalone runs under `[bands]` in `lorrax.in`, which coexists cleanly with `[bse]` in the same deck. System settings (`coulomb_truncation`, `kgrid`, `kshift`, `wfn_file`) come from `[system]`, while band-window settings (`nval`, `ncond`, `centroids_file`, `smearing`) come from `[gw]`. Legacy `[cohsex]` INI decks remain supported, and relative paths resolve from the deck directory.

`[bands]` keys (in `lorrax.in`)
{: .kw-group }

### `kpath` {: .kw data-type="table" data-default="required for path" }
Brillouin-zone path specified by `points`, `coords` with `labels`, or `segments` ([Band structures](htransform-bands.md#k-points)). Optional when `kgrid_fine` or `--moments-grid` is set.

### `eqp_corrections` {: .kw data-type="string | bool" data-default="none (DFT)" }
Selects the quasiparticle energy source. Setting `"auto"` or `true` reads `/qp_rotations` from `sigma_mnk.h5` (falling back to legacy `qp_wfn_rotations.h5`) when `[gw] calculation = "qsgw"`, or otherwise searches for `eqp1.dat`, `eqp_co.dat`, and `eqp.dat`, falling back to WFN eigenvalues if none is found. Passing an explicit `.h5` path loads full QP rotations, any other path loads diagonal QP energies, and `false` or `"none"` keeps the WFN eigenvalues.

### `number_bands` {: .kw data-type="int" data-default="inherited from [gw]" }
Overrides the returned band count starting from band 1 without editing `[gw] nval` or `ncond`.

### `kgrid_fine`, `kshift_fine` {: .kw data-type="int[3], float[3]" data-default="unset, [0, 0, 0]" }
Uniform fine grid and shift for standalone `<stem>_fine.h5` output ([Fine grids](htransform-fine-grid.md)). `[bands]` coexists cleanly with `[bse]` in the same `lorrax.in`: `lorrax bands` uses `[bands] kgrid_fine`/`kshift_fine` for standalone `<stem>_fine.h5` output while `lorrax bse` reads `[bse] kgrid_fine`/`kshift_fine`.

### `color` {: .kw data-type="str | list" data-default="none" }
Enables band-character coloring using `"spin"`, `"orbital"`, or `"orbital:[EL:]l"`. Choosing `"orbital"` probes velocity files in order: `dipole_qsgw.h5`, then `onebody.h5` (`/dipole`), then legacy `dipole.h5`.

CLI overrides & `[expert]` keys
{: .kw-group }

| Flag / key | Default | Meaning |
|---|---|---|
| `-i`, `--input` | `./lorrax.in` via `lorrax bands` | Path to `lorrax.in` (or legacy INI file) |
| <span id="-guard-bands"></span>`--guard-bands` | `4` | Extra conduction bands fitted above the returned window and discarded; `0` normally stops at the shoulder check |
| <span id="-eqp-file"></span>`--eqp-file` | none | Wedge `eqp1.dat` (eV) for diagonal QP energies; guard bands above its ceiling get a rigid mean conduction scissor |
| `--qp-rotations` | none | Full QSGW rotations from `sigma_mnk.h5` (`/qp_rotations`, or legacy `qp_wfn_rotations.h5`), applying $f(H^{\mathrm{QP}}) = U f(E^{\mathrm{QP}}) U^\dagger$; mutually exclusive with `--eqp-file` and `WFN_qp.h5` |
| `--a-band` | top fitted band | Zero-based window-relative band $b_a$ setting the shoulder width $a = 4W$ |
| `-wfn`, `--report-file` | `WFN.h5`, `htransform.out` | Override the wavefunction path (such as `WFN_qp.h5`) or the text report filename |
| `centroids_file`, `nval`, `ncond` | auto / from `[gw]` | Orbit-closed FFT-grid or off-grid refined interpolation-point table (`interp_points.dat`, auto-discovered if unique) and band window bounds |
| <span id="htransform_qr_eps"></span>`htransform_qr_eps` | `1e-3` | `[expert]` pseudo-inverse cutoff in `(0, 1)` used only for full-grid refits; does not control basis rank |
| `memory_per_device_gb`, `bispinor` | auto, `false` | `[expert]` device memory budget; `[gw] relativity = "4c"` still uses the canonical two-component spinor WFN for interpolation |

## Output format {: #output }

<div class="file-list" markdown>

`htransform.out`
:   Production report covering input checks, memory plan, basis rank and percentage fidelity, real-space $f(H)_\bR$ boundary decay, path band summary, optional band-character moments, and stage timings.

`interp_basis_<N>.h5`
:   <span id="galerkin"></span>Immutable IBZ basis cache in the deck directory with embedded `/nodes` metadata (no separate `galerkin_nodes_*.txt` sidecars), reused only on an exact wavefunction, interpolation-point, and band-window match. Standalone runs leave a mismatched cache untouched and refit in memory; band-window collisions or downfolded bundles use tagged filenames (`interp_basis_<N>_b<b0>-<b1>.h5` and `interp_basis_<N>_b<b0>-<b1>_df<hash>.h5`), and legacy `galerkin_dft*.h5` caches remain readable.

</div>

Large boundary-decay percentages in `htransform.out` indicate that the coarse $\bk$-grid is too sparse to resolve the real-space hoppings of $f(H)_\bR$. Exact agreement at coincident coarse $\bk$-points checks internal consistency only, not interpolation accuracy between grid points.

## Input checks and errors {: #refusals }

!!! warning "When the driver stops"
    - **Deck and files:** Unknown TOML table or key, retired keys (`htransform_rank_multiplier`, `htransform_qrcp_seed`), `[system] kgrid` or `kshift` mismatching `WFN.h5`, missing or invalid input files, or non-orbit-closed interpolation points.
    - **Band window:** Standalone `nval` $< n_{\mathrm{occ}}$ without a verified, multiplet-clean global semicore gap $\ge 3.0\text{ eV}$, guard bands extending past `WFN.h5`, a returned band reaching $f(E) = 0$ on the shoulder, or Newton inversion failing to converge.
    - **Metals and QP inputs:** Metal wavefunction lacking an authenticating `data-file-schema.xml` with `fermi_energy`, conflicting QP sources (`--eqp-file`, `--qp-rotations`, `WFN_qp.h5`), `eqp1.dat` ending below the first conduction band when guard bands lie above it, or QP rotations (`sigma_mnk.h5` / `qp_wfn_rotations.h5`) mismatched to `WFN.h5` or outside the fitted window.

See also the path checks on [Band structures](htransform-bands.md#refusals) and fine-grid checks on [Fine grids](htransform-fine-grid.md#refusals).

## References {: #refs }

1. K. Wu, Y. Li, W. Wu, L. Lin, W. Hu, and J. Yang, "Hamiltonian transformation for accurate and efficient band structure interpolation", *npj Computational Materials* **11**, 217 (2025); [arXiv:2211.02846](https://arxiv.org/abs/2211.02846).
