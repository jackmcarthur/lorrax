# H-transform utility

`bandstructure.htransform` Interpolates band energies and wavefunctions to arbitrary $\bk$-points using the H-transform method of Wu *et al.* (2025).
{: .page-summary }

<div class="workflow-map" data-driver="htransform" data-page="files"></div>

Implements the **H-transform method** of Wu *et al.* ([1](#refs)) to interpolate both eigenvalues and eigenvectors from a coarse $\bk$-grid to a Brillouin-zone path ([Band structures](htransform-bands.md)) or a uniform BSE fine grid ([Fine grids](htransform-fine-grid.md)), without extra DFT runs or Wannier localization—propagating rotated QSGW states directly to fine grids.
{: .lead }

!!! warning "Band window starts at band 1"
    Because the occupied subspace projector must vary smoothly in $\bk$, the fitted window normally starts at band 1 (`nval` $= n_{\mathrm{occ}}$) and runs above the highest requested conduction band; deep semicore bands may be omitted only across a verified, multiplet-clean global gap $\ge 3.0\text{ eV}$. Standalone runs add 4 guard bands above the returned window by default ([`--guard-bands`](#-guard-bands)); BSE fine-grid runs add none automatically, so leave $\ge 4$ extra conduction bands in the coarse fit.

<div class="glance" markdown>

Invoke
:   `python -u -m bandstructure.htransform -i lorrax.toml`

Reads
:   `lorrax.toml` (or INI), `WFN.h5` (or `WFN_qp.h5`), centroids; optionally `qp_wfn_rotations.h5`, `eqp1.dat`, `dipole*.h5`, `galerkin_dft.h5`

Writes
:   `bandstructure.dat`, `htransform.out`, `galerkin_dft.h5` (plus `<stem>_fine.h5` or operator files when requested)

Energies
:   WFN eigenvalues · `eqp_corrections = "auto"` (`qp_wfn_rotations.h5` full QSGW or `eqp1.dat` diagonal QP)

</div>

| | H-transform | Wannier interpolation |
|---|---|---|
| Band window | Band 1 (or above a $\ge 3\text{ eV}$ semicore gap) + guard bands | Arbitrary subset |
| Basis | $\bk$-independent orthonormal real-space nodal basis (no localization) | Maximally localized Wannier functions |
| Interpolated object | Smoothly rescaled Hamiltonian $f(H)$ | Wannier-basis Hamiltonian |
| Main controls | Guard bands, shoulder band `--a-band` | Projections, energy windows, disentanglement |

## How it works {: #how }

Truncating $H_\bk$ at an upper band cutoff kinks the projector wherever that band crosses higher states, making its real-space Fourier series slow to decay. The H-transform removes the kink in four steps:

<figure class="flowchart" markdown>
[![H-transform band interpolation](../assets/figures/h1.png)](../assets/figures/h1.png)
<figcaption><strong>Fig. H1.</strong> Four-step H-transform method of Wu <i>et al.</i> (2025): build a <b>k</b>-independent compressed basis (1), smoothly rescale the spectrum with <i>f</i> (2), Fourier-interpolate real-space hoppings of <i>f</i>(<i>H</i>) to <b>k</b><sub>fi</sub> (3), and recover <i>E</i><sub><i>n</i><b>k</b><sub>fi</sub></sub> and ψ<sub><i>n</i><b>k</b><sub>fi</sub></sub>(<b>r</b><sub>μ</sub>) by eigensolve and Newton inversion (4). In LORRAX, step 1 uses an orbit-closed real-space nodal basis with NNLS quadrature weights and Löwdin orthonormalization rather than pivoted QR.</figcaption>
</figure>

<div class="stages" markdown>

1. **Orthonormal real-space basis** — Samples the coarse states of fitted window $S$ at an orbit-closed real-space node set (the ISDF centroids—FFT-grid or off-grid refined—when $\le 1.25\times$ the adaptive budget, else density-weighted $k$-means nodes on the FFT grid). Solves orbit-tied non-negative least-squares (NNLS) quadrature weights $W$ (expanding the node count by $1.4\times$ if the overlap residual exceeds $0.05$ and dropping zero-weight orbits) and applies per-$\bk$ Löwdin orthonormalization $C_\bk = W^{1/2}\Phi_\bk G_\bk^{-1/2}$ ($G_\bk = \Phi_\bk^\dagger W \Phi_\bk$), producing `rank` $= n_{\mathrm{spinor}} N_{\mathrm{nodes}}$ orthonormal basis functions reported with percentage fidelity $100(1 - \varepsilon)$ ($\varepsilon = \max_\bk \|G_\bk - I\|_2$, e.g. `99.76% fidelity`).
2. **Smooth spectral rescaling $f(H)$** — Maps energies linearly deep in the window ($f'(E) = 1$ for $y \le -a$), to zero at and above $E^{\mathrm{top}} = \max_{\bk_{\mathrm{co}}} E_{\mathrm{top}}(\bk_{\mathrm{co}})$ ($f'(E) = 0$ for $y \ge 0$), and across an erf shoulder of width $a = 4 W(b_a)$ with $y = E - E^{\mathrm{top}}$ and $n = 3$ (gauge-invariant; guard bands absorb the $f'\to 0$ shoulder):

    $$ f'(E) = \frac12 - \frac{\mathrm{erf}\big(n(\tfrac12 + y/a)\big)}{2\,\mathrm{erf}(n/2)} \quad (-a < y < 0), \qquad f(H_{\bk_{\mathrm{co}}}) = C_{\bk_{\mathrm{co}}} f(E_{\bk_{\mathrm{co}}}) C_{\bk_{\mathrm{co}}}^\dagger . $$

3. **Short-range Fourier interpolation** — Transforms $f(H_{\bk_{\mathrm{co}}})$ to real-space hoppings $f(H)_\bR$ and evaluates $f(H_{\bk_{\mathrm{fi}}})$ using space-group-covariant per-node-pair minimum-image cell shifts along $\bk$-paths, or a box-pruned FFT on uniform fine grids.
4. **Padded subspace eigensolve & Newton inversion** — Finds the lowest eigenpairs of $f(H_{\bk_{\mathrm{fi}}})$ via block subspace iteration with a padded subspace (`pad 32 bands`) seeded from the nearest coarse $\bk$-point, then inverts $f(E)$ by Newton's method ($10^{-12}\text{ Ry}$, step clipped to $a/2$, max 50 steps) to recover $E_{n\bk_{\mathrm{fi}}}$ (and centroid wavefunctions $\psi_{n\bk_{\mathrm{fi}}}(\br_\mu)$ on BSE fine grids).

</div>

## Running {: #run }

Invoke `bandstructure.htransform` for $\bk$-path plots ([Band structures](htransform-bands.md)) or standalone fine grids ([Fine grids](htransform-fine-grid.md)). BSE and exciton-bands drivers call the same engine in memory.

## Keywords {: #keywords }

Configure runs in `lorrax.toml` under `[bands]` alongside shared `[system]` (`coulomb_truncation`, `kgrid`, `kshift`, `wfn_file`) and `[gw]` (`nval`, `ncond`, `centroids_file`, `smearing`) keys; legacy `[cohsex]` INI decks remain supported. Relative paths resolve from the deck directory.

`[bands]` keys (in `lorrax.toml`)
{: .kw-group }

### `kpath` {: .kw data-type="table" data-default="required for path" }
Brillouin-zone path (`points`, `coords`+`labels`, or `segments`); see [Band structures](htransform-bands.md#k-points). Optional if `kgrid_fine` or `--moments-grid` is set.

### `eqp_corrections` {: .kw data-type="string | bool" data-default="none (DFT)" }
QP energy source: `"auto"` (or `true`) discovers `qp_wfn_rotations.h5` when `[gw] calculation = "qsgw"`, else `eqp1.dat`/`eqp_co.dat`/`eqp.dat` (falling back to WFN eigenvalues); an explicit `.h5` path loads full QP rotations, another path loads diagonal QP energies, and `false`/`"none"` keeps WFN eigenvalues.

### `number_bands` {: .kw data-type="int" data-default="inherited from [gw]" }
Overrides the returned band count (from band 1) without editing `[gw]` `nval`/`ncond`.

### `kgrid_fine`, `kshift_fine` {: .kw data-type="int[3], float[3]" data-default="unset, [0, 0, 0]" }
Uniform fine grid and shift for standalone `<stem>_fine.h5` output (auto-enabled when `[bse]` is absent; see [Fine grids](htransform-fine-grid.md)).

### `color` {: .kw data-type="str | list" data-default="none" }
Band-character coloring (`"spin"`, `"orbital"`, or `"orbital:[EL:]l"`). `"orbital"` auto-discovers `dipole_qsgw.h5` or `dipole.h5` in the deck directory.

CLI overrides & `[expert]` keys
{: .kw-group }

| Flag / key | Default | Meaning |
|---|---|---|
| `-i`, `--input` | required | Path to `lorrax.toml` (or legacy INI file) |
| <span id="-guard-bands"></span>`--guard-bands` | `4` | Extra conduction bands fitted above the returned window and discarded; `0` usually stops at the shoulder check |
| <span id="-eqp-file"></span>`--eqp-file` | none | Wedge `eqp1.dat` (eV) for diagonal QP energies; guard bands above its ceiling get a rigid mean conduction scissor |
| `--qp-rotations` | none | Full QSGW `qp_wfn_rotations.h5` ($f(H^{\mathrm{QP}}) = U f(E^{\mathrm{QP}}) U^\dagger$); mutually exclusive with `--eqp-file` and `WFN_qp.h5` (BSE deck key: `qp_rotations_file`) |
| `--a-band` | top fitted band | Zero-based window-relative band $b_a$ setting shoulder width $a = 4W$ |
| `-wfn`, `--report-file` | `WFN.h5`, `htransform.out` | Override WFN path (e.g. `WFN_qp.h5`) or report filename |
| `centroids_file`, `nval`, `ncond` | auto / from `[gw]` | Orbit-closed FFT-grid or off-grid refined centroids table (auto-discovered if unique `centroids_frac_*.txt` or `centroids.txt`); window bounds |
| <span id="htransform_qr_eps"></span>`htransform_qr_eps` | `1e-3` | `[expert]` pseudo-inverse cutoff (`rcond`, in `(0, 1)`) for full-grid refits only; does not set basis rank |
| `memory_per_device_gb`, `bispinor` | auto, `false` | `[expert]` device budget for the planner; `[gw] relativity = "4c"` (`[expert] bispinor`) still uses the canonical spinor WFN for interpolation |

## Output format {: #output }

<div class="file-list" markdown>

`htransform.out`
:   Production report: parameters, upfront `INPUT FILES` check, `MEMORY PLAN`, `[1/3]` wavefunction sampling progress bar and basis fit (`rank`, `% fidelity`), `[2/3]` real-space $f(H)_\bR$ boundary decay and $\bk$-path progress bar, `[3/3]` outputs, `RESULTS` (all bands if $\le 16$, else top 4 valence + 4 conduction bands around VBM, path gap, energy zero, on-grid error), optional `BAND CHARACTER AND MOMENTS`, and grouped `TIMING` (read wavefunctions, basis fit, real-space $f(H)_\bR$, Wigner–Seitz pair table, Fourier interpolation & eigensolve, Newton inversion).

`galerkin_dft.h5`
:   Immutable format-6 basis cache in the deck directory, reused only on exact WFN/centroid/window match. Standalone runs leave a mismatched `galerkin_dft.h5` untouched and refit in memory; BSE/exciton-bands runs write `galerkin_dft_b<b0>-<b1>.h5` (or `galerkin_dft_b<b0>-<b1>_df<hash>.h5` for downfolded centroids) to avoid window collisions.

</div>

Large boundary-decay percentages in `htransform.out` mean the coarse $\bk$-grid is too sparse to resolve $f(H)_\bR$; exact agreement at coincident coarse $\bk$-points checks consistency only, not off-grid accuracy.

### Basis cache (`galerkin_dft.h5`) {: #galerkin }

Stored on IBZ $\bk$-points only (format version 6): `galerkin_ctilde` and `galerkin_loewdin` store $C_\bk$ and Löwdin factors, `galerkin_nodal` (plus `galerkin_target` when nodes differ from ISDF centroids) stores sampled wavefunctions, and metadata records rank, band range, $\bk$/FFT grids, weights, hashes, and fit fidelity (`metric_eps`). When ISDF centroids exceed $1.25\times$ the adaptive budget, selected FFT-grid nodes are cached in `galerkin_nodes_<tag>.txt`.

## Input checks and errors {: #refusals }

!!! warning "When the driver stops"
    - **Deck & files:** Unknown TOML table/key; retired keys `htransform_rank_multiplier` or `htransform_qrcp_seed`; `[system] kgrid`/`kshift` mismatching `WFN.h5`; missing/invalid WFN, centroids, QP, or velocity files; non-orbit-closed centroids.
    - **Band window:** Standalone `nval` $< n_{\mathrm{occ}}$ without a verified, multiplet-clean $\ge 3.0\text{ eV}$ semicore gap; guard bands past WFN bands; returned band hitting $f(E) = 0$ at the shoulder; Newton inversion failing in 50 steps.
    - **Metals & QP:** Metal WFN without an authenticating `data-file-schema.xml` containing `fermi_energy`; conflicting QP sources (`--eqp-file`, `--qp-rotations`, `WFN_qp.h5`); `eqp1.dat` ending below the first conduction band when guard bands lie above it; `qp_wfn_rotations.h5` mismatched to `WFN.h5` or outside the fitted window.

See also path checks ([Band structures](htransform-bands.md#refusals)) and fine-grid checks ([Fine grids](htransform-fine-grid.md#refusals)).

## References {: #refs }

1. K. Wu, Y. Li, W. Wu, L. Lin, W. Hu, and J. Yang, "Hamiltonian transformation for accurate and efficient band structure interpolation", *npj Computational Materials* **11**, 217 (2025); [arXiv:2211.02846](https://arxiv.org/abs/2211.02846).
