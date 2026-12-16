---
driver: exciton-bands
page: files
---

# Files

`lorrax exciton-bands` (`bse.exciton_bands`) Input and output formats for finite-$\bQ$ exciton dispersion runs.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="files"></div>

## Inputs {: #inputs }

`lorrax exciton-bands` auto-discovers `-i lorrax.in` in the current directory (`lorrax-exciton-bands` and `python -m bse.exciton_bands` aliases remain supported).

| File | Key | Producer | Role |
|---|---|---|---|
| `lorrax.in` (or INI deck) | `-i` | user or downfold | Input deck (TOML syntax; `lorrax.toml` also accepted) containing `[bse] qpath` (or `K_POINTS crystal_b`); its directory locates `tmp/`. |
| `tmp/interactions.h5` | — | `lorrax gw` or `lorrax downfold` | Unique restart bundle (legacy `tmp/isdf_tensors_<N_mu>.h5` also read) holding wavefunctions, energies, $V_\bq$, static $W_\bq(0)$, `W0_lr`, heads, and embedded low-$\bG$ slab shells `zeta_vq_lr` plus fit metadata. |
| `WFN.h5` (or `WFN_qp.h5`) | `wfn_file` | `lorrax qe2wfn`, `nscf`, `pw2bgw`, or `rotate-wfn` | H-transform input and occupied band count. |
| `interp_points.dat` | `centroids_file` | `lorrax interp-points` or `downfold` | Required interpolation points (auto-discovered if unique; legacy `centroids_frac_<N>.txt` still read; uses the downfolded child table on compressed bundles). |
| `eqp1.dat` | `eqp_corrections` | `lorrax gw` | Optional diagonal quasiparticle energies (IBZ or full BZ). Rotated QSGW wavefunctions from `sigma_mnk.h5` (`/qp_rotations`) are not used here; pass `WFN_qp.h5` or diagonal `eqp1.dat` instead. |
| `onebody.h5` (`/dipole`) | `dipole_file` | `lorrax onebody` or GW `do_preprocessing` | Required only when `head_minibz_average = true` under `--vq-mode interp` (legacy standalone `dipole.h5` still read). |
| `interp_basis_<N>.h5` | — | `lorrax bands` / H-transform | Optional immutable IBZ H-transform basis cache with embedded `/nodes` (zero `galerkin_nodes_*.txt` sidecars; legacy `galerkin_dft.h5` still read). |

`lorrax exciton-bands` does **not** require `tmp/zeta.h5` in any `--vq-mode` (`ongrid`, `refit`, or `interp`): GW skips `tmp/zeta.h5` by default (`[gw] write_zeta = false`), and `tmp/interactions.h5` embeds the compact low-$\bG$ slab shells `zeta_vq_lr` and fit metadata needed for arbitrary-$\bQ$ exchange (legacy bundles predating embedded `zeta_vq_lr` fall back to `tmp/zeta.h5` / `tmp/zeta_q.h5` if present). Both TDA and full BSE apply the finite-$\bQ$ exchange kernel in fused factorized form directly from $V_\bQ$, without hoisting pair-amplitude tensors.

## Outputs {: #outputs }

Rank 0 writes all output files once the entire path has converged. No eigenvectors or restart tensors are written; H-transform may reuse or cache the shared IBZ nodal basis in `interp_basis_<N>.h5` (with embedded `/nodes`).

<div class="file-list" markdown>

`<prefix>.dat`
:   Exciton energies $\Omega_S(\bQ)$ in eV, with default prefix `exciton_bands`, provenance headers, and one row per path point ([format below](#dat)).

`<prefix>_continuum.dat`
:   Independent-particle quasiparticle continuum along the path before the $W$-head shift, with columns `iQ s_path Qx Qy Qz Econt_eV`.

`<prefix>.png`
:   Dispersion plot of the lowest `number_eigenvalues` branches with high-symmetry corner labels and certification footer. Skipped when `--no-plot` is passed.

`exciton_bands.out` (`<prefix>.out`)
:   Human-readable run report (`--report-file`, echoed to rank-0 stdout). It records the compute resources, settings, input checks, memory plan, stage progress, corner and path eigenvalues, refit certification summary, timings with peak memory, warnings, and written files.

</div>

## exciton_bands.dat format {: #dat }

`<prefix>.dat` is a plain-text table starting with `#` provenance lines (route, window, grid, refit certification, and corner node indices), followed by one row per path momentum:

```text
# Exciton bandstructure E_S(Q), TDA, LORRAX
# window: n_val=4 n_cond=4; n_eig=6; kgrid 4x4x4; vq_mode=refit
# nodes: 0:Γ 16:X 32:K 48:Γ
# iQ  s_path  Qx  Qy  Qz  mode  E_1..E_neig (eV)
   0 0.000000  0.000000  0.000000  0.000000 gamma  3.381204 3.381204 3.381204 3.412877 3.412877 3.412877
   1 0.072551  0.031250  0.000000  0.031250 refit  3.389410 3.389410 3.395022 3.415630 3.420115 3.420115
```

The numbers above illustrate the layout rather than reference energies. Under `--cert-grade visualization`, an extra header line notes that the bands are visualization grade rather than reference grade; under `full_bse = true`, the first line names the full-BSE solver instead of `TDA` and an additional `# stability:` line reports the smallest stability margin along the path.

| Column | Content |
|---|---|
| `iQ` | 0-based index along the path. |
| `s_path` | Cumulative Cartesian path length in bohr⁻¹. |
| `Qx Qy Qz` | Exciton momentum $\bQ$ in crystal coordinates. |
| `mode` | Exchange route used for that row: `interp`, `refit`, `ongrid`, or `gamma` ($\bQ \equiv 0 \bmod \bG$). |
| `E_1..E_neig` | Ascending exciton energies $\Omega_S(\bQ)$ in eV. |
