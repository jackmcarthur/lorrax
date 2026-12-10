---
driver: exciton-bands
page: files
---

# Files

`bse.exciton_bands` Input and output formats for finite-$\bQ$ exciton dispersion runs.
{: .page-summary }

<div class="workflow-map" data-driver="exciton-bands" data-page="files"></div>

## Inputs {: #inputs }

| File | Key | Producer | Role |
|---|---|---|---|
| `lorrax.toml` (or INI deck) | `-i` | user or downfold | Input deck containing `[bse] qpath` (or `K_POINTS crystal_b`); its directory locates the restart bundle. |
| `tmp/isdf_tensors_<N_mu>.h5` | — | gw or downfold | Unique restart bundle holding wavefunctions, energies, $V_\bq$, static $W_\bq(0)$, `W0_lr`, and heads. |
| `zeta_q.h5` | — | gw or downfold | Located in `tmp/` alongside the restart bundle. Read by `interp` (accepting both full-BZ and IBZ storage when paired with IBZ `V_qmunu`) and by `refit` for metadata and provenance; not read by `ongrid`. |
| `WFN.h5` (or `WFN_qp.h5`) | `wfn_file` | nscf, pw2bgw, or QSGW | H-transform input and occupied band count. |
| `centroids_frac_<N>.txt` | `centroids_file` | centroids or downfold | Required interpolation points (auto-discovered if unique in `lorrax.toml`; uses the downfolded child table on compressed bundles). |
| `eqp1.dat` | `eqp_corrections` | gw | Optional diagonal quasiparticle energies (IBZ or full BZ). |
| `dipole.h5` | `dipole_file` | dipole | Required only when `head_minibz_average = true` under `--vq-mode interp`. |

## Outputs {: #outputs }

Rank 0 writes all output files once the entire path has converged. No eigenvectors, restart tensors, or custom caches are written.

<div class="file-list" markdown>

`<prefix>.dat`
:   Exciton energies $\Omega_S(\bQ)$ in eV, with default prefix `exciton_bands`, provenance headers, and one row per path point ([format below](#dat)).

`<prefix>_continuum.dat`
:   Independent-particle quasiparticle continuum along the path before the $W$-head shift, with columns `iQ s_path Qx Qy Qz Econt_eV`.

`<prefix>.png`
:   Dispersion plot of the lowest `number_eigenvalues` branches with high-symmetry corner labels and certification footer. Skipped when `--no-plot` is passed.

`<prefix>.out`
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
