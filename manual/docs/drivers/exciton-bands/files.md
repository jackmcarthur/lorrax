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
| `lorrax.toml` (or INI deck) | `-i` | user or downfold | Deck with `[bse] qpath` (or `K_POINTS crystal_b`); locates the restart bundle. |
| `tmp/isdf_tensors_<N_mu>.h5` | — | gw or downfold | Unique restart bundle (wavefunctions, energies, $V_\bq$, static $W_\bq$, `W0_lr`, heads). |
| `zeta_q.h5` | — | gw or downfold | In `tmp/` alongside the restart bundle. Read by `interp` (supports both full-BZ and IBZ storage when paired with IBZ `V_qmunu`) and by `refit` (metadata/provenance). Not read by `ongrid`. |
| `WFN.h5` (or `WFN_qp.h5`) | `wfn_file` | nscf / pw2bgw / QSGW | H-transform input and occupied band count. |
| `centroids_frac_<N>.txt` | `centroids_file` | centroids or downfold | Required (auto-discovered if unique in `lorrax.toml`; child table on downfolded bundles). |
| `eqp1.dat` | `eqp_corrections` | gw | Optional diagonal QP energies (IBZ or full BZ). |
| `dipole.h5` | `dipole_file` | dipole | Required only with `head_minibz_average = true` under `interp`. |

## Outputs {: #outputs }

Rank 0 writes all outputs; no eigenvectors, restart tensors, or caches are written.

<div class="file-list" markdown>

`<prefix>.dat`
:   Exciton energies $\Omega_S(\bQ)$ in eV (default prefix `exciton_bands`), one row per $\bQ$ with provenance headers ([format below](#dat)).

`<prefix>_continuum.dat`
:   Independent-particle QP continuum along the path before the $W$-head shift (`iQ s_path Qx Qy Qz Econt_eV`).

`<prefix>.png`
:   180 dpi dispersion plot of the lowest `number_eigenvalues` levels with corner labels and certification footer. Skipped when `--no-plot` is set.

`<prefix>.out`
:   92-column run report (`--report-file`, echoed identically to rank-0 stdout): header banner (`LORRAX exb · exciton bandstructure`), `RESOURCES`, `INPUT FLAGS`, `METHOD`, 3-column `PARAMETERS`, `INPUT FILES` (before `WAVEFUNCTIONS (WFN.h5)`), 4-stage `MEMORY PLAN`, stages `[1/6]`–`[6/6]`, `RESULTS` (`iQ`, label, $\bQ$, `E_1..E_4` for all points up to 40 or high-symmetry corners above 40, plus lowest $E_S$, S1 bandwidth, Hermiticity, and refit summary), 4-column `TIMING` table with memory peaks, `WARNINGS`, and `OUTPUT FILES AND INPUTS`.

</div>

## exciton_bands.dat format {: #dat }

Plain-text table with `#` provenance header lines (route, window, refit/certification grade, stability margin for `full_bse`, corner node indices) followed by one row per path point:

```text
# Exciton bandstructure E_S(Q), TDA, LORRAX
# window: n_val=4 n_cond=4; n_eig=6; kgrid 4x4x4; vq_mode=refit
# nodes: 0:Γ 16:X 32:K 48:Γ
# iQ  s_path  Qx  Qy  Qz  mode  E_1..E_neig (eV)
   0 0.000000  0.000000  0.000000  0.000000 gamma  3.381204 3.381204 3.381204 3.412877 3.412877 3.412877
   1 0.072551  0.031250  0.000000  0.031250 refit  3.389410 3.389410 3.395022 3.415630 3.420115 3.420115
```

| Column | Content |
|---|---|
| `iQ`, `s_path` | 0-based path index and cumulative Cartesian path length (bohr⁻¹). |
| `Qx Qy Qz` | Exciton momentum $\bQ$ in crystal coordinates. |
| `mode` | Exchange route for the row: `interp`, `refit`, `ongrid`, or `gamma` ($\bQ \equiv 0 \bmod \bG$). |
| `E_1..E_neig` | Ascending exciton energies $\Omega_S(\bQ)$ in eV. |
