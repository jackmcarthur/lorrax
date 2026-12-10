---
driver: nscf
page: keywords
---

# Input keywords

`psp.run_nscf` All `lorrax.toml` keys and CLI flags accepted by the NSCF driver.
{: .page-summary }

<div class="workflow-map" data-driver="nscf" data-page="keywords"></div>

`psp.run_nscf` reads `[nscf]` from `lorrax.toml` (inheriting `kgrid` from `[system]`) or a legacy `[nscf]` INI deck; relative paths resolve from the input file's directory. CLI flags override deck values, and you can omit `-i` by passing `--save`, `--nbnd`, and `--nk`. `kshift` and `[system] pseudo_dir` are not used by `run_nscf` (grids are always unshifted $\Gamma$-centered; override the UPF folder with `--pseudo_dir`). Cutoffs, FFT grid, structure, symmetry, `nelec`, spinor mode, and `assume_isolated` always come from the QE `.save`.

Required
{: .kw-group }

### `save_dir` {: .kw data-type="path" data-default="required" #save_dir }
QE `<prefix>.save` directory holding `data-file-schema.xml` and `charge-density.hdf5`. CLI: `--save`.

### `number_bands` {: .kw data-type="int" data-default="required" #number_bands }
Bands $N_b$ converged and written per $\bk$-point (alias `nbnd`; CLI `--nbnd`). Every band must converge, so set this above the GW band count and off a degenerate multiplet.

### `kgrid` {: .kw data-type="int[3]" data-default="inherited from [system]" #kgrid }
Unshifted $\Gamma$-centered Monkhorst–Pack grid `[N1, N2, N3]` (CLI `--nk N1 N2 N3`), reduced to the IBZ using `.save` symmetry and time reversal.

Optional
{: .kw-group }

### `output` {: .kw data-type="path" data-default="WFN.h5" #output }
Output BerkeleyGW-format wavefunction file (CLI `-o` / `--output`).

### `nosym` {: .kw data-type="bool" data-default="false" #nosym }
Disable symmetry reduction and time-reversal folding, solving the full $\bk$-grid with the identity operation only (QE `nosym = .true., noinv = .true.`; CLI `--nosym` enables it).

### `tol` {: .kw data-type="float" data-default="1e-8" #tol }
Davidson relative residual threshold in Ry: every band must satisfy $\|(H_\bk - E_n)x_n\| < \texttt{tol}\cdot\max(1,|E_n|)$. CLI `--tol` (`0` falls back to the deck value).

### `pseudobands` {: .kw data-type="bool" data-default="false" #pseudobands }
Build Chebyshev–Jackson Galerkin–Ritz (v2) stochastic bands above the protected Davidson bands and write `<output stem>_pseudobands.h5`. CLI `--pseudobands` enables it. Setting `pb_version` to anything other than `2` stops with an error (v1 is retired).

Additional flags & pseudobands controls
{: .kw-group }

| Key / CLI flag | Type | Default | Meaning |
|---|---|---|---|
| `-i`, `--input` | path | — | Input file (`lorrax.toml` or `[nscf]` INI) |
| `--pseudo_dir` | path | `save_dir` | Directory searched for `*.upf` (then `*.UPF`), keyed by element |
| `--ref_wfn` | path | — | Copy $\bk$-points and weights from an existing `WFN.h5` instead of building `kgrid` |
| `pb_n_prot` | int | `0` | Exact Davidson bands kept before pseudobands (`0` uses $E_F = 0$ Ry crossover; set explicitly) |
| `pb_n_windows` | int | `50` | Target number of DOS-weighted spectral windows |
| `pb_k` | int | `6` | Pseudobands per spectral window (Galerkin block size) |
| `pb_M_max` | int | `1500` | Chebyshev filter order $M$ (resolution $\pi B / M$) |
| `pb_F` | float | `0.10` | Crossover ratio $F$ when `pb_n_prot = 0` |
| `--pb-seed` | int | `0` | Random seed for stochastic vectors ($\bk_0$ uses `seed`; $\bk_i$ for $i \ge 1$ uses `i + 10000 * seed`) |
| `--no-davidson` | flag | off | Skip Davidson and build pseudobands from an existing deterministic `WFN.h5` |
| `--pb-wfn` | path | — | Deterministic `WFN.h5` for `--no-davidson` (overrides `wfn_file`) |
| `rho_from_wfn` | bool | `false` | Read `wfn_file` in `--no-davidson` mode (density still comes from `.save`) |
| `wfn_file` | path | — | Existing deterministic `WFN.h5` used when `rho_from_wfn = true` |

Fixed Davidson solver parameters: subspace capacity $10 N_b$, block size $N_b$, maximum 100 iterations, 20-iteration stall limit (requiring $\ge 1\%$ residual drop), preconditioner denominator floor $0.01\text{ Ry}$, initial guess from the $2 N_b$ lowest-kinetic-energy plane waves per spinor component, and 32-vector $H_\bk$ application batches.
