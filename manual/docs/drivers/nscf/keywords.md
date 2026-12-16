---
driver: nscf
page: keywords
---

# Input keywords

`psp.run_nscf` All `lorrax.in` keys and CLI flags accepted by the NSCF driver.
{: .page-summary }

<div class="workflow-map" data-driver="nscf" data-page="keywords"></div>

`psp.run_nscf` reads `[nscf]` from `lorrax.in` (parsed as TOML; `lorrax.toml` also accepted; inheriting `kgrid` from `[system]`) or from a legacy `[nscf]` INI deck, resolving relative paths from the input file's directory. Command-line flags override deck values, and you can omit `-i` by passing `--save`, `--nbnd`, and `--nk`. Because NSCF always generates an unshifted $\Gamma$-centered grid, setting `kshift` inside `[nscf]` stops at parse time (`GATE toml_unsupported_key`), while `[system] kshift` and `[system] pseudo_dir` are not used here (pass `--pseudo_dir` to override UPF lookup).

Every Hamiltonian parameter outside `[nscf]` comes from the QE `.save` directory and cannot be changed here: the cutoffs `ecutwfc` and `ecutrho`, the FFT grid, the crystal structure and symmetry, `nelec`, the spinor mode (`noncolin`, `lspinorb`), and `assume_isolated`.

Required
{: .kw-group }

### `save_dir` {: .kw data-type="path" data-default="required" #save_dir }
QE `<prefix>.save` directory holding `data-file-schema.xml` and `charge-density.hdf5` (CLI `--save`).

### `number_bands` {: .kw data-type="int" data-default="required" #number_bands }
Bands $N_b$ converged and written per $\bk$-point (alias `nbnd`; CLI `--nbnd`). Every band must converge with no unconverged buffer bands, so set this above your GW band count and off a degenerate multiplet.

### `kgrid` {: .kw data-type="int[3]" data-default="inherited from [system]" #kgrid }
Unshifted $\Gamma$-centered Monkhorst–Pack grid `[N1, N2, N3]` (CLI `--nk N1 N2 N3`), reduced to the IBZ using the `.save` space-group operations and time reversal.

Optional
{: .kw-group }

### `output` {: .kw data-type="path" data-default="WFN.h5" #output }
Output BerkeleyGW-format wavefunction file (CLI `-o` or `--output`).

### `nosym` {: .kw data-type="bool" data-default="false" #nosym }
Disable symmetry reduction and time-reversal folding, solving the full $\bk$-grid with the identity operation only (equivalent to QE `nosym = .true., noinv = .true.`; CLI `--nosym` enables it).

### `tol` {: .kw data-type="float" data-default="1e-8" #tol }
Davidson relative residual threshold in Ry, requiring $\|(H_\bk - E_n)x_n\| < \texttt{tol}\cdot\max(1,|E_n|)$ on every band—closer in role to QE's `diago_thr_init` than to `conv_thr`. On the command line, `--tol` overrides the deck value unless set to `0`.

### `pseudobands` {: .kw data-type="bool" data-default="false" #pseudobands }
Build Chebyshev–Jackson Galerkin–Ritz (v2) stochastic bands above the protected Davidson bands and write `<output stem>_pseudobands.h5`. Passing `--pseudobands` enables this stage from the command line, while setting `pb_version` to anything other than `2` stops with an error because v1 is retired.

Command-line flags
{: .kw-group }

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `-i`, `--input` | path | `./lorrax.in` | Input file (`lorrax.in` or `[nscf]` INI) |
| `--pseudo_dir` | path | `save_dir` | Directory searched for `*.upf` (then `*.UPF`), keyed by element |
| `--ref_wfn` | path | — | Copy $\bk$-points and weights from an existing `WFN.h5` instead of generating `kgrid` |

??? note "Pseudobands controls (experimental)"
    No downstream LORRAX driver reads `<output stem>_pseudobands.h5` yet. These keys and flags configure the optional post-Davidson pseudobands stage:

    | Key / CLI flag | Type | Default | Meaning |
    |---|---|---|---|
    | `pb_n_prot` | int | `0` | Exact Davidson bands kept before pseudobands (`0` uses an $E_F = 0\text{ Ry}$ crossover; set explicitly) |
    | `pb_n_windows` | int | `50` | Target number of DOS-weighted spectral windows |
    | `pb_k` | int | `6` | Pseudobands per spectral window (Galerkin block size) |
    | `pb_M_max` | int | `1500` | Chebyshev filter order $M$ (resolution $\pi B / M$) |
    | `pb_F` | float | `0.10` | Crossover ratio $F$ used when `pb_n_prot = 0` |
    | `--pb-seed` | int | `0` | Random seed for stochastic start vectors ($\bk_0$ uses `seed`; $\bk_i$ uses `i + 10000 * seed`) |
    | `--no-davidson` | flag | off | Skip Davidson and build pseudobands from an existing deterministic `WFN.h5` |
    | `--pb-wfn` | path | — | Deterministic `WFN.h5` for `--no-davidson` (overrides `wfn_file`) |
    | `rho_from_wfn` | bool | `false` | Read `wfn_file` in `--no-davidson` mode (the density still comes from `.save`) |
    | `wfn_file` | path | — | Existing deterministic `WFN.h5` read when `rho_from_wfn = true` |

The Davidson eigensolver uses a fixed 100-iteration limit and restarts whenever the subspace reaches $10 N_b$; see [Theory](theory.md#davidson) for the solver details.
