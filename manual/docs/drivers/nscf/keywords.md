---
driver: nscf
page: keywords
---

# Input keywords

`lorrax.in` keys and CLI flags for the optional experimental `lorrax nscf` solver.
{: .page-summary }

<div class="workflow-map" data-driver="nscf" data-page="keywords"></div>

`lorrax nscf` reads `[nscf]` from `lorrax.in` (inheriting `kgrid` from `[system]`) and resolves relative paths from the deck directory. CLI flags override deck keys; `--save`, `--nbnd`, and `--nk` run without `-i`. Setting `[nscf] kshift` is rejected. Cutoffs, FFT grid, lattice, symmetry, `nelec`, spinor flags, and `assume_isolated` come from `.save`.

Required
{: .kw-group }

### `save_dir` {: .kw data-type="path" data-default="required" #save_dir }
QE `<prefix>.save` directory holding `data-file-schema.xml` and `charge-density.hdf5` (`--save`).

### `number_bands` {: .kw data-type="int" data-default="required" #number_bands }
Bands $N_b$ converged per $\bk$-point (alias `nbnd`; `--nbnd`). Set off a degenerate multiplet.

### `kgrid` {: .kw data-type="int[3]" data-default="from [system]" #kgrid }
Unshifted $\Gamma$-centered Monkhorst–Pack grid `[N1, N2, N3]` (`--nk N1 N2 N3`), reduced to the IBZ.

Optional
{: .kw-group }

### `output` {: .kw data-type="path" data-default="WFN.h5" #output }
Output BerkeleyGW wavefunction path (`-o`, `--output`).

### `nosym` {: .kw data-type="bool" data-default="false" #nosym }
Disable symmetry and time-reversal folding (`--nosym`).

### `tol` {: .kw data-type="float" data-default="1e-8" #tol }
Davidson relative residual threshold in Ry: $\|(H_\bk - E_n)x_n\| < \texttt{tol}\cdot\max(1,|E_n|)$ (`--tol`).

### `pseudobands` {: .kw data-type="bool" data-default="false" #pseudobands }
Run the experimental Chebyshev–Jackson (v2) stage and write `<stem>_pseudobands.h5` (`--pseudobands`).

CLI-only flags
{: .kw-group }

| Flag | Default | Meaning |
|---|---|---|
| `-i`, `--input` | `./lorrax.in` | Input deck path |
| `--pseudo_dir` | `save_dir` | Directory for `*.upf` / `*.UPF` |
| `--ref_wfn` | — | Copy $\bk$-points and weights from an existing `WFN.h5` |

??? note "Experimental pseudobands keys"
    Not yet consumed by downstream LORRAX drivers.

    | Key / flag | Default | Meaning |
    |---|---|---|
    | `pb_n_prot` | `0` | Exact bands kept (set explicitly) |
    | `pb_n_windows` | `50` | DOS-weighted spectral windows |
    | `pb_k` | `6` | Pseudobands per window |
    | `pb_M_max` | `1500` | Chebyshev filter order $M$ |
    | `pb_F` | `0.10` | Auto crossover ratio (`pb_n_prot = 0`) |
    | `--pb-seed` | `0` | Stochastic RNG seed |
    | `--no-davidson` | off | Reuse bands from `--pb-wfn` or `wfn_file` (`rho_from_wfn = true`) |

Davidson caps at 100 iterations and restarts at $10 N_b$ ([Theory](theory.md#davidson)).
