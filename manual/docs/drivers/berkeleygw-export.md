# BerkeleyGW export and import

Convert finished LORRAX ISDF interactions into BerkeleyGW 4.0 HDF5 files (`eps0mat.h5`, `epsmat.h5`, `bsemat.h5`), or project BerkeleyGW screening into LORRAX for $\Sigma$ and the BSE.
{: .page-summary }

LORRAX stores its interactions in the ISDF basis—$V_\bq(\mu,\nu)$ and static $W_\bq(\mu,\nu;0)$ in `tmp/interactions.h5` (legacy `tmp/isdf_tensors_<N>.h5`), paired with the plane-wave interpolation vectors $\zeta_{\bq\mu}(\bG)$ in `tmp/zeta.h5` (legacy `tmp/zeta_q.h5`)—whereas BerkeleyGW works directly in plane waves. Two subcommands (`lorrax epsmat` and `lorrax bsemat`, with aliases `lorrax-epsmat`/`lorrax-bsemat` and `python -m`) bridge the two representations on a shared `WFN.h5`. Both default to `-i lorrax.toml` in the working directory, validate CLI flags before initializing JAX or MPI, stream strictly one irreducible $\bq$ at a time with $N_q^0$ device and host memory scaling, and write atomic JSON receipts alongside their logs.

| Command (`python -m`) | Writes | Read by |
|---|---|---|
| `lorrax epsmat -i lorrax.toml` (`gw.epsmat_cli`) | `eps0mat.h5`, `epsmat.h5` (or a projected bundle in `mode = "project"`) and an atomic JSON receipt with stage timings | `sigma.x`, `kernel.x` (or LORRAX GW and BSE) |
| `lorrax bsemat -i lorrax.toml` (`bse.bsemat_cli`) | `bsemat.h5` and an atomic `<stem>.json` receipt with stage timings | `absorption.x` |

!!! important "Plane-wave exports require `tmp/zeta.h5` (cheap backfill if skipped)"
    In LORRAX 1.0, `tmp/zeta.h5` is **not written by default** (`[gw] write_zeta = false`), because neither GW restarts, BSE (including `kgrid_fine` and `lorrax exciton-bands` `--vq-mode interp|refit|ongrid`), downfolding, nor TD-aGW needs it (`tmp/interactions.h5` embeds the compact low-$\bG$ slab shells `zeta_vq_lr` and fit metadata). **Only** plane-wave BerkeleyGW exports (`lorrax epsmat` and `lorrax bsemat`) require `tmp/zeta.h5`.

    If your finished GW run used the default `write_zeta = false`, you can backfill `tmp/zeta.h5` cheaply without recomputing $\chi^0$ or $W$ by re-running `lorrax gw` in the same directory with:
    ```toml
    [gw]
    restart              = true
    write_zeta           = true
    frequency_dependence = "hf"     # INI: compute_mode = x_only
    ```
    This leaves the existing screened $W(0)$ in `tmp/interactions.h5` untouched and writes only `tmp/zeta.h5`.

## Inverse dielectric matrix {: #epsmat }

To export LORRAX's static screening into BerkeleyGW's `eps0mat.h5` and `epsmat.h5`, add an `[epsmat]` table to `lorrax.toml` (standalone `[epsmat]` INI files are also accepted). Inside a unified `lorrax.toml` alongside `[system]` or `[gw]`, both `parent_input_file` and `source_restart` default automatically (`source_restart = "."`), so only `output_dir` is required in the GW run directory:

```toml
[epsmat]
output_dir = "eps"                # inherits source_restart = "." and parent_input_file
# optional: source_restart = "../gw", epsmat_ecut, q0_vector, files
```

```bash
lorrax epsmat -i lorrax.toml
# or simply `lorrax epsmat` in the directory containing lorrax.toml
```

The tool streams static, complex BerkeleyGW 4.0 matrices strictly one irreducible $\bq$ at a time ($N_q^0$ device and host memory), grouping symmetry-equivalent rows by parent so eigensolves run once per parent and checking the 1-$\bq$ working set against available device memory before writing. On completion, rank 0 atomically writes `<output_dir>/epsmat_export.json`—including a `stages` dictionary of per-stage wall times—and prints `--- epsmat timing (s) ---`. Writing $Z_{\bG\mu} = \tilde\zeta_{\bq\mu}(\bG)$ and $v_\bq(\bG) = v(\bq + \bG)/\Omega_{\mathrm{cell}}$, the exported matrix is

$$
\varepsilon^{-1}_{\bG\bG'} - \delta_{\bG\bG'} = v_\bq(\bG)\left[Z\,\chi^{\mu}Z^\dagger\right]_{\bG\bG'}, \qquad
\chi^{\mu} = V^{+}\,(W - V)\,V^{+}.
$$

Rather than a fit, this expression recovers the exact plane-wave RPA inverse dielectric matrix of the polarizability the GW run used directly from the stored $V$ and $W(0)$. Its rank is at most $N_\mu$ per $\bq$, and outside the span of $\zeta$ it reduces to $\varepsilon^{-1} = 1$.

Setting `epsmat_ecut` (in Ry; `0` keeps the full Coulomb sphere) restricts exported vectors to $|\bq + \bG|^2 \le E_\varepsilon$. Note that exporting at a smaller `epsmat_ecut` extracts the leading sub-block of the converged full-sphere $\varepsilon^{-1}$, whereas running BerkeleyGW `epsilon.x` at `epsilon_cutoff` inverts only the truncated $\varepsilon$ block; the two differ by local fields beyond the cutoff. If you want LORRAX's own RPA Dyson equation to truncate screening at BerkeleyGW's `epsilon_cutoff` directly, set `[gw] screened_coulomb_cutoff` during the GW run so the screened Coulomb matrix $V_{\mathrm{scr}}$ is built at that cutoff rather than at `bare_coulomb_cutoff`.

Pointing `bgw_reference` to a directory containing BerkeleyGW's `eps0mat.h5` and `epsmat.h5` on the same `WFN.h5` verifies and adopts BerkeleyGW's $\bq$-list, $\bq_0$, cutoffs, and $\bG$-vector ordering. By default (`q0_head = "s_tensor"`, `q0_wings = "dipole"`), the $\bq \to 0$ head is built from the bundle's response tensor `S_cart_head` and the wings from its dipole wings. While writing the HDF5 header, LORRAX computes BerkeleyGW's semiconductor midgap Fermi level (`midgap_ry`) from `el` and `ifmax`, stopping with a clear error if `WFN.h5` has no occupied or no unoccupied bands within `nband`. Run `lorrax epsmat --print-schema` to list every accepted `[epsmat]` key and its default.

## Running Σ or the BSE on BerkeleyGW's W {: #import }

BerkeleyGW and LORRAX describe the screened interaction in two different bases. BerkeleyGW's `epsilon.x` stores $\varepsilon^{-1}_\bq(\bG,\bG')$ as a dense matrix over plane waves, one for each $\bq$, out to `epsilon_cutoff` (for silicon at 25 Ry, about 570 × 570 per $\bq$). LORRAX leaves plane waves behind once the ISDF fit is done: its self-energy and BSE routines expect $W_\bq(\mu,\nu)$, an $N_\mu \times N_\mu$ matrix in the basis of the interpolation vectors $\zeta_{\bq\mu}$, so a BerkeleyGW file is converted by contracting the plane-wave matrix with $\tilde\zeta_{\bq\mu}(\bG)$:

$$
W_\bq(\mu,\nu) = V_\bq(\mu,\nu) + \sum_{\bG\bG'} \tilde\zeta^{\,*}_{\bq\mu}(\bG)\,\big[\varepsilon^{-1}_\bq(\bG,\bG') - \delta_{\bG\bG'}\big]\,v_\bq(\bG')\,\tilde\zeta_{\bq\nu}(\bG').
$$

Nothing $\Sigma$ needs is lost in this step. Because LORRAX expands every pair density $\psi^*_{m\bk-\bq}\psi_{n\bk}$ in the same $\zeta_{\bq\mu}$, the self-energy only ever sees $W$ between two of those vectors, and the contraction above evaluates that matrix element directly.

Setting `mode = "project"` in `[epsmat]` performs this contraction one $\bq$ at a time across all ranks and writes the projected $W$ into a copy of a LORRAX restart bundle in `<output_dir>/tmp/` (along with `<output_dir>/epsmat_project.json`), leaving both BerkeleyGW's files and the parent bundle untouched. The parent LORRAX run does not even need to compute screening: a quick Hartree–Fock run (`[gw] frequency_dependence = "hf"`, `write_restart_tensors = true`, `write_zeta = true`) fits $\zeta$, writes `tmp/zeta.h5`, and builds $V$, which is all the projection requires.

```toml
[epsmat]
mode           = "project"
source_restart = "../lorrax_x"
output_dir     = "."
bgw_reference  = "../bgw/epsilon"    # directory containing eps0mat.h5 and epsmat.h5
```

```bash
lorrax gw -i lorrax.toml       # in ../lorrax_x: frequency_dependence = "hf", write_zeta = true
lorrax epsmat -i lorrax.toml   # here: projects BerkeleyGW W into tmp/
lorrax gw -i lorrax.toml       # here: restart = true, [expert] screening_source = "bgw_epsmat"
lorrax bse -i lorrax.toml      # optional: BSE on BerkeleyGW static W(0)
```

In the third step, restarting GW with `restart = true` and `[expert] screening_source = "bgw_epsmat"` evaluates $\Sigma$ directly on BerkeleyGW's screening. With `frequency_dependence = "gn_ppm"`, LORRAX fits its plasmon pole to BerkeleyGW's $W(0)$ and $W(i\omega_p)$ from `frequency_dependence 3`. With `frequency_dependence = "cohsex"` or in the BSE, it uses static $W(0)$ from either `frequency_dependence 0` or `3`; full-frequency BerkeleyGW files (`frequency_dependence 2`) are not supported.

The silicon test below (Si 4 × 4 × 4 with spin–orbit coupling, 28 bands, $N_\mu = 960$, shared `WFN.h5`, 4 GPUs) shows the agreement achieved across the two codes:

| Benchmark | Measured result |
|---|---|
| Projected BerkeleyGW $W^c(0)$ vs LORRAX $W^c(0)$ ($\bq \ne 0$) | $3\times10^{-6}$ to $8\times10^{-6}$ relative difference |
| Export → import round-trip | $10^{-15}$ at direct $\bq$, $10^{-12}$ at symmetry-mapped $\bq$ |
| GN-PPM $\Sigma^c$ on BerkeleyGW $W$ vs LORRAX $W$ (128 states) | 0.66 meV mean, 0.78 meV max |
| COHSEX $\Sigma$ (same comparison) | 0.70 meV mean, 0.82 meV max |
| Lowest 4 BSE excitons (same comparison) | $< 10^{-5}$ eV |
| Conversion wall time (8 $\bq$, two frequencies) | 28 s including startup |

### Common questions {: #import-questions }

**Why run LORRAX on BerkeleyGW's $W$?** Two situations come up most often: isolating code-to-code comparisons so any remaining difference in quasiparticle or exciton energies comes solely from $\Sigma$ or the BSE, and reusing an already-converged BerkeleyGW `epsilon.x` calculation without recomputing $\chi^0$.

**Does BerkeleyGW's $\bq$-list have to match LORRAX's?** No. The irreducible $\bq$-list written by `kgrid.x` for the shared `WFN.h5` works directly. LORRAX matches each stored $\bq$ either up to a reciprocal lattice vector or through a crystal symmetry operation (including fractional-translation phases), and stops with a list of missing points if any $\bq$ cannot be reached.

**What has to match between the two runs?** Both codes must share `WFN.h5`, the $\bk$-grid, and the Coulomb truncation (`coulomb_truncation = "none"` for bulk without truncation, or `"slab"` for BerkeleyGW's `cell_slab_truncation`). BerkeleyGW's `epsilon_cutoff` must not exceed LORRAX's `bare_coulomb_cutoff` (and if you are comparing LORRAX's own RPA screening directly against a truncated `epsilon_cutoff` BerkeleyGW reference, match `[gw] screened_coulomb_cutoff` to `epsilon_cutoff`). For `gn_ppm`, `ppm_omega_p` (default 2 Ry in both codes) must match the imaginary frequency stored in BerkeleyGW's files.

**How is $\bq \to 0$ handled?** For $\Sigma$, LORRAX reads $\varepsilon^{-1}_{00}(\bq_0)$ from `eps0mat.h5` at each frequency and averages the resulting $W$ over the $\Gamma$ mini-BZ, matching `sigma.x`. The BSE retains the stored head from the LORRAX bundle.

**Will quasiparticle energies then match `sigma.x` exactly?** Closer, though not identically, because the two codes still differ in frequency broadening and the ISDF representation of pair densities. In the silicon test above, $\Sigma^c$ near the gap (bands 7–10) differed from `sigma.x` by 8.1 meV on average using BerkeleyGW's $W$, compared to 8.7 meV using LORRAX's own $W$.

**How much does projection cost, and how do I verify it?** Far less than computing $\chi^0$ and solving Dyson's equation: each $\bq$ and frequency needs only dense products between $N_\mu$ and BerkeleyGW's $\bG$-vector count plus a passivity check confirming that screening only reduces the bare interaction (0.15 GiB per GPU in the silicon test). Inspect `<output_dir>/epsmat_project.json` to see each $\bq$'s symmetry mapping, passivity verdict, and relative $W^c$ differences whenever the parent run also computed $W(0)$. Differences near $10^{-5}$ at $\bq \ne 0$ are typical, while $\Gamma$ differs by a few percent because BerkeleyGW folds head–wing coupling into its $\Gamma$ matrix.

The projection halts with an error if `eps0mat.h5` is missing or incomplete, if the cell, $\bk$-grid, or Coulomb truncation disagrees, if BerkeleyGW's `frequency_dependence` is neither `0` nor `3`, if a $\bq$-point cannot be mapped, if BerkeleyGW's $\bG$-vectors exceed LORRAX's Coulomb cutoff, or if any projected matrix fails passivity. Restarting GW with `[expert] screening_source = "bgw_epsmat"` requires `restart = true`, one-shot `"cohsex"` or `"gn_ppm"`, RPA screening, non-4c relativity, matching `ppm_omega_p`, and time-reversal symmetry for `"gn_ppm"`.

## BSE kernel {: #bsemat }

Configure the kernel export directly in a `[bsemat]` table of `lorrax.toml`, or pass the equivalent flags on the command line (requires `tmp/zeta.h5`; see the backfill recipe above if it was not written during GW):

```toml
[bsemat]
wfn_co   = "WFN_co.h5"            # full-grid coarse WFN (required if --wfn-co omitted)
gauge    = "map"                  # "map" (default) or "identity" (or list for multi-export)
q0_body  = "head-less"            # "head-less" (default) or "dipole"
mu_small = "off"                  # "off" (default), integer, "kx", or "auto"
output   = "bsemat.h5"            # alias: out
```

```bash
lorrax bsemat -i lorrax.toml
# or with CLI overrides: lorrax bsemat -i lorrax.toml --wfn-co WFN_co.h5 -o bsemat.h5
```

This utility exports the coarse-grid static RPA direct and exchange kernels in BerkeleyGW 4.0 `bsemat.h5` layout, ready to be read by `absorption.x` in place of `kernel.x`. Like `lorrax epsmat`, it streams `V_qmunu` and `W0_qmunu` strictly one irreducible $\bq$ at a time ($N_q^0$ device and host memory scaling) across the head split, optional `--mu-small` downfolding (spilling compressed $W_S$ to rank-local scratch when large), and direct-kernel row assembly, then atomically writes `<stem>.json` (or `--summary`) with per-stage timings.

The `[bsemat]` table inherits `nval`/`ncond` (aliases `number_val_bands`/`number_cond_bands`), `extended_kernel` (all band blocks for full-BSE `absorption.x`), and `exciton_q_shift` (`[Qflag, Qx, Qy, Qz]`, default `[1, 0, 0, 0]`, finite exciton momentum $-(Q_x, Q_y, Q_z)$) from `[bse]` unless overridden in `[bsemat]`. Settings resolve with strict precedence **CLI > `[bsemat]` > `[bse]`**.

| `[bsemat]` key / CLI flag | Meaning |
|---|---|
| `wfn_co` / `--wfn-co` | **Required.** Unreduced full-grid coarse wavefunction file (`no_symmetries_coarse_grid`) whose $\bk$-order and gauge `absorption.x` uses. |
| `bgw_eps` / `--bgw-eps` | Optional `epsmat.h5` matching `kernel.x`'s $\bq = 0$ head assignment at zone-boundary ties. |
| `gauge` / `--gauge` (`--no-gauge-map`) | `map` (default) rotates into the gauge of `WFN_co.h5`; `identity` keeps LORRAX's Bloch gauge. |
| `q0_body`, `q0_vector` / `--q0-body`, `--q0-vector` | `head-less` (default) omits the body, while `dipole` adds the 3D $\bq_0$ body from stored wings for bulk crystals. Set `q0_vector` to override `eps0mat.h5`. |
| `mu_small`, `downfold_rcond` / `--mu-small`, `--downfold-rcond` | Optional on-the-fly basis compression (`off`, integer, `kx`, or `auto`) with relative eigenvalue cutoff default `1e-8`. |
| `wfnq_co`, `output` (`out`), `summary` / `--wfnq-co`, `-o`, `--summary` | `wfnq_co` is required when `Qflag == 0`; `output` sets the `.h5` path (default `bsemat.h5`); `summary` sets the atomic JSON receipt path (default `<stem>.json`). |
| `nval`, `ncond`, `extended_kernel`, `exciton_q_shift` | Optional `[bsemat]` overrides of the inherited `[bse]` kernel settings. |

Supplying a list in `[bsemat]` or multiple values to `--gauge`, `--q0-body`, or `--mu-small` writes one tagged file per combination (`<stem>_<tag><ext>` using tags `map`/`nomap`, `q0hl`/`q0dip`, and `mu<value>`) from a single load of the restart bundle.

!!! warning
    `lorrax bsemat` stops with an error if `tmp/zeta.h5` is absent, on ladder screening (`bse_screening_diagrams = "w_bse"`), on `--q0-body dipole` for 2D slabs, or on finite $\bQ \ne 0$ combined with `extended_kernel = true` or `--mu-small`. It also disallows 3D bulk runs with `mc_average_vcoul_body = true`, though 2D slabs with that option are accepted.

## Shared conventions {: #interop }

Both codes must share the same `WFN.h5`, and BerkeleyGW's coarse grid for `bsemat.h5` must be the explicit, unreduced `WFN_co.h5` passed to `--wfn-co`. Exported `epsmat.h5` files contain static ($\omega = 0$) screening suitable for BerkeleyGW's plasmon-pole `sigma.x` and static BSE kernels, not full-frequency `sigma.x`. Because `lorrax epsmat` checks its $V$ reconstruction against the stored $V$ to $10^{-9}$, GW runs using `use_bgw_vcoul` or a nonzero `mc_average_placement` cannot be exported, and `lorrax bsemat` likewise disallows 3D bulk runs with `mc_average_vcoul_body = true`. Two-component spinor wavefunctions are fully supported in both directions with bands counted as spinor bands; see [`examples/Si_soc`](https://github.com/jackmcarthur/lorrax/tree/main/examples/Si_soc) for a worked comparison of LORRAX and BerkeleyGW on the same mean field.
