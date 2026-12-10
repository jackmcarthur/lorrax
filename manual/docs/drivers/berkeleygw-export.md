# BerkeleyGW export and import

Convert finished LORRAX ISDF interactions into BerkeleyGW 4.0 HDF5 files (`eps0mat.h5`, `epsmat.h5`, `bsemat.h5`), or project BerkeleyGW screening into LORRAX for $\Sigma$ and BSE.
{: .page-summary }

Both codes share the same `WFN.h5`. Two CLI tools bridge LORRAX's ISDF basis ($V_\bq(\mu,\nu)$, $W_\bq(\mu,\nu;0)$, $\zeta_{\bq\mu}$) and BerkeleyGW's plane-wave files; both parse CLI flags before starting JAX/MPI and log timing summaries to stdout (no `.out` report file).

| CLI | Writes | Read by |
|---|---|---|
| `python -m gw.epsmat_cli -i lorrax.toml` | `eps0mat.h5`, `epsmat.h5` (or projected bundle in `mode = "project"`) + JSON receipt | `sigma.x`, `kernel.x` (or LORRAX GW/BSE) |
| `python -m bse.bsemat_cli -i lorrax.toml --wfn-co WFN_co.h5` | `bsemat.h5` + `<stem>.json` summary | `absorption.x` |

## Inverse dielectric matrix {: #epsmat }

Add `[epsmat]` to `lorrax.toml` (`parent_input_file` auto-inherits when `[system]`/`[gw]` exist; `source_restart` and `output_dir` are always required; standalone `[epsmat]` INI files also work):

```toml
[epsmat]
source_restart = "../gw"          # finished GW directory or .h5 path
output_dir     = "eps"            # optional: epsmat_ecut, q0_vector, files
```

```bash
python -m gw.epsmat_cli -i lorrax.toml
```

With $Z_{\bG\mu} = \tilde\zeta_{\bq\mu}(\bG)$ and $v_\bq(\bG) = v(\bq+\bG)/\Omega_{\mathrm{cell}}$, this writes static complex BerkeleyGW 4.0 matrices (BerkeleyGW $\bG$-order) and `<output_dir>/epsmat_export.json` — the exact plane-wave RPA $\varepsilon^{-1}$ of LORRAX's ISDF polarizability (rank $\le N_\mu$ per $\bq$; $\varepsilon^{-1} = 1$ outside $\mathrm{span}\,\zeta$):

$$
\varepsilon^{-1}_{\bG\bG'}-\delta_{\bG\bG'}=v_\bq(\bG)\left[Z\,\chi^{\mu}Z^\dagger\right]_{\bG\bG'},\qquad
\chi^{\mu}=V^{+}\,(W-V)\,V^{+}
$$

- **`epsmat_ecut` (Ry):** cuts $|\bq+\bG|^2 \le E_\varepsilon$ (`0` = full sphere), writing the leading sub-block of the full inverse.
- **`bgw_reference` & $\bq \to 0$:** optional reference BGW directory for $\bq$-list/$\bq_0$/$\bG$-order verification; head and wings come from `S_cart_head` and dipole wings (`q0_head = "s_tensor"`, `q0_wings = "dipole"`). Run `python -m gw.epsmat_cli --print-schema` for all keys.

## Running Σ or BSE on BerkeleyGW's W {: #import }

Setting `mode = "project"` in `[epsmat]` contracts BerkeleyGW's plane-wave $\varepsilon^{-1}_\bq(\bG,\bG')$ onto LORRAX's $\zeta_{\bq\mu}(\bG)$ one $\bq$ at a time across all ranks:

$$
W_\bq(\mu,\nu) = V_\bq(\mu,\nu) + \sum_{\bG\bG'} \tilde\zeta^{\,*}_{\bq\mu}(\bG)\,\big[\varepsilon^{-1}_\bq(\bG,\bG')-\delta_{\bG\bG'}\big]\,v_\bq(\bG')\,\tilde\zeta_{\bq\nu}(\bG')
$$

writing a copy of the restart bundle into `<output_dir>/tmp/` (plus `<output_dir>/epsmat_project.json`) without modifying BerkeleyGW's files or the parent bundle. The parent LORRAX run only needs $\zeta$ and $V$ (`[gw] frequency_dependence = "hf"`, `write_restart_tensors = true`):

```toml
[epsmat]
mode           = "project"
source_restart = "../lorrax_x"
output_dir     = "."
bgw_reference  = "../bgw/epsilon"    # directory containing eps0mat.h5 and epsmat.h5
```

```bash
python -m gw.gw_jax -i lorrax.toml       # in ../lorrax_x: frequency_dependence = "hf"
python -m gw.epsmat_cli -i lorrax.toml   # here: projects BerkeleyGW W into tmp/
python -m gw.gw_jax -i lorrax.toml       # here: restart = true, [expert] screening_source = "bgw_epsmat"
python -m bse.bse_jax -i lorrax.toml     # optional: BSE on BerkeleyGW static W(0)
```

With `[gw] frequency_dependence = "gn_ppm"`, LORRAX fits its plasmon pole to BerkeleyGW's $W(0)$ and $W(i\omega_p)$ (`frequency_dependence 3`); with `"cohsex"` or BSE, it uses static $W(0)$ (`frequency_dependence 0` or `3`). Full-frequency BGW files (`frequency_dependence 2`) are not supported.

Validation on Si 4×4×4 with SOC (28 bands, $N_\mu = 960$, 4 GPUs, shared `WFN.h5`):

| Benchmark | Measured agreement |
|---|---|
| Projected BGW $W^c(0)$ vs LORRAX $W^c(0)$ ($\bq \ne 0$) | $3\times10^{-6}$ to $8\times10^{-6}$ relative |
| Export → import round-trip | $10^{-15}$ (direct $\bq$), $10^{-12}$ (symmetry-mapped $\bq$) |
| GN-PPM / COHSEX $\Sigma^c$ (128 states) | 0.66 / 0.70 meV mean (0.78 / 0.82 meV max) |
| Lowest 4 BSE excitons | $< 10^{-5}$ eV (28 s conversion wall time) |

- **Symmetry & matching:** Irreducible `kgrid.x` $\bq$-lists work directly; LORRAX maps missing $\bq$ by crystal symmetry (including fractional-translation phases). `WFN.h5`, $\bk$-grid, `coulomb_truncation` (`"none"` vs `"slab"`), and `ppm_omega_p` (default 2 Ry) must match, and BGW's `epsilon_cutoff` must not exceed LORRAX's `bare_coulomb_cutoff`.
- **$\bq \to 0$ head:** $\Sigma$ uses BerkeleyGW's $\varepsilon^{-1}_{00}(\bq_0)$ averaged over the $\Gamma$ mini-BZ; BSE retains LORRAX's stored head.
- **Verification:** `epsmat_project.json` records per-$\bq$ symmetry mappings, relative $W^c$ differences, and passivity checks (screening may only reduce the bare interaction).

!!! warning
    Projection stops with an error if `eps0mat.h5` is missing or incomplete, cell/grid/truncation mismatches occur, BGW `frequency_dependence` is not `0` or `3`, any $\bq$ cannot be mapped, BGW $\bG$-vectors exceed LORRAX's Coulomb cutoff, or passivity fails. Restarting GW with `screening_source = "bgw_epsmat"` requires `restart = true`, one-shot `"cohsex"` or `"gn_ppm"`, `screening = "rpa"`, non-4c relativity, matching `ppm_omega_p`, and time-reversal symmetry for `"gn_ppm"`.

## BSE kernel {: #bsemat }

```bash
python -m bse.bsemat_cli -i lorrax.toml --wfn-co WFN_co.h5 -o bsemat.h5
```

Exports the coarse-grid static RPA direct and exchange kernels in BerkeleyGW 4.0 `bsemat.h5` layout (read by `absorption.x` in place of `kernel.x`), using `[bse] nval` and `ncond` (or `number_val_bands`/`number_cond_bands`), optional `extended_kernel = true` (all band blocks for non-TDA `absorption.x`), and optional `exciton_q_shift = [Qflag, Qx, Qy, Qz]` (default `[1, 0, 0, 0]`, exciton momentum $-(Q_x, Q_y, Q_z)$).

| Flag | Meaning |
|---|---|
| `--wfn-co` | **Required.** Explicit full-grid coarse WFN (`no_symmetries_coarse_grid`) whose $\bk$-order and gauge `absorption.x` uses. |
| `--bgw-eps` | Optional `epsmat.h5` fixing $\bq = 0$ head slot assignment at zone-boundary ties identically to `kernel.x`. |
| `--gauge` / `--no-gauge-map` | `map` (default: match `WFN_co.h5` gauge) or `identity` (LORRAX Bloch gauge). |
| `--q0-body`, `--q0-vector` | `head-less` (default) or `dipole` (adds 3D $\bq_0$ body from stored wings; 3D bulk only; `--q0-vector` overrides `eps0mat.h5`). |
| `--mu-small`, `--downfold-rcond` | Optional on-the-fly downfolding (`off`, int, `kx`, `auto`) with cutoff default `1e-8`. |
| `--wfnq-co`, `--summary` | `--wfnq-co` required iff `Qflag == 0`; `--summary` sets the JSON receipt path (default `<stem>.json`). |

Passing multiple values to `--gauge`, `--q0-body`, or `--mu-small` writes one tagged file per combination (`<stem>_<tag><ext>` with `map`/`nomap`, `q0hl`/`q0dip`, `mu<val>`) from a single load.

!!! warning
    `bsemat_cli` stops with an error on ladder screening (`bse_screening_diagrams = "w_bse"`), MPA restarts (`frequency_dependence = "mpa"`), 3D bulk runs with `mc_average_vcoul_body = true` (2D slabs are allowed), `--q0-body dipole` on 2D slabs, or finite $\bQ \ne 0$ combined with either `extended_kernel = true` or `--mu-small`.

## Interoperability summary {: #interop }

- **Shared mean field:** Both codes must read the same `WFN.h5`, with unreduced `WFN_co.h5` passed to `--wfn-co`.
- **Static screening only:** Exported $\varepsilon^{-1}$ is at $\omega = 0$ (supports BerkeleyGW plasmon-pole `sigma.x` and static BSE, not full-frequency `sigma.x`).
- **Coulomb consistency:** `epsmat_cli` verifies $V$ reconstruction to $10^{-9}$, so `use_bgw_vcoul` and `mc_average_placement != "off"` cannot be exported; `bsemat_cli` rejects 3D `mc_average_vcoul_body = true`.
- **Spinors:** Two-component SOC wavefunctions are fully supported. See [`examples/Si_soc`](https://github.com/jackmcarthur/lorrax/tree/main/examples/Si_soc) for a worked comparison.
