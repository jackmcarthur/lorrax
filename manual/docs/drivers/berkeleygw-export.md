# BerkeleyGW export and import

Convert LORRAX ISDF interactions to BerkeleyGW 4.0 HDF5 (`eps0mat.h5`, `epsmat.h5`, `bsemat.h5`), or project BerkeleyGW screening into LORRAX for $\Sigma$ and BSE.
{: .page-summary }

LORRAX stores interactions in the ISDF basis (`tmp/interactions.h5`); BerkeleyGW uses plane waves. `lorrax epsmat` and `lorrax bsemat` convert between them on a shared `WFN.h5`. Both auto-discover `-i lorrax.in`, stream one irreducible $\bq$ at a time ($N_q^0$ memory), and accept `--summary <path>` for an optional JSON receipt.

| Command | User / BerkeleyGW outputs | Internal cache outputs | Consumed by |
|---|---|---|---|
| `lorrax epsmat` (`export`) | `eps0mat.h5`, `epsmat.h5`, `epsmat.out` | — | BerkeleyGW `sigma.x`, `kernel.x` |
| `lorrax epsmat` (`project`) | `epsmat.out` | `<output_dir>/tmp/interactions.h5`, symlinked `tmp/zeta.h5` | [`lorrax gw`](gw/index.md), [`lorrax bse`](bse/index.md) |
| `lorrax bsemat` | `bsemat.h5`, `bsemat.out` | — | BerkeleyGW `absorption.x` |

!!! important "`tmp/zeta.h5` is required for plane-wave export"
    LORRAX 1.0 sets `[gw] write_zeta = false` by default because no LORRAX driver needs `tmp/zeta.h5`. Plane-wave BerkeleyGW exports require it. If a finished GW run skipped it, backfill `tmp/zeta.h5` in the same directory without recomputing $\chi^0$ or touching $W(0)$:
    ```toml
    [gw]
    restart              = true
    write_zeta           = true
    frequency_dependence = "hf"   # does Sigma_x only, very fast
    ```
    Run `srun -N 1 -n 4 --gpus-per-node=4 lorrax gw` once to write `tmp/zeta.h5` without touching $W(0)$ in `tmp/interactions.h5` (back up `eqp1.dat` and `sigma_diag.dat` first, or run this after `bands`/`bse`, because the HF pass overwrites those eigenvalue tables with $\Sigma^x$-only energies).

## Inverse dielectric matrix {: #epsmat }

Add `[epsmat]` to `lorrax.in` and run `srun -N 1 -n 4 --gpus-per-node=4 lorrax epsmat`. Inside a unified `lorrax.in`, `source_restart` defaults to `"."` and `parent_input_file` defaults to `lorrax.in`:

```toml
[epsmat]
mode       = "export"          # "export" (default) or "project"
output_dir = "eps"
# optional: source_restart, epsmat_ecut, q0_vector, bgw_reference
```

With $Z_{\bG\mu} = \tilde\zeta_{\bq\mu}(\bG)$ and $v_\bq(\bG) = v(\bq + \bG)/\Omega_{\mathrm{cell}}$, the exported static matrix is

$$
\varepsilon^{-1}_{\bG\bG'} - \delta_{\bG\bG'} = v_\bq(\bG)\left[Z\,\chi^{\mu}Z^\dagger\right]_{\bG\bG'}, \qquad
\chi^{\mu} = V^{+}(W - V)V^{+}.
$$

This recovers the GW run's exact plane-wave RPA $\varepsilon^{-1}$ within the span of $\zeta$. Setting `epsmat_ecut` (Ry; `0` keeps the full sphere) extracts the $|\bq+\bG|^2 \le E_\varepsilon$ sub-block of the full-sphere $\varepsilon^{-1}$. To truncate LORRAX's own RPA Dyson equation to match BerkeleyGW's `epsilon_cutoff`, set `[gw] screened_coulomb_cutoff` during GW. `q0_vector` (default `[0.001, 0, 0]`) sets $\bq_0$; `bgw_reference` adopts BerkeleyGW's $\bq$-list, $\bq_0$, cutoffs, and $\bG$-order. Run `lorrax epsmat --print-schema` for all keys.

## Importing BerkeleyGW screening {: #import }

Setting `mode = "project"` contracts BerkeleyGW's $\varepsilon^{-1}_\bq(\bG,\bG')$ (`eps0mat.h5` + `epsmat.h5`) with $\tilde\zeta_{\bq\mu}(\bG)$:

$$
W_\bq(\mu,\nu) = V_\bq(\mu,\nu) + \sum_{\bG\bG'} \tilde\zeta^{\,*}_{\bq\mu}(\bG)\,\big[\varepsilon^{-1}_\bq(\bG,\bG') - \delta_{\bG\bG'}\big]\,v_\bq(\bG')\,\tilde\zeta_{\bq\nu}(\bG').
$$

Supported BerkeleyGW `frequency_dependence` modes: static (`0`) and GN-PPM (`3`, carrying both static `W0_qmunu` and probe `Wp_qmunu`), plus **static $\omega = 0$ extraction** from HL-PPM (`1`) and full-frequency (`2`) files for BSE/COHSEX. At $\Gamma$, projection automatically resolves the head, $\bG = 0$ wings, and long-range `W0_lr` channels across four pathways (`head_mode = "auto" | "insulator" | "metal"`):

- **3D bulk insulators (`bulk_3d`):** populates `vhead`, `whead = vc0 * epsinv_00(q0, 0)`, `S_cart_head`, unfolded $\Gamma$ wings (`head_wing_L/R`), and 1-channel `W0_lr` for fine-grid `kgrid_fine` `srlr` BSE (verified within **+0.67 meV** of BerkeleyGW 4.0 `absorption.x` on 4×4×4 Si SOC).
- **2D slabs (`slab_2d` and NNS `slab_2d_nns`):** fits in-plane $\alpha_{2\mathrm{D}}$ (or reads NNS `subweights` / `subweights.dat` when `subsample = 1`), populates `whead`, wings, and $2 n_z + 1$ slab `W0_lr` channels, and $\pm\bq_0$-symmetrizes $W_c(\Gamma)$ for non-centrosymmetric crystals (verified within **+1.9 meV**, bright–dark/SOC splittings within **0.04 meV**, of BerkeleyGW 4.0 on 3×3×1 MoS₂ SOC).
- **3D metals (`metal_3d_q0_zero` / `metal_3d_tf`):** preserves the finite $\bG = 0$ head/wings directly in `W0_qmunu[Gamma]` when $\bq_0 = 0$ (or fits Thomas–Fermi $\kappa_{\mathrm{TF}}^2$ for finite $\bq_0$).

Run a quick HF job (`frequency_dependence = "hf"` — does $\Sigma^x$ only, very fast — with `write_zeta = true`) for $V$ and `tmp/zeta.h5` (plus `lorrax onebody -i lorrax.in --components kin_ion,dipole` if running `lorrax bse` for optical dipoles), then project into a new directory. The projection `lorrax.in` must either include `[system]`/`[gw]` (copied from the parent deck, needed for the follow-up `lorrax gw` run) or set `parent_input_file = "../lorrax_hf/lorrax.in"` so `lorrax epsmat` does not refuse with `epsmat_required_key`:

```toml
[epsmat]
mode              = "project"
source_restart    = "../lorrax_hf"
parent_input_file = "../lorrax_hf/lorrax.in"   # omit if [system]/[gw] are copied into this file
output_dir        = "."
bgw_reference     = "../bgw/epsilon"
```

```bash
srun -N 1 -n 4 --gpus-per-node=4 lorrax epsmat   # writes projected W, whead, wings, W0_lr into ./tmp/
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw       # restart = true, [expert] screening_source = "bgw_epsmat"
srun -N 1 -n 4 --gpus-per-node=4 lorrax bse      # coarse or fine-grid (srlr) BSE on projected W(0)
```

Projection writes an automatic internal cache at `<output_dir>/tmp/interactions.h5` (populated with projected static `W0_qmunu`, optional GN-PPM `Wp_qmunu`, `vhead`/`whead`/`S_cart_head`, $\Gamma$ wings, `W0_lr`, and `bgw_epsinv_head`) alongside a symlinked `<output_dir>/tmp/zeta.h5` and `epsmat.out`—do not edit `<output_dir>/tmp/` manually. Downstream `lorrax gw` (`[expert] screening_source = "bgw_epsmat"`) and `lorrax bse` (including direct consumption of BerkeleyGW `eqp1.dat` files starting at `band_index_min > 1`) read it directly; BerkeleyGW's $\bq$-list maps automatically via crystal symmetry.

## BSE kernel {: #bsemat }

`lorrax bsemat` writes coarse-grid static RPA kernels to BerkeleyGW 4.0 `bsemat.h5` for `absorption.x`, reading `tmp/interactions.h5` and `tmp/zeta.h5` from the `-i lorrax.in` directory:

```toml
[bsemat]
wfn_co = "WFN_co.h5"   # unreduced full-grid coarse WFN (required)
nval   = 8             # inherits [bse] nval, ncond, extended_kernel, exciton_q
ncond  = 8
output = "bsemat.h5"   # alias: out; writes bsemat.out beside it
```

```bash
srun -N 1 -n 4 --gpus-per-node=4 lorrax bsemat   # optional: --summary bsemat.json
```

Precedence is **CLI > `[bsemat]` > `[bse]`**. Other `[bsemat]` keys (and matching CLI flags): `exciton_q` (`[Qx, Qy, Qz]`, plus `wfnq_co` for off-grid $\bQ$), `extended_kernel`, `bgw_eps`, `gauge` (`"map"` or `"identity"`), `q0_body` (`"head-less"` or `"dipole"`), and `mu_small` (`"off"`, integer, `"<N>x"`, `"auto"`). Multi-value lists write tagged files from one load.

**Exported BerkeleyGW 4.0 HDF5 layouts.**
`eps0mat.h5` and `epsmat.h5` contain verbatim `mf_header`, `eps_header/{gspace,qpoints,freqs,params}`, `mats/matrix-diagonal`, and `mats/matrix` (`(nq, nmatrix, nfreq, nmtx_max, nmtx_max, 2)` `float64` Re/Im) following BerkeleyGW's transpose convention `[..., a, b, :]` $= \varepsilon^{-1}_\bq(\bG_b, \bG_a)$ (read by `sigma.x` and `kernel.x`).
`bsemat.h5` contains verbatim `mf_header`, `bse_header/{params,bands,kpoints}`, and `mats/{head,wing,body,exchange}` (`(nk*ns, nk*ns, n2b, n2b, n1b, n1b, 2)` `float64` Re/Im, with valence index `iv` counted down from the VBM; dimensionless head and bohr² wing/body/exchange, read by `absorption.x`).

## Constraints {: #interop }

Both codes must share `WFN.h5`, $\bk$-grid, and Coulomb truncation (`"none"` or `"slab"`). Two-component spinors work both ways ([`examples/Si_soc`](https://github.com/jackmcarthur/lorrax/tree/main/examples/Si_soc)). Exported `epsmat.h5` is static only. `lorrax epsmat` refuses `use_bgw_vcoul = true` and `mc_average_placement != "off"`. `lorrax bsemat` refuses missing `tmp/zeta.h5`, ladder screening (`w_bse`), 2D `q0_body = "dipole"`, 3D `mc_average_vcoul_body = true`, and $\bQ \ne 0$ with `extended_kernel` or `mu_small`.
