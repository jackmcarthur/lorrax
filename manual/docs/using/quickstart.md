# Quickstart

`lorrax.in` End-to-end GW, bands, and BSE on Perlmutter from a single `WFN.h5`.
{: .page-summary }

Work in a `$PSCRATCH` directory containing a converged Quantum ESPRESSO `prefix.save/` (standard unshifted `K_POINTS automatic` coarse GW $\bk$-grid with full symmetries—unlike BerkeleyGW, LORRAX uses time-reversal symmetry natively, so never use `kgrid.x`, `nosym`, or `noinv`—and spare empty bands) and the exact **norm-conserving `*.upf` pseudopotentials** (symlinks or `[system] pseudo_dir` are fine). Standard `pw2bgw.x` + `wfn2hdf.x` produces a `WFN.h5` that works directly (just keep `data-file-schema.xml` beside it); optionally, [`lorrax qe2wfn`](../utilities/qe2wfn.md) offers a faster, simpler single-step alternative that converts `prefix.save/` directly to `WFN.h5` and copies `data-file-schema.xml` automatically. No `WFNq`, `WFN_fi`, `vxc.dat`, or $\bk$-path wavefunctions are needed (see [QE requirements](../utilities/qe2wfn.md#dft-requirements) for symmetries, UPFs, magnets, and metals, or [For BerkeleyGW users](berkeleygw-users.md) if migrating from BerkeleyGW).

## 1. Load and launch {: #launch }

On Perlmutter (`m4598` access), load the shared module:

```bash
module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
module load lorrax
```

Run `lorrax qe2wfn` on a login node; launch compute steps directly with `srun` on a **square number of GPUs** ($P = 1, 4, 9, 16, 25, \dots$, i.e. 1, 4, 9, … four-GPU Perlmutter nodes):

```bash
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw
```

See [Running on clusters](clusters.md) for Slurm scripts and GPU sizing, or [Installation](installation.md#routes) for other machines.

## 2. Minimal `lorrax.in` {: #deck }

```toml
[system]
pseudo_dir         = "."            # UPFs needed for kinetic, ionic, and dipole matrix elements (symlinks fine)
coulomb_truncation = "none"         # "none" (3D) or "slab" (2D)
kgrid              = [4, 4, 4]

[qe2wfn]                            # optional: faster, simpler alternative to pw2bgw.x + wfn2hdf.x
save_dir = "Si.save"                # omit this table if using WFN.h5 from pw2bgw.x + wfn2hdf.x

[gw]
calculation          = "g0w0"       # or "qsgw"
frequency_dependence = "tangential" # "gn_ppm" default on insulators
restart              = "do_preprocessing"
number_bands         = 52           # >= 1 spare band in WFN.h5
nval                 = 4
ncond                = 8
broadening           = 0.25         # eV

[bands]
kpath        = [[0.5, 0.5, 0.5, "L"], [0, 0, 0, "G"], [0.5, 0, 0.5, "X"]]
kpath_points = 20

[bse]
nval                     = 4
ncond                    = 4
number_cond_bands_coarse = 8        # >= ncond + 4 protecting bands (~2+ eV above ncond)
kgrid_fine               = [12, 12, 12]
# kshift_fine            = [0.47, 0.37, 0.31]  # optional fine-grid shift (omit for exciton-bands)
number_eigenvalues       = 20
write_eigenvectors       = -1       # write all converged states
energy_resolution        = 0.1      # broadening in eV

# Optional for large BSEs (-> downfold/tmp/interactions.h5, downfold/lorrax.in):
# [downfold]
# output_restart = "downfold"
# n_points       = "auto"
```

Defaults target 5 meV ISDF accuracy (`eqp_tolerance = 5.0`) with full $\bq \to 0$ head correction, band extrapolation, auto-sized `sigma_omega_range`, and no `tmp/zeta.h5` ([GW keywords](../drivers/gw/keywords.md), [BSE driver](../drivers/bse/index.md)).

- **`broadening` and `sigma_omega_range`:** The width of `sigma_omega_range` divided by `broadening` controls real-axis $\Sigma$ cost; leave `broadening = 0.25` eV unless you need sharper spectral features.
- **`nval` and `ncond`:** Omitting `nval` selects all valence bands; setting a smaller `nval` skips deep semicore separated by $\ge 3$ eV. For H-transform [`lorrax bands`](../utilities/bands.md#window) and fine-grid `lorrax bse`, keep all valence bands plus a couple eV of protecting conduction bands (`>= 4` bands above `[bse] ncond`) so the smooth upper filter roll-off stays well above the target window.
- **`restart = "do_preprocessing"`:** Builds missing `interp_points.dat` and `onebody.h5` inline before GW (reading your `*.upf` files from `pseudo_dir`).

## 3. Run the workflow {: #workflow }

Convert `*.save/` on a login node (using optional `lorrax qe2wfn`, or standard `pw2bgw.x` + `wfn2hdf.x`), then run inside your GPU allocation:

```bash
lorrax qe2wfn                                             # optional (or use pw2bgw.x + wfn2hdf.x) -> WFN.h5
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw                # -> eqp0.dat, eqp1.dat, sigma_mnk.h5, tmp/interactions.h5
srun -N 1 -n 4 --gpus-per-node=4 lorrax bands             # -> bandstructure.dat
srun -N 1 -n 4 --gpus-per-node=4 lorrax bse               # -> eigenvalues_b*.dat, absorption_b*_eh.dat
srun -N 1 -n 4 --gpus-per-node=4 lorrax exciton-bands     # finite-Q dispersion (after adding [bse] qpath)
```

Every subcommand auto-discovers `lorrax.in` and reads `tmp/interactions.h5`. Because GW represents $W$ for hundreds of bands while BSE only spans a handful of valence and conduction bands, run `srun -N 1 -n 4 --gpus-per-node=4 lorrax downfold` before large fine-grid BSEs (writing `downfold/tmp/interactions.h5` and `downfold/lorrax.in`), then run `srun -N 1 -n 4 --gpus-per-node=4 lorrax bse` inside `downfold/`. For BerkeleyGW export (`lorrax epsmat`, `lorrax bsemat`), set `[gw] write_zeta = true`.

## 4. Sizing GPU memory {: #memory }

Inverting $\varepsilon_\bq$ distributes $N_\mu \times N_\mu$ `complex128` matrices ($16 N_\mu^2$ bytes each) across all $P$ GPUs. At `eqp_tolerance = 5.0` (5 meV), expect $N_\mu \approx 5 N_b$ for scalar wavefunctions or $\sim 3 N_b$ for two-component SOC. Automatic three-tier GPU → host → disk streaming keeps GW device memory scaling as $N_q^0$: finer $\bk$-grids add runtime and scratch disk rather than GPU HBM pressure. Unlike GW, `lorrax bse` keeps real `float64` $W_\bR$ GPU-resident across the fine mesh ($8 N_k^{\mathrm{fi}} N_{\mu_S}^2 / P$ bytes/GPU), so run `lorrax downfold` before large fine-grid BSEs ([BSE memory sizing](../drivers/bse/index.md#memory)). See [Running on clusters](clusters.md), the [MoS₂ SOC tutorial](../tutorials/mos2-soc.md), and the short [metals, HSE06, and QSGW examples](../tutorials/recipes.md).
