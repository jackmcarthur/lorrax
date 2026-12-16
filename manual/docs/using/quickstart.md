# Quickstart

`lorrax.in` End-to-end GW, bands, and BSE on Perlmutter from a single `WFN.h5`.
{: .page-summary }

Work in a `$PSCRATCH` directory containing a converged Quantum ESPRESSO `prefix.save/` (unshifted coarse GW $\bk$-grid with empty bands) and matching `*.upf` files. Only a single `WFN.h5` is needed—no shifted `WFNq`, fine `WFN_fi`, or $\bk$-path wavefunctions are required—and one `lorrax.in` deck drives every step.

## 1. Load and launch {: #launch }

On Perlmutter (`m4598` access), load the shared module:

```bash
module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
module load lorrax/1.0
```

Run `lorrax qe2wfn` and `lorrax doctor` on a login node; launch compute steps directly with `srun`:

```bash
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw
```

No wrapper scripts or manual environment variables are needed: `lorrax` binds one GPU per rank, sets `MPICH_GPU_SUPPORT_ENABLED=0`, configures thread affinity, and unpacks its node-local runtime image automatically. Launch on a **square number of GPUs** ($P = 1, 4, 9, 16, 25, \dots$, i.e. 1, 4, 9, … four-GPU Perlmutter nodes). Other clusters: [Installation](installation.md#routes).

## 2. Minimal `lorrax.in` {: #deck }

```toml
[system]
coulomb_truncation = "none"         # "none" (3D) or "slab" (2D)
kgrid              = [4, 4, 4]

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
nval               = 4
ncond              = 4
number_eigenvalues = 20
kgrid_fine         = [12, 12, 12]
energy_resolution  = 0.1

# Optional for large BSEs (-> downfold/tmp/interactions.h5, downfold/lorrax.in):
# [downfold]
# output_restart = "downfold"
# n_points       = "auto"
```

With no extra flags, `lorrax gw` runs to **5 meV ISDF accuracy** (`eqp_tolerance = 5.0`), includes the full $\bq \to 0$ head correction, applies band extrapolation to the complete Coulomb-hole sum limit, screens at the bare Coulomb cutoff at no extra cost, auto-sizes `sigma_omega_range` to the requested QP bands $\pm 2$ eV, and skips writing `tmp/zeta.h5`.

- **`broadening` and `sigma_omega_range`:** The width of `sigma_omega_range` divided by `broadening` controls real-axis $\Sigma$ cost; leave `broadening = 0.25` eV unless you need sharper spectral features.
- **`nval` and `ncond`:** Omitting `nval` selects all valence bands; setting a smaller `nval` skips deep semicore separated by $\ge 3$ eV. For H-transform `bands` and fine-grid `bse`, keep all remaining valence bands plus $\ge 4$ protecting conduction bands above `[bse] ncond`.
- **`restart = "do_preprocessing"`:** Builds missing `interp_points.dat` and `onebody.h5` inline before GW.

## 3. Run the workflow {: #workflow }

Convert `*.save/` on a login node, then run inside your GPU allocation:

```bash
lorrax qe2wfn                                             # login node -> WFN.h5 + data-file-schema.xml
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw                # -> eqp0.dat, eqp1.dat, sigma_mnk.h5, tmp/interactions.h5
srun -N 1 -n 4 --gpus-per-node=4 lorrax bands             # -> bandstructure.dat
srun -N 1 -n 4 --gpus-per-node=4 lorrax bse               # -> eigenvalues_b*.dat, absorption_b*_eh.dat
srun -N 1 -n 4 --gpus-per-node=4 lorrax exciton-bands     # finite-Q dispersion (after adding [bse] qpath)
```

Every subcommand auto-discovers `lorrax.in` and reads `tmp/interactions.h5`. Because GW represents $W$ for hundreds of bands while BSE only spans a handful of valence and conduction bands, run `srun -N 1 -n 4 --gpus-per-node=4 lorrax downfold` before large fine-grid BSEs (writing `downfold/tmp/interactions.h5` and `downfold/lorrax.in`), then run `srun -N 1 -n 4 --gpus-per-node=4 lorrax bse` inside `downfold/`. For BerkeleyGW export (`lorrax epsmat`, `lorrax bsemat`), set `[gw] write_zeta = true`.

## 4. Sizing GPU memory {: #memory }

Inverting $\varepsilon_\bq$ distributes $N_\mu \times N_\mu$ `complex128` matrices ($16 N_\mu^2$ bytes each) across all $P$ GPUs. At `eqp_tolerance = 5.0` (5 meV), expect $N_\mu \approx 5 N_b$ for scalar wavefunctions or $\sim 3 N_b$ for two-component SOC. Automatic three-tier GPU → host → disk streaming keeps device memory scaling as $N_q^0$: finer $\bk$-grids add runtime and scratch disk rather than GPU HBM pressure. See [Running on clusters](clusters.md) and the [MoS₂ SOC tutorial](../tutorials/mos2-soc.md).
