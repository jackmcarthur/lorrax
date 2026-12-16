# Quickstart

`lorrax.in` End-to-end GW, band-structure, and BSE workflow on Perlmutter from a single Quantum ESPRESSO `WFN.h5`.
{: .page-summary }

Work in a `$PSCRATCH` directory holding a converged Quantum ESPRESSO `prefix.save/` (unshifted GW $\bk$-grid with empty bands) and matching `*.upf` files. One TOML deck, `lorrax.in`, drives every step.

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

No wrapper scripts or manual environment variables are required: `lorrax` binds one GPU per rank, sets `MPICH_GPU_SUPPORT_ENABLED=0`, configures thread affinity, and restores its node-local runtime image. The sole topology constraint is a **square GPU mesh**, $P = p^2 \in \{1, 4, 9, 16, 25, \dots\}$ (1, 4, 9, … four-GPU Perlmutter nodes). Other clusters: [Installation](installation.md#routes).

## 2. Minimal `lorrax.in` {: #deck }

```toml
[system]
coulomb_truncation = "none"         # "none" (3D), "slab" (2D), "box" (0D)
kgrid              = [4, 4, 4]

[gw]
calculation          = "g0w0"             # or "qsgw"
frequency_dependence = "tangential"       # "gn_ppm" default on insulators
restart              = "do_preprocessing"
p_tolerance          = 5.0
number_bands         = 52                 # >= 1 spare band in WFN.h5
nval                 = 4
ncond                = 8
sigma_omega_range    = [-10.0, 10.0]      # eV rel. midgap/E_F
broadening           = 0.25

[bands]
kpath        = [[0.5, 0.5, 0.5, "L"], [0, 0, 0, "G"], [0.5, 0, 0.5, "X"]]
kpath_points = 20

[bse]
nval               = 4
ncond              = 4
number_eigenvalues = 20
kgrid_fine         = [12, 12, 12]
energy_resolution  = 0.1

# Optional on large supercells (-> downfold/tmp/interactions.h5, downfold/lorrax.in):
# [downfold]
# output_restart = "downfold"
# n_points       = "auto"
```

Four `[gw]` choices merit attention:

- **`sigma_omega_range` and `broadening`:** Real-axis minimax nodes—and $\Sigma$ runtime—scale as $(\omega_{\max} - \omega_{\min}) / \eta$. Keep `sigma_omega_range` tight around target states and retain `broadening = 0.25` eV unless finer resolution is needed.
- **Frontier `nval` and `ncond`:** Cover frontier gap states—skipping deep semicore separated by $\ge 3$ eV—while keeping all remaining valence bands plus $\ge 4$ protecting conduction bands above `[bse] ncond` for H-transform `bands`/`bse`.
- **`p_tolerance = 5.0`:** Auto-sizes orbit-closed ISDF points to a 5 meV bare-exchange RMS target (range `1.0`–`10.0` meV).
- **`restart = "do_preprocessing"`:** Auto-builds missing `interp_points.dat` and `onebody.h5` inside `lorrax gw`.

## 3. Run the workflow {: #workflow }

Convert `*.save/` on a login node, then set `RUN="srun -N 1 -n 4 --gpus-per-node=4 lorrax"` in your allocation:

```bash
lorrax qe2wfn          # login node -> WFN.h5 + data-file-schema.xml
$RUN gw                # -> eqp0.dat, eqp1.dat, sigma_mnk.h5, tmp/interactions.h5
$RUN bands             # -> bandstructure.dat
$RUN bse               # -> eigenvalues_b*.dat, absorption_b*_eh.dat
$RUN exciton-bands     # finite-Q dispersion (after adding [bse] qpath)
```

Every subcommand auto-discovers `lorrax.in` and reads `tmp/interactions.h5`. On large supercells, run `$RUN downfold` first (writing `downfold/tmp/interactions.h5` and `downfold/lorrax.in`), then run `$RUN bse` inside `downfold/`. For BerkeleyGW export (`lorrax epsmat`, `lorrax bsemat`), set `[gw] write_zeta = true`.

## 4. Sizing GPU memory {: #memory }

Inverting $\varepsilon_\bq$ distributes $N_\mu \times N_\mu$ `complex128` matrices ($16 N_\mu^2$ bytes each) across all $P$ GPUs. At `p_tolerance = 5.0` (5 meV), expect $N_\mu \approx 5 N_b$ for scalar wavefunctions or $\sim 3 N_b$ for two-component SOC. Crucially, automatic three-tier GPU → host → disk streaming keeps device memory $O(N_q^0)$: finer $\bk$-grids add runtime and scratch disk, not GPU HBM pressure. See [Running on clusters](clusters.md) and the [MoS₂ SOC tutorial](../tutorials/mos2-soc.md).
