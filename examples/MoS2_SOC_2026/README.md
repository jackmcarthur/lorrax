# Monolayer MoS₂ with spin–orbit coupling (`lorrax/1.0`)

`lorrax/1.0` calculation of monolayer MoS₂ with SOC from a single coarse `WFN.h5` (no fine-grid, shifted-grid, or $\mathbf{k}$-path wavefunctions needed).

## Quick start (Perlmutter)

1. Run QE `qe/scf.in` ($12 \times 12 \times 1$) and `qe/nscf.in` ($6 \times 6 \times 1$, 616 spinor bands) using `Mo_ONCV_PBE_FR-1.0.upf` and `S_ONCV_PBE_FR-1.1.upf`, producing `MoS2.save/`.
2. Copy `gw_gnppm/`, `gw_ff/`, `run_perlmutter.sbatch`, and the two `.upf` files (copies or symlinks) into your `$PSCRATCH` run directory alongside `MoS2.save/`:

```bash
module use <LORRAX_MODULEFILES>   # see docs/installation/perlmutter.md
module load lorrax

# Optional (faster, simpler alternative to pw2bgw.x + wfn2hdf.x; standard pw2bgw.x + wfn2hdf.x works too):
lorrax qe2wfn -i gw_ff/lorrax_ff.in   # login node -> WFN.h5 + data-file-schema.xml
sbatch run_perlmutter.sbatch          # 4xA100-80GB: gw_gnppm, gw_ff -> bands -> downfold -> bse -> exciton-bands
```

3. Plot band structure, optical absorption, and exciton bands:

```bash
python3 plot_results.py --run-dir gw_ff --bse-dir gw_ff/downfold --out-dir plots
```

## Files in this directory

- `gw_gnppm/lorrax_gnppm.in` — GN-PPM $G_0W_0$ deck (fast plasmon-pole comparison).
- `gw_ff/lorrax_ff.in` — full-frequency (`tangential`) $G_0W_0$ deck feeding `bands`, `downfold`, `bse`, and `exciton-bands`.
- `gw_ff/lorrax_bgw_export.in` — optional `tmp/zeta.h5` backfill and BerkeleyGW `epsmat`/`bsemat` export.
- `qe/scf.in`, `qe/nscf.in` — 50 Ry, 15 Å slab fully relativistic QE inputs.
- `run_perlmutter.sbatch` — one-node (4×A100-80GB) Slurm script.
- `plot_results.py` — plots DFT vs. $G_0W_0$ bands, $30 \times 30 \times 1$ absorption, and $18 \times 18 \times 1$ exciton bands.
- `2-gw/`, `3-bse/`, `perlmutter/`, `results/` — archived 2026 BerkeleyGW workshop `6a-SOC` parity overlay ([README-LORRAX.md](README-LORRAX.md)).

Walkthrough and timings: [MoS₂ with spin–orbit coupling](https://jackmcarthur.github.io/lorrax/tutorials/mos2-soc/).
