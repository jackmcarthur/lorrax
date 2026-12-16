# Monolayer MoS₂ with spin–orbit coupling (LORRAX 1.0)

End-to-end two-component relativistic $G_0W_0$, H-transform band structure, BSE downfolding, $30 \times 30 \times 1$ optical absorption, finite-$\mathbf{Q}$ exciton bands, and optional BerkeleyGW export (`epsmat.h5`, `bsemat.h5`) from a single `lorrax.in` deck.

## Quick start (Perlmutter)

1. Run the Quantum ESPRESSO mean field in `qe/` (`scf.in` on $12 \times 12 \times 1$, `nscf.in` on $6 \times 6 \times 1$ with 616 spinor bands) using fully relativistic ONCV pseudopotentials (`Mo_ONCV_PBE_FR-1.0.upf`, `S_ONCV_PBE_FR-1.1.upf`), producing `MoS2.save/`.
2. Copy `lorrax.in`, `run_perlmutter.sbatch`, and the two `.upf` files into your `$PSCRATCH` run directory alongside `MoS2.save/`, then run:

```bash
module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
module load lorrax/1.0

lorrax qe2wfn               # login node: MoS2.save/ -> WFN.h5 + data-file-schema.xml (~1 s)
sbatch run_perlmutter.sbatch # 1 node (4 x A100-80GB): gw -> bands -> downfold -> bse -> exciton-bands
```

3. Plot band structure, $30 \times 30 \times 1$ optical absorption, and finite-$\mathbf{Q}$ exciton bands:

```bash
python3 plot_results.py --run-dir . --bse-dir downfold --out-dir plots
```

## Optional BerkeleyGW export (`epsmat.h5` & `bsemat.h5`)

`lorrax gw` skips `tmp/zeta.h5` by default (`write_zeta = false`). To export plane-wave screening (`eps0mat.h5`, `epsmat.h5`) and the coarse BSE kernel (`bsemat.h5`), use `lorrax_bgw_export.in` to backfill `tmp/zeta.h5` cheaply via a Hartree–Fock restart, then run `lorrax epsmat` and `lorrax bsemat` (the latter requires a full-BZ `WFN_co.h5` built with QE `nosym = .true., noinv = .true.`).

## Files in this directory

- `lorrax.in` — unified LORRAX 1.0 deck driving `gw`, `bands`, `downfold`, `bse`, and `exciton-bands`.
- `lorrax_bgw_export.in` — optional Hartree–Fock `tmp/zeta.h5` backfill + `epsmat` / `bsemat` export deck.
- `qe/scf.in`, `qe/nscf.in` — 50 Ry, 15 Å slab fully relativistic QE mean-field inputs.
- `run_perlmutter.sbatch` — one-node (4×A100-80GB) end-to-end Slurm script.
- `plot_results.py` — plots DFT vs. $G_0W_0$ bands, $30 \times 30 \times 1$ optical absorption, and $18 \times 18 \times 1$ exciton dispersion.
- `2-gw/`, `3-bse/`, `perlmutter/`, `results/` — archived 2026 BerkeleyGW workshop `6a-SOC` parity overlay (3×3×1 → 8×8×1 comparison tracks and saved validation receipts; see [README-LORRAX.md](README-LORRAX.md)).

Full walkthrough and measured Perlmutter timings: [MoS₂ with spin–orbit coupling](https://jackmcarthur.github.io/lorrax/tutorials/mos2-soc/).
