Meanfield preparation for the BerkeleyGW 2026 SOC tutorial
==========================================================

Prepares the fully relativistic MoS₂ mean field (Bradford A. Barker, 2022) and two extra LORRAX WFN files while keeping all upstream inputs, pseudopotentials, README, and LICENSE intact. The scalar-relativistic track is not run.

Initialize a working tree
-------------------------

Create a **new** working directory from a built LORRAX checkout:

```bash
export LORRAX=/path/to/lorrax
python3 "$LORRAX/examples/MoS2_SOC_2026/perlmutter/prepare_meanfield.py" \
  --tutorial "$SCRATCH/MoS2_SOC_2026/6a-SOC" init
```

The script downloads the pinned 2026 `6a-SOC` archive (SHA256 `fb84d8e26ba26c4e02772c1feb16fe6a2200087c6f3ef01198921c54c0e6c8af`), exits with an error if the destination already exists, extracts the upstream tree, and copies `perlmutter/`, `2-gw/3-lorrax_fully_rel/`, `3-bse/3-lorrax_fully_rel/`, `00-run-lorrax.sh`, `README-LORRAX.md`, and `validate_tutorial.py`. For offline runs, pass `--archive /path/to/6a-SOC.tar.gz` (same SHA256 required).

Run on an allocated CPU node
----------------------------

Tested on one 128-core Perlmutter CPU node with `espresso/7.5-libxc-7.0.0-cpu` and `berkeleygw/4.0-nvhpc-23.9` (the adapter loads `gpu` before the BGW module because NERSC's BGW utility binaries link CUDA libraries). Do not run QE on login nodes.

```bash
cd "$SCRATCH/MoS2_SOC_2026/6a-SOC"
CPU_JOB_ID=<active-allocation> CPU_NODE=<allocated-node> \
  bash perlmutter/01-run-meanfield.sh all
```

- `all` runs SCF, the five workshop NSCF stages, and both extra stages, keeping `WFN` and `WFN.h5` side by side (32 MPI ranks × 4 OpenMP threads, 4 k-pools for `pw.x`; 4 MPI ranks / 4 k-pools for `pw2bgw.x`; serial `kgrid.x`/`wfn2hdf.x`; 15-minute step limit).
- Completed stages are skipped on rerun; pass a single stage name (e.g., `2d-Wfn_guarded`) or `extras` to run subsets.
- **Do not run the upstream top-level `01-link_files.sh` over completed NSCF directories**—it overwrites their NSCF `data-file-schema.xml` with the SCF XML. Use `03-run-reference-cpu.sh` for the BerkeleyGW track (it links WFN/RHO/vxc directly, checks that inputs exist, will not overwrite regular files, and writes `perlmutter/bgw_sigma_policy.json` from `sigma.inp` and `2-sigma/lorrax.toml` verifying `[expert] ppm_invalid_mode = "static_limit"` matches BerkeleyGW 4's default `invalid_gpp_mode 3`).
- On other clusters, adapt the module loads and `srun` launcher in `01-run-meanfield.sh` while keeping MPI rank counts divisible by the 4 k-pools.

The two extra WFN stages
------------------------

Both reuse the workshop's 45 Ry basis, fully relativistic pseudopotentials, cell, and fixed SCF density, and write `INPUT_PROVENANCE.json`:

- **`2c-Wfn_full`**: 40 bands on the explicit full 3 × 3 × 1 grid (9 equal-weight k-points) for gauge-matched `bsemat.h5` export.
- **`2d-Wfn_guarded`**: 204 bands (`nbnd = 204`, vs 200 in `2a-Wfn`) at the same four stored k-points so LORRAX can verify the upper edge of the 200-band fit window (measured band 200→201 gaps: 119.030, 51.689, 51.689, 146.907 meV; first 200 energies match `2a-Wfn` within 7.6e-11 eV). GW sums still stop at 200 bands.
