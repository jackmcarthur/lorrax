#!/usr/bin/env bash
#SBATCH -A m4598_g
#SBATCH -C gpu&hbm80g
#SBATCH -q regular
#SBATCH -N 1
#SBATCH -n 4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH -c 32
#SBATCH -t 00:30:00
#SBATCH -J mos2_lorrax_1_0
#SBATCH -o slurm_mos2_%j.out

# Monolayer MoS2 with SOC (LORRAX 1.0):
#   qe2wfn -> gw_gnppm (GN-PPM) and gw_ff (full-frequency) -> bands -> downfold
#   -> 30x30 optical BSE -> 18x18 exciton bands.
#
# Prerequisite: run qe/scf.in and qe/nscf.in with Quantum ESPRESSO (producing
# MoS2.save/) and place Mo_ONCV_PBE_FR-1.0.upf + S_ONCV_PBE_FR-1.1.upf here.

set -euo pipefail

module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
module load lorrax/1.0

# 1. Convert QE MoS2.save/ -> WFN.h5 + data-file-schema.xml (single WFN for everything)
if [[ ! -f WFN.h5 ]]; then
    lorrax qe2wfn
fi

# 2. Optional GN-PPM G0W0 run in gw_gnppm/
(
    cd gw_gnppm
    srun -N 1 -n 4 --gpus-per-node=4 lorrax gw -i lorrax_gnppm.in
)

# 3. Full-frequency tangential G0W0 in gw_ff/ (feeds bands, downfold, and BSE)
cd gw_ff
srun -N 1 -n 4 --gpus-per-node=4 lorrax gw -i lorrax_ff.in
srun -N 1 -n 4 --gpus-per-node=4 lorrax bands -i lorrax_ff.in
cp bandstructure.dat bandstructure_qp.dat
srun -N 1 -n 4 --gpus-per-node=4 lorrax downfold -i lorrax_ff.in

# 4. Optical BSE on 30x30x1 inside gw_ff/downfold/
cd downfold
srun -N 1 -n 4 --gpus-per-node=4 lorrax bse

# 5. Finite-Q exciton dispersion along G-K on 18x18x1
cp lorrax.in lorrax_exb.in
sed -i 's/kgrid_fine.*/kgrid_fine = [18, 18, 1]/' lorrax_exb.in
sed -i 's/number_eigenvalues.*/number_eigenvalues = 16/' lorrax_exb.in
srun -N 1 -n 4 --gpus-per-node=4 lorrax exciton-bands -i lorrax_exb.in
