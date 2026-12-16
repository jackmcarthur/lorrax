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

# End-to-end LORRAX 1.0 workflow for monolayer MoS2 with spin-orbit coupling:
#   qe2wfn -> gw (600b tangential G0W0 + auto preproc) -> bands -> downfold
#   -> 30x30 optical BSE (Davidson + Haydock in one run) -> 18x18 exciton bands.
#
# Prerequisite: run qe/scf.in and qe/nscf.in with Quantum ESPRESSO (producing
# MoS2.save/) and place Mo_ONCV_PBE_FR-1.0.upf + S_ONCV_PBE_FR-1.1.upf here.

set -euo pipefail

module use /global/cfs/cdirs/m4598/jackm/software/modulefiles
module load lorrax/1.0

# 1. Convert Quantum ESPRESSO MoS2.save/ -> WFN.h5 (zero flags, runs on host)
if [[ ! -f WFN.h5 ]]; then
    lorrax qe2wfn
fi

# 2. Full-frequency tangential G0W0 (600 bands, p_tolerance = 5.0 meV)
#    restart = "do_preprocessing" builds interp_points.dat and onebody.h5 inline.
srun --kill-on-bad-exit=1 -N 1 -n 4 --gpus-per-node=4 lorrax gw

# 3. H-transform quasiparticle band structure along G-M-K-G
srun --kill-on-bad-exit=1 -N 1 -n 4 --gpus-per-node=4 lorrax bands
cp bandstructure.dat bandstructure_qp.dat

# 4. Downfold V and W(0) onto the active 6v x 8c BSE window -> downfold/
srun --kill-on-bad-exit=1 -N 1 -n 4 --gpus-per-node=4 lorrax downfold

# 5. Optical BSE on 30x30x1 inside downfold/ (64 Davidson roots + 200-step Haydock)
cd downfold
srun --kill-on-bad-exit=1 -N 1 -n 4 --gpus-per-node=4 lorrax bse

# 6. Finite-Q exciton dispersion along G-K on 18x18x1 (29 Q-points, 16 roots)
cp lorrax.in lorrax_exb.in
sed -i 's/kgrid_fine.*/kgrid_fine = [18, 18, 1]/' lorrax_exb.in
sed -i 's/number_eigenvalues.*/number_eigenvalues = 16/' lorrax_exb.in
srun --kill-on-bad-exit=1 -N 1 -n 4 --gpus-per-node=4 lorrax exciton-bands -i lorrax_exb.in
