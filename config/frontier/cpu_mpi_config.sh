#!/usr/bin/env bash
# shellcheck shell=bash
# CPU MPI adapter and toolchain defaults for OLCF Frontier (Cray MPICH + Cray
# LibSci ScaLAPACK + MPItrampoline/MPIwrapper). Shared by build, launch, and
# install scripts. GPU defaults live in gpu_env.sh and site.toml.

# Prefer non-NFS Lustre storage off Frontier's 50 GB $HOME quota when unset.
_lorrax_fr_acct="${SLURM_JOB_ACCOUNT:-mat280}"
_lorrax_fr_user="${USER:-$(id -un)}"
if [[ -n "${MEMBERWORK:-}" ]]; then
    LORRAX_MPIWRAPPER_ROOT_DEFAULT="${MEMBERWORK}/${_lorrax_fr_acct}/lorrax_envs/mpiwrapper_cray"
elif [[ -n "${SCRATCH:-}" ]]; then
    LORRAX_MPIWRAPPER_ROOT_DEFAULT="${SCRATCH}/lorrax_envs/mpiwrapper_cray"
elif [[ -d "/lustre/orion/${_lorrax_fr_acct}/scratch/${_lorrax_fr_user}" ]]; then
    LORRAX_MPIWRAPPER_ROOT_DEFAULT="/lustre/orion/${_lorrax_fr_acct}/scratch/${_lorrax_fr_user}/lorrax_envs/mpiwrapper_cray"
else
    LORRAX_MPIWRAPPER_ROOT_DEFAULT="$HOME/software/lorrax_mpiwrapper_cray"
fi
unset _lorrax_fr_acct _lorrax_fr_user

# Unmodified, pinned upstream MPIwrapper against Frontier Cray MPICH. The
# builder publishes immutable, content-addressed releases and atomically
# advances `current` only after all ABI, dependency, and one-MPI gates pass.
LORRAX_MPIWRAPPER_PREFIX_DEFAULT="$LORRAX_MPIWRAPPER_ROOT_DEFAULT/current"
LORRAX_MPIWRAPPER_COMMIT_DEFAULT="966f4231c96153a08295fc7d0bcbd65e916a73fd"
LORRAX_MPIWRAPPER_ABI_DEFAULT="2.10.0"

# Frontier Cray PE pins (aligned with config/frontier/ffi_mpi.sh).
# Cray MPICH remains the MPI implementation; MPIwrapper translates its ABI.
LORRAX_FR_PRGENV_DEFAULT="PrgEnv-gnu/8.7.0"
LORRAX_FR_MPICH_DEFAULT="cray-mpich/9.0.1"
LORRAX_FR_LIBSCI_DEFAULT="cray-libsci/25.09.0"
LORRAX_FR_CMAKE_DEFAULT="cmake/3.31.11"
LORRAX_FR_MPI_SONAME_DEFAULT="libmpi_gnu_123.so.12"
