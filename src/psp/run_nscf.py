"""psp/run_nscf.py — NSCF driver: Davidson eigenstates + CJ pseudobands → WFN.h5.

Three modes of operation:

  1. Davidson only (default):
     Solve for nbnd eigenstates → WFN.h5

  2. Davidson + pseudobands:
     Solve for nbnd eigenstates, then fill high-energy spectrum with
     CJ-filtered Ritz pseudobands → WFN.h5 + WFN_pseudobands.h5

  3. Pseudobands only (from existing WFN.h5):
     Read deterministic bands from an existing WFN.h5, build H@ψ from
     the QE .save, and run only the pseudobands stage → WFN_pseudobands.h5.
     Requires the WFN.h5 to have bands exceeding the number of valence electrons.

Usage:
    export LX_BASE_MODULE=lorrax_A LORRAX_CHECKOUT=$PWD
    lx run -N 1 -G 4 -n 4 -- env PYTHONPATH="$LORRAX_CHECKOUT/src" \\
        python3 -u -m psp.run_nscf -i nscf.in
    lx run -N 1 -G 4 -n 4 -- env PYTHONPATH="$LORRAX_CHECKOUT/src" \\
        python3 -u -m psp.run_nscf --save QE.save --nbnd 100 --nk 4 4 4
"""
from __future__ import annotations

# Canonical JAX GPU/CPU bootstrap — single-sourced in runtime.bootstrap()
# (env defaults + jax.distributed init + CPU fallback; all idempotent).
# MUST run BEFORE this module's own `import jax`.  NOTE: this used to be
# set_default_env() + init_jax_distributed() only; bootstrap() adds
# fallback_to_cpu_if_no_gpu_backend(), so on a node with no usable GPU
# backend this CLI now falls back to CPU instead of dying at the first
# jax call.
from runtime import bootstrap
bootstrap()

import argparse
import os
import time

import numpy as np
import jax
import jax.numpy as jnp

from common.collectives import all_gather_processes, barrier
from common.log import get_logger, message
from file_io import CrystalData, WFNReader, WFNWriter
from psp.pseudos import load_pseudopotentials
from psp.operator_checks import validate_nscf_inputs
from psp.h_dft import setup_H_k_from_kvec, make_apply_H
from psp.dft_precond import make_dft_preconditioner, make_pw_init
from psp.gvec_utils import (
    build_master_gvec_list, select_gvecs_for_k,
    compute_ngkmax, reorder_to_qe,
)
from psp.scf_potential import build_dft_potentials
from solvers import plan_local_davidson
from solvers.davidson import DEFAULT_M_MAX_FACTOR
from solvers.davidson_fixed import CONVERGED
from psp.dft_operators import apply_H_k_batched

log = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════
#  Potential construction (shared by all modes)
# ═══════════════════════════════════════════════════════════════════════

def _build_potentials(crystal, pseudos, verbose=True):
    """Build k-independent DFT potentials from a CrystalData + pseudos.

    Thin wrapper over :func:`psp.scf_potential.build_dft_potentials` that
    sources ρ_val and the 2D-truncation flag from the QE ``.save`` via
    CrystalData.  The Sternheimer driver calls ``build_dft_potentials``
    directly with a WFNReader-derived ρ_val instead.
    """
    rho_val = jnp.asarray(crystal.load_charge_density()[0], dtype=jnp.float64)
    truncation_2d = crystal.assume_isolated == "2D"
    return build_dft_potentials(
        crystal, pseudos, rho_val,
        truncation_2d=truncation_2d, verbose=verbose)


# ═══════════════════════════════════════════════════════════════════════
#  K-grid setup (shared)
# ═══════════════════════════════════════════════════════════════════════

def _setup_kgrid(crystal, kgrid, nosym, kpoints_override, weights_override, verbose=True):
    """Build k-point grid and G-vector bookkeeping."""
    if kpoints_override is not None:
        kpoints = np.asarray(kpoints_override, dtype=np.float64)
        weights = np.asarray(weights_override, dtype=np.float64)
    else:
        kpoints, weights = crystal.build_kgrid(
            nk=kgrid, nosym=nosym, noinv=nosym, no_t_rev=nosym)
        kpoints = np.asarray(kpoints, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)

    G_master, _ = build_master_gvec_list(crystal)
    bdot = np.asarray(crystal.bdot, dtype=float)
    ngkmax = compute_ngkmax(kpoints, bdot, crystal.ecutwfc, crystal.fft_grid)
    gvecs_per_k = [select_gvecs_for_k(kpoints[ik], G_master, bdot, crystal.ecutwfc)[0]
                   for ik in range(len(kpoints))]

    if verbose:
        label = "full" if nosym else "IBZ"
        log.info(f"  nk={len(kpoints)} ({label}), ngkmax={ngkmax}")

    return kpoints, weights, ngkmax, gvecs_per_k


# ═══════════════════════════════════════════════════════════════════════
#  Pseudobands helpers
# ═══════════════════════════════════════════════════════════════════════

def _make_flat_matvec(apply_H_batched, nspinor, ngkmax):
    """Wrap batched (batch, nspinor, dim) matvec → flat (nspinor*dim,) → same."""
    def apply_H_flat(x):
        return apply_H_batched(x.reshape(1, nspinor, ngkmax)).reshape(-1)
    return apply_H_flat


def _load_deterministic_bands(wfn_path, crystal, kgrid, nosym, nspinor,
                              verbose=True):
    """Read deterministic bands + ψ(G) from an existing WFN.h5.

    THE READ BELONGS TO THE SERVICE, and this used to be a hand-rolled
    ``h5py`` block that got the on-disk layout wrong.  ``wfns/coeffs`` is
    ``(nbands, nspinor, Σ_k ngk[k], 2)`` — the G axis is CONCATENATED over
    k, not a per-k ``ngkmax`` rectangle (``file_io.wfn_writer.WFNWriter``
    allocates ``ngktot = ngk.sum()`` and ``write_k`` writes the slice
    ``[:, :, off:off+ngk[ik], :]``).  Slicing one band out of that and
    calling it k-point 0 is only ever right at nk=1; for nk>1 it is a
    ``ValueError`` on the assignment, because Σ_k ngk[k] always exceeds
    the ``ngkmax`` buffer it was being poured into.  ``WFNReader`` (the
    ``wfn_loader`` public API) carries the per-k offsets, so it is what reads.

    Two details of that adoption are load-bearing:

    * **``load_process_local``, not ``load``.**  ``load`` returns a
      *global* array whose band axis is padded up to mesh divisibility;
      at P>1 that padding would arrive here as extra all-zero bands and
      go straight into ``Phi_dav_0``.  ``load_process_local`` returns
      exactly ``bands[1] - bands[0]`` bands, addressable by this process
      alone — which is what this driver wants, since every rank reads the
      same file and needs the same ψ.
    * **``ngk_valid`` travels with ψ.**  Mask detectable ≠ mask optional
      (``docs/services/wfn_loader.md``): the loader's ψ is padded to the
      FILE's ``ngkmax``, and the columns past ``ngk[ik]`` are not
      physical.  They are also how the two ``ngkmax`` definitions are
      reconciled — the file's (``max_k ngk``) against the one
      :func:`_setup_kgrid` recomputes from the crystal, which is the one
      the Hamiltonian and ``dim_flat`` are built on.

    Returns ``(nbnd, nk, kpoints, weights, ngkmax, gvecs_per_k,
    eigenvalues, all_evecs)``.  ``all_evecs`` is
    ``(nk, nbnd, nspinor, ngkmax)`` c128 on the GRID's ``ngkmax``.

    NOTE (not fixed here, pre-existing): the ψ this returns is in the
    file's QE G-order, while ``make_apply_H`` works in the Davidson
    |k+G|²-sorted order — ``reorder_to_qe`` is the map between them and
    has no inverse applied on the way back in.  That is a separate defect
    on the same path and wants its own gate.
    """
    w = WFNReader(wfn_path)
    nk_file = int(w.nkpts)
    nbnd_file = int(w.nbands)
    if int(w.nspinor) != int(nspinor):
        raise ValueError(
            f"{wfn_path} has nspinor={int(w.nspinor)} but the crystal has "
            f"nspinor={int(nspinor)}; the two must agree.")

    n_occ = int(crystal.nelec) // 2 if nspinor == 1 else int(crystal.nelec)
    if nbnd_file <= n_occ:
        raise ValueError(
            f"WFN.h5 has {nbnd_file} bands but system has {n_occ} "
            f"occupied states. Need bands > n_occupied for pseudobands.")

    eigenvalues = np.asarray(w.energies[0], dtype=np.float64)   # (nk, nbnd)
    kpoints, weights, ngkmax, gvecs_per_k = _setup_kgrid(
        crystal, kgrid, nosym,
        np.asarray(w.kpoints, dtype=np.float64),
        np.asarray(w.kweights, dtype=np.float64), verbose)

    # ── Reconcile the two ngkmax sources ────────────────────────────
    # The per-k G-lists are the strong statement: ψ's G axis is indexed
    # against the file's ``wfns/gvecs``, and every downstream consumer
    # (H_k, the pseudobands writer) indexes against ``gvecs_per_k``.  If
    # those disagree the coefficients are being read against the wrong
    # sphere, which is silent rather than fatal — so refuse.
    ngk_file = np.asarray(w.ngk_valid(k="ibz"), dtype=np.int64)
    ngk_grid = np.array([g.shape[0] for g in gvecs_per_k], dtype=np.int64)
    if not np.array_equal(ngk_file, ngk_grid):
        bad = int(np.argmax(ngk_file != ngk_grid))
        raise ValueError(
            f"{wfn_path} disagrees with the NSCF G-sphere: at k={bad} the "
            f"file has ngk={int(ngk_file[bad])} and this run's ecutwfc/FFT "
            f"grid gives {int(ngk_grid[bad])}.  ψ(G) can only be read "
            f"against the G-list it was written with.")
    if int(w.ngkmax) > int(ngkmax):
        raise ValueError(
            f"{wfn_path} has ngkmax={int(w.ngkmax)}, larger than the "
            f"ngkmax={int(ngkmax)} this run's k-grid gives; ψ would not fit "
            f"the Hamiltonian's G buffer.")

    # ψ for THIS process: no mesh-divisibility band padding (see docstring).
    psi = np.asarray(
        w.load_process_local(bands=(0, nbnd_file), k="ibz"))
    all_evecs = np.zeros((nk_file, nbnd_file, nspinor, int(ngkmax)),
                         dtype=np.complex128)
    for ik in range(nk_file):
        ng_k = int(ngk_file[ik])
        all_evecs[ik, :, :, :ng_k] = psi[ik, :, :, :ng_k]

    return (nbnd_file, nk_file, kpoints, weights, int(ngkmax), gvecs_per_k,
            eigenvalues, all_evecs)


def _write_pb_k(writer, ik, pb_result, H_k, gvecs_qe, nspinor, ngkmax):
    """Write one k-point's pseudobands to WFN.h5.

    Reshapes flat (n_total, nspinor*ngkmax) → (n_total, nspinor, ngkmax),
    reorders to QE G-vector convention, and writes eigenvalues + coefficients.
    """
    n_total = pb_result.Phi_out.shape[0]
    # Reshape flat → (n_total, nspinor, ngkmax)
    evecs_3d = pb_result.Phi_out.reshape(n_total, nspinor, ngkmax)
    # Reorder G-vectors from |k+G|²-sorted (Davidson) to QE master order
    coeffs_qe = reorder_to_qe(evecs_3d, H_k, gvecs_qe)
    writer.write_k(ik, pb_result.E_out, coeffs_qe)


# ═══════════════════════════════════════════════════════════════════════
#  Main driver
# ═══════════════════════════════════════════════════════════════════════

def run_nscf(
    crystal: CrystalData,
    pseudos: dict,
    kgrid: tuple[int, int, int],
    nbnd: int,
    output_path: str = "WFN.h5",
    *,
    nosym: bool = False,
    tol: float = 1e-8,
    do_davidson: bool = True,
    do_pseudobands: bool = False,
    pb_version: int = 2,
    pb_k: int = 6,
    pb_M_max: int = 1500,
    pb_F: float = 0.10,
    pb_n_windows: int = 50,
    pb_n_prot: int | None = None,
    pb_wfn_input: str | None = None,
    pb_seed: int = 0,
    verbose: bool = True,
    kpoints_override: np.ndarray | None = None,
    weights_override: np.ndarray | None = None,
):
    """NSCF driver: Davidson eigenstates and/or CJ pseudobands.

    Modes:
      do_davidson=True,  do_pseudobands=False  → standard NSCF → WFN.h5
      do_davidson=True,  do_pseudobands=True   → NSCF + pseudobands
      do_davidson=False, do_pseudobands=True   → pseudobands from existing WFN.h5
      do_davidson=False, do_pseudobands=False   → error
    """
    if not do_davidson and not do_pseudobands:
        raise ValueError("At least one of do_davidson or do_pseudobands must be True")

    truncation_2d = crystal.assume_isolated == "2D"
    fft_grid = crystal.fft_grid
    nspinor = crystal.nspinor
    t_start = time.perf_counter()

    verbose = verbose and jax.process_index() == 0
    if verbose:
        mode = []
        if do_davidson:
            mode.append(f"Davidson ({nbnd} bands)")
        if do_pseudobands:
            mode.append(f"pseudobands (k={pb_k}, M={pb_M_max}, {pb_n_windows} windows)")
        log.info(f"NSCF: {' + '.join(mode)}")
        log.info(f"  kgrid={kgrid}, fft={fft_grid}, nspinor={nspinor}")
        if truncation_2d:
            log.info(f"  2D Coulomb truncation (from assume_isolated='2D')")
        log.info(f"  GPUs: {len(jax.devices())}  (processes: {jax.process_count()})")

    # ── Build potentials ────────────────────────────────────────
    V_scf, V_loc, vnl_setup = _build_potentials(crystal, pseudos, verbose)

    # ── K-grid ──────────────────────────────────────────────────
    kpoints, weights, ngkmax, gvecs_per_k = _setup_kgrid(
        crystal, kgrid, nosym, kpoints_override, weights_override, verbose)
    nk = len(kpoints)

    # ══════════════════════════════════════════════════════════════
    #  Davidson stage
    # ══════════════════════════════════════════════════════════════

    eigenvalues = None
    all_evecs = None  # (nk, nbnd, nspinor, ngkmax) if needed for pseudobands

    if do_davidson:
        if verbose:
            log.info("\n── Davidson ──")

        def apply_davidson_H(data, vectors):
            return apply_H_k_batched(vectors, *data[:8])

        def precondition_davidson(data, residual, values, vectors):
            return make_dft_preconditioner(data[8])(residual, values)

        _dav_single_k = (nk == 1 and verbose)
        plan = plan_local_davidson(
            apply_davidson_H, precondition_davidson,
            n_eig=nbnd, capacity=DEFAULT_M_MAX_FACTOR * nbnd,
            vector_shape=(nspinor, ngkmax),
            enable_progress=_dav_single_k)
        executable = None

        rank = jax.process_index()
        n_proc = jax.process_count()

        eigenvalues = np.zeros((nk, nbnd))
        # Per-rank evecs buffer (QE-ordered, padded to ngkmax). Zero on ranks
        # that don't own a given ik; the final reduction is a sum, which is
        # safe because each ik has exactly one owner.
        local_coeffs = np.zeros((nk, nbnd, nspinor, ngkmax), dtype=np.complex128)
        if do_pseudobands:
            all_evecs = np.zeros((nk, nbnd, nspinor, ngkmax), dtype=np.complex128)

        from common.progress import DavidsonProgress, LoopProgress
        _k_prog = LoopProgress(
            nk, title="NSCF Davidson diagonalization", item_name="k-point",
            max_updates=min(nk, 12), enabled=(verbose and rank == 0 and nk > 1),
            quiet_single=True,
        ).start()
        t_dav = time.perf_counter()
        # Setup contains host-selected G-sphere shapes. Stage each round in
        # the same order on every rank so compile agreement is respected;
        # retain only this rank's k-point, then solve concurrently.
        for first in range(0, nk, n_proc):
            owned = None
            for ik in range(first, min(first + n_proc, nk)):
                H_k = setup_H_k_from_kvec(
                    kpoints[ik], V_scf, vnl_setup, crystal, None,
                    V_loc_r=V_loc, ngkmax=ngkmax, compact_vnl=True)
                data = (H_k.T_diag, H_k.V_scf, H_k.Gx, H_k.Gy, H_k.Gz,
                        H_k.vnl_Z, H_k.vnl_E, H_k.mask, H_k.h_diag)
                initial, initial_h = make_pw_init(H_k.T_diag, nspinor, verbose=False)(
                    lambda vectors: apply_davidson_H(data, vectors), nbnd)
                del initial_h
                if executable is None:
                    t_compile = time.perf_counter()
                    executable = plan.solve.lower(data, initial, tol, 100, 20).compile()
                    if verbose:
                        log.debug(f"  Davidson lowering + compilation: "
                                  f"{time.perf_counter()-t_compile:.2f}s")
                        log.debug(f"  Davidson compiled workspace: {executable.memory_analysis()}")
                if ik % n_proc == rank:
                    owned = (ik, H_k, data, initial)
            if owned is None:
                continue
            ik, H_k, data, initial = owned
            tk = time.perf_counter()
            _k_dav = None
            if _dav_single_k and rank == 0:
                _k_dav = DavidsonProgress(
                    n_eig=nbnd, max_iter=100, tol=float(tol),
                    title="NSCF Davidson iterative diagonalization",
                    residual_scale=1.0, residual_unit="Ry", enabled=True,
                ).start()
                plan.set_progress(_k_dav.update)
            try:
                evals, evecs, info = executable(data, initial, tol, 100, 20)
            finally:
                if _k_dav is not None:
                    plan.set_progress(None)
                    _k_dav.finish()
            _k_prog.step(count=min(n_proc, nk - first))
            evals = np.asarray(evals)
            if int(info.status) != CONVERGED:
                raise RuntimeError(
                    f"NSCF Davidson k={ik} did not converge: status="
                    f"{int(info.status)}, iterations={int(info.iterations)}")
            eigenvalues[ik] = evals
            evecs_np = np.asarray(evecs)
            qe_evecs = reorder_to_qe(evecs_np, H_k, gvecs_per_k[ik])
            ng_k = qe_evecs.shape[-1]
            local_coeffs[ik, :, :, :ng_k] = qe_evecs
            if do_pseudobands:
                all_evecs[ik] = evecs_np
            if verbose and (ik < 3 or ik == nk - 1 or (ik + 1) % 16 == 0):
                log.info(f"  [rank {rank}] k={ik:3d}/{nk}: "
                         f"{time.perf_counter()-tk:.3f}s  evals[0]={evals[0]:.6f} Ry")
        _k_prog.finish()

        # Gather evals + evecs across processes.  Each ik has exactly one
        # owner and every other rank left that slot zero, so the cross-rank
        # reduction is a plain sum.
        #
        # This migration retains the existing all-gather result assembly;
        # its replacement is separate from the P4 planned-solver validation.
        # It is P-LINEAR in memory —
        # the gather materialises ``(P, nk, nbnd, nspinor, ngkmax)`` on every
        # rank, 26 MB x P at the MoS2 4x4 / 128-band deck.  The right call is
        # ``collectives.psum_replicate(buf, mesh)``, one all-reduce and no
        # P-fold transient; it needs a mesh and one addressable device per
        # process, and a P>1 gate to switch on.  See request R3.
        def _owner_sum(buf):
            return all_gather_processes(buf, tiled=False).sum(axis=0)

        eigenvalues = _owner_sum(eigenvalues)
        local_coeffs = _owner_sum(local_coeffs)
        if do_pseudobands:
            all_evecs = _owner_sum(all_evecs)
        barrier("run_nscf_kloop_done")

        # Only rank 0 writes the WFN.h5 file; H5 is not parallel-writable here.
        if rank == 0:
            writer = WFNWriter(output_path, crystal, kpoints, weights, kgrid,
                                nbnd, gvecs_per_k, nosym=nosym)
            for ik in range(nk):
                ng_k = gvecs_per_k[ik].shape[0]
                writer.write_k(ik, eigenvalues[ik],
                               local_coeffs[ik, :, :, :ng_k])
            writer.close()
        barrier("run_nscf_wfn_written")

        if verbose and rank == 0:
            dt = time.perf_counter() - t_dav
            log.info(f"  Davidson: {dt:.2f}s ({dt/nk:.3f}s/k, "
                     f"{n_proc} rank{'s' if n_proc>1 else ''}) → {output_path}")

    # ══════════════════════════════════════════════════════════════
    #  Pseudobands-only: load deterministic bands from WFN.h5
    # ══════════════════════════════════════════════════════════════

    if not do_davidson and do_pseudobands:
        wfn_path = pb_wfn_input
        if wfn_path is None:
            raise ValueError(
                "do_pseudobands=True without do_davidson requires pb_wfn_input "
                "(path to existing WFN.h5 with deterministic bands)")
        if not os.path.isfile(wfn_path):
            raise FileNotFoundError(f"pb_wfn_input not found: {wfn_path}")

        if verbose:
            log.info(f"\n── Loading deterministic bands from {wfn_path} ──")

        # ``ngkmax``/``gvecs_per_k`` are re-derived here from the FILE's
        # k-points, and the ψ buffer is sized on that re-derived ngkmax —
        # the old block allocated on the pre-read one and only then called
        # ``_setup_kgrid`` again, so the buffer could be the wrong width
        # for the ``dim_flat`` the pseudobands stage builds below.
        (nbnd, nk, kpoints, weights, ngkmax, gvecs_per_k,
         eigenvalues, all_evecs) = _load_deterministic_bands(
            wfn_path, crystal, kgrid, nosym, nspinor, verbose)

        if verbose:
            log.info(f"  Loaded {nbnd} bands, {nk} k-points from {wfn_path}")

    # ══════════════════════════════════════════════════════════════
    #  Pseudobands stage
    # ══════════════════════════════════════════════════════════════

    if do_pseudobands:
        if pb_version != 2:
            raise ValueError(
                f"GATE pseudobands_v1_retired: pb_version={pb_version!r} is no longer supported; "
                "pseudobands v1 (solvers.pseudobands) has been retired in favor of Galerkin-Ritz "
                "v2 (solvers.pseudobands_v2). Remove 'pb_version = 1' or set 'pb_version = 2'."
            )
        from solvers.pseudobands_v2 import ritz_pseudobands_v2 as _pb_func

        if verbose:
            log.info(f"\n── Pseudobands v{pb_version} (k={pb_k}, M_max={pb_M_max}, "
                     f"{pb_n_windows} windows) ──")

        pb_output = os.path.splitext(output_path)[0] + "_pseudobands.h5"
        dim_flat = nspinor * ngkmax
        t_pb = time.perf_counter()

        # Run k=0 first to determine total band count
        H_k0 = setup_H_k_from_kvec(kpoints[0], V_scf, vnl_setup, crystal, None,
                                     V_loc_r=V_loc, ngkmax=ngkmax)
        apply_H0_flat = _make_flat_matvec(make_apply_H(H_k0), nspinor, ngkmax)
        Phi_dav_0 = all_evecs[0].reshape(nbnd, -1)
        E_dav_0 = eigenvalues[0, :nbnd] if eigenvalues.ndim == 2 else eigenvalues[:nbnd]

        pb0 = _pb_func(
            apply_H0_flat, dim=dim_flat,
            Phi_dav=Phi_dav_0, E_dav=E_dav_0, E_fermi=0.0,
            k=pb_k, M_max=pb_M_max, F=pb_F,
            n_prot=pb_n_prot,
            n_windows_target=pb_n_windows,
            verbose=verbose, seed=pb_seed)

        n_total = pb0.Phi_out.shape[0]
        n_prot_k0 = pb0.n_prot
        if verbose:
            log.info(f"  Total bands per k: {n_prot_k0} prot + {pb0.n_pseudo} pseudo = {n_total}")

        # Open WFN_pseudobands.h5 on rank 0 only (H5 single-writer).
        pb_rank = jax.process_index()
        pb_writer = None
        if pb_rank == 0:
            pb_writer = WFNWriter(pb_output, crystal, kpoints, weights, kgrid, n_total,
                                   gvecs_per_k, nosym=nosym)
            # Write k=0 (already computed)
            _write_pb_k(pb_writer, 0, pb0, H_k0, gvecs_per_k[0], nspinor, ngkmax)

        # Remaining k-points
        for ik in range(1, nk):
            tk = time.perf_counter()
            H_k = setup_H_k_from_kvec(kpoints[ik], V_scf, vnl_setup, crystal, None,
                                        V_loc_r=V_loc, ngkmax=ngkmax)
            apply_H_flat = _make_flat_matvec(make_apply_H(H_k), nspinor, ngkmax)
            Phi_dav_k = all_evecs[ik].reshape(nbnd, -1)
            E_dav_k = eigenvalues[ik, :nbnd] if eigenvalues.ndim == 2 else eigenvalues[:nbnd]

            pb_ik = _pb_func(
                apply_H_flat, dim=dim_flat,
                Phi_dav=Phi_dav_k, E_dav=E_dav_k, E_fermi=0.0,
                k=pb_k, M_max=pb_M_max, F=pb_F,
                n_prot=pb_n_prot,
                n_windows_target=pb_n_windows,
                dos_result=pb0.dos,
                n_prot_override=n_prot_k0,
                boundaries_override=pb0.windows,
                verbose=False, seed=ik + pb_seed * 10000)

            if pb_rank == 0:
                _write_pb_k(pb_writer, ik, pb_ik, H_k, gvecs_per_k[ik], nspinor, ngkmax)

            if verbose and (ik < 3 or ik == nk - 1 or (ik + 1) % 16 == 0):
                log.info(f"  k={ik:3d}/{nk}: {time.perf_counter()-tk:.1f}s")

        if pb_writer is not None:
            pb_writer.close()
        if verbose:
            log.info(f"  Pseudobands: {time.perf_counter()-t_pb:.1f}s → {pb_output}")

    if verbose:
        log.info(f"\nTotal NSCF: {time.perf_counter()-t_start:.1f}s")

    return eigenvalues


# ═══════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════

def main():
    from file_io.commit_state import open_h5_settled
    parser = argparse.ArgumentParser(allow_abbrev=False, description="LORRAX NSCF: Davidson + Pseudobands → WFN.h5")
    parser.add_argument("-i", "--input", default=None, help="Input file (nscf.in)")
    parser.add_argument("--save", default=None, help="QE .save directory")
    parser.add_argument("--pseudo_dir", default=None)
    parser.add_argument("--nbnd", type=int, default=None)
    parser.add_argument("--nk", type=int, nargs=3, default=None)
    parser.add_argument("--nosym", action="store_true")
    parser.add_argument("-o", "--output", default=None)
    parser.add_argument("--tol", type=float, default=None)
    parser.add_argument("--ref_wfn", default=None,
                        help="Reference WFN.h5 for k-points (overrides kgrid)")
    parser.add_argument("--no-davidson", action="store_true",
                        help="Skip Davidson, use existing WFN.h5 for pseudobands")
    parser.add_argument("--pseudobands", action="store_true",
                        help="Enable pseudobands stage")
    parser.add_argument("--pb-wfn", default=None,
                        help="Existing WFN.h5 for pseudobands-only mode")
    parser.add_argument("--pb-seed", type=int, default=0,
                        help="Pseudobands RNG seed (for averaging stochastic noise)")
    args = parser.parse_args()

    # Defaults
    do_davidson = True
    do_pseudobands = False
    pb_version, pb_k, pb_M_max, pb_F, pb_n_windows = 2, 6, 1500, 0.10, 50
    pb_n_prot = None
    pb_wfn_input = None

    if args.input:
        from psp.nscf_input import read_nscf_input
        inp = read_nscf_input(args.input)
        save_dir = args.save or inp.save_dir
        nbnd = args.nbnd or inp.nbnd
        kgrid = tuple(args.nk) if args.nk else inp.kgrid
        nosym = args.nosym or inp.nosym
        output = args.output or inp.output
        tol = args.tol or inp.tol
        do_pseudobands = inp.pseudobands or args.pseudobands
        pb_version = inp.pb_version
        pb_k = inp.pb_k
        pb_M_max = inp.pb_M_max
        pb_F = inp.pb_F
        pb_n_windows = inp.pb_n_windows
        pb_n_prot = inp.pb_n_prot if inp.pb_n_prot > 0 else None
        pb_wfn_input = inp.wfn_file if inp.rho_from_wfn else None
    else:
        if not args.save:
            parser.error("Either -i input_file or --save is required")
        missing = [f"{flag} is required" for flag, value in
                   (("--nbnd", args.nbnd), ("--nk", args.nk)) if value is None]
        if missing:
            parser.error("\n".join(missing))
        save_dir = args.save
        nbnd = args.nbnd
        kgrid = tuple(args.nk)
        nosym = args.nosym
        output = args.output or "WFN.h5"
        tol = args.tol or 1e-8
        do_pseudobands = args.pseudobands

    if args.no_davidson:
        do_davidson = False
    if args.pb_wfn:
        pb_wfn_input = args.pb_wfn

    # Enable JAX persistent compile cache before any jit compiles.
    # See common.jax_compile_cache for details.
    try:
        from common.jax_compile_cache import ensure_jax_compile_cache
        ensure_jax_compile_cache()
    except Exception as _e:
        log.warning(
            f"JAX compile cache skipped: {_e}",
            extra=message(id="jax_compile_cache_skipped",
                          found=("compile cache", str(_e)),
                          fix="check the compile-cache directory is writable; "
                              "this run recompiles every kernel"))

    crystal = CrystalData.from_qe_save(save_dir)
    pseudos = load_pseudopotentials(args.pseudo_dir or save_dir)
    # Every QE run the psp operators cannot rebuild refuses here, before any
    # work: non-PBE, hybrid/vdW/+U, USPP/PAW, a missing UPF, magnetism,
    # metals, nspin 2 (GATE nscf_<rule>, each with its fix).
    validate_nscf_inputs(crystal, pseudos,
                         pseudo_dir=args.pseudo_dir or save_dir,
                         charge_density_fields=crystal.charge_density_fields())

    kpoints_override = weights_override = None
    if args.ref_wfn:
        import h5py
        with open_h5_settled(args.ref_wfn, "r") as f:
            kpoints_override = f["mf_header/kpoints/rk"][:]
            weights_override = f["mf_header/kpoints/w"][:]

    run_nscf(crystal, pseudos, kgrid=kgrid, nbnd=nbnd,
             output_path=output, nosym=nosym, tol=tol,
             do_davidson=do_davidson, do_pseudobands=do_pseudobands,
             pb_version=pb_version, pb_k=pb_k, pb_M_max=pb_M_max, pb_F=pb_F,
             pb_n_windows=pb_n_windows, pb_n_prot=pb_n_prot,
             pb_wfn_input=pb_wfn_input,
             pb_seed=args.pb_seed,
             kpoints_override=kpoints_override, weights_override=weights_override)


if __name__ == "__main__":
    raise SystemExit(main())
