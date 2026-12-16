#!/usr/bin/env python3
"""
Rotate DFT wavefunctions to QP basis using rotation matrices from COHSEX.

This is a thin command-line adapter around
``file_io.qp_wfn.write_qp_wfn_h5``.  The file-format owner performs the
coefficient rotation, the sharded read and write, energy replacement, and
positive QP-WFN stamping.  This module only authenticates the companion
artifact and selects its full-BZ rows for the source WFN's file wedge.

SPMD like every driver: run it with one process per GPU and every rank
writes its own slab (``srun -N 1 -n 4 --gpus-per-node=4 ... python -u -m
postprocess.rotate_wfn_to_qp WFN.h5 qp_wfn_rotations.h5``).

Usage:
    python -m postprocess.rotate_wfn_to_qp WFN.h5 qp_wfn_rotations.h5 [--output WFN_qp.h5]
"""

import argparse
import os
from types import SimpleNamespace


def build_parser() -> argparse.ArgumentParser:
    """Build the JAX-free CLI parser (shared with ``runtime.cli_seam``)."""
    parser = argparse.ArgumentParser(
        allow_abbrev=False,
        description='Rotate DFT wavefunctions to QP basis using GW/COHSEX rotation matrices.',
    )
    parser.add_argument('wfn_file', help='Input WFN.h5 file')
    parser.add_argument('rotation_file', help='QP rotation file (sigma_mnk.h5 with /qp_rotations, or legacy qp_wfn_rotations.h5)')
    parser.add_argument('--output', '-o', default=None,
                        help='Output file (default: WFN_qp.h5 in same directory as WFN.h5)')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='Suppress progress output')
    return parser


if __name__ == '__main__':
    from runtime.cli_seam import refuse_bad_argv
    refuse_bad_argv(build_parser())

# runtime before numpy: its first statement sets OPENBLAS_THREAD_TIMEOUT, read once when numpy maps OpenBLAS (runtime.blas_env; GATE blas_spin).
import runtime  # noqa: F401,E402


def _stored_final_state_args(artifact, kirr_to_kfull):
    """Select a companion's complete final E/f state onto the WFN wedge."""
    import numpy as np
    result = {}
    if "E_full_nk_rydberg" in artifact:
        result["enk_full_base_ry"] = np.asarray(
            artifact["E_full_nk_rydberg"][kirr_to_kfull], dtype=np.float64)
    provenance = artifact["occupation_provenance"]
    if provenance is None:
        return result
    occupations_full = np.asarray(artifact["occupations_kn"], dtype=np.float64)
    result.update({
        "occupations_kn": np.asarray(
            occupations_full[kirr_to_kfull], dtype=np.float64),
        # ``write_qp_wfn_h5`` intentionally accepts this record by protocol:
        # file_io must not import the GW occupation solver merely to transport
        # a completed solve's provenance.
        "occupation_state": SimpleNamespace(
            f_kn=occupations_full, **provenance),
    })
    return result


def rotate_wfn_coefficients(wfn_file, rot_file, output_file, verbose=True,
                            mesh=None):
    """Write one authenticated QP WFN through the canonical format owner.

    COLLECTIVE over ``mesh`` (default: the run's canonical mesh).
    Metadata and small tables are read once on rank 0 via
    :func:`file_io.restart_bundle.read_qp_rotations_header`; ``U_mnk`` is
    streamed per k-point directly from disk via :class:`file_io.qp_wfn.QPRotationsSlabSource`
    without full-BZ materialization.
    """
    import numpy as np
    from common.collectives import agree_io_error, resolve_mesh
    from common.log import get_logger
    from file_io.qp_wfn import (
        QPRotationsSlabSource,
        authenticate_qp_rotations_source_wfn,
        write_qp_wfn_h5,
    )
    from file_io.restart_bundle import (
        read_kirr_to_kfull,
        read_qp_rotations_header,
    )
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    mesh = resolve_mesh(mesh)
    log = get_logger(__name__)    # function-local, like every import here: no jax before the runtime
    verbose = verbose and _is_rank0()

    # Refuse in-place collision before opening any collective handles.
    collision_err = None
    try:
        if os.path.realpath(os.path.abspath(os.fspath(output_file))) == os.path.realpath(
            os.path.abspath(os.fspath(wfn_file))
        ):
            raise ValueError(
                f"GATE qp_wfn_inplace_overwrite: output {output_file!r} resolves "
                f"to input WFN {wfn_file!r}; refusing to overwrite the input WFN."
            )
    except BaseException as exc:  # noqa: BLE001
        collision_err = exc
    agree_io_error(collision_err, path=output_file, stage="rotate_wfn.preflight_path")

    # Rank-0 committed metadata read + broadcast (never loads U_mnk into host RAM).
    header = read_qp_rotations_header(rot_file, mesh=mesh)
    with WfnLoader(wfn_file, mesh=mesh) as source_wfn:
        authenticate_qp_rotations_source_wfn(
            header, source_wfn, artifact_path=rot_file, mesh=mesh)

        preflight_err = None
        kirr_to_kfull = None
        band_start = band_stop = 0
        u_source = None
        E_wedge_ry = None
        final_state_kwargs = {}
        try:
            kirr_to_kfull = read_kirr_to_kfull(
                rot_file, source_wfn.kpoints, header["kpoints_crys"], artifact=header)

            source_kgrid = np.asarray(source_wfn.kgrid, dtype=np.int64)
            artifact_kgrid = np.asarray(header["kgrid"], dtype=np.int64)
            if not np.array_equal(source_kgrid, artifact_kgrid):
                raise ValueError(
                    f"QP rotations kgrid {artifact_kgrid.tolist()} does not "
                    f"match source WFN kgrid {source_kgrid.tolist()}.")

            band_start, band_stop = (
                int(x) for x in np.asarray(header["band_range"]).tolist())
            if not (0 <= band_start < band_stop <= int(source_wfn.nbands)):
                raise ValueError(
                    f"QP rotations band range [{band_start}, {band_stop}) is "
                    f"outside source WFN [0, {int(source_wfn.nbands)}).")

            u_source = QPRotationsSlabSource(
                rot_file, header=header, kirr_to_kfull=kirr_to_kfull,
            )
            E_wedge_ry = np.asarray(
                header["E_qp_nk_rydberg"][kirr_to_kfull], dtype=np.float64)
            final_state_kwargs = _stored_final_state_args(header, kirr_to_kfull)
        except BaseException as exc:  # noqa: BLE001
            preflight_err = exc
        agree_io_error(preflight_err, path=rot_file, stage="rotate_wfn.preflight")

        if verbose:
            log.info(f"Rotation file: {rot_file}")
            log.info(
                f"  Stored U shape: {header['U_shape']} "
                f"(k_storage={header['U_k_storage']}, nk_full={header['nk_full']})"
            )
            log.info(f"  WFN wedge rows: {len(kirr_to_kfull)}")
            log.info(f"  Band range: [{band_start}, {band_stop})")
            log.info(f"  K-grid: {np.asarray(header['kgrid'], dtype=np.int64).tolist()}")
            if header["occupation_provenance"] is not None:
                log.info("  Occupations: stored final fixed-N table "
                         f"({header['occupation_provenance']['occ_hash']})")
            if "E_full_nk_rydberg" in header:
                log.info("  Energies: stored complete final ladder")

        write_qp_wfn_h5(
            output_file,
            wfn=source_wfn,
            U_kmn=u_source,
            enk_active_qp_ry=E_wedge_ry,
            band_start=band_start,
            band_stop=band_stop,
            mesh=mesh,
            qp_solver=header.get("qp_solver"),
            qp_energy_definition=header.get("qp_energy_definition"),
            sigma_eval_provenance=header.get("sigma_eval_provenance"),
            **final_state_kwargs,
        )

    if verbose:
        log.info(f"Wrote authenticated QP WFN: {output_file}")
    return kirr_to_kfull


def _is_rank0() -> bool:
    from common.collectives import process_rank
    return process_rank() == 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    # The runtime (jax.distributed, one process per GPU) before any jax
    # import; every import below this line is function-local for that reason.
    from runtime import initialize_communicator_stack
    initialize_communicator_stack()
    from common.log import get_logger
    log = get_logger(__name__)

    # Resolve explicit CLI paths relative to the current working directory.
    wfn_file = os.path.abspath(args.wfn_file)
    rotation_file = os.path.abspath(args.rotation_file)
    if args.output is None:
        output_file = os.path.join(os.path.dirname(wfn_file), 'WFN_qp.h5')
    else:
        output_file = os.path.abspath(args.output)
    
    verbose = not args.quiet and _is_rank0()
    
    if verbose:
        log.info("=" * 60)
        log.info("Rotate WFN to QP basis")
        log.info("=" * 60)
        log.info(f"Input WFN:       {wfn_file}")
        log.info(f"Rotation file:   {rotation_file}")
        log.info(f"Output WFN_qp:   {output_file}")
        log.info("=" * 60)
    
    # NOTE: there is deliberately no --add-mapping any more.  It recomputed
    # kirr_to_kfull by nearest-coordinate search and OVERWROTE the dataset
    # the symmetry service had already written from sym.kirr_fullids — i.e.
    # it replaced the exact table with an approximation of itself.  Every
    # rotation file the drivers write carries the real one.
    kirr_to_kfull = rotate_wfn_coefficients(
        wfn_file, rotation_file, output_file, verbose=verbose
    )
    
    if verbose:
        log.info("\nDone!")
    
    return 0


def cli_main(argv=None) -> int:
    """Console-script entry point: validate argv pre-runtime, run, and finalize."""
    from runtime.cli_seam import refuse_bad_argv
    from runtime import run_main_and_finalize

    refuse_bad_argv(build_parser(), argv)
    run_main_and_finalize(lambda: main(argv))
    return 0


if __name__ == '__main__':
    cli_main()
