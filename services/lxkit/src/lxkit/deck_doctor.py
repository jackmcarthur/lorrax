"""Login-safe preflight for one LORRAX GW input deck.

The deployed ``lx`` launcher runs this module in a one-rank step.  Its
default step owns no GPU and forces the CPU JAX backend; ``--gpu`` instead
uses one GPU to add live device and provider evidence.  The requested
science geometry is inspected, never allocated by the doctor step.

Imports of LORRAX, JAX, NumPy and h5py are deliberately function-local.
Importing :mod:`lxkit.deck_doctor` therefore preserves lxkit's standard-
library-only package contract and keeps the pure formatting helpers unit
testable on a login node.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
from typing import Sequence


class DeckDoctorError(RuntimeError):
    """One named preflight contract was not satisfied."""

    def __init__(self, rule: str, got: str, want: str, fix: str):
        super().__init__(f"{rule}: {got}; want {want}; fix: {fix}")
        self.rule = rule
        self.got = got
        self.want = want
        self.fix = fix


@dataclass(frozen=True)
class InputPath:
    """One file the resolved deck will consume."""

    role: str
    path: Path


def _fail(rule: str, got: str, want: str, fix: str) -> None:
    raise DeckDoctorError(rule, got, want, fix)


def _git_receipt(source_root: Path) -> tuple[str, bool]:
    """Return the selected checkout's full commit and tracked-dirty bit."""
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(source_root), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.STDOUT,
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "-C", str(source_root), "status", "--porcelain",
             "--untracked-files=no"],
            text=True, stderr=subprocess.STDOUT,
        ).strip())
    except (OSError, subprocess.CalledProcessError) as exc:
        _fail(
            "LX-DECK-SOURCE-GIT",
            f"cannot identify {source_root}: {exc}",
            "a readable LORRAX Git checkout",
            "run lx from the intended checkout or repair the installed site tree",
        )
    return commit, dirty


def _resolve_beside(deck: Path, value: str | os.PathLike[str]) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (deck.parent / path).resolve()


def _resolve_onebody_input(
    config,
    deck: Path,
    legacy_value: str | os.PathLike[str] | None,
    legacy_name: str,
) -> Path:
    """Resolve one-body component path respecting ``[gw] onebody_file`` and ``onebody.h5``."""
    explicit_ob = str(getattr(config.paths, "onebody_file", "") or "").strip()
    if explicit_ob:
        return _resolve_beside(deck, explicit_ob)
    default_legacy = (deck.parent / legacy_name).resolve()
    leg_str = str(legacy_value or "").strip()
    leg_path = _resolve_beside(deck, leg_str) if leg_str else default_legacy
    if leg_str and leg_path != default_legacy:
        return leg_path
    canon_ob = (deck.parent / "onebody.h5").resolve()
    if canon_ob.is_file():
        return canon_ob
    return leg_path


def _resolve_centroids_input(
    deck: Path,
    value: str | os.PathLike[str] | None,
    *,
    current: bool = False,
) -> Path:
    """Resolve centroids/interpolation-points path preferring canonical ``interp_points[_current].dat``."""
    canon_name = "interp_points_current.dat" if current else "interp_points.dat"
    canon = (deck.parent / canon_name).resolve()
    raw = str(value or "").strip()
    if not raw:
        return canon
    resolved = _resolve_beside(deck, raw)
    default_names = {"centroids_frac.txt", "interp_points.dat", "interp_points_current.dat"}
    if resolved.name in default_names and not resolved.is_file() and canon.is_file():
        return canon
    return resolved


_PREPROC_OUTPUT_ROLES: frozenset[str] = frozenset({
    "ISDF centroids",
    "current centroids",
    "mean-field Hamiltonian",
    "long-wave dipoles",
    "parallel transport",
})


def required_input_paths(config, deck: Path, *, n_rmu: int | None) -> tuple[InputPath, ...]:
    """Return every file path consumed by this resolved GW configuration.

    Output paths are intentionally absent.  Optional inputs appear only when
    the resolved mode selects their consumer; for example, a one-shot run
    does not need the default-named parallel-transport artifact.
    """
    rows = [
        InputPath("DFT wavefunctions", Path(config.paths.wfn_file).resolve()),
        InputPath(
            "ISDF centroids",
            _resolve_centroids_input(deck, getattr(config.paths, "centroids_file", None), current=False),
        ),
        InputPath(
            "mean-field Hamiltonian",
            _resolve_onebody_input(
                config, deck, getattr(config.paths, "kin_ion_file", None), "kin_ion.h5",
            ),
        ),
    ]
    current = getattr(config.paths, "centroids_file_current", None)
    if current:
        rows.append(InputPath(
            "current centroids",
            _resolve_centroids_input(deck, current, current=True),
        ))

    cmode = getattr(config, "compute_mode", None)
    needs_scr = (
        bool(cmode.needs_screening)
        if hasattr(cmode, "needs_screening")
        else str(getattr(cmode, "value", cmode or "tangential")).strip().lower() != "x_only"
    )
    correction = getattr(getattr(config, "head", None), "correction", "off")
    correction = str(getattr(correction, "value", correction)).lower()
    if needs_scr and correction != "off":
        source = str(getattr(config.head, "wcoul0_source", "s_tensor")).lower()
        if source == "epshead":
            rows.append(InputPath("long-wave epsilon head",
                                  (deck.parent / "eps0mat.h5").resolve()))
        else:
            dip_exp = getattr(config.paths, "dipole_file", None)
            rows.append(InputPath(
                "long-wave dipoles",
                _resolve_onebody_input(config, deck, dip_exp, "dipole.h5"),
            ))

    solver = getattr(config, "qp_solver", "")
    solver = str(getattr(solver, "value", solver)).lower()
    head_update = str(getattr(getattr(config, "sc", None),
                              "head_update", "off")).lower()
    if solver == "self_consistent" and head_update not in ("off", "dft_velocity", "none"):
        rows.append(InputPath(
            "parallel transport",
            _resolve_onebody_input(
                config, deck, getattr(config.paths, "parallel_transport_file", None),
                "parallel_transport.h5",
            ),
        ))

    hall = str(getattr(config.paths, "static_gauge_hall_file", "")).strip()
    if hall:
        rows.append(InputPath("static Hall response", _resolve_beside(deck, hall)))

    if bool(getattr(config.head, "use_bgw_vcoul", False)):
        bgw = getattr(config.head, "bgw_vcoul_file", None)
        if bgw:
            rows.append(InputPath("BerkeleyGW Coulomb matrix",
                                  _resolve_beside(deck, bgw)))
        sym_wfn = getattr(config.head, "bgw_vcoul_sym_wfn", None)
        if sym_wfn:
            rows.append(InputPath("BerkeleyGW Coulomb symmetry WFN",
                                  _resolve_beside(deck, sym_wfn)))

    if bool(getattr(config, "restart", False)):
        canon_rst = (deck.parent / "tmp" / "interactions.h5").resolve()
        if n_rmu is not None:
            legacy_rst = (deck.parent / "tmp" / f"isdf_tensors_{int(n_rmu)}.h5").resolve()
            chosen_rst = canon_rst if canon_rst.is_file() else legacy_rst
        else:
            chosen_rst = canon_rst
        rows.append(InputPath("ISDF restart tensors", chosen_rst))
    return tuple(rows)


def _print_refusal(exc: DeckDoctorError) -> None:
    print(f"DECK_DOCTOR_REFUSED {exc.rule}", file=sys.stderr)
    print(f"  got  : {exc.got}", file=sys.stderr)
    print(f"  want : {exc.want}", file=sys.stderr)
    print(f"  fix  : {exc.fix}", file=sys.stderr)


def _check_input_rows(
    rows: Sequence[InputPath],
    *,
    already_reported: set[Path] | None = None,
    deferred_roles: frozenset[str] | tuple[str, ...] = (),
) -> set[Path]:
    """Report resolved inputs and refuse before a consumer opens a missing one."""
    reported = set() if already_reported is None else set(already_reported)
    missing = []
    for row in rows:
        if row.path in reported:
            continue
        exists = row.path.is_file()
        if exists:
            status = "OK"
        elif row.role in deferred_roles:
            status = "WILL_BUILD"
        else:
            status = "MISSING"
        print(f"INPUT_FILE {status} "
              f"role={row.role!r} path={row.path}")
        reported.add(row.path)
        if not exists and row.role not in deferred_roles:
            missing.append(row)
    if missing:
        _fail(
            "LX-DECK-INPUT-MISSING",
            ", ".join(f"{row.role}={row.path}" for row in missing),
            "every file selected by the resolved deck",
            "create or relink the named input artifacts beside the deck",
        )
    return reported


def _source_root_and_runtime(source_root: Path, *, gpu: bool):
    """Import and bootstrap exactly the runtime selected by the launcher."""
    expected = (source_root / "src" / "runtime" / "__init__.py").resolve()
    if not expected.is_file():
        _fail(
            "LX-DECK-SOURCE",
            f"{source_root} has no src/runtime/__init__.py",
            "the source tree selected and printed by lx",
            "run from the intended checkout or run `lx doctor --refresh`",
        )
    source = str(source_root / "src")
    if sys.path[0] != source:
        sys.path.insert(0, source)
    import runtime

    actual = Path(runtime.__file__).resolve()
    if actual != expected:
        _fail(
            "LX-DECK-SOURCE-SEAL",
            f"runtime imported from {actual}",
            f"runtime imported from {expected}",
            "remove an ambient PYTHONPATH override; lx must put the selected "
            "checkout first",
        )
    runtime.bootstrap(platform="gpu" if gpu else "cpu")
    return runtime, actual


def _device_lines(*, gpu: bool) -> list[str]:
    if not gpu:
        return [
            "DEVICE_EXPECTED platform=Perlmutter NVIDIA A100; HBM class is "
            "allocation-specific (40/80 GB); use --gpu to measure it",
        ]
    import jax

    devices = jax.local_devices()
    if not devices:
        _fail(
            "LX-DECK-NOGPU", "JAX returned no local devices",
            "one visible CUDA device", "retry `lx doctor --deck ... --gpu`",
        )
    kinds = sorted({str(getattr(device, "device_kind", "unknown"))
                    for device in devices})
    memory = []
    for device in devices:
        stats = device.memory_stats() if hasattr(device, "memory_stats") else None
        limit = (stats or {}).get("bytes_limit", 0)
        memory.append(f"{float(limit) / 1e9:.2f} GB" if limit else "unknown")
    return [f"DEVICE_ACTUAL backend={jax.default_backend()} "
            f"kind={','.join(kinds)} memory_limit={','.join(memory)}"]


def _backend_lines(
    config,
    *,
    n_rmu: int,
    gpu: bool,
    science_mesh: tuple[int, int],
) -> list[str]:
    """Resolve live providers without pretending one GPU is a science mesh.

    Provider guards run before the true-2D geometry guard in
    :func:`distrib_la.resolve_backend`.  An explicit cuSOLVERMp request that
    reaches that geometry guard has therefore proved its live handler bundle;
    when the requested science mesh really is two-dimensional, report that
    final collective resolution as deferred to the science launch.  Every
    other refusal remains fatal.
    """
    if not gpu:
        return ["BACKEND_PROBE skipped (zero-GPU doctor; add --gpu)"]

    import jax
    import numpy as np
    from jax.sharding import Mesh
    from distrib_la import resolve_backend

    devices = jax.local_devices()
    mesh = Mesh(np.asarray(devices[:1]).reshape(1, 1), ("x", "y"))
    # On P > 1 meshes, probe both distributed solve_lu and distributed eigh
    # unconditionally so missing providers are caught before launching.
    px, py = science_mesh
    requests = ((("solve_lu", "distributed"), ("eigh", "distributed"))
                if px * py > 1 else (("eigh", "auto"),))
    lines = []
    for op, requested in requests:
        try:
            resolved = resolve_backend(op, requested, mesh, n=int(n_rmu))
            status = f"resolved={resolved}"
        except ValueError as exc:
            why = str(exc)
            px, py = science_mesh
            if "needs a true-2D mesh" in why and px >= 2 and py >= 2:
                status = (
                    "resolved=deferred-to-science-launch "
                    "live_provider=usable reason=one-GPU-probe-is-1x1")
            else:
                raise
        lines.append(
            f"BACKEND_RESOLVED op={op} requested={requested} "
            f"{status} probe_mesh=1x1 science_mesh="
            f"{science_mesh[0]}x{science_mesh[1]} n={int(n_rmu)}")
    return lines


def _tmp_filesystem_lines(config, deck: Path) -> list[str]:
    """The run's tmp/ (beside the deck) against DVS as the compute nodes see it
    (``file_io.paths.dvs_reason``: the mount, else the site profile's ``compute_dvs_roots``,
    since a login node mounts CFS as GPFS).  It fails a deck that writes the restart tensors
    there (``file_io.restart_bundle.refuse_tmp_on_dvs``, the run's own gate) and warns
    otherwise."""
    from file_io.paths import dvs_reason
    from file_io.restart_bundle import TMP_ON_DVS_FIX
    tmp = deck.parent / "tmp"
    why = dvs_reason(tmp)
    if why is None:
        return [f"TMP_FILESYSTEM OK path={tmp}"]
    if bool(getattr(config, "write_restart_tensors", False)):
        _fail("LX-DECK-TMP-DVS",
              f"tmp/ {why}, and write_restart_tensors = true writes the restart tensors there "
              "by collective MPI-IO (DVS stripe width 1; job 61163888: 440 GB at about 70 MB/s)",
              "tmp/ on striped scratch",
              f"{TMP_ON_DVS_FIX}, or set write_restart_tensors = false")
    return [f"TMP_FILESYSTEM WARNING path={tmp}: {why}; collective writes there run at DVS "
            f"stripe width 1 and one over 1 GB refuses; fix: {TMP_ON_DVS_FIX}"]


def _lu_workspace_lines(config, *, n_rmu: int, science_mesh: tuple[int, int]) -> list[str]:
    """The distributed W Dyson's cuSOLVERMp LU workspace per rank on the science mesh, from
    the shapes (``gw.w_isdf.dyson_lu_workspace``: the CUDA leg's measured rows; the line names
    the row), at the q-padded centroid count the planner prices.  A mesh cuSOLVERMp refuses
    fails a deck that asks for the distributed Dyson; under local it is reported (the run
    admits only the local Dyson)."""
    px, py = science_mesh
    if px * py <= 1:
        return []
    from gw.w_isdf import dyson_lu_workspace
    n = -(-int(n_rmu) // (px * py)) * (px * py)
    head = f"LU_WORKSPACE site=W-Dyson provider=cusolvermp mesh={px}x{py} n={n}"
    # The layout is the run's room's (distrib_la._cusolvermp.lu_one_tile), which the deck does
    # not fix: the line prices both ends, the 2 GiB getrs room and an unbounded one.
    try:
        low = dyson_lu_workspace(n, px, py)
    except ValueError as exc:
        try:
            high = dyson_lu_workspace(n, px, py, room=1 << 62)
        except ValueError:
            high = None
        if high is None:
            return [f"{head} refused (distributed W Dyson requires a square science mesh): {exc}"]
        return [f"{head} one tile per rank only, admitted where the run's room holds "
                f"{high.fixed / 1e9:.2f} GB/rank (else refused) model={high.source}"]
    high = dyson_lu_workspace(n, px, py, room=1 << 62)
    line = f"{head} bytes_per_rank={low.fixed / 1e9:.2f} GB model={low.source}"
    if high.fixed > low.fixed:
        line += (f"; one tile per rank where the run's room holds it: {high.fixed / 1e9:.2f} GB "
                 f"model={high.source}")
    return [line]


def inspect_deck(args) -> None:
    """Run the source, deck, artifact and geometry preflights."""
    deck = Path(args.deck).expanduser().resolve()
    source_root = Path(args.source_root).expanduser().resolve()
    if not deck.is_file():
        _fail(
            "LX-DECK-MISSING", f"deck={deck} is not a file",
            "one readable cohsex.in", "correct the --deck path",
        )

    _, actual_runtime = _source_root_and_runtime(source_root, gpu=args.gpu)
    commit, dirty = _git_receipt(source_root)
    print(f"SOURCE_ROOT {source_root}")
    print(f"SOURCE_COMMIT {commit} dirty_tracked={str(dirty).lower()}")
    print(f"IMPORT_ORIGIN runtime {actual_runtime}")

    from gw.gw_config import (
        LorraxConfig,
        infer_material_class,
        validate_material_inputs,
    )

    # ``resolve_hardware=False`` still constructs the complete typed config
    # and runs all cross-key validators.  It leaves only an auto memory
    # budget unresolved and treats explicit CUDA providers as requests for
    # the expected GPU execution platform, which is exactly the question a
    # zero-GPU preflight can answer honestly.
    config = LorraxConfig.from_input_file(
        str(deck),
        runtime_platform=None if args.gpu else "gpu",
        resolve_hardware=args.gpu,
    )
    print(f"DECK_PARSE_OK strict deck={deck}")

    # These files are consumed to derive later report fields.  Refuse
    # them by resolved role/path before h5py or the centroid reader can turn a
    # missing input into an unclassified FileNotFoundError.
    centroids_path = _resolve_centroids_input(
        deck, getattr(config.paths, "centroids_file", None), current=False,
    )
    early_inputs = [
        InputPath("DFT wavefunctions", Path(config.paths.wfn_file).resolve()),
        InputPath("ISDF centroids", centroids_path),
        InputPath(
            "mean-field Hamiltonian",
            _resolve_onebody_input(
                config, deck, getattr(config.paths, "kin_ion_file", None), "kin_ion.h5",
            ),
        ),
    ]
    current_centroids = (
        _resolve_centroids_input(deck, config.paths.centroids_file_current, current=True)
        if config.bispinor and config.paths.centroids_file_current
        else None
    )
    if current_centroids is not None:
        early_inputs.append(InputPath("current centroids", current_centroids))
    do_preproc = bool(getattr(config, "do_preprocessing", False))
    deferred_roles = _PREPROC_OUTPUT_ROLES if do_preproc else ()
    reported_inputs = _check_input_rows(early_inputs, deferred_roles=deferred_roles)

    from file_io.centroids import read_centroid_table
    from file_io.mf_header import read_mf_header

    header = read_mf_header(config.paths.wfn_file)
    material = infer_material_class(header.occs)
    validate_material_inputs(config, material)
    n_rmu: int | None
    if centroids_path.is_file():
        _, _, _, n_rmu = read_centroid_table(
            str(centroids_path), header.fft_grid)
    elif do_preproc:
        n_rmu = None
        print(
            f"PREPROCESSING_DEFERRED centroids={centroids_path} "
            "(will be generated in-process by restart = do_preprocessing)"
        )
    else:
        _, _, _, n_rmu = read_centroid_table(
            str(centroids_path), header.fft_grid)
    if current_centroids is not None and (current_centroids.is_file() or not do_preproc):
        try:
            read_centroid_table(str(current_centroids), header.fft_grid)
        except Exception as exc:
            _fail(
                "LX-DECK-CURRENT-CENTROIDS",
                f"centroids_file_current={current_centroids}: {type(exc).__name__}: {exc}",
                "a valid centroid table on the FFT box or a declared centroid lattice",
                "regenerate centroids_file_current with centroid.kmeans_cli",
            )
    print(f"MATERIAL_CLASS {material} source=WFN occupations")

    rows = required_input_paths(config, deck, n_rmu=n_rmu)
    _check_input_rows(rows, already_reported=reported_inputs, deferred_roles=deferred_roles)
    for line in _tmp_filesystem_lines(config, deck):
        print(line)

    print(f"CONFIG_MODE compute_mode={config.compute_mode.value} "
          f"qp_solver={config.qp_solver.value} bispinor={config.bispinor}")
    memory = config.memory
    if float(memory.per_device_gb) > 0.0:
        memory_value = f"{float(memory.per_device_gb):.2f} GB/device"
    else:
        memory_value = "auto at GPU startup"
    print("MEMORY_DIALS "
          f"per_device={memory_value}; "
          f"band={memory.band_chunk_size}; vq_g={memory.vq_g_chunk_size}")
    print(f"LINALG_DIALS {config.backend.summary()}")

    from lxkit.launcher_policy import square_mesh, validate_geometry
    validate_geometry(args.nodes, args.gpus_per_node, args.ranks,
                      site_gpus_per_node=args.site_gpus_per_node)
    px, py = square_mesh(args.ranks)
    nelec = (int(header.ifmax.max()) if header.ifmax.size
             else int((header.occs[0, 0] > 0.5).sum()))
    from types import SimpleNamespace
    config = config.with_band_request(
        SimpleNamespace(
            nelec=nelec,
            kgrid=header.kgrid,
            shift=getattr(header, "shift", None),
        ),
        print_fn=lambda *_: None,
    )
    sigma_window = nelec + int(config.ncond)
    from gw.ppm_sigma import sigma_band_axis

    band_axis = sigma_band_axis(
        sigma_window, SimpleNamespace(shape={"x": px, "y": py}),
        ansatz=config.compute_mode.value)
    print(f"GEOMETRY nodes={args.nodes} gpus_per_node={args.gpus_per_node} "
          f"ranks={args.ranks} mesh={px}x{py}")
    print(f"SIGMA_WINDOW logical={band_axis.logical} "
          f"carrier={band_axis.carrier} divisor={band_axis.divisor} "
          f"pad={band_axis.pad} nelec={nelec} "
          f"ncond={config.ncond}")

    if n_rmu is not None:
        for line in _lu_workspace_lines(config, n_rmu=n_rmu, science_mesh=(px, py)):
            print(line)
    else:
        print("LU_WORKSPACE deferred (interp_points.dat will be built by do_preprocessing)")
    for line in _device_lines(gpu=args.gpu):
        print(line)
    if n_rmu is not None:
        for line in _backend_lines(
                config, n_rmu=n_rmu, gpu=args.gpu, science_mesh=(px, py)):
            print(line)
    else:
        print("BACKEND_PLAN deferred (interp_points.dat will be built by do_preprocessing)")
    print("DECK_DOCTOR_OK")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lx doctor --deck")
    parser.add_argument("--deck", required=True)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--ranks", type=int, default=4)
    parser.add_argument("--site-gpus-per-node", type=int, default=4)
    parser.add_argument("--gpu", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        inspect_deck(args)
    except DeckDoctorError as exc:
        _print_refusal(exc)
        return 2
    except Exception as exc:  # the source validator owns its detailed text
        _print_refusal(DeckDoctorError(
            "LX-DECK-VALIDATION",
            f"{type(exc).__name__}: {exc}",
            "a strict, internally consistent deck and authenticated inputs",
            "apply the source validator's named fix above, then rerun doctor",
        ))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
