"""``downfold`` — compress a finished GW calculation onto a smaller ISDF basis.

Run a GW calculation ONCE with thousands of bands and a large centroid set,
then run optical BSE (including ``kgrid_fine`` with ``w_head_densify = srlr``)
and finite-Q exciton bands on the retained BSE window far more cheaply.
This driver streams the parent restart bundle 1-q at a time natively on the
parent's ``Q_ibz`` wedge, computes the overlap transfer
``T_q = S_SS(q)^+ S_SL(q)`` onto either fresh BSE-window centroids
(``mode = overlap``, default) or an orbit-closed parent subset
(``mode = cur``), transports ``V_q``, ``W0_q``, ``G0``, covariant
``head_wing_L/R``, ``W0_lr`` (enabling fine-grid ``srlr`` densification),
and optional ``zeta_q.h5``, and stages a ready-to-run ``bse.in`` deck beside
the child bundle.

    python3 -m gw.downfold_cli -i downfold.in [--report-file downfold.out]

It takes its own ``[downfold]`` input file, not a GW ``[cohsex]`` deck.
``docs/downfold.md`` documents the equations and workflow;
``gw/downfold_config.py`` owns the schema; ``--print-schema`` prints every
accepted key with its default without starting JAX.
"""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    """Build the JAX-free CLI parser (shared with ``runtime.cli_seam``).

    Deliberately thin: every physical knob lives in the ``[downfold]`` input
    file so it stays recorded beside the run.
    """
    p = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Downfold a GW restart bundle onto a smaller ISDF basis.",
    )
    p.add_argument(
        "-i", "--input",
        help="the downfold input file (a [downfold] section)",
    )
    p.add_argument(
        "--report-file",
        default="downfold.out",
        help="human-readable calculation report (default: downfold.out; "
             "relative paths resolve inside output_restart, or beside the "
             "input file if output_restart is unset)",
    )
    p.add_argument(
        "--px", type=int, default=None,
        help="mesh rows; default = the run's square startup mesh",
    )
    p.add_argument(
        "--py", type=int, default=None,
        help="mesh columns; must equal --px (square meshes only)",
    )
    p.add_argument(
        "--print-schema", action="store_true",
        help="list every input-file key with its default and exit",
    )
    return p


if __name__ == "__main__":
    # Argv is answered before any runtime exists — runtime/cli_seam.py.
    from runtime.cli_seam import refuse_bad_argv
    refuse_bad_argv(build_parser())

from runtime import debug_print, initialize_communicator_stack  # noqa: E402

import configparser                                           # noqa: E402
import os                                                     # noqa: E402
from typing import TYPE_CHECKING                              # noqa: E402

from common.log import get_logger                             # noqa: E402
from runtime.run_session import RunSession                    # noqa: E402

log = get_logger(__name__)

RUNTIME = None
_DEPS_LOADED = False
_DEFERRED_EXPORTS = frozenset({
    "barrier", "process_rank", "DOWNFOLD_DEFAULTS", "DownfoldConfig",
})

if TYPE_CHECKING:
    from typing import Any
    _LAZY: Any = None
    barrier = process_rank = DOWNFOLD_DEFAULTS = DownfoldConfig = _LAZY


def _load_deps():
    global _DEPS_LOADED
    if _DEPS_LOADED:
        return
    from common.collectives import barrier, process_rank
    from gw.downfold_config import DOWNFOLD_DEFAULTS, DownfoldConfig

    _ns = locals()
    for _k in _DEFERRED_EXPORTS:
        globals().setdefault(_k, _ns[_k])
    _DEPS_LOADED = True


def _ensure_runtime():
    global RUNTIME
    if RUNTIME is None:
        RUNTIME = initialize_communicator_stack(print_fn=debug_print)
    _load_deps()
    return RUNTIME


def __getattr__(name: str):
    if name in _DEFERRED_EXPORTS:
        _load_deps()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["build_parser", "main"]


def _resolve_report_path(input_file: str, report_file: str) -> str:
    """Resolve ``--report-file``: absolute as given, else under ``output_restart`` (fallback: input dir)."""
    if os.path.isabs(report_file):
        return os.path.abspath(report_file)
    input_abs = os.path.abspath(input_file)
    input_dir = os.path.dirname(input_abs) or "."
    cp = configparser.ConfigParser(inline_comment_prefixes=("#",))
    try:
        with open(input_abs, "r", encoding="utf-8", errors="replace") as fh:
            cp.read_string(fh.read())
        if cp.has_section("downfold") and cp.has_option("downfold", "output_restart"):
            out_raw = cp.get("downfold", "output_restart").strip()
            if out_raw:
                out_dir = (
                    out_raw if os.path.isabs(out_raw)
                    else os.path.normpath(os.path.join(input_dir, out_raw))
                )
                return os.path.join(out_dir, report_file)
    except (OSError, configparser.Error):
        pass
    return os.path.join(input_dir, report_file)


def _load_downfold_defaults_static() -> dict:
    """Read ``DOWNFOLD_DEFAULTS`` from sibling source without importing JAX."""
    import ast
    from pathlib import Path
    gw_dir = Path(__file__).resolve().parent
    ns: dict = {}
    for fname, target in (("downfold.py", "DEFAULT_RCOND"),
                          ("downfold_config.py", "DOWNFOLD_DEFAULTS")):
        tree = ast.parse((gw_dir / fname).read_text(encoding="utf-8"), filename=fname)
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == target for t in node.targets
            ):
                exec(compile(ast.Module(body=[node], type_ignores=[]), fname, "exec"), ns)
                break
    return ns["DOWNFOLD_DEFAULTS"]


def _print_schema() -> None:
    """Print every ``[downfold]`` key and its default directly to stdout (JAX-free)."""
    defaults = (
        globals()["DOWNFOLD_DEFAULTS"]
        if "DOWNFOLD_DEFAULTS" in globals()
        else _load_downfold_defaults_static()
    )
    _required = frozenset({"source_restart", "output_restart"})
    _retired = frozenset({"n_val", "n_cond"})
    print("[downfold] input-file schema — section [downfold]")
    for key, default in defaults.items():
        if key in _retired:
            shown = "<retired>"
        elif default is None:
            shown = "<required, no default>" if key in _required else "<unset>"
        elif default == "":
            shown = "<empty>"
        else:
            shown = repr(default)
        print(f"  {key:<24} {shown}")
    print(
        "Every key is documented in gw/downfold_config.py and in "
        "docs/downfold.md.  Unknown keys are REFUSED, not ignored."
    )


def resolve_downfold_linalg(cfg, *, downfold_input: str | None = None) -> str:
    """Resolve ``linalg`` for downfold from the downfold/parent deck (default ``'auto'``)."""
    import configparser
    import os

    valid = ("local", "distributed", "auto")
    direct = getattr(cfg, "linalg", None)
    if direct is not None:
        val = str(direct).strip().lower()
        if val in valid:
            return val

    def _peek_ini_linalg(path: str | None, section: str) -> str | None:
        if not path or not os.path.isfile(path):
            return None
        if section == "cohsex":
            from gw.downfold_config import read_parent_cohsex_section
            sec = read_parent_cohsex_section(path)
            if sec is not None and "linalg" in sec:
                raw = sec["linalg"].strip().lower()
                if raw in valid:
                    return raw
            return None
        cp = configparser.ConfigParser(inline_comment_prefixes=("#",))
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                cp.read_string(fh.read())
        except (OSError, configparser.Error):
            return None
        if cp.has_section(section) and cp.has_option(section, "linalg"):
            raw = cp.get(section, "linalg").strip().lower()
            if raw in valid:
                return raw
        return None

    from_df = _peek_ini_linalg(downfold_input, "downfold")
    if from_df is not None:
        return from_df
    parent_input = getattr(cfg, "parent_input_file", "") or ""
    from_parent = _peek_ini_linalg(parent_input, "cohsex")
    if from_parent is not None:
        return from_parent
    return "auto"


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.print_schema:
        _print_schema()
        return 0
    if not args.input:
        build_parser().error("-i/--input is required (a [downfold] file)")

    _ensure_runtime()

    from common.memory_plan import build_downfold_memory_plan, device_memory_limits
    from common.preprocessing_output import StageSequence
    from common.report_blocks import Message
    from gw.downfold_report import (
        DOWNFOLD_STAGES,
        DownfoldProductionReport,
        downfold_file_rows,
        peek_downfold_memory_inputs,
    )

    report_path = _resolve_report_path(args.input, args.report_file)
    with RunSession(
        RUNTIME,
        "downfold",
        DownfoldProductionReport,
        report_path,
        stages=DOWNFOLD_STAGES,
    ) as run, StageSequence(5) as stages:
        report = run.report
        report.begin(input_file=args.input)
        report.devices(mesh_role="basis axes X x Y")

        cfg = DownfoldConfig.from_input_file(args.input, print_fn=report.legacy_print)

        mesh = RUNTIME.mesh
        if args.px is not None or args.py is not None:
            if args.px is None or args.py is None:
                build_parser().error("--px and --py must be given together")
            mesh = RUNTIME.reshape(int(args.px), int(args.py), print_fn=report.legacy_print)

        df_linalg = resolve_downfold_linalg(cfg, downfold_input=args.input)

        # Pre-flight MEMORY PLAN + INPUT PARAMETERS on rank 0 (fast host-only HDF5 header read)
        from common.collectives import rank0_transaction

        def _preflight_memory_plan():
            preflight = peek_downfold_memory_inputs(cfg)
            budget_b, limit_b, total_b, backend, _ = device_memory_limits(RUNTIME)
            if float(cfg.memory_per_device_gb or 0.0) > 0.0:
                budget_b = float(cfg.memory_per_device_gb) * 1e9
                if limit_b <= 0.0:
                    limit_b = budget_b
                if total_b <= 0.0:
                    total_b = limit_b
            mesh_shape = (int(mesh.shape["x"]), int(mesh.shape["y"]))
            plan = build_downfold_memory_plan(
                mu_large=int(preflight["mu_large"]),
                mu_small=int(preflight["mu_small"]),
                nk_parent=int(preflight["nk_parent"]),
                nk_tot=int(preflight["nk_tot"]),
                nq_disk=int(preflight["nq_disk"]),
                nb_window=int(preflight["nb_window"]),
                nb_parent=int(preflight["nb_parent"]),
                nspinor=int(preflight["nspinor"]),
                mode=cfg.mode,
                report_residual=bool(cfg.report_residual),
                mesh_shape=mesh_shape,
                budget_bytes=budget_b,
                limit_bytes=limit_b,
                total_bytes=total_b,
                backend=backend,
                linalg=df_linalg,
            )
            report.memory_plan(plan)
            report.input_parameters(cfg, preflight)

        rank0_transaction(
            str(cfg.source_restart),
            stage="downfold.preflight_memory_plan",
            write=_preflight_memory_plan,
        )

        # Imported HERE, after pre-flight validation & MEMORY PLAN, so bad inputs
        # refuse before paying heavy kernel import cost.
        from gw.downfold_run import run_downfold

        result = run_downfold(
            cfg, mesh, print_fn=report.legacy_print, stages=stages, linalg=df_linalg
        )
        stages.end()

        report.downfold_results(cfg, result)
        if getattr(result.selection, "requested_auto", False) and cfg.mode == "cur":
            from gw.downfold import AUTO_HAZARD

            report.warn(
                Message(
                    "WARNING",
                    "downfold_auto_rank_ceiling",
                    "mu_small = auto in cur mode sized this run by rank, not accuracy",
                    lines=(AUTO_HAZARD,),
                    fix="validate parent vs child BSE eigenvalues and raise mu_small if needed",
                    stage="Small ISDF basis",
                )
            )
        barrier("downfold.outputs_written")
        run.complete(files=downfold_file_rows(cfg, result))
    return 0


def cli_main(argv=None) -> int:
    """Console-script entry point: validate argv pre-runtime, run, and finalize."""
    from runtime.cli_seam import refuse_bad_argv
    from runtime import run_main_and_finalize

    refuse_bad_argv(build_parser(), argv)
    run_main_and_finalize(lambda: main(argv))
    return 0


if __name__ == "__main__":
    cli_main()
