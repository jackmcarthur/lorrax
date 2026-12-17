"""``epsmat`` — BerkeleyGW ε⁻¹ files from a LORRAX GW bundle, and back.

    python3 -m gw.epsmat_cli -i epsmat.in

``mode = export`` writes ``eps0mat.h5`` / ``epsmat.h5`` (BerkeleyGW 4.0,
static, complex) from the bundle's V, W(0) and ζ, one q at a time; Sigma
and Kernel read them in place of their own epsilon run.  ``mode = project``
reads BerkeleyGW's files on the same WFN and writes a copy of the bundle
whose ``W0_qmunu`` is BerkeleyGW's screening projected on the bundle's ζ.
The equations are ``docs/theory/bgw_epsmat_export.md``; the keys are the
``[epsmat]`` section of ``docs/input_reference.md``.
"""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    """The CLI: the input file, the schema; every physical choice is in the file."""
    p = argparse.ArgumentParser(
        allow_abbrev=False,
        description="Convert between LORRAX W_μν and BerkeleyGW eps^-1(G,G').")
    p.add_argument("-i", "--input", help="the [epsmat] input file")
    p.add_argument("--report-file", default="epsmat.out",
                   help="human-readable calculation report (default: epsmat.out; "
                        "relative paths resolve inside output_dir)")
    p.add_argument("--summary", default=None,
                   help="optional JSON receipt output path (none written by default)")
    p.add_argument("--print-schema", action="store_true",
                   help="list every input-file key with its default and exit")
    return p


if __name__ == "__main__":
    # Argv is answered before any runtime exists — runtime/cli_seam.py.
    from runtime.cli_seam import refuse_bad_argv
    refuse_bad_argv(build_parser())

from runtime import debug_print, initialize_communicator_stack  # noqa: E402

import json                                                    # noqa: E402
import os                                                      # noqa: E402

from common import timing                                      # noqa: E402
from common.log import get_logger                              # noqa: E402
from gw.epsmat_config import EPSMAT_DEFAULTS, EpsmatConfig     # noqa: E402
from runtime.run_session import RunSession                     # noqa: E402

log = get_logger(__name__)

from typing import TYPE_CHECKING  # noqa: E402

RUNTIME = None
_DEPS_LOADED = False
_DEFERRED_EXPORTS = frozenset({"barrier", "process_rank"})

if TYPE_CHECKING:
    from typing import Any
    _LAZY: Any = None
    barrier = process_rank = _LAZY

_EPSMAT_EXPORT_STAGES = (
    ("Export eps^-1(G,G')", "epsmat.export", [
        ("open source", "open_source"),
        ("q plan & skeleton", "plan", "skeleton"),
        ("q algebra & zeta face", "q_algebra", "zeta_face", "q0_wings"),
        ("eps^-1 block & write", "epsinv_block", "write_slab", "diagonals"),
        ("roundtrip gate", "roundtrip_gate"),
    ]),
)

_EPSMAT_PROJECT_STAGES = (
    ("Project BGW eps^-1 -> W", "epsmat.project", [
        ("open source", "open_source"),
        ("q basis & whiten", "q_basis_and_whiten"),
        ("project block & gate", "project_block", "passivity_gate"),
        ("write slab", "write_slab"),
    ]),
)


def _load_deps():
    global _DEPS_LOADED
    if _DEPS_LOADED:
        return
    from common.collectives import barrier, process_rank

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


def _print_schema() -> None:
    """Print every ``[epsmat]`` key and its default directly to stdout (no logger prefix)."""
    print("[epsmat] input-file schema — section [epsmat]")
    for key, default in EPSMAT_DEFAULTS.items():
        shown = "<required>" if default is None else repr(default)
        print(f"  {key:<18} {shown}")


def _json_safe(x):
    """Plain-JSON copy of a figures tree: complex as ``[re, im]``, numpy as Python."""
    import numpy as np
    if isinstance(x, dict):
        return {str(k): _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in (x.tolist() if isinstance(x, np.ndarray) else x)]
    if isinstance(x, (complex, np.complexfloating)):
        return [float(x.real), float(x.imag)]
    if isinstance(x, np.generic):
        return x.item()
    return x


def _parameter_rows(cfg: EpsmatConfig) -> list[tuple[str, str, str]]:
    rows = [
        ("mode", cfg.mode, "deck"),
        ("source_restart", cfg.source_restart, "deck"),
        ("parent_input_file", cfg.parent_input_file, "deck"),
        ("output_dir", cfg.output_dir, "deck"),
        ("rcond", f"{cfg.rcond:g}", "deck"),
    ]
    if cfg.mode == "export":
        rows.append(("files", " ".join(cfg.files), "deck"))
        if cfg.epsmat_ecut > 0.0:
            rows.append(("epsmat_ecut", f"{cfg.epsmat_ecut:g} Ry", "deck"))
        rows.append(("q0_head / wings", f"{cfg.q0_head} / {cfg.q0_wings}", "deck"))
    else:
        rows.append(("head_mode", cfg.head_mode, "deck"))
    if cfg.bgw_reference:
        rows.append(("bgw_reference", cfg.bgw_reference, "deck"))
    return rows


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.print_schema:
        _print_schema()
        return 0
    if not args.input:
        build_parser().error("-i/--input is required (an [epsmat] file)")
    _ensure_runtime()
    cfg = EpsmatConfig.from_input_file(args.input)
    mesh = RUNTIME.mesh
    report_path = (
        os.path.abspath(args.report_file)
        if os.path.isabs(args.report_file)
        else os.path.join(cfg.output_dir, args.report_file)
    )
    purpose = (
        "BerkeleyGW eps^-1(G,G') export"
        if cfg.mode == "export"
        else "BerkeleyGW eps^-1(G,G') projection"
    )
    stage_specs = (
        _EPSMAT_EXPORT_STAGES if cfg.mode == "export" else _EPSMAT_PROJECT_STAGES
    )

    from common.preprocessing_output import ScientificProductionReport, StageSequence
    from gw.epsmat_export import run_epsmat_export, run_epsmat_projection

    with RunSession(
        RUNTIME,
        "epsmat",
        ScientificProductionReport,
        report_path,
        stages=stage_specs,
        driver="epsmat",
        purpose=purpose,
    ) as run, StageSequence(1) as stages:
        report = run.report
        report.begin(input_file=args.input)
        report.devices(mesh_role="basis axes X x Y")
        report.parameters(_parameter_rows(cfg))

        stage_title = (
            "Export W_munu -> BerkeleyGW eps^-1(G,G')"
            if cfg.mode == "export"
            else "Project BerkeleyGW eps^-1(G,G') -> W_munu"
        )
        stages.begin(1, stage_title, name=f"epsmat.{cfg.mode}")
        result_rows: list[tuple[str, str]] = []
        file_rows: list[tuple[str, str, str]] = [
            ("epsmat input", "read", os.path.abspath(args.input)),
            ("parent GW deck", "read", cfg.parent_input_file),
            ("source restart", "read", cfg.source_restart),
        ]
        if cfg.bgw_reference:
            file_rows.append(("BGW reference", "read", cfg.bgw_reference))

        if cfg.mode == "export":
            result = run_epsmat_export(cfg, mesh)
            for name, r in result.items():
                worst = max(q["projection_err"] for q in r["q"])
                result_rows.append((
                    name,
                    f"{len(r['q'])} q, ecuts {r['ecuts']} Ry, worst block identity {worst:.2e}",
                ))
                file_rows.append((f"BerkeleyGW {name}", "written", r["path"]))
            stages.result(f"Wrote {', '.join(result.keys())}")
        else:
            result = run_epsmat_projection(cfg, mesh)
            rels = [q["static"]["rel_Wc_bgw_vs_lorrax"] for q in result["q"]
                    if q["static"]["rel_Wc_bgw_vs_lorrax"] is not None]
            names = " and ".join(f["dataset"] for f in result["frequencies"])
            cmp_txt = (
                f"max |Wc_BGW - Wc_LX|/|Wc_LX| = {max(rels):.4e}"
                if rels else "no LORRAX W(0) in bundle to compare"
            )
            result_rows.append(("projected screening", f"{names} on {len(result['q'])} stored q ({cmp_txt})"))
            if "head_pathway" in result:
                w0_ry = complex(result["whead"][0]).real if result.get("whead") else 0.0
                lr_txt = "W0_lr written" if result.get("w0_lr_written") else "W0_lr skipped"
                result_rows.append((
                    "q -> 0 head pathway",
                    f"{result['head_pathway']} (whead[0] = {w0_ry:.4f} Ry*bohr^3, {lr_txt})",
                ))
            file_rows.append(("projected restart", "written", result["path"]))
            stages.result(f"Projected {names} on {len(result['q'])} q")
        stages.end()
        report.results(result_rows)

        if args.summary:
            from common.collectives import rank0_atomic_file_transaction

            summary_path = (
                os.path.abspath(args.summary)
                if os.path.isabs(args.summary)
                else os.path.join(cfg.output_dir, args.summary)
            )

            def _write_summary(staging: str) -> None:
                stages_map = {str(r["name"]): float(r["inclusive"]) for r in timing.records() if r["depth"] <= 1}
                with open(staging, "w", encoding="utf-8") as f:
                    json.dump(_json_safe({
                        "mode": cfg.mode,
                        "config": cfg.describe().splitlines(),
                        "stages": stages_map,
                        "result": result,
                    }), f, indent=1)

            def _validate_summary(staging: str) -> None:
                with open(staging, "r", encoding="utf-8") as f:
                    json.load(f)

            rank0_atomic_file_transaction(
                summary_path,
                stage="epsmat.summary_written",
                write=_write_summary,
                validate_file=_validate_summary,
            )
            file_rows.append(("JSON summary", "written", summary_path))

        run.complete(files=file_rows)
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
