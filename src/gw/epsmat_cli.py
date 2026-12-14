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
    p.add_argument("--print-schema", action="store_true",
                   help="list every input-file key with its default and exit")
    return p


if __name__ == "__main__":
    # Argv is answered before any runtime exists — runtime/cli_seam.py.
    from runtime.cli_seam import refuse_bad_argv
    refuse_bad_argv(build_parser())

from runtime import initialize_communicator_stack

from common import timing                                    # noqa: E402
from common.log import get_logger
from gw.epsmat_config import EPSMAT_DEFAULTS, EpsmatConfig   # noqa: E402

log = get_logger(__name__)

from typing import TYPE_CHECKING  # noqa: E402

RUNTIME = None
_DEPS_LOADED = False
_DEFERRED_EXPORTS = frozenset({"barrier", "process_rank"})

if TYPE_CHECKING:
    from typing import Any
    _LAZY: Any = None
    barrier = process_rank = _LAZY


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
        RUNTIME = initialize_communicator_stack()
    _load_deps()
    return RUNTIME


def __getattr__(name: str):
    if name in _DEFERRED_EXPORTS:
        _load_deps()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["build_parser", "main"]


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


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.print_schema:
        for key, default in EPSMAT_DEFAULTS.items():
            log.info(f"  {key:<18} {'<required>' if default is None else repr(default)}")
        return 0
    if not args.input:
        build_parser().error("-i/--input is required (an [epsmat] file)")
    _ensure_runtime()
    timing.reset()
    rank0 = process_rank() == 0
    cfg = EpsmatConfig.from_input_file(args.input)
    mesh = RUNTIME.mesh
    log.info("=" * 72)
    log.info(f"LORRAX epsmat — {cfg.mode}: "
           + ("W_μν -> BerkeleyGW eps^-1(G,G')" if cfg.mode == "export"
              else "BerkeleyGW eps^-1(G,G') -> W_μν"))
    log.info("=" * 72)
    log.info(cfg.describe())
    log.info(f"  mesh               {dict(mesh.shape)} on {RUNTIME.n_devices} device(s)")
    log.info("-" * 72)

    from gw.epsmat_export import run_epsmat_export, run_epsmat_projection

    with timing.section(f"epsmat.{cfg.mode}"):
        if cfg.mode == "export":
            result = run_epsmat_export(cfg, mesh)
            for name, r in result.items():
                worst = max(q["projection_err"] for q in r["q"])
                log.info(f"  wrote {r['path']}: {len(r['q'])} q, ecuts {r['ecuts']} Ry, "
                       f"worst block identity {worst:.2e}")
        else:
            result = run_epsmat_projection(cfg, mesh)
            rels = [q["static"]["rel_Wc_bgw_vs_lorrax"] for q in result["q"]
                    if q["static"]["rel_Wc_bgw_vs_lorrax"] is not None]
            names = " and ".join(f["dataset"] for f in result["frequencies"])
            log.info(f"  wrote {result['path']}: {names} from BerkeleyGW on "
                   f"{len(result['q'])} stored q"
                   + (f"; max |Wc_BGW − Wc_LX|/|Wc_LX| = {max(rels):.4e}" if rels else
                      "; no LORRAX W(0) in the bundle to compare"))
    import json
    import os
    from common.collectives import rank0_transaction
    from file_io.commit_state import _reserve_staging_path

    receipt = os.path.join(cfg.output_dir, f"epsmat_{cfg.mode}.json")

    def _write_receipt():
        stages = {str(r["name"]): float(r["inclusive"]) for r in timing.records() if r["depth"] <= 1}
        staging = _reserve_staging_path(receipt)
        try:
            with open(staging, "w", encoding="utf-8") as f:
                json.dump(_json_safe({"mode": cfg.mode, "config": cfg.describe().splitlines(),
                                      "stages": stages, "result": result}), f, indent=1)
            os.replace(staging, receipt)
        except BaseException:
            try:
                os.unlink(staging)
            except OSError:
                pass
            raise
        log.info(f"  receipt {receipt}")
        timing.report(print_fn=print, title="--- epsmat timing (s) ---", max_depth=2)

    rank0_transaction(receipt, stage="epsmat.outputs_written", write=_write_receipt, mesh=mesh)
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
