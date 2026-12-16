"""``python -m bse.bsemat_cli``: LORRAX static W -> BerkeleyGW 4.0 bsemat.h5.

    python3 -u -m bse.bsemat_cli -i cohsex.in --wfn-co WFN_co.h5 \\
        [--bgw-eps epsmat.h5] [--gauge map identity] \\
        [--q0-body head-less dipole] [--mu-small off|N|Nx|auto ...] [--downfold-rcond R] \\
        [--wfnq-co WFNq_co.h5] [-o bsemat.h5]

The kernel's settings are kernel.x's keys in the deck: ``number_val_bands``,
``number_cond_bands`` (required), ``extended_kernel`` (default false: the TDA
blocks) and ``exciton_Q_shift Qflag Qx Qy Qz`` (default ``1 0 0 0``).

``-i`` is the producer GW deck. Its run directory holds the restart
(``tmp/isdf_tensors_*.h5``: a static-Dyson ``W0_qmunu``, ``V_qmunu`` and, beside
it, ``zeta_q.h5``). ``--wfn-co`` is the explicit full-grid coarse WFN that
BerkeleyGW's absorption reads (``no_symmetries_coarse_grid``); the kernel is
written in its coefficient gauge and on its k order. ``--bgw-eps`` is the
``epsmat.h5`` whose q list BerkeleyGW's kernel would fold. It fixes the head
slot at zone-boundary ties exactly as ``kernel.x`` does; without it the
restart's full q grid stands in, including q whose wedge representative needs
an antiunitary action. ``--gauge identity`` (``--no-gauge-map``) writes
LORRAX's own Bloch gauge, the red twin of the gauge test. ``--q0-body dipole`` adds
BerkeleyGW's 3-D q0 body term from the bundle's stored q → 0 wings
(``head_wing_L``/``R``, ``S_cart_head``, ``S_cart_head_direct``). ``--mu-small``
(default ``off``) first downfolds the restart onto μ_S of its centroids against
the file's own band window (the ``gw.downfold`` driver's selection and transfer,
docs/downfold.md) and builds the rows by GEMMs over the small W.

``exciton_Q_shift Qflag Qx Qy Qz`` (crystal) writes kernel.x's finite-momentum
kernel on the same coarse k count, with kernel.x's sign: Q = -(Qx, Qy, Qz) is the
exciton momentum, and file row k holds the electron at k (WFN_co) and the hole at
k − Q, the pair |v k−Q, c k⟩ of ``bse.exciton_bands``' |v k, c k+Q⟩. Qflag 1 is
Q = 0. Qflag 2: Q on the restart grid, both legs the restart's. Qflag 0: off the
grid, WFN_co is the restart grid shifted by +Q, its states come from the
htransform, the hole gauge from ``--wfnq-co`` and the exchange tile from the per-Q
ζ refit. docs/theory/bgw-bsemat-export.md#finite-q.

Several files from one load: ``--gauge``, ``--q0-body`` and ``--mu-small`` each
take one or more values, and the run writes one file per combination
(``bse.bsemat_export.run_bsemat_exports``):
the restart is read, the head split solved and the gauge fitted once, and the row
kernels compile once per file shape. One combination writes ``-o``; several write
``<stem>_<tag><ext>``, the tag naming each varying value (``map``/``nomap``, ``q0hl``/``q0dip``, ``mu<value>``). Each file gets
``<file>.json`` (gates, Frobenius norms and ``stages``, the per-stage walls in s);
rank 0 prints the stage table (``common.timing``) at the end.
Physics and conventions:
docs/theory/bgw-bsemat-export.md.
"""
import argparse
import itertools
import os

#: File-name tag of each multi-valued flag value (``--mu-small`` values: ``mu<value>``).
TAGS = {"tda": "tda", "extended": "ext", "map": "map", "identity": "nomap",
        "head-less": "q0hl", "dipole": "q0dip"}


def build_parser():
    ap = argparse.ArgumentParser(prog="bse.bsemat_cli", allow_abbrev=False,
                                 description="LORRAX static W -> BerkeleyGW 4.0 bsemat.h5")
    ap.add_argument("-i", "--input", required=True, help="producer GW deck (INI or lorrax.toml)")
    ap.add_argument("--wfn-co", default=None,
                    help="explicit full-grid coarse WFN (BerkeleyGW WFN_co; or [bsemat] wfn_co)")
    ap.add_argument("--bgw-eps", default=None,
                    help="BerkeleyGW epsmat.h5 whose q list fixes the head slot of zone-boundary ties")
    ap.add_argument("--gauge", nargs="+", choices=("map", "identity"), default=None,
                    help="psi gauge(s): map = the coarse WFN's coefficient gauge (default); identity = "
                         "LORRAX's Bloch gauge (red twin of the gauge test)")
    ap.add_argument("--no-gauge-map", action="store_true", help="= --gauge identity")
    ap.add_argument("--q0-body", nargs="+", choices=("head-less", "dipole"), default=["head-less"],
                    help="q = 0 body(ies): head-less Γ W, or + the 3-D dipole term from the bundle's stored wings")
    ap.add_argument("--q0-vector", type=float, nargs=3, default=None, metavar=("Q1", "Q2", "Q3"),
                    help="BerkeleyGW q0 (crystal) for --q0-body dipole; default: eps0mat.h5 beside --bgw-eps")
    ap.add_argument("--mu-small", nargs="+", default=["off"],
                    help="one or more downfold requests, each run on the file's band window before the "
                         "rows: an integer, 'kx' = k x N_b with N_b = n_val + n_cond, 'auto' (the "
                         "eigenvalue-rank ceiling), or 'off' (default: rows on the parent's centroids; "
                         "docs/theory/bgw-bsemat-export.md#downfold has the measured accuracy)")
    ap.add_argument("--downfold-rcond", type=float, default=None,
                    help="downfold transfer cut, relative eigenvalue (default: gw.downfold's 1e-8)")
    ap.add_argument("--wfnq-co", default=None,
                    help="exciton_Q_shift Qflag 0 only: the restart grid's explicit WFN, BerkeleyGW's "
                         "WFNq_co (the hole leg's coefficient gauge)")
    ap.add_argument("-o", "--output", default="bsemat.h5",
                    help="output file; with several combinations, the <stem><ext> of <stem>_<tag><ext>")
    ap.add_argument("--report-file", default="bsemat.out",
                    help="human-readable calculation report (default: bsemat.out; "
                         "relative paths resolve beside --output)")
    ap.add_argument("--summary", default=None,
                    help="optional JSON summary path (none written by default)")
    return ap


def apply_bsemat_toml(ap, a, argv=None) -> dict:
    """Merge optional ``[bsemat]`` defaults from ``lorrax.toml`` onto ``a`` (CLI > ``[bsemat]`` > defaults)."""
    from common.deck_toml import explicit_cli_dests, extract_bsemat_toml, is_toml_deck

    bm: dict = {}
    if a.input and is_toml_deck(a.input):
        try:
            bm = extract_bsemat_toml(a.input)
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
        explicit = explicit_cli_dests(ap, argv)
        for key in ("wfn_co", "bgw_eps", "q0_body", "q0_vector", "mu_small",
                    "downfold_rcond", "wfnq_co", "output", "summary"):
            if key in bm and key not in explicit:
                setattr(a, key, bm[key])
        if "gauge" in bm and "gauge" not in explicit and "no_gauge_map" not in explicit:
            a.gauge = bm["gauge"]
    if not a.wfn_co:
        ap.error("--wfn-co is required (or set wfn_co in [bsemat] of -i lorrax.toml)")
    return bm


def kernel_settings(ap, a, argv=None):
    """kernel.x's deck keys onto ``a``: ``n_val``, ``n_cond``, ``extended_kernel``,
    ``exciton_Q`` (the exciton momentum, ``-(Qx, Qy, Qz)`` of ``exciton_Q_shift``)."""
    from .bse_deck import (DeckError, Key, deck_params, read_settings,
                           refuse_retired_keys, refuse_retired_solver)
    bm = apply_bsemat_toml(ap, a, argv)
    keys = {"number_val_bands": Key("n_val", "int"),
            "number_cond_bands": Key("n_cond", "int"),
            "extended_kernel": Key("extended_kernel", "bool"),
            "exciton_Q_shift": Key("exciton_Q_shift", "floats")}
    defaults = argparse.Namespace(n_val=bm.get("n_val"), n_cond=bm.get("n_cond"),
                                  extended_kernel=bool(bm.get("extended_kernel", False)),
                                  exciton_Q_shift=bm.get("exciton_q_shift", [1.0, 0.0, 0.0, 0.0]))
    req = tuple(
        k for k, bk in (("number_val_bands", "n_val"), ("number_cond_bands", "n_cond"))
        if bk not in bm
    )
    try:
        params, named = deck_params(a.input)
        refuse_retired_keys(params, named)        # GATE bse_retired_key, as bse_jax
        refuse_retired_solver(params, named)
        settings, _ = read_settings(a.input, defaults, keys,
                                    required=req,
                                    params=params, named=named)
    except DeckError as exc:
        ap.error(str(exc))
    if "n_val" in bm:
        settings.n_val = bm["n_val"]
    if "n_cond" in bm:
        settings.n_cond = bm["n_cond"]
    if "extended_kernel" in bm:
        settings.extended_kernel = bm["extended_kernel"]
    if "exciton_q_shift" in bm:
        settings.exciton_Q_shift = bm["exciton_q_shift"]
    shift = settings.exciton_Q_shift
    if len(shift) != 4 or shift[0] not in (0.0, 1.0, 2.0):
        ap.error(f"exciton_Q_shift takes Qflag Qx Qy Qz with Qflag 0, 1 or 2; got {shift}")
    qflag, q_shift = int(shift[0]), [float(x) for x in shift[1:]]
    if qflag == 1 and any(q_shift):
        ap.error("exciton_Q_shift Qflag 1 is the Q = 0 kernel; give Qx Qy Qz = 0 0 0")
    if qflag == 0 and a.wfnq_co is None:
        ap.error("exciton_Q_shift Qflag 0 reads the hole leg's gauge from WFNq_co: pass --wfnq-co")
    if qflag != 0 and a.wfnq_co is not None:
        ap.error("--wfnq-co is read by exciton_Q_shift Qflag 0 only")
    a.n_val, a.n_cond = settings.n_val, settings.n_cond
    a.extended_kernel = settings.extended_kernel
    a.exciton_Q = [-x + 0.0 for x in q_shift]
    a.exciton_qflag = qflag


def mu_small_of(spec, n_b):
    """``--mu-small`` -> the downfold request: None (off), "auto", or a point count."""
    t = str(spec).strip().lower()
    if t == "off":
        return None
    if t == "auto":
        return "auto"
    if t.endswith("x"):
        return int(round(float(t[:-1]) * n_b))
    return int(t)


def file_combinations(ap, a):
    """The files of one run, one dict per combination of the multi-valued flags (no runtime).

    Axes: the kernel form (``extended_kernel``, one value), ``--gauge`` (or
    ``--no-gauge-map``), ``--q0-body``, ``--mu-small``. One combination writes
    ``-o``; several write ``<stem>_<tag><ext>``, the tag naming each axis that
    varies (``TAGS``).  Contradictory or repeated values end the process through
    ``ap.error``.
    """
    if a.no_gauge_map and a.gauge:
        ap.error("--no-gauge-map is --gauge identity; give one of them")
    axes = (["extended"] if getattr(a, "extended_kernel", False) else ["tda"],
            a.gauge or (["identity"] if a.no_gauge_map else ["map"]),
            list(a.q0_body), list(a.mu_small))
    for flag, vals in zip(("extended_kernel", "--gauge", "--q0-body", "--mu-small"), axes):
        if len({str(v).strip().lower() for v in vals}) != len(vals):
            ap.error(f"{flag} repeats a value: {vals}")
    for v in a.mu_small:
        try:
            mu_small_of(v, 1)
        except ValueError:
            ap.error(f"--mu-small {v!r}: want off, auto, an integer or <number>x")
    stem, ext = os.path.splitext(a.output)
    combos = list(itertools.product(*axes))
    files = []
    for kernel, gauge, q0_body, mu in combos:
        tag = "_".join(TAGS[v] if i < 3 else f"mu{str(v).strip().lower()}"
                       for i, (v, vals) in enumerate(zip((kernel, gauge, q0_body, mu), axes))
                       if len(vals) > 1)
        files.append({"path": a.output if len(combos) == 1 else f"{stem}_{tag}{ext}",
                      "kernel": kernel, "gauge": gauge, "q0_body": q0_body, "mu_small": mu})
    return files


if __name__ == "__main__":
    # Argv is answered before any runtime exists — runtime/cli_seam.py.
    from runtime.cli_seam import refuse_bad_argv
    refuse_bad_argv(build_parser())
    _ap = build_parser()
    _a = _ap.parse_args()
    apply_bsemat_toml(_ap, _a)
    file_combinations(_ap, _a)

from runtime import debug_print, initialize_communicator_stack  # noqa: E402

import json  # noqa: E402

import common.timing as timing  # noqa: E402
from common.log import get_logger  # noqa: E402
from runtime.run_session import RunSession  # noqa: E402

log = get_logger(__name__)

_BSEMAT_STAGES = (
    ("Shared setup & head split", [
        ("imports & restart load", "bsemat.deferred_imports", "bsemat.restart_load"),
        ("WFN_co read", "bsemat.wfn_co_read"),
        ("head columns & split", "bsemat.head_columns", "bsemat.head_split"),
        ("gauge map", "bsemat.gauge_map"),
    ]),
    ("Write bsemat.h5 outputs", "bsemat.output", [
        ("q0 body & psi map", "q0_body", "psi_map"),
        ("downfold", "downfold"),
        ("direct kernel rows", "rows"),
        ("exchange kernel", "exchange"),
        ("HDF5 write", "write"),
    ]),
)

from typing import TYPE_CHECKING  # noqa: E402

RUNTIME = None
_DEPS_LOADED = False
_DEFERRED_EXPORTS = frozenset({"jax"})

if TYPE_CHECKING:
    from typing import Any
    _LAZY: Any = None
    jax = _LAZY


def _load_deps():
    global _DEPS_LOADED
    if _DEPS_LOADED:
        return
    import jax

    globals().setdefault("jax", jax)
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


def _parameter_rows(a, files) -> list[tuple[str, str, str]]:
    kernel = "extended" if getattr(a, "extended_kernel", False) else "tda"
    rows = [
        ("band window", f"nval={a.n_val}, ncond={a.n_cond}", "deck"),
        ("kernel", kernel, "deck"),
        ("exciton_Q", " ".join(f"{x:g}" for x in a.exciton_Q), "deck"),
        ("outputs", f"{len(files)} file(s)", "CLI"),
    ]
    if a.bgw_eps:
        rows.append(("bgw_eps", a.bgw_eps, "CLI"))
    if a.wfnq_co:
        rows.append(("wfnq_co", a.wfnq_co, "CLI"))
    return rows


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    kernel_settings(ap, a, argv)
    files = file_combinations(ap, a)
    _ensure_runtime()

    out_dir = os.path.dirname(os.path.abspath(a.output)) or os.getcwd()
    report_path = (
        os.path.abspath(a.report_file)
        if os.path.isabs(a.report_file)
        else os.path.join(out_dir, a.report_file)
    )

    from common.preprocessing_output import ScientificProductionReport, StageSequence
    from .bse_ring_comm import create_mesh_2d
    from .bsemat_export import output_spec, run_bsemat_exports

    outputs = [output_spec(f["path"], extended=f["kernel"] == "extended",
                           use_gauge_map=f["gauge"] == "map",
                           q0_body=f["q0_body"].replace("-", "_"), q0_vector=a.q0_vector,
                           mu_small=mu_small_of(f["mu_small"], a.n_val + a.n_cond),
                           downfold_rcond=a.downfold_rcond)
               for f in files]

    with RunSession(
        RUNTIME,
        "bsemat",
        ScientificProductionReport,
        report_path,
        stages=_BSEMAT_STAGES,
        driver="bsemat",
        purpose="BerkeleyGW bsemat.h5 export",
    ) as run, StageSequence(1) as stages:
        report = run.report
        report.begin(input_file=a.input)
        report.devices(mesh_role="basis axes X x Y")
        report.parameters(_parameter_rows(a, files))

        stages.begin(1, "Export BerkeleyGW bsemat.h5", name="bsemat.run")
        ss = run_bsemat_exports(input_file=a.input, wfn_co=a.wfn_co, n_val=a.n_val, n_cond=a.n_cond,
                                bgw_eps=a.bgw_eps, outputs=outputs, exciton_Q=a.exciton_Q,
                                wfnq_co=a.wfnq_co, mesh_xy=create_mesh_2d())
        stages.result(f"Wrote {len(ss)} bsemat file(s)")
        stages.end()

        result_rows: list[tuple[str, str]] = []
        file_rows: list[tuple[str, str, str]] = [
            ("producer GW deck", "read", os.path.abspath(a.input)),
            ("coarse WFN", "read", os.path.abspath(a.wfn_co)),
        ]
        if a.bgw_eps:
            file_rows.append(("BerkeleyGW epsmat", "read", os.path.abspath(a.bgw_eps)))
        if a.wfnq_co:
            file_rows.append(("shifted coarse WFNq", "read", os.path.abspath(a.wfnq_co)))
        for s in ss:
            own_s = sum(float(v) for v in (s.get("stages", {}).get("output") or {}).values())
            rows_s = float(s.get("wall_rows_s", 0.0) or 0.0)
            tot_s = float(s.get("wall_total_s", 0.0) or 0.0)
            peak_gib = float(s.get("peak_device_bytes", 0) or 0) / (2**30)
            out_path = str(s["out_path"])
            result_rows.append((
                os.path.basename(out_path),
                f"{tot_s:.1f} s (own {own_s:.1f} s, rows {rows_s:.1f} s, peak {peak_gib:.2f} GiB)",
            ))
            file_rows.append(("BerkeleyGW bsemat", "written", os.path.abspath(out_path)))
        if result_rows:
            report.results(result_rows)

        if a.summary:
            from common.collectives import rank0_atomic_file_transaction

            summary_path = os.path.abspath(a.summary)
            wall = run.wall
            startup = {r["name"][len("bsemat."):]: float(r["inclusive"]) for r in timing.records()
                       if r["depth"] == 0 and (r["name"] == "bsemat.imports"
                                               or r["name"].startswith("bsemat.runtime_stack."))}

            def _write_summary(staging: str) -> None:
                for s in ss:
                    s.setdefault("stages", {})["startup"] = startup
                    s["wall_process_s"] = wall
                payload = ss[0] if len(ss) == 1 else ss
                with open(staging, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, indent=1, default=str)

            def _validate_summary(staging: str) -> None:
                with open(staging, "r", encoding="utf-8") as fh:
                    json.load(fh)

            rank0_atomic_file_transaction(
                summary_path,
                stage="bsemat.summary_written",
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
