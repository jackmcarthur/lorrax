"""In-process multi-stage LORRAX driver chain (``python -m runtime.chain``).

Initializes ``runtime.initialize_communicator_stack()`` ONCE, runs a sequence
of LORRAX driver stages (``kin_ion``, ``dipole``, ``gw``, ``bse``,
``htransform``, ``exciton_bands``) in-process with ``gc.collect()`` between
stages, and terminates via ``finalize_process`` ONCE at the end.

Examples
--------
Run four stages on a shared deck::

    python -m runtime.chain -i cohsex.in --stages kin_ion,dipole,gw,bse

Or pass per-stage arguments explicitly::

    python -m runtime.chain \\
        --stage kin_ion:"-i cohsex.in" \\
        --stage dipole:"-i cohsex.in" \\
        --stage gw:"-i cohsex.in" \\
        --stage bse:"-i cohsex.in --n_eig 20"
"""
from __future__ import annotations

import argparse
import gc
import importlib
import shlex
import time
from typing import Callable, Sequence

import runtime
from runtime import (
    debug_print,
    initialize_communicator_stack,
)

STAGE_MODULES: dict[str, str] = {
    "interp_points": "centroid.kmeans_cli",
    "centroids": "centroid.kmeans_cli",
    "onebody": "psp.get_onebody_mtxels",
    "kin_ion": "gw.kin_ion_io",
    "dipole": "psp.get_dipole_mtxels",
    "gw": "gw.gw_jax",
    "downfold": "gw.downfold_cli",
    "bse": "bse.bse_jax",
    "htransform": "bandstructure.htransform",
    "bands": "bandstructure.htransform",
    "exciton_bands": "bse.exciton_bands",
}


def _parse_stage_spec(spec: str) -> tuple[str, list[str]]:
    """Parse ``name`` or ``name:arg1 arg2 ...`` into ``(name, argv)``."""
    if ":" in spec:
        name, raw_args = spec.split(":", 1)
        argv = shlex.split(raw_args)
    else:
        name, argv = spec, []
    name = name.strip()
    if name not in STAGE_MODULES:
        raise ValueError(
            f"Unknown chain stage {name!r}; expected one of "
            f"{', '.join(STAGE_MODULES)}"
        )
    return name, argv


def parse_chain_args(argv: Sequence[str] | None = None) -> list[tuple[str, list[str]]]:
    """Parse CLI arguments into an ordered list of ``(stage_name, stage_argv)``."""
    parser = argparse.ArgumentParser(
        prog="python -m runtime.chain",
        description="Run multiple LORRAX driver stages inside one communicator stack.",
    )
    parser.add_argument(
        "-i", "--input", default=None,
        help="Shared input deck passed as ``-i <deck>`` to stages listed in --stages.",
    )
    parser.add_argument(
        "--stages", default=None,
        help="Comma-separated stage names (e.g. kin_ion,dipole,gw,bse).",
    )
    parser.add_argument(
        "-s", "--stage", action="append", default=[],
        help="Repeatable stage spec ``name`` or ``name:args...`` (e.g. gw:'-i deck.in').",
    )
    if argv is None:
        runtime.read_verbose_switches()
        parse_argv = None
    else:
        parse_argv = list(argv)
        runtime.read_verbose_switches(parse_argv)
    ns = parser.parse_args(parse_argv)

    plan: list[tuple[str, list[str]]] = []
    if ns.stages:
        for tok in ns.stages.split(","):
            tok = tok.strip()
            if not tok:
                continue
            name, stage_argv = _parse_stage_spec(tok)
            if ns.input and "-i" not in stage_argv and "--input" not in stage_argv:
                stage_argv = ["-i", ns.input, *stage_argv]
            plan.append((name, stage_argv))
    for spec in ns.stage:
        name, stage_argv = _parse_stage_spec(spec)
        if ns.input and "-i" not in stage_argv and "--input" not in stage_argv:
            stage_argv = ["-i", ns.input, *stage_argv]
        plan.append((name, stage_argv))

    if not plan:
        parser.error("Provide at least one stage via --stages or --stage.")
    return plan


def _normalize_rc(ret) -> int:
    if ret is None:
        return 0
    if isinstance(ret, int):
        return int(ret)
    return 1


def run_chain(
    stages: Sequence[tuple[str, Sequence[str]]],
    *,
    init_runtime: bool = True,
    stage_runner: Callable[[str, list[str]], int | None] | None = None,
    log_fn: Callable[[str], None] = debug_print,
) -> int:
    """Execute ``stages`` sequentially in-process with ``gc.collect()`` between stages."""
    if not stages:
        raise ValueError("run_chain requires at least one stage")
    for name, _ in stages:
        if name not in STAGE_MODULES:
            raise ValueError(
                f"Unknown chain stage {name!r}; expected one of "
                f"{', '.join(STAGE_MODULES)}"
            )

    if init_runtime:
        initialize_communicator_stack(print_fn=debug_print)

    n_stages = len(stages)
    for idx, (name, raw_argv) in enumerate(stages):
        stage_argv = list(raw_argv)
        t0 = time.perf_counter()
        log_fn(f"[chain {idx + 1}/{n_stages}] start {name} ({STAGE_MODULES[name]})")
        try:
            if stage_runner is not None:
                rc = _normalize_rc(stage_runner(name, stage_argv))
            else:
                mod = importlib.import_module(STAGE_MODULES[name])
                rc = _normalize_rc(mod.main(stage_argv))
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        dt = time.perf_counter() - t0
        log_fn(f"[chain {idx + 1}/{n_stages}] finish {name} rc={rc} ({dt:.2f}s)")
        if rc != 0:
            return rc
        if idx + 1 < n_stages:
            runtime.release_stage_caches()
            gc.collect()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    plan = parse_chain_args(argv)
    return run_chain(plan, init_runtime=True)


if __name__ == "__main__":
    runtime.run_main_and_finalize(main)
