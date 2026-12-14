"""Answer ``--help`` and refuse bad argv before the process starts a runtime.

Every LORRAX driver runs ``initialize_communicator_stack`` at module scope,
above its own ``import jax`` -- it has to, because the env defaults only bind
before jax reads them.  Its argument parser is built inside ``main()``, long
after, so ``--help`` paid the whole bring-up: env defaults,
``jax.distributed``, backend init, the mesh and every MPI/NCCL clique in it,
the FFI gate, the compile cache.  On a box whose FFI library is not built it
printed no usage at all -- all eight drivers exited 1 at
``_enforce_required_ffi`` with a library-path traceback (measured 2026-08-27,
WSL box, 0.83-2.90 s each).

A driver whose parser needs nothing but ``argparse`` can define that parser
above the startup call and hand it here.  This runs ``parse_args`` for its
exit behaviour and throws the result away: argparse prints usage and raises
``SystemExit(0)`` on ``-h``/``--help``, prints usage and raises
``SystemExit(2)`` on an unknown flag or a missing required one, and returns
otherwise -- at which point the module body carries on into the normal
startup.  ``main()`` re-parses from the same factory, so there is no second
source of truth to keep in sync; re-parsing argv is free next to a device
mesh.

This module decides nothing.  It holds no policy about which flags exist,
prints nothing itself, and knows no more about "help" than argparse does.
Anything richer belongs in the parser.  The one flag every driver shares,
``--verbose``, is runtime's (``runtime.read_verbose_switches``): it leaves
argv here, before the parser sees it.

A parser whose ``choices=`` or defaults come from a module that imports jax
cannot move above the startup call -- hoisting it would drag jax above the
env defaults, which is the ordering the startup call exists to protect.
"""
from __future__ import annotations

import sys

__all__ = ["refuse_bad_argv", "run_cli_main"]


def refuse_bad_argv(parser, argv=None) -> None:
    """Parse ``argv`` for its exit behaviour only; discard the result.

    Parameters
    ----------
    parser
        An ``argparse.ArgumentParser``.  Pass the driver's own factory
        output so this cannot disagree with what ``main()`` will parse.
    argv
        Argument list WITHOUT the program name; default ``sys.argv[1:]``.

    Returns ``None`` when ``argv`` is acceptable.  Otherwise argparse
    raises ``SystemExit`` and the process ends here, before any runtime.

    Call it under an ``if __name__ == "__main__":`` guard at module
    scope.  Importing a driver as a library must never consult argv --
    ``bse.exciton_bands`` imports ``bandstructure.htransform``, and
    ``gw.sigma_dispatch`` imports ``gw.kin_ion_io``, with argv that
    belongs to a different program.
    """
    # ``--verbose`` is runtime's flag, not the parser's: taken out of argv here
    # (and the deck's ``verbose = true`` read) before the parser can refuse it.
    from runtime import read_verbose_switches
    args = None if argv is None else (argv if isinstance(argv, list) else list(argv))
    read_verbose_switches(args)
    parser.parse_args(sys.argv[1:] if args is None else args)


def run_cli_main(main, build_parser=None, argv=None) -> None:
    """Run a driver's CLI entry point with the full runtime seam and teardown.

    Installed console scripts (``[project.scripts]``) invoke ``<mod>:cli_main``
    with ``__name__ != "__main__"``, so module-scope ``if __name__ == "__main__"``
    blocks do not execute.  This wrapper provides the same contract:

    1. Strip ``--verbose`` and refuse renamed flags (``runtime.read_verbose_switches``),
       plus early argparse validation via :func:`refuse_bad_argv` when
       ``build_parser`` is supplied.
    2. Run ``runtime.run_main_and_finalize(main, argv=...)`` so ordered
       MPI/JAX/FFI teardown and P>1 fail-fast exception handling always apply.
    """
    from runtime import read_verbose_switches, run_main_and_finalize

    args = None if argv is None else (argv if isinstance(argv, list) else list(argv))
    if build_parser is not None:
        parser = build_parser() if callable(build_parser) else build_parser
        refuse_bad_argv(parser, argv=args)
    else:
        read_verbose_switches(args)
    run_main_and_finalize(main, argv=args)
