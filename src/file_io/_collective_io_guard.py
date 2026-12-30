"""Canonical transferable async/deferred I/O lifecycle guard (Wave 34).

Re-exports :class:`CollectiveIOGuard` from the L3 transport substrate
(:mod:`file_io._rank_local_scratch`) so L3 transport modules and L1 drivers/services
share ONE single-source-of-truth lifecycle contract with zero L3->L1 layering edges.

Invariants enforced by construction:
1. Sticky ``_io_err`` latch under ``_io_lock`` (first failure is never dropped).
2. Unconditional symmetric ``agree_io`` across all ranks (never gated on rank-local
   flags or ``_io_closed``; suppresses duplicate agreed ``RuntimeError`` only on
   the rank propagating ``context_error``).  A rank that unwinds an exception takes
   part without waiting (:func:`common.collectives.agree_io_error`): its peers may
   sit in a device collective it will never join.
3. Leak-free idempotent ``close``: drains workers -> releases fds/mmaps/buffers
   once via ``_io_closed`` inside ``try/finally``, then unconditionally executes
   collective agreement when ``do_agree=True``.
4. Symmetric ``__exit__`` always calling ``self.close(context_error=exc)``.
"""
from __future__ import annotations

from ._rank_local_scratch import CollectiveIOGuard

__all__ = ["CollectiveIOGuard"]
