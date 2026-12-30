"""The two field loops of the band tail with the atoms on top, put together as ``gw.band_tail.Potentials`` does."""
from __future__ import annotations

from dataclasses import replace

import jax
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from gw import band_tail_fields as btf


def clear_programs() -> None:
    """Forget what was compiled: patched tile sizes are read while a program is made."""
    for program in (btf.moment_program, btf._moment_program_pg, btf.pull_program, btf._pull_program_pg_jit,
                    btf.atom_projection_program, btf.atom_moments_program, btf.atom_pulls_program):
        program.cache_clear()


def _on_atoms(mesh, plan, block, paired, f, waves, atoms):
    return btf.atom_projection_program(mesh, plan, block, paired)(f, waves, atoms.index, atoms.basis)


def closure_moments(mesh, plan, block: int, paired: bool, f, waves, sets, atoms=None):
    """Closure moments ``(set kappa, nu, mu)`` of the fields ``f (1, nu, n_G)``."""
    moments = btf.moment_program(mesh, plan, block, paired, len(sets))(f, waves, tuple(sets))
    if atoms is None:
        return moments
    on_atoms = _on_atoms(mesh, plan, block, paired, f, waves, atoms)
    return btf.atom_moments_program(mesh, len(sets))(moments, on_atoms, tuple(s.kernel for s in sets))


def electron_pull(mesh, plan, block: int, paired: bool, acc, f, s, waves, atoms=None, n_rows: int | None = None):
    """Add ``sum_kappa Tr[S_kappa M_kappa]`` to ``acc``, ``n_rows`` fields of every rank at a time (all if None)."""
    n = int(f.shape[1]) // int(mesh.size)
    n_rows = n if n_rows is None else min(n, n_rows)
    for start in range(0, n, n_rows):
        at = jax.device_put(np.int32(start), NamedSharding(mesh, P()))
        acc = btf.pull_program(mesh, plan, block, paired, n_rows)(acc, f, s, waves, at)
    if atoms is None:
        return acc
    on_atoms = _on_atoms(mesh, plan, block, paired, f, waves, atoms)
    of_atoms = s[1: 1 + int(acc.kernel.shape[1])]                  # behind them: for the local Hamiltonian only
    return replace(acc, kernel=btf.atom_pulls_program(mesh)(acc.kernel, on_atoms, of_atoms))
