"""Forces from one backward pass: deck keys ``rpa_forces`` and ``gw_density_file``.

* ``rpa_forces = true`` writes ``rpa_forces.dat``: what the RPA energy at the PBE orbitals adds to the forces
  of the DFT run, exact exchange in place of ``E_xc`` and the RPA correlation energy.
* ``gw_density_file`` writes ``gw_density_forces.dat``: minus the gradient of ``sum_kn p_kn E^GW_kn``, the
  quasiparticle part of the energy of excited electrons and holes.  The weights ``p`` come from the file: a
  BerkeleyGW ``eigenvectors.h5``, of which exciton ``gw_density_state`` gives them, or an HDF5 file with a
  dataset ``density`` ``(n_k, n)`` of the lowest ``n`` bands, electrons positive and holes negative.

========================  ==================================================================
:mod:`~.driver`           what the deck asks for: weights in, files out
:mod:`~.preparation`      levels, fields, closure moments: the parts of the band tail, once
:mod:`~.quadrature`       frequencies, times, samples of W
:mod:`~.matrices`         K, S and their cotangents, one q and frequency at a time
:mod:`~.bands`            stored bands, forwards and backwards
:mod:`~.closure`          omitted bands backwards: JAX through LorraX's functions
:mod:`~.meanfield`        response of the DFT ground state, the ionic potential
:mod:`~.planewaves`       products and convolutions of distributed plane-wave rows
:mod:`~.energies`         the two energies and their slopes, put together
========================  ==================================================================

Theory: docs/theory/rpa-forces.md.
"""
from __future__ import annotations

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "exciton_weights": ("gw.forces.driver", "exciton_weights"),
    "forces_enabled": ("gw.forces.driver", "forces_enabled"),
    "read_weights": ("gw.forces.driver", "read_weights"),
    "run_forces": ("gw.forces.driver", "run_forces"),
    "without_small": ("gw.forces.driver", "without_small"),
    "write_forces": ("gw.forces.driver", "write_forces"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    module, attribute = _LAZY_EXPORTS[name]
    return getattr(importlib.import_module(module), attribute)
