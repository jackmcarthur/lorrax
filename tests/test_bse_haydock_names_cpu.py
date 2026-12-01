"""The Haydock output files carry the prefix they were given.

``bse.bse_jax --out-prefix P`` names the spectra ``P_*.dat`` and hands the Haydock writer
``P_haydock``; without the flag the Haydock prefix is ``absorption_haydock``.  Every file the
writer makes starts with that prefix (the ``.dat`` names used to be fixed, so a second run with
another prefix overwrote them).
"""
import numpy as np
import pytest

from bse.absorption_haydock import write_haydock_outputs


def _write(prefix, labels):
    n_pol, n_iter = len(labels), 4
    directions = np.eye(3)[:n_pol]
    write_haydock_outputs(
        out_prefix=str(prefix), directions=directions, labels=labels,
        alphas=np.full((n_pol, n_iter), 0.3), betas=np.full((n_pol, n_iter), 0.01),
        norms=np.ones(n_pol), d_alpha=np.full((3, 1, 2, 2), 0.1 + 0.0j),
        de_cv=np.full((1, 2, 2), 0.3), V_cell=100.0, nk=1, eta_eV=0.1, n_spin=1, n_spinor=1,
        omega_min_eV=0.0, omega_max_eV=10.0, n_omega=11, no_eps1=False, n_iter=n_iter)


@pytest.mark.parametrize("stem", ["absorption_haydock", "run7_haydock"])
def test_three_axes_carry_the_prefix(tmp_path, stem):
    _write(tmp_path / stem, ("b1", "b2", "b3"))
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == sorted([f"{stem}.h5"] + [f"{stem}_{b}_eh.dat" for b in ("b1", "b2", "b3")])


def test_one_polarization_carries_the_prefix(tmp_path):
    _write(tmp_path / "run7_haydock", ("e",))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run7_haydock.h5", "run7_haydock_eh.dat"]
