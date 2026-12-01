"""The standalone ``python -m bse.absorption_haydock`` is retired (2026-12-01); the
Haydock spectrum is ``haydock = true`` in the input file of ``python -m bse.bse_jax``.
The module stays as the library of that route, and its column-4 header says what the
column holds."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"


def test_standalone_entry_refuses_at_once():
    env = dict(os.environ, PYTHONPATH=str(SRC) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-m", "bse.absorption_haydock", "-i", "x.in"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode != 0
    assert "GATE bse_retired_entry" in r.stderr
    assert "2026-12-01" in r.stderr and "haydock = true" in r.stderr
    assert "bse.bse_jax" in r.stderr
    assert len(r.stderr.strip().splitlines()) == 1


def test_haydock_dat_column4_names_the_independent_particle_spectrum(tmp_path):
    from bse.absorption_common import write_absorption_dat
    from bse.absorption_haydock import HAYDOCK_COLUMN4
    w = np.linspace(0.0, 1.0, 3)
    write_absorption_dat(tmp_path / "h.dat", w, w, w, w, col4=HAYDOCK_COLUMN4)
    write_absorption_dat(tmp_path / "b.dat", w, w, w, w)
    h = (tmp_path / "h.dat").read_text().splitlines()
    b = (tmp_path / "b.dat").read_text().splitlines()
    assert h[3] == " # Column 4: eps2(omega) without electron-hole interaction"
    assert b[3] == " # Column 4: JDOS(omega)"          # BerkeleyGW's layout unchanged
    assert h[:3] == b[:3] and h[4:] == b[4:]
