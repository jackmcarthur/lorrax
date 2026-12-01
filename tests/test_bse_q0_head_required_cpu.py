"""GATE bse_q0_head: the BSE does not run on without the q = 0 head the GW run used.

A missing G=0 vector, cell volume or head scalar used to skip the head with
no message, a warning or an INFO line.  A GW run with head_correction = off
writes a zero head: that run passes, and the report says it has no head.
"""
import inspect

import numpy as np
import pytest

pytest.importorskip("jax")

from bse import bse_loading  # noqa: E402
from bse.bse_loading import q0_head_absent_text, require_q0_head  # noqa: E402


def _req(**kw):
    args = dict(head_vector=True, cell_volume=270.0, vhead=1.0 + 0j,
                whead=np.array([0.5 + 0j]), w_series="w_rpa")
    args.update(kw)
    require_q0_head("isdf.h5", None, **args)


def test_complete_head_passes():
    _req()
    _req(vhead=False)                  # no exchange head asked for
    _req(whead=False)                  # no screened direct term
    _req(vhead=0j, whead=np.array([0j]))   # head_correction = off: zeros, not missing


@pytest.mark.parametrize("kw,piece", [
    (dict(head_vector=False), "G0_mu_nu"),
    (dict(cell_volume=None), "cell volume"),
    (dict(vhead=None), "vhead"),
    (dict(whead=None), "whead"),
    (dict(whead=None, w_series="w_bse"), "whead_ladder"),
])
def test_missing_piece_refuses(kw, piece):
    with pytest.raises(ValueError, match="GATE bse_q0_head") as exc:
        _req(**kw)
    assert piece in str(exc.value) and "fix:" in str(exc.value)


def test_absent_text():
    assert q0_head_absent_text(1.0, np.array([0.5]), "v:restart, w:restart") is None
    assert q0_head_absent_text(0j, np.array([0.5]), "v:restart, w:restart") is None
    off = q0_head_absent_text(0j, np.array([0j]), "v:restart, w:restart")
    assert off.startswith("no q = 0 head: the GW run was made without it")
    assert "input file" in q0_head_absent_text(0j, None, "v:deck, w:none")
    assert q0_head_absent_text(None, None, "none") is None


def test_loader_has_no_warn_and_continue_path():
    src = inspect.getsource(bse_loading.load_bse_data_from_restart_sharded)
    assert "warnings.warn" not in src and "require_q0_head(" in src
    assert "q0_head_absent_text(" in src
