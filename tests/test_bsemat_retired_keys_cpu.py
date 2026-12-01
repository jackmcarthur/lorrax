"""The kernel export refuses the input keys of retired BSE routes, as bse_jax does.

``bse.bsemat_cli`` reads its settings from the same input file; without the
``GATE bse_retired_key`` check there, ``feast = true`` was accepted silently.

``JAX_PLATFORMS=cpu python -m pytest tests/test_bsemat_retired_keys_cpu.py``.
"""
import pytest

pytest.importorskip("jax")

from tests.test_bse_default_solver import _toy_deck  # noqa: E402

KERNEL = ["number_val_bands = 2", "number_cond_bands = 2"]


def _settings(lines):
    from bse import bsemat_cli
    ap = bsemat_cli.build_parser()
    a = ap.parse_args(["-i", _toy_deck(KERNEL + lines), "--wfn-co", "WFN_co.h5"])
    bsemat_cli.kernel_settings(ap, a)
    return a


@pytest.mark.parametrize("line,named", [("feast = true", "`feast`"),
                                        ("trlan_m_max = 40", "`trlan_m_max`"),
                                        ("solver = trlan", "`solver = trlan`")])
def test_retired_key_refuses_in_the_kernel_export(capsys, line, named):
    with pytest.raises(SystemExit):
        _settings([line])
    err = capsys.readouterr().err
    assert "GATE bse_retired_key" in err and named in err


def test_a_clean_deck_still_reads():
    a = _settings([])
    assert (a.n_val, a.n_cond) == (2, 2)
