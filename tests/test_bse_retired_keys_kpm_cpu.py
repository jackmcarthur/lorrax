"""The input keys of the retired KPM density-of-states route refuse by name.

An input key no driver reads is left alone (``bse.bse_deck``), so without
``RETIRED_KEYS`` a ``kpm_dos = true`` input would silently run the Tamm-Dancoff
Davidson eigensolve.  ``GATE bse_retired_key`` refuses it in the ``bse_jax``
parser, with the key, what it selected and what to do instead.

``JAX_PLATFORMS=cpu python -m pytest tests/test_bse_retired_keys_kpm_cpu.py``.
"""
import pytest

pytest.importorskip("jax")

from bse import bse_jax  # noqa: E402
from bse.bse_deck import DeckError, RETIRED_KEYS, refuse_retired_keys  # noqa: E402
from runtime import renames  # noqa: E402
from tests.test_bse_default_solver import _toy_deck  # noqa: E402

KPM_KEYS = (
    "kpm_dos", "kpm_window_count", "kpm_n_moments", "kpm_n_random", "kpm_n_lanczos",
    "kpm_emin_ev", "kpm_emax_ev", "kpm_plot_file")


def test_kpm_dos_true_refuses_in_the_bse_jax_parser(capsys):
    with pytest.raises(SystemExit):
        bse_jax.parse_args(["-i", _toy_deck(["kpm_dos = true"])])
    err = capsys.readouterr().err
    assert "GATE bse_retired_key" in err and "`kpm_dos`" in err
    assert "retired 2026-12-01" in err and "haydock = true" in err


@pytest.mark.parametrize("key", KPM_KEYS)
def test_every_kpm_key_is_retired(key):
    assert key in RETIRED_KEYS
    with pytest.raises(DeckError, match=f"GATE bse_retired_key: `{key}`.*retired 2026-12-01"):
        refuse_retired_keys({key: "1"}, {key})


@pytest.mark.parametrize("key", KPM_KEYS)
def test_a_kpm_key_alone_refuses_in_the_bse_jax_parser(key, capsys):
    with pytest.raises(SystemExit):
        bse_jax.parse_args(["-i", _toy_deck([f"{key} = 1"])])
    assert f"`{key}`" in capsys.readouterr().err


def test_the_old_command_line_flags_say_retired():
    flags = [flag for (prog, flag) in renames.CLI_FLAGS
             if prog == "bse.bse_jax" and flag.startswith("--kpm-")]
    assert len(flags) == len(KPM_KEYS)
    for flag in flags:
        assert "retired 2026-12-01" in renames.CLI_FLAGS[("bse.bse_jax", flag)].note
