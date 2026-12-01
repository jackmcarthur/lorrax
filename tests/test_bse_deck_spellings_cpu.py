"""The BSE reads ``wfn_file``, ``vhead`` and ``whead_0freq`` as the GW side does.

``key = value``, ``key: value`` and BerkeleyGW's ``key value`` all name the
key (``gw.gw_config._bgw_line`` and configparser); the BSE once took only the
first and silently used ``WFN.h5`` beside the input file and the ISDF tensor
file's own head for the others.  An empty head override refuses.
"""
import os

import pytest

pytest.importorskip("jax")

from bse.bse_head import _parse_head_overrides  # noqa: E402
from bse.bse_window import _parse_wfn_path  # noqa: E402

SPELLINGS = ("{k} = {v}", "{k}: {v}", "{k} {v}", "{k}={v}  # trailing comment")


def _deck(tmp_path, lines, name="gw.in"):
    path = tmp_path / name
    path.write_text("[cohsex]\nsys_dim = 3\n" + "".join(f"{line}\n" for line in lines))
    return str(path)


@pytest.mark.parametrize("form", SPELLINGS)
def test_wfn_file_every_spelling(tmp_path, form):
    deck = _deck(tmp_path, [form.format(k="wfn_file", v="sub/WFN_co.h5")])
    assert _parse_wfn_path(deck) == os.path.join(str(tmp_path), "sub", "WFN_co.h5")


def test_wfn_file_absent_and_absolute(tmp_path):
    assert _parse_wfn_path(_deck(tmp_path, [])) == os.path.join(str(tmp_path), "WFN.h5")
    deck = _deck(tmp_path, ["wfn_file = /abs/WFN.h5"], name="b.in")
    assert _parse_wfn_path(deck) == "/abs/WFN.h5"


def test_rewritten_deck_is_reread(tmp_path):
    deck = _deck(tmp_path, ["wfn_file = A.h5"])
    assert _parse_wfn_path(deck).endswith("A.h5")
    with open(deck, "w") as fh:
        fh.write("[cohsex]\nsys_dim = 3\nwfn_file = Bee.h5\n")
    assert _parse_wfn_path(deck).endswith("Bee.h5")


@pytest.mark.parametrize("form", SPELLINGS)
def test_head_overrides_every_spelling(tmp_path, form):
    deck = _deck(tmp_path, [form.format(k="vhead", v="3303.748102"),
                            form.format(k="whead_0freq", v="1.25")])
    assert _parse_head_overrides(deck) == (complex(3303.748102), complex(1.25))


def test_head_overrides_absent(tmp_path):
    assert _parse_head_overrides(_deck(tmp_path, ["wfn_file = WFN.h5"])) == (None, None)


@pytest.mark.parametrize("line", ["whead_0freq =", "vhead:", "vhead = abc"])
def test_empty_or_bad_head_override_refuses(tmp_path, line):
    with pytest.raises(ValueError, match="GATE bse_head_override"):
        _parse_head_overrides(_deck(tmp_path, [line]))


def test_repeated_key_refuses(tmp_path):
    with pytest.raises(ValueError):
        _parse_head_overrides(_deck(tmp_path, ["vhead = 1.0", "vhead 2.0"]))


@pytest.mark.parametrize("form", SPELLINGS[:3])
def test_agrees_with_the_gw_reader(tmp_path, form):
    from gw.gw_config import read_lorrax_input
    deck = _deck(tmp_path, [form.format(k="wfn_file", v="X.h5"),
                            form.format(k="vhead", v="2.5"),
                            form.format(k="whead_0freq", v="0.75")])
    params = read_lorrax_input(deck)
    assert os.path.basename(_parse_wfn_path(deck)) == params["wfn_file"]
    assert _parse_head_overrides(deck) == (complex(params["vhead"]),
                                           complex(params["whead_0freq"]))
