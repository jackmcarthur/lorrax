"""``write_zeta_file``: a run can keep the ISDF tensor file and decline ``tmp/zeta_q.h5``."""
from gw.gw_config import LorraxConfig


def _config(tmp_path, extra=""):
    path = tmp_path / "gw.in"
    path.write_text("[cohsex]\nsys_dim = 3\ncompute_mode = cohsex\nhead_correction = off\n"
                    "number_bands = 30\nnval = 4\nncond = 4\n" + extra)
    return LorraxConfig.from_input_file(str(path), resolve_hardware=False,
                                       runtime_platform="cpu", print_fn=lambda *_a: None)


def test_default_writes_the_zeta_file(tmp_path):
    cfg = _config(tmp_path)
    assert cfg.write_restart_tensors is True
    assert cfg.write_zeta_file is True


def test_key_off_keeps_the_tensor_file(tmp_path):
    cfg = _config(tmp_path, "write_zeta_file = false\n")
    assert cfg.write_restart_tensors is True
    assert cfg.write_zeta_file is False


def test_key_is_a_named_input_key(tmp_path):
    cfg = _config(tmp_path, "write_zeta_file = false\n")
    assert "write_zeta_file" in cfg.raw_input_keys
