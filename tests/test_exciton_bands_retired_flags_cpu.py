"""bse.exciton_bands: the flags retired 2026-12-01 refuse by name, and the kept command lines do not.

``JAX_PLATFORMS=cpu python -m pytest tests/test_exciton_bands_retired_flags_cpu.py``.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from runtime import renames

PROGRAM = "bse.exciton_bands"
ROOT = Path(__file__).parents[1]

RETIRED = [
    (["--refit-points", "0,8,15"], "`--refit-points`", "--vq-mode refit"),
    (["--refit-points=0,8,15"], "`--refit-points`", "--vq-mode refit"),
    (["--rerun-check"], "`--rerun-check`", "solved once"),
    (["--skip-rerun-check"], "`--skip-rerun-check`", "drop the flag"),
    (["--extra-q", "0.1,0,0;0,0.1,0"], "`--extra-q`", "K_POINTS crystal_b"),
    (["--head-minibz-average"], "deck key `head_minibz_average`", "head_minibz_average = true"),
    (["--w-head-densify", "srlr"], "deck key `w_head_densify`", "only value"),
    (["--vq-mode", "both"], "`--vq-mode both`", "--vq-mode refit"),
    (["--vq-mode=both"], "`--vq-mode both`", "--vq-mode refit"),
]


@pytest.mark.parametrize("argv, named, hint", RETIRED)
def test_a_retired_flag_refuses_by_name_with_the_date_and_the_remedy(argv, named, hint):
    lines = renames.old_cli_flags(["-i", "cohsex.in", *argv], program=PROGRAM)
    assert len(lines) == 1, lines
    assert named in lines[0] and "retired 2026-12-01" in lines[0] and hint in lines[0], lines[0]


def test_the_refusal_is_the_drivers_own_not_another_programs():
    assert renames.old_cli_flags(["--rerun-check", "--vq-mode", "both"],
                                 program="bse.bse_jax") == []


@pytest.mark.parametrize("argv", [
    # The MoS2 tutorial command line.
    ["-i", "x.in", "--vq-mode", "refit", "--refit-window", "bse", "--cert-grade",
     "visualization", "--q-per-segment", "1", "--out-prefix", "X", "--report-file", "Y"],
    # The driver suite (tests/hsuite/chain.py).
    ["-i", "excited.in", "--vq-mode", "ongrid", "--q-per-segment", "1", "--px", "2",
     "--py", "2", "--out-prefix", "exciton", "--report-file", "exciton.out"],
    ["-i", "x.in", "--vq-mode=interp", "--refit-guard-bands", "4", "--refit-r-chunk", "512",
     "--a-band", "3", "--alpha", "0.3", "--eps-tik", "1e-4", "--w-coarse-grid", "2,2,1"],
])
def test_the_kept_command_lines_are_not_refused(argv):
    assert renames.old_cli_flags(argv, program=PROGRAM) == []
    from bse import exciton_bands as exb
    args = exb.build_parser().parse_args(argv)
    assert args.input


@pytest.mark.parametrize("flag", ["--refit-points", "--rerun-check", "--skip-rerun-check",
                                  "--extra-q", "--head-minibz-average", "--w-head-densify"])
def test_the_parser_no_longer_has_the_retired_flags(flag, capsys):
    from bse import exciton_bands as exb
    ap = exb.build_parser()
    assert flag not in ap._option_string_actions
    with pytest.raises(SystemExit):
        ap.parse_args(["-i", "x.in", flag, "1"])
    with pytest.raises(SystemExit):
        ap.parse_args(["-i", "x.in", "--vq-mode", "both"])


def test_the_driver_start_refuses_a_retired_flag_before_anything_runs(tmp_path):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), JAX_PLATFORMS="cpu",
               OPENBLAS_NUM_THREADS="1")
    result = subprocess.run(
        [sys.executable, "-m", "bse.exciton_bands", "-i", str(tmp_path / "none.in"),
         "--vq-mode", "both"],
        env=env, cwd=tmp_path, text=True, capture_output=True, timeout=300)
    assert result.returncode != 0
    assert "retired 2026-12-01" in result.stdout + result.stderr
