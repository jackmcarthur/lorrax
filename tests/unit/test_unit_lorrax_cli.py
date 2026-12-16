"""Unit tests for the unified ``lorrax <subcommand>`` CLI dispatcher."""
from __future__ import annotations

import sys
import types

import pytest


def test_lorrax_cli_help_and_version(capsys):
    import cli

    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "usage: lorrax <command>" in out
    assert "interp-points" in out
    assert "onebody" in out

    assert cli.main(["--version"]) == 0
    ver = capsys.readouterr().out
    assert ver.startswith("lorrax ")


def test_lorrax_cli_aliases_and_unknown():
    import cli

    assert cli.resolve_subcommand("centroids")[:3] == ("interp-points", "centroid.kmeans_cli", "cli_main")
    assert cli.resolve_subcommand("htransform")[:3] == ("bands", "bandstructure.htransform", "cli_main")
    assert cli.resolve_subcommand("prep")[:3] == ("onebody", "psp.get_onebody_mtxels", "cli_main")
    with pytest.raises(SystemExit, match="unknown subcommand"):
        cli.resolve_subcommand("not-a-command")


def test_lorrax_cli_default_deck_injection_and_renames_program_seam(tmp_path, monkeypatch):
    import cli
    from runtime import renames

    monkeypatch.chdir(tmp_path)
    (tmp_path / "lorrax.toml").write_text("[system]\ncoulomb_truncation = 'none'\n", encoding="utf-8")

    seen: dict[str, object] = {}

    def _fake_cli_main(argv):
        seen["argv"] = list(argv)
        seen["sys_argv0"] = sys.argv[0]
        seen["main_program"] = renames.main_program()
        seen["old_flags"] = renames.old_cli_flags(["--n-val", "4"])
        return 0

    fake_mod = types.ModuleType("bse.bse_jax")
    fake_mod.cli_main = _fake_cli_main  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bse.bse_jax", fake_mod)

    # Implicit lorrax.toml injection + active program seam for renames.old_cli_flags
    assert cli.main(["bse", "--verbose"]) == 0
    assert seen["argv"] == ["-i", "lorrax.toml", "--verbose"]
    assert seen["sys_argv0"] == "lorrax-bse"
    assert seen["main_program"] == "bse.bse_jax"
    assert len(seen["old_flags"]) == 1 and "number_val_bands_fine" in seen["old_flags"][0]

    # Explicit -i overrides default deck injection
    seen.clear()
    assert cli.main(["bse", "-i", "custom.toml"]) == 0
    assert seen["argv"] == ["-i", "custom.toml"]

    # --help never injects -i lorrax.toml
    seen.clear()
    assert cli.main(["bse", "--help"]) == 0
    assert seen["argv"] == ["--help"]

    # Active program is restored cleanly after dispatch
    assert renames._ACTIVE_PROGRAM is None
