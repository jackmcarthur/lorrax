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
    assert "lorrax.in" in out
    assert "lorrax.toml" in out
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

    # Implicit lorrax.toml fallback injection + active program seam for renames.old_cli_flags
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


def test_lorrax_cli_lorrax_in_discovery_ambiguity_qe2wfn_and_migrate(tmp_path, monkeypatch):
    import cli

    seen_gw: list[list[str]] = []
    seen_ip: list[list[str]] = []
    seen_qe: list[list[str]] = []

    fake_gw = types.ModuleType("gw.gw_jax")
    fake_gw.cli_main = lambda argv: (seen_gw.append(list(argv)), 0)[1]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gw.gw_jax", fake_gw)

    fake_ip = types.ModuleType("centroid.kmeans_cli")
    fake_ip.cli_main = lambda argv: (seen_ip.append(list(argv)), 0)[1]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "centroid.kmeans_cli", fake_ip)

    fake_qe = types.ModuleType("file_io.qe2wfn")
    fake_qe.cli_main = lambda argv: (seen_qe.append(list(argv)), 0)[1]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "file_io.qe2wfn", fake_qe)

    # 1. Canonical lorrax.in auto-discovered by gw and interp-points; NOT injected for qe2wfn without [qe2wfn]
    d1 = tmp_path / "only_in"
    d1.mkdir()
    monkeypatch.chdir(d1)
    (d1 / "lorrax.in").write_text('[system]\ncoulomb_truncation = "none"\n[gw]\nnumber_bands = 40\n', encoding="utf-8")

    assert cli.main(["gw"]) == 0
    assert seen_gw[-1] == ["-i", "lorrax.in"]
    assert cli.main(["interp-points"]) == 0
    assert seen_ip[-1] == ["-i", "lorrax.in"]
    assert cli.main(["qe2wfn"]) == 0
    assert seen_qe[-1] == []

    # 2. lorrax.in WITH [qe2wfn] auto-injects for qe2wfn unless --save-dir / -i / --help given
    (d1 / "lorrax.in").write_text(
        '[system]\ncoulomb_truncation = "none"\n[qe2wfn]\nsave_dir = "si.save"\n',
        encoding="utf-8",
    )
    assert cli.main(["qe2wfn"]) == 0
    assert seen_qe[-1] == ["-i", "lorrax.in"]
    assert cli.main(["qe2wfn", "--save-dir", "other.save"]) == 0
    assert seen_qe[-1] == ["--save-dir", "other.save"]
    assert cli.main(["qe2wfn", "--help"]) == 0
    assert seen_qe[-1] == ["--help"]

    # 3. Legacy [cohsex] lorrax.in never triggers qe2wfn auto-injection
    d_leg = tmp_path / "legacy_in"
    d_leg.mkdir()
    monkeypatch.chdir(d_leg)
    (d_leg / "lorrax.in").write_text("[cohsex]\nsys_dim = 3\n", encoding="utf-8")
    assert cli.main(["qe2wfn"]) == 0
    assert seen_qe[-1] == []

    # 4. Both lorrax.in and lorrax.toml present -> refuse with clear message unless -i / --help given
    d_both = tmp_path / "both_decks"
    d_both.mkdir()
    monkeypatch.chdir(d_both)
    (d_both / "lorrax.in").write_text('[system]\ncoulomb_truncation = "none"\n', encoding="utf-8")
    (d_both / "lorrax.toml").write_text('[system]\ncoulomb_truncation = "none"\n', encoding="utf-8")
    with pytest.raises(SystemExit, match=r"both 'lorrax\.in' and 'lorrax\.toml' exist"):
        cli.main(["gw"])
    with pytest.raises(SystemExit, match=r"both 'lorrax\.in' and 'lorrax\.toml' exist"):
        cli.main(["qe2wfn"])
    assert cli.main(["gw", "-i", "lorrax.in"]) == 0
    assert seen_gw[-1] == ["-i", "lorrax.in"]
    assert cli.main(["gw", "--help"]) == 0
    assert seen_gw[-1] == ["--help"]

    # 5. lorrax migrate defaults -o/--output to lorrax.in
    d_mig = tmp_path / "mig"
    d_mig.mkdir()
    monkeypatch.chdir(d_mig)
    old_ini = d_mig / "gw.in"
    old_ini.write_text("[cohsex]\nsys_dim = 3\nnumber_bands = 40\nnval = 4\nncond = 4\n", encoding="utf-8")
    assert cli.main(["migrate", str(old_ini)]) == 0
    out_in = d_mig / "lorrax.in"
    assert out_in.is_file()
    assert "[system]" in out_in.read_text(encoding="utf-8")

