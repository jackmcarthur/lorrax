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
    for cmd in (
        "qe2wfn", "gw", "bands", "downfold", "bse", "exciton-bands", "tdgw",
        "nscf", "interp-points", "onebody", "rotate-wfn", "epsmat", "bsemat", "migrate",
    ):
        assert cmd in out, f"expected canonical 1.0 command {cmd!r} in --help"
    for hidden in ("centroids", "htransform", "prep", "kin-ion", "dipole", "chain", "doctor"):
        assert hidden not in out.lower(), f"unexpected legacy/hidden token {hidden!r} in --help:\n{out}"

    import re
    assert cli.main(["--version"]) == 0
    ver = capsys.readouterr().out.strip()
    assert re.match(r"^lorrax 1\.\d+\.\d+\b", ver), ver

    assert cli.main(["-V"]) == 0
    ver_short = capsys.readouterr().out.strip()
    assert ver_short == ver


def test_lorrax_cli_version_git_rev_and_pyproject(tmp_path):
    import re
    import tomllib
    from pathlib import Path
    import cli

    repo = Path(__file__).resolve().parents[2]
    doc = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))
    proj_ver = doc["project"]["version"]
    assert re.fullmatch(r"1\.\d+\.\d+", proj_ver), proj_ver
    assert doc["project"]["scripts"] == {"lorrax": "cli:main"}

    # Live checkout reports `lorrax <version> (<8-hex>)` via pure-stdlib .git/HEAD read
    live = cli._format_version(str(repo))
    assert re.fullmatch(rf"lorrax {re.escape(proj_ver)} \([0-9a-f]{{8}}\)", live), live

    # Detached HEAD in a synthetic checkout
    det = tmp_path / "detached"
    (det / ".git").mkdir(parents=True)
    (det / "pyproject.toml").write_text('[project]\nversion = "1.0.0"\n', encoding="utf-8")
    (det / ".git" / "HEAD").write_text("0123456789abcdef0123456789abcdef01234567\n", encoding="utf-8")
    assert cli._format_version(str(det)) == "lorrax 1.0.0 (01234567)"

    # Linked worktree (.git file + commondir + packed-refs)
    common = tmp_path / "main_git"
    wt_git = common / "worktrees" / "wt1"
    wt = tmp_path / "wt1"
    wt_git.mkdir(parents=True)
    wt.mkdir()
    (wt / "pyproject.toml").write_text('[project]\nversion = "1.0.0"\n', encoding="utf-8")
    (wt / ".git").write_text(f"gitdir: {wt_git}\n", encoding="utf-8")
    (wt_git / "commondir").write_text("../..\n", encoding="utf-8")
    (wt_git / "HEAD").write_text("ref: refs/heads/feat/test\n", encoding="utf-8")
    (common / "packed-refs").write_text(
        "# pack-refs with: peeled\n"
        "deadbeef1234567890abcdef1234567890abcdef refs/heads/feat/test\n",
        encoding="utf-8",
    )
    assert cli._format_version(str(wt)) == "lorrax 1.0.0 (deadbeef)"

    # Non-git directory omits the parenthesized git revision
    nogit = tmp_path / "wheel_only"
    nogit.mkdir()
    (nogit / "pyproject.toml").write_text('[project]\nversion = "1.0.0"\n', encoding="utf-8")
    assert cli._format_version(str(nogit)) == "lorrax 1.0.0"


def test_lorrax_cli_format_user_error_shapes():
    import tomllib
    import cli

    # 1. Multiline structured GATE error: strips GATE prefix and internal doc: line, preserves Fix:
    exc_multi = ValueError(
        "GATE head_dense_operator: head_dense_file names a dense DFT charge head this deck cannot use.\n"
        "  got:  head_dense_file = 'dense.h5'; head_correction = off builds no head\n"
        "  want: a scalar head (head_correction = full)\n"
        "  fix:  drop head_dense_file, or change the head settings\n"
        "  doc:  docs/input_reference.md, head_dense_file."
    )
    out_multi = cli._format_user_error(exc_multi)
    assert out_multi == (
        "Error: head_dense_file names a dense DFT charge head this deck cannot use.\n"
        "  Fix: drop head_dense_file, or change the head settings"
    )
    assert "GATE " not in out_multi
    assert "docs/input_reference.md" not in out_multi

    # 2. Single-line GATE error with `; want ...`
    exc_want = ValueError("GATE toml_invalid_value: [gw] calculation = 'foo'; want 'g0w0' or 'qsgw'.")
    assert cli._format_user_error(exc_want) == (
        "Error: [gw] calculation = 'foo'\n"
        "  Fix: expected 'g0w0' or 'qsgw'."
    )

    # 3. Single-line GATE error with `; use ...`
    exc_use = ValueError(
        'GATE toml_retired_alias: [system] sys_dim in lorrax.in was removed; '
        'use `coulomb_truncation = "none"` (3D) instead.'
    )
    assert cli._format_user_error(exc_use) == (
        "Error: [system] sys_dim in lorrax.in was removed\n"
        '  Fix: use `coulomb_truncation = "none"` (3D) instead.'
    )

    # 4. Single-line GATE error with inline `; fix:` and `; doc: docs/...`
    exc_inline_fix = ValueError(
        "GATE screening_source_mode: got compute_mode = tangential; "
        "fix: set compute_mode = cohsex; doc: docs/input_reference.md, screening_source."
    )
    out_inline = cli._format_user_error(exc_inline_fix)
    assert out_inline == (
        "Error: got compute_mode = tangential\n"
        "  Fix: set compute_mode = cohsex"
    )
    assert "docs/input_reference.md" not in out_inline

    # 5. FileNotFoundError with OS errno
    exc_fnf = FileNotFoundError(2, "No such file or directory", "missing.in")
    assert cli._format_user_error(exc_fnf) == (
        "Error: file not found: missing.in\n"
        "  Fix: check that the path is spelled correctly and the file exists."
    )

    # 6. TOMLDecodeError
    with pytest.raises(tomllib.TOMLDecodeError) as toml_ei:
        tomllib.loads("[gw\n")
    out_toml = cli._format_user_error(toml_ei.value)
    assert out_toml.startswith("Error: invalid TOML syntax:")
    assert "\n  Fix: " in out_toml


def test_lorrax_cli_boundary_catches_user_errors_and_respects_debug(tmp_path, monkeypatch, capsys):
    import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LORRAX_DEBUG_PRINT", raising=False)

    # Custom DeckError class (does not inherit from ValueError) proves name-based detection without importing bse
    class DeckError(Exception):
        pass

    def _install_fake(mod_name: str, exc_factory):
        fake = types.ModuleType(mod_name)
        fake.cli_main = lambda argv: (_ for _ in ()).throw(exc_factory())  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, mod_name, fake)

    # 1. ValueError with GATE prefix -> clean stderr, exit code 2, no traceback
    _install_fake(
        "gw.gw_jax",
        lambda: ValueError("GATE toml_invalid_value: [gw] calculation = 'bad'; want 'g0w0' or 'qsgw'."),
    )
    assert cli.main(["gw", "-i", "lorrax.in"]) == 2
    err = capsys.readouterr().err
    assert "Error: [gw] calculation = 'bad'" in err
    assert "Fix: expected 'g0w0' or 'qsgw'." in err
    assert "GATE " not in err
    assert "Traceback" not in err

    # 2. FileNotFoundError -> clean stderr, exit code 2
    _install_fake("gw.gw_jax", lambda: FileNotFoundError(2, "No such file or directory", "nope.in"))
    assert cli.main(["gw", "-i", "nope.in"]) == 2
    err = capsys.readouterr().err
    assert "Error: file not found: nope.in" in err
    assert "Fix:" in err

    # 3. DeckError by class name -> clean stderr, exit code 2
    _install_fake("bse.bse_jax", lambda: DeckError("GATE bse_retired_key: `kpm_dos` retired; fix: use haydock = true"))
    assert cli.main(["bse", "-i", "lorrax.in"]) == 2
    err = capsys.readouterr().err
    assert "Error: `kpm_dos` retired" in err
    assert "Fix: use haydock = true" in err
    assert "GATE " not in err

    # 4. KeyError originating inside deck parser (common.deck_toml) -> clean stderr, exit code 2
    def _raise_deck_key_error(argv):
        from common import deck_toml
        view = deck_toml.DeckSectionView({})
        return view["missing_key"]

    fake_gw = types.ModuleType("gw.gw_jax")
    fake_gw.cli_main = _raise_deck_key_error  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gw.gw_jax", fake_gw)
    assert cli.main(["gw", "-i", "lorrax.in"]) == 2
    assert "Error: missing key 'missing_key'" in capsys.readouterr().err

    # 5. --verbose re-raises raw exception (full traceback preserved)
    _install_fake("gw.gw_jax", lambda: ValueError("GATE toml_invalid_value: bad; want good"))
    with pytest.raises(ValueError, match="GATE toml_invalid_value"):
        cli.main(["gw", "--verbose", "-i", "lorrax.in"])

    # 6. LORRAX_DEBUG_PRINT=1 re-raises raw exception; LORRAX_DEBUG_PRINT=0 still formats cleanly
    monkeypatch.setenv("LORRAX_DEBUG_PRINT", "1")
    with pytest.raises(ValueError, match="GATE toml_invalid_value"):
        cli.main(["gw", "-i", "lorrax.in"])

    monkeypatch.setenv("LORRAX_DEBUG_PRINT", "0")
    assert cli.main(["gw", "-i", "lorrax.in"]) == 2
    assert "Error: bad" in capsys.readouterr().err
    monkeypatch.delenv("LORRAX_DEBUG_PRINT", raising=False)

    # 7. Internal programming errors (RuntimeError, non-deck KeyError) propagate untouched
    _install_fake("gw.gw_jax", lambda: RuntimeError("internal bug"))
    with pytest.raises(RuntimeError, match="internal bug"):
        cli.main(["gw", "-i", "lorrax.in"])

    _install_fake("gw.gw_jax", lambda: KeyError("internal_dict_bug"))
    with pytest.raises(KeyError, match="internal_dict_bug"):
        cli.main(["gw", "-i", "lorrax.in"])


def test_lorrax_cli_aliases_and_unknown(monkeypatch):
    import cli

    assert cli.resolve_subcommand("centroids")[:3] == ("interp-points", "centroid.kmeans_cli", "cli_main")
    assert cli.resolve_subcommand("htransform")[:3] == ("bands", "bandstructure.htransform", "cli_main")
    assert cli.resolve_subcommand("prep")[:3] == ("onebody", "psp.get_onebody_mtxels", "cli_main")
    assert cli.resolve_subcommand("kin-ion")[:3] == ("kin-ion", "gw.kin_ion_io", "cli_main")
    assert cli.resolve_subcommand("dipole")[:3] == ("dipole", "psp.get_dipole_mtxels", "cli_main")
    assert cli.resolve_subcommand("chain")[:3] == ("chain", "runtime.chain", "main")
    assert cli.resolve_subcommand("doctor")[:3] == ("doctor", "lxkit.cli", "main")
    assert cli.resolve_subcommand("nscf")[:3] == ("nscf", "psp.run_nscf", "main")
    with pytest.raises(SystemExit, match="unknown subcommand"):
        cli.resolve_subcommand("not-a-command")

    # Verify 0-arg psp.run_nscf:main dispatch passes flags via sys.argv cleanly
    seen_argv: list[list[str]] = []
    fake_nscf = types.ModuleType("psp.run_nscf")
    fake_nscf.main = lambda: (seen_argv.append(list(sys.argv)), 0)[1]  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "psp.run_nscf", fake_nscf)
    assert cli.main(["nscf", "-i", "nscf.in"]) == 0
    assert seen_argv == [["lorrax-nscf", "-i", "nscf.in"]]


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

