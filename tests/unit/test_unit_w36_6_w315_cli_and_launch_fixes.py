"""Unit tests for Wave 36.6 fixes to confirmed w31.5 CLI, deck, qe2wfn, and launch bugs (#1, #2, #5, #7, #10, #11)."""
from __future__ import annotations

import ast
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tomllib
import types

import pytest

_REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Bug #1: lorrax doctor (`lxkit.cli`) & CLI SUBCOMMANDS resolution
# ---------------------------------------------------------------------------

def test_all_cli_subcommands_resolve_and_doctor_cli(tmp_path, monkeypatch, capsys):
    import cli
    import lxkit.cli as lx_cli

    # Every (module, attr) in cli.SUBCOMMANDS must resolve to an existing file + symbol.
    roots = [_REPO / "src", *sorted((_REPO / "services").glob("*/src"))]
    for name, (mod_name, attr, _desc, _flag) in cli.SUBCOMMANDS.items():
        parts = mod_name.split(".")
        found: Path | None = None
        for root in roots:
            p1 = root.joinpath(*parts).with_suffix(".py")
            p2 = root.joinpath(*parts, "__init__.py")
            if p1.is_file():
                found = p1
                break
            if p2.is_file():
                found = p2
                break
        assert found is not None, f"SUBCOMMANDS[{name!r}] module {mod_name!r} does not exist"
        tree = ast.parse(found.read_text(encoding="utf-8"), filename=str(found))
        top_defs: set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                top_defs.add(node.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        top_defs.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                top_defs.add(node.target.id)
        assert attr in top_defs, f"SUBCOMMANDS[{name!r}] missing {attr!r} in {found}"

    # Verify doctor help routes cleanly via both `lorrax doctor --help` and `lorrax help doctor`.
    assert cli.main(["doctor", "--help"]) == 0
    help_out = capsys.readouterr().out
    assert "usage: lorrax doctor" in help_out
    assert "--env-only" in help_out
    assert "--json" in help_out

    assert cli.main(["help", "doctor"]) == 0
    help_out2 = capsys.readouterr().out
    assert "usage: lorrax doctor" in help_out2

    # In an empty directory (no deck), `lorrax doctor` prints env/FFI summary and exits 0.
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    assert cli.main(["doctor"]) == 0
    out_env = capsys.readouterr().out
    assert "LORRAX doctor" in out_env
    assert "Native FFI" in out_env
    assert "Deck        : none" in out_env

    # JSON output mode works cleanly with --env-only.
    assert cli.main(["doctor", "--json", "--env-only"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["deck"] is None
    assert "python" in payload and "ffi" in payload and "checkout" in payload

    # When -i / --deck is passed (or lorrax.in exists in CWD), delegates to lxkit.deck_doctor
    # in-process (gpu=False by default, never allocating nodes).
    seen_ns: list[object] = []

    def _fake_inspect(ns):
        seen_ns.append(ns)
        print("DECK_DOCTOR_OK")

    import lxkit.deck_doctor as dd
    monkeypatch.setattr(dd, "inspect_deck", _fake_inspect)

    deck_file = empty / "lorrax.in"
    deck_file.write_text('[system]\ncoulomb_truncation = "none"\n[gw]\nnumber_bands = 20\n', encoding="utf-8")

    # Auto-discovered lorrax.in in CWD
    assert cli.main(["doctor"]) == 0
    out_auto = capsys.readouterr().out
    assert "DECK_DOCTOR_OK" in out_auto
    assert len(seen_ns) == 1 and seen_ns[-1].deck == "lorrax.in" and seen_ns[-1].gpu is False

    # Explicit -i and --deck
    assert cli.main(["doctor", "-i", str(deck_file)]) == 0
    _ = capsys.readouterr()
    assert seen_ns[-1].deck == str(deck_file)

    assert cli.main(["doctor", "--deck", str(deck_file), "--json"]) == 0
    j_deck = json.loads(capsys.readouterr().out)
    assert j_deck["ok"] is True
    assert j_deck["deck"]["ok"] is True
    assert "DECK_DOCTOR_OK" in j_deck["deck"]["output"]

    # --env-only skips CWD deck auto-discovery even when lorrax.in exists
    before = len(seen_ns)
    assert cli.main(["doctor", "--env-only"]) == 0
    _ = capsys.readouterr()
    assert len(seen_ns) == before

    # Ambiguous CWD (both lorrax.in and lorrax.toml) returns rc=2 cleanly
    (empty / "lorrax.toml").write_text('[system]\ncoulomb_truncation = "none"\n', encoding="utf-8")
    assert cli.main(["doctor"]) == 2
    assert "both 'lorrax.in' and 'lorrax.toml'" in capsys.readouterr().err

    # Direct lxkit.cli.main invocation works with or without leading "doctor"
    assert lx_cli.main(["--env-only", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_lxkit_cli_is_pure_stdlib_at_import():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO / "services" / "lxkit" / "src")
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, lxkit.cli; "
            "bad = [m for m in ('jax', 'numpy', 'h5py', 'scipy') if m in sys.modules]; "
            "assert not bad, bad",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


# ---------------------------------------------------------------------------
# Bug #2 (Rule 7B in qe2wfn.py) & Bug #11 (_auto_workers CPU affinity)
# ---------------------------------------------------------------------------

def test_qe2wfn_auto_workers_affinity_and_rule7b(monkeypatch):
    import file_io.qe2wfn as qmod

    for k in (
        "PMI_SIZE", "PMIX_SIZE", "PALS_LOCAL_SIZE", "OMPI_COMM_WORLD_SIZE",
        "SLURM_STEP_NUM_TASKS", "SLURM_STEP_ID", "SLURM_PROCID", "SLURM_NTASKS",
    ):
        monkeypatch.delenv(k, raising=False)

    # Respects cgroup / taskset CPU affinity rather than host-wide os.cpu_count().
    monkeypatch.setattr(qmod.os, "cpu_count", lambda: 128)
    monkeypatch.setattr(qmod.os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    assert qmod._auto_workers() == 4

    # Clamps large affinity masks at 16.
    monkeypatch.setattr(qmod.os, "sched_getaffinity", lambda _pid: set(range(64)))
    assert qmod._auto_workers() == 16

    # Falls back cleanly to os.cpu_count() if sched_getaffinity raises OSError.
    def _no_aff(_pid):
        raise OSError("unsupported")

    monkeypatch.setattr(qmod.os, "sched_getaffinity", _no_aff)
    monkeypatch.setattr(qmod.os, "cpu_count", lambda: 6)
    assert qmod._auto_workers() == 6

    # Multi-rank comm returns 1; malformed comms do not crash.
    assert qmod._auto_workers(comm=types.SimpleNamespace(Get_size=lambda: 4)) == 1
    assert qmod._auto_workers(comm=types.SimpleNamespace(Get_size=lambda: 1)) == 6
    assert qmod._auto_workers(comm=object()) == 6

    def _bad_size():
        raise ValueError("broken comm")

    assert qmod._auto_workers(comm=types.SimpleNamespace(Get_size=_bad_size)) == 6

    # Verify AST Rule 7B compliance inside _auto_workers (no silent broad `except Exception: pass`).
    src = (_REPO / "src" / "file_io" / "qe2wfn.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_auto_workers"
    )
    for node in ast.walk(fn):
        if isinstance(node, ast.ExceptHandler):
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name) and node.type.id in ("Exception", "BaseException")
            )
            assert not is_broad, f"broad except handler left in _auto_workers at L{node.lineno}"


# ---------------------------------------------------------------------------
# Bug #5: TOML syntax/typo refusal vs legacy INI, broken [qe2wfn], [interp_points]
# ---------------------------------------------------------------------------

def test_is_toml_deck_refuses_broken_toml_and_preserves_legacy_ini(tmp_path):
    from common.deck_toml import is_toml_deck, stage_downfold_bse_toml
    from gw.gw_config import read_lorrax_input

    # 1. Legacy [cohsex] and bare [gw] INI decks still return False and parse as INI.
    leg_cohsex = tmp_path / "cohsex.in"
    leg_cohsex.write_text("[cohsex]\nsys_dim = 3\nnumber_bands = 40\n", encoding="utf-8")
    assert is_toml_deck(str(leg_cohsex)) is False
    assert read_lorrax_input(str(leg_cohsex))["sys_dim"] == 3

    leg_gw_unquoted = tmp_path / "legacy_gw_wfn.in"
    leg_gw_unquoted.write_text("[gw]\nsys_dim = 3\nwfn_file = WFN.h5\n", encoding="utf-8")
    assert is_toml_deck(str(leg_gw_unquoted)) is False
    assert read_lorrax_input(str(leg_gw_unquoted))["sys_dim"] == 3

    leg_gw_numeric = tmp_path / "legacy_gw_sysdim.in"
    leg_gw_numeric.write_text("[gw]\nsys_dim = 3\nnumber_bands = 80\n", encoding="utf-8")
    assert is_toml_deck(str(leg_gw_numeric)) is False
    assert read_lorrax_input(str(leg_gw_numeric))["sys_dim"] == 3

    # Pure numeric TOML [gw] still detects as TOML.
    num_toml = tmp_path / "num_toml.in"
    num_toml.write_text("[gw]\nnumber_bands = 64\nnval = 4\nncond = 4\neqp_tolerance = 3.0\n", encoding="utf-8")
    assert is_toml_deck(str(num_toml)) is True

    # 2. Broken TOML syntax in lorrax.in does NOT silently fall through to legacy INI.
    syn_err = tmp_path / "lorrax_syn.in"
    syn_err.write_text('[system]\ncoulomb_truncation = "none\n[gw]\nnumber_bands = 40\n', encoding="utf-8")
    assert is_toml_deck(str(syn_err)) is True
    with pytest.raises(tomllib.TOMLDecodeError):
        read_lorrax_input(str(syn_err))

    # Bare [gw] with TOML array syntax error also raises TOMLDecodeError.
    arr_err = tmp_path / "lorrax_arr.in"
    arr_err.write_text("[gw]\nsigma_omega_range = [-5.0, 5.0\n", encoding="utf-8")
    assert is_toml_deck(str(arr_err)) is True
    with pytest.raises(tomllib.TOMLDecodeError):
        read_lorrax_input(str(arr_err))

    # 3. Unknown table typo alongside [system] in lorrax.in raises GATE toml_unknown_table.
    typo_tbl = tmp_path / "lorrax_typo.in"
    typo_tbl.write_text('[system]\ncoulomb_truncation = "none"\n[gww]\nnumber_bands = 40\n', encoding="utf-8")
    assert is_toml_deck(str(typo_tbl)) is True
    with pytest.raises(ValueError, match=r"GATE toml_unknown_table.*gww"):
        read_lorrax_input(str(typo_tbl))

    # 4. [interp_points] invalid values refuse with GATE toml_invalid_value.
    for sec, bad_line in (
        ("interp_points", 'refine = "coulmb"'),
        ("interp_points", "refine = true"),
        ("interp_points", 'density_mode = "charge"'),
        ("interp_points", "density_mode = 42"),
        ("interp_points", 'n_points = "many"'),
        ("interp_points", "n_points = 0"),
        ("interp_points", "n_points = -10"),
        ("interp_points", "n_points = true"),
        ("interp_points", "n_points = 12.5"),
    ):
        p = tmp_path / f"bad_{sec}_{abs(hash(bad_line))}.in"
        p.write_text(
            f'[system]\ncoulomb_truncation = "none"\n[gw]\nnumber_bands = 40\n[{sec}]\n{bad_line}\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="GATE toml_invalid_value"):
            read_lorrax_input(str(p))

    # Valid [interp_points] combinations pass cleanly.
    ok_ip = tmp_path / "ok_ip.in"
    ok_ip.write_text(
        '[system]\ncoulomb_truncation = "none"\n[gw]\nnumber_bands = 40\n'
        '[interp_points]\nn_points = "auto"\nrefine = "auto"\ndensity_mode = "auto"\n',
        encoding="utf-8",
    )
    parsed = read_lorrax_input(str(ok_ip))
    assert parsed["_toml_centroids"]["n_centroids"] == "auto"

    # 5. stage_downfold_bse_toml header comment references lorrax.in (not lorrax.toml).
    staged = stage_downfold_bse_toml(str(ok_ip), str(tmp_path / "c.txt"))
    assert "lorrax.in" in staged.splitlines()[1]
    assert "lorrax.toml" not in staged.splitlines()[1]


def test_cli_qe2wfn_refuses_broken_qe2wfn_section_in_lorrax_in(tmp_path, monkeypatch):
    import cli

    fake_qe = types.ModuleType("file_io.qe2wfn")
    fake_qe.cli_main = lambda argv: 0  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "file_io.qe2wfn", fake_qe)

    # Syntax error inside [qe2wfn] must NOT be silently ignored by `lorrax qe2wfn`.
    d_syn = tmp_path / "broken_qe_syn"
    d_syn.mkdir()
    monkeypatch.chdir(d_syn)
    (d_syn / "lorrax.in").write_text(
        '[system]\ncoulomb_truncation = "none"\n[qe2wfn]\nsave_dir = "si.save\n',
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match=r"failed to parse \[qe2wfn\]"):
        cli.main(["qe2wfn"])

    # Unknown table typo alongside [qe2wfn] also fails loudly instead of being ignored.
    d_unk = tmp_path / "broken_qe_unk"
    d_unk.mkdir()
    monkeypatch.chdir(d_unk)
    (d_unk / "lorrax.in").write_text(
        '[system]\ncoulomb_truncation = "none"\n[gww]\nnumber_bands = 40\n[qe2wfn]\nsave_dir = "si.save"\n',
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match=r"failed to parse \[qe2wfn\].*GATE toml_unknown_table"):
        cli.main(["qe2wfn"])


# ---------------------------------------------------------------------------
# Bug #10: LORRAX_ALL_GPUS=1 and PMI_LOCAL_RANK in _STEP_ENVS
# ---------------------------------------------------------------------------

def test_launch_env_all_gpus_and_pmi_local_rank_step_detection(tmp_path):
    from runtime import launch_env

    assert "PMI_LOCAL_RANK" in launch_env._STEP_ENVS

    # PMI_LOCAL_RANK alone qualifies as an MPI step for thread hygiene.
    env_pmi = {
        "PMI_LOCAL_RANK": "1",
        "OMP_NUM_THREADS": "4",
        "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        "SCRATCH": str(tmp_path),
    }
    res_pmi = launch_env.prepare_launch_environment(env=env_pmi, has_kfd=False, has_nvidiactl=True)
    assert env_pmi["CUDA_VISIBLE_DEVICES"] == "1"
    assert "OMP_NUM_THREADS=4" in env_pmi["LORRAX_RANK_THREADS"]
    assert "skipped" not in str(res_pmi["thread_action"])

    # LORRAX_ALL_GPUS=1 skips GPU narrowing even inside Slurm/MPI steps or with LORRAX_GPU_DEVICE.
    for val in ("1", "true", "YES", "on"):
        env_all = {
            "SLURM_LOCALID": "2",
            "CUDA_VISIBLE_DEVICES": "0,1,2,3",
            "LORRAX_ALL_GPUS": val,
            "SCRATCH": str(tmp_path),
        }
        res_all = launch_env.prepare_launch_environment(env=env_all, has_kfd=False, has_nvidiactl=True)
        assert env_all["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
        assert res_all["gpu_device"] is None
        assert res_all["gpu_action"] == "skipped (LORRAX_ALL_GPUS=1)"


# ---------------------------------------------------------------------------
# Bug #7 & #10 (shell): runtime_image.sh multi-user restore & --all-gpus
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not (shutil.which("bash") and shutil.which("flock") and shutil.which("tar")),
    reason="needs bash, flock and GNU tar",
)
def test_runtime_image_multiuser_permissions_fallback_and_all_gpus(tmp_path):
    script = _REPO / "scripts" / "runtime_image.sh"
    install_deps = _REPO / "config" / "perlmutter" / "install_deps.sh"

    # install_deps.sh defaults to shared /tmp/lorrax-rt with sticky 1777 + a+rX before pack.
    inst_text = install_deps.read_text(encoding="utf-8")
    assert 'NODE_DIR="$_r/lorrax-rt"' in inst_text
    assert "chmod 1777" in inst_text
    assert "chmod -R a+rX" in inst_text

    # Build a synthetic archive under a shared-style parent directory.
    parent = tmp_path / "lorrax-rt"
    tree = parent / "rt-shared"
    venv_cuda = tree / "lorrax" / ".venv" / "lib" / "python3.12" / "site-packages" / "nvidia" / "cu13" / "lib"
    venv_cuda.mkdir(parents=True)
    (venv_cuda / "libcudart.so.13").write_bytes(b"stub-cudart")
    sel = tree / "lorrax" / "src" / "ffi" / "cpp" / "select_gpu.sh"
    sel.parent.mkdir(parents=True)
    sel.write_text('#!/usr/bin/env bash\nexec "$@"\n', encoding="utf-8")
    sel.chmod(0o755)
    sample = tree / "lorrax" / "file.txt"
    sample.write_text("hello\n", encoding="utf-8")
    os.utime(sample, ns=(1_792_812_330_754_568_034, 1_792_812_330_754_568_034))
    sample_mtime = sample.stat().st_mtime_ns

    store = tmp_path / "prefix" / "images"
    store.mkdir(parents=True)
    archive = store / "rt-shared.tar"
    subprocess.run(["bash", str(script), "pack", str(tree), str(archive)], check=True)
    shutil.rmtree(parent)

    # 1. Fresh restore sets sticky 1777 on parent, per-user .use.lock.<uid> (0644),
    #    world-readable/executable (a+rX) image files, pre-created launch/libcudart.so, and exact mtime_ns.
    r1 = subprocess.run(
        ["bash", str(script), "restore", str(archive)],
        capture_output=True, text=True, check=True,
    )
    assert r1.stdout.strip() == str(tree)
    assert stat.S_IMODE(parent.stat().st_mode) == 0o1777
    uid = os.getuid()
    use_lock = parent / f".rt-shared.use.lock.{uid}"
    assert use_lock.is_file()
    assert (stat.S_IMODE(use_lock.stat().st_mode) & 0o444) == 0o444
    assert (stat.S_IMODE(sample.stat().st_mode) & 0o004) == 0o004
    assert sample.stat().st_mtime_ns == sample_mtime
    assert (tree / "launch" / "libcudart.so").is_symlink()

    # 2. `run --all-gpus` exports LORRAX_ALL_GPUS=1; `run` without it leaves LORRAX_ALL_GPUS unset.
    clean_env = {k: v for k, v in os.environ.items() if k != "LORRAX_ALL_GPUS"}
    r_all = subprocess.run(
        ["bash", str(script), "run", str(archive), "--all-gpus", "--",
         "bash", "-c", 'printf "%s" "${LORRAX_ALL_GPUS:-UNSET}"'],
        env=clean_env, capture_output=True, text=True, check=True,
    )
    assert r_all.stdout == "1"

    r_norm = subprocess.run(
        ["bash", str(script), "run", str(archive), "--",
         "bash", "-c", 'printf "%s" "${LORRAX_ALL_GPUS:-UNSET}"'],
        env=clean_env, capture_output=True, text=True, check=True,
    )
    assert r_norm.stdout == "UNSET"

    # 3. Clean respects a per-user use lock held via LOCK_SH (checked via O_RDONLY).
    other = parent / "rt-other"
    other.mkdir()
    (other / ".lorrax-image").write_text("other-id\n", encoding="utf-8")
    other_lock = parent / ".rt-other.use.lock.99999"
    other_lock.touch()
    other_lock.chmod(0o644)
    with open(other_lock, "r", encoding="utf-8") as held:
        fcntl.flock(held, fcntl.LOCK_SH)
        subprocess.run(["bash", str(script), "clean", str(archive)], check=True)
        assert other.is_dir()
    subprocess.run(["bash", str(script), "clean", str(archive)], check=True)
    assert not other.exists() and tree.is_dir()

    # 4. Backward compatibility: an older per-user archive whose baked parent
    #    /tmp/lorrax-<installer> already exists and is NOT writable (mode 0555
    #    simulating another user's 0700 dir) reuses a readable tree or falls back
    #    cleanly to _restore_shared instead of dying with "cannot create $parent".
    if os.geteuid() != 0:
        old_parent = tmp_path / "lorrax-installer"
        old_tree = old_parent / "rt-legacy"
        (old_tree / "lorrax").mkdir(parents=True)
        (old_tree / "lorrax" / "legacy.txt").write_text("legacy\n", encoding="utf-8")
        old_store = tmp_path / "old_prefix" / "images"
        old_store.mkdir(parents=True)
        old_archive = old_store / "rt-legacy.tar"
        subprocess.run(["bash", str(script), "pack", str(old_tree), str(old_archive)], check=True)
        shutil.rmtree(old_parent)

        # First restore normally so old_tree has .lorrax-image, then lock old_parent read-only.
        subprocess.run(["bash", str(script), "restore", str(old_archive)], check=True, capture_output=True)

        # 4a. Parent read-only (0555) with image already restored & readable -> reuses old_tree.
        old_parent.chmod(0o555)
        try:
            r_ro_hit = subprocess.run(
                ["bash", str(script), "restore", str(old_archive)],
                capture_output=True, text=True, check=True,
            )
            assert r_ro_hit.stdout.strip() == str(old_tree)
        finally:
            old_parent.chmod(0o755)

        # 4b. Parent read-only (0555) WITHOUT old_tree -> falls back cleanly to shared unpacked copy.
        shutil.rmtree(old_tree)
        old_parent.chmod(0o555)
        try:
            r_ro_fb = subprocess.run(
                ["bash", str(script), "restore", str(old_archive)],
                capture_output=True, text=True, check=True,
            )
            expected_shared = tmp_path / "old_prefix" / "unpacked" / "rt-legacy"
            assert r_ro_fb.stdout.strip() == str(expected_shared)
            assert "not writable" in r_ro_fb.stderr
            assert (expected_shared / "lorrax" / "legacy.txt").is_file()
        finally:
            old_parent.chmod(0o755)


# ---------------------------------------------------------------------------
# Bugs #15 & #16: `lorrax doctor` TOML kgrid check + `restart = "do_preprocessing"`
# ---------------------------------------------------------------------------

def test_lorrax_doctor_toml_kgrid_and_do_preprocessing(tmp_path, monkeypatch, capsys):
    """`lorrax doctor` passes header.kgrid to with_band_request and allows do_preprocessing."""
    import lxkit.cli as lxcli

    fixture_wfn = _REPO / "tests" / "hsuite" / "fixture" / "WFN.h5"
    if not fixture_wfn.is_file():
        pytest.skip("tests/hsuite/fixture/WFN.h5 not available")

    run_dir = tmp_path / "doctor_preproc"
    run_dir.mkdir()
    shutil.copy(fixture_wfn, run_dir / "WFN.h5")

    # 1. Valid TOML lorrax.in with restart = "do_preprocessing" passes without pre-built centroids/onebody.
    (run_dir / "lorrax.in").write_text(
        '[system]\ncoulomb_truncation = "none"\nkgrid = [5, 5, 1]\n\n'
        '[gw]\ncalculation = "g0w0"\nfrequency_dependence = "cohsex"\n'
        'restart = "do_preprocessing"\neqp_tolerance = 5.0\n'
        'number_bands = 7\nnval = 3\nncond = 2\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(run_dir)
    rc = lxcli.main(["doctor", "--source-root", str(_REPO)])
    out = capsys.readouterr()
    assert rc == 0, f"doctor failed: stdout={out.out}\nstderr={out.err}"
    assert f"LORRAX doctor (v{lxcli._lorrax_version(_REPO)})" in out.out
    assert "INPUT_FILE WILL_BUILD role='ISDF centroids'" in out.out
    assert "DECK_DOCTOR_OK" in out.out

    # 2. Mismatched [system] kgrid is now caught live by `lorrax doctor` via GATE kgrid_mismatch.
    (run_dir / "lorrax.in").write_text(
        '[system]\ncoulomb_truncation = "none"\nkgrid = [4, 4, 1]\n\n'
        '[gw]\ncalculation = "g0w0"\nfrequency_dependence = "cohsex"\n'
        'restart = "do_preprocessing"\nnumber_bands = 7\nnval = 3\nncond = 2\n',
        encoding="utf-8",
    )
    rc_bad = lxcli.main(["doctor", "--source-root", str(_REPO)])
    out_bad = capsys.readouterr()
    assert rc_bad == 2
    assert "kgrid_mismatch" in out_bad.err
