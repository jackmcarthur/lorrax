"""Wave 38 unit tests: cross-driver hardening, zero-ratchet cleanup, and dead-code pruning.

Covers:
1. ``psp.dft_operators.dense_matrix_k`` & ``dense_matrix_k_sharded``: strictly
   distinct increasing pad diagonals in ``(h_pad, 2 * h_pad]`` (Rule K-3),
   exact parity across ``nspinor in (1, 2)``, hoisted ``SphereBoxPlan``, and
   stage-cache clear hook registration in ``runtime._STAGE_CACHE_HOOK_SPECS``.
2. ``runtime._DEVICE_TOTAL_CACHE``: strong-ref identity check without ``id()``,
   honoring monkeypatched ``device_total_bytes`` and visibility env vars.
3. ``gw.isdf_fitting``: dead ``_add_pad_diagonal_program`` / ``add_pad_diagonal_sharded``
   pruned cleanly.
4. ``file_io._disk_spill._resolve_zspill_coalesce_bytes`` &
   ``common.gpu_utils.rank_local_host_avail_bytes``: zero collectives and zero
   Rule 4B hits in ``_disk_spill.py``.
5. ``tdagw.stages.open_outputs`` & ``_write_chunk``: wrapped in
   ``common.collectives.rank0_transaction`` so rank-0 I/O failures broadcast
   cleanly at ``P > 1`` while preserving single-rank exception semantics.
6. ``bse.bsemat_export._downfold_stage``: routes scratch directory resolution
   through canonical ``common.collectives.resolve_scratch_dir`` (Rule 10c1),
   preferring writable ``scratch_dir`` / ``out_dir`` over read-only parent GW
   ``restart`` directory.
7. ``tdagw.td_config``, ``gw.epsmat_config``, and ``gw.downfold_config``:
   route deck reads (both TOML and INI) through ``file_io.commit_state.rank0_read_payload``
   when ``P > 1`` with zero eager JAX import at ``P == 1``.
"""
from __future__ import annotations

import ast
import builtins
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Rule K-3 pad-diagonal spread + sharded parity + stage-cache clear hook
# ---------------------------------------------------------------------------

def test_dft_operators_dense_matrix_k_distinct_pad_diagonals_and_cache_hook():
    """dense_matrix_k & dense_matrix_k_sharded stamp strictly increasing pad diagonals (> h_pad)."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from common.collectives import gather_to_host
    from ffi.fft import xla_reference
    import runtime
    from psp import dft_operators

    assert ("psp.dft_operators", "clear_dense_matrix_k_sharded_cache") in runtime._STAGE_CACHE_HOOK_SPECS

    devs = jax.devices()
    mesh = (
        Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))
        if len(devs) >= 4
        else Mesh(np.asarray(devs[:1]).reshape(1, 1), ("x", "y"))
    )

    rng = np.random.default_rng(3801)
    fft_grid = (4, 4, 4)
    ngkmax = 8
    n_live = 5
    Gx = np.array([0, 1, 0, 0, 3, 0, 0, 0], dtype=np.int32)
    Gy = np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=np.int32)
    Gz = np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=np.int32)
    mask = np.array([True] * n_live + [False] * (ngkmax - n_live), dtype=bool)
    T_diag = np.array([0.0, 0.8, 1.1, 1.4, 1.9, 0.0, 0.0, 0.0], dtype=np.float64)
    V_scf = rng.normal(scale=0.3, size=fft_grid).astype(np.float64)
    vnl_Z = (rng.normal(size=(2, ngkmax)) + 1j * rng.normal(size=(2, ngkmax))).astype(np.complex128)
    vnl_Z[:, ~mask] = 0.0

    dft_operators.clear_dense_matrix_k_sharded_cache()
    assert dft_operators._dense_matrix_k_sharded_kernel.cache_info().currsize == 0

    with xla_reference():
        for nspinor in (1, 2):
            A = (
                rng.normal(size=(nspinor * 2, nspinor * 2))
                + 1j * rng.normal(size=(nspinor * 2, nspinor * 2))
            )
            H_e = 0.5 * (A + A.conj().T)
            vnl_E = H_e.reshape(nspinor, 2, nspinor, 2).transpose(0, 2, 1, 3).astype(np.complex128)

            H_ref, h_pad = dft_operators.dense_matrix_k(
                jnp.asarray(T_diag), jnp.asarray(V_scf),
                jnp.asarray(Gx), jnp.asarray(Gy), jnp.asarray(Gz),
                jnp.asarray(vnl_Z), jnp.asarray(vnl_E), jnp.asarray(mask),
                nspinor=nspinor,
            )
            H_sh, h_pad_sh = dft_operators.dense_matrix_k_sharded(
                T_diag, V_scf, Gx, Gy, Gz, vnl_Z, vnl_E, mask,
                nspinor=nspinor, mesh=mesh, col_chunk=4,
            )
            H_ref_np = np.asarray(H_ref)
            H_sh_np = np.asarray(gather_to_host(H_sh))
            h_pad_val = float(h_pad)
            h_pad_sh_val = float(gather_to_host(h_pad_sh))

            np.testing.assert_allclose(h_pad_sh_val, h_pad_val, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(H_sh_np, H_ref_np, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(H_ref_np, H_ref_np.conj().T, rtol=1e-13, atol=1e-13)

            pad = np.tile(~mask, nspinor)
            pad_diag = np.diag(H_ref_np)[pad]
            assert pad_diag.size == nspinor * (ngkmax - n_live)
            assert np.all(pad_diag.real > h_pad_val)
            assert np.all(pad_diag.real <= 2.0 * h_pad_val + 1e-12)
            assert np.all(np.diff(pad_diag.real) > 0.0)
            np.testing.assert_allclose(pad_diag.imag, 0.0, atol=1e-14)

    assert dft_operators._dense_matrix_k_sharded_kernel.cache_info().currsize >= 1
    invoked = runtime.release_stage_caches()
    assert "psp.dft_operators.clear_dense_matrix_k_sharded_cache" in invoked
    assert dft_operators._dense_matrix_k_sharded_kernel.cache_info().currsize == 0


# ---------------------------------------------------------------------------
# 2. _DEVICE_TOTAL_CACHE: strong-ref identity without id()
# ---------------------------------------------------------------------------

def test_runtime_device_total_cache_monkeypatch_without_raw_id(monkeypatch):
    """_cached_device_total_bytes honors monkeypatched device_total_bytes with zero raw id() keys."""
    import runtime
    import runtime.xla_memory as xla_mem

    runtime._DEVICE_TOTAL_CACHE.clear()
    calls: list[tuple[str, int]] = []

    def _fn_a(ordinal: int = 0) -> int:
        calls.append(("a", int(ordinal)))
        return 40_000_000_000

    def _fn_b(ordinal: int = 0) -> int:
        calls.append(("b", int(ordinal)))
        return 80_000_000_000

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)

    monkeypatch.setattr(xla_mem, "device_total_bytes", _fn_a)
    assert runtime._cached_device_total_bytes(0) == 40_000_000_000
    assert runtime._cached_device_total_bytes(0) == 40_000_000_000
    assert calls == [("a", 0)]

    # Swapping device_total_bytes invalidates via strong-ref identity check (no id()).
    monkeypatch.setattr(xla_mem, "device_total_bytes", _fn_b)
    assert runtime._cached_device_total_bytes(0) == 80_000_000_000
    assert runtime._cached_device_total_bytes(0) == 80_000_000_000
    assert calls == [("a", 0), ("b", 0)]

    # Changing visibility env creates a distinct cache entry.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert runtime._cached_device_total_bytes(0) == 80_000_000_000
    assert calls == [("a", 0), ("b", 0), ("b", 0)]

    # Confirm AST lint sees 0 raw id() cache keys in src/runtime/__init__.py.
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_lint_no_dev_cache",
        REPO_ROOT / "tools" / "lint" / "test_no_device_array_global_caches.py",
    )
    lint_mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(lint_mod)
    rt_src = (REPO_ROOT / "src" / "runtime" / "__init__.py").read_text(encoding="utf-8")
    assert lint_mod.scan_raw_id_module_cache_keys(rt_src, "src/runtime/__init__.py") == []


# ---------------------------------------------------------------------------
# 3. Dead pad-diagonal pruning in src/gw/isdf_fitting.py
# ---------------------------------------------------------------------------

def test_isdf_fitting_dead_pad_diagonal_pruned():
    """_add_pad_diagonal_program and add_pad_diagonal_sharded are deleted from src/gw/isdf_fitting.py."""
    src_text = (REPO_ROOT / "src" / "gw" / "isdf_fitting.py").read_text(encoding="utf-8")
    tree = ast.parse(src_text, filename="src/gw/isdf_fitting.py")
    top_defs = {
        node.name for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "_add_pad_diagonal_program" not in top_defs
    assert "add_pad_diagonal_sharded" not in top_defs
    assert "_conj_donate_program" in top_defs


# ---------------------------------------------------------------------------
# 4. Rule 4B zero-ratchet: _resolve_zspill_coalesce_bytes -> gpu_utils helper
# ---------------------------------------------------------------------------

def test_zspill_coalesce_uses_gpu_utils_rank_local_helper_and_zero_rule_4b(monkeypatch):
    """_resolve_zspill_coalesce_bytes routes through gpu_utils.rank_local_host_avail_bytes cleanly."""
    import importlib.util
    from common import gpu_utils
    from file_io import _disk_spill as ds_mod

    MiB, GiB = 1 << 20, 1 << 30
    seen_fallback: list[int] = []

    def _spy_avail(*, fallback_ranks: int = 1):
        seen_fallback.append(int(fallback_ranks))
        return float(6 * GiB)

    monkeypatch.setattr(gpu_utils, "rank_local_host_avail_bytes", _spy_avail)
    got = ds_mod._resolve_zspill_coalesce_bytes(256 * MiB, atom_bytes=512 * 1024)
    assert got == int(0.10 * 6 * GiB)
    assert len(seen_fallback) == 1 and seen_fallback[0] >= 1

    # Verify rank_local_host_avail_bytes itself respects get_host_memory_available_bytes & local_ranks_per_node.
    monkeypatch.undo()
    monkeypatch.setattr(gpu_utils, "get_host_memory_available_bytes", lambda: 32 * GiB)
    monkeypatch.setattr(gpu_utils, "local_ranks_per_node", lambda: 4)
    assert gpu_utils.rank_local_host_avail_bytes(fallback_ranks=2) == float(8 * GiB)
    monkeypatch.setattr(gpu_utils, "local_ranks_per_node", lambda: None)
    assert gpu_utils.rank_local_host_avail_bytes(fallback_ranks=2) == float(16 * GiB)

    # Confirm Rule 4B AST scanner reports 0 hits on src/file_io/_disk_spill.py.
    spec = importlib.util.spec_from_file_location(
        "_lint_ram_fs",
        REPO_ROOT / "tools" / "lint" / "test_ram_fs_agreement_lint.py",
    )
    lint_mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(lint_mod)
    ds_src = (REPO_ROOT / "src" / "file_io" / "_disk_spill.py").read_text(encoding="utf-8")
    assert lint_mod.scan_unagreed_memory_branch_and_helpers(ds_src, "src/file_io/_disk_spill.py") == []


# ---------------------------------------------------------------------------
# 5. tdgw open_outputs & _write_chunk collective rank0_transaction contract
# ---------------------------------------------------------------------------

def test_tdagw_open_outputs_and_write_chunk_use_rank0_transaction(tmp_path, monkeypatch):
    """Both open_outputs and _write_chunk enter rank0_transaction symmetrically on all ranks."""
    from tdagw import stages, tdgw_io

    tx_log: list[tuple[str, str]] = []

    def _fake_tx(path, *, stage, write, validate=None, return_value=False):
        tx_log.append((str(path), str(stage)))
        write()

    monkeypatch.setattr(stages, "rank0_transaction", _fake_tx)
    monkeypatch.setattr(stages, "process_count", lambda: 4)

    init_calls: list[str] = []
    toml_calls: list[str] = []
    monkeypatch.setattr(tdgw_io, "init_output", lambda p, *a, **kw: init_calls.append(str(p)))
    monkeypatch.setattr(tdgw_io, "dump_toml", lambda p, *a, **kw: toml_calls.append(str(p)))

    deck = SimpleNamespace(
        values={
            "control.timesteps.t0": 0.0,
            "control.timesteps.tf": 4.0,
            "control.timesteps.dt_measure": 1.0,
            "control.files.outdir": str(tmp_path / "td_out"),
        },
        trials=({"E_x": 1.0},),
        measurements=(("efield", "Efield", {}),),
        tdgw={"system": {}},
    )
    system = SimpleNamespace(hdr={"e_kn": np.zeros((2, 2))}, nk=2, bands=(1, 3, 1), ops=SimpleNamespace())

    outs = stages.open_outputs(deck, system)
    assert len(outs.paths) == 1
    assert tx_log[-1] == (outs.paths[0], "tdagw.open_outputs")
    assert init_calls == [outs.paths[0]]
    assert len(toml_calls) == 1

    # Verify _write_chunk calls rank0_transaction and broadcasts failure at P > 1.
    sample_writes: list[str] = []
    ckpt_writes: list[str] = []
    monkeypatch.setattr(tdgw_io, "write_samples", lambda p, rows: sample_writes.append(str(p)))
    monkeypatch.setattr(tdgw_io, "write_checkpoint", lambda p, **kw: ckpt_writes.append(str(p)))

    rho = np.zeros((1, 2, 2, 2), dtype=np.complex128)
    samples = {"efield": np.zeros((2, 1, 3), dtype=np.float64)}
    stages._write_chunk(
        outs, system, 0, 2, samples,
        lambda: (rho, [np.zeros(2)], 2), 1.0, "fp",
    )
    assert tx_log[-1] == (outs.paths[0], "tdagw.write_chunk")
    assert sample_writes == [outs.paths[0]]
    assert ckpt_writes == [outs.paths[0]]

    # Simulate rank-0 disk error wrapped by agree_io_error at P > 1 vs P == 1.
    class _CustomStop(RuntimeError):
        pass

    def _boom(*_a, **_kw):
        raise _CustomStop("disk quota exceeded")

    monkeypatch.setattr(tdgw_io, "write_samples", _boom)

    def _tx_like_real(path, *, stage, write, validate=None, return_value=False):
        try:
            write()
        except BaseException as exc:
            raise RuntimeError(f"GATE io_global_commit: {path} {stage}: {exc}") from exc

    monkeypatch.setattr(stages, "rank0_transaction", _tx_like_real)

    # At P > 1, agreed RuntimeError propagates to all ranks (no peer hang).
    monkeypatch.setattr(stages, "process_count", lambda: 4)
    with pytest.raises(RuntimeError, match="GATE io_global_commit"):
        stages._write_chunk(
            outs, system, 0, 2, samples,
            lambda: (rho, [np.zeros(2)], 2), 1.0, "fp",
        )

    # At P == 1, original exception subclass is preserved for local interruption tests.
    monkeypatch.setattr(stages, "process_count", lambda: 1)
    with pytest.raises(_CustomStop, match="disk quota exceeded"):
        stages._write_chunk(
            outs, system, 0, 2, samples,
            lambda: (rho, [np.zeros(2)], 2), 1.0, "fp",
        )


# ---------------------------------------------------------------------------
# 6. bsemat_export: writable out_dir preferred over read-only restart parent dir
# ---------------------------------------------------------------------------

def test_bsemat_export_downfold_scratch_dir_prefers_out_dir(tmp_path):
    """_downfold_stage routes via canonical resolve_scratch_dir preferring scratch_dir/out_dir over restart dir."""
    import os
    from common.collectives import resolve_scratch_dir

    ro_restart = tmp_path / "ro_parent_gw" / "tmp" / "interactions.h5"
    writable_out = tmp_path / "writable_bsemat_out"
    explicit_scratch = tmp_path / "nvme_scratch"
    restart_dir = os.path.dirname(os.path.abspath(str(ro_restart)))

    assert os.path.abspath(resolve_scratch_dir(
        str(explicit_scratch),
        str(writable_out),
        fallback=restart_dir,
    )) == str(explicit_scratch.resolve())

    assert os.path.abspath(resolve_scratch_dir(
        None,
        str(writable_out),
        fallback=restart_dir,
    )) == str(writable_out.resolve())

    # Fallback to restart parent dir only when both scratch_dir and out_dir are unavailable.
    assert os.path.abspath(resolve_scratch_dir(
        None,
        None,
        fallback=restart_dir,
    )) == str(ro_restart.parent.resolve())
    assert resolve_scratch_dir(None, None, fallback=None) is None

    # Confirm Rule 10c1 compliance: no duplicate _resolve_downfold_scratch_dir helper,
    # _downfold_stage calls resolve_scratch_dir(scratch_dir, out_dir, fallback=...),
    # and _write_output passes out_dir into _downfold_stage in source AST.
    src_text = (REPO_ROOT / "src" / "bse" / "bsemat_export.py").read_text(encoding="utf-8")
    tree = ast.parse(src_text, filename="src/bse/bsemat_export.py")
    defs = {
        n.name for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert "_resolve_downfold_scratch_dir" not in defs, (
        "bsemat_export.py must not define a duplicate scratch-dir resolver (Rule 10c1)"
    )
    downfold_fn = next(
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_downfold_stage"
    )
    rsd_calls = [
        n for n in ast.walk(downfold_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "resolve_scratch_dir"
    ]
    assert rsd_calls, "_downfold_stage must call canonical resolve_scratch_dir(...)"
    assert any(
        len(c.args) >= 2
        and isinstance(c.args[0], ast.Name) and c.args[0].id == "scratch_dir"
        and isinstance(c.args[1], ast.Name) and c.args[1].id == "out_dir"
        and any(kw.arg == "fallback" for kw in c.keywords)
        for c in rsd_calls
    ), "_downfold_stage must prefer scratch_dir, out_dir before restart fallback"

    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "_downfold_stage"
    ]
    assert calls, "expected _downfold_stage call in bsemat_export.py"
    assert any(
        any(kw.arg == "out_dir" for kw in call.keywords)
        for call in calls
    ), "_write_output must thread out_dir into _downfold_stage"


# ---------------------------------------------------------------------------
# 7. Side-driver config reads via rank0_read_payload (td / epsmat / downfold)
# ---------------------------------------------------------------------------

def test_side_driver_configs_read_via_rank0_read_payload(tmp_path, monkeypatch):
    """td_config, epsmat_config, and downfold_config route deck reads through rank0_read_payload at P > 1."""
    import common.collectives as collectives
    import file_io.commit_state as commit_state
    from gw import downfold_config, epsmat_config
    from tdagw import td_config

    td_file = tmp_path / "tdgw.toml"
    td_file.write_text(
        "[control]\n"
        'calc_type = "IP"\n'
        "[control.timesteps]\n"
        "t0 = 0.0\n"
        "tf = 10.0\n"
        "dt_measure = 1.0\n"
        "[control.files]\n"
        'outdir = "td_out"\n'
        'load_header_from = "hdr.h5"\n'
        "[system]\n"
        "ibndmin = 1\n"
        "ibndmax = 4\n"
        "ivbm = 2\n"
        'geometry = "slab"\n'
        "[measurements]\n"
        'types = ["Efield"]\n'
        "[lorrax]\n"
        'method = "rk4"\n'
        "dt = 0.5\n",
        encoding="utf-8",
    )

    eps_ini = tmp_path / "epsmat.in"
    eps_ini.write_text(
        "[epsmat]\n"
        "mode = export\n"
        "source_restart = parent_gw\n"
        "parent_input_file = gw.in\n"
        "output_dir = eps_out\n",
        encoding="utf-8",
    )
    eps_toml = tmp_path / "lorrax_eps.toml"
    eps_toml.write_text(
        "[system]\n"
        'wfn_file = "WFN.h5"\n'
        "[epsmat]\n"
        'mode = "export"\n'
        'output_dir = "eps_out"\n',
        encoding="utf-8",
    )

    df_ini = tmp_path / "downfold.in"
    df_ini.write_text(
        "[downfold]\n"
        "source_restart = parent_gw\n"
        "output_restart = child_df\n"
        "band_range = 0:4\n",
        encoding="utf-8",
    )
    df_toml = tmp_path / "lorrax_df.toml"
    df_toml.write_text(
        "[system]\n"
        'wfn_file = "WFN.h5"\n'
        "[downfold]\n"
        'band_range = "0:4"\n',
        encoding="utf-8",
    )

    stages_seen: list[str] = []
    in_rank0_cb = False
    orig_open = builtins.open

    def _guarded_open(file, *args, **kwargs):
        # At P > 1, NO deck file open may escape outside rank0_read_payload!
        if str(file) in {str(td_file), str(eps_ini), str(eps_toml), str(df_ini), str(df_toml)}:
            assert in_rank0_cb, f"un-broadcasted deck open of {file} outside rank0_read_payload!"
        return orig_open(file, *args, **kwargs)

    def _spy_rank0_read_payload(path, *, stage, read, mesh=None):
        nonlocal in_rank0_cb
        stages_seen.append(str(stage))
        in_rank0_cb = True
        try:
            return read()
        finally:
            in_rank0_cb = False

    monkeypatch.setattr(collectives, "process_count", lambda: 4)
    monkeypatch.setattr(commit_state, "rank0_read_payload", _spy_rank0_read_payload)
    monkeypatch.setattr(builtins, "open", _guarded_open)

    td_deck = td_config.read_td_deck(str(td_file))
    assert td_deck.values["lorrax.method"] == "rk4"
    assert "tdagw.read_td_deck" in stages_seen

    ep_i = epsmat_config.read_epsmat_input(str(eps_ini))
    assert ep_i["mode"] == "export" and ep_i["output_dir"] == "eps_out"
    ep_t = epsmat_config.read_epsmat_input(str(eps_toml))
    assert ep_t["mode"] == "export" and ep_t["output_dir"] == "eps_out"
    assert stages_seen.count("epsmat.read_epsmat_input") == 2

    df_i = downfold_config.read_downfold_input(str(df_ini))
    assert df_i["band_range"] == "0:4"
    df_t = downfold_config.read_downfold_input(str(df_toml))
    assert df_t["band_range"] == "0:4"
    assert stages_seen.count("downfold.read_downfold_input") == 2

    # Single-process (P == 1) works identically without invoking rank0_read_payload.
    monkeypatch.setattr(builtins, "open", orig_open)
    monkeypatch.setattr(collectives, "process_count", lambda: 1)
    stages_seen.clear()
    assert td_config.read_td_deck(str(td_file)).values["lorrax.method"] == "rk4"
    assert epsmat_config.read_epsmat_input(str(eps_ini))["output_dir"] == "eps_out"
    assert downfold_config.read_downfold_input(str(df_ini))["band_range"] == "0:4"
    assert stages_seen == []
