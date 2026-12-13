"""Wave 27B-1 P4 unit tests: lazy import-time jit, node-local cuFFTDx staging,
coalesced persist_w0_and_head HDF5 handle reuse, and suppressed spurious eigh warning."""
from __future__ import annotations

import os
import subprocess
import sys
import types
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = jax.devices()
    assert len(devs) >= int(np.prod(shape)), f"Need >= {int(np.prod(shape))} devices, got {len(devs)}"
    return Mesh(np.asarray(devs[: int(np.prod(shape))]).reshape(shape), ("x", "y"))


# ---------------------------------------------------------------------------
# P4-A: Zero XLA compilations on module import + lazy gamma_matrices parity
# ---------------------------------------------------------------------------


def test_w27b_p4a_zero_xla_compiles_on_module_import():
    """Importing core LORRAX modules must trigger ZERO XLA compilations (fixes cold-cache deadlock)."""
    repo = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([
        str(repo / "src"),
        *(str(p / "src") for p in sorted((repo / "services").iterdir()) if (p / "src").is_dir()),
    ])
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    env["JAX_ENABLE_X64"] = "1"
    env["JAX_LOG_COMPILES"] = "1"
    code = (
        "import logging, sys, jax; "
        "jax.config.update('jax_enable_x64', True); "
        "logging.basicConfig(level=logging.WARNING, stream=sys.stderr); "
        "mods = ['common.gamma_matrices', 'common.bispinor_init', 'isdf.core', "
        "'gw.w_isdf', 'gw.mpa.sigma', 'gw.gw_output', 'gw.gw_jax', 'bse.bse_jax', 'gw.downfold_cli']; "
        "[__import__(m) for m in mods]; "
        "print('IMPORT_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env, capture_output=True, text=True, check=True,
    )
    assert "IMPORT_OK" in proc.stdout
    compile_lines = [
        ln for ln in (proc.stderr + "\n" + proc.stdout).splitlines()
        if "Compiling jit(" in ln or "Finished XLA compilation" in ln
    ]
    assert compile_lines == [], "Unexpected import-time XLA compiles:\n" + "\n".join(compile_lines)


def test_w27b_p4a_gamma_matrices_lazy_access_and_jit_trace_clean():
    """Lazy gamma_matrices attributes work eagerly and inside jax.jit without leaking tracers."""
    from common import gamma_matrices as gm
    from common.bispinor_init import apply_dirac_velocity_to_ket, sigma_dot_cartesian

    # Inside jit FIRST (before eager cache warm) to verify zero tracer leak!
    gm._DEVICE_CACHE.clear()

    @jax.jit
    def _inside_jit(psi2, vec, psi4):
        s = sigma_dot_cartesian(psi2, vec)
        v = apply_dirac_velocity_to_ket(psi4)
        p, ph = gm.gamma_perm_phase(2)
        g = gm.gamma_apply(psi4, p, ph, axis=-2)
        return s, v, g

    psi2 = jnp.ones((1, 2, 2, 3), dtype=jnp.complex128)
    vec = jnp.ones((1, 3, 3), dtype=jnp.float64)
    psi4 = jnp.ones((1, 2, 4, 3), dtype=jnp.complex128)
    s, v, g = _inside_jit(psi2, vec, psi4)
    assert s.shape == (1, 2, 2, 3) and v.shape == (3, 1, 2, 4, 3) and g.shape == (1, 2, 4, 3)
    # No tracer cached in _DEVICE_CACHE
    assert all(not isinstance(val, jax.core.Tracer) for val in gm._DEVICE_CACHE.values())

    # Eager access returns exact complex128/int32 arrays
    assert gm.paulis.shape == (3, 2, 2) and gm.paulis.dtype == jnp.complex128
    assert gm.gamma0.shape == (4, 4) and np.allclose(np.asarray(gm.gamma0), np.eye(4))
    assert len(gm.gammas) == 4
    assert gm.gammas_perm.shape == (4, 4) and gm.gammas_perm.dtype == jnp.int32
    assert gm.gammas_phase.shape == (4, 4) and gm.gammas_phase.dtype == jnp.complex128


# ---------------------------------------------------------------------------
# P4-B: Node-local rank-0 staging of cuFFTDx NVRTC headers
# ---------------------------------------------------------------------------


def test_w27b_p4b_node_local_rank0_nvrtc_header_staging(monkeypatch, tmp_path):
    """Only local_rank==0 triggers stage_nvrtc_headers(); zero redundant global barrier."""
    import runtime

    stage_dir = tmp_path / "nvrtc_stage"
    stage_dir.mkdir()
    (stage_dir / ".complete_cufftdx").write_text("")

    calls: list[str] = []
    barriers: list[str] = []
    mesh = types.SimpleNamespace(size=4)

    monkeypatch.setattr("ffi.fft.kconv_backend", lambda _m: "mathdx")
    monkeypatch.setattr(
        "ffi.fft.stage_nvrtc_headers",
        lambda: (calls.append("stage") or str(stage_dir)),
    )
    monkeypatch.setattr("common.collectives.barrier", lambda tag: barriers.append(tag))
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    fake_main = types.SimpleNamespace(__spec__=types.SimpleNamespace(name="gw.gw_jax"))
    monkeypatch.setitem(sys.modules, "__main__", fake_main)

    # Local rank 0 stages with zero global barrier (require_kconv syncs globally)
    monkeypatch.setenv("SLURM_LOCALID", "0")
    out0 = runtime._stage_nvrtc_headers_node_local(mesh, timeout_s=1.0)
    assert out0 == str(stage_dir)
    assert calls == ["stage"]
    assert barriers == []

    # Local rank 2 skips stage_nvrtc_headers() completely and emits zero barriers
    calls.clear()
    barriers.clear()
    monkeypatch.setenv("SLURM_LOCALID", "2")
    out2 = runtime._stage_nvrtc_headers_node_local(mesh, timeout_s=1.0)
    assert out2 == ""
    assert calls == []
    assert barriers == []

    # Wrapper script (__spec__ is None) ALSO stages on local rank 0
    calls.clear()
    barriers.clear()
    monkeypatch.setenv("SLURM_LOCALID", "0")
    monkeypatch.setitem(sys.modules, "__main__", types.SimpleNamespace(__spec__=None))
    assert runtime._stage_nvrtc_headers_node_local(mesh, timeout_s=1.0) == str(stage_dir)
    assert calls == ["stage"]

    # Non-mathdx CLI (centroid.kmeans_cli) is skipped completely
    calls.clear()
    barriers.clear()
    monkeypatch.setitem(
        sys.modules, "__main__",
        types.SimpleNamespace(__spec__=types.SimpleNamespace(name="centroid.kmeans_cli")),
    )
    assert runtime._stage_nvrtc_headers_node_local(mesh, timeout_s=1.0) == ""
    assert calls == [] and barriers == []


# ---------------------------------------------------------------------------
# P4-C1: Coalesced single SlabIO + single rank-0 commit in persist_w0_and_head
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("w0_already_written", [False, True])
def test_w27b_p4c_persist_w0_and_head_coalesces_slabio_and_write_head_p4(
    monkeypatch, tmp_path, w0_already_written,
):
    """persist_w0_and_head coalesces W0_qmunu, W0_lr, qirr, head scalars, and wings into
    ONE SlabIO open and ONE rank-0 metadata commit (zero separate reopen in write_head)."""
    from file_io import commit_state
    from file_io.slab_io import SlabIO
    from gw import gw_output, restart_q_storage
    from gw.gw_config import ScreeningDiagrams
    from symmetry_maps import QIRR_TABLE_SUFFIX, read_tables
    from tests.unit.test_unit_w24_host_staged_screening import (
        _build_symmetric_crystal_pair,
        _make_gn_ppm_config,
    )

    mesh = _mesh4((2, 2))
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=27103)["ibz"]
    meta, sym, V_q, cidx = fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    cfg.do_screened = True

    restart_h5 = tmp_path / f"isdf_w27b_coalesced_{int(w0_already_written)}.h5"
    with h5py.File(restart_h5, "w"):
        pass

    n_q = int(V_q.values.shape[0])
    n_mu_log = int(meta.n_rmu)
    n_can = int(meta.mu_basis.n_canonical)
    W0_op = V_q  # valid IBZ QirrOperator with matching symmetry tables

    if w0_already_written:
        with gw_output.DirectW0SlabWriter(
            str(restart_h5),
            src_shape=tuple(int(s) for s in W0_op.values.shape),
            dtype=np.complex128,
            n_rmu_logical=n_mu_log,
            mesh=mesh,
            mu_basis=meta.mu_basis,
        ) as writer:
            for q in range(n_q):
                writer.submit(None, q, W0_op.values[q:q + 1], delete=False)
            writer.flush(force=True)

    # Track SlabIO opens AND open_h5_settled("a") opens during persist_w0_and_head!
    slabio_opens: list[str] = []
    h5_append_opens: list[str] = []
    orig_slabio_init = SlabIO.__init__
    orig_open_settled = commit_state.open_h5_settled

    def _spy_slabio_init(self, path, *, mode, mesh=None):
        slabio_opens.append(f"{mode}:{Path(path).name}")
        return orig_slabio_init(self, path, mode=mode, mesh=mesh)

    def _spy_open_settled(path, mode="r", *a, **kw):
        if mode == "a":
            h5_append_opens.append(f"{mode}:{Path(path).name}")
        return orig_open_settled(path, mode, *a, **kw)

    monkeypatch.setattr(SlabIO, "__init__", _spy_slabio_init)
    monkeypatch.setattr(commit_state, "open_h5_settled", _spy_open_settled)

    # Synthetic W0_lr payload matching write_lr_channels_to_h5 contract
    n_l = 2
    ft_host = np.ones((n_q, n_l, n_can), dtype=np.complex128) * (0.25 - 0.1j)
    ft_dev = jax.device_put(ft_host, NamedSharding(mesh, P(None, None, ("x", "y"))))
    lr_payload = dict(
        Ft=ft_dev,
        P=np.eye(n_l, dtype=np.complex128)[None].repeat(n_q, axis=0),
        gvec=np.zeros((n_q, n_l, 3), dtype=np.int32),
        v=np.ones((n_q, n_l), dtype=np.float64),
        q_frac=np.asarray(W0_op.q_irr_frac, dtype=np.float64),
        n_z=4,
        sys_dim=2,
        head_kernel="point",
        n_rmu_logical=n_mu_log,
        mesh=mesh,
    )
    wings = dict(
        S_direct=np.eye(3, dtype=np.complex128) * 0.5,
        L=np.ones((3, n_can), dtype=np.complex128) * 0.1,
        R=np.ones((n_can, 3), dtype=np.complex128) * 0.2,
    )

    class _FakeHeadResolver:
        def at(self, omega):
            return types.SimpleNamespace(
                omega=complex(omega),
                vc0=complex(1.5, 0.0),
                wcoul0=complex(0.45 if abs(omega) == 0 else 0.85, 0.0),
                S_cart=np.eye(3, dtype=np.complex128) * 0.75,
                source="w27b_unit",
                response_kind=None,
            )

    with restart_q_storage.capture_scope():
        restart_q_storage.deposit_pre_unfold(
            "W0_qmunu", W0_op.values, n_rmu_logical=n_mu_log,
            q_irr_frac=W0_op.q_irr_frac, irr_idx_q=W0_op.irr_idx, sym_idx_q=W0_op.sym_idx,
            sym_perm=W0_op.sym_perm, L_table=W0_op.L_table,
            n_sym_spatial=W0_op.n_sym_spatial, mu_basis=meta.mu_basis,
        )
        restart_q_storage.deposit_lr_channels(lr_payload)
        gw_output.persist_w0_and_head(
            W0_op,
            tensors_filename=str(restart_h5),
            head_resolver=_FakeHeadResolver(),
            config=cfg,
            meta=meta,
            mesh_xy=mesh,
            sym=sym,
            centroid_indices=cidx,
            head_wings=wings,
            w0_already_written=w0_already_written,
            print_fn=lambda *a, **k: None,
        )

    # Wave 28C: when W0 is already written and W0_lr is small (<= 256 MiB), W0_lr +
    # head + wings + qirr commit in ONE rank-0 open with ZERO collective SlabIO opens;
    # otherwise ONE coalesced SlabIO open handles W0 + W0_lr + head.
    expected_slabio = 0 if w0_already_written else 1
    assert len(slabio_opens) == expected_slabio, (
        f"Expected {expected_slabio} SlabIO open(s) (w0_already_written={w0_already_written}), "
        f"got {slabio_opens}"
    )
    assert len(h5_append_opens) <= (1 if w0_already_written else 2), (
        f"Expected no redundant write_head reopen, got {h5_append_opens}"
    )

    with h5py.File(restart_h5, "r") as hf:
        assert int(hf[commit_state.COMMIT_STATE][0]) == 1
        assert "W0_qmunu" in hf and bool(hf["W0_qmunu"].attrs["W0_ready"]) is True
        assert str(hf["W0_qmunu"].attrs["q_storage"]) == "ibz"
        assert ("W0_qmunu" + QIRR_TABLE_SUFFIX) in hf
        tbl = read_tables(hf, "W0_qmunu")
        assert tbl.q_irr_frac.shape[0] == n_q
        assert "W0_lr/Ft" in hf and "W0_lr/P" in hf
        assert hf["W0_lr"].attrs["head_kernel"] == "point"
        assert np.isclose(complex(hf["vhead"][()]), 1.5)
        assert np.allclose(np.asarray(hf["whead"]), [0.45, 0.85])
        assert np.allclose(np.asarray(hf["S_cart_head"]), np.eye(3) * 0.75)
        assert np.allclose(np.asarray(hf["S_cart_head_direct"]), np.eye(3) * 0.5)
        assert hf["head_wing_L"].shape == (3, n_mu_log)
        assert hf["head_wing_R"].shape == (n_mu_log, 3)
        for m in ("W0_qmunu", "whead", "W0_lr"):
            assert str(hf[m].attrs["screening_diagrams"]) == ScreeningDiagrams.W_RPA.value


# ---------------------------------------------------------------------------
# P4-C2: Suppress spurious distrib_la eigh stack over-budget warning on 1-q eigh
# ---------------------------------------------------------------------------


def test_w27b_p4c_isdf_core_suppresses_spurious_eigh_stack_warning():
    """When single-matrix local eigh exceeds budget_bytes (Run B 45,120 mu @ 7.52 GB room),
    _charge_factor_is_dist_face returns True WITHOUT calling eig.stack_route((5,45120,45120)),
    eliminating the spurious 'distrib_la eigh stack ... needs 16.58 GB/rank' warning."""
    from distrib_la import ROUTE_BATCH_RESHARD
    from isdf.core import _charge_factor_is_dist_face

    mesh_16 = types.SimpleNamespace(size=16, shape={"x": 4, "y": 4})
    stack_route_calls: list[tuple] = []

    class _FakePlan:
        def __init__(self, budget_bytes):
            self.is_native = False
            self.backend = "cusolvermp"
            self.batched_route = "scan"
            self.requested_batched_route = "auto"
            self.budget_bytes = budget_bytes
            self.capacity_refusal = None
            self.mesh = mesh_16

        def stack_route(self, shape, dtype, traced=False):
            stack_route_calls.append((shape, dtype, traced))
            return types.SimpleNamespace(route=ROUTE_BATCH_RESHARD)

    # Run B operating point: (5, 45120, 45120) complex128, room=7.52 GB -> single whole matrix > 32 GB
    # MUST return True immediately without touching stack_route() (zero spurious warning!)
    eig_big = _FakePlan(budget_bytes=int(7.52e9))
    assert _charge_factor_is_dist_face(eig_big, (5, 45120, 45120), np.complex128, whole_plan=False) is True
    assert stack_route_calls == [], (
        f"stack_route must NOT be called when single-matrix local eigh exceeds room, got {stack_route_calls}"
    )

    # Small matrix (5, 64, 64) complex128 in 7.52 GB room -> single matrix fits -> delegates to stack_route()
    eig_small = _FakePlan(budget_bytes=int(7.52e9))
    assert _charge_factor_is_dist_face(eig_small, (5, 64, 64), np.complex128, whole_plan=False) is False
    assert len(stack_route_calls) == 1
