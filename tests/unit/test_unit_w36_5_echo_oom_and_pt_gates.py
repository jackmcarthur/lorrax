"""Wave 36.5 unit tests: Echo Closer EC3 OOM, parallel-transport, bispinor-lift & zero-room gates.

Pure-CPU unit coverage for every surgical fix in EC3:
1. ``file_io.parallel_transport`` (E3-P0-1 & E3-P1-5):
   - ``bispinor`` & ``bispinor_lift`` threaded cleanly through
     ``complete_parallel_transport`` -> ``write_parallel_transport_artifact`` ->
     ``_write_link_stage`` / ``_write_connection_stage`` /
     ``_compute_minimal_edge_sewing_tables``, passed to all 5 ``wfn.load`` calls.
   - ``_write_connection_stage`` no longer hardcodes ``bispinor=False``.
   - ``int(np.asarray(sym.sym_matrices).shape[0])`` replaces ``int(wfn.ntran)``
     so ``SymMaps.trivial_view()`` never crashes.
2. ``file_io.restart_bundle`` (E1-P1-3):
   - ``unfold_parent_faces`` forwards ``mesh=mesh_xy`` to ``WfnLoader`` and closes cleanly.
   - ``apply_eqp_corrections`` accepts optional ``mesh=None``, forwards it to
     ``WfnLoader``, and uses a ``with`` context manager so HDF5 FDs close cleanly.
3. ``gw.isdf_fitting.stream_parent_psi_and_zstores`` (E3-P1-4):
   - Computes ``eff_bispinor`` and ``eff_lift`` once and passes both to all 4
     ``load_parent_psi_G`` calls (including ``bispinor=False, ns_load=4``).
4. ``gw.cd.sigma.CdCheckpoint.write`` (E1-P0-9):
   - Refuses multi-device sharded accumulator gathers exceeding 256 MiB with
     ``GATE cd_checkpoint_replicated_oom`` before ``gather_to_host``.
5. ``gw.sc_iteration._guard_replicated_band_gather`` (E1-P0-10):
   - Refuses large unsharded host gathers with ``GATE sc_replicated_u_fallback_oom``
     across ``_classify_sc_partition``, ``_sc_identity_for_call``, and
     ``final_qp_eigenstates``.
6. ``bandstructure.fh_interp.resolve_qp_hamiltonian_state`` (E1-P1-11):
   - Non-square multi-device fallback checks header ``U_shape`` bytes and raises
     ``GATE htransform_qp_u_replicated_fallback_oom`` when ``> 256 MiB``, warns
     when smaller, and tolerates mocks without ``read_qp_rotations_header``.
7. ``symmetry_maps.orbit_syms.filter_lattice_invariant_group`` (E1-P1-7):
   - Re-raises any ``RuntimeError`` carrying ``"GATE "`` and emits a
     ``RuntimeWarning`` before falling back to trivial P1.
8. Zero-room hygiene (E3-F4-1/3):
   - ``stage_inventory._quiet`` saves/restores ``memory._ROOM_CAP_ZERO_WARNED``
     and suppresses ``memory._LOG`` to ``logging.ERROR``.
   - ``qsgw_density``, ``mtxel_sweep._tile_cap_bytes``, and ``qsgw_head`` handle
     ``agreed_room <= 0`` cleanly without calling ``room_cap_bytes(..., floor=1)``.
"""
from __future__ import annotations

import ast
import inspect
import logging
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


class _SentinelStop(Exception):
    """Control-flow sentinel to short-circuit heavy downstream stages in unit tests."""


# ---------------------------------------------------------------------------
# 1. file_io.parallel_transport: bispinor_lift threading & sym.sym_matrices
# ---------------------------------------------------------------------------

def test_pt_bispinor_lift_threaded_and_no_wfn_ntran(cpu_mesh_1x1, monkeypatch):
    """All PT stages thread (bispinor, bispinor_lift) cleanly and never read wfn.ntran."""
    from common.four_current_model import resolve_four_current_representation
    from file_io import parallel_transport as pt

    expected_current_lift = resolve_four_current_representation(True, None).current_lift
    assert pt._resolve_pt_bispinor_lift(False, None) is None
    assert pt._resolve_pt_bispinor_lift(False, "ignored") is None
    assert pt._resolve_pt_bispinor_lift(True, None) == expected_current_lift
    assert pt._resolve_pt_bispinor_lift(True, "custom_lift") == "custom_lift"

    for fn in (
        pt.complete_parallel_transport,
        pt.write_parallel_transport_artifact,
        pt._write_link_stage,
        pt._write_connection_stage,
        pt._compute_minimal_edge_sewing_tables,
    ):
        sig = inspect.signature(fn)
        assert "bispinor" in sig.parameters and sig.parameters["bispinor"].default is False
        assert "bispinor_lift" in sig.parameters and sig.parameters["bispinor_lift"].default is None

    # AST check: zero wfn.ntran reads and every wfn.load passes bispinor_lift=eff_lift.
    src = inspect.getsource(pt)
    assert "wfn.ntran" not in src
    tree = ast.parse(src)
    wfn_load_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "load"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "wfn"
    ]
    assert len(wfn_load_calls) == 5
    for call in wfn_load_calls:
        kw_map = {kw.arg: kw.value for kw in call.keywords}
        assert "bispinor_lift" in kw_map, f"wfn.load at line {call.lineno} missing bispinor_lift"
        assert isinstance(kw_map["bispinor_lift"], ast.Name) and kw_map["bispinor_lift"].id == "eff_lift"

    # Behavioral check: _write_connection_stage forwards bispinor & bispinor_lift (never hardcoded False).
    seen_sewing: list[tuple[bool, str | None]] = []

    def _spy_sewing(**kwargs):
        seen_sewing.append((kwargs["bispinor"], kwargs["bispinor_lift"]))
        raise _SentinelStop

    monkeypatch.setattr(pt, "_compute_minimal_edge_sewing_tables", _spy_sewing)

    wfn_stub = SimpleNamespace(kgrid=np.array([3, 3, 3], dtype=np.int32))
    sym_stub = SimpleNamespace(
        nk_tot=2,
        unfolded_kpts=np.array(
            [[0.0, 0.0, 0.0], [1.0 / 3.0, 0.0, 0.0]], dtype=np.float64
        ),
    )
    table = {
        "n_orbits": 1,
        "orbit_rep_start_full": np.array([0], dtype=np.int32),
        "orbit_rep_end_full": np.array([1], dtype=np.int32),
        "orbit_rep_step": np.array([[1, 0, 0]], dtype=np.int32),
    }
    dummy_links = jax.device_put(
        jnp.zeros((1, 1, 2, 2), dtype=jnp.complex128),
        NamedSharding(cpu_mesh_1x1, P(None, None, "x", "y")),
    )
    for req_lift, want_lift in ((None, expected_current_lift), ("explicit_lift", "explicit_lift")):
        with pytest.raises(_SentinelStop):
            pt._write_connection_stage(
                "unused.h5",
                wfn=wfn_stub,
                sym=sym_stub,
                mesh=cpu_mesh_1x1,
                nbands=2,
                bispinor=True,
                bispinor_lift=req_lift,
                full_plus=np.zeros((1, 1), dtype=np.int32),
                source_full=np.array([0], dtype=np.int32),
                source_steps=np.array([[1, 0, 0]], dtype=np.int32),
                preloaded_source_links=dummy_links,
                io=SimpleNamespace(),
                edge_table=table,
                edge_sewing=None,
            )
        assert seen_sewing[-1] == (True, want_lift)


def test_pt_trivial_view_uses_sym_matrices_and_sewing_passes_bispinor_lift(cpu_mesh_1x1, monkeypatch):
    """Trivial symmetry views with sym.sym_matrices.shape[0] != wfn.ntran never crash."""
    from common.four_current_model import resolve_four_current_representation
    from file_io import parallel_transport as pt
    import symmetry_maps

    eye = np.eye(3, dtype=np.int32)
    # 1. _minimal_edge_orbit_table passes n_sym_spatial from sym.sym_matrices (1), not wfn.ntran (8).
    captured: dict = {}

    def _spy_orbit_table(**kwargs):
        captured.update(kwargs)
        return {"n_orbits": 0}

    monkeypatch.setattr(symmetry_maps, "directed_edge_orbit_table", _spy_orbit_table)
    sym_triv = SimpleNamespace(
        sym_matrices=eye[None],
        sym_mats_k=np.stack([eye, -eye], axis=0),
        translations=np.zeros((1, 3), dtype=np.float64),
        unfolded_kpts=np.zeros((1, 3), dtype=np.float64),
        kirr_fullids=np.array([0], dtype=np.int32),
        active_symmetry_rows=np.array([0], dtype=np.int32),
        irr_idx_k=np.array([0], dtype=np.int32),
        sym_idx_k=np.array([0], dtype=np.int32),
        nk_tot=1,
        spinor_action=lambda idx, nspinor: np.broadcast_to(
            np.eye(nspinor, dtype=np.complex128), (len(idx), nspinor, nspinor)
        ).copy() if int(np.max(idx)) < 2 else (_ for _ in ()).throw(IndexError("wfn.ntran used")),
        get_umklapp_vector=lambda wfn, k, sk, p, S: np.zeros(3, dtype=np.int64),
    )
    wfn_stub = SimpleNamespace(
        ntran=8,
        kgrid=np.array([3, 3, 3], dtype=np.int32),
        shift=np.zeros(3, dtype=np.float64),
        nspinor=1,
        ngkmax=2,
        energies=np.array([[0.0, 1.0]], dtype=np.float64),
    )
    pt._minimal_edge_orbit_table(sym_triv, wfn_stub, np.array([[1, 0, 0]], dtype=np.int32))
    assert captured["n_sym_spatial"] == 1

    # 2. _compute_minimal_edge_sewing_tables uses sym.sym_matrices.shape[0] == 1, not wfn.ntran == 8.
    tbl_triv = {
        "target_steps": np.array([[1, 0, 0]], dtype=np.int32),
        "orbit_idx": np.array([[0]], dtype=np.int32),
        "sym_idx": np.array([[0]], dtype=np.int32),
        "reverse": np.array([[False]], dtype=bool),
        "stored_start_full": np.array([[0]], dtype=np.int32),
        "stored_end_full": np.array([[0]], dtype=np.int32),
        "target_start_full": np.array([[0]], dtype=np.int32),
        "target_end_full": np.array([[0]], dtype=np.int32),
    }
    sew = pt._compute_minimal_edge_sewing_tables(
        wfn=wfn_stub,
        sym=sym_triv,
        mesh=cpu_mesh_1x1,
        table=tbl_triv,
        orb_wraps=np.zeros((1, 3), dtype=np.int32),
        nb=2,
        bispinor=False,
    )
    assert sew is not None and int(sew["sew_count"]) == 0

    # 3. Stabilizer path in _compute_minimal_edge_sewing_tables passes bispinor_lift to wfn.load.
    load_kwargs: list[dict] = []

    def _spy_load(**kwargs):
        load_kwargs.append(kwargs)
        raise _SentinelStop

    sym_stab = SimpleNamespace(
        sym_matrices=np.stack([eye, -eye], axis=0),
        sym_mats_k=np.stack([eye, -eye, -eye, eye], axis=0),
        translations=np.zeros((2, 3), dtype=np.float64),
        unfolded_kpts=np.zeros((1, 3), dtype=np.float64),
        irr_idx_k=np.array([0], dtype=np.int32),
        sym_idx_k=np.array([0], dtype=np.int32),
        nk_tot=1,
        spinor_action=lambda idx, nspinor: np.broadcast_to(
            np.eye(nspinor, dtype=np.complex128), (len(idx), nspinor, nspinor)
        ).copy(),
        get_umklapp_vector=lambda wfn, k, sk, p, S: np.zeros(3, dtype=np.int64),
    )
    wfn_stab = SimpleNamespace(
        ntran=2,
        nspinor=2,
        ngkmax=2,
        energies=np.array([[0.0, 1.0]], dtype=np.float64),
        gvecs=lambda *, k: np.zeros((1, 2, 3), dtype=np.int32),
        ngk_valid=lambda *, k: np.array([1], dtype=np.int32),
        load=_spy_load,
    )
    tbl_stab = dict(tbl_triv, sym_idx=np.array([[1]], dtype=np.int32))
    expected_lift = resolve_four_current_representation(True, None).current_lift
    with pytest.raises(_SentinelStop):
        pt._compute_minimal_edge_sewing_tables(
            wfn=wfn_stab,
            sym=sym_stab,
            mesh=cpu_mesh_1x1,
            table=tbl_stab,
            orb_wraps=np.zeros((1, 3), dtype=np.int32),
            nb=2,
            bispinor=True,
        )
    assert load_kwargs[-1]["bispinor"] is True
    assert load_kwargs[-1]["bispinor_lift"] == expected_lift


# ---------------------------------------------------------------------------
# 2. file_io.restart_bundle: mesh forwarding & HDF5 close hygiene
# ---------------------------------------------------------------------------

def test_restart_bundle_unfold_and_apply_eqp_forward_mesh_and_close(cpu_mesh_2x2, monkeypatch):
    """unfold_parent_faces and apply_eqp_corrections forward mesh to WfnLoader and close FDs."""
    import bse.bse_window as bse_window
    import file_io.qp_wfn as qp_wfn
    from file_io import restart_bundle
    from gw import gw_config
    import wfn_loader

    # (a) unfold_parent_faces passes mesh=mesh_xy and closes wfn even on error.
    events_unfold: dict = {"mesh": None, "closed": False}

    class _FakeUnfoldWfn:
        def __init__(self, path, *, mesh=None):
            events_unfold["path"] = path
            events_unfold["mesh"] = mesh

        def close(self):
            events_unfold["closed"] = True

    fake_cfg = SimpleNamespace(
        paths=SimpleNamespace(wfn_file="WFN.h5", centroids_file="c.h5", centroids_file_current="c.h5"),
        with_band_request=lambda wfn, fn: fake_cfg,
    )
    monkeypatch.setattr(gw_config.LorraxConfig, "from_input_file", classmethod(lambda cls, p: fake_cfg))
    monkeypatch.setattr(wfn_loader, "WfnLoader", _FakeUnfoldWfn)
    monkeypatch.setattr(
        qp_wfn, "authenticate_restart_qp_state_source_for_wfn",
        lambda **kw: (_ for _ in ()).throw(_SentinelStop),
    )

    with pytest.raises(_SentinelStop):
        restart_bundle.unfold_parent_faces(
            (np.zeros((1, 2, 1, 2), dtype=np.complex128),),
            "restart.h5",
            "deck.in",
            cpu_mesh_2x2,
            header={"parent_k_rows": np.array([0]), "centroid_hashes": {"charge": "abc"}},
        )
    assert events_unfold["mesh"] is cpu_mesh_2x2
    assert events_unfold["closed"] is True

    # (b) apply_eqp_corrections accepts mesh=..., uses `with WfnLoader(...) as wfn:`, closes on success & error.
    eqp_records: list[dict] = []

    class _FakeEqpWfn:
        def __init__(self, path, *, mesh=None):
            self.rec = {"path": path, "mesh": mesh, "entered": False, "exited": False}
            eqp_records.append(self.rec)

        def __enter__(self):
            self.rec["entered"] = True
            return self

        def __exit__(self, *exc):
            self.rec["exited"] = True

        def symmetry(self):
            return SimpleNamespace(nk_tot=2)

    monkeypatch.setattr(bse_window, "_parse_wfn_path", lambda p: "WFN.h5")
    monkeypatch.setattr(qp_wfn, "refuse_conflicting_qp_state_sources", lambda **kw: None)
    monkeypatch.setattr(wfn_loader, "WfnLoader", _FakeEqpWfn)
    monkeypatch.setattr(
        restart_bundle, "_eqp_on_full_bz",
        lambda sym, eqp_file, enk_ev, wfn_fingerprint=None, band_base=0, return_band_offset=False: (
            (enk_ev + 1.0, band_base) if return_band_offset else enk_ev + 1.0
        ),
    )

    enk = np.zeros((2, 3), dtype=np.float64)
    out = restart_bundle.apply_eqp_corrections(enk, "eqp1.dat", "deck.in", mesh=cpu_mesh_2x2)
    assert np.allclose(out, 1.0 / 13.6056980659)
    assert eqp_records[-1] == {"path": "WFN.h5", "mesh": cpu_mesh_2x2, "entered": True, "exited": True}

    # Error path (nk mismatch): context manager still exits cleanly.
    with pytest.raises(ValueError, match="k-grid"):
        restart_bundle.apply_eqp_corrections(
            np.zeros((4, 3), dtype=np.float64), "eqp1.dat", "deck.in", mesh=cpu_mesh_2x2
        )
    assert eqp_records[-1]["mesh"] is cpu_mesh_2x2
    assert eqp_records[-1]["entered"] is True
    assert eqp_records[-1]["exited"] is True


# ---------------------------------------------------------------------------
# 3. gw.isdf_fitting.stream_parent_psi_and_zstores: eff_bispinor & eff_lift
# ---------------------------------------------------------------------------

def test_stream_parent_psi_and_zstores_passes_resolved_bispinor_lift(cpu_mesh_1x1, monkeypatch, tmp_path):
    """All 4 load_parent_psi_G calls in stream_parent_psi_and_zstores get resolved (eff_bispinor, eff_lift)."""
    from common.four_current_model import resolve_four_current_representation
    import common.psi_G_store as psi_g_store
    from gw import isdf_fitting

    src = inspect.getsource(isdf_fitting.stream_parent_psi_and_zstores)
    tree = ast.parse(src)
    load_calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "load_parent_psi_G"
    ]
    assert len(load_calls) == 4
    for call in load_calls:
        kw = {k.arg: k.value for k in call.keywords}
        assert isinstance(kw["bispinor"], ast.Name) and kw["bispinor"].id == "eff_bispinor"
        assert isinstance(kw["bispinor_lift"], ast.Name) and kw["bispinor_lift"].id == "eff_lift"

    expected_charge_lift = resolve_four_current_representation(True, None).charge_lift
    seen_calls: list[tuple[bool, str | None]] = []

    class _DummyRunner:
        def __init__(self, **_kw):
            self.resolved_plan = SimpleNamespace(placement="device", store_bytes=0)
            self.stores = {}

        def bind_live_faces(self, **_kw):
            pass

        def run_pass(self, **_kw):
            pass

        def take_stores(self):
            return {}

        def close(self):
            pass

    monkeypatch.setattr(isdf_fitting, "_Tier3ChannelRunner", _DummyRunner)

    wfn = SimpleNamespace(
        nkpts=1,
        ngkmax=2,
        nspinor=2,
        box_index=lambda *, k: np.array([[0, 1]], dtype=np.int32),
        release_read_staging=lambda: None,
    )
    meta = SimpleNamespace(
        fft_grid=(4, 4, 4),
        kgrid=(1, 1, 1),
        nk_tot=1,
        nspinor=2,
        n_rmu=2,
        n_rmu_padded=2,
        b_id_4_user=4,
    )
    meta_extra = SimpleNamespace(
        fft_grid=(4, 4, 4),
        kgrid=(1, 1, 1),
        nk_tot=1,
        nspinor=4,
        n_rmu=2,
        n_rmu_padded=2,
        b_id_4_user=4,
    )
    extra_grp = {
        "meta": meta_extra,
        "centroid_indices": np.zeros((2, 3), dtype=np.int32),
        "plan": SimpleNamespace(source="host_passes", band_chunk=2, n_r_passes=2, b_host_staged=False),
        "k_unfold_plan": None,
        "vertices": (1,),
        "vertex_terms": (),
        "q_irr_full_idx": np.array([0], dtype=np.int32),
        "q_frac": np.zeros((1, 3), dtype=np.float64),
        "sphere_idx": np.zeros((1, 2), dtype=np.int32),
        "ngk_per_q": np.array([2], dtype=np.int32),
        "gvec_components": np.zeros((1, 2, 3), dtype=np.int32),
        "scratch_dir": str(tmp_path),
        "ns_out": 4,
    }
    plan = SimpleNamespace(source="host_passes", band_chunk=2, n_r_passes=2, b_host_staged=False)

    # Symmetric M=2 exercises sites 1 (initial), 2 (pa), 3 (pb) with bispinor=False, ns_load=4!
    def _fake_load_sym(**kwargs):
        seen_calls.append((kwargs["bispinor"], kwargs["bispinor_lift"]))
        return SimpleNamespace(
            faces=None,
            extra_faces=(),
            local_host_tiles=lambda m: {(0, 0): np.zeros((1, 2, 4, 2), dtype=np.complex128)},
            release=lambda: None,
        )

    monkeypatch.setattr(psi_g_store, "load_parent_psi_G", _fake_load_sym)
    isdf_fitting.stream_parent_psi_and_zstores(
        wfn=wfn,
        meta=meta,
        centroid_indices=np.zeros((2, 3), dtype=np.int32),
        mesh_xy=cpu_mesh_1x1,
        plan=plan,
        k_unfold_plan=None,
        band_range_read=(0, 4),
        band_range_left=(0, 4),
        band_range_right=(0, 4),
        vertices=(0,),
        vertex_terms=(),
        q_irr_full_idx=np.array([0], dtype=np.int32),
        q_neg_idx=np.array([0], dtype=np.int32),
        q_frac=np.zeros((1, 3), dtype=np.float64),
        sphere_idx=np.zeros((1, 2), dtype=np.int32),
        ngk_per_q=np.array([2], dtype=np.int32),
        gvec_components=np.zeros((1, 2, 3), dtype=np.int32),
        scratch_dir=str(tmp_path),
        bispinor=False,
        bispinor_lift=None,
        extra_channel_groups=[extra_grp],
    )
    assert len(seen_calls) == 3
    assert all(pair == (True, expected_charge_lift) for pair in seen_calls)

    # Asymmetric exercises site 4 with explicit bispinor_lift preserved.
    asym_calls: list[tuple[bool, str | None]] = []

    def _fake_load_asym(**kwargs):
        asym_calls.append((kwargs["bispinor"], kwargs["bispinor_lift"]))
        raise _SentinelStop

    monkeypatch.setattr(psi_g_store, "load_parent_psi_G", _fake_load_asym)
    with pytest.raises(_SentinelStop):
        isdf_fitting.stream_parent_psi_and_zstores(
            wfn=wfn,
            meta=meta,
            centroid_indices=np.zeros((2, 3), dtype=np.int32),
            mesh_xy=cpu_mesh_1x1,
            plan=plan,
            k_unfold_plan=None,
            band_range_read=(0, 4),
            band_range_left=(0, 2),
            band_range_right=(0, 4),
            vertices=(0,),
            vertex_terms=(),
            q_irr_full_idx=np.array([0], dtype=np.int32),
            q_neg_idx=np.array([0], dtype=np.int32),
            q_frac=np.zeros((1, 3), dtype=np.float64),
            sphere_idx=np.zeros((1, 2), dtype=np.int32),
            ngk_per_q=np.array([2], dtype=np.int32),
            gvec_components=np.zeros((1, 2, 3), dtype=np.int32),
            scratch_dir=str(tmp_path),
            bispinor=True,
            bispinor_lift="explicit_charge_lift",
            extra_channel_groups=[],
        )
    assert asym_calls == [(True, "explicit_charge_lift")]


# ---------------------------------------------------------------------------
# 4. gw.cd.sigma.CdCheckpoint.write: GATE cd_checkpoint_replicated_oom
# ---------------------------------------------------------------------------

def test_cd_checkpoint_write_gates_large_sharded_gather(cpu_mesh_2x2, cpu_mesh_1x1, monkeypatch, tmp_path):
    """CdCheckpoint.write raises GATE cd_checkpoint_replicated_oom before gather_to_host."""
    import common.collectives as collectives
    import file_io.sigma_checkpoint as sig_ckpt
    from gw.cd import sigma as cd_sigma

    monkeypatch.setattr(cd_sigma, "_CD_CHECKPOINT_REPLICATED_LIMIT_BYTES", 64)
    sharded_256b = jax.device_put(
        jnp.zeros((4, 4), dtype=jnp.complex128),
        NamedSharding(cpu_mesh_2x2, P("x", "y")),
    )
    assert int(sharded_256b.nbytes) == 256
    assert not sharded_256b.sharding.is_fully_replicated

    def _forbid_gather(_arr):
        raise AssertionError("gather_to_host must not be called when sharded_bytes > limit")

    monkeypatch.setattr(collectives, "gather_to_host", _forbid_gather)
    ckpt = cd_sigma.CdCheckpoint(tmp_path / "cd_ckpt.h5", {"id": 1}, cpu_mesh_2x2)
    with pytest.raises(RuntimeError, match="GATE cd_checkpoint_replicated_oom"):
        ckpt.write("imag", 0, {"acc": sharded_256b})

    # Replicated arrays are read locally on rank 0 without triggering the sharded OOM gate.
    monkeypatch.setattr(sig_ckpt, "write_state_checkpoint", lambda *a, **k: (256, "abc"))
    replicated_256b = jax.device_put(
        jnp.zeros((4, 4), dtype=jnp.complex128),
        NamedSharding(cpu_mesh_2x2, P()),
    )
    dt = ckpt.write("imag", 0, {"acc": replicated_256b})
    assert dt >= 0.0 and ckpt.writes == 1

    # Single-device mesh (mesh.size == 1) does not trigger the multi-rank gate.
    sharded_1x1 = jax.device_put(
        jnp.zeros((4, 4), dtype=jnp.complex128),
        NamedSharding(cpu_mesh_1x1, P("x", "y")),
    )
    monkeypatch.setattr(collectives, "gather_to_host", lambda v: np.asarray(v))
    ckpt1 = cd_sigma.CdCheckpoint(tmp_path / "cd_ckpt_1.h5", {"id": 1}, cpu_mesh_1x1)
    ckpt1.write("imag", 0, {"acc": sharded_1x1})
    assert ckpt1.writes == 1


# ---------------------------------------------------------------------------
# 5. gw.sc_iteration: _guard_replicated_band_gather & all 3 fallback sites
# ---------------------------------------------------------------------------

def test_sc_guard_replicated_band_gather_and_fallback_sites(cpu_mesh_2x2, cpu_mesh_1x1, monkeypatch):
    """_guard_replicated_band_gather blocks >limit gathers across all 3 unsharded SC fallbacks."""
    import common.collectives as collectives
    from gw import sc_iteration as sc

    u_rep_512 = jax.device_put(
        jnp.zeros((2, 4, 4), dtype=jnp.complex128),
        NamedSharding(cpu_mesh_2x2, P()),
    )
    assert int(u_rep_512.nbytes) == 512

    # Direct unit checks on _guard_replicated_band_gather.
    with pytest.raises(RuntimeError, match="GATE sc_replicated_u_fallback_oom"):
        sc._guard_replicated_band_gather(u_rep_512, cpu_mesh_2x2, where="direct", limit_bytes=64)
    with pytest.raises(RuntimeError, match="GATE sc_replicated_u_fallback_oom"):
        sc._guard_replicated_band_gather(u_rep_512, None, where="inferred_mesh", limit_bytes=64)
    # Below limit, single-rank mesh, and host NumPy arrays pass cleanly.
    sc._guard_replicated_band_gather(u_rep_512, cpu_mesh_2x2, where="ok", limit_bytes=1024)
    sc._guard_replicated_band_gather(
        jax.device_put(jnp.zeros((2, 4, 4), dtype=jnp.complex128), NamedSharding(cpu_mesh_1x1, P())),
        cpu_mesh_1x1, where="p1", limit_bytes=64,
    )
    sc._guard_replicated_band_gather(
        np.zeros((2, 4, 4), dtype=np.complex128), cpu_mesh_2x2, where="numpy", limit_bytes=64,
    )

    # Site checks: tighten guard limit via real helper and forbid gather_to_host.
    orig_guard = sc._guard_replicated_band_gather
    monkeypatch.setattr(
        sc, "_guard_replicated_band_gather",
        lambda arr, mesh_xy, *, where, limit_bytes=64: orig_guard(
            arr, mesh_xy, where=where, limit_bytes=64
        ),
    )
    monkeypatch.setattr(
        collectives, "gather_to_host",
        lambda _arr: (_ for _ in ()).throw(AssertionError("gather_to_host must not be called")),
    )

    part = SimpleNamespace(
        protected_mask=np.ones((2, 4), dtype=bool),
        in_range_mask=np.ones((2, 4), dtype=bool),
    )
    inputs = SimpleNamespace(
        kstar=SimpleNamespace(is_identity=True),
        mesh_xy=cpu_mesh_2x2,
        partition=part,
    )

    # Site 1: _classify_sc_partition
    with pytest.raises(RuntimeError, match="GATE sc_replicated_u_fallback_oom.*_classify_sc_partition"):
        sc._classify_sc_partition(
            np.zeros((2, 4), dtype=np.float64),
            u_rep_512,
            None,
            previous_partition=None,
            iteration=0,
            inputs=inputs,
        )

    # Site 2a & 2b: _sc_identity_for_call (u_out and u_in_raw)
    state_out = SimpleNamespace(partition=part, outputs=SimpleNamespace(sigma_basis_U=u_rep_512))
    with pytest.raises(RuntimeError, match="GATE sc_replicated_u_fallback_oom.*_sc_identity_for_call"):
        sc._sc_identity_for_call(
            inputs, state_out,
            np.zeros((2, 4), dtype=np.float64),
            np.zeros((2, 4), dtype=np.float64),
            {}, cutoff_ev=1.0, u_out=u_rep_512,
        )
    with pytest.raises(RuntimeError, match="GATE sc_replicated_u_fallback_oom.*_sc_identity_for_call\\(u_in\\)"):
        sc._sc_identity_for_call(
            inputs, state_out,
            np.zeros((2, 4), dtype=np.float64),
            np.zeros((2, 4), dtype=np.float64),
            {}, cutoff_ev=1.0, u_out=np.zeros((2, 4, 4), dtype=np.complex128),
        )

    # Site 3: final_qp_eigenstates
    monkeypatch.setattr(
        sc, "_diagonalize_and_get_efermi",
        lambda H, n_occ, mesh: (np.zeros((2, 4), dtype=np.float64), u_rep_512, 0.0),
    )
    state_fin = SimpleNamespace(
        H_qp_dft=np.zeros((2, 4, 4), dtype=np.complex128),
        occupation_state=None,
    )
    with pytest.raises(RuntimeError, match="GATE sc_replicated_u_fallback_oom.*final_qp_eigenstates"):
        sc.final_qp_eigenstates(state_fin, n_occ=2, mesh_xy=cpu_mesh_2x2, keep_sharded=False)


# ---------------------------------------------------------------------------
# 6. bandstructure.fh_interp.resolve_qp_hamiltonian_state: non-square OOM gate
# ---------------------------------------------------------------------------

def test_htransform_non_square_qp_fallback_oom_gate_and_warning(cpu_mesh_2x2, tmp_path, monkeypatch, caplog):
    """Non-square multi-device mesh refuses >256 MiB U_mnk and warns on small/mock fallback."""
    from bandstructure import fh_interp
    import file_io.qp_wfn as qp_wfn
    import file_io.restart_bundle as restart_bundle

    mesh_2x1 = Mesh(np.asarray(cpu_mesh_2x2.devices.ravel()[:2]).reshape(2, 1), ("x", "y"))
    nk, nb_fit, nb_qp, nelec, rank = 4, 4, 4, 2, 2
    dft = np.tile(np.linspace(-0.5, 0.5, nb_fit, dtype=np.float64), (nk, 1))
    e_qp = dft + 0.01
    u_small = np.broadcast_to(np.eye(nb_qp, dtype=np.complex128), (nk, nb_qp, nb_qp)).copy()
    ctilde = jax.device_put(
        jnp.ones((nk, nb_fit, rank), dtype=jnp.complex128),
        NamedSharding(mesh_2x1, P()),
    )
    path = tmp_path / "qp_wfn_rotations.h5"
    path.write_bytes(b"stub")

    monkeypatch.setattr(qp_wfn, "refuse_conflicting_qp_state_sources", lambda **k: None)
    monkeypatch.setattr(qp_wfn, "authenticate_qp_rotations_source_wfn", lambda *a, **k: None)
    monkeypatch.setattr(
        restart_bundle, "validate_qp_rotations_frame",
        lambda *a, **k: (u_small, e_qp, (0, nb_qp)),
    )

    call_kw = dict(
        basis=SimpleNamespace(ctilde=ctilde, band_range=(0, nb_fit)),
        enk_sigma=dft.T,
        sym=SimpleNamespace(unfolded_kpts=None),
        meta=SimpleNamespace(kgrid=None),
        wfn=SimpleNamespace(nelec=nelec),
        wfn_path="WFN.h5",
        qp_rotations_file=str(path),
    )

    # Case A: header U_shape > 256 MiB -> GATE htransform_qp_u_replicated_fallback_oom before artifact read.
    monkeypatch.setattr(
        restart_bundle, "read_qp_rotations_header",
        lambda p, *, mesh=None: {"U_shape": (65, 512, 512), "nk_full": 65},
    )
    monkeypatch.setattr(
        restart_bundle, "read_qp_rotations_artifact",
        lambda p: (_ for _ in ()).throw(AssertionError("must refuse before reading artifact")),
    )
    with pytest.raises(RuntimeError, match="GATE htransform_qp_u_replicated_fallback_oom"):
        fh_interp.resolve_qp_hamiltonian_state(**call_kw)

    # Case B: small header <= 256 MiB -> logs warning and succeeds.
    monkeypatch.setattr(
        restart_bundle, "read_qp_rotations_header",
        lambda p, *, mesh=None: {"U_shape": (nk, nb_qp, nb_qp), "nk_full": nk},
    )
    monkeypatch.setattr(restart_bundle, "read_qp_rotations_artifact", lambda p: {})
    with caplog.at_level(logging.WARNING, logger="lorrax.bandstructure.fh_interp"):
        _c, enk_out, corrected = fh_interp.resolve_qp_hamiltonian_state(**call_kw)
    assert corrected == (0, nb_qp)
    assert np.allclose(np.asarray(enk_out), e_qp.T)
    assert any("read_qp_rotations_artifact" in r.getMessage() for r in caplog.records)

    # Case C: mock without read_qp_rotations_header still works cleanly and warns.
    caplog.clear()
    monkeypatch.delattr(restart_bundle, "read_qp_rotations_header")
    with caplog.at_level(logging.WARNING, logger="lorrax.bandstructure.fh_interp"):
        _c2, _e2, corrected2 = fh_interp.resolve_qp_hamiltonian_state(**call_kw)
    assert corrected2 == (0, nb_qp)
    assert any("read_qp_rotations_artifact" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# 7. symmetry_maps.orbit_syms.filter_lattice_invariant_group: GATE & warning
# ---------------------------------------------------------------------------

def test_filter_lattice_invariant_group_reraises_gate_and_warns_p1(monkeypatch):
    """filter_lattice_invariant_group re-raises GATE RuntimeErrors and warns before P1 fallback."""
    from symmetry_maps import orbit_syms

    eye = np.eye(3, dtype=np.int32)[None]
    tau = np.zeros((1, 3), dtype=np.float64)

    # GATE RuntimeError must propagate, never silently fall back to P1.
    monkeypatch.setattr(
        orbit_syms, "_validate_spatial_seitz_group",
        lambda ops, *, tol: (_ for _ in ()).throw(RuntimeError("GATE seitz_invariant_broken: test")),
    )
    with pytest.raises(RuntimeError, match="GATE seitz_invariant_broken"):
        orbit_syms.filter_lattice_invariant_group((4, 4, 4), eye, eye, tau)

    # Non-GATE RuntimeError emits RuntimeWarning and returns trivial P1.
    monkeypatch.setattr(
        orbit_syms, "_validate_spatial_seitz_group",
        lambda ops, *, tol: (_ for _ in ()).throw(RuntimeError("not closed under composition")),
    )
    with pytest.warns(RuntimeWarning, match="falling back to trivial P1"):
        R_k, Rinv_k, tau_k, ok = orbit_syms.filter_lattice_invariant_group((4, 4, 4), eye, eye, tau)
    assert R_k.shape == (1, 3, 3) and np.array_equal(R_k[0], np.eye(3, dtype=np.int32))
    assert Rinv_k.shape == (1, 3, 3) and np.all(tau_k == 0.0)
    assert ok.dtype == bool and not ok.any()


# ---------------------------------------------------------------------------
# 8. Zero-room hygiene: _quiet & qsgw_density / mtxel_sweep / qsgw_head
# ---------------------------------------------------------------------------

def test_stage_inventory_quiet_preserves_room_cap_zero_warned_and_log_level(caplog):
    """stage_inventory._quiet suppresses saw-room=0 log noise and never pollutes _ROOM_CAP_ZERO_WARNED."""
    from gw import stage_inventory
    from lxkit import memory

    orig_warned = set(memory._ROOM_CAP_ZERO_WARNED)
    orig_level = memory._LOG.level
    try:
        memory._ROOM_CAP_ZERO_WARNED.clear()
        with caplog.at_level(logging.WARNING, logger="lorrax.memory"):
            level_before_quiet = memory._LOG.level
            with stage_inventory._quiet():
                assert memory._LOG.level >= logging.ERROR
                cap = memory.room_cap_bytes(0.25, floor=1, ceil=1024, room_bytes=0)
                assert cap == 1
            assert memory._LOG.level == level_before_quiet
        assert not any("saw room=0" in r.getMessage() for r in caplog.records)
        assert memory._ROOM_CAP_ZERO_WARNED == set()
        assert memory._LOG.level == orig_level
    finally:
        memory._ROOM_CAP_ZERO_WARNED.clear()
        memory._ROOM_CAP_ZERO_WARNED.update(orig_warned)
        memory._LOG.setLevel(orig_level)


def test_zero_room_planners_bypass_room_cap_floor_one_warning(cpu_mesh_2x2, monkeypatch):
    """density_band_chunk, plan_density_scan, _tile_cap_bytes, and head_wing_mu_block handle room<=0 cleanly."""
    from common import mtxel_sweep
    from gw import qsgw_density, qsgw_head
    from lxkit import memory

    orig_room_cap = memory.room_cap_bytes
    floor1_zero_calls: list[tuple] = []

    def _spy_room_cap(fraction=0.10, *, floor=64 << 20, ceil=2 << 30,
                      room_bytes=None, snap=True, sub_octave=1, default=None):
        if int(floor) == 1 and room_bytes is not None and float(room_bytes) <= 0.0:
            floor1_zero_calls.append((fraction, floor, room_bytes))
        return orig_room_cap(
            fraction, floor=floor, ceil=ceil, room_bytes=room_bytes,
            snap=snap, sub_octave=sub_octave, default=default,
        )

    monkeypatch.setattr(memory, "room_cap_bytes", _spy_room_cap)

    assert qsgw_density.density_band_chunk(
        n_loc=16, k_tile=2, ns=1, n_grid=64, room_bytes=0
    ) == 1
    plan = qsgw_density.plan_density_scan(
        mesh=cpu_mesh_2x2, n_k=4, nb_carrier=8, n_active=4,
        ns=1, ngkmax=16, n_grid=64, have_U=True, budget_bytes=1e9, room_bytes=0,
    )
    assert plan.route == "g_split" and plan.k_tile == 1 and plan.band_chunk == 1
    assert mtxel_sweep._tile_cap_bytes(0) == 1
    assert qsgw_head.head_wing_mu_block(
        mu_local=128, nk=4, ns=1, nb_full=16, n_ends=2, room_bytes=0
    ) == qsgw_head._HEAD_WING_MU_MIN
    assert floor1_zero_calls == []
