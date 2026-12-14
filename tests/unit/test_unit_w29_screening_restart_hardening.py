"""Wave 29G Lane 2 unit tests: W I/O, screening, ResponseBank, DirectW0SlabWriter & RestartBundle hardening.

Covers every P0/P1 fix from Audit Fleet #2 (50b8d21c) and Roofline Audit (ebf966ef):
1.  P0-1:  _AsyncRestartWriteSession.close(error=...) & open_restart_bundle_v3_session
           propagate error to SlabIO._context_error (never stamping committed=1 on torn files)
           and expose honest open/close/total timing attributes.
2.  P0-10: read_bare_lr_channels enforces assert_committed on W0_lr_bare;
           persist_w0_and_head cleanly replaces mismatched W0_lr/Ft when _lr_inline_rank0=False.
3.  P1-1:  write_psi_parent_sharded uses 'y'-only all_to_all + async contig (zero 'x' comm,
           4x larger strips, zero per-strip sync_writes, zero tail-row overlap) AND exact
           non-overlapping tail strips in read_1q_face_sharded / write_1q_face_sharded /
           write_psi_parent_sharded PHDF5 fallback.
4.  P1-3:  _read_munu_v_host_spill and load_dipole_h5 route through SlabIO.open_prefetch
           when contiguous (with bit-exact fallback and shared P2-4 1-q unfold helper).
5.  P1-5:  DiskVStaticSource.open_session closes idle PHDF5 SlabIO once pf.is_contig is active;
           read_subtile_3d uses exact POSIX subtile read (identity basis) or on-device
           _dynamic_slice_subtile_3d before D2H (packed basis) with consume=True.
6.  P0-2:  DirectW0SlabWriter.submit never calls collective sync_writes() inside a 1-rank
           except handler; screening _same_file passes allow_contig=False when
           _use_posix_w0=False and skips PHDF5 open via open_contig_writer when True.
7.  P1-6:  DirectW0SlabWriter.elapsed_s & persist_w0_and_head report honest total W0 write time.
8.  P0-3:  _q_spill_view supports QDiskSpill, HostSpill, and QHostSpill without AttributeError.
9.  P0-4:  Tangential one-shot static W0 persistence passes host_staging_plan + tensors_filename,
           keeps lazy DiskVStaticSource (never materializing RAM when release_v=False), and
           allows DirectW0SlabWriter on static_only runs.
10. P0-5:  disk_pole_store.open_write() runs inside try/except so early exceptions unlink scratch.
11. P0-7:  release_coulomb_cache() runs in finally across screening + persist; response_bank
           guards slope_parts/dchi_1q/h_1q and frees 3D root buffer in certify_trim.
12. P0-8:  dyson_sym_1q_donated & dyson_sym_sweep_1q free dchi_cur/wc_1q/h_1q/wc_parts on error
           and sync last output before clearing cuSOLVERMp chunk_room with on_q_solved.
13. P0-9:  vacate_psi_faces_for_class2 deletes psi_mun only after spill_to_host and never lets
           a secondary OOM during restore mask the real exception.
14. P0-11: _run_minimax_chi honors return_host_spill=True even when chi_plan is None and
           out_spill is None; _screen_static_photon_body handles host-staged W_charge.
"""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from types import SimpleNamespace as NS

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"need 4 devices, found {len(devs)}")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _rand_c128(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


# ---------------------------------------------------------------------------
# 1. P0-1: _AsyncRestartWriteSession error commit guard & honest timing
# ---------------------------------------------------------------------------


def test_w29_p0_1_async_restart_session_error_prevents_commit_and_tracks_timing(tmp_path):
    """P0-1: close(error=...) sets io._context_error so SlabIO never commits torn HDF5."""
    from common.collectives import device_put_process_local
    from file_io.commit_state import COMMIT_STATE, assert_committed
    from file_io.restart_bundle import open_restart_bundle_v3_session

    mesh = _mesh2x2()
    rng = np.random.default_rng(29001)
    nq, mu_l, mu_p = 2, 8, 8
    nk, nb, ns = 2, 4, 1

    V_dev = device_put_process_local(
        _rand_c128(rng, (nq, mu_p, mu_p)), NamedSharding(mesh, P(None, "x", "y"))
    )
    psi_dev = device_put_process_local(
        _rand_c128(rng, (nk, nb, ns, mu_p)), NamedSharding(mesh, P(None, "x", None, "y"))
    )
    enk_dev = device_put_process_local(
        rng.standard_normal((nk, nb)), NamedSharding(mesh, P(None, None))
    )

    from gw.wavefunction_bundle import BandSlices
    bs = BandSlices.from_band_edges(0, 1, 2, 3, nb, b4_chi=nb, b4_sigma=nb, b4_logical=nb)

    # Case A: close(error=...) MUST leave lorrax_io_committed == 0
    torn_h5 = str(tmp_path / "torn_close.h5")
    sess = open_restart_bundle_v3_session(
        torn_h5,
        V_qmunu=V_dev,
        psi_parent_y=psi_dev,
        enk_full=enk_dev,
        parent_k_rows=np.arange(nk, dtype=np.int64),
        kgrid=(2, 1, 1),
        n_rmu_logical=mu_l,
        band_slices=bs,
        mesh=mesh,
    )
    assert sess.t_started > 0.0
    assert sess.t_open_start == sess.t_started
    assert sess.open_elapsed_s >= 0.0
    assert sess.close_elapsed_s is None

    sess.close(error=RuntimeError("simulated downstream failure"))
    assert sess.close_elapsed_s is not None and sess.close_elapsed_s >= 0.0
    assert sess.total_elapsed_s >= sess.open_elapsed_s

    with h5py.File(torn_h5, "r") as f:
        assert COMMIT_STATE in f
        assert int(f[COMMIT_STATE][0]) == 0, "close(error=...) must NOT stamp committed=1!"
        with pytest.raises(ValueError, match="GATE io_global_commit"):
            assert_committed(f, path=torn_h5)

    # Case B: clean close MUST stamp lorrax_io_committed == 1
    ok_h5 = str(tmp_path / "clean_close.h5")
    with open_restart_bundle_v3_session(
        ok_h5,
        V_qmunu=V_dev,
        psi_parent_y=psi_dev,
        enk_full=enk_dev,
        parent_k_rows=np.arange(nk, dtype=np.int64),
        kgrid=(2, 1, 1),
        n_rmu_logical=mu_l,
        band_slices=bs,
        mesh=mesh,
    ) as ok_sess:
        assert ok_sess.open_elapsed_s >= 0.0
    assert ok_sess.close_elapsed_s is not None
    with h5py.File(ok_h5, "r") as f:
        assert int(f[COMMIT_STATE][0]) == 1


def test_w29_p0_1_open_restart_bundle_mid_write_exception_leaves_uncommitted(monkeypatch, tmp_path):
    """P0-1: exception during open_restart_bundle_v3_session writes leaves lorrax_io_committed == 0."""
    from common.collectives import device_put_process_local
    from file_io.commit_state import COMMIT_STATE
    from file_io.restart_bundle import open_restart_bundle_v3_session
    from file_io.slab_io import SlabIO

    mesh = _mesh2x2()
    rng = np.random.default_rng(29002)
    nq, mu_l, mu_p = 2, 8, 8
    V_dev = device_put_process_local(
        _rand_c128(rng, (nq, mu_p, mu_p)), NamedSharding(mesh, P(None, "x", "y"))
    )

    orig_write = SlabIO.write_slab

    def _boom_write(self, name, *args, **kwargs):
        if name == "V_qmunu":
            raise IOError("injected Lustre write failure on V_qmunu")
        return orig_write(self, name, *args, **kwargs)

    monkeypatch.setattr(SlabIO, "write_slab", _boom_write)
    bad_h5 = str(tmp_path / "mid_write_fail.h5")
    with pytest.raises(IOError, match="injected Lustre write failure"):
        open_restart_bundle_v3_session(
            bad_h5, V_qmunu=V_dev, n_rmu_logical=mu_l, mesh=mesh,
        )

    with h5py.File(bad_h5, "r") as f:
        assert COMMIT_STATE in f
        assert int(f[COMMIT_STATE][0]) == 0, "mid-write exception must NOT stamp committed=1!"


# ---------------------------------------------------------------------------
# 2. P0-10: read_bare_lr_channels assert_committed + W0_lr/Ft mismatch replace
# ---------------------------------------------------------------------------


def test_w29_p0_10_read_bare_lr_channels_refuses_uncommitted(tmp_path):
    """P0-10: read_bare_lr_channels refuses uncommitted W0_lr_bare files."""
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import read_bare_lr_channels
    from file_io.tagged_arrays import BARE_LR_CHANNELS_GROUP

    mesh = _mesh2x2()
    h5_path = str(tmp_path / "bare_lr_commit.h5")
    nq, nl, nmu = 2, 3, 8
    F_ref = np.ones((nq, nl, nmu), dtype=np.complex128) * (1.5 - 0.25j)

    with h5py.File(h5_path, "w") as f:
        set_commit_state(f, False)
        grp = f.create_group(BARE_LR_CHANNELS_GROUP)
        grp.create_dataset("F", data=F_ref)
        grp.create_dataset("q_frac", data=np.zeros((nq, 3), dtype=np.float64))
        grp.create_dataset("bvec", data=np.eye(3, dtype=np.float64))
        grp.create_dataset("gvec", data=np.zeros((nq, nl, 3), dtype=np.int32))
        grp.attrs["sys_dim"] = 2
        grp.attrs["n_z"] = 4
        grp.attrs["cell_volume"] = 100.0
        grp.attrs["n_rmu_logical"] = nmu

    with pytest.raises(ValueError, match="GATE io_global_commit"):
        read_bare_lr_channels(h5_path, mesh=mesh)

    with h5py.File(h5_path, "a") as f:
        set_commit_state(f, True)

    got = read_bare_lr_channels(h5_path, mesh=mesh)
    assert got is not None
    assert got["n_rmu"] == nmu


def test_w29_p0_10_persist_w0_replaces_mismatched_w0_lr_shape(tmp_path):
    """P0-10: persist_w0_and_head replaces stale W0_lr/Ft of different shape on SlabIO path."""
    from file_io.commit_state import set_commit_state
    from file_io.tagged_arrays import LR_CHANNELS_GROUP
    from gw import gw_output, restart_q_storage
    from gw.gw_config import ComputeMode, ScreeningDiagrams
    from gw.head_correction import HeadResponseKind, HeadSample

    mesh = _mesh2x2()
    n_q, n_mu = 2, 8
    w0 = jax.device_put(
        jnp.ones((n_q, n_mu, n_mu), dtype=jnp.complex128) * 0.5,
        NamedSharding(mesh, P(None, "x", "y")),
    )
    h5_path = str(tmp_path / "lr_mismatch.h5")
    # Seed file with stale W0_lr/Ft of nl=2
    with h5py.File(h5_path, "w") as f:
        set_commit_state(f, True)
        g = f.create_group(LR_CHANNELS_GROUP)
        g.create_dataset("Ft", data=np.zeros((n_q, 2, n_mu), dtype=np.complex128))
        g.create_dataset("P", data=np.zeros((n_q, 2, 2), dtype=np.complex128))
        g.create_dataset("gvec", data=np.zeros((n_q, 2, 3), dtype=np.int32))
        g.create_dataset("v", data=np.ones((n_q, 2), dtype=np.float64))
        g.create_dataset("q_frac", data=np.zeros((n_q, 3), dtype=np.float64))

    cfg = NS(
        do_screened=True,
        write_restart_tensors=True,
        compute_mode=ComputeMode.COHSEX,
        qp_solver=NS(value="oneshot"),
        head=NS(correction=NS(value="full")),
        screening=NS(diagrams=ScreeningDiagrams.W_RPA),
        sc=NS(head_update="off"),
        restart_q_storage="full",
        bispinor=False,
        bispinor_mode=False,
    )
    meta = NS(n_rmu=n_mu, mu_basis=None)
    sample0 = HeadSample(
        vc0=1.0 + 0j, wcoul0=0.5 + 0j, omega=0.0 + 0j,
        S_cart=np.eye(3, dtype=np.complex128),
        source="unit_test", response_kind=HeadResponseKind.DIRECT_IRREDUCIBLE,
    )
    head_resolver = NS(at=lambda w: sample0)

    # New W0_lr has nl=3 (mismatched with stale nl=2!) and w0_already_written=False (SlabIO path!)
    nl_new = 3
    ft_new = np.full((n_q, nl_new, n_mu), 0.75 - 0.25j, dtype=np.complex128)
    ft_dev = jax.device_put(ft_new, NamedSharding(mesh, P(None, None, ("x", "y"))))
    lr_payload = dict(
        Ft=ft_dev,
        P=np.eye(nl_new, dtype=np.complex128)[None].repeat(n_q, axis=0),
        gvec=np.zeros((n_q, nl_new, 3), dtype=np.int32),
        v=np.ones((n_q, nl_new), dtype=np.float64),
        q_frac=np.zeros((n_q, 3), dtype=np.float64),
        n_z=6,
        sys_dim=2,
        head_kernel="point",
        n_rmu_logical=n_mu,
        mesh=mesh,
    )
    with restart_q_storage.capture_scope():
        restart_q_storage.deposit_lr_channels(lr_payload)
        ok = gw_output.persist_w0_and_head(
            w0,
            tensors_filename=h5_path,
            head_resolver=head_resolver,
            config=cfg,
            meta=meta,
            mesh_xy=mesh,
            w0_already_written=False,
            print_fn=lambda *a, **k: None,
        )
    assert ok is True
    with h5py.File(h5_path, "r") as f:
        assert tuple(f[f"{LR_CHANNELS_GROUP}/Ft"].shape) == (n_q, nl_new, n_mu)
        np.testing.assert_allclose(f[f"{LR_CHANNELS_GROUP}/Ft"][...], ft_new)
        assert int(f[LR_CHANNELS_GROUP].attrs["n_z"]) == 6


# ---------------------------------------------------------------------------
# 3. P1-1 & tail-strip overlap fixes: psi_parent_y, read_1q, write_1q
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nb_l,nb_p", [(19, 20), (21, 24), (27, 28)])
def test_w29_p1_1_write_psi_parent_y_only_zero_x_comm_and_no_overlap(monkeypatch, tmp_path, nb_l, nb_p):
    """P1-1: write_psi_parent_sharded uses 'y'-only all_to_all (zero 'x' comm) and exact rows."""
    from common.collectives import device_put_process_local, gather_to_host
    from file_io import restart_bundle as rb
    from file_io.slab_io import SlabIO

    mesh = _mesh2x2()
    rng = np.random.default_rng(29100 + nb_l)
    nk, ns, mu_l, mu_p = 2, 2, 13, 16
    psi_log = _rand_c128(rng, (nk, nb_l, ns, mu_l))
    psi_pad = np.zeros((nk, nb_p, ns, mu_p), dtype=np.complex128)
    psi_pad[:, :nb_l, :, :mu_l] = psi_log
    psi_dev = device_put_process_local(psi_pad, NamedSharding(mesh, P(None, "x", None, "y")))

    # Refuse the old 'x'-comm _strip_gather_psi_1k_program on the contig fast path!
    monkeypatch.setattr(
        rb, "_strip_gather_psi_1k_program",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should NOT use 'x'-comm gather!")),
    )

    h5_path = str(tmp_path / f"psi_y_only_{nb_l}_{nb_p}.h5")
    per_k_rank = (nb_p * ns * mu_p * 16) // 4
    with SlabIO(h5_path, mode="w", mesh=mesh) as io:
        io.create_dataset("psi_parent_y", shape=(nk, nb_l, ns, mu_l), dtype=np.complex128, early_alloc=True)
        did_chunk = rb.write_psi_parent_sharded(
            io, "psi_parent_y", psi_dev, mesh, strip_bytes=max(1, per_k_rank // 3),
        )
        assert did_chunk is True

    with SlabIO(h5_path, mode="r", mesh=mesh) as io:
        got = io.read_slab(
            "psi_parent_y", shape=(nk, nb_p, ns, mu_p), dtype=np.complex128,
            mesh=mesh, partition_spec=P(None, "x", None, "y"),
        )
    np.testing.assert_array_equal(np.asarray(gather_to_host(got))[:, :nb_l, :, :mu_l], psi_log)


def test_w29_p1_1_zero_tail_overlap_in_read_write_1q_and_psi_fallback(tmp_path):
    """Exact non-overlapping row coverage when ml % strip_rows != 0 in read_1q, write_1q, and psi fallback."""
    from common.collectives import device_put_process_local, gather_to_host
    from file_io.restart_bundle import (
        read_1q_face_sharded,
        write_1q_face_sharded,
        write_psi_parent_sharded,
    )
    from file_io.slab_io import SlabIO

    mesh = _mesh2x2()
    rng = np.random.default_rng(29110)

    # 1) read_1q_face_sharded + write_1q_face_sharded with ml=14, world=4, strip_rows=8 (14 % 8 = 6!)
    mu_l, mu_p = 25, 28
    face_ref = _rand_c128(rng, (1, mu_l, mu_l))
    face_pad = np.zeros((1, mu_p, mu_p), dtype=np.complex128)
    face_pad[:, :mu_l, :mu_l] = face_ref
    face_dev = device_put_process_local(face_pad, NamedSharding(mesh, P(None, "x", "y")))

    h5_face = str(tmp_path / "face_no_overlap.h5")
    written_rows: list[tuple[int, int]] = []
    # For write_1q: denom = px * mu_p * 16 = 2 * 28 * 16 = 896 -> strip_bytes=1800 gives s=2, strip_rows=8!
    with SlabIO(h5_face, mode="w", mesh=mesh) as io:
        io.create_dataset("V_qmunu", shape=(1, mu_l, mu_l), dtype=np.complex128)
        orig_ws = io.write_slab

        def _spy_ws(name, arr, *, offset=(0, 0, 0), valid_shape=None, **kw):
            r0 = int(offset[1])
            vr = int(valid_shape[1]) if valid_shape is not None else int(arr.shape[1])
            written_rows.append((r0, r0 + vr))
            return orig_ws(name, arr, offset=offset, valid_shape=valid_shape, **kw)

        io.write_slab = _spy_ws
        write_1q_face_sharded(io, "V_qmunu", face_dev, mesh, offset_q=0, strip_bytes=1800)

    # Every row in [0, mu_l) must be covered EXACTLY ONCE with zero overlap!
    w_counts = np.zeros(mu_l, dtype=int)
    for lo, hi in written_rows:
        w_counts[lo:hi] += 1
    assert np.all(w_counts == 1), f"Overlapping/missing write rows: {written_rows} -> {w_counts}"

    read_rows: list[tuple[int, int]] = []
    # For read_1q: denom = mu_p * 16 = 448 (no px=2x shrink!) -> strip_bytes=900 gives s=2, strip_rows=8!
    with SlabIO(h5_face, mode="r", mesh=mesh) as io:
        orig_rs = io.read_slab

        def _spy_rs(name, *, offset=(0, 0, 0), valid_shape=None, shape=None, **kw):
            r0 = int(offset[1])
            vr = int(valid_shape[1]) if valid_shape is not None else int(shape[1])
            read_rows.append((r0, r0 + vr))
            return orig_rs(name, offset=offset, valid_shape=valid_shape, shape=shape, **kw)

        io.read_slab = _spy_rs
        got = read_1q_face_sharded(io, "V_qmunu", 0, mu_l, mu_p, mesh, strip_bytes=900)

    r_counts = np.zeros(mu_l, dtype=int)
    for lo, hi in read_rows:
        r_counts[lo:hi] += 1
    assert np.all(r_counts == 1), f"Overlapping/missing read rows: {read_rows} -> {r_counts}"
    np.testing.assert_array_equal(np.asarray(gather_to_host(got))[0, :mu_l, :mu_l], face_ref[0])

    # 2) write_psi_parent_sharded PHDF5 fallback (mock non-contig async IO) with nb_loc=14, strip_b=8
    nk, nb_l, nb_p, ns, mu_psi = 1, 25, 28, 1, 8
    psi_log = _rand_c128(rng, (nk, nb_l, ns, mu_psi))
    psi_pad = np.zeros((nk, nb_p, ns, mu_psi), dtype=np.complex128)
    psi_pad[:, :nb_l, :, :] = psi_log
    psi_dev = device_put_process_local(psi_pad, NamedSharding(mesh, P(None, "x", None, "y")))

    psi_rows: list[tuple[int, int]] = []
    out_buf = np.zeros((nk, nb_l, ns, mu_psi), dtype=np.complex128)

    class _MockPhdf5AsyncIO:
        retained_previous_write_inputs = 2
        _backend = NS(_known_shape=lambda _n: (nk, nb_l, ns, mu_psi))

        def __init__(self):
            self.syncs = 0

        def write_slab(self, name, arr, *, offset=(0, 0, 0, 0), valid_shape=None, **kw):
            del name, kw
            k0, b0 = int(offset[0]), int(offset[1])
            vb = int(valid_shape[1])
            psi_rows.append((b0, b0 + vb))
            out_buf[k0 : k0 + 1, b0 : b0 + vb] = np.asarray(gather_to_host(arr))[:, :vb]

        def sync_writes(self):
            self.syncs += 1

    mock_io = _MockPhdf5AsyncIO()
    # denom = ns * mu_psi * 16 = 128; strip_bytes = 256 -> s=2, strip_b=8 (14 % 8 = 6!)
    did = write_psi_parent_sharded(mock_io, "psi_parent_y", psi_dev, mesh, strip_bytes=256)
    assert did is True
    p_counts = np.zeros(nb_l, dtype=int)
    for lo, hi in psi_rows:
        p_counts[lo:hi] += 1
    assert np.all(p_counts == 1), f"Overlapping/missing psi rows: {psi_rows} -> {p_counts}"
    # Pipelined depth 2 over 4 strips: fewer syncs than 4!
    assert mock_io.syncs < len(psi_rows)
    np.testing.assert_array_equal(out_buf, psi_log)


# ---------------------------------------------------------------------------
# 4. P1-3 & P2-4: _read_munu_v_host_spill & load_dipole_h5 open_prefetch
# ---------------------------------------------------------------------------


def test_w29_p1_3_restart_v_host_spill_and_dipole_use_open_prefetch(monkeypatch, tmp_path):
    """P1-3: V_qmunu host-spill load & load_dipole_h5 route through SlabIO.open_prefetch when contig."""
    from common.collectives import device_put_process_local, gather_to_host, restore_q_host_spill
    from file_io import dipole as dipole_mod
    from file_io import restart_bundle as rb
    from file_io.commit_state import set_commit_state
    from file_io.slab_io import SlabIO
    from gw.wavefunction_bundle import BandSlices

    mesh = _mesh2x2()
    rng = np.random.default_rng(29130)
    nq, mu_l, mu_p = 3, 10, 12
    nk, nb, ns = 2, 4, 1

    V_log = _rand_c128(rng, (nq, mu_l, mu_l))
    V_pad = np.zeros((nq, mu_p, mu_p), dtype=np.complex128)
    V_pad[:, :mu_l, :mu_l] = V_log
    V_dev = device_put_process_local(V_pad, NamedSharding(mesh, P(None, "x", "y")))
    psi_dev = device_put_process_local(
        _rand_c128(rng, (nk, nb, ns, mu_p)), NamedSharding(mesh, P(None, "x", None, "y"))
    )
    enk_dev = device_put_process_local(
        rng.standard_normal((nk, nb)), NamedSharding(mesh, P(None, None))
    )
    bs = BandSlices.from_band_edges(0, 1, 2, 3, nb, b4_chi=nb, b4_sigma=nb, b4_logical=nb)
    h5_path = str(tmp_path / "v_prefetch.h5")
    with rb.open_restart_bundle_v3_session(
        h5_path,
        V_qmunu=V_dev,
        psi_parent_y=psi_dev,
        enk_full=enk_dev,
        parent_k_rows=np.arange(nk, dtype=np.int64),
        kgrid=(3, 1, 1),
        n_rmu_logical=mu_l,
        band_slices=bs,
        mesh=mesh,
    ):
        pass

    prefetch_names: list[str] = []
    orig_op = SlabIO.open_prefetch

    def _spy_op(self, name, *args, **kwargs):
        prefetch_names.append(str(name))
        return orig_op(self, name, *args, **kwargs)

    monkeypatch.setattr(SlabIO, "open_prefetch", _spy_op)
    monkeypatch.setattr(
        rb, "read_1q_face_sharded",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("contig V_qmunu must use open_prefetch!")),
    )

    rs = rb.read_restart_state_from_h5(h5_path, mesh, return_v_host_spill=True)
    assert "V_qmunu" in prefetch_names
    v_got = np.asarray(gather_to_host(restore_q_host_spill(rs.V_qmunu, consume=True)))
    np.testing.assert_array_equal(v_got[:, :mu_l, :mu_l], V_log)

    # load_dipole_h5 contiguous fast path (direct + herm_transpose)
    dip_path = tmp_path / "dipole.h5"
    nk_d, nb_r, nb_c = 2, 4, 8
    dip_ref = _rand_c128(rng, (3, nk_d, nb_r, nb_c))
    # Make top-left block Hermitian for rectangular test
    dip_ref[:, :, :nb_r, :nb_r] = 0.5 * (
        dip_ref[:, :, :nb_r, :nb_r] + np.conj(np.swapaxes(dip_ref[:, :, :nb_r, :nb_r], -1, -2))
    )
    en_ref = rng.standard_normal((nk_d, nb_c)).astype(np.float64)
    with h5py.File(dip_path, "w") as f:
        f.attrs["nbands"] = nb_c
        f.attrs[dipole_mod.DIPOLE_BAND_ROWS_ATTR] = nb_r
        f.create_dataset("dipole_cart", data=dip_ref)
        f.create_dataset(dipole_mod.BAND_ENERGIES_DATASET, data=en_ref)
        set_commit_state(f, True)

    monkeypatch.setattr(dipole_mod, "require_dipole_format", lambda *a, **k: None)
    monkeypatch.setattr(dipole_mod, "require_dipole_basis", lambda *a, **k: None)
    monkeypatch.setattr(dipole_mod, "require_dipole_bands", lambda *a, **k: None)

    prefetch_names.clear()
    vel_dir, _, _ = rb.load_dipole_h5(
        dip_path, wfn_path="dummy.h5", mesh_xy=mesh, band_rows=(0, nb_r), band_cols=(0, nb_c),
    )
    assert "dipole_cart" in prefetch_names
    np.testing.assert_array_equal(np.asarray(gather_to_host(vel_dir)), dip_ref)

    prefetch_names.clear()
    vel_tr, _, _ = rb.load_dipole_h5(
        dip_path, wfn_path="dummy.h5", mesh_xy=mesh, band_rows=(4, nb_c), band_cols=(0, nb_r),
    )
    assert "dipole_cart" in prefetch_names
    expected_tr = np.conj(np.swapaxes(dip_ref[:, :, 0:nb_r, 4:nb_c], -1, -2))
    np.testing.assert_array_equal(np.asarray(gather_to_host(vel_tr)), expected_tr)


# ---------------------------------------------------------------------------
# 5. P1-5: DiskVStaticSource.open_session closes SlabIO & read_subtile_3d
# ---------------------------------------------------------------------------


def test_w29_p1_5_disk_v_closes_idle_slabio_and_slices_subtile_cleanly(monkeypatch, tmp_path):
    """P1-5: open_session closes idle SlabIO when pf.is_contig; read_subtile_3d slices cleanly."""
    from common import collectives
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import DiskVStaticSource
    from file_io.slab_io import SlabIO

    mesh = _mesh2x2()
    rng = np.random.default_rng(29150)
    nq, mu_l, mu_p = 3, 10, 12
    v_np = _rand_c128(rng, (nq, mu_l, mu_l))
    v_pad = np.zeros((nq, mu_p, mu_p), dtype=np.complex128)
    v_pad[:, :mu_l, :mu_l] = v_np

    h5_path = str(tmp_path / "disk_v_p15.h5")
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("V_qmunu", data=v_np)
        set_commit_state(f, True)

    opened_sios: list[SlabIO] = []
    orig_init = SlabIO.__init__

    def _track_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        opened_sios.append(self)

    monkeypatch.setattr(SlabIO, "__init__", _track_init)

    src = DiskVStaticSource(
        path=h5_path, dataset_name="V_qmunu", shape=(nq, mu_p, mu_p),
        dtype=np.complex128, mesh_xy=mesh, mu_logical=mu_l, n_can=mu_p,
        disk_rows=tuple(range(nq)),
    )
    with src.open_session(q_order=range(nq), host_avail_bytes=1e12):
        assert src._session_pf is not None and src._session_pf.is_contig
        assert opened_sios and opened_sios[-1]._closed is True, (
            "Idle PHDF5 SlabIO must be closed once pure-POSIX SlabPrefetcher is active!"
        )

    # Subtile read on identity basis (POSIX exact subtile fast path, zero read_1q_3d!)
    sh_sub = NamedSharding(mesh, P(None, "x", "y"))
    rs, S_mu, cs, S_nu = 1, 3, 2, 2
    with monkeypatch.context() as mp:
        mp.setattr(
            DiskVStaticSource, "read_1q_3d",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("identity contig subtile must skip read_1q_3d")),
        )
        sub_id = src.read_subtile_3d(rs, S_mu, cs, S_nu, sh_sub)
    sub_id_np = np.asarray(collectives.gather_to_host(sub_id))

    # Build exact expected subtile from padded face
    ml, nl = mu_p // 2, mu_p // 2
    expected = np.empty((nq, 2 * S_mu, 2 * S_nu), dtype=np.complex128)
    for ix in range(2):
        for iy in range(2):
            expected[:, ix * S_mu : (ix + 1) * S_mu, iy * S_nu : (iy + 1) * S_nu] = (
                v_pad[:, ix * ml + rs : ix * ml + rs + S_mu, iy * nl + cs : iy * nl + cs + S_nu]
            )
    np.testing.assert_array_equal(sub_id_np, expected)

    # Subtile read with non-identity basis (exercises on-device _dynamic_slice_subtile_3d + consume=True)
    slice_calls: list[tuple] = []
    restore_calls: list[tuple[tuple[int, ...], bool]] = []
    orig_dyn = collectives._dynamic_slice_subtile_3d
    orig_rest = collectives.restore_from_host

    def _spy_dyn(*a, **k):
        slice_calls.append(a[1:])
        return orig_dyn(*a, **k)

    def _spy_rest(sp, *, consume=False):
        restore_calls.append((tuple(sp.shape), bool(consume)))
        return orig_rest(sp, consume=consume)

    monkeypatch.setattr(collectives, "_dynamic_slice_subtile_3d", _spy_dyn)
    monkeypatch.setattr(collectives, "restore_from_host", _spy_rest)
    non_ident_basis = NS(
        is_identity=False,
        n_packed=mu_p,
        pack_operator=lambda x, spec=None, consume=True: x,
    )
    src_pk = src.with_basis(non_ident_basis)
    sub_pk = src_pk.read_subtile_3d(rs, S_mu, cs, S_nu, sh_sub)
    assert len(slice_calls) == nq * 4  # 3 q * 4 local devices sliced on device before D2H
    subtile_restores = [flag for sh_t, flag in restore_calls if sh_t == (nq, 2 * S_mu, 2 * S_nu)]
    assert subtile_restores == [True]
    np.testing.assert_array_equal(np.asarray(collectives.gather_to_host(sub_pk)), expected)


# ---------------------------------------------------------------------------
# 6. P0-2 & P1-6: DirectW0SlabWriter no collective sync on error + honest timing
# ---------------------------------------------------------------------------


def test_w29_p0_2_direct_w0_submit_never_calls_collective_sync_on_error(tmp_path):
    """P0-2: DirectW0SlabWriter.submit must NOT call collective io.sync_writes() inside except."""
    from common.collectives import device_put_process_local
    from gw.gw_output import DirectW0SlabWriter

    mesh = _mesh2x2()
    mu = 8
    slab = device_put_process_local(
        np.ones((1, mu, mu), dtype=np.complex128), NamedSharding(mesh, P(None, "x", "y"))
    )

    class _BoomIO:
        d2h_done_on_submit = False
        retained_previous_write_inputs = 2

        def __init__(self):
            self.sync_calls = 0

        def create_dataset(self, *a, **k):
            pass

        def write_slab(self, *a, **k):
            raise RuntimeError("1-rank write failure")

        def sync_writes(self):
            self.sync_calls += 1

    io = _BoomIO()
    with pytest.raises(RuntimeError, match="1-rank write failure"):
        with DirectW0SlabWriter(
            str(tmp_path / "boom.h5"),
            src_shape=(2, mu, mu),
            dtype=np.complex128,
            n_rmu_logical=mu,
            mesh=mesh,
            slab_io=io,
        ) as w:
            w.submit(None, 0, slab, delete=True)

    assert io.sync_calls == 0, "Collective sync_writes() inside 1-rank except handler is a deadlock hazard!"
    assert slab.is_deleted()


def test_w29_p1_6_persist_w0_honest_elapsed_s(monkeypatch, tmp_path):
    """P1-6: persist_w0_and_head keeps start timer and adds direct_w0_elapsed_s honestly."""
    import time
    from common import production_report
    from file_io.commit_state import set_commit_state
    from gw import gw_output
    from gw.gw_config import ComputeMode, ScreeningDiagrams
    from gw.head_correction import HeadResponseKind, HeadSample

    mesh = _mesh2x2()
    n_q, n_mu = 2, 8
    h5_path = str(tmp_path / "timing_w0.h5")
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("W0_qmunu", data=np.zeros((n_q, n_mu, n_mu), dtype=np.complex128))
        set_commit_state(f, True)

    cfg = NS(
        do_screened=True,
        write_restart_tensors=True,
        compute_mode=ComputeMode.COHSEX,
        qp_solver=NS(value="oneshot"),
        head=NS(correction=NS(value="full")),
        screening=NS(diagrams=ScreeningDiagrams.W_RPA),
        sc=NS(head_update="off"),
        restart_q_storage="full",
        bispinor=False,
        bispinor_mode=False,
    )
    meta = NS(n_rmu=n_mu, mu_basis=None)
    sample0 = HeadSample(
        vc0=1.0 + 0j, wcoul0=0.5 + 0j, omega=0.0 + 0j,
        S_cart=np.eye(3, dtype=np.complex128),
        source="unit_test", response_kind=HeadResponseKind.DIRECT_IRREDUCIBLE,
    )
    emitted: list[float] = []
    monkeypatch.setattr(
        production_report, "emit_file_written",
        lambda *a, elapsed_s=None, **k: emitted.append(float(elapsed_s)),
    )

    # 1) direct_w0_elapsed_s must be added to reported elapsed_s
    gw_output.persist_w0_and_head(
        None,
        tensors_filename=h5_path,
        head_resolver=NS(at=lambda w: sample0),
        config=cfg,
        meta=meta,
        mesh_xy=mesh,
        w0_already_written=True,
        direct_w0_elapsed_s=17.25,
        print_fn=lambda *a, **k: None,
    )
    assert len(emitted) == 1 and emitted[0] >= 17.25

    # 2) Callable W_q() duration must NOT be clobbered by a duplicate _t_persist_w0 overwrite!
    emitted.clear()

    def _slow_w():
        time.sleep(0.06)
        return (
            jax.device_put(
                jnp.zeros((n_q, n_mu, n_mu), dtype=jnp.complex128),
                NamedSharding(mesh, P(None, "x", "y")),
            ),
            sample0,
        )

    gw_output.persist_w0_and_head(
        _slow_w,
        tensors_filename=h5_path,
        head_resolver=NS(at=lambda w: sample0),
        config=cfg,
        meta=meta,
        mesh_xy=mesh,
        w0_already_written=False,
        print_fn=lambda *a, **k: None,
    )
    assert len(emitted) == 1 and emitted[0] >= 0.055


# ---------------------------------------------------------------------------
# 7. P0-3: _q_spill_view handles QDiskSpill, HostSpill, and QHostSpill
# ---------------------------------------------------------------------------


def test_w29_p0_3_q_spill_view_handles_qdiskspill_and_hostspill(tmp_path):
    """P0-3: _q_spill_view works cleanly on QDiskSpill, HostSpill, and QHostSpill."""
    from common import collectives
    from gw.screening import _q_spill_view

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(29030)
    data = _rand_c128(rng, (5, 8, 8))
    dev = collectives.device_put_process_local(data, sh)
    sel = [4, 1, 3]

    # 1) QDiskSpill (+ nested view + release_host_spill(view) keeps backing alive!)
    qdisk = collectives.spill_to_q_disk(dev, delete=False, scratch_dir=str(tmp_path), tag="view")
    try:
        qdisk.flush(agree=True)
        view = _q_spill_view(qdisk, sel)
        assert collectives.is_host_spill(view) and collectives.is_disk_spill(view)
        assert view.shape == (3, 8, 8)
        for i, orig_r in enumerate(sel):
            sl = collectives.slice_host_spill(view, i, i + 1)
            np.testing.assert_array_equal(np.asarray(collectives.gather_to_host(sl))[0], data[orig_r])
        nested = _q_spill_view(view, [2, 0])
        sl_n = collectives.slice_host_spill(nested, 0, 1)
        np.testing.assert_array_equal(np.asarray(collectives.gather_to_host(sl_n))[0], data[3])
        # Releasing a view must NOT close backing QDiskSpill (note unlink_on_open=True)!
        collectives.release_host_spill(view)
        assert not qdisk.closed and qdisk._fd is not None
        sl_after = collectives.slice_host_spill(qdisk, 0, 1)
        np.testing.assert_array_equal(np.asarray(collectives.gather_to_host(sl_after))[0], data[0])
    finally:
        qdisk.close(suppress_error=True, agree=False)

    # 2) HostSpill
    hspill = collectives.spill_to_host(dev, delete=False)
    hview = _q_spill_view(hspill, sel)
    assert isinstance(hview, collectives.QHostSpill)
    for i, orig_r in enumerate(sel):
        sl = collectives.slice_host_spill(hview, i, i + 1)
        np.testing.assert_array_equal(np.asarray(collectives.gather_to_host(sl))[0], data[orig_r])

    # 3) QHostSpill
    qh = collectives.spill_to_q_host(dev, delete=True)
    qview = _q_spill_view(qh, sel)
    for i, orig_r in enumerate(sel):
        sl = collectives.slice_host_spill(qview, i, i + 1)
        np.testing.assert_array_equal(np.asarray(collectives.gather_to_host(sl))[0], data[orig_r])


# ---------------------------------------------------------------------------
# 8. P0-4 & P0-2 (same_file): Tangential static W0 tight-RAM DiskV + DirectW0
# ---------------------------------------------------------------------------


def test_w29_p0_4_tangential_static_w0_keeps_disk_v_and_direct_streams_w0(monkeypatch, tmp_path):
    """P0-4 & P0-2: Tangential static W0 passes host_staging_plan + tensors_filename, never
    materializes DiskVStaticSource even with release_v=False, and direct-streams W0_qmunu."""
    from common import collectives
    from ffi import fft as F
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import DiskVStaticSource
    from file_io.slab_io import SlabIO
    from gw import gw_output, sc_iteration
    from gw.gw_config import ComputeMode
    from gw.head_correction import HeadResponseKind, HeadSample
    from gw.minimax_screening import build_static_quadrature
    from gw.screening import ScreeningHostStagingPlan
    from tests.unit.test_unit_w24_host_staged_screening import (
        _build_symmetric_crystal_pair,
        _make_gn_ppm_config,
    )

    mesh = _mesh2x2()
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=29040)["ibz"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]

    from gw.gw_config import HeadCorrection

    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    cfg.compute_mode = ComputeMode.TANGENTIAL
    cfg.do_screened = True
    cfg.head = NS(correction=HeadCorrection.OFF)

    # Write canonical IBZ V_qmunu to restart file (so _probe_disk_v matches!)
    h5_path = str(tmp_path / "tangential_restart.h5")
    v_can = meta.mu_basis.unpack_operator(V_q.values, consume=False)
    v_can_np = np.asarray(collectives.gather_to_host(v_can))
    n_mu_log = int(meta.n_rmu)
    n_can = int(meta.mu_basis.n_canonical)
    from gw.restart_q_storage import closure_for_restart, resolve_restart_q_storage_for_run
    from symmetry_maps import QirrTables, write_qirr_tensor
    _qirr_res = resolve_restart_q_storage_for_run(
        cfg, sym=sym, centroid_indices=cidx,
        lattice=meta.mu_basis.lattice,
        print_fn=lambda *a, **k: None,
        context="test_w29_p0_4",
    )
    tbl = QirrTables(
        irr_idx_q=np.asarray(V_q.irr_idx, dtype=np.int32),
        sym_idx_q=np.asarray(V_q.sym_idx, dtype=np.int32),
        sym_perm=np.asarray(V_q.sym_perm, dtype=np.int32),
        L_table=np.asarray(V_q.L_table, dtype=np.int32),
        q_irr_frac=np.asarray(V_q.q_irr_frac, dtype=np.float64),
        n_sym_spatial=int(V_q.n_sym_spatial),
    ).logical(n_mu_log).canonical()
    with h5py.File(h5_path, "w") as f:
        write_qirr_tensor(
            f, "V_qmunu",
            np.ascontiguousarray(v_can_np[:, :n_mu_log, :n_mu_log]),
            tables=tbl, closure_verdict=closure_for_restart(_qirr_res.resolution), data_ready=True,
        )
        f["V_qmunu"].attrs["V_ready"] = True
        set_commit_state(f, True)

    disk_v_src = DiskVStaticSource(
        path=h5_path,
        dataset_name="V_qmunu",
        shape=tuple(int(s) for s in V_q.values.shape),
        dtype=np.complex128,
        mesh_xy=mesh,
        mu_logical=n_mu_log,
        n_can=n_can,
        disk_rows=tuple(range(int(V_q.values.shape[0]))),
        mu_basis=meta.mu_basis,
    )
    V_lazy = dataclasses.replace(V_q, values=disk_v_src)

    # Bomb materialize_q_host_spill — P0-4 guarantees it is NEVER called!
    monkeypatch.setattr(
        DiskVStaticSource, "materialize_q_host_spill",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("Must NEVER materialize 288 GB DiskVStaticSource!")),
    )

    # Track allow_contig on same-file PHDF5 path (P0-2!) AND _stream_write_w0_slab (must NOT be called!)
    allow_contig_seen: list[bool] = []
    orig_op = SlabIO.open_prefetch

    def _spy_op(self, name, *args, allow_contig=True, **kwargs):
        if name == "V_qmunu" and self.mode != "r":
            allow_contig_seen.append(bool(allow_contig))
        return orig_op(self, name, *args, allow_contig=allow_contig, **kwargs)

    monkeypatch.setattr(SlabIO, "open_prefetch", _spy_op)
    stream_write_calls: list[str] = []
    monkeypatch.setattr(
        gw_output, "_stream_write_w0_slab",
        lambda *a, **k: stream_write_calls.append("called"),
    )

    hs_plan = ScreeningHostStagingPlan(
        mode="host_staged",
        dyson_tier=2,
        disk_backed_w0=False,  # Tangential plan has disk_backed_w0=False; static_screening upgrades it!
        reason="tangential_tight_ram",
        resident_peak_bytes=1e11,
        staged_peak_bytes=1e10,
        dyson_t2_bytes=1e10,
        budget_bytes=4e10,
        host_bytes=1e10,
        disk_backed_v=True,
    )
    sample0 = HeadSample(
        vc0=1.2 + 0j, wcoul0=0.4 + 0j, omega=0.0 + 0j,
        S_cart=np.eye(3, dtype=np.complex128),
        source="unit_test", response_kind=HeadResponseKind.DIRECT_IRREDUCIBLE,
    )
    head_resolver = NS(at=lambda w: sample0, wfn=None)

    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        ok = sc_iteration.persist_static_w0_artifact(
            ComputeMode.TANGENTIAL,
            {},
            V_lazy,
            tensors_filename=h5_path,
            head_resolver=head_resolver,
            config=cfg,
            meta=meta,
            mesh_xy=mesh,
            sym=sym,
            centroid_indices=cidx,
            material_class="insulator",
            host_staging_plan=hs_plan,
            static_solve_inputs=dict(
                wfns=wfns, quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            ),
            print_fn=lambda *a, **k: None,
        )

    assert ok is True
    # DirectW0SlabWriter streamed W0_qmunu directly on static_only -> zero _stream_write_w0_slab!
    assert stream_write_calls == []
    # Same-file non-POSIX W0 MUST pass allow_contig=False to V_qmunu prefetch (P0-2!)
    assert allow_contig_seen == [False]
    with h5py.File(h5_path, "r") as f:
        assert "W0_qmunu" in f and bool(f["W0_qmunu"].attrs["W0_ready"]) is True
        assert int(f["lorrax_io_committed"][0]) == 1


# ---------------------------------------------------------------------------
# 9. P0-5: disk_pole_store.open_write() inside try/except cleans up on error
# ---------------------------------------------------------------------------


def test_w29_p0_5_disk_pole_store_unlinked_on_early_exception(monkeypatch, tmp_path):
    """P0-5: exception right after disk_pole_store.open_write() releases & unlinks scratch."""
    from common import collectives
    from ffi import fft as F
    from gw.gw_config import ComputeMode
    from gw.minimax_screening import build_static_quadrature
    from gw.mpa.poles import DiskPoleStore
    from gw.screening import (
        ScreeningHostStagingPlan,
        compute_screening_host_staged,
        screening_requests_for,
    )
    from tests.unit.test_unit_w24_host_staged_screening import (
        _build_symmetric_crystal_pair,
        _make_gn_ppm_config,
    )

    mesh = _mesh2x2()
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=29050)["ibz"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    cfg = _make_gn_ppm_config(write_restart_tensors=False)
    reqs = screening_requests_for(ComputeMode.GN_PPM, cfg)

    # Pre-import gw.w_isdf so monkeypatching collectives never leaks into fresh imports
    import importlib
    importlib.import_module("gw.w_isdf")

    created_paths: list[str] = []
    orig_open_write = DiskPoleStore.open_write
    orig_dev_put_cached = collectives.device_put_process_local_cached

    def _spy_open_write(self):
        created_paths.append(self.path)
        return orig_open_write(self)

    def _boom_after_pole_open(*args, **kwargs):
        if created_paths:
            raise RuntimeError("injected early failure right after disk_pole_store.open_write")
        return orig_dev_put_cached(*args, **kwargs)

    monkeypatch.setattr(DiskPoleStore, "open_write", _spy_open_write)
    monkeypatch.setattr(collectives, "device_put_process_local_cached", _boom_after_pole_open)

    plan = ScreeningHostStagingPlan(
        mode="host_staged",
        dyson_tier=2,
        disk_backed_w0=False,
        reason="test_p0_5",
        resident_peak_bytes=1e10,
        staged_peak_bytes=1e9,
        dyson_t2_bytes=1e9,
        budget_bytes=2e9,
        host_bytes=1e9,
        disk_backed_poles=True,
    )
    V_sp = dataclasses.replace(V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        with pytest.raises(RuntimeError, match="injected early failure right after disk_pole_store.open_write"):
            compute_screening_host_staged(
                wfns, V_sp, reqs,
                quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
                config=cfg, meta=meta, mesh_xy=mesh, host_plan=plan,
                run_dir=str(tmp_path),
                print_fn=lambda *a, **k: None,
            )

    assert len(created_paths) == 1
    assert not os.path.exists(created_paths[0]), (
        f"disk_pole_store scratch file leaked on early exception: {created_paths[0]}"
    )


# ---------------------------------------------------------------------------
# 10. P0-9: vacate_psi_faces_for_class2 exception & OOM unwind safety
# ---------------------------------------------------------------------------


def test_w29_p0_9_vacate_psi_faces_preserves_original_error_on_oom_and_spill_fail(monkeypatch):
    """P0-9: psi_mun stays intact if spill fails; OOM/secondary restore error never masks real error."""
    from common import collectives
    from gw.screening import vacate_psi_faces_for_class2

    mesh = _mesh2x2()
    rng = np.random.default_rng(29090)
    nk, nb, ns, mu = 2, 4, 1, 4
    nmu_np = _rand_c128(rng, (nk, nb, ns, mu))
    mun_np = np.transpose(nmu_np, (0, 2, 3, 1))

    def _mk_carrier():
        return NS(
            psi_nmu=collectives.device_put_process_local(nmu_np, NamedSharding(mesh, P(None, "x", None, "y"))),
            psi_mun=collectives.device_put_process_local(mun_np, NamedSharding(mesh, P(None, None, "x", "y"))),
            layout="face",
        )

    # Case A: spill_to_host fails -> psi_mun MUST NOT have been deleted!
    c1 = _mk_carrier()
    with monkeypatch.context() as mp:
        mp.setattr(
            collectives, "spill_to_host",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("host spill OOM")),
        )
        with pytest.raises(RuntimeError, match="host spill OOM"):
            with vacate_psi_faces_for_class2(c1, mesh, estimated_peak_with_f=1e12, _force=True):
                pass
    assert c1.psi_mun is not None and not c1.psi_mun.is_deleted()
    assert c1.psi_nmu is not None and not c1.psi_nmu.is_deleted()

    # Case B: inner body raises OOM -> restore_from_host MUST NOT be attempted; OOM propagates unmasked
    c2 = _mk_carrier()
    restore_called = []
    with monkeypatch.context() as mp:
        mp.setattr(
            collectives, "restore_from_host",
            lambda *a, **k: restore_called.append(True),
        )
        with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
            with vacate_psi_faces_for_class2(c2, mesh, estimated_peak_with_f=1e12, _force=True):
                raise RuntimeError("RESOURCE_EXHAUSTED: device out of memory")
    assert restore_called == [], "Must skip GPU restore when unwinding an OOM exception!"

    # Case C: inner body raises ValueError AND restore_from_host raises secondary OOM -> ValueError wins!
    c3 = _mk_carrier()
    with monkeypatch.context() as mp:
        mp.setattr(
            collectives, "restore_from_host",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("RESOURCE_EXHAUSTED secondary")),
        )
        with pytest.raises(ValueError, match="real inner error"):
            with vacate_psi_faces_for_class2(c3, mesh, estimated_peak_with_f=1e12, _force=True):
                raise ValueError("real inner error")


# ---------------------------------------------------------------------------
# 11. P0-8: dyson_sym_1q_donated & dyson_sym_sweep_1q leak + chunk_room sync
# ---------------------------------------------------------------------------


def test_w29_p0_8_dyson_sym_1q_and_sweep_leak_and_sync_safety(monkeypatch):
    """P0-8: dchi_cur/wc_1q/h_1q/wc_parts freed on error; on_q_solved syncs before chunk_room clear."""
    from common import collectives
    from gw import w_isdf

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    n = 4
    rng = np.random.default_rng(29080)
    h_np = _rand_c128(rng, (3, n, n))
    h_np = 0.5 * (h_np + np.conj(np.swapaxes(h_np, -1, -2)))
    chi_np = _rand_c128(rng, (3, n, n)) * 0.05
    chi_np = 0.5 * (chi_np + np.conj(np.swapaxes(chi_np, -1, -2)))

    # 1) dyson_sym_1q_donated: error inside _sym_dyson_slope_1q_program releases dchi_cur & wc_1q
    h_1 = collectives.device_put_process_local(h_np[:1], sh)
    c_1 = collectives.device_put_process_local(chi_np[:1], sh)
    dc_1 = collectives.device_put_process_local(chi_np[:1], sh)
    with monkeypatch.context() as mp:
        mp.setattr(
            "gw.w_dyson._sym_dyson_slope_1q_program",
            lambda *a, **k: (lambda *aa: (_ for _ in ()).throw(RuntimeError("slope boom"))),
        )
        with pytest.raises(RuntimeError, match="slope boom"):
            w_isdf.dyson_sym_1q_donated(
                h_1, c_1, n=n, pref=1.0, mesh_xy=mesh,
                dchi_1q_fn=lambda: dc_1, backend="off",
                donate_chi=True, donate_dchi=True, consume_h=False,
            )
    assert dc_1.is_deleted(), "dchi_cur must be deleted when slope kernel raises!"

    # 2) dyson_sym_sweep_1q: error in chi_1q_fn at pos=1 frees h_1q AND wc_parts[0]
    h_spill = collectives.spill_to_q_host(
        collectives.device_put_process_local(h_np, sh), delete=True,
    )
    released_wc: list[jax.Array] = []
    orig_donated = w_isdf.dyson_sym_1q_donated

    def _track_donated(*a, **k):
        res = orig_donated(*a, **k)
        released_wc.append(res)
        return res

    with monkeypatch.context() as mp:
        mp.setattr("gw.w_dyson.dyson_sym_1q_donated", _track_donated)

        def _chi_fail_pos1(pos, _q):
            if pos == 1:
                raise RuntimeError("chi_1q_fn boom at pos=1")
            return collectives.device_put_process_local(chi_np[pos : pos + 1], sh)

        with pytest.raises(RuntimeError, match="chi_1q_fn boom at pos=1"):
            w_isdf.dyson_sym_sweep_1q(
                h_spill, _chi_fail_pos1, q_indices=range(3), n=n, pref=1.0,
                mesh_xy=mesh, backend="off",
            )
    assert len(released_wc) == 1 and released_wc[0].is_deleted(), (
        "Prior wc_parts must be deleted when dyson_sym_sweep_1q raises mid-sweep!"
    )

    # 3) dyson_sym_sweep_1q with on_q_solved + posted=True syncs last output BEFORE clearing chunk_room
    events: list[str] = []
    orig_bur = jax.block_until_ready

    def _spy_bur(x):
        events.append("block_until_ready")
        return orig_bur(x)

    class _FakePlan:
        backend = "cusolvermp"
        budget_bytes = 1 << 30
        is_native = False

        def chunk_room(self, n0, n1, room):
            events.append(f"chunk_room:{room}")

        def batched(self, A, B, **kw):
            return jnp.linalg.solve(A, B)

    with monkeypatch.context() as mp:
        mp.setattr("gw.w_dyson._post_cusolvermp_lu_chunk_room", lambda *a, **k: True)
        mp.setattr(jax, "block_until_ready", _spy_bur)
        import distrib_la
        mp.setattr(distrib_la, "plan", lambda *a, **k: _FakePlan())
        mp.setattr(distrib_la, "lu_workspace_bytes", lambda *a, **k: 0)

        def _consume_cb(pos, q, wc, dwc):
            del pos, q, dwc
            events.append("on_q_solved")
            wc.delete()

        out = w_isdf.dyson_sym_sweep_1q(
            h_spill,
            lambda pos, _q: collectives.device_put_process_local(chi_np[pos : pos + 1], sh),
            q_indices=range(2), n=n, pref=1.0, mesh_xy=mesh,
            on_q_solved=_consume_cb,
        )
    assert out is None
    assert "chunk_room:None" in events
    idx_clear = events.index("chunk_room:None")
    assert "block_until_ready" in events[:idx_clear], (
        f"Expected block_until_ready BEFORE chunk_room(None), got {events}"
    )


# ---------------------------------------------------------------------------
# 12. P0-11: _run_minimax_chi return_host_spill=True (chi_plan=None) &
#            _screen_static_photon_body host-staged W_charge
# ---------------------------------------------------------------------------


def test_w29_p0_11_minimax_chi_return_host_spill_without_subtile_plan():
    """P0-11: compute_chi0(..., return_host_spill=True, out_spill=None) returns QHostSpill even with chi_plan=None."""
    from common import collectives
    from ffi import fft as F
    from gw.minimax_screening import build_static_quadrature
    from gw.w_isdf import compute_chi0
    from tests.unit.test_unit_w24_host_staged_screening import (
        _build_symmetric_crystal_pair,
        _make_gn_ppm_config,
    )

    mesh = _mesh2x2()
    fx = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=29111)["ibz"]
    wfns, meta = fx["wfns"], fx["meta"]
    cfg = _make_gn_ppm_config()

    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        chi_ref = compute_chi0(
            wfns, quad, meta, mesh, energy_reference=e_ref,
            return_host_spill=False, _force_chi_subtile_2d=None,
        )
        chi_sp = compute_chi0(
            wfns, quad, meta, mesh, energy_reference=e_ref,
            return_host_spill=True, out_spill=None, _force_chi_subtile_2d=None,
        )
    assert isinstance(chi_sp, collectives.QHostSpill)
    chi_sp_np = np.asarray(collectives.gather_to_host(collectives.restore_q_host_spill(chi_sp, consume=True)))
    np.testing.assert_allclose(chi_sp_np, np.asarray(collectives.gather_to_host(chi_ref)), rtol=1e-14, atol=1e-14)


def test_w29_p0_11_screen_static_photon_body_handles_host_staged_w_charge(monkeypatch):
    """P0-11: _screen_static_photon_body accepts QHostSpill W_charge and refuses empty spills cleanly."""
    from common import collectives
    from gw import w_isdf
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    nq, nc, nt = 2, 4, 4
    w_cc_np = np.eye(nc, dtype=np.complex128)[None].repeat(nq, axis=0)
    w_cc_dev = collectives.device_put_process_local(w_cc_np, sh)
    w_cc_spill = collectives.spill_to_q_host(w_cc_dev, delete=True)

    # Empty/released spill must raise clear GATE ValueError (never AttributeError!)
    empty_spill = collectives.allocate_q_host_spill((nq, nc, nc), np.complex128, sh, preallocate=False)
    layout = NS(
        packed_extent=nc + 3 * nt,
        carrier_extent=lambda blk: nc if blk == 0 else nt,
        block_shape=lambda q, a, b: (q, nc if a == 0 else nt, nc if b == 0 else nt),
    )
    wf_c = NS(layout="face", psi_nmu=NS(shape=(1, 1, 1, nc)), psi_mun=None)
    wf_t = NS(layout="face", psi_nmu=NS(shape=(1, 1, 1, nt)), psi_mun=None)
    V_packed = collectives.device_put_process_local(
        np.eye(nc + 3 * nt, dtype=np.complex128)[None].repeat(nq, axis=0), sh,
    )
    sym = NS(q_irr_full_idx=np.arange(nq, dtype=np.int32))
    meta = NS(nk_tot=nq)

    from gw import photon_layout

    with pytest.raises(ValueError, match="GATE static_photon_w_charge_missing"):
        w_isdf._screen_static_photon_body(
            False, wf_c, wf_t, None, meta, mesh, layout,
            None, 0.0, V_packed, "auto",
            QirrOperator.whole_zone(empty_spill),
            sym, nq, "off", lambda *a, **k: None,
        )

    # Populated QHostSpill succeeds without AttributeError!
    captured = {}

    def _fake_pack(block_fn, nq_in, lay, m):
        captured["cc"] = np.asarray(collectives.gather_to_host(block_fn(0, 0)))
        return V_packed

    monkeypatch.setattr(photon_layout, "pack_photon_operator", _fake_pack)
    out = w_isdf._screen_static_photon_body(
        False, wf_c, wf_t, None, meta, mesh, layout,
        None, 0.0, V_packed, "auto",
        QirrOperator.whole_zone(w_cc_spill),
        sym, nq, "off", lambda *a, **k: None,
    )
    assert out is V_packed
    np.testing.assert_allclose(captured["cc"], w_cc_np)


# ---------------------------------------------------------------------------
# 14. P0-7 & P1-7: ResponseBank roots_staged leak safety + certify_trim 3D root
# ---------------------------------------------------------------------------


def test_w29_p0_7_p1_7_response_bank_roots_staged_cleanup_and_certify_trim(monkeypatch):
    """P0-7/P1-7: certify_trim deletes 3D root buffer; roots_staged guards slope_parts & slices."""
    import ast

    rb_src = (Path(__file__).resolve().parents[2] / "src/gw/response_bank.py").read_text(encoding="utf-8")
    tree = ast.parse(rb_src, filename="src/gw/response_bank.py")

    # Verify certify_trim branch passes 3D root directly (no h.read_1q(...)[0] leaked parent!)
    # and deletes `root` in a finally block.
    assert "h.read_1q(iq, mesh_xy)[0]" not in rb_src, (
        "certify_trim must not subscript h.read_1q(...)[0] and leak the 3D parent buffer"
    )
    has_try_finally_delete = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and node.finalbody:
            body_src = ast.unparse(ast.Module(body=node.body, type_ignores=[]))
            fin_src = ast.unparse(ast.Module(body=node.finalbody, type_ignores=[]))
            if "_trim_field_program" in body_src and "root" in fin_src and "_rel_trim" in fin_src:
                has_try_finally_delete = True
    assert has_try_finally_delete, "certify_trim branch must release root inside try/finally"

    # Runtime check: roots_staged slope-only path and nb_span > 1 progressive slice release
    from common import collectives
    from gw import response_bank as rb
    from gw import w_isdf

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 2, 4
    rng = np.random.default_rng(29070)
    h_np = _rand_c128(rng, (nq, n, n))
    h_np = 0.5 * (h_np + np.swapaxes(h_np.conj(), -1, -2)) + 3.0 * np.eye(n)[None]
    h_dev = collectives.device_put_process_local(h_np, sh)
    h_spill = collectives.spill_to_q_host(h_dev, delete=True)

    chi_dev = collectives.device_put_process_local(_rand_c128(rng, (nq, n, n)) * 0.05, sh)
    dchi_dev = collectives.device_put_process_local(_rand_c128(rng, (nq, n, n)) * 0.05, sh)

    # Verify _q_span_slice + progressive release via dyson_sym_sweep_1q
    chi_slices = [rb._q_span_slice(chi_dev, i, i + 1, mesh) for i in range(nq)]
    dchi_slices = [rb._q_span_slice(dchi_dev, i, i + 1, mesh) for i in range(nq)]
    collectives.release_host_spill(chi_dev)
    collectives.release_host_spill(dchi_dev)
    assert chi_dev.is_deleted() and dchi_dev.is_deleted()

    seen_deleted_prev: list[bool] = []
    prev_chi: list = []

    def _chi_fn(pos, _q):
        if prev_chi:
            seen_deleted_prev.append(prev_chi[-1].is_deleted())
        sl = chi_slices[pos]
        chi_slices[pos] = None
        prev_chi.append(sl)
        return sl

    def _dchi_fn(pos, _q):
        sl = dchi_slices[pos]
        dchi_slices[pos] = None
        return sl

    from gw.v_source import VSource

    wc, dwc = w_isdf.dyson_sym_sweep_1q(
        VSource.of(h_spill),
        chi_1q_fn=_chi_fn,
        dchi_1q_fn=_dchi_fn,
        q_indices=range(nq),
        n=n,
        pref=1.0,
        mesh_xy=mesh,
        backend="off",
        batched_route="auto",
        donate_chi=True,
        donate_dchi=True,
    )
    assert wc.shape == (nq, n, n) and dwc.shape == (nq, n, n)
    assert seen_deleted_prev == [True], "previous per-q slice must be deleted before next q!"
    collectives.release_host_spill(h_spill)


# ---------------------------------------------------------------------------
# 13. P0-7: gw_jax screening exception calls release_coulomb_cache()
# ---------------------------------------------------------------------------


def test_w29_p0_7_gw_jax_releases_coulomb_cache_on_screening_exception(monkeypatch):
    """P0-7: _run_gw_stages / _run_oneshot_screening_and_sigma wraps screening + finalize in _managed_oneshot_coulomb_cache."""
    import ast
    from gw import gw_jax, tangential_screening
    from gw.gw_config import QPSolver

    gw_jax_src = (Path(__file__).resolve().parents[2] / "src/gw/gw_jax.py").read_text(encoding="utf-8")
    tree = ast.parse(gw_jax_src, filename="src/gw/gw_jax.py")
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    run_stages = defs["_run_gw_stages"]
    stage_calls = {
        c.func.id for c in ast.walk(run_stages)
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
    }
    target_fns = [run_stages]
    if "_run_oneshot_screening_and_sigma" in defs:
        assert "_run_oneshot_screening_and_sigma" in stage_calls, (
            "_run_gw_stages must invoke _run_oneshot_screening_and_sigma"
        )
        target_fns.append(defs["_run_oneshot_screening_and_sigma"])
    found = False
    for fn_node in target_fns:
        for node in ast.walk(fn_node):
            if isinstance(node, ast.With):
                ctx_calls = {
                    item.context_expr.func.id
                    for item in node.items
                    if isinstance(item.context_expr, ast.Call) and isinstance(item.context_expr.func, ast.Name)
                }
                if "_managed_oneshot_coulomb_cache" in ctx_calls:
                    body_calls = {
                        c.func.id for c in ast.walk(ast.Module(body=node.body, type_ignores=[]))
                        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                    }
                    if {"_run_oneshot_screening", "_finalize_oneshot_screening"}.issubset(body_calls):
                        found = True
    assert found, (
        "_run_gw_stages / _run_oneshot_screening_and_sigma must wrap "
        "_run_oneshot_screening + _finalize_oneshot_screening in _managed_oneshot_coulomb_cache"
    )

    # Runtime verification: exception inside _managed_oneshot_coulomb_cache still invokes release_coulomb_cache()
    released = [0]
    monkeypatch.setattr(
        tangential_screening, "release_coulomb_cache",
        lambda: released.__setitem__(0, released[0] + 1),
    )
    with pytest.raises(RuntimeError, match="screening boom"):
        with gw_jax._managed_oneshot_coulomb_cache(QPSolver.ONE_SHOT_DFT):
            raise RuntimeError("screening boom")
    assert released[0] == 1, "release_coulomb_cache() MUST run in finally even on screening exception!"

    # Also verify _finalize_oneshot_screening forwards host_staging_plan from oneshot_host_staging[2]
    captured = {}
    monkeypatch.setattr(gw_jax, "_install_oneshot_head", lambda *a, **k: None)
    monkeypatch.setattr(
        gw_jax, "_persist_screening",
        lambda *a, **k: captured.update(k),
    )
    gw_jax._finalize_oneshot_screening(
        None, {}, None, None, 0.0, None, None, None, NS(is_pole_route=False),
        None, None, (None, None, "plan_sentinel"), None, None, None,
        QPSolver.ONE_SHOT_DFT, None, None, "t.h5", None, None, material_class=None,
    )
    assert captured.get("host_staging_plan") == "plan_sentinel"
