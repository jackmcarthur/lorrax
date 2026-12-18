"""Unit tests for the Bispinor Off-Box Lattice & Restart Audit fixes (P0/P1/P2/Nits)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
import warnings

import h5py
import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_minimal_wfn_h5(path: Path, *, fft_grid=(8, 8, 8), nspinor: int = 2) -> None:
    """Write a minimal BGW-compatible ``mf_header`` HDF5 for ``read_mf_header``."""
    nk, nb = 1, 8
    occ = np.zeros((1, nk, nb), dtype=np.float64)
    occ[0, 0, :4] = 1.0
    el = np.linspace(-2.0, 2.0, nb, dtype=np.float64).reshape(1, nk, nb)
    avec = np.eye(3, dtype=np.float64) * 5.0
    bvec = np.eye(3, dtype=np.float64) * (2.0 * np.pi / 5.0)
    with h5py.File(path, "w") as f:
        g = f.create_group("mf_header")
        g["versionnumber"] = np.int32(1)
        g["flavor"] = np.int32(2)
        kp = g.create_group("kpoints")
        kp["nspin"] = np.int32(1)
        kp["nspinor"] = np.int32(nspinor)
        kp["nrk"] = np.int32(nk)
        kp["mnband"] = np.int32(nb)
        kp["ngkmax"] = np.int32(1)
        kp["ecutwfc"] = np.float64(10.0)
        kp["kgrid"] = np.asarray([1, 1, 1], dtype=np.int32)
        kp["shift"] = np.zeros(3, dtype=np.float64)
        kp["ngk"] = np.asarray([1], dtype=np.int32)
        kp["ifmin"] = np.asarray([[1]], dtype=np.int32)
        kp["ifmax"] = np.asarray([[4]], dtype=np.int32)
        kp["w"] = np.asarray([1.0], dtype=np.float64)
        kp["rk"] = np.zeros((nk, 3), dtype=np.float64)
        kp["el"] = el
        kp["occ"] = occ
        gs = g.create_group("gspace")
        gs["ng"] = np.int32(1)
        gs["ecutrho"] = np.float64(40.0)
        gs["FFTgrid"] = np.asarray(fft_grid, dtype=np.int32)
        sy = g.create_group("symmetry")
        sy["ntran"] = np.int32(1)
        sy["cell_symmetry"] = np.int32(0)
        mtrx = np.zeros((48, 3, 3), dtype=np.int32)
        mtrx[0] = np.eye(3, dtype=np.int32)
        sy["mtrx"] = mtrx
        sy["tnp"] = np.zeros((48, 3), dtype=np.float64)
        cr = g.create_group("crystal")
        cr["celvol"] = np.float64(125.0)
        cr["recvol"] = np.float64((2.0 * np.pi) ** 3 / 125.0)
        cr["alat"] = np.float64(5.0)
        cr["blat"] = np.float64(2.0 * np.pi / 5.0)
        cr["nat"] = np.int32(1)
        cr["avec"] = avec
        cr["bvec"] = bvec
        cr["adot"] = avec @ avec.T
        cr["bdot"] = bvec @ bvec.T
        cr["atyp"] = np.asarray([14], dtype=np.int32)
        cr["apos"] = np.zeros((1, 3), dtype=np.float64)


def _trigonal_sym():
    """Hexagonal/trigonal C3-about-z SymMaps whose current basis is circular."""
    from symmetry_maps import SymMaps

    a1 = np.array([1.0, 0.0, 0.0])
    a2 = np.array([-0.5, 0.5 * np.sqrt(3.0), 0.0])
    a3 = np.array([0.0, 0.0, 1.5])
    avec = np.stack([a1, a2, a3], axis=0)
    bvec = np.linalg.inv(avec).T
    c3 = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], dtype=np.int32)
    mats = np.asarray([np.eye(3, dtype=np.int32), c3, c3 @ c3], dtype=np.int32)
    wfn_stub = SimpleNamespace(
        kgrid=np.asarray([1, 1, 1], dtype=np.int32),
        shift=np.zeros(3, dtype=np.float64),
        kpoints=np.zeros((1, 3), dtype=np.float64),
        nkpts=1,
        ntran=3,
        sym_matrices=mats,
        translations=np.zeros((3, 3), dtype=np.float64),
        trs_holds=True,
        avec=avec,
        bvec=bvec,
        nspinor=2,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return SymMaps(wfn_stub)


def _cpu_mesh():
    import jax
    from jax.sharding import Mesh

    jax.config.update("jax_enable_x64", True)
    devices = jax.devices("cpu")
    if len(devices) < 4:
        return Mesh(np.asarray(devices[:1]).reshape(1, 1), ("x", "y"))
    return Mesh(np.asarray(devices[:4]).reshape(2, 2), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. P0-1: lxkit.deck_doctor accepts off-box bispinor decks & validates
#          centroids_file_current
# ---------------------------------------------------------------------------

def test_deck_doctor_accepts_offbox_bispinor_and_validates_current_centroids(
    tmp_path, capsys
):
    from file_io.centroids import write_centroid_file
    from lxkit.deck_doctor import DeckDoctorError, inspect_deck

    fft_grid = (8, 8, 8)
    off_box_c = (24, 24, 24)
    off_box_t = (32, 32, 32)

    wfn_path = tmp_path / "WFN.h5"
    kin_path = tmp_path / "kin_ion.h5"
    cent_c = tmp_path / "centroids_charge.txt"
    cent_t = tmp_path / "centroids_current.txt"
    deck_path = tmp_path / "cohsex.in"

    _write_minimal_wfn_h5(wfn_path, fft_grid=fft_grid, nspinor=2)
    kin_path.write_bytes(b"")
    rows_c = np.asarray([[0, 0, 0], [1, 2, 3], [5, 7, 11], [13, 17, 19]], dtype=np.int64)
    rows_t = np.asarray([[0, 0, 0], [3, 5, 7], [11, 13, 17], [19, 23, 29]], dtype=np.int64)
    write_centroid_file(str(cent_c), rows_c, off_box_c, fft_grid, header="off-box charge")
    write_centroid_file(str(cent_t), rows_t, off_box_t, fft_grid, header="off-box current")

    deck_path.write_text(
        "\n".join([
            "[cohsex]",
            f"wfn_file = {wfn_path.name}",
            f"centroids_file = {cent_c.name}",
            f"centroids_file_current = {cent_t.name}",
            f"kin_ion_file = {kin_path.name}",
            "sys_dim = 3",
            "bispinor = true",
            "bispinor_gw = bare_transverse",
            "head_correction = off",
            "compute_mode = tangential",
            "nval = 2",
            "ncond = 2",
            "number_bands = 8",
            "write_restart_tensors = false",
        ]) + "\n",
        encoding="utf-8",
    )

    args = SimpleNamespace(
        deck=str(deck_path),
        source_root=str(REPO_ROOT),
        nodes=1,
        gpus_per_node=4,
        ranks=4,
        site_gpus_per_node=4,
        gpu=False,
    )

    # Valid off-box bispinor deck passes without raising refuse_lattice_rows
    inspect_deck(args)
    out = capsys.readouterr().out
    assert "DECK_DOCTOR_OK" in out
    assert "role='current centroids'" in out

    # Malformed centroids_file_current (declared lattice mismatch in row) is refused clearly
    cent_t.write_text(
        "# centroid lattice: 32 32 32\n"
        "1/32 2/32 3/16\n",
        encoding="utf-8",
    )
    with pytest.raises(DeckDoctorError) as exc_bad:
        inspect_deck(args)
    assert exc_bad.value.rule == "LX-DECK-CURRENT-CENTROIDS"
    assert "centroids_file_current" in exc_bad.value.got

    # Missing centroids_file_current is refused before opening it
    cent_t.unlink()
    with pytest.raises(DeckDoctorError) as exc_miss:
        inspect_deck(args)
    assert exc_miss.value.rule == "LX-DECK-INPUT-MISSING"
    assert "current centroids" in exc_miss.value.got


# ---------------------------------------------------------------------------
# 2. P0-2: meta.current_basis_rows populated on bispinor restart = true
# ---------------------------------------------------------------------------

def test_meta_current_basis_rows_populated_on_bispinor_restart(monkeypatch, tmp_path):
    from common.centroid_basis import PackedCentroidBasis
    from gw import gw_init
    from gw.photon_direct_head import cartesian_gamma_rows
    from symmetry_maps import CIRCULAR_CURRENT_ROWS, select_current_basis

    sym = _trigonal_sym()
    basis_name, expected_rows = select_current_basis(sym)
    assert basis_name == "circular"
    assert expected_rows is not None
    np.testing.assert_allclose(expected_rows, CIRCULAR_CURRENT_ROWS)

    mesh = _cpu_mesh()
    fft_grid = (4, 4, 4)
    rows = np.asarray([[0, 0, 0]], dtype=np.int32)
    wfn_stub = SimpleNamespace(
        nelec=4,
        nbands=8,
        nkpts=1,
        nspin=1,
        nspinor=2,
        fft_grid=fft_grid,
        kgrid=np.asarray([1, 1, 1], dtype=np.int32),
        avec=np.eye(3),
        bvec=np.eye(3),
        cell_volume=1.0,
        ecutwfc=10.0,
        ecutrho=40.0,
        energies=np.linspace(-2.0, 2.0, 8).reshape(1, 1, 8),
        occs=np.array([[[1., 1., 1., 1., 0., 0., 0., 0.]]]),
        ifmax=np.array([[4]]),
        symmetry=lambda: sym,
    )

    # (a) prepare_band_metadata sets meta.current_basis_rows when config.bispinor=True
    cfg_meta = SimpleNamespace(
        bispinor=True,
        bispinor_gw="full_tangential",
        bispinor_transverse_exchange=True,
        bispinor_transverse_exchange_skip_bands=0,
        nval=2,
        ncond=2,
        nband=8,
        sys_dim=3,
        bands=SimpleNamespace(chi=8, sigma=8, split=False, describe=lambda *a: ""),
        compute_mode=SimpleNamespace(is_dynamic=False, value="tangential"),
        head=SimpleNamespace(mc_average_placement="off"),
    )
    monkeypatch.setattr(gw_init, "check_band_sum_degeneracy", lambda *a, **k: None)
    monkeypatch.setattr(gw_init, "check_band_extrapolation_floor", lambda *a, **k: None)
    meta_built, _, _ = gw_init.prepare_band_metadata(
        rows, cfg_meta, mesh, 1, lambda *a: None, sym, wfn_stub, lattice=fft_grid
    )
    assert meta_built.current_basis_rows is not None
    np.testing.assert_allclose(meta_built.current_basis_rows, CIRCULAR_CURRENT_ROWS)

    # (b) _prepare_restart_isdf populates meta.current_basis_rows even if it starts as None,
    #     BEFORE _restart_gamma_vectors runs, so circular->Cartesian rotation works on restart.
    meta_restart = SimpleNamespace(
        nspinor=4,
        n_rmu=1,
        sys_dim=3,
        fft_grid=fft_grid,
        mu_basis=PackedCentroidBasis.build(rows, sym, fft_grid, mesh),
        current_basis_rows=None,
    )
    seen_before_gamma = {}

    import file_io.qp_wfn as qp_wfn
    import gw.restart_q_storage as rqs
    import gw.v_q_bispinor as vqb

    monkeypatch.setattr(
        qp_wfn, "authenticate_restart_qp_state_source_for_wfn", lambda **k: (None, None)
    )
    monkeypatch.setattr(gw_init, "_should_use_lazy_disk_v_restart", lambda *a, **k: False)
    monkeypatch.setattr(gw_init, "_should_return_v_host_spill_restart", lambda *a, **k: False)
    monkeypatch.setattr(
        gw_init,
        "_read_authenticated_restart",
        lambda *a, **k: (SimpleNamespace(bare_lr_channels=None), {"scheme": "s"}, np.zeros((1, 1, 1))),
    )
    monkeypatch.setattr(gw_init, "_restart_charge_basis", lambda *a, **k: ({}, None))
    monkeypatch.setattr(rqs, "clear_bare_lr_channels", lambda: None)
    monkeypatch.setattr(
        gw_init, "_restart_charge_carrier", lambda *a, **k: ("wfns_c", None, None, None)
    )
    monkeypatch.setattr(
        gw_init, "_restart_current_carrier", lambda *a, **k: ("wfns_t", None, meta_restart.mu_basis)
    )
    monkeypatch.setattr(vqb, "forget_resident_bispinor_v", lambda *a, **k: None)

    def _capture_gamma(_to_run, basis_T, cfg, mesh_xy, meta, pg0, tmp_dir):
        seen_before_gamma["rows"] = meta.current_basis_rows
        return (
            np.array([[1.0 + 0.0j]]),
            np.array([[1.0 + 0.0j]]),
            np.array([[0.0 + 0.0j]]),
            np.array([[0.0 + 0.0j]]),
        )

    monkeypatch.setattr(gw_init, "_restart_gamma_vectors", _capture_gamma)
    cfg_restart = SimpleNamespace(
        bispinor=True,
        head=SimpleNamespace(mc_average_placement="off"),
    )
    out = gw_init._prepare_restart_isdf(
        None, (0, 8), lambda arr, *a: arr, SimpleNamespace(b4=8), None,
        rows, cfg_restart, None, mesh, meta_restart, None,
        lambda *a: None, sym, str(tmp_path / "isdf_tensors_1.h5"), str(tmp_path),
        None, wfn_stub,
    )
    photon_g0 = out[7]
    assert seen_before_gamma["rows"] is not None
    np.testing.assert_allclose(seen_before_gamma["rows"], CIRCULAR_CURRENT_ROWS)
    np.testing.assert_allclose(meta_restart.current_basis_rows, CIRCULAR_CURRENT_ROWS)
    # Circular basis couples Cartesian x/y blocks via conj(B[0,0])*B[0,1]*g[1]
    # (whereas a stale current_basis_rows=None leaves off-diagonal block [1][2] as None).
    cart_blocks = cartesian_gamma_rows(photon_g0, meta_restart.current_basis_rows)
    unrotated_blocks = cartesian_gamma_rows(photon_g0, None)
    assert unrotated_blocks[1][2] is None
    assert cart_blocks[1][2] is not None
    B = np.asarray(CIRCULAR_CURRENT_ROWS, dtype=np.complex128)
    np.testing.assert_allclose(cart_blocks[1][1], np.conj(B[0, 0]) * B[0, 0] * photon_g0[1], atol=1e-14)
    np.testing.assert_allclose(cart_blocks[1][2], np.conj(B[0, 0]) * B[0, 1] * photon_g0[1], atol=1e-14)


# ---------------------------------------------------------------------------
# 3. P1-3 & P1-4: tangential_identity, photon_centroid_digests, ResidentBispinorV
# ---------------------------------------------------------------------------

def test_tangential_identity_and_photon_digests_distinguish_offbox_lattices(monkeypatch):
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from file_io.tangential_store import (
        ResidentBankPayload,
        _basis_digest,
        initialize_tangential_bank,
    )
    from gw.photon_layout import PhotonBasisLayout
    from gw.response_bank import compute_photon_bank
    from gw.tangential_screening import tangential_identity
    from symmetry_maps import QirrTables

    mesh = _cpu_mesh()
    rep = NamedSharding(mesh, P())
    fft_grid = (8, 8, 8)
    rows_c = np.asarray([[0, 0, 0], [1, 2, 3]], dtype=np.int32)
    rows_t = np.asarray([[0, 0, 0], [2, 1, 3]], dtype=np.int32)

    wfns = SimpleNamespace(
        enk=jax.device_put(np.array([[-1.0, 1.0]]), rep),
        occ=jax.device_put(np.array([[1.0, 0.0]]), rep),
        slices=SimpleNamespace(b0=0, b4_logical=2),
    )
    monkeypatch.setattr("common.parallel_transport.wfn_fingerprint", lambda _w: "wfn-fp")

    def _mk_basis(rows, lattice):
        return SimpleNamespace(
            canonical_indices=np.asarray(rows, dtype=np.int32),
            lattice=tuple(int(v) for v in lattice),
            n_logical=int(rows.shape[0]),
            n_packed=int(rows.shape[0]),
            mesh_xy=mesh,
        )

    def _mk_meta(lat_c, *, nspinor=2):
        return SimpleNamespace(
            b_id_4_chi_user=2,
            nspinor=nspinor,
            nspinor_wfnfile=2,
            fft_grid=fft_grid,
            nk_tot=1,
            nkx=1,
            nky=1,
            nkz=1,
            mu_basis=_mk_basis(rows_c, lat_c),
            tangential_recipe=dict(recipe_hash="r", gate_hash="g"),
        )

    # Box-lattice identity preserves legacy sha256(int64 rows) byte-for-byte
    legacy_c = hashlib.sha256(np.asarray(rows_c, np.int64).tobytes()).hexdigest()
    id_box = tangential_identity(
        wfns, _mk_meta(fft_grid), label="oneshot", wfn=None, binding=None,
        centroid_indices=rows_c,
    )
    assert id_box["centroids"] == legacy_c
    assert "centroids_transverse" not in id_box

    # Off-box lattice_C changes at identical integer rows yield distinct hashes
    id_off1 = tangential_identity(
        wfns, _mk_meta((16, 16, 16)), label="oneshot", wfn=None, binding=None,
        centroid_indices=rows_c,
    )
    id_off2 = tangential_identity(
        wfns, _mk_meta((24, 24, 24)), label="oneshot", wfn=None, binding=None,
        centroid_indices=rows_c,
    )
    assert len({id_box["centroids"], id_off1["centroids"], id_off2["centroids"]}) == 3

    # Transverse mu_bases[1] binds canonical_indices + off-box lattice_T
    b_c_box = _mk_basis(rows_c, fft_grid)
    b_t_box = _mk_basis(rows_t, fft_grid)
    b_t_off1 = _mk_basis(rows_t, (16, 16, 16))
    b_t_off2 = _mk_basis(rows_t, (32, 32, 32))
    legacy_t = hashlib.sha256(np.asarray(rows_t, dtype="<i4").tobytes()).hexdigest()

    id_p_box = tangential_identity(
        wfns, _mk_meta(fft_grid, nspinor=4), label="oneshot", wfn=None, binding=None,
        centroid_indices=rows_c, mu_bases=(b_c_box, b_t_box),
    )
    id_p_off1 = tangential_identity(
        wfns, _mk_meta(fft_grid, nspinor=4), label="oneshot", wfn=None, binding=None,
        centroid_indices=rows_c, mu_bases=(b_c_box, b_t_off1),
    )
    id_p_off2 = tangential_identity(
        wfns, _mk_meta(fft_grid, nspinor=4), label="oneshot", wfn=None, binding=None,
        centroid_indices=rows_c, mu_bases=(b_c_box, b_t_off2),
    )
    assert id_p_box["centroids_transverse"] == legacy_t == _basis_digest(b_t_box, fft_grid)
    assert id_p_off1["centroids_transverse"] == _basis_digest(b_t_off1, fft_grid)
    assert len({
        id_p_box["centroids_transverse"],
        id_p_off1["centroids_transverse"],
        id_p_off2["centroids_transverse"],
    }) == 3

    # initialize_tangential_bank writes _basis_digest into photon_centroid_digests,
    # and compute_photon_bank rejects a mismatched off-box lattice_T at identical rows
    sym_1 = SimpleNamespace(
        trs_allowed=True,
        active_symmetry_rows=np.asarray([0], dtype=np.int32),
        operation_typing_source="unit-test",
        operation_rows=lambda rows_: (
            np.eye(3, dtype=np.int32)[None],
            np.zeros((1, 3), dtype=np.float64),
            np.asarray([0], dtype=np.int8),
        ),
        spinor_action=lambda rows_, nspinor=1: np.ones((1, 1, 1), dtype=np.complex128),
    )
    qt = QirrTables(
        irr_idx_q=np.asarray([0], dtype=np.int32),
        sym_idx_q=np.asarray([0], dtype=np.int32),
        q_irr_frac=np.zeros((1, 3), dtype=np.float64),
        sym_perm=np.arange(2, dtype=np.int32)[None, :],
        L_table=np.zeros((1, 2, 3), dtype=np.int32),
        n_sym_spatial=1,
    )
    tables = dict(qirr=qt, q_irr_full_idx=np.asarray([0], dtype=np.int64), sym=sym_1)
    layout = PhotonBasisLayout.from_centroid_extents(2, 2, mesh)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    meta_p = _mk_meta(fft_grid, nspinor=4)
    meta_p.tangential_capacity = SimpleNamespace(
        live_stages=(),
        geometry=dict(nq=1, nspinor=4, nmu=2, px=px, py=py),
    )
    recipe = {
        "recipe_hash": "r",
        "gate_hash": "g",
        "z_ry": np.array([1.0j], dtype=np.complex128),
        "role": np.array([1], dtype=np.int8),
        "role_codes": {
            "line": 0,
            "imaginary": 1,
            "infinity": 2,
            "held_line": 3,
            "held_imaginary": 4,
        },
        "distinct_id": np.array([0], dtype=np.int64),
        "held": np.array([False], dtype=np.bool_),
        "support_pair": np.array([[0, 0]], dtype=np.int64),
        "fit_ids": np.array([0], dtype=np.int64),
        "held_ids": np.array([], dtype=np.int64),
    }
    bank_payload = ResidentBankPayload(
        mesh, carrier=layout.packed_extent, label="resident://photon_bank"
    )
    hdr = initialize_tangential_bank(
        bank_payload,
        meta=meta_p,
        tables=tables,
        recipe=recipe,
        identity=id_p_off1,
        mesh_xy=mesh,
        photon_layout=layout,
        mu_bases=(b_c_box, b_t_off1),
    )
    assert hdr["photon_centroid_digests"] == [
        _basis_digest(b_c_box, fft_grid),
        _basis_digest(b_t_off1, fft_grid),
    ]
    assert hdr["photon_centroid_digests"][0] == hashlib.sha256(
        np.asarray(rows_c, dtype="<i4").tobytes()
    ).hexdigest()
    assert hdr["photon_centroid_digests"][1] != legacy_t

    # compute_photon_bank rejects mismatched off-box lattice_T (identical rows!)
    monkeypatch.setattr(
        "file_io.tangential_store.validate_tangential_bank",
        lambda path, expected_identity, mesh_xy: hdr,
    )
    with pytest.raises(ValueError, match="GATE photon_bank_centroids"):
        compute_photon_bank(
            wfns,
            wfns,
            meta_p,
            SimpleNamespace(),
            mesh_xy=mesh,
            sym=SimpleNamespace(q_irr_full_idx=np.asarray([0])),
            mu_bases=(b_c_box, b_t_off2),
            layout=layout,
            occupation_state=None,
            sample_plan=None,
            bank_io=dict(path=bank_payload, identity=id_p_off1, bispinor_v_q_path="unused"),
        )


def test_screen_tangential_poles_uses_resident_bispinor_v_digest_collectively(
    monkeypatch, tmp_path
):
    import gw.tangential_screening as ts
    from gw.gw_config import ComputeMode, ScreeningDiagrams
    from gw.v_q_bispinor import ResidentBispinorV

    mesh = _cpu_mesh()
    res_v = ResidentBispinorV(
        str(tmp_path / "v_q_bispinor.h5"),
        mesh_xy=mesh,
        kgrid=(1, 1, 1),
        n_rmu_C=2,
        n_rmu_T=2,
        n_q_total=1,
    )
    digest_calls = []

    def _fake_digest():
        digest_calls.append(True)
        return "resident-bispinor-digest-abc123"

    monkeypatch.setattr(res_v, "digest", _fake_digest)

    # Guard: neither rank0_read_payload nor file_content_sha256 may be called for ResidentBispinorV
    def _forbid(*a, **k):
        raise AssertionError("ResidentBispinorV.digest() must run collectively outside rank0_read_payload")

    monkeypatch.setattr("file_io.commit_state.rank0_read_payload", _forbid)
    monkeypatch.setattr("file_io.tagged_arrays.file_content_sha256", _forbid)

    captured = {}

    class _StopAfterIdentity(RuntimeError):
        pass

    def _capture_identity(*args, **kwargs):
        captured.update(kwargs)
        raise _StopAfterIdentity()

    monkeypatch.setattr(ts, "tangential_identity", _capture_identity)

    b0 = SimpleNamespace(n_logical=2, n_packed=2, canonical_indices=np.zeros((2, 3), np.int32), lattice=(4, 4, 4))
    b1 = SimpleNamespace(n_logical=2, n_packed=2, canonical_indices=np.zeros((2, 3), np.int32), lattice=(8, 8, 8))
    cfg = SimpleNamespace(
        bispinor=True,
        bispinor_gw="full_tangential",
        compute_mode=ComputeMode.TANGENTIAL,
        sigma=SimpleNamespace(w_model="tangential"),
        screening=SimpleNamespace(diagrams=ScreeningDiagrams.W_RPA),
        debug=SimpleNamespace(write_w=False),
        write_poles=False,
        restart=False,
    )
    meta = SimpleNamespace(
        nspinor=4,
        tangential_recipe={},
        tangential_capacity=SimpleNamespace(live_stages=()),
    )
    with pytest.raises(_StopAfterIdentity):
        ts.screen_tangential_poles(
            SimpleNamespace(), None, meta, cfg,
            mesh_xy=mesh, sym=SimpleNamespace(trs_allowed=True),
            centroid_indices=np.zeros((2, 3), np.int32),
            run_dir=str(tmp_path), label="oneshot", wfn=None,
            wfn_fingerprint_binding=None, tensors_filename=None,
            occupation_state=None, print_fn=lambda *a: None,
            wfns_transverse=SimpleNamespace(),
            bispinor_v_q_path=res_v,
            mu_bases=(b0, b1),
        )
    assert digest_calls == [True]
    assert captured["v_bispinor_sha256"] == "resident-bispinor-digest-abc123"
    assert captured["mu_bases"] == (b0, b1)


# ---------------------------------------------------------------------------
# 4. P2-6: response_bank.photon_bare_operator & sigma_x_bispinor._packed_key
#          distinguish basis.lattice
# ---------------------------------------------------------------------------

def test_inprocess_bispinor_v_cache_keys_distinguish_basis_lattice(monkeypatch, tmp_path):
    import gw.response_bank as rb
    from gw.sigma_x_bispinor import _packed_key
    from gw.v_q_bispinor import ResidentBispinorV

    mesh = _cpu_mesh()
    res_v = ResidentBispinorV(
        str(tmp_path / "v_q_bispinor.h5"),
        mesh_xy=mesh,
        kgrid=(1, 1, 1),
        n_rmu_C=2,
        n_rmu_T=2,
        n_q_total=1,
    )
    rows = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.int32)
    plan = SimpleNamespace(
        sym_perm=np.arange(2, dtype=np.int32)[None, :],
        L_table=np.zeros((1, 2, 3), dtype=np.int32),
        sym=SimpleNamespace(q_irr_full_idx=np.asarray([0], dtype=np.int64)),
    )
    layout = SimpleNamespace(packed_extent=8)

    b_lat1 = SimpleNamespace(canonical_indices=rows, lattice=(8, 8, 8), n_packed=2)
    b_lat2 = SimpleNamespace(canonical_indices=rows, lattice=(16, 16, 16), n_packed=2)

    # (a) sigma_x_bispinor._packed_key
    assert _packed_key(res_v, plan, b_lat1, layout, mesh) != _packed_key(
        res_v, plan, b_lat2, layout, mesh
    )
    # Identical lattice hits same key
    b_lat1_copy = SimpleNamespace(canonical_indices=rows.copy(), lattice=(8, 8, 8), n_packed=2)
    assert _packed_key(res_v, plan, b_lat1, layout, mesh) == _packed_key(
        res_v, plan, b_lat1_copy, layout, mesh
    )

    # (b) response_bank.photon_bare_operator cache key
    monkeypatch.setattr(rb, "_PHOTON_V_HOST", {})
    read_calls = []

    class _FakeArray:
        addressable_shards = ()

    def _fake_read(path, plans, mu_bases, layout_, mesh_xy_):
        read_calls.append(tuple(b.lattice for b in mu_bases))
        return _FakeArray()

    monkeypatch.setattr(rb, "_read_photon_bare_operator", _fake_read)
    monkeypatch.setattr("common.collectives.spill_to_host", lambda v, **_k: ("spilled", v))
    monkeypatch.setattr("common.collectives.restore_from_host", lambda h: h[1])
    monkeypatch.setattr("common.gpu_utils.record_host_hold", lambda *a, **k: None)

    wfns = SimpleNamespace(green_parent=SimpleNamespace(plan=plan))
    rb.photon_bare_operator(
        wfns, wfns, None, path=res_v, mu_bases=(b_lat1, b_lat1), layout="L", mesh_xy=mesh
    )
    rb.photon_bare_operator(
        wfns, wfns, None, path=res_v, mu_bases=(b_lat1_copy, b_lat1_copy), layout="L", mesh_xy=mesh
    )
    rb.photon_bare_operator(
        wfns, wfns, None, path=res_v, mu_bases=(b_lat1, b_lat2), layout="L", mesh_xy=mesh
    )
    rb.photon_bare_operator(
        wfns, wfns, None, path=res_v, mu_bases=(b_lat2, b_lat2), layout="L", mesh_xy=mesh
    )
    assert read_calls == [
        ((8, 8, 8), (8, 8, 8)),
        ((8, 8, 8), (16, 16, 16)),
        ((16, 16, 16), (16, 16, 16)),
    ]


# ---------------------------------------------------------------------------
# 5. P1-5: downfold_run passes bispinor_lift=LARGE_BLOCK_LIFT when ns == 4
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ns_val,expected_lift", [(4, "large_block"), (2, None)])
def test_downfold_run_overlap_passes_bispinor_lift_for_ns4(
    monkeypatch, tmp_path, ns_val, expected_lift
):
    import common.bispinor_init as bi
    import common.psi_G_store as psi_store
    import gw.downfold_run as dr
    import wfn_loader

    mesh = _cpu_mesh()
    fft_grid = (4, 4, 4)
    idx_l = np.asarray([[0, 0, 0], [1, 0, 0]], dtype=np.int32)
    idx_s = np.asarray([[0, 0, 0]], dtype=np.int32)

    class _StopAtLoadPsiS(RuntimeError):
        pass

    captured = {}

    def _spy_load_parent_psi_G(**kwargs):
        captured.update(kwargs)
        raise _StopAtLoadPsiS()

    monkeypatch.setattr(psi_store, "load_parent_psi_G", _spy_load_parent_psi_G)

    class _FakeWfn:
        fft_grid = (4, 4, 4)
        nbands = 4
        nkpts = 1
        nspinor = 2
        ngkmax = 1
        nelec = 2

        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def symmetry(self):
            return SimpleNamespace(
                nk_tot=1,
                nk_red=1,
                parent_k_domain="ibz",
                sym_matrices=np.eye(3, dtype=np.int32)[None],
                translations=np.zeros((1, 3), dtype=np.float64),
                trivial_view=lambda: self.symmetry(),
            )

        def kvecs(self, k="ibz"):
            return np.zeros((1, 3), dtype=np.float64)

    monkeypatch.setattr(wfn_loader, "WfnLoader", _FakeWfn)
    monkeypatch.setattr(dr, "resolve_restart_file", lambda p, **_k: str(tmp_path / "src.h5"))
    monkeypatch.setattr("common.gpu_utils.device_budget_bytes", lambda: 1 << 30)
    monkeypatch.setattr(
        "gw.gw_config.LorraxConfig.from_input_file",
        lambda path, *a, **k: SimpleNamespace(
            paths=SimpleNamespace(
                wfn_file=str(tmp_path / "WFN.h5"),
                centroids_file=str(tmp_path / "parent.txt"),
            )
        ),
    )

    dr._load_deps()
    monkeypatch.setattr(dr, "_load_deps", lambda: None)
    monkeypatch.setattr(
        dr, "rank0_read_payload", lambda path, *, stage, read, mesh=None: read()
    )
    monkeypatch.setattr(
        dr, "rank0_transaction", lambda path, *, stage, write, mesh=None: write()
    )
    monkeypatch.setattr(
        dr,
        "read_downfold_geometry",
        lambda src, **_k: {
            "fft_grid": np.asarray(fft_grid, dtype=np.int32),
            "kgrid": np.asarray([1, 1, 1], dtype=np.int32),
            "nk_parent": 1,
            "nb": 4,
            "nspinor": ns_val,
            "n_rmu_logical": 2,
            "nq_disk": 1,
            "parent_k_rows": np.asarray([0], dtype=np.int64),
            "v_q_storage": "full_bz",
            "qp_state_source": None,
            "coulomb_policy": None,
            "band_window": (0, 4, 2),
            "centroids_charge_md5": None,
        },
    )
    monkeypatch.setattr(
        dr,
        "read_raw_parent_psi_slice",
        lambda *a, **k: SimpleNamespace(shape=(1, 4, ns_val, 2), delete=lambda: None),
    )
    monkeypatch.setattr(dr, "_centroid_table_md5", lambda *a, **k: "md5")
    monkeypatch.setattr(
        dr,
        "BandWindow",
        lambda left, right: SimpleNamespace(
            left=left, right=right, validate=lambda _nb: None, describe=lambda: "win"
        ),
    )
    monkeypatch.setattr(dr, "SelectionReport", lambda **k: SimpleNamespace(**k))
    monkeypatch.setattr(dr, "_consume_consolidated_orbits", lambda *a, **k: None)
    monkeypatch.setattr(
        dr, "_resolve_parent_centroid_path", lambda *a, **k: str(tmp_path / "parent.txt")
    )
    monkeypatch.setattr(
        dr,
        "_load_centroid_basis_rank0",
        lambda path, fg, sym, mesh=None, **_k: SimpleNamespace(
            centroid_indices=(idx_s if "small" in str(path) else idx_l),
            lattice=fft_grid,
            orbit_closed=True,
            n_rmu=(1 if "small" in str(path) else 2),
        ),
    )
    monkeypatch.setattr(
        "common.centroid_basis.PackedCentroidBasis.build",
        lambda idx, sym, lat, m: SimpleNamespace(
            layout=SimpleNamespace(is_identity=True),
            pack_axis=lambda arr, axis: arr,
            n_logical=len(idx),
            n_packed=len(idx),
            lattice=tuple(int(v) for v in lat),
        ),
    )
    monkeypatch.setattr(
        "gw.centroid_k_unfold.build_centroid_k_unfold_plan",
        lambda *a, **k: SimpleNamespace(parent_full_rows=np.asarray([0], dtype=np.int64)),
    )

    cfg = SimpleNamespace(
        source_restart=str(tmp_path / "src.h5"),
        output_restart=str(tmp_path / "out"),
        parent_input_file=str(tmp_path / "cohsex.in"),
        centroids_file_small=str(tmp_path / "small.txt"),
        mode="overlap",
        memory_per_device_gb=0.0,
        band_range_left=(0, 4),
        band_range_right=(0, 4),
        mu_small=1,
        downfold_rcond=1e-6,
        downfold_tolerance_mev=5.0,
        report_residual=False,
        write_zeta_small=False,
    )

    with pytest.raises(_StopAtLoadPsiS):
        dr.run_downfold(cfg, mesh, print_fn=lambda *a: None)

    assert captured["bispinor"] is (ns_val == 4)
    assert captured["bispinor_lift"] == expected_lift
    if ns_val == 4:
        assert captured["bispinor_lift"] == bi.LARGE_BLOCK_LIFT


# ---------------------------------------------------------------------------
# 6. P2-7: gw_init_vcoul._compute_photon_vq avoids serial ZetaLoader open
#          without mesh=mesh_xy and validates zt.n_rmu_disk consistency
# ---------------------------------------------------------------------------

def test_compute_photon_vq_avoids_serial_zetaloader_and_checks_n_rmu_disk(
    monkeypatch, tmp_path
):
    from file_io.centroids import write_centroid_file
    from gw import gw_init_vcoul as vq
    from gw import v_q_bispinor as vqb

    mesh = _cpu_mesh()
    fft_grid = (4, 4, 4)
    lat_t = (12, 12, 12)
    cent_t = tmp_path / "cent_T.txt"
    rows_t = np.asarray([[0, 0, 0], [1, 2, 3], [4, 5, 6]], dtype=np.int64)
    write_centroid_file(str(cent_t), rows_t, lat_t, fft_grid, header="off-box T")

    opened_calls = []

    class _FakeZetaLoader:
        def __init__(self, path, mesh=None, centroid_lattice=None, **_k):
            opened_calls.append((path, mesh, centroid_lattice))
            self.n_rmu_disk = 99 if "bad" in str(path) else 3

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(vq, "ZetaLoader", _FakeZetaLoader)
    monkeypatch.setattr(vq, "_bispinor_tt_head", lambda cfg: "off")
    monkeypatch.setattr(vq, "_bispinor_v_policy", lambda cfg, meta: {})

    class _StopAtCompute(RuntimeError):
        pass

    def _spy_compute(**kwargs):
        raise _StopAtCompute(kwargs["n_rmu_T"])

    monkeypatch.setattr(vqb, "compute_V_q_bispinor_g_flat_to_h5", _spy_compute)

    cfg = SimpleNamespace(
        paths=SimpleNamespace(centroids_file_current=str(cent_t)),
        memory=SimpleNamespace(vq_g_chunk_size=0),
        head=SimpleNamespace(mc_average_vcoul_body=False),
    )
    meta = SimpleNamespace(
        fft_grid=fft_grid,
        n_rmu=2,
        kgrid=(1, 1, 1),
        cell_volume=1.0,
        sys_dim=3,
        mu_basis=SimpleNamespace(lattice=fft_grid),
        current_basis_rows=None,
    )
    wfn = SimpleNamespace(bdot=np.eye(3))

    # Matching zt.n_rmu_disk: every ZetaLoader call receives mesh=mesh (no serial open!)
    with pytest.raises(_StopAtCompute) as exc_ok:
        vq._compute_photon_vq(
            np.eye(3), np.zeros((2, 3), np.int32), cfg, mesh, meta,
            lambda *a: None, SimpleNamespace(), 10.0, wfn,
            ("z1.h5", "z2.h5", "z3.h5"), str(tmp_path), "zC.h5",
        )
    assert exc_ok.value.args[0] == 3
    assert len(opened_calls) == 4
    assert all(m is mesh for _, m, _ in opened_calls)
    assert opened_calls[1][2] == lat_t

    # Mismatched zt1.n_rmu_disk raises ValueError clearly
    with pytest.raises(ValueError, match="n_rmu_disk=99.*expected n_rmu_T=3"):
        vq._compute_photon_vq(
            np.eye(3), np.zeros((2, 3), np.int32), cfg, mesh, meta,
            lambda *a: None, SimpleNamespace(), 10.0, wfn,
            ("bad_z1.h5", "z2.h5", "z3.h5"), str(tmp_path), "zC.h5",
        )


# ---------------------------------------------------------------------------
# 7. P2-8: qgrid_symmetry & BispinorVqReader._authenticate lockstep closure tol
# ---------------------------------------------------------------------------

def test_qgrid_symmetry_and_bispinor_v_reader_use_lattice_scaled_closure_tol(monkeypatch):
    from file_io.restart_bundle import BispinorVqReader
    from gw.qgrid_symmetry import resolve_qgrid_symmetry_tables
    from symmetry_maps import CLOSURE_TOL_DEFAULT, SymMaps

    fine_lattice = (483840, 483840, 483840)
    expected_tol = min(CLOSURE_TOL_DEFAULT, 0.25 / float(max(fine_lattice)))
    assert expected_tol < CLOSURE_TOL_DEFAULT

    mats = np.asarray([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)], dtype=np.int32)
    wfn_stub = SimpleNamespace(
        kgrid=np.asarray([4, 1, 1], dtype=np.int32),
        shift=np.zeros(3, dtype=np.float64),
        kpoints=np.asarray([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64),
        nkpts=3,
        ntran=2,
        sym_matrices=mats,
        translations=np.zeros((2, 3), dtype=np.float64),
        trs_holds=True,
        avec=np.eye(3),
        bvec=np.eye(3),
        nspinor=1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sym = SymMaps(wfn_stub)

    # Exact inversion-closed pair on M=483840 passes with scaled tol
    closed_rows = np.asarray([[10, 0, 0], [483830, 0, 0]], dtype=np.int32)
    res_ok = resolve_qgrid_symmetry_tables(
        sym=sym, centroid_indices=closed_rows, lattice=fine_lattice,
        context="unit-closed", announce_fallback=False,
    )
    assert res_ok.use_ibz is True
    assert res_ok.verdict.tol == pytest.approx(expected_tol)

    # Shifted by 1 lattice step: residual = 1/483840 ~ 2.07e-6 < CLOSURE_TOL_DEFAULT (1e-5),
    # so only lattice-scaled tol catches it!
    broken_rows = np.asarray([[10, 0, 0], [483831, 0, 0]], dtype=np.int32)
    res_bad = resolve_qgrid_symmetry_tables(
        sym=sym, centroid_indices=broken_rows, lattice=fine_lattice,
        context="unit-broken", announce_fallback=False,
    )
    assert res_bad.use_ibz is False
    assert res_bad.verdict.tol == pytest.approx(expected_tol)

    # BispinorVqReader._authenticate calls verify_centroid_orbit_closure with exact same tol
    seen_tols = []
    import symmetry_maps as sm

    orig_verify = sm.verify_centroid_orbit_closure

    def _spy_verify(*args, **kwargs):
        seen_tols.append(kwargs.get("tol"))
        return orig_verify(*args, **kwargs)

    monkeypatch.setattr(sm, "verify_centroid_orbit_closure", _spy_verify)
    reader = object.__new__(BispinorVqReader)
    reader.kgrid = (4, 1, 1)
    reader._mu_bases = (
        SimpleNamespace(
            canonical_indices=closed_rows,
            lattice=fine_lattice,
            pack_tables=lambda p, l: (p, l),
        ),
    )
    reader.q_headers = {0: SimpleNamespace(centroid_hash="mismatch-on-purpose")}
    reader.q_tables = {}
    plan = SimpleNamespace(
        sym=sym,
        n_sym_spatial=2,
        spatial_ops=mats,
        translations=np.zeros((2, 3), dtype=np.float64),
    )
    with pytest.raises(ValueError, match="Photon V centroid set differs"):
        reader._authenticate((plan,))
    assert seen_tols == [pytest.approx(expected_tol)]


# ---------------------------------------------------------------------------
# 8. Nits in gw_init: rank0_read_payload probe, lattice error message, no
#    throwaway PackedCentroidBasis in _transverse_centroid_identity
# ---------------------------------------------------------------------------

def test_gw_init_nits_probe_rank0_lattice_msg_and_no_throwaway_basis(monkeypatch, tmp_path):
    from file_io.centroids import write_centroid_file
    from file_io.commit_state import _decode_payload, _encode_payload
    from file_io.isdf_header import IsdfHeader, write_isdf_header
    from file_io.wfn_basis import centroid_table_md5
    from gw import gw_init

    # (a) _check_zeta_h5_matches_basis routes probe_zeta_file through rank0_read_payload
    #     with a _encode_payload/_decode_payload-compatible dict and mentions lattice on overflow.
    zeta_h5 = tmp_path / "zeta_q.h5"
    big_rows = np.asarray([[0, 0, 0], [10, 10, 10]], dtype=np.int32)
    write_isdf_header(
        str(zeta_h5),
        IsdfHeader.build(
            r_mu_fft_idx=big_rows,
            fft_grid=(16, 16, 16),
            lattice=(16, 16, 16),
            density="scalar",
            vertex_mu_L=0,
        ),
        mode="w",
    )

    stages_seen = []

    def _roundtrip_r0(path, *, stage, read, mesh=None):
        stages_seen.append(stage)
        return _decode_payload(_encode_payload(read()))

    monkeypatch.setattr("file_io.commit_state.rank0_read_payload", _roundtrip_r0)
    with pytest.raises(ValueError, match="different centroid lattice/FFT grid.*lattice is"):
        gw_init._check_zeta_h5_matches_basis(
            str(zeta_h5), n_rmu=2, fft_grid=(8, 8, 8), lattice=(8, 8, 8), mesh=None
        )
    assert stages_seen == ["zeta_guard.exists", "zeta_guard.probe"]

    # (b) _transverse_centroid_identity reads lattice_T directly without PackedCentroidBasis.build
    fft_grid = (4, 4, 4)
    lat_t = (16, 16, 16)
    rows_t = np.asarray([[0, 0, 0], [3, 5, 7]], dtype=np.int64)
    cent_t = tmp_path / "cent_T.txt"
    write_centroid_file(str(cent_t), rows_t, lat_t, fft_grid, header="off-box T")

    monkeypatch.setattr(
        "common.centroid_basis.PackedCentroidBasis.build",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not build PackedCentroidBasis")),
    )
    cfg = SimpleNamespace(
        bispinor=True,
        paths=SimpleNamespace(centroids_file_current=str(cent_t)),
    )
    meta = SimpleNamespace(fft_grid=fft_grid)
    got = gw_init._transverse_centroid_identity(cfg, meta, sym=object(), mesh_xy=object())
    assert got == {
        "n_rmu": 2,
        "centroids_md5": centroid_table_md5(rows_t, lat_t, fft_grid),
        "solver_kind": "lu",
    }
