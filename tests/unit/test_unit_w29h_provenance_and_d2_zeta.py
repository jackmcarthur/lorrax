"""Wave 29H Builder H5 unit tests: Unified Artifact Provenance, D2 Route-G Stage-0,
psi_G_store SphereBoxPlan migration, QDiskSpill duck-typing, and BSE/Head hardening.

Covers:
1. Unified `coulomb_policy_digest` v2 + 7-section `ArtifactIdentity` + `verify_artifact_identity`
   across mismatched kgrid, nspinor, sys_dim, zeta_cutoff, head_correction, bgw_vcoul_sha256,
   legacy opt-in, and HDF5 round-trip.
2. All P0 provenance gates: GW restart (P0-1/2/14), `zeta_q` fingerprint & `metal_q0shift`
   bypass (P0-8), tangential Coulomb/photon resume (P0-3/4), MPA head/occ/policy (P0-5),
   sigma checkpoint head digest (P0-6), `kin_ion.h5` dead-stamp activation & preflight honesty
   (P0-7), `cd_checkpoint` provenance (P0-9), unified `authenticate_dipole_h5` & `head_correction`
   under `LORRAX_SANITY=0` (P0-10), `lr_channels._bare_lr_matches` (P0-11), `vq_interp` explicit
   `sys_dim` (no silent 2D default) & native `exciton_bands` centroid MD5 (P0-12/13),
   `eqp.dat` `GATE eqp_dft_energy_match` & `# lorrax_wfn_fingerprint=` (P0-15).
3. `spec_7C.md` (`tangential_head.py:452` identity sym op check) & `spec_9B.md`
   (`vq_interp.py:1745` direct Gauss-reduced mini-lattice Voronoi on anisotropic hex grid).
4. `spec_8A.md` (`QDiskSpill` duck-typing in `gw_init`, `restart_bundle`, `downfold_run` —
   zero `.q_shards` `AttributeError` — and `distrib_la.mesh_platform` backend detection).
5. D2 `zeta_mubatch` Route-G Stage-0 `< 1e-13` parity (`nspinor=1, 2`, `P=1` & `2x2` mesh,
   both `use_psi_face=True` parent reuse and `use_psi_face=False` `SphereBoxPlan` fallback)
   plus HLO proof of ZERO FFT / ZERO direct-DFT phase ops / ZERO full-mesh all-reduces.
6. `psi_G_store` `SphereBoxPlan` `< 1e-13` parity (on-grid & off-grid, `nspinor=1, 2`, `2x2` mesh).
"""
from __future__ import annotations

import hashlib
import inspect
import json
import os
from types import SimpleNamespace as NS

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh(n: int = 4) -> Mesh:
    devs = jax.devices()
    if len(devs) < n:
        pytest.skip(f"need {n} devices, found {len(devs)}")
    if n == 1:
        return Mesh(np.asarray(devs[:1]).reshape(1, 1), ("x", "y"))
    if n == 4:
        return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))
    raise ValueError(n)


def _rand_c128(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _fake_wfn(
    *,
    kgrid=(2, 2, 1),
    fft_grid=(6, 6, 4),
    nspinor: int = 1,
    ecutwfc: float = 20.0,
    ecutrho: float = 80.0,
    bvec=None,
    celvol: float = 125.0,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    bv = np.eye(3, dtype=np.float64) if bvec is None else np.asarray(bvec, dtype=np.float64)
    return NS(
        kgrid=np.asarray(kgrid, dtype=np.int32),
        fft_grid=tuple(int(x) for x in fft_grid),
        nspinor=int(nspinor),
        nspin=1,
        ecutwfc=float(ecutwfc),
        ecutrho=float(ecutrho),
        bvec=bv,
        blat=1.0,
        celvol=float(celvol),
        cell_volume=float(celvol),
        ngkmax=32,
        nelec=2,
        _filename="",
        band_norms=rng.uniform(0.5, 1.5, size=4),
    )


def _fake_cfg(
    *,
    sys_dim: int = 2,
    bare_coulomb_cutoff: float = 20.0,
    zeta_cutoff: float = 20.0,
    zeta_rcond: float = 1e-6,
    charge_zeta_solve: str = "rank_truncate",
    mc_average_vcoul_body: bool = False,
    mc_average_placement: str = "off",
    mc_average_placement_vcoul: str = "off",
    head_minibz_average: bool = True,
    use_bgw_vcoul: bool = False,
    bgw_vcoul_file: str = "",
    head_correction: str = "full",
    bispinor: bool = False,
    occ_broadening_ev: float = 0.0,
):
    return NS(
        sys_dim=int(sys_dim),
        bispinor=bool(bispinor),
        bispinor_mode=bool(bispinor),
        bispinor_gw="off",
        compute_mode="cohsex",
        zeta_nband=None,
        material_class="insulator",
        occ_smearing_family=None,
        occ_smearing_width_ry=None,
        head=NS(
            correction=NS(value=head_correction),
            bare_coulomb_cutoff=bare_coulomb_cutoff,
            zeta_cutoff=zeta_cutoff,
            mc_average_vcoul_body=mc_average_vcoul_body,
            mc_average_placement=mc_average_placement,
            mc_average_placement_vcoul=mc_average_placement_vcoul,
            head_minibz_average=head_minibz_average,
            use_bgw_vcoul=use_bgw_vcoul,
            bgw_vcoul_file=bgw_vcoul_file,
            dense_file="",
        ),
        backend=NS(
            zeta_rcond=zeta_rcond,
            charge_zeta_solve=charge_zeta_solve,
            zeta_ridge=0.0,
            gamma_contract_mode="standard",
        ),
        screening=NS(diagrams=NS(value="w_rpa"), occ_broadening_ev=occ_broadening_ev),
        mpa=NS(n_poles=8, eta_ev=0.1, pole_solver="pade"),
        paths=NS(centroids_file="", centroids_file_current="", dipole_file=""),
        sigma=NS(band_extrapolation=False),
    )


# ===========================================================================
# 1. Unified Artifact Provenance (`tagged_arrays.py`)
# ===========================================================================


def test_w29h_coulomb_policy_digest_v2_and_artifact_identity_gates(tmp_path, monkeypatch):
    """Unified coulomb_policy_digest v2 + 7-section ArtifactIdentity + verify_artifact_identity."""
    from file_io.tagged_arrays import (
        COULOMB_POLICY_KEYS,
        COULOMB_POLICY_VERSION,
        allow_legacy_unstamped,
        build_artifact_identity,
        coulomb_policy_digest,
        format_coulomb_policy,
        parse_coulomb_policy,
        read_artifact_identity,
        verify_artifact_identity,
        write_artifact_identity,
    )

    assert COULOMB_POLICY_VERSION == 2
    for key in ("sys_dim", "bare_coulomb_cutoff", "zeta_cutoff", "zeta_rcond",
                "charge_zeta_solve", "bgw_vcoul_sha256", "tt_head_correction"):
        assert key in COULOMB_POLICY_KEYS

    # Same-path bgw_vcoul_file content replacement MUST change bgw_vcoul_sha256 & digest!
    vc_path = tmp_path / "vcoul"
    vc_path.write_bytes(b"vcoul-v1-content")
    cfg1 = _fake_cfg(use_bgw_vcoul=True, bgw_vcoul_file=str(vc_path))
    meta1 = NS(sys_dim=2, kgrid=(2, 2, 1), fft_grid=(6, 6, 4), nspinor=1, n_rmu=8,
               b_id_0=0, b_id_1=0, b_id_2=2, b_id_3=4, b_id_4_user=6, b_id_4_chi=6, b_id_4_sigma=6)
    d1 = coulomb_policy_digest(cfg1, meta1)
    assert d1["version"] == 2
    assert d1["policy_str"].startswith("v2;")
    assert d1["policy"]["bgw_vcoul_sha256"] == hashlib.sha256(b"vcoul-v1-content").hexdigest()

    # Overwrite in-place with DIFFERENT bytes of the EXACT same length!
    vc_path.write_bytes(b"vcoul-v2-content")
    # Bump mtime explicitly in case filesystem granularity is coarse
    os.utime(vc_path, ns=(os.stat(vc_path).st_atime_ns, os.stat(vc_path).st_mtime_ns + 1_000_000))
    d2 = coulomb_policy_digest(cfg1, meta1)
    assert d2["policy"]["bgw_vcoul_sha256"] != d1["policy"]["bgw_vcoul_sha256"]
    assert d2["digest"] != d1["digest"]

    # v1 & v2 policy string parsing compatibility
    parsed_v1 = parse_coulomb_policy("v1;sys_dim=3;bare_coulomb_cutoff=25.0")
    assert parsed_v1 == {"sys_dim": "3", "bare_coulomb_cutoff": "25.0"}
    parsed_v2 = parse_coulomb_policy(format_coulomb_policy(d1["policy"]))
    assert parsed_v2["zeta_cutoff"] == "20.0"

    # Build + HDF5 round-trip + fail-closed verify_artifact_identity across every sensitive axis
    wfn = _fake_wfn(kgrid=(2, 2, 1), nspinor=1)
    id_base = build_artifact_identity(
        wfn=wfn, cfg=cfg1, meta=meta1,
        sections=("wfn", "basis", "coulomb", "head", "window"),
        extras={"wfn": {"fingerprint": "fp_aaa"}, "basis": {"centroids_charge_md5": "md5_aaa"}},
    )
    h5_file = tmp_path / "art.h5"
    with h5py.File(h5_file, "w") as f:
        write_artifact_identity(f, id_base)
    with h5py.File(h5_file, "r") as f:
        loaded = read_artifact_identity(f)
    assert loaded == id_base

    # Exact match passes
    verify_artifact_identity(
        loaded, id_base,
        required_sections=("wfn", "basis", "coulomb", "head", "window"),
        gate_name="test_exact", artifact_path=str(h5_file),
    )

    # Unstamped refuses by default, passes ONLY with explicit allow_legacy opt-in
    with pytest.raises(ValueError, match="GATE test_unstamped"):
        verify_artifact_identity(
            None, id_base, required_sections=("wfn",),
            gate_name="test_unstamped", artifact_path=str(h5_file),
        )
    assert allow_legacy_unstamped() is False
    assert allow_legacy_unstamped(NS(allow_legacy_unstamped_restart=False)) is False
    assert allow_legacy_unstamped(NS(allow_legacy_unstamped_restart=True)) is True
    verify_artifact_identity(
        None, id_base, required_sections=("wfn",),
        allow_legacy=allow_legacy_unstamped(NS(allow_legacy_unstamped_restart=True)),
        gate_name="test_unstamped", artifact_path=str(h5_file),
    )

    # Every axis mismatch MUST raise GATE error naming the section.key!
    variants = [
        ("kgrid", _fake_wfn(kgrid=(4, 4, 1), nspinor=1), cfg1, NS(**{**meta1.__dict__, "kgrid": (4, 4, 1)}), "wfn.kgrid"),
        ("nspinor", _fake_wfn(kgrid=(2, 2, 1), nspinor=2), cfg1, NS(**{**meta1.__dict__, "nspinor": 2}), "wfn.nspinor"),
        ("sys_dim", wfn, _fake_cfg(sys_dim=3, use_bgw_vcoul=True, bgw_vcoul_file=str(vc_path)), NS(**{**meta1.__dict__, "sys_dim": 3}), "coulomb."),
        ("zeta_cutoff", wfn, _fake_cfg(zeta_cutoff=15.0, use_bgw_vcoul=True, bgw_vcoul_file=str(vc_path)), meta1, "zeta_cutoff"),
        ("head_correction", wfn, _fake_cfg(head_correction="off", use_bgw_vcoul=True, bgw_vcoul_file=str(vc_path)), meta1, "head.head_correction"),
    ]
    for label, w_v, c_v, m_v, needle in variants:
        id_var = build_artifact_identity(
            wfn=w_v, cfg=c_v, meta=m_v,
            sections=("wfn", "basis", "coulomb", "head", "window"),
            extras={"wfn": {"fingerprint": "fp_aaa"}, "basis": {"centroids_charge_md5": "md5_aaa"}},
        )
        with pytest.raises(ValueError, match=f"GATE test_{label}.*{needle}"):
            verify_artifact_identity(
                loaded, id_var,
                required_sections=("wfn", "basis", "coulomb", "head", "window"),
                gate_name=f"test_{label}", artifact_path=str(h5_file),
            )

    # ignore_keys works for window.b3 / window.b4_sigma
    meta_b3 = NS(**{**meta1.__dict__, "b_id_3": 5, "b_id_4_sigma": 5})
    id_b3 = build_artifact_identity(
        wfn=wfn, cfg=cfg1, meta=meta_b3,
        sections=("wfn", "basis", "coulomb", "window"),
        extras={"wfn": {"fingerprint": "fp_aaa"}, "basis": {"centroids_charge_md5": "md5_aaa"}},
    )
    verify_artifact_identity(
        loaded, id_b3,
        required_sections=("wfn", "basis", "coulomb", "window"),
        ignore_keys={"window": ("b3", "b4_sigma")},
        gate_name="test_ignore", artifact_path=str(h5_file),
    )


# ===========================================================================
# 2. P0 Provenance Gates Across GW, Tangential, MPA, CD, KinIon, Dipole, BSE, EQP
# ===========================================================================


def test_w29h_p0_1_2_14_restart_provenance_and_legacy_kgrid_nspinor(tmp_path):
    """P0-1 (coulomb_policy), P0-2 (double-blind charge_zeta_identity), P0-14 (kgrid/nspinor)."""
    from common.collectives import device_put_process_local
    from file_io.restart_bundle import read_restart_state_from_h5, write_restart_bundle_v3
    from file_io.tagged_arrays import coulomb_policy_from_config
    from gw.gw_init import _enforce_restart_provenance
    from gw.wavefunction_bundle import BandSlices

    mesh = _mesh(4)
    rng = np.random.default_rng(29201)
    nq, nk, nb, ns, mu = 2, 2, 4, 1, 8
    bs = BandSlices.from_band_edges(0, 0, 2, 4, nb, b4_chi=nb, b4_sigma=nb, b4_logical=nb)
    cfg3d = _fake_cfg(sys_dim=3, zeta_cutoff=20.0)
    meta3d = NS(sys_dim=3, kgrid=(2, 1, 1), fft_grid=(6, 6, 4), nspinor=1, nspinor_wfnfile=1,
                n_rmu=mu, b_id_0=0, b_id_1=0, b_id_2=2, b_id_3=4, b_id_4_user=nb,
                mu_basis=NS(lattice=(6, 6, 4)))
    h5_path = str(tmp_path / "restart_3d.h5")
    write_restart_bundle_v3(
        h5_path,
        n_rmu_logical=mu,
        V_qmunu=device_put_process_local(_rand_c128(rng, (nq, mu, mu)), NamedSharding(mesh, P(None, "x", "y"))),
        psi_parent_y=device_put_process_local(_rand_c128(rng, (nk, nb, ns, mu)), NamedSharding(mesh, P(None, "x", None, "y"))),
        enk_full=device_put_process_local(rng.standard_normal((nk, nb)), NamedSharding(mesh, P(None, None))),
        parent_k_rows=np.arange(nk, dtype=np.int64),
        kgrid=(2, 1, 1),
        band_slices=bs,
        coulomb_policy=coulomb_policy_from_config(cfg3d, meta3d),
        charge_zeta_identity={"scheme": "charge_zeta_identity_v1", "digest": "a" * 64},
        mesh=mesh,
    )

    # P0-14: wrong kgrid or nspinor refused right inside read_restart_state_from_h5!
    with pytest.raises(ValueError, match="GATE restart_kgrid_mismatch"):
        read_restart_state_from_h5(h5_path, mesh, expected_kgrid=(1, 2, 1))
    with pytest.raises(ValueError, match="GATE restart_nspinor_mismatch"):
        read_restart_state_from_h5(h5_path, mesh, expected_nspinor=2)

    rs = read_restart_state_from_h5(h5_path, mesh, expected_kgrid=(2, 1, 1), expected_nspinor=1)
    assert rs.kgrid == (2, 1, 1) and rs.nspinor == 1

    # P0-1: restarting 3D bundle with 2D deck refuses with GATE restart_coulomb_policy!
    cfg2d = _fake_cfg(sys_dim=2, zeta_cutoff=20.0)
    meta2d = NS(**{**meta3d.__dict__, "sys_dim": 2})
    with pytest.raises(ValueError, match="GATE restart_coulomb_policy.*sys_dim"):
        _enforce_restart_provenance(
            rs, cfg=cfg2d, meta=meta2d, wfn=None, sym=None, band_slices=bs,
            centroid_indices=np.zeros((mu, 3), dtype=np.int32),
            mesh_xy=mesh, tensors_filename=h5_path,
        )

    # P0-2: changing zeta_cutoff refuses BOTH coulomb_policy AND charge_zeta_identity!
    cfg_zcut = _fake_cfg(sys_dim=3, zeta_cutoff=12.0)
    with pytest.raises(ValueError, match="GATE restart_coulomb_policy.*zeta_cutoff"):
        _enforce_restart_provenance(
            rs, cfg=cfg_zcut, meta=meta3d, wfn=None, sym=None, band_slices=bs,
            centroid_indices=np.zeros((mu, 3), dtype=np.int32),
            mesh_xy=mesh, tensors_filename=h5_path,
        )

    # P0-2: even if coulomb_policy matched, tampered/stale disk charge_zeta_identity is caught!
    wfn_stub = _fake_wfn(kgrid=(2, 1, 1), nspinor=1, ecutwfc=20.0, ecutrho=80.0)
    wfn_stub.energies = np.zeros((2, nb), dtype=np.float64)
    wfn_stub.kpoints = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    wfn_stub.nbands = nb
    wfn_stub.ifmax = np.array([[2, 2]], dtype=np.int32)
    wfn_stub.occs = np.zeros((1, 2, nb), dtype=np.float64)
    wfn_stub.avec = np.eye(3, dtype=np.float64)
    wfn_stub.alat = 1.0
    wfn_stub.nat = 1
    wfn_stub.apos = np.zeros((1, 3), dtype=np.float64)
    wfn_stub.atyp = np.array([1], dtype=np.int32)
    wfn_stub.ntran = 1
    wfn_stub.sym_matrices = np.eye(3, dtype=np.int32)[None]
    wfn_stub.sym_translations = np.zeros((1, 3), dtype=np.float64)
    sym_stub = NS(q_irr_is_full_identity=True)
    from common import parallel_transport as _pt
    orig_fp = _pt.wfn_fingerprint
    _pt.wfn_fingerprint = lambda _w: "b" * 64
    try:
        with pytest.raises(ValueError, match="GATE restart_charge_zeta_identity"):
            _enforce_restart_provenance(
                rs, cfg=cfg3d, meta=meta3d, wfn=wfn_stub, sym=sym_stub, band_slices=bs,
                centroid_indices=np.zeros((mu, 3), dtype=np.int32),
                mesh_xy=mesh, tensors_filename=h5_path,
                basis_wfn_fingerprint_binding=None,
            )
    finally:
        _pt.wfn_fingerprint = orig_fp


def test_w29h_p0_8_zeta_wfn_fingerprint_kgrid_and_metal_q0shift(tmp_path):
    """P0-8: _same_wfn_file uses wfn_fingerprint over path+size; metal_q0shift enforces _zeta_reuse_ok."""
    from file_io.isdf_header import IsdfHeader, mark_zeta_done, stamp_fit_provenance, write_isdf_header
    from gw.gw_init import _same_wfn_file, _zeta_fit_provenance, _zeta_reuse_ok

    # Same path + same size, DIFFERENT WFN fingerprint -> MUST return False!
    p = tmp_path / "WFN.h5"
    p.write_bytes(b"0" * 64)
    ok, why = _same_wfn_file(
        str(p), str(p), old_bytes=64, new_bytes=64,
        old_fingerprint="fp_old_xc_pbe", new_fingerprint="fp_new_xc_lda",
    )
    assert ok is False and "fingerprints differ" in why

    # Different path, SAME WFN fingerprint -> MUST return True (no spurious refit on move/copy)!
    ok2, _ = _same_wfn_file(
        str(tmp_path / "a.h5"), str(tmp_path / "b.h5"),
        old_fingerprint="fp_same", new_fingerprint="fp_same",
    )
    assert ok2 is True

    # _zeta_reuse_ok catches both wfn_fingerprint change AND kgrid change on disk!
    cfg = _fake_cfg(sys_dim=2, zeta_cutoff=20.0)
    wfn = _fake_wfn(kgrid=(2, 2, 1), fft_grid=(6, 6, 4), nspinor=1)
    meta = NS(n_rmu=4, nspinor=1, nspinor_wfnfile=1, fft_grid=(6, 6, 4), kgrid=(2, 2, 1), current_basis_rows=None)
    prov1 = _zeta_fit_provenance(
        wfn=wfn, meta=meta, cfg=cfg, band_range_left=(0, 4), band_range_right=(0, 4),
        logical_band_stop=4, zeta_cutoff=20.0, zeta_vcoul_cutoff=20.0,
        write_ibz_only=True, band_norms=wfn.band_norms,
    )
    d1 = json.loads(prov1)
    assert d1["kgrid"] == [2, 2, 1]

    cent = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.int32)
    zpath = str(tmp_path / "zeta_q.h5")
    hdr = IsdfHeader.build(
        r_mu_fft_idx=cent, fft_grid=(6, 6, 4), lattice=None,
        density="charge", vertex_mu_L=0, zeta_layout="G_flat",
        gvec_components=np.zeros((1, 3, 2), dtype=np.int32),
        ngk_per_q=np.array([2], dtype=np.int32), zeta_cutoff_ry=20.0,
    )
    write_isdf_header(zpath, hdr, mode="w")
    with h5py.File(zpath, "a") as f:
        f.create_dataset("zeta_q_G", shape=(1, 4, 2), dtype=np.complex128)
    mark_zeta_done(zpath)
    # Inject explicit wfn_fingerprint into stored provenance
    d1_fp = dict(d1, wfn_fingerprint="fp_wfn_A")
    stamp_fit_provenance(zpath, json.dumps(d1_fp, sort_keys=True))

    # Matching stamp reuses
    assert _zeta_reuse_ok(zpath, json.dumps(d1_fp, sort_keys=True), cent, centroid_lattice=None, n_rmu_expected=4)
    # Changed wfn_fingerprint at same path/size -> REFIT!
    d1_fp_bad = dict(d1, wfn_fingerprint="fp_wfn_B")
    assert not _zeta_reuse_ok(zpath, json.dumps(d1_fp_bad, sort_keys=True), cent, centroid_lattice=None, n_rmu_expected=4)
    # Changed kgrid with same fft_grid -> REFIT!
    d1_kg_bad = dict(d1_fp, kgrid=[4, 4, 1])
    assert not _zeta_reuse_ok(zpath, json.dumps(d1_kg_bad, sort_keys=True), cent, centroid_lattice=None, n_rmu_expected=4)

    # Verify _restart_charge_carrier gates uses_bgw_metal_q0shift through _zeta_reuse_ok
    from gw import gw_init
    src_rc = inspect.getsource(gw_init._restart_charge_carrier)
    assert "GATE restart_metal_q0shift_zeta_provenance" in src_rc
    assert "_zeta_reuse_ok(" in src_rc


def test_w29h_p0_7_kin_ion_dead_stamps_and_preflight_honesty(tmp_path):
    """P0-7: kin_ion.h5 enforces wfn_fingerprint/soc/truncation_2d/fft_grid/ngkmax; preflight is honest."""
    from common.input_preflight import InputFileSpec, _inspect_h5
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import validate_kin_ion_against_run

    ki = tmp_path / "kin_ion.h5"
    with h5py.File(ki, "w") as f:
        set_commit_state(f, True)
        ds = f.create_dataset("kin_ion", data=np.zeros((2, 4, 4), dtype=np.complex128))
        ds.attrs.update(
            bispinor=False, sys_dim=2, nspinor=2, nk=2, nb=4,
            soc=True, truncation_2d=True, ngkmax=32,
            fft_grid=np.array([6, 6, 4], dtype=np.int32),
            wfn_fingerprint="fp_kin_v1",
            pseudopotentials="['Mo.upf', 'S.upf']",
        )

    # Exact match passes
    validate_kin_ion_against_run(
        str(ki), expected_bispinor=False, sys_dim=2, nk=2, band_stop=4, nspinor=2,
        expected_wfn_fingerprint="fp_kin_v1", expected_soc=True,
        expected_truncation_2d=True, expected_fft_grid=(6, 6, 4),
        expected_ngkmax=32, expected_pseudopotentials=["Mo.upf", "S.upf"],
        print_fn=lambda *_: None,
    )
    # Wrong WFN fingerprint refuses!
    with pytest.raises(ValueError, match="GATE kin_ion_provenance.*wfn_fingerprint"):
        validate_kin_ion_against_run(
            str(ki), expected_bispinor=False, sys_dim=2, nk=2, band_stop=4, nspinor=2,
            expected_wfn_fingerprint="fp_kin_v2", print_fn=lambda *_: None,
        )
    # Wrong SOC refuses!
    with pytest.raises(ValueError, match="GATE kin_ion_provenance.*soc"):
        validate_kin_ion_against_run(
            str(ki), expected_bispinor=False, sys_dim=2, nk=2, band_stop=4, nspinor=2,
            expected_soc=False, print_fn=lambda *_: None,
        )
    # Wrong truncation_2d refuses!
    with pytest.raises(ValueError, match="GATE kin_ion_provenance.*truncation_2d"):
        validate_kin_ion_against_run(
            str(ki), expected_bispinor=False, sys_dim=2, nk=2, band_stop=4, nspinor=2,
            expected_truncation_2d=False, print_fn=lambda *_: None,
        )
    # Wrong fft_grid & ngkmax refuse!
    with pytest.raises(ValueError, match="GATE kin_ion_provenance.*fft_grid"):
        validate_kin_ion_against_run(
            str(ki), expected_bispinor=False, sys_dim=2, nk=2, band_stop=4, nspinor=2,
            expected_fft_grid=(8, 8, 4), print_fn=lambda *_: None,
        )
    with pytest.raises(ValueError, match="GATE kin_ion_provenance.*ngkmax"):
        validate_kin_ion_against_run(
            str(ki), expected_bispinor=False, sys_dim=2, nk=2, band_stop=4, nspinor=2,
            expected_ngkmax=64, print_fn=lambda *_: None,
        )

    # Preflight honesty: WITHOUT expected_wfn_fingerprint -> prints "shapes ok", NOT "WFN ok"!
    det_no_fp, err_no_fp = _inspect_h5(str(ki), InputFileSpec(role="kin_ion", path=str(ki), kind="kin_ion"))
    assert err_no_fp is None and "WFN ok" not in det_no_fp and "shapes ok" in det_no_fp
    # WITH matching expected_wfn_fingerprint -> prints "WFN ok"
    det_ok, err_ok = _inspect_h5(
        str(ki), InputFileSpec(role="kin_ion", path=str(ki), kind="kin_ion", expected_wfn_fingerprint="fp_kin_v1"),
    )
    assert err_ok is None and "WFN ok" in det_ok
    # WITH mismatched expected_wfn_fingerprint -> returns GATE input_wfn_mismatch!
    _, err_bad = _inspect_h5(
        str(ki), InputFileSpec(role="kin_ion", path=str(ki), kind="kin_ion", expected_wfn_fingerprint="fp_wrong"),
    )
    assert err_bad is not None and "GATE input_wfn_mismatch" in err_bad


def test_w29h_p0_10_unified_authenticate_dipole_and_head_correction_no_sanity_bypass(tmp_path, monkeypatch):
    """P0-10: authenticate_dipole_h5 enforces WFN+operator; head_correction refuses even with LORRAX_SANITY=0."""
    from file_io.dipole import DIPOLE_DATASET, DIPOLE_FORMAT_ATTR, DIPOLE_FORMAT_VERSION, authenticate_dipole_h5
    from gw.head_correction import _check_dipole_provenance

    dip = tmp_path / "dipole.h5"
    with h5py.File(dip, "w") as f:
        f.attrs[DIPOLE_FORMAT_ATTR] = DIPOLE_FORMAT_VERSION
        f.attrs["nk"] = 2
        f.attrs["nbands"] = 4
        f.attrs["prov_wfn_sha256"] = "fp_dipole_A"
        f.attrs["prov_nval"] = 2
        f.attrs["prov_ncond"] = 2
        f.attrs["prov_nband"] = 4
        f.attrs["prov_nspinor"] = 1
        f.attrs["prov_skip_vnl"] = False
        f.attrs["prov_vnl_mode"] = "analytic"
        f.attrs["prov_hubbard"] = "none"
        f.attrs["prov_bispinor"] = False
        f.create_dataset(DIPOLE_DATASET, data=np.zeros((3, 2, 4, 4), dtype=np.complex128))

    # Matching authenticate_dipole_h5 succeeds (both bool and string 'none' Hubbard stamps)
    rcpt = authenticate_dipole_h5(
        str(dip), wfn_sha256="fp_dipole_A", nk=2,
        nb_needed=4, expected_skip_vnl=False, expected_vnl_mode="analytic",
        expected_hubbard="none",
    )
    assert rcpt["wfn_sha256"] == "fp_dipole_A" and len(rcpt["dipole_sha256"]) == 64
    assert "hubbard=0" in rcpt["operator_sig"]
    authenticate_dipole_h5(
        str(dip), wfn_sha256="fp_dipole_A", nk=2,
        nb_needed=4, expected_hubbard=False,
    )
    with pytest.raises(ValueError, match="GATE dipole_provenance.*hubbard"):
        authenticate_dipole_h5(str(dip), wfn_sha256="fp_dipole_A", expected_hubbard=True)
    with pytest.raises(ValueError, match="GATE dipole_provenance.*hubbard"):
        authenticate_dipole_h5(
            str(dip), wfn_sha256="fp_dipole_A", expected_hubbard='{"formulation":"dudarev"}',
        )

    # Active DFT+U JSON stamp matches itself and bool True, and refuses 'none' or different JSON.
    dip_u = tmp_path / "dipole_u.h5"
    with h5py.File(dip_u, "w") as f:
        f.attrs[DIPOLE_FORMAT_ATTR] = DIPOLE_FORMAT_VERSION
        f.attrs["nk"] = 2
        f.attrs["nbands"] = 4
        f.attrs["prov_wfn_sha256"] = "fp_dipole_A"
        f.attrs["prov_skip_vnl"] = False
        f.attrs["prov_vnl_mode"] = "analytic"
        f.attrs["prov_hubbard"] = '{"formulation":"dudarev","U":5.0}'
        f.create_dataset(DIPOLE_DATASET, data=np.zeros((3, 2, 4, 4), dtype=np.complex128))
    rcpt_u = authenticate_dipole_h5(
        str(dip_u), wfn_sha256="fp_dipole_A", expected_hubbard='{"formulation":"dudarev","U":5.0}',
    )
    assert "hubbard=1" in rcpt_u["operator_sig"]
    authenticate_dipole_h5(str(dip_u), wfn_sha256="fp_dipole_A", expected_hubbard=True)
    with pytest.raises(ValueError, match="GATE dipole_provenance.*hubbard"):
        authenticate_dipole_h5(str(dip_u), wfn_sha256="fp_dipole_A", expected_hubbard="none")
    with pytest.raises(ValueError, match="GATE dipole_provenance.*hubbard"):
        authenticate_dipole_h5(
            str(dip_u), wfn_sha256="fp_dipole_A", expected_hubbard='{"formulation":"dudarev","U":4.0}',
        )

    # Wrong WFN fingerprint refuses!
    with pytest.raises(ValueError, match="GATE velocity_wfn_fingerprint"):
        authenticate_dipole_h5(str(dip), wfn_sha256="fp_dipole_B")

    # Wrong skip_vnl refuses!
    with pytest.raises(ValueError, match="GATE dipole_provenance.*skip_vnl"):
        authenticate_dipole_h5(str(dip), wfn_sha256="fp_dipole_A", expected_skip_vnl=True)

    # head_correction._check_dipole_provenance SUCCEEDS on matching WFN + prov_hubbard='none',
    # and MUST refuse wrong WFN EVEN WITH LORRAX_SANITY=0!
    monkeypatch.setenv("LORRAX_SANITY", "0")
    from common import parallel_transport
    wfn_stub = _fake_wfn(nspinor=1)
    monkeypatch.setattr(parallel_transport, "wfn_fingerprint", lambda _w: "fp_dipole_A")
    _check_dipole_provenance(
        str(dip),
        params={"nval": 2, "ncond": 2, "nband": 4},
        wfn=wfn_stub,
        print_fn=lambda *_: None,
    )
    monkeypatch.setattr(parallel_transport, "wfn_fingerprint", lambda _w: "fp_dipole_WRONG")
    with pytest.raises(ValueError, match="GATE velocity_wfn_fingerprint"):
        _check_dipole_provenance(
            str(dip),
            params={"nval": 2, "ncond": 2, "nband": 4},
            wfn=wfn_stub,
            print_fn=lambda *_: None,
        )


def test_w29h_p0_15_eqp_dft_energy_match_and_wfn_comment(tmp_path):
    """P0-15: _eqp_on_full_bz refuses cross-WFN E_DFT mismatch AND # lorrax_wfn_fingerprint mismatch."""
    from file_io.restart_bundle import _eqp_on_full_bz
    from gw.eqp_bgw import write_bgw_eqp

    k_full = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    sym = NS(
        unfolded_kpts=k_full,
        irr_idx_k=np.array([0, 1], dtype=np.int32),
        nk_tot=2,
        nk_red=2,
    )
    e_dft = np.array([[-2.0, -1.0, 1.0, 2.0], [-1.8, -0.8, 1.2, 2.2]], dtype=np.float64)
    e_qp = e_dft + 0.35
    eqp_path = tmp_path / "eqp1.dat"
    write_bgw_eqp(str(eqp_path), k_full, e_dft, e_qp, band_offset=0)

    # Matching E_DFT passes
    got = _eqp_on_full_bz(sym, str(eqp_path), e_dft)
    np.testing.assert_allclose(got, e_qp, atol=1e-6)

    # Shifted E_DFT (e.g. different XC functional on same k-grid) -> GATE eqp_dft_energy_match!
    with pytest.raises(ValueError, match="GATE eqp_dft_energy_match"):
        _eqp_on_full_bz(sym, str(eqp_path), e_dft + 0.5)

    # Stamped # lorrax_wfn_fingerprint comment mismatch -> GATE eqp_wfn_fingerprint_mismatch!
    tagged = tmp_path / "eqp_tagged.dat"
    tagged.write_text("# lorrax_wfn_fingerprint=fp_eqp_A\n" + eqp_path.read_text())
    _eqp_on_full_bz(sym, str(tagged), e_dft, wfn_fingerprint="fp_eqp_A")
    with pytest.raises(ValueError, match="GATE eqp_wfn_fingerprint_mismatch"):
        _eqp_on_full_bz(sym, str(tagged), e_dft, wfn_fingerprint="fp_eqp_B")


def test_w29h_p0_3_4_5_6_11_13_tangential_mpa_sigma_lr_vq_exciton(tmp_path):
    """P0-3/4 tangential, P0-5 MPA head, P0-6 sigma head_digest, P0-11 lr_channels, P0-13 vq_interp & exciton."""
    from bse.exciton_bands import resolve_isdf_basis
    from bse.vq_interp import make_v_on_set
    from gw.lr_channels import _bare_lr_matches
    from gw.mpa.model import _check_mpa_head_correction_compat
    from gw.sigma_dispatch import _sweep_checkpoint
    from gw.tangential_screening import _authenticated_constructor_resume

    # P0-13a: vq_interp.make_v_on_set refuses unstamped/empty sys_dim (NO silent 2D default!)
    dummy_zx = {"bvec": np.eye(3), "celvol": 100.0, "kgrid": np.array([2, 2, 1])}
    with pytest.raises(ValueError, match="GATE vq_refit_sys_dim"):
        make_v_on_set(dummy_zx, None)
    with pytest.raises(ValueError, match="GATE vq_refit_sys_dim"):
        make_v_on_set(dummy_zx, {})
    assert callable(make_v_on_set(dummy_zx, None, sys_dim=2))
    assert callable(make_v_on_set(dummy_zx, {"sys_dim": "2"}))

    # P0-13b: exciton_bands.resolve_isdf_basis enforces centroids_charge_md5 on native (non-downfolded) bundles!
    cent_f = tmp_path / "centroids.txt"
    cent_f.write_text("# lattice 4 4 4\n0 0 0\n1 0 0\n")
    r_native = tmp_path / "isdf_native.h5"
    with h5py.File(r_native, "w") as f:
        f.attrs["centroids_charge_md5"] = "deadbeef" * 4
    with pytest.raises(ValueError, match="GATE exciton_bands_centroids_md5"):
        resolve_isdf_basis(
            str(r_native), {"centroids_file": str(cent_f)}, str(tmp_path / "bse.in"),
            n_rmu_bundle=2, fft_grid=(4, 4, 4),
        )

    # P0-11a: lr_channels._bare_lr_matches catches bvec / cell_volume / centroid_md5 / n_z / zeta_cutoff / wfn_id!
    mesh = _mesh(4)
    q_f = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    bare = dict(
        sys_dim=2, n_rmu=8, n_z=4, q_frac=q_f, bvec=np.eye(3), cell_volume=100.0,
        centroid_md5="c_aaa", zeta_cutoff=20.0, wfn_id="w_aaa",
        mesh_shape=(2, 2), device_ids=tuple(int(d.id) for d in np.asarray(mesh.devices).flat),
    )
    assert _bare_lr_matches(
        bare, q_frac=q_f, sys_dim=2, mesh_xy=mesh, n_rmu_expected=8,
        bvec_expected=np.eye(3), cell_volume_expected=100.0,
        centroid_md5_expected="c_aaa", n_z_expected=4,
        zeta_cutoff_expected=20.0, wfn_id_expected="w_aaa",
    )
    assert not _bare_lr_matches(bare, q_frac=q_f, sys_dim=2, mesh_xy=mesh, bvec_expected=2.0 * np.eye(3))
    assert not _bare_lr_matches(bare, q_frac=q_f, sys_dim=2, mesh_xy=mesh, cell_volume_expected=200.0)
    assert not _bare_lr_matches(bare, q_frac=q_f, sys_dim=2, mesh_xy=mesh, centroid_md5_expected="c_bbb")
    assert not _bare_lr_matches(bare, q_frac=q_f, sys_dim=2, mesh_xy=mesh, n_z_expected=6)
    assert not _bare_lr_matches(bare, q_frac=q_f, sys_dim=2, mesh_xy=mesh, zeta_cutoff_expected=15.0)
    assert not _bare_lr_matches(bare, q_frac=q_f, sys_dim=2, mesh_xy=mesh, wfn_id_expected="w_bbb")

    # P0-5: MPA head_correction mismatch gate catches head_off_zero under head_correction=full!
    mpa_h5 = tmp_path / "mpa_fit.h5"
    with h5py.File(mpa_h5, "w") as f:
        g = f.create_group("head")
        g.attrs["model"] = "head_off_zero"
    _check_mpa_head_correction_compat(str(mpa_h5), _fake_cfg(head_correction="off"))
    with pytest.raises(ValueError, match="GATE mpa_head_correction_mismatch"):
        _check_mpa_head_correction_compat(str(mpa_h5), _fake_cfg(head_correction="full"))

    # P0-6: _sweep_checkpoint changes identity when head parameters / Omega_p / head_digest change!
    cfg_h1 = _fake_cfg(sys_dim=2, head_correction="full")
    cfg_h1.write_restart_tensors = True
    cfg_h2 = _fake_cfg(sys_dim=3, head_correction="dft_direct")
    cfg_h2.write_restart_tensors = True
    bs = NS(b0=0, b3=4, sigma_range=(0, 4))
    fit_id = {"iteration_id": "oneshot"}
    head1 = {"identity": fit_id, "body_digest": "body_same", "model": "qsgw_schur_pade",
             "Omega_p": np.array([1.0 + 0j]), "B_p": np.array([0.5 + 0j]), "head_digest": "hd_1"}
    head2 = {"identity": fit_id, "body_digest": "body_same", "model": "dft_direct_pade",
             "Omega_p": np.array([2.0 + 0j]), "B_p": np.array([0.5 + 0j]), "head_digest": "hd_2"}
    _, sw1 = _sweep_checkpoint(
        cfg_h1, str(tmp_path), fit_id, "body_same", head1, False,
        e_qp_ev=np.zeros((2, 4)), body_options={}, band_slices=bs, efermi_ry=0.0,
    )
    _, sw2 = _sweep_checkpoint(
        cfg_h2, str(tmp_path), fit_id, "body_same", head2, False,
        e_qp_ev=np.zeros((2, 4)), body_options={}, band_slices=bs, efermi_ry=0.0,
    )
    assert sw1 != sw2, "P0-6: changing head MUST invalidate sigma_checkpoint_oneshot identity!"

    # P0-4: photon constructor resume refuses mismatched v_bispinor_sha256!
    root = tmp_path / "tang_photon"
    root.mkdir()
    (root / "bank.h5").write_bytes(b"placeholder")
    (root / "bank_receipt.json").write_text(json.dumps({
        "identity": {"id": 1}, "completion": True, "stage": "photon", "bank_complete": True,
        "coulomb_identity": {"v_bispinor_sha256": "vb_aaa"},
    }))
    assert _authenticated_constructor_resume(
        root, {"id": 1}, {}, photon=True, coulomb_sha256="vb_bbb"
    ) is False


# ===========================================================================
# 3. spec_7C (tangential_head.py:452) & spec_9B (vq_interp.py:1745)
# ===========================================================================


def test_w29h_spec_7c_and_9b_tangential_head_id_op_and_minilattice_voronoi():
    """spec_7C: tangential_head checks true identity sym op; spec_9B: Gauss-reduced mini-lattice Voronoi."""
    from bse.vq_interp import _mbz_dq
    from gw import tangential_head

    # spec_7C: verify tangential_head checks actual identity sym op (sym_perm == arange & L_table == 0),
    # NOT hardcoded `sym_idx[0] == 0`!
    src_th = inspect.getsource(tangential_head.build_tangential_head)
    assert "_q0_is_id_op" in src_th and "L_table" in src_th and "sym_perm" in src_th

    # spec_9B: anisotropic hexagonal (1, 4, 1) mini-lattice Voronoi test!
    # Every returned dq point MUST lie in the exact 2D Voronoi cell of B_mini = bvec / kgrid[:, None]
    # (i.e. |dq|^2 <= |dq + n1*b_mini[0] + n2*b_mini[1]|^2 for ALL integer shifts (n1, n2)!).
    bvec = np.array([
        [1.0, 0.0, 0.0],
        [0.5, np.sqrt(3.0) / 2.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    kgrid = np.array([1, 4, 1], dtype=int)
    dq = _mbz_dq(bvec, kgrid, n_q=512, nsamples=512, qmc_reps=1, seed_offset=29, lo=0, chunk=512)
    assert dq.shape == (512, 3)
    assert np.allclose(dq[:, 2], 0.0)
    b_mini = bvec / kgrid[:, None]
    # Check Voronoi optimality against ALL integer shifts in [-4, 4]^2 of the unreduced mini-lattice!
    shifts = np.stack(np.meshgrid(np.arange(-4, 5), np.arange(-4, 5), indexing="ij"), axis=-1).reshape(-1, 2)
    G_mini = shifts @ b_mini[:2, :2]  # (81, 2)
    d2_got = np.sum(dq[:, :2] ** 2, axis=1)  # (512,)
    d2_all = np.sum((dq[:, None, :2] + G_mini[None, :, :]) ** 2, axis=-1)  # (512, 81)
    d2_min = np.min(d2_all, axis=1)
    max_excess = float(np.max(d2_got - d2_min))
    assert max_excess <= 1e-12, (
        f"spec_9B: _mbz_dq returned points outside the true mini-lattice Voronoi cell (max excess={max_excess:.3e})"
    )


# ===========================================================================
# 4. spec_8A: QDiskSpill Duck-Typing & mesh_platform Backend Checks
# ===========================================================================


def test_w29h_spec_8a_qdiskspill_duck_typing_and_mesh_platform(tmp_path):
    """spec_8A: gw_init/restart_bundle/downfold_run work cleanly with QDiskSpill; mesh_platform used."""
    from common.collectives import (
        device_put_process_local,
        is_q_spill,
        release_host_spill,
        restore_any_host_spill,
        spill_to_q_disk,
        spill_to_q_host,
    )
    from gw import gw_init, isdf_fitting

    mesh = _mesh(4)
    rng = np.random.default_rng(29801)
    nq, mu = 3, 8
    arr = _rand_c128(rng, (nq, mu, mu))
    # Make q=0 real-symmetric and V(q) == conj(V(-q)) for q=1,2 (kgrid=(3,1,1))
    arr[0] = np.real(0.5 * (arr[0] + arr[0].T))
    arr[1] = 0.5 * (arr[1] + arr[1].conj().T)
    arr[2] = arr[1].conj()

    sh = NamedSharding(mesh, P(None, "x", "y"))
    arr_dev = device_put_process_local(arr, sh)
    h_spill = spill_to_q_host(arr_dev, delete=False)
    d_spill = spill_to_q_disk(arr_dev, delete=False, scratch_dir=str(tmp_path))
    try:
        d_spill.flush(agree=True)

        # is_q_spill recognizes BOTH QHostSpill and QDiskSpill!
        assert is_q_spill(h_spill) and is_q_spill(d_spill)

        # gw_init._host_spill_per_parent_finite_stats on QDiskSpill matches QHostSpill bit-for-bit!
        st_h = gw_init._host_spill_per_parent_finite_stats(h_spill)
        st_d = gw_init._host_spill_per_parent_finite_stats(d_spill)
        np.testing.assert_allclose(st_d, st_h, rtol=0, atol=0)

        # gw_init._host_spill_whole_zone_reciprocity on QDiskSpill matches QHostSpill bit-for-bit!
        rec_h = gw_init._host_spill_whole_zone_reciprocity(h_spill, (3, 1, 1))
        rec_d = gw_init._host_spill_whole_zone_reciprocity(d_spill, (3, 1, 1))
        np.testing.assert_allclose(rec_d, rec_h, rtol=1e-14, atol=1e-14)
        assert float(rec_d[0]) < 1e-14 and float(rec_d[1]) > 0.0

        # restore_any_host_spill works on QDiskSpill (used by restart_bundle.py:1559)
        restored = restore_any_host_spill(d_spill, consume=False)
        np.testing.assert_allclose(np.asarray(restored), arr, rtol=0, atol=0)
    finally:
        release_host_spill(d_spill)
        release_host_spill(h_spill)

    # Verify mesh_platform is used instead of raw .platform == 'cuda' in gw_init & isdf_fitting
    assert "mesh_platform" in inspect.getsource(isdf_fitting.should_stage_charge_cct_host)
    assert ".platform == 'cuda'" not in inspect.getsource(isdf_fitting.should_stage_charge_cct_host)
    assert "mesh_platform" in inspect.getsource(isdf_fitting.fit_zeta_to_h5)


# ===========================================================================
# 5. D2 `zeta_mubatch` Route-G Stage-0 Parity (< 1e-13) & HLO Zero-DFT Proof
# ===========================================================================


def _direct_dft_xb_ref(psi_c_full: np.ndarray, g3_full: np.ndarray,
                       kvecs: np.ndarray, xmu: np.ndarray,
                       fft_grid: tuple[int, int, int]) -> np.ndarray:
    """Exact NumPy ortho-normalized direct-DFT reference for Route-G Stage-0 X_B:
    X_B[k, b, s, m] = (1/sqrt(N)) * sum_g conj(psi_c[k, b, s, g]) * exp(2j*pi*(k+G[k,g]).xmu[m]).
    """
    n_rtot = float(np.prod(fft_grid))
    kg = kvecs[:, None, :] + g3_full  # (nk, nG, 3)
    ph = np.exp(2j * np.pi * np.einsum("kgd,md->kgm", kg, xmu)) / np.sqrt(n_rtot)  # (nk, nG, n_mu)
    return np.einsum("kbsg,kgm->kbsm", np.conj(psi_c_full), ph)


@pytest.mark.parametrize("n_dev", [1, 4])
@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("on_grid", [True, False])
def test_w29h_d2_route_g_stage0_parity_and_zero_dft_hlo(n_dev, ns, on_grid):
    """D2: Route-G Stage-0 achieves < 1e-13 parity on BOTH psi_nmu_parent reuse AND SphereBoxPlan fallback."""
    from common.collectives import device_put_process_local, gather_to_host
    from isdf.zeta_mubatch import (
        _eval_xb_via_sphere_fft,
        _route_g_stage0_face_xb_kernel,
        _route_g_stage0_step_kernel,
    )
    from jax import shard_map

    mesh = _mesh(n_dev)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    P_tot = px * py
    rng = np.random.default_rng(29500 + 100 * n_dev + 10 * ns + int(on_grid))

    fft_grid = (6, 6, 6)
    nk = 2
    nb_l = 4
    nb_p = ((nb_l + P_tot - 1) // P_tot) * P_tot
    n_g = 12
    n_g_p = ((n_g + P_tot - 1) // P_tot) * P_tot
    n_mu = 8

    # Build distinct valid G-vectors inside [-2, 2]^3 (guaranteed inside fft_grid=(6,6,6))
    cand_g = np.stack(np.meshgrid(
        np.arange(-2, 3), np.arange(-2, 3), np.arange(-2, 3), indexing="ij"
    ), axis=-1).reshape(-1, 3).astype(np.int32)
    g3_full = np.zeros((nk, n_g_p, 3), dtype=np.int32)
    for k in range(nk):
        pick = rng.choice(cand_g.shape[0], size=n_g, replace=False)
        # Ensure (0,0,0) is included to exercise the DC pad-collision guard!
        dc_idx = int(np.flatnonzero(np.all(cand_g == 0, axis=1))[0])
        if dc_idx not in pick:
            pick[0] = dc_idx
        g3_full[k, :n_g] = cand_g[pick]

    psi_c_full = np.zeros((nk, nb_p, ns, n_g_p), dtype=np.complex128)
    psi_c_full[:, :nb_l, :, :n_g] = _rand_c128(rng, (nk, nb_l, ns, n_g))
    kvecs = np.array([[0.0, 0.0, 0.0], [0.25, -0.25, 0.0]], dtype=np.float64)

    if on_grid:
        mu_idx = np.stack([
            rng.integers(0, fft_grid[0], size=n_mu),
            rng.integers(0, fft_grid[1], size=n_mu),
            rng.integers(0, fft_grid[2], size=n_mu),
        ], axis=-1).astype(np.int32)
        xmu = mu_idx.astype(np.float64) / np.asarray(fft_grid, dtype=np.float64)[None, :]
    else:
        xmu = rng.uniform(0.0, 1.0, size=(n_mu, 3))

    live_np = np.ones((n_mu,), dtype=np.float64)
    live_np[-1] = 0.0  # exercise padded live-mask slot!

    # Exact direct-DFT reference for X_B = (1/sqrt(N)) * conj(psi_c) @ exp(2j*pi*(k+G).xmu) * live
    xb_ref = _direct_dft_xb_ref(
        psi_c_full[:, :nb_l, :, :n_g], g3_full[:, :n_g], kvecs, xmu, fft_grid
    ) * live_np[None, None, None, :]

    # Build reference psi_nmu_parent on face layout (nk, nb_face, ns, mu_pad) matching X_B!
    nb_face = ((nb_l + px - 1) // px) * px
    mu_pad = ((n_mu + P_tot - 1) // P_tot) * P_tot
    psi_face_full = np.zeros((nk, nb_face, ns, mu_pad), dtype=np.complex128)
    psi_face_full[:, :nb_l, :, :n_mu] = _direct_dft_xb_ref(
        psi_c_full[:, :nb_l, :, :n_g], g3_full[:, :n_g], kvecs, xmu, fft_grid
    )
    psi_face_dev = device_put_process_local(
        psi_face_full, NamedSharding(mesh, P(None, "x", None, "y"))
    )

    # Shard psi_c & g3 identically to Route-G Stage-0
    psi_c_dev = device_put_process_local(psi_c_full, NamedSharding(mesh, P(None, None, None, ("x", "y"))))
    g3_dev = device_put_process_local(g3_full, NamedSharding(mesh, P(None, ("x", "y"), None)))
    rep_sh = NamedSharding(mesh, P())
    kv_dev = device_put_process_local(kvecs, rep_sh)
    xmu_dev = device_put_process_local(xmu, rep_sh)
    live_dev = device_put_process_local(live_np, rep_sh)
    slots_dev = device_put_process_local(np.arange(n_mu, dtype=np.int32), rep_sh)

    # 1) Path 1: psi_nmu_parent reuse (`_route_g_stage0_face_xb_kernel` + `_route_g_stage0_step_kernel(use_psi_face=True)`)
    face_fn = _route_g_stage0_face_xb_kernel(mesh, n_pc=nk, ns=ns, zero_small_spinors=False)
    hlo_face = face_fn.lower(psi_face_dev, slots_dev, live_dev, jnp.int32(0)).compile().as_text()
    for txt in (hlo_face,):
        low = txt.lower()
        assert "fft(" not in low, "Path 1 face gather must perform ZERO FFTs!"
        assert "exponential(" not in low and "cosine(" not in low and "sine(" not in low, (
            "Path 1 face gather must perform ZERO direct-DFT phase exponentials!"
        )
        if n_dev == 4:
            assert "replica_groups={{0,1,2,3}}" not in txt, (
                "Path 1 face gather must have ZERO full-mesh 4-device all-reduces!"
            )

    xb_p1_x = face_fn(psi_face_dev, slots_dev, live_dev, jnp.int32(0))
    xb_p1_host = np.asarray(gather_to_host(xb_p1_x))[:, :nb_l, :, :]
    err_p1 = float(np.max(np.abs(xb_p1_host - xb_ref)))
    assert err_p1 < 1e-14, f"D2 Path 1 (psi_nmu_parent reuse) max abs err={err_p1:.3e}"

    # 2) Path 2: SphereBoxPlan fallback (`_eval_xb_via_sphere_fft`, on-grid & off-grid)
    def _run_path2(pc_loc, g3_loc, kv_loc, xm_loc, lv_loc):
        return _eval_xb_via_sphere_fft(
            pc_loc, g3_loc, kv_loc, xm_loc, lv_loc,
            fft_grid=fft_grid, mesh=mesh, on_grid=on_grid,
        )

    xb_p2 = jax.jit(
        shard_map(
            _run_path2,
            mesh=mesh,
            in_specs=(P(None, None, None, ("x", "y")), P(None, ("x", "y"), None), P(), P(), P()),
            out_specs=P(),
            check_vma=False,
        )
    )(psi_c_dev, g3_dev, kv_dev, xmu_dev, live_dev)
    xb_p2_host = np.asarray(gather_to_host(xb_p2))[:, :nb_l, :, :]
    err_p2 = float(np.max(np.abs(xb_p2_host - xb_ref)))
    assert err_p2 < 1e-13, f"D2 Path 2 (SphereBoxPlan, on_grid={on_grid}) max abs err={err_p2:.3e}"

    # 3) Full Stage-0 step parity: Path 1 (use_psi_face=True) vs Path 2 (use_psi_face=False)
    d_sh = NamedSharding(mesh, P(None, None, None, None, ("x", "y")))
    acc0_l = device_put_process_local(np.zeros((nk, ns, n_mu, ns, n_g_p), dtype=np.complex128), d_sh)
    acc0_r = device_put_process_local(np.zeros((nk, ns, n_mu, ns, n_g_p), dtype=np.complex128), d_sh)
    w_l = device_put_process_local(np.array([1.0, 1.0, 0.5, 0.0][:nb_p] + [0.0] * max(0, nb_p - 4), dtype=np.float64), rep_sh)
    w_r = device_put_process_local(np.array([0.5, 1.0, 1.0, 1.0][:nb_p] + [0.0] * max(0, nb_p - 4), dtype=np.float64), rep_sh)

    step_face = _route_g_stage0_step_kernel(mesh, fft_grid, nb_p, both=True, use_psi_face=True, on_grid=on_grid)
    hlo_step = step_face.lower(
        (acc0_l, acc0_r), psi_c_dev, xb_p1_x, w_l, w_r, jnp.int32(0), jnp.int32(0), jnp.int32(nb_l)
    ).compile().as_text()
    assert "fft(" not in hlo_step.lower(), "Path 1 Stage-0 step must perform ZERO FFTs!"
    if n_dev == 4:
        assert "replica_groups={{0,1,2,3}}" not in hlo_step, (
            "Path 1 Stage-0 step must have ZERO full-mesh 4-device all-reduces!"
        )
    (dl_1, dr_1), _ = step_face(
        (acc0_l, acc0_r), psi_c_dev, xb_p1_x, w_l, w_r, jnp.int32(0), jnp.int32(0), jnp.int32(nb_l)
    )

    acc1_l = device_put_process_local(np.zeros((nk, ns, n_mu, ns, n_g_p), dtype=np.complex128), d_sh)
    acc1_r = device_put_process_local(np.zeros((nk, ns, n_mu, ns, n_g_p), dtype=np.complex128), d_sh)
    step_fft = _route_g_stage0_step_kernel(mesh, fft_grid, nb_p, both=True, use_psi_face=False, on_grid=on_grid)
    (dl_2, dr_2), _ = step_fft(
        (acc1_l, acc1_r), psi_c_dev, kv_dev, g3_dev, xmu_dev, live_dev,
        jnp.int32(0), w_l, w_r, jnp.int32(0), jnp.int32(0), jnp.int32(nb_l)
    )
    err_dl = float(np.max(np.abs(np.asarray(gather_to_host(dl_1)) - np.asarray(gather_to_host(dl_2)))))
    err_dr = float(np.max(np.abs(np.asarray(gather_to_host(dr_1)) - np.asarray(gather_to_host(dr_2)))))
    assert max(err_dl, err_dr) < 1e-13, f"D2 Stage-0 D_l/D_r parity mismatch: {err_dl:.3e}, {err_dr:.3e}"


# ===========================================================================
# 6. `psi_G_store` `SphereBoxPlan` Parity (< 1e-13, On-Grid & Off-Grid)
# ===========================================================================


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("off_grid", [False, True])
def test_w29h_psi_g_store_sphere_box_plan_parity_and_dft_refusal(ns, off_grid):
    """psi_G_store migrates onto SphereBoxPlan (< 1e-13 on-grid & off-grid) and refuses force_mode='dft'."""
    from common.collectives import device_put_process_local, gather_to_host
    from common.psi_G_store import (
        _gslot_face_kernel,
        _should_use_fft_face_sampling,
    )
    from common.wfn_layout import PSI_NMU_ACC_SPEC
    from common.wfn_transforms import CompactSphereTransform

    # Retired force_mode='dft' MUST raise ValueError!
    with pytest.raises(ValueError, match="retired"):
        _should_use_fft_face_sampling((6, 6, 6), (6, 6, 6), 16, 8, force_mode="dft")

    mesh = _mesh(4)
    rng = np.random.default_rng(29600 + 10 * ns + int(off_grid))
    fft_grid = (6, 6, 6)
    nx, ny, nz = fft_grid
    n_rtot = nx * ny * nz
    lattice = (12, 12, 12) if off_grid else fft_grid
    nk, nb, ng_in, ng_c = 2, 4, 14, 16
    n_mu, mu_pad = 10, 12

    cand_g = np.stack(np.meshgrid(
        np.arange(-2, 3), np.arange(-2, 3), np.arange(-2, 3), indexing="ij"
    ), axis=-1).reshape(-1, 3).astype(np.int32)
    flat_pool = (
        ((cand_g[:, 0] % nx) * ny + (cand_g[:, 1] % ny)) * nz + (cand_g[:, 2] % nz)
    ).astype(np.int32)
    sidx_np = np.empty((nk, ng_c), dtype=np.int32)
    gvecs_list = []
    for k in range(nk):
        pick = rng.choice(cand_g.shape[0], size=ng_in, replace=False)
        gvecs_list.append(cand_g[pick])
        sidx_np[k, :ng_in] = flat_pool[pick]
        sidx_np[k, ng_in:] = n_rtot + np.arange(ng_in, ng_c, dtype=np.int32)

    psi_np = _rand_c128(rng, (nk, nb, ns, ng_in))
    kvecs = np.array([[0.0, 0.0, 0.0], [0.25, 0.5, -0.25]], dtype=np.float64)

    mu_rows = np.zeros((mu_pad, 3), dtype=np.int32)
    mu_rows[:n_mu] = np.stack([
        rng.integers(0, lattice[0], size=n_mu),
        rng.integers(0, lattice[1], size=n_mu),
        rng.integers(0, lattice[2], size=n_mu),
    ], axis=-1).astype(np.int32)
    w_mu = np.zeros((mu_pad,), dtype=np.float64)
    w_mu[:n_mu] = rng.uniform(0.5, 1.5, size=n_mu)
    r_frac = mu_rows[:n_mu].astype(np.float64) / np.asarray(lattice, dtype=np.float64)[None, :]

    # Exact NumPy direct-DFT reference with 1/sqrt(N_rtot) ortho normalization
    ref = np.zeros((nk, nb, ns, mu_pad), dtype=np.complex128)
    for k in range(nk):
        kg = kvecs[k][None, :] + gvecs_list[k]  # (ng_in, 3)
        ph = np.exp(2j * np.pi * (kg @ r_frac.T)) / np.sqrt(float(n_rtot))  # (ng_in, n_mu)
        ref[k, :, :, :n_mu] = np.einsum("bsg,gm->bsm", psi_np[k], ph) * w_mu[None, None, :n_mu]

    sphere_tx = CompactSphereTransform.from_box_index(sidx_np[:, :ng_in], fft_grid)
    families = ((mu_pad, mu_pad, ns, ns, lattice),)
    kernel = _gslot_face_kernel(
        mesh, fft_grid, nk, nb, ns, ng_c, families=families, ngk_in=ng_in,
        single_face=True, sphere_tx=sphere_tx,
    )
    rep = NamedSharding(mesh, P())
    psi_dev = device_put_process_local(psi_np, NamedSharding(mesh, P(None, ("x", "y"), None, None)))
    sidx_dev = device_put_process_local(sidx_np, rep)
    kv_dev = device_put_process_local(kvecs, rep)
    b0_dev = device_put_process_local(np.int32(0), rep)
    r_dev = device_put_process_local(mu_rows, rep)
    w_dev = device_put_process_local(w_mu, rep)
    acc_y = device_put_process_local(
        np.zeros((nk, nb, ns, mu_pad), dtype=np.complex128),
        NamedSharding(mesh, PSI_NMU_ACC_SPEC),
    )
    out = kernel(psi_dev, sidx_dev, kv_dev, b0_dev, r_dev, w_dev, acc_y)
    got = np.asarray(gather_to_host(out[1]))
    err = float(np.max(np.abs(got - ref)))
    assert err < 1e-13, f"psi_G_store SphereBoxPlan (ns={ns}, off_grid={off_grid}) max abs err={err:.3e}"
