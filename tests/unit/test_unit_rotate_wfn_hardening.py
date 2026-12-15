"""Unit tests for Commit 9: QP wavefunction rotation hardening (P0-1..9, P1, P2, default False)."""
from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _allow_serial_slab_io_on_p1_cpu(monkeypatch):
    """Allow (1, 1) SlabIO tests on CPU hosts without liblorrax_ffi_host.so."""
    from file_io import _slab_io_serial, slab_io

    if not slab_io.probe_availability()[0]:
        orig_slab = slab_io.mesh_is_emulated
        orig_ser = _slab_io_serial.mesh_is_emulated
        monkeypatch.setattr(
            slab_io, "mesh_is_emulated",
            lambda m: True if int(m.size) == 1 else orig_slab(m),
        )
        monkeypatch.setattr(
            _slab_io_serial, "mesh_is_emulated",
            lambda m: True if int(m.size) == 1 else orig_ser(m),
        )


def _random_unitary(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(a)
    d = np.diag(r)
    phase = np.where(np.abs(d) > 0, d / np.abs(d), 1.0)
    return (q * phase[None, :]).astype(np.complex128)


def _write_synthetic_bgw_wfn(
    path: Path,
    *,
    nk: int = 2,
    nbands: int = 9,
    nspin: int = 1,
    nspinor: int = 1,
    kgrid: tuple[int, int, int] = (2, 2, 1),
    kpoints: np.ndarray | None = None,
    kweights: np.ndarray | None = None,
    ngk: np.ndarray | None = None,
    cell_symmetry: int = 1,
    fft_grid: tuple[int, int, int] = (6, 6, 4),
    metallic: bool = True,
    with_inversion: bool = True,
    seed: int = 42,
) -> dict:
    """Create a minimal valid BGW-layout WFN.h5 (contiguous, committed-free legacy style)."""
    rng = np.random.default_rng(seed)
    if kpoints is None:
        if nk == 2 and kgrid == (2, 2, 1):
            # 2 IBZ points for 2x2x1 under inversion/C2 or 4-fold symmetry
            kpoints = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
            kweights = np.array([0.25, 0.75], dtype=np.float64)
        else:
            kpoints = np.zeros((nk, 3), dtype=np.float64)
            for i in range(nk):
                kpoints[i, 0] = (i % kgrid[0]) / float(kgrid[0])
                kpoints[i, 1] = ((i // kgrid[0]) % kgrid[1]) / float(kgrid[1])
            kweights = np.full(nk, 1.0 / float(nk), dtype=np.float64)
    elif kweights is None:
        kweights = np.full(nk, 1.0 / float(nk), dtype=np.float64)
    if ngk is None:
        ngk = np.array([12 + 2 * i for i in range(nk)], dtype=np.int32)
    ngktot = int(np.sum(ngk))

    # Simple cubic / hexagonal-like lattice
    alat = 6.0
    avec = np.eye(3, dtype=np.float64)
    bvec = np.eye(3, dtype=np.float64)
    blat = 2.0 * np.pi / alat
    celvol = alat ** 3
    recvol = (2.0 * np.pi) ** 3 / celvol
    adot = avec @ avec.T * (alat ** 2)
    bdot = bvec @ bvec.T * (blat ** 2)

    # Symmetry operations: identity (+ 4-fold rotations in xy if nk==2 on 2x2x1)
    mtrx = np.zeros((48, 3, 3), dtype=np.int32)
    tnp = np.zeros((48, 3), dtype=np.float64)
    if with_inversion and nk == 2 and kgrid == (2, 2, 1):
        ops = [
            np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32),
            np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int32),
            np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.int32),
            np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.int32),
            np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.int32),
            np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32),
            np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int32),
            np.array([[0, -1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.int32),
        ]
        # Note: (0.5, 0, 0) under C4 maps to (0, 0.5, 0), NOT (0.5, 0.5, 0);
        # include (0.5, 0.5, 0) if using full 2x2x1. For 3-k IBZ use nk=3!
        ntran = len(ops)
        for idx, op in enumerate(ops):
            mtrx[idx] = op
    else:
        ntran = 1
        mtrx[0] = np.eye(3, dtype=np.int32)

    # Distinct G-vectors per k inside [-2, 2]^3
    g_pool = np.array(
        [[gx, gy, gz] for gx in range(-2, 3) for gy in range(-2, 3) for gz in range(-1, 2)],
        dtype=np.int32,
    )
    gvecs = np.concatenate([g_pool[:int(n)] for n in ngk], axis=0).astype(np.int32)

    # Energies and metallic fractional occupations
    el = np.zeros((nspin, nk, nbands), dtype=np.float64)
    occ = np.zeros((nspin, nk, nbands), dtype=np.float64)
    ifmin = np.ones((nspin, nk), dtype=np.int32)
    ifmax = np.zeros((nspin, nk), dtype=np.int32)
    for ispin in range(nspin):
        for ik in range(nk):
            el[ispin, ik] = np.linspace(-0.8, 1.2, nbands) + 0.03 * ik + 0.01 * ispin
            if metallic:
                occ[ispin, ik, :2] = 1.0
                occ[ispin, ik, 2] = 0.73 if ik % 2 == 0 else 0.61
                occ[ispin, ik, 3] = 0.27 if ik % 2 == 0 else 0.39
                occ[ispin, ik, 4] = 0.05 if ik % 2 == 0 else 0.0
                ifmax[ispin, ik] = 5 if ik % 2 == 0 else 4
            else:
                occ[ispin, ik, :3] = 1.0
                ifmax[ispin, ik] = 3

    # Complex coefficients (nbands, nspinor, ngktot, 2)
    coeffs_c = (
        rng.standard_normal((nbands, nspinor, ngktot))
        + 1j * rng.standard_normal((nbands, nspinor, ngktot))
    )
    # Normalize each band per k for clean physics realism
    starts = np.zeros(nk + 1, dtype=np.int64)
    np.cumsum(ngk, out=starts[1:])
    for ik in range(nk):
        g0, g1 = int(starts[ik]), int(starts[ik + 1])
        norms = np.linalg.norm(coeffs_c[:, :, g0:g1].reshape(nbands, -1), axis=1)
        coeffs_c[:, :, g0:g1] /= norms[:, None, None]
    coeffs_ri = np.stack([coeffs_c.real, coeffs_c.imag], axis=-1).astype(np.float64)

    # Custom distinctive gspace/components to verify verbatim copy
    gspace_components = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.int32,
    )

    with h5py.File(path, "w") as f:
        f.create_dataset("mf_header/versionnumber", data=np.int32(1))
        f.create_dataset("mf_header/flavor", data=np.int32(2))
        kp = "mf_header/kpoints/"
        f.create_dataset(kp + "nspin", data=np.int32(nspin))
        f.create_dataset(kp + "nspinor", data=np.int32(nspinor))
        f.create_dataset(kp + "nrk", data=np.int32(nk))
        f.create_dataset(kp + "mnband", data=np.int32(nbands))
        f.create_dataset(kp + "ngkmax", data=np.int32(int(ngk.max())))
        f.create_dataset(kp + "ecutwfc", data=np.float64(10.0))
        f.create_dataset(kp + "kgrid", data=np.array(kgrid, dtype=np.int32))
        f.create_dataset(kp + "shift", data=np.zeros(3, dtype=np.float64))
        f.create_dataset(kp + "ngk", data=ngk)
        f.create_dataset(kp + "w", data=kweights.astype(np.float64))
        f.create_dataset(kp + "rk", data=kpoints.astype(np.float64))
        f.create_dataset(kp + "el", data=el)
        f.create_dataset(kp + "occ", data=occ)
        f.create_dataset(kp + "ifmin", data=ifmin)
        f.create_dataset(kp + "ifmax", data=ifmax)
        gs = "mf_header/gspace/"
        f.create_dataset(gs + "ng", data=np.int32(gspace_components.shape[0]))
        f.create_dataset(gs + "ecutrho", data=np.float64(40.0))
        f.create_dataset(gs + "FFTgrid", data=np.array(fft_grid, dtype=np.int32))
        f.create_dataset(gs + "components", data=gspace_components)
        sy = "mf_header/symmetry/"
        f.create_dataset(sy + "ntran", data=np.int32(ntran))
        f.create_dataset(sy + "cell_symmetry", data=np.int32(cell_symmetry))
        f.create_dataset(sy + "mtrx", data=mtrx)
        f.create_dataset(sy + "tnp", data=tnp)
        cr = "mf_header/crystal/"
        f.create_dataset(cr + "celvol", data=np.float64(celvol))
        f.create_dataset(cr + "recvol", data=np.float64(recvol))
        f.create_dataset(cr + "alat", data=np.float64(alat))
        f.create_dataset(cr + "blat", data=np.float64(blat))
        f.create_dataset(cr + "nat", data=np.int32(1))
        f.create_dataset(cr + "avec", data=avec)
        f.create_dataset(cr + "bvec", data=bvec)
        f.create_dataset(cr + "adot", data=adot)
        f.create_dataset(cr + "bdot", data=bdot)
        f.create_dataset(cr + "atyp", data=np.array([1], dtype=np.int32))
        f.create_dataset(cr + "apos", data=np.zeros((1, 3), dtype=np.float64))
        f.create_dataset("wfns/gvecs", data=gvecs)
        f.create_dataset("wfns/coeffs", data=coeffs_ri)

    return {
        "path": path,
        "coeffs_c": coeffs_c,
        "el": el,
        "occ": occ,
        "ifmin": ifmin,
        "ifmax": ifmax,
        "ngk": ngk,
        "starts": starts,
        "gvecs": gvecs,
        "gspace_components": gspace_components,
    }


def _make_ibz_3k_2x2x1_wfn(path: Path, **kwargs) -> dict:
    """Create a valid 2x2x1 IBZ WFN with 3 reduced k-points under C4v symmetry."""
    kpts = np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]], dtype=np.float64,
    )
    kw = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    # Build 8-op square symmetry (maps (0.5, 0, 0) <-> (0, 0.5, 0))
    info = _write_synthetic_bgw_wfn(
        path, nk=3, kgrid=(2, 2, 1), kpoints=kpts, kweights=kw,
        with_inversion=False, **kwargs,
    )
    ops = [
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32),
        np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int32),
        np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.int32),
        np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.int32),
        np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.int32),
        np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32),
        np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int32),
        np.array([[0, -1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.int32),
    ]
    mtrx = np.zeros((48, 3, 3), dtype=np.int32)
    for i, op in enumerate(ops):
        mtrx[i] = op
    with h5py.File(path, "a") as f:
        f["mf_header/symmetry/ntran"][()] = np.int32(len(ops))
        f["mf_header/symmetry/mtrx"][...] = mtrx
    return info


# ---------------------------------------------------------------------------
# 1. P0-2: Multi-rank _small_host_qp gauge broadcast parity
# ---------------------------------------------------------------------------


def test_host_eigh_broadcast_rank0_parity(monkeypatch, mesh_2x2):
    """Rank 0 alone runs np.linalg.eigh and broadcasts exact (E, U) gauge to peers."""
    import common.collectives as coll
    import gw.gw_jax as gw_jax

    # Degenerate Hermitian Hamiltonian where independent LAPACK calls could flip gauge
    h_deg = np.zeros((2, 4, 4), dtype=np.complex128)
    h_deg[0] = np.diag([1.0, 1.0, 2.0, 2.0])
    h_deg[1] = np.diag([0.5, 0.5, 3.0, 3.0])

    # Run rank-0 arm and capture exact payload passed to broadcast_from_process
    sent: list[np.ndarray] = []
    monkeypatch.setattr(coll, "process_count", lambda: 2)
    monkeypatch.setattr(coll, "process_rank", lambda: 0)
    monkeypatch.setattr(coll, "agree_io_error", lambda err, **kw: None)

    def _fake_bcast_r0(arr, *, src_rank=0, mesh=None):
        assert src_rank == 0
        sent.append(np.array(arr, copy=True))
        return np.array(arr, copy=True)

    monkeypatch.setattr(coll, "broadcast_from_process", _fake_bcast_r0)
    e_r0, u_r0 = gw_jax._host_eigh_broadcast_rank0(h_deg, mesh_2x2)
    assert len(sent) == 2

    # On rank 1, np.linalg.eigh must NEVER be called; rank 1 receives rank 0's exact arrays
    monkeypatch.setattr(coll, "process_rank", lambda: 1)

    def _boom_eigh(_a):
        raise AssertionError("rank != 0 must not run local np.linalg.eigh")

    monkeypatch.setattr(np.linalg, "eigh", _boom_eigh)
    idx = [0]

    def _fake_bcast_r1(arr, *, src_rank=0, mesh=None):
        assert src_rank == 0
        # Non-source rank passes zeros; receives rank-0 payload
        assert np.all(arr == 0)
        out = sent[idx[0]]
        idx[0] += 1
        return out

    monkeypatch.setattr(coll, "broadcast_from_process", _fake_bcast_r1)
    e_r1, u_r1 = gw_jax._host_eigh_broadcast_rank0(h_deg, mesh_2x2)
    assert np.array_equal(e_r0, e_r1)
    assert np.array_equal(u_r0, u_r1)


# ---------------------------------------------------------------------------
# 2. P0-8 + P1-12 + P2-16 + P2-17 + P2-18: Metallic occ/ifmin/ifmax, mf_header,
#    QE ggen bounds, int32 scalars, nspin!=1 gate, data-file-schema.xml copy
# ---------------------------------------------------------------------------


def test_wfn_header_tables_metallic_bounds_cell_sym_int32_and_nspin_gate():
    """wfn_header_tables preserves metallic occ/ifmax, cell_symmetry, QE ggen bounds, int32 scalars."""
    from file_io.wfn_writer import _build_gspace_components, wfn_header_tables

    nk, nb = 2, 6
    occ_metal = np.array(
        [[[1.0, 1.0, 0.7, 0.3, 0.1, 0.0], [1.0, 1.0, 0.8, 0.2, 0.0, 0.0]]],
        dtype=np.float64,
    )
    crystal = SimpleNamespace(
        nspin=1,
        nspinor=1,
        num_electrons=6.0,
        nelec=3,
        ecutwfc=10.0,
        ecutrho=100.0,
        fft_grid=np.array([6, 6, 4], dtype=np.int32),
        bdot=np.eye(3, dtype=np.float64),
        ntran=1,
        cell_symmetry=1,
        sym_matrices=np.zeros((48, 3, 3), dtype=np.int32),
        translations=np.zeros((48, 3), dtype=np.float64),
        atom_crys=np.zeros((1, 3), dtype=np.float64),
        avec=np.eye(3, dtype=np.float64),
        bvec=np.eye(3, dtype=np.float64),
        alat=6.0,
        blat=2.0 * np.pi / 6.0,
        cell_volume=216.0,
        nat=1,
        atom_types=np.array([1], dtype=np.int32),
        occs=occ_metal,
        ifmin=np.array([[1, 1]], dtype=np.int32),
        ifmax=np.array([[5, 4]], dtype=np.int32),
    )
    crystal.sym_matrices[0] = np.eye(3, dtype=np.int32)

    # Even FFT grid [6, 6, 4]: symmetric QE bounds [-(N-1)//2, (N-1)//2] = [-2..2, -2..2, -1..1]
    # (must NOT contain asymmetric Nyquist +3 or +2!)
    gcomp = _build_gspace_components(crystal)
    assert int(gcomp[:, 0].min()) >= -2 and int(gcomp[:, 0].max()) <= 2
    assert int(gcomp[:, 2].min()) >= -1 and int(gcomp[:, 2].max()) <= 1

    # Default occupations=None preserves metallic occ and ifmin/ifmax verbatim
    tables = wfn_header_tables(
        crystal,
        kpoints=np.zeros((nk, 3), dtype=np.float64),
        weights=np.full(nk, 0.5, dtype=np.float64),
        kgrid=(2, 1, 1),
        nbands=nb,
        ngk=np.array([8, 8], dtype=np.int32),
        occupations=None,
    )
    assert np.array_equal(tables["mf_header/kpoints/occ"], occ_metal)
    assert np.array_equal(tables["mf_header/kpoints/ifmax"], np.array([[5, 4]], dtype=np.int32))
    assert int(tables["mf_header/symmetry/cell_symmetry"]) == 1
    assert np.asarray(tables["mf_header/versionnumber"]).dtype == np.int32
    assert np.asarray(tables["mf_header/kpoints/mnband"]).dtype == np.int32
    assert np.asarray(tables["mf_header/symmetry/cell_symmetry"]).dtype == np.int32

    # Updated metallic occupations recompute ifmin/ifmax from occ > 0 support (not hardcoded n_occ!)
    occ_new = np.array(
        [[1.0, 1.0, 0.9, 0.5, 0.2, 0.05], [1.0, 0.9, 0.1, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    tables2 = wfn_header_tables(
        crystal,
        kpoints=np.zeros((nk, 3), dtype=np.float64),
        weights=np.full(nk, 0.5, dtype=np.float64),
        kgrid=(2, 1, 1),
        nbands=nb,
        ngk=np.array([8, 8], dtype=np.int32),
        occupations=occ_new,
    )
    assert np.array_equal(tables2["mf_header/kpoints/ifmax"], np.array([[6, 3]], dtype=np.int32))

    # P2-16: nspin != 1 refuses with GATE qp_wfn_nspin
    crystal.nspin = 2
    with pytest.raises(ValueError, match="GATE qp_wfn_nspin"):
        wfn_header_tables(
            crystal,
            kpoints=np.zeros((nk, 3), dtype=np.float64),
            weights=np.full(nk, 0.5, dtype=np.float64),
            kgrid=(2, 1, 1),
            nbands=nb,
            ngk=np.array([8, 8], dtype=np.int32),
        )


def test_write_qp_wfn_verbatim_header_metallic_occ_and_schema_xml(tmp_path, mesh_2x2):
    """write_qp_wfn_h5 copies mf_header/gvecs verbatim, preserves metallic occ, and copies schema XML."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from file_io.qp_wfn import (
        QP_ENERGY_DEFINITION_ATTR,
        QP_ROT_WFN_FINGERPRINT_ATTR,
        QP_SOLVER_ATTR,
        QP_WFN_ATTR,
        QP_WFN_SCHEME,
        write_qp_wfn_h5,
    )
    from file_io.commit_state import COMMIT_STATE
    from file_io.sigma_output import SIGMA_EVAL_PROVENANCE_ATTR

    src_dir = tmp_path / "src_wfn"
    dst_dir = tmp_path / "dst_out"
    src_dir.mkdir()
    dst_dir.mkdir()
    src_wfn_path = src_dir / "WFN.h5"
    schema_xml = src_dir / "data-file-schema.xml"
    schema_xml.write_text("<qes:espresso>dummy</qes:espresso>\n", encoding="utf-8")

    info = _write_synthetic_bgw_wfn(
        src_wfn_path, nk=2, nbands=9, kgrid=(2, 1, 1),
        cell_symmetry=1, metallic=True, with_inversion=False, seed=7,
    )
    rng = np.random.default_rng(11)
    b0, b1 = 2, 7  # nb_active = 5 (indivisible by px=2!)
    U = np.stack([_random_unitary(rng, b1 - b0) for _ in range(2)], axis=0)
    E = np.linspace(-0.4, 0.9, (b1 - b0) * 2).reshape(2, b1 - b0)
    out_path = dst_dir / "WFN_qp.h5"

    with WfnLoader(str(src_wfn_path), mesh=mesh_2x2) as wfn:
        write_qp_wfn_h5(
            str(out_path),
            wfn=wfn,
            U_kmn=U,
            enk_active_qp_ry=E,
            band_start=b0,
            band_stop=b1,
            mesh=mesh_2x2,
            qp_solver="one_shot_dft",
            qp_energy_definition="eigh_hermitian_sigma_at_edft",
            sigma_eval_provenance="at_edft",
        )

    assert (dst_dir / "data-file-schema.xml").is_file()
    assert (dst_dir / "data-file-schema.xml").read_text(encoding="utf-8") == "<qes:espresso>dummy</qes:espresso>\n"

    with h5py.File(out_path, "r") as f:
        assert int(f[COMMIT_STATE][0]) == 1
        assert int(np.asarray(f["mf_header/symmetry/cell_symmetry"])) == 1
        assert np.array_equal(f["mf_header/gspace/components"][:], info["gspace_components"])
        assert np.array_equal(f["wfns/gvecs"][:], info["gvecs"])
        assert np.array_equal(f["mf_header/kpoints/occ"][:], info["occ"])
        assert np.array_equal(f["mf_header/kpoints/ifmin"][:], info["ifmin"])
        assert np.array_equal(f["mf_header/kpoints/ifmax"][:], info["ifmax"])
        assert f.attrs[QP_WFN_ATTR] == QP_WFN_SCHEME
        assert f.attrs["qp_wfn_source"] == os.path.abspath(str(src_wfn_path))
        assert len(str(f.attrs[QP_ROT_WFN_FINGERPRINT_ATTR])) == 64
        assert f.attrs[QP_SOLVER_ATTR] == "one_shot_dft"
        assert f.attrs[QP_ENERGY_DEFINITION_ATTR] == "eigh_hermitian_sigma_at_edft"
        assert f.attrs[SIGMA_EVAL_PROVENANCE_ATTR] == "at_edft"

        # Verify exact rotation on active bands [2:7] AND bit-exact inactive bands [0:2], [7:9]
        got_ri = f["wfns/coeffs"][:]
        got_c = got_ri[..., 0] + 1j * got_ri[..., 1]
        src_c = info["coeffs_c"]
        assert np.array_equal(got_c[:b0], src_c[:b0])
        assert np.array_equal(got_c[b1:], src_c[b1:])
        for ik in range(2):
            g0, g1 = int(info["starts"][ik]), int(info["starts"][ik + 1])
            want = np.einsum("mn,msg->nsg", U[ik], src_c[b0:b1, :, g0:g1])
            np.testing.assert_allclose(got_c[b0:b1, :, g0:g1], want, rtol=1e-12, atol=1e-12)
            # Norm conservation
            in_n2 = float(np.sum(np.abs(src_c[b0:b1, :, g0:g1]) ** 2))
            out_n2 = float(np.sum(np.abs(got_c[b0:b1, :, g0:g1]) ** 2))
            assert abs(out_n2 - in_n2) <= 1e-12 * max(1.0, in_n2)


# ---------------------------------------------------------------------------
# 3. P0-1 + P0-7: Streaming rotate_wfn_coefficients on IBZ rotations & nb_active % px != 0
# ---------------------------------------------------------------------------


def test_rotate_wfn_coefficients_streaming_ibz_and_nondivisible_nb(tmp_path, monkeypatch, mesh_2x2):
    """rotate_wfn_coefficients streams IBZ U_mnk via SlabIO without calling read_qp_rotations_artifact."""
    from ffi import _services
    _services.ensure_on_path()
    import symmetry_maps as _sm
    from wfn_loader import WfnLoader
    from file_io import restart_bundle as rb
    from file_io.qp_wfn import write_qp_rotations_h5
    from postprocess.rotate_wfn_to_qp import rotate_wfn_coefficients

    wfn_path = tmp_path / "WFN.h5"
    rot_path = tmp_path / "qp_wfn_rotations.h5"
    out_path = tmp_path / "WFN_qp.h5"
    info = _make_ibz_3k_2x2x1_wfn(wfn_path, nbands=9, metallic=True, seed=21)

    b0, b1 = 2, 7  # nb_active = 5 (indivisible by px=2!)
    rng = np.random.default_rng(99)
    with WfnLoader(str(wfn_path), mesh=mesh_2x2) as wfn:
        sym = wfn.symmetry()
        star_tables = _sm.star_tables_of(sym)
        kirr = np.asarray(sym.kirr_fullids, dtype=np.int32)
        U_ibz = np.stack([_random_unitary(rng, b1 - b0) for _ in range(int(wfn.nkpts))], axis=0)
        E_ibz_ry = np.linspace(-0.5, 0.8, int(wfn.nkpts) * (b1 - b0)).reshape(int(wfn.nkpts), b1 - b0)
        from file_io.kin_ion import broadcast_ibz_to_full_bz
        U_full = np.asarray(broadcast_ibz_to_full_bz(U_ibz, *star_tables))
        E_full_ry = np.asarray(broadcast_ibz_to_full_bz(E_ibz_ry, *star_tables))
        stored = write_qp_rotations_h5(
            str(rot_path),
            U_mnk=U_full,
            E_qp_nk=E_full_ry * 0.5,
            band_start=b0,
            band_stop=b1,
            kpoints_crys=np.asarray(sym.unfolded_kpts, dtype=np.float64),
            nkx=2, nky=2, nkz=1,
            kpoints_reduced=np.asarray(wfn.kpoints, dtype=np.float64),
            kirr_to_kfull=kirr,
            k_storage="ibz",
            star_tables=star_tables,
            source_wfn=wfn,
            qp_solver="self_consistent",
            qp_energy_definition="qsgw_hermitian_eigh",
            sigma_eval_provenance="at_eqp",
        )
        assert stored == "ibz"

    # Poison monolithic read_qp_rotations_artifact to prove streaming header+SlabIO path is used!
    monkeypatch.setattr(
        rb, "read_qp_rotations_artifact",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("monolithic artifact load called")),
    )

    kirr_ret = rotate_wfn_coefficients(
        str(wfn_path), str(rot_path), str(out_path), verbose=False, mesh=mesh_2x2,
    )
    assert np.array_equal(kirr_ret, kirr)

    with h5py.File(out_path, "r") as f:
        got_ri = f["wfns/coeffs"][:]
        got_c = got_ri[..., 0] + 1j * got_ri[..., 1]
        src_c = info["coeffs_c"]
        assert np.array_equal(got_c[:b0], src_c[:b0])
        assert np.array_equal(got_c[b1:], src_c[b1:])
        for ik in range(3):
            g0, g1 = int(info["starts"][ik]), int(info["starts"][ik + 1])
            want = np.einsum("mn,msg->nsg", U_ibz[ik], src_c[b0:b1, :, g0:g1])
            np.testing.assert_allclose(got_c[b0:b1, :, g0:g1], want, rtol=1e-12, atol=1e-12)
        assert f.attrs["qp_solver"] == "self_consistent"


# ---------------------------------------------------------------------------
# 4. P0-4: assert_committed rejects uncommitted qp_wfn_rotations.h5 / WFN_qp.h5
# ---------------------------------------------------------------------------


def test_assert_committed_rejects_uncommitted_rotations_and_qp_wfn(tmp_path, mesh_1x1):
    """Uncommitted (lorrax_io_committed=0) qp_wfn_rotations.h5 and WFN_qp.h5 are refused."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from file_io.commit_state import COMMIT_STATE, set_commit_state
    from file_io.qp_wfn import (
        qp_rotations_k_storage,
        validate_qp_wfn_h5,
        write_qp_rotations_h5,
        write_qp_wfn_h5,
    )
    from file_io.restart_bundle import (
        read_qp_rotations_artifact,
        read_qp_rotations_full_bz,
        read_qp_rotations_header,
        read_qp_rotations_metadata,
        read_qp_wfn_stamp,
        read_star_map,
    )

    wfn_path = tmp_path / "WFN.h5"
    rot_path = tmp_path / "qp_wfn_rotations.h5"
    qp_wfn_path = tmp_path / "WFN_qp.h5"
    _write_synthetic_bgw_wfn(
        wfn_path, nk=2, nbands=6, kgrid=(2, 1, 1), with_inversion=False, seed=5,
    )
    rng = np.random.default_rng(6)
    U = np.stack([_random_unitary(rng, 4) for _ in range(2)], axis=0)
    E = np.linspace(-0.5, 0.5, 8).reshape(2, 4)
    with WfnLoader(str(wfn_path), mesh=mesh_1x1) as wfn:
        sym = wfn.symmetry()
        write_qp_rotations_h5(
            str(rot_path), U_mnk=U, E_qp_nk=E * 0.5,
            band_start=1, band_stop=5,
            kpoints_crys=np.asarray(sym.unfolded_kpts, dtype=np.float64),
            nkx=2, nky=1, nkz=1,
            kpoints_reduced=np.asarray(wfn.kpoints, dtype=np.float64),
            kirr_to_kfull=np.asarray(sym.kirr_fullids, dtype=np.int32),
            k_storage="full", source_wfn=wfn,
        )
        write_qp_wfn_h5(
            str(qp_wfn_path), wfn=wfn, U_kmn=U, enk_active_qp_ry=E,
            band_start=1, band_stop=5, mesh=mesh_1x1,
        )

        # Flip COMMIT_STATE -> 0 on both files to simulate crashed collective write
        for p in (rot_path, qp_wfn_path):
            with h5py.File(p, "a") as h5:
                assert COMMIT_STATE in h5 and int(h5[COMMIT_STATE][0]) == 1
                set_commit_state(h5, False)

        for reader in (
            lambda: read_qp_rotations_metadata(str(rot_path)),
            lambda: read_qp_rotations_header(str(rot_path)),
            lambda: read_qp_rotations_artifact(str(rot_path)),
            lambda: read_qp_rotations_full_bz(str(rot_path)),
            lambda: read_star_map(str(rot_path), "U_mnk"),
            lambda: qp_rotations_k_storage(str(rot_path)),
            lambda: read_qp_wfn_stamp(str(qp_wfn_path)),
            lambda: validate_qp_wfn_h5(
                str(qp_wfn_path), wfn=wfn,
                expected_energies_ry=np.asarray(wfn.energies[0], dtype=np.float64),
                band_start=1, band_stop=5,
            ),
        ):
            with pytest.raises(ValueError, match="GATE io_global_commit"):
                reader()


# ---------------------------------------------------------------------------
# 5. P0-3: realpath(out) == realpath(src) refusal (never unlinks input!)
# ---------------------------------------------------------------------------


def test_inplace_overwrite_refusal_never_unlinks_source(tmp_path, mesh_1x1):
    """Output resolving to input WFN (directly or via symlink) is refused without touching source."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from file_io.qp_wfn import write_qp_wfn_h5
    from postprocess.rotate_wfn_to_qp import rotate_wfn_coefficients

    wfn_path = tmp_path / "WFN.h5"
    sym_link = tmp_path / "WFN_alias.h5"
    _write_synthetic_bgw_wfn(
        wfn_path, nk=2, nbands=6, kgrid=(2, 1, 1), with_inversion=False, seed=13,
    )
    sym_link.symlink_to(wfn_path)
    orig_bytes = wfn_path.read_bytes()

    U = np.broadcast_to(np.eye(4, dtype=np.complex128), (2, 4, 4)).copy()
    E = np.zeros((2, 4), dtype=np.float64)
    with WfnLoader(str(wfn_path), mesh=mesh_1x1) as wfn:
        for bad_out in (wfn_path, sym_link):
            with pytest.raises(ValueError, match="GATE qp_wfn_inplace_overwrite"):
                write_qp_wfn_h5(
                    str(bad_out), wfn=wfn, U_kmn=U, enk_active_qp_ry=E,
                    band_start=1, band_stop=5, mesh=mesh_1x1,
                )

    with pytest.raises((ValueError, RuntimeError), match="GATE qp_wfn_inplace_overwrite"):
        rotate_wfn_coefficients(
            str(wfn_path), str(tmp_path / "unused.h5"), str(sym_link),
            verbose=False, mesh=mesh_1x1,
        )

    assert wfn_path.is_file()
    assert wfn_path.read_bytes() == orig_bytes


# ---------------------------------------------------------------------------
# 6. P1-11: Unitarity & finiteness gates refuse before commit
# ---------------------------------------------------------------------------


def test_unitarity_and_finiteness_gates_refuse_before_commit(tmp_path, mesh_2x2):
    """Non-unitary U or non-finite U/E refuses loudly and leaves no WFN_qp.h5."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from file_io.qp_wfn import write_qp_wfn_h5

    wfn_path = tmp_path / "WFN.h5"
    _write_synthetic_bgw_wfn(
        wfn_path, nk=2, nbands=6, kgrid=(2, 1, 1), with_inversion=False, seed=17,
    )
    out_path = tmp_path / "WFN_qp.h5"
    E = np.zeros((2, 4), dtype=np.float64)

    with WfnLoader(str(wfn_path), mesh=mesh_2x2) as wfn:
        # Non-unitary U
        U_bad = np.broadcast_to(np.eye(4, dtype=np.complex128), (2, 4, 4)).copy()
        U_bad[0, 0, 0] = 1.5
        with pytest.raises((ValueError, RuntimeError), match="GATE qp_wfn_unitarity"):
            write_qp_wfn_h5(
                str(out_path), wfn=wfn, U_kmn=U_bad, enk_active_qp_ry=E,
                band_start=1, band_stop=5, mesh=mesh_2x2,
            )
        assert not out_path.exists()

        # Non-finite U
        U_nan = np.broadcast_to(np.eye(4, dtype=np.complex128), (2, 4, 4)).copy()
        U_nan[1, 2, 1] = np.nan
        with pytest.raises((ValueError, RuntimeError), match="GATE qp_wfn_finite"):
            write_qp_wfn_h5(
                str(out_path), wfn=wfn, U_kmn=U_nan, enk_active_qp_ry=E,
                band_start=1, band_stop=5, mesh=mesh_2x2,
            )
        assert not out_path.exists()

        # Non-finite E
        U_ok = np.broadcast_to(np.eye(4, dtype=np.complex128), (2, 4, 4)).copy()
        E_nan = E.copy()
        E_nan[0, 1] = np.inf
        with pytest.raises((ValueError, RuntimeError), match="GATE qp_wfn_finite"):
            write_qp_wfn_h5(
                str(out_path), wfn=wfn, U_kmn=U_ok, enk_active_qp_ry=E_nan,
                band_start=1, band_stop=5, mesh=mesh_2x2,
            )
        assert not out_path.exists()


# ---------------------------------------------------------------------------
# 7. P0-9: One-shot write_qp_wfn_oneshot reduces full-BZ to IBZ file wedge
# ---------------------------------------------------------------------------


def test_write_qp_wfn_oneshot_supports_ibz_reduction(tmp_path, mesh_2x2):
    """write_qp_wfn_oneshot writes WFN_qp.h5 on IBZ WFNs instead of silently skipping."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from gw.gw_config import QPSolver
    from gw.gw_output import write_qp_wfn_oneshot

    wfn_path = tmp_path / "WFN.h5"
    info = _make_ibz_3k_2x2x1_wfn(wfn_path, nbands=7, metallic=False, seed=31)
    rng = np.random.default_rng(33)
    b0, b1 = 1, 6  # nb_active = 5 (indivisible by px=2!)

    with WfnLoader(str(wfn_path), mesh=mesh_2x2) as wfn:
        sym = wfn.symmetry()
        nk_full = int(sym.unfolded_kpts.shape[0])
        assert nk_full == 4 and int(wfn.nkpts) == 3
        U_full = np.stack([_random_unitary(rng, b1 - b0) for _ in range(nk_full)], axis=0)
        E_full = np.linspace(-0.6, 0.7, nk_full * (b1 - b0)).reshape(nk_full, b1 - b0)
        write_qp_wfn_oneshot(
            U_full, E_full,
            wfn=wfn,
            band_slices=SimpleNamespace(b0=b0, b3=b1),
            input_dir=str(tmp_path),
            qp_solver=QPSolver.ONE_SHOT_DFT,
            mesh=mesh_2x2,
            sym=sym,
        )
        kirr = np.asarray(sym.kirr_fullids, dtype=np.int64)

    out_path = tmp_path / "WFN_qp.h5"
    assert out_path.is_file()
    with h5py.File(out_path, "r") as f:
        el_got = f["mf_header/kpoints/el"][0, :, b0:b1]
        np.testing.assert_allclose(el_got, E_full[kirr], rtol=0.0, atol=0.0)
        got_ri = f["wfns/coeffs"][:]
        got_c = got_ri[..., 0] + 1j * got_ri[..., 1]
        src_c = info["coeffs_c"]
        for ik in range(3):
            g0, g1 = int(info["starts"][ik]), int(info["starts"][ik + 1])
            want = np.einsum("mn,msg->nsg", U_full[kirr[ik]], src_c[b0:b1, :, g0:g1])
            np.testing.assert_allclose(got_c[b0:b1, :, g0:g1], want, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 8. Default policy: write_wfn_h5 defaults to False in gw_config
# ---------------------------------------------------------------------------


def test_write_wfn_h5_defaults_false_in_gw_config(tmp_path):
    """write_wfn_h5 defaults to False while explicit write_wfn_h5=true opts in."""
    from gw.gw_config import LorraxConfig, _DEFAULTS, read_lorrax_input

    assert _DEFAULTS["write_wfn_h5"] is False

    deck_default = tmp_path / "default.in"
    deck_default.write_text(
        "[cohsex]\n"
        "wfn_file = WFN.h5\n"
        "compute_mode = cohsex\n"
        "sys_dim = 3\n",
        encoding="utf-8",
    )
    p_default = read_lorrax_input(str(deck_default))
    assert p_default["write_wfn_h5"] is False
    cfg_default = LorraxConfig.from_input_file(
        str(deck_default), resolve_hardware=False, print_fn=lambda *a: None,
    )
    assert cfg_default.debug.write_wfn_h5 is False

    deck_optin = tmp_path / "optin.in"
    deck_optin.write_text(
        "[cohsex]\n"
        "wfn_file = WFN.h5\n"
        "compute_mode = cohsex\n"
        "sys_dim = 3\n"
        "write_wfn_h5 = true\n",
        encoding="utf-8",
    )
    p_optin = read_lorrax_input(str(deck_optin))
    assert p_optin["write_wfn_h5"] is True
    cfg_optin = LorraxConfig.from_input_file(
        str(deck_optin), resolve_hardware=False, print_fn=lambda *a: None,
    )
    assert cfg_optin.debug.write_wfn_h5 is True

    toml_default = tmp_path / "lorrax.toml"
    toml_default.write_text(
        "[system]\n"
        'coulomb_truncation = "none"\n'
        "[gw]\n"
        'calculation = "g0w0"\n',
        encoding="utf-8",
    )
    p_toml = read_lorrax_input(str(toml_default))
    assert p_toml["write_wfn_h5"] is False
    cfg_toml = LorraxConfig.from_input_file(
        str(toml_default), resolve_hardware=False, print_fn=lambda *a: None,
    )
    assert cfg_toml.debug.write_wfn_h5 is False


# ---------------------------------------------------------------------------
# 9. P1-10: 2D-sharded _orphan_row_gauge & _apply_gauge_2d_kernel parity
# ---------------------------------------------------------------------------


def test_orphan_row_gauge_2d_sharded_parity(tmp_path, mesh_2x2):
    """_orphan_row_gauge computes P(None,'x','y') D via panel_matmul with exact gauge rotation."""
    import jax
    from jax.sharding import PartitionSpec as P
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from file_io.qp_wfn import (
        _apply_gauge_2d_kernel,
        _orphan_row_gauge,
        _unitarity_check_2d_kernel,
        write_qp_wfn_h5,
    )

    # 3x3x1 grid with mirror (x,y)->(y,x) (no inversion): 6 spatial-IBZ k-points out of 9 full-BZ.
    # TRS pairs row 1=(1/3,0,0) with parent row 2=(-1/3,0,0) and row 3=(1/3,1/3,0) with parent row 5=(-1/3,-1/3,0),
    # creating genuine TR-orphan rows 1 and 3 with G0=0 so the symmetric G-sphere matches exactly.
    wfn_path = tmp_path / "WFN_orphan.h5"
    nb = 7
    b0, b1 = 1, 6  # nb_active = 5 (indivisible by px=2!)
    rng = np.random.default_rng(71)
    kpts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0 / 3.0, 0.0, 0.0],
            [-1.0 / 3.0, 0.0, 0.0],
            [1.0 / 3.0, 1.0 / 3.0, 0.0],
            [-1.0 / 3.0, 1.0 / 3.0, 0.0],
            [-1.0 / 3.0, -1.0 / 3.0, 0.0],
        ],
        dtype=np.float64,
    )
    g_sym = np.array(
        [[gx, gy, 0] for gx in (-1, 0, 1) for gy in (-1, 0, 1)],
        dtype=np.int32,
    )
    ng = int(g_sym.shape[0])  # 9 >= nb_active (5), closed under G -> -G
    info = _write_synthetic_bgw_wfn(
        wfn_path, nk=6, nbands=nb, kgrid=(3, 3, 1), kpoints=kpts,
        ngk=np.full(6, ng, dtype=np.int32), with_inversion=False, seed=73,
    )
    g_map = {tuple(row.tolist()): idx for idx, row in enumerate(g_sym)}
    mtrx = np.zeros((48, 3, 3), dtype=np.int32)
    mtrx[0] = np.eye(3, dtype=np.int32)
    mtrx[1] = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int32)

    # Orphan pairs (child, parent): (1, 2) and (3, 5)
    D_true = {}
    psi_tr_true = {}
    psi_child_true = {}
    with h5py.File(wfn_path, "r+") as f:
        f["mf_header/symmetry/ntran"][...] = np.int32(2)
        f["mf_header/symmetry/mtrx"][:] = mtrx
        f["wfns/gvecs"][:] = np.tile(g_sym, (6, 1))
        el_arr = f["mf_header/kpoints/el"][:]
        occ_arr = f["mf_header/kpoints/occ"][:]
        coeffs_ri = f["wfns/coeffs"][:]
        for c, p in ((1, 2), (3, 5)):
            el_arr[:, c, :] = el_arr[:, p, :]
            occ_arr[:, c, :] = occ_arr[:, p, :]
            gp0, gp1 = int(info["starts"][p]), int(info["starts"][p + 1])
            gc0, gc1 = int(info["starts"][c]), int(info["starts"][c + 1])
            raw_p = rng.standard_normal((ng, b1 - b0)) + 1j * rng.standard_normal((ng, b1 - b0))
            q_p, _ = np.linalg.qr(raw_p)
            psi_p = q_p.T[:, None, :]  # orthonormal active bands
            psi_tr = np.empty_like(psi_p)
            for ig, gvec in enumerate(g_sym):
                psi_tr[:, :, ig] = np.conj(psi_p[:, :, g_map[tuple((-gvec).tolist())]])
            d_c = _random_unitary(rng, b1 - b0)
            psi_c = np.einsum("mn,nsg->msg", d_c, psi_tr)
            D_true[c] = d_c
            psi_tr_true[c] = psi_tr
            psi_child_true[c] = psi_c
            coeffs_ri[b0:b1, :, gp0:gp1, 0] = psi_p.real
            coeffs_ri[b0:b1, :, gp0:gp1, 1] = psi_p.imag
            coeffs_ri[b0:b1, :, gc0:gc1, 0] = psi_c.real
            coeffs_ri[b0:b1, :, gc0:gc1, 1] = psi_c.imag
        f["mf_header/kpoints/el"][:] = el_arr
        f["mf_header/kpoints/occ"][:] = occ_arr
        f["wfns/coeffs"][:] = coeffs_ri

    with WfnLoader(str(wfn_path), mesh=mesh_2x2) as wfn:
        gauge = _orphan_row_gauge(wfn, mesh=mesh_2x2, band_start=b0, band_stop=b1)
        assert sorted(gauge.keys()) == [1, 3]
        for c in (1, 3):
            d_dev = gauge[c]
            assert d_dev.sharding.spec == P(None, "x", "y")
            d_host = np.asarray(jax.device_get(d_dev))[0, : b1 - b0, : b1 - b0]
            # D[m, n] = <stored[m] | unfolded[n]> = conj(D_true[m, n]) so unfolded[n] = sum_m D[m,n] stored[m]
            np.testing.assert_allclose(d_host, D_true[c].conj(), rtol=1e-12, atol=1e-12)
            nb_pad = int(d_dev.shape[1])
            fin, err = _unitarity_check_2d_kernel(mesh_2x2, nb_pad, 64 * 1024)(d_dev)
            assert bool(jax.device_get(fin))
            assert float(jax.device_get(err)) < 1e-12

        U_kmn = np.stack([_random_unitary(rng, b1 - b0) for _ in range(6)], axis=0)
        U_kmn[1] = np.conj(U_kmn[2])
        U_kmn[3] = np.conj(U_kmn[5])
        E_k = np.linspace(-0.4, 0.5, 6 * (b1 - b0)).reshape(6, b1 - b0)
        out_path = tmp_path / "WFN_orphan_qp.h5"
        write_qp_wfn_h5(
            str(out_path),
            wfn=wfn,
            U_kmn=U_kmn,
            enk_active_qp_ry=E_k,
            band_start=b0,
            band_stop=b1,
            mesh=mesh_2x2,
        )
        assert callable(_apply_gauge_2d_kernel)

    # Verify both orphan rows' rotated coefficients equal U_kmn[c] applied to the unfolded TR state
    # (equivalently (D_true[c].conj() @ U_kmn[c]) applied to stored psi_child_true[c])
    with h5py.File(out_path, "r") as f:
        for c in (1, 3):
            gc0, gc1 = int(info["starts"][c]), int(info["starts"][c + 1])
            got_ri = f["wfns/coeffs"][b0:b1, :, gc0:gc1, :]
            got_c = got_ri[..., 0] + 1j * got_ri[..., 1]
            want_unfolded = np.einsum("mn,msg->nsg", U_kmn[c], psi_tr_true[c])
            want_via_d = np.einsum("mn,msg->nsg", D_true[c].conj() @ U_kmn[c], psi_child_true[c])
            np.testing.assert_allclose(got_c, want_unfolded, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(got_c, want_via_d, rtol=1e-11, atol=1e-11)
