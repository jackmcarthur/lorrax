"""Unit tests for Feature 1: Safe Native Cross-Geometry QSGW Seeding.

Covers:
1. Exact full-BZ k-point bijection (permutation, umklapp G0 != 0, seam wrap)
   and exact Miller-index matching (permutation, sphere-size mismatch, umklapp).
2. End-to-end exact gauge/unitary invariance + G permutation + sphere-size
   mismatch + umklapp G0 != 0 + broken symmetry (nk_irr_old != nk_irr_new,
   permuted full-BZ order) on BOTH P=1 (cpu_mesh_1x1) and P=4 (cpu_mesh_2x2),
   for divisible and non-divisible band counts, proving zero monolithic
   artifact load (read_qp_rotations_artifact poisoned) and scale-out band
   tiling parity.
3. Non-trivial little-group symmetrization on the new geometry (P=1 and P=4).
4. Spinor (nspinor=2) & rectangular band windows (N_old < N_new with smooth
   DFT fallback on extra bands, and N_old > N_new), plus nspinor/bispinor
   provenance round-trip.
5. Default unchanged refusal when sc_initial_qp_wfn_file is unset, and
   same-geometry fast-path when wfn_fingerprint(old_wfn) == wfn_fingerprint(new_wfn).
6. All config / TOML / dynsig / negative-control gates:
   - GATE sc_seed_wfn_requires_rotations (INI + TOML)
   - qp_solver != self_consistent refusal
   - GATE sc_seed_wfn_missing
   - Mismatched old_wfn vs artifact fingerprint
   - GATE sc_seed_transfer_mismatch (nspinor, bispinor, lattice, kgrid, b0 != 0,
     retired sc_seed_policy)
   - GATE sc_seed_transfer_gvecs (disjoint spheres, duplicate G-vectors)
   - GATE sc_seed_transfer_overlap (sigma_min < 0.1 refuse, sigma_max > 1.01 refuse,
     0.1 <= sigma_min < 0.7 warn without refusal)
   - GATE sc_seed_transfer_hermiticity
   - Hard sc_checkpoint.h5 isolation (_read_sc_checkpoint skips sibling without
     opening; _sc_checkpoint_identity excludes sc_initial_qp_wfn_file).
"""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P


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


def _orthonormal_columns(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """Return ``(rows, cols)`` complex128 matrix with orthonormal columns."""
    assert rows >= cols
    a = rng.standard_normal((rows, cols)) + 1j * rng.standard_normal((rows, cols))
    q, _ = np.linalg.qr(a, mode="reduced")
    return q.astype(np.complex128)


def _random_real_orthogonal(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.standard_normal((n, n))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d = np.where(d == 0.0, 1.0, d)
    return (q * d[None, :]).astype(np.complex128)


def _trs_orthonormal_bands(
    rng: np.random.Generator,
    g_sphere: np.ndarray,
    k_crys: np.ndarray,
    nbands: int,
) -> np.ndarray:
    """Build ``(nbands, 1, ng)`` complex orthonormal bands obeying TRS ``c(-G-2k) = c*(G)``."""
    g = np.asarray(g_sphere, dtype=np.int32)
    ng = int(g.shape[0])
    two_k = np.rint(2.0 * np.asarray(k_crys, dtype=np.float64)).astype(np.int32)
    is_trim = bool(np.max(np.abs(2.0 * np.asarray(k_crys, dtype=np.float64) - two_k)) < 1e-8)
    if not is_trim:
        q = _orthonormal_columns(rng, ng, nbands)
        return q.T.reshape(nbands, 1, ng)

    g_map = {tuple(int(x) for x in g[i]): i for i in range(ng)}
    # Real-to-complex isometric basis B (ng, ng): each self-partner gets e_i; each
    # pair (i < j) gets (e_i + e_j)/sqrt(2) and 1j*(e_i - e_j)/sqrt(2).
    basis = np.zeros((ng, ng), dtype=np.complex128)
    col = 0
    seen: set[int] = set()
    inv_s2 = 1.0 / np.sqrt(2.0)
    for i in range(ng):
        if i in seen:
            continue
        partner_g = tuple(int(-g[i, d] - two_k[d]) for d in range(3))
        j = g_map.get(partner_g)
        assert j is not None, f"G-sphere not closed under TRS at k={k_crys}: missing {partner_g}"
        seen.add(i)
        seen.add(j)
        if i == j:
            basis[i, col] = 1.0
            col += 1
        else:
            basis[i, col] = inv_s2
            basis[j, col] = inv_s2
            basis[i, col + 1] = 1j * inv_s2
            basis[j, col + 1] = -1j * inv_s2
            col += 2
    assert col == ng
    r_mat = rng.standard_normal((ng, nbands))
    q_real, _ = np.linalg.qr(r_mat, mode="reduced")
    c_cols = basis @ q_real  # (ng, nbands) orthonormal & strictly TRS-invariant!
    return c_cols.T.reshape(nbands, 1, ng)


_C4V_2D_OPS = [
    np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32),
    np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int32),
    np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.int32),
    np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.int32),
    np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.int32),
    np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32),
    np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int32),
    np.array([[0, -1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.int32),
]


def _base_g_pool(limit_xy: int = 2, limit_z: int = 1) -> np.ndarray:
    return np.array(
        [[gx, gy, gz]
         for gx in range(-limit_xy, limit_xy + 1)
         for gy in range(-limit_xy, limit_xy + 1)
         for gz in range(-limit_z, limit_z + 1)],
        dtype=np.int32,
    )


def _write_bgw_wfn(
    path: Path,
    *,
    kpoints: np.ndarray,
    kweights: np.ndarray,
    kgrid: tuple[int, int, int],
    nbands: int,
    gvecs_per_k: list[np.ndarray],
    coeffs_per_k: list[np.ndarray],
    energies_kn: np.ndarray,
    nspin: int = 1,
    nspinor: int = 1,
    alat: float = 6.0,
    avec: np.ndarray | None = None,
    sym_ops: list[np.ndarray] | None = None,
    fft_grid: tuple[int, int, int] = (10, 10, 6),
    n_occ: int = 2,
    atom_positions: np.ndarray | None = None,
) -> None:
    """Write a valid committed BGW-format WFN.h5 with exact user-supplied ψ and G-spheres."""
    from file_io.commit_state import set_commit_state

    nk = int(kpoints.shape[0])
    assert len(gvecs_per_k) == nk and len(coeffs_per_k) == nk
    ngk = np.array([int(g.shape[0]) for g in gvecs_per_k], dtype=np.int32)
    ngktot = int(np.sum(ngk))
    ngkmax = int(np.max(ngk))

    avec_arr = np.eye(3, dtype=np.float64) if avec is None else np.asarray(avec, dtype=np.float64)
    bvec_arr = np.linalg.inv(avec_arr).T
    blat = 2.0 * np.pi / float(alat)
    celvol = abs(float(np.linalg.det(avec_arr))) * (float(alat) ** 3)
    recvol = (2.0 * np.pi) ** 3 / celvol
    adot = avec_arr @ avec_arr.T * (float(alat) ** 2)
    bdot = bvec_arr @ bvec_arr.T * (blat ** 2)

    if sym_ops is None:
        sym_ops = [np.eye(3, dtype=np.int32)]
    ntran = len(sym_ops)
    mtrx = np.zeros((48, 3, 3), dtype=np.int32)
    tnp = np.zeros((48, 3), dtype=np.float64)
    for i, op in enumerate(sym_ops):
        mtrx[i] = op

    gvecs_flat = np.concatenate([np.asarray(g, dtype=np.int32) for g in gvecs_per_k], axis=0)
    coeffs_flat = np.zeros((nbands, nspinor, ngktot), dtype=np.complex128)
    off = 0
    for ik in range(nk):
        c_k = np.asarray(coeffs_per_k[ik], dtype=np.complex128)
        assert c_k.shape == (nbands, nspinor, int(ngk[ik]))
        coeffs_flat[:, :, off:off + int(ngk[ik])] = c_k
        off += int(ngk[ik])
    coeffs_ri = np.stack([coeffs_flat.real, coeffs_flat.imag], axis=-1).astype(np.float64)

    el = np.asarray(energies_kn, dtype=np.float64)[None, :, :]
    occ = np.zeros((nspin, nk, nbands), dtype=np.float64)
    occ[:, :, :n_occ] = 1.0
    ifmin = np.ones((nspin, nk), dtype=np.int32)
    ifmax = np.full((nspin, nk), int(n_occ), dtype=np.int32)

    apos = (
        np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        if atom_positions is None
        else np.asarray(atom_positions, dtype=np.float64)
    )
    nat = int(apos.shape[0])
    gspace = _base_g_pool(2, 1)

    with h5py.File(path, "w") as f:
        f.create_dataset("mf_header/versionnumber", data=np.int32(1))
        f.create_dataset("mf_header/flavor", data=np.int32(2))
        kp = "mf_header/kpoints/"
        f.create_dataset(kp + "nspin", data=np.int32(nspin))
        f.create_dataset(kp + "nspinor", data=np.int32(nspinor))
        f.create_dataset(kp + "nrk", data=np.int32(nk))
        f.create_dataset(kp + "mnband", data=np.int32(nbands))
        f.create_dataset(kp + "ngkmax", data=np.int32(ngkmax))
        f.create_dataset(kp + "ecutwfc", data=np.float64(12.0))
        f.create_dataset(kp + "kgrid", data=np.array(kgrid, dtype=np.int32))
        f.create_dataset(kp + "shift", data=np.zeros(3, dtype=np.float64))
        f.create_dataset(kp + "ngk", data=ngk)
        f.create_dataset(kp + "w", data=np.asarray(kweights, dtype=np.float64))
        f.create_dataset(kp + "rk", data=np.asarray(kpoints, dtype=np.float64))
        f.create_dataset(kp + "el", data=el)
        f.create_dataset(kp + "occ", data=occ)
        f.create_dataset(kp + "ifmin", data=ifmin)
        f.create_dataset(kp + "ifmax", data=ifmax)

        gs = "mf_header/gspace/"
        f.create_dataset(gs + "ng", data=np.int32(gspace.shape[0]))
        f.create_dataset(gs + "ecutrho", data=np.float64(48.0))
        f.create_dataset(gs + "FFTgrid", data=np.array(fft_grid, dtype=np.int32))
        f.create_dataset(gs + "components", data=gspace)

        sy = "mf_header/symmetry/"
        f.create_dataset(sy + "ntran", data=np.int32(ntran))
        f.create_dataset(sy + "cell_symmetry", data=np.int32(0))
        f.create_dataset(sy + "mtrx", data=mtrx)
        f.create_dataset(sy + "tnp", data=tnp)

        cr = "mf_header/crystal/"
        f.create_dataset(cr + "nat", data=np.int32(nat))
        f.create_dataset(cr + "alat", data=np.float64(alat))
        f.create_dataset(cr + "blat", data=np.float64(blat))
        f.create_dataset(cr + "celvol", data=np.float64(celvol))
        f.create_dataset(cr + "recvol", data=np.float64(recvol))
        f.create_dataset(cr + "avec", data=avec_arr)
        f.create_dataset(cr + "bvec", data=bvec_arr)
        f.create_dataset(cr + "adot", data=adot)
        f.create_dataset(cr + "bdot", data=bdot)
        f.create_dataset(cr + "apos", data=apos)
        f.create_dataset(cr + "atyp", data=np.ones(nat, dtype=np.int32))

        f.create_dataset("wfns/gvecs", data=gvecs_flat)
        f.create_dataset("wfns/coeffs", data=coeffs_ri)
        set_commit_state(f, True)


def _make_symmetric_2x2x1_wfn(
    path: Path,
    *,
    nbands: int = 8,
    nspinor: int = 1,
    n_occ: int = 2,
    alat: float = 6.0,
    seed: int = 11,
    degenerate_pair: tuple[int, int] | None = (2, 3),
    sym_ops: list[np.ndarray] | None = None,
) -> dict:
    """Build a 2x2x1 WFN (3-k IBZ with C4v or 4-k full BZ with C1) whose G-spheres close under symmetry."""
    rng = np.random.default_rng(seed)
    use_sym = _C4V_2D_OPS if sym_ops is None else sym_ops
    if len(use_sym) > 1:
        kpoints = np.array(
            [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]],
            dtype=np.float64,
        )
        kweights = np.array([0.25, 0.50, 0.25], dtype=np.float64)
    else:
        kpoints = np.array(
            [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 0.5, 0.0]],
            dtype=np.float64,
        )
        kweights = np.full(4, 0.25, dtype=np.float64)

    nk = int(kpoints.shape[0])
    # Symmetry-closed G-spheres in xy: |Gx|, |Gy| <= 2, |Gz| <= 1 => 75 G-vectors!
    # At k=(0.5, 0, 0), under R*(k+G) = k'+G', shift requires |k+G| closure -> take sphere closed under C4v + k-shifts.
    # For k in {0, 0.5}^2 x {0}, closed cube of |k_i + G_i| <= 2.1:
    gvecs_per_k = []
    for ik in range(nk):
        k = kpoints[ik]
        gs = []
        for gx in range(-3, 4):
            for gy in range(-3, 4):
                for gz in range(-1, 2):
                    kg = k + np.array([gx, gy, gz], dtype=np.float64)
                    if float(np.dot(kg, kg)) <= 4.3:
                        gs.append([gx, gy, gz])
        gvecs_per_k.append(np.array(gs, dtype=np.int32))

    energies = np.zeros((nk, nbands), dtype=np.float64)
    coeffs_per_k = []
    for ik in range(nk):
        e_k = np.linspace(-0.6, 1.4, nbands) + 0.04 * ik
        if degenerate_pair is not None:
            i0, i1 = degenerate_pair
            e_k[i1] = e_k[i0]
        energies[ik] = e_k
        ng = int(gvecs_per_k[ik].shape[0])
        if nspinor == 1:
            coeffs_per_k.append(
                _trs_orthonormal_bands(rng, gvecs_per_k[ik], kpoints[ik], nbands)
            )
        else:
            q = _orthonormal_columns(rng, nspinor * ng, nbands)
            coeffs_per_k.append(q.T.reshape(nbands, nspinor, ng))

    _write_bgw_wfn(
        path,
        kpoints=kpoints,
        kweights=kweights,
        kgrid=(2, 2, 1),
        nbands=nbands,
        gvecs_per_k=gvecs_per_k,
        coeffs_per_k=coeffs_per_k,
        energies_kn=energies,
        nspin=1,
        nspinor=nspinor,
        alat=alat,
        sym_ops=use_sym,
        n_occ=n_occ,
    )
    return {
        "kpoints": kpoints,
        "gvecs_per_k": gvecs_per_k,
        "coeffs_per_k": coeffs_per_k,
        "energies": energies,
    }


def _build_sc_inputs(
    new_wfn,
    mesh,
    *,
    input_dir: str,
    band_start: int = 0,
    band_stop: int = 6,
    bispinor: bool = False,
    sc_on_ibz: bool = False,
    initial_state_role: str = "external_qp_geometry_transfer",
    initial_seed_path: str | None = None,
    initial_seed_wfn_path: str | None = None,
    deck_file: str | None = None,
):
    """Build a genuine SCInputs wired to a real WfnLoader, SymMaps, BandSlices, and Mesh."""
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import KStarMap
    from common.wfn_transforms import get_enk_bandrange
    from gw.band_partition import BandPartition
    from gw.gw_config import SCConfig
    from gw.sc_iteration import SCInputs
    from gw.wavefunction_bundle import BandSlices, Wavefunctions

    sym = new_wfn.symmetry()
    nb_wfn = int(new_wfn.nbands)
    n_occ = int(new_wfn.nelec)
    slices = BandSlices.from_band_edges(
        int(band_start), int(band_start), int(n_occ), int(band_stop), int(nb_wfn),
    )
    enk_full, _ = get_enk_bandrange(
        new_wfn, sym, (0, nb_wfn), (0, nb_wfn), nspinor=int(new_wfn.nspinor),
    )
    enk_full = np.asarray(enk_full, dtype=np.float64)
    occ_full = np.zeros_like(enk_full)
    occ_full[:, :n_occ] = 1.0
    wfns_dft = Wavefunctions(
        enk=jnp.asarray(enk_full, dtype=jnp.float64),
        occ=jnp.asarray(occ_full, dtype=jnp.float64),
        slices=slices,
    )
    kstar = None
    if sc_on_ibz:
        kstar_io = KStarMap.from_sym(sym, int(new_wfn.ntran))
        if not kstar_io.is_identity:
            kstar = kstar_io

    nb_active = int(band_stop) - int(band_start)
    nk_full = int(sym.unfolded_kpts.shape[0])
    sc_cfg = SCConfig(
        max_iter=5,
        tol_ev=1e-4,
        accelerator="anderson",
        history_depth=4,
        dump_dir=None,
        initial_qp_rotations_file=initial_seed_path,
        initial_qp_wfn_file=(initial_seed_wfn_path if initial_seed_path else None),
    )
    cfg = SimpleNamespace(
        sc=sc_cfg,
        bispinor=bool(bispinor),
        bispinor_gw="full_tangential" if bispinor else "scalar",
        input_file=deck_file,
        screening=SimpleNamespace(occ_broadening_ev=0.0, diagrams="w_rpa"),
        sigma=SimpleNamespace(out_of_grid="cover"),
        memory=SimpleNamespace(per_device_gb=0.0),
        occ_smearing_family=None,
        occ_broadening_ry=0.0,
        occupation_clamp_tol=1e-10,
        sc_on_ibz=bool(sc_on_ibz),
    )
    meta = SimpleNamespace(
        nelec=int(new_wfn.nelec),
        nspinor=int(new_wfn.nspinor),
        kgrid=tuple(int(x) for x in new_wfn.kgrid),
        nk_tot=nk_full,
        b_id_4_user=nb_wfn,
    )
    return SCInputs(
        wfns_dft=wfns_dft,
        V_q=jnp.zeros((1,), dtype=jnp.float64),
        kin_ion_dft=jnp.zeros((nk_full, nb_active, nb_active), dtype=jnp.complex128),
        head_channel=None,
        quad=None,
        e_ref=0.0,
        static_head_terms=None,
        head_resolver=None,
        screening_model_fn=lambda *_a, **_k: None,
        config=cfg,
        meta=meta,
        mesh_xy=mesh,
        sym=sym,
        wfn=new_wfn,
        centroid_indices=None,
        band_slices=slices,
        input_dir=str(input_dir),
        partition=BandPartition.all_protected(nb_active),
        e_dft_active_kn_ry=jnp.asarray(enk_full[:, band_start:band_stop], dtype=jnp.float64),
        valence_mask_active_kn=jnp.asarray(occ_full[:, band_start:band_stop] > 0.5),
        material_class="insulator",
        kstar=kstar,
        initial_state_role=initial_state_role,
        initial_seed_path=initial_seed_path,
        initial_seed_wfn_path=initial_seed_wfn_path,
        print_fn=lambda *_a, **_k: None,
        record_fn=lambda *_a, **_k: None,
    )


def _write_rotations_from_wfn(
    rot_path: Path,
    wfn,
    *,
    U_full: np.ndarray,
    E_full_ry: np.ndarray,
    band_start: int = 0,
    band_stop: int | None = None,
    k_storage: str = "full",
    nspinor: int | None = None,
    bispinor: bool | None = None,
    sc_seed_policy: dict | None = None,
    group: str = "qp_rotations",
) -> str:
    from ffi import _services
    _services.ensure_on_path()
    import symmetry_maps as _sm
    from file_io.qp_wfn import write_qp_rotations_h5

    sym = wfn.symmetry()
    b1 = int(band_stop) if band_stop is not None else int(band_start) + int(U_full.shape[1])
    return write_qp_rotations_h5(
        str(rot_path),
        U_mnk=U_full,
        E_qp_nk=np.asarray(E_full_ry, dtype=np.float64) * 0.5,
        band_start=int(band_start),
        band_stop=b1,
        kpoints_crys=np.asarray(sym.unfolded_kpts, dtype=np.float64),
        nkx=int(wfn.kgrid[0]),
        nky=int(wfn.kgrid[1]),
        nkz=int(wfn.kgrid[2]),
        kpoints_reduced=np.asarray(wfn.kpoints, dtype=np.float64),
        kirr_to_kfull=np.asarray(sym.kirr_fullids, dtype=np.int32),
        k_storage=k_storage,
        star_tables=_sm.star_tables_of(sym),
        source_wfn=wfn,
        qp_solver="self_consistent",
        qp_energy_definition="qsgw_hermitian_eigh",
        sigma_eval_provenance="at_eqp",
        nspinor=nspinor,
        bispinor=bispinor,
        sc_seed_policy=sc_seed_policy,
        group=group,
    )


# ---------------------------------------------------------------------------
# 1. Exact full-BZ k-point bijection & umklapp Miller-index matching
# ---------------------------------------------------------------------------


def test_match_kpoints_full_bz_permutation_umklapp_and_seam():
    from gw.sc_seed_transfer import match_kpoints_full_bz

    old_kpts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.5, 0.5, 0.0],
            [-1.0e-17, 0.25, 0.75],
            [1.0 - 2.0e-8, 0.75, 0.25],
        ],
        dtype=np.float64,
    )
    perm = np.array([3, 0, 5, 2, 4, 1], dtype=np.int64)
    shifts = np.array(
        [
            [1, -1, 0],
            [0, 0, 0],
            [-1, 0, 2],
            [0, 1, -1],
            [0, 0, 1],
            [-1, 1, 0],
        ],
        dtype=np.int32,
    )
    new_kpts = old_kpts[perm] + shifts
    # Seam perturbation: old_kpts[5, 0] = 1 - 2e-8 -> shifted by -1 gives -2e-8, nudge across 0 to +2e-8
    new_kpts[2, 0] += 4.0e-8

    kf_old, g0 = match_kpoints_full_bz(old_kpts, new_kpts, tol=1e-6)
    assert np.array_equal(kf_old, perm)
    assert np.array_equal(g0, shifts)


def test_match_kpoints_full_bz_negative_controls():
    from gw.sc_seed_transfer import match_kpoints_full_bz

    k_old = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    # Different nk
    with pytest.raises(ValueError, match="GATE sc_seed_transfer_mismatch"):
        match_kpoints_full_bz(k_old, np.zeros((3, 3), dtype=np.float64))
    # Shifted k-grid (no match)
    with pytest.raises(ValueError, match="GATE sc_seed_transfer_mismatch"):
        match_kpoints_full_bz(k_old, k_old + 0.1)
    # Non-bijective (duplicate target)
    with pytest.raises(ValueError, match="GATE sc_seed_transfer_mismatch"):
        match_kpoints_full_bz(k_old, np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))


def test_match_gvecs_umklapp_permutation_sphere_mismatch_and_errors():
    from gw.sc_seed_transfer import match_gvecs_umklapp

    g_old = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [2, 1, -1]],
        dtype=np.int32,
    )
    g0 = np.array([1, -1, 0], dtype=np.int32)
    # Common subset shifted by -g0, permuted, plus extra non-overlapping G-vectors
    g_new = np.array(
        [
            [9, 9, 9],
            [-1, 2, 0],     # + g0 -> [0, 1, 0] (old idx 2)
            [-1, 1, 0],     # + g0 -> [0, 0, 0] (old idx 0)
            [1, 2, -1],     # + g0 -> [2, 1, -1] (old idx 4)
            [-8, -8, -8],
        ],
        dtype=np.int32,
    )
    idx_o, idx_n = match_gvecs_umklapp(g_old, g_new, g0)
    assert idx_o.size == 3
    assert np.array_equal(g_old[idx_o], g_new[idx_n] + g0[None, :])

    # Disjoint spheres -> empty intersection
    idx_o2, idx_n2 = match_gvecs_umklapp(g_old, g_old + 50, np.zeros(3, dtype=np.int32))
    assert idx_o2.size == 0 and idx_n2.size == 0

    # Duplicate Miller indices refuse with GATE sc_seed_transfer_gvecs
    g_dup = np.array([[0, 0, 0], [0, 0, 0]], dtype=np.int32)
    with pytest.raises(ValueError, match="GATE sc_seed_transfer_gvecs"):
        match_gvecs_umklapp(g_dup, g_old, np.zeros(3, dtype=np.int32))


# ---------------------------------------------------------------------------
# 2. Exact gauge invariance + G perm + sphere mismatch + umklapp + broken sym
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_fixture,nb_active", [
    ("cpu_mesh_1x1", 5),
    ("cpu_mesh_2x2", 8),
    ("cpu_mesh_2x2", 5),  # non-divisible nb_active on 2x2 mesh!
])
def test_exact_gauge_invariance_broken_sym_umklapp_and_streaming(
    tmp_path, monkeypatch, request, mesh_fixture, nb_active,
):
    """Exact unitary rotation + G perm + sphere-size mismatch + umklapp + broken sym.

    Verifies:
    - Eigenvalues of transferred H_new match E_old_QP to < 1e-12 Ry on P=1 and P=4
    - H_new matches W^H H_old W to < 1e-12 Ry
    - Zero monolithic U_mnk read (read_qp_rotations_artifact poisoned)
    - Sentinel-adjacent G slot (-1 pad index) never aliases last G-vector
    - Carry sharding matches _carry_sharding(nb_active, mesh)
    """
    from ffi import _services
    _services.ensure_on_path()
    import symmetry_maps as _sm
    from wfn_loader import WfnLoader
    from file_io import restart_bundle as rb
    from file_io.kin_ion import broadcast_ibz_to_full_bz
    from gw.sc_iteration import _carry_sharding
    from gw.sc_seed_transfer import transfer_qp_hamiltonian_from_wfn

    mesh = request.getfixturevalue(mesh_fixture)
    nbands = max(nb_active + 2, 8)
    old_wfn_path = tmp_path / "WFN_old.h5"
    new_wfn_path = tmp_path / "WFN_new.h5"
    rot_path = tmp_path / "sigma_mnk.h5"

    # Symmetric 2x2x1 old WFN (3 IBZ k-points, 4 full-BZ k-points) with degenerate pair (2, 3)
    _make_symmetric_2x2x1_wfn(
        old_wfn_path, nbands=nbands, nspinor=1, n_occ=2, seed=101 + nb_active,
        degenerate_pair=(2, 3), sym_ops=_C4V_2D_OPS,
    )

    rng = np.random.default_rng(202 + nb_active)
    with WfnLoader(str(old_wfn_path), mesh=mesh) as old_wfn:
        old_sym = old_wfn.symmetry()
        star_tables = _sm.star_tables_of(old_sym)
        nk_irr_old = int(old_wfn.nkpts)
        nk_full = int(old_sym.unfolded_kpts.shape[0])
        assert nk_irr_old == 3 and nk_full == 4

        # Build star-consistent TRS-symmetric U_old (real orthogonal in real TRS basis
        # at TRIM points) and E_old_qp stored in IBZ mode.
        U_ibz = np.stack(
            [_random_real_orthogonal(rng, nb_active) for _ in range(nk_irr_old)],
            axis=0,
        )
        E_ibz_ry = np.stack(
            [np.linspace(-0.7, 1.8, nb_active) + 0.05 * ik for ik in range(nk_irr_old)],
            axis=0,
        )
        U_full = np.asarray(broadcast_ibz_to_full_bz(U_ibz, *star_tables), dtype=np.complex128)
        E_full_ry = np.asarray(broadcast_ibz_to_full_bz(E_ibz_ry, *star_tables), dtype=np.float64)
        stored = _write_rotations_from_wfn(
            rot_path, old_wfn, U_full=U_full, E_full_ry=E_full_ry,
            band_start=0, band_stop=nb_active, k_storage="ibz",
            nspinor=1, bispinor=False,
        )
        assert stored == "ibz"

        # Extract unfolded old wavefunctions and energies on full BZ
        old_kpts_full = np.asarray(old_sym.unfolded_kpts, dtype=np.float64)
        old_ngk_full = np.asarray(old_wfn.ngk_valid(k="full_bz"), dtype=np.int32)
        old_gvecs_full = np.asarray(old_wfn.gvecs(k="full_bz"), dtype=np.int32)
        psi_old_full = np.asarray(jax.device_get(old_wfn.load(bands=(0, nbands), k="full_bz")))
        e_old_dft_full = np.asarray(old_wfn.energies[0], dtype=np.float64)[
            np.asarray(old_sym.irr_idx_k, dtype=np.int64)
        ]

    # Build broken-symmetry WFN_new (ntran=1, nk_irr_new=4 != nk_irr_old=3):
    # - Permuted full-BZ k order
    # - Non-zero umklapp shift G0 on two k-points
    # - Arbitrary unitary gauge rotation W(k) on active bands (with degenerate-block DFT energy match)
    # - Permuted G-vectors + extra unmatched high-G vectors (sphere-size mismatch!)
    perm_k = np.array([2, 0, 3, 1], dtype=np.int64)
    g0_shifts = np.array(
        [[1, -1, 0], [0, 0, 0], [0, 1, 0], [-1, 0, 0]],
        dtype=np.int32,
    )
    new_kpts = old_kpts_full[perm_k] + g0_shifts
    W_gauge_by_new_k = []
    new_gvecs_per_k = []
    new_coeffs_per_k = []
    new_energies = np.zeros((nk_full, nbands), dtype=np.float64)

    for ik_new in range(nk_full):
        kf_old = int(perm_k[ik_new])
        g0 = g0_shifts[ik_new]
        ng_o = int(old_ngk_full[kf_old])
        g_o = old_gvecs_full[kf_old, :ng_o]
        c_o = psi_old_full[kf_old, :nbands, :, :ng_o]  # (nbands, 1, ng_o)

        # Unitary gauge rotation mixing ALL active bands (pure basis change => E_new_dft = E_old_dft
        # when W commutes with diag(E_old_dft); test BOTH exact-commuting degenerate rotation AND
        # general full-active unitary W where we set dH_old exact test!).
        # Specifically: if E_old_dft[kf_old, :nb_active] is constant shift or W commutes with E_dft,
        # S^H dH_old S + diag(E_new_dft) = W^H H_old W exactly!
        # Let's make W a full random unitary on active bands and set E_old_dft = E_new_dft on an
        # exactly rotated subspace where W is block-diagonal on the degenerate pair (2, 3) plus
        # arbitrary phases on all non-degenerate bands!
        W = np.eye(nb_active, dtype=np.complex128)
        for b in range(nb_active):
            W[b, b] = np.exp(1j * rng.uniform(-np.pi, np.pi))
        W[2:4, 2:4] = _random_unitary(rng, 2)  # arbitrary 2x2 unitary mixing degenerate multiplet!
        W_gauge_by_new_k.append(W)

        c_rot = c_o.copy()
        # psi_new[:, n] = sum_m psi_old[:, m] W[m, n] => <psi_old_m | psi_new_n> = W[m, n]
        c_rot[:nb_active] = np.einsum("mn,msg->nsg", W, c_o[:nb_active])

        # Permute G-vectors, shift by -g0, and append extra unmatched G-vectors (sphere mismatch!)
        g_perm = rng.permutation(ng_o)
        # Append extra TRS-closed unmatched high-G vectors (sphere mismatch!)
        extra_g = np.array(
            [[4, 4, 2], [-4, -4, -2], [4, -4, 2], [-4, 4, -2]]
            if np.allclose(2.0 * new_kpts[ik_new], np.rint(2.0 * new_kpts[ik_new]))
            else [[4, 4, 2], [-4, -4, -2], [4, -4, 2]],
            dtype=np.int32,
        )
        # Close extra_g under G -> -G - 2*k_new so TRS little-group projection on WFN_new
        # has exact matching G-spheres!
        two_kn = np.rint(2.0 * new_kpts[ik_new]).astype(np.int32)
        extra_set = {tuple(int(x) for x in v) for v in extra_g}
        for v in list(extra_set):
            extra_set.add(tuple(int(-v[d] - two_kn[d]) for d in range(3)))
        g_core = g_o[g_perm] - g0[None, :]
        core_set = {tuple(int(x) for x in v) for v in g_core}
        extra_arr = np.array(sorted(extra_set - core_set), dtype=np.int32)
        g_n = np.concatenate([g_core, extra_arr], axis=0)
        c_n = np.zeros((nbands, 1, ng_o + extra_arr.shape[0]), dtype=np.complex128)
        c_n[:, :, :ng_o] = c_rot[:, :, g_perm]
        # Put non-zero TRS-consistent amplitudes on the extra unmatched G-vectors for an
        # INACTIVE upper band so the last G index (-1) is strictly non-zero (catches any
        # -1 wraparound bug in jnp.take!).
        c_n[-1, 0, ng_o:] = 0.25
        c_n[-1, 0, :] /= np.linalg.norm(c_n[-1, 0, :])

        new_gvecs_per_k.append(g_n)
        new_coeffs_per_k.append(c_n)
        new_energies[ik_new] = e_old_dft_full[kf_old]

    _write_bgw_wfn(
        new_wfn_path,
        kpoints=new_kpts,
        kweights=np.full(nk_full, 1.0 / nk_full, dtype=np.float64),
        kgrid=(2, 2, 1),
        nbands=nbands,
        gvecs_per_k=new_gvecs_per_k,
        coeffs_per_k=new_coeffs_per_k,
        energies_kn=new_energies,
        nspin=1,
        nspinor=1,
        alat=6.0,
        sym_ops=[np.eye(3, dtype=np.int32)],  # broken symmetry: nk_irr_new=4 != nk_irr_old=3
        n_occ=2,
        atom_positions=np.array([[0.05, 0.0, 0.0]], dtype=np.float64),
    )

    # Poison monolithic artifact loader to prove SlabIO + QPRotationsSlabSource streaming!
    monkeypatch.setattr(
        rb, "read_qp_rotations_artifact",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("monolithic read_qp_rotations_artifact must not be called")
        ),
    )

    with WfnLoader(str(new_wfn_path), mesh=mesh) as new_wfn:
        inputs = _build_sc_inputs(
            new_wfn, mesh, input_dir=str(tmp_path), band_start=0, band_stop=nb_active,
            sc_on_ibz=True, initial_seed_path=str(rot_path),
            initial_seed_wfn_path=str(old_wfn_path),
        )
        state = transfer_qp_hamiltonian_from_wfn(inputs, str(rot_path), str(old_wfn_path))

        assert state.H_qp_dft.shape == (nk_full, nb_active, nb_active)
        assert state.H_qp_dft.sharding == _carry_sharding(nb_active, mesh)

        H_new_host = np.asarray(jax.device_get(state.H_qp_dft), dtype=np.complex128)
        new_irr_idx = np.asarray(new_wfn.symmetry().irr_idx_k, dtype=np.int64)
        for kf_new in range(nk_full):
            # SymMaps places full-BZ rows in canonical k-grid order; irr_idx_k maps
            # canonical row kf_new back to its permuted file row ik_file.
            ik_file = int(new_irr_idx[kf_new])
            kf_old = int(perm_k[ik_file])
            H_old_k = (U_full[kf_old] * E_full_ry[kf_old][None, :]) @ U_full[kf_old].conj().T
            W = W_gauge_by_new_k[ik_file]
            H_expected = W.conj().T @ H_old_k @ W

            # Exact matrix & Hermiticity match
            np.testing.assert_allclose(H_new_host[kf_new], H_expected, rtol=1e-12, atol=1e-12)
            assert float(np.max(np.abs(H_new_host[kf_new] - H_new_host[kf_new].conj().T))) < 1e-14

            # Exact eigenvalue invariance to < 1e-12 Ry
            evals_new = np.linalg.eigvalsh(H_new_host[kf_new])
            evals_old = np.sort(E_full_ry[kf_old])
            np.testing.assert_allclose(evals_new, evals_old, rtol=1e-12, atol=1e-12)


def test_scale_out_band_tiling_parity_2x2(tmp_path, cpu_mesh_2x2):
    """Force tiled outer band blocks on P=4 and verify exact parity with untiled overlap."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from runtime.padding import padded_axis
    from gw.sc_seed_transfer import compute_band_overlap_2d, match_gvecs_umklapp

    p_old = tmp_path / "WFN_tile_old.h5"
    p_new = tmp_path / "WFN_tile_new.h5"
    _make_symmetric_2x2x1_wfn(p_old, nbands=9, nspinor=2, seed=301, sym_ops=[np.eye(3, dtype=np.int32)])
    _make_symmetric_2x2x1_wfn(p_new, nbands=7, nspinor=2, seed=302, sym_ops=[np.eye(3, dtype=np.int32)])

    with WfnLoader(str(p_old), mesh=cpu_mesh_2x2) as w_old, \
            WfnLoader(str(p_new), mesh=cpu_mesh_2x2) as w_new:
        ng_o = int(w_old.ngk_valid(k=[0], cache=False)[0])
        ng_n = int(w_new.ngk_valid(k=[0], cache=False)[0])
        idx_o, idx_n = match_gvecs_umklapp(
            w_old.gvecs(k=[0], cache=False)[0, :ng_o],
            w_new.gvecs(k=[0], cache=False)[0, :ng_n],
            np.zeros(3, dtype=np.int32),
        )
        ng_pad = int(padded_axis(int(idx_o.size), 2, name="test_tile_ng").carrier)
        s_untiled = compute_band_overlap_2d(
            w_old, w_new, kf_old=0, kf_new=0,
            idx_old=idx_o, idx_new=idx_n, ng_pad=ng_pad,
            nb_old=9, nb_new=7, mesh=cpu_mesh_2x2, panel_bytes=8 << 20,
        )
        s_tiled = compute_band_overlap_2d(
            w_old, w_new, kf_old=0, kf_new=0,
            idx_old=idx_o, idx_new=idx_n, ng_pad=ng_pad,
            nb_old=9, nb_new=7, mesh=cpu_mesh_2x2, panel_bytes=8 << 20,
            _max_band_block=4,  # forces 3x2 band-tile loop on P=4!
        )
        np.testing.assert_allclose(
            np.asarray(jax.device_get(s_tiled)),
            np.asarray(jax.device_get(s_untiled)),
            rtol=1e-13, atol=1e-13,
        )


# ---------------------------------------------------------------------------
# 3. Non-trivial little-group symmetrization on the NEW geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_fixture", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
def test_little_group_symmetrization_on_new_geometry(tmp_path, request, mesh_fixture):
    """Displaced/asymmetric seed transferred onto a symmetric new geometry is little-group projected."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from file_io.qp_wfn import little_group_band_representations
    from gw.sc_seed_transfer import transfer_qp_hamiltonian_from_wfn

    mesh = request.getfixturevalue(mesh_fixture)
    nb_active = 4
    nbands = 6
    old_path = tmp_path / "WFN_asym.h5"
    new_path = tmp_path / "WFN_sym.h5"
    rot_path = tmp_path / "sigma_mnk.h5"

    # Symmetric target geometry (3 IBZ k-points, C4v little group at Gamma)
    # Build bands that form a closed symmetry subspace: take C4v-invariant plane waves!
    g_gamma = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
         [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.int32,
    )
    # 4 orthonormal basis states on g_gamma that span a C4v-closed 4D subspace:
    # b0 = |0,0,0>, b1 = (|1,0,0>+|-1,0,0>+|0,1,0>+|0,-1,0>)/2 (A1),
    # b2 = (|1,0,0>-|-1,0,0>)/sqrt(2), b3 = (|0,1,0>-|0,-1,0>)/sqrt(2) (E doublet!),
    # b4 = |0,0,1>, b5 = |0,0,-1>.
    ng = g_gamma.shape[0]
    c_sym = np.zeros((nbands, 1, ng), dtype=np.complex128)
    c_sym[0, 0, 0] = 1.0
    c_sym[1, 0, 1:5] = 0.5
    c_sym[2, 0, 1] = 1.0 / np.sqrt(2.0)
    c_sym[2, 0, 2] = -1.0 / np.sqrt(2.0)
    c_sym[3, 0, 3] = 1.0 / np.sqrt(2.0)
    c_sym[3, 0, 4] = -1.0 / np.sqrt(2.0)
    c_sym[4, 0, 9] = 1.0
    c_sym[5, 0, 10] = 1.0

    kpts_sym = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    e_sym = np.array([[-0.5, -0.1, 0.4, 0.4, 1.0, 1.2]], dtype=np.float64)
    _write_bgw_wfn(
        new_path, kpoints=kpts_sym, kweights=np.array([1.0]),
        kgrid=(1, 1, 1), nbands=nbands, gvecs_per_k=[g_gamma],
        coeffs_per_k=[c_sym], energies_kn=e_sym, sym_ops=_C4V_2D_OPS,
        n_occ=2, atom_positions=np.array([[0.0, 0.0, 0.0]]),
    )
    # Old geometry: C1 (broken symmetry), slightly different atom_positions so fingerprint differs
    _write_bgw_wfn(
        old_path, kpoints=kpts_sym, kweights=np.array([1.0]),
        kgrid=(1, 1, 1), nbands=nbands, gvecs_per_k=[g_gamma],
        coeffs_per_k=[c_sym], energies_kn=e_sym, sym_ops=[np.eye(3, dtype=np.int32)],
        n_occ=2, atom_positions=np.array([[0.01, 0.0, 0.0]]),
    )

    # Symmetry-breaking QP Hamiltonian on the E doublet (bands 2 & 3 split asymmetrically!)
    H_broken = np.diag([-0.6, -0.05, 0.55, 0.35]).astype(np.complex128)
    H_broken[2, 3] = 0.04 + 0.02j
    H_broken[3, 2] = 0.04 - 0.02j
    E_old, U_old = np.linalg.eigh(H_broken)

    with WfnLoader(str(old_path), mesh=mesh) as old_wfn:
        _write_rotations_from_wfn(
            rot_path, old_wfn,
            U_full=U_old[None, :, :], E_full_ry=E_old[None, :],
            band_start=0, band_stop=nb_active, k_storage="full",
        )

    with WfnLoader(str(new_path), mesh=mesh) as new_wfn:
        inputs = _build_sc_inputs(
            new_wfn, mesh, input_dir=str(tmp_path), band_start=0, band_stop=nb_active,
            sc_on_ibz=True, initial_seed_path=str(rot_path),
            initial_seed_wfn_path=str(old_path),
        )
        state = transfer_qp_hamiltonian_from_wfn(inputs, str(rot_path), str(old_path))
        H_out = np.asarray(jax.device_get(state.H_qp_dft), dtype=np.complex128)[0]

        # Symmetrized E doublet must be exactly degenerate at (0.55 + 0.35)/2 = 0.45 with 0 off-diag!
        np.testing.assert_allclose(H_out[2, 2], 0.45, atol=1e-12)
        np.testing.assert_allclose(H_out[3, 3], 0.45, atol=1e-12)
        np.testing.assert_allclose(abs(H_out[2, 3]), 0.0, atol=1e-12)

        # Verify invariance under every little-group band representation D_L
        reps = little_group_band_representations(
            new_wfn, mesh=mesh, parents=[0], band_start=0, band_stop=nb_active,
        )[0]
        for _, D, anti in reps:
            img = D.conj().T @ H_out @ D
            if anti:
                img = np.conj(img)
            np.testing.assert_allclose(img, H_out, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Spinor (nspinor=2) & rectangular band windows (N_old < N_new & N_old > N_new)
# ---------------------------------------------------------------------------


def test_spinor_and_rectangular_band_windows_2x2(tmp_path, cpu_mesh_2x2):
    """Spinor (nspinor=2) inner product, N_old < N_new DFT fallback, and N_old > N_new."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from file_io.qp_wfn import read_qp_rotations_header_with_provenance
    from gw.sc_seed_transfer import transfer_qp_hamiltonian_from_wfn

    old_path = tmp_path / "WFN_soc_old.h5"
    new_path = tmp_path / "WFN_soc_new.h5"
    rot_small = tmp_path / "rot_n4.h5"
    rot_large = tmp_path / "rot_n6.h5"

    rng = np.random.default_rng(404)
    kpts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    kweights = np.array([0.5, 0.5], dtype=np.float64)
    g_sphere = _base_g_pool(2, 1)[:24]
    nbands = 8

    # Construct 2-spinor orthonormal orbitals where bands [0..5] in old and new share a
    # unitary gauge on [0..3], and bands [4..7] are strictly orthogonal to [0..3].
    c_old_list, c_new_list = [], []
    W4_list = []
    e_old_dft = np.zeros((2, nbands), dtype=np.float64)
    e_new_dft = np.zeros((2, nbands), dtype=np.float64)
    for ik in range(2):
        # 48 = 2 spinors * 24 G-vectors
        q_full = _orthonormal_columns(rng, 2 * g_sphere.shape[0], nbands)
        c_old = q_full.T.reshape(nbands, 2, g_sphere.shape[0])
        W4 = _random_unitary(rng, 4)
        W4_list.append(W4)
        c_new = c_old.copy()
        c_new[:4] = np.einsum("mn,msg->nsg", W4, c_old[:4])
        c_old_list.append(c_old)
        c_new_list.append(c_new)
        # Degenerate DFT energies on [0..3] so W4 commutes with diag(E_dft[:4])
        e_old_dft[ik] = np.array([-0.4, -0.4, -0.4, -0.4, 0.8, 1.0, 1.3, 1.6]) + 0.05 * ik
        e_new_dft[ik] = np.array([-0.4, -0.4, -0.4, -0.4, 0.9, 1.15, 1.4, 1.7]) + 0.05 * ik

    _write_bgw_wfn(
        old_path, kpoints=kpts, kweights=kweights, kgrid=(2, 1, 1), nbands=nbands,
        gvecs_per_k=[g_sphere, g_sphere], coeffs_per_k=c_old_list,
        energies_kn=e_old_dft, nspin=1, nspinor=2, n_occ=2,
        atom_positions=np.array([[0.0, 0.0, 0.0]]),
    )
    _write_bgw_wfn(
        new_path, kpoints=kpts, kweights=kweights, kgrid=(2, 1, 1), nbands=nbands,
        gvecs_per_k=[g_sphere, g_sphere], coeffs_per_k=c_new_list,
        energies_kn=e_new_dft, nspin=1, nspinor=2, n_occ=2,
        atom_positions=np.array([[0.02, 0.0, 0.0]]),
    )

    U4 = np.stack([_random_unitary(rng, 4) for _ in range(2)], axis=0)
    E4 = np.array([[-0.55, -0.2, 0.25, 0.6], [-0.5, -0.15, 0.3, 0.65]], dtype=np.float64)
    U6 = np.stack([_random_unitary(rng, 6) for _ in range(2)], axis=0)
    E6 = np.array(
        [[-0.55, -0.2, 0.25, 0.6, 0.95, 1.25], [-0.5, -0.15, 0.3, 0.65, 1.0, 1.3]],
        dtype=np.float64,
    )

    with WfnLoader(str(old_path), mesh=cpu_mesh_2x2) as old_wfn:
        _write_rotations_from_wfn(
            rot_small, old_wfn, U_full=U4, E_full_ry=E4,
            band_start=0, band_stop=4, nspinor=2, bispinor=True,
        )
        _write_rotations_from_wfn(
            rot_large, old_wfn, U_full=U6, E_full_ry=E6,
            band_start=0, band_stop=6, nspinor=2, bispinor=False,
        )

    # Verify additive nspinor/bispinor provenance round-trip
    hdr4 = read_qp_rotations_header_with_provenance(str(rot_small), mesh=cpu_mesh_2x2)
    assert hdr4["nspinor"] == 2 and hdr4["bispinor"] is True
    hdr6 = read_qp_rotations_header_with_provenance(str(rot_large), mesh=cpu_mesh_2x2)
    assert hdr6["nspinor"] == 2 and hdr6["bispinor"] is False

    with WfnLoader(str(new_path), mesh=cpu_mesh_2x2) as new_wfn:
        # Case A: N_old = 4 < N_new = 6 (bispinor=True, smooth DFT fallback on bands 4..5)
        inp_a = _build_sc_inputs(
            new_wfn, cpu_mesh_2x2, input_dir=str(tmp_path),
            band_start=0, band_stop=6, bispinor=True,
        )
        st_a = transfer_qp_hamiltonian_from_wfn(inp_a, str(rot_small), str(old_path))
        H_a = np.asarray(jax.device_get(st_a.H_qp_dft), dtype=np.complex128)
        assert H_a.shape == (2, 6, 6)
        for ik in range(2):
            assert float(np.max(np.abs(H_a[ik] - H_a[ik].conj().T))) < 1e-14
            # Lower 4x4 block matches exact rotated QP eigenvalues
            np.testing.assert_allclose(np.linalg.eigvalsh(H_a[ik, :4, :4]), np.sort(E4[ik]), atol=1e-12)
            # Off-diagonal coupling to extra bands [4:6] is zero; [4:6, 4:6] is exact diag(E_new_dft)
            np.testing.assert_allclose(H_a[ik, :4, 4:], 0.0, atol=1e-12)
            np.testing.assert_allclose(H_a[ik, 4:, 4:], np.diag(e_new_dft[ik, 4:6]), atol=1e-12)

        # Case B: N_old = 6 > N_new = 4 (bispinor=False, rectangular S 6x4 -> smaller 4x4 Gram S^H S)
        inp_b = _build_sc_inputs(
            new_wfn, cpu_mesh_2x2, input_dir=str(tmp_path),
            band_start=0, band_stop=4, bispinor=False,
        )
        st_b = transfer_qp_hamiltonian_from_wfn(inp_b, str(rot_large), str(old_path))
        H_b = np.asarray(jax.device_get(st_b.H_qp_dft), dtype=np.complex128)
        assert H_b.shape == (2, 4, 4)
        for ik in range(2):
            assert float(np.max(np.abs(H_b[ik] - H_b[ik].conj().T))) < 1e-14
            H_old_6 = (U6[ik] * E6[ik][None, :]) @ U6[ik].conj().T
            dH_old_6 = H_old_6 - np.diag(e_old_dft[ik, :6])
            S_6x4 = np.zeros((6, 4), dtype=np.complex128)
            S_6x4[:4, :4] = W4_list[ik]
            H_exp_4 = S_6x4.conj().T @ dH_old_6 @ S_6x4 + np.diag(e_new_dft[ik, :4])
            np.testing.assert_allclose(H_b[ik], H_exp_4, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. Default safety unchanged & same-geometry fast path
# ---------------------------------------------------------------------------


def test_default_mismatched_wfn_still_refused_and_same_wfn_fast_path(
    tmp_path, monkeypatch, cpu_mesh_1x1,
):
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from gw import sc_seed_transfer as sst
    from gw.sc_iteration import make_initial_state_from_qp_rotations

    old_path = tmp_path / "WFN_a.h5"
    new_path = tmp_path / "WFN_b.h5"
    rot_path = tmp_path / "rot_a.h5"
    _make_symmetric_2x2x1_wfn(old_path, nbands=6, seed=501, sym_ops=[np.eye(3, dtype=np.int32)])
    _make_symmetric_2x2x1_wfn(new_path, nbands=6, seed=502, sym_ops=[np.eye(3, dtype=np.int32)])

    rng = np.random.default_rng(503)
    U = np.stack([_random_unitary(rng, 4) for _ in range(4)], axis=0)
    E = np.linspace(-0.5, 0.8, 16).reshape(4, 4)
    with WfnLoader(str(old_path), mesh=cpu_mesh_1x1) as old_wfn:
        _write_rotations_from_wfn(rot_path, old_wfn, U_full=U, E_full_ry=E, band_start=0, band_stop=4)

    # Default path (sc_initial_qp_wfn_file unset): mismatched WFN is STILL strictly refused!
    with WfnLoader(str(new_path), mesh=cpu_mesh_1x1) as new_wfn:
        inp_new = _build_sc_inputs(new_wfn, cpu_mesh_1x1, input_dir=str(tmp_path), band_stop=4)
        with pytest.raises(ValueError, match="different mean-field WFN"):
            make_initial_state_from_qp_rotations(inp_new, str(rot_path))

    # Same-geometry fast path: old_wfn == new_wfn skips overlap computation AND
    # closes old_wfn BEFORE calling make_initial_state_from_qp_rotations!
    from gw import sc_iteration as sc_it
    from gw import sc_report
    from wfn_loader import WfnLoader as _WfnLoader

    assert sc_report.input_label("external_qp_geometry_transfer") == "transferred QP seed"

    monkeypatch.setattr(
        sst, "compute_band_overlap_2d",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("compute_band_overlap_2d must not run on same-geometry fast path")
        ),
    )
    open_old_wfn = []
    orig_exit = _WfnLoader.__exit__

    def _tracking_exit(self, *args):
        if str(getattr(self, "_filename", "")) == str(old_path):
            open_old_wfn.append("closed")
        return orig_exit(self, *args)

    orig_make = sc_it.make_initial_state_from_qp_rotations
    closed_before_make = []

    def _spy_make(inp, path):
        closed_before_make.append(len(open_old_wfn))
        return orig_make(inp, path)

    monkeypatch.setattr(_WfnLoader, "__exit__", _tracking_exit)
    monkeypatch.setattr(sc_it, "make_initial_state_from_qp_rotations", _spy_make)

    with WfnLoader(str(old_path), mesh=cpu_mesh_1x1) as same_wfn:
        inp_same = _build_sc_inputs(same_wfn, cpu_mesh_1x1, input_dir=str(tmp_path), band_stop=4)
        state, role = sst._transfer_qp_hamiltonian_with_role(inp_same, str(rot_path), str(old_path))
        assert role == "external_qp_seed"
        assert state.H_qp_dft.shape == (4, 4, 4)
        assert closed_before_make == [1]


# ---------------------------------------------------------------------------
# 6. Config, TOML, dynsig, negative-control gates, and checkpoint isolation
# ---------------------------------------------------------------------------


def test_config_toml_and_dynsig_gates(tmp_path):
    """INI + TOML parsing, GATE sc_seed_wfn_requires_rotations, qp_solver check, dynsig key."""
    from common.deck_toml import flatten_gw_bse_toml, load_toml_deck
    from gw.gw_config import LorraxConfig, SCConfig
    from tdagw.dynsig import _COPY_DECK_PATH_KEYS

    assert "sc_initial_qp_wfn_file" in _COPY_DECK_PATH_KEYS

    # SCConfig direct refusal without rotations file
    with pytest.raises(ValueError, match="GATE sc_seed_wfn_requires_rotations"):
        SCConfig(
            max_iter=5, tol_ev=1e-4, accelerator="anderson", history_depth=4,
            dump_dir=None, initial_qp_rotations_file=None,
            initial_qp_wfn_file="old/WFN.h5",
        )

    # INI: sc_initial_qp_wfn_file without sc_initial_qp_rotations_file refuses
    deck_missing_rot = tmp_path / "missing_rot.in"
    deck_missing_rot.write_text(
        "[cohsex]\n"
        "sys_dim = 3\n"
        "qp_solver = self_consistent\n"
        "sc_initial_qp_wfn_file = old/WFN.h5\n"
    )
    with pytest.raises(ValueError, match="GATE sc_seed_wfn_requires_rotations"):
        LorraxConfig.from_input_file(str(deck_missing_rot), resolve_hardware=False)

    # INI: both set on one_shot_dft refuses (requires qp_solver=self_consistent)
    deck_oneshot = tmp_path / "oneshot.in"
    deck_oneshot.write_text(
        "[cohsex]\n"
        "sys_dim = 3\n"
        "qp_solver = one_shot_dft\n"
        "sc_initial_qp_rotations_file = old/sigma_mnk.h5\n"
        "sc_initial_qp_wfn_file = old/WFN.h5\n"
    )
    with pytest.raises(ValueError, match="requires qp_solver=self_consistent"):
        LorraxConfig.from_input_file(str(deck_oneshot), resolve_hardware=False)

    # INI: valid both keys under self_consistent
    deck_ok = tmp_path / "ok.in"
    deck_ok.write_text(
        "[cohsex]\n"
        "sys_dim = 3\n"
        "qp_solver = self_consistent\n"
        "sc_initial_qp_rotations_file = old/sigma_mnk.h5\n"
        "sc_initial_qp_wfn_file = old/WFN.h5\n"
    )
    cfg = LorraxConfig.from_input_file(str(deck_ok), resolve_hardware=False)
    assert cfg.sc.initial_qp_rotations_file == "old/sigma_mnk.h5"
    assert cfg.sc.initial_qp_wfn_file == "old/WFN.h5"

    # TOML [gw.sc] mapping + refusal
    toml_ok = tmp_path / "lorrax.in"
    toml_ok.write_text(
        "[system]\n"
        "wfn_file = \"WFN.h5\"\n"
        "coulomb_truncation = \"none\"\n\n"
        "[gw]\n"
        "calculation = \"qsgw\"\n\n"
        "[gw.sc]\n"
        "initial_qp_rotations_file = \"../g0/sigma_mnk.h5\"\n"
        "initial_qp_wfn_file = \"../g0/WFN.h5\"\n"
    )
    view, _meta = flatten_gw_bse_toml(
        load_toml_deck(str(toml_ok)), path=str(toml_ok), discover_centroids=False,
    )
    assert view["sc_initial_qp_rotations_file"] == "../g0/sigma_mnk.h5"
    assert view["sc_initial_qp_wfn_file"] == "../g0/WFN.h5"
    cfg_toml = LorraxConfig.from_input_file(str(toml_ok), resolve_hardware=False)
    assert cfg_toml.sc.initial_qp_rotations_file == "../g0/sigma_mnk.h5"
    assert cfg_toml.sc.initial_qp_wfn_file == "../g0/WFN.h5"

    # TOML refusal when initial_qp_wfn_file set without initial_qp_rotations_file
    toml_bad = tmp_path / "lorrax_bad.in"
    toml_bad.write_text(
        "[system]\n"
        "wfn_file = \"WFN.h5\"\n"
        "coulomb_truncation = \"none\"\n\n"
        "[gw]\n"
        "calculation = \"qsgw\"\n\n"
        "[gw.sc]\n"
        "initial_qp_wfn_file = \"../g0/WFN.h5\"\n"
    )
    with pytest.raises(ValueError, match="GATE sc_seed_wfn_requires_rotations"):
        LorraxConfig.from_input_file(str(toml_bad), resolve_hardware=False)


def test_negative_control_gates_mismatch_missing_gvecs_and_policy(tmp_path, cpu_mesh_1x1):
    """Test every pre-flight and G-vector refusal gate on real WFN.h5 files."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from gw.sc_seed_transfer import transfer_qp_hamiltonian_from_wfn

    w_a = tmp_path / "WFN_a.h5"
    w_b = tmp_path / "WFN_b.h5"
    w_soc = tmp_path / "WFN_soc.h5"
    w_lat = tmp_path / "WFN_lat.h5"
    w_kg = tmp_path / "WFN_kgrid.h5"
    w_disj = tmp_path / "WFN_disj.h5"
    rot_a = tmp_path / "rot_a.h5"
    rot_b0 = tmp_path / "rot_b0.h5"
    rot_pol = tmp_path / "rot_pol.h5"
    rot_soc_bi = tmp_path / "rot_soc_bi.h5"

    k1 = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    g1 = _base_g_pool(1, 1)[:16]
    rng = np.random.default_rng(601)
    q_a = _orthonormal_columns(rng, 16, 6).T.reshape(6, 1, 16)
    q_b = _orthonormal_columns(rng, 16, 6).T.reshape(6, 1, 16)
    q_soc = _orthonormal_columns(rng, 32, 6).T.reshape(6, 2, 16)
    e1 = np.linspace(-0.5, 1.0, 6)[None, :]

    _write_bgw_wfn(w_a, kpoints=k1, kweights=np.array([1.0]), kgrid=(1, 1, 1),
                   nbands=6, gvecs_per_k=[g1], coeffs_per_k=[q_a], energies_kn=e1,
                   nspinor=1, alat=6.0, atom_positions=np.array([[0.0, 0.0, 0.0]]))
    _write_bgw_wfn(w_b, kpoints=k1, kweights=np.array([1.0]), kgrid=(1, 1, 1),
                   nbands=6, gvecs_per_k=[g1], coeffs_per_k=[q_b], energies_kn=e1,
                   nspinor=1, alat=6.0, atom_positions=np.array([[0.03, 0.0, 0.0]]))
    _write_bgw_wfn(w_soc, kpoints=k1, kweights=np.array([1.0]), kgrid=(1, 1, 1),
                   nbands=6, gvecs_per_k=[g1], coeffs_per_k=[q_soc], energies_kn=e1,
                   nspinor=2, alat=6.0, atom_positions=np.array([[0.04, 0.0, 0.0]]))
    _write_bgw_wfn(w_lat, kpoints=k1, kweights=np.array([1.0]), kgrid=(1, 1, 1),
                   nbands=6, gvecs_per_k=[g1], coeffs_per_k=[q_b], energies_kn=e1,
                   nspinor=1, alat=6.2, atom_positions=np.array([[0.03, 0.0, 0.0]]))
    _write_bgw_wfn(w_kg, kpoints=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
                   kweights=np.array([0.5, 0.5]), kgrid=(2, 1, 1),
                   nbands=6, gvecs_per_k=[g1, g1], coeffs_per_k=[q_b, q_b],
                   energies_kn=np.vstack([e1, e1]), nspinor=1, alat=6.0)
    _write_bgw_wfn(w_disj, kpoints=k1, kweights=np.array([1.0]), kgrid=(1, 1, 1),
                   nbands=6, gvecs_per_k=[g1 + 20], coeffs_per_k=[q_b], energies_kn=e1,
                   nspinor=1, alat=6.0, fft_grid=(64, 64, 64),
                   atom_positions=np.array([[0.05, 0.0, 0.0]]))

    U4 = _random_unitary(rng, 4)[None, :, :]
    E4 = np.linspace(-0.4, 0.8, 4)[None, :]
    with WfnLoader(str(w_a), mesh=cpu_mesh_1x1) as wa:
        _write_rotations_from_wfn(rot_a, wa, U_full=U4, E_full_ry=E4, band_start=0, band_stop=4,
                                  nspinor=1, bispinor=False)
        _write_rotations_from_wfn(rot_b0, wa, U_full=U4, E_full_ry=E4, band_start=1, band_stop=5)
        _write_rotations_from_wfn(
            rot_pol, wa, U_full=U4, E_full_ry=E4, band_start=0, band_stop=4,
            sc_seed_policy={
                "protected_mask": np.array([[True, True, False, False]]),
                "in_range_mask": np.array([[True, True, True, True]]),
                "active_scissor": None,
            },
        )
    with WfnLoader(str(w_soc), mesh=cpu_mesh_1x1) as ws:
        _write_rotations_from_wfn(rot_soc_bi, ws, U_full=U4, E_full_ry=E4, band_start=0, band_stop=4,
                                  nspinor=2, bispinor=True)

    with WfnLoader(str(w_b), mesh=cpu_mesh_1x1) as wb:
        inp_b = _build_sc_inputs(wb, cpu_mesh_1x1, input_dir=str(tmp_path), band_stop=4)

        # 1. GATE sc_seed_wfn_missing
        with pytest.raises(ValueError, match="GATE sc_seed_wfn_missing"):
            transfer_qp_hamiltonian_from_wfn(inp_b, str(rot_a), str(tmp_path / "does_not_exist.h5"))

        # 2. Mismatched old_wfn vs artifact fingerprint (rot_a paired with w_lat!)
        with pytest.raises(ValueError, match="different mean-field WFN"):
            transfer_qp_hamiltonian_from_wfn(inp_b, str(rot_a), str(w_lat))

        # 3. GATE sc_seed_transfer_mismatch: nspinor 2 vs 1
        with pytest.raises(ValueError, match="GATE sc_seed_transfer_mismatch"):
            transfer_qp_hamiltonian_from_wfn(inp_b, str(rot_soc_bi), str(w_soc))

        # 4. GATE sc_seed_transfer_mismatch: b0_old != 0
        with pytest.raises(ValueError, match="GATE sc_seed_transfer_mismatch"):
            transfer_qp_hamiltonian_from_wfn(inp_b, str(rot_b0), str(w_a))

        # 5. Legacy retired sc_seed_policy refused
        with pytest.raises(ValueError, match="active-window scissor or a partial band partition"):
            transfer_qp_hamiltonian_from_wfn(inp_b, str(rot_pol), str(w_a))

        # 6. GATE sc_seed_transfer_mismatch: config.bispinor=True with nspinor=1
        inp_bi = _build_sc_inputs(wb, cpu_mesh_1x1, input_dir=str(tmp_path), band_stop=4, bispinor=True)
        with pytest.raises(ValueError, match="GATE sc_seed_transfer_mismatch"):
            transfer_qp_hamiltonian_from_wfn(inp_bi, str(rot_a), str(w_a))

    # 7. GATE sc_seed_transfer_mismatch: bispinor stamp mismatch (artifact bispinor=True vs config False)
    w_soc2 = tmp_path / "WFN_soc2.h5"
    _write_bgw_wfn(w_soc2, kpoints=k1, kweights=np.array([1.0]), kgrid=(1, 1, 1),
                   nbands=6, gvecs_per_k=[g1], coeffs_per_k=[q_soc], energies_kn=e1,
                   nspinor=2, alat=6.0, atom_positions=np.array([[0.09, 0.0, 0.0]]))
    with WfnLoader(str(w_soc2), mesh=cpu_mesh_1x1) as ws2:
        inp_s2 = _build_sc_inputs(ws2, cpu_mesh_1x1, input_dir=str(tmp_path), band_stop=4, bispinor=False)
        with pytest.raises(ValueError, match="GATE sc_seed_transfer_mismatch"):
            transfer_qp_hamiltonian_from_wfn(inp_s2, str(rot_soc_bi), str(w_soc))

    # 8. GATE sc_seed_transfer_mismatch: lattice mismatch (alat 6.0 vs 6.2)
    with WfnLoader(str(w_lat), mesh=cpu_mesh_1x1) as wlat:
        inp_lat = _build_sc_inputs(wlat, cpu_mesh_1x1, input_dir=str(tmp_path), band_stop=4)
        with pytest.raises(ValueError, match="GATE sc_seed_transfer_mismatch"):
            transfer_qp_hamiltonian_from_wfn(inp_lat, str(rot_a), str(w_a))

    # 9. GATE sc_seed_transfer_mismatch: kgrid mismatch ((1,1,1) vs (2,1,1))
    with WfnLoader(str(w_kg), mesh=cpu_mesh_1x1) as wkg:
        inp_kg = _build_sc_inputs(wkg, cpu_mesh_1x1, input_dir=str(tmp_path), band_stop=4)
        with pytest.raises(ValueError, match="GATE sc_seed_transfer_mismatch"):
            transfer_qp_hamiltonian_from_wfn(inp_kg, str(rot_a), str(w_a))

    # 10. GATE sc_seed_transfer_gvecs: disjoint G-spheres (n_common == 0)
    with WfnLoader(str(w_disj), mesh=cpu_mesh_1x1) as wdisj:
        inp_disj = _build_sc_inputs(wdisj, cpu_mesh_1x1, input_dir=str(tmp_path), band_stop=4)
        with pytest.raises(ValueError, match="GATE sc_seed_transfer_gvecs"):
            transfer_qp_hamiltonian_from_wfn(inp_disj, str(rot_a), str(w_a))


def test_overlap_singular_value_gates_and_warning_band(tmp_path, caplog, cpu_mesh_2x2):
    """Refuse sigma_min < 0.1 and sigma_max > 1.01; warn on 0.1 <= sigma_min < 0.7 without refusing."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from common.collectives import device_put_process_local
    from gw.sc_seed_transfer import (
        transfer_qp_hamiltonian_from_wfn,
        validate_overlap_singular_values,
    )

    face_sh = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    cfg = SimpleNamespace(memory=SimpleNamespace(per_device_gb=0.0))

    # sigma_min < 0.1 refuses (GATE sc_seed_transfer_overlap)
    s_low = device_put_process_local(
        np.diag([0.95, 0.9, 0.85, 0.05]).astype(np.complex128)[None, :, :], face_sh,
    )
    with pytest.raises(ValueError, match="GATE sc_seed_transfer_overlap"):
        validate_overlap_singular_values(
            s_low, nb_old=4, nb_new=4, mesh=cpu_mesh_2x2, config=cfg, panel_bytes=8 << 20,
        )

    # sigma_max > 1 + 1e-4 refuses (non-orthonormal WFN / pseudobands)
    s_high = device_put_process_local(
        np.diag([1.02, 0.99, 0.98, 0.97]).astype(np.complex128)[None, :, :], face_sh,
    )
    with pytest.raises(ValueError, match="GATE sc_seed_transfer_overlap"):
        validate_overlap_singular_values(
            s_high, nb_old=4, nb_new=4, mesh=cpu_mesh_2x2, config=cfg, panel_bytes=8 << 20,
        )

    # Non-finite S refuses
    s_nan = device_put_process_local(
        np.diag([1.0, np.nan, 1.0, 1.0]).astype(np.complex128)[None, :, :], face_sh,
    )
    with pytest.raises(ValueError, match="GATE sc_seed_transfer_overlap"):
        validate_overlap_singular_values(
            s_nan, nb_old=4, nb_new=4, mesh=cpu_mesh_2x2, config=cfg, panel_bytes=8 << 20,
        )

    # Caution band 0.1 <= sigma_min < 0.7 (sigma_min = 0.5): succeeds AND logs a warning!
    k1 = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    g1 = _base_g_pool(1, 1)  # full 27-vector inversion-symmetric G-sphere (TRS-closed!)
    rng = np.random.default_rng(701)
    c_old = _trs_orthonormal_bands(rng, g1, k1[0], 6)
    c_new = c_old.copy()
    # Real rotation of band 3 with inactive band 4 by theta = arccos(0.5) => sigma_min(S_4x4) == 0.5,
    # preserving exact TRS closure!
    theta = np.arccos(0.5)
    c_new[3] = np.cos(theta) * c_old[3] + np.sin(theta) * c_old[4]
    c_new[4] = -np.sin(theta) * c_old[3] + np.cos(theta) * c_old[4]
    e1 = np.linspace(-0.5, 1.0, 6)[None, :]

    w_old_p = tmp_path / "WFN_warn_old.h5"
    w_new_p = tmp_path / "WFN_warn_new.h5"
    rot_p = tmp_path / "rot_warn.h5"
    _write_bgw_wfn(w_old_p, kpoints=k1, kweights=np.array([1.0]), kgrid=(1, 1, 1),
                   nbands=6, gvecs_per_k=[g1], coeffs_per_k=[c_old], energies_kn=e1,
                   atom_positions=np.array([[0.0, 0.0, 0.0]]))
    _write_bgw_wfn(w_new_p, kpoints=k1, kweights=np.array([1.0]), kgrid=(1, 1, 1),
                   nbands=6, gvecs_per_k=[g1], coeffs_per_k=[c_new], energies_kn=e1,
                   atom_positions=np.array([[0.02, 0.0, 0.0]]))
    U4 = _random_unitary(rng, 4)[None, :, :]
    E4 = np.linspace(-0.4, 0.8, 4)[None, :]
    with WfnLoader(str(w_old_p), mesh=cpu_mesh_2x2) as wo:
        _write_rotations_from_wfn(rot_p, wo, U_full=U4, E_full_ry=E4, band_start=0, band_stop=4)

    with WfnLoader(str(w_new_p), mesh=cpu_mesh_2x2) as wn:
        inp = _build_sc_inputs(wn, cpu_mesh_2x2, input_dir=str(tmp_path), band_stop=4)
        with caplog.at_level(logging.WARNING, logger="lorrax.gw.sc_seed_transfer"):
            st = transfer_qp_hamiltonian_from_wfn(inp, str(rot_p), str(w_old_p))
        assert st.H_qp_dft.shape == (1, 4, 4)
        assert any("sigma_min=0.5000" in rec.getMessage() for rec in caplog.records)


def test_hermiticity_gate_refuses_corrupted_projection(tmp_path, monkeypatch, cpu_mesh_1x1):
    """GATE sc_seed_transfer_hermiticity fires if projected H_new has asymmetry > 1e-10 Ry."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from gw import sc_seed_transfer as sst

    k1 = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    g1 = _base_g_pool(1, 1)[:16]
    rng = np.random.default_rng(801)
    q = _orthonormal_columns(rng, 16, 6).T.reshape(6, 1, 16)
    e1 = np.linspace(-0.5, 1.0, 6)[None, :]
    w_o = tmp_path / "WFN_ho.h5"
    w_n = tmp_path / "WFN_hn.h5"
    rot_p = tmp_path / "rot_h.h5"
    _write_bgw_wfn(w_o, kpoints=k1, kweights=np.array([1.0]), kgrid=(1, 1, 1),
                   nbands=6, gvecs_per_k=[g1], coeffs_per_k=[q], energies_kn=e1,
                   atom_positions=np.array([[0.0, 0.0, 0.0]]))
    _write_bgw_wfn(w_n, kpoints=k1, kweights=np.array([1.0]), kgrid=(1, 1, 1),
                   nbands=6, gvecs_per_k=[g1], coeffs_per_k=[q], energies_kn=e1,
                   atom_positions=np.array([[0.01, 0.0, 0.0]]))
    U4 = _random_unitary(rng, 4)[None, :, :]
    E4 = np.linspace(-0.4, 0.8, 4)[None, :]
    with WfnLoader(str(w_o), mesh=cpu_mesh_1x1) as wo:
        _write_rotations_from_wfn(rot_p, wo, U_full=U4, E_full_ry=E4, band_start=0, band_stop=4)

    # Inject a deterministic non-Hermitian perturbation into the final diagonal-add op
    import distrib_la

    orig_add = distrib_la.add_face_diagonal

    def _corrupted_add(mat, diag_row, *, nb_logical=None, mesh=None):
        out = orig_add(mat, diag_row, nb_logical=nb_logical, mesh=mesh)
        # Only corrupt when adding E_new_dft (positive/mixed diag; dH_old has negative diag)
        if nb_logical == 4 and float(np.asarray(jax.device_get(diag_row))[0, -1]) > 0.0:
            return out.at[0, 0, 1].add(1.0e-3)
        return out

    monkeypatch.setattr(distrib_la, "add_face_diagonal", _corrupted_add)
    with WfnLoader(str(w_n), mesh=cpu_mesh_1x1) as wn:
        inp = _build_sc_inputs(wn, cpu_mesh_1x1, input_dir=str(tmp_path), band_stop=4)
        with pytest.raises(ValueError, match="GATE sc_seed_transfer_hermiticity"):
            sst.transfer_qp_hamiltonian_from_wfn(inp, str(rot_p), str(w_o))


def test_checkpoint_isolation_and_identity_exclusion(tmp_path, monkeypatch, cpu_mesh_1x1):
    """Cross-geometry transfer never opens sibling sc_checkpoint.h5; identity ignores sc_initial_qp_wfn_file."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from file_io import sigma_checkpoint as sc_ckpt
    from gw.sc_iteration import SCState, _read_sc_checkpoint, _sc_checkpoint_identity

    w_p = tmp_path / "WFN_ckpt.h5"
    _make_symmetric_2x2x1_wfn(w_p, nbands=6, seed=901, sym_ops=[np.eye(3, dtype=np.int32)])

    seed_dir = tmp_path / "geom0_seed"
    seed_dir.mkdir()
    rot_p = seed_dir / "sigma_mnk.h5"
    rot_p.write_bytes(b"placeholder")
    sibling_ckpt = seed_dir / "sc_checkpoint.h5"
    sibling_ckpt.write_bytes(b"sibling checkpoint that must never be opened")

    deck_with_wfn = tmp_path / "deck_with_wfn.in"
    deck_with_wfn.write_text(
        "qp_solver = self_consistent\n"
        "sc_max_iter = 10\n"
        f"sc_initial_qp_rotations_file = {rot_p}\n"
        f"sc_initial_qp_wfn_file = {w_p}\n"
    )
    deck_without_wfn = tmp_path / "deck_without_wfn.in"
    deck_without_wfn.write_text(
        "qp_solver = self_consistent\n"
        "sc_max_iter = 20\n"
        "sc_initial_qp_rotations_file = tmp/sc_seed/sigma_mnk.h5\n"
    )

    with WfnLoader(str(w_p), mesh=cpu_mesh_1x1) as wfn:
        inp_xfer = _build_sc_inputs(
            wfn, cpu_mesh_1x1, input_dir=str(tmp_path), band_stop=4,
            initial_state_role="external_qp_geometry_transfer",
            initial_seed_path=str(rot_p),
            initial_seed_wfn_path=str(w_p),
            deck_file=str(deck_with_wfn),
        )
        inp_resume = _build_sc_inputs(
            wfn, cpu_mesh_1x1, input_dir=str(tmp_path), band_stop=4,
            initial_state_role="external_qp_seed",
            initial_seed_path=str(tmp_path / "tmp" / "sc_seed" / "sigma_mnk.h5"),
            initial_seed_wfn_path=None,
            deck_file=str(deck_without_wfn),
        )

        # 1. _read_sc_checkpoint MUST return None WITHOUT calling read_sigma_checkpoint!
        monkeypatch.setattr(
            sc_ckpt, "read_sigma_checkpoint",
            lambda *_a, **_k: (_ for _ in ()).throw(
                AssertionError("sibling sc_checkpoint.h5 must never be opened on geometry transfer")
            ),
        )
        st = SCState(H_qp_dft=jnp.zeros((4, 4, 4), dtype=jnp.complex128), iteration=0)
        assert _read_sc_checkpoint(st, inp_xfer, history_depth=4, max_iter=10) is None

        # 2. _sc_checkpoint_identity excludes sc_initial_qp_wfn_file so in-place resume matches!
        id_xfer = _sc_checkpoint_identity(inp_xfer, (4, 4), history_depth=4)
        id_resume = _sc_checkpoint_identity(inp_resume, (4, 4), history_depth=4)
        assert id_xfer == id_resume

        # 3. TOML [gw.sc] spellings (initial_qp_rotations_file, initial_qp_wfn_file,
        #    max_iter, tol_ev) are also excluded so TOML in-place resume matches!
        toml_xfer = tmp_path / "lorrax_xfer.in"
        toml_xfer.write_text(
            "[system]\n"
            "wfn_file = \"WFN.h5\"\n"
            "coulomb_truncation = \"none\"\n\n"
            "[gw]\n"
            "calculation = \"qsgw\"\n\n"
            "[gw.sc]\n"
            "max_iter = 10\n"
            "tol_ev = 1e-4\n"
            f"initial_qp_rotations_file = \"{rot_p}\"\n"
            f"initial_qp_wfn_file = \"{w_p}\"\n"
        )
        toml_resume = tmp_path / "lorrax_resume.in"
        toml_resume.write_text(
            "[system]\n"
            "wfn_file = \"WFN.h5\"\n"
            "coulomb_truncation = \"none\"\n\n"
            "[gw]\n"
            "calculation = \"qsgw\"\n\n"
            "[gw.sc]\n"
            "max_iter = 25\n"
            "tol_ev = 5e-5\n"
            "initial_qp_rotations_file = \"tmp/sc_seed/sigma_mnk.h5\"\n"
        )
        inp_toml_xfer = _build_sc_inputs(
            wfn, cpu_mesh_1x1, input_dir=str(tmp_path), band_stop=4,
            initial_state_role="external_qp_geometry_transfer",
            initial_seed_path=str(rot_p),
            initial_seed_wfn_path=str(w_p),
            deck_file=str(toml_xfer),
        )
        inp_toml_resume = _build_sc_inputs(
            wfn, cpu_mesh_1x1, input_dir=str(tmp_path), band_stop=4,
            initial_state_role="external_qp_seed",
            initial_seed_path=str(tmp_path / "tmp" / "sc_seed" / "sigma_mnk.h5"),
            initial_seed_wfn_path=None,
            deck_file=str(toml_resume),
        )
        assert (
            _sc_checkpoint_identity(inp_toml_xfer, (4, 4), history_depth=4)
            == _sc_checkpoint_identity(inp_toml_resume, (4, 4), history_depth=4)
        )


# ---------------------------------------------------------------------------
# 7. Critic S2-1 regression tests (P0-1, P1-1, P1-2, P1-4, P2-3)
# ---------------------------------------------------------------------------


def test_trivial_view_sym_multi_k_and_gamma_little_group(tmp_path, cpu_mesh_2x2):
    """P0-1: inputs.sym = new_wfn.symmetry().trivial_view() on Gamma-only and 2x2x1 C4v.

    Verifies that _project_stack_on_little_groups_2d derives n_spatial, parents,
    and frame from new_wfn.symmetry() (never inputs.sym), preventing both
    multi-k IndexError and Gamma-only silent antiunitary corruption.
    """
    from dataclasses import replace as _replace
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from file_io.qp_wfn import little_group_band_representations
    from gw.sc_seed_transfer import transfer_qp_hamiltonian_from_wfn

    nb_active = 4
    nbands = 6
    inv_s2 = 1.0 / np.sqrt(2.0)

    # --- Case 1: Gamma-only (1x1x1 C4v) with complex chiral E-doublet basis ---
    # Under true unitary C4, D_C4 = diag(-i, +i) flips sign of H[2,3] -> drives
    # H[2,3] to 0.  If n_spatial were wrongly 1 (from trivial_view), C4 would be
    # treated as antiunitary (conj(D^H H D)), preserving Im(H[2,3]) != 0!
    g_gamma = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
         [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.int32,
    )
    ng_g = g_gamma.shape[0]
    c_g = np.zeros((nbands, 1, ng_g), dtype=np.complex128)
    c_g[0, 0, 0] = 1.0
    c_g[1, 0, 1:5] = 0.5
    # Complex chiral E-doublet: b2 = (e_x + i e_y)/sqrt(2), b3 = (e_x - i e_y)/sqrt(2)
    e_x = np.zeros(ng_g, dtype=np.complex128)
    e_x[1], e_x[2] = inv_s2, -inv_s2
    e_y = np.zeros(ng_g, dtype=np.complex128)
    e_y[3], e_y[4] = inv_s2, -inv_s2
    c_g[2, 0] = (e_x + 1j * e_y) * inv_s2
    c_g[3, 0] = (e_x - 1j * e_y) * inv_s2
    c_g[4, 0, 9] = 1.0
    c_g[5, 0, 10] = 1.0

    k_g = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    e_g = np.array([[-0.5, -0.1, 0.4, 0.4, 1.0, 1.2]], dtype=np.float64)
    w_g_old = tmp_path / "WFN_g_old.h5"
    w_g_new = tmp_path / "WFN_g_new.h5"
    rot_g = tmp_path / "rot_g.h5"
    _write_bgw_wfn(
        w_g_new, kpoints=k_g, kweights=np.array([1.0]), kgrid=(1, 1, 1),
        nbands=nbands, gvecs_per_k=[g_gamma], coeffs_per_k=[c_g],
        energies_kn=e_g, sym_ops=_C4V_2D_OPS, n_occ=2,
        atom_positions=np.array([[0.0, 0.0, 0.0]]),
    )
    _write_bgw_wfn(
        w_g_old, kpoints=k_g, kweights=np.array([1.0]), kgrid=(1, 1, 1),
        nbands=nbands, gvecs_per_k=[g_gamma], coeffs_per_k=[c_g],
        energies_kn=e_g, sym_ops=[np.eye(3, dtype=np.int32)], n_occ=2,
        atom_positions=np.array([[0.01, 0.0, 0.0]]),
    )
    H_brk = np.diag([-0.6, -0.05, 0.55, 0.35]).astype(np.complex128)
    H_brk[2, 3] = 0.05 + 0.07j
    H_brk[3, 2] = 0.05 - 0.07j
    E_g_old, U_g_old = np.linalg.eigh(H_brk)
    with WfnLoader(str(w_g_old), mesh=cpu_mesh_2x2) as wo:
        _write_rotations_from_wfn(
            rot_g, wo, U_full=U_g_old[None, :, :], E_full_ry=E_g_old[None, :],
            band_start=0, band_stop=nb_active, k_storage="full",
        )

    with WfnLoader(str(w_g_new), mesh=cpu_mesh_2x2) as wn:
        inp_full = _build_sc_inputs(
            wn, cpu_mesh_2x2, input_dir=str(tmp_path), band_stop=nb_active,
            sc_on_ibz=True,
        )
        inp_triv = _replace(inp_full, sym=wn.symmetry().trivial_view(), kstar=None)
        st_full = transfer_qp_hamiltonian_from_wfn(inp_full, str(rot_g), str(w_g_old))
        st_triv = transfer_qp_hamiltonian_from_wfn(inp_triv, str(rot_g), str(w_g_old))
        H_full = np.asarray(jax.device_get(st_full.H_qp_dft), dtype=np.complex128)[0]
        H_triv = np.asarray(jax.device_get(st_triv.H_qp_dft), dtype=np.complex128)[0]
        np.testing.assert_allclose(H_triv, H_full, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(abs(H_triv[2, 3]), 0.0, atol=1e-12)
        np.testing.assert_allclose(H_triv[2, 2], 0.45, atol=1e-12)
        np.testing.assert_allclose(H_triv[3, 3], 0.45, atol=1e-12)
        for _, D, anti in little_group_band_representations(
            wn, mesh=cpu_mesh_2x2, parents=[0], band_start=0, band_stop=nb_active,
        )[0]:
            img = D.conj().T @ H_triv @ D
            if anti:
                img = np.conj(img)
            np.testing.assert_allclose(img, H_triv, rtol=1e-12, atol=1e-12)

    # --- Case 2: Multi-k (2x2x1 C4v, 3 IBZ -> 4 full BZ) with trivial_view() ---
    # Construct C4v-closed 4-band subspaces at all 3 IBZ k-points:
    #   k0 = (0, 0, 0), k1 = (0.5, 0, 0), k2 = (0.5, 0.5, 0).
    k_ibz = np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]], dtype=np.float64,
    )
    g_x = np.array(
        [[0, 0, 0], [-1, 0, 0],
         [0, 1, 0], [-1, 1, 0], [0, -1, 0], [-1, -1, 0],
         [0, 0, 1], [-1, 0, 1], [0, 0, -1], [-1, 0, -1]],
        dtype=np.int32,
    )
    c_x = np.zeros((nbands, 1, g_x.shape[0]), dtype=np.complex128)
    c_x[0, 0, [0, 1]] = inv_s2
    c_x[1, 0, 0] = 1j * inv_s2
    c_x[1, 0, 1] = -1j * inv_s2
    c_x[2, 0, [2, 3, 4, 5]] = 0.5
    c_x[3, 0, [2, 3]] = 0.5
    c_x[3, 0, [4, 5]] = -0.5
    c_x[4, 0, [6, 7]] = inv_s2
    c_x[5, 0, [8, 9]] = inv_s2

    g_m = np.array(
        [[0, 0, 0], [-1, 0, 0], [0, -1, 0], [-1, -1, 0],
         [0, 0, 1], [-1, 0, 1], [0, -1, 1], [-1, -1, 1],
         [0, 0, -1], [-1, 0, -1], [0, -1, -1], [-1, -1, -1]],
        dtype=np.int32,
    )
    c_m = np.zeros((nbands, 1, g_m.shape[0]), dtype=np.complex128)
    c_m[0, 0, 0:4] = np.array([1, 1, 1, 1]) * 0.5
    c_m[1, 0, 0:4] = np.array([1, -1, -1, 1]) * 0.5
    c_m[2, 0, 0:4] = np.array([1, -1, 1, -1]) * 0.5
    c_m[3, 0, 0:4] = np.array([1, 1, -1, -1]) * 0.5
    c_m[4, 0, 4:8] = 0.5
    c_m[5, 0, 8:12] = 0.5

    e_ibz = np.array([
        [-0.5, -0.1, 0.4, 0.4, 1.0, 1.2],
        [-0.45, -0.05, 0.45, 0.55, 1.05, 1.25],
        [-0.4, 0.0, 0.5, 0.5, 1.1, 1.3],
    ], dtype=np.float64)
    w_mk_new = tmp_path / "WFN_mk_new.h5"
    w_mk_old = tmp_path / "WFN_mk_old.h5"
    rot_mk = tmp_path / "rot_mk.h5"
    _write_bgw_wfn(
        w_mk_new, kpoints=k_ibz, kweights=np.array([0.25, 0.5, 0.25]),
        kgrid=(2, 2, 1), nbands=nbands,
        gvecs_per_k=[g_gamma, g_x, g_m], coeffs_per_k=[c_g, c_x, c_m],
        energies_kn=e_ibz, sym_ops=_C4V_2D_OPS, n_occ=2,
        atom_positions=np.array([[0.0, 0.0, 0.0]]),
    )

    # Extract unfolded full-BZ orbitals from w_mk_new to build broken-sym C1 old WFN
    with WfnLoader(str(w_mk_new), mesh=cpu_mesh_2x2) as wn_ref:
        ref_sym = wn_ref.symmetry()
        nk_full = int(ref_sym.unfolded_kpts.shape[0])
        assert nk_full == 4
        k_full = np.asarray(ref_sym.unfolded_kpts, dtype=np.float64)
        ng_full = np.asarray(wn_ref.ngk_valid(k="full_bz"), dtype=np.int32)
        g_full = np.asarray(wn_ref.gvecs(k="full_bz"), dtype=np.int32)
        psi_full = np.asarray(jax.device_get(wn_ref.load(bands=(0, nbands), k="full_bz")))
        e_full_dft = e_ibz[np.asarray(ref_sym.irr_idx_k, dtype=np.int64)]

    _write_bgw_wfn(
        w_mk_old, kpoints=k_full, kweights=np.full(nk_full, 0.25),
        kgrid=(2, 2, 1), nbands=nbands,
        gvecs_per_k=[g_full[ik, :int(ng_full[ik])] for ik in range(nk_full)],
        coeffs_per_k=[psi_full[ik, :nbands, :, :int(ng_full[ik])] for ik in range(nk_full)],
        energies_kn=e_full_dft, sym_ops=[np.eye(3, dtype=np.int32)], n_occ=2,
        atom_positions=np.array([[0.02, 0.0, 0.0]]),
    )

    # Star-consistent symmetry-breaking H_old across all 4 full-BZ k-points
    U_mk = np.zeros((nk_full, nb_active, nb_active), dtype=np.complex128)
    E_mk = np.zeros((nk_full, nb_active), dtype=np.float64)
    for ik in range(nk_full):
        H_k = np.diag([-0.55, -0.05, 0.55, 0.35]).astype(np.complex128)
        H_k[2, 3] = 0.04 + 0.06j
        H_k[3, 2] = 0.04 - 0.06j
        ek, uk = np.linalg.eigh(H_k)
        E_mk[ik], U_mk[ik] = ek, uk
    with WfnLoader(str(w_mk_old), mesh=cpu_mesh_2x2) as wo:
        _write_rotations_from_wfn(
            rot_mk, wo, U_full=U_mk, E_full_ry=E_mk,
            band_start=0, band_stop=nb_active, k_storage="full",
        )

    with WfnLoader(str(w_mk_new), mesh=cpu_mesh_2x2) as wn:
        inp_ibz = _build_sc_inputs(
            wn, cpu_mesh_2x2, input_dir=str(tmp_path), band_stop=nb_active,
            sc_on_ibz=True,
        )
        inp_triv_mk = _replace(inp_ibz, sym=wn.symmetry().trivial_view(), kstar=None)
        st_ibz = transfer_qp_hamiltonian_from_wfn(inp_ibz, str(rot_mk), str(w_mk_old))
        st_triv_mk = transfer_qp_hamiltonian_from_wfn(inp_triv_mk, str(rot_mk), str(w_mk_old))

        H_ibz = np.asarray(jax.device_get(st_ibz.H_qp_dft), dtype=np.complex128)
        H_triv_mk = np.asarray(jax.device_get(st_triv_mk.H_qp_dft), dtype=np.complex128)
        assert H_triv_mk.shape == (4, nb_active, nb_active)

        # Broadcast IBZ result to full BZ and verify exact parity at all 4 k-points
        H_ibz_full = np.asarray(inp_ibz.kstar.broadcast(H_ibz), dtype=np.complex128)
        np.testing.assert_allclose(H_triv_mk, H_ibz_full, rtol=1e-12, atol=1e-12)

        # Verify invariance under every little-group op at all 4 full-BZ k-points
        file_sym = wn.symmetry()
        n_sp = int(np.asarray(file_sym.sym_matrices).shape[0])
        reps_by_p = little_group_band_representations(
            wn, mesh=cpu_mesh_2x2, parents=[0, 1, 2],
            band_start=0, band_stop=nb_active,
        )
        for kf in range(nk_full):
            p = int(file_sym.irr_idx_k[kf])
            anti_frame = bool(int(file_sym.sym_idx_k[kf]) >= n_sp)
            for _, D, anti in reps_by_p[p]:
                D_use = np.conj(D) if anti_frame else D
                img = D_use.conj().T @ H_triv_mk[kf] @ D_use
                if anti:
                    img = np.conj(img)
                np.testing.assert_allclose(img, H_triv_mk[kf], rtol=1e-12, atol=1e-12)


def test_slice_carry_kernel_no_all_gather_hlo_and_parity_2x2(cpu_mesh_2x2):
    """P1-1: _slice_carry_2d (via staged_reshard.permute_sharded_axis) emits ZERO all-gather."""
    from common.collectives import device_put_process_local
    from gw.sc_iteration import _carry_sharding, _slice_carry_2d

    rng = np.random.default_rng(1101)
    nb_new = 6
    nb_pad = 8
    nk = 2
    H_host = (
        rng.standard_normal((nk, nb_pad, nb_pad))
        + 1j * rng.standard_normal((nk, nb_pad, nb_pad))
    ).astype(np.complex128)
    face_sh = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    H_dev = device_put_process_local(H_host, face_sh)

    carry_sh = _carry_sharding(nb_new, cpu_mesh_2x2)
    assert tuple(carry_sh.spec) == (None, "x", "y")

    out = _slice_carry_2d(H_dev, nb_new, cpu_mesh_2x2, carry_sh)
    assert out.shape == (nk, nb_new, nb_new)
    assert out.sharding == carry_sh
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(out), dtype=np.complex128),
        H_host[:, :nb_new, :nb_new],
    )

    hlo_text = (
        jax.jit(lambda a: _slice_carry_2d(a, nb_new, cpu_mesh_2x2, carry_sh))
        .lower(H_dev)
        .compile()
        .as_text()
        .lower()
    )
    hlo_ops = "\n".join(line for line in hlo_text.splitlines() if "=" in line and "{" not in line.split("=", 1)[0])
    assert "all-gather" not in hlo_ops, f"Unexpected all-gather in HLO:\n{hlo_ops}"
    assert "all_gather" not in hlo_ops, f"Unexpected all_gather in HLO:\n{hlo_ops}"
    assert "all-to-all" in hlo_ops


def test_gw_output_write_results_stamps_bispinor_for_2c_soc(tmp_path, cpu_mesh_2x2):
    """P1-2: serial write_results and collective write_qp_rotations_artifact stamp bispinor on 2c-SOC."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from file_io.qp_wfn import QP_ROTATIONS_GROUP, read_qp_rotations_header_with_provenance
    from gw.gw_config import QPSolver
    from gw.gw_output import GWResults, write_results
    from gw.sc_iteration import write_qp_rotations_artifact

    w_soc = tmp_path / "WFN_2csoc.h5"
    _make_symmetric_2x2x1_wfn(
        w_soc, nbands=6, nspinor=2, seed=1201, sym_ops=[np.eye(3, dtype=np.int32)],
    )
    rng = np.random.default_rng(1202)
    nb = 4
    nk = 4
    U_full = np.stack([_random_unitary(rng, nb) for _ in range(nk)], axis=0)
    E_full_ry = np.linspace(-0.5, 0.9, nk * nb).reshape(nk, nb)
    zeros_3d = np.zeros((nk, nb, nb), dtype=np.complex128)

    with WfnLoader(str(w_soc), mesh=cpu_mesh_2x2) as wfn:
        sym = wfn.symmetry()

        # 1. Serial gw_output.write_results with explicit bispinor=False (2c-SOC)
        out_2c = tmp_path / "out_2c"
        out_2c.mkdir()
        res_2c = GWResults(
            E_dft_ry=E_full_ry - 0.05,
            E_qp_ry=E_full_ry,
            U_qp=U_full,
            sig_x=zeros_3d,
            sig_sx=zeros_3d,
            sig_coh=zeros_3d,
            sig_h=zeros_3d,
            kin_ion_ry=zeros_3d,
            band_start=0,
            band_stop=nb,
            use_ppm=False,
            sigma_omega_h5_path=None,
        )
        write_results(
            res_2c,
            str(out_2c / "sigma_diag.dat"),
            str(out_2c / "eqp0.dat"),
            str(out_2c / "eqp1.dat"),
            str(out_2c),
            (2, 2, 1),
            sym,
            wfn,
            print_fn=lambda *_a: None,
            degeneracy_policy="disabled",
            degeneracy_tol_ry=1e-4,
            write_qp_rotations=True,
            qp_rotations_k_storage="full",
            qp_solver=QPSolver.ONE_SHOT_DFT,
            bispinor=False,
        )
        hdr_2c = read_qp_rotations_header_with_provenance(
            str(out_2c / "sigma_mnk.h5"), mesh=cpu_mesh_2x2,
        )
        assert hdr_2c["nspinor"] == 2
        assert hdr_2c["bispinor"] is False

        # 2. Collective one-shot write_qp_rotations_artifact path (gw_jax.py:2618)
        coll_path = tmp_path / "sigma_mnk_coll.h5"
        write_qp_rotations_artifact(
            str(coll_path),
            U_mnk=U_full,
            E_qp_ry=E_full_ry,
            band_start=0,
            band_stop=nb,
            sym=sym,
            wfn=wfn,
            kgrid=(2, 2, 1),
            k_storage="full",
            print_fn=lambda *_a: None,
            mesh=cpu_mesh_2x2,
            qp_solver="one_shot_dft",
            qp_energy_definition="linearized_z1",
            sigma_eval_provenance="at_edft",
            nspinor=int(wfn.nspinor),
            bispinor=False,
            group=QP_ROTATIONS_GROUP,
        )
        hdr_coll = read_qp_rotations_header_with_provenance(
            str(coll_path), mesh=cpu_mesh_2x2,
        )
        assert hdr_coll["nspinor"] == 2
        assert hdr_coll["bispinor"] is False


def test_negative_control_nan_kpoints_and_tampered_star_tables(tmp_path, cpu_mesh_1x1):
    """P1-4: NaN in artifact kpoints_crys and tampered star_tables both refuse loudly."""
    from ffi import _services
    _services.ensure_on_path()
    import symmetry_maps as _sm
    from wfn_loader import WfnLoader
    from file_io.kin_ion import broadcast_ibz_to_full_bz
    from gw.sc_seed_transfer import transfer_qp_hamiltonian_from_wfn

    w_old = tmp_path / "WFN_p14_old.h5"
    w_new = tmp_path / "WFN_p14_new.h5"
    rot_nan = tmp_path / "rot_nan_k.h5"
    rot_star_sidx = tmp_path / "rot_star_sidx.h5"
    rot_star_nsp = tmp_path / "rot_star_nsp.h5"

    _make_symmetric_2x2x1_wfn(w_old, nbands=6, seed=1301, sym_ops=_C4V_2D_OPS)
    _make_symmetric_2x2x1_wfn(
        w_new, nbands=6, seed=1302, sym_ops=[np.eye(3, dtype=np.int32)],
    )

    rng = np.random.default_rng(1303)
    with WfnLoader(str(w_old), mesh=cpu_mesh_1x1) as wo:
        sym_o = wo.symmetry()
        star_o = _sm.star_tables_of(sym_o)
        U_ibz = np.stack([_random_real_orthogonal(rng, 4) for _ in range(3)], axis=0)
        E_ibz = np.stack([np.linspace(-0.5, 0.9, 4) + 0.03 * i for i in range(3)], axis=0)
        U_full = np.asarray(broadcast_ibz_to_full_bz(U_ibz, *star_o), dtype=np.complex128)
        E_full = np.asarray(broadcast_ibz_to_full_bz(E_ibz, *star_o), dtype=np.float64)
        for p in (rot_nan, rot_star_sidx, rot_star_nsp):
            stored = _write_rotations_from_wfn(
                p, wo, U_full=U_full, E_full_ry=E_full,
                band_start=0, band_stop=4, k_storage="ibz",
            )
            assert stored == "ibz"

    # 1. NaN in qp_rotations/kpoints_crys must not be swallowed by max(abs(dk)) > tol
    with h5py.File(rot_nan, "r+") as h5:
        h5["qp_rotations/kpoints_crys"][0, 0] = np.nan

    # 2. Tamper sym_idx_k (flips TRS conjugation bit relative to old_wfn.symmetry())
    with h5py.File(rot_star_sidx, "r+") as h5:
        sidx = np.asarray(h5["qp_rotations/sym_idx_k"][()], dtype=np.int32)
        nsp = int(h5["qp_rotations/U_mnk"].attrs["n_sym_spatial"])
        sidx[0] = (sidx[0] + nsp) % (2 * nsp)
        h5["qp_rotations/sym_idx_k"][...] = sidx

    # 3. Tamper n_sym_spatial on U_mnk
    with h5py.File(rot_star_nsp, "r+") as h5:
        nsp = int(h5["qp_rotations/U_mnk"].attrs["n_sym_spatial"])
        h5["qp_rotations/U_mnk"].attrs["n_sym_spatial"] = np.int32(max(1, nsp - 1))

    with WfnLoader(str(w_new), mesh=cpu_mesh_1x1) as wn:
        inp = _build_sc_inputs(wn, cpu_mesh_1x1, input_dir=str(tmp_path), band_stop=4)
        with pytest.raises(ValueError, match="GATE sc_seed_transfer_mismatch"):
            transfer_qp_hamiltonian_from_wfn(inp, str(rot_nan), str(w_old))
        with pytest.raises(ValueError, match="GATE sc_seed_transfer_mismatch"):
            transfer_qp_hamiltonian_from_wfn(inp, str(rot_star_sidx), str(w_old))
        with pytest.raises(ValueError, match="GATE sc_seed_transfer_mismatch"):
            transfer_qp_hamiltonian_from_wfn(inp, str(rot_star_nsp), str(w_old))


def test_non_trim_antiunitary_trs_folded_complex_u_ibz_2x2(tmp_path, cpu_mesh_2x2):
    """P2-3: 4x1x1 TRS-folded non-TRIM (0.25,0,0)->(0.75,0,0) with genuine complex U_ibz.

    Exercises QPRotationsSlabSource.conj_flags[ik] == True on a non-TRIM TRS
    partner with large imaginary off-diagonals in H_old and verifies exact
    complex conjugation H_new(0.75) = W^H conj(H_old(0.25)) W to < 1e-12 Ry.
    """
    from ffi import _services
    _services.ensure_on_path()
    import symmetry_maps as _sm
    from wfn_loader import WfnLoader
    from file_io.kin_ion import broadcast_ibz_to_full_bz
    from file_io.qp_wfn import (
        QPRotationsSlabSource,
        read_qp_rotations_header_with_provenance,
    )
    from gw.sc_seed_transfer import transfer_qp_hamiltonian_from_wfn

    nb_active = 4
    nbands = 6
    rng = np.random.default_rng(1401)
    old_path = tmp_path / "WFN_4x1x1_old.h5"
    new_path = tmp_path / "WFN_4x1x1_new.h5"
    rot_path = tmp_path / "rot_4x1x1_ibz.h5"

    # 3 IBZ k-points on 4x1x1 with C1 spatial ops: TRS folds (0.25,0,0) -> (0.75,0,0)!
    k_ibz = np.array(
        [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64,
    )
    k_weights_ibz = np.array([0.25, 0.50, 0.25], dtype=np.float64)

    g_per_ibz = []
    c_per_ibz = []
    e_ibz_dft = np.zeros((3, nbands), dtype=np.float64)
    for ik in range(3):
        k = k_ibz[ik]
        gs = []
        for gx in range(-3, 4):
            for gy in range(-2, 3):
                for gz in range(-1, 2):
                    kg = k + np.array([gx, gy, gz], dtype=np.float64)
                    if float(np.dot(kg, kg)) <= 4.3:
                        gs.append([gx, gy, gz])
        g_k = np.array(gs, dtype=np.int32)
        g_per_ibz.append(g_k)
        c_per_ibz.append(_trs_orthonormal_bands(rng, g_k, k, nbands))
        # Degenerate DFT energies on active bands [0..3] so arbitrary complex W
        # commutes with diag(E_dft[:4]) and exact H_new = W^H H_old W holds!
        e_ibz_dft[ik] = np.array([-0.2, -0.2, -0.2, -0.2, 0.9, 1.2]) + 0.03 * ik

    _write_bgw_wfn(
        old_path, kpoints=k_ibz, kweights=k_weights_ibz, kgrid=(4, 1, 1),
        nbands=nbands, gvecs_per_k=g_per_ibz, coeffs_per_k=c_per_ibz,
        energies_kn=e_ibz_dft, nspin=1, nspinor=1,
        sym_ops=[np.eye(3, dtype=np.int32)], n_occ=2,
        atom_positions=np.array([[0.0, 0.0, 0.0]]),
    )

    with WfnLoader(str(old_path), mesh=cpu_mesh_2x2) as old_wfn:
        old_sym = old_wfn.symmetry()
        star_o = _sm.star_tables_of(old_sym)
        irr_o, sidx_o, nsp_o = star_o
        nk_full = int(old_sym.unfolded_kpts.shape[0])
        assert nk_full == 4
        old_kpts_full = np.asarray(old_sym.unfolded_kpts, dtype=np.float64)

        # Confirm (0.75, 0, 0) is strictly antiunitary TRS-folded from (0.25, 0, 0)
        kf_pos = int(np.argmin(np.linalg.norm(
            (old_kpts_full - np.array([0.25, 0.0, 0.0])) % 1.0, axis=1,
        )))
        kf_neg = int(np.argmin(np.linalg.norm(
            (old_kpts_full - np.array([0.75, 0.0, 0.0])) % 1.0, axis=1,
        )))
        assert int(irr_o[kf_pos]) == 1 and int(irr_o[kf_neg]) == 1
        assert int(sidx_o[kf_pos]) < int(nsp_o)
        assert int(sidx_o[kf_neg]) >= int(nsp_o)

        # Build genuine COMPLEX unitary U_ibz[1] at non-TRIM (0.25, 0, 0) so H_old
        # has large imaginary off-diagonals; real-orthogonal at TRIM k=0 and k=0.5.
        U_ibz = np.zeros((3, nb_active, nb_active), dtype=np.complex128)
        U_ibz[0] = _random_real_orthogonal(rng, nb_active)
        U_ibz[1] = _random_unitary(rng, nb_active)
        U_ibz[2] = _random_real_orthogonal(rng, nb_active)
        E_ibz_ry = np.array([
            [-0.7, -0.2, 0.3, 1.1],
            [-0.65, -0.1, 0.45, 1.35],
            [-0.6, -0.05, 0.5, 1.25],
        ], dtype=np.float64)
        H_pos_expected = (U_ibz[1] * E_ibz_ry[1][None, :]) @ U_ibz[1].conj().T
        assert float(np.max(np.abs(H_pos_expected.imag))) > 0.05

        U_full = np.asarray(broadcast_ibz_to_full_bz(U_ibz, *star_o), dtype=np.complex128)
        E_full_ry = np.asarray(broadcast_ibz_to_full_bz(E_ibz_ry, *star_o), dtype=np.float64)
        stored = _write_rotations_from_wfn(
            rot_path, old_wfn, U_full=U_full, E_full_ry=E_full_ry,
            band_start=0, band_stop=nb_active, k_storage="ibz",
            nspinor=1, bispinor=False,
        )
        assert stored == "ibz"

        # Explicitly assert QPRotationsSlabSource sets conj_flags == True at kf_neg!
        hdr = read_qp_rotations_header_with_provenance(str(rot_path), mesh=cpu_mesh_2x2)
        src = QPRotationsSlabSource(
            str(rot_path), header=hdr, kirr_to_kfull=np.arange(nk_full, dtype=np.int64),
        )
        assert not bool(src.conj_flags[kf_pos])
        assert bool(src.conj_flags[kf_neg])

        old_ngk_full = np.asarray(old_wfn.ngk_valid(k="full_bz"), dtype=np.int32)
        old_gvecs_full = np.asarray(old_wfn.gvecs(k="full_bz"), dtype=np.int32)
        psi_old_full = np.asarray(jax.device_get(old_wfn.load(bands=(0, nbands), k="full_bz")))
        e_old_dft_full = e_ibz_dft[np.asarray(irr_o, dtype=np.int64)]

    # Build WFN_new storing all 4 full-BZ k-points explicitly (so neither (0.25,0,0)
    # nor (0.75,0,0) is folded), with arbitrary complex unitary gauge W(k) on non-TRIM
    # k-points and real-orthogonal gauge on TRIM k-points.
    W_by_k = []
    new_gvecs = []
    new_coeffs = []
    for kf in range(nk_full):
        ng_o = int(old_ngk_full[kf])
        g_o = old_gvecs_full[kf, :ng_o]
        c_o = psi_old_full[kf, :nbands, :, :ng_o]
        is_trim = kf not in (kf_pos, kf_neg)
        W = _random_real_orthogonal(rng, nb_active) if is_trim else _random_unitary(rng, nb_active)
        W_by_k.append(W)
        c_rot = c_o.copy()
        c_rot[:nb_active] = np.einsum("mn,msg->nsg", W, c_o[:nb_active])
        g_perm = rng.permutation(ng_o)
        new_gvecs.append(g_o[g_perm])
        new_coeffs.append(c_rot[:, :, g_perm])

    _write_bgw_wfn(
        new_path, kpoints=old_kpts_full, kweights=np.full(nk_full, 0.25),
        kgrid=(4, 1, 1), nbands=nbands, gvecs_per_k=new_gvecs,
        coeffs_per_k=new_coeffs, energies_kn=e_old_dft_full,
        nspin=1, nspinor=1, sym_ops=[np.eye(3, dtype=np.int32)], n_occ=2,
        atom_positions=np.array([[0.03, 0.0, 0.0]]),
    )

    with WfnLoader(str(new_path), mesh=cpu_mesh_2x2) as new_wfn:
        inputs = _build_sc_inputs(
            new_wfn, cpu_mesh_2x2, input_dir=str(tmp_path),
            band_start=0, band_stop=nb_active, sc_on_ibz=False,
        )
        st = transfer_qp_hamiltonian_from_wfn(inputs, str(rot_path), str(old_path))
        H_new = np.asarray(jax.device_get(st.H_qp_dft), dtype=np.complex128)
        new_irr = np.asarray(new_wfn.symmetry().irr_idx_k, dtype=np.int64)

        for kf_new in range(nk_full):
            kf_old = int(new_irr[kf_new])
            W = W_by_k[kf_old]
            H_old_k = (U_full[kf_old] * E_full_ry[kf_old][None, :]) @ U_full[kf_old].conj().T
            H_exp = W.conj().T @ H_old_k @ W
            np.testing.assert_allclose(H_new[kf_new], H_exp, rtol=1e-12, atol=1e-12)

            if kf_old == kf_neg:
                # Must match W^H conj(H_old(0.25)) W, NOT unconjugated W^H H_old(0.25) W!
                H_conj_exp = W.conj().T @ np.conj(H_pos_expected) @ W
                H_wrong = W.conj().T @ H_pos_expected @ W
                np.testing.assert_allclose(H_new[kf_new], H_conj_exp, rtol=1e-12, atol=1e-12)
                assert float(np.max(np.abs(H_new[kf_new] - H_wrong))) > 0.1


# ---------------------------------------------------------------------------
# 8. Canonical distrib_la face ops & kpoint_utils return_umklapp / cKDTree
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_fixture", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
def test_distrib_la_new_face_ops_parity_and_hlo(request, mesh_fixture):
    """Verify col_scale_face, add_face_diagonal, all_finite_face, hermitian_part_checked on P=1 & P=4."""
    from distrib_la import (
        add_face_diagonal,
        all_finite_face,
        col_scale_face,
        hermitian_part_checked,
    )
    from common.collectives import device_put_process_local

    mesh = request.getfixturevalue(mesh_fixture)
    p = int(mesh.shape["x"])
    rng = np.random.default_rng(1501 + p)
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rep_1d = NamedSharding(mesh, P())
    rep_2d = NamedSharding(mesh, P(None, None))

    nk, n = 2, 8
    A_h = (rng.standard_normal((nk, n, n)) + 1j * rng.standard_normal((nk, n, n))).astype(np.complex128)
    v_1d = rng.standard_normal((n,)).astype(np.float64)
    v_2d = rng.standard_normal((nk, n)).astype(np.float64)
    A_d = device_put_process_local(A_h, face_sh)
    v1_d = device_put_process_local(v_1d, rep_1d)
    v2_d = device_put_process_local(v_2d, rep_2d)

    # 1. col_scale_face (1D & 2D vec, zero all-gather)
    cs1 = col_scale_face(A_d, v1_d, mesh=mesh)
    cs2 = col_scale_face(A_d, v2_d, mesh=mesh)
    assert cs1.sharding == face_sh and cs2.sharding == face_sh
    np.testing.assert_allclose(np.asarray(jax.device_get(cs1)), A_h * v_1d[None, None, :], atol=1e-14)
    np.testing.assert_allclose(np.asarray(jax.device_get(cs2)), A_h * v_2d[:, None, :], atol=1e-14)

    # 2. add_face_diagonal (full & nb_logical pad-zeroing)
    ad_full = add_face_diagonal(A_d, v2_d, mesh=mesh)
    exp_full = A_h.copy()
    for ik in range(nk):
        exp_full[ik, np.arange(n), np.arange(n)] += v_2d[ik]
    np.testing.assert_allclose(np.asarray(jax.device_get(ad_full)), exp_full, atol=1e-14)

    ad_log = add_face_diagonal(A_d, v2_d, nb_logical=6, mesh=mesh)
    exp_log = A_h.copy()
    exp_log[:, 6:, :] = 0.0
    exp_log[:, :, 6:] = 0.0
    for ik in range(nk):
        exp_log[ik, np.arange(6), np.arange(6)] += v_2d[ik, :6]
    np.testing.assert_allclose(np.asarray(jax.device_get(ad_log)), exp_log, atol=1e-14)

    # 3. all_finite_face
    assert bool(jax.device_get(all_finite_face(A_d, mesh=mesh))) is True
    A_nan = A_h.copy()
    A_nan[1, 5, 7] = np.nan
    assert bool(jax.device_get(all_finite_face(device_put_process_local(A_nan, face_sh), mesh=mesh))) is False
    A_inf = A_h.copy()
    A_inf[0, 1, 6] = np.inf
    assert bool(jax.device_get(all_finite_face(device_put_process_local(A_inf, face_sh), mesh=mesh))) is False

    # 4. hermitian_part_checked (single to_transpose_partner ppermute, 0 all-gather)
    H_h, fin_h, asym_h = hermitian_part_checked(A_d, mesh=mesh)
    exp_herm = 0.5 * (A_h + np.swapaxes(A_h.conj(), -1, -2))
    exp_asym = float(np.max(np.abs(A_h - np.swapaxes(A_h.conj(), -1, -2))))
    assert H_h.sharding == face_sh
    np.testing.assert_allclose(np.asarray(jax.device_get(H_h)), exp_herm, atol=1e-14)
    assert bool(jax.device_get(fin_h)) is True
    np.testing.assert_allclose(float(jax.device_get(asym_h)), exp_asym, atol=1e-14)

    _, fin_nan, _ = hermitian_part_checked(device_put_process_local(A_nan, face_sh), mesh=mesh)
    assert bool(jax.device_get(fin_nan)) is False

    if p == 2:
        # Verify HLO on 2x2: zero all-gather in all 4 ops, and exactly 1 collective-permute in hermitian_part_checked.
        def _ops(fn, *args):
            txt = jax.jit(fn).lower(*args).compile().as_text().lower()
            return "\n".join(ln for ln in txt.splitlines() if "=" in ln and "{" not in ln.split("=", 1)[0])

        for op_fn, args in (
            (lambda a, v: col_scale_face(a, v, mesh=mesh), (A_d, v2_d)),
            (lambda a, v: add_face_diagonal(a, v, nb_logical=6, mesh=mesh), (A_d, v2_d)),
            (lambda a: all_finite_face(a, mesh=mesh), (A_d,)),
        ):
            ops = _ops(op_fn, *args)
            assert "all-gather" not in ops and "all_gather" not in ops

        ops_hc = _ops(lambda a: hermitian_part_checked(a, mesh=mesh), A_d)
        assert "all-gather" not in ops_hc and "all_gather" not in ops_hc
        assert ops_hc.count("collective-permute(") == 1


def test_match_kpoints_periodic_umklapp_and_kdtree_fast_path():
    """Verify return_umklapp=True, backward-compat return_umklapp=False, and cKDTree path (nk > 256)."""
    from common.kpoint_utils import _KDTREE_PAIR_THRESHOLD, match_kpoints_periodic

    rng = np.random.default_rng(1601)
    # 1. Small grid (vectorized path): both sign=-1 and sign=+1 with umklapp shifts & seam jitter
    grid_small = np.stack(
        np.meshgrid(np.linspace(0, 0.75, 4), np.linspace(0, 0.75, 4), [0.0], indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    perm_s = rng.permutation(grid_small.shape[0])
    shifts_s = rng.integers(-2, 3, size=grid_small.shape, dtype=np.int32)
    dst_minus = grid_small[perm_s] + shifts_s + rng.uniform(-1e-8, 1e-8, size=grid_small.shape)

    idx_old, err_old = match_kpoints_periodic(dst_minus, grid_small, sign=-1, tol=1e-6)
    idx_u, g0_u, err_u = match_kpoints_periodic(
        dst_minus, grid_small, sign=-1, tol=1e-6, return_umklapp=True,
    )
    assert idx_old.dtype == np.int32 and idx_u.dtype == np.int32 and g0_u.dtype == np.int32
    assert np.array_equal(idx_old, perm_s)
    assert np.array_equal(idx_u, perm_s)
    assert np.array_equal(g0_u, shifts_s)
    assert err_old == err_u and err_u < 1e-6

    # sign=+1: k_dst + k_src[idx] == g0
    dst_plus = -grid_small[perm_s] + shifts_s
    idx_p, g0_p, err_p = match_kpoints_periodic(
        dst_plus, grid_small, sign=+1, tol=1e-6, return_umklapp=True,
    )
    assert np.array_equal(idx_p, perm_s)
    assert np.array_equal(g0_p, shifts_s)
    assert err_p < 1e-12

    # 2. Large grid (nk = 343 = 7x7x7 -> 343^2 = 117,649 > _KDTREE_PAIR_THRESHOLD) exercises cKDTree!
    pts_1d = np.arange(7, dtype=np.float64) / 7.0
    grid_large = np.stack(np.meshgrid(pts_1d, pts_1d, pts_1d, indexing="ij"), axis=-1).reshape(-1, 3)
    assert grid_large.shape[0] ** 2 > _KDTREE_PAIR_THRESHOLD
    perm_l = rng.permutation(grid_large.shape[0])
    shifts_l = rng.integers(-1, 2, size=grid_large.shape, dtype=np.int32)
    dst_large = grid_large[perm_l] + shifts_l
    dst_large[0, 0] -= 1.0e-17  # seam-adjacent IEEE-754 wrap check
    idx_l, g0_l, err_l = match_kpoints_periodic(
        dst_large, grid_large, sign=-1, tol=1e-6, return_umklapp=True,
    )
    assert np.array_equal(idx_l, perm_l)
    assert np.array_equal(g0_l, shifts_l)
    assert err_l < 1e-12

    # sign=+1 on cKDTree path
    dst_large_p = -grid_large[perm_l] + shifts_l
    idx_lp, g0_lp, err_lp = match_kpoints_periodic(
        dst_large_p, grid_large, sign=+1, tol=1e-6, return_umklapp=True,
    )
    assert np.array_equal(idx_lp, perm_l)
    assert np.array_equal(g0_lp, shifts_l)
    assert err_lp < 1e-12

    # Empty input with return_umklapp=True
    e_idx, e_g0, e_err = match_kpoints_periodic(
        np.zeros((0, 3)), np.zeros((0, 3)), return_umklapp=True,
    )
    assert e_idx.shape == (0,) and e_g0.shape == (0, 3) and e_err == 0.0


def test_make_initial_state_from_qp_rotations_2d_little_group_2x2(tmp_path, cpu_mesh_2x2):
    """Unified 2D little-group projector + _finalize_seeded_sc_state on make_initial_state_from_qp_rotations (moved > 0)."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from gw.sc_iteration import _carry_sharding, make_initial_state_from_qp_rotations

    nb_active, nbands = 4, 6
    wfn_path = tmp_path / "WFN_sym_same.h5"
    rot_path = tmp_path / "rot_sym_same.h5"
    g_gamma = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
         [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.int32,
    )
    c_sym = np.zeros((nbands, 1, g_gamma.shape[0]), dtype=np.complex128)
    c_sym[0, 0, 0] = 1.0
    c_sym[1, 0, 1:5] = 0.5
    c_sym[2, 0, 1], c_sym[2, 0, 2] = 1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0)
    c_sym[3, 0, 3], c_sym[3, 0, 4] = 1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0)
    c_sym[4, 0, 9] = 1.0
    c_sym[5, 0, 10] = 1.0
    _write_bgw_wfn(
        wfn_path,
        kpoints=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        kweights=np.array([1.0]),
        kgrid=(1, 1, 1),
        nbands=nbands,
        gvecs_per_k=[g_gamma],
        coeffs_per_k=[c_sym],
        energies_kn=np.array([[-0.5, -0.1, 0.4, 0.4, 1.0, 1.2]], dtype=np.float64),
        sym_ops=_C4V_2D_OPS,
        n_occ=2,
    )

    H_brk = np.diag([-0.6, -0.05, 0.55, 0.35]).astype(np.complex128)
    H_brk[2, 3], H_brk[3, 2] = 0.04 + 0.02j, 0.04 - 0.02j
    E_old, U_old = np.linalg.eigh(H_brk)
    with WfnLoader(str(wfn_path), mesh=cpu_mesh_2x2) as wfn:
        _write_rotations_from_wfn(
            rot_path, wfn, U_full=U_old[None, :, :], E_full_ry=E_old[None, :],
            band_start=0, band_stop=nb_active, k_storage="full",
        )
        inp = _build_sc_inputs(
            wfn, cpu_mesh_2x2, input_dir=str(tmp_path), band_stop=nb_active,
            initial_state_role="external_qp_seed", initial_seed_path=str(rot_path),
        )
        state = make_initial_state_from_qp_rotations(inp, str(rot_path))
        assert state.H_qp_dft.shape == (1, nb_active, nb_active)
        assert state.H_qp_dft.sharding == _carry_sharding(nb_active, cpu_mesh_2x2)
        H_out = np.asarray(jax.device_get(state.H_qp_dft), dtype=np.complex128)[0]
        np.testing.assert_allclose(H_out[2, 2], 0.45, atol=1e-12)
        np.testing.assert_allclose(H_out[3, 3], 0.45, atol=1e-12)
        np.testing.assert_allclose(abs(H_out[2, 3]), 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 9. Regression tests for Critic O3 P0/P1/P2 hardening fixes
# ---------------------------------------------------------------------------


def test_little_group_projection_2d_nan_gate_never_swallowed(tmp_path, monkeypatch, cpu_mesh_2x2):
    """P0: NaN/Inf in H_pad_stack or moved must raise GATE sc_little_group_projection_nonfinite."""
    from ffi import _services
    _services.ensure_on_path()
    from wfn_loader import WfnLoader
    from common.collectives import device_put_process_local
    from gw import sc_iteration as SI

    nb_active, nbands = 4, 6
    wfn_path = tmp_path / "WFN_sym_nan.h5"
    rot_path = tmp_path / "rot_sym_nan.h5"
    g_gamma = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0],
         [1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.int32,
    )
    c_sym = np.zeros((nbands, 1, g_gamma.shape[0]), dtype=np.complex128)
    c_sym[0, 0, 0] = 1.0
    c_sym[1, 0, 1:5] = 0.5
    c_sym[2, 0, 1], c_sym[2, 0, 2] = 1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0)
    c_sym[3, 0, 3], c_sym[3, 0, 4] = 1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0)
    c_sym[4, 0, 9] = 1.0
    c_sym[5, 0, 10] = 1.0
    _write_bgw_wfn(
        wfn_path,
        kpoints=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        kweights=np.array([1.0]),
        kgrid=(1, 1, 1),
        nbands=nbands,
        gvecs_per_k=[g_gamma],
        coeffs_per_k=[c_sym],
        energies_kn=np.array([[-0.5, -0.1, 0.4, 0.4, 1.0, 1.2]], dtype=np.float64),
        sym_ops=_C4V_2D_OPS,
        n_occ=2,
    )

    face_sh = NamedSharding(cpu_mesh_2x2, P(None, "x", "y"))
    with WfnLoader(str(wfn_path), mesh=cpu_mesh_2x2) as wfn:
        for bad_val in (np.nan, np.inf):
            H_bad = np.diag([-0.6, -0.05, 0.45, 0.45]).astype(np.complex128)[None, :, :]
            H_bad[0, 2, 2] = bad_val
            H_dev = device_put_process_local(H_bad, face_sh)
            with pytest.raises(ValueError, match="GATE sc_little_group_projection_nonfinite"):
                SI.project_hamiltonian_on_little_groups_2d(
                    wfn, H_dev, None,
                    band_start=0, band_stop=nb_active, nb_pad=nb_active,
                    mesh=cpu_mesh_2x2, panel_bytes=8 << 20,
                )

        # Defense-in-depth in make_initial_state_from_qp_rotations: NaN moved must never
        # fall into `moved > 0.0 == False` -> precomputed_eu.
        E_ok = np.array([-0.6, -0.05, 0.45, 0.45], dtype=np.float64)
        U_ok = np.eye(nb_active, dtype=np.complex128)
        _write_rotations_from_wfn(
            rot_path, wfn, U_full=U_ok[None, :, :], E_full_ry=E_ok[None, :],
            band_start=0, band_stop=nb_active, k_storage="full",
        )
        inp = _build_sc_inputs(
            wfn, cpu_mesh_2x2, input_dir=str(tmp_path), band_stop=nb_active,
            initial_state_role="external_qp_seed", initial_seed_path=str(rot_path),
        )
        monkeypatch.setattr(
            SI, "project_hamiltonian_on_little_groups_2d",
            lambda _wfn, H_stack, *_a, **_kw: (H_stack, float("nan")),
        )
        with pytest.raises(ValueError, match="GATE sc_little_group_projection_nonfinite"):
            SI.make_initial_state_from_qp_rotations(inp, str(rot_path))


def test_pad_host_face_to_device_1x1_1x2_2x1_and_oversize_gate(cpu_mesh_1x1):
    """P1-2: _pad_host_face_to_device handles slice(None, None, None) on px==1 / py==1 meshes."""
    from jax.sharding import Mesh
    from gw.sc_iteration import _pad_host_face_to_device

    rng = np.random.default_rng(1701)
    H_host = (rng.standard_normal((2, 3, 3)) + 1j * rng.standard_normal((2, 3, 3))).astype(np.complex128)
    devs = jax.devices()
    mesh_1x2 = Mesh(np.array(devs[:2]).reshape(1, 2), ("x", "y"))
    mesh_2x1 = Mesh(np.array(devs[:2]).reshape(2, 1), ("x", "y"))

    for mesh in (cpu_mesh_1x1, mesh_1x2, mesh_2x1):
        padded = _pad_host_face_to_device(H_host, target_side=6, mesh=mesh)
        assert padded.shape == (2, 6, 6)
        assert padded.sharding == NamedSharding(mesh, P(None, "x", "y"))
        got = np.asarray(jax.device_get(padded), dtype=np.complex128)
        np.testing.assert_array_equal(got[:, :3, :3], H_host)
        assert np.all(got[:, 3:, :] == 0.0)
        assert np.all(got[:, :, 3:] == 0.0)

    with pytest.raises(ValueError, match="exceeds target_side"):
        _pad_host_face_to_device(H_host, target_side=2, mesh=cpu_mesh_1x1)


def test_distrib_la_place_replicated_rejects_non_replicated_jax_array(cpu_mesh_1x1, cpu_mesh_2x2):
    """P1-4: _place_replicated refuses non-replicated concrete jax.Arrays without D2H gather."""
    from distrib_la import add_face_diagonal, col_scale_face
    from common.collectives import device_put_process_local
    from gw.sc_iteration import _carry_sharding, _slice_carry_2d

    rng = np.random.default_rng(1801)
    nk, n = 2, 8
    A_h = (rng.standard_normal((nk, n, n)) + 1j * rng.standard_normal((nk, n, n))).astype(np.complex128)
    v_h = rng.standard_normal((n,)).astype(np.float64)
    A_d = device_put_process_local(A_h, NamedSharding(cpu_mesh_2x2, P(None, "x", "y")))

    # Sharded 1D jax.Array on target mesh -> must raise ValueError (no hidden D2H)
    v_sharded = device_put_process_local(v_h, NamedSharding(cpu_mesh_2x2, P("y")))
    with pytest.raises(ValueError, match="replicated jax.Array"):
        col_scale_face(A_d, v_sharded, mesh=cpu_mesh_2x2)
    with pytest.raises(ValueError, match="replicated jax.Array"):
        add_face_diagonal(A_d, v_sharded, mesh=cpu_mesh_2x2)

    # Replicated on a DIFFERENT mesh -> must also raise ValueError
    v_other_mesh = device_put_process_local(v_h, NamedSharding(cpu_mesh_1x1, P()))
    with pytest.raises(ValueError, match="replicated jax.Array"):
        col_scale_face(A_d, v_other_mesh, mesh=cpu_mesh_2x2)

    # Host NumPy array still works cleanly
    out_np = col_scale_face(A_d, v_h, mesh=cpu_mesh_2x2)
    np.testing.assert_allclose(np.asarray(jax.device_get(out_np)), A_h * v_h[None, None, :], atol=1e-14)

    # _slice_carry_2d pre-placed idx_dev path (concrete array with nb_pad > nb_new)
    out_sh = _carry_sharding(6, cpu_mesh_2x2)
    sliced = _slice_carry_2d(A_d, 6, cpu_mesh_2x2, out_sh)
    assert sliced.shape == (nk, 6, 6)
    assert sliced.sharding == out_sh
    np.testing.assert_allclose(np.asarray(jax.device_get(sliced)), A_h[:, :6, :6], atol=1e-14)


def test_to_transpose_partner_keep_diagonal_false_and_sigma_tangential_raw_move(cpu_mesh_2x2):
    """P1-1: keep_diagonal=False skips diagonal jnp.where select copy in HLO and matches raw partner semantics."""
    from lxkit import to_transpose_partner
    from common.collectives import device_put_process_local
    from gw.mpa.sigma_tangential import _raw_partner_move_fn

    spec = P(None, "x", "y")
    sh = NamedSharding(cpu_mesh_2x2, spec)
    rng = np.random.default_rng(1901)
    A_h = (rng.standard_normal((2, 4, 4)) + 1j * rng.standard_normal((2, 4, 4))).astype(np.complex128)
    A_d = device_put_process_local(A_h, sh)

    fn_keep = jax.jit(
        jax.shard_map(
            lambda t: to_transpose_partner(t, 2, keep_diagonal=True),
            mesh=cpu_mesh_2x2, in_specs=spec, out_specs=spec, check_vma=False,
        )
    )
    fn_raw = jax.jit(
        jax.shard_map(
            lambda t: to_transpose_partner(t, 2, keep_diagonal=False),
            mesh=cpu_mesh_2x2, in_specs=spec, out_specs=spec, check_vma=False,
        )
    )
    fn_sigma = _raw_partner_move_fn(cpu_mesh_2x2)

    out_keep = np.asarray(jax.device_get(fn_keep(A_d)), dtype=np.complex128)
    out_raw = np.asarray(jax.device_get(fn_raw(A_d)), dtype=np.complex128)
    out_sigma = np.asarray(jax.device_get(fn_sigma(A_d)), dtype=np.complex128)

    # Off-diagonal (0, 1) and (1, 0) tiles swap identically; diagonal (0, 0) and (1, 1) are zeroed when keep_diagonal=False.
    np.testing.assert_array_equal(out_raw[:, :2, 2:], A_h[:, 2:, :2])
    np.testing.assert_array_equal(out_raw[:, 2:, :2], A_h[:, :2, 2:])
    np.testing.assert_array_equal(out_raw[:, :2, :2], np.zeros((2, 2, 2), dtype=np.complex128))
    np.testing.assert_array_equal(out_raw[:, 2:, 2:], np.zeros((2, 2, 2), dtype=np.complex128))
    np.testing.assert_array_equal(out_keep[:, :2, :2], A_h[:, :2, :2])
    np.testing.assert_array_equal(out_keep[:, 2:, 2:], A_h[:, 2:, 2:])
    np.testing.assert_array_equal(out_sigma, out_raw)

    def _ops(fn):
        txt = fn.lower(A_d).compile().as_text().lower()
        return "\n".join(ln for ln in txt.splitlines() if "=" in ln and "{" not in ln.split("=", 1)[0])

    ops_raw = _ops(fn_raw)
    ops_sigma = _ops(fn_sigma)
    ops_keep = _ops(fn_keep)
    assert "select(" not in ops_raw and ops_raw.count("collective-permute(") == 1
    assert "select(" not in ops_sigma and ops_sigma.count("collective-permute(") == 1
    assert "select(" in ops_keep and ops_keep.count("collective-permute(") == 1


@pytest.mark.parametrize("mesh_fixture", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
def test_hermitian_part_checked_non_square_and_large_finite_no_overflow(request, mesh_fixture):
    """P2-2: hermitian_part_checked validates square trailing shape and avoids 0.5*(a+a^H) overflow at 1e308."""
    from distrib_la import hermitian_part_checked
    from common.collectives import device_put_process_local

    mesh = request.getfixturevalue(mesh_fixture)
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    # Non-square and 1D inputs must raise ValueError up front
    rect = device_put_process_local(np.zeros((2, 4, 6), dtype=np.complex128), face_sh)
    with pytest.raises(ValueError, match="square"):
        hermitian_part_checked(rect, mesh=mesh)
    with pytest.raises(ValueError, match="square"):
        hermitian_part_checked(np.zeros((4,), dtype=np.complex128), mesh=mesh)

    # Large finite Hermitian matrix near float64 max (~1.2e308): a + a^H would overflow to inf,
    # whereas 0.5 * a + 0.5 * a^H stays exact and finite.
    A_big = np.zeros((2, 4, 4), dtype=np.complex128)
    for ik in range(2):
        np.fill_diagonal(A_big[ik], 1.2e308)
        A_big[ik, 0, 3] = 1.0e308 + 0.5e308j
        A_big[ik, 3, 0] = 1.0e308 - 0.5e308j
        A_big[ik, 1, 2] = -1.1e308 + 0.3e308j
        A_big[ik, 2, 1] = -1.1e308 - 0.3e308j
    A_big_d = device_put_process_local(A_big, face_sh)
    H_h, fin_h, asym_h = hermitian_part_checked(A_big_d, mesh=mesh)
    assert bool(jax.device_get(fin_h)) is True
    H_out = np.asarray(jax.device_get(H_h), dtype=np.complex128)
    assert np.all(np.isfinite(H_out))
    np.testing.assert_allclose(H_out, A_big, rtol=1e-14, atol=0.0)
    assert float(jax.device_get(asym_h)) == 0.0
