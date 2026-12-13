"""Wave 27G Builder 3 unit & parity tests on P=4 CPU (2x2 mesh):

1. Tight-budget FFT box chunking in ``gw.qsgw_density.density_band_chunk`` and
   ``common.mtxel_sweep.plan_sweep`` (capped by ``min(TILE_BYTES, 0.25 * agreed_room)``
   via process-agreed ``lxkit.memory.room(bucketed=False)``, plus ``k_tile`` cap).
2. ``gw.hartree.direct_field_matrices`` 1-k streaming (O(1) in ``nk_irr``),
   ``donate_psi=True`` on owned spheres, and bispinor ``psi_charge`` deduplication
   with ``< 1e-13`` numerical parity on ``ns=1``, ``ns=2``, and ``ns=4`` (scalar
   and transverse), for both ``return_sharded=False`` and ``return_sharded=True``.
3. ``gw.cohsex_sigma`` host-staged ``sig_sx`` / ``sig_x`` ``n_occ`` band trimming
   even when ``compute_cohsex_sigma`` or callers pass ``green_cache={}``, verified
   via band-extent spy and ``< 1e-13`` parity across ``ns=1, 2`` and ``face``/``axis``.
4. ``gw.sigma_x_bispinor.clear_sigma_x_bispinor_caches`` wired into
   ``runtime._STAGE_CACHE_HOOK_SPECS`` and invoked by ``runtime.release_stage_caches()``.
5. ``gw.mpa.fit_driver`` multi-rank metadata/ledger reads routed through
   ``rank0_read_payload`` with zero peer ``h5py.File`` opens when ``mesh is not None``,
   and zero collective/deadlock when ``mesh is None``.
"""
from __future__ import annotations

import contextlib
import dataclasses
from pathlib import Path
import shutil
from types import SimpleNamespace as NS

# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

_REPO = Path(__file__).resolve().parents[2]
_HSUITE_WFN = _REPO / "tests/hsuite/fixture/WFN.h5"


@pytest.fixture(autouse=True)
def _kconv_xla_fallback_on_ffiless_cpu():
    """Use native kconv when available; fall back to xla_reference on FFI-less CPU."""
    from ffi import fft as ffi_fft

    use_xla = False
    if jax.devices()[0].platform == "cpu":
        try:
            from ffi.common import ffi_loader
            ok, _ = ffi_loader.probe_target("lorrax_mklfft_flat_k", "cpu")
            use_xla = not ok
        except Exception:
            use_xla = True
    ctx = ffi_fft.xla_reference() if use_xla else contextlib.nullcontext()
    with ctx:
        yield


@pytest.fixture(autouse=True)
def _isolate_lxkit_memory(monkeypatch):
    from lxkit import memory
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    monkeypatch.setattr(memory, "_HOOK", dict(memory._HOOK))


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape(shape), ("x", "y"))


def _make_ns1_wfn_copy(tmp_path: Path) -> Path:
    """Derive a valid 1-spinor WFN.h5 from the 2-spinor hsuite fixture (renormalized)."""
    dst = tmp_path / "WFN_ns1.h5"
    shutil.copyfile(_HSUITE_WFN, dst)
    with h5py.File(dst, "r+") as f:
        f["mf_header/kpoints/nspinor"][()] = np.int32(1)
        ngk = np.asarray(f["mf_header/kpoints/ngk"][()], dtype=np.int64)
        coeffs_2 = np.asarray(f["wfns/coeffs"][()], dtype=np.float64)  # (nb, 2, sum_ngk, 2)
        c1 = coeffs_2[:, :1, :, :].copy()
        offset = 0
        for ng in ngk:
            sl = slice(offset, offset + int(ng))
            z = c1[:, 0, sl, 0] + 1j * c1[:, 0, sl, 1]
            norms = np.sqrt(np.sum(np.abs(z) ** 2, axis=1))
            norms = np.where(norms > 0.0, norms, 1.0)
            c1[:, 0, sl, 0] /= norms[:, None]
            c1[:, 0, sl, 1] /= norms[:, None]
            offset += int(ng)
        del f["wfns/coeffs"]
        f.create_dataset("wfns/coeffs", data=c1)
    return dst


# ---------------------------------------------------------------------------
# 1. Tight-budget FFT box chunking & k_tile cap (qsgw_density & mtxel_sweep)
# ---------------------------------------------------------------------------


def test_w27g_1_tight_budget_density_band_chunk_and_plan_sweep(monkeypatch):
    """density_band_chunk and plan_sweep respect min(TILE_BYTES, 0.25 * agreed_room)
    down to 1 band/chunk and cap k_tile under tight budgets (< 1 GiB)."""
    from common.mtxel_sweep import Operator, SweepGeometry, plan_sweep, sweep_transient_bytes
    from gw.qsgw_density import DENSITY_BOX_COPIES, density_band_chunk
    from lxkit import memory
    from runtime.tiles import TILE_BYTES

    mesh = _mesh4((2, 2))
    # CrI3-like FFT grid (96x96x180 -> 1.66M points -> 3*2*1.66M*16 = 159 MB/band in density,
    # 4*2*1.66M*16 = 212 MB/band in scalar sweep).
    fft_grid = (96, 96, 180)
    n_grid = int(np.prod(fft_grid))
    ns = 2
    n_loc = 32

    # Unset / ample room (>= 4 GiB): uses TILE_BYTES (1 GiB).
    monkeypatch.setattr(memory, "room", lambda *, bucketed=True: int(8 << 30))
    c_ample = density_band_chunk(n_loc=n_loc, k_tile=1, ns=ns, n_grid=n_grid)
    box_per_band = DENSITY_BOX_COPIES * ns * n_grid * 16.0
    assert c_ample * box_per_band <= TILE_BYTES
    assert c_ample >= 6

    # Frontier CrI3 tight budget (2.0 GB -> 0.25 * room = 500 MB < 1 GiB): shrinks chunk strictly < 1 GiB!
    tight_2gb = int(2.0e9)
    monkeypatch.setattr(memory, "room", lambda *, bucketed=True: tight_2gb)
    c_2gb = density_band_chunk(n_loc=n_loc, k_tile=1, ns=ns, n_grid=n_grid)
    assert c_2gb < c_ample
    assert c_2gb * box_per_band <= int(0.25 * tight_2gb) < TILE_BYTES

    # Very tight room (200 MB -> 0.25 * room = 50 MB < 1 band): floors cleanly at 1 band/chunk.
    monkeypatch.setattr(memory, "room", lambda *, bucketed=True: int(200e6))
    c_floor = density_band_chunk(n_loc=n_loc, k_tile=1, ns=ns, n_grid=n_grid)
    assert c_floor == 1

    # plan_sweep: FFT band_chunk AND k_tile respect tight agreed_room!
    geom = SweepGeometry(
        mesh=mesh, fft_grid=fft_grid, ngkmax=2048, nb=128, ns=ns, nk=16, cell_volume=100.0,
    )
    band_op = Operator(apply=lambda *a: a[0], post=1.0, key=("dummy_band",))

    monkeypatch.setattr(memory, "room", lambda *, bucketed=True: int(16 << 30))
    plan_ample = plan_sweep(geom, band_op)
    sweep_box_per_band = 4.0 * ns * n_grid * 16.0
    assert plan_ample.band_chunk * sweep_box_per_band <= TILE_BYTES
    assert plan_ample.band_chunk >= 4

    monkeypatch.setattr(memory, "room", lambda *, bucketed=True: tight_2gb)
    plan_2gb = plan_sweep(geom, band_op)
    assert plan_2gb.band_chunk < plan_ample.band_chunk
    assert plan_2gb.band_chunk * sweep_box_per_band <= int(0.25 * tight_2gb) < TILE_BYTES
    assert sweep_transient_bytes(geom, band_op) < sweep_transient_bytes(
        geom, band_op, room_bytes=int(16 << 30)
    )

    monkeypatch.setattr(memory, "room", lambda *, bucketed=True: int(20e6))
    plan_floor = plan_sweep(geom, band_op)
    assert plan_floor.band_chunk == 1
    assert plan_floor.k_tile == 1

    # Small-block k_tile packing is ALSO bounded by agreed_room!
    geom_small = SweepGeometry(
        mesh=mesh, fft_grid=(8, 8, 8), ngkmax=128, nb=32, ns=1, nk=16, cell_volume=10.0,
    )
    g_op = Operator(apply_g=lambda *a: a[0], post=1.0, key=("dummy_g",))
    plan_k_ample = plan_sweep(geom_small, g_op, room_bytes=int(16 << 30))
    plan_k_tight = plan_sweep(geom_small, g_op, room_bytes=int(100_000))
    assert plan_k_ample.k_tile > 1
    assert plan_k_tight.k_tile == 1


# ---------------------------------------------------------------------------
# 2. V_H 1-k streaming parity + donate_psi=True (ns=1 and ns=2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("return_sharded", [False, True])
def test_w27g_2_vh_1k_streaming_parity_and_donate_psi(tmp_path, monkeypatch, ns, return_sharded):
    """V_H 1-k streaming + tight-budget chunking matches monolithic all-k reference
    to < 1e-13 on both ns=1 and ns=2 (sharded and host), loads only 1 k per call,
    and passes donate_psi=True on owned spheres."""
    from common import mtxel_sweep
    from common.collectives import gather_to_host
    from common.meta import Meta
    from gw import hartree
    from lxkit import memory
    from wfn_loader import WfnLoader

    mesh = _mesh4((2, 2))
    wfn_path = _HSUITE_WFN if ns == 2 else _make_ns1_wfn_copy(tmp_path)

    with WfnLoader(wfn_path, mesh=mesh, backend="eager") as wfn:
        assert int(wfn.nspinor) == ns
        sym = wfn.symmetry()
        nb = int(wfn.nbands)
        nval = min(int(wfn.nelec), nb)
        meta = Meta.from_system(wfn, sym, nval, nb - nval, nb, 1, False)

        # Spy on wfn.load k extents and sweep_matrix_elements donate_psi flag.
        load_k_counts: list[int] = []
        orig_load = wfn.load

        def _spy_load(*a, **kw):
            out = orig_load(*a, **kw)
            load_k_counts.append(int(out.shape[0]))
            return out

        donate_flags: list[bool] = []
        orig_sweep = mtxel_sweep.sweep_matrix_elements

        def _spy_sweep(*a, **kw):
            donate_flags.append(bool(kw.get("donate_psi", False)))
            return orig_sweep(*a, **kw)

        monkeypatch.setattr(wfn, "load", _spy_load)
        monkeypatch.setattr(mtxel_sweep, "sweep_matrix_elements", _spy_sweep)

        # Reference: monolithic all-k under ample room (16 GiB)
        monkeypatch.setattr(memory, "room", lambda *, bucketed=True: int(16 << 30))
        vh_ref = hartree.direct_field_matrices(
            wfn, sym, meta, truncation_2d=False, nb=nb, mesh=mesh,
            return_sharded=return_sharded,
        )
        vh_ref_np = np.asarray(gather_to_host(vh_ref) if return_sharded else vh_ref)
        assert len(load_k_counts) == 1 and load_k_counts[0] > 1
        assert donate_flags == [True], "owned monolithic V_H sweep must pass donate_psi=True"

        # 1-k streaming under tight room (forces k_chunk == 1 AND tight band_chunk)
        load_k_counts.clear()
        donate_flags.clear()
        monkeypatch.setattr(memory, "room", lambda *, bucketed=True: int(256 * 1024))
        vh_1k = hartree.direct_field_matrices(
            wfn, sym, meta, truncation_2d=False, nb=nb, mesh=mesh,
            return_sharded=return_sharded,
        )
        vh_1k_np = np.asarray(gather_to_host(vh_1k) if return_sharded else vh_1k)

        _, _, nk_irr = hartree.star_wedge_kspec(wfn, sym)
        assert nk_irr > 1
        # Two 1-k passes: nk_irr loads for rho + nk_irr loads for V_H sweep, NEVER > 1 k!
        assert len(load_k_counts) == 2 * nk_irr
        assert all(cnt == 1 for cnt in load_k_counts)
        assert len(donate_flags) == nk_irr and all(donate_flags)
        assert vh_1k_np.shape == vh_ref_np.shape
        np.testing.assert_allclose(vh_1k_np, vh_ref_np, rtol=1e-13, atol=1e-13)

        # Caller-supplied psi_G must NOT be donated (preserves caller buffer).
        if not return_sharded and ns == 1:
            donate_flags.clear()
            monkeypatch.setattr(memory, "room", lambda *, bucketed=True: int(16 << 30))
            k_spec, _, _ = hartree.star_wedge_kspec(wfn, sym)
            from common.wfn_layout import band_sphere_spec
            caller_psi = orig_load(bands=(0, nb), k=k_spec, sharding=band_sphere_spec())
            vh_caller = np.asarray(hartree.direct_field_matrices(
                wfn, sym, meta, truncation_2d=False, nb=nb, mesh=mesh, psi_G=caller_psi,
            ))
            assert donate_flags == [False]
            assert not caller_psi.is_deleted()
            np.testing.assert_allclose(vh_caller, vh_ref_np, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. Bispinor V_H: no duplicate psi_charge + 1-k transverse parity
# ---------------------------------------------------------------------------


def test_w27g_3_vh_bispinor_dedup_and_1k_transverse_parity(monkeypatch):
    """Bispinor scalar V_H loads only 2 Pauli components (no duplicate psi_charge),
    and bispinor transverse 1-k streaming matches monolithic all-k to < 1e-13."""
    from dataclasses import replace
    from common.meta import Meta
    from gw import hartree
    from lxkit import memory
    from wfn_loader import WfnLoader

    mesh = _mesh4((2, 2))
    with WfnLoader(_HSUITE_WFN, mesh=mesh, backend="eager") as wfn:
        sym = wfn.symmetry()
        nb = int(wfn.nbands)
        nval = min(int(wfn.nelec), nb)
        meta2 = Meta.from_system(wfn, sym, nval, nb - nval, nb, 1, False)
        meta4 = replace(meta2, nspinor=4, npol=4)

        load_ns_seen: list[int] = []
        orig_load = wfn.load

        def _spy_load(*a, **kw):
            out = orig_load(*a, **kw)
            load_ns_seen.append(int(out.shape[2]))
            return out

        monkeypatch.setattr(wfn, "load", _spy_load)

        # Scalar bispinor (include_transverse=False): only loads ns=2 Pauli block!
        monkeypatch.setattr(memory, "room", lambda *, bucketed=True: int(16 << 30))
        vh_2c = np.asarray(hartree.direct_field_matrices(
            wfn, sym, meta2, truncation_2d=False, nb=nb, mesh=mesh))
        load_ns_seen.clear()
        vh_4c_scalar = np.asarray(hartree.direct_field_matrices(
            wfn, sym, meta4, truncation_2d=False, nb=nb, mesh=mesh,
            include_transverse=False))
        assert load_ns_seen == [2], f"scalar bispinor should load ns=2 directly, got {load_ns_seen}"
        np.testing.assert_allclose(vh_4c_scalar, vh_2c, rtol=1e-13, atol=1e-13)

        # Transverse bispinor: monolithic all-k vs 1-k streamed (< 1e-13 parity on BOTH!)
        load_ns_seen.clear()
        exact_mono = hartree.direct_field_matrices(
            wfn, sym, meta4, truncation_2d=False, nb=nb, mesh=mesh,
            include_transverse=True)
        assert load_ns_seen == [4]

        load_ns_seen.clear()
        monkeypatch.setattr(memory, "room", lambda *, bucketed=True: int(512 * 1024))
        exact_1k = hartree.direct_field_matrices(
            wfn, sym, meta4, truncation_2d=False, nb=nb, mesh=mesh,
            include_transverse=True)
        _, _, nk_irr = hartree.star_wedge_kspec(wfn, sym)
        assert len(load_ns_seen) == 2 * nk_irr and all(s == 4 for s in load_ns_seen)
        np.testing.assert_allclose(
            np.asarray(exact_1k.charge), np.asarray(exact_mono.charge),
            rtol=1e-13, atol=1e-13,
        )
        np.testing.assert_allclose(
            np.asarray(exact_1k.transverse), np.asarray(exact_mono.transverse),
            rtol=1e-13, atol=1e-13,
        )


# ---------------------------------------------------------------------------
# 4. COHSEX host-staged n_occ trimming & < 1e-13 parity
# ---------------------------------------------------------------------------


def _build_cohsex_fixture(mesh: Mesh, *, nspinor: int, seed: int, layout: str = "face",
                          nb_full: int = 12, nb_sig: int = 4, n_occ: int = 2):
    """Compact P=4 (2x2) IBZ crystal fixture with nb_full >> n_occ for trimming checks."""
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from common.wfn_layout import psi_specs
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.v_q_g_flat import q_wedge
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from symmetry_maps import QirrOperator, SymMaps

    ns = int(nspinor)
    rng = np.random.default_rng(seed)
    kgrid = (3, 3, 1)
    fft_grid = (2, 3, 2)
    nk = int(np.prod(kgrid))
    logical_mu = int(np.prod(fft_grid))  # 12 centroids -> local=6 on (2, 2)
    cidx = np.stack(np.unravel_index(np.arange(logical_mu), fft_grid), 1).astype(np.int32)

    eye3 = np.eye(3, dtype=np.int32)
    my3 = np.diag([1, -1, 1]).astype(np.int32)
    sym_mats = np.stack([eye3, my3], axis=0)
    k_irr_frac = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 1.0 / 3.0, 0.0],
        [1.0 / 3.0, 0.0, 0.0],
        [1.0 / 3.0, 1.0 / 3.0, 0.0],
    ], dtype=np.float64)
    n_k_irr = int(k_irr_frac.shape[0])

    bvec = np.diag([0.5, 0.5, 0.5])
    avec = np.diag([2.0 * np.pi / 0.5] * 3)
    wfn_stub = NS(
        kpoints=k_irr_frac, kgrid=kgrid, fft_grid=fft_grid,
        nspin=1, nspinor=ns, n_sym=2, ntran=2,
        sym_matrices=sym_mats, translations=np.zeros((2, 3)),
        sym_translations=np.zeros((2, 3)),
        bvec=bvec, blat=1.0, avec=avec, alat=1.0,
        celvol=float(abs(np.linalg.det(avec))),
        bdot=bvec @ bvec.T, adot=avec @ avec.T,
        nbands=nb_full, nk=n_k_irr, nkpts=n_k_irr, trs_holds=True,
    )
    sym = SymMaps(wfn_stub)
    basis = PackedCentroidBasis.build(cidx, sym, fft_grid, mesh)
    plan = build_centroid_k_unfold_plan(
        sym, cidx, fft_grid, mesh, nspinor=ns,
        parent_k_frac=k_irr_frac, layout=basis.layout,
    )

    perm_my = np.zeros(logical_mu, dtype=np.int64)
    L_my_can = np.zeros((logical_mu, 3), dtype=np.float64)
    for idx_c in range(logical_mu):
        rx, ry, rz = cidx[idx_c]
        perm_my[idx_c] = np.ravel_multi_index((rx, (-ry) % 3, rz), fft_grid)
        L_my_can[idx_c, 1] = 0.0 if ry == 0 else -1.0

    psi_parent_can = (
        rng.normal(size=(n_k_irr, nb_full, ns, logical_mu))
        + 1j * rng.normal(size=(n_k_irr, nb_full, ns, logical_mu))
    ) / np.sqrt(logical_mu * nb_full * ns)
    if ns == 1:
        for ip in range(n_k_irr):
            kf = k_irr_frac[ip]
            if abs((2.0 * kf[1]) - round(2.0 * kf[1])) < 1e-10:
                psi_parent_can[ip] = 0.5 * (psi_parent_can[ip] + psi_parent_can[ip][:, :, perm_my])
            if np.allclose(2.0 * kf, np.rint(2.0 * kf), atol=1e-10):
                psi_parent_can[ip] = psi_parent_can[ip].real.astype(np.complex128)
            elif abs((2.0 * kf[0]) - round(2.0 * kf[0])) < 1e-10:
                ph_my = np.exp(2j * np.pi * (L_my_can @ kf))
                psi_parent_can[ip] = 0.5 * (
                    psi_parent_can[ip]
                    + np.conj(psi_parent_can[ip][:, :, perm_my] * ph_my[None, None, :])
                )

    base_e = np.concatenate([
        np.linspace(-0.85, -0.35, n_occ),
        np.linspace(0.25, 1.45, nb_full - n_occ),
    ])
    e_parent = np.broadcast_to(base_e[None, :], (n_k_irr, nb_full)).copy()
    e_full = e_parent[np.asarray(plan.irr_idx, dtype=np.int64)]
    occ_parent = np.zeros_like(e_parent)
    occ_parent[:, :n_occ] = 1.0
    occ_full = occ_parent[np.asarray(plan.irr_idx, dtype=np.int64)]

    n_pk = int(basis.n_packed)
    psi_parent_pk = basis.pack_host(psi_parent_can, axis=3)
    psi_mun_np = np.transpose(psi_parent_pk, (0, 2, 3, 1))
    psi_nmu_np = psi_parent_pk
    nmu_spec, mun_spec = psi_specs(layout)
    psi_mun_dev = device_put_process_local(psi_mun_np, NamedSharding(mesh, mun_spec))
    psi_nmu_dev = device_put_process_local(psi_nmu_np, NamedSharding(mesh, nmu_spec))
    enk_par_dev = device_put_process_local(e_parent, NamedSharding(mesh, P()))
    occ_par_dev = device_put_process_local(occ_parent, NamedSharding(mesh, P()))
    enk_full_dev = device_put_process_local(e_full, NamedSharding(mesh, P()))
    occ_full_dev = device_put_process_local(occ_full, NamedSharding(mesh, P()))
    carrier = ParentGreenCarrier(psi_nmu_dev, psi_mun_dev, enk_par_dev, occ_par_dev, plan, layout=layout)
    slices = BandSlices.from_band_edges(0, 0, n_occ, nb_sig, nb_full, b4_logical=nb_full)
    wfns = Wavefunctions(enk_full_dev, occ_full_dev, slices, green_parent=carrier, layout=layout)
    meta = NS(
        kgrid=kgrid, nkx=kgrid[0], nky=kgrid[1], nkz=kgrid[2],
        fft_grid=fft_grid, nk_tot=nk, n_rmu=logical_mu, n_mu_packed=n_pk,
        mu_basis=basis, mu_active_mask=np.asarray(basis.active_mask, dtype=bool),
        nb_sigma=nb_sig, b_id_4_sigma_user=nb_full, nelec=n_occ,
        nspin=1, nspinor=ns, nspinor_wfnfile=ns,
        cell_volume=float(wfn_stub.celvol), bvec=bvec,
    )

    tables_q, policy_q = q_wedge(sym=sym, centroid_indices=cidx, meta=meta, context="test V_q")
    nq_ibz = int(tables_q["q_irr_frac"].shape[0])
    V_wedge_np = np.zeros((nq_ibz, n_pk, n_pk), dtype=np.complex128)
    for iq in range(nq_ibz):
        a = (rng.normal(size=(logical_mu, logical_mu))
             + 1j * rng.normal(size=(logical_mu, logical_mu))) * 0.22
        v_log = a @ a.conj().T + 0.65 * np.eye(logical_mu, dtype=np.complex128)
        V_wedge_np[iq] = basis.pack_host(basis.pack_host(v_log, axis=0), axis=1)
    face = NamedSharding(mesh, P(None, "x", "y"))
    V_wedge_dev = device_put_process_local(V_wedge_np, face)
    V_wedge_dev, _ = policy_q.project_fixed_q(V_wedge_dev, sym.q_irr_full_idx, donate=True)
    V_wedge_np = np.asarray(V_wedge_dev)
    V_wedge_np = 0.5 * (V_wedge_np + np.swapaxes(V_wedge_np, -1, -2).conj())
    V_q = QirrOperator(values=device_put_process_local(V_wedge_np, face), **tables_q)
    W_q = QirrOperator(values=device_put_process_local(0.75 * V_wedge_np, face), **tables_q)
    return wfns, meta, V_q, W_q


@pytest.mark.parametrize("nspinor", [1, 2])
@pytest.mark.parametrize("layout", ["face", "axis"])
def test_w27g_4_cohsex_host_staged_n_occ_trimming_and_parity(monkeypatch, nspinor, layout):
    """Host-staged COHSEX trims sig_sx and sig_x to n_occ (verified by band-extent spy!)
    even with green_cache={}, and matches untrimmed resident reference to < 1e-13."""
    from common import collectives
    from ffi import fft as F
    from gw import cohsex_sigma, ppm_tau_kernel
    from lxkit import memory

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(memory, "room", lambda *, bucketed=True: int(1 << 40))
    nb_full, nb_sig, n_occ = 12, 4, 2
    wfns, meta, V_q, W_q = _build_cohsex_fixture(
        mesh, nspinor=nspinor, seed=27900 + 10 * nspinor + (1 if layout == "axis" else 0),
        layout=layout, nb_full=nb_full, nb_sig=nb_sig, n_occ=n_occ,
    )

    V_spill = dataclasses.replace(
        V_q, values=collectives.spill_to_q_host(V_q.values, delete=False), load=None,
    )
    W_spill = dataclasses.replace(
        W_q, values=collectives.spill_to_q_host(W_q.values, delete=False), load=None,
    )

    # Spy on BOTH _slice_green_faces_program (fires on every trimmed SX and X call!)
    # and ppm_tau_kernel._get_sigma_kij_kernel (records compiled face_shape[1]).
    seen_slice_calls: list[tuple[int, int]] = []
    orig_slice = cohsex_sigma._slice_green_faces_program

    def _spy_slice(m_xy, nbf, nbs, input_layout="face"):
        seen_slice_calls.append((int(nbf), int(nbs)))
        return orig_slice(m_xy, nbf, nbs, input_layout=input_layout)

    seen_eff_nb: list[int] = []
    orig_get_kern = ppm_tau_kernel._get_sigma_kij_kernel

    def _spy_get_kern(*a, **kw):
        fshape = kw.get("face_shape")
        if fshape is not None:
            seen_eff_nb.append(int(fshape[1]))
        return orig_get_kern(*a, **kw)

    monkeypatch.setattr(cohsex_sigma, "_slice_green_faces_program", _spy_slice)
    monkeypatch.setattr(ppm_tau_kernel, "_get_sigma_kij_kernel", _spy_get_kern)

    with F.xla_reference():
        # Reference: untrimmed resident COHSEX (green_cache={} keeps nb_full=12)
        ref = cohsex_sigma.compute_cohsex_sigma(
            wfns, V_q, W_q, meta, mesh, do_screened=True, compute_bare_x=True,
        )

        # Host-staged COHSEX: BOTH sig_sx AND sig_x MUST trim to n_occ=2, sig_coh uses nb_full=12!
        seen_slice_calls.clear()
        seen_eff_nb.clear()
        got = cohsex_sigma.compute_cohsex_sigma(
            wfns, V_spill, W_spill, meta, mesh, do_screened=True, compute_bare_x=True,
            _force_subtile_2d=(2, 2),
        )
        # Expect TWO trimmed slice calls: one for sig_sx (12->2) and one for sig_x (12->2)
        assert seen_slice_calls == [(nb_full, n_occ), (nb_full, n_occ)], (
            f"expected both sig_sx and sig_x to trim ({nb_full}->{n_occ}), got {seen_slice_calls}"
        )
        # First compiled kernel for sig_sx must have eff_nb == n_occ (2), sig_coh has nb_full (12)
        assert seen_eff_nb[0] == n_occ and nb_full in seen_eff_nb, (
            f"expected trimmed kernel eff_nb={n_occ} and coh eff_nb={nb_full}, got {seen_eff_nb}"
        )
        for key in ("sig_sx", "sig_coh", "sig_x"):
            err = float(np.max(np.abs(np.asarray(got[key]) - np.asarray(ref[key]))))
            assert err < 1e-13, f"COHSEX host-staged {key} ns={nspinor} layout={layout}: err={err:.3e}"

        # Direct warmed_sx with explicit non-None green_cache={} on host-staged W_q ALSO trims
        # (and reuses the cached eff_nb=n_occ compiled node with 0 untrimmed recompiles)!
        if nspinor == 1 and layout == "face":
            sx_k, _ = cohsex_sigma._make_cohsex_kernels(
                mesh, meta.kgrid, int(meta.nk_tot), **cohsex_sigma._face_kwargs(wfns),
            )
            occ = cohsex_sigma._resolve_Gij(None, meta, mesh, None, compact=True, host=True)
            seen_slice_calls.clear()
            seen_eff_nb.clear()
            direct_sx = sx_k(
                wfns, occ, W_spill, finalize_nb=nb_sig, green_cache={}, _force_subtile_2d=(2, 2),
            )
            assert seen_slice_calls == [(nb_full, n_occ)], (
                f"direct warmed_sx(..., green_cache={{}}) on host W_q must trim to {n_occ}, "
                f"got {seen_slice_calls}"
            )
            assert seen_eff_nb == [], (
                f"expected cached trimmed eff_nb={n_occ} node hit, got extra compiles {seen_eff_nb}"
            )
            err_dir = float(np.max(np.abs(np.asarray(direct_sx) - np.asarray(ref["sig_sx"]))))
            assert err_dir < 1e-13

            # Direct warmed_static_host_batch with SX-only ALSO trims to n_occ!
            seen_slice_calls.clear()
            batch_sx = sx_k._host_batch(
                wfns, occ, W_spill, include_sx=True, coh_brackets=None, _force_subtile_2d=(2, 2),
            )[0]
            assert seen_slice_calls == [(nb_full, n_occ)]
            err_batch = float(np.max(np.abs(
                np.asarray(batch_sx)[:, :nb_sig, :nb_sig] - np.asarray(ref["sig_sx"])
            )))
            assert err_batch < 1e-13


# ---------------------------------------------------------------------------
# 5. Bispinor _HOST_PACKED cache hook in runtime.release_stage_caches()
# ---------------------------------------------------------------------------


def test_w27g_5_bispinor_host_packed_cache_hook_wired_into_runtime():
    """runtime.release_stage_caches() invokes clear_sigma_x_bispinor_caches and clears _HOST_PACKED."""
    from common.collectives import device_put_process_local, spill_to_host
    from gw import sigma_x_bispinor

    assert ("gw.sigma_x_bispinor", "clear_sigma_x_bispinor_caches") in runtime._STAGE_CACHE_HOOK_SPECS

    mesh = _mesh4((2, 2))
    arr = device_put_process_local(
        np.ones((2, 4, 4), dtype=np.complex128),
        NamedSharding(mesh, P(None, "x", "y")),
    )
    spill = spill_to_host(arr)
    sigma_x_bispinor._HOST_PACKED[("test_key",)] = spill
    try:
        assert len(sigma_x_bispinor._HOST_PACKED) == 1
        invoked = runtime.release_stage_caches()
        assert "gw.sigma_x_bispinor.clear_sigma_x_bispinor_caches" in invoked
        assert len(sigma_x_bispinor._HOST_PACKED) == 0
        assert spill.is_deleted()
    finally:
        sigma_x_bispinor.clear_sigma_x_bispinor_caches()


# ---------------------------------------------------------------------------
# 6. MPA fit_driver.py rank0_read_payload & mesh=None guard
# ---------------------------------------------------------------------------


def test_w27g_6_mpa_fit_driver_rank0_read_payload_and_mesh_none_guard(tmp_path, monkeypatch):
    """mpa/fit_driver routes multi-rank metadata/ledger reads through rank0_read_payload
    with zero peer h5py.File opens when mesh is not None, and zero collective calls
    (no deadlock) when mesh is None."""
    from file_io import commit_state, mpa_store
    from gw.mpa import fit_driver

    mesh = _mesh4((2, 2))
    fit_path = tmp_path / "mpa_fit.h5"
    w_path = tmp_path / "w_samples.h5"

    # Build a small real allocated + finalized MPA fit store via mpa_store.
    n_q, n_mu, n_p = 1, 4, 2
    prov = {"screening_diagrams": "rpa", "solve_mode": "loewner"}
    cert = {"condition_max_allowed": 1.0e13, "backward_error_max_allowed": 1.0e-7}
    mpa_store.allocate_fit_store_collective(
        fit_path, mesh_xy=mesh, n_q=n_q, n_mu=n_mu, n_p=n_p,
        energy_unit="Ry", grid_hash="g0", table_hash="t0", centroid_hash="c0",
        unfold_tables=None, provenance=prov, ordered_residues=False,
    )
    # Mark block complete so finalize_fit_store succeeds on a valid store.
    om_blk = jax.device_put(
        np.ones((n_p, 1, n_mu, n_mu), dtype=np.complex128),
        NamedSharding(mesh, P(None, None, ("x", "y"), None)),
    )
    bp_blk = jax.device_put(
        np.ones((n_p, 1, n_mu, n_mu), dtype=np.complex128),
        NamedSharding(mesh, P(None, None, ("x", "y"), None)),
    )
    cond_blk = jax.device_put(
        np.ones((1, n_mu, n_mu), dtype=np.float64),
        NamedSharding(mesh, P(None, ("x", "y"), None)),
    )
    mpa_store.write_fit_block_collective(
        fit_path, 0, np.arange(n_mu, dtype=np.int64), om_blk, bp_blk,
        {"condition": cond_blk}, mesh_xy=mesh,
        block_condition_max=10.0, block_backward_error_max=1.0e-12,
        diagnostics_finite=True,
    )
    schedule = ((0, 0, n_mu),)

    # --- Part A: mesh is not None -> rank0_read_payload invoked, 0 peer h5py.File opens! ---
    # First capture rank-0 payload outputs cleanly, then simulate peer rank (rank 1 of 4)
    # where h5py.File MUST NEVER be opened.
    r0_stages: list[str] = []
    cached_payloads: dict[str, object] = {}
    real_encode = commit_state._encode_payload
    real_decode = commit_state._decode_payload

    def _sim_rank0_payload(path, *, stage, read, mesh=None):
        r0_stages.append(stage)
        # Round-trip through real _encode_payload/_decode_payload to prove full serializability!
        encoded = real_encode(read())
        cached_payloads[stage] = encoded
        return real_decode(encoded)

    monkeypatch.setattr(commit_state, "rank0_read_payload", _sim_rank0_payload)
    led_r0 = fit_driver._read_fit_completion_ledger_synced(fit_path, mesh_xy=mesh)
    assert led_r0["n_mu"] == n_mu and bool(np.asarray(led_r0["blocks_done"]).all())
    must_alloc_r0, res_led_r0 = fit_driver._validate_resume_synced(
        fit_path, mesh_xy=mesh, n_q=n_q, n_mu=n_mu, n_p=n_p,
        energy_unit="Ry", grid_hash="g0", table_hash="t0", centroid_hash="c0",
        provenance=prov, ordered_residues=False, schedule=schedule,
    )
    assert must_alloc_r0 is False and res_led_r0["n_q"] == n_q

    mpa_store.finalize_fit_store(fit_path, certification=cert)
    val_r0 = fit_driver._validate_fit_store_synced(fit_path, mesh_xy=mesh)
    assert val_r0["complete"] is True
    assert set(r0_stages) == {
        "mpa.fit_driver/final_ledger",
        "mpa.fit_driver/validate_resume",
        "mpa.fit_driver/validate_fit_store",
    }

    # Now simulate a PEER rank (rank 1 of 4): rank0_read_payload delivers rank 0's payload
    # WITHOUT calling read(); forbid ANY h5py.File open on the peer!
    peer_h5_opens: list[object] = []

    def _forbid_h5_open(*a, **kw):
        peer_h5_opens.append((a, kw))
        raise AssertionError(f"peer rank must NEVER open h5py.File directly: {a} {kw}")

    def _sim_peer_payload(path, *, stage, read, mesh=None):
        del path, read, mesh
        return real_decode(cached_payloads[stage])

    monkeypatch.setattr(h5py, "File", _forbid_h5_open)
    monkeypatch.setattr(commit_state, "rank0_read_payload", _sim_peer_payload)

    led_peer = fit_driver._read_fit_completion_ledger_synced(fit_path, mesh_xy=mesh)
    assert led_peer["n_mu"] == n_mu and np.array_equal(led_peer["blocks_done"], led_r0["blocks_done"])
    must_alloc_peer, res_led_peer = fit_driver._validate_resume_synced(
        fit_path, mesh_xy=mesh, n_q=n_q, n_mu=n_mu, n_p=n_p,
        energy_unit="Ry", grid_hash="g0", table_hash="t0", centroid_hash="c0",
        provenance=prov, ordered_residues=False, schedule=schedule,
    )
    assert must_alloc_peer is False and res_led_peer["n_q"] == n_q
    val_peer = fit_driver._validate_fit_store_synced(fit_path, mesh_xy=mesh)
    assert val_peer["complete"] is True
    assert peer_h5_opens == []

    # --- Part B: mesh is None -> NEVER invokes rank0_read_payload (zero deadlock!) ---
    monkeypatch.undo()  # restore h5py.File
    monkeypatch.setattr(
        commit_state, "rank0_read_payload",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("rank0_read_payload must NOT be called when mesh_xy is None")
        ),
    )
    led_none = fit_driver._read_fit_completion_ledger_synced(fit_path, mesh_xy=None)
    assert led_none["complete"] is True
    val_none = fit_driver._validate_fit_store_synced(fit_path, mesh_xy=None)
    assert val_none["complete"] is True
    # Also verify non-existent path resume check works cleanly with mesh_xy=None
    must_alloc_none, led_missing = fit_driver._validate_resume_synced(
        w_path, mesh_xy=None, n_q=n_q, n_mu=n_mu, n_p=n_p,
        energy_unit="Ry", grid_hash="g0", table_hash="t0", centroid_hash="c0",
        provenance=prov, ordered_residues=False, schedule=schedule,
    )
    assert must_alloc_none is True and led_missing is None


# ---------------------------------------------------------------------------
# 7. Zero agreed_room (0 B free at peak pressure) clamps strictly to 1
# ---------------------------------------------------------------------------


def test_w27g_7_zero_agreed_room_forces_strict_unit_chunks(monkeypatch):
    """room_bytes == 0 (or live lxkit.memory.room == 0) means 0 B free at peak
    pressure and MUST clamp k_chunk == 1, density_band_chunk == 1, and k_tile == 1
    rather than reverting to uncapped TILE_BYTES / full-k."""
    from common import mtxel_sweep
    from gw import hartree, qsgw_density
    from lxkit import memory
    from runtime.tiles import TILE_BYTES

    mesh = _mesh4((2, 2))
    fft_grid = (96, 96, 180)
    n_grid = int(np.prod(fft_grid))
    geom_band = mtxel_sweep.SweepGeometry(
        mesh=mesh, fft_grid=fft_grid, ngkmax=2048, nb=128, ns=2, nk=16, cell_volume=100.0,
    )
    band_op = mtxel_sweep.Operator(apply=lambda *a: a[0], post=1.0, key=("dummy_band",))
    geom_small = mtxel_sweep.SweepGeometry(
        mesh=mesh, fft_grid=(8, 8, 8), ngkmax=128, nb=32, ns=1, nk=16, cell_volume=10.0,
    )
    g_op = mtxel_sweep.Operator(apply_g=lambda *a: a[0], post=1.0, key=("dummy_g",))

    # Live memory.room == 0 -> agreed room is 0 (NOT None!).
    monkeypatch.setattr(memory, "room", lambda *, bucketed=True: 0)
    assert hartree._agreed_room_bytes() == 0
    assert qsgw_density._resolve_agreed_room_bytes() == 0
    assert mtxel_sweep._agreed_room_bytes() == 0
    assert mtxel_sweep._tile_cap_bytes(0) == 1

    # Explicit 0 / 0.0 stays 0; negative sentinel maps to None (uncapped fallback).
    for zero in (0, 0.0):
        assert qsgw_density._resolve_agreed_room_bytes(zero) == 0
        assert mtxel_sweep._agreed_room_bytes(zero) == 0
        assert qsgw_density.density_band_chunk(
            n_loc=32, k_tile=1, ns=2, n_grid=n_grid, room_bytes=zero,
        ) == 1
        dplan = qsgw_density.plan_density_scan(
            mesh=mesh, n_k=16, nb_carrier=32, n_active=16, ns=1,
            ngkmax=128, n_grid=512, have_U=True, budget_bytes=16.0e9,
            room_bytes=zero,
        )
        assert dplan.k_tile == 1
        assert dplan.band_chunk == 1
        splan_band = mtxel_sweep.plan_sweep(geom_band, band_op, room_bytes=zero)
        assert splan_band.band_chunk == 1
        assert splan_band.k_tile == 1
        splan_small = mtxel_sweep.plan_sweep(geom_small, g_op, room_bytes=zero)
        assert splan_small.k_tile == 1

    # Via live memory.room() == 0 (no explicit room_bytes).
    assert hartree._hartree_k_chunk_size(
        nk_irr=8, nb_load=32, ns=2, ngkmax=2048, mesh=mesh,
        agreed_room=hartree._agreed_room_bytes(),
    ) == 1
    assert qsgw_density.density_band_chunk(n_loc=32, k_tile=1, ns=2, n_grid=n_grid) == 1
    splan_live = mtxel_sweep.plan_sweep(geom_band, band_op)
    assert splan_live.band_chunk == 1
    assert splan_live.k_tile == 1

    # Contrast with unconfigured budget (KeyError -> None -> uncapped TILE_BYTES / full nk_irr).
    monkeypatch.setattr(
        memory, "room",
        lambda *, bucketed=True: (_ for _ in ()).throw(KeyError("budget")),
    )
    assert hartree._agreed_room_bytes() is None
    assert qsgw_density._resolve_agreed_room_bytes() is None
    assert qsgw_density._resolve_agreed_room_bytes(-1) is None
    assert mtxel_sweep._agreed_room_bytes() is None
    assert mtxel_sweep._agreed_room_bytes(-1) is None
    assert mtxel_sweep._tile_cap_bytes(None) == int(TILE_BYTES)
    assert hartree._hartree_k_chunk_size(
        nk_irr=8, nb_load=32, ns=2, ngkmax=2048, mesh=mesh, agreed_room=None,
    ) == 8
    assert qsgw_density.density_band_chunk(n_loc=32, k_tile=1, ns=2, n_grid=n_grid) >= 6
    assert mtxel_sweep.plan_sweep(geom_small, g_op).k_tile > 1
