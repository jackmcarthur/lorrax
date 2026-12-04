"""Wave 9 Lane 3 Bird's-Eye I/O Macro-Rearrangement tests (4 CPU devices, 2x2 mesh).

Verifies all five macro-rearrangements end-to-end:
  (a) Single-pass dual-centroid ``load_dual_centroid_parent_psi_G`` parity <= 1e-13
      vs 2-pass ``load_parent_psi_G`` with exact 50% WFN.h5 read count reduction,
      plus bounded Hartree ``[0, b3)`` occupied-slice retention & reuse (0 extra WFN reads).
  (b) Restart bundle Schema v3 drops duplicate on-disk ``psi_parent_y_mun`` /
      ``psi_parent_y_transverse_mun`` (-50% ψ disk bytes), uses ONE async ``SlabIO``
      open, derives bit-identical ``psi_mun_parent`` on-device on load, retains 100%
      backward-compatible legacy v2 reading (and refuses torn v2), and constructs
      bispinor CC ``QirrOperator`` directly from in-memory pre-unfold capture.
  (c) In-flight checkpoint SHA-256 digest (``sigma_checkpoint.py``) matches serial-h5py
      disk readback bit-for-bit with 0 post-write disk reads, supports > 4 KB pickled
      state, verifies same-mesh resume with 0 serial cube reads, supports cross-mesh
      resume + legacy v1 compatibility, and catches bit-flips & missing cube datasets.
  (d) Single rank-0 metadata open + broadcast in ``restart_bundle.py``
      (``load_restart_state_from_h5`` + ``describe_coulomb_policy_match`` +
      ``_restart_charge_basis`` == 1 open; ``read_downfold_geometry`` == 1 open).
  (e) ``bsemat_export._parent_columns`` single-pass G-slot resolution + ``read_slabs``
      wave batching parity <= 1e-13 (and 1 ``ZetaLoader`` open across ``head_columns``
      -> ``head_split_keys``), plus ``bse_window.write_eigenvectors_stream`` single
      contiguous slab writes with state-0 pre-flight reuse and bit-identical BGW layout.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import runtime  # must precede jax/numpy
from runtime.source_closure import ensure_source_closure

ensure_source_closure()

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def mesh_2x2():
    if jax.device_count() < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


@pytest.fixture(scope="module")
def mesh_4x1():
    if jax.device_count() < 4:
        pytest.skip("requires 4 virtual CPU devices")
    return Mesh(np.array(jax.devices()[:4]).reshape(4, 1), ("x", "y"))


def _put(arr, mesh, spec):
    from common.collectives import device_put_process_local
    return device_put_process_local(
        np.ascontiguousarray(arr), NamedSharding(mesh, spec))


def _gather(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _rel_err(a, b) -> float:
    a_np, b_np = np.asarray(a), np.asarray(b)
    denom = max(float(np.linalg.norm(b_np)), 1e-30)
    return float(np.linalg.norm(a_np - b_np) / denom)


# ---------------------------------------------------------------------------
# (a) Single-pass dual-centroid WFN loader + Hartree [0, b3) retention
# ---------------------------------------------------------------------------

class _SyntheticBispinorWfn:
    """Minimal WfnLoader-shaped mock supporting 2-spinor + bispinor lifts."""

    def __init__(self, *, nk: int, nb: int, ngkmax: int, fft_grid: tuple[int, int, int],
                 mesh: Mesh, seed: int = 903):
        from common.bispinor_init import LARGE_BLOCK_LIFT, RAW_KINETIC_BALANCE_LIFT
        self.path = f"/virtual/w9_synthetic_wfn_{seed}.h5"
        self.nkpts = int(nk)
        self.nbands = int(nb)
        self.ngkmax = int(ngkmax)
        self.nspinor = 2
        self.fft_grid = tuple(int(v) for v in fft_grid)
        self.mesh = mesh
        self.physical_density_band_stop = min(nb, 5)
        self._load_calls = 0

        rng = np.random.default_rng(seed)
        nx, ny, nz = self.fft_grid
        n_rtot = nx * ny * nz

        # Distinct valid G-sphere entries per k (with 1-2 invalid tail slots).
        self._ngk = np.array([ngkmax - (k % 2) for k in range(nk)], dtype=np.int32)
        self._box = np.full((nk, ngkmax), n_rtot, dtype=np.int32)
        self._gvecs = np.zeros((nk, ngkmax, 3), dtype=np.int32)
        for k in range(nk):
            chosen = rng.choice(n_rtot, size=int(self._ngk[k]), replace=False)
            self._box[k, :int(self._ngk[k])] = chosen.astype(np.int32)
            gx = chosen // (ny * nz)
            gy = (chosen // nz) % ny
            gz = chosen % nz
            # Signed Miller indices in [-n/2, n/2)
            gx = np.where(gx >= nx // 2, gx - nx, gx)
            gy = np.where(gy >= ny // 2, gy - ny, gy)
            gz = np.where(gz >= nz // 2, gz - nz, gz)
            self._gvecs[k, :int(self._ngk[k])] = np.stack([gx, gy, gz], axis=-1)

        self._kpts = np.stack(
            [np.arange(nk, dtype=np.float64) / float(max(nk, 1)),
             np.zeros(nk, dtype=np.float64),
             np.zeros(nk, dtype=np.float64)], axis=-1)

        # Random 2-spinor wavefunctions masked to valid G slots.
        raw_2 = (rng.standard_normal((nk, nb, 2, ngkmax))
                 + 1j * rng.standard_normal((nk, nb, 2, ngkmax)))
        valid_mask = (np.arange(ngkmax)[None, :] < self._ngk[:, None])[:, None, None, :]
        self._psi_2 = np.where(valid_mask, raw_2, 0.0).astype(np.complex128)

        # Deterministic kinetic-balance small block [psi_L; (alpha/2) sigma.(k+G) psi_L].
        alpha = 1.0 / 137.035999084
        kg = self._kpts[:, None, :] + self._gvecs.astype(np.float64)  # (nk, ngkmax, 3)
        kx, ky, kz = kg[..., 0], kg[..., 1], kg[..., 2]
        p0, p1 = self._psi_2[:, :, 0, :], self._psi_2[:, :, 1, :]
        s0 = (0.5 * alpha) * (kz[:, None, :] * p0 + (kx - 1j * ky)[:, None, :] * p1)
        s1 = (0.5 * alpha) * ((kx + 1j * ky)[:, None, :] * p0 - kz[:, None, :] * p1)
        self._psi_kb = np.stack([p0, p1, s0, s1], axis=2)
        self._psi_lb = np.concatenate(
            [self._psi_2, np.zeros_like(self._psi_2)], axis=2)
        self._lifts = {
            None: self._psi_2,
            LARGE_BLOCK_LIFT: self._psi_lb,
            RAW_KINETIC_BALANCE_LIFT: self._psi_kb,
        }

    def box_index(self, *, k="ibz"):
        if k == "ibz":
            return self._box.copy()
        if hasattr(k, "rows"):
            return self._box[np.asarray(k.rows, dtype=np.int32)].copy()
        raise ValueError(f"unsupported k={k!r}")

    def kvecs(self, *, k="ibz"):
        if k == "ibz":
            return self._kpts.copy()
        if hasattr(k, "rows"):
            return self._kpts[np.asarray(k.rows, dtype=np.int32)].copy()
        raise ValueError(f"unsupported k={k!r}")

    def release_read_staging(self):
        return None

    def load(self, *, bands, k="ibz", sharding=None, bispinor=False,
             bispinor_lift=None, **_kwargs):
        from common.wfn_layout import band_sphere_spec
        from runtime.padding import padded_axis, spec_divisor

        self._load_calls += 1
        b0, b1 = int(bands[0]), int(bands[1])
        if bispinor:
            src = self._lifts[bispinor_lift]
        else:
            src = self._psi_2
        if k == "ibz":
            sub = src[:, b0:b1, :, :]
        elif hasattr(k, "rows"):
            sub = src[np.asarray(k.rows, dtype=np.int32), b0:b1, :, :]
        else:
            raise ValueError(f"unsupported k={k!r}")
        spec = band_sphere_spec() if sharding is None else sharding
        p_band = int(spec_divisor(self.mesh, spec, axis=1))
        nb_pad = int(padded_axis(b1 - b0, p_band, name="mock load bands").carrier)
        if nb_pad > sub.shape[1]:
            sub = np.pad(sub, ((0, 0), (0, nb_pad - sub.shape[1]), (0, 0), (0, 0)))
        return _put(sub, self.mesh, spec)


@pytest.mark.parametrize("ns_charge", [4, 2])
def test_single_pass_dual_centroid_parity_and_hartree_reuse(mesh_2x2, ns_charge):
    """Single-pass bispinor WFN load matches 2-pass <= 1e-13, halves reads, and caches [0, b3)."""
    from common.bispinor_init import LARGE_BLOCK_LIFT, RAW_KINETIC_BALANCE_LIFT
    from common.psi_G_store import load_parent_psi_G
    from common.wfn_layout import band_sphere_spec
    from gw import hartree
    from gw.gw_init import load_dual_centroid_parent_psi_G
    from wfn_loader import IBZRows

    nk, nb, ngkmax = 3, 7, 11  # non-multiples of P=4
    fft_grid = (4, 4, 4)
    wfn = _SyntheticBispinorWfn(
        nk=nk, nb=nb, ngkmax=ngkmax, fft_grid=fft_grid, mesh=mesh_2x2, seed=903 + ns_charge)

    rng = np.random.default_rng(77 + ns_charge)
    n_rmu_C, n_rmu_T = 7, 10  # both non-multiples of P=4
    cent_C = rng.integers(0, 4, size=(n_rmu_C, 3), dtype=np.int32)
    cent_T = rng.integers(0, 4, size=(n_rmu_T, 3), dtype=np.int32)

    meta_C = SimpleNamespace(
        fft_grid=fft_grid, nspinor=ns_charge, nk_tot=nk,
        n_rmu=n_rmu_C, n_rmu_padded=8, mu_basis=None, b_id_4_user=nb)
    meta_T = SimpleNamespace(
        fft_grid=fft_grid, nspinor=4, nk_tot=nk,
        n_rmu=n_rmu_T, n_rmu_padded=12, mu_basis=None, b_id_4_user=nb)

    band_range = (0, nb)
    store_range = (1, 6)
    band_chunk = 4

    # --- Reference 2-pass loader (charge pass + current pass) ---
    wfn._load_calls = 0
    ref_C = load_parent_psi_G(
        wfn=wfn, mesh_xy=mesh_2x2, meta=meta_C,
        band_range=band_range, band_chunk=band_chunk,
        centroid_indices=cent_C, placement="device",
        store_band_range=store_range,
        bispinor=(ns_charge == 4),
        bispinor_lift=(LARGE_BLOCK_LIFT if ns_charge == 4 else None),
        k_domain="ibz", print_fn=lambda *_a, **_k: None)
    ref_T = load_parent_psi_G(
        wfn=wfn, mesh_xy=mesh_2x2, meta=meta_T,
        band_range=band_range, band_chunk=band_chunk,
        centroid_indices=cent_T, placement="device",
        store_band_range=store_range,
        bispinor=True, bispinor_lift=RAW_KINETIC_BALANCE_LIFT,
        k_domain="ibz", print_fn=lambda *_a, **_k: None)
    two_pass_calls = wfn._load_calls
    assert two_pass_calls == 4  # 2 chunks × 2 passes

    # --- Single-pass dual-centroid loader + Hartree [0, 5) retention ---
    hartree.clear_retained_psi_G()
    wfn._load_calls = 0
    dual = load_dual_centroid_parent_psi_G(
        wfn=wfn, mesh_xy=mesh_2x2,
        meta_charge=meta_C, centroid_indices_charge=cent_C,
        meta_current=meta_T, centroid_indices_current=cent_T,
        band_range=band_range, band_chunk=band_chunk,
        store_band_range=store_range,
        need_charge_store=True, need_current_store=True,
        current_lift=RAW_KINETIC_BALANCE_LIFT,
        k_domain="ibz", hartree_nb=5,
        print_fn=lambda *_a, **_k: None)
    one_pass_calls = wfn._load_calls
    assert one_pass_calls == two_pass_calls // 2 == 2  # EXACT 50% WFN read reduction!

    # Parity on BOTH charge faces, BOTH current faces, charge store, and restored current store.
    assert _rel_err(_gather(dual.faces_charge[0]), _gather(ref_C.faces[0])) <= 1e-13
    assert _rel_err(_gather(dual.faces_charge[1]), _gather(ref_C.faces[1])) <= 1e-13
    assert _rel_err(_gather(dual.faces_current[0]), _gather(ref_T.faces[0])) <= 1e-13
    assert _rel_err(_gather(dual.faces_current[1]), _gather(ref_T.faces[1])) <= 1e-13

    charge_g = _gather(dual.parent_psi_charge.psi_G)
    assert _rel_err(charge_g, _gather(ref_C.psi_G)) <= 1e-13
    if ns_charge == 4:
        assert np.all(charge_g[:, :, 2:, :] == 0.0)

    restored_T = dual.parent_psi_current.restore()
    assert _rel_err(_gather(restored_T.psi_G), _gather(ref_T.psi_G)) <= 1e-13

    # --- Hartree retained [0, 5) occupied slice reuse (0 extra WFN reads!) ---
    calls_before = wfn._load_calls
    reused_full = hartree._consume_retained_psi_G(
        wfn=wfn, k_spec="ibz", nb_load=5, bispinor=True,
        bispinor_lift=RAW_KINETIC_BALANCE_LIFT, mesh=mesh_2x2)
    assert reused_full is not None
    assert wfn._load_calls == calls_before  # 0 extra WFN reads
    expected_h = _gather(wfn.load(
        bands=(0, 5), k="ibz", sharding=band_sphere_spec(),
        bispinor=True, bispinor_lift=RAW_KINETIC_BALANCE_LIFT))
    assert _rel_err(_gather(reused_full), expected_h) <= 1e-14
    assert reused_full.sharding == NamedSharding(mesh_2x2, band_sphere_spec())

    # Also test IBZRows subset + trimmed nb_load < nb_cached (padding tail zeroed).
    hartree.retain_occupied_psi_G(
        wfn=wfn, k_domain="ibz", nb_logical=5, bispinor=True,
        bispinor_lift=RAW_KINETIC_BALANCE_LIFT, mesh=mesh_2x2, psi_G=reused_full)
    sub_kspec = IBZRows((2, 0))
    calls_before = wfn._load_calls
    reused_sub = hartree._consume_retained_psi_G(
        wfn=wfn, k_spec=sub_kspec, nb_load=3, bispinor=True,
        bispinor_lift=RAW_KINETIC_BALANCE_LIFT, mesh=mesh_2x2)
    assert reused_sub is not None
    assert wfn._load_calls == calls_before  # 0 extra WFN reads
    expected_sub = _gather(wfn.load(
        bands=(0, 3), k=sub_kspec, sharding=band_sphere_spec(),
        bispinor=True, bispinor_lift=RAW_KINETIC_BALANCE_LIFT))
    got_sub = _gather(reused_sub)
    assert _rel_err(got_sub, expected_sub) <= 1e-14
    assert np.all(got_sub[:, 3:, :, :] == 0.0)
    # Also test faces-only reuse mode (need_charge_store=False, need_current_store=False):
    # still 1 WFN pass (2 chunks), no stores allocated, exact face parity!
    wfn._load_calls = 0
    dual_faces_only = load_dual_centroid_parent_psi_G(
        wfn=wfn, mesh_xy=mesh_2x2,
        meta_charge=meta_C, centroid_indices_charge=cent_C,
        meta_current=meta_T, centroid_indices_current=cent_T,
        band_range=band_range, band_chunk=band_chunk,
        store_band_range=store_range,
        need_charge_store=False, need_current_store=False,
        current_lift=RAW_KINETIC_BALANCE_LIFT,
        k_domain="ibz", hartree_nb=None,
        print_fn=lambda *_a, **_k: None)
    assert wfn._load_calls == 2
    assert dual_faces_only.parent_psi_charge is None
    assert dual_faces_only.parent_psi_current is None
    assert _rel_err(_gather(dual_faces_only.faces_charge[0]), _gather(ref_C.faces[0])) <= 1e-13
    assert _rel_err(_gather(dual_faces_only.faces_current[0]), _gather(ref_T.faces[0])) <= 1e-13
    hartree.clear_retained_psi_G()


# ---------------------------------------------------------------------------
# (b) & (d) Restart Bundle Schema v3, Legacy v2 Compat, Single Metadata Open,
#           and In-Memory Bispinor CC Tile
# ---------------------------------------------------------------------------

def _make_restart_payload(mesh: Mesh, *, seed: int = 2026):
    rng = np.random.default_rng(seed)
    n_q, n_p = 4, 2
    n_mu_log, n_mu_pad = 6, 8
    n_mu_T_log, n_mu_T_pad = 9, 12
    nb_log, nb_pad = 5, 6
    ns_C, ns_T = 2, 4

    def _c(shape):
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)

    V_np = np.zeros((n_q, n_mu_pad, n_mu_pad), dtype=np.complex128)
    v_core = _c((n_q, n_mu_log, n_mu_log))
    v_core = 0.5 * (v_core + np.conj(np.swapaxes(v_core, -1, -2))) + 5.0 * np.eye(n_mu_log)[None]
    V_np[:, :n_mu_log, :n_mu_log] = v_core

    G0_np = np.zeros((n_mu_pad,), dtype=np.complex128)
    G0_np[:n_mu_log] = _c((n_mu_log,))

    enk_np = np.zeros((n_p, nb_pad), dtype=np.float64)
    enk_np[:, :nb_log] = np.linspace(-1.0, 2.0, nb_log)[None, :] + 0.05 * np.arange(n_p)[:, None]

    psi_C_np = np.zeros((n_p, nb_pad, ns_C, n_mu_pad), dtype=np.complex128)
    psi_C_np[:, :nb_log, :, :n_mu_log] = _c((n_p, nb_log, ns_C, n_mu_log))

    psi_T_np = np.zeros((n_p, nb_pad, ns_T, n_mu_T_pad), dtype=np.complex128)
    psi_T_np[:, :nb_log, :, :n_mu_T_log] = _c((n_p, nb_log, ns_T, n_mu_T_log))

    band_slices = SimpleNamespace(
        b0=0, b1=1, b2=3, b3=4, b4=nb_pad, b4_logical=nb_log,
        b4_chi=nb_log, b4_sigma=nb_log, b4_green=nb_log,
    )
    policy = {"truncation_2d": False, "head_mode": "analytic", "vcoul_cutoff_ry": 12.0}
    from file_io.wfn_basis import centroid_table_md5
    cent_charge_tbl = np.arange(n_mu_log * 3, dtype=np.int32).reshape(n_mu_log, 3)
    cent_curr_tbl = np.arange(n_mu_T_log * 3, dtype=np.int32).reshape(n_mu_T_log, 3)
    file_attrs = {
        "centroids_charge_md5": centroid_table_md5(cent_charge_tbl),
        "centroids_transverse_md5": centroid_table_md5(cent_curr_tbl),
        "charge_representation": "pauli_2spinor",
    }

    V_dev = _put(V_np, mesh, P(None, "x", "y"))
    G0_dev = _put(G0_np, mesh, P("y"))
    psi_C_nmu = _put(psi_C_np, mesh, P(None, "x", None, "y"))
    psi_C_mun = _put(psi_C_np.transpose(0, 2, 3, 1), mesh, P(None, None, "x", "y"))
    psi_T_nmu = _put(psi_T_np, mesh, P(None, "x", None, "y"))
    psi_T_mun = _put(psi_T_np.transpose(0, 2, 3, 1), mesh, P(None, None, "x", "y"))
    return SimpleNamespace(
        n_q=n_q, n_p=n_p,
        n_mu_log=n_mu_log, n_mu_pad=n_mu_pad,
        n_mu_T_log=n_mu_T_log, n_mu_T_pad=n_mu_T_pad,
        nb_log=nb_log, nb_pad=nb_pad,
        V_np=V_np, G0_np=G0_np, enk_np=enk_np,
        psi_C_np=psi_C_np, psi_T_np=psi_T_np,
        V_dev=V_dev, G0_dev=G0_dev,
        psi_C_nmu=psi_C_nmu, psi_C_mun=psi_C_mun,
        psi_T_nmu=psi_T_nmu, psi_T_mun=psi_T_mun,
        parent_k_rows=np.arange(n_p, dtype=np.int64),
        kgrid=(2, 2, 1),
        band_slices=band_slices,
        policy=policy,
        file_attrs=file_attrs,
        cent_charge_tbl=cent_charge_tbl,
    )


def test_restart_bundle_v3_no_duplicate_mun_v2_compat_and_single_open(mesh_2x2, tmp_path):
    """Schema v3 drops *_mun (-50% ψ bytes), derives bit-identical *_mun, reads v2, uses 1 open."""
    import file_io.restart_bundle as rb
    from file_io.slab_io import SlabIO
    from file_io.tagged_arrays import write_restart_state_to_h5

    d = _make_restart_payload(mesh_2x2)
    v3_path = tmp_path / "restart_v3.h5"
    v2_path = tmp_path / "restart_v2.h5"

    # --- 1. Write Schema v3 via single-open async session ---
    slab_opens = []
    orig_slab_init = SlabIO.__init__

    def spy_slab_init(self, path, *args, **kwargs):
        slab_opens.append((str(path), kwargs.get("mode", args[0] if args else None)))
        return orig_slab_init(self, path, *args, **kwargs)

    with patch.object(SlabIO, "__init__", spy_slab_init):
        session = rb.open_restart_bundle_v3_session(
            str(v3_path),
            n_rmu_logical=d.n_mu_log,
            V_qmunu=d.V_dev,
            G0_mu_nu=d.G0_dev,
            enk_full=d.enk_np,
            psi_parent_y=d.psi_C_nmu,
            psi_parent_y_transverse=d.psi_T_nmu,
            n_rmu_transverse_logical=d.n_mu_T_log,
            parent_k_rows=d.parent_k_rows,
            psi_layout="face",
            init_W0=True,
            mesh=mesh_2x2,
            kgrid=d.kgrid,
            band_slices=d.band_slices,
            coulomb_policy=d.policy,
            file_attrs=d.file_attrs,
        )
        # Simulate overlapped compute while SlabIO session is open, then close cleanly.
        _ = float(jnp.sum(jnp.abs(d.V_dev)))
        session.close()

    assert slab_opens == [(str(v3_path), "w")]  # ONE SlabIO open!

    # --- 2. Write equivalent legacy Schema v2 bundle for comparison ---
    write_restart_state_to_h5(
        str(v2_path),
        n_rmu_logical=d.n_mu_log,
        V_qmunu=d.V_dev,
        G0_mu_nu=d.G0_dev,
        enk_full=d.enk_np,
        psi_parent_y=d.psi_C_nmu,
        psi_parent_y_mun=d.psi_C_mun,
        psi_parent_y_transverse=d.psi_T_nmu,
        psi_parent_y_transverse_mun=d.psi_T_mun,
        n_rmu_transverse_logical=d.n_mu_T_log,
        parent_k_rows=d.parent_k_rows,
        psi_layout="face",
        init_W0=True,
        mesh=mesh_2x2,
        kgrid=d.kgrid,
        band_slices=d.band_slices,
        coulomb_policy=d.policy,
    )

    # --- 3. Verify on-disk v3 schema, absent *_mun, root attrs, and smaller size ---
    with h5py.File(v3_path, "r") as f3:
        assert int(f3["restart_format_version"][()]) == rb.RESTART_FORMAT_VERSION == 3
        assert "psi_parent_y" in f3
        assert "psi_parent_y_transverse" in f3
        assert "psi_parent_y_mun" not in f3
        assert "psi_parent_y_transverse_mun" not in f3
        assert bool(f3["V_qmunu"].attrs["V_ready"]) is True
        assert bool(f3["W0_qmunu"].attrs["W0_ready"]) is False
        assert f3.attrs["centroids_charge_md5"] == d.file_attrs["centroids_charge_md5"]
        assert f3.attrs["centroids_transverse_md5"] == d.file_attrs["centroids_transverse_md5"]
        assert f3.attrs["charge_representation"] == d.file_attrs["charge_representation"]
        v3_psi_bytes = (
            f3["psi_parent_y"].size * f3["psi_parent_y"].dtype.itemsize
            + f3["psi_parent_y_transverse"].size * f3["psi_parent_y_transverse"].dtype.itemsize
        )

    with h5py.File(v2_path, "r") as f2:
        assert int(f2["restart_format_version"][()]) == rb.RESTART_FORMAT_VERSION_LEGACY == 2
        assert "psi_parent_y_mun" in f2
        assert "psi_parent_y_transverse_mun" in f2
        v2_psi_bytes = sum(
            f2[k].size * f2[k].dtype.itemsize
            for k in ("psi_parent_y", "psi_parent_y_mun",
                      "psi_parent_y_transverse", "psi_parent_y_transverse_mun")
        )
    assert v3_psi_bytes * 2 == v2_psi_bytes  # EXACT 50% ψ storage reduction
    assert v3_path.stat().st_size < v2_path.stat().st_size

    # --- 4. Load v3 with open_h5_settled & rank0_read_payload spy -> 1 single open! ---
    serial_opens = []
    bcast_calls = []
    orig_open = rb.open_h5_settled
    orig_bcast = rb.rank0_read_payload

    def spy_open(path, mode="r", *args, **kwargs):
        if str(path) == str(v3_path):
            serial_opens.append(mode)
        return orig_open(path, mode, *args, **kwargs)

    def spy_bcast(path, *args, **kwargs):
        if str(path) == str(v3_path):
            bcast_calls.append(kwargs.get("stage"))
        return orig_bcast(path, *args, **kwargs)

    cfg_stub = SimpleNamespace(
        bispinor=True, bispinor_gw=True,
        truncation_2d=False,
        head=SimpleNamespace(mode="analytic"),
        coulomb=SimpleNamespace(vcoul_cutoff_ry=12.0),
    )
    meta_stub = SimpleNamespace(
        sys_dim=3, n_rmu=d.n_mu_log, n_rmu_padded=d.n_mu_pad,
        nspinor=2, fft_grid=(4, 4, 4))

    with patch.object(rb, "open_h5_settled", spy_open), \
         patch.object(rb, "rank0_read_payload", spy_bcast), \
         patch.object(rb, "coulomb_policy_from_config", return_value=d.policy):
        rs3 = rb.load_restart_state_from_h5(
            str(v3_path), mesh_2x2, band_slices=d.band_slices,
            n_rmu_logical=d.n_mu_log)
        desc = rb.describe_coulomb_policy_match(
            str(v3_path), cfg_stub, meta_stub, stamped=rs3.coulomb_policy)
        from gw.gw_init import _restart_charge_basis
        stamped, _ = _restart_charge_basis(
            None, (0, d.nb_log), False, None,
            d.cent_charge_tbl, None, meta_stub,
            lambda *_a, **_k: None, str(v3_path), None, rs=rs3)

    assert serial_opens == ["r"]  # ONE single rank-0 serial open across load + policy + charge basis!
    assert len(bcast_calls) == 1  # ONE cross-rank metadata broadcast!
    assert stamped["charge_representation"] == d.file_attrs["charge_representation"]
    assert stamped["centroids_charge_md5"] == d.file_attrs["centroids_charge_md5"]
    assert stamped["centroids_transverse_md5"] == d.file_attrs["centroids_transverse_md5"]
    assert "MATCH" in desc or "match" in desc.lower()
    assert rs3.format_version == 3
    assert rs3.centroid_hashes == {
        "charge": d.file_attrs["centroids_charge_md5"],
        "current": d.file_attrs["centroids_transverse_md5"],
    }
    assert rs3.charge_representation == d.file_attrs["charge_representation"]

    # Derived psi_mun_parent and psi_mun_parent_transverse must be bit-identical!
    assert rs3.psi_mun_parent.sharding == NamedSharding(mesh_2x2, P(None, None, "x", "y"))
    assert rs3.psi_mun_parent_transverse.sharding == NamedSharding(mesh_2x2, P(None, None, "x", "y"))
    assert np.array_equal(_gather(rs3.psi_nmu_parent), d.psi_C_np)
    assert np.array_equal(_gather(rs3.psi_mun_parent), d.psi_C_np.transpose(0, 2, 3, 1))
    assert np.array_equal(_gather(rs3.psi_nmu_parent_transverse), d.psi_T_np)
    assert np.array_equal(_gather(rs3.psi_mun_parent_transverse), d.psi_T_np.transpose(0, 2, 3, 1))
    assert np.array_equal(_gather(rs3.V_qmunu), d.V_np)

    # read_metadata & read_downfold_geometry on v3 (single serial open!)
    md3 = rb.read_metadata(str(v3_path))
    assert md3["format_version"] == 3
    assert md3["logical_band_count"] == d.nb_log
    assert md3["centroid_count"] == d.n_mu_log

    # Mark W0_ready=True on a copy and check read_downfold_geometry uses ONE open.
    v3_df = tmp_path / "restart_v3_downfold.h5"
    v3_df.write_bytes(v3_path.read_bytes())
    with h5py.File(v3_df, "a") as fdf:
        fdf["W0_qmunu"].attrs["W0_ready"] = True
    df_opens = []

    def spy_df_open(path, mode="r", *args, **kwargs):
        if str(path) == str(v3_df):
            df_opens.append(mode)
        return orig_open(path, mode, *args, **kwargs)

    with patch.object(rb, "open_h5_settled", spy_df_open):
        geom = rb.read_downfold_geometry(str(v3_df))
    assert df_opens == ["r"]  # ONE open (down from 3)!
    assert geom["n_rmu_logical"] == d.n_mu_log
    assert geom["kgrid"] == d.kgrid

    # --- 5. Legacy Schema v2 still loads bit-identically, and torn v2 still refuses ---
    rs2 = rb.load_restart_state_from_h5(
        str(v2_path), mesh_2x2, band_slices=d.band_slices,
        n_rmu_logical=d.n_mu_log)
    assert rs2.format_version == 2
    assert np.array_equal(_gather(rs2.psi_nmu_parent), _gather(rs3.psi_nmu_parent))
    assert np.array_equal(_gather(rs2.psi_mun_parent), _gather(rs3.psi_mun_parent))
    assert np.array_equal(_gather(rs2.psi_nmu_parent_transverse), _gather(rs3.psi_nmu_parent_transverse))
    assert np.array_equal(_gather(rs2.psi_mun_parent_transverse), _gather(rs3.psi_mun_parent_transverse))

    torn_v2 = tmp_path / "restart_v2_torn.h5"
    torn_v2.write_bytes(v2_path.read_bytes())
    with h5py.File(torn_v2, "a") as ft:
        del ft["psi_parent_y_mun"]
    with pytest.raises(ValueError):
        rb.load_restart_state_from_h5(
            str(torn_v2), mesh_2x2, band_slices=d.band_slices,
            n_rmu_logical=d.n_mu_log)


def test_bispinor_cc_tile_from_in_memory_capture_zero_opens(mesh_2x2):
    """In-memory bispinor CC capture produces QirrOperator directly with 0 disk opens."""
    from gw.gw_init import _cc_tile_from_in_memory_capture
    from gw.restart_q_storage import PreUnfoldCapture
    from symmetry_maps import QirrOperator

    n_qi, n_qf = 2, 4
    n_mu_log, n_mu_pad = 6, 8
    rng = np.random.default_rng(109)
    X_np = np.zeros((n_qi, n_mu_pad, n_mu_pad), dtype=np.complex128)
    X_np[:, :n_mu_log, :n_mu_log] = (
        rng.standard_normal((n_qi, n_mu_log, n_mu_log))
        + 1j * rng.standard_normal((n_qi, n_mu_log, n_mu_log))
    )
    X_dev = _put(X_np, mesh_2x2, P(None, "x", "y"))

    # Minimal valid q-tables: each parent has exactly one identity representative (sym=0)
    # and one non-identity star partner (sym=1).
    cap = PreUnfoldCapture(
        name="V_qmunu",
        X_ibz=X_dev,
        n_rmu_logical=n_mu_log,
        q_irr_frac=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64),
        irr_idx_q=np.array([0, 1, 0, 1], dtype=np.int32),
        sym_idx_q=np.array([0, 0, 1, 1], dtype=np.int32),
        sym_perm=np.broadcast_to(np.arange(n_mu_log, dtype=np.int32), (2, n_mu_log)).copy(),
        L_table=np.zeros((2, n_mu_log, 3), dtype=np.int32),
        n_sym_spatial=2,
    )
    with patch("h5py.File", side_effect=AssertionError("must not open HDF5")):
        op = _cc_tile_from_in_memory_capture(cap, n_rmu_C=n_mu_log, mesh_xy=mesh_2x2)
        assert isinstance(op, QirrOperator)
        assert np.array_equal(_gather(op.values), X_np)
        assert op.sym_perm.shape == (2, n_mu_pad)
        assert np.array_equal(op.irr_idx, cap.irr_idx_q)
        # Shape mismatch cleanly returns None (triggers disk fallback).
        assert _cc_tile_from_in_memory_capture(cap, n_rmu_C=n_mu_log + 4, mesh_xy=mesh_2x2) is None
        assert _cc_tile_from_in_memory_capture(None, n_rmu_C=n_mu_log, mesh_xy=mesh_2x2) is None


# ---------------------------------------------------------------------------
# (c) In-flight checkpoint SHA-256 digest (sigma_checkpoint.py)
# ---------------------------------------------------------------------------

def test_sigma_checkpoint_in_flight_sha256_zero_readback_and_integrity(
    mesh_2x2, mesh_4x1, tmp_path
):
    """In-flight SHA-256 matches serial-h5py readback bit-for-bit with 0 disk readbacks."""
    import file_io.sigma_checkpoint as sc

    rng = np.random.default_rng(314)
    # Cover all sharding regimes: fully sharded, partially replicated, fully replicated.
    c_sharded = _put(
        (rng.standard_normal((3, 6, 8)) + 1j * rng.standard_normal((3, 6, 8))).astype(np.complex128),
        mesh_2x2, P(None, "x", "y"))
    c_partial = _put(
        rng.standard_normal((2, 4, 5)).astype(np.float64),
        mesh_2x2, P(None, "x", None))
    c_repl = _put(
        (rng.standard_normal((2, 3)) + 1j * rng.standard_normal((2, 3))).astype(np.complex128),
        mesh_2x2, P())

    cubes = {"sig_c": c_sharded, "sig_x": c_partial, "meta_cube": c_repl}
    identity = {"run": "w9_io_macro", "iter": 1}
    # State payload > 6 KB to verify we do NOT hit rank0_transaction's 4096-byte cap!
    large_state = {
        "step": 7,
        "blob": [float(i) * 0.125 for i in range(1200)],
        "tag": "x" * 2048,
    }
    assert len(pickle.dumps(large_state, protocol=pickle.HIGHEST_PROTOCOL)) > 6000
    ckpt_path = tmp_path / "sigma_ckpt.h5"

    # --- 1. Write checkpoint: verify ZERO cube dataset reads from disk ---
    cube_disk_reads = []
    orig_getitem = h5py.Dataset.__getitem__

    def spy_getitem(ds, key):
        name = ds.name.rsplit("/", 1)[-1]
        if name in cubes:
            cube_disk_reads.append((name, key))
        return orig_getitem(ds, key)

    with patch.object(h5py.Dataset, "__getitem__", spy_getitem):
        nbytes, _elapsed = sc.write_sigma_checkpoint(
            ckpt_path, identity=identity, cubes=cubes, mesh=mesh_2x2,
            host={"done": 2}, schema="w9_test_v1", state=large_state)

    assert nbytes > 0
    assert cube_disk_reads == []  # ZERO post-write disk readback!

    # --- 2. Verify in-flight digest matches serial-h5py disk readback bit-for-bit ---
    with h5py.File(ckpt_path, "r") as f:
        record = json.loads(bytes(f["record"][()]))
    assert record["cubes_digest_mode"] == sc.DIGEST_MODE_TILE
    assert set(record["cubes_digest_tiles"]) == set(cubes)
    disk_digest = sc._cubes_digest(
        ckpt_path, record["cubes"], stage="test.verify",
        digest_tiles=record["cubes_digest_tiles"])
    assert record["cubes_digest"] == disk_digest

    # --- 3. Same-mesh resume: 1 serial metadata open + 0 serial cube reads ---
    meta_opens = []
    orig_settled = sc.open_h5_settled

    def spy_settled(path, mode="r", *args, **kwargs):
        if Path(path) == ckpt_path:
            meta_opens.append(mode)
        return orig_settled(path, mode, *args, **kwargs)

    # Note: on emulated CPU, SlabIO uses _SerialBackend (which reads via h5py).
    # Verify _cubes_digest (the duplicate serial-h5py verifier) is NOT called!
    with patch.object(sc, "open_h5_settled", spy_settled), \
         patch.object(sc, "_cubes_digest",
                      side_effect=AssertionError("same-mesh resume must not re-read cubes via _cubes_digest")):
        got_cubes, got_host, got_state, got_commit = sc.read_sigma_checkpoint(
            ckpt_path, identity=identity, mesh=mesh_2x2,
            schema="w9_test_v1", discard=False, cubes=True,
            print_fn=lambda *_a, **_k: None)

    assert meta_opens == ["r"]  # ONE serial metadata open (down from 2)!
    assert got_host == {"done": 2}
    assert got_state == large_state
    assert len(got_commit) == 64
    for name, orig in cubes.items():
        assert np.array_equal(_gather(got_cubes[name]), _gather(orig))

    # --- 4. Cross-mesh resume (4x1 mesh reading 2x2-written checkpoint) ---
    # Note: 4x1 has different shard bounds on axis 1 (x=4) and axis 2 (y=1) than 2x2,
    # so SlabIO pads axis 1 from 6 -> 8 on load while _cubes_digest verifies writer tiles!
    got_4x1, host_4x1, state_4x1, _ = sc.read_sigma_checkpoint(
        ckpt_path, identity=identity, mesh=mesh_4x1,
        schema="w9_test_v1", discard=False, cubes=True,
        print_fn=lambda *_a, **_k: None)
    assert host_4x1 == {"done": 2}
    assert state_4x1 == large_state
    for name, orig in cubes.items():
        orig_np = _gather(orig)
        got_np = _gather(got_4x1[name])
        sl = tuple(slice(0, s) for s in orig_np.shape)
        assert np.array_equal(got_np[sl], orig_np)

    # --- 5. Bit-flip tamper detection + missing cube discard crash recovery ---
    tampered = tmp_path / "sigma_ckpt_tampered.h5"
    tampered.write_bytes(ckpt_path.read_bytes())
    with h5py.File(tampered, "a") as ft:
        arr = ft["sig_c"][()]
        arr[0, 0, 0] += 1e-12
        ft["sig_c"][...] = arr
    res = sc.read_sigma_checkpoint(
        tampered, identity=identity, mesh=mesh_2x2,
        schema="w9_test_v1", discard=False, cubes=True,
        print_fn=lambda *_a, **_k: None)
    assert res[0] is None and "digest" in res[1]
    assert tampered.exists()

    missing_ds = tmp_path / "sigma_ckpt_missing.h5"
    missing_ds.write_bytes(ckpt_path.read_bytes())
    with h5py.File(missing_ds, "a") as fm:
        del fm["sig_x"]
    res_miss = sc.read_sigma_checkpoint(
        missing_ds, identity=identity, mesh=mesh_2x2,
        schema="w9_test_v1", discard=True, cubes=True,
        print_fn=lambda *_a, **_k: None)
    assert res_miss[0] is None and "digest" in res_miss[1]
    assert not missing_ds.exists()

    # --- 6. Legacy v1 checkpoint (no cubes_digest_mode/tiles) still authenticates ---
    legacy_path = tmp_path / "sigma_ckpt_legacy_v1.h5"
    legacy_path.write_bytes(ckpt_path.read_bytes())
    legacy_digest = sc._cubes_digest(
        legacy_path, record["cubes"], stage="test.legacy", digest_tiles=None)
    legacy_rec = {
        k: v for k, v in record.items()
        if k not in ("cubes_digest_mode", "cubes_digest_tiles")
    }
    legacy_rec["cubes_digest"] = legacy_digest
    legacy_text = sc._json(legacy_rec)
    with h5py.File(legacy_path, "a") as fl:
        del fl["record"]
        fl.create_dataset("record", data=np.bytes_(legacy_text))
        fl.attrs["commit"] = hashlib.sha256(legacy_text.encode()).hexdigest()
    leg_cubes, leg_host, leg_state, _ = sc.read_sigma_checkpoint(
        legacy_path, identity=identity, mesh=mesh_2x2,
        schema="w9_test_v1", discard=False, cubes=True,
        print_fn=lambda *_a, **_k: None)
    assert leg_host == {"done": 2}
    assert leg_state == large_state
    for name, orig in cubes.items():
        assert np.array_equal(_gather(leg_cubes[name]), _gather(orig))


# ---------------------------------------------------------------------------
# (e) bsemat_export._parent_columns & bse_window contiguous slab writes
# ---------------------------------------------------------------------------

def _write_gflat_zeta(path: Path, *, n_qi: int, n_rmu: int, ngk_per_q: list[int],
                      celvol: float, seed: int = 515):
    from file_io.commit_state import set_commit_state
    from file_io.isdf_header import IsdfHeader, write_isdf_header

    rng = np.random.default_rng(seed)
    ng_max = max(ngk_per_q)
    vals = np.zeros((n_qi, n_rmu, ng_max), dtype=np.complex128)
    gvec = np.full((n_qi, 3, ng_max), -99, dtype=np.int32)
    g_tables = []
    for p, ng in enumerate(ngk_per_q):
        # Distinct integer G vectors per q
        triples = [(i % 5 - 2, (i // 5) % 5 - 2, i // 25) for i in range(ng)]
        g_tables.append(triples)
        gvec[p, :, :ng] = np.array(triples, dtype=np.int32).T
        vals[p, :, :ng] = (
            rng.standard_normal((n_rmu, ng)) + 1j * rng.standard_normal((n_rmu, ng))
        )

    fields = {
        "versionnumber": 1, "flavor": 2,
        "kpoints/nspin": 1, "kpoints/nspinor": 1, "kpoints/nrk": n_qi,
        "kpoints/mnband": 2, "kpoints/ngkmax": ng_max, "kpoints/ecutwfc": 20.0,
        "kpoints/kgrid": [n_qi, 1, 1], "kpoints/shift": np.zeros(3),
        "kpoints/ngk": np.asarray(ngk_per_q, dtype=np.int32),
        "kpoints/ifmin": np.ones((1, n_qi), int),
        "kpoints/ifmax": np.ones((1, n_qi), int),
        "kpoints/w": np.ones(n_qi) / n_qi,
        "kpoints/rk": np.column_stack((np.arange(n_qi) / n_qi, np.zeros((n_qi, 2)))),
        "kpoints/el": np.zeros((1, n_qi, 2)), "kpoints/occ": np.zeros((1, n_qi, 2)),
        "gspace/ng": ng_max, "gspace/ecutrho": 80.0, "gspace/FFTgrid": [8, 8, 8],
        "symmetry/ntran": 1, "symmetry/cell_symmetry": 0,
        "symmetry/mtrx": np.eye(3, dtype=int)[None], "symmetry/tnp": np.zeros((1, 3)),
        "crystal/celvol": float(celvol), "crystal/recvol": 1.0, "crystal/alat": 1.0,
        "crystal/blat": 1.0, "crystal/nat": 1, "crystal/avec": np.eye(3),
        "crystal/bvec": np.eye(3), "crystal/adot": np.eye(3),
        "crystal/bdot": np.eye(3), "crystal/atyp": [1], "crystal/apos": np.zeros((1, 3)),
    }
    with h5py.File(path, "w") as f:
        for name, value in fields.items():
            f.create_dataset("mf_header/" + name, data=value)
        f.create_dataset("zeta_q_G", data=vals)
    rmu = np.array(np.unravel_index(np.arange(n_rmu), (8, 8, 8))).T
    write_isdf_header(
        path,
        IsdfHeader(
            density="scalar", vertex_mu_L=0,
            r_mu_fft_idx=rmu, r_mu_crystal=rmu / 8.0, zeta_layout="G_flat",
            gvec_components=gvec, ngk_per_q=np.asarray(ngk_per_q, dtype=np.int32),
            zeta_cutoff_ry=20.0,
        ),
    )
    with h5py.File(path, "a") as f:
        set_commit_state(f, True)
    return vals, g_tables


def test_bsemat_parent_columns_batched_waves_and_parity(mesh_2x2, tmp_path):
    """_parent_columns batches ascending-p waves via read_slabs with <= 1e-13 parity."""
    from bse.bsemat_export import _parent_columns
    from file_io.slab_io import SlabIO

    n_qi, n_rmu, n_rmu_pad = 4, 7, 8
    ngk_per_q = [12, 6, 5, 7]
    celvol = 123.45
    zeta_path = tmp_path / "zeta_q.h5"
    vals, g_tables = _write_gflat_zeta(
        zeta_path, n_qi=n_qi, n_rmu=n_rmu, ngk_per_q=ngk_per_q, celvol=celvol)

    # Exercise BOTH branches: p=0 requests 10 G-slots (>8 LUT branch),
    # p=1 requests 2 G-slots (zone-boundary tie), p=2 & p=3 request 1 G-slot each (<=8 branch),
    # plus deliberate duplicates in `need` to verify dedup.
    need = (
        [(0, g_tables[0][i]) for i in range(10)]
        + [(1, g_tables[1][0]), (1, g_tables[1][3]), (1, g_tables[1][0])]
        + [(2, g_tables[2][4])]
        + [(3, g_tables[3][2])]
    )

    union_calls = []
    orig_read_slabs = SlabIO.read_slabs

    def spy_read_slabs(self, name, *args, **kwargs):
        union_calls.append((name, len(kwargs["offsets"])))
        return orig_read_slabs(self, name, *args, **kwargs)

    with patch.object(SlabIO, "read_slabs", spy_read_slabs):
        cols, omega = _parent_columns(
            need, zeta_path=str(zeta_path), n_qi=n_qi,
            n_rmu=n_rmu, n_rmu_pad=n_rmu_pad, mesh_xy=mesh_2x2)

    assert omega == pytest.approx(celvol, rel=1e-15)
    # Wave 0 batches p={0,1,2,3} (4 windows) and wave 1 batches p={0,1} (2 windows)!
    assert ("zeta_q_G", 4) in union_calls
    assert ("zeta_q_G", 2) in union_calls
    assert len(cols) == len(set(need))

    sqrt_omega = math.sqrt(celvol)
    for (p, g) in set(need):
        ig = g_tables[p].index(g)
        expected = np.zeros((n_rmu_pad,), dtype=np.complex128)
        expected[:n_rmu] = vals[p, :n_rmu, ig] / sqrt_omega
        got = _gather(cols[(p, g)])
        assert _rel_err(got, expected) <= 1e-13
        assert np.all(got[n_rmu:] == 0.0)


def test_bse_window_eigenvectors_contiguous_writes_and_preflight_reuse(mesh_2x2, tmp_path):
    """write_eigenvectors_stream writes ONE contiguous slab per state and reuses pre-flight state 0."""
    import bse.bse_window as bw

    nk, nc, nv, n_write = 2, 2, 3, 3
    wfn_path = tmp_path / "WFN.h5"
    with h5py.File(wfn_path, "w") as f:
        f["mf_header/versionnumber"] = np.int32(1)
        f["mf_header/crystal/celvol"] = 200.0
        kp = f.create_group("mf_header/kpoints")
        kp["nrk"] = np.int32(nk)
        kp["rk"] = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
        kp["el"] = np.zeros((1, nk, 8))
        kp["kgrid"] = np.array([nk, 1, 1], np.int32)

    rng = np.random.default_rng(808)
    evals_ry = np.array([0.11, 0.17, 0.23])

    for use_tda in (True, False):
        n_comp = 1 if use_tda else 2
        # Add mesh-pad rows on nc & nv (padded to 4 each)
        raw = np.zeros((n_write, n_comp, 4, 4, nk), dtype=np.complex128)
        raw[:, :, :nc, :nv, :] = (
            rng.standard_normal((n_write, n_comp, nc, nv, nk))
            + 1j * rng.standard_normal((n_write, n_comp, nc, nv, nk))
        )
        evecs_sharded = _put(raw, mesh_2x2, P(None, None, "x", "y", None))

        write_keys = []
        gather_calls = [0]
        orig_setitem = h5py.Dataset.__setitem__
        orig_gather = bw.gather_to_host

        def spy_setitem(ds, key, val):
            if "eigenvectors" in ds.name:
                write_keys.append((ds.name.rsplit("/", 1)[-1], key, tuple(np.asarray(val).shape)))
            return orig_setitem(ds, key, val)

        def spy_gather(arr):
            gather_calls[0] += 1
            return orig_gather(arr)

        out_path = str(tmp_path / f"evecs_{'tda' if use_tda else 'full'}.h5")
        with patch.object(h5py.Dataset, "__setitem__", spy_setitem), \
             patch.object(bw, "gather_to_host", spy_gather):
            bw.write_eigenvectors_stream(
                out_path, evals_ry, evecs_sharded, nv, nc, nk, 1, 1, n_write,
                use_tda=use_tda, spin_kernel=1, wfn_path=str(wfn_path), wfn_grid=True)

        # 1 gather for eigenvalues + n_write gathers for states (state 0 reused from pre-flight, NOT n_write + 1)!
        assert gather_calls[0] == 1 + n_write
        # Every eigenvector write is a single contiguous (0, i) slab with shape (nk, nc, nv, 1, 2)!
        expected_writes = n_write * (1 if use_tda else 4)
        assert len(write_keys) == expected_writes
        for ds_name, key, shape in write_keys:
            assert isinstance(key, tuple) and len(key) == 2 and key[0] == 0
            assert shape == (nk, nc, nv, 1, 2), f"strided/unexpected write on {ds_name}: {key} {shape}"

        # Verify exact bit-for-bit BGW layout parity.
        with h5py.File(out_path, "r") as f:
            X_h5 = f["exciton_data/eigenvectors"][()]
            X_c = X_h5[..., 0] + 1j * X_h5[..., 1]
            want_X = np.transpose(raw[:, 0, :nc, :nv, :], (0, 3, 1, 2))[:, :, :, ::-1]
            assert np.array_equal(X_c[0, :, :, :, :, 0], want_X)
            if not use_tda:
                XL_h5 = f["exciton_data/eigenvectors_left"][()]
                Y_h5 = f["exciton_data/eigenvectors_deexcitation"][()]
                YL_h5 = f["exciton_data/eigenvectors_deexcitation_left"][()]
                want_Y = np.transpose(raw[:, 1, :nc, :nv, :], (0, 3, 1, 2))[:, :, :, ::-1]
                assert np.array_equal((XL_h5[..., 0] + 1j * XL_h5[..., 1])[0, :, :, :, :, 0], want_X)
                assert np.array_equal((Y_h5[..., 0] + 1j * Y_h5[..., 1])[0, :, :, :, :, 0], want_Y)
                assert np.array_equal((YL_h5[..., 0] + 1j * YL_h5[..., 1])[0, :, :, :, :, 0], -want_Y)


def test_non_square_v3_transpose_and_single_eqp_eval(mesh_4x1):
    """Non-square mesh transpose fallback is bit-identical and apply_eqp_to_bse_window opens once."""
    import bse.bse_window as bw
    import file_io.restart_bundle as rb

    rng = np.random.default_rng(42)
    psi_np = (rng.standard_normal((2, 8, 2, 4)) + 1j * rng.standard_normal((2, 8, 2, 4))).astype(np.complex128)
    psi_nmu = _put(psi_np, mesh_4x1, P(None, "x", None, "y"))
    mun_spec = P(None, None, "x", "y")
    psi_mun = rb._psi_nmu_to_mun_program(mesh_4x1, mun_spec)(psi_nmu)
    assert psi_mun.sharding == NamedSharding(mesh_4x1, mun_spec)
    assert np.array_equal(_gather(psi_mun), psi_np.transpose(0, 2, 3, 1))

    # apply_eqp_to_bse_window evaluates read_metadata and apply_eqp_corrections ONCE each.
    enk_dft = np.array([[-0.5, -0.2, 0.3, 0.6], [-0.4, -0.1, 0.4, 0.7]], dtype=np.float64)
    enk_qp = enk_dft + np.array([[0.0, 0.0, 0.1, 0.1], [0.0, 0.0, 0.1, 0.1]], dtype=np.float64)
    meta_calls = [0]
    eqp_calls = [0]

    def fake_read_meta(_path):
        meta_calls[0] += 1
        return {"energies": enk_dft}

    def fake_apply_eqp(e, *_a, **_k):
        eqp_calls[0] += 1
        return enk_qp

    data = {
        "n_val": 2,
        "n_cond": 2,
        "psi_c_X": np.zeros((2, 2, 1, 2)),
        "densified": False,
    }
    with patch("file_io.restart_bundle.read_metadata", side_effect=fake_read_meta), \
         patch.object(bw, "refuse_eqp_on_a_qp_wfn"), \
         patch.object(bw, "apply_eqp_corrections", side_effect=fake_apply_eqp), \
         patch.object(bw, "resolve_n_occ", return_value=2):
        bw.apply_eqp_to_bse_window(
            data, "dummy_restart.h5", "dummy_eqp.dat", "dummy_in.inp",
            mesh_shape=(2, 2), degeneracy_mode="off")
    assert meta_calls[0] == 1
    assert eqp_calls[0] == 1
    assert np.allclose(np.asarray(data["eps_v"]), enk_qp[:, :2])
    assert np.allclose(np.asarray(data["eps_c"]), enk_qp[:, 2:])

