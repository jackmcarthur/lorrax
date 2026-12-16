"""CPU unit tests for live in-memory and self-consistent W_BSE screening."""
from __future__ import annotations

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _cpu_meshes():
    devs = jax.devices("cpu")
    meshes = [Mesh(np.array(devs[:1]).reshape(1, 1), ("x", "y"))]
    if len(devs) >= 4:
        meshes.append(Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y")))
    return meshes


def _make_hermitian_grid(rng, nk, n_mu, scale=0.05):
    """Build a TRS-even Hermitian (nk, n_mu, n_mu) array with W_{-q} = conj(W_q)."""
    arr = np.zeros((nk, n_mu, n_mu), dtype=np.complex128)
    for q in range(nk):
        mq = (-q) % nk
        if q == mq:
            m = rng.normal(size=(n_mu, n_mu))
            arr[q] = scale * 0.5 * (m + m.T)
        elif q < mq:
            m = rng.normal(size=(n_mu, n_mu)) + 1j * rng.normal(size=(n_mu, n_mu))
            h = scale * 0.5 * (m + m.conj().T)
            arr[q] = h
            arr[mq] = h.conj()
    return arr


def _make_live_bundle(mesh_xy, *, seed=11, shift_energies=0.0, scale_w=1.0,
                      permute_basis=False, spill_v=False):
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local, ensure_q_host_spill
    from common.grouped_layout import (
        build_square_grouped_shard_layout,
        identity_square_grouped_shard_layout,
    )
    from gw.wavefunction_bundle import BandSlices, Wavefunctions
    from runtime.padding import padded_mu_extent
    from symmetry_maps import QirrOperator

    rng = np.random.default_rng(seed)
    nkx, nky, nkz = 2, 1, 1
    nk = nkx * nky * nkz
    n_val, n_cond = 2, 4
    nb_log = n_val + n_cond
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    nb_pad = int(np.ceil(nb_log / (px * py)) * (px * py))
    n_rmu = 5
    n_can = int(padded_mu_extent(n_rmu, mesh_xy))
    ns = 1

    # Canonical psi(k, b, s, mu) with zero pad bands and zero pad centroids.
    psi_can = np.zeros((nk, nb_pad, ns, n_can), dtype=np.complex128)
    raw = rng.normal(size=(nk, nb_log, ns, n_rmu)) + 1j * rng.normal(size=(nk, nb_log, ns, n_rmu))
    # Enforce TRS: psi(-k) = conj(psi(k)) on 2x1x1 (both k=0 and k=1 are TRIM).
    psi_can[:, :nb_log, :, :n_rmu] = raw.real

    enk = np.zeros((nk, nb_pad), dtype=np.float64)
    enk[:, :n_val] = np.array([-0.6, -0.3])[None, :]
    enk[:, n_val:nb_log] = (np.array([0.4, 0.7, 1.0, 1.3])[None, :] + shift_energies)
    occ = np.zeros((nk, nb_pad), dtype=np.float64)
    occ[:, :n_val] = 1.0

    V_can = np.zeros((nk, n_can, n_can), dtype=np.complex128)
    W_can = np.zeros((nk, n_can, n_can), dtype=np.complex128)
    V_sub = _make_hermitian_grid(rng, nk, n_rmu, scale=0.04)
    # Make V_sub strictly SPD at each q, W_sub a screened version.
    for q in range(nk):
        V_sub[q] += 0.3 * np.eye(n_rmu)
    W_sub = scale_w * (0.65 * V_sub)
    V_can[:, :n_rmu, :n_rmu] = V_sub
    W_can[:, :n_rmu, :n_rmu] = W_sub

    can_idx = np.stack([np.arange(n_rmu, dtype=np.int32),
                        np.zeros(n_rmu, dtype=np.int32),
                        np.zeros(n_rmu, dtype=np.int32)], axis=-1)
    can_idx.setflags(write=False)
    if permute_basis:
        # Non-contiguous groups force a genuine non-identity orbit-packed permutation
        # on both 1x1 and 2x2 meshes.
        groups = np.array([2, 0, 2, 1, 0], dtype=np.int32)
        layout = build_square_grouped_shard_layout(groups, (px, py))
        mu_basis = PackedCentroidBasis(
            mesh_xy=mesh_xy, layout=layout, canonical_indices=can_idx,
            n_canonical=n_can, lattice=(4, 4, 4),
        )
        assert not mu_basis.is_identity
    else:
        layout = identity_square_grouped_shard_layout(n_rmu, n_can, (px, py))
        mu_basis = PackedCentroidBasis(
            mesh_xy=mesh_xy, layout=layout, canonical_indices=can_idx,
            n_canonical=n_can, lattice=(4, 4, 4),
        )
        assert mu_basis.is_identity

    sh_mun = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    sh_nmu = NamedSharding(mesh_xy, P(None, "x", None, "y"))
    sh_op = NamedSharding(mesh_xy, P(None, "x", "y"))
    sh_rep = NamedSharding(mesh_xy, P())

    psi_b_can_dev = device_put_process_local(psi_can, NamedSharding(mesh_xy, P(None, "y", None, "x")))
    psi_b_packed = mu_basis.pack_axis(psi_b_can_dev, axis=-1, spec=P(None, "y", None, "x"))
    psi_mun_packed = jax.jit(
        lambda a: jnp.transpose(a, (0, 2, 3, 1)), out_shardings=sh_mun)(psi_b_packed)
    psi_nmu_packed = jax.jit(
        lambda a: a, out_shardings=sh_nmu)(psi_b_packed)

    V_can_dev = device_put_process_local(V_can, sh_op)
    W_can_dev = device_put_process_local(W_can, sh_op)
    V_packed = mu_basis.pack_operator(V_can_dev, spec=P(None, "x", "y"))
    W_packed = mu_basis.pack_operator(W_can_dev, spec=P(None, "x", "y"))
    if spill_v:
        V_packed = ensure_q_host_spill(V_packed, consume=True)
    V_op = QirrOperator.whole_zone(V_packed, trs_rule="conj")
    W_op = QirrOperator.whole_zone(W_packed, trs_rule="conj")

    slices = BandSlices.from_band_edges(
        0, 0, n_val, nb_log, nb_pad, b4_chi=nb_pad, b4_sigma=nb_pad, b4_logical=nb_log)
    wfns = Wavefunctions(
        enk=device_put_process_local(enk, sh_rep),
        occ=device_put_process_local(occ, sh_rep),
        slices=slices,
        psi_nmu=psi_nmu_packed,
        psi_mun=psi_mun_packed,
    )
    meta = NS(
        nkx=nkx, nky=nky, nkz=nkz, nk_tot=nk, kgrid=(nkx, nky, nkz),
        n_rmu=n_rmu, n_rmu_padded=int(mu_basis.n_packed), mu_basis=mu_basis,
        nelec=n_val, cell_volume=120.0, nspinor=1, nspinor_wfnfile=1,
    )
    sym = NS(
        trs_allowed=True,
        q_irr_kgrid_int=np.array([[0, 0, 0], [1, 0, 0]], dtype=np.int32),
        irr_idx_q=np.array([0, 1], dtype=np.int32),
        sym_idx_q=np.array([0, 0], dtype=np.int32),
        q_irr_full_idx=np.array([0, 1], dtype=np.int32),
    )
    return dict(
        wfns=wfns, V_op=V_op, W_op=W_op, meta=meta, sym=sym,
        psi_can=psi_can, V_can=V_can, W_can=W_can, enk=enk,
        n_val=n_val, n_cond=n_cond, n_rmu=n_rmu, n_can=n_can, nb_pad=nb_pad,
    )


@pytest.mark.parametrize("permute_basis", [False, True])
@pytest.mark.parametrize("spill_v", [False, True])
def test_live_ladder_payload_matches_canonical_reference(permute_basis, spill_v):
    from bse.bse_head import q0_head_diagonal
    from bse.bse_loading import build_live_ladder_bse_data
    from common.collectives import gather_to_host

    for mesh in (_cpu_meshes()[-1],):
        b = _make_live_bundle(mesh, permute_basis=permute_basis, spill_v=spill_v)
        whead_0 = 14.5 + 0.0j
        data = build_live_ladder_bse_data(
            b["wfns"], b["V_op"], b["W_op"],
            meta=b["meta"], mesh_xy=mesh,
            whead_rpa_0=whead_0, cell_volume=120.0,
            include_w=True, load_v_full=True,
        )
        nv, nc, n_can = b["n_val"], b["n_cond"], b["n_can"]
        np.testing.assert_allclose(
            np.asarray(gather_to_host(data["psi_v_X"]))[:, :nv],
            b["psi_can"][:, :nv], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            np.asarray(gather_to_host(data["psi_c_X"]))[:, :nc],
            b["psi_can"][:, nv:nv + nc], rtol=1e-13, atol=1e-13)
        V_full_got = np.asarray(gather_to_host(data["V_q_full"])).reshape(n_can, n_can, -1)
        W_q_got = np.asarray(gather_to_host(data["W_q"])).reshape(n_can, n_can, -1)
        np.testing.assert_allclose(
            V_full_got.transpose(2, 0, 1), b["V_can"], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            W_q_got.transpose(2, 0, 1), b["W_can"], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            np.asarray(gather_to_host(data["V_q0"])), b["V_can"][0], rtol=1e-13, atol=1e-13)
        assert data["q0_head"] == "diagonal"
        assert data["q0_head_ry"] == pytest.approx(q0_head_diagonal(whead_0, 120.0, 2))

        # Gamma-only head mode (load_v_full=False) omits V_q_full and keeps exact V_q0.
        data_g = build_live_ladder_bse_data(
            b["wfns"], b["V_op"], b["W_op"],
            meta=b["meta"], mesh_xy=mesh,
            whead_rpa_0=whead_0, cell_volume=120.0,
            include_w=True, load_v_full=False,
        )
        assert data_g["V_q_full"] is None
        np.testing.assert_allclose(
            np.asarray(gather_to_host(data_g["V_q0"])), b["V_can"][0], rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("permute_basis", [False, True])
def test_live_ladder_payload_single_face_psi_mun_none(permute_basis):
    """Wave 29 single-face storage (psi_mun=None, 1x psi_nmu) reconstructs exact BSE legs."""
    import dataclasses
    from bse.bse_loading import build_live_ladder_bse_data
    from common.collectives import gather_to_host

    for mesh in (_cpu_meshes()[-1],):
        b = _make_live_bundle(mesh, permute_basis=permute_basis, spill_v=False)
        wfns_single = dataclasses.replace(b["wfns"], psi_mun=None)
        data = build_live_ladder_bse_data(
            wfns_single, b["V_op"], b["W_op"],
            meta=b["meta"], mesh_xy=mesh,
            whead_rpa_0=14.5 + 0.0j, cell_volume=120.0,
            include_w=True, load_v_full=True,
        )
        nv, nc = b["n_val"], b["n_cond"]
        np.testing.assert_allclose(
            np.asarray(gather_to_host(data["psi_v_X"]))[:, :nv],
            b["psi_can"][:, :nv], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            np.asarray(gather_to_host(data["psi_c_X"]))[:, :nc],
            b["psi_can"][:, nv:nv + nc], rtol=1e-13, atol=1e-13)
        assert data.get("_w_r_static_real_verified") is True
        assert data.get("w_r_static_real") is True
        assert not b["wfns"].psi_nmu.is_deleted()


def test_live_ladder_payload_refuses_metal_or_closed_gap():
    from bse.bse_loading import build_live_ladder_bse_data
    import dataclasses

    mesh = _cpu_meshes()[0]
    b = _make_live_bundle(mesh)
    # Fractional occupation refusal.
    occ_bad = b["wfns"].occ.at[0, 1].set(0.5)
    wfns_metal = dataclasses.replace(b["wfns"], occ=occ_bad)
    with pytest.raises(ValueError, match="GATE w_bse_insulators_only"):
        build_live_ladder_bse_data(
            wfns_metal, b["V_op"], b["W_op"], meta=b["meta"], mesh_xy=mesh,
            whead_rpa_0=10.0, cell_volume=120.0)
    # Closed gap refusal.
    enk_closed = b["wfns"].enk.at[0, b["n_val"]].set(-0.5)
    wfns_closed = dataclasses.replace(b["wfns"], enk=enk_closed)
    with pytest.raises(ValueError, match="GATE w_bse_insulators_only"):
        build_live_ladder_bse_data(
            wfns_closed, b["V_op"], b["W_op"], meta=b["meta"], mesh_xy=mesh,
            whead_rpa_0=10.0, cell_volume=120.0)


def test_extract_live_head_dipole_matches_window_and_pad_contract():
    from bse.head_resolvent import build_head_dipole
    from bse.w_ladder import extract_live_head_dipole
    from common.collectives import device_put_process_local, gather_to_host

    rng = np.random.default_rng(77)
    for mesh in (_cpu_meshes()[-1],):
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        nk, n_val, n_cond = 2, 3, 5
        nb_log = n_val + n_cond
        nb_s = int(np.ceil(nb_log / (px * py)) * (px * py))
        nv_pad = int(np.ceil(n_val / py) * py)
        nc_pad = int(np.ceil(n_cond / px) * px)

        v_host = np.zeros((3, nk, nb_s, nb_s), dtype=np.complex128)
        m = rng.normal(size=(3, nk, nb_log, nb_log)) + 1j * rng.normal(size=(3, nk, nb_log, nb_log))
        v_host[:, :, :nb_log, :nb_log] = 0.5 * (m + np.swapaxes(m.conj(), -1, -2))
        v_dev = device_put_process_local(v_host, NamedSharding(mesh, P(None, None, "x", "y")))

        ec_host = np.pad(np.linspace(0.5, 1.5, n_cond)[None, :].repeat(nk, axis=0),
                         ((0, 0), (0, nc_pad - n_cond)), constant_values=1e4)
        ev_host = np.pad(np.linspace(-0.8, -0.2, n_val)[None, :].repeat(nk, axis=0),
                         ((0, 0), (0, nv_pad - n_val)), constant_values=-1e4)
        ec_dev = device_put_process_local(ec_host, NamedSharding(mesh, P()))
        ev_dev = device_put_process_local(ev_host, NamedSharding(mesh, P()))

        v_cv, d_cv = extract_live_head_dipole(
            v_dev, ec_dev, ev_dev,
            n_occ=n_val, n_val=n_val, n_cond=n_cond,
            n_val_pad=nv_pad, n_cond_pad=nc_pad, mesh_xy=mesh)
        v_got = np.asarray(gather_to_host(v_cv))
        d_got = np.asarray(gather_to_host(d_cv))
        assert v_got.shape == (3, nk, nc_pad, nv_pad)
        assert d_got.shape == (nk, nc_pad, nv_pad)
        np.testing.assert_allclose(
            v_got[:, :, :n_cond, :n_val],
            v_host[:, :, n_val:n_val + n_cond, :n_val], rtol=1e-14, atol=1e-14)
        if nc_pad > n_cond:
            assert np.all(v_got[:, :, n_cond:, :] == 0.0)
            assert np.all(np.isinf(d_got[:, n_cond:, :]))
        if nv_pad > n_val:
            assert np.all(v_got[:, :, :, n_val:] == 0.0)
            assert np.all(np.isinf(d_got[:, :, n_val:]))
        d_pair = build_head_dipole(v_cv, d_cv, n_cond_pad=nc_pad, n_val_pad=nv_pad)
        d_pair_host = np.asarray(gather_to_host(d_pair))
        expected = (v_host[:, :, n_val:n_val + n_cond, :n_val]
                    / (ec_host[:, :n_cond, None] - ev_host[:, None, :n_val])[None])
        np.testing.assert_allclose(
            d_pair_host[:, :n_cond, :n_val, :].transpose(0, 3, 1, 2),
            expected, rtol=1e-13, atol=1e-13)


def test_compute_wc_qwedge_live_solves_and_responds_to_sc_map_updates(monkeypatch):
    """End-to-end live ladder body + head solve, proving map 1 updates all channels."""
    import common.contract_bands as cb
    from bse.bse_loading import build_live_ladder_bse_data
    from bse.head_resolvent import head_prefactor
    from bse.w_ladder import (
        compute_wc_qwedge, extract_live_head_dipole, ladder_static_head_identity_live,
    )
    from common.collectives import device_put_process_local, gather_to_host
    from ffi.fft import xla_reference

    monkeypatch.setattr(cb, "bands_gemm_ffi_enabled", lambda: False)
    mesh = _cpu_meshes()[0]
    rng = np.random.default_rng(123)
    z_list = np.array([0.0 + 0.0j, 0.25 + 0.30j], dtype=np.complex128)

    def _run_map(shift_e, scale_w, whead_0, vel_scale):
        b = _make_live_bundle(mesh, seed=19, shift_energies=shift_e,
                              scale_w=scale_w, permute_basis=True)
        data = build_live_ladder_bse_data(
            b["wfns"], b["V_op"], b["W_op"],
            meta=b["meta"], mesh_xy=mesh,
            whead_rpa_0=whead_0, cell_volume=120.0,
            include_w=True, load_v_full=True,
        )
        nk, nb_pad = 2, b["nb_pad"]
        v_raw = rng.normal(size=(3, nk, nb_pad, nb_pad))
        v_qp = device_put_process_local(
            (vel_scale * 0.5 * (v_raw + np.swapaxes(v_raw, -1, -2))).astype(np.complex128),
            NamedSharding(mesh, P(None, None, "x", "y")),
        )
        dipole = extract_live_head_dipole(
            v_qp, data["eps_c"], data["eps_v"],
            n_occ=b["n_val"], n_val=b["n_val"], n_cond=b["n_cond"],
            n_val_pad=data["n_val_pad"], n_cond_pad=data["n_cond_pad"],
            mesh_xy=mesh,
        )
        with xla_reference():
            wedge = compute_wc_qwedge(
                None, z_list, mesh, include_w=True,
                gmres_tol=1e-10, gmres_max_iter=100,
                deflation_rank=4,
                with_slope=True, with_moments=True,
                live_data=data, live_sym=b["sym"],
                live_head_dipole=dipole,
                head_pref=head_prefactor(120.0, nk, 1, 1),
            )
        head_id = ladder_static_head_identity_live(
            whead_0, cell_volume=120.0, kgrid=(2, 1, 1))
        return wedge, head_id

    w0, id0 = _run_map(0.0, 1.0, 12.0, 1.0)
    w1, id1 = _run_map(0.15, 0.8, 10.5, 1.1)

    for w in (w0, w1):
        assert np.max(w.gmres_resid) < 1e-9
        assert np.max(w.gmres_iters) < 100
        wc = np.asarray(gather_to_host(w.wc))
        wc_neg = np.asarray(gather_to_host(w.response_fields["Wc_minus_z"]))
        np.testing.assert_allclose(wc, wc_neg, rtol=1e-7, atol=1e-9)
        m0 = np.asarray(gather_to_host(w.response_fields["M0"]))
        m1 = np.asarray(gather_to_host(w.response_fields["M1"]))
        assert np.linalg.norm(m0) / max(np.linalg.norm(m1), 1e-30) < 1e-8
        assert w.head_result is not None
        assert np.max(w.head_result.resids) < 1e-9

    # Map 1 MUST genuinely update Wc, head Xi, and static head identity (not frozen).
    wc0 = np.asarray(gather_to_host(w0.wc))
    wc1 = np.asarray(gather_to_host(w1.wc))
    assert np.linalg.norm(wc1 - wc0) / np.linalg.norm(wc0) > 1e-2
    assert np.linalg.norm(w1.head_result.xi - w0.head_result.xi) / np.linalg.norm(w0.head_result.xi) > 1e-2
    assert id0["q0_head_ry"] != id1["q0_head_ry"]


def test_sc_wbse_config_gates_and_auto_head_update(tmp_path):
    from gw.gw_config import LorraxConfig, QPSolver, ScreeningDiagrams

    def _parse(extra, *, make_dipole=False, make_pt=False):
        d = tmp_path / f"case_{abs(hash((extra, make_dipole, make_pt)))}"
        d.mkdir(exist_ok=True)
        if make_dipole:
            (d / "dipole.h5").write_bytes(b"placeholder")
        if make_pt:
            (d / "parallel_transport.h5").write_bytes(b"placeholder")
        deck = d / "gw.in"
        deck.write_text(
            "[cohsex]\nsys_dim = 3\nnumber_bands = 20\nnval = 4\nncond = 4\n"
            + extra
        )
        return LorraxConfig.from_input_file(
            str(deck), resolve_hardware=False, runtime_platform="cpu",
            print_fn=lambda *_a: None)

    # Admitted SC W_BSE combinations: tangential, cohsex, gn_ppm.
    for mode in ("tangential", "cohsex", "gn_ppm"):
        cfg_off = _parse(
            f"compute_mode = {mode}\nqp_solver = self_consistent\n"
            "screening_diagrams = w_bse\nhead_correction = off\n")
        assert cfg_off.qp_solver is QPSolver.SELF_CONSISTENT
        assert cfg_off.screening.diagrams is ScreeningDiagrams.W_BSE

        # Auto-selects dft_velocity when dipole.h5 exists and sc_head_update unnamed.
        cfg_auto_dip = _parse(
            f"compute_mode = {mode}\nqp_solver = self_consistent\n"
            "screening_diagrams = w_bse\nhead_correction = full\n",
            make_dipole=True)
        assert cfg_auto_dip.sc.head_update == "dft_velocity"

        # Auto-selects parallel_transport when parallel_transport.h5 exists.
        cfg_auto_pt = _parse(
            f"compute_mode = {mode}\nqp_solver = self_consistent\n"
            "screening_diagrams = w_bse\nhead_correction = full\n",
            make_pt=True)
        assert cfg_auto_pt.sc.head_update == "parallel_transport"

        # Explicit sc_head_update = off with head_correction = full refuses.
        with pytest.raises(ValueError, match="GATE w_bse_sc_head_requires_velocity"):
            _parse(
                f"compute_mode = {mode}\nqp_solver = self_consistent\n"
                "screening_diagrams = w_bse\nhead_correction = full\n"
                "sc_head_update = off\n",
                make_dipole=True)

    # Legacy elementwise MPA refuses.
    with pytest.raises(ValueError, match="elementwise body MPA was removed"):
        _parse(
            "compute_mode = mpa\nqp_solver = self_consistent\n"
            "screening_diagrams = w_bse\nhead_correction = off\n")

    # Existing refusals stay intact under SC.
    with pytest.raises(ValueError, match="GATE w_bse_bispinor_uncertified"):
        _parse(
            "compute_mode = tangential\nqp_solver = self_consistent\n"
            "screening_diagrams = w_bse\nbispinor = true\nhead_correction = off\n")
    with pytest.raises(ValueError, match="GATE w_bse_hl_ppm_broadening_unimplemented"):
        _parse(
            "compute_mode = hl_ppm\nqp_solver = self_consistent\n"
            "screening_diagrams = w_bse\nhead_correction = off\n")


def test_make_ladder_tangential_source_live_sc_identity_and_rpa_artifacts(monkeypatch):
    from gw import ladder_tangential as lt
    from gw import screening_bse as sb
    from gw.gw_config import HeadCorrection, ScreeningDiagrams

    mesh = _cpu_meshes()[0]
    restart_called = []
    monkeypatch.setattr(
        sb, "prepare_ladder_restart",
        lambda *a, **k: restart_called.append(True))

    calls = []
    def _fake_live(*a, **k):
        idx = len(calls)
        calls.append(idx)
        val = (1.0 + 0.1 * idx) * np.eye(2, dtype=np.complex128)[None]
        return dict(
            W0_rpa_wedge=NS(values=val),
            W0_rpa_full=jnp.asarray(val),
            rpa_iteration_head=NS(tag=f"rpa_head_{idx}"),
            whead_rpa_0=10.0 + idx,
            head_source="live_rpa_static",
        )
    monkeypatch.setattr(sb, "prepare_ladder_live", _fake_live)

    config = NS(
        screening=NS(diagrams=ScreeningDiagrams.W_BSE, ladder_probe_chunk=0),
        head=NS(correction=HeadCorrection.FULL),
        sc=NS(head_update="dft_velocity"),
        input_file="gw.in",
    )
    meta = NS(
        tangential_recipe={"bank_rule_tolerance": 1e-8},
        cell_volume=100.0, kgrid=(2, 1, 1), nspinor=1,
    )
    v0 = jnp.ones((3, 2, 2, 2), dtype=jnp.complex128)
    v1 = 2.0 * v0
    src0 = lt.make_ladder_tangential_source(
        None, None, quad=None, e_ref=0.0, sym=None, centroid_indices=[],
        config=config, meta=meta, mesh_xy=mesh, tensors_filename=None,
        head_resolver=None,
        live_state=dict(v_qp=v0, velocity_label="v_DFT", wfn=None, is_sc=True))
    src1 = lt.make_ladder_tangential_source(
        None, None, quad=None, e_ref=0.0, sym=None, centroid_indices=[],
        config=config, meta=meta, mesh_xy=mesh, tensors_filename=None,
        head_resolver=None,
        live_state=dict(v_qp=v1, velocity_label="v_DFT + D_k DeltaH", wfn=None, is_sc=True))

    id0 = src0["identity"]()
    id1 = src1["identity"]()
    assert not restart_called
    assert id0["ladder_static_w_sha256"] != id1["ladder_static_w_sha256"]
    assert id0["ladder_static_head"]["q0_head_ry"] != id1["ladder_static_head"]["q0_head_ry"]
    assert id0["ladder_head_velocity_sha256"] != id1["ladder_head_velocity_sha256"]
    w_rpa_0, h_rpa_0 = src0["rpa_artifacts"]()
    assert w_rpa_0 is not None and h_rpa_0.tag == "rpa_head_0"


def test_q_conjugate_pair_stats_infers_mesh_on_sharded_whole_zone():
    """Multi-host P=4 regression: sharded whole-zone QirrOperator must never hit np.asarray."""
    from common.collectives import device_put_process_local
    from symmetry_maps import QirrOperator

    for mesh in (_cpu_meshes()[-1],):
        rng = np.random.default_rng(31)
        arr = _make_hermitian_grid(rng, 2, 4, scale=0.1)
        sh = NamedSharding(mesh, P(None, "x", "y"))
        op = QirrOperator.whole_zone(device_put_process_local(arr, sh), trs_rule="conj")
        dev, scale = op.q_conjugate_pair_stats((2, 1, 1), mesh_xy=None)
        assert dev < 1e-14 and scale > 0.0


def test_zeta_fit_band_ranges_widens_left_leg_for_w_bse():
    """w_bse requires c x c' pairs over [b0, b4_chi), even when nval+ncond < nband."""
    from gw.gw_config import ScreeningDiagrams
    from gw.gw_init import zeta_fit_band_ranges
    from gw.wavefunction_bundle import BandSlices

    slices = BandSlices.from_band_edges(
        0, 0, 4, 8, 20, b4_chi=20, b4_sigma=20, b4_logical=20)
    assert zeta_fit_band_ranges(slices, None, screening_diagrams=ScreeningDiagrams.W_RPA) == (
        (0, 8), (0, 20))
    assert zeta_fit_band_ranges(slices, None, screening_diagrams=ScreeningDiagrams.W_BSE) == (
        (0, 20), (0, 20))
    with pytest.raises(ValueError, match="GATE w_bse_zeta_nband"):
        zeta_fit_band_ranges(slices, 14, screening_diagrams=ScreeningDiagrams.W_BSE)


def test_ladder_head_fit_certifies_dense_high_energy_continuum():
    """Real solids have hundreds of discrete continuum modes above 2*gap.

    Consumer-eta guards must cover [0, 2*gap] while higher-energy continuum
    guards stay on the smooth contour height rather than dropping to Im=eta.
    """
    from gw.ladder_head_fit import fit_ladder_head_actions

    gap = 0.18
    # Discrete exciton + optical-edge modes plus 160 dense continuum/plasmon modes above 2*gap.
    omega = np.concatenate([
        np.array([0.19, 0.24, 0.31]),
        np.linspace(0.45, 2.2, 160),
    ])
    residue = np.concatenate([
        np.array([0.08, 0.12, 0.15]),
        0.04 * np.exp(-0.5 * ((np.linspace(0.45, 2.2, 160) - 1.25) / 0.25) ** 2),
    ])

    def evaluate(z):
        s = z[:, None] ** 2
        w = 2.0 * omega * residue
        return dict(
            z=z,
            Wc=np.sum(w / (s - omega ** 2), axis=1),
            dWc_ds=-np.sum(w / (s - omega ** 2) ** 2, axis=1),
            vc0=200.0,
            M1=np.sum(omega * residue),
            M3=np.sum(omega ** 3 * residue),
        )

    z_ry = np.array([
        0j, 0.20 + 0.19j, 0.30 + 0.19j, 0.45 + 0.19j, 0.70 + 0.19j,
        1.00 + 0.19j, 1.30 + 0.19j, 0.85 + 0.19j, 0.10j, 0.40j, 1.50j, 4.0j,
    ])
    recipe = dict(
        accuracy="production", eta_ev=0.25, bank_rule_tolerance=1e-8,
        direction_cutoff=1e-3, z_ry=z_ry, distinct_id=np.arange(len(z_ry)),
        fit_ids=[0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11], held_ids=[7],
    )
    legacy_z = [0j, 0.35 + 0.2j, 0.70 + 0.2j, 1.25 + 0.2j, 2.0 + 0.2j, 2.0j, 2.0 + 2.0j]
    model, _ = fit_ladder_head_actions(evaluate, recipe, legacy_z, gap=gap)
    assert model["completion"] is True
    assert model["diagnostics"]["certificate"]["static_relative"] <= 1e-10
    assert model["diagnostics"]["certificate"]["inverse_m1_relative"] <= 1e-8
    # Verify high accuracy across the sub-gap and low-energy optical edge [0, 2*gap].
    z_check = np.linspace(0.01, 2.0 * gap, 30) + (0.25 / 13.605693122994) * 1j
    o, b = model["Omega_p"], model["B_p"]
    actual = np.sum(2.0 * o * b / (z_check[:, None] ** 2 - o ** 2), axis=1)
    np.testing.assert_allclose(actual, evaluate(z_check)["Wc"], rtol=1e-3, atol=1e-6)


def test_sc_iteration_preserves_rpa_pre_unfold_capture_for_tangential_wbse():
    """SC tangential W_BSE must not discard W0_qmunu pre-unfold capture before final persist."""
    from pathlib import Path

    src = Path("src/gw/sc_iteration.py").read_text()
    assert "_keep_rpa_static_w = (rpa_static_w_map is not None)" in src
    assert "if not (_keep_static_w or _keep_rpa_static_w):" in src


def test_step2_unified_physical_matvec_factorized_v_precond_and_memory_gate(monkeypatch):
    """Step 2 verification: multi-trial unified W+V, include_V=False, factorized diag,
    V_q_irr extraction (resident & spilled, identity & permuted basis), structural
    matvec cache reuse, and GATE w_bse_memory_limit refusal."""
    import common.contract_bands as cb
    from bse.bse_gmres import (
        build_preconditioner_diagonal_sharded, ensure_W_R, ladder_matvec_operands,
    )
    from bse.bse_loading import build_live_ladder_bse_data
    from bse.bse_ring_comm import (
        build_bse_ring_matvec_full, build_density_snapshot_operator,
        build_realspace_random_transition_generator, make_bse_shardings,
    )
    from bse.bse_w_exact import _extract_v_q_tile, build_finite_q_data
    from bse.w_ladder import build_ladder_resolvent, check_wbse_memory_limit
    from common.collectives import device_put_process_local, gather_to_host
    from ffi.fft import xla_reference

    monkeypatch.setattr(cb, "bands_gemm_ffi_enabled", lambda: False)
    rng = np.random.default_rng(20261213)
    for mesh in (_cpu_meshes()[-1],):
        sh = make_bse_shardings(mesh)
        nkx, nky, nkz = 3, 1, 1
        nk = nkx * nky * nkz
        nc, nv, ns, mu = 4, 2, 2, 16
        put = lambda a, s: device_put_process_local(np.asarray(a), s)

        pc = rng.normal(size=(nk, nc, ns, mu)) + 1j * rng.normal(size=(nk, nc, ns, mu))
        pv = rng.normal(size=(nk, nv, ns, mu)) + 1j * rng.normal(size=(nk, nv, ns, mu))
        ec = np.linspace(0.5, 1.5, nc)[None, :].repeat(nk, axis=0)
        ev = np.linspace(-0.8, -0.2, nv)[None, :].repeat(nk, axis=0)
        # Hermitized static real-space W_R (tests float64 path too) & genuinely complex W_R.
        W_real_r = rng.normal(size=(mu, mu, nkx, nky, nkz)) * 0.05
        W_q_real = np.fft.fftn(W_real_r, axes=(2, 3, 4), norm="ortho")
        V_full = np.zeros((mu, mu, nkx, nky, nkz), dtype=np.complex128)
        for iq in range(nk):
            m = rng.normal(size=(mu, mu)) + 1j * rng.normal(size=(mu, mu))
            V_full[:, :, iq, 0, 0] = 0.05 * (m + m.conj().T)

        data = dict(
            nkx=nkx, nky=nky, nkz=nkz, n_cond=nc, n_val=nv,
            n_cond_pad=nc, n_val_pad=nv, n_rmu=mu, n_rmu_pad=mu,
            psi_c_X=put(pc, sh.psi_x), psi_c_Y=put(pc, sh.psi_y),
            psi_v_X=put(pv, sh.psi_x), psi_v_Y=put(pv, sh.psi_y),
            eps_c=put(ec, sh.eps), eps_v=put(ev, sh.eps),
            W_q=put(W_q_real, sh.W), V_q0=put(V_full[:, :, 0, 0, 0], sh.V),
            V_q_full=put(V_full, sh.W),
        )
        with xla_reference():
            ensure_W_R(data, True, mesh, consume_W_q=True)
            # Static real W_R auto-compresses to float64 and releases complex128 copy.
            assert data["W_R"].dtype == jnp.float64 and data["W_q"] is None

            # Verify factorized build_finite_q_data & preconditioner diagonal against exact NumPy diagonal.
            from bse.bse_preconditioner import exchange_spin_weight
            from bse.bse_w_exact import _roll_k_index
            dq_nom = build_finite_q_data(data, (1, 0, 0), mesh, physical_branches=True)
            assert "M" not in dq_nom and "M_A" not in dq_nom
            diag_nom = np.asarray(gather_to_host(
                build_preconditioner_diagonal_sharded(dq_nom, mesh, include_W=True, use_tda=False)))
            idx_q = _roll_k_index((-1, 0, 0), nkx, nky, nkz)
            V_q1 = V_full[:, :, 1, 0, 0]
            W_q0 = W_q_real[:, :, 0, 0, 0]
            wx = exchange_spin_weight(ns, "singlet")

            def _diag_ref(c_orb, v_orb, c_e, v_e):
                M_ref = np.einsum("kcsm,kvsm->kcvm", c_orb.conj(), v_orb)
                vx = wx * np.einsum("kcvM,MN,kcvN->cvk", M_ref, V_q1, M_ref.conj())
                wd = np.einsum(
                    "kcM,MN,kvN->cvk",
                    np.sum(np.abs(c_orb) ** 2, axis=2), W_q0, np.sum(np.abs(v_orb) ** 2, axis=2),
                )
                return (c_e.T[:, None, :] - v_e.T[None, :, :]) + (vx - wd) / nk

            dr_ref = _diag_ref(pc[idx_q], pv, ec[idx_q], ev)
            da_ref = _diag_ref(pc.conj(), pv[idx_q].conj(), ec, ev[idx_q])
            np.testing.assert_allclose(diag_nom, np.stack((dr_ref, -da_ref.conj()))[:, None], rtol=1e-13, atol=1e-13)

            ops = ladder_matvec_operands(dq_nom, include_W=True)
            mv_full = build_bse_ring_matvec_full(
                mesh, nkx, nky, nkz, low_mem=True, include_W=True, include_V=True,
                screening=True, physical_branches=True)
            mv_ref = build_bse_ring_matvec_full(
                mesh, nkx, nky, nkz, low_mem=False, include_W=True, include_V=True,
                screening=True, physical_branches=True)
            mv_nov = build_bse_ring_matvec_full(
                mesh, nkx, nky, nkz, low_mem=True, include_W=True, include_V=False,
                screening=True, physical_branches=True)
            for bt in (1, 4):
                xy = rng.normal(size=(2, bt, nc, nv, nk)) + 1j * rng.normal(size=(2, bt, nc, nv, nk))
                xy_d = put(xy, sh.X_full)
                got = np.asarray(gather_to_host(mv_full(xy_d, *ops)))
                ref = np.asarray(gather_to_host(mv_ref(xy_d, *ops)))
                np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
                # include_V=False matches zeroing V_q0 exactly.
                ops_zv = (dict(ops[0], V_q0=jnp.zeros_like(ops[0]["V_q0"])),)
                got_nov = np.asarray(gather_to_host(mv_nov(xy_d, *ops)))
                ref_nov = np.asarray(gather_to_host(mv_full(xy_d, *ops_zv)))
                np.testing.assert_allclose(got_nov, ref_nov, rtol=1e-13, atol=1e-13)

            # Tiled gen & snapshot match exact NumPy reference.
            b_p = 4
            r_np = rng.normal(size=(b_p, mu, nk))
            r_d = put(r_np, sh.S)
            gen = build_realspace_random_transition_generator(mesh, nkx, nky, nkz, nc, nv)
            gen_got = np.asarray(gather_to_host(gen(r_d, data["psi_c_X"], data["psi_v_X"], data["V_q0"])))
            U_ref = np.einsum("MN,bNk->bMk", V_full[:, :, 0, 0, 0], r_np)
            M_ref = np.einsum("kcsm,kvsm->kcvm", pc.conj(), pv)
            gen_ref = np.einsum("kcvM,bMk->bcvk", M_ref, U_ref) / np.sqrt(nk)
            np.testing.assert_allclose(gen_got, gen_ref, rtol=1e-12, atol=1e-12)

            x_np = rng.normal(size=(b_p, nc, nv, nk)) + 1j * rng.normal(size=(b_p, nc, nv, nk))
            x_d = put(x_np, sh.X)
            snap = build_density_snapshot_operator(mesh, nkx, nky, nkz, scatter_nu_on_y=True)
            snap_got = np.asarray(gather_to_host(snap(x_d, data["psi_c_Y"], data["psi_v_Y"], data["V_q0"])))
            snap_ref = (V_full[:, :, 0, 0, 0] @ (np.einsum("kcvN,bcvk->bN", M_ref.conj(), x_np) / np.sqrt(nk)).T)
            np.testing.assert_allclose(snap_got, snap_ref, rtol=1e-12, atol=1e-12)

            # Structural matvec cache reuses the exact same matvec object across calls.
            mv1, *_ = build_ladder_resolvent(mesh, dict(data), include_w=True)
            mv2, *_ = build_ladder_resolvent(mesh, dict(data), include_w=True)
            assert mv1 is mv2

        # Memory limit gate refuses with exact breakdown when room is too small, passes when ample.
        with pytest.raises(ValueError, match="GATE w_bse_memory_limit"):
            check_wbse_memory_limit(data, mesh, include_w=True, max_krylov_vecs=32,
                                    deflation_rank=64, room_bytes=1024)
        info = check_wbse_memory_limit(data, mesh, include_w=True, max_krylov_vecs=32,
                                       deflation_rank=64, room_bytes=1 << 34)
        assert info["required_bytes"] > 0

        # Live payload with load_v_qirr=True (resident & spilled, permuted basis) matches load_v_full=True.
        for spill_v in (False, True):
            b = _make_live_bundle(mesh, permute_basis=True, spill_v=spill_v)
            d_full = build_live_ladder_bse_data(
                b["wfns"], b["V_op"], b["W_op"], meta=b["meta"], mesh_xy=mesh,
                whead_rpa_0=10.0, cell_volume=120.0, include_w=True, load_v_full=True)
            d_irr = build_live_ladder_bse_data(
                b["wfns"], b["V_op"], b["W_op"], meta=b["meta"], mesh_xy=mesh,
                whead_rpa_0=10.0, cell_volume=120.0, include_w=True,
                load_v_full=False, load_v_qirr=True)
            assert d_irr["V_q_full"] is None and "M" not in d_irr
            for q in ((0, 0, 0), (1, 0, 0)):
                v_got = np.asarray(gather_to_host(_extract_v_q_tile(d_irr, q, mesh)))
                v_ref = np.asarray(gather_to_host(_extract_v_q_tile(d_full, q, mesh)))
                np.testing.assert_allclose(v_got, v_ref, rtol=1e-13, atol=1e-13)


def test_step3_and_step4_fast_wbse_body_and_head_parity(monkeypatch):
    """Unified fast CPU parity gate for Steps 3-4: Z-free restarted batched GMRES,
    Woodbury ring-lift & batched dyson_close_q, z=0 bilinear slope, 0-solve/Rademacher
    evenness, q_outer streaming, R/A Block-Arnoldi 2-level deflation, analytic-r0 +
    Solve-2 x0_sq Rational-Krylov, and fast batched Gamma head on 2x2 (+ 1x1 dyson)."""
    import common.contract_bands as cb
    from bse.bse_gmres import (
        RationalKrylovPredictor, _gmres_solve_core, harvest_z_independent_deflation,
    )
    from bse.bse_loading import build_live_ladder_bse_data
    from bse.bse_w_exact import build_finite_q_data
    from bse.head_resolvent import (
        build_head_dipole, build_head_operator, build_head_rhs, solve_head_tensor,
    )
    from bse.w_ladder import _psi_ring_view, compute_wc_qwedge, dyson_close_q, dyson_close_tile
    from common.collectives import device_put_process_local, gather_to_host
    from ffi.fft import xla_reference

    monkeypatch.setattr(cb, "bands_gemm_ffi_enabled", lambda: False)

    # 1. Z-free restarted batched GMRES: multi-shift z_vec, zero pad col, forced restarts.
    rng = np.random.default_rng(303)
    n = 24
    A = 0.25 * (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) + np.diag(np.linspace(2.0, 5.0, n))
    H_d = jnp.asarray(A)
    diag_d = jnp.diag(H_d).reshape(2, 1, 4, 3, 1)

    def _mv(x, h):
        xm = jnp.moveaxis(x, 1, -1).reshape(n, -1)
        return jnp.moveaxis((h @ xm).reshape(2, 4, 3, 1, -1), -1, 1)

    B = 4
    rhs_np = rng.normal(size=(2, B, 4, 3, 1)) + 1j * rng.normal(size=(2, B, 4, 3, 1))
    rhs_np[:, -1] = 0.0
    z_vec = np.array([0.0 + 0.0j, 0.4j, 0.3 + 0.6j, 0.1j], dtype=np.complex128)
    x_bat, it_bat = _gmres_solve_core(
        _mv, jnp.asarray(rhs_np), diag_d, jnp.asarray(z_vec), (H_d,),
        60, jnp.asarray(1e-12), m_restart=6, independent_batch_axis=1)
    assert int(it_bat[-1]) == 0
    np.testing.assert_array_equal(np.asarray(x_bat)[:, -1], 0.0)
    for j in range(B - 1):
        x_ref = np.linalg.solve(z_vec[j] * np.eye(n) - A, rhs_np[:, j].reshape(n))
        np.testing.assert_allclose(np.asarray(x_bat)[:, j].reshape(n), x_ref, rtol=1e-10, atol=1e-11)

    # 2. Fast 1x1 dyson_close_q vs dyson_close_tile parity (covers 1x1 P() sharding).
    mesh_1x1 = _cpu_meshes()[0]
    sh_f1 = NamedSharding(mesh_1x1, P("x", "y"))
    sh_s1 = NamedSharding(mesh_1x1, P(None, "x", "y"))
    v1 = 0.2 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    v1 = 0.5 * (v1 + v1.conj().T)
    t1 = 0.15 * (rng.normal(size=(3, 4, 4)) + 1j * rng.normal(size=(3, 4, 4)))
    s1 = 0.10 * (rng.normal(size=(3, 4, 4)) + 1j * rng.normal(size=(3, 4, 4)))
    v1_d = device_put_process_local(v1, sh_f1)
    t1_d = device_put_process_local(t1, sh_s1)
    s1_d = device_put_process_local(s1, sh_s1)
    w_q1, ds_q1 = dyson_close_q(t1_d, v1_d, slope_q=s1_d, v_dT_mask=np.array([True, False, False]))
    for iz in range(3):
        kw = dict(v_dT_ds=s1_d[iz]) if iz == 0 else dict(dT_ds=s1_d[iz])
        wi, si = dyson_close_tile(t1_d[iz], v1_d, **kw)
        np.testing.assert_allclose(gather_to_host(w_q1[iz]), gather_to_host(wi), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(gather_to_host(ds_q1[iz]), gather_to_host(si), rtol=1e-12, atol=1e-13)

    # 3. Distributed 2x2 end-to-end body + head parity (single shared plain reference).
    mesh = _cpu_meshes()[-1]
    z_list = np.array([0.0 + 0.0j, 0.25j, 1.50j, 0.25 + 0.30j, 0.60 + 0.40j], dtype=np.complex128)
    b = _make_live_bundle(mesh, seed=41, permute_basis=True)

    def _make_data():
        return build_live_ladder_bse_data(
            b["wfns"], b["V_op"], b["W_op"], meta=b["meta"], mesh_xy=mesh,
            whead_rpa_0=10.0, cell_volume=120.0, include_w=True,
            load_v_full=False, load_v_qirr=True)

    with xla_reference():
        w_ref = compute_wc_qwedge(
            None, z_list, mesh, include_w=True, gmres_tol=1e-10, gmres_max_iter=120,
            route="plain", deflation_rank=0, with_slope=True, with_moments=True,
            with_reflection=True, gmres_batch_size=1,
            live_data=_make_data(), live_sym=b["sym"])

        streamed = {}

        def _on_q(iq, q, wc_q, res_q, it_q, fields_q):
            streamed[iq] = dict(
                wc=np.asarray(gather_to_host(wc_q)),
                ds=np.asarray(gather_to_host(fields_q["dWc_ds"])),
                evens=np.asarray(fields_q["reflection_evenness"], dtype=np.float64),
                moments={k: np.asarray(gather_to_host(fields_q[k]))
                         for k in ("M0", "M1", "M2", "M3")},
            )

        w_stream = compute_wc_qwedge(
            None, z_list, mesh, include_w=True, gmres_tol=1e-10, gmres_max_iter=120,
            route="auto", deflation_rank=4, with_slope=True, with_moments=True,
            with_reflection=False, gmres_batch_size=4, on_q=_on_q,
            live_data=_make_data(), live_sym=b["sym"])
        assert w_stream.wc is None
        nq = int(len(b["sym"].q_irr_kgrid_int))
        assert set(streamed.keys()) == set(range(nq))
        wc_ref = np.asarray(gather_to_host(w_ref.wc))
        ds_ref = np.asarray(gather_to_host(w_ref.response_fields["dWc_ds"]))
        for iq in range(nq):
            np.testing.assert_allclose(streamed[iq]["wc"], wc_ref[:, iq], rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(streamed[iq]["ds"], ds_ref[:, iq], rtol=1e-8, atol=1e-10)
            assert float(streamed[iq]["evens"][0]) == 0.0
            assert float(np.max(streamed[iq]["evens"])) < 1e-8
            for mk in ("M0", "M1", "M2", "M3"):
                m_ref = np.asarray(gather_to_host(w_ref.response_fields[mk]))[iq]
                np.testing.assert_allclose(streamed[iq]["moments"][mk], m_ref, rtol=1e-12, atol=1e-13)

        # 4. Distributed 2x2 fast Gamma head: 6 R/A dipole seeds + persistent predictor + fixed batch_size.
        d_head = build_finite_q_data(_psi_ring_view(_make_data()), (0, 0, 0), mesh,
                                     physical_branches=True)
        head_op = build_head_operator(mesh, d_head, include_w=True)
        rng_h = np.random.default_rng(77)
        nk_h = int(d_head["nkx"]) * int(d_head["nky"]) * int(d_head["nkz"])
        nc_h, nv_h = int(d_head["n_cond"]), int(d_head["n_val"])
        ec_h = np.asarray(gather_to_host(d_head["eps_c"]))[:, :nc_h]
        ev_h = np.asarray(gather_to_host(d_head["eps_v"]))[:, :nv_h]
        delta_h = ec_h[:, :, None] - ev_h[:, None, :]
        vel_h = rng_h.normal(size=(3, nk_h, nc_h, nv_h)) + 1j * rng_h.normal(size=(3, nk_h, nc_h, nv_h))
        d_pair = build_head_dipole(
            vel_h, delta_h,
            n_cond_pad=int(d_head["n_cond_pad"]), n_val_pad=int(d_head["n_val_pad"]))
        rhs_h = build_head_rhs(d_pair, head_op.sh, physical_branches=True)
        z_half = jnp.zeros_like(rhs_h[0])
        seeds_h = jax.lax.with_sharding_constraint(
            jnp.concatenate([
                jnp.stack([rhs_h[0], z_half], axis=0),
                jnp.stack([z_half, rhs_h[1]], axis=0),
            ], axis=1),
            head_op.sh.X_full,
        )
        head_defl, _, h_info = harvest_z_independent_deflation(
            head_op.matvec, head_op.diag_h, head_op.operands_fn(d_head),
            seeds_h, n_arnoldi=12, rank=4, return_info=True)
        assert h_info["rank"] == 4
        head_pred = RationalKrylovPredictor(rhs_h, max_anchors=8)

        res_ref = solve_head_tensor(
            head_op, d_head, d_pair, z_list, pref=0.25, max_iter=120, tol=1e-11,
            rhs=rhs_h, with_slope=True, with_moments=True,
            deflation=None, predictor=None, with_reflection=True, batch_size=3)
        res_fast_a = solve_head_tensor(
            head_op, d_head, d_pair, z_list[:-1], pref=0.25, max_iter=120, tol=1e-11,
            rhs=rhs_h, with_slope=True, with_moments=True,
            deflation=head_defl, predictor=head_pred, with_reflection=False, batch_size=6)
        res_fast_b = solve_head_tensor(
            head_op, d_head, d_pair, z_list[-1:], pref=0.25, max_iter=120, tol=1e-11,
            rhs=rhs_h, with_slope=True, with_moments=False,
            deflation=head_defl, predictor=head_pred, with_reflection=False, batch_size=6)
        xi_fast = np.concatenate([res_fast_a.xi, res_fast_b.xi], axis=0)
        ds_fast = np.concatenate([res_fast_a.d_xi_ds, res_fast_b.d_xi_ds], axis=0)
        np.testing.assert_allclose(xi_fast, res_ref.xi, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(ds_fast, res_ref.d_xi_ds, rtol=1e-8, atol=1e-10)
        for mk in ("M0", "M1", "M2", "M3"):
            np.testing.assert_allclose(res_fast_a.moments[mk], res_ref.moments[mk],
                                       rtol=1e-12, atol=1e-13)
        head_pred.clear()


def test_direct_line_panel_probing_bilinear_slope_and_omit_held(monkeypatch):
    """Verify complex probes, exact Sigma_z-bilinear confluent block, conj_q line
    panels, and held_samples_omitted bank/constructor closure on 1x1 and 2x2 meshes."""
    import common.contract_bands as cb
    monkeypatch.setattr(cb, "bands_gemm_ffi_enabled", lambda: False)
    from bse.bse_loading import build_live_ladder_bse_data
    from bse.w_ladder import compute_wc_qwedge
    from common.collectives import gather_to_host
    from ffi.fft import xla_reference
    from gw.tangential_directions import line_panel_states, port_extent
    from gw.tangential_pencil import assemble_tangential_pencil

    for mesh in (_cpu_meshes()[-1],):
        b = _make_live_bundle(mesh, seed=31, permute_basis=True)
        n_rmu = int(b["meta"].n_rmu)
        r_cap = min(n_rmu, 3)
        r_pad = int(port_extent(mesh)(r_cap))
        # 2 line supports [0, 2), 2 imag supports [2, 4), 1 held support [4]
        z_list = np.array([0.35 + 0.14j, 0.75 + 0.14j, 0.20j, 0.90j, 0.55 + 0.14j],
                          dtype=np.complex128)

        def _make_data():
            return build_live_ladder_bse_data(
                b["wfns"], b["V_op"], b["W_op"],
                meta=b["meta"], mesh_xy=mesh, whead_rpa_0=0.0,
                cell_volume=100.0, include_w=True, load_v_full=False,
                load_v_qirr=True)

        # Full dense reference on all 5 frequencies.
        with xla_reference():
            w_ref = compute_wc_qwedge(
                None, z_list, mesh, include_w=True, gmres_tol=1e-11, gmres_max_iter=120,
                route="lift", deflation_rank=4, with_slope=True, with_moments=True,
                with_reflection=True, gmres_batch_size=4,
                live_data=_make_data(), live_sym=b["sym"])
            wc_ref = np.asarray(gather_to_host(w_ref.wc))
            ds_ref = np.asarray(gather_to_host(w_ref.response_fields["dWc_ds"]))

            # Direct line-panel probing on [0, 2) + dense imag [2, 4) + skipped held [4].
            captured = {}

            def _on_q(iq, _q, wc_q, _res, _its, fields_q):
                captured[iq] = dict(
                    dense_ids=tuple(fields_q["dense_z_indices"]),
                    wc_dense=np.asarray(gather_to_host(wc_q)),
                    ds_dense=np.asarray(gather_to_host(fields_q["dWc_ds"])),
                    evens=np.asarray(fields_q["reflection_evenness"], dtype=np.float64),
                    line_panels={
                        iz: (np.asarray(gather_to_host(p5)), int(cnt))
                        for iz, (p5, cnt) in fields_q["line_panels"].items()
                    },
                    line_sym_trim=bool(fields_q.get("line_sym_trim", False)),
                    M1=np.asarray(gather_to_host(fields_q["M1"])),
                    M3=np.asarray(gather_to_host(fields_q["M3"])),
                )

            w_probed = compute_wc_qwedge(
                None, z_list, mesh, include_w=True, gmres_tol=1e-8, gmres_max_iter=120,
                route="lift", deflation_rank=4, with_slope=True, with_moments=True,
                with_reflection=False, gmres_batch_size=8, on_q=_on_q,
                live_data=_make_data(), live_sym=b["sym"],
                line_panel_spec=dict(sample_span=(0, 2), cap=r_cap, width=r_pad, cutoff=1e-3),
                skip_z_indices=(4,))
        assert w_probed.wc is None

        nq = int(len(b["sym"].q_irr_kgrid_int))
        for iq in range(nq):
            got = captured[iq]
            is_trim = bool(got["line_sym_trim"])
            assert got["dense_ids"] == (2, 3)
            # Dense imaginary supports match full reference to GMRES tol.
            np.testing.assert_allclose(got["wc_dense"], wc_ref[[2, 3], iq], rtol=1e-6, atol=1e-8)
            np.testing.assert_allclose(got["ds_dense"], ds_ref[[2, 3], iq], rtol=1e-6, atol=1e-8)
            assert float(np.max(got["evens"][:4])) < 1e-6
            # Line panels [Q1, O1, D1, O2, D2] verify exact Wc, Wc^H, and bilinear confluent block!
            for iz in (0, 1):
                p5, r_act = got["line_panels"][iz]
                assert 1 <= r_act <= r_cap
                assert p5.shape == (5, int(wc_ref.shape[-1]), r_pad)
                q1 = p5[0, :n_rmu, :r_act]
                o1 = p5[1, :n_rmu, :r_act]
                d1 = p5[2, :n_rmu, :r_act]
                o2 = p5[3, :n_rmu, :r_act]
                d2 = p5[4, :n_rmu, :r_act]
                q2 = q1.conj() if is_trim else o1
                # Orthonormality of Q1 and zero padding outside logical block
                np.testing.assert_allclose(q1.conj().T @ q1, np.eye(r_act), atol=1e-12)
                np.testing.assert_allclose(p5[:, n_rmu:, :], 0.0, atol=1e-15)
                if r_act < r_pad:
                    np.testing.assert_allclose(p5[:, :, r_act:], 0.0, atol=1e-15)
                w_ex = wc_ref[iz, iq, :n_rmu, :n_rmu]
                d_ex = ds_ref[iz, iq, :n_rmu, :n_rmu]
                # O1 = W(z) Q1, O2 = W(z)^H Q2 (Q2=conj(Q1) on TRIM, Q2=O1 on non-TRIM)
                np.testing.assert_allclose(o1, w_ex @ q1, rtol=1e-6, atol=1e-8)
                np.testing.assert_allclose(o2, w_ex.conj().T @ q2, rtol=1e-6, atol=1e-8)
                # Exact confluent Gram blocks from zero-Solve-2 Sigma_z bilinear identity!
                np.testing.assert_allclose(
                    q1.conj().T @ d2, q1.conj().T @ d_ex.conj().T @ q2,
                    rtol=1e-6, atol=1e-8)
                np.testing.assert_allclose(
                    q2.conj().T @ d1, q2.conj().T @ d_ex @ q1,
                    rtol=1e-6, atol=1e-8)
            # Verify line_panel_states(conj_q_mask=...) + assemble_tangential_pencil -> PSD G!
            from common.collectives import device_put_process_local
            rec_mock = {"z_ry": z_list, "distinct_id": np.arange(len(z_list))}
            p_arr_0 = device_put_process_local(
                got["line_panels"][0][0][None], NamedSharding(mesh, P(None, None, "x", "y")))
            orig_0, mir_0, cnt_0 = line_panel_states(
                p_arr_0, np.asarray([got["line_panels"][0][1]]), rec_mock,
                sid=0, ordered=False, mesh_xy=mesh, conj_q_mask=[is_trim])
            assert not mir_0 and cnt_0 == (got["line_panels"][0][1],)
            q2_want = (np.conj(np.asarray(gather_to_host(orig_0[0][1])))
                       if is_trim else np.asarray(gather_to_host(orig_0[0][2])))
            np.testing.assert_allclose(
                np.asarray(gather_to_host(orig_0[1][1])), q2_want, atol=1e-15)
            # Assemble pencil from line state 0 + M1/M3 infinity block and verify G >= 0.
            m1 = got["M1"][:n_rmu, :n_rmu]
            m3 = got["M3"][:n_rmu, :n_rmu]
            _, ec_m = np.linalg.eigh(0.5 * (m1 + m1.conj().T))
            qi = ec_m[:, -2:]
            inf_blk = (jnp.asarray(qi[None]), jnp.asarray((m1 @ qi)[None]), jnp.asarray((m3 @ qi)[None]))
            st_trim = [
                (st[0],
                 jnp.asarray(gather_to_host(st[1]))[:, :n_rmu, :got["line_panels"][0][1]],
                 jnp.asarray(gather_to_host(st[2]))[:, :n_rmu, :got["line_panels"][0][1]],
                 jnp.asarray(gather_to_host(st[3]))[:, :n_rmu, :got["line_panels"][0][1]])
                for st in orig_0
            ]
            mm = lambda a, b_m, transa="N": (jnp.swapaxes(jnp.conj(a), -1, -2) if transa == "C" else a) @ b_m
            G_p, H_p, O_p = assemble_tangential_pencil(st_trim, inf_blk, matmul=mm)
            eg = np.linalg.eigvalsh(np.asarray(G_p[0]))
            assert float(eg.min()) >= -1e-10 * max(float(eg.max()), 1.0)
            if is_trim:
                # On symmetric TRIM q, verify fitted W_model(z_held) is transpose-symmetric to < 1e-12!
                keep = eg > 1e-11 * eg.max()
                inv_s = np.linalg.eigh(np.asarray(G_p[0]))[1][:, keep] / np.sqrt(eg[keep])[None, :]
                h_red = 0.5 * (inv_s.conj().T @ np.asarray(H_p[0]) @ inv_s
                               + (inv_s.conj().T @ np.asarray(H_p[0]) @ inv_s).conj().T)
                p2, ur = np.linalg.eigh(h_red)
                B_m = np.asarray(O_p[0]) @ (inv_s @ ur)
                W_mod = (B_m * (1.0 / (z_list[4] ** 2 - p2))[None, :]) @ B_m.conj().T
                recip = float(np.linalg.norm(W_mod - W_mod.T) / max(np.linalg.norm(W_mod), 1e-15))
                assert recip < 1e-12, f"TRIM reciprocity failed with conj_q: {recip:.3e}"
        # Explicitly exercise non-TRIM SVD alignment (including multiplet-closed
        # oversampled rectangular V_R) + Q2=O1 panel5 + mixed conj_q_mask (face & batch) on 2x2 mesh!
        from bse.bse_ring_comm import make_bse_shardings
        from bse.w_ladder import (
            _assemble_line_panel5, _close_surr_probe_count, _line_active_count,
            _mask_panel_g2, _svd_align_line_panel,
        )
        # Multiplet closure trims split doublets/triplets at r_max cleanly while
        # preserving clean gaps (e.g. q=0 [15,16,17] triplet -> 15, q=1 clean 16 -> 16).
        s_dbl = np.array([10., 5., 5., 2., 1., 1., 0.5])
        assert _close_surr_probe_count(s_dbl, r_min=3, r_max=5, multiplet_tol=1e-4) == 4
        assert _close_surr_probe_count(s_dbl, r_min=3, r_max=6, multiplet_tol=1e-4) == 6
        s_trp = np.array([10., 5., 5., 2., 1., 1., 1., 0.5])
        assert _close_surr_probe_count(s_trp, r_min=3, r_max=6, multiplet_tol=1e-4) == 4
        sh_t = make_bse_shardings(mesh)
        rng_nt = np.random.default_rng(4242)
        n_pad_t = int(wc_ref.shape[-1])
        # Non-symmetric (non-TRIM Bloch-phased) pole model W(s) = B (s - lam)^-1 B^H
        B_nt = np.zeros((n_pad_t, 6), dtype=np.complex128)
        B_nt[:n_rmu, :] = rng_nt.normal(size=(n_rmu, 6)) + 1j * rng_nt.normal(size=(n_rmu, 6))
        lam_nt = np.linspace(0.4, 2.5, 6) ** 2
        s_nt = complex(z_list[0] ** 2)
        W_nt = (B_nt / (s_nt - lam_nt)[None, :]) @ B_nt.conj().T
        dW_nt = -(B_nt / ((s_nt - lam_nt) ** 2)[None, :]) @ B_nt.conj().T
        # Oversampled Solve-1 probe (r_probe_pad > r_pad when n_rmu allows) -> rectangular V_R!
        r_ov_pad = min(n_pad_t, r_pad + 2) if (r_pad + 2 <= n_rmu) else r_pad
        r_ov_act = min(n_rmu, r_ov_pad - (1 if r_ov_pad > r_cap + 1 else 0))
        q1_nt = np.zeros((n_pad_t, r_ov_pad), dtype=np.complex128)
        q1_nt[:n_rmu, :r_ov_act] = np.linalg.qr(
            rng_nt.normal(size=(n_rmu, r_ov_act)) + 1j * rng_nt.normal(size=(n_rmu, r_ov_act)))[0]
        o1_nt = W_nt @ q1_nt
        o1_dev = device_put_process_local(o1_nt, sh_t.V)
        q1_dev = device_put_process_local(q1_nt, sh_t.V)
        q1_r_dev, o1_r_dev, u1_dev, vr_dev, sig_dev = _svd_align_line_panel(
            q1_dev, o1_dev, n_rmu, r_cap, mesh, sh_t,
            r_surr_active=r_ov_act, r_pad_out=r_pad)
        q1_r_h = np.asarray(gather_to_host(q1_r_dev))
        o1_r_h = np.asarray(gather_to_host(o1_r_dev))
        u1_h = np.asarray(gather_to_host(u1_dev))
        sig_h = np.asarray(gather_to_host(sig_dev))
        assert q1_r_h.shape == (n_pad_t, r_pad)
        assert np.asarray(gather_to_host(vr_dev)).shape == (r_ov_pad, r_pad)
        np.testing.assert_allclose(q1_r_h[:n_rmu, :r_cap].conj().T @ q1_r_h[:n_rmu, :r_cap], np.eye(r_cap), atol=1e-13)
        np.testing.assert_allclose(u1_h[:n_rmu, :r_cap].conj().T @ u1_h[:n_rmu, :r_cap], np.eye(r_cap), atol=1e-13)
        np.testing.assert_allclose(o1_r_h[:n_rmu, :r_cap].conj().T @ o1_r_h[:n_rmu, :r_cap], np.diag(sig_h[:r_cap] ** 2), atol=1e-11)
        np.testing.assert_allclose(u1_h[:, :r_cap] * sig_h[None, :r_cap], o1_r_h[:, :r_cap], atol=1e-13)
        _, g2_dev = _mask_panel_g2(u1_dev, r_cap, conj=False, nlog=n_rmu, sh=sh_t)
        np.testing.assert_allclose(np.asarray(gather_to_host(g2_dev)), u1_h.T, atol=1e-15)
        assert _line_active_count(np.array([10.0, 1.0, 0.9999, 0.01]), cutoff=0.05, multiplet_tol=1e-3, r_cap=4) == 3
        ou_dev = device_put_process_local(W_nt.conj().T @ u1_h, sh_t.V)
        m1u_raw_dev = device_put_process_local(q1_nt.conj().T @ dW_nt.conj().T @ u1_h, NamedSharding(mesh, P()))
        p5_nt = np.asarray(gather_to_host(
            _assemble_line_panel5(q1_r_dev, o1_r_dev, ou_dev, m1u_raw_dev, n_rmu, r_cap, mesh,
                                  symmetrize_trim=False, u1=u1_dev, sigma=sig_dev, vr=vr_dev)))
        np.testing.assert_allclose(p5_nt[3, :n_rmu, :r_cap], (W_nt.conj().T @ o1_r_h)[:n_rmu, :r_cap], rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(
            q1_r_h[:n_rmu, :r_cap].conj().T @ p5_nt[4, :n_rmu, :r_cap],
            q1_r_h[:n_rmu, :r_cap].conj().T @ dW_nt[:n_rmu, :n_rmu].conj().T @ o1_r_h[:n_rmu, :r_cap],
            rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(
            o1_r_h[:n_rmu, :r_cap].conj().T @ p5_nt[2, :n_rmu, :r_cap],
            o1_r_h[:n_rmu, :r_cap].conj().T @ dW_nt[:n_rmu, :n_rmu] @ q1_r_h[:n_rmu, :r_cap],
            rtol=1e-12, atol=1e-13)
        # Mixed [True, False] conj_q_mask in line_panel_states on 2x2 face AND batch layouts:
        p_mix = device_put_process_local(
            np.stack([p5_nt, p5_nt], axis=0), NamedSharding(mesh, P(None, None, "x", "y")))
        orig_mix, _, _ = line_panel_states(
            p_mix, np.asarray([r_cap, r_cap]), {"z_ry": z_list, "distinct_id": np.arange(len(z_list))},
            sid=0, ordered=False, mesh_xy=mesh, conj_q_mask=[True, False])
        q2_mix = np.asarray(gather_to_host(orig_mix[1][1]))
        np.testing.assert_allclose(q2_mix[0], np.conj(p5_nt[0]), atol=1e-15)
        np.testing.assert_allclose(q2_mix[1], p5_nt[1], atol=1e-15)
        p_mix_b = device_put_process_local(
            np.stack([p5_nt, p5_nt, p5_nt, p5_nt], axis=0),
            NamedSharding(mesh, P(("x", "y"), None, None, None)))
        orig_mix_b, _, _ = line_panel_states(
            p_mix_b, np.asarray([r_cap] * 4), {"z_ry": z_list, "distinct_id": np.arange(len(z_list))},
            sid=0, ordered=False, mesh_xy=mesh, conj_q_mask=[True, False, True, False])
        q2_mix_b = np.asarray(gather_to_host(orig_mix_b[1][1]))
        np.testing.assert_allclose(q2_mix_b[0], np.conj(p5_nt[0]), atol=1e-15)
        np.testing.assert_allclose(q2_mix_b[1], p5_nt[1], atol=1e-15)
        np.testing.assert_allclose(q2_mix_b[2], np.conj(p5_nt[0]), atol=1e-15)
        np.testing.assert_allclose(q2_mix_b[3], p5_nt[1], atol=1e-15)
    # Verify _bank_is_complete honors held_samples_omitted without touching RPA defaults.
    from file_io.tangential_store import _bank_is_complete
    hdr = {
        "bank_shape": {"nq": 2, "nsample": 5, "d": 5},
        "line_panels": {"sample_span": [0, 2]},
        "bank_sample_plan": {
            "z_ry": np.array([0.35 + 0.14j, 0.75 + 0.14j, 0.20j, 0.90j, 0.55 + 0.14j]),
            "role": np.array([0, 0, 1, 1, 2], dtype=np.int8),
            "role_codes": {"line": 0, "imaginary": 1, "held_line": 2, "held_imaginary": 3},
            "distinct_id": np.arange(5, dtype=np.int64),
            "held": np.array([False, False, False, False, True]),
            "support_pair": np.full((5, 2), -1, dtype=np.int64),
            "fit_ids": np.array([0, 1, 2, 3], dtype=np.int64),
            "held_ids": np.array([4], dtype=np.int64),
        },
        "held_samples_omitted": True,
    }
    sw = np.zeros((2, 3, 2), dtype=bool)
    sw[:, :2, :] = True  # dense rows 0, 1 (sids 2, 3) written; held row 2 (sid 4) omitted
    masks = {
        "sample_written": sw,
        "moment_written": np.ones((2, 2), dtype=bool),
        "line_written": np.ones((2, 2), dtype=bool),
    }
    assert _bank_is_complete(hdr, masks) is True
    assert _bank_is_complete({**hdr, "held_samples_omitted": False}, masks) is False
    sw_miss = sw.copy()
    sw_miss[1, 1, 0] = False
    assert _bank_is_complete(hdr, {**masks, "sample_written": sw_miss}) is False
    # Verify held-omitted receipt serializes cleanly under allow_nan=False.
    import json
    from gw.tangential_recipe import construction_receipt, shared_real_pole_gates_v1_r3b
    held_none = [{"sample_id": 4, "Wc": None, "dWc_ds": None}]
    rcpt = construction_receipt({"held_w": dict(value=held_none, passed=None, reason="omitted")})
    json.dumps(rcpt, allow_nan=False)
    hw_gate = next(g for g in rcpt["gates"] if g["name"] == "held_w")
    assert hw_gate["status"] == "NOT_MEASURED"
    assert "held_w" in shared_real_pole_gates_v1_r3b
    # Verify apply_2level_deflated_precond with non-square (2, B, 3, 2, 4) shapes
    # (prevents R/A vs c_loc axis-swap bug when diag_h has no batch axis!).
    from bse.bse_gmres import apply_2level_deflated_precond
    rng_p = np.random.default_rng(909)
    B_p, c_p, v_p, k_p, r_p = 5, 3, 2, 4, 2
    n_p = 2 * c_p * v_p * k_p
    H_p = rng_p.normal(size=(n_p, n_p)) + 1j * rng_p.normal(size=(n_p, n_p))
    H_p = 0.05 * (H_p + H_p.conj().T)
    diag_flat = np.concatenate([np.linspace(0.5, 2.0, n_p // 2), -np.linspace(0.5, 2.0, n_p // 2)])
    np.fill_diagonal(H_p, diag_flat)
    U_flat, _ = np.linalg.qr(rng_p.normal(size=(n_p, r_p)) + 1j * rng_p.normal(size=(n_p, r_p)))
    W_flat = H_p @ U_flat
    K_flat = W_flat - diag_flat[:, None] * U_flat
    T_p = U_flat.conj().T @ W_flat
    S_p = W_flat.conj().T @ W_flat
    U_j = jnp.asarray(U_flat.T.reshape(r_p, 2, c_p, v_p, k_p))
    K_j = jnp.asarray(K_flat.T.reshape(r_p, 2, c_p, v_p, k_p))
    diag_4d = jnp.asarray(diag_flat.reshape(2, c_p, v_p, k_p))
    z_p = 0.7 + 0.15j
    # Exact on span(U): P_z((z - H) u) == u to 1e-13!
    coeffs_u = rng_p.normal(size=(r_p, B_p)) + 1j * rng_p.normal(size=(r_p, B_p))
    u_true = (U_flat @ coeffs_u).reshape(2, c_p, v_p, k_p, B_p)
    u_true = np.moveaxis(u_true, -1, 1)
    rhs_u = ((z_p * np.eye(n_p) - H_p) @ (U_flat @ coeffs_u)).reshape(2, c_p, v_p, k_p, B_p)
    rhs_u = np.moveaxis(rhs_u, -1, 1)
    out_u = np.asarray(apply_2level_deflated_precond(
        jnp.asarray(rhs_u), diag_4d, z_p, (U_j, K_j, jnp.asarray(T_p), jnp.asarray(S_p))))
    np.testing.assert_allclose(out_u, u_true, rtol=1e-12, atol=1e-13)
    out_d = np.asarray(apply_2level_deflated_precond(jnp.asarray(rhs_u), diag_4d, z_p, None))
    np.testing.assert_allclose(out_d, rhs_u / (z_p - np.asarray(diag_4d)[:, None, ...]), rtol=1e-13)





