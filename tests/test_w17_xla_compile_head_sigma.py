"""Wave 17 Lane 2: XLA cold-compile reductions and numerical parity (< 1e-13).

Verifies both exact physics parity and reduced XLA compilation counts for:
  1. Single-pass ``dual_rect`` head/wing contraction (insulator, metal with
     fractional occupations & Fermi-surface overlap/pair-split, magnetic /
     broken-TRS, width-8 jet, spinor/bispinor, distinct endpoints, axis layout,
     parents-only antiunitary classes) + hoisted ``_trs_velocity_parity_stats``
     and consolidated ``head_correction`` rank-1 sharded helpers.
  2. Traced ``antihermitian`` bool in ``ppm_accumulators._device_window_runner``
     (1 compiled executable across ``project_code == 0`` and ``1`` in deferred,
     non-deferred, and grid modes) + unified ``sigma._window_selector``.
  3. WFN-open NVRTC prewarm hook ``gw_jax._prewarm_gw_kgrid``.
  4. Utility & WFN cold-compile kills: ``device_index`` (0 compiles),
     ``contract_bands`` cached prepare/finish, ``wfn_transforms`` traced
     ``valid_k``/``valid_b`` masked insertion (1 compile, no terminal overwrite),
     and ``v_q_g_flat._get_head_cols_unfold_jit`` rolled with ``lax.scan``
     (exact symmorphic + non-symmorphic/TRS parity).
"""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _meshes():
    out = [Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))]
    if len(jax.devices()) >= 4:
        out.append(Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y")))
    return out


def _mesh2x2():
    if len(jax.devices()) < 4:
        pytest.skip("requires 4 virtual CPU devices")
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _rel_err(a, b):
    a_np, b_np = np.asarray(jax.device_get(a)), np.asarray(jax.device_get(b))
    scale = max(float(np.max(np.abs(b_np))), 1.0)
    return float(np.max(np.abs(a_np - b_np)) / scale)


def _ref_wings_numpy(
    v, psi_bra, psi_ket, e, f, omegas, *,
    nk_tot, nspin, nspinor, eta_ry=0.0,
    surface=None, pair_split=None, classes=None,
):
    """Direct NumPy reference over all ordered pairs (x, y) in [0, nb)^2."""
    from gw.degen_average import TOL_DEGENERACY_RY
    from gw.fermi_surface import intraband_pair_fraction

    nv, nk, nb, _ = v.shape
    mu = psi_bra.shape[2]
    dE = e[:, :, None] - e[:, None, :]
    fd = f[:, None, :] - f[:, :, None]
    pref_inter = 4.0 / (float(nk_tot) * max(int(nspin), 1) * max(int(nspinor), 1))
    pref_surf = 2.0 / (float(nk_tot) * max(int(nspin), 1) * max(int(nspinor), 1))
    tr = dE != 0.0
    if surface is not None:
        diag, moment = pair_split
        share = np.asarray(intraband_pair_fraction(
            jnp.asarray(v), jnp.asarray(dE), jnp.asarray(diag), jnp.asarray(diag),
            jnp.asarray(surface), jnp.asarray(surface), jnp.asarray(moment),
            TOL_DEGENERACY_RY, f_diff=jnp.asarray(fd)))
        keep = 1.0 - share
        sp = share * 0.5 * (surface[:, :, None] + surface[:, None, :])
    else:
        keep = None
        sp = None

    rho_u = np.einsum("ksmx,ksmy->kxym", np.conj(psi_bra), psi_ket)
    rho_z = np.einsum("ksmx,ksmy->kxym", psi_bra, np.conj(psi_ket))
    rho_ya = np.einsum("ksmy,ksmx->kxym", np.conj(psi_bra), psi_ket)
    rho_za = np.einsum("ksmy,ksmx->kxym", psi_bra, np.conj(psi_ket))

    n_om = len(omegas)
    n_c = 0 if classes is None else int(classes.ops.size)
    Y = np.zeros((n_om, nv, n_c, mu) if n_c else (n_om, nv, mu), np.complex128)
    Z = np.zeros((n_om, n_c, mu, nv) if n_c else (n_om, mu, nv), np.complex128)
    if n_c:
        anti = np.asarray(classes.antiunitary, dtype=bool)[:, None]
        cu = np.where(~anti, classes.counts, 0.0).astype(np.complex128)
        ca = np.where(anti, classes.counts, 0.0).astype(np.complex128)

    for iw, om in enumerate(omegas):
        z = om + 1j * eta_ry
        inv_z = (1.0 / z) if abs(om) > 1.0e-15 else 0.0j
        denom = z * z - dE * dE
        split = np.abs(dE) >= TOL_DEGENERACY_RY
        odd = np.where(split, z / np.where(split, dE, 1.0), 0.0)
        w = np.where(tr & (np.abs(denom) > 1.0e-16),
                     -0.5 * pref_inter * fd * (1.0 + odd) / np.where(np.abs(denom) > 1.0e-16, denom, 1.0),
                     0.0j)
        if surface is not None:
            w = w * keep - pref_surf * inv_z * sp
        tc = np.conj(v) * w[None]
        tb = v * w[None]
        km_y = np.einsum("akxy,kxym->akm", tc, rho_u)
        km_z = np.einsum("akxy,kxym->akm", tb, rho_z)
        if not n_c:
            Y[iw] = np.sum(km_y, axis=1)
            Z[iw] = np.sum(km_z, axis=1).T
        else:
            km_ya = np.einsum("akxy,kxym->akm", tb, rho_ya)
            km_za = np.einsum("akxy,kxym->akm", tc, rho_za)
            Y[iw] = np.einsum("ck,akm->acm", cu, km_y) + np.einsum("ck,akm->acm", ca, km_ya)
            Z[iw] = np.moveaxis(
                np.einsum("ck,akm->acm", cu, km_z) + np.einsum("ck,akm->acm", ca, km_za),
                0, -1)
    return Y, Z


def _make_wfns(mesh, psi, e, f, layout="face"):
    from common.collectives import device_put_process_local
    from common.wfn_layout import psi_specs
    nmu_spec, mun_spec = psi_specs(layout)
    psi_mun = device_put_process_local(psi, NamedSharding(mesh, mun_spec))
    psi_nmu = device_put_process_local(
        psi.transpose(0, 3, 1, 2), NamedSharding(mesh, nmu_spec))
    return SimpleNamespace(
        layout=layout, psi_mun=psi_mun, psi_nmu=psi_nmu,
        enk=jnp.asarray(e), occ=jnp.asarray(f), slices=None, green_parent=None)


# ---------------------------------------------------------------------------
# 1. Head/Wing single-pass dual_rect parity (< 1e-13) + compile count
# ---------------------------------------------------------------------------

def test_head_wings_single_pass_dual_rect_parity_and_compile_count():
    from common.collectives import device_put_process_local
    from gw import qsgw_head as QH

    omegas = np.array([0.0 + 0.0j, 0.4j, 0.15 + 0.6j, -0.15 - 0.6j, 1.1 + 0.05j])

    for mesh in _meshes():
        p_side = int(mesh.shape["x"])
        nk, mu, nb = 2, 4 * p_side, 12  # 2 * n_occ_pad * n_unocc_pad < nb^2 triggers dual_rect!
        rng = np.random.default_rng(1701 + p_side)
        v_sh = NamedSharding(mesh, P(None, None, "x", "y"))

        # (a) Insulator: TRS-broken magnetic Hermitian v = i[H,r], ns=2, complex psi
        e = np.sort(rng.uniform(-1.5, 1.5, (nk, nb)), axis=1)
        e[:, 2:] += 0.5
        f = np.zeros((nk, nb)); f[:, :2] = 1.0
        psi = (rng.normal(size=(nk, 2, mu, nb)) + 1j * rng.normal(size=(nk, 2, mu, nb))).astype(np.complex128)
        v = rng.normal(size=(3, nk, nb, nb)) + 1j * rng.normal(size=(3, nk, nb, nb))
        v = 0.5 * (v + np.conj(np.swapaxes(v, -1, -2)))  # Hermitian
        wfns = _make_wfns(mesh, psi, e, f, layout="face")
        v_d = device_put_process_local(v, v_sh)

        # Verify ONLY 1 head_wings_face kernel (dual_rect=True) is compiled!
        QH._KERNEL_CACHE.clear()
        Y, Z = QH.head_wings_sharded(
            v_d, wfns, e, f, omegas, mesh=mesh, nb_logical=nb, nk_tot=nk,
            nspin=1, nspinor=2, eta_ry=0.02)
        wing_keys = [k for k in QH._KERNEL_CACHE if k[0] == "head_wings_face"]
        assert len(wing_keys) == 1 and wing_keys[0][-1] is True, wing_keys
        Y_ref, Z_ref = _ref_wings_numpy(v, psi, psi, e, f, omegas, nk_tot=nk, nspin=1, nspinor=2, eta_ry=0.02)
        assert _rel_err(Y, Y_ref) < 1e-13
        assert _rel_err(Z, Z_ref) < 1e-13

        # (b) Anti-Hermitian v = -dE * D + distinct bra/ket endpoints + axis layout
        psi_ket = (rng.normal(size=(nk, 2, mu, nb)) + 1j * rng.normal(size=(nk, 2, mu, nb))).astype(np.complex128)
        D = rng.normal(size=(3, nk, nb, nb)) + 1j * rng.normal(size=(3, nk, nb, nb))
        D = 0.5 * (D + np.conj(np.swapaxes(D, -1, -2)))
        v_ah = -(e[:, :, None] - e[:, None, :])[None] * D
        wfns_ax_b = _make_wfns(mesh, psi, e, f, layout="axis")
        wfns_ax_k = _make_wfns(mesh, psi_ket, e, f, layout="axis")
        Y_b, Z_b = QH.head_wings_sharded(
            device_put_process_local(v_ah, v_sh), wfns_ax_b, e, f, omegas,
            mesh=mesh, nb_logical=nb, nk_tot=nk, nspin=1, nspinor=2, eta_ry=0.01,
            body_bra_wfns=wfns_ax_b, body_ket_wfns=wfns_ax_k)
        Yb_ref, Zb_ref = _ref_wings_numpy(
            v_ah, psi, psi_ket, e, f, omegas, nk_tot=nk, nspin=1, nspinor=2, eta_ry=0.01)
        assert _rel_err(Y_b, Yb_ref) < 1e-13
        assert _rel_err(Z_b, Zb_ref) < 1e-13

        # (c) Metal: fractional occupations with overlapping window [2, 4) (n_occ_hi=4, n_unocc_lo=2)
        #     2 * 4 * 10 = 80 < 144 => STILL dual_rect=True with exclude_box=(2, 4, 2, 4)!
        #     Include an exact degeneracy (e[:, 2] == e[:, 3]) and surface pair_split!
        e_m = np.sort(rng.uniform(-1.0, 1.5, (nk, nb)), axis=1)
        e_m[0, 3] = e_m[0, 2]           # exact degeneracy inside overlap box
        e_m[1, 3] = e_m[1, 2] + 1.0e-7  # near-degeneracy inside overlap box
        f_m = np.zeros((nk, nb))
        f_m[:, :2] = 1.0
        f_m[:, 2] = 0.72
        f_m[:, 3] = 0.31
        surf = np.zeros((nk, nb))
        surf[:, 2] = 0.45
        surf[:, 3] = 0.25
        diag_host = np.real(np.diagonal(v, axis1=2, axis2=3))
        moment = np.array([[0.12, 0.01, -0.02], [0.01, 0.09, 0.005], [-0.02, 0.005, 0.15]])
        pair_split = SimpleNamespace(diag_host=diag_host, moment=moment)
        wfns_m = _make_wfns(mesh, psi, e_m, f_m, layout="face")
        # Both without and with include_surface
        Ym0, Zm0 = QH.head_wings_sharded(
            v_d, wfns_m, e_m, f_m, omegas, mesh=mesh, nb_logical=nb, nk_tot=nk,
            nspin=1, nspinor=2, eta_ry=0.03)
        Ym0_ref, Zm0_ref = _ref_wings_numpy(
            v, psi, psi, e_m, f_m, omegas, nk_tot=nk, nspin=1, nspinor=2, eta_ry=0.03)
        assert _rel_err(Ym0, Ym0_ref) < 1e-13
        assert _rel_err(Zm0, Zm0_ref) < 1e-13

        Ym1, Zm1 = QH.head_wings_sharded(
            v_d, wfns_m, e_m, f_m, omegas, mesh=mesh, nb_logical=nb, nk_tot=nk,
            nspin=1, nspinor=2, eta_ry=0.03, surface_weight_kn=surf, pair_split=pair_split)
        Ym1_ref, Zm1_ref = _ref_wings_numpy(
            v, psi, psi, e_m, f_m, omegas, nk_tot=nk, nspin=1, nspinor=2, eta_ry=0.03,
            surface=surf, pair_split=(diag_host, moment))
        assert _rel_err(Ym1, Ym1_ref) < 1e-13
        assert _rel_err(Zm1, Zm1_ref) < 1e-13

        # (d) General non-Hermitian width-8 jet + bispinor ns=4
        psi4 = (rng.normal(size=(nk, 4, mu, nb)) + 1j * rng.normal(size=(nk, 4, mu, nb))).astype(np.complex128)
        v8 = (rng.normal(size=(8, nk, nb, nb)) + 1j * rng.normal(size=(8, nk, nb, nb))).astype(np.complex128)
        Y8, Z8 = QH.head_wings_sharded(
            device_put_process_local(v8, v_sh), _make_wfns(mesh, psi4, e, f),
            e, f, omegas, mesh=mesh, nb_logical=nb, nk_tot=nk, nspin=1, nspinor=4)
        Y8_ref, Z8_ref = _ref_wings_numpy(v8, psi4, psi4, e, f, omegas, nk_tot=nk, nspin=1, nspinor=4)
        assert _rel_err(Y8, Y8_ref) < 1e-13
        assert _rel_err(Z8, Z8_ref) < 1e-13

        # (e) Parents-only operation classes with antiunitary rows (anti=True)
        classes = SimpleNamespace(
            ops=np.array([0, 1, 2], dtype=np.int32),
            antiunitary=np.array([False, True, True]),
            counts=np.array([[1.0, 2.0], [0.5, 1.5], [2.0, 0.0]], dtype=np.float64),
        )
        Yc, Zc = QH._head_wings_sharded_face(
            v_d, wfns_m, e_m, f_m, omegas, mesh=mesh, nb_logical=nb, nk_tot=nk,
            nspin=1, nspinor=2, eta_ry=0.02, _classes=classes)
        Yc_ref, Zc_ref = _ref_wings_numpy(
            v, psi, psi, e_m, f_m, omegas, nk_tot=nk, nspin=1, nspinor=2, eta_ry=0.02, classes=classes)
        assert _rel_err(Yc, Yc_ref) < 1e-13
        assert _rel_err(Zc, Zc_ref) < 1e-13


def test_trs_velocity_parity_stats_cached():
    from gw import qsgw_head as QH
    rng = np.random.default_rng(1702)
    v = rng.normal(size=(3, 8, 4, 4)) + 1j * rng.normal(size=(3, 8, 4, 4))
    r1 = QH.trs_velocity_parity_residual(v, kgrid=(2, 2, 2), trs_measured=True)
    r2 = QH.trs_velocity_parity_residual(v * 2.0, kgrid=(2, 2, 2), trs_measured=True)
    assert np.isclose(r1["trace_rel"], r2["trace_rel"], rtol=1e-14, atol=1e-14)
    assert hasattr(QH, "_trs_velocity_parity_stats")


def test_head_correction_rank1_sharded_consolidated_parity():
    from common.collectives import device_put_process_local
    from gw import head_correction as HC

    mesh = _mesh2x2()
    rng = np.random.default_rng(1703)
    V = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    W = rng.normal(size=(8, 8, 2, 2, 1)) + 1j * rng.normal(size=(8, 8, 2, 2, 1))
    g0 = rng.normal(size=(8,)) + 1j * rng.normal(size=(8,))
    vol, vh, wh = 42.0, 12.5 + 0.0j, np.array([-3.2 + 0.4j])
    outer = np.outer(g0.conj(), g0)
    sh_v = NamedSharding(mesh, P("x", "y"))
    sh_w = NamedSharding(mesh, P("x", "y", None, None, None))
    g0_x = device_put_process_local(g0, NamedSharding(mesh, P("x")))
    g0_y = device_put_process_local(g0, NamedSharding(mesh, P("y")))

    for donate in (False, True):
        # Both V and W (fused single JIT)
        Vo, Wo = HC.apply_q0_head_rank1_sharded(
            device_put_process_local(V, sh_v), device_put_process_local(W, sh_w),
            g0_x, g0_y, vh, wh, vol, donate=donate)
        assert _rel_err(Vo, V + (vh / vol) * outer) < 1e-14
        W_exp = W.copy()
        W_exp[:, :, 0, 0, 0] += (wh[0] / vol) * outer
        assert _rel_err(Wo, W_exp) < 1e-14
        # V-only and W-only
        Vo1, _ = HC.apply_q0_head_rank1_sharded(
            device_put_process_local(V, sh_v), None, g0_x, g0_y, vh, None, vol, donate=donate)
        _, Wo1 = HC.apply_q0_head_rank1_sharded(
            device_put_process_local(V, sh_v), device_put_process_local(W, sh_w),
            g0_x, g0_y, None, wh, vol, donate=donate)
        assert _rel_err(Vo1, V + (vh / vol) * outer) < 1e-14
        assert _rel_err(Wo1, W_exp) < 1e-14


# ---------------------------------------------------------------------------
# 2. Sigma antihermitian traced bool (1 compile across 0/1) + _window_selector
# ---------------------------------------------------------------------------

def test_sigma_antihermitian_traced_bool_single_compile_and_parity():
    from common.collectives import device_put_process_local
    from common.contract_bands import reduce_scatter_to_band_block
    from gw import ppm_accumulators as PA
    from gw.mpa import sigma as mpa_sigma

    mesh = _mesh2x2()
    rng = np.random.default_rng(1704)
    shd = NamedSharding(mesh, P(None, None, "x", "y"))
    rep = NamedSharding(mesh, P())

    # (a) On-shell deferred & non-deferred: antihermitian=False and True share ONE compiled executable!
    nk, nb = 3, 8
    freqs = np.linspace(0.2, 1.4, nk * nb)
    pidx = np.concatenate([np.arange(nk * nb, dtype=np.int64).reshape(1, nk, nb)] * 2, axis=0)
    req = SimpleNamespace(frequencies_ry=freqs, parent_ry=freqs[pidx], parent_index=pidx, n_slot=3)
    win1 = dict(t=np.array([0.1 + 0.05j, 0.35 + 0.1j]), alpha=np.array([0.4 - 0.1j, 0.25 + 0.2j]),
                omega_indices=np.arange(freqs.size, dtype=np.int64), omega_values=freqs.astype(np.complex128),
                omega_sign=1.0, prefactor=0.5, e_ref_sum=0.15)
    win2 = dict(t=np.array([0.2 + 0.03j, 0.5 + 0.08j, 0.8 + 0.01j]),
                alpha=np.array([-0.2 + 0.3j, 0.15 - 0.1j, 0.3 + 0.05j]),
                omega_indices=np.arange(freqs.size, dtype=np.int64), omega_values=freqs.astype(np.complex128),
                omega_sign=-1.0, prefactor=0.3, e_ref_sum=-0.1)

    for br, ovl in ((None, False), (((0, 2), (2, 4), (4, 8)), True)):
        nbr = None if br is None else len(br)
        nc, nm = (1, 1) if nbr is None else (nbr, 2)
        bl_h = rng.normal(size=((4 * nk, nb, nb) if nbr is None else (nbr, 4 * nk, nb, nb))) + 1j * rng.normal(
            size=((4 * nk, nb, nb) if nbr is None else (nbr, 4 * nk, nb, nb)))
        bl = device_put_process_local(
            bl_h, NamedSharding(mesh, P(("x", "y"), None, None) if nbr is None else P(None, ("x", "y"), None, None)))
        shps = (((2, nk, nb, nb),) * nm, ((3, nk, nb, 2),) * nc)
        ar = PA.DeviceOmegaAccumulator(req, carrier=nb, sharding=shd, reduce=mpa_sigma._on_shell_reduce(mesh, nbr), shape=shps)
        ad = PA.DeviceOmegaAccumulator(req, carrier=nb, sharding=shd, reduce=mpa_sigma._on_shell_reduce(mesh, nbr),
                                       deferred_reduce=mpa_sigma._on_shell_local_reduce(nbr), shape=shps)
        fin_fn = jax.shard_map(
            lambda a: reduce_scatter_to_band_block(
                a, px=2, py=2, axes=("x", "y"),
                row_axis=1 if nbr is None else 2, col_axis=2 if nbr is None else 3),
            mesh=mesh, in_specs=bl.sharding.spec,
            out_specs=P(None, "x", "y") if nbr is None else P(None, None, "x", "y"), check_vma=False)
        tau_ref = lambda x, t, _: fin_fn(x * jnp.exp(-0.2j * t))
        tau_def = lambda x, t, _: x * jnp.exp(-0.2j * t)

        assert PA._device_window_runner(tau_def, shd, False, ad._reduce, ovl, None, ad._deferred_reduce) is (
            PA._device_window_runner(tau_def, shd, True, ad._reduce, ovl, None, ad._deferred_reduce))

        tbl_r = ar.window_table([win1, win2], capacity=4)
        tbl_d = ad.window_table([win1, win2], capacity=4)
        cr, cd = ar.window_counter(), ad.window_counter()
        ac0 = device_put_process_local(np.int32(0), rep)

        n_before = len(PA._WINDOW_COMPILED)
        for ah in (False, True):
            tp, pk, na, _, cr = ar.window_pick(tbl_r, cr)
            ar.run_window(tau_ref, (bl,), tp, pk, na, ac0, antihermitian=ah, overlap=ovl)
            tp, pk, na, _, cd = ad.window_pick(tbl_d, cd)
            ad.run_window(tau_def, (bl,), tp, pk, na, ac0, antihermitian=ah, overlap=ovl)
        # Exactly 2 new compiled executables total (1 for tau_ref + 1 for tau_def), NOT 4!
        assert len(PA._WINDOW_COMPILED) - n_before == 2
        for a_, b_ in zip(ar.finalize()[0] + ar.finalize()[1], ad.finalize()[0] + ad.finalize()[1]):
            assert _rel_err(b_, a_) < 1e-13

    # (b) Grid mode: antihermitian=False and True share ONE compiled executable + exact parity
    om_g = np.array([0.2, 0.7, 1.1])
    acc_g = PA.DeviceOmegaAccumulator.grid(
        device_put_process_local(om_g, rep), shape=(3, 2, 4, 4), sharding=shd, omega_axis=0)
    x_h = rng.normal(size=(2, 4, 4)) + 1j * rng.normal(size=(2, 4, 4))
    x_d = device_put_process_local(x_h, NamedSharding(mesh, P(None, "x", "y")))
    tk_g = lambda x, t, _: x * jnp.exp(-0.3j * t)
    t_h = np.array([0.2 + 0.1j, 0.5 + 0.05j])
    c_h = rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))
    t_d, c_d = device_put_process_local(t_h, rep), device_put_process_local(c_h, rep)
    n2, ac0 = device_put_process_local(np.int32(2), rep), device_put_process_local(np.int32(0), rep)

    n_before_g = len(PA._WINDOW_COMPILED)
    acc_g.run_window(tk_g, (x_d,), t_d, c_d, n2, ac0, antihermitian=False)
    acc_g.run_window(tk_g, (x_d,), t_d, c_d, n2, ac0, antihermitian=True)
    assert len(PA._WINDOW_COMPILED) - n_before_g == 1
    Z_g = np.einsum("tw,kmn,t->wkmn", c_h, x_h, np.exp(-0.3j * t_h))
    expected_g = Z_g + (Z_g - np.conj(np.swapaxes(Z_g, -1, -2))) / 2j
    assert _rel_err(acc_g.finalize(), expected_g) < 1e-13

    # (c) Unified _window_selector: 1 JIT across interval=False/True + exact sentinel behavior
    for weighted in (False, True):
        assert mpa_sigma._window_selector(weighted, False) is mpa_sigma._window_selector(weighted, True)
    explicit = np.array([[True, False, True]])
    np.testing.assert_array_equal(
        mpa_sigma._window_selector(False, False)(
            explicit, np.array([[-np.inf, 0.0, np.nan]]), None, np.array([-np.inf, np.inf])),
        explicit)
    np.testing.assert_array_equal(
        mpa_sigma._window_selector(False, True)(
            np.array([[True, True, True]]), np.array([[-np.inf, 0.3, 0.8]]), None, np.array([-np.inf, 0.5])),
        np.array([[False, True, False]]))


# ---------------------------------------------------------------------------
# 3. WFN-open NVRTC prewarm hook
# ---------------------------------------------------------------------------

def test_gw_jax_wfn_open_prewarm_hook(monkeypatch):
    import runtime
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setattr(runtime, "_enforce_required_ffi", lambda *a, **kw: None)
    from ffi import fft as ffi_fft
    from gw import gw_jax
    from gw.gw_config import ComputeMode

    mesh = _mesh2x2()
    calls = []
    monkeypatch.setattr(
        ffi_fft, "prewarm_gw_kgrid",
        lambda *a, **kw: calls.append((a, kw)),
        raising=False,
    )

    def _cfg(mode, *, bispinor=False, write_restart=True, ncond=4, nband=20,
             protected=None, zeta_nband=None):
        return SimpleNamespace(
            compute_mode=mode, bispinor=bispinor,
            write_restart_tensors=write_restart, ncond=ncond, nband=nband,
            number_bands_protected=protected, zeta_nband=zeta_nband)

    wfn = SimpleNamespace(kgrid=(4, 4, 4), nspinor=1, nelec=4)
    # Tangential + write_restart_tensors=True => minimax=True (W0 for BSE!) + tangential=True + m7=True
    gw_jax._prewarm_gw_kgrid(mesh, wfn, _cfg(ComputeMode.TANGENTIAL, write_restart=True))
    # Tangential + write_restart_tensors=False => minimax=False
    gw_jax._prewarm_gw_kgrid(mesh, wfn, _cfg(ComputeMode.TANGENTIAL, write_restart=False))
    # COHSEX => minimax=True, tangential=False, include_m7=False
    gw_jax._prewarm_gw_kgrid(mesh, wfn, _cfg(ComputeMode.COHSEX))
    # X_ONLY with equal windows (b3 == b4 == 8) => pair_variant = 2 | 16 = 18
    gw_jax._prewarm_gw_kgrid(mesh, wfn, _cfg(ComputeMode.X_ONLY, ncond=4, nband=8))
    # Bispinor equal windows => ns=4, pair_variant = 0 | 16 = 16
    gw_jax._prewarm_gw_kgrid(mesh, wfn, _cfg(ComputeMode.TANGENTIAL, bispinor=True, ncond=4, nband=8, write_restart=False))

    assert len(calls) == 5
    assert calls[0] == ((mesh, (4, 4, 4), 1), dict(pair_variant=17, minimax=True, tangential=True, include_m7=True))
    assert calls[1] == ((mesh, (4, 4, 4), 1), dict(pair_variant=17, minimax=False, tangential=True, include_m7=True))
    assert calls[2] == ((mesh, (4, 4, 4), 1), dict(pair_variant=17, minimax=True, tangential=False, include_m7=False))
    assert calls[3] == ((mesh, (4, 4, 4), 1), dict(pair_variant=18, minimax=False, tangential=False, include_m7=False))
    assert calls[4] == ((mesh, (4, 4, 4), 4), dict(pair_variant=16, minimax=False, tangential=True, include_m7=True))

    # Missing attribute is a clean no-op (pre-Lane-1 safety)
    monkeypatch.delattr(ffi_fft, "prewarm_gw_kgrid", raising=False)
    gw_jax._prewarm_gw_kgrid(mesh, wfn, _cfg(ComputeMode.TANGENTIAL))


# ---------------------------------------------------------------------------
# 4. Utility & WFN cold-compile kills
# ---------------------------------------------------------------------------

def test_device_index_zero_compiles(monkeypatch):
    from common import device_index as DI

    mesh = _mesh2x2()
    DI._device_index_cached.cache_clear()
    monkeypatch.setattr(jax, "jit", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected jax.jit")))
    a0 = DI.device_index(mesh, 0)
    a7 = DI.device_index(mesh, 7)
    assert a0 is DI.device_index(mesh, 0)
    assert a0.dtype == jnp.int32 and int(jax.device_get(a0)) == 0
    assert a7.dtype == jnp.int32 and int(jax.device_get(a7)) == 7


def test_contract_bands_cached_axis_prepare_and_finish():
    from common import contract_bands as CB

    mesh = _mesh2x2()
    p1 = CB._axis_project_kernel(mesh, (2, 4, 8, 1), ("x", "y"))
    p2 = CB._axis_project_kernel(mesh, (2, 4, 8, 1), ("x", "y"))
    assert p1.prepare is CB._prepare_axis_faces
    assert p2.prepare is CB._prepare_axis_faces
    assert p1._finish is p2._finish


def test_wfn_masked_insert_single_compile_and_no_terminal_overwrite():
    from common.collectives import device_put_process_local
    from common import wfn_transforms as WT

    mesh = _mesh2x2()
    nk_acc, nb_acc, ns, mu = 5, 10, 2, 8
    tk, tb = 2, 4
    out_Y = NamedSharding(mesh, P(None, None, None, "y"))
    out_X = NamedSharding(mesh, P(None, "x", None, None))
    meta = SimpleNamespace(mu_basis=object())  # bypass global cache to measure cleanly

    def _reshard(tile):
        return tile, jnp.transpose(tile, (0, 3, 1, 2))

    z_xy, _, ins_xy = WT._centroid_xy_kernels(_reshard, meta, mu, nb_acc, nk_acc, nk_acc, ns, out_X, out_Y)
    z_c, _, ins_c = WT._centroid_cand_kernels(_reshard, meta, mu, nb_acc, nk_acc, nk_acc, ns, out_Y)

    acc_y, acc_x = z_xy()
    acc_cy, _ = z_c()
    ref_y = np.zeros((nk_acc, nb_acc, ns, mu), np.complex128)
    rng = np.random.default_rng(1705)
    for b0 in range(0, nb_acc, tb):
        vb = min(tb, nb_acc - b0)
        for k0 in range(0, nk_acc, tk):
            vk = min(tk, nk_acc - k0)
            tile_h = rng.normal(size=(tk, tb, ns, mu)) + 1j * rng.normal(size=(tk, tb, ns, mu))
            ref_y[k0:k0 + vk, b0:b0 + vb] = tile_h[:vk, :vb]
            tile_d = device_put_process_local(tile_h, out_Y)
            acc_y, acc_x = ins_xy(acc_y, acc_x, tile_d, jnp.int32(k0), jnp.int32(b0), valid_k=vk, valid_b=vb)
            acc_cy, _ = ins_c(acc_cy, None, tile_d, jnp.int32(k0), jnp.int32(b0), valid_k=vk, valid_b=vb)

    assert _rel_err(acc_y, ref_y) == 0.0
    assert _rel_err(acc_x, ref_y.transpose(0, 3, 1, 2)) == 0.0
    assert _rel_err(acc_cy, ref_y) == 0.0

    # Verify _masked_insert_kb also handles tb > nb_acc cleanly
    acc_small = jnp.zeros((2, 2, 1, 4), jnp.complex128)
    tile_big = jnp.ones((2, 4, 1, 4), jnp.complex128) * 3.5
    got_s = WT._masked_insert_kb(acc_small, tile_big, jnp.int32(0), jnp.int32(0), jnp.int32(2), jnp.int32(2), b_axis=1)
    np.testing.assert_allclose(np.asarray(got_s), 3.5)


def test_vq_head_cols_unfold_scan_symmorphic_and_nonsymmorphic_parity():
    from common.collectives import device_put_process_local
    from gw.v_q_g_flat import _get_head_cols_unfold_jit
    from symmetry_maps import SymMaps, unfold_isdf_one_leg

    mesh = _mesh2x2()
    kgrid = (2, 2, 2)
    mu = 8
    n_cols = 6
    rng = np.random.default_rng(1706)

    # 2 spatial ops (identity + 90-deg rotation so IBZ is strictly smaller than full BZ)
    rot_z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    sym_mats = np.stack([np.eye(3, dtype=np.int64), rot_z, -np.eye(3, dtype=np.int64), -rot_z], axis=0)
    kgrid = (4, 4, 1)
    for nonsym in (False, True):
        # Fractional translation on non-identity ops (non-symmorphic like diamond Si)
        taus = np.zeros((4, 3), dtype=np.float64)
        if nonsym:
            taus[1] = [0.25, 0.25, 0.25]
            taus[2] = [0.5, 0.0, 0.25]
            taus[3] = [0.25, 0.5, 0.0]
        kpts = np.stack(np.meshgrid(*[np.arange(n) / n for n in kgrid], indexing="ij"), axis=-1).reshape(-1, 3)
        sym = SymMaps(SimpleNamespace(
            trs_holds=True, ntran=4, kgrid=np.array(kgrid), nkpts=len(kpts),
            kpoints=kpts, sym_matrices=sym_mats, translations=taus,
            shift=np.zeros(3), avec=np.eye(3), bvec=np.eye(3),
            alat=1.0, blat=1.0, nspinor=1,
        ))
        n_q_ibz = int(sym.q_irr_kgrid_int.shape[0])
        n_q_full = int(np.prod(kgrid))
        n_aug = int(sym.sym_mats_k.shape[0])
        sym_idx = np.asarray(sym.sym_idx_q, dtype=np.int32)
        sym_perm = np.stack([rng.permutation(mu).astype(np.int32) for _ in range(n_aug)], axis=0)
        L_table = rng.integers(-1, 2, size=(n_aug, mu, 3)).astype(np.float64)
        q_irr_frac = np.where(
            sym.q_irr_kgrid_int / np.array(kgrid) > 0.5 + 1e-12,
            sym.q_irr_kgrid_int / np.array(kgrid) - 1.0,
            sym.q_irr_kgrid_int / np.array(kgrid),
        )
        source_g_all = rng.integers(-2, 3, size=(n_q_ibz, 3, n_cols), dtype=np.int32)
        masked_h = rng.normal(size=(n_q_ibz, n_cols, mu)) + 1j * rng.normal(size=(n_q_ibz, n_cols, mu))
        sh = NamedSharding(mesh, P(None, None, "x"))
        masked_d = device_put_process_local(masked_h, sh)

        unfold_all = _get_head_cols_unfold_jit(
            mesh_xy=mesh, source_g_all=source_g_all, sym=sym,
            sym_idx=sym_idx, sym_perm=sym_perm, L_table=L_table,
            q_irr_frac=q_irr_frac, kgrid=kgrid)
        got = unfold_all(masked_d)
        # Verify rolled scan in HLO (while loop, not 6 unrolled unfold bodies)
        hlo = unfold_all.lower(masked_d).as_text()
        assert "while" in hlo, "expected lax.scan while loop in _get_head_cols_unfold_jit HLO"

        ref_cols = [
            unfold_isdf_one_leg(
                device_put_process_local(masked_h[:, j, :], NamedSharding(mesh, P(None, "x"))),
                source_gvec_components=source_g_all[:, :, j],
                sym=sym, sym_idx=sym_idx, sym_perm=sym_perm,
                L_table=L_table, q_irr_frac=q_irr_frac, kgrid=kgrid,
                mesh_xy=mesh, component_action="scalar",
            )
            for j in range(n_cols)
        ]
        ref = np.stack([np.asarray(jax.device_get(c)) for c in ref_cols], axis=1)
        assert got.shape == (n_q_full, n_cols, mu)
        assert _rel_err(got, ref) < 1e-14
