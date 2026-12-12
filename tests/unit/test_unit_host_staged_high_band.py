"""Host-staged route for the high-band completion and the mode-resolved GN fit (K5).

The host-staged screening route solves the Dyson equation one q at a time
(Tier 2, ``w_isdf.solve_w(V_q=None, v_slice_fn=...)``) and fits the PPM in the
same 1-q loop.  The completion's operand B_H(q, z) is supplied per q
(``screening._high_band_slice_fn`` -> ``screening_sternheimer.bare_operand_1q``)
and the mode-resolved fit accumulates one q row at a time
(``ppm_modes.GNModeFitAccumulator``).  These tests pin both pieces to the
resident forms they replace.  CPU (4 emulated devices, 2x2 mesh), seconds.
"""
from __future__ import annotations

import numpy as np
import pytest
from types import SimpleNamespace as NS



def _paired_chi(rho, gaps, u):
    """TRS-paired response -sum_t rho_t rho_t^H 2 Delta_t / (Delta_t^2 + u^2) (D x D)
    (the fixture of tests/unit/test_unit_high_band_screening.py)."""
    w = 2.0 * gaps / (gaps ** 2 + u ** 2)
    return -(rho * w[None, :]) @ rho.conj().T


def _toy(seed=7, n_q=3, D=48, m_log=10, m_pad=12, n_high=60, n_low=14):
    rng = np.random.default_rng(seed)
    qs = []
    for iq in range(n_q):
        Z = np.zeros((D, m_pad), complex)
        Z[:, :m_log] = (rng.normal(size=(D, m_log)) + 1j * rng.normal(size=(D, m_log))) / np.sqrt(D)
        v = rng.uniform(0.3, 3.0, size=D)
        if iq == 0:
            v[0] = 0.0
        rho_h = (rng.normal(size=(D, n_high)) + 1j * rng.normal(size=(D, n_high))) / np.sqrt(D)
        gap_h = rng.uniform(1.5, 12.0, size=n_high)
        c_l = np.zeros((m_pad, n_low), complex)
        c_l[:m_log] = (rng.normal(size=(m_log, n_low)) + 1j * rng.normal(size=(m_log, n_low)))
        gap_l = rng.uniform(0.4, 1.5, size=n_low)
        qs.append(dict(Z=Z, v=v, rho_h=rho_h, gap_h=gap_h, c_l=c_l, gap_l=gap_l, m_log=m_log))
    return qs


def test_host_staged_operand_and_tier2_dyson_match_resident(cpu_mesh_2x2):
    """B_H(q) per q == the resident stacked operand's row q (bitwise); the Tier-2 1-q Dyson
    fed by the per-q provider == the resident batched Dyson on B_H (1e-12).

    What would make this fail: the per-q correction differing from the resident
    loop's (another field row, another z, another tolerance), the fixed-q
    projection not being row-separable as used, the provider handing the Dyson
    the BARE row instead of B_H (the completion silently dropped on the
    host-staged route: rel ~1e-1 here), or a q-row misalignment between the
    provider and chi0."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common import collectives
    from common.collectives import device_put_process_local
    from gw import screening, screening_sternheimer as ss
    from gw.w_isdf import _w_solve_pref_scalar, solve_w

    mesh = cpu_mesh_2x2
    qs = _toy(seed=3)
    n_q, u = len(qs), 0.73
    meta = NS(n_rmu=qs[0]["m_log"], nk_tot=n_q, kgrid=(n_q, 1, 1), nspin=1, nspinor=1,
              nspinor_wfnfile=1)
    pref = _w_solve_pref_scalar(meta)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    V = np.stack([(q["Z"].conj().T * q["v"]) @ q["Z"] for q in qs])
    chi_h = [_paired_chi(q["rho_h"], q["gap_h"], u) for q in qs]
    chi0_raw = np.stack([_paired_chi(q["c_l"], q["gap_l"], u) for q in qs]) / pref
    fields = [dict(sqrt_v=np.sqrt(q["v"]),
                   F=device_put_process_local(np.sqrt(q["v"])[:, None] * q["Z"], rep))
              for q in qs]
    hb = dict(fields=fields, policy=NS(project_fixed_q=lambda x, idx: (x, None)),
              apply_chi=lambda iq, z, phi: jax.numpy.asarray(chi_h[iq]) @ phi,
              tol=1e-11, outer_max_iter=200, stats=[], v_gated_all=True)
    V_dev = device_put_process_local(V, face)
    B_H = np.asarray(ss.bare_operand(V_dev, hb, omega_ry=1j * u, q_full_idx=np.arange(n_q),
                                     role="r"))
    rows = [np.asarray(ss.bare_operand_1q(device_put_process_local(V[q:q + 1], face), hb, q,
                                          omega_ry=1j * u, q_full_idx=np.arange(n_q),
                                          role="h"))[0] for q in range(n_q)]
    assert all(np.array_equal(rows[q], B_H[q]) for q in range(n_q))

    W_res = np.asarray(solve_w(device_put_process_local(B_H, face),
                               device_put_process_local(chi0_raw, face), meta, mesh,
                               dyson_solver="local"))
    V_spill = collectives.spill_to_q_host(device_put_process_local(V, face), delete=False)
    chi_spill = collectives.spill_to_q_host(device_put_process_local(chi0_raw, face),
                                            delete=False)
    fn = screening._high_band_slice_fn(hb, None, V_spill, sym=NS(q_irr_full_idx=np.arange(n_q)),
                                       use_ibz=True, omega_ry=1j * u, role="h")
    W_hs = solve_w(None, chi_spill, meta, mesh, dyson_solver="local", v_slice_fn=fn,
                   host_staged_tier=2)
    W_hs = np.asarray(collectives.restore_any_host_spill(W_hs, consume=True))
    W_bare = np.asarray(solve_w(V_dev, device_put_process_local(chi0_raw, face), meta, mesh,
                                dyson_solver="local"))
    err = float(np.linalg.norm(W_hs - W_res) / np.linalg.norm(W_res))
    miss = float(np.linalg.norm(W_bare - W_res) / np.linalg.norm(W_res))
    print(f"K5 host-staged B_H rows bitwise; Tier-2 W vs resident {err:.1e} "
          f"(bare-V W differs by {miss:.1e})")
    assert err < 1e-12 and miss > 1e-3


def test_mode_accumulator_is_fit_gn_modes_row_by_row():
    """GNModeFitAccumulator (rows in any order) == fit_gn_modes on the stack, bit for bit.

    What would make this fail: the per-row split reordering a host operation,
    a census tally keyed to the arrival order, or a row stored at the wrong q."""
    from gw.ppm_modes import GNModeFitAccumulator, fit_gn_modes
    rng = np.random.default_rng(5)
    nq, n_pad, n_log, wp = 4, 12, 10, 1.3

    def herm_psd(k):
        X = rng.normal(size=(n_log, k)) + 1j * rng.normal(size=(n_log, k))
        return X @ X.conj().T

    W0, Wp, V = (np.zeros((nq, n_pad, n_pad), complex) for _ in range(3))
    for q in range(nq):
        Vq = herm_psd(n_log) + np.eye(n_log)
        A = 0.6 * herm_psd(n_log)                      # -W_c(0)
        B = 0.5 * A + 0.05 * herm_psd(n_log)           # -W_c(i w_p), mostly below A
        V[q, :n_log, :n_log] = Vq
        W0[q, :n_log, :n_log] = Vq - A
        Wp[q, :n_log, :n_log] = Vq - B
    mask = np.arange(n_pad) < n_log
    stars = np.array([1, 6, 12, 8])
    ref = fit_gn_modes(W0, Wp, wp, V_q=V, active_mask=mask, full_rows=np.array([0, 3, 7, 9]),
                       q_star=stars)
    acc = GNModeFitAccumulator(nq, n_pad, wp, active_mask=mask,
                               full_rows=np.array([0, 3, 7, 9]), q_star=stars)
    for q in (2, 0, 3, 1):
        acc.add_row(q, W0[q], Wp[q], V_row=V[q])
    got = acc.finish()
    for name in ("omega", "u", "K", "lam", "full_rows"):
        a, b = getattr(got, name), getattr(ref, name)
        assert np.array_equal(a, b, equal_nan=True), name
    assert got.census["counts"] == ref.census["counts"]
    assert got.census["per_q"] == ref.census["per_q"]
    with pytest.raises(ValueError, match="never fitted"):
        GNModeFitAccumulator(nq, n_pad, wp, active_mask=mask).finish()
