"""Consolidated LORRAX test suite: ``tests/unit/test_unit_cd.py``.

Covers: test_cd_config_gates, test_cd_kernels, test_cd_on_shell_derivative.
"""

# ==========================================================================
# Source: tests/test_cd_config_gates.py
# ==========================================================================
import warnings

import pytest

from gw.gw_config import read_lorrax_input

CD_DECK = """[cohsex]
sys_dim = 3
compute_mode = mpa
sigma_frequency_integration = contour_deformation
head_correction = off
linalg = local
use_band_extrapolation = false
"""


def test_cd_refuses_self_consistent_and_keeps_one_shot(tmp_path):
    deck = tmp_path / "cd.in"

    def read(text):
        deck.write_text(text)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)      # the self_consistent key is deprecated
            return read_lorrax_input(str(deck))
    for extra in ("qp_solver = self_consistent\n", "qp_solver = auto\nself_consistent = true\n"):
        with pytest.raises(NotImplementedError, match="GATE cd_self_consistent_unimplemented") as refusal:
            read(CD_DECK + extra)
        assert all(part in str(refusal.value) for part in ("got:", "want:", "why:")), refusal.value
    for extra in ("", "qp_solver = auto\n", "qp_solver = one_shot_dft\n"):
        assert read(CD_DECK + extra)["sigma_frequency_integration"] == "contour_deformation"
    pole = read("[cohsex]\nsys_dim = 3\ncompute_mode = mpa\nqp_solver = self_consistent\n")
    assert pole["sigma_frequency_integration"] == "pole_model"


# ==========================================================================
# Source: tests/test_cd_kernels.py
# ==========================================================================
import os
import subprocess
import sys
import textwrap


SCRIPT = textwrap.dedent(r'''
    import numpy as np, jax, jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.cd import laws
    from gw.cd.sigma import build_contraction_kernels, contract, carrier_band_blocks, pair_psi_slabs
    assert jax.device_count() == 4, jax.devices()
    mesh = Mesh(np.array(jax.devices()).reshape(2, 2), ("x", "y"))
    rng = np.random.default_rng(7)
    nk, n, L, m, s, nE, ndev = 6, 8, 5, 3, 2, 4, 4
    nq_pad, nq_loc = 8, 2
    eta, h = 0.25 / 13.6, 0.0625 / 13.6
    c = lambda *sh: rng.normal(size=sh) + 1j * rng.normal(size=sh)
    psi = c(nk, L, s, n) / 3
    enk = np.sort(rng.uniform(-0.3, 0.3, (nk, L)), axis=1)
    f = np.where(enk < 0, 1.0, 0.0); f[1, 2] = 0.4
    omega = rng.uniform(-0.25, 0.25, nE)
    kw = np.arange(nk)
    eps_own = enk[:, :m]
    KMQ = np.array([[(k - q) % nk for k in range(nk)] for q in range(nk)])
    qneg = np.array([(-q) % nk for q in range(nk)])
    KMQ_pad = np.concatenate([KMQ, KMQ[:2] * 0]); qneg_pad = np.concatenate([qneg, [0, 0]])
    qvalid = np.r_[np.ones(nk), np.zeros(nq_pad - nk)]
    u_all, w_all = np.array([0.01, 0.03, 0.2]), np.array([0.02, 0.05, 0.3])
    rep = NamedSharding(mesh, P())
    put = lambda a: jax.device_put(np.asarray(a), rep)
    psi_q, psi_nq = pair_psi_slabs(carrier_band_blocks(put(psi), mesh), mesh, rows_q=KMQ_pad[:, kw],
                                   rows_nq=KMQ_pad[qneg_pad][:, kw], l0=0, L=L, L_neg=L, block_bands=2)
    T = dict(psi_q=psi_q, psi_nq=psi_nq, psi_M=put(psi[:, :m]), KMQ=put(KMQ_pad.astype(np.int32)), kw=put(kw.astype(np.int32)),
             enk=put(enk), f=put(f), omega=put(omega), eps_own=put(eps_own), qneg=put(qneg_pad.astype(np.int32)),
             qvalid=put(qvalid), u_all=put(u_all), w_all=put(w_all))
    beta = tuple(float(b) for b in laws.BETA_RY)
    K = build_contraction_kernels(mesh, nk=nk, nq_loc=nq_loc, eta=eta, h_ry=h, beta=beta)
    nz = 4
    W = c(nz, nq_pad, n, n); dW = c(nz, nq_pad, n, n)            # pad rows 6, 7 are garbage on purpose
    qpar4 = NamedSharding(mesh, P(None, ("x", "y"))); qpar3 = NamedSharding(mesh, P(("x", "y")))
    Wd, dWd = jax.device_put(W, qpar4), jax.device_put(dW, qpar4)
    zeros = lambda *sh: put(np.zeros(sh, complex))
    def rows(q):
        r = KMQ[q][kw]
        rho = np.einsum("klsu,kmsu->kmlu", psi[r].conj(), psi[:, :m])
        return rho, omega[None, :, None] - enk[r][:, None, :], eps_own[:, :, None] - enk[r][:, None, :], f[r]
    con = lambda rho, op: np.asarray(contract(jnp.asarray(rho), jnp.asarray(op), nk))
    # real axis: two calls of two knots each (accumulation), knots 3..6; full band tables (every l on
    # both branches) are the dense contraction -- tests/test_cd_banded_residues.py pins the banded tables
    z = (np.arange(3, 3 + nz) * h) + 1j * eta
    acc, own = zeros(nE, nk, m, m), zeros(nk, m)
    full = put(np.broadcast_to(np.arange(L, dtype=np.int32), (nq_pad, nk, L)).copy())
    for a0 in (0, 2):
        acc, own = K.real(jax.device_put(W[a0:a0 + 2], qpar4), jax.device_put(dW[a0:a0 + 2], qpar4),
                          jnp.asarray(z[a0:a0 + 2]), jnp.int32(3 + a0), acc, own, T, (full, full), (False, True))
    ref, ref_o = 0, 0
    for q in range(nk):
        rho, x, xo, fq = rows(q)
        for iz in range(nz):
            a, d = con(rho, W[iz, q]), con(rho, dW[iz, q])
            at, dt = con(rho, W[iz, qneg[q]].T), con(rho, dW[iz, qneg[q]].T)
            ref = ref + np.asarray(laws.real_knot(3 + iz, z[iz], a, d, at, dt, x, fq, h))
            ref_o = ref_o + np.asarray(laws.real_knot(3 + iz, z[iz], a, d, at, dt, xo, fq, h, apply_fn=laws.own_apply))
    def err(mine, theirs):
        mine, theirs = np.asarray(mine), np.asarray(theirs)
        return float(np.abs(mine - theirs).max() / max(np.abs(theirs).max(), 1e-300))
    out = dict(real=err(acc, ref), real_own=err(own, ref_o))
    # imaginary axis: two calls
    u, w = np.array([0.01, 0.05, 0.1, 0.4]), np.array([0.02, 0.04, 0.1, 0.2])
    acc, own = zeros(nE, nk, m, m), zeros(nk, m)
    for a0 in (0, 2):
        acc, own = K.imag(jax.device_put(W[a0:a0 + 2], qpar4), put(u[a0:a0 + 2]), put(w[a0:a0 + 2]), acc, own, T)
    ref, ref_o = 0, 0
    for q in range(nk):
        rho, x, xo, fq = rows(q)
        for iz in range(nz):
            a = con(rho, W[iz, q])
            ref = ref + np.asarray(laws.imag_raw_node(a, u[iz], w[iz], x, fq, eta))
            ref_o = ref_o + np.asarray(laws.imag_raw_node(a, u[iz], w[iz], xo, fq, eta, apply_fn=laws.own_apply))
    out.update(imag=err(acc, ref), imag_own=err(own, ref_o))
    # anchor (knot 0) and Sigma_x
    acc, own = K.anchor(jax.device_put(W[0], qpar3), jax.device_put(dW[0], qpar3), zeros(nE, nk, m, m), zeros(nk, m), T)
    ref, ref_o = 0, 0
    for q in range(nk):
        rho, x, xo, fq = rows(q)
        a0, d0 = con(rho, W[0, q]), con(rho, dW[0, q])
        tot, cp, cm = laws.anchor_part(a0, d0, x, fq, eta, beta)
        ref = ref + np.asarray(tot - laws.anchor_subtraction(cp, cm, laws.imag_anchor_sums(u_all, w_all, x, fq, eta, beta)))
        tot, _, _ = laws.anchor_part(a0, d0, xo, fq, eta, beta, apply_fn=laws.own_apply)
        ref_o = ref_o + np.asarray(tot - laws.anchor_subtraction(cp, cm, laws.imag_anchor_sums(u_all, w_all, xo, fq, eta, beta), apply_fn=laws.own_apply))
    out.update(anchor=err(acc, ref), anchor_own=err(own, ref_o))
    sx = K.sigma_x(jax.device_put(W[1], qpar3), zeros(nk, m, m), T)
    sx = K.sigma_x(jax.device_put(W[1], qpar3), sx, T)               # twice: 2 x the one-call value
    ref = sum(np.einsum("kmnl,kl->kmn", con(rows(q)[0], W[1, q]), rows(q)[3]) for q in range(nk))
    out.update(sigma_x_twice=err(sx, 2 * ref))
    # dSigma/dE accumulators (dacc): each row m bound to its own omega entry d_idx[k, m] (gw.cd.sigma.derivative_x);
    # the dense reference is the *_dx laws with laws.row_apply.  acc and own are bitwise those without dacc.
    d_idx = rng.integers(0, nE, (nk, m)).astype(np.int32)
    Td = dict(T, d_idx=put(d_idx))
    xd_of = lambda x: np.take_along_axis(x, np.repeat(d_idx[:, :, None], x.shape[2], axis=2), axis=1)
    same = lambda a, b: all(np.array_equal(np.asarray(p), np.asarray(q)) for p, q in zip(a, b))
    dx = laws.imag_node_kernels_dx
    plain, deriv = (zeros(nE, nk, m, m), zeros(nk, m)), (zeros(nE, nk, m, m), zeros(nk, m), zeros(nk, m, m))
    for a0 in (0, 2):
        Wc, dWc = jax.device_put(W[a0:a0 + 2], qpar4), jax.device_put(dW[a0:a0 + 2], qpar4)
        plain = K.real(Wc, dWc, jnp.asarray(z[a0:a0 + 2]), jnp.int32(3 + a0), *plain, T, (full, full), (False, True))
        deriv = K.real(Wc, dWc, jnp.asarray(z[a0:a0 + 2]), jnp.int32(3 + a0), *deriv[:2], Td, (full, full), (False, True),
                       dacc=deriv[2])
    ref = 0
    for q in range(nk):
        rho, x, xo, fq = rows(q)
        for iz in range(nz):
            for A, D, neg in ((con(rho, W[iz, q]), con(rho, dW[iz, q]), False),
                              (con(rho, W[iz, qneg[q]].T), con(rho, dW[iz, qneg[q]].T), True)):
                sel = laws.real_knot_select(3 + iz, laws.hermite_branch_coefficients(xd_of(x), fq, h, neg, derivative=True))
                ref = ref + np.asarray(laws.row_apply(laws.real_knot_operators(z[iz], A, D), sel))
    out.update(real_dacc=err(deriv[2], ref), real_dacc_bitwise=float(not same(plain, deriv[:2])))
    plain, deriv = (zeros(nE, nk, m, m), zeros(nk, m)), (zeros(nE, nk, m, m), zeros(nk, m), zeros(nk, m, m))
    for a0 in (0, 2):
        Wc = jax.device_put(W[a0:a0 + 2], qpar4)
        plain = K.imag(Wc, put(u[a0:a0 + 2]), put(w[a0:a0 + 2]), *plain, T)
        deriv = K.imag(Wc, put(u[a0:a0 + 2]), put(w[a0:a0 + 2]), *deriv[:2], Td, dacc=deriv[2])
    ref = 0
    for q in range(nk):
        rho, x, xo, fq = rows(q)
        for iz in range(nz):
            ops, wts = laws.imag_node_terms(con(rho, W[iz, q]), u[iz], w[iz], xd_of(x), fq, eta, kernel=dx)
            ref = ref + np.asarray(laws.row_apply(ops, wts))
    out.update(imag_dacc=err(deriv[2], ref), imag_dacc_bitwise=float(not same(plain, deriv[:2])))
    W0, dW0 = jax.device_put(W[0], qpar3), jax.device_put(dW[0], qpar3)
    plain = K.anchor(W0, dW0, zeros(nE, nk, m, m), zeros(nk, m), T)
    deriv = K.anchor(W0, dW0, zeros(nE, nk, m, m), zeros(nk, m), Td, dacc=zeros(nk, m, m))
    ref = 0
    for q in range(nk):
        rho, x, xo, fq = rows(q)
        _, cp, cm = laws.anchor_part(con(rho, W[0, q]), con(rho, dW[0, q]), x, fq, eta, beta)
        xd = xd_of(x)
        ref = ref + np.asarray(laws.anchor_part_dx(cp, cm, xd, fq, eta, beta, apply_fn=laws.row_apply)
                               - laws.anchor_subtraction(cp, cm, laws.imag_anchor_sums(u_all, w_all, xd, fq, eta, beta,
                                                                                       kernel=dx), apply_fn=laws.row_apply))
    out.update(anchor_dacc=err(deriv[2], ref), anchor_dacc_bitwise=float(not same(plain, deriv[:2])))
    print("CDKERNELS", out)
    assert max(out.values()) < 1e-12, out
''')


def test_cd_kernels_match_dense_reference_on_four_cpu_devices():
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1",
               XLA_FLAGS=(os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4").strip())
    run = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0 and "CDKERNELS" in run.stdout, run.stdout[-3000:] + run.stderr[-3000:]


# ==========================================================================
# Source: tests/test_cd_on_shell_derivative.py
# ==========================================================================
import os
import subprocess
import sys
import textwrap

SCRIPT__cd_on_shell_derivative = textwrap.dedent(r'''
    import json, os, tempfile
    from types import SimpleNamespace
    import numpy as np, jax, jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.cd import sigma as cd
    from gw.ppm_sigma import OnShellRequest
    assert jax.device_count() == 4, jax.devices()
    mesh = Mesh(np.array(jax.devices()).reshape(2, 2), ("x", "y"))
    rng = np.random.default_rng(31)
    grid, nk, nb, s, n = (3, 2, 1), 6, 14, 2, 8
    c = lambda *sh: rng.normal(size=sh) + 1j * rng.normal(size=sh)
    q24 = lambda v: np.round(np.asarray(v) * 2.0 ** 24) / 2.0 ** 24
    enk = np.sort(rng.uniform(-0.5, 0.6, (nk, nb)), axis=1)
    enk[:, 5:] += 0.15                                                 # a gap above band 5
    enk = q24(enk)
    occ = (np.arange(nb)[None, :] < 5).astype(float) * np.ones((nk, 1))
    efermi = float(q24(0.5 * (enk[:, 4].max() + enk[:, 5].min())))
    psi = c(nk, nb, s, n) / 4
    face4 = NamedSharding(mesh, P(None, "x", None, "y")); face3 = NamedSharding(mesh, P(None, "x", "y"))
    A = c(nk, n, n) / 6
    Vq = np.einsum("qij,qkj->qik", A, A.conj()) + 0.3 * np.eye(n)[None]
    kq = np.array([[(np.ravel_multi_index(tuple((np.array(np.unravel_index(k, grid)) - np.array(np.unravel_index(q, grid))) % grid), grid))
                    for k in range(nk)] for q in range(nk)])
    sym = SimpleNamespace(q_irr_full_idx=np.arange(nk), kq_map=kq.T, irr_idx_k=np.arange(nk), sym_idx_k=np.zeros(nk, int),
                          sym_mats_k=np.zeros((2, 3, 3)), nk_red=nk)
    meta = SimpleNamespace(kgrid=grid, nkx=3, nky=2, nkz=1, nk_tot=nk, nspin=1, nspinor_wfnfile=2, b_id_4_chi_user=12,
                           mu_basis=SimpleNamespace(n_packed=n, n_logical=n, pack_operator=None))
    m0, m1 = 2, 6
    slices = SimpleNamespace(sigma=slice(m0, m1), sigma_sum=slice(0, 12), full=slice(0, nb), b0=0, b4_logical=12)
    wfns = SimpleNamespace(enk=jnp.asarray(enk), occ=jnp.asarray(occ), slices=slices,
                           psi_nmu=jax.device_put(psi, face4), green_parent=None)
    B = c(nk, n, n) / 40

    def fake_bank_chi0(wfns_, meta_, mesh_, z_ry, *, q_ids, mu_ry, rule_tolerance, slots, windows=None,
                       rule_capacity=None, rules_file=None, time_reversal=False, save_path=None, allow_partial=False,
                       band_windows=False, remote_margin_ry=None, print_fn=print):
        face4 = NamedSharding(mesh_, P(None, None, "x", "y"))

        def chi(points):
            z = np.asarray(points, np.complex128).ravel()[:, None, None, None]
            return jax.device_put(B[None] / (z - 0.9) - np.conj(np.swapaxes(B, 1, 2))[None] / (z + 0.9), face4)
        return chi, dict(source="analytic test chi0", points=int(np.asarray(z_ry).size), windows=len(windows or []),
                         rule_groups=[dict(sampled_error=0.0)], rule_nodes=0, rule_tolerance=float(rule_tolerance),
                         band_windows=None)
    cd.bank_chi0 = fake_bank_chi0

    # The request: pair = each window state's own energy (from E_F); E +- dE for two dE as further tables.
    pair = enk[:, m0:m1] - efermi
    assert np.array_equal((pair + efermi), enk[:, m0:m1]), "E_F round trip must be exact (x = 0 terms)"
    steps = (1e-4, 1e-6, 1e-8)
    tables = [pair] + [pair + sgn * d for d in steps for sgn in (1.0, -1.0)]
    names = ("pair", "p4", "m4", "p6", "m6", "p8", "m8")
    freqs, index = np.unique(np.stack(tables), return_inverse=True)
    request = OnShellRequest(tables_ry=np.stack(tables), names=names, aliases={k: i for i, k in enumerate(names)},
                             parent_ry=np.stack(tables), frequencies_ry=freqs,
                             parent_index=np.asarray(index, np.int32).reshape(np.stack(tables).shape),
                             covered_kn=np.ones(pair.shape, bool), omega_range_ev=(-10.0, 10.0))

    def run(band_tile, knot_chunk):
        d = tempfile.mkdtemp()
        handle = dict(V_q=jax.device_put(Vq, face3), imaginary_nodes=6, knot_step_ev=0.5, residue_reach_ev="auto",
                      knot_chunk=knot_chunk, band_tile=band_tile, run_dir=d)
        res = cd.compute_sigma_c_cd_omega_grid(wfns, handle, meta, mesh, sym=sym, config=None,
                                               omega_grid_ry=request.frequencies_ry, efermi_ry=efermi,
                                               regularization_width_ry=0.02, print_fn=lambda *a: None, run_dir=d,
                                               on_shell_request=request)
        slots = np.asarray(res.sigma_c_kij.slots).sum(axis=-1)[:, :, :m1 - m0]      # [n_slot, nk, nb]
        npz = np.load(os.path.join(d, "cd_sigma_own_energy.npz"))
        return slots, npz
    slots, npz = run(0, 0)
    deriv = slots[request.slot("derivative")]
    np.testing.assert_array_equal(npz["dsigma_c_domega_pair"], deriv)
    np.testing.assert_allclose(npz["omega_pair_ry"] - npz["mu_ry"], pair, rtol=0, atol=0)
    out = dict(max_abs_derivative=float(np.abs(deriv).max()))
    for d_, p, m in ((1e-4, "p4", "m4"), (1e-6, "p6", "m6"), (1e-8, "p8", "m8")):
        fd = (slots[request.slot(p)] - slots[request.slot(m)]) / (2.0 * d_)
        out[f"max_abs_vs_fd_{d_:g}"] = float(np.abs(deriv - fd).max())
        out[f"max_rel_vs_fd_{d_:g}"] = float(np.abs(deriv - fd).max() / np.abs(deriv).max())
    tiled, _ = run(3, 1)
    out["tiles_rel"] = float(np.abs(tiled[-1] - deriv).max() / np.abs(deriv).max())
    print("CDDERIV", json.dumps(out))
    # Sigma_CD is C1 (Hermite knots, the x = 0 branch switch), so the central difference converges as O(dE)
    for d_, tol in ((1e-4, 1e-3), (1e-6, 1e-5), (1e-8, 1e-6)):
        assert out[f"max_rel_vs_fd_{d_:g}"] < tol, (d_, out)
    assert out["tiles_rel"] <= 1e-13, out
''')


def test_cd_on_shell_derivative_is_the_derivative_of_the_cd_sigma():
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1",
               XLA_FLAGS=(os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4").strip())
    run = subprocess.run([sys.executable, "-c", SCRIPT__cd_on_shell_derivative], env=env, capture_output=True, text=True, timeout=1500)
    print(run.stdout[-1500:])
    assert run.returncode == 0 and "CDDERIV" in run.stdout, run.stdout[-4000:] + run.stderr[-4000:]


SCRIPT__cd_face_vs_local_parity = textwrap.dedent(r'''
    import importlib, os, tempfile
    from types import SimpleNamespace
    import numpy as np, jax, jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.cd import sigma as cd
    from gw.ppm_sigma import OnShellRequest

    assert jax.device_count() == 4, jax.devices()
    # Exercise real 2D face-sharded LU on CPU virtual devices (no ScaLAPACK needed).
    from lxkit import memory
    memory.set_budget(1 << 30)
    resolve = importlib.import_module("distrib_la.resolve")
    resolve._DISTRIBUTED_DEFAULT[("solve_lu", "cpu")] = "native2d"

    mesh = Mesh(np.array(jax.devices()).reshape(2, 2), ("x", "y"))
    rng = np.random.default_rng(77)
    grid, nk, nb, s, n = (2, 2, 1), 4, 10, 1, 8
    c = lambda *sh: rng.normal(size=sh) + 1j * rng.normal(size=sh)
    enk = np.sort(rng.uniform(-0.4, 0.5, (nk, nb)), axis=1)
    enk[:, 4:] += 0.15
    occ = (np.arange(nb)[None, :] < 4).astype(float) * np.ones((nk, 1))
    efermi = float(0.5 * (enk[:, 3].max() + enk[:, 4].min()))
    psi = c(nk, nb, s, n) / 4
    face4 = NamedSharding(mesh, P(None, "x", None, "y"))
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    A = c(nk, n, n) / 6
    Vq = np.einsum("qij,qkj->qik", A, A.conj()) + 0.35 * np.eye(n)[None]
    kq = np.array([[np.ravel_multi_index(tuple((np.array(np.unravel_index(k, grid)) - np.array(np.unravel_index(q, grid))) % grid), grid)
                    for k in range(nk)] for q in range(nk)])
    sym = SimpleNamespace(q_irr_full_idx=np.arange(nk), kq_map=kq.T, irr_idx_k=np.arange(nk), sym_idx_k=np.zeros(nk, int),
                          sym_mats_k=np.zeros((2, 3, 3)), nk_red=nk)
    meta = SimpleNamespace(kgrid=grid, nkx=2, nky=2, nkz=1, nk_tot=nk, nspin=1, nspinor_wfnfile=1, b_id_4_chi_user=8,
                           mu_basis=SimpleNamespace(n_packed=n, n_logical=n, pack_operator=None))
    m0, m1 = 2, 6
    slices = SimpleNamespace(sigma=slice(m0, m1), sigma_sum=slice(0, 8), full=slice(0, nb), b0=0, b4_logical=8)
    wfns = SimpleNamespace(enk=jnp.asarray(enk), occ=jnp.asarray(occ), slices=slices,
                           psi_nmu=jax.device_put(psi, face4), green_parent=None)
    B = c(nk, n, n) / 35

    def fake_bank_chi0(wfns_, meta_, mesh_, z_ry, *, q_ids, mu_ry, rule_tolerance, slots, windows=None,
                       rule_capacity=None, rules_file=None, time_reversal=False, save_path=None, allow_partial=False,
                       band_windows=False, remote_margin_ry=None, print_fn=print):
        f4 = NamedSharding(mesh_, P(None, None, "x", "y"))
        def chi(points):
            z = np.asarray(points, np.complex128).ravel()[:, None, None, None]
            return jax.device_put(B[None] / (z - 0.85) - np.conj(np.swapaxes(B, 1, 2))[None] / (z + 0.85), f4)
        return chi, dict(source="analytic test chi0", points=int(np.asarray(z_ry).size), windows=len(windows or []),
                         rule_groups=[dict(sampled_error=0.0)], rule_nodes=0, rule_tolerance=float(rule_tolerance),
                         band_windows=None)
    cd.bank_chi0 = fake_bank_chi0

    pair = enk[:, m0:m1] - efermi
    freqs, index = np.unique(pair, return_inverse=True)
    request = OnShellRequest(tables_ry=pair[None], names=("pair",), aliases={"pair": 0},
                             parent_ry=pair[None], frequencies_ry=freqs,
                             parent_index=np.asarray(index, np.int32).reshape((1,) + pair.shape),
                             covered_kn=np.ones(pair.shape, bool), omega_range_ev=(-8.0, 8.0))

    def run_layout(dyson_layout):
        d = tempfile.mkdtemp()
        handle = dict(V_q=jax.device_put(Vq, face3), imaginary_nodes=6, knot_step_ev=0.5,
                      residue_reach_ev="auto", knot_chunk=2, band_tile=3,
                      dyson_layout=dyson_layout, run_dir=d)
        res = cd.compute_sigma_c_cd_omega_grid(
            wfns, handle, meta, mesh, sym=sym, config=None,
            omega_grid_ry=request.frequencies_ry, efermi_ry=efermi,
            regularization_width_ry=0.02, print_fn=lambda *a: None, run_dir=d,
            on_shell_request=request)
        npz = np.load(os.path.join(d, "cd_sigma_own_energy.npz"))
        return np.asarray(res.sigma_c_kij.slots), np.asarray(npz["dsigma_c_domega_pair"])

    seen_face_plans = []
    real_build_face = cd.build_dyson_kernels_face

    def spy_build_face(*args, **kwargs):
        pair, val = real_build_face(*args, **kwargs)
        seen_face_plans.append((kwargs.get("backend"), kwargs.get("batched_route"), pair.lu_plan))
        return pair, val

    cd.build_dyson_kernels_face = spy_build_face

    slots_loc, deriv_loc = run_layout("local")
    assert not seen_face_plans
    slots_face, deriv_face = run_layout("face")
    assert len(seen_face_plans) == 1
    req_backend, req_route, lu_plan = seen_face_plans[0]
    assert req_backend == "distributed" and req_route == "auto", (req_backend, req_route)
    assert lu_plan.backend == "native2d", f"expected distributed native2d LU, got {lu_plan.backend!r}"
    actual_route = lu_plan.route_for((nk * 2, n, n), np.complex128)
    assert actual_route == "backend_batched", f"expected backend_batched (not batch_reshard), got {actual_route!r}"
    diff_c = float(np.max(np.abs(slots_face - slots_loc)))
    diff_d = float(np.max(np.abs(deriv_face - deriv_loc)))
    assert diff_c < 1e-12, f"CD face vs local Sigma_c mismatch: {diff_c}"
    assert diff_d < 1e-12, f"CD face vs local dSigma/dw mismatch: {diff_d}"
    print(f"CD_FACE_PARITY_PASS backend={lu_plan.backend} route={actual_route} diff_c={diff_c:.3e} diff_d={diff_d:.3e}")
''')


def test_cd_face_dyson_matches_local_on_four_cpu_devices():
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1",
               XLA_FLAGS=(os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4").strip())
    run = subprocess.run([sys.executable, "-c", SCRIPT__cd_face_vs_local_parity],
                         env=env, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0 and "CD_FACE_PARITY_PASS" in run.stdout, run.stdout[-3000:] + run.stderr[-3000:]
