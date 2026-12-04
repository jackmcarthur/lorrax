"""Wave 4 Worker A regression tests (BSE matvec, ring comm, export, densify, V(q), W ladder/chain, absorption):
- Zero jax.jit(lambda ...) across all 9 owned BSE modules & zero reduction_lint hits in src/bse/
- bse_stack_matvec: factored _exchange_U collectives & RPA/BSE/pair parity
- bse_ring_comm: fused physical V (4->1), fused RPA (X+Y), k-summed _encode_V_density & snapshot, peeled rings
- bsemat_export: cached _sjit micro-ops, ppermute transpose_xy hermitization (0 all-gather), fused _frob_sq_op
- bse_densify: ppermute _hermitize_xy_op (0 all-gather), cached _add_rank_lr across signs & _LR_CONVERT_CACHE
- vq_interp: ppermute _hermitize_face3_fn (0 all-gather), hoisted _vq_relF_chunk / _xhx_acc / _concat_axis0_fn
- w_ladder: dyson_close_tile 2-permute HLO (down from 3) & exact parity, _reshard / _eye_sharded
- bse_w_exact: fused build_finite_q_data (physical + folded) across q without per-q slice recompiles
- w_omega_chain: donated V_stack in-place update & fused zero-padded eval_w_omega_chain across m_use sweep
- absorption_common: cached multi-block exciton_dipoles_distributed, ordered_psum spectrum, exact-reduce noeh
"""
from __future__ import annotations

import ast
import os
import re
from pathlib import Path

import runtime
from runtime.source_closure import ensure_source_closure
ensure_source_closure()

_STACK = (runtime.initialize_communicator_stack()
          if int(os.environ.get("SLURM_NTASKS", "1")) > 1 else None)

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
OWNED_FILES = (
    "src/bse/bse_stack_matvec.py",
    "src/bse/bse_ring_comm.py",
    "src/bse/bse_densify.py",
    "src/bse/bsemat_export.py",
    "src/bse/bse_w_exact.py",
    "src/bse/vq_interp.py",
    "src/bse/w_ladder.py",
    "src/bse/w_omega_chain.py",
    "src/bse/absorption_common.py",
)


def _mesh_2x2() -> Mesh:
    if _STACK is not None:
        return _STACK.mesh
    if jax.device_count() < 4:
        pytest.skip("requires 4 devices for 2x2 mesh tests")
    return Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _put(mesh: Mesh, arr: np.ndarray, spec: P):
    from common.collectives import device_put_process_local
    a = np.asarray(arr)
    return device_put_process_local(np.ascontiguousarray(a) if a.ndim else a,
                                    NamedSharding(mesh, spec))


def _gather(arr) -> np.ndarray:
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _cgrand(rng, shape, scale=0.25):
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) * scale


def _synthetic_bse_fixture(seed: int, *, ns: int = 2, kgrid=(2, 2, 1), nc: int = 4, nv: int = 4, mu: int = 8):
    rng = np.random.default_rng(seed)
    nkx, nky, nkz = kgrid
    nk = nkx * nky * nkz
    psi_c = _cgrand(rng, (nk, nc, ns, mu))
    psi_v = _cgrand(rng, (nk, nv, ns, mu))
    eps_v = -1.2 - 0.15 * rng.uniform(size=(nk, nv))
    eps_c = 0.8 + 0.25 * rng.uniform(size=(nk, nc))
    V_raw = _cgrand(rng, (mu, mu))
    V_q0 = 0.5 * (V_raw + V_raw.conj().T)
    V_q_full = np.empty((mu, mu, nkx, nky, nkz), dtype=np.complex128)
    for ix in range(nkx):
        for iy in range(nky):
            for iz in range(nkz):
                m = _cgrand(rng, (mu, mu))
                V_q_full[:, :, ix, iy, iz] = 0.5 * (m + m.conj().T)
    V_q_full[:, :, 0, 0, 0] = V_q0
    W_q = _cgrand(rng, (mu, mu, nkx, nky, nkz), scale=0.1)
    W_R = np.fft.ifftn(W_q, axes=(2, 3, 4), norm="ortho")
    M = np.einsum("kcsm,kvsm->kcvm", psi_c.conj(), psi_v)
    return dict(
        kgrid=kgrid, nkx=nkx, nky=nky, nkz=nkz, nk=nk, nc=nc, nv=nv, ns=ns, mu=mu,
        psi_c=psi_c, psi_v=psi_v, eps_c=eps_c, eps_v=eps_v,
        V_q0=V_q0, V_q_full=V_q_full, W_q=W_q, W_R=W_R, M=M,
    )


def _place_bse_fixture(f: dict, mesh: Mesh) -> dict:
    from bse.bse_ring_comm import make_bse_shardings
    sh = make_bse_shardings(mesh)
    return dict(
        nkx=f["nkx"], nky=f["nky"], nkz=f["nkz"],
        n_cond=f["nc"], n_val=f["nv"], n_cond_pad=f["nc"], n_val_pad=f["nv"],
        n_rmu=f["mu"], n_rmu_pad=f["mu"],
        psi_c_X=_put(mesh, f["psi_c"], sh.psi_x.spec),
        psi_c_Y=_put(mesh, f["psi_c"], sh.psi_y.spec),
        psi_v_X=_put(mesh, f["psi_v"], sh.psi_x.spec),
        psi_v_Y=_put(mesh, f["psi_v"], sh.psi_y.spec),
        eps_c=_put(mesh, f["eps_c"], sh.eps.spec),
        eps_v=_put(mesh, f["eps_v"], sh.eps.spec),
        V_q0=_put(mesh, f["V_q0"], sh.V.spec),
        V_q_full=_put(mesh, f["V_q_full"], sh.W.spec),
        W_q=_put(mesh, f["W_q"], sh.W.spec),
        W_R=_put(mesh, f["W_R"], sh.W.spec),
        M=_put(mesh, f["M"], sh.M.spec),
    )


def test_zero_jit_lambda_and_zero_bse_reduction_lint():
    """All 9 owned modules have 0 jax.jit(lambda ...) and 0 reduction_lint violations in src/bse/."""
    import sys
    jit_lambdas = []
    for rel in OWNED_FILES:
        tree = ast.parse((ROOT / rel).read_text(), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                is_jit = ((isinstance(fn, ast.Attribute) and fn.attr == "jit")
                          or (isinstance(fn, ast.Name) and fn.id == "jit"))
                if is_jit and node.args and isinstance(node.args[0], ast.Lambda):
                    jit_lambdas.append(f"{rel}:{node.lineno}")
    assert not jit_lambdas, f"Found jax.jit(lambda ...): {jit_lambdas}"

    sys.path.insert(0, str(ROOT / "tools" / "lint"))
    import test_reduction_lint as rl
    bse_hits = [h for p in sorted((ROOT / "src" / "bse").glob("*.py"))
                for h in rl._raw_reductions(p)]
    assert not bse_hits, f"Remaining reduction_lint hits in src/bse: {bse_hits}"


@pytest.mark.parametrize("ns", [1, 2])
def test_bse_stack_matvec_factored_exchange_and_occupations_parity(ns):
    """Factored _exchange_U and single-cast occupations match dense reference for RPA, BSE, and pair."""
    from bse.bse_ring_comm import make_bse_shardings
    from bse.bse_stack_matvec import build_bse_stack_matvec, build_bse_stack_pair_matvec
    from bse.bse_preconditioner import exchange_spin_weight
    from ffi import fft as F

    mesh = _mesh_2x2()
    sh = make_bse_shardings(mesh)
    f = _synthetic_bse_fixture(101 + ns, ns=ns)
    d = _place_bse_fixture(f, mesh)
    rng = np.random.default_rng(202 + ns)
    X_np = _cgrand(rng, (3, f["nc"], f["nv"], f["nk"]))
    X_dev = _put(mesh, X_np, sh.X.spec)
    w_np = rng.uniform(0.4, 1.0, size=(f["nc"], f["nv"], f["nk"]))
    w_dev = _put(mesh, w_np, P("x", "y", None))
    wx = exchange_spin_weight(ns, "singlet")
    de = f["eps_c"].T[None, :, None, :] - f["eps_v"].T[None, None, :, :]

    def ref_V(x, xb=None, s=None):
        S = np.einsum("kcvN,bcvk->bN", f["M"].conj(), x)
        if xb is not None:
            S = S + s[:, None] * np.einsum("kcvN,bcvk->bN", f["M"], xb)
        U = (S * (wx / np.sqrt(f["nk"]))) @ f["V_q0"].T
        return np.einsum("kcvM,bM->bcvk", f["M"], U) / np.sqrt(f["nk"])

    def ref_W_A(x):
        T = np.einsum("kctM,kvsN,bcvk->bMNtsk", f["psi_c"], f["psi_v"].conj(), x)
        T3 = T.reshape(x.shape[0], f["mu"], f["mu"], ns, ns, *f["kgrid"])
        U3 = np.fft.fftn(np.fft.ifftn(T3, axes=(5, 6, 7), norm="ortho")
                         * f["W_R"][None, :, :, None, None], axes=(5, 6, 7), norm="ortho")
        U = U3.reshape(T.shape)
        return np.einsum("kctM,kvsN,bMNtsk->bcvk", f["psi_c"].conj(), f["psi_v"], U) / np.sqrt(f["nk"])

    def ref_W_B(xb):
        T = np.einsum("kvtM,kcsN,bcvk->bMNtsk", f["psi_v"], f["psi_c"].conj(), xb)
        T3 = T.reshape(xb.shape[0], f["mu"], f["mu"], ns, ns, *f["kgrid"])
        U3 = np.fft.fftn(np.fft.ifftn(T3, axes=(5, 6, 7), norm="ortho")
                         * f["W_R"][None, :, :, None, None], axes=(5, 6, 7), norm="ortho")
        U = U3.reshape(T.shape)
        return np.einsum("kctM,kvsN,bMNtsk->bcvk", f["psi_c"].conj(), f["psi_v"], U) / np.sqrt(f["nk"])

    ops = (d["psi_c_X"], d["psi_c_Y"], d["psi_v_X"], d["psi_v_Y"],
           d["eps_c"], d["eps_v"], d["W_R"], d["V_q0"], d["M"])

    with F.xla_reference():
        rpa = build_bse_stack_matvec(mesh, *f["kgrid"], kernel="rpa")
        got_rpa = _gather(rpa(X_dev, *ops))
        np.testing.assert_allclose(got_rpa, de * X_np + ref_V(X_np), atol=1e-12, rtol=1e-12)

        bse_occ = build_bse_stack_matvec(mesh, *f["kgrid"], kernel="bse", occupations=True)
        got_bse = _gather(bse_occ(X_dev, *ops, w_dev))
        Xw = w_np[None] * X_np
        expected_bse = de * X_np + w_np[None] * (ref_V(Xw) - ref_W_A(Xw))
        np.testing.assert_allclose(got_bse, expected_bse, atol=1e-12, rtol=1e-12)

        pair_occ = build_bse_stack_pair_matvec(mesh, *f["kgrid"], kernel="bse", occupations=True)
        s_np = np.array([1.0, -1.0, 1.0], dtype=np.complex128)
        s_dev = _put(mesh, s_np, P())
        got_pair = _gather(pair_occ(X_dev, s_dev, *ops, w_dev))
        Xwc = Xw.conj()
        expected_pair = de * X_np + w_np[None] * (
            ref_V(Xw, Xwc, s_np) - (ref_W_A(Xw) + s_np[:, None, None, None] * ref_W_B(Xwc))
        )
        np.testing.assert_allclose(got_pair, expected_pair, atol=1e-12, rtol=1e-12)


def test_bse_ring_comm_fused_physical_rpa_and_snapshot_parity():
    """Fused physical V (4->1), fused RPA (X+Y), peeled rings, and k-summed snapshot match dense ref."""
    from bse.bse_ring_comm import (
        build_bse_ring_matvec_full,
        build_density_snapshot_operator,
        make_bse_shardings,
    )
    from bse.bse_w_exact import build_finite_q_data
    from bse.bse_gmres import ladder_matvec_operands
    from bse.bse_preconditioner import exchange_spin_weight
    from ffi import fft as F

    mesh = _mesh_2x2()
    sh = make_bse_shardings(mesh)
    f = _synthetic_bse_fixture(303, ns=2)
    d = _place_bse_fixture(f, mesh)
    rng = np.random.default_rng(404)
    X_np = _cgrand(rng, (2, f["nc"], f["nv"], f["nk"]))
    Y_np = _cgrand(rng, (2, f["nc"], f["nv"], f["nk"]))
    XY_dev = _put(mesh, np.stack([X_np, Y_np], axis=0), sh.X_full.spec)
    wx = exchange_spin_weight(f["ns"], "singlet")

    # 1. Folded RPA matvec: fused apply_V_ring_only(X + Y)
    rpa = build_bse_ring_matvec_full(mesh, *f["kgrid"], include_W=False, screening=True)
    got_rpa = _gather(rpa(
        XY_dev, d["psi_c_X"], d["psi_c_Y"], d["psi_v_X"], d["psi_v_Y"],
        d["eps_c"], d["eps_v"], d["W_R"], d["V_q0"], d["M"],
    ))
    de = f["eps_c"].T[None, :, None, :] - f["eps_v"].T[None, None, :, :]
    S_rpa = np.einsum("kcvN,bcvk->bN", f["M"].conj(), X_np + Y_np) * (wx / np.sqrt(f["nk"]))
    V_xy = np.einsum("kcvM,bM->bcvk", f["M"], S_rpa @ f["V_q0"].T) / np.sqrt(f["nk"])
    expected_rpa = np.stack([de * X_np + V_xy, -de * Y_np - V_xy], axis=0)
    np.testing.assert_allclose(got_rpa, expected_rpa, atol=1e-12, rtol=1e-12)

    # 2. Density snapshot operator (both scatter_nu_on_y=False and True)
    X_dev = _put(mesh, X_np, sh.X.spec)
    S_ref = np.einsum("kcvN,bcvk->bN", f["M"].conj(), X_np) * (wx / np.sqrt(f["nk"]))
    D_ref = S_ref @ f["V_q0"].T  # (b, mu)
    snap_plain = build_density_snapshot_operator(mesh, *f["kgrid"], scatter_nu_on_y=False)
    snap_scat = build_density_snapshot_operator(mesh, *f["kgrid"], scatter_nu_on_y=True)
    got_plain = _gather(snap_plain(X_dev, d["psi_c_Y"], d["psi_v_Y"], d["V_q0"]))
    got_scat = _gather(snap_scat(X_dev, d["psi_c_Y"], d["psi_v_Y"], d["V_q0"]))
    np.testing.assert_allclose(got_plain, D_ref, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(got_scat, D_ref.T, atol=1e-12, rtol=1e-12)

    # 3. Physical-branch screening (both include_W=False and include_W=True) at finite q
    dq = build_finite_q_data(d, (1, 0, 0), mesh, physical_branches=True)
    payload_noW = ladder_matvec_operands(dq, include_W=False)
    payload_W = ladder_matvec_operands(dq, include_W=True)
    with F.xla_reference():
        phys_noW = build_bse_ring_matvec_full(
            mesh, *f["kgrid"], include_W=False, screening=True, physical_branches=True)
        phys_W_ring = build_bse_ring_matvec_full(
            mesh, *f["kgrid"], low_mem=True, include_W=True, screening=True, physical_branches=True)
        phys_W_gath = build_bse_ring_matvec_full(
            mesh, *f["kgrid"], low_mem=False, include_W=True, screening=True, physical_branches=True)

        got_phys_noW = _gather(phys_noW(XY_dev, *payload_noW))
        got_phys_ring = _gather(phys_W_ring(XY_dev, *payload_W))
        got_phys_gath = _gather(phys_W_gath(XY_dev, *payload_W))

    # Ring and gather encodes of physical W must agree to machine precision
    np.testing.assert_allclose(got_phys_ring, got_phys_gath, atol=1e-12, rtol=1e-12)

    # Check fused physical V against explicit unfused NumPy reference
    M_q = _gather(dq["M"])
    M_A_q = _gather(dq["M_A"])
    V_q = _gather(dq["V_q0"])
    ec_q, ev_q = _gather(dq["eps_c"]), _gather(dq["eps_v"])
    ecA_q, evA_q = _gather(dq["eps_c_A"]), _gather(dq["eps_v_A"])
    S_p = (np.einsum("kcvN,bcvk->bN", M_q.conj(), X_np)
           + np.einsum("kcvN,bcvk->bN", M_A_q.conj(), Y_np)) * (wx / np.sqrt(f["nk"]))
    U_p = S_p @ V_q.T
    vr = np.einsum("kcvM,bM->bcvk", M_q, U_p) / np.sqrt(f["nk"])
    va = np.einsum("kcvM,bM->bcvk", M_A_q, U_p) / np.sqrt(f["nk"])
    de_r = ec_q.T[None, :, None, :] - ev_q.T[None, None, :, :]
    de_a = ecA_q.T[None, :, None, :] - evA_q.T[None, None, :, :]
    expected_phys_noW = np.stack([de_r * X_np + vr, -de_a * Y_np - va], axis=0)
    np.testing.assert_allclose(got_phys_noW, expected_phys_noW, atol=1e-12, rtol=1e-12)


def test_bsemat_export_cached_ops_and_ppermute_herm():
    """bsemat_export cached _sjit helpers match NumPy & hermitize via ppermute (0 all-gather)."""
    from bse import bsemat_export as E

    mesh = _mesh_2x2()
    rng = np.random.default_rng(505)
    mu, nq = 8, 5
    V_np = _cgrand(rng, (mu, mu, nq))
    V_dev = _put(mesh, V_np, P("x", "y", None))

    take_herm = E._j(mesh, ("x", "y"), E._take_q_herm_op, ("mesh_xy",))
    got2 = _gather(take_herm(V_dev, 2, mesh_xy=mesh))
    ref2 = 0.5 * (V_np[:, :, 2] + V_np[:, :, 2].conj().T)
    np.testing.assert_allclose(got2, ref2, atol=1e-13, rtol=1e-13)

    hlo2 = take_herm.lower(V_dev, 2, mesh_xy=mesh).compile().as_text()
    assert "collective-permute" in hlo2 and "all-gather" not in hlo2, hlo2

    iqs_np = np.array([0, 2, 4], dtype=np.int32)
    iqs_dev = _put(mesh, iqs_np, P())
    stack_herm = E._j(mesh, (None, "x", "y"), E._take_herm_stack_op, ("mesh_xy",))
    got3 = _gather(stack_herm(V_dev, iqs_dev, mesh_xy=mesh))
    ref3 = np.moveaxis(V_np[:, :, iqs_np], 2, 0)
    ref3 = 0.5 * (ref3 + ref3.conj().swapaxes(1, 2))
    np.testing.assert_allclose(got3, ref3, atol=1e-13, rtol=1e-13)

    hlo3 = stack_herm.lower(V_dev, iqs_dev, mesh_xy=mesh).compile().as_text()
    assert "collective-permute" in hlo3 and "all-gather" not in hlo3, hlo3

    # Cache hit & correctness for scale_mask_col and frob_sq
    col_fn1 = E._j(mesh, (("x", "y"),), E._scale_mask_col_op, ("n_rmu",))
    col_fn2 = E._j(mesh, (("x", "y"),), E._scale_mask_col_op, ("n_rmu",))
    assert col_fn1 is col_fn2
    c_np = _cgrand(rng, (1, mu, 1))
    c_dev = _put(mesh, c_np, P(None, ("x", "y"), None))
    got_c = _gather(col_fn1(c_dev, 2.5, 6))
    ref_c = np.where(np.arange(mu) < 6, c_np[0, :, 0] / 2.5, 0.0)
    np.testing.assert_allclose(got_c, ref_c, atol=1e-14)

    frob_fn = E._j(mesh, (), E._frob_sq_op)
    arr_np = rng.normal(size=(1, 2, 4, 4, 2))
    arr_dev = _put(mesh, arr_np, P(None, None, "x", "y", None))
    np.testing.assert_allclose(float(frob_fn(arr_dev)), float(np.sum(arr_np ** 2)), rtol=1e-13)


def test_bse_densify_hermitize_ppermute_and_add_rank_lr_cache():
    """bse_densify _hermitize_xy_op uses ppermute (0 all-gather) and _add_rank_lr caches across signs."""
    from bse import bse_densify as D

    mesh = _mesh_2x2()
    rng = np.random.default_rng(606)
    mu = 8
    V_np = _cgrand(rng, (mu, mu))
    V_dev = _put(mesh, V_np, P("x", "y"))

    herm = D._sjit(D._hermitize_xy_op, NamedSharding(mesh, P("x", "y")), ("mesh_xy",))
    got = _gather(herm(V_dev, mesh_xy=mesh))
    np.testing.assert_allclose(got, 0.5 * (V_np + V_np.conj().T), atol=1e-14)
    hlo = herm.lower(V_dev, mesh_xy=mesh).compile().as_text()
    assert "collective-permute" in hlo and "all-gather" not in hlo, hlo

    # Round-trip _add_rank_lr(-1) then (+1) reuses cached executables
    W_np = _cgrand(rng, (mu, mu, 2, 2, 1))
    A_np = _cgrand(rng, (4, 2, mu))
    Dm_np = _cgrand(rng, (4, 2, 2))
    W_dev = _put(mesh, W_np, P("x", "y", None, None, None))
    A_dev = _put(mesh, A_np, P(None, None, ("x", "y")))

    D._add_rank_lr_fn.cache_clear()
    W_sub = D._add_rank_lr(W_dev, A_dev, Dm_np, mesh, -1.0)
    delta = np.einsum("qam,qab,qbn->mnq", A_np.conj(), Dm_np, A_np).reshape(W_np.shape)
    np.testing.assert_allclose(_gather(W_sub), W_np - delta, atol=1e-13, rtol=1e-13)
    W_back = D._add_rank_lr(W_sub, A_dev, Dm_np, mesh, +1.0)
    np.testing.assert_allclose(_gather(W_back), W_np, atol=1e-13, rtol=1e-13)
    assert D._add_rank_lr_fn.cache_info().hits >= 1


def test_vq_interp_ppermute_hermitize_and_hoisted_kernels():
    """vq_interp _hermitize_face3_fn uses ppermute (0 all-gather) and hoisted kernels match NumPy."""
    from bse import vq_interp as VQ

    mesh = _mesh_2x2()
    rng = np.random.default_rng(707)
    C_np = _cgrand(rng, (4, 8, 8))
    C_dev = _put(mesh, C_np, P(None, "x", "y"))

    herm3 = VQ._hermitize_face3_fn(mesh)
    got = _gather(herm3(C_dev))
    ref = 0.5 * (C_np + C_np.conj().swapaxes(-2, -1))
    np.testing.assert_allclose(got, ref, atol=1e-14)
    hlo = herm3.lower(C_dev).compile().as_text()
    assert "collective-permute" in hlo and "all-gather" not in hlo, hlo

    # Cached _concat_axis0_fn
    sh = NamedSharding(mesh, P(None, "x", "y"))
    fn1, fn2 = VQ._concat_axis0_fn(sh), VQ._concat_axis0_fn(sh)
    assert fn1 is fn2
    c1, c2 = _put(mesh, C_np[:2], P(None, "x", "y")), _put(mesh, C_np[2:], P(None, "x", "y"))
    np.testing.assert_allclose(_gather(fn1(c1, c2)), C_np, atol=1e-14)


def test_w_ladder_dyson_close_two_permutes_and_helpers():
    """dyson_close_tile matches V @ T @ inv(I - T) and emits only 2 collective-permutes (down from 3)."""
    from bse import w_ladder as WL

    mesh = _mesh_2x2()
    rng = np.random.default_rng(808)
    n = 8
    T_np = _cgrand(rng, (n, n), scale=0.05)
    V_np = _cgrand(rng, (n, n), scale=0.2)
    V_np = 0.5 * (V_np + V_np.conj().T)
    T_dev = _put(mesh, T_np, P("x", "y"))
    V_dev = _put(mesh, V_np, P("x", "y"))

    ref = V_np @ np.linalg.solve((np.eye(n) - T_np).T, T_np.T).T
    if jax.process_count() == mesh.size:
        got = _gather(WL.dyson_close_tile(T_dev, V_dev))
        matched = [exe for key, (_, exe, _) in WL._DYSON_CACHE.items()
                   if key[0] == (n, n) and key[3] == NamedSharding(mesh, P("x", "y"))]
        assert matched, "Expected _DYSON_CACHE entry for (8, 8) on 2x2 mesh"
        hlo = matched[-1].as_text()
    else:
        # Emulated multi-device CPU mesh (1 process, 4 devices): exercise _dyson_close_program directly.
        from types import SimpleNamespace
        linear = SimpleNamespace(batched=lambda a, b: jax.vmap(jnp.linalg.solve)(a, b))
        call = WL._dyson_close_program(mesh, linear, n)
        exe = call.lower(T_dev, V_dev).compile()
        hlo = exe.as_text()
        got = _gather(call.finish((T_dev, V_dev), exe(T_dev, V_dev)))

    np.testing.assert_allclose(got, ref, atol=1e-12, rtol=1e-12)
    n_pperm = len(re.findall(r"collective-permute(?:-start)?\(", hlo))
    assert n_pperm <= 2, f"Expected <=2 collective-permutes in dyson_close, got {n_pperm}\n{hlo}"

    # Verify _eye_sharded and _reshard
    face = NamedSharding(mesh, P("x", "y"))
    np.testing.assert_array_equal(_gather(WL._eye_sharded(n, jnp.complex128, face)), np.eye(n, dtype=np.complex128))
    np.testing.assert_allclose(_gather(WL._reshard(T_dev, NamedSharding(mesh, P()))), T_np, atol=1e-15)


def test_bse_w_exact_finite_q_fused_parity_and_cache():
    """Fused build_finite_q_data matches NumPy roll/conj/M across multiple q with cached executables."""
    from bse import bse_w_exact as WE

    mesh = _mesh_2x2()
    f = _synthetic_bse_fixture(909, ns=2)
    d = _place_bse_fixture(f, mesh)
    WE._finite_q_physical_fn.cache_clear()
    WE._finite_q_folded_fn.cache_clear()

    for q in ((0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)):
        dq_p = WE.build_finite_q_data(d, q, mesh, physical_branches=True)
        idx_p = WE._roll_k_index((-q[0], -q[1], -q[2]), *f["kgrid"])
        psi_c_p = f["psi_c"][idx_p]
        psi_vA_p = f["psi_v"][idx_p]
        np.testing.assert_allclose(_gather(dq_p["V_q0"]), f["V_q_full"][:, :, q[0], q[1], q[2]], atol=1e-14)
        np.testing.assert_allclose(_gather(dq_p["psi_c_X"]), psi_c_p, atol=1e-14)
        np.testing.assert_allclose(_gather(dq_p["psi_v_A_Y"]), psi_vA_p, atol=1e-14)
        np.testing.assert_allclose(
            _gather(dq_p["M"]), np.einsum("kcsm,kvsm->kcvm", psi_c_p.conj(), f["psi_v"]), atol=1e-13)
        np.testing.assert_allclose(
            _gather(dq_p["M_A"]), np.einsum("kcsm,kvsm->kcvm", f["psi_c"], psi_vA_p.conj()), atol=1e-13)

        dq_f = WE.build_finite_q_data(d, q, mesh, physical_branches=False)
        idx_f = WE._roll_k_index(q, *f["kgrid"])
        psi_c_f = f["psi_c"][idx_f]
        np.testing.assert_allclose(_gather(dq_f["V_q0"]), f["V_q_full"][:, :, q[0], q[1], q[2]], atol=1e-14)
        np.testing.assert_allclose(_gather(dq_f["psi_c_X"]), psi_c_f.conj(), atol=1e-14)
        np.testing.assert_allclose(_gather(dq_f["psi_c_W_X"]), psi_c_f, atol=1e-14)
        np.testing.assert_allclose(_gather(dq_f["psi_v_Y"]), f["psi_v"].conj(), atol=1e-14)
        np.testing.assert_allclose(
            _gather(dq_f["M"]), np.einsum("kcsm,kvsm->kcvm", psi_c_f, f["psi_v"].conj()), atol=1e-13)

    # Physical Gamma without V_q_full
    d_gamma = dict(d, V_q_full=None)
    dq_g = WE.build_finite_q_data(d_gamma, (0, 0, 0), mesh, physical_branches=True)
    np.testing.assert_allclose(_gather(dq_g["V_q0"]), f["V_q0"], atol=1e-14)

    assert WE._finite_q_physical_fn.cache_info().hits >= 3
    assert WE._finite_q_folded_fn.cache_info().hits >= 3


def test_w_omega_chain_donated_step_and_fused_eval_sweep():
    """Donated V_stack chain build and fused zero-padded eval_w_omega_chain match dense resolvent."""
    from bse.bse_ring_comm import (
        build_bse_ring_matvec_full,
        build_density_snapshot_operator,
        build_realspace_random_transition_generator,
        make_bse_shardings,
    )
    from bse import w_omega_chain as WOC

    mesh = _mesh_2x2()
    sh = make_bse_shardings(mesh)
    f = _synthetic_bse_fixture(1010, ns=1, kgrid=(2, 1, 1), nc=2, nv=2, mu=4)
    d = _place_bse_fixture(f, mesh)
    rpa = build_bse_ring_matvec_full(mesh, *f["kgrid"], include_W=False, screening=True)
    gen = build_realspace_random_transition_generator(mesh, *f["kgrid"], f["nc"], f["nv"])
    snap = build_density_snapshot_operator(mesh, *f["kgrid"], scatter_nu_on_y=True)

    cols = [0, 2]
    m_full = 4  # full Krylov dimension for (2*2*2 = 8) transitions / block p=2 -> exact at m=4!
    chain = WOC.build_w_omega_chain(d, rpa, gen, sh, cols, chain_len=m_full)

    # Dense exact reference: W(z) - v = 2 * Phi @ inv(z^2 I - S) @ Phi^dag
    de = (f["eps_c"].T[:, None, :] - f["eps_v"].T[None, :, :]).reshape(-1)
    d_half = np.sqrt(de)
    M_flat = f["M"].transpose(1, 2, 0, 3).reshape(-1, f["mu"])
    # wx = 2 for scalar singlet; seed f = M V / sqrt(nk); snapshot L = 2 V M^H / sqrt(nk)
    # In symmetric form S = D^{1/2}(D + 2 V_mat) D^{1/2} where V_mat = (2/nk) M V M^H
    V_mat = (2.0 / f["nk"]) * (M_flat @ f["V_q0"] @ M_flat.conj().T)
    S_dense = np.diag(d_half) @ (np.diag(de) + 2.0 * V_mat) @ np.diag(d_half)
    Phi_R = np.diag(d_half) @ (M_flat @ f["V_q0"] / np.sqrt(f["nk"]))  # (N, mu)
    Phi_L = (2.0 / np.sqrt(f["nk"])) * (f["V_q0"] @ M_flat.conj().T) @ np.diag(d_half)  # (mu, N)

    WOC._eval_chain_s_fn.cache_clear()
    z_val = 0.5 + 0.3j
    (W_full,) = WOC.eval_w_omega_chain(chain, d, snap, sh, z_val, m_use=m_full)
    ref_cols = 2.0 * (Phi_L @ np.linalg.solve(z_val ** 2 * np.eye(len(de)) - S_dense, Phi_R[:, cols]))
    np.testing.assert_allclose(_gather(W_full)[:, :len(cols)], ref_cols, atol=1e-10, rtol=1e-10)

    # Convergence sweep over m_use=1..m_full reuses the SAME _eval_chain_s_fn executable
    for m_use in (1, 2, 3):
        (Wm,) = WOC.eval_w_omega_chain(chain, d, snap, sh, z_val, m_use=m_use)
        assert np.all(np.isfinite(_gather(Wm)))
    assert WOC._eval_chain_s_fn.cache_info().hits >= 3


def test_absorption_common_cached_blocks_and_ordered_reductions(monkeypatch):
    """Cached multi-block exciton_dipoles_distributed, pad/transitions, ordered_psum spectrum & exact noeh."""
    from bse import absorption_common as AC

    mesh = _mesh_2x2()
    rng = np.random.default_rng(1111)
    nk, nc, nv, nc_pad, nv_pad, n_states = 4, 3, 3, 4, 4, 6

    d_host = _cgrand(rng, (3, nk, nc_pad, nv_pad))
    d_host[:, :, nc:, :] = 0.0
    d_host[:, :, :, nv:] = 0.0
    d_dev = _put(mesh, d_host, P(None, None, "x", "y"))

    # 1. build_dipole_vector_bse cached helper
    d_bse = AC.build_dipole_vector_bse(d_dev, nc_pad + 2, nv_pad + 2)
    ref_bse = np.zeros((3, nc_pad + 2, nv_pad + 2, nk), dtype=np.complex128)
    ref_bse[:, :nc_pad, :nv_pad, :] = d_host.transpose(0, 2, 3, 1)
    np.testing.assert_allclose(_gather(d_bse), ref_bse, atol=1e-14)

    # 2. window_transition_energies cached helper
    eps_c = rng.uniform(1.0, 2.0, size=(nk, nc_pad))
    eps_v = rng.uniform(-2.0, -0.5, size=(nk, nv_pad))
    data = {
        "psi_c_X": _put(mesh, np.zeros((nk, nc_pad, 1, 4), np.complex128), P(None, None, None, "x")),
        "eps_c": _put(mesh, eps_c, P()),
        "eps_v": _put(mesh, eps_v, P()),
        "n_cond": nc, "n_val": nv,
    }
    de_dev = AC.window_transition_energies(data)
    de_ref = eps_c[:, :, None] - eps_v[:, None, :]
    live = (np.arange(nc_pad)[None, :, None] < nc) & (np.arange(nv_pad)[None, None, :] < nv)
    de_ref = np.where(live, de_ref, np.inf)
    np.testing.assert_allclose(_gather(de_dev), de_ref, atol=1e-14)

    # 3. _transition_spectrum (ordered_psum) for both lorentzian & gaussian
    omegas = np.linspace(0.5, 4.0, 12)
    width = 0.15
    for kind in ("lorentzian", "gaussian"):
        got_spec = AC._transition_spectrum(d_dev, de_dev, omegas, width, kind)
        ref_spec = AC._transition_spectrum(d_host, de_ref, omegas, width, kind)
        np.testing.assert_allclose(got_spec, ref_spec, atol=1e-12, rtol=1e-12)

    # 4. _noeh_block_program (exact-reduce)
    idx = np.arange(nk * nc * nv, dtype=np.int32)
    got_noeh = _gather(AC._noeh_block_program(mesh, nc, nv)(d_dev, _put(mesh, idx, P())))
    ref_noeh = np.empty((3, len(idx)), dtype=np.complex128)
    for k, flat in enumerate(idx):
        ik, ic, iv = flat // (nc * nv), flat // nv % nc, nv - 1 - flat % nv
        ref_noeh[:, k] = d_host[:, ik, ic, iv]
    np.testing.assert_allclose(got_noeh, ref_noeh, atol=1e-14)

    # 5. Multi-block exciton_dipoles_distributed reuses cached dynamic_slice program across i0
    A_host = _cgrand(rng, (n_states, nc_pad, nv_pad, nk))
    A_dev = _put(mesh, A_host, P(None, "x", "y", None))
    d_bse_plain = d_host.transpose(0, 2, 3, 1)
    d_bse_dev = _put(mesh, d_bse_plain, P(None, "x", "y", None))
    # Force block size = 2 so loop runs 3 iterations (i0 = 0, 2, 4) with identical size=2
    per_state = 16 * (nc_pad // 2) * (nv_pad // 2) * nk
    monkeypatch.setattr("common.gpu_utils.device_budget_bytes",
                        lambda: int(2 * per_state / AC._DIPOLE_BLOCK_BUDGET_FRAC) + 1)
    AC._dipole_block_program.cache_clear()
    got_proj = AC.exciton_dipoles_distributed(A_dev, d_bse_dev, n_states)
    ref_proj = np.einsum("acvk,scvk->sa", d_bse_plain.conj(), A_host)
    np.testing.assert_allclose(got_proj, ref_proj, atol=1e-13, rtol=1e-13)
    assert AC._dipole_block_program.cache_info().hits >= 2
