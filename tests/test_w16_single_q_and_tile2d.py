"""Wave 16 Lane 2 verification: batched local Coulomb eigh, 1-round local-batch
and q-chunked distributed Dyson, 1D mu-row tangential W(tau) + realize_pair
synthesis, composable TileAxis/TileGrid2D, and honest stage_inventory pricing.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]


def _make_mesh(px: int, py: int) -> Mesh:
    devs = jax.devices("cpu")
    assert len(devs) >= px * py, f"need {px * py} cpu devices, have {len(devs)}"
    return Mesh(np.array(devs[: px * py]).reshape(px, py), ("x", "y"))


def _run_p4_control(tag: str) -> None:
    """Execute a 2x2 CPU-mesh control in-process if >=4 devices exist, else in a subprocess."""
    if len(jax.devices("cpu")) >= 4:
        _P4_CONTROLS[tag]()
        return
    env = dict(
        os.environ,
        JAX_PLATFORMS="cpu",
        JAX_ENABLE_X64="1",
        XLA_FLAGS="--xla_force_host_platform_device_count=4",
        OPENBLAS_NUM_THREADS="1",
    )
    res = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--p4", tag],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=180,
    )
    assert res.returncode == 0, res.stdout + res.stderr


# ============================================================================
# Task 1: Batched _build_local_coulomb (no jax.vmap around eigh_local)
# ============================================================================

def test_local_coulomb_no_vmap_around_eigh_local():
    """Verify response_bank.py never wraps eigh_local in jax.vmap (ROCm arena contract)."""
    src = (ROOT / "src" / "gw" / "response_bank.py").read_text()
    tree = ast.parse(src)
    vmap_lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "vmap":
            vmap_lines.append(node.lineno)
        elif isinstance(node, ast.Name) and node.id == "vmap":
            vmap_lines.append(node.lineno)
    assert not vmap_lines, f"unexpected vmap in response_bank.py at lines {vmap_lines}"


def _reference_coulomb_roots(v_arr: np.ndarray, n_logical: int):
    tol = float(n_logical * np.finfo(np.float64).eps)
    hs, his, ranks, neg = [], [], [], False
    for v in v_arr:
        lam, vec = np.linalg.eigh(v)
        scale = float(np.max(np.abs(lam)))
        sup = lam > tol * scale
        root = np.sqrt(np.where(sup, lam, 0.0))
        inv = np.where(sup, 1.0 / np.where(sup, root, 1.0), 0.0)
        vh = vec.conj().T
        hs.append((vec * root[None, :]) @ vh)
        his.append((vec * inv[None, :]) @ vh)
        ranks.append(int(np.sum(sup)))
        neg = neg or bool(np.any(lam < -tol * scale))
    return np.asarray(hs), np.asarray(his), np.asarray(ranks, np.int64), neg


def _make_hermitian_stack(nb: int, n_packed: int, n_logical: int, *, seed: int, negative: bool = False):
    rng = np.random.default_rng(seed)
    mats = np.zeros((nb, n_packed, n_packed), dtype=np.complex128)
    for b in range(nb):
        g = rng.normal(size=(n_logical, n_logical)) + 1j * rng.normal(size=(n_logical, n_logical))
        q, _ = np.linalg.qr(g)
        lam = np.linspace(0.15, 2.5, n_logical) * (1.0 + 0.1 * b)
        lam[: max(1, n_logical // 4)] = 0.0
        if negative and b == nb - 1:
            lam[0] = -0.05
        mats[b, :n_logical, :n_logical] = (q * lam[None, :]) @ q.conj().T
    return mats


def _check_local_coulomb(mesh: Mesh, n_packed: int, n_logical: int, batches: tuple[int, ...]):
    from gw.response_bank import _coulomb_algebra

    face = NamedSharding(mesh, P(None, "x", "y"))
    prog = _coulomb_algebra(mesh, n_packed, n_logical, "local", room=1 << 30)
    for nb in batches:
        for neg in (False, True):
            v_np = _make_hermitian_stack(nb, n_packed, n_logical, seed=100 + nb + int(neg), negative=neg)
            h_ref, hi_ref, r_ref, neg_ref = _reference_coulomb_roots(v_np, n_logical)
            v_dev = jax.device_put(v_np, face)
            h_got, hi_got, neg_got, r_got = prog(v_dev)
            np.testing.assert_allclose(np.asarray(h_got), h_ref, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(np.asarray(hi_got), hi_ref, rtol=1e-12, atol=1e-12)
            np.testing.assert_array_equal(np.asarray(r_got), r_ref)
            assert bool(neg_got) is neg_ref


def test_local_coulomb_batched_parity_p1():
    _check_local_coulomb(_make_mesh(1, 1), n_packed=16, n_logical=13, batches=(1, 5))


def _p4_local_coulomb():
    _check_local_coulomb(_make_mesh(2, 2), n_packed=16, n_logical=13, batches=(3, 4, 7, 8))


def test_local_coulomb_batched_parity_p4():
    _run_p4_control("local_coulomb")


# ============================================================================
# Task 2: 1-round local-batch & q-chunked distributed Dyson
# ============================================================================

def _make_dyson_pair(nq: int, n_ext: int, n_log: int, *, seed: int):
    rng = np.random.default_rng(seed)
    v = np.zeros((nq, n_ext, n_ext), dtype=np.complex128)
    chi = np.zeros((nq, n_ext, n_ext), dtype=np.complex128)
    for q in range(nq):
        a = rng.normal(size=(n_log, n_log)) + 1j * rng.normal(size=(n_log, n_log))
        v[q, :n_log, :n_log] = (a @ a.conj().T) / (4.0 * n_log) + 0.2 * np.eye(n_log)
        c = rng.normal(size=(n_log, n_log)) + 1j * rng.normal(size=(n_log, n_log))
        chi[q, :n_log, :n_log] = -(c @ c.conj().T) / (8.0 * n_log) + 0.02j * (c - c.conj().T) / n_log
        # Put non-zero garbage in padded tail to verify logical masking matches too.
        if n_log < n_ext:
            v[q, n_log:, n_log:] = 7.0 + 3.0j
            chi[q, n_log:, n_log:] = -5.0 + 2.0j
    return v, chi


def _reference_dyson(v: np.ndarray, chi: np.ndarray, n_log: int, pref: complex) -> np.ndarray:
    nq, n_ext, _ = v.shape
    out = np.zeros((nq, n_ext, n_ext), dtype=np.complex128)
    eye = np.eye(n_log, dtype=np.complex128)
    for q in range(nq):
        vq = v[q, :n_log, :n_log]
        cq = pref * chi[q, :n_log, :n_log]
        out[q, :n_log, :n_log] = np.linalg.solve(eye - vq @ cq, vq)
    return out


def _check_w_isdf_dyson(mesh: Mesh, qs: tuple[int, ...], n_ext: int, n_log: int):
    from distrib_la import resolve as _resolve
    from gw.w_isdf import _get_w_solve_fn

    # On CPU hosts without ScaLAPACK built, route 'distributed' solve_lu to the
    # pure-JAX 2D distributed native2d LU solver (same distributed face contract).
    orig_dist = _resolve._DISTRIBUTED_DEFAULT[("solve_lu", "cpu")]
    _resolve._DISTRIBUTED_DEFAULT[("solve_lu", "cpu")] = "native2d"
    try:
        face = NamedSharding(mesh, P(None, "x", "y"))
        pref = 0.35 + 0.0j
        pref_j = jnp.asarray(pref, dtype=jnp.complex128)
        for nq in qs:
            v_np, chi_np = _make_dyson_pair(nq, n_ext, n_log, seed=200 + nq)
            w_ref = _reference_dyson(v_np, chi_np, n_log, pref)
            v_dev = jax.device_put(v_np, face)

            # 1. mode="local" (1-round staging when nq > P)
            fn_loc = _get_w_solve_fn(mesh, nq, n_ext, n_log, mode="local")
            w_loc = fn_loc(v_dev, jax.device_put(chi_np.copy(), face), pref_j)
            np.testing.assert_allclose(np.asarray(w_loc), w_ref, rtol=1e-13, atol=1e-13)
            np.testing.assert_array_equal(np.asarray(v_dev), v_np)

            # 2. mode="distributed" full-batch vs q_chunk=1, 2, 3
            chunks = sorted({nq, 1, min(2, nq), min(3, nq)})
            w_full = None
            for qc in chunks:
                fn_dist = _get_w_solve_fn(
                    mesh, nq, n_ext, n_log, mode="distributed",
                    distrib_la_batched_route="auto", q_chunk=qc,
                )
                w_d = fn_dist(v_dev, jax.device_put(chi_np.copy(), face), pref_j)
                w_d_np = np.asarray(w_d)
                np.testing.assert_allclose(w_d_np, w_ref, rtol=1e-13, atol=1e-13)
                if qc == nq:
                    w_full = w_d_np
                elif w_full is not None:
                    np.testing.assert_allclose(w_d_np, w_full, rtol=1e-13, atol=1e-13)
            np.testing.assert_array_equal(np.asarray(v_dev), v_np)
    finally:
        _resolve._DISTRIBUTED_DEFAULT[("solve_lu", "cpu")] = orig_dist


def test_w_isdf_local_1round_and_qchunk_parity_p1():
    _check_w_isdf_dyson(_make_mesh(1, 1), qs=(1, 5, 7), n_ext=16, n_log=13)


def _p4_dyson_parity():
    from distrib_la import plan as la_plan, resolve as _resolve
    from gw.response_bank import _response_programs

    mesh = _make_mesh(2, 2)
    _check_w_isdf_dyson(mesh, qs=(3, 4, 7, 8), n_ext=16, n_log=12)

    orig_dist = _resolve._DISTRIBUTED_DEFAULT[("solve_lu", "cpu")]
    _resolve._DISTRIBUTED_DEFAULT[("solve_lu", "cpu")] = "native2d"
    try:
        # Also test response_bank 1-round local-batch (Q > P) and q-chunked distributed-face Dyson.
        face = NamedSharding(mesh, P(None, "x", "y"))
        n, nb, pref = 12, 7, 0.25
        rng = np.random.default_rng(314)
        h_np = np.zeros((nb, n, n), dtype=np.complex128)
        chi_np = np.zeros((nb, n, n), dtype=np.complex128)
        dchi_np = np.zeros((nb, n, n), dtype=np.complex128)
        for q in range(nb):
            a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            h_np[q] = (a @ a.conj().T) / (6.0 * n) + 0.3 * np.eye(n)
            c = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
            chi_np[q] = -(c @ c.conj().T) / (10.0 * n) + 0.01j * (c - c.conj().T) / n
            dchi_np[q] = 0.2 * chi_np[q]

        x_ref = pref * (h_np @ chi_np @ h_np)
        wc_ref = h_np @ np.linalg.solve(np.eye(n)[None] - x_ref, x_ref) @ h_np
        w_ref = wc_ref + h_np @ h_np
        dw_ref = w_ref @ (pref * dchi_np) @ w_ref

        # Local 1-round staged (Q=7 > P=4) for value, pair:face, slope
        built_off = _response_programs(mesh, n, "off", "auto", pref, False, None)
        dyson_off, _, _ = built_off.bind(None)
        h_dev = jax.device_put(h_np, face)
        wc_loc = dyson_off.value(h_dev, jax.device_put(chi_np.copy(), face))
        np.testing.assert_allclose(np.asarray(wc_loc), wc_ref, rtol=1e-13, atol=1e-13)
        held_h = dyson_off.place(h_dev)
        wc_p, dw_p = dyson_off.pair("face")(held_h, jax.device_put(chi_np.copy(), face), jax.device_put(dchi_np.copy(), face))
        np.testing.assert_allclose(np.asarray(wc_p), wc_ref, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(dw_p), dw_ref, rtol=1e-13, atol=1e-13)

        # Distributed-face q-chunked (forced q_chunk=1, 2, 3) vs unchunked
        built_dist = _response_programs(mesh, n, "distributed", "auto", pref, False, None)
        lu = la_plan("solve_lu", mesh, backend="distributed", n=n, batched_route="auto")
        for qc in (1, 2, 3, nb):
            prog = built_dist.program_for("value", lu.batched, q_chunk=qc if qc < nb else None)
            wc_d = prog(h_dev, jax.device_put(chi_np.copy(), face))
            np.testing.assert_allclose(np.asarray(wc_d), wc_ref, rtol=1e-13, atol=1e-13)
    finally:
        _resolve._DISTRIBUTED_DEFAULT[("solve_lu", "cpu")] = orig_dist


def test_w_isdf_and_response_bank_dyson_parity_p4():
    _run_p4_control("dyson_parity")


def test_dyson_pricing_and_stage_inventory_memory_reductions():
    """Verify 1-round local Dyson, q-chunked distributed Dyson, and 1D-row tangential Sigma pricing."""
    from lxkit import memory
    from gw.w_isdf import dyson_q_chunk, dyson_route_prices
    from gw.stage_inventory import Deck, stage_prices

    # Fix A: CrI3 8k P4 (Q=19, nmu=7680, P=4) drops from ~29.5 GB (17*n2) to ~18.2 GB (5*n2).
    n, q, p = 7680, 19, 4
    n2 = 16.0 * n * n
    loc, _ = dyson_route_prices(n, q, p, memory.Term())
    old_local = 3 * q * n2 / p + (3 * -(-q // p) + 2) * n2
    assert loc.bytes() == pytest.approx(3 * q * n2 / p + 5 * n2)
    assert old_local / 1e9 > 29.0
    assert loc.bytes() / 1e9 < 19.0

    # Fix B: 500-at P36 (n=60012, Q=5, P=36) automatically chooses q_chunk=1, slashing LU faces.
    qc_500 = dyson_q_chunk(60012, 5, 36, budget=63.4e9, contexts=5.58e9)
    assert qc_500 == 1
    _, dist_full = dyson_route_prices(60012, 5, 36, memory.Term(5.58e9))
    _, dist_q1 = dyson_route_prices(60012, 5, 36, memory.Term(5.58e9), q_chunk=qc_500)
    assert dist_full.operands.at(36) / 1e9 > 47.0
    assert (dist_q1.operands.at(36) - 2 * 5 * (16.0 * 60012**2 / 36)) / 1e9 < 7.0

    # Priority 2: 500-at P36 tangential Sigma tau sweep uses 1D row-window synthesis (no 86.5 GB OOM!).
    deck_500 = Deck(
        nk=8, n_parent=4, nq=4, ns=1, nb=2000, nb_qp=200,
        ng=100000, fft=(96, 96, 96), nmu=60012, kgrid=(2, 2, 2), n_pole=3000,
    )
    prices = stage_prices(deck_500, 36)
    tan_price = dict(prices["Sigma tau sweep (tangential)"])["only"]
    assert "1D row-window" in tan_price.xla.source
    assert tan_price.xla.at(36) / 1e9 < 8.0


# ============================================================================
# Task 3: 1D mu-row tangential W(tau) + realize_pair synthesis parity
# ============================================================================

def _build_symmetric_fixture(mesh: Mesh, *, include_non_trivial_lg: bool = True, trs_measured: bool = True):
    """Build a multi-orbit 2x2x1 k-grid tangential fixture with non-trivial stabilizers & wraps."""
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m = 16
    L, nl = m // px, m // py
    grid = (2, 2, 1)

    # Spatial rotations: E (identity) and C2z (in-plane 180 deg rotation: (-kx, -ky, kz)).
    # On 2x2x1 grid every point has 2q in Z^3 (fixed-q TRS), AND C2z fixes every q!
    # Also include 4-fold C4z when testing larger stabilizers: (kx, ky, kz) -> (-ky, kx, kz),
    # which fixes Gamma=(0,0,0) and M=(1/2,1/2,0) and swaps X=(1/2,0,0) <-> Y=(0,1/2,0).
    rot_e = np.eye(3, dtype=np.int32)
    rot_c2 = np.diag([-1, -1, 1]).astype(np.int32)
    rot_c4 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int32)
    rot_c4i = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.int32)
    if include_non_trivial_lg:
        spatial_rots = np.stack([rot_e, rot_c2, rot_c4, rot_c4i], axis=0)
    else:
        spatial_rots = np.stack([rot_e], axis=0)
    nsp = int(spatial_rots.shape[0])
    # Full canonical table: unitary first half [0..nsp-1], antiunitary second half (-R) [nsp..2*nsp-1].
    rotations = np.concatenate([spatial_rots, -spatial_rots], axis=0)

    # Build shard-local 4-element orbits inside each shard!
    # On P=1 (L=16): orbits of size 4: [0..3], [4..7], [8..11], [12..15].
    # On P=4 (px=2, L=8): orbits of size 4 inside each shard: [0..3], [4..7] on shard 0; [8..11], [12..15] on shard 1.
    perm = np.zeros((2 * nsp, m), dtype=np.int32)
    wraps = np.zeros((2 * nsp, m, 3), dtype=np.int32)
    for op in range(2 * nsp):
        s_sp = op % nsp
        for base in range(0, m, 4):
            if s_sp == 0:  # identity
                cycle = [0, 1, 2, 3]
            elif s_sp == 1:  # C2z: (0<->2, 1<->3)
                cycle = [2, 3, 0, 1]
            elif s_sp == 2:  # C4z: (0->1->2->3->0)
                cycle = [1, 2, 3, 0]
            else:  # C4z^-1: (0->3->2->1->0)
                cycle = [3, 0, 1, 2]
            for off, dst in enumerate(cycle):
                perm[op, base + off] = base + dst
                if op > 0:
                    wraps[op, base + off] = np.array(
                        [(op + base // 4 + off) % 3 - 1, (op - off) % 3 - 1, 0], dtype=np.int32
                    )
    # Identity row must have zero wraps.
    wraps[0] = 0

    # 3 IBZ q-points on 2x2x1: q=0 (0,0,0), q=1 (0,1/2,0), q=3 (1/2,1/2,0).
    # Unfold map on 4 full-BZ q points: q=0->parent 0 (E), q=1->parent 1 (E),
    # q=2 (1/2,0,0)->parent 1 (C4z if nontrivial else E), q=3->parent 2 (E).
    if include_non_trivial_lg:
        q_irr_full = np.array([0, 1, 3], dtype=np.int32)
        irr_idx_q = np.array([0, 1, 1, 2], dtype=np.int32)
        sym_idx_q = np.array([0, 0, 2, 0], dtype=np.int32)
        auth_rows = np.arange(2 * nsp if trs_measured else nsp, dtype=np.int32)
    else:
        q_irr_full = np.array([0, 1, 2, 3], dtype=np.int32)
        irr_idx_q = np.array([0, 1, 2, 3], dtype=np.int32)
        sym_idx_q = np.array([0, 0, 0, 0], dtype=np.int32)
        auth_rows = np.array([0], dtype=np.int32)

    q_irr_frac = np.stack(np.unravel_index(q_irr_full, grid), axis=1) / np.asarray(grid, np.float64)[None, :]
    nq = int(q_irr_full.size)
    kmax = 8

    canon_rows = np.arange(2 * nsp, dtype=np.int32)
    header = {
        "representation": "scalar-trs-even-s" if trs_measured else "scalar-ordered-ph",
        "grid": list(grid),
        "q_order": "canonical-full-flat",
        "q_shift": [0.0, 0.0, 0.0],
        "q_irr_full_idx": q_irr_full.tolist(),
        "n_q_irr": nq,
        "n_q_full": 4,
        "n_mu_logical": m,
        "nspinor": 1,
        "Kmax": kmax,
        "K": [kmax] * nq,
        "trs_measured": bool(trs_measured),
        "trs_policy": {"trs_measured": bool(trs_measured), "unfold_sym_idx": sym_idx_q.tolist()},
        "recipe": {"operator_realization": "little-group-reynolds-v1"},
        "qirr": {
            "irr_idx_q": irr_idx_q.tolist(),
            "sym_idx_q": sym_idx_q.tolist(),
            "q_irr_frac": q_irr_frac.tolist(),
            "n_sym_spatial": nsp,
            "sym_perm": perm.tolist(),
            "L_table": wraps.tolist(),
        },
        "operations": {
            "rows": canon_rows.tolist(),
            "antiunitary": (canon_rows >= nsp).tolist(),
            "typing_source": "synthetic-test-fixture",
            "rotation": rotations.tolist(),
            "authorized_rows": auth_rows.tolist(),
            "sym_perm": perm.tolist(),
            "L_table": wraps.tolist(),
        },
    }

    from symmetry_maps.maps import certify_endpoint_locality
    certs = {
        ax: certify_endpoint_locality(perm, mesh=mesh, mesh_axis=ax)
        for ax in ("x", "y")
    }
    policy = SimpleNamespace(
        trs_measured=bool(trs_measured),
        kgrid=grid,
        unfold_sym_idx=sym_idx_q,
    )
    tables = dict(
        parent_span=(0, nq),
        rows=np.arange(4, dtype=np.int32),
        parent_rows=irr_idx_q,
        sym_rows=sym_idx_q,
        policy=policy,
        q_frac=q_irr_frac,
        packed_perm=perm,
        wraps=wraps,
        certificates=certs,
        n_sym_spatial=nsp,
    )
    identity_axis = SimpleNamespace(
        pack_permutations_host=lambda p, require_local=False: np.asarray(p, dtype=np.int32),
        pack_host=lambda a, axis=1, fill_value=0: np.asarray(a, dtype=np.int32),
    )
    meta = SimpleNamespace(
        nkx=2, nky=2, nkz=1, nk_tot=4, n_rmu=m, nspinor=1,
        mu_basis=SimpleNamespace(
            n_packed=m, n_logical=m, mesh_xy=mesh,
            active_mask=np.ones(m, dtype=bool),
            layout=SimpleNamespace(axis=identity_axis),
        ),
    )
    return meta, header, tables


def _check_tangential_row_synthesis_parity(mesh: Mesh):
    from distrib_la import gemm_plan
    from gw.mpa import sigma as mpa_sigma
    from gw.subtile_stream import plan_windows
    from symmetry_maps import project_little_group_operator

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    for include_lg, trs_flag in ((True, True), (True, False), (False, True), (False, False)):
        meta, header, tables = _build_symmetric_fixture(
            mesh, include_non_trivial_lg=include_lg, trs_measured=trs_flag)
        nq = int(header["n_q_irr"])
        m = int(meta.mu_basis.n_packed)
        L = m // px
        kmax = int(header["Kmax"])

        # Verify orbit cuts detect every 4-element orbit boundary inside each shard.
        cuts = mpa_sigma._tangential_lg_cuts(meta, header, (0, nq), mesh_xy=mesh, tables=tables)
        if include_lg:
            assert cuts == tuple(range(4, L, 4)), f"expected 4-row orbit cuts, got {cuts}"
        else:
            assert cuts == tuple(range(1, L)), f"expected unit cuts, got {cuts}"

        rng = np.random.default_rng(700 + int(include_lg) * 10 + int(trs_flag))
        b_np = (rng.normal(size=(nq, m, 1, kmax)) + 1j * rng.normal(size=(nq, m, 1, kmax))) / 4.0
        poles_np = (0.5 + np.arange(nq)[:, None] * 0.2 + np.arange(kmax)[None, :] * 0.15) ** 2
        intervals_np = np.array([[0, kmax], [1, kmax - 1], [0, kmax - 2], [2, kmax]][:nq], dtype=np.int32)
        e_ref_b, t_node = 0.17, 0.35 + 0.11j

        # Reference full-face synthesis + project_little_group_operator (exact production path).
        grid = tuple(header["grid"])
        qids = np.asarray(header["q_irr_full_idx"])
        qfrac = np.stack(np.unravel_index(qids, grid), axis=1) / np.asarray(grid, np.float64)[None, :]
        face_sh = NamedSharding(mesh, P(None, "x", "y"))

        # Pick overlapping windows (e.g. R=4 on L=8 -> 2 passes; plus test R=4 on L=16 -> 4 passes).
        R, windows = plan_windows(L, 16 * m, lambda: cuts, tile_bytes=4 * 16 * m)
        assert len(windows) > 1 and R < L

        row_realize = mpa_sigma._tangential_row_realizer(
            meta, header, (0, nq), mesh_xy=mesh, R=R, tables=tables)

        for layout in ("axis", "face"):
            specs = mpa_sigma._tangential_factor_specs(layout)
            b_x = jax.device_put(b_np, NamedSharding(mesh, specs[0]))
            b_y = jax.device_put(b_np, NamedSharding(mesh, specs[1]))
            poles_d = jax.device_put(poles_np, NamedSharding(mesh, P()))
            iv_d = jax.device_put(intervals_np, NamedSharding(mesh, P()))

            gemm_full = gemm_plan(mesh, m=m, k=kmax, n=m, nq=nq, dtype=np.complex128,
                                  layout=layout, enable_active_range=True, warmup=False)
            plus_full, tr_full = mpa_sigma.synthesize_tangential_parents(
                b_x, b_y, poles_d, iv_d, e_ref_b, t_node, mesh_xy=mesh,
                gemm=gemm_full, layout=layout, active_range=True)
            if include_lg or trs_flag:
                w_ref, wt_ref = project_little_group_operator(
                    plus_full, transposed_partner=tr_full, q_full_idx=qids, q_irr_frac=qfrac,
                    sym_mats_k=np.asarray(header["operations"]["rotation"]),
                    sym_perm=np.asarray(tables["packed_perm"], dtype=np.int32),
                    L_table=np.asarray(tables["wraps"], dtype=np.int32),
                    active_symmetry_rows=np.asarray(header["operations"]["authorized_rows"], dtype=np.int32),
                    kgrid=grid, n_sym_spatial=int(header["qirr"]["n_sym_spatial"]),
                    mesh=mesh, active_mask=meta.mu_basis.active_mask,
                    fixed_q_trs=bool(trs_flag))
            else:
                w_ref, wt_ref = plus_full, tr_full
            w_ref_np, wt_ref_np = np.asarray(w_ref), np.asarray(wt_ref)

            # Row-pass synthesis + row_realize across every window (s, lo, hi).
            gemm_row = gemm_plan(mesh, m=px * R, k=kmax, n=m, nq=nq, dtype=np.complex128,
                                 layout=layout, enable_active_range=True, warmup=False)
            w_rec = np.zeros_like(w_ref_np)
            wt_rec = np.zeros_like(wt_ref_np)
            for s, lo, hi in windows:
                s_i, lo_i, hi_i = jnp.int32(s), jnp.int32(lo), jnp.int32(hi)
                raw_p, raw_t = mpa_sigma.synthesize_tangential_row_window(
                    b_x, b_y, poles_d, iv_d, e_ref_b, t_node, mesh_xy=mesh,
                    gemm=gemm_row, s=s_i, R=R, layout=layout, active_range=True)
                wp, wtp = row_realize(raw_p, raw_t, s_i, lo_i, hi_i)
                wp_np, wtp_np = np.asarray(wp), np.asarray(wtp)
                # Dead rows outside [lo, hi) must be exact zero on every X shard.
                for x_rank in range(px):
                    shard_w = wp_np[:, x_rank * R : (x_rank + 1) * R, :]
                    shard_wt = wtp_np[:, x_rank * R : (x_rank + 1) * R, :]
                    if lo > 0:
                        np.testing.assert_array_equal(shard_w[:, :lo, :], 0.0)
                        np.testing.assert_array_equal(shard_wt[:, :lo, :], 0.0)
                    if hi < R:
                        np.testing.assert_array_equal(shard_w[:, hi:, :], 0.0)
                        np.testing.assert_array_equal(shard_wt[:, hi:, :], 0.0)
                    dst_lo, dst_hi = x_rank * L + s + lo, x_rank * L + s + hi
                    w_rec[:, dst_lo:dst_hi, :] = shard_w[:, lo:hi, :]
                    wt_rec[:, dst_lo:dst_hi, :] = shard_wt[:, lo:hi, :]

            np.testing.assert_allclose(w_rec, w_ref_np, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(wt_rec, wt_ref_np, rtol=1e-13, atol=1e-13)
            assert w_ref.sharding.is_equivalent_to(face_sh, 3)


def test_tangential_row_synthesis_and_realizer_parity_p1():
    _check_tangential_row_synthesis_parity(_make_mesh(1, 1))


def _p4_tangential_row_synthesis():
    _check_tangential_row_synthesis_parity(_make_mesh(2, 2))


def test_tangential_row_synthesis_and_realizer_parity_p4():
    _run_p4_control("tangential_row_synth")


def _check_tangential_row_sigma_end_to_end(mesh: Mesh):
    """Full Sigma(tau) contraction: fused 1D row synthesis vs full-face SynthesisTau (<1e-13)."""
    import warnings
    from distrib_la import gemm_plan
    from ffi.fft import xla_reference
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.mpa import sigma as mpa_sigma
    from gw.subtile_stream import green_operand_program
    from symmetry_maps import QirrOperator, SymMaps, device_load_tables, project_little_group_operator

    meta, header, tables = _build_symmetric_fixture(mesh, include_non_trivial_lg=True, trs_measured=True)
    nq, m, kmax = int(header["n_q_irr"]), int(meta.mu_basis.n_packed), int(header["Kmax"])
    px = int(mesh.shape["x"])
    nb, nb_sig, ns = 4, 4, 1
    kgrid = (2, 2, 1)
    fft_grid = (4, 4, 2)
    kf = np.stack(np.unravel_index(np.arange(4), kgrid), axis=1) / np.asarray(kgrid, np.float64)[None, :]
    wfn_stub = SimpleNamespace(
        trs_holds=False,
        ntran=1,
        kgrid=np.asarray(kgrid, np.int32),
        nkpts=int(kf.shape[0]),
        kpoints=kf,
        sym_matrices=np.eye(3, dtype=np.int64)[None],
        shift=np.zeros(3, np.float64),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sym = SymMaps(wfn_stub)
    cidx = np.stack(np.unravel_index(np.arange(m), fft_grid), axis=1).astype(np.int32)
    k_unfold_plan = build_centroid_k_unfold_plan(sym, cidx, fft_grid, mesh, nspinor=ns, parent_k_frac=kf)
    n_kpar = int(k_unfold_plan.n_parent)

    rng = np.random.default_rng(909 + px)
    psi_l = (rng.normal(size=(n_kpar, ns, m, nb)) + 1j * rng.normal(size=(n_kpar, ns, m, nb))) / 3.0
    psi_r = np.transpose(psi_l, (0, 3, 1, 2)).copy()
    psi_pl = np.transpose(psi_l, (0, 3, 1, 2)).copy()
    psi_pr = np.transpose(psi_l, (0, 1, 2, 3)).copy()
    e_a = rng.uniform(-0.8, 0.8, size=(n_kpar, nb))
    mask_a = np.ones((n_kpar, nb), dtype=bool)
    b_np = (rng.normal(size=(nq, m, 1, kmax)) + 1j * rng.normal(size=(nq, m, 1, kmax))) / 4.0
    poles_np = (0.6 + np.arange(nq)[:, None] * 0.2 + np.arange(kmax)[None, :] * 0.1) ** 2
    intervals_np = np.array([[0, kmax], [1, kmax - 1], [0, kmax - 2]], dtype=np.int32)

    q_wedge = QirrOperator(
        values=None,
        irr_idx=np.asarray(header["qirr"]["irr_idx_q"], np.int32),
        sym_idx=np.asarray(header["qirr"]["sym_idx_q"], np.int32),
        sym_perm=np.asarray(tables["packed_perm"], np.int32),
        L_table=np.asarray(tables["wraps"], np.int32),
        q_irr_frac=np.asarray(header["qirr"]["q_irr_frac"], np.float64),
        n_sym_spatial=int(header["qirr"]["n_sym_spatial"]),
        full_rows=np.asarray(header["q_irr_full_idx"], np.int32),
        trs_rule="pair_transpose",
    )
    w_load = device_load_tables(q_wedge.load_tables(mesh), mesh)
    specs = mpa_sigma._tangential_factor_specs("axis")
    b_x = jax.device_put(b_np, NamedSharding(mesh, specs[0]))
    b_y = jax.device_put(b_np, NamedSharding(mesh, specs[1]))
    poles_d = jax.device_put(poles_np, NamedSharding(mesh, P()))
    iv_d = jax.device_put(intervals_np, NamedSharding(mesh, P()))

    grid = tuple(header["grid"])
    qids = np.asarray(header["q_irr_full_idx"])
    qfrac = np.stack(np.unravel_index(qids, grid), axis=1) / np.asarray(grid, np.float64)[None, :]
    gemm_full = gemm_plan(mesh, m=m, k=kmax, n=m, nq=nq, dtype=np.complex128,
                          layout="axis", enable_active_range=True, warmup=False)

    def full_w_kernel(factors_by_panel, poles_by_panel, intervals, load, e_ref, t_node):
        plus, tr = mpa_sigma.synthesize_tangential_parents(
            *factors_by_panel[0], poles_by_panel[0], intervals, e_ref, t_node,
            mesh_xy=mesh, gemm=gemm_full, layout="axis", active_range=True)
        w, wt = project_little_group_operator(
            plus, transposed_partner=tr, q_full_idx=qids, q_irr_frac=qfrac,
            sym_mats_k=np.asarray(header["operations"]["rotation"]),
            sym_perm=np.asarray(tables["packed_perm"], dtype=np.int32),
            L_table=np.asarray(tables["wraps"], dtype=np.int32),
            active_symmetry_rows=np.asarray(header["operations"]["authorized_rows"], dtype=np.int32),
            kgrid=grid, n_sym_spatial=int(header["qirr"]["n_sym_spatial"]),
            mesh=mesh, active_mask=meta.mu_basis.active_mask, fixed_q_trs=True)
        return w, wt, load

    face_kwargs = dict(
        layout="face",
        face_shape=(n_kpar, nb, m, ns),
        face_band_extent=nb_sig,
        energy_windows=False,
        k_unfold_plan=k_unfold_plan,
    )
    sigma_axis = SimpleNamespace(carrier=nb_sig)
    placed = green_operand_program(mesh, "axis")(
        jax.device_put(psi_l, NamedSharding(mesh, P(None, None, "x", "y"))),
        jax.device_put(psi_r, NamedSharding(mesh, P(None, "x", None, "y"))),
        jax.device_put(psi_pl, NamedSharding(mesh, P(None, "x", None, "y"))),
        jax.device_put(psi_pr, NamedSharding(mesh, P(None, None, "x", "y"))),
    )
    e_d = jax.device_put(e_a, NamedSharding(mesh, P()))
    m_d = jax.device_put(mask_a, NamedSharding(mesh, P()))
    e_ref_a, e_ref_b, t_node = jnp.float64(0.1), jnp.float64(0.2), jnp.complex128(0.4 + 0.08j)

    with xla_reference():
        for brackets in (None, ((0, 2), (2, 4))):
            spec = SimpleNamespace(
                sigma_axis=sigma_axis, brackets=brackets, bracketed=brackets is not None,
                face_kwargs=face_kwargs, k_unfold_plan=k_unfold_plan, defer_finish=False,
            )
            syn_full = mpa_sigma.WSynthesis(
                full_w_kernel,
                lambda _sp, iv: (((b_x, b_y),), (poles_d,), iv, w_load),
                lambda: (((b_x, b_y),), (poles_d,)),
                lambda _r=None: None,
                0, ("test-full", px, brackets),
            )
            syn_full.q_wedge = q_wedge
            syn_full._row_synth = None

            syn_row = mpa_sigma.WSynthesis(
                full_w_kernel,
                lambda _sp, iv: (((b_x, b_y),), (poles_d,), iv, w_load),
                lambda: (((b_x, b_y),), (poles_d,)),
                lambda _r=None: None,
                0, ("test-row", px, brackets),
            )
            syn_row.q_wedge = q_wedge
            syn_row._row_synth = dict(
                header=header, layout="axis", width=kmax, n_chunks=1, chunked=False,
                panels=(dict(span=(0, nq), count=nq, tables=tables),),
                weights_fn=mpa_sigma._tangential_weights, row_window=4, nq=nq, m=m,
                factor_specs=specs, tile_bytes=16 * 4 * 400,  # forces R=4 (< L) multi-pass row scan
            )

            tau_full = mpa_sigma._build_scalar_synthesis_tau(spec, syn_full, placed, "axis", meta, mesh)
            tau_row = mpa_sigma._build_scalar_synthesis_tau(spec, syn_row, placed, "axis", meta, mesh)
            assert tau_full._row_spatial_for is None
            assert tau_row._row_spatial_for is not None

            args_f = tau_full.window_arguments(placed[0], placed[2], e_d, m_d, e_ref_a, e_ref_b, "cond", iv_d)
            args_r = tau_row.window_arguments(placed[0], placed[2], e_d, m_d, e_ref_a, e_ref_b, "cond", iv_d)
            out_full = np.asarray(tau_full.window_kernel("cond")(*args_f, t_node, jnp.int32(1)))
            out_row = np.asarray(tau_row.window_kernel("cond")(*args_r, t_node, jnp.int32(1)))
            np.testing.assert_allclose(out_row, out_full, rtol=1e-13, atol=1e-13)


def test_tangential_row_sigma_end_to_end_parity_p1():
    _check_tangential_row_sigma_end_to_end(_make_mesh(1, 1))


def _p4_tangential_row_sigma_e2e():
    _check_tangential_row_sigma_end_to_end(_make_mesh(2, 2))


def test_tangential_row_sigma_end_to_end_parity_p4():
    _run_p4_control("tangential_row_sigma_e2e")


# ============================================================================
# Task 4: Composable TileAxis / TileGrid2D in subtile_stream.py
# ============================================================================

def test_tile_grid_2d_1d_fast_path_and_zero_scan_single_tile():
    from gw.subtile_stream import TileAxis, TileGrid2D, plan_tile_grid_2d, stream_tile_grid_2d

    col_cuts_called = False

    def _col_cuts():
        nonlocal col_cuts_called
        col_cuts_called = True
        return (4, 8, 12)

    # Case 1: whole tile fits -> 1 tile, zero lax.scan in jaxpr, col_cuts never called.
    g_whole = plan_tile_grid_2d(16, 16, (4, 8, 12), _col_cuts, bytes_per_pair=16, tile_bytes=16 * 16 * 16)
    assert isinstance(g_whole, TileGrid2D) and isinstance(g_whole.row, TileAxis)
    assert len(g_whole) == 1 and not g_whole.is_2d
    assert g_whole.row.starts == (0,) and g_whole.col.starts == (0,)
    assert not col_cuts_called

    jaxpr = jax.make_jaxpr(
        lambda x: stream_tile_grid_2d(g_whole, jnp.zeros((), jnp.float64), lambda acc, r, c: acc + x.sum())
    )(jnp.ones((4, 4), jnp.float64))
    assert all(eqn.primitive.name != "scan" for eqn in jaxpr.jaxpr.eqns)

    # Case 2: 1D row strip fits -> rows split, col.starts == (0,), col_cuts still never called.
    g_1d = plan_tile_grid_2d(16, 16, (4, 8, 12), _col_cuts, bytes_per_pair=16, tile_bytes=4 * 16 * 16)
    assert len(g_1d.row.starts) == 4
    assert g_1d.col.starts == (0,) and g_1d.col.width == 16 and not g_1d.is_2d
    assert not col_cuts_called


def test_tile_grid_2d_forced_2d_cascade_and_parity():
    from gw.subtile_stream import plan_tile_grid_2d, stream_tile_grid_2d

    rng = np.random.default_rng(4242)
    mu_loc, nu_loc, na, nb = 13, 14, 5, 6
    row_cuts = (4, 9)           # non-uniform orbit spans: 4, 5, 4 -> R = 5
    col_cuts = (3, 7, 10)       # non-uniform orbit spans: 3, 4, 3, 4 -> C = 4

    L_mat = jnp.asarray(rng.normal(size=(na, mu_loc)) + 1j * rng.normal(size=(na, mu_loc)))
    A_mat = jnp.asarray(rng.normal(size=(mu_loc, nu_loc)) + 1j * rng.normal(size=(mu_loc, nu_loc)))
    R_mat = jnp.asarray(rng.normal(size=(nu_loc, nb)) + 1j * rng.normal(size=(nu_loc, nb)))
    ref = np.asarray(L_mat @ A_mat @ R_mat)

    # Test all three regimes: whole (1x1), 1D row strips (3x1), and forced 2D cascade (3x4).
    for tile_bytes, expect_2d in (
        (mu_loc * nu_loc * 16, False),   # 1x1 whole
        (5 * nu_loc * 16, False),        # 1D row strips: R=5 fits at full nu_loc=14
        (5 * 4 * 16, True),              # 2D cascade: even R=5 x nu_loc=14 exceeds tile_bytes -> splits col!
    ):
        grid = plan_tile_grid_2d(mu_loc, nu_loc, row_cuts, col_cuts, bytes_per_pair=16, tile_bytes=tile_bytes)
        assert grid.is_2d is expect_2d
        if expect_2d:
            assert len(grid.row.starts) > 1 and len(grid.col.starts) > 1
        else:
            assert grid.col.starts == (0,)

        R, C = grid.row.width, grid.col.width

        @jax.jit
        def contract(L_m, A_m, R_m):
            def body(acc, r_win, c_win):
                rs, rlo, rhi = r_win
                cs, clo, chi = c_win
                l_sl = jax.lax.dynamic_slice_in_dim(L_m, rs, R, axis=1)
                a_sl = jax.lax.dynamic_slice(A_m, (rs, cs), (R, C))
                r_sl = jax.lax.dynamic_slice_in_dim(R_m, cs, C, axis=0)
                rmask = (jnp.arange(R) >= rlo) & (jnp.arange(R) < rhi)
                cmask = (jnp.arange(C) >= clo) & (jnp.arange(C) < chi)
                a_live = jnp.where(rmask[:, None] & cmask[None, :], a_sl, 0.0)
                return acc + (l_sl @ a_live) @ r_sl

            return stream_tile_grid_2d(grid, jnp.zeros((na, nb), jnp.complex128), body)

        got = np.asarray(contract(L_mat, A_mat, R_mat))
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


_P4_CONTROLS = {
    "local_coulomb": _p4_local_coulomb,
    "dyson_parity": _p4_dyson_parity,
    "tangential_row_synth": _p4_tangential_row_synthesis,
    "tangential_row_sigma_e2e": _p4_tangential_row_sigma_e2e,
}

if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--p4":
        _P4_CONTROLS[sys.argv[2]]()
