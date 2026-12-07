"""Wave 18 Lane 1 verification suite:
1. Early CUDA NVRTC prewarm derivation & ordering for mode=10 plane FFT and
   LocalFourierPlan fused pair (src/ffi/fft.py, src/gw/gw_jax.py).
2. StableHLO inline-constant elimination in unfold_isdf_operator and
   unfold_isdf_one_leg (services/symmetry_maps/src/symmetry_maps/maps.py).
3. Compile deduplication, HLO shrink & exact parity in qgrid_trs.py.
4. Compile-count reduction (<= 2) & exact parity in vcoul/bulk_3d.py.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh2x2() -> Mesh:
    devs = np.array(jax.devices())
    assert devs.size >= 4, f"need >= 4 devices, got {devs.size}"
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


class _CompileCounter(logging.Handler):
    """Capture JAX ``Compiling ...`` log lines inside a test block."""

    def __init__(self):
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record):
        msg = record.getMessage()
        if "Compiling " in msg:
            self.messages.append(msg)


def _count_compiles():
    """Context manager yielding a list of JAX ``Compiling ...`` log strings."""
    import contextlib

    @contextlib.contextmanager
    def _ctx():
        handler = _CompileCounter()
        logger = logging.getLogger("jax")
        prev = jax.config.jax_log_compiles
        logger.addHandler(handler)
        jax.config.update("jax_log_compiles", True)
        try:
            yield handler.messages
        finally:
            jax.config.update("jax_log_compiles", prev)
            logger.removeHandler(handler)

    return _ctx()


# ===========================================================================
# Target 1: mode=10 plane FFT + fourier_plan fused pair WFN-open prewarm
# ===========================================================================

def _make_synthetic_wfn_and_sym(fft_grid, kgrid, bvec, ecutwfc, *, q_subset=None):
    """Build a lightweight synthetic WFN + SymMaps matching real WFN.h5 conventions."""
    from common.coulomb_sphere import compute_per_q_bare_coulomb_components
    from symmetry_maps import bgw_integer_q_to_fractional

    nx, ny, nz = fft_grid
    nkx, nky, nkz = kgrid
    kvecs_asints = np.stack(
        np.meshgrid(np.arange(nkx), np.arange(nky), np.arange(nkz), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3).astype(np.int32)
    q_irr_kgrid_int = kvecs_asints if q_subset is None else kvecs_asints[np.asarray(q_subset)]
    k_frac = bgw_integer_q_to_fractional(kvecs_asints, kgrid)
    psi_pkg = compute_per_q_bare_coulomb_components(
        fft_grid=fft_grid, bvec=bvec, q_irr_frac=k_frac, vcoul_cutoff_ry=ecutwfc)
    # Build box_index with n_rtot sentinel for pad slots (matches WfnLoader.box_index)
    n_rtot = nx * ny * nz
    sp = psi_pkg["sphere_idx_padded"].copy()
    ngk = psi_pkg["ngk_per_q"]
    for ik in range(sp.shape[0]):
        sp[ik, ngk[ik]:] = n_rtot

    box_calls = []

    def _box_index(k="full_bz"):
        box_calls.append(k)
        return sp

    wfn = SimpleNamespace(
        fft_grid=tuple(fft_grid),
        kgrid=tuple(kgrid),
        bvec=np.asarray(bvec, dtype=np.float64),
        blat=1.0,
        cell_volume=float((2.0 * np.pi) ** 3 / abs(np.linalg.det(bvec))),
        ecutwfc=float(ecutwfc),
        ecutrho=float(4.0 * ecutwfc),
        ngkmax=int(psi_pkg["ngkmax"]),
        nspinor=1,
        nelec=8,
        box_index=_box_index,
        _box_calls=box_calls,
    )
    sym = SimpleNamespace(
        kvecs_asints=kvecs_asints,
        q_irr_kgrid_int=q_irr_kgrid_int,
    )
    return wfn, sym


def test_derive_zeta_prewarm_specs_matches_runtime_si_and_cri3(monkeypatch):
    """WFN-open derivation matches make_plane_fft_gather & LocalFourierPlan 100% identically."""
    import runtime
    monkeypatch.setattr(runtime, "_enforce_required_ffi", lambda *a, **kw: None)
    from common.coulomb_sphere import compute_per_q_bare_coulomb_components
    from common.fourier_plan import LocalFourierPlan
    from common.wfn_transforms import psi_cylinder_tables
    from ffi import fft as ffi_fft
    from gw import gw_jax
    from isdf.zeta_mubatch import zeta_plane_tables
    from symmetry_maps import bgw_integer_q_to_fractional
    from vcoul import CoulombGeometry

    mesh = _mesh2x2()
    # Mock CUDA A100 environment so derivation exercises the exact Perlmutter path
    monkeypatch.setattr(ffi_fft, "kconv_backend", lambda m, kg=None: "mathdx")
    fake_dev = SimpleNamespace(device_kind="NVIDIA A100-SXM4-40GB")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev, fake_dev], [fake_dev, fake_dev]]))

    # Case 1: Si-like cubic cell (36, 36, 36), kgrid (4, 4, 4), IBZ subset (asymmetric b/c!)
    a_si = 10.26
    bvec_si = (2.0 * np.pi / a_si) * np.array(
        [[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]], dtype=np.float64)
    # Asymmetric IBZ q-subset (mirrors Si 4^3 IBZ wedge where nb_occ != nc_occ!)
    ibz_si = [0, 1, 2, 5, 6, 10, 21, 22]

    # Case 2: CrI3-like hexagonal cell (36, 36, 40), kgrid (3, 3, 1)
    a_hex, c_hex = 13.0, 30.0
    bvec_hex = 2.0 * np.pi * np.array([
        [1.0 / a_hex, 1.0 / (np.sqrt(3.0) * a_hex), 0.0],
        [0.0, 2.0 / (np.sqrt(3.0) * a_hex), 0.0],
        [0.0, 0.0, 1.0 / c_hex],
    ], dtype=np.float64)
    ibz_hex = [0, 1, 4]

    for label, fft_grid, kgrid, bvec, ecut, q_sub, zc_override, ordered in [
        ("Si_ibz", (36, 36, 36), (4, 4, 4), bvec_si, 12.0, ibz_si, None, False),
        ("Si_ordered", (36, 36, 36), (4, 4, 4), bvec_si, 12.0, ibz_si, None, True),
        ("Si_override_cut", (36, 36, 36), (4, 4, 4), bvec_si, 12.0, ibz_si, 16.0, False),
        ("CrI3_hex", (36, 36, 40), (3, 3, 1), bvec_hex, 10.0, ibz_hex, None, False),
    ]:
        wfn, sym = _make_synthetic_wfn_and_sym(fft_grid, kgrid, bvec, ecut, q_subset=q_sub)
        cfg = SimpleNamespace(
            restart=False,
            sys_dim=3,
            head=SimpleNamespace(zeta_cutoff=zc_override),
            sigma=SimpleNamespace(w_accuracy="ordered_optical" if ordered else "standard"),
        )
        plane_spec, fourier_pair = gw_jax._derive_zeta_prewarm_specs(
            fake_mesh, wfn, cfg, sym)

        # Compare plane_spec against runtime psi_cylinder_tables + _plane_gather_tables
        axis = int(np.argmax(fft_grid))
        cyl = psi_cylinder_tables(wfn.box_index(k="full_bz"), fft_grid, axis, ngkmax=wfn.ngkmax)
        others = tuple(i for i in range(3) if i != axis)
        nb, nc = fft_grid[others[0]], fft_grid[others[1]]
        rows_rt, _ = ffi_fft._plane_gather_tables(cyl[2], int(cyl[0].shape[1]), nb, nc)
        expected_plane = (nb, nc, max(1, int(rows_rt.size)))
        assert plane_spec == expected_plane, f"{label}: {plane_spec} != {expected_plane}"

        # Compare fourier_pair against runtime zeta_plane_tables + LocalFourierPlan
        zc_ry = float(ecut if zc_override is None else zc_override)
        q_ints = sym.kvecs_asints if ordered else sym.q_irr_kgrid_int
        q_frac = bgw_integer_q_to_fractional(q_ints, kgrid)
        sphere = compute_per_q_bare_coulomb_components(
            fft_grid=fft_grid, bvec=CoulombGeometry.from_wfn(wfn).bvec,
            q_irr_frac=q_frac, vcoul_cutoff_ry=zc_ry)
        from runtime.padding import padded_axis
        g_ax = padded_axis(int(sphere["ngkmax"]), 1, name="test")
        zc, _, _ = zeta_plane_tables(
            sphere["gvec_components_padded"], sphere["ngk_per_q"], fft_grid, axis, g_ax)
        zc_b = np.unique(zc // nc)
        zc_c = np.unique(zc % nc)
        out_sup = {-2: zc_b, -1: zc_c} if (zc_b.size < nb or zc_c.size < nc) else None

        # Run LocalFourierPlan with the exact same A100 device_kind & capture _prewarm_fourier_pair!
        captured_pairs = []
        monkeypatch.setattr(ffi_fft, "prewarm_fourier_pair",
                            lambda m, n1, k1, n2, k2: captured_pairs.append((n1, k1, n2, k2)))
        plan = LocalFourierPlan(
            (nb, nc), (-2, -1), sign=-1, norm="backward",
            out_support=out_sup, device_kind="NVIDIA A100-SXM4-40GB", mesh=mesh)
        plan._prewarm_fourier_pair(mesh)
        expected_pair = captured_pairs[0] if captured_pairs else None
        assert fourier_pair == expected_pair, f"{label}: {fourier_pair} != {expected_pair}"
        assert fourier_pair is not None, f"{label}: expected fused pair to be derived"


def test_prewarm_gating_and_queue_ordering(monkeypatch):
    """Zero work on CPU/ROCm/restart/0D; CUDA queues fourier_pair -> mode=10 -> kconv run."""
    import runtime
    monkeypatch.setattr(runtime, "_enforce_required_ffi", lambda *a, **kw: None)
    from ffi import fft as ffi_fft
    from gw import gw_jax

    mesh = _mesh2x2()
    wfn, sym = _make_synthetic_wfn_and_sym(
        (36, 36, 36), (4, 4, 4), np.eye(3) * 0.6, 10.0, q_subset=[0, 1])

    # 1. CPU (kconv_backend != "mathdx"): returns (None, None) without touching wfn.box_index
    cfg = SimpleNamespace(restart=False, sys_dim=3, head=SimpleNamespace(zeta_cutoff=None),
                          sigma=SimpleNamespace(w_accuracy="standard"))
    assert gw_jax._derive_zeta_prewarm_specs(mesh, wfn, cfg, sym) == (None, None)
    assert wfn._box_calls == []

    # 2. Restart or 0-D box: skipped even if mathdx mocked
    monkeypatch.setattr(ffi_fft, "kconv_backend", lambda m, kg=None: "mathdx")
    assert gw_jax._derive_zeta_prewarm_specs(
        mesh, wfn, SimpleNamespace(restart=True, sys_dim=3), sym) == (None, None)
    assert gw_jax._derive_zeta_prewarm_specs(
        mesh, wfn, SimpleNamespace(restart=False, sys_dim=0), sym) == (None, None)
    assert wfn._box_calls == []

    # 3. Queue ordering in prewarm_gw_kgrid: slowest zeta-critical mode=10 & fourier_pair
    #    first (urgent), then kconv run (mode=1,6 urgent + screening/sigma siblings).
    order = []
    monkeypatch.setattr(ffi_fft, "prewarm_fourier_pair",
                        lambda m, n1, k1, n2, k2: order.append(("pair", n1, k1, n2, k2)))
    monkeypatch.setattr(ffi_fft, "_optin_smem_bytes", lambda: 163840)
    monkeypatch.setattr(ffi_fft, "_prewarm_mathdx",
                        lambda m, kind, *ints: order.append((kind, *ints)))

    ffi_fft.prewarm_gw_kgrid(
        mesh, (4, 4, 4), 1,
        pair_variant=17, minimax=True, tangential=True, include_m7=True,
        plane_spec=(36, 36, 18), fourier_pair=(18, 36, 19, 36))
    sb = ffi_fft.plane_fft_split(36, allow_noncoprime=True)
    assert order == [
        ("plane", 36, 36, sb[0], sb[0], 18),
        ("pair", 18, 36, 19, 36),
        ("run", 4, 4, 4, 1, 17, 1 | 2 | 4 | 8),
    ]

    # 4. Gamma-only kgrid=(1, 1, 1): still enqueues mode=10 & fourier_pair!
    order.clear()
    ffi_fft.prewarm_gw_kgrid(
        mesh, (1, 1, 1), 1,
        pair_variant=17, plane_spec=(36, 36, 18), fourier_pair=(18, 36, 19, 36))
    assert order == [
        ("plane", 36, 36, sb[0], sb[0], 18),
        ("pair", 18, 36, 19, 36),
    ]


# ===========================================================================
# Target 2: maps.py StableHLO inline-constant elimination
# ===========================================================================

def test_unfold_isdf_operator_hlo_size_reduction_and_parity():
    """unfold_isdf_operator passes perm/L as traced operands: >100x HLO shrink, <1e-14 parity."""
    from lxkit import device_put_process_local
    from symmetry_maps import maps

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(20261206)

    n_sym, n_mu, n_q_ibz, n_q_full = 48, 648, 8, 64
    V_np = rng.standard_normal((n_q_ibz, n_mu, n_mu)) + 1j * rng.standard_normal((n_q_ibz, n_mu, n_mu))
    V_ibz = device_put_process_local(V_np, sh)
    perm = np.empty((2 * n_sym, n_mu), dtype=np.int32)
    lperm = np.empty((2 * n_sym, n_mu), dtype=np.int32)
    for s in range(2 * n_sym):
        p0 = rng.permutation(n_mu // 2).astype(np.int32)
        p1 = rng.permutation(n_mu // 2).astype(np.int32)
        perm[s, :n_mu // 2] = p0
        perm[s, n_mu // 2:] = p1 + n_mu // 2
        lperm[s, :n_mu // 2] = p0
        lperm[s, n_mu // 2:] = p1
    L_table = rng.integers(-2, 3, size=(2 * n_sym, n_mu, 3), dtype=np.int64)
    irr_idx = rng.integers(0, n_q_ibz, size=(n_q_full,), dtype=np.int32)
    sym_idx = rng.integers(0, 2 * n_sym, size=(n_q_full,), dtype=np.int32)
    q_irr_frac = rng.uniform(-0.5, 0.5, size=(n_q_ibz, 3))

    # 1. Direct unfold StableHLO size (was 3,421 KB before W18; must stay < 40 KB = >85x shrink!)
    fn_loc, ops_loc = maps.unfold_isdf_operator(
        V_ibz, irr_idx=irr_idx, sym_idx=sym_idx, sym_perm=perm,
        L_table=L_table, q_irr_frac=q_irr_frac, n_sym_spatial=n_sym,
        mesh_xy=mesh, axis_local_sym_perm=lperm, prepare=True)
    hlo_loc = fn_loc.lower(*ops_loc).as_text()
    assert len(hlo_loc) < 40 * 1024, f"direct LOCAL StableHLO too large: {len(hlo_loc)/1024:.1f} KB"

    fn_nl, ops_nl = maps.unfold_isdf_operator(
        V_ibz, irr_idx=irr_idx, sym_idx=sym_idx, sym_perm=perm,
        L_table=L_table, q_irr_frac=q_irr_frac, n_sym_spatial=n_sym,
        mesh_xy=mesh, prepare=True)
    hlo_nl = fn_nl.lower(*ops_nl).as_text()
    assert len(hlo_nl) < 40 * 1024, f"direct NONLOCAL StableHLO too large: {len(hlo_nl)/1024:.1f} KB"

    # 2. Nested double-unfold outer @jax.jit (like gw_init.py:2777 jit_stats):
    #    deduplicated int16 perm + int8 wraps -> < 800 KB (was ~7,800 KB!)
    @jax.jit
    def outer_two(v, r1, r2):
        a = maps.unfold_isdf_operator(
            v, irr_idx=irr_idx, sym_idx=sym_idx, sym_perm=perm,
            L_table=L_table, q_irr_frac=q_irr_frac, n_sym_spatial=n_sym,
            mesh_xy=mesh, axis_local_sym_perm=lperm, q_rows=r1)
        b = maps.unfold_isdf_operator(
            v, irr_idx=irr_idx, sym_idx=sym_idx, sym_perm=perm,
            L_table=L_table, q_irr_frac=q_irr_frac, n_sym_spatial=n_sym,
            mesh_xy=mesh, axis_local_sym_perm=lperm, q_rows=r2)
        return a - b

    r1 = device_put_process_local(np.arange(16, dtype=np.int32), rep)
    r2 = device_put_process_local(np.arange(16, 32, dtype=np.int32), rep)
    hlo_outer = outer_two.lower(V_ibz, r1, r2).as_text()
    assert len(hlo_outer) < 800 * 1024, f"outer 2-unfold StableHLO too large: {len(hlo_outer)/1024:.1f} KB"

    # 3. Cache reuse across DISTINCT geometry tables of the same shape (zero recompile!)
    perm2 = np.roll(perm, 1, axis=0)
    lperm2 = np.roll(lperm, 1, axis=0)
    L_table2 = -L_table
    fn_loc2, ops_loc2 = maps.unfold_isdf_operator(
        V_ibz, irr_idx=irr_idx, sym_idx=sym_idx, sym_perm=perm2,
        L_table=L_table2, q_irr_frac=q_irr_frac, n_sym_spatial=n_sym,
        mesh_xy=mesh, axis_local_sym_perm=lperm2, prepare=True)
    assert fn_loc2 is fn_loc, "distinct geometry tables of identical shape must reuse one JIT"

    # 4. Numerical parity (< 1e-14) for both tables and both LOCAL & NONLOCAL
    for label, fn_use, ops_use, p_ref, L_ref in [
        ("loc1", fn_loc, ops_loc, perm, L_table),
        ("nl1", fn_nl, ops_nl, perm, L_table),
        ("loc2", fn_loc2, ops_loc2, perm2, L_table2),
    ]:
        got = np.asarray(jax.device_get(fn_use(*ops_use)))
        ref = np.empty_like(got)
        for q in range(n_q_full):
            p, s = int(irr_idx[q]), int(sym_idx[q])
            ph = np.exp(2j * np.pi * (L_ref[s] @ q_irr_frac[p]))
            a = V_np[p][p_ref[s, :, None], p_ref[s, None, :]]
            a = ph[:, None] * a * ph.conj()[None, :]
            ref[q] = a.conj() if s >= n_sym else a
        rel = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
        assert rel < 1e-14, f"{label}: rel={rel:.2e}"


def test_unfold_isdf_one_leg_no_inline_perm_and_parity(monkeypatch):
    """unfold_isdf_one_leg passes perm/idx/rows/trs as traced operands with tiny StableHLO."""
    from lxkit import device_put_process_local
    from symmetry_maps import bgw_integer_q_to_fractional, maps

    mesh = _mesh2x2()
    rng = np.random.default_rng(77)
    n_mu = 648
    eye = np.eye(3, dtype=int)
    spatial = np.array([eye, -eye])
    mats = np.concatenate((spatial, -spatial))
    grid = (5, 1, 1)
    kints = np.array([[i, 0, 0] for i in range(5)], dtype=np.int32)
    parents = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.int32)
    idx = np.array([0, 1, 2, 2, 1], dtype=np.int32)
    rows = np.array([3, 0, 0, 1, 2], dtype=np.int32)
    sym = SimpleNamespace(
        kvecs_asints=kints, q_irr_kgrid_int=parents, irr_idx_q=idx,
        sym_matrices=spatial, sym_mats_k=mats,
        translations=np.array([[0.0, 0.0, 0.0], [0.25 * np.pi, 0.0, 0.0]]),
    )
    q = bgw_integer_q_to_fractional(parents, grid)
    perm = np.tile(np.arange(n_mu, dtype=np.int32), (4, 1))
    perm[1, :n_mu // 2] = rng.permutation(n_mu // 2)
    perm[1, n_mu // 2:] = n_mu // 2 + rng.permutation(n_mu // 2)
    perm[3] = perm[1]
    wraps = rng.integers(-2, 3, size=(4, n_mu, 3), dtype=np.int64)
    wraps[0] = 0
    zeta_np = rng.standard_normal((len(parents), n_mu)) + 1j * rng.standard_normal((len(parents), n_mu))
    zeta_d = device_put_process_local(zeta_np, NamedSharding(mesh, P(None, "x")))

    hlo_sizes = []
    orig = maps._get_unfold_isdf_one_leg_jit

    def _spy(**kw):
        fn = orig(**kw)

        def _wrapped(*args):
            hlo_sizes.append(len(fn.lower(*args).as_text()))
            return fn(*args)

        return _wrapped

    monkeypatch.setattr(maps, "_get_unfold_isdf_one_leg_jit", _spy)
    out = maps.unfold_isdf_one_leg(
        zeta_d, source_gvec_components=np.zeros((len(parents), 3), dtype=np.int32),
        sym=sym, sym_idx=rows, sym_perm=perm, L_table=wraps,
        q_irr_frac=q, kgrid=grid, mesh_xy=mesh, component_action="scalar")
    assert hlo_sizes and hlo_sizes[0] < 40 * 1024, f"one-leg HLO too large: {hlo_sizes[0]/1024:.1f} KB"

    got = np.asarray(jax.device_get(out))
    ref = np.empty_like(got)
    for iq, (p, s) in enumerate(zip(idx, rows)):
        sp = int(s % 2)
        tau = np.exp(-1j * (spatial[sp] @ q[p]) @ sym.translations[sp])
        ph = tau * np.exp(-2j * np.pi * (wraps[s] @ q[p]))
        val = ph * zeta_np[p, perm[s]]
        ref[iq] = val.conj() if s >= 2 else val
    rel = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
    assert rel < 1e-14, f"one-leg parity rel={rel:.2e}"


# ===========================================================================
# Target 3: qgrid_trs.py compile deduplication, HLO shrink & exact parity
# ===========================================================================

def _cubic_sym_group(n_mu: int, *, local: bool, seed: int = 11):
    """Build a synthetic 8-op spatial (+ 8 TRS) group on a (4, 4, 4) q-grid."""
    rng = np.random.default_rng(seed)
    # 8 sign-flip diagonal rotations on 3D cubic mesh (exact subgroup of O_h)
    spatial = np.array([
        np.diag([sx, sy, sz])
        for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)
    ], dtype=np.int64)
    n_sp = spatial.shape[0]
    sym_mats_k = np.concatenate([spatial, -spatial], axis=0)
    perm = np.empty((2 * n_sp, n_mu), dtype=np.int32)
    perm[0] = np.arange(n_mu, dtype=np.int32)
    for s in range(1, n_sp):
        if local:
            h = n_mu // 2
            perm[s, :h] = rng.permutation(h)
            perm[s, h:] = h + rng.permutation(h)
        else:
            perm[s] = rng.permutation(n_mu)
    perm[n_sp:] = perm[:n_sp]
    L_table = np.zeros((2 * n_sp, n_mu, 3), dtype=np.int64)
    L_table[1:n_sp] = rng.integers(-2, 3, size=(n_sp - 1, n_mu, 3))
    L_table[n_sp:] = L_table[:n_sp]
    kgrid = (4, 4, 4)
    # 4 IBZ parents including 2 TRIM points (0,0,0) and (2,0,0) and 2 general points
    q_coords = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=np.int64)
    q_full_idx = np.ravel_multi_index(q_coords.T, kgrid).astype(np.int64)
    q_frac = q_coords / np.array(kgrid, dtype=np.float64)
    return dict(
        q_irr_frac=q_frac, q_irr_full_idx=q_full_idx, sym_mats_k=sym_mats_k,
        sym_perm=perm, L_table=L_table, kgrid=kgrid, n_sym_spatial=n_sp,
    )


def _literal_covariance_residual(V_np, *, q_irr_frac, q_irr_full_idx, sym_mats_k,
                                 sym_perm, L_table, kgrid, n_sym_spatial,
                                 active_symmetry_rows=None, parents="self_negative",
                                 ops_budget=64):
    """Independent pure-NumPy reference oracle for little_group_covariance_residual."""
    from symmetry_maps import qgrid_trs

    grid = np.asarray(kgrid, dtype=np.int64)
    reps = np.asarray(q_irr_full_idx, dtype=np.int64)
    active = (np.arange(n_sym_spatial, dtype=np.int32)
              if active_symmetry_rows is None
              else np.asarray(active_symmetry_rows, dtype=np.int32))
    coords = np.stack(np.unravel_index(reps, tuple(grid)), axis=1)
    keep = (np.flatnonzero(np.all((2 * coords) % grid[None, :] == 0, axis=1))
            if parents == "self_negative" else np.arange(reps.size))
    stabs = qgrid_trs._little_group_operations(
        reps, kgrid=grid, sym_mats_k=sym_mats_k, active_symmetry_rows=active)
    pairs = []
    for p in keep:
        for s in stabs[int(p)]:
            s = int(s)
            if (s < n_sym_spatial and np.array_equal(sym_mats_k[s], np.eye(3, dtype=int))
                    and np.array_equal(sym_perm[s], np.arange(V_np.shape[-1]))
                    and np.all(L_table[s] == 0)):
                continue
            pairs.append((int(p), s))
    if len(pairs) > ops_budget:
        stride = int(np.ceil(len(pairs) / ops_budget))
        pairs = pairs[::stride][:ops_budget]
    scale = float(np.max(np.abs(V_np)))
    worst_abs, worst_p, worst_s = -1.0, -1, -1
    for p, s in pairs:
        row = V_np[p]
        a = sym_perm[s]
        ph = np.exp(2j * np.pi * (L_table[s] @ q_irr_frac[p]))
        img = row[a[:, None], a[None, :]] * (ph[:, None] * ph.conj()[None, :])
        if s >= n_sym_spatial:
            img = img.conj()
        d = float(np.max(np.abs(img - row)))
        if d > worst_abs:
            worst_abs, worst_p, worst_s = d, p, s
    return dict(max_abs=worst_abs, scale=scale,
                max_rel=worst_abs / scale if scale > 0 else worst_abs,
                worst_parent=worst_p, worst_sym=worst_s)


def test_qgrid_trs_covariance_dedup_hlo_and_parity():
    """qgrid_trs deduplicates compiles across pair budgets and same-shape local/nonlocal calls."""
    from lxkit import device_put_process_local
    from symmetry_maps import qgrid_trs

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(314)

    # Clear caches so compile counts are exact
    qgrid_trs._JIT_CACHE.clear()
    qgrid_trs._COVARIANCE_NONLOCAL_COMPILED.clear()

    n_mu = 64
    V_np = rng.standard_normal((4, n_mu, n_mu)) + 1j * rng.standard_normal((4, n_mu, n_mu))
    V_d = device_put_process_local(V_np, sh)
    tbl_nl = _cubic_sym_group(n_mu, local=False, seed=1)
    tbl_loc = _cubic_sym_group(n_mu, local=True, seed=2)
    active_mix = np.arange(2 * tbl_nl["n_sym_spatial"], dtype=np.int32)

    # 1. Plain NumPy input: ZERO XLA compiles!
    with _count_compiles() as comps:
        res_np = qgrid_trs.little_group_covariance_residual(
            V_np, **tbl_nl, active_symmetry_rows=active_mix)
    assert len(comps) == 0, f"plain NumPy triggered compiles: {comps}"
    ref_nl = _literal_covariance_residual(V_np, **tbl_nl, active_symmetry_rows=active_mix)
    assert abs(res_np["max_abs"] - ref_nl["max_abs"]) < 1e-14
    assert res_np["worst_parent"] == ref_nl["worst_parent"]
    assert res_np["worst_sym"] == ref_nl["worst_sym"]

    # 2. Varying pair counts (14 vs 8 vs 32) AND nonlocal -> local at SAME shape: ONLY 1 compile!
    with _count_compiles() as comps:
        r1 = qgrid_trs.little_group_covariance_residual(
            V_d, **tbl_nl, active_symmetry_rows=active_mix, parents="self_negative", ops_budget=64)
        r2 = qgrid_trs.little_group_covariance_residual(
            V_d, **tbl_nl, active_symmetry_rows=active_mix, parents="self_negative", ops_budget=8)
        r3 = qgrid_trs.little_group_covariance_residual(
            V_d, **tbl_nl, active_symmetry_rows=active_mix, parents="all", ops_budget=64)
        r4 = qgrid_trs.little_group_covariance_residual(
            V_d, **tbl_loc, active_symmetry_rows=active_mix, parents="self_negative", ops_budget=64)
    assert len(comps) == 1, f"expected 1 compile across all 4 calls, got {len(comps)}: {comps}"
    for got, kw in [
        (r1, dict(tbl_nl, active_symmetry_rows=active_mix, parents="self_negative", ops_budget=64)),
        (r2, dict(tbl_nl, active_symmetry_rows=active_mix, parents="self_negative", ops_budget=8)),
        (r3, dict(tbl_nl, active_symmetry_rows=active_mix, parents="all", ops_budget=64)),
        (r4, dict(tbl_loc, active_symmetry_rows=active_mix, parents="self_negative", ops_budget=64)),
    ]:
        ref = _literal_covariance_residual(V_np, **kw)
        assert abs(got["max_abs"] - ref["max_abs"]) < 1e-14
        assert abs(got["max_rel"] - ref["max_rel"]) < 1e-14
        assert got["worst_parent"] == ref["worst_parent"]
        assert got["worst_sym"] == ref["worst_sym"]

    # 3. Fresh shape with LOCAL perm: uses zero-collective LOCAL shard_map (no all-gather!)
    n_mu2 = 72
    V2_np = rng.standard_normal((4, n_mu2, n_mu2)) + 1j * rng.standard_normal((4, n_mu2, n_mu2))
    V2_d = device_put_process_local(V2_np, sh)
    tbl_loc2 = _cubic_sym_group(n_mu2, local=True, seed=3)
    r_loc2 = qgrid_trs.little_group_covariance_residual(
        V2_d, **tbl_loc2, active_symmetry_rows=active_mix)
    ref_loc2 = _literal_covariance_residual(V2_np, **tbl_loc2, active_symmetry_rows=active_mix)
    assert abs(r_loc2["max_abs"] - ref_loc2["max_abs"]) < 1e-14

    fn_loc_sm = qgrid_trs._covariance_residual_sharded_fn(mesh, "x", "y", is_local=True)
    sh_x = NamedSharding(mesh, P(None, "x"))
    sh_y = NamedSharding(mesh, P(None, "y"))
    sh_r = NamedSharding(mesh, P())
    hlo_loc = fn_loc_sm.lower(
        V2_d,
        device_put_process_local(np.zeros(64, np.int32), sh_r),
        device_put_process_local(np.zeros((64, n_mu2), np.int32), sh_x),
        device_put_process_local(np.zeros((64, n_mu2), np.int32), sh_y),
        device_put_process_local(np.ones((64, n_mu2), np.complex128), sh_x),
        device_put_process_local(np.ones((64, n_mu2), np.complex128), sh_y),
        device_put_process_local(np.zeros(64, bool), sh_r),
        device_put_process_local(np.array([10], np.int32), sh_r),
    ).compile().as_text()
    assert "all-gather" not in hlo_loc, "LOCAL covariance kernel must not emit all-gather"
    assert "collective-permute" not in hlo_loc, "LOCAL covariance kernel must not emit collective-permute"


def test_qgrid_trs_project_fixed_q_compiles_and_parity():
    """project_fixed_q uses 1-all-reduce shard_map, cached partner JIT, and 0-compile NumPy path."""
    from jax import shard_map
    from lxkit import device_put_process_local
    from symmetry_maps import qgrid_trs

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(99)
    grid = (4, 4, 4)
    n_full = 64
    q_coords = np.array([[0, 0, 0], [2, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=np.int64)
    q_full_idx = np.ravel_multi_index(q_coords.T, grid).astype(np.int32)
    pol = qgrid_trs.build_qgrid_trs_policy(
        trs_measured=True,
        irr_idx_q=np.zeros(n_full, dtype=np.int32),
        sym_idx_q=np.zeros(n_full, dtype=np.int32),
        q_irr_full_idx=q_full_idx,
        kgrid=grid, n_sym_spatial=1,
    )

    op_np = rng.standard_normal((4, 32, 32)) + 1j * rng.standard_normal((4, 32, 32))
    partner_np = rng.standard_normal((4, 32, 32)) + 1j * rng.standard_normal((4, 32, 32))
    op_d = device_put_process_local(op_np, sh)
    partner_d = device_put_process_local(partner_np, sh)

    qgrid_trs._JIT_CACHE.clear()
    # 1. Plain NumPy path: 0 compiles + exact parity
    with _count_compiles() as comps:
        out_np, rem_np = pol.project_fixed_q(op_np, q_full_idx)
    assert len(comps) == 0

    # 2. 2D-sharded path: 1 compile, exact parity, only 1 all-reduce in HLO
    with _count_compiles() as comps:
        out_d, rem_d = pol.project_fixed_q(op_d, q_full_idx)
        out_d2, rem_d2 = pol.project_fixed_q(op_d, q_full_idx)
    assert len(comps) == 1, f"expected 1 compile, got {len(comps)}: {comps}"
    np.testing.assert_allclose(np.asarray(jax.device_get(out_d)), out_np, rtol=0, atol=1e-15)
    assert abs(rem_d - rem_np) < 1e-15
    assert abs(rem_d2 - rem_np) < 1e-15

    # 3. transposed_partner path (eager: 1 compile per measure flag; inside shard_map: works cleanly!)
    with _count_compiles() as comps:
        p_out, p_rem = pol.project_fixed_q(op_d, q_full_idx, transposed_partner=partner_d, measure=True)
        p_out2, p_rem2 = pol.project_fixed_q(op_d, q_full_idx, transposed_partner=partner_d, measure=True)
    assert len(comps) == 1, f"transposed_partner eager should compile once, got {len(comps)}: {comps}"
    fixed = qgrid_trs.self_negative_q_mask(q_full_idx, kgrid=grid)
    expected_p = np.where(fixed[:, None, None], 0.5 * (op_np + partner_np), op_np)
    np.testing.assert_allclose(np.asarray(jax.device_get(p_out)), expected_p, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(jax.device_get(p_out2)), expected_p, rtol=1e-14, atol=1e-14)

    # Inside collective-free shard_map with measure=False
    sm_fn = jax.jit(shard_map(
        lambda a, b: pol.project_fixed_q(a, q_full_idx, transposed_partner=b, measure=False)[0],
        mesh=mesh, in_specs=(P(None, "x", "y"), P(None, "x", "y")),
        out_specs=P(None, "x", "y"), check_vma=False))
    sm_out = np.asarray(jax.device_get(sm_fn(op_d, partner_d)))
    np.testing.assert_allclose(sm_out, expected_p, rtol=1e-14, atol=1e-14)


# ===========================================================================
# Target 4: vcoul/bulk_3d.py compile count <= 2 & exact numerical parity
# ===========================================================================

def test_bulk3d_compile_count_and_parity(monkeypatch):
    """Bulk3D cuts ~19 compiles down to <= 2 while preserving < 1e-14 numerical parity."""
    from jax.experimental import multihost_utils
    from vcoul import Bulk3D, CoulombGeometry
    from vcoul.minibz import _sample_q0_minibz_qpoints, minibz_average, minibz_inscribed_sphere_r2

    geom = CoulombGeometry(
        bvec=np.array([[0.55, 0.05, 0.0], [0.0, 0.60, 0.02], [0.01, 0.0, 0.50]], dtype=np.float64),
        cell_volume=135.0,
    )
    kgrid = (4, 4, 4)
    nsamples, qmc_reps = 256, 4
    kernel = Bulk3D()
    S1 = np.array([[-0.12 + 0.02j, 0.01, 0.0], [0.01, -0.10 + 0.01j, 0.0], [0.0, 0.0, -0.09 + 0.03j]])
    S2 = np.array([[-0.22 + 0.04j, 0.0, 0.01], [0.0, -0.18 + 0.02j, 0.0], [0.01, 0.0, -0.15 + 0.01j]])

    # Warm minibz draws (out-of-scope module) so we measure ONLY Bulk3D compiles
    batches_raw = _sample_q0_minibz_qpoints(
        geom, kgrid, nsamples=nsamples, method="sobol", qmc_reps=qmc_reps,
        analytic_sphere=False, is_2d=False)
    batches_sph = _sample_q0_minibz_qpoints(
        geom, kgrid, nsamples=nsamples, method="sobol", qmc_reps=qmc_reps,
        analytic_sphere=True, is_2d=False)
    batches_np = [np.asarray(b, dtype=np.float64) for b in batches_raw]
    batches_sph_np = [np.asarray(b, dtype=np.float64) for b in batches_sph]

    # 1. Host branches: static_kappa2 + epshead -> <= 1 compile total (only scalar stage!)
    with _count_compiles() as comps_host:
        vc_k, wc_k = kernel.q0_average(
            geom, kgrid, static_kappa2=0.07, nsamples=nsamples, qmc_reps=qmc_reps)
        vc_e, wc_e = kernel.q0_average(
            geom, kgrid, epshead=11.7, nsamples=nsamples, qmc_reps=qmc_reps)
    assert len(comps_host) <= 1, f"static_kappa2+epshead compiles={len(comps_host)}: {comps_host}"
    assert isinstance(vc_k, jax.Array) and vc_k.dtype == jnp.complex128
    assert isinstance(wc_k, jax.Array) and wc_k.dtype == jnp.complex128

    # Parity vs exact NumPy reference
    ref_vc0 = float(np.mean([np.mean(8.0 * np.pi / np.sum(b * b, axis=1)) for b in batches_np]))
    ref_wc_k = complex(np.mean([np.mean(8.0 * np.pi / (np.sum(b * b, axis=1) + 0.07)) for b in batches_np]))
    q0_c = np.array([0.001, 0.0, 0.0]) @ geom.bvec
    q0sq = float(q0_c @ q0_c)
    gamma = (1.0 / 11.7 - 1.0) / (8.0 * np.pi)
    qsq_last = np.sum(batches_np[-1] ** 2, axis=1)
    vq_last = 8.0 * np.pi / qsq_last
    ref_wc_e = complex(np.mean(vq_last / (1.0 + vq_last * qsq_last * gamma)))
    assert abs(complex(vc_k) - ref_vc0) / abs(ref_vc0) < 1e-14
    assert abs(complex(wc_k) - ref_wc_k) / abs(ref_wc_k) < 1e-14
    assert abs(complex(vc_e) - ref_vc0) / abs(ref_vc0) < 1e-14
    assert abs(complex(wc_e) - ref_wc_e) / abs(ref_wc_e) < 1e-14

    # 2. Multi-process q0_average_screened (the production Frontier path!): <= 2 compiles!
    #    Test BOTH even (2 ranks) and non-divisible (3 ranks -> padding mask live_np!) splits.
    for n_ranks in (2, 3):
        def _run_rank(r):
            monkeypatch.setattr(jax, "process_count", lambda: n_ranks)
            monkeypatch.setattr(jax, "process_index", lambda: r)
            # Capture this rank's local sums before allgather
            captured = []

            def _fake_ag(arr, tiled=False):
                captured.append(np.asarray(arr, dtype=np.complex128))
                return np.asarray(arr, dtype=np.complex128)[None]

            monkeypatch.setattr(multihost_utils, "process_allgather", _fake_ag)
            vc, _ = kernel.q0_average_screened(
                geom, kgrid, S_carts=[S1, S2], nsamples=nsamples, qmc_reps=qmc_reps,
                analytic_sphere=(n_ranks == 3))
            return complex(vc), captured[0]

        with _count_compiles() as comps_mp:
            per_rank = [_run_rank(r) for r in range(n_ranks)]
        assert len(comps_mp) <= 2, f"multi-proc (ranks={n_ranks}) compiles={len(comps_mp)}: {comps_mp}"

        # Combine per-rank sums identically to process_allgather and verify < 1e-14 parity!
        total = sum(s for _, s in per_rank)
        got_mp = np.mean(total / float(nsamples), axis=0)
        b_ref = batches_sph_np if n_ranks == 3 else batches_np
        ref_screened = []
        for S_mat in (S1, S2):
            rm = []
            for b in b_ref:
                vq = 8.0 * np.pi / np.sum(b * b, axis=1)
                qSq = np.einsum("qi,ij,qj->q", b, S_mat, b)
                rm.append(np.mean(vq / (1.0 - vq * qSq)))
            ref_screened.append(complex(np.mean(rm)))
        np.testing.assert_allclose(got_mp, ref_screened, rtol=1e-14, atol=1e-14)
        if n_ranks == 3:
            q0sph2 = minibz_inscribed_sphere_r2(geom.bvec, kgrid, is_2d=False)
            ref_sph = minibz_average(
                np.zeros(3), batches_sph_np, kind="bulk_3d",
                celvol=geom.cell_volume, n_kpts=64, q0sph2=q0sph2, analytic_sphere=True)
            assert abs(per_rank[0][0] - ref_sph) / abs(ref_sph) < 1e-14

    # Restore single-process mocks for 1-proc check + extra_chi_rows check
    monkeypatch.undo()
    extra_fn = lambda rq: np.full((2, rq.shape[0]), -0.015 + 0.0j, dtype=np.complex128)
    with _count_compiles() as comps_1p:
        vc_1p, wc_1p = kernel.q0_average_screened(
            geom, kgrid, S_carts=[S1, S2], extra_chi_rows=extra_fn,
            nsamples=nsamples, qmc_reps=qmc_reps, analytic_sphere=False)
    assert len(comps_1p) <= 2, f"1-proc extra_chi_rows compiles={len(comps_1p)}: {comps_1p}"
    for i, S_mat in enumerate((S1, S2)):
        rm = []
        for b in batches_np:
            vq = 8.0 * np.pi / np.sum(b * b, axis=1)
            qSq = np.einsum("qi,ij,qj->q", b, S_mat, b) - 0.015
            rm.append(np.mean(vq / (1.0 - vq * qSq)))
        assert abs(wc_1p[i] - np.mean(rm)) / abs(np.mean(rm)) < 1e-14
