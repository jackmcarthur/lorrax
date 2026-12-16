"""The BSE W term over (μ, ν) blocks equals the whole-tile W term (``bse.bse_stack_matvec``).

The W term is an exact sum over (μ, ν) blocks of the rank's ``W_R`` tile
(``bse_stack_matvec._blocked_w_term``); blocking only reorders the μ and ν sums.  Each case
builds a matvec on a 2x2 mesh with ε = 0 and V = 0, so it returns ``-W X`` alone, forces a
route (the fused decode, the outer load with a stored U, the XLA encode) and a block plan
(``runtime.tiles.TILE_BYTES`` lowered for the stored-U routes, the 2^31 handler cap lowered for
the fused one), and requires ``max|a - b| <= 1e-12 * max|b|`` against

* the whole-tile matvec of the same route (the unblocked program), and
* an independent NumPy evaluation of the definition (``docs/architecture/bse.md#hamiltonian``),
  ``(WX)[c,v,k] = (1/√Nk) Σ conj(ψ_c) ψ_v fftn(ifftn(T) · W_R)`` with
  ``T[k,t,μ,s,ν] = Σ_cv ψ_c[k,c,t,μ] conj(ψ_v[k,v,s,ν]) X[c,v,k]``, sharing no code with either.

Usages: the TDA matvec (``build_bse_stack_matvec``), the TD-aGW model's application of the same
W term to a density matrix (both legs the whole window, one trial), the non-TDA pair
applier (``build_bse_stack_pair_matvec``) and its coupled form of a finite pair momentum
(``partner=True``: an independent antiresonant block and four independent orbital sets, c(k+Q) on
μ and v(k) on ν for the resonant encode, v(k+Q) on μ and c(k) on ν for the antiresonant one);
spinor counts 1 and 2; block widths
with remainders (29 = 8 + 8 + 8 + 5 rows per rank, the last block clamped onto its neighbour).
Red twins: a plan with one μ block dropped, and one whose W_R block start is off by one row; the
same check must report both.  The over-budget case lowers the device budget below the W term's
price: the stage warns and still runs (TASTE 96).  The memory case compiles (abstractly; nothing
is allocated) the route-3 matvec on a 30x30 grid in 8 x 8 blocks of a 480 x 480 tile per rank and
requires its temps below half of the rank's ``W_R``; its red twin slices the blocks from the 5-D
tile, which GPU layout assignment turns into one k-leading relayout of the whole tile.

CPU, one process with four host devices: ``JAX_PLATFORMS=cpu
XLA_FLAGS=--xla_force_host_platform_device_count=4 python3 tests/test_bse_w_blocks.py``.
CUDA, four ranks: ``lx run -N 1 -G 4 -n 4 -- python3 tests/test_bse_w_blocks.py``.  The
pytest items are a placeholder for the script and the ``_w_block`` slice identity.
"""
import contextlib
import warnings

TOL = 1e-12
KGRID = (3, 2, 1)                 # nk = 6: a 2-D grid, odd along x
N_MU = 58                         # 29 rows per rank on a 2x2 mesh: blocks of 8 leave remainders


def _rel(a, b):
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


@contextlib.contextmanager
def _patched(module, **values):
    """Set module attributes for the block; restore them after."""
    old = {k: getattr(module, k) for k in values}
    for k, v in values.items():
        setattr(module, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(module, k, v)


def _w_reference(X, pc, pv, W_R, kgrid):
    """NumPy W term of the definition: (b, c, v, nk) for X (b, c, v, nk), ψ (nk, n, ns, μ), W_R (μ, ν, kx, ky, kz)."""
    import numpy as np
    nk = int(np.prod(kgrid))
    T = np.einsum("kctM,kvsN,bcvk->bktMsN", pc, np.conj(pv), X)
    shape = T.shape
    TR = np.fft.ifftn(T.reshape((shape[0],) + tuple(kgrid) + shape[2:]), axes=(1, 2, 3), norm="ortho")
    W = np.moveaxis(W_R, (2, 3, 4), (0, 1, 2))                      # (kx, ky, kz, μ, ν)
    U = np.fft.fftn(TR * W[None, :, :, :, None, :, None, :], axes=(1, 2, 3), norm="ortho")
    return np.einsum("kctM,kvsN,bktMsN->bcvk", np.conj(pc), pv, U.reshape(shape)) / np.sqrt(nk)


def _w_reference_B(Xb, pcX, pvX, pcY, pvY, W_R, kgrid):
    """NumPy coupling-block W term: T_B[k,t,μ,s,ν] = Σ ψ^X_v[k,v,t,μ] conj(ψ^Y_c[k,c,s,ν]) Xb[c,v,k]."""
    import numpy as np
    nk = int(np.prod(kgrid))
    T = np.einsum("kvtM,kcsN,bcvk->bktMsN", pvX, np.conj(pcY), Xb)
    shape = T.shape
    TR = np.fft.ifftn(T.reshape((shape[0],) + tuple(kgrid) + shape[2:]), axes=(1, 2, 3), norm="ortho")
    W = np.moveaxis(W_R, (2, 3, 4), (0, 1, 2))
    U = np.fft.fftn(TR * W[None, :, :, :, None, :, None, :], axes=(1, 2, 3), norm="ortho")
    return np.einsum("kctM,kvsN,bktMsN->bcvk", np.conj(pcX), pvY, U.reshape(shape)) / np.sqrt(nk)


def _operands(rng, n_c, n_v, ns, n_trials, td_model=False, partner=False):
    """Host operands: X, ψ_c, ψ_v, W_R.  ``td_model``: one ψ set on both legs (the TD window).
    ``partner``: the coupling encode's legs (ψ_c on ν, ψ_v on μ) are orbital sets of their own and
    the antiresonant block ``Yc`` is independent of X (a finite pair momentum)."""
    import numpy as np
    nk = int(np.prod(KGRID))
    cplx = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
    pc = cplx(nk, n_c, ns, N_MU)
    pv = pc.copy() if td_model else cplx(nk, n_v, ns, N_MU)
    X = cplx(n_trials, n_c, n_v, nk)
    return dict(X=X, pc=pc, pv=pv,
                pcY=cplx(nk, n_c, ns, N_MU) if partner else pc.copy(),
                pvX=cplx(nk, n_v, ns, N_MU) if partner else pv.copy(),
                Yc=cplx(n_trials, n_c, n_v, nk) if partner else np.conj(X),
                W_R=cplx(N_MU, N_MU, *KGRID))


def _apply(mesh, ops, *, pair=None):
    """``-W X`` (pair ``(partner, s)``: ``-(W_A X + s W_B Yc)``, ``Yc = conj X`` without a partner)
    from the matvec on ``mesh``, gathered to host."""
    import jax
    import numpy as np
    from jax.experimental import multihost_utils
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import device_put_process_local
    from bse import bse_stack_matvec as B
    put = lambda a, spec: device_put_process_local(np.asarray(a), NamedSharding(mesh, spec))
    n_c, n_v, nk = ops["X"].shape[1], ops["X"].shape[2], ops["X"].shape[3]
    ec0 = put(np.zeros((nk, n_c)), P(None, None))
    ev0 = put(np.zeros((nk, n_v)), P(None, None))
    W_R = put(ops["W_R"], P("x", "y", None, None, None))
    V0 = put(np.zeros((N_MU, N_MU), complex), P("x", "y"))
    X = put(ops["X"], P(None, "x", "y", None))
    if pair is None:
        tda_args = (put(ops["pc"], P(None, None, None, "x")), put(ops["pv"], P(None, None, None, "y")),
                    put(ops["pc"], P(None, "x", None, "y")), put(ops["pv"], P(None, "y", None, "x")),
                    ec0, ev0, W_R, V0)
        out = B.build_bse_stack_matvec(mesh, *KGRID, kernel="bse")(X, *tda_args)
    else:
        pair_args = (put(ops["pc"], P(None, None, None, "x")), put(ops["pcY"], P(None, None, None, "y")),
                     put(ops["pvX"], P(None, None, None, "x")), put(ops["pv"], P(None, None, None, "y")),
                     ec0, ev0, W_R, V0)
        partner, s = pair
        if partner:
            out = B.build_bse_stack_pair_matvec(mesh, *KGRID, kernel="bse", partner=True)(
                X, put(ops["Yc"], P(None, "x", "y", None)), put(np.asarray(s, complex), P()),
                *pair_args,
                put(ops["pc"], P(None, None, None, "y")),
                put(ops["pv"], P(None, None, None, "x")),
                put(ops["pvX"], P(None, None, None, "y")))
        else:
            out = B.build_bse_stack_pair_matvec(mesh, *KGRID, kernel="bse")(
                X, put(np.asarray(s, complex), P()), *pair_args)
    return np.asarray(multihost_utils.process_allgather(out, tiled=True))


def _route_patches(route):
    """Module attributes that force ``route`` on any backend (the refusals the router reads)."""
    from common.fft_helpers import make_local_kconv_klead_outer

    # Exercise every algebraic composition on CPU too.  Production CPU routing
    # refuses the native-fused memory plan, so inject this composition directly
    # when testing the fused/outer block identities.
    def outer(mesh, kgrid):
        conv = make_local_kconv_klead_outer(mesh, kgrid, norm="ortho")
        return lambda rank: conv

    forced = lambda *a, **k: "forced by tests/test_bse_w_blocks.py"
    return {"fused": {"_make_outer_router": outer},
            "xla": {"klead_outer_refusal": forced}}[route]


def _plan_patches(route, plan, ns):
    """(tiles attributes, bse_stack_matvec attributes) that make the planner pick ``plan``."""
    import numpy as np
    nk = int(np.prod(KGRID))
    if plan == "whole":
        return {}, {}
    if route == "fused":                       # the fused route blocks only at the handler cap
        return {}, {"_HANDLER_ELEMENTS": {"cap_a": 1500, "cap_b": 800}[plan]}
    cells = {"cap_a": 64, "cap_b": 200, "cap_c": 464}[plan]   # 8x8; 24x8; 29 (whole) x 16
    return {"TILE_BYTES": 16 * nk * (ns * ns + 1) * cells}, {}


def _receipts(B):
    """Patches recording each trace's route and block plan, the cases' activation receipts."""
    seen = []
    route, plan = B._w_route, B._w_plan

    def _w_route(*a, **k):
        got = route(*a, **k)
        seen.append(("route", got[0]))
        return got

    def _w_plan(*a, **k):
        got = plan(*a, **k)
        seen.append(("plan", got))
        return got
    return seen, {"_w_route": _w_route, "_w_plan": _w_plan}


def run_cases(mesh, *, xla_reference=False):
    """Every (usage, ns, route, plan) case; returns ``{name: rel}`` and the red-twin results.

    A case name carries its receipt, the route and block counts its trace recorded; a case whose
    receipt is not the forced route, or a blocked plan that traced the whole tile, reports
    ``inf`` (fails).
    """
    import numpy as np
    from bse import bse_stack_matvec as B
    from ffi import fft as F
    from runtime import tiles
    ctx = F.xla_reference if xla_reference else contextlib.nullcontext
    rng = np.random.default_rng(20261016)
    out = {}
    usages = {"tda": dict(n_c=4, n_v=6, n_trials=3), "td_model": dict(n_c=6, n_v=6, n_trials=1, td_model=True),
              "pair_fused": dict(n_c=4, n_v=6, n_trials=2),
              "pair_partner": dict(n_c=4, n_v=6, n_trials=2, partner=True)}
    for usage, shape in usages.items():
        pair = {"pair_fused": (False, -1.0), "pair_partner": (True, -1.0)}.get(usage)
        for ns in (1, 2):
            ops = _operands(rng, shape["n_c"], shape["n_v"], ns, shape["n_trials"], shape.get("td_model", False),
                            shape.get("partner", False))
            ref = -_w_reference(ops["X"], ops["pc"], ops["pv"], ops["W_R"], KGRID)
            if pair is not None:
                ref = ref - pair[1] * _w_reference_B(ops["Yc"], ops["pc"], ops["pvX"], ops["pcY"],
                                                     ops["pv"], ops["W_R"], KGRID)
            for route in ("fused", "xla"):
                whole = None
                for plan in ("whole", "cap_a", "cap_b") + (("cap_c",) if route != "fused" else ()):
                    tile_attrs, mod_attrs = _plan_patches(route, plan, ns)
                    seen, spies = _receipts(B)
                    with ctx(), _patched(B, **_route_patches(route), **mod_attrs, **spies), \
                            _patched(tiles, **tile_attrs):
                        got = _apply(mesh, ops, pair=pair)
                    routes = {v for k, v in seen if k == "route"}
                    counts = {p[0][1] * p[1][1] for k, p in seen if k == "plan"}
                    blocks = "x".join(f"{p[0][1]}x{p[1][1]}" for k, p in seen if k == "plan")
                    activated = routes == {route} and (counts == {1} if plan == "whole" else
                                                       bool(counts) and min(counts) > 1)
                    key = f"{usage}/ns{ns}/{route}/{plan} [{blocks} blocks]"
                    if plan == "whole":
                        whole = got
                    else:
                        out[key + " vs whole"] = _rel(got, whole) if activated else float("inf")
                    out[key + " vs numpy"] = _rel(got, ref) if activated else float("inf")
    # Red twins: the same check must catch a dropped block and a misaligned block start.
    ops = _operands(rng, 4, 6, 2, 3)
    ref = -_w_reference(ops["X"], ops["pc"], ops["pv"], ops["W_R"], KGRID)
    take = B._take_block

    def drop_second_mu_block(arrays, i, b, n):
        blocks, start = take(arrays, i, b, n)
        if b == 16:                                    # plan cap_b: μ 2 x 16, ν 4 x 8
            blocks = tuple(a * (i != 1) for a in blocks)
        return blocks, start

    def shifted_start(arrays, i, b, n):
        blocks, start = take(arrays, i, b, n)
        return blocks, start + (i == 1) * (start + 1 <= n - b)

    red = {}
    for name, fake in (("drop a mu block", drop_second_mu_block), ("W_R block start + 1", shifted_start)):
        tile_attrs, _ = _plan_patches("xla", "cap_b", 2)
        with ctx(), _patched(B, _take_block=fake, **_route_patches("xla")), _patched(tiles, **tile_attrs):
            red[name] = _rel(_apply(mesh, ops), ref)
    # Over budget: the price exceeds a budget lowered below it; the stage warns and runs.
    from lxkit import memory
    keep = memory.run()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        memory.set_budget(1.0)
        try:
            tile_attrs, _ = _plan_patches("xla", "cap_a", 2)
            with ctx(), _patched(B, **_route_patches("xla")), _patched(tiles, **tile_attrs):
                out["over budget: still exact vs numpy"] = _rel(_apply(mesh, ops), ref)
        finally:
            memory.reset(run=True)
            if keep:
                memory.set_budget(keep["budget"], limit_bytes=keep["limit"], per_node=keep["per_node"],
                                  platform=keep["platform"])
    warned = any(any(marker in str(w.message) for marker in
                     ("memory over budget at bse.w_term", "memory: bse.w_term priced over the limit"))
                 for w in seen)
    return out, red, warned


def run_densify_cases(mesh):
    """The densifier's two in-place W updates against NumPy: the SR/LR rank term in q blocks
    (``bse_densify._add_rank_lr``; whole grid, and blocks of 4 of 6 q, the last clamped onto its
    neighbour) and the Γ head channel (``gw.head_densify.attach_head_channel``, its q-dependent projector
    ``g₀_μ e^{−2πi q·r_μ}`` at every fine q)."""
    import numpy as np
    from jax.experimental import multihost_utils
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import device_put_process_local
    from bse.bse_densify import _add_rank_lr
    from gw.head_densify import attach_head_channel, fine_q_cart
    from runtime import tiles
    rng = np.random.default_rng(7)
    nq, n_l = int(np.prod(KGRID)), 3
    cplx = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
    W, A, D = cplx(N_MU, N_MU, *KGRID), cplx(nq, n_l, N_MU), cplx(nq, n_l, n_l)
    put_w = lambda: device_put_process_local(W.copy(), NamedSharding(mesh, P("x", "y", None, None, None)))
    host = lambda a: np.asarray(multihost_utils.process_allgather(a, tiled=True))
    term = np.einsum("qam,qab,qbn->mnq", np.conj(A), D, A).reshape(W.shape)
    from runtime.padding import padded_mu_extent
    ap = padded_mu_extent(N_MU, mesh)
    A_dev = device_put_process_local(np.pad(A, ((0, 0), (0, 0), (0, ap-N_MU))),
        NamedSharding(mesh, P(None, None, ('x', 'y'))))

    out = {}
    for name, tile in (("whole", None), ("q blocks 4 of 6", 2 * 16 * (N_MU // 2) ** 2 * 4)):
        with _patched(tiles, **({} if tile is None else {"TILE_BYTES": tile})):
            out[f"densify rank-LR add, {name} vs numpy"] = _rel(host(_add_rank_lr(put_w(), A_dev, D, mesh, -1.0)),
                                                               W - term)
    g0 = cplx(N_MU)
    S = rng.standard_normal(KGRID)
    r_mu = rng.random((N_MU, 3))
    bvec = 2 * np.pi * np.linalg.inv(np.array([[1.0, 0.0, 0.0], [0.3, 1.1, 0.0], [0.0, 0.2, 1.4]])).T
    g0_X = device_put_process_local(g0, NamedSharding(mesh, P("x")))
    g0_Y = device_put_process_local(g0, NamedSharding(mesh, P("y")))
    q = fine_q_cart(bvec, KGRID) @ np.linalg.inv(bvec)          # the head's q: shortest representative
    g0q = g0[:, None, None, None] * np.exp(-2j * np.pi * np.einsum("ma,xyza->mxyz", r_mu, q))
    ref = W + np.conj(g0q)[:, None] * g0q[None, :] * (S / 2.5)[None, None]
    out["densify head channel vs numpy"] = _rel(host(attach_head_channel(put_w(), g0_X, g0_Y, S, 2.5,
                                                                         centroid_frac=r_mu, bvec=bvec)), ref)
    return out


def run_memory_case(mesh):
    """Per-rank compiled temps of the route-3 matvec, ``(blocks from _w_block, red twin, W_R bytes)``.

    CrI3-like 30x30 grid, ns 2, a 480 x 480 tile per rank in 8 x 8 blocks of 64 rows, abstract
    operands.  The red twin slices each block from the 5-D tile, the program the AOT gate refused at
    98.5 GB per rank on CrI3 30x30, N_μ 3000, P4: there GPU layout assignment gave the
    loop-invariant tile the k-major layout of the k-leading kernel operand, one relayout of the
    WHOLE tile ahead of the scans.
    """
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from bse import bse_stack_matvec as B
    from runtime import tiles
    kg, nk, n_c, n_v, ns, n_mu, nb = (30, 30, 1), 900, 4, 6, 2, 960, 2
    sds = lambda shape, spec, dt=jnp.complex128: jax.ShapeDtypeStruct(shape, dt, sharding=NamedSharding(mesh, spec))
    args = (sds((nb, n_c, n_v, nk), P(None, "x", "y", None)),
            sds((nk, n_c, ns, n_mu), P(None, None, None, "x")),
            sds((nk, n_v, ns, n_mu), P(None, None, None, "y")),
            sds((nk, n_c, ns, n_mu), P(None, "x", None, "y")),
            sds((nk, n_v, ns, n_mu), P(None, "y", None, "x")),
            sds((nk, n_c), P(None, None), jnp.float64), sds((nk, n_v), P(None, None), jnp.float64),
            sds((n_mu, n_mu) + kg, P("x", "y", None, None, None)), sds((n_mu, n_mu), P("x", "y")))
    tile = 16 * nk * (ns * ns + 1) * 64 * 64

    def temp(block_fn):
        with _patched(B, **_route_patches("xla"), _w_block=block_fn), _patched(tiles, TILE_BYTES=tile):
            matvec = B.build_bse_stack_matvec(mesh, *kg, kernel="bse")
            return matvec.lower(*args).compile().memory_analysis().temp_size_in_bytes

    def five_d(W_R, m0, n0, bm, bn):
        return lax.dynamic_slice(W_R, (m0, n0) + (0,) * (W_R.ndim - 2), (bm, bn) + tuple(W_R.shape[2:]))
    mu_loc = n_mu // 2
    return temp(B._w_block), temp(five_d), 16 * nk * mu_loc * mu_loc


def main() -> int:
    import runtime
    stack = runtime.initialize_communicator_stack()
    import jax
    mesh = stack.mesh
    if tuple(mesh.devices.shape) != (2, 2):
        print(f"SKIP: needs a 2x2 mesh, got {tuple(mesh.devices.shape)}", flush=True)
        runtime.finalize_process(0)
        return 0
    out, red, warned = run_cases(mesh)
    out.update(run_densify_cases(mesh))
    temp, twin, w_bytes = run_memory_case(mesh)
    on_gpu = jax.devices()[0].platform == "gpu"
    mem_ok = temp < 0.5 * w_bytes
    twin_ok = twin >= w_bytes if on_gpu else True    # the relayout is GPU layout assignment's
    bad = {k: v for k, v in out.items() if not v <= TOL}
    caught = {k: v for k, v in red.items() if v > 1e-6}
    warned = warned or jax.process_index() != 0      # the warning is rank 0's
    ok = not bad and len(caught) == len(red) and warned and mem_ok and twin_ok
    if jax.process_index() == 0:
        for k, v in out.items():
            print(f"{'ok  ' if v <= TOL else 'FAIL'} {k:44s} rel {v:.3e}", flush=True)
        for k, v in red.items():
            print(f"{'ok  ' if v > 1e-6 else 'FAIL'} red twin {k:35s} rel {v:.3e} (must exceed 1e-6)", flush=True)
        print(f"{'ok  ' if warned else 'FAIL'} over-budget memory price warned", flush=True)
        print(f"{'ok  ' if mem_ok else 'FAIL'} W term temps {temp / 1e9:.3f} GB per rank "
              f"(must stay below half of W_R, {w_bytes / 1e9:.2f} GB)", flush=True)
        print(f"{'ok  ' if twin_ok else 'FAIL'} red twin 5-D block slice: temps {twin / 1e9:.3f} GB per rank "
              + ("(must reach W_R: the whole-tile relayout)" if on_gpu else "(cpu: no relayout to catch)"),
              flush=True)
        print(f"BSE_W_BLOCKS {'PASS' if ok else 'FAIL'}: {len(out) - len(bad)}/{len(out)} cases within "
              f"{TOL:g}, {len(caught)}/{len(red)} red twins caught, over-budget warning "
              f"{'seen' if warned else 'MISSING'}, W term temps {temp / 1e9:.2f} GB "
              f"{'<' if mem_ok else '>='} W_R/2 (twin {twin / 1e9:.2f} GB)", flush=True)
    rc = 0 if ok else 1
    runtime.finalize_process(rc)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
