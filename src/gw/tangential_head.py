"""MPA scalar head coupled to each map's current tangential body W.

Only Gamma is evaluated, one frequency at a time. The common head owner
folds its wings and the common MPA owner fits the resulting scalar samples.

The head is the charge head on scalar (N_spinor = 1), two-component
(N_spinor = 2) and four-component (N_spinor = 4, the bare-transverse route's
restricted-kinetic-balance carrier) stores alike: the Coulomb kernel couples
the charge density only, so every vertex is the spin-traced pair density
``rho_ij(mu) = sum_s conj(psi_is(mu)) psi_js(mu)`` (traced inside
``gw.qsgw_head.head_wings_sharded``), the velocity is the spinor-traced matrix
element on the same carrier (``scalar_head_bispinor``), the capacity is
``2/(n_spin n_spinor)`` states per band with ``n_spinor`` the source WFN's,
and the body is the spin-traced charge operator on ``n_mu x n_mu``
(``file_io.tangential_store.charge_representation``).  Nothing crosses the
body, so the fold ``S + Y W Z / Omega`` is one contraction on every store.
Certified by ``tests/test_tangential_head_ordered_fold.py`` (the wings of a
four-component carrier equal the spin-traced Lehmann sum and are invariant
under a global U(4) rotation of its components).

An ordered store (measured broken time reversal, ``scalar-ordered-ph``)
takes the same fold with its signed forms.  Its Gamma body is the store's
normalization at ``-q = q``,

    Wc(z) = b D+(z) b^H - [b D-(z) b^H]^T,  D+-(z) = 1/(2 W (z -+ W)),  W = sqrt(Lambda),

evaluated at ``z`` (not ``z^2``; real ``b`` gives back ``b (z^2 - Lambda)^-1
b^H``), and its wings take the Lehmann weight of every ordered pair
(``gw.qsgw_head._head_wing_interband_weight``), which keeps the odd-in-z
part time reversal removes.  The Cartesian tensor ``S_ab(z)`` of
``gw.qsgw_head.head_s_tensor_sharded`` needs no time-reversal assumption.
Its two Lehmann terms for one unordered pair combine at the same ``k``,

    (f_j - f_i)/D^2 [conj(T_ab)/(z - D) - T_ab/(z + D)]
        = 2 (f_j - f_i) [Re T_ab - i z Im T_ab / D] / (D (z^2 - D^2)),
    T_ab = conj(v^a_ij) v^b_ij,  D = e_i - e_j > 0,

so the signed occupation difference, the energy-ordered pair sum, the
conjugation and the denominator ``D [(z + i eta)^2 - D^2]`` all survive;
what time reversal removed was only the antisymmetric ``Im T_ab`` part
(nonzero on a magnet, odd in ``z``), which the mini-BZ quadratic form
``q.S.q`` annihilates whatever weight it carries.  The k sum runs over the
full zone unfolded by the measured magnetic group.  The scalar head stays
even in ``z``: the Lehmann form gives ``chi_ab(-z) = chi_ba(z)`` for the
tensor, the wings (``Y(-z) = Z(z)^T``) and the body (``W(-z) = W(z)^T``), so
``S_eff(-z) = S_eff(z)^T`` and ``q.S_eff.q`` with real ``q`` is even; the
``s = z^2`` MPA head fit applies unchanged.  An ordered METAL folds the same
way: its wing pairs split by the S kernel's Fermi-surface share, with the
intraband wing taking it (``qsgw_head._head_wing_kernel_face``), and the
plan's shifted origin is the static Thomas-Fermi row
(``qsgw_head.metal_static_rows``).  The signed fold is checked in
``tests/test_tangential_head_ordered_fold.py``, the ordered metal in
``tests/test_tangential_head_ordered_metal.py``.

A metal's static row folds through the store's Gamma body dressed by its
static intraband block: the store's q = 0 pair sums have none.  The head's
common fold owner dresses it, on this route as on the MPA route
(``qsgw_head.iteration_head_sample_terms`` -> ``metal_static_gamma_body``;
``tests/test_metal_static_fold.py``).
"""
from functools import lru_cache, partial


import jax
import jax.numpy as jnp
import dataclasses

import numpy as np
from common import timing
from common.log import get_logger

log = get_logger(__name__)



def _gamma_gemm_route(mesh, b_shape, budget_bytes):
    """The Gamma body GEMM's ``(backend, batched_route)`` for ``distrib_la.matmul``.

    The staged batch route (each rank's ``ceil(Q/P)`` whole matrices, one local
    GEMM) where it fits beside the ledger's live stages (``distrib_la.matmul.staged_fits``,
    the test ``matmul(batched_route='auto', budget_bytes=)`` makes); otherwise the
    distributed provider on the faces. Each priced by its program compiled (never run).
    Q is one Gamma parent, so the staged route puts whole N_mu x N_mu matrices
    on every rank (zero pads past the first): 66 GB/rank at N_mu 30k.
    ``budget_bytes`` is the same on every rank, so is the route; the provider
    is ``panel_matmul``, an XLA program that opens no vendor context."""
    import distrib_la
    from lxkit import memory
    from distrib_la import route_bytes, staged_fits
    q, n, k = (int(v) for v in b_shape)
    ranks, shape = int(mesh.size), (q, n, k)
    fits = staged_fits(mesh, shape, shape, "complex128", "N", "C", int(budget_bytes))
    staged = dataclasses.replace(memory.priced(route_bytes(mesh, shape, shape, "complex128", "N", "C"),
                                               "staged GEMM program (compiled)"), whole=min(n, k))
    faces = memory.priced(0, "face GEMM program (compiled)", ranks=ranks, spread=ranks * route_bytes(
        mesh, shape, shape, "complex128", "N", "C", route="auto", backend="auto"))
    if memory.admit(f"tangential head Gamma GEMM {q} x {n} x {k}",
                    (("staged", staged, int(budget_bytes) if fits else 0),
                     ("faces", faces)), int(budget_bytes)) == "staged":
        return "off", distrib_la.ROUTE_BATCH_RESHARD
    return "auto", "auto"


@lru_cache(maxsize=None)
def _gamma_body(mesh, route, ordered=False):
    """Raw latent body at complex ``z``; current factors are operands of one retained callable.

    ``route`` is the GEMM's ``(backend, batched_route)`` (:func:`_gamma_gemm_route`).
    TRS-even store: ``V + b (z^2 - Lambda)^-1 b^H``.  Ordered store (module
    docstring): ``V + b D+ b^H - [b D- b^H]^T``, the second GEMM transposed in
    its faces as ``mpa.sigma.tangential_static_wc`` does at ``-q = q``."""
    from distrib_la import matmul
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import transpose_xy
    face = NamedSharding(mesh, P(None, "x", "y"))
    backend, batched_route = route

    @jax.jit(out_shardings=face)
    def evaluate(z, b, poles, counts, v):
        active = jnp.arange(b.shape[-1])[None, :] < counts[:, None]
        wc = lambda weights: matmul(b*jnp.where(active, weights, 0)[:, None, :], b, mesh=mesh,
                                    backend=backend, batched_route=batched_route, transb="C")
        if not ordered:
            return v + wc(1/(z*z-poles))
        w = jnp.sqrt(poles)
        minus = jax.lax.with_sharding_constraint(transpose_xy(wc(1/(2*w*(z+w))), mesh), face)
        return v + wc(1/(2*w*(z-w))) - minus
    return evaluate


_REALIZED_GAMMA_BODY_COMPILED: dict = {}


@lru_cache(maxsize=None)
def _realized_gamma_body(mesh, realize, route, ordered=False):
    """One admitted all-P executable for V + Pi_G Wc at complex z.

    Only residue endpoints transform under antiunitary operations. Taking
    the conjugate of a completed W(z²) would conjugate its causal scalar
    coefficient as well; its same-time transpose is the required partner.
    """
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import transpose_xy
    face = NamedSharding(mesh, P(None, "x", "y"))
    raw = _gamma_body(mesh, route, ordered)

    @jax.jit(out_shardings=face)
    def evaluate(z, b, poles, counts, v):
        wc = raw(z, b, poles, counts, jnp.zeros_like(v))
        partner = jax.lax.with_sharding_constraint(transpose_xy(wc, mesh), face)
        wc, _ = realize(wc, partner)
        return v + wc
    return evaluate


@lru_cache(maxsize=None)
def _factored_gamma_head_fold(mesh, ordered=False, has_sym=True, v_indexed=False):
    """Exact 3x3 head fold ``Y (V + Pi_G[Wc(z)]) Z / Omega`` without materializing W(Gamma, z).

    Evaluates all ``n_w`` frequencies in one sharded pass over the already-resident
    ``V_gamma`` (``[n_mu, n_mu]`` at ``P('x','y')``, or extracted in-kernel from
    ``V_values[q0_idx]`` when ``v_indexed=True``) and factor ``b`` (``[1, n_mu, K]``
    at ``P(None,'x','y')``) in ``O(3 n_w N_mu K)`` FLOPs instead of materializing
    ``n_w`` dense ``N_mu x N_mu`` matrices.  At ``q = Gamma``, umklapp phases are
    identically 1 and ``Pi_G`` averages ``P_g Wc P_g^T`` (unitary ``g``) and
    ``P_g Wc^T P_g^T`` (antiunitary ``g``), so pushing ``P_g`` onto the 3-component
    wings ``Y, Z`` preserves the Reynolds projection identically to machine precision.
    """
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import ordered_psum
    rep = NamedSharding(mesh, P())
    face2 = P("x", "y")
    face3 = P(None, "x", "y")

    def _bare_local(y_loc, v_loc, z_loc):
        local = jnp.einsum("wam,mn,wnb->wab", y_loc, v_loc, z_loc, optimize=True)
        return ordered_psum(local, ("x", "y"))

    def _gather_y(y_loc):
        return jax.lax.all_gather(y_loc, "x", axis=y_loc.ndim - 1, tiled=True)

    def _gather_z(z_loc):
        return jax.lax.all_gather(z_loc, "y", axis=z_loc.ndim - 2, tiled=True)

    def _fold_body(z_nodes, y_x, z_y, v_gamma, b, poles, counts, perms, anti, volume):
        bare = shard_map(
            _bare_local, mesh=mesh,
            in_specs=(P(None, None, "x"), face2, P(None, "y", None)),
            out_specs=P(None, None, None), check_vma=False,
        )(y_x, v_gamma, z_y)

        if has_sym:
            y_full = shard_map(
                _gather_y, mesh=mesh,
                in_specs=(P(None, None, "x"),), out_specs=P(None, None, None),
                check_vma=False)(y_x)
            z_full = shard_map(
                _gather_z, mesh=mesh,
                in_specs=(P(None, "y", None),), out_specs=P(None, None, None),
                check_vma=False)(z_y)

            def _wc_sym_local(b_loc, poles_all, counts_all, z_all, y_all, z_r_all,
                              perms_all, anti_all):
                b0 = b_loc[0]                           # (m_loc, k_loc)
                m_loc, k_loc = b0.shape
                ix, iy = jax.lax.axis_index("x"), jax.lax.axis_index("y")
                m0, k0 = ix * m_loc, iy * k_loc
                p_loc = jax.lax.dynamic_slice_in_dim(poles_all[0], k0, k_loc, axis=0)
                active = (k0 + jnp.arange(k_loc)) < counts_all[0]
                if not ordered:
                    w_even = jnp.where(active[None, :], 1.0 / (z_all[:, None] ** 2 - p_loc[None, :]), 0.0)
                else:
                    om = jnp.sqrt(p_loc)
                    wp = jnp.where(active[None, :], 1.0 / (2.0 * om[None, :] * (z_all[:, None] - om[None, :])), 0.0)
                    wm = jnp.where(active[None, :], 1.0 / (2.0 * om[None, :] * (z_all[:, None] + om[None, :])), 0.0)
                n_ops = int(perms_all.shape[0])
                inv_n = 1.0 / float(n_ops)
                b0_conj = jnp.conj(b0)

                def step(g, acc):
                    pg = perms_all[g]
                    yg = jnp.zeros_like(y_all).at[:, :, pg].add(y_all)
                    zg = jnp.zeros_like(z_r_all).at[:, pg, :].add(z_r_all)
                    yx_g = jax.lax.dynamic_slice_in_dim(yg, m0, m_loc, axis=2)
                    zx_g = jax.lax.dynamic_slice_in_dim(zg, m0, m_loc, axis=1)
                    u = ordered_psum(jnp.einsum("wam,mk->wak", yx_g, b0), "x")
                    v = ordered_psum(jnp.einsum("mk,wmb->wkb", b0_conj, zx_g), "x")
                    ut = ordered_psum(jnp.einsum("wam,mk->wak", yx_g, b0_conj), "x")
                    vt = ordered_psum(jnp.einsum("mk,wmb->wkb", b0, zx_g), "x")
                    if not ordered:
                        direct = jnp.einsum("wak,wk,wkb->wab", u, w_even, v)
                        trans = jnp.einsum("wak,wk,wkb->wab", ut, w_even, vt)
                        term = jnp.where(anti_all[g], trans, direct)
                    else:
                        d_p = jnp.einsum("wak,wk,wkb->wab", u, wp, v)
                        d_m = jnp.einsum("wak,wk,wkb->wab", ut, wm, vt)
                        t_p = jnp.einsum("wak,wk,wkb->wab", ut, wp, vt)
                        t_m = jnp.einsum("wak,wk,wkb->wab", u, wm, v)
                        term = jnp.where(anti_all[g], t_p - t_m, d_p - d_m)
                    return acc + inv_n * term

                acc0 = jnp.zeros((z_all.shape[0], 3, 3), dtype=jnp.complex128)
                total = jax.lax.fori_loop(0, n_ops, step, acc0)
                return ordered_psum(total, "y")

            wc_fold = shard_map(
                _wc_sym_local, mesh=mesh,
                in_specs=(face3, P(), P(), P(), P(), P(), P(), P()),
                out_specs=P(), check_vma=False,
            )(b, poles, counts, z_nodes, y_full, z_full, perms, anti)
        else:
            # Identity-only little group: Y_x is already sharded on 'x'; transpose Z_y
            # from 'y' onto 'x' via a tiny O(n_w * N_mu / sqrt(P)) all-gather + slice.
            z_full = shard_map(
                _gather_z, mesh=mesh,
                in_specs=(P(None, "y", None),), out_specs=P(None, None, None),
                check_vma=False)(z_y)

            def _wc_id_local(b_loc, poles_all, counts_all, z_all, y_loc, z_r_all):
                b0 = b_loc[0]
                m_loc, k_loc = b0.shape
                ix, iy = jax.lax.axis_index("x"), jax.lax.axis_index("y")
                m0, k0 = ix * m_loc, iy * k_loc
                p_loc = jax.lax.dynamic_slice_in_dim(poles_all[0], k0, k_loc, axis=0)
                active = (k0 + jnp.arange(k_loc)) < counts_all[0]
                zx = jax.lax.dynamic_slice_in_dim(z_r_all, m0, m_loc, axis=1)
                b0_conj = jnp.conj(b0)
                u = ordered_psum(jnp.einsum("wam,mk->wak", y_loc, b0), "x")
                v = ordered_psum(jnp.einsum("mk,wmb->wkb", b0_conj, zx), "x")
                if not ordered:
                    w_even = jnp.where(active[None, :], 1.0 / (z_all[:, None] ** 2 - p_loc[None, :]), 0.0)
                    total = jnp.einsum("wak,wk,wkb->wab", u, w_even, v)
                else:
                    om = jnp.sqrt(p_loc)
                    wp = jnp.where(active[None, :], 1.0 / (2.0 * om[None, :] * (z_all[:, None] - om[None, :])), 0.0)
                    wm = jnp.where(active[None, :], 1.0 / (2.0 * om[None, :] * (z_all[:, None] + om[None, :])), 0.0)
                    ut = ordered_psum(jnp.einsum("wam,mk->wak", y_loc, b0_conj), "x")
                    vt = ordered_psum(jnp.einsum("mk,wmb->wkb", b0, zx), "x")
                    total = (jnp.einsum("wak,wk,wkb->wab", u, wp, v)
                             - jnp.einsum("wak,wk,wkb->wab", ut, wm, vt))
                return ordered_psum(total, "y")

            wc_fold = shard_map(
                _wc_id_local, mesh=mesh,
                in_specs=(face3, P(), P(), P(), P(None, None, "x"), P()),
                out_specs=P(), check_vma=False,
            )(b, poles, counts, z_nodes, y_x, z_full)

        return (bare + wc_fold) / volume

    if v_indexed:
        @partial(jax.jit, out_shardings=rep)
        def fold_all_indexed(z_nodes, y_x, z_y, v_values, q0_idx, b, poles, counts, perms, anti, volume):
            v_gamma = jax.lax.dynamic_index_in_dim(v_values, q0_idx, axis=0, keepdims=False)
            return _fold_body(z_nodes, y_x, z_y, v_gamma, b, poles, counts, perms, anti, volume)

        return fold_all_indexed

    @partial(jax.jit, out_shardings=rep)
    def fold_all(z_nodes, y_x, z_y, v_gamma, b, poles, counts, perms, anti, volume):
        return _fold_body(z_nodes, y_x, z_y, v_gamma, b, poles, counts, perms, anti, volume)

    return fold_all


def _gamma_stabilizer_tables(meta, header):
    """Packed centroid permutations and antiunitary flags for the Gamma little group."""
    basis = meta.mu_basis
    qt, operations = header["qirr"], header["operations"]
    nsp = int(qt["n_sym_spatial"])
    active = np.unique(np.asarray(operations["authorized_rows"], dtype=np.int32))
    sym_perm = basis.layout.axis.pack_permutations_host(
        np.asarray(qt["sym_perm"], dtype=np.int32), require_local=False)
    perms = np.ascontiguousarray(sym_perm[active], dtype=np.int32)
    anti = np.ascontiguousarray(active >= nsp, dtype=bool)
    is_identity = (
        perms.shape[0] == 1
        and not bool(anti[0])
        and np.array_equal(perms[0], np.arange(perms.shape[1], dtype=np.int32))
    )
    return perms, anti, (not is_identity)


def tangential_head_plan(config, recipe, *, material_class):
    """Build the scalar-head double-parallel frequency grid on the snapped span.

    The span is snapped up onto the build grid (``snap_outward``), so the
    head sample nodes are a function of a grid cell, not of the exact span.
    The head Loewner fit runs at condition ~1e11, and an exact span let one
    ulp of the SC input move every node by one ulp and the fitted head poles
    by ~1e-5 relative: CrI3 8x8 SC map-1 conduction eqp moved ~0.1 meV.
    """
    from .head_fit import head_sample_grid
    from .sigma_box_plan import snap_outward
    span = snap_outward(float(recipe["census"]["energy_span_ry"]), 1., +1)
    return head_sample_grid(config, span, material_class=material_class)


def build_tangential_head(handle, header, V_q, wfns, meta, config, *,
                           mesh_xy, wfn, response, head_resolver, plan,
                           material_class, occupation_state):
    """Return a small scalar head fit and current-map scalar head samples.

    The total Gamma body is V + Pi_G[Wc(z)], in Ry (module docstring). Its factor
    matrix and every mu² result are sharded over both processor axes.
    The fit uses unbroadened complex sample coordinates; the existing
    Sigma-head consumer owns its causal evaluation convention.
    """
    from file_io.tangential_store import open_tangential_model, read_tangential_matrix
    from .gw_config import HeadCorrection
    from .head_fit import fit_head_samples, head_moment_report
    from .qsgw_head import (IterationHeadSamples, finalize_iteration_head_rows,
                            head_moment_m1, iteration_head_sample_terms,
                            metal_response_nodes)
    from .response_bank import _reserve
    from .qgrid_symmetry import tangential_operator_realizer
    import distrib_la

    response_samples = getattr(response, "samples", ())
    micro = bool(response_samples and all(
        str(getattr(getattr(sample, "response_kind", None), "value",
                    getattr(sample, "response_kind", ""))) == "micro_reducible"
        for sample in response_samples))
    scalar = getattr(response, 'scalar_model', None)
    if scalar is not None:
        from .ladder_head_fit import HEAD_FIT_POLICY
        diagram = getattr(config.screening.diagrams,'value',config.screening.diagrams)
        if (diagram!='w_bse' or material_class!='insulator' or not micro
                or config.head.correction is not HeadCorrection.FULL
                or not scalar.get('completion')
                or scalar.get('provenance',{}).get('head_fit_policy')!=HEAD_FIT_POLICY):
            raise ValueError('GATE tangential_head_model: current physical ladder certificate required')
        head_identity=scalar['provenance'].get('head_identity',{})
        if (head_identity.get('head_fit_policy')!=HEAD_FIT_POLICY or
                any(head_identity[key]!=value for key,value in handle['identity'].items()
                    if key in head_identity)):
            raise ValueError('GATE tangential_head_identity: current ladder and head identities differ')
        from file_io.tagged_arrays import _array_sha256, build_artifact_identity
        _head_art = build_artifact_identity(
            cfg=config, meta=meta,
            sections=("head", "coulomb"),
            extras={
                "head": {
                    "head_model": str(scalar.get("model", "")),
                    "omega_p_sha256": _array_sha256(scalar.get("Omega_p")),
                    "b_p_sha256": _array_sha256(scalar.get("B_p")),
                },
            },
            mesh=mesh_xy,
        )
        head=dict(scalar,identity=handle['identity'],body_digest=handle['digest'],
                  head_digest=_head_art['digest'])
        head['provenance']=dict(head['provenance'],body_digest=handle['digest'],
            head_digest=_head_art['digest'],
            head_identity=dict(handle['identity'],**head_identity))
        iteration=dataclasses.replace(response,
            sigma_energies_ry=np.asarray(wfns.enk[:,wfns.slices.sigma]),
            sigma_occupations=np.asarray(wfns.occ[:,wfns.slices.sigma]) if occupation_state is None else
                np.asarray(occupation_state.f_kn[:,wfns.slices.sigma]),
            efermi_ry=float(meta.tangential_recipe['census']['mu_ry']),scalar_model=head)
        return head,iteration
    if plan is None:
        plan = tangential_head_plan(config, meta.tangential_recipe,
                                      material_class=material_class)
    z = np.asarray(plan, dtype=np.complex128)
    if config.head.correction is not HeadCorrection.FULL:
        raise ValueError("GATE tangential_head: full head policy required")
    if response is None:
        raise ValueError("GATE tangential_head: full head requires the direct response and wings")
    points = tuple(response.omegas)
    if not np.array_equal(np.asarray(points[:len(z)]), z):
        raise ValueError("GATE tangential_head: response and scalar head sample grids differ")
    # A metal's static row takes the body at z = 0, as its head operands do.
    nodes = metal_response_nodes(points, config, metal=material_class == "metal")
    ledger = meta.tangential_capacity
    ambient = ledger.live_stages
    samples = []
    factored_s_by_idx = {}
    evaluate_compiled = None
    args = None
    if not micro:
        if header is None:
            from file_io.tangential_store import validate_tangential_model
            header = validate_tangential_model(handle["path"], expected_identity=handle["identity"],
                mesh_xy=mesh_xy, capacity=ledger)
        ordered = str(header.get("representation", "")) != "scalar-trs-even-s"
        parents = np.flatnonzero(np.asarray(header["q_irr_full_idx"]) == 0)
        if len(parents) != 1:
            raise ValueError("GATE tangential_head: expected one Gamma parent")
        # The hardware ledger can admit a scaling WARN above 3U; the new
        # projector's individual matrix bound warns the same way (owner
        # 2026-10-01: no refusal on a memory figure).  The ledger's unit is U = 16 Q (N_spinor N_mu)^2 / P, so the store's
        # (Q, N_spinor, N_mu) must reproduce it; the body matrix the
        # projector bounds is the spin-traced n_mu x n_mu charge operator on
        # every admitted store, hence the spin-free logical bound.
        logical = (16*int(header["n_q_full"])*int(header["n_mu_logical"])**2
                   / mesh_xy.size)
        unit = int(header["nspinor"])**2 * logical
        projection_bytes = 16*meta.mu_basis.n_packed**2 // mesh_xy.size
        if ledger.U_bytes_per_rank != unit:
            raise ValueError("GATE tangential_head_capacity: store/current-map geometry mismatch")
        if projection_bytes > logical:
            from lxkit import memory
            memory.admit("tangential head Gamma projection (all-P logical bound)",
                         memory.priced(projection_bytes, "closed form"), logical, device=False)
        iq = int(parents[0])
        # Always authenticate the store's operator realization & symmetry tables.
        realize = tangential_operator_realizer(meta, header,
            q_full_idx=np.asarray([0]), mesh_xy=mesh_xy)
        with open_tangential_model(handle["path"], mesh_xy=mesh_xy) as io:
            b, poles, counts = read_tangential_matrix(io, (iq, iq+1), meta=meta, header=header)
        from jax.sharding import NamedSharding, PartitionSpec as P
        from common.collectives import (device_put_process_local,
                                        device_put_process_local_cached)
        from symmetry_maps import QirrOperator
        from .qsgw_head import _metal_intraband, _static_rows
        from .v_source import VSource
        # q = 0 is its own orbit: extract its row inside _factored_gamma_head_fold
        # (0 slice compiles) when V_q is resident; for non-resident VSource
        # (QHostSpill/QDiskSpill/DiskVStaticSource) stream only the 1-q Gamma row
        # and route through the existing v_indexed=False branch.
        v_op = QirrOperator.of(V_q)
        v_src = VSource.of(v_op.values)
        q0_hits = np.flatnonzero(np.asarray(v_op.full_rows) == 0)
        _s0 = int(v_op.sym_idx[0]) if np.asarray(v_op.sym_idx).size > 0 else -1
        _perm0 = np.asarray(v_op.sym_perm)
        _ltab0 = np.asarray(v_op.L_table)
        _q0_is_id_op = (
            0 <= _s0 < int(v_op.n_sym_spatial)
            and _s0 < _perm0.shape[0]
            and np.array_equal(_perm0[_s0], np.arange(_perm0.shape[1], dtype=_perm0.dtype))
            and _s0 < _ltab0.shape[0]
            and not np.any(_ltab0[_s0])
        )
        v_is_q0_rep = (
            v_src.ndim == 3
            and q0_hits.size == 1
            and int(v_op.irr_idx[0]) == int(q0_hits[0])
            and _q0_is_id_op
        )
        q0_rep = int(q0_hits[0]) if v_is_q0_rep else -1
        v_has_q0_row = bool(v_is_q0_rep and v_src.is_resident)
        _owns_v_gamma = False
        if v_has_q0_row:
            v_gamma = None
        elif not v_src.is_resident:
            if not v_is_q0_rep:
                raise ValueError(
                    "GATE tangential_head: non-resident VSource requires an "
                    "identity Gamma representative row"
                )
            v_gamma = v_src.gamma_row(q0_rep, mesh_xy)
            _owns_v_gamma = True
        else:
            v_gamma = v_op.representative_row(0)
        v_mu_r, v_mu_c = int(v_src.shape[-2]), int(v_src.shape[-1])
        intraband = _metal_intraband(response)
        static_flags = _static_rows(points, config, metal=intraband is not None)
        static_metal_indices = [i for i, sf in enumerate(static_flags) if sf and intraband is not None]
        static_metal_set = set(static_metal_indices)
        dyn_indices = [i for i in range(len(points)) if i not in static_metal_set]
        resident = int(b.size*b.dtype.itemsize//mesh_xy.size + poles.size*8)
        rep_sh = NamedSharding(mesh_xy, P())
        if dyn_indices:
            if response.Y_x is None or response.Z_y is None:
                raise ValueError("body-screened QSGW head requested without head/body wings")
            if (v_mu_r != int(response.Y_x.shape[-1])
                    or v_mu_c != int(response.Z_y.shape[-2])):
                raise ValueError(
                    "QSGW head-wing centroid extents do not match W(Gamma): "
                    f"Y={response.Y_x.shape}, W={(v_mu_r, v_mu_c)}, Z={response.Z_y.shape}")
            perms, anti, has_sym = _gamma_stabilizer_tables(meta, header)
            # Fold all len(points) rows in ONE kernel without slicing Y_x/Z_y on device;
            # static-metal rows use a finite dummy node and are discarded on host.
            z_all_np = np.asarray(
                [1j if i in static_metal_set else nodes[i] for i in range(len(points))],
                dtype=np.complex128)
            z_all_dev = device_put_process_local(z_all_np, rep_sh)
            perms_dev = device_put_process_local_cached(np.asarray(perms, dtype=np.int32), rep_sh)
            anti_dev = device_put_process_local_cached(np.asarray(anti, dtype=bool), rep_sh)
            vol_dev = device_put_process_local_cached(np.float64(meta.cell_volume), rep_sh)
            if v_has_q0_row:
                fold_fn = _factored_gamma_head_fold(
                    mesh_xy, ordered=ordered, has_sym=has_sym, v_indexed=True)
                q0_dev = device_put_process_local_cached(np.int32(q0_rep), rep_sh)
                fold_dev = fold_fn(
                    z_all_dev, response.Y_x, response.Z_y, v_op.values, q0_dev,
                    b, poles, counts, perms_dev, anti_dev, vol_dev)
            else:
                fold_fn = _factored_gamma_head_fold(
                    mesh_xy, ordered=ordered, has_sym=has_sym, v_indexed=False)
                fold_dev = fold_fn(
                    z_all_dev, response.Y_x, response.Z_y, v_gamma,
                    b, poles, counts, perms_dev, anti_dev, vol_dev)
            fold_host = np.asarray(jax.device_get(fold_dev), dtype=np.complex128)
            s_direct_host = np.asarray(
                jax.device_get(response.S_direct)
                if isinstance(response.S_direct, jax.Array) else response.S_direct,
                dtype=np.complex128)
            if response.fold_scale is None:
                s_eff_all = s_direct_host + fold_host
            else:
                M_host = np.asarray(
                    jax.device_get(response.fold_scale)
                    if isinstance(response.fold_scale, jax.Array) else response.fold_scale,
                    dtype=np.complex128)
                s_eff_all = s_direct_host + 0.5 * (
                    M_host @ fold_host + fold_host @ np.swapaxes(M_host, -1, -2))
            for i in dyn_indices:
                factored_s_by_idx[i] = s_eff_all[i]
        if static_metal_indices:
            v_gamma_3d = (v_op.values[q0_rep:q0_rep + 1] if v_has_q0_row
                          else v_src.read_1q(q0_rep, mesh_xy) if not v_src.is_resident
                          else v_gamma[None])
            if _owns_v_gamma and isinstance(v_gamma, jax.Array) and not v_gamma.is_deleted():
                v_gamma.delete()
                v_gamma = None
            # A metal's static row dresses W(Gamma, 0) through metal_static_gamma_body
            # (requires the single dense N_mu x N_mu matrix at z = 0). Reuse the
            # compiled executable rather than discarding the AOT compile.
            route = _gamma_gemm_route(mesh_xy, b.shape,
                                      ledger.room_bytes_per_rank(ambient) - resident)
            evaluate = _realized_gamma_body(mesh_xy, realize, route, ordered)
            args = (b, poles, counts, v_gamma_3d)
            z_probe = device_put_process_local_cached(np.complex128(1j), rep_sh)
            all_args = (z_probe, *args)
            ckey = (
                evaluate,
                jax.tree.structure(all_args),
                tuple(
                    (tuple(x.shape), str(x.dtype), getattr(x, "sharding", None))
                    if hasattr(x, "shape") and hasattr(x, "dtype")
                    else (type(x), x)
                    for x in jax.tree.leaves(all_args)
                ),
            )
            evaluate_compiled = _REALIZED_GAMMA_BODY_COMPILED.get(ckey)
            if evaluate_compiled is None:
                evaluate_compiled = evaluate.lower(*all_args).compile()
                _REALIZED_GAMMA_BODY_COMPILED[ckey] = evaluate_compiled
            stats = evaluate_compiled.memory_analysis()
            if stats is None:
                raise ValueError("GATE tangential_head: matrix evaluation memory unavailable")
            native = distrib_la.matmul_workspace_bytes_per_rank(
                mesh_xy, (b.shape, (b.shape[0], b.shape[2], b.shape[1])), np.complex128,
                backend=route[0], batched_route=route[1])
            name, _ = _reserve(meta, "head", resident,
                3*stats.output_size_in_bytes+stats.temp_size_in_bytes+native)
            ledger.live_stages = ambient+(name,)
        else:
            if _owns_v_gamma and isinstance(v_gamma, jax.Array) and not v_gamma.is_deleted():
                v_gamma.delete()
                v_gamma = None
            name, _ = _reserve(meta, "head", resident, 0)
            ledger.live_stages = ambient+(name,)
    # Non-static-metal rows already folded directly in O(3 N_mu K) above;
    # any metal static row evaluates W(Gamma, 0) once via the retained executable.
    # The mini-BZ cell averages of all points share one draw and one batched D2H transfer.
    terms = []
    with timing.section("head.sample_terms", announce=True,
                        label="tangential head sample terms"):
        for index, point in enumerate(points):
            if micro:
                # The density ladder has already summed microscopic local
                # fields. Its common head owner restores only the omitted
                # macroscopic Coulomb term; a Schur fold here counts twice.
                samples.append(response_samples[index])
                continue
            if index in factored_s_by_idx:
                terms.append(dict(
                    omega=complex(response.omegas[index]),
                    static_row=bool(static_flags[index]),
                    S_effective=factored_s_by_idx[index],
                    static_kappa2=response.static_kappa2_bohr2,
                    response_kind="full_local_fields",
                    source_prefix="head_schur",
                ))
                continue
            value = evaluate_compiled(
                device_put_process_local(np.complex128(nodes[index]), rep_sh), *args)
            total = value[0]
            terms.append(iteration_head_sample_terms(response, index, total,
                meta=meta, config=config, mesh=mesh_xy))
            del total, value
        if not micro:
            del b, poles, counts, factored_s_by_idx
            if args is not None:
                del args, evaluate_compiled
    import time as _time
    _t_head0 = _time.perf_counter()
    _slab_anchor = None
    if terms:
        rows = [t for t in terms if isinstance(t, dict)]
        _slab_pade_lambda = None
        _slab_pade_model = None
        if (not micro and material_class != "metal"
                and int(getattr(meta, "sys_dim", 3) or 3) == 2 and rows):
            from .slab_q1_head import build_tangential_slab_q1_anchor, resolve_slab_q0_pade_mode
            _pade_mode = resolve_slab_q0_pade_mode(config)
            if _pade_mode != "off":
                _orig_i = min(range(len(rows)), key=lambda i: abs(complex(rows[i]["omega"])))
                if abs(complex(rows[_orig_i]["omega"])) > 1.0e-12:
                    log.debug(
                        "  slab q1 anchor: no static omega=0 row in head plan (min |z|=%.3g); skipping",
                        abs(complex(rows[_orig_i]["omega"])),
                    )
                else:
                    _s0_eff = rows[_orig_i]["S_effective"]
                    if isinstance(_s0_eff, jax.Array):
                        _s0_eff = np.asarray(jax.device_get(_s0_eff), dtype=np.complex128)
                    with timing.section("head.slab_q1_anchor", announce=False):
                        _slab_anchor = build_tangential_slab_q1_anchor(
                            handle, header, V_q, meta, config,
                            mesh_xy=mesh_xy, wfn=wfn, S_eff_0=_s0_eff, mode=_pade_mode,
                        )
                    if _slab_anchor is not None and not _slab_anchor.used_fallback:
                        _slab_pade_lambda = float(_slab_anchor.lambda_bohr2)
                        _slab_pade_model = str(_slab_anchor.mode)
        with timing.section("head.cell_average", announce=True,
                        label="tangential head mini-BZ average"):
            averaged = iter(finalize_iteration_head_rows(
                response, rows, wfn=wfn, meta=meta, config=config,
                slab_pade_lambda=_slab_pade_lambda,
                slab_pade_model=_slab_pade_model))
            samples = [next(averaged) if isinstance(t, dict) else t for t in terms]
    ledger.live_stages = ambient
    _head_details: list[tuple[str, str]] = []
    if jax.process_index() == 0 and samples:
        origin = min(range(len(points)), key=lambda i: abs(points[i]))
        s0 = samples[origin]
        vc0_r = float(complex(s0.vc0).real)
        wc0_r = float((complex(s0.wcoul0) - complex(s0.vc0)).real)
        log.debug(f"  tangential head: origin sample z={complex(points[origin]):.6g} Ry, "
                  f"W^c={complex(s0.wcoul0) - complex(s0.vc0):.9g} Ry bohr^3 "
                  f"(<v>={vc0_r:.9g})")
        _head_details.append(("bare <v>", f"{vc0_r:.1f} Ry*bohr^3"))
        _head_details.append(("screened W^c(0)", f"{wc0_r:.1f} Ry*bohr^3"))
        if _slab_anchor is not None:
            _tag = " [fallback]" if _slab_anchor.used_fallback else ""
            _head_details.append((
                f"2D q1 ({_slab_anchor.mode})",
                f"q1={_slab_anchor.q1_bohr:.3f}, eps_M={_slab_anchor.eps_m_q1_0:.2f} "
                f"(lin {_slab_anchor.eps_m_lin_q1_0:.2f}), lam={_slab_anchor.lambda_bohr2:.2f} bohr^2"
                + _tag,
            ))
        if getattr(s0, "S_cart", None) is not None:
            _S = np.real(np.asarray(s0.S_cart))
            _eigs = 8.0 * np.pi * np.linalg.eigvalsh(0.5 * (_S + _S.T))
            log.debug("  tangential head: origin interband 8 pi qhat.S.qhat principal = "
                      + "/".join(f"{x:.6g}" for x in _eigs))
            if material_class != "metal":
                from .production_report import format_dielectric_tensor_details
                _sys_dim = getattr(getattr(config, "system", None), "sys_dim", None)
                if _sys_dim is None:
                    _sys_dim = getattr(config, "sys_dim", None)
                _dim_int = int(_sys_dim) if _sys_dim is not None else None
                _eps_lbl = (
                    "eps_M(0) (RPA, supercell)" if _dim_int == 2 else "eps_M(0) (RPA, Cart.)"
                )
                _head_details.extend(format_dielectric_tensor_details(
                    s0.S_cart, label=_eps_lbl, sys_dim=_dim_int, wfn=wfn, meta=meta,
                ))
            else:
                _head_details.append((
                    "S interband",
                    "(" + ", ".join(f"{x:.2f}" for x in _eigs) + ")  [8*pi*qhat.S.qhat]",
                ))
        if material_class == "metal" and response is not None:
            from .qsgw_head import plasma_frequencies_ev
            _fs = getattr(response, "fermi_surface", None)
            if _fs is not None and getattr(_fs, "physical_drude", None) is not None:
                _wp_phys = plasma_frequencies_ev(_fs.physical_drude)
                _wp_cell = plasma_frequencies_ev(_fs.drude_tensor)
                _head_details.append((
                    "physical omega_p",
                    "/".join(f"{x:.2f}" for x in _wp_phys) + " eV (exact multiplets)",
                ))
                _head_details.append((
                    "cell omega_p_C",
                    "/".join(f"{x:.2f}" for x in _wp_cell) + " eV (incl. 2-band Pade share)",
                ))
            elif getattr(response, "drude_tensor", None) is not None:
                _wp = plasma_frequencies_ev(response.drude_tensor)
                _head_details.append(("omega_p", "/".join(f"{x:.2f}" for x in _wp) + " eV"))
            _kap = getattr(response, "static_kappa2_bohr2", None)
            if _kap is not None:
                _head_details.append(("Thomas-Fermi", f"kappa_TF^2 = {float(_kap):.4f} bohr^-2"))
    with timing.section("head.mpa_fit", announce=True,
                        label="tangential head pole fit"):
        # The rows past the fit nodes include the imaginary-axis moment rule,
        # folded through this same exact Gamma body (qsgw_head.head_moment_m1).
        head = fit_head_samples(samples[:len(z)], z, int(config.mpa.n_poles),
            model=("bse_resolvent_micro_" if micro else "qsgw_schur_") + config.mpa.pole_solver,
            solve=config.mpa.pole_solver, occupation_state=occupation_state,
            moment_m1=head_moment_m1(samples, points, metal=material_class == "metal"))
    if jax.process_index() == 0:
        log.debug(head_moment_report(head))
        _hprov = head.get("provenance") or {}
        if _hprov.get("moment_m1") is not None:
            _m1 = float(np.real(_hprov["moment_m1"]))
            _mrule = str(_hprov.get("moment_rule") or "24-pt GL")
            log.debug(
                f"  tangential head M_-1 pin: {_m1:.4g} Ry*bohr^3 "
                f"({_mrule}; controls dSigma/dw & Z)"
            )
        from common.production_report import emit_milestone
        emit_milestone(
            "Computed q -> 0 head-wing corrections",
            elapsed_s=_time.perf_counter() - _t_head0,
            details=_head_details,
        )
    from file_io.tagged_arrays import _array_sha256, build_artifact_identity
    _head_art = build_artifact_identity(
        cfg=config, meta=meta,
        sections=("head", "coulomb"),
        extras={
            "head": {
                "head_model": str(head.get("model", "")),
                "omega_p_sha256": _array_sha256(head.get("Omega_p")),
                "b_p_sha256": _array_sha256(head.get("B_p")),
            },
        },
        mesh=mesh_xy,
    )
    head.update(
        identity=handle["identity"],
        body_digest=handle["digest"],
        head_digest=_head_art["digest"],
        completion=True,
    )
    iteration = IterationHeadSamples(omegas=points, samples=tuple(samples),
        sigma_energies_ry=np.asarray(wfns.enk[:, wfns.slices.sigma]),
        sigma_occupations=np.asarray(wfns.occ[:, wfns.slices.sigma]) if occupation_state is None else
            np.asarray(occupation_state.f_kn[:, wfns.slices.sigma]),
        efermi_ry=float(meta.tangential_recipe["census"]["mu_ry"]))
    return head, iteration
