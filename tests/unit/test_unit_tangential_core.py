"""Consolidated LORRAX test suite: ``tests/unit/test_unit_tangential_core.py``.

Covers: test_tangential_batch_bound, test_tangential_batch_precheck, test_tangential_decoupled, test_tangential_head_ordered_fold, test_tangential_interrupted_head_cpu, test_tangential_passivity_refusal, test_tangential_sc_map_identity_cpu.
"""

# ==========================================================================
# Source: tests/test_tangential_batch_bound.py
# ==========================================================================
import ast
import copy
from pathlib import Path
import random
import sys
import types
import unittest
from unittest.mock import patch


def policy(*, legacy=False):
    source=Path(__file__).parents[2]/'src/gw/tangential_execution.py'
    node=next(n for n in ast.parse(source.read_text()).body
              if isinstance(n,ast.FunctionDef) and n.name=='face_batch_width')
    if legacy:
        node=copy.deepcopy(node)
        loop=next(n for n in node.body if isinstance(n,ast.While))
        # Remove only the new forced-one shortcut, preserving the actual old policy.
        candidates=[n for n in loop.body if isinstance(n,ast.If) and len(n.body)==2
            and isinstance(n.body[0],ast.Assign) and isinstance(n.body[1],ast.Continue)
            and isinstance(n.body[0].value,ast.Constant) and n.body[0].value.value==1]
        assert len(candidates)==1
        loop.body.remove(candidates[0])
    scope={}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),scope)
    return scope['face_batch_width']


def run(fn, *, count, room, resident, workspace, compiled, selection=None):
    module=types.ModuleType('gw.tangential_capacity')
    calls=[]
    class Capacity:
        def __init__(self,*a,**kw):
            self.batch_width=1
            self.program_bytes=None
        def resident_quote(self,side,*,phase,**kw):
            return dict(resident_bytes_per_rank=(0 if phase=='selection' else
                resident[self.batch_width]+int(self.program_bytes or 0)))
        def quote(self,side,*,phase,**kw):
            return self.resident_quote(side,phase=phase),dict(eigh=(0 if phase=='selection'
                else workspace[self.batch_width]))
    class Ledger:
        def preview(self,*,resident_bytes_per_rank,workspace_bytes_per_rank,**kw):
            total=resident_bytes_per_rank+workspace_bytes_per_rank
            return dict(device_budget_status='PASS' if total<=room else 'FAIL',
                        aggregate_bytes_per_rank=total,available_device_bytes_per_rank=room,
                        workspace_bytes_per_rank=workspace_bytes_per_rank)
    module.ConstructorCapacity=Capacity
    module.face_eigh_room=lambda row,*a,**kw:row['available_device_bytes_per_rank']-row['aggregate_bytes_per_rank']
    def quote(width,room):
        calls.append(width)
        return compiled(width), 0
    with patch.dict(sys.modules,{'gw.tangential_capacity':module}):
        result=fn(None,None,mesh=None,ledger=Ledger(),upstream=(),side=1,nq=count,
                  compiled=quote,selection=selection)
    return result,calls


class ForcedMinimum(unittest.TestCase):
    def test_real_native_receipt_skips_only_the_doomed_quote(self):
        # Exact scalar rows from the archived P4 Fe native AOT replay.
        room=24_719_883_000
        resident={6:9_311_366_400,1:1_551_894_400}
        workspace={6:80_224_667_313,1:33_683_351_377}
        prices={6:205_488_697_493,1:31_215_187_903}
        args=dict(count=6,room=room,resident=resident,workspace=workspace)
        old,old_calls=run(policy(legacy=True),compiled=lambda w:prices[w],**args)
        def selected_only(width):
            self.assertEqual(width,1,'doomed full-program compile must not run')
            return prices[width]
        new,new_calls=run(policy(),compiled=selected_only,**args)
        self.assertEqual(new,old)
        self.assertEqual(old_calls,[6,1])
        self.assertEqual(new_calls,[1])

    def test_boundary_and_nonmonotone_price_properties(self):
        rng=random.Random(317)
        for _ in range(1000):
            n=rng.randint(1,31)
            room=rng.randint(0,600)
            resident={w:rng.randint(0,1200) for w in range(1,n+1)}
            workspace={w:rng.randint(0,1200) for w in resident}
            prices={w:rng.randint(0,2400) for w in resident}
            args=dict(count=n,room=room,resident=resident,workspace=workspace,
                      compiled=lambda w:prices[w])
            old,old_calls=run(policy(legacy=True),**args)
            new,new_calls=run(policy(),**args)
            self.assertEqual(new,old)
            self.assertTrue(set(new_calls).issubset(old_calls))
        # Floor division equals one at its boundary; two still needs its quote.
        for lower,expected in ((101, [1]),(100,[2,1])):
            result,calls=run(policy(),count=2,room=100,resident={1:0,2:lower},
                workspace={1:0,2:0},compiled=lambda w:200 if w==2 else 1)
            self.assertEqual(calls,expected)

    def test_zero_bound_and_selected_exceptions_are_preserved(self):
        result,calls=run(policy(),count=2,room=0,resident={1:0,2:0},workspace={1:0,2:0},
                         compiled=lambda w:1)
        self.assertEqual(calls,[2,1])
        error=RuntimeError('selected compile failure')
        def fail(width):
            raise error
        for legacy in (False,True):
            with self.assertRaises(RuntimeError) as caught:
                run(policy(legacy=legacy),count=1,room=0,resident={1:1},workspace={1:1},compiled=fail)
            self.assertIs(caught.exception,error)


# ==========================================================================
# Source: tests/test_tangential_batch_precheck.py
# ==========================================================================
import ast
from pathlib import Path
import types
import sys
import unittest
from unittest.mock import patch


class BatchProposal(unittest.TestCase):
    def test_first_trace_exposes_distinct_checked_eighs(self):
        import jax
        import jax.numpy as jnp
        from distrib_la import checked_shapes
        from distrib_la._result_check import raise_if_failed

        def body(x):
            status = (jnp.any(jnp.isnan(x)), jnp.zeros((1, 1)))
            for n in (12, 4, 4):
                raise_if_failed(status, "eigh", n, x.dtype, "workspace trace")
            return x

        arg = jax.ShapeDtypeStruct((5, 12), jnp.complex64)
        shape, sites = checked_shapes(body, arg, with_eighs=True)
        self.assertEqual(shape, checked_shapes(body, arg))
        self.assertEqual(sites, ((12, arg.dtype), (4, arg.dtype)))

    def test_scratch_follows_the_decided_local_share(self):
        import numpy as np
        from distrib_la import ROUTE_BATCH_RESHARD, StackRoute
        from distrib_la import workspace

        plan = types.SimpleNamespace(mesh=object())
        plan.stack_route = lambda shape, dtype, traced: (
            StackRoute(ROUTE_BATCH_RESHARD, 2, 1) if shape[-1] == 2448 else StackRoute("scan"))
        with patch.object(workspace, "local_eigh_workspace", return_value=388709728) as query:
            got = workspace.resharded_eigh_scratch(plan, 5, ((2448, np.complex128), (1152, np.complex128)))
        query.assert_called_once_with(plan.mesh, 2, 2448, np.complex128, batched=True)
        self.assertEqual(got, 388709728)

    def run_policy(self, resident, workspace, room, *, selection=True, held=0):
        source = Path(__file__).parents[2] / 'src/gw/tangential_execution.py'
        node = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'face_batch_width')
        module = types.ModuleType('gw.tangential_capacity')
        queried = []

        class Capacity:
            def __init__(self, *a, **kw):
                self.batch_width, self.program_bytes = 1, None
            def resident_quote(self, side, *, phase, **kw):
                value = resident[self.batch_width] if phase == 'selection' else int(self.program_bytes or 0)
                return {'resident_bytes_per_rank': value}
            def quote(self, side, *, phase, **kw):
                if phase == 'selection':
                    queried.append(self.batch_width)
                    return self.resident_quote(side, phase=phase), {'eigh': workspace[self.batch_width]}
                return self.resident_quote(side, phase=phase), {'eigh': 0}

        class Ledger:
            def preview(self, *, resident_bytes_per_rank, workspace_bytes_per_rank, **kw):
                total = resident_bytes_per_rank + workspace_bytes_per_rank
                return {'device_budget_status': 'PASS' if total <= room else 'FAIL',
                        'aggregate_bytes_per_rank': total,
                        'available_device_bytes_per_rank': room,
                        'workspace_bytes_per_rank': workspace_bytes_per_rank}

        module.ConstructorCapacity = Capacity
        module.face_eigh_room = lambda *a, **kw: max(0, room)
        scope = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), scope)
        with patch.dict(sys.modules, {'gw.tangential_capacity': module}):
            chosen, receipt = scope['face_batch_width'](
                None, None, mesh=None, ledger=Ledger(), upstream=(), side=1,
                nq=max(resident), compiled=lambda width, room: (1, 0),
                selection={'sample_batch': 1} if selection else None, held=held)
        return chosen, receipt, queried

    def test_only_earlier_rounds_occupy_output_storage(self):
        resident = {w: (1 if w <= 5 else 100) for w in range(1, 9)}
        workspace = {w: 0 for w in resident}
        width, receipt, _ = self.run_policy(resident, workspace, 10, held=16)
        self.assertEqual((width, receipt['prior_output_bound_per_rank']), (4, 8))
        width, receipt, _ = self.run_policy(resident, workspace, 10, selection=False, held=16)
        self.assertEqual((width, receipt['prior_output_bound_per_rank']), (8, 0))

    def test_full_price_winner_and_last_parent_are_preserved(self):
        for room in (0, 40, 110, 220, 2000):
            # Nonmonotone workspace ensures that skipping a resident failure
            # does not assume the provider's total price is monotone.
            resident = {w: 7*w + (w % 4) for w in range(1, 24)}
            workspace = {w: (w % 5)*13 for w in resident}
            expected = max((w for w in resident if resident[w]+workspace[w] <= room), default=1)
            chosen, receipt, queried = self.run_policy(resident, workspace, room)
            self.assertEqual(chosen, expected)
            self.assertIn(chosen, queried)
            self.assertTrue(all(w == 1 or resident[w] <= room for w in queried))
            self.assertEqual(receipt['selection']['aggregate_bytes_per_rank'],
                             resident[chosen] + workspace[chosen])

    def test_absent_selection_keeps_reduction_route(self):
        chosen, receipt, queried = self.run_policy({w: w for w in range(1, 8)},
                                                   {w: 0 for w in range(1, 8)}, 10,
                                                   selection=False)
        self.assertEqual(chosen, 7)
        self.assertIsNone(receipt['selection'])
        self.assertEqual(queried, [])


# ==========================================================================
# Source: tests/test_tangential_decoupled.py
# ==========================================================================
import numpy as np
import pytest
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh():
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _model(rng, n, k):
    mu = np.sort(rng.uniform(0.5, 4.0, k))                       # inverse poles, Ry^-2
    c = rng.normal(size=(n, k)) + 1j * rng.normal(size=(n, k))
    return mu, c / np.sqrt(n)


def _w(mu, c, z):
    return (c * (1 / (z * mu - 1))[None, :]) @ np.conj(c.T)


def _dw(mu, c, z):
    return (c * (-mu / (z * mu - 1) ** 2)[None, :]) @ np.conj(c.T)


def _moment(mu, c, k):
    return (c * (mu ** -(k + 1))[None, :]) @ np.conj(c.T)


def _orthonormal(rng, n, w):
    q, _ = np.linalg.qr(rng.normal(size=(n, w)) + 1j * rng.normal(size=(n, w)))
    return q


def _pencil(mesh, seed=0, n=24, k=24, width=4, iw=2, q=4):
    """States, infinity panels and tables of ``q`` parents in the ordered paired layout."""
    from gw.tangential_directions import port_extent
    from gw.tangential_local import round_tables
    rng = np.random.default_rng(seed)
    extent = port_extent(mesh)
    nodes = [0.7j, 1.9j]
    models = [_model(rng, n, k) for _ in range(q)]
    directions = [[_orthonormal(rng, n, width) for _ in nodes] for _ in range(q)]
    states = []
    for sign in (1, -1):
        for a, z in enumerate(nodes):
            zz = sign * z
            qs = np.stack([directions[p][a] for p in range(q)])
            os_ = np.stack([_w(*models[p], zz) @ directions[p][a] for p in range(q)])
            ds = np.stack([_dw(*models[p], zz) @ directions[p][a] for p in range(q)])
            states.append((np.full(q, zz, np.complex128), qs, os_, ds))
    moments = [np.stack([_moment(*models[p], kk) for p in range(q)]) for kk in range(4)]
    qi = np.stack([np.linalg.eigh((moments[1][p] + np.conj(moments[1][p].T)) / 2)[1][:, -iw:] for p in range(q)])
    infinity = (qi, *(np.einsum("pij,pjk->pik", m, qi) for m in moments))
    counts = np.full((q, len(states)), width)
    widths = [extent(width)] * len(states)
    tables = round_tables(counts, widths, [s[0][0] for s in states], [iw] * q, extent(iw),
                          column_extent=extent, ordered=True, odd_moments=True)
    return states, infinity, tables, models


def _pad(a, w):
    return np.pad(a, ((0, 0), (0, 0), (0, w - a.shape[-1])))


def _placer(states, infinity, width, iw):
    """Place the pencil's states and infinity panels (zero-padded to the carrier) on a sharding."""
    def place(sharding):
        put = lambda a: jax.device_put(np.asarray(a), sharding)
        return ([(s[0], put(_pad(s[1], width)), put(_pad(s[2], width)), put(_pad(s[3], width))) for s in states],
                tuple(put(_pad(a, iw)) for a in infinity))
    return place


def test_face_routes_match_the_local_round(monkeypatch):
    """The decoupled face route (stage programs over sub-batches, eighs over every parent) and the
    scalar route's face round (one program, ``face_reduce_round``, pencil columns in the face's
    tile-interleaved order) against the local round on the synthetic pencil."""
    mesh = _mesh()
    import gw.tangential_execution as ex
    from gw.tangential_directions import port_extent
    from gw.tangential_execution import face_reduce_decoupled, face_ritz_carrier
    from gw.tangential_local import BATCH, reduce_round
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_recipe import shared_real_pole_gates_ordered_v1
    extent = port_extent(mesh)
    states, infinity, tables, models = _pencil(mesh)
    q = len(models)
    width, iw = extent(4), extent(2)
    gram_keep = shared_real_pole_gates_ordered_v1["normalized_gram_keep"]["sector_threshold"]
    budget = 8
    side = int(tables["active"].shape[-1])
    place = _placer(states, infinity, width, iw)
    ls, li = place(NamedSharding(mesh, P(BATCH)))
    local = reduce_round(ls, li, tables, real=q, mesh_xy=mesh, native_eigh=_local_eigenplan(mesh, side).native_fn,
                         ordered=True, odd_moments=True, keep_budget=budget, retain_span=True, gram_keep=gram_keep)
    assert local[1][0].shape[-1] == side  # The CT round consumes this signed layout.
    fs, fi = place(NamedSharding(mesh, P(None, "x", "y")))
    for sub in (q, 2, 1):
        plan = _local_eigenplan(mesh, side)
        held = list(fs)
        dec = face_reduce_decoupled(held, fi, tables, mesh=mesh, eigh_plans=(plan, plan, plan), width=sub,
                                    ordered=True, odd_moments=True, keep_budget=budget, retain_span=True,
                                    gram_keep=gram_keep, carrier=face_ritz_carrier(mesh, budget))
        assert all(len(s) == 3 for s in held)          # the dW Q panels were released
        ld, dd = (jax.tree.map(np.asarray, r[3][0]) for r in (local, dec))
        assert np.all(dd["paired_metric_inverse_root_residual_relative"] < 1e-12), sub
        assert np.array_equal(ld["paired_metric_inverse_root_iterations"],
                              dd["paired_metric_inverse_root_iterations"]), sub
        for key in ("gram_spectrum_relative", "gram_min_relative", "paired_min_relative", "retained_metric_relative"):
            assert np.allclose(ld[key], dd[key], rtol=1e-8, atol=1e-12), (sub, key)
        for key in ("retained_rank", "paired_rank", "positive_count", "gram_valid", "orientation_paired"):
            assert np.array_equal(ld[key], dd[key]), (sub, key)
        lb, lp, la = (np.asarray(a) for a in local[0])
        db, dp, da = (np.asarray(a) for a in dec[0])
        assert dec[0][0].sharding.spec == P(None, "x", "y")
        assert np.array_equal(la, da)
        assert np.allclose(np.where(la, lp, 0), np.where(da, dp, 0), rtol=1e-8, atol=1e-10), sub
        for p in range(q):
            assert np.allclose(lb[p] @ np.conj(lb[p].T), db[p] @ np.conj(db[p].T), rtol=1e-7, atol=1e-9), (sub, p)
        # The face span's rows are in the face's tile-interleaved pencil order: position k of
        # the face holds row standard[k] of the whole-matrix order.
        from gw.tangential_pencil import join_vectors, split_vectors
        f = int(tables["order"].shape[-1])
        standard = join_vectors(split_vectors(np.arange(side)[None], (f // 2, f // 2, (side - f) // 2, (side - f) // 2), 1),
                                int(mesh.shape["y"]))[0]
        ly, dy = np.asarray(local[4]), np.zeros_like(np.asarray(dec[4]))
        dy[:, standard] = np.asarray(dec[4])
        for p in range(q):
            assert np.allclose(ly[p] @ np.conj(ly[p].T), dy[p] @ np.conj(dy[p].T), rtol=1e-7, atol=1e-9), (sub, p)

    # The scalar route's face round on a second pencil; its eigh stacks on route (c), as the staged
    # route's run on CPU.
    monkeypatch.setattr(ex, "face_eigh", lambda mesh_, n, room=None, backend=None: _local_eigenplan(mesh_, int(n)))
    states, infinity, tables, models = _pencil(mesh, seed=2)
    q = len(models)
    side = int(tables["active"].shape[-1])
    place = _placer(states, infinity, width, iw)
    ls, li = place(NamedSharding(mesh, P(BATCH)))
    local = reduce_round(ls, li, tables, real=q, mesh_xy=mesh, native_eigh=_local_eigenplan(mesh, side).native_fn,
                         ordered=True, odd_moments=True, keep_budget=8, gram_keep=gram_keep)
    fs, fi = place(NamedSharding(mesh, P(None, "x", "y")))
    face = ex.face_reduce_round(fs, fi, tables, mesh=mesh, budget=None, ordered=True, odd_moments=True,
                                keep_budget=8, eigh_backend="auto", room=1 << 30, admit=False, gram_keep=gram_keep,
                                carrier=ex.face_ritz_carrier(mesh, 8), consume_states=True)
    assert not fs
    for result, carrier in ((local, 8), (face, face_ritz_carrier(mesh, 8))):
        signed_factors, inverse_poles, signed_mask = result[1]
        assert signed_factors.shape[-1] == inverse_poles.shape[-1] == signed_mask.shape[-1] == 2 * carrier < side
    (lb, lp, la), (fb, fp, fa) = ([np.asarray(a) for a in r[0]] for r in (local, face))
    assert np.array_equal(la, fa)
    assert np.allclose(np.where(la, lp, 0), np.where(fa, fp, 0), rtol=1e-8, atol=1e-10)
    for p in range(q):
        assert np.allclose(lb[p] @ np.conj(lb[p].T), fb[p] @ np.conj(fb[p].T), rtol=1e-7, atol=1e-9), p


# ==========================================================================
# Source: tests/test_tangential_head_ordered_fold.py
# ==========================================================================
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

NK, NS, MU, NB, NOCC = 2, 2, 6, 8, 3
C = 4.0 / (NK * 1 * NS)          # pref_inter, nspin = 1, nspinor = 2
OMEGAS = np.array([0.4j, 0.15 + 0.6j, 1.3j, -0.15 - 0.6j, -0.4j])


def _meshes():
    out = [Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))]
    if len(jax.devices()) >= 4:
        out.append(Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y")))
    return out


def _system(seed, trs):
    rng = np.random.default_rng(seed)
    e = np.sort(rng.uniform(-1.5, 1.5, (NK, NB)), axis=1)
    e[:, NOCC:] += 0.4                                   # an insulating gap
    f = np.zeros((NK, NB)); f[:, :NOCC] = 1.0
    psi = rng.normal(size=(NK, NS, MU, NB))
    D = rng.normal(size=(3, NK, NB, NB))
    if not trs:
        psi = psi + 1j * rng.normal(size=psi.shape)
        D = D + 1j * rng.normal(size=D.shape)
    D = 0.5 * (D + np.conj(np.swapaxes(D, -1, -2)))       # Hermitian position vertex
    dE = e[:, :, None] - e[:, None, :]
    v = -dE[None] * D                                    # energy-scaled head vertex P
    return e, f, psi.astype(np.complex128), D.astype(np.complex128), v.astype(np.complex128)


def _kernel_wings(mesh, e, f, psi, v):
    from gw.qsgw_head import head_wings_sharded
    wfns = SimpleNamespace(layout="face", psi_mun=jnp.asarray(psi),
                           psi_nmu=jnp.asarray(psi.transpose(0, 3, 1, 2)),
                           enk=jnp.asarray(e), occ=jnp.asarray(f), slices=None,
                           green_parent=None)
    Y, Z = head_wings_sharded(jnp.asarray(v), wfns, jnp.asarray(e), jnp.asarray(f),
                              jnp.asarray(OMEGAS), mesh=mesh, nb_logical=NB, nk_tot=NK,
                              nspin=1, nspinor=NS, eta_ry=0.0)
    return np.asarray(Y), np.asarray(Z)


def _lehmann_wings(e, f, psi, D):
    """Direct chi0 wing: every ordered pair x != y, (f_y - f_x) conj(D_xy) rho_xy / (z - dE)."""
    rho = np.einsum("ksmx,ksmy->kxym", np.conj(psi), psi)
    dE = e[:, :, None] - e[:, None, :]
    fd = f[:, None, :] - f[:, :, None]
    off = ~np.eye(NB, dtype=bool)[None]
    Y = np.zeros((len(OMEGAS), 3, MU), complex); Z = np.zeros((len(OMEGAS), MU, 3), complex)
    for w, z in enumerate(OMEGAS):
        g = np.where(off, 0.5 * C * fd / (z - dE + (~off)), 0.0)
        Y[w] = np.einsum("akxy,kxy,kxym->am", np.conj(D), g, rho)
        Z[w] = np.einsum("akxy,kxy,kxym->ma", D, g, np.conj(rho))
    return Y, Z


def _old_even_wings(e, f, psi, v):
    """The pre-2026-10-19 kernel: energy-ordered pairs, -c f A / (z^2 - dE^2)."""
    rho = np.einsum("ksmx,ksmy->kxym", np.conj(psi), psi)
    dE = e[:, :, None] - e[:, None, :]
    fd = f[:, None, :] - f[:, :, None]
    Y = np.zeros((len(OMEGAS), 3, MU), complex)
    for w, z in enumerate(OMEGAS):
        g = np.where(dE > 0, -C * fd / (z * z - dE * dE), 0.0)
        Y[w] = np.einsum("akxy,kxy,kxym->am", np.conj(v), g, rho)
    return Y


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def test_ordered_wings_equal_the_direct_lehmann_sum():
    """Wings equal a direct Lehmann sum over all ordered pairs (the even TRS weight misses it; Y(-z) = Z(z)^T), also for the four-component carrier."""
    # --- wings_trs_broken_match_direct_lehmann
    for mesh in _meshes():
        e, f, psi, D, v = _system(2, trs=False)
        Y, Z = _kernel_wings(mesh, e, f, psi, v)
        Y_ref, Z_ref = _lehmann_wings(e, f, psi, D)
        assert _rel(Y, Y_ref) < 1e-12, _rel(Y, Y_ref)
        assert _rel(Z, Z_ref) < 1e-12, _rel(Z, Z_ref)
        # The case is sensitive: the even TRS weight misses the odd-in-z wing here.
        assert _rel(_old_even_wings(e, f, psi, v), Y_ref) > 1e-2
        # Y(-z) = Z(z)^T (OMEGAS[3] = -OMEGAS[1], OMEGAS[4] = -OMEGAS[0]).
        for neg, pos in ((3, 1), (4, 0)):
            assert _rel(Y[neg], Z[pos].T) < 1e-12

    # --- four_component_carrier_wings_are_spin_traced
    for mesh in _meshes():
        e, f, psi2, D, v = _system(4, trs=False)
        rng = np.random.default_rng(5)
        psi4 = (rng.normal(size=(NK, 4, MU, NB))
                + 1j * rng.normal(size=(NK, 4, MU, NB))).astype(np.complex128)
        Y, Z = _kernel_wings(mesh, e, f, psi4, v)
        Y_ref, Z_ref = _lehmann_wings(e, f, psi4, D)
        assert _rel(Y, Y_ref) < 1e-12, _rel(Y, Y_ref)
        assert _rel(Z, Z_ref) < 1e-12, _rel(Z, Z_ref)
        # psi^dagger psi is invariant under one U(4) acting on every state.
        u, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
        Y_u, Z_u = _kernel_wings(mesh, e, f, np.einsum("st,ktmn->ksmn", u, psi4), v)
        assert _rel(Y_u, Y) < 1e-12 and _rel(Z_u, Z) < 1e-12
        # Zero small components: the two-component carrier's wings.
        lifted = np.concatenate([psi2, np.zeros_like(psi2)], axis=1)
        Y_l, Z_l = _kernel_wings(mesh, e, f, lifted, v)
        Y_2, Z_2 = _kernel_wings(mesh, e, f, psi2, v)
        assert _rel(Y_l, Y_2) < 1e-12 and _rel(Z_l, Z_2) < 1e-12


def _body(mesh, ordered, z, b, poles, counts):
    import distrib_la
    from gw.tangential_head import _gamma_body
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    n = b.shape[1]
    ev = _gamma_body(mesh, ("off", distrib_la.ROUTE_BATCH_RESHARD), ordered)
    out = ev(jnp.asarray(z, jnp.complex128), jax.device_put(jnp.asarray(b), face),
             jax.device_put(jnp.asarray(poles), rep), jax.device_put(jnp.asarray(counts), rep),
             jax.device_put(jnp.zeros((1, n, n), jnp.complex128), face))
    return np.asarray(out)[0]


# ==========================================================================
# Source: tests/test_tangential_interrupted_head_cpu.py
# ==========================================================================
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest


def test_interrupted_head_body_reuse_requires_explicit_restart_and_current_identity(tmp_path):
    from file_io.commit_state import assert_committed, set_commit_state

    source = Path(__file__).parents[2] / 'src/gw/tangential_screening.py'
    tree = ast.parse(source.read_text())
    functions = {n.name:n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    root = tmp_path / 'oneshot_tangential'
    root.mkdir()
    identity = dict(hamiltonian='current-H', recipe='same-recipe')
    recipe = dict(eta_ev=.25, z_ry=np.array([.1+.2j]), n=4)
    digest = 'current-bare-V'
    namespace = dict(root=root, run_dir=tmp_path, Path=Path, json=json, np=np,
                     assert_committed=assert_committed, _SWEPT=[True], photon=False,
                     identity=identity, sc_scratch=False, config=SimpleNamespace(restart=False),
                     recipe=recipe, coulomb=dict(sha256=digest),
                     log=SimpleNamespace(info=lambda *_: None))
    for name in ('_json', '_authenticate_committed_body', 'prepare_output'):
        exec(compile(ast.Module(body=[functions[name]], type_ignores=[]), str(source), 'exec'), namespace)
    header = dict(identity=identity, recipe=json.loads(namespace['_json'](recipe)), n_q_irr=1,
                  construction_receipts=[dict(receipt=dict(q_receipts=[dict(identity=identity,
                    constructor=dict(coulomb=dict(sha256=digest)))]))])
    model = root / 'model.h5'
    with h5py.File(model, 'w') as h5:
        set_commit_state(h5, 1)
        h5.create_dataset('final_commit', data=1)
        h5.create_dataset('header_json', data=json.dumps(header))
    bank = dict(identity=identity, completion=True, coulomb_identity=dict(sha256=digest))
    moments = dict(bank, bank_complete=True)
    (root/'bank_receipt.json').write_text(json.dumps(bank))
    (root/'moments_receipt.json').write_text(json.dumps(moments))
    before = model.read_bytes()
    prepare = namespace['prepare_output']
    with pytest.raises(ValueError, match='GATE tangential_output: complete model'):
        prepare()
    namespace['config'].restart = True
    assert prepare() == 'committed'
    for changed in (dict(recipe, eta_ev=.5), dict(recipe, z_ry=np.array([.11+.2j]))):
        namespace['recipe'] = changed
        with pytest.raises(ValueError, match='GATE tangential_committed_resume: current identity or resolved recipe'):
            prepare()
    namespace['recipe'] = recipe
    namespace['coulomb'] = dict(sha256='different-bare-V')
    with pytest.raises(ValueError, match='GATE tangential_committed_resume: producer receipts'):
        prepare()
    namespace['coulomb'] = dict(sha256=digest)
    moments['coulomb_identity'] = dict(sha256='other-body')
    (root/'moments_receipt.json').write_text(json.dumps(moments))
    with pytest.raises(ValueError, match='GATE tangential_committed_resume: producer receipts'):
        prepare()
    (root/'moments_receipt.json').unlink()
    with pytest.raises(ValueError, match='GATE tangential_committed_resume: producer provenance'):
        prepare()
    (root/'moments_receipt.json').write_text(json.dumps(dict(bank, bank_complete=True)))
    namespace['identity'] = dict(identity, hamiltonian='different-H')
    with pytest.raises(ValueError, match='GATE tangential_output: complete model'):
        prepare()
    namespace.update(identity=identity, sc_scratch=True, config=SimpleNamespace(restart=False))
    assert prepare() == 'committed'
    namespace.update(photon=True, config=SimpleNamespace(restart=True))
    with pytest.raises(ValueError, match='GATE tangential_output: complete model'):
        prepare()
    # The producer's adjacent JSON cannot replace authenticated header binding.
    header['construction_receipts'][0]['receipt']['q_receipts'][0]['constructor']['coulomb']['sha256'] = 'old-V'
    with pytest.raises(ValueError, match='GATE tangential_committed_resume: committed parent receipts'):
        namespace['_authenticate_committed_body'](header, root, identity, recipe, digest)
    assert model.read_bytes() == before


# ==========================================================================
# Source: tests/test_tangential_passivity_refusal.py
# ==========================================================================
import numpy as np


def test_passivity_refusal_prints_min_max_antihermitian_and_receipt():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from gw.tangential_gates import _passivity_response_checks, passivity_refusal
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates, table_hash

    def eigh(h, cut):
        del cut
        return jnp.linalg.eigvalsh(h), None

    n = 4
    rng = np.random.default_rng(3)
    u, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    over = u @ np.diag([0.1, 0.5, 0.9, 1.0 + 3e-6]) @ u.conj().T       # upper bound
    under = u @ np.diag([-2e-9, 0.2, 0.4, 0.6]) @ u.conj().T            # lower bound
    good = u @ np.diag([0.0, 0.2, 0.4, 0.6]) @ u.conj().T
    passive = _passivity_response_checks(jnp.asarray(np.stack([over, under, good])),
                                         eigh=eigh, gates=gates)
    assert np.asarray(passive["passivity"]).tolist() == [False, False, True]
    text = passivity_refusal(passive, 0, 53, gates=gates, eta_ev=0.1, ordered=False,
                             gate_hash=table_hash(gates))
    assert text.startswith("GATE tangential_passivity:") and "q=53" in text
    assert "lambda_max - 1 = 3.0" in text and "lambda_min =" in text
    assert "anti-Hermitian relative =" in text and table_hash(gates) in text
    assert all(part in text for part in ("got:", "want:", "receipt:", "why:"))
    low = passivity_refusal(passive, 1, 9, gates=gates, eta_ev=0.1, ordered=True,
                            gate_hash="h")
    assert "broken: lambda_min -2.0" in low and "ordered" in low


# ==========================================================================
# Source: tests/test_tangential_sc_map_identity_cpu.py
# ==========================================================================
import os
from pathlib import Path
import subprocess
import sys


def _controls(*, expect_collision=False):
    import runtime
    from runtime.source_closure import ensure_source_closure
    ensure_source_closure()
    import gc
    import hashlib
    import json
    from types import SimpleNamespace as NS
    from unittest.mock import patch
    import weakref
    import jax
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.tangential_recipe import bind_tangential_sc_identity
    from gw.tangential_screening import tangential_identity
    from gw import response_bank
    from file_io.tangential_store import _check_identity

    jax.config.update("jax_enable_x64", True)
    mask = (1 << 64)-1
    def mix(word):
        word = ((word ^ (word >> 30))*0xbf58476d1ce4e5b9) & mask
        word = ((word ^ (word >> 27))*0x94d049bb133111eb) & mask
        return word ^ (word >> 31)
    energy, occupations = np.array([[-1., 1.]]), np.array([[1., 0.]])
    # Both H have EXACTLY the same eigenvalues and occupations in the
    # same unchanged DFT basis. Their occupied/empty subspaces differ.
    hamiltonians = (np.diag(energy[0]), np.array([[0., 1.], [1., 0.]]))
    psi = (np.eye(2), np.array([[-1., 1.], [1., 1.]])/np.sqrt(2))
    transition = [p[1].conj()*p[0] for p in psi]
    response = [4*np.outer(f, f.conj())/(1j**2-4) for f in transition]
    response_difference = float(np.linalg.norm(response[0]-response[1]))
    assert response_difference > .3
    records, labels_by_n = [], {}
    for side, n in ((1, 2), (2, 2), (1, 3), (2, 3)):
        if n == 3:
            energy, occupations = np.array([[-1., 1., 3.]]), np.array([[1., 0., 0.]])
            hamiltonians = (np.diag(energy[0]),
                np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 3.]]))
        mesh = Mesh(np.array(jax.devices("cpu")[:side*side]).reshape(side, side), ("x", "y"))
        rep, face = NamedSharding(mesh, P()), NamedSharding(mesh, P(None, "x", "y"))
        wfns = NS(enk=jax.device_put(energy, rep), occ=jax.device_put(occupations, rep),
                  slices=NS(b0=0, b4_logical=n))
        meta = NS(b_id_4_chi_user=n, nspinor=2,
                  tangential_recipe=dict(recipe_hash="same-recipe", gate_hash="same-gates"))
        occ = NS(occ_hash=hashlib.sha256(occupations.tobytes()).hexdigest())
        cache_before = dict(response_bank._OPERATOR_DIGESTS)

        def bind(h):
            # The actual map's logical odd-width carry is replicated;
            # the digest itself must still compute through all-P tiles.
            matrix = jax.device_put(h[None].astype(complex), rep if n % side else face)
            ref = weakref.ref(matrix)
            state = NS(iteration=3, H_qp_dft=matrix)
            bind_tangential_sc_identity(meta, state, occupation_state=occ, print_fn=lambda *_a: None)
            # Only the unchanged original WFN fingerprint is a fixture.
            # All current-map labels, E/f hashes and store checks are real.
            with patch("common.parallel_transport.wfn_fingerprint", return_value="same-DFT-WFN"):
                identity = tangential_identity(wfns, meta, label="sc_0003", wfn=None,
                    binding=None, centroid_indices=np.array([[0, 0, 0], [1, 0, 0]]))
            return identity, ref

        a, wa = bind(hamiltonians[0])
        same, wsame = bind(hamiltonians[0].copy())
        b, wb = bind(hamiltonians[1])
        imaginary = np.diag(energy[0]).astype(complex)
        imaginary[0, 0] = imaginary[1, 1] = 0
        imaginary[0, 1], imaginary[1, 0] = 1j, -1j
        c, wc = bind(imaginary)
        d, wd = bind(imaginary.conj())
        assert a == same
        _check_identity(a, same)  # Re-evaluating the same physical input may reuse.
        assert a["energies"] == b["energies"] and a["occupations"] == b["occupations"]
        collision = a == b
        assert collision == expect_collision
        if collision:
            _check_identity(a, b)  # Reproduce the original unsafe acceptance.
        else:
            try:
                _check_identity(a, b)
            except ValueError as error:
                assert "stale input/SC identity" in str(error) and "hamiltonian" in str(error)
            else:
                raise AssertionError("a different SC Hamiltonian reused an older bank identity")
            assert c != d  # Paired imaginary sign flips cancelled in the old linear checksum.
        gc.collect()
        assert all(ref() is None for ref in (wa, wsame, wb, wc, wd))
        assert response_bank._OPERATOR_DIGESTS == cache_before
        labels = [a["hamiltonian"], b["hamiltonian"]]
        if not expect_collision:
            for label, h in zip(labels+[c["hamiltonian"], d["hamiltonian"]],
                                (*hamiltonians, imaginary, imaginary.conj())):
                source = h[None].astype(np.complex128)
                words = np.ascontiguousarray(source).view(np.uint64).reshape(-1)
                totals = [0, 0]
                for i, word in enumerate(words):
                    value = int(word) ^ mix((i+0x9e3779b97f4a7c15) & mask)
                    for j, salt in enumerate((0, 0xd1b54a32d192ed03)):
                        totals[j] = (totals[j]+mix((value+salt) & mask)) & mask
                witness = "".join(f"{word:016x}" for word in totals)
                reference = hashlib.sha256(f"operator-mix128-v1:{source.shape}:{witness}".encode()).hexdigest()
                assert label.endswith(":"+reference)
        assert labels_by_n.setdefault(n, labels) == labels
        records.append(dict(ranks=side*side, logical_bands=n, collision=collision,
                            same_input_identity_reused=True,
                            distinct_hamiltonian_refused=not collision,
                            paired_imaginary_sign_flip_distinguished=not expect_collision,
                            input_matrices_not_retained=True,
                            energy_hash=a["energies"], occupation_hash=a["occupations"],
                            hamiltonian_labels=labels))
    # Other ragged layouts may not silently gather a large operator just
    # to obtain its identity. The actual SC logical carry is replicated.
    ragged = jax.device_put(np.zeros((4, 3, 3), complex),
                           NamedSharding(mesh, P(("x", "y"), None, None)))
    if not expect_collision:
        try:
            response_bank.operator_digest(ragged, None, cache=False)
        except ValueError as error:
            assert "no gather is allowed" in str(error)
        else:
            raise AssertionError("an unpriced ragged gather was admitted")
    print(json.dumps(dict(records=records, independent_response_difference=response_difference,
                          scope="same iteration/rerun identity, not a cause of fresh-map Gram failure")))


def test_isospectral_rotation_cannot_reuse_sc_bank_on_p1_p4_cpu():
    root = Path(__file__).parents[2]
    pp = os.pathsep.join(
        p for p in (str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")) if p
    )
    env = dict(os.environ, PYTHONPATH=pp, JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_force_host_platform_device_count=4", OPENBLAS_NUM_THREADS="1")
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--controls"],
                            cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout+result.stderr
    assert '"distinct_hamiltonian_refused": true' in result.stdout


# ==========================================================================
# Phase-3 Tangential Staging, Sizing, Passivity & TRS-Even Decoupled Gates
# ==========================================================================

def test_cri3_p16_staged_eigh_no_double_charge_and_nq1_supercell_gate():
    from types import SimpleNamespace
    from unittest.mock import patch
    import distrib_la
    from lxkit import memory
    from gw import tangential_capacity as tc
    from gw import tangential_constructor as tcon
    from gw import tangential_execution as te
    from gw.gw_config import linalg_resolution
    from gw.tangential_recipe import CapacityLedger

    class _FakeCudaDevice:
        def __init__(self, idx):
            self.id = idx
            self.platform = "gpu"
            self.device_kind = "NVIDIA A100-SXM4-40GB"
            self.client = SimpleNamespace(platform="gpu", platform_version="cuda 12.4")

    class _FakeMesh16:
        axis_names = ("x", "y")
        shape = {"x": 4, "y": 4}
        size = 16
        devices = np.array([_FakeCudaDevice(i) for i in range(16)], dtype=object).reshape(4, 4)

    mesh16 = _FakeMesh16()
    budget, baseline, nq, n = int(31.47e9), int(5.0e9), 10, 4512
    meta_cri3 = SimpleNamespace(nk_tot=nq, nspinor=1, n_rmu=n, n_rmu_padded=n)
    fake_local = SimpleNamespace(backend="native", is_native=True, mesh=mesh16, op="eigh")

    def _cuda_eigh_bytes(plan_obj, stack, dtype, phase="first"):
        nb_s, m_s = int(stack[0]), int(stack[-1])
        share = -(-nb_s // 16)
        item = int(np.dtype(dtype).itemsize)
        return int(share * (4 * m_s * m_s * item + 64 * m_s * 16) + 16 * nb_s * m_s * m_s // 16)

    # _restored_ledger_room leaves saved_room <= 0 untouched (conservative on exhausted budget).
    ledger_ex = CapacityLedger(meta_cri3, mesh_xy=mesh16, device_budget_bytes=budget, baseline_bytes=baseline)
    ledger_ex.live_stages = ()
    ledger_ex.room_bytes = 0
    with tcon._restored_ledger_room(ledger_ex, 1 << 30):
        assert ledger_ex.room_bytes == 0
    assert ledger_ex.room_bytes == 0

    # CrI3 P=16 sizing: restore live_constructor into room_bytes -> ALL stages stay on route (c), 0 _mesh_eigh calls.
    ledger = CapacityLedger(meta_cri3, mesh_xy=mesh16, device_budget_bytes=budget, baseline_bytes=baseline)
    ledger.live_stages = ()
    held_states = 3 * 16 * nq * n * 512 // 16
    held_inf = 5 * 16 * nq * n * n // 16
    retained = 2 * 16 * nq * n * 4500 // 16
    live_ctor = held_states + held_inf + retained
    ledger.room_bytes = budget - baseline - live_ctor
    s_inf = ledger.reserve("inf", resident_bytes_per_rank=held_inf, workspace_bytes_per_rank=0, book=False)
    s_ret = ledger.reserve("ret", resident_bytes_per_rank=retained, workspace_bytes_per_rank=0, book=False)
    live_after_free = (s_inf["stage"], s_ret["stage"])
    res_local = linalg_resolution({"linalg": "local"})

    with (
        patch.object(tc, "_local_eigenplan", return_value=fake_local),
        patch.object(te, "_mesh_eigh", side_effect=AssertionError("cuSOLVERMp must not open on CrI3 P=16")),
        patch.object(distrib_la, "eigh_stack_bytes", side_effect=_cuda_eigh_bytes),
        patch.object(memory, "run", return_value={"budget": budget, "contexts": 0}),
        tcon._restored_ledger_room(ledger, live_ctor),
    ):
        fb_w, _ = te.staged_face_batch_width(
            meta_cri3, res_local, mesh=mesh16, ledger=ledger, upstream=(),
            side=18432, nq=nq, ordered=True, carrier=4608, infinity_width=5, held=retained)
        assert fb_w == nq
        # ordered_tail cap: max_width=1 forces face_batch == 1 even when nq=10 fits.
        fb_tail, _ = te.staged_face_batch_width(
            meta_cri3, res_local, mesh=mesh16, ledger=ledger, upstream=(),
            side=18432, nq=nq, ordered=True, carrier=4608, infinity_width=5, held=retained,
            max_width=1)
        assert fb_tail == 1
        for label, m_side, beside in [
            ("H_vv_18432", 9216, 16 * nq * 9216 * 9216 // 16),
            ("H_vv_22528", 11264, 16 * nq * 11264 * 11264 // 16),
            ("Schur", 4608, 2 * 16 * nq * 4608 * 4608 // 16),
            ("reduced", 9216, 2 * 16 * nq * 9216 * 9216 // 16),
        ]:
            chosen = te.staged_eigh(
                mesh16, (fb_w, m_side, m_side), beside,
                ledger=ledger, live=live_after_free, label=label, backend="auto")
            assert chosen is fake_local

    # nq=1, N_mu=12,000, P=16 (80GB) supercell: staged_eigh MUST choose 2D whole-mesh cusolvermp.
    budget80, base80, n_sc = 65 * (1 << 30), 5 * (1 << 30), 12000
    meta_sc = SimpleNamespace(nk_tot=1, nspinor=1, n_rmu=n_sc, n_rmu_padded=n_sc)
    ledger_sc = CapacityLedger(meta_sc, mesh_xy=mesh16, device_budget_bytes=budget80, baseline_bytes=base80)
    ledger_sc.live_stages = ()
    fake_mesh = SimpleNamespace(
        backend="cusolvermp", is_native=False, capacity_refusal=None,
        mesh=mesh16, op="eigh", budget_bytes=None, price_only=False,
        require_capacity=lambda _site: None,
    )

    def _sc_eigh_bytes(plan_obj, stack, dtype, phase="first"):
        if plan_obj is fake_local:
            return _cuda_eigh_bytes(plan_obj, stack, dtype, phase)
        return int(4 * 16 * int(stack[-1]) ** 2 // 16)

    with (
        patch.object(tc, "_local_eigenplan", return_value=fake_local),
        patch.object(te, "_mesh_eigh", return_value=fake_mesh),
        patch.object(distrib_la, "eigh_stack_bytes", side_effect=_sc_eigh_bytes),
        patch.object(memory, "run", return_value={"budget": budget80, "contexts": 2 * (1 << 30)}),
        patch.object(memory, "contexts", return_value=memory.Term(2 * (1 << 30))),
    ):
        chosen_sc = te.staged_eigh(
            mesh16, (1, n_sc, n_sc), 0,
            ledger=ledger_sc, live=(), label="supercell_nq1", backend="auto")
        assert chosen_sc is fake_mesh


def test_face4_to_batch_and_batched_passivity_parity_both_ordered_and_even():
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import distrib_la
    from gw import tangential_execution as te
    from gw import tangential_local as tl

    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("needs 4 host devices")
    mesh = Mesh(devs[:4].reshape(2, 2), ("x", "y"))
    rng = np.random.default_rng(771)
    n, s_cnt, m, real = 12, 3, 8, 3
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    face4_sh = NamedSharding(mesh, P(None, None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())

    for b in (1, 2, 3, 4):
        arr_np = rng.standard_normal((b, s_cnt, n, n)) + 1j * rng.standard_normal((b, s_cnt, n, n))
        got = np.asarray(jax.device_get(te.face4_to_batch(mesh)(jax.device_put(jnp.asarray(arr_np), face4_sh))))
        assert got.shape == (4, s_cnt, n, n)
        np.testing.assert_array_equal(got[:b], arr_np)
        if b < 4:
            assert float(np.max(np.abs(got[b:]))) == 0.0

    omegas = np.array([0.4, 1.2, 2.5], dtype=np.float64)
    nodes = 1j * omegas
    eigh_plan = distrib_la.plan("eigh", mesh, n=n, backend="off")
    f4b = te.face4_to_batch(mesh)

    for ordered in (False, True):
        fac_np = (rng.standard_normal((real, n, m)) + 1j * rng.standard_normal((real, n, m))) * 0.2
        inv_np = np.stack([
            (a := (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * 0.1).conj().T @ a + np.eye(n)
            for _ in range(real)
        ])
        qi_np = np.stack([np.linalg.qr(rng.standard_normal((n, 4)) + 1j * rng.standard_normal((n, 4)))[0]
                          for _ in range(real)])
        if ordered:
            mu_np = np.stack([np.concatenate([-np.linspace(0.3, 1.2, m // 2), np.linspace(0.4, 1.5, m // 2)]) + 0.05 * q
                              for q in range(real)])
            kept_np = np.ones((real, m), dtype=bool)
            scale_np = 1.0 / np.abs(mu_np)
            m1_np = np.einsum("qnr,qr,qmr->qnm", fac_np, scale_np ** 2, fac_np.conj())
            m3_np = np.einsum("qnr,qr,qmr->qnm", fac_np, scale_np ** 4, fac_np.conj())
            wc_np = np.zeros((real, s_cnt, n, n), dtype=np.complex128)
            dw_np = np.zeros((real, s_cnt, n, n), dtype=np.complex128)
            for q in range(real):
                for j, z_v in enumerate(nodes):
                    w_c = 1.0 / (z_v * mu_np[q] - 1.0)
                    dw_c = -mu_np[q] / ((z_v * mu_np[q] - 1.0) ** 2 * (2.0 * z_v))
                    wc_np[q, j] = (fac_np[q] * w_c[None, :]) @ fac_np[q].conj().T
                    dw_np[q, j] = (fac_np[q] * dw_c[None, :]) @ fac_np[q].conj().T
            src_f = (jax.device_put(jnp.asarray(fac_np), face_sh),
                     jax.device_put(jnp.asarray(mu_np), rep_sh),
                     jax.device_put(jnp.asarray(kept_np), rep_sh))
            model_f, signed_f = src_f, src_f
        else:
            pole_np = np.stack([np.linspace(0.5, 4.0, m) + 0.1 * q for q in range(real)])
            act_np = np.ones((real, m), dtype=bool)
            m1_np = np.einsum("qnr,qmr->qnm", fac_np, fac_np.conj())
            m3_np = np.einsum("qnr,qr,qmr->qnm", fac_np, pole_np, fac_np.conj())
            wc_np = np.zeros((real, s_cnt, n, n), dtype=np.complex128)
            dw_np = np.zeros((real, s_cnt, n, n), dtype=np.complex128)
            for q in range(real):
                for j, z_v in enumerate(nodes):
                    w_c = 1.0 / (z_v ** 2 - pole_np[q])
                    wc_np[q, j] = (fac_np[q] * w_c[None, :]) @ fac_np[q].conj().T
                    dw_np[q, j] = (fac_np[q] * (-(w_c ** 2))[None, :]) @ fac_np[q].conj().T
            model_f = (jax.device_put(jnp.asarray(fac_np), face_sh),
                       jax.device_put(jnp.asarray(pole_np), rep_sh),
                       jax.device_put(jnp.asarray(act_np), rep_sh))
            signed_f = ()
        inv_f = jax.device_put(jnp.asarray(inv_np), face_sh)
        held_f = (jax.device_put(jnp.asarray(wc_np), face4_sh), jax.device_put(jnp.asarray(dw_np), face4_sh))
        mom_f = (jax.device_put(jnp.asarray(m1_np), face_sh), jax.device_put(jnp.asarray(m3_np), face_sh))
        qi_f = jax.device_put(jnp.asarray(qi_np), face_sh)

        b_src = tuple(distrib_la.batch_layout(a, mesh) for a in (signed_f if ordered else model_f))
        b_signed = b_src if ordered else ()
        res_b = tl.check_round(
            b_src, b_signed, distrib_la.batch_layout(inv_f, mesh), tuple(f4b(h) for h in held_f),
            tuple(distrib_la.batch_layout(x, mesh) for x in mom_f), distrib_la.batch_layout(qi_f, mesh),
            real=real, nodes=list(nodes), eta_ry=0.05, mesh_xy=mesh, eigh_plan=eigh_plan,
            ordered=ordered, room=None, all_live=False)
        res_f = tl.check_round(
            model_f, signed_f, inv_f, held_f, mom_f, qi_f,
            real=real, nodes=list(nodes), eta_ry=0.05, mesh_xy=mesh, eigh_plan=eigh_plan,
            ordered=ordered, room=None, all_live=False)
        for a, b in zip(jax.tree.leaves(res_b), jax.tree.leaves(res_f)):
            aa, bb = np.asarray(a)[:real], np.asarray(b)[:real]
            if aa.dtype == bool:
                assert np.array_equal(aa, bb)
            else:
                rel = float(np.max(np.abs(aa - bb) / np.maximum(1.0, np.abs(bb))))
                assert rel < 1e-12


def test_trs_even_face_reduce_decoupled_matches_local_round():
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import distrib_la
    from gw import tangential_execution as te
    from gw import tangential_local as tl

    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("needs 4 host devices")
    mesh = Mesh(devs[:4].reshape(2, 2), ("x", "y"))
    rng = np.random.default_rng(314)
    nq, n, n_poles, r_col, r_inf = 3, 8, 6, 4, 4
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())

    # Exact synthetic TRS-even causal model W(s) = B (s - lam)^-1 B^H.
    lam_true = np.stack([np.linspace(0.4, 3.0, n_poles) + 0.1 * q for q in range(nq)])
    B_true = (rng.standard_normal((nq, n, n_poles)) + 1j * rng.standard_normal((nq, n, n_poles))) * 0.3
    nodes = [0.5j, 1.8j]
    states_f = []
    for z_val in nodes:
        s_val = z_val ** 2
        q_mat = np.stack([np.linalg.qr(rng.standard_normal((n, r_col)) + 1j * rng.standard_normal((n, r_col)))[0]
                          for _ in range(nq)])
        o_mat = np.zeros((nq, n, r_col), dtype=np.complex128)
        d_mat = np.zeros((nq, n, r_col), dtype=np.complex128)
        for iq in range(nq):
            w_s = (B_true[iq] * (1.0 / (s_val - lam_true[iq]))[None, :]) @ B_true[iq].conj().T
            dw_s = (B_true[iq] * (-1.0 / (s_val - lam_true[iq]) ** 2)[None, :]) @ B_true[iq].conj().T
            o_mat[iq] = w_s @ q_mat[iq]
            d_mat[iq] = dw_s @ q_mat[iq]
        states_f.append((s_val,
                         jax.device_put(jnp.asarray(q_mat), face_sh),
                         jax.device_put(jnp.asarray(o_mat), face_sh),
                         jax.device_put(jnp.asarray(d_mat), face_sh)))

    qi_np = np.stack([np.linalg.qr(rng.standard_normal((n, r_inf)) + 1j * rng.standard_normal((n, r_inf)))[0]
                      for _ in range(nq)])
    m1_np = np.einsum("qnr,qmr->qnm", B_true, B_true.conj())
    m3_np = np.einsum("qnr,qr,qmr->qnm", B_true, lam_true, B_true.conj())
    k0_np = np.einsum("qnm,qmr->qnr", m1_np, qi_np)
    k1_np = np.einsum("qnm,qmr->qnr", m3_np, qi_np)
    inf_f = tuple(jax.device_put(jnp.asarray(x), face_sh) for x in (qi_np, k0_np, k1_np))

    side = len(nodes) * r_col + r_inf
    tables_f = {
        "points": jax.device_put(jnp.asarray(np.broadcast_to(
            np.repeat([z ** 2 for z in nodes], r_col)[None, :], (nq, len(nodes) * r_col))), rep_sh),
        "order": jax.device_put(jnp.asarray(np.broadcast_to(
            np.arange(len(nodes) * r_col, dtype=np.int32)[None, :], (nq, len(nodes) * r_col))), rep_sh),
        "active": jax.device_put(jnp.ones((nq, side), dtype=bool), rep_sh),
    }

    eigh_g = distrib_la.plan("eigh", mesh, n=side, backend="off")
    eigh_r = distrib_la.plan("eigh", mesh, n=side, backend="off")
    m_dec, _, _, diag_dec = te.face_reduce_decoupled(
        list(states_f), inf_f, tables_f, mesh=mesh, eigh_plans=(eigh_g, eigh_r),
        width=2, ordered=False, odd_moments=False, keep_budget=None,
        retain_span=False, carrier=None, consume_states=True)

    # Compare against exact rank-local solve_parent_pencil referee.
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates_even
    q_cat = jnp.concatenate([s[1] for s in states_f], axis=-1)
    o_cat = jnp.concatenate([s[2] for s in states_f], axis=-1)
    d_cat = jnp.concatenate([s[3] for s in states_f], axis=-1)
    m_loc, _, diag_loc = tl.solve_parent_pencil(
        np.asarray(jax.device_get(tables_f["points"])),
        np.asarray(jax.device_get(q_cat)),
        np.asarray(jax.device_get(o_cat)),
        np.asarray(jax.device_get(d_cat)),
        tuple(np.asarray(jax.device_get(x)) for x in inf_f),
        np.asarray(jax.device_get(tables_f["active"])),
        eigh=eigh_g.native_fn, matmul=tl._mm, gates=gates_even,
        ordered=False, odd_moments=False, keep_budget=None,
    )

    # Evaluate reconstructed W(s_test) on a held point to check gauge-invariant parity < 1e-12.
    s_test = (1.1j) ** 2
    b_d, p_d, a_d = (np.asarray(jax.device_get(x))[:nq] for x in m_dec)
    b_l, p_l, a_l = (np.asarray(x)[:nq] for x in m_loc)
    for iq in range(nq):
        wd = (b_d[iq] * np.where(a_d[iq], 1.0 / (s_test - p_d[iq]), 0.0)[None, :]) @ b_d[iq].conj().T
        wl = (b_l[iq] * np.where(a_l[iq], 1.0 / (s_test - p_l[iq]), 0.0)[None, :]) @ b_l[iq].conj().T
        assert float(np.linalg.norm(wd - wl) / np.linalg.norm(wl)) < 1e-12
    for key in ("M1", "M3"):
        dd = np.asarray(jax.device_get(diag_dec[2][key]))[:nq]
        dl = np.asarray(diag_loc[2][key])[:nq]
        assert float(np.max(np.abs(dd - dl))) < 1e-12


def test_staged_assemble_and_parent_rows_compile_count():
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw import tangential_execution as te

    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("needs 4 host devices")
    mesh = Mesh(devs[:4].reshape(2, 2), ("x", "y"))
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rep_sh = NamedSharding(mesh, P())
    rng = np.random.default_rng(99)
    nq, n = 10, 8
    full_tree = {
        "a": jax.device_put(jnp.asarray(rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n))), face_sh),
        "b": jax.device_put(jnp.asarray(rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n))), face_sh),
        "c": jax.device_put(jnp.asarray(rng.standard_normal((nq, n))), rep_sh),
        "d": jax.device_put(jnp.arange(nq, dtype=jnp.int32), rep_sh),
    }
    te._init_stack_tree.cache_clear()
    te._write_stack_tree.cache_clear()
    te._rows_tree_program.cache_clear()

    out_full = te._run_stages(mesh, nq, nq, lambda t: t, full_tree)
    assert te._init_stack_tree.cache_info().misses == 0
    assert te._write_stack_tree.cache_info().misses == 0
    assert te._rows_tree_program.cache_info().misses == 0
    for k in full_tree:
        np.testing.assert_array_equal(np.asarray(jax.device_get(out_full[k])), np.asarray(jax.device_get(full_tree[k])))

    out_w3 = te._run_stages(mesh, nq, 3, lambda t: t, full_tree)
    assert te._init_stack_tree.cache_info().misses <= 1
    assert te._write_stack_tree.cache_info().misses <= 1
    assert te._rows_tree_program.cache_info().misses <= 1
    for k in full_tree:
        np.testing.assert_array_equal(np.asarray(jax.device_get(out_w3[k])), np.asarray(jax.device_get(full_tree[k])))


def test_trim_normalized_gram_keep_and_budget_multiplet_closure():
    """TRIM normalized_gram_keep and _within_budget must never split a conjugate/degenerate
    multiplet straddling the 1e-8 cliff or split by ~1e-12 at the budget boundary."""
    import jax.numpy as jnp
    from gw import tangential_reduction as tr
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates_even

    # 1. Ascending eigh spectrum with a conjugate/degenerate pair straddling 1e-8 * gamma_max.
    gamma = jnp.array([[1.0e-12, 0.9999999e-8, 1.0000001e-8, 0.5, 1.0]])
    keep = np.asarray(tr._close_gram_keep(gamma, 1.0e-8 * gamma[:, -1:], gamma[:, -1:]))
    # Both members of the conjugate pair (indices 1 and 2) MUST be closed together (never split!).
    assert keep[0].tolist() == [False, False, False, True, True]
    # Tight threshold gram_keep=1e-12 (e.g. scalar_head_ritz) must NOT swallow modes in (1e-12, 1e-11].
    gamma_tight = jnp.array([[1.0e-15, 2.0e-12, 5.0e-12, 2.0e-11, 1.0]])
    keep_tight = np.asarray(tr._close_gram_keep(gamma_tight, 1.0e-12 * gamma_tight[:, -1:], gamma_tight[:, -1:]))
    assert keep_tight[0].tolist() == [False, True, True, True, True]

    # 2. _within_budget must also close a pair split by ~1e-12 across the budget cut.
    gamma_b = jnp.array([[1.0e-6, 1.0e-3 * (1.0 - 5.0e-12), 1.0e-3, 1.0]])
    # Budget 2 cuts between index 1 and index 2 (pair split by 5e-12): both must leave
    # together (keeping only index 3) rather than keeping half of a degenerate pair!
    kept_b = np.asarray(tr._within_budget(gamma_b, budget=2))
    assert kept_b[0].tolist() == [False, False, False, True]

    # 2b. Weyl perturbation floor: when minimax quadrature noise makes gamma_min = -4.27e-9,
    # a 3-fold cubic triplet at ~6.1e-5 split by 1.085e-6 (> 1e-6 relative, < |gamma_min|)
    # must close downward rather than keeping 1/3 of the triplet, while the 1.2% physical
    # gap to the next multiplet is never bridged (exact PSD matrices stay unchanged).
    gamma_weyl = jnp.array([[
        -4.27e-9, 6.10954115e-5, 6.10954363e-5, 6.10955026e-5, 6.18149840e-5, 1.0
    ]])
    kept_w = np.asarray(tr._within_budget(gamma_weyl, budget=3))
    assert kept_w[0].tolist() == [False, False, False, False, True, True]
    # Exact PSD (gamma_min >= 0): 1.085e-6 relative gap stays distinct (no false tying).
    gamma_psd = gamma_weyl.at[0, 0].set(0.0)
    kept_p = np.asarray(tr._within_budget(gamma_psd, budget=3))
    assert kept_p[0].tolist() == [False, False, False, True, True, True]

    # 2c. Full Weyl 2*||E||_2 split (nosym bcc Na Star 2): a 2-fold degenerate multiplet
    # at 7.929e-4 split by 1.5 * |gamma_min| (> 1e-6 relative AND > 1 * |gamma_min|)
    # must still close downward identically to IBZ Reynolds-projected parents, without
    # bridging the next real spectral gap at 8.596e-4.
    gamma_star2 = jnp.array([[
        -7.0e-10, 7.929e-4 - 1.05e-9, 7.929e-4, 8.596e-4, 1.0
    ]])
    kept_s2 = np.asarray(tr._within_budget(gamma_star2, budget=3))
    assert kept_s2[0].tolist() == [False, False, False, True, True]
    # _close_gram_keep also respects the Weyl floor across the 1e-8 cliff when gamma_min < 0.
    gamma_cliff_weyl = jnp.array([[
        -2.0e-11, 0.99999e-8, 1.00001e-8, 0.5, 1.0
    ]])
    keep_cw = np.asarray(tr._close_gram_keep(
        gamma_cliff_weyl, 1.0e-8 * gamma_cliff_weyl[:, -1:], gamma_cliff_weyl[:, -1:]))
    assert keep_cw[0].tolist() == [False, False, False, True, True]

    # 3. Full even_keep_stage closes a conjugate doublet straddling the 1e-8 cliff cleanly.
    rng = np.random.default_rng(1208)
    n = 6
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    eigs = np.array([1.0e-14, 1.0e-13, 0.9999998e-8, 1.0000002e-8, 0.25, 1.0])
    H = (Q * eigs[None, :]) @ Q.T
    g_eq = jnp.asarray(H[None, :, :], dtype=jnp.complex128)
    stage_ev = dict(
        g_eq=g_eq, h_eq=g_eq, output_eq=jnp.asarray(np.eye(n)[None, :, :], dtype=jnp.complex128),
        scale=jnp.ones((1, n), dtype=jnp.float64),
        diagonal_ok=jnp.ones((1,), dtype=bool),
        rounding_bound=jnp.zeros((1,), dtype=jnp.float64),
    )
    g_vals, g_vecs = jnp.linalg.eigh(g_eq)
    matmul = lambda a, b, **kw: jnp.matmul(
        a.conj().swapaxes(-1, -2) if kw.get("transa") == "C" else a,
        b.conj().swapaxes(-1, -2) if kw.get("transb") == "C" else b,
    )
    res_ev = tr.even_keep_stage(
        stage_ev, g_vals, g_vecs, matmul=matmul, gates=gates_even, keep_budget=None)
    # Without multiplet closure, 1.0000002e-8 survived alone (count=3, splitting the doublet);
    # with closure, both members drop together (count=2, preserving TRIM reciprocity).
    assert int(np.asarray(res_ev["count"])[0]) == 2


def test_paired_stage_preserves_low_energy_metal_mode_and_accounts_dropped_schur_weight():
    """paired_stage must preserve 15-50 meV low-energy modes at high omega_max (e.g. 100 Ry),
    include dropped physical Schur weight in infinite_weight_fraction, and count zero dropped
    weight for redundant w in span(v)."""
    import jax.numpy as jnp
    from common.units import RYD_TO_EV
    from gw import tangential_reduction as tr
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates

    matmul = lambda a, b, **kw: jnp.matmul(
        a.conj().swapaxes(-1, -2) if kw.get("transa") == "C" else a,
        b.conj().swapaxes(-1, -2) if kw.get("transb") == "C" else b,
    )

    def _run_paired(b_r_np, schur_diag, o_rw_np, o_rv_np):
        m = len(schur_diag)
        eye = np.eye(m, dtype=np.complex128)
        a_r_np = np.diag(schur_diag) + b_r_np @ b_r_np.conj().T
        h_r_np = np.block([[a_r_np, b_r_np], [b_r_np.conj().T, eye]])
        g_r_np = np.eye(2 * m, dtype=np.complex128)
        o_r_np = np.concatenate([o_rw_np, o_rv_np], axis=-1)
        stage = dict(
            kept=jnp.ones((1, m), dtype=bool),
            b_r=jnp.asarray(b_r_np[None, :, :]),
            h_r=jnp.asarray(h_r_np[None, :, :]),
            g_r=jnp.asarray(g_r_np[None, :, :]),
            o_r=jnp.asarray(o_r_np[None, :, :]),
            width=m,
            keep=jnp.ones((1, m), dtype=bool),
            gamma=jnp.ones((1, m), dtype=jnp.float64),
            largest=jnp.ones((1,), dtype=jnp.float64),
            ratio=jnp.ones((1,), dtype=jnp.float64),
            floor=jnp.zeros((1,), dtype=jnp.float64),
            count=jnp.array([m], dtype=jnp.int32),
            metric_ok=jnp.ones((1,), dtype=bool),
            metric_relative=jnp.zeros((1,), dtype=jnp.float64),
            metric_diagnostics={},
            scale=jnp.ones((1, m), dtype=jnp.float64),
            inverse=jnp.asarray(eye[None, :, :]),
            diagonal_ok=jnp.ones((1,), dtype=bool),
            paired=jnp.ones((1,), dtype=bool),
            side=2 * m,
            half=m,
        )
        gamma_r = jnp.asarray(np.asarray(schur_diag, dtype=np.float64)[None, :])
        u_r = jnp.asarray(eye[None, :, :])
        return tr.paired_stage(stage, gamma_r, u_r, matmul=matmul, gates=gates)

    # 1. Metal spectrum: high mode at 100 Ry (omega^2 = 1e4) + low mode at 30 meV
    #    (omega^2 ~ 4.86e-6 Ry^2 > 1e-6 Ry^2) + sub-floor 5 meV mode (omega^2 ~ 1.35e-7 Ry^2).
    #    Old rule keep_cut * top_r = 1e-8 * 1e4 = 1e-4 Ry^2 silently deleted the 30 meV mode!
    w_low_ry = 0.030 / RYD_TO_EV
    w_sub_ry = 0.005 / RYD_TO_EV
    w_high_ry = 100.0
    m = 3
    res = _run_paired(
        b_r_np=np.zeros((m, m), dtype=np.complex128),
        schur_diag=[w_sub_ry**2, w_low_ry**2, w_high_ry**2],
        o_rw_np=np.diag([0.5, 1.0, 1.0]).astype(np.complex128),
        o_rv_np=np.eye(m, dtype=np.complex128),
    )
    # Kept rank in paired space: 2 Schur modes (30 meV + 100 Ry) + 3 v modes = 5 total!
    assert int(np.sum(np.asarray(res["keep_r"])[0, :m])) == 2
    assert np.asarray(res["keep_r"])[0, :m].tolist() == [False, True, True]
    # Dropped Schur weight fraction for 5 meV mode is 0.5^2 / (0.5^2 + 1^2 + 1^2) = 0.25 / 2.25.
    np.testing.assert_allclose(
        float(np.asarray(res["schur_dropped_weight_fraction"])[0]), 0.25 / 2.25, rtol=1e-12, atol=1e-14)

    # 2. Redundant w in span(v): O_rw = O_rv @ B^H and Schur S = 0 -> dropped Schur weight is 0.0.
    eye = np.eye(m, dtype=np.complex128)
    res_red = _run_paired(
        b_r_np=eye, schur_diag=[0.0, 0.0, 0.0], o_rw_np=eye, o_rv_np=eye,
    )
    assert not np.asarray(res_red["keep_r"])[0, :m].any()
    assert float(np.asarray(res_red["schur_dropped_weight_fraction"])[0]) == 0.0


def test_ordered_tail_allows_multi_parent_batch_width():
    """tangential_constructor must allow face batch width > 1 when ordered_tail=True."""
    import inspect
    from gw import tangential_constructor as tc

    src = inspect.getsource(tc.construct_tangential_poles)
    assert "max_width=1 if ordered_tail" not in src


# ==========================================================================
# Subprocess / CLI entry points
# ==========================================================================

# From tests/test_tangential_sc_map_identity_cpu.py
if __name__ == "__main__" and "--controls" in sys.argv:
    _controls(expect_collision="--expect-collision" in sys.argv)
