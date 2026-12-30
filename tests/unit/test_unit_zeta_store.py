"""Consolidated LORRAX test suite: ``tests/unit/test_unit_zeta_store.py``.

Covers: test_zeta_face_gram_cpu, test_zeta_finalize_capacity_cpu, test_zeta_metadata_agreement_cpu, test_zeta_padded_owned_read_cpu, test_zeta_store_placement, test_zeta_v_owned_outputs_cpu, test_zeta_v_persistence_cpu.
"""

# ==========================================================================
# Source: tests/test_zeta_face_gram_cpu.py
# ==========================================================================
import re

import numpy as np
import pytest


@pytest.mark.parametrize('side', [2, 3])
def test_face_cross_grams_and_single_shells_use_owned_matrix_products(monkeypatch, side):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from isdf import zeta_mubatch as zm
    import distrib_la
    jax.config.update('jax_enable_x64', True)
    if len(jax.devices('cpu')) < side*side:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.array(jax.devices('cpu')[:side*side]).reshape(side, side), ('x','y'))
    q, logical, mu, tile = side*side+1, 13, -(-13//(side*side))*side*side, 4*side
    rng = np.random.default_rng(990731+side)
    raw = rng.normal(size=(3,q,mu,2*tile))+1j*rng.normal(size=(3,q,mu,2*tile))
    raw[:,:,logical:]=0
    ngk = 2*tile-1-np.arange(q)%3
    valid = np.arange(2*tile)[None,:] < ngk[:,None]
    expected_z = np.where(valid[None,:,None,:],raw,0)
    raw = np.where(valid[None,:,None,:],raw,np.nan+1j*np.nan)
    weights = rng.normal(size=(6,q,2*tile))+1j*rng.normal(size=(6,q,2*tile))
    weights = np.where(valid[None,:,:],weights,np.nan+1j*np.nan)
    expected_w = np.where(valid[None,:,:],weights,0)
    slots = np.stack([np.zeros(q,np.int32),ngk-1],axis=1)
    pairs = ((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))
    face = NamedSharding(mesh,P(None,'x','y'))
    mush = NamedSharding(mesh,P(None,('x','y'),None))
    put = lambda a, sh:jax.device_put(a,sh)
    count=[];original=distrib_la.matmul
    def product(*args,**kwargs):
        count.append((kwargs['transb'],kwargs['batched_route'],kwargs.get('budget_bytes')))
        return original(*args,**kwargs)
    monkeypatch.setattr(distrib_la,'matmul',product)
    step=zm._face_pair_kernel(mesh,tile,pairs,3)
    V=tuple(put(np.zeros((q,mu,mu),complex),face) for _ in pairs)
    S=tuple(put(np.zeros((q,mu,2),complex),mush) for _ in range(3))
    w,ng,sl=jnp.asarray(weights),jnp.asarray(ngk,jnp.int32),jnp.asarray(slots,jnp.int32)
    for t in range(2):
        z=tuple(put(row[:,:,(t*tile):((t+1)*tile)],face) for row in raw)
        if t==0:
            executable=step.lower(z,w,ng,sl,jnp.int32(t),V,S).compile()
            hlo=executable.as_text()
            # The former implicit einsum made this one-axis partial V on CPU0.12.
            assert not re.search(r'c128\['+f'{q},{mu//side},{mu}'+r'\]',hlo)
        V,S=executable(z,w,ng,sl,jnp.int32(t),V,S)
    jax.block_until_ready((V,S))
    assert count and all(x==('T','auto',None) for x in count)
    for i,(a,b) in enumerate(pairs):
        expected=np.einsum('qmg,qg,qng->qmn',expected_z[a].conj(),expected_w[i],expected_z[b])
        np.testing.assert_allclose(np.asarray(V[i]),expected,rtol=2e-12,atol=3e-13)
    for i in range(3):
        expected=np.take_along_axis(expected_z[i],slots[:,None,:],axis=2)
        np.testing.assert_allclose(np.asarray(S[i]),expected,rtol=2e-12,atol=3e-14)
    # Exercise the distinct public single-FACE accumulator with the same literal equation.
    _,_,acc=zm._face_kernels(mesh,q,tile,True)
    v=put(np.zeros((q,mu,mu),complex),face)
    shell=put(np.zeros((q,mu,2),complex),mush)
    for t in range(2):
        v,shell,_=acc(put(raw[0,:,:,t*tile:(t+1)*tile],face),w[0],ng,sl,jnp.int32(t),v,shell)
    jax.block_until_ready((v,shell))
    np.testing.assert_allclose(np.asarray(v),np.einsum('qmg,qg,qng->qmn',
        expected_z[0].conj(),expected_w[0],expected_z[0]),rtol=2e-12,atol=3e-13)
    np.testing.assert_allclose(np.asarray(shell),np.take_along_axis(
        expected_z[0],slots[:,None,:],axis=2),rtol=2e-12,atol=3e-14)


# ==========================================================================
# Source: tests/test_zeta_finalize_capacity_cpu.py
# ==========================================================================
import numpy as np
import pytest


@pytest.mark.parametrize('side,face,channels,wide', [(2, False, 1, False), (2, True, 3, False),
    (3, False, 3, False), (3, True, 1, False), (2, None, 3, False), (3, None, 3, True)])
def test_real_finalize_admits_before_carries_and_reads(monkeypatch, side, face, channels, wide):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from isdf import zeta_mubatch as owner
    from common import gpu_utils
    from lxkit import memory
    from runtime.padding import padded_axis
    jax.config.update('jax_enable_x64', True)
    if len(jax.devices('cpu')) < side * side:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.array(jax.devices('cpu')[:side * side]).reshape(side, side), ('x', 'y'))
    world, mu, tile = side * side, side * side * 2, 6
    q = world + 1 if wide else 1
    qpad = -(-q // world) * world
    # Two batches with holes force a wider read carrier than the returned tile.
    slots = 2 * mu
    pfs = 2 * np.arange(mu, dtype=np.int32)
    rng = np.random.default_rng(481 + side + channels)
    raw = rng.normal(size=(channels, q, mu, 12)) + 1j * rng.normal(size=(channels, q, mu, 12))
    raw[..., 11:] = 0
    stores, zetas = [], []
    for i in range(channels):
        st = owner.ZStore(mesh=mesh, q_axis=padded_axis(q, world, name='q'),
            mu_pad=mu, g_axis=padded_axis(11, tile, name='G'), b=mu,
            n_batch=2, packed_from_slot=pfs, placement='host')
        source = np.zeros((q, slots, 12), complex)
        source[:, pfs] = raw[i]
        for beta in range(2):
            st.write_batch(beta, jax.device_put(source[:, beta*mu:(beta+1)*mu],
                NamedSharding(mesh, P(None, ('x', 'y'), None))))
        diagonal = 2 + i
        use_face = face or (face is None and i % 2 == 1)
        if use_face:
            factor = jax.device_put(np.broadcast_to(np.eye(mu, dtype=complex) / diagonal, (q, mu, mu)).copy(),
                                   NamedSharding(mesh, P(None, 'x', 'y')))
            piv = None
        else:
            factor = jax.device_put(np.broadcast_to(np.eye(mu, dtype=complex) * diagonal, (qpad, mu, mu)).copy(),
                                   NamedSharding(mesh, P(('x', 'y'), None, None)))
            piv = jax.device_put(np.tile(np.arange(mu, dtype=np.int32), (qpad, 1)),
                                NamedSharding(mesh, P(('x', 'y'), None)))
        zetas.append(owner.ZetaG(st, mesh=mesh, L_q=factor, lu_piv=piv,
            solver_kind='inverse' if use_face else 'lu', batched_route='auto',
            n_rmu_solve=mu, n_rmu=mu, mu_basis=None, ngk_per_q=np.full(q, 11),
            gvec_components=np.zeros((q, 3, 11), np.int32), path='unused'))
        stores.append(st)
    prior = jax.device_put(np.ones((world * 32, world * 32)),
                           NamedSharding(mesh, P('x', 'y')))
    prior.block_until_ready()
    memory.set_budget(1 << 30)
    monkeypatch.setattr(gpu_utils, 'shared_device_room', lambda _stage: 1 << 30)
    pairs = ((0, 0),) if channels == 1 else ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    weights = np.ones((len(pairs), q, 11), complex)
    keep = np.tile(np.array([[0, 10]], np.int32), (q, 1))
    events, quotes = [], []
    real_admit, real_zero = memory.admit, owner._zero_program

    def admit(stage, price, room, **kwargs):
        if stage.startswith('zeta '):
            assert events == []
            assert room == memory.room(bucketed=False)
            quotes.append(price.bytes())
            events.append('admit')
        return real_admit(stage, price, room, **kwargs)

    class Zero:
        def __init__(self, program):
            self.program = program
        def __getattr__(self, name):
            return getattr(self.program, name)
        def __call__(self):
            assert events == ['admit'], 'V/S allocated before admission'
            events.append('carries')
            return self.program()

    monkeypatch.setattr(memory, 'admit', admit)
    monkeypatch.setattr(owner, '_zero_program', lambda shapes: Zero(real_zero(shapes)))
    for st in stores:
        read = st.read_tile
        def observed(t, read=read):
            assert events[:2] == ['admit', 'carries'], 'read before complete pass admission'
            events.append('read')
            return read(t)
        st.read_tile = observed

    def run():
        if channels == 1:
            return [zetas[0].contract_v(weights[0], keep=keep)]
        return owner.contract_v_group(zetas, pairs, weights, keep=keep)

    cached = None
    for _ in range(2):
        events.clear()
        values = run()
        jax.block_until_ready((values, [z.shell for z in zetas]))
        for value, (a, b) in zip(values, pairs):
            left, right = raw[a, ..., :11] / (2+a), raw[b, ..., :11] / (2+b)
            expected = np.einsum('qmg,qng->qmn', left.conj(), right)
            np.testing.assert_allclose(np.asarray(value), expected, rtol=2e-12, atol=3e-13)
        for i, z in enumerate(zetas):
            np.testing.assert_allclose(np.asarray(z.shell), raw[i, :, :, [0, 10]].transpose(1, 2, 0)/(2+i),
                                       rtol=2e-12, atol=3e-13)
        current = {k: id(v) for k, v in owner._kernel_cache.items()
                   if k[0] in ('compiled_phase', 'zero_program')}
        if cached is not None:
            assert current == cached  # executable reuse, while admission still repeats
        cached = current
    assert len(quotes) == 2  # cache reuse cannot reuse the prior room/admission
    _, _, final_tile, read_peak = owner._read_programs(stores[0])
    assert read_peak > owner._local_bytes(final_tile)
    assert quotes[-1] >= read_peak
    np.testing.assert_array_equal(np.asarray(prior), 1)
    # Exhausted room preserves the shared warning-and-run contract.
    events.clear()
    memory.set_budget(1)
    with pytest.warns(RuntimeWarning, match='priced over the limit'):
        values = run()
    jax.block_until_ready(values)
    assert len(quotes) == 3 and all(np.isfinite(np.asarray(a)).all() for a in values)


def test_store_read_prices_allocated_slots_before_crop():
    import jax
    from jax.sharding import Mesh
    from isdf import zeta_mubatch as owner
    from runtime.padding import padded_axis
    if len(jax.devices('cpu')) < 4:
        pytest.skip('requires four virtual CPU devices')
    mesh = Mesh(np.array(jax.devices('cpu')[:4]).reshape(2, 2), ('x', 'y'))
    st = owner.ZStore(mesh=mesh, q_axis=padded_axis(1, 4, name='q'), mu_pad=4,
        g_axis=padded_axis(8, 8, name='G'), b=16, n_batch=2,
        packed_from_slot=np.array([0, 10, 20, 30], np.int32), placement='host')
    move, pack, result, peak = owner._read_programs(st)
    # Actual MA belongs to the same two executables read_tile dispatches.
    assert move.memory_analysis().output_size_in_bytes == 32 * 8 * 16
    assert pack.memory_analysis().output_size_in_bytes == 4 * 8 * 16
    assert peak >= 32 * 8 * 16 > 2 * owner._local_bytes(result)


def test_priced_terminal_programs_preserve_nonidentity_centroid_io_order():
    """Canonical files and V/shell outputs agree across packed, unequal carriers."""
    from types import SimpleNamespace
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import build_square_grouped_shard_layout
    from isdf import zeta_mubatch as owner
    from runtime.padding import padded_mu_extent
    jax.config.update('jax_enable_x64', True)
    if len(jax.devices('cpu')) < 4:
        pytest.skip('requires four virtual CPU devices')
    mesh = Mesh(np.array(jax.devices('cpu')[:4]).reshape(2, 2), ('x', 'y'))
    logical, q, qpad, ng = 7, 3, 4, 8
    layout = build_square_grouped_shard_layout(np.array([0]*5 + [1]*2), (2, 2))
    basis = PackedCentroidBasis(mesh, layout, np.zeros((logical, 3), np.int32),
                                int(padded_mu_extent(logical, mesh)), (1, 1, 1))
    assert not basis.is_identity and basis.n_packed != basis.n_canonical
    rng = np.random.default_rng(20261027)
    matrix = np.zeros((q, basis.n_canonical, basis.n_canonical), complex)
    rows = np.zeros((q, basis.n_canonical, ng), complex)
    matrix[:, :logical, :logical] = rng.normal(size=(q, logical, logical)) + 1j*rng.normal(size=(q, logical, logical))
    matrix = (matrix + matrix.swapaxes(-1, -2).conj()) / 2
    rows[:, :logical] = rng.normal(size=(q, logical, ng)) + 1j*rng.normal(size=(q, logical, ng))
    packed_matrix = basis.pack_host(basis.pack_host(matrix, axis=1), axis=2)
    packed_rows = basis.pack_host(rows, axis=1)
    zeta = SimpleNamespace(mesh=mesh, store=SimpleNamespace(Q=q), mu_basis=basis,
                           solver_kind='lu', n_rmu_solve=basis.n_packed)
    qspec, rspec, vspec = P(('x', 'y'), None, None), P(None, ('x', 'y'), None), P(None, 'x', 'y')
    def operand(host, spec, q_owned):
        if q_owned:
            host = np.pad(host, ((0, qpad-q), (0, 0), (0, 0)))
        return jax.device_put(host, NamedSharding(mesh, spec))
    for q_owned in (True, False):
        for shell, packed, expected, spec in ((False, packed_matrix, matrix, vspec),
                                              (True, packed_rows, rows, rspec)):
            arg = operand(packed, qspec if q_owned else spec, q_owned)
            program, _ = owner._tail_program(zeta, arg, shell=shell, q_owned=q_owned)
            np.testing.assert_array_equal(np.asarray(program(arg)), expected)
        arg = operand(packed_rows, qspec if q_owned else rspec, q_owned)
        program, _ = owner._write_program(zeta, arg, q_owned=q_owned)
        np.testing.assert_array_equal(np.asarray(program(arg)), rows)
    factor = operand(np.broadcast_to(np.eye(basis.n_packed, dtype=complex),
                      (q, basis.n_packed, basis.n_packed)), qspec, True)
    pivots = jax.device_put(np.tile(np.arange(basis.n_packed, dtype=np.int32), (qpad, 1)),
                           NamedSharding(mesh, P(('x', 'y'), None)))
    factor = factor, pivots
    dense = operand(packed_matrix, qspec, True)
    result = operand(matrix, vspec, False)
    debug = owner._debug_program(zeta, factor, dense, result)
    assert float(debug(factor, dense, result)) < 1e-14


# ==========================================================================
# Source: tests/test_zeta_metadata_agreement_cpu.py
# ==========================================================================
from types import SimpleNamespace

import h5py
import numpy as np
import pytest


@pytest.mark.parametrize('failure', [None, 'copy', 'header', 'complete'])
def test_fit_metadata_uses_the_shared_transaction_owner(monkeypatch, tmp_path, failure):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from common import collectives
    from file_io import isdf_header, mf_header, slab_io
    from gw import isdf_fitting as fit
    from common import coulomb_sphere
    import distrib_la
    from vcoul import CoulombGeometry

    jax.config.update('jax_enable_x64', True)
    mesh = Mesh(np.array(jax.devices('cpu')[:1]).reshape(1, 1), ('x', 'y'))
    target = tmp_path/'zeta.h5'
    events, agreements = [], []
    original_header = isdf_header.write_isdf_header
    original_complete = isdf_header.mark_zeta_done
    original_agree = collectives.agree_io_error

    class Transport:
        def __init__(self, path, *, mode, mesh, expected_bytes=None):
            assert mode == 'w'
            with h5py.File(path, 'w'):
                pass
        def __enter__(self):
            return self
        def __exit__(self, *_a):
            events.append('transport_closed')

    def copy(_source, path, *, dst_mode):
        assert events[-1] == 'transport_closed' and dst_mode == 'a'
        events.append('copy')
        if failure == 'copy':
            raise OSError('injected source header copy failure')
        with h5py.File(path, 'a') as f:
            f.create_group('mf_header')

    def header(*a, **k):
        events.append('header')
        if failure == 'header':
            raise OSError('injected ISDF header failure')
        return original_header(*a, **k)

    def complete(*a, **k):
        events.append('complete')
        if failure == 'complete':
            raise OSError('injected completion failure')
        return original_complete(*a, **k)

    def agree(error, *, path, stage):
        agreements.append((stage, error))
        return original_agree(error, path=path, stage=stage)

    def batches(**_k):
        events.append('batch')
        return {1: SimpleNamespace(pending_file=None)}, 1, 1

    monkeypatch.setattr(slab_io, 'SlabIO', Transport)
    monkeypatch.setattr(mf_header, 'copy_mf_header', copy)
    monkeypatch.setattr(isdf_header, 'write_isdf_header', header)
    monkeypatch.setattr(isdf_header, 'mark_zeta_done', complete)
    monkeypatch.setattr(collectives, 'agree_io_error', agree)
    monkeypatch.setattr(distrib_la, 'gemm_plan', lambda *_a, **_k:
        SimpleNamespace(describe=lambda: 'metadata fixture'))
    monkeypatch.setattr(CoulombGeometry, 'from_wfn', lambda _w:
        SimpleNamespace(bvec=np.eye(3)))
    monkeypatch.setattr(coulomb_sphere, 'compute_per_q_bare_coulomb_components', lambda **_k:
        dict(sphere_idx_padded=np.zeros((1, 1), np.int32),
             gvec_components_padded=np.zeros((1, 3, 1), np.int32),
             ngk_per_q=np.ones(1, np.int32), ngkmax=1))
    monkeypatch.setattr(fit, 'c_q_from_psi_sm', lambda **_k: jnp.eye(4)[None].astype(complex))
    monkeypatch.setattr(fit, 'factor_c_q', lambda c, *_a, **_k:
        (c, jnp.zeros((1, 4), jnp.int32)))
    monkeypatch.setattr(fit, 'zeta_factor_resident', lambda a, b, *_a, **_k: (a, b))
    monkeypatch.setattr(fit, '_fit_mubatch', batches)
    meta = SimpleNamespace(n_rmu=4, n_rmu_padded=4, n_rtot=8, nk_tot=1,
        kgrid=(1, 1, 1), fft_grid=(2, 2, 2), sys_dim=3,
        b_id_0=0, b_id_3=1, b_id_4=2, mu_basis=SimpleNamespace(lattice=(2, 2, 2)))
    kwargs = dict(wfn=SimpleNamespace(_filename='fixture WFN'),
        sym=SimpleNamespace(kvecs_asints=np.zeros((1, 3), np.int32)), meta=meta,
        centroid_indices=np.zeros((4, 3), np.int32), mesh_xy=mesh,
        output_files={1: str(target)}, k_unfold_plan=SimpleNamespace(
            n_parent=1, n_centroid_packed=4), psi_mun_parent=jnp.zeros((1, 4, 4, 2)),
        psi_nmu_parent=jnp.zeros((1, 2, 4, 4)), mubatch_plan=object(),
        write_ibz_only=False, zeta_cutoff_ry=1.)
    if failure is None:
        fit.fit_zeta_to_h5(**kwargs)
        assert [s for s, _ in agreements] == ['zeta_fit_headers', 'zeta_fit_complete']
        assert all(error is None for _, error in agreements)
        with h5py.File(target, 'r') as f:
            assert bool(f['isdf_header/zeta_is_done'][()])
    else:
        stage = 'zeta_fit_complete' if failure == 'complete' else 'zeta_fit_headers'
        with pytest.raises(RuntimeError, match='GATE io_global_commit:.*stage='+stage):
            fit.fit_zeta_to_h5(**kwargs)
        assert agreements[-1][0] == stage and isinstance(agreements[-1][1], OSError)
        assert ('batch' in events) == (failure == 'complete')
        with h5py.File(target, 'r') as f:
            assert ('isdf_header/zeta_is_done' not in f
                    or not bool(f['isdf_header/zeta_is_done'][()]))


# ==========================================================================
# Source: tests/test_zeta_padded_owned_read_cpu.py
# ==========================================================================
from pathlib import Path
from unittest.mock import patch
import math

import runtime
import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update('jax_enable_x64', True)


def write_zeta_fixture(path, world, logical=13, disk_mu=None):
    """Write a tiny complete file for the real header and slab readers."""
    from file_io.isdf_header import IsdfHeader, write_isdf_header
    from file_io.commit_state import set_commit_state
    path = Path(path)
    side, nq = math.isqrt(int(world)), int(world)+1
    ng = -(-16//side)*side
    valid = np.resize(np.array([7, 11, 9, 6, 8]), nq)
    q, m, g = np.ogrid[:nq, :logical, :ng]
    values = (10000*q+32*m+g + 1j*(q+2*m-g)).astype(np.complex128)
    values = np.where(g < valid[:, None, None], values, 0)
    if disk_mu is not None:
        values = np.pad(values, ((0, 0), (0, int(disk_mu)-logical), (0, 0)))
    fields = {
        'versionnumber': 1, 'flavor': 2,
        'kpoints/nspin': 1, 'kpoints/nspinor': 1, 'kpoints/nrk': nq,
        'kpoints/mnband': 2, 'kpoints/ngkmax': ng, 'kpoints/ecutwfc': 20.,
        'kpoints/kgrid': [nq, 1, 1], 'kpoints/shift': np.zeros(3),
        'kpoints/ngk': valid, 'kpoints/ifmin': np.ones((1, nq), int),
        'kpoints/ifmax': np.ones((1, nq), int), 'kpoints/w': np.ones(nq)/nq,
        'kpoints/rk': np.column_stack((np.arange(nq)/nq, np.zeros((nq, 2)))),
        'kpoints/el': np.zeros((1, nq, 2)), 'kpoints/occ': np.zeros((1, nq, 2)),
        'gspace/ng': ng, 'gspace/ecutrho': 80., 'gspace/FFTgrid': [8, 8, 8],
        'symmetry/ntran': 1, 'symmetry/cell_symmetry': 0,
        'symmetry/mtrx': np.eye(3, dtype=int)[None], 'symmetry/tnp': np.zeros((1, 3)),
        'crystal/celvol': 1., 'crystal/recvol': 1., 'crystal/alat': 1.,
        'crystal/blat': 1., 'crystal/nat': 1, 'crystal/avec': np.eye(3),
        'crystal/bvec': np.eye(3), 'crystal/adot': np.eye(3),
        'crystal/bdot': np.eye(3), 'crystal/atyp': [1], 'crystal/apos': np.zeros((1, 3)),
    }
    with h5py.File(path, 'w') as f:
        for name, value in fields.items():
            f.create_dataset('mf_header/'+name, data=value)
        f.create_dataset('zeta_q_G', data=values)
    rmu = np.array(np.unravel_index(np.arange(logical), (8, 8, 8))).T
    gvec = np.full((nq, 3, ng), -4, np.int32)
    for qi, count in enumerate(valid):
        cols = np.arange(count)
        gvec[qi, :, :count] = np.stack((cols % 3-1, (cols//3) % 3-1, cols//9))
    write_isdf_header(path, IsdfHeader(density='scalar', vertex_mu_L=0,
        r_mu_fft_idx=rmu, r_mu_crystal=rmu/8, zeta_layout='G_flat',
        gvec_components=gvec, ngk_per_q=valid, zeta_cutoff_ry=20.))
    with h5py.File(path, 'a') as f:
        set_commit_state(f, True)


def check_zeta_padded_reads(mesh, path):
    """Read through actual ZetaLoader/SlabIO; compare only owned shard values."""
    from zeta_loader import ZetaLoader
    from file_io.restart_bundle import _ZetaGTiles
    from file_io.slab_io import SlabIO
    world = int(mesh.size)
    records, reads = [], []
    current = {}
    original_read = SlabIO.read_slab

    def owned_read(io, name, *args, **kwargs):
        if name == 'zeta_q_G':
            expected_shape, expected_spec = current['shape'], current['spec']
            assert kwargs['partition_spec'] == expected_spec, 'reader removed an owned axis'
            assert tuple(kwargs['shape']) == expected_shape
            target = NamedSharding(mesh, expected_spec)
            assert not target.is_fully_replicated
            reads.append(dict(shape=list(expected_shape), spec=str(expected_spec)))
        return original_read(io, name, *args, **kwargs)

    with patch.object(SlabIO, 'read_slab', owned_read):
        with ZetaLoader(path, mesh=mesh) as loader:
            logical, ng = int(loader.n_rmu), int(loader.n_G_sph_disk)
            carrier = -(-logical//world)*world
            tiles = _ZetaGTiles(loader, path=str(path), mu_carrier=carrier)
            cases = ((world, 1, P(None, ('x', 'y'), None)),
                     (1, min(3, world), P(None, ('x', 'y'), None)),
                     (world, 1, P(None, 'x', 'y')),
                     (0, world, P(('x', 'y'), None, None)))
            for offset, count, spec in cases:
                shape = (count, carrier, ng)
                current.update(shape=shape, spec=spec)
                result = tiles.read_q_slab(offset, count, sharding=NamedSharding(mesh, spec))
                result.block_until_ready()
                assert result.shape == shape
                assert result.sharding.is_equivalent_to(NamedSharding(mesh, spec), 3)
                largest = 0
                for shard in result.addressable_shards:
                    axes = [np.arange(*index.indices(n)) for index, n in zip(shard.index, shape)]
                    q, m, g = (axes[0][:, None, None]+offset,
                               axes[1][None, :, None], axes[2][None, None, :])
                    want = 10000*q+32*m+g + 1j*(q+2*m-g)
                    want = np.where((m < logical) & (g < loader.ngk_per_q[q]), want, 0)
                    got = np.asarray(shard.data)
                    np.testing.assert_array_equal(got, want)
                    assert np.isfinite(got).all()
                    largest = max(largest, int(got.nbytes))
                assert largest == math.prod(shape)*16//world
                records.append(dict(offset=offset, count=count, shape=list(shape), spec=str(spec),
                                    largest_owned_bytes=largest))
    assert len(reads) == len(records)
    return dict(world=world, logical=logical, carrier=carrier, reads=reads, cases=records)


@pytest.mark.parametrize('side,logical', ((2, 13), (3, 13), (2, 4), (3, 9)))
def test_real_zeta_reader_pads_inside_owned_hyperslabs(tmp_path, side, logical):
    if jax.device_count() < side*side:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:side*side]).reshape(side, side), ('x', 'y'))
    path = tmp_path/'zeta.h5'
    write_zeta_fixture(path, int(mesh.size), logical)
    check_zeta_padded_reads(mesh, path)


def test_real_zeta_reader_p64_owned_padding(tmp_path):
    """Fresh process gives the actual reader 64 independent local shard requests."""
    import os
    import subprocess
    import sys
    env = dict(os.environ, XLA_FLAGS='--xla_force_host_platform_device_count=64')
    command = ('import sys; from pathlib import Path; import numpy as np; import jax; '
               'from jax.sharding import Mesh; '
               'from tests.unit.test_unit_zeta_store import write_zeta_fixture,check_zeta_padded_reads; '
               'p=Path(sys.argv[1]); write_zeta_fixture(p,64); '
               'm=Mesh(np.asarray(jax.devices()).reshape(8,8),("x","y")); '
               'check_zeta_padded_reads(m,p)')
    run = subprocess.run([sys.executable, '-c', command, str(tmp_path/'zeta64.h5')],
                         env=env, capture_output=True, text=True, timeout=90)
    assert run.returncode == 0, run.stdout+run.stderr


def test_header_only_zeta_cannot_enter_the_distributed_slab_path(tmp_path):
    from zeta_loader import ZetaLoader
    from file_io.restart_bundle import _ZetaGTiles
    path = tmp_path/'header_only.h5'
    write_zeta_fixture(path, 4)
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ('x', 'y'))
    with ZetaLoader(path) as loader:
        tiles = _ZetaGTiles(loader, path=str(path), mu_carrier=16)
        with patch.object(loader, 'read_zeta_G_local', side_effect=AssertionError('whole slab host read')):
            with pytest.raises(RuntimeError, match='HEADER-ONLY'):
                tiles.read_q_slab(0, 1, sharding=NamedSharding(mesh, P(None, None, None)))
        # Explicit local diagnostics retain the existing tiny read contract.
        got = tiles[0]
        assert got.shape == (16, loader.n_G_sph_disk)
        assert np.isfinite(got).all() and not np.any(got[13:])


@pytest.mark.parametrize('side', (2, 3))
def test_zeta_carrier_is_independent_of_old_processor_padding(tmp_path, side):
    from zeta_loader import ZetaLoader
    from file_io.restart_bundle import _ZetaGTiles
    if jax.device_count() < side*side:
        pytest.skip('requires nine virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:side*side]).reshape(side, side), ('x', 'y'))
    path = tmp_path/'producer64.h5'
    write_zeta_fixture(path, side*side, logical=13, disk_mu=64)
    # Only discarded old processor padding is poisoned. The logical basis
    # and the target's inert carrier rows retain their exact values.
    with h5py.File(path, 'a') as f:
        f['zeta_q_G'][:, 18:] = np.nan
    check_zeta_padded_reads(mesh, path)
    carrier = -(-13//int(mesh.size))*int(mesh.size)
    with ZetaLoader(path) as loader:
        tiles = _ZetaGTiles(loader, path=str(path), mu_carrier=carrier)
        local_read = loader.read_zeta_G_local
        def bounded(key):
            assert key[1].start == 0 and key[1].stop == carrier
            return local_read(key)
        with patch.object(loader, 'read_zeta_G_local', bounded):
            for key in (0, slice(1, 3)):
                value = tiles[key]
                assert value.shape[-2] == carrier and np.isfinite(value).all()
                assert not np.any(value[..., 13:, :])
        with pytest.raises(ValueError, match='below the logical 13'):
            _ZetaGTiles(loader, path=str(path), mu_carrier=12)


# ==========================================================================
# Source: tests/test_zeta_store_placement.py
# ==========================================================================
import ast
from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from gw.gflat_memory_model import MuBatchPlan, _ZSTORE_HOST_FRAC, zstore_layout


def test_resolved_orbit_slots_reprice_the_store_at_the_same_quota():
    # Captured Fe P64: the proposal had 1152 slots; two executed batches
    # allocate 2*1024. Q=59 and the padded G carrier=832 are unchanged.
    quota = 20_000_000
    kwargs = dict(n_vertex=1, n_ranks=64, host_budget_bytes=quota)
    assert zstore_layout(59, 1152, 832, **kwargs) == (14_137_344.0, 'host')
    actual, placement = zstore_layout(59, 2048, 832, **kwargs)
    assert (actual, placement) == (25_133_056.0, 'disk')
    for available, expected in ((actual, 'host'), (actual - 1, 'disk')):
        assert zstore_layout(
            59, 2048, 832, n_vertex=1, n_ranks=64,
            host_budget_bytes=available) == (actual, expected)
    # Each current channel owns a separate store at the same padded shape.
    assert zstore_layout(
        59, 2048, 832, n_vertex=3, n_ranks=64,
        host_budget_bytes=3 * actual) == (3 * actual, 'host')


@pytest.mark.parametrize('cpu', [False, True])
@pytest.mark.parametrize('channels,proposed,fresh,expected', [
    (1, 30_000_000, 20_000_000, 'disk'),
    (1, 20_000_000, 30_000_000, 'disk'),
    (1, 30_000_000, 25_133_056, 'host'),
    (3, 80_000_000, 60_000_000, 'disk'),
    (3, 80_000_000, 75_399_168, 'host'),
])
def test_store_allocation_refreshes_headroom_after_compilation(
        monkeypatch, channels, proposed, fresh, expected, cpu):
    # Execute the real allocation boundary, without fitting fields or opening
    # files. Constructor observers refuse a stale decision before allocation.
    from common import gpu_utils
    reserve, fit_new_bytes = 0, 0
    if cpu:
        import jax
        import jax.numpy as jnp
        from runtime.aot_memory import compiled_new_bytes
        jax.config.update('jax_enable_x64', True)
        # Use an actual batch allocation quote and its lookahead output, not
        # a guessed slope; the quota must retain this same future workspace.
        batch = jax.jit(lambda: jnp.zeros((144, 144), jnp.complex128)).lower().compile()
        fit_new_bytes = compiled_new_bytes(batch, extra=batch.memory_analysis().output_size_in_bytes)
        reserve = fit_new_bytes * jax.local_device_count()
        proposed, fresh = proposed + reserve, fresh + reserve
    else:
        jax = SimpleNamespace(default_backend=lambda: 'gpu')
    events, reports = [], []
    def available(fraction):
        assert fraction == _ZSTORE_HOST_FRAC
        events.append('fresh quota')
        return fresh
    def store(**kwargs):
        assert kwargs['placement'] == expected
        assert events and events[0] == 'fresh quota'
        assert kwargs['b'] == 1024 and kwargs['n_batch'] == 2
        events.append('allocate')
        return kwargs
    monkeypatch.setattr(gpu_utils, 'host_bytes_per_process', available)
    plan = MuBatchPlan(route='G', source='resident', band_chunk=64, k_chunk=1,
        b=1024, n_batch=2, r_sub=1, row_chunk=0, g_tile=64, placement='host',
        hwm_bytes=0., budget_bytes=0., target_bytes=0., breakdown={}, transfer={},
        host_budget_bytes=proposed)
    source = Path(__file__).parents[2]/'src/gw/isdf_fitting.py'
    fit = next(n for n in ast.parse(source.read_text()).body
               if isinstance(n, ast.FunctionDef) and n.name == '_fit_mubatch')
    # This boundary begins after executable construction and its room check.
    start = next(i for i, n in enumerate(fit.body) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'split_kernels' for t in n.targets))
    stop = next(i for i, n in enumerate(fit.body) if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'stores' for t in n.targets))
    namespace = dict(debug_print_enabled=lambda: False, plan=plan,
        _ZSTORE_HOST_FRAC=_ZSTORE_HOST_FRAC, zstore_layout=zstore_layout,
        Q=59, mb=SimpleNamespace(n_batch=2, slot_of_packed=None), b=1024,
        g_axis=SimpleNamespace(carrier=832), vertices=tuple(range(channels)),
        P_=64, c_out=1, n_blk=1, replace=replace, jax=jax,
        fit_new_bytes=fit_new_bytes, memory=SimpleNamespace(room=lambda **_k: 1 << 40),
        log_mubatch_plan=lambda p, **_k: reports.append(p), bispinor=channels > 1,
        zmb=SimpleNamespace(ZStore=store), mesh_xy=None, q_axis=None,
        mu_pad=1152, scratch_dir='unused', os=os)
    exec(compile(ast.Module(body=fit.body[start:stop+1], type_ignores=[]),
                 str(source), 'exec'), namespace)
    assert events == ['fresh quota'] + ['allocate'] * channels
    assert reports[0].host_budget_bytes == min(proposed, fresh) - reserve
    assert reports[0].store_bytes == channels * 25_133_056
    assert plan.host_budget_bytes == proposed
    if cpu:
        # A smaller JAX-room ceiling must also reserve the same next batch,
        # even when the original and fresh host quotas both permit the store.
        room = int((reports[0].store_bytes + reserve - 1) // jax.local_device_count())
        namespace['memory'].room = lambda **_k: room
        expected = 'disk'
        events.clear()
        reports.clear()
        exec(compile(ast.Module(body=fit.body[start:stop+1], type_ignores=[]),
                     str(source), 'exec'), namespace)
        assert reports[0].host_budget_bytes < reports[0].store_bytes
        assert events == ['fresh quota'] + ['allocate'] * channels


# ==========================================================================
# Source: tests/test_zeta_v_owned_outputs_cpu.py
# ==========================================================================
from types import SimpleNamespace

import numpy as np
import pytest


def _mesh(side):
    jax = pytest.importorskip('jax')
    from jax.sharding import Mesh
    jax.config.update('jax_enable_x64', True)
    if len(jax.devices('cpu')) < side * side:
        pytest.skip('requires nine virtual CPU devices')
    return Mesh(np.array(jax.devices('cpu')[:side * side]).reshape(side, side), ('x', 'y'))


@pytest.mark.parametrize('side', [2, 3])
def test_live_fit_handoff_does_not_allocate_a_discarded_v(monkeypatch, side):
    import jax
    from gw import v_q_g_flat as vq
    from jax.sharding import NamedSharding, PartitionSpec as P
    mesh = _mesh(side)
    q, mu, g = 2, 36, 4
    expected = np.arange(q * mu * mu).reshape(q, mu, mu).astype(complex)
    shell = jax.device_put(np.full((q, mu, 1), 2 + .3j),
                          NamedSharding(mesh, P(None, ('x', 'y'), None)))
    result = jax.device_put(expected, NamedSharding(mesh, P(None, 'x', 'y')))
    calls, allocations = [], []
    original_zeros = vq.jnp.zeros

    def zeros(shape, *args, **kwargs):
        dims = (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(shape)
        allocations.append(dims)
        return original_zeros(shape, *args, **kwargs)

    def contracted(*_args, **_kwargs):
        calls.append('live-fit')
        vq.jnp.zeros(1)             # providers also warm valid scalar-shape scratch
        assert (q, mu, mu) not in allocations
        return result

    loader = SimpleNamespace(zeta_layout='G_flat', n_rmu=mu,
        gvec_components=np.zeros((q, 3, g), np.int32), contract_v=contracted,
        shell=shell)
    spec = dict(L=loader, R=None, timing_label='owned-output', write_g0=True,
        is_charge_cc=False, v_per_G_builder=lambda *_a: np.ones((q, g), complex))
    monkeypatch.setattr(vq, '_resolve_ibz_q_list', lambda **_k:
        (None, np.zeros((q, 3)), None, None, None, None, False))
    monkeypatch.setattr(vq.jnp, 'zeros', zeros)
    got, g0 = vq._compute_V_q_g_flat_tiles([spec], kgrid=(q, 1, 1),
        fft_grid=(2, 2, 2), mesh_xy=mesh, g_chunk=None, sym=None,
        centroid_indices=None, verbose=False)[0]
    assert calls == ['live-fit']
    np.testing.assert_array_equal(np.asarray(got), expected)
    np.testing.assert_array_equal(np.asarray(g0), np.asarray(shell)[:, :, 0])


@pytest.mark.parametrize('side,solver', [(2, 'lu'), (3, 'inverse')])
def test_grouped_cross_grams_and_shells_allocate_only_output_v(monkeypatch, side, solver):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from isdf import zeta_mubatch as zm
    from common import gpu_utils
    from runtime.padding import padded_axis
    mesh = _mesh(side)
    world = side * side
    q, logical, mu, g_tile, ng = world + 1, 13, (-(-13 // world)) * world, 6, 11
    qpad = -(-q // world) * world
    ngk = ng - np.arange(q) % 3
    rng = np.random.default_rng(76140 + side)
    raw = rng.normal(size=(3, q, mu, 12)) + 1j * rng.normal(size=(3, q, mu, 12))
    raw[:, :, logical:] = 0
    for iq, count in enumerate(ngk):
        raw[:, iq, :, count:] = 0
    diagonal = np.empty((3, q, mu), complex)
    diagonal[:] = 1
    diagonal[:, :, :logical] = 1 + rng.uniform(.1, .8, (3, q, logical))
    diagonal[1] *= -1
    expected_zeta = raw / diagonal[:, :, :, None]
    keep = np.stack([np.zeros(q, np.int32), ngk - 1], axis=1)
    pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    weights = rng.normal(size=(6, q, ng)) + .2j * rng.normal(size=(6, q, ng))
    allocations, padded_weights = [], []
    original_zeros = zm.jnp.zeros
    original_pad = zm.pad_to_axis

    def zeros(shape, *args, **kwargs):
        dims = (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(shape)
        if dims == (qpad, mu, mu):
            allocations.append(dims)
        return original_zeros(shape, *args, **kwargs)

    def pad(value, plan, axis=0, **kwargs):
        if axis == 0 and value.ndim == 2 and value.dtype == np.complex128:
            padded_weights.append(tuple(value.shape))
        return original_pad(value, plan, axis=axis, **kwargs)

    zetas = []
    for ic in range(3):
        if solver == 'lu':
            lu = np.zeros((qpad, mu, mu), complex)
            lu[:] = np.eye(mu)
            for iq in range(q):
                lu[iq] = np.diag(diagonal[ic, iq])
            factor = jax.device_put(lu, NamedSharding(mesh, P(('x', 'y'), None, None)))
            piv = jax.device_put(np.tile(np.arange(logical, dtype=np.int32), (qpad, 1)),
                                 NamedSharding(mesh, P(('x', 'y'), None)))
        else:
            factor = jax.device_put(np.stack([np.diag(1 / row) for row in diagonal[ic]]),
                                   NamedSharding(mesh, P(None, 'x', 'y')))
            piv = None
        store = zm.ZStore(mesh=mesh, mu_pad=mu, b=mu, n_batch=1,
            q_axis=padded_axis(q, world, name='q'),
            g_axis=padded_axis(ng, g_tile, name='G'), placement='host')
        store.write_batch(0, jax.device_put(raw[ic],
            NamedSharding(mesh, P(None, ('x', 'y'), None))))
        zetas.append(zm.ZetaG(store, mesh=mesh, L_q=factor, lu_piv=piv,
            solver_kind=solver, batched_route='auto', n_rmu_solve=logical,
            n_rmu=logical, mu_basis=None, ngk_per_q=ngk,
            gvec_components=np.zeros((q, 3, ng), np.int32), path='unused'))
    monkeypatch.setattr(gpu_utils, 'shared_device_room', lambda _s: 1 << 30)
    monkeypatch.setattr(zm.jnp, 'zeros', zeros)
    monkeypatch.setattr(zm, 'pad_to_axis', pad)
    result = zm.contract_v_group(zetas, pairs, weights, keep=keep)
    jax.block_until_ready((result, [z.shell for z in zetas]))
    assert not allocations  # LU factors no longer force six whole-q V accumulators.
    assert not padded_weights
    for i, (a, b) in enumerate(pairs):
        expected = np.einsum('qmg,qg,qng->qmn', expected_zeta[a, :, :, :ng].conj(),
                             weights[i], expected_zeta[b, :, :, :ng])
        np.testing.assert_allclose(np.asarray(result[i]), expected, atol=3e-13, rtol=2e-12)
        assert result[i].sharding.spec == P(None, 'x', 'y')
    for ic, zeta in enumerate(zetas):
        expected = np.take_along_axis(expected_zeta[ic], keep[:, None, :], axis=2)
        np.testing.assert_allclose(np.asarray(zeta.shell), expected, atol=3e-14, rtol=2e-12)
        assert zeta.shell.sharding.is_equivalent_to(
            NamedSharding(mesh, P(None, ('x', 'y'), None)), 3)


# ==========================================================================
# Source: tests/test_zeta_v_persistence_cpu.py
# ==========================================================================
import ast
from contextlib import nullcontext
import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def _fixture(monkeypatch, tmp_path, *, complete=True, fail_write=False):
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from isdf import zeta_mubatch as zmb
    from runtime.padding import padded_axis
    from common import collectives, gpu_utils
    from file_io import isdf_header, slab_io
    from lxkit import memory

    jax.config.update("jax_enable_x64", True)
    device = jax.devices("cpu")[0]
    mesh = Mesh(np.array([[device]]), ("x", "y"))
    rng = np.random.default_rng(93)
    raw = rng.normal(size=(2, 8, 7)) + 1j*rng.normal(size=(2, 8, 7))
    # Ragged q spheres and a partial final G tile must both be inert.
    ngk = np.array([5, 7], np.int32)
    raw[0, :, 5:] = 0
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)) + 1j*rng.normal(size=(8, 8)))
    factor = np.stack([q * np.geomspace(1., 1.e-4, 8)[None, :]]*2)
    v = rng.uniform(.2, 1.3, (2, 7))
    stored = np.zeros_like(raw)
    events, reads = [], []

    class Writer:
        retained_previous_write_inputs = 0  # this fixture copies synchronously into NumPy
        def write_device_scratch(self, _name, _value):
            return 0
        def __init__(self, path, *, mode, mesh):
            assert mode == "a"
            self.shapes = {}
        def __enter__(self):
            events.append("open")
            return self
        def create_dataset(self, name, *, shape, dtype):
            assert name == "zeta_q_G" and tuple(shape) == stored.shape
            assert np.dtype(dtype) == stored.dtype
            self.shapes[name] = tuple(shape)
            events.append("registered")
        def write_slab(self, name, value, *, offset):
            assert name == "zeta_q_G"
            # A reopened native SlabIO handle has no cached disk geometry:
            # without registration it would infer the padded carrier extent.
            assert name in self.shapes, "logical dataset geometry must be registered"
            if fail_write:
                raise OSError("synthetic failed tile write")
            start = offset[2]
            count = min(value.shape[2], self.shapes[name][2]-start)
            assert count > 0
            stored[:, :, start:start+count] = np.asarray(value)[:, :, :count]
            events.append("write")
        def __exit__(self, *_args):
            events.append("closed")

    def stamp(_path, provenance=None):
        assert "closed" in events
        events.append("done" if provenance is None else "provenance")

    monkeypatch.setattr(slab_io, "SlabIO", Writer)
    monkeypatch.setattr(isdf_header, "mark_zeta_done", stamp)
    monkeypatch.setattr(isdf_header, "stamp_fit_provenance", stamp)
    monkeypatch.setattr(collectives, "barrier", lambda name: events.append(name))
    monkeypatch.setattr(collectives, "process_rank", lambda: 0)
    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _where: 1 << 30)
    monkeypatch.setattr(memory, "book", lambda _price: None)
    zmb._kernel_cache.clear()
    source = np.pad(raw, ((0, 0), (0, 0), (0, 1)))

    # On scratch disk: the store whose zeta file is written inside the V pass (a host store
    # writes it behind the pass: test_unit_zeta_in_host_memory.py).
    store = zmb.ZStore(mesh=mesh, q_axis=padded_axis(2, 1, name="fixture q"),
        mu_pad=8, g_axis=padded_axis(7, 4, name="fixture G"), b=8,
        placement="disk", scratch_path=str(tmp_path/"z.scratch"), n_batch=1)
    store.write_batch(0, jax.device_put(source,
        NamedSharding(mesh, P(None, ("x", "y"), None))))
    original_read = store.read_tile

    def read_tile(t):
        reads.append(t)
        return original_read(t)

    store.read_tile = read_tile
    zeta = zmb.ZetaG(store, mesh=mesh,
        L_q=jax.device_put(factor, NamedSharding(mesh, P(None, "x", "y"))),
        lu_piv=None, solver_kind="rank_truncate", batched_route="auto",
        n_rmu_solve=8, n_rmu=8, mu_basis=None, ngk_per_q=ngk,
        gvec_components=np.zeros((2, 3, 7), np.int32), path=tmp_path/"zeta.h5")
    zeta.pending_file = {"complete": complete, "provenance": '{"fixture":93}'}
    return zeta, v, raw, factor, stored, events, reads


def test_cold_v_and_saved_zeta_reuse_match_literal_gram(monkeypatch, tmp_path):
    zeta, v, raw, factor, saved, events, reads = _fixture(monkeypatch, tmp_path)
    cold = np.asarray(zeta.contract_v(v, keep=np.zeros((2, 1), np.int32)))
    expected_zeta = factor @ (factor.conj().swapaxes(-1, -2) @ raw)
    np.testing.assert_allclose(saved, expected_zeta, atol=2e-15, rtol=2e-12)
    reference = np.stack([(row.conj()*weight[None, :]) @ row.T
                          for row, weight in zip(saved, v)])
    np.testing.assert_allclose(cold, reference, atol=2e-14, rtol=2e-12)
    # A reuse consumer has only the file, not the fit factor or live Z store.
    reuse = np.einsum("qmg,qg,qng->qmn", saved.conj(), v, saved)
    np.testing.assert_allclose(cold, reuse, atol=2e-14, rtol=2e-12)
    assert reads == [0, 1] and events.count("write") == 2
    assert events.index("registered") < events.index("write")
    assert events.index("closed") < events.index("provenance") < events.index("done")
    assert zeta.pending_file is None


@pytest.mark.parametrize("solver", ["rank_truncate", "inverse", "lu"])
def test_write_only_zeta_has_no_coulomb_weight_bank(monkeypatch, tmp_path, solver):
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from file_io import slab_io
    from isdf import zeta_mubatch as zm
    from runtime.padding import padded_axis

    zeta, _v, raw, factor, saved, events, reads = _fixture(monkeypatch, tmp_path)
    if solver == "rank_truncate":
        expected = factor @ (factor.conj().swapaxes(-1, -2) @ raw)
    else:
        zeta.solver_kind = solver
        diagonal = np.broadcast_to(np.eye(8, dtype=np.complex128), (2, 8, 8)).copy()
        zeta.L_q = jax.device_put(diagonal * (2 if solver == "lu" else .5),
            NamedSharding(zeta.mesh, P(("x", "y"), None, None)
                          if solver == "lu" else P(None, "x", "y")))
        if solver == "lu":
            zeta.lu_piv = jax.device_put(np.tile(np.arange(8, dtype=np.int32), (2, 1)),
                NamedSharding(zeta.mesh, P(("x", "y"), None)))
        zeta.store.q_axis = padded_axis(2, 1, name="fixture q")
        expected = raw / 2
    original_zeros = zm.np.zeros

    def zeros(shape, *args, **kwargs):
        assert tuple(np.atleast_1d(shape)) != (2, 7), "write-only pass allocated fake Coulomb weights"
        return original_zeros(shape, *args, **kwargs)

    monkeypatch.setattr(zm.np, "zeros", zeros)
    with slab_io.SlabIO(zeta.path, mode="a", mesh=zeta.mesh) as writer:
        writer.create_dataset("zeta_q_G", shape=raw.shape, dtype=raw.dtype)
        assert zeta.write_file(writer) is None
    np.testing.assert_allclose(saved, expected, atol=2e-15, rtol=2e-12)
    assert reads == [0, 1] and events.count("write") == 2
    assert "done" not in events and "provenance" not in events


@pytest.mark.parametrize("complete,fail_write", [(False, False), (True, True)])
def test_partial_or_failed_v_pass_cannot_authenticate_file(
        monkeypatch, tmp_path, complete, fail_write):
    zeta, v, _raw, _factor, _saved, events, _reads = _fixture(
        monkeypatch, tmp_path, complete=complete, fail_write=fail_write)
    if fail_write:
        with pytest.raises(OSError, match="failed tile write"):
            zeta.contract_v(v, keep=np.zeros((2, 1), np.int32))
        assert zeta.pending_file is not None
    else:
        zeta.contract_v(v, keep=np.zeros((2, 1), np.int32)).block_until_ready()
    assert "closed" in events and "done" not in events and "provenance" not in events


@pytest.mark.parametrize("failed_phase", ["provenance", "done"])
def test_completion_error_uses_collective_io_verdict(monkeypatch, tmp_path, failed_phase):
    import h5py
    from common import collectives
    from file_io import isdf_header
    mark_done, stamp = isdf_header.mark_zeta_done, isdf_header.stamp_fit_provenance
    zeta, v, _raw, _factor, _saved, events, _reads = _fixture(monkeypatch, tmp_path)
    with h5py.File(zeta.path, "w") as h5:
        h5.create_group("isdf_header").create_dataset("zeta_is_done", data=False)
    verdicts = []
    def fail_metadata(*_args):
        raise OSError("synthetic metadata failure")
    def agree(error, *, path, stage):
        verdicts.append((error, stage))
        if error is not None:
            raise RuntimeError("agreed metadata refusal") from error
    monkeypatch.setattr(isdf_header, "mark_zeta_done",
                        fail_metadata if failed_phase == "done" else mark_done)
    monkeypatch.setattr(isdf_header, "stamp_fit_provenance",
                        fail_metadata if failed_phase == "provenance" else stamp)
    monkeypatch.setattr(collectives, "agree_io_error", agree)
    with pytest.raises(RuntimeError, match="agreed metadata refusal"):
        zeta.contract_v(v, keep=np.zeros((2, 1), np.int32))
    assert "closed" in events
    with h5py.File(zeta.path, "r") as h5:
        assert not bool(h5["isdf_header/zeta_is_done"][()])
        assert ("fit_provenance" in h5["isdf_header"]) == (failed_phase == "done")
    failed = [verdict for verdict in verdicts if verdict[0] is not None]
    assert isinstance(failed[0][0], OSError) and failed[0][1] == "zeta_v_provenance"
    assert zeta.pending_file is not None


def test_charge_caller_defers_payload_and_provenance(monkeypatch):
    from gw import isdf_fitting
    from file_io import isdf_header
    zeta = SimpleNamespace(pending_file={"complete": True, "provenance": None})
    calls = []
    def fit(**kwargs):
        calls.append(kwargs)
        return 0, {0: zeta}
    def premature_stamp(*_args):
        raise AssertionError("a deferred file cannot be authenticated before V")
    monkeypatch.setattr(isdf_fitting, "fit_zeta_to_h5", fit)
    monkeypatch.setattr(isdf_header, "stamp_fit_provenance", premature_stamp)
    source = Path(__file__).parents[2]/"src/gw/gw_init.py"
    node = next(node for node in ast.parse(source.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == "_fit_charge_zeta_channel")
    namespace = dict(jax=SimpleNamespace(process_index=lambda: 0),
        timing=SimpleNamespace(section=lambda *_a: nullcontext()),
        jax_profile=SimpleNamespace(trace_section=lambda *_a: nullcontext()),
        log=SimpleNamespace(info=lambda *_a: None),
        _gate_fresh_zeta_rank_findings=lambda *_a, **_k: None,
        barrier=lambda *_a: None)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    caller = namespace[node.name]
    arguments = {name: None for name in inspect.signature(caller).parameters}
    arguments.update(_provenance='{"fixture":93}', _reuse_charge=False,
        _write_ibz_only_charge=True, _zeta_cutoff=25., chunks={"mubatch": object()},
        cfg=SimpleNamespace(write_restart_tensors=True, backend=SimpleNamespace(
            distrib_la_batched_route="auto", zeta_rcond=1e-8)),
        meta=SimpleNamespace(nspinor=2), representation=SimpleNamespace(charge_lift=None))
    assert caller(**arguments)[1] is zeta
    assert calls[0]["defer_zeta_write"] is True and calls[0]["write_zeta_file"] is True
    assert zeta.pending_file["provenance"] == '{"fixture":93}'


def test_zstore_refuses_device_placement():
    """ZStore is strictly host or disk backed — never device resident."""
    import jax
    from jax.sharding import Mesh
    from isdf import zeta_mubatch as zmb
    from runtime.padding import padded_axis
    devs = jax.devices("cpu")[:4]
    mesh = Mesh(np.array(devs).reshape(2, 2), ("x", "y"))
    with pytest.raises(ValueError, match="unknown placement"):
        zmb.ZStore(mesh=mesh, q_axis=padded_axis(4, 4, name="q"), mu_pad=4,
                   g_axis=padded_axis(4, 4, name="g"), b=4,
                   packed_from_slot=np.arange(4, dtype=np.int32), placement="device")
