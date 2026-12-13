"""Consolidated LORRAX test suite: ``tests/unit/test_unit_ladder_screening.py``.

Covers: test_ladder_head_cache_cpu, test_ladder_internal_head_policy_cpu, test_ladder_kernel_residency_cpu, test_ladder_physical_branches_cpu, test_ladder_probe_capacity, test_ladder_progress_cpu, test_w_ladder_probes.
"""
# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401


# ==========================================================================
# Source: tests/test_ladder_head_cache_cpu.py
# ==========================================================================
import os
from pathlib import Path
import subprocess
import sys


def _controls():
    from unittest.mock import patch
    from runtime.source_closure import ensure_source_closure
    ensure_source_closure()
    import jax
    import numpy as np
    from jax.sharding import Mesh
    from distrib_la import mesh_key
    from bse import head_resolvent as owner

    devices = np.asarray(jax.devices('cpu'))
    first = Mesh(devices.reshape(2,2),('x','y'))
    same = Mesh(devices.copy().reshape(2,2),('x','y'))
    other = Mesh(devices[[0,2,1,3]].reshape(2,2),('x','y'))
    data = dict(nkx=1,nky=1,nkz=1,n_cond_pad=2,n_val_pad=2,
                psi_c_X=np.zeros((1,2,2,1)))

    def build(mesh, _data, **_kwargs):
        # The production builder closes over its mesh. No solve or large
        # payload is needed to test which closure this cache returns.
        return (lambda _: mesh_key(mesh)), None, None, None, None

    with patch.object(owner,'build_ladder_resolvent',build), \
         patch.object(owner,'_HEAD_MATVEC_CACHE',{}), \
         patch.object(owner,'_HEAD_OPERATOR_IDS',{}):
        a = owner.build_head_operator(first,data)
        repeated = owner.build_head_operator(same,data)
        b = owner.build_head_operator(other,data)
        assert a.key == repeated.key and a.matvec is repeated.matvec
        assert a.key[-1] == mesh_key(first)
        assert a.key != b.key and a.matvec is not b.matvec
        assert b.matvec(None) == mesh_key(other)


def test_head_matvec_cache_binds_complete_mesh_identity():
    env = dict(os.environ,JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1')
    flags = [flag for flag in env.get('XLA_FLAGS','').split()
             if not flag.startswith('--xla_force_host_platform_device_count')]
    env['XLA_FLAGS'] = ' '.join(flags+['--xla_force_host_platform_device_count=4'])
    result = subprocess.run([sys.executable,str(Path(__file__).resolve()),'--controls'],
                            env=env,capture_output=True,text=True,timeout=60)
    assert result.returncode == 0,result.stdout+'\n'+result.stderr


# ==========================================================================
# Source: tests/test_ladder_internal_head_policy_cpu.py
# ==========================================================================
from dataclasses import dataclass
from types import SimpleNamespace as NS

import numpy as np
import pytest


def test_shared_loader_separates_external_and_internal_head_without_changing_defaults(monkeypatch, tmp_path):
    import inspect
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from bse.bse_loading import load_bse_data_from_restart_sharded as load
    from bse import bse_loading
    from bse.bse_head import _inject_q0_head
    from file_io import restart_bundle
    from common.collectives import device_put_process_local
    jax.config.update("jax_enable_x64", True)
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]).reshape(1, 1), ("x", "y"))
    g0 = np.array([1., .8+0.1j])
    header = dict(grid=(1, 1, 1), centroid_count=2, screened_ready=True,
                  head_vector=g0, bare_head=31., screened_head=np.array([18.+0j]),
                  logical_band_count=2, energies=np.array([[-.2, .5]]))
    monkeypatch.setattr(restart_bundle, "read_metadata", lambda _p, **_k: header)
    monkeypatch.setattr(restart_bundle, "refuse_mpa_static_w", lambda _p: None)
    v = device_put_process_local(np.eye(2, dtype=complex), NamedSharding(mesh, P("x", "y")))
    w = device_put_process_local(np.ones((2, 2, 1, 1, 1), complex),
                                NamedSharding(mesh, P("x", "y", None, None, None)))
    psi = device_put_process_local(np.ones((1, 1, 2, 2), complex),
                                  NamedSharding(mesh, P(None, None, None, "x")))
    monkeypatch.setattr(restart_bundle, "read_bse_payload", lambda *a, **k: (psi, psi, v, w, None))
    def read(**kwargs):
        return load("unused", 1, 1, mesh_xy=mesh, n_occ=1, cell_volume=20., **kwargs)
    bare = read(inject_head=False)
    selected = read(inject_head=False, inject_w_head=True, q0_head="diagonal")
    np.testing.assert_array_equal(selected["V_q0"], bare["V_q0"])
    np.testing.assert_array_equal(selected["W_q"], bare["W_q"])
    assert selected["q0_head_ry"] == 18./20. and bare["q0_head_ry"] == 0.
    np.testing.assert_array_equal(selected["eps_c"], [[.5]])
    # Existing optical defaults still inject both channels through one owner.
    assert inspect.signature(load).parameters["inject_w_head"].default is None
    assert inspect.signature(load).parameters["native_grid_only"].default is False
    legacy = read()
    vg, wg, _, _ = _inject_q0_head(v, w, jnp.asarray(g0), jnp.asarray(g0),
                                  31., jnp.array([18.+0j]), 20., w0_ready=True, nk=1)
    np.testing.assert_array_equal(legacy["V_q0"], vg)
    np.testing.assert_array_equal(legacy["W_q"], wg)
    # A later optical grid in the same deck cannot change GW's native ladder.
    deck = tmp_path / "combined_gw_bse.in"
    deck.write_text("[cohsex]\nsys_dim = 3\nkgrid_fine = 7 7 1\nkgrid_fine_shift = .5 .25 0\n")
    with monkeypatch.context() as scoped:
        class OpticalDispatch(Exception):
            pass
        def optical_dispatch(_data, fine_grid, *_args, **kwargs):
            assert fine_grid == (7, 7, 1) and kwargs["fine_shift"] == (.5, .25, 0.)
            raise OpticalDispatch
        scoped.setattr(bse_loading, "_interpolate_bse_data_to_grid", optical_dispatch)
        native = read(inject_head=False, inject_w_head=True, q0_head="diagonal",
                      native_grid_only=True, input_file=str(deck))
        assert native["densified"] is False and native["k_shift"] == (0., 0., 0.)
        for key in ("W_q", "V_q0", "eps_c", "eps_v", "psi_c_X", "psi_v_X"):
            np.testing.assert_array_equal(native[key], selected[key])
        with pytest.raises(OpticalDispatch):
            read(inject_head=False, inject_w_head=True, q0_head="diagonal", input_file=str(deck))
    with pytest.raises(ValueError, match="native_grid_only=True.*explicit kgrid_fine"):
        read(native_grid_only=True, kgrid_fine=(7, 7, 1))
    with pytest.raises(ValueError, match="bse_screened_head"):
        read(inject_head=False, inject_w_head=True, need_W=False)
    header["screened_head"] = None
    with pytest.raises(ValueError, match="bse_screened_head"):
        read(inject_head=False, inject_w_head=True, q0_head="diagonal")


def test_static_head_identity_binds_resolved_scalar_geometry_and_policy(monkeypatch, tmp_path):
    from bse.w_ladder import ladder_static_head_identity, LADDER_INTERNAL_HEAD_POLICY
    from file_io import restart_bundle
    header = dict(grid=np.array([3, 3, 1]), head_vector=np.array([1., .8+0.1j]),
                  bare_head=31., screened_head=np.array([18.+0j]))
    monkeypatch.setattr(restart_bundle, "read_head_metadata", lambda _path: header)
    def identity(volume=20., deck=None):
        return ladder_static_head_identity("unused", deck, cell_volume=volume)
    original = identity()
    assert original["policy"] == LADDER_INTERNAL_HEAD_POLICY
    assert original["q0_head"] == "diagonal"
    assert original["q0_head_ry"] == 18./(20.*9)
    # Each of these changes the physical static operator independently of W0.
    for name, changed in (("screened_head", np.array([19.+0j])),
                          ("head_vector", np.array([1., .81+0.1j])),
                          ("grid", np.array([4, 3, 1]))):
        old = header[name]
        header[name] = changed
        assert identity() != original
        header[name] = old
    assert identity(volume=21.) != original
    deck = tmp_path / "cohsex.in"
    deck.write_text("[cohsex]\nwhead_0freq = 23\n")
    overridden = identity(deck=str(deck))
    assert overridden["whead_ry_bohr3"] == [23., 0.]
    assert overridden["q0_head_ry"] == 23./(20.*9)
    header["screened_head"] = None
    with pytest.raises(ValueError, match="ladder_static_head_identity"):
        identity()


def test_static_rpa_rung_is_persisted_with_its_producer_diagram(monkeypatch):
    from gw import screening_bse as owner
    from gw import gw_output
    from gw.gw_config import HeadCorrection, ScreeningDiagrams
    @dataclass(frozen=True)
    class Screening:
        diagrams: object
    @dataclass(frozen=True)
    class Config:
        screening: object
        head: object
    config = Config(Screening(ScreeningDiagrams.W_BSE), NS(correction=HeadCorrection.OFF))
    static = np.ones((1, 2, 2))
    seen = []
    monkeypatch.setattr(owner, "_refuse_metallic_mean_field", lambda *a, **k: None)
    monkeypatch.setattr(owner, "_refuse_unusable_restart", lambda *a, **k: None)
    monkeypatch.setattr(owner, "_gate_w_or_refuse", lambda *a, **k: None)
    monkeypatch.setattr(owner, "_assert_restart_is_loadable", lambda *a, **k: None)
    monkeypatch.setattr(owner, "compute_static_w", lambda *a, **k: NS(unfold=lambda _m: static))
    monkeypatch.setattr(gw_output, "persist_w0_and_head", lambda *a, **k: seen.append(k["config"]))
    result = owner.prepare_ladder_restart(None, None, quad=None, e_ref=0.,
        sym=NS(), centroid_indices=[], config=config, meta=NS(kgrid=(1, 1, 1)),
        mesh_xy=None, tensors_filename="unused", head_resolver=None,
        print_fn=lambda *a: None)
    assert result is static
    assert config.screening.diagrams is ScreeningDiagrams.W_BSE
    assert len(seen) == 1 and seen[0].screening.diagrams is ScreeningDiagrams.W_RPA
    assert seen[0].head is config.head


@pytest.mark.parametrize('facade', ['head', 'wedge'])
def test_no_rung_facades_load_bare_only_restart_without_screened_reads(monkeypatch,tmp_path,facade):
    """The actual loader and payload owner must never request/rebuild W for RPA."""
    import jax
    from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
    from bse import w_ladder,bse_loading,head_resolvent
    from bse import absorption_common
    from file_io import restart_bundle
    from gw import static_screening
    from common.collectives import device_put_process_local
    jax.config.update('jax_enable_x64',True)
    mesh=Mesh(np.asarray(jax.devices('cpu')[:1]).reshape(1,1),('x','y'))
    header=dict(grid=(1,1,1),centroid_count=2,screened_ready=False,
        head_vector=None,bare_head=None,screened_head=None,
        logical_band_count=2,energies=np.array([[-.2,.5]]))
    monkeypatch.setattr(restart_bundle,'read_metadata',lambda _p, **_k: header)
    def forbidden(*a,**k):
        raise AssertionError('no-W facade must not inspect, read or rebuild screened W')
    monkeypatch.setattr(restart_bundle,'refuse_mpa_static_w',forbidden)
    monkeypatch.setattr(static_screening,'build_static_w_from_restart',forbidden)
    psi=device_put_process_local(np.ones((1,1,1,2),complex),NamedSharding(mesh,P(None,None,None,'x')))
    v=device_put_process_local(np.eye(2,dtype=complex),NamedSharding(mesh,P('x','y')))
    reads=[]
    monkeypatch.setattr(restart_bundle,'read_wavefunctions',lambda *a,**k: psi)
    def gamma(_path,kind,*a,**k):
        assert kind=='bare';reads.append(('Gamma',kind));return v
    def full(_path,kind,*a,**k):
        assert kind=='bare';reads.append(('full',kind));return v[:,:,None,None,None]
    def qirr(_path,kind,*a,**k):
        from symmetry_maps import QirrOperator
        assert kind=='bare';reads.append(('qirr',kind))
        return QirrOperator.whole_zone(v[None],trs_rule='conj')
    monkeypatch.setattr(restart_bundle,'read_interaction_gamma',gamma)
    monkeypatch.setattr(restart_bundle,'read_interaction_qgrid',full)
    monkeypatch.setattr(restart_bundle,'read_interaction_qirr',qirr)
    actual=bse_loading.load_bse_data_from_restart_sharded
    loaded=[]
    def load(*a,**k):
        data=actual(*a,**k,n_occ=1,cell_volume=20.)
        assert data['w_loaded'] is False and data['q0_head_ry']==0.
        assert data['W_q'].shape==(1,1,1,1,1) and np.all(np.asarray(data['W_q'])==0)
        loaded.append((data,k));return data
    monkeypatch.setattr(w_ladder,'load_bse_data_from_restart_sharded',load)
    deck=tmp_path/'gw.in';deck.write_text('[cohsex]\nwfn_file = WFN.h5\n')
    if facade=='head':
        def dipoles(*a,**kw):
            assert kw['band_rows']==(1,2) and kw['band_cols']==(0,1)
            assert kw['band_shape']==(1,1) and kw['mesh_xy'] is mesh
            return np.ones((3,1,1,1)),np.ones((1,1,1)),{}
        monkeypatch.setattr(restart_bundle,'load_dipole_h5',dipoles)
        monkeypatch.setattr(head_resolvent,'build_head_operator',lambda *a,**k: 'head-operator')
        result=w_ladder.prepare_ladder_head('bare-only',mesh,input_file=str(deck),
            head_dipole_path='dipole.h5',head_n_occ=1,include_w=False)
        assert result[0]=='head-operator'
    else:
        class AtSweep(Exception):
            pass
        monkeypatch.setattr(w_ladder,'_psi_at_rest_2d',lambda d,_m:d)
        monkeypatch.setattr(w_ladder,'_symmetry_tables',lambda _p:NS(
            q_irr_kgrid_int=np.zeros((1,3),int),irr_idx_q=np.array([0]),
            sym_idx_q=np.array([0]),q_irr_full_idx=np.array([0])))
        def sweep(data,*a,**k):
            assert data is loaded[0][0]
            raise AtSweep
        monkeypatch.setattr(w_ladder,'sweep_q_wedge',sweep)
        with pytest.raises(AtSweep):
            w_ladder.compute_wc_qwedge('bare-only',[1j],mesh,input_file=str(deck),
                include_w=False,gmres_tol=1e-9,gmres_max_iter=300,probe_chunk=1)
    assert len(loaded)==1
    assert loaded[0][1]['need_W'] is False
    assert loaded[0][1]['inject_w_head'] is False
    assert loaded[0][1]['native_grid_only'] is True
    assert all(kind=='bare' for _,kind in reads)
    assert ('Gamma','bare') in reads


# ==========================================================================
# Source: tests/test_ladder_kernel_residency_cpu.py
# ==========================================================================
import jax
import numpy as np
from jax.sharding import Mesh


def check_kernel_residency(mesh, n_mu=8, grid=(3,3,1)):
    import jax.numpy as jnp
    from bse.bse_gmres import ensure_W_R
    from bse.bse_ring_comm import make_bse_shardings
    from bse.head_resolvent import zero_kernel_payload
    from common.collectives import device_put_process_local
    from common.fft_helpers import get_donated_kfft_kminor

    jax.config.update('jax_enable_x64',True)
    shape=(n_mu,n_mu,*grid)
    raw=np.arange(np.prod(shape),dtype=np.float64).reshape(shape)/np.prod(shape)
    raw=raw.astype(np.complex128)+1j*np.sin(raw)
    expected=np.fft.ifftn(raw,axes=(-3,-2,-1),norm='ortho')
    sh=make_bse_shardings(mesh)
    put=lambda value,layout:device_put_process_local(np.array(value,copy=True),layout)
    borrowed=dict(W_q=put(raw,sh.W),V_q0=put(np.eye(n_mu),sh.V))
    snapshot=borrowed['W_q']
    ensure_W_R(borrowed,True,mesh)
    jax.block_until_ready(borrowed['W_R'])
    assert borrowed['W_q'] is snapshot and not snapshot.is_deleted()
    for a in borrowed['W_R'].addressable_shards:
        np.testing.assert_allclose(a.data,expected[a.index],rtol=3e-12,atol=3e-12)
    for a in snapshot.addressable_shards:
        np.testing.assert_array_equal(a.data,raw[a.index])

    allocated_before=jax.local_devices()[0].memory_stats()
    owned=dict(W_q=put(raw,sh.W),V_q0=put(np.eye(n_mu),sh.V))
    original=owned['W_q']
    jax.block_until_ready(original)
    original_pointers=tuple(s.data.unsafe_buffer_pointer() for s in original.addressable_shards)
    transform=get_donated_kfft_kminor(mesh,grid,sh.W.spec,kind='ifftn',norm='ortho')
    analysis=transform.lower(original).compile().memory_analysis()
    ensure_W_R(owned,True,mesh,consume_W_q=True)
    jax.block_until_ready((owned['W_R'],owned['_W_q0_for_precond']))
    assert owned['W_q'] is None and original.is_deleted()
    assert analysis.alias_size_in_bytes>0
    pointer_reused=original_pointers==tuple(s.data.unsafe_buffer_pointer() for s in owned['W_R'].addressable_shards)
    # The CPU runtime may copy a donated allocation at its dispatch boundary.
    # The native GPU control additionally measures actual in-place residency.
    if jax.local_devices()[0].platform!='cpu':
        assert pointer_reused
    for a in owned['W_R'].addressable_shards:
        np.testing.assert_allclose(a.data,expected[a.index],rtol=3e-12,atol=3e-12)
    for a in owned['_W_q0_for_precond'].addressable_shards:
        np.testing.assert_array_equal(a.data,raw[:,:,0,0,0][a.index])
    allocated_after=jax.local_devices()[0].memory_stats()
    prepared=owned['W_R']
    # A body and its later Gamma head may borrow the same prepared operand.
    for include_w in (True,False,True):
        ensure_W_R(owned,include_w,mesh)
        assert owned['W_R'] is prepared
    free=zero_kernel_payload(owned)
    ensure_W_R(free,True,mesh)
    for name in ('W_R','V_q0','_W_q0_for_precond'):
        for a in free[name].addressable_shards:
            np.testing.assert_array_equal(a.data,0)
    assert owned['W_R'] is prepared

    def local_bytes(data):
        return sum(a.addressable_shards[0].data.nbytes for name in ('W_q','W_R','_W_q0_for_precond')
                   if (a:=data.get(name)) is not None)
    before,after=local_bytes(borrowed),local_bytes(owned)
    expected_saved=(np.prod(shape)-n_mu*n_mu)*16//mesh.size
    assert before-after==expected_saved
    return dict(borrowed_kernel_bytes_per_rank=before,owned_kernel_bytes_per_rank=after,
                saved_bytes_per_rank=before-after,alias_bytes_per_rank=analysis.alias_size_in_bytes,
                input_pointer_reused=pointer_reused,
                allocator_before_owned=allocated_before,allocator_after_owned=allocated_after)


def test_owned_kernel_preserves_values_borrowers_and_preconditioner():
    from ffi.fft import xla_reference
    from lxkit import memory
    memory.set_budget(2**30,platform='cpu')
    with xla_reference():
        for side in ((1,2) if len(jax.devices('cpu'))>=4 else (1,)):
            mesh=Mesh(np.asarray(jax.devices('cpu')[:side*side]).reshape(side,side),('x','y'))
            for grid in ((1,1,1),(3,3,1),(2,3,2)):
                check_kernel_residency(mesh,grid=grid)


# ==========================================================================
# Source: tests/test_ladder_physical_branches_cpu.py
# ==========================================================================
import numpy as np

import pytest



def theta(x):
    return x.conj() if x.shape[-2] == 1 else np.stack([x[..., 1, :].conj(), -x[..., 0, :].conj()], axis=-2)



def fixture(ns=2):
    rng = np.random.default_rng(931 + ns)
    nk, nmu = (3, 7)
    nc, nv = (3, 2) if ns == 1 else (2, 2)
    nb = nc + nv
    psi = np.empty((nk, nb, ns, nmu), complex)
    if ns == 1:
        psi[0, :, 0, :] = np.linalg.qr(rng.normal(size=(nmu, nb)))[0].T
    else:
        basis = []
        for _ in range(nb // 2):
            x = rng.normal(size=(ns, nmu)) + 1j * rng.normal(size=(ns, nmu))
            for old in basis:
                x -= np.vdot(old, x) * old
            x /= np.linalg.norm(x)
            basis.extend([x, theta(x)])
        psi[0] = np.array(basis)
    psi[1] = np.linalg.qr(rng.normal(size=(ns * nmu, nb)) + 1j * rng.normal(size=(ns * nmu, nb)))[0].T.reshape(nb, ns, nmu)
    psi[2] = theta(psi[1])
    ev = np.array([[-0.8, -0.8] if ns == 2 else [-0.8, -0.5], [-0.9, -0.6], [-0.9, -0.6]])
    ec = np.array([[0.6, 0.6] if ns == 2 else [0.4, 0.6, 0.9], [0.4, 0.7] if ns == 2 else [0.3, 0.6, 0.8], [0.4, 0.7] if ns == 2 else [0.3, 0.6, 0.8]])
    v = np.empty((nk, nmu, nmu), complex)
    for k in (0, 1):
        x = rng.normal(size=(nmu, nmu))
        if k:
            x = x + 1j * rng.normal(size=x.shape)
        v[k] = 0.06 * x @ x.conj().T / nmu
    v[2] = v[1].conj()
    return dict(ns=ns, nk=nk, nmu=nmu, nc=nc, nv=nv, psi_c=psi[:, nv:], psi_v=psi[:, :nv], eps_c=ec, eps_v=ev, V=v, W=0.18 * v, cell_volume=80.0)



def physical_fields(f, q):
    """Actual branch labels: R=(c,k+q;v,k), A=(v,k+q;c,k)."""
    nc, nv, nk = (f['nc'], f['nv'], f['nk'])
    cs, vs, ks = np.indices((nc, nv, nk)).reshape(3, -1)
    plus = (ks + q) % nk
    m = [f['psi_c'][plus, cs], f['psi_v'][plus, vs]]
    n = [f['psi_v'][ks, vs], f['psi_c'][ks, cs]]
    energies = [f['eps_c'][plus, cs] - f['eps_v'][ks, vs], f['eps_c'][ks, cs] - f['eps_v'][plus, vs]]
    vertices = [np.einsum('ism,ism->im', a.conj(), b) for a, b in zip(m, n)]
    return dict(m=m, n=n, delta=energies, F=vertices, k=ks)



def dense(f, q, *, direct=True, ring=True):
    """Literal four-orbital kernel for all four branch blocks, in c,v,k order."""
    p = physical_fields(f, q)
    count = len(p['k'])
    eta = np.diag(np.r_[np.ones(count), -np.ones(count)])
    F = np.vstack(p['F']) * np.sqrt((2 if f['ns'] == 1 else 1) / f['nk'])
    G = F @ f['V'][q] @ F.conj().T if ring else np.zeros((2 * count, 2 * count), complex)
    Wblocks = []
    transfer = (p['k'][:, None] - p['k'][None, :]) % f['nk']
    kernel = f['W'][transfer]
    for a in range(2):
        row = []
        for b in range(2):
            row.append(np.einsum('ism,jsm,ijmn,itn,jtn->ij', p['m'][a].conj(), p['m'][b], kernel, p['n'][a], p['n'][b].conj()) / f['nk'])
        Wblocks.append(row)
    direct_matrix = np.block(Wblocks) if direct else np.zeros_like(G)
    H = np.diag(np.r_[p['delta'][0], -p['delta'][1]]) + eta @ (G - direct_matrix)
    seed = eta @ F @ f['V'][q]
    readout = f['V'][q] @ F.conj().T
    return dict(H=H, seed=seed, readout=readout, eta=eta, fields=p, F=F, direct=direct_matrix)



def response(ref, z):
    return ref['readout'] @ np.linalg.solve(z * np.eye(len(ref['H'])) - ref['H'], ref['seed'])



def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), np.finfo(float).tiny))



def dyson(f, q, z):
    p = physical_fields(f, q)
    chi = np.zeros((f['nmu'], f['nmu']), complex)
    weight = (2 if f['ns'] == 1 else 1) / f['nk']
    for F, d, sign in zip(p['F'], p['delta'], (1, -1)):
        chi += weight * F.conj().T @ ((sign / (z - sign * d))[:, None] * F)
    V = f['V'][q]
    return np.linalg.solve(np.eye(f['nmu']) - V @ chi, V) - V



def head_fields(f):
    rng = np.random.default_rng(312)
    coordinates = rng.normal(size=(3, f['nmu']))
    r = np.einsum('kcsm,am,kvsm->akcv', f['psi_c'].conj(), coordinates, f['psi_v'])
    delta = f['eps_c'][:, :, None] - f['eps_v'][:, None, :]
    velocity = 1j * delta[None] * r
    d = (velocity / delta[None]).transpose(2, 3, 1, 0).reshape(-1, 3)
    pref = 2 / (f['cell_volume'] * f['nk'] * f['ns'])
    return (velocity, delta, d, pref)



def head_response(H, d, pref, z):
    B = np.vstack([d, d.conj()])
    C = np.hstack([d.conj().T, -d.T])
    return pref * C @ np.linalg.solve(z * np.eye(len(H)) - H, B)



def independent_pole_inverse_moment(H, d, pref, polarization):
    B = np.vstack([d, d.conj()]) @ polarization
    C = polarization @ np.hstack([d.conj().T, -d.T]) * pref
    energy, right = np.linalg.eig(H)
    left = np.linalg.inv(right)
    residues = C @ right * (left @ B)
    good = energy.real > 0
    return np.sum(residues[good] / energy[good] ** 2)




def _production_payload(f, mesh):
    import jax
    import jax.numpy as jnp
    from bse.bse_ring_comm import make_bse_shardings
    from bse.bse_preconditioner import compute_pair_amplitude
    from bse.bse_gmres import ensure_W_R
    sh = make_bse_shardings(mesh)
    p = int(mesh.shape['x'])
    nc, nv, mu = [((n+p-1)//p)*p for n in (f['nc'], f['nv'], f['nmu'])]
    pad = lambda x, n: np.pad(x, ((0, 0), (0, n-x.shape[1]), (0, 0), (0, mu-x.shape[-1])))
    put = lambda x, layout: jax.device_put(jnp.asarray(x), layout)
    c, v = pad(f['psi_c'], nc), pad(f['psi_v'], nv)
    V = np.pad(f['V'].transpose(1, 2, 0)[..., None, None],
               ((0, mu-f['nmu']), (0, mu-f['nmu']), (0, 0), (0, 0), (0, 0)))
    W = np.pad(f['W'].transpose(1, 2, 0)[..., None, None],
               ((0, mu-f['nmu']), (0, mu-f['nmu']), (0, 0), (0, 0), (0, 0)))
    data = dict(nkx=f['nk'], nky=1, nkz=1,
        psi_c_X=put(c, sh.psi_x), psi_c_Y=put(c, sh.psi_y),
        psi_v_X=put(v, sh.psi_x), psi_v_Y=put(v, sh.psi_y),
        eps_c=put(np.pad(f['eps_c'], ((0, 0), (0, nc-f['nc']))), sh.eps),
        eps_v=put(np.pad(f['eps_v'], ((0, 0), (0, nv-f['nv']))), sh.eps),
        V_q_full=put(V, sh.W), V_q0=put(V[..., 0, 0, 0], sh.V),
        W_q=put(W, sh.W), n_cond_pad=nc, n_val_pad=nv)
    data['M'] = jax.lax.with_sharding_constraint(
        compute_pair_amplitude(data['psi_c_X'], data['psi_v_X']), sh.M)
    ensure_W_R(data, True, mesh)
    return data, sh


def _materialize_physical(f, data, sh, mesh, q, include_w, apply=None):
    import jax
    import jax.numpy as jnp
    from bse.bse_w_exact import build_finite_q_data
    from bse.bse_ring_comm import build_bse_ring_matvec_full
    from bse.bse_gmres import ladder_matvec_operands
    nc, nv = int(data['n_cond_pad']), int(data['n_val_pad'])
    n = f['nc']*f['nv']*f['nk']
    trial = np.zeros((2, 2*n, nc, nv, f['nk']), complex)
    coordinates = np.indices((2, f['nc'], f['nv'], f['nk'])).reshape(4, -1)
    trial[tuple([coordinates[0], np.arange(2*n), *coordinates[1:]])] = 1
    dq = build_finite_q_data(data, (q, 0, 0), mesh, physical_branches=True)
    if apply is None:
        apply = build_bse_ring_matvec_full(mesh, f['nk'], 1, 1,
            include_W=include_w, physical_branches=True)
    out = np.asarray(apply(jax.device_put(jnp.asarray(trial), sh.X_full),
                           *ladder_matvec_operands(dq,include_W=include_w)))
    valid = np.zeros((nc, nv, f['nk']), bool)
    valid[:f['nc'], :f['nv']] = True
    np.testing.assert_array_equal(out[:, :, ~valid], 0)
    actual = out[:, :, :f['nc'], :f['nv']].transpose(0, 2, 3, 4, 1).reshape(2*n, 2*n)
    return actual, dq


def _assert_matched_production_vertices(f, data, sh, mesh, q, state):
    import jax
    import jax.numpy as jnp
    from bse.bse_ring_comm import (build_realspace_random_transition_generator,
        build_density_snapshot_operator)
    from bse.bse_w_exact import build_probe_rhs, _project_screening_actions
    nc, nv = int(data['n_cond_pad']), int(data['n_val_pad'])
    mu = int(data['V_q0'].shape[0])
    gen = build_realspace_random_transition_generator(mesh, f['nk'], 1, 1, nc, nv)
    snapshot = build_density_snapshot_operator(mesh, f['nk'], 1, 1, scatter_nu_on_y=True)
    rhs = np.asarray(build_probe_rhs(np.eye(mu), data, gen, sh))
    logical = rhs[:, :, :f['nc'], :f['nv']].transpose(0, 2, 3, 4, 1).reshape(
        len(state['H']), mu)
    spin = 2 if f['ns'] == 1 else 1
    np.testing.assert_allclose(logical[:, :f['nmu']], state['seed']/np.sqrt(spin),
                               rtol=2e-13, atol=3e-15)
    np.testing.assert_array_equal(logical[:, f['nmu']:], 0)
    z = .31+.42j
    solved = np.linalg.solve(z*np.eye(len(state['H']))-state['H'], logical)
    padded = np.zeros_like(rhs)
    padded[:, :, :f['nc'], :f['nv']] = solved.reshape(
        2, f['nc'], f['nv'], f['nk'], mu).transpose(0, 4, 1, 2, 3)
    projected = np.asarray(_project_screening_actions(
        {'value': jax.device_put(jnp.asarray(padded), sh.X_full)}, data, snapshot)['value'])
    np.testing.assert_allclose(projected[:f['nmu'], :f['nmu']], response(state, z),
                               rtol=3e-12, atol=3e-14)
    np.testing.assert_array_equal(projected[f['nmu']:], 0)
    np.testing.assert_array_equal(projected[:, f['nmu']:], 0)


def _check_physical_ring_blocks(ns, p):
    """Actual P1/P4 kernels match raw complex four-orbital algebra at every q."""
    import jax
    from jax.sharding import Mesh
    from unittest.mock import patch
    from bse.bse_ring_comm import build_bse_ring_matvec_full
    from ffi.fft import xla_reference
    jax.config.update('jax_enable_x64', True)
    devices = jax.devices('cpu')
    if len(devices) < p*p:
        pytest.fail('Run this regression with XLA_FLAGS=--xla_force_host_platform_device_count=4')
    mesh = Mesh(np.array(devices[:p*p]).reshape(p, p), ('x', 'y'))
    f = fixture(ns)
    with xla_reference(), patch('common.contract_bands.bands_gemm_ffi_enabled', lambda: False):
        data, sh = _production_payload(f, mesh)
        for include_w in (False, True):
            apply = build_bse_ring_matvec_full(mesh, f['nk'], 1, 1,
                include_W=include_w, physical_branches=True)
            for q in range(f['nk']):
                actual, dq = _materialize_physical(f, data, sh, mesh, q, include_w, apply)
                expected = dense(f, q, direct=include_w)
                np.testing.assert_allclose(actual, expected['H'], atol=3e-13, rtol=3e-12)
                state = dict(expected, H=actual)
                _assert_matched_production_vertices(f, dq, sh, mesh, q, state)
                for z in (.23j, .31+.42j):
                    np.testing.assert_allclose(response(state, z), response(expected, z), atol=3e-14, rtol=3e-12)
                    np.testing.assert_allclose(response(state, z), response(state, -z), atol=3e-14, rtol=3e-12)
                    if not include_w:
                        np.testing.assert_allclose(response(state, z), dyson(f, q, z), atol=3e-14, rtol=3e-12)
        if ns == 2 and p == 2:
            # Arbitrary Bloch phases, plus unitary mixing inside each Gamma
            # Kramers doublet, preserve the physical window without keeping
            # the canonical pair gauge. The response must not need that gauge.
            rng = np.random.default_rng(507)
            rotated = dict(f)
            for key in ('psi_c', 'psi_v'):
                value = f[key].copy()
                value *= np.exp(1j*rng.uniform(-2., 2., value.shape[:2]))[:, :, None, None]
                unitary = np.linalg.qr(rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))[0]
                value[0] = np.einsum('ab,bsm->asm', unitary, value[0])
                rotated[key] = value
            changed, sh = _production_payload(rotated, mesh)
            actual, dq = _materialize_physical(rotated, changed, sh, mesh, 1, True, apply)
            state = dict(dense(rotated, 1), H=actual)
            _assert_matched_production_vertices(rotated, dq, sh, mesh, 1, state)
            np.testing.assert_allclose(response(state, .31+.42j),
                response(dense(f, 1), .31+.42j), rtol=3e-12, atol=3e-14)


def _check_compiled_actions_and_head():
    """The executed P4 solve keeps branch phases through body and velocity readouts."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from unittest.mock import patch
    from bse.bse_ring_comm import (build_bse_ring_matvec_full,
        build_realspace_random_transition_generator, build_density_snapshot_operator)
    from bse.bse_gmres import ladder_matvec_operands, build_preconditioner_diagonal_sharded
    from bse.bse_w_exact import (apply_screening_resolvent_block, build_probe_rhs,
        _get_block_moment_actions, _project_screening_actions, build_finite_q_data)
    from bse.head_resolvent import (build_head_operator, build_head_dipole,
        solve_head_tensor, project_head_response, build_head_rhs)
    from common.chi_from_dipole import compute_S_omega_cv
    from ffi.fft import xla_reference
    jax.config.update('jax_enable_x64', True)
    devices = jax.devices('cpu')
    assert len(devices) >= 4
    mesh = Mesh(np.array(devices[:4]).reshape(2, 2), ('x', 'y'))
    f = fixture(2)
    with xla_reference(), patch('common.contract_bands.bands_gemm_ffi_enabled', lambda: False):
        data, sh = _production_payload(f, mesh)
        data.update(n_val=f['nv'], n_cond=f['nc'])
        apply = build_bse_ring_matvec_full(mesh, f['nk'], 1, 1,
            include_W=True, physical_branches=True)
        _, dq = _materialize_physical(f, data, sh, mesh, 1, True, apply)
        expected = dense(f, 1)
        diag = build_preconditioner_diagonal_sharded(dq, mesh, include_W=True, use_tda=False)
        mu = int(dq['V_q0'].shape[0])
        gen = build_realspace_random_transition_generator(mesh, f['nk'], 1, 1,
            int(data['n_cond_pad']), int(data['n_val_pad']))
        snapshot = build_density_snapshot_operator(mesh, f['nk'], 1, 1, scatter_nu_on_y=True)
        probe = np.eye(mu)
        z = .31+.42j
        value, residual, _, fields = apply_screening_resolvent_block(probe, z,
            dq, apply, diag, gen, snapshot, sh, max_iter=48, tol=1e-12,
            return_iters=True, operands_fn=ladder_matvec_operands, with_slope=True)
        assert float(np.max(residual)) < 2e-11
        R = np.linalg.inv(z*np.eye(len(expected['H']))-expected['H'])
        reference = response(expected, z)
        slope = -expected['readout']@R@R@expected['seed']/(2*z)
        for actual, target in ((value, reference), (fields['Wc_minus_z'], reference),
                               (fields['dWc_ds'], slope)):
            np.testing.assert_allclose(np.asarray(actual)[:f['nmu'], :f['nmu']], target,
                                       rtol=3e-10, atol=2e-13)
        rhs = build_probe_rhs(probe, dq, gen, sh)
        actions = _get_block_moment_actions(apply, sh, rhs.dtype, retain_branches=True)(
            rhs, ladder_matvec_operands(dq))
        moments = _project_screening_actions(actions, dq, snapshot)
        for j in range(4):
            target = expected['readout']@np.linalg.matrix_power(expected['H'], j)@expected['seed']/2
            np.testing.assert_allclose(np.asarray(moments[f'M{j}'])[:f['nmu'], :f['nmu']],
                                       target, rtol=2e-11, atol=3e-14)

        velocity, delta, d, pref = head_fields(f)
        d_pair = build_head_dipole(velocity, delta,
            n_cond_pad=int(data['n_cond_pad']), n_val_pad=int(data['n_val_pad']))
        points = np.array([0j, .23j, .31+.42j])
        for zero in (True, False):
            head_data = dict(data)
            if zero:
                head_data['V_q_full'] = jnp.zeros_like(data['V_q_full'])
                head_data['W_q'] = jnp.zeros_like(data['W_q'])
            head_data = build_finite_q_data(head_data, (0, 0, 0), mesh, physical_branches=True)
            operator = build_head_operator(mesh, head_data, include_w=True)
            result = solve_head_tensor(operator, head_data, d_pair, points,
                pref=pref, max_iter=48, tol=1e-12, delta_cvk=delta,
                with_slope=True, with_moments=True)
            assert np.max(result.resids) < 2e-11
            H = dense(f, 0, direct=not zero, ring=not zero)['H']
            target = np.array([head_response(H, d, pref, z) for z in points])
            np.testing.assert_allclose(result.xi, target, rtol=4e-10, atol=2e-12)
            if zero:
                independent = np.asarray(compute_S_omega_cv(velocity, delta,
                    f['cell_volume'], f['nk'], 1, f['ns'], points))
                np.testing.assert_allclose(result.xi, independent, rtol=4e-10, atol=2e-12)
            physical_rhs = build_head_rhs(d_pair, sh, physical_branches=True)
            applied = operator.matvec(physical_rhs, *operator.operands_fn(head_data))
            measured = np.asarray(project_head_response(d_pair, applied, pref=pref))
            B = np.vstack([d, d.conj()])
            C = pref*np.hstack([d.conj().T, -d.T])
            np.testing.assert_allclose(measured, C@H@B, rtol=2e-11, atol=3e-14)
            for index, point in enumerate(points):
                R = np.linalg.inv(point*np.eye(len(H))-H)
                expected_slope = C@R@R@R@B if point == 0 else -C@R@R@B/(2*point)
                np.testing.assert_allclose(result.d_xi_ds[index], expected_slope,
                                           rtol=8e-10, atol=3e-12)
                np.testing.assert_allclose(result.xi_minus_z[index], target[index],
                                           rtol=8e-10, atol=3e-12)
            for power in range(4):
                np.testing.assert_allclose(result.moments[f'M{power}'],
                    C@np.linalg.matrix_power(H,power)@B/2, rtol=2e-11, atol=3e-14)


def _check_internal_screened_head(ns, p):
    """Literal complete-grid W_G0 equals the shared exact diagonal at all Q."""
    import jax
    from jax.sharding import Mesh
    from unittest.mock import patch
    from bse.bse_ring_comm import build_bse_ring_matvec_full
    from bse.bse_gmres import build_preconditioner_diagonal_sharded
    from bse.bse_head import q0_head_diagonal
    from bse.head_resolvent import zero_kernel_payload
    from ffi.fft import xla_reference
    jax.config.update('jax_enable_x64',True)
    mesh=Mesh(np.array(jax.devices('cpu')[:p*p]).reshape(p,p),('x','y'))
    f=fixture(ns)
    whead=.6
    h=q0_head_diagonal(whead,f['cell_volume'],f['nk'])
    with xla_reference(),patch('common.contract_bands.bands_gemm_ffi_enabled',lambda:False):
        body,sh=_production_payload(f,mesh)
        exact=dict(body,q0_head='diagonal',q0_head_ry=h)
        # Complete orthonormal orbital grid: g0_mu=1 gives literal exact
        # overlaps. The independent full-orbital sums retain all four blocks.
        headed=dict(f,W=f['W'].copy())
        headed['W'][0]+=whead/f['cell_volume']*np.ones((f['nmu'],f['nmu']))
        rank1,_=_production_payload(headed,mesh)
        apply=build_bse_ring_matvec_full(mesh,f['nk'],1,1,include_W=True,physical_branches=True)
        rpa_apply=build_bse_ring_matvec_full(mesh,f['nk'],1,1,include_W=False,physical_branches=True)
        n=f['nc']*f['nv']*f['nk']
        correction=np.diag(np.r_[np.full(n,-h),np.full(n,h)])
        old_c=np.asarray(body['eps_c']).copy()
        old_v=np.asarray(body['eps_v']).copy()
        velocity,delta,_,_=head_fields(f)
        for q in range(f['nk']):
            before,_=_materialize_physical(f,body,sh,mesh,q,True,apply)
            after,dq=_materialize_physical(f,exact,sh,mesh,q,True,apply)
            full,_=_materialize_physical(headed,rank1,sh,mesh,q,True,apply)
            literal=dense(headed,q)['H']
            np.testing.assert_allclose(after-before,correction,atol=3e-14,rtol=3e-12)
            np.testing.assert_allclose(after,full,atol=3e-14,rtol=3e-12)
            np.testing.assert_allclose(after,literal,atol=3e-14,rtol=3e-12)
            diag=np.asarray(build_preconditioner_diagonal_sharded(
                dq,mesh,include_W=True,use_tda=False))[:,0,:f['nc'],:f['nv']].reshape(-1)
            np.testing.assert_allclose(diag,np.diag(after),atol=3e-14,rtol=3e-12)
            # Borrowing the SAME positive-head payload for a zero-direct
            # control must remove both W_R and its separate diagonal head.
            rpa_body,_=_materialize_physical(f,body,sh,mesh,q,False,rpa_apply)
            rpa_headed,rpa_data=_materialize_physical(f,exact,sh,mesh,q,False,rpa_apply)
            np.testing.assert_array_equal(rpa_headed,rpa_body)
            rpa_diag=np.asarray(build_preconditioner_diagonal_sharded(
                rpa_data,mesh,include_W=False,use_tda=False))[:,0,:f['nc'],:f['nv']].reshape(-1)
            np.testing.assert_allclose(rpa_diag,np.diag(rpa_body),atol=3e-14,rtol=3e-12)
        # Operator diagonals are corrected at operand assembly, not by
        # changing the physical mean-field gaps used by velocity dipoles.
        np.testing.assert_array_equal(np.asarray(exact['eps_c']),old_c)
        np.testing.assert_array_equal(np.asarray(exact['eps_v']),old_v)
        physical_delta=(np.asarray(exact['eps_c'])[:,:f['nc'],None]
                        -np.asarray(exact['eps_v'])[:,None,:f['nv']])
        np.testing.assert_array_equal(physical_delta,delta)
        # The supplied velocity is unchanged; dividing it by these actual
        # stored gaps therefore gives the same bare-DFT dipole.
        np.testing.assert_array_equal(velocity/physical_delta[None],velocity/delta[None])
        free=zero_kernel_payload(exact)
        assert free['q0_head_ry']==0 and exact['q0_head_ry']==h


def test_physical_internal_screened_head_matches_literal_all_blocks():
    """P1/P4, complex Ns1/Ns2, finite Q, padded bands/mu, unchanged dipole gaps."""
    import os
    from pathlib import Path
    import shlex
    import subprocess
    import sys
    root=Path(__file__).resolve().parents[2]
    env=dict(os.environ)
    flags=[f for f in shlex.split(env.get('XLA_FLAGS',''))
           if not f.startswith('--xla_force_host_platform_device_count')]
    env.update(XLA_FLAGS=' '.join(flags+['--xla_force_host_platform_device_count=4']),
               JAX_PLATFORMS='cpu',OPENBLAS_NUM_THREADS='1',
               PYTHONPATH=str(root/'src')+os.pathsep+env.get('PYTHONPATH',''))
    worker="""import runtime
import runpy,sys
ns=runpy.run_path(sys.argv[1])
for spin in (1,2):
    for mesh in (1,2):ns['_check_internal_screened_head'](spin,mesh)
print('INTERNAL_W_HEAD:12 all-block controls PASS')
"""
    result=subprocess.run([sys.executable,'-c',worker,str(Path(__file__).resolve())],
                          cwd=root,env=env,text=True,capture_output=True,timeout=120)
    assert result.returncode==0,result.stdout+result.stderr
    assert '12 all-block controls PASS' in result.stdout


def test_physical_density_and_head_oracles():
    """Run all five controls in a clean four-device CPU process, with no user setup."""
    import os
    from pathlib import Path
    import shlex
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    flags = [flag for flag in shlex.split(env.get("XLA_FLAGS", ""))
             if not flag.startswith("--xla_force_host_platform_device_count")]
    env["XLA_FLAGS"] = " ".join(flags + ["--xla_force_host_platform_device_count=4"])
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(root/"src") + os.pathsep + env.get("PYTHONPATH", "")
    worker = """import runtime
import runpy, sys
ns = runpy.run_path(sys.argv[1])
for spin in (1, 2):
    for mesh in (1, 2):
        ns['_check_physical_ring_blocks'](spin, mesh)
ns['_check_compiled_actions_and_head']()
print('PHYSICAL_R_A_ORACLES: all five controls PASS')
"""
    env["JAX_PLATFORMS"] = "cpu"
    result = subprocess.run([sys.executable, "-c", worker, str(Path(__file__).resolve())],
                            cwd=root, env=env, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'all five controls PASS' in result.stdout


# ==========================================================================
# Source: tests/test_ladder_probe_capacity.py
# ==========================================================================
import ast
import __future__
from pathlib import Path
from types import SimpleNamespace


def backend_namespace():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import lstsq_hessenberg_local
    ns = dict(jax=jax, jnp=jnp, np=np, NamedSharding=NamedSharding, P=P,
              lstsq_hessenberg_local=lstsq_hessenberg_local, _BLOCK_GMRES_CACHE={}, _PROBE_RHS_CACHE={}, _ARNOLDI_CACHE={},
              _PSI_KEYS=("psi_c_X", "psi_c_Y", "psi_v_X", "psi_v_Y"),
              LADDER_DEFLATION_ARNOLDI=6)
    selected = {
        "bse_gmres.py": {"_apply_shifted_matvec", "_gmres_solve_core",
                         "apply_spectral_deflation", "_get_deflation_arnoldi",
                         "harvest_spectral_deflation"},
        "bse_w_exact.py": {"_resolvent_response_actions", "_get_block_gmres_solver",
            "_bind_tol", "_get_probe_rhs_program", "_moment_response_actions",
            "_get_block_moment_actions"},
        "w_ladder.py": {"_identity_probe_blocks", "_probe_scaling_bytes", "_plan_probe_chunk"},
    }
    for name, names in selected.items():
        path = Path(__file__).parents[2] / "src/bse" / name
        tree = ast.parse(path.read_text())
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec",
                     flags=__future__.annotations.compiler_flag), ns)
    return ns


def fixture__ladder_probe_capacity(mesh, ns, *, band_factor=2):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nc, nv, nk, nlog = band_factor*px, band_factor*py, 1, 17
    n = ((nlog + px*py-1)//(px*py))*(px*py)
    pair = nc*nv*nk
    sh = SimpleNamespace(X=NamedSharding(mesh, P(None, "x", "y", None)),
        X_full=NamedSharding(mesh, P(None, None, "x", "y", None)),
        S=NamedSharding(mesh, P(None, "y", None)),
        S_k0=NamedSharding(mesh, P(None, "y")), V=NamedSharding(mesh, P("x", "y")),
        psi_x=NamedSharding(mesh, P(None, None, None, "x")),
        psi_y=NamedSharding(mesh, P(None, None, None, "y")))
    put = lambda value, layout: device_put_process_local(np.asarray(value), layout)
    rng = np.random.default_rng(47)
    vertex = rng.normal(size=(pair, n))*0.015
    vertex[:, nlog:] = 0
    v = np.diag(np.r_[np.linspace(0.4, 0.8, nlog), np.zeros(n-nlog)])
    ring = vertex @ v @ vertex.T
    a = np.diag(np.linspace(1.4, 2.8, pair)) + ring
    h = np.block([[a, ring], [-ring, -a]]).astype(np.complex128)
    psi_c, psi_v = np.zeros((nk, nc, 1, n), np.complex128), np.zeros((nk, nv, 1, n), np.complex128)
    data = dict(n_cond_pad=nc, n_val_pad=nv, nkx=1, nky=1, nkz=1,
        psi_c_X=put(psi_c, sh.psi_x), psi_v_X=put(psi_v, sh.psi_x),
        psi_c_Y=put(psi_c, sh.psi_y), psi_v_Y=put(psi_v, sh.psi_y), V_q0=put(v, sh.V))

    @jax.jit
    def gen(g, _pc, _pv, bare):
        return (g[:, :, 0] @ bare.T @ jnp.asarray(vertex).T).reshape(g.shape[0], nc, nv, nk)

    @jax.jit
    def snapshot(value, _pc, _pv, bare):
        result = bare @ jnp.asarray(vertex).T @ value.reshape(value.shape[0], pair).T
        return jax.lax.with_sharding_constraint(result, sh.V)

    @jax.jit
    def matvec(value, matrix):
        b = value.shape[1]
        columns = jnp.moveaxis(value, 1, 0).reshape(b, 2*pair).T
        answer = (matrix @ columns).T.reshape(b, 2, nc, nv, nk)
        return jax.lax.with_sharding_constraint(jnp.moveaxis(answer, 0, 1), sh.X_full)

    context = dict(data=data, sh=sh, mesh=mesh, gen=gen, snapshot=snapshot,
        matvec=matvec, operands=(put(h, NamedSharding(mesh, P())),),
        diag=put(np.diag(h).reshape(2, 1, nc, nv, nk), sh.X_full),
        snapshot_v=None, deflation_rank=0, max_iter=48, tol=1e-11,
        with_slope=True, with_moments=True, moment_actions=None, z_outer=True, nz=2)
    context["moment_actions"] = ns["_get_block_moment_actions"](matvec, sh, jnp.complex128)
    return context, nlog, n, h, vertex, v


def evaluate(context, ns, nlog, n, chunk):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from common.collectives import device_put_process_local, gather_to_host
    data, sh = context["data"], context["sh"]
    seed = ns["_get_probe_rhs_program"](context["gen"], sh, 1)
    solve = ns["_get_block_gmres_solver"](context["matvec"], sh, 48, 1e-11,
                                         jnp.complex128, with_slope=context["with_slope"])
    result = np.zeros((n, n), np.complex128)
    slope = result.copy() if context["with_slope"] else None
    for start, real, probes in ns["_identity_probe_blocks"](nlog, n, chunk):
        rhs = seed(device_put_process_local(probes, sh.S_k0),
                   data["psi_c_X"], data["psi_v_X"], data["V_q0"])
        solved = solve(rhs, context["diag"], jnp.asarray(0.25j), context["operands"])
        value, residual, _iterations = solved[:3]
        assert float(np.max(gather_to_host(residual))) < 2e-10
        actions = [(result, value)]
        if slope is not None:
            actions.append((slope, solved[3]["dWc_ds"]))
        for target, action in actions:
            tile = context["snapshot"](action, data["psi_c_Y"], data["psi_v_Y"], data["V_q0"])
            target[:, start:start+real] = np.asarray(gather_to_host(tile))[:, :real]
    return result, slope


def run_capacity_gate(mesh, *, with_slope=True, band_factor=2):
    import jax
    import numpy as np
    from lxkit import memory
    from unittest.mock import patch
    jax.config.update("jax_enable_x64", True)
    ns = backend_namespace()
    context, nlog, n, h, vertex, v = fixture__ladder_probe_capacity(mesh, ns, band_factor=band_factor)
    context["with_slope"] = context["with_moments"] = bool(with_slope)
    plan = ns["_plan_probe_chunk"]
    prices = []
    with patch.object(memory, "book", lambda price, **kw: prices.append(price.bytes())):
        memory.set_budget(1 << 30)
        full = plan(context, None, n_pad=n, carry_bytes=10000, stack_bytes=12000)
        assert full == n
        full_price = prices[-1]
        floor = plan(context, int(mesh.shape["y"]), n_pad=n, carry_bytes=10000, stack_bytes=12000)
        floor_price = prices[-1]
        room = int((full_price+floor_price)//2)
        used = int(memory.run()["budget"]-memory.room(bucketed=False))
        memory.set_budget(used+room)
        room_reads, read_room = [], memory.room
        def metered_room(**kwargs):
            value = read_room(**kwargs)
            room_reads.append(value)
            return value
        with patch.object(memory, "room", metered_room):
            chosen = plan(context, None, n_pad=n, carry_bytes=10000, stack_bytes=12000)
        actual_room = room_reads[-1]
        assert int(mesh.shape["y"]) <= chosen < n
        assert chosen % int(mesh.shape["y"]) == 0
        assert prices[-1] <= actual_room
        reduced_price = prices[-1]
        assert plan(context, n, n_pad=n, carry_bytes=10000, stack_bytes=12000) == n
        assert prices[-1] > actual_room  # explicit requests are honored, not silently clipped
    value, derivative = evaluate(context, ns, nlog, n, chosen)
    full_value, full_derivative = evaluate(context, ns, nlog, n, full)
    seed = np.vstack([vertex @ v, -vertex @ v])
    readout = np.hstack([v @ vertex.T, v @ vertex.T])
    r = np.linalg.inv(0.25j*np.eye(h.shape[0])-h)
    np.testing.assert_allclose(value, readout @ r @ seed, atol=2e-12, rtol=2e-10)
    np.testing.assert_allclose(value, full_value, atol=2e-12, rtol=2e-10)
    if derivative is not None:
        np.testing.assert_allclose(derivative, -readout @ r @ r @ seed/(0.5j), atol=2e-12, rtol=2e-10)
        np.testing.assert_allclose(derivative, full_derivative, atol=2e-12, rtol=2e-10)
    assert np.all(value[nlog:] == 0) and np.all(value[:, nlog:] == 0)
    return dict(mesh=list(mesh.devices.shape), logical=nlog, padded=n, chunk=chosen,
                full_price=full_price, reduced_price=reduced_price, room=actual_room,
                max_value_error=float(np.max(np.abs(value-readout @ r @ seed))))


def test_compiled_probe_budget_and_tail_parity():
    import jax
    import numpy as np
    from jax.sharding import Mesh
    for side in (1, 2, 3):
        if len(jax.devices("cpu")) >= side*side:
            result = run_capacity_gate(Mesh(np.asarray(jax.devices("cpu")[:side*side]).reshape(side, side), ("x", "y")))
            assert result["reduced_price"] < result["full_price"]


def test_large_default_proposal_is_bounded_without_constructing_large_arrays():
    from runtime.tiles import tile_units
    ns = backend_namespace()
    data = dict(n_cond_pad=20000, n_val_pad=100, nkx=10, nky=10, nkz=5,
        V_q0=SimpleNamespace(shape=(10000, 10000)),
        psi_c_X=SimpleNamespace(shape=(500, 20000, 2, 10000)))
    for side in (1, 2, 3, 8):
        mesh = SimpleNamespace(shape={"x": side, "y": side}, size=side*side)
        per_probe = ns["_probe_scaling_bytes"](data, mesh)
        units = tile_units(per_probe*side, (10000+side-1)//side)
        assert units*side < 10000


def test_value_only_probe_budget_and_math():
    import jax
    import numpy as np
    from jax.sharding import Mesh
    side = 2 if len(jax.devices("cpu")) >= 4 else 1
    mesh = Mesh(np.asarray(jax.devices("cpu")[:side*side]).reshape(side, side), ("x", "y"))
    assert run_capacity_gate(mesh, with_slope=False, band_factor=4)["max_value_error"] < 2e-12


def test_shared_arnoldi_harvest_ritz_and_deflated_solve():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh
    from common.collectives import gather_to_host
    jax.config.update("jax_enable_x64", True)
    ns = backend_namespace()
    mesh = Mesh(np.asarray(jax.devices("cpu")[:1]).reshape(1, 1), ("x", "y"))
    context, _nlog, n, h, _vertex, _v = fixture__ladder_probe_capacity(mesh, ns)
    probes = np.zeros((1, n))
    probes[0, 0] = 1
    data, sh = context["data"], context["sh"]
    from common.collectives import device_put_process_local
    rhs = ns["_get_probe_rhs_program"](context["gen"], sh, 1)(
        device_put_process_local(probes, sh.S_k0), data["psi_c_X"], data["psi_v_X"], data["V_q0"])
    args = (context["matvec"], context["diag"], 0.25j, context["operands"], rhs)
    deflation, ritz = ns["harvest_spectral_deflation"](*args, n_arnoldi=6, rank=2)
    program = ns["_get_deflation_arnoldi"](context["matvec"], rhs, n_arnoldi=6)
    assert program is ns["_get_deflation_arnoldi"](context["matvec"], rhs, n_arnoldi=6)
    vectors, hessenberg = program(rhs, context["diag"], jnp.asarray(0.25j), context["operands"])
    hm = np.asarray(gather_to_host(hessenberg))[:6, :6]
    np.testing.assert_allclose(np.sort_complex(ritz), np.sort_complex(np.linalg.eigvals(hm)), atol=1e-14)
    solve = ns["_get_block_gmres_solver"](context["matvec"], sh, 48, 1e-11, jnp.complex128)
    result, residual, _ = solve(rhs, context["diag"], jnp.asarray(0.25j), context["operands"], deflation)
    dense = np.linalg.solve(0.25j*np.eye(len(h))-h, np.asarray(gather_to_host(rhs)).reshape(len(h), 1))
    expected = dense.reshape(2, 1, *context["diag"].shape[-3:]).sum(axis=0)
    np.testing.assert_allclose(gather_to_host(result), expected, atol=2e-12, rtol=2e-10)
    assert np.max(gather_to_host(residual)) < 2e-10
    from lxkit import memory
    memory.set_budget(1 << 30)
    context["deflation_rank"] = 2
    assert ns["_plan_probe_chunk"](context, 1, n_pad=n, carry_bytes=10000, stack_bytes=12000) == 1


# ==========================================================================
# Source: tests/test_ladder_progress_cpu.py
# ==========================================================================
import numpy as np

from bse.w_ladder import ResolventProgress


def test_progress_lines_count_blocks_and_estimate_time_left():
    ticks = iter([0.0, 30.0, 40.0, 50.0, 60.0])      # first block carries a 30 s compile
    lines = []
    p = ResolventProgress(label="ladder W (w_bse)", nz=1, nq=2, n_logical=10, tol=1e-6,
                          max_iter=300, clock=lambda: next(ticks), emit=lines.append)
    it, res = np.array([12, 14, 13, 9, 9]), np.array([3e-7, 9e-7, 1e-7, 2e-7, 5e-7])
    p.update(0, 0, 0, 5, it, res, chunk=5)
    assert p.total == 4                                # 1 z x 2 q x ceil(10/5) blocks
    assert "z 1/1, q 1/2, block 1/2 (5 columns)" in lines[0]
    assert "mean 11.4 max 14/300" in lines[0] and "9.00e-07" in lines[0]
    assert "block 30.0 s; done 1/4 in 30 s, ~90 s left" in lines[0]
    p.update(0, 0, 5, 5, it, res, chunk=5)
    assert "block 2/2" in lines[1] and "~20 s left" in lines[1]   # 10 s per later block
    p.update(0, 1, 0, 5, it, res, chunk=5)
    last = p.update(0, 1, 5, 3, it, res, chunk=5)      # a short final block: 3 live columns
    assert "q 2/2, block 2/2 (3 columns)" in last and "done 4/4 in 60 s" in last
    assert "left" not in last
    assert "max 14/300" in last and "mean 13.0" in last


# ==========================================================================
# Source: tests/test_w_ladder_probes.py
# ==========================================================================
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def _host_probe_builder(numpy=np):
    # Importing w_ladder starts the native/JAX runtime. Extract its pure NumPy
    # producer so this host-memory regression also runs before an allocation.
    source = Path(__file__).parents[2] / "src/bse/w_ladder.py"
    tree = ast.parse(source.read_text())
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name == "_identity_probe_blocks")
    namespace = {"np": numpy}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[function.name]


def test_identity_probe_chunks_match_dense_columns_and_zero_tail():
    build = _host_probe_builder()
    # Includes P4/P9-compatible padding, a one-row tail, and full-width probes.
    for logical, padded, chunk in ((7, 8, 2), (17, 18, 3), (9, 12, 4),
                                   (7, 8, 8), (8, 8, 2)):
        dense = np.eye(padded, dtype=np.float64)
        for c0, n_real, probes in build(logical, padded, chunk):
            expected = np.zeros((chunk, padded), dtype=np.float64)
            expected[:n_real] = dense[c0:c0 + n_real]
            np.testing.assert_array_equal(probes, expected)
            assert probes.dtype == np.float64
        # The q/z sweep needs a fresh iterable for each repeated visit.
        assert sum(n for _, n, _ in build(logical, padded, chunk)) == logical


def test_large_probe_stream_never_allocates_dense_identity_or_all_chunks():
    allocations = []

    def zeros(shape, *, dtype):
        assert shape == (64, 10048)
        allocations.append(shape)
        return np.zeros(shape, dtype=dtype)

    def eye(*_args, **_kwargs):
        raise AssertionError("A dense host identity defeats probe chunking")

    build = _host_probe_builder(SimpleNamespace(zeros=zeros, arange=np.arange,
                                               float64=np.float64, eye=eye))
    blocks = build(10000, 10048, 64)
    assert not allocations
    for block_number in range(2):
        c0, n_real, probes = next(blocks)
        assert len(allocations) == block_number + 1
        assert (c0, n_real) == (block_number * 64, 64)
        assert probes.nbytes == 64 * 10048 * 8
        assert np.count_nonzero(probes) == n_real


# ==========================================================================
# Subprocess / CLI entry points
# ==========================================================================

# From tests/test_ladder_head_cache_cpu.py and tests/test_ladder_probe_capacity.py
if __name__ == '__main__':
    if '--controls' in sys.argv:
        _controls()
    else:
        import json
        import runtime
        stack = runtime.initialize_communicator_stack()
        from common.gpu_utils import resolve_device_budget_gb
        resolve_device_budget_gb()
        import jax
        summary = run_capacity_gate(stack.mesh)
        print(f"r{jax.process_index()} LADDER_PROBE_CAPACITY PASS " + json.dumps(summary), flush=True)
        runtime.finalize_process(0)
