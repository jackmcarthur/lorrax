"""Consolidated LORRAX test suite: ``tests/unit/test_unit_distrib_la_probes.py``.

Covers: test_checked_face_probes_cpu, test_checked_probe_layout_cpu, test_eigh_bounded_column_permutation_cpu.
"""

# ==========================================================================
# Source: tests/test_checked_face_probes_cpu.py
# ==========================================================================
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
os.environ.setdefault('XLA_FLAGS','--xla_force_host_platform_device_count=144')
import math,re
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
from distrib_la import _result_check as R


def mesh_for(side):
    if len(jax.devices())<side*side:pytest.skip('requires virtual square mesh')
    return Mesh(np.array(jax.devices()[:side*side]).reshape(side,side),('x','y'))


def test_skinny_product_normal_adjoint_broadcast_and_refusals():
    jax.config.update('jax_enable_x64',True);rng=np.random.default_rng(81)
    for side in (2,3,12):
        mesh=mesh_for(side);n,m=side*5,side*7
        for dtype in (np.float64,np.complex128):
            a=rng.normal(size=(2,n,m)).astype(dtype)
            if dtype==np.complex128:a+=1j*rng.normal(size=a.shape)
            for adjoint in (False,True):
                for batched in (False,True):
                    shape=((2,)if batched else())+((n if adjoint else m),8)
                    p=rng.normal(size=shape).astype(dtype)
                    if dtype==np.complex128:p+=1j*rng.normal(size=shape)
                    fn=jax.jit(lambda a,p:R._face_probe_product(a,p,mesh=mesh,adjoint=adjoint))
                    got=fn(a,p);want=(np.swapaxes(a.conj(),-1,-2)if adjoint else a)@p
                    np.testing.assert_allclose(np.asarray(got),want,rtol=2e-14,atol=2e-14)
                    assert got.sharding.is_equivalent_to(NamedSharding(mesh,P(None,'y'if adjoint else'x',None)),3)
        with pytest.raises(ValueError,match='contracted'):
            R._face_probe_product(jnp.ones((n,m)),jnp.ones((m+1,8)),mesh=mesh)
        with pytest.raises(ValueError):
            R._face_probe_product(jnp.ones((2,n,m)),jnp.ones((3,m,8)),mesh=mesh)


def test_eigh_cut_and_solve_checks_keep_independent_equations():
    jax.config.update('jax_enable_x64',True);rng=np.random.default_rng(92)
    for side in (2,3,12):
        mesh=mesh_for(side);n=side*5;nrhs=side*3
        for dtype in (np.float64,np.complex128):
            q=rng.normal(size=(n,n)).astype(dtype)
            if dtype==np.complex128:q+=1j*rng.normal(size=q.shape)
            q=np.linalg.qr(q)[0];w=np.linspace(-.3,1.5,n);a=(q*w)@q.conj().T
            bad=q.copy();bad[:,0]*=1.3
            for cut in (None,.2):
                fn=jax.jit(lambda a,w,q:R.eigh_errors(a,w,q,mesh=mesh,cut=cut))
                good=np.asarray(fn(a,w,q));assert np.max(good)<R.accept(n,dtype)
                damaged=np.asarray(fn(a,w,bad))
                assert (np.max(damaged)>R.accept(n,dtype))if cut is None else(np.max(damaged)<R.accept(n,dtype))
            aa=np.eye(n)+.01*rng.normal(size=(2,n,n)).astype(dtype)
            xx=rng.normal(size=(2,n,nrhs)).astype(dtype)
            if dtype==np.complex128:aa+=.01j*rng.normal(size=aa.shape);xx+=1j*rng.normal(size=xx.shape)
            bb=aa@xx
            fn=jax.jit(lambda a,b,x:R.solve_errors((*R.matrix_sketch(a,mesh),*R.rhs_sketch(b,mesh)),x,mesh))
            np.testing.assert_array_less(np.asarray(fn(aa,bb,xx)),R.accept(n,dtype))
            broken=xx.copy();broken[:,0,0]+=.2
            got=float(np.asarray(fn(aa,bb,broken))[0])
            probes=np.asarray(R.probes(n,dtype,salt=1));ahw=np.swapaxes(aa.conj(),-1,-2)@probes
            whb=probes.conj().T@bb;projected=np.swapaxes(ahw.conj(),-1,-2)@broken-whb
            fro=lambda v:np.sqrt(np.sum(np.abs(v)**2,axis=(-2,-1)))
            expected=np.max(fro(projected)/(np.sqrt(8)*(fro(aa)*fro(broken)+fro(bb))))
            np.testing.assert_allclose(got,expected,rtol=2e-13,atol=2e-15)
            assert got>R.accept(n,dtype)


def test_large_checker_hlo_keeps_matrix_faces_and_owned_reductions():
    jax.config.update('jax_enable_x64',True)
    for side in (2,3,12):
        mesh=mesh_for(side);n=49164 if side==12 else side*257;nrhs=side*13
        for dtype in (jnp.float64,jnp.complex128):
            face=NamedSharding(mesh,P(None,'x','y'));rep=NamedSharding(mesh,P())
            aa=jax.ShapeDtypeStruct((2,n,n),dtype,sharding=face);xx=jax.ShapeDtypeStruct((2,n,nrhs),dtype,sharding=face);w=jax.ShapeDtypeStruct((2,n),jnp.float64,sharding=rep)
            fn=jax.jit(lambda a,w,q,b,x:(R.eigh_errors(a,w,q,mesh=mesh,cut=.1),R.solve_errors((*R.matrix_sketch(a,mesh),*R.rhs_sketch(b,mesh)),x,mesh)))
            text=fn.lower(aa,w,aa,xx,xx).compile().as_text();bound=2*(n//side)**2
            for line in text.splitlines():
                m=re.match(r'\s*(?:ROOT )?%\S+ = (?:f64|c128)\[([0-9,]*)\]',line)
                if m:assert (math.prod(map(int,m[1].split(',')))if m[1]else 1)<=bound,line
                if side>2 and re.search(r' all-reduce(?:-start)?\(',line):
                    assert not re.search(r'(?:f64|c128)\[',line),line


# ==========================================================================
# Source: tests/test_checked_probe_layout_cpu.py
# ==========================================================================
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_FLAGS', '--xla_force_host_platform_device_count=144')
import math
import re

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from distrib_la import _result_check as R
from lxkit.collectives import slab_bytes


def mesh_for__checked_probe_layout(px, py):
    if len(jax.devices()) < px*py:
        pytest.skip('requires virtual mesh')
    return Mesh(np.array(jax.devices()[:px*py]).reshape(px, py), ('x', 'y'))


def test_probe_handoffs_exact_bits_rectangles_batches_and_multiple_slabs():
    jax.config.update('jax_enable_x64', True)
    for px, py, n in ((2, 2, 14), (3, 3, 21), (8, 10, 80), (12, 12, 84),
                      (2, 2, 49164)):
        mesh = mesh_for__checked_probe_layout(px, py)
        for dtype in (np.float64, np.complex128):
            for batch in ((), (2,)):
                shape = batch+(n, 8)
                values = np.arange(math.prod(shape), dtype=np.float64).reshape(shape)
                host = np.sin(.017*values).astype(dtype)
                if dtype == np.complex128:
                    host += 1j*np.cos(.019*values)
                host.reshape(-1)[0] = -0.
                for source, target in (('x', 'y'), ('y', 'x')):
                    spec = (None,)*len(batch)
                    src = NamedSharding(mesh, P(*spec, source, None))
                    dst = NamedSharding(mesh, P(*spec, target, None))
                    call = jax.jit(lambda v: R._probe_rows(v, mesh=mesh, source=source, target=target),
                                   in_shardings=src, out_shardings=dst)
                    got = call(host)
                    assert got.sharding.is_equivalent_to(dst, len(shape))
                    actual = np.asarray(got)
                    np.testing.assert_array_equal(actual, host)
                    # Exact one-owner addition can canonicalize signed zero.
                    nonzero = host != 0
                    np.testing.assert_array_equal(actual[nonzero].view(np.uint64),
                                                  host[nonzero].view(np.uint64))


def test_full_eigh_and_lu_hlo_have_no_implicit_probe_permutations():
    jax.config.update('jax_enable_x64', True)
    for side in (2, 3, 12):
        mesh = mesh_for__checked_probe_layout(side, side)
        n = 49164 if side == 12 else side*257
        face = NamedSharding(mesh, P(None, 'x', 'y'))
        rep = NamedSharding(mesh, P())
        for dtype in (jnp.float64, jnp.complex128):
            aa = jax.ShapeDtypeStruct((2, n, n), dtype, sharding=face)
            xx = jax.ShapeDtypeStruct((2, n, side*13), dtype, sharding=face)
            w = jax.ShapeDtypeStruct((2, n), jnp.float64, sharding=rep)
            fn = jax.jit(lambda a,w,q,b,x: (
                R.eigh_errors(a,w,q,mesh=mesh,cut=.1),
                R.solve_errors((*R.matrix_sketch(a,mesh), *R.rhs_sketch(b,mesh)),x,mesh)))
            text = fn.lower(aa,w,aa,xx,xx).compile().as_text()
            assert 'collective-permute' not in text
            assert re.search(r' all-gather(?:-start)?\(', text)
            face_bound = 2*(n//side)**2
            for line in text.splitlines():
                m = re.match(r'\s*(?:ROOT )?%\S+ = (?:f64|c128)\[([\d,]*)\]', line)
                if m:
                    assert math.prod(int(d) for d in m[1].split(',') if d) <= face_bound, line
            # Probe-only transport cannot hide a replicated matrix or an
            # unbounded batch*N*8 bank. Compile the actual helper separately.
            rows = NamedSharding(mesh, P(None,'x',None))
            cols = NamedSharding(mesh, P(None,'y',None))
            vv = jax.ShapeDtypeStruct((2,n,8),dtype,sharding=rows)
            move = jax.jit(lambda v:R._probe_rows(v,mesh=mesh,source='x',target='y'),
                           in_shardings=rows,out_shardings=cols).lower(vv).compile()
            mt = move.as_text()
            assert 'collective-permute' not in mt
            gathered = []
            for line in mt.splitlines():
                m = re.match(r'\s*(?:ROOT )?%\S+ = (?:f64|c128)\[([\d,]*)\]',line)
                if m:
                    size = math.prod(int(d) for d in m[1].split(',') if d)*np.dtype(dtype).itemsize
                    assert size <= max(slab_bytes(), 2*(n//side)*8*np.dtype(dtype).itemsize),line
                    if re.search(r' all-gather(?:-start)?\(',line):
                        gathered.append(size)
            if side > 2:
                assert gathered and max(gathered) <= slab_bytes()


# ==========================================================================
# Source: tests/test_eigh_bounded_column_permutation_cpu.py
# ==========================================================================
import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('XLA_FLAGS', '--xla_force_host_platform_device_count=144')
import math
import re
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from distrib_la._result_check import deflate_zero_rows, eigh_layout


def _program(side):
    count=side*side
    if len(jax.devices())<count:pytest.skip(f'needs {count} virtual CPU devices')
    mesh=Mesh(np.array(jax.devices()[:count]).reshape(side,side),('x','y'))
    face=lambda nd:NamedSharding(mesh,P(*((None,)*(nd-2)),'x','y'))
    def provider(a):
        # Exact diagonal eigensolver, generating only the owned eigenvector tile.
        # It receives the real wrapper's sentinel-modified runtime operand.
        diagonal=jnp.real(jnp.diagonal(a,axis1=-2,axis2=-1))
        order=jnp.argsort(diagonal,axis=-1,stable=True)
        values=jnp.take_along_axis(diagonal,order,axis=-1)
        n=a.shape[-1];width=n//side
        @jax.shard_map(mesh=mesh,in_specs=P(),out_specs=face(a.ndim).spec,check_vma=False)
        def columns(indices):
            rows=jax.lax.axis_index('x')*width+jnp.arange(width)
            chosen=jax.lax.dynamic_slice_in_dim(indices,jax.lax.axis_index('y')*width,width,axis=-1)
            phase=(jnp.exp(.13j*chosen) if jnp.issubdtype(a.dtype,jnp.complexfloating)
                   else jnp.where(chosen%2, -1., 1.))
            return (rows[:,None]==chosen[...,None,:])*phase[...,None,:]
        return values,columns(order).astype(a.dtype)
    def build(nd):
        sh=face(nd)
        return jax.jit(deflate_zero_rows(provider,constrain=eigh_layout(mesh,nd),mesh=mesh),
                       in_shardings=sh,out_shardings=(NamedSharding(mesh,P()),sh))
    return mesh,build


def _reference(diagonal,dtype=complex):
    n=diagonal.shape[-1]
    outw=[];outq=[]
    for d in diagonal.reshape(-1,n):
        bound=max(float(np.max(np.abs(d))),1e-300)
        if not np.any(d):bound=1.
        transformed=np.where(d==0,-2*bound*(1+np.arange(n)/n),d)
        first=np.argsort(transformed,kind='stable')
        restored=np.where(transformed[first]<-1.5*bound,0,transformed[first])
        order=np.argsort(restored,kind='stable')
        source=first[order]
        phase=np.exp(.13j*source) if np.issubdtype(np.dtype(dtype),np.complexfloating) else np.where(source%2,-1.,1.)
        outw.append(restored[order]);outq.append(np.eye(n,dtype=dtype)[:,source]*phase[None,:])
    return np.array(outw).reshape(diagonal.shape),np.array(outq).reshape(diagonal.shape+(n,))


def test_negative_and_roundoff_spectrum_with_dead_rows_and_repeated_values():
    jax.config.update('jax_enable_x64',True)
    for side in (2,3,12):
        mesh,build=_program(side);n=side*5  # Prime local tile; crosses arbitrary owners.
        # -1e-12 is a genuine small negative eigenvalue above 100*eps*1.4 (~3e-14),
        # whereas -1e-18 roundoff noise is intentionally deflated to 0 (checked below).
        d=np.linspace(.2,1.4,n);d[1]=-.25;d[3]=-1e-12;d[-2:]=0;d[0]=d[2]
        for dtype in (np.float64,np.complex128):
            for diagonal in (d,np.stack((d,np.roll(d,3),np.zeros_like(d)))):
                a=diagonal[...,None,:]*np.eye(n)
                call=build(a.ndim);w,q=map(np.asarray,call(a.astype(dtype)))
                rw,rq=_reference(diagonal,dtype)
                np.testing.assert_allclose(w,rw,rtol=0,atol=0)
                np.testing.assert_allclose(q,rq,rtol=0,atol=2e-16)
                np.testing.assert_allclose(a@q,q*w[...,None,:],rtol=0,atol=2e-16)
                np.testing.assert_allclose(np.swapaxes(q.conj(),-1,-2)@q,np.broadcast_to(np.eye(n),q.shape),rtol=0,atol=3e-16)
        # Verify Wave 31.8 relative-norm deflation zeroes -1e-18 roundoff noise beside 1.4.
        d_noise=d.copy();d_noise[3]=-1e-18
        w_noise,_=map(np.asarray,build(2)((d_noise[None,:]*np.eye(n)).astype(np.complex128)))
        assert int(np.sum(w_noise==0.0))==3


def test_reorder_hlo_keeps_both_column_directions_in_local_faces():
    jax.config.update('jax_enable_x64',True)
    for side in (2,3,12):
        _,build=_program(side);n=49164 if side==12 else side*257
        # Actual wrapper and dynamic diagonal provider, no matrix allocation.
        for batch in ((),(2,)):
            shape=batch+(n,n);exe=build(len(shape)).lower(jax.ShapeDtypeStruct(shape,jnp.complex128)).compile()
            text=exe.as_text();local=math.prod(batch or (1,))*(n//side)**2
            linear=math.prod(batch or (1,))*n
            sizes=[]
            for line in text.splitlines():
                m=re.match(r'\s*(?:ROOT )?%\S+ = c128\[([0-9,]*)\]',line)
                if m:sizes.append(math.prod(map(int,m[1].split(',')))if m[1]else 1)
            assert sizes and max(sizes)<=max(local,linear),(side,batch,max(sizes),local,linear)
            assert 'collective-permute' in text
