"""Consolidated LORRAX test suite: ``tests/unit/test_unit_rocm_cpu.py``.

Covers: test_rocm_blas_preload_cpu, test_rocm_capacity_policy_cpu, test_rocm_dyson_room_cpu, test_rocm_eigh_workspace_cpu, test_rocm_fourier_workspace_cpu, test_rocm_lstsq_cpu, test_rocm_single_eigh_dispatch_cpu, test_native_gate_finite_cpu, test_kminor_workspace, test_mathdx_root_path.
"""
from __future__ import annotations

# Import runtime before numpy/jax/h5py (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401


# ==========================================================================
# Source: tests/test_rocm_blas_preload_cpu.py
# ==========================================================================
import ctypes
import os
import hashlib
import shutil
import subprocess
from types import SimpleNamespace

import pytest


@pytest.fixture
def dependency(tmp_path):
    cc = shutil.which('cc')
    if cc is None:
        pytest.skip('requires a C compiler for the dependency-scope ABI control')
    (tmp_path / 'dependency.c').write_text('''
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

typedef struct { double x, y; } z128_t;

static int device = 6, failure = -1, init_count = 0, init_seen[16], gets = 0;
static int dgemm_count = 0, zgemm_count = 0, sync_count = 0;
static int handles_open = 0, allocs_open = 0;
static int dgemm_dev[64], dgemm_ta[64], dgemm_tb[64];
static int zgemm_dev[64], zgemm_ta[64], zgemm_tb[64];
static int sync_dev[16];
static int fail_dgemm_at = -1, fail_sync = 0;

int hipGetDevice(int *p) { ++gets; *p = device; return 0; }
int hipSetDevice(int d) { if(d == failure) return 7; device = d; return 0; }
int hipMalloc(void **ptr, size_t nbytes) {
    void *p = malloc(nbytes);
    if (!p) return 2;
    *ptr = p;
    ++allocs_open;
    return 0;
}
int hipMemset(void *ptr, int val, size_t nbytes) {
    if (!ptr) return 1;
    memset(ptr, val, nbytes);
    return 0;
}
int hipFree(void *ptr) {
    if (!ptr) return 1;
    free(ptr);
    --allocs_open;
    return 0;
}
int hipDeviceSynchronize(void) {
    if (fail_sync) return 9;
    if (sync_count < 16) sync_dev[sync_count] = device;
    ++sync_count;
    return 0;
}
int rocblas_create_handle(void **h) {
    void *p = malloc(16);
    if (!p) return 3;
    *h = p;
    ++handles_open;
    return 0;
}
int rocblas_destroy_handle(void *h) {
    if (!h) return 1;
    free(h);
    --handles_open;
    return 0;
}
int rocblas_dgemm(void *h, int ta, int tb, int m, int n, int k,
                  const double *alpha, const void *a, int lda,
                  const void *b, int ldb, const double *beta,
                  void *c, int ldc) {
    (void)h; (void)alpha; (void)beta;
    if (m != 16 || n != 16 || k != 16 || lda != 16 || ldb != 16 || ldc != 16) return 4;
    if (!a || !b || !c || a == b || a == c || b == c) return 5;
    if (dgemm_count == fail_dgemm_at) return 11;
    if (dgemm_count < 64) {
        dgemm_dev[dgemm_count] = device;
        dgemm_ta[dgemm_count] = ta;
        dgemm_tb[dgemm_count] = tb;
    }
    ++dgemm_count;
    return 0;
}
int rocblas_zgemm(void *h, int ta, int tb, int m, int n, int k,
                  const z128_t *alpha, const void *a, int lda,
                  const void *b, int ldb, const z128_t *beta,
                  void *c, int ldc) {
    (void)h; (void)alpha; (void)beta;
    if (m != 16 || n != 16 || k != 16 || lda != 16 || ldb != 16 || ldc != 16) return 4;
    if (!a || !b || !c || a == b || a == c || b == c) return 5;
    if (zgemm_count < 64) {
        zgemm_dev[zgemm_count] = device;
        zgemm_ta[zgemm_count] = ta;
        zgemm_tb[zgemm_count] = tb;
    }
    ++zgemm_count;
    return 0;
}
void rocblas_initialize(void) { init_seen[init_count++] = device; }
void fail_device(int d) { failure = d; }
void set_fail_dgemm_at(int idx) { fail_dgemm_at = idx; }
void set_fail_sync(int flag) { fail_sync = flag; }
int current_device(void) { return device; }
int call_count(void) { return init_count; }
int call_device(int i) { return init_seen[i]; }
int get_dgemm_count(void) { return dgemm_count; }
int get_zgemm_count(void) { return zgemm_count; }
int get_sync_count(void) { return sync_count; }
int get_sync_device(int i) { return sync_dev[i]; }
int get_dgemm_device(int i) { return dgemm_dev[i]; }
int get_dgemm_ta(int i) { return dgemm_ta[i]; }
int get_dgemm_tb(int i) { return dgemm_tb[i]; }
int get_zgemm_ta(int i) { return zgemm_ta[i]; }
int get_zgemm_tb(int i) { return zgemm_tb[i]; }
int get_handles_open(void) { return handles_open; }
int get_allocs_open(void) { return allocs_open; }
''')
    (tmp_path / 'provider.c').write_text('int provider(void) { return 15; }\n')
    dep_name = 'libpreload_test_' + hashlib.sha256(str(tmp_path).encode()).hexdigest()[:12] + '.so'
    subprocess.run([cc, '-shared', '-fPIC', str(tmp_path / 'dependency.c'),
                    '-Wl,-soname,' + dep_name, '-o', str(tmp_path / dep_name)], check=True)
    provider = tmp_path / 'provider.so'
    subprocess.run([cc, '-shared', '-fPIC', str(tmp_path / 'provider.c'),
                    '-L' + str(tmp_path), '-Wl,--no-as-needed', '-l:' + dep_name,
                    '-Wl,-rpath,$ORIGIN', '-o', str(provider)], check=True)
    return ctypes.CDLL(str(provider), mode=os.RTLD_LOCAL)


def _configure(monkeypatch, dependency, *, preload_mode=None):
    import jax
    from ffi.common import ffi_loader
    from runtime import vendor_kernels as owner
    monkeypatch.setattr(owner, '_WARMUP', {})
    if preload_mode is None:
        monkeypatch.delenv('LORRAX_ROCM_BLAS_PRELOAD', raising=False)
    else:
        monkeypatch.setenv('LORRAX_ROCM_BLAS_PRELOAD', preload_mode)
    monkeypatch.setattr(owner, '_process_leg',
                        lambda: SimpleNamespace(key='ROCM', blas_host_warmup=True))
    monkeypatch.setattr(jax, 'local_devices', lambda: [
        SimpleNamespace(local_hardware_id=i, platform='gpu',
                        device_kind='AMD Instinct MI250X') for i in (3, 1, 3)])
    def no_gemm(*a, **kw):
        raise AssertionError('preload compiled a GEMM')
    monkeypatch.setattr(jax, 'jit', no_gemm)
    def existing_provider(leg):
        assert leg == 'ROCM'
        return dependency
    monkeypatch.setattr(ffi_loader, 'get_lib', existing_provider)
    # The provider's actual DT_NEEDED scope resolves all native symbols;
    # a second dlopen by a bare library name would escape that attestation.
    monkeypatch.setattr(ctypes, 'CDLL', lambda *a, **kw: pytest.fail('second native open'))
    return owner


def test_preload_default_lazy_warms_fp64_cf64_synchronously_and_restores_device(monkeypatch, dependency):
    owner = _configure(monkeypatch, dependency)
    logs = []
    result = owner.start_blas_host_warmup(say=logs.append)
    # Default mode is lazy: zero rocblas_initialize() calls; 4 dgemm + 9 zgemm per device.
    assert dependency.call_count() == 0
    assert dependency.get_dgemm_count() == 8
    assert dependency.get_zgemm_count() == 18
    assert dependency.get_sync_count() == 2
    assert [dependency.get_sync_device(i) for i in range(2)] == [1, 3]
    assert [(dependency.get_dgemm_ta(i), dependency.get_dgemm_tb(i)) for i in range(4)] == [
        (111, 111), (111, 112), (112, 111), (112, 112),
    ]
    assert [(dependency.get_zgemm_ta(i), dependency.get_zgemm_tb(i)) for i in range(9)] == [
        (111, 111), (111, 112), (112, 111), (112, 112),
        (113, 111), (111, 113), (113, 113), (113, 112), (112, 113),
    ]
    assert dependency.get_handles_open() == 0
    assert dependency.get_allocs_open() == 0
    assert dependency.current_device() == 6
    assert result['done'] and result['error'] is None
    assert result['mode'] == 'lazy' and result['method'] == 'rocblas_lazy_gemm_warmup'
    assert result['devices'] == [1, 3]
    assert result['dtypes'] == ('float64', 'complex128')
    assert result['run_s'] >= 0
    assert any('mode=lazy' in ln for ln in logs)
    assert owner.receipt()['blas_warmup'] == result
    # Idempotent repeat call does not re-run warmup.
    assert owner.start_blas_host_warmup() == result
    assert dependency.get_dgemm_count() == 8 and dependency.get_zgemm_count() == 18


def test_preload_eager_and_off_modes_and_invalid_env_refusal(monkeypatch, dependency):
    # Explicit eager opt-in calls rocblas_initialize() per unique device.
    owner = _configure(monkeypatch, dependency, preload_mode='eager')
    logs = []
    result = owner.start_blas_host_warmup(say=logs.append)
    assert dependency.call_count() == 2
    assert dependency.get_dgemm_count() == 0 and dependency.get_zgemm_count() == 0
    assert result['done'] and result['error'] is None
    assert result['mode'] == 'eager' and result['method'] == 'rocblas_initialize'
    assert result['devices'] == [1, 3]
    assert [dependency.call_device(i) for i in range(2)] == [1, 3]
    assert dependency.current_device() == 6
    assert any('mode=eager' in ln for ln in logs)

    # Explicit off skips warmup completely without opening FFI lib.
    owner = _configure(monkeypatch, dependency, preload_mode='off')
    from ffi.common import ffi_loader
    monkeypatch.setattr(ffi_loader, 'get_lib', lambda *a: pytest.fail('off mode must not open lib'))
    logs_off = []
    res_off = owner.start_blas_host_warmup(say=logs_off.append)
    assert res_off['done'] and res_off['mode'] == 'off' and res_off['method'] == 'off'
    assert any('mode=off' in ln for ln in logs_off)

    # Invalid value refuses loudly.
    owner = _configure(monkeypatch, dependency, preload_mode='bogus')
    with pytest.raises(ValueError, match='LORRAX_ROCM_BLAS_PRELOAD'):
        owner.start_blas_host_warmup()


def test_hip_selection_and_gemm_failure_cleans_up_and_restores_device(monkeypatch, dependency):
    owner = _configure(monkeypatch, dependency, preload_mode='lazy')
    dependency.fail_device(3)
    with pytest.raises(RuntimeError, match=r'hipSetDevice\(3\) failed'):
        owner.start_blas_host_warmup()
    assert dependency.get_sync_count() == 1 and dependency.get_sync_device(0) == 1
    assert dependency.get_handles_open() == 0 and dependency.get_allocs_open() == 0
    assert dependency.current_device() == 6
    assert not owner.receipt()['blas_warmup']['done']
    with pytest.raises(RuntimeError, match=r'hipSetDevice\(3\) failed'):
        owner.start_blas_host_warmup()
    assert dependency.get_sync_count() == 1

    # dgemm failure cleans up handle & scratch and restores device.
    dependency.fail_device(-1)
    dependency.set_fail_dgemm_at(dependency.get_dgemm_count() + 1)
    owner = _configure(monkeypatch, dependency, preload_mode='lazy')
    with pytest.raises(RuntimeError, match=r'rocblas_dgemm\(NT\) failed'):
        owner.start_blas_host_warmup()
    assert dependency.get_handles_open() == 0 and dependency.get_allocs_open() == 0
    assert dependency.current_device() == 6


def test_restore_failure_refuses_and_other_legs_do_not_open_vendor_libraries(monkeypatch, dependency):
    owner = _configure(monkeypatch, dependency, preload_mode='lazy')
    dependency.fail_device(6)
    with pytest.raises(RuntimeError, match='restoring HIP device failed'):
        owner.start_blas_host_warmup()
    assert dependency.get_sync_count() == 2
    assert dependency.get_handles_open() == 0 and dependency.get_allocs_open() == 0
    from ffi.common import ffi_loader
    monkeypatch.setattr(ffi_loader, 'get_lib', lambda *a: pytest.fail('unused vendor open'))
    for key in ('CUDA', 'HOST'):
        monkeypatch.setattr(owner, '_process_leg',
                            lambda key=key: SimpleNamespace(key=key, blas_host_warmup=False))
        assert owner.start_blas_host_warmup() == {}


def test_actual_startup_preloads_after_attestation_and_before_first_mesh_collective(monkeypatch, dependency):
    import jax
    import runtime
    from common import collectives, jax_compile_cache
    from ffi.common import ffi_loader
    from runtime import network_env
    owner = _configure(monkeypatch, dependency, preload_mode='lazy')
    monkeypatch.setattr(runtime, '_STACK', None)
    monkeypatch.setattr(runtime, '_print_rank0', lambda *a, **kw: None)
    for name in ('install_failfast_excepthook', 'bootstrap', '_enforce_supported_jax',
                 '_enforce_cpu_mpi_thread_multiple', '_enforce_gpu_placement'):
        monkeypatch.setattr(runtime, name, lambda *a, **kw: None)
    monkeypatch.setattr(jax_compile_cache, 'install_compile_agreement', lambda: None)
    monkeypatch.setattr(jax, 'default_backend', lambda: 'gpu')
    monkeypatch.setattr(jax, 'process_index', lambda: 0)
    monkeypatch.setattr(network_env, 'network_configuration', lambda: {})
    opens = []
    def attested(leg):
        assert leg in (None, 'ROCM')
        opens.append(leg)
        return dependency
    monkeypatch.setattr(ffi_loader, 'get_lib', attested)
    class BeforeFirstCollective(Exception):
        pass
    def prepare_mesh(**kw):
        assert opens == [None, 'ROCM']
        assert owner.receipt()['blas_warmup']['done']
        assert owner.receipt()['blas_warmup']['mode'] == 'lazy'
        assert dependency.call_count() == 0
        assert dependency.get_sync_count() == 2 and dependency.current_device() == 6
        raise BeforeFirstCollective()
    monkeypatch.setattr(collectives, 'prepare_mesh', prepare_mesh)
    with pytest.raises(BeforeFirstCollective):
        runtime.initialize_communicator_stack()


# ==========================================================================
# Source: tests/test_rocm_capacity_policy_cpu.py
# ==========================================================================
import runtime  # noqa: F401
import numpy as np


def _setup(monkeypatch, capacity, roots):
    import jax
    jax.config.update('jax_enable_x64', True)
    from distrib_la import local_eigh as owner
    from distrib_la.active_subspace import LocalSubspacePlan
    monkeypatch.setattr(owner, '_process_leg_key', lambda: 'ROCM')
    import jax.numpy as jnp
    monkeypatch.setattr(owner, 'eigh_local_jacobi', jnp.linalg.eigh)
    return jax, owner, LocalSubspacePlan(capacity, roots, 0,
                                       handlers='devsize', leg_key='ROCM')


def _check(a, active, values, vectors):
    m, roots = int(active), len(values)
    kept = min(m, roots)
    if kept:
        physical = np.tril(a[:m,:m])+np.tril(a[:m,:m],-1).conj().T
        np.testing.assert_allclose(values[:kept],np.linalg.eigvalsh(physical)[:kept],atol=3e-13)
        v = vectors[:m,:kept]
        np.testing.assert_allclose(physical@v,v*values[None,:kept],atol=3e-13)
        np.testing.assert_allclose(v.conj().T@v,np.eye(kept),atol=3e-13)
    np.testing.assert_array_equal(vectors[m:],0)
    np.testing.assert_array_equal(vectors[:,kept:],0)
    assert np.isposinf(values[kept:]).all()


def test_capacity_below_native_window_dynamic_active_and_padding(monkeypatch):
    jax, owner, plan = _setup(monkeypatch,72,4)
    import jax.numpy as jnp
    def forbidden(*_args):
        raise AssertionError('capacity72 must not bypass the shared native lower bound128')
    monkeypatch.setattr(owner,'_native_batched_eigh',forbidden)
    solve = jax.jit(plan.eigh)
    rng = np.random.default_rng(21772)
    for active in (0,1,2,7,72):
        # Inactive poison must never reach the full eigensolver. A positive
        # active spectrum also exposes accidental inactive-zero selection.
        raw = rng.normal(size=(active,active))+1j*rng.normal(size=(active,active))
        block = .02*(raw+raw.conj().T)+3*np.eye(active)
        a = np.full((72,72),complex(np.nan,np.nan))
        a[:active,:active] = block
        e,v = map(np.asarray,solve(jnp.asarray(a),jnp.int32(active)))
        _check(a,active,e,v)
    # The material failure was a well-conditioned later Gram near I.
    raw = rng.normal(size=(72,72))+1j*rng.normal(size=(72,72))
    a = np.eye(72)+1e-13*(raw+raw.conj().T)
    e,v = map(np.asarray,solve(a,jnp.int32(72)))
    _check(a,72,e,v)


def test_capacity_inside_window_keeps_native_and_failure_mask(monkeypatch):
    jax, owner, plan = _setup(monkeypatch,128,4)
    import jax.numpy as jnp
    received=[]
    def native(_row,b):
        received.append(b.shape)
        return jnp.linalg.eigh(b)
    monkeypatch.setattr(owner,'_native_batched_eigh',native)
    a = np.zeros((128,128),complex)
    a[:7,:7] = np.diag(np.arange(7)+2.)
    a[1,0],a[0,1] = .1j,-.1j
    e,v = map(np.asarray,jax.jit(plan.eigh)(a,jnp.int32(7)))
    _check(a,7,e,v)
    assert received==[(1,128,128)]
    def failed(_row,b):
        return jnp.full(b.shape[:-1],jnp.nan),jnp.full_like(b,jnp.nan)
    monkeypatch.setattr(owner,'_native_batched_eigh',failed)
    monkeypatch.setattr(owner,'eigh_local_jacobi',lambda b: (
        jnp.full(b.shape[:-1],jnp.nan),jnp.full_like(b,jnp.nan)))
    e,v = plan.eigh(jnp.asarray(a),jnp.int32(7))
    assert np.isnan(e).all() and np.isnan(v[:7]).any()


def test_capacity_policy_workspace_includes_jaxlib_outside_window(monkeypatch):
    jax, owner, _plan = _setup(monkeypatch,72,4)
    from distrib_la import plan, workspace
    from jax.sharding import Mesh
    monkeypatch.setattr(workspace,'mesh_platform',lambda _mesh:'ROCM')
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1,1),('x','y'))
    workspace.local_eigh_workspace.cache_clear()
    row = owner.BATCHED_EIGH_ROUTE['ROCM']
    win = row.windows['complex128']
    for n in (72,128):
        # The real CPU plan requires no ROCm library; only its query surface
        # is priced for ROCm, without allocating any matrix or workspace.
        policy = plan('eigh',mesh,n=n,backend='off',batched_route='auto')
        expected = win.workspace_tiles*n*n*16+n*8  # legacy/scalar Jacobi scratch
        assert expected>0
        assert workspace.local_eigh_workspace(mesh,1,n,np.complex128)==expected
        assert workspace.workspace_bytes_per_rank(
            policy,'eigh',((n,n),),np.complex128)==expected
        for share in (1,3):
            assert workspace.workspace_bytes_per_rank(
                policy,'eigh',((share,n,n),),np.complex128)==workspace.local_eigh_workspace(
                    mesh,share,n,np.complex128,batched=True)
    assert owner.batched_eigh_row((72,72),np.complex128,'ROCM') is None
    assert owner.batched_eigh_row((128,128),np.complex128,'ROCM') is not None


def test_distributed_elpa_prices_its_arena_once_and_local_routes_keep_scratch(monkeypatch):
    """Metadata-only: real Plan route selection, no ROCm library or field.

    The native gate checks the actual ELPA executable's u8 arena. Here an
    already-resolved ELPA plan is represented on the available CPU mesh to
    challenge the extra-workspace query, including its misleading rank-3 case.
    """
    from dataclasses import replace
    import jax
    from jax.sharding import Mesh
    from distrib_la import plan, workspace
    from distrib_la.plan import ROUTE_BACKEND_BATCHED, ROUTE_BATCH_RESHARD
    mesh=Mesh(np.asarray(jax.devices()[:1]).reshape(1,1),('x','y'))
    monkeypatch.setattr(workspace,'mesh_platform',lambda _mesh:'ROCM')
    workspace.local_eigh_workspace.cache_clear()
    try:
        for dtype in (np.float64,np.complex128):
            n=18436
            native=plan('eigh',mesh,n=n,backend='off',batched_route='auto')
            provider=replace(native,requested='distributed',backend='elpa')
            staged=replace(provider,requested_batched_route='batch_reshard')
            whole_local=replace(provider,backend='one_device')
            for batch in (1,3):
                shape=(batch,n,n)
                assert provider.known_route(shape,dtype)==ROUTE_BACKEND_BATCHED
                assert staged.known_route(shape,dtype)==ROUTE_BATCH_RESHARD
                assert workspace.workspace_bytes_per_rank(provider,'eigh',(shape,),dtype)==0
                expected=workspace.local_eigh_workspace(mesh,batch,n,dtype)
                assert expected>0
                for policy in (native,staged,whole_local):
                    assert workspace.workspace_bytes_per_rank(policy,'eigh',(shape,),dtype)==expected
            # A rank-2 ELPA solve remains distributed even if its stack
            # preference is staged. The preference applies only to stacks.
            for policy in (provider,staged):
                assert workspace.workspace_bytes_per_rank(policy,'eigh',((n,n),),dtype,checked=True)==0
            for policy in (native,whole_local):
                assert workspace.workspace_bytes_per_rank(policy,'eigh',((n,n),),dtype)>0
    finally:
        workspace.local_eigh_workspace.cache_clear()


def test_checked_workspace_prices_only_admitted_gathered_retry(monkeypatch):
    """Real gathered-program price and room boundary; provider queries are metadata-only.

    The CPU compiler supplies the actual gathered executable's buffer price.
    An already-resolved ELPA/Mp Plan and their scratch-query surfaces stand in
    for the GPU libraries, without executing a solver or allocating its fields.
    Neither gathered eligibility nor its compiled price is mocked.
    """
    from dataclasses import replace
    import jax
    from jax.sharding import Mesh
    from distrib_la import plan, workspace, _cusolvermp
    from distrib_la.plan import (_gathered_admitted, _gathered_program, compiled_bytes,
                                 GATHERED_EIGH_BYTES)

    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1,1), ('x','y'))
    n = 2048
    # Distinguish the distributed and local CUDA query, including a primary
    # workspace larger than its retry: the two solves run sequentially.
    monkeypatch.setattr(_cusolvermp, 'has_context', lambda _mesh: True)
    monkeypatch.setattr(_cusolvermp, 'get_or_init_context', lambda _mesh: 17)
    primary = [512]
    monkeypatch.setattr(workspace, '_vendor_query',
                        lambda ctx, *_args: (primary[0] if ctx else 4096, 0))
    try:
        for platform, provider in (('ROCM','elpa'), ('CUDA','cusolvermp')):
            monkeypatch.setattr(workspace, 'mesh_platform', lambda _mesh: platform)
            workspace.local_eigh_workspace.cache_clear()
            for dtype in (np.float64, np.complex128):
                native = plan('eigh', mesh, n=n, backend='off', batched_route='auto')
                extra = workspace.local_eigh_workspace(mesh, 1, n, dtype)
                need = compiled_bytes(_gathered_program(mesh), mesh, (n,n), dtype) + extra
                assert need > GATHERED_EIGH_BYTES  # otherwise room cannot exclude this retry
                for room in (need-1, need):
                    policy = replace(native, requested='distributed', backend=provider,
                                     budget_bytes=room)
                    included = room == need
                    assert _gathered_admitted(mesh, (n,n), dtype, room) == included
                    for primary[0] in (512, 65536):
                        # Wave 27G: cusolverMp eigh honestly includes BatchedEighImpl's
                        # +1*M d_A_col scratch ((side // px) * (side // py) * itemsize).
                        d_a_col = (
                            0 if platform == 'ROCM'
                            else (n // int(mesh.shape['x'])) * (n // int(mesh.shape['y']))
                            * np.dtype(dtype).itemsize
                        )
                        first = 0 if platform == 'ROCM' else primary[0] + d_a_col
                        assert workspace.workspace_bytes_per_rank(
                            policy, 'eigh', ((n,n),), dtype) == first
                        assert workspace.workspace_bytes_per_rank(
                            policy, 'eigh', ((n,n),), dtype, checked=True) == (
                                max(first, extra) if included else first)
    finally:
        workspace.local_eigh_workspace.cache_clear()


def test_measured_stack_placement_keeps_batches_and_unavailable_provider_local(monkeypatch):
    """Actual Plan decisions with quote/provider metadata, no matrix execution.

    Positive local/provider quote stand-ins isolate the timing decision; they
    are not a hardware capacity measurement. Gathered eligibility keeps its
    real CPU compiler owner. Native matched probes qualify the numerical routes.
    """
    from dataclasses import replace
    import importlib
    import jax
    import pytest
    from jax.sharding import Mesh
    from lxkit import memory
    pm = importlib.import_module('distrib_la.plan')
    if len(jax.devices()) < 4:
        pytest.skip('requires four virtual CPU devices for the P4 policy')
    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2,2), ('x','y'))
    monkeypatch.setattr(pm, '_STACK_CLASSES', {})
    monkeypatch.setattr(pm, '_STACK_ROUTES', {})
    monkeypatch.setattr(memory, '_RUN', {**memory._RUN, 'nmu': 0})
    provider_calls = []
    provider_price_override = [None]

    def local_quote(_op, _mesh, nb, n, dtype, rounds, *_args):
        share = -(-nb // (4*rounds))
        return 8*share*n*n*np.dtype(dtype).itemsize + 1024

    def provider_quote(policy, op, nb, n, dtype, phase):
        provider_calls.append((policy.backend, nb, n))
        if provider_price_override[0] is not None:
            return provider_price_override[0]
        return nb*n*n*np.dtype(dtype).itemsize//4 + (1 << 20)

    monkeypatch.setattr(pm, '_stack_bytes', local_quote)
    monkeypatch.setattr(pm.Plan, 'mesh_bytes', provider_quote)
    room = 64 << 30
    for platform, provider in (('ROCM','elpa'), ('CUDA','cusolvermp')):
        pm._STACK_CLASSES.clear()
        pm._STACK_ROUTES.clear()
        monkeypatch.setattr(pm, 'mesh_platform', lambda _mesh: platform)
        monkeypatch.setattr(pm, 'resolve_eigh_capacity', lambda *_a, **_k: (provider, None))
        for dtype in (np.float64, np.complex128):
            big_ns = (
                (12288, 16384)
                if platform == 'ROCM' and dtype == np.complex128
                else (18432, 20480)
                if platform == 'ROCM'
                else (8192, 16384)
            )
            for n in big_ns:
                policy = pm.plan('eigh', mesh, backend='auto', n=n,
                                 budget_bytes=room, batched_route='auto')
                assert policy.backend == provider
                assert policy.stack_route((1,n,n), dtype).route == pm.ROUTE_BACKEND_BATCHED
                for nb in (4, 8):
                    result = policy.stack_route((nb,n,n), dtype)
                    assert result.route == pm.ROUTE_BATCH_RESHARD
                    assert result.program_bytes <= room
            if platform == 'ROCM':
                # Wave-44 ELPA speed profile keeps single-matrix ROCm solves on rocSOLVER
                # through n=8192 (c128 crossover ~11264, f64 crossover ~16384 at P=4).
                for n in (256, 2048, 3120, 4096, 5120, 6144, 8192):
                    policy = pm.plan('eigh', mesh, backend='auto', n=n,
                                     budget_bytes=room, batched_route='auto')
                    assert policy.stack_route((1,n,n), dtype).route == pm.ROUTE_BATCH_RESHARD

        # Time alone must not select a provider whose own quote is over the
        # room while the local quote fits. This is not an allocator bound.
        pm._STACK_CLASSES.clear()
        pm._STACK_ROUTES.clear()
        provider_price_override[0] = room + 1
        priced = pm.plan('eigh', mesh, backend='auto', n=8192,
                         budget_bytes=room, batched_route='auto')
        assert priced.stack_route((1,8192,8192), np.complex128).route == pm.ROUTE_BATCH_RESHARD
        provider_price_override[0] = None
        monkeypatch.setattr(pm, 'resolve_eigh_capacity', lambda *_a, **_k: (
            'native', 'test capability metadata: provider unavailable'))
        absent = pm.plan('eigh', mesh, backend='auto', n=8192,
                         budget_bytes=room, batched_route='auto')
        before = len(provider_calls)
        assert absent.stack_route((1,8192,8192), np.complex128).route == pm.ROUTE_BATCH_RESHARD
        assert len(provider_calls) == before
        # An explicit one-device backend is still a local backend even when
        # the platform's whole-mesh timing row would be faster for B1.
        explicit = replace(policy, requested='one_device', backend='one_device', n=8192)
        assert explicit.stack_route((1,8192,8192), np.complex128).route == pm.ROUTE_BATCH_RESHARD

    monkeypatch.setattr(pm, 'mesh_platform', lambda _mesh: 'ROCM')
    monkeypatch.setattr(pm, 'resolve_eigh_capacity', lambda *_a, **_k: ('elpa', None))
    # Dead _EIGH_SECONDS / _eigh_seconds table is deleted; routing is unified byte-driven
    # across CUDA, ROCm, and CPU (float32 / complex64 stay local-batch when fitting room).
    assert not hasattr(pm, '_EIGH_SECONDS')
    assert not hasattr(pm, '_eigh_seconds')
    for dtype in (np.float32, np.complex64):
        policy = pm.plan('eigh', mesh, backend='auto', n=8192,
                         budget_bytes=room, batched_route='auto')
        before = len(provider_calls)
        assert policy.stack_route((1,8192,8192), dtype).route == pm.ROUTE_BATCH_RESHARD
        assert len(provider_calls) == before
    # Unified analytic_op_bytes / decide_route: CUDA & CPU switch c128 at n=6144;
    # ROCm applies the Wave-44 ELPA speed profile (c128 stays local at n=6144, switches at n=12288).
    for plat in ('CUDA', 'cpu'):
        d_f64 = pm.decide_route('eigh', nb=1, n=6144, dtype=np.float64, ranks=4, room=room, platform=plat)
        d_c128 = pm.decide_route('eigh', nb=1, n=6144, dtype=np.complex128, ranks=4, room=room, platform=plat)
        assert d_f64.local_batch and not d_c128.local_batch
    d_rocm_6k = pm.decide_route('eigh', nb=1, n=6144, dtype=np.complex128, ranks=4, room=room, platform='ROCM')
    d_rocm_12k = pm.decide_route('eigh', nb=1, n=12288, dtype=np.complex128, ranks=4, room=room, platform='ROCM')
    assert d_rocm_6k.local_batch and not d_rocm_12k.local_batch


# ==========================================================================
# Source: tests/test_rocm_dyson_room_cpu.py
# ==========================================================================
import os
from pathlib import Path
import subprocess
import sys


def _controls():
    import runtime
    from runtime.source_closure import ensure_source_closure
    ensure_source_closure()
    import importlib
    import json
    import jax
    import numpy as np
    import pytest
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from lxkit import memory

    jax.config.update("jax_enable_x64", True)
    owner = importlib.import_module("gw.response_bank")
    w_owner = importlib.import_module("gw.w_isdf")
    resolver = importlib.import_module("distrib_la.resolve")
    local = importlib.import_module("distrib_la._one_device")
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(resolver, "mesh_platform", lambda _mesh: "ROCM")
    monkeypatch.setattr(local, "mesh_platform", lambda _mesh: "ROCM")
    mesh = Mesh(np.array(jax.devices("cpu")[:4]).reshape(2, 2), ("x", "y"))
    face = NamedSharding(mesh, P(None, "x", "y"))
    memory.set_budget(128 << 20)

    class Ledger:
        live_stages = ()
        cap = 0

        def at_phase(self):
            pass

        def room_bytes_per_rank(self, concurrent_with=()):
            assert concurrent_with == ()
            return self.cap

    ledger = Ledger()
    n, q, pref = 4, 3, .2
    built = owner._response_programs(mesh, n, "distributed", "auto", pref, False, None)
    # Binding a charge-moment program performs no LU, even on the no-library
    # leg with zero room. Actual solve-bearing calls admit their operands later.
    dyson, moments, lu = built.bind(ledger)
    assert lu is None and not isinstance(moments, owner._Decided)
    h = np.broadcast_to(np.diag(1+.1*np.arange(n)), (q, n, n)).astype(complex).copy()
    chi = np.stack([np.diag(-.1-.01*np.arange(n)-.02*k) for k in range(q)]).astype(complex)
    put = lambda a: jax.device_put(a, face)
    H, C = put(h), put(chi)
    with pytest.raises(RuntimeError, match="GATE response_dyson_capacity.*room"):
        dyson.value.resolve(H, C)
    ledger.cap = 64 << 20
    program = dyson.value.resolve(H, C)
    assert program.lu.backend == "one_device"
    executable = program.lower(H, C).compile()
    got = program.finish((H, C), executable(H, C))
    x = pref * (h @ chi @ h)
    wanted = h @ np.linalg.solve(np.eye(n)[None]-x, x) @ h
    np.testing.assert_allclose(got, wanted, rtol=2e-12, atol=2e-13)
    assert got.sharding.is_equivalent_to(face, 3)
    C = put(chi)  # The successful program consumed its original fresh response rows.
    ledger.cap //= 2
    assert dyson.value.resolve(H, C) is program  # Same actual decision, no room cache key.
    ledger.cap = 0
    with pytest.raises(RuntimeError, match="GATE response_dyson_capacity.*room"):
        dyson.value.resolve(H, C)  # A warm variant never bypasses new admission.
    assert not H.is_deleted() and not C.is_deleted()
    base = memory.room(bucketed=False)
    abstract = jax.ShapeDtypeStruct((q, n, n), np.complex128, sharding=face)
    assert owner._dyson_room(None, mesh, (H, abstract)) == base-q*n*n*16//mesh.size
    # An uninitialized ledger uses the same shared run room, not an unbounded route.
    class Unknown(Ledger):
        @property
        def live_stages(self):
            raise ValueError("no phase selected")
    assert owner._dyson_room(Unknown(), mesh, (H, abstract)) == base-q*n*n*16//mesh.size

    # A bounded policy fixture: enough room for the face-backed fallback plus
    # one whole local LU (mesh_price=5568 B <= 7000 < local_price=8960 B).
    memory.set_budget(7000)
    monkeypatch.setattr(memory, "room", lambda **_kwargs: 4320)
    assert w_owner._dyson_route("local", n, 40, mesh) == ("distributed", 1752)
    assert w_owner._dyson_route("local", n, 1, mesh) == ("local", None)
    # Unavailable distributed fallback (n=3 not divisible by 2x2) refuses when
    # whole-parent local Dyson exceeds the budget.
    memory.set_budget(4000)
    monkeypatch.setattr(memory, "room", lambda **_kwargs: 320)
    with pytest.raises(RuntimeError, match="GATE w_dyson_capacity"):
        w_owner._dyson_route("local", 3, 40, mesh)
    print(json.dumps(dict(max_absolute_error=float(np.max(np.abs(np.asarray(got)-wanted))),
                          actual_q_batch=q, output_layout="P(None,x,y)",
                          charge_moments_bind_without_lu=True,
                          warm_variant_rechecks_room=True,
                          uninitialized_ledger_prices_future_faces=True,
                          whole_parent_fallback_admitted=True,
                          unavailable_oversized_fallback_refuses=True)))


def test_rocm_dyson_room_route_on_p4_cpu():
    root = Path(__file__).parents[2]
    pp = os.pathsep.join(
        p for p in (str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")) if p
    )
    env = dict(os.environ, PYTHONPATH=pp, JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_force_host_platform_device_count=4", OPENBLAS_NUM_THREADS="1")
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--controls"],
                            cwd=root, env=env, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"unavailable_oversized_fallback_refuses": true' in result.stdout


# ==========================================================================
# Source: tests/test_rocm_eigh_workspace_cpu.py
# ==========================================================================
import ctypes
from types import SimpleNamespace

import runtime  # noqa: F401
import jax
import numpy as np
import pytest


def test_native_query_sizes_the_actual_result_for_both_drivers_and_dtypes(monkeypatch):
    from distrib_la import local_eigh as owner, loader
    exact, requests, calls = 1_234_432, [], []

    def query(kind, n, batch, lower, jacobi, tile, out, error, capacity):
        requests.append((kind, n, batch, lower, jacobi, tile))
        ctypes.cast(out, ctypes.POINTER(ctypes.c_uint64))[0] = exact
        return 0

    monkeypatch.setattr(loader, 'get_lib', lambda _leg: SimpleNamespace(
        lrx_rocsolver_eigh_workspace_bytes=query))
    results = {}

    def ffi_call(target, outputs, **kwargs):
        def invoke(a, **attrs):
            calls.append((target, outputs, a, attrs))
            results['v'] = jax.numpy.zeros(a.shape, a.dtype)
            results['w'] = jax.numpy.zeros(a.shape[:-1], np.float64)
            results['info'] = jax.numpy.zeros(a.shape[:-2], np.int32)
            return results['v'], results['w'], results['info'], object()
        return invoke

    monkeypatch.setattr(jax.ffi, 'ffi_call', ffi_call)
    for dtype, kind, driver in ((np.float64, 1, 'syevd'), (np.complex128, 3, 'heevd'),
                                (np.float64, 1, 'syevdj'), (np.complex128, 3, 'heevdj')):
        a = jax.numpy.zeros((2, 3, 40, 40), dtype)
        w, v, info = owner._batched_call('lorrax_rocsolver_batched_eigh', a, driver, 1 << 30)
        target, outputs, operand, attrs = calls[-1]
        assert operand is a and target == 'lorrax_rocsolver_batched_eigh'
        assert len(outputs) == 4 and outputs[-1].shape == (exact,) and outputs[-1].dtype == np.uint8
        assert outputs[0].shape == a.shape and outputs[0].dtype == np.dtype(dtype)
        assert outputs[1].shape == (2,3,40) and outputs[2].shape == (2,3)
        assert requests[-1] == (kind, 40, 6, 1, int(driver.endswith('j')), 1 << 30)
        assert attrs == dict(lower=1, jacobi=int(driver.endswith('j')), tile_bytes=1 << 30)
        assert w is results['w'] and info is results['info'] and v.shape == a.shape
    assert len(requests) == len(calls) == 4


def test_missing_or_failed_native_query_never_becomes_a_zero_guess(monkeypatch):
    from distrib_la import local_eigh as owner, loader
    monkeypatch.setattr(loader, 'get_lib', lambda _leg: SimpleNamespace())
    with pytest.raises(RuntimeError, match='rebuild the whole native pair'):
        owner._workspace_bytes((3,128,128), np.complex128, 'heevd', 1 << 30)

    def query(*args):
        ctypes.memmove(args[-2], b'actual size query failed\0', 25)
        return 1

    monkeypatch.setattr(loader, 'get_lib', lambda _leg: SimpleNamespace(
        lrx_rocsolver_eigh_workspace_bytes=query))
    with pytest.raises(RuntimeError, match='actual size query failed'):
        owner._workspace_bytes((3,128,128), np.complex128, 'heevd', 1 << 30)


def test_external_scratch_keeps_legacy_and_scalar_jacobi_allowances(monkeypatch):
    from distrib_la import local_eigh as owner, workspace
    from jax.sharding import Mesh
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1,1), ('x','y'))
    monkeypatch.setattr(workspace, 'mesh_platform', lambda _mesh: 'ROCM')
    workspace.local_eigh_workspace.cache_clear()
    try:
        for dtype in (np.float64, np.complex128):
            win = owner.BATCHED_EIGH_ROUTE['ROCM'].windows[np.dtype(dtype).name]
            for share in (1,3):
                for n in (72,128,3121):
                    row = owner.batched_eigh_row((share,n,n), dtype, 'ROCM')
                    legacy = win.workspace_tiles*n*n*np.dtype(dtype).itemsize+n*8
                    assert workspace.local_eigh_workspace(mesh, share, n, dtype, batched=True) == (
                        0 if row is not None else legacy)
                    assert workspace.local_eigh_workspace(mesh, share, n, dtype) == (
                        0 if row is not None and dtype == np.float64 else legacy)
        # Native arena sizing is a separate query, never an external allowance.
        monkeypatch.setattr(owner, '_workspace_bytes', lambda *_args: 123_456)
        assert owner.batched_workspace_bytes((3,128,128), np.complex128, 'ROCM') == 123_456
        for leg in ('cpu','CUDA'):
            assert owner.batched_workspace_bytes((3,128,128), np.complex128, leg) == 0
    finally:
        workspace.local_eigh_workspace.cache_clear()


def test_actual_ffi_abstract_values_preserve_input_varying_axes(monkeypatch):
    """No numerical FFI mock: trace the real primitive and scalar Jacobi branch.

    CPU cannot execute the ROCm target, so only provider availability and its
    static byte query are replaced. The foreign-call abstract result contract,
    manual-axis propagation and conditional branch checks are real JAX.
    """
    from distrib_la import local_eigh as owner
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from lxkit import varying_axes
    import jax.numpy as jnp
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1,1), ('x','y'))
    monkeypatch.setattr(owner, '_process_leg_key', lambda: 'ROCM')
    monkeypatch.setattr(owner, '_require_target', lambda *_args: None)
    monkeypatch.setattr(owner, '_workspace_bytes', lambda *_args, **_kw: 65536)
    for spec in (P(), P(('x','y'))):
        def local(a):
            value = a[0]
            expected = varying_axes(value)
            w, v = owner.eigh_local(value)
            assert varying_axes(w) == varying_axes(v) == expected
            return w[None], v[None]
        fn = jax.shard_map(local, mesh=mesh, in_specs=spec, out_specs=(spec,spec))
        out = jax.eval_shape(fn, jax.ShapeDtypeStruct((1,128,128),np.complex128,
                                                     sharding=NamedSharding(mesh,spec)))
        assert out[0].shape == (1,128) and out[1].shape == (1,128,128)


# ==========================================================================
# Source: tests/test_rocm_fourier_workspace_cpu.py
# ==========================================================================
import ctypes
from types import SimpleNamespace

import runtime  # noqa: F401
import jax
import numpy as np
import pytest


def _attrs():
    return dict(n=(25, 25, 25), kin=(13, 13, 13), kout=(25, 25, 25),
                in_idx=np.tile(np.arange(-6, 7) % 25, 3),
                out_idx=np.tile(np.arange(25), 3), sup_in=(1, 1, 1),
                sup_out=(0, 0, 0), gemm=(1, 1, 1), scale=(1/25,) * 3,
                order=(2, 1, 0), sign=1)


def test_native_query_sizes_the_actual_explicit_result_and_preserves_other_legs(monkeypatch):
    from ffi import fft as owner
    from ffi.common import ffi_loader
    calls, queries = [], []
    # Nonzero native value deliberately differs from any closed-form guess.
    exact = 25_293_312

    def query(d, batch, *args):
        n, kin, kout, src, dst, sin, sout, gemm, scale, order, count, sign, out, error, cap = args
        assert d == 3 and batch == 128 and count == 3 and sign == 1
        assert [n[i] for i in range(d)] == [25] * 3
        assert [kin[i] for i in range(d)] == [13] * 3
        assert [kout[i] for i in range(d)] == [25] * 3
        assert [order[i] for i in range(count)] == [2, 1, 0]
        assert [src[i] for i in range(39)] == _attrs()['in_idx'].tolist()
        assert [dst[i] for i in range(75)] == _attrs()['out_idx'].tolist()
        np.testing.assert_array_equal([scale[i] for i in range(d)], [1/25] * 3)
        queries.append((d, batch))
        ctypes.cast(out, ctypes.POINTER(ctypes.c_uint64))[0] = exact
        return 0

    monkeypatch.setattr(ffi_loader, 'get_lib', lambda leg: SimpleNamespace(
        lrx_fourier_plan_workspace_bytes=query))
    result = object()

    def ffi_call(target, outputs):
        def invoke(x, **attrs):
            calls.append((target, outputs, x, attrs))
            return (result, object()) if isinstance(outputs, tuple) else result
        return invoke

    monkeypatch.setattr(jax.ffi, 'ffi_call', ffi_call)
    x = jax.ShapeDtypeStruct((128, 13, 13, 13), np.complex128)
    strided = {}
    for name, value in _attrs().items():
        if name == 'sign':
            strided[name] = value
            continue
        value = np.asarray(value)
        bank = np.full(value.size * 2, 9999, dtype=value.dtype)
        bank[::2] = value
        strided[name] = bank[::2]
    for attrs_in in (_attrs(), strided):
        assert owner.fourier_plan_ffi(x, **attrs_in, leg='ROCM') is result
    target, outputs, operand, attrs = calls[-1]
    assert target == 'lorrax_fourier_plan_rocm' and operand is x
    assert outputs[0].shape == (128, 25, 25, 25) and outputs[0].dtype == np.complex128
    assert outputs[1].shape == (exact,) and outputs[1].dtype == np.uint8
    assert set(attrs) == set(_attrs()) | {'cubin_dir'}
    # The CUDA target/signature/attributes retain their original contract.
    assert owner.fourier_plan_ffi(x, **_attrs(), leg='CUDA') is result
    assert calls[-1][0] == 'lorrax_fourier_plan_mathdx'
    assert calls[-1][1].shape == (128, 25, 25, 25)
    assert set(calls[-1][3]) == set(_attrs()) | {'cubin_dir', 'mathdx_root'}
    assert len(queries) == 2


def test_native_query_failure_and_missing_provider_never_guess_zero(monkeypatch):
    from ffi import fft as owner
    from ffi.common import ffi_loader
    attrs = {k: np.asarray(v, np.float64 if k == 'scale' else np.int64)
             if k != 'sign' else np.int64(v) for k, v in _attrs().items()}
    monkeypatch.setattr(ffi_loader, 'get_lib', lambda leg: SimpleNamespace())
    with pytest.raises(RuntimeError, match='rebuild the whole native pair'):
        owner._fourier_plan_workspace_bytes((128, 13, 13, 13), attrs)

    def query(*args):
        ctypes.memmove(args[-2], b'vendor size query refused\0', 26)
        return 1

    monkeypatch.setattr(ffi_loader, 'get_lib', lambda leg: SimpleNamespace(
        lrx_fourier_plan_workspace_bytes=query))
    with pytest.raises(RuntimeError, match='vendor size query refused'):
        owner._fourier_plan_workspace_bytes((128, 13, 13, 13), attrs)


# ==========================================================================
# Source: tests/test_rocm_lstsq_cpu.py
# ==========================================================================
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)


def test_rocm_qr_svd_cutoff_minimum_norm_and_padded_hessenberg(monkeypatch):
    from distrib_la import local_svd as owner
    monkeypatch.setattr(owner, '_process_leg_key', lambda: 'ROCM')
    rng = np.random.default_rng(372)
    cases = []
    # General complex rectangular and rank-deficient (duplicate-column) input.
    a = rng.normal(size=(17, 9))+1j*rng.normal(size=(17, 9))
    cases.append((a, rng.normal(size=(17, 2))+1j*rng.normal(size=(17, 2)), None))
    a[:, 7] = a[:, 2];a[:, 8] = 0
    cases.append((a.copy(), rng.normal(size=17)+1j*rng.normal(size=17), None))
    # Padded upper-Hessenberg: inactive columns must have the min-norm0 result.
    h = np.zeros((49, 48), complex)
    h[:19, :18] = np.triu(rng.normal(size=(19, 18))+1j*rng.normal(size=(19, 18)), -1)
    h[:18, :18] += np.eye(18)*(.191203+.191096j)
    g = np.zeros(49, complex);g[0] = 1
    cases.append((h, g, None))
    # This conditioning would square beyond double precision in normal equations.
    u, _ = np.linalg.qr(rng.normal(size=(17, 9))+1j*rng.normal(size=(17, 9)))
    v, _ = np.linalg.qr(rng.normal(size=(9, 9))+1j*rng.normal(size=(9, 9)))
    bad = (u*np.geomspace(1., 1e-8, 9)) @ v.conj().T
    cases.append((bad, rng.normal(size=17)+1j*rng.normal(size=17), None))
    # A prescribed threshold exercises a truly discarded nonzero singular value.
    cases.append((np.diag([2., 1e-6, 1e-10]).astype(complex), np.ones(3, complex), 1e-8))
    for a, b, cut in cases:
        x, residuals, rank, s = jax.jit(lambda aa, bb: owner.lstsq_local(aa, bb, cut))(a, b)
        expected = np.linalg.lstsq(a, b, rcond=cut)
        tolerance = 5e-8 if np.linalg.cond(a) > 1e7 and expected[2] == a.shape[1] else 3e-11
        np.testing.assert_allclose(x, expected[0], rtol=tolerance, atol=tolerance)
        np.testing.assert_allclose(s, expected[3], rtol=2e-12, atol=3e-15)
        assert int(rank) == expected[2]
        np.testing.assert_allclose(residuals, np.linalg.norm(b-a@np.asarray(x), axis=0, keepdims=(b.ndim == 1))**2,
                                   rtol=max(3e-11, tolerance), atol=2e-13)
        if a is h:
            np.testing.assert_array_equal(np.asarray(x)[18:], 0)
    equality = owner.lstsq_local(jnp.diag(jnp.asarray([2., 1., 0.])), jnp.ones(3), rcond=.5)
    np.testing.assert_allclose(equality[0], [.5, 1., 0.], atol=1e-15)
    assert int(equality[2]) == 2  # JAX includes equality and excludes exact zeros.
    zero = owner.lstsq_local(jnp.zeros((7, 5), complex), jnp.arange(7))
    np.testing.assert_array_equal(zero[0], 0)
    assert int(zero[2]) == 0


def test_qr_algorithm_is_explicit_and_other_legs_preserve_jax(monkeypatch):
    from distrib_la import local_svd as owner
    monkeypatch.setattr(owner, '_process_leg_key', lambda: 'ROCM')
    a = np.array([[2., 1j], [-.5j, 3.], [1., .3]], complex)
    b = np.array([1., 2j, 3.])
    for integer in (np.int32, np.int64):
        raw = np.asarray([[1, 2], [3, 4]], dtype=integer)
        singular = owner.svd_local(raw, compute_uv=False)
        expected_singular = jnp.linalg.svd(raw, compute_uv=False)
        assert singular.dtype == expected_singular.dtype
        np.testing.assert_allclose(singular, expected_singular, rtol=3e-7)
    graph = jax.make_jaxpr(lambda x: owner.svd_local(x, full_matrices=False))(a)
    calls = [eq for eq in graph.jaxpr.eqns if eq.primitive.name == 'svd']
    assert len(calls) == 1 and calls[0].params['algorithm'].value == 'QR'
    expected = jnp.linalg.lstsq(a, b)
    for leg in ('CPU', 'CUDA'):
        monkeypatch.setattr(owner, '_process_leg_key', lambda: leg)
        actual = owner.lstsq_local(a, b)
        for got, want in zip(actual, expected):
            np.testing.assert_array_equal(got, want)
        for got, want in zip(owner.svd_local(a, full_matrices=False),
                             jnp.linalg.svd(a, full_matrices=False)):
            np.testing.assert_array_equal(got, want)


def test_negative_cutoff_empty_and_vector_matrix_rhs(monkeypatch):
    from distrib_la import local_svd as owner
    monkeypatch.setattr(owner, '_process_leg_key', lambda: 'ROCM')
    for a, b in ((np.diag([1., 1e-17]), np.ones(2)),
                  (np.zeros((0, 3)), np.zeros(0)),
                  (np.zeros((3, 0)), np.ones((3, 2))),
                  (np.array([[1, 2], [3, 5], [7, 8]], np.int64), np.ones(3, np.int64))):
        actual = owner.lstsq_local(a, b, rcond=-1.)
        expected = jnp.linalg.lstsq(a, b, rcond=-1.)
        for got, want in zip(actual, expected):
            np.testing.assert_allclose(got, want, rtol=2e-13, atol=2e-13)


# ==========================================================================
# Source: tests/test_rocm_single_eigh_dispatch_cpu.py
# ==========================================================================
import runtime  # noqa: F401
import numpy as np
import pytest


def _owner():
    import jax
    jax.config.update('jax_enable_x64', True)
    from distrib_la import local_eigh as le
    return jax, le


def test_single_matrix_native_promotion_preserves_triangles_and_reflector(monkeypatch):
    jax, le = _owner()
    import jax.numpy as jnp
    monkeypatch.setattr(le, '_process_leg_key', lambda: 'ROCM')
    monkeypatch.setattr(le, 'eigh_local_jacobi', jnp.linalg.eigh)
    row = le.BATCHED_EIGH_ROUTE['ROCM']
    # A small CPU oracle exercises the same production driver; shape-only
    # admission below separately pins the actual measured n=128..3120 window.
    win = row.windows['complex128']._replace(min_n=2)
    monkeypatch.setitem(le.BATCHED_EIGH_ROUTE, 'ROCM', row._replace(
        windows={**row.windows, 'complex128': win}))
    monkeypatch.setattr(le, '_require_target', lambda _target: None)
    received = []

    def native(_target, a, driver, tile):
        received.append((a.shape, driver, tile))
        w, v = jnp.linalg.eigh(a)
        return w, v, jnp.zeros(a.shape[:-2], dtype=jnp.int32)

    monkeypatch.setattr(le, '_batched_call', native)
    rng = np.random.default_rng(318)
    raw = rng.normal(size=(10, 10))+1j*rng.normal(size=(10, 10))
    for uplo, sym in ((None, True), ('L', False), ('U', False)):
        full = ((raw+raw.conj().T)/2 if sym else
                np.tril(raw)+np.tril(raw, -1).conj().T if uplo == 'L' else
                np.triu(raw)+np.triu(raw, 1).conj().T)
        # Hermitian diagonal is real, as required by both LAPACK drivers.
        full[np.diag_indices(10)] = full.diagonal().real
        raw[np.diag_indices(10)] = raw.diagonal().real
        w, v = jax.jit(lambda a: le.eigh_local(a, UPLO=uplo,
                                              symmetrize_input=sym))(jnp.asarray(raw))
        w, v = np.asarray(w), np.asarray(v)
        np.testing.assert_allclose(full @ v, v*w[None], atol=2e-14, rtol=2e-14)
        np.testing.assert_allclose(v.conj().T @ v, np.eye(10), atol=2e-14)
        np.testing.assert_allclose(w, np.linalg.eigvalsh(full), atol=2e-14)
    assert received and all(shape == (1, 10, 10) and driver == 'heevd'
                            for shape, driver, _tile in received)


def test_single_matrix_window_and_workspace_price_are_the_same_owner(monkeypatch):
    jax, le = _owner()
    n = 3072
    row = le.batched_eigh_row((n, n), np.complex128, 'ROCM')
    assert row is not None and row.windows['complex128'].min_batch == 1
    assert le.batched_eigh_row((1, n, n), np.complex128, 'ROCM') == row
    win = row.windows['complex128']
    expected = win.workspace_tiles*n*n*16+n*8  # retained scalar Jacobi allowance
    arena = 29_483_264  # provider reply, deliberately not the former 4-tile guess
    monkeypatch.setattr(le, '_workspace_bytes', lambda *_args: arena)
    assert le.batched_workspace_bytes((n, n), np.complex128, 'ROCM') == arena
    assert le.batched_workspace_bytes((1, n, n), np.complex128, 'ROCM') == arena
    from types import SimpleNamespace
    from distrib_la import workspace
    from jax.sharding import Mesh
    monkeypatch.setattr(workspace, 'mesh_platform', lambda _mesh: 'ROCM')
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape(1,1),('x','y'))
    receipt = workspace._off_cuda(SimpleNamespace(mesh=mesh), 'eigh',
                                  ((n, n),), np.dtype(np.complex128))
    assert receipt['device_bytes'] == expected
    assert 'local_eigh_workspace' in receipt['formula']
    for shape, dtype, platform in (((127, 127), np.complex128, 'ROCM'),
                                    ((3121, 3121), np.complex128, 'ROCM'),
                                    ((n, n), np.float64, 'ROCM'),
                                    ((n, n), np.complex128, 'CUDA'),
                                    ((n, n), np.complex128, 'CPU')):
        assert le.batched_eigh_row(shape, dtype, platform) is None
        assert le.batched_workspace_bytes(shape, dtype, platform) == 0


def test_single_matrix_keeps_native_refusal_and_failure_marking(monkeypatch):
    _jax, le = _owner()
    import jax.numpy as jnp
    import distrib_la.loader as loader
    monkeypatch.setattr(le, '_process_leg_key', lambda: 'ROCM')
    monkeypatch.setattr(le, 'eigh_local_jacobi', lambda a: (
        jnp.full(a.shape[:-1], jnp.nan), jnp.full_like(a, jnp.nan)))
    row = le.BATCHED_EIGH_ROUTE['ROCM']
    win = row.windows['complex128']._replace(min_n=2)
    monkeypatch.setitem(le.BATCHED_EIGH_ROUTE, 'ROCM', row._replace(
        windows={**row.windows, 'complex128': win}))
    a = jnp.asarray([[2., .3j], [-.3j, 4.]], dtype=jnp.complex128)
    monkeypatch.setattr(loader, 'probe_target', lambda *_args: (False, 'deliberately absent'))
    with pytest.raises(RuntimeError, match='GATE batched_eigh_target'):
        le.eigh_local(a)
    monkeypatch.setattr(le, '_require_target', lambda _target: None)
    for silent in (False, True):
        def failed(_target, b, _driver, _tile):
            return (jnp.zeros(b.shape[:-1]), jnp.full_like(b, jnp.nan) if silent
                    else jnp.broadcast_to(jnp.eye(2, dtype=b.dtype), b.shape),
                    jnp.zeros(b.shape[:-2], dtype=jnp.int32) if silent else
                    jnp.ones(b.shape[:-2], dtype=jnp.int32))
        monkeypatch.setattr(le, '_batched_call', failed)
        w, v = le.eigh_local(a)
        assert np.isnan(w).all() and np.isnan(v).all()


def test_single_matrix_retry_uses_same_input_only_after_a_finite_input_failure(monkeypatch):
    jax, le = _owner()
    import jax.numpy as jnp
    monkeypatch.setattr(le, '_process_leg_key', lambda: 'ROCM')
    row = le.BATCHED_EIGH_ROUTE['ROCM']
    monkeypatch.setitem(le.BATCHED_EIGH_ROUTE, 'ROCM', row._replace(windows={
        **row.windows, 'complex128': row.windows['complex128']._replace(min_n=2)}))
    monkeypatch.setattr(le, '_require_target', lambda _target: None)
    retries = []

    def native(_target, a, _driver, _tile):
        w, v = jnp.linalg.eigh(a)
        # The vendor's observed silent mode: finite values, NaN vectors, info=0.
        bad = jnp.real(a[..., 0, 0]) < 0
        return w, jnp.where(bad[..., None, None], jnp.nan, v), jnp.zeros(
            a.shape[:-2], dtype=jnp.int32)

    def jacobi(a):
        jax.debug.callback(lambda x: retries.append(np.asarray(x).copy()), a)
        return jnp.linalg.eigh(a)

    monkeypatch.setattr(le, '_batched_call', native)
    monkeypatch.setattr(le, 'eigh_local_jacobi', jacobi)
    solve = jax.jit(le._solve)
    good = jnp.asarray([[2., .3j], [-.3j, 4.]], dtype=jnp.complex128)
    failed = good - 5 * jnp.eye(2)
    for a in (good, failed):
        w, v = solve(a)
        jax.block_until_ready((w, v))
        np.testing.assert_allclose(a @ v, v * w[None], atol=2e-14)
        np.testing.assert_allclose(v.conj().T @ v, np.eye(2), atol=2e-14)
    invalid = good.at[0, 0].set(jnp.nan)
    w, v = solve(invalid)
    jax.block_until_ready((w, v))
    jax.effects_barrier()
    assert len(retries) == 1
    np.testing.assert_array_equal(retries[0], failed)
    assert not (np.isfinite(w).all() and np.isfinite(v).all())


def test_cpu_and_cuda_dispatch_stays_identical_to_jaxlib(monkeypatch):
    _jax, le = _owner()
    import jax.numpy as jnp
    a = jnp.asarray([[2., .3j], [-.3j, 4.]], dtype=jnp.complex128)
    def forbidden(*_args):
        raise AssertionError('No native ROCm dispatch is allowed on another leg')
    monkeypatch.setattr(le, '_native_batched_eigh', forbidden)
    expected = jnp.linalg.eigh(a)
    for leg in ('CPU', 'CUDA'):
        monkeypatch.setattr(le, '_process_leg_key', lambda: leg)
        actual = le.eigh_local(a)
        for got, want in zip(actual, expected):
            np.testing.assert_array_equal(got, want)


def test_rocm_complex64_keeps_the_previous_solver(monkeypatch):
    _jax, le = _owner()
    import jax.numpy as jnp
    monkeypatch.setattr(le, '_process_leg_key', lambda: 'ROCM')
    def forbidden(*_args):
        raise AssertionError('The measured complex128 retry must not change complex64')
    monkeypatch.setattr(le, 'eigh_local_jacobi', forbidden)
    a = jnp.asarray([[2., .3j], [-.3j, 4.]], dtype=jnp.complex64)
    for got, expected in zip(le._solve(a), jnp.linalg.eigh(a)):
        np.testing.assert_array_equal(got, expected)


# ==========================================================================
# Source: tests/test_native_gate_finite_cpu.py
# ==========================================================================
from types import SimpleNamespace

import numpy as np


def test_native_gate_relative_metrics_reject_poison_and_overflow():
    import jax
    from tests.gates.test_active_local_native_gate import _rel as active_rel
    from tests.gates.test_kconv_xla_gate import _rel as kconv_rel
    from tests.gates.test_kdft_parent_gate import _sharded_rel

    reference = np.array([1 + 2j, -3j])
    for metric in (active_rel, kconv_rel, jax.jit(_sharded_rel)):
        assert float(metric(reference, reference)) == 0
        assert np.isclose(float(metric(reference + .03, reference)), .01)
        assert float(metric(np.zeros(2), np.zeros(2))) == 0
        with np.errstate(over="ignore", invalid="ignore"):
            for value in (np.nan, np.inf, -np.inf):
                poisoned = reference.copy(); poisoned[-1] = value
                assert np.isinf(float(metric(poisoned, reference)))
                assert np.isinf(float(metric(reference, poisoned)))
            huge = np.array([1.7e308 + 1.7e308j])
            assert np.isinf(float(metric(huge, huge)))
            assert np.isinf(float(metric(-huge, huge)))
    for metric in (active_rel, kconv_rel, jax.jit(_sharded_rel)):
        assert np.isinf(metric(reference[:1], reference))


def test_active_gate_refuses_late_nan_metric(monkeypatch, capsys):
    import runtime
    from ffi import gate
    from tests.gates import test_active_local_native_gate as active

    monkeypatch.setattr(runtime, "initialize_communicator_stack", lambda: SimpleNamespace(
        mesh=SimpleNamespace(devices=np.empty((1, 1)))))
    monkeypatch.setattr(gate, "mesh_ffi_platform", lambda mesh: "ROCM")
    monkeypatch.setattr(active, "plan_cases", lambda *args: {})
    exits = []
    monkeypatch.setattr(runtime, "finalize_process", exits.append)
    for pair in ((np.nan, 0.), (0., np.nan), (np.inf, 0.)):
        monkeypatch.setattr(active, "raw_cases", lambda platform: (
            {"late_poison": {"finite_first": (0., 0.), "poisoned_later": pair}}, {}))
        assert active.main() == 1
        assert exits[-1] == 1
        assert "ACTIVE_LOCAL_NATIVE_GATE FAIL" in capsys.readouterr().out


# ==========================================================================
# Source: tests/test_kminor_workspace.py
# ==========================================================================
import ctypes
from pathlib import Path
import subprocess
from types import SimpleNamespace

import jax
import numpy as np
import pytest

from ffi import fft
from ffi.common import ffi_loader
from runtime import aot_memory

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def provider(tmp_path_factory):
    directory = tmp_path_factory.mktemp("kminor_query")
    root = Path(__file__).resolve().parents[2]
    source = directory / "query.cc"
    source.write_text(r'''
#include <xla/ffi/api/ffi.h>
#include "common/c_abi.h"
#include "kdft/kdft_kminor_workspace.h"
namespace ffi = xla::ffi;
extern "C" std::int64_t LRX_C_ENTRY(lrx_kminor_workspace_bytes)(
 int nx,int ny,int nz,int mode,int out,std::int64_t rows,std::int64_t m,int cb) {
 return kdft::kminor_workspace_bytes(nx,ny,nz,mode,out,rows,m,cb);
}
ffi::Error stub(ffi::AnyBuffer, ffi::AnyBuffer, ffi::Result<ffi::AnyBuffer>,
 int64_t,int64_t,int64_t,int64_t) { return ffi::Error::Success(); }
XLA_FFI_DEFINE_HANDLER_SYMBOL(KminorWorkspaceStub, stub,
 ffi::Ffi::Bind().Arg<ffi::AnyBuffer>().Arg<ffi::AnyBuffer>().Ret<ffi::AnyBuffer>()
 .Attr<int64_t>("nkx").Attr<int64_t>("nky").Attr<int64_t>("nkz").Attr<int64_t>("out_layout"));
''')
    library = directory / "query.so"
    subprocess.run(["c++", "-shared", "-fPIC", "-std=c++17", "-O2",
        "-DLORRAX_FFI_ROCM=1", "-I" + jax.ffi.include_dir(),
        "-I" + str(root / "src/ffi/cpp"), str(source), "-o", str(library)],
        check=True, capture_output=True)
    lib = ctypes.CDLL(str(library))
    ffi_loader._bind_c_abi(lib, "ROCM")
    jax.ffi.register_ffi_target("lorrax_kdft_kconv_kminor",
        jax.ffi.pycapsule(lib.KminorWorkspaceStub), platform="cpu")
    return lib


def _compiled(shape, grid, *, layout=1, dtype=np.complex128):
    out = fft.kconv_kminor_out_shape(shape, layout)

    def call(x, k):
        return jax.ffi.ffi_call("lorrax_kdft_kconv_kminor",
            jax.ShapeDtypeStruct(out, x.dtype))(x, k, nkx=np.int64(grid[0]),
            nky=np.int64(grid[1]), nkz=np.int64(grid[2]), out_layout=np.int64(layout))

    return jax.jit(call).lower(jax.ShapeDtypeStruct(shape, dtype),
        jax.ShapeDtypeStruct((shape[1], shape[2], shape[-1]), dtype)).compile()


def test_exact_plan_query_and_refusals(provider, monkeypatch):
    monkeypatch.setattr(ffi_loader, "get_lib", lambda platform: provider)
    # Small single-pass, both split output layouts, both actual native modes,
    # both precisions and differing store strides: use the provider's plan.
    for dtype in (np.complex64, np.complex128):
        for rows in ((1, 16, 16, 2, 2), (3, 15, 17, 2, 2)):
            for grid in ((3, 3, 1), (20, 20, 20)):
                shape = (*rows, int(np.prod(grid)))
                for layout in (0, 1):
                    expected = (int(np.prod(shape))*np.dtype(dtype).itemsize
                                if grid == (20, 20, 20) and layout == 1 else 0)
                    assert fft.kminor_workspace_bytes(grid, shape, dtype,
                        out_layout=layout) == expected
                assert fft.kminor_workspace_bytes(grid, shape, dtype, mode=5,
                                                  out_layout=0) == 0
    assert fft.kminor_workspace_bytes((20, 20, 20), (0, 3, 2, 2, 2, 8000),
                                     np.complex128) == 0
    for mode in (0, 1):
        with pytest.raises(ValueError, match="provider refused"):
            fft.kminor_workspace_bytes((3, 3, 1), (1, 2, 3, 1, 1, 9),
                                       np.complex128, mode=mode)
    with pytest.raises(ValueError, match="provider refused"):
        fft.kminor_workspace_bytes((129, 1, 1), (1, 2, 3, 1, 1, 129), np.complex128)
    with pytest.raises(ValueError, match="provider refused"):
        fft.kminor_workspace_bytes((20, 20, 20), (2**30, 1, 1, 1, 1, 8000), np.complex128)
    with pytest.raises(ValueError, match="invalid local shape"):
        fft.kminor_workspace_bytes((3, 3, 1), (1, 2, 3, 1, 1, 8), np.complex128)
    monkeypatch.setattr(ffi_loader, "get_lib", lambda platform: SimpleNamespace())
    with pytest.raises(RuntimeError, match="rebuild.*new build directory"):
        fft.kminor_workspace_bytes((20, 20, 20), (1, 2, 3, 1, 1, 8000), np.complex128)


def test_compiled_local_hlo_and_large_abstract_batch(provider, monkeypatch):
    monkeypatch.setattr(ffi_loader, "get_lib", lambda platform: provider)
    for shape, dtype in (((1, 16, 16, 2, 2, 8000), np.complex128),
                         ((16, 32, 48, 2, 2, 8000), np.complex128),
                         ((2, 15, 17, 2, 2, 8000), np.complex64)):
        executable = _compiled(shape, (20, 20, 20), dtype=dtype)
        expected = int(np.prod(shape))*np.dtype(dtype).itemsize
        price = aot_memory.aot_kernel_peak_bytes(executable, platform="cpu")
        assert price.native_scratch == expected
        assert price.total == price.compiled_peak + expected
        assert price.resident_increment == executable.memory_analysis().output_size_in_bytes + expected
        # Repeated calls in a serialized executable need the maximum scratch,
        # not another allocation per call or a whole global-shape estimate.
        assert aot_memory.native_fft_workspace_bytes(executable.as_text()*2) == expected
        for bad in (executable.as_text().replace("out_layout = 1 : i64", "out_layout = ?"),
                    executable.as_text().replace("c64[", "f64[").replace("c128[", "f64[")):
            with pytest.raises(aot_memory.NativeFftQueryError, match="cannot parse"):
                aot_memory.native_fft_workspace_bytes(bad)
    for layout in (0, 1):
        ex = _compiled((1, 2, 3, 1, 1, 9), (3, 3, 1), layout=layout)
        assert aot_memory.aot_kernel_peak_bytes(ex, platform="cpu").native_scratch == 0
    ex = _compiled((1, 16, 16, 2, 2, 8000), (20, 20, 20), layout=0)
    assert aot_memory.aot_kernel_peak_bytes(ex, platform="cpu").native_scratch == 0
    # CUDA mathdx and CPU/XLA calls have no native k-minor arena allocation.
    assert aot_memory.native_fft_workspace_bytes('custom_call_target="lorrax_mathdx_kconv_kminor"') == 0
    assert aot_memory.native_fft_workspace_bytes('ROOT %x = c128[8] parameter(0)') == 0
    fft_hlo = '%fft = c128[2,20,20,20]{3,2,1,0} fft(%x), fft_type=FFT, fft_length={20,20,20}'
    ex = _compiled((1, 16, 16, 2, 2, 8000), (20, 20, 20))
    fake = SimpleNamespace(memory_analysis=lambda: SimpleNamespace(
        temp_size_in_bytes=100, argument_size_in_bytes=200, output_size_in_bytes=300,
        alias_size_in_bytes=0), as_text=lambda: ex.as_text() + fft_hlo)
    monkeypatch.setattr(aot_memory, "_fft_plan_api", lambda platform: "cufft")
    monkeypatch.setattr(aot_memory, "query_cufft_workspace_bytes", lambda specs, api: 200_000_000)
    price = aot_memory.aot_kernel_peak_bytes(fake, platform="cuda")
    assert price.cufft_scratch == 200_000_000
    assert price.native_scratch == 131_072_000
    assert price.total == 600 + 200_000_000


# ==========================================================================
# Source: tests/test_mathdx_root_path.py
# ==========================================================================
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def _owner__mathdx_root_path():
    # Run the actual stdlib-only owner; importing the FFT router would load
    # JAX just to test filesystem metadata on a login host.
    source = Path(__file__).parents[2] / "src/ffi/fft.py"
    tree = ast.parse(source.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == "mathdx_root")
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["mathdx_root"]


def test_mathdx_header_root_aliases_and_distinct_wheels(tmp_path, monkeypatch):
    roots = [tmp_path / name for name in ("wheel_a", "wheel_b")]
    for root in roots:
        (root / "include").mkdir(parents=True)
        (root / "include/cufftdx.hpp").write_text("same header contents\n")
    aliases = [tmp_path / "checkout_a", tmp_path / "checkout_b"]
    for alias in aliases:
        alias.symlink_to(roots[0], target_is_directory=True)
    observed = []
    for location in (*aliases, roots[1]):
        monkeypatch.setattr(importlib.util, "find_spec", lambda name, p=location:
                            SimpleNamespace(submodule_search_locations=[str(p)]))
        observed.append(_owner__mathdx_root_path()())
    assert observed[0] == observed[1] == str(roots[0].resolve())
    # Equal contents do not merge genuinely different physical wheel roots.
    assert observed[2] == str(roots[1].resolve()) != observed[0]
    monkeypatch.setattr(importlib.util, "find_spec", lambda name:
                        SimpleNamespace(submodule_search_locations=[str(tmp_path / "absent")]))
    with pytest.raises(RuntimeError, match="GATE mathdx-headers"):
        _owner__mathdx_root_path()()


# ==========================================================================
# Builder 1: H100/GH200/Blackwell/ROCm portability & FFI GPU wiring tests
# ==========================================================================


def test_cmake_and_build_scripts_portability():
    root = Path(__file__).parents[2]
    cmake = (root / "src/ffi/cpp/CMakeLists.txt").read_text()
    build_sh = (root / "src/ffi/cpp/build.sh").read_text()
    select_sh = (root / "src/ffi/cpp/select_gpu.sh").read_text()

    # A1: aarch64/x86_64 parameterization + CUDA >= 12.8 arch guard + CUDA 13 probe.
    for token in ("CMAKE_SYSTEM_PROCESSOR", "Linux_aarch64", "sbsa-linux",
                  "aarch64-linux-gnu", "CMAKE_CUDA_COMPILER_VERSION",
                  'VERSION_GREATER_EQUAL "12.8"', "100-real;120",
                  "/usr/local/cuda-13.*"):
        assert token in cmake, f"missing {token!r} in CMakeLists.txt"
    assert "sbsa-linux" in build_sh and "uname -m" in build_sh
    assert "ROCR_VISIBLE_DEVICES" in select_sh and "HIP_VISIBLE_DEVICES" in select_sh

    # Shell syntax checks.
    for rel in ("src/ffi/cpp/build.sh", "src/ffi/cpp/select_gpu.sh"):
        res = subprocess.run(["bash", "-n", str(root / rel)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr


def test_select_gpu_sh_cuda_and_rocm_visibility():
    root = Path(__file__).parents[2]
    script = str(root / "src/ffi/cpp/select_gpu.sh")
    base_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}

    # CUDA explicit list selects local rank index without leaking ROCm vars.
    res = subprocess.run(
        ["bash", script, "env"],
        env={**base_env, "SLURM_LOCALID": "2", "CUDA_VISIBLE_DEVICES": "4,5,6,7"},
        capture_output=True, text=True, check=True,
    )
    out = dict(line.split("=", 1) for line in res.stdout.splitlines() if "=" in line)
    assert out["CUDA_VISIBLE_DEVICES"] == "6"
    assert "ROCR_VISIBLE_DEVICES" not in out

    # ROCm: ROCR_VISIBLE_DEVICES exported and HIP_VISIBLE_DEVICES unset to avoid double filtering.
    res = subprocess.run(
        ["bash", script, "env"],
        env={**base_env, "SLURM_LOCALID": "1",
             "ROCR_VISIBLE_DEVICES": "2,3,4,5", "HIP_VISIBLE_DEVICES": "0,1"},
        capture_output=True, text=True, check=True,
    )
    out = dict(line.split("=", 1) for line in res.stdout.splitlines() if "=" in line)
    assert out["ROCR_VISIBLE_DEVICES"] == "3"
    assert "HIP_VISIBLE_DEVICES" not in out

    # ROCm fallback when only HIP_VISIBLE_DEVICES is present.
    res = subprocess.run(
        ["bash", script, "env"],
        env={**base_env, "SLURM_LOCALID": "1", "HIP_VISIBLE_DEVICES": "5,7"},
        capture_output=True, text=True, check=True,
    )
    out = dict(line.split("=", 1) for line in res.stdout.splitlines() if "=" in line)
    assert out["HIP_VISIBLE_DEVICES"] == "7"
    assert "ROCR_VISIBLE_DEVICES" not in out


def test_dmma_sm_gating_and_hopper_sources():
    root = Path(__file__).parents[2]
    ag_host = (root / "src/ffi/cpp/active_gemm/active_gemm_device_ffi.cc").read_text()
    ag_kern = (root / "src/ffi/cpp/active_gemm/active_gemm_kernel.h").read_text()
    as_kern = (root / "src/ffi/cpp/active_subspace/active_dev_kernel.h").read_text()
    kconv_outer = (root / "src/ffi/cpp/cufft/kconv_outer_cuda_ffi.cc").read_text()
    mathdx_cc = (root / "src/ffi/cpp/cufft/kconv_mathdx_cuda_ffi.cc").read_text()

    assert "sm == 80 || sm == 90 || sm == 100" in ag_host
    assert "if (sm == 90 || sm == 100)" in ag_host
    assert "gfx950" in ag_host
    assert "tm = 128;" in ag_host and "for (int s = 6; s >= 4; --s)" in ag_host
    assert "__CUDA_ARCH__ != 800 && __CUDA_ARCH__ != 900 && __CUDA_ARCH__ != 1000" in ag_kern
    assert "STAGES >= 2 && STAGES <= 6" in ag_kern
    assert "__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000" in as_kern
    assert "has_full_rate_dmma" in kconv_outer
    assert "sm == 80 || sm == 90 || sm == 100" in kconv_outer
    assert "__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000" in kconv_outer
    for label, text in (("active_gemm_device_ffi.cc", ag_host),
                        ("active_gemm_kernel.h", ag_kern),
                        ("active_dev_kernel.h", as_kern),
                        ("kconv_outer_cuda_ffi.cc", kconv_outer)):
        assert ">= 800" not in text, f"broad >= 800 guard must stay absent in {label}"
    assert "pair_smem_budget" in mathdx_cc and "plane_group_budget" in mathdx_cc


def test_mathdx_version_floor_and_node_devices_detection(monkeypatch):
    from ffi import fft
    import lxkit
    from lxkit import legs

    assert fft.PAIR_MATHDX_WHEELS == ("25.6.0",)
    assert fft._mathdx_wheel_supported("25.6.0")
    assert fft._mathdx_wheel_supported("25.10.0")
    assert fft._mathdx_wheel_supported("26.1.0")
    assert not fft._mathdx_wheel_supported("25.5.0")
    assert not fft._mathdx_wheel_supported("24.12.0")
    assert not fft._mathdx_wheel_supported("not-a-version")

    assert lxkit.LEGS["CUDA"].node_devices == 4
    assert lxkit.detect_node_devices("CPU") == 1
    for var in ("SLURM_GPUS_ON_NODE", "SLURM_GPUS_PER_NODE", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("SLURM_GPUS_ON_NODE", "8")
    assert legs.detect_node_devices("CUDA") == 8
    monkeypatch.delenv("SLURM_GPUS_ON_NODE")
    monkeypatch.setenv("SLURM_GPUS_PER_NODE", "gpu:h100:8(x2)")
    assert legs.detect_node_devices("CUDA") == 8
    monkeypatch.delenv("SLURM_GPUS_PER_NODE")
    # SLURM_JOB_GPUS / SLURM_STEP_GPUS are comma-separated ordinal lists, not counts.
    monkeypatch.setenv("SLURM_JOB_GPUS", "0")
    assert legs.detect_node_devices("CUDA") == 1
    monkeypatch.setenv("SLURM_JOB_GPUS", "3")
    assert legs.detect_node_devices("CUDA") == 1
    monkeypatch.setenv("SLURM_JOB_GPUS", "0,1,2,3,4,5")
    assert legs.detect_node_devices("CUDA") == 6
    monkeypatch.delenv("SLURM_JOB_GPUS")
    monkeypatch.setenv("SLURM_STEP_GPUS", "0,1,2,3")
    assert legs.detect_node_devices("CUDA") == 4


def test_cusolvermp_info_negative_agreement_and_ctx_cleanup_cpp(tmp_path):
    """Compile and run C++ behavioral checks for B1 (info.h) and B3/B4 cleanup hooks."""
    root = Path(__file__).parents[2]
    stubs = tmp_path / "stubs"
    (stubs / "nvtx3").mkdir(parents=True)
    (stubs / "nvtx3" / "nvToolsExt.h").write_text(
        "#pragma once\ninline void nvtxRangePushA(const char*) {}\ninline void nvtxRangePop() {}\n"
    )
    (stubs / "cuda_runtime.h").write_text(r"""
#pragma once
#include <cstddef>
#include <cstring>
using cudaError_t = int;
using cudaStream_t = void*;
using cudaEvent_t = void*;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorMemoryAllocation = 2;
constexpr unsigned int cudaStreamNonBlocking = 1;
constexpr unsigned int cudaEventDisableTiming = 2;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };
enum cudaDeviceAttr { cudaDevAttrMultiProcessorCount = 16, cudaDevAttrComputeCapabilityMajor = 75, cudaDevAttrComputeCapabilityMinor = 76 };
inline const char* cudaGetErrorName(cudaError_t) { return "cudaSuccess"; }
inline const char* cudaGetErrorString(cudaError_t) { return "ok"; }
inline cudaError_t cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr, int) { *v = 0; return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int) { return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int = 0) { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int) { return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaMalloc(void**, size_t) { return cudaSuccess; }
inline cudaError_t cudaMallocHost(void**, size_t) { return cudaSuccess; }
inline cudaError_t cudaFreeHost(void*) { return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void*, int, size_t, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) { std::memcpy(dst, src, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy2DAsync(void*, size_t, const void*, size_t, size_t, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaPeekAtLastError() { return cudaSuccess; }
""")
    (stubs / "cublas_v2.h").write_text(r"""
#pragma once
#include "cuda_runtime.h"
using cublasStatus_t = int;
using cublasHandle_t = void*;
constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = 0;
enum cublasOperation_t { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 };
enum cublasPointerMode_t { CUBLAS_POINTER_MODE_HOST = 0 };
struct cuDoubleComplex { double x; double y; };
inline cublasStatus_t cublasCreate(cublasHandle_t*) { return 0; }
inline cublasStatus_t cublasSetStream(cublasHandle_t, cudaStream_t) { return 0; }
inline cublasStatus_t cublasSetPointerMode(cublasHandle_t, cublasPointerMode_t) { return 0; }
inline cublasStatus_t cublasDgeam(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, const double*, const double*, int, const double*, const double*, int, double*, int) { return 0; }
inline cublasStatus_t cublasZgeam(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, const cuDoubleComplex*, const cuDoubleComplex*, int, const cuDoubleComplex*, const cuDoubleComplex*, int, cuDoubleComplex*, int) { return 0; }
""")
    (stubs / "cublasmp.h").write_text(r"""
#pragma once
using cublasMpHandle_t = void*;
using cublasMpGrid_t = void*;
""")
    (stubs / "nccl.h").write_text(r"""
#pragma once
#include "cuda_runtime.h"
#include <algorithm>
#include <vector>
using ncclResult_t = int;
using ncclComm_t = void*;
constexpr ncclResult_t ncclSuccess = 0;
enum ncclDataType_t { ncclInt32 = 2, ncclInt = 2 };
enum ncclRedOp_t { ncclSum = 0, ncclMax = 2, ncclMin = 3 };
inline const char* ncclGetErrorString(ncclResult_t) { return "ok"; }
extern int g_allreduce_calls;
extern std::vector<int> g_peer_values;
inline ncclResult_t ncclAllReduce(const void* sendbuf, void* recvbuf, size_t count,
                                  ncclDataType_t, ncclRedOp_t op, ncclComm_t, cudaStream_t) {
    ++g_allreduce_calls;
    const int* in = static_cast<const int*>(sendbuf);
    int* out = static_cast<int*>(recvbuf);
    for (size_t i = 0; i < count; ++i) {
        int v = in[i];
        if (i < g_peer_values.size()) {
            v = (op == ncclMax) ? std::max(v, g_peer_values[i]) : std::min(v, g_peer_values[i]);
        }
        out[i] = v;
    }
    return ncclSuccess;
}
""")
    (stubs / "cusolverMp.h").write_text(r"""
#pragma once
#include "nccl.h"
using cusolverMpHandle_t = void*;
using cusolverMpGrid_t = void*;
""")
    (stubs / "mpi.h").write_text("#pragma once\nusing MPI_Comm = int;\nconstexpr MPI_Comm MPI_COMM_NULL = 0;\n")

    harness = tmp_path / "harness.cc"
    harness.write_text(r"""
#include <cassert>
#include <string>
#include <vector>
#include "cusolvermp/info.h"
#include "mesh/ctx.h"

int g_allreduce_calls = 0;
std::vector<int> g_peer_values;

static int g_mesh_cleanups = 0;
static void on_mesh_destroy(lorrax_ffi::mesh::MeshCtx*) { ++g_mesh_cleanups; }

int main() {
    using namespace lorrax_ffi::cusolvermp;
    LorraxCusolverMpCtx ctx{};
    int d_info[2] = {0, 0};
    ctx.d_info = d_info;

    // 1. Peer rank reports negative info = -3 while local rank has 0: must fail with argument 3 in 1 collective!
    d_info[0] = 0;
    g_peer_values = {-3, 3};
    g_allreduce_calls = 0;
    auto err = read_info(&ctx, "test_neg", "singular", 64, 32);
    assert(err.failure() && g_allreduce_calls == 1);
    assert(err.message().find("argument 3 is invalid") != std::string::npos);

    // 2. Peer rank reports positive info = 7 while local has 0: must fail at index 7 in 1 collective.
    d_info[0] = 0;
    g_peer_values = {7, -7};
    g_allreduce_calls = 0;
    err = read_info(&ctx, "test_pos", "singular", 64, 32);
    assert(err.failure() && g_allreduce_calls == 1);
    assert(err.message().find("singular at index 7") != std::string::npos);

    // 3. All-zero info succeeds in 1 collective.
    d_info[0] = 0;
    g_peer_values = {0, 0};
    g_allreduce_calls = 0;
    err = read_info(&ctx, "test_ok", "singular", 64, 32);
    assert(err.success() && g_allreduce_calls == 1);

    // 4. Batched read_infos_agreed: slot 0 ok (0), slot 1 peer negative (-4), slot 2 positive (5).
    int batch_buf[6] = {0, 0, 0, 0, 0, 0};
    g_peer_values = {0, -4, 5, 0, 4, -5};
    g_allreduce_calls = 0;
    std::vector<int> out;
    err = read_infos_agreed(&ctx, batch_buf, 3, "test_batch", &out);
    assert(err.success() && g_allreduce_calls == 1);
    assert(out.size() == 3 && out[0] == 0 && out[1] == -4 && out[2] == 5);

    // 5. info_error handles INT_MIN without signed overflow UB.
    auto min_err = info_error(&ctx, "test_min", "singular", INT_MIN, 64, 32);
    assert(min_err.failure());
    assert(min_err.message().find("argument 2147483648 is invalid") != std::string::npos);

    // 6. Mesh cleanup hooks execute on context teardown.
    lorrax_ffi::mesh::register_mesh_cleanup_hook(on_mesh_destroy);
    lorrax_ffi::mesh::MeshCtx mctx{};
    lorrax_ffi::mesh::run_mesh_cleanup_hooks(&mctx);
    assert(g_mesh_cleanups == 1);
    return 0;
}
""")
    exe = tmp_path / "harness"
    comp = subprocess.run(
        ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-DLORRAX_FFI_CUDA=1",
         "-isystem", jax.ffi.include_dir(), "-isystem", str(stubs),
         f"-I{root / 'src/ffi/cpp'}", str(harness), "-o", str(exe)],
        capture_output=True, text=True,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr


def test_lu_workspace_query_agrees_cap_and_restores_room(monkeypatch):
    from distrib_la import _cusolvermp, workspace

    posted = []
    current_room = [0]
    vendor_calls = []

    def fake_current(side, cols):
        return current_room[0]

    def fake_post(n, nrhs, cap, *, mesh=None, room=None):
        posted.append(cap)
        current_room[0] = cap
        return True

    def fake_vendor(ctx, op, sizes, dtype_str):
        vendor_calls.append((op, sizes, current_room[0]))
        return 4096 + current_room[0], 256

    monkeypatch.setattr(_cusolvermp, "has_context", lambda *_a, **_kw: True)
    monkeypatch.setattr(_cusolvermp, "get_or_init_context", lambda mesh, col_major=False: 777)
    monkeypatch.setattr(_cusolvermp, "lu_layout", lambda n, px, py, room: (n, 32, 32))
    monkeypatch.setattr(_cusolvermp, "rhs_layout", lambda nrhs, py, cyclic: (nrhs, 32))
    monkeypatch.setattr(_cusolvermp, "current_getrs_room", fake_current)
    monkeypatch.setattr(_cusolvermp, "post_getrs_room", fake_post)
    monkeypatch.setattr(workspace, "_vendor_query_uncached", fake_vendor)

    # Simulate multi-rank agreement lowering cap from 2048 -> 1024 and verifying cache agreement.
    agree_calls = []

    def fake_agree(v, *, tag="lu_query"):
        agree_calls.append((tag, v))
        if tag == "lu_post":
            return v
        return min(v, 1024) if v > 1 else v

    monkeypatch.setattr(workspace, "_agree_min_int", fake_agree)
    workspace._vendor_query.cache_clear()
    try:
        mesh = SimpleNamespace(shape={"x": 2, "y": 2})
        # First query: cache miss -> posts agreed_cap=1024, queries, restores prev_room=0.
        got1 = workspace.lu_workspace_query(mesh, 64, 16, np.complex128, 2048)
        assert got1 == 4096 + 1024
        assert posted == [1024, 0]
        assert current_room[0] == 0
        assert len(vendor_calls) == 1

        # Second query with same agreed_cap: collective hit -> skips native query.
        got2 = workspace.lu_workspace_query(mesh, 64, 16, np.complex128, 2048)
        assert got2 == got1
        assert len(vendor_calls) == 1

        # Simulate another rank missing cache (agree_min returns 0 on hit flag): must re-enter query!
        monkeypatch.setattr(
            workspace, "_agree_min_int",
            lambda v, *, tag="lu_query": v if tag == "lu_post" else (0 if v == 1 else min(v, 1024)),
        )
        got3 = workspace.lu_workspace_query(mesh, 64, 16, np.complex128, 2048)
        assert got3 == got1
        assert len(vendor_calls) == 2
    finally:
        workspace._vendor_query.cache_clear()


def test_lu_workspace_query_lockstep_post_room_asymmetric_ranks(monkeypatch):
    """Asymmetric per-rank initial rooms must still invoke post_getrs_room in lockstep."""
    import threading
    from distrib_la import _cusolvermp, workspace

    tl = threading.local()
    rank_rooms = {0: 7 << 30, 1: 5 << 30}
    rank_posts = {0: [], 1: []}
    barrier = threading.Barrier(2)
    shared = []
    shared_lock = threading.Lock()

    def collective_min(v, *, tag="lu_query"):
        assert int(v) >= 0, f"memory._agree forbids negative values: got {v!r} for {tag!r}"
        with shared_lock:
            shared.append(int(v))
        barrier.wait()
        with shared_lock:
            ans = min(shared)
        barrier.wait()
        if tl.rank == 0:
            with shared_lock:
                shared.clear()
        barrier.wait()
        return ans

    def fake_current(side, cols):
        return rank_rooms[tl.rank]

    def fake_post(n, nrhs, cap, *, mesh=None, room=None):
        rank_posts[tl.rank].append(cap)
        rank_rooms[tl.rank] = cap
        return True

    monkeypatch.setattr(_cusolvermp, "has_context", lambda *_a, **_kw: True)
    monkeypatch.setattr(_cusolvermp, "get_or_init_context", lambda mesh, col_major=False: 999)
    monkeypatch.setattr(_cusolvermp, "lu_layout", lambda n, px, py, room: (n, 32, 32))
    monkeypatch.setattr(_cusolvermp, "rhs_layout", lambda nrhs, py, cyclic: (nrhs, 32))
    monkeypatch.setattr(_cusolvermp, "current_getrs_room", fake_current)
    monkeypatch.setattr(_cusolvermp, "post_getrs_room", fake_post)
    monkeypatch.setattr(workspace, "_vendor_query_uncached", lambda ctx, op, sizes, dt: (4096, 256))
    monkeypatch.setattr(workspace, "_agree_min_int", collective_min)

    errors = []
    mesh = SimpleNamespace(shape={"x": 2, "y": 1})
    workspace._vendor_query.cache_clear()
    try:
        def run_rank(r):
            tl.rank = r
            try:
                got = workspace.lu_workspace_query(mesh, 64, 16, np.complex128, rank_rooms[r])
                assert got == 4096
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=run_rank, args=(r,)) for r in (0, 1)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        # Rank 0 had prev=7G != agreed=5G; Rank 1 had prev=5G == agreed=5G.
        # BOTH ranks MUST call post_getrs_room twice so C++ lu::room_epoch stays identical!
        assert len(rank_posts[0]) == len(rank_posts[1]) == 2
        assert rank_posts[0] == [5 << 30, 7 << 30]
        assert rank_posts[1] == [5 << 30, 5 << 30]
        assert rank_rooms == {0: 7 << 30, 1: 5 << 30}
    finally:
        workspace._vendor_query.cache_clear()


def test_plan_room_class_thread_isolation():
    import importlib
    import threading
    plan_mod = importlib.import_module("distrib_la.plan")

    cache = {}
    errors = []

    def worker(idx):
        try:
            for r in (100 + idx, 500 + idx):
                def build(room=r):
                    ok = plan_mod.room_test(lambda x: x >= 300, room)
                    return ("big" if ok else "small", idx)
                val = plan_mod.room_class(cache, ("k", idx), r, build)
                assert val == ("big" if r >= 300 else "small", idx)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert not plan_mod._ROOM_TESTS


def test_aot_memory_bounded_wrapper_cache_evicts_and_collects():
    import gc
    import weakref
    from runtime import aot_memory

    cache = aot_memory._BoundedWrapperCache(maxsize=4)
    refs = []
    targets = []
    for i in range(10):
        def make_closure(v=i):
            return lambda x: x + v
        fn = make_closure()
        refs.append(weakref.ref(fn))

        class Target:
            pass

        tgt = Target()
        aot_memory._COMPILED_CACHE[tgt] = {"sig": i}
        targets.append(weakref.ref(tgt))
        cache.put((fn, ()), tgt)

    assert len(cache) == 4
    gc.collect()
    # The first 6 closures & targets were evicted and garbage-collected (no strong-ref cycle!).
    assert all(r() is None for r in refs[:6])
    assert all(t() is None for t in targets[:6])
    assert all(r() is not None for r in refs[6:])

    # Concurrent-put race: existing key must keep the first winner, not overwrite it.
    first_winner = object()
    second_contender = object()
    assert cache.put(("dup", ()), first_winner) is first_winner
    assert cache.put(("dup", ()), second_contender) is first_winner
    assert cache.get(("dup", ())) is first_winner

    # Evicting / clearing non-weakrefable targets (e.g. ints) must never raise TypeError.
    nw_cache = aot_memory._BoundedWrapperCache(maxsize=1)
    nw_cache.put("a", 12345)
    nw_cache.put("b", 67890)
    nw_cache.clear()


def test_local_device_ordinal_resolution(monkeypatch):
    from ffi import fft
    from runtime import xla_memory

    # Uninitialized JAX fallback: reads CUDA_VISIBLE_DEVICES / SLURM_LOCALID cleanly.
    monkeypatch.setattr(fft, "_cuda_local_hardware_id", lambda: None, raising=False)
    for var in ("CUDA_VISIBLE_DEVICES", "SLURM_LOCALID", "LOCAL_RANK", "OMPI_COMM_WORLD_LOCAL_RANK"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert fft._resolve_local_cuda_ordinal(None) == 0
    assert xla_memory._resolve_local_device_ordinal(None, visible_envs=("CUDA_VISIBLE_DEVICES",)) == 0

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    monkeypatch.setenv("SLURM_LOCALID", "2")
    assert fft._resolve_local_cuda_ordinal(None) == 2
    assert xla_memory._resolve_local_device_ordinal(None, visible_envs=("CUDA_VISIBLE_DEVICES",)) == 2

    # Explicit ordinal is always honored verbatim.
    assert fft._resolve_local_cuda_ordinal(1) == 1
    assert xla_memory._resolve_local_device_ordinal(3, visible_envs=("CUDA_VISIBLE_DEVICES",)) == 3

    # Initialized GPU backend device local_hardware_id takes precedence over env fallback.
    monkeypatch.setattr(jax, "local_devices", lambda: [SimpleNamespace(platform="gpu", local_hardware_id=3)])
    assert fft._resolve_local_cuda_ordinal(None) == 3
    assert xla_memory._resolve_local_device_ordinal(None, visible_envs=("CUDA_VISIBLE_DEVICES",)) == 3


# ==========================================================================
# Subprocess / CLI entry points
# ==========================================================================

# From tests/test_rocm_dyson_room_cpu.py
if __name__ == "__main__" and "--controls" in sys.argv:
    _controls()
