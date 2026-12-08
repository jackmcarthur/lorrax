"""Shared fixtures and synthetic builders for LORRAX subsystem regression suites.

Centralizes mesh construction, sharded placement/gather (via ``common.collectives``
— never raw ``jax.device_put``), HLO inspection, synthetic WFN/BSE/symmetry/SVD
fixtures, and C++ probe compilation across ``tests/test_subsys_*.py``.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Import runtime before numpy/jax/h5py (enforced by tools/lint/test_runtime_first.py).
import runtime  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
SERVICES = REPO / "services"

os.environ.setdefault("JAX_ENABLE_X64", "1")
if os.environ.get("JAX_PLATFORMS", "").lower() in ("", "cpu"):
    _xf = os.environ.get("XLA_FLAGS", "")
    if "--xla_force_host_platform_device_count" not in _xf:
        os.environ["XLA_FLAGS"] = (_xf + " --xla_force_host_platform_device_count=4").strip()

import h5py  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

jax.config.update("jax_enable_x64", True)

from common.collectives import device_put_process_local, gather_to_host  # noqa: E402

_STACK = (
    runtime.initialize_communicator_stack()
    if int(os.environ.get("SLURM_NTASKS", "1")) > 1 else None
)
_MESH_CACHE: dict[tuple[int, int], Mesh] = {}


def make_mesh(px: int = 2, py: int = 2) -> Mesh:
    """Return a cached 2D ``('x', 'y')`` Mesh using available local devices."""
    key = (int(px), int(py))
    if key in _MESH_CACHE:
        return _MESH_CACHE[key]
    devs = jax.devices()
    need = key[0] * key[1]
    if len(devs) < need:
        pytest.skip(f"Need {need} JAX devices for {px}x{py} mesh; found {len(devs)}")
    mesh = Mesh(np.array(devs[:need]).reshape(key), ("x", "y"))
    _MESH_CACHE[key] = mesh
    return mesh


def mesh_2x2() -> Mesh:
    return make_mesh(2, 2)


def mesh_1x1() -> Mesh:
    return make_mesh(1, 1)


def mesh_1x4() -> Mesh:
    return make_mesh(1, 4)


def mesh_2x1() -> Mesh:
    return make_mesh(2, 1)


def is_cuda_mesh(mesh: Mesh) -> bool:
    return any(d.platform in ("gpu", "cuda", "rocm") for d in mesh.devices.flat)


@contextlib.contextmanager
def patched(obj, **attrs):
    sentinel = object()
    old = {k: getattr(obj, k, sentinel) for k in attrs}
    for k, v in attrs.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            if v is sentinel:
                delattr(obj, k)
            else:
                setattr(obj, k, v)


@pytest.fixture(autouse=True)
def _cpu_disable_bands_gemm_ffi(monkeypatch):
    if jax.default_backend() == "cpu":
        monkeypatch.setenv("LORRAX_BANDS_GEMM_FFI", "0")


def put(arr, mesh_or_sharding, spec=None):
    """Place ``arr`` onto ``NamedSharding`` or ``(mesh, spec)`` via ``device_put_process_local``."""
    sh = (
        mesh_or_sharding
        if isinstance(mesh_or_sharding, NamedSharding)
        else NamedSharding(mesh_or_sharding, P() if spec is None else spec)
    )
    return device_put_process_local(np.asarray(arr), sh)


def put_rep(arr, mesh: Mesh):
    return put(arr, NamedSharding(mesh, P()))


def gather(arr) -> np.ndarray:
    return np.asarray(gather_to_host(arr))


def cgrand(rng: np.random.Generator, *shape: int, scale: float = 1.0) -> np.ndarray:
    """Complex128 standard-normal array scaled by ``scale``."""
    return ((rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * scale).astype(
        np.complex128
    )


def rel_err(got, ref, floor: float = 1e-30) -> float:
    a, b = np.asarray(got), np.asarray(ref)
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), floor))


def hlo_text(jitted_fn, *args, **kwargs) -> str:
    """Return StableHLO/HLO text for ``jitted_fn.lower(*args, **kwargs)``."""
    return jitted_fn.lower(*args, **kwargs).as_text()


def disable_cpu_gemm_ffi(monkeypatch) -> None:
    """Fallback to XLA matmul on CPU hosts lacking compiled ``liblorrax_ffi_host.so``."""
    if jax.default_backend() == "cpu":
        monkeypatch.setenv("LORRAX_BANDS_GEMM_FFI", "0")


def _lazy_import_driver(mod_name: str):
    """Lazily import a driver module whose import may trigger FFI runtime checks."""
    import importlib

    try:
        return importlib.import_module(mod_name)
    except Exception as exc:
        msg = str(exc)
        if any(tok in msg for tok in (
            "liblorrax_ffi_host.so",
            "FfiLibraryNotBuilt",
            "GATE kconv-target",
            "xla_cuda",
            "jax-support.version",
        )):
            pytest.skip(f"{mod_name} import requires native runtime/FFI stack: {msg.splitlines()[0]}")
        raise


def import_bse_jax():
    """Lazily import ``bse.bse_jax`` so pytest collection never aborts without host FFI."""
    return _lazy_import_driver("bse.bse_jax")


def import_exciton_bands():
    """Lazily import ``bse.exciton_bands`` so pytest collection never aborts without host FFI."""
    return _lazy_import_driver("bse.exciton_bands")


def toy_bse_deck(lines: list[str] | tuple[str, ...] = ()) -> str:
    """Write a temporary minimal BSE input deck matching ``_toy_deck`` and return its path."""
    import tempfile

    fd = tempfile.NamedTemporaryFile("w", suffix=".in", delete=False)
    fd.write(
        "[cohsex]\nsys_dim = 3\nnval = 5\nncond = 5\nnumber_bands = 100\n"
        "centroids_file = centroids_frac.txt\n"
        "number_val_bands_fine = 4\nnumber_cond_bands_fine = 4\n"
        + "".join(f"{line}\n" for line in lines)
    )
    fd.close()
    return fd.name


def make_mat_with_svals(
    rng: np.random.Generator, m: int, n: int, svals, dtype=np.complex128
) -> np.ndarray:
    """Construct an ``(m, n)`` matrix with exact singular values ``svals``."""
    s = np.asarray(svals, dtype=np.float64)
    r = int(s.size)
    if np.issubdtype(dtype, np.complexfloating):
        A = cgrand(rng, m, r)
        B = cgrand(rng, n, r)
    else:
        A = rng.standard_normal((m, r))
        B = rng.standard_normal((n, r))
    U, _ = np.linalg.qr(A)
    V, _ = np.linalg.qr(B)
    return ((U[:, :r] * s[None, :]) @ V[:, :r].conj().T).astype(dtype)


def make_minimal_wfn_h5(
    path: str | Path,
    *,
    nk: int = 2,
    nb: int = 8,
    nspin: int = 1,
    nspinor: int = 1,
    celvol: float = 200.0,
    kgrid=(2, 1, 1),
    rk=None,
    bvec=None,
    ifmax: int = 4,
    ngk: int = 12,
) -> Path:
    """Write a minimal valid BerkeleyGW-format ``WFN.h5`` for unit tests."""
    p = Path(path)
    kgrid_arr = np.asarray(kgrid, dtype=np.int32)
    nk = int(nk)
    if rk is None:
        rk = np.zeros((nk, 3), dtype=np.float64)
        rk[:, 0] = np.arange(nk, dtype=np.float64) / max(nk, 1)
    if bvec is None:
        bvec = np.eye(3, dtype=np.float64)
    avec = np.linalg.inv(bvec).T
    with h5py.File(p, "w") as f:
        mh = f.create_group("mf_header")
        mh["versionnumber"] = np.int32(1)
        mh["flavor"] = np.int32(2)
        cr = mh.create_group("crystal")
        cr["celvol"] = np.float64(celvol)
        cr["recvol"] = np.float64((2.0 * np.pi) ** 3 / celvol)
        cr["alat"] = np.float64(1.0)
        cr["blat"] = np.float64(2.0 * np.pi)
        cr["avec"] = np.asarray(avec, dtype=np.float64)
        cr["bvec"] = np.asarray(bvec, dtype=np.float64)
        cr["adot"] = avec @ avec.T
        cr["bdot"] = bvec @ bvec.T
        cr["nat"] = np.int32(1)
        cr["atyp"] = np.array([14], dtype=np.int32)
        cr["apos"] = np.zeros((1, 3), dtype=np.float64)
        kp = mh.create_group("kpoints")
        kp["nspin"] = np.int32(nspin)
        kp["nspinor"] = np.int32(nspinor)
        kp["nrk"] = np.int32(nk)
        kp["mnband"] = np.int32(nb)
        kp["ngkmax"] = np.int32(ngk)
        kp["ecutwfc"] = np.float64(10.0)
        kp["kgrid"] = kgrid_arr
        kp["shift"] = np.zeros(3, dtype=np.float64)
        kp["rk"] = np.asarray(rk, dtype=np.float64)
        kp["w"] = np.full(nk, 1.0 / nk, dtype=np.float64)
        kp["ngk"] = np.full(nk, ngk, dtype=np.int32)
        kp["ifmin"] = np.ones((nspin, nk), dtype=np.int32)
        kp["ifmax"] = np.full((nspin, nk), ifmax, dtype=np.int32)
        kp["el"] = np.broadcast_to(
            np.linspace(-1.0, 2.0, nb, dtype=np.float64)[None, None, :], (nspin, nk, nb)
        ).copy()
        kp["occ"] = np.where(np.arange(nb)[None, None, :] < ifmax, 1.0, 0.0).repeat(
            nk, axis=1
        ).repeat(nspin, axis=0)
        sy = mh.create_group("symmetry")
        sy["ntran"] = np.int32(1)
        sy["cell_symmetry"] = np.int32(0)
        sy["mtrx"] = np.eye(3, dtype=np.int32)[None]
        sy["tnp"] = np.zeros((1, 3), dtype=np.float64)
        gs = mh.create_group("gspace")
        gs["ng"] = np.int32(ngk)
        gs["ecutrho"] = np.float64(40.0)
        gs["FFTgrid"] = np.array([4, 4, 4], dtype=np.int32)
        gvecs = np.zeros((ngk, 3), dtype=np.int32)
        gvecs[:, 0] = np.arange(ngk, dtype=np.int32) % 4
        gs["components"] = gvecs
        wf = f.create_group("wfns")
        wf["gvecs"] = np.tile(gvecs, (nk, 1))
        wf["coeffs"] = np.zeros((nb, nspin * nspinor, nk * ngk, 2), dtype=np.float64)
    return p


def make_synthetic_bse_payload(
    mesh: Mesh,
    *,
    nkx: int = 2,
    nky: int = 2,
    nkz: int = 2,
    nc: int = 4,
    nv: int = 4,
    nmu: int = 4,
    ns: int = 1,
    seed: int = 7,
    include_w: bool = True,
    real_wr: bool = True,
    exchange_channel: str = "singlet",
    head_tensor=None,
) -> dict:
    """Build a small Hermitian sharded BSE payload suitable for CPU solver tests."""
    nk = int(nkx) * int(nky) * int(nkz)
    rng = np.random.default_rng(seed)
    eps_v = np.sort(-1.0 - rng.random((nk, nv)), axis=1)
    eps_c = np.sort(1.0 + rng.random((nk, nc)), axis=1)
    psi_c = cgrand(rng, nk, nc, ns, nmu, scale=0.08)
    psi_v = cgrand(rng, nk, nv, ns, nmu, scale=0.08)
    M = np.einsum("kcsm,kvsm->kcvm", np.conj(psi_c), psi_v)
    A_v = cgrand(rng, nmu, nmu, scale=0.02)
    V_q0 = 0.5 * (A_v + A_v.conj().T) + np.eye(nmu) * 0.05
    if include_w:
        if real_wr:
            W_R = np.zeros((nmu, nmu, nkx, nky, nkz), dtype=np.float64)
            B_w = rng.standard_normal((nmu, nmu)) * 0.02
            W_R[:, :, 0, 0, 0] = 0.5 * (B_w + B_w.T) + np.eye(nmu) * 0.06
        else:
            W_R = np.zeros((nmu, nmu, nkx, nky, nkz), dtype=np.complex128)
            B_w = cgrand(rng, nmu, nmu, scale=0.02)
            W_R[:, :, 0, 0, 0] = 0.5 * (B_w + B_w.conj().T) + np.eye(nmu) * 0.06
        W_q0 = W_R[:, :, 0, 0, 0].astype(np.complex128)
        W_q = np.fft.fftn(W_R, axes=(-3, -2, -1), norm="ortho").astype(np.complex128)
    else:
        W_R = None
        W_q0 = None
        W_q = None
    out = dict(
        nkx=nkx, nky=nky, nkz=nkz,
        n_cond=nc, n_val=nv, n_cond_pad=nc, n_val_pad=nv,
        n_rmu=nmu, n_rmu_pad=nmu,
        psi_c_X=put(psi_c, mesh, P(None, None, None, "x")),
        psi_c_Y=put(psi_c, mesh, P(None, None, None, "y")),
        psi_v_X=put(psi_v, mesh, P(None, None, None, "x")),
        psi_v_Y=put(psi_v, mesh, P(None, None, None, "y")),
        eps_c=put_rep(eps_c, mesh),
        eps_v=put_rep(eps_v, mesh),
        V_q0=put(V_q0, mesh, P("x", "y")),
        M=put(M, mesh, P(None, "x", "y", None)),
        q0_head_ry=0.0,
        exchange_channel=exchange_channel,
        w_r_static_real=bool(real_wr and include_w),
    )
    if include_w:
        out["W_R"] = put(W_R, mesh, P("x", "y", None, None, None))
        out["W_q"] = put(W_q, mesh, P("x", "y", None, None, None))
        out["_W_q0_for_precond"] = put(W_q0, mesh, P("x", "y"))
    if head_tensor is not None:
        out["head_tensor"] = head_tensor
    return out


def d4h_group() -> tuple[np.ndarray, np.ndarray]:
    """16-op D_4h point-group matrices (int64) and zero translations."""
    c4 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    mx = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int64)
    mz = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.int64)
    mats = []
    for k in range(4):
        r = np.linalg.matrix_power(c4, k)
        for a in (np.eye(3, dtype=np.int64), mx):
            for b in (np.eye(3, dtype=np.int64), mz):
                mats.append(b @ a @ r)
    return np.stack(mats), np.zeros((len(mats), 3), dtype=np.float64)


def nonsymmorphic_c4_group() -> tuple[np.ndarray, np.ndarray]:
    """4-op screw-axis C4_1 group on a 4-divisible z-grid."""
    c4 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    mats = np.stack([np.linalg.matrix_power(c4, k) for k in range(4)])
    taus = np.array([[0.0, 0.0, 0.25 * k] for k in range(4)], dtype=np.float64)
    return mats, taus


def make_octahedral_group() -> tuple[np.ndarray, np.ndarray]:
    """Full 48-op O_h cubic point group (int64) and zero translations."""
    import itertools
    mats = []
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1, 1), repeat=3):
            M = np.zeros((3, 3), dtype=np.int64)
            for r, (c, s) in enumerate(zip(perm, signs)):
                M[r, c] = s
            mats.append(M)
    return np.stack(mats), np.zeros((48, 3), dtype=np.float64)


def compile_temp_cpp(
    code: str,
    tmp_path: Path,
    *,
    include_dirs=(),
    extra_flags=(),
    name: str = "probe",
) -> Path:
    """Compile a small C++17 test harness with ``g++`` (skips if unavailable)."""
    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        pytest.skip("g++/c++ compiler not available")
    src = Path(tmp_path) / f"{name}.cc"
    exe = Path(tmp_path) / name
    src.write_text(code, encoding="utf-8")
    cmd = [cxx, "-std=c++17", "-O2", str(src), "-o", str(exe)]
    for inc in include_dirs:
        cmd.append(f"-I{inc}")
    cmd.extend(extra_flags)
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"C++ compile failed:\n{res.stderr}"
    return exe


@pytest.fixture(scope="module")
def mesh2x2() -> Mesh:
    return mesh_2x2()


@pytest.fixture(scope="module")
def mesh1x1() -> Mesh:
    return mesh_1x1()
