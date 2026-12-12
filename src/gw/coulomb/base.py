"""COMPAT SHIM — the Coulomb kernels live in the ``vcoul`` service now.

The arithmetic that used to be here moved to ``services/vcoul`` (2026-08-07):

    SysDim, CoulombKernel, get_kernel, v_qG_table, v_qG_single  → vcoul.base
    minibz_voronoi_batches, sample_minibz_qpoints,
    minibz_inscribed_sphere_r2, _minibz_kernel_bare,
    minibz_average                                              → vcoul.minibz

What is left here is a TRANSLATION LAYER, and that is the whole of its job.
The service takes a :class:`vcoul.CoulombGeometry` and an explicit
``kgrid``; these names take the ``wfn`` loader object and the lorrax
``common.Meta`` they always took, with byte-compatible signatures, and do
the ``blat * bvec`` / ``meta.nk*`` translation on the way in.  Every
number that comes out is bit-identical to the pre-extraction one — that
is the extraction's claim and it is A/B-measured, not asserted.

The docstrings for the physics live with the physics, in the service.
Read ``vcoul.base`` and ``vcoul.minibz``.

WHY THE SHIM STAYS.  Deleting it is the REPLUMB's gate (step 3), not the
extraction's.  Post-replumb the remaining consumers of this path are
``gw.vcoul``'s (wfn, meta) translation and sibling-branch files; the
identity of every re-export is pinned by tests/test_vcoul_shim_identity.py.
The shim reaches the service through its TOP-LEVEL package only
(``import vcoul``, never ``vcoul.base``), which ``tools/lint/test_layering.py``
rule 6 measures.
"""
from __future__ import annotations

import jax
import numpy as np

from common import Meta
from ffi import _services      # noqa: F401  (path bootstrap; dies with the
                               # owner's workspace fix -- see _services.py)

_services.ensure_on_path()

import vcoul                                               # noqa: E402
from vcoul import (                                        # noqa: E402,F401
    CoulombGeometry,
    CoulombKernel,
    SysDim,
    _minibz_kernel_bare,
    minibz_average,
    minibz_inscribed_sphere_r2,
    minibz_voronoi_batches,
)

def _install_minibz_draw_store():
    """Persist the q=0 mini-BZ draw (``vcoul.set_draw_store``) under the per-user
    LORRAX cache tree (``lxkit.cache``: ``<LORRAX_CACHE_ROOT>/minibz_draws``).

    The draw is deterministic and run-independent for a cell and q grid; without
    the store every GW run re-imported ``scipy.stats`` and re-drew 10 x 2^18
    Sobol points inside the screening stage (3-10 s GPU-idle per run on
    Perlmutter, PA profile 2026-12-11).  Files are published whole
    (``atomic_write_bytes``); the name binds the sampler source and the scipy
    version, so the stored array is the one a redraw makes, bit for bit."""
    import io
    from lxkit.cache import atomic_write_bytes, user_cache_dir

    def path(name):
        return user_cache_dir("minibz_draws") / f"{name}.npy"

    def load(name):
        p = path(name)
        return np.load(p, allow_pickle=False) if p.is_file() else None

    def save(name, arr):
        buf = io.BytesIO()
        np.save(buf, np.ascontiguousarray(arr, dtype=np.float64), allow_pickle=False)
        atomic_write_bytes(path(name), buf.getvalue())

    vcoul.set_draw_store(load, save)


_install_minibz_draw_store()

__all__ = [
    "SysDim", "CoulombKernel", "get_kernel", "v_qG_table", "v_qG_single",
    "minibz_voronoi_batches", "sample_minibz_qpoints",
    "minibz_inscribed_sphere_r2", "_minibz_kernel_bare", "minibz_average",
]


def get_kernel(sys_dim) -> CoulombKernel:
    """Return the wfn/meta-facing :class:`CoulombKernel` for ``sys_dim``.

    Accepts either :class:`SysDim` or a raw int (0/2/3).  Default is 3D
    when ``sys_dim`` is None or unset; any other value is an error.

    NOT ``vcoul.get_kernel``: this returns the lorrax ADAPTER subclasses
    in ``gw.coulomb.{bulk_3d,slab_2d,box_0d}``, whose ``v_qG`` and
    ``q0_average`` still take ``(wfn, meta)``.  The service's own
    ``get_kernel`` returns the geometry-facing classes.  Same arithmetic,
    two call shapes, and this one is the one the tree still writes.
    """
    if sys_dim is None:
        sys_dim = SysDim.BULK_3D
    try:
        sd = SysDim(int(sys_dim))
    except ValueError:
        raise ValueError(
            f"sys_dim={sys_dim!r} invalid; expected 0 (box), 2 (slab), "
            f"or 3 (bulk)."
        )
    if sd is SysDim.BULK_3D:
        from .bulk_3d import Bulk3D
        return Bulk3D()
    if sd is SysDim.SLAB_2D:
        from .slab_2d import Slab2D
        return Slab2D()
    if sd is SysDim.BOX_0D:
        from .box_0d import Box0D
        return Box0D()
    raise AssertionError(f"unhandled SysDim: {sd}")  # pragma: no cover


def v_qG_table(
    kernel,
    q_irr_frac,
    gvec_components,
    *,
    bvec,
    cell_volume: float,
    vcoul_cutoff_ry: float | None = None,
    v_head_fn=None,
    head_tie_rtol: float = 1e-9,
    bdot=None,
    fft_grid=None,
) -> np.ndarray:
    """``v(q+G)`` at the per-q WFN.h5-style G-sphere — see :func:`vcoul.v_qG_table`.

    Loose-argument spelling of the service driver: ``bvec``,
    ``cell_volume``, ``bdot`` and ``fft_grid`` are exactly the four fields
    of a :class:`vcoul.CoulombGeometry`, which this builds and forwards.
    Head-slot injection happens BEFORE the cutoff mask (the order is
    load-bearing); the head slots are every slot attaining
    ``argmin |q+G|²`` within ``head_tie_rtol``, and a tied set shares its
    mean.  The whole argument — why not the Miller-(0,0,0) label, and why
    all of the argmin rather than one of it — is on the service function.
    """
    return vcoul.v_qG_table(
        kernel, q_irr_frac, gvec_components,
        geometry=CoulombGeometry(bvec=bvec, cell_volume=cell_volume,
                                 bdot=bdot, fft_grid=fft_grid),
        vcoul_cutoff_ry=vcoul_cutoff_ry,
        v_head_fn=v_head_fn, head_tie_rtol=head_tie_rtol,
    )


def v_qG_single(kernel, wfn, qvec_wrapped, comps_qG) -> jax.Array:
    """Single-q :meth:`CoulombKernel.v_qG`, as complex128 ``(nG,)``.

    ``wfn``-facing spelling of :func:`vcoul.v_qG_single`;
    ``CoulombGeometry.from_wfn`` is the one place ``blat * bvec`` is taken
    now (it used to be written out at five call sites in this package).
    """
    return vcoul.v_qG_single(kernel, CoulombGeometry.from_wfn(wfn),
                             qvec_wrapped, comps_qG)


def sample_minibz_qpoints(
    wfn, meta: Meta, *,
    nsamples: int = 2**18,
    method: str = "sobol",
    qmc_reps: int = 10,
    nmax: int = 1,
):
    """Batches of q-points in the mini-BZ Voronoi cell — ``(wfn, meta)`` form.

    Slab geometry (``meta.sys_dim == 2``) zeros the qz component.  See
    :func:`vcoul.sample_minibz_qpoints` for the rest.
    """
    return vcoul.sample_minibz_qpoints(
        CoulombGeometry.from_wfn(wfn),
        (meta.nkx, meta.nky, meta.nkz),
        nsamples=nsamples, method=method, qmc_reps=qmc_reps,
        nmax=nmax, is_2d=(int(meta.sys_dim) == 2))
