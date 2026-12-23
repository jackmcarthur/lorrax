"""LORRAX screened interaction <-> BerkeleyGW ε⁻¹(G,G'); see docs/theory/bgw_epsmat_export.md.

Pair densities and χ are EXPANDED in ζ, V and W are PROJECTED on it
(``Z[G, μ] = ζ̃_qμ(G)``, ``V = Zᴴ diag(v) Z``, ``W = Zᴴ W(G,G') Z``), so

    ε⁻¹_q(G,G') − δ = v_q(G) [Z χ Zᴴ](G,G'),   χ = V⁺ (W − V) V⁺        (E4)

with ``V⁺ = B Bᴴ`` from the face eigensolve of V (``distrib_la``) and the cut
of ``isdf.cplus.factor_from_eigh``, ``K = Bᴴ (W − V) B`` (−1 ≼ K ≼ 0 at
ω = 0) and ``χ = B K Bᴴ``.  The reverse is ``W = V + Z_εᴴ [(ε⁻¹ − 1) diag(v)]
Z_ε`` on the file's own G list.  One q at a time, and every matrix on a
``P(None,'x','y')`` face: ζ̃_q arrives μ-sharded and becomes the ``(μ, G)``
face by one all-to-all over ``y``; V, W, B, K and χ are ``(μ, μ)`` faces;
the ``(G, G')`` block is a face, written tile by tile.  Products are
``distrib_la.panel_matmul`` (2-D SUMMA, live panels ≤ ``PANEL_BYTES`` per
rank), so per rank the μ-space state is ``16 μ_pad²/P`` B per matrix and the
block ``16 n²/P`` B; only vectors and scalars are replicated.
"""
from __future__ import annotations
import lxkit

import contextlib
import functools
import math
import os
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P
from lxkit import ordered_psum
from common.log import get_logger

log = get_logger(__name__)


__all__ = [
    "match_q_umklapp", "zeta_slots", "coulomb_whitener", "q0_body_policy", "q0_dipole_terms",
    "whitened_correlation", "epsinv_block", "project_block", "coulomb_gram",
    "run_epsmat_export", "run_epsmat_projection", "projection_frequencies",
    "resolve_projection_head_pathway", "compute_projected_head_state",
    "import_q_plan", "import_gvectors", "import_zeta_face", "W_SOURCE_BGW",
]

_XY = ("x", "y")
#: GATE thresholds.  V from ζ and v is an identity of the producer's own
#: arithmetic (measured 1e-14 on CrI3 978); the block projection is an
#: identity of this module's assembly (measured 1e-14 on the same bundle).
V_RECONSTRUCTION_TOL = 1.0e-9
BLOCK_PROJECTION_TOL = 1.0e-8
STATIC_W_HERMITIAN_TOL = 1.0e-8
#: The stored head tensor is the fold of the stored wings through W(Γ)
#: (``S_cart_head = S_direct + L W R / Ω``); the export re-forms that fold
#: with the FILE's W(Γ), so the gate certifies L's μ order and normalisation
#: where the export consumes them (relative to the fold term).
Q0_WING_FOLD_TOL = 1.0e-3


def _refuse(gate, got, want, why, fix):
    """The standard refusal: rule id, got, want, consequence, fix."""
    raise ValueError(f"GATE {gate}: got {got}; want {want}; why: {why}; fix: {fix}")


# ---------------------------------------------------------------------------
# Host tables
# ---------------------------------------------------------------------------

def match_q_umklapp(q_stored, q_targets, *, tol=1e-6):
    """Stored row and umklapp of each target q: ``q_t = q_stored[i] + G0``.

    Parameters
    ----------
    q_stored : (n_s, 3) float, crystal
    q_targets : (n_t, 3) float, crystal

    Returns
    -------
    idx : (n_t,) int, -1 where no stored q matches by a lattice vector
    g0 : (n_t, 3) int
    """
    qs = np.asarray(q_stored, dtype=np.float64).reshape(-1, 3)
    qt = np.asarray(q_targets, dtype=np.float64).reshape(-1, 3)
    d = qt[:, None, :] - qs[None, :, :]
    hit = np.all(np.abs(d - np.rint(d)) < tol, axis=-1)
    idx = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    g0 = np.rint(d[np.arange(qt.shape[0]), np.maximum(idx, 0)]).astype(np.int64)
    return idx, g0


def zeta_slots(sphere_miller, ngk, miller, *, fill):
    """ζ-sphere slot of each Miller row; ``fill`` where the row is outside it.

    ``sphere_miller`` is the stored per-q sphere ``(ngkmax, 3)`` of which the
    first ``ngk`` rows are physical.  Returns ``(n,)`` int32.
    """
    s = np.asarray(sphere_miller, dtype=np.int64)[: int(ngk)]
    m = np.asarray(miller, dtype=np.int64).reshape(-1, 3)
    lo = np.minimum(s.min(0), m.min(0))
    span = np.maximum(s.max(0), m.max(0)) - lo + 1

    def key(a):
        a = a - lo
        return (a[:, 0] * span[1] + a[:, 1]) * span[2] + a[:, 2]

    ks = key(s)
    order = np.argsort(ks)
    km = key(m)
    pos = np.clip(np.searchsorted(ks[order], km), 0, ks.size - 1)
    found = ks[order][pos] == km
    return np.where(found, order[pos], int(fill)).astype(np.int32)


# ---------------------------------------------------------------------------
# μ-space algebra on P(None,'x','y') faces (distrib_la)
# ---------------------------------------------------------------------------
# Every N_μ²- and N_G²-class object below is a face: rank (x, y) holds the
# (x, y) tile and nothing else.  Products are distrib_la.panel_matmul (a 2-D
# SUMMA whose live panels are bounded by PANEL_BYTES), the eigensolve is the
# service's face plan, and masks and scalings are elementwise programs on
# the face.  Only vectors (eigenvalues, v, the block diagonal) and scalars
# are replicated.

#: Bytes per rank the two live operand panels of one product may hold.
PANEL_BYTES = 64 << 20
#: Target per-rank device byte ceiling for one G-strip of ζ during bare-sphere
#: V_rec and V_e Gram contractions (QUALITY_PATTERNS §12.6, 256 MiB strip).
G_STRIP_BYTES = 256 << 20


def _square_side(mesh):
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    if px != py:
        _refuse("epsmat_square_mesh", f"mesh {px}x{py}", "a square mesh",
                "the face products are a SUMMA on a p x p grid",
                "run on 1, 4, 9, 16, ... devices")
    return px


def _pad_to(n, m):
    return -(-int(n) // int(m)) * int(m)


def _face(mesh):
    return NamedSharding(mesh, P(None, "x", "y"))


def eigh_plan(mesh, n):
    """The face eigensolver of one ``(n, n)`` Hermitian matrix at ``P('x','y')``.

    ``distributed`` (cuSOLVERMp on CUDA, ScaLAPACK on CPU) whenever each
    device has its own process; with one process every device's data is in
    that process already, and the native solve costs the same memory.
    Passing ``budget_bytes=shared_device_room(...)`` lets the size route select
    local ``one_device`` when one matrix fits the device room and fall back to
    the whole-mesh distributed solver only above room.  Eigenvalues come back
    ascending and replicated, eigenvectors as columns on the input's face.
    """
    import distrib_la as dla
    from common.gpu_utils import shared_device_room
    backend = "distributed" if jax.process_count() > 1 else "native"
    return dla.plan("eigh", mesh, backend=backend, n=int(n),
                    budget_bytes=shared_device_room("epsmat eigh"))


@functools.lru_cache(maxsize=None)
def _pm_kernel(mesh, transa: str, transb: str, panel_bytes: int):
    import distrib_la as dla
    return dla.cuda_lhs_jit(
        mesh,
        functools.partial(dla.panel_matmul, mesh=mesh, panel_bytes=panel_bytes,
                          transa=transa, transb=transb))


def _pm(a, b, mesh, transa="N", transb="N"):
    """``op(a) @ op(b)`` for ``(1, ·, ·)`` faces (distrib_la.panel_matmul)."""
    return _pm_kernel(mesh, transa, transb, int(PANEL_BYTES))(a, b)


@functools.lru_cache(maxsize=None)
def _zeta_face_program(mesh, n_pad, mu_pad, ng_disk):
    """jit: ζ̃ ``(1, μ, ngkmax)`` μ-sharded + slots ``(n,)`` -> ``Z_f (1, μ, n)`` face.

    ``Z_f[μ, G] = ζ̃_μ(G)`` on the requested G list (slot ``ngkmax`` reads
    zero).  One all-to-all over ``y``: rank (x, y) sends its μ/P rows' column
    block y' to (x, y') and receives the μ/p rows of its x block.
    """
    def tile(zt, slots):
        z = jnp.pad(zt, ((0, 0), (0, 0), (0, 1)))
        z = jnp.take(z, slots, axis=2)                       # (1, μ/P, n)
        return lxkit.all_to_all(z, "y", 2, 1, tiled=True)  # (1, μ/p, n/p)

    smap = shard_map(tile, mesh=mesh, in_specs=(P(None, _XY, None), P()),
                     out_specs=P(None, "x", "y"), check_vma=False)
    return jax.jit(smap, in_shardings=(NamedSharding(mesh, P(None, _XY, None)),
                                       NamedSharding(mesh, P())),
                   out_shardings=_face(mesh))


def zeta_face(zeta_q, slots, *, mesh, n_pad):
    """``Z_f (1, μ_pad, n_pad)`` at ``P(None,'x','y')``: ζ̃ on the G list ``slots``.

    ``zeta_q`` ``(1, μ_pad, ngkmax)`` μ-sharded (``ZetaLoader.read_zeta_G_slab``);
    ``slots`` ``(n,)`` the stored-sphere slot of each G (``ngkmax`` outside it);
    columns past ``n`` are zero.
    """
    p = _square_side(mesh)
    mu_pad, ngk = int(zeta_q.shape[1]), int(zeta_q.shape[2])
    if n_pad % p:
        _refuse("epsmat_block_extent", f"G extent {n_pad}", f"a multiple of {p}",
                "the G axis is a face axis", "pad the G list to the mesh")
    sl = np.full(int(n_pad), ngk, dtype=np.int32)
    sl[: len(slots)] = np.asarray(slots, dtype=np.int32)
    return _zeta_face_program(mesh, int(n_pad), mu_pad, ngk)(zeta_q, jnp.asarray(sl))


@functools.lru_cache(maxsize=None)
def _scale_columns(mesh):
    """jit: face ``(1, m, n)`` times replicated ``(n,)``, conjugated or not."""
    rep = NamedSharding(mesh, P())
    face = _face(mesh)

    @functools.partial(jax.jit, in_shardings=(face, rep), out_shardings=face)
    def _scale(a, v):
        return a * v[None, None, :]

    @functools.partial(jax.jit, in_shardings=(face, rep), out_shardings=face)
    def _conj_scale(a, v):
        return jnp.conj(a) * v[None, None, :]

    return _scale, _conj_scale


def _g_strip_width(mu_pad, n_valid, mesh, strip_bytes=G_STRIP_BYTES):
    """Width (multiple of p*p) of one G-strip keeping (1, mu_pad, width) <= strip_bytes/rank."""
    p = _square_side(mesh)
    ranks = max(int(mesh.devices.size), 1)
    bytes_per_g = max(16.0 * float(mu_pad) / ranks, 1.0)
    raw = max(p * p, int(float(strip_bytes) // bytes_per_g))
    raw = max(p * p, (raw // (p * p)) * (p * p))
    return min(_pad_to(max(int(n_valid), 1), p * p), raw)


@functools.lru_cache(maxsize=32)
def _slice_pad_g_strip(mesh, strip_w: int, pad_w: int):
    """Cached sharded G-strip slice + optional right zero-pad on ``P(None, 'x', 'y')``."""
    sw, pw = int(strip_w), int(pad_w)
    face = _face(mesh)
    rep = NamedSharding(mesh, P())

    @functools.partial(jax.jit, in_shardings=(face, rep), out_shardings=face)
    def _cut(zf, g0):
        chunk = jax.lax.dynamic_slice_in_dim(zf, g0, sw, axis=2)
        if pw > 0:
            chunk = jnp.pad(chunk, ((0, 0), (0, 0), (0, pw)))
        return chunk

    return _cut


@functools.lru_cache(maxsize=16)
def _add_face_donate(mesh):
    """Cached donated in-place face addition ``acc + part`` on ``P(None, 'x', 'y')``."""
    face = _face(mesh)

    @functools.partial(jax.jit, donate_argnums=(0,), in_shardings=(face, face), out_shardings=face)
    def _add(acc, part):
        return acc + part

    return _add
def coulomb_gram(Zf, v, *, mesh, strip_bytes=G_STRIP_BYTES):
    """``V_s = Zᴴ diag(v) Z`` (Ry), ``(1, μ_pad, μ_pad)`` face, from ``Z_f`` and v ``(n_pad,)``.

    With every stored-sphere slot this is the bundle's own V_q (the
    normalization gate); on the eps G list it is ``V_ε``.  Streams G in bounded
    strips when ``16 μ n / P > strip_bytes`` so the scaled copy never exceeds
    one ``strip_bytes``/rank strip (default 256 MiB), padding a ragged tail to
    constant strip width to avoid a 2nd XLA/SUMMA compile.
    """
    from common.collectives import device_put_process_local, device_put_process_local_cached

    _, conj_scale = _scale_columns(mesh)
    add_face = _add_face_donate(mesh)
    rep = NamedSharding(mesh, P())
    mu_pad, n_pad = int(Zf.shape[1]), int(Zf.shape[2])
    ranks = max(int(mesh.devices.size), 1)
    v_arr = np.asarray(v, dtype=np.float64)
    if 16 * mu_pad * n_pad / ranks <= float(strip_bytes):
        scaled = conj_scale(Zf, device_put_process_local(np.ascontiguousarray(v_arr), rep))
        out = _pm(scaled, Zf, mesh, transb="T")
        del scaled
        return out
    width = _g_strip_width(mu_pad, n_pad, mesh, strip_bytes=strip_bytes)
    acc = None
    for g0 in range(0, n_pad, width):
        g1 = min(g0 + width, n_pad)
        sw = g1 - g0
        pw = width - sw
        g0_dev = device_put_process_local_cached(np.int32(g0), rep)
        chunk = _slice_pad_g_strip(mesh, sw, pw)(Zf, g0_dev)
        v_c = np.zeros(width, dtype=np.float64)
        v_c[:sw] = v_arr[g0:g1]
        scaled = conj_scale(chunk, device_put_process_local(v_c, rep))
        part = _pm(scaled, chunk, mesh, transb="T")
        del scaled, chunk
        if acc is None:
            acc = part
        else:
            acc = add_face(acc, part)
            if part is not acc and hasattr(part, "delete") and not part.is_deleted():
                part.delete()
        del part
    return acc


def coulomb_gram_from_z(Z, slots, v_vals, *, mesh, strip_bytes=G_STRIP_BYTES):
    """``V_s = Zᴴ diag(v) Z`` streamed in <= ``strip_bytes``/rank strips directly from ``Z``.

    Avoids materializing a full-sphere ``(1, μ_pad, ngk_full)`` face and its
    scaled copy simultaneously during the bare-Coulomb normalization gate,
    padding any ragged tail to constant ``width`` to avoid a 2nd XLA compile.
    """
    from common.collectives import device_put_process_local

    slots = np.asarray(slots, dtype=np.int32)
    v_vals = np.asarray(v_vals, dtype=np.float64)
    n_valid = int(slots.size)
    mu_pad = int(Z.shape[1])
    width = _g_strip_width(mu_pad, n_valid, mesh, strip_bytes=strip_bytes)
    _, conj_scale = _scale_columns(mesh)
    add_face = _add_face_donate(mesh)
    rep = NamedSharding(mesh, P())
    acc = None
    for g0 in range(0, max(n_valid, 1), width):
        g1 = min(g0 + width, n_valid)
        s_c = slots[g0:g1]
        v_c = np.zeros(width, dtype=np.float64)
        v_c[: g1 - g0] = v_vals[g0:g1]
        Zs_c = zeta_face(Z, s_c, mesh=mesh, n_pad=width)
        scaled = conj_scale(Zs_c, device_put_process_local(v_c, rep))
        part = _pm(scaled, Zs_c, mesh, transb="T")
        del scaled, Zs_c
        if acc is None:
            acc = part
        else:
            acc = add_face(acc, part)
            if part is not acc and hasattr(part, "delete") and not part.is_deleted():
                part.delete()
        del part
    return acc


def hermitian(a):
    """``(a + aᴴ)/2`` on ``a``'s face (distrib_la.hermitian_part)."""
    import distrib_la as dla
    return dla.hermitian_part(a)


def coulomb_whitener(V_face, *, rcond, plan):
    """``(B, figures)`` with ``B Bᴴ = V⁺`` on the retained Coulomb span, B on V's face.

    ``V_face`` ``(1, μ_pad, μ_pad)`` Hermitian-PSD V_q (Ry; zero pad rows,
    which the eigensolve returns as exact zeros below the cut).  The cut keeps
    ``λ > rcond λ_max``, closed over degenerate multiplets and certified
    (``isdf.cplus.factor_from_eigh``); dropped modes are zero columns, so
    shapes do not depend on the rank.
    """
    from isdf import cplus
    mesh = V_face.sharding.mesh
    lam, U = plan(hermitian(V_face)[0])
    B, figures = cplus.factor_from_eigh(lam[None], _on_face(mesh)(U)[None],
                                        rcond=float(rcond), rank_log=True, where="epsmat V+")
    return _on_face(mesh)(B), figures


@functools.lru_cache(maxsize=None)
def _on_face(mesh):
    """jit: ``(n, n)`` or ``(1, n, n)`` -> the same values on the ``(x, y)`` face.

    The eigensolve may hand its vectors back on another layout (the native
    plan in one process returns them whole); this lays them, and B, on V's
    face inside a program."""
    def run(a):
        spec = P("x", "y") if a.ndim == 2 else P(None, "x", "y")
        return jax.lax.with_sharding_constraint(a, NamedSharding(mesh, spec))
    return jax.jit(run)


def whitened_correlation(Wc_face, B, *, mesh):
    """K = Bᴴ (W − V) B, Hermitian part, on the face: the symmetrized
    response ``v^{1/2} χ v^{1/2}`` in the Coulomb span (−1 ≼ K ≼ 0 at ω = 0)."""
    return hermitian(_pm(B, _pm(hermitian(Wc_face), B, mesh), mesh, transa="C"))


def response(B, K, *, mesh):
    """``χ^μ = B K Bᴴ`` (= V⁺(W − V)V⁺ on the retained span), on the face."""
    return _pm(_pm(B, K, mesh), B, mesh, transb="C")


@functools.lru_cache(maxsize=None)
def _block_finish(mesh, n_pad, is_q0):
    """jit: ``T1 = conj(Z_f)ᵀ χᵀ Z_f`` face -> the file block and its diagonal.

    ``T[a, b] = ε⁻¹(G_b, G_a) = δ_ab + v_b T1[a, b]`` (BerkeleyGW orientation);
    rows and columns past ``n_valid`` are zero.  At q → 0 the wings are zero
    and the head is the long-wavelength model.  Runs inside ``shard_map`` so
    diagonal extraction touches only diagonal tiles (``ix == iy``) with O(n)
    communication and never replicates the ``(n_pad, n_pad)`` block.  Returns
    the ``(1, 1, 1, n, n, 2)`` (Re, Im) block at ``P(None,None,None,'x','y',None)``
    and the diagonal ``(n,)`` replicated (every process reads it).
    """
    rep = NamedSharding(mesh, P())
    bsh = NamedSharding(mesh, P(None, None, None, "x", "y", None))
    p = _square_side(mesh)
    bs = int(n_pad) // p

    def tile(t1_loc, v, n_valid, head, w0b, wa0):
        ix = jax.lax.axis_index("x")
        iy = jax.lax.axis_index("y")
        a_idx = ix * bs + jnp.arange(bs, dtype=jnp.int32)
        b_idx = iy * bs + jnp.arange(bs, dtype=jnp.int32)
        a = a_idx[:, None]
        b = b_idx[None, :]
        v_b = jax.lax.dynamic_slice_in_dim(v, iy * bs, bs, axis=0)
        t = t1_loc[0] * v_b[None, :] + ((a == b) & (a < n_valid)).astype(t1_loc.dtype)
        if is_q0:
            # T[0, b] = ε⁻¹(G_b, 0) (E11) and T[a, 0] = ε⁻¹(0, G_a) (E12);
            # zero vectors give the q0_wings = zero file.
            w0b_b = jax.lax.dynamic_slice_in_dim(w0b, iy * bs, bs, axis=0)
            wa0_a = jax.lax.dynamic_slice_in_dim(wa0, ix * bs, bs, axis=0)
            t = jnp.where((a == 0) | (b == 0), 0.0, t)
            t = jnp.where((a == 0) & (b > 0) & (b < n_valid), w0b_b[None, :], t)
            t = jnp.where((b == 0) & (a > 0) & (a < n_valid), wa0_a[:, None], t)
            t = jnp.where((a == 0) & (b == 0), head, t)
        blk = jnp.stack([t.real, t.imag], axis=-1)[None, None, None]
        # Sharded diagonal: only diagonal ranks (ix == iy) hold diagonal entries.
        loc_diag = jnp.where(
            ix == iy, jnp.diagonal(t), jnp.zeros((bs,), dtype=t.dtype))
        row_diag = ordered_psum(loc_diag, "y")
        diag = jax.lax.all_gather(row_diag, "x", axis=0, tiled=True)
        return blk, diag

    smap = shard_map(
        tile, mesh=mesh,
        in_specs=(P(None, "x", "y"), P(), P(), P(), P(), P()),
        out_specs=(P(None, None, None, "x", "y", None), P()),
        check_vma=False)
    return jax.jit(smap, in_shardings=(_face(mesh), rep, rep, rep, rep, rep),
                   out_shardings=(bsh, rep))


def epsinv_block(Zf, chi, v_eps, *, mesh, n_valid, q0_head_value=None, q0_wings=None):
    """ε⁻¹_q(G,G') on one BerkeleyGW G list, in the file's block orientation (E6).

    Parameters
    ----------
    Zf : (1, μ_pad, n_pad) complex128 face — ζ̃ on the eps G list (:func:`zeta_face`).
    chi : (1, μ_pad, μ_pad) complex128 face — :func:`response`.
    v_eps : (n,) float — LORRAX v(q+G)/Ω in Ry at the eps G list.
    n_valid : int — nmtx; rows and columns past it are zero (mesh pad).
    q0_head_value : complex | None — at q → 0 the head ε⁻¹_00(q0).
    q0_wings : (w0b, wa0) | None — at q → 0 the two wing vectors ``(n_pad,)``,
        ``w0b[b] = ε⁻¹(G_b, 0)`` and ``wa0[a] = ε⁻¹(0, G_a)`` (:func:`q0_dipole_terms`);
        ``None`` writes zero wings.

    Returns
    -------
    block : (1, 1, 1, n_pad, n_pad, 2) float64 at ``P(None,None,None,'x','y',None)``,
        ``[a, b]`` = (Re, Im) ε⁻¹(G_b, G_a); diagonal : (n_pad,) complex, replicated.
    """
    n_pad = int(Zf.shape[2])
    vv = np.zeros(n_pad, dtype=np.float64)
    vv[: len(v_eps)] = np.asarray(v_eps, dtype=np.float64)
    tmp = _pm(chi, Zf, mesh, transa="T")
    t1 = _pm(Zf, tmp, mesh, transa="C")
    del tmp
    head = 1.0 + 0.0j if q0_head_value is None else complex(q0_head_value)
    if q0_wings is None:
        w0b = wa0 = jnp.zeros(n_pad, jnp.complex128)
    else:
        w0b, wa0 = (jnp.asarray(w, jnp.complex128) for w in q0_wings)
    out = _block_finish(mesh, n_pad, q0_head_value is not None)(
        t1, jnp.asarray(vv), jnp.int32(n_valid), jnp.complex128(head), w0b, wa0)
    del t1
    return out


# ---------------------------------------------------------------------------
# q → 0: the dipole wings (docs/theory/bgw_epsmat_export.md §5, E9–E14)
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def _face_matvec(mesh):
    """jit: face ``(1, m, m)`` A, replicated x, y ``(m,)`` -> ``(A x, yᵀ A)`` replicated."""
    rep = NamedSharding(mesh, P())

    @functools.partial(jax.jit, in_shardings=(_face(mesh), rep, rep), out_shardings=(rep, rep))
    def _matvec(A, x, y):
        return jnp.einsum("ij,j->i", A[0], x), jnp.einsum("i,ij->j", y, A[0])

    return _matvec


@functools.lru_cache(maxsize=None)
def _face_apply_matvec(mesh):
    """jit: sharded face ``A (1, m, m)`` and replicated ``x (m,)`` -> ``(A x, Aᴴ x)`` replicated."""
    rep = NamedSharding(mesh, P())

    def _local_mv(a_loc, x):
        p = _square_side(mesh)
        bs = int(a_loc.shape[1])
        ix = jax.lax.axis_index("x")
        iy = jax.lax.axis_index("y")
        x_y = jax.lax.dynamic_slice_in_dim(x, iy * bs, bs, axis=0)
        ax_part = a_loc[0] @ x_y
        ax_x = ordered_psum(ax_part, "y") if p > 1 else ax_part
        ax = jax.lax.all_gather(ax_x, "x", axis=0, tiled=True) if p > 1 else ax_x
        x_x = jax.lax.dynamic_slice_in_dim(x, ix * bs, bs, axis=0)
        ahx_part = jnp.conj(a_loc[0].T) @ x_x
        ahx_y = ordered_psum(ahx_part, "x") if p > 1 else ahx_part
        ahx = jax.lax.all_gather(ahx_y, "y", axis=0, tiled=True) if p > 1 else ahx_y
        return ax, ahx

    smap = shard_map(_local_mv, mesh=mesh, in_specs=(P(None, "x", "y"), P()),
                     out_specs=(P(), P()), check_vma=False)
    return jax.jit(smap, in_shardings=(_face(mesh), rep), out_shardings=(rep, rep))


@functools.lru_cache(maxsize=None)
def _extract_q0_wings_program(mesh, n_pad):
    """jit: sharded ``(1, 1, 1, n_pad, n_pad, 2)`` block -> ``(w0b, wa0)`` replicated ``(n_pad,)``.

    File orientation ``T[a, b] = ε⁻¹(G_b, G_a)``:
    ``w0b[b] = T[0, b] = ε⁻¹(G_b, 0)`` (column wing) and
    ``wa0[a] = T[a, 0] = ε⁻¹(0, G_a)`` (row wing), zero at index 0 and past ``n_valid``.
    Touches only ``ix == 0`` and ``iy == 0`` ranks with O(n_pad) collectives.
    """
    rep = NamedSharding(mesh, P())
    bsh = NamedSharding(mesh, P(None, None, None, "x", "y", None))
    p = _square_side(mesh)
    bs = int(n_pad) // p

    def _tile(blk, n_valid):
        ix = jax.lax.axis_index("x")
        iy = jax.lax.axis_index("y")
        a_idx = ix * bs + jnp.arange(bs, dtype=jnp.int32)
        b_idx = iy * bs + jnp.arange(bs, dtype=jnp.int32)
        t = blk[0, 0, 0, ..., 0] + 1j * blk[0, 0, 0, ..., 1]
        zero = jnp.zeros((bs,), dtype=t.dtype)
        loc_w0b = jnp.where((ix == 0) & (b_idx > 0) & (b_idx < n_valid), t[0, :], zero)
        row_w0b = ordered_psum(loc_w0b, "x") if p > 1 else loc_w0b
        w0b = jax.lax.all_gather(row_w0b, "y", axis=0, tiled=True) if p > 1 else row_w0b
        loc_wa0 = jnp.where((iy == 0) & (a_idx > 0) & (a_idx < n_valid), t[:, 0], zero)
        col_wa0 = ordered_psum(loc_wa0, "y") if p > 1 else loc_wa0
        wa0 = jax.lax.all_gather(col_wa0, "x", axis=0, tiled=True) if p > 1 else col_wa0
        return w0b, wa0

    smap = shard_map(_tile, mesh=mesh,
                     in_specs=(P(None, None, None, "x", "y", None), P()),
                     out_specs=(P(), P()), check_vma=False)
    return jax.jit(smap, in_shardings=(bsh, rep), out_shardings=(rep, rep))


@functools.lru_cache(maxsize=None)
def _project_q0_wings_program(mesh):
    """jit: sharded ``Z_f (1, μ, n)`` + wing vectors -> ``(p_R_raw, p_L_raw)`` replicated ``(μ,)``.

    ``p_R_raw[μ] = Σ_{g>0} conj(Z_f[μ, g]) w0b[g]``,
    ``p_L_raw[μ] = Σ_{g>0} Z_f[μ, g] wa0_v[g]`` with O(μ + n) communication.
    """
    rep = NamedSharding(mesh, P())
    p = _square_side(mesh)

    def _tile(zf_loc, w0b, wa0_v):
        iy = jax.lax.axis_index("y")
        bs_n = int(zf_loc.shape[2])
        w0b_loc = jax.lax.dynamic_slice_in_dim(w0b, iy * bs_n, bs_n, axis=0)
        wa0v_loc = jax.lax.dynamic_slice_in_dim(wa0_v, iy * bs_n, bs_n, axis=0)
        pr_part = jnp.einsum("mg,g->m", jnp.conj(zf_loc[0]), w0b_loc)
        pl_part = jnp.einsum("mg,g->m", zf_loc[0], wa0v_loc)
        pr_x = ordered_psum(pr_part, "y") if p > 1 else pr_part
        pl_x = ordered_psum(pl_part, "y") if p > 1 else pl_part
        pr = jax.lax.all_gather(pr_x, "x", axis=0, tiled=True) if p > 1 else pr_x
        pl = jax.lax.all_gather(pl_x, "x", axis=0, tiled=True) if p > 1 else pl_x
        return pr, pl

    smap = shard_map(_tile, mesh=mesh, in_specs=(P(None, "x", "y"), P(), P()),
                     out_specs=(P(), P()), check_vma=False)
    return jax.jit(smap, in_shardings=(_face(mesh), rep, rep), out_shardings=(rep, rep))


@functools.lru_cache(maxsize=None)
def _extract_z0_program(mesh, mu_pad, n_mu):
    """jit: μ-sharded ``Z (1, μ_pad, ngk)`` + ``slot0`` -> replicated ``z0 (μ_pad,)``."""
    rep = NamedSharding(mesh, P())
    z_sh = NamedSharding(mesh, P(None, _XY, None))

    def _tile(z_loc, slot0):
        vec = z_loc[0][:, slot0]
        full = jax.lax.all_gather(vec, _XY, axis=0, tiled=True) if int(mesh.devices.size) > 1 else vec
        if int(mu_pad) > int(n_mu):
            full = jnp.where(jnp.arange(int(mu_pad), dtype=jnp.int32) < int(n_mu), full, 0.0)
        return full

    smap = shard_map(_tile, mesh=mesh, in_specs=(P(None, _XY, None), P()),
                     out_specs=P(), check_vma=False)
    return jax.jit(smap, in_shardings=(z_sh, rep), out_shardings=rep)


@functools.lru_cache(maxsize=None)
def _extract_lr_bare_from_z(mesh, mu_pad, n_mu):
    """jit: μ-sharded ``Z (1, μ_pad, ngk)`` + ``slots (n_L,)`` -> ``F (1, n_L, μ_pad)`` at ``P(None, None, ('x','y'))``."""
    z_sh = NamedSharding(mesh, P(None, _XY, None))
    rep = NamedSharding(mesh, P())
    row_sh = NamedSharding(mesh, P(None, None, _XY))

    @functools.partial(jax.jit, in_shardings=(z_sh, rep, rep), out_shardings=row_sh)
    def _extract(z_q, slots_q, inv_sqrt_vol):
        gathered = jnp.take(z_q, slots_q, axis=2)
        F = jnp.transpose(gathered, (0, 2, 1)) * inv_sqrt_vol
        if int(mu_pad) > int(n_mu):
            valid = jnp.arange(int(mu_pad), dtype=jnp.int32) < int(n_mu)
            F = jnp.where(valid[None, None, :], F, jnp.zeros((), F.dtype))
        return F

    return _extract


@functools.lru_cache(maxsize=None)
def _conj_transpose_col_to_row(mesh):
    """jit: ``(1, μ, n_L)`` at ``P(None, ('x','y'), None)`` -> ``(1, n_L, μ)`` at ``P(None, None, ('x','y'))``."""
    col_sh = NamedSharding(mesh, P(None, _XY, None))
    row_sh = NamedSharding(mesh, P(None, None, _XY))

    @functools.partial(jax.jit, in_shardings=(col_sh,), out_shardings=row_sh)
    def _ct(a):
        return jnp.swapaxes(jnp.conj(a), -1, -2)

    return _ct


@functools.lru_cache(maxsize=None)
def _lr_woodbury_from_fbk(mesh):
    """jit: ``(F, FB, FBK, FchiV, v_q)`` -> ``(Ft, P)`` using exact Woodbury dressing."""
    from .lr_channels import _solve_dressed_rows
    row_spec = P(None, None, _XY)
    row_sh = NamedSharding(mesh, row_spec)
    rep = NamedSharding(mesh, P())

    def _local(f_loc, fb_loc, fbk_loc, fchiv_loc, v_loc):
        q_part = jnp.matmul(fbk_loc, jnp.swapaxes(jnp.conj(fb_loc), -1, -2))
        Q = ordered_psum(q_part, _XY) if int(mesh.devices.size) > 1 else q_part
        G = f_loc + fchiv_loc
        return _solve_dressed_rows(G, Q, v_loc)

    smap = shard_map(_local, mesh=mesh,
                     in_specs=(row_spec, row_spec, row_spec, row_spec, P()),
                     out_specs=(row_spec, P()), check_vma=False)
    return jax.jit(smap, in_shardings=(row_sh, row_sh, row_sh, row_sh, rep),
                   out_shardings=(row_sh, rep))


def _dress_lr_channel_q(Z, slots_q, B, K, V, v_q, *, mesh, cell_volume, n_mu):
    """Dress one stored q's ``W0_lr`` channels ``(Ft_q, P_q_host)`` from ``(Z, B, K, V)``.

    With ``W = V + V χ^μ V`` and ``χ^μ = B K Bᴴ`` on the retained Coulomb span,
    ``G = F (1 + χ^μ V)`` and ``Q = F χ^μ Fᴴ = (F B) K (F B)ᴴ`` feed the exact
    Woodbury solve ``(1 + Q diag v) Ft = G``, ``(1 + Q diag v) P = Q``
    (``gw.lr_channels``) with O(n_L μ / P) memory and zero extra ``(μ, μ)`` faces.
    """
    from common.collectives import device_put_process_local, device_put_process_local_cached
    from .lr_channels import _lr_programs

    rep = NamedSharding(mesh, P())
    mu_pad = int(Z.shape[1])
    slots_dev = device_put_process_local(np.asarray(slots_q, dtype=np.int32), rep)
    inv_sv = device_put_process_local_cached(np.float64(1.0 / np.sqrt(float(cell_volume))), rep)
    one = device_put_process_local_cached(np.float64(1.0), rep)
    v_dev = device_put_process_local(np.asarray(v_q, dtype=np.float64)[None, :], rep)

    F_q = _extract_lr_bare_from_z(mesh, mu_pad, int(n_mu))(Z, slots_dev, inv_sv)
    left, right, _ = _lr_programs(mesh)
    FB = left(F_q, B, one)
    FBK = left(FB, K, one)
    Fchi_col = right(B, FBK, one)
    Fchi = _conj_transpose_col_to_row(mesh)(Fchi_col)
    del Fchi_col
    FchiV = left(Fchi, V, one)
    del Fchi
    Ft_q, P_q = _lr_woodbury_from_fbk(mesh)(F_q, FB, FBK, FchiV, v_dev)
    del F_q, FB, FBK, FchiV
    P_q_host = np.asarray(jax.device_get(P_q), dtype=np.complex128)[0]
    del P_q
    return Ft_q, P_q_host


def _apply_w_body_pinv(B, U_K_2d, ev, p_vec, *, mesh, n_mu):
    """Apply ``W_body^+ = B U_K diag(1/(1+κ)) U_Kᴴ Bᴴ`` to replicated ``p_vec`` via face mat-vecs.

    Returns ``(wr (n_mu,), wl (n_mu,), fold)`` where ``wl = conj(wr)`` and
    ``fold = Re(p_vecᴴ W_body^+ p_vec) = wlᵀ W_body wr >= 0``.
    """
    from common.collectives import device_put_process_local

    rep = NamedSharding(mesh, P())
    mv = _face_apply_matvec(mesh)
    U_face = _on_face(mesh)(U_K_2d)[None]
    p_dev = device_put_process_local(np.asarray(p_vec, dtype=np.complex128), rep)
    _, y1 = mv(B, p_dev)
    _, y2 = mv(U_face, y1)
    d = np.where(1.0 + ev > 1.0e-8, 1.0 / np.maximum(1.0 + ev, 1.0e-8), 0.0)
    d_dev = device_put_process_local(np.asarray(d, dtype=np.float64), rep)
    y3 = y2 * d_dev
    y4, _ = mv(U_face, y3)
    wr_dev, _ = mv(B, y4)
    fold_dev = jnp.real(jnp.vdot(y2, y3))
    wr_h, fold_h = jax.device_get((wr_dev, fold_dev))
    wr_out = np.asarray(wr_h, dtype=np.complex128)[: int(n_mu)]
    wl_out = np.conj(wr_out)
    del U_face, p_dev, y1, y2, y3, y4, wr_dev
    return wr_out, wl_out, float(fold_h)


@functools.lru_cache(maxsize=None)
def _add_outer(mesh):
    """jit: face ``χ + c u ũᵀ`` (an elementwise program; u, ũ replicated vectors)."""
    rep = NamedSharding(mesh, P())

    @functools.partial(jax.jit, in_shardings=(_face(mesh), rep, rep, rep), out_shardings=_face(mesh))
    def _outer(A, u, ut, c):
        return A + c * u[None, :, None] * ut[None, None, :]

    return _outer


@functools.lru_cache(maxsize=None)
def _zeta_contract(mesh):
    """jit: ζ̃ face ``Z_f (1, μ, n)`` -> ``(Z u)(G) = Σ_μ Z_f[μ,G] u_μ`` and
    ``(ũᵀZᴴ)(G) = Σ_μ ũ_μ conj(Z_f[μ,G])``, replicated ``(n,)``."""
    rep = NamedSharding(mesh, P())

    @functools.partial(jax.jit, in_shardings=(_face(mesh), rep, rep), out_shardings=(rep, rep))
    def _contract(Z, u, ut):
        return jnp.einsum("mg,m->g", Z[0], u), jnp.einsum("mg,m->g", jnp.conj(Z[0]), ut)

    return _contract


def q0_dipole_terms(Zf, chi, V, W, wl, wr, v_eps, *, mesh, v0, chi00):
    """The q → 0 block of ε⁻¹ from the Γ body and the dipole wings (E10–E14).

    Parameters
    ----------
    Zf : (1, μ_pad, n_pad) face — ζ̃ of Γ on the eps0mat G list.
    chi, V, W : (1, μ_pad, μ_pad) faces — Γ's χ^μ = B K Bᴴ, V and W = V + VχV (Ry).
    wl, wr : (μ_pad,) complex — the q-contracted wings of χ₀, −q0·L and −R q0 (E9).
    v_eps : (n,) — v(q0 + G)/Ω (Ry), zero in the G = 0 slot.
    v0 : float — v(q0)/Ω, the bare (truncated) Coulomb of the head slot (Ry).
    chi00 : complex — Ω q0ᵀ S_direct q0, the direct head of χ₀.

    Returns
    -------
    chi_q0 : face — χ^μ + c u ũᵀ (E13), the body's response with its head–wing term.
    head : complex — ε⁻¹_00 = 1/ε_M (E10).
    wings : (w0b, wa0) replicated (n_pad,) — T[0, b] = ε⁻¹(G_b, 0) (E11),
        T[a, 0] = ε⁻¹(0, G_a) (E12).
    figures : dict — ε_M, the fold ũᵀVω = wlᵀ W wr, |u|, |ũ|.
    """
    mv = _face_matvec(mesh)
    wl = jnp.asarray(wl, jnp.complex128)
    wr = jnp.asarray(wr, jnp.complex128)
    Vr, lV = mv(V, wr, wl)                    # V ω, ω̃ᵀ V
    cVr, lVc = mv(chi, Vr, lV)                # χ V ω, ω̃ᵀ V χ
    u, ut = wr + cVr, wl + lVc                # (1 + χV) ω, ω̃ᵀ(1 + Vχ)       (E11, E12)
    Ww, _ = mv(W, wr, wl)
    fold_h, u_norm_h, ut_norm_h = jax.device_get(
        (jnp.dot(wl, Ww), jnp.linalg.norm(u), jnp.linalg.norm(ut)))
    fold = complex(fold_h)                    # ω̃ᵀ W ω = ũᵀ V ω                (E10)
    eps_m = 1.0 - float(v0) * (complex(chi00) + fold)
    c = float(v0) / eps_m
    chi_q0 = _add_outer(mesh)(chi, u, ut, jnp.complex128(c))
    zu, zut = _zeta_contract(mesh)(Zf, u, ut)
    n_pad = int(Zf.shape[2])
    vv = np.zeros(n_pad, dtype=np.float64)
    vv[: len(v_eps)] = np.asarray(v_eps, dtype=np.float64)
    w0b = jnp.asarray(vv) * zu / eps_m
    wa0 = c * zut
    figures = {"eps_M": eps_m, "fold": fold, "chi00": complex(chi00), "v0": float(v0),
               "u_norm": float(u_norm_h), "ut_norm": float(ut_norm_h)}
    return chi_q0, 1.0 / eps_m, (w0b, wa0), figures


@functools.lru_cache(maxsize=None)
def _block_minus_one(mesh, n_pad, drop_head):
    """jit: file block ``(1,1,1,n,n,2)`` -> ``T − 1`` face ``(1, n, n)``, masked.

    Rows/columns past ``n_valid`` are zero; ``drop_head`` also zeroes the
    G = 0 row and column (the q → 0 head and wings LORRAX carries outside
    the body)."""
    rep = NamedSharding(mesh, P())
    bsh = NamedSharding(mesh, P(None, None, None, "x", "y", None))

    def run(blk, n_valid):
        a = jnp.arange(n_pad)[:, None]
        b = jnp.arange(n_pad)[None, :]
        live = (a < n_valid) & (b < n_valid)
        t = jnp.where(live, blk[0, 0, 0, ..., 0] + 1j * blk[0, 0, 0, ..., 1], 0.0)
        t = t - ((a == b) & live).astype(t.dtype)
        if drop_head:
            t = jnp.where((a == 0) | (b == 0), 0.0, t)
        return t[None]

    return jax.jit(run, in_shardings=(bsh, rep), out_shardings=_face(mesh))


def project_block(block, Zf, v_eps, *, mesh, n_valid, drop_head, scale_left=None):
    """W_c(q) = Z_εᴴ [diag(s_L) (ε⁻¹ − 1) diag(v_R)] Z_ε (E7) from one block in file orientation.

    ``block`` ``(1, 1, 1, n_pad, n_pad, 2)`` at ``P(None,None,None,'x','y',None)``,
    ``Zf`` the ζ̃ face on the same G list.  Returns ``(1, μ_pad, μ_pad)``
    complex128 on the face, Ry.  With ``T − 1 = (ε⁻¹ − 1)ᵀ``:
    ``W_c = conj(Z_f diag s_L) [(Z_f diag v_R)(T − 1)]ᵀ``.

    When ``scale_left`` is ``None``, ``s_L = 1`` and ``v_R = v_eps``.
    At Γ (``eps0mat``), setting ``v_R = v_Γ`` and ``s_L = v_Γ / v(q0)`` (zero
    where ``v_Γ == 0``, including 2D slab even-``G_z`` modes) maps BGW's
    ``(ε⁻¹ − 1)_{GG'} = v(q0)_G χ_{GG'}`` cleanly to ``v_Γ(G) χ_{GG'} v_Γ(G')``,
    matching LORRAX's ``V(Γ)`` support exactly and preserving Hermiticity and
    ``-1 ≼ K ≼ 0`` passivity.
    """
    p = _square_side(mesh)
    n_pad = int(block.shape[3])
    if n_pad % p or n_pad != int(Zf.shape[2]):
        _refuse("epsmat_block_extent", f"block extent {n_pad}, ζ̃ face {int(Zf.shape[2])}",
                f"one extent, a multiple of {p}", "the G axis is a face axis",
                "read the block through bgw_epsmat.matrix_block_window")
    vv = np.zeros(n_pad, dtype=np.float64)
    vv[: len(v_eps)] = np.asarray(v_eps, dtype=np.float64)
    scale, _ = _scale_columns(mesh)
    tm1 = _block_minus_one(mesh, n_pad, bool(drop_head))(block, jnp.int32(n_valid))
    z_scaled = scale(Zf, jnp.asarray(vv))
    S = _pm(z_scaled, tm1, mesh)
    del tm1, z_scaled
    if scale_left is not None:
        sl = np.zeros(n_pad, dtype=np.float64)
        sl[: len(scale_left)] = np.asarray(scale_left, dtype=np.float64)
        z_left = scale(Zf, jnp.asarray(sl))
        out = jnp.conj(_pm(z_left, S, mesh, transb="C"))
        del z_left
    else:
        # conj(Zf) @ S^T == conj(Zf @ S^H), avoiding an extra (1, μ, n) copy of conj(Zf).
        out = jnp.conj(_pm(Zf, S, mesh, transb="C"))
    del S
    return out


def face_spectrum(A_face, plan):
    """Eigenvalues ``(n,)`` (ascending, host) of the Hermitian part of a face."""
    lam, _ = plan(hermitian(A_face)[0])
    return np.asarray(jax.device_get(lam))


# ---------------------------------------------------------------------------
# The bundle side: stored q, V/W rows, ζ, v
# ---------------------------------------------------------------------------

class ExportSource(NamedTuple):
    """Everything one export or projection reads, opened once (host facts + handles)."""
    bundle: str
    zeta: object                 # zeta_loader.ZetaLoader on the run mesh
    q_stored: np.ndarray         # (n_q, 3) crystal, BGW wrap
    kgrid: tuple
    n_mu: int
    mu_pad: int
    geometry: object             # vcoul.CoulombGeometry
    config: object               # gw_config.LorraxConfig of the producer deck
    head: dict                   # S_cart, G0, whead, head_correction label
    wfn_file: str
    eigh: object                 # distrib_la face eigensolver, n = mu_pad (eigh_plan)
    sym: object                  # SymMaps: the shared reciprocal/antiunitary action
    q_full: np.ndarray           # (nk_full, 3), the complete unshifted q grid
    q_tables: object             # validated persisted QirrTables, or None for full storage
    w0_ready: bool = True        # the bundle carries LORRAX's own ready W0_qmunu
    storage: str = "full"        # V_qmunu's q storage: "ibz" (the wedge) or "full"
    bundle_io: object = None     # a SlabIO "r" handle on the bundle (held_bundle), or None


@contextlib.contextmanager
def held_bundle(src, mesh):
    """``src`` with one read handle on its bundle, for a whole q loop.

    :func:`read_q_rows` reads every stored q through it, so a loop over n
    stored q makes n reads instead of n opens, 2n reads and n closes (each a
    collective).  The handle is read-only and closes when the block ends.
    """
    from file_io.slab_io import SlabIO
    with SlabIO(src.bundle, mode="r", mesh=mesh) as io:
        yield src._replace(bundle_io=io)


def _bundle_file(source_restart, *, mesh=None):
    """The ``tmp/interactions.h5`` (or legacy ``isdf_tensors_<mu>.h5``) of a run directory, or the file itself."""
    from file_io.commit_state import rank0_read_payload
    from file_io.paths import INTERACTIONS_FILENAME, _note_legacy_file

    def _discover():
        if os.path.isfile(source_restart):
            return os.path.abspath(source_restart)
        canon = os.path.join(source_restart, "tmp", INTERACTIONS_FILENAME)
        if os.path.isfile(canon):
            return os.path.abspath(canon)
        import glob
        hits = sorted(glob.glob(os.path.join(source_restart, "tmp", "isdf_tensors_*.h5")))
        if len(hits) != 1:
            _refuse("epsmat_source_restart", f"{len(hits)} bundles under {source_restart}/tmp",
                    f"exactly one {INTERACTIONS_FILENAME} (or legacy isdf_tensors_<mu>.h5)",
                    "the export reads one ISDF basis", "name the bundle file itself")
        _note_legacy_file(os.path.basename(hits[0]), INTERACTIONS_FILENAME)
        return hits[0]

    if mesh is not None:
        return rank0_read_payload(
            str(source_restart), stage="epsmat.discover_bundle", read=_discover, mesh=mesh
        )
    return _discover()


def export_q_metadata(bundle, wfn, kgrid, storage, *, with_w0=True, q_meta=None):
    """Full-q geometry and the persisted, authenticated parent/action tables.

    Metadata only: neither V nor W is read or unfolded here.  ``with_w0``:
    W0's tables must be V's (a bundle without W0 checks V alone).
    """
    from symmetry_maps import bgw_integer_q_to_fractional, read_tables, read_tensor
    if not np.array_equal(np.asarray(wfn.kgrid), np.asarray(kgrid)):
        _refuse("epsmat_q_grid", f"WFN grid {wfn.kgrid}, bundle grid {kgrid}",
                "the same full q grid", "q row labels depend on the grid",
                "use the bundle's own WFN")
    sym = wfn.symmetry()
    q_full = bgw_integer_q_to_fractional(sym.kvecs_asints, np.asarray(kgrid))
    tables = None
    if storage == "ibz":
        if q_meta is not None:
            vh_hash, wh_hash, tables = q_meta
        else:
            _, vh = read_tensor(bundle, "V_qmunu", metadata_only=True)
            _, wh = (read_tensor(bundle, "W0_qmunu", metadata_only=True) if with_w0 else (None, vh))
            vh_hash, wh_hash = vh.table_hash, wh.table_hash
            tables = read_tables(bundle, "V_qmunu")
        if (vh_hash != wh_hash or tables.n_q_full != len(q_full)
                or tables.n_sym_spatial != len(sym.sym_matrices)):
            _refuse("epsmat_q_tables", "inconsistent V/W or WFN q-action tables",
                    "the same persisted parent/action map for V, W and the WFN",
                    "the output q images must be the producer's own",
                    "use the bundle's own WFN and restart pair")
        S, _, _ = sym.operation_rows(np.asarray(tables.sym_idx_q, dtype=np.int32))
        moved = np.einsum("qij,qj->qi", S,
                          np.asarray(tables.q_irr_frac)[np.asarray(tables.irr_idx_q)])
        delta = moved - q_full
        if not np.allclose(delta, np.rint(delta), rtol=0.0, atol=1e-10):
            _refuse("epsmat_q_action", "persisted rows do not map parents to the WFN q grid",
                    "exact shared reciprocal actions modulo lattice vectors",
                    "the stored and current row order must agree",
                    "use the bundle's own WFN symmetry header")
    return sym, np.asarray(q_full), tables


def open_export_source(cfg, mesh, *, print_fn=None, require_w0=True):
    """Open the producer's bundle, ζ and Coulomb geometry; refuse unsupported decks.

    ``require_w0`` (the export): the bundle must carry a ready ``W0_qmunu``.
    The projection reads V and ζ only and compares with LORRAX's W(0) when
    the bundle has one (``ExportSource.w0_ready``).
    """
    from file_io.commit_state import assert_committed, open_h5_settled, rank0_read_payload
    from file_io.restart_bundle import _pack_qirr_tables, _unpack_qirr_tables, require_w0_series
    from ffi import _services
    _services.ensure_on_path()
    from vcoul import CoulombGeometry
    from wfn_loader import WfnLoader
    from zeta_loader import ZetaLoader
    from symmetry_maps import bgw_integer_q_to_fractional, read_tables, read_tensor
    from runtime.padding import padded_mu_axis
    from .gw_config import LorraxConfig

    from file_io.commit_state import agreed_path_exists
    from file_io.paths import resolve_zeta_path

    bundle = _bundle_file(cfg.source_restart, mesh=mesh)
    zeta_path = cfg.zeta_file or resolve_zeta_path(
        os.path.dirname(bundle), mu_l=0, for_write=False
    )
    if not agreed_path_exists(zeta_path, is_file=True, mesh=mesh):
        raise ValueError(
            f"GATE epsmat_missing_zeta: {zeta_path} was not written "
            "(write_zeta = false by default). To generate it quickly without "
            "redoing screening, re-run GW with restart = true, write_zeta = true, "
            "and frequency_dependence = 'hf' (or compute_mode = x_only)."
        )
    gw = LorraxConfig.from_input_file(cfg.parent_input_file, print_fn=lambda *a, **k: None)
    if gw.head.use_bgw_vcoul or gw.head.mc_average_placement != "off":
        _refuse("epsmat_coulomb_policy",
                f"use_bgw_vcoul={gw.head.use_bgw_vcoul}, mc_average_placement="
                f"{gw.head.mc_average_placement}",
                "LORRAX's own v(q+G) carried by V_q",
                "the export rebuilds v with gw.compute_vcoul and gates V on it",
                "export a run without the BGW vcoul overlay or head placement")
    with WfnLoader(gw.paths.wfn_file, mesh=mesh) as wfn:
        geometry = CoulombGeometry.from_wfn(wfn)
        # P0-16b: Authenticate bundle qp_state_source (wfn_fingerprint), nspinor, and coulomb_policy.
        from file_io.qp_wfn import authenticate_restart_qp_state_source_for_wfn as _auth_eps_wfn
        from file_io.tagged_arrays import (
            COULOMB_POLICY_DATASET as _EPS_CP_DS,
            compare_coulomb_policy as _eps_cmp_cp,
            coulomb_policy_from_config as _eps_cp_cfg,
            parse_coulomb_policy as _eps_parse_cp,
        )
        _wfn_nspinor = getattr(wfn, "nspinor", None)

        def _read_bundle_meta():
            _auth_eps_wfn(wfn=wfn, state_artifact_path=bundle, where="epsmat_export")
            with open_h5_settled(bundle, "r") as f:
                assert_committed(f, path=bundle)
                if _EPS_CP_DS in f:
                    _stored_cp = _eps_parse_cp(f[_EPS_CP_DS][()])
                    if _stored_cp is not None:
                        if str(_stored_cp.get("use_bgw_vcoul", "")).strip().lower() in ("true", "1", "yes"):
                            _refuse("epsmat_coulomb_policy",
                                    f"{bundle} stamped use_bgw_vcoul=true",
                                    "LORRAX's own v(q+G) carried by V_q",
                                    "the export rebuilds v with gw.compute_vcoul and gates V on it",
                                    "export a run built without use_bgw_vcoul")
                        _stored_mc_pl = str(_stored_cp.get("mc_average_placement", "off") or "off").strip().lower()
                        if _stored_mc_pl not in ("", "off"):
                            _refuse("epsmat_coulomb_policy",
                                    f"{bundle} stamped mc_average_placement={_stored_mc_pl!r}",
                                    "mc_average_placement=off",
                                    "head placement alters V_q away from gw.compute_vcoul",
                                    "export a run built with mc_average_placement = off")
                        _exp_cp = _eps_cp_cfg(gw)
                        _eps_bad = [
                            (k, s, r) for k, s, r in _eps_cmp_cp(_stored_cp, _exp_cp)
                            if k in ("sys_dim", "mc_average_vcoul_body", "bare_coulomb_cutoff")
                            and s not in ("<absent>", "") and r != ""
                        ]
                        if _eps_bad:
                            detail = "; ".join(f"{k}: bundle={s!r} vs deck={r!r}" for k, s, r in _eps_bad)
                            _refuse("epsmat_coulomb_policy", detail,
                                    "matching bundle and parent_input_file Coulomb policy",
                                    "epsmat_export rebuilds v(q+G) from parent_input_file",
                                    "point parent_input_file at the deck that produced the bundle")
                if "psi_parent_y" in f and _wfn_nspinor is not None:
                    _b_ns = int(f["psi_parent_y"].shape[2])
                    _w_ns = int(_wfn_nspinor)
                    if _b_ns != _w_ns and not (_b_ns == 4 and _w_ns == 2):
                        _refuse("epsmat_nspinor_mismatch",
                                f"bundle nspinor={_b_ns}, WFN nspinor={_w_ns}",
                                "matching spinor component count",
                                "V/W/psi in the bundle must belong to this WFN",
                                "use the bundle's own WFN")
                kgrid = tuple(int(k) for k in np.asarray(f["kgrid"][()]))
                w0_ready = "W0_qmunu" in f and bool(f["W0_qmunu"].attrs.get("W0_ready", False))
                if require_w0 and not w0_ready:
                    _refuse("epsmat_requires_w0", f"{bundle} without a ready W0_qmunu",
                            "a GW bundle with persisted static W", "ε⁻¹ is built from W(0)",
                            "rerun the producer with write_restart_tensors = true")
                storage = str(f["V_qmunu"].attrs.get("q_storage", "full"))
                q_stored_ibz = (
                    np.asarray(f["V_qmunu__qirr/q_irr_frac"][()]) if storage == "ibz" else None
                )
                n_mu = int(f["V_qmunu"].shape[-1])
                head = {"S_cart": (np.asarray(f["S_cart_head"][()]) if "S_cart_head" in f else None),
                        "S_direct": (np.asarray(f["S_cart_head_direct"][()])
                                     if "S_cart_head_direct" in f else None),
                        "L": np.asarray(f["head_wing_L"][()]) if "head_wing_L" in f else None,
                        "R": np.asarray(f["head_wing_R"][()]) if "head_wing_R" in f else None,
                        "G0": (np.asarray(f["G0_mu_nu"][()]) if "G0_mu_nu" in f else None),
                        "vhead": (np.asarray(f["vhead"][()]) if "vhead" in f else None),
                        "whead": (np.asarray(f["whead"][()]) if "whead" in f else None),
                        "head_correction": (str(f["whead"].attrs.get("head_correction", ""))
                                            if "whead" in f else str(gw.head.correction.value))}
                if (w0_ready and storage == "ibz"
                        and str(f["W0_qmunu"].attrs.get("q_storage", "full")) != "ibz"):
                    _refuse("epsmat_q_storage", "V on the wedge and W0 on the full zone",
                            "one stored q set", "V and W rows are read pairwise",
                            "regenerate the bundle")
            q_meta_packed = None
            if storage == "ibz":
                _, vh = read_tensor(bundle, "V_qmunu", metadata_only=True)
                _, wh = (read_tensor(bundle, "W0_qmunu", metadata_only=True) if w0_ready else (None, vh))
                tbl = read_tables(bundle, "V_qmunu")
                q_meta_packed = (vh.table_hash, wh.table_hash, _pack_qirr_tables(tbl))
            if w0_ready:
                require_w0_series(bundle, "w_rpa", consumer="the epsmat export (an RPA epsilon)")
            return {
                "kgrid": kgrid,
                "w0_ready": w0_ready,
                "storage": storage,
                "q_stored_ibz": q_stored_ibz,
                "n_mu": n_mu,
                "head": head,
                "q_meta_packed": q_meta_packed,
            }

        bmeta = rank0_read_payload(
            bundle, stage="epsmat.open_source", read=_read_bundle_meta, mesh=mesh
        )
        kgrid = tuple(bmeta["kgrid"])
        w0_ready = bool(bmeta["w0_ready"])
        storage = str(bmeta["storage"])
        n_mu = int(bmeta["n_mu"])
        head = bmeta["head"]
        q_stored = (
            bmeta["q_stored_ibz"] if storage == "ibz"
            else bgw_integer_q_to_fractional(wfn.symmetry().kvecs_asints, np.asarray(kgrid))
        )
        q_meta = (
            (bmeta["q_meta_packed"][0], bmeta["q_meta_packed"][1],
             _unpack_qirr_tables(bmeta["q_meta_packed"][2]))
            if bmeta["q_meta_packed"] is not None else None
        )
        # ζ is opened on the deck's centroid lattice (FFT-box cells or a finer
        # lattice); the export reads its G columns only, never a centroid position.
        from file_io.isdf_header import table_lattice
        cent_lat = rank0_read_payload(
            str(gw.paths.centroids_file),
            stage="epsmat.centroid_lattice",
            read=lambda: table_lattice(gw.paths.centroids_file, wfn.fft_grid),
            mesh=mesh,
        )
        zl = ZetaLoader(zeta_path, mesh=mesh, centroid_lattice=cent_lat)
        try:
            if int(zl.n_q_on_disk) != q_stored.shape[0] or int(zl.n_rmu) != n_mu:
                _refuse("epsmat_zeta_bundle_pair", f"ζ (q {zl.n_q_on_disk}, μ {zl.n_rmu})",
                        f"bundle (q {q_stored.shape[0]}, μ {n_mu})",
                        "V and W are projected on this ζ", "point zeta_file at the bundle's own ζ")
            mu_pad = int(padded_mu_axis(n_mu, mesh).carrier)
            sym, q_full, q_tables = export_q_metadata(
                bundle, wfn, kgrid, storage, with_w0=w0_ready, q_meta=q_meta
            )
            eigh = eigh_plan(mesh, mu_pad)
        except BaseException:
            zl.close()
            raise
    n_dev = int(mesh.devices.size)
    log.info(f"  eigh        {eigh.describe()}")
    log.info(f"  μ faces     {16 * mu_pad**2 / n_dev / 2**30:.3f} GiB per device per matrix "
             f"(16 μ_pad²/P, P = {n_dev})")
    if jax.process_count() == 1 and n_dev > 1:
        log.info(f"  NOTE        eigh native in one process: each solve gathers "
                 f"{16 * mu_pad**2 / 2**30:.3f} GiB per device; one process per device "
                 f"takes the distributed solver")
    log.info(f"  bundle      {bundle}\n  zeta        {zeta_path}\n"
             f"  stored q    {q_stored.shape[0]} ({storage}) on k-grid {kgrid}, "
             f"μ {n_mu} (carrier {mu_pad})\n  head        {head['head_correction']}"
             + (f"; q0 wings L/R (3 x {n_mu}) and S_direct stored" if head["L"] is not None
                else "; no q0 wings stored"))
    return ExportSource(bundle=bundle, zeta=zl, q_stored=q_stored, kgrid=kgrid,
                        n_mu=n_mu, mu_pad=mu_pad, geometry=geometry, config=gw,
                        head=head, wfn_file=gw.paths.wfn_file, eigh=eigh,
                        sym=sym, q_full=q_full, q_tables=q_tables, w0_ready=w0_ready,
                        storage=storage)


def lorrax_v(src, q_frac, miller):
    """LORRAX v(q+G)/Ω in Ry at Miller rows ``(n, 3)``: the values V_q carries.

    One owner (``gw.compute_vcoul.compute_v_q_per_G`` with
    ``gw.v_q_g_flat.v_head_fn_in_V``): truncation, the bare-Coulomb cutoff,
    the q+G = 0 zero and the 3D mini-BZ head slot.
    """
    from .compute_vcoul import compute_v_q_per_G
    from .v_q_g_flat import v_head_fn_in_V
    g = src.geometry
    head_fn = v_head_fn_in_V(
        mc_average_vcoul_body=src.config.head.mc_average_vcoul_body,
        sys_dim=src.config.sys_dim, kgrid=src.kgrid, bvec=g.bvec,
        cell_volume=g.cell_volume)
    return compute_v_q_per_G(
        np.asarray(q_frac, dtype=np.float64)[None],
        np.asarray(miller, dtype=np.int32).T[None],
        bvec=g.bvec, cell_volume=g.cell_volume, sys_dim=int(src.config.sys_dim),
        vcoul_cutoff_ry=src.config.head.bare_coulomb_cutoff, bdot=g.bdot,
        v_head_fn=head_fn)[0]


def bare_v_bgw_units(src, q_frac, miller):
    """BerkeleyGW's ``vcoul`` column: the exact truncated 8π/|q+G|² in Ry bohr³."""
    from .compute_vcoul import compute_v_q_per_G
    g = src.geometry
    v = compute_v_q_per_G(
        np.asarray(q_frac, dtype=np.float64)[None],
        np.asarray(miller, dtype=np.int32).T[None],
        bvec=g.bvec, cell_volume=g.cell_volume, sys_dim=int(src.config.sys_dim),
        vcoul_cutoff_ry=None, bdot=g.bdot, v_head_fn=None)[0]
    return v * g.cell_volume


def _file_q_v(src, q_file, gvecs, is_q0):
    """LORRAX v(q+G)/Ω at the file's own q and G list, with v(G = 0) = 0 at q0.

    ``q_file + G`` is the same vector as the stored ``q + (G + G0)``, so for
    q ≠ 0 these are V_q's own values.  At q0 the rows are v(q0 + G), as
    BerkeleyGW forms ``W = ε⁻¹ v(q0 + G')``, so W stays Hermitian; the G = 0
    entry is zero because the head is the long-wavelength model (E8) and the
    wings are zero, and ``χ`` and ζ̃ are the stored Γ ones (an O(q0) step).
    """
    v = np.array(lorrax_v(src, q_file, gvecs), dtype=np.float64)
    if is_q0:
        v[0] = 0.0
    return v


#: Test-only switch: False makes :func:`read_q_rows` read V and W one dataset
#: at a time through the held handle, the route a library without the
#: multi-read handler takes (no Perlmutter or Frontier build lacks it, so
#: tests/test_epsmat_batched_io.py forces it here).
MULTI_READ = True


def read_q_rows(src, iq, mesh, *, with_w=True):
    """``(V, W, ζ̃)`` of stored q ``iq``: V/W ``(1, μ_pad, μ_pad)`` at
    ``P(None,'x','y')`` (zero-padded), ζ̃ ``(1, μ_pad, ngkmax)`` μ-sharded.
    ``with_w = False`` reads no W (``None``).  With :func:`held_bundle`'s
    handle (``src.bundle_io``) V and W are one ``read_multi`` on it; without,
    a handle is opened for this q and closed again."""
    from file_io.slab_io import SlabIO
    shape = (1, src.mu_pad, src.mu_pad)
    names = ("V_qmunu", "W0_qmunu") if with_w else ("V_qmunu",)
    rows = None
    if src.bundle_io is not None and MULTI_READ:
        try:
            rows = src.bundle_io.read_multi(
                [dict(name=name, shape=shape, dtype=np.complex128, offset=(int(iq), 0, 0),
                      valid_shape=(1, src.n_mu, src.n_mu)) for name in names],
                partition_spec=P(None, "x", "y"), mesh=mesh)
        except RuntimeError as exc:
            # A library without the multi-read handler (HDF5 < 1.14) refuses before
            # any collective, alike on every rank: read each dataset, as before.
            if "GATE slab_io_read_multi" not in str(exc):
                raise
    if src.bundle_io is not None and rows is None:
        rows = [src.bundle_io.read_slab(name, shape=shape, dtype=np.complex128,
                                        offset=(int(iq), 0, 0), mesh=mesh,
                                        partition_spec=P(None, "x", "y"))
                for name in names]
    elif src.bundle_io is None:
        with SlabIO(src.bundle, mode="r", mesh=mesh) as io:
            rows = [io.read_slab(name, shape=shape, dtype=np.complex128,
                                 offset=(int(iq), 0, 0), mesh=mesh,
                                 partition_spec=P(None, "x", "y"))
                    for name in names]
    V, W = rows[0], (rows[1] if with_w else None)
    Z = src.zeta.read_zeta_G_slab(q_offset=int(iq), q_count=1, mu_offset=0,
                                  mu_count=src.mu_pad, mesh=mesh)
    return V, W, Z


@functools.lru_cache(maxsize=None)
def _fourier_partner_program(mesh):
    """Exact scalar Fourier action on μ-owned ζ; G gathers remain rank-local."""
    owner = NamedSharding(mesh, P(None, _XY, None))
    rep = NamedSharding(mesh, P())

    def apply(zeta, slots, phase):
        padded = jnp.pad(zeta, ((0, 0), (0, 0), (0, 1)))
        return jnp.conj(jnp.take(padded, slots, axis=2)) * phase[None, None, :]
    return jax.jit(apply, in_shardings=(owner, rep, rep), out_shardings=owner)


def fixed_q_zeta_basis(src, iq, Z, *, mesh):
    """Use the producer's measured Θ-even Fourier basis at fixed-q parents.

    The producer group-averages V on these rows. Realize the same symmetry
    on ζ itself before every normalization/export contraction. The unchanged
    V reconstruction gate still rejects a non-negligible odd-basis metric.
    """
    if src.q_tables is None:
        return Z, None
    from .qgrid_symmetry import qgrid_trs_policy_for
    tables = src.q_tables
    policy = qgrid_trs_policy_for(sym=src.sym, irr_idx_q=tables.irr_idx_q,
        sym_idx_q=tables.sym_idx_q, kgrid=src.kgrid,
        n_sym_spatial=tables.n_sym_spatial, context="epsilon Fourier basis")
    full, _ = match_q_umklapp(src.q_full, src.q_stored[iq][None])
    if int(full[0]) < 0:
        raise ValueError("Stored epsilon parent must name an exact full-grid q")

    def partner():
        rows = np.arange(2*tables.n_sym_spatial, dtype=np.int32)
        action, translation, anti = src.sym.operation_rows(rows)
        pure = np.flatnonzero(np.asarray(anti) &
            np.all(np.asarray(action) == -np.eye(3, dtype=int), axis=(1, 2)) &
            np.all(np.abs(translation) < 1e-12, axis=1))
        if pure.size != 1:
            raise ValueError("Measured TRS requires one exact identity-time-reversal row")
        sphere = src.zeta.gvecs(q=[iq])[0]
        ngk = int(src.zeta.ngk_valid(q=[iq])[0])
        row = QPlan(0, iq, src.q_stored[iq], np.zeros(3, int), None, int(pure[0]))
        miller, phase, conjugate = parent_gvectors(src, row, sphere[:ngk])
        slots = zeta_slots(sphere, ngk, miller, fill=Z.shape[2])
        if not conjugate or np.any(slots >= ngk):
            _refuse("epsmat_theta_sphere", f"stored q {iq} has missing Θ G partners",
                    "an exactly Θ-closed stored sphere", "a Fourier leg needs its exact image",
                    "use the producer's own ζ sphere")
        padded = np.full(Z.shape[2], Z.shape[2], dtype=np.int32)
        padded[:ngk] = slots
        phases = np.zeros(Z.shape[2], dtype=np.complex128)
        phases[:ngk] = 1.0 if phase is None else phase
        return _fourier_partner_program(mesh)(Z, jnp.asarray(padded), jnp.asarray(phases))

    return policy.project_fixed_q(Z, full, antiunitary_partner=partner)


def q_algebra(src, iq, mesh, *, rcond, keep_v=True, keep_bk=True, print_fn=None):
    """Stored q ``iq`` on faces: ``(Z, B, K, chi, V, Wc, diag)``; gates V and W.

    ``Z`` is ζ̃ ``(1, μ_pad, ngkmax)`` μ-sharded; ``B``, ``K``, ``chi = B K Bᴴ``,
    ``V`` and ``Wc = W − V`` are ``(1, μ_pad, μ_pad)`` at ``P(None,'x','y')``
    (zero pad rows); ``diag`` holds the two gate figures and the range of
    K (−1 ≼ K ≼ 0 for a passive static response).

    Frees intermediate faces as soon as their last consumer finishes so peak
    device residency stays within one 1-q Dyson/eigh envelope (<= 4-5 M).
    When ``keep_v=False`` (all q != 0), ``V`` is released immediately after
    ``coulomb_whitener``; when ``keep_bk=False``, ``B`` and ``K`` are freed
    right after ``chi``.
    """
    from isdf import cplus
    Z, V, W, basis = q_basis(src, iq, mesh)
    err_v, theta_removed = basis["err_v"], basis["zeta_anti_theta_removed"]
    herm_w = float(2.0 * jnp.linalg.norm(W - hermitian(W)) / jnp.linalg.norm(W))
    if herm_w > STATIC_W_HERMITIAN_TOL:
        _refuse("epsmat_static_w_hermitian", f"|W − Wᴴ|/|W| = {herm_w:.3e}",
                f"<= {STATIC_W_HERMITIAN_TOL:.0e}", "W(ω=0) is Hermitian, (E3) with a Hermitian static χ",
                "the bundle's W0_qmunu is not a static screened interaction")
    Wc = W - V
    del W
    B, figures = coulomb_whitener(V, rcond=rcond, plan=src.eigh)
    cplus.report(figures, rcond=float(rcond), n_log=src.n_mu, where="epsmat V+")
    if not keep_v:
        del V
        V = None
    K = whitened_correlation(Wc, B, mesh=mesh)
    ev = face_spectrum(K, src.eigh)
    chi = response(B, K, mesh=mesh)
    if not keep_bk:
        del B, K
        B = K = None
    log.info(f"  q {iq} {np.round(src.q_stored[iq], 6).tolist()}: |V_rec−V|/|V|={err_v:.2e} "
             f"|W−Wᴴ|/|W|={herm_w:.2e} K∈[{ev[0]:.4f}, {ev[-1]:.2e}]")
    diag = {"err_v": err_v, "herm_w": herm_w, "k_min": float(ev[0]), "k_max": float(ev[-1]),
            "zeta_anti_theta_removed": theta_removed}
    return Z, B, K, chi, V, Wc, diag


def q_basis(src, iq, mesh, *, with_w=True):
    """Stored q ``iq``: ``(Z, V, W, figures)`` with V certified against ζ and v.

    ``Z`` ζ̃ ``(1, μ_pad, ngkmax)`` μ-sharded in the producer's fixed-q basis
    (:func:`fixed_q_zeta_basis`); V and W ``(1, μ_pad, μ_pad)`` faces (W
    ``None`` with ``with_w = False``).  GATE ``epsmat_v_reconstruction``:
    ``Zᴴ diag(v) Z`` on the stored sphere is the bundle's V, so ε⁻¹ and W
    are converted with the producer's own ζ normalization.
    """
    V, W, Z = read_q_rows(src, iq, mesh, with_w=with_w)
    Z, theta_removed = fixed_q_zeta_basis(src, iq, Z, mesh=mesh)
    sphere = src.zeta.gvecs(q=[int(iq)])[0]
    ngk = int(src.zeta.ngk_valid(q=[int(iq)])[0])
    v_sphere = lorrax_v(src, src.q_stored[iq], sphere[:ngk])
    Vrec = coulomb_gram_from_z(Z, np.arange(ngk), v_sphere, mesh=mesh)
    err_v = float(jnp.linalg.norm(Vrec - V) / jnp.linalg.norm(V))
    if not np.isfinite(err_v) or err_v > V_RECONSTRUCTION_TOL:
        _refuse("epsmat_v_reconstruction", f"|Zᴴ v Z − V|/|V| = {err_v:.3e} at stored q {iq}",
                f"<= {V_RECONSTRUCTION_TOL:.0e}",
                "ε⁻¹ would be scaled by the ratio of two ζ normalizations",
                "use the bundle's own zeta_q.h5 and producer deck (Coulomb keys)")
    return Z, V, W, {"err_v": err_v, "zeta_anti_theta_removed": (
        None if theta_removed is None else np.asarray(theta_removed).tolist())}


def _projection_metrics_dev(proj, V_e, chi, Wc, mesh):
    """Device-resident ``(err, rt)`` pair for :func:`_check_projection` (zero host sync)."""
    ref = _pm(_pm(V_e, chi, mesh), V_e, mesh)
    nwc = jnp.linalg.norm(Wc)
    err = jnp.linalg.norm(proj - ref) / nwc
    rt = jnp.linalg.norm(proj - Wc) / nwc
    return jnp.stack([err, rt])


def _enforce_projection_metrics(metrics_host, iq, where):
    err, rt = float(metrics_host[0]), float(metrics_host[1])
    if not np.isfinite(err) or err > BLOCK_PROJECTION_TOL:
        _refuse("epsmat_block_projection", f"relative error {err:.3e} at stored q {iq} ({where})",
                f"<= {BLOCK_PROJECTION_TOL:.0e}",
                "the written block is not the ISDF response (layout or sharding defect)",
                "report the deck; do not consume the file")
    return err, rt


def _check_projection(proj, V_e, chi, Wc, iq, where, mesh):
    """GATE: the block projects back to ``V_ε χ V_ε`` (exact for any G list); faces."""
    metrics_host = np.asarray(
        jax.device_get(_projection_metrics_dev(proj, V_e, chi, Wc, mesh)),
        dtype=np.float64)
    return _enforce_projection_metrics(metrics_host, iq, where)


class QPlan(NamedTuple):
    """One output q: file row, parent row, umklapp, G list and typed action."""
    iq_file: int
    iq_store: int
    q_file: np.ndarray
    g0: np.ndarray
    gspace: object               # bgw_epsmat.QGspace
    sym_row: int = 0             # identity for direct stored-q/umklapp images


def export_q_parent(src, q):
    """Stored parent, umklapp and typed action of one requested full-grid q."""
    idx, g0 = match_q_umklapp(src.q_stored, np.asarray(q)[None])
    if int(idx[0]) >= 0:
        return int(idx[0]), g0[0], 0
    full, shift = match_q_umklapp(src.q_full, np.asarray(q)[None])
    if int(full[0]) < 0 or src.q_tables is None:
        _refuse("epsmat_q_unmatched", f"q {np.round(q, 6).tolist()}",
                "a q on the producer's full grid",
                "a q outside that grid has no stored response",
                "use a BerkeleyGW q list on the producer's grid")
    iq = int(full[0])
    return (int(src.q_tables.irr_idx_q[iq]), shift[0],
            int(src.q_tables.sym_idx_q[iq]))


def parent_gvectors(src, row, miller):
    """Parent G rows, scalar Fourier phase and TR bit, by the SymMaps action.

    Centroid permutations and wrap phases cancel between Z, chi and Z^H;
    the plane-wave response therefore needs only the reciprocal action.
    """
    if row.sym_row == 0:
        return np.asarray(miller) + row.g0[None, :], None, False
    from symmetry_maps import unfold_reciprocal_carriers
    S, _, anti = src.sym.operation_rows(row.sym_row)
    inverse = np.rint(np.linalg.inv(S)).astype(np.int64)
    if not np.array_equal(inverse @ S, np.eye(3, dtype=np.int64)):
        raise ValueError("epsmat parent G action must be unimodular")
    q_parent = src.q_stored[row.iq_store]
    gp_float = unfold_reciprocal_carriers(inverse, row.q_file[None] + miller, q_parent)
    gp = np.rint(gp_float).astype(np.int64)
    if not np.allclose(gp_float, gp, rtol=0.0, atol=1e-6):
        _refuse("epsmat_parent_g", f"noninteger parent G at q {row.q_file.tolist()}",
                "an exact reciprocal relabel under the persisted action",
                "the q action and the G sphere must describe the same carriers",
                "use the bundle's own WFN and q grid")
    phase = src.sym.reciprocal_phase(row.sym_row, q_parent[None] + gp)
    return gp, phase, bool(anti)


def resolve_ecut(epsmat_ecut, full_ecuts, *, source):
    """The written G cutoff (Ry): ``epsmat_ecut``, or the full sphere when it is 0.

    ``full_ecuts`` is the largest cutoff the export can write, ``source``
    names it for the receipt (``bgw_reference``'s ecuts, or the producer's
    bare-Coulomb sphere). A cutoff below it selects the leading G of the same
    BerkeleyGW order, so the file is the sub-block of the converged ε⁻¹
    (docs/theory/bgw_epsmat_export.md#ecut); one above it refuses.
    Returns ``(ecut, receipt)``.
    """
    full = float(full_ecuts)
    e = float(epsmat_ecut)
    if e <= 0.0:
        return full, f"{full} Ry (full sphere: {source})"
    if e > full + 1e-9:
        _refuse("epsmat_ecut_beyond_sphere", f"epsmat_ecut {e} Ry",
                f"<= {full} Ry ({source})",
                "the export writes a sub-block of the stored ε⁻¹; G outside the full sphere "
                "carry no response", "lower epsmat_ecut, or leave it 0 for the full sphere")
    return e, f"{e} Ry (sub-block of the full sphere {full} Ry: {source})"


def plan_export(cfg, src, *, mesh=None, print_fn=None):
    """The q rows and G lists of each output file, refusing unmatched q.

    With ``bgw_reference`` the q list, q0, ecuts and G order are BerkeleyGW's
    own (the order is also recomputed and must agree); otherwise every
    full-grid q ≠ 0 goes to ``epsmat.h5`` and Γ to ``eps0mat.h5`` at
    ``q0_vector``. ``epsmat_ecut`` (0: the full sphere) keeps the leading
    ``gcutoff`` G of that order at every q (:func:`resolve_ecut`).
    """
    from file_io.commit_state import open_h5_settled, rank0_read_payload
    from file_io import bgw_epsmat as be

    def _read_plan_inputs():
        with open_h5_settled(src.wfn_file, "r") as w:
            comps = np.asarray(w["mf_header/gspace/components"][()], dtype=np.int64)
            bdot = np.asarray(w["mf_header/crystal/bdot"][()], dtype=np.float64)
            ecutwfc = float(w["mf_header/kpoints/ecutwfc"][()])
        ref_data = {}
        if cfg.bgw_reference:
            for name in cfg.files:
                ref = os.path.join(cfg.bgw_reference, f"{name}.h5")
                h = be.read_epsmat_header(ref)
                qf = h["qpts"]
                refs_raw = [
                    (qg.ekin, qg.order, int(qg.nmtx))
                    for qg, _ in be.read_q_gspaces(ref, list(range(len(qf))))
                ]
                ref_data[name] = (ref, qf, float(h["params/ecuts"]), refs_raw)
        return comps, bdot, ecutwfc, ref_data

    if mesh is not None:
        comps, bdot, ecutwfc, ref_data = rank0_read_payload(
            src.wfn_file, stage="epsmat.plan_export", read=_read_plan_inputs, mesh=mesh
        )
    else:
        comps, bdot, ecutwfc, ref_data = _read_plan_inputs()
    bare_set = src.config.head.bare_coulomb_cutoff
    bare = ecutwfc if bare_set is None else float(bare_set)    # gw_init's resolution of the V sphere
    gamma = np.flatnonzero(np.all(np.abs(src.q_stored) < 1e-12, axis=1))
    plans = {}
    for name in cfg.files:
        if name in ref_data:
            ref, q_file, full, refs_raw = ref_data[name]
            src_name = f"ecuts of {ref}"
            refs = [be.QGspace(ekin=ek, order=ord_, nmtx=nm) for ek, ord_, nm in refs_raw]
        elif name == "eps0mat":
            ref, refs = "", None
            q_file, full = np.asarray([cfg.q0_vector]), bare
            src_name = "the producer's bare_coulomb_cutoff"
        else:
            ref, refs = "", None
            keep = np.flatnonzero(np.any(np.abs(src.q_full) > 1e-12, axis=1))
            q_file, full = np.mod(src.q_full[keep], 1.0), bare
            q_file[np.abs(q_file - 1.0) < 1e-12] = 0.0
            src_name = "the producer's bare_coulomb_cutoff"
        if bare_set is not None and full > bare + 1e-9:
            _refuse("epsmat_ecuts_beyond_coulomb", f"ecuts {full} Ry",
                    f"<= bare_coulomb_cutoff {bare} Ry",
                    "LORRAX's V and W carry v = 0 beyond the bare cutoff",
                    "lower epsmat_ecut or rerun GW with a larger bare_coulomb_cutoff")
        ecuts, ecut_receipt = resolve_ecut(cfg.epsmat_ecut, full, source=src_name)
        rows = []
        for i, q in enumerate(q_file):
            if name == "eps0mat":
                idx, g0 = (gamma[:1] if gamma.size else np.array([-1])), np.zeros((1, 3), int)
                sym_row = 0
            else:
                parent, shift, sym_row = export_q_parent(src, q)
                idx, g0 = np.asarray([parent]), shift[None]
            if int(idx[0]) < 0:
                _refuse("epsmat_q_unmatched", f"{name} q {np.round(q, 6).tolist()}",
                        "the stored Gamma response", "eps0mat uses the long-wavelength model",
                        "use a bundle containing Gamma")
            qg = be.q_gspace(comps, bdot, q, full, is_q0=(name == "eps0mat"))
            if ref:
                qref = refs[i]
                if qref.nmtx != qg.nmtx or not np.array_equal(
                        qref.order[: qref.nmtx], qg.order[: qg.nmtx]):
                    _refuse("epsmat_bgw_gorder", f"{name} q {i}: nmtx {qg.nmtx} vs "
                            f"{qref.nmtx}, order equal={np.array_equal(qref.order[:qg.nmtx], qg.order[:qg.nmtx])}",
                            "BerkeleyGW's own sortrx order", "Sigma maps rows by gind",
                            "report: the sort emulation disagrees with the reference")
                qg = qref
            if ecuts < full:                       # the leading G of the same order: a sub-block
                qg = qg._replace(nmtx=be.gcutoff(qg.ekin[qg.order], ecuts))
            if name == "eps0mat" and np.any(comps[qg.order[0]] != 0):
                _refuse("epsmat_q0_head_first", f"first eps G {comps[qg.order[0]].tolist()}",
                        "G = 0 first at q → 0", "the head is row 0", "report")
            rows.append(QPlan(i, int(idx[0]), np.asarray(q), g0[0], qg, sym_row))
        plans[name] = (np.asarray(q_file), ecuts, rows)
        log.info(f"  {name}.h5: {len(rows)} q, ecuts {ecut_receipt}, nmtx "
                 f"{min(r.gspace.nmtx for r in rows)}..{max(r.gspace.nmtx for r in rows)}"
                 f"{'  (q list, q0 and G order from ' + ref + ')' if ref else ''}")
    return plans, comps


def _q0_head_value(cfg, src, q0):
    """ε⁻¹_00(q0) = W_h(q0) / v(q0), the direct head of the bundle's S tensor (E8).

    ``W_h = v / (1 − v q0ᵀSq0)`` is the owner's pointwise head
    (``gw.head_densify``: slab or bulk), with ``v`` the truncated
    8π/|q0|² in Ry bohr³ — no 1/Ω: ``q0ᵀSq0`` is χ₀₀ per volume
    (``docs/theory/s-tensor-convention.md``).  ``q0`` crystal, ``(3,)``.
    """
    if cfg.q0_head == "unscreened":
        return 1.0 + 0.0j
    if src.head["S_cart"] is None:
        _refuse("epsmat_q0_head_source", "no S_cart_head in the bundle",
                "the Cartesian q² tensor of the producer's head",
                "the q → 0 head of ε⁻¹ is the long-wavelength model",
                "rerun GW with head_correction on, or set q0_head = unscreened")
    from .head_densify import head_scalar_pointwise, slab_head_scalar_pointwise
    q0c = (np.asarray(q0, dtype=np.float64) @ src.geometry.bvec)[None, :]
    sys_dim = int(src.config.sys_dim)
    if sys_dim == 2:
        w_h = slab_head_scalar_pointwise(src.geometry, q0c, src.head["S_cart"])[0]
    elif sys_dim == 3:
        w_h = head_scalar_pointwise(q0c, src.head["S_cart"])[0]
    else:
        _refuse("epsmat_q0_head_source", f"sys_dim {sys_dim}", "2 (slab) or 3 (bulk)",
                "the pointwise head exists for the slab and bulk kernels",
                "set q0_head = unscreened")
    v_h = float(bare_v_bgw_units(src, q0, np.zeros((1, 3), int))[0])
    return complex(float(w_h) / v_h)


def q0_wing_inputs(cfg, src, q0, W_face, *, mesh):
    """``(wl, wr, v0, chi00, figures)`` of (E9) at ``q0`` from the bundle's wings, or refuse.

    ``wl = −q0·L``, ``wr = −R q0`` padded to μ_pad (replicated), ``v0 = v(q0)/Ω``
    and ``chi00 = Ω q0ᵀ S_direct q0``.  GATE ``epsmat_q0_wing_fold``: the
    stored head tensor must be the fold of the stored wings through this
    file's W(Γ), ``Ω q0ᵀ(S_cart_head − S_direct)q0 = wlᵀ W wr`` (sign-invariant).
    """
    h = src.head
    if h["L"] is None or h["R"] is None or h["S_direct"] is None:
        _refuse("epsmat_q0_wings_source", "a bundle without head_wing_L/R and S_cart_head_direct",
                "the GW run's ω = 0 head wings (written by gw_jax since this branch)",
                "the q → 0 wings, local-field head and 3-D body come from them",
                "rerun the producer GW on this branch, or set q0_wings = zero")
    if cfg.q0_head != "s_tensor":
        _refuse("epsmat_q0_wings_head", f"q0_head = {cfg.q0_head}",
                "q0_head = s_tensor with q0_wings = dipole",
                "the dipole head is 1/ε_M of the same wings", "set q0_head = s_tensor or q0_wings = zero")
    q0c = np.asarray(q0, dtype=np.float64) @ src.geometry.bvec
    L = np.zeros((3, src.mu_pad), np.complex128); L[:, : src.n_mu] = h["L"]
    R = np.zeros((src.mu_pad, 3), np.complex128); R[: src.n_mu] = h["R"]
    # The q-linear G = 0 density enters with a minus sign against ζ̃'s Fourier
    # convention (E9): χ₀(0, G) = −Σ_μ (q·L)_μ conj(ζ̃_μ(G)), χ₀(G, 0) = −Σ_μ ζ̃_μ(G)(R q)_μ.
    # Fixed on BerkeleyGW's own eps0mat (Si 4³ and MoS₂ 9×9): with +L every wing entry is
    # −1.0000 × BerkeleyGW's (residual 1.4e-3), the conjugated assignment fails (residual 1);
    # the head and the fold L W R are sign-invariant.
    wl, wr = -(q0c @ L), -(R @ q0c)
    omega = float(src.geometry.cell_volume)
    v0 = float(bare_v_bgw_units(src, q0, np.zeros((1, 3), int))[0]) / omega
    chi00 = omega * complex(q0c @ h["S_direct"] @ q0c)
    # Host vectors (3·μ-class) enter the replicated jit argument as epsinv_block's v does.
    wl_d, wr_d = jnp.asarray(wl, jnp.complex128), jnp.asarray(wr, jnp.complex128)
    Ww, _ = _face_matvec(mesh)(W_face, wr_d, wl_d)
    fold = complex(np.dot(wl, np.asarray(Ww)))
    stored = (omega * complex(q0c @ (h["S_cart"] - h["S_direct"]) @ q0c)
              if h["S_cart"] is not None else None)
    err = abs(stored - fold) / max(abs(fold), 1e-300) if stored is not None else float("nan")
    if stored is not None and not err <= Q0_WING_FOLD_TOL:
        _refuse("epsmat_q0_wing_fold",
                f"|Ω q0(S_cart − S_direct)q0 − wl W wr| / |wl W wr| = {err:.3e}",
                f"<= {Q0_WING_FOLD_TOL:.0e}", "the wings are not in this file's μ basis or normalisation",
                "report the bundle; export with q0_wings = zero")
    return wl_d, wr_d, v0, chi00, {"fold_file_W": fold, "fold_stored_S": stored, "fold_gate": err}


def q0_body_policy(files, sys_dim, q0_body_3d, q0_wings="zero"):
    """How ``eps0mat``'s body is written (§5), or the refusal; a receipt string.

    In 2D the head–wing term ε_b0 ε_00⁻¹ ε_0b of the block inverse is O(q)
    and the bundle's body is the q → 0 limit.  In 3D it is O(1)
    (v ∝ q⁻², χ_0G ∝ q) and absent from the bundle's body, so the file is
    written only when the deck names that approximation
    (``q0_body_3d = omit_head_wing``).  No other ``sys_dim`` has a derived body.
    """
    if "eps0mat" not in files:
        return "no eps0mat"
    sys_dim = int(sys_dim)
    if q0_wings == "dipole" and sys_dim in (2, 3):
        return "complete: head-wing term c u ũᵀ from the dipole wings (E13)"
    if sys_dim == 2:
        return "q -> 0 limit (head-wing term O(q))"
    if sys_dim != 3:
        _refuse("epsmat_q0_body_sys_dim", f"sys_dim {sys_dim} with eps0mat in files",
                "sys_dim 2 or 3", "the q → 0 body is derived for slab and bulk only",
                "export files = epsmat")
    if q0_body_3d != "omit_head_wing":
        _refuse("epsmat_q0_body_3d", "sys_dim 3 with eps0mat in files",
                "q0_body_3d = omit_head_wing, or files = epsmat",
                "in 3D the head–wing term ε_b0 ε_00⁻¹ ε_0b of the q → 0 body is O(1) "
                "and the bundle's body omits it",
                "set q0_body_3d = omit_head_wing to write that approximation (the receipt "
                "records it), or export files = epsmat")
    return "omit_head_wing (3D: the O(1) head-wing term is absent)"


def run_epsmat_export(cfg, mesh, *, print_fn=None):
    """Write ``eps0mat.h5`` / ``epsmat.h5`` from a LORRAX bundle, one q at a time.

    Every q passes three gates before its block counts: V from ζ and v equals
    the bundle's V, W(0) is Hermitian, and the written block projects back to
    ``V_ε B K Bᴴ V_ε``.  Returns a dict of per-q figures for the report.
    The bundle is read through one handle (:func:`held_bundle`).
    """
    from common import timing
    with timing.section("open_source"):
        raw_src = open_export_source(cfg, mesh)
    try:
        with held_bundle(raw_src, mesh) as src:
            return _run_epsmat_export(cfg, mesh, src)
    finally:
        raw_src.zeta.close()


def export_price(mu_pad, n_pad, ngk_max, ranks):
    """Per-rank device bytes of one stored q of the export (``lxkit.memory.Price``).

    Resident 1-q peak: max of (a) ``q_algebra`` eigh/whiten (5 μ faces + ζ_q),
    and (b) ``epsinv_block`` / ``roundtrip_gate`` (3 μ faces + 2 n×n blocks +
    ζ_q + Zf), plus two live SUMMA panels and one <= G_STRIP_BYTES G-strip.
    Strictly O(1) in N_q.
    """
    from lxkit import memory
    m_bytes = 16.0 * float(mu_pad) ** 2
    z_bytes = 16.0 * float(mu_pad) * float(ngk_max)
    n_bytes = 16.0 * float(n_pad) ** 2
    zf_bytes = 16.0 * float(mu_pad) * float(n_pad)
    spread = max(5.0 * m_bytes + z_bytes, 3.0 * m_bytes + 2.0 * n_bytes + z_bytes + zf_bytes)
    return memory.priced(2.0 * PANEL_BYTES + min(float(G_STRIP_BYTES), z_bytes / max(int(ranks), 1)),
                         "epsmat export: two SUMMA panels + G-strip",
                         spread=spread, ranks=int(ranks))


def _epsmat_expected_bytes(nq: int, max_nmtx: int, nfreq: int = 1) -> int:
    """Exact byte extent of the contiguous float64 ``mats/matrix`` in ``epsmat.h5``."""
    from file_io import bgw_epsmat as be
    return int(math.prod(be.matrix_shape(int(nq), int(max_nmtx), int(nfreq)))) * 8


def _create_epsmat_skeleton(
    path, *, mesh, wfn_file, qpts, qgrid, nmtx, ecuts, nband, efermi_ry, icutv,
    nfreq: int = 1,
):
    """Create ``epsmat.h5`` skeleton with single-pass Lustre prestriping sized to the mesh."""
    from file_io import bgw_epsmat as be

    del nfreq
    nmtx_list = [int(m) for m in nmtx]
    return be.create_epsmat_file(
        path, wfn_file=wfn_file, qpts=qpts, qgrid=qgrid,
        nmtx=nmtx_list, ecuts=ecuts, nband=int(nband),
        efermi_ry=efermi_ry, icutv=icutv,
        nranks=int(mesh.devices.size),
    )


def _run_epsmat_export(cfg, mesh, src):
    from common import timing
    from common.collectives import _reserve_staging_path, process_rank, rank0_transaction
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory
    from file_io import bgw_epsmat as be
    from file_io.commit_state import rank0_read_payload
    from file_io.slab_io import SlabIO

    q0_body = q0_body_policy(cfg.files, src.config.sys_dim, cfg.q0_body_3d, cfg.q0_wings)
    log.info(f"  q0 body     {q0_body}")
    with timing.section("plan"):
        plans, comps = plan_export(cfg, src, mesh=mesh)
    rank0 = process_rank() == 0
    p = _square_side(mesh)
    ranks = int(mesh.devices.size)
    n_max_all = max(max(r.gspace.nmtx for r in rows) for _, _, rows in plans.values())
    ngk_max = int(max(src.zeta.ngk_valid(q=list(range(src.q_stored.shape[0])))))
    device_budget_bytes()
    price = export_price(src.mu_pad, _pad_to(max(n_max_all, 1), p * p), ngk_max, ranks)
    memory.admit("epsmat.export", [("1-q face streaming", price)], memory.room(bucketed=False))
    log.info(f"  memory      {price.bytes() / 2**30:.3f} GiB per device per q "
             f"(nmtx_max {n_max_all}, μ carrier {src.mu_pad}, ngk_max {ngk_max}; {price.describe()})")
    out = {}
    for name, (q_file, ecuts, rows) in plans.items():
        path = os.path.join(cfg.output_dir, f"{name}.h5")

        def _prep_stage():
            os.makedirs(cfg.output_dir, exist_ok=True)
            return _reserve_staging_path(path)

        tmp_path = rank0_read_payload(
            path, stage=f"epsmat.{name}.reserve", read=_prep_stage, mesh=mesh
        )
        try:
            with timing.section("skeleton"):
                def _write_skeleton():
                    _create_epsmat_skeleton(
                        tmp_path, mesh=mesh, wfn_file=src.wfn_file, qpts=q_file, qgrid=src.kgrid,
                        nmtx=[r.gspace.nmtx for r in rows], ecuts=ecuts,
                        nband=int(src.config.nband),
                        efermi_ry=be.midgap_ry(src.wfn_file, int(src.config.nband)),
                        icutv=be.ICUTV_OF_SYS_DIM[int(src.config.sys_dim)],
                    )
                    be.write_q_gspaces(tmp_path, [
                        (r.iq_file, r.gspace,
                         bare_v_bgw_units(src, r.q_file, comps[r.gspace.order[: r.gspace.nmtx]]))
                        for r in rows])

                rank0_transaction(
                    tmp_path, stage=f"epsmat.{name}.skeleton", write=_write_skeleton,
                )
                # Release full-ng ekin/order arrays on every rank right after skeleton write;
                # the q loop only ever indexes order[:nmtx].
                rows = [r._replace(gspace=r.gspace._replace(
                    ekin=None, order=r.gspace.order[: r.gspace.nmtx].copy())) for r in rows]
            diags, figs = [], []
            pending_diag = []
            with SlabIO(tmp_path, mode="a", mesh=mesh) as io:
                be.register_matrix(io, len(rows), max(r.gspace.nmtx for r in rows))
                algebra, parent_iq = None, -1
                # File offsets retain the requested q order. Group the computation
                # by parent so its eigensolves run once, with only one parent live.
                for r in sorted(rows, key=lambda row: row.iq_store):
                    if parent_iq != r.iq_store:
                        algebra = None
                        need_v = (name == "eps0mat" and cfg.q0_wings == "dipole")
                        with timing.section("q_algebra"):
                            Z, _, _, chi, V, Wc, qd = q_algebra(
                                src, r.iq_store, mesh, rcond=cfg.rcond,
                                keep_v=need_v, keep_bk=False)
                        algebra, parent_iq = (Z, chi, V, Wc, qd), r.iq_store
                    Z, chi, V, Wc, qd = algebra
                    n = r.gspace.nmtx
                    with timing.section("zeta_face"):
                        miller, phase, anti = parent_gvectors(src, r, comps[r.gspace.order[:n]])
                        slots = zeta_slots(src.zeta.gvecs(q=[r.iq_store])[0],
                                           src.zeta.ngk_valid(q=[r.iq_store])[0], miller,
                                           fill=Z.shape[2])
                        v_eps = _file_q_v(src, r.q_file, comps[r.gspace.order[:n]], name == "eps0mat")
                        head = _q0_head_value(cfg, src, r.q_file) if name == "eps0mat" else None
                        n_pad = _pad_to(max(n, 1), p * p)
                        Zf = zeta_face(Z, slots, mesh=mesh, n_pad=n_pad)
                        # Same parent-centroid basis on both legs: the centroid action
                        # cancels in Z chi Z^H. Only the scalar Fourier action remains.
                        if r.sym_row != 0:
                            ph = np.ones(n_pad, np.complex128)
                            if phase is not None:
                                ph[:n] = phase
                            Zf = _scale_columns(mesh)[int(anti)](Zf, jnp.asarray(ph))
                            if anti:
                                chi, Wc = jnp.conj(chi), jnp.conj(Wc)
                    wings, qw = None, {}
                    if name == "eps0mat" and cfg.q0_wings == "dipole":
                        with timing.section("q0_wings"):
                            W_face = V + Wc
                            wl, wr, v0, chi00, qw = q0_wing_inputs(cfg, src, r.q_file, W_face, mesh=mesh)
                            head_e8 = head
                            chi, head, wings, tf = q0_dipole_terms(Zf, chi, V, W_face, wl, wr, v_eps,
                                                                   mesh=mesh, v0=v0, chi00=chi00)
                            del W_face
                            V = None
                            qw.update(tf, head_E8=complex(head_e8), head_E10=complex(head))
                            w_max_a, w_max_b = jax.device_get(
                                (jnp.max(jnp.abs(wings[1])), jnp.max(jnp.abs(wings[0]))))
                            log.info(f"    eps0mat q0 wings (dipole): ε_M = {complex(tf['eps_M']).real:.6f} "
                                     f"(E8 from S_cart_head: {(1 / complex(head_e8)).real:.6f}); fold gate "
                                     f"{qw['fold_gate']:.2e}; |T[a,0]|max = {float(w_max_a):.4e}, "
                                     f"|T[0,b]|max = {float(w_max_b):.4e}")
                    with timing.section("epsinv_block"):
                        blk6, diag = epsinv_block(Zf, chi, v_eps, mesh=mesh, n_valid=n,
                                                  q0_head_value=head, q0_wings=wings)
                    with timing.section("write_slab"):
                        offset, _ = be.matrix_block_window(r.iq_file, 0, n_pad)
                        io.write_slab(be.MATRIX, blk6, offset=offset)
                    with timing.section("roundtrip_gate"):
                        proj = project_block(blk6, Zf, v_eps, mesh=mesh, n_valid=n,
                                             drop_head=name == "eps0mat")
                        del blk6
                        # v_eps[0] = 0 at q0, so V_ε carries no head term (the head is (E8)).
                        vv = np.zeros(n_pad); vv[:n] = v_eps
                        V_e = coulomb_gram(Zf, vv, mesh=mesh)
                        del Zf
                        metrics_dev = _projection_metrics_dev(proj, V_e, chi, Wc, mesh)
                        del proj, V_e
                    pending_diag.append((r, n, head, qw, qd, anti, metrics_dev, diag))
                    del Z, chi, V, Wc
                del algebra
                # Batched end-of-loop diagnostic device_get instead of per-q blocking syncs.
                with timing.section("diagonals"):
                    if pending_diag:
                        pulled = jax.device_get([(m, d) for *_, m, d in pending_diag])
                        for (r, n, head, qw, qd, anti, _, _), (m_host, d_host) in zip(
                                pending_diag, pulled):
                            err, rt = _enforce_projection_metrics(
                                np.asarray(m_host, dtype=np.float64), r.iq_store, name)
                            d = np.asarray(d_host)[:n]
                            diags.append((r.iq_file, d))
                            figs.append({"q": np.round(r.q_file, 6).tolist(), "iq_file": int(r.iq_file),
                                         "iq_store": int(r.iq_store), "g0": np.asarray(r.g0).tolist(),
                                         "sym_row": int(r.sym_row), "antiunitary": anti,
                                         "nmtx": n, "projection_err": err, "roundtrip_vs_W": rt,
                                         "head": (None if head is None else complex(head)),
                                         **({"q0_wings": qw} if qw else {}), **qd})
                            log.info(f"    {name}[{r.iq_file}] nmtx {n}: block identity {err:.2e}, "
                                     f"Zᴴ(ε⁻¹−1)vZ vs W−V {rt:.2e}"
                                     + ("" if head is None else f", head ε⁻¹_00(q0)={complex(head):.6f}"))
                    del pending_diag
            with timing.section("diagonals"):
                def _commit_epsmat():
                    be.write_q_diagonals(tmp_path, diags)
                    os.replace(tmp_path, path)

                rank0_transaction(path, stage=f"epsmat.{name}.commit", write=_commit_epsmat)
        except BaseException:
            if rank0:
                try:
                    if os.path.lexists(tmp_path):
                        os.unlink(tmp_path)
                except OSError as cleanup_exc:
                    log.debug(f"epsmat staging cleanup ignored for {tmp_path}: {cleanup_exc}")
            raise
        out[name] = {"path": path, "ecuts": ecuts, "q": figs,
                     **({"q0_body": q0_body} if name == "eps0mat" else {})}
    return out


# ---------------------------------------------------------------------------
# Projection: BerkeleyGW eps files -> W_μν on the bundle's stored q
# ---------------------------------------------------------------------------

#: The ``W0_source`` stamp of a projected screening: the GW driver's
#: ``screening_source = bgw_epsmat`` admits only datasets carrying it.
W_SOURCE_BGW = "bgw_epsmat"
#: GATE epsmat_project_passivity.  The whitened correlation K = Bᴴ W_c B of a
#: passive ε⁻¹ at ω = 0 or ω = iω_p lies in [−1, 0] (a compression of
#: v^½(ε⁻¹ − 1)v^½); an eigenvalue above this fraction of |K_min| is a sign,
#: orientation or basis defect, not physics.
PASSIVITY_TOL = 1.0e-3
#: The two files' frequency tables must agree to this (eV).
FREQ_MATCH_TOL_EV = 1.0e-9
#: BerkeleyGW ``icutv`` by LORRAX ``sys_dim`` (``TRUNC_NONE``, ``TRUNC_SLAB``).
ICUTV_OF_SYS_DIM_BGW = {3: 0, 2: 6}


class ProjectFrequency(NamedTuple):
    """One BerkeleyGW frequency row LORRAX consumes, and the dataset it becomes."""
    ifreq: int
    omega_ry: complex
    role: str                    # "static" (W(0)) or "probe" (the GN-PPM W(iω_p))
    dataset: str                 # "W0_qmunu" or "Wp_qmunu"


def projection_frequencies(heads):
    """The frequency rows of BerkeleyGW's files that become W_μν datasets, or refuse.

    ``freq_dep 0`` (static) gives W(0) → ``W0_qmunu``.
    ``freq_dep 1`` (Hybertsen–Louie PPM) and ``freq_dep 2`` (full-frequency)
    extract index 0 (ω = 0) → ``W0_qmunu`` for LORRAX BSE and static COHSEX.
    ``freq_dep 3`` (Godby–Needs: ω = 0 and iω_p) gives W(0) → ``W0_qmunu`` and
    W(iω_p) → ``Wp_qmunu``, the two supports of LORRAX's GN-PPM fit.
    BerkeleyGW stores ``freqs (nfreq, 2)`` as (Re, Im) in eV.  Unsupported
    ``freq_dep`` values and two files with different frequency tables refuse.
    """
    from common.units import RYD_TO_EV
    ref = None
    for name, h in heads.items():
        dep = int(h["freqs/freq_dep"])
        f = np.asarray(h["freqs/freqs"], dtype=np.float64).reshape(-1, 2)
        if dep not in (0, 1, 2, 3):
            _refuse("epsmat_project_freq_dep", f"{name}.h5 freq_dep {dep}",
                    "0 (static), 1 (HL-PPM), 2 (full-frequency static index 0), "
                    "or 3 (Godby-Needs: omega = 0 and i omega_p)",
                    "LORRAX projects omega = 0 (for BSE/COHSEX) and optionally the GN i omega_p probe",
                    "run BerkeleyGW epsilon with frequency_dependence 0, 1, 2, or 3")
        tol = FREQ_MATCH_TOL_EV
        if dep == 0:
            shape_ok = f.shape[0] == 1 and bool(np.all(np.abs(f[0]) <= tol))
        elif dep in (1, 2):
            shape_ok = f.shape[0] >= 1 and bool(np.all(np.abs(f[0]) <= tol))
        else:  # dep == 3
            shape_ok = (f.shape[0] == 2 and bool(np.all(np.abs(f[0]) <= tol))
                        and abs(f[1, 0]) <= tol and f[1, 1] > tol)
        if not shape_ok:
            _refuse("epsmat_project_freqs", f"{name}.h5 freqs {f.tolist()} eV at freq_dep {dep}",
                    "row 0 at (0, 0) eV (and row 1 at (0, omega_p > 0) for freq_dep 3)",
                    "row 0 is static W(0) and row 1 (freq_dep 3) is the imaginary-axis GN probe",
                    "project an epsilon file whose frequency index 0 is omega = 0")
        if ref is None:
            ref = (dep, f, name)
        elif ref[0] != dep or ref[1].shape != f.shape or np.max(np.abs(ref[1] - f)) > tol:
            _refuse("epsmat_project_freqs_differ",
                    f"{ref[2]}.h5 {ref[1].tolist()} vs {name}.h5 {f.tolist()} eV",
                    "one frequency table", "every q of a W row is one frequency",
                    "project eps0mat.h5 and epsmat.h5 of one epsilon run")
    rows = [ProjectFrequency(0, 0j, "static", "W0_qmunu")]
    if ref[0] == 3:
        rows.append(ProjectFrequency(1, 1j * float(ref[1][1, 1]) / RYD_TO_EV, "probe", "Wp_qmunu"))
    return rows


class ProjectionHeadPathway(NamedTuple):
    """Resolved q → 0 head/wing projection pathway for one BerkeleyGW ``eps0mat.h5``."""
    kind: str                    # "bulk_3d" | "slab_2d" | "slab_2d_nns" | "metal_3d_q0_zero" | "metal_3d_tf"
    drop_head: bool              # False only for metal_3d_q0_zero (preserves finite G=0 in W0)
    iq_body: int                 # eps0mat q-row used for the Gamma body (0 unless NNS reordered)
    sub_iqs: object              # (nsub,) int64 for slab_2d_nns, else None
    subweights: object           # (nsub,) float64 normalized to sum 1 for slab_2d_nns, else None
    nns_weights_sum: object      # raw sum of input subweights for slab_2d_nns, else None
    reason: str                  # human-readable summary


def resolve_projection_head_pathway(src, eps0_head, *, head_mode="auto"):
    """Select the physically exact q → 0 head/wing pathway from ``eps0mat.h5`` metadata.

    Pathways:
      * ``bulk_3d``: 3D bulk insulator (``icutv = 0``, ``|q0| > 0``).
      * ``slab_2d``: 2D slab non-subsampled (``icutv = 6``).
      * ``slab_2d_nns``: 2D slab NNS subsampled (``icutv = 6``, ``subsample = 1`` / ``subweights``).
      * ``metal_3d_q0_zero``: 3D metal with literal ``q0 = 0`` (preserves finite ``G = 0`` in ``W0``).
      * ``metal_3d_tf``: 3D metal with small nonzero ``q0`` (Thomas–Fermi mini-BZ head).
    """
    mode = str(head_mode or "auto").strip().lower()
    if mode not in ("auto", "insulator", "metal"):
        _refuse("epsmat_head_mode", f"head_mode={head_mode!r}", "auto | insulator | metal",
                "selects the q → 0 head projection pathway", "set head_mode")
    sys_dim = int(src.config.sys_dim)
    qpts = np.asarray(eps0_head["qpts"], dtype=np.float64).reshape(-1, 3)
    if qpts.shape[0] < 1:
        _refuse("epsmat_project_inputs", "eps0mat.h5 has 0 q-points", ">= 1 q-point",
                "Gamma requires an eps0mat block", "check eps0mat.h5")
    bvec = np.asarray(src.geometry.bvec, dtype=np.float64)
    q_cart = qpts @ bvec
    q_norms = np.linalg.norm(q_cart, axis=1)

    if sys_dim == 2:
        if mode == "metal":
            _refuse("epsmat_project_metal_2d", "head_mode=metal with sys_dim=2",
                    "sys_dim=3 for metallic projection, or head_mode=auto/insulator for 2D slabs",
                    "2D metallic head screening is not yet supported in LORRAX",
                    "set head_mode = auto on a gapped 2D slab")
        sub_flag = int(eps0_head.get("params/subsample", 0)) != 0
        subweights_raw = eps0_head.get("subweights", None)
        is_sub = sub_flag or (subweights_raw is not None and np.asarray(subweights_raw).size > 0)
        if is_sub:
            if subweights_raw is None:
                _refuse("epsmat_project_subweights",
                        "eps0mat.h5 sets subsample=1 without subweights",
                        "eps_header/qpoints/subweights or subweights.dat beside eps0mat.h5",
                        "NNS subsampled 2D mini-BZ averaging requires the subcell weights",
                        "provide subweights in eps0mat.h5 or place subweights.dat in bgw_reference")
            w_sub = np.asarray(subweights_raw, dtype=np.float64).reshape(-1)
            if w_sub.size == 0 or not np.all(np.isfinite(w_sub)) or np.any(w_sub < 0.0) or float(np.sum(w_sub)) <= 0.0:
                _refuse("epsmat_project_subweights", f"invalid subweights {w_sub.tolist()[:8]}",
                        "non-negative finite weights with positive sum",
                        "NNS weights are Voronoi subcell area fractions",
                        "check eps0mat.h5 subweights / subweights.dat")
            nq = int(qpts.shape[0])
            if w_sub.size == nq:
                sub_iqs = np.arange(nq, dtype=np.int64)
                iq_body = int(np.argmin(q_norms))
            elif w_sub.size == nq - 1:
                sub_iqs = np.arange(1, nq, dtype=np.int64)
                iq_body = 0
            else:
                _refuse("epsmat_project_subweights",
                        f"len(subweights)={w_sub.size} vs eps0mat nq={nq}",
                        "len(subweights) equal to nq or nq - 1",
                        "each subweight must pair with one eps0mat q-point",
                        "check subweights against eps0mat.h5 qpoints/qpts")
            if np.any(q_norms[sub_iqs] <= 1.0e-12):
                _refuse("epsmat_project_q0_zero",
                        f"subsampled 2D eps0mat contains q=0 at rows {np.flatnonzero(q_norms[sub_iqs] <= 1e-12).tolist()}",
                        "nonzero in-plane subsampled q-points",
                        "v_2D(q) diverges at q = 0",
                        "use nonzero NNS subsampled q-points")
            w_sum = float(np.sum(w_sub))
            return ProjectionHeadPathway(
                kind="slab_2d_nns", drop_head=True, iq_body=iq_body,
                sub_iqs=sub_iqs, subweights=w_sub / w_sum, nns_weights_sum=w_sum,
                reason=f"2D slab NNS subsampled ({w_sub.size} q-points, sum(w)={w_sum:.6g}, body row {iq_body})",
            )
        if q_norms[0] <= 1.0e-12:
            _refuse("epsmat_project_q0_zero", "2D slab eps0mat.h5 has q0 = (0, 0, 0)",
                    "a small nonzero in-plane q0 (e.g. [0.001, 0, 0])",
                    "2D slab screening requires finite |q0| to fit alpha_2D",
                    "run BerkeleyGW epsilon with a nonzero in-plane q0")
        return ProjectionHeadPathway(
            kind="slab_2d", drop_head=True, iq_body=0,
            sub_iqs=None, subweights=None, nns_weights_sum=None,
            reason="2D slab non-subsampled (Ismail-Beigi alpha_2D model fitted at q0)",
        )

    if sys_dim == 3:
        if q_norms[0] <= 1.0e-12:
            if mode == "insulator":
                _refuse("epsmat_project_q0_zero", "eps0mat.h5 has q0 = (0, 0, 0) with head_mode=insulator",
                        "nonzero q0 for an insulator, or head_mode=auto/metal for a 3D metal",
                        "an insulator dielectric matrix at q=0 requires a small finite q0 shift",
                        "set head_mode = auto or provide an insulating eps0mat.h5 with q0 != 0")
            return ProjectionHeadPathway(
                kind="metal_3d_q0_zero", drop_head=False, iq_body=0,
                sub_iqs=None, subweights=None, nns_weights_sum=None,
                reason="3D metal with literal q0 = 0 (preserving finite G = 0 head and wings in W0_qmunu)",
            )
        intraband = int(eps0_head.get("params/intraband_flag", 0))
        is_metal_wfn = eps0_head.get("is_metal_wfn", None)
        is_metal_nonzero = (
            mode == "metal"
            or (mode == "auto" and (intraband != 0 or is_metal_wfn is True))
        )
        if is_metal_nonzero:
            return ProjectionHeadPathway(
                kind="metal_3d_tf", drop_head=True, iq_body=0,
                sub_iqs=None, subweights=None, nns_weights_sum=None,
                reason=f"3D metal at finite q0 (Thomas-Fermi mini-BZ head; intraband_flag={intraband}, mode={mode})",
            )
        return ProjectionHeadPathway(
            kind="bulk_3d", drop_head=True, iq_body=0,
            sub_iqs=None, subweights=None, nns_weights_sum=None,
            reason="3D bulk insulator (isotropic S_cart_head + mini-BZ whead = vc0 * eps^-1_00 + q0 wings)",
        )

    _refuse("epsmat_project_crystal", f"sys_dim {sys_dim}", "2 (slab) or 3 (bulk)",
            "q → 0 head projection is defined for 2D slabs and 3D bulk only",
            "use a 2D slab or 3D bulk deck")


def compute_projected_head_state(src, eps0_head, pathway, freqs, heads_bgw, *, sub_heads_bgw=None):
    """Compute ``vhead``, ``whead``, and ``S_cart_head`` for the resolved ``eps0mat.h5`` pathway.

    Every scalar is in LORRAX's canonical bare head units (Ry·bohr³, no ``1/Ω``),
    matching ``vcoul.Bulk3D.q0_average``, ``vcoul.Slab2D.q0_average``, and
    ``bse.bse_head`` / ``bse.bse_densify``.
    """
    from ffi import _services
    _services.ensure_on_path()
    import vcoul

    bvec = np.asarray(src.geometry.bvec, dtype=np.float64)
    omega = float(src.geometry.cell_volume)
    analytic_sphere = bool(src.config.head.head_minibz_average)
    vhead_override = getattr(src.config.head, "vhead", None)
    qpts = np.asarray(eps0_head["qpts"], dtype=np.float64).reshape(-1, 3)
    q0_vec = qpts[int(pathway.iq_body)]
    eps0_static = complex(heads_bgw[0])

    if pathway.kind == "bulk_3d":
        if not np.isfinite(eps0_static) or float(eps0_static.real) <= 0.0:
            _refuse("epsmat_project_head_nonpositive", f"eps^-1_00(q0, 0) = {eps0_static}",
                    "finite positive Re(eps^-1_00(q0, 0))",
                    "3D bulk insulator static screening requires 0 < eps^-1_00 <= 1",
                    "check eps0mat.h5 head element")
        eps0_re = float(eps0_static.real)
        s_iso = min(0.0, -(1.0 / eps0_re - 1.0) / (8.0 * np.pi))
        S_cart = np.diag([s_iso, s_iso, s_iso]).astype(np.complex128)
        vc0_calc, _ = vcoul.get_kernel(3).q0_average(
            src.geometry, src.kgrid, S_cart=S_cart,
            analytic_sphere=analytic_sphere, method="auto",
        )
        vc0 = complex(vhead_override) if vhead_override is not None else complex(vc0_calc)
        whead = np.asarray([
            vc0 * (complex(float(np.real(hb)), 0.0) if fr.role == "static" else complex(hb))
            for fr, hb in zip(freqs, heads_bgw)
        ], dtype=np.complex128)
        note = (
            f"3D isotropic S_cart_head derived from single-direction BGW q0="
            f"{np.round(q0_vec, 6).tolist()}; head_wing_L/R carry only the q0_hat "
            f"projection (anisotropic 3D crystals require dipole.h5 or multi-q0 "
            f"directional sampling for full 3x3 anisotropy)"
        )
        return {
            "vhead": vc0,
            "whead": whead,
            "S_cart_head": S_cart,
            "head_source": "bgw_eps0mat_bulk_3d",
            "anisotropy_note": note,
            "eps_m_static": 1.0 / eps0_re,
        }

    if pathway.kind == "slab_2d":
        if not np.isfinite(eps0_static) or float(eps0_static.real) <= 0.0:
            _refuse("epsmat_project_head_nonpositive", f"eps^-1_00(q0, 0) = {eps0_static}",
                    "finite positive Re(eps^-1_00(q0, 0))",
                    "2D slab static screening requires 0 < eps^-1_00 <= 1",
                    "check eps0mat.h5 head element")
        eps0_re = float(eps0_static.real)
        zc = vcoul.Slab2D.truncation_half_height(src.geometry)
        q0c = q0_vec @ bvec
        q0_xy2 = float(q0c[0] ** 2 + q0c[1] ** 2)
        if q0_xy2 <= 1.0e-24:
            _refuse("epsmat_project_q0_zero", f"2D slab q0={q0_vec.tolist()} has zero in-plane norm",
                    "nonzero in-plane q0", "alpha_2D fit divides by |q0_xy|^2",
                    "provide an eps0mat.h5 with nonzero in-plane q0")
        v_2d_q0 = float(bare_v_bgw_units(src, q0_vec, np.zeros((1, 3), int))[0])
        s_par = min(0.0, -(1.0 / eps0_re - 1.0) / (v_2d_q0 * q0_xy2))
        alpha_2d = float(-8.0 * np.pi * zc * s_par)
        S_cart = np.diag([s_par, s_par, 0.0]).astype(np.complex128)
        slab_k = vcoul.get_kernel(2)
        vc0_calc, wc0_static = slab_k.q0_average(src.geometry, src.kgrid, S_cart=S_cart)
        vc0 = complex(vhead_override) if vhead_override is not None else complex(vc0_calc)
        whead = np.empty(len(freqs), dtype=np.complex128)
        for f_i, (fr, hb) in enumerate(zip(freqs, heads_bgw)):
            if fr.role == "static":
                whead[f_i] = complex(float(np.real(wc0_static)), 0.0)
            else:
                hb_re = float(np.real(hb))
                if hb_re > 0.0:
                    sp_p = min(0.0, -(1.0 / hb_re - 1.0) / (v_2d_q0 * q0_xy2))
                    _, wc0_p = slab_k.q0_average(
                        src.geometry, src.kgrid,
                        S_cart=np.diag([sp_p, sp_p, 0.0]).astype(np.complex128),
                    )
                    whead[f_i] = complex(wc0_p)
                else:
                    whead[f_i] = vc0 * complex(hb)
        note = (
            f"2D in-plane isotropic S_cart_head (alpha_2D={alpha_2d:.4f} bohr) fitted "
            f"from BGW eps0mat at q0={np.round(q0_vec, 6).tolist()}; whead integrated "
            f"by exact vcoul.Slab2D Wigner-Seitz cubature; head_wing_L/R carry q0_hat"
        )
        return {
            "vhead": vc0,
            "whead": whead,
            "S_cart_head": S_cart,
            "alpha_2d_bohr": alpha_2d,
            "head_source": "bgw_eps0mat_slab_2d",
            "anisotropy_note": note,
        }

    if pathway.kind == "slab_2d_nns":
        sub_iqs = np.asarray(pathway.sub_iqs, dtype=np.int64)
        w_norm = np.asarray(pathway.subweights, dtype=np.float64)
        zc = vcoul.Slab2D.truncation_half_height(src.geometry)
        q_sub = qpts[sub_iqs]
        v_2d_sub = np.asarray(
            [float(bare_v_bgw_units(src, qs, np.zeros((1, 3), int))[0]) for qs in q_sub],
            dtype=np.float64,
        )
        whead = np.empty(len(freqs), dtype=np.complex128)
        for f_i, fr in enumerate(freqs):
            val = complex(np.sum(w_norm * sub_heads_bgw[:, f_i] * v_2d_sub))
            whead[f_i] = complex(val.real, 0.0) if fr.role == "static" else val
        slab_k = vcoul.get_kernel(2)
        vc0_calc, _ = slab_k.q0_average(
            src.geometry, src.kgrid, S_cart=np.zeros((3, 3), dtype=np.complex128),
        )
        vc0 = complex(vhead_override) if vhead_override is not None else complex(vc0_calc)
        q_sub_c = q_sub @ bvec
        q_sub_xy2 = q_sub_c[:, 0] ** 2 + q_sub_c[:, 1] ** 2
        s_min = int(np.argmin(q_sub_xy2))
        if float(q_sub_xy2[s_min]) <= 1.0e-24:
            _refuse("epsmat_project_q0_zero", "2D NNS subsampled q-point has zero in-plane norm",
                    "nonzero in-plane subsampled q-points", "alpha_2D fit divides by |q_xy|^2",
                    "check subsampled eps0mat.h5 qpoints/qpts")
        eps_min_re = float(np.real(sub_heads_bgw[s_min, 0]))
        if not np.isfinite(eps_min_re) or eps_min_re <= 0.0:
            _refuse("epsmat_project_head_nonpositive",
                    f"NNS smallest-|q| eps^-1_00(q_s, 0) = {sub_heads_bgw[s_min, 0]}",
                    "finite positive Re(eps^-1_00)",
                    "2D slab screening requires positive static eps^-1_00",
                    "check subsampled eps0mat.h5")
        s_par = min(0.0, -(1.0 / eps_min_re - 1.0) / (float(v_2d_sub[s_min]) * float(q_sub_xy2[s_min])))
        alpha_2d = float(-8.0 * np.pi * zc * s_par)
        S_cart = np.diag([s_par, s_par, 0.0]).astype(np.complex128)
        nns_bare_v = float(np.sum(w_norm * v_2d_sub))
        note = (
            f"2D NNS subsampled whead ({len(sub_iqs)} points, <v_2D>_NNS={nns_bare_v:.4f} vs "
            f"<v_2D>_WS={complex(vc0_calc).real:.4f} Ry*bohr^3); S_cart_head "
            f"(alpha_2D={alpha_2d:.4f} bohr) fitted at smallest |q_s|"
        )
        return {
            "vhead": vc0,
            "whead": whead,
            "S_cart_head": S_cart,
            "alpha_2d_bohr": alpha_2d,
            "nns_weights_sum": float(pathway.nns_weights_sum),
            "nns_bare_v_avg": nns_bare_v,
            "head_source": "bgw_eps0mat_slab_2d_nns",
            "anisotropy_note": note,
        }

    if pathway.kind == "metal_3d_q0_zero":
        if not np.isfinite(eps0_static) or float(eps0_static.real) < -1.0e-6:
            _refuse("epsmat_project_head_nonpositive", f"metallic eps^-1_00(0, 0) = {eps0_static}",
                    "finite non-negative Re(eps^-1_00(0, 0))",
                    "passive static metallic screening satisfies 0 <= eps^-1_00 <= 1",
                    "check metallic eps0mat.h5 head element")
        vcoul_head_arr = eps0_head.get("vcoul_head", None)
        vc0_file = (
            float(vcoul_head_arr[int(pathway.iq_body)])
            if (vcoul_head_arr is not None and int(pathway.iq_body) < len(vcoul_head_arr)
                and np.isfinite(vcoul_head_arr[int(pathway.iq_body)])
                and float(vcoul_head_arr[int(pathway.iq_body)]) > 0.0)
            else None
        )
        if vhead_override is not None:
            vc0 = complex(vhead_override)
        elif vc0_file is not None:
            vc0 = complex(vc0_file)
        elif src.head.get("vhead") is not None and float(np.real(src.head["vhead"])) > 0.0:
            vc0 = complex(src.head["vhead"])
        else:
            vc0_calc, _ = vcoul.get_kernel(3).q0_average(
                src.geometry, src.kgrid, epshead=1.0,
                analytic_sphere=analytic_sphere, method="auto",
            )
            vc0 = complex(vc0_calc)
        vc0_re = float(vc0.real)
        v0_ry = vc0_re / omega
        metal_w00 = float(np.real(vc0_re * eps0_static))
        whead = np.zeros(len(freqs), dtype=np.complex128)
        note = (
            f"3D metal q0=0: finite G=0 head (W_00={metal_w00:.6g} Ry*bohr^3, "
            f"vc0={vc0_re:.6g} Ry*bohr^3, eps^-1_00={float(eps0_static.real):.6g}) "
            f"and G=0 wings preserved directly inside W0_qmunu[Gamma] (drop_head=False); "
            f"whead stored as 0 to avoid double-counting"
        )
        return {
            "vhead": vc0,
            "whead": whead,
            "S_cart_head": None,
            "metal_v0_ry": v0_ry,
            "metal_w00_ry_bohr3": metal_w00,
            "head_source": "bgw_eps0mat_metal_q0_zero",
            "anisotropy_note": note,
        }

    # pathway.kind == "metal_3d_tf"
    if not np.isfinite(eps0_static) or float(eps0_static.real) <= 0.0:
        _refuse("epsmat_project_head_nonpositive", f"metallic eps^-1_00(q0, 0) = {eps0_static}",
                "finite positive Re(eps^-1_00(q0, 0))",
                "Thomas-Fermi kappa^2 requires positive eps^-1_00(q0, 0)",
                "check eps0mat.h5 head element")
    eps0_re = float(eps0_static.real)
    q0c = q0_vec @ bvec
    q0sq = float(np.dot(q0c, q0c))
    kappa2 = max(0.0, q0sq * (1.0 / eps0_re - 1.0))
    if kappa2 > 0.0:
        vc0_calc, wc0_static = vcoul.get_kernel(3).q0_average(
            src.geometry, src.kgrid, static_kappa2=kappa2,
            analytic_sphere=analytic_sphere, method="auto",
        )
    else:
        vc0_calc, wc0_static = vcoul.get_kernel(3).q0_average(
            src.geometry, src.kgrid, epshead=1.0,
            analytic_sphere=analytic_sphere, method="auto",
        )
    vc0 = complex(vhead_override) if vhead_override is not None else complex(vc0_calc)
    whead = np.asarray([
        complex(float(np.real(wc0_static)), 0.0) if fr.role == "static" else vc0 * complex(hb)
        for fr, hb in zip(freqs, heads_bgw)
    ], dtype=np.complex128)
    note = (
        f"3D metal Thomas-Fermi mini-BZ head (kappa_TF^2={kappa2:.6g} bohr^-2) "
        f"fitted from BGW eps0mat at q0={np.round(q0_vec, 6).tolist()}"
    )
    return {
        "vhead": vc0,
        "whead": whead,
        "S_cart_head": None,
        "static_kappa2": kappa2,
        "head_source": "bgw_eps0mat_metal_tf",
        "anisotropy_note": note,
    }


def check_bgw_crystal(src, heads):
    """GATE ``epsmat_project_crystal``: BerkeleyGW's files describe the bundle's crystal.

    Same q grid, the same cell volume, and BerkeleyGW's Coulomb truncation
    (``icutv``) equal to the producer's ``sys_dim`` (0 bulk, 6 slab); the q
    rows and G lists are matched one by one later.
    """
    sys_dim = int(src.config.sys_dim)
    want_icutv = ICUTV_OF_SYS_DIM_BGW.get(sys_dim)
    for name, h in heads.items():
        grid = tuple(int(x) for x in np.asarray(h["qpoints/qgrid"]).reshape(-1))
        celvol = float(h["celvol"])
        icutv = int(h["params/icutv"])
        bad = []
        if grid != tuple(int(k) for k in src.kgrid):
            bad.append(f"qgrid {grid} vs the bundle's {tuple(src.kgrid)}")
        if abs(celvol - float(src.geometry.cell_volume)) > 1e-8 * float(src.geometry.cell_volume):
            bad.append(f"cell volume {celvol} vs {float(src.geometry.cell_volume)} bohr^3")
        if want_icutv is None or icutv != want_icutv:
            bad.append(f"icutv {icutv} vs sys_dim {sys_dim} (want icutv {want_icutv})")
        if bad:
            _refuse("epsmat_project_crystal", f"{name}.h5: " + "; ".join(bad),
                    "the producer's crystal, q grid and Coulomb truncation",
                    "W = ε⁻¹ v is projected with LORRAX's v on the bundle's ζ",
                    "run BerkeleyGW epsilon on the bundle's WFN with the matching truncation")


class ImportRow(NamedTuple):
    """One stored q and the BerkeleyGW block that gives it (theory §4)."""
    iq_store: int
    name: str                    # "eps0mat" (Γ, at BerkeleyGW's q0) or "epsmat"
    iq_file: int
    g0: np.ndarray               # sym_row 0: ζ̃_{q_file}(G) = ζ̃_{q_store}(G + g0)
    sym_row: int                 # 0, or the SymMaps row with q_store ≡ S q_file


def import_q_plan(src, heads, *, iq_gamma=0):
    """The BerkeleyGW block of every stored q, or refuse naming every uncovered q.

    Γ is ``eps0mat`` row ``iq_gamma`` (0 by default).  Any other stored q takes
    an ``epsmat`` row that is the same q up to a reciprocal lattice vector, else
    one that a symmetry of the WFN maps onto it (``SymMaps.operation_rows``; the
    antiunitary rows only on a measured time-reversal-invariant deck), the way
    BerkeleyGW's Sigma unfolds its own irreducible q list.
    """
    sym = src.sym
    n_sym = int(np.asarray(sym.sym_matrices).shape[0])
    rows = np.arange(2 * n_sym if bool(getattr(sym, "trs_allowed", False)) else n_sym,
                     dtype=np.int32)
    S_all = np.asarray(sym.operation_rows(rows)[0], dtype=np.float64)
    q_file = heads["epsmat"]["qpts"] if "epsmat" in heads else np.zeros((0, 3))
    gamma = set(np.flatnonzero(np.all(np.abs(src.q_stored) < 1e-12, axis=1)).tolist())
    plan, missing = [], []
    for iq, q in enumerate(np.asarray(src.q_stored, dtype=np.float64)):
        if iq in gamma:
            plan.append(ImportRow(iq, "eps0mat", int(iq_gamma), np.zeros(3, np.int64), 0))
            continue
        if q_file.shape[0] == 0:
            missing.append(q)
            continue
        idx, g0s = match_q_umklapp(q_file, q[None])
        if int(idx[0]) >= 0:
            plan.append(ImportRow(iq, "epsmat", int(idx[0]), -g0s[0], 0))
            continue
        d = q[None, None, :] - np.einsum("rij,fj->rfi", S_all, q_file)
        hit = np.all(np.abs(d - np.rint(d)) < 1e-6, axis=-1)
        if not hit.any():
            missing.append(q)
            continue
        r, f = (int(x) for x in np.argwhere(hit)[0])
        plan.append(ImportRow(iq, "epsmat", f, np.zeros(3, np.int64), int(rows[r])))
    if missing:
        _refuse("epsmat_project_q_coverage",
                f"{len(missing)} stored q without a BerkeleyGW row: "
                f"{np.round(np.asarray(missing), 6).tolist()[:8]}",
                "every stored q an umklapp or symmetry image of an epsmat.h5 q (Γ: eps0mat.h5)",
                "W is projected per stored q; a missing q has no screening",
                "run BerkeleyGW epsilon on the irreducible q list of the bundle's WFN and grid")
    return plan


def import_gvectors(src, row, q_file, g_file):
    """Stored-q G of each file G, the Fourier phase and the TR bit (theory §4).

    ``G_s = S(q_file + G_f) − q_store`` for the row's action S; then
    ``ε⁻¹_{q_store}(G_s, G_s') = φ_s ε̃(G_f, G_f') φ̄_s'`` with ε̃ the file's
    block (conjugated on an antiunitary row) and φ the export's own phase
    (:func:`parent_gvectors`, which must map every G_s back to its G_f).
    Returns ``(G_s (n, 3) int, φ (n,) or None, anti)``.
    """
    from types import SimpleNamespace
    if row.sym_row == 0:
        return np.asarray(g_file) + np.asarray(row.g0)[None, :], None, False
    S = np.asarray(src.sym.operation_rows(int(row.sym_row))[0], dtype=np.float64)
    q_s = np.asarray(src.q_stored[row.iq_store], dtype=np.float64)
    gs_f = (np.asarray(q_file)[None, :] + np.asarray(g_file)) @ S.T - q_s[None, :]
    g_s = np.rint(gs_f).astype(np.int64)
    plan = QPlan(0, 0, q_s, np.zeros(3, np.int64), None, int(row.sym_row))
    back, phase, anti = parent_gvectors(
        SimpleNamespace(sym=src.sym, q_stored=np.asarray(q_file)[None]), plan, g_s)
    if (not np.allclose(gs_f, g_s, rtol=0.0, atol=1e-6)
            or not np.array_equal(np.asarray(back), np.asarray(g_file))):
        _refuse("epsmat_project_image", f"stored q {np.round(q_s, 6).tolist()} from file q "
                f"{np.round(q_file, 6).tolist()} by row {row.sym_row}",
                "an exact, invertible G relabel", "the rotated block would mix G vectors",
                "report the WFN symmetry header")
    return g_s, phase, bool(anti)


def import_zeta_face(Z, slots, phase, anti, *, mesh, n, n_pad):
    """ζ̃ on the file's G list in the file block's frame: ``(φ̄ ζ̃)^(*)``, a face.

    With ε⁻¹_s = Φ ε̃ Φᴴ (:func:`import_gvectors`) and W_c = Zᴴ(ε⁻¹_s − 1)vZ,
    the phase moves onto ζ̃ as ``Z' = Φᴴ Z``; on an antiunitary row the
    block is ε̃ = conj(ε_f), so ``W_c = conj(Z''ᴴ (ε_f − 1) v Z'')`` with
    ``Z'' = conj(Z')`` (the caller conjugates the projected W_c).
    """
    Zf = zeta_face(Z, slots, mesh=mesh, n_pad=n_pad)
    if phase is not None:
        ph = np.ones(n_pad, np.complex128)
        ph[:n] = np.conj(np.asarray(phase))
        Zf = _scale_columns(mesh)[0](Zf, jnp.asarray(ph))
    return jnp.conj(Zf) if anti else Zf


def projection_price(mu_pad, n_pad, ranks, n_blocks=1):
    """Per-rank device bytes of one stored q of the projection (``lxkit.memory.Price``).

    Resident: V, W_c, V + W_c, B and K (five μ faces, 16 μ_pad²/P each), the
    file blocks of one read (``n_blocks`` of 16 n_pad²/P each,
    :func:`frequency_tile`, plus the one-frequency slice copy the projection
    takes of a read of more than one) and ζ̃ on the eps G list with its phased
    copy (2 × 16 μ_pad n_pad/P); fixed: the two live SUMMA panels
    (``PANEL_BYTES`` each).  Theory §8.
    """
    from lxkit import memory
    blocks = int(n_blocks) + (1 if int(n_blocks) > 1 else 0)
    spread = (5 * 16.0 * mu_pad ** 2 + blocks * 16.0 * n_pad ** 2
              + 2 * 16.0 * mu_pad * n_pad)
    return memory.priced(2.0 * PANEL_BYTES, "epsmat projection: two SUMMA panels",
                         spread=spread, ranks=int(ranks))


def frequency_tile(n_pad, ranks, n_freq):
    """Frequency blocks of one stored q read together: the most whose per-rank
    bytes (16 n_pad²/P each, the (Re, Im) float64 block) fit
    ``runtime.tiles.TILE_BYTES``, at least 1 and at most ``n_freq``."""
    from runtime import tiles
    return tiles.tile_units(16.0 * float(n_pad) ** 2 / max(int(ranks), 1), int(n_freq))


@contextlib.contextmanager
def _bgw_readers(files, heads, mesh):
    """One SlabIO read handle per BerkeleyGW file present, for the whole q loop."""
    from file_io.slab_io import SlabIO
    with contextlib.ExitStack() as stack:
        yield {name: stack.enter_context(SlabIO(files[name], mode="r", mesh=mesh))
               for name in heads}


def _frequency_blocks(rd, iq_file, freqs, n_pad, f_tile, mesh):
    """``(frequency, block)`` of one file q, ``f_tile`` frequencies per read.

    BerkeleyGW's ω axis is contiguous in ``mats/matrix``
    ``(nq, 1, nfreq, n, n, 2)`` and ``freqs`` are its rows 0, 1, …, so
    ``f_tile`` consecutive rows are one hyperslab; each block is the
    ``(1, 1, 1, n_pad, n_pad, 2)`` slice :func:`bgw_epsmat.matrix_block_window`
    names.  Only one read's blocks are resident at a time.
    """
    from file_io import bgw_epsmat as be
    spec = P(None, None, None, "x", "y", None)
    if [fr.ifreq for fr in freqs] != list(range(len(freqs))):
        raise ValueError(f"GATE epsmat_project_freq_rows: got rows {[fr.ifreq for fr in freqs]}; "
                         "want 0, 1, ...; why: the read takes consecutive ω rows")
    for f0 in range(0, len(freqs), int(f_tile)):
        chunk = freqs[f0:f0 + int(f_tile)]
        offset, shape = be.matrix_block_window(iq_file, chunk[0].ifreq, n_pad)
        shape = shape[:2] + (len(chunk),) + shape[3:]
        blks = rd.read_slab(be.MATRIX, shape=shape, dtype=np.float64, offset=offset,
                            mesh=mesh, partition_spec=spec)
        for j, fr in enumerate(chunk):
            yield fr, (blks if len(chunk) == 1 else blks[:, :, j:j + 1])
        del blks


def bgw_file_fingerprint(path, head):
    """Provenance of one BerkeleyGW file: path, size, mtime and a header digest."""
    import hashlib
    import json
    st = os.stat(path)
    h = hashlib.sha256()
    for key in ("qpts", "nmtx", "freqs/freqs", "params/ecuts", "params/icutv", "qpoints/qgrid"):
        h.update(np.ascontiguousarray(np.asarray(head[key])).tobytes())
    return json.dumps({"path": os.path.abspath(path), "bytes": int(st.st_size),
                       "mtime": int(st.st_mtime), "header_sha256": h.hexdigest()})


def _copy_qirr_stamp(f, src_name, dst_name):
    """Give ``dst_name`` the q-wedge stamp of ``src_name`` (same q rows and centroids).

    The projected W rows are written on V's stored rows, so V's unfold tables
    and closure receipt describe them exactly; the table group is copied,
    not rebuilt, so the two digests agree by construction.
    """
    from symmetry_maps import QIRR_TABLE_SUFFIX
    if src_name + QIRR_TABLE_SUFFIX not in f:
        return
    if dst_name + QIRR_TABLE_SUFFIX in f:
        del f[dst_name + QIRR_TABLE_SUFFIX]
    f.copy(f[src_name + QIRR_TABLE_SUFFIX], dst_name + QIRR_TABLE_SUFFIX)
    for key, val in f[src_name].attrs.items():
        if str(key) == "q_storage" or str(key).startswith("qirr_"):
            f[dst_name].attrs[key] = val
    f[dst_name].attrs["qirr_data_ready"] = True


def _prepare_w0_lr_plan(src, pathway):
    """Prepare per-q LR channel metadata and sphere slots for ``W0_lr``, or ``None``."""
    if pathway.kind not in ("bulk_3d", "slab_2d", "slab_2d_nns"):
        log.info(f"  W0_lr       skipped for pathway {pathway.kind} "
                 "(metallic screening has no 1/q^2 semiconductor head pole)")
        return None
    from ffi import _services
    _services.ensure_on_path()
    from vcoul import lr_channels as vcoul_lr_channels
    from .lr_channels import slab_shells
    from .v_q_g_flat import v_head_fn_in_V

    sys_dim = int(src.config.sys_dim)
    bvec = np.asarray(src.geometry.bvec, dtype=np.float64)
    cell_volume = float(src.geometry.cell_volume)
    n_z = slab_shells(bvec) if sys_dim == 2 else 0
    mc_avg = bool(src.config.head.mc_average_vcoul_body)
    vfn = v_head_fn_in_V(
        mc_average_vcoul_body=mc_avg, sys_dim=sys_dim,
        kgrid=src.kgrid, bvec=bvec, cell_volume=cell_volume,
    )
    ch = vcoul_lr_channels(
        src.q_stored, bvec=bvec, sys_dim=sys_dim, n_z=n_z,
        head_fn=None if vfn is None else (lambda K: cell_volume * vfn(K)),
    )
    head_kernel = "point" if vfn is None else "minibz_average"
    n_q = int(src.q_stored.shape[0])
    n_L = int(ch.gvec.shape[1])
    slots_all = np.empty((n_q, n_L), dtype=np.int32)
    for iq in range(n_q):
        sphere = src.zeta.gvecs(q=[iq])[0]
        ngk = int(src.zeta.ngk_valid(q=[iq])[0])
        sl = zeta_slots(sphere, ngk, ch.gvec[iq], fill=-1)
        if np.any(sl < 0):
            log.warning(
                f"  W0_lr skipped: stored q {iq} LR channel G {ch.gvec[iq].tolist()} "
                "not all inside the stored ζ sphere (kgrid_fine srlr will be unavailable)"
            )
            return None
        slots_all[iq] = sl
    return {
        "ch": ch,
        "n_z": int(n_z),
        "sys_dim": sys_dim,
        "head_kernel": head_kernel,
        "slots": slots_all,
        "n_L": n_L,
    }


def run_epsmat_projection(cfg, mesh, *, print_fn=None):
    """Project BerkeleyGW's ε⁻¹ onto the bundle's ζ and write a variant bundle.

    For every stored q the BerkeleyGW block that gives it (an umklapp or a
    symmetry image, :func:`import_q_plan`; Γ is the eps0mat row chosen by
    :func:`resolve_projection_head_pathway`) is read tile by tile, at every
    frequency :func:`projection_frequencies` selects (static ``freq_dep 0``,
    static index 0 from HL-PPM ``freq_dep 1`` or full-frequency ``freq_dep 2``,
    or the Godby–Needs pair ``freq_dep 3``), and a COPY of the bundle in
    ``output_dir/tmp`` receives ``W_ω = V + Z_εᴴ [(ε⁻¹_ω − 1) diag(v)] Z_ε``
    (E7): ``W0_qmunu`` at ω = 0 and, from a Godby–Needs file, ``Wp_qmunu`` at
    iω_p.  Populates system-specific q → 0 head datasets (``vhead``, ``whead``,
    ``bgw_epsinv_head``, and for 3D insulators / 2D slabs: ``S_cart_head``,
    projected ``head_wing_L``/``head_wing_R``, ``S_cart_head_direct``, and
    ``W0_lr`` for ``kgrid_fine`` ``srlr`` BSE), while preserving the finite
    ``G = 0`` head directly inside ``W0_qmunu`` for 3D metals with ``q0 = 0``.
    LORRAX's own W(0) is not needed (e.g., an ``hf`` / ``x_only`` producer is
    sufficient); when the bundle has one the receipt compares the two.
    Returns the receipt dict.  The bundle is read through one handle
    (:func:`held_bundle`).
    """
    from common import timing
    with timing.section("open_source"):
        raw_src = open_export_source(cfg, mesh, require_w0=False)
    try:
        with held_bundle(raw_src, mesh) as src:
            return _run_epsmat_projection(cfg, mesh, src)
    finally:
        raw_src.zeta.close()


def _run_epsmat_projection(cfg, mesh, src):
    from file_io.commit_state import (
        open_h5_settled, prestripe_new_file, rank0_read_payload, set_commit_state,
    )
    import shutil
    from common import timing
    from common.collectives import (
        _reserve_staging_path, device_put_process_local, process_rank, rank0_transaction,
    )
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory
    from file_io import bgw_epsmat as be
    from file_io.slab_io import SlabIO
    from file_io.tagged_arrays import LR_CHANNELS_GROUP

    files = {name: os.path.join(cfg.bgw_reference, f"{name}.h5") for name in ("eps0mat", "epsmat")}

    def _read_bgw_heads():
        present = [name for name, p in files.items() if os.path.isfile(p)]
        out_h = {name: be.read_epsmat_header(files[name]) for name in present}
        if "eps0mat" in out_h and out_h["eps0mat"].get("subweights") is None:
            if int(out_h["eps0mat"].get("params/subsample", 0)) != 0:
                sw_path = os.path.join(cfg.bgw_reference, "subweights.dat")
                if os.path.isfile(sw_path):
                    out_h["eps0mat"]["subweights"] = be.read_subweights_dat(sw_path)
        return out_h

    heads = rank0_read_payload(
        cfg.bgw_reference,
        stage="epsmat_export.read_bgw_heads",
        read=_read_bgw_heads,
        mesh=mesh,
    )
    if "eps0mat" not in heads:
        _refuse("epsmat_project_inputs", f"no eps0mat.h5 under {cfg.bgw_reference}",
                "BerkeleyGW's eps0mat.h5 (and epsmat.h5 for q ≠ 0)",
                "every stored q needs its ε⁻¹", "set bgw_reference to the epsilon run dir")
    for name, h in heads.items():
        if int(h["params/matrix_type"]) != 0 or int(h["params/nmatrix"]) != 1:
            _refuse("epsmat_project_matrix_type", f"{name} matrix_type "
                    f"{int(h['params/matrix_type'])}, nmatrix {int(h['params/nmatrix'])}",
                    "ε⁻¹ (matrix_type 0), one spin matrix", "W = ε⁻¹ v",
                    "project an inverse dielectric file")
        undone = np.flatnonzero(np.asarray(h["qpoints/qpt_done"]).reshape(-1) == 0)
        if undone.size:
            _refuse("epsmat_project_incomplete", f"{name}.h5 q rows {undone.tolist()} not done",
                    "qpt_done = 1 on every row", "an unfinished row holds zeros, not ε⁻¹",
                    "finish the BerkeleyGW epsilon run")
    check_bgw_crystal(src, heads)
    freqs = projection_frequencies(heads)
    head_mode = getattr(cfg, "head_mode", "auto")
    pathway = resolve_projection_head_pathway(src, heads["eps0mat"], head_mode=head_mode)
    plan = import_q_plan(src, heads, iq_gamma=pathway.iq_body)
    n_rot = sum(r.sym_row != 0 for r in plan)
    n_g = sum(r.name == "eps0mat" for r in plan)
    dep0 = int(heads["eps0mat"]["freqs/freq_dep"])
    if dep0 in (1, 2):
        dep_label = "HL-PPM" if dep0 == 1 else "full-frequency"
        nfreq_file = int(heads["eps0mat"]["freqs/nfreq"])
        log.info(f"  freq_dep={dep0} ({dep_label}, {nfreq_file} stored frequencies): "
                 "projecting static omega=0 (index 0) -> W0_qmunu only (for BSE/COHSEX)")
    log.info("  frequencies " + ", ".join(
        f"{f.dataset} <- {f.role} ω = {f.omega_ry:.6f} Ry" for f in freqs))
    log.info(f"  head path   {pathway.kind}: {pathway.reason}")
    log.info(f"  q plan      {len(plan)} stored q: {n_g} from eps0mat, "
             f"{len(plan) - n_rot - n_g} umklapp and {n_rot} symmetry images from epsmat")
    log.info(f"  LORRAX W(0) {'in the bundle: compared' if src.w0_ready else 'absent: not compared'}")

    rank0 = process_rank() == 0
    out_tmp = os.path.join(cfg.output_dir, "tmp")
    target = os.path.join(out_tmp, os.path.basename(src.bundle))
    if os.path.abspath(out_tmp) == os.path.dirname(src.bundle):
        _refuse("epsmat_project_output", out_tmp, "a directory other than the source's",
                "the source bundle is never mutated", "choose a new output_dir")

    def _reserve_proj_tmp():
        os.makedirs(out_tmp, exist_ok=True)
        return _reserve_staging_path(target)

    tmp_target = rank0_read_payload(
        target, stage="epsmat.project.reserve", read=_reserve_proj_tmp, mesh=mesh
    )

    try:
        def _stage_bundle_copy():
            from file_io.paths import resolve_zeta_path
            prestripe_new_file(
                tmp_target, expected_bytes=os.path.getsize(src.bundle), nranks=int(mesh.devices.size)
            )
            shutil.copyfile(src.bundle, tmp_target)
            # Clear any stale W0_lr group from the copied producer bundle before SlabIO
            # creates the fresh W0_lr/Ft dataset (avoids shape/dtype clashes).
            with open_h5_settled(tmp_target, "a") as f:
                if LR_CHANNELS_GROUP in f:
                    set_commit_state(f, False)
                    del f[LR_CHANNELS_GROUP]
                    set_commit_state(f, True)
            link = resolve_zeta_path(out_tmp, mu_l=0, for_write=True)
            if not os.path.lexists(link):
                os.symlink(os.path.abspath(src.zeta._path), link)

        rank0_transaction(tmp_target, stage="epsmat.project.copy", write=_stage_bundle_copy)

        p = _square_side(mesh)
        n_max = max(int(heads[r.name]["nmtx"][r.iq_file]) for r in plan)
        ranks = int(mesh.devices.size)
        f_tile = frequency_tile(_pad_to(n_max, p * p), ranks, len(freqs))
        device_budget_bytes()
        # The frequency tile only if it fits the room; else one frequency per read,
        # the route (and price) before 2026-11-22.
        routes = [(f"{f_tile} frequencies per read",
                   projection_price(src.mu_pad, _pad_to(n_max, p * p), ranks, n_blocks=f_tile))]
        if f_tile > 1:
            routes.append(("one frequency per read",
                           projection_price(src.mu_pad, _pad_to(n_max, p * p), ranks, n_blocks=1)))
        chosen = memory.admit("epsmat.project", routes, memory.room(bucketed=False))
        if chosen != routes[0][0]:
            f_tile = 1
        price = dict(routes)[chosen]
        log.info(f"  memory      {price.bytes() / 2**30:.3f} GiB per device per q "
                 f"(nmtx_max {n_max}, μ carrier {src.mu_pad}, {f_tile} of {len(freqs)} "
                 f"frequency blocks per read; {price.describe()})")

        def _read_proj_meta():
            with open_h5_settled(files["eps0mat"], "r") as f:
                h_bgw = [complex(f[be.MATRIX][pathway.iq_body, 0, fr.ifreq, 0, 0, 0],
                                 f[be.MATRIX][pathway.iq_body, 0, fr.ifreq, 0, 0, 1]) for fr in freqs]
                sub_h = None
                if pathway.sub_iqs is not None:
                    sub_h = np.empty((len(pathway.sub_iqs), len(freqs)), dtype=np.complex128)
                    for s_i, iq_s in enumerate(pathway.sub_iqs):
                        for f_i, fr in enumerate(freqs):
                            sub_h[s_i, f_i] = complex(
                                f[be.MATRIX][int(iq_s), 0, fr.ifreq, 0, 0, 0],
                                f[be.MATRIX][int(iq_s), 0, fr.ifreq, 0, 0, 1],
                            )
            gs_raw = {}
            for name in sorted({r.name for r in plan}):
                iqs = sorted({r.iq_file for r in plan if r.name == name})
                for iq, (qg, _) in zip(iqs, be.read_q_gspaces(files[name], iqs)):
                    gs_raw[(name, iq)] = (qg.order[:qg.nmtx].copy(), int(qg.nmtx))
            bgw_fps = "[" + ", ".join(bgw_file_fingerprint(files[k], heads[k]) for k in sorted(heads)) + "]"
            return h_bgw, sub_h, gs_raw, bgw_fps

        heads_bgw, sub_heads_bgw, gs_raw, bgw_fps = rank0_read_payload(
            files["eps0mat"], stage="epsmat.project.meta", read=_read_proj_meta, mesh=mesh
        )
        head_state = compute_projected_head_state(
            src, heads["eps0mat"], pathway, freqs, heads_bgw, sub_heads_bgw=sub_heads_bgw,
        )
        log.info(
            f"  head values vhead={complex(head_state['vhead']).real:.4f}, "
            f"whead[0]={complex(head_state['whead'][0]).real:.4f} Ry·bohr³ "
            f"({head_state['head_source']})"
            + (f", alpha_2D={head_state['alpha_2d_bohr']:.4f} bohr"
               if "alpha_2d_bohr" in head_state else "")
            + (f", kappa_TF^2={head_state['static_kappa2']:.4g} bohr^-2"
               if "static_kappa2" in head_state else "")
        )
        w0_lr_plan = _prepare_w0_lr_plan(src, pathway)
        P_lr = (
            np.zeros((src.q_stored.shape[0], w0_lr_plan["n_L"], w0_lr_plan["n_L"]),
                     dtype=np.complex128)
            if w0_lr_plan is not None else None
        )
        gspaces = {
            k: (be.QGspace(ekin=None, order=ord_, nmtx=nm), None)
            for k, (ord_, nm) in gs_raw.items()
        }
        figs = []
        wings_result = None
        rep = NamedSharding(mesh, P())
        with SlabIO(tmp_target, mode="a", mesh=mesh) as io, _bgw_readers(files, heads, mesh) as readers:
            # Register (W0) or create (Wp, or W0 of a bundle without screening):
            # the parallel tier writes only datasets its handle created.
            for fr in freqs:
                io.create_dataset(fr.dataset, shape=(src.q_stored.shape[0], src.n_mu, src.n_mu),
                                  dtype=np.complex128)
            if w0_lr_plan is not None:
                io.create_dataset(
                    f"{LR_CHANNELS_GROUP}/Ft",
                    shape=(src.q_stored.shape[0], w0_lr_plan["n_L"], src.n_mu),
                    dtype=np.complex128,
                )
            for row in plan:
                iq, is_g = row.iq_store, row.name == "eps0mat"
                is_metal_q0 = bool(is_g and pathway.kind == "metal_3d_q0_zero")
                drop_head = bool(is_g and pathway.drop_head)
                project_wings = bool(is_g and pathway.kind in ("bulk_3d", "slab_2d", "slab_2d_nns"))
                h = heads[row.name]
                qg, _ = gspaces[(row.name, row.iq_file)]
                n = qg.nmtx
                g_file = h["components"][qg.order[:n]]
                if is_g and np.any(g_file[0] != 0):
                    _refuse("epsmat_q0_head_first", f"first eps0mat G {g_file[0].tolist()}",
                            "G = [0, 0, 0] first at Gamma", "the head and wings sit at row/col 0",
                            "check eps0mat.h5 gind_eps2rho ordering")
                q_file = np.asarray(h["qpts"][row.iq_file], dtype=np.float64)
                g_s, phase, anti = import_gvectors(src, row, q_file, g_file)
                sphere = src.zeta.gvecs(q=[iq])[0]
                ngk = int(src.zeta.ngk_valid(q=[iq])[0])
                with timing.section("q_basis_and_whiten"):
                    Z, V, W_lx, basis = q_basis(src, iq, mesh, with_w=src.w0_ready)
                    slots = zeta_slots(sphere, ngk, g_s, fill=Z.shape[2])
                    outside = int(np.count_nonzero(slots >= ngk))
                    if outside:
                        _refuse("epsmat_project_sphere",
                                f"{outside} of {n} BerkeleyGW G at stored q {iq} outside the ζ sphere",
                                "BerkeleyGW's ecuts within the producer's bare-Coulomb sphere",
                                "ζ̃ is zero there, so that part of ε⁻¹ would be dropped silently",
                                "rerun epsilon with a smaller epsilon_cutoff, or GW with a larger "
                                "bare_coulomb_cutoff")
                    if is_metal_q0:
                        v0_metal = float(head_state["metal_v0_ry"])
                        v_eps = np.array(lorrax_v(src, q_file, g_file), dtype=np.float64)
                        v_eps[0] = v0_metal
                        scale_left = None
                        slot0_dev = device_put_process_local(np.int32(slots[0]), rep)
                        z0_dev = _extract_z0_program(mesh, src.mu_pad, src.n_mu)(Z, slot0_dev)
                        V_eff = _add_outer(mesh)(
                            V, jnp.conj(z0_dev), z0_dev,
                            device_put_process_local(np.complex128(v0_metal), rep),
                        )
                        del z0_dev
                        B_eff, _ = coulomb_whitener(V_eff, rcond=cfg.rcond, plan=src.eigh)
                    elif is_g:
                        # Map BGW's finite-q0 (epsinv - I) = v(q0) chi cleanly to exact
                        # Gamma bare Coulomb v_Gamma chi v_Gamma so V(Gamma) nullspace modes
                        # (G=0 and 2D slab G_par=0, G_z^even where v_Gamma == 0) cannot leak
                        # into B_eff = V(Gamma)^{-1/2} and break -1 <= K <= 0 passivity.
                        v_q0_body = _file_q_v(src, q_file, g_file, True)
                        v_gamma = np.array(lorrax_v(src, src.q_stored[iq], g_s), dtype=np.float64)
                        pos_g = (v_gamma > 0.0) & (v_q0_body > 0.0)
                        if drop_head:
                            pos_g[0] = False
                        v_eps = np.where(pos_g, v_gamma, 0.0)
                        scale_left = np.zeros_like(v_gamma)
                        scale_left[pos_g] = v_gamma[pos_g] / v_q0_body[pos_g]
                        V_eff = V
                        B_eff, _ = coulomb_whitener(V, rcond=cfg.rcond, plan=src.eigh)
                    else:
                        v_eps = lorrax_v(src, src.q_stored[iq], g_s)
                        scale_left = None
                        V_eff = V
                        B_eff, _ = coulomb_whitener(V, rcond=cfg.rcond, plan=src.eigh)
                n_pad = _pad_to(n, p * p)
                Zf = import_zeta_face(Z, slots, phase, anti, mesh=mesh, n=n, n_pad=n_pad)
                row_figs = {"q": np.round(src.q_stored[iq], 6).tolist(), "iq_store": int(iq),
                            "file": row.name, "iq_file": int(row.iq_file),
                            "q_file": np.round(q_file, 6).tolist(), "g0": np.asarray(row.g0).tolist(),
                            "sym_row": int(row.sym_row), "antiunitary": anti, "nmtx": n,
                            "err_v": basis["err_v"]}
                v0_q0 = (
                    float(bare_v_bgw_units(src, q_file, np.zeros((1, 3), int))[0])
                    / float(src.geometry.cell_volume)
                    if project_wings else 0.0
                )
                v_eps_pad_dev = None
                scale_left_pad_dev = None
                if project_wings:
                    vv_p = np.zeros(n_pad, dtype=np.float64)
                    vv_p[: len(v_eps)] = v_eps
                    v_eps_pad_dev = device_put_process_local(vv_p, rep)
                    if scale_left is not None:
                        sl_p = np.zeros(n_pad, dtype=np.float64)
                        sl_p[: len(scale_left)] = scale_left
                        scale_left_pad_dev = device_put_process_local(sl_p, rep)
                freq_index = {fr.ifreq: i for i, fr in enumerate(freqs)}
                for fr, blk in _frequency_blocks(readers[row.name], row.iq_file, freqs, n_pad,
                                                 f_tile, mesh):
                    w0b_dev = wa0_dev = None
                    if project_wings:
                        w0b_dev, wa0_dev = _extract_q0_wings_program(mesh, n_pad)(
                            blk, device_put_process_local(np.int32(n), rep),
                        )
                    with timing.section("project_block"):
                        Wc = project_block(
                            blk, Zf, v_eps, mesh=mesh, n_valid=n, drop_head=drop_head,
                            scale_left=scale_left,
                        )
                        del blk
                        if anti:
                            Wc = jnp.conj(Wc)
                    p_sym_static = None
                    wing_diag = None
                    if project_wings:
                        hb = complex(heads_bgw[freq_index[fr.ifreq]])
                        if abs(hb) > 1.0e-12 and v0_q0 > 0.0:
                            w0b_eff = w0b_dev * scale_left_pad_dev if scale_left_pad_dev is not None else w0b_dev
                            pr_raw, pl_raw = _project_q0_wings_program(mesh)(
                                Zf, w0b_eff, wa0_dev * v_eps_pad_dev,
                            )
                            pr_h, pl_h = jax.device_get((pr_raw, pl_raw))
                            del pr_raw, pl_raw
                            p_R_h = np.asarray(pr_h, dtype=np.complex128) / hb
                            p_L_h = np.asarray(pl_h, dtype=np.complex128) / (v0_q0 * hb)
                            if src.mu_pad > src.n_mu:
                                p_R_h[src.n_mu:] = 0.0
                                p_L_h[src.n_mu:] = 0.0
                            wnorm = float(max(np.linalg.norm(p_R_h), np.linalg.norm(p_L_h)))
                            if wnorm > 0.0:
                                p_sym_h = 0.5 * (p_R_h + np.conj(p_L_h))
                                asym = float(np.linalg.norm(p_R_h - np.conj(p_L_h)) / max(wnorm, 1e-300))
                                p_sym_d = device_put_process_local(p_sym_h, rep)
                                coeff_d = device_put_process_local(
                                    np.complex128(-v0_q0 * float(hb.real)), rep,
                                )
                                Wc = _add_outer(mesh)(Wc, p_sym_d, jnp.conj(p_sym_d), coeff_d)
                                del p_sym_d, coeff_d
                                wing_diag = {"wing_norm": wnorm, "wing_herm_asym": asym}
                                if fr.role == "static":
                                    p_sym_static = p_sym_h
                            elif fr.role == "static":
                                p_sym_static = np.zeros(src.mu_pad, dtype=np.complex128)
                                wing_diag = {"wing_norm": 0.0, "wing_herm_asym": 0.0}
                        del w0b_dev, wa0_dev
                    with timing.section("passivity_gate"):
                        herm_dev = (2.0 * jnp.linalg.norm(Wc - hermitian(Wc))
                                    / jnp.maximum(jnp.linalg.norm(Wc), 1e-300))
                        if is_g:
                            # At exact q = 0 in the real-space ISDF basis (V(0) real symmetric),
                            # static/imaginary-axis W_c(q=0) = W_c(q=0)^T is real symmetric.
                            # BGW eps0mat.h5 is evaluated at finite +q0, which in non-centrosymmetric
                            # crystals (e.g. 2D MoS2 D_3h) introduces an odd-in-q0 imaginary part
                            # (W_c(-q0) = W_c(+q0)^*). Averaging ±q0 preserves -1 <= K <= 0 passivity
                            # and guarantees H_BSE = H_BSE^H (no Davidson residual floor).
                            v_im_rel = float(jax.device_get(
                                jnp.linalg.norm(jnp.imag(V_eff))
                                / jnp.maximum(jnp.linalg.norm(V_eff), 1e-300)
                            ))
                            if v_im_rel < 1.0e-6:
                                Wc = jnp.real(hermitian(Wc)).astype(Wc.dtype)
                        K_face = whitened_correlation(Wc, B_eff, mesh=mesh)
                        ev_dev, U_K_dev = src.eigh(hermitian(K_face)[0])
                        rel_dev = None
                        if fr.role == "static" and W_lx is not None and not is_metal_q0:
                            Wc_lx = W_lx - V
                            rel_dev = jnp.linalg.norm(Wc - Wc_lx) / jnp.linalg.norm(Wc_lx)
                        herm_h, ev_h, rel_h = jax.device_get((herm_dev, ev_dev, rel_dev))
                        herm = float(herm_h)
                        ev = np.asarray(ev_h, dtype=np.float64)
                        rel = None if rel_h is None else float(rel_h)
                        lower_tol = max(PASSIVITY_TOL, 1.0e-3)
                        if (not np.all(np.isfinite(ev))
                                or ev[-1] > PASSIVITY_TOL * max(abs(ev[0]), 1e-300)
                                or ev[0] < -1.0 - lower_tol):
                            _refuse("epsmat_project_passivity",
                                    f"K = Bᴴ W_c B in [{ev[0]:.4e}, {ev[-1]:.4e}] at stored q {iq}, "
                                    f"{fr.role} ω = {fr.omega_ry:.4f} Ry",
                                    f"−1 − {lower_tol:.0e} ≼ K ≼ {PASSIVITY_TOL:.0e} |K_min| (−1 ≼ K ≼ 0)",
                                    "a passive ε⁻¹ projects to −1 ≼ K ≼ 0 (W = V + W_c ≽ 0); "
                                    "eigenvalues outside this range indicate a sign, orientation, "
                                    "bare-Coulomb mismatch, or basis defect",
                                    "report the files and the bundle; do not consume the output")
                    if project_wings and fr.role == "static" and p_sym_static is not None:
                        if float(np.linalg.norm(p_sym_static)) > 0.0:
                            wr_h, wl_h, fold_val = _apply_w_body_pinv(
                                B_eff, U_K_dev, ev, p_sym_static, mesh=mesh, n_mu=src.n_mu,
                            )
                        else:
                            wr_h = np.zeros(src.n_mu, dtype=np.complex128)
                            wl_h = np.zeros(src.n_mu, dtype=np.complex128)
                            fold_val = 0.0
                        q0c = q_file @ np.asarray(src.geometry.bvec, dtype=np.float64)
                        q0_norm = float(np.linalg.norm(q0c))
                        q0_hat = q0c / q0_norm
                        L_arr = -(q0_hat[:, None] / q0_norm) * wl_h[None, :]
                        R_arr = -(wr_h[:, None] / q0_norm) * q0_hat[None, :]
                        fold_over_omega = float(fold_val) / float(src.geometry.cell_volume)
                        S_direct = (
                            np.asarray(head_state["S_cart_head"], dtype=np.complex128)
                            - (fold_over_omega / (q0_norm ** 2)) * np.outer(q0_hat, q0_hat)
                        )
                        wings_result = {
                            "L": np.ascontiguousarray(L_arr, dtype=np.complex128),
                            "R": np.ascontiguousarray(R_arr, dtype=np.complex128),
                            "S_direct": np.ascontiguousarray(S_direct, dtype=np.complex128),
                            "fold": float(fold_val),
                            "q0": np.asarray(q_file, dtype=np.float64),
                        }
                        if wing_diag is not None:
                            wing_diag["fold"] = float(fold_val)
                    del U_K_dev
                    if fr.role == "static" and w0_lr_plan is not None:
                        Ft_q, P_q_h = _dress_lr_channel_q(
                            Z, w0_lr_plan["slots"][iq], B_eff, K_face, V_eff,
                            w0_lr_plan["ch"].v[iq], mesh=mesh,
                            cell_volume=float(src.geometry.cell_volume), n_mu=src.n_mu,
                        )
                        P_lr[iq] = P_q_h
                        io.write_slab(f"{LR_CHANNELS_GROUP}/Ft", Ft_q, offset=(iq, 0, 0))
                        del Ft_q
                    del K_face
                    with timing.section("write_slab"):
                        io.write_slab(fr.dataset, V_eff + Wc, offset=(iq, 0, 0))
                    row_figs[fr.role] = {"omega_ry": fr.omega_ry, "herm": herm,
                                         "k_min": float(ev[0]), "k_max": float(ev[-1]),
                                         "rel_Wc_bgw_vs_lorrax": rel,
                                         **({"q0_wings": wing_diag} if wing_diag is not None else {})}
                    log.info(f"    stored q {iq} <- {row.name}[{row.iq_file}]"
                             + (f" by row {row.sym_row}{' (TR)' if anti else ''}" if row.sym_row else "")
                             + f" nmtx {n} {fr.role}: K∈[{ev[0]:.4f}, {ev[-1]:.1e}], "
                             f"|Wc − h.c.|/|Wc| = {herm:.1e}"
                             + ("" if rel is None else f", |Wc_BGW − Wc_LX|/|Wc_LX| = {rel:.4e}"))
                    del Wc
                figs.append(row_figs)
                if V_eff is not V:
                    del V_eff
                del Z, V, W_lx, B_eff, Zf, v_eps_pad_dev
            # BerkeleyGW's epsilon is the RPA series (file_io.restart_bundle.W_SERIES_LABELS).
            stamp = {"W0_source": W_SOURCE_BGW, "screening_diagrams": "w_rpa",
                     "bgw_reference": os.path.abspath(cfg.bgw_reference),
                     "bgw_files": bgw_fps,
                     "bgw_ecuts_ry": float(heads["eps0mat"]["params/ecuts"]),
                     "bgw_q0": np.asarray(heads["eps0mat"]["qpts"][pathway.iq_body], dtype=np.float64),
                     "bgw_freq_dep": dep0,
                     "q0_head_pathway": pathway.kind,
                     "q0_head_note": head_state["anisotropy_note"]}
            for fr in freqs:
                io.stamp_dataset_attrs(fr.dataset, {**stamp, "omega_ry_re": fr.omega_ry.real,
                                                    "omega_ry_im": fr.omega_ry.imag,
                                                    "screening_role": fr.role,
                                                    **({"W0_ready": True} if fr.role == "static" else {})})

        w0_lr_ok = False
        w0_lr_worst = float("nan")
        if w0_lr_plan is not None and P_lr is not None:
            lam_lr = np.linalg.eigvalsh(P_lr)
            off_lr = np.linalg.norm(src.q_stored, axis=1) > 1.0e-12
            ratio_lr = lam_lr[:, -1] / np.maximum(np.abs(lam_lr[:, 0]), 1.0e-300)
            w0_lr_worst = float(np.max(ratio_lr[off_lr])) if off_lr.any() else 0.0
            if np.all(np.isfinite(P_lr)) and w0_lr_worst <= 1.0e-3:
                w0_lr_ok = True
                log.info(
                    f"  W0_lr       {w0_lr_plan['n_L']} channel(s) on {src.q_stored.shape[0]} q "
                    f"(sys_dim={w0_lr_plan['sys_dim']}, |G_z|<={w0_lr_plan['n_z']}, "
                    f"head={w0_lr_plan['head_kernel']}); P definiteness max λ_max/|λ_min|={w0_lr_worst:.3e}"
                )
            else:
                log.warning(
                    f"  W0_lr withheld: P definiteness max λ_max/|λ_min|={w0_lr_worst:.3e} > 1e-3 "
                    "(or non-finite); fine-grid srlr BSE will refuse on this bundle"
                )

        omega_grid_head = np.asarray(
            [abs(fr.omega_ry) if fr.role == "probe" else 0.0 for fr in freqs],
            dtype=np.float64,
        )

        def _commit_projection():
            with open_h5_settled(tmp_target, "a") as f:
                set_commit_state(f, False)
                for fr in freqs:
                    _copy_qirr_stamp(f, "V_qmunu", fr.dataset)
                if "bgw_epsinv_head" in f:
                    del f["bgw_epsinv_head"]
                d = f.create_dataset("bgw_epsinv_head", data=np.asarray(heads_bgw, np.complex128))
                d.attrs["omega_ry_re"] = np.asarray([fr.omega_ry.real for fr in freqs])
                d.attrs["omega_ry_im"] = np.asarray([fr.omega_ry.imag for fr in freqs])
                d.attrs["roles"] = ",".join(fr.role for fr in freqs)
                d.attrs["bgw_q0"] = np.asarray(
                    heads["eps0mat"]["qpts"][pathway.iq_body], dtype=np.float64,
                )
                d.attrs["pathway"] = pathway.kind
                d.attrs["metal_head_embedded"] = bool(pathway.kind == "metal_3d_q0_zero")

                # vhead & whead (populated for BSE / COHSEX even on hf / x_only producers)
                if "vhead" in f:
                    del f["vhead"]
                vh_ds = f.create_dataset("vhead", data=np.complex128(head_state["vhead"]))
                vh_ds.attrs["head_source"] = str(head_state["head_source"])

                if "whead" in f:
                    del f["whead"]
                wh_ds = f.create_dataset(
                    "whead", data=np.asarray(head_state["whead"], dtype=np.complex128).reshape(-1),
                )
                wh_ds.attrs["omega_grid"] = omega_grid_head
                wh_ds.attrs["head_correction"] = "full"
                wh_ds.attrs["response_kind"] = "full_local_fields"
                wh_ds.attrs["head_source"] = str(head_state["head_source"])
                wh_ds.attrs["screening_diagrams"] = "w_rpa"
                wh_ds.attrs["W0_source"] = W_SOURCE_BGW
                wh_ds.attrs["anisotropy_note"] = str(head_state["anisotropy_note"])
                if "alpha_2d_bohr" in head_state:
                    wh_ds.attrs["alpha_2d_bohr"] = np.float64(head_state["alpha_2d_bohr"])
                if "nns_weights_sum" in head_state:
                    wh_ds.attrs["nsub"] = np.int32(len(pathway.sub_iqs))
                    wh_ds.attrs["nns_subweights_sum"] = np.float64(head_state["nns_weights_sum"])
                if "metal_w00_ry_bohr3" in head_state:
                    wh_ds.attrs["metal_head_embedded"] = True
                    wh_ds.attrs["metal_w00_ry_bohr3"] = np.float64(head_state["metal_w00_ry_bohr3"])
                if "static_kappa2" in head_state:
                    wh_ds.attrs["static_kappa2_bohr_m2"] = np.float64(head_state["static_kappa2"])

                # S_cart_head (bulk_3d, slab_2d, slab_2d_nns)
                if "S_cart_head" in f:
                    del f["S_cart_head"]
                if head_state["S_cart_head"] is not None:
                    sd = f.create_dataset(
                        "S_cart_head",
                        data=np.asarray(head_state["S_cart_head"], dtype=np.complex128),
                    )
                    sd.attrs["convention"] = "cartesian_q2_coefficient"
                    sd.attrs["omega_ry"] = 0.0
                    sd.attrs["head_source"] = str(head_state["head_source"])
                    sd.attrs["anisotropy_note"] = str(head_state["anisotropy_note"])

                # Projected q -> 0 wings (head_wing_L, head_wing_R, S_cart_head_direct)
                for wname in ("S_cart_head_direct", "head_wing_L", "head_wing_R"):
                    if wname in f:
                        del f[wname]
                if wings_result is not None:
                    for wname, wdata in (
                        ("S_cart_head_direct", wings_result["S_direct"]),
                        ("head_wing_L", wings_result["L"]),
                        ("head_wing_R", wings_result["R"]),
                    ):
                        wds = f.create_dataset(wname, data=wdata)
                        wds.attrs["omega_ry"] = 0.0
                        wds.attrs["bgw_q0"] = wings_result["q0"]
                        wds.attrs["anisotropy_note"] = str(head_state["anisotropy_note"])
                    f["S_cart_head_direct"].attrs["convention"] = "cartesian_q2_coefficient_direct"
                    f["head_wing_L"].attrs["convention"] = (
                        "chi0(0,G) = -sum_mu (q.L)_mu conj(zeta_mu(G)); q Cartesian 1/bohr; "
                        "V = Z^H diag(v/Omega) Z in Ry; S_cart_head = S_direct + L W(Gamma) R / Omega"
                    )
                    f["head_wing_R"].attrs["convention"] = (
                        "chi0(G,0) = -sum_mu zeta_mu(G) (R q)_mu"
                    )

                # W0_lr group metadata & small arrays (Ft was written via SlabIO)
                if w0_lr_ok and LR_CHANNELS_GROUP in f:
                    grp = f[LR_CHANNELS_GROUP]
                    for key, val in (
                        ("P", np.asarray(P_lr, dtype=np.complex128)),
                        ("gvec", np.asarray(w0_lr_plan["ch"].gvec, dtype=np.int32)),
                        ("v", np.asarray(w0_lr_plan["ch"].v, dtype=np.float64)),
                        ("q_frac", np.asarray(src.q_stored, dtype=np.float64)),
                    ):
                        if key in grp:
                            del grp[key]
                        grp.create_dataset(key, data=val)
                    grp.attrs["n_z"] = int(w0_lr_plan["n_z"])
                    grp.attrs["sys_dim"] = int(w0_lr_plan["sys_dim"])
                    grp.attrs["head_kernel"] = str(w0_lr_plan["head_kernel"])
                    grp.attrs["bvec"] = np.asarray(src.geometry.bvec, dtype=np.float64)
                    grp.attrs["cell_volume"] = float(src.geometry.cell_volume)
                    grp.attrs["screening_diagrams"] = "w_rpa"
                    grp.attrs["W0_source"] = W_SOURCE_BGW
                    grp.attrs["convention"] = (
                        "F_a(mu) = zeta_q(mu, G_a)/sqrt(Omega); W0 = J + Ft^H "
                        "[diag(1/v) - P]^-1 Ft (gw.lr_channels)"
                    )
                elif LR_CHANNELS_GROUP in f:
                    del f[LR_CHANNELS_GROUP]

                # Ensure an MPA producer stamp does not trigger GATE bse_mpa_w0 after
                # W0_qmunu has been replaced with BerkeleyGW's exact static W(0).
                if str(f.attrs.get("gw_compute_mode", "")).strip().lower() == "mpa":
                    f.attrs["gw_compute_mode"] = W_SOURCE_BGW
                f.attrs["gw_screening_diagrams"] = "w_rpa"
                set_commit_state(f, True)
            os.replace(tmp_target, target)

        rank0_transaction(target, stage="epsmat.project.commit", write=_commit_projection)
    except BaseException:
        if rank0:
            try:
                if os.path.lexists(tmp_target):
                    os.unlink(tmp_target)
            except OSError as cleanup_exc:
                log.debug(f"epsmat projection staging cleanup ignored for {tmp_target}: {cleanup_exc}")
        raise
    log.info("  BerkeleyGW ε⁻¹_00(q0): " + ", ".join(
        f"{fr.role} {hb:.6f}" for fr, hb in zip(freqs, heads_bgw)))
    return {
        "path": target,
        "frequencies": [{"role": fr.role, "dataset": fr.dataset,
                         "omega_ry": fr.omega_ry} for fr in freqs],
        "bgw_epsinv_head": heads_bgw,
        "head_pathway": pathway.kind,
        "vhead": complex(head_state["vhead"]),
        "whead": [complex(x) for x in head_state["whead"]],
        "S_cart_head": (
            None if head_state["S_cart_head"] is None
            else np.asarray(head_state["S_cart_head"]).real.tolist()
        ),
        "wings_projected": bool(wings_result is not None),
        "w0_lr_written": bool(w0_lr_ok),
        "q": figs,
    }
