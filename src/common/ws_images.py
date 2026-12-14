"""Per-pair Wigner–Seitz images of a coarse k-grid supercell.

A coarse uniform k grid ``kgrid`` fixes a lattice tensor ``X(R)_ij`` only on
the classes ``R + L·T`` of its supercell ``L = diag(kgrid)``.  For a tensor
indexed by POSITIONS — element ``(i, j)`` couples site ``i`` at ``r_i + R``
with site ``j`` at ``r_j``, as in the full-Bloch gauge of the ISDF centroid
tiles, ``W_ij(q) = Σ_R e^{−2πiq·R} W(r_i + R, r_j)`` — the covariant off-grid
interpolant keeps, for every pair and class, the images of minimal
``|R + L T + r_i − r_j|`` with weight ``1/N_deg`` (Wannier90's
``use_ws_distance``).  A lattice-coordinate box, or one image set shared by
every pair, is not covariant under an operation that folds the sites into the
home cell non-uniformly.

The one implementation for every position-indexed consumer:

* :func:`pair_ws_images` — host table of the candidate images of every R
  class, complete by a rigorous radius bound;
* :func:`pair_ws_weights` — the per-pair weights of one class (traceable);
* :func:`pair_ws_embed` — elementwise application: the coarse ``X(R)``
  placed on a finer R lattice, whose FFT is the interpolant on that grid;
* :func:`pair_ws_fourier` — the same interpolant at an explicit k list;
* :func:`pair_ws_code_table` / :func:`pair_ws_code` /
  :func:`pair_ws_code_fourier` — the same interpolant from a compact tie code
  (one per class and distinct pair displacement) and a per-k phase table, for
  repeated k batches against one class-major tensor (no weight stack).

Conventions.  Positions are lattice (crystal) coordinates in the tensor's
own gauge (the ISDF centroids sit at FFT index / N, in ``[0, 1)``); the
lattice is ``(3, 3)`` rows ``a_i`` in bohr (:func:`lattice_bohr`); the R
classes are in the C order of the ``ifftn`` index (``R_i = n`` for
``n < ⌈N_i/2⌉``, else ``n − N_i``).  A singleton k axis (a slab's vacuum
axis) carries ``T_i = 0``: its periodic images are not physical neighbours.
"""
from __future__ import annotations

import itertools

import jax
import jax.numpy as jnp
import numpy as np

__all__ = ["WS_TIE_TOL_BOHR2", "lattice_bohr", "pair_ws_code", "pair_ws_local_codes",
           "pair_ws_code_fourier", "pair_ws_code_fourier_grid",
           "pair_ws_grid_plan", "pair_ws_grid_plan_uses_fft",
           "pair_ws_fold_box", "pair_ws_box_fft_grid",
           "pair_ws_code_table", "pair_ws_embed",
           "pair_ws_fourier", "pair_ws_images", "pair_ws_weights"]

#: Absolute tie tolerance on squared distances (bohr²), the one tolerance of
#: every image selection.  Symmetry-related images agree to rounding
#: (~1e-12 bohr² at |R| ~ 100 bohr); distinct lattice distances of a real
#: cell differ by far more.
WS_TIE_TOL_BOHR2 = 1.0e-6

#: Pair displacements (lattice coordinates) that agree to ``2**-DISP_BITS``
#: are one displacement in :func:`pair_ws_code_table`.  Grid positions (the
#: ISDF centroids, FFT index / N) repeat a displacement exactly up to
#: rounding, and distinct ones differ by at least ``1/N``.
DISP_BITS = 19


def lattice_bohr(wfn) -> np.ndarray:
    """Real-space lattice ``(3, 3)`` in bohr, ROWS ``a_i`` (``wfn.avec·alat``)."""
    return np.asarray(wfn.avec, dtype=np.float64) * float(wfn.alat)


def _class_vectors(grid: np.ndarray) -> np.ndarray:
    """R class representatives ``(n_c, 3)`` in ``ifftn`` index C order."""
    axes = [np.where(np.arange(n) >= (n + 1) // 2, np.arange(n) - n,
                     np.arange(n)) for n in grid]
    return np.stack(np.meshgrid(*axes, indexing='ij'),
                    axis=-1).reshape(-1, 3).astype(np.float64)


def _translations(t_max: np.ndarray) -> np.ndarray:
    """All integer ``T`` with ``|T_i| <= t_max_i``, ``(n_T, 3)`` float."""
    return np.stack(np.meshgrid(*[np.arange(-t, t + 1) for t in t_max],
                                indexing='ij'), axis=-1).reshape(-1, 3) \
        .astype(np.float64)


def _t_bound(base, rho, grid, b_norm, periodic):
    """``|T_i| <= ⌊(|b_i| ρ + |R_i|)/N_i⌋`` per class and axis (0 if singleton)."""
    t = np.floor((rho[:, None] * b_norm[None, :] + np.abs(base))
                 / grid[None, :] + 1e-12).astype(np.int64)
    return np.where(periodic[None, :], t, 0)


def pair_ws_images(kgrid, lattice_bohr, pos_frac, sys_dim: int, *,
                   n_carrier: int | None = None) -> dict:
    """Candidate Wigner–Seitz images of every R class for a set of positions.

    For class ``c`` (representative ``R_c``) the images are ``v = R_c + L T``.
    A pair displacement ``d = r_i − r_j`` takes the minimal ``|v + d|``.  With
    ``v₀`` the shortest image of the class (``d = 0``) and ``ρ = |v₀| +
    2 max|d|``, every minimiser satisfies ``|v| ≤ ρ``, so its lattice
    coordinate obeys ``|v_i| ≤ |b_i| ρ`` (``b_i`` the dual vectors,
    ``a_i·b_j = δ_ij``) and ``|T_i| ≤ ⌊(|b_i| ρ + |R_i|)/N_i⌋``.  Inside
    that box an image is kept only if it can beat ``v₀`` for some ``d`` in
    the displacement box (``|v|² − |v₀|² ≤ 2 max_d d·G(v₀ − v)`` plus the
    tie tolerance), a necessary condition, so the table is complete.

    Parameters
    ----------
    kgrid : (3,) int
        Coarse k grid; axes beyond ``sys_dim`` must be singletons.
    lattice_bohr : (3, 3) rows ``a_i`` in bohr.
    pos_frac : (n, 3) site positions in lattice coordinates, in the gauge of
        the tensor (ISDF centroids: FFT index / N, in ``[0, 1)``).
    sys_dim : 2 or 3, the periodic dimension of the deck.
    n_carrier : optional carrier length ``>= n``; pad rows (zero tensor
        rows) take the first site's position, inside the displacement box.

    Returns
    -------
    dict of host arrays: ``img`` (n_c, n_t, 3) int64 image vectors (lattice
    coords), ``valid`` (n_c, n_t), ``a`` (n_c, n_t) ``|v|²`` and ``b``
    (n_c, n_t, 3) ``G v`` in bohr², ``pos`` (n_carrier, 3), ``n_logical``,
    ``tol`` (:data:`WS_TIE_TOL_BOHR2`), ``kgrid``.
    """
    grid = np.asarray([int(v) for v in kgrid], dtype=np.int64)
    lat = np.asarray(lattice_bohr, dtype=np.float64)
    r = np.asarray(pos_frac, dtype=np.float64)
    if grid.shape != (3,) or np.any(grid <= 0) or lat.shape != (3, 3):
        raise ValueError(f"pair_ws_images: invalid k grid {tuple(grid)} or "
                         f"lattice shape {lat.shape}")
    if int(sys_dim) not in (2, 3) or np.any(grid[int(sys_dim):] != 1):
        raise ValueError(f"pair_ws_images: sys_dim {sys_dim} needs singleton "
                         f"k axes beyond it; got k grid {tuple(grid)}")
    if r.ndim != 2 or r.shape[1] != 3 or r.shape[0] == 0 \
            or not np.all(np.isfinite(r)):
        raise ValueError(f"pair_ws_images: positions must be finite (n, 3) "
                         f"lattice coordinates; got shape {r.shape}")
    n = int(r.shape[0])
    n_car = n if n_carrier is None else int(n_carrier)
    if n_car < n:
        raise ValueError(f"pair_ws_images: carrier {n_car} < {n} positions")
    G = lat @ lat.T
    periodic = grid > 1
    span = r.max(axis=0) - r.min(axis=0)
    corners = np.asarray(list(itertools.product((-1.0, 1.0), repeat=3)))
    d_max = float(np.linalg.norm((corners * span) @ lat, axis=1).max())
    b_norm = np.linalg.norm(np.linalg.inv(lat).T, axis=1)
    base = _class_vectors(grid)
    norm = lambda v: np.sqrt(np.maximum(np.einsum('...i,ij,...j->...', v, G, v), 0.0))

    # Shortest image v0 of each class (d = 0): |v0| <= |R_c|.
    t0 = _t_bound(base, norm(base), grid, b_norm, periodic).max(axis=0)
    T = _translations(t0)
    img = base[:, None, :] + (T * grid)[None, :, :]
    a = np.einsum('kti,ij,ktj->kt', img, G, img)
    v0 = img[np.arange(img.shape[0]), np.argmin(a, axis=1)]

    # Every image that can be minimal for some displacement in the box.
    rho = norm(v0) + 2.0 * d_max + np.sqrt(WS_TIE_TOL_BOHR2)
    t_c = _t_bound(base, rho, grid, b_norm, periodic)
    T = _translations(t_c.max(axis=0))
    img = base[:, None, :] + (T * grid)[None, :, :]
    a = np.einsum('kti,ij,ktj->kt', img, G, img)
    inside = np.all(np.abs(T)[None, :, :] <= t_c[:, None, :], axis=-1)
    gvec = np.einsum('ij,ktj->kti', G, v0[:, None, :] - img)
    gain = 2.0 * (np.abs(gvec) * span[None, None, :]).sum(axis=-1)
    a0 = np.einsum('ki,ij,kj->k', v0, G, v0)
    keep = inside & (a - a0[:, None] <= gain + WS_TIE_TOL_BOHR2)

    n_t = int(keep.sum(axis=1).max())
    out = np.zeros((base.shape[0], n_t, 3), dtype=np.int64)
    valid = np.zeros((base.shape[0], n_t), dtype=bool)
    for c in range(base.shape[0]):
        sel = np.rint(img[c, keep[c]]).astype(np.int64)
        out[c, :sel.shape[0]] = sel
        valid[c, :sel.shape[0]] = True
    v = out.astype(np.float64)
    pos = np.concatenate([r, np.repeat(r[:1], n_car - n, axis=0)])
    return dict(img=out, valid=valid,
                a=np.where(valid, np.einsum('kti,ij,ktj->kt', v, G, v), 0.0),
                b=np.einsum('kti,ij->ktj', v, G), pos=pos, n_logical=n,
                tol=WS_TIE_TOL_BOHR2, kgrid=tuple(int(x) for x in grid))


def pair_ws_weights(pos, a_c, b_c, valid_c, tol, *, pos_b=None, pin=None,
                    dtype=jnp.float64):
    """Weights ``(n, m, n_t)`` of ONE class's images for every pair.

    ``|v_t + d|² = a_t + 2 d·b_t + |d|²`` with ``d = r_i − r_j`` (``r_i``
    from ``pos``, ``r_j`` from ``pos_b``, default ``pos``); the ``|d|²`` term
    is common to every ``t``, so ``a_t + 2(s_i − s_j)``, ``s = pos·b_t``,
    ranks the images and its differences are squared distances.  The minimal
    ones within ``tol`` share ``1/N_deg``; the transposed pair sees the
    negated numbers.  ``pin`` optionally constrains the ``(n, m, n_t)``
    layout inside a jit.
    """
    s = jnp.asarray(pos) @ jnp.asarray(b_c).T                  # (n, n_t)
    s_b = s if pos_b is None else jnp.asarray(pos_b) @ jnp.asarray(b_c).T
    d2 = jnp.asarray(a_c)[None, None, :] + 2.0 * (s[:, None, :] - s_b[None, :, :])
    if pin is not None:
        d2 = pin(d2)
    d2 = jnp.where(jnp.asarray(valid_c)[None, None, :], d2, jnp.inf)
    w = (d2 <= jnp.min(d2, axis=-1, keepdims=True) + tol).astype(dtype)
    return w / jnp.sum(w, axis=-1, keepdims=True)


def pair_ws_embed(X_R, images: dict, fine_grid, *, pos_b=None, pin=None):
    """Place a coarse ``X(R)`` on a finer R lattice, pair by pair.

    ``X_R`` is ``(n, m, *kgrid)`` (``ifftn`` R order), with rows on
    ``images['pos']`` and columns on ``pos_b`` (the same positions when
    omitted).  Element ``(i, j)`` of class ``c`` goes to the fine
    slots ``(R_c + L T) mod fine_grid`` with its weights
    (:func:`pair_ws_weights`); ``Σ_T w = 1``, so an ``fftn`` over the fine
    lattice reproduces ``X`` at every k common to both grids.  No FFT
    normalisation is applied.  Traceable; ``pin`` constrains the
    ``(n, m, ·)`` layouts (carry and weights) inside a jit.  Rectangular
    blocks use the same full-position candidate table, so they retain every
    minimal image of the original tensor.
    """
    coarse = tuple(int(v) for v in images["kgrid"])
    fine = tuple(int(v) for v in fine_grid)
    if tuple(X_R.shape[2:]) != coarse or any(f < c for f, c in zip(fine, coarse)):
        raise ValueError(f"pair_ws_embed: tensor grid {tuple(X_R.shape[2:])}, "
                         f"table grid {coarse}, fine grid {fine} (each fine "
                         f"extent must be at least the coarse one)")
    n, m = (int(v) for v in X_R.shape[:2])
    pos = jnp.asarray(images["pos"])
    pos_b = pos if pos_b is None else jnp.asarray(pos_b)
    if int(pos.shape[0]) != n or int(pos_b.shape[0]) != m:
        raise ValueError(f"pair_ws_embed: tensor {tuple(X_R.shape[:2])} and "
                         f"positions ({pos.shape[0]}, {pos_b.shape[0]}) disagree")
    keep = pin if pin is not None else (lambda x: x)
    fi = np.mod(images["img"], np.asarray(fine))
    slot = np.where(images["valid"],
                    (fi[..., 0] * fine[1] + fi[..., 1]) * fine[2] + fi[..., 2],
                    0).astype(np.int32)
    n_c = int(np.prod(coarse))
    n_t = int(images["img"].shape[1])
    n_fine = int(np.prod(fine))
    Xc = jnp.moveaxis(X_R.reshape(n, m, n_c), -1, 0)
    tol = float(images["tol"])

    # Batch classes into chunks of up to 16 to cut full-tensor (n, m, n_fine)
    # scatter read-modify-write traffic by 8-16x while keeping scratch bounded.
    from runtime import tiles as _tiles
    item_bytes = int(np.dtype(X_R.dtype).itemsize)
    real_bytes = int(np.dtype(X_R.real.dtype).itemsize)
    per_class_bytes = max(1, n * m * n_t * (item_bytes + real_bytes))
    budget_bytes = max(int(_tiles.TILE_BYTES) // 2, 1 << 20)
    chunk = max(1, min(16, n_c, budget_bytes // per_class_bytes))
    n_chunks = (n_c + chunk - 1) // chunk
    pad_c = n_chunks * chunk - n_c

    a_arr = np.asarray(images["a"], dtype=np.float64)
    b_arr = np.asarray(images["b"], dtype=np.float64)
    v_arr = np.asarray(images["valid"], dtype=bool)
    s_arr = slot
    if pad_c:
        Xc = jnp.pad(Xc, ((0, pad_c), (0, 0), (0, 0)))
        a_arr = np.pad(a_arr, ((0, pad_c), (0, 0)))
        b_arr = np.pad(b_arr, ((0, pad_c), (0, 0), (0, 0)))
        v_arr = np.pad(v_arr, ((0, pad_c), (0, 0)), constant_values=False)
        s_arr = np.pad(s_arr, ((0, pad_c), (0, 0)))

    Xc_ch = Xc.reshape(n_chunks, chunk, n, m)
    a_ch = jnp.asarray(a_arr.reshape(n_chunks, chunk, n_t))
    b_ch = jnp.asarray(b_arr.reshape(n_chunks, chunk, n_t, 3))
    v_ch = jnp.asarray(v_arr.reshape(n_chunks, chunk, n_t))
    s_ch = jnp.asarray(s_arr.reshape(n_chunks, chunk, n_t))
    same_pos = pos_b is pos

    def _chunk_scatter(acc, xs):
        xc_b, a_b, b_b, v_b, s_b = xs
        s_i = jnp.einsum("ni,bti->nbt", pos, b_b)
        s_j = s_i if same_pos else jnp.einsum("mi,bti->mbt", pos_b, b_b)
        d2 = a_b[None, None, :, :] + 2.0 * (s_i[:, None, :, :] - s_j[None, :, :, :])
        if pin is not None:
            d2 = keep(d2.reshape(n, m, chunk * n_t)).reshape(n, m, chunk, n_t)
        d2 = jnp.where(v_b[None, None, :, :], d2, jnp.inf)
        has_any = jnp.any(v_b, axis=-1, keepdims=True)
        min_d2 = jnp.min(d2, axis=-1, keepdims=True)
        w_raw = jnp.where(
            (has_any & v_b)[None, None, :, :],
            (d2 <= min_d2 + tol).astype(X_R.real.dtype),
            0.0,
        )
        w = w_raw / jnp.maximum(jnp.sum(w_raw, axis=-1, keepdims=True), 1.0)
        vals = (jnp.moveaxis(xc_b, 0, -1)[:, :, :, None] * w).reshape(n, m, chunk * n_t)
        if pin is not None:
            vals = keep(vals)
        return keep(acc.at[:, :, s_b.reshape(chunk * n_t)].add(vals)), None

    acc0 = keep(jnp.zeros((n, m, n_fine), dtype=X_R.dtype))
    if n_chunks == 1:
        acc, _ = _chunk_scatter(acc0, (Xc_ch[0], a_ch[0], b_ch[0], v_ch[0], s_ch[0]))
    else:
        acc, _ = jax.lax.scan(_chunk_scatter, acc0, (Xc_ch, a_ch, b_ch, v_ch, s_ch))
    return keep(acc.reshape((n, m) + fine))


def pair_ws_fourier(X_R, images: dict, k, *, pin=None):
    """The per-pair interpolant at explicit k points, ``(nk, n, n)``.

    ``X(k)_ij = Σ_c Σ_T w_ij(c, T) e^{−2πik·(R_c + L T)} X(R_c)_ij`` for a
    coarse ``X_R`` ``(n, n, *kgrid)`` in ``ifftn`` R order with
    ``X(k_c) = Σ_R e^{−2πik_c·R} X(R)`` on the coarse grid (``k`` in lattice
    coordinates of the reciprocal basis).  Equal to an ``fftn`` of
    :func:`pair_ws_embed` at every point of a uniform fine grid; batch ``k``
    to bound the ``(nk, n, n)`` carry.  Traceable; ``pin`` constrains the
    ``(·, n, n)``-trailing layouts.
    """
    coarse = tuple(int(v) for v in images["kgrid"])
    if tuple(X_R.shape[2:]) != coarse:
        raise ValueError(f"pair_ws_fourier: tensor grid {tuple(X_R.shape[2:])} "
                         f"!= table grid {coarse}")
    n = int(X_R.shape[0])
    keep = pin if pin is not None else (lambda x: x)
    k = jnp.atleast_2d(jnp.asarray(k, dtype=jnp.float64))
    Xc = jnp.moveaxis(X_R.reshape(n, n, int(np.prod(coarse))), -1, 0)
    pos = jnp.asarray(images["pos"])
    tol = float(images["tol"])
    vec = jnp.asarray(images["img"], dtype=jnp.float64)       # (n_c, n_t, 3)

    def _class(acc, xs):
        xc, a_c, b_c, v_c, img_c = xs
        w = pair_ws_weights(pos, a_c, b_c, v_c, tol, dtype=X_R.real.dtype)
        ph = jnp.where(v_c[None, :], jnp.exp(-2j * jnp.pi * (k @ img_c.T)), 0.0)
        return keep(acc + jnp.einsum('qt,ijt->qij', ph, w) * xc[None]), None

    acc0 = keep(jnp.zeros((k.shape[0], n, n), dtype=X_R.dtype))
    acc, _ = jax.lax.scan(
        _class, acc0,
        (Xc, jnp.asarray(images["a"]), jnp.asarray(images["b"]),
         jnp.asarray(images["valid"]), vec))
    return acc


def _pair_displacements(pos: np.ndarray):
    """Distinct pair displacements: ``(disp (n_d, 3), pair (n, n) int32)``.

    ``pair[i, j]`` indexes the displacement ``r_i − r_j`` in ``disp`` (the
    first pair's own value; displacements equal to ``2**-DISP_BITS`` are
    one).  Work and memory ``O(n²)`` integers, one sort.
    """
    n = int(pos.shape[0])
    d = (pos[:, None, :] - pos[None, :, :]).reshape(n * n, 3)
    q = np.rint(d * float(1 << DISP_BITS)).astype(np.int64)
    q -= q.min(axis=0)
    span = q.max(axis=0) + 1
    if float(np.prod(span.astype(np.float64))) < 2.0 ** 62:
        key = (q[:, 0] * span[1] + q[:, 1]) * span[2] + q[:, 2]
        _, first, pair = np.unique(key, return_index=True, return_inverse=True)
    else:
        _, first, pair = np.unique(q, axis=0, return_index=True,
                                   return_inverse=True)
    return d[first], pair.reshape(n, n).astype(np.int32)


@jax.jit
def _class_ties(disp, a, b, valid, tol):
    """Per class and displacement: the tie mask (int64 over the candidate
    slots), its first slot and whether it is a single image, decided by
    :func:`pair_ws_weights` against the origin; one class at a time."""
    bits = jnp.left_shift(jnp.int64(1), jnp.arange(a.shape[1], dtype=jnp.int64))
    origin = jnp.zeros((1, 3), disp.dtype)

    def one(xs):
        tie = pair_ws_weights(disp, xs[0], xs[1], xs[2], tol, pos_b=origin)[:, 0] > 0
        return (jnp.sum(jnp.where(tie, bits, 0), axis=-1),
                jnp.argmax(tie, axis=-1).astype(jnp.int32),
                jnp.sum(tie, axis=-1) == 1)

    return jax.lax.map(one, (a, b, valid))


def _tie_pattern_codes(masks, first, single, n_t):
    """Intern single-image patterns without sorting the full pair stack.

    Only entries with several minimal images need a mask sort. The usual
    single-image entry reads its code from the small image-slot lookup.
    """
    bits = np.left_shift(np.int64(1), np.arange(n_t, dtype=np.int64))
    present = np.bincount(first[single], minlength=n_t)[:n_t] > 0
    patterns = np.union1d(bits[present], np.unique(masks[~single]))
    if patterns.size >= np.iinfo(np.int16).max:
        raise ValueError("WS tie patterns exceed the int16 code")
    code = np.searchsorted(patterns, bits).astype(np.int16)[first]
    code[~single] = np.searchsorted(patterns, masks[~single])
    return patterns, code


def pair_ws_code_table(images: dict) -> dict:
    """Compact form of :func:`pair_ws_weights` for every class and pair.

    Element ``(c, i, j)``'s tie set (its minimal images, weight ``1/N_deg``
    each) depends on the pair only through its displacement
    ``d = r_i − r_j``, so it is decided once per distinct displacement, by
    :func:`pair_ws_weights` itself (``pos_b`` = the origin), so there is one
    rule; it is a bitmask over the class's candidate slots.  Distinct masks
    over all classes are interned as patterns, ascending.  Work
    ``n_c·n_d·n_t`` for ``n_d`` distinct displacements (grid positions repeat
    them: Si 1100 centroid nodes have 1.21e6 pairs), plus one ``O(n²)``
    integer sort; the full ``(n_c, n, n)`` code is never formed here.

    Returns a dict of host arrays: ``class_code`` (n_c, n_d) int16 pattern
    index of each class and displacement, ``pair`` (n, n) int32 the
    displacement of each pair (:func:`pair_ws_code` expands any block),
    ``weights`` (n_pat, n_t) the ``1/N_deg`` weight of each slot in each
    pattern, ``img``/``valid`` from ``images`` and ``kgrid``.
    """
    n_t = int(images["img"].shape[1])
    if n_t > 62:
        raise ValueError(f"pair_ws_code_table: {n_t} candidate images per "
                         "class exceed the 62-bit tie mask")
    disp, pair = _pair_displacements(np.asarray(images["pos"], np.float64))
    bits = np.left_shift(np.int64(1), np.arange(n_t, dtype=np.int64))
    masks, first, single = (np.asarray(v) for v in _class_ties(
        jnp.asarray(disp), jnp.asarray(images["a"]), jnp.asarray(images["b"]),
        jnp.asarray(images["valid"]), float(images["tol"])))
    # Patterns = the distinct masks, ascending (np.unique's order): the
    # one-image masks present, by count, and the tie masks, by a sort of the
    # (few) entries that tie.
    patterns, class_code = _tie_pattern_codes(masks, first, single, n_t)
    member = (patterns[:, None] & bits[None, :]) != 0
    weights = member / member.sum(axis=1, keepdims=True)
    return dict(class_code=class_code, pair=pair, weights=weights,
                img=images["img"], valid=images["valid"],
                kgrid=images["kgrid"])


def pair_ws_local_codes(images: dict, blocks) -> tuple[list[np.ndarray], np.ndarray]:
    """Tie codes for only the requested rectangular site-pair blocks.

    Parameters
    ----------
    images : dict
        Candidate images from :func:`pair_ws_images`.
    blocks : sequence of (rows, cols)
        Site-index arrays into ``images['pos']`` for each addressable face
        tile. Negative indices denote exact-null pad rows.

    Returns
    -------
    codes : list of ndarray
        ``(n_class, len(rows), len(cols))`` int16, indexing ``patterns``.
    patterns : ndarray
        Local tie masks, int64. The caller agrees these small dictionaries
        across processes and remaps the codes before building a shared LUT.

    Collective: every process enters. Only requested pairs are evaluated,
    in bounded displacement blocks; repeated spin-site rows are evaluated
    once. The exact tie-kernel executables are admitted before they run.
    In particular a target-by-node back-map never constructs target-by-target
    displacements or a replicated all-site integer sort. The image decision
    remains :func:`pair_ws_weights`, through ``_class_ties``.
    """
    from runtime.tiles import tile_units
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    from common.collectives import all_gather_processes
    from common.gpu_utils import shared_device_room
    from lxkit import memory

    n_t = int(images["img"].shape[1])
    if n_t > 62:
        raise ValueError(f"pair_ws_local_codes: {n_t} candidate images per "
                         "class exceed the 62-bit tie mask")
    n_c = int(images["img"].shape[0])
    pos = np.asarray(images["pos"], dtype=np.float64)
    patterns, lookup, codes = [], {}, []
    # The returned masks, their sort/inverse buffers, and the weight kernel's
    # one-class image stack all fit the fixed tile, independent of N_mu.
    per_pair = 64 * n_c + 32 * n_t + 48
    # Spin components repeat the same scalar site, so only the distinct row
    # and column indices need a geometric image decision.
    blocks = [(np.unique(rows, return_inverse=True),
               np.unique(cols, return_inverse=True)) for rows, cols in blocks]
    widths = np.asarray(sorted({tile_units(per_pair, len(r[0]) * len(c[0]))
                                for r, c in blocks}), dtype=np.int64)
    count = int(np.max(all_gather_processes(np.array([widths.size], np.int64))))
    widths = np.unique(all_gather_processes(np.pad(widths, (0, count - widths.size))))
    widths = widths[widths > 0]
    device = jax.local_devices()[0]
    with jax.default_device(device):
        a, b, valid = (jax.device_put(images[k], device) for k in ("a", "b", "valid"))
        kernels, peak = {}, 0
        for width in widths:
            kernel = _class_ties.lower(
                jax.ShapeDtypeStruct((int(width), 3), jnp.float64),
                a, b, valid, float(images["tol"])).compile()
            kernels[int(width)] = kernel
            peak = max(peak, compiled_new_bytes(kernel)
                       + int(kernel.memory_analysis().argument_size_in_bytes))
        peak = -agreed_chunk(-peak)
        stage = "htransform WS tie-mask tile"
        room = shared_device_room(stage)
        memory.admit(stage, (("local tile", memory.Price(
            xla=memory.Term(float(peak), 0.0, "tie-mask tile (compiled program)"),
            ranks=int(jax.device_count()), label=stage)),),
            int(room) if isinstance(room, (int, np.integer)) else 0)
        for (rows, row_inverse), (cols, col_inverse) in blocks:
            nr, nc = len(rows), len(cols)
            out = np.empty((n_c, nr * nc), dtype=np.int16)
            width = tile_units(per_pair, nr * nc)
            if width == 0:
                codes.append(np.empty((n_c, row_inverse.size, col_inverse.size), np.int16))
                continue
            for lo in range(0, nr * nc, width):
                flat = np.arange(lo, min(lo + width, nr * nc))
                ir, ic = rows[flat // nc], cols[flat % nc]
                disp = pos[np.maximum(ir, 0)] - pos[np.maximum(ic, 0)]
                # One compiled shape per block width, including its short
                # tail. Padded decisions are discarded before interning.
                disp = np.pad(disp, ((0, width - flat.size), (0, 0)))
                # Upload local geometry without an eager primitive compile:
                # different ranks can visit these widths in different orders.
                masks, first, single = (np.asarray(v)[:, :flat.size] for v in
                    kernels[width](jax.device_put(disp, device), a, b, valid, float(images["tol"])))
                found, block_code = _tie_pattern_codes(masks, first, single, n_t)
                ids = []
                for mask in found:
                    mask = int(mask)
                    if mask not in lookup:
                        if len(patterns) >= np.iinfo(np.int16).max:
                            raise ValueError("pair_ws_local_codes: tie patterns exceed the int16 code")
                        lookup[mask] = len(patterns)
                        patterns.append(mask)
                    ids.append(lookup[mask])
                out[:, lo:lo + flat.size] = np.asarray(ids, np.int16)[block_code]
            codes.append(out.reshape(n_c, nr, nc)[:, row_inverse[:, None], col_inverse[None, :]])
    return codes, np.asarray(patterns, dtype=np.int64)


def pair_ws_code(table: dict, rows=None, cols=None) -> np.ndarray:
    """Pattern index ``(n_c, m_r, m_c)`` int16 of the pairs ``rows x cols``.

    ``rows``/``cols`` are site indices of :func:`pair_ws_code_table`'s
    positions (default: every site); ``-1`` marks an exact-null pad row or
    column, which takes pattern 0 (its tensor entries are zero).
    """
    n = int(table["pair"].shape[0])
    r = np.arange(n) if rows is None else np.asarray(rows, dtype=np.int64)
    c = np.arange(n) if cols is None else np.asarray(cols, dtype=np.int64)
    out = np.take(table["class_code"],
                  table["pair"][np.ix_(np.maximum(r, 0), np.maximum(c, 0))],
                  axis=1)
    pad = (r < 0)[:, None] | (c < 0)[None, :]
    if pad.any():
        out[:, pad] = 0
    return out


def pair_ws_lut(table: dict, k):
    """Precompute Wigner-Seitz phase-weight LUT ``(n_c, nk, n_pat)`` for ``k``."""
    k_arr = jnp.atleast_2d(jnp.asarray(k, dtype=jnp.float64))
    img = jnp.asarray(table["img"], dtype=jnp.float64)          # (n_c, n_t, 3)
    ph = jnp.where(
        jnp.asarray(table["valid"])[None],
        jnp.exp(-2j * jnp.pi * jnp.einsum("qi,cti->qct", k_arr, img)),
        0.0,
    )
    return jnp.einsum(
        "qct,pt->cqp", ph, jnp.asarray(table["weights"], dtype=jnp.float64)
    )


def pair_ws_code_fourier_1r_step(acc, X_r, code_r, lut_r):
    """Accumulate ONE lattice ``R``-slab into ``acc`` ``(b_q, [n_comp,] m, n)``.

    Designed to run locally inside ``shard_map`` on ``P(..., 'x', 'y')`` for
    Class-II 1-``R`` host-staged streaming: one PCIe transfer of ``(X_r, code_r)``
    updates ``b_q`` fine ``q``-matrices simultaneously with bounded ``<= 64 MiB``
    gather scratch, direct ``int16`` indexing (no ``int32`` upcast), and a
    ``c == 0`` fast path.
    """
    from runtime.tiles import TILE_BYTES

    batched_comp = (X_r.ndim == 3 and code_r.ndim == 2)
    b_q, n_pat = int(lut_r.shape[0]), int(lut_r.shape[1])
    m_dim, n_dim = int(code_r.shape[0]), int(code_r.shape[1])
    n_comp = int(X_r.shape[0]) if batched_comp else 1
    out_dtype = acc.dtype
    if b_q == 0 or m_dim == 0 or n_dim == 0:
        return acc
    if n_pat == 1:
        w0 = lut_r[:, 0]
        if batched_comp:
            return (acc + w0[:, None, None, None] * X_r[None, :, :, :]).astype(out_dtype)
        return (acc + w0[:, None, None] * X_r[None, :, :]).astype(out_dtype)

    n_pair = m_dim * n_dim
    item_bytes = int(np.dtype(out_dtype).itemsize)
    budget = min(max(int(TILE_BYTES) // 8, 1 << 20), 64 << 20)
    slab = max(1, min(n_pair, budget // max(1, b_q * item_bytes)))
    acc_flat = acc.reshape((b_q, n_comp, n_pair) if batched_comp else (b_q, n_pair))
    x_flat = X_r.reshape((n_comp, n_pair) if batched_comp else (n_pair,))
    c_flat = code_r.reshape(n_pair)
    w0_col = lut_r[:, 0:1]

    def _step_slab(acc_s, x_s, c_s):
        w_s = jnp.where(
            c_s[None, :] == 0,
            w0_col,
            jnp.take(lut_r, c_s, axis=1),
        )
        if batched_comp:
            return (acc_s + w_s[:, None, :] * x_s[None, :, :]).astype(out_dtype)
        return (acc_s + w_s * x_s[None, :]).astype(out_dtype)

    if slab >= n_pair:
        out_flat = _step_slab(acc_flat, x_flat, c_flat)
    else:
        n_full = n_pair // slab
        if n_full > 0:
            def _body(i, buf):
                start = i * slab
                a_s = jax.lax.dynamic_slice_in_dim(buf, start, slab, axis=-1)
                x_s = jax.lax.dynamic_slice_in_dim(x_flat, start, slab, axis=-1)
                c_s = jax.lax.dynamic_slice_in_dim(c_flat, start, slab, axis=-1)
                idx = (0, 0, start) if batched_comp else (0, start)
                return jax.lax.dynamic_update_slice(buf, _step_slab(a_s, x_s, c_s), idx)

            out_flat = jax.lax.fori_loop(0, n_full, _body, acc_flat)
        else:
            out_flat = acc_flat
        rem_start = n_full * slab
        if rem_start < n_pair:
            idx = (0, 0, rem_start) if batched_comp else (0, rem_start)
            tail = _step_slab(
                out_flat[..., rem_start:], x_flat[..., rem_start:], c_flat[rem_start:]
            )
            out_flat = jax.lax.dynamic_update_slice(out_flat, tail, idx)
    return out_flat.reshape(acc.shape)


def pair_ws_code_fourier(X_R, table: dict, k, *, code=None, pin=None):
    """:func:`pair_ws_fourier` from the code table, ``(nk, [n_comp,] m, n)``.

    ``X_R`` is CLASS-MAJOR ``(n_c, m, n)`` or component-batched
    ``(n_c, n_comp, m, n)`` (``ifftn`` R order).  Contracts over all ``n_c``
    classes in one shot per bounded pair slab (when ``pin is None`` — local or
    inside ``shard_map``) or per bounded ``k`` tile (when ``pin`` preserves
    unmerged sharded ``(m, n)`` axes), reading ``X_R`` once and writing the
    output tensor once instead of ``n_c`` HBM read-modify-write passes.
    """
    from runtime.tiles import TILE_BYTES

    k = jnp.atleast_2d(jnp.asarray(k, dtype=jnp.float64))
    lut = pair_ws_lut(table, k)
    code = jnp.asarray(pair_ws_code(table)) if code is None else code
    batched_comp = (
        X_R.ndim == 4 and code.ndim == 3
        and int(X_R.shape[0]) == int(code.shape[0])
        and tuple(X_R.shape[2:]) == tuple(code.shape[1:])
    )
    if not batched_comp and tuple(X_R.shape) != tuple(code.shape):
        raise ValueError(f"pair_ws_code_fourier: tensor {tuple(X_R.shape)} "
                         f"and code {tuple(code.shape)} disagree")

    n_c, nk = int(X_R.shape[0]), int(k.shape[0])
    n_pat = int(lut.shape[2])
    m_dim, n_dim = int(code.shape[1]), int(code.shape[2])
    n_comp = int(X_R.shape[1]) if batched_comp else 1
    out_tail = (n_comp, m_dim, n_dim) if batched_comp else (m_dim, n_dim)
    out_dtype = jnp.result_type(X_R.dtype, lut.dtype)
    if nk == 0 or m_dim == 0 or n_dim == 0 or n_c == 0:
        out0 = jnp.zeros((nk,) + out_tail, dtype=out_dtype)
        return pin(out0) if pin is not None else out0

    # Fast path when every pair maps to unique pattern 0 (no tie gather needed).
    if n_pat == 1:
        w0 = lut[:, :, 0]
        if pin is None:
            n_pair = m_dim * n_dim
            X_flat = X_R.reshape((n_c, n_comp, n_pair) if batched_comp else (n_c, n_pair))
            sub0 = "cq,ckp->qkp" if batched_comp else "cq,cp->qp"
            return jnp.einsum(sub0, w0, X_flat).astype(out_dtype).reshape((nk,) + out_tail)
        sub0 = "cq,ckmn->qkmn" if batched_comp else "cq,cmn->qmn"
        return pin(jnp.einsum(sub0, w0, X_R).astype(out_dtype))

    item_bytes = int(np.dtype(out_dtype).itemsize)
    if pin is None:
        n_pair = m_dim * n_dim
        budget = min(max(int(TILE_BYTES) // 8, 1 << 20), 64 << 20)
        slab = max(1, min(n_pair, budget // max(1, n_c * nk * item_bytes)))
        X_flat = X_R.reshape((n_c, n_comp, n_pair) if batched_comp else (n_c, n_pair))
        c_flat = code.reshape(n_c, n_pair)
        sub = 'cqp,ckp->qkp' if batched_comp else 'cqp,cp->qp'

        def _do_slab(x_s, c_s):
            w_s = jax.vmap(
                lambda lc, cc: jnp.where(
                    cc[None, :] == 0, lc[:, 0:1], jnp.take(lc, cc, axis=1)
                )
            )(lut, c_s)
            return jnp.einsum(sub, w_s, x_s).astype(out_dtype)

        if slab >= n_pair:
            out_flat = _do_slab(X_flat, c_flat)
        else:
            n_slabs = (n_pair + slab - 1) // slab
            acc0 = jnp.zeros((nk, n_comp, n_pair) if batched_comp else (nk, n_pair),
                             dtype=out_dtype)

            def _body(i, acc):
                start = jnp.minimum(i * slab, n_pair - slab)
                x_s = jax.lax.dynamic_slice_in_dim(X_flat, start, slab, axis=-1)
                c_s = jax.lax.dynamic_slice_in_dim(c_flat, start, slab, axis=-1)
                idx = (0, 0, start) if batched_comp else (0, start)
                return jax.lax.dynamic_update_slice(acc, _do_slab(x_s, c_s), idx)

            out_flat = jax.lax.fori_loop(0, n_slabs, _body, acc0)
        return out_flat.reshape((nk,) + out_tail)

    k_blk = max(1, min(nk, min(max(int(TILE_BYTES) // 8, 1 << 20), 64 << 20)
                       // max(1, n_c * m_dim * n_dim * item_bytes)))
    sub = 'cqmn,ckmn->qkmn' if batched_comp else 'cqmn,cmn->qmn'

    def _do_k(lut_k):
        w_k = jax.vmap(
            lambda lc, cc: jnp.where(
                cc[None, :, :] == 0, lc[:, 0, None, None], jnp.take(lc, cc, axis=1)
            )
        )(lut_k, code)
        return pin(jnp.einsum(sub, w_k, X_R).astype(out_dtype))

    if k_blk >= nk:
        return _do_k(lut)
    n_kblk = (nk + k_blk - 1) // k_blk
    pad_k = n_kblk * k_blk - nk
    lut_p = jnp.pad(lut, ((0, 0), (0, pad_k), (0, 0))) if pad_k else lut
    lut_chunks = lut_p.reshape(n_c, n_kblk, k_blk, lut.shape[2]).swapaxes(0, 1)
    _, outs = jax.lax.scan(lambda _, lk: (None, _do_k(lk)), None, lut_chunks)
    return pin(outs.reshape((n_kblk * k_blk,) + out_tail)[:nk])


def pair_ws_grid_plan(table: dict, fine_grid, shift=(0.0, 0.0, 0.0)) -> dict:
    """Host folding plan for exact WS-box-pruned 3D FFT on any uniform fine grid.

    Works for ARBITRARY non-commensurate ``fine_grid = (Nf0, Nf1, Nf2)`` and
    ARBITRARY fractional grid shift ``shift = (dk0, dk1, dk2)`` (in units of
    one fine-grid spacing, matching ``q_a(j_a) = (j_a + dk_a) / Nf_a``),
    including the alias-wrap regime where the WS image box extent ``B_a``
    exceeds ``Nf_a``.  Every candidate WS image ``R = img[c, t]`` folds into
    ``u = R mod Nf`` with exact shift phase ``exp(-2pi i sum_a (dk_a/Nf_a) R_a)``;
    distinct images or classes mapping to the same folded slot are summed
    exact-algebraically into compact per-slot pattern weight tables.
    """
    Nf = tuple(int(v) for v in fine_grid)
    if len(Nf) != 3 or any(v < 1 for v in Nf):
        raise ValueError(f"pair_ws_grid_plan: fine_grid must be 3 positive ints; got {fine_grid}")
    dk = tuple(float(v) for v in shift)
    if len(dk) != 3 or not all(np.isfinite(v) for v in dk):
        raise ValueError(f"pair_ws_grid_plan: shift must be 3 finite floats; got {shift}")

    img = np.asarray(table["img"], dtype=np.int64)              # (n_c, n_t, 3)
    valid = np.asarray(table["valid"], dtype=bool)              # (n_c, n_t)
    weights = np.asarray(table["weights"], dtype=np.float64)    # (n_pat, n_t)
    n_c, n_t, _ = img.shape
    n_pat = int(weights.shape[0])

    # Fold every valid candidate image modulo Nf and pre-multiply shift phase.
    Nf_arr = np.asarray(Nf, dtype=np.int64)
    dk_over_nf = np.asarray(dk, dtype=np.float64) / Nf_arr.astype(np.float64)
    u_all = np.mod(img, Nf_arr[None, None, :])                  # (n_c, n_t, 3)
    phase_arg = np.einsum("cti,i->ct", img.astype(np.float64), dk_over_nf)
    phi_all = np.exp(-2j * np.pi * phase_arg)                   # (n_c, n_t)

    # Compact active coordinate set per axis (S_a <= min(B_a, Nf_a)).
    valid_u = u_all[valid]
    if valid_u.shape[0] == 0:
        active = tuple(np.zeros((1,), dtype=np.int32) for _ in range(3))
    else:
        active = tuple(np.unique(valid_u[:, a]).astype(np.int32) for a in range(3))
    box_shape = tuple(int(a.size) for a in active)
    S0, S1, S2 = box_shape
    n_box = S0 * S1 * S2

    # Group valid (c, t) by (slot, c), summing aliased t weights into W[(slot, c)].
    # Mapping u_a -> compact index s_a in [0, S_a).
    s_all = np.empty_like(u_all)
    for a in range(3):
        s_all[:, :, a] = np.searchsorted(active[a], u_all[:, :, a])
    slot_all = (s_all[:, :, 0] * (S1 * S2)
                + s_all[:, :, 1] * S2
                + s_all[:, :, 2])

    by_slot: list[dict[int, np.ndarray]] = [{} for _ in range(n_box)]
    t_used = np.any(weights != 0.0, axis=0)
    for c in range(n_c):
        for t in range(n_t):
            if not (valid[c, t] and t_used[t]):
                continue
            slot = int(slot_all[c, t])
            w_ct = phi_all[c, t] * weights[:, t]
            bucket = by_slot[slot]
            if c in bucket:
                bucket[c] = bucket[c] + w_ct
            else:
                bucket[c] = w_ct.copy()

    # Prune exact-zero combined entries and pack into dense (n_box, max_deg, ...).
    slot_entries = []
    max_deg = 1
    for bucket in by_slot:
        nz = [(c, w) for c, w in bucket.items() if np.any(w != 0.0)]
        slot_entries.append(nz)
        if len(nz) > max_deg:
            max_deg = len(nz)

    slot_c = np.zeros((n_box, max_deg), dtype=np.int32)
    slot_w = np.zeros((n_box, max_deg, n_pat), dtype=np.complex128)
    for s_idx, nz in enumerate(slot_entries):
        for d, (c, w) in enumerate(nz):
            slot_c[s_idx, d] = c
            slot_w[s_idx, d, :] = w

    # Pruned 3D FFT axis order: ascending expansion ratio Nf_a / S_a (so the
    # largest zero-padding expansion runs LAST and intermediate tensors stay minimal).
    fft_order = tuple(sorted((0, 1, 2), key=lambda a: (Nf[a] / max(box_shape[a], 1), Nf[a], a)))
    is_identity = tuple(
        bool(box_shape[a] == Nf[a] and np.array_equal(active[a], np.arange(Nf[a], dtype=np.int32)))
        for a in range(3)
    )
    cache_key = (
        table.get("_cache_key", (n_c, n_t, n_pat)),
        Nf,
        tuple(round(v, 14) for v in dk),
        box_shape,
        int(max_deg),
    )
    return {
        "fine_grid": Nf,
        "shift": dk,
        "box_shape": box_shape,
        "n_box": int(n_box),
        "n_c": int(n_c),
        "n_pat": int(n_pat),
        "max_deg": int(max_deg),
        "active": active,
        "is_identity": is_identity,
        "fft_order": fft_order,
        "slot_c": slot_c,
        "slot_w": slot_w,
        "cache_key": cache_key,
    }


def _fold_box_flat_slab(X_slab, code_slab, slot_c, slot_w, max_deg: int, batched_comp: bool):
    """Fold one flat-pair slab ``(n_c, [n_comp,] slab)`` into ``(n_box, [n_comp,] slab)``."""
    n_box = int(slot_c.shape[0])
    out_shape = (n_box,) + tuple(X_slab.shape[1:])
    if max_deg == 1:
        c0 = slot_c[:, 0]
        w0 = slot_w[:, 0, :]                                # (n_box, n_pat)
        w_g = jnp.take_along_axis(w0, code_slab[c0].astype(jnp.int32), axis=1)
        x_g = X_slab[c0]
        return w_g[:, None, :] * x_g if batched_comp else w_g * x_g

    def _step(d, acc):
        c_d = slot_c[:, d]
        w_d = slot_w[:, d, :]
        w_g = jnp.take_along_axis(w_d, code_slab[c_d].astype(jnp.int32), axis=1)
        x_g = X_slab[c_d]
        return acc + (w_g[:, None, :] * x_g if batched_comp else w_g * x_g)

    acc0 = jnp.zeros(out_shape, dtype=X_slab.dtype)
    if max_deg <= 4:
        acc = acc0
        for d in range(max_deg):
            acc = _step(d, acc)
        return acc
    return jax.lax.fori_loop(0, max_deg, _step, acc0)


def pair_ws_fold_box(X_R, plan: dict, *, code=None, table: dict | None = None):
    """Fold ``X_R (n_c, [n_comp,] m, n)`` into compact WS box ``(S0, S1, S2, [n_comp,] m, n)``.

    Uses byte-driven pair slabs from ``runtime.tiles.tile_units`` so peak
    intermediate memory is strictly bounded with zero hardcoded tile sizes.
    Traceable inside ``jax.jit`` and ``jax.shard_map``.
    """
    from runtime.tiles import tile_units

    if code is None:
        if table is None:
            raise ValueError("pair_ws_fold_box: pass either code or table")
        code = jnp.asarray(pair_ws_code(table))
    batched_comp = (
        X_R.ndim == 4 and code.ndim == 3
        and int(X_R.shape[0]) == int(code.shape[0])
        and tuple(X_R.shape[2:]) == tuple(code.shape[1:])
    )
    if not batched_comp and tuple(X_R.shape) != tuple(code.shape):
        raise ValueError(f"pair_ws_fold_box: tensor {tuple(X_R.shape)} "
                         f"and code {tuple(code.shape)} disagree")

    n_c = int(X_R.shape[0])
    n_comp = int(X_R.shape[1]) if batched_comp else 1
    m_dim, n_dim = int(code.shape[1]), int(code.shape[2])
    n_pair = m_dim * n_dim
    S0, S1, S2 = plan["box_shape"]
    n_box = int(plan["n_box"])
    max_deg = int(plan["max_deg"])
    slot_c = jnp.asarray(plan["slot_c"], dtype=jnp.int32)
    slot_w = jnp.asarray(plan["slot_w"], dtype=X_R.dtype)

    if n_pair == 0:
        tail = (n_comp, m_dim, n_dim) if batched_comp else (m_dim, n_dim)
        return jnp.zeros((S0, S1, S2) + tail, dtype=X_R.dtype)

    X_flat = X_R.reshape((n_c, n_comp, n_pair) if batched_comp else (n_c, n_pair))
    code_flat = code.reshape(n_c, n_pair)

    item_bytes = int(np.dtype(X_R.dtype).itemsize)
    # Working set per flat pair: box + gathered X_d + weight gather + code_d.
    bytes_per_pair = max(1, (3 * n_box * n_comp + n_c * n_comp) * item_bytes + 4 * n_box)
    slab = int(tile_units(bytes_per_pair, n_pair))
    if slab >= n_pair:
        box_flat = _fold_box_flat_slab(X_flat, code_flat, slot_c, slot_w, max_deg, batched_comp)
    else:
        n_slabs = (n_pair + slab - 1) // slab
        out_flat = jnp.zeros((n_box, n_comp, n_pair) if batched_comp else (n_box, n_pair),
                             dtype=X_R.dtype)

        def _slab_body(i, acc):
            start = jnp.minimum(i * slab, n_pair - slab)
            x_s = jax.lax.dynamic_slice_in_dim(X_flat, start, slab, axis=-1)
            c_s = jax.lax.dynamic_slice_in_dim(code_flat, start, slab, axis=-1)
            b_s = _fold_box_flat_slab(x_s, c_s, slot_c, slot_w, max_deg, batched_comp)
            idx = (0, 0, start) if batched_comp else (0, start)
            return jax.lax.dynamic_update_slice(acc, b_s, idx)

        box_flat = jax.lax.fori_loop(0, n_slabs, _slab_body, out_flat)

    tail = (n_comp, m_dim, n_dim) if batched_comp else (m_dim, n_dim)
    return box_flat.reshape((S0, S1, S2) + tail)


def _pruned_1d_fft(arr, axis: int, n_out: int, active_idx, is_identity: bool):
    """Exact 1D backward-norm FFT expanding sparse ``active_idx`` support to ``n_out``."""
    if n_out == 1:
        return arr
    if arr.dtype == jnp.complex128:
        from common.fourier_plan import LocalFourierPlan
        in_sup = None if is_identity else {axis: np.asarray(active_idx, dtype=np.int64)}
        return LocalFourierPlan(
            (int(n_out),), (axis,), sign=-1, norm="backward", in_support=in_sup)(arr)
    from common.fft_helpers import local_fftn3
    if is_identity:
        return local_fftn3(arr, axes=(axis,), norm="backward")
    shape = list(arr.shape)
    shape[axis] = int(n_out)
    padded = jnp.zeros(tuple(shape), dtype=arr.dtype)
    idx = [slice(None)] * arr.ndim
    idx[axis] = jnp.asarray(active_idx, dtype=jnp.int32)
    padded = padded.at[tuple(idx)].set(arr)
    return local_fftn3(padded, axes=(axis,), norm="backward")


def _pruned_multi_fft(arr, axes_src: tuple[int, ...], axes_plan: tuple[int, ...], plan: dict):
    """Run one multi-axis ``LocalFourierPlan`` on c128 (omitting ``Nf == 1`` axes)."""
    Nf = plan["fine_grid"]
    active = plan["active"]
    is_id = plan["is_identity"]
    live = [(ax, pa) for ax, pa in zip(axes_src, axes_plan) if int(Nf[pa]) > 1]
    if not live:
        return arr
    if arr.dtype == jnp.complex128:
        from common.fourier_plan import LocalFourierPlan
        extents = tuple(int(Nf[pa]) for _, pa in live)
        axes = tuple(ax for ax, _ in live)
        in_sup = {
            ax: np.asarray(active[pa], dtype=np.int64)
            for ax, pa in live if not is_id[pa]
        }
        return LocalFourierPlan(
            extents, axes, sign=-1, norm="backward", in_support=in_sup or None)(arr)
    box_shape = plan["box_shape"]
    ordered = sorted(
        live, key=lambda pair: (Nf[pair[1]] / max(box_shape[pair[1]], 1), Nf[pair[1]], pair[1]))
    out = arr
    for ax, pa in ordered:
        out = _pruned_1d_fft(out, axis=ax, n_out=Nf[pa],
                             active_idx=active[pa], is_identity=is_id[pa])
    return out


def _pruned_3d_fft_box(box, plan: dict):
    """Run WS-box-pruned 3D FFT on ``box (S0, S1, S2, *tail)`` -> ``(Nf0, Nf1, Nf2, *tail)``."""
    return _pruned_multi_fft(box, (0, 1, 2), (0, 1, 2), plan)


def _pruned_2d_fft_yz(slab, plan: dict):
    """Run WS-box-pruned 2D FFT on ``slab (mx, S1, S2, *tail)`` -> ``(mx, Nf1, Nf2, *tail)``."""
    return _pruned_multi_fft(slab, (1, 2), (1, 2), plan)


def _pruned_2d_fft_xy(slab, plan: dict):
    """Run WS-box-pruned 2D FFT on ``slab (S0, S1, *tail)`` -> ``(Nf0, Nf1, *tail)``."""
    return _pruned_multi_fft(slab, (0, 1), (0, 1), plan)


def pair_ws_grid_plan_uses_fft(
    grid_plan: dict,
    q_count: int | None,
    aligned_start: bool = True,
) -> bool:
    """Return True iff :func:`pair_ws_box_fft_grid` takes an FFT regime (A, B, or C).

    Mirrors the exact Regime A (full pruned 3D FFT), Regime B (contiguous
    ``ix``-planes + pruned 2D FFT), and Regime C (contiguous ``(ix, iy)``
    pencils + pruned 1D FFT) conditions of :func:`pair_ws_box_fft_grid`.
    When ``False``, ``pair_ws_box_fft_grid`` falls into Regime D (direct
    separable contraction over all ``n_box`` box entries), which costs more
    HBM and FLOPs than compact ``pair_ws_code_fourier`` on ``nk_co`` classes
    for zero FFT speedup — callers should skip :func:`pair_ws_fold_box`.
    """
    Nf0, Nf1, Nf2 = (int(v) for v in grid_plan["fine_grid"])
    Nq = Nf0 * Nf1 * Nf2
    if q_count is None:
        return True
    qc = int(q_count)
    # Regime A: full pruned 3D FFT.
    if qc >= Nq:
        return True
    # Regime B: contiguous ix-planes + 2D WS-box-pruned FFT along (iy, iz).
    plane = Nf1 * Nf2
    if plane > 1:
        max_planes = (qc + plane - 1) // plane + (
            0 if (aligned_start and qc % plane == 0) else 1
        )
        if max_planes * plane <= max(2 * qc, plane):
            return True
    # Regime C: contiguous (ix, iy)-pencils + 1D WS-box-pruned FFT along iz.
    if Nf2 > 1:
        max_pencils = (qc + Nf2 - 1) // Nf2 + (
            0 if (aligned_start and qc % Nf2 == 0) else 1
        )
        if max_pencils * Nf2 <= max(2 * qc, Nf2):
            return True
    return False


def pair_ws_box_fft_grid(box, plan: dict, *, q_start=None,
                         q_count: int | None = None,
                         aligned_start: bool = False,
                         iz_slice=None,
                         iz_pad_to: int | None = None):
    """Evaluate a folded WS box ``(S0, S1, S2, *tail)`` on a uniform fine grid or slice.

    * Full grid (``q_start is None and iz_slice is None``): 3-stage WS-box-pruned
      3D FFT returning ``(Nf0 * Nf1 * Nf2, *tail)`` in C order.
    * Single ``iz`` plane (``iz_slice is not None``): contracts axis 2 at ``iz_slice``
      and runs a 2-stage WS-box-pruned 2D FFT returning ``(Nf0 * Nf1, *tail)``.
    * Contiguous C-order q-chunk (``q_start`` traced int, ``q_count`` static int):
      runs full pruned 3D FFT when ``q_count >= Nq``, ``ix``-slab + pruned 2D FFT
      when ``Nf1 * Nf2`` fits the chunk, ``(ix, iy)``-pencil + pruned 1D FFT when
      ``Nf2`` fits, or separable 3-axis phase contraction on ``box`` otherwise —
      always static-shape (one XLA compile across all chunks) and memory-bounded.
    """
    Nf0, Nf1, Nf2 = plan["fine_grid"]
    Nq = Nf0 * Nf1 * Nf2
    tail = tuple(box.shape[3:])
    active = plan["active"]
    is_id = plan["is_identity"]

    if iz_slice is not None:
        a2 = jnp.asarray(active[2], dtype=jnp.float64)
        w_z = jnp.exp(-2j * jnp.pi * (jnp.asarray(iz_slice, dtype=jnp.float64) * a2) / float(Nf2))
        plane_box = jnp.tensordot(box, w_z.astype(box.dtype), axes=([2], [0]))  # (S0, S1, *tail)
        # tensordot moves contracted axis out; remaining axes are (S0, S1, *tail).
        out_xy = _pruned_2d_fft_xy(plane_box, plan).reshape((Nf0 * Nf1,) + tail)
        if iz_pad_to is not None and int(iz_pad_to) > Nf0 * Nf1:
            idx = jnp.arange(int(iz_pad_to), dtype=jnp.int32) % (Nf0 * Nf1)
            return out_xy[idx]
        return out_xy

    if q_start is None and q_count is None:
        return _pruned_3d_fft_box(box, plan).reshape((Nq,) + tail)

    if q_count is None:
        raise ValueError("pair_ws_box_fft_grid: q_count is required when q_start is given")
    qc = int(q_count)
    q0 = jnp.asarray(0 if q_start is None else q_start, dtype=jnp.int32)

    if qc >= Nq:
        full = _pruned_3d_fft_box(box, plan).reshape((Nq,) + tail)
        if qc == Nq:
            return full
        # Wrap padded tail rows onto valid physical grid points (row 0, 1, ...)
        # so eigensolvers never see singular zero matrices on padded rows.
        idx = jnp.arange(qc, dtype=jnp.int32) % Nq
        return full[idx]

    plane = Nf1 * Nf2
    # Regime B: contiguous ix-planes + 2D WS-box-pruned FFT along (iy, iz).
    max_planes = (qc + plane - 1) // plane + (0 if (aligned_start and qc % plane == 0) else 1)
    if max_planes * plane <= max(2 * qc, plane) and plane > 1:
        ix0 = q0 // plane
        offset = q0 - ix0 * plane
        ix_vals = (ix0 + jnp.arange(max_planes, dtype=jnp.int32)) % Nf0
        a0 = jnp.asarray(active[0], dtype=jnp.float64)
        w_x = jnp.exp(-2j * jnp.pi * (ix_vals[:, None].astype(jnp.float64) * a0[None, :]) / float(Nf0))
        slab = jnp.tensordot(w_x.astype(box.dtype), box, axes=([1], [0]))       # (max_planes, S1, S2, *tail)
        out_p = _pruned_2d_fft_yz(slab, plan).reshape((max_planes * plane,) + tail)
        return jax.lax.dynamic_slice_in_dim(out_p, offset, qc, axis=0)

    # Regime C: contiguous (ix, iy) pencils + 1D WS-box-pruned FFT along iz.
    if Nf2 > 1:
        max_pencils = (qc + Nf2 - 1) // Nf2 + (0 if (aligned_start and qc % Nf2 == 0) else 1)
        if max_pencils * Nf2 <= max(2 * qc, Nf2):
            p0 = q0 // Nf2
            offset = q0 - p0 * Nf2
            p_vals = (p0 + jnp.arange(max_pencils, dtype=jnp.int32)) % (Nf0 * Nf1)
            ix_p = p_vals // Nf1
            iy_p = p_vals % Nf1
            a0 = jnp.asarray(active[0], dtype=jnp.float64)
            a1 = jnp.asarray(active[1], dtype=jnp.float64)
            wx = jnp.exp(-2j * jnp.pi * (ix_p[:, None].astype(jnp.float64) * a0[None, :]) / float(Nf0))
            wy = jnp.exp(-2j * jnp.pi * (iy_p[:, None].astype(jnp.float64) * a1[None, :]) / float(Nf1))
            wxy = (wx[:, :, None] * wy[:, None, :]).reshape(max_pencils, -1).astype(box.dtype)
            S0, S1, S2 = plan["box_shape"]
            box_xy = box.reshape((S0 * S1, S2) + tail)
            pencils = jnp.tensordot(wxy, box_xy, axes=([1], [0]))              # (max_pencils, S2, *tail)
            out_z = _pruned_1d_fft(pencils, axis=1, n_out=Nf2,
                                   active_idx=active[2], is_identity=is_id[2])
            return jax.lax.dynamic_slice_in_dim(
                out_z.reshape((max_pencils * Nf2,) + tail), offset, qc, axis=0)

    # Regime D: direct separable contraction from compact box (still zero code gather).
    q_idx = (q0 + jnp.arange(qc, dtype=jnp.int32)) % Nq
    ix = q_idx // plane
    iy = (q_idx // Nf2) % Nf1
    iz = q_idx % Nf2
    a0 = jnp.asarray(active[0], dtype=jnp.float64)
    a1 = jnp.asarray(active[1], dtype=jnp.float64)
    a2 = jnp.asarray(active[2], dtype=jnp.float64)
    wx = jnp.exp(-2j * jnp.pi * (ix[:, None].astype(jnp.float64) * a0[None, :]) / float(Nf0))
    wy = jnp.exp(-2j * jnp.pi * (iy[:, None].astype(jnp.float64) * a1[None, :]) / float(Nf1))
    wz = jnp.exp(-2j * jnp.pi * (iz[:, None].astype(jnp.float64) * a2[None, :]) / float(Nf2))
    w3 = (wx[:, :, None, None] * wy[:, None, :, None] * wz[:, None, None, :]).reshape(qc, -1).astype(box.dtype)
    return jnp.tensordot(w3, box.reshape((-1,) + tail), axes=([1], [0]))


def pair_ws_code_fourier_grid(X_R, table: dict, fine_grid,
                              shift=(0.0, 0.0, 0.0), *,
                              code=None, pin=None, plan: dict | None = None,
                              q_start=None, q_count: int | None = None,
                              aligned_start: bool = False):
    """Exact WS-box-pruned 3D FFT on ANY uniform fine grid + arbitrary shift.

    Computes the exact same interpolant as :func:`pair_ws_code_fourier` at
    ``q(j_0, j_1, j_2)_a = (j_a + shift_a) / fine_grid_a`` (C order) in
    ``O(N_c + N_f log N_f)`` per matrix element, with byte-driven flat-pair
    slab chunking (zero hardcoded tile sizes) and exact alias folding even
    when the WS box exceeds ``fine_grid``.
    """
    from runtime.tiles import tile_units

    keep = pin if pin is not None else (lambda x: x)
    grid_plan = pair_ws_grid_plan(table, fine_grid, shift) if plan is None else plan
    code = jnp.asarray(pair_ws_code(table)) if code is None else code

    batched_comp = (
        X_R.ndim == 4 and code.ndim == 3
        and int(X_R.shape[0]) == int(code.shape[0])
        and tuple(X_R.shape[2:]) == tuple(code.shape[1:])
    )
    if not batched_comp and tuple(X_R.shape) != tuple(code.shape):
        raise ValueError(f"pair_ws_code_fourier_grid: tensor {tuple(X_R.shape)} "
                         f"and code {tuple(code.shape)} disagree")

    Nf0, Nf1, Nf2 = grid_plan["fine_grid"]
    Nq_out = int(Nf0 * Nf1 * Nf2 if q_count is None else q_count)
    n_c = int(X_R.shape[0])
    n_comp = int(X_R.shape[1]) if batched_comp else 1
    m_dim, n_dim = int(code.shape[1]), int(code.shape[2])
    n_pair = m_dim * n_dim
    tail = (n_comp, m_dim, n_dim) if batched_comp else (m_dim, n_dim)
    if n_pair == 0:
        return keep(jnp.zeros((Nq_out,) + tail, dtype=X_R.dtype))

    # Byte-bounded flat-pair slabbing across BOTH fold and pruned 3D FFT so
    # peak intermediate memory stays inside TILE_BYTES for arbitrary grid sizes.
    n_box = int(grid_plan["n_box"])
    item_bytes = int(np.dtype(X_R.dtype).itemsize)
    bytes_per_pair = max(1, (3 * max(n_box, Nq_out) * n_comp + n_c * n_comp) * item_bytes + 4 * n_box)
    slab = int(tile_units(bytes_per_pair, n_pair))
    if slab >= n_pair:
        box = pair_ws_fold_box(X_R, grid_plan, code=code)
        return keep(pair_ws_box_fft_grid(
            box, grid_plan, q_start=q_start, q_count=q_count,
            aligned_start=aligned_start))

    X_flat = X_R.reshape((n_c, n_comp, n_pair) if batched_comp else (n_c, n_pair))
    code_flat = code.reshape(n_c, n_pair)
    slot_c = jnp.asarray(grid_plan["slot_c"], dtype=jnp.int32)
    slot_w = jnp.asarray(grid_plan["slot_w"], dtype=X_R.dtype)
    S0, S1, S2 = grid_plan["box_shape"]
    max_deg = int(grid_plan["max_deg"])
    n_slabs = (n_pair + slab - 1) // slab
    out_flat = jnp.zeros((Nq_out, n_comp, n_pair) if batched_comp else (Nq_out, n_pair),
                         dtype=X_R.dtype)

    def _slab_fft_body(i, acc):
        start = jnp.minimum(i * slab, n_pair - slab)
        x_s = jax.lax.dynamic_slice_in_dim(X_flat, start, slab, axis=-1)
        c_s = jax.lax.dynamic_slice_in_dim(code_flat, start, slab, axis=-1)
        b_s = _fold_box_flat_slab(x_s, c_s, slot_c, slot_w, max_deg, batched_comp)
        b_s = b_s.reshape((S0, S1, S2, n_comp, slab) if batched_comp else (S0, S1, S2, slab))
        q_s = pair_ws_box_fft_grid(
            b_s, grid_plan, q_start=q_start, q_count=q_count,
            aligned_start=aligned_start)
        idx = (0, 0, start) if batched_comp else (0, start)
        return jax.lax.dynamic_update_slice(acc, q_s, idx)

    res = jax.lax.fori_loop(0, n_slabs, _slab_fft_body, out_flat)
    return keep(res.reshape((Nq_out,) + tail))
