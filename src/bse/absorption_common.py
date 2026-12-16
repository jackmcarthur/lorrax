"""Shared utilities for BSE absorption-spectrum post-processors.

``absorption_haydock`` (continued-fraction recursion, no eigenvectors)
consumes these.

Common needs:
  - read BGW-format eigenvectors.h5 (our writer matches this spec)
  - read dipole.h5 written by psp.get_dipole_mtxels
  - slice the (nb, nb) dipole window down to the BSE (nc, nv) sub-block
  - Lorentzian broaden
  - Kramers-Kronig
  - write BGW-style 4-column ``absorption_b{1,2,3}.dat``
  - write BerkeleyGW's ``eigenvalues.dat`` / ``eigenvalues_b{1,2,3}.dat``
    (``bse_jax`` writes every root there)
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import h5py
import numpy as np

from common.log import get_logger
from common.units import RYD_TO_EV

log = get_logger(__name__)

#: Ry -> eV, from ``common.units`` — the one place the number lives.  Kept
#: under this module's historical name because both absorption drivers import
#: ``absorption_common.RYD2EV``.
RYD2EV = RYD_TO_EV


@lru_cache(maxsize=32)
def _dipole_block_program(sharding, d_sharding, out_sharding, pair_axis: bool, paired: bool, size: int):
    """Cached block dipole contraction with traced start offset ``i0``."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    idx_sh = NamedSharding(sharding.mesh, P()) if isinstance(sharding, NamedSharding) else None

    def contract(A, d, i0):
        A = jax.lax.dynamic_slice_in_dim(A, i0, size, axis=0)
        if not pair_axis:
            return exciton_dipole_projections(A, d)
        return exciton_dipole_projections(A[:, 0], d, Y=A[:, 1] if paired else None)

    return jax.jit(contract, in_shardings=(sharding, d_sharding, idx_sh),
                   out_shardings=out_sharding)


@lru_cache(maxsize=32)
def _dipole_head_program(sharding, d_sharding, out_sharding, pair_axis: bool, paired: bool, n_states: int):
    """Cached single-shot dipole contraction for ``A[:n_states]`` (no offset transfer)."""
    import jax

    def contract(A, d):
        if int(A.shape[0]) != n_states:
            A = A[:n_states]
        if not pair_axis:
            return exciton_dipole_projections(A, d)
        return exciton_dipole_projections(A[:, 0], d, Y=A[:, 1] if paired else None)

    return jax.jit(contract, in_shardings=(sharding, d_sharding),
                   out_shardings=out_sharding)


_DE_CV_ZERO_TOL = 1e-12


@lru_cache(maxsize=16)
def _divide_velocity_program(out_sharding):
    """Cached ``velocity / delta[None]`` on the dipole's CV-sharded layout (zero-gap safe)."""
    import jax
    import jax.numpy as jnp

    def divide(velocity, delta):
        d = delta[None]
        ok = jnp.abs(d) > _DE_CV_ZERO_TOL
        return jnp.where(ok, velocity / jnp.where(ok, d, 1.0), 0.0)

    return jax.jit(divide, out_shardings=out_sharding)


@lru_cache(maxsize=16)
def _window_transitions_program(mesh, nc: int, nv: int):
    """Cached transition-energy difference matrix with live mask."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    def transitions(ec, ev):
        d = ec[:, :, None] - ev[:, None, :]
        live = ((jnp.arange(d.shape[1])[None, :, None] < nc)
                & (jnp.arange(d.shape[2])[None, None, :] < nv))
        return jnp.where(live, d.real, jnp.inf)

    return jax.jit(transitions, out_shardings=NamedSharding(mesh, P(None, "x", "y")))


@lru_cache(maxsize=16)
def _pad_dipole_bse_program(out_sharding, pad_c: int, pad_v: int):
    """Cached (3, nk, nc, nv) -> (3, nc_pad, nv_pad, nk) transpose + zero pad."""
    import jax
    import jax.numpy as jnp

    def pad_bse(d):
        t = d.transpose(0, 2, 3, 1)
        if pad_c == 0 and pad_v == 0:
            return t
        return jnp.pad(t, ((0, 0), (0, pad_c), (0, pad_v), (0, 0)))

    return jax.jit(pad_bse, out_shardings=out_sharding)


def exciton_dipole_projections(A, d_alpha, Y=None):
    """⟨0|r̂_α|S⟩ — THE contraction of a BSE eigenvector against the dipole.

    THIS IS THE SINGLE SITE.  Every absorption driver that owns explicit
    eigenvectors calls this and nothing else, because the tree has already
    paid once for two drivers spelling this contraction differently
    (``KNOWN_FAILURES.md``, "THE TWO ABSORPTION DRIVERS DISAGREE ON A
    CONJUGATION").  The conjugate sits on the DIPOLE, not on ``A``.

    DERIVATION, from the spectral representation and this tree's own
    storage conventions — not from BerkeleyGW habit:

      * The exciton state is ``|S⟩ = Σ_t A^S_t â†_ck â_vk |0⟩`` over
        transitions ``t = (c, v, k)``.  That ``A`` is the amplitude in
        THAT basis is fixed by LORRAX's own kernel, not assumed: the
        exchange term is assembled as ``K^x = M V M†`` with
        ``M_t = conj(ψ_c) ψ_v`` (the stack matvec's V-term, and the
        direct term ``K^d_{tt'} = −Σ conj(ψ_c[k]) ψ_c'[k'] W
        ψ_v[k] conj(ψ_v'[k'])`` documented at ``bse_nontda.py:169``).
        Both are the standard ``⟨t|H|t'⟩`` with the CONDUCTION index on
        the bra, so the operator the solvers diagonalise is H itself and
        not its complex conjugate, and ``A`` is the amplitude and not its
        conjugate.
      * ``slice_dipole_to_bse_window`` returns
        ``d_t = ⟨ck|v̂_α|vk⟩ / ΔE`` — conduction on the BRA (the producer's
        own convention, ``dipole_cart[α,k,m,n] = ⟨mk|v̂_α|nk⟩``).
      * Therefore
        ``⟨0|r̂_α|S⟩ = Σ_t A^S_t ⟨0|r̂_α â†_c â_v|0⟩ = Σ_t A^S_t ⟨vk|r̂_α|ck⟩
                     = Σ_t A^S_t · conj(d^α_t)``.

    Two independent witnesses agree with that line, and they are the
    reason this is a verdict rather than a preference:

      * BerkeleyGW does the identical contraction —
        ``BSE/diag.f90:711`` is ``dipoles_r = Σ u_r · MYCONJG(s1)``, and
        ``Common/mtxel_optical.f90``'s ``mtxel_m``/``mtxel_v`` build
        ``s0(ic,iv) = ⟨ic,k|…|iv,k⟩ / ΔE``, the same index order as ours.
      * The Haydock route needs no eigenvector convention at all: it
        evaluates ``⟨d|(z−H)⁻¹|d⟩``, whose spectral weights are
        ``|⟨S|d⟩|² = |Σ_t conj(A_t) d_t|²`` — the modulus of the
        expression above.  A sum-over-states spectrum built any other way
        does not reproduce the resolvent, which is what
        ``tests/test_absorption_conjugation.py`` measures.

    Note the phase convention: ``Σ_t A_t conj(d_t)`` and
    ``Σ_t conj(A_t) d_t`` have the SAME modulus (they are complex
    conjugates), so ε₂ cannot tell them apart — but the BGW-format
    ``eigenvalues_b*.dat`` writes ``Re`` and ``Im`` in separate columns,
    so the tree emits the BGW-side spelling.  What is NOT a phase choice,
    and is the defect this function closes, is contracting ``A`` with a
    bare ``d``: ``Σ_t A_t d_t`` is a different number in modulus too,
    measured at up to 6.8× per element on the committed fixtures.

    THE FULL (NON-TDA) EQUATION.  ``full_bse = true`` returns the paired
    ``(X, Y)`` of ``[[A, B], [-B*, -A*]] (X, Y) = Ω (X, Y)``, normalised
    ``X†X − Y†Y = 1`` (``bse_nontda``).  The coupling block's exchange term
    is ``K^x_B = M V M^T`` (``bse_stack_matvec``, the bare vertex on the
    encode leg), so ``Y`` multiplies the CONJUGATE pair density: the
    transition density of ``|S⟩`` is ``Σ_t (X_t ρ_t + Y_t ρ_t*)`` with
    ``ρ_t = ψ_c conj(ψ_v)``.  With ``⟨vk|r̂|ck⟩ = i conj(d_t)`` and
    ``⟨ck|r̂|vk⟩ = −i d_t``,

        ``⟨0|r̂_α|S⟩ = i [ Σ_t X^S_t conj(d^α_t) − Σ_t Y^S_t d^α_t ]``,

    and this function returns the bracket (the TDA's phase convention, so
    ``Y = 0`` reproduces the TDA bit for bit).  The second term is the first
    with the de-excitation's dipole ``−conj(d)``, BerkeleyGW's
    ``s_(c→v) = −conj(s_(v→c))`` (``BSE/diag.f90:722-731``); its sign is what
    the f-sum rule tests (``tests/test_bse_full_dipoles_cpu.py``): with the
    local-field kernel alone and time reversal,
    ``Σ_S Ω_S |⟨0|r̂|S⟩|² = Σ_t ΔE_t |d_t|²`` holds for this sign and fails
    for the other.  The left eigenvector is ``(X, −Y)`` (the σ_z metric), so
    left and right dipoles coincide and the oscillator strength is the
    modulus squared, as under the TDA.

    Parameters
    ----------
    A : (N, *T) complex
        Eigenvectors (the resonant ``X`` of a paired solve).  Leading axis
        is the state; the trailing axes are the transition block in
        whatever order the caller holds it.
    d_alpha : (3, *T) complex
        Dipole ``d^α_t``, with the SAME trailing transition axes as ``A``
        (the two drivers hold them in different orders — ``(nk, nc, nv)``
        and ``(nc, nv, nk)`` — and this function is layout-agnostic
        precisely so neither has to reshape at the call site).
    Y : (N, *T) complex, optional
        The coupling half of a full-BSE eigenvector, on ``A``'s axes.
        ``None`` (the TDA) drops the second term.

    Returns
    -------
    (N, 3) complex128 — ⟨0|r̂_α|S⟩ per state, per polarisation, up to the
    common factor ``i`` (``manual/docs/drivers/bse/theory.md`` Eq. 5.2).

    DISTRIBUTED OPERANDS.  When ``A`` or ``d_alpha`` is a ``jax.Array`` (the
    solver's eigenvectors, sharded over the transition axes) the same
    contraction runs as one ``tensordot`` over the trailing axes: each rank
    contracts its own (c, v, k) tile and one all-reduce of the (N, 3) result
    follows.  Nothing is gathered, and the result stays a ``jax.Array``.
    """
    distributed = any(_is_jax_array(a) for a in (A, d_alpha, Y))
    if not distributed:
        A = np.asarray(A)
        d_alpha = np.asarray(d_alpha)
        Y = None if Y is None else np.asarray(Y)
    if A.shape[1:] != d_alpha.shape[1:]:
        raise ValueError(
            f"eigenvector transition axes {A.shape[1:]} do not match the "
            f"dipole's {d_alpha.shape[1:]}.  Both must be indexed over the "
            f"same (c, v, k) block in the same order; a transpose here is a "
            f"silently wrong oscillator strength, not a broadcast.")
    if Y is not None and Y.shape != A.shape:
        raise ValueError(
            f"coupling half Y {Y.shape} does not match the resonant half "
            f"X {A.shape}: both halves of a paired eigenvector share one "
            f"transition block")
    if distributed:
        import jax.numpy as jnp
        axes = tuple(range(1, A.ndim))
        out = jnp.tensordot(A, jnp.conj(d_alpha), axes=(axes, axes))
        if Y is not None:
            out = out - jnp.tensordot(Y, d_alpha, axes=(axes, axes))
        return out.astype(jnp.complex128)
    n_state = A.shape[0]
    n_trans = int(np.prod(A.shape[1:])) if A.ndim > 1 else 1
    d_flat = d_alpha.reshape(d_alpha.shape[0], n_trans)
    out = A.reshape(n_state, n_trans) @ np.conj(d_flat).T
    if Y is not None:
        out = out - Y.reshape(n_state, n_trans) @ d_flat.T
    return out.astype(np.complex128)


def _is_jax_array(x) -> bool:
    """A ``jax.Array`` (or tracer), without importing jax for NumPy callers."""
    return type(x).__module__.split(".")[0] in ("jax", "jaxlib")


#: Share of TOTAL per-device memory one block of eigenvector rows may occupy
#: while :func:`exciton_dipoles_distributed` contracts it.  Total, not free
#: memory: a block width read off ambient free memory changes run to run.
_DIPOLE_BLOCK_BUDGET_FRAC = 0.05


def exciton_dipoles_distributed(eigenvectors, d_block, n_states: int):
    """⟨0|r̂_α|S⟩ for the first ``n_states`` rows of the solver's eigenvectors.

    ``eigenvectors`` : ``(N, 1, nc_pad, nv_pad, nk)`` (TDA, as the BSE solves
    return them), ``(N, 2, nc_pad, nv_pad, nk)`` (the full BSE's paired
    ``(X, Y)``, ``X†X − Y†Y = 1``) or ``(N, nc_pad, nv_pad, nk)``, a
    ``jax.Array`` on the solve mesh.  ``d_block`` : ``(3, nc_pad, nv_pad,
    nk)``, the ``build_dipole_vector_bse`` layout on the same transition axes
    (pad rows are zero in both, so they add nothing).  A paired vector takes
    both halves, ``Σ_t X_t conj(d_t) − Σ_t Y_t d_t``
    (:func:`exciton_dipole_projections`).

    The contraction is :func:`exciton_dipole_projections` applied to blocks of
    states, a batched GEMM on each rank's (c, v, k) tile plus one (block, 3)
    all-reduce per block, so no rank ever holds another rank's eigenvector
    tile.  The block width comes from the per-device memory budget
    (``_DIPOLE_BLOCK_BUDGET_FRAC`` of total device memory over the local bytes
    of one state), the existing BSE path's sizing rule.  Every process must
    call this (the slices and the reduction are global computations); every
    process returns the same host ``(n_states, 3)`` complex128 array.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    from common.collectives import gather_to_host
    from common.gpu_utils import device_budget_bytes

    pair_axis = eigenvectors.ndim == 5
    paired = pair_axis and int(eigenvectors.shape[1]) == 2
    if pair_axis and int(eigenvectors.shape[1]) not in (1, 2):
        raise ValueError(
            f"eigenvectors {tuple(eigenvectors.shape)}: the pair axis holds X "
            f"(TDA, 1) or (X, Y) (full BSE, 2)")
    n_states = int(n_states)
    sharding = eigenvectors.sharding
    local = sharding.shard_shape(eigenvectors.shape)
    per_state = 16 * int(np.prod(local[1:]))
    budget = device_budget_bytes() * _DIPOLE_BLOCK_BUDGET_FRAC
    block = int(min(max(n_states, 1), max(1, budget // per_state)))
    if isinstance(sharding, NamedSharding):
        # The dipole takes the eigenvectors' transition layout, so each rank
        # contracts the (c, v, k) tile it already holds.
        spec = tuple(sharding.spec) + (None,) * (
            eigenvectors.ndim - len(sharding.spec))
        d_sharding = NamedSharding(sharding.mesh, P(None, *spec[-3:]))
        out_sharding = NamedSharding(sharding.mesh, P())
    else:
        d_sharding = out_sharding = sharding

    is_named = isinstance(sharding, NamedSharding)
    if is_named:
        from common.collectives import device_put_process_local
        if not (isinstance(d_block, jax.Array)
                and isinstance(getattr(d_block, "sharding", None), NamedSharding)):
            d_block = device_put_process_local(np.asarray(d_block), d_sharding)
    else:
        d_block = jnp.asarray(d_block)
    if n_states == 0:
        return np.zeros((0, int(d_block.shape[0])), np.complex128)
    if n_states <= block:
        prog = _dipole_head_program(sharding, d_sharding, out_sharding, pair_axis, paired, n_states)
        return np.asarray(gather_to_host(prog(eigenvectors, d_block)), dtype=np.complex128)
    out = np.zeros((n_states, int(d_block.shape[0])), np.complex128)
    for i0 in range(0, n_states, block):
        size = min(block, n_states - i0)
        prog = _dipole_block_program(sharding, d_sharding, out_sharding, pair_axis, paired, size)
        idx = (device_put_process_local(np.asarray(i0, np.int32), out_sharding)
               if is_named else np.int32(i0))
        out[i0:i0 + size] = gather_to_host(prog(eigenvectors, d_block, idx))
    return out


def eps2_from_exciton_dipoles(omegas_Ry, energies_Ry, dipoles, eta_Ry,
                              V_cell, n_k, n_spin, n_spinor):
    """Sum-over-states ε₂(ω), ``(n_omega, 3)``, from saved per-state dipoles.

    ``ε₂^α(ω) = 16π²/(V·N_k·n_spin·n_spinor) · Σ_S |⟨0|r̂_α|S⟩|² L_η(ω − E_S)``
    with the Lorentzian of :func:`lorentzian_broaden`: the prefactor and the
    broadening ``absorption_haydock`` uses, so over the states it includes this
    is the Haydock resolvent's spectrum state by state.  States above the last
    one saved are absent: below ``E_N`` their tails add at most
    ``pref · W_missing · L_η(E_N − ω)``.
    """
    pref = 16.0 * np.pi ** 2 / (V_cell * n_k * n_spin * n_spinor)
    weights = np.abs(np.asarray(dipoles)) ** 2
    return pref * lorentzian_broaden(omegas_Ry, np.asarray(energies_Ry),
                                     weights, eta_Ry)


def load_exciton_dipoles_h5(path: str | Path):
    """Eigenvalues (Ry) and per-state dipoles ``(N, 3)`` from eigenvectors.h5.

    Reads ``exciton_data/dipoles`` (a LORRAX extension of the BGW file,
    ``bse/eigenvectors.h5.spec``) without touching the eigenvectors.
    """
    from file_io.commit_state import open_h5_settled
    with open_h5_settled(str(path), "r") as f:
        if "dipoles" not in f["exciton_data"]:
            raise KeyError(
                f"{path!s} has no exciton_data/dipoles: it was written without "
                f"dipole_file (bse.bse_jax), or by BerkeleyGW")
        eig_eV = np.asarray(f["exciton_data/eigenvalues"][()], dtype=np.float64)
        raw = np.asarray(f["exciton_data/dipoles"][0])        # (N, 3, 2)
    return eig_eV / RYD2EV, raw[..., 0] + 1j * raw[..., 1]


def _resolve_state_slice(
    n_total: int,
    state_slice: slice | tuple[int, int] | None,
) -> tuple[int, int]:
    """Normalize ``state_slice`` into half-open ``(s0, s1)`` inside ``[0, n_total]``."""
    n = int(n_total)
    if state_slice is None:
        return 0, n
    if isinstance(state_slice, slice):
        s0, s1, step = state_slice.indices(n)
        if step != 1:
            raise ValueError(
                f"load_eigenvectors_h5: non-unit state_slice step={step} unsupported")
        return int(s0), int(s1)
    if isinstance(state_slice, tuple) and len(state_slice) == 2:
        s0, s1 = int(state_slice[0]), int(state_slice[1])
        if s0 < 0 or s1 < s0 or s1 > n:
            raise ValueError(
                f"load_eigenvectors_h5: state_slice=({s0}, {s1}) outside [0, {n}]")
        return s0, s1
    raise TypeError(
        "load_eigenvectors_h5: state_slice must be None, slice, or (start, stop) tuple; "
        f"got {type(state_slice).__name__}")


def _read_eigenvectors_meta_from_handle(f, path: str | Path):
    """Read & validate eigenvectors.h5 header/shape before touching eigenvector bytes."""
    use_tda = bool(int(f["exciton_header/params/use_tda"][()]))
    if not use_tda:
        raise NotImplementedError(
            f"{path!s} is a NON-TDA eigenvector file (use_tda = 0): this "
            f"reader returns the resonant amplitudes X alone, which its "
            f"consumers (TD-aGW, dump_window_dipoles) contract as TDA "
            f"states.  For a full-BSE solve that is wrong by the whole "
            f"anti-resonant channel: the oscillator strength is "
            f"|Σ_t X^S_t conj(d_t) − Σ_t Y^S_t d_t|² (the de-excitation's "
            f"dipole is −conj(d), BerkeleyGW BSE/diag.f90:722-731).  The "
            f"file's exciton_data/dipoles holds exactly that "
            f"(load_exciton_dipoles_h5); for X-amplitude consumers solve with "
            f"full_bse = false.")
    eigvals_eV = np.asarray(f["exciton_data/eigenvalues"][:], dtype=np.float64)
    evec_shape = tuple(int(s) for s in f["exciton_data/eigenvectors"].shape)
    spin_kernel = int(f["exciton_header/params/spin_kernel"][()])
    params = {
        "nc": int(f["exciton_header/params/nc"][()]),
        "nv": int(f["exciton_header/params/nv"][()]),
        "ns": int(f["exciton_header/params/ns"][()]),
        "nspinor": 2 if spin_kernel == 3 else 1,
        "spin_kernel": spin_kernel,
        "nk": int(f["exciton_header/kpoints/nk"][()]),
        "kpts": np.asarray(f["exciton_header/kpoints/kpts"][:]),
    }
    nQ = evec_shape[0]
    ns = params["ns"]
    if nQ != 1 or ns != 1:
        raise NotImplementedError(
            f"Only nQ=ns=1 supported (got nQ={nQ}, ns={ns})")
    return eigvals_eV, evec_shape, params


def _raw_reim_to_complex_vflip(raw_reim: np.ndarray) -> np.ndarray:
    """Zero-copy view ``(..., 2) float64`` as ``complex128`` with BGW valence flip."""
    c_buf = np.ascontiguousarray(raw_reim, dtype=np.float64)
    return c_buf.view(np.complex128)[..., 0][..., ::-1]


@lru_cache(maxsize=8)
def _evec_sharded_vflip_fns(mesh, ps4: tuple):
    """Cached device ``(re, im) -> complex128`` + valence-flip programs on ``(mesh, ps4)``."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import NamedSharding, PartitionSpec as P

    out_sh = NamedSharding(mesh, P(*ps4))
    raw_sh = NamedSharding(mesh, P(None, ps4[0], ps4[1], ps4[2], ps4[3], None, None))
    rep_sh = NamedSharding(mesh, P())

    def _convert_vflip(raw):
        c = lax.complex(raw[0, :, :, :, :, 0, 0], raw[0, :, :, :, :, 0, 1])
        return jnp.flip(c, axis=3)

    def _convert_vflip_insert(dst, raw, si_i, ki_i, ci_i, vi_i):
        c = lax.complex(raw[0, :, :, :, :, 0, 0], raw[0, :, :, :, :, 0, 1])
        c = jnp.flip(c, axis=3)
        return lax.dynamic_update_slice(dst, c, (si_i, ki_i, ci_i, vi_i))

    convert_fn = jax.jit(_convert_vflip, in_shardings=(raw_sh,), out_shardings=out_sh)
    insert_fn = jax.jit(
        _convert_vflip_insert,
        donate_argnums=(0,),
        in_shardings=(out_sh, raw_sh, rep_sh, rep_sh, rep_sh, rep_sh),
        out_shardings=out_sh,
    )
    return convert_fn, insert_fn


def _read_eigenvectors_sharded_slabio(
    path_str: str,
    *,
    s0: int,
    n_sel: int,
    nk: int,
    nc: int,
    nv: int,
    mesh,
    partition_spec,
    chunk_bytes: int | None = None,
):
    """Stream BGW eigenvectors directly into a sharded ``jax.Array`` via ``SlabIO`` (zero ``A_host``)."""
    import math
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from file_io._slab_io_ffi import prechecked_ro_open
    from file_io.slab_io import SlabIO, adaptive_chunk_bytes

    ps_raw = tuple(partition_spec)
    if len(ps_raw) > 4:
        raise ValueError(
            f"load_eigenvectors_h5: partition_spec has {len(ps_raw)} dims, "
            "expected <= 4 for (N, nk, nc, nv)"
        )
    ps4 = ps_raw + (None,) * (4 - len(ps_raw))
    ps7 = P(None, ps4[0], ps4[1], ps4[2], ps4[3], None, None)
    out_sh = NamedSharding(mesh, P(*ps4))

    def _axis_div(entry) -> int:
        if entry is None:
            return 1
        if isinstance(entry, str):
            return int(mesh.shape[entry])
        return int(math.prod(int(mesh.shape[a]) for a in entry))

    d_s, d_k, d_c, d_v = (_axis_div(e) for e in ps4)
    for ax_name, dim, div in (
        ("n_sel", n_sel, d_s), ("nk", nk, d_k), ("nc", nc, d_c), ("nv", nv, d_v),
    ):
        if dim % div != 0:
            raise ValueError(
                f"load_eigenvectors_h5: dimension {ax_name}={dim} is not divisible by "
                f"mesh shard divisor {div} for partition_spec={partition_spec!r}"
            )

    if n_sel == 0:
        return jax.jit(
            lambda: jnp.zeros((0, nk, nc, nv), dtype=jnp.complex128),
            out_shardings=out_sh,
        )()

    p_used = max(1, d_s * d_k * d_c * d_v)
    nranks = max(1, int(mesh.size))
    total_local_bytes = (n_sel * nk * nc * nv * 16) // p_used
    b_s = (d_s * nk * nc * nv * 16) // p_used
    decision = adaptive_chunk_bytes(
        op="read",
        local_bytes=total_local_bytes,
        row_bytes=b_s,
        nranks=nranks,
        hard_cap=chunk_bytes,
    )
    eff_chunk = decision.chunk_bytes

    if not decision.descend_inner_axis:
        s_step = min(n_sel, max(1, eff_chunk // max(1, b_s)) * d_s)
        k_step, c_step, v_step = nk, nc, nv
    else:
        b_k = (d_s * d_k * nc * nv * 16) // p_used
        b_c = (d_s * d_k * d_c * nv * 16) // p_used
        b_v = (d_s * d_k * d_c * d_v * 16) // p_used
        if b_k <= eff_chunk:
            s_step = d_s
            k_step = min(nk, max(1, eff_chunk // max(1, b_k)) * d_k)
            c_step, v_step = nc, nv
        elif b_c <= eff_chunk:
            s_step, k_step = d_s, d_k
            c_step = min(nc, max(1, eff_chunk // max(1, b_c)) * d_c)
            v_step = nv
        else:
            s_step, k_step, c_step = d_s, d_k, d_c
            v_step = min(nv, max(1, eff_chunk // max(1, b_v)) * d_v)

    convert_fn, insert_fn = _evec_sharded_vflip_fns(mesh, ps4)
    single_chunk = (s_step == n_sel and k_step == nk and c_step == nc and v_step == nv)

    with prechecked_ro_open(path_str), SlabIO(path_str, mode="r", mesh=mesh) as io:
        if single_chunk:
            raw_dev = io.read_slab(
                "exciton_data/eigenvectors",
                shape=(1, n_sel, nk, nc, nv, 1, 2),
                offset=(0, s0, 0, 0, 0, 0, 0),
                dtype=np.float64,
                mesh=mesh,
                partition_spec=ps7,
                as_numpy=False,
            )
            try:
                return convert_fn(raw_dev)
            finally:
                if isinstance(raw_dev, jax.Array) and not raw_dev.is_deleted():
                    raw_dev.delete()

        A_dev = jax.jit(
            lambda: jnp.zeros((n_sel, nk, nc, nv), dtype=jnp.complex128),
            out_shardings=out_sh,
        )()
        try:
            for si in range(0, n_sel, s_step):
                si1 = min(si + s_step, n_sel)
                for ki in range(0, nk, k_step):
                    ki1 = min(ki + k_step, nk)
                    for ci in range(0, nc, c_step):
                        ci1 = min(ci + c_step, nc)
                        for vi in range(0, nv, v_step):
                            vi1 = min(vi + v_step, nv)
                            raw_dev = io.read_slab(
                                "exciton_data/eigenvectors",
                                shape=(1, si1 - si, ki1 - ki, ci1 - ci, vi1 - vi, 1, 2),
                                offset=(0, s0 + si, ki, ci, vi, 0, 0),
                                dtype=np.float64,
                                mesh=mesh,
                                partition_spec=ps7,
                                as_numpy=False,
                            )
                            try:
                                A_dev = insert_fn(
                                    A_dev, raw_dev,
                                    np.int32(si), np.int32(ki), np.int32(ci), np.int32(nv - vi1),
                                )
                            finally:
                                if isinstance(raw_dev, jax.Array) and not raw_dev.is_deleted():
                                    raw_dev.delete()
        except BaseException:
            if isinstance(A_dev, jax.Array) and not A_dev.is_deleted():
                A_dev.delete()
            raise
    return A_dev


def _read_eigenvectors_host_chunked(
    path_str: str,
    *,
    s0: int,
    n_sel: int,
    nk: int,
    nc: int,
    nv: int,
    mesh=None,
    chunk_bytes: int | None = None,
    h5_handle=None,
) -> np.ndarray:
    """Read BGW eigenvectors in bounded chunks into a host ``complex128`` ndarray.

    On multi-process runs (``mesh`` with ``process_count() > 1`` and not emulated),
    ONLY rank 0 opens the file via ``open_h5_settled`` and broadcasts bounded chunks
    (``<= eff_chunk``) via :func:`common.collectives.broadcast_from_process` — zero
    all-rank MDS storm and zero replicated GPU HBM roundtrip through ``SlabIO``.
    """
    import contextlib
    from file_io.commit_state import open_h5_settled
    from file_io.slab_io import adaptive_chunk_bytes, descend_inner_axis_plan

    A = np.empty((n_sel, nk, nc, nv), dtype=np.complex128)
    if n_sel == 0:
        return A

    state_bytes = nk * nc * nv * 16
    multi_proc = False
    is_reader = True
    broadcast_fn = None
    if mesh is not None:
        from common.collectives import (
            broadcast_from_process,
            mesh_is_emulated,
            process_count,
            process_rank,
        )
        multi_proc = (process_count() > 1 and not mesh_is_emulated(mesh))
        is_reader = (not multi_proc) or (process_rank() == 0)
        broadcast_fn = broadcast_from_process

    nranks = max(1, int(mesh.size)) if mesh is not None else 1
    decision = adaptive_chunk_bytes(
        op="read",
        local_bytes=n_sel * state_bytes,
        row_bytes=state_bytes,
        nranks=nranks,
        hard_cap=chunk_bytes,
    )
    eff_chunk = decision.chunk_bytes

    def _deliver(chunk_arr: np.ndarray) -> np.ndarray:
        if multi_proc:
            return np.asarray(
                broadcast_fn(chunk_arr, src_rank=0, mesh=mesh),
                dtype=np.complex128,
            )
        return chunk_arr

    with contextlib.ExitStack() as stack:
        ds = None
        if is_reader:
            f = (
                h5_handle if h5_handle is not None
                else stack.enter_context(open_h5_settled(path_str, "r"))
            )
            ds = f["exciton_data/eigenvectors"]

        if not decision.descend_inner_axis:
            s_step = max(1, eff_chunk // max(1, state_bytes))
            for i0 in range(0, n_sel, s_step):
                i1 = min(i0 + s_step, n_sel)
                if is_reader:
                    chunk = _raw_reim_to_complex_vflip(
                        ds[0, s0 + i0:s0 + i1, :, :, :, 0, :]
                    )
                else:
                    chunk = np.empty((i1 - i0, nk, nc, nv), dtype=np.complex128)
                A[i0:i1] = _deliver(chunk)
        else:
            # Single eigenvector exceeds eff_chunk (e.g. >512 MiB fine-grid state):
            # descend cleanly into inner contiguous axis (nk -> nc -> nv) so peak
            # read buffer never exceeds eff_chunk.
            inner_ax, inner_step, _ = descend_inner_axis_plan(
                (1, nk, nc, nv), 16, eff_chunk, outer_axis=0, min_inner_axis=1)
            for i in range(n_sel):
                if inner_ax == 1:
                    for k0 in range(0, nk, inner_step):
                        k1 = min(k0 + inner_step, nk)
                        if is_reader:
                            chunk = _raw_reim_to_complex_vflip(
                                ds[0, s0 + i, k0:k1, :, :, 0, :]
                            )
                        else:
                            chunk = np.empty((k1 - k0, nc, nv), dtype=np.complex128)
                        A[i, k0:k1, :, :] = _deliver(chunk)
                elif inner_ax == 2:
                    for k_idx in range(nk):
                        for c0 in range(0, nc, inner_step):
                            c1 = min(c0 + inner_step, nc)
                            if is_reader:
                                chunk = _raw_reim_to_complex_vflip(
                                    ds[0, s0 + i, k_idx, c0:c1, :, 0, :]
                                )
                            else:
                                chunk = np.empty((c1 - c0, nv), dtype=np.complex128)
                            A[i, k_idx, c0:c1, :] = _deliver(chunk)
                else:
                    for k_idx in range(nk):
                        for c_idx in range(nc):
                            for v0 in range(0, nv, inner_step):
                                v1 = min(v0 + inner_step, nv)
                                if is_reader:
                                    chunk = _raw_reim_to_complex_vflip(
                                        ds[0, s0 + i, k_idx, c_idx, v0:v1, 0, :]
                                    )
                                else:
                                    chunk = np.empty((v1 - v0,), dtype=np.complex128)
                                A[i, k_idx, c_idx, nv - v1:nv - v0] = _deliver(chunk)
    return A


def load_eigenvectors_h5(
    path: str | Path,
    *,
    state_slice: slice | tuple[int, int] | None = None,
    chunk_bytes: int | None = None,
    mesh=None,
    partition_spec=None,
):
    """Load BGW-format eigenvectors.h5 (TDA, single Q, single spin assumed).

    Reads ``exciton_data/eigenvectors`` in adaptive bounded chunks (``<= 256 MiB``
    by default via :func:`file_io.slab_io.adaptive_chunk_bytes`, descending to
    inner ``nk``/``nc``/``nv`` strips whenever a single eigenvector exceeds the
    chunk cap) instead of materializing a monolithic ``float64`` copy alongside
    the output ``complex128`` array.  When ``mesh`` and ``partition_spec`` are
    supplied, chunks stream directly into a sharded ``jax.Array`` through
    :class:`file_io.slab_io.SlabIO` with on-device valence reversal and zero
    full-global ``A_host`` allocation.  When ``mesh`` is supplied without
    ``partition_spec``, rank 0 reads bounded chunks via ``open_h5_settled`` and
    broadcasts them to peers without a replicated GPU HBM roundtrip.

    Parameters
    ----------
    path : str or Path
        Path to ``eigenvectors.h5``.
    state_slice : slice or (start, stop), optional
        Restrict reading to a contiguous state range ``[start, stop)``.
    chunk_bytes : int, optional
        Hard ceiling in bytes for each read chunk (defaults to ``SlabIO``'s
        adaptive ``<= 256 MiB`` read policy).
    mesh : jax.sharding.Mesh, optional
        If provided, broadcasts header metadata from rank 0 on multi-rank runs
        and routes sharded reads through ``SlabIO`` (or rank-0 chunked broadcast
        when a replicated host ``np.ndarray`` is requested).
    partition_spec : jax.sharding.PartitionSpec, optional
        When provided alongside ``mesh``, returns ``A`` as a sharded
        ``jax.Array`` on ``(mesh, partition_spec)`` of shape ``(N_sel, nk, nc, nv)``
        without ever allocating a full-global host copy.

    Returns
    -------
    eigvals : (N_sel,) float64 — exciton energies in Ry.
    A       : (N_sel, nk, nc, nv) complex128 — eigenvectors in BSE basis.
    params  : dict with keys ``nc, nv, ns, nspinor, nk, kpts, spin_kernel``.

    Note: BGW convention ``ns`` is the spin index (=2 for collinear-spin,
    =1 for spinor or non-spin), distinct from ``nspinor`` (=2 for spinor,
    inferred here from ``spin_kernel == 3``).

    NON-TDA FILES ARE REFUSED, not silently truncated.  A non-TDA file
    (``use_tda = 0``) holds the resonant ``X`` in ``exciton_data/eigenvectors``
    and the coupling ``Y`` in ``eigenvectors_deexcitation`` (BerkeleyGW's
    layout, written by ``bse_window.write_eigenvectors_stream`` too); this
    reader only ever returned the first.  Reading a non-TDA file and
    contracting ``X`` alone gives the TDA answer for a non-TDA solve,
    which is wrong by the whole anti-resonant channel.  The full-BSE
    per-state dipoles, contracted from both halves, are the file's
    ``exciton_data/dipoles`` (:func:`load_exciton_dipoles_h5`).
    ``kpts`` is BerkeleyGW's ``(nk, 3)``.
    """
    from file_io.commit_state import open_h5_settled, rank0_read_payload

    path_str = str(path)
    if mesh is not None:
        def _read_meta():
            with open_h5_settled(path_str, "r") as f:
                return _read_eigenvectors_meta_from_handle(f, path)

        eigvals_eV, evec_shape, params = rank0_read_payload(
            path_str, stage="bse.load_eigenvectors_h5/meta",
            read=_read_meta, mesh=mesh,
        )
        n_total, nk, nc, nv = (
            evec_shape[1], evec_shape[2], evec_shape[3], evec_shape[4],
        )
        s0, s1 = _resolve_state_slice(n_total, state_slice)
        n_sel = s1 - s0
        eigvals_Ry = eigvals_eV[s0:s1] / RYD2EV
        if partition_spec is not None:
            A_dev = _read_eigenvectors_sharded_slabio(
                path_str,
                s0=s0, n_sel=n_sel, nk=nk, nc=nc, nv=nv,
                mesh=mesh, partition_spec=partition_spec,
                chunk_bytes=chunk_bytes,
            )
            return eigvals_Ry, A_dev, params
        A_host = _read_eigenvectors_host_chunked(
            path_str,
            s0=s0, n_sel=n_sel, nk=nk, nc=nc, nv=nv,
            mesh=mesh, chunk_bytes=chunk_bytes,
        )
        return eigvals_Ry, A_host, params

    with open_h5_settled(path_str, "r") as f:
        eigvals_eV, evec_shape, params = _read_eigenvectors_meta_from_handle(f, path)
        n_total, nk, nc, nv = (
            evec_shape[1], evec_shape[2], evec_shape[3], evec_shape[4],
        )
        s0, s1 = _resolve_state_slice(n_total, state_slice)
        n_sel = s1 - s0
        eigvals_Ry = eigvals_eV[s0:s1] / RYD2EV
        A = _read_eigenvectors_host_chunked(
            path_str,
            s0=s0, n_sel=n_sel, nk=nk, nc=nc, nv=nv,
            mesh=None, chunk_bytes=chunk_bytes, h5_handle=f,
        )
    return eigvals_Ry, A, params





#: The circular convention every helicity table states in its header: the
#: field defines the label (campaign-wide, 2026-10-16), not the exciton.
HELICITY_CONVENTION = (
    "σ+ is the field E(t) = E₀ (cos ωt, sin ωt, 0): x → y, counter-clockwise "
    "seen from +z",
    "D = ⟨0|r|S⟩ (exciton_data/dipoles); I± = |D_x ∓ i D_y|² / (2 N_k) in "
    "bohr² per unit cell",
    "η = (I+ − I−) / (I+ + I−): +1 is pure σ+, −1 pure σ−",
)


def inplane_helicity(dipoles, n_k):
    r"""Per-state circular absorption strengths in the plane, per unit cell.

    σ± is the field :math:`E(t) = E_0(\cos\omega t, \pm\sin\omega t, 0) =
    \mathrm{Re}[E_0\,\varepsilon_\pm e^{-i\omega t}]` with
    :math:`\varepsilon_\pm = (\hat x \pm i\hat y)/\sqrt 2` (σ+ rotates
    x → y, counter-clockwise seen from +z).  Absorption into |S⟩ goes as
    :math:`|\langle S|\varepsilon\cdot\hat r|0\rangle|^2 =
    |\varepsilon\cdot D^*|^2` with :math:`D = \langle 0|\hat r|S\rangle`:

    .. math::
        I_\pm = \frac{|D_x \mp i D_y|^2}{2 N_k},\qquad
        \eta = \frac{I_+ - I_-}{I_+ + I_-}.

    ``dipoles`` is :func:`exciton_dipole_projections`' ``(n_states, 3)``,
    which is ⟨0|r̂|S⟩ times the global −i of the velocity form
    (``d = ⟨c|v̂|v⟩/ΔE = i⟨c|r̂|v⟩``) on the native route and on the
    ``kgrid_fine`` route alike; no modulus sees that factor.  The
    ⟨S|r̂|0⟩ spelling (a conjugated D) swaps I+ and I−, so the convention
    lives in this function and nowhere else.  An exciton normalised over the
    N_k-point zone has |D|² ∝ N_k, so the division gives strengths per unit
    cell (bohr²), and I+ + I− is the in-plane |D|²/N_k.

    Returns ``(i_plus, i_minus, eta)``, each ``(n_states,)``; ``eta`` is NaN
    for a state with no in-plane strength.
    """
    d = np.asarray(dipoles, dtype=np.complex128)
    n_k = int(n_k)
    if d.ndim != 2 or d.shape[1] < 2 or n_k < 1:
        raise ValueError(
            f"inplane_helicity: want (n_states, 3) dipoles and n_k >= 1; got "
            f"shape {d.shape} and n_k = {n_k}")
    i_plus = np.abs(d[:, 0] - 1j * d[:, 1]) ** 2 / (2.0 * n_k)
    i_minus = np.abs(d[:, 0] + 1j * d[:, 1]) ** 2 / (2.0 * n_k)
    total = i_plus + i_minus
    eta = np.full(total.shape, np.nan)
    np.divide(i_plus - i_minus, total, out=eta, where=total > 0.0)
    return i_plus, i_minus, eta


def helicity_table_lines(energies_ev, dipoles, n_k):
    """The ``bse_jax helicity_table`` report block, one row per state.

    The convention (:data:`HELICITY_CONVENTION`) and ``N_k`` head the
    table; the rows are :func:`inplane_helicity` of ``dipoles`` beside each
    state's energy (eV), named ``S001…`` as in the exciton-spectrum table.
    """
    i_plus, i_minus, eta = inplane_helicity(dipoles, n_k)
    energies_ev = np.asarray(energies_ev, dtype=np.float64)
    if energies_ev.shape != i_plus.shape:
        raise ValueError(
            f"helicity_table_lines: {energies_ev.shape[0]} energies for "
            f"{i_plus.shape[0]} dipoles")
    lines = [f"  {line}" for line in HELICITY_CONVENTION]
    lines += [f"  N_k = {int(n_k)}", "",
              "  state   energy (eV)    I+ (bohr²)     I− (bohr²)       η"]
    for index, (e, ip, im, h) in enumerate(
            zip(energies_ev, i_plus, i_minus, eta), start=1):
        lines.append(f"  S{index:03d}  {e:12.5f}  {ip:13.6e}  {im:13.6e}  "
                     + ("      n/a" if not np.isfinite(h) else f"{h:+9.4f}"))
    return lines


def require_dipole_not_short(attrs, nb_stored: int, band_hi: int, *,
                             dipole_path) -> None:
    """Refuse a ``dipole.h5`` that stops below the BSE window's top band.

    ``band_hi`` is the window's top (absolute, 0-based, exclusive); the file
    holds bands up to its ``band_max`` stamp, else ``nb_stored``.  A short
    file would leave the transitions above its top with no dipole: zero
    oscillator strength, and no message.
    """
    from file_io.dipole import DIPOLE_BAND_MAX_ATTR, DIPOLE_BAND_MIN_ATTR
    lo = int(np.asarray(attrs.get(DIPOLE_BAND_MIN_ATTR, 0)).reshape(-1)[0])
    hi = int(np.asarray(attrs.get(DIPOLE_BAND_MAX_ATTR,
                                  lo + int(nb_stored))).reshape(-1)[0])
    if int(band_hi) > hi:
        raise ValueError(
            f"GATE dipole_bands_short: {dipole_path!s} holds bands up to "
            f"{hi}; want at least {int(band_hi)}, the top of the BSE window; "
            f"why: the transitions to bands {hi + 1}-{int(band_hi)} would get "
            f"no dipole and zero oscillator strength; fix: regenerate it with "
            f"python -m psp.get_dipole_mtxels and nval/ncond/number_bands "
            f"reaching band {int(band_hi)}.")


def slice_dipole_to_bse_window(dipole_cart, deltaE, n_occ, n_val, n_cond):
    """Slice ``(nb_rows, nb)`` dipole tables → BSE ``(nc, nv)`` sub-block.

    Convention: ``dipole_cart[α, k, m, n] = ⟨mk|v̂_α|nk⟩``.
    For the dipole oscillator we need ⟨ck|v̂|vk⟩ ⇒ m=c, n=v.  Rectangular
    Hermitian tables with ``n_occ <= nb_rows < n_occ + n_cond`` reconstruct
    ``v_{cv} = conj(v_{vc})`` from the stored ``(v, c)`` block.

    Returns
    -------
    d_alpha : (3, nk, nc, nv) complex — d^α_{cvk} = ⟨c|v̂|v⟩ / ΔE   (r-form).
    de_cv   : (nk, nc, nv) float      — E_c - E_v (Ry, > 0).
    """
    from file_io.dipole import require_dipole_bands
    val_lo = n_occ - n_val
    cond_hi = n_occ + n_cond
    nb_rows = int(dipole_cart.shape[-2])
    nb_cols = int(dipole_cart.shape[-1])
    require_dipole_not_short({}, nb_cols, cond_hi,
                             dipole_path="dipole_cart")
    require_dipole_bands({}, nb_cols, val_lo, cond_hi,
                         dipole_path="dipole_cart", where="BSE window")
    if nb_rows >= cond_hi:
        v_cv = dipole_cart[:, :, n_occ:cond_hi, val_lo:n_occ]   # (3, nk, nc, nv)
    elif nb_rows >= n_occ:
        v_cv = dipole_cart[:, :, val_lo:n_occ, n_occ:cond_hi].swapaxes(-1, -2).conj()
    else:
        raise ValueError(
            f"GATE dipole_band_window: rectangular dipole_cart has {nb_rows} "
            f"rows < n_occ={n_occ}; cannot form BSE ({n_occ}:{cond_hi}, "
            f"{val_lo}:{n_occ}) block.")
    de_rows = int(deltaE.shape[-2])
    if de_rows >= cond_hi:
        de_cv = deltaE[:, n_occ:cond_hi, val_lo:n_occ]          # (nk, nc, nv)
    elif de_rows >= n_occ:
        de_cv = -deltaE[:, val_lo:n_occ, n_occ:cond_hi].swapaxes(-1, -2)
    else:
        raise ValueError(
            f"GATE dipole_band_window: rectangular deltaE has {de_rows} rows "
            f"< n_occ={n_occ}; cannot form BSE ({n_occ}:{cond_hi}, "
            f"{val_lo}:{n_occ}) energy differences.")
    de_b = de_cv[None]
    ok = np.abs(de_b) > _DE_CV_ZERO_TOL
    d_alpha = np.where(ok, v_cv / np.where(ok, de_b, 1.0), 0.0)
    return d_alpha, de_cv


def _deck_wfn_fingerprint(wfn_path, *, wfn=None):
    """``wfn_fingerprint`` of the deck WFN (header and bounded samples)."""
    from common.parallel_transport import wfn_fingerprint
    if wfn is not None:
        return wfn_fingerprint(wfn)
    from wfn_loader import WfnLoader
    with WfnLoader(str(wfn_path)) as _wfn:
        return wfn_fingerprint(_wfn)


@lru_cache(maxsize=16)
def _onebody_dipole_delta_program(mesh_xy, nr: int, nc: int, from_energies: bool):
    """Selected E_row - E_col with inert carrier slots for ``onebody.h5`` ``/dipole``."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    def _delta(a, b):
        d = a[:, :, None] - b[:, None, :] if from_energies else a
        live = ((jnp.arange(d.shape[1])[None, :, None] < nr)
                & (jnp.arange(d.shape[2])[None, None, :] < nc))
        return jnp.where(live, d, jnp.inf)

    return jax.jit(_delta, out_shardings=NamedSharding(mesh_xy, P(None, "x", "y")))


@lru_cache(maxsize=16)
def _onebody_conj_transpose_yx_to_xy_program(mesh_xy):
    """Zero-collective Hermitian transpose ``P(None, None, 'y', 'x') -> P(None, None, 'x', 'y')``."""
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import PartitionSpec as P

    def _local(v_yx):
        return jnp.conj(jnp.swapaxes(v_yx, -1, -2))

    return jax.jit(shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=P(None, None, "y", "x"),
        out_specs=P(None, None, "x", "y"),
        check_vma=False,
    ))


def _dipole_pair_ints(value) -> tuple[int, int]:
    arr = np.asarray(value)
    if arr.shape != (2,) or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("dipole band ranges and carriers must be pairs of integers")
    return (int(arr[0]), int(arr[1]))


def read_dipole_metadata_compat(path, *, mesh=None) -> dict:
    """Read dipole provenance and coverage attrs from ``onebody.h5`` (``/dipole``) or legacy ``dipole.h5``."""
    from file_io.commit_state import open_h5_settled, rank0_read_payload
    from file_io.dipole import require_dipole_format
    from file_io.onebody import open_onebody_group

    def _read():
        with open_h5_settled(str(path), "r") as f:
            grp, _ = open_onebody_group(f, "dipole")
            attrs = dict(grp.attrs)
            sh = tuple(int(s) for s in grp["dipole_cart"].shape)
            attrs["stored_band_rows"] = int(sh[-2])
            attrs["stored_bands"] = int(sh[-1])
        require_dipole_format(attrs, dipole_path=path)
        return attrs

    return rank0_read_payload(
        str(path), stage="bse.read_dipole_metadata", read=_read, mesh=mesh,
    )


def load_dipole_h5_compat(
    path: str | Path,
    *,
    wfn_path,
    mesh_xy,
    band_rows=None,
    band_cols=None,
    band_shape=None,
    sym=None,
):
    """Load a selected dipole window from ``onebody.h5`` (``/dipole``) or legacy ``dipole.h5``."""
    from file_io.onebody import detect_slab_group, open_onebody_group

    slab_grp = detect_slab_group(path, "dipole", mesh=mesh_xy)
    if not slab_grp:
        from file_io.restart_bundle import load_dipole_h5
        return load_dipole_h5(
            path, wfn_path=wfn_path, mesh_xy=mesh_xy,
            band_rows=band_rows, band_cols=band_cols, band_shape=band_shape, sym=sym,
        )

    import jax
    from jax.sharding import PartitionSpec as P
    from file_io.commit_state import open_h5_settled, rank0_read_payload
    from file_io.dipole import (
        BAND_ENERGIES_DATASET,
        DIPOLE_BAND_ROWS_ATTR,
        LEGACY_DELTA_E_DATASET,
        require_dipole_bands,
        require_dipole_basis,
        require_dipole_format,
    )
    from file_io.slab_io import SlabIO
    from runtime.padding import padded_axis

    del sym

    def _read_meta():
        if not Path(path).is_file():
            raise FileNotFoundError(
                f"dipole file {path!s} not found; build onebody.h5 or dipole.h5 from the deck's WFN"
            )
        with open_h5_settled(str(path), "r") as f:
            grp, _ = open_onebody_group(f, "dipole")
            at = dict(grp.attrs)
            require_dipole_format(at, dipole_path=path)
            require_dipole_basis(at, dipole_path=path, wfn_path=wfn_path)
            sh = tuple(int(s) for s in grp["dipole_cart"].shape)
            if len(sh) != 4 or sh[0] != 3 or not (1 <= sh[2] <= sh[3]):
                raise ValueError(
                    f"{path}: /dipole/dipole_cart must be (3, nk, nb_rows, nb) with "
                    f"1 <= nb_rows <= nb, got {sh}"
                )
            _, nk_l, nb_rows_l, nb_l = sh
            if DIPOLE_BAND_ROWS_ATTR in at:
                attr_rows = int(np.asarray(at[DIPOLE_BAND_ROWS_ATTR]).reshape(-1)[0])
                if attr_rows != nb_rows_l:
                    raise ValueError(
                        f"{path}: {DIPOLE_BAND_ROWS_ATTR} attr ({attr_rows}) disagrees "
                        f"with /dipole/dipole_cart row axis ({nb_rows_l})"
                    )
            r_pair = _dipole_pair_ints((0, nb_rows_l) if band_rows is None else band_rows)
            c_pair = _dipole_pair_ints((0, nb_l) if band_cols is None else band_cols)
            for window in (r_pair, c_pair):
                require_dipole_bands(at, nb_l, *window, dipole_path=path,
                                     where="selected dipole window")
            herm_transpose = False
            if r_pair[1] > nb_rows_l:
                if c_pair[1] <= nb_rows_l:
                    herm_transpose = True
                else:
                    raise ValueError(
                        f"GATE dipole_band_window: {path!s} stores rectangular "
                        f"rows [0,{nb_rows_l}) x cols [0,{nb_l}); requested "
                        f"window rows={r_pair}, cols={c_pair} is not covered "
                        "directly or by Hermiticity."
                    )
            has_e = BAND_ENERGIES_DATASET in grp
            e_name = BAND_ENERGIES_DATASET if has_e else LEGACY_DELTA_E_DATASET
            expected = (nk_l, nb_l) if has_e else (nk_l, nb_l, nb_l)
            if e_name not in grp or tuple(grp[e_name].shape) != expected:
                raise ValueError(f"{path}: /dipole/{e_name} must have shape {expected}")
            return (at, nk_l, nb_rows_l, nb_l, r_pair, c_pair, has_e, e_name, herm_transpose)

    (attrs, nk, nb_rows_file, nb, rows, cols,
     has_energies, energy_name, herm_transpose) = rank0_read_payload(
        str(path), stage="bse.load_dipole_onebody/meta", read=_read_meta, mesh=mesh_xy,
    )
    nr, nc = rows[1] - rows[0], cols[1] - cols[0]
    spec = P(None, None, "x", "y")
    carriers = tuple(
        int(padded_axis(n, mesh_xy, name="dipole band window", spec=spec, axis=i + 2).carrier)
        for i, n in enumerate((nr, nc))
    )
    rp, cp = carriers if band_shape is None else _dipole_pair_ints(band_shape)
    if rp < nr or cp < nc or rp % int(mesh_xy.shape["x"]) or cp % int(mesh_xy.shape["y"]):
        raise ValueError("dipole band_shape must cover the selected window and tile its X/Y axes")
    with SlabIO(path, mode="r", mesh=mesh_xy, group=slab_grp) as io:
        if herm_transpose:
            dip_raw = io.read_slab(
                "dipole_cart",
                shape=(3, nk, cp, rp),
                offset=(0, 0, cols[0], rows[0]),
                valid_shape=(3, nk, nc, nr),
                dtype=np.complex128,
                partition_spec=P(None, None, "y", "x"),
            )
            velocity = _onebody_conj_transpose_yx_to_xy_program(mesh_xy)(dip_raw)
            if isinstance(dip_raw, jax.Array) and not dip_raw.is_deleted():
                dip_raw.delete()
            del dip_raw
        else:
            velocity = io.read_slab(
                "dipole_cart",
                shape=(3, nk, rp, cp),
                offset=(0, 0, rows[0], cols[0]),
                valid_shape=(3, nk, nr, nc),
                dtype=np.complex128,
                partition_spec=spec,
            )
        if has_energies:
            er = io.read_slab(
                energy_name, shape=(nk, rp), offset=(0, rows[0]),
                valid_shape=(nk, nr), dtype=np.float64, partition_spec=P(None, "x"),
            )
            ec = io.read_slab(
                energy_name, shape=(nk, cp), offset=(0, cols[0]),
                valid_shape=(nk, nc), dtype=np.float64, partition_spec=P(None, "y"),
            )
            delta = _onebody_dipole_delta_program(mesh_xy, nr, nc, True)(er, ec)
        else:
            delta = io.read_slab(
                energy_name, shape=(nk, rp, cp), offset=(0, rows[0], cols[0]),
                valid_shape=(nk, nr, nc), dtype=np.float64, partition_spec=P(None, "x", "y"),
            )
            delta = _onebody_dipole_delta_program(mesh_xy, nr, nc, False)(delta, None)
    attrs.update(
        nbands=int(attrs["nbands"]), nk=int(nk),
        band_rows=rows, band_cols=cols, stored_bands=int(nb),
        stored_band_rows=int(nb_rows_file),
    )
    return velocity, delta, attrs


def window_dipoles(data, dipole_file, *, n_occ, wfn_path, wfn=None):
    """``(d_alpha, de_cv)`` of the BSE window ``data`` solves: THE dipole source.

    A ``kgrid_fine`` bundle carries its own (``data["dipoles"]``, built by
    ``bse_densify.densified_dipoles`` from ``dipole_file``, the coarse WFN's
    velocity, in the fine ψ gauge) and never slices a file: the coarse file
    has another k list, and a fine grid's ``dipole.h5`` has the right shape
    in the wrong gauge.  Any other bundle reads ``dipole_file``
    after ``file_io.dipole.require_dipole_k_grid`` and the file's WFN stamp
    against ``wfn_path`` (``file_io.dipole.require_dipole_wfn_fingerprint``),
    and reads only the loader's resolved c/v window. On a
    ``qp_rotations_file`` bundle
    (``data["qp_rotation"]``), takes the QP-basis dipoles of
    ``bse.bse_qp_rotation.qp_window_dipoles`` from the same checked file,
    which must then hold the velocity p − i[r, V_NL] of H_DFT
    (``GATE bse_qp_dipole_velocity``).

    Returns
    -------
    d_alpha : (3, nk, nc_pad, nv_pad) complex, matrix-face sharded
        ⟨ck|v̂_α|vk⟩ / ΔE (bohr); carrier slots are zero.
    de_cv : (nk, nc_pad, nv_pad) float, matrix-face sharded
        The velocity's own E_c − E_v (Ry), QP energies on the rotated route;
        carrier slots are infinite and do not count as physical transitions.
    """
    import os
    if data.get("densified"):
        dip = data.get("dipoles")
        if dip is None or dip["source"] != os.path.abspath(str(dipole_file)):
            raise ValueError(
                f"GATE densified_dipoles: got a kgrid_fine bundle whose "
                f"dipoles are {None if dip is None else dip['source']!r}; "
                f"want those built from {os.path.abspath(str(dipole_file))!r}; "
                f"why: a densified bundle's dipoles exist only in its own ψ "
                f"gauge, and slicing a dipole file onto it is wrong (another "
                f"k list, or the right shape in another gauge); fix: pass "
                f"velocity_file=dipole_file to "
                f"load_bse_data_from_restart_sharded.")
        from common.collectives import device_put_process_local
        from jax.sharding import NamedSharding, PartitionSpec as P
        mesh = data["psi_c_X"].sharding.mesh
        nc, nv = map(int, dip["de_cv"].shape[-2:])
        extra = ((0, 0), (0, int(data["n_cond_pad"]) - nc),
                 (0, int(data["n_val_pad"]) - nv))
        # The densifier already owns these host-window fields. Place their
        # existing values once; downstream optical consumers share the same
        # legal pair carrier as file-backed windows.
        d = device_put_process_local(np.pad(dip["d_alpha"], ((0, 0), *extra)),
            NamedSharding(mesh, P(None, None, "x", "y")))
        de = device_put_process_local(np.pad(dip["de_cv"], extra, constant_values=np.inf),
            NamedSharding(mesh, P(None, "x", "y")))
        return d, de
    from file_io.dipole import (require_dipole_k_grid,
                                require_dipole_wfn_fingerprint)
    mesh = data["psi_c_X"].sharding.mesh
    attrs = read_dipole_metadata_compat(dipole_file, mesh=mesh)
    require_dipole_k_grid(
        attrs, int(data["nkx"]) * int(data["nky"]) * int(data["nkz"]),
        dipole_path=dipole_file)
    require_dipole_wfn_fingerprint(attrs, dipole_path=dipole_file,
                                   wfn_path=wfn_path,
                                   want=_deck_wfn_fingerprint(wfn_path, wfn=wfn))
    nc, nv = int(data["n_cond"]), int(data["n_val"])
    output_shape = int(data["n_cond_pad"]), int(data["n_val_pad"])
    qp = data.get("qp_rotation")
    rows = (n_occ, n_occ + nc) if qp is None else qp["band_range"]
    cols = (n_occ - nv, n_occ) if qp is None else qp["band_range"]
    velocity, delta, attrs = load_dipole_h5_compat(
        dipole_file, wfn_path=wfn_path, mesh_xy=mesh,
        band_rows=rows, band_cols=cols,
        band_shape=output_shape if qp is None else None)
    if qp is None:
        if _is_jax_array(velocity) and _is_jax_array(delta):
            return _divide_velocity_program(velocity.sharding)(velocity, delta), delta
        de_b = np.asarray(delta)[None]
        ok = np.abs(de_b) > _DE_CV_ZERO_TOL
        return np.where(ok, np.asarray(velocity) / np.where(ok, de_b, 1.0), 0.0), delta
    if bool(attrs.get("skip_vnl", False)):
        raise ValueError(
            f"GATE bse_qp_dipole_velocity: got {dipole_file} with skip_vnl = "
            "true (momentum only); want the velocity p - i[r, V_NL] of "
            "H_DFT; rebuild it with python -m psp.get_dipole_mtxels -i <deck>.")
    from .bse_qp_rotation import qp_window_dipoles
    return qp_window_dipoles(velocity, delta, qp, mesh_xy=mesh,
                             output_shape=output_shape)


def window_transition_energies(data):
    """The BSE operator's own window transitions ``E_c − E_v``, ``(nk, nc, nv)`` Ry.

    Where each transition sits in H (QP under ``eqp_corrections`` /
    ``eqp_co_corrections``, the QP states' energies under ``qp_rotations_file``):
    the δ positions of the independent-particle spectra (``absorption_noeh.dat``,
    Haydock's noeh column), as BerkeleyGW places them.  :func:`window_dipoles`'
    ``de_cv`` is the velocity's own ΔE, the dipoles' denominator, and stays that
    (DFT energies on the ``eqp`` routes, 0.7 eV low on Si).
    """
    mesh = data["psi_c_X"].sharding.mesh
    nc, nv = int(data["n_cond"]), int(data["n_val"])
    return _window_transitions_program(mesh, nc, nv)(data["eps_c"], data["eps_v"])


def window_band_energies(data):
    """The operator's skinny window-energy tables on the host, pads dropped."""
    def host(a):
        if getattr(a, "is_fully_addressable", True):
            return np.asarray(a)
        return np.asarray(a.addressable_data(0))          # replicated table
    nc, nv = int(data["n_cond"]), int(data["n_val"])
    ec, ev = host(data["eps_c"])[:, :nc], host(data["eps_v"])[:, :nv]
    return ec.real.astype(np.float64), ev.real.astype(np.float64)


def build_dipole_vector_bse(d_alpha, n_cond_pad=None, n_val_pad=None):
    """Reshape (3, nk, nc, nv) → (3, nc_pad, nv_pad, nk) BSE block-vector form.

    Pads ``nc → nc_pad`` and ``nv → nv_pad`` with zeros if requested (the
    BSE sharded matvec requires divisibility by the (x, y) mesh shape).
    """
    npol, nk, nc, nv = d_alpha.shape
    nc_pad = nc if n_cond_pad is None else int(n_cond_pad)
    nv_pad = nv if n_val_pad is None else int(n_val_pad)
    if nc_pad < nc or nv_pad < nv:
        raise ValueError("dipole pair carrier cannot be smaller than its input")
    if _is_jax_array(d_alpha):
        from jax.sharding import NamedSharding, PartitionSpec as P
        sh = d_alpha.sharding
        out = (NamedSharding(sh.mesh, P(None, "x", "y", None))
               if isinstance(sh, NamedSharding) else sh)
        return _pad_dipole_bse_program(out, nc_pad - nc, nv_pad - nv)(d_alpha)
    out = np.zeros((npol, nc_pad, nv_pad, nk), dtype=d_alpha.dtype)
    out[:, :nc, :nv, :] = np.transpose(d_alpha, (0, 2, 3, 1))
    return out


#: Elements of one (n_omega, states) Lorentzian block: 2^24 float64 = 128 MiB.
LORENTZ_BLOCK_ELEMENTS = 1 << 24


def lorentzian_broaden(omegas, energies, weights, eta):
    """ε(ω) = Σ_i weights[i] · η/π / ((ω - E_i)² + η²).

    ``weights`` is ``(n_states,)`` or ``(n_states, m)`` (one column per
    polarization), so one Lorentzian serves every column.  The
    ``(n_omega, n_states)`` kernel is formed in state blocks of at most
    :data:`LORENTZ_BLOCK_ELEMENTS`: a whole kernel is ``n_omega`` x the number of
    transitions (4001 x 32768 = 1.0 GB on Si 8^3; 4000 x 1e7 = 320 GB at a
    production window), which is host memory nothing priced.
    """
    omegas = np.asarray(omegas)
    energies = np.asarray(energies).reshape(-1)
    weights = np.asarray(weights)
    out = np.zeros((omegas.size,) + weights.shape[1:],
                   dtype=np.result_type(weights.dtype, np.float64))
    step = max(1, LORENTZ_BLOCK_ELEMENTS // max(1, omegas.size))
    for i in range(0, energies.size, step):
        delta = omegas[:, None] - energies[None, i:i + step]
        out += ((eta / np.pi) / (delta * delta + eta * eta)) @ weights[i:i + step]
    return out


def polarization_directions(polarization, wfn_path, *, wfn=None):
    """``(directions, labels)``: the light polarizations a spectrum is computed for.

    ``polarization`` unset: the three Cartesian axes x, y, z (rows of the
    identity), labelled ``b1 b2 b3`` as the per-direction files have always been.
    ``polarization = p1 p2 p3`` (BerkeleyGW's keyword): components along the
    reciprocal lattice vectors b1 b2 b3.  The Cartesian vector Σ_i p_i b_i is
    built first and normalized; the crystal coefficients themselves are never
    normalized (on a non-orthogonal lattice that is a different direction and
    length).  ``directions`` is ``(n_pol, 3)``, real, unit rows, Cartesian.
    """
    from file_io.commit_state import open_h5_settled
    if polarization is None:
        return np.eye(3), ("b1", "b2", "b3")
    p = np.asarray(polarization, dtype=np.float64).reshape(-1)
    if p.size != 3 or not np.all(np.isfinite(p)) or not np.any(p):
        raise ValueError(f"polarization takes three components p1 p2 p3 along b1 b2 b3, "
                         f"not all zero; got {polarization!r}")
    if wfn is not None and getattr(wfn, "bvec", None) is not None:
        bvec = np.asarray(wfn.bvec, dtype=np.float64)
    else:
        with open_h5_settled(wfn_path, "r") as f:
            bvec = np.asarray(f["mf_header/crystal/bvec"][()], dtype=np.float64)  # rows b_i
    e = p @ bvec
    return (e / np.linalg.norm(e))[None, :], ("e",)


def project_dipoles(d_alpha, directions):
    """``ê · d`` for each direction: ``d_alpha`` (3, ...) Cartesian -> (n_pol, ...)."""
    if _is_jax_array(d_alpha):
        import jax.numpy as jnp
        return jnp.tensordot(jnp.asarray(directions, dtype=jnp.float64), d_alpha, axes=(1, 0))
    return np.tensordot(np.asarray(directions, dtype=np.float64), np.asarray(d_alpha), axes=(1, 0))


def broaden(omegas, centers, weights, width, kind="lorentzian"):
    """Σ_i w_i δ(ω - c_i) with a Lorentzian (half width ``width``) or a Gaussian
    (standard deviation ``width``) of unit area.  ``weights`` (n_centers, n_cols)
    -> (n_omega, n_cols); all energies in one unit.

    Both Lorentzian and Gaussian kernels block over ``n_centers`` at
    :data:`LORENTZ_BLOCK_ELEMENTS` so dense fine grids never materialize an
    unbounded ``(n_omega, n_centers)`` host array.
    """
    if kind == "lorentzian":
        return lorentzian_broaden(omegas, centers, weights, width)
    if kind != "gaussian":
        raise ValueError(f"broadening {kind!r}: want lorentzian or gaussian")
    om = np.asarray(omegas, dtype=np.float64)
    c = np.asarray(centers, dtype=np.float64).reshape(-1)
    w_arr = np.asarray(weights, dtype=np.float64).reshape(c.size, -1)
    out = np.zeros((om.size, w_arr.shape[1]), dtype=np.float64)
    if c.size == 0 or om.size == 0:
        return out
    inv_w = 1.0 / float(width)
    norm = inv_w / np.sqrt(2.0 * np.pi)
    step = max(1, LORENTZ_BLOCK_ELEMENTS // max(1, om.size))
    for i in range(0, c.size, step):
        delta = (om[:, None] - c[None, i:i + step]) * inv_w
        out += (norm * np.exp(-0.5 * (delta * delta))) @ w_arr[i:i + step]
    return out


@lru_cache(maxsize=16)
def _transition_spectrum_program(mesh, kind):
    """Sum broadened transitions locally via blocked vectorized GEMM; only the spectrum is reduced."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import ordered_psum
    B_OMEGA = 256

    def local(d, de, omega, width):
        live = jnp.isfinite(de).reshape(-1)
        centers = jnp.where(live, de.reshape(-1), 0.0)
        n_pol = d.shape[0]
        n_loc = centers.shape[0]
        w_dip = (jnp.abs(d) ** 2).reshape(n_pol, n_loc)
        w_all = jnp.concatenate([w_dip, jnp.ones((1, n_loc), dtype=w_dip.dtype)], axis=0)
        w_all = jnp.where(live[None, :], w_all, 0.0)
        w_T = w_all.T                                       # (n_loc, n_pol + 1)

        def eval_block(om_b):
            dist = om_b[:, None] - centers[None, :]         # (B, n_loc)
            if kind == "lorentzian":
                kernel = width / (jnp.pi * (dist * dist + width * width))
            else:
                kernel = jnp.exp(-0.5 * (dist / width) ** 2) / (jnp.sqrt(2.0 * jnp.pi) * width)
            return kernel @ w_T                             # (B, n_pol + 1)

        n_w = int(omega.shape[0])
        if n_w <= B_OMEGA:
            vals = eval_block(omega)
        else:
            n_blk = (n_w + B_OMEGA - 1) // B_OMEGA
            pad = n_blk * B_OMEGA - n_w
            om_pad = jnp.pad(omega, (0, pad)) if pad else omega
            om_blocks = om_pad.reshape(n_blk, B_OMEGA)
            _, blk_vals = jax.lax.scan(lambda _, ob: (None, eval_block(ob)), None, om_blocks)
            vals = blk_vals.reshape(n_blk * B_OMEGA, n_pol + 1)[:n_w]
        return ordered_psum(vals, ("x", "y"))

    program = jax.shard_map(local, mesh=mesh,
        in_specs=(P(None, None, "x", "y"), P(None, "x", "y"), P(), P()),
        out_specs=P(), check_vma=False)
    return jax.jit(program, out_shardings=NamedSharding(mesh, P()))


def _transition_spectrum(d_alpha, de_cv, omegas, width, kind):
    """Broaden the same physical transitions without gathering a CV bank."""
    from common.collectives import gather_to_host
    if kind not in ("lorentzian", "gaussian"):
        raise ValueError(f"broadening {kind!r}: want lorentzian or gaussian")
    if _is_jax_array(d_alpha) or _is_jax_array(de_cv):
        if (not (_is_jax_array(d_alpha) and _is_jax_array(de_cv))
                or not hasattr(d_alpha.sharding, "mesh")
                or not hasattr(de_cv.sharding, "mesh")):
            raise ValueError("transition spectra require both host arrays or both distributed device fields")
        import jax.numpy as jnp
        mesh = d_alpha.sharding.mesh
        return np.asarray(gather_to_host(_transition_spectrum_program(mesh, kind)(
            d_alpha, de_cv, jnp.asarray(omegas), jnp.asarray(width))))
    de = np.asarray(de_cv).reshape(-1)
    live = np.isfinite(de)
    weights = np.abs(np.asarray(d_alpha)).reshape(d_alpha.shape[0], -1)[:, live].T ** 2
    return broaden(omegas, de[live], np.column_stack([weights, np.ones(live.sum())]), width, kind)


def write_state_spectra(*, energies_Ry, exciton_dipoles, d_alpha, de_cv,
                        directions, labels, V_cell, nk, n_spinor, width_eV, kind,
                        omegas_eV, no_eps1, prefix="absorption"):
    """BerkeleyGW's ``absorption_eh.dat`` and ``absorption_noeh.dat`` from solved states.

    ε₂(ω) = 16π²/(V N_k n_spinor) Σ_S |ê·⟨0|r|S⟩|² δ(ω − Ω_S) over the computed
    states (eh) and Σ_cvk |ê·d_cvk|² δ(ω − ΔE_cvk) over the window's
    transitions (noeh), the prefactor ``jdos_from_transitions`` and the Haydock
    route use.  Under ``full_bse`` the states are the positive roots Ω_S and
    ⟨0|r|S⟩ takes both halves of the paired vector
    (:func:`exciton_dipole_projections`); the mirror pole at −Ω_S, of equal
    weight, is left out on both routes, as BerkeleyGW does, so a coupling
    block B = 0 writes the TDA's file.  δ is a Gaussian of standard deviation ``width_eV`` or a
    Lorentzian of half width ``width_eV`` (``kind``).  ε₁ by Kramers-Kronig on
    the grid.  Column 4 is the density of the computed exciton states (eh) or of
    the transitions (noeh), per eV.  One pair of files per direction:
    ``<prefix>_eh.dat`` for a deck ``polarization``, ``<prefix>_b1_eh.dat`` ..
    ``_b3`` for the three axes.  The eh spectrum holds only the computed
    states: it is complete below the highest of them.  Rank 0 writes; the
    paths are returned on every rank.
    """
    import jax
    omegas_eV = np.asarray(omegas_eV, dtype=np.float64)
    pref = 16.0 * np.pi ** 2 / (V_cell * nk * n_spinor)
    om_Ry, w_Ry = omegas_eV / RYD2EV, float(width_eV) / RYD2EV
    e_S = np.asarray(energies_Ry, dtype=np.float64).reshape(-1)
    D = project_dipoles(np.asarray(exciton_dipoles).T, directions)          # (npol, nS)
    eps2_eh = pref * broaden(om_Ry, e_S, np.abs(D.T) ** 2, w_Ry, kind)       # (nw, npol)
    dos_eh = broaden(omegas_eV, e_S * RYD2EV, np.ones((e_S.size, 1)), width_eV, kind)[:, 0]
    transitions = _transition_spectrum(project_dipoles(d_alpha, directions),
                                        de_cv, om_Ry, w_Ry, kind)
    eps2_noeh = pref * transitions[:, :-1]
    jdos = transitions[:, -1] / RYD2EV
    complete = float(e_S.max() * RYD2EV) if e_S.size else float("nan")
    paths = []
    for col, label in enumerate(labels):
        for tag, eps2, col4 in (("eh", eps2_eh, dos_eh), ("noeh", eps2_noeh, jdos)):
            name = f"{prefix}_{tag}.dat" if label == "e" else f"{prefix}_{label}_{tag}.dat"
            paths.append(name)
            if jax.process_index() != 0:
                continue
            e2 = eps2[:, col]
            e1 = np.ones_like(e2) if no_eps1 else kramers_kronig_eps1(om_Ry, e2)
            # BerkeleyGW's header exactly (a reader may skip four lines); what
            # LORRAX used to add there is logged instead.
            e = np.asarray(directions[col], dtype=np.float64)
            write_absorption_dat(name, omegas_eV, e2, e1, col4)
            log.info(
                f"{name}: polarization {label} = Cartesian ({e[0]:.6f}, {e[1]:.6f}, "
                f"{e[2]:.6f}); {kind} broadening {float(width_eV):.4f} eV; V_cell = "
                f"{V_cell:.6f} bohr^3, N_k = {nk}, n_spinor = {n_spinor}; "
                + (f"{e_S.size} computed states, complete below {complete:.4f} eV"
                   if tag == "eh" else "window transitions"))
    return paths


def jdos_from_transitions(d_alpha, de_cv, omegas_Ry, V_cell, n_k, eta_Ry,
                          n_spin, n_spinor):
    """Independent-particle ε₂⁰(ω) — the 4th column of BGW's absorption_*.dat.

    THIS IS THE SINGLE SITE, for the same reason
    :func:`exciton_dipole_projections` is: ``absorption_haydock`` and a second
    absorption driver (the eigenvector route, since deleted) each carried
    their own copy of this formula with the arguments in a different order,
    and one of them inlined the Lorentzian instead of calling
    :func:`lorentzian_broaden`.

    ``f^α_{cvk} = |d^α_{cvk}|²`` at transition energies ``ΔE_cv``, broadened
    with the same prefactor ``16π²/(V·N_k·n_spin·n_spinor)`` the interacting
    ε₂ uses.  Returns ``(n_omega, 3)``.
    """
    pref = 16.0 * np.pi ** 2 / (V_cell * n_k * n_spin * n_spinor)
    return pref * _transition_spectrum(d_alpha, de_cv, omegas_Ry,
                                       eta_Ry, "lorentzian")[:, :-1]


def kramers_kronig_eps1(omegas, eps2):
    """Vectorized principal-value KK: ε₁(ω) = 1 + (2/π) P ∫ ω' ε₂(ω')/(ω'² - ω²) dω'.

    Blocked matrix-vector evaluation matching the exact uniform-grid quadrature
    formula to machine precision (<1e-14) in <2 ms for N ~ 1500.
    """
    omegas = np.asarray(omegas, dtype=np.float64)
    eps2 = np.asarray(eps2, dtype=np.float64)
    n = omegas.size
    if n < 2:
        return np.ones_like(eps2)
    do = omegas[1] - omegas[0]
    w2 = omegas * omegas
    we = omegas * eps2
    pref = (2.0 / np.pi) * do
    eps1 = np.empty(n, dtype=np.float64)
    blk = 512
    tol = 1e-12 * max(float(np.max(w2)), 1.0)
    for i0 in range(0, n, blk):
        i1 = min(i0 + blk, n)
        diff = w2[None, :] - w2[i0:i1, None]                # (i1 - i0, n)
        pole = np.abs(diff) <= tol                          # skip i == j and w_j == -w_i
        safe_diff = np.where(pole, 1.0, diff)
        inv = np.where(pole, 0.0, 1.0 / safe_diff)
        eps1[i0:i1] = 1.0 + pref * (inv @ we)
    return eps1


def write_absorption_dat(path, omegas_eV, eps2, eps1, jdos, col4="JDOS(omega)"):
    """BerkeleyGW's ``absorption_*.dat``, byte for byte in layout.

    ``BSE/absp.f90``: four list-directed header lines (``write(10,*)``, hence
    the leading blank) and rows ``100 format(4f16.9)``: ω (eV), ε₂(ω), ε₁(ω),
    JDOS(ω).  Nothing else, so a reader that skips four lines reads it.
    ``col4`` is the name in the fourth header line; only the Haydock files
    change it (their column 4 is the independent-particle ε₂, not a JDOS).
    """
    with open(str(path), "w") as f:
        f.write(" # Column 1: omega\n")
        f.write(" # Column 2: eps2(omega)\n")
        f.write(" # Column 3: eps1(omega)\n")
        f.write(f" # Column 4: {col4}\n")
        for o, e2, e1, jd in zip(omegas_eV, eps2, eps1, jdos):
            f.write(f"{o:16.9f}{e2:16.9f}{e1:16.9f}{jd:16.9f}\n")


def fortran_e(value, width: int, digits: int) -> str:
    """``value`` as Fortran ``Ew.d`` writes it (gfortran): ``-`` only when
    negative, ``0.``, ``digits`` digits, ``E`` and a signed two-digit exponent
    (``+ddd`` without the ``E`` past 99), right-justified in ``width``."""
    x = float(value)
    if not np.isfinite(x):
        return ("NaN" if np.isnan(x) else "-Infinity" if x < 0 else
                "Infinity").rjust(width)
    if x == 0.0:
        mantissa, exponent = "0" * int(digits), 0
    else:
        head, tail = f"{abs(x):.{int(digits) - 1}e}".split("e")
        mantissa, exponent = head.replace(".", ""), int(tail) + 1
    sign = "-" if np.signbit(x) else ""
    power = f"E{exponent:+03d}" if abs(exponent) <= 99 else f"{exponent:+04d}"
    return f"{sign}0.{mantissa}{power}".rjust(int(width))


#: BerkeleyGW's file per polarization (``BSE/absp_io.f90``, ``suffix``): one
#: polarization writes ``eigenvalues.dat``, three write ``eigenvalues_b1.dat``
#: to ``_b3.dat``, the Cartesian x, y and z (``BSE/vmtxel.f90``).
BGW_POLARIZATION_SUFFIXES = ("b1", "b2", "b3")


def bgw_eigenvalue_lines(eigvals_eV, dipoles_pol=None, *, n_spin: int,
                         n_spinor: int, vol_supercell: float,
                         triplet: bool = False) -> list[str]:
    """The lines of one BerkeleyGW ``eigenvalues*.dat`` (TDA, complex flavor).

    BerkeleyGW ``BSE/absp_io.f90`` ``write_eigenvalues``::

        write(14,'(a,i8)') '# neig  = ', neig
        write(14,'(a,e16.9)') '# vol   = ', vol
        write(14,'(a,2i8)') '# nspin, nspinor = ', xct%nspin, xct%nspinor
        '#       eig (eV)   abs(dipole)^2' // '    ' // '  Re(dipole)    Im(dipole)'
        write(14,'(4e16.8)') evals(ii), cs(ii,ipol), dipoles_r(ii,ipol)

    The triplet kernel writes `` mg `` in place of the four blanks (``triplet``)
    and the same dipoles: BerkeleyGW computes them as for the singlet.

    ``dipoles_pol`` (``(N,)`` complex) is ``D = <0|r|S>`` along this file's
    polarization; ``vol_supercell`` is ``N_k V_cell`` (bohr^3, BerkeleyGW's
    ``xct%nktotal * crys%celvol``).  Without dipoles the rows carry the
    energy column alone, under ``#       eig (eV)``.
    """
    energies = np.asarray(eigvals_eV, dtype=np.float64).reshape(-1)
    lines = [f"# neig  = {energies.size:8d}",
             f"# vol   = {fortran_e(vol_supercell, 16, 9)}",
             f"# nspin, nspinor = {int(n_spin):8d}{int(n_spinor):8d}"]
    if dipoles_pol is None:
        lines.append("#       eig (eV)")
        lines += [fortran_e(e, 16, 8) for e in energies]
        return lines
    d = np.asarray(dipoles_pol, dtype=np.complex128).reshape(-1)
    if d.size != energies.size:
        raise ValueError(f"bgw_eigenvalue_lines: {energies.size} energies for "
                         f"{d.size} dipoles")
    lines.append("#       eig (eV)   abs(dipole)^2" + (" mg " if triplet else "    ")
                 + "  Re(dipole)    Im(dipole)")
    lines += ["".join(fortran_e(v, 16, 8) for v in
                      (e, float(np.abs(di) ** 2), di.real, di.imag))
              for e, di in zip(energies, d)]
    return lines


def write_eigenvalues_dat(
    path, eigvals_eV, dipoles_pol=None, *, n_spin, n_spinor, vol_supercell,
    triplet=False,
):
    """One BerkeleyGW ``eigenvalues*.dat`` at ``path``
    (:func:`bgw_eigenvalue_lines`)."""
    with open(str(path), "w") as f:
        f.write("\n".join(bgw_eigenvalue_lines(
            eigvals_eV, dipoles_pol, n_spin=n_spin, n_spinor=n_spinor,
            vol_supercell=vol_supercell, triplet=triplet)) + "\n")


def eigenvalue_file_names(labels) -> list[str]:
    """BerkeleyGW's names per polarization (``BSE/absp_io.f90``): one
    polarization (a deck ``polarization``, label ``e``) is ``eigenvalues.dat``,
    the three axes ``eigenvalues_b1.dat`` .. ``_b3.dat``."""
    return (["eigenvalues.dat"] if tuple(labels) == ("e",) else
            [f"eigenvalues_{label}.dat" for label in labels])


def write_bgw_eigenvalues(directory, eigvals_eV, dipoles=None, *, n_spin,
                          n_spinor, vol_supercell, directions=None, labels=None,
                          triplet=False) -> list[str]:
    """Every root in BerkeleyGW's own files; returns the paths written.

    ``dipoles`` ``(N, 3)`` (``<0|r_a|S>``, Cartesian) are projected on each of
    ``directions`` (``polarization_directions``; default the three axes), one
    file per direction named by :func:`eigenvalue_file_names`, the column
    BerkeleyGW's ``dipoles_r = Σ A conj(ê·s)``.  Without dipoles one
    ``eigenvalues.dat`` lists the energies.
    """
    directory = Path(directory)
    if dipoles is None:
        jobs = [("eigenvalues.dat", None)]
    else:
        if directions is None:
            directions, labels = np.eye(3), BGW_POLARIZATION_SUFFIXES
        d = project_dipoles(np.asarray(dipoles, dtype=np.complex128).T, directions)
        jobs = list(zip(eigenvalue_file_names(labels), d))
    paths = []
    for name, d_pol in jobs:
        write_eigenvalues_dat(directory / name, eigvals_eV, d_pol,
                              n_spin=n_spin, n_spinor=n_spinor,
                              vol_supercell=vol_supercell, triplet=triplet)
        paths.append(str(directory / name))
    return paths


def _noeh_header(nk, nc, nv, n_spin, n_spinor, vol_supercell):
    return [f"# neig  = {nk * nc * nv:8d}",
            f"# vol   = {fortran_e(vol_supercell, 16, 9)}",
            "# nspin, nspinor, nkpt, ncb, nvb = "
            + "".join(f"{int(x):8d}" for x in (n_spin, n_spinor, nk, nc, nv)),
            "#   ik    ic    iv    is         ec (eV)         ev (eV)        eig (eV)"
            "   abs(dipole)^2      Re(dipole)      Im(dipole)"]


def _noeh_record(ik, ic, iv, c, v, d):
    return f"{ik + 1:6d}{ic + 1:6d}{iv + 1:6d}{1:6d}" + "".join(
        fortran_e(x, 16, 8) for x in (c, v, c - v, float(abs(d) ** 2), d.real, d.imag))


#: Maximum transitions gathered & formatted per chunk in
#: :func:`write_bgw_eigenvalues_noeh`.  At 262,144 transitions (12 MiB for
#: three polarizations), typical BSE windows gather in a single call while
#: 10k-band runs stay bounded in device and host memory.
_NOEH_CHUNK_TRANS = 262_144

_ZERO_POS_E16_8 = np.frombuffer(b"  0.00000000E+00", dtype=np.uint8)
_ZERO_NEG_E16_8 = np.frombuffer(b" -0.00000000E+00", dtype=np.uint8)


def _fortran_e16_8_bytes(values: np.ndarray) -> np.ndarray:
    """Vectorized bit-exact ``fortran_e(x, 16, 8)`` as ``(N, 16)`` uint8 ASCII.

    Matches :func:`fortran_e` character-for-character on every IEEE-754 float64
    value including ``+0.0``, ``-0.0``, subnormals, ``|x| >= 1e99`` (3-digit
    exponent without ``E``), ``NaN``, and ``+/-Infinity``.
    """
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = arr.size
    out = np.empty((n, 16), dtype=np.uint8)
    if n == 0:
        return out
    abs_arr = np.abs(arr)
    finite = np.isfinite(arr)
    is_zero = arr == 0.0
    # 1e-98 <= |x| < 1e98 guarantees 14-byte C "%+.7e" with |exp+1| <= 99 even
    # when 9.99999999e97 rounds up to 1.0000000e+98 (fortran exponent +99).
    normal = finite & (abs_arr >= 1e-98) & (abs_arr < 1e98)
    if np.any(normal):
        xn = arr[normal]
        m = xn.size
        raw = np.frombuffer((b"%+.7e" * m) % tuple(xn.tolist()),
                            dtype=np.uint8).reshape(m, 14)
        sub = np.empty((m, 16), dtype=np.uint8)
        sub[:, 0] = 32                                         # ' '
        sub[:, 1] = np.where(raw[:, 0] == 45, 45, 32)          # '-' or ' '
        sub[:, 2] = 48                                         # '0'
        sub[:, 3] = 46                                         # '.'
        sub[:, 4] = raw[:, 1]                                  # leading digit
        sub[:, 5:12] = raw[:, 3:10]                            # 7 frac digits
        sub[:, 12] = 69                                        # 'E'
        exp_abs = ((raw[:, 12].astype(np.int32) - 48) * 10
                   + (raw[:, 13].astype(np.int32) - 48))
        exp_val = np.where(raw[:, 11] == 45, -exp_abs, exp_abs) + 1
        sub[:, 13] = np.where(exp_val < 0, 45, 43)             # '-' or '+'
        e_out = np.abs(exp_val)
        sub[:, 14] = (48 + (e_out // 10)).astype(np.uint8)
        sub[:, 15] = (48 + (e_out % 10)).astype(np.uint8)
        out[normal] = sub
    if np.any(is_zero):
        z_neg = np.signbit(arr[is_zero])
        z_buf = np.broadcast_to(_ZERO_POS_E16_8, (z_neg.size, 16)).copy()
        if np.any(z_neg):
            z_buf[z_neg] = _ZERO_NEG_E16_8
        out[is_zero] = z_buf
    rare = ~(normal | is_zero)
    if np.any(rare):
        rare_idx = np.flatnonzero(rare)
        for i in rare_idx:
            out[i] = np.frombuffer(fortran_e(arr[i], 16, 8).encode("ascii"), dtype=np.uint8)
    return out


def _noeh_int6_table(n: int) -> np.ndarray:
    """Lookup table ``(n, 6)`` uint8 of 1-based Fortran ``i6`` fields."""
    if n <= 0:
        return np.empty((0, 6), dtype=np.uint8)
    return np.frombuffer(
        (b"%6d" * n) % tuple(range(1, n + 1)), dtype=np.uint8
    ).reshape(n, 6)


def _format_noeh_chunk_prefix(flat: np.ndarray, ec: np.ndarray, ev: np.ndarray,
                              nc: int, nv: int,
                              ik_tbl: np.ndarray, ic_tbl: np.ndarray,
                              iv_tbl: np.ndarray,
                              ec_bytes: np.ndarray, ev_bytes: np.ndarray) -> np.ndarray:
    """Format the polarization-independent first 72 bytes of each noeh row."""
    m = flat.size
    ik = flat // (nc * nv)
    rem = flat - ik * (nc * nv)
    ic = rem // nv
    iv = rem - ic * nv
    iv_rev = (nv - 1) - iv
    prefix = np.empty((m, 72), dtype=np.uint8)
    prefix[:, 0:6] = ik_tbl[ik]
    prefix[:, 6:12] = ic_tbl[ic]
    prefix[:, 12:18] = iv_tbl[iv]
    prefix[:, 18:24] = np.frombuffer(b"     1", dtype=np.uint8)
    prefix[:, 24:40] = ec_bytes[ik, ic]
    prefix[:, 40:56] = ev_bytes[ik, iv_rev]
    prefix[:, 56:72] = _fortran_e16_8_bytes(ec[ik, ic] - ev[ik, iv_rev])
    return prefix


def _format_noeh_pol_bytes(prefix: np.ndarray, d_vals: np.ndarray) -> bytes:
    """Combine shared 72-byte prefix with one polarization's 3 dipole fields + ``\\n``."""
    m = prefix.shape[0]
    d_arr = np.asarray(d_vals, dtype=np.complex128).reshape(m)
    dr = d_arr.real
    di = d_arr.imag
    # Match float(abs(d) ** 2) = hypot(dr, di) ** 2 bit-for-bit on every element.
    d_abs2 = np.abs(d_arr) ** 2
    buf = np.empty((m, 121), dtype=np.uint8)
    buf[:, 0:72] = prefix
    buf[:, 72:88] = _fortran_e16_8_bytes(d_abs2)
    buf[:, 88:104] = _fortran_e16_8_bytes(dr)
    buf[:, 104:120] = _fortran_e16_8_bytes(di)
    buf[:, 120] = 10                                           # '\n'
    return buf.tobytes()


def bgw_noeh_lines(ec_eV, ev_eV, d_pol, *, n_spin: int, n_spinor: int,
                   vol_supercell: float) -> list[str]:
    """The lines of one BerkeleyGW ``eigenvalues*_noeh.dat`` (complex flavor).

    BerkeleyGW ``BSE/absp_io.f90`` ``write_eigenvalues_noeh``::

        write(10,'(a,i8)') '# neig  = ', neig
        write(10,'(a,e16.9)') '# vol   = ', vol
        write(10,'(a,5i8)') '# nspin, nspinor, nkpt, ncb, nvb = ', ...
        '#   ik    ic    iv    is         ec (eV)         ev (eV)        eig (eV)'
        // '   abs(dipole)^2      Re(dipole)      Im(dipole)'
        do ik; do ic; do iv; do is
          write(10,'(4i6,6e16.8)') ik, ic, iv, is, ec, ev, ec - ev, |s0|^2, s0

    ``ec_eV`` ``(nk, nc)`` and ``ev_eV`` ``(nk, nv)`` are the operator's window
    energies (QP where corrected) with the valence axis in LORRAX's ascending
    order; BerkeleyGW counts ``iv`` down from the VBM, so ``iv = 1`` is the
    last LORRAX valence band.  ``d_pol`` ``(nk, nc, nv)`` is ``ê·d`` of the
    window dipoles ``⟨ck|v̂|vk⟩/ΔE``, BerkeleyGW's ``s0``.  One spin channel
    (``is = 1``); ``vol_supercell`` is ``N_k V_cell`` as in ``eigenvalues*.dat``.
    """
    ec = np.asarray(ec_eV, dtype=np.float64)
    ev = np.asarray(ev_eV, dtype=np.float64)
    d = np.asarray(d_pol, dtype=np.complex128)
    nk, nc = ec.shape
    nv = int(ev.shape[1])
    if d.shape != (nk, nc, nv):
        raise ValueError(f"bgw_noeh_lines: dipoles {d.shape} for window ({nk}, {nc}, {nv})")
    lines = _noeh_header(nk, nc, nv, n_spin, n_spinor, vol_supercell)
    n_trans = nk * nc * nv
    if n_trans == 0:
        return lines
    if max(nk, nc, nv) >= 1_000_000:
        for ik in range(nk):
            for ic in range(nc):
                for iv in range(nv):
                    c, v, s = ec[ik, ic], ev[ik, nv - 1 - iv], d[ik, ic, nv - 1 - iv]
                    lines.append(_noeh_record(ik, ic, iv, c, v, s))
        return lines
    ik_tbl, ic_tbl, iv_tbl = _noeh_int6_table(nk), _noeh_int6_table(nc), _noeh_int6_table(nv)
    ec_bytes = _fortran_e16_8_bytes(ec).reshape(nk, nc, 16)
    ev_bytes = _fortran_e16_8_bytes(ev).reshape(nk, nv, 16)
    flat = np.arange(n_trans, dtype=np.int64)
    prefix = _format_noeh_chunk_prefix(flat, ec, ev, nc, nv, ik_tbl, ic_tbl, iv_tbl, ec_bytes, ev_bytes)
    raw = _format_noeh_pol_bytes(prefix, d[:, :, ::-1].reshape(n_trans))
    lines.extend(raw.decode("ascii").splitlines())
    return lines


def write_bgw_eigenvalues_noeh(directory, ec_eV, ev_eV, d_alpha, *, n_spin,
                               n_spinor, vol_supercell, directions=None,
                               labels=None) -> list[str]:
    """BerkeleyGW's non-interacting transitions, one file per polarization:
    ``eigenvalues_noeh.dat`` for a deck ``polarization`` (label ``e``),
    ``eigenvalues_b1_noeh.dat`` .. ``_b3`` for the three axes
    (:func:`bgw_noeh_lines`).  ``d_alpha`` ``(3, nk, nc, nv)`` Cartesian.
    Returns the paths written."""
    from contextlib import ExitStack
    from common.collectives import gather_to_host, rank0_transaction
    directory = Path(directory)
    if directions is None:
        directions, labels = np.eye(3), BGW_POLARIZATION_SUFFIXES
    d = project_dipoles(d_alpha, directions)
    ec = np.asarray(ec_eV, dtype=np.float64)
    ev = np.asarray(ev_eV, dtype=np.float64)
    nk, nc, nv = int(ec.shape[0]), int(ec.shape[1]), int(ev.shape[1])
    n_trans = nk * nc * nv
    paths = [str(directory / name.replace(".dat", "_noeh.dat"))
             for name in eigenvalue_file_names(labels)]
    use_vec = max(nk, nc, nv, 1) < 1_000_000
    ik_tbl = ic_tbl = iv_tbl = ec_bytes = ev_bytes = None
    stack, files = ExitStack(), []

    def open_files():
        nonlocal ik_tbl, ic_tbl, iv_tbl, ec_bytes, ev_bytes
        hdr = ("\n".join(_noeh_header(nk, nc, nv, n_spin, n_spinor, vol_supercell)) + "\n").encode("ascii")
        for path in paths:
            f = stack.enter_context(open(path, "wb"))
            files.append(f)
            f.write(hdr)
        if use_vec and n_trans > 0:
            ik_tbl = _noeh_int6_table(nk)
            ic_tbl = _noeh_int6_table(nc)
            iv_tbl = _noeh_int6_table(nv)
            ec_bytes = _fortran_e16_8_bytes(ec).reshape(nk, nc, 16)
            ev_bytes = _fortran_e16_8_bytes(ev).reshape(nk, nv, 16)

    try:
        rank0_transaction(directory, stage="bse.noeh.open", write=open_files)
        # Gather all transitions in 1 call when n_trans <= _NOEH_CHUNK_TRANS
        # (262,144), while keeping chunked memory bounds for 10k-band grids.
        # Every rank participates; only rank 0 formats and writes.
        chunk = _NOEH_CHUNK_TRANS
        for start in range(0, n_trans, chunk):
            stop = min(start + chunk, n_trans)
            if _is_jax_array(d):
                values = gather_to_host(_noeh_block_program(d.sharding.mesh, nc, nv)(
                    d, np.arange(start, stop, dtype=np.int32)))
            else:
                idx = np.arange(start, stop, dtype=np.int64)
                values = d[:, idx // (nc * nv), idx // nv % nc, nv - 1 - idx % nv]

            def write_block(_start=start, _stop=stop, _values=values):
                if use_vec:
                    flat = np.arange(_start, _stop, dtype=np.int64)
                    prefix = _format_noeh_chunk_prefix(
                        flat, ec, ev, nc, nv, ik_tbl, ic_tbl, iv_tbl, ec_bytes, ev_bytes)
                    for f, pol_vals in zip(files, _values):
                        f.write(_format_noeh_pol_bytes(prefix, pol_vals))
                else:
                    for k, flat in enumerate(range(_start, _stop)):
                        ik, ic, iv = flat // (nc * nv), flat // nv % nc, flat % nv
                        for f, value in zip(files, _values[:, k]):
                            f.write((_noeh_record(
                                ik, ic, iv, ec[ik, ic], ev[ik, nv - 1 - iv], value) + "\n").encode("ascii"))

            rank0_transaction(directory, stage="bse.noeh.block", write=write_block)
    finally:
        rank0_transaction(directory, stage="bse.noeh.close", write=stack.close)
    return paths


@lru_cache(maxsize=16)
def _noeh_block_program(mesh, nc, nv):
    """Reduce a requested small text block from its owned CV tiles."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    def local(d, idx):
        ik, ic, iv = idx // (nc * nv), idx // nv % nc, nv - 1 - idx % nv
        c0 = jax.lax.axis_index("x") * d.shape[2]
        v0 = jax.lax.axis_index("y") * d.shape[3]
        owned = (ic >= c0) & (ic < c0 + d.shape[2]) & (iv >= v0) & (iv < v0 + d.shape[3])
        values = d[:, ik, jnp.clip(ic - c0, 0, d.shape[2] - 1),
                   jnp.clip(iv - v0, 0, d.shape[3] - 1)]
        return jax.lax.psum(
            jnp.where(owned[None], values, 0.), ("x", "y")
        )  # exact-reduce: one owner per (ic, iv) transition, zeros elsewhere
    program = jax.shard_map(local, mesh=mesh,
        in_specs=(P(None, None, "x", "y"), P()), out_specs=P(), check_vma=False)
    return jax.jit(program, out_shardings=NamedSharding(mesh, P()))


def write_absorption_h5(
    path,
    *,
    omegas_eV,
    eps2_3pol,
    eps1_3pol,
    jdos_3pol,
    eigenvalues_Ry: Optional[np.ndarray] = None,
    oscillator_strengths: Optional[np.ndarray] = None,
    haydock_alphas: Optional[np.ndarray] = None,
    haydock_betas: Optional[np.ndarray] = None,
    haydock_norms: Optional[np.ndarray] = None,
    metadata: Optional[dict] = None,
):
    """Combined H5: ω grid, 3-polarisation ε₂/ε₁/JDOS, plus route artifacts."""
    with h5py.File(str(path), "w") as f:
        f.create_dataset("omega_eV", data=omegas_eV)
        f.create_dataset("eps2", data=eps2_3pol)   # (n_omega, 3)
        f.create_dataset("eps1", data=eps1_3pol)
        f.create_dataset("jdos", data=jdos_3pol)
        if eigenvalues_Ry is not None:
            f.create_dataset("eigenvalues_Ry", data=eigenvalues_Ry)
        if oscillator_strengths is not None:
            f.create_dataset("oscillator_strengths", data=oscillator_strengths)  # (N, 3)
        if haydock_alphas is not None:
            f.create_dataset("haydock_alphas", data=haydock_alphas)  # (3, n_iter)
        if haydock_betas is not None:
            f.create_dataset("haydock_betas", data=haydock_betas)
        if haydock_norms is not None:
            f.create_dataset("haydock_norms", data=haydock_norms)   # (3,)
        if metadata:
            for k, v in metadata.items():
                f.attrs[k] = v


__all__ = [
    "RYD2EV",
    "exciton_dipole_projections",
    "exciton_dipoles_distributed",
    "eps2_from_exciton_dipoles",
    "load_eigenvectors_h5",
    "load_exciton_dipoles_h5",
    "slice_dipole_to_bse_window",
    "window_dipoles",
    "build_dipole_vector_bse",
    "lorentzian_broaden",
    "jdos_from_transitions",
    "kramers_kronig_eps1",
    "write_absorption_dat",
    "write_absorption_h5",
    "BGW_POLARIZATION_SUFFIXES",
    "bgw_eigenvalue_lines",
    "fortran_e",
    "require_dipole_not_short",
    "write_bgw_eigenvalues",
    "write_eigenvalues_dat",
]
