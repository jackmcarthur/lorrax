"""ISDF fitting orchestration for LORRAX GW.

  fit_zeta / compute_V_q — pipeline steps
  prepare_isdf_and_wavefunctions — top-level orchestrator called by main()

Every ζ channel runs route G; its planner is
:func:`gw.gflat_memory_model.plan_zeta_route_g`
(docs/architecture/zeta_fit_mubatch.md).
"""
import hashlib
import math
import json
import os
from functools import lru_cache
from dataclasses import dataclass, replace
from types import SimpleNamespace

import jax
from lxkit import ordered_psum, ordered_sum
import jax.numpy as jnp
import numpy as np
import h5py

import common.timing as timing
from common.log import get_logger

log = get_logger(__name__)

from common import rank_criterion
from common import jax_profile
# Named-barrier helper: annotates failures with the barrier name and
# no-ops at P=1; also avoids relying on ``jax.experimental.multihost_utils``
# being attribute-reachable off a bare ``import jax`` (an import-order
# accident).  (audit fix/zq 2026-07-28)
from common.collectives import barrier
from common.four_current_model import resolve_four_current_representation
from runtime import debug_print_enabled
from file_io.wfn_basis import centroid_table_md5 as _centroid_table_md5
from file_io.isdf_header import off_box_lattice

# The env grammar and the XLA memory reading come from their owners in
# ``runtime`` (L3, jax-free); the deck vocabulary from ``gw_config``.
from runtime.xla_memory import classify_xla_pool, resolve_xla_gpu_memory_env
from .gw_config import (
	refuse_unsupported_bispinor_gw,
	uses_bare_tt_gamma_head,
	uses_coupled_photon_head,
	uses_direct_bispinor_tangential_head,
)

# ── The ζ file's PUBLIC API ──────────────────────────────────────────────
# ``zeta_q.h5`` (and its bispinor siblings) has exactly one owner, the
# ``zeta_loader`` service package under ``services/``.  This module reaches
# it through the TOP-LEVEL package only: ``zeta_loader.format`` /
# ``zeta_loader.loader`` are past-the-API edges and
# ``tools/lint/test_layering.py`` fails on them.
#
# ``ffi._services.ensure_on_path()`` is why the import below resolves in a
# bare launch — nothing in the launch chain knows ``services/`` exists
# (``lx`` rewrites the container PYTHONPATH to exactly ``<checkout>/src``).
# Transitional plumbing with an owner decision behind it; see
# ``src/ffi/_services.py``.
#
# TWO NAMES, THREE FORMER RAW-h5py SITES.  ``probe_zeta_file`` replaced
# the two hand-written copies of the dataset-name/μ-axis dispatch below
# (``_check_zeta_h5_matches_basis`` and ``_zeta_reuse_ok``) — that tuple is
# spelled ONCE now, in the service, and this comment deliberately does not
# spell it a fourth time; ``ZetaLoader`` replaced the raw ``n_rmu_T`` shape
# read.  G=0 remains an in-memory view of the canonical ζ tensor; it is not
# persisted as a duplicate dataset.
from ffi import _services      # noqa: F401  (path bootstrap; dies with the
                               # owner's workspace fix -- see _services.py)

_services.ensure_on_path()

from zeta_loader import (probe_zeta_file)
from file_io.restart_bundle import (open_zeta as ZetaLoader)
# The vcoul public API, for the ONE thing this module needs from it: the
# Cartesian reciprocal rows, taken as a geometry rather than written out as
# ``blat * bvec`` at the V_q call site below.
from vcoul import CoulombGeometry                                # noqa: E402


def _check_zeta_h5_matches_basis(zeta_h5_path, n_rmu, print_fn=print,
                                 *, lattice, fft_grid):
	"""Fail fast when ``tmp/zeta_q.h5`` belongs to a different ISDF basis.

	``tmp_dir`` is hardwired to ``<input_dir>/tmp`` and the ζ file is a fixed
	``zeta_q.h5`` -- unlike its sibling ``isdf_tensors_{n_rmu}.h5``, it is NOT
	namespaced by centroid count.  So two runs launched from the same directory
	with different ``centroids_file`` share one ζ file.  The writer opens it
	``mode='a'`` and only discovers the clash deep inside the slab write, as

	  ValueError: could not broadcast input array from shape (144,276,8603)
	                                          into shape (144,1194,8603)

	i.e. *after* the entire multi-hour ζ fit has already been computed and
	thrown away.  Check the precondition up front instead: it costs one HDF5
	header read and turns an hour of wasted compute into an actionable message.

	Three invariants, all off one header read:

	1. **μ extent.**  Historically this probed ``f['zeta_q']`` only — the
	   *legacy r-space* dataset name.  Every production run since the G-flat
	   migration writes ``zeta_q_G`` instead, so ``f.get('zeta_q')`` returned
	   ``None`` and the guard silently passed on exactly the files it was
	   written to protect.  Both names are probed now, and the probe is
	   :func:`zeta_loader.probe_zeta_file` rather than a copy of the dispatch
	   written out here: that copy, and its twin in :func:`_zeta_reuse_ok`,
	   are how one truth came to be spelled three times and two of the three
	   were wrong for months.
	2. **``zeta_is_done``.**  The writer stamps this ``False`` up front and
	   flips it via ``mark_zeta_done`` only after the last chunk lands.  It
	   was written but never read by anybody, so a ζ from a job that died
	   mid-write (the campaign produced several) was indistinguishable on
	   disk from a complete one.
	3. **Centroid grid.**  Two centroid sets of the *same* size on different
	   FFT grids pass (1) and produce silently wrong pair densities.
	"""
	if not os.path.exists(zeta_h5_path):
		return
	# ONE open, one pass, and it NEVER RAISES — which is the whole reason
	# this guard can run before the fit that is about to overwrite the
	# file.  ``probe.error`` is the ``f"{type(exc).__name__}: {exc}"`` this
	# site used to format itself, so the print below is unchanged.
	probe = probe_zeta_file(zeta_h5_path)
	if not probe.readable:
		# Unreadable/partial file: say so, then let the writer deal with it.
		# ``readable=False`` with the file present means exactly what the
		# ``except Exception`` here used to catch.
		log.info(f"  [zeta guard] could not read {zeta_h5_path} "
		         f"({probe.error}); continuing.")
		return
	existing = probe.mu_extent          # μ off the ζ BLOCK (dispatch: public API)
	zeta_done = probe.zeta_done         # isdf_header/zeta_is_done
	header_grid = probe.r_mu_fft_idx    # isdf_header/centroids/r_mu_fft_idx
	from file_io.isdf_header import refuse_isdf_lattice
	refuse_isdf_lattice(probe.centroid_lattice, off_box_lattice(lattice, fft_grid),
	                    zeta_h5_path)
	if existing is not None and existing != int(n_rmu):
		raise ValueError(
			f"{zeta_h5_path} holds a ζ for n_mu={existing}, but this run has "
			f"n_mu={n_rmu}.  tmp/ is derived from the input file's directory "
			f"and zeta_q.h5 is not namespaced by centroid count, so two runs "
			f"started from the same directory with different centroids_file "
			f"values collide here.  Give each run its own directory (put its "
			f"input file there), or move/delete the stale ζ.  Refusing now "
			f"rather than after the fit.")
	if zeta_done is False:
		log.info(
			f"  *** LORRAX SANITY: {zeta_h5_path} has zeta_is_done=False — "
			f"it was left behind by a ζ-fit that did NOT finish writing.  "
			f"This run will overwrite it, which is fine; but if you meant to "
			f"REUSE it, do not: its trailing q-blocks are undefined. ***")
	if header_grid is not None and header_grid.shape[0] != int(n_rmu):
		raise ValueError(
			f"{zeta_h5_path} isdf_header lists {header_grid.shape[0]} "
			f"centroids but this run has n_mu={n_rmu} — the header and the ζ "
			f"dataset in that file disagree, so it is corrupt.  Delete it.")
	if header_grid is not None and header_grid.size:
		fg = np.asarray(lattice, dtype=np.int64).reshape(3)
		# Centroid rows are bounded by the lattice they index (the FFT grid
		# for box cells); a row at or beyond it proves a different grid.
		if bool(np.any(header_grid.max(axis=0) >= fg)):
			raise ValueError(
				f"{zeta_h5_path} was built on a different FFT grid: its "
				f"centroid indices reach {tuple(header_grid.max(axis=0))} "
				f"but this run's grid is {tuple(int(v) for v in fg)}.  The "
				f"pair densities would be sampled at the wrong points.  "
				f"Delete the stale ζ or use a separate run directory.")


#: Bump when the provenance schema changes meaning (forces a refit of
#: every ζ stamped by an older LORRAX, rather than a false match).
_ZETA_PROVENANCE_SCHEMA = 2

# A restart/MPA receipt is deliberately not the raw zeta provenance JSON.
# That JSON owns two launch-local locator fields; the canonical WFN content
# fingerprint supersedes both when the fit crosses an artifact boundary.
CHARGE_ZETA_IDENTITY_SCHEME = (
	"charge-zeta-v1:canonical-provenance+bound-wfn")
_ZETA_PROVENANCE_LOCATOR_FIELDS = frozenset(("wfn_file", "wfn_bytes"))
#: Keys an older build stamped that carry no information about the fit.
#: ``distributed_lu`` named a transverse LU backend; the transverse factor is
#: the whole-tile local LU on every layout, and ``transverse_solver_kind``
#: records the factor the fit ran.  A stamp's retired keys are dropped
#: before reuse is judged and before the identity digest is formed.
_RETIRED_STAMP_KEYS = frozenset(("distributed_lu",))


def charge_zeta_identity(provenance_json, *, wfn,
		wfn_fingerprint_binding=None):
	"""Return the path-independent identity of one charge-zeta fit.

	The zeta provenance owner decides which fields are mere locators.  MPA and
	restart I/O receive only this opaque two-string receipt and therefore never
	maintain a second table of zeta semantics.  Every non-locator field remains
	in the digest, while the source WFN is represented by the incumbent
	``common.parallel_transport`` content identity.
	"""
	try:
		semantic = json.loads(str(provenance_json))
	except (TypeError, ValueError) as exc:
		raise ValueError(
			"charge_zeta_identity requires canonical zeta provenance JSON") from exc
	if not isinstance(semantic, dict):
		raise ValueError("charge_zeta_identity provenance must decode to an object")
	if int(semantic.get("schema", -1)) != _ZETA_PROVENANCE_SCHEMA:
		raise ValueError(
			"charge_zeta_identity requires current zeta provenance schema "
			f"{_ZETA_PROVENANCE_SCHEMA}; got {semantic.get('schema')!r}")
	for key in _ZETA_PROVENANCE_LOCATOR_FIELDS | _RETIRED_STAMP_KEYS:
		semantic.pop(key, None)
	from common.parallel_transport import (
		WFN_FINGERPRINT_SCHEME, fingerprint_from_binding, wfn_fingerprint)
	wfn_digest = (
		wfn_fingerprint(wfn) if wfn_fingerprint_binding is None else
		fingerprint_from_binding(wfn_fingerprint_binding, wfn))
	semantic["wfn_fingerprint_scheme"] = WFN_FINGERPRINT_SCHEME
	semantic["wfn_fingerprint"] = wfn_digest
	canonical = json.dumps(
		semantic, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
	digest = hashlib.sha256()
	digest.update(CHARGE_ZETA_IDENTITY_SCHEME.encode("ascii"))
	digest.update(b"\0")
	digest.update(canonical.encode("utf-8"))
	return {
		"scheme": CHARGE_ZETA_IDENTITY_SCHEME,
		"digest": digest.hexdigest(),
	}


def _zeta_fit_provenance(*, wfn, meta, cfg, band_range_left, band_range_right,
                         logical_band_stop, zeta_cutoff, zeta_vcoul_cutoff,
                         write_ibz_only, band_norms, vertex_mu_L=0,
                         carrier_bispinor=None, carrier_lift=None,
                         transverse_identity=None):
	"""Canonical JSON description of everything the ζ fit consumed.

	Every entry is an input that CHANGES ζ numerically.  Deliberately
	EXCLUDED: anything device-count dependent (``n_rmu_padded``, the chunk
	plan, the mesh shape) — ζ is device-count invariant by design (the
	2026-07 z_q invariance work), so a P=4 ζ is reusable at P=80 and
	including P would defeat the whole feature.

	Also excluded: the centroid table itself.  It is already on disk in
	full (``isdf_header/centroids/r_mu_fft_idx``) and is compared
	element-wise by :func:`_zeta_reuse_ok` — a hash here would only add a
	second, weaker check.

	``wfn_file`` is the RESOLVED path (``realpath``, not ``abspath``) and
	``wfn_bytes`` its size, which together identify the source WFN.h5
	without reading it.  Resolving matters because the fleet stages each
	leg behind its own directory or symlink: under ``abspath`` the same
	file arrived spelled differently on every launch, and the reuse check
	read that as a changed input.  ``_same_wfn_file`` re-resolves both
	sides at comparison time as well, so a stamp written before this line
	— which holds an unresolved path — is still read correctly.  mtime is
	deliberately NOT included: copying/restoring a WFN.h5 changes mtime
	without changing content, and a spurious multi-hour refit is a worse
	outcome than the (contrived) same-path-same-size-different-content
	case.

	``zeta_rcond`` records the input key, the only route to the
	conditioning cutoff.  ``zeta_ridge`` is retired and refused
	unless 0; it is still stamped (``repr(0.0)``) so stored stamps compare.

	``write_ibz_only`` is the REQUESTED value.  ``fit_zeta_to_h5`` may
	flip it off when the orbit-closure check fails — but that check is a
	deterministic function of (centroids, symmetry), both of which are
	pinned by other entries here, so the effective value is pinned too.

	``meta`` / ``vertex_mu_L`` select WHICH ζ file this stamp describes.
	A bispinor run writes FOUR ζ files from one configuration — the
	charge ζ (``meta``, ``vertex_mu_L=0``) and three transverse ζ
	(``meta_T``, ``vertex_mu_L ∈ {1,2,3}``) — so the same builder is
	called once per file with that file's own μ extent and vertex.  The
	stamps then differ in exactly the two entries that make the files
	different, and a ζ_T stamped for one vertex can never be reused as
	another.

	``band_range_*`` are the storage ranges handed to the fit.  Their right
	edge may include exact-zero mesh padding, so schema 2 stamps only the
	corresponding ``*_logical`` ranges, clipped at ``logical_band_stop``.
	That stop is the already-resolved ``zeta_nband`` when narrowed and
	``Meta.b_id_4_user`` otherwise.  A legacy schema-1 stamp has only the
	storage ranges and cannot prove whether its last rows were padding or
	physical bands; :func:`_zeta_reuse_ok` therefore fails it closed.

	``transverse_identity`` pins every raw-four-spinor ζ set to its transverse
	centroid table and solve gauge.  The explicit Pauli-reference charge fit is
	the one exception: that vertex consumes the same normalized two-spinor
	carrier as a scalar OFF run, so its transverse fields collapse to the OFF
	values and the bit-identical OFF charge ζ can be reused.  The three raw4
	transverse ζ receipts still pin the current basis independently.  Historical
	raw-charge stamps remain unchanged.  The identity is therefore still
	REQUIRED for a bispinor run even when this one charge stamp ignores it.
	"""
	import json
	if bool(cfg.bispinor) and not transverse_identity:
		raise ValueError(
			"_zeta_fit_provenance: cfg.bispinor is set but no "
			"transverse_identity was supplied.  A bispinor ζ stamp that "
			"omits the transverse centroid table / solver identity would "
			"let a rerun with a DIFFERENT centroids_file_current reuse "
			"this fit (Σ^B evaluated at the wrong r_μ).  Pass the dict "
			"built in fit_zeta's bispinor pre-flight.")
	_carrier_bispinor = bool(
		cfg.bispinor if carrier_bispinor is None else carrier_bispinor)
	_couple_transverse = bool(
		cfg.bispinor
		and not (int(vertex_mu_L) == 0 and not _carrier_bispinor))
	_ti = dict(transverse_identity or {}) if _couple_transverse else {}
	if float(cfg.backend.zeta_ridge) != 0.0:
		raise ValueError("zeta_ridge is retired (2026-09-25): the charge ζ solve is the rank-truncated pseudo-inverse and zeta_rcond sets its cut; remove the key.")
	# ``wfn._filename`` is the same source path fit_zeta_to_h5 copies
	# mf_header from — the authoritative identity of the ζ's input WFN.
	wfn_path = getattr(wfn, '_filename', None) or ''
	try:
		wfn_bytes = int(os.path.getsize(wfn_path)) if wfn_path else -1
	except OSError:
		wfn_bytes = -1
	bn = None
	if band_norms is not None:
		arr = np.asarray(band_norms, dtype=np.float64)
		bn = [int(arr.size), float(arr.sum()), float(arr.max()) if arr.size else 0.0]
	logical_band_stop = int(logical_band_stop)
	left_lo, left_hi = (int(v) for v in band_range_left)
	right_lo, right_hi = (int(v) for v in band_range_right)
	logical_left = [left_lo, min(left_hi, logical_band_stop)]
	logical_right = [right_lo, min(right_hi, logical_band_stop)]
	for name, logical, storage in (
			("left", logical_left, (left_lo, left_hi)),
			("right", logical_right, (right_lo, right_hi))):
		if logical[0] < 0 or logical[1] <= logical[0]:
			raise ValueError(
				f"_zeta_fit_provenance: invalid logical {name} fit range "
				f"{logical} from storage {storage} and "
				f"logical stop {logical_band_stop}.")
	prov = {
		'schema':               _ZETA_PROVENANCE_SCHEMA,
		'n_rmu':                int(meta.n_rmu),
		'band_range_left_logical':  logical_left,
		'band_range_right_logical': logical_right,
		'bispinor':             _carrier_bispinor,
		# The source WFN's spin structure (FILE nspinor, not meta.nspinor:
		# a bispinor run's ζ is fit from the 2-component file ψ, and
		# ``bispinor`` above already separates those stamps).  A ζ fit
		# from an nspinor=2 WFN reused by an nspinor=1 rerun at the same
		# (path, size) fingerprint would evaluate pair densities with the
		# wrong component count.  A stamp MISSING this key predates
		# scalar support, i.e. was fit at nspinor=2 —
		# ``_zeta_reuse_ok``'s legacy table says exactly that.
		'nspinor':              int(meta.nspinor_wfnfile),
		'zeta_cutoff_ry':       round(float(zeta_cutoff), 9),
		'bare_coulomb_cutoff':  round(float(zeta_vcoul_cutoff), 9),
		'zeta_ridge':           repr(cfg.backend.zeta_ridge),
		'zeta_rcond':           repr(cfg.backend.zeta_rcond),
		'charge_zeta_solve':    str(cfg.backend.charge_zeta_solve),
		# GAUGE of the charge-channel factor.  Every ζ fit applies a
		# whole-tile factor, stamped with its historical spelling
		# `replicated` so stored ζ stay reusable; a stamp from the deleted
		# distributed tier (block-cyclic pzheevd, a different gauge)
		# therefore refits.  A stamp MISSING this key is whole-tile.
		'distributed_zeta_solve': 'replicated',
		# TRANSVERSE solve family + cut: the ridge LU family is the only one,
		# so a fresh fit stamps ('ridge', None); a stamp from the deleted
		# rank_truncate family (a different gauge) therefore refits.  A stamp
		# MISSING these keys is a ridge-family fit.
		'transverse_zeta_solve': 'ridge',
		'transverse_zeta_rcond': None,
		# TRANSVERSE CHANNEL identity (2026-08-04, same reader-matrix
		# idiom as the two key generations above).  ζ reuse used to be
		# switched off for the whole bispinor run, so none of this had
		# anywhere to be recorded; with reuse live, everything that
		# changes a ζ_T has to be here or a wrong ζ_T gets reused.
		#   n_rmu_transverse         — the transverse μ extent.
		#   centroids_transverse_md5 — that table's CONTENT (same hash
		#       `_centroid_table_md5` stamps on the restart tensors): a
		#       regenerated centroids_file_current with the SAME count
		#       but different points is pattern #10 and passes a
		#       count-only check.
		#   transverse_solver_kind   — the factor the fit ran.  Route G
		#       (2026-09-24) applies a whole-tile factor per G tile, so it
		#       is always 'lu'; a stamp from the r-tile era that recorded a
		#       provider LU ('scalapack_lu' | 'cusolvermp_lu', a different
		#       gauge) therefore refits.
		# All three collapse to None on a non-bispinor deck (no transverse
		# channel ⇒ inert), so a charge-only rerun over a pre-2026-08-04
		# stamp reuses under the legacy-missing-key rule below.
		'n_rmu_transverse':     (int(_ti['n_rmu']) if _ti else None),
		'centroids_transverse_md5': (
			str(_ti['centroids_md5']) if _ti else None),
		'transverse_solver_kind': (
			str(_ti['solver_kind']) if _ti else None),
		'gamma_contract_mode':  str(cfg.backend.gamma_contract_mode),
		'write_ibz_only':       bool(write_ibz_only),
		'vertex_mu_L':          int(vertex_mu_L),
		'band_norms':           bn,
		'fft_grid':             [int(x) for x in np.asarray(meta.fft_grid).reshape(3)],
		'ecutwfc':              round(float(wfn.ecutwfc), 9),
		'ecutrho':              round(float(wfn.ecutrho), 9),
		# RESOLVED, not as-typed.  ``abspath`` only prepends the cwd; it
		# leaves every symlink in place, so the same WFN.h5 reached through
		# a per-run staging link stamped a different string on every launch
		# and the comparison below refit for a rename (2026-08-09).  See
		# :func:`_same_wfn_file` for the identity this key now carries and
		# for how a stamp written before this line is still read correctly.
		'wfn_file':             os.path.realpath(wfn_path) if wfn_path else '',
		'wfn_bytes':            wfn_bytes,
	}
	# Every bispinor zeta names its carrier (common.four_current_model), so a
	# zeta fit on another carrier -- the normalized RKB lift before
	# 2026-11-11 -- refits.
	if carrier_lift is not None:
		prov['bispinor_lift'] = str(carrier_lift)
	# Stamp only the path whose physics changed.  Equal-window charge fits and
	# every transverse fit retain their byte-identical schema-1 provenance;
	# an old asymmetric LR-only stamp lacks this non-legacy key and therefore
	# refits instead of entering the ordered LR+RL serving basis.
	if (int(vertex_mu_L) == 0
			and tuple(band_range_left) != tuple(band_range_right)):
		prov['charge_pair_training_domain'] = 'ordered_lr_plus_rl'
	# The current channels took the same completion on 2026-09-26; an older
	# LR-only transverse stamp lacks this key and refits.
	if (int(vertex_mu_L) != 0
			and tuple(band_range_left) != tuple(band_range_right)):
		prov['current_pair_training_domain'] = 'ordered_lr_plus_rl'
	if int(vertex_mu_L) != 0 and meta.current_basis_rows is not None:
		prov['current_fit_basis'] = 'circular'
	return json.dumps(prov, sort_keys=True)


def _wfn_path_identity(path):
	"""``(realpath, size, mtime_ns)`` for one recorded ``wfn_file`` string.

	Never raises.  A path taken off an old stamp routinely no longer
	exists — the run directory was cleaned, the staging link was torn
	down — and that is "cannot prove anything about this spelling", not
	an error.  The stat fields are ``None`` in that case and the caller
	decides what silence means.
	"""
	real = os.path.realpath(path) if path else ''
	try:
		st = os.stat(real)
	except OSError:
		return real, None, None
	return real, int(st.st_size), int(st.st_mtime_ns)


def _same_wfn_file(old_path, new_path, *, old_bytes=None, new_bytes=None):
	"""Do two recorded ``wfn_file`` spellings name the SAME WFN.h5?

	Returns ``(verdict, why)``; ``why`` is a sentence naming BOTH paths,
	because the only useful thing to say about a refusal here is which
	two files the run thinks it is choosing between.

	A path string is not an identity.  The fleet stages each leg's inputs
	behind its own directory or symlink, so one WFN.h5 arrives spelled a
	different way on every launch; comparing the strings charged a full
	ζ re-fit (16.81 GiB on the production deck) for a rename, on runs
	where every spelling resolved to the same bytes.  Identity is
	therefore taken in two steps, cheapest first:

	1. **Resolved name.**  ``os.path.realpath`` collapses symlinks and
	   ``..`` segments, which is every case the staging layout produces.
	2. **Same inode.**  Two spellings can survive step 1 and still be one
	   file — a bind mount, a hard link, two mount points onto the same
	   backing store.  ``os.path.samefile`` (device + inode) settles
	   those, and costs one ``stat`` each.

	Then the CONTENT stamp, which answers the different question: the
	name may be stable while the bytes behind it are not.  ``wfn_bytes``
	(the size recorded at fit time, passed in here) is compared against
	the size this run recorded for its own input, and the resolved file's
	size and mtime go into the refusal message so a real replacement is
	legible rather than mysterious.  The bound is the same one
	:func:`_zeta_fit_provenance` already declares: a same-size,
	same-path replacement is not caught, and a spurious multi-hour refit
	was judged the worse outcome than that contrived case.
	"""
	if not old_path or not new_path:
		return False, ("one of the two stamps records no WFN path at all "
		               f"(on-disk stamp {old_path!r}, this run {new_path!r})")
	old_real, old_size, old_mtime = _wfn_path_identity(old_path)
	new_real, new_size, new_mtime = _wfn_path_identity(new_path)
	_sizes_known = old_bytes is not None and new_bytes is not None
	if _sizes_known and int(old_bytes) != int(new_bytes):
		return False, (
			f"the on-disk stamp was fit from {old_path!r} at "
			f"{old_bytes} bytes and this run reads {new_path!r} at "
			f"{new_bytes} bytes — different files")
	if old_real != new_real:
		# Different resolved names, but possibly one file underneath.
		try:
			if os.path.samefile(old_real, new_real):
				return True, (f"{old_path!r} and {new_path!r} resolve to "
				              f"different names ({old_real!r}, {new_real!r}) "
				              f"but to the SAME file (device+inode)")
		except OSError:
			pass
		return False, (
			f"they name different files: the on-disk stamp was fit from "
			f"{old_path!r} (resolves to {old_real!r}, "
			f"{'missing' if old_size is None else f'{old_size} bytes'}) and "
			f"this run reads {new_path!r} (resolves to {new_real!r}, "
			f"{'missing' if new_size is None else f'{new_size} bytes'})")
	if new_size is None:
		# Both spell the same resolved name and neither can be stat'd.
		# The names agree and the recorded sizes agree, which is every
		# check this entry point has; say so rather than refit on absence.
		return True, (f"{old_path!r} and {new_path!r} both resolve to "
		              f"{new_real!r}, which is not present on this node — "
		              f"the recorded sizes agree, so the spellings are read "
		              f"as the same file")
	return True, (f"{old_path!r} and {new_path!r} both resolve to "
	              f"{new_real!r} ({new_size} bytes, mtime_ns {new_mtime})")


def _zeta_reuse_ok(zeta_h5_path, provenance_json, centroid_fft_idx,
                   print_fn=print, *, centroid_lattice, n_rmu_expected=None,
                   q_irr_is_full_identity=False):
	"""Can we skip the ζ fit and reuse ``zeta_h5_path`` as-is?

	Returns ``True`` only when EVERY one of these holds:

	  1. the file exists and its ``isdf_header`` is readable;
	  2. ``zeta_is_done`` is True (the writer flipped it after the last
	     H5Dwrite drained — a crashed fit leaves it False);
	  3. ``fit_provenance`` is present AND byte-identical to this run's —
	     with TWO named exceptions, both announced when they fire.  The
	     legacy-key table below: a stamp that differs ONLY by keys added
	     after it was written is read as having run each of those keys'
	     legacy value, so old run dirs stay reusable by a rerun that asks
	     for exactly those values while any other request refits, naming
	     the key.  And path SPELLING: ``wfn_file`` records a name, and one
	     file has many names, so two spellings that resolve to the same
	     file are not a difference (:func:`_same_wfn_file`) — while two
	     that resolve to different files refit, naming BOTH paths;
	  4. the on-disk centroid table equals this run's centroid rows, on
	     this run's lattice (``centroid_lattice``, the
	     ``file_io.isdf_header.off_box_lattice`` spelling: a file recording
	     another lattice is refused by the header reader, hence refit);
	  5. (``n_rmu_expected`` given) the ζ DATASET's μ extent equals it.
	     The header and the dataset are written by two different calls,
	     so a file can carry a good header over a ζ of the wrong shape.
	     :func:`_check_zeta_h5_matches_basis` RAISES on that for the
	     charge file; here the same probe only declines to reuse,
	     because a transverse ζ from a different centroid set is a
	     legitimate thing to overwrite and must not kill the run.

	Anything unexpected — missing attr, unreadable file, legacy header —
	returns False, i.e. REFIT.  Every failure mode costs compute; none
	costs correctness.  That asymmetry is the whole design: this cache
	sits in front of a multi-hour step whose silent misuse produced a
	−135 eV QP gap once already (job 7874375, the restart-window bug).
	"""
	if not os.path.exists(zeta_h5_path):
		return False
	try:
		from file_io.restart_bundle import (read_isdf_header)
		hdr = read_isdf_header(zeta_h5_path, centroid_lattice=centroid_lattice)
	except Exception as exc:
		log.info(f"    [zeta reuse] {zeta_h5_path}: unreadable isdf_header "
		         f"({exc}) — refitting.")
		return False
	if not bool(hdr.zeta_is_done):
		log.info(f"    [zeta reuse] {zeta_h5_path} is INCOMPLETE "
		         f"(zeta_is_done=False, i.e. a previous fit died mid-write) "
		         f"— refitting.")
		return False
	if hdr.fit_provenance is None:
		log.info(f"    [zeta reuse] {zeta_h5_path} carries no fit_provenance "
		         f"(written by an older LORRAX) — cannot verify what it was "
		         f"fit for, so refitting.")
		return False
	if str(hdr.fit_provenance) != str(provenance_json):
		import json
		try:
			old = json.loads(hdr.fit_provenance)
			new = json.loads(provenance_json)
			# Keys an older build stamped and this build no longer writes,
			# because they say nothing about the fit (_RETIRED_STAMP_KEYS):
			# drop them from the on-disk stamp before comparing.
			for _k in _RETIRED_STAMP_KEYS:
				old.pop(_k, None)
			if old.get('schema') != new.get('schema'):
				log.info(
					f"    [zeta reuse] {zeta_h5_path}: provenance schema "
					f"{old.get('schema')!r} on disk != {new.get('schema')!r} "
					"now.  Legacy stamps do not explicitly identify their "
					"logical fit ranges, so matching storage padding cannot "
					"prove equivalence — refitting.")
				return False
			# THREE distinct ways two stamps disagree, kept apart because
			# they get different verdicts (2026-08-04).  The earlier code
			# collapsed them into one value-difference list over the key
			# UNION, which silently mis-handled a key ADDED with a value
			# equal to its legacy default: `old.get(k) is None == new[k]`
			# put the key in NEITHER list, so the difference list came out
			# empty while the JSON strings still differed — and an empty
			# list fell through to the generic "fit under DIFFERENT
			# inputs" refit with an EMPTY "Changed:" detail.  That is a
			# spurious refit of every pre-2026-08-04 charge ζ, i.e. the
			# exact outcome this whole branch exists to prevent.  Caught
			# by tests/test_zeta_provenance_matrix.py.
			_added = sorted(set(new) - set(old))       # stamp predates key
			_dropped = sorted(set(old) - set(new))     # stamp is NEWER
			diff = sorted(k for k in (set(old) & set(new))
			              if old[k] != new[k])
			# PATH SPELLING IS NOT FILE IDENTITY (2026-08-09).  ``wfn_file``
			# is the one key whose value is a NAME rather than a number, and
			# a name has more than one spelling: the fleet stages each leg
			# behind its own directory or symlink, so the same WFN.h5 landed
			# in this list on every comparison and every such run paid a full
			# 16.81 GiB re-fit for a rename.  Resolve the two spellings and
			# ask what they actually name; a genuine difference stays in the
			# list (and is refused below naming BOTH paths), so this only
			# ever removes a difference that was never real.  Done BEFORE the
			# legacy-key exception so that a stamp which both predates a key
			# AND was written under a different spelling still reuses.
			if 'wfn_file' in diff:
				_same, _why = _same_wfn_file(
					old.get('wfn_file'), new.get('wfn_file'),
					old_bytes=old.get('wfn_bytes'),
					new_bytes=new.get('wfn_bytes'))
				if _same:
					log.info(f"    [zeta reuse] {zeta_h5_path}: the WFN path "
					         f"differs only in SPELLING — {_why}; not a "
					         f"reason to refit.")
					diff.remove('wfn_file')
				else:
					log.info(f"    [zeta reuse] {zeta_h5_path} was fit from a "
					         f"DIFFERENT WFN — {_why} — refitting.")
					return False
			# A q-IBZ REQUEST over the exact identity q table writes the same
			# rows, in the same order, as the historical full-BZ request.  Run20
			# was stamped ``write_ibz_only=false`` before the coupled-head
			# exception was removed; a new run correctly records the requested
			# ``true``.  Accept exactly that old-false/new-true difference only
			# when the caller has proved ``q_irr_full_idx == irr_idx_q ==
			# arange(nq)`` and the parent q table equals the full q table.  This
			# is a diagnosed storage equivalence, not an ignored provenance key.
			if (q_irr_is_full_identity
					and diff == ['write_ibz_only']
					and old.get('write_ibz_only') is False
					and new.get('write_ibz_only') is True):
				log.info(
					f"    [zeta reuse] {zeta_h5_path}: on-disk provenance "
					"records write_ibz_only=false while this run requests true, "
					"but SymMaps proves the q-IBZ is the full identity q table; "
					"the stored q rows and order are identical, so reuse is "
					"allowed without mutating the artifact.")
				diff.remove('write_ibz_only')
			detail = "; ".join(
				[f"{k}: on-disk={old.get(k)!r} now={new.get(k)!r}"
				 for k in diff]
				+ ([f"keys ADDED since the stamp: {', '.join(_added)}"]
				   if _added else [])
				+ ([f"keys the stamp has and this LORRAX does not write: "
				    f"{', '.join(_dropped)}"] if _dropped else []))
		except Exception:
			old = new = None
			diff = _added = _dropped = None
			detail = "(provenance unparseable)"
		# Legacy-stamp compatibility (owner-approved, 2026-08-01): a stamp
		# MISSING a key predates that key's feature, and every pre-feature
		# fit ran the feature's legacy value.  When the only differences
		# are such missing keys, reuse is allowed iff this run requests
		# exactly the legacy value for each (one-line notice); requesting
		# anything else IS a real mismatch — refit, naming the key.  The
		# These feature keys were all introduced within schema 1 and retain
		# their declared legacy meanings when BOTH stamps have the same
		# schema.  Schema-1 -> schema-2 is handled above and fails closed,
		# because no implied value can recover the missing logical band stop.
		# The asymmetric charge pair-domain key is deliberately absent from
		# this table: its old LR-only meaning is not reusable.  Keys and their
		# implied legacy values:
		#   distributed_zeta_solve  'replicated'  (the distributed tier's
		#       block-cyclic eigh is a different gauge — 2026-08-01)
		#   transverse_zeta_solve   'ridge'       (the rank_truncate
		#       family is a different transverse solve — 2026-08-01)
		#   transverse_zeta_rcond   None          (unused under ridge)
		#   n_rmu_transverse         None  ┐ 2026-08-04: ζ reuse was
		#   centroids_transverse_md5 None  │ charge-channel-only before,
		#   transverse_solver_kind   None  ┘ so a stamp lacking these
		#       three was written by a run
		#       whose reuse decision never consulted a transverse
		#       channel.  A non-bispinor rerun requests None for all
		#       three and reuses (they are inert without a transverse
		#       channel); a BISPINOR rerun requests real values and
		#       refits — the only safe reading, because such a stamp
		#       carries no evidence about the ζ_T files beside it and
		#       those ζ_T carry no stamp of their own at all.
		#   nspinor                 2     (2026-08-28: every ζ stamped
		#       before scalar support was fit from an nspinor=2 WFN —
		#       the tree refused nspinor=1 files — so an nspinor=2 rerun
		#       reuses a legacy stamp and an nspinor=1 rerun refits,
		#       naming the key.)
		_LEGACY_KEY_DEFAULTS = {
			'distributed_zeta_solve': 'replicated',
			'transverse_zeta_solve': 'ridge',
			'transverse_zeta_rcond': None,
			'n_rmu_transverse': None,
			'centroids_transverse_md5': None,
			'transverse_solver_kind': None,
			'nspinor': 2,
		}
		# The exception applies ONLY when the difference is entirely
		# "this stamp predates some keys": every key the two stamps share
		# agrees, nothing the stamp carries has been dropped, and every
		# added key has a declared legacy meaning.  A stamp carrying a key
		# this LORRAX no longer writes came from a NEWER build and gets no
		# exception — its meaning is unknown here.
		# The two stamps' BYTES differ but, after the path-spelling
		# resolution above, nothing they say differs.  This needs its own
		# arm: the legacy exception below requires a non-empty ``_added``,
		# so without this an all-spelling difference would fall through to
		# the generic refit with an EMPTY "Changed:" detail — the same
		# shape as the 2026-08-04 regression this branch already carries a
		# test for, and the same outcome (a refit for nothing).
		_only_spelling = (old is not None and not diff and not _added
		                  and not _dropped)
		_legacy_shaped = (
			old is not None and not diff and not _dropped and _added
			and all(k in _LEGACY_KEY_DEFAULTS for k in _added))
		if _only_spelling:
			pass
		elif _legacy_shaped:
			_mismatch = [k for k in _added
			             if new.get(k) != _LEGACY_KEY_DEFAULTS[k]]
			if not _mismatch:
				log.info(f"    [zeta reuse] {zeta_h5_path}: legacy stamp "
				         f"(missing {', '.join(_added)}) — this run requests "
				         f"the legacy value(s) those imply; reuse allowed.")
			else:
				_d2 = "; ".join(
					f"{k}: legacy-implied={_LEGACY_KEY_DEFAULTS[k]!r} "
					f"requested={new.get(k)!r}" for k in _mismatch)
				log.info(
					f"    [zeta reuse] {zeta_h5_path}: legacy stamp lacks "
					f"{', '.join(_added)} and this run requests a DIFFERENT "
					f"value than the legacy fit implies ({_d2}) — "
					f"refitting.")
				return False
		else:
			log.info(f"    [zeta reuse] {zeta_h5_path} was fit under "
			         f"DIFFERENT inputs — refitting.  Changed: {detail}")
			return False
	try:
		want = np.asarray(centroid_fft_idx, dtype=np.int32)
		got = np.asarray(hdr.r_mu_fft_idx, dtype=np.int32)
	except Exception:
		return False
	if want.shape != got.shape or not np.array_equal(want, got):
		log.info(f"    [zeta reuse] {zeta_h5_path} holds a DIFFERENT centroid "
		         f"set ({got.shape} vs {want.shape}) — refitting.")
		return False
	if n_rmu_expected is not None:
		# Header ≠ dataset: the two are written by separate calls
		# (write_isdf_header, then the SlabIO create/write), so a file
		# can pass every check above and still hold a ζ of the wrong
		# shape — e.g. a run killed after the header write, or a
		# transverse ζ left over from a different centroids_file_current.
		# Same entry point, same never-raising contract as
		# :func:`_check_zeta_h5_matches_basis` — this site and that one
		# were the two hand-written copies of the layout dispatch, and the
		# probe is the one copy now.  ``probe.error`` is the
		# ``f"{type(exc).__name__}: {exc}"`` this site used to format.
		_probe = probe_zeta_file(zeta_h5_path)
		if not _probe.readable:
			log.info(f"    [zeta reuse] {zeta_h5_path}: ζ dataset unreadable "
			         f"({_probe.error}) — refitting.")
			return False
		_ext = _probe.mu_extent
		if _ext is None:
			log.info(f"    [zeta reuse] {zeta_h5_path} has an isdf_header but "
			         f"NO ζ dataset (neither zeta_q_G nor zeta_q) — "
			         f"refitting.")
			return False
		if _ext != int(n_rmu_expected):
			log.info(f"    [zeta reuse] {zeta_h5_path} holds a ζ at "
			         f"n_mu={_ext} but this channel has "
			         f"n_mu={int(n_rmu_expected)} — refitting.")
			return False
	return True


def _transverse_wfn_data(wfn, sym, meta_T, cent_T_idx, cfg, mesh_xy,
                         band_slices, band_chunk_size, k_chunk_size=None,
                         faces=None, plan=None):
	"""Sample the current family's packed basis using the same raw-parent loader as charge.

	``faces`` = ``(psi_y, psi_x)`` from the fit's one ψ(G) read
	(``common.psi_G_store.load_parent_psi_G``); without them (every current
	ζ reused) the faces are sampled here.  ``plan`` is the family's typed
	parent transport when the fit planner already built it.
	"""
	from common.wfn_transforms import load_centroids_band_chunked, get_enk_bandrange
	from .wavefunction_bundle import (parent_faces, wavefunctions_face_from_restart,
	                                 build_packed_parent_green_carrier)
	representation = resolve_four_current_representation(cfg.bispinor, cfg.bispinor_gw)
	if plan is None:
		plan, _, _ = _prepare_parent_wavefunction_plan(
			cfg, meta_T, wfn, band_slices, sym=sym,
			centroid_indices=cent_T_idx, mesh_xy=mesh_xy)
	if faces is not None:
		psi_y, psi_x = faces
	else:
		with timing.section("gw_jax.load_centroid_wfns_current"):
			psi_y, psi_x = load_centroids_band_chunked(
				wfn, sym, meta_T, cent_T_idx, True, mesh_xy,
				band_range=band_slices.full_range, band_chunk_size=int(band_chunk_size),
				k_chunk_size=k_chunk_size, bispinor_lift=representation.current_lift,
				k_domain=sym.parent_k_domain)
	nmu, mun = parent_faces(psi_y, psi_x, mesh_xy=mesh_xy,
	                         layout="face")
	psi_y = psi_x = None
	enk, _ = get_enk_bandrange(wfn, sym, band_slices.full_range,
	                         (band_slices.b1, band_slices.b3), nspinor=4)
	wfns = wavefunctions_face_from_restart(
		None, None, layout="face",
		enk_full=enk, slices=band_slices, mesh_xy=mesh_xy)
	carrier = build_packed_parent_green_carrier(
		wfns, nmu, mun, plan=plan, mesh_xy=mesh_xy)
	return dict(meta=meta_T, centroid_indices=cent_T_idx, green_parent=carrier)


def resolve_zeta_fit_edge(band_slices, zeta_nband):
	"""The ζ-fit edge this run actually gets: an int that NARROWS, or ``None``.

	**One resolver, three consumers, one banner.**  ``zeta_nband`` is a
	LOGICAL band count written in a deck; the edge the fit is handed is
	``band_slices.b4``, that count rounded up to the world size.  Those two
	numbers differ on every deck whose ``nband`` does not divide the process
	count, and until 2026-08-22 the difference was resolved in the parser,
	which cannot see ``b4``:

	    P=4, deck ``nband = zeta_nband = 14``  ->  parser erased the key as
	    "redundant"  ->  fit ran on [0,16)  ->  refused, because band 16 cuts
	    a multiplet.  The deck had asked for 14.
	    (JID 57152792, ``runs/Si_scalar/11_scalar_v_rootcause_20260817/``)

	So the comparison is made HERE, against the padded edge:

	* ``None``               -> follow the loaded window; ``b4`` passes through
	  untouched and the fit is bit-identical to every pre-2026-08-11 deck.
	* ``== band_slices.b4``  -> the request IS the loaded window.  Nothing to
	  narrow, so it collapses to the same "follow" path — this is the case the
	  parser used to catch, and it still behaves identically whenever the
	  deck's ``nband`` divides the world size.
	* anything else          -> an explicit narrowing, honoured exactly.  Note
	  this includes ``zeta_nband == nband < b4``: the deck named an edge, and
	  :func:`zeta_fit_band_ranges` does not re-apply the pad to a requested
	  edge ("honoured exactly or refused" — see its own docstring).

	Pure and jax-free, so it is testable without a mesh; it takes
	``band_slices`` rather than a config because ``b4`` is the only thing it
	is allowed to compare against.
	"""
	if zeta_nband is None:
		return None
	edge = int(zeta_nband)
	if edge == int(band_slices.b4):
		return None
	return edge


def zeta_fit_band_ranges(band_slices, zeta_nband, *, log=print):
	"""The two band ranges the ISDF ζ fit runs on: ``(left, right)``.

	``left = (b0, b3)`` (all occupied + the Σ conduction window) and
	``right = (b0, b4)`` (every band the χ0/Σ sums reach).  Both start at
	band 0: every occupied state sits on both legs, so the deep×deep pairs,
	each deep band's own |ψ_n|² among them, are fitted.  Until 2026-09-26
	the right leg started at ``b1 = nocc − nval``, and a deck with
	``nval < nocc`` left the block [0, b1)² unfitted while Σ still reported
	those rows (reports/audits_2026-09-25/PAIRS.md).  With ``nval == nocc``
	``b1 == b0`` and the ranges are unchanged.  ``zeta_nband is None``
	returns exactly those two tuples; ``b4`` is the PADDED edge and is passed
	through untouched.

	THE DECOUPLING.  ``b4`` is the top of the χ0/Σ band sum AND, until today,
	the top of the window ζ was fitted on.  The two want opposite things.  The
	fit wants a NARROW window: the per-Q ζ refit ``bse.exciton_bands`` runs for
	a dense exciton band path reaches its target Q through an htransform
	Galerkin representation whose rank bound is ``n_μ·n_s ≥ nk·nb``, and on the
	Si 4×4×4 / 2628-centroid parent the measured capacity point is nb ≈ 52
	(``build_fH_R``'s orthonormality gate reads 3.44e-07 at nb 52 against a
	1.0e-06 cap, and 3.47e-06 at nb 60).  The band sum wants a WIDE one.  With
	one key for both, narrowing ``nband`` to serve the fit also truncated the
	sum — ``BandSlices`` requires b3 ≤ b4, so ``ncond`` had to come down with
	it — and moved every quasiparticle level by ~222 meV median over the 4v8c
	window (48 meV in the direct gap) for reasons that are not about the ζ
	basis at all (``tests/known_failures/2026-08-11-narrowed-zeta-window-\
clears-fh-and-the-tile-null-still-refuses.md`` §3).

	``zeta_nband`` narrows ONLY the fit; the caller's ``band_slices`` — and so
	χ0, Σ and the restart bundle's band axis — are untouched.

	THE PAD IS DELIBERATELY NOT RE-APPLIED.  ``b4`` is
	``round_up(nband, world_size)`` because the band axis has to divide the
	device mesh for the sharded readers that FILL it.  This edge only SLICES an
	array that already exists, and rounding it up would move a
	degeneracy-checked edge to a different, unchecked one whenever the world
	size changed — a physical band window that depends on the process count is
	exactly what ``Meta``'s own pad note is careful to keep out of the physics.
	A requested edge is honoured exactly or refused.

	THE SIZING RULE, STATED RATHER THAN INHERITED (2026-08-16, the χ/Σ split).
	The fit's right range tops out at ``b4``, and ``b4`` is the padded top of
	``max(number_bands_chi, number_bands_sigma)``.  That ``max`` is not an
	implementation convenience — it is the guard against a documented
	eV-scale failure.  ``docs/theory/isdf-exchange-accuracy.md``
	records a run whose ISDF window was clamped to a SMALL band range and used
	for a large one: QP gap **0.36 eV where the answer is 3.1–3.7 eV**, with a
	NEGATIVE ``eqp1``, passing every gate in the suite (el_compare 1.9e-11, H0
	3.9e-5, W Dyson 1.9e-14, Σ_X within 0.03 %) because every one of them is
	upstream of or orthogonal to Σ_c.  Re-selecting the SAME NUMBER of
	centroids against a representative window moved the gap monotonically to
	3.14 / 3.72 eV.

	So: the interpolation basis must span the pair densities of whichever
	consumer reaches higher.  Sizing it by the SMALLER count would rebuild
	exactly that failure, one index over — χ0 or Σ (whichever is the larger)
	would consume pair densities the basis was never fitted to represent, and
	nothing downstream would notice.  :func:`assert_isdf_window_is_the_max`
	states the invariant where it can fail; this is why.
	"""
	left = (band_slices.b0, band_slices.b3)
	right = (band_slices.b0, band_slices.b4)
	if zeta_nband is None:
		return left, right
	b4_zeta = int(zeta_nband)
	if not (band_slices.b1 < b4_zeta <= band_slices.b4):
		raise ValueError(
			f"zeta_nband={b4_zeta} is outside the band window this run holds: "
			f"the Σ window starts at b1={band_slices.b1} and the "
			f"centroid ψ spans [b0, b4) = [{band_slices.b0}, "
			f"{band_slices.b4}).  zeta_nband can only NARROW the ζ-fit "
			f"window; it cannot move it outside the loaded bands.")
	assert_qp_matrix_fitted(band_slices, b4_zeta)
	left = (band_slices.b0, band_slices.b3)
	right = (band_slices.b0, b4_zeta)
	log(f"    ζ-fit window DECOUPLED from the band sum: logical physical "
	    f"edge zeta_nband={b4_zeta}; the loaded band carrier ends at "
	    f"b4={band_slices.b4} (any tail above the logical loaded extent is "
	    f"exact-zero mesh padding).  ζ is fitted on left {left} x right "
	    f"{right}.")
	return left, right


def assert_qp_matrix_fitted(band_slices, zeta_left_top):
	"""Refuse a QP matrix that reaches past the ζ fit's left range (owner, 2026-09-28).

	The ζ fit is least squares on pairs ψ_i*ψ_j with i in the left range
	[b0, zeta_left_top).  A QP-matrix state above that edge carries Σ built on
	pairs the fit never saw and mixes into fitted states: "if it's not fitted
	correctly by the isdf lstsq fitting it's not correct".  One check, one
	name; it replaces the warning that let ``zeta_nband < b3`` run.
	"""
	b3, top = int(band_slices.b3), int(zeta_left_top)
	if b3 > top:
		raise ValueError(
			f"GATE qp_matrix_zeta_left: the QP matrix [{int(band_slices.b0)}, {b3}) "
			f"reaches past the ζ fit's left range [{int(band_slices.b0)}, {top}); "
			f"bands [{top}, {b3}) would carry Σ on unfitted pairs.  Raise "
			f"zeta_nband to at least {b3} or lower ncond to {top - int(band_slices.b2)}.")



class ZetaFitWindowDropsOccupiedError(ValueError):
	"""A ζ-fit leg misses occupied bands, so their pair densities go unfitted."""


def assert_zeta_fit_keeps_occupied(band_slices, band_range_left,
                                   band_range_right):
	"""Refuse a ζ-fit window whose left or right leg drops an occupied band.

	The owner's rule (PAIRS audit, 2026-09-26): the left leg is every
	occupied state plus the Σ conduction window, the right leg every band in
	the sums.  Both legs must therefore start at ``b0`` and reach ``b2``
	(nocc); otherwise pairs of the dropped occupied bands, including their
	own densities |ψ_n|², are never fitted while Σ still reports their rows.
	"""
	b0, b2 = int(band_slices.b0), int(band_slices.b2)
	for name, (lo, hi) in (("left", band_range_left),
	                       ("right", band_range_right)):
		if int(lo) > b0 or int(hi) < b2:
			raise ZetaFitWindowDropsOccupiedError(
				f"ZetaFitWindowDropsOccupiedError: the ζ-fit {name} leg "
				f"[{int(lo)}, {int(hi)}) does not hold every occupied band "
				f"[{b0}, {b2}).  The pair densities of the dropped bands would "
				f"never be fitted.  Both legs must start at band {b0} and "
				f"reach nocc={b2}.")

def check_zeta_fit_windows(energies, band_range_left, band_range_right,
                           zeta_nband, logical_band_stop, *, log=print):
	"""ARE THESE TWO WINDOWS POINT-GROUP-INVARIANT SUBSPACES?

	The guard already exists — ``common.band_degeneracy`` — and the BSE has
	called it since 2026-08-10.  The ζ fit never did, and this is the seam
	where it matters most: ζ is what the IBZ cascade unfolds, so a window that
	is not invariant here breaks the k-star identity for EVERY object built on
	ζ, W included, and Σ_x first of all.

	Why a rotation is the reason: the cascade builds the full BZ by rotating
	the wedge, and a rotation sends ψ_n(k) into a combination of its
	DEGENERATE PARTNERS at Sk.  A window containing half a multiplet therefore
	has a rotation image that leaves it, and the pair space it represents is
	not invariant.  This is ``common/rank_criterion``'s story one index over —
	except that a band degeneracy is EXACT, so unlike a spectral cut there is
	no tolerance to tune.

	MEASURED, Si 6×6×6, on the stock windows (nval 8 / ncond 52 / nband 60 →
	left [0,60), right [0,60)); the top edge cuts a 4-fold manifold (bands
	59..62) at 4 of the 16 wedge k, keeping 2 and dropping 2:

	    nband=60 (open)     Σ_x star spread 0.0640 meV   Σ_c 38.785 meV
	    nband=68 (closed)   Σ_x star spread 0.0000 meV   Σ_c  0.083 meV

	and λ_max(C_q) — an exact star invariant — goes from star-constant only to
	1e-4 to star-constant to 1e-10, which is the 4×4×4 anchor's own level.  The
	ζ rank truncation still fires on all 216 q in the closed arm, which is what
	rules the truncation out as the cause.
	``tests/known_failures/2026-08-10-ibz-cascade-vs-full-bz-sigma-6x6x6.md``

	STRICT AT THE CONSUMER.  A cut edge is not made safer by having arrived
	through an old ``nband``/``ncond`` key.  Scalar-Si c192 gave the missing
	discriminator on 2026-08-17: the same WFN and centroids at fit edge 12 had
	``V(q)-conj(V(-q)) = 9.691e-2``, while moving only the edge to the closed
	band 14 gave ``2.685e-8``.  The wavefunction prefix itself failed TRS
	subspace closure by 3.79e-1 at edge 12 and passed at 3.50e-9 at edge 14;
	the full degenerate blocks passed at 4.86e-9.  On that controlled pair the
	fit window is the first broken object.  This does not claim that every
	reciprocity residual has that one cause: the 648-centroid production fit
	retains a separate q-unfold spatial-realization defect even at a closed
	window, handled at the q-grid owning site rather than weakened here.
	Every fit edge therefore uses ``strict`` and refuses before the expensive
	fit.  This matches :mod:`common.band_degeneracy`'s owner-selected default;
	the old warning-only grandfather clause is removed.

	A fit ending at the LAST band stored in WFN.h5 is also refused.  The
	outer-edge ``+inf`` convention only means "nothing beyond this ARRAY"; it
	does not prove the physical multiplet ended there.  The scalar-Si 60-band
	production WFN demonstrates the distinction: its occupied density passed
	all 48 spatial operations at 5.43e-10, yet the selected 60-band prefix had
	wavefunction-level little-group residual 9.96e-1 and produced V reciprocity
	3.280e-2.  A WFN
	with at least one spare band makes the top gap measurable.  Without that
	spare, closure is absent evidence, not a pass.

	The fit ranges themselves retain mesh padding, but pad bands are exact-zero
	storage slots, not a physical subspace.  ``logical_band_stop`` is therefore
	the upper edge certified here; it is ``zeta_nband`` when explicitly narrowed
	and otherwise the unpadded maximum band count held by ``Meta``.
	"""
	if energies is None:
		log("  [band window] closure NOT CHECKED: this loader exposes no "
		    "`energies`.  That is an absence, not a pass.")
		return
	from common import band_degeneracy as _bd
	enk = np.asarray(energies)[0]
	# `enk` is `energies[0]` -- the loader's WHOLE ladder, not the zeta
	# window -- which is what lets this seam see that the window's own
	# edge slices.  Handing it the window instead would report +inf and
	# certify the cut (band_degeneracy.boundary_min_gaps, 2026-08-15).
	gaps = _bd.boundary_min_gaps(enk, is_full_spectrum=True)
	def _physical_hi(hi_storage):
		hi_storage = int(hi_storage)
		if (hi_storage == int(band_range_right[1])
				and hi_storage > int(logical_band_stop)):
			return int(logical_band_stop)
		return hi_storage
	for lo, hi_storage, what in (
			(band_range_left[0], band_range_left[1], "ISDF left window"),
			(band_range_right[0], band_range_right[1], "ISDF right window")):
		hi = _physical_hi(hi_storage)
		if int(hi) >= int(enk.shape[1]):
			raise _bd.BandWindowDegeneracyError(
				f"[band-window] {what} (the ζ fit's pair space): upper "
				f"boundary band {int(hi)} reaches the available WFN extent "
				f"({int(enk.shape[1])} bands), so its degeneracy closure cannot "
				f"be checked.  The outer-array boundary cuts nothing in the "
				f"stored table but may still cut a physical multiplet.  Regenerate "
				f"WFN.h5 with at least one spare band above {int(hi)}, then rerun; "
				f"a fit window is accepted only when its upper gap is measured.")
		_bd.check_band_window(
			enk, int(lo), int(hi), mode="strict",
			log=log,
			where=(f"{what} (the ζ fit's pair space)"
			       + (f" — deck key zeta_nband={zeta_nband}"
			          if zeta_nband is not None and int(hi) == int(zeta_nband)
			          else "")))
	# Print the number even when it is fine: "no news" and "a good number"
	# must not look alike (preamble measurement rule 10).
	edges = sorted({_physical_hi(band_range_left[1]),
	                int(band_range_right[0]),
	                _physical_hi(band_range_right[1])})
	log("    ζ band-window closure: " + ", ".join(
		f"edge {b} min gap {gaps[b] * 13605.693122994:.3g} meV"
		if b < len(gaps) and np.isfinite(gaps[b])
		else f"edge {b} exempt (cuts nothing)"
		for b in edges))


def assert_isdf_window_is_the_max(band_slices, band_range_right, zeta_nband,
								  *, meta, log=print):
	"""THE SIZING RULE, ENFORCED AT THE SEAM THAT CONSUMES IT.

	*The ISDF basis must span the band window its consumers actually reach.*
	With one band count that was automatic.  With two it is a ``max``, and a
	``max`` that is only implied by how ``b4`` happens to be computed is one
	refactor away from being the ``min``.

	WHAT IT COSTS TO GET WRONG, measured, not feared.
	``docs/theory/isdf-exchange-accuracy.md``: a run whose ISDF
	window was clamped to a small band range and then used for a large one
	returned a QP gap of **0.36 eV** where the answer is **3.1–3.7 eV**, with
	a NEGATIVE ``eqp1`` fundamental gap — and **passed every gate the project
	runs**, because all of them are upstream of or orthogonal to Σ_c
	(el_compare 1.86e-11 eV, gate_h0 3.9e-5 eV, W Dyson residual 1.9e-14,
	density/TRS 1.3e-14, bare Σ_X within 0.03 %, head fit 0.026 %).  The fix
	was to re-select the SAME NUMBER of centroids against a representative
	window; the gap then moved monotonically to 3.135 / 3.723 eV.  So this is
	a class of error that is invisible to everything except a check placed
	exactly here.

	THREE THINGS ARE CHECKED, and they are different questions:

	1. With no explicit narrowing, the fit's STORAGE range tops out at
	   ``max(b4_chi, b4_sigma)`` (== ``b4``, the padded carrier edge).  Its
	   PHYSICAL top is instead the logical count owned by
	   ``Meta.b_id_4_{chi,sigma}_user``.  ``load_centroids_band_chunked``
	   makes the difference exact-zero ψ, so carrier padding is inert and is
	   never called a physical band sum here.
	2. If ``zeta_nband`` narrows the fit BELOW either band sum's top, the
	   consumer above it is running on an EXTRAPOLATED ζ basis.  Reported per
	   consumer, loudly, and named — narrowing is a legitimate request
	   (``zeta_nband`` exists for the BSE's Galerkin capacity bound) but it
	   must never be silent about which sum it undercuts.
	3. The window and the count that set it are logged unconditionally, so
	   "no news" and "a good number" do not look alike.
	"""
	carrier_top = int(band_range_right[1])
	b4_chi, b4_sigma = int(band_slices.b4_chi), int(band_slices.b4_sigma)
	expected_carrier = max(b4_chi, b4_sigma)
	logical_chi = int(meta.b_id_4_chi_user)
	logical_sigma = int(meta.b_id_4_sigma_user)
	expected_logical = max(logical_chi, logical_sigma)

	# ``Meta`` owns the logical-versus-carrier relation.  Assert that the
	# BandSlices handed to this seam still describes that same Meta rather than
	# silently accepting two independently plausible windows.
	if ((logical_chi, logical_sigma) !=
			(min(b4_chi, int(meta.b_id_4_user)),
			 min(b4_sigma, int(meta.b_id_4_user)))):
		raise ValueError(
			"ISDF ζ-fit received BandSlices and Meta with inconsistent logical "
			"χ/Σ tops; the diagnostic cannot establish which carrier rows are "
			"physical.  Build both through the canonical Meta/BandSlices path.")
	if zeta_nband is None and carrier_top != expected_carrier:
		raise ValueError(
			f"ISDF ζ-fit carrier top is {carrier_top} but the loaded band "
			f"carriers reach max(chi={b4_chi}, sigma={b4_sigma}) = "
			f"{expected_carrier}.  The "
			f"interpolation basis MUST span the pair densities of whichever "
			f"consumer reaches higher; a basis fitted to the smaller window "
			f"and used for the larger one is the 0.36 eV / negative-gap "
			f"failure in docs/theory/isdf-exchange-accuracy.md, "
			f"which passed every gate in the suite.  This is a code defect, "
			f"not a deck error.")
	if zeta_nband is not None and carrier_top > expected_logical:
		raise ValueError(
			f"zeta_nband={carrier_top} exceeds the logical loaded band top "
			f"{expected_logical}; [{expected_logical}, {expected_carrier}) is "
			"an exact-zero mesh carrier pad, not physical bands.  Request the "
			"logical edge or omit zeta_nband to follow the padded carrier.")
	physical_top = min(carrier_top, expected_logical)
	source = ("tied" if logical_chi == logical_sigma
	          else ("number_bands_chi" if logical_chi > logical_sigma
	                else "number_bands_sigma"))
	pad_note = (
		f"; loaded carrier top {expected_carrier}, exact-zero inert pad "
		f"[{expected_logical}, {expected_carrier})"
		if expected_carrier > expected_logical else "")
	log(f"    ζ-fit physical window top {physical_top} bands "
	    f"(logical band sums reach chi {logical_chi}, sigma {logical_sigma}; "
	    f"the max is set by {source}{pad_note})"
	    + ("" if physical_top == expected_logical
	       else f", NARROWED from {expected_logical} by deck key "
	            f"zeta_nband={carrier_top}"))
	if zeta_nband is not None:
		for edge, what, key in (
				(logical_chi, "χ0/W band sum", "number_bands_chi"),
				(logical_sigma, "Σ band sum", "number_bands_sigma")):
			if physical_top < edge:
				log(f"    *** zeta_nband={physical_top} is BELOW the {what}'s top "
				    f"({key} → band {edge}).  Bands [{physical_top}, {edge}) "
				    f"of that "
				    f"sum are built on pair densities whose ζ basis was "
				    f"never fitted to them — the basis is EXTRAPOLATED "
				    f"there.  This is the mechanism behind the 0.36 eV gap "
				    f"in docs/theory/isdf-exchange-accuracy.md; it "
				    f"is permitted because you asked for it by name, and it "
				    f"is not checked by any other gate. ***")


def check_band_extrapolation_floor(cfg, band_slices, meta):
	"""Refuse a run whose Σ band sum cannot carry ``use_band_extrapolation``.

	Runs at startup, beside :func:`check_band_sum_degeneracy`, so a deck with
	``number_bands_sigma < 2 n_occ`` refuses before the ζ fit and the W build
	rather than at the Σ stage.  The rule and its message have one owner,
	``gw.band_extrapolation.require_extrapolation_band_floor``; a run with no
	consuming stage (PPM, or scalar MPA) never reads the key and is not checked.
	"""
	from .band_extrapolation import require_extrapolation_band_floor
	from .gw_config import (band_extrapolation_is_consumable,
	                        mpa_sigma_runs_scalar_executor, sigma_stage_modes)
	if not bool(cfg.sigma.band_extrapolation):
		return
	if not band_extrapolation_is_consumable(
			sigma_stage_modes(cfg), scalar_mpa=mpa_sigma_runs_scalar_executor(cfg)):
		return
	b0 = int(band_slices.b0)
	require_extrapolation_band_floor(
		int(band_slices.b2) - b0,
		int(meta.b_id_4_sigma_user or band_slices.b4) - b0)


def check_band_sum_degeneracy(wfn, cfg, band_slices, *, log=print):
	"""Do the χ and Σ band-sum tops each cut a clean multiplet boundary?

	SAME QUESTION AS ``check_zeta_fit_windows``, ONE INDEX OVER, and the same
	answer for the same reason: a band sum truncated inside a degenerate
	multiplet keeps half an irrep, and half a multiplet is not a subspace of
	anything.  Measured on the Si 4×4×4 SOC deck, ``nband = 60`` slices a
	multiplet and costs **1.957 meV of within-star Σ spread** — a quantity
	that is exactly zero when the cut is clean (floor 0.0010 meV).  Star
	covariance is an identity, not a convergence parameter, so that spread is
	an error with no knob to reduce it.

	MODE, AND WHY IT IS NOT UNIFORM — the same grandfather clause
	``check_zeta_fit_windows`` documents, and for the same census reason:

	* An edge that arrives through the UMBRELLA (``number_bands`` / the
	  transitional ``nband``) is checked ``snap`` — reported loudly, never
	  fatal.  Every deck in the tree sits on such an edge, chosen before this
	  check existed; flipping them to ``strict`` would refuse decks that have
	  been producing frozen references for months, and it would also break
	  the bit-identity claim this feature is required to hold (a refusal is
	  not a byte-identical ``eqp0.dat``).
	* An edge the deck NAMED — ``number_bands_chi`` or
	  ``number_bands_sigma`` — REFUSES.  Naming one of these keys is a
	  brand-new, explicit request for a specific edge on a deck that by
	  construction has no history, which is precisely the argument that made
	  ``zeta_nband``'s edge strict on 2026-08-11.

	The two counts are checked
	INDEPENDENTLY and the message names the legal edges for the one that
	failed, so a deck with two bad edges learns about both.
	"""
	from common import band_degeneracy as _bd
	energies = getattr(wfn, "energies", None)
	if energies is None:
		log("  [band sum] closure NOT CHECKED: this loader exposes no "
		    "`energies`.  That is an absence, not a pass.")
		return
	enk = np.asarray(energies)[0]
	nb = int(enk.shape[1])
	# ``enk`` is ``wfn.energies``, the UNTRUNCATED mean-field ladder -- not
	# the Sigma window.  That is exactly the pattern b27f98c3's docstring
	# prescribes ("pass the untruncated ladder and the window bounds"):
	# the edges checked below (b4_chi, b4_sigma) are WINDOW bounds, and the
	# only array that can say whether they slice a multiplet is the full
	# ladder.  Same array and same answer as gw_init.py's other call site.
	gaps = _bd.boundary_min_gaps(enk, is_full_spectrum=True)
	for edge, key, what in (
			(int(band_slices.b4_chi), "number_bands_chi", "chi0/W band sum"),
			(int(band_slices.b4_sigma), "number_bands_sigma",
			 "Sigma band sum")):
		named = key in cfg.bands.named
		mode = "strict" if named else "snap"
		# The PADDED edge cuts nothing real: ψ above b_id_4_user is zero, so
		# the boundary there is between a real band and a pad band and the
		# gap is meaningless.  Ask about the LOGICAL count instead, which is
		# what the physics truncates at.
		logical = min(edge, int(cfg.bands.chi if key.endswith("chi")
		                        else cfg.bands.sigma))
		if logical >= nb:
			detail = (
				f"{what} is truncated at {logical} bands, exactly at/past the "
				f"{nb}-band WFN extent.  Multiplet closure is NOT CHECKABLE: "
				"the next physical band is absent, so this is absence of evidence, "
				"not a clean boundary.  Supply a WFN with at least one spare band "
				"above this sum edge to certify it.")
			if mode == "strict":
				raise _bd.BandWindowDegeneracyError(
					f"{detail}  This edge was requested BY NAME (`{key}` = "
					f"{logical}), so unverifiable closure is refused.  Increase the "
					f"WFN band count or choose a lower certified `{key}`.")
			log(f"    *** {detail}  Continuing because this legacy umbrella "
			    "edge is grandfathered to a warning. ***")
			continue
		gap_mev = float(gaps[logical]) * 13605.693122994
		if gap_mev > _bd.DEGENERACY_TOL_RY * 13605.693122994:
			log(f"    {what} edge {logical} clean: min gap "
			    f"{gap_mev:.3g} meV.")
			continue
		legal = [b for b in range(int(band_slices.b2) + 1, nb)
		         if gaps[b] > _bd.DEGENERACY_TOL_RY]
		near = ([b for b in legal if b <= logical][-3:]
		        + [b for b in legal if b > logical][:3])
		detail = (
			f"{what} is truncated at {logical} bands, and that boundary "
			f"SPLITS A DEGENERATE MULTIPLET: the tightest gap across it "
			f"anywhere in the BZ is {gap_mev:.4g} meV, against a "
			f"{_bd.DEGENERACY_TOL_RY * 13605.693122994:.3g} meV tolerance.  "
			f"Half a multiplet is not a symmetry-adapted subspace; on the Si "
			f"4x4x4 SOC deck a sliced band sum cost 1.957 meV of within-star "
			f"Sigma spread, which is an identity violation and has no "
			f"convergence knob.  Legal edges for THIS count near {logical}: "
			f"{near or 'none in range'}.")
		if mode == "snap":
			# THROUGH ``sanity.warn``, not a bare log line.  This branch is
			# the one that measures a defect and PROCEEDS, and until now its
			# output carried none of the markers the rest of the tree's
			# failure signatures use: a log grep for `*** LORRAX SANITY
			# FAILURE` -- the token every other gate emits and every log
			# triage grep looks for -- came back clean on a run whose band
			# sum was measurably sliced.  MEASURED consequence on the Si
			# 4x4x4 SOC anchor: within-star Sigma spread 1.957 meV at
			# nband=60 against exactly 0.0000 meV at the degeneracy-clean
			# nband=40 and 36, same centroids and same zeta_rcond, only the
			# edge moving.  ``LORRAX_SANITY=strict`` now stops the run here,
			# which is what a regression gate wants; the default still
			# continues, because flipping the umbrella grandfather clause to
			# a refusal would refuse decks that have been producing frozen
			# references for months and is the OWNER's call, not this
			# guard's.
			from common import sanity
			sanity.warn(
				f"{detail}  Continuing: "
				f"this edge arrived through the umbrella `number_bands`, "
				f"which is grandfathered to a warning.  Set `{key}` "
				f"explicitly to have it enforced.",
				print_fn=log)
		else:
			raise _bd.BandWindowDegeneracyError(
				f"{detail}  This edge was requested BY NAME (`{key}` = "
				f"{logical}), so it is enforced rather than warned about.  "
				f"Set `{key}` to one of the legal edges above.")


@dataclass(frozen=True)
class _ZetaFitContract:
	"""Host-only identities and canonical per-channel zeta reuse verdicts."""

	zeta_h5_path: str
	band_range_left: tuple[int, int]
	band_range_right: tuple[int, int]
	band_norms: object
	zeta_cutoff: float
	zeta_vcoul_cutoff: float
	write_ibz_only_charge: bool
	loader_band_chunk: int
	loader_k_chunk: int
	provenance: str
	reuse_charge: bool
	meta_transverse: object = None
	centroids_transverse: object = None
	transverse_identity: object = None
	write_ibz_only_transverse: bool = False
	zeta_transverse_paths: tuple[str, ...] = ()
	provenance_transverse: tuple[str, ...] = ()
	reuse_transverse: tuple[bool, ...] = ()

	@property
	def fit_band_range(self):
		"""The existing left/right fit union, independent of the loaded faces."""
		return (min(self.band_range_left[0], self.band_range_right[0]),
		        max(self.band_range_left[1], self.band_range_right[1]))

	@property
	def reuse(self):
		"""Whether every artifact required by this contract is reusable."""
		return bool(self.reuse_charge and all(self.reuse_transverse))


_CENTROID_WINDOW_WARNED = set()


def _check_centroid_selection_windows(cfg, band_slices, band_range_left,
                                      band_range_right):
	"""Compare each centroid table's selection windows with the ζ-fit legs.

	The table's provenance header names the pair-density windows kmeans
	selected on.  :func:`file_io.centroids.check_centroid_pair_windows`
	refuses a table whose windows drop occupied bands and returns a warning
	for a softer gap (the pre-2026-09-26 ``v_x_vc`` left leg stops at nocc,
	below the Σ conduction window).  Each warning is raised once per table as
	a ``RuntimeWarning``, which the production report keeps in its WARNINGS
	block.
	"""
	import warnings
	from file_io.centroids import check_centroid_pair_windows
	paths = [cfg.paths.centroids_file]
	if cfg.bispinor and getattr(cfg.paths, "centroids_file_current", None):
		paths.append(cfg.paths.centroids_file_current)
	for path in paths:
		warning = check_centroid_pair_windows(
			path, int(band_slices.b2), band_range_left, band_range_right)
		if warning is not None and path not in _CENTROID_WINDOW_WARNED:
			_CENTROID_WINDOW_WARNED.add(path)
			warnings.warn(warning, RuntimeWarning, stacklevel=2)

def _resolve_zeta_fit_contract(
		wfn, sym, meta, centroid_indices, mesh_xy, cfg, band_slices, tmp_dir,
		*, print_fn=print):
	"""Resolve all zeta identities and reuse verdicts before fit planning.

	Only host metadata and the canonical :func:`_zeta_reuse_ok` owner are used.
	A bispinor contract validates charge and each transverse artifact
	independently, so an interrupted later channel cannot invalidate a completed
	earlier one.  The derived ``reuse`` property remains the all-artifact bundle
	verdict.  No wavefunction sampling, fit planner, or zeta data load occurs
	here.
	"""
	zeta_edge = resolve_zeta_fit_edge(
		band_slices, getattr(cfg, "zeta_nband", None))
	band_range_left, band_range_right = zeta_fit_band_ranges(
		band_slices, zeta_edge, log=print_fn)
	assert_zeta_fit_keeps_occupied(
		band_slices, band_range_left, band_range_right)
	_check_centroid_selection_windows(
		cfg, band_slices, band_range_left, band_range_right)
	logical_band_stop = (
		int(zeta_edge) if zeta_edge is not None
		else int(getattr(meta, "b_id_4_user", 0) or band_slices.b4))
	assert_isdf_window_is_the_max(
		band_slices, band_range_right, zeta_edge, meta=meta, log=print_fn)
	check_zeta_fit_windows(
		getattr(wfn, "energies", None), band_range_left, band_range_right,
		zeta_edge, logical_band_stop,
		log=print_fn)

	zeta_h5_path = os.path.join(tmp_dir, "zeta_q.h5")
	_check_zeta_h5_matches_basis(
		zeta_h5_path, int(meta.n_rmu), print_fn,
		lattice=meta.mu_basis.lattice, fft_grid=meta.fft_grid)
	band_norms = getattr(wfn, "band_norms", None)

	write_ibz_only_charge = True

	def _resolve_cutoff(val, label, hi):
		if val is None:
			return float(wfn.ecutwfc)
		v = float(val)
		if v > hi + 1e-9:
			raise ValueError(
				f"{label} = {v} Ry exceeds ecutrho = {hi} Ry "
				"(the FFT grid can't represent G's past ecutrho).")
		return v

	ecutrho = float(wfn.ecutrho)
	zeta_vcoul_cutoff = _resolve_cutoff(
		cfg.head.bare_coulomb_cutoff, "bare_coulomb_cutoff", ecutrho)
	zeta_cutoff = _resolve_cutoff(
		cfg.head.zeta_cutoff, "zeta_cutoff", ecutrho)
	if zeta_vcoul_cutoff > zeta_cutoff + 1e-9:
		raise ValueError(
			f"bare_coulomb_cutoff = {zeta_vcoul_cutoff} Ry > "
			f"zeta_cutoff = {zeta_cutoff} Ry.  The V_q kernel reads "
			f"ζ̃(q+G) at every G inside its sphere; ζ must be stored "
			f"at least as wide.  Increase zeta_cutoff (≤ ecutrho = "
			f"{ecutrho} Ry) or lower bare_coulomb_cutoff.")
	log.debug(
		f"    cutoffs: zeta = {zeta_cutoff:.1f} Ry, "
		f"bare-Coulomb = {zeta_vcoul_cutoff:.1f} Ry  "
		f"(ecutwfc={float(wfn.ecutwfc):.1f}, ecutrho={ecutrho:.1f})")

	meta_transverse = None
	centroids_transverse = None
	transverse_identity = None
	write_ibz_only_transverse = False
	transverse_paths = ()
	if cfg.bispinor:
		if not getattr(cfg.paths, "centroids_file_current", None):
			raise ValueError(
				"Bispinor calculation requires centroids_file_current in "
				"cohsex.in (set it to a current-density kmeans output).")
		from file_io.centroids import load_centroids as _load_cent_pf
		from runtime.padding import padded_mu_extent
		_, cent_T_np, n_rmu_T = _load_cent_pf(
			cfg.paths.centroids_file_current, meta.fft_grid)
		# Keep the pre-fit contract on the host.  The centroid table becomes a
		# device array only after the canonical all-channel reuse verdict says
		# that a fit or downstream Sigma sampling is actually required.
		centroids_transverse = np.asarray(cent_T_np, dtype=np.int32)
		# The current-component basis: the one in which every PHYSICAL
		# operation acts monomially, so separate component fits commute with
		# the unfold (symmetry_maps.select_current_basis).  Resolved once
		# here and carried on meta.
		from symmetry_maps import select_current_basis
		_basis_name, meta.current_basis_rows = select_current_basis(wfn.symmetry())
		log.debug(f"  current fit basis: {_basis_name} (the physical group's current "
		         f"action is monomial in it; symmetry_maps.select_current_basis)")
		from common.centroid_basis import PackedCentroidBasis
		basis_T = PackedCentroidBasis.build(
			centroids_transverse, sym, meta.fft_grid, mesh_xy)
		meta_transverse = replace(
			meta, n_rmu=int(n_rmu_T), nspinor=4, npol=4, mu_basis=basis_T,
			n_rmu_padded=basis_T.n_packed)
		# Route G factors every current channel with the whole-tile local
		# pivoted LU (gw.isdf_fitting.fit_zeta_to_h5): that is the kind the
		# stamp records, whatever provider LU the mesh would resolve.
		solver_kind_T = 'lu'
		meta_transverse.sys_dim = meta.sys_dim
		meta_transverse.bispinor = True
		transverse_identity = {
			"n_rmu": int(n_rmu_T),
			"centroids_md5": _centroid_table_md5(
				cent_T_np, basis_T.lattice, meta.fft_grid),
			"solver_kind": str(solver_kind_T),
		}
		write_ibz_only_transverse = write_ibz_only_charge
		transverse_paths = tuple(
			os.path.join(tmp_dir, f"zeta_q_mu{mu_L}.h5")
			for mu_L in (1, 2, 3))

	representation = resolve_four_current_representation(
		cfg.bispinor, cfg.bispinor_gw)
	# Every zeta names its carrier, so a zeta fit on another lift refits.
	provenance = _zeta_fit_provenance(
		wfn=wfn, meta=meta, cfg=cfg,
		band_range_left=band_range_left,
		band_range_right=band_range_right,
		logical_band_stop=logical_band_stop,
		zeta_cutoff=zeta_cutoff,
		zeta_vcoul_cutoff=zeta_vcoul_cutoff,
		write_ibz_only=write_ibz_only_charge,
		band_norms=band_norms,
		carrier_bispinor=bool(int(meta.nspinor) == 4),
		carrier_lift=representation.charge_lift,
		vertex_mu_L=0, transverse_identity=transverse_identity)
	provenance_transverse = tuple(
		_zeta_fit_provenance(
			wfn=wfn, meta=meta_transverse, cfg=cfg,
			band_range_left=band_range_left,
			band_range_right=band_range_right,
			logical_band_stop=logical_band_stop,
			zeta_cutoff=zeta_cutoff,
			zeta_vcoul_cutoff=zeta_vcoul_cutoff,
			write_ibz_only=write_ibz_only_transverse,
			band_norms=band_norms, carrier_bispinor=True,
			carrier_lift=representation.current_lift,
			vertex_mu_L=mu_L, transverse_identity=transverse_identity)
		for mu_L in ((1, 2, 3) if cfg.bispinor else ()))
	q_irr_identity = bool(sym.q_irr_is_full_identity)
	reuse_charge = _zeta_reuse_ok(
		zeta_h5_path, provenance, centroid_indices,
		print_fn=print_fn,
		centroid_lattice=off_box_lattice(meta.mu_basis.lattice, meta.fft_grid),
		n_rmu_expected=int(meta.n_rmu),
		q_irr_is_full_identity=q_irr_identity)
	reuse_transverse = tuple(
		bool(_zeta_reuse_ok(
			path_T, provenance_T, centroids_transverse,
			print_fn=print_fn,
			centroid_lattice=off_box_lattice(
				meta_transverse.mu_basis.lattice, meta.fft_grid),
			n_rmu_expected=int(meta_transverse.n_rmu),
			q_irr_is_full_identity=q_irr_identity))
		for path_T, provenance_T in
		zip(transverse_paths, provenance_transverse))

	from common.wfn_layout import band_sphere_spec
	from runtime.padding import spec_divisor
	from gw.gflat_memory_model import loader_band_chunk as _loader_band_chunk
	loader_band_chunk = _loader_band_chunk(
		nb=int(band_slices.full_range[1] - band_slices.full_range[0]),
		nk=int(meta.nk_tot), ns=int(meta.nspinor), ngkmax=int(wfn.ngkmax),
		n_rmu=max(int(meta.n_rmu), int(getattr(meta_transverse, "n_rmu", 0) or 0)),
		mesh_xy=mesh_xy, p_band=spec_divisor(mesh_xy, band_sphere_spec(), axis=1),
		floor=int(cfg.memory.band_chunk_size))
	# Reuse skips the full fit planner by design, but it still re-samples the
	# WFN for downstream Sigma.  Resolve the same pure Stage-A geometry here so
	# a valid zeta artifact cannot turn k streaming off by setting ``chunks`` to
	# None.  The geometry owner and common loader both route physical band-tile
	# rounding through runtime.padding.round_up; nothing allocates or compiles.
	from gw.gflat_memory_model import centroid_fft_tile_geometry
	from common.wfn_layout import band_sphere_spec
	from runtime.padding import spec_divisor
	_loader_band_request = min(
		int(band_slices.full_range[1] - band_slices.full_range[0]),
		int(loader_band_chunk))
	_loader_p_band = spec_divisor(
		mesh_xy, band_sphere_spec(), axis=1)
	loader_k_chunk, _ = centroid_fft_tile_geometry(
		nk=int(meta.nk_tot), band_chunk=_loader_band_request,
		p_band=_loader_p_band)
	return _ZetaFitContract(
		zeta_h5_path=zeta_h5_path,
		band_range_left=band_range_left,
		band_range_right=band_range_right,
		band_norms=band_norms,
		zeta_cutoff=zeta_cutoff,
		zeta_vcoul_cutoff=zeta_vcoul_cutoff,
		write_ibz_only_charge=write_ibz_only_charge,
		loader_band_chunk=loader_band_chunk,
		loader_k_chunk=loader_k_chunk,
		provenance=provenance,
		reuse_charge=bool(reuse_charge),
		meta_transverse=meta_transverse,
		centroids_transverse=centroids_transverse,
		transverse_identity=transverse_identity,
		write_ibz_only_transverse=write_ibz_only_transverse,
		zeta_transverse_paths=transverse_paths,
		provenance_transverse=provenance_transverse,
		reuse_transverse=reuse_transverse)


def zeta_sphere_ngkmax(wfn, sym, meta, zeta_cutoff_ry) -> int:
	"""The G extent of the ζ(G) accumulator: the fit's own per-q sphere size.

	``gw.isdf_fitting.fit_zeta_to_h5`` builds ``{G : |q+G|² ≤ zeta_cutoff}``
	with ``common.coulomb_sphere.compute_per_q_bare_coulomb_components`` and
	pads it to its max over q; this is the same call on the IBZ q rows (the
	sphere size is invariant under the point group, so the full-BZ max is the
	same).  Without a cutoff (or for sys_dim 0) the writer stores the full
	flat-FFT axis, ``n_rtot``.  The memory planner prices ζ(G) with it
	instead of a 6%-of-box guess (VI3 12x12: 72,560 vs 82,944 → 4.8 GB/rank
	over-priced at P16).
	"""
	if zeta_cutoff_ry is None or int(meta.sys_dim) == 0:
		return int(meta.n_rtot)
	from common.coulomb_sphere import compute_per_q_bare_coulomb_components
	from ffi import _services
	_services.ensure_on_path()
	from symmetry_maps import bgw_integer_q_to_fractional
	from vcoul import CoulombGeometry
	q_frac = bgw_integer_q_to_fractional(sym.q_irr_kgrid_int, meta.kgrid)
	pkg = compute_per_q_bare_coulomb_components(
		fft_grid=meta.fft_grid, bvec=CoulombGeometry.from_wfn(wfn).bvec,
		q_irr_frac=q_frac, vcoul_cutoff_ry=float(zeta_cutoff_ry),
		sys_dim=int(meta.sys_dim))
	return int(pkg["ngkmax"])


def _plan_route_g_for_channel(
		*, meta, cfg, band_slices, mesh_xy, n_q_selected, k_unfold_plan,
		print_fn=print, zeta_ngkmax=None, psi_ngkmax=None, psi_cylinder=None,
		n_vertex=1, factor_on_face=False):
	"""Plan ONE ζ family (charge, or the current channels together) on route G.

	Resolves the planner's inputs once for both families: the fit-window
	band union, the ζ sphere, and the resident raw-parent ψ carrier the fit
	runs beside (``16·n_parent·n_s·μ·N_b`` over ``P/2``, the face layout).  Returns the dict ``fit_zeta``
	reads: ``mubatch`` (the :class:`gw.gflat_memory_model.MuBatchPlan`),
	its ``band_chunk`` / ``centroid_k_chunk``, and ``memory_estimate``.
	``k_unfold_plan`` is the family's typed parent transport: its parents and
	its widest unfold orbit (the smallest whole-orbit owner bin) size the plan.
	"""
	from gw.gflat_memory_model import plan_zeta_route_g
	from gw.centroid_k_unfold import widest_unfold_orbit
	n_parent = int(k_unfold_plan.n_parent)
	mem = cfg.memory
	_zeta_left, _zeta_right = zeta_fit_band_ranges(
		band_slices,
		resolve_zeta_fit_edge(band_slices, getattr(cfg, "zeta_nband", None)),
		log=lambda _message: None)
	_zeta_fit_nb = (max(_zeta_left[1], _zeta_right[1])
	                - min(_zeta_left[0], _zeta_right[0]))
	n_q_selected = int(n_q_selected)
	if not 1 <= n_q_selected <= int(meta.nk_tot):
		raise ValueError(
			"selected zeta q rows must be in [1, full-zone K], got "
			f"Q={n_q_selected}, K={int(meta.nk_tot)}")
	_ngkmax = (int(zeta_ngkmax) if zeta_ngkmax
	           else int(getattr(meta, 'ngkmax', 0)) or int(0.06 * meta.n_rtot))
	p_x, p_y = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])
	mu = int(getattr(meta, "n_rmu_padded", None) or meta.n_rmu)
	psi_face_bytes = 16.0 * int(n_parent) * int(meta.nspinor) * mu * int(
		band_slices.b4 - band_slices.b0) * 2.0 / (p_x * p_y)
	_psi_ng = int(psi_ngkmax) if psi_ngkmax else _ngkmax
	_r = (3.0 * _psi_ng / (4.0 * math.pi)) ** (1.0 / 3.0)
	_n_a = max(int(v) for v in meta.fft_grid)
	mubatch_plan = plan_zeta_route_g(
		meta=meta, mesh_xy=mesh_xy, n_q_selected=n_q_selected,
		ngkmax=_ngkmax, psi_ngkmax=_psi_ng, fit_nb=_zeta_fit_nb,
		budget_gb=float(mem.per_device_gb),
		psi_face_bytes=float(psi_face_bytes),
		# the full-zone ψ spheres' actual cylinder when the caller has it
		# (1257 columns on VI3 12x12, not the isotropic 2530)
		n_col=(int(psi_cylinder[0]) if psi_cylinder else int(min(
			int(meta.n_rtot) // _n_a, math.ceil(1.2 * math.pi * _r * _r)))),
		n_s=(int(psi_cylinder[1]) if psi_cylinder else int(min(
			_n_a, math.ceil(2.4 * _r) + 1))),
		n_vertex=int(n_vertex), n_parent=n_parent,
		orbit_width=widest_unfold_orbit(k_unfold_plan),
		factor_on_face=bool(factor_on_face))
	from gw.gflat_memory_model import log_mubatch_plan
	log_mubatch_plan(mubatch_plan)
	return {
		'mubatch': mubatch_plan,
		'band_chunk': int(mubatch_plan.band_chunk),
		'centroid_k_chunk': int(mubatch_plan.k_chunk),
		'memory_estimate': {'budget_gb': float(mem.per_device_gb)},
	}


def _gate_fresh_zeta_rank_findings(
		finding_context, *, transverse=False, print_fn=print):
	"""Dispose deferred rank findings before a fresh ζ channel is stamped.

	The ζ truncations execute inside jitted kernels and therefore record through
	the incumbent ``rank_criterion`` service.  Every
	fresh charge or transverse writer must cross this host seam immediately
	after its fit, before provenance makes that artifact reusable.  Accepted
	restart artifacts never call this function.
	"""
	_rp_mode = rank_criterion.resolve_policy_mode(
		os.environ.get(rank_criterion.POLICY_MODE_ENV))
	_rp_fired = bool(rank_criterion.pending())
	rank_criterion.raise_if_pending(
		finding_context, mode=_rp_mode, log=print_fn)
	if _rp_mode == "off":
		log.info("    ζ rank-cut certification: gate is OFF "
		         f"({rank_criterion.POLICY_MODE_ENV}=off) — NOT CHECKED, "
		         f"which is an absence and not a pass.")
	elif _rp_fired:
		log.info(f"    ζ rank-cut certification: FIRED above "
		         f"(mode={_rp_mode}).  The cut bound outside the regime any "
		         f"measurement certifies; the numbers are in the "
		         f"[rank-policy] lines.")
	elif transverse:
		log.debug(f"    ζ rank-cut certification: ARMED (mode={_rp_mode}, "
		         f"transverse κ is UNCERTIFIED, discarded-weight ceiling "
		         f"{rank_criterion.DISCARDED_WEIGHT_MAX:.1e}) and SILENT — "
		         f"either the cut bound nothing, or its discarded weight "
		         f"remained inside the certified regime.")
	else:
		# Preserve the established charge-channel message verbatim.
		log.debug(f"    ζ rank-cut certification: ARMED (mode={_rp_mode}, "
		         f"certified κ ceiling "
		         f"{rank_criterion.KAPPA_CERTIFIED_GRAM:.1e} for the charge "
		         f"Gram, discarded-weight ceiling "
		         f"{rank_criterion.DISCARDED_WEIGHT_MAX:.1e}) and SILENT — "
		         f"either the cut bound nothing, or it bound inside the "
		         f"certified regime.  The transverse channel is "
		         f"UNCERTIFIED and can only raise the weight finding.")


def _report_zeta_chunk_plan(
        chunks, print_fn, zeta_h5_path):
    """Report the route-G fit's band chunk and output; return its memory estimate."""
    mem_est = chunks.get('memory_estimate', {}) if chunks is not None else {}
    if chunks is not None:
        log.debug(f"\n  Route-G ISDF fitting: band chunk {chunks['band_chunk']}, "
                 f"k chunk {chunks['centroid_k_chunk']}")
        log.debug(f"    Zeta output: {zeta_h5_path}")
    return mem_est


def _reuse_zeta_faces(
        band_slices, cfg, mem_est, mesh_xy, print_fn, sym, wfn, zeta_contract, zeta_h5_path,
        preloaded_current=None):
    """Produce the reusable zeta paths and the required transverse wavefunction view."""
    log.info("")
    log.info("  " + "=" * 68)
    log.info(f"  REUSING the existing ζ at {zeta_h5_path} — FIT SKIPPED.")
    if cfg.bispinor:
        log.info("  ...and the three transverse ζ at "
                 "zeta_q_mu{1,2,3}.h5.")
    log.info("  isdf_header/zeta_is_done is True, the centroid table")
    log.info("  matches, and fit_provenance is identical to this run's")
    log.info("  inputs (band windows, cutoffs, solver knobs, source WFN).")
    log.info("  Delete or move the ISDF tensor file to refit.")
    log.info("  " + "=" * 68)
    log.info("")
    if not cfg.bispinor:
        return zeta_h5_path, mem_est, None
    pre_faces = (None if preloaded_current is None
                 else preloaded_current.get("faces"))
    if pre_faces is None:
        log.debug(
            f"  [bispinor] re-sampling ψ at the "
            f"{int(zeta_contract.meta_transverse.n_rmu)} transverse "
            "centroids for σ^B (the ζ_T fit is skipped, but Σ^B still "
            "needs ψ(r_{μ_T})).")
    else:
        log.debug(
            f"  [bispinor] reusing single-pass ψ at the "
            f"{int(zeta_contract.meta_transverse.n_rmu)} transverse "
            "centroids for σ^B (0 extra WFN.h5 reads).")
    return zeta_h5_path, mem_est, _transverse_wfn_data(
        wfn, sym, zeta_contract.meta_transverse,
        zeta_contract.centroids_transverse, cfg, mesh_xy, band_slices,
        zeta_contract.loader_band_chunk,
        k_chunk_size=zeta_contract.loader_k_chunk,
        faces=pre_faces)


def _plan_transverse_zeta(
        _reuse_T, band_slices, cfg, mesh_xy, print_fn, sym, wfn, zeta_contract,
        zeta_ngkmax=None, psi_ngkmax=None, psi_cylinder=None):
    """Produce the existing independently sized transverse fit plan.

    The current family's typed parent transport is built here, once: it sizes
    the plan (its widest unfold orbit) and rides in the chunks to the
    family's parent carrier (``k_unfold_plan``)."""
    _meta_T = zeta_contract.meta_transverse
    _cent_T_idx = zeta_contract.centroids_transverse
    _transverse_identity = zeta_contract.transverse_identity
    _chunks_T = None
    _write_ibz_only_transverse = zeta_contract.write_ibz_only_transverse
    if cfg.bispinor:
        if len(_reuse_T) != 3:
            raise AssertionError(
                "a bispinor zeta contract must carry three transverse "
                "reuse verdicts")
        _cent_T_idx = jnp.asarray(
            zeta_contract.centroids_transverse, dtype=jnp.int32)
        if not all(_reuse_T):
            _n_q_selected_T = (
                int(np.asarray(sym.q_irr_full_idx).shape[0])
                if _write_ibz_only_transverse else int(_meta_T.nk_tot))
            # The missing current channels share one route-G loop.
            _plan_T, _, _ = _prepare_parent_wavefunction_plan(
                cfg, _meta_T, wfn, band_slices, sym=sym,
                centroid_indices=_cent_T_idx, mesh_xy=mesh_xy)
            _chunks_T = _plan_route_g_for_channel(
                meta=_meta_T, cfg=cfg, band_slices=band_slices,
                mesh_xy=mesh_xy, n_q_selected=_n_q_selected_T,
                k_unfold_plan=_plan_T,
                print_fn=print_fn, zeta_ngkmax=zeta_ngkmax, psi_ngkmax=psi_ngkmax,
                psi_cylinder=psi_cylinder, n_vertex=sum(not r for r in _reuse_T))
            _chunks_T['k_unfold_plan'] = _plan_T
    return _meta_T, _cent_T_idx, _chunks_T, _write_ibz_only_transverse


def _fit_charge_zeta_channel(
        _band_norms, _provenance, _reuse_charge, _write_ibz_only_charge, _zeta_cutoff,
        band_range_left, band_range_right, centroid_indices, cfg, chunks, k_unfold_plan,
        mesh_xy, meta, print_fn, psi_mun_parent, psi_nmu_parent, representation, sym, wfn,
        zeta_h5_path):
    """Produce the charge fit peak and truncation verdict after its reuse stamp."""
    from gw.isdf_fitting import fit_zeta_to_h5
    if not _reuse_charge and chunks is None:
        raise AssertionError(
            "a non-reusable charge zeta reached fit_zeta without the canonical "
            "G-flat chunk plan")
    peak_bytes = 0
    zeta_g = None
    # zeta_q.h5 is written for the consumers that read it back: the restart /
    # reuse / BSE bundle (write_restart_tensors).  The four-current V_q takes
    # its CC tile from the in-memory ζ (``_bispinor_charge_tile``).
    _write_zeta_file = bool(getattr(cfg, 'write_restart_tensors', True))
    if _reuse_charge:
        log.info(f"  [zeta reuse] charge ζ accepted at {zeta_h5_path}; "
                 "charge fit skipped independently.")
    else:
        with timing.section("gw_jax.zeta_fit_chunked"), \
             jax_profile.trace_section("zeta_fit"):
            peak_bytes, _zetas = fit_zeta_to_h5(
                wfn=wfn, sym=sym, meta=meta,
                centroid_indices=centroid_indices, mesh_xy=mesh_xy,
                output_files={0: zeta_h5_path},
                bispinor=bool(int(meta.nspinor) == 4),
                band_range_left=band_range_left,
                band_range_right=band_range_right,
                band_norms=_band_norms,
                distrib_la_batched_route=cfg.backend.distrib_la_batched_route,
                zeta_rcond=cfg.backend.zeta_rcond,
                write_ibz_only=_write_ibz_only_charge,
                zeta_cutoff_ry=_zeta_cutoff,
                layout="face",
                print_fn=print_fn,
                bispinor_lift=representation.charge_lift,
                k_unfold_plan=k_unfold_plan,
                psi_nmu_parent=psi_nmu_parent,
                psi_mun_parent=psi_mun_parent,
                mubatch_plan=chunks.get('mubatch'),
                parent_psi=chunks.pop('parent_psi', None),
                write_zeta_file=_write_zeta_file,
                defer_zeta_write=True,
            )
            zeta_g = _zetas[0]
    if not _reuse_charge:
        _gate_fresh_zeta_rank_findings(
            "the ζ fit's rank truncation", print_fn=print_fn)
    if not _reuse_charge and zeta_g is not None and zeta_g.pending_file is not None:
        zeta_g.pending_file["provenance"] = _provenance
    elif (not _reuse_charge and jax.process_index() == 0
          and (zeta_g is None or _write_zeta_file)):
        try:
            from file_io.isdf_header import stamp_fit_provenance
            stamp_fit_provenance(zeta_h5_path, _provenance)
        except Exception as exc:
            log.info(f"    [zeta provenance] not stamped ({exc}); this ζ "
                     f"will be refit on the next run.")
    if not _reuse_charge:
        barrier("zeta_provenance")
    return peak_bytes, zeta_g


def _report_zeta_fit_peak(
        cfg, mem_est, peak_bytes, print_fn):
    """Report the observed zeta fit peak with its allocator provenance."""
    budget_gb = mem_est.get('budget_gb', cfg.memory.per_device_gb)
    if peak_bytes > 0:
        peak_gb = peak_bytes / 1e9
        _xm = resolve_xla_gpu_memory_env()
        _backend = jax.default_backend()
        try:
            _stats = jax.local_devices()[0].memory_stats()
        except Exception as _exc:
            _stats = None
            log.debug(f"    [mem] memory_stats() unavailable "
                     f"({type(_exc).__name__}: {_exc}); the peak below is "
                     f"whatever the ζ-fit tracker could sample.")
        _pool = classify_xla_pool(_stats, backend=_backend, env=_xm)
        _caveat = _xm.caveat()
        if _pool.disagreement:
            log.info(f"    *** LORRAX SANITY: {_pool.disagreement} ***")
        _pct = (f"{100 * peak_gb / budget_gb:.0f}%" if budget_gb > 0
                else "budget unknown")
        if str(_backend).strip().lower() in ("gpu", "cuda", "rocm"):
            _src = ("XLA arena" if _pool.peak_source == "arena"
                    else "nvidia-smi whole-GPU sample")
            log.debug(f"    GPU high-water mark: {peak_gb:.2f} GB / "
                     f"{budget_gb:.2f} GB budget ({_pct})  "
                     f"[source: {_src}]{_caveat}")
        else:
            log.debug(f"    ζ-fit high-water mark: {peak_gb:.2f} GB / "
                     f"{budget_gb:.2f} GB budget ({_pct})  [backend="
                     f"{_backend}: this figure comes from the device "
                     f"memory-stats/nvidia-smi tracker and is NOT this "
                     f"run's host RSS — use LORRAX_DEBUG_PRINT=1 for that]")


def _fit_transverse_zeta_channels(
        _band_norms, _cent_T_idx, _chunks_T, _meta_T, _provenance_T,
        _reuse_T, _write_ibz_only_transverse,
        _zeta_T_paths, _zeta_cutoff, band_range_left, band_range_right, band_slices, cfg,
        mesh_xy, print_fn, representation, sym, wfn, zeta_contract,
        preloaded_current=None):
    """Fit the missing current channels on route G; return their wavefunction view.

    The missing channels share one μ-batch loop (docs/architecture/
    zeta_fit_mubatch.md).  When ``preloaded_current`` was captured during the
    single-pass dual-centroid WFN.h5 read, both the current faces and the
    current G-slot store are restored directly with zero second WFN.h5 read.
    """
    from gw.isdf_fitting import fit_zeta_to_h5
    log.debug(f"\n  [bispinor] resolving ζ^{{μ_L=1,2,3}} on current-density "
             f"centroids: {cfg.paths.centroids_file_current}")
    missing = [mu for mu in (1, 2, 3) if not _reuse_T[mu - 1]]
    for mu in (1, 2, 3):
        if _reuse_T[mu - 1]:
            log.info(f"  [zeta reuse] μ_L={mu} accepted at "
                     f"{_zeta_T_paths[mu]}; fit skipped independently.")
    faces = parent_psi = None
    if preloaded_current is not None:
        faces = preloaded_current.pop("faces", None)
        pre_psi = preloaded_current.pop("parent_psi", None)
        if missing and pre_psi is not None:
            parent_psi = (pre_psi.restore()
                          if hasattr(pre_psi, "restore") else pre_psi)
        del pre_psi
    if missing and (faces is None or parent_psi is None):
        # Fallback when invoked standalone without a preloaded dual-centroid pass.
        from common.psi_G_store import load_parent_psi_G
        with timing.section("gw_jax.load_centroid_wfns_current"):
            _psi = load_parent_psi_G(
                wfn=wfn, mesh_xy=mesh_xy, meta=_meta_T,
                band_range=band_slices.full_range,
                band_chunk=int(_chunks_T['mubatch'].band_chunk),
                centroid_indices=_cent_T_idx, placement="device", bispinor=True,
                store_band_range=zeta_contract.fit_band_range,
                bispinor_lift=representation.current_lift,
                k_domain=sym.parent_k_domain, print_fn=print_fn)
        faces = _psi.faces
        parent_psi = _psi._replace(faces=None)
        wfn.release_read_staging()
        del _psi
    transverse_wfn_data = _transverse_wfn_data(
        wfn, sym, _meta_T, _cent_T_idx, cfg, mesh_xy, band_slices,
        (_chunks_T['band_chunk'] if _chunks_T is not None
         else zeta_contract.loader_band_chunk),
        k_chunk_size=(_chunks_T['centroid_k_chunk'] if _chunks_T is not None
                      else zeta_contract.loader_k_chunk),
        faces=faces,
        plan=(_chunks_T['k_unfold_plan'] if _chunks_T is not None else None))
    del faces
    if not missing:
        return transverse_wfn_data, None
    parent_T = transverse_wfn_data['green_parent']
    log.debug(f"  [bispinor] μ_L={missing} → one route-G loop")
    # Every channel fresh: the six TT tiles are formed from the three live ζ
    # in one pass (q-sharded accumulators), and a ζ_T file is written only
    # for restart or reuse.  With a channel accepted for reuse, the V_q forms
    # the TT tiles from files, so the fresh channels write theirs.
    tt_from_fit = len(missing) == 3
    write_T = (bool(getattr(cfg, 'write_restart_tensors', True))
               or not tt_from_fit)
    with timing.section("gw_jax.zeta_fit_transverse"), \
         jax_profile.trace_section("zeta_fit_transverse"):
        _, zetas = fit_zeta_to_h5(
            wfn=wfn, sym=sym, meta=_meta_T, centroid_indices=_cent_T_idx,
            mesh_xy=mesh_xy,
            output_files={mu: _zeta_T_paths[mu] for mu in missing},
            k_unfold_plan=parent_T.plan,
            psi_nmu_parent=parent_T.psi_nmu, psi_mun_parent=parent_T.psi_mun,
            bispinor=True,
            band_range_left=band_range_left, band_range_right=band_range_right,
            band_norms=_band_norms,
            distrib_la_batched_route=cfg.backend.distrib_la_batched_route,
            bispinor_lift=representation.current_lift,
            write_ibz_only=_write_ibz_only_transverse,
            zeta_cutoff_ry=_zeta_cutoff,
            layout="face",
            mubatch_plan=_chunks_T['mubatch'], parent_psi=parent_psi,
            write_zeta_file=write_T, current_basis_rows=_meta_T.current_basis_rows,
            print_fn=print_fn)
    del parent_psi
    tt_tiles = None
    try:
        if tt_from_fit:
            tt_tiles = _bispinor_current_tiles(
                [zetas[mu] for mu in (1, 2, 3)], cfg=cfg, meta_T=_meta_T,
                wfn=wfn, sym=sym, centroid_T_idx=_cent_T_idx, mesh_xy=mesh_xy,
                print_fn=print_fn)
    finally:
        for zeta_g in zetas.values():
            zeta_g.close()
    for mu in missing:
        _gate_fresh_zeta_rank_findings(
            f"the μ_L={mu} transverse ζ fit's rank truncation",
            transverse=True, print_fn=print_fn)
        if write_T and jax.process_index() == 0:
            try:
                from file_io.isdf_header import stamp_fit_provenance
                stamp_fit_provenance(_zeta_T_paths[mu], _provenance_T(mu))
            except Exception as exc:
                log.info(f"    [zeta provenance] μ_L={mu} not stamped "
                         f"({exc}); this ζ_T will be refit on the next "
                         f"run.")
        barrier(f"zeta_provenance_mu{mu}")
    return transverse_wfn_data, tt_tiles


def fit_zeta(wfn, sym, meta, centroid_indices, mesh_xy, cfg, band_slices, tmp_dir,
             chunks, print_fn=print,
             zeta_contract=None,
             k_unfold_plan=None, psi_nmu_parent=None, psi_mun_parent=None,
             preloaded_current=None):
	"""Fit missing charge/current ζ channels from their typed parents, preserving independent reuse; see docs/architecture/zeta_fit_face_psi_cct.md."""
	from common.gamma_matrices import set_gamma_contract_mode
	representation = resolve_four_current_representation(
		cfg.bispinor, cfg.bispinor_gw)
	set_gamma_contract_mode(cfg.backend.gamma_contract_mode)
	if zeta_contract is None:
		zeta_contract = _resolve_zeta_fit_contract(
			wfn, sym, meta, centroid_indices, mesh_xy, cfg, band_slices,
			tmp_dir, print_fn=print_fn)
	band_range_left = zeta_contract.band_range_left
	band_range_right = zeta_contract.band_range_right
	zeta_h5_path = zeta_contract.zeta_h5_path
	_band_norms = zeta_contract.band_norms
	_zeta_cutoff = zeta_contract.zeta_cutoff
	_zeta_vcoul_cutoff = zeta_contract.zeta_vcoul_cutoff
	_write_ibz_only_charge = zeta_contract.write_ibz_only_charge
	_reuse_charge = bool(zeta_contract.reuse_charge)
	_reuse_T = tuple(bool(value) for value in zeta_contract.reuse_transverse)
	(mem_est) = _report_zeta_chunk_plan(
	    chunks, print_fn, zeta_h5_path)
	if zeta_contract.reuse:
	    return _reuse_zeta_faces(
	        band_slices, cfg, mem_est, mesh_xy, print_fn, sym, wfn, zeta_contract,
	        zeta_h5_path, preloaded_current=preloaded_current)
	_fit_T = cfg.bispinor and not all(_reuse_T)
	(_meta_T, _cent_T_idx, _chunks_T, _write_ibz_only_transverse) = _plan_transverse_zeta(
	    _reuse_T, band_slices, cfg, mesh_xy, print_fn, sym, wfn, zeta_contract,
	    zeta_ngkmax=(zeta_sphere_ngkmax(
	        wfn, sym, zeta_contract.meta_transverse, _zeta_cutoff)
	        if _fit_T else None),
	    psi_ngkmax=int(wfn.ngkmax),
	    psi_cylinder=(_route_g_cylinder(wfn, zeta_contract.meta_transverse)
	                  if _fit_T else None))
	_provenance = zeta_contract.provenance

	def _provenance_T(mu_L):
		return zeta_contract.provenance_transverse[int(mu_L) - 1]

	_zeta_T_paths = {
		mu_L: path for mu_L, path in
		enumerate(zeta_contract.zeta_transverse_paths, start=1)
	}
	(peak_bytes, zeta_g) = _fit_charge_zeta_channel(
	    _band_norms, _provenance, _reuse_charge, _write_ibz_only_charge, _zeta_cutoff,
	    band_range_left, band_range_right, centroid_indices, cfg, chunks, k_unfold_plan,
	    mesh_xy, meta, print_fn, psi_mun_parent, psi_nmu_parent, representation, sym, wfn,
	    zeta_h5_path)
	_report_zeta_fit_peak(
	    cfg, mem_est, peak_bytes, print_fn)
	fit_v = None
	if cfg.bispinor and zeta_g is not None:
	    # The four-current V_q's CC tile is contracted from this ζ now, while
	    # its Z store is live; the store is freed before the current fit
	    # fills its own, and the tile waits on host (v_q_bispinor.ParkedVTiles).
	    from .v_q_bispinor import BispinorFitV
	    fit_v = BispinorFitV(zeta_g.path)
	    fit_v.cc = _bispinor_charge_tile(
	        zeta_g, cfg=cfg, meta=meta, wfn=wfn, sym=sym,
	        centroid_indices=centroid_indices, mesh_xy=mesh_xy,
	        print_fn=print_fn)
	    zeta_g = None
	transverse_wfn_data = None
	if cfg.bispinor and getattr(cfg.paths, "centroids_file_current", None):
	    transverse_wfn_data, tt_tiles = _fit_transverse_zeta_channels(
	        _band_norms, _cent_T_idx, _chunks_T, _meta_T, _provenance_T,
	        _reuse_T, _write_ibz_only_transverse, _zeta_T_paths,
	        _zeta_cutoff, band_range_left, band_range_right, band_slices, cfg, mesh_xy, print_fn,
	        representation, sym, wfn, zeta_contract,
	        preloaded_current=preloaded_current)
	    if tt_tiles is not None:
	        from .v_q_bispinor import BispinorFitV
	        fit_v = fit_v or BispinorFitV(zeta_h5_path)
	        fit_v.tt = tt_tiles
	        fit_v.n_rmu_T = int(_meta_T.n_rmu)
	# The μ-batch fit hands V_q its ζ as (Z store, C⁺), a four-current V_q
	# the tiles its fits formed; a file path otherwise.
	if fit_v is not None:
	    return fit_v, mem_est, transverse_wfn_data
	return (zeta_g if zeta_g is not None else zeta_h5_path), mem_est, transverse_wfn_data


def _build_head_channel(zeta_io, *, cfg, meta, wfn, bvec, mesh_xy, sym,
                        centroid_indices, vcoul_cutoff_ry, print_fn=print):
	"""Build a q != 0 Coulomb head channel only when a consumer needs it.

	The exact/default combination returns ``None`` before anything is read,
	so the shipped path costs two string comparisons.  A non-default
	``mc_average_placement`` or ``bgw_metal_q0_treatment=bgw_q0shift`` reads
	the ζ head-slot columns (``v_q_g_flat.compute_head_channel_zeta``), pairs
	them with the head-slot ``v`` table, expands the per-IBZ-q scalars onto
	the full BZ, and optionally re-sources the mini-BZ enhancement from a
	BerkeleyGW ``vcoul`` dump.

	``schur_avg`` is refused HERE rather than at the solve, so a deck that
	asks for it fails in the first minute of the run instead of after χ₀.
	"""
	from .head_channel import (PLACEMENT_OFF, HeadChannel,
	                           head_ratio_from_bgw_dump,
	                           refuse_if_unimplemented)

	mode = str(getattr(cfg.head, 'mc_average_placement', PLACEMENT_OFF))
	needs_bgw_q0 = bool(getattr(cfg.head, 'uses_bgw_metal_q0shift', False))
	if mode == PLACEMENT_OFF and not needs_bgw_q0:
		return None
	refuse_if_unimplemented(mode)
	if int(meta.sys_dim) != 3:
		raise NotImplementedError(
			f"mc_average_placement = {mode!r} is a 3D-bulk knob (it moves the "
			f"mini-BZ average of 8*pi/|q+G|^2 onto W's head channel); this "
			f"deck has sys_dim = {int(meta.sys_dim)}.  The 2D f2d->0 "
			f"regularisation already removes the divergence at G=0, so there "
			f"is no q != 0 head slot for the rescale to act on.")

	from .v_q_g_flat import compute_head_channel_zeta
	g_head, table, full_to_irr_idx = compute_head_channel_zeta(
		zeta_io,
		kgrid=meta.kgrid, fft_grid=meta.fft_grid,
		centroid_lattice=meta.mu_basis.lattice,
		bvec=bvec, cell_volume=meta.cell_volume,
		mesh_xy=mesh_xy, sys_dim=meta.sys_dim,
		bdot=(np.asarray(wfn.bdot, dtype=np.float64)
		      if meta.sys_dim == 0 else None),
		bare_coulomb_cutoff_ry=vcoul_cutoff_ry,
		mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
		sym=sym, centroid_indices=centroid_indices,
		verbose=(jax.process_index() == 0),
	)
	# IBZ -> full BZ for the per-q scalars.  |q+G| is a class function of
	# the shell and the tied-set MEAN makes <v> one too, so the expansion is
	# a gather, not an unfold: v(q) == v(S q) exactly.
	idx = np.asarray(full_to_irr_idx, dtype=np.int64)
	v_bare = np.asarray(table.v_bare)[idx]
	v_avg = np.asarray(table.v_avg)[idx]
	len2 = np.asarray(table.len2)[idx]
	mult = np.asarray(table.mult)[idx]
	# What V ACTUALLY carries in those slots — the same predicate
	# ``v_q_g_flat`` gates ``v_head_fn`` on.
	v_in_V = (v_avg if (cfg.head.mc_average_vcoul_body and meta.sys_dim == 3)
	          else v_bare)
	if getattr(meta, 'mu_basis', None) is not None:
		# zeta-file order -> the run's packed centroid order (I/O seam).
		g_head = meta.mu_basis.pack_axis(g_head, 2)
	hc = HeadChannel(g_head=g_head, v_bare=v_bare, v_avg=v_avg,
	                 v_in_V=v_in_V, mult=mult, len2=len2, mode=mode)
	dump = getattr(cfg.head, 'mc_average_placement_vcoul', None)
	if dump:
		hc = head_ratio_from_bgw_dump(dump, hc, bvec=bvec)
	log.debug(hc.summary())
	return hc


def _vcoul_bvec_and_cutoff(cfg, wfn):
    """The Coulomb geometry's ``bvec`` and the bare-Coulomb cutoff (Ry)."""
    bvec = CoulombGeometry.from_wfn(wfn).bvec
    if cfg.head.bare_coulomb_cutoff is None:
        return bvec, float(wfn.ecutwfc)
    return bvec, float(cfg.head.bare_coulomb_cutoff)


def _bispinor_charge_tile(zeta_g, *, cfg, meta, wfn, sym, centroid_indices,
                          mesh_xy, print_fn=print):
    """The four-current V_q's CC tile from the charge fit's live ζ; closes it."""
    from .v_q_bispinor import compute_bispinor_cc_tile
    bvec, vcoul_cutoff_ry = _vcoul_bvec_and_cutoff(cfg, wfn)
    try:
        with timing.section("gw_jax.V_q_compute_cc"):
            return compute_bispinor_cc_tile(
                zeta_g, mesh_xy=mesh_xy, kgrid=meta.kgrid,
                fft_grid=meta.fft_grid, bvec=bvec,
                cell_volume=meta.cell_volume, sys_dim=meta.sys_dim,
                n_rmu_C=int(meta.n_rmu),
                bare_coulomb_cutoff_ry=vcoul_cutoff_ry,
                bdot=(np.asarray(wfn.bdot, dtype=np.float64)
                      if meta.sys_dim == 0 else None),
                g_chunk=(int(cfg.memory.vq_g_chunk_size)
                         if cfg.memory.vq_g_chunk_size > 0 else None),
                sym=sym,
                centroid_C_idx=(np.asarray(jax.device_get(centroid_indices),
                                           dtype=np.int32)
                                if centroid_indices is not None else None),
                mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
                print_fn=print_fn)
    finally:
        zeta_g.close()


def _bispinor_tt_head(cfg):
    """Whether the four-current V's TT tiles carry the Γ mini-BZ head."""
    return (uses_bare_tt_gamma_head(cfg)
            or uses_direct_bispinor_tangential_head(cfg))


def _bispinor_v_policy(cfg, meta):
    """The deck policy a bispinor V file is stamped with and checked against."""
    from file_io import coulomb_policy_from_config
    from file_io.tagged_arrays import format_coulomb_policy
    from .v_q_bispinor import V_QMUNU_HEAD_RULE
    return {"coulomb_policy": format_coulomb_policy(
                coulomb_policy_from_config(cfg, meta)),
            "tt_head_correction": bool(_bispinor_tt_head(cfg)),
            "head_rule": V_QMUNU_HEAD_RULE}


def _bispinor_current_tiles(zetas_T, *, cfg, meta_T, wfn, sym, centroid_T_idx,
                            mesh_xy, print_fn=print):
    """The four-current V_q's six TT tiles from the current fit's live ζ."""
    from .v_q_bispinor import compute_bispinor_tt_tiles
    bvec, vcoul_cutoff_ry = _vcoul_bvec_and_cutoff(cfg, wfn)
    with timing.section("gw_jax.V_q_compute_tt"):
        return compute_bispinor_tt_tiles(
            zetas_T, mesh_xy=mesh_xy, kgrid=meta_T.kgrid,
            fft_grid=meta_T.fft_grid, bvec=bvec,
            cell_volume=meta_T.cell_volume, sys_dim=meta_T.sys_dim,
            n_rmu_T=int(meta_T.n_rmu),
            bare_coulomb_cutoff_ry=vcoul_cutoff_ry,
            bdot=(np.asarray(wfn.bdot, dtype=np.float64)
                  if meta_T.sys_dim == 0 else None),
            g_chunk=(int(cfg.memory.vq_g_chunk_size)
                     if cfg.memory.vq_g_chunk_size > 0 else None),
            sym=sym,
            centroid_T_idx=np.asarray(jax.device_get(centroid_T_idx),
                                      dtype=np.int32),
            tt_head_correction=_bispinor_tt_head(cfg),
            current_basis_rows=meta_T.current_basis_rows,
            mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
            print_fn=print_fn)


def _vcoul_geometry_and_budget(
        cfg, mem_est, print_fn, wfn):
    """Produce the existing Coulomb geometry, cutoff and memory allowance."""
    bvec, vcoul_cutoff_ry = _vcoul_bvec_and_cutoff(cfg, wfn)
    if mem_est is None:
        mem_est = {}
    log.debug(f"    V_q bare cutoff: {vcoul_cutoff_ry:.1f} Ry")
    log.debug(f"    V_q budget:    0.9 x (memory_per_device_gb {cfg.memory.per_device_gb:.2f} GB "
             f"less the live bytes at V_q)")
    return bvec, vcoul_cutoff_ry


def _vcoul_transverse_inputs(
        cfg, zeta_h5_path):
    """Produce the authenticated transverse zeta paths for Coulomb projection."""
    zeta_dir = os.path.dirname(getattr(zeta_h5_path, 'path', zeta_h5_path))
    zeta_T_paths = [
        os.path.join(zeta_dir, f"zeta_q_mu{mu_L}.h5") for mu_L in (1, 2, 3)
    ]
    tt_from_fit = getattr(zeta_h5_path, 'tt', None) is not None
    bispinor_ready = (
        cfg.bispinor
        and (tt_from_fit or all(os.path.exists(p) for p in zeta_T_paths))
    )
    if cfg.bispinor and not bispinor_ready:
        _missing = [p for p in zeta_T_paths if not os.path.exists(p)]
        raise FileNotFoundError(
            f"bispinor = true, but {len(_missing)} of 3 transverse ζ files "
            f"are missing:\n  "
            + "\n  ".join(_missing)
            + f"\nRefusing to fall back to a scalar V_q: that would drop "
            f"Σ^B and return non-bispinor physics from a bispinor deck "
            f"with no symptom in any output.  Either the ζ fit did not run "
            f"for the transverse channel (check that fit_zeta received "
            f"cfg.centroids_file_current) or the files were removed after "
            f"it did.  Re-run the fit, or set bispinor = false if a scalar "
            f"run is what you want."
        )
    return zeta_dir, zeta_T_paths, bispinor_ready


def _cc_tile_from_in_memory_capture(cap, *, n_rmu_C: int, mesh_xy):
    """Build ``QirrOperator`` for the bispinor CC tile from the live pre-unfold capture.

    Avoids the redundant write-then-read of ``v_q_bispinor.h5`` when the CC
    tile is already resident on ``mesh_xy`` in canonical centroid order (and
    reuses the exact device buffer already live in the capture sink, adding
    zero extra device memory).  Returns ``None`` if the capture is absent or
    does not match the expected carrier geometry.
    """
    if cap is None or cap.X_ibz is None or int(cap.n_rmu_logical) != int(n_rmu_C):
        return None
    from jax.sharding import NamedSharding, PartitionSpec as P
    from runtime.padding import padded_mu_axis
    from symmetry_maps import QirrOperator

    cap_can = cap.canonical() if cap.mu_basis is not None else cap
    X = cap_can.X_ibz
    if not isinstance(X, jax.Array) or X.ndim != 3:
        return None
    carrier = int(padded_mu_axis(int(n_rmu_C), mesh_xy).carrier)
    want_sh = NamedSharding(mesh_xy, P(None, "x", "y"))
    if tuple(int(s) for s in X.shape[1:]) != (carrier, carrier) or X.sharding != want_sh:
        return None
    tables = cap_can.tables().logical(int(n_rmu_C)).padded(carrier)
    return QirrOperator.from_tables(X, tables)


def _compute_photon_vq(
        bvec, centroid_indices, cfg, mesh_xy, meta, print_fn, sym, vcoul_cutoff_ry, wfn,
        zeta_T_paths, zeta_dir, zeta_h5_path, *, write_v_file=True):
    """Produce the four-current Coulomb tiles and their charge and Gamma views.

    ``write_v_file`` is ``restart_tensor_writes_enabled``: without it the tiles
    stay in the process (``v_q_bispinor.ResidentBispinorV``) and ``tmp/`` gets
    no ``v_q_bispinor.h5``; the run's V consumers resolve either through
    ``v_q_bispinor.bispinor_v_source``."""
    from .v_q_bispinor import (
        tile_dataset_name,
    )
    from file_io.centroids import load_centroids as _load_centroids
    _cents_curr_path = cfg.paths.centroids_file_current
    _, _cent_T_idx_np, _ = _load_centroids(
        _cents_curr_path, meta.fft_grid)
    _cent_T_idx_for_orchestrator = np.asarray(
        _cent_T_idx_np, dtype=np.int32)
    _cent_C_idx_for_orchestrator = (
        np.asarray(jax.device_get(centroid_indices),
                   dtype=np.int32)
        if centroid_indices is not None else None)
    bispinor_h5_path = os.path.join(zeta_dir, "v_q_bispinor.h5")
    log.debug(f"\n  [bispinor] V_q^{{μ_L,ν_L}} → {bispinor_h5_path}")
    from contextlib import nullcontext
    from .v_q_bispinor import BispinorFitV
    # Tiles the fits formed from their live ζ; a family accepted for reuse is
    # read from its ζ files.
    fit_v = zeta_h5_path if isinstance(zeta_h5_path, BispinorFitV) else None
    cc_tile = None if fit_v is None else fit_v.cc
    tt_tiles = None if fit_v is None else fit_v.tt
    zeta_C_path = getattr(zeta_h5_path, 'path', zeta_h5_path)
    if tt_tiles is not None:
        n_rmu_T = int(fit_v.n_rmu_T)
    else:
        with ZetaLoader(zeta_T_paths[0]) as _z_T0:
            n_rmu_T = int(_z_T0.n_rmu_disk)
    n_rmu_C = int(meta.n_rmu)
    opened = lambda path, skip: (nullcontext() if skip
                                 else ZetaLoader(path, mesh=mesh_xy))
    with timing.section("gw_jax.V_q_compute"), \
         jax_profile.trace_section("V_q_compute_bispinor"):
        from .v_q_bispinor import compute_V_q_bispinor_g_flat_to_h5
        with opened(zeta_C_path, cc_tile is not None) as zc, \
             opened(zeta_T_paths[0], tt_tiles is not None) as zt1, \
             opened(zeta_T_paths[1], tt_tiles is not None) as zt2, \
             opened(zeta_T_paths[2], tt_tiles is not None) as zt3:
            bispinor_v, photon_g0_vectors = compute_V_q_bispinor_g_flat_to_h5(
                zeta_C_loader=zc,
                zeta_T_loaders=(zt1, zt2, zt3),
                output_h5_path=bispinor_h5_path,
                mesh_xy=mesh_xy, kgrid=meta.kgrid,
                fft_grid=meta.fft_grid, bvec=bvec,
                cell_volume=meta.cell_volume,
                sys_dim=meta.sys_dim,
                n_rmu_C=n_rmu_C, n_rmu_T=n_rmu_T,
                bare_coulomb_cutoff_ry=vcoul_cutoff_ry,
                bdot=(np.asarray(wfn.bdot, dtype=np.float64)
                       if meta.sys_dim == 0 else None),
                g_chunk=(int(cfg.memory.vq_g_chunk_size)
                         if cfg.memory.vq_g_chunk_size > 0 else None),
                print_fn=print_fn,
                sym=sym,
                centroid_C_idx=_cent_C_idx_for_orchestrator,
                centroid_T_idx=_cent_T_idx_for_orchestrator,
                use_ibz=True,
                tt_head_correction=_bispinor_tt_head(cfg),
                policy=_bispinor_v_policy(cfg, meta),
                cc_tile=cc_tile, tt_tiles=tt_tiles,
                current_basis_rows=meta.current_basis_rows,
                mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
                resident=not write_v_file,
            )
    from .restart_q_storage import peek_pre_unfold
    V_q_raw = _cc_tile_from_in_memory_capture(
        peek_pre_unfold("V_qmunu"), n_rmu_C=n_rmu_C, mesh_xy=mesh_xy)
    if V_q_raw is not None:
        log.debug("  [bispinor] reusing in-memory CC tile (0 v_q_bispinor.h5 readback)")
    else:
        from file_io.restart_bundle import read_photon_charge
        V_q_raw = read_photon_charge(bispinor_v, mesh_xy, retain_wedge=True)
    # Both views stay on the canonical file carrier, as on the scalar route:
    # Validation and restart I/O keep this order; the final wedge seam packs.
    G0_all = photon_g0_vectors[0]
    if not (uses_coupled_photon_head(cfg)
            or uses_direct_bispinor_tangential_head(cfg)):
        photon_g0_vectors = None

    head_channel = None
    if str(getattr(cfg.head, 'mc_average_placement', 'off')) != 'off':
        raise NotImplementedError(
            "mc_average_placement is not wired on the bispinor route: its "
            "head channel is built only for the BGW metal q0 shift.  Run "
            "with bispinor = false, or leave mc_average_placement = off.")
    if bool(getattr(cfg.head, 'uses_bgw_metal_q0shift', False)):
        with ZetaLoader(zeta_h5_path, mesh=mesh_xy, centroid_lattice=off_box_lattice(
                meta.mu_basis.lattice, meta.fft_grid)) as zeta_io:
            head_channel = _build_head_channel(
                zeta_io, cfg=cfg, meta=meta, wfn=wfn, bvec=bvec,
                mesh_xy=mesh_xy, sym=sym,
                centroid_indices=_cent_C_idx_for_orchestrator,
                vcoul_cutoff_ry=vcoul_cutoff_ry,
                print_fn=print_fn)
    return V_q_raw, G0_all, head_channel, photon_g0_vectors


def _compute_scalar_vq(
        bgw_v_grid_fn, bvec, centroid_indices, cfg, mesh_xy, meta, print_fn, sym,
        vcoul_cutoff_ry, wfn, zeta_h5_path):
    """Produce the scalar Coulomb operator and its live head views."""
    from .compute_vcoul import compute_all_V_q
    import contextlib
    # The μ-batch fit's ZetaG (Z store + C⁺) stands in for the file reader.
    _zeta_ctx = (contextlib.nullcontext(zeta_h5_path)
                 if hasattr(zeta_h5_path, 'contract_v')
                 else ZetaLoader(zeta_h5_path, mesh=mesh_xy,
                                 centroid_lattice=off_box_lattice(
                                     meta.mu_basis.lattice, meta.fft_grid)))
    with timing.section("gw_jax.V_q_compute"), jax_profile.trace_section("V_q_compute"):
        with _zeta_ctx as zeta_io:
            _cent_idx_np = (
                np.asarray(jax.device_get(centroid_indices),
                           dtype=np.int32)
                if centroid_indices is not None else None)
            V_q_raw, G0_all = compute_all_V_q(
                zeta_io,
                kgrid=meta.kgrid, fft_grid=meta.fft_grid,
                bvec=bvec, cell_volume=meta.cell_volume,
                mesh_xy=mesh_xy,
                sys_dim=meta.sys_dim,
                bdot=np.asarray(wfn.bdot, dtype=np.float64)
                    if meta.sys_dim == 0 else None,
                mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
                bare_coulomb_cutoff=vcoul_cutoff_ry,
                bgw_v_grid_fn=bgw_v_grid_fn,
                sym=sym,
                centroid_indices=_cent_idx_np,
                centroid_lattice=meta.mu_basis.lattice,
                g_chunk_size=int(cfg.memory.vq_g_chunk_size),
                consume_fit_factor=True,
                retain_wedge=True,
            )
            head_channel = _build_head_channel(
                zeta_io, cfg=cfg, meta=meta, wfn=wfn, bvec=bvec,
                mesh_xy=mesh_xy, sym=sym,
                centroid_indices=_cent_idx_np,
                vcoul_cutoff_ry=vcoul_cutoff_ry,
                print_fn=print_fn)
    if hasattr(zeta_h5_path, 'contract_v'):
        zeta_h5_path.close()
    return V_q_raw, G0_all, head_channel


_COULOMB_AHEAD: dict = {}


@lru_cache(maxsize=8)
def _select_q_rows_program(rows_tuple):
    """Cached canonical representative row selector; metadata only."""
    from symmetry_maps import QirrOperator
    rows = np.asarray(rows_tuple, dtype=np.int32)

    @jax.jit
    def select(values):
        return QirrOperator.of(values).at_rows(rows)
    return select


@lru_cache(maxsize=8)
def _pack_coulomb_program(basis, spec):
    """Cached canonical-to-packed centroid operator packer; metadata only."""
    @jax.jit
    def pack(values):
        return values if basis is None else basis.pack_operator(values, spec=spec)
    return pack


def precompile_coulomb_wedge_ahead(
    *, sym, centroid_indices, meta, mesh_xy, n_q_full: int | None = None,
):
    """Overlap ``_select_q_rows_program`` and ``_pack_coulomb_program`` compiles with mubatch."""
    from common.jax_compile_cache import compile_ahead
    from jax.sharding import NamedSharding, PartitionSpec as P
    from runtime.padding import padded_mu_extent
    from .v_q_g_flat import q_wedge

    wedge = q_wedge(sym=sym, centroid_indices=centroid_indices, meta=meta,
                    context="bare V on the q wedge")
    basis = getattr(meta, 'mu_basis', None)
    mu_canon = int(padded_mu_extent(int(meta.n_rmu), mesh_xy))
    spec = P(None, 'x', 'y')
    face = NamedSharding(mesh_xy, spec)
    S = jax.ShapeDtypeStruct
    futs = []
    if wedge is not None:
        tables = wedge[0]
        rows_tuple = tuple(int(v) for v in np.asarray(tables['full_rows']))
        n_q_sel = len(rows_tuple)
        if n_q_full is not None and int(n_q_full) > n_q_sel:
            sel = _select_q_rows_program(rows_tuple)
            sel_shape = (int(n_q_full), mu_canon, mu_canon)
            sel_key = ('select', rows_tuple, sel_shape, face)
            if sel_key not in _COULOMB_AHEAD:
                _COULOMB_AHEAD[sel_key] = compile_ahead(
                    sel, S(sel_shape, jnp.complex128, sharding=face))
                futs.append(_COULOMB_AHEAD[sel_key])
    else:
        n_q_sel = int(n_q_full) if n_q_full is not None else int(meta.nk_tot)
    pack = _pack_coulomb_program(basis, spec)
    pack_shape = (n_q_sel, mu_canon, mu_canon)
    pack_key = ('pack', basis, spec, pack_shape, face)
    if pack_key not in _COULOMB_AHEAD:
        _COULOMB_AHEAD[pack_key] = compile_ahead(
            pack, S(pack_shape, jnp.complex128, sharding=face))
        futs.append(_COULOMB_AHEAD[pack_key])
    return futs


def _select_coulomb_q_rows(V_full, *, sym, centroid_indices, meta):
    """Select canonical representative rows before the full parent is released.

    Return the array and the existing packed-basis q tables separately. The
    driver assigns this result before packing, so its full-zone input has no
    remaining owner when the packing program allocates its staging buffers.
    All-q validation and restart I/O have already consumed that input.
    """
    from symmetry_maps import QirrOperator
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    from .v_q_g_flat import q_wedge
    wedge = q_wedge(sym=sym, centroid_indices=centroid_indices, meta=meta,
                    context="bare V on the q wedge")
    if wedge is None:
        return V_full, None
    tables = wedge[0]
    if isinstance(V_full, QirrOperator):
        canonical = q_wedge(sym=sym, centroid_indices=centroid_indices, meta=meta,
                            context="canonical bare V on the q wedge", canonical=True)
        if canonical is None or not V_full.same_wedge(
                QirrOperator(values=None, **canonical[0])):
            raise ValueError("GATE bare_coulomb_q_identity: canonical producer tables differ")
        return V_full.values, tables
    rows_tuple = tuple(int(v) for v in np.asarray(tables['full_rows']))
    select = _select_q_rows_program(rows_tuple)
    sel_key = ('select', rows_tuple, tuple(V_full.shape), V_full.sharding)
    fut = _COULOMB_AHEAD.pop(sel_key, None)
    compiled = fut.result() if fut is not None else select.lower(V_full).compile()
    need = -agreed_chunk(-compiled_new_bytes(compiled))
    ranks = int(V_full.sharding.mesh.size)
    source = "canonical Coulomb representative rows"
    memory.admit(source,
                 [(source, memory.priced(0, source, spread=need*ranks,
                                         ranks=ranks))],
                 agreed_chunk(int(memory.room())))
    selected = compiled(V_full)
    # Completion is needed for the memory handoff, independently of timing:
    # the caller can now drop the last full-zone reference before packing.
    jax.block_until_ready(selected)
    return selected, tables


def _coulomb_on_wedge(V_selected, *, q_tables, meta):
    """Pack selected canonical rows and attach the existing q-wedge tables."""
    from symmetry_maps import QirrOperator
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    basis = getattr(meta, 'mu_basis', None)
    spec = V_selected.sharding.spec
    pack = _pack_coulomb_program(basis, spec)
    pack_key = ('pack', basis, spec, tuple(V_selected.shape), V_selected.sharding)
    fut = _COULOMB_AHEAD.pop(pack_key, None)
    compiled = fut.result() if fut is not None else pack.lower(V_selected).compile()
    need = -agreed_chunk(-compiled_new_bytes(compiled))
    ranks = int(V_selected.sharding.mesh.size)
    source = "canonical Coulomb centroid packing"
    memory.admit(source,
                 [(source, memory.priced(0, source, spread=need*ranks,
                                         ranks=ranks))],
                 agreed_chunk(int(memory.room())))
    packed = compiled(V_selected)
    timing.stage_wait(packed)
    return (QirrOperator.of(packed) if q_tables is None
            else QirrOperator(values=packed, **q_tables))


def _finalize_vq_views(
        G0_all, V_q_raw, head_channel, meta, photon_g0_vectors, print_fn):
    """Validate every canonical q row before restart I/O and wedge packing."""
    from common.collectives import gather_to_host as _gather_to_host
    G0_gathered = _gather_to_host(G0_all)
    G0 = G0_gathered
    while G0.ndim > 1:
        G0 = G0[0]
    log.debug(f"\n  V_q computed:")
    from symmetry_maps import QirrOperator
    log.debug(f"    Shape: {getattr(V_q_raw, 'shape', None)}")
    if isinstance(V_q_raw, QirrOperator):
        stats, pair, gamma, _vq0_trace, herm = _canonical_coulomb_stats(
            V_q_raw, tuple(meta.kgrid), return_gamma_checks=True)
    else:
        stats, pair, gamma = None, None, V_q_raw[0]
        _vq0_trace = float(ordered_sum(jnp.diagonal(gamma)).real)
        herm = None
    log.debug(f"    V_q=0 trace: {_vq0_trace:.4f}")
    from common import sanity
    if stats is None:
        sanity.check_finite("V_q", V_q_raw, print_fn=print_fn)
    else:
        sanity.report_finite_stats("V_q", stats, print_fn=print_fn)
    sanity.check_positive("V_q[q=0] trace", _vq0_trace, print_fn=print_fn)
    if herm is None:
        sanity.check_hermitian("V_q[q=0]", gamma, print_fn=print_fn)
    elif sanity.sanity_enabled():
        sanity.report_hermitian_residual("V_q[q=0]", *herm, print_fn=print_fn)
    if pair is None:
        sanity.check_q_conjugate_reciprocity(
            "V_q[all q]", V_q_raw, tuple(meta.kgrid), rtol=1e-5,
            print_fn=print_fn)
    else:
        sanity.report_q_conjugate_residual("V_q[all q]", *pair, rtol=1e-5,
                                          print_fn=print_fn)
    sanity.check_finite("V_q G0 (ζ_μ(G=0) at q=0)", G0, print_fn=print_fn)
    return V_q_raw, G0, head_channel, photon_g0_vectors


@lru_cache(maxsize=8)
def _canonical_coulomb_stats_program(key, mesh, width, dtype, finite_check, pair_check):
    """One fixed-width exact all-q + Gamma statistics program; cached metadata only."""
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common import sanity
    template = key.rebuild(None)
    n_mu = int(template.sym_perm.shape[-1])
    px, py = int(mesh.shape['x']), int(mesh.shape['y'])
    spec = NamedSharding(mesh, P(None, 'x', 'y'))
    shape = (width, n_mu, n_mu)
    finite = sanity.finite_stats_program(shape, dtype, spec) if finite_check else None
    sharded_diag = (n_mu % px == 0 and n_mu % py == 0)
    if sharded_diag:
        rx, ry = n_mu // px, n_mu // py

        def _trace_local(a):
            rows = jax.lax.axis_index('x') * rx + jnp.arange(rx)
            cols = jax.lax.axis_index('y') * ry + jnp.arange(ry)
            loc = jnp.sum(jnp.where(rows[:, None] == cols[None, :], a, 0))
            return ordered_psum(loc, ('x', 'y')).real

        gamma_trace = shard_map(_trace_local, mesh=mesh, in_specs=P('x', 'y'),
                                out_specs=P(), check_vma=False)
    else:
        gamma_trace = lambda a: ordered_sum(jnp.diagonal(a)).real

    @jax.jit
    def stats(values, rows, negative, valid):
        op = template.with_values(values)
        forward = op.unfold(mesh, rows=rows)
        g0 = forward[0]
        mask = valid[:, None, None]
        finite_stats = (finite(jnp.where(mask, forward, 0)) if finite is not None
                        else jnp.zeros(3, jnp.float64))
        if pair_check:
            reverse = op.unfold(mesh, rows=negative)
            pair = jnp.stack((
                jnp.max(jnp.where(mask, jnp.abs(forward-jnp.conj(reverse)), 0)),
                jnp.max(jnp.where(mask, jnp.abs(forward), 0))))
        else:
            pair = jnp.zeros(2, jnp.float64)
        trace = jnp.asarray([gamma_trace(g0)], jnp.float64)
        if finite_check:
            herm = jnp.stack((jnp.max(jnp.abs(g0 - jnp.conj(g0.T))),
                              jnp.max(jnp.abs(g0))))
        else:
            herm = jnp.zeros(2, jnp.float64)
        return jnp.concatenate((finite_stats, pair, trace, herm)), g0
    return stats


def _canonical_coulomb_stats(operator, kgrid, *, reciprocity=True,
                             return_gamma_checks=False):
    """Exact full-zone finite/reciprocity/Gamma totals in one compiled program.

    The canonical parents remain ``V_qirr(mu_X,nu_Y)``. At most one bounded
    q/−q panel pair is transported by the shared symmetry owner, and the
    ``start == 0`` panel returns ``gamma = forward[0]`` together with its
    trace and Hermiticity residual without a second compilation.
    """
    from symmetry_maps import QirrTables, QirrOperator, q_negation_index
    from common.collectives import device_put_process_local
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    from common import sanity
    values = operator.values
    mesh = values.sharding.mesh
    if (operator.n_full != int(np.prod(kgrid)) or values.ndim != 3
            or values.shape[-2] != values.shape[-1]):
        raise ValueError("GATE bare_coulomb_q_identity: wrong full q or matrix extent")
    authenticated = QirrOperator.from_tables(values, QirrTables(
        operator.irr_idx, operator.sym_idx, operator.q_irr_frac,
        operator.sym_perm, operator.L_table, operator.n_sym_spatial))
    if not operator.same_wedge(authenticated):
        raise ValueError("GATE bare_coulomb_q_identity: invalid representative rows")
    replicated = NamedSharding(mesh, P())
    programs = {}
    widths = []
    checks = sanity.sanity_enabled()
    n_queries = operator.n_full if checks else 1  # only the always-live q0 trace
    width = min(64, n_queries)
    while width not in widths:
        widths.append(width)
        width = max(1, width//2)
    negative = np.asarray(q_negation_index(kgrid), np.int32)

    def operands(start, count):
        query = np.minimum(start + np.arange(count), operator.n_full-1).astype(np.int32)
        return tuple(device_put_process_local(a, replicated) for a in
                     (query, negative[query], start + np.arange(count) < operator.n_full))

    def price(count):
        program = _canonical_coulomb_stats_program(
            operator.wedge_key(), mesh, count, str(values.dtype), checks,
            checks and reciprocity)
        compiled = program.lower(values, *operands(0, count)).compile()
        programs[count] = compiled
        need = -agreed_chunk(-compiled_new_bytes(compiled))
        return memory.priced(0, "canonical Coulomb all-q validation",
                             spread=need*int(mesh.size), ranks=int(mesh.size))

    chosen = memory.admit("canonical Coulomb all-q validation",
        [(count, lambda count=count: price(count)) for count in widths],
        agreed_chunk(int(memory.room())))
    totals = np.zeros(5, np.float64)
    gamma = None
    vq0_trace = 0.0
    herm = (0.0, 0.0)
    for start in range(0, n_queries, chosen):
        result, first = programs[chosen](values, *operands(start, chosen))
        numbers = np.asarray(jax.device_get(result))
        if start == 0:
            gamma = first
            vq0_trace = float(numbers[5])
            herm = (float(numbers[6]), float(numbers[7]))
        else:
            del first
        totals[:2] += numbers[:2]
        totals[2:5] = np.maximum(totals[2:5], numbers[2:5])
    size = operator.n_full * int(values.shape[-2]) * int(values.shape[-1])
    out = ((int(totals[0]), int(totals[1]), float(totals[2]), size),
           (float(totals[3]), float(totals[4])), gamma)
    return (*out, vq0_trace, herm) if return_gamma_checks else out


def _fsync_path(path) -> None:
	"""Flush one written file path without stalling every filesystem on the node."""
	if not path or not isinstance(path, (str, os.PathLike)):
		return
	try:
		fd = os.open(os.fspath(path), os.O_RDONLY)
	except OSError:
		return
	try:
		os.fsync(fd)
	except OSError:
		pass
	finally:
		os.close(fd)


def _flush_zeta_files_if_disk(zeta_h5_path, cfg) -> None:
	"""Flush disk-backed zeta files with targeted fsync; skip for in-memory fits."""
	# Pure in-memory ZetaG (scalar route G) or in-memory BispinorFitV: no files written to disk.
	is_in_memory_scalar = hasattr(zeta_h5_path, 'contract_v') and not cfg.bispinor
	is_in_memory_bispinor = (
		getattr(zeta_h5_path, 'tt', None) is not None
		and getattr(zeta_h5_path, 'cc', None) is not None
	)
	if is_in_memory_scalar or is_in_memory_bispinor:
		return
	paths = []
	base_path = getattr(zeta_h5_path, 'path', zeta_h5_path)
	if isinstance(base_path, (str, os.PathLike)) and os.path.exists(base_path):
		paths.append(base_path)
	if cfg.bispinor and isinstance(base_path, (str, os.PathLike)):
		zeta_dir = os.path.dirname(os.fspath(base_path))
		for mu_L in (1, 2, 3):
			p = os.path.join(zeta_dir, f"zeta_q_mu{mu_L}.h5")
			if os.path.exists(p):
				paths.append(p)
	if not paths:
		return
	if jax.process_index() == 0:
		for p in paths:
			_fsync_path(p)
	barrier("zeta_flush")


def compute_V_q(zeta_h5_path, wfn, meta, mesh_xy, cfg, mem_est=None, print_fn=print, bgw_v_grid_fn=None, sym=None, centroid_indices=None, *, write_v_file=True):
	"""Produce bare Coulomb and head views; see docs/theory/bispinor-gw.md#dyson."""
	from .compute_vcoul import compute_all_V_q
	photon_g0_vectors = None

	_flush_zeta_files_if_disk(zeta_h5_path, cfg)
	(bvec, vcoul_cutoff_ry) = _vcoul_geometry_and_budget(
	    cfg, mem_est, print_fn, wfn)
	(zeta_dir, zeta_T_paths, bispinor_ready) = _vcoul_transverse_inputs(
	    cfg, zeta_h5_path)
	if bispinor_ready:
	    if hasattr(zeta_h5_path, 'contract_v'):
	        # The four-current tiles read the charge ζ file the fit wrote.
	        zeta_h5_path.close()
	        zeta_h5_path = zeta_h5_path.path
	    (V_q_raw, G0_all, head_channel, photon_g0_vectors) = _compute_photon_vq(
	        bvec, centroid_indices, cfg, mesh_xy, meta, print_fn, sym, vcoul_cutoff_ry, wfn,
	        zeta_T_paths, zeta_dir, zeta_h5_path, write_v_file=write_v_file)
	else:
	    (V_q_raw, G0_all, head_channel) = _compute_scalar_vq(
	        bgw_v_grid_fn, bvec, centroid_indices, cfg, mesh_xy, meta, print_fn, sym,
	        vcoul_cutoff_ry, wfn, zeta_h5_path)
	return _finalize_vq_views(
	    G0_all, V_q_raw, head_channel, meta, photon_g0_vectors, print_fn)




def _prepare_parent_wavefunction_plan(
	cfg, meta, wfn, band_slices, *, sym, centroid_indices, mesh_xy,
	print_fn=print,
):
	"""Require exact typed parent transport for every supported GW consumer."""
	from .centroid_k_unfold import build_centroid_k_unfold_plan
	from file_io.restart_bundle import require_parent_screening_consumer

	require_parent_screening_consumer(cfg)
	plan = build_centroid_k_unfold_plan(
		sym, centroid_indices, meta.mu_basis.lattice, mesh_xy,
		nspinor=int(meta.nspinor), parent_k_frac=wfn.kvecs(k=sym.parent_k_domain),
		layout=meta.mu_basis.layout)
	return plan, True, True


def _route_g_cylinder(wfn, meta):
	"""``(n_col, n_s)`` of the full-zone ψ spheres' cylinder along the route-G
	plane axis (the planner prices the owner's D cylinder with it)."""
	from common.wfn_transforms import psi_cylinder_tables
	fg = tuple(int(v) for v in meta.fft_grid)
	ci, _, _ = psi_cylinder_tables(wfn.box_index(k="full_bz"), fg, int(np.argmax(fg)),
	                               ngkmax=int(wfn.ngkmax))
	return int(ci.shape[1]), int(ci.shape[2])


class _SpilledParentPsiG:
    """Host-spilled ``ParentPsiG`` carried between charge and current ζ fits.

    Holds one rank's 1/P G-slot tile in host RAM across the charge ζ fit so
    the current ζ fit restores it with zero second WFN.h5 read and zero extra
    device HWM during the charge fit.
    """

    def __init__(self, *, spill, sphere_index, kvecs_frac, band_range):
        self._spill = spill
        self.sphere_index = sphere_index
        self.kvecs_frac = kvecs_frac
        self.band_range = band_range

    def restore(self):
        from common.collectives import restore_from_host
        from common.psi_G_store import ParentPsiG

        if self._spill is None:
            raise RuntimeError("_SpilledParentPsiG.restore: already consumed")
        psi_G = restore_from_host(self._spill)
        self._spill = None
        return ParentPsiG(
            psi_G, None, self.sphere_index, self.kvecs_frac,
            self.band_range, None)


def should_spill_parent_psi_during_cct(
    psi_g_bytes: float,
    cct_factor_bytes: float,
    faces_bytes: float,
    budget_bytes: float,
    *,
    threshold: float = 0.75,
) -> bool:
    """True when holding ``parent_psi.psi_G`` across ``CCT + cholesky`` risks OOM."""
    if float(psi_g_bytes) <= 0.0 or float(budget_bytes) <= 0.0:
        return False
    return (float(psi_g_bytes) + float(cct_factor_bytes) + float(faces_bytes)) > (
        float(threshold) * float(budget_bytes)
    )


def spill_parent_psi_g(parent_psi) -> _SpilledParentPsiG:
    """Spill ``parent_psi.psi_G`` (1/P local shards) to host RAM and free device memory."""
    from common.collectives import spill_to_host

    if isinstance(parent_psi, _SpilledParentPsiG):
        return parent_psi
    spill = spill_to_host(parent_psi.psi_G)
    parent_psi.psi_G.delete()
    return _SpilledParentPsiG(
        spill=spill,
        sphere_index=parent_psi.sphere_index,
        kvecs_frac=parent_psi.kvecs_frac,
        band_range=parent_psi.band_range,
    )


def check_zstore_host_ram(
    store_bytes_per_rank: float,
    *,
    avail_bytes_per_rank: float | None = None,
    warn_frac: float = 0.8,
) -> tuple[bool, str | None]:
    """Warn before host ``ZStore`` allocation when bytes approach ``0.8 * MemAvailable``."""
    store = float(store_bytes_per_rank)
    if store <= 0.0:
        return False, None
    if avail_bytes_per_rank is None:
        from common.gpu_utils import get_host_memory_available_gb, _processes_on_this_node
        avail_gb = get_host_memory_available_gb()
        if avail_gb is None:
            return False, None
        avail = float(avail_gb) * 1e9 / max(1, int(_processes_on_this_node()))
    else:
        avail = float(avail_bytes_per_rank)
    if avail <= 0.0:
        return False, None
    frac = store / avail
    if frac >= float(warn_frac):
        msg = (
            f"Host ZStore requires {store / 1e9:.2f} GB/rank vs "
            f"{avail / 1e9:.2f} GB/rank MemAvailable ({frac:.0%} >= "
            f"{float(warn_frac):.0%}); consider disk ZStore placement or more ranks."
        )
        log.warning("  [zstore host-RAM guard] %s", msg)
        return True, msg
    return False, None


@lru_cache(maxsize=16)
def _zero_small_spinors_donate(mesh):
    """In-place donated zeroing of lower two bispinor components ``[ψ_L; ψ_S] -> [ψ_L; 0]``."""
    from functools import partial
    from jax.sharding import NamedSharding, PartitionSpec as P

    spec = NamedSharding(mesh, P(None, None, None, ("x", "y")))

    @partial(jax.jit, donate_argnums=(0,), out_shardings=spec)
    def _zero(psi_g):
        return psi_g.at[:, :, 2:, :].set(jnp.zeros((), dtype=psi_g.dtype))

    return _zero


@lru_cache(maxsize=16)
def _slice_charge_spinors(mesh):
    """Extract leading 2 Pauli spinor components ``[ψ_L; ψ_S] -> ψ_L`` on G slots."""
    from functools import partial
    from jax.sharding import NamedSharding, PartitionSpec as P

    spec = NamedSharding(mesh, P(None, None, None, ("x", "y")))

    @partial(jax.jit, out_shardings=spec)
    def _slice(psi_g):
        return psi_g[:, :, :2, :]

    return _slice


@lru_cache(maxsize=16)
def _hartree_band_insert_kernel(mesh, n_copy: int):
    """Insert ``n_copy`` leading bands from a band-sharded chunk into the Hartree buffer."""
    from functools import partial
    from jax.sharding import NamedSharding
    from common.wfn_layout import band_sphere_spec

    spec = NamedSharding(mesh, band_sphere_spec())

    @partial(jax.jit, donate_argnums=(0,), out_shardings=spec)
    def _insert(dst, chunk, dst_b0):
        z = jnp.int32(0)
        part = (chunk if int(chunk.shape[1]) == n_copy
                else jax.lax.dynamic_slice_in_dim(chunk, z, n_copy, axis=1))
        return jax.lax.dynamic_update_slice(dst, part, (z, dst_b0, z, z))

    return _insert


@lru_cache(maxsize=16)
def _gslot_to_band_hartree_kernel(mesh, nb_hartree: int, nb_pad: int, ngk_in: int):
    """Reshard retained ``[0, nb_hartree)`` G-slot slice back to ``band_sphere_spec()``."""
    from functools import partial
    from jax.sharding import NamedSharding
    from common.wfn_layout import band_sphere_spec

    spec = NamedSharding(mesh, band_sphere_spec())

    @partial(jax.jit, out_shardings=spec)
    def _convert(psi_g):
        sl = psi_g[:, :nb_pad, :, :ngk_in]
        mask = (jnp.arange(nb_pad) < nb_hartree)[None, :, None, None]
        return jnp.where(mask, sl, jnp.zeros((), dtype=sl.dtype))

    return _convert


@lru_cache(maxsize=None)
def _dual_gslot_face_kernel(
    mesh, fft_grid: tuple, nk: int, bc_w: int,
    ns_charge: int, ns_curr: int, ngk_c: int,
    mu_pad_C: int, mu_t_C: int,
    mu_pad_T: int, mu_t_T: int,
    ngk_in: int | None = None,
):
    """Single-pass band-sharded 4-spinor ψ → G-slots + BOTH charge & current centroid faces.

    Performs ONE band→G ``all_to_all`` and computes separable 1-D FFT twiddle
    tables ONCE, then evaluates:
    - the 4-component current centroid DFT onto ``(acc_y_T, acc_x_T)``, and
    - the 2-component large-block charge centroid DFT onto ``(acc_y_C, acc_x_C)``
      (exact zero-fill on spinors 2..3 when ``ns_charge == 4``),
    eliminating 50% of bispinor WFN.h5 reads, all-to-alls, and charge DFT FLOPs.
    """
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    from common.collectives import to_transpose_partner
    from common.wfn_layout import PSI_NMU_ACC_SPEC, PSI_MUNT_ACC_SPEC
    from lxkit import ordered_psum_scatter

    nx, ny, nz = fft_grid
    n_rtot = nx * ny * nz
    XY = ("x", "y")
    P_ = int(mesh.size)
    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    if px != py:
        raise ValueError(f"_dual_gslot_face_kernel: mesh {px}x{py} is not square")
    ngk_src = ngk_c if ngk_in is None else int(ngk_in)
    ngk_l = ngk_c // P_
    n_t_C = mu_pad_C // mu_t_C
    n_t_T = mu_pad_T // mu_t_T
    inv_sqrt_n = 1.0 / np.sqrt(float(n_rtot))

    def local(psi, sidx, kvecs, r_mu_C, w_mu_C, r_mu_T, w_mu_T,
              acc_y_C, acc_x_C, acc_y_T, acc_x_T, b0):
        if ngk_src < ngk_c:
            psi = jnp.pad(psi, ((0, 0), (0, 0), (0, 0), (0, ngk_c - ngk_src)))
        # ONE all-to-all moves (nk, bc_w/P, 4, ngk_c) -> (nk, bc_w, 4, ngk_l).
        g = jax.lax.all_to_all(psi, XY, split_axis=3, concat_axis=1, tiled=True)
        p = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")
        idx = jax.lax.dynamic_slice_in_dim(sidx, p * ngk_l, ngk_l, axis=1)
        valid = idx < n_rtot
        c = jnp.where(valid, idx, 0)
        G = jnp.stack([c // (ny * nz), (c // nz) % ny, c % nz], axis=-1)
        grid = jnp.asarray((nx, ny, nz), dtype=jnp.float64)
        tw_x = jnp.exp(2j * jnp.pi * jnp.arange(nx, dtype=jnp.float64) / float(nx))
        tw_y = jnp.exp(2j * jnp.pi * jnp.arange(ny, dtype=jnp.float64) / float(ny))
        tw_z = jnp.exp(2j * jnp.pi * jnp.arange(nz, dtype=jnp.float64) / float(nz))
        r_t_C = r_mu_C.reshape(n_t_C, mu_t_C, 3)
        r_frac_t_C = (r_mu_C.astype(jnp.float64) / grid[None, :]).reshape(n_t_C, mu_t_C, 3)
        w_t_C = w_mu_C.reshape(n_t_C, mu_t_C)
        r_t_T = r_mu_T.reshape(n_t_T, mu_t_T, 3)
        r_frac_t_T = (r_mu_T.astype(jnp.float64) / grid[None, :]).reshape(n_t_T, mu_t_T, 3)
        w_t_T = w_mu_T.reshape(n_t_T, mu_t_T)

        def _sample_tiles(a_flat, Gx, Gy, Gz, vk, kv, r_t, r_frac_t, w_t,
                          n_spin_eff, mu_pad):
            def one_tile(args):
                r, r_frac, w = args
                ex = tw_x[(Gx * r[None, :, 0]) % nx]
                ey = tw_y[(Gy * r[None, :, 1]) % ny]
                ez = tw_z[(Gz * r[None, :, 2]) % nz]
                E = jnp.where(vk[:, None], (ex * ey) * ez, 0.0)
                bloch = jnp.exp(2j * jnp.pi * jnp.sum(
                    kv[None, :] * r_frac, axis=-1)) * w * inv_sqrt_n
                return (a_flat @ E) * bloch[None, :]

            X = jax.lax.map(one_tile, (r_t, r_frac_t, w_t))
            X = jnp.moveaxis(X, 0, 1).reshape(bc_w, n_spin_eff, mu_pad)
            Xs = ordered_psum_scatter(X, XY, scatter_dimension=2, tiled=True)
            return to_transpose_partner(Xs, px), jnp.conj(Xs)

        def one_k(carry, kk):
            ay_C, ax_C, ay_T, ax_T = carry
            gk, Gk, vk, kv = g[kk], G[kk], valid[kk], kvecs[kk]
            Gx, Gy, Gz = Gk[:, 0:1], Gk[:, 1:2], Gk[:, 2:3]
            z = jnp.int32(0)

            # Current centroid face (all 4 spinor components [ψ_L; ψ_S]).
            Xy_T, Xx_T = _sample_tiles(
                gk.reshape(bc_w * ns_curr, ngk_l), Gx, Gy, Gz, vk, kv,
                r_t_T, r_frac_t_T, w_t_T, ns_curr, mu_pad_T)
            ay_T = jax.lax.dynamic_update_slice(ay_T, Xy_T[None], (kk, b0, z, z))
            ax_T = jax.lax.dynamic_update_slice(ax_T, Xx_T[None], (kk, b0, z, z))

            # Charge centroid face (2 large-block spinors ψ_L; exact zeros in 2..3 if ns_charge == 4).
            Xy_C, Xx_C = _sample_tiles(
                gk[:, :2, :].reshape(bc_w * 2, ngk_l), Gx, Gy, Gz, vk, kv,
                r_t_C, r_frac_t_C, w_t_C, 2, mu_pad_C)
            if ns_charge == 4:
                Xy_C = jnp.pad(Xy_C, ((0, 0), (0, 2), (0, 0)))
                Xx_C = jnp.pad(Xx_C, ((0, 0), (0, 2), (0, 0)))
            ay_C = jax.lax.dynamic_update_slice(ay_C, Xy_C[None], (kk, b0, z, z))
            ax_C = jax.lax.dynamic_update_slice(ax_C, Xx_C[None], (kk, b0, z, z))
            return (ay_C, ax_C, ay_T, ax_T), None

        (acc_y_C, acc_x_C, acc_y_T, acc_x_T), _ = jax.lax.scan(
            one_k, (acc_y_C, acc_x_C, acc_y_T, acc_x_T),
            jnp.arange(nk, dtype=jnp.int32), unroll=1)
        return g, acc_y_C, acc_x_C, acc_y_T, acc_x_T

    rep = P()
    fn = shard_map(
        local, mesh=mesh,
        in_specs=(
            P(None, XY, None, None), rep, rep,
            rep, rep, rep, rep,
            PSI_NMU_ACC_SPEC, PSI_MUNT_ACC_SPEC,
            PSI_NMU_ACC_SPEC, PSI_MUNT_ACC_SPEC,
            rep,
        ),
        out_specs=(
            P(None, None, None, XY),
            PSI_NMU_ACC_SPEC, PSI_MUNT_ACC_SPEC,
            PSI_NMU_ACC_SPEC, PSI_MUNT_ACC_SPEC,
        ),
        check_vma=False,
    )
    return jax.jit(fn, donate_argnums=(7, 8, 9, 10))


def load_dual_centroid_parent_psi_G(
    *,
    wfn,
    mesh_xy,
    meta_charge,
    centroid_indices_charge,
    meta_current,
    centroid_indices_current,
    band_range: tuple[int, int],
    band_chunk: int,
    store_band_range: tuple[int, int] | None = None,
    need_charge_store: bool = True,
    need_current_store: bool = True,
    current_lift: str,
    k_domain: str = "ibz",
    mu_tile_bytes: int | None = None,
    hartree_nb: int | None = None,
    print_fn=print,
):
    """Single-pass bispinor WFN.h5 loader producing BOTH charge and current centroid faces + stores.

    Reads each band chunk of ``WFN.h5`` ONCE with ``current_lift``
    (``[ψ_L; (α/2)σ·(k+G)ψ_L]``), performs ONE band→G all-to-all, samples
    BOTH the charge centroids (from ``ψ_L``, zeroing lower spinors for the
    large-block charge carrier) and the current centroids (all 4 spinors),
    and optionally retains the bounded ``[0, hartree_nb)`` occupied slice on
    host for :mod:`gw.hartree` so Hartree pays 0 extra WFN.h5 reads.

    When both charge and current ζ fits need a G-slot store, the 4-component
    current store is spilled to host (1/P per rank) and the lower two spinors
    are zeroed in-place on device for the charge fit — keeping device HWM
    equal to a single store while eliminating the second WFN.h5 read and FFT.
    """
    import time as _time
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local, spill_to_host
    from common.psi_G_store import (
        ParentPsiG, _gslot_faces_kernel, _gslot_insert_kernel,
        _gslot_zeros_kernel, _pad_sphere_index)
    from common.wfn_layout import (
        band_sphere_spec, PSI_NMU_SPEC, PSI_MUNT_SPEC,
        PSI_NMU_ACC_SPEC, PSI_MUNT_ACC_SPEC)
    from common.wfn_transforms import (
        load_psi_gflat_padded, _centroid_sampling_geometry,
        _centroid_sampling_shardings, _centroid_face_kernels,
        _finish_centroid_faces, _priced_executable)
    from runtime.padding import mesh_divisor, padded_axis
    from runtime.tiles import TILE_BYTES
    from .hartree import can_retain_occupied_psi_G, retain_occupied_psi_G

    P_ = int(mesh_divisor(mesh_xy))
    fft_grid = tuple(int(v) for v in meta_current.fft_grid)
    if tuple(int(v) for v in meta_charge.fft_grid) != fft_grid:
        raise ValueError(
            "load_dual_centroid_parent_psi_G: charge and current FFT grids differ: "
            f"{tuple(int(v) for v in meta_charge.fft_grid)} vs {fft_grid}")
    ns_charge = int(meta_charge.nspinor)
    ns_curr = int(meta_current.nspinor)
    if ns_curr != 4 or ns_charge not in (2, 4):
        raise ValueError(
            f"load_dual_centroid_parent_psi_G: expected ns_curr=4 and "
            f"ns_charge in (2, 4); got ({ns_charge}, {ns_curr})")
    n_rtot = int(np.prod(fft_grid))
    b0, b1 = (int(v) for v in band_range)
    keep0, keep1 = ((b0, b1) if store_band_range is None
                    else tuple(int(v) for v in store_band_range))
    if not b0 <= keep0 < keep1 <= b1:
        raise ValueError(
            f"load_dual_centroid_parent_psi_G: retained bands {(keep0, keep1)} "
            f"must lie inside read bands {(b0, b1)}")

    w = padded_axis(int(band_chunk), P_, name="ψ(G) band chunk").carrier
    nb_c = padded_axis(b1 - b0, P_, name="ψ(G) band carrier").carrier
    nb_keep = padded_axis(keep1 - keep0, P_, name="ψ(G) retained bands").carrier
    ngk_in = int(wfn.ngkmax)
    ngk_c = padded_axis(ngk_in, P_, name="ψ(G) G-slot carrier").carrier
    ngk_l = ngk_c // P_
    k_spec = "ibz" if k_domain == "ibz" else "full_bz"
    nk = int(wfn.nkpts) if k_spec == "ibz" else int(meta_current.nk_tot)

    sidx_np = _pad_sphere_index(wfn.box_index(k=k_spec), ngk_c, n_rtot)
    kvecs = wfn.kvecs(k=k_spec)
    rep = NamedSharding(mesh_xy, P())
    sidx = device_put_process_local(sidx_np, NamedSharding(mesh_xy, P(None, None)))
    kvecs_dev = device_put_process_local(kvecs, NamedSharding(mesh_xy, P(None, None)))

    tile_budget = int(TILE_BYTES // 4 if mu_tile_bytes is None else mu_tile_bytes)

    def _prep_family(meta_f, cent_f, ns_f, label):
        (_, _, _, _, _, _, _, mu_basis, mu_active_mask, n_rmu, cidx_np, _) = (
            _centroid_sampling_geometry(
                (b0, b0 + nb_c), cent_f, k_spec, meta_f, None, False,
                None, wfn))
        (_, _, _, _, _, _, stage_Y, stage_X, mu_pad, _) = (
            _centroid_sampling_shardings(mesh_xy, meta_f, mu_basis, n_rmu, wfn))
        mu_pad = int(mu_pad)
        if mu_pad % P_:
            raise ValueError(
                f"load_dual_centroid_parent_psi_G ({label}): centroid carrier "
                f"{mu_pad} does not divide over {P_} ranks")
        mu_t = max(1, min(mu_pad, tile_budget // (16 * max(ngk_l, 1))))
        while mu_pad % mu_t:
            mu_t -= 1
        r_mu = np.zeros((mu_pad, 3), dtype=np.int32)
        r_mu[:n_rmu] = cidx_np
        w_mu = np.zeros((mu_pad,), dtype=np.float64)
        w_mu[:n_rmu] = 1.0 if mu_active_mask is None else mu_active_mask
        r_mu_dev = device_put_process_local(r_mu, rep)
        w_mu_dev = device_put_process_local(w_mu, rep)
        face_shape = (nk, nb_c, ns_f, mu_pad)
        zero_faces = _gslot_zeros_kernel(
            mesh_xy, (face_shape, face_shape),
            (PSI_NMU_ACC_SPEC, PSI_MUNT_ACC_SPEC))
        acc_y, acc_x = _priced_executable(
            zero_faces, (), f"psi_G_store.dual.zero_faces_{label}")()
        out_Y = NamedSharding(mesh_xy, PSI_NMU_SPEC)
        out_X = NamedSharding(mesh_xy, PSI_MUNT_SPEC)
        _, finish = _centroid_face_kernels(
            b0, meta_f, mu_active_mask, n_rmu, mu_pad, b1 - b0, out_X, out_Y,
            stage_X, stage_Y)
        return mu_pad, mu_t, r_mu_dev, w_mu_dev, acc_y, acc_x, finish

    mu_pad_C, mu_t_C, r_mu_C, w_mu_C, acc_y_C, acc_x_C, finish_C = _prep_family(
        meta_charge, centroid_indices_charge, ns_charge, "charge")
    mu_pad_T, mu_t_T, r_mu_T, w_mu_T, acc_y_T, acc_x_T, finish_T = _prep_family(
        meta_current, centroid_indices_current, ns_curr, "current")

    need_store = bool(need_charge_store or need_current_store)
    gspec_p = P(None, None, None, ("x", "y"))
    gspec = NamedSharding(mesh_xy, gspec_p)
    store = None
    if need_store:
        zero_store = _gslot_zeros_kernel(
            mesh_xy, ((nk, nb_keep, ns_curr, ngk_c),), (gspec_p,))
        store = _priced_executable(zero_store, (), "psi_G_store.dual.zero_store")()

    retain_hartree = (
        hartree_nb is not None
        and b0 == 0
        and 0 < int(hartree_nb) <= min(b1, int(wfn.nbands))
        and can_retain_occupied_psi_G(
            nk=nk, nb=int(hartree_nb), ns=ns_curr, ngkmax=ngk_in, mesh=mesh_xy)
    )
    nb_h = int(hartree_nb) if retain_hartree else 0
    hartree_dev = None
    hartree_spilled = False
    if retain_hartree:
        nb_h_pad = int(padded_axis(nb_h, P_, name="Hartree retained bands").carrier)
        zero_h = _gslot_zeros_kernel(
            mesh_xy, ((nk, nb_h_pad, ns_curr, ngk_in),), (band_sphere_spec(),))
        hartree_dev = zero_h()

    from common.jax_compile_cache import compile_ahead
    from common.wfn_transforms import _EXECUTABLES, _cached_jit
    from common.gpu_utils import device_budget_bytes as _dev_budget
    from lxkit import memory as _lx_memory
    from runtime.aot_memory import compiled_price as _compiled_price

    def _start_ahead(kern, args):
        key = (kern, tuple((tuple(a.shape), str(a.dtype), getattr(a, "sharding", None))
                           for a in jax.tree.leaves(args)))
        if key in _EXECUTABLES:
            return key, None
        return key, compile_ahead(kern, *args)

    def _finish_priced(key, fut, stage, extra=0):
        if key not in _EXECUTABLES:
            _EXECUTABLES[key] = fut.result()
        compiled = _EXECUTABLES[key]
        _dev_budget()
        ranks = len(jax.tree.leaves(compiled.output_shardings)[0].device_set)
        face = all(isinstance(s, NamedSharding) and set(jax.tree.leaves(tuple(s.spec)))
                   == set(s.mesh.axis_names) for s in jax.tree.leaves(compiled.output_shardings))
        price = replace(_compiled_price(compiled=compiled, ranks=ranks, face=face,
                        source=stage, extra=int(extra)), increment=True)
        _lx_memory.admit(stage, price, _lx_memory.room(bucketed=False))
        _lx_memory.book(price)
        return compiled

    t_read = t_xform = t_keep = 0.0
    consumers, inserts = {}, {}
    convert = _gslot_faces_kernel(mesh_xy)
    _fin_C_kern = _cached_jit(
        'centroid_finish', (finish_C, int(nk), convert),
        lambda: jax.jit(lambda y, x: finish_C(*convert(y, x), nk)))
    _fin_T_kern = _cached_jit(
        'centroid_finish', (finish_T, int(nk), convert),
        lambda: jax.jit(lambda y, x: finish_T(*convert(y, x), nk)))
    finish_C_pending = _start_ahead(_fin_C_kern, (acc_y_C, acc_x_C))
    finish_T_pending = _start_ahead(_fin_T_kern, (acc_y_T, acc_x_T))
    pending = None
    for lo in range(b0, b0 + nb_c, w):
        if lo >= int(wfn.nbands):
            continue
        wc = min(w, b0 + nb_c - lo)
        first, last = max(lo, keep0), min(lo + wc, keep1)
        n_copy = last - first
        chunk_bytes = nk * wc * ns_curr * ngk_c * 16 // P_
        consumer_pending = None
        if wc not in consumers:
            kern = _dual_gslot_face_kernel(
                mesh_xy, fft_grid, nk, wc, ns_charge, ns_curr, ngk_c,
                mu_pad_C, mu_t_C, mu_pad_T, mu_t_T, ngk_in=ngk_in)
            abstract = jax.ShapeDtypeStruct(
                (nk, wc, ns_curr, ngk_in), jnp.complex128,
                sharding=NamedSharding(mesh_xy, band_sphere_spec()))
            args = (
                abstract, sidx, kvecs_dev, r_mu_C, w_mu_C, r_mu_T, w_mu_T,
                acc_y_C, acc_x_C, acc_y_T, acc_x_T, jnp.int32(0),
            )
            consumer_pending = _start_ahead(kern, args)
        insert_pending = None
        if need_store and n_copy > 0 and (wc, n_copy) not in inserts:
            g_abs = jax.ShapeDtypeStruct(
                (nk, wc, ns_curr, ngk_c), jnp.complex128, sharding=gspec)
            insert_pending = _start_ahead(
                _gslot_insert_kernel(mesh_xy, n_copy),
                (store, g_abs, jnp.int32(0), jnp.int32(0)))

        t0 = _time.perf_counter()
        with timing.section("psi_G_store.gslot.read"):
            chunk = load_psi_gflat_padded(
                wfn, (lo, min(lo + wc, b1)), mesh_xy=mesh_xy,
                bispinor=True, pad_to=wc, k=k_spec,
                sharding=band_sphere_spec(), bispinor_lift=current_lift)
            if chunk is None:
                continue
        t1 = _time.perf_counter()

        if consumer_pending is not None:
            consumers[wc] = _finish_priced(
                *consumer_pending, "psi_G_store.dual.a2a_faces", extra=chunk_bytes)
        if insert_pending is not None:
            inserts[(wc, n_copy)] = _finish_priced(
                *insert_pending, "psi_G_store.dual.keep", extra=chunk_bytes)

        if retain_hartree and not hartree_spilled and lo < nb_h:
            n_h_copy = min(wc, nb_h - lo)
            hartree_dev = _hartree_band_insert_kernel(mesh_xy, n_h_copy)(
                hartree_dev, chunk, jnp.int32(lo))
            if lo + wc >= nb_h:
                retain_occupied_psi_G(
                    wfn=wfn, k_domain=k_spec, nb_logical=nb_h,
                    bispinor=True, bispinor_lift=current_lift,
                    mesh=mesh_xy, psi_G=hartree_dev)
                del hartree_dev
                hartree_dev = None
                hartree_spilled = True

        if pending is not None:
            jax.block_until_ready(pending)
            pending = None

        args = (
            chunk, sidx, kvecs_dev, r_mu_C, w_mu_C, r_mu_T, w_mu_T,
            acc_y_C, acc_x_C, acc_y_T, acc_x_T, jnp.int32(lo - b0),
        )
        with timing.section("psi_G_store.gslot.a2a_faces"):
            g_chunk, acc_y_C, acc_x_C, acc_y_T, acc_x_T = consumers[wc](*args)
            del args, chunk
        t2 = _time.perf_counter()

        with timing.section("psi_G_store.gslot.keep"):
            if need_store and n_copy > 0:
                store = inserts[(wc, n_copy)](
                    store, g_chunk, jnp.int32(first - lo), jnp.int32(first - keep0))
                pending = (store, acc_y_C, acc_x_C, acc_y_T, acc_x_T)
            else:
                pending = (acc_y_C, acc_x_C, acc_y_T, acc_x_T)
            del g_chunk
        t3 = _time.perf_counter()
        t_read += t1 - t0
        t_xform += t2 - t1
        t_keep += t3 - t2

    if retain_hartree and not hartree_spilled and hartree_dev is not None:
        retain_occupied_psi_G(
            wfn=wfn, k_domain=k_spec, nb_logical=nb_h,
            bispinor=True, bispinor_lift=current_lift,
            mesh=mesh_xy, psi_G=hartree_dev)
        del hartree_dev

    for _fin_pend in (finish_C_pending, finish_T_pending):
        if _fin_pend is not None and _fin_pend[1] is not None:
            _fk, _ff = _fin_pend
            if _fk not in _EXECUTABLES:
                _EXECUTABLES[_fk] = _ff.result()
    faces_C = _finish_centroid_faces(finish_C, (acc_y_C, acc_x_C), nk, convert=convert)
    faces_T = _finish_centroid_faces(finish_T, (acc_y_T, acc_x_T), nk, convert=convert)

    parent_psi_C = parent_psi_T = None
    if need_charge_store and need_current_store:
        from common.collectives import HostSpill
        # Copy each local 1/P shard to host for the subsequent current fit,
        # then transform the live device buffer into the charge store without
        # a redundant H2D round-trip (donated in-place when ns_charge == 4).
        jax.block_until_ready(store)
        spill_T = HostSpill(
            shape=tuple(int(s) for s in store.shape),
            sharding=store.sharding,
            shards=[(shard.device, np.array(jax.device_get(shard.data), copy=True))
                    for shard in store.addressable_shards],
        )
        parent_psi_T = _SpilledParentPsiG(
            spill=spill_T, sphere_index=sidx, kvecs_frac=kvecs,
            band_range=(keep0, keep1))
        if ns_charge == 4:
            store_C = _zero_small_spinors_donate(mesh_xy)(store)
        else:
            store_C = _slice_charge_spinors(mesh_xy)(store)
            store.delete()
        parent_psi_C = ParentPsiG(
            store_C, None, sidx, kvecs, (keep0, keep1), None)
    elif need_charge_store:
        if ns_charge == 4:
            store_C = _zero_small_spinors_donate(mesh_xy)(store)
        else:
            store_C = _slice_charge_spinors(mesh_xy)(store)
            store.delete()
        parent_psi_C = ParentPsiG(
            store_C, None, sidx, kvecs, (keep0, keep1), None)
    elif need_current_store:
        parent_psi_T = ParentPsiG(
            store, None, sidx, kvecs, (keep0, keep1), None)

    print_fn(
        f"  ψ(G) dual-centroid one-read: {nk} k × {nb_c} bands × {ngk_c} G slots "
        f"({b1 - b0} logical) in chunks of {w}; read {t_read:.2f}s, "
        f"all-to-all + dual centroid DFT {t_xform:.2f}s, keep {t_keep:.2f}s"
        + (f" (+ Hartree [0,{nb_h}) cached)" if retain_hartree else ""))
    return SimpleNamespace(
        faces_charge=faces_C,
        faces_current=faces_T,
        parent_psi_charge=parent_psi_C,
        parent_psi_current=parent_psi_T,
    )


def _prepare_fresh_parent_faces(
        band_slices, basis_wfn_fingerprint_binding, centroid_indices, cfg,
        load_centroids_band_chunked, mesh_xy, meta, print0, representation, sym, tmp_dir,
        wfn):
    """Produce the authenticated fit contract and loaded raw-parent faces."""
    zeta_contract = _resolve_zeta_fit_contract(
    	wfn, sym, meta, centroid_indices, mesh_xy, cfg, band_slices,
    	tmp_dir, print_fn=print0)
    charge_zeta_identity_receipt = charge_zeta_identity(
    	zeta_contract.provenance, wfn=wfn,
    	wfn_fingerprint_binding=basis_wfn_fingerprint_binding)
    charge_zeta_reused = bool(zeta_contract.reuse_charge)
    _candidate_plan, _, _ = _prepare_parent_wavefunction_plan(
    	cfg, meta, wfn, band_slices, sym=sym,
    	centroid_indices=centroid_indices, mesh_xy=mesh_xy,
    	print_fn=print0)
    _parent_green_plan = _candidate_plan
    chunks = None
    if not charge_zeta_reused:
    	chunks = _plan_route_g_for_channel(
    		meta=meta, cfg=cfg, band_slices=band_slices, mesh_xy=mesh_xy,
    		n_q_selected=int(np.asarray(sym.q_irr_full_idx).shape[0]),
    		k_unfold_plan=_candidate_plan, print_fn=print0,
    		zeta_ngkmax=zeta_sphere_ngkmax(
    			wfn, sym, meta, zeta_contract.zeta_cutoff),
    		psi_ngkmax=int(wfn.ngkmax),
    		psi_cylinder=_route_g_cylinder(wfn, meta),
    		# the charge factor B runs on the face (isdf.core._resolve_solver_kind)
    		factor_on_face=True)
    _parent_zeta_plan = _candidate_plan if chunks is not None else None
    load_band_chunk = (chunks['band_chunk'] if chunks is not None
                       else zeta_contract.loader_band_chunk)
    _mb_plan = None if chunks is None else chunks.get('mubatch')
    from common.bispinor_init import LARGE_BLOCK_LIFT
    _use_dual_bispinor_pass = (
        bool(cfg.bispinor)
        and bool(getattr(cfg.paths, "centroids_file_current", None))
        and zeta_contract.meta_transverse is not None
        and zeta_contract.centroids_transverse is not None
        and (int(meta.nspinor) == 2
             or representation.charge_lift == LARGE_BLOCK_LIFT)
    )
    _hartree_nb = max(
        int(band_slices.b3),
        int(getattr(wfn, "physical_density_band_stop", 0) or 0),
    )
    _hartree_nb = min(_hartree_nb, int(wfn.nbands))
    preloaded_current = None
    with timing.section("gw_jax.load_centroid_wfns"):
    	if (not charge_zeta_reused and _parent_zeta_plan is not None
    			and _mb_plan is not None):
    		from isdf.core import (
    			precompile_cct_ahead, precompile_charge_factor_ahead,
    			_is_fft_negation)
    		_use_ibz_pre = (bool(zeta_contract.write_ibz_only_charge)
    		                and getattr(sym, 'q_irr_full_idx', None) is not None)
    		if _use_ibz_pre:
    			from .qgrid_symmetry import resolve_qgrid_symmetry_tables
    			_use_ibz_pre = bool(resolve_qgrid_symmetry_tables(
    				sym=sym, centroid_indices=centroid_indices,
    				lattice=meta.mu_basis.lattice, translations=wfn.translations,
    				context="ζ̃ IBZ precompile",
    				announce_fallback=False).use_ibz)
    		_nq_pre = (int(sym.q_irr_full_idx.shape[0]) if _use_ibz_pre
    		           else int(meta.nk_tot))
    		_complete_pairs_pre = (
    			tuple(zeta_contract.band_range_left)
    			!= tuple(zeta_contract.band_range_right))
    		_fft_close_pre = False
    		if _complete_pairs_pre:
    			from symmetry_maps import q_negation_index
    			_fft_close_pre = _is_fft_negation(
    				q_negation_index(meta.kgrid), meta.kgrid)
    		_n_rmu_solve_pre = int(getattr(meta, 'mu_solve_extent', meta.n_rmu))
    		_fuse_pad_pre = (
    			_n_rmu_solve_pre == int(meta.n_rmu_padded)
    			and int(meta.n_rmu_padded) > int(meta.n_rmu))
    		precompile_cct_ahead(
    			k_unfold_plan=_parent_zeta_plan, kgrid=meta.kgrid,
    			mesh_xy=mesh_xy,
    			nb=int(band_slices.full_range[1] - band_slices.full_range[0]),
    			n_q_rows=_nq_pre, layout="face",
    			has_partners=_complete_pairs_pre, fft_close=_fft_close_pre,
    			fuse_pad_diag=_fuse_pad_pre,
    			equal_windows=(not _complete_pairs_pre))
    		precompile_charge_factor_ahead(
    			mesh_xy=mesh_xy, nq=_nq_pre, n_pad=int(meta.n_rmu_padded),
    			n_log=_n_rmu_solve_pre, zeta_rcond=cfg.backend.zeta_rcond)
    	if _use_dual_bispinor_pass:
    		_need_charge_store = _mb_plan is not None
    		_need_current_store = not all(
    			bool(v) for v in zeta_contract.reuse_transverse)
    		_dual_bc = (int(_mb_plan.band_chunk) if _mb_plan is not None
    		            else int(load_band_chunk))
    		_dual = load_dual_centroid_parent_psi_G(
    			wfn=wfn, mesh_xy=mesh_xy,
    			meta_charge=meta, centroid_indices_charge=centroid_indices,
    			meta_current=zeta_contract.meta_transverse,
    			centroid_indices_current=zeta_contract.centroids_transverse,
    			band_range=band_slices.full_range,
    			band_chunk=_dual_bc,
    			store_band_range=zeta_contract.fit_band_range,
    			need_charge_store=_need_charge_store,
    			need_current_store=_need_current_store,
    			current_lift=representation.current_lift,
    			k_domain=sym.parent_k_domain,
    			hartree_nb=_hartree_nb,
    			print_fn=print0)
    		parent_y, parent_x = _dual.faces_charge
    		if chunks is not None and _dual.parent_psi_charge is not None:
    			chunks['parent_psi'] = _dual.parent_psi_charge
    		preloaded_current = {
    			"faces": _dual.faces_current,
    			"parent_psi": _dual.parent_psi_current,
    		}
    		wfn.release_read_staging()
    		del _dual
    	elif _mb_plan is not None:
    		# ONE ψ(G) pass (loader tables 2026-09-23): each band chunk is read
    		# once, moved to G slots by one all-to-all and sampled at the
    		# centroids by a DFT.  The G-slot store stays on device for the
    		# route-G fit (its planner priced it resident: M_f − Ψ ≥ c_μ·b_min;
    		# ψ streaming is not implemented and refuses by GATE there).
    		from common.psi_G_store import load_parent_psi_G
    		# Overlap Hartree slice-reshard compilation with WFN.h5 read + centroid DFT.
    		_fit_br = zeta_contract.fit_band_range or band_slices.full_range
    		if (not cfg.bispinor
    				and int(_fit_br[0]) == 0
    				and 0 < _hartree_nb <= int(_fit_br[1])):
    			from .hartree import can_retain_occupied_psi_G
    			from runtime.padding import mesh_divisor, padded_axis
    			from common.jax_compile_cache import compile_ahead
    			_nk_h0 = (int(wfn.nkpts) if sym.parent_k_domain == "ibz"
    					  else int(meta.nk_tot))
    			_ns_h0 = int(wfn.nspinor)
    			_ngk_in0 = int(wfn.ngkmax)
    			_p_h0 = int(mesh_divisor(mesh_xy))
    			if can_retain_occupied_psi_G(
    					nk=_nk_h0, nb=_hartree_nb, ns=_ns_h0,
    					ngkmax=_ngk_in0, mesh=mesh_xy):
    				_nb_keep0 = int(padded_axis(
    					int(_fit_br[1]) - int(_fit_br[0]), _p_h0,
    					name="Hartree precompile store bands").carrier)
    				_ngk_c0 = int(padded_axis(
    					_ngk_in0, _p_h0,
    					name="Hartree precompile G slots").carrier)
    				_nb_h_pad0 = int(padded_axis(
    					_hartree_nb, _p_h0, name="Hartree retained bands").carrier)
    				from jax.sharding import NamedSharding, PartitionSpec as P
    				compile_ahead(
    					_gslot_to_band_hartree_kernel(
    						mesh_xy, _hartree_nb, _nb_h_pad0, _ngk_in0),
    					jax.ShapeDtypeStruct(
    						(_nk_h0, _nb_keep0, _ns_h0, _ngk_c0), jnp.complex128,
    						sharding=NamedSharding(mesh_xy, P(None, None, None, ("x", "y")))))
    		_parent_psi = load_parent_psi_G(
    			wfn=wfn, mesh_xy=mesh_xy, meta=meta,
    			band_range=band_slices.full_range,
    			band_chunk=int(_mb_plan.band_chunk),
    			centroid_indices=centroid_indices, placement="device",
    			store_band_range=zeta_contract.fit_band_range,
    			bispinor=bool(int(meta.nspinor) == 4),
    			bispinor_lift=representation.charge_lift,
    			k_domain=sym.parent_k_domain, print_fn=print0)
    		parent_y, parent_x = _parent_psi.faces
    		chunks['parent_psi'] = _parent_psi._replace(faces=None)
    		# Optionally spill the bounded [0, b3) occupied slice for Hartree
    		# before the charge fit donates parent_psi.psi_G.
    		if (not cfg.bispinor
    				and int(_parent_psi.band_range[0]) == 0
    				and 0 < _hartree_nb <= int(_parent_psi.band_range[1])):
    			from .hartree import can_retain_occupied_psi_G, retain_occupied_psi_G
    			from runtime.padding import mesh_divisor, padded_axis
    			_nk_h = int(_parent_psi.psi_G.shape[0])
    			_ns_h = int(_parent_psi.psi_G.shape[2])
    			_ngk_in = int(wfn.ngkmax)
    			_p_h = int(mesh_divisor(mesh_xy))
    			if can_retain_occupied_psi_G(
    					nk=_nk_h, nb=_hartree_nb, ns=_ns_h,
    					ngkmax=_ngk_in, mesh=mesh_xy):
    				_nb_h_pad = int(padded_axis(
    					_hartree_nb, _p_h, name="Hartree retained bands").carrier)
    				_h_dev = _gslot_to_band_hartree_kernel(
    					mesh_xy, _hartree_nb, _nb_h_pad, _ngk_in)(
    					_parent_psi.psi_G)
    				retain_occupied_psi_G(
    					wfn=wfn, k_domain=sym.parent_k_domain,
    					nb_logical=_hartree_nb, bispinor=False,
    					bispinor_lift=None, mesh=mesh_xy, psi_G=_h_dev)
    				del _h_dev
    		# The read phase is over: free the union reader's host staging
    		# (ctx->pinned_buf, ~ψ(G)/P per rank; the context's own retirement
    		# covers only the synchronous read_buf) before the fit's host Z
    		# store fills (VI3 12x12 P16 OOM, p4v_vi3_p16_whole).  Collective.
    		wfn.release_read_staging()
    		del _parent_psi
    	elif tuple(meta.mu_basis.lattice) != tuple(int(v) for v in meta.fft_grid):
    		# Rows off the FFT box (a reused ζ): the box gather samples box
    		# cells only, so the faces come from the face kernel, which
    		# evaluates ψ at rows / lattice (faces only, no G-slot store).
    		from common.psi_G_store import load_parent_psi_G
    		parent_y, parent_x = load_parent_psi_G(
    			wfn=wfn, mesh_xy=mesh_xy, meta=meta,
    			band_range=band_slices.full_range,
    			band_chunk=int(load_band_chunk),
    			centroid_indices=centroid_indices, placement="none",
    			bispinor=bool(int(meta.nspinor) == 4),
    			bispinor_lift=representation.charge_lift,
    			k_domain=sym.parent_k_domain, print_fn=print0).faces
    		wfn.release_read_staging()
    	else:
    		parent_y, parent_x = load_centroids_band_chunked(
    			wfn, sym, meta, centroid_indices,
    			bool(int(meta.nspinor) == 4), mesh_xy,
    			band_range=band_slices.full_range,
    			band_chunk_size=load_band_chunk,
    			k_chunk_size=(chunks['centroid_k_chunk'] if chunks is not None
    			              else zeta_contract.loader_k_chunk),
    			bispinor_lift=representation.charge_lift,
    			k_domain=sym.parent_k_domain)
    from .wavefunction_bundle import parent_faces
    _parent_green_faces = parent_faces(parent_y, parent_x, mesh_xy=mesh_xy,
        layout="face")
    del parent_y, parent_x
    log.debug("  ψ storage: parents only -- "
           f"{_candidate_plan.n_parent} raw WFN parents, "
           f"{_candidate_plan.n_full} full k rows through typed transport.")
    return (zeta_contract, charge_zeta_identity_receipt, _candidate_plan, _parent_green_plan, chunks, _parent_zeta_plan, _parent_green_faces, preloaded_current)

def _prepare_fitted_zeta(
        WavefunctionBasisReceipt, _basis_band_interval, _parent_green_faces,
        _parent_zeta_plan, band_slices, basis_wfn_fingerprint_binding, centroid_indices,
        cfg, chunks, mesh_xy, meta, print0, representation, sym, tmp_dir, wfn, zeta_contract,
        preloaded_current=None):
    """Produce fitted zeta artifacts and the current basis receipt."""
    zeta_path, mem_est, transverse_wfn_data = fit_zeta(
    	wfn, sym, meta, centroid_indices, mesh_xy,
    	cfg, band_slices, tmp_dir,
    	chunks, print_fn=print0,
    	zeta_contract=zeta_contract,
    	k_unfold_plan=_parent_zeta_plan,
    	psi_nmu_parent=(
    		_parent_green_faces[0] if _parent_zeta_plan is not None
    		else None),
    	psi_mun_parent=(
    		_parent_green_faces[1] if _parent_zeta_plan is not None
    		else None),
    	preloaded_current=preloaded_current)
    transverse_basis_receipt = None
    if transverse_wfn_data is not None:
    	_meta_receipt_T = transverse_wfn_data['meta']
    	transverse_basis_receipt = (
    		WavefunctionBasisReceipt.from_bound_source(
    			wfn=wfn,
    			wfn_fingerprint_binding=(
    				basis_wfn_fingerprint_binding),
    			role='transverse', bispinor=True,
    			bispinor_lift=representation.current_lift,
    			band_interval=_basis_band_interval,
    			fft_grid=_meta_receipt_T.fft_grid,
    			centroid_fft_idx=(
    				transverse_wfn_data['centroid_indices']),
    			centroid_lattice=_meta_receipt_T.mu_basis.lattice,
    			n_rmu_logical=int(_meta_receipt_T.n_rmu),
    			n_rmu_padded=int(_meta_receipt_T.n_rmu_padded)))
    return (zeta_path, mem_est, transverse_wfn_data, transverse_basis_receipt)

def _prepare_fresh_carriers(
        _parent_green_faces,
        _candidate_plan, _parent_green_plan, band_slices, cfg, charge_basis_receipt, mesh_xy,
        meta, print0, sym, transverse_basis_receipt, transverse_wfn_data, wfn):
    """Produce charge and current wavefunction carriers from their fitted parents."""
    wfns_transverse = None
    from .wavefunction_bundle import wavefunctions_face_from_restart
    from common.wfn_transforms import (
    	get_enk_bandrange as _get_enk_bandrange_early)
    _enk_full_face, _ = _get_enk_bandrange_early(
    	wfn, sym, band_slices.full_range,
    	(band_slices.b1, band_slices.b3), nspinor=meta.nspinor)
    with timing.section("gw_jax.wavefunction_setup"):
    	wfns = wavefunctions_face_from_restart(
    		None, None, layout="face", enk_full=_enk_full_face,
    		slices=band_slices, mesh_xy=mesh_xy,
    		basis_receipt=charge_basis_receipt)
    from .wavefunction_bundle import (
    	build_packed_parent_green_carrier)
    _parent_carrier = build_packed_parent_green_carrier(
    	wfns, *_parent_green_faces,
    	plan=_candidate_plan, mesh_xy=mesh_xy)
    sigma_parent_carrier = _parent_carrier
    log.debug(
    	"  Parent-k Sigma route ready: G contracted on "
    	f"{_candidate_plan.n_parent} raw WFN parents and Σ_k "
    	"projected on their bands, broadcast to "
    	f"{_candidate_plan.n_full} full k rows by the typed "
    	"band-index unfold.")
    green_parent_carrier = _parent_carrier
    log.debug(
    	"  Parent-k Green contraction ready: "
    	f"{_parent_green_plan.n_parent} raw WFN parents -> "
    	f"{_parent_green_plan.n_full} full k rows.  Full-k FFTs "
    	"and observables remain unchanged.")
    log.debug(f"  Wavefunctions built: {band_slices.nb_full} bands on raw parents.")
    if transverse_wfn_data is not None:
    	parent_T = transverse_wfn_data['green_parent']
    	with timing.section("gw_jax.wavefunction_setup"):
    		wfns_transverse = wavefunctions_face_from_restart(
    			None, None, layout="face",
    			enk_full=_enk_full_face,
    			slices=band_slices, mesh_xy=mesh_xy,
    			basis_receipt=transverse_basis_receipt)
    	wfns_transverse = replace(
    		wfns_transverse, green_parent=parent_T)
    	if transverse_basis_receipt is not None:
    		transverse_basis_receipt.assert_matches_carrier(
    			wfns_transverse, where="fresh current parent faces")
    	log.debug(f"  [bispinor] σ^B-side Wfns built on "
    	       f"n_rmu_T={transverse_wfn_data['meta'].n_rmu} "
    	       f"transverse centroids (face layout)")
    basis_T = (None if transverse_wfn_data is None
               else transverse_wfn_data["meta"].mu_basis)
    return (wfns, wfns_transverse, sigma_parent_carrier, green_parent_carrier, basis_T)

def _prepare_fresh_coulomb(
        basis_T, bgw_v_grid_fn, centroid_indices, cfg, mem_est, mesh_xy, meta, print0, sym,
        wfn, zeta_path, *, write_v_file=True):
    """Produce Coulomb tensors and their canonical Gamma vectors."""
    V_qmunu, G0, head_channel, photon_g0_vectors = compute_V_q(
    	zeta_path, wfn, meta, mesh_xy, cfg,
    	mem_est=mem_est, print_fn=print0,
    	bgw_v_grid_fn=bgw_v_grid_fn,
    	sym=sym, centroid_indices=centroid_indices, write_v_file=write_v_file)
    if photon_g0_vectors is not None:
    	photon_g0_vectors = tuple(
    		(meta.mu_basis if channel == 0 else basis_T).pack_axis(vector, -1)
    		for channel, vector in enumerate(photon_g0_vectors))
    if debug_print_enabled():
        jax.block_until_ready(getattr(V_qmunu, 'values', V_qmunu))
    return (V_qmunu, G0, head_channel, photon_g0_vectors)


def _full_coulomb_for_restart(operator, mesh):
    """The existing full-storage fallback, admitted before materialization."""
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    program, operands = operator.unfold(mesh, prepare=True)
    compiled = program.lower(*operands).compile()
    need = -agreed_chunk(-compiled_new_bytes(compiled))
    memory.admit("full canonical Coulomb restart", [("full", memory.priced(
        0, "compiled full canonical Coulomb restart", spread=need*int(mesh.size),
        ranks=int(mesh.size)))], agreed_chunk(int(memory.room())))
    return compiled(*operands)


def _write_fresh_restart(
        G0, V_qmunu, _candidate_plan, _to_file_order, band_slices,
        basis_wfn_fingerprint_binding, centroid_indices, cfg, charge_zeta_identity_receipt,
        get_enk_bandrange, mesh_xy, meta, print0, resolve_restart_q_storage_for_run,
        restart_tensor_writes_enabled, sigma_parent_carrier, sym, take_pre_unfold,
        tensors_filename, transverse_wfn_data, wfn, wfns_transverse,
        write_restart_state_to_h5=None, *, async_close: bool = False):
    """Write the authenticated schema-v3 Coulomb + parent-face restart bundle in ONE SlabIO open.

    Schema v3 writes ONLY ``psi_parent_y`` (and ``psi_parent_y_transverse``),
    dropping duplicate on-disk ``*_mun`` transposes (-50% ψ I/O & size), and
    merges all 3+ historical opens (V_qmunu, psi_parent_y, centroid/charge
    stamps) into ONE async ``SlabIO(mode='w')`` session.  When
    ``async_close=True``, returns the open session so the caller can overlap
    background Lustre writes with post-V_q setup before calling ``.close()``.
    """
    del write_restart_state_to_h5  # superseded by single-open schema v3 writer
    enk_full, _ = get_enk_bandrange(
        wfn, sym, band_slices.full_range,
        (band_slices.b1, band_slices.b3), nspinor=meta.nspinor)
    _write_restart = restart_tensor_writes_enabled(
        cfg, tensors_filename)
    _qirr = resolve_restart_q_storage_for_run(
        cfg, sym=sym, centroid_indices=centroid_indices,
        lattice=meta.mu_basis.lattice, print_fn=print0)
    if not _write_restart:
        return None

    from file_io import coulomb_policy_from_config
    from file_io.qp_wfn import qp_state_source_provenance_from_binding
    from file_io.restart_bundle import (
        open_restart_bundle_v3_session, read_bispinor_v_receipt)

    _qirr = _qirr.with_capture(take_pre_unfold("V_qmunu"))
    # The wedge writer persists this authenticated canonical block.  Do not
    # unpack the unused full-zone operator before it substitutes the capture.
    V_for_write = (_qirr.capture.X_ibz
            if _qirr.store_wedge and _qirr.capture is not None
            else (_full_coulomb_for_restart(V_qmunu, mesh_xy)
                  if hasattr(V_qmunu, 'values') else V_qmunu))
    parent_T = None if wfns_transverse is None else wfns_transverse.green_parent
    basis_T = (None if transverse_wfn_data is None
               else transverse_wfn_data['meta'].mu_basis)
    file_attrs = {
        "centroids_charge_md5": _centroid_table_md5(
            centroid_indices, meta.mu_basis.lattice, meta.fft_grid),
        "charge_representation": resolve_four_current_representation(
            cfg.bispinor, cfg.bispinor_gw).charge_representation,
    }
    if transverse_wfn_data is not None:
        file_attrs["centroids_transverse_md5"] = _centroid_table_md5(
            transverse_wfn_data["centroid_indices"],
            transverse_wfn_data["meta"].mu_basis.lattice,
            meta.fft_grid)
    session = open_restart_bundle_v3_session(
        tensors_filename,
        n_rmu_logical=int(meta.n_rmu),
        coulomb_policy=coulomb_policy_from_config(cfg, meta),
        V_qmunu=V_for_write,
        G0_mu_nu=G0,
        enk_full=enk_full,
        psi_parent_y=_to_file_order(sigma_parent_carrier.psi_nmu, (3,)),
        parent_k_rows=_candidate_plan.parent_full_rows,
        psi_layout=sigma_parent_carrier.layout,
        psi_parent_y_transverse=(
            _to_file_order(parent_T.psi_nmu, (3,), basis_T)
            if parent_T is not None else None),
        n_rmu_transverse_logical=(
            int(transverse_wfn_data['meta'].n_rmu)
            if transverse_wfn_data is not None else None),
        init_W0=True,
        mesh=mesh_xy,
        kgrid=tuple(int(v) for v in meta.kgrid),
        qp_state_source_record=qp_state_source_provenance_from_binding(
            wfn, wfn_fingerprint_binding=basis_wfn_fingerprint_binding),
        charge_zeta_identity=charge_zeta_identity_receipt,
        bispinor_v_receipt=(
            None if wfns_transverse is None else
            read_bispinor_v_receipt(os.path.join(
                os.path.dirname(tensors_filename), "v_q_bispinor.h5"))),
        band_slices=band_slices,
        zeta_fit_windows=zeta_fit_band_ranges(
            band_slices,
            resolve_zeta_fit_edge(band_slices, getattr(cfg, "zeta_nband", None)),
            log=lambda _message: None),
        qirr=_qirr,
        file_attrs=file_attrs,
    )
    if async_close:
        return session
    session.close()
    return None

def _prepare_fresh_isdf(
        WavefunctionBasisReceipt, _basis_band_interval, _to_file_order, band_slices,
        bgw_v_grid_fn, centroid_indices, cfg, load_centroids_band_chunked, mesh_xy, meta,
        print0, representation, resolve_restart_q_storage_for_run,
        restart_tensor_writes_enabled, sym, take_pre_unfold, tensors_filename, tmp_dir, wfn,
        write_restart_state_to_h5, *, restart_session_out=None):
    """Produce the fitted Coulomb and wavefunction state with restart provenance."""
    from common.parallel_transport import bind_wfn_fingerprint
    basis_wfn_fingerprint_binding = bind_wfn_fingerprint(wfn)
    charge_basis_receipt = WavefunctionBasisReceipt.from_bound_source(
    	wfn=wfn,
    	wfn_fingerprint_binding=basis_wfn_fingerprint_binding,
    	role='charge', bispinor=bool(int(meta.nspinor) == 4),
    	bispinor_lift=representation.charge_lift,
    	band_interval=_basis_band_interval,
    	fft_grid=meta.fft_grid, centroid_fft_idx=centroid_indices,
    	centroid_lattice=meta.mu_basis.lattice,
    	n_rmu_logical=int(meta.n_rmu),
    	n_rmu_padded=int(meta.n_rmu_padded))
    from common.wfn_transforms import get_enk_bandrange
    (zeta_contract, charge_zeta_identity_receipt, _candidate_plan, _parent_green_plan, chunks, _parent_zeta_plan, _parent_green_faces, preloaded_current) = _prepare_fresh_parent_faces(
        band_slices, basis_wfn_fingerprint_binding, centroid_indices, cfg,
        load_centroids_band_chunked, mesh_xy, meta, print0, representation, sym, tmp_dir, wfn)
    (zeta_path, mem_est, transverse_wfn_data, transverse_basis_receipt) = _prepare_fitted_zeta(
        WavefunctionBasisReceipt, _basis_band_interval, _parent_green_faces, _parent_zeta_plan,
        band_slices, basis_wfn_fingerprint_binding, centroid_indices, cfg, chunks, mesh_xy,
        meta, print0, representation, sym, tmp_dir, wfn, zeta_contract,
        preloaded_current=preloaded_current)
    (wfns, wfns_transverse, sigma_parent_carrier, green_parent_carrier, basis_T) = _prepare_fresh_carriers(
        _parent_green_faces,
        _candidate_plan, _parent_green_plan, band_slices, cfg, charge_basis_receipt, mesh_xy, meta,
        print0, sym, transverse_basis_receipt, transverse_wfn_data, wfn)
    del _parent_green_faces
    (V_qmunu, G0, head_channel, photon_g0_vectors) = _prepare_fresh_coulomb(
        basis_T, bgw_v_grid_fn, centroid_indices, cfg, mem_est, mesh_xy, meta, print0, sym, wfn,
        zeta_path, write_v_file=restart_tensor_writes_enabled(cfg, tensors_filename))
    restart_session = _write_fresh_restart(
        G0, V_qmunu, _candidate_plan, _to_file_order, band_slices,
        basis_wfn_fingerprint_binding, centroid_indices, cfg, charge_zeta_identity_receipt,
        get_enk_bandrange, mesh_xy, meta, print0, resolve_restart_q_storage_for_run,
        restart_tensor_writes_enabled, sigma_parent_carrier, sym, take_pre_unfold,
        tensors_filename, transverse_wfn_data, wfn, wfns_transverse, write_restart_state_to_h5,
        async_close=(restart_session_out is not None))
    if restart_session_out is not None and restart_session is not None:
        restart_session_out.append(restart_session)
    if ((hasattr(zeta_path, 'contract_v') or cfg.bispinor)
            and jax.process_index() == 0):
        # Route G's stage split through V_q (read, faces, C, fit, V_q),
        # a receipt kept by the production report.  A bispinor run hands
        # V_q the ζ files (its Z stores are closed after the fits).
        timing.stage_wait(V_qmunu)
        _rows = []
        timing.report(print_fn=_rows.append, title="", max_depth=3)
        log.debug("  μ-batch timing through V_q (rank 0, s):\n" + "\n".join(_rows))
    timing.stage_wait(V_qmunu)
    log.debug("  Chunked ISDF path complete")
    return (V_qmunu, wfns, wfns_transverse, sigma_parent_carrier, green_parent_carrier, basis_T, head_channel, photon_g0_vectors, basis_wfn_fingerprint_binding, charge_basis_receipt, transverse_basis_receipt, charge_zeta_identity_receipt)

def _read_authenticated_restart(
        _to_run_order, band_slices, cfg, load_restart_state_from_h5, mesh_xy, meta, print0,
        tensors_filename):
    """Produce the validated stored tensors and their charge zeta identity."""
    rs = load_restart_state_from_h5(
    	tensors_filename, mesh_xy, band_slices=band_slices,
        n_rmu_logical=int(meta.n_rmu), retain_v_wedge=True)
    charge_zeta_identity_receipt = rs.charge_zeta_identity
    V_qmunu = rs.V_qmunu
    log.info("  Loaded restart tensors from H5.")
    from file_io import describe_coulomb_policy_match
    if hasattr(rs, "coulomb_policy"):
        log.debug(describe_coulomb_policy_match(
            tensors_filename, cfg, meta, stamped=rs.coulomb_policy))
    else:
        log.debug(describe_coulomb_policy_match(tensors_filename, cfg, meta))
    from common import sanity
    from symmetry_maps import QirrOperator
    if isinstance(V_qmunu, QirrOperator):
        stats, _, gamma = _canonical_coulomb_stats(V_qmunu, tuple(meta.kgrid),
                                                 reciprocity=False)
        sanity.report_finite_stats("restart V_q", stats, print_fn=print0)
    else:
        gamma = V_qmunu[0]
        sanity.check_finite("restart V_q", V_qmunu, print_fn=print0)
    sanity.check_positive(
    	"restart V_q[q=0] trace",
        float(jnp.trace(gamma).real), print_fn=print0)
    sanity.check_finite("restart ψ (psi_parent_y)",
                        rs.psi_nmu_parent, print_fn=print0)
    sanity.check_finite("restart ψ (psi_parent_y_mun)",
                        rs.psi_mun_parent, print_fn=print0)
    sanity.check_finite("restart E_nk", rs.enk_full, print_fn=print0)
    return (rs, charge_zeta_identity_receipt, V_qmunu)

def _restart_charge_basis(
        WavefunctionBasisReceipt, _basis_band_interval, _restart_wfn_provenance_complete,
        basis_wfn_fingerprint_binding, centroid_indices, charge_basis_receipt, meta, print0,
        tensors_filename, wfn, *, rs=None):
    """Produce the restart centroid stamps and authenticated charge basis receipt."""
    _stamped = {}
    if rs is not None and hasattr(rs, "centroid_hashes"):
        _hashes = rs.centroid_hashes
        _stamped = {
            "centroids_charge_md5": _hashes["charge"],
            "centroids_transverse_md5": _hashes["current"],
            "charge_representation": rs.charge_representation,
        }
    else:
        try:
            from file_io.restart_bundle import read_metadata
            _bundle = read_metadata(tensors_filename)
            _hashes = _bundle["centroid_hashes"]
            _stamped = {"centroids_charge_md5": _hashes["charge"],
                        "centroids_transverse_md5": _hashes["current"],
                        "charge_representation": _bundle["charge_representation"]}
        except Exception as exc:
            log.info(f"  [restart guard] could not read centroid hash "
                   f"attrs from {tensors_filename} "
                   f"({type(exc).__name__}: {exc}).")
    _charge = resolve_four_current_representation(int(meta.nspinor) == 4, None)
    if (int(meta.nspinor) == 4 and _stamped.get('charge_representation')
            != _charge.charge_representation):
    	raise ValueError(
    		f"GATE restart_bispinor_charge_carrier: {tensors_filename} "
    		f"charge_representation={_stamped.get('charge_representation')!r}; "
    		f"want {_charge.charge_representation!r} "
    		f"(the bispinor carrier changed on 2026-11-11, "
    		f"docs/theory/bispinor-gw.md#carrier); fix: restart = false.")
    _have_c = _stamped.get('centroids_charge_md5')
    if _have_c is None:
    	log.info(
    		f"  *** LORRAX SANITY: {tensors_filename} carries no "
    		f"'centroids_charge_md5' attr — it predates the "
    		f"centroid-content stamp (2026-07-28), so the charge "
    		f"centroid TABLE cannot be verified against this "
    		f"run's centroids_file; only counts and band windows "
    		f"are checked.  If the centroid file may have been "
    		f"regenerated since these tensors were written, rerun "
    		f"with restart = false.  This legacy bundle carries NO "
    		f"WavefunctionBasisReceipt, so authenticated endpoint "
    		f"consumers will refuse. ***")
    elif _have_c != _centroid_table_md5(
    		centroid_indices, meta.mu_basis.lattice, meta.fft_grid):
    	raise ValueError(
    		f"restart: {tensors_filename} was written for a "
    		f"DIFFERENT charge centroid table (md5 {_have_c} on "
    		f"disk vs {_centroid_table_md5(centroid_indices, meta.mu_basis.lattice, meta.fft_grid)} "
    		f"from this run's centroids_file).  Same count, "
    		f"different points ⇒ ψ/V_q sampled at the wrong r_μ "
    		f"(silently wrong physics).  Set restart = false, or "
    		f"restore the original centroid file.")
    elif not _restart_wfn_provenance_complete:
    	log.info(
    		f"  *** LORRAX SANITY: {tensors_filename} carries a "
    		f"matching charge centroid stamp but no canonical "
    		f"qp_state_source_provenance record.  Legacy restart "
    		f"consumers remain available, but this bundle carries NO "
    		f"WavefunctionBasisReceipt because its stored psi/E source "
    		f"cannot be authenticated. ***")
    else:
    	charge_basis_receipt = (
    		WavefunctionBasisReceipt.from_bound_source(
    		wfn=wfn,
    		wfn_fingerprint_binding=(
    			basis_wfn_fingerprint_binding),
    		role='charge',
    		bispinor=bool(int(meta.nspinor) == 4),
    		bispinor_lift=_charge.charge_lift,
    		band_interval=_basis_band_interval,
    		fft_grid=meta.fft_grid,
    		centroid_fft_idx=centroid_indices,
    		centroid_lattice=meta.mu_basis.lattice,
    		n_rmu_logical=int(meta.n_rmu),
    		n_rmu_padded=int(meta.n_rmu_padded)))
    return (_stamped, charge_basis_receipt)

def _restart_charge_carrier(
        _to_run_order, band_slices, centroid_indices, cfg, charge_basis_receipt,
        head_channel, mesh_xy, meta, print0, rs, sym, tensors_filename, tmp_dir, wfn):
    """Produce the raw-parent charge carrier and optional finite-q head."""
    from .wavefunction_bundle import wavefunctions_face_from_restart
    wfns = wavefunctions_face_from_restart(
    	None,
        None, layout=rs.layout, enk_full=rs.enk_full,
    	slices=band_slices, mesh_xy=mesh_xy,
    	basis_receipt=charge_basis_receipt)
    from .wavefunction_bundle import build_packed_parent_green_carrier
    _restart_plan, _, _ = _prepare_parent_wavefunction_plan(
    	cfg, meta, wfn, band_slices, sym=sym,
    	centroid_indices=centroid_indices, mesh_xy=mesh_xy,
    	print_fn=print0)
    if (_restart_plan.parent_full_rows is None
    		or not np.array_equal(
    			np.asarray(_restart_plan.parent_full_rows),
    			np.asarray(rs.parent_k_rows))):
    	raise ValueError(
    		f"restart: {tensors_filename} names parent rows "
    		f"{np.asarray(rs.parent_k_rows).tolist()} but this "
    		"WFN's plan names "
    		f"{None if _restart_plan.parent_full_rows is None else np.asarray(_restart_plan.parent_full_rows).tolist()}; "
    		"the file was written from a different WFN or "
    		"symmetry set.")
    sigma_parent_carrier = build_packed_parent_green_carrier(
    	wfns, _to_run_order(rs.psi_nmu_parent, (3,)),
    	_to_run_order(rs.psi_mun_parent, (2,)),
    	plan=_restart_plan, mesh_xy=mesh_xy)
    green_parent_carrier = sigma_parent_carrier
    log.debug(
    	"  ψ storage: parents only (restart) -- "
    	f"{_restart_plan.n_parent} raw WFN parents read from "
    	f"{os.path.basename(tensors_filename)} stand in for "
    	f"{_restart_plan.n_full} full k rows in screening and "
    	"Σ through the typed local unfold; no full-k face "
    	"was formed.")
    if bool(getattr(cfg.head, 'uses_bgw_metal_q0shift', False)):
    	zeta_path = os.path.join(tmp_dir, "zeta_q.h5")
    	bvec = CoulombGeometry.from_wfn(wfn).bvec
    	vcoul_cutoff_ry = (
    		float(wfn.ecutwfc)
    		if cfg.head.bare_coulomb_cutoff is None
    		else float(cfg.head.bare_coulomb_cutoff))
    	cent_idx_np = np.asarray(
    		jax.device_get(centroid_indices), dtype=np.int32)
    	with ZetaLoader(zeta_path, mesh=mesh_xy, centroid_lattice=off_box_lattice(
    			meta.mu_basis.lattice, meta.fft_grid)) as zeta_io:
    		head_channel = _build_head_channel(
    			zeta_io, cfg=cfg, meta=meta, wfn=wfn,
    			bvec=bvec, mesh_xy=mesh_xy, sym=sym,
    			centroid_indices=cent_idx_np,
    			vcoul_cutoff_ry=vcoul_cutoff_ry,
    			print_fn=print0)
    	log.debug(
    		"  [bgw q0 provenance] restart reused V_q and ζ fit; "
    		"loaded only the finite-q0 head channel from tmp/zeta_q.h5.")
    return (wfns, sigma_parent_carrier, green_parent_carrier, head_channel)

def _restart_current_carrier(
        WavefunctionBasisReceipt, _basis_band_interval, _restart_wfn_provenance_complete,
        _stamped, _to_run_order, band_slices, basis_T, basis_wfn_fingerprint_binding, cfg,
        mesh_xy, meta, print0, rs, sym, tensors_filename, transverse_basis_receipt, wfn):
    """Produce the restored current carrier and its authenticated centroid basis."""
    from .wavefunction_bundle import build_packed_parent_green_carrier
    wfns_transverse = None
    if cfg.bispinor:
    	from common import sanity
    	sanity.check_finite("restart ψ (psi_parent_y_transverse)",
    	                    rs.psi_nmu_parent_transverse, print_fn=print0)
    	sanity.check_finite("restart ψ (psi_parent_y_transverse_mun)",
    	                    rs.psi_mun_parent_transverse, print_fn=print0)
    	if not getattr(cfg.paths, 'centroids_file_current', None):
    		raise ValueError(
    			"bispinor restart requires centroids_file_current "
    			"in the input file (same requirement as the "
    			"non-restart bispinor path).")
    	from file_io.centroids import load_centroids as _load_cent
    	_, _cent_T_idx_now, _n_rmu_curr_now = _load_cent(
    		cfg.paths.centroids_file_current, meta.fft_grid)
    	if int(_n_rmu_curr_now) != int(rs.n_rmu_transverse_disk):
    		raise ValueError(
    			f"bispinor restart: {tensors_filename} stores the "
    			f"transverse ψ for n_rmu_T="
    			f"{int(rs.n_rmu_transverse_disk)} centroids, but "
    			f"centroids_file_current "
    			f"({cfg.paths.centroids_file_current}) now has "
    			f"{int(_n_rmu_curr_now)}.  The σ^B quadrature "
    			f"basis differs; set restart = false (or restore "
    			f"the original transverse centroid file).")
    	_have_t = _stamped.get('centroids_transverse_md5')
    	transverse_basis_receipt = None
    	from common.centroid_basis import PackedCentroidBasis
    	basis_T = PackedCentroidBasis.build(
    		_cent_T_idx_now, sym, meta.fft_grid, mesh_xy)
    	_n_rmu_T_padded = basis_T.n_packed
    	meta_restart_transverse = replace(
    		meta, n_rmu=int(_n_rmu_curr_now), mu_basis=basis_T,
    		n_rmu_padded=_n_rmu_T_padded, nspinor=4, npol=4)
    	meta_restart_transverse.sys_dim = meta.sys_dim
    	meta_restart_transverse.bispinor = True
    	if _have_t is None:
    		log.info(
    			f"  *** LORRAX SANITY: {tensors_filename} carries "
    			f"no 'centroids_transverse_md5' attr — it "
    			f"predates the centroid-content stamp "
    			f"(2026-07-28), so the transverse centroid TABLE "
    			f"cannot be verified; only its count "
    			f"({int(rs.n_rmu_transverse_disk)}) was checked.  "
    			f"A regenerated centroids_file_current with the "
    			f"same count would be consumed SILENTLY (Σ^B at "
    			f"the wrong r_μ).  If in doubt, rerun with "
    			f"restart = false.  This legacy transverse bundle "
    			f"carries NO WavefunctionBasisReceipt. ***")
    	elif _have_t != _centroid_table_md5(
    			_cent_T_idx_now, basis_T.lattice, meta.fft_grid):
    		raise ValueError(
    			f"bispinor restart: {tensors_filename} was "
    			f"written for a DIFFERENT transverse centroid "
    			f"table (md5 {_have_t} on disk vs "
    			f"{_centroid_table_md5(_cent_T_idx_now, basis_T.lattice, meta.fft_grid)} from "
    			f"centroids_file_current).  Same count "
    			f"({int(_n_rmu_curr_now)}), different points ⇒ "
    			f"Σ^B evaluated with ψ sampled at the wrong r_μ "
    			f"(silently wrong physics).  Set restart = false, "
    			f"or restore the original transverse centroid "
    			f"file.")
    	elif not _restart_wfn_provenance_complete:
    		log.info(
    			f"  *** LORRAX SANITY: {tensors_filename} carries a "
    			f"matching transverse centroid stamp but no canonical "
    			f"qp_state_source_provenance record.  The transverse "
    			f"bundle carries NO WavefunctionBasisReceipt. ***")
    	else:
    		transverse_basis_receipt = (
    			WavefunctionBasisReceipt.from_bound_source(
    				wfn=wfn,
    				wfn_fingerprint_binding=(
    					basis_wfn_fingerprint_binding),
    				role='transverse', bispinor=True,
    				bispinor_lift=resolve_four_current_representation(
    					True, cfg.bispinor_gw).current_lift,
    				band_interval=_basis_band_interval,
    				fft_grid=meta.fft_grid,
    				centroid_fft_idx=_cent_T_idx_now,
    				centroid_lattice=basis_T.lattice,
    				n_rmu_logical=int(_n_rmu_curr_now),
    				n_rmu_padded=_n_rmu_T_padded))
    	from .wavefunction_bundle import (
    		wavefunctions_face_from_restart)
    	wfns_transverse = wavefunctions_face_from_restart(
    		None,
            None, layout=rs.layout,
    		enk_full=rs.enk_full, slices=band_slices,
    		mesh_xy=mesh_xy, basis_receipt=transverse_basis_receipt)
    	plan_T, _, _ = _prepare_parent_wavefunction_plan(
    		cfg, meta_restart_transverse, wfn, band_slices, sym=sym,
    		centroid_indices=_cent_T_idx_now, mesh_xy=mesh_xy,
    		print_fn=print0)
    	carrier_T = build_packed_parent_green_carrier(
    		wfns_transverse,
    		_to_run_order(rs.psi_nmu_parent_transverse, (3,), basis_T),
    		_to_run_order(rs.psi_mun_parent_transverse, (2,), basis_T),
    		plan=plan_T, mesh_xy=mesh_xy)
    	wfns_transverse = replace(wfns_transverse, green_parent=carrier_T)
    	if transverse_basis_receipt is not None:
    		transverse_basis_receipt.assert_matches_carrier(
    			wfns_transverse, where="restart current parent faces")
    	log.debug(f"  [bispinor] σ^B-side Wfns rebuilt from restart "
    	       f"(raw parents, "
    	       f"n_rmu_T={int(rs.n_rmu_transverse_disk)} "
    	       f"transverse centroids)")
    return (wfns_transverse, transverse_basis_receipt, basis_T)

def _restart_gamma_vectors(
        _to_run_order, basis_T, cfg, mesh_xy, meta, photon_g0_vectors, tmp_dir):
    """Produce canonical Gamma vectors from the stored one-leg factors."""
    if (uses_coupled_photon_head(cfg)
            or uses_direct_bispinor_tangential_head(cfg)):
        from file_io.restart_bundle import read_photon_gamma
        bases = (meta.mu_basis, basis_T, basis_T, basis_T)
        photon_g0_vectors = tuple(
            _to_run_order(vector, (1,), basis)
            for vector, basis in zip(read_photon_gamma(tmp_dir, mesh_xy, bases), bases))
    return (photon_g0_vectors)

def _prepare_restart_isdf(
        WavefunctionBasisReceipt, _basis_band_interval, _to_run_order, band_slices, basis_T,
        centroid_indices, cfg, charge_basis_receipt, mesh_xy, meta, photon_g0_vectors,
        print0, sym, tensors_filename, tmp_dir, transverse_basis_receipt, wfn):
    """Produce authenticated restarted Coulomb and wavefunction state."""
    head_channel = None
    if str(getattr(cfg.head, 'mc_average_placement', 'off')) != 'off':
    	raise RuntimeError(
    		"mc_average_placement = "
    		f"{cfg.head.mc_average_placement!r} with restart = true: the "
    		"restart path reuses V_qmunu verbatim and never re-runs "
    		"compute_V_q, so the head-channel ζ columns the rescale needs "
    		"are not available.  Rerun with restart = false (the placement "
    		"changes W, so an inherited W0 would be the wrong object "
    		"anyway).")
    from file_io import load_restart_state_from_h5
    from file_io.qp_wfn import (
    	authenticate_restart_qp_state_source_for_wfn)
    _restart_source_record, basis_wfn_fingerprint_binding = (
    	authenticate_restart_qp_state_source_for_wfn(
    	wfn=wfn,
    	state_artifact_path=tensors_filename,
    	where="gw_jax restart"))
    _restart_wfn_provenance_complete = (
    	_restart_source_record is not None)
    with timing.section(
    		"gw_jax.restart_load", announce=True,
    		label="restart load (metadata, SlabIO tensors, wedge, reshard)"):
        (rs, charge_zeta_identity_receipt, V_qmunu) = _read_authenticated_restart(
            _to_run_order, band_slices, cfg, load_restart_state_from_h5, mesh_xy, meta, print0,
            tensors_filename)
        (_stamped, charge_basis_receipt) = _restart_charge_basis(
            WavefunctionBasisReceipt, _basis_band_interval, _restart_wfn_provenance_complete,
            basis_wfn_fingerprint_binding, centroid_indices, charge_basis_receipt, meta, print0,
            tensors_filename, wfn, rs=rs)
        (wfns, sigma_parent_carrier, green_parent_carrier, head_channel) = _restart_charge_carrier(
            _to_run_order, band_slices, centroid_indices, cfg, charge_basis_receipt, head_channel,
            mesh_xy, meta, print0, rs, sym, tensors_filename, tmp_dir, wfn)
        (wfns_transverse, transverse_basis_receipt, basis_T) = _restart_current_carrier(
            WavefunctionBasisReceipt, _basis_band_interval, _restart_wfn_provenance_complete,
            _stamped, _to_run_order, band_slices, basis_T, basis_wfn_fingerprint_binding, cfg,
            mesh_xy, meta, print0, rs, sym, tensors_filename, transverse_basis_receipt, wfn)
    _v_path = os.path.join(tmp_dir, "v_q_bispinor.h5")
    from .v_q_bispinor import forget_resident_bispinor_v
    forget_resident_bispinor_v(_v_path)       # a restart reads the file it pairs with
    if cfg.bispinor and os.path.exists(_v_path):
        from file_io.restart_bundle import require_bispinor_v_pairing
        require_bispinor_v_pairing(tensors_filename, _v_path,
                                   _bispinor_v_policy(cfg, meta))
    (photon_g0_vectors) = _restart_gamma_vectors(
        _to_run_order, basis_T, cfg, mesh_xy, meta, photon_g0_vectors, tmp_dir)
    return (V_qmunu, wfns, wfns_transverse, sigma_parent_carrier, green_parent_carrier, basis_T, head_channel, photon_g0_vectors, basis_wfn_fingerprint_binding, charge_basis_receipt, transverse_basis_receipt, charge_zeta_identity_receipt)

def prepare_isdf_and_wavefunctions(
	*, cfg, wfn, sym, meta, centroid_indices, band_slices,
	mesh_xy, tmp_dir, tensors_filename, print0, bgw_v_grid_fn=None,
):
	"""Produce authenticated ISDF state; see docs/architecture/zeta_fit_face_psi_cct.md."""
	from file_io import write_restart_state_to_h5
	from common.wfn_transforms import load_centroids_band_chunked
	from .gw_output import restart_tensor_writes_enabled
	from .restart_q_storage import (resolve_restart_q_storage_for_run,
	                                take_pre_unfold)
	refuse_unsupported_bispinor_gw(cfg)
	from file_io.wfn_basis import WavefunctionBasisReceipt
	representation = resolve_four_current_representation(
		cfg.bispinor, cfg.bispinor_gw)
	_basis_band_interval = (
		int(band_slices.b0), int(meta.b_id_4_user))
	charge_basis_receipt = None
	transverse_basis_receipt = None
	basis_wfn_fingerprint_binding = None
	charge_zeta_identity_receipt = None
	photon_g0_vectors = None
	green_parent_carrier = None
	sigma_parent_carrier = None
	basis_T = None
	_mu_basis = getattr(meta, 'mu_basis', None)
	def _to_run_order(array, mu_axes, basis=_mu_basis):
		if array is None or basis is None:
			return array
		if tuple(int(axis) % array.ndim for axis in mu_axes) == (array.ndim - 2, array.ndim - 1):
			return basis.pack_operator(array)
		for axis in mu_axes:
			array = basis.pack_axis(array, axis)
		return array
	def _to_file_order(array, mu_axes, basis=_mu_basis):
		if array is None or basis is None:
			return array
		if tuple(int(axis) % array.ndim for axis in mu_axes) == (array.ndim - 2, array.ndim - 1):
			return basis.unpack_operator(array)
		for axis in mu_axes:
			array = basis.unpack_axis(array, axis)
		return array
	_restart_sessions = []
	_session_error = None
	try:
		if not cfg.restart:
		    (V_qmunu, wfns, wfns_transverse, sigma_parent_carrier, green_parent_carrier, basis_T, head_channel, photon_g0_vectors, basis_wfn_fingerprint_binding, charge_basis_receipt, transverse_basis_receipt, charge_zeta_identity_receipt) = _prepare_fresh_isdf(
		        WavefunctionBasisReceipt, _basis_band_interval, _to_file_order, band_slices,
		        bgw_v_grid_fn, centroid_indices, cfg, load_centroids_band_chunked, mesh_xy, meta,
		        print0, representation, resolve_restart_q_storage_for_run,
		        restart_tensor_writes_enabled, sym, take_pre_unfold, tensors_filename, tmp_dir, wfn,
		        write_restart_state_to_h5, restart_session_out=_restart_sessions)
		else:
		    (V_qmunu, wfns, wfns_transverse, sigma_parent_carrier, green_parent_carrier, basis_T, head_channel, photon_g0_vectors, basis_wfn_fingerprint_binding, charge_basis_receipt, transverse_basis_receipt, charge_zeta_identity_receipt) = _prepare_restart_isdf(
		        WavefunctionBasisReceipt, _basis_band_interval, _to_run_order, band_slices, basis_T,
		        centroid_indices, cfg, charge_basis_receipt, mesh_xy, meta, photon_g0_vectors, print0,
		        sym, tensors_filename, tmp_dir, transverse_basis_receipt, wfn)
		# Both fresh and restart inputs remain canonical through validation/I/O.
		# From here on the bare Coulomb is packed on the run's q wedge, the one
		# screening solves W on: its representative rows, where the unfold is
		# the identity, so the full zone is not kept past this line.
		# Async SlabIO writes from _write_fresh_restart overlap this packing work
		# and are joined cleanly in the finally block below before exit.
		V_qmunu, _coulomb_q_tables = _select_coulomb_q_rows(
		    V_qmunu, sym=sym, centroid_indices=centroid_indices, meta=meta)
		V_qmunu = _coulomb_on_wedge(V_qmunu, q_tables=_coulomb_q_tables, meta=meta)
		if green_parent_carrier is not None:
			wfns = replace(wfns, green_parent=green_parent_carrier)
		for family, bundle in (("charge", wfns), ("current", wfns_transverse)):
			if bundle is None or bundle.green_parent is None:
				continue
			carrier = bundle.green_parent
			resident = sum(int(np.prod(array.sharding.shard_shape(array.shape)))
			               * array.dtype.itemsize for array in (carrier.psi_nmu, carrier.psi_mun))
			np_, nb_, ns_, mu_ = carrier.psi_nmu.shape
			log.debug(f"  Resident ψ ({family}): layout={carrier.layout}, parents={np_}, "
			       f"bands={nb_}, ns={ns_}, M={mu_}; {resident} bytes/rank (two copies).")
		from .wavefunction_bundle import AuthenticatedWavefunctions
		charge_basis_binding = (
			None if charge_basis_receipt is None else
			AuthenticatedWavefunctions(wfns, charge_basis_receipt))
		transverse_basis_binding = (
			None if transverse_basis_receipt is None else
			AuthenticatedWavefunctions(
				wfns_transverse, transverse_basis_receipt))
	except BaseException as _exc:
		_session_error = _exc
		raise
	finally:
		for _sess in _restart_sessions:
			_sess.close(error=_session_error)
	return SimpleNamespace(
		V_qmunu=V_qmunu,
		wf_bundle=wfns,
		wf_bundle_transverse=wfns_transverse,
		mu_bases=(meta.mu_basis, basis_T),
		green_parent_carrier=green_parent_carrier,
		sigma_parent_carrier=sigma_parent_carrier,
		n_rmu_charge_logical=int(meta.n_rmu),
		n_rmu_transverse_logical=(
			int(transverse_basis_receipt.n_rmu_logical)
			if transverse_basis_receipt is not None else 0),
		wfn_fingerprint_binding=basis_wfn_fingerprint_binding,
		charge_zeta_identity=charge_zeta_identity_receipt,
		wf_binding_charge=charge_basis_binding,
		wf_binding_transverse=transverse_basis_binding,
		head_channel=head_channel,
		photon_g0_vectors=photon_g0_vectors,
	)


def coarse_class_for_deck(config, wfn, print0):
    """The coarse (semicore) read class of a dynamic run from the DFT ladder.

    Sigma_c(omega) quadrature only (``band_partition.semicore_floor``): it sets
    no band count; b3 and the zeta fit are the counted bands, as on main.  A
    metal's frame is the deck's fixed-N smearing mu on the DFT ladder, as the
    SC map solves it (``wfn.efermi`` is a band-index midgap, not a metal's mu).
    """
    import sys
    from common.units import RYD_TO_EV
    from .band_partition import SEMICORE_GAP_EV, WINDOW_CLIP_EV, semicore_floor
    from .gw_config import infer_material_class
    e_ry = np.asarray(wfn.energies[0, :, :config.nband], dtype=np.float64)
    e = e_ry * RYD_TO_EV
    n_occ = int(wfn.nelec)
    metal = infer_material_class(wfn.occs) == "metal"
    if metal:
        from psp.dft_scalars import spin_degeneracy_factor
        from .efermi import OccupationState
        w = np.asarray(wfn.kweights, dtype=np.float64)
        mu = float(OccupationState.solve_smearing(
            e_ry, w / w.sum(), float(wfn.num_electrons), float(config.occ_broadening_ry),
            family=config.occ_smearing_family, state_capacity=spin_degeneracy_factor(wfn),
            clamp_tol=float(config.occupation_clamp_tol)).mu_ry) * RYD_TO_EV
    else:
        mu = 0.5 * (float(e[:, n_occ - 1].max()) + float(e[:, n_occ].min()))
    # The lowest requested valence band is band n_occ - nval, the bottom of the
    # QP window's valence range (BAND WINDOWS 'valence'), on a metal as on an
    # insulator.  A metal's per-k count of states below mu is smaller than
    # n_occ = max(ifmax) at most k, and counting nval down from it put the Fe
    # 8^3 floor (nval = 10) between 3p1/2 and 3p3/2: half a shell held at
    # DFT, half moved 0.74 eV onto it, and the crossing pair left a 28 meV
    # SC residual floor (runs/Fe/04_*/160_sc_rootcause_20261111).
    below = np.full(e.shape[0], n_occ)
    coarse = semicore_floor(
        e, n_below_k=below, nval=int(config.nval), mu_ev=mu, clip_ev=WINDOW_CLIP_EV,
        omega_min_rel_ev=config.sigma.omega_min_ev,
        n_protected=getattr(config, "number_bands_protected", None),
        semicore_gap_ev=SEMICORE_GAP_EV)
    # Production stdout is /dev/null (runtime.production_stream): rank 0
    # writes the class to stderr, which reaches the rank-0 log.
    say = print0 if jax.process_index() else (
        lambda line: print(line, file=sys.stderr, flush=True))
    top = n_occ + int(config.ncond)
    sc = config.qp_solver == "self_consistent"
    say(f"  QP matrix: bands 1-{top} counted (nval={int(config.nval)}, "
        f"ncond={int(config.ncond)})"
        + ((", rotated among themselves; "
            + (f"bands {top + 1}-{int(config.nband)} scissored (no Sigma, no mixing); "
               if top < int(config.nband) else "no scissored tail; ")) if sc else "; ")
        + "coarse (semicore) Sigma read: "
        + ((f"{coarse.n_coarse} (k,state) below E-mu = {coarse.coarse_floor_ev - mu:+.3f} eV, "
            + (f"the lowest requested valence band (nval={int(config.nval)})"
               if getattr(config, "number_bands_protected", None) is None else
               f"under a band gap >= {SEMICORE_GAP_EV:g} eV (number_bands_protected)")
            + ("" if sc else "; the one-shot reads coarse windows only for those "
               "outside the requested set"))
           if coarse.n_coarse else "none"))
    return coarse


def transverse_exchange_skip_bands(config, wfn, print0):
    """The deck's ``bispinor_transverse_exchange_skip_bands``, checked on the DFT ladder.

    The count N removes global bands [0, N) from the occupied sum of the
    bare transverse exchange Sigma^B (``gw.sigma_x_bispinor``): the closed
    same-n semicore shells whose pseudo-orbitals give a spurious 3d-semicore
    transverse exchange (BISPINOR_PHYSICS_AUDIT repair 2).  N must count
    occupied bands only and end on a gap of at least ``SEMICORE_GAP_EV``
    (the code's semicore separation, ``gw.band_partition``) at every stored
    k: a count inside a manifold would cut a shell and make Sigma^B depend
    on the gauge of the multiplet.

    Returns
    -------
    int
        N, 0 when the key is not set.  The one value
        ``meta.transverse_exchange_skip_bands`` carries.
    """
    from common.units import RYD_TO_EV
    from .band_partition import SEMICORE_GAP_EV
    n_skip = int(config.bispinor_transverse_exchange_skip_bands)
    if n_skip == 0:
        return 0
    n_occ = int(wfn.nelec)
    e = np.asarray(wfn.energies[0], dtype=np.float64) * RYD_TO_EV   # (nk, nb) eV
    gap = (float(e[:, n_skip].min() - e[:, n_skip - 1].max())
           if n_skip < n_occ else float("nan"))
    if not (n_skip < n_occ and gap >= SEMICORE_GAP_EV):
        raise ValueError(
            "GATE bispinor_transverse_exchange_skip_bands: the excluded bands "
            "are not a closed manifold below the valence.\n"
            f"  got:  bispinor_transverse_exchange_skip_bands = {n_skip}; "
            f"occupied bands {n_occ}; gap above band {n_skip} = {gap:.3f} eV\n"
            f"  want: N < {n_occ} with a gap >= {SEMICORE_GAP_EV:g} eV between "
            "bands N and N+1 at every k (whole semicore shells)\n"
            "  why:  a count inside a manifold cuts a shell, and Sigma^B then "
            "depends on the gauge of the multiplet\n"
            "  fix:  count the semicore shells from the bottom (2(2l+1) bands "
            "per shell and atom)")
    print0(f"  bispinor transverse exchange: bands 1-{n_skip} leave the "
           f"occupied sum of Sigma^B (gap above them {gap:.2f} eV); charge "
           "exchange, density and current keep them")
    return n_skip


def prepare_band_metadata(centroid_indices, config, mesh_xy, n_rmu, print0, sym, wfn,
                          *, lattice):
    """Produce the physical and padded band windows on the packed centroid basis.

    ``centroid_indices`` are rows on ``lattice`` (``LoadedCentroids.lattice``);
    the basis carries it as ``meta.mu_basis.lattice``."""
    if config.nval is None or config.ncond is None:
        raise ValueError(
            "GATE band_request_unresolved: got: nval="
            f"{config.nval}, ncond={config.ncond} (number_bands_protected="
            f"{getattr(config, 'number_bands_protected', None)}); want: the "
            "band request resolved against the WFN; why: the band windows are "
            "counted from nval and ncond. Fix (caller): "
            "config = config.with_band_request(wfn, print_fn) first.")
    from common import Meta
    from .wavefunction_bundle import BandSlices
    from .gw_config import uses_four_spinor_finite_q_charge
    charge_bispinor = uses_four_spinor_finite_q_charge(
        config.bispinor, config.bispinor_gw)
    from common.centroid_basis import PackedCentroidBasis
    mu_basis = PackedCentroidBasis.build(
        centroid_indices, sym, lattice, mesh_xy)
    log.debug(f"  {mu_basis.describe()}")
    coarse = None
    if config.compute_mode.is_dynamic:
        # b3 counts bands as on main; the coarse class is a Sigma read class,
        # the same for the one-shot and every SC map.
        coarse = coarse_class_for_deck(config, wfn, print0)
    meta = Meta.from_system(wfn, sym,
                            int(config.nval),
                            int(config.ncond), config.nband,
                            n_rmu, charge_bispinor,
                            nband_chi=config.bands.chi,
                            nband_sigma=config.bands.sigma,
                            mesh_xy=mesh_xy, mu_basis=mu_basis)
    meta.rank = jax.process_index()
    meta.n_proc = jax.process_count()
    meta.sys_dim = config.sys_dim
    meta.coarse_class = coarse
    meta.bispinor = charge_bispinor
    if bool(config.bispinor):
        meta.transverse_exchange = bool(config.bispinor_transverse_exchange)
        meta.transverse_exchange_skip_bands = transverse_exchange_skip_bands(
            config, wfn, print0)
    band_slices = BandSlices.from_band_edges(
        *meta.band_edges, b4_chi=meta.b_id_4_chi,
        b4_sigma=meta.b_id_4_sigma, b4_logical=meta.b_id_4_user)
    zeta_fit_edge = resolve_zeta_fit_edge(
        band_slices, getattr(config, "zeta_nband", None))
    log.debug(f"  {config.bands.describe(zeta_fit_edge)}")
    if config.bands.split:
        log.debug(f"    chi0/W sums bands [{band_slices.b0}, "
               f"{band_slices.b4_chi}); Sigma sums bands [{band_slices.b0}, "
               f"{band_slices.b4_sigma}); psi is LOADED over "
               f"[{band_slices.b0}, {band_slices.b4}) "
               f"(padded from {meta.b_id_4_user} to the world size).")
    check_band_sum_degeneracy(wfn, config, band_slices, log=print0)
    check_band_extrapolation_floor(config, band_slices, meta)
    return (meta, band_slices, zeta_fit_edge)

