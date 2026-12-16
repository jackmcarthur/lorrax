"""Path resolution utilities and canonical 1.0 file-family resolvers."""
from __future__ import annotations

import os
import sys

#: Canonical LORRAX 1.0 filenames (flat CWD + single ``tmp/``).
ONEBODY_FILENAME = "onebody.h5"
INTERP_POINTS_FILENAME = "interp_points.dat"
INTERP_POINTS_CURRENT_FILENAME = "interp_points_current.dat"
INTERACTIONS_FILENAME = "interactions.h5"
ZETA_FILENAME = "zeta.h5"
V_BISPINOR_FILENAME = "v_bispinor.h5"
SIGMA_MNK_FILENAME = "sigma_mnk.h5"
GW_REPORT_FILENAME = "gw.out"
INTERP_POINTS_REPORT_FILENAME = "interp_points.out"
INTERP_POINTS_CURRENT_REPORT_FILENAME = "interp_points_current.out"
ONEBODY_REPORT_FILENAME = "onebody.out"


def _note_legacy_file(old_name: str, new_name: str) -> None:
	try:
		from runtime.renames import _note
		_note(old_name, new_name, "file on disk")
	except ImportError:
		return


def _rank0_fs_read(anchor: str, *, stage: str, read):
	"""Run a read-side filesystem probe on rank 0 and broadcast when distributed (P > 1).

	Never imports ``jax`` when ``jax`` is not already loaded in ``sys.modules``,
	keeping module import and single-process CLI paths pure-stdlib with zero
	JAX startup cost.
	"""
	jax_mod = sys.modules.get("jax")
	if jax_mod is not None:
		try:
			is_multi = int(jax_mod.process_count()) > 1
		except Exception:  # noqa: BLE001
			is_multi = False
		if is_multi:
			from common.collectives import rank0_read
			return rank0_read(anchor, stage=stage, read=read)
	return read()


def zeta_channel_filename(mu_l: int = 0, *, legacy: bool = False) -> str:
	"""Filename for charge (``mu_l=0``) or transverse (``mu_l=1,2,3``) zeta file."""
	mu_i = int(mu_l)
	if mu_i == 0:
		return "zeta_q.h5" if legacy else ZETA_FILENAME
	return f"zeta_q_mu{mu_i}.h5" if legacy else f"zeta_mu{mu_i}.h5"


def resolve_interactions_path(
	tmp_dir: str | os.PathLike,
	*,
	n_rmu: int | None = None,
	for_write: bool = False,
) -> str:
	"""Return ``<tmp_dir>/interactions.h5`` or fall back to legacy ``isdf_tensors_*.h5`` on read."""
	base = os.fspath(tmp_dir)
	canon = os.path.join(base, INTERACTIONS_FILENAME)
	if for_write:
		return canon

	def _probe():
		if os.path.isfile(canon):
			return canon, None
		if n_rmu is not None:
			leg_exact = os.path.join(base, f"isdf_tensors_{int(n_rmu)}.h5")
			if os.path.isfile(leg_exact):
				return leg_exact, (os.path.basename(leg_exact), INTERACTIONS_FILENAME)
		try:
			entries = sorted(
				e for e in os.listdir(base)
				if e.startswith("isdf_tensors_") and e.endswith(".h5")
			)
		except OSError:
			entries = []
		if len(entries) == 1:
			return os.path.join(base, entries[0]), (entries[0], INTERACTIONS_FILENAME)
		return canon, None

	resolved, note = _rank0_fs_read(canon, stage="paths.resolve_interactions", read=_probe)
	if note is not None:
		_note_legacy_file(note[0], note[1])
	return str(resolved)


def resolve_zeta_path(
	tmp_dir: str | os.PathLike,
	*,
	mu_l: int = 0,
	for_write: bool = False,
) -> str:
	"""Return ``<tmp_dir>/zeta[_mu{1,2,3}].h5`` or fall back to legacy ``zeta_q[_mu*].h5`` on read."""
	base = os.fspath(tmp_dir)
	canon_name = zeta_channel_filename(mu_l, legacy=False)
	canon = os.path.join(base, canon_name)
	if for_write:
		return canon
	leg_name = zeta_channel_filename(mu_l, legacy=True)
	leg = os.path.join(base, leg_name)

	def _probe():
		if os.path.isfile(canon):
			return canon, None
		if os.path.isfile(leg):
			return leg, (leg_name, canon_name)
		return canon, None

	resolved, note = _rank0_fs_read(canon, stage="paths.resolve_zeta", read=_probe)
	if note is not None:
		_note_legacy_file(note[0], note[1])
	return str(resolved)


def resolve_v_bispinor_path(
	tmp_dir: str | os.PathLike,
	*,
	for_write: bool = False,
) -> str:
	"""Return ``<tmp_dir>/v_bispinor.h5`` or fall back to legacy ``v_q_bispinor.h5`` on read."""
	base = os.fspath(tmp_dir)
	canon = os.path.join(base, V_BISPINOR_FILENAME)
	if for_write:
		return canon
	leg = os.path.join(base, "v_q_bispinor.h5")

	def _probe():
		if os.path.isfile(canon):
			return canon, None
		if os.path.isfile(leg):
			return leg, ("v_q_bispinor.h5", V_BISPINOR_FILENAME)
		return canon, None

	resolved, note = _rank0_fs_read(canon, stage="paths.resolve_v_bispinor", read=_probe)
	if note is not None:
		_note_legacy_file(note[0], note[1])
	return str(resolved)


def resolve_interp_points_path(
	run_dir: str | os.PathLike,
	explicit_path: str | None = None,
	*,
	current: bool = False,
	for_write: bool = False,
) -> str:
	"""Resolve interpolation-point table: canonical ``interp_points[_current].dat`` with legacy fallback."""
	base = os.fspath(run_dir)
	canon_name = INTERP_POINTS_CURRENT_FILENAME if current else INTERP_POINTS_FILENAME
	canon = os.path.join(base, canon_name)
	explicit_resolved: str | None = None
	if explicit_path:
		explicit_resolved = resolve_input_path(base, str(explicit_path))
		default_names = {
			"", "centroids_frac.txt", INTERP_POINTS_FILENAME, INTERP_POINTS_CURRENT_FILENAME,
		}
		if os.path.basename(explicit_resolved) not in default_names:
			return explicit_resolved
	if for_write and explicit_resolved is None:
		return canon

	def _probe():
		if explicit_resolved is not None and os.path.isfile(explicit_resolved):
			return explicit_resolved, None
		if for_write or os.path.isfile(canon):
			return canon, None
		try:
			entries = sorted(os.listdir(base))
		except OSError:
			entries = []
		if current:
			matches = [e for e in entries if e.startswith("centroids_frac_") and e.endswith("_current.txt")]
		else:
			matches = [
				e for e in entries
				if (e.startswith("centroids_frac_") and e.endswith(".txt") and not e.endswith("_current.txt"))
				or e in ("centroids_frac.txt", "centroids.txt")
			]
		if len(matches) == 1:
			return os.path.join(base, matches[0]), (matches[0], canon_name)
		return canon, None

	resolved, note = _rank0_fs_read(canon, stage="paths.resolve_interp_points", read=_probe)
	if note is not None:
		_note_legacy_file(note[0], note[1])
	return str(resolved)


def resolve_qp_rotations_path(
	run_dir: str | os.PathLike,
	explicit_path: str | None = None,
	*,
	sigma_mnk_file: str = SIGMA_MNK_FILENAME,
) -> str:
	"""Resolve QP rotations artifact: ``sigma_mnk.h5`` (/qp_rotations) with legacy ``qp_wfn_rotations.h5`` fallback."""
	base = os.fspath(run_dir)
	canon = os.path.join(base, sigma_mnk_file)
	anchor = resolve_input_path(base, str(explicit_path)) if explicit_path else canon

	def _probe():
		if explicit_path:
			resolved = anchor
			if os.path.isfile(resolved):
				return resolved, None
			# Explicit legacy qp_wfn_rotations.h5 requested -> fall back to sibling sigma_mnk.h5 if present
			if os.path.basename(resolved) == "qp_wfn_rotations.h5":
				sib = os.path.join(os.path.dirname(resolved), sigma_mnk_file)
				if os.path.isfile(sib):
					return sib, None
			return resolved, None
		if os.path.isfile(canon):
			return canon, None
		leg = os.path.join(base, "qp_wfn_rotations.h5")
		if os.path.isfile(leg):
			return leg, ("qp_wfn_rotations.h5", sigma_mnk_file)
		return canon, None

	resolved, note = _rank0_fs_read(anchor, stage="paths.resolve_qp_rotations", read=_probe)
	if note is not None:
		_note_legacy_file(note[0], note[1])
	return str(resolved)


def resolve_input_paths(params: dict, input_dir: str) -> dict:
	"""Resolve relative paths in params against input file directory.
	
	Modifies params in-place and returns it for convenience.
	
	Args:
		params: Parameter dictionary from read_cohsex_input
		input_dir: Directory containing the input file
	
	Returns:
		params with resolved paths
	"""
	# ONE join rule, the one :func:`resolve_input_path` below already
	# states: an EMPTY optional path stays empty.  Joining "" onto the deck
	# directory yields the DIRECTORY, which ``os.path.exists`` then reports
	# as present -- exactly how an unset ``static_gauge_hall_file`` (empty
	# by default since 2026-09-01) would have looked like a Hall artifact.
	def _resolve_path(path: str) -> str:
		return resolve_input_path(input_dir, path)

	path_keys = [
		"wfn_file", "centroids_file", "centroids_file_current",
		"kin_ion_file", "bgw_vcoul_file", "bgw_vcoul_sym_wfn",
		"parallel_transport_file", "static_gauge_hall_file",
		"sigma_diag_file", "eqp0_file", "eqp1_file", "report_file",
	]
	for key in path_keys:
		if key in params:
			params[key] = _resolve_path(params[key])
	
	return params



def resolve_input_path(input_dir: str, path: str) -> str:
    """Join ``path`` onto ``input_dir`` unless empty or already absolute.

    (moved from gw/gw_driver_helpers.py 2026-07-09)
    """
    if path and (not os.path.isabs(path)):
        return os.path.join(input_dir, path)
    return path


#: Cray DVS's fstype in ``/proc/self/mounts``.  DVS forwards a client's I/O to its server
#: nodes, and a collective MPI-IO write onto it runs at stripe width 1 ("DVS stripe width of
#: 36 was requested but DVS set it to 1": job 61163888 wrote 440 GB of tmp/zeta_q.h5 to CFS
#: at about 70 MB/s and timed out).
DVS_FSTYPE = "dvs"
#: The largest collective dataset ``file_io.slab_io`` writes onto DVS (about 15 s there).
DVS_COLLECTIVE_LIMIT = 1 << 30


def _mount_table(table: str = "/proc/self/mounts") -> tuple:
    """``((mount point, fstype), ...)`` of this process; empty where there is no table."""
    try:
        with open(table) as f:
            rows = [line.split() for line in f]
    except OSError:
        return ()
    # The kernel octal-escapes spaces, tabs and backslashes in mount points (\040).
    unescape = lambda s: s.encode("latin-1").decode("unicode_escape")
    return tuple((unescape(r[1]), r[2]) for r in rows if len(r) >= 3)


def _under(path: str, root: str) -> bool:
    root = root.rstrip("/") or "/"
    return root == "/" or path == root or path.startswith(root + "/")


def dvs_reason(path, *, mounts=None, site=None) -> str | None:
    """Why ``path`` is on DVS as a compute node sees it, or None.

    Either its mount (the longest mount point holding its real path) is ``dvs``, or the
    site profile's ``[filesystems] compute_dvs_roots`` holds it: a Perlmutter login node
    mounts CFS as GPFS, so a login-node preflight (``lx doctor``) needs the site's word for
    what the compute nodes see.  ``mounts`` and ``site`` replace this process's mount table
    and ``runtime.network_env.site_profile()`` (tests)."""
    real = os.path.realpath(os.fspath(path))
    rows = _mount_table() if mounts is None else tuple(mounts)
    holding = [m for m in rows if _under(real, m[0])]
    if holding:
        point, fstype = max(holding, key=lambda m: len(m[0].rstrip("/")))
        if fstype == DVS_FSTYPE:
            return f"{real} is on the DVS mount {point}"
    if site is None:
        from runtime.network_env import site_profile
        site = site_profile() or {}
    for root in (site.get("filesystems") or {}).get("compute_dvs_roots", ()):
        if _under(real, root):
            return (f"{real} is under {root}, which {site.get('site', 'this site')}'s compute "
                    "nodes mount through DVS (config/<site>/site.toml compute_dvs_roots)")
    return None
