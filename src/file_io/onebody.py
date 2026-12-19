"""Canonical container helpers for unified ``onebody.h5`` artifacts (L3-clean).

``onebody.h5`` stores the one-body preprocessing components in a single HDF5
file under named top-level groups:

* ``/kin_ion``            — kinetic + ionic Hamiltonian (``kin_ion`` dataset,
                            star-unfold tables, k-point lists, provenance attrs)
* ``/dipole``             — q→0 velocity matrix (``dipole_cart``,
                            ``band_energies``, optional ``finite_q/``, attrs)
* ``/parallel_transport`` — fixed-gauge Berry connection, links, validation
* ``/hall``               — optional static-gauge Hall transaction

Every helper here distinguishes ``onebody.h5`` (where ``h5[component]`` is an
``h5py.Group``) from legacy standalone files (``kin_ion.h5`` where
``h5["kin_ion"]`` is an ``h5py.Dataset``, ``dipole.h5``,
``parallel_transport.h5``, ``static_gauge_hall.h5``).  All serial HDF5 opens
route through :func:`file_io.commit_state.open_h5_settled` inside
:func:`file_io.commit_state.rank0_read_payload` (zero P-way MDS storms).
"""
from __future__ import annotations

import copy
import os
import stat
from typing import Any

import h5py
import numpy as np

from .commit_state import (
    COMMIT_STATE,
    GUARD_SETTLE_S,
    agreed_path_exists,
    open_h5_settled,
    rank0_read_payload,
)

ONEBODY_FILENAME = "onebody.h5"
ONEBODY_FORMAT_VERSION = 1
ONEBODY_SCHEMA = "lorrax.onebody/v1"
ONEBODY_COMPONENTS = ("kin_ion", "dipole", "parallel_transport", "hall")

#: Rank-0 stat-validated cache for ``detect_slab_group``:
#: ``(realpath, st_ino, st_size, st_mtime_ns, st_ctime_ns, component) -> group_name``.
_SLAB_GROUP_CACHE: dict[tuple[str, int, int, int, int, str], str] = {}
_SLAB_GROUP_CACHE_MAX = 256

#: Rank-0 stat-validated cache for ``probe_onebody_components``:
#: ``(realpath, st_ino, st_size, st_mtime_ns, st_ctime_ns) -> probed dict``.
_ONEBODY_PROBE_CACHE: dict[tuple[str, int, int, int, int], dict[str, dict[str, Any]]] = {}
_ONEBODY_PROBE_CACHE_MAX = 64

__all__ = [
    "ONEBODY_COMPONENTS",
    "ONEBODY_FILENAME",
    "ONEBODY_FORMAT_VERSION",
    "ONEBODY_SCHEMA",
    "detect_slab_group",
    "invalidate_onebody_cache",
    "open_onebody_group",
    "probe_onebody_components",
    "resolve_onebody_path",
    "warm_onebody_cache_from_handle",
]


def _stat_cache_key(target: str) -> tuple[str, int, int, int, int] | None:
    try:
        resolved = os.path.realpath(target)
        st = os.stat(resolved)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return (
        resolved,
        int(st.st_ino),
        int(st.st_size),
        int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1e9))),
        int(getattr(st, "st_ctime_ns", int(st.st_ctime * 1e9))),
    )


def _copy_probe_result(probed: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        comp: {
            "present": bool(info["present"]),
            "complete": bool(info["complete"]),
            "committed": bool(info["committed"]),
            "group": str(info["group"]),
            "attrs": copy.deepcopy(info["attrs"]),
            "datasets": list(info["datasets"]),
        }
        for comp, info in probed.items()
    }


def invalidate_onebody_cache(path=None) -> None:
    """Invalidate in-process stat-keyed caches for ``onebody.h5`` / dipole metadata.

    Call after writing, appending, committing, or rolling back an artifact so
    same-tick rewrites never observe stale cached metadata.
    """
    if path is None:
        _ONEBODY_PROBE_CACHE.clear()
        _SLAB_GROUP_CACHE.clear()
    else:
        raw = os.fspath(path)
        targets = {raw, os.path.abspath(raw)}
        try:
            targets.add(os.path.realpath(raw))
        except OSError:
            pass
        for k in [k for k in _ONEBODY_PROBE_CACHE if k[0] in targets]:
            _ONEBODY_PROBE_CACHE.pop(k, None)
        for k in [k for k in _SLAB_GROUP_CACHE if k[0] in targets]:
            _SLAB_GROUP_CACHE.pop(k, None)
    try:
        from .dipole import invalidate_dipole_identity_cache
        invalidate_dipole_identity_cache(path)
    except (ImportError, AttributeError, OSError):
        pass
    try:
        from .parallel_transport import invalidate_pt_dataset_cache
        invalidate_pt_dataset_cache(path)
    except (ImportError, AttributeError, OSError):
        pass


from .slab_io import register_close_write_hook as _register_slab_close_write_hook

_register_slab_close_write_hook(invalidate_onebody_cache)


def _normalize_component(component: str) -> str:
    comp = str(component).strip("/")
    if not comp:
        raise ValueError("onebody component name must be non-empty")
    return comp


def _decode_attr_value(val: Any) -> Any:
    """Convert an HDF5 attribute value to a plain JSON/payload-safe Python value."""
    if isinstance(val, (bytes, np.bytes_)):
        return bytes(val).decode("utf-8", "replace")
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.integer):
        return int(val)
    if isinstance(val, np.floating):
        return float(val)
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            return _decode_attr_value(val.item())
        if val.dtype.kind in ("S", "O"):
            return [_decode_attr_value(v) for v in val.tolist()]
        if val.size <= 64:
            return val.tolist()
        return {"shape": list(val.shape), "dtype": str(val.dtype)}
    if isinstance(val, (str, bool, int, float)) or val is None:
        return val
    return str(val)


def _decoded_attrs(obj) -> dict[str, Any]:
    return {str(k): _decode_attr_value(v) for k, v in obj.attrs.items()}


def _scalar_int(ds, default: int = 0) -> int:
    try:
        arr = np.asarray(ds[()]).reshape(-1)
        return int(arr[0]) if arr.size else int(default)
    except Exception:  # noqa: BLE001
        return int(default)


def open_onebody_group(h5, component: str) -> tuple[h5py.Group, str]:
    """Return ``(group, group_prefix)`` for ``component`` on an open HDF5 handle.

    Distinguishes ``onebody.h5`` (where ``h5[component]`` is an
    :class:`h5py.Group`) from legacy standalone files such as ``kin_ion.h5``
    (where ``h5["kin_ion"]`` is an :class:`h5py.Dataset`), ``dipole.h5``,
    ``parallel_transport.h5``, and ``static_gauge_hall.h5``.

    Returns ``(h5[component], component)`` for ``onebody.h5`` or ``(h5, "")``
    for legacy standalone files.
    """
    comp = _normalize_component(component)
    if comp in h5 and isinstance(h5[comp], h5py.Group):
        return h5[comp], comp
    return h5, ""


def detect_slab_group(path, component: str, *, mesh=None) -> str:
    """Detect whether ``path`` stores ``component`` in a ``onebody.h5`` group or at root.

    Uses :func:`open_h5_settled` inside :func:`rank0_read_payload` (single rank-0
    open, zero Lustre MDS storms) with a stat-validated cache keyed by
    ``(realpath, st_mtime_ns, st_size, component)``.
    Returns ``component`` if ``h5[component]`` is an ``h5py.Group``, else ``""``.
    """
    comp = _normalize_component(component)
    target = os.fspath(path)

    def _probe() -> str:
        skey = _stat_cache_key(target)
        if skey is None:
            return ""
        key = (*skey, comp)
        cached = _SLAB_GROUP_CACHE.get(key)
        if cached is not None:
            return cached
        with open_h5_settled(target, "r") as h5:
            _, group = open_onebody_group(h5, comp)
            if group:
                _store_probe_cache(skey, _probe_onebody_on_handle(h5))
                return group
        if len(_SLAB_GROUP_CACHE) >= _SLAB_GROUP_CACHE_MAX:
            _SLAB_GROUP_CACHE.pop(next(iter(_SLAB_GROUP_CACHE)))
        _SLAB_GROUP_CACHE[key] = group
        return group

    return str(rank0_read_payload(
        target, stage=f"onebody.detect_slab_group.{comp}", read=_probe, mesh=mesh,
    ))


def _inspect_component_on_h5(
    h5: h5py.File,
    comp: str,
    *,
    committed: bool,
    root_components: set[str] | None,
) -> dict[str, Any]:
    """Inspect presence, completeness, and provenance attrs of one component group."""
    if comp not in h5 or not isinstance(h5[comp], h5py.Group):
        return {
            "present": False,
            "complete": False,
            "committed": committed,
            "group": "",
            "attrs": {},
            "datasets": [],
        }
    grp = h5[comp]
    datasets = sorted(k for k, v in grp.items() if isinstance(v, h5py.Dataset))
    attrs = _decoded_attrs(grp)
    listed = (root_components is None) or (comp in root_components)

    if comp == "kin_ion":
        has_ds = "kin_ion" in grp and isinstance(grp["kin_ion"], h5py.Dataset)
        if has_ds:
            ds_attrs = _decoded_attrs(grp["kin_ion"])
            merged = dict(ds_attrs)
            merged.update(attrs)
            attrs = merged
        grp_ok = int(attrs.get("complete", 1)) != 0
        complete = bool(committed and has_ds and grp_ok and listed)
    elif comp == "dipole":
        has_ds = "dipole_cart" in grp and isinstance(grp["dipole_cart"], h5py.Dataset)
        fmt_v = int(attrs.get("format_version", 0)) if attrs.get("format_version") is not None else 0
        grp_ok = int(attrs.get("complete", 1)) != 0
        complete = bool(committed and has_ds and fmt_v >= 2 and grp_ok and listed)
    elif comp == "parallel_transport":
        grp_complete_attr = attrs.get("complete", None)
        explicitly_failed = (
            grp_complete_attr is not None and int(grp_complete_attr) == 0
        ) or (
            "complete" in grp
            and isinstance(grp["complete"], h5py.Dataset)
            and _scalar_int(grp["complete"], 1) == 0
        )
        conn_done = (
            "connection_complete" in grp
            and isinstance(grp["connection_complete"], h5py.Dataset)
            and _scalar_int(grp["connection_complete"], 0) == 1
        )
        has_vel_ds = (
            "velocity_dft_cart" in grp
            and isinstance(grp["velocity_dft_cart"], h5py.Dataset)
        )
        has_vel_ref = (
            "velocity_dft_from_dipole" in grp
            and isinstance(grp["velocity_dft_from_dipole"], h5py.Dataset)
            and _scalar_int(grp["velocity_dft_from_dipole"], 0) == 1
        ) or bool(attrs.get("velocity_dft_from_dipole", 0))
        vel_only_done = (
            bool(attrs.get("velocity_only", False))
            and (has_vel_ds or has_vel_ref)
            and (grp_complete_attr is None or int(grp_complete_attr) == 1)
        )
        for small_key in (
            "schema_version",
            "band_start",
            "band_stop",
            "vnl_included",
            "connection_complete",
            "velocity_validation_complete",
            "velocity_validation_passed",
            "velocity_dft_from_dipole",
            "pt_k_storage_ibz",
        ):
            if small_key in grp and isinstance(grp[small_key], h5py.Dataset):
                attrs[small_key] = _scalar_int(grp[small_key], 0)
        complete = bool(
            committed and not explicitly_failed and listed and (conn_done or vel_only_done)
        )
    elif comp == "hall":
        has_sigma = "sigma_H_cart" in grp and isinstance(grp["sigma_H_cart"], h5py.Dataset)
        flag_ok = (
            "complete" in grp
            and isinstance(grp["complete"], h5py.Dataset)
            and _scalar_int(grp["complete"], 0) == 1
        )
        for small_key in ("schema_version", "complete", "band_stop", "nk_tot", "prov_skip_vnl"):
            if small_key in grp and isinstance(grp[small_key], h5py.Dataset):
                attrs[small_key] = _scalar_int(grp[small_key], 0)
        complete = bool(committed and has_sigma and flag_ok and listed)
    else:
        grp_ok = int(attrs.get("complete", 1)) != 0
        complete = bool(committed and grp_ok and listed)

    return {
        "present": True,
        "complete": complete,
        "committed": committed,
        "group": comp,
        "attrs": attrs,
        "datasets": datasets,
    }


def _probe_onebody_on_handle(h5: h5py.File) -> dict[str, dict[str, Any]]:
    """Inspect all ``ONEBODY_COMPONENTS`` on an already-open HDF5 handle."""
    committed = True
    if COMMIT_STATE in h5:
        committed = _scalar_int(h5[COMMIT_STATE], 0) == 1
    root_comps: set[str] | None = None
    if "onebody_components" in h5.attrs:
        raw_c = _decode_attr_value(h5.attrs["onebody_components"])
        if isinstance(raw_c, str):
            root_comps = {c.strip() for c in raw_c.split(",") if c.strip()}
        elif isinstance(raw_c, (list, tuple)):
            root_comps = {str(c).strip() for c in raw_c if str(c).strip()}
    root_attrs = _decoded_attrs(h5)
    out: dict[str, dict[str, Any]] = {}
    for comp in ONEBODY_COMPONENTS:
        info = _inspect_component_on_h5(
            h5, comp, committed=committed, root_components=root_comps,
        )
        if info["present"]:
            if "wfn_fingerprint" in root_attrs and "wfn_fingerprint" not in info["attrs"]:
                info["attrs"]["onebody_wfn_fingerprint"] = root_attrs["wfn_fingerprint"]
            if "onebody_schema" in root_attrs:
                info["attrs"]["onebody_schema"] = root_attrs["onebody_schema"]
            if "onebody_format_version" in root_attrs:
                info["attrs"]["onebody_format_version"] = root_attrs["onebody_format_version"]
        out[comp] = info
    return out


def _store_probe_cache(
    skey: tuple[str, int, int, int, int],
    out: dict[str, dict[str, Any]],
) -> None:
    for comp, info in out.items():
        if len(_SLAB_GROUP_CACHE) >= _SLAB_GROUP_CACHE_MAX:
            _SLAB_GROUP_CACHE.pop(next(iter(_SLAB_GROUP_CACHE)))
        _SLAB_GROUP_CACHE[(*skey, comp)] = str(info["group"])
    if len(_ONEBODY_PROBE_CACHE) >= _ONEBODY_PROBE_CACHE_MAX:
        _ONEBODY_PROBE_CACHE.pop(next(iter(_ONEBODY_PROBE_CACHE)))
    _ONEBODY_PROBE_CACHE[skey] = _copy_probe_result(out)


def warm_onebody_cache_from_handle(path, h5: h5py.File) -> dict[str, dict[str, Any]]:
    """Populate the stat-keyed probe and slab-group caches from an open handle.

    Avoids a second HDF5 open when a caller (such as ``probe_preprocessing_state``)
    already holds ``onebody.h5`` open for inspection.
    """
    out = _probe_onebody_on_handle(h5)
    skey = _stat_cache_key(os.fspath(path))
    if skey is not None:
        _store_probe_cache(skey, out)
    return out


def probe_onebody_components(path, *, mesh=None) -> dict[str, dict[str, Any]]:
    """Lightweight rank-0 probe of component presence, completeness, and provenance attrs.

    Returns ``{component: {"present", "complete", "committed", "group", "attrs", "datasets"}}``
    for every entry in :data:`ONEBODY_COMPONENTS`.  Safe for ``restart_state.py``
    and multi-rank callers (one rank-0 settled open, broadcast to all ranks).
    """
    target = os.fspath(path)

    def _empty() -> dict[str, dict[str, Any]]:
        return {
            comp: {
                "present": False,
                "complete": False,
                "committed": False,
                "group": "",
                "attrs": {},
                "datasets": [],
            }
            for comp in ONEBODY_COMPONENTS
        }

    def _probe() -> dict[str, dict[str, Any]]:
        skey = _stat_cache_key(target)
        if skey is None:
            return _empty()
        cached = _ONEBODY_PROBE_CACHE.get(skey)
        if cached is not None:
            return _copy_probe_result(cached)
        with open_h5_settled(target, "r", settle_s=GUARD_SETTLE_S) as h5:
            out = _probe_onebody_on_handle(h5)
        _store_probe_cache(skey, out)
        return out

    return rank0_read_payload(
        target, stage="onebody.probe_components", read=_probe, mesh=mesh,
    )


def resolve_onebody_path(
    run_dir,
    explicit_path=None,
    *,
    component: str,
    legacy_name: str,
    mesh=None,
    explicit: bool | None = None,
) -> tuple[str, str]:
    """Resolve ``(file_path, slab_group)`` for a one-body component.

    Priority:
      1. Explicit non-default path -> ``(explicit_resolved, detect_slab_group(...))``
      2. ``<run_dir>/onebody.h5`` if it exists and has a completed ``component``
         group -> ``(onebody_path, component)``
      3. ``<run_dir>/<legacy_name>`` if it exists -> ``(legacy_path, "")``
      4. Fallback default path ``(<run_dir>/<legacy_name>, "")`` so downstream
         readers emit a clear missing-file message.
    """
    comp = _normalize_component(component)
    run_dir_s = os.fspath(run_dir) if run_dir is not None else "."
    legacy_path = os.path.join(run_dir_s, str(legacy_name))
    onebody_path = os.path.join(run_dir_s, ONEBODY_FILENAME)

    if explicit_path is not None:
        raw_s = os.fspath(explicit_path).strip()
        if raw_s:
            cand = raw_s if os.path.isabs(raw_s) else os.path.join(run_dir_s, raw_s)
            is_default_name = (
                raw_s == str(legacy_name)
                or os.path.normpath(os.path.abspath(cand))
                == os.path.normpath(os.path.abspath(legacy_path))
            )
            is_explicit = bool(explicit) if explicit is not None else (not is_default_name)
            if is_explicit:
                return cand, detect_slab_group(cand, comp, mesh=mesh)

    if agreed_path_exists(onebody_path, is_file=True, mesh=mesh):
        probed = probe_onebody_components(onebody_path, mesh=mesh)
        cinfo = probed.get(comp)
        if cinfo is not None and cinfo.get("present") and cinfo.get("complete"):
            return onebody_path, comp

    if agreed_path_exists(legacy_path, is_file=True, mesh=mesh):
        return legacy_path, ""

    return legacy_path, ""
