"""Shared LORRAX utilities (PEP 562 lazy top-level re-exports)."""
from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "Meta": ("common.meta", "Meta"),
    "get_enk_bandrange": ("common.wfn_transforms", "get_enk_bandrange"),
    "RYD_TO_EV": ("common.units", "RYD_TO_EV"),
    "EV_TO_RYD": ("common.units", "EV_TO_RYD"),
}

__all__ = ["Meta", "get_enk_bandrange", "RYD_TO_EV", "EV_TO_RYD"]


def __getattr__(name: str):
    spec = _LAZY_EXPORTS.get(name)
    if spec is not None:
        mod_name, attr_name = spec
        val = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
