"""Replicated int32 device scalars placed once per process (0 XLA compiles).

A program that takes an index as a traced argument (a dynamic slice start, a
sample id) reads it from here: each scalar is placed once per ``(mesh, i)``
via :func:`common.collectives.device_put_process_local`, so no XLA program is
compiled and no index crosses from the host on repeat calls.
"""
from functools import lru_cache

__all__ = ["device_index", "clear_device_index_cache"]


@lru_cache(maxsize=None)
def _device_index_cached(mesh_xy, i: int):
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local
    return device_put_process_local(np.int32(i), NamedSharding(mesh_xy, P()))


def clear_device_index_cache() -> int:
    """Clear all cached replicated int32 device scalars and mesh references.

    Returns the number of cached entries that were cleared.  Exposed as a
    stage-cache drain hook for :func:`runtime.release_stage_caches` so device
    scalars (and their parent ``Mesh`` objects) are never leaked across stages
    or meshes.
    """
    n = int(_device_index_cached.cache_info().currsize)
    _device_index_cached.cache_clear()
    return n


def device_index(mesh_xy, i):
    """The replicated int32 scalar ``i`` on ``mesh_xy``, placed once per process."""
    i = int(i)
    if i < 0:
        raise ValueError("device_index: a non-negative index")
    return _device_index_cached(mesh_xy, i)
