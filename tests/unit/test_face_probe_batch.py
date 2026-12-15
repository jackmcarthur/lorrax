"""Probe redistribution, padding and ownership for the FACE q owners."""
import numpy as np
import pytest


@pytest.mark.parametrize("grid", [(1, 1), (1, 2), (2, 1), (2, 2), (1, 4), (4, 1)])
def test_probe_owners(grid, monkeypatch):
    """Exercise partial q batches, excess bands and input padding on every source layout."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local, gather_to_host
    from centroid import refine_face as rf
    from tests.conftest import get_session_mesh

    mesh = get_session_mesh(*grid)
    axes = tuple(mesh.axis_names)
    owners = NamedSharding(mesh, P(axes))
    nq, nr = 5, 3
    padded = nq + (-nq) % mesh.devices.size
    host = np.arange(padded * 4 * 4 * 2 * 5).reshape(padded, 4, 4, 2, 5) * (1.0 - 2.0j)
    host[nq:] = np.nan
    expected = np.zeros(host.shape[:-1] + (nr,), np.complex128)
    expected[:nq] = host[:nq, ..., :nr]
    for spec in (P(), P(None, axes), P(None, None, axes), P(axes)):
        src = device_put_process_local(host, NamedSharding(mesh, spec))
        result = rf._owner_probe_batch(src, mesh, nq, nr)
        assert result.sharding.is_equivalent_to(owners, result.ndim)
        np.testing.assert_array_equal(gather_to_host(result), expected)
        rf._release_q_table_entry((src, 7, {"c_b": result}))
        assert not src.is_deleted()
        # Aligned q owners may return a borrowed array, which survives cache eviction.
        aligned = rf._owner_probe_batch(src, mesh, padded, host.shape[-1])
        rf._release_q_table_entry((src, 7, {"c_b": aligned}))
        assert not src.is_deleted()

    # Less than one q, including a remainder strip. A NumPy input must use the same layout.
    monkeypatch.setattr(rf, "_HOST_STAGE_BYTES", 29 * host.itemsize)
    got = rf._owner_probe_batch(host, mesh, nq, nr)
    np.testing.assert_array_equal(gather_to_host(got), expected)
