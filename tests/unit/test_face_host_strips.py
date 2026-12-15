"""Bound FACE coupling transfers even if the stored q, probe or k rows exceed one strip."""
import numpy as np
import pytest


@pytest.mark.parametrize("spec", [
    (), (("x", "y"),), (None, ("x", "y")), (None, None, ("x", "y")), ("x", None, "y")
])
def test_coupling_strips(mesh_2x2, monkeypatch, spec):
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local
    from centroid import refine_face as rf

    mesh = mesh_2x2
    a = np.arange(4 * 4 * 4 * 5 * 7).reshape(4, 4, 4, 5, 7)
    values = a - 1j * a
    x = device_put_process_local(values, NamedSharding(mesh, P(*spec)))
    # Non-divisor cap, smaller than a single (q,probe) plane.
    cap = 4 * 27 * x.dtype.itemsize
    monkeypatch.setattr(rf, "_HOST_STAGE_BYTES", cap)
    gathered = []
    original = rf.gather_to_host

    def gather(block):
        assert block.nbytes <= cap
        assert block.sharding.is_equivalent_to(x.sharding, x.ndim)
        gathered.append(block)
        return original(block)

    monkeypatch.setattr(rf, "gather_to_host", gather)
    np.testing.assert_array_equal(rf._on_this_process(x, mesh), values)
    assert len(gathered) > 1 and all(block.is_deleted() for block in gathered)
    assert not x.is_deleted()

    def fail(*_):
        raise MemoryError("failed strip copy")

    monkeypatch.setattr(rf, "_parallel_copy_2d", fail)
    with pytest.raises(RuntimeError, match="failed strip copy"):
        rf._on_this_process(x, mesh)
    assert gathered[-1].is_deleted() and not x.is_deleted()
