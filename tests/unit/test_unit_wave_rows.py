"""Products of matrices with rows over plane waves: panels, transfers and tiles change no number."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from gw import wave_rows

_ROWS, _FACE = P(("x", "y"), None), P("x", "y")


def _random(rng, shape, dtype):
    x = rng.standard_normal(shape)
    return x + 1j * rng.standard_normal(shape) if dtype is np.complex128 else x


@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("n_panel", [1, 2, 3, 8])
@pytest.mark.parametrize("left, right", [(np.float64, np.float64), (np.complex128, np.complex128),
                                         (np.float64, np.complex128)])
def test_products_with_wave_rows(request, monkeypatch, mesh_name, n_panel, left, right):
    """Both products equal the dense ones for every number of panels, also where the last panel repeats waves."""
    mesh = request.getfixturevalue(mesh_name)
    p, rng = int(mesh.shape["x"]), np.random.default_rng(3)
    n_g, m, n = 53, 3 * p * p, 2 * p * p                            # 53 is prime: no width divides it
    monkeypatch.setattr(wave_rows, "_panels", lambda total, _bytes: (-(-total // n_panel), n_panel))

    def run(fn, spec, *operands):
        put = [jax.device_put(jnp.asarray(x), NamedSharding(mesh, s)) for x, s in operands]
        return np.asarray(jax.jit(shard_map(fn, mesh=mesh, in_specs=tuple(s for _, s in operands), out_specs=spec,
                                            check_vma=False))(*put))

    a, b, face = _random(rng, (m, n_g), left), _random(rng, (n, n_g), right), _random(rng, (m, n), left)
    got = run(lambda x, y: wave_rows.wave_rows_product(x, y, p), _FACE, (a, _ROWS), (b, _ROWS))
    np.testing.assert_allclose(got, a @ b.T, rtol=1e-12, atol=1e-12)
    got = run(lambda s, y: wave_rows.apply_face_to_wave_rows(s, y, p), _ROWS, (face, _FACE), (b, _ROWS))
    np.testing.assert_allclose(got, face @ b, rtol=1e-12, atol=1e-12)
    got = run(lambda s, y: wave_rows.apply_face_to_wave_rows(s, wave_rows.mirrored(y, p), p, already_mirrored=True),
              _ROWS, (face, _FACE), (b, _ROWS))
    np.testing.assert_allclose(got, face @ b, rtol=1e-12, atol=1e-12)
