"""GATE bse_band_count: a band count above what the ISDF tensor file holds is refused, not cut."""
import pytest

pytest.importorskip("jax")

from bse.bse_loading import require_band_counts  # noqa: E402


def test_counts_within_the_file_pass_unchanged():
    assert require_band_counts(4, 6, 8, 20) == (4, 6)
    assert require_band_counts(8, 12, 8, 20) == (8, 12)


def test_none_takes_every_band_on_that_side():
    assert require_band_counts(None, None, 8, 20) == (8, 12)
    assert require_band_counts(2, None, 8, 20) == (2, 12)


@pytest.mark.parametrize("n_val,n_cond", [(9, 4), (4, 13), (10**9, 10**9)])
def test_counts_above_the_file_are_refused(n_val, n_cond):
    with pytest.raises(ValueError, match="GATE bse_band_count") as exc:
        require_band_counts(n_val, n_cond, 8, 20)
    msg = str(exc.value)
    assert f"got {n_val} valence and {n_cond} conduction" in msg
    assert "holds 20 bands with 8 occupied" in msg
    assert "at most 8 valence and 12 conduction" in msg


def test_loader_calls_the_gate_and_no_min_cut_is_left():
    import inspect
    from bse import bse_loading
    src = inspect.getsource(bse_loading.load_bse_data_from_restart_sharded)
    assert "require_band_counts(" in src
    assert "min(n_val" not in src and "min(n_cond" not in src
