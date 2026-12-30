"""A close that runs because of an exception never waits for the other ranks.

One rank of a run raises (out of GPU memory) while the others sit in a device collective.  Its
``finally`` blocks close files, and a close ends in an all-rank agreement: the rank waited there
for peers that never came, and the job idled until its time limit.  Ranks are threads here, on
an in-memory stand-in for JAX's coordination store.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest


class _Store:
    """The five calls of the coordination client the host exchange uses."""

    def __init__(self):
        self.data, self.cond = {}, threading.Condition()

    def key_value_set_bytes(self, key, value, allow_overwrite=False):
        with self.cond:
            if key in self.data and not allow_overwrite:
                raise RuntimeError(f"ALREADY_EXISTS: {key}")
            self.data[key] = bytes(value)
            self.cond.notify_all()

    def key_value_increment(self, key, amount):
        with self.cond:
            self.data[key] = self.data.get(key, 0) + amount
            return self.data[key]

    def blocking_key_value_get_bytes(self, key, timeout_ms):
        with self.cond:
            if not self.cond.wait_for(lambda: key in self.data, timeout=timeout_ms / 1e3):
                raise RuntimeError(f"DEADLINE_EXCEEDED: {key}")
            return self.data[key]

    def key_value_dir_get_bytes(self, prefix):
        with self.cond:
            return [(k, v) for k, v in self.data.items() if k.startswith(prefix + "/")]

    def key_value_delete(self, prefix):
        with self.cond:
            for key in [k for k in self.data if k == prefix or k.startswith(prefix + "/")]:
                del self.data[key]


@pytest.fixture
def ranks(monkeypatch):
    """``run({rank: function}, n)``: the functions as ranks of an ``n``-process run, each result
    ``(seconds, value or exception)``; a rank still busy after 5 s is reported as None."""
    import jax
    from jax._src.distributed import global_state
    from common import collectives
    me, world = threading.local(), {}
    monkeypatch.setattr(jax, "process_index", lambda *_a: me.rank)
    monkeypatch.setattr(jax, "process_count", lambda *_a: world["n"])
    monkeypatch.setattr(collectives, "process_rank", lambda: me.rank)
    monkeypatch.setattr(collectives, "process_count", lambda: world["n"])
    monkeypatch.setattr(collectives, "_host_mpi_comm", lambda *_a: None)
    monkeypatch.setattr(collectives, "_io_control_key", lambda path, stage: f"t/{path}/{stage}")

    def run(functions, n):
        world["n"], results = n, {}
        monkeypatch.setattr(global_state, "client", _Store())

        def one(rank, function):
            me.rank, start = rank, time.monotonic()
            try:
                value = function()
            except BaseException as exc:  # noqa: BLE001
                value = exc
            results[rank] = time.monotonic() - start, value
        threads = [threading.Thread(target=one, args=item, daemon=True) for item in functions.items()]
        [t.start() for t in threads]
        [t.join(timeout=5) for t in threads]
        return {rank: results.get(rank) for rank in functions}
    return run


class OutOfMemory(RuntimeError):
    pass


def _guard():
    from file_io._collective_io_guard import CollectiveIOGuard
    guard = CollectiveIOGuard()
    guard._init_io_guard(io_path="wfn", io_stage_prefix="read")
    return guard


def _closes_in_finally():
    guard = _guard()
    try:
        raise OutOfMemory("7138082248 bytes")
    finally:
        guard.close()                            # as gw_jax closes the wavefunctions: not told why


def _with_block():
    with _guard():
        raise OutOfMemory("7138082248 bytes")


@pytest.mark.parametrize("failing", [0, 2])
@pytest.mark.parametrize("body", [_closes_in_finally, _with_block])
def test_the_original_error_leaves_at_once_when_the_peers_never_come(ranks, body, failing):
    done = ranks({failing: body}, 4)[failing]
    assert done is not None, "the failing rank still waits for its peers"
    seconds, error = done
    assert isinstance(error, OutOfMemory) and seconds < 2


@pytest.mark.parametrize("failing", [0, 2])
def test_peers_that_do_come_hear_of_the_error_and_nobody_hangs(ranks, failing):
    def healthy():
        time.sleep(0.2)                          # the failing rank is long gone
        _guard().close()
    done = ranks({r: _with_block if r == failing else healthy for r in range(4)}, 4)
    assert isinstance(done.pop(failing)[1], OutOfMemory)
    for _, error in done.values():
        assert isinstance(error, RuntimeError) and f"failing rank={failing}" in str(error)
        assert "OutOfMemory: 7138082248 bytes" in str(error)


def test_an_io_error_beside_the_exception_is_the_one_the_peers_hear_of(ranks):
    def both():
        with _guard() as guard:
            guard.record_io_error(OSError("disk full"))
            raise OutOfMemory()

    def healthy():
        _guard().close()
    done = ranks({0: healthy, 1: both}, 2)
    assert isinstance(done[1][1], OutOfMemory)
    assert "failing rank=1; OSError: disk full" in str(done[0][1])


def test_normal_closes_keep_their_agreement(ranks):
    """Every rank waits for the slowest, and one rank's I/O error is raised on all."""
    def close(delay, error=None):
        def run():
            guard = _guard()
            time.sleep(delay)
            if error is not None:
                guard.record_io_error(error)
            guard.close()
        return run
    done = ranks({0: close(0), 1: close(0), 2: close(0.5)}, 3)
    assert all(value is None for _, value in done.values())
    assert min(seconds for seconds, _ in done.values()) > 0.4
    done = ranks({0: close(0), 1: close(0.1, OSError("disk full")), 2: close(0)}, 3)
    assert all("failing rank=1; OSError: disk full" in str(error) for _, error in done.values())


def test_a_fallback_inside_an_except_block_still_waits(ranks):
    """There the error is handled, on every rank: the agreement is also the fallback's barrier."""
    from common.collectives import agree_io_error

    def fallback(delay, error=None):
        def run():
            try:
                raise KeyError("no fast route")
            except KeyError:
                time.sleep(delay)
                agree_io_error(error, path="p", stage="direct")
                with _guard():
                    time.sleep(delay)
        return run
    done = ranks({0: fallback(0), 1: fallback(0), 2: fallback(0.4)}, 3)
    assert all(value is None for _, value in done.values())
    assert min(seconds for seconds, _ in done.values()) > 0.7
    done = ranks({0: fallback(0), 1: fallback(0.1, OSError("disk full")), 2: fallback(0)}, 3)
    assert all("failing rank=1; OSError: disk full" in str(error) for _, error in done.values())


def test_a_stream_closed_while_unwinding_is_not_committed(monkeypatch):
    """Its commit is a barrier and a transaction of all ranks, after the close itself."""
    from file_io import _slab_io_contig as contig
    committed = []
    monkeypatch.setattr(contig, "_fsync_and_commit", committed.append)
    monkeypatch.setattr(contig.SlabRowStream, "_drain_io_workers", lambda self: None)
    monkeypatch.setattr(contig.SlabRowStream, "_release_io_resources", lambda self: None)

    def stream():
        rows = object.__new__(contig.SlabRowStream)
        rows._init_io_guard(io_path="z.h5", io_stage_prefix="rows")
        rows.__dict__.update(_path="z.h5", _write=True, _stop=False)
        return rows
    stream().close()
    assert committed == ["z.h5"]
    rows = stream()
    with pytest.raises(OutOfMemory):
        try:
            raise OutOfMemory()
        finally:
            rows.close()
    assert committed == ["z.h5"]


def test_only_an_exception_younger_than_the_handle_counts():
    from common.collectives import exception_mark, exception_since
    assert exception_mark() is None and exception_since(None) is None
    try:
        raise KeyError("no fast route")
    except KeyError as fallback:
        mark = exception_mark()                  # opened and closed inside the fallback: normal
        assert exception_since(mark) is None and exception_since(None) is fallback
        try:
            raise OutOfMemory()
        except OutOfMemory as error:
            assert exception_since(mark) is error


@pytest.mark.parametrize("told", [True, False])
@pytest.mark.parametrize("alone", [True, False])
def test_an_open_hdf5_file_is_closed_collectively_only_if_all_ranks_unwind(ranks, told, alone):
    """H5Fclose and the queued transfers need every rank, so no message helps where one is alone.
    An error all ranks raise may be handled further up (a checkpoint that cannot be written)."""
    from contextlib import nullcontext
    from common.collectives import exception_mark
    from file_io import _slab_io_ffi as ffi
    from file_io.slab_io import SlabIO
    collective = []

    def unwind():
        backend = object.__new__(ffi._FfiBackend)
        backend.__dict__.update(
            fh=7, path="w.h5", mode="w", _context_error=None, _timing_enabled=False,
            _drain_pending=lambda: 0, _close_file=lambda *_a, **_k: collective.append("H5Fclose"),
            _deferred_attrs=[], _deferred_ds_attrs=[],
            _dispatcher=SimpleNamespace(pending=0, error=None, close=lambda: None))
        io = object.__new__(SlabIO)
        io.__dict__.update(
            path="w.h5", mode="w", _closed=False, _context_error=None, _backend=backend, _backend_open=True,
            _contig_prefetchers=[], _contig_writer=None, _stack="ffi", _commit_on_close=True,
            _handle=lambda: 7, _exception_at_open=exception_mark(),
            _timing=SimpleNamespace(measure=lambda *_a: nullcontext(), finish=lambda *_a: None))
        try:
            raise OutOfMemory()
        except OutOfMemory as exc:
            io.__exit__(type(exc), exc, None) if told else io.close()
            assert backend.fh == 0
            raise
    done = ranks({2: unwind} if alone else {r: unwind for r in range(3)}, 3)
    assert all(result is not None and isinstance(result[1], OutOfMemory) for result in done.values())
    assert collective == ([] if alone else ["H5Fclose"] * 3)
