"""CP6 regression: writer-thread startup failure must be LOGGED, already-queued
writes must fail with the startup error rather than park forever, and new
writes must be refused. (Audit: docs/audit/2026-12-16-context-assembly-findings.md, CP6.)"""
import asyncio
import sqlite3
import threading

import pytest

from agent_core.capture import store as store_mod
from agent_core.capture.store import CaptureStore, CaptureRecord


def _fail_writer_connect(monkeypatch, gate=None):
    """Make only the writer thread's connect fail. With a gate, it fails once
    the gate is set, so a test can queue work before the failure."""
    real_connect = sqlite3.connect

    def connect(*args, **kwargs):
        # The main-thread connect (open()) is real; only the writer thread's
        # connect fails -- exactly the audited failure site (store.py _writer_loop).
        if threading.current_thread() is not threading.main_thread():
            if gate is not None:
                gate.wait(timeout=5.0)
            raise sqlite3.OperationalError("forced writer startup failure")
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(store_mod.sqlite3, "connect", connect)


def _record():
    return CaptureRecord(worker="w", tool="t", session_id=None, launch_ts=0.0,
                         summary="s", body="small", rows=1, addrs=[])


async def _start_waiting(coro):
    """Run coro as a task until it is waiting on the writer thread."""
    task = asyncio.create_task(coro)
    await asyncio.sleep(0)
    assert not task.done()
    return task


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["write", "confirm"])
async def test_writer_startup_failure_is_logged_and_fails_queued_requests(
        tmp_path, monkeypatch, caplog, kind):
    gate = threading.Event()
    _fail_writer_connect(monkeypatch, gate)
    store = CaptureStore.open(tmp_path / "cap.db")
    if kind == "write":
        ref = await store.write(_record())
        waiting = await _start_waiting(store.get(ref))
    else:
        waiting = await _start_waiting(store.confirm("0" * 16))

    gate.set()
    # wait_for guards against the old hang: without the fix this parks forever.
    with pytest.raises(sqlite3.OperationalError):
        await asyncio.wait_for(waiting, timeout=5.0)
    assert "failed to start" in caplog.text

    store._writer_thread.join(timeout=2.0)  # make thread-death deterministic
    with pytest.raises(RuntimeError):
        await store.write(_record())
    store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["write", "confirm"])
async def test_request_after_startup_failure_is_refused_while_thread_is_still_alive(
        tmp_path, monkeypatch, kind):
    """The writer fails its queued requests and then exits. A request arriving
    between those two steps must be refused, because nothing will answer it."""
    failed, may_exit = threading.Event(), threading.Event()
    real_loop = CaptureStore._writer_loop

    def loop_then_linger(self):
        real_loop(self)
        failed.set()
        may_exit.wait(timeout=5.0)

    monkeypatch.setattr(CaptureStore, "_writer_loop", loop_then_linger)
    _fail_writer_connect(monkeypatch)
    store = CaptureStore.open(tmp_path / "cap.db")
    try:
        assert failed.wait(timeout=2.0)
        assert store._writer_thread.is_alive()
        request = store.write(_record()) if kind == "write" else store.confirm("0" * 16)
        with pytest.raises(RuntimeError, match="not running"):
            await asyncio.wait_for(request, timeout=1.0)
    finally:
        may_exit.set()
        store.close()


@pytest.mark.asyncio
async def test_write_after_close_is_refused_when_the_writer_is_slow_to_stop(
        tmp_path, monkeypatch):
    """close() gives up waiting after 5s. A later write would land behind the
    shutdown marker, where the writer never reads it."""
    release = threading.Event()
    store = CaptureStore.open(tmp_path / "cap.db",
                              _pre_write_hook=lambda: release.wait(timeout=5.0))
    thread = store._writer_thread
    real_join = thread.join
    await store.write(_record())
    monkeypatch.setattr(thread, "join", lambda timeout=None: None)  # skip the 5s wait
    try:
        store.close()
        assert thread.is_alive()
        with pytest.raises(RuntimeError, match="not running"):
            await store.write(_record())
    finally:
        release.set()
        real_join(timeout=5.0)
