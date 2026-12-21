"""CP6 regression: writer-thread startup failure must be LOGGED, already-queued
writes must fail with the startup error rather than park forever, and new
writes must be refused. (Audit: docs/audit/2026-12-16-context-assembly-findings.md, CP6.)"""
import asyncio
import sqlite3
import threading

import pytest

from agent_core.capture import store as store_mod
from agent_core.capture.store import CaptureStore, CaptureRecord


@pytest.mark.asyncio
async def test_writer_startup_failure_is_logged_and_fails_queued_writes(tmp_path, monkeypatch, caplog):
    real_connect = sqlite3.connect

    def connect_off_thread(*args, **kwargs):
        # The main-thread connect (open()) is real; only the writer thread's
        # connect fails -- exactly the audited failure site (store.py _writer_loop).
        if threading.current_thread() is not threading.main_thread():
            raise sqlite3.OperationalError("forced writer startup failure")
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(store_mod.sqlite3, "connect", connect_off_thread)

    store = CaptureStore.open(tmp_path / "cap.db")
    rec = CaptureRecord(worker="w", tool="t", session_id=None, launch_ts=0.0,
                        summary="s", body="small", rows=1, addrs=[])
    ref = await store.write(rec)

    # wait_for guards against the old hang: without the fix this parks forever.
    with pytest.raises(sqlite3.OperationalError):
        await asyncio.wait_for(store.get(ref), timeout=5.0)
    assert "failed to start" in caplog.text

    store._writer_thread.join(timeout=2.0)  # make thread-death deterministic
    with pytest.raises(RuntimeError):
        await store.write(rec)  # is_alive() refusal path

    store.close()
