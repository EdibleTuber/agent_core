"""CaptureStore.confirm: writer-thread-routed confirmation (compaction spec §3.4)."""
import asyncio
from pathlib import Path

from agent_core.capture.store import CaptureRecord, CaptureStore


def _record(body="hello"):
    return CaptureRecord(worker="w", tool="t", session_id=None, launch_ts=0.0,
                         summary="s", body=body, rows=0, addrs=[])


def test_confirm_true_after_write(tmp_path):
    store = CaptureStore.open(tmp_path / "capture.db")
    async def drive():
        ref = await store.write(_record())
        assert await store.confirm(ref) is True
    asyncio.run(drive())
    store.close()


def test_confirm_false_for_unknown_ref(tmp_path):
    store = CaptureStore.open(tmp_path / "capture.db")
    async def drive():
        assert await store.confirm("0000000000000000") is False
    asyncio.run(drive())
    store.close()


def test_confirm_memory_store():
    store = CaptureStore.open_memory()
    async def drive():
        ref = await store.write(_record())
        assert await store.confirm(ref) is True
        assert await store.confirm("nope") is False
    asyncio.run(drive())
    store.close()


def test_confirm_true_even_when_blob_unreadable(tmp_path):
    """Proof confirm() never reads blobs: with the spilled blob unreadable,
    get() would raise but confirm() still reports committed existence."""
    store = CaptureStore.open(tmp_path / "capture.db")
    async def drive():
        ref = await store.write(_record(body="x" * 70_000))  # > 65536 threshold -> spilled
        row = await store.get(ref)
        blob = Path(row["blob_ref"])
        assert blob.exists()
        blob.chmod(0o000)
        assert await store.confirm(ref) is True
        return blob
    blob = asyncio.run(drive())
    blob.chmod(0o600)
    store.close()


def test_confirm_raises_on_closed_store(tmp_path):
    store = CaptureStore.open(tmp_path / "capture.db")
    store.close()
    async def drive():
        try:
            await store.confirm("whatever")
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected RuntimeError on dead writer thread")
    asyncio.run(drive())


def test_queued_confirm_fails_on_writer_startup_failure(tmp_path, monkeypatch, caplog):
    """Mirror tests/capture/test_cp6_writer_startup.py's startup-failure injection
    (READ that file first and reuse its technique), but enqueue a confirm() after
    injecting the failure: assert the awaiting confirm raises the startup exception
    (does not hang) and the startup failure is logged."""
    import sqlite3
    import threading

    import pytest

    from agent_core.capture import store as store_mod

    real_connect = sqlite3.connect

    def connect_off_thread(*args, **kwargs):
        # The main-thread connect (open()) is real; only the writer thread's
        # connect fails -- exactly the audited failure site (store.py _writer_loop).
        if threading.current_thread() is not threading.main_thread():
            raise sqlite3.OperationalError("forced writer startup failure")
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(store_mod.sqlite3, "connect", connect_off_thread)

    store = CaptureStore.open(tmp_path / "capture.db")

    async def drive():
        # wait_for guards against the old hang: without the fix this parks forever.
        with pytest.raises(sqlite3.OperationalError):
            await asyncio.wait_for(store.confirm("0000000000000000"), timeout=5.0)

    asyncio.run(drive())
    assert "failed to start" in caplog.text

    store._writer_thread.join(timeout=2.0)  # make thread-death deterministic
    store.close()
