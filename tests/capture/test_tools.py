import asyncio
import json
from types import SimpleNamespace

import pytest
from agent_core.capture.store import CaptureStore, CaptureRecord
from agent_core.capture.tools import SearchCapture, ReadCapture


class _Agent:
    def __init__(self, store): self.capture_store = store


class _Ctx:
    def __init__(self, agent): self.agent = agent


async def _store_with_row():
    store = CaptureStore.open_memory()
    ref = await store.write(CaptureRecord(worker="frida", tool="read_memory", session_id="s1",
                                          launch_ts=1.0, summary="big", body=json.dumps([{"hex": "abcd"}]),
                                          rows=1, addrs=[]))
    return store, ref


def test_requires_capture_store():
    assert SearchCapture.requires == ("capture_store",)
    assert ReadCapture.requires == ("capture_store",)


@pytest.mark.asyncio
async def test_read_capture_returns_body():
    store, ref = await _store_with_row()
    out = await ReadCapture().run({"ref": ref}, _Ctx(_Agent(store)))
    assert "abcd" in out


@pytest.mark.asyncio
async def test_read_capture_dead_ref_is_sentinel_not_exception():
    store, _ = await _store_with_row()
    out = await ReadCapture().run({"ref": "deadbeef"}, _Ctx(_Agent(store)))
    doc = json.loads(out)
    assert doc["expired"] is True
    assert "search_capture" in doc["hint"]


@pytest.mark.asyncio
async def test_search_capture_recent_mode_on_empty_args():
    store, ref = await _store_with_row()
    out = await SearchCapture().run({}, _Ctx(_Agent(store)))
    doc = json.loads(out)
    assert any(r["ref"] == ref for r in doc["recent"])


@pytest.mark.asyncio
async def test_read_capture_absent_ref_returns_sentinel():
    store, _ = await _store_with_row()
    out = await ReadCapture().run({}, _Ctx(_Agent(store)))
    doc = json.loads(out)
    assert doc["expired"] is True


def test_read_capture_clamps_byte_budget_and_offset(tmp_path):
    store = CaptureStore.open(tmp_path / "c.db")
    ctx = SimpleNamespace(agent=SimpleNamespace(capture_store=store))

    async def drive():
        ref = await store.write(CaptureRecord(worker="w", tool="t", session_id=None,
                                              launch_ts=0.0, summary="s",
                                              body="z" * 20_000, rows=0, addrs=[]))
        await store.confirm(ref)
        out = json.loads(await ReadCapture().run({"ref": ref, "byte_budget": 10**9}, ctx))
        assert len(out["text"]) <= 16_384
        out2 = json.loads(await ReadCapture().run({"ref": ref, "offset": 10**9}, ctx))
        assert out2["text"] == ""
        out3 = json.loads(await ReadCapture().run({"ref": ref, "offset": -5}, ctx))
        assert out3["text"].startswith("z")
        out4 = json.loads(await ReadCapture().run({"ref": ref, "byte_budget": 0}, ctx))
        assert len(out4["text"]) >= 1
    asyncio.run(drive())
    store.close()


def test_search_capture_clamps_limit(tmp_path):
    from types import SimpleNamespace

    class LimitSpy:
        def __init__(self): self.limits = []
        def recent(self, limit): self.limits.append(limit); return []
        def search(self, **kw): self.limits.append(kw["limit"]); return []

    spy = LimitSpy()
    ctx = SimpleNamespace(agent=SimpleNamespace(capture_store=spy))

    async def drive():
        await SearchCapture().run({"text": "q", "limit": 10**9}, ctx)
        await SearchCapture().run({"text": "q", "limit": 0}, ctx)
        await SearchCapture().run({"limit": 10**9}, ctx)   # recent mode
    asyncio.run(drive())
    assert spy.limits[0] == 200
    assert spy.limits[1] == 1
    assert spy.limits[2] == 20   # recent path keeps its own min(…, 20) cap
