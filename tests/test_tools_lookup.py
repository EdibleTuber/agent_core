"""lookup_name, outline, and the client calls behind them."""
import json
from types import SimpleNamespace

import httpx
import pytest

from agent_core.retrieval import RetrievalClient
from agent_core.tools._framework import LookupName, Outline

PLACE = {"id": "sources/a", "heading": "H", "line": 3, "text": "gone: x", "more_lines": []}


def _client(handler):
    client = RetrievalClient("http://server", "vault", token="t")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


async def _run(tool, args, handler):
    ctx = SimpleNamespace(agent=SimpleNamespace(retrieval=_client(handler)))
    return json.loads(await tool().run(args, ctx))


async def test_lookup_name_gives_paths_and_leaves_out_empty_groups():
    sent = []

    def handler(request):
        sent.append((request.url.path, json.loads(request.content)))
        used = {**PLACE, "more_lines": list(range(50))}
        return httpx.Response(200, json={
            "name": "x", "counts": {"changed": 1, "used": 9},
            "changed": [PLACE], "documented": [], "used": [used], "mentioned": []})

    r = await _run(LookupName, {"name": " x ", "max_results": 99}, handler)
    assert sent == [("/collections/vault/lookup", {"name": "x", "limit": 20})]
    assert r["changed"] == [{"path": "sources/a.md", "line": 3, "heading": "H", "text": "gone: x"}]
    assert len(r["used"][0]["more_lines"]) == 20
    assert r["counts"]["used"] == 9 and "documented" not in r


async def test_outline_shows_one_line_per_section():
    def handler(request):
        assert request.url.raw_path == b"/collections/vault/outline/notes/a%20%23b"
        return httpx.Response(200, json={"total_lines": 900, "sections": [
            {"level": 2, "heading": "Module", "lines": [n, n + 1]} for n in range(1, 251)]})

    r = await _run(Outline, {"path": "notes/a #b.md"}, handler)
    assert r["sections"][0] == "1-2 ## Module" and r["total_lines"] == 900
    assert len(r["sections"]) + r["not_shown"] == 250


@pytest.mark.parametrize("tool,args", [(LookupName, {"name": "x"}), (Outline, {"path": "a.md"})])
async def test_an_older_server_is_told_apart_from_a_missing_file(tool, args):
    old = await _run(tool, args, lambda r: httpx.Response(404, json={"detail": "Not Found"}))
    assert old["status"] == "error" and "too old" in old["reason"]
    gone = await _run(tool, args, lambda r: httpx.Response(404, json={"error": "not found"}))
    assert gone["status"] == "error" and "too old" not in gone["reason"]


@pytest.mark.parametrize("tool,args", [
    (LookupName, {}), (LookupName, {"name": "x", "max_results": "many"}),
    (Outline, {}), (Outline, {"path": "../etc/passwd"}), (Outline, {"path": "/etc/passwd"}),
])
async def test_bad_arguments_never_reach_the_server(tool, args):
    def handler(request):
        raise AssertionError("called the server")

    assert (await _run(tool, args, handler))["status"] == "error"
