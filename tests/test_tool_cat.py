"""Tests for the cat shell tool."""
from dataclasses import dataclass
from pathlib import Path

import pytest

from agent_core.tools._shell import Cat, Head, ReadLines, Tail


@dataclass
class _Config:
    vault_path: Path


class _Agent:
    def __init__(self, vault_path):
        self.config = _Config(vault_path)


def _ctx(agent):
    class _C:
        pass
    c = _C()
    c.agent = agent
    return c


async def test_cat_returns_file_contents(tmp_path):
    (tmp_path / "x.md").write_text("hello world\n\nbye\n")
    agent = _Agent(tmp_path)
    result = await Cat().run({"path": "x.md"}, _ctx(agent))
    assert result.splitlines() == ["1: hello world", "2: ", "3: bye"]


async def test_reading_tools_agree_on_the_line_numbers(tmp_path):
    (tmp_path / "x.md").write_text("".join(f"text {i}\n" for i in range(30)))
    ctx = _ctx(_Agent(tmp_path))
    whole = (await Cat().run({"path": "x.md"}, ctx)).splitlines()
    assert (await Head().run({"path": "x.md", "lines": 4}, ctx)).splitlines() == whole[:4]
    assert (await Tail().run({"path": "x.md", "lines": 4}, ctx)).splitlines() == whole[-4:]
    assert (await ReadLines().run({"path": "x.md", "start": 9, "end": 12}, ctx)).splitlines() == whole[8:12]


async def test_cat_rejects_path_escape(tmp_path):
    agent = _Agent(tmp_path)
    result = await Cat().run({"path": "../../../etc/passwd"}, _ctx(agent))
    assert "outside vault" in result.lower() or "escape" in result.lower()


async def test_cat_rejects_system_path(tmp_path):
    (tmp_path / "_index.md").write_text("internal")
    agent = _Agent(tmp_path)
    result = await Cat().run({"path": "_index.md"}, _ctx(agent))
    assert "system path" in result.lower()


async def test_cat_missing_file(tmp_path):
    agent = _Agent(tmp_path)
    result = await Cat().run({"path": "nope.md"}, _ctx(agent))
    assert "not found" in result.lower()


async def test_cat_truncates_large_file(tmp_path):
    big = "x" * (40 * 1024)
    (tmp_path / "big.md").write_text(big)
    agent = _Agent(tmp_path)
    result = await Cat().run({"path": "big.md"}, _ctx(agent))
    assert "[output truncated:" in result


async def test_cat_requires_path(tmp_path):
    agent = _Agent(tmp_path)
    result = await Cat().run({}, _ctx(agent))
    assert "path" in result.lower() and "required" in result.lower()


async def test_cat_404_includes_suggestions_when_similar_path_exists(tmp_path):
    """Cat's 404 error gets a 'Did you mean: ...' line when a near-match exists."""
    (tmp_path / "foo.md").write_text("body")
    agent = _Agent(tmp_path)
    result = await Cat().run({"path": "fooo.md"}, _ctx(agent))
    assert "File not found: fooo.md" in result
    assert "Did you mean: " in result
    assert "foo.md" in result


async def test_cat_404_bare_when_no_similar_path(tmp_path):
    """Empty vault: Cat's 404 has no Did-you-mean tail."""
    agent = _Agent(tmp_path)
    result = await Cat().run({"path": "anything.md"}, _ctx(agent))
    assert result == "File not found: anything.md"
