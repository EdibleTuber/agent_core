"""Tests for ChannelStore — per-channel Conversation container with persistence."""
import asyncio
import json
import pytest
from pathlib import Path
from types import SimpleNamespace
from agent_core.channels import ChannelStore, validate_channel_id
from agent_core.compaction import (
    CompactionRunner, CompactionMarker, append_marker, message_hash, estimate_messages,
)
from agent_core.config import BaseConfig


def test_validate_channel_id_accepts_alphanumeric():
    assert validate_channel_id("abc123") is True
    assert validate_channel_id("ABC-123") is True
    assert validate_channel_id("cli-default") is True
    assert validate_channel_id("1234567890") is True  # Discord snowflake


def test_validate_channel_id_rejects_path_traversal():
    assert validate_channel_id("../etc") is False
    assert validate_channel_id("/absolute") is False
    assert validate_channel_id("a/b") is False
    assert validate_channel_id("") is False
    assert validate_channel_id("has space") is False
    assert validate_channel_id("has.dot") is False


@pytest.mark.asyncio
async def test_get_or_create_creates_directory(tmp_path):
    store = ChannelStore(vault_path=tmp_path, agent_name="testagent", history_depth=10)
    conv = await store.get_or_create("C1")
    assert (tmp_path / "_channels" / "testagent" / "C1").is_dir()
    assert conv.messages == []


@pytest.mark.asyncio
async def test_get_or_create_caches_instance(tmp_path):
    store = ChannelStore(vault_path=tmp_path, agent_name="testagent", history_depth=10)
    conv1 = await store.get_or_create("C1")
    conv2 = await store.get_or_create("C1")
    assert conv1 is conv2


@pytest.mark.asyncio
async def test_get_or_create_replays_existing_history(tmp_path):
    channel_dir = tmp_path / "_channels" / "testagent" / "C1"
    channel_dir.mkdir(parents=True)
    history_path = channel_dir / "history.jsonl"
    history_path.write_text(
        '{"role": "user", "content": "hi"}\n'
        '{"role": "assistant", "content": "hello"}\n'
    )

    store = ChannelStore(vault_path=tmp_path, agent_name="testagent", history_depth=10)
    conv = await store.get_or_create("C1")

    assert len(conv.messages) == 2
    assert conv.messages[0] == {"role": "user", "content": "hi"}
    assert conv.messages[1] == {"role": "assistant", "content": "hello"}


@pytest.mark.asyncio
async def test_get_or_create_skips_malformed_lines_with_warning(tmp_path, caplog):
    import logging
    channel_dir = tmp_path / "_channels" / "testagent" / "C1"
    channel_dir.mkdir(parents=True)
    (channel_dir / "history.jsonl").write_text(
        '{"role": "user", "content": "hi"}\n'
        'this is not json\n'
        '{"role": "assistant", "content": "hello"}\n'
    )

    store = ChannelStore(vault_path=tmp_path, agent_name="testagent", history_depth=10)
    with caplog.at_level(logging.WARNING):
        conv = await store.get_or_create("C1")

    assert len(conv.messages) == 2
    assert any("malformed" in rec.message.lower() or "skip" in rec.message.lower()
               for rec in caplog.records)


@pytest.mark.asyncio
async def test_get_or_create_renames_unreadable_history(tmp_path, monkeypatch):
    """If the history file can't even be opened, rename it and start fresh."""
    channel_dir = tmp_path / "_channels" / "testagent" / "C1"
    channel_dir.mkdir(parents=True)
    history_path = channel_dir / "history.jsonl"
    history_path.write_text('{"role": "user", "content": "hi"}')

    real_open = Path.open
    def patched_open(self, *args, **kwargs):
        if self == history_path and "r" in (args[0] if args else kwargs.get("mode", "r")):
            raise OSError("simulated read failure")
        return real_open(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", patched_open)

    store = ChannelStore(vault_path=tmp_path, agent_name="testagent", history_depth=10)
    conv = await store.get_or_create("C1")

    assert not history_path.exists()
    corrupt_files = list(channel_dir.glob("history.jsonl.corrupt-*"))
    assert len(corrupt_files) == 1
    assert conv.messages == []


@pytest.mark.asyncio
async def test_get_or_create_rejects_invalid_channel_id(tmp_path):
    store = ChannelStore(vault_path=tmp_path, agent_name="testagent", history_depth=10)
    with pytest.raises(ValueError, match="invalid channel_id"):
        await store.get_or_create("../etc")


@pytest.mark.asyncio
async def test_conversation_appends_to_history_file(tmp_path):
    """The Conversation returned from get_or_create is wired to persist new messages."""
    store = ChannelStore(vault_path=tmp_path, agent_name="testagent", history_depth=10)
    conv = await store.get_or_create("C1")
    conv.add_user("hello")

    history_path = tmp_path / "_channels" / "testagent" / "C1" / "history.jsonl"
    assert history_path.exists()
    line = history_path.read_text().strip()
    assert json.loads(line) == {"role": "user", "content": "hello"}


@pytest.mark.asyncio
async def test_channel_path_includes_agent_name(tmp_path):
    store = ChannelStore(vault_path=tmp_path, agent_name="myagent", history_depth=10)
    conv = await store.get_or_create("C1")
    expected = tmp_path / "_channels" / "myagent" / "C1" / "history.jsonl"
    conv.add_user("hi")
    assert expected.exists()


# --- Task 10: compaction wiring -------------------------------------------------

def _u(t):
    return {"role": "user", "content": t}


def _a(t):
    return {"role": "assistant", "content": t}


def _factory(cfg=None, store=None):
    def make(channel_id, channel_dir):
        c = cfg or BaseConfig(context_window_tokens=6_000, max_response_tokens=4_096,
                              context_safety_margin_tokens=0)
        agent = SimpleNamespace(tool_executor=SimpleNamespace(schemas=lambda: []))
        return CompactionRunner(config=c, channel_id=channel_id,
                                history_dir=channel_dir, agent=agent,
                                store_provider=lambda: store, summarizer=None)
    return make


def _seed_channel(tmp_path, msgs, marker_file_text=None):
    ch = tmp_path / "_channels" / "t" / "c1"
    ch.mkdir(parents=True, mode=0o700)
    (ch / "history.jsonl").write_text(
        "\n".join(json.dumps(m) for m in msgs) + "\n", encoding="utf-8")
    if marker_file_text is not None:
        (ch / "compactions.jsonl").write_text(marker_file_text, encoding="utf-8")
    return ch


def test_replay_prunes_compacted_ranges_and_rebuilds_notice(tmp_path):
    msgs = [_u("1"), _a("1"), _u("2"), _a("2")]
    marker = CompactionMarker(kind="spill", first_hash=message_hash(msgs[0]),
                              last_hash=message_hash(msgs[1]), count=2, refs=["r1"])
    _seed_channel(tmp_path, msgs, marker.to_line() + "\n")
    store = ChannelStore(vault_path=tmp_path, agent_name="t", history_depth=50,
                         compaction_factory=_factory())
    conv = asyncio.run(store.get_or_create("c1"))
    assert conv._messages == msgs[2:]
    out = conv.get_messages_for_api("SYS")
    assert "capture refs: r1" in out[1]["content"]


def test_replay_skips_non_object_history_lines_ca7(tmp_path):
    ch = tmp_path / "_channels" / "t" / "c1"
    ch.mkdir(parents=True, mode=0o700)
    (ch / "history.jsonl").write_text('"bare string"\n' + json.dumps(_u("ok")) + "\n",
                                      encoding="utf-8")
    store = ChannelStore(vault_path=tmp_path, agent_name="t", history_depth=50)
    conv = asyncio.run(store.get_or_create("c1"))
    assert conv._messages == [_u("ok")]


def test_replay_budget_truncation_bounds_window(tmp_path):
    msgs = [_u("m" * 3_000) for _ in range(12)]
    _seed_channel(tmp_path, msgs)
    store = ChannelStore(vault_path=tmp_path, agent_name="t", history_depth=50,
                         compaction_factory=_factory())
    conv = asyncio.run(store.get_or_create("c1"))
    assert 0 < len(conv._messages) < 12
    assert estimate_messages(conv._messages) <= 1_904


def test_clear_truncates_marker_file_alongside_history(tmp_path):
    msgs = [_u("1"), _a("1"), _u("2"), _a("2")]
    marker = CompactionMarker(kind="spill", first_hash=message_hash(msgs[0]),
                              last_hash=message_hash(msgs[1]), count=2, refs=["r1"])
    _seed_channel(tmp_path, msgs, marker.to_line() + "\n")
    store = ChannelStore(vault_path=tmp_path, agent_name="t", history_depth=50,
                         compaction_factory=_factory())
    conv = asyncio.run(store.get_or_create("c1"))
    conv.clear()
    ch = tmp_path / "_channels" / "t" / "c1"
    assert (ch / "history.jsonl").read_text(encoding="utf-8") == ""
    assert (ch / "compactions.jsonl").read_text(encoding="utf-8") == ""
    assert conv.compactor.confirmed() == []


def test_compactor_for_lookup(tmp_path):
    store = ChannelStore(vault_path=tmp_path, agent_name="t", history_depth=50,
                         compaction_factory=_factory())
    conv = asyncio.run(store.get_or_create("c1"))
    assert store.compactor_for("c1") is conv.compactor
    assert store.compactor_for("uncached") is None
    plain = ChannelStore(vault_path=tmp_path, agent_name="t", history_depth=50)
    conv2 = asyncio.run(plain.get_or_create("c2"))
    assert plain.compactor_for("c2") is None
