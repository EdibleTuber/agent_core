"""Permissions (0o700 dirs / 0o600 files) for conversation history, channels, scratchpad."""
import asyncio
import os
from pathlib import Path

import pytest

from agent_core.channels import ChannelStore
from agent_core.conversation import Conversation
from agent_core.scratchpad import Scratchpad


@pytest.fixture
def umask_002():
    old = os.umask(0o002)
    try:
        yield
    finally:
        os.umask(old)


@pytest.mark.asyncio
async def test_conversation_history_file_owner_only(tmp_path, umask_002):
    history_path = tmp_path / "history.jsonl"
    conv = Conversation(history_depth=10, history_path=history_path)
    conv.add_user("hi")
    conv.add_assistant("hello")

    assert history_path.stat().st_mode & 0o777 == 0o600
    assert history_path.parent.stat().st_mode & 0o777 == 0o700


@pytest.mark.asyncio
async def test_channel_store_dirs_and_history_owner_only(tmp_path, umask_002):
    store = ChannelStore(vault_path=tmp_path, agent_name="testagent", history_depth=10)
    conv = await store.get_or_create("chan-a")
    conv.add_user("hi")

    channels_dir = tmp_path / "_channels"
    agent_dir = channels_dir / "testagent"
    channel_dir = agent_dir / "chan-a"
    history_path = channel_dir / "history.jsonl"
    assert channels_dir.stat().st_mode & 0o777 == 0o700
    assert agent_dir.stat().st_mode & 0o777 == 0o700
    assert channel_dir.stat().st_mode & 0o777 == 0o700
    assert history_path.stat().st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_channel_store_repairs_preexisting_loose_dir_and_history(tmp_path, umask_002):
    channel_dir = tmp_path / "_channels" / "testagent" / "chan-a"
    channel_dir.mkdir(parents=True)
    history_path = channel_dir / "history.jsonl"
    history_path.write_text("{}\n", encoding="utf-8")
    channel_dir.chmod(0o775)
    history_path.chmod(0o664)

    store = ChannelStore(vault_path=tmp_path, agent_name="testagent", history_depth=10)
    await store.get_or_create("chan-a")

    assert channel_dir.stat().st_mode & 0o777 == 0o700
    assert history_path.stat().st_mode & 0o777 == 0o600


def test_scratchpad_file_and_parent_dir_owner_only(tmp_path, umask_002):
    sp = Scratchpad(
        vault_path=tmp_path,
        agent_name="testagent",
        channel_id="C1",
        max_bytes=1024,
    )
    sp.write("x")

    path = tmp_path / "_channels" / "testagent" / "C1" / "scratch.md"
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700


def test_scratchpad_repairs_preexisting_loose_file(tmp_path, umask_002):
    sp = Scratchpad(
        vault_path=tmp_path,
        agent_name="testagent",
        channel_id="C1",
        max_bytes=1024,
    )
    sp.write("x")
    path = tmp_path / "_channels" / "testagent" / "C1" / "scratch.md"
    path.chmod(0o664)

    sp.write("y")

    assert path.stat().st_mode & 0o777 == 0o600
