"""In-memory conversation history with optional JSONL persistence.

Maintains a rolling in-memory window of messages. With a compactor wired, the
window is bounded by tokens (agent_core.compaction). Without one it is truncated
to `history_depth` messages.
When `history_path` is set, every message is also appended to a JSONL file on
disk, enabling replay across daemon restarts (see agent_core.channels.ChannelStore).
The in-memory window is bounded; the on-disk log grows unbounded.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Conversation:
    history_depth: int
    history_path: Path | None = None
    overrides: dict[str, Any] = field(default_factory=dict)
    compactor: Any | None = None  # wired CompactionRunner (compaction spec §3); None = legacy behavior, byte-identical
    _messages: list[dict] = field(default_factory=list)

    @property
    def messages(self) -> list[dict]:
        return list(self._messages)

    def _append_to_history_file(self, message: dict) -> None:
        """Append a single message to the history JSONL file, if configured.

        Owner-only, mirroring the shipped contract in workers/audit.py: mode= AND
        chmod (mode= cannot fix an already-existing dir that exist_ok=True accepts),
        and os.open so a new file is never briefly group-writable between creation
        and a chmod.
        """
        if self.history_path is None:
            return
        self.history_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.history_path.parent.chmod(0o700)
        fd = os.open(
            self.history_path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o600,
        )
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            os.fchmod(f.fileno(), 0o600)  # repairs a file an older version left loose
            f.write(json.dumps(message, ensure_ascii=False) + "\n")

    def add_user(self, text: str) -> None:
        message = {"role": "user", "content": text}
        self._messages.append(message)
        self._append_to_history_file(message)
        self._truncate()

    def add_assistant(self, text: str) -> None:
        message = {"role": "assistant", "content": text}
        self._messages.append(message)
        self._append_to_history_file(message)
        self._truncate()

    def add_assistant_tool_calls(
        self, tool_calls: list[dict], text: str | None = None,
    ) -> None:
        """Record an assistant message that contains tool calls, with the text
        the model sent alongside them, if any. Blank text is saved as None."""
        message = {
            "role": "assistant",
            "content": text if text and text.strip() else None,
            "tool_calls": tool_calls,
        }
        self._messages.append(message)
        self._append_to_history_file(message)
        self._truncate()

    def add_tool_result(self, tool_call_id: str, content: str) -> None:
        """Record a tool result message."""
        message = {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
        }
        self._messages.append(message)
        self._append_to_history_file(message)
        self._truncate()

    def get_messages_for_api(self, system_prompt: str) -> list[dict]:
        """Return message list for the inference API: system + history.

        With a compactor wired (ChannelStore compaction_factory), budget
        enforcement runs here — the sync, await-free choke point of the
        compaction spec (§4): it estimates/plans/evicts and schedules I/O.
        With compactor=None this method is byte-identical to pre-compaction.
        """
        if self.compactor is None:
            return [{"role": "system", "content": system_prompt}] + self.messages
        return self.compactor.assemble(self, system_prompt)

    def clear(self) -> None:
        """Reset the conversation: empty the in-memory window AND truncate the
        on-disk log, so a cleared conversation does not resurrect via replay on
        the next daemon restart. No-op on disk when history_path is unset."""
        self._messages.clear()
        if self.history_path is not None and self.history_path.exists():
            self.history_path.write_text("", encoding="utf-8")
        if self.compactor is not None:
            # Marker symmetry (spec §7): truncate markers only AFTER the history
            # truncation is attempted, so a surviving history never loses its
            # markers while keeping its content; stale markers (the failed-truncate
            # case) are dropped by apply_markers' forward walk, never resurrected.
            self.compactor.clear_markers()

    @staticmethod
    def _is_valid_window_start(message: dict) -> bool:
        """A window may not begin with a message that needs a preceding
        counterpart: a tool result (needs its assistant tool_calls) or an
        assistant message carrying tool_calls (needs its tool results)."""
        if message.get("role") == "tool":
            return False
        if message.get("role") == "assistant" and message.get("tool_calls"):
            return False
        return True

    def _truncate(self) -> None:
        if self.compactor is not None:
            # The token budget bounds the window, in assemble() and on replay.
            # A message count would evict without a notice or a marker, and one
            # tool-heavy turn is enough to push out everything before it.
            return
        if len(self._messages) <= self.history_depth:
            return
        # Start the window at the most recent non-orphan boundary. Prefer the
        # earliest valid start within the last `history_depth` messages (keeps
        # the window near the depth budget). If the whole tail is one unbroken
        # run of tool exchanges — a single turn longer than history_depth — fall
        # back to the nearest valid start *before* the cutoff so the turn stays
        # intact and anchored, rather than draining the window to empty (the
        # amnesia bug). Worst case keep everything; never return [].
        cutoff = len(self._messages) - self.history_depth
        start = next(
            (i for i in range(cutoff, len(self._messages))
             if self._is_valid_window_start(self._messages[i])),
            None,
        )
        if start is None:
            start = next(
                (i for i in range(cutoff - 1, -1, -1)
                 if self._is_valid_window_start(self._messages[i])),
                0,
            )
        self._messages = self._messages[start:]
