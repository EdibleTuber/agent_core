"""Token-budgeted context compaction (spec 2026-12-20-context-compaction-design).

Pure decision units (Estimator, CompactionPolicy, marker bookkeeping) plus the
single I/O unit (CompactionRunner). The choke point (Conversation.
get_messages_for_api) stays sync and await-free: over-budget events plan and
evict synchronously, then SCHEDULE the I/O (deferred execution, spec §4).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4
OVERSIZED_FRACTION = 0.25   # a single message over this share of the window is oversized
STUB_PLACEHOLDER = "[oversized tool output compacted — recall with search_capture]"
REF_NOTICE_CAP = 8
MULTIPLIER_CLAMP = (0.5, 2.5)


class ContextOverflowError(Exception):
    """The irreducible request window exceeds context_window_tokens (spec §8).

    Raised from assembly BEFORE sending; names the config keys and the largest
    component; the assembly never returns []."""


def estimate_messages(messages: list[dict]) -> int:
    """chars/4 over serialized role + content + tool_calls (precedent: sanitizer)."""
    chars = 0
    for m in messages:
        chars += len(m.get("role") or "")
        chars += len(str(m.get("content") or ""))
        if m.get("tool_calls"):
            chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    return chars // CHARS_PER_TOKEN


def message_hash(message: dict) -> str:
    """Content hash of a message, stable across replay's line-skipping (CA7)."""
    return hashlib.sha256(
        json.dumps(message, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]


class Estimator:
    """chars/4 with per-channel calibration (spec §3.1). Absent usage (IN3)
    keeps the multiplier at 1.0."""

    def __init__(self) -> None:
        self.multiplier = 1.0
        self.last_request_estimate: int | None = None

    def estimate(self, messages: list[dict]) -> int:
        return int(estimate_messages(messages) * self.multiplier)

    def estimate_text(self, text: str) -> int:
        return int((len(text) // CHARS_PER_TOKEN) * self.multiplier)

    def note_served(self, estimate: int) -> None:
        self.last_request_estimate = estimate

    def note_usage(self, prompt_tokens: int) -> None:
        served = self.last_request_estimate
        if prompt_tokens <= 0 or not served:
            return
        ratio = prompt_tokens / served
        self.multiplier = max(MULTIPLIER_CLAMP[0], min(MULTIPLIER_CLAMP[1], ratio))
        logger.debug("compaction calibration channel multiplier -> %.3f", self.multiplier)


@dataclass
class Action:
    """One compaction action on the window-snapshot range [start, end)."""
    kind: str  # "stub" (in-place bounded stub) | "evict" (oldest batch out of memory)
    start: int
    end: int


class CompactionPolicy:
    """Pure decisions (spec §3.2): which oldest whole-exchange batch (at most
    compaction_batch_turns exchanges) to evict, and which oversized single
    messages get in-place stubs. Q13: boundaries snapped by
    Conversation._is_valid_window_start — tool-call pairs never split."""

    def __init__(self, batch_turns: int) -> None:
        self.batch_turns = max(1, batch_turns)

    @staticmethod
    def _valid_starts(window: list[dict]) -> list[int]:
        from agent_core.conversation import Conversation
        return [i for i, m in enumerate(window)
                if Conversation._is_valid_window_start(m)]

    def next_batch_end(self, window: list[dict], pos: int) -> int | None:
        """Exclusive end of the evictable batch starting at pos; None when no
        split point exists (the remainder is one irreducible exchange). The
        tail exchange at the returned boundary is always left in place."""
        starts = [i for i in self._valid_starts(window) if i > pos]
        if not starts:
            return None
        return starts[min(self.batch_turns - 1, len(starts) - 1)]

    def stub_candidates(self, window: list[dict], budget: int,
                        estimate) -> list[Action]:
        # In-place stubbing applies to TOOL-role dumps only (spec §4's case is a
        # tool dump; stubbing user/assistant text would corrupt conversation
        # semantics). Oversized chat messages are handled by batch eviction.
        limit = int(budget * OVERSIZED_FRACTION)
        return [Action("stub", i, i + 1) for i, m in enumerate(window)
                if m.get("role") == "tool" and estimate([m]) > limit]

    def project(self, window: list[dict], actions: list[Action]) -> list[dict]:
        """Window as it would be sent, with stubs/evictions applied (for
        estimation). Stub copies keep role + pair structure (spec §4)."""
        evicted = [False] * len(window)
        stubbed: set[int] = set()
        for a in actions:
            if a.kind == "evict":
                for i in range(a.start, a.end):
                    evicted[i] = True
            elif a.kind == "stub":
                stubbed.add(a.start)
        out: list[dict] = []
        for i, m in enumerate(window):
            if evicted[i]:
                continue
            if i in stubbed:
                copy = {"role": m.get("role")}
                if m.get("tool_call_id") is not None:
                    copy["tool_call_id"] = m["tool_call_id"]
                if m.get("tool_calls"):
                    copy["tool_calls"] = m["tool_calls"]
                copy["content"] = STUB_PLACEHOLDER
                out.append(copy)
            else:
                out.append(m)
        return out

    def plan(self, window: list[dict], budget: int,
             estimate) -> tuple[list[Action], bool]:
        """(actions, fits): stub oversized singles, then evict the oldest batch
        (repeatedly, if one batch is not enough to fit) until within budget.
        At least the final exchange always survives; pairs never split; if even
        the irreducible window exceeds budget, fits=False (runner raises)."""
        actions = self.stub_candidates(window, budget, estimate)
        while True:
            est = estimate(self.project(window, actions))
            if est <= budget:
                return actions, True
            last_end = max((a.end for a in actions if a.kind == "evict"), default=0)
            end = self.next_batch_end(window, last_end)
            if end is None or end >= len(window):
                return actions, False
            actions.append(Action("evict", last_end, end))


@dataclass
class CompactionMarker:
    kind: str  # "spill" | "summary" | "stub" | "drop"
    first_hash: str
    last_hash: str
    count: int
    refs: list[str] = field(default_factory=list)
    summary_preview: str | None = None

    def to_line(self) -> str:
        return json.dumps({"kind": self.kind, "first_hash": self.first_hash,
                           "last_hash": self.last_hash, "count": self.count,
                           "refs": self.refs, "summary_preview": self.summary_preview},
                          sort_keys=True)

    @staticmethod
    def from_line(line: str) -> "CompactionMarker | None":
        try:
            d = json.loads(line)
            if not isinstance(d, dict):
                raise ValueError("not an object")
            return CompactionMarker(kind=d["kind"], first_hash=d["first_hash"],
                                    last_hash=d["last_hash"], count=int(d["count"]),
                                    refs=list(d.get("refs") or []),
                                    summary_preview=d.get("summary_preview"))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            logger.warning("compaction marker line malformed, skipping (%s): %r",
                           exc, line[:80])
            return None


def load_markers(path: Path) -> list[CompactionMarker]:
    """Marker file is the window-reconstruction payload: restart never needs
    store I/O (spec §7). Malformed lines skip, never brick (CA7 lesson)."""
    if not path.exists():
        return []
    out: list[CompactionMarker] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            m = CompactionMarker.from_line(line)
            if m is not None:
                out.append(m)
    except OSError as exc:
        logger.error("compaction markers unreadable at %s: %s", path, exc)
    return out


def append_marker(path: Path, marker: CompactionMarker) -> None:
    """Owner-only append, X9 pattern (conversation.py:28-47 shape): dir mode= +
    chmod, os.open so the file is never briefly group-writable, fchmod repair."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        os.fchmod(f.fileno(), 0o600)
        f.write(marker.to_line() + "\n")


def truncate_markers(path: Path) -> None:
    if path.exists():
        path.write_text("", encoding="utf-8")


def apply_markers(full_messages: list[dict],
                  markers: list[CompactionMarker]) -> tuple[list[dict], list[CompactionMarker]]:
    """Forward walk over the replayed history (spec §7: hash-keyed ranges, CA7).

    spill/summary/drop markers apply as contiguous ranges from the head; stub
    markers match one message by hash anywhere. The first stale non-stub marker
    invalidates every later marker — the resurrection guard: after a failed
    truncate (clear(), CA2 shape) stale markers describe ranges that no longer
    exist and are dropped instead of resurrecting content. A spill range that
    covers an earlier stub's message subsumes (drops) that stub marker so
    notice counts do not double-count.
    """
    pos = 0
    drop: set[int] = set()
    applied: list[CompactionMarker] = []
    for m in markers:
        if m.kind == "stub":
            found = next((i for i, msg in enumerate(full_messages)
                          if i not in drop and message_hash(msg) == m.first_hash), None)
            if found is None:
                break  # stale; everything after is suspect
            drop.add(found)
            applied.append(m)
            pos = max(pos, found)
            continue
        if m.count <= 0 or pos + m.count > len(full_messages):
            break
        if (message_hash(full_messages[pos]) != m.first_hash
                or message_hash(full_messages[pos + m.count - 1]) != m.last_hash):
            logger.warning("compaction marker stale at position %d (kind=%s); "
                           "dropping it and all later markers", pos, m.kind)
            break
        for j in range(pos, pos + m.count):
            hj = message_hash(full_messages[j])
            for sm in list(applied):
                if sm.kind == "stub" and sm.first_hash == hj:
                    applied.remove(sm)
        drop.update(range(pos, pos + m.count))
        applied.append(m)  # NOTE: plan snippet omits this line; required for tests
        pos += m.count
    kept = [msg for i, msg in enumerate(full_messages) if i not in drop]
    return kept, applied


class Summarizer:
    """Port (spec §3.3): async (evicted) -> str | None. None or any exception
    means mode B (spec §6.3). Consumers may inject their own or None."""

    async def summarize(self, messages: list[dict]) -> str | None:
        raise NotImplementedError


_SUMMARY_PROMPT = (
    "Summarize the following conversation excerpt into a compact factual note. "
    "Preserve decisions, identifiers, file paths, numbers, and outcomes. "
    "Attribute statements to speaker roles. Plain text only, no markup.\n\n"
)


class InferenceSummarizer(Summarizer):
    """Default mode-C summarizer: per-message 512-char head slice, 16_384-char
    total cap, output bounded by max_tokens (spec §3.3). The summary is
    explicitly attributed context — never styled as assistant speech (spec §6)."""

    HEAD_CHARS = 512
    TOTAL_CHARS = 16_384

    def __init__(self, inference, max_tokens: int) -> None:
        self._inference = inference
        self._max_tokens = max(max_tokens, 1)

    def _serialize(self, messages: list[dict]) -> str:
        parts: list[str] = []
        total = 0
        for m in messages:
            if not isinstance(m, dict):
                continue  # defensive: non-object history lines (CA7 class)
            role = m.get("role") or "?"
            content = str(m.get("content") or "")
            if m.get("tool_calls"):
                content += " [calls: " + json.dumps(m["tool_calls"], ensure_ascii=False) + "]"
            line = f"{role}: {content[:self.HEAD_CHARS]}"
            if total + len(line) > self.TOTAL_CHARS:
                break
            parts.append(line)
            total += len(line)
        return "\n".join(parts)

    async def summarize(self, messages: list[dict]) -> str | None:
        try:
            result = await self._inference.complete(
                messages=[{"role": "user",
                           "content": _SUMMARY_PROMPT + self._serialize(messages)}],
                max_tokens=self._max_tokens,
            )
            text = (getattr(result, "content", None) or "").strip()
            return text or None
        except Exception as exc:  # noqa: BLE001 — mode C degrades to B (spec §6.3)
            logger.warning("compaction summarizer failed (degrading to B): %s", exc)
            return None
