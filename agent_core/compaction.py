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
