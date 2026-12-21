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
