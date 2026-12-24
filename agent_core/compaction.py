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

from agent_core.capture.store import CaptureRecord

logger = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4
OVERSIZED_FRACTION = 0.25   # a single message over this share of the window is oversized
STUB_PLACEHOLDER = "[oversized tool output compacted — recall with search_capture]"
REF_NOTICE_CAP = 8
MULTIPLIER_CLAMP = (0.5, 2.5)
NOTICE_TOKEN_RESERVE = 64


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
        self._served_multiplier = 1.0

    def estimate(self, messages: list[dict]) -> int:
        return int(estimate_messages(messages) * self.multiplier)

    def estimate_text(self, text: str) -> int:
        return int((len(text) // CHARS_PER_TOKEN) * self.multiplier)

    def note_served(self, estimate: int) -> None:
        self.last_request_estimate = estimate
        self._served_multiplier = self.multiplier

    def note_usage(self, prompt_tokens: int) -> None:
        served = self.last_request_estimate
        if prompt_tokens <= 0 or not served:
            return
        # `served` already includes the multiplier in force when it was made, so
        # scale that one; the bare ratio would reset a correct multiplier to 1.0.
        ratio = self._served_multiplier * prompt_tokens / served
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
                reasoning="off",  # thinking counts against max_tokens
                max_tokens=self._max_tokens,
            )
            text = (getattr(result, "content", None) or "").strip()
            return text or None
        except Exception as exc:  # noqa: BLE001 — mode C degrades to B (spec §6.3)
            logger.warning("compaction summarizer failed (degrading to B): %s", exc)
            return None


@dataclass
class _PendingBatch:
    kind: str  # "evict" | "stub"
    messages: list[dict]
    hashes: list[str]


class CompactionRunner:
    """The single I/O unit (spec §3.4), one per channel.

    assemble() is the sync choke-point body (spec §4): estimate, plan, evict
    memory synchronously, then SCHEDULE the I/O — via a task on the caller's
    running loop, or inline asyncio.run() when no loop is running. Never await
    anything from assemble()."""

    def __init__(self, *, config, channel_id: str, history_dir: Path, agent,
                 store_provider: Callable[[], Any],
                 summarizer: "Summarizer | None" = None) -> None:
        self._config = config
        self._channel_id = channel_id
        self._agent = agent
        self._store_provider = store_provider
        self._summarizer = summarizer
        self._estimator = Estimator()
        self._policy = CompactionPolicy(config.compaction_batch_turns)
        history_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        history_dir.chmod(0o700)
        self._marker_path = history_dir / "compactions.jsonl"
        self._confirmed: list[CompactionMarker] = load_markers(self._marker_path)
        self._pending: list[_PendingBatch] = []
        self._tasks: set = set()  # strong refs to running tasks (no GC surprises)

    # -- budget arithmetic (spec §5) --------------------------------------
    def reserve_estimate(self) -> int:
        """Tool-schemas component (the agent reference supplies the schemas).
        The system-prompt component is counted per call inside the request
        estimate — algebraically identical to spec §5's subtraction of
        estimate(system + schemas) from the budget."""
        executor = getattr(self._agent, "tool_executor", None)
        schemas = executor.schemas() if executor is not None else []
        return self._estimator.estimate_text(json.dumps(schemas, ensure_ascii=False))

    @property
    def history_budget(self) -> int:
        c = self._config
        return (c.context_window_tokens - c.max_response_tokens
                - self.reserve_estimate() - c.context_safety_margin_tokens)

    # -- the choke-point path (called only from get_messages_for_api) -----
    def assemble(self, conv, system_prompt: str) -> list[dict]:
        c = self._config
        window = list(conv._messages)
        request = self._request(system_prompt, window)
        est = self._estimator.estimate(request) + self.reserve_estimate()
        total_budget = c.context_window_tokens - c.max_response_tokens - c.context_safety_margin_tokens
        if est <= total_budget:
            self._estimator.note_served(est)
            if not self._confirmed and not self._pending:
                # Zero-cost passthrough: byte-identical to pre-compaction output.
                return [{"role": "system", "content": system_prompt}] + list(conv._messages)
            return request

        # Over budget: plan + evict synchronously; schedule the I/O (spec §4).
        overhead = (self.reserve_estimate()
                    + self._estimator.estimate([{"role": "system", "content": system_prompt}])
                    + NOTICE_TOKEN_RESERVE)
        actions, fits = self._policy.plan(window, total_budget - overhead,
                                          self._estimator.estimate)
        if not fits:
            projected = self._policy.project(window, actions)
            irreducible = self._estimator.estimate(projected) + overhead
            biggest = max(window or [{}], key=lambda m: self._estimator.estimate([m]))
            raise ContextOverflowError(
                f"irreducible request estimate {irreducible} tokens exceeds "
                f"CONTEXT_WINDOW_TOKENS={c.context_window_tokens} "
                f"(MAX_RESPONSE_TOKENS={c.max_response_tokens}, "
                f"CONTEXT_SAFETY_MARGIN_TOKENS={c.context_safety_margin_tokens}, "
                f"reserve~={self.reserve_estimate()}); largest component: "
                f"{biggest.get('role')} message ~{self._estimator.estimate([biggest])} tokens")

        pendings: list[_PendingBatch] = []
        evicts = sorted([a for a in actions if a.kind == "evict"],
                        key=lambda a: a.start, reverse=True)
        covered = {i for a in evicts for i in range(a.start, a.end)}
        for a in evicts:
            msgs = window[a.start:a.end]
            p = _PendingBatch("evict", msgs, [message_hash(m) for m in msgs])
            self._pending.append(p)
            pendings.append(p)
            del conv._messages[a.start:a.end]  # right-to-left: snapshot indices stay valid
        for a in actions:
            if a.kind != "stub" or a.start in covered:
                continue  # a spilled-away message needs no separate stub spill
            m = window[a.start]
            p = _PendingBatch("stub", [m], [message_hash(m)])
            self._pending.append(p)
            pendings.append(p)
        self._schedule(pendings)

        request = self._request(system_prompt, list(conv._messages))
        self._estimator.note_served(self._estimator.estimate(request) + self.reserve_estimate())
        return request

    def _request(self, system_prompt: str, window: list[dict]) -> list[dict]:
        notice = self._render_notice()
        request = [{"role": "system", "content": system_prompt}]
        if notice is not None:
            request.append(notice)
        request.extend(self._project(window))
        return request

    def note_usage(self, prompt_tokens: int) -> None:
        self._estimator.note_usage(prompt_tokens)

    # -- projection & notice rendering (fresh per call, spec §4) ----------
    def _project(self, window: list[dict]) -> list[dict]:
        confirmed_stubs = {m.first_hash: m for m in self._confirmed if m.kind == "stub"}
        pending_stub_hashes = {h for p in self._pending if p.kind == "stub"
                               for h in p.hashes}
        out: list[dict] = []
        for m in window:
            h = message_hash(m)
            mk = confirmed_stubs.get(h)
            if mk is not None:
                out.append(self._stub_copy(m, mk.refs))
            elif h in pending_stub_hashes:
                out.append(self._stub_copy(m, None))  # placeholder until confirmed
            else:
                out.append(m)
        return out

    @staticmethod
    def _stub_copy(message: dict, refs: list[str] | None) -> dict:
        copy = dict(message)  # role, tool_call_id, tool_calls all preserved (pair integrity)
        if refs:
            ref = refs[-1]
            copy["content"] = (f"[tool output compacted — full text in capture; "
                               f'read_capture(ref="{ref}") or search_capture()]')[:512]
        else:
            copy["content"] = STUB_PLACEHOLDER
        return copy

    def _render_notice(self) -> dict | None:
        pending_msgs = sum(len(p.messages) for p in self._pending)
        if not self._confirmed and not pending_msgs:
            return None
        parts: list[str] = []
        compacted = sum(m.count for m in self._confirmed)
        if compacted:
            parts.append(f"{compacted} older messages compacted")
        if pending_msgs:
            parts.append(f"{pending_msgs} more compacted this turn (recall refs pending)")
        refs = [r for m in self._confirmed for r in m.refs]
        if len(refs) > REF_NOTICE_CAP:
            parts.append(f"capture refs: {', '.join(refs[-REF_NOTICE_CAP:])} "
                         f"(more via search_capture)")
        elif refs:
            parts.append(f"capture refs: {', '.join(refs)}")
        preview_cap = self._config.compaction_summary_max_tokens * CHARS_PER_TOKEN
        for preview in [m.summary_preview for m in self._confirmed if m.summary_preview][-2:]:
            parts.append("summary: " + preview[:preview_cap])
        return {"role": "system", "content": "[context compaction] " + "; ".join(parts)}

    # -- /context + replay support ----------------------------------------
    def budget_report(self) -> dict:
        try:
            store = self._store_provider()
        except Exception:  # noqa: BLE001 — a report must not raise
            store = None
        mode = ("A (spill)" if store is not None
                else "C (summarize)" if self._summarizer is not None
                else "B (drop)")
        return {
            "history_budget": self.history_budget,
            "context_window_tokens": self._config.context_window_tokens,
            "max_response_tokens": self._config.max_response_tokens,
            "reserve_estimate": self.reserve_estimate(),
            "safety_margin": self._config.context_safety_margin_tokens,
            "multiplier": round(self._estimator.multiplier, 3),
            "last_request_estimate": self._estimator.last_request_estimate,
            "confirmed_batches": len(self._confirmed),
            "pending_batches": len(self._pending),
            "mode": mode,
        }

    def confirmed(self) -> list[CompactionMarker]:
        return list(self._confirmed)

    def prune_confirmed(self, applied: list[CompactionMarker]) -> None:
        self._confirmed = list(applied)

    def clear_markers(self) -> None:
        self._confirmed = []
        self._pending = []
        truncate_markers(self._marker_path)

    def enforce_replay_budget(self, conv) -> None:
        """Budget-aware replay truncation (spec §4): SILENT B-shape eviction —
        content survives on disk in history.jsonl; no capture, no marker, no
        scheduling (replay stays a fast sync path; later assemblies re-tighten)."""
        budget = self.history_budget
        while len(conv._messages) > 1:
            if self._estimator.estimate(conv._messages) <= budget:
                break
            end = self._policy.next_batch_end(conv._messages, 0)
            if end is None:
                break
            conv._messages = conv._messages[end:]

    # -- scheduling (spec §4 deferred execution) ---------------------------
    def _schedule(self, pendings: list[_PendingBatch]) -> None:
        if not pendings:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is not None:
            for p in pendings:
                task = loop.create_task(self._execute(p))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
        else:
            for p in pendings:
                asyncio.run(self._execute(p))

    # -- the only async path: the ladder (spec §6) --------------------------
    async def _execute(self, p: _PendingBatch) -> None:
        try:
            store = self._store_provider()
        except Exception as exc:  # noqa: BLE001
            logger.error("compaction store lookup failed (channel=%s): %s",
                         self._channel_id, exc)
            store = None
        if p.kind == "stub":
            marker = await self._spill(p, store) if store is not None else CompactionMarker(
                kind="stub", first_hash=p.hashes[0], last_hash=p.hashes[-1], count=1)
            if marker.kind == "spill":
                marker.kind = "stub"  # stub markers keep the stub shape for _project()
        elif store is not None:
            marker = await self._spill(p, store) or self._drop_marker(p)
        elif self._summarizer is not None:
            marker = await self._summarize(p, store) or self._drop_marker(p)
        else:
            marker = self._drop_marker(p)
        self._confirmed.append(marker)
        try:
            self._pending.remove(p)
        except ValueError:
            pass
        try:
            append_marker(self._marker_path, marker)
        except OSError as exc:
            logger.error("compaction marker append failed (channel=%s, kind=%s, count=%d): %s "
                         "-- in-memory state stands this session; the range may "
                         "re-compact after restart", self._channel_id, marker.kind,
                         marker.count, exc)

    def _drop_marker(self, p: _PendingBatch) -> CompactionMarker:
        return CompactionMarker(kind="drop", first_hash=p.hashes[0],
                                last_hash=p.hashes[-1], count=len(p.messages))

    async def _spill(self, p: _PendingBatch, store) -> "CompactionMarker | None":
        """Mode A: one capture record per evicted message, each confirmed per
        §3.4. Any write failure or failed confirmation -> None (ladder rule 2:
        the batch becomes B; already-written captures remain harmless,
        FTS-findable)."""
        refs: list[str] = []
        for m in p.messages:
            record = CaptureRecord(
                worker="compaction", tool="spill", session_id=None,
                launch_ts=time.time(),
                summary=f"[compacted {m.get('role')}] {str(m.get('content') or '')[:120]}",
                body=json.dumps(m, ensure_ascii=False), rows=0, addrs=[])
            try:
                ref = await store.write(record)
                ok = await store.confirm(ref)
            except Exception as exc:  # noqa: BLE001
                logger.warning("compaction spill write/confirm raised (channel=%s): %s",
                               self._channel_id, exc)
                return None
            if not ok:
                logger.warning("compaction spill confirm returned False (channel=%s); "
                               "batch degrades to B", self._channel_id)
                return None
            refs.append(ref)
        return CompactionMarker(kind="spill", first_hash=p.hashes[0],
                                last_hash=p.hashes[-1], count=len(p.messages), refs=refs)

    async def _summarize(self, p: _PendingBatch, store) -> "CompactionMarker | None":
        """Mode C: one summary per batch (never per-turn, spec §6). Summary text
        is stored as a capture record when a store is available (searchable);
        the marker preview always carries it (restart needs no store I/O)."""
        try:
            text = await self._summarizer.summarize(p.messages)
        except Exception as exc:  # noqa: BLE001 — ladder rule 3
            logger.warning("compaction summarizer raised (channel=%s): %s",
                           self._channel_id, exc)
            text = None
        if not text:
            return None
        cap = self._config.compaction_summary_max_tokens * CHARS_PER_TOKEN
        refs: list[str] = []
        if store is not None:
            record = CaptureRecord(worker="compaction", tool="summary", session_id=None,
                                   launch_ts=time.time(), summary=text[:120], body=text,
                                   rows=len(p.messages), addrs=[])
            try:
                ref = await store.write(record)
                if await store.confirm(ref):
                    refs = [ref]
            except Exception as exc:  # noqa: BLE001
                logger.warning("compaction summary capture failed (channel=%s): %s",
                               self._channel_id, exc)
        return CompactionMarker(kind="summary", first_hash=p.hashes[0],
                                last_hash=p.hashes[-1], count=len(p.messages),
                                refs=refs, summary_preview=text[:cap])
