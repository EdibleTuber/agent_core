# Token-Budgeted Context Compaction — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enforce a token budget on every request assembled by `Conversation.get_messages_for_api`, degrading through spill → summarize → drop without ever failing a turn or changing any public signature.

**Architecture:** A new pure-first module `agent_core/compaction.py` (Estimator, CompactionPolicy, markers, Summarizer port, CompactionRunner) is wired per-channel by `ChannelStore` into `Conversation`. The sync choke point estimates, plans, and evicts synchronously, then SCHEDULES all I/O (deferred execution, spec §4). Capture-store spills are confirmed via a new writer-thread-routed `CaptureStore.confirm`. `history.jsonl` stays append-only and complete.

**Tech Stack:** Python 3.12+, stdlib only (asyncio, sqlite3/FTS5, hashlib, json), pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-20-context-compaction-design.md` (operator-reviewed 2026-12-20, fact-check folded in). Fact-check record: `docs/superpowers/specs/2026-12-20-compaction-factcheck.md`. Findings source: `docs/audit/2026-12-16-context-assembly-findings.md`. Executors read spec + plan together.

## Global Constraints

- Test baseline: `.venv/bin/python -m pytest -q` is measured **1189 passed, 9 skipped** on the Wave 3.5 working tree (2026-12-20). It stays green after EVERY task; counts may only grow.
- Prerequisite commit: Wave 3.5 fixes (CP2/CA6/CP7/X9/CP6) are uncommitted. Task 0 commits them FIRST, as its own commit. Never mix Wave 3.5 hunks with compaction hunks in one commit.
- Signatures unchanged (spec §11.2): `get_messages_for_api(self, system_prompt: str) -> list[dict]` remains a sync `def`. `add_*`, `_truncate`, and the append-only `history.jsonl` write path are untouched.
- No changes to PARE or PAL (consumer fixes are their own waves; PAL's `Learn` choke-point bypass at `pal/commands/domain.py:332` is explicitly out of scope).
- Loop hygiene: zero sqlite/blob/inference I/O executes directly inside `get_messages_for_api` — all of it runs in scheduled tasks or on the capture writer thread (spec §4).
- Permissions (X9 pattern) on every new file-creation site: `mkdir(mode=0o700)` + `chmod(0o700)` on dirs; `os.open(..., 0o600)` + `os.fchmod` on files. Canonical example: `agent_core/conversation.py:28-47`.
- All compaction state is per-channel (O2); no agent-global compaction state.
- New config knobs are env-loaded and validated in the CA6 style (`config.py:111-115`).
- Release at the end: version 1.13.1 → 1.14.0 plus a CHANGELOG entry. PARE pins agent_core at v1.13.0; compaction uptake for them is a pin-move wave (note it in the CHANGELOG).
- Out of scope per spec §15: CP8 async split of `search`/`recent`/`delete`/`purge`/`total_bytes` (its own wave after this), IN1 laundering, summary quality tuning, stale-channel GC.

## File Structure

| File | Responsibility |
|---|---|
| Create `agent_core/compaction.py` | The whole compaction unit: `ContextOverflowError`, `estimate_messages`, `message_hash`, `Estimator`, `Action` + `CompactionPolicy`, `CompactionMarker` + marker-file IO + `apply_markers`, `InferenceSummarizer`, `_PendingBatch`, `CompactionRunner`. One module per spec §3; ~420 lines. |
| Modify `agent_core/capture/store.py` | `confirm(ref)` primitive + `kind`-tagged writer-queue items + confirm-drain on writer startup failure. Nothing else. |
| Modify `agent_core/config.py` | 3 new fields + validation guards. |
| Modify `agent_core/conversation.py` | `compactor` field, choke-point delegation, `clear()` marker symmetry. |
| Modify `agent_core/channels.py` | `compaction_factory` wiring, replay marker-pruning + budget truncation, `compactor_for`. |
| Modify `agent_core/runtime.py` | Build the compaction factory. |
| Modify `agent_core/agent.py` | Calibration hook inside `record_usage`. |
| Modify `agent_core/commands/_builtin_impls.py` | `/context` budget report block. |
| Modify `agent_core/capture/tools.py` | Recall clamps (CP5/Q20). |
| Modify `pyproject.toml`, `CHANGELOG.md` | 1.14.0 release. |
| Modify `docs/superpowers/specs/2026-12-20-context-compaction-design.md` | 3 tiny fold-ins inside Task 5. |
| Create `tests/test_compaction.py`, `tests/capture/test_confirm.py` | New suites. |
| Modify `tests/test_config.py`, `tests/test_conversation.py`, `tests/test_channels.py`, `tests/test_runtime.py`, `tests/test_agent.py`, `tests/test_builtin_commands.py`, `tests/capture/test_tools.py` | Task-scoped additions. |

---

### Task 0: Baseline — commit the Wave 3.5 working tree

**Files:** none created; commit existing modified/untracked files.

**Interfaces:** Produces: a clean tree at a commit all later tasks build on.

- [ ] **Step 1: Measure baseline.** Run: `.venv/bin/python -m pytest -q` — expect `1189 passed, 9 skipped`.
- [ ] **Step 2: Inventory.** Run: `git status --porcelain`. Expect exactly: ` M` on `agent_core/capture/store.py`, `agent_core/channels.py`, `agent_core/config.py`, `agent_core/conversation.py`, `agent_core/scratchpad.py`, `agent_core/workers/risk_pool.py`, `tests/capture/test_cp2_partial_commit_probe.py`, `tests/test_config.py`, `tests/workers/test_risk_pool_capture.py`; `??` on `docs/superpowers/`, `tests/capture/test_cp6_writer_startup.py`, `tests/test_channel_permissions.py`. Any entry beyond these → STOP and escalate; do not commit.
- [ ] **Step 3: Commit Wave 3.5 fixes.**
```bash
git add agent_core/capture/store.py agent_core/channels.py agent_core/config.py agent_core/conversation.py agent_core/scratchpad.py agent_core/workers/risk_pool.py tests/capture/test_cp2_partial_commit_probe.py tests/test_config.py tests/workers/test_risk_pool_capture.py tests/capture/test_cp6_writer_startup.py tests/test_channel_permissions.py
git commit -m "fix(wave3.5): CP2 rollback, CA6 config validation, CP6 writer-startup drain+log, CA3/X9 owner-only channel files, CP7 capture-failure surfacing"
```
- [ ] **Step 4: Commit the design docs.**
```bash
git add docs/superpowers
git commit -m "docs: context-compaction design spec + factcheck record (operator-reviewed)"
```
- [ ] **Step 5: Verify.** `git status --porcelain` is empty. Re-run `.venv/bin/python -m pytest -q` → 1189/9.

---

### Task 1: Config knobs (spec §5)

**Files:**
- Modify: `agent_core/config.py` (fields near :34 and :41; guards after the `history_depth` guard block at :111-115)
- Test: `tests/test_config.py` (append; follow the file's existing import/fixture style)

**Interfaces:**
- Produces: `BaseConfig.context_safety_margin_tokens: int = 1024`, `BaseConfig.compaction_batch_turns: int = 8`, `BaseConfig.compaction_summary_max_tokens: int = 400` — plain int fields, env-loaded as `<PREFIX><FIELD_UPPER>`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_config.py`):

```python
def test_compaction_config_defaults():
    cfg = load_config(BaseConfig, agent_name="test")
    assert cfg.context_safety_margin_tokens == 1024
    assert cfg.compaction_batch_turns == 8
    assert cfg.compaction_summary_max_tokens == 400


def test_compaction_config_env_override(monkeypatch):
    monkeypatch.setenv("TEST_CONTEXT_SAFETY_MARGIN_TOKENS", "2048")
    monkeypatch.setenv("TEST_COMPACTION_BATCH_TURNS", "3")
    monkeypatch.setenv("TEST_COMPACTION_SUMMARY_MAX_TOKENS", "256")
    cfg = load_config(BaseConfig, agent_name="test")
    assert (cfg.context_safety_margin_tokens, cfg.compaction_batch_turns,
            cfg.compaction_summary_max_tokens) == (2048, 3, 256)


@pytest.mark.parametrize("env,bad", [
    ("TEST_CONTEXT_SAFETY_MARGIN_TOKENS", "-1"),
    ("TEST_COMPACTION_BATCH_TURNS", "0"),
    ("TEST_COMPACTION_SUMMARY_MAX_TOKENS", "0"),
])
def test_compaction_config_rejects_bad_values(monkeypatch, env, bad):
    monkeypatch.setenv(env, bad)
    with pytest.raises(ValueError) as exc:
        load_config(BaseConfig, agent_name="test")
    assert env in str(exc.value)


def test_config_rejects_window_with_no_history_budget(monkeypatch):
    # 2048 - max_response 4096 - margin 1024 leaves nothing for history.
    monkeypatch.setenv("TEST_CONTEXT_WINDOW_TOKENS", "2048")
    with pytest.raises(ValueError) as exc:
        load_config(BaseConfig, agent_name="test")
    assert "CONTEXT_WINDOW_TOKENS" in str(exc.value)
```
If `tests/test_config.py` lacks `import pytest` or the `BaseConfig, load_config` import, add them following the file's existing style.

- [ ] **Step 2: Run, verify they fail**: `.venv/bin/python -m pytest tests/test_config.py -q` → the new tests fail.
- [ ] **Step 3: Implement.** In `BaseConfig`: add `context_safety_margin_tokens: int = 1024` immediately after the `context_window_tokens` line, and `compaction_batch_turns: int = 8` + `compaction_summary_max_tokens: int = 400` immediately after `max_response_tokens: int = 4096`. After the existing `if cfg.history_depth < 0:` block in `load_config`, append:

```python
    if cfg.context_safety_margin_tokens < 0:
        raise ValueError(
            f"invalid value for {prefix}CONTEXT_SAFETY_MARGIN_TOKENS: "
            f"must be >= 0 (got {cfg.context_safety_margin_tokens})"
        )
    if cfg.compaction_batch_turns < 1:
        raise ValueError(
            f"invalid value for {prefix}COMPACTION_BATCH_TURNS: "
            f"must be >= 1 (got {cfg.compaction_batch_turns})"
        )
    if cfg.compaction_summary_max_tokens < 1:
        raise ValueError(
            f"invalid value for {prefix}COMPACTION_SUMMARY_MAX_TOKENS: "
            f"must be >= 1 (got {cfg.compaction_summary_max_tokens})"
        )
    if cfg.context_window_tokens <= cfg.max_response_tokens + cfg.context_safety_margin_tokens:
        raise ValueError(
            f"invalid value for {prefix}CONTEXT_WINDOW_TOKENS: {cfg.context_window_tokens} "
            f"leaves no history budget after MAX_RESPONSE_TOKENS={cfg.max_response_tokens} "
            f"+ CONTEXT_SAFETY_MARGIN_TOKENS={cfg.context_safety_margin_tokens}"
        )
```

- [ ] **Step 4: Run, verify pass**: `.venv/bin/python -m pytest tests/test_config.py -q` → all pass. Then full suite `.venv/bin/python -m pytest -q` → green.
- [ ] **Step 5: Commit**:
```bash
git add agent_core/config.py tests/test_config.py
git commit -m "feat(config): compaction knobs — context_safety_margin_tokens, compaction_batch_turns, compaction_summary_max_tokens (+ guards)"
```

---

### Task 2: `CaptureStore.confirm` — writer-thread-routed confirmation (spec §3.4)

**Files:**
- Modify: `agent_core/capture/store.py` (init ~:67-69; `_writer_loop` startup-failure block ~:124-134 and item loop ~:136-158; `write` enqueue :233; new method after `get`)
- Test: Create `tests/capture/test_confirm.py`

**Interfaces:**
- Consumes: writer-thread machinery (`_writer_queue`, `_pending_writes`, `_resolve_future`), CHANGELOG 1.11.0 write/confirm chain.
- Produces: `async def CaptureStore.confirm(self, ref: str) -> bool` — awaits any in-flight write for `ref`, then asks the WRITER thread `SELECT 1 FROM captures WHERE ref=?` (no SELECT or blob read on the caller loop). Returns True iff the row is committed. On a dead writer thread: raises `RuntimeError`. Also produces the tagged queue item shape used internally: 5-tuple `(ref, record_or_None, future, loop, kind)` with `kind in {"write","confirm"}`.

- [ ] **Step 1: Write the failing tests** — create `tests/capture/test_confirm.py`:

```python
"""CaptureStore.confirm: writer-thread-routed confirmation (compaction spec §3.4)."""
import asyncio
from pathlib import Path

from agent_core.capture.store import CaptureRecord, CaptureStore


def _record(body="hello"):
    return CaptureRecord(worker="w", tool="t", session_id=None, launch_ts=0.0,
                         summary="s", body=body, rows=0, addrs=[])


def test_confirm_true_after_write(tmp_path):
    store = CaptureStore.open(tmp_path / "capture.db")
    async def drive():
        ref = await store.write(_record())
        assert await store.confirm(ref) is True
    asyncio.run(drive())
    store.close()


def test_confirm_false_for_unknown_ref(tmp_path):
    store = CaptureStore.open(tmp_path / "capture.db")
    async def drive():
        assert await store.confirm("0000000000000000") is False
    asyncio.run(drive())
    store.close()


def test_confirm_memory_store():
    store = CaptureStore.open_memory()
    async def drive():
        ref = await store.write(_record())
        assert await store.confirm(ref) is True
        assert await store.confirm("nope") is False
    asyncio.run(drive())
    store.close()


def test_confirm_true_even_when_blob_unreadable(tmp_path):
    """Proof confirm() never reads blobs: with the spilled blob unreadable,
    get() would raise but confirm() still reports committed existence."""
    store = CaptureStore.open(tmp_path / "capture.db")
    async def drive():
        ref = await store.write(_record(body="x" * 70_000))  # > 65536 threshold -> spilled
        row = await store.get(ref)
        blob = Path(row["blob_ref"])
        assert blob.exists()
        blob.chmod(0o000)
        assert await store.confirm(ref) is True
        return blob
    blob = asyncio.run(drive())
    blob.chmod(0o600)
    store.close()


def test_confirm_raises_on_closed_store(tmp_path):
    store = CaptureStore.open(tmp_path / "capture.db")
    store.close()
    async def drive():
        try:
            await store.confirm("whatever")
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected RuntimeError on dead writer thread")
    asyncio.run(drive())


def test_queued_confirm_fails_on_writer_startup_failure(tmp_path, caplog):
    """Mirror tests/capture/test_cp6_writer_startup.py's startup-failure injection
    (READ that file first and reuse its technique), but enqueue a confirm() after
    injecting the failure: assert the awaiting confirm raises the startup exception
    (does not hang) and the startup failure is logged."""
```
For the last test: read `tests/capture/test_cp6_writer_startup.py`, copy its writer-startup failure injection (how it makes `sqlite3.connect` fail on the writer thread), enqueue `await store.confirm(ref)` and assert it raises and `caplog` contains the startup message. Keep the test fully self-contained like the existing one.

- [ ] **Step 2: Run, verify fail**: `.venv/bin/python -m pytest tests/capture/test_confirm.py -q` → AttributeError: no `confirm`.
- [ ] **Step 3: Implement in `store.py`.**
  a) In `__init__`, after the `_pending_writes` line add: `self._pending_confirms: dict[str, asyncio.Future] = {}`.
  b) In `_writer_loop`'s startup-failure `except` block, after the `_pending_writes` drain loop, add an identical drain for confirms:
```python
            for ref, fut in list(self._pending_confirms.items()):
                self._pending_confirms.pop(ref, None)
                try:
                    fut.get_loop().call_soon_threadsafe(fut.set_exception, exc)
                except RuntimeError:
                    pass
```
  c) Replace `_resolve_future` with a value-aware version (existing call sites keep working):
```python
    @staticmethod
    def _resolve_future(loop: asyncio.AbstractEventLoop, future: "asyncio.Future",
                         exc: Exception | None, value: Any = None) -> None:
        try:
            if exc is None:
                loop.call_soon_threadsafe(future.set_result, value)
            else:
                loop.call_soon_threadsafe(future.set_exception, exc)
        except RuntimeError:
            logger.warning("capture store could not notify a completed write: "
                            "event loop already closed")
```
  d) In the writer loop item handling, change `ref, record, future, loop = item` to `ref, record, future, loop, kind = item`, and restructure the body (hook runs only for writes; confirm does the existence SELECT on the writer connection; the existing finally-pop comment rule is unchanged):
```python
                if kind == "confirm":
                    try:
                        row = conn.execute(
                            "SELECT 1 FROM captures WHERE ref=?", (ref,)).fetchone()
                    except Exception as exc:  # noqa: BLE001 - forwarded to the confirm's future
                        logger.exception("capture store confirm failed for ref=%s", ref)
                        self._resolve_future(loop, future, exc)
                    else:
                        self._resolve_future(loop, future, None, row is not None)
                else:
                    if self._pre_write_hook is not None:
                        try:
                            self._pre_write_hook()
                        except Exception:
                            logger.exception("capture store pre-write hook raised")
                    try:
                        self._insert_record(conn, ref, record)
                    except Exception as exc:  # noqa: BLE001 - forwarded to the write's future
                        logger.exception("capture store write failed for ref=%s", ref)
                        self._resolve_future(loop, future, exc)
                    else:
                        self._resolve_future(loop, future, None)
                finally:
                    self._pending_writes.pop(ref, None)
                    if kind == "confirm":
                        self._pending_confirms.pop(ref, None)
```
  e) `write()` enqueue becomes `self._writer_queue.put((ref, record, future, loop, "write"))`.
  f) Add the method after `_get_sync`:
```python
    async def confirm(self, ref: str) -> bool:
        """Confirm a written ref is committed. The confirmation read runs on the
        writer thread (spec §3.4): no SELECT on the caller connection and no body/
        blob read on the caller loop — the hazard the 1.11.0 writer thread exists to
        prevent. Awaits an in-flight write for ref first (same chain semantics as
        get())."""
        pending = self._pending_writes.get(ref)
        if pending is not None:
            await pending
        if self._writer_thread is None:
            return self._conn.execute(
                "SELECT 1 FROM captures WHERE ref=?", (ref,)).fetchone() is not None
        if not self._writer_thread.is_alive():
            raise RuntimeError("capture store writer thread is not running")
        loop = asyncio.get_running_loop()
        future = loop.create_future()
        self._pending_confirms[ref] = future
        self._writer_queue.put((ref, None, future, loop, "confirm"))
        return await future
```

- [ ] **Step 4: Run, verify pass**: `.venv/bin/python -m pytest tests/capture/ -q` → green (pre-existing store tests included — the queue item shape change must not break them; if a test enqueues raw 4-tuples, update that test's tuple, not the store). Full suite green.
- [ ] **Step 5: Commit**:
```bash
git add agent_core/capture/store.py tests/capture/test_confirm.py
git commit -m "feat(capture): CaptureStore.confirm — writer-thread-routed write confirmation"
```

---

### Task 3: `compaction.py` core — estimator, hashing, calibration (spec §3.1)

**Files:**
- Create: `agent_core/compaction.py` (this task writes only the header/constants/estimator layer; Tasks 4-7 append the rest)
- Test: Create `tests/test_compaction.py`

**Interfaces:**
- Produces (exact names later tasks rely on): `ContextOverflowError(Exception)`; `estimate_messages(messages: list[dict]) -> int`; `message_hash(message: dict) -> str` (sha256 of canonical JSON, first 16 hex chars); `class Estimator` with attributes `multiplier: float`, `last_request_estimate: int | None` and methods `estimate(messages: list[dict]) -> int`, `estimate_text(text: str) -> int`, `note_served(estimate: int) -> None`, `note_usage(prompt_tokens: int) -> None`; constants `CHARS_PER_TOKEN = 4`, `OVERSIZED_FRACTION = 0.25`, `STUB_PLACEHOLDER`, `REF_NOTICE_CAP = 8`, `MULTIPLIER_CLAMP = (0.5, 2.5)`.

- [ ] **Step 1: Write the failing tests** — create `tests/test_compaction.py`:

```python
"""Compaction unit tests — spec §3-§8. All model behavior is faked."""
from agent_core.compaction import (
    ContextOverflowError, Estimator, estimate_messages, message_hash,
)


def _msg(role, content):
    return {"role": role, "content": content}


def test_estimate_counts_role_content_and_tool_calls():
    plain = estimate_messages([_msg("user", "x" * 400)])
    assert plain == 101  # (4 + 400) chars // 4
    with_calls = estimate_messages([
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "1", "name": "t", "arguments": "{}"}]}])
    assert with_calls > 0
    assert estimate_messages([]) == 0


def test_message_hash_stable_and_content_sensitive():
    m = _msg("user", "hello")
    assert message_hash(m) == message_hash(dict(m))
    assert message_hash(m) != message_hash(_msg("user", "hello!"))
    assert len(message_hash(m)) == 16


def test_estimator_calibration():
    est = Estimator()
    raw = est.estimate([_msg("user", "x" * 4000)])   # 1001 tokens
    est.note_served(raw)
    est.note_usage(2 * raw)                           # real prompt tokens
    assert est.multiplier == 2.0
    assert est.estimate([_msg("user", "x" * 4000)]) == 2 * raw


def test_estimator_calibration_clamped():
    est = Estimator()
    est.note_served(1000)
    est.note_usage(100_000)                           # absurd → clamps to 2.5
    assert est.multiplier == 2.5
    est.note_served(1000)
    est.note_usage(1)                                 # absurd low → clamps to 0.5
    assert est.multiplier == 0.5


def test_estimator_absent_usage_keeps_multiplier_one():
    est = Estimator()
    est.note_served(1000)
    est.note_usage(0)          # IN3-shaped: no usage recorded
    assert est.multiplier == 1.0
    est.note_usage(-1)
    assert est.multiplier == 1.0
```
- [ ] **Step 2: Run, verify fail**: `.venv/bin/python -m pytest tests/test_compaction.py -q` → ModuleNotFoundError.
- [ ] **Step 3: Create `agent_core/compaction.py`**:

```python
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
```
- [ ] **Step 4: Run, verify pass**: `.venv/bin/python -m pytest tests/test_compaction.py -q` → 5 passed. Full suite green.
- [ ] **Step 5: Commit**:
```bash
git add agent_core/compaction.py tests/test_compaction.py
git commit -m "feat(compaction): estimator + message hashing with per-channel calibration"
```

---

### Task 4: `CompactionPolicy` — batch planning, pair integrity, oversized stubs (spec §3.2, §4, Q13)

**Files:**
- Modify: `agent_core/compaction.py` (append after the `Estimator` class)
- Test: `tests/test_compaction.py` (append)

**Interfaces:**
- Consumes: `Conversation._is_valid_window_start` (agent_core/conversation.py:95-104), `estimate_messages`, `STUB_PLACEHOLDER`, `OVERSIZED_FRACTION`.
- Produces: `Action` dataclass `(kind: str, start: int, end: int)`; `class CompactionPolicy` with `__init__(self, batch_turns: int)`, `next_batch_end(self, window: list[dict], pos: int) -> int | None`, `stub_candidates(self, window: list[dict], budget: int, estimate) -> list[Action]`, `project(self, window: list[dict], actions: list[Action]) -> list[dict]`, `plan(self, window: list[dict], budget: int, estimate) -> tuple[list[Action], bool]` returning `(actions, fits)`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_compaction.py`; imports at top: `from agent_core.compaction import Action, CompactionPolicy, STUB_PLACEHOLDER, estimate_messages` and `from agent_core.conversation import Conversation`):

```python
def _u(t): return {"role": "user", "content": t}
def _a(t): return {"role": "assistant", "content": t}
def _tc(): return {"role": "assistant", "content": None,
                   "tool_calls": [{"id": "1", "name": "t", "arguments": "{}"}]}
def _tr(): return {"role": "tool", "tool_call_id": "1", "content": "out"}


def test_batch_boundaries_never_split_tool_pairs():
    window = [_u("q1"), _tc(), _tr(), _a("a1"), _u("q2"), _a("a2")]
    policy = CompactionPolicy(batch_turns=8)
    actions, fits = policy.plan(window, budget=1, estimate=estimate_messages)
    evicts = [a for a in actions if a.kind == "evict"]
    assert evicts
    for a in evicts:
        assert Conversation._is_valid_window_start(window[a.start])
        assert a.end < len(window) and Conversation._is_valid_window_start(window[a.end])
    assert fits is False  # after evicting everything but the tail, budget=1 never fits


def test_batch_turns_cap_counts_exchanges_not_messages():
    window = [_u("1"), _a("1"), _u("2"), _a("2"), _u("3"), _a("3"), _u("4"), _a("4")]
    policy = CompactionPolicy(batch_turns=2)
    end = policy.next_batch_end(window, 0)
    assert end == 4  # two whole exchanges evicted: [0:4]


def test_oversized_single_message_is_stubbed_in_place_with_pair_integrity():
    policy = CompactionPolicy(batch_turns=8)
    big = {"role": "tool", "tool_call_id": "1", "content": "x" * 40_000}
    window = [_u("q"), _tc(), big]
    actions, fits = policy.plan(window, budget=10_000, estimate=estimate_messages)
    stubs = [a for a in actions if a.kind == "stub"]
    assert stubs == [Action("stub", 2, 3)]
    projected = policy.project(window, actions)
    assert projected[2]["role"] == "tool" and projected[2]["tool_call_id"] == "1"
    assert projected[2]["content"] == STUB_PLACEHOLDER
    assert fits is True


def test_plan_evicts_oldest_first_until_fit():
    # 5 exchanges x ~90 tokens: total 450 > budget 400, but each message is at
    # or under the oversized limit (0.25*400 = 100) -> eviction, not stubbing.
    w = "e" * 356
    window = [_u(w), _a(w), _u(w), _a(w), _u(w)]
    policy = CompactionPolicy(batch_turns=1)
    actions, fits = policy.plan(window, budget=400, estimate=estimate_messages)
    assert fits is True
    evicts = [a for a in actions if a.kind == "evict"]
    assert evicts and evicts[0].start == 0
    assert not [a for a in actions if a.kind == "stub"]
    assert policy.project(window, actions) == window[1:]
```

- [ ] **Step 2: Run, verify fail**: `.venv/bin/python -m pytest tests/test_compaction.py -q` → ImportError for Action/CompactionPolicy.
- [ ] **Step 3: Implement** (append to `agent_core/compaction.py`):

```python
@dataclass
class Action:
    """One compaction action on the window-snapshot range [start, end)."""
    kind: str  # "stub" (in-place bounded stub) | "evict" (oldest batch out of memory)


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
```
- [ ] **Step 4: Run, verify pass**: `.venv/bin/python -m pytest tests/test_compaction.py -q` → all pass; full suite green.
- [ ] **Step 5: Commit**:
```bash
git add agent_core/compaction.py tests/test_compaction.py
git commit -m "feat(compaction): batch policy — pair-safe eviction, batch_turns cap, oversized in-place stubs"
```

---

### Task 5: Markers — record shape, owner-only persistence, forward-walk application (spec §7, CA7, X9)

**Files:**
- Modify: `agent_core/compaction.py` (append)
- Test: `tests/test_compaction.py` (append)
- Modify: `docs/superpowers/specs/2026-12-20-context-compaction-design.md` (3 tiny fold-ins listed in Step 5)

**Interfaces:**
- Consumes: `message_hash`.
- Produces: `CompactionMarker` dataclass `(kind: str  # "spill"|"summary"|"stub"|"drop", first_hash: str, last_hash: str, count: int, refs: list[str] = [], summary_preview: str | None = None)` with `to_line() -> str` and `from_line(line) -> CompactionMarker | None`; `load_markers(path: Path) -> list[CompactionMarker]`; `append_marker(path: Path, marker: CompactionMarker) -> None` (X9 owner-only); `truncate_markers(path: Path) -> None`; `apply_markers(full_messages: list[dict], markers: list[CompactionMarker]) -> tuple[list[dict], list[CompactionMarker]]` returning `(kept_messages, applied_markers)`.

- [ ] **Step 1: Write the failing tests** (append; imports: `from agent_core.compaction import CompactionMarker, apply_markers, append_marker, load_markers, message_hash, truncate_markers`; `import stat`):

```python
def _mk(kind, msgs, refs=None, preview=None):
    return CompactionMarker(kind=kind, first_hash=message_hash(msgs[0]),
                            last_hash=message_hash(msgs[-1]), count=len(msgs),
                            refs=list(refs or []), summary_preview=preview)


def test_marker_roundtrip(tmp_path):
    path = tmp_path / "compactions.jsonl"
    m = _mk("spill", [_u("a"), _a("b")], refs=["r1", "r2"])
    append_marker(path, m)
    loaded = load_markers(path)
    assert loaded[0].kind == "spill" and loaded[0].refs == ["r1", "r2"]
    # CA7-shape robustness: a malformed line is skipped, never fatal.
    path.write_text(path.read_text() + "not json at all\n", encoding="utf-8")
    assert len(load_markers(path)) == 1


def test_marker_file_owner_only(tmp_path):
    path = tmp_path / "sub" / "compactions.jsonl"
    append_marker(path, _mk("drop", [_u("a")]))
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert path.parent.stat().st_mode & 0o077 == 0  # append_marker tightens the dir chain (X9)


def test_apply_markers_forward_walk_prunes_and_stops_at_stale():
    msgs = [_u("1"), _a("1"), _u("2"), _a("2")]
    m1 = _mk("spill", msgs[0:2], refs=["r1"])
    m2 = _mk("spill", msgs[2:4], refs=["r2"])
    kept, applied = apply_markers(msgs, [m1, m2])
    assert kept == [] and len(applied) == 2
    # A stale marker (range absent) invalidates it and everything after it.
    bad = _mk("spill", [_u("nope"), _a("nope")])
    kept, applied = apply_markers(msgs, [m1, bad, m2])
    assert applied == [m1]
    assert kept == msgs[2:]


def test_apply_markers_stub_markers_match_by_hash_anywhere_and_are_subsumed():
    msgs = [_u("1"), _a("1"), _u("2"), _a("2")]
    stub = _mk("stub", [_u("2")], refs=["s1"])
    evict = _mk("spill", msgs[2:4], refs=["r1"])
    kept, applied = apply_markers(msgs, [stub, evict])
    assert kept == [_u("1"), _a("1")]
    # The later spill subsumed the earlier stub: only the spill marker applies.
    assert applied == [evict]


def test_truncate_markers(tmp_path):
    path = tmp_path / "compactions.jsonl"
    append_marker(path, _mk("drop", [_u("a")]))
    truncate_markers(path)
    assert path.read_text() == ""
```

- [ ] **Step 2: Run, verify fail**: `.venv/bin/python -m pytest tests/test_compaction.py -q` → ImportError.
- [ ] **Step 3: Implement** (append to `agent_core/compaction.py`):

```python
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
        pos += m.count
    kept = [msg for i, msg in enumerate(full_messages) if i not in drop]
    return kept, applied
```

- [ ] **Step 4: Run, verify pass**: `.venv/bin/python -m pytest tests/test_compaction.py -q` green; full suite green.
- [ ] **Step 5: Spec fold-ins** (three exact replacements in `docs/superpowers/specs/2026-12-20-context-compaction-design.md`):
  a) Old: `Record shape: `{"kind": "spill"|"summary"|"stub", "first_hash": str, "last_hash": str,` → New: `Record shape: `{"kind": "spill"|"summary"|"stub"|"drop", "first_hash": str, "last_hash": str,`
  b) Old: `2. Spill write fails or fails confirmation (`get` after `write`) → this batch becomes B,` → New: `2. Spill write fails or fails confirmation (`confirm` after `write`, §3.4) → this batch becomes B,`
  c) Old: `write-OK-get-fails → B;` → New: `write-OK-confirm-fails → B;`
- [ ] **Step 6: Commit**:
```bash
git add agent_core/compaction.py tests/test_compaction.py docs/superpowers/specs/2026-12-20-context-compaction-design.md
git commit -m "feat(compaction): compactions.jsonl markers — owner-only append, hash-keyed forward walk"
```

---

### Task 6: Summarizer port + `InferenceSummarizer` (spec §3.3, §6.3)

**Files:**
- Modify: `agent_core/compaction.py` (append)
- Test: `tests/test_compaction.py` (append)

**Interfaces:**
- Consumes: `InferenceClient.complete(messages=..., max_tokens=...) -> CompletionResult` (agent_core/inference.py).
- Produces: `class Summarizer` (port base; `async def summarize(self, messages: list[dict]) -> str | None`); `class InferenceSummarizer(Summarizer)` with `__init__(self, inference, max_tokens: int)` and class constants `HEAD_CHARS = 512`, `TOTAL_CHARS = 16_384`.

- [ ] **Step 1: Write the failing tests** (append; import `from agent_core.compaction import InferenceSummarizer`; `import asyncio`):

```python
class FakeCompletion:
    def __init__(self, content): self.content = content


class FakeInference:
    def __init__(self, content="A SUMMARY", boom=False):
        self.calls: list[tuple] = []
        self.content = content
        self.boom = boom

    async def complete(self, messages, max_tokens=None, **kw):
        self.calls.append((messages, max_tokens))
        if self.boom:
            raise RuntimeError("server down")
        return FakeCompletion(self.content)


def test_summarizer_pretrim_and_max_tokens():
    inf = FakeInference()
    s = InferenceSummarizer(inf, max_tokens=400)
    msgs = [{"role": "user", "content": "x" * 1000} for _ in range(30)]
    out = asyncio.run(s.summarize(msgs))
    assert out == "A SUMMARY"
    messages, max_tokens = inf.calls[0]
    assert max_tokens == 400
    prompt = messages[0]["content"]
    assert "x" * 512 in prompt and "x" * 513 not in prompt  # per-message head slice
    assert len(prompt) <= 120 + 16_384                      # total cap + prompt header


def test_summarizer_any_failure_returns_none():
    inf = FakeInference(boom=True)
    assert asyncio.run(InferenceSummarizer(inf, 400).summarize([_u("a")])) is None
    inf2 = FakeInference(content="")
    assert asyncio.run(InferenceSummarizer(inf2, 400).summarize([_u("a")])) is None


def test_summarizer_serializes_tool_calls_lines():
    inf = FakeInference()
    s = InferenceSummarizer(inf, 400)
    asyncio.run(s.summarize([_tc()]))
    prompt = inf.calls[0][0][0]["content"]
    assert "assistant: [calls:" in prompt or "assistant:" in prompt
```

- [ ] **Step 2: Run, verify fail** (ImportError).
- [ ] **Step 3: Implement** (append to `agent_core/compaction.py`):

```python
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
```

- [ ] **Step 4: Run, verify pass**; full suite green.
- [ ] **Step 5: Commit**:
```bash
git add agent_core/compaction.py tests/test_compaction.py
git commit -m "feat(compaction): InferenceSummarizer — attributed summary with input pre-trim bounds"
```

---

### Task 7: `CompactionRunner` sync core — assemble, budget math, notices, overflow (spec §4, §5, §8)

**Files:**
- Modify: `agent_core/compaction.py` (append; also add `NOTICE_TOKEN_RESERVE = 64` next to the module constants at the top)
- Test: `tests/test_compaction.py` (append)

**Interfaces:**
- Consumes: `Estimator`, `CompactionPolicy`, `CompactionMarker`, `load_markers`, `estimate_messages`, `message_hash`, `STUB_PLACEHOLDER`, `REF_NOTICE_CAP`, `BaseConfig`.
- Produces: `_PendingBatch` dataclass `(kind: str, messages: list[dict], hashes: list[str])`; `class CompactionRunner` with keyword-only `__init__(self, *, config, channel_id: str, history_dir: Path, agent, store_provider: Callable[[], Any], summarizer: Summarizer | None = None)`, methods `assemble(self, conv, system_prompt: str) -> list[dict]`, `reserve_estimate(self) -> int`, property `history_budget -> int`, `_project`, `_stub_copy`, `_render_notice`, `note_usage(self, prompt_tokens: int)` (delegates to estimator), `confirmed(self) -> list[CompactionMarker]`, `prune_confirmed(self, applied: list[CompactionMarker])`, `clear_markers(self)`, `budget_report(self) -> dict`, `_schedule(self, pendings)`, `async _execute(self, p)`, `_spill`, `_summarize`, `_drop_marker` — Tasks 7-8 split their implementation. `budget_report()` keys: `history_budget, context_window_tokens, max_response_tokens, reserve_estimate, safety_margin, multiplier, last_request_estimate, confirmed_batches, pending_batches, mode`.

- [ ] **Step 1: Write the failing tests** (append; imports: `from agent_core.compaction import CompactionRunner, ContextOverflowError, message_hash`; `from agent_core.config import BaseConfig`; `from types import SimpleNamespace`; `import asyncio`):

```python
class FakeStore:
    """Minimal stand-in with the write/confirm chain (Task 2 signature)."""
    def __init__(self, fail_write=False, fail_confirm=False):
        self.written: list = []
        self.fail_write = fail_write
        self.fail_confirm = fail_confirm

    async def write(self, record):
        if self.fail_write:
            raise RuntimeError("writer dead")
        self.written.append(record)
        return f"ref{len(self.written):02d}"

    async def confirm(self, ref):
        if self.fail_confirm:
            return False
        return True


def _conv(*msgs, depth=100, path=None):
    from agent_core.conversation import Conversation
    c = Conversation(history_depth=depth, history_path=path)
    c._messages = list(msgs)
    return c


def _runner(tmp_path, *, store=None, summarizer=None, window=32_768,
            margin=1_024, batch_turns=8, schemas=None):
    cfg = BaseConfig(context_window_tokens=window, max_response_tokens=4_096,
                     context_safety_margin_tokens=margin, compaction_batch_turns=batch_turns)
    agent = SimpleNamespace(tool_executor=SimpleNamespace(
        schemas=lambda: schemas if schemas is not None else []))
    return CompactionRunner(config=cfg, channel_id="tchan",
                            history_dir=tmp_path / "chan", agent=agent,
                            store_provider=lambda: store, summarizer=summarizer)


def test_within_budget_passthrough_is_the_old_list_exactly(tmp_path):
    r = _runner(tmp_path)
    conv = _conv(_u("hi"), _a("yo"))
    out = r.assemble(conv, "SYS")
    assert out == [{"role": "system", "content": "SYS"}, _u("hi"), _a("yo")]
    assert not (tmp_path / "chan" / "compactions.jsonl").exists()  # zero cost


def test_hysteresis_one_event_compacts_to_fit_then_nothing_more(tmp_path):
    store = FakeStore()
    # total budget 6000-4096 = 1904 tokens; the 4001-token first message forces
    # eviction of the first batch (2 messages), leaving "tail".
    big = "x" * 16_000
    r = _runner(tmp_path, store=store, window=6_000, margin=0)
    conv = _conv(_u(big), _a("q"), _a("tail"))
    out1 = r.assemble(conv, "SYS")           # no loop -> inline execution
    assert not r._pending
    assert len(store.written) == 2
    assert (tmp_path / "chan" / "compactions.jsonl").exists()
    before = len(store.written)
    out2 = r.assemble(conv, "SYS")
    out3 = r.assemble(conv, "SYS")
    assert len(store.written) == before      # under-budget turns do nothing
    assert any("context compaction" in str(m.get("content")) for m in out2)


def test_context_overflow_error_names_keys(tmp_path):
    r = _runner(tmp_path, window=5_200, margin=1_024)  # window budget 100 tokens
    conv = _conv(_a("tail message that is itself far too large for the window " * 40))
    with pytest.raises(ContextOverflowError) as exc:
        r.assemble(conv, "SYS")
    msg = str(exc.value)
    assert "CONTEXT_WINDOW_TOKENS" in msg and "MAX_RESPONSE_TOKENS" in msg
    assert "largest component" in msg


def test_overflow_does_not_fire_when_stubbing_saves_it(tmp_path):
    store = FakeStore()
    r = _runner(tmp_path, store=store, window=6_096, margin=0)  # window budget 2000 tokens
    big = {"role": "tool", "tool_call_id": "1", "content": "y" * 60_000}
    conv = _conv(_u("q"), _tc(), big, _a("final answer"))
    out = r.assemble(conv, "SYS")   # no loop -> inline spill+confirm happens here
    roles = [m["role"] for m in out]
    assert roles[0] == "system" and "tool" in roles
    tool_msg = next(m for m in out if m["role"] == "tool")
    assert len(tool_msg["content"]) <= 512 and "read_capture" in tool_msg["content"]
    assert tool_msg["tool_call_id"] == "1"  # pair structure preserved
```
(Add `import pytest` at the file top if not already imported.)

- [ ] **Step 2: Run, verify fail** (ImportError for CompactionRunner).
- [ ] **Step 3: Implement** (append to `agent_core/compaction.py`; add `NOTICE_TOKEN_RESERVE = 64` beside the module constants; add `from agent_core.capture.store import CaptureRecord` to the imports at the top — capture/store.py does not import compaction, so no cycle):

```python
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
        covered = {(i, a) for a in evicts for i in range(a.start, a.end)}
        for a in evicts:
            msgs = window[a.start:a.end]
            p = _PendingBatch("evict", msgs, [message_hash(m) for m in msgs])
            self._pending.append(p)
            pendings.append(p)
            del conv._messages[a.start:a.end]  # right-to-left: snapshot indices stay valid
        for a in actions:
            if a.kind != "stub" or any(a.start == i for i, _ in covered):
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
```
NOTE: the scheduling/ladder methods (`_schedule`, `_execute`, `_spill`, `_summarize`, `_drop_marker`) are specified in Task 8 Step 3 — append them to `compaction.py` AS PART OF THIS TASK (verbatim from Task 8 Step 3) so `assemble()`'s no-loop inline path works for this task's tests. Task 8 adds only the behavior tests and fixes any divergence in this code; it does not re-add the methods.
- [ ] **Step 4: Run, verify pass**: `.venv/bin/python -m pytest tests/test_compaction.py -q` green; full suite green.
- [ ] **Step 5: Commit**:
```bash
git add agent_core/compaction.py tests/test_compaction.py
git commit -m "feat(compaction): runner assembly — budget math, notices, ContextOverflowError"
```

---

### Task 8: Deferred execution + the degradation ladder (spec §4, §6)

**Files:**
- Test: `tests/test_compaction.py` (append). Implementation code lives in Task 7 Step 3 (ladder code read ahead from below) — this task's job is the ladder/deferral tests that prove it.

**Interfaces:**
- Consumes: Task 7 `CompactionRunner`.
- Produces: tested behavior only.

- [ ] **Step 1: Write the ladder/deferral tests** (append):

```python
class FakeSummarizer:
    def __init__(self, text="SUMMARY", boom=False):
        self.text = text
        self.boom = boom

    async def summarize(self, messages):
        if self.boom:
            raise RuntimeError("model down")
        return self.text


def test_deferred_execution_pending_then_confirmed_upgrade(tmp_path):
    store = FakeStore()
    r = _runner(tmp_path, store=store, window=6_000, margin=0)  # total budget 1904 tokens
    conv = _conv(_u("x" * 16_000), _a("q"), _a("tail"))

    async def drive():
        out1 = r.assemble(conv, "SYS")   # loop running -> scheduled, NOT awaited
        assert len(r._pending) >= 1
        notice1 = next(m for m in out1 if "context compaction" in str(m.get("content")))
        assert "recall refs pending" in notice1["content"]
        assert "ref0" not in notice1["content"]  # no unconfirmed refs shipped (spec §4)
        for _ in range(50):
            await asyncio.sleep(0.01)
            if not r._pending:
                break
        assert not r._pending
        out2 = r.assemble(conv, "SYS")
        notice2 = next(m for m in out2 if "context compaction" in str(m.get("content")))
        assert "capture refs: ref01" in notice2["content"]
    asyncio.run(drive())


def test_ladder_write_failure_drops_to_B(tmp_path):
    store = FakeStore(fail_write=True)
    r = _runner(tmp_path, store=store, window=6_000, margin=0)
    conv = _conv(_u("x" * 16_000), _a("q"), _a("tail"))
    out = r.assemble(conv, "SYS")  # inline: failure handled inside the turn
    assert not r._pending
    assert r.confirmed()[-1].kind == "drop"
    assert "older messages compacted" in r._render_notice()["content"]  # no refs claimed


def test_ladder_confirm_false_drops_to_B(tmp_path):
    store = FakeStore(fail_confirm=True)
    r = _runner(tmp_path, store=store, window=6_000, margin=0)
    conv = _conv(_u("x" * 16_000), _a("q"), _a("tail"))
    r.assemble(conv, "SYS")
    assert r.confirmed()[-1].kind == "drop"


def test_ladder_no_store_summarizer_mode_C(tmp_path):
    r = _runner(tmp_path, store=None, summarizer=FakeSummarizer(text="they did things"),
                window=6_000, margin=0)
    conv = _conv(_u("x" * 16_000), _a("q"), _a("tail"))
    r.assemble(conv, "SYS")
    m = r.confirmed()[-1]
    assert m.kind == "summary" and m.summary_preview == "they did things" and m.refs == []


def test_ladder_summarizer_failure_or_none_drops_to_B(tmp_path):
    r = _runner(tmp_path, store=None, summarizer=FakeSummarizer(boom=True),
                window=6_000, margin=0)
    conv = _conv(_u("x" * 16_000), _a("q"), _a("tail"))
    r.assemble(conv, "SYS")
    assert r.confirmed()[-1].kind == "drop"
    r2 = _runner(tmp_path, store=None, summarizer=FakeSummarizer(text=None),
                 window=6_000, margin=0)
    conv2 = _conv(_u("y" * 16_000), _a("q"), _a("tail"))
    r2.assemble(conv2, "SYS")
    assert r2.confirmed()[-1].kind == "drop"


def test_ladder_no_store_no_summarizer_drops_to_B(tmp_path):
    r = _runner(tmp_path, store=None, summarizer=None, window=6_000, margin=0)
    conv = _conv(_u("x" * 16_000), _a("q"), _a("tail"))
    r.assemble(conv, "SYS")
    assert r.confirmed()[-1].kind == "drop"


def test_marker_append_failure_keeps_session_state(tmp_path, caplog):
    store = FakeStore()
    r = _runner(tmp_path, store=store, window=6_000, margin=0)
    r._marker_path = tmp_path / "chan"          # a DIRECTORY: append fails with OSError
    conv = _conv(_u("x" * 16_000), _a("q"), _a("tail"))
    r.assemble(conv, "SYS")
    assert r.confirmed()[-1].kind == "spill"   # in-memory marker state stands (spec §6.4)
    assert "marker append failed" in caplog.text


def test_calibration_wires_through_note_usage(tmp_path):
    r = _runner(tmp_path, store=FakeStore(), window=32_768)
    conv = _conv(_u("hi"), _a("yo"))
    r.assemble(conv, "SYS")                      # stashes last_request_estimate
    before = r._estimator.multiplier
    r.note_usage(2 * r._estimator.last_request_estimate)
    assert r._estimator.multiplier == 2 * before  # per-channel multiplier applied
```

- [ ] **Step 2: Run, verify**: `.venv/bin/python -m pytest tests/test_compaction.py -q` — if Task 7 already implemented the ladder code, expect PASS (these are characterization tests of Task 7's implementation); fix Task 7 code (not the tests) where behavior diverges from spec §6.
- [ ] **Step 3: Ladder/deferral implementation** (this code is appended to `compaction.py` in Task 7 Step 3 — Task 7's NOTE points here; kept in this task as the authoritative text of the behavior the Step 1 tests pin):

```python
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
```

- [ ] **Step 4: Run**: `.venv/bin/python -m pytest tests/test_compaction.py -q` green; full suite green.
- [ ] **Step 5: Commit** (amend-free; if Task 7 already committed the ladder code, this commit carries only the tests):
```bash
git add tests/test_compaction.py agent_core/compaction.py
git commit -m "test(compaction): deferred execution + full A->C->B ladder edge-by-edge"
```

---

### Task 9: `Conversation` choke-point surgery + `clear()` marker symmetry (spec §3, §7)

**Files:**
- Modify: `agent_core/conversation.py` (field block :19-22; `get_messages_for_api` :83-85; `clear` :87-93)
- Test: `tests/test_conversation.py` (append)

**Interfaces:**
- Consumes: Task 7 runner interface (`assemble`, `clear_markers`).
- Produces: `Conversation` dataclass gains field `compactor: Any | None = None` (default last so all existing positional/keyword construction keeps working); `get_messages_for_api` delegates to `self.compactor.assemble(self, system_prompt)` when a compactor is set.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_conversation.py`):

```python
def test_conversation_without_compactor_is_byte_identical_to_today():
    conv = Conversation(history_depth=50)
    conv.add_user("hi")
    conv.add_assistant("yo")
    conv.add_assistant_tool_calls([{"id": "1", "name": "t", "arguments": "{}"}])
    conv.add_tool_result("1", "out")
    assert conv.get_messages_for_api("SYS") == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yo"},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "1", "name": "t", "arguments": "{}"}]},
        {"role": "tool", "tool_call_id": "1", "content": "out"},
    ]


def test_compactor_delegation_and_clear_symmetry(tmp_path):
    class FakeCompactor:
        def __init__(self):
            self.assembled = 0
            self.cleared = 0

        def assemble(self, conv, system_prompt):
            self.assembled += 1
            return [{"role": "system", "content": system_prompt}] + list(conv._messages)

        def clear_markers(self):
            self.cleared += 1

    fc = FakeCompactor()
    conv = Conversation(history_depth=50, history_path=tmp_path / "history.jsonl",
                        compactor=fc)
    conv.add_user("x")
    out = conv.get_messages_for_api("S")
    assert fc.assembled == 1 and out[1]["content"] == "x"
    conv.clear()
    assert conv.history_path.read_text(encoding="utf-8") == ""
    assert fc.cleared == 1  # spec §7: markers truncate alongside history
```

- [ ] **Step 2: Run, verify fail** (TypeError: unexpected keyword 'compactor').
- [ ] **Step 3: Implement in `conversation.py`:**
  a) Add field after `overrides`: `compactor: Any | None = None` (with a short comment: "wired CompactionRunner (compaction spec §3); None = legacy behavior, byte-identical").
  b) Replace `get_messages_for_api` with:
```python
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
```
  c) In `clear()`, after the history truncate block, append:
```python
        if self.compactor is not None:
            # Marker symmetry (spec §7): truncate markers only AFTER the history
            # truncation is attempted, so a surviving history never loses its
            # markers while keeping its content; stale markers (the failed-truncate
            # case) are dropped by apply_markers' forward walk, never resurrected.
            self.compactor.clear_markers()
```
- [ ] **Step 4: Run, verify pass**: `.venv/bin/python -m pytest tests/test_conversation.py -q`; full suite green.
- [ ] **Step 5: Commit**:
```bash
git add agent_core/conversation.py tests/test_conversation.py
git commit -m "feat(conversation): compactor hook on the choke point + clear() marker symmetry"
```

---

### Task 10: `ChannelStore` wiring — factory, replay marker pass, CA7 guard, `compactor_for` (spec §3, §4, §7, §12)

**Files:**
- Modify: `agent_core/channels.py` (imports; `__init__` :33-42; `get_or_create` :44-79; `_replay_into` :81-107; new `compactor_for`)
- Modify: `agent_core/compaction.py` (add `enforce_replay_budget` to `CompactionRunner`)
- Test: `tests/test_channels.py` (append; follow the file's existing async-test style — if its tests are `async def` with asyncio.run/pytest-asyncio wrappers, copy that style exactly)

**Interfaces:**
- Consumes: `apply_markers` (Task 5), Task 7 `CompactionRunner`, Task 9 `Conversation.compactor`.
- Produces: `ChannelStore.__init__(..., compaction_factory: Callable[[str, Path], Any] | None = None)`; `ChannelStore.compactor_for(channel_id) -> Any | None` (sync); `CompactionRunner.enforce_replay_budget(conv) -> None`. Replay now also skips valid-JSON non-object history lines (closes CA7 in this wave — the compaction replay pass requires dict messages).

- [ ] **Step 1: Write the failing tests** (append to `tests/test_channels.py`; imports as needed: `json`, `asyncio`, `from agent_core.compaction import CompactionRunner, CompactionMarker, append_marker, message_hash, estimate_messages`; `from agent_core.config import BaseConfig`; `from types import SimpleNamespace`; reuse the module's existing `_u`/`_a` helpers if present, else define `def _u(t): return {"role":"user","content":t}` / `def _a(t): return {"role":"assistant","content":t}`):

```python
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
    assert conv._messages == msgs[2:]                  # marker range evicted, no re-spill
    out = conv.get_messages_for_api("SYS")
    assert "capture refs: r1" in out[1]["content"]     # notice rebuilt from markers, no store I/O


def test_replay_skips_non_object_history_lines_ca7(tmp_path):
    ch = tmp_path / "_channels" / "t" / "c1"
    ch.mkdir(parents=True, mode=0o700)
    (ch / "history.jsonl").write_text('"bare string"\n' + json.dumps(_u("ok")) + "\n",
                                      encoding="utf-8")
    store = ChannelStore(vault_path=tmp_path, agent_name="t", history_depth=50)
    conv = asyncio.run(store.get_or_create("c1"))      # used to brick replay (CA7)
    assert conv._messages == [_u("ok")]


def test_replay_budget_truncation_bounds_window(tmp_path):
    msgs = [_u("m" * 3_000) for _ in range(12)]        # ~751 tokens each
    _seed_channel(tmp_path, msgs)
    store = ChannelStore(vault_path=tmp_path, agent_name="t", history_depth=50,
                         compaction_factory=_factory())  # history_budget = 1904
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
```

- [ ] **Step 2: Run, verify fail** (TypeError: unexpected keyword 'compaction_factory').
- [ ] **Step 3: Implement.**
  a) `channels.py` imports: add `from typing import Any, Callable` and `from agent_core.compaction import apply_markers`.
  b) `__init__`: new trailing keyword param `compaction_factory: Callable[[str, Path], Any] | None = None`; store as `self._compaction_factory`.
  c) In `get_or_create`, after `history_path` is computed and BEFORE `Conversation(...)`:
```python
            compactor = None
            if self._compaction_factory is not None:
                compactor = self._compaction_factory(channel_id, channel_dir)
```
            and pass `compactor=compactor` into the `Conversation(...)` call.
  d) Replace `_replay_into` body (after the read-with-rename block) with:
```python
        messages: list[dict] = []
        for lineno, line in enumerate(raw.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                logger.warning(
                    "channel %s history.jsonl line %d malformed, skipping",
                    history_path.parent.name, lineno,
                )
                continue
            if not isinstance(message, dict):
                # CA7 (closed here): a valid-JSON non-object used to brick every
                # restart in _is_valid_window_start; compaction ranges also key on
                # message dicts, so only objects enter the window.
                logger.warning(
                    "channel %s history.jsonl line %d is not an object, skipping",
                    history_path.parent.name, lineno,
                )
                continue
            messages.append(message)
        if conv.compactor is not None:
            kept, applied = apply_markers(messages, conv.compactor.confirmed())
            conv.compactor.prune_confirmed(applied)
            messages = kept
        conv._messages = messages
        conv._truncate()
        if conv.compactor is not None:
            conv.compactor.enforce_replay_budget(conv)
```
  e) Add to `ChannelStore`:
```python
    def compactor_for(self, channel_id: str) -> Any | None:
        """Sync lookup for Agent.record_usage calibration and /context (spec §3.1, §9).
        None when the channel is uncached or has no compactor."""
        conv = self._cache.get(channel_id)
        return getattr(conv, "compactor", None) if conv is not None else None
```
  f) Add to `CompactionRunner` in `compaction.py`:
```python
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
```
- [ ] **Step 4: Run, verify pass**: `.venv/bin/python -m pytest tests/test_channels.py tests/test_channel_permissions.py -q`; full suite green.
- [ ] **Step 5: Commit**:
```bash
git add agent_core/channels.py agent_core/compaction.py tests/test_channels.py
git commit -m "feat(channels): compaction factory wiring, replay marker pass + budget truncation, close CA7"
```

---

### Task 11: `runtime` factory wiring + `record_usage` calibration hook (spec §3.1, §5)

**Files:**
- Modify: `agent_core/runtime.py` (around the ChannelStore construction at :98-102)
- Modify: `agent_core/agent.py` (`record_usage` :102-114)
- Test: `tests/test_runtime.py` (append), `tests/test_agent.py` (append)

**Interfaces:**
- Consumes: Task 10 `ChannelStore(compaction_factory=...)`, `compactor_for`; Task 7 `CompactionRunner`, `InferenceSummarizer`.
- Produces: every agent built via the runtime entry point has wired per-channel compactors; `record_usage` calibrates them.

- [ ] **Step 1: Write the failing tests.**
  In `tests/test_runtime.py` (READ the file first; follow its existing agent-construction fixture style — tmp vault, monkeypatched env):
```python
def test_runtime_wires_compaction_per_channel(<same fixture params as existing tests>):
    # ... build the agent exactly as the neighboring tests do ...
    conv = asyncio.run(agent.channels.get_or_create("wiring-test"))
    assert conv.compactor is not None
    from agent_core.compaction import CompactionRunner
    assert isinstance(conv.compactor, CompactionRunner)
    assert agent.channels.compactor_for("wiring-test") is conv.compactor
```
  In `tests/test_agent.py` (follow its existing Agent instantiation pattern):
```python
def test_record_usage_calibrates_channel_compactor():
    from agent_core.inference import Usage
    from types import SimpleNamespace

    class Recorder:
        def __init__(self): self.tokens = []
        def note_usage(self, prompt_tokens): self.tokens.append(prompt_tokens)

    rec = Recorder()
    # ... existing-style Agent instance named `agent` ...
    agent.channels = SimpleNamespace(compactor_for=lambda cid: rec)
    agent.record_usage("chan-1", Usage(prompt_tokens=1234, completion_tokens=10,
                                       total_tokens=1244))
    assert rec.tokens == [1234]
    agent.record_usage("chan-1", None)     # IN3 no-op must still no-op
    assert rec.tokens == [1234]
```

- [ ] **Step 2: Run, verify fail** (conv.compactor None / rec.tokens empty).
- [ ] **Step 3: Implement.**
  a) In `runtime.py`, immediately BEFORE the `agent.channels = ChannelStore(...)` block, insert:
```python
    def _compactor_for_channel(channel_id: str, channel_dir):
        # Lazy factory: invoked at first channel access, by which time
        # agent.inference (constructed below) exists.
        from agent_core.compaction import CompactionRunner, InferenceSummarizer
        return CompactionRunner(
            config=config,
            channel_id=channel_id,
            history_dir=channel_dir,
            agent=agent,
            store_provider=lambda: getattr(agent, "capture_store", None),
            summarizer=InferenceSummarizer(
                agent.inference, config.compaction_summary_max_tokens),
        )
```
  and pass `compaction_factory=_compactor_for_channel,` into `ChannelStore(...)`.
  b) In `agent.py` `record_usage`, after `self.last_usage[channel_id] = usage`, append:
```python
        channels = getattr(self, "channels", None)
        if channels is not None:
            # Compaction calibration (spec §3.1): real prompt_tokens recalibrate
            # this channel's estimate multiplier.
            compactor = getattr(channels, "compactor_for", lambda _cid: None)(channel_id)
            if compactor is not None:
                compactor.note_usage(usage.prompt_tokens)
```
- [ ] **Step 4: Run, verify pass**: `.venv/bin/python -m pytest tests/test_runtime.py tests/test_agent.py -q`; full suite green.
- [ ] **Step 5: Commit**:
```bash
git add agent_core/runtime.py agent_core/agent.py tests/test_runtime.py tests/test_agent.py
git commit -m "feat(runtime): wire per-channel CompactionRunner; record_usage feeds calibration"
```

---

### Task 12: `/context` budget report (spec §9, Q15)

**Files:**
- Modify: `agent_core/commands/_builtin_impls.py` (insert after the `Approx total` line, :610)
- Test: `tests/test_builtin_commands.py` (append; READ the file first and reuse its existing /context test scaffolding exactly)

**Interfaces:**
- Consumes: `ChannelStore.compactor_for` (Task 10), `CompactionRunner.budget_report()` (Task 7).

- [ ] **Step 1: Write the failing tests** (adapt names/fixtures to the file's existing /context test pattern; the essentials):

```python
def test_context_reports_compaction_budget(<file's existing /context test params>):
    fake_report = {
        "history_budget": 26644, "context_window_tokens": 32768,
        "max_response_tokens": 4096, "reserve_estimate": 1000,
        "safety_margin": 1024, "multiplier": 1.234,
        "last_request_estimate": 3500, "confirmed_batches": 2,
        "pending_batches": 0, "mode": "A (spill)",
    }
    fake_runner = SimpleNamespace(budget_report=lambda: fake_report)
    # wire into the agent under test:
    #   agent.channels = SimpleNamespace(compactor_for=lambda cid: fake_runner)
    text = <run /context exactly as neighboring tests do, capture yielded text>
    assert "Compaction budget: 26644 tokens" in text
    assert "Next request estimate: 3500 tokens (multiplier 1.23)" in text
    assert "Compaction state: 2 confirmed batches, 0 pending" in text
    assert "mode A (spill)" in text


def test_context_reports_compaction_not_wired(<same pattern>):
    # agent.channels = SimpleNamespace(compactor_for=lambda cid: None)
    text = <run /context>
    assert "Compaction: not wired for this conversation" in text
```

- [ ] **Step 2: Run, verify fail**.
- [ ] **Step 3: Implement** — in `_builtin_impls.py`, immediately after `lines.append(f"  Approx total:   {request_bytes:>8}")` insert:

```python
        compactor = None
        channels = getattr(agent, "channels", None)
        if channels is not None:
            compactor = getattr(channels, "compactor_for", lambda _cid: None)(ctx.channel_id)
        if compactor is not None:
            report = compactor.budget_report()
            lines += [
                "",
                f"Compaction budget: {report['history_budget']} tokens "
                f"(window {report['context_window_tokens']} - response "
                f"{report['max_response_tokens']} - reserve {report['reserve_estimate']} "
                f"- margin {report['safety_margin']})",
                f"Next request estimate: {report['last_request_estimate']} tokens "
                f"(multiplier {report['multiplier']:.2f})",
                f"Compaction state: {report['confirmed_batches']} confirmed batches, "
                f"{report['pending_batches']} pending, mode {report['mode']}",
            ]
        else:
            lines += ["", "Compaction: not wired for this conversation"]
```
Adjust the two test assertions to the exact rendered strings (`mode A (spill)` appears via "mode {mode}").

- [ ] **Step 4: Run, verify pass**; full suite green.
- [ ] **Step 5: Commit**:
```bash
git add agent_core/commands/_builtin_impls.py tests/test_builtin_commands.py
git commit -m "feat(commands): /context becomes a budget report (Q15)"
```

---

### Task 13: Recall clamps — `read_capture` / `search_capture` (spec §10, CP5/Q20)

**Files:**
- Modify: `agent_core/capture/tools.py` (`SearchCapture.run` :34; `ReadCapture.run` :67-70)
- Test: `tests/capture/test_tools.py` (append; reuse its existing ctx/store fixture style; add `asyncio`, `json`, `CaptureStore`, `CaptureRecord` imports if missing)

**Interfaces:**
- Consumes: nothing new.
- Produces: hard bounds `byte_budget ∈ [1, 16384]`, `offset ∈ [0, len(body)]`, `limit ∈ [1, 200]`.

- [ ] **Step 1: Write the failing tests** (append):

```python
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
```

- [ ] **Step 2: Run, verify fail**.
- [ ] **Step 3: Implement.**
  `SearchCapture.run`: replace `limit = int(args.get("limit") or 50)` with:
```python
        limit = int(args.get("limit") or 50)
        limit = max(1, min(limit, 200))          # Q20 clamp (CP5): search limit bound [1,200]
```
  `ReadCapture.run`: replace the offset/budget/body lines with:
```python
        offset = int(args.get("offset") or 0)
        budget = int(args.get("byte_budget") or 3072)
        body = row["body"] or ""
        offset = max(0, min(offset, len(body)))  # Q20 clamp: offset in [0, len(body)]
        budget = max(1, min(budget, 16_384))     # Q20 clamp: byte_budget in [1, 16384]
```
  (the existing `window = body[offset:offset + budget]` then follows unchanged).
- [ ] **Step 4: Run, verify pass**: `.venv/bin/python -m pytest tests/capture/ -q`; full suite green.
- [ ] **Step 5: Commit**:
```bash
git add agent_core/capture/tools.py tests/capture/test_tools.py
git commit -m "fix(capture): clamp read_capture byte_budget/offset and search_capture limit (Q20/CP5)"
```

---

### Task 14: Release — CHANGELOG + version 1.14.0

**Files:**
- Modify: `CHANGELOG.md` (new entry at top, above the 1.13.1 entry)
- Modify: `pyproject.toml` (:7 `version = "1.13.1"` → `version = "1.14.0"`)

**Interfaces:** none consumed beyond finished Tasks 0-13.

- [ ] **Step 1: Add the CHANGELOG entry** (verify the exact current heading order in the file first; insert directly after the file's title/intro block, before `## [1.13.1]`):

```markdown
## [1.14.0] - 2026-12-XX

Token-budgeted context compaction (spec:
docs/superpowers/specs/2026-12-20-context-compaction-design.md). For the first
time `context_window_tokens` is read: every request assembled by
`Conversation.get_messages_for_api` is estimated (chars/4, calibrated by real
`prompt_tokens`), and over-budget windows degrade through spill-to-capture-store
(A) -> model summary (C) -> deterministic drop (B) — eviction never fails a
turn, `history.jsonl` stays append-only and complete, and all compaction state
is per-channel (`<vault>/_channels/<agent>/<channel>/compactions.jsonl`). The
choke point stays a sync, await-free critical section: over-budget events plan
and evict synchronously, then schedule their I/O (deferred execution; the first
post-overflow turn ships a count-only notice, capture refs appear once
confirmed). `/context` is now a budget report.

### Added
- **`agent_core/compaction.py`** — Estimator, CompactionPolicy, CompactionMarker + `compactions.jsonl` (owner-only), InferenceSummarizer, CompactionRunner, `ContextOverflowError` (raised BEFORE sending when the irreducible window cannot fit; names the config keys; never returns `[]`).
- **`CaptureStore.confirm(ref) -> bool`** — the §3.4 confirmation read routed to the writer thread: no SELECT or blob read on the caller loop.
- **Config knobs** (env-loaded, validated): `context_safety_margin_tokens` (1024), `compaction_batch_turns` (8), `compaction_summary_max_tokens` (400). `context_window_tokens` is now enforced: config refuses a window with no history budget.
- **Recall clamps** (Q20/CP5): `read_capture` `byte_budget` ∈ [1,16384], `offset` ∈ [0, len(body)]; `search_capture` `limit` ∈ [1,200].
- **CA7 closed**: valid-JSON non-object history lines are skipped at replay instead of bricking every restart.

### Changed
- `/context` gains: history budget, calibrated estimate of the next request, multiplier, compaction batch state and mode.
- `Conversation` gains an optional `compactor` field; `get_messages_for_api` delegates to it when wired. Standalone `Conversation` (compactor=None) behavior is unchanged, byte for byte.

### Migration for consumers
- None required for signatures: `get_messages_for_api` and `record_usage` keep their signatures and shapes; PARE and PAL run unmodified on 1.14.0. Adopting compaction is a version bump + pin move (PARE pins 1.13.0 today); handling `ContextOverflowError` as a wire Error is consumer-side (spec §11.3). Note: consumers hard-code 4096 request caps while budget math subtracts `max_response_tokens` — aligning them is a consumer-side follow-up.
```
Date line: use the actual execution date.
- [ ] **Step 2: Bump `pyproject.toml` version to `1.14.0`.**
- [ ] **Step 3: Final verification.** `.venv/bin/python -m pytest -q` → all green; record final counts in the completion report:
```bash
git add CHANGELOG.md pyproject.toml
git commit -m "release: 1.14.0 — token-budgeted context compaction"
```
- [ ] **Step 4: Tree check** — `git status --porcelain` empty; full suite green.

---

## Plan Self-Review — Spec Coverage Map

| Spec requirement | Task |
|---|---|
| §3.1 Estimator + calibration | Task 3 (+11 wiring) |
| §3.2 Policy, batch, Q13 pair snapping | Task 4 |
| §3.3 Summarizer port + InferenceSummarizer | Task 6 |
| §3.4 Runner + confirm chain | Tasks 2, 7, 8 |
| §4 Data flow + deferred execution | Tasks 7, 8 (9 wiring) |
| §4 Compaction block (bounded notice) | Task 7 (`_render_notice`, ref cap 8, preview cap) |
| §4 Oversized in-place stub | Tasks 4, 7 (test), 8 (spill-stub) |
| §4 Replay budget + hash-keyed markers | Tasks 10 (replay), 5 (hash keying) |
| §4 Non-request calls rule (fact-check) | Task 7 (`assemble` applies uniformly; an empty system_prompt shrinks the estimate — under-fire only) + §11 record |
| §5 Budget arithmetic + config | Tasks 1, 7 (`history_budget`, `reserve_estimate`) |
| §6 Ladder A/C/B + rules 2/3/4 | Task 7 code, Task 8 tests |
| §7 Markers + `clear()` symmetry | Tasks 5, 9, 10 |
| §8 `ContextOverflowError` | Task 7 |
| §9 `/context` | Task 12 |
| §10 Recall clamps | Task 13 |
| §12 Permissions (X9) | Task 5 (`append_marker`), Task 10 tests |
| §13 Test plan | every task's Step 1/4 + Task 8 |
| §14 Ledger rows | as mapped above |
| CA7 (audit) | Task 10 |
| CP8 (kept out) | nothing — spec §15; the only store addition is `confirm` (Task 2) |

**Known limitations (accepted, recorded):**
- Notice counts can overstate after restart when a `stub` marker was subsumed in-session by a later spill; the in-session prune (Task 5 `apply_markers`) is best-effort — counts are advisory text.
- `enforce_replay_budget` estimates the window alone (the system prompt is unknown at replay) — deliberately under-tight; assembly re-tightens on the first call.
- Duplicate identical messages make content-hash range matching earliest-first — accepted (bounded ambiguity, notice-level impact only).
- Calibration uses the most recent served estimate as denominator; interleaved usage reporting across tool-loop rounds is approximate by design (IN3).

## Execution Handoff

Task 0 MUST run first (it commits the uncommitted Wave 3.5 tree that every diff depends on). If `git status --porcelain` at Task 0 Step 2 shows anything beyond the listed inventory, STOP — the tree is not the one this plan was written against.

Two execution options:
1. **Subagent-Driven (recommended)** — fresh subagent per task, review between tasks (superpowers:subagent-driven-development).
2. **Inline Execution** — executing-plans, batch execution with checkpoints.
