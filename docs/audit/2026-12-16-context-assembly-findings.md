# agent_core Wave 3 — context-assembly audit findings (2026-12-16)

Repo: `agent_core` @ `97e12c4` (main, tag v1.13.1), tree clean before and after.
Drift note: PARE pins `agent_core @ v1.13.0`; this checkout is two commits ahead
(`c60cf97`, `97e12c4` — the `workers/audit.py` owner-only tightening). Recorded,
not re-audited.

Method: four scoped reviewer dispatches, one surface each — assembly core
(`agent.py` + `conversation.py`), `inference.py`, `reasoning.py`, `capture/` —
read-only, single-surface rule, SETTLED blocks enforced. EVERY reviewer claim was
re-adjudicated by synthesis against the source; each finding below cites lines
personally re-read at HEAD. Reviewer categories normalized to A/O/Q/D/S/W/X.
The PARE `opencode run` reviewer harness was not reachable from the planning
seat (bash allowlist); returns were persisted via subagent reports instead of
`docs/audit/qwen/returns/`. Register filing in PARE's `docs/audit/findings.md`
(mkcarry/mkctx closeout) is deferred to the operator.

Test baseline measured after adjudication: `.venv/bin/python -m pytest -q` →
**1179 passed, 9 skipped** in 56.57s.

Settled — checked, not re-filed:
- `capture/project.py` `$HOME` stop-order is deliberate and accurately documented (`:8-10` matches `:15`).
- `close()` `join(timeout=5.0)` is the R4 durability drain; expiry loss IS logged with the queue count (`store.py:259-268`).
- Audit-log permission looseness already fixed (`c60cf97`/`97e12c4`).
- `store.open` 0o700/0o600 modes are intentional contract (`store.py:91-94`, mirrored at `workers/audit.py:24-29`).
- Timeouts deliberately excluded from the inference retry set (`inference.py:28-30`).

## Assembly core — agent.py, conversation.py (8 findings)

CA1 [O][Medium] Concurrent turns on one channel interleave into the same Conversation and orphan a tool result mid-window.
`daemon.py:119-127` spawns a task per message and the per-connection read loop continues while tasks run, so pipelining on ONE connection (or two connections sharing the default `cli-default` channel, `daemon.py:28-31`) drives two handlers appending into the cached Conversation (`channels.py:49-50`). `_is_valid_window_start` (`conversation.py:82-90`) only guards the window's first message; under interleaving `asst_tc(A), user(B), asst_tc(B), tool(A), tool(B)` a truncation window can hold `tool(A)` without its `assistant(tool_calls)`. `daemon.py:45-47` declares `_chat_tasks` reserved for the "deferred per-channel preemption safety fix" — unused at Phase E. Mechanism verified by reading; the interleaved trace is simulated, not executed.

CA2 [Q][Medium] A failed history write escapes `add_*` and skips `_truncate`.
`conversation.py:31-33` (`mkdir`/`open`/`write`) has no guard; on OSError the message is already in `_messages` (`:37`) but `_truncate()` (`:39`) is unreachable, so a persistent fault grows the window past `history_depth` while the turn dies with `<Type>: <msg>` (`daemon.py:167-172`). `clear()` (`:77-79`) empties memory before truncating the file: a failed `write_text("")` leaves a "cleared" conversation resurrect via replay.

CA3 [X][Medium] Channel history JSONL and its parent directory are umask-default.
`conversation.py:31-33` does `mkdir(parents=True, exist_ok=True)` and `open("a")` with no mode on the unbounded transcript file, while the repo's own contract precedent for the same class of data is owner-only: `workers/audit.py:8-11,58-59` ("PERMISSIONS ARE PART OF THE CONTRACT"; measured 0o775/0o664 under umask 0o2 per c60cf97) and `capture/store.py:91-94`. No repo document states a policy for history files.

CA4 [Q][Medium] No token or byte budget exists anywhere on the assembly path.
`get_messages_for_api` (`conversation.py:69-71`) returns system + window verbatim; `inference.py:241,:307` forward `messages` unchanged. `_truncate` (`:92-114`) bounds message COUNT only. `config.context_window_tokens` (`config.py:34`) is read nowhere in agent_core (repo-wide grep: definition, CHANGELOG prose, one default-assert test). `/context` reports `history_bytes` diagnostically (`_builtin_impls.py:570-572`).

CA5 [W][Low] "truncated to `history_depth`" / "bounded window" (docstring `:3-6`) is contradicted by the fallback.
`:108-113` scans backwards from the cutoff, so the window may be LONGER than depth; pinned by `test_conversation.py:105-118` (depth 4 keeps 7). `history_depth` is a floor on start placement, not a maximum.

CA6 [D][Low] Negative `history_depth` is accepted and crashes every turn.
`config.py:33,:54` apply plain `int(raw)` with no validation; `history_depth=-1` makes the fallback scan index `len` → IndexError inside `_truncate` (`conversation.py:110`), surfaced to the client without naming the config value. `depth=0` is fine (keeps exactly 1).

CA7 [Q][Low] A valid-JSON non-object line in history bricks replay.
`channels.py:84-92` catches only `JSONDecodeError` and appends whatever `json.loads` produced; a bare string within the last `depth` messages raises AttributeError in `_is_valid_window_start` (`conversation.py:86-88`), repeated at every restart; `channels.py:68` "Safe on bad data" overstates. Reachable only via externally corrupted history.

CA8 [W][Cosmetic] `agent.py:6-7` manager enumeration omits `fetcher`/`tool_approval_registry` (set at `runtime.py:97,:112-115`) while `agent.py:65-67` in the same file includes them.

## Inference transport — inference.py (5 findings)

IN1 [W][Medium] Batch mode launders every `HTTPStatusError` (400 overflow, 404, 409) into `BatchUnavailableError`.
`inference.py:147-148,:207-208` → outer `except` `:177-180,:222-224` → label "cannot reach the batch backend" contradicts the docstring (`:34-35`: "connection error, repeated 503, or timeout past retries"). Consumer `learning_scanner.py:101-103` silently skips. Zero `is_batch` coverage in `tests/test_inference.py` (only occurrence in tests/: `test_learning_scanner.py`). A permanent request-side failure is indistinguishable from an outage.

IN2 [Q][Low] `complete()` discards `finish_reason` (`:253-254`; `CompletionResult` `:66-71`): a non-stream completion capped at `max_tokens` looks whole. Asymmetric with `stream()`, which captures it (`:347-348`) and delivers it via `StreamEnd` (`:400-403`).

IN3 [Q][Low] Streamed tool-call turns deliver usage nowhere: usage is only logged (`:379-384`), the yielded `list[ToolCall]` (`:397`) carries none, and `StreamEnd` is text-path only (`:398-404`). `agent.record_usage` no-ops on None → `/context` undercounts the most common turn kind. Non-streaming tool_calls DO carry usage (`:275`).

IN4 [Q][Low] `Retry-After` is parsed numeric-only (`:153,:210`); an RFC HTTP-date raises ValueError that escapes both the inner (`:159`) and outer (`:177,:222`) handlers and is not even converted for batch clients. Low reachability (llama-server sends numeric).

IN5 [W][Cosmetic] `BatchUnavailableError` docstring says "timeout past retries" (`:35`), but timeouts are never retried (`:28-30`) and the first timeout converts immediately (`:177,:222`).

## Reasoning control — reasoning.py (5 findings)

RE1 [D][Low] The `qwen3` family key (`:25`) matches no model name this repo configures or references.
`_identify_family` is exact-prefix and case-sensitive (`:31`): config default `"Qwen3.5-35B-A3B-Q4_K_M"` (`config.py:31,:44`) → None; ecosystem names `"qwen-3.8"`/`"qwen-3.6"` (`test_model_command.py:67,:159,:196,:261`) → None; only the test fixture `"qwen3-35b-a3b-q4_k_m"` (`test_reasoning.py:28,:64`) matches. Today the delta is nil because `case "qwen3": pass` (`:43-44`) equals `case None` — the exposure is latent: when the arm is implemented, every real model name lands in `None`. (Reviewer filed this [X]; reclassified D — no security content.)

RE2 [D][Low] `_ConversationLike` Protocol (`:12-19`) is narrower than `decide_mode`'s actual tolerance (`getattr(..., None)` + `isinstance`, `:56-61`), which `test_reasoning.py:134-138` pins. The Protocol is never enforced.

RE3 [W][Cosmetic] The qwen3 `pass` arm has no recorded intent in docs/specs/CHANGELOG — only commit 7d0cea6's message and the test name `test_shape_request_qwen3_noop_for_now`. Reader cannot distinguish "unimplemented" from "intentionally inert".

RE4 [Q][Low] `shape_request` copy semantics undocumented: `dict(body)` (`:37`) is shallow (messages and nested values alias the caller's objects); the `dict(chat_template_kwargs)` copy (`:38-39`) runs for every family, including no-op arms, and raises TypeError on a non-mapping value. No test feeds a non-dict `chat_template_kwargs`.

RE5 [D][Low] Tri-state drift: `Agent.decide_mode` documents "on/off/auto" (`agent.py:163-167`) and delegates to `reasoning.decide_mode`, which can only return on/off (`:55-61`); a subclass returning "auto" reaches `shape_request` as `enable_thinking=False` (`:42`). Default path is coherent (`/think auto` pops the override → off).

## Capture — capture/ + wiring (15 findings)

CP1 [O][Medium] Substitution discards the payload before the write is confirmed.
`layer.py:62-74` awaits only the ENQUEUE (`store.write` returns ref after put, `store.py:207-209`), then unconditionally swaps a >budget body for a ≤512B stub. A writer failure (`store.py:126-130`) is logged and put on the future — which nothing in this path awaits. The model later gets `{"expired": True}` (`tools.py:64-66`): a lost write is indistinguishable from a purge. This violates the library's own published rule, CHANGELOG 1.11.0:183-188 ("chain `ref = await store.write(record); await store.get(ref)`").

CP2 [O][Medium] Failed insert leaves the writer connection's implicit transaction open.
`_insert_record` (`store.py:158-188`): INSERT `:162`, blob `:174-181`, UPDATE `:182`, FTS `:184`, single commit `:188`; NO rollback exists anywhere in `capture/`. In CPython sqlite3 legacy isolation, a statement error does not roll back earlier statements in the implicit transaction: the NEXT successful write's commit persists the failed record's partial row. Semantics inferred from documented CPython behavior; a confirmation test is recommended (not written — audit changes no code).

CP3 [O][Medium] Blob orphaned permanently when failure lands after `write_bytes`.
Unlink guard covers only OSError from `write_bytes` itself (`:175-180`). If FTS (`:184`) or commit (`:188`) fails and the transaction is rolled back, `{seq}.bin` survives with no row naming it; `total_bytes`/`delete`/`purge` reach blobs only through rows (`:292,:300-303`); nothing walks `blobs/`.

CP4 [O][Medium] `total_bytes` bounds a fiction.
`SUM(LENGTH(body))` (`:297`) counts CHARACTERS for the TEXT column (real bytes for blob files only, `:300-303`); FTS5 always stores the FULL body of every row (`:183-187`) and those postings live in the DB file, counted nowhere; no VACUUM anywhere in agent_core (grep zero). Byte-bounded `purge` never shrinks the file.

CP5 [Q][Medium] `read_capture` "byte_budget" is a character window and unclamped.
`tools.py:68-76` slices `str` by `offset:offset+budget`; 3072 nominal can be ~9KB UTF-8; `10**9` is accepted. `search` `limit` likewise unclamped except `recent` (`:34-36`). The recall path's only size gate is the model's own restraint.

CP6 [A][Medium] Writer-thread startup failure is invisible and strands writes forever.
Connect + PRAGMAs (`store.py:111-114`) sit OUTSIDE the `try:` at `:115`: failure escapes to the default `threading.excepthook` (nothing installed — grep zero), never the logger. Already-queued futures never resolve → `await future` in `get()` (`:212-214`) parks forever; `_pending_writes` grows unbounded (unbounded `SimpleQueue`, `:81`). New writes ARE guarded (`:203-204`), so the silent loss is confined to queued items, which are not individually logged.

CP7 [O][Medium] A capture-layer failure is reported as a tool failure for a tool that already ran and was audited.
`risk_pool.py:525-541`: `_execute_and_audit` completes, then `maybe_substitute` runs with no `try`; `store.write` raises RuntimeError for a dead writer (`store.py:203-204`), and `open_memory()` inserts inline, unguarded (`:201`). `tool_factory.py:69-72` converts everything to `"<tool> call failed: <exc>"` — the model is told a completed, side-effecting, audited dispatch failed.

CP8 [A][Medium] Only the INSERT moved off the loop.
`get`/`search`/`recent`/`delete`/`purge`/`total_bytes` are synchronous sqlite + file I/O on the caller's loop (`store.py:218-223` whole-blob `read_text`, `:250` FTS `SELECT c.*`, `:274-293`, `:296-304`, `:306-334`; `purge` recomputes `total_bytes()` per deleted row, `:317`). CHANGELOG:150-156 (measured 0.401s stall) is the very reason the writer thread exists.

CP9 [Q][Low] `_get_sync` raises FileNotFoundError for a spilled row whose blob is gone (`:222-223`), aborting delete/purge mid-run and converting the intended `{"expired": True}` into an exception string.

CP10 [W][Low] `_pre_write_hook`'s contract lives only in a test (`store.py:121-125`; semantics: runs per item on the writer thread, exception swallowed, insert proceeds anyway — `test_store_async.py`). A public kwarg of `open()` a consumer could misread as a blocking gate.

CP11 [Q][Low] `normalize_addrs` regex (`shape.py:6,:42-48`) silently drops hex runs of 17+ digits (greedy `{4,16}` then backtracks into `\b` failure) and `0X`-prefixed tokens (group is lowercase-only), while indexing ordinary 4-16-hex words as addresses after zfill.

CP12 [Q][Low] `search_capture(field=…)` without `contains` silently drops the filter (`store.py:238` applies it only under `if field and contains`): unrelated latest-N rows are returned labelled as matches.

CP13 [W][Cosmetic] `is_substantial` (`shape.py:51-65`) is dead code described as "retained as a relevance signal for ranking / retrieval-side use"; grep finds only definition + tests.

CP14 [Q][Low] `project_marker=""` (legal value) matches every directory: guard is `marker is not None` (`project.py:11`), `Path(d)/""` normalises to `d` (`:17`) → `capture.db` in the nearest existing ancestor, `is_project=True`, bypassing the marker convention.

CP15 [Q][Low] Write and read paths resolve the store differently: the layer may use a per-turn `store_provider()` (`layer.py:39-43`) while `search_capture`/`read_capture` read `ctx.agent.capture_store` (`tools.py:29,:61`). A provider-using consumer can capture into one store and search another. No production wiring in-repo; open question for PARE-side check.

## Assembly accounting (measured, for the compaction design)

1. Wire in: message → `resolve_channel_id` (default `cli-default`) → cached per-channel `Conversation` (depth default 50, `config.py:33` → `runtime.py:98-102` → `channels.py:56-59`).
2. Appends: only the four `add_*` methods (append → persist JSONL → truncate); agent_core itself never calls them (package grep) — the chat loop lives in PARE/PAL.
3. Truncate: count-only; keeps tool-call pairs intact; fallback may exceed depth; window content unbounded in size.
4. Out: `get_messages_for_api` = system + window copy, forwarded verbatim into the payload (`inference.py:241,:307`). `max_tokens` caps only the response (`:249-250,:318-319`).
5. The only size disciplines today: builtin shell-style tools cap output at 32KB (`tools/_shell_helpers.py:12`); capture substitution swaps worker results above consumer-supplied `inline_budget` for a ≤512B stub (default on for every model-facing worker call, `risk_pool.py:454-455`); recall is model-initiated only (nothing re-enters Conversation automatically) and is unclamped (CP5).
6. Growth that nothing bounds: `history.jsonl` (unbounded, CA3), the capture store (no in-library purge caller; byte bound is payload-only per CP4; orphan blobs CP3), FTS postings (CP4).
7. Overflow today: server 400/500 → raw `HTTPStatusError` (body unread), batch mode laundered to "unavailable" + silent skip (IN1). No typed overflow signal anywhere. `context_window_tokens` is a dead knob (CA4).
8. Usage accounting exists (Usage from server) but streamed tool-call turns never hand it over (IN3); `/context` is diagnostic only.

## Open items (out of this wave's scope)

- Consumer-side (PARE repo): `handle_chat` add_* sequencing (CA1/CA2 blast radius), `inline_budget` value, whether `close()`/`purge` are ever called and with which bounds, `store_provider` usage in production (CP15), real deployed model-name strings vs RE1.
- Whether the live manager reports overflow as 400/500/413 (IN1 treatment is status-agnostic; only the batch laundering matters and it is confirmed).
- CP2 confirmation test (sqlite legacy-isolation partial-commit) — recommended for the next session.
- Register filing into PARE `docs/audit/findings.md` + mkcarry/mkctx closeout: operator's call.
- The four dispatch returns exist only inside the synthesis session transcript; the canonical distilled record is this file.

## Addendum — post-dispatch probes, measurements, errata (2026-12-16)

- **CP2 CONFIRMED** by characterization probe `tests/capture/test_cp2_partial_commit_probe.py` (v3, PASSED; suite with probe measured twice: 1180 passed, 9 skipped). Probe history recorded so a future reader does not trust a bad probe: v1 (read-only blobs/ dir) was repaired by `store.py:173`'s own `blobs.chmod(0o700)` — its "pass" proved nothing; v2 (dropping `captures_fts`) hit the injection correctly and incidentally proved the open implicit transaction ("database is locked" on the next DDL) but deadlocked its own repair step; v3 pre-creates the blob FILE `blobs/1.bin` at 0o400 in a writable dir (fresh table -> seq=1) — write_bytes EACCES, unlink guard does its job, exception propagates: the failed spill record's tombstone row (body NULL, blob_ref never UPDATEd, no FTS entry — invisible to `search` while the next record is searchable) was persisted by the next successful write's commit.
- **CA6 erratum:** the IndexError site is `conversation.py:111` (the fallback generator indexes `self._messages[len]`), not `:110`.
- **CA3 severity adjusted Medium -> Low** on live measurement (2026-12-16): `/home/edible/vault` 0o775, `_channels` 0o775, 84 pare channel dirs 0o775, `history.jsonl` 0o664 (28245 B), `scratch.md` 0o664, `$HOME` 0o750 — exposure is group-write only, same basis as PARE finding S5 (whose 2026-11-26 `getent` showed group `edible` memberless; re-measure at fix time). Same-class creation sites include `channels.py:53` (directories) and, outside the audited surfaces, `scratchpad.py:81-82`.
- **RE1 confirmed consumer-side:** PARE's default model is `Qwen3.6-35B-A3B-UD-IQ4_NL_XL` (`pare/config.py:30`) — fails the `qwen3` prefix on case; the family key matches no configured model in either repo.
- **CA1 live narrowing:** PARE's CLI mints a per-launch `cli-<timestamp>` channel (84 dirs measured under `vault/_channels/pare`), so shared-channel interleaving requires single-connection pipelining or shared channel ids — reduced but not eliminated.
- **Register mirror:** PARE `docs/audit/findings.md` now carries the 33 findings at provisional IDs A5-A6, O2-O7, Q13-Q25, D9-D12, W33-W39, X9 (mapping in each row's "Ledger:" tag); verified report at PARE `docs/audit/qwen/verified/w3-context-assembly.1.verified.md`.
