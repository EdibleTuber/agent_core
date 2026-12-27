---
title: Token-budgeted context compaction — design
date: 2026-12-20
status: operator-reviewed 2026-12-20 (fact-check findings folded; execution model settled; CP8 slice kept out); ready for implementation planning
source_audit: docs/audit/2026-12-16-context-assembly-findings.md
prerequisites: Wave 3.5 fixes landed in working tree (CP2 rollback, CA6 config validation, CP6 writer-startup logging+drain, X9/CA3 owner-only permissions, CP7 capture-failure surfacing); suite measured 1189 passed / 9 skipped
---

# Token-budgeted context compaction

## 1. Problem

No token or byte budget exists anywhere on the assembly path (finding CA4 / register Q14).
`Conversation.get_messages_for_api` returns system + window verbatim; `_truncate` bounds
message COUNT only; `config.context_window_tokens` is read nowhere; overflow surfaces as a
raw `HTTPStatusError` (or, batch mode, laundered into "unavailable" — IN1). Recall is
unclamped (CP5 / Q20). `/context` is diagnostic only (CA4). Window content is unbounded in
size, so a depth-bounded window can still exceed the model's context.

## 2. Decision record (settled in brainstorming, 2026-12-20)

| # | Decision | Rejected alternatives |
|---|----------|-----------------------|
| 1 | Library-enforced budget at the `get_messages_for_api` choke point | consumer-invoked `compact()` API (a bound only if consumers remember to call it) |
| 2 | Eviction ladder A→C→B: spill-to-capture-store (primary) → model-written summary (no store) → deterministic drop | drop-only; summary-first |
| 3 | `history.jsonl` stays append-only and complete; compaction recomputed at assembly; per-channel `compactions.jsonl` markers | rewriting `history.jsonl` (CA2 resurrection shape); no persistence |
| 4 | Reanimate `context_window_tokens`; chars/4 estimate calibrated by real `prompt_tokens` | new `context_budget_tokens` field; pure byte budget |

Structural precedent (not copied, converged): opencode compaction (budget-triggered
replacement at assembly, preserved tail, trigger margin ~75%, full history kept on disk).
Divergence: opencode's primary payload is the model summary; ours is the searchable capture
store, summaries are the degraded path.

## 3. Components — new module `agent_core/compaction.py`

Four units, one concern each:

1. **`Estimator`** — pure. `estimate_messages(list[dict]) -> int` via chars/4 (precedent:
   `utils/sanitizer.py`) over serialized role + content + tool_calls. Per-channel calibration:
   the estimate of a served request is stashed; when `Agent.record_usage` (`agent.py`) later
   receives that channel's real `prompt_tokens`, the ratio becomes a multiplier on that
   channel's future estimates. Absent usage (IN3: streamed tool-call turns carry none) the
   multiplier stays 1.0.
2. **`CompactionPolicy`** — pure decision, per channel. Given estimates + config + window:
   which oldest BATCH to evict — batch = oldest whole exchanges, at most
   `compaction_batch_turns`, boundary snapped by `_is_valid_window_start` so tool-call pairs
   never split (Q13 fold) — and which mode (spill / summarize / stub-drop).
3. **`Summarizer` port** — `async (evicted: list[dict]) -> str | None`, injectable. Default
   implementation: input pre-trim (per-message head slice 512 chars, total cap 16_384 chars),
   `agent.inference.complete` with `max_tokens=compaction_summary_max_tokens`, attributed
   text out; ANY failure returns `None` (→ mode B). Consumers can inject their own or `None`.
4. **`CompactionRunner`** — the only I/O unit. Per evicted batch: writes one capture record per
   evicted turn, confirms each, then appends one marker line per batch to the per-channel marker
   file (§7). Summaries are also stored as capture records (searchable). Confirmation preserves
   the CHANGELOG 1.11.0 published-rule chain (`ref = await store.write(record)` followed by a
   post-write confirmation await) but the confirmation READ is routed to the store's writer
   thread via a new `CaptureStore.confirm(ref)`: it awaits the pending-write future and reports
   committed-row existence with no `SELECT` on the caller connection and no body/blob read.
   Confirming via plain `store.get` would `read_text` the full just-spilled blob on the caller
   loop (`_get_sync`, store.py:242-249) — re-introducing exactly the on-loop stall 1.11.0
   created the writer thread to remove (measured 0.401s, CHANGELOG:150-156). All awaits run
   inside the scheduled compaction task (§4 execution model), never inside the sync choke point.

Conversation changes are minimal: `ChannelStore` wires a `CompactionRunner` into each
`Conversation` at construction. `add_*`, `_truncate`, and the append-only `history.jsonl`
write path are untouched. Compaction fires inside `get_messages_for_api`.

## 4. Data flow

Steady turn: `add_*` (unchanged) → `get_messages_for_api(system_prompt)` estimates the
prospective request → within budget: verbatim passthrough (today's behavior, zero added
cost) → over budget: policy plans a batch, runner executes (memory `_messages` evicted —
memory can never grow unbounded between calls — disk untouched, capture records + marker
written), then assembles `[system] + [compaction block] + kept window` → consumer forwards
verbatim (untouched) → `record_usage` calibrates.

### Execution model (deferred execution)

`get_messages_for_api` stays `def` and contains no awaits: on a running loop it is a
synchronous, uninterruptible critical section (this also forecloses CA1-style interleaving at
the choke point). Over budget, it plans and evicts synchronously and SCHEDULES the I/O:

- **Loop running on the caller** (the normal case for both consumers — `asyncio.get_running_loop()`
  succeeds even from a sync frame inside a coroutine): schedule the compaction task on that loop.
  The task runs the §3.4 write+confirm chain, then the marker append. The current call assembles
  from confirmed state only: pending ranges render as count-only notices (B-mode text).
  Confirmation completes in milliseconds, so the batch's notice carries refs or summary previews
  from the next assembly onward — §4's "assembled fresh per call from markers" makes the upgrade
  automatic.
- **No running loop** (standalone `Conversation`, tests, sync CLI): run the runner inline via
  `asyncio.run()`; confirmation lands within the call and refs are immediate.

Eviction from `_messages` happens at plan time in both cases (memory can never grow unbounded
between calls). The first over-budget turn never blocks the loop and never ships an unconfirmed ref.

Compaction block: a system-role message (passes `_is_valid_window_start`; valid mid-window
for llama.cpp templates) assembled fresh per call from markers, never persisted to history.
Bounded text: count compacted, capture refs and/or stored summary preview per mode. Ref list
capped (8 + "more via search_capture"); summary preview capped by
`compaction_summary_max_tokens` chars/4.

Oversized single message (a 32KB tool dump inside a small window): spilled and stubbed IN
PLACE — the tool message keeps its role and pair structure, its content becomes a bounded
stub pointing at the capture ref.

Replay (`channels.py`): budget-aware truncation in addition to count truncation, so the
first post-restart request cannot re-overflow. Markers load at replay; ranges key on content
hashes of messages, not line positions (CA7: skipped malformed lines shift positions, never
hashes).

Non-request calls of the choke point also compact: every `get_messages_for_api` call applies the
same budget check whatever the caller's intent. An empty `system_prompt` argument (PAL's
`recent_turns = conv.get_messages_for_api(system_prompt="")[-6:]`, pal/agent.py:490,:523,:577,:593,
feeding scanner.maybe_scan) under-estimates the reserve relative to the eventual real request —
safe direction: such calls may under-fire, never over-fire. Slicing interactions (`[-6:]` can
include the compaction block once a compacted window shrinks) are consumer-side slice hygiene,
recorded here; §11.1 already classifies them.

## 5. Budget arithmetic and config

`history_budget = context_window_tokens − max_response_tokens − estimated_reserve − context_safety_margin_tokens`

- `estimated_reserve` = calibrated-estimate(system prompt + serialized tool schemas) — the
  components that travel. The wired `CompactionRunner` holds the agent reference and supplies
  the schemas component (via `tool_executor.schemas()`); the system-prompt component is the
  argument `get_messages_for_api` receives. Scratchpad counted ONLY if a consumer ships it
  outside the system prompt (§11 fact-check).
- The safety margin absorbs chat-template overhead (counted by llama.cpp, not by
  OpenAI-shaped clients) and estimation error.

New `BaseConfig` fields (env-loaded like the rest): `context_safety_margin_tokens=1024`,
`compaction_batch_turns=8`, `compaction_summary_max_tokens=400`. Reused:
`context_window_tokens` (finally read), `max_response_tokens`, `history_depth`.

Precedence: budget always wins over depth — the window may hold FEWER than `history_depth`
messages after compaction; depth never buys retention past budget. Existing depth semantics
(CA5 floor-not-ceiling fallback; CA6 validation landed) otherwise untouched.

Amended 2026-12-27 (1.14.3): with a compactor wired, `history_depth` no longer truncates the
window. The token budget is the only bound. Depth still applies when `compactor` is None.

## 6. Eviction modes and the degradation ladder

- **A — spill + notice (primary).** Store bound. One capture record per evicted turn,
  confirmed per §3.4; marker written; window gets the ref-carrying notice.
- **C — model summary (no store bound; PAL's normal mode).** Batched, never per-turn (the
  batch trigger amortizes one summary over several turns). Input pre-trimmed, output capped.
  The summary is attributed, explicitly-labeled context — never styled as assistant speech.
- **B — deterministic drop (floor).** Content survives on disk in `history.jsonl` only;
  notice states turns were compacted without refs.

Ladder rules — compaction may degrade, but never fails a turn:
1. Store bound → A.
2. Spill write fails or fails confirmation (`confirm` after `write`, §3.4) → this batch becomes B,
   logged with channel and count. (CP2's landed rollback guarantees a failed spill cannot
   poison the next capture; CP6's landed logging makes store faults visible.)
3. No store → C if a summarizer is wired (agent_core's default is wired from
   `agent.inference`; a consumer gets C with zero code change). Summarizer error/timeout/
   `None` → B.
4. Marker append fails → batch completes in A mode for this session (in-memory marker state),
   logged loudly; after restart the range may re-compact; earlier orphaned copies remain
   FTS-findable.

## 7. Persistence and markers

`<vault>/_channels/<agent>/<channel>/compactions.jsonl`, append-only, owner-only (0o600 file
in the 0o700 chain created by the landed X9 pattern — os.open + fchmod at creation).

Record shape: `{"kind": "spill"|"summary"|"stub"|"drop", "first_hash": str, "last_hash": str,
"count": int, "refs": [...], "summary_preview": str?}` — `first_hash`/`last_hash` are content
hashes of the range's boundary messages (stable across replay's line-skipping). The capture
records are the recall payload; the marker is the window-reconstruction payload (restart must
not require store I/O to rebuild the notice).

`clear()` truncates the marker file alongside `history.jsonl` (same resurrection trap as CA2:
a failed truncate must not resurrect compacted ranges).

## 8. Error handling

New exception: `ContextOverflowError` (the design's only one). Condition: the irreducible
window — last exchange, in-place-stubbed oversized messages, reserve estimate, max response
tokens — still exceeds `context_window_tokens`. Raised from assembly BEFORE sending: names
the config keys and the largest component; never returns `[]`; never fires a request the
server will 400. Mapping to a wire Error message is consumer-side (§11).

All other failures follow the §6 ladder and are logged. Compaction adds no path that can
raise into `add_*`.

## 9. `/context` upgrade (Q15)

`/context` gains: the channel's `history_budget`, the current calibrated estimate of the
next request, the mode ladder state, and compaction/marker counts — turning the diagnostic
into a budget report. Existing byte measurements stay.

## 10. Recall-side requirements (Q20)

Compaction makes recall the recovery mechanism, so its bounds land in the same wave:
`read_capture` clamps `byte_budget` to `[1, 16384]` and `offset` to `[0, len(body)]`;
`search_capture` clamps `limit` to `[1, 200]`. The compaction notice and in-place stubs
reuse `capture/stub.py`'s bounded-stub machinery.

## 11. Consumer contract (PARE / PAL)

Normative:
1. `get_messages_for_api` is the only path from window to inference payload. Direct
   `.messages` use on a request path is a contract violation to be closed in the consumers'
   own waves.
2. Signatures and return shapes are unchanged: `get_messages_for_api` still returns
   `list[dict]`; both consumers run unmodified after this lands.
3. `ContextOverflowError` → Error-message mapping is consumer-side.
4. Scratchpad counts against reserve only when shipped outside the system prompt.

Fact-check results (run 2026-12-20; full record:
docs/superpowers/specs/2026-12-20-compaction-factcheck.md):
- (a) FALSE for PAL, clean for PARE. Named violation: the `Learn` command,
  `pal/commands/domain.py:332` `messages = conv.messages`, serialized into a prompt and sent via
  `inference.complete` (:358-365) — bypasses the choke point; closed in PAL's own wave per §11.1.
  No direct `_messages` use in either consumer.
- (b) CONFIRMED: both consumers embed the scratchpad inside the system prompt
  (pare/agent.py:388-399, pal/agent.py:384-403); §11.4 holds — it is never a separate reserve
  component.
- (c) CONFIRMED: `record_usage` at pare/agent.py:616,:633,:849 and pal/agent.py:477,:509,:563;
  the deliberate skip of usage on streamed tool-call segments matches IN3.
- Carried into the plan: PARE pins agent_core at v1.13.0 (HEAD 1.13.1) — compaction ships as a
  version bump and consumers adopt on the pin move (release hygiene). Consumers hard-code the
  request cap (PARE `MAX_TOKENS = 4096`, pare/agent.py:609; PAL literals at pal/agent.py:475,
  :500,:561) while §5 subtracts `config.max_response_tokens` — equal today by coincidence;
  alignment is a consumer-side follow-up.

Consumer follow-ups (own plans, not this spec's scope): PAL adoption of the capture store
(makes mode A available there; mode C then becomes a genuine fallback); PARE/PAL handling
of `ContextOverflowError`.

## 12. Permissions and hygiene

Marker file and directory chain inherit the shipped owner-only contract (audit.py pattern:
`mode=` AND `chmod` AND `os.open`+`os.fchmod`) — no new permission surface. Per-launch
channels mean per-channel marker files; GC of stale channels is a ledger follow-up, out of
scope.

## 13. Test plan

Baseline to hold: current suite (measured 1189 passed / 9 skipped after Wave 3.5).

New `tests/test_compaction.py`, all model behavior faked: Estimator and calibration
multiplier; policy batch planning (pair integrity across every eviction, budget-over-depth
precedence); the full ladder edge-by-edge (A with fake store; C with fake summarizer;
write-OK-confirm-fails → B; summarizer `None` → B; marker-append failure); oversized-single-
message in-place stub with pair integrity; `ContextOverflowError` both ways (fires when
irreducible; does not fire when stubbing saves it); within-budget passthrough is zero-cost
(no marker, no spill, no summarizer call); hysteresis (one over-budget event compacts one
batch; subsequent under-budget turns do nothing).
 Deferred execution: with a loop running, an over-budget event schedules rather than blocks
(first-notice count-only, refs appearing only after confirmation completes); in a no-loop
context inline execution confirms within the call. `CaptureStore.confirm` covers
committed / failed / unknown refs (failure → B, §6.2).

`tests/test_channels.py` additions: budget-aware replay truncation; marker loading; CA7
case (skipped malformed line does not shift a hash-keyed range). `clear()` truncates markers.

`tests/test_conversation.py` addition: `Conversation` with no wired compactor behaves
byte-identically to today (the standalone dataclass stays usable).

Default `InferenceSummarizer`: input pre-trim bounds and `max_tokens` set, verified against
a fake inference client.

## 14. Held ledger requirements (design constraints, not isolated patches)

- Q13 pair-boundary rule in the policy (§3.2).
- Q15 `/context` (§9).
- Q20 recall clamps, same wave (§10).
- O2 all compaction state per-channel.
- O4/CP2 hard ordering — landed in Wave 3.5; spill confirmation builds on it.
- CP1 confirm-before-stub rule on every spill (§3.4).
- CA7 hash-keyed marker ranges (§7).
- CA2: compaction adds no `add_*` write path; `clear()` symmetry for markers (§7).
- IN3 calibration degrades gracefully; fixing IN3 improves calibration.
- X9 permissions pattern on the marker file (§12).

## 15. Out of scope

Model-quality tuning of summaries; stale-channel GC; full async split of capture read paths (CP8): `search`/`recent`/`delete`/`purge`/`total_bytes`
remain synchronous; the scoped CP8 slice (search/recent off the loop) is its own small wave
after compaction lands. The only in-scope store addition is the compaction confirmation
primitive (§3.4), and deferred execution (§4) keeps the compaction path itself loop-free; IN1 server-overflow laundering cleanup;
consumer-side fixes (own plans per repo); PAL capture-store adoption.
