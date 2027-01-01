# Changelog

## [1.18.0] - 2027-01-01

### Added
- `InferenceClient.reply_stream()` yields text and reasoning as they arrive, then one `ModelReply` with the text, reasoning, tool calls, finish reason and usage. A reply cut off at `max_tokens` is marked `cut_off`, and unfinished tool arguments are not parsed. A server error or a stream that ends early raises `ReplyInterruptedError`. `stream()` and `complete()` are unchanged.
- `ThinkingChunkMessage` carries the model's reasoning to clients. The REPL prints it dimmed after a `[thinking]` label. Restart the daemon and its clients together: older clients reject the new message type.
- `agent_core.reasoning.can_turn_thinking_off(model, mode)` says whether `"off"` would change the request for a model.
- `Conversation.add_assistant_tool_calls` takes the text sent with the calls. Without it the saved record is the same as before.

### Changed
- `/think show` and `/think hide` are stored for the channel. An agent reads the setting with `agent_core.reasoning.show_reasoning`. `/think` also reports it.

### Fixed
- The REPL starts a tool line, an error or a differing answer on its own line when text was streamed before it.

## [1.17.0] - 2026-12-31

### Changed
- `URLFetcher` follows a redirect within the same site: to the address with a final `/`, from `http` to `https`, or to or from `www.`. Every address is checked for private networks before it is asked. Redirects to another site, to another port, from `https` to `http`, or from a page to the home page or a sign-in page still raise `FetchError`.

### Added
- `URLFetcher.open(url)` gives a subclass the response with the same redirect and address rules, for content that `fetch` does not read.

## [1.16.0] - 2026-12-31

### Added
- `lookup_name` finds every place an exact name appears in the vault, grouped into changed, documented, used and mentioned. `outline` lists a file's headings with their lines. Both need an inference server with the lookup and outline endpoints; with an older one they return an error that says so. An agent that does not want them can list them in `disabled_builtins`.

### Changed
- `cat`, `head` and `tail` number their lines the way `read_lines` does, so a model can cite what it read.

### Fixed
- Fetched pages keep their code samples. They were dropped without a trace when a site puts them in a `<figure>` (Jekyll), gives every line a link (MkDocs), streams them in at the end of the page (React), or has a word like `sidebar` in a Tailwind class. A sample inside a list item now starts on its own line. Pages saved earlier have to be fetched again.

## [1.15.1] - 2026-12-30

### Fixed
- `DaemonConnection.is_connected` turns false when the daemon goes away. A client that kept its connection, such as the Discord bot, failed on its first request after a daemon restart.

## [1.15.0] - 2026-12-30

### Added
- `search_vault` returns the matching `passage`, its `heading` and its `lines` when the retrieval server sends them. Results from an older server look the same as before.

## [1.14.3] - 2026-12-27

### Fixed
- `history_depth` no longer cuts the conversation when compaction is wired. The cap counts messages, so one question answered with many tool calls pushed out everything before it, without a notice to the model and well under the token budget. In a real PARE session the next question was sent with only the previous answer for context. The token budget now bounds the window, during a session and on replay. A `Conversation` without a compactor keeps the message cap.

## [1.14.2] - 2026-12-26

### Fixed
- `/think on` and `/think off` now reach Qwen3 models. Names were matched in lowercase only, so `Qwen3.6-...` matched no family, and the Qwen3 branch sent nothing. Calls that pass `reasoning="off"` now turn Qwen3's thinking off too.
- The compaction summarizer asks for no thinking. On Qwen3.6 a real session's summary came back empty, because thinking used up the 400 token limit, and the turns were dropped without one.

### Changed
- `decide_mode` returns `"auto"` instead of `"off"` when the channel has no `/think` setting. For Gemma, `"auto"` still turns thinking off. For Qwen3 it sends nothing, so the model keeps thinking and agents keep streaming, as before.

## [1.14.1] - 2026-12-22

### Fixed
- `CaptureStore` refuses a write or confirm that arrives after its writer thread has failed to start or been told to shut down. Previously a request landing before the thread exited was accepted and never answered, so `get()` or `confirm()` waited forever.
- The context size estimate keeps its calibration between requests. Each correction was computed against an already corrected estimate, so a steady real ratio alternated between the right multiplier and 1.0, and every other request was budgeted uncorrected.
- The writer startup-failure tests no longer depend on whether the thread or the first request runs first.

## [1.14.0] - 2026-12-21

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

## [1.13.1] - 2026-11-28

The audit log — the tamper-evidence trail — is owner-only, and an existing
looser one is tightened in place.

### Fixed
- **`AuditLog` (workers/audit.py)** — the audit directory and every daily
  `audit-YYYY-MM-DD.jsonl` are now `0o700`/`0o600`. `__init__` called
  `mkdir(parents=True, exist_ok=True)` with no `mode=` and `append` used
  `path.open("a")` with no mode, so both took whatever the process umask
  gave. MEASURED on the host this was found on: a `0o775` directory holding
  `0o664` files, from a umask of `0o2`.

  **Group-writable is the half that matters.** This file is what an auditor
  relies on to reconstruct what was dispatched and approved, and at `0o664`
  any member of the daemon user's group can rewrite it. World-readability
  was NOT reachable there — `$HOME` was `0o750`, so other had no `x` to
  traverse with — and no exposure beyond the group is claimed.

  The contrast is what made it a defect rather than an omission:
  `capture/store.py` already does `mkdir(mode=0o700)` + `chmod(0o700)` +
  `chmod(0o600)` for the capture store, which holds the same class of data.
  The evidentiary record specified nothing. The fix mirrors it.

  **An existing loose log is repaired, not just new ones.** `exist_ok=True`
  accepts a directory at whatever mode it already has, so a `mode=` alone
  would have closed this in the code and left it open on every host that
  had already run. The directory is chmod-ed on every `AuditLog`
  construction and each day's file is `fchmod`-ed on the descriptor, which
  also repairs a file left behind by an earlier version. `append` uses
  `os.open` with the mode applied at creation, so a new day's file is never
  briefly group-writable.

  **Historical day-files are repaired too.** `append` fchmods only the file
  it is writing, which is only ever today's, so the first version of this
  fix left every earlier day at `0o664` — and the historical trail is
  precisely what an auditor reconstructs from. `AuditLog.__init__` now
  tightens every existing `audit-*.jsonl` it finds. Verified against a copy
  of the real 19-file directory this was found on: `0o775`/`0o664` became
  `0o700`/`0o600`, all 19 files byte-identical afterwards. A file that
  cannot be chmod-ed logs a warning and does not prevent construction —
  refusing to start would turn a permissions finding into an outage.

  Note for anyone tempted to simplify: the `chmod` is NOT there for the
  umask. A umask only ever clears bits — measured, `mkdir(mode=0o700)`
  yields `0o700` under umask `000`, `022` and `077` alike. It is there for
  `exist_ok=True`.

  Reported as S5 by the PARE security audit.

## [1.13.0] - 2026-11-05

`/model` now speaks the manager's phase-5 contract, the inference client no
longer auto-swaps on a 409, and the manager's bearer token rides every manager
call.

### Changed
- **The builtin `/model` (commands/_builtin_impls.py)** — `/model` with no
  argument shows one line per slot, in the order `/status` reports them (any
  slot name; nothing names `main` or `batch`), as
  `<slot>: <loaded model or "none"> (<state>)`, ending with
  `session sends: <model>`; an endpoint without a reachable `/status` still
  falls back to the pointer line. A swap posts `{"model": name}` to `/swap`
  (plus `"target"` only when `--target <slot>` is given — slot names are the
  manager's to check, and its 400 `invalid_target` message is shown as is),
  carrying a fresh `X-Request-Id` (uuid4 hex) on every attempt. A 200 is
  reported as already loaded at once; a 202 means queued: the command then
  yields a `ToolProgressMessage` — never an interim `ResponseMessage`, since
  every reader stops at the first `ResponseMessage` and would leave the real
  outcome in the socket — and polls `/status` every 2 s until the slot the
  202 named has a `last_swap` whose `id` is this request's id (older entries
  and failed polls do not end the wait). `ok`/`already_loaded` is a success;
  `fell_back`/`failed` is an error carrying the manager's message; at the
  1500 s cap the command says the swap is still running and that `/model`
  shows its state. The session is no longer repointed after a `main` swap —
  a swap changes what a slot holds for every client, and which model this
  agent sends stays its configuration's business — so every swap report ends
  with the pointer. `list` and `default` are unchanged apart from the token.
- **`InferenceClient` no longer auto-swaps on 409 (inference.py)** — a 409 is
  handled like every other 4xx: the first response's `raise_for_status()`
  raises on both `complete` and `stream`, and no retry follows. Removing the
  automatic `POST /swap` also deletes the latent bug that counted only a 200
  as a successful swap even though the manager answers 202. The 503 and
  connection-drop retries are unchanged.
- **The manager's token (config.py, inference.py, retrieval.py, runtime.py)**
  — `BaseConfig.manager_token`, read from `<PREFIX>MANAGER_TOKEN` (an empty or
  whitespace-only value means no token; the manager's own `MANAGER_TOKEN` is
  not read), is set as the default `Authorization: Bearer <token>` header on
  the inference and retrieval clients, so every request — including retries —
  carries it. `InferenceClient.token` exposes it as a read-only property. The
  token goes only to the manager: SearXNG and the URL fetcher never send it,
  and it stays out of config reprs.
- `inference_url` and `batch_inference_url` default to
  `http://127.0.0.1:11434` (the manager's loopback port).
- **The `/model` failure messages (commands/_builtin_impls.py)** — a failed
  `/swap` POST and a failed `list` now name the exception type alongside its
  text; an httpx timeout stringifies to `''`, so a message built from the
  exception alone read blank.

## [1.12.1] - 2026-10-15

`RiskAwareToolPool` now audits the hardware worker's in-band error surface.
`_worker_error_message` recognized only the house `{"summary", "error": true}`
envelope; the hardware worker (pare-hardware-mcp) reports failures as a bare
`{"error": "<message>"}` object with `isError=False`. On a `produces=artifact`
tool such a result fell through to descriptor validation and was refused as
`validation_failed` ("descriptor is missing 'host'"), so the kit's named
diagnostics (sentinel mismatch, read-only drive, ENOSPC, collision) never
reached the model or the audit log — the exact failure the console-capture
artifact spec (§3, 2026-10-01-console-capture-artifact-design.md:70-80)
forbids.

### Fixed
- **`_worker_error_message` (workers/risk_pool.py)** — also recognizes a bare
  error object: a non-empty string `error` value with no `summary` key is
  returned (truncated to 500 chars, same as the envelope path) as the audit
  detail. A payload carrying a `summary` is left alone: such a worker has
  already made its own ok/error call through the `error is true` convention
  (e.g. frida's `execute_script` carries a script failure as result data
  under a successful `_ok` envelope).
- Net effect on a `produces=artifact` tool: the worker's error object now
  reaches the model verbatim, `ctx.artifact_descriptor` stays unset, and the
  audit row is `error` with the worker's own message — never
  `validation_failed`.
- D41 (tests/workers/test_risk_pool_artifacts.py) pins the spec §3 mandate:
  a `produces=artifact` tool returning `{"error": "…"}` surfaces `…` intact.

### Notes
- For RESULT tools the change is audit-only: a bare string error object now
  audits as `error` instead of `ok` (no such wire surface exists in the
  current fleet; the model-visible result is unchanged).

## [1.11.1] - 2026-10-01

`/help` renders as an aligned two-column table: the command column
(`/name` plus its arg spec) is padded to the longest entry plus a
two-character gap, so descriptions line up. Purely presentational — same
commands, same metadata, plain text, no markup. Fixes the wall-of-text
output in both the CLI REPL and the daemon (and therefore pare-tui).

### Changed
- **`Help.run`** — command column width computed from the longest entry
  (long arg specs like `/scratch [clear | <text>]` size the column; no
  fixed width). Empty registry still yields just the header.

## [1.11.0] - 2026-09-19

`CaptureLayer.maybe_substitute` and `CaptureStore.write`/`get` become async. The
actual sqlite write moves off the event loop onto a per-store dedicated writer
thread with its own connection (sqlite is thread-affine). A synchronous
sqlite write on the daemon loop stalled every coroutine on it for the
write's duration — measured 0.401 s late against a 0.4 s write in the
consumer (PARE Task 3) on the equivalent pane-activity path; the tool-capture
path this fix addresses is hit on every tool result during a chat turn.

### Changed
- **`CaptureStore.write(record) -> str` is now `async def`.** Ref generation
  (`secrets.token_hex(8)`) stays on the caller's thread; the sqlite INSERT +
  FTS + blob-spill + commit body runs on the store's dedicated writer thread.
  `write` returns the ref immediately after enqueueing; it does NOT await the
  write's future. `open_memory()` skips the writer thread and runs the body
  inline (a `:memory:` sqlite database exists only on its opener's connection).
- **`CaptureStore.get(ref) -> dict | None` is now `async def`.** If a write for
  `ref` is still in flight, `get` awaits its future before the SELECT — so a
  read-after-write of a just-issued ref never sees a false `None` (which
  `ReadCapture` renders to the model as "expired capture", a lie). A writer
  exception is re-raised by `get`, distinguishable from `None`.
- **`CaptureLayer.maybe_substitute(...)` is now `async def`.** Callers must
  `await` it. One production caller: `RiskAwareToolPool.call_tool` at
  `risk_pool.py:435`. `ReadCapture.run` at `tools.py:63` gains `await` for
  the same reason (it's already `async`).

### Migration for consumers
- Every direct caller of `store.write` and `store.get` needs `await`. The only
  in-ecosystem consumer that touches these is PARE; its migration is scoped in
  `PARE/docs/superpowers/specs/2026-09-19-on-loop-capture-write-design.md`.
  PAL does not use `CaptureLayer` or `CaptureStore` (verified by exhaustive
  grep).
- Sync consumers can wrap in `asyncio.run(store.get(ref))` only if they hold
  no other event loop — most PARE consumers are already inside `async def`.
- When a consumer needs to observe a write's success or failure (as PARE's
  pane-activity path does), chain `ref = await store.write(record); await
  store.get(ref)` — the second `await` waits on the pending-writes future
  and re-raises any writer exception. A write whose failure needs only be
  recorded in logs can rely on the writer's `logger.exception` (added in
  this release).

## [1.10.0] - 2026-09-08

The daemon half of the artifact contract. A tool can now declare that it produces
a **file** rather than a result, and the daemon routes on that declaration instead
of on the model's choice of tool.

### Added
- `PRODUCES_META_KEY` (`agent_core/produces`) and `VALID_PRODUCES` — the second `_meta` wire key beside the risk tier. Stated as a literal here and independently in `pare-worker-kit`, with a guard test in each package asserting the other's matches when it is installed: the daemon and a worker are separately installed on different machines and never share a Python environment, so a shared constant is not available and a re-export would be a lie.
- `agent_core.workers.artifacts` — `validate_descriptor(payload, *, worker, tool)` and `validate_slug`. The descriptor is self-reported by the worker, and lying about a **path** is not a data-integrity problem: the operator acts on it, so a descriptor naming `/etc/shadow` would make a worker a file-exfiltration primitive against its own host. `path` rejects control characters, any `..` component (component-wise, not substring), and a basename starting with `-`; `host` is validated because `scp <host>:<path>` puts *both* halves in the operator's shell.
- `WorkerSpec.artifact_root` — operator-declared in `workers.yaml`, never read from the worker's environment. The trust anchor is the file the worker cannot touch.
- A `produces` high-water mark on `RiskAwareToolPool`, never cleared by `_bump()`. Once a tool has been seen to produce artifacts it may not later be treated as producing results, for the same reason the tier ratchet exists: otherwise a reload disables descriptor validation.
- Build-time conformance rejects an unrecognised `produces`. Dispatch falls back to the safe reading, so nothing at runtime would ever surface a typo — a tool meaning `artifact` and writing `ARTIFACT` would silently stream a file's contents back as a tool result.

### Changed
- **`WorkerSpec` sets `extra="forbid"`.** A key pydantic previously ignored is now an error. This is deliberate: `artifact_root` is a security control rather than an ergonomic default, and an older daemon silently dropping it would leave a `produces="artifact"` dispatch running with no containment. A `workers.yaml` carrying an unknown key — including a typo — now fails to load rather than loading without that key. Note the blast radius: one unknown key aborts the whole file, so no workers *and* no `risk_overrides`.

### Fixed
- `risk_pool.py` no longer collapses a falsy non-dict `_meta` into `{}`. `getattr(tool, "meta", None) or {}` turned `[]`, `""` and `0` into an empty dict, so a malformed container recorded as `floor` — indistinguishable in the audit log from an honest non-advertiser, which is the exact distinction the surrounding code says it exists to preserve. It now records as `invalid_advertised`. Truthy non-dicts were always handled; the existing test missed this because its bad values lived *inside* a dict, testing a malformed value rather than a malformed container.
- Conformance fails closed on a non-dict `_meta` instead of treating it as absent.

### Note on this file
`1.9.0` was released without a CHANGELOG entry, so there is a gap between `1.8.0`
and this release. Not backfilled here — reconstructing someone else's release
notes from commit messages invites confident guesses. See `git log v1.8.0..v1.9.0`.

## [1.8.0] - 2026-09-05

### Added
- `WorkerManager` (`agent_core.workers.manager`) — runtime worker lifecycle: `load`, `unload`, `reload`, `load_autoload`, `status`, `unavailable_reason`. The only component that mutates the registry, connection pool and tool executor together, so boot (`load_autoload`) and an operator's runtime load are literally the same code path.
- Every `WorkerManager` operation returns a `WorkerOpResult` (`op`, `name`, `ok`, `tool_count`, `tools`, `error`, `error_kind`) rather than raising — a worker that fails to load must not take down the daemon or the caller's turn. `ErrorKind` ∈ `{unknown_worker, spawn_failed, connect_timeout, protocol_mismatch, tool_collision, requires_unmet, list_tools_failed, disconnect_timeout}`. `requires_unmet` gives an unmet `Tool.requires` its own label instead of folding it into `spawn_failed`, so a config/wiring problem sends an operator hunting the right thing instead of a connection issue that isn't there.
- `Agent.astartup()` / `Agent.ashutdown()` — async lifecycle hooks, both no-op by default. `Daemon.serve()` now binds with `start_serving=False`, awaits `astartup()`, and only then accepts, so the socket exists immediately while no request is dispatched against a half-populated executor.
- `WorkerSpec.autoload` (default `True`) — declared-but-not-loaded workers.
- `ToolExecutor.add/add_all/remove/remove_worker/__contains__` — the registry is mutable at runtime. `add()` refuses to shadow an existing name; `add_all()` validates the whole batch before committing any of it.
- Synthesized worker tools carry a `worker` class attribute, so `remove_worker` keys on provenance rather than the name prefix.
- `AuditEntry` gains the outcomes `worker_loaded` / `worker_unloaded` and a nullable `tool`, for control-plane rows.

### Changed
- `MCPClientPool` now owns each connection in a dedicated task. anyio binds a cancel scope to the task that entered it, so a client connected during startup could not be closed from a per-message handler task: `close()` raised `RuntimeError` and the worker subprocess survived until the event loop exited. The single global connect lock is now per-worker.
- `RiskAwareToolPool` reads specs through to `MCPClientPool` instead of keeping a second dict, and keeps a **session tier high-water mark that lifecycle never evicts**. Escalate-only was monotonic within one resolution but not across time; a reload against a build that stopped advertising would drop a tool to its `risk_default` floor. A re-advertised lower tier now fails closed at the previously observed tier.
- **The `inner` pool passed to `RiskAwareToolPool` now needs `add_spec(spec)`, `spec(name)` and `names()`, in addition to the `list_tools`/`call_tool`/`close_all` it already needed.** `RiskAwareToolPool` no longer keeps its own `_specs` dict — the two dicts could drift, and the drift direction where the outer pool still held a spec the inner had already lost resolved the tool's tier at the worker's floor and skipped HITL approval entirely. `inner` was always annotated `MCPClientPool`, which satisfies this with no changes required; a consumer with a hand-rolled inner-pool test double will need to add the three methods.
- Session approvals are keyed by a per-worker generation, so an approval resolving after a reload does not apply to the new process, and a call approved before a reload is refused rather than dispatched against a different binary. `close_all` bumps every generation.
- `ToolExecutor.schemas()` emits a stable order (non-worker tools in insertion order, then worker tools sorted by `(worker, name)`). It is a prompt-cache prefix, and concurrent autoload makes registration order nondeterministic. `names()` keeps insertion order.
- `ToolExecutor.build()` now logs a warning on a duplicate tool name instead of silently overwriting. It still overwrites — raising would break a consumer that intentionally shadows a builtin, so that is scheduled for 2.0.0.

### Deprecated
- `discover_and_register` is deprecated in favour of `WorkerManager.load` / `WorkerManager.load_autoload`, and its `pool` parameter is now annotated `RiskAwareToolPool` rather than `MCPClientPool`. It duplicates a strict subset of the manager: its own loop and its own fixed 2s timeout, with no per-worker locking, no tool-name collision refusal, no `WorkerOpResult`, no `last_error` for `/worker list`, and no generation bookkeeping. Both pool classes expose the same `list_tools`/`call_tool` signatures, so passing the inner `MCPClientPool` — which nothing in the old signature or docstring warned against — produced synthesized tools that dispatch with no risk gate, no approval and no audit, and recorded no wire tiers at all. Same correction applied to `make_tool_class`'s `pool` annotation.

### Fixed
- **A cancelled `WorkerManager.load()` left a live, connected, ungated worker.** `_load_locked` registered the spec (which bumps the generation and clears that worker's wire-tier table) before awaiting `connect`, and every rollback in it caught `Exception`; `MCPClientPool.connect` cleaned up only on `TimeoutError`. A `CancelledError` — which the daemon delivers to a handler task the moment its client disconnects, so Ctrl-C on `/worker load` produces one — escaped both: no `remove_spec`, no `_errors` entry, no `_loaded` entry, while the pool's owner task went on to finish connecting, publish the client and park forever. `status()` reported the worker not loaded **with no error**, and a direct `tool_pool.call_tool` (consumers do this by hard-coded name, bypassing the executor) found a live spec, an empty tier table and no high-water entry, and auto-executed at the worker's `risk_default` floor with no prompt — audited `outcome: "ok"`, `tier_source: "floor"`, indistinguishable from an honest low-tier call. `_load_locked` now rolls back on `BaseException` and re-raises; `connect()` runs the same `_cancel_owner` cleanup on any `BaseException` as it did on `TimeoutError`.
- **The mandated hard-kill on a wedged disconnect was never implemented, and the orphan became unreachable.** The `wait_for` bound shipped; the kill did not, and `_reap` popped the owner out of `_owners` *before* awaiting, so once the manager's timeout cancelled it, the still-running owner (holding a live subprocess — for a process-attaching worker, a live attachment) was reachable from nothing: `close_all` iterates `_owners`. The pool now records each child's pid at connect time, and `_abandon()` SIGKILLs it, cancels the owner and keeps the task in `_orphans` until it unwinds; `_owners` is popped only after the join has completed or the task has been abandoned.
- **`MCPClientPool.close_all` was unbounded**, and it is the only reaper for a worker that never entered `WorkerManager._loaded`. A worker wedged in `close()` hung `ashutdown` forever, so under systemd the daemon was SIGKILLed with its worker subprocesses still up. Each disconnect is now bounded by `DEFAULT_OWNER_JOIN_TIMEOUT` and hard-kills on expiry, followed by a final pass over `_orphans`.
- `WorkerManager.__init__` now rejects a `tool_pool` with no `emit_lifecycle`. Every other method it calls exists identically on the inner `MCPClientPool`, and `make_tool_class` binds every synthesized tool to whatever pool it is given — so wiring the inner pool in by mistake produced a fully working worker fleet with no risk gate, no approval and no audit, whose only symptom was one `logger.warning` per load.
- The session tier ratchet now covers the **floor** as well as the wire tier. `_tier_highwater` was fed only from `list_tools`' wire meta, while `WorkerManager.reload` re-reads the registry on every reload and `WorkerRegistry.add()` is public: lowering a worker's `risk_default`, re-adding it and running `/worker reload` dropped every non-advertising tool to the new floor. A per-worker floor high-water mark, applied to every `kind` including `external_mcp`, closes that and the related `internal` → `external_mcp` kind-flip downgrade.
- `RiskAwareToolPool` re-checks the worker generation immediately before `self._inner.call_tool`. The check at the end of `_await_operator` was correct only because nothing on the path from it to the dispatch happened to suspend; one added `await` anywhere on that path (a capture hook, a dispatch semaphore, a rate limiter) would have let a reload land in the new window and dispatched an operator-approved high/critical call against a different subprocess.
- `worker_loaded` / `worker_unloaded` audit rows now carry `action` (`load` / `unload` / `reload`) plus the **resolved** command path and that binary's `mtime`/`size`. The raw `spec.command` string is byte-identical before and after an artifact swap at the same path, and a reload was indistinguishable in the log from an unrelated unload followed by an unrelated load. All stat fields are best-effort; a missing binary records `None` and never fails the load.
- `MCPClientPool._own` builds its `MCPClient` inside the `try`, so a `KeyError` from a racing `remove_spec` sets `_errors`/`_ready` and fails `connect()` fast instead of waiting out the full 10s timeout with an "exception was never retrieved" warning.
- `invalid_advertised` is no longer lossy: a malformed *meta container* (a non-dict `meta`) records as `invalid_advertised` rather than being normalized to `None` and recorded as `"floor"`, and a high-water escalation over a malformed value no longer overwrites `tier_source` with `"wire"`. Escalation was always correct; only the forensics degraded. `AuditEntry.tier_source`'s own documentation listed a `"fallback_safe"` value nothing emits and omitted `"invalid_advertised"`, which `risk.py` does emit.
- `RiskAwareToolPool` audits `asyncio.CancelledError` before re-raising. Disconnecting mid-dispatch tears the task down with a `BaseException` that every guard on the audited path missed, so a dispatch could execute leaving no record at all. `Outcome` had a `"cancelled"` value nothing had ever emitted.
- `discover_and_register` no longer catches `CancelledError`. Absorbing it and continuing the loop inside an already-cancelling task makes every subsequent await re-raise — the best code-supported explanation for the sibling-discovery cascade reported by consumers.
- A stale comment in `risk_pool.call_tool` claimed a missing wire tier "fails safe to high"; `resolve_declared_tier` uses the worker's floor. The comment is corrected — it was actively misleading.

### Notes
- `worker_contract_version` stays at `1`. No wire fields change; workers need no edits.
- Dependencies pinned: `mcp>=1.27.0,<2` (2.0 renamed `streamablehttp_client` to `streamable_http_client`) and `fastmcp>=2.11,<2.12` in the dev extra (2.12+ imports `IdentityAssertionParams`, absent from `mcp` 1.x).

## [1.7.3] - 2026-07-15

### Fixed
- `RiskAwareToolPool._execute_and_audit` derived the audit outcome solely from the MCP `isError` flag. Internal workers (frida, static, ...) signal failure by returning normally with an in-band envelope (`{"summary", "error": true, "detail"}`) rather than raising, so FastMCP never sets `isError` and every worker-signalled failure was recorded as `outcome="ok"` — a failed `attach` looked identical to a successful one in the audit trail. `_worker_error_message` now inspects the result's text content for a top-level `"error": true` envelope; when present, the call audits as `"error"` and the worker's own message (summary + detail) is carried into `AuditEntry.detail`. The MCP `isError` path is unchanged, and non-JSON / non-envelope content is still treated as success (defensive parse).

## [1.7.2] - 2026-07-14

### Added
- The builtin `/model` command is now swap-capable: `/model <name>` loads the model on the manager and repoints the session in one step, instead of only setting `inference.default_model` locally and requiring a separate manual `POST /swap` (which could 409). Also adds `/model list`, `/model default`, and `/model --target main|batch`. Plain OpenAI-compatible endpoints (no `/status`) fall back to showing the current pointer. PAL keeps its own override for now.

### Fixed
- `pyproject.toml`'s `version` field was never bumped when the `v1.7.0`/`v1.7.1` tags were cut, so `pip show agent_core` reported `1.6.2` regardless of which tag was actually installed, causing false "stale install" alarms. Realigned with the current release tag.

## [1.7.1] - 2026-07-04

### Fixed
- `run_repl` double-printed a reasoning-off, text-only turn: it streams `StreamChunkMessage` tokens live, then a closing `ResponseMessage` carries the same joined text, and both were rendered in full. A per-turn `_TurnPrinter` now tracks what has already been streamed and, when the closing message merely repeats the accumulated stream, emits only the newline that terminates the line; a `ResponseMessage` not preceded by streaming (reasoning on), or whose text diverges from the stream, is still printed in full, so no output is ever lost. Tool turns were unaffected (their final answer already comes from a non-streamed `complete()`). Affects only `run_repl` (PARE) — PAL's own bespoke Rich REPL is untouched.

## [1.7.0] - 2026-07-03

### Added
- `agent_core.capture.CaptureLayer` — an opt-in, schema-on-read store that substitutes a large tool result with a bounded summary/stub instead of dumping it whole into the prompt, with the original retrievable later. Wired into `RiskAwareToolPool` via an optional `capture_layer` constructor param and a `capture` flag on `call_tool`; when `capture_layer` is `None` (every existing caller), dispatch is byte-for-byte unchanged, and error (`isError`) results are never captured or substituted.
- Two new opt-in tools, `search_capture` and `read_capture`, exposed once a `CaptureLayer` is wired in. `search_capture` is FTS5-backed (`fts_phrase()` escapes punctuation so a query can't break FTS syntax) with worker/field(+contains) filtering over an allowlisted column set, plus a `recent()` path; a dead or absent `ref` resolves to an explicit sentinel rather than raising.
- Store internals: write/get with blob spill (blobs directory `chmod`'d `0700`, blob files `0600`) for oversized rows, JSON shape inference with column union and address normalization, and a hard-bounded "shape not content" stub builder so a captured summary never exceeds its byte budget — including for a pathologically long `ref`/worker name.
- Per-project store resolution: an XDG-state-rooted path keyed by a configurable `project_marker`, capped at a `HOME` ceiling, with store-provider indirection so each project resolves to its own store instead of sharing one, and explicit-`None`-vs-unset handling for the marker.
- `agent_core.capture`'s public surface (the store, layer, and the two tool classes) is now exported for consumers.
- `ChatMessage`/`CommandMessage` gained a `cwd` field; the daemon threads it from the wire message into `HandlerContext`, and `run_repl` stamps the caller's working directory on outgoing messages. `context_window_tokens` is now configurable.

### Fixed
- `infer_rows` only unwrapped a single-key envelope. A worker response pairing a scalar summary with a data list (`{"summary": "2 processes", "processes": [...]}`) has two keys, so it collapsed to one row with the whole list stringified into a single cell — corrupting the stored row count, the model stub, and the `/snapshot` render. The unwrap now generalizes to "exactly one list value plus scalar siblings" (a dict sibling still means a genuine multi-field record, so it still stays one row), and any multi-row result is now treated as substantial so small enumerations are still stored for re-view. Found by the PARE capture-wiring whole-branch review.
- Delete/purge kept spilled captures searchable: per-row FTS delete now issues the external-content `delete` command with the original indexed values restored from the blob, instead of a rebuild, so large spilled captures remain findable after any delete/purge; `ref` widened from 32-bit to 64-bit to avoid an `IntegrityError` at roughly 65k rows. Size-based purge now skips protected refs instead of bailing out of the whole purge, and delete/purge are blob-aware so the blob store stays consistent with the row store.
- The stub tier-3 fallback clipped some fields but not `ref`/worker; both are now clipped so the byte bound holds even for a pathologically long `ref` or worker name.

### Notes
- `worker_contract_version` unaffected — this release does not touch the MCP wire surface.

## [1.6.2] - 2026-06-19

### Added
- `run_repl(socket_path, renderer, channel_id=None)` — the CLI REPL now accepts an optional `channel_id` and stamps it on every outgoing `ChatMessage`/`CommandMessage`, letting an agent's launcher route a CLI session to a dedicated channel instead of the daemon's shared `cli-default` fallback. Default `None` preserves prior behavior (no `channel_id` sent) for all existing callers, so PAL and other consumers are unaffected.

### Fixed
- `Conversation.clear()` now also truncates the on-disk `history.jsonl` (when `history_path` is set), not just the in-memory window. Previously `/clear` emptied memory but left the JSONL intact, so the "cleared" conversation resurrected via replay on the next daemon restart. No-op on disk for in-memory-only conversations.

## [1.6.1] - 2026-06-18

### Fixed
- `InferenceClient` now retries transient connection drops (`httpx.RemoteProtocolError`, `NetworkError`) in both `_post_with_retry` and `_stream_with_retry`, not just HTTP 503. A keep-alive backend (e.g. the llama-manager's uvicorn, default 5s keep-alive) can close a pooled connection while the agent runs multi-second tool calls between turns; the next request reused the dead socket and raised `RemoteProtocolError: Server disconnected without sending a response`, aborting the whole turn. Timeouts are deliberately excluded (a retried 600s read timeout would compound) and 4xx still raise immediately. The streaming path only retries before the first token is yielded, so a mid-stream drop propagates rather than replaying tokens.

## [1.6.0] - 2026-05-30

### Added
- Per-tool `risk_tier` now flows over the MCP wire. A worker advertises each tool's tier in the tool's `_meta` under the key `agent_core/risk_tier` (exported as `agent_core.workers.risk.RISK_TIER_META_KEY`). `RiskAwareToolPool.list_tools` captures advertised tiers into an internal `{(worker, tool): tier}` cache during discovery; `call_tool` resolves the declared tier from it.
- `agent_core.workers.risk.resolve_declared_tier(spec, advertised) -> (tier, tier_source)` — the resolution helper. Escalate-only, monotonic: the declared tier is `max(risk_default_floor, advertised_wire_tier)`. `tier_source` ∈ `{"wire","floor","invalid_advertised","unknown_worker"}` for audit provenance.
- `WorkerRegistry` parses a top-level `risk_overrides:` list (`[pattern, tier]` pairs) from `workers.yaml`, exposed via `WorkerRegistry.risk_overrides()` — intended to feed `RiskGate(overrides=...)` as the authoritative operator-pin ceiling. (Implements the v1.5.0 tracked follow-up.)
- `AuditEntry.tier_source` (nullable) — records the provenance of `declared_tier` so an auditor can tell a wire-advertised tier from a floor default or malformed wire data.
- Live conformance (`assert_stdio_conformance`, `assert_streamable_http_conformance`) now asserts every tool advertises a valid `risk_tier` in `_meta`, via the shared `_assert_valid_risk_tier_meta` check. This is the build-time control that backs the runtime floor-fallback.

### Changed
- `risk_default` in `workers.yaml` is now a **floor**, not the sole signal: `effective = max(floor, advertised_wire_tier, operator_pin)`, all escalate-only.
- **A missing/invalid advertised tier falls back to the `risk_default` floor** (NOT a dispatch-time fail-safe to `high`). Rationale ("Option C"): safety for dangerous tools comes from mandatory operator pins (`risk_overrides`) + build-time conformance, not a runtime fail-safe. This keeps legacy non-advertising internal workers working on their `risk_default`; they auto-upgrade to full wire-tier escalation the day they start advertising `_meta` tiers. A malformed (non-str / unknown) advertised tier is handled gracefully (no crash on unhashable input) and flagged `tier_source="invalid_advertised"`. `spec is None` (dispatch to an unregistered worker) still resolves to `"high"`.

### Notes
- `worker_contract_version` stays at `1`. **Purely additive** to public signatures — `discovery.py`, `tool_factory.py`, `client_pool.py` untouched (the v1.5.0 pool-wrap architecture is preserved). **Behavior change** for `kind="internal"` workers that advertise `_meta` tiers: their per-tool tier now escalates the floor. `external_mcp` and non-advertising workers are unchanged.
- The `kind: external_mcp` auto-bump remains unimplemented (out of scope); per-tool wire tiers are not honored for `external_mcp` (floor only).

## [1.5.1] - 2026-05-28

### Changed
- `RiskAwareToolPool.call_tool` now accepts an optional `ctx` and sources the approval channel from the per-request `ctx.emit` (the connection the request arrived on), falling back to the constructor `send_message` (now optional) and failing closed (`approval_undeliverable`) if neither is available. `make_tool_class`'s synthesized tool now threads its `ctx` into `pool.call_tool`. `MCPClientPool.call_tool` accepts and ignores an optional `ctx`.
- This fixes approval delivery under the real daemon (multi-connection): the v1.5.0 constructor-bound `send_message` could not target the requesting connection. Additive and backward-compatible — existing callers passing `send_message` and no `ctx` are unchanged.

## [1.5.0] - 2026-05-28

### Added
- `agent_core.workers.risk_pool.RiskAwareToolPool` — composes an `MCPClientPool` and enforces `RiskGate` at the `call_tool` chokepoint. `low`/`medium` tiers auto-execute; `high`/`critical` block on operator approval; every dispatch emits one `AuditEntry`. `list_tools`/`close_all` proxy to the inner pool ungated (discovery stays read-only). Approval delivery is fail-closed: if the approval channel raises, the call is denied (`outcome="approval_undeliverable"`) rather than waiting out the timeout.
- `agent_core.workers.tool_approval` — `ToolApprovalRegistry` (per-call HITL gates keyed by `proposal_id`, with idempotent `discard()` cleanup and a timeout that auto-denies), plus `ToolCallSpec` and `ToolDecision` (carries `approved`, `justification`, and an `once`/`session` scope).
- `ToolApprovalRequestMessage` / `ToolApprovalResponseMessage` protocol messages. The CLI renders an inline `[y/n/j/a]` approval prompt (`a` = approve-for-session; `critical` tier forces a justification and disallows bare `y`/`a`; Ctrl-C/EOF denies). The daemon routes responses to the registry at chassis level (independent of any agent's `handle_other`).
- `AuditEntry.detail` field — carries the operator justification, an exception class name, or a session-approval note, keeping `override_reason` reserved for the RiskGate escalation reason.
- `"approval_undeliverable"` member added to the audit `Outcome` literal.

### Notes
- `worker_contract_version` stays at `1`. **Purely additive** — no existing public signatures changed. `make_tool_class` and `discover_and_register` are untouched; an agent opts into enforcement by passing a `RiskAwareToolPool` where it previously passed an `MCPClientPool`.
- `risk_default` in `workers.yaml` becomes live policy when dispatch goes through `RiskAwareToolPool`. `kind: external_mcp` auto-bump and `risk_overrides:` patterns remain unimplemented (tracked follow-ups).
- Audit `outcome` reflects execution truth: an approved call whose inner result errors is audited `"error"`, not `"hitl_approved"`.
- PAL consumers can bump the pin transparently; PAL doesn't use MCP workers in v1.

## [1.4.0] - 2026-05-25

### Added
- `agent_core.workers.MCPClient` now supports stdio transport alongside the existing Streamable HTTP. Constructor accepts either `endpoint` (HTTP, existing positional) or keyword-only `command` / `args` / `env` / `cwd` (stdio, new). `connect()` branches on whichever is configured.
- `MCPClient.from_spec(spec)` classmethod — dispatches to the right transport from a `WorkerSpec`. Used internally by `MCPClientPool`.
- `agent_core.workers.types.WorkerSpec` gains optional `command`, `args`, `env`, `cwd` fields. A `model_validator` enforces "endpoint required for streamable_http/http_job_api, command required for stdio."
- `assert_stdio_conformance(spec)` — companion to `assert_streamable_http_conformance(endpoint)`. Workers run this against their own stdio configuration.

### Notes
- `worker_contract_version` stays at `1`. v1.4.0 is purely additive: the new transport opens up the community ecosystem of stdio MCP servers (Frida MCP, Ghidra MCP, mitmdump wrappers, etc.) without changing the contract surface.
- Existing Streamable HTTP callers are unaffected. `MCPClient("http://...")` positional usage continues to work.
- PAL consumers can bump the pin transparently; PAL doesn't use MCP workers in v1.

## [1.3.0] - 2026-05-16

### Added
- `agent_core.workers.MCPClient` — thin async wrapper over the official `mcp` Python SDK (v1.27.x) Streamable HTTP transport. Methods: `connect`, `initialize`, `list_tools`, `call_tool`, `close`.
- `agent_core.workers.MCPClientPool` — per-worker client cache, lazy-connect, reused across all dynamic Tool calls.
- `agent_core.workers.discover_and_register(specs, pool)` — discovers tools across all workers in a registry and produces ready-to-register `Tool` subclasses (name-prefixed `{worker}_{tool}`). The natural return shape for an agent's `register_tools()`.
- `agent_core.workers.make_tool_class(worker_spec, tool_def, pool)` — dynamic Tool subclass factory.
- `agent_core.workers.conformance.assert_streamable_http_conformance(endpoint)` — live-transport conformance check. Workers import this into their own test suites.

### Dependencies
- Added `mcp>=1.27.0` (official Anthropic MCP Python SDK) to dependencies.
- Added `fastmcp>=0.2.0` to dev dependencies (for the Streamable HTTP test fixture).

### Notes
- `worker_contract_version` stays at `1`. v1.3.0 is purely additive on top of the v1.2.x data layer; no fields removed, no schemas changed, no behaviour broken.
- PAL consumers can bump the pin transparently; PAL doesn't use MCP workers in v1.

## [1.2.0] - 2026-05-13

### Added
- `agent_core.boundary` module with `generate_guid()`, `wrap_untrusted()`, and `SANITIZATION_SYSTEM_PROMPT` extracted from PAL.
- `agent_core.workers` subpackage: `types` (RiskTier, WorkerSpec, WorkerError, AuditEntry, WORKER_CONTRACT_VERSION), `registry` (WorkerRegistry, WorkerNotFoundError), `risk` (RiskGate, TierDecision), `audit` (AuditLog), `conformance` (assert_conformance, MockWorkerContract).
- `Agent.register_tools()` lifecycle hook for dynamic tool registration at runtime; unioned with declarative `cls.tools` by `runtime._attach_registries`.
- Env-gated `test_reasoning_smoke.py` for verifying `reasoning_content` handling against a real local-manager model.

### Dependencies
- Added `pydantic>=2.0` as an explicit dependency (previously transitive).

### Notes
- PAL consumers should update their pin to `v1.2.0` and switch `pal.boundary` imports to `agent_core.boundary`. The PAL update PR is a no-op functionally — boundary helpers and reasoning API are unchanged.
- No breaking changes. Existing declarative `tools = [...]` works exactly as before.

## [1.0.0] - 2026-05-09

### Milestone

The agent_core extraction is complete. The framework's API surface — `Agent` base class, `BaseConfig`, `run_daemon`, `Tool` / `Command` / `SystemPromptBuilder`, the per-channel managers, the protocol layer, the Discord gateway helpers — is stable enough to depend on. PAL has been migrated end-to-end and is the canonical consumer; `Agent_Template` (https://github.com/EdibleTuber/agent_template) provides a starter scaffold for the next agent.

This is a tag, not a feature release. Code is identical to v0.7.0 except for the version bump and this entry. The 1.0 number reserves the right to break the API in a future major; from here, minor bumps preserve the public contract.

### What's in v1.0

- `Agent` base class with `tools` / `commands` / `disabled_builtins` ClassVars + `setup()` / `system_prompt(ctx)` / `handle_chat` / `handle_command` / `handle_other` extension points.
- `BaseConfig` (16 fields covering inference, retrieval, allowlist/web-search, channels, scratchpad, fetcher, batch).
- `run_daemon(agent)`: constructs framework managers + URLFetcher, calls `agent.setup()`, attaches `tool_executor` / `command_registry` / `prompt_builder` (via `_attach_registries`), then serves the daemon.
- `agent_core.tools`: Tool base, ToolExecutor with `requires`-validation + exception containment + asyncio.CancelledError reraise; 12 builtins (cat / head / tail / ls / grep / find / read_lines / fetch_url / search_vault / search_web / update_scratch / add_learning).
- `agent_core.commands`: Command base, CommandRegistry, 12 builtins (help / clear / status / profile / scratch / wisdom / learnings / promote / rate / model / think / quit).
- `agent_core.prompts.SystemPromptBuilder` with `render_profile` / `render_wisdom` / `render_scratchpad(channel_id)` / `render_commands_catalog` / `render_tools_catalog`.
- `agent_core.adapters.discord_gateway`: pure-Python composition helpers for Discord-using agents (UserConnectionManager, parse, split, rewrite, format).
- `agent_core.protocol`: NDJSON transport, message primitives, agent-extensible registry.
- `agent_core.channels` / `scratchpad` / `conversation` / `learning_scanner` / `git_helpers`: per-channel state.
- `agent_core.profile` / `wisdom` / `learning` / `allowlist` / `approval_registry`: per-agent stateful managers.
- `agent_core.inference` / `retrieval` / `websearch`: stateless HTTP clients.
- `agent_core.utils`: frontmatter, chunker, sanitizer, fetcher (URLFetcher with allowlist + content-type gating), converter.

### Test count

525 tests passing (340 baseline pre-extraction → +185 across Phases A-G).

### Phases recap

| Phase | Tag | What |
|---|---|---|
| A | v0.1.x | leaf utilities |
| B | v0.2.0 | stateless clients (inference / retrieval / websearch / reasoning) |
| C | v0.3.0 | stateful managers (wisdom / learning / profile / allowlist / approval_registry) |
| D | v0.4.0 | per-channel state (conversation / channels / scratchpad / learning_scanner) + protocol package |
| E | v0.5.x | runtime infrastructure (Agent / BaseConfig / run_daemon / Daemon / DaemonConnection / CLI adapter) |
| F | v0.6.x | tool/command/prompt scaffolding + 12 tool + 12 command builtins; v0.6.1 fixes registries-before-setup ordering |
| G | v0.7.0 | discord_gateway helpers |
| H | (consumer-side) | Agent_Template scaffold, validates the API surface |

### What's next

- Phase I (burn-in): use the framework + template for real work; file follow-ups for rough edges.
- The `_BasePALPromptAdapter` shim in PAL (PR6) is a known smell — Compiler/Consolidator are constructed in `setup()` before `_attach_registries` and need a base-prompt builder at construction. A future Agent extension point (`pre_setup`?) might let it go away.
- Inference safety guards (per-channel preemption, structured logging, forensic JSONL) deferred from Phase D — resumes after burn-in.

## [0.7.0] - 2026-05-07

### Added
- `agent_core.adapters.discord_gateway` module: composition helpers lifted from PAL's discord_adapter. Includes `UserConnectionManager` (per-user DaemonConnection lifecycle), `parse_discord_message` (`!cmd` vs chat split), `rewrite_slash_prefixes` (`/cmd` -> `!cmd` with code-fence protection), `split_message` (2000-char Discord limit), `format_tool_progress` (italic-wrapped tool label with optional per-tool custom_formatters dict).
- The module is pure-Python helpers -- no `import discord` at module level. Bot classes (discord.Client subclasses) stay in consumer code; this module is composition primitives.

### Notes
- Phase G ships the generic ~250 LOC. PAL retains `PalDiscordBot` plus its approval UX (button/modal handlers, proposal threads) since those are PAL-specific. A second Discord-using agent supplies its own bot class and uses these helpers directly.
- The `agent_core[discord]` extras_require remains for consumers that want discord.py installed transitively; this module itself doesn't depend on it.

## [0.6.1] - 2026-05-07

### Changed
- `run_daemon` now calls `Agent.setup()` BEFORE `_attach_registries`. Tool and command `requires` declarations can now reference domain managers constructed in `setup()` (e.g. PAL's `wiki`, `reorganizer`, `compiler`), not just framework managers wired by `run_daemon`. Registration-time validation still fails fast -- before any user message -- but now validates against the agent's full attribute set.

### Notes
- Trade-off: `Agent.setup()` no longer sees `tool_executor` / `command_registry` / `prompt_builder` attached. Setup is for constructing domain resources; the registries are built afterwards from the union of framework + domain state.
- Downstream impact: agents whose `setup()` was *reading* from the registries (none known to do this -- PAL doesn't) need to move that logic into a new override point or after `run_daemon` returns. Agents that simply *construct* domain resources in setup (PAL, the canonical case) work better than before -- domain-dependency tools now validate at boot.

## [0.6.0] - 2026-05-06

### Added
- `agent_core.tools` subpackage: `Tool` base class with `name`/`description`/`parameters`/`requires` ClassVars and `async def run(args, ctx) -> str`. `to_openai_schema()` classmethod returns OpenAI function-calling format.
- `agent_core.tools.executor.ToolExecutor` with `build()` classmethod that unions builtins with agent-supplied tool classes, validates `requires` against agent attributes via `hasattr`, and instantiates the surviving classes. Generic dispatch with exception containment; `asyncio.CancelledError` re-raised explicitly so cancellation propagates.
- 12 builtin tools in `agent_core.tools.builtin.BUILTIN_TOOLS`:
  - 7 read-only shell tools, vault-scoped, pure-Python: `cat`, `head`, `tail`, `ls`, `grep`, `find`, `read_lines`. 32 KB output cap (`OUTPUT_CAP_BYTES`); system paths (`_`-prefixed) rejected.
  - 5 framework-manager-backed: `fetch_url`, `search_vault`, `search_web`, `update_scratch`, `add_learning`.
- `agent_core.commands` subpackage: `Command` base class and `CommandRegistry` with the same `build()` validation pattern. `dispatch()` yields zero or more messages from the chosen command's async generator.
- 12 builtin commands in `agent_core.commands.builtin.BUILTIN_COMMANDS`: `help`, `clear`, `status`, `profile`, `scratch`, `wisdom`, `learnings`, `promote`, `rate`, `model`, `think`, `quit`. Each is a thin wrapper over a framework manager.
- `agent_core.prompts.builder.SystemPromptBuilder` with section render helpers: `render_profile()`, `render_wisdom()`, `render_scratchpad(channel_id)`, `render_commands_catalog()`, `render_tools_catalog()`. Each returns an empty string when underlying data is empty so callers can `filter(None, ...)` freely.
- `Agent` ClassVars: `tools = []`, `commands = []`, `disabled_builtins = frozenset()` for declarative registration with opt-out by name.
- `HandlerContext` fields: `agent` (back-reference for tools accessing `ctx.agent.X`) and `emit` (NDJSON-encoding writer callback for tools sending out-of-band messages mid-call). Both default to `None`; populated per turn by `Daemon._handle_connection`.
- `agent_core.runtime._attach_registries(agent)` builds `tool_executor`, `command_registry`, and `prompt_builder` from the agent's class-level registration, validates `requires` against the agent's attributes, and attaches all three before `Agent.setup()` runs. Misconfiguration fails fast at boot.
- `agent_core.runtime.run_daemon` now constructs a `URLFetcher(max_bytes=config.fetch_max_bytes, timeout=config.fetch_timeout)` and attaches it as `agent.fetcher` alongside the other framework managers, so the `fetch_url` builtin works out of the box.
- Contract tests pinning the registration API surface from a consumer's perspective.

### Notes
- Builtin tools and commands are opt-out via `Agent.disabled_builtins`; the default set is enabled in every agent that doesn't override it.
- `requires` validation is shallow (`hasattr`-based). Type-safe validation via Protocols is deferred to a future phase.
- Downstream agents that previously constructed their own `URLFetcher` in `setup()` can now drop that and rely on the framework default. Agents that want different fetch settings can still override `self.fetcher` in `setup()`.
- The `requires` of `Help` is `("command_registry",)` and the registry isn't attached when `CommandRegistry.build()` validates — `_attach_registries` sets a `None` sentinel before building so the `hasattr` check passes; the real registry overwrites it on the next line. The `Help` command only reads `command_registry` at dispatch time, so the sentinel is never user-visible.
- Phase G (next) is the Discord gateway adapter extraction.

## [0.5.1] - 2026-04-30

### Added
- `Agent.handle_other(msg, ctx)` — synchronous default-noop hook for messages that aren't ChatMessage or CommandMessage. Lets agents route domain-specific message types (approval responses, batch fallback choices) without subclassing the daemon.
- `Daemon._handle_connection` dispatches non-Chat/non-Command messages to `agent.handle_other` instead of emitting an "unexpected message type" error.

### Notes
- This unblocks PAL's Phase E migration: PAL's CLI sends `ResearchApprovalResponseMessage` and `BatchFallbackApprovalMessage` directly (not via Chat/Command), and these need agent-side routing.
- Default `handle_other` is a no-op so existing minimal agents don't break.

## [0.5.0] - 2026-04-30

### Added
- `agent_core.config.BaseConfig`: dataclass with universally-shared agent fields, plus `load_config()` with name-derived env-var prefix machinery (e.g. agent name "pal" reads `PAL_*` env vars; "re-lab" reads `RELAB_*`). Subclasses extend with domain fields. Coercion errors annotate the offending env-var name.
- `agent_core.agent.Agent`: base class with extension points `setup()`, `system_prompt()`, `handle_chat()`, `handle_command()`, `decide_mode()`. Framework managers (profile, wisdom, learning, allowlist, approval_registry, channels, inference, retrieval, websearch) are populated by `run_daemon()` before `setup()` runs.
- `agent_core.agent.HandlerContext`: per-turn dataclass carrying conversation, channel_id, writer.
- `agent_core.client.DaemonConnection`: async unix-socket client (lifted from PAL with the asyncio.Lock for concurrent-read safety, `is_connected` property, and `chat()`/`command()`/`command_stream()` end-of-turn helpers).
- `agent_core.daemon.Daemon`: transport-only daemon. Connection lifecycle, NDJSON decode, dispatch to agent handlers, NDJSON encode, disconnect cleanup. Reserves `_chat_tasks` for the deferred per-channel preemption safety fix.
- `agent_core.runtime.run_daemon()`: entry point that wires framework managers onto the agent and starts the daemon.
- `agent_core.adapters.cli.run_repl()`: generic REPL with a `Renderer` Protocol for agent-specific message rendering. Default rendering covers the seven generic message types.
- Contract tests in `tests/test_contract.py` pinning the API surface.

### Notes
- This release is the first that lets a new agent ship as just a small `Agent` subclass plus a `run_daemon(MyAgent())` entry point. PAL adopts in PAL's Phase E migration.
- Phase F (next) extracts tool/command/prompt scaffolding so default `handle_chat` / `handle_command` implementations can use registries instead of every agent reimplementing dispatch.

## [0.4.0] - 2026-04-29

### Added
- `agent_core.protocol` package: `transport` (encode_message/decode_message/register_message/STREAM_BUFFER_LIMIT) and `messages` (ChatMessage, CommandMessage, StreamChunkMessage, ResponseMessage, ErrorMessage, ToolProgressMessage, LearningCandidateProposalMessage). Self-registering registry for downstream protocols.
- `agent_core.conversation.Conversation`: rolling in-memory message buffer with optional JSONL persistence and a generic `overrides: dict[str, Any]` field for per-conversation toggles. Replaces PAL's `reasoning_override` field with a forward-compatible dict.
- `agent_core.channels.ChannelStore`: per-channel Conversation cache, vault-rooted at `<vault>/_channels/<agent_name>/`.
- `agent_core.scratchpad.Scratchpad`: free-form per-channel markdown file with optional `commit_callback: Callable[[Path, str], None]` for git tracking. Replaces PAL's WikiManager dependency.
- `agent_core.git_helpers.make_commit_callback`: helper factory for agents that want bare git tracking on scratchpad writes. Locale-independent diff check, GPG-sign bypass, dash-prefixed path safety.
- `agent_core.learning_scanner`: signal detection, extraction, dedupe, and proposal emission pipeline. Consumes `LearningCandidateProposalMessage` from `agent_core.protocol`.

### Notes
- All Phase D modules use the per-agent vault layout: `<vault>/_<thing>/<agent_name>/...`. Consumers pass `agent_name` at construction.
- The Conversation field rename from `reasoning_override` to `overrides` is a breaking change for any caller reading/writing that field directly. PAL's call sites are updated in its Phase D consumer-side migration.

## [0.3.1] - 2026-04-29

### Added
- `InferenceClient.complete()` and `InferenceClient.stream()` accept an optional `max_tokens: int | None` parameter that flows into the request payload when set.
- New `agent_core.inference.StreamEnd` dataclass yielded as the final item by `InferenceClient.stream()` on the text-output path. Carries `finish_reason` (one of "stop", "length", "tool_calls", "content_filter", "unknown") and `chunks_yielded`.

### Notes
- Tool-call streams continue to yield the assembled `list[ToolCall]` as their final item; no `StreamEnd` follows tool calls. Existing consumers that break on `isinstance(item, list)` are unaffected.
- Consumers that previously joined every yielded item (e.g. `"".join(items)`) must now filter out `StreamEnd` from the iteration.
