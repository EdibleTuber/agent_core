# Compaction spec §11 fact-check — results (2026-12-20)

Input: docs/superpowers/specs/2026-12-20-context-compaction-design.md §11.
Surfaces checked: agent_core working tree (Wave 3.5 uncommitted), PARE and PAL
current code only (/home/edible/Projects/PARE, /home/edible/Projects/PAL).
PAL's .worktrees/per-channel-context is a stale pre-extraction copy and was
excluded. Method: repo-wide greps for get_messages_for_api, .messages,
_messages, record_usage, scratchpad, plus targeted reads of every hit on a
request path.

## Verdicts

(a) "no consumer assembles payloads from .messages directly" — FALSE for PAL;
clean for PARE.
- PARE clean: both request paths use the choke point (pare/agent.py:596 first
  call, :846 tool-loop re-read; payloads go to inference.complete/stream at
  :615/:626/:848). Every `.messages` token in current PARE code is the
  `agent_core.protocol.messages` import module, not Conversation.messages.
  No direct `_messages` use.
- PAL violation — one site, on a request path: the `Learn` command,
  pal/commands/domain.py:332 `messages = conv.messages` (whole window),
  serialized into a prompt string, hand-assembled into `api_messages`
  (domain.py:358-363) and sent via `inference.complete` (domain.py:365).
  Bypasses the choke point and any future budget. §11.1 already classifies
  such sites for closure in consumer waves; the fact-check record must name
  this site rather than assert absence. No direct `_messages` use anywhere.
- PAL non-request choke-point reads (not violations, but spec must address
  them): pal/agent.py:490,:523,:577,:593
  `recent_turns = conv.get_messages_for_api(system_prompt="")[-6:]` feeding
  scanner.maybe_scan. After compaction: the returned list's head can be
  {"role":"system","content":""} plus the compaction block, and [-6:] can
  include them once a compacted window shrinks to <=5 kept messages; and the
  estimated reserve on these calls omits the real system prompt, so the
  budget there is fictional (these calls under-fire, never over-fire). §4's
  "compaction fires inside get_messages_for_api" needs an explicit rule for
  non-request calls of the choke point.

(b) Scratchpad shipping path vs §5 — CONFIRMED for both consumers.
- PARE: system_prompt() at pare/agent.py:388-399 embeds
  pb.render_scratchpad(ctx.channel_id); passed as system_prompt= at :596/:846.
- PAL: system_prompt() at pal/agent.py:384-403, same composition; :554-555
  comment confirms the scratchpad is re-read from disk each tool-loop round.
- Neither ships the scratchpad outside the system prompt, so §5's conditional
  ("counted ONLY if shipped outside") means it is never a separate reserve
  component: it is counted inside the system-prompt estimate. §11.4 holds.

(c) Both consumers call record_usage (calibration input) — CONFIRMED.
- PARE: pare/agent.py:616 (complete), :633 (stream StreamEnd), :849 (tool-loop
  complete).
- PAL: pal/agent.py:477, :509, :563.
- Both deliberately skip usage on streamed tool-call segments (pare/agent.py
  :630-632 carries the explicit NOTE; "Matches PAL") — matches IN3, so §3.1's
  multiplier-stays-1.0 on those turns reflects live behavior, not a gap.

## Spec-review notes surfaced by the fact-check (for operator review, no spec edit yet)

1. max_tokens consistency: §5 subtracts config.max_response_tokens
   (agent_core/config.py:41, default 4096), but both consumers hard-code the
   request cap: PARE MAX_TOKENS = 4096 (pare/agent.py:609, used :615/:626/
   :848), PAL max_tokens=4096 literals (pal/agent.py:475,:500,:561). Equal to
   the config default today only by coincidence; budget arithmetic diverges if
   either literal changes. Consumer-side follow-up.
2. PARE installs agent_core pinned at v1.13.0 (.venv site-packages; audit
   preamble). §11.2 "consumers run unmodified" holds signature-wise; uptake of
   compaction requires a version bump + pin move — release hygiene for the plan.
3. Working-tree corroboration of spec premises: the landed X9 permission
   pattern §12 cites is visible at agent_core/conversation.py:28-47 (mode= +
   chmod + os.open + fchmod); the landed CA6 guard at config.py:111-115;
   store.get is already async/writer-thread (capture/store.py:236), so §3.4's
   `ref = await store.write(record); await store.get(ref)` is valid as written
   and stays off the event loop.
4. CP8 state in the working tree: INSERT and GET are off the caller loop;
   search (store.py:251), recent (:277), delete (:299), total_bytes (:320),
   purge (:331) remain synchronous. Whether a scoped slice joins the
   compaction plan is an open operator decision (spec §15 reserves it).
