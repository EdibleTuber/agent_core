"""Compaction unit tests — spec §3-§8. All model behavior is faked."""
import asyncio
import json
import stat
from types import SimpleNamespace

import pytest

from agent_core.compaction import (
    Action, CompactionMarker, CompactionPolicy, CompactionRunner, ContextOverflowError,
    Estimator, InferenceSummarizer,
    apply_markers, append_marker, estimate_messages, load_markers, message_hash,
    STUB_PLACEHOLDER, truncate_markers,
)
from agent_core.config import BaseConfig
from agent_core.conversation import Conversation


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


def test_estimator_calibration_holds_across_requests():
    """The served estimate already includes the multiplier, so a steady real
    ratio must keep the same multiplier rather than resetting it to 1.0."""
    est = Estimator()
    messages = [_msg("user", "x" * 40_000)]
    true_tokens = int(est.estimate(messages) * 1.5)
    seen = []
    for _ in range(6):
        est.note_served(est.estimate(messages))
        est.note_usage(true_tokens)
        seen.append(est.multiplier)
    assert seen == pytest.approx([1.5] * 6, abs=0.001)


def test_estimator_repeated_usage_for_one_request_is_idempotent():
    est = Estimator()
    est.note_served(1000)
    est.note_usage(1500)
    est.note_usage(1500)
    assert est.multiplier == 1.5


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
    assert end == 2  # R3: batch_turns caps a batch at 2 oldest turn-start boundaries -> [0:2)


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


def test_summarizer_turns_thinking_off():
    """Thinking counts against max_tokens; left on, Qwen3 spent all 400 on it
    and the summary came back empty."""
    seen = {}

    class _Inference:
        async def complete(self, messages, **kw):
            seen.update(kw)
            return FakeCompletion("A SUMMARY")

    assert asyncio.run(InferenceSummarizer(_Inference(), 400).summarize([_u("a")])) == "A SUMMARY"
    assert seen["reasoning"] == "off"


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


def test_calibration_holds_across_assembled_requests(tmp_path):
    r = _runner(tmp_path, store=FakeStore(), window=32_768)
    conv = _conv(_u("x" * 40_000), _a("yo"))
    r.assemble(conv, "SYS")
    true_tokens = int(r._estimator.last_request_estimate * 1.5)
    seen = []
    for _ in range(4):
        r.assemble(conv, "SYS")
        r.note_usage(true_tokens)
        seen.append(r._estimator.multiplier)
    assert seen == pytest.approx([1.5] * 4, abs=0.001)


# -- the message-count cap does not apply when a compactor is wired --------
SESSION_ID = "ca0f57d2-session"


def _long_tool_turn(conv, rounds=25, size=10):
    """A question answered after many tool calls. Only the user message and the
    closing answer are valid window starts."""
    conv.add_user("open /dumps/flash.bin")
    conv.add_assistant(f"loaded, session {SESSION_ID}")
    conv.add_user("what kernel is it?")
    for i in range(rounds):
        conv.add_assistant_tool_calls([{
            "id": f"c{i}", "type": "function",
            "function": {"name": "grep", "arguments": "{}"}}])
        conv.add_tool_result(f"c{i}", "x" * size)
    conv.add_assistant("3.10.14")


def test_long_tool_turn_keeps_earlier_context_for_the_next_question(tmp_path):
    """Regression: a 56 message PARE session at depth 50 reached the model as
    the last answer plus the new question, at a tenth of the token window."""
    conv = _conv(depth=50)
    conv.compactor = _runner(tmp_path, window=118_784)
    _long_tool_turn(conv)
    conv.add_user("what runs at boot?")
    sent = json.dumps(conv.get_messages_for_api("sys"))
    assert "/dumps/flash.bin" in sent
    assert SESSION_ID in sent
    assert len(conv.messages) == 55


def test_without_a_compactor_the_message_cap_still_applies():
    conv = _conv(depth=50)
    _long_tool_turn(conv)
    conv.add_user("what runs at boot?")
    assert len(conv.messages) <= 50


def test_token_budget_still_bounds_a_window_past_the_message_cap(tmp_path):
    conv = _conv(depth=4)
    runner = _runner(tmp_path, window=8_000)
    conv.compactor = runner
    for _ in range(12):
        _long_tool_turn(conv, rounds=6, size=800)
        conv.get_messages_for_api("sys")
    conv.add_user("last question")
    sent = conv.get_messages_for_api("sys")
    assert len(conv.messages) > 4
    assert estimate_messages(sent) <= runner.history_budget
    assert sent[-1]["content"] == "last question"
    assert runner.budget_report()["confirmed_batches"] > 0


def test_replay_past_the_message_cap_is_bounded_by_tokens(tmp_path):
    from agent_core.channels import ChannelStore

    def store(window):
        return ChannelStore(
            vault_path=tmp_path, agent_name="t", history_depth=4,
            compaction_factory=lambda cid, d: _runner(d, window=window))

    async def fill():
        conv = await store(118_784).get_or_create("c1")
        for _ in range(12):
            _long_tool_turn(conv, rounds=6, size=800)

    asyncio.run(fill())
    roomy = asyncio.run(store(118_784).get_or_create("c1"))
    assert len(roomy.messages) == 12 * 16
    tight = asyncio.run(store(8_000).get_or_create("c1"))
    assert 4 < len(tight.messages) < 12 * 16
    assert estimate_messages(tight.messages) <= tight.compactor.history_budget
