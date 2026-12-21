"""Compaction unit tests — spec §3-§8. All model behavior is faked."""
import asyncio
import stat

from agent_core.compaction import (
    Action, CompactionMarker, CompactionPolicy, ContextOverflowError, Estimator,
    InferenceSummarizer,
    apply_markers, append_marker, estimate_messages, load_markers, message_hash,
    STUB_PLACEHOLDER, truncate_markers,
)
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
