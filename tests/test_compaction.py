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
