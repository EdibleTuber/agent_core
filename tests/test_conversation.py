"""Tests for conversation history management."""
import json
from agent_core.conversation import Conversation


def test_empty_conversation():
    conv = Conversation(history_depth=10)
    assert conv.messages == []


def test_add_user_message():
    conv = Conversation(history_depth=10)
    conv.add_user("hello")
    assert len(conv.messages) == 1
    assert conv.messages[0] == {"role": "user", "content": "hello"}


def test_add_assistant_message():
    conv = Conversation(history_depth=10)
    conv.add_assistant("hi there")
    assert len(conv.messages) == 1
    assert conv.messages[0] == {"role": "assistant", "content": "hi there"}


def test_history_depth_truncation():
    conv = Conversation(history_depth=4)
    for i in range(6):
        conv.add_user(f"msg {i}")
        conv.add_assistant(f"reply {i}")
    # 12 messages added, depth=4 means keep last 4
    assert len(conv.messages) == 4
    assert conv.messages[0] == {"role": "user", "content": "msg 4"}
    assert conv.messages[-1] == {"role": "assistant", "content": "reply 5"}


def test_get_messages_for_api():
    """get_messages_for_api returns system prompt + conversation history."""
    conv = Conversation(history_depth=10)
    conv.add_user("hello")
    conv.add_assistant("hi")
    system = "You are PAL."
    messages = conv.get_messages_for_api(system_prompt=system)
    assert messages[0] == {"role": "system", "content": "You are PAL."}
    assert messages[1] == {"role": "user", "content": "hello"}
    assert messages[2] == {"role": "assistant", "content": "hi"}


def test_add_tool_call_and_result():
    """Conversation stores assistant tool_calls and tool results."""
    conv = Conversation(history_depth=50)
    conv.add_user("look at quantum.md")

    conv.add_assistant_tool_calls([{
        "id": "call_001",
        "type": "function",
        "function": {"name": "read_file", "arguments": '{"path": "Research/quantum.md"}'},
    }])

    conv.add_tool_result("call_001", "# Quantum Computing\n\nQubits are neat.")

    messages = conv.messages
    assert len(messages) == 3
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"
    assert messages[1]["tool_calls"][0]["id"] == "call_001"
    assert messages[2]["role"] == "tool"
    assert messages[2]["tool_call_id"] == "call_001"
    assert "Qubits" in messages[2]["content"]


def test_truncation_drops_orphaned_tool_messages():
    """Truncation should not leave orphaned tool result messages at the start."""
    conv = Conversation(history_depth=4)
    # user -> assistant(tool_calls) -> tool result -> assistant text = 4 msgs
    conv.add_user("first question")
    conv.add_assistant_tool_calls([{
        "id": "call_001",
        "type": "function",
        "function": {"name": "read_file", "arguments": "{}"},
    }])
    conv.add_tool_result("call_001", "file contents")
    conv.add_assistant("here's what I found")
    # Now add more to trigger truncation
    conv.add_user("second question")
    conv.add_assistant("second answer")
    # depth=4 keeps last 4: tool_result, assistant, user, assistant
    # But tool_result is orphaned — should be dropped
    messages = conv.messages
    assert all(m.get("role") != "tool" for m in messages)
    # Should not start with an orphaned assistant tool_calls either
    if messages:
        first = messages[0]
        assert not (first.get("role") == "assistant" and first.get("tool_calls"))


def test_tool_heavy_turn_does_not_evict_user_anchor():
    """A single turn with more tool exchanges than history_depth must keep its
    anchoring user message instead of collapsing the in-memory window.

    Regression for the amnesia bug: when the [-depth:] slice contained only
    assistant(tool_calls)/tool messages, the orphan-popping loop drained the
    whole window to []. get_messages_for_api then returned just the system
    prompt, so the model cold-started and greeted mid-task, and the next turn
    had no record of any tool calls.
    """
    conv = Conversation(history_depth=4)
    conv.add_user("enumerate everything")
    # 3 tool-call/result pairs = 6 messages; total 7 >> depth 4. Every message
    # after the user turn is a poppable orphan if sliced naively.
    for i in range(3):
        conv.add_assistant_tool_calls([{
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": "enumerate", "arguments": "{}"},
        }])
        conv.add_tool_result(f"call_{i}", f"result {i}")

    assert conv.messages, "in-memory window collapsed to empty"
    assert conv.messages[0] == {"role": "user", "content": "enumerate everything"}


def test_clear():
    conv = Conversation(history_depth=10)
    conv.add_user("hello")
    conv.clear()
    assert conv.messages == []


def test_clear_truncates_history_file(tmp_path):
    """clear() must empty the on-disk log too, otherwise a 'cleared' conversation
    resurrects via replay on the next daemon restart (the /clear split-brain bug)."""
    history_path = tmp_path / "history.jsonl"
    conv = Conversation(history_depth=10, history_path=history_path)
    conv.add_user("secret context")
    conv.add_assistant("ok")
    assert history_path.read_text().strip()  # precondition: file has content

    conv.clear()

    assert conv.messages == []
    assert history_path.read_text() == ""


def test_clear_without_history_path_is_a_noop_on_disk(tmp_path):
    """Backward compat: clear() on an in-memory-only conversation must not error
    or create a file."""
    conv = Conversation(history_depth=10)
    conv.add_user("hello")
    conv.clear()
    assert conv.messages == []
    assert not list(tmp_path.iterdir())


def test_overrides_default_empty():
    conv = Conversation(history_depth=10)
    assert conv.overrides == {}


def test_overrides_can_be_set_and_read():
    conv = Conversation(history_depth=10)
    conv.overrides["reasoning"] = "on"
    assert conv.overrides["reasoning"] == "on"


def test_overrides_independent_per_conversation():
    a = Conversation(history_depth=10)
    b = Conversation(history_depth=10)
    a.overrides["reasoning"] = "on"
    assert b.overrides == {}


def test_overrides_can_hold_arbitrary_keys():
    conv = Conversation(history_depth=10)
    conv.overrides["reasoning"] = "off"
    conv.overrides["foo"] = "bar"
    conv.overrides["count"] = 42
    assert conv.overrides == {"reasoning": "off", "foo": "bar", "count": 42}


def test_conversation_without_history_path_is_in_memory_only(tmp_path):
    """Backward compat: no history_path means no file written."""
    conv = Conversation(history_depth=10)
    conv.add_user("hello")
    conv.add_assistant("hi back")
    # No file should exist anywhere.
    assert not list(tmp_path.iterdir())


def test_conversation_with_history_path_appends_every_message(tmp_path):
    import json
    history_path = tmp_path / "history.jsonl"
    conv = Conversation(history_depth=10, history_path=history_path)

    conv.add_user("hello")
    conv.add_assistant("hi back")
    conv.add_assistant_tool_calls([{"id": "c1", "type": "function",
                                     "function": {"name": "foo", "arguments": "{}"}}])
    conv.add_tool_result("c1", "result")

    lines = history_path.read_text().splitlines()
    assert len(lines) == 4

    parsed = [json.loads(line) for line in lines]
    assert parsed[0] == {"role": "user", "content": "hello"}
    assert parsed[1] == {"role": "assistant", "content": "hi back"}
    assert parsed[2]["role"] == "assistant"
    assert parsed[2]["tool_calls"][0]["id"] == "c1"
    assert parsed[3] == {"role": "tool", "tool_call_id": "c1", "content": "result"}


def test_conversation_history_path_creates_parent_dir(tmp_path):
    nested = tmp_path / "a" / "b" / "history.jsonl"
    conv = Conversation(history_depth=10, history_path=nested)
    conv.add_user("hi")
    assert nested.exists()


def test_conversation_truncation_does_not_truncate_history_file(tmp_path):
    """Truncation only affects the in-memory window; the on-disk log keeps everything."""
    history_path = tmp_path / "history.jsonl"
    conv = Conversation(history_depth=2, history_path=history_path)
    for i in range(5):
        conv.add_user(f"msg-{i}")
    # In-memory: only last 2
    assert len(conv.messages) == 2
    # On-disk: all 5
    assert len(history_path.read_text().splitlines()) == 5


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


# ---------------------------------------------------------------------------
# Text sent together with tool calls
# ---------------------------------------------------------------------------

_CALLS = [{"id": "c1", "type": "function",
           "function": {"name": "grep", "arguments": "{}"}}]


def test_tool_calls_record_without_text_is_unchanged(tmp_path):
    """Compaction matches messages by a hash of the whole record."""
    path = tmp_path / "h" / "history.jsonl"
    conv = Conversation(history_depth=50, history_path=path)
    conv.add_assistant_tool_calls(_CALLS)
    expected = {"role": "assistant", "content": None, "tool_calls": _CALLS}
    assert conv.messages == [expected]
    assert path.read_text() == json.dumps(expected, ensure_ascii=False) + "\n"


def test_tool_calls_record_keeps_text():
    conv = Conversation(history_depth=50)
    conv.add_assistant_tool_calls(_CALLS, text="I'll look.")
    assert conv.messages[0]["content"] == "I'll look."
    assert conv.messages[0]["tool_calls"] == _CALLS


def test_blank_text_is_saved_as_none():
    conv = Conversation(history_depth=50)
    conv.add_assistant_tool_calls(_CALLS, text=" \n")
    assert conv.messages[0]["content"] is None
