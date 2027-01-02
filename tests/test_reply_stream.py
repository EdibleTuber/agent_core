"""InferenceClient.reply_stream(): text and reasoning as they arrive, then one
ModelReply holding the whole reply."""
import json

import httpx
import pytest

from agent_core.inference import (
    InferenceClient, ModelReply, ReasoningDelta, ReplyInterruptedError, TextDelta,
    ToolCall,
)

MSGS = [{"role": "user", "content": "hi"}]


def _client(chunks, bodies=None):
    async def handler(request: httpx.Request) -> httpx.Response:
        if bodies is not None:
            bodies.append(json.loads(request.content))
        lines = [f"data: {json.dumps(c)}" for c in chunks] + ["data: [DONE]"]
        return httpx.Response(200, content="\n".join(lines).encode(),
                              headers={"content-type": "text/event-stream"})

    client = InferenceClient(base_url="http://test", model="Qwen3.6-35B")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


def _delta(finish=None, **delta):
    return {"choices": [{"delta": delta, "finish_reason": finish}]}


def _call(arguments, **extra):
    return _delta(tool_calls=[{"index": 0, "function": {"arguments": arguments, **extra.pop("function", {})}, **extra}])


async def collect(chunks):
    return [item async for item in _client(chunks).reply_stream(MSGS)]


async def test_reasoning_and_text_are_separate():
    items = await collect([
        _delta(reasoning_content="a"), _delta(reasoning_content="b"),
        _delta(content="x"), _delta("stop")])
    assert items[:-1] == [ReasoningDelta("a"), ReasoningDelta("b"), TextDelta("x")]
    assert items[-1] == ModelReply(text="x", reasoning="ab", tool_calls=[],
                                   finish_reason="stop")
    assert items[-1].cut_off is False


async def test_text_reasoning_and_usage_kept_with_tool_calls():
    reply = (await collect([
        _delta(reasoning_content="think"), _delta(content="I'll look."),
        _call('{"q": ', id="c1", function={"name": "search"}), _call('"x"}'),
        _delta("tool_calls"),
        {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 2,
                                  "total_tokens": 3}}]))[-1]
    assert (reply.text, reply.reasoning) == ("I'll look.", "think")
    assert reply.tool_calls == [ToolCall(id="c1", name="search", arguments={"q": "x"})]
    assert reply.usage.total_tokens == 3


async def test_cut_off_while_reasoning():
    reply = (await collect([_delta(reasoning_content="hmm"), _delta("length")]))[-1]
    assert reply.cut_off is True
    assert reply.text == ""
    assert reply.partial_tool_call is False


async def test_cut_off_inside_tool_arguments():
    reply = (await collect([
        _call('{"q": "x', id="c1", function={"name": "search"}), _delta("length")]))[-1]
    assert reply.cut_off is True
    assert reply.tool_calls == []
    assert reply.partial_tool_call is True


async def test_bad_arguments_without_a_cut_off_raise():
    with pytest.raises(json.JSONDecodeError):
        await collect([_call('{"q":', id="c1", function={"name": "search"}),
                       _delta("tool_calls")])


async def test_empty_deltas_are_not_yielded():
    items = await collect([_delta(content=""), _delta(reasoning_content=""),
                           _delta(content="x"), _delta("stop")])
    assert items[:-1] == [TextDelta("x")]
    assert isinstance(items[-1], ModelReply)


async def test_request_body_matches_stream():
    bodies = []
    client = _client([_delta(content="x"), _delta("stop")], bodies)
    kwargs = dict(tools=[{"type": "function"}], reasoning="off", max_tokens=7)
    async for _ in client.stream(MSGS, **kwargs):
        pass
    async for _ in client.reply_stream(MSGS, **kwargs):
        pass
    assert bodies[0] == bodies[1]
    assert bodies[1]["max_tokens"] == 7
    assert bodies[1]["stream_options"] == {"include_usage": True}
    assert bodies[1]["chat_template_kwargs"] == {"enable_thinking": False}


# --- replies that never finish ---------------------------------------------

def _raw_client(*chunks):
    """A server whose body ends after `chunks`, without [DONE]."""
    body = "\n".join(f"data: {json.dumps(c)}" for c in chunks).encode()
    client = InferenceClient(base_url="http://test", model="Qwen3.6-35B")
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, content=body)))
    return client


@pytest.mark.parametrize("chunks", [
    [_delta(content="The key is stored in")],
    [_call("", id="c1", function={"name": "publish"})],
    [_call('{"q": "x', id="c1", function={"name": "publish"})],
    []], ids=["text", "tool name only", "partial arguments", "nothing"])
async def test_a_stream_that_ends_early_raises(chunks):
    items = []
    with pytest.raises(ReplyInterruptedError, match="ended the reply early"):
        async for item in _raw_client(*chunks).reply_stream(MSGS):
            items.append(item)
    assert not any(isinstance(i, ModelReply) for i in items)


@pytest.mark.parametrize("error", [{"message": "slot crashed"}, "slot crashed"])
async def test_a_server_error_event_raises_with_its_message(error):
    with pytest.raises(ReplyInterruptedError, match="slot crashed"):
        await collect([_delta(content="The key"), {"error": error}])


async def test_a_finish_reason_or_done_is_enough():
    finished = [i async for i in _raw_client(_delta(content="x"), _delta("stop")).reply_stream(MSGS)]
    assert finished[-1].text == "x"
    assert (await collect([_delta(content="x")]))[-1].text == "x"   # [DONE] only
