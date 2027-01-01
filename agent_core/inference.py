"""HTTP client for the inference server's OpenAI-compatible API.

Supports both streaming (SSE) and non-streaming completions via
POST /v1/chat/completions. Tool-aware: can pass tool definitions
and parse tool-call responses.
"""
import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal

import httpx

from agent_core.reasoning import shape_request, extract_reasoning

logger = logging.getLogger(__name__)

_MAX_RETRIES = 5
_INITIAL_BACKOFF = 2.0
_MAX_BACKOFF = 30.0

# Transient connection-level failures worth retrying: a keep-alive/model-swap
# backend can close a pooled connection between turns (RemoteProtocolError:
# "Server disconnected without sending a response"), or briefly refuse/reset
# while a slot restarts (NetworkError). Timeouts are deliberately excluded — a
# retried 600s read timeout would compound badly rather than recover.
_RETRYABLE_CONNECTION_ERRORS = (httpx.RemoteProtocolError, httpx.NetworkError)


class BatchUnavailableError(RuntimeError):
    """Raised when a batch-mode InferenceClient cannot reach the batch
    backend (connection error, repeated 503, or timeout past retries).

    Callers distinguish this from other RuntimeErrors to decide between
    silent-skip (background scanners) or user-facing fallback proposals
    (interactive callers).
    """


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Usage:
    """Token usage reported by the inference server for a single completion.

    Populated from the OpenAI-compatible `usage` block on completion responses.
    For streaming, requires `stream_options.include_usage=true` in the request;
    most OpenAI-compatible servers (including llama-server) emit a final SSE
    chunk with `choices=[]` and a populated `usage` field.
    """
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str | None = None


@dataclass
class CompletionResult:
    type: str  # "text" or "tool_calls"
    content: str | None = None
    tool_calls: list[ToolCall] | None = None
    reasoning: str | None = None
    usage: Usage | None = None


@dataclass
class StreamEnd:
    """Sentinel yielded as the final item by `InferenceClient.stream()` after the
    SSE stream completes (text-output path only). Not yielded when the model
    emitted tool calls; the tool-call list itself signals end-of-stream there.
    """
    finish_reason: str   # "stop" | "length" | "tool_calls" | "content_filter" | "unknown"
    chunks_yielded: int
    usage: Usage | None = None


class ReplyInterruptedError(RuntimeError):
    """The server reported an error mid-reply, or its stream ended before the
    reply was finished. Nothing in such a reply can be relied on."""


@dataclass
class TextDelta:
    """A piece of answer text, as it arrives."""
    text: str


@dataclass
class ReasoningDelta:
    """A piece of the model's reasoning, as it arrives."""
    text: str


@dataclass
class ModelReply:
    """One whole reply. Always the last item of `InferenceClient.reply_stream()`.

    A reply can hold text, reasoning and tool calls together. When it was cut
    off at max_tokens, `tool_calls` is empty and `partial_tool_call` says
    whether the model had started one.
    """
    text: str
    reasoning: str
    tool_calls: list[ToolCall]
    finish_reason: str   # same values as StreamEnd.finish_reason
    partial_tool_call: bool = False
    usage: Usage | None = None

    @property
    def cut_off(self) -> bool:
        return self.finish_reason == "length"


def _add_tool_call_deltas(acc: dict[int, dict], deltas: list[dict]) -> None:
    """Merge streamed tool-call pieces into `acc`: index -> {id, name, arguments_str}."""
    for tcd in deltas:
        call = acc.setdefault(tcd.get("index", 0),
                              {"id": tcd.get("id", ""), "name": "", "arguments_str": ""})
        if tcd.get("id"):
            call["id"] = tcd["id"]
        func = tcd.get("function", {})
        if func.get("name"):
            call["name"] = func["name"]
        if func.get("arguments"):
            call["arguments_str"] += func["arguments"]


def _parse_tool_calls(acc: dict[int, dict]) -> list[ToolCall]:
    return [
        ToolCall(
            id=acc[idx]["id"],
            name=acc[idx]["name"],
            arguments=json.loads(acc[idx]["arguments_str"]) if acc[idx]["arguments_str"] else {},
        )
        for idx in sorted(acc)
    ]


def _parse_usage(data: dict, fallback_model: str | None = None) -> Usage | None:
    """Build a Usage from an OpenAI-compatible response or final stream chunk.

    Returns None if the `usage` block is absent or unparseable. The model
    field falls back to `fallback_model` when the response doesn't echo it
    (some servers omit it on streamed usage chunks).
    """
    block = data.get("usage")
    if not isinstance(block, dict):
        return None
    try:
        return Usage(
            prompt_tokens=int(block.get("prompt_tokens", 0)),
            completion_tokens=int(block.get("completion_tokens", 0)),
            total_tokens=int(block.get("total_tokens", 0)),
            model=data.get("model") or fallback_model,
        )
    except (TypeError, ValueError):
        return None


class InferenceClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        is_batch: bool = False,
        token: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.default_model = model
        self.is_batch = is_batch
        self._token = token
        # The manager refuses requests without its token, so it goes on
        # every request this client sends, including retries.
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._client = httpx.AsyncClient(timeout=600.0, headers=headers)

    @property
    def token(self) -> str | None:
        """The manager's bearer token, or None. Read-only."""
        return self._token

    async def close(self) -> None:
        await self._client.aclose()

    @asynccontextmanager
    async def _stream_with_retry(
        self, url: str, payload: dict
    ) -> AsyncGenerator[httpx.Response, None]:
        """Open a streaming POST, retrying on 503 before yielding.

        For batch clients, any unrecoverable failure (connection error,
        repeated 503, timeout) is re-raised as BatchUnavailableError so
        callers can distinguish batch-backend outages from other errors.
        """
        backoff = _INITIAL_BACKOFF
        try:
            for attempt in range(_MAX_RETRIES):
                yielded = False
                try:
                    async with self._client.stream("POST", url, json=payload) as resp:
                        if resp.status_code != 503:
                            resp.raise_for_status()
                            yielded = True
                            yield resp
                            return
                        retry_after = resp.headers.get("Retry-After")
                    wait = min(float(retry_after) if retry_after else backoff, _MAX_BACKOFF)
                    logger.warning(
                        "503 from inference server on stream (attempt %d/%d), "
                        "retrying in %.1fs",
                        attempt + 1, _MAX_RETRIES, wait,
                    )
                except _RETRYABLE_CONNECTION_ERRORS as exc:
                    # A drop AFTER streaming started can't be retried — that
                    # would replay already-yielded tokens. Re-raise it (and on
                    # the final attempt). Only pre-yield drops are retried.
                    if yielded or attempt == _MAX_RETRIES - 1:
                        raise
                    wait = min(backoff, _MAX_BACKOFF)
                    logger.warning(
                        "connection drop from inference server on stream "
                        "(%s, attempt %d/%d), retrying in %.1fs",
                        type(exc).__name__, attempt + 1, _MAX_RETRIES, wait,
                    )
                await asyncio.sleep(wait)
                backoff = min(backoff * 2, _MAX_BACKOFF)
            # Final attempt
            async with self._client.stream("POST", url, json=payload) as resp:
                resp.raise_for_status()
                yield resp
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            if self.is_batch:
                raise BatchUnavailableError(f"{type(exc).__name__}: {exc}") from exc
            raise

    async def _post_with_retry(self, payload: dict) -> httpx.Response:
        """POST to /v1/chat/completions with exponential backoff on 503.

        For batch clients, any unrecoverable failure (connection error,
        repeated 503, timeout) is re-raised as BatchUnavailableError so
        callers can distinguish batch-backend outages from other errors.
        """
        url = f"{self.base_url}/v1/chat/completions"
        backoff = _INITIAL_BACKOFF
        try:
            for attempt in range(_MAX_RETRIES):
                try:
                    resp = await self._client.post(url, json=payload)
                except _RETRYABLE_CONNECTION_ERRORS as exc:
                    if attempt == _MAX_RETRIES - 1:
                        raise
                    wait = min(backoff, _MAX_BACKOFF)
                    logger.warning(
                        "connection drop from inference server (%s, attempt %d/%d), "
                        "retrying in %.1fs",
                        type(exc).__name__, attempt + 1, _MAX_RETRIES, wait,
                    )
                    await asyncio.sleep(wait)
                    backoff = min(backoff * 2, _MAX_BACKOFF)
                    continue
                if resp.status_code != 503:
                    resp.raise_for_status()
                    return resp
                retry_after = float(resp.headers.get("Retry-After", backoff))
                wait = min(retry_after, _MAX_BACKOFF)
                logger.warning(
                    "503 from inference server (attempt %d/%d), retrying in %.1fs",
                    attempt + 1, _MAX_RETRIES, wait,
                )
                await asyncio.sleep(wait)
                backoff = min(backoff * 2, _MAX_BACKOFF)
            # Final attempt - let it raise on any error
            resp = await self._client.post(url, json=payload)
            resp.raise_for_status()
            return resp
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            if self.is_batch:
                raise BatchUnavailableError(f"{type(exc).__name__}: {exc}") from exc
            raise

    async def complete(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        model: str | None = None,
        reasoning: Literal["on", "off", "auto"] | None = None,
        max_tokens: int | None = None,
    ) -> CompletionResult:
        """Send a non-streaming completion request.

        Returns a CompletionResult indicating either a text response
        or a list of tool calls the model wants to make.
        """
        resolved_model = model or self.default_model
        payload: dict = {"model": resolved_model, "messages": messages, "stream": False}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if reasoning is not None:
            payload = shape_request(payload, resolved_model, reasoning)
            if reasoning == "on" and "chat_template_kwargs" not in payload:
                logger.debug("reasoning control requested but no-op for model %s", resolved_model)
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        resp = await self._post_with_retry(payload)
        data = resp.json()
        message = data["choices"][0]["message"]
        usage = _parse_usage(data, resolved_model)
        if usage is not None:
            logger.info(
                "inference complete model=%s prompt=%d completion=%d total=%d",
                usage.model, usage.prompt_tokens, usage.completion_tokens, usage.total_tokens,
            )

        raw_calls = message.get("tool_calls")
        if raw_calls:
            parsed = []
            for tc in raw_calls:
                func = tc["function"]
                args = func["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)
                parsed.append(ToolCall(
                    id=tc["id"],
                    name=func["name"],
                    arguments=args,
                ))
            return CompletionResult(type="tool_calls", tool_calls=parsed, usage=usage)

        reasoning_text = extract_reasoning(data)
        return CompletionResult(
            type="text",
            content=message.get("content", ""),
            reasoning=reasoning_text,
            usage=usage,
        )

    def _stream_payload(
        self, messages: list[dict], tools: list[dict] | None, model: str | None,
        reasoning: Literal["on", "off", "auto"] | None, max_tokens: int | None,
    ) -> tuple[str, dict]:
        """The model name and JSON body of a streaming request."""
        resolved_model = model or self.default_model
        payload: dict = {
            "model": resolved_model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if reasoning is not None:
            payload = shape_request(payload, resolved_model, reasoning)
            if reasoning == "on" and "chat_template_kwargs" not in payload:
                logger.debug("reasoning control requested but no-op for model %s", resolved_model)
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        return resolved_model, payload

    async def stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        model: str | None = None,
        reasoning: Literal["on", "off", "auto"] | None = None,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[str | list[ToolCall] | StreamEnd, None]:
        """Send a streaming completion request.

        Yields str tokens for text responses. If the model returns tool calls
        instead, accumulates all tool-call deltas and yields a single
        list[ToolCall] as the only item.

        For text responses, after the SSE stream ends, yields a final
        `StreamEnd(finish_reason, chunks_yielded)` sentinel. Tool-call
        responses do not get a trailing StreamEnd; the tool-call list itself
        signals end-of-stream.
        """
        resolved_model, payload = self._stream_payload(
            messages, tools, model, reasoning, max_tokens)

        # Accumulators for tool-call deltas
        tool_call_acc: dict[int, dict] = {}  # index -> {id, name, arguments_str}
        is_tool_response = False
        chunks_yielded = 0
        finish_reason = "unknown"
        usage: Usage | None = None
        url = f"{self.base_url}/v1/chat/completions"

        async with self._stream_with_retry(url, payload) as resp:
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)

                # Servers emitting include_usage send a final chunk with
                # choices=[] and a populated usage block. Capture and skip.
                if not chunk.get("choices"):
                    parsed = _parse_usage(chunk, resolved_model)
                    if parsed is not None:
                        usage = parsed
                    continue

                choice = chunk["choices"][0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta", {})

                # Check for tool call deltas
                tc_deltas = delta.get("tool_calls")
                if tc_deltas is not None:
                    is_tool_response = True
                    _add_tool_call_deltas(tool_call_acc, tc_deltas)
                    continue

                # Regular text content
                content = delta.get("content")
                if content is not None:
                    chunks_yielded += 1
                    yield content

        if usage is not None:
            logger.info(
                "inference stream model=%s prompt=%d completion=%d total=%d finish=%s",
                usage.model, usage.prompt_tokens, usage.completion_tokens,
                usage.total_tokens, finish_reason,
            )

        # If we accumulated tool calls, yield them as a single list
        if is_tool_response and tool_call_acc:
            yield _parse_tool_calls(tool_call_acc)
        else:
            # Text-output path: emit a sentinel describing how the stream ended.
            yield StreamEnd(
                finish_reason=finish_reason,
                chunks_yielded=chunks_yielded,
                usage=usage,
            )

    async def reply_stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        model: str | None = None,
        reasoning: Literal["on", "off", "auto"] | None = None,
        max_tokens: int | None = None,
    ) -> AsyncGenerator[TextDelta | ReasoningDelta | ModelReply, None]:
        """Send a streaming completion request and keep everything in the reply.

        Yields TextDelta and ReasoningDelta items as they arrive, then always
        one ModelReply, including for tool calls and for a reply cut off at
        max_tokens. Raises json.JSONDecodeError when a reply that was not cut
        off has malformed tool arguments, and ReplyInterruptedError when the
        server reports an error or the stream ends before the reply does.
        """
        resolved_model, payload = self._stream_payload(
            messages, tools, model, reasoning, max_tokens)
        text: list[str] = []
        thoughts: list[str] = []
        calls: dict[int, dict] = {}
        finish_reason = "unknown"
        finished = False
        usage: Usage | None = None

        async with self._stream_with_retry(
            f"{self.base_url}/v1/chat/completions", payload
        ) as resp:
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    finished = True
                    break
                chunk = json.loads(data)
                if error := chunk.get("error"):
                    detail = error.get("message") if isinstance(error, dict) else None
                    raise ReplyInterruptedError(
                        f"the model server reported an error: {detail or error}")
                if not chunk.get("choices"):
                    usage = _parse_usage(chunk, resolved_model) or usage
                    continue
                choice = chunk["choices"][0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                    finished = True
                delta = choice.get("delta") or {}
                if thought := delta.get("reasoning_content"):
                    thoughts.append(thought)
                    yield ReasoningDelta(thought)
                if content := delta.get("content"):
                    text.append(content)
                    yield TextDelta(content)
                _add_tool_call_deltas(calls, delta.get("tool_calls") or [])

        if not finished:
            raise ReplyInterruptedError("the model server ended the reply early")

        reply = ModelReply(
            text="".join(text), reasoning="".join(thoughts), tool_calls=[],
            finish_reason=finish_reason, usage=usage)
        if reply.cut_off:
            reply.partial_tool_call = bool(calls)
        else:
            reply.tool_calls = _parse_tool_calls(calls)
        logger.info(
            "inference reply model=%s prompt=%s completion=%s reasoning_chars=%d "
            "text_chars=%d tool_calls=%d finish=%s",
            usage.model if usage else resolved_model,
            usage.prompt_tokens if usage else "?",
            usage.completion_tokens if usage else "?",
            len(reply.reasoning), len(reply.text), len(calls), finish_reason,
        )
        yield reply
