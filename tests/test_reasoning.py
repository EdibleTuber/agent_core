# tests/test_reasoning.py
"""Tests for the reasoning module."""
from dataclasses import dataclass, field

import pytest

from agent_core.reasoning import shape_request, extract_reasoning, can_turn_thinking_off, decide_mode, show_reasoning, _identify_family


@dataclass
class _StubConversation:
    """Minimal stand-in for an agent's Conversation type.

    Matches the duck-typed _ConversationLike Protocol that decide_mode reads.
    The override is stored under overrides["reasoning"] so the stub matches
    where /think writes and where PAL's /status reads.
    """
    overrides: dict = field(default_factory=dict)


def test_identify_family_gemma4():
    assert _identify_family("gemma-4-26b-a4b-it-q4_k_m") == "gemma"


def test_identify_family_gemma3():
    assert _identify_family("gemma-3-27b-it-q4_k_m") == "gemma"


def test_identify_family_qwen3():
    assert _identify_family("qwen3-35b-a3b-q4_k_m") == "qwen3"


def test_identify_family_unknown():
    assert _identify_family("llama-3.1-8b") is None


def test_shape_request_gemma_on():
    body = {"model": "gemma-4-26b", "messages": []}
    result = shape_request(body, "gemma-4-26b-a4b-it-q4_k_m", "on")
    assert result["chat_template_kwargs"]["enable_thinking"] is True


def test_shape_request_gemma_off():
    body = {"model": "gemma-4-26b", "messages": []}
    result = shape_request(body, "gemma-4-26b-a4b-it-q4_k_m", "off")
    assert result["chat_template_kwargs"]["enable_thinking"] is False


def test_shape_request_preserves_existing_kwargs():
    body = {"model": "gemma-4-26b", "messages": [], "chat_template_kwargs": {"other": 42}}
    result = shape_request(body, "gemma-4-26b-a4b-it-q4_k_m", "on")
    assert result["chat_template_kwargs"]["other"] == 42
    assert result["chat_template_kwargs"]["enable_thinking"] is True


def test_shape_request_unknown_model_noop():
    body = {"model": "llama-3.1-8b", "messages": []}
    original = dict(body)
    result = shape_request(body, "llama-3.1-8b", "on")
    assert result == original


@pytest.mark.parametrize("model", [
    "qwen3-35b-a3b-q4_k_m",
    "Qwen3.6-35B-A3B-UD-IQ4_NL_XL",
    "Qwen3.8-27B-UD-Q6_K",
])
def test_identify_family_qwen3_in_any_case(model):
    assert _identify_family(model) == "qwen3"


def test_identify_family_gemma_in_any_case():
    assert _identify_family("Gemma-4-26B-A4B-it-Q4_K_M") == "gemma"


@pytest.mark.parametrize("mode, thinking", [("on", True), ("off", False)])
def test_shape_request_qwen3_sends_an_explicit_mode(mode, thinking):
    body = {"model": "Qwen3.6-35B", "messages": []}
    result = shape_request(body, "Qwen3.6-35B-A3B-UD-IQ4_NL_XL", mode)
    assert result["chat_template_kwargs"] == {"enable_thinking": thinking}
    assert "chat_template_kwargs" not in body


def test_shape_request_auto_leaves_qwen3_at_its_own_default():
    """Qwen3 thinks unless told not to; auto sends nothing."""
    body = {"model": "Qwen3.6-35B", "messages": []}
    assert shape_request(body, "Qwen3.6-35B-A3B-UD-IQ4_NL_XL", "auto") == body


def test_shape_request_auto_keeps_gemma_off():
    body = {"model": "gemma-4-26b", "messages": []}
    result = shape_request(body, "gemma-4-26b-a4b-it-q4_k_m", "auto")
    assert result["chat_template_kwargs"]["enable_thinking"] is False


def test_shape_request_auto_unknown_model_noop():
    body = {"model": "llama-3.1-8b", "messages": []}
    assert shape_request(body, "llama-3.1-8b", "auto") == body


def test_extract_reasoning_present():
    response = {
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "The answer is 42.",
                "reasoning_content": "Let me think about this step by step...",
            }
        }]
    }
    assert extract_reasoning(response) == "Let me think about this step by step..."


def test_extract_reasoning_absent():
    response = {
        "choices": [{
            "message": {"role": "assistant", "content": "hello"}
        }]
    }
    assert extract_reasoning(response) is None


def test_extract_reasoning_empty_string():
    response = {
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "hello",
                "reasoning_content": "",
            }
        }]
    }
    assert extract_reasoning(response) is None


def test_decide_mode_override_on():
    conv = _StubConversation(overrides={"reasoning": "on"})
    assert decide_mode(conv) == "on"


def test_decide_mode_override_off():
    conv = _StubConversation(overrides={"reasoning": "off"})
    assert decide_mode(conv) == "off"


def test_decide_mode_no_override():
    conv = _StubConversation()
    assert decide_mode(conv) == "auto"


def test_shape_request_does_not_mutate_input():
    body = {"model": "gemma-4-26b", "messages": []}
    shape_request(body, "gemma-4-26b-a4b-it-q4_k_m", "on")
    assert "chat_template_kwargs" not in body


def test_decide_mode_ignores_unknown_override_values():
    """auto, garbage, None, etc. fall through to the default of auto."""
    conv = _StubConversation(overrides={"reasoning": "auto"})
    assert decide_mode(conv) == "auto"
    conv = _StubConversation(overrides={"reasoning": "garbage"})
    assert decide_mode(conv) == "auto"
    conv = _StubConversation(overrides={"reasoning": None})
    assert decide_mode(conv) == "auto"


def test_decide_mode_works_with_objects_without_overrides():
    """Defensive: an object without an overrides attribute returns auto, no raise."""
    class _NoOverrides:
        pass
    assert decide_mode(_NoOverrides()) == "auto"


@pytest.mark.parametrize("overrides, shown", [
    ({}, True), ({"reasoning_display": "show"}, True),
    ({"reasoning_display": "hide"}, False), (None, True)])
def test_show_reasoning(overrides, shown):
    assert show_reasoning(_StubConversation(overrides=overrides)) is shown


def test_show_reasoning_without_overrides():
    assert show_reasoning(object()) is True


@pytest.mark.parametrize("model, mode, expected", [
    ("Qwen3.6-35B-A3B", "auto", True), ("Qwen3.6-35B-A3B", "on", True),
    ("Qwen3.6-35B-A3B", "off", False),
    ("gemma-4-26b", "auto", False), ("gemma-4-26b", "on", True),
    ("Devstral-small", "auto", False), ("Devstral-small", "on", False)])
def test_can_turn_thinking_off(model, mode, expected):
    """True only when "off" would send a different request."""
    assert can_turn_thinking_off(model, mode) is expected
