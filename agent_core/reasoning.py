# agent_core/reasoning.py
"""Reasoning model control -- per-request toggle and response extraction.

Maps model names to families and dispatches reasoning control per family.
Gemma and Qwen3 both take chat_template_kwargs.enable_thinking. They differ in
"auto", the mode when nobody has set one: Gemma is told not to think, Qwen3 is
left at its template's own default, which is to think.
"""
from __future__ import annotations

from typing import Literal, Protocol

Mode = Literal["on", "off", "auto"]


class _ConversationLike(Protocol):
    """Duck-typed contract for what `decide_mode` reads from its argument.

    Any object with an `overrides` dict containing a "reasoning" key set to
    "on" or "off" will satisfy this. Concrete agents (e.g. agent_core's
    Conversation class) match without explicit subclassing.
    """
    overrides: dict


#: Lowercase name prefixes; model names are matched in any case.
_MODEL_FAMILIES: dict[str, str] = {
    "gemma-4": "gemma",
    "gemma-3": "gemma",
    "qwen3":   "qwen3",
}


def _identify_family(model: str) -> str | None:
    name = model.lower()
    for prefix, family in _MODEL_FAMILIES.items():
        if name.startswith(prefix):
            return family
    return None


def shape_request(body: dict, model: str, mode: Mode) -> dict:
    body = dict(body)
    if "chat_template_kwargs" in body:
        body["chat_template_kwargs"] = dict(body["chat_template_kwargs"])
    match _identify_family(model):
        case "gemma":
            body.setdefault("chat_template_kwargs", {})["enable_thinking"] = (mode == "on")
        case "qwen3":
            if mode != "auto":
                body.setdefault("chat_template_kwargs", {})["enable_thinking"] = (mode == "on")
        case None:
            pass
    return body


def extract_reasoning(response: dict) -> str | None:
    msg = response["choices"][0]["message"]
    return msg.get("reasoning_content") or None


def decide_mode(conversation: _ConversationLike) -> Mode:
    """The channel's /think setting, or "auto" when it has none."""
    overrides = getattr(conversation, "overrides", None)
    if isinstance(overrides, dict):
        override = overrides.get("reasoning")
        if override in ("on", "off"):
            return override
    return "auto"


def show_reasoning(conversation: _ConversationLike) -> bool:
    """False only when the channel has /think hide set."""
    overrides = getattr(conversation, "overrides", None)
    return not (isinstance(overrides, dict)
                and overrides.get("reasoning_display") == "hide")


def can_turn_thinking_off(model: str, mode: Mode) -> bool:
    """Whether mode "off" would send `model` a different request than `mode`."""
    return shape_request({}, model, mode) != shape_request({}, model, "off")
