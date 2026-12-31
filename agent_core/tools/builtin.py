"""Builtin tools shipped with agent_core.

Read-only shell-style tools (vault-scoped, pure-Python) plus
tools backed by framework managers already wired by run_daemon. All can be
opted out via the agent's `disabled_builtins` ClassVar.
"""
from agent_core.tools.base import Tool
from agent_core.tools._framework import (
    AddLearning,
    FetchUrl,
    LookupName,
    Outline,
    SearchVault,
    SearchWeb,
    UpdateScratch,
)
from agent_core.tools._shell import Cat, Find, Grep, Head, Ls, ReadLines, Tail


BUILTIN_TOOLS: list[type[Tool]] = [
    Cat, Head, Tail, Ls, Grep, Find, ReadLines,
    FetchUrl, SearchVault, LookupName, Outline, SearchWeb, UpdateScratch, AddLearning,
]
