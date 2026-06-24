"""Shared test fixtures: a scriptable fake provider, no real API needed."""

from __future__ import annotations

import pytest

from agent_loop.providers.base import LLMTurn, ToolCall


class ScriptedProvider:
    """A provider that returns pre-scripted turns, one per call.

    Pass a list of LLMTurn objects; each generate() pops the next one. Lets
    tests drive the loop deterministically without hitting an LLM.
    """

    name = "scripted"

    def __init__(self, turns: list[LLMTurn]) -> None:
        self._turns = list(turns)
        self.seen_messages: list[list[dict]] = []

    def generate(self, messages, tools, *, model):
        self.seen_messages.append(list(messages))
        return self._turns.pop(0)


@pytest.fixture
def make_tool_call():
    """Factory for ToolCall objects in tests."""

    def _make(name, args, id="1"):
        return ToolCall(id=id, name=name, args=args)

    return _make
