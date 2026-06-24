"""Provider contract shared by all LLM backends.

The loop talks to providers only through these types. Each concrete provider
(OpenAI, Gemini) translates its own SDK shape into a LLMTurn, so the loop stays
provider-agnostic. Zero dependencies here: Protocol + dataclasses only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..tools import ToolSpec


@dataclass
class ToolCall:
    """One tool invocation the LLM asked for."""
    id: str                     # provider-issued id, echoed back with the result
    name: str                   # tool name the LLM chose
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMTurn:
    """One turn from the LLM: either a final answer, tool calls, or both.

    - text       : natural-language content (may be None when only calling tools)
    - tool_calls : tools the LLM wants run (empty list = it's done)
    - usage      : optional token/cost info for observability
    """

    text: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class ToolCallingProvider(Protocol):
    """What the loop requires of any provider.

    A provider must expose a name and a generate() that takes the running
    transcript plus the available tools, and returns a single LLMTurn.
    """

    name: str

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        *,
        model: str,
    ) -> LLMTurn: ...