"""agent-loop: a framework-free agent runtime (single-LLM tool-use loop).

Public API. Import the essentials directly:

    from agent_loop import AgentLoop, tool
    from agent_loop.providers import OpenAIProvider, GeminiProvider
"""

from __future__ import annotations

from .events import Event, EventSink, emit
from .loop import AgentLoop, RunResult
from .providers.base import LLMTurn, ToolCall, ToolCallingProvider
from .reflection import BoundedReflection  # added in a later step
from .tools import ToolSpec, tool

__version__ = "0.0.1"

__all__ = [
    "AgentLoop",
    "RunResult",
    "tool",
    "ToolSpec",
    "LLMTurn",
    "ToolCall",
    "ToolCallingProvider",
    "Event",
    "EventSink",
    "emit",
    "BoundedReflection",
    "__version__",
]