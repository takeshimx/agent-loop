"""LLM providers for the agent loop.

Base contract types are always importable (zero-dependency). Concrete providers
are exposed by name but their heavy SDKs load lazily, so importing this package
never requires openai/google-genai to be installed.
"""

from __future__ import annotations

from .base import LLMTurn, ToolCall, ToolCallingProvider


__all__ = [
    "LLMTurn",
    "ToolCall",
    "ToolCallingProvider",
    "OpenAIProvider",
    "GeminiProvider",
]


def __getattr__(name: str):
    """Lazily expose concrete providers without importing their SDKs upfront."""
    if name == "OpenAIProvider":
        from .openai import OpenAIProvider

        return OpenAIProvider
    if name == "GeminiProvider":
        from .gemini import GeminiProvider

        return GeminiProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")