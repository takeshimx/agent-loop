"""Gemini provider: implements the ToolCallingProvider contract.

Gemini calls it "function calling" (same idea as OpenAI's tool use). This maps
our neutral types onto google-genai's shape and back into a LLMTurn. The
`google-genai` package is an optional dependency (pip install "agent-loop[gemini]").
"""

from __future__ import annotations

from typing import Any

from ..tools import ToolSpec
from .base import LLMTurn, ToolCall


class GeminiProvider:
    """Drives Gemini's generate_content with function calling."""

    name = "gemini"

    def __init__(self, client: Any = None) -> None:
        # Lazy import so core install stays dependency-free.
        if client is None:
            from google import genai

            client = genai.Client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY from env
        self.client = client

    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        *,
        model: str,
    ) -> LLMTurn:
        """Call Gemini once and return a single normalized turn."""
        contents, system = self._to_gemini_contents(messages)

        config: dict[str, Any] = {}
        if system:
            config["system_instruction"] = system
        if tools:
            config["tools"] = [
                {"function_declarations": [t.to_gemini() for t in tools]}
            ]

        response = self.client.models.generate_content(
            model=model, contents=contents, config=config or None
        )

        # Normalize function calls (if any) into our neutral ToolCall list.
        tool_calls: list[ToolCall] = []
        text_parts: list[str] = []
        candidate = response.candidates[0]
        for i, part in enumerate(candidate.content.parts):
            fn = getattr(part, "function_call", None)
            if fn is not None:
                tool_calls.append(
                    ToolCall(
                        id=f"{fn.name}-{i}",        # Gemini gives no id; synthesize one
                        name=fn.name,
                        args=dict(fn.args or {}),   # already a dict, no JSON parsing
                    )
                )
            elif getattr(part, "text", None):
                text_parts.append(part.text)

        usage = {}
        meta = getattr(response, "usage_metadata", None)
        if meta is not None:
            usage = {
                "input": getattr(meta, "prompt_token_count", None),
                "output": getattr(meta, "candidates_token_count", None),
            }

        text = "".join(text_parts) or None
        return LLMTurn(text=text, tool_calls=tool_calls, usage=usage)

    def _to_gemini_contents(
        self, messages: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Convert our transcript into Gemini contents + system instruction.

        Gemini has no 'system' role (it goes in config) and uses 'model' instead
        of 'assistant'. Tool results become function_response parts.
        """
        system: str | None = None
        contents: list[dict[str, Any]] = []

        for m in messages:
            role = m["role"]
            if role == "system":
                system = m["content"]
            elif role == "tool":
                contents.append(
                    {
                        "role": "user",
                        "parts": [
                            {
                                "function_response": {
                                    "name": m.get("name", ""),
                                    "response": {"result": m["content"]},
                                }
                            }
                        ],
                    }
                )
            else:
                gemini_role = "model" if role == "assistant" else "user"
                contents.append(
                    {"role": gemini_role, "parts": [{"text": m.get("content") or ""}]}
                )

        return contents, system
