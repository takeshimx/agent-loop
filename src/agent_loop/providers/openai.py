"""OpenAI provider: implements the ToolCallingProvider contract.

Translates our neutral types (ToolSpec / messages) into OpenAI's tool-calling
shape, calls the API, and translates the response back into a LLMTurn. The
`openai` package is an optional dependency (pip install "agent-loop[openai]").
"""

from __future__ import annotations

import json
from typing import Any

from ..tools import ToolSpec
from .base import LLMTurn, ToolCall


class OpenAIProvider:
    """Drives OpenAI's chat completions with tool calling."""

    name = "openai"

    def __init__(self, client: Any = None) -> None:
        # Lazy import so core install stays dependency-free.
        if client is None:
            from openai import OpenAI
            
            client = OpenAI() # reads OPENAI_API_KEY from env
        self.client = client
    
    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
        *,
        model: str,
    ) -> LLMTurn:
        """Call OpenAI once and return a single normalized turn."""
        response = self.client.chat.completions.create(
            model=model,
            messages=self._to_openai_messages(messages),
            tools=[t.to_openai() for t in tools] or None,
        )
        choice = response.choices[0].message

        # Normalize tool calls (if any) into our neutral ToolCall list
        tool_calls: list[ToolCall] = []
        for tc in choice.tool_calls or []:
            tool_calls.append(
                ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    args=json.loads(tc.function.arguments or "{}"),
                )
            )
        
        usage = {}
        if response.usage is not None:
            usage = {
                "input": response.usage.prompt_tokens,
                "output": response.usage.completion_tokens,
            }
        
        return LLMTurn(text=choice.content, tool_calls=tool_calls, usage=usage)
    
    def _to_openai_messages(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Convert our transcript into OpenAI's expected message shape.

        Our 'tool' messages carry raw data in `content`; OpenAI wants that as a
        string, so we JSON-encode non-string tool results here.
        """
        out: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "tool" and not isinstance(m["content"], str):
                out.append({**m, "content": json.dumps(m["content"])})
            else:
                out.append(m)
        return out