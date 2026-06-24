"""The agent loop: a single LLM driving a tool-use cycle until it answers.

This is the core. One interpreting LLM selects tools, we execute them,
feed raw results back, and repeat up to max_iterations until the LLM produces a
final answer. Provider-agnostic; tools return raw data (the LLM composes).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .events import EventSink, emit
from .reflection import BoundedReflection
from .tools import ToolSpec

# Provider contract lives in providers/base.py; imported lazily to keep core light.
from .providers.base import LLMTurn, ToolCall, ToolCallingProvider


@dataclass
class RunResult:
    """What a run produced."""
    text: str | None                       # final natural-language answer
    iterations: int                        # how many loop turns it took
    messages: list[dict[str, Any]]         # full transcript (for inspection)
    stopped_reason: str                    # "final" | "max_iterations"
    tool_results: list[dict[str, Any]] = field(default_factory=list)

    def render(self, mode: str = "llm") -> str:
        if mode == "llm":
            return self.text or ""
        if mode == "raw":
            return json.dumps(self.tool_results, ensure_ascii=False, indent=2)
        if mode == "markdown":
            return _to_markdown(self.tool_results)
        raise ValueError(f"unknown render mode: {mode}")


class AgentLoop:
    """Drives the tool-use cycle for a single LLM."""

    def __init__(
        self,
        provider: ToolCallingProvider,
        tools: list[ToolSpec],
        *,
        model: str,
        max_iterations: int = 6,
        events: EventSink | None = None,
        reflection: BoundedReflection | None = None,
    ) -> None:
        self.provider = provider
        self.tools = tools
        self.model = model
        self.max_iterations = max_iterations
        self.events = events
        self.reflection = reflection
        # name -> ToolSpec, so we can look up a tool the LLM asked for.
        self._by_name = {t.name: t for t in tools}
    
    def run(self, prompt: str, *, system: str | None = None) -> RunResult:
        """Run the loop until a final answer or max_iterations."""
        messages: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        for i in range(1, self.max_iterations + 1):
            turn: LLMTurn = self.provider.generate(
                messages, self.tools, model=self.model
            )

            # Surface this turn's token usage (providers fill turn.usage; may be empty).
            if turn.usage:
                emit(self.events, "token", **turn.usage)

            # No tool calls -> the LLM is done. Return its answer.
            if not turn.tool_calls:
                emit(self.events, "final", text=turn.text)
                return RunResult(
                    text=turn.text,
                    iterations=i,
                    messages=messages,
                    stopped_reason="final",
                    tool_results=tool_results,
                )
            
            # Record the assistant turn that requested tools.
            messages.append(
                {"role": "assistant", "content": turn.text, "tool_calls": turn.tool_calls}
            )

            # Execute each requested tool and feed raw results back.
            for call in turn.tool_calls:
                result = self._run_tool(call)
                tool_results.append({"name": call.name, "args": call.args, "result": result})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": result,
                    }
                )
        
        # Ran out of iterations without a final answer.
        return RunResult(
            text=None,
            iterations=self.max_iterations,
            messages=messages,
            stopped_reason="max_iterations",
            tool_results=tool_results,
        )
    
    def _run_tool(self, call: ToolCall) -> Any:
        """Look up and execute one tool call, returning its raw data."""
        spec = self._by_name.get(call.name)
        if spec is None:
            # The LLM hallucinated a tool name. Tell it, don't crash.
            return {"error": f"unknown tool: {call.name}"}
        
        emit(self.events, "tool_start", name=call.name, args=call.args)

        def invoke():
            return spec.run(**call.args)

        try:
            # Run through the retry policy if provided, else just call once.
            result = self.reflection.run(invoke) if self.reflection else invoke()
        except Exception as error:
            # Retries exhausted or non-retryable: feed the error back to the LLM
            # as raw data instead of crashing the loop.
            result = {"error": f"{type(error).__name__}: {error}"}

        emit(self.events, "tool_end", name=call.name, result=result)
        return result


def _to_markdown(tool_results: list[dict[str, Any]]) -> str:
    """Render raw tool results as markdown without calling an LLM.

    dict -> a key/value table; list of dicts -> a column table; anything else
    falls back to a JSON code block.
    """
    blocks: list[str] = []
    for tr in tool_results:
        blocks.append(f"### {tr['name']}")
        data = tr["result"]
        if isinstance(data, dict):
            blocks.append("| key | value |")
            blocks.append("| --- | --- |")
            for k, v in data.items():
                blocks.append(f"| {k} | {v} |")
        elif isinstance(data, list) and data and isinstance(data[0], dict):
            cols = list(data[0].keys())
            blocks.append("| " + " | ".join(cols) + " |")
            blocks.append("| " + " | ".join("---" for _ in cols) + " |")
            for row in data:
                blocks.append("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |")
        else:
            blocks.append("```json")
            blocks.append(json.dumps(data, ensure_ascii=False))
            blocks.append("```")
        blocks.append("")
    return "\n".join(blocks).strip()
