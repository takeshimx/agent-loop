"""Tool abstraction for the agent loop.

A tool is a plain Python function turned into something the LLM can call.
Core principle (ADR-050): tools return RAW DATA, never prose. The orchestrator
(the calling LLM) composes the final answer. This keeps tools as pure data
fetchers and lets the loop synthesize across multiple tool results.
"""

from __future__ import annotations

import inspect
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, get_origin, get_type_hints

# Minimal Python-type -> JSON-Schema-type mapping. Standard library only.
_JSON_TYPES: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _json_type(annotation: Any) -> str:
    """Map a Python annotation to a JSON Schema primitive type name."""
    origin = get_origin(annotation)
    if origin in (list, tuple):
        return "array"
    if origin is dict:
        return "object"
    return _JSON_TYPES.get(annotation, "string")


@dataclass
class ToolSpec:
    """Provider-agnostic description of a callable tool.

    `parameters` is a JSON Schema object derived from the function signature.
    `run` executes the underlying function and returns RAW data.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    run: Callable[..., Any]

    def to_openai(self) -> dict[str, Any]:
        """Render this spec in OpenAI tool-calling shape"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
    
    def to_gemini(self) -> dict[str, Any]:
        """Render this spec in Gemini function-declaration shape."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
        }


def _build_parameters(func: Callable[..., Any]) -> dict[str, Any]:
    """Build a JSON Schema 'object' from the function's signature + type hints."""
    signature = inspect.signature(func)
    hints = get_type_hints(func)

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in signature.parameters.items():
        annotation = hints.get(param_name, str)
        properties[param_name] = {"type": _json_type(annotation)}
        # A parameter with no default is required.
        if param.default is inspect.Parameter.empty:
            required.append(param_name)
    
    schema: dict[str, Any] =  {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def tool(
    _func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
) -> Any:
    """Decorator that turns a plain function into a ToolSpec.

    The function's docstring becomes the tool description (what the LLM reads to
    decide when to call it), and its signature becomes the JSON Schema.

    Usage:
        @tool
        def add(a: int, b: int) -> dict:
            "Add two integers and return the raw result."
            return {"sum": a + b}
    """

    def wrap(func: Callable[..., Any]) -> ToolSpec:
        description = inspect.getdoc(func) or ""
        spec = ToolSpec(
            name=name or func.__name__,
            description=description,
            parameters=_build_parameters(func),
            run=func,
        )
        return spec
    
    # Support both @tool and @tool(...) forms.
    if _func is not None:
        return wrap(_func)
    return wrap
