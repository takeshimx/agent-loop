"""Toy tools for the example agent: zero domain, runnable right after clone.

Both return RAW data (ADR-050). The loop's LLM composes the final answer.
"""

from __future__ import annotations

from agent_loop import tool

# A tiny in-memory "database" standing in for a real lookup tool.
_CITY_POP = {
    "tokyo": 13960000,
    "osaka": 2691000,
    "nagoya": 2320000,
}


@tool
def calculator(a: float, b: float, op: str) -> dict:
    """Compute a basic arithmetic operation. op is one of: add, sub, mul, div."""
    ops = {
        "add": a + b,
        "sub": a - b,
        "mul": a * b,
        "div": a / b if b != 0 else None,
    }
    return {"a": a, "b": b, "op": op, "result": ops.get(op)}


@tool
def city_population(city: str) -> dict:
    """Look up the population of a city. Returns raw data, not prose."""
    key = city.strip().lower()
    return {"city": city, "population": _CITY_POP.get(key)}


TOY_TOOLS = [calculator, city_population]
