"""Tests for the @tool decorator and JSON Schema generation."""

from __future__ import annotations

from agent_loop import tool


def test_schema_from_signature():
    @tool
    def add(a: int, b: int) -> dict:
        "Add two integers."
        return {"sum": a + b}

    assert add.name == "add"
    assert add.description == "Add two integers."
    assert add.parameters["properties"]["a"]["type"] == "integer"
    assert add.parameters["required"] == ["a", "b"]


def test_default_makes_param_optional():
    @tool
    def greet(name: str, polite: bool = True) -> dict:
        "Greet someone."
        return {"name": name}

    # polite has a default -> not required.
    assert greet.parameters["required"] == ["name"]


def test_run_returns_raw_data():
    @tool
    def add(a: int, b: int) -> dict:
        "Add."
        return {"sum": a + b}

    assert add.run(a=2, b=3) == {"sum": 5}


def test_renders_to_provider_shapes():
    @tool
    def add(a: int, b: int) -> dict:
        "Add."
        return {"sum": a + b}

    assert add.to_openai()["type"] == "function"
    assert add.to_gemini()["name"] == "add"
