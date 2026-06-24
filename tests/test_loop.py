"""Tests for the agent loop: tool-use cycle, termination, unknown tools."""

from __future__ import annotations

from agent_loop import AgentLoop, BoundedReflection, tool
from agent_loop.providers.base import LLMTurn, ToolCall

from .conftest import ScriptedProvider


@tool
def add(a: int, b: int) -> dict:
    "Add two integers."
    return {"sum": a + b}


def test_loop_runs_tool_then_answers():
    provider = ScriptedProvider(
        [
            LLMTurn(tool_calls=[ToolCall(id="1", name="add", args={"a": 2, "b": 3})]),
            LLMTurn(text="The sum is 5."),
        ]
    )
    events = []
    agent = AgentLoop(provider=provider, tools=[add], model="x", events=events.append)
    result = agent.run("add 2 and 3")

    assert result.text == "The sum is 5."
    assert result.iterations == 2
    assert result.stopped_reason == "final"
    assert [e.type for e in events] == ["tool_start", "tool_end", "final"]


def test_loop_stops_at_max_iterations():
    # Provider always asks for a tool, never answers -> must hit the cap.
    forever = [
        LLMTurn(tool_calls=[ToolCall(id=str(i), name="add", args={"a": 1, "b": 1})])
        for i in range(10)
    ]
    agent = AgentLoop(
        provider=ScriptedProvider(forever), tools=[add], model="x", max_iterations=3
    )
    result = agent.run("loop forever")

    assert result.stopped_reason == "max_iterations"
    assert result.iterations == 3


def test_unknown_tool_does_not_crash():
    provider = ScriptedProvider(
        [
            LLMTurn(tool_calls=[ToolCall(id="1", name="ghost", args={})]),
            LLMTurn(text="recovered"),
        ]
    )
    agent = AgentLoop(provider=provider, tools=[add], model="x")
    result = agent.run("call a missing tool")

    # The loop fed an error back and the LLM recovered.
    assert result.text == "recovered"
    assert result.stopped_reason == "final"


def test_reflection_recovers_flaky_tool():
    # A tool that fails twice (retryable) then succeeds, inside the loop.
    state = {"n": 0}

    @tool
    def flaky(x: int) -> dict:
        "A flaky tool that succeeds on the third try."
        state["n"] += 1
        if state["n"] < 3:
            raise TimeoutError("transient")
        return {"value": x}

    provider = ScriptedProvider(
        [
            LLMTurn(tool_calls=[ToolCall(id="1", name="flaky", args={"x": 7})]),
            LLMTurn(text="done"),
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tools=[flaky],
        model="x",
        reflection=BoundedReflection(max_retries=2),
    )
    result = agent.run("use the flaky tool")

    assert result.text == "done"
    assert state["n"] == 3  # retried until success


def test_reflection_exhausted_feeds_error_not_crash():
    # A tool that always fails (retryable). Retries exhaust -> error fed back.
    @tool
    def always_fail(x: int) -> dict:
        "Always times out."
        raise TimeoutError("always")

    provider = ScriptedProvider(
        [
            LLMTurn(tool_calls=[ToolCall(id="1", name="always_fail", args={"x": 1})]),
            LLMTurn(text="handled the error"),
        ]
    )
    agent = AgentLoop(
        provider=provider,
        tools=[always_fail],
        model="x",
        reflection=BoundedReflection(max_retries=1),
    )
    result = agent.run("use the failing tool")

    # Loop did not crash; the tool message carried an error payload.
    assert result.stopped_reason == "final"
    tool_msgs = [m for m in result.messages if m["role"] == "tool"]
    assert "error" in tool_msgs[0]["content"]


def _run_with_one_tool():
    """Helper: run a loop that calls `add` once, then answers."""
    provider = ScriptedProvider(
        [
            LLMTurn(tool_calls=[ToolCall(id="1", name="add", args={"a": 2, "b": 3})]),
            LLMTurn(text="The sum is 5."),
        ]
    )
    agent = AgentLoop(provider=provider, tools=[add], model="x")
    return agent.run("add 2 and 3")


def test_render_llm_returns_composed_text():
    result = _run_with_one_tool()
    assert result.render() == "The sum is 5."          # default mode is "llm"
    assert result.render("llm") == "The sum is 5."


def test_render_raw_returns_tool_data_json():
    result = _run_with_one_tool()
    raw = result.render("raw")
    assert '"name": "add"' in raw
    assert '"sum": 5' in raw                            # the raw tool result is present


def test_render_markdown_builds_a_table():
    result = _run_with_one_tool()
    md = result.render("markdown")
    assert "### add" in md
    assert "| key | value |" in md
    assert "| sum | 5 |" in md


def test_render_unknown_mode_raises():
    result = _run_with_one_tool()
    try:
        result.render("nope")
        assert False, "should have raised"
    except ValueError:
        pass


def test_token_event_emitted_when_usage_present():
    # A provider that reports usage on each turn -> loop should emit "token".
    provider = ScriptedProvider(
        [
            LLMTurn(text="hi", usage={"input": 10, "output": 5}),
        ]
    )
    events = []
    agent = AgentLoop(provider=provider, tools=[add], model="x", events=events.append)
    agent.run("hello")

    token_events = [e for e in events if e.type == "token"]
    assert len(token_events) == 1
    assert token_events[0].data == {"input": 10, "output": 5}


def test_no_token_event_when_usage_empty():
    # ScriptedProvider returns no usage -> no token events.
    provider = ScriptedProvider([LLMTurn(text="hi")])
    events = []
    agent = AgentLoop(provider=provider, tools=[add], model="x", events=events.append)
    agent.run("hello")

    assert not [e for e in events if e.type == "token"]
