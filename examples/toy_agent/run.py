"""Run the toy agent: clone -> one API key -> a working tool-use agent.

    python examples/toy_agent/run.py "What is 12 * 8?"

Picks a provider from AGENT_LOOP_PROVIDER (openai | gemini), defaulting to
openai. Reads the provider's API key from the environment.
"""

from __future__ import annotations

import os
import sys

from agent_loop import AgentLoop
from agent_loop.events import Event

from tools import TOY_TOOLS  # local toy tools


def make_provider():
    """Pick a provider + default model from the environment."""
    name = os.environ.get("AGENT_LOOP_PROVIDER", "openai").lower()
    if name == "gemini":
        from agent_loop.providers import GeminiProvider

        return GeminiProvider(), os.environ.get("AGENT_LOOP_MODEL", "gemini-2.5-flash")
    from agent_loop.providers import OpenAIProvider

    return OpenAIProvider(), os.environ.get("AGENT_LOOP_MODEL", "gpt-5.4-nano")


def log_event(event: Event) -> None:
    """Print loop events so you can watch the tool-use cycle live."""
    if event.type == "tool_start":
        print(f"  -> calling {event.data['name']}({event.data['args']})")
    elif event.type == "tool_end":
        print(f"  <- {event.data['name']} returned {event.data['result']}")


def main() -> None:
    prompt = " ".join(sys.argv[1:]) or "What is 12 * 8, and how many people live in Osaka?"
    provider, model = make_provider()

    agent = AgentLoop(
        provider=provider,
        tools=TOY_TOOLS,
        model=model,
        max_iterations=6,
        events=log_event,
    )

    print(f"[provider={provider.name} model={model}]")
    print(f"Q: {prompt}\n")
    result = agent.run(prompt)
    print(f"\nA: {result.text}")
    print(f"({result.stopped_reason}, {result.iterations} iterations)")


if __name__ == "__main__":
    main()