"""Observability events emitted by the agent loop.

The loop emits lightweight events (tool_start / tool_end / token / final) as it
runs. This stays zero-dependency: an EventSink is just a callable. Anyone can
plug in SSE streaming or a cost recorder by passing their own function,
but the core never requires one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

EventType = Literal["tool_start", "tool_end", "token", "final"]


@dataclass
class Event:
    """A single thing that happened during a run.

    - tool_start : about to run a tool        -> data = {"name", "args"}
    - tool_end   : a tool returned            -> data = {"name", "result"}
    - token      : usage/cost info for a turn -> data = {"input", "output", ...}
    - final      : the loop produced an answer-> data = {"text" or "data"}
    """

    type: EventType
    data: dict[str, Any] = field(default_factory=dict)


# An EventSink receives events. It's just a function; default is "do nothing".
EventSink = Callable[[Event], None]

def null_sink(event: Event) -> None:
    """Default sink: ignore everything (zero-dependency, no side effects)."""
    return None


def emit(sink: EventSink | None, type: EventType, **data: Any) -> None:
    """Helper the loop uses to fire an event, safely no-op if no sink given."""
    if sink is None:
        return
    sink(Event(type=type, data=data))