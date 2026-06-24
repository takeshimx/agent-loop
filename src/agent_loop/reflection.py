"""Bounded, classified reflection for tool execution (ADR-012).

When a tool call fails, we don't retry blindly. We classify the error as
retryable or not, and only retry the retryable ones up to a fixed limit. This
avoids the unbounded self-correction loops that plague naive agents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

# A classifier decides whether a given exception is worth retrying.
# Returns True = retryable, False = give up immediately.
ErrorClassifier = Callable[[Exception], bool]


def default_classifier(error: Exception) -> bool:
    """Conservative default: retry only transient-looking errors.

    Treats timeouts and connection issues as retryable; everything else
    (bad arguments, key errors, value errors) as non-retryable.
    """
    transient = (TimeoutError, ConnectionError)
    return isinstance(error, transient)


@dataclass
class BoundedReflection:
    """A retry policy: classify the error, retry only retryable ones, bounded.

    max_retries is the number of EXTRA attempts after the first try.
    """

    max_retries: int = 2
    classifier: ErrorClassifier = default_classifier

    def run(self, fn: Callable[[], Any]) -> Any:
        """Run fn(); on a retryable error, retry up to max_retries times.

        Re-raises the last error if retries are exhausted or the error is
        classified as non-retryable.
        """
        attempt = 0
        while True:
            try:
                return fn()
            except Exception as e:
                # Non-retryable, or out of budget -> give up and re-raise.
                if not self.classifier(e) or attempt >= self.max_retries:
                    raise
                attempt += 1