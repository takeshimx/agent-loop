"""Tests for bounded, classified reflection."""

from __future__ import annotations

import pytest

from agent_loop import BoundedReflection


def test_retries_retryable_then_succeeds():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("transient")
        return "ok"

    result = BoundedReflection(max_retries=2).run(flaky)
    assert result == "ok"
    assert calls["n"] == 3


def test_non_retryable_raises_immediately():
    calls = {"n": 0}

    def bad():
        calls["n"] += 1
        raise ValueError("bad arg")

    with pytest.raises(ValueError):
        BoundedReflection(max_retries=5).run(bad)
    assert calls["n"] == 1  # no retries for non-retryable


def test_respects_retry_limit():
    calls = {"n": 0}

    def always_timeout():
        calls["n"] += 1
        raise TimeoutError("always")

    with pytest.raises(TimeoutError):
        BoundedReflection(max_retries=2).run(always_timeout)
    assert calls["n"] == 3  # first try + 2 retries
