"""Extended tests for app/shadow_mode.py."""

from __future__ import annotations

import pytest

from app.shadow_mode import ShadowResult, ShadowRunner


def test_shadow_runner_returns_primary_result():
    runner = ShadowRunner(primary=lambda: 42, shadow=lambda: 99)
    assert runner.call() == 42


def test_shadow_runner_matched_when_equal():
    runner = ShadowRunner(primary=lambda: 1, shadow=lambda: 1)
    runner.call()
    assert runner.last_result().matched is True


def test_shadow_runner_mismatched_when_different():
    runner = ShadowRunner(primary=lambda: 1, shadow=lambda: 2)
    runner.call()
    assert runner.last_result().matched is False


def test_shadow_runner_captures_shadow_error():
    def bad_shadow():
        raise RuntimeError("shadow failure")

    runner = ShadowRunner(primary=lambda: "ok", shadow=bad_shadow)
    result = runner.call()
    assert result == "ok"
    last = runner.last_result()
    assert last.shadow_error is not None
    assert isinstance(last.shadow_error, RuntimeError)


def test_shadow_runner_stats_match_rate():
    runner = ShadowRunner(primary=lambda x: x, shadow=lambda x: x)
    runner.call(5)
    runner.call(10)
    stats = runner.stats()
    assert stats["total"] == 2
    assert stats["matched"] == 2
    assert stats["match_rate"] == pytest.approx(1.0)


def test_shadow_runner_mismatches_list():
    runner = ShadowRunner(primary=lambda: 1, shadow=lambda: 2)
    runner.call()
    runner.call()
    assert len(runner.mismatches()) == 2


def test_shadow_runner_error_results():
    runner = ShadowRunner(primary=lambda: 1, shadow=lambda: 1 / 0)
    runner.call()
    assert len(runner.error_results()) == 1


def test_shadow_runner_clear_resets():
    runner = ShadowRunner(primary=lambda: 1, shadow=lambda: 1)
    runner.call()
    runner.clear()
    assert runner.stats()["total"] == 0
    assert runner.last_result() is None


def test_shadow_runner_custom_comparer():
    comparer = lambda a, b: abs(a - b) < 2  # noqa: E731
    runner = ShadowRunner(primary=lambda: 10, shadow=lambda: 11, comparer=comparer)
    runner.call()
    assert runner.last_result().matched is True


def test_shadow_result_defaults():
    sr = ShadowResult(primary=5)
    assert sr.shadow is None
    assert sr.matched is False
    assert sr.shadow_error is None
