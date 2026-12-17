"""Extended tests for performance_profiler module."""

from __future__ import annotations

from app.performance_profiler import (
    FunctionProfile,
    Profiler,
    get_global_profiler,
    profile,
)


def test_function_profile_record() -> None:
    fp = FunctionProfile(name="test_fn")
    fp.record(10.0)
    fp.record(20.0)
    assert fp.call_count == 2
    assert fp.total_ms == 30.0


def test_function_profile_mean_ms() -> None:
    fp = FunctionProfile(name="test_fn")
    fp.record(10.0)
    fp.record(30.0)
    assert fp.mean_ms == 20.0


def test_function_profile_mean_ms_no_calls() -> None:
    fp = FunctionProfile(name="test_fn")
    assert fp.mean_ms == 0.0


def test_function_profile_p50() -> None:
    fp = FunctionProfile(name="test_fn")
    for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
        fp.record(v)
    assert fp.p50_ms == 3.0


def test_function_profile_p95_too_few() -> None:
    fp = FunctionProfile(name="test_fn")
    fp.record(5.0)
    assert fp.p95_ms == 0.0


def test_function_profile_max_samples() -> None:
    fp = FunctionProfile(name="test_fn")
    for _ in range(1100):
        fp.record(1.0)
    assert len(fp.samples) == 1000
    assert fp.call_count == 1100


def test_profiler_record_and_get() -> None:
    p = Profiler()
    p.record("fn_a", 15.0)
    profile = p.get("fn_a")
    assert profile is not None
    assert profile.call_count == 1
    assert profile.total_ms == 15.0


def test_profiler_get_missing_returns_none() -> None:
    p = Profiler()
    assert p.get("nonexistent") is None


def test_profiler_reset() -> None:
    p = Profiler()
    p.record("fn_b", 10.0)
    p.reset()
    assert p.get("fn_b") is None


def test_profiler_all_profiles() -> None:
    p = Profiler()
    p.record("fn_x", 5.0)
    p.record("fn_y", 10.0)
    all_profs = p.all_profiles()
    assert "fn_x" in all_profs
    assert "fn_y" in all_profs


def test_profile_decorator() -> None:
    p = get_global_profiler()
    p.reset()

    @profile
    def timed_fn(x: int) -> int:
        return x * 2

    result = timed_fn(5)
    assert result == 10
    recorded = p.get("timed_fn")
    assert recorded is not None
    assert recorded.call_count == 1


def test_get_global_profiler_singleton() -> None:
    p1 = get_global_profiler()
    p2 = get_global_profiler()
    assert p1 is p2
