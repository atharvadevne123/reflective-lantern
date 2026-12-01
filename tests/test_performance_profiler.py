"""Tests for the performance_profiler module."""

from __future__ import annotations

import time

import pytest

from app.performance_profiler import (
    FunctionProfile,
    Profiler,
    get_global_profiler,
    profile,
)

# ---------------------------------------------------------------------------
# FunctionProfile
# ---------------------------------------------------------------------------


def test_function_profile_starts_zero() -> None:
    fp = FunctionProfile(name="my_func")
    assert fp.call_count == 0
    assert fp.total_ms == 0.0


def test_function_profile_record_increments_count() -> None:
    fp = FunctionProfile(name="f")
    fp.record(10.0)
    assert fp.call_count == 1
    assert fp.total_ms == 10.0


def test_function_profile_mean_ms() -> None:
    fp = FunctionProfile(name="f")
    fp.record(10.0)
    fp.record(20.0)
    assert fp.mean_ms == pytest.approx(15.0)


def test_function_profile_mean_ms_no_calls() -> None:
    fp = FunctionProfile(name="f")
    assert fp.mean_ms == 0.0


def test_function_profile_max_ms() -> None:
    fp = FunctionProfile(name="f")
    for v in [5.0, 15.0, 10.0]:
        fp.record(v)
    assert fp.max_ms == 15.0


def test_function_profile_max_ms_empty() -> None:
    fp = FunctionProfile(name="f")
    assert fp.max_ms == 0.0


def test_function_profile_p50_ms() -> None:
    fp = FunctionProfile(name="f")
    for v in [1.0, 2.0, 3.0]:
        fp.record(v)
    assert fp.p50_ms == pytest.approx(2.0)


def test_function_profile_p50_no_samples() -> None:
    fp = FunctionProfile(name="f")
    assert fp.p50_ms == 0.0


def test_function_profile_p95_ms_enough_samples() -> None:
    fp = FunctionProfile(name="f")
    for v in range(100):
        fp.record(float(v))
    assert fp.p95_ms > fp.p50_ms


def test_function_profile_p95_ms_too_few_samples() -> None:
    fp = FunctionProfile(name="f")
    for _ in range(5):
        fp.record(10.0)
    assert fp.p95_ms == 0.0


def test_function_profile_caps_samples_at_max() -> None:
    fp = FunctionProfile(name="f")
    for _ in range(2000):
        fp.record(1.0)
    assert len(fp.samples) == FunctionProfile._MAX_SAMPLES


def test_function_profile_to_dict_keys() -> None:
    fp = FunctionProfile(name="f")
    fp.record(5.0)
    d = fp.to_dict()
    assert set(d.keys()) == {
        "name",
        "call_count",
        "total_ms",
        "mean_ms",
        "p50_ms",
        "p95_ms",
        "max_ms",
    }


# ---------------------------------------------------------------------------
# Profiler
# ---------------------------------------------------------------------------


@pytest.fixture()
def profiler() -> Profiler:
    return Profiler()


def test_profiler_record_creates_profile(profiler) -> None:
    profiler.record("my_func", 10.0)
    assert profiler.get("my_func") is not None


def test_profiler_get_unknown_returns_none(profiler) -> None:
    assert profiler.get("missing") is None


def test_profiler_reset_all(profiler) -> None:
    profiler.record("f1", 5.0)
    profiler.record("f2", 10.0)
    profiler.reset()
    assert profiler.report() == {}


def test_profiler_reset_specific(profiler) -> None:
    profiler.record("f1", 5.0)
    profiler.record("f2", 10.0)
    profiler.reset("f1")
    assert profiler.get("f1") is None
    assert profiler.get("f2") is not None


def test_profiler_report_all_functions(profiler) -> None:
    for fn in ["a", "b", "c"]:
        profiler.record(fn, 1.0)
    report = profiler.report()
    assert set(report.keys()) == {"a", "b", "c"}


def test_profiler_top_by_total_time_order(profiler) -> None:
    profiler.record("slow", 100.0)
    profiler.record("fast", 1.0)
    top = profiler.top_by_total_time(n=2)
    assert top[0]["name"] == "slow"


def test_profiler_top_by_total_time_limited(profiler) -> None:
    for i in range(10):
        profiler.record(f"f{i}", float(i))
    top = profiler.top_by_total_time(n=3)
    assert len(top) == 3


def test_profiler_wrap_records_calls(profiler) -> None:
    def my_function(x: int) -> int:
        return x * 2

    wrapped = profiler.wrap(my_function)
    assert wrapped(5) == 10
    p = profiler.get(my_function.__qualname__)
    assert p is not None
    assert p.call_count == 1


def test_profiler_wrap_records_latency(profiler) -> None:
    def slow_func() -> None:
        time.sleep(0.01)

    wrapped = profiler.wrap(slow_func)
    wrapped()
    p = profiler.get(slow_func.__qualname__)
    assert p.total_ms >= 5.0


def test_profiler_wrap_propagates_return_value(profiler) -> None:
    def add(a: int, b: int) -> int:
        return a + b

    wrapped = profiler.wrap(add)
    assert wrapped(3, 4) == 7


def test_profiler_wrap_records_exception_timing(profiler) -> None:
    def failing_func() -> None:
        raise RuntimeError("oops")

    wrapped = profiler.wrap(failing_func)
    with pytest.raises(RuntimeError):
        wrapped()
    p = profiler.get(failing_func.__qualname__)
    assert p is not None
    assert p.call_count == 1


# ---------------------------------------------------------------------------
# profile decorator
# ---------------------------------------------------------------------------


def test_profile_decorator_records_to_global_profiler() -> None:
    global_profiler = get_global_profiler()
    global_profiler.reset()

    @profile
    def decorated_func(x: int) -> int:
        return x + 1

    assert decorated_func(10) == 11
    name = decorated_func.__qualname__
    p = global_profiler.get(name)
    assert p is not None
    assert p.call_count == 1


def test_get_global_profiler_returns_same_instance() -> None:
    p1 = get_global_profiler()
    p2 = get_global_profiler()
    assert p1 is p2
