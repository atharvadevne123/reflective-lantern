"""Extended tests for sport-cast app/metrics_collector.py."""

from __future__ import annotations

import pytest

import app.metrics_collector as mc


@pytest.fixture(autouse=True)
def _reset_metrics():
    mc.reset()
    yield
    mc.reset()


class TestIncrementExtended:
    def test_initial_counter_zero(self) -> None:
        snap = mc.snapshot()
        assert "new_metric" not in snap["counters"]

    def test_custom_amount(self) -> None:
        mc.increment("hits", amount=5)
        assert mc.snapshot()["counters"]["hits"] == 5

    def test_increment_by_zero(self) -> None:
        mc.increment("empty", amount=0)
        assert mc.snapshot()["counters"]["empty"] == 0

    def test_multiple_counters_independent(self) -> None:
        mc.increment("a", 3)
        mc.increment("b", 7)
        snap = mc.snapshot()
        assert snap["counters"]["a"] == 3
        assert snap["counters"]["b"] == 7

    def test_accumulates_across_calls(self) -> None:
        for _i in range(10):
            mc.increment("sum_me")
        assert mc.snapshot()["counters"]["sum_me"] == 10

    def test_default_amount_is_one(self) -> None:
        mc.increment("default_test")
        assert mc.snapshot()["counters"]["default_test"] == 1


class TestRecordTimingExtended:
    def test_single_sample_has_percentiles(self) -> None:
        mc.record_timing("lat", 10.0)
        timing = mc.snapshot()["timings"]["lat"]
        assert timing["p50_ms"] == pytest.approx(10.0)
        assert timing["count"] == 1

    def test_capped_at_1000_samples(self) -> None:
        for i in range(1500):
            mc.record_timing("large_set", float(i))
        timing = mc.snapshot()["timings"]["large_set"]
        assert timing["count"] <= 1000

    def test_p50_less_than_p95(self) -> None:
        for i in range(100):
            mc.record_timing("ordered", float(i))
        timing = mc.snapshot()["timings"]["ordered"]
        assert timing["p50_ms"] <= timing["p95_ms"]

    def test_p95_less_than_p99(self) -> None:
        for i in range(100):
            mc.record_timing("ordered2", float(i))
        timing = mc.snapshot()["timings"]["ordered2"]
        assert timing["p95_ms"] <= timing["p99_ms"]

    def test_multiple_metrics_independent(self) -> None:
        mc.record_timing("fast", 1.0)
        mc.record_timing("slow", 500.0)
        snap = mc.snapshot()
        assert "fast" in snap["timings"]
        assert "slow" in snap["timings"]

    def test_flat_distribution_equal_percentiles(self) -> None:
        for _ in range(50):
            mc.record_timing("flat", 10.0)
        timing = mc.snapshot()["timings"]["flat"]
        assert timing["p50_ms"] == pytest.approx(timing["p95_ms"], abs=0.1)


class TestSnapshotExtended:
    def test_snapshot_has_both_keys(self) -> None:
        snap = mc.snapshot()
        assert "counters" in snap
        assert "timings" in snap

    def test_snapshot_isolation(self) -> None:
        mc.increment("x", 1)
        snap1 = mc.snapshot()
        mc.increment("x", 1)
        # First snapshot should not change after second increment
        assert snap1["counters"]["x"] == 1

    def test_timing_dict_has_expected_keys(self) -> None:
        mc.record_timing("response_ms", 20.0)
        timing = mc.snapshot()["timings"]["response_ms"]
        for key in ("count", "p50_ms", "p95_ms", "p99_ms"):
            assert key in timing

    def test_snapshot_returns_new_dict_each_time(self) -> None:
        s1 = mc.snapshot()
        s2 = mc.snapshot()
        assert s1 is not s2


class TestResetExtended:
    def test_reset_clears_specific_counter(self) -> None:
        mc.increment("temp", 5)
        mc.reset()
        assert mc.snapshot()["counters"] == {}

    def test_reset_clears_specific_timing(self) -> None:
        mc.record_timing("t", 50.0)
        mc.reset()
        assert mc.snapshot()["timings"] == {}

    def test_new_metrics_work_after_reset(self) -> None:
        mc.increment("before", 3)
        mc.reset()
        mc.increment("after", 2)
        snap = mc.snapshot()
        assert "before" not in snap["counters"]
        assert snap["counters"]["after"] == 2
